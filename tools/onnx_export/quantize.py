"""Quantized variants of the float32 ONNX model (exported from the fp16-safe rescaled model).

    python quantize.py --onnx model.onnx --out-dir <dir> --calibration <dir of preprocessed .npy inputs> [--with-4bit]

The 8-bit and 4-bit recipes of the Transformers.js conversion script do not work for this model: the 8-bit one also
quantizes the activations of the backbone's linear layers, one range per tensor, and their outliers (DINOv3) put half
of the values of a typical layer within three quantization steps of zero; the 4-bit one skips the linear layers the
export writes as Gemm. Here every Gemm becomes MatMul + Add, the linear layers get weight-only quantization
(MatMulNBits: their activations stay float) and only the convolutions get 8-bit activations. Writes into <dir>:
- model_{int8,uint8}_{dynamic,static}.onnx: linear layers 8-bit weights (block 32, symmetric); convolutions 8-bit with
  signed or unsigned weights, dynamic (activations quantized at run time, per tensor) or static (QDQ, activation ranges
  calibrated on images, weights per channel);
- with --with-4bit only (not released: see FOUR_BIT):
  model_q4.onnx: linear layers 4-bit weights (HQQ, block 16), the rest float32;
  model_bnb4.onnx: linear layers 4-bit NF4 weights (block 16), the attention input projections 8-bit, the rest float32;
  model_q4f16.onnx: model_q4 with the rest in float16, as convert_fp16.py converts.
The `select` step of pipeline.py chooses between dynamic and static on evaluation images.
"""
import argparse
import glob
import logging
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, calibrate,
                                      quantize_dynamic, quantize_static)
from onnxruntime.quantization.matmul_bnb4_quantizer import MatMulBnb4Quantizer
from onnxruntime.quantization.matmul_nbits_quantizer import HQQWeightOnlyQuantConfig, MatMulNBitsQuantizer

from common import INPUT_NAME
from convert_fp16 import fp16_model

QTYPES = {'int8': QuantType.QInt8, 'uint8': QuantType.QUInt8}
EIGHT_BIT = ('int8_dynamic', 'uint8_dynamic', 'int8_static', 'uint8_static')
# Off by default (--with-4bit): on BiRefNet-V2 they agree with float32 far less than 8-bit, for files at most 30% smaller.
FOUR_BIT = ('q4', 'bnb4', 'q4f16')
CANDIDATES = EIGHT_BIT + FOUR_BIT
logging.getLogger().setLevel(logging.WARNING)  # onnxruntime.quantization logs one INFO line per tensor


def priority_based_session(self):
    """The calibrator's session (CalibraterBase.create_inference_session) in priority-based execution order. In the
    default order, the ReduceMin / ReduceMax nodes the calibrator adds keep the calibrated tensors alive, and even the
    lite model at 1024 x 1024 runs out of a 20 GB GPU; in this order, all four models calibrate on it."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.execution_order = ort.ExecutionOrder.PRIORITY_BASED
    self.infer_session = ort.InferenceSession(self.augmented_model_path, sess_options=opts, providers=self.execution_providers)


class ImageReader(CalibrationDataReader):
    def __init__(self, folder):
        self.files = sorted(glob.glob(os.path.join(folder, '*.npy')))
        self.i = 0

    def get_next(self):
        if self.i == len(self.files):
            return None
        self.i += 1
        return {INPUT_NAME: np.load(self.files[self.i - 1]).astype(np.float32)}

    def rewind(self):
        self.i = 0


def linear_as_matmul(src, dst):
    """Rewrite every Gemm with a constant weight (y = x W^T + b) as MatMul + Add, which the weight-only quantizers take."""
    model = onnx.load(src)
    init = {t.name: t for t in model.graph.initializer}
    nodes = []
    for n in model.graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if (n.op_type != 'Gemm' or n.input[1] not in init or attrs.get('transA', 0)
                or attrs.get('alpha', 1.0) != 1.0 or attrs.get('beta', 1.0) != 1.0):
            nodes.append(n)
            continue
        w = numpy_helper.to_array(init[n.input[1]])
        weight = n.input[1] + '_k_by_n'
        model.graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(w.T if attrs.get('transB', 0) else w), weight))
        if len(n.input) > 2 and n.input[2]:
            nodes += [helper.make_node('MatMul', [n.input[0], weight], [n.output[0] + '_matmul'], name=n.name + '_matmul'),
                      helper.make_node('Add', [n.output[0] + '_matmul', n.input[2]], [n.output[0]], name=n.name + '_bias')]
        else:
            nodes.append(helper.make_node('MatMul', [n.input[0], weight], [n.output[0]], name=n.name + '_matmul'))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {i for n in model.graph.node for i in n.input}
    kept = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    save(model, dst)


def attention_input_projections(model):
    """MatMul nodes of the attention input projections (weight K x 3K)."""
    shape = {t.name: list(t.dims) for t in model.graph.initializer}
    return [n.name for n in model.graph.node if n.op_type == 'MatMul' and len(shape.get(n.input[1], [])) == 2
            and shape[n.input[1]][1] == 3 * shape[n.input[1]][0]]


def linear_8bit(model):
    q = MatMulNBitsQuantizer(model, bits=8, block_size=32, is_symmetric=True)
    q.process()
    return q.model.model


def dynamic_8bit(src, dst, kind):
    """src: a model whose linear layers are MatMul (linear_as_matmul)."""
    quantize_dynamic(src, dst + '.conv', weight_type=QTYPES[kind], op_types_to_quantize=['Conv'], per_channel=False,
                     reduce_range=False, extra_options={'EnableSubgraph': True})
    save(linear_8bit(onnx.load(dst + '.conv')), dst)
    os.remove(dst + '.conv')


def static_8bit(src, dst, kind, calibration, providers):
    """src: a model whose linear layers are MatMul (linear_as_matmul)."""
    calibrate.CalibraterBase.create_inference_session = priority_based_session
    quantize_static(src, dst + '.conv', ImageReader(calibration), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QTYPES[kind], weight_type=QTYPES[kind], calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=['Conv'], calibration_providers=providers)
    save(linear_8bit(onnx.load(dst + '.conv')), dst)
    os.remove(dst + '.conv')


def q4_model(src):
    q = MatMulNBitsQuantizer(onnx.load(src), algo_config=HQQWeightOnlyQuantConfig(block_size=16, bits=4))
    q.process()
    return q.model.model


def bnb4_model(src):
    model = onnx.load(src)
    q = MatMulBnb4Quantizer(model, MatMulBnb4Quantizer.NF4, 16, nodes_to_exclude=attention_input_projections(model))
    q.process()
    return linear_8bit(q.model.model)


def save(model, dst):
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, dst)


def make(name, src, dst, calibration, providers):
    """One candidate; src: a model whose linear layers are MatMul (linear_as_matmul)."""
    if name.endswith('_dynamic'):
        dynamic_8bit(src, dst, name.split('_')[0])
    elif name.endswith('_static'):
        static_8bit(src, dst, name.split('_')[0], calibration, providers)
    elif name == 'q4':
        save(q4_model(src), dst)
    elif name == 'bnb4':
        save(bnb4_model(src), dst)
    elif name == 'q4f16':
        save(fp16_model(q4_model(src)), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--calibration', required=True)
    ap.add_argument('--only', nargs='*', choices=CANDIDATES)
    ap.add_argument('--with-4bit', action='store_true', help='also build q4, bnb4 and q4f16 (see FOUR_BIT)')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    src = os.path.join(args.out_dir, 'model_linear_as_matmul.onnx')
    linear_as_matmul(args.onnx, src)
    for name in args.only or (CANDIDATES if args.with_4bit else EIGHT_BIT):
        dst = os.path.join(args.out_dir, f'model_{name}.onnx')
        make(name, src, dst, args.calibration, ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        print(f'wrote {dst} ({os.path.getsize(dst):,} bytes)', flush=True)
    os.remove(src)


if __name__ == '__main__':
    main()
