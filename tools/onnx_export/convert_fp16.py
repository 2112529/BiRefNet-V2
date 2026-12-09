"""Convert the float32 ONNX model (exported from the fp16-safe rescaled model) to float16.

    python convert_fp16.py --onnx model.onnx --out model_fp16.onnx

Weights and activations become float16, except the attention scores: each Softmax and the MatMul that feeds it stay
float32, since the scores of some heads exceed the float16 range (PyTorch's fused attention computes them in float32
too). The input and the output stay float32 (as in the community ONNX models of BiRefNet), so the same calling code
works for every variant.
"""
import argparse
import os

import onnx
from onnxconverter_common import float16


def attention_scores(model):
    """Names of the Softmax nodes and of the MatMul nodes that compute their input."""
    producer = {o: n for n in model.graph.node for o in n.output}
    names = [name for n in model.graph.node if n.op_type == 'Softmax' for name in (producer[n.input[0]].name, n.name)]
    assert all(names) and len(set(names)) == len(names), 'attention nodes need unique names'
    return names


def fp16_model(model):
    # min_positive_val=0 and max_finite_val=65504 round the weights as torch's .half() does; the defaults would raise
    # weights below 1e-7 to 1e-7 and clip those above 1e4.
    return float16.convert_float_to_float16(model, min_positive_val=0.0, max_finite_val=65504.0, keep_io_types=True,
                                            node_block_list=attention_scores(model))


def to_fp16(src, dst):
    model = fp16_model(onnx.load(src))
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    to_fp16(args.onnx, args.out)
    print(f'wrote {args.out} ({os.path.getsize(args.out):,} bytes)')


if __name__ == '__main__':
    main()
