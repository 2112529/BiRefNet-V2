"""Export an official BiRefNet-V2 model to a float32 ONNX model with a fixed input size.

    python export_onnx.py --model <repo id or local copy> --out <dir>/model.onnx [--opset 18]

Input `input_image`: 1 x 3 x H x W float32, preprocessed as in the model card (H x W = config.size).
Output `output_image`: 1 x 1 x H x W float32 logits; apply a sigmoid for the mask.
"""
import argparse
import json
import os

import onnx
import onnxslim
import torch
import torch.nn as nn

from common import INPUT_NAME, OUTPUT_NAME, load_model


class LogitsOnly(nn.Module):
    """The official forward on the CPU (float32, no autocast), returning only the final logit map."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_image):
        return self.model(input_image)[-1]


def export(model, out, opset):
    w, h = model.config.size
    dummy = torch.randn(1, 3, h, w)
    tmp = out + '.raw.onnx'
    with torch.no_grad():
        torch.onnx.export(LogitsOnly(model).eval(), (dummy,), tmp, input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                          opset_version=opset, dynamo=True, external_data=False)
    slim = onnxslim.slim(onnx.load(tmp))
    onnx.checker.check_model(slim, full_check=True)
    onnx.save(slim, out)
    os.remove(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--opset', type=int, default=18)
    ap.add_argument('--fp16-scales', help='scales.json of fp16_safe.py: export the rescaled model (same function, '
                                          'every value inside the float16 range)')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    model = load_model(args.model, 'cpu')
    if args.fp16_scales:
        from fp16_safe import make_fp16_safe
        model = make_fp16_safe(model, json.load(open(args.fp16_scales))['scales'])
    export(model, args.out, args.opset)
    print(f'wrote {args.out} ({os.path.getsize(args.out):,} bytes)')


if __name__ == '__main__':
    main()
