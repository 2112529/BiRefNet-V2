"""Compare a converted model with the cached PyTorch references (see references.py), image by image.

    python evaluate.py --onnx model.onnx --refs <cache>/<model> --inputs <cache>/inputs_<W>x<H> [--device cpu|cuda] [--out r.json]
"""
import argparse
import glob
import json
import os

import numpy as np

from common import compare_maps


def load_refs(refs, kind):
    return [np.load(p) for p in sorted(glob.glob(os.path.join(refs, kind, '*.npy')))]


def summarize(rows):
    """Worst case and mean over the images of the per-image comparisons."""
    keys = ('prob_max_abs_diff', 'prob_mean_abs_diff', 'mask_iou')
    return {
        'images': len(rows),
        'all_finite': all(r['finite'] for r in rows),
        **{f'{k}_mean': float(np.mean([r[k] for r in rows])) for k in keys},
        'prob_max_abs_diff_worst': float(max(r['prob_max_abs_diff'] for r in rows)),
        'mask_iou_worst': float(min(r['mask_iou'] for r in rows)),
    }


def evaluate_outputs(outputs, refs):
    """outputs: logit maps in image order; returns per-image comparisons against the fp32 and bf16 references."""
    result = {}
    for kind in ('fp32', 'bf16'):
        ref = load_refs(refs, kind)
        assert len(ref) == len(outputs), (len(ref), len(outputs))
        rows = [compare_maps(o, r) for o, r in zip(outputs, ref)]
        result[f'vs_{kind}'] = {'summary': summarize(rows), 'per_image': rows}
    return result


def run_onnx(path, inputs, device, tf32=False):
    from ort_utils import run, session
    sess = session(path, device, tf32)
    return [run(sess, np.load(p)) for p in sorted(glob.glob(os.path.join(inputs, '*.npy')))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--refs', required=True)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    ap.add_argument('--out')
    args = ap.parse_args()
    result = evaluate_outputs(run_onnx(args.onnx, args.inputs, args.device), args.refs)
    for kind in ('fp32', 'bf16'):
        print(f'{os.path.basename(args.onnx)} [{args.device}] vs {kind}: {result[f"vs_{kind}"]["summary"]}')
    if args.out:
        json.dump(result, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
