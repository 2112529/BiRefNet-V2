"""Find where BiRefNet-V2 leaves the float16 range: per-module output magnitudes in float32, first non-finite module in float16.

    python diagnose_fp16.py --model <repo id or local copy> --images a.jpg b.jpg [--out report.json]
"""
import argparse
import copy
import json

import torch

from common import load_model, preprocess
from fp16_safe import plain_forward

FP16_MAX = 65504.0


def tensors_of(out):
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in tensors_of(o)]
    return []


def record(model, x):
    """Run plain_forward with a hook on every module; return [(module name, max |output|, all finite)] in call order."""
    rows, hooks = [], []
    for name, module in model.named_modules():
        if not name:
            continue

        def hook(_, __, out, name=name):
            ts = [t for t in tensors_of(out) if t.is_floating_point()]
            if ts:
                rows.append((name, max(float(t.detach().float().abs().nan_to_num(posinf=float('inf')).max()) for t in ts),
                             all(bool(torch.isfinite(t).all()) for t in ts)))
        hooks.append(module.register_forward_hook(hook))
    with torch.no_grad():
        plain_forward(model, x)
    for h in hooks:
        h.remove()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--images', nargs='+', required=True)
    ap.add_argument('--out')
    args = ap.parse_args()

    model = load_model(args.model, 'cuda')
    model16 = copy.deepcopy(model).half()
    report = {'fp16_max': FP16_MAX, 'images': {}}
    for path in args.images:
        x = torch.from_numpy(preprocess(path, model.config.size)).cuda()
        fp32 = record(model, x)
        over = [(n, m) for n, m, _ in fp32 if m > FP16_MAX]
        fp16 = record(model16, x.half())
        first_bad = next(((n, m) for n, m, ok in fp16 if not ok), None)
        report['images'][path] = {
            'fp32_modules_over_fp16_max': over,
            'fp32_top20_magnitudes': sorted(((n, m) for n, m, _ in fp32), key=lambda t: -t[1])[:20],
            'fp16_first_non_finite_module': first_bad,
            'fp16_non_finite_modules': sum(not ok for _, _, ok in fp16),
            'fp16_modules': len(fp16),
        }
        print(f'== {path}')
        print(f'  float32: {len(over)} module outputs exceed the float16 maximum; largest:')
        for n, m in report['images'][path]['fp32_top20_magnitudes'][:10]:
            print(f'    {m:14.1f}  {n}')
        print(f'  float16: first non-finite module = {first_bad}; '
              f'{report["images"][path]["fp16_non_finite_modules"]} / {len(fp16)} module outputs non-finite')
    if args.out:
        json.dump(report, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
