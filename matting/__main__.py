"""Run with python -m matting {train,predict,eval,profile,bench,export}."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import files, inputs, read
from .model import Options, load
from .train import train


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('train', 'predict', 'eval', 'profile', 'bench', 'export'))
    p.add_argument('--config', default='configs/splus.json')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--precision', choices=('autocast', 'bf16', 'fp32'), default='fp32',
                   help='bf16 is inference only. autocast uses CUDA BF16 with FP32 weights')
    p.add_argument('--dual-head', action=argparse.BooleanOptionalAction)
    p.add_argument('--hr-refine', action=argparse.BooleanOptionalAction)
    p.add_argument('--size', type=int)
    p.add_argument('--detail-size', type=int, help='0 for native RGB (batch size 1)')
    p.add_argument('--stage', choices=('seg', 'alpha', 'joint', 'refine'))
    p.add_argument('--seg-data', help='Segmentation training root with im/ and gt/')
    p.add_argument('--alpha-data', help='Matting training root with im/ and gt/')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--limit', type=int, help='First N images per dataset for smoke tests')
    p.add_argument('--input', help='Image file or flat directory, eval expects im/ and gt/ under it')
    p.add_argument('--task', choices=('seg', 'alpha'), help='Ground truth type for eval')
    p.add_argument('--out', help='New training directory, prediction folder or evaluation folder')
    return p


def alpha_scores(pred, gt):
    d = pred.astype(np.float64) - gt / 255.
    return {'MSE_x1000': float(1000 * np.mean(d ** 2)),
            'MAD_x1000': float(1000 * np.abs(d).mean()),
            'SAD': float(np.abs(d).sum() / 1000)}


def png(y):
    return np.rint(255 * y).astype(np.uint8)


@torch.inference_mode()
def predict(args, opts, model):
    root, out = Path(args.input), Path(args.out)
    evaluate = args.command == 'eval'
    if evaluate:
        images = files(root / 'im')
        labels = {p.stem: p for p in files(root / 'gt')}
        if labels.keys() != {p.stem for p in images}:
            raise ValueError('Evaluation requires one label for every image and vice versa')
        if args.task == 'seg':
            from metrics import FMeasure
            fm = FMeasure()
    else:
        images = [root] if root.is_file() else files(root)
    scores = {}
    for path in images[:args.limit]:
        image = read(path)
        shape = image.shape[:2]
        if evaluate:
            gt = read(labels[path.stem], gray=True)
            shape = gt.shape
        batch = {k: v[None].to(args.device) for k, v in inputs(image, opts).items()}
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.precision == 'autocast'):
            pred = model(**batch, return_heads=True)
        maps = {}
        for key, logits in pred.items():
            if key == 'coarse_alpha' and not opts.hr_refine:
                continue
            y = logits[0, 0].float().sigmoid().cpu().numpy()
            y = cv2.resize(y, shape[::-1], interpolation=cv2.INTER_LINEAR)
            if not np.isfinite(y).all():
                raise ValueError(f'Nonfinite output for {path}')
            maps[key] = y
            folder = out / key
            folder.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(folder / (path.stem + '.png')), png(y)):
                raise OSError(f'Failed writing prediction for {path}')
        if evaluate and args.task == 'seg':
            fm.step(png(maps['seg']), gt)
            mask, target = maps['seg'] >= .5, gt >= 128
            union = (mask | target).sum()
            scores[path.stem] = {'mIoU': float((mask & target).sum() / union) if union else 1.}
        elif evaluate:
            # A single-head model can be scored as an alpha proxy (B0/B1).
            scores[path.stem] = alpha_scores(maps['alpha' if opts.dual_head else 'seg'], gt)
            if opts.hr_refine:
                scores[path.stem].update({'coarse_' + k: v for k, v in
                                          alpha_scores(maps['coarse_alpha'], gt).items()})
    if evaluate:
        means = {k: float(np.mean([row[k] for row in scores.values()])) for k in next(iter(scores.values()))}
        if args.task == 'seg':
            means['maxF'] = float(fm.get_results()['fm']['curve'].max())
        report = dict(count=len(scores), metrics=means, options=vars(opts), args=vars(args))
        print(json.dumps(report, indent=2))
        (out / 'scores.json').write_text(json.dumps(dict(report, samples=scores), indent=2))


def main():
    p = parser()
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    if args.command not in ('profile', 'bench') and not args.out:
        p.error('supply --out')
    if args.precision != 'fp32' and not args.device.startswith('cuda'):
        p.error('Use --precision fp32 on CPU')
    if args.precision == 'bf16' and args.command == 'train':
        p.error('Use --precision autocast or fp32 for training')
    if args.command == 'profile' and args.precision != 'fp32':
        p.error('Profile counts FP32 math operations. Use bench to compare precision modes.')
    if args.command == 'train' and not args.stage:
        p.error('supply --stage')
    if args.command in ('predict', 'eval') and not args.input:
        p.error('supply --input')
    if args.command == 'eval' and not args.task:
        p.error('supply --task seg or alpha')
    opts = Options.read(args)
    cv2.setNumThreads(1)
    np.random.seed(args.seed)
    if args.command == 'train':
        train(args, opts)
        return
    if args.command == 'export':
        model = load(opts, args.ckpt)
        state = {k: v.bfloat16() if v.is_floating_point() else v
                 for k, v in model.state_dict().items()}
        dest = Path(args.out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            torch.save(state, f)
        print(f'BF16 state dict: {dest.stat().st_size:,} bytes')
        return
    model = load(opts, args.ckpt).to(args.device).eval()
    if args.command == 'bench':
        from .profile import cuda_bench
        if not args.device.startswith('cuda') or (opts.hr_refine and not opts.detail_size):
            p.error('bench requires CUDA and a fixed size for the optional detail input')
        print(json.dumps(cuda_bench(model, opts.size, opts.detail_size if opts.hr_refine else 0,
                                    args.precision), indent=2))
    elif args.command == 'profile':
        from .profile import profile
        if opts.hr_refine and not opts.detail_size:
            p.error('Specify --detail-size for a reproducible synthetic profile')
        print(json.dumps(profile(model, opts.size, opts.detail_size), indent=2))
    else:
        if args.precision == 'bf16':
            model.bfloat16()
        predict(args, opts, model)


if __name__ == '__main__':
    main()
