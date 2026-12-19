"""BiRefNet V2 S+ causal video segmentation and matting."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import VideoOptions
from .model import load_model, save_model
from .profile import bench, profile
from .run import evaluate, predict
from .train import train


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest='command', required=True)
    for name in ('train', 'predict', 'eval', 'bench', 'profile', 'export'):
        p = commands.add_parser(name)
        p.add_argument('--config', default='configs/video.json')
        p.add_argument('--ckpt', required=True)
        p.add_argument('--out', required=name in ('train', 'predict', 'export'),
                       help='Directory for train/predict, checkpoint file for export, optional JSON file otherwise')
        p.add_argument('--seed', type=int, default=7)
        for flag in ('object-memory', 'temporal-memory', 'adaptive-write', 'suppress-absent',
                     'motion-alignment', 'adaptive-fusion', 'hr-refine'):
            p.add_argument('--' + flag, action=argparse.BooleanOptionalAction)
        p.add_argument('--size', type=int)
        p.add_argument('--detail-size', type=int, help='0 uses source resolution for RGB refinement')
        p.add_argument('--write-interval', type=int, help='0 freezes the initial object bank')
        p.add_argument('--sparse-fraction', type=float, help='0 disables local retrieval, 1 searches every site')
        if name in ('profile', 'export'):
            if name == 'export':
                p.add_argument('--bf16', action='store_true')
            continue
        p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
        p.add_argument('--precision', choices=['fp32', 'autocast'] + ([] if name == 'train' else ['bf16']),
                       default='fp32', help='autocast uses CUDA BF16 with FP32 weights')
        p.add_argument('--limit', type=int, default=90 if name == 'bench' else None,
                       help='Steps per epoch for training, frames per sequence otherwise')
        if name in ('train', 'eval'):
            p.add_argument('--data', required=True)
            p.add_argument('--task', choices=('seg', 'alpha'), required=True)
            select = p.add_mutually_exclusive_group()
            select.add_argument('--seq')
            select.add_argument('--split', help='Text file with one clip id per line')
            source = p.add_mutually_exclusive_group()
            source.add_argument('--background', help='Image or folder for straight foreground + alpha')
            source.add_argument('--composited', action='store_true', help='fgr/ already contains full RGB frames')
            p.add_argument('--first-gt', action='store_true', help='Use a binarized first label as reference')
        else:
            p.add_argument('--input', required=True, help='Video or directory of frames')
        if name == 'train':
            p.add_argument('--init', action='store_true', help='Allow initializing new memory modules')
            p.add_argument('--parts', nargs='+', choices=('objects', 'temporal', 'shallow'))
            p.add_argument('--epochs', type=int, default=1)
            p.add_argument('--length', type=int, default=5)
            p.add_argument('--batch-size', type=int, default=1)
            p.add_argument('--lr', type=float, default=1e-4)
            p.add_argument('--workers', type=int, default=0)
            p.add_argument('--temporal-weight', type=float, default=.5)
            p.add_argument('--change-weight', type=float, default=.1)
        elif name == 'bench':
            p.add_argument('--repeats', type=int, default=3)
        elif name == 'predict':
            p.add_argument('--reference', help='First-frame positive mask')
            p.add_argument('--negative', help='First-frame distractor mask')
            p.add_argument('--corrections', help='Directory of replacement masks named after input frame stems')
            p.add_argument('--reset-at', nargs='+', type=int, help='Zero-based shot boundary indices')
            p.add_argument('--save-video', action='store_true', help='Also encode alpha preview as alpha.mp4')
            p.add_argument('--fps', type=float, default=30, help='Preview output frame rate')
    return root


def options(args):
    cfg = VideoOptions.read(args.config)

    def override(section, **extra):
        overrides = {k: getattr(args, k, None) for k in vars(section)}
        overrides.update(extra)
        return replace(section, **{k: v for k, v in overrides.items() if v is not None})

    return VideoOptions(override(cfg.image), override(cfg.object_memory, enabled=args.object_memory),
                        override(cfg.temporal_memory, enabled=args.temporal_memory))


def main():
    args = parser().parse_args()
    opts = options(args)
    if getattr(args, 'first_gt', False) and not opts.object_memory.enabled:
        raise ValueError('--first-gt requires object memory')
    if getattr(args, 'limit', None) is not None and args.limit < 1:
        raise ValueError('Use a positive --limit')
    if getattr(args, 'repeats', 1) < 1 or getattr(args, 'fps', 30) <= 0:
        raise ValueError('Use positive --repeats and --fps')
    if getattr(args, 'precision', 'fp32') != 'fp32' and not args.device.startswith('cuda'):
        raise ValueError('Use --precision fp32 for CPU')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cv2.setNumThreads(1)
    if args.command == 'train':
        return train(args, opts)
    if args.command == 'export':
        path = Path(args.out)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_model(load_model(opts, args.ckpt), path, bf16=args.bf16)
        print(f'{path}: {path.stat().st_size} bytes')
        return
    if args.command == 'profile':
        result = profile(load_model(opts, args.ckpt).eval())
    elif args.command == 'bench':
        result = bench(args, opts)
    elif args.command == 'eval':
        result = evaluate(args, opts)
    else:
        result = predict(args, opts)
    result.update(config=asdict(opts))
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.out and args.command != 'predict':
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
