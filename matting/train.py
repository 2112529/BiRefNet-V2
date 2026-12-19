"""Small single-device fine-tuning baseline, separate from upstream pretraining."""
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import Pairs
from .model import load


def alpha_loss(logits, target):
    prediction = logits.float().sigmoid()
    error = (prediction - target).abs()
    transition = (target > .01) & (target < .99)
    soft = (error * transition).sum() / transition.sum().clamp_min(1)
    grad = sum(F.l1_loss(prediction.diff(dim=dim), target.diff(dim=dim)) for dim in (-2, -1))
    return error.mean() + soft + .5 * grad


def objective(result, target, alpha, options):
    if not alpha:
        logits = result['seg'].float()
        mask = (target >= .5).float()
        p = logits.sigmoid()
        inter = (p * mask).sum((2, 3))
        union = (p + mask - p * mask).sum((2, 3))
        return F.binary_cross_entropy_with_logits(logits, mask) + 1 - ((inter + 1) / (union + 1)).mean()
    loss = alpha_loss(result['alpha' if options.dual_head else 'seg'], target)
    if options.hr_refine:
        coarse = result['coarse_alpha']
        loss = loss + .25 * alpha_loss(coarse, F.interpolate(target, coarse.shape[-2:], mode='area'))
    return loss


def trainable(model, stage, options):
    # Frozen layers must also keep their running statistics.
    model.eval().requires_grad_(False)
    if stage == 'refine':
        layers = [model.decoder.refiner]
    elif stage == 'alpha' and options.dual_head:
        layers = [model.decoder.alpha_head]
    else:
        layers = [model.decoder]
    for layer in layers:
        layer.train().requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def stream(loader):
    while True:
        yield from loader


def train(args, opts):
    stage = args.stage
    if stage == 'seg' and opts.dual_head:
        raise ValueError('Start segmentation with --no-dual-head')
    if stage == 'alpha' and opts.hr_refine:
        raise ValueError('Train the coarse alpha head first with --no-hr-refine')
    if stage == 'joint' and not opts.dual_head:
        raise ValueError('joint requires --dual-head')
    if stage == 'refine' and not opts.hr_refine:
        raise ValueError('refine requires --hr-refine and a dual checkpoint')
    if opts.hr_refine and opts.detail_size == 0 and args.batch_size != 1:
        raise ValueError('Native-size training requires --batch-size 1')
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        raise ValueError('epochs, batch-size and lr must be positive')
    torch.manual_seed(args.seed)
    loaders = {}
    kinds = ['alpha', 'seg'] if stage == 'joint' else ['seg' if stage == 'seg' else 'alpha']
    for kind in kinds:
        path = getattr(args, kind + '_data')
        if not path:
            raise ValueError(f'Missing --{kind}-data for {stage}')
        ds = Pairs(path, opts, kind == 'alpha', args.limit)
        loaders[kind] = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                   num_workers=args.workers, pin_memory=args.device.startswith('cuda'))
    model = load(opts, args.ckpt, stage).to(args.device)
    params = trainable(model, stage, opts)
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run.json').exists() or any(out.glob('epoch_*.pth')):
        raise FileExistsError(f'Choose a new run directory to protect existing checkpoints: {out}')
    settings = dict(options=asdict(opts), **vars(args))
    (out / 'run.json').write_text(json.dumps(settings, indent=2))
    print(f'{stage}: {sum(p.numel() for p in params):,} trainable parameters')
    for epoch in range(1, args.epochs + 1):
        # A joint epoch covers the alpha loader once and cycles DIS as needed.
        batches = {k: stream(v) for k, v in loaders.items()}
        for step in range(len(loaders[kinds[0]])):
            for kind in kinds:
                batch = {k: v.to(args.device, non_blocking=True) for k, v in next(batches[kind]).items()}
                target = batch.pop('target')
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.precision == 'autocast'):
                    if kind == 'seg':
                        # Avoid evaluating the native refiner on segmentation-only batches.
                        result = model(**batch, return_heads=True, seg_only=True)
                    else:
                        result = model(**batch, return_heads=True)
                    loss = objective(result, target, kind == 'alpha', opts)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                if step % 25 == 0:
                    print(f'epoch={epoch} step={step} task={kind} loss={loss.item():.6f}', flush=True)
        path = out / f'epoch_{epoch}.pth'
        torch.save(model.state_dict(), path)
        print('saved', path, flush=True)
