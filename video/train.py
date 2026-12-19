"""Train with a causal unroll. The only target allowed as model input is the initial mask."""
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from matting.train import objective
from .data import Clips
from .model import load_model, save_model


def trainable(model, parts):
    model.train().requires_grad_(False)
    for child in model.children():
        child.eval()
    for name in parts:
        if name == 'shallow':
            modules = [model.base.decoder.decoder_blocks[3], model.base.decoder.alpha_head,
                       model.base.decoder.conv_out1]
        else:
            modules = [getattr(model, name)]
        for module in modules:
            if module is None:
                raise ValueError(f'{name} is disabled')
            module.train().requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def sequence_loss(model, batch, task, first_gt, temporal_weight, change_weight):
    """One loss per clip. All future reads use predictions, never future labels."""
    alpha = task == 'alpha'
    state = prev_error = prev_gt = None
    total = 0.
    for i in range(batch['x'].shape[1]):
        target = batch['target'][:, i]
        original = batch['original'][:, i] if 'original' in batch else None
        ref = (target > .5).float() if first_gt and i == 0 else None
        result, state = model(batch['x'][:, i], state, original=original, reference=ref)
        if not alpha:
            target = (target >= .5).float()
        spatial = objective(result, target, alpha, model.options.image)
        error = result['alpha' if alpha else 'seg'].float().sigmoid() - target
        loss = spatial
        if result['visibility'] is not None:
            visible = (target.amax((2, 3)) > .5).float()
            loss = loss + .1 * F.binary_cross_entropy_with_logits(result['visibility'].float(), visible)
        if i:
            # Penalize incorrect motion, not the motion itself.
            loss = loss + temporal_weight * (error - prev_error).abs().mean()
            if result.get('change') is not None:
                logits = result['change'].float()
                delta = F.adaptive_avg_pool2d((target - prev_gt).abs(), logits.shape[-2:])
                loss = loss + change_weight * F.binary_cross_entropy_with_logits(logits, (delta > .01).float())
        total = total + loss
        prev_error, prev_gt = error, target
    return total / batch['x'].shape[1]


def train(args, opts):
    if args.length < 2 or min(args.lr, args.batch_size, args.epochs) <= 0:
        raise ValueError('Use length >= 2, positive lr, batch-size and epochs')
    if opts.image.hr_refine and not opts.image.detail_size and args.batch_size != 1:
        raise ValueError('Native-resolution refinement requires batch size one')
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.glob('*.pth')):
        raise FileExistsError('Choose a fresh directory for training')
    cuda = torch.device(args.device).type == 'cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats(args.device)
    model = load_model(opts, args.ckpt, init=args.init).to(args.device)
    parts = args.parts or [k for k in ('objects', 'temporal') if getattr(model, k) is not None]
    if not parts:
        raise ValueError('Select a memory or request --parts shallow')
    params = trainable(model, parts)
    optim = torch.optim.AdamW(params, lr=args.lr)
    loader = DataLoader(Clips(args, opts.image), batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers)
    (folder / 'run.json').write_text(json.dumps(dict(args=vars(args), config=asdict(opts)), indent=2))
    print('Training', parts, sum(p.numel() for p in params), 'parameters', flush=True)
    for epoch in range(1, args.epochs + 1):
        for step, batch in enumerate(loader):
            batch = {k: v.to(args.device) for k, v in batch.items()}
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.precision == 'autocast'):
                loss = sequence_loss(model, batch, args.task, args.first_gt, args.temporal_weight, args.change_weight)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optim.step()
            if step % 10 == 0:
                print(f'epoch={epoch} step={step} loss={loss.item():.6f} norm={norm.item():.6f}', flush=True)
            if args.limit and step + 1 >= args.limit:
                break
        save_model(model, folder / f'epoch_{epoch}.pth')
        if cuda:
            peak = dict(epoch=epoch, allocated_MB=torch.cuda.max_memory_allocated(args.device) / 1e6,
                        reserved_MB=torch.cuda.max_memory_reserved(args.device) / 1e6)
            (folder / 'peak.json').write_text(json.dumps(peak, indent=2))
            print(peak, flush=True)
