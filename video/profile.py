"""Count a first step and warm read/write steps. Time a real predecoded clip on CUDA."""
from dataclasses import asdict
import gc
from itertools import islice
import statistics
import time

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from .data import frames
from .model import load_model


@torch.no_grad()
def profile(model):
    cfg = model.options
    n = cfg.image.size
    if cfg.image.hr_refine and not cfg.image.detail_size:
        raise ValueError('Use a fixed --detail-size for synthetic profile')
    x = torch.randn(1, 3, n, n)
    original = torch.randn(1, 3, cfg.image.detail_size, cfg.image.detail_size) if cfg.image.hr_refine else x
    params = {k: sum(p.numel() for p in m.parameters()) for k, m in model.named_children()}
    result = dict(config=asdict(cfg), parameters=params, total=sum(params.values()))
    state = None
    for key, index in [('first', 0), ('read', 1), ('write_candidate', cfg.object_memory.write_interval)]:
        if key == 'write_candidate' and (not index or model.objects is None):
            continue
        if state is not None:
            state.frame = index
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH), FlopCounterMode(display=False) as count:
            _, state = model(x, state, original=original)
        result[key] = dict(GFLOP=count.get_total_flops() / 1e9,
                           operators={str(k): v for k, v in count.get_flop_counts()['Global'].items()})
    return result


@torch.inference_mode()
def bench(args, cfg):
    if not args.device.startswith('cuda'):
        raise ValueError('Use CUDA for bench')
    if cfg.image.hr_refine and cfg.image.detail_size != cfg.image.size:
        raise ValueError('Use equal fixed image and detail sizes for the video benchmark')
    frames_bgr = [im for _, im in islice(frames(args.input), args.limit)]
    if len(frames_bgr) < 2:
        raise ValueError('At least two decoded frames required')
    device = torch.device(args.device)
    if device.index is not None:
        torch.cuda.set_device(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = load_model(cfg, args.ckpt).eval()
    if args.precision == 'bf16':
        model.bfloat16()
    model.to(device)
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)

    def step(frame, state):
        x = cv2.resize(frame, (cfg.image.size,) * 2)
        x = torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))[None].to(device).permute(0, 3, 1, 2).contiguous()
        x = x.float().div(255).sub(mean).div(std)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.precision == 'autocast'):
            pred, state = model(x, state)
        restored = [cv2.resize(pred[k][0, 0].float().sigmoid().cpu().numpy(), frame.shape[1::-1])
                    for k in ('seg', 'alpha')]
        return state, restored

    state = None
    for i in range(12):
        state, _ = step(frames_bgr[i % len(frames_bgr)], state)
    state = None
    results = []
    for _ in range(args.repeats):
        state = None
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for frame in frames_bgr:
            state, maps = step(frame, state)
        torch.cuda.synchronize(device)
        results.append(time.perf_counter() - start)
        if not all(np.isfinite(x).all() for x in maps):
            raise ValueError('Nonfinite output')
    elapsed = statistics.median(results)
    return dict(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), config=asdict(cfg),
                precision=args.precision, frames=len(frames_bgr), seconds=results, median_seconds=elapsed,
                fps=len(frames_bgr) / elapsed, allocated_MB=torch.cuda.max_memory_allocated(device) / 1e6,
                reserved_MB=torch.cuda.max_memory_reserved(device) / 1e6, state_bytes=state.nbytes())
