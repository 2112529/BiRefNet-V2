"""Stream masks at source resolution and evaluate sequences without carrying state across clips."""
from collections import defaultdict
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch

from matting.data import inputs, read
from matting.__main__ import alpha_scores, png
from .data import frames, sequences, pair, background_files, ordered
from .model import load_model


def mask(gray, device):
    # Accept both binary 0/1 and ordinary 8-bit masks.
    binary = gray > (0 if gray.max() <= 1 else 127)
    if not binary.any():
        raise ValueError('The specified reference mask is empty')
    return torch.from_numpy(binary)[None, None].to(device=device, dtype=torch.float32)


def inference_model(args, opts):
    model = load_model(opts, args.ckpt).eval()
    if args.precision == 'bf16':
        model.bfloat16()
    return model.to(args.device)


def step(args, model, frame, state, ref=None, neg=None):
    batch = inputs(frame, model.options.image)
    batch = {k: v[None].to(args.device) for k, v in batch.items()}
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.precision == 'autocast'):
        output, state = model(**batch, state=state, reference=ref, negative=neg)
    return output, state


def restore(logits, frame):
    array = logits[0, 0].float().sigmoid().cpu().numpy()
    if not np.isfinite(array).all():
        raise ValueError('Nonfinite prediction')
    return cv2.resize(array, frame.shape[1::-1], interpolation=cv2.INTER_LINEAR)


@torch.inference_mode()
def predict(args, opts):
    if args.negative and not args.reference:
        raise ValueError('--negative requires --reference')
    if (args.reference or args.corrections) and not opts.object_memory.enabled:
        raise ValueError('Enable object memory to provide masks')
    model = inference_model(args, opts)
    root = Path(args.out)
    for head in ('seg', 'alpha'):
        (root / head).mkdir(parents=True, exist_ok=True)
    corrections = {f.stem: f for f in ordered(args.corrections)} if args.corrections else {}
    reset = set(args.reset_at or [])
    state = writer = None
    count = 0
    try:
        for i, (name, frame) in enumerate(islice(frames(args.input), args.limit)):
            if i in reset:
                state = None
            path = corrections.pop(name, None)
            if i == 0 and args.reference:
                if path:
                    raise ValueError('Duplicate first frame reference')
                path = args.reference
            ref = mask(read(path, gray=True), args.device) if path else None
            neg = mask(read(args.negative, gray=True), args.device) if i == 0 and args.negative else None
            out, state = step(args, model, frame, state, ref, neg)
            for key in ('seg', 'alpha'):
                value = png(restore(out[key], frame))
                if not cv2.imwrite(str(root / key / (name + '.png')), value):
                    raise IOError(f'Failed to write {key} frame {name}')
            if args.save_video:
                if writer is None:
                    size = frame.shape[1::-1]
                    writer = cv2.VideoWriter(str(root / 'alpha.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                             args.fps, size)
                    if not writer.isOpened():
                        raise IOError('Unable to create mp4v output')
                if size != frame.shape[1::-1]:
                    raise ValueError('Preview video requires constant frame size')
                writer.write(cv2.cvtColor(value, cv2.COLOR_GRAY2BGR))
            count += 1
    finally:
        if writer is not None:
            writer.release()
    if not count or corrections:
        raise ValueError(f'Processed {count} frames, unused corrections: {list(corrections)}')
    return dict(frames=count, output=str(root), state_bytes=state.nbytes())


def seg_scores(pred, gt):
    """Region IoU and a boundary F proxy using a 0.8% diagonal tolerance."""
    p, g = pred >= .5, gt >= 128
    if not p.any() or not g.any():
        j = f = float(p.any() == g.any())
    else:
        j = (p & g).sum() / (p | g).sum()
        radius = int(np.ceil(.008 * np.hypot(*g.shape)))
        kernel = np.ones((3, 3), np.uint8)

        def contour(m):
            return m & ~cv2.erode(m.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                                  borderValue=0).astype(bool)

        a, b = contour(p), contour(g)

        def hits(edge, other):
            distance = cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            return (distance[edge] <= radius).mean()

        precision, recall = hits(a, b), hits(b, a)
        f = 2 * precision * recall / max(precision + recall, 1e-12)
    return dict(J=float(j), F_proxy=float(f), JF_proxy=float((j + f) / 2))


def dtssd(error, previous):
    if error.shape != previous.shape:
        raise ValueError('Temporal metrics require constant frame size')
    delta = np.subtract(error, previous, dtype=np.float32)
    return float(100 * np.sqrt(np.mean(np.square(delta), dtype=np.float64)))


def averages(rows):
    groups = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            groups[key].append(value)
    return {k: float(np.mean(v)) for k, v in groups.items()}


@torch.inference_mode()
def evaluate(args, opts):
    model = inference_model(args, opts)
    bg = background_files(args)
    clips = {}
    for idx, (name, rows) in enumerate(sequences(args.data, args.split, args.seq)):
        background = read(bg[idx % len(bg)]) if bg else None
        state = previous = previous_edge = None
        scored = []
        for i, item in enumerate(rows[:args.limit]):
            frame, gt = pair(item, background, binary=args.task == 'seg')
            ref = mask(gt, args.device) if args.first_gt and i == 0 else None
            out, state = step(args, model, frame, state, ref)
            if ref is not None:
                continue  # Skip both the supplied reference and transitions from that frame.
            pred = restore(out[args.task], frame)
            if args.task == 'alpha':
                scores = alpha_scores(pred, gt)
                error = pred - gt.astype(np.float32) / 255.
                edge = (gt > 2) & (gt < 253)
                if edge.any():
                    scores['edge_MAD_x1000'] = float(1000 * np.abs(error[edge]).mean())
            else:
                scores = seg_scores(pred, gt)
                error = (pred >= .5).astype(np.float32) - (gt >= 128)
                edge = cv2.morphologyEx((gt >= 128).astype(np.uint8), cv2.MORPH_GRADIENT,
                                        np.ones((5, 5), np.uint8)).astype(bool)
                if not (gt >= 128).any():
                    scores['absent_FP_frame'] = float((pred >= .5).any())
            if previous is not None:
                scores['dtSSD'] = dtssd(error, previous)
                band = edge | previous_edge
                if band.any():
                    scores['edge_dtSSD'] = dtssd(error[band], previous[band])
            scored.append(scores)
            previous, previous_edge = error, edge
        if not scored:
            raise ValueError(f'No frames to score in {name}')
        clips[name] = dict(frames=len(scored), transitions=len(scored) - 1, scores=averages(scored))
    return dict(task=args.task, first_gt=args.first_gt, clips=clips,
                macro=averages(c['scores'] for c in clips.values()))
