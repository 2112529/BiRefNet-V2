"""Streaming frame readers, paired clip datasets and consistent foreground compositing."""
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from matting.data import files, inputs, read, resize


def ordered(folder):
    return sorted(files(folder), key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', p.name)])


def frames(path):
    path = Path(path)
    if path.is_dir():
        for file in ordered(path):
            yield file.stem, read(file)
    else:
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f'Cannot open {path}')
            index = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield f'{index:06}', frame
                index += 1
        finally:
            cap.release()


def sequences(root, split=None, seq=None):
    root = Path(root)
    image, label = ('im', 'gt') if (root / 'im').is_dir() else ('fgr', 'matte')
    if seq and split:
        raise ValueError('Use only one of --seq and --split')
    if split:
        names = [s.strip() for s in Path(split).read_text().splitlines() if s.strip()]
    elif seq:
        names = [seq]
    else:
        names = sorted(p.name for p in (root / image).iterdir() if p.is_dir())
    if not names or len(names) != len(set(names)):
        raise ValueError('No clips or duplicate clip ids')
    for name in names:
        if name in ('.', '..') or Path(name).name != name:
            raise ValueError(f'Expected a clip id: {name}')
        rgb = ordered(root / image / name)
        gt = {p.stem: p for p in files(root / label / name)}
        if {p.stem for p in rgb} != gt.keys():
            raise ValueError(f'Unpaired frames in {name}')
        yield name, [(p, gt[p.stem]) for p in rgb]


def pair(paths, background, binary=False):
    rgb, gt = read(paths[0]), read(paths[1], gray=True)
    if binary and gt.max() == 1:
        gt = gt * 255
    if rgb.shape[:2] != gt.shape:
        raise ValueError(f'Inconsistent target size: {paths[0]}')
    if background is not None:
        a = gt[..., None].astype(np.float32) / 255.
        bg = cv2.resize(background, gt.shape[::-1])
        rgb = np.rint(rgb * a + bg * (1 - a)).astype(np.uint8)
    return rgb, gt


def background_files(args):
    if args.background:
        if args.task != 'alpha':
            raise ValueError('--background is for straight foreground + alpha only')
        path = Path(args.background)
        return ordered(path) if path.is_dir() else [path]
    if args.task == 'alpha' and (Path(args.data) / 'fgr').is_dir() and not args.composited:
        raise ValueError('For fgr/matte specify --background or confirm --composited')
    return []


class Clips(Dataset):
    """Each item is one contiguous clip. No per-frame augmentation jitter."""
    def __init__(self, args, image):
        self.image = image
        self.length = args.length
        self.alpha = args.task == 'alpha'
        self.bg = background_files(args)
        self.clips = [rows for _, rows in sequences(args.data, args.split, args.seq)
                      if len(rows) >= args.length]
        if not self.clips:
            raise ValueError('No training clips long enough')

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        rows = self.clips[index]
        start = np.random.randint(len(rows) + 1 - self.length)
        bg = read(self.bg[np.random.randint(len(self.bg))]) if self.bg else None
        flip = np.random.rand() < .5
        frames = []
        for item in rows[start:start + self.length]:
            rgb, gt = pair(item, bg, binary=not self.alpha)
            if flip:
                rgb, gt = cv2.flip(rgb, 1), cv2.flip(gt, 1)
            data = inputs(rgb, self.image) if self.alpha else inputs_main(rgb, self.image.size)
            size = self.image.detail_size if self.alpha and self.image.hr_refine else self.image.size
            data['target'] = torch.from_numpy(resize(gt, size))[None].float() / 255.
            frames.append(data)
        return {k: torch.stack([f[k] for f in frames]) for k in frames[0]}


def inputs_main(rgb, size):
    from matting.data import normalize
    return {'x': normalize(resize(rgb, size))}
