from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def files(root):
    root = Path(root)
    paths = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError(f'Empty input or duplicate basenames in {root}')
    return paths


def read(path, gray=False):
    x = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if x is None:
        raise ValueError(f'Cannot decode {path}')
    return x


def resize(x, size):
    return cv2.resize(x, (size, size), interpolation=cv2.INTER_LINEAR) if size else x


def normalize(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
    return x.sub_(x.new_tensor([.485, .456, .406])[:, None, None]).div_(
        x.new_tensor([.229, .224, .225])[:, None, None])


def inputs(image, options):
    batch = {'x': normalize(resize(image, options.size))}
    if options.hr_refine:
        batch['original'] = normalize(resize(image, options.detail_size))
    return batch


class Pairs(Dataset):
    """One homogeneous supervision type per loader. Never binarize alpha."""
    def __init__(self, root, options, alpha, limit=None):
        root = Path(root)
        images = files(root / 'im')
        masks = {p.stem: p for p in files(root / 'gt')}
        if {p.stem for p in images} != masks.keys():
            raise ValueError(f'Images and targets differ in {root}')
        self.pairs = [(p, masks[p.stem]) for p in images[:limit]]
        self.opts = options
        self.alpha = alpha

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        im, gt = self.pairs[index]
        image, target = read(im), read(gt, gray=True)
        if self.alpha and image.shape[:2] != target.shape:
            raise ValueError(f'Alpha and RGB sizes differ for {im}')
        if np.random.rand() < .5:
            image, target = cv2.flip(image, 1), cv2.flip(target, 1)
        size = self.opts.detail_size if self.alpha and self.opts.hr_refine else self.opts.size
        batch = inputs(image, self.opts) if self.alpha else {'x': normalize(resize(image, size))}
        batch['target'] = torch.from_numpy(resize(target, size)).float()[None] / 255
        return batch
