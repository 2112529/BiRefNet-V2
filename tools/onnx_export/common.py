"""Shared helpers for converting BiRefNet-V2: load an official model, preprocess images, compare maps (no torch import,
so the ONNX-only paths run without PyTorch)."""
import json
import os

import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_NAME = 'input_image'    # the names of the BiRefNet (v1) ONNX models of the Hugging Face community,
OUTPUT_NAME = 'output_image'  # so code written for those only needs a new model name


def load_model(repo, device='cpu'):
    """An official BiRefNet-V2 model (Hugging Face repo id or local copy of one), in float32 and eval mode."""
    from transformers import AutoModelForImageSegmentation
    model = AutoModelForImageSegmentation.from_pretrained(repo, trust_remote_code=True)
    return model.float().eval().to(device)


def preprocess(path, size_wh):
    """The preprocessing of the model cards: bilinear resize to config.size, scale to [0, 1], ImageNet mean and std.
    Returns a 1 x 3 x H x W float32 array."""
    image = Image.open(path).convert('RGB').resize(tuple(size_wh), Image.BILINEAR)
    x = np.asarray(image, dtype=np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def sigmoid_np(logits):
    return 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))


def compare_maps(pred, ref):
    """Agreement of two logit maps of the same image: probability-map errors and the IoU of the 0.5-thresholded masks."""
    finite = bool(np.isfinite(pred).all())
    p, r = sigmoid_np(pred), sigmoid_np(ref)
    a, b = p > 0.5, r > 0.5
    union = np.logical_or(a, b).sum()
    return {
        'finite': finite,
        'prob_max_abs_diff': float(np.abs(p - r).max()) if finite else float('nan'),
        'prob_mean_abs_diff': float(np.abs(p - r).mean()) if finite else float('nan'),
        'mask_iou': float(np.logical_and(a, b).sum() / union) if union else 1.0,
    }


def load_samples(samples_json, split):
    """(image path, ground-truth path) pairs of one split of a samples file written by the sampling step."""
    spec = json.load(open(samples_json))
    return [(os.path.join(spec['root'], s['image']), os.path.join(spec['root'], s['gt'])) for s in spec[split]]
