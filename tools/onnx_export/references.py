"""Cache the evaluation inputs and the PyTorch reference outputs every converted model is compared with.

    python references.py --model <repo id or local copy> --samples samples.json --cache <dir>

Writes <cache>/inputs_<W>x<H>/<i>.npy (preprocessed float32 inputs, shared by all models of that size) and
<cache>/<model>/fp32/<i>.npy, <cache>/<model>/bf16/<i>.npy (logit maps): fp32 = the float32 forward on the GPU with
TF32 off; bf16 = the official forward (bfloat16 autocast on the GPU), i.e. what the PyTorch users of the model get.
"""
import argparse
import os

import numpy as np
import torch

from common import load_model, load_samples, preprocess
from fp16_safe import plain_forward


def inputs_dir(cache, size_wh):
    return os.path.join(cache, f'inputs_{size_wh[0]}x{size_wh[1]}')


def model_name(repo):
    return os.path.basename(os.path.normpath(repo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--samples', required=True)
    ap.add_argument('--cache', required=True)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.model, 'cuda')
    ind = inputs_dir(args.cache, model.config.size)
    out = os.path.join(args.cache, model_name(args.model))
    for d in (ind, os.path.join(out, 'fp32'), os.path.join(out, 'bf16')):
        os.makedirs(d, exist_ok=True)
    for i, (image, _) in enumerate(load_samples(args.samples, 'evaluation')):
        ip = os.path.join(ind, f'{i:02d}.npy')
        if not os.path.exists(ip):
            np.save(ip, preprocess(image, model.config.size))
        x = torch.from_numpy(np.load(ip)).cuda()
        with torch.no_grad():
            np.save(os.path.join(out, 'fp32', f'{i:02d}.npy'), plain_forward(model, x).float().cpu().numpy())
            np.save(os.path.join(out, 'bf16', f'{i:02d}.npy'), model(x)[-1].float().cpu().numpy())
    print(f'{model_name(args.model)}: references of {i + 1} images in {out}')


if __name__ == '__main__':
    main()
