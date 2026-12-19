"""Run BiRefNet-V2 in float16: rescale the weights of a loaded model so that its activations stay in the float16 range
(the gate logits of the decoder may still overflow: they only feed a sigmoid, which then gives exactly 0 or 1).

    from fp16_safe import make_fp16_safe
    model = make_fp16_safe(model).half()          # model: an official BiRefNet-V2 loaded with from_pretrained
    pred = model(x.half())[-1].sigmoid()           # x: 1 x 3 x H x W, preprocessed as usual

The model code and the released weights stay as they are; this file only depends on torch. In float32, the DINOv3
backbone carries values of about 1.4e5 in its residual stream and a few decoder convolutions reach 1e5 to 1e7, beyond
the float16 maximum 65504. Exact reparameterization (the same function in exact arithmetic, all factors powers of 2):
- backbone: residual stream / s (patch embedding and prefix tokens / s, layer scales folded into the output projection
  of every block, LayerNorm eps / s^2); the squeeze block carries the scale and the lateral convolutions undo it;
- each decoder convolution whose output only feeds a LayerNorm: weights / t (LayerNorm eps / t^2).
The factors of the official models are in their config.json (`fp16_rescaling`); for other weights, compute them:

    python fp16_safe.py --model <repo id or local copy> --images <calibration images> [--out factors.json]
"""
import argparse
import copy
import json
import math
import types

import torch
import torch.nn as nn

TARGET = 4096.0  # largest magnitude kept after rescaling: 16x below the float16 maximum (65504)


def plain_forward(model, x):
    """model.forward without its bfloat16 autocast and float16 check: runs in the dtype of the weights and the input.
    Returns the B x 1 x H x W logit map."""
    cfg = model.config
    x_bb = model._resize_to(x, cfg.size)
    x_ir = model._resize_to(x, cfg.ir_size)
    x1, x2, x3, x4 = model.bb(x_bb)
    if cfg.squeeze_block:
        x4 = model.squeeze_module(x4)
    return model.decoder([x_ir, x1, x2, x3, x4])[-1]


def pow2_at_least(v):
    return 2.0 ** math.ceil(math.log2(v)) if v > 1 else 1.0


def _tensors(out):
    if torch.is_tensor(out):
        return [out]
    if isinstance(out, (list, tuple)):
        return [t for o in out for t in _tensors(o)]
    return []


@torch.no_grad()
def measure(model, inputs):
    """Max |output| of every module over the inputs (forward without autocast)."""
    peak, hooks = {}, []
    for name, module in model.named_modules():
        if not name:
            continue

        def hook(_, __, out, name=name):
            ts = [t for t in _tensors(out) if t.is_floating_point()]
            if ts:
                peak[name] = max(peak.get(name, 0.0), max(float(t.detach().abs().max()) for t in ts))
        hooks.append(module.register_forward_hook(hook))
    try:
        for x in inputs:
            plain_forward(model, x)
    finally:
        for h in hooks:
            h.remove()
    return peak


def _layernorm(norm):
    """The nn.LayerNorm of a norm layer built by build_norm_layer('LN') (or the LayerNorm itself)."""
    if isinstance(norm, nn.LayerNorm):
        return norm
    lns = [m for m in norm.children() if isinstance(m, nn.LayerNorm)] if isinstance(norm, nn.Sequential) else []
    return lns[0] if len(lns) == 1 else None


def conv_layernorm_pairs(model):
    """{conv module name: (conv, LayerNorm)} for the decoder convolutions whose output only feeds that LayerNorm."""
    pairs = {}
    for name, module in model.decoder.named_modules():
        prefix = f'decoder.{name}.' if name else 'decoder.'
        if isinstance(module, nn.Sequential):
            kids = list(module.children())
            for i in range(len(kids) - 1):
                ln = _layernorm(kids[i + 1])
                if isinstance(kids[i], nn.Conv2d) and ln is not None:
                    pairs[f'{prefix}{i}'] = (kids[i], ln)
        for conv_attr, norm_attr in (('conv_in', 'norm_in'), ('atrous_conv', 'norm'), ('conv1', 'norm1'), ('proj', 'norm')):
            conv, norm = getattr(module, conv_attr, None), getattr(module, norm_attr, None)
            ln = _layernorm(norm) if norm is not None else None
            if isinstance(conv, nn.Conv2d) and ln is not None:
                pairs[f'{prefix}{conv_attr}'] = (conv, ln)
    return pairs


def _fold_scale(linear, gamma, s):
    g = (gamma.detach() if gamma is not None else torch.ones(linear.out_features, device=linear.weight.device)) / s
    linear.weight.mul_(g[:, None])
    if linear.bias is not None:
        linear.bias.mul_(g)


@torch.no_grad()
def rescale_backbone(model, s):
    """Residual stream of the DINOv3 backbone / s; the decoder still receives exactly the original features."""
    eva = model.bb.model
    if not isinstance(eva.norm_pre, nn.Identity) or getattr(eva, 'pos_embed', None) is not None:
        raise NotImplementedError('backbone with a pre-norm or an absolute position embedding')
    eva.patch_embed.proj.weight.div_(s)
    eva.patch_embed.proj.bias.div_(s)
    for token in ('cls_token', 'reg_token'):
        if getattr(eva, token, None) is not None:
            getattr(eva, token).div_(s)
    for blk in eva.blocks:
        blk.norm1.eps /= s * s
        blk.norm2.eps /= s * s
        _fold_scale(blk.attn.proj, blk.gamma_1, s)
        _fold_scale(blk.mlp.fc2, blk.gamma_2, s)
        blk.gamma_1, blk.gamma_2 = None, None
    # The squeeze blocks run on x4 / s and return their output / s; the lateral convolutions undo the scale.
    if model.config.squeeze_block:
        for blk in model.squeeze_module:
            if not isinstance(blk.shortcut, nn.Identity):
                raise NotImplementedError('squeeze block with a projection shortcut')
            blk.conv_in.bias.div_(s)
            _layernorm(blk.norm_in).eps /= s * s
            ln_out = _layernorm(blk.norm_out)
            ln_out.weight.div_(s)
            ln_out.bias.div_(s)
    for neck in model.decoder.pyramid_necks:
        neck.conv.weight.mul_(s)


@torch.no_grad()
def rescale_conv_before_layernorm(conv, ln, t):
    conv.weight.div_(t)
    if conv.bias is not None:
        conv.bias.div_(t)
    ln.eps /= t * t


def residual_stream_peak(peak):
    """Largest magnitude in the backbone residual stream (block outputs, branch outputs, patch embedding)."""
    keys = [k for k in peak if k.startswith('bb.model.blocks.') and (k.count('.') == 3 or k.endswith(('drop_path1', 'drop_path2')))]
    keys += [k for k in peak if k == 'bb.model.patch_embed']
    return max(peak[k] for k in keys)


def choose_scales(model, inputs):
    """Rescaling factors for make_fp16_safe from the float32 magnitudes of `model` on calibration `inputs`."""
    probe = copy.deepcopy(model)
    s = pow2_at_least(residual_stream_peak(measure(probe, inputs)) / TARGET)
    rescale_backbone(probe, s)
    peak = measure(probe, inputs)
    convs = {name: pow2_at_least(peak[name] / TARGET) for name in conv_layernorm_pairs(probe) if peak.get(name, 0) > TARGET}
    return {'backbone_residual_stream': s, 'conv_before_layernorm': convs}


def _forward_any_precision(self, x):
    """float16 input -> the plain forward in float16; anything else -> the original forward."""
    if x.dtype == torch.float16:
        return [plain_forward(self, x).float()]
    return type(self).forward(self, x)


def make_fp16_safe(model, scales=None):
    """A rescaled float32 copy of `model` that computes the same function and can run in float16 (call .half() on it).
    scales: from choose_scales; by default the `fp16_rescaling` entry of the model's config.json."""
    scales = scales or getattr(model.config, 'fp16_rescaling', None)
    if not scales:
        raise ValueError('no rescaling factors: pass `scales`, or compute them with `python fp16_safe.py`')
    model = copy.deepcopy(model).float()   # after model.bfloat16(), the rescaling would round
    rescale_backbone(model, scales['backbone_residual_stream'])
    pairs = conv_layernorm_pairs(model)
    for name, t in scales['conv_before_layernorm'].items():
        rescale_conv_before_layernorm(*pairs[name], t)
    model.forward = types.MethodType(_forward_any_precision, model)
    return model


def main():
    import numpy as np
    from PIL import Image
    from transformers import AutoModelForImageSegmentation
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--images', nargs='+', required=True, help='calibration images (10 to 20 varied images are enough)')
    ap.add_argument('--out')
    args = ap.parse_args()
    model = AutoModelForImageSegmentation.from_pretrained(args.model, trust_remote_code=True).float().eval().cuda()
    mean, std = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    inputs = []
    for path in args.images:
        image = Image.open(path).convert('RGB').resize(tuple(model.config.size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
        inputs.append(((x - mean) / std).unsqueeze(0).cuda())
    scales = choose_scales(model, inputs)
    print(json.dumps(scales, indent=1))
    if args.out:
        json.dump(scales, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
