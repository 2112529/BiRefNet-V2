"""One causal step per call. Call with state=None for every new clip."""
from dataclasses import dataclass, asdict

import torch
from torch import nn
import torch.nn.functional as F

from matting.model import build
from utils import check_state_dict
from .memory import ObjectMemory, ObjectState, TemporalMemory


@dataclass
class State:
    frame: int = 0
    objects: ObjectState = None
    detail: torch.Tensor = None
    prior: torch.Tensor = None

    def detached(self):
        obj = None if self.objects is None else ObjectState(**{
            k: v.detach() for k, v in vars(self.objects).items()})
        return State(self.frame, obj, None if self.detail is None else self.detail.detach(),
                     None if self.prior is None else self.prior.detach())

    def nbytes(self):
        arrays = [self.prior, self.detail]
        if self.objects is not None:
            arrays.extend(vars(self.objects).values())
        return sum(x.numel() * x.element_size() for x in arrays if x is not None)


class VideoModel(nn.Module):
    def __init__(self, options):
        super().__init__()
        self.options = options
        self.base = build(options.image)
        self.objects = ObjectMemory(options.object_memory) if options.object_memory.enabled else None
        self.temporal = TemporalMemory(options.temporal_memory) if options.temporal_memory.enabled else None

    def forward(self, x, state=None, original=None, reference=None, negative=None):
        """RGB is normalized as in the image model. Reference/negative are Bx1xHxW in [0,1]."""
        n = self.options.image.size
        if x.ndim != 4 or x.shape[1:] != (3, n, n):
            raise ValueError('Resize the main RGB input to the configured size')
        for prompt in (reference, negative):
            if prompt is not None and (prompt.ndim != 4 or prompt.shape[:2] != (x.size(0), 1)):
                raise ValueError('Provide a Bx1xHxW mask with one entry per RGB image')
        if negative is not None and reference is None:
            raise ValueError('A negative mask requires a positive reference')
        if reference is not None and self.objects is None:
            raise ValueError('Enable object memory for a specified target')
        if state is None or reference is not None:
            state = State()
        if state.prior is not None and state.prior.size(0) != x.size(0):
            raise ValueError('Reset state when batch size changes')
        x = x.to(dtype=self.base.decoder.conv_out1[0].weight.dtype)
        x1, x2, x3, x4 = self.base.forward_enc(x)
        bias = bank = visible = written = None
        if self.objects is not None:
            keys, bank, bias, visible, scores = self.objects(x4, state.objects, state.prior, reference, negative)
        if hasattr(self.base, 'squeeze_module'):
            x4 = self.base.squeeze_module(x4)
        temporal = None if self.temporal is None else (self.temporal, state.detail, state.prior)
        output = self.base.decoder([x, x1, x2, x3, x4], return_heads=True, object_bias=bias,
                                   original=original, temporal=temporal)
        detail = output.pop('detail', None)
        if self.objects is None and self.temporal is None:
            output.update(visibility=None, wrote=None)
            return output, State(state.frame + 1)
        mask = output['seg'].detach().float().sigmoid()
        if self.objects is not None:
            bank, written = self.objects.update(keys, bank, mask, visible, scores, state.frame)
            if self.options.object_memory.suppress_absent and not self.training:
                initialized = bank.anchor.abs().sum((1, 2)) > 0
                lost = ((bank.misses >= 2) & initialized[:, None])[:, :, None, None]
                for name in ('seg', 'coarse_alpha', 'alpha'):
                    output[name] = output[name].masked_fill(lost, -20)
                mask = mask.masked_fill(lost, 0)
                if detail is not None:
                    detail = detail.masked_fill(lost, 0)
        prior = F.adaptive_avg_pool2d(mask if reference is None else reference.float(), n // 4).to(x4.dtype)
        output.update(visibility=visible, wrote=written)
        return output, State(state.frame + 1, bank, detail, prior)


def load_model(opts, path, init=False):
    """Only --init during training may add missing, whole memory modules."""
    model = VideoModel(opts)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if 'video' in saved:
        weights = saved['video']
        for name in ('objects', 'temporal'):
            module = getattr(model, name)
            if module is None:  # allow a full checkpoint to run a subset ablation
                weights = {k: v for k, v in weights.items() if not k.startswith(name + '.')}
            elif init and not any(k.startswith(name + '.') for k in weights):
                weights.update({name + '.' + k: v for k, v in module.state_dict().items()})
        model.load_state_dict(weights, strict=True)
    else:
        if not init and (model.objects is not None or model.temporal is not None):
            raise ValueError('Image checkpoint has no video weights. Use --init in train or disable memories.')
        model.base.load_state_dict(check_state_dict(saved), strict=True)
    return model


def save_model(model, path, bf16=False):
    weights = model.state_dict()
    if bf16:
        weights = {k: v.bfloat16() if v.is_floating_point() else v for k, v in weights.items()}
    torch.save({'video': weights, 'config': asdict(model.options)}, path)
