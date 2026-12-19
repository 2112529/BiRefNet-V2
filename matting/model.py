"""S+ presets and explicit checkpoint transitions for staged fine-tuning."""
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from configs.config import config
from configs.model import ConfigModel
from models.birefnet_v2 import BiRefNetV2
from utils import check_state_dict


@dataclass(frozen=True)
class Options:
    size: int = 512
    dual_head: bool = True
    hr_refine: bool = False
    detail_size: int = 0  # 0 keeps native dimensions, positive sets a square RGB input

    def __post_init__(self):
        if type(self.dual_head) is not bool or type(self.hr_refine) is not bool:
            raise ValueError("dual_head and hr_refine must be booleans")
        if self.hr_refine and not self.dual_head:
            raise ValueError("hr_refine requires dual_head")
        if self.size < 32 or self.size % 32 or self.detail_size < 0:
            raise ValueError("size must be a positive multiple of 32, detail_size >= 0")

    @classmethod
    def read(cls, args):
        fields = json.loads(Path(args.config).read_text())
        for key in cls.__annotations__:
            value = getattr(args, key, None)
            if value is not None:
                fields[key] = value
        return cls(**fields)


def build(options):
    # Upstream modules share a process-wide config. Set the backbone before
    # deriving its output channels, layer indices and optimizer settings.
    vars(config).update(vars(ConfigModel(config, backbone='dino_v3_s_plus')))
    config.size = config.ir_size = config.or_size = config.max_size = (options.size,) * 2
    config.dual_head = options.dual_head
    config.hr_refine = options.hr_refine
    return BiRefNetV2(bb_pretrained=False)


def load(options, checkpoint, stage=None):
    model = build(options)
    state = check_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    missing, extra = model.load_state_dict(state, strict=False)
    # Only whole new modules may be absent at a training stage transition.
    allowed = set()
    if stage in ('alpha', 'joint') and options.dual_head:
        if not any(k.startswith('decoder.alpha_head.') for k in state):
            allowed.update('decoder.alpha_head.' + k for k in model.decoder.alpha_head.state_dict())
            model.decoder.alpha_head.load_state_dict(model.decoder.conv_out1[0].state_dict())
    if stage in ('refine', 'joint') and options.hr_refine:
        if not any(k.startswith('decoder.refiner.') for k in state):
            allowed.update('decoder.refiner.' + k for k in model.decoder.refiner.state_dict())
    if set(missing) != allowed or extra:
        raise ValueError(f"Checkpoint/config mismatch: missing={missing}, unexpected={extra}")
    return model
