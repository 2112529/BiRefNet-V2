import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

from configs.config import config
from models.backbones.build_backbone import build_backbone
from models.modules.decoder_blocks import DEC_BLK_REGISTRY
from .decoder import Decoder
from utils import get_model_complexity, get_model_speed


class BiRefNetV2(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="birefnet-v2",
    repo_url="https://github.com/ZhengPeng7/BiRefNet-V2",
    tags=['Image Segmentation', 'Background Removal', 'Mask Generation', 'Dichotomous Image Segmentation', 'Camouflaged Object Detection', 'Salient Object Detection']
):
    def __init__(self, bb_pretrained=True):
        super().__init__()
        self.config = config
        self.epoch = 1
        self.bb = build_backbone(self.config.bb, pretrained=bb_pretrained)

        channels = self.config.lateral_channels_in_collection

        if self.config.squeeze_block:
            squeeze_cls_name = self.config.squeeze_block.split('_x')[0]
            squeeze_cls = DEC_BLK_REGISTRY[squeeze_cls_name]
            squeeze_num = int(self.config.squeeze_block.split('_x')[1])
            kwargs = {'aspp': True} if squeeze_cls_name == 'BasicDecBlk' else {}
            self.squeeze_module = nn.Sequential(*[
                squeeze_cls(channels[0], channels[0], **kwargs)
                for _ in range(squeeze_num)
            ])

        self.decoder = Decoder(channels)

        if self.config.freeze_bb:
            # Optionally keep the last N DINOv3 transformer blocks trainable. n=0 → all bb frozen.
            # Unfrozen blocks get a low LR in model_optim.
            n_unfreeze = self.config.unfreeze_bb_last_n
            unfrozen_blocks = set()
            if n_unfreeze > 0:
                blk_idxs = sorted({int(m.group(1)) for key, _ in self.named_parameters()
                                   for m in [re.search(r'bb\.model\.blocks\.(\d+)\.', key)] if m})
                unfrozen_blocks = set(blk_idxs[-n_unfreeze:])   # last N blocks
            for key, value in self.named_parameters():
                if key.startswith('bb.') and 'refiner.' not in key:
                    m = re.search(r'bb\.model\.blocks\.(\d+)\.', key)
                    if m and int(m.group(1)) in unfrozen_blocks:
                        continue  # unfrozen block: all params trainable
                    value.requires_grad = False

    def _apply(self, fn, *args, **kwargs):
        # A cast to bf16 keeps the RoPE periods of DINOv3 in float32, as timm itself does from 1.0.31 on.
        super()._apply(fn, *args, **kwargs)
        rope = getattr(getattr(self.bb, 'model', None), 'rope', None)
        if rope is not None and rope.periods.dtype == torch.bfloat16:
            rope.periods = rope.periods.float()
            rope.init_non_persistent_buffers()
        return self

    def forward_enc(self, x):
        if self.config.bb in ['vgg16', 'vgg16bn', 'resnet50']:
            x1 = self.bb.conv1(x); x2 = self.bb.conv2(x1); x3 = self.bb.conv3(x2); x4 = self.bb.conv4(x3)
        else:
            x1, x2, x3, x4 = self.bb(x)
        return x1, x2, x3, x4

    @staticmethod
    def _resize_to(t, size_wh):
        # config sizes are (W, H); tensor / F.interpolate use (H, W).
        target_hw = (size_wh[1], size_wh[0])
        if tuple(t.shape[-2:]) == target_hw:
            return t
        return F.interpolate(t, size=target_hw, mode='bilinear', align_corners=True)

    def forward(self, x, gts=None, *, return_heads=False, original=None, seg_only=False):
        cfg = self.config
        # Dynamic-size training runs every branch at the batch's own (H, W); inference keeps the config sizes.
        dynamic_training = self.training and cfg.dynamic_size is not None
        # Decouple resolutions. When ir_size / or_size all equal size, every _resize_to
        # short-circuits to identity.
        x_bb = x if dynamic_training else self._resize_to(x, cfg.size)
        x_ir = x if dynamic_training else self._resize_to(x, cfg.ir_size)
        if self.decoder.conv_out1[0].weight.dtype == torch.bfloat16:   # model.bfloat16() takes a float32 image as it is
            x_bb, x_ir = x_bb.bfloat16(), x_ir.bfloat16()

        x1, x2, x3, x4 = self.forward_enc(x_bb)

        if cfg.squeeze_block:
            x4 = self.squeeze_module(x4)

        features = [x_ir, x1, x2, x3, x4]

        or_ctx = None
        if self.training and not return_heads and self.decoder.or_module is not None:
            x_or = x if dynamic_training else self._resize_to(x, cfg.or_size)
            gts_or = gts if dynamic_training else self._resize_to(gts, cfg.or_size)
            or_ctx = self.decoder.or_module.prepare(x_or, gts_or, training=True)

        if return_heads:
            # Named logits for joint training/inference. Preserve the official
            # list contract (including MS/OR auxiliary outputs) by default.
            return self.decoder(features, return_heads=True, seg_only=seg_only,
                                original=x if original is None else original)
        decoder_out = self.decoder(features, or_ctx=or_ctx)

        if self.training:
            if self.decoder.or_module is not None:
                scaled_preds, or_auxes = decoder_out
            else:
                scaled_preds, or_auxes = decoder_out, None
            return [scaled_preds, or_auxes]
        return decoder_out

    def complexity(self, input_size=None, verbose=True):
        if input_size is None:
            input_size = (1, 3, self.config.max_size[0], self.config.max_size[1])
        return get_model_complexity(self, input_size, verbose)

    def speed(self, input_size=None, warmup_runs=10, test_runs=100, verbose=True):
        if input_size is None:
            input_size = (1, 3, self.config.max_size[0], self.config.max_size[1])
        return get_model_speed(self, input_size, warmup_runs, test_runs, verbose)

