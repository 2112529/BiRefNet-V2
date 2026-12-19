import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.decoder_blocks import DEC_BLK_REGISTRY
from ..modules.utils import image2patches, get_patch_channels
from ..modules.layers import SimpleConvs, LAT_BLK_REGISTRY, SGG_REGISTRY
from ..outward_ref import build_or
from .matting import DetailRefiner
from configs.config import config


class InwardReferenceModule(nn.Module):
    def __init__(self, ipt_blk, gate=None, use_gate=False):
        super().__init__()
        self.ipt_blk = ipt_blk
        self.gate = gate
        self.use_gate = use_gate

    def forward(self, patches_or_features, target_size, semantic_features=None):
        # When split=True, image2patches already outputs at target_size, so the
        # interpolate becomes identity. Skip it when shapes already match.
        if patches_or_features.shape[-2:] != tuple(target_size):
            patches_or_features = F.interpolate(patches_or_features, size=target_size, mode='bilinear', align_corners=True)
        inward_ref = self.ipt_blk(patches_or_features)
        if self.use_gate and self.gate is not None:
            assert semantic_features is not None, "semantic_features required when using gate"
            inward_ref = self.gate(semantic_features, inward_ref)
        return inward_ref


class Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.config = config
        DecoderBlock = DEC_BLK_REGISTRY[self.config.dec_blk]
        LateralBlock = LAT_BLK_REGISTRY[self.config.lat_blk]

        self.bbs_without_pyramid = ['vit', 'dino']
        self.use_pyramid_neck = any(bb_without_pyramid in self.config.bb for bb_without_pyramid in self.bbs_without_pyramid)

        if self.use_pyramid_neck:
            self.manually_controlled_decoder_in_channels = [1536, 768, 384, 192]
            self.pyramid_necks = nn.ModuleList([
                LateralBlock(channels[i], self.manually_controlled_decoder_in_channels[i])
                for i in range(4)
            ])

        if self.config.dec_ipt:
            self.split = self.config.dec_ipt_split
            self.overlap = getattr(self.config, 'dec_ipt_overlap', 0)
            self.ipt_transformation = {
                's2d': 'b c (h hg) (w wg) -> b (c hg wg) h w',
                'grid_split': 'b c (hg h) (wg w) -> b (c hg wg) h w',
            }[getattr(self.config, 'ir_patch_layout', 's2d')]
            ic = 64
            if self.split:
                ks_values = [32, 16, 8, 4, 1]  # patch sizes for each stage
                ipt_blk_in_channels = [get_patch_channels(3, ks, ks, self.overlap) for ks in ks_values]
            else:
                ipt_blk_in_channels = [3] * 5
            _ipt_ref = self.manually_controlled_decoder_in_channels if self.use_pyramid_neck else list(channels)
            _ipt_chs = self.config.inward_ref_channels
            ipt_blk_out_channels = [
                (round(_ipt_ref[min(i, 3)] * v) if isinstance(v, float) else v)
                for i, v in enumerate(_ipt_chs)
            ]
        else:
            self.split = None
            self.overlap = 0
            ipt_blk_out_channels = None

        if self.use_pyramid_neck:
            bb_neck_out_channels = list(self.manually_controlled_decoder_in_channels)
        else:
            bb_neck_out_channels = channels.copy()
        dec_blk_out_channels = bb_neck_out_channels[1:] + [bb_neck_out_channels[-1] // 2]

        if self.config.dec_ipt:
            dec_blk_in_channels = [bb_neck_out_channels[i] + ipt_blk_out_channels[i] for i in range(len(bb_neck_out_channels))]
        else:
            dec_blk_in_channels = bb_neck_out_channels.copy()

        self.bb_neck_out_channels = bb_neck_out_channels
        self.dec_blk_out_channels = dec_blk_out_channels
        self.ipt_blk_out_channels = ipt_blk_out_channels

        if self.config.dec_ipt:
            compress_dim = getattr(self.config, 'dec_ipt_compress', None)

            ipt_blks = [
                SimpleConvs(
                    ipt_blk_in_channels[i], ipt_blk_out_channels[i],
                    inter_channels=ic, compress_dim=compress_dim)
                if ipt_blk_out_channels[i] > 0 else None
                for i in range(5)
            ]

            if self.config.use_SGG:
                SGG_cls = SGG_REGISTRY[self.config.sgg_blk]
                SGG_stage4 = SGG_REGISTRY[getattr(self.config, 'sgg_blk_stage4', self.config.sgg_blk)]
                gates_semantic_channels = bb_neck_out_channels + [dec_blk_out_channels[3]]
                gates = [
                    (SGG_cls if i < 4 else SGG_stage4)(
                        semantic_channels=gates_semantic_channels[i], high_freq_channels=ipt_blk_out_channels[i])
                    if ipt_blk_out_channels[i] > 0 else None
                    for i in range(5)
                ]
            else:
                gates = [None] * 5

            self.inward_refs = nn.ModuleDict({
                str(i): InwardReferenceModule(ipt_blks[i], gates[i], self.config.use_SGG)
                for i in range(5) if ipt_blk_out_channels[i] > 0
            })

        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(dec_blk_in_channels[i], dec_blk_out_channels[i])
            for i in range(4)
        ])

        in_ch_out = dec_blk_out_channels[3] + (ipt_blk_out_channels[4] if self.config.dec_ipt else 0)
        self.conv_out1 = nn.Sequential(nn.Conv2d(in_ch_out, 1, 1, 1, 0))

        if self.config.hr_refine and not self.config.dual_head:
            raise ValueError('hr_refine requires dual_head')
        self.alpha_head = nn.Conv2d(in_ch_out, 1, 1) if self.config.dual_head else None
        self.refiner = DetailRefiner(dec_blk_out_channels[3]) if self.config.hr_refine else None

        if self.config.ms_supervision:
            self.conv_ms_spvns = nn.ModuleList([
                nn.Conv2d(dec_blk_out_channels[i], 1, 1, 1, 0)
                for i in range(3)
            ])

        self.or_module = build_or(
            self.config.out_ref if self.config.ms_supervision else None,
            stage_channels=dec_blk_out_channels[:3],
        )


    def forward(self, features, or_ctx=None, *, return_heads=False, original=None, seg_only=False,
                object_bias=None, temporal=None):
        x, x1, x2, x3, x4 = features
        collected_or_auxes = [] if self.or_module is not None else None

        feature_list = [x4, x3, x2, x1]
        size_templates = [(x.shape[2] // (2 ** i), x.shape[3] // (2 ** i)) for i in (5, 4, 3, 2)]

        if self.use_pyramid_neck:
            for i in range(4):
                feature_list[i] = F.interpolate(feature_list[i], size=size_templates[i], mode='bilinear', align_corners=True)
                feature_list[i] = self.pyramid_necks[i](feature_list[i])

        outs = []
        prev_output = None

        for stage_idx in range(3):
            curr_feat = feature_list[stage_idx]

            if prev_output is not None:
                upsampled = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True)
                curr_feat = upsampled + curr_feat

            if stage_idx == 1 and object_bias is not None:
                curr_feat = curr_feat + object_bias

            if self.config.dec_ipt and str(stage_idx) in self.inward_refs:
                patches_batch = image2patches(x, patch_ref=curr_feat, transformation=self.ipt_transformation, overlap=self.overlap) if self.split else x
                inward_ref = self.inward_refs[str(stage_idx)](patches_batch, curr_feat.shape[2:], curr_feat)
                curr_feat = torch.cat((curr_feat, inward_ref), 1)

            curr_output = self.decoder_blocks[stage_idx](curr_feat)

            m_out = None
            if self.config.ms_supervision and self.training and not return_heads:
                m_out = self.conv_ms_spvns[stage_idx](curr_output)

            if self.or_module is not None:
                curr_output, aux = self.or_module.forward_stage(
                    stage_idx, curr_output, m_out, or_ctx, self.training
                )
                if aux is not None:
                    collected_or_auxes.append(aux)

            if self.config.ms_supervision and self.training and not return_heads:
                outs.append(m_out)

            prev_output = curr_output

        # Stage 3 (x1 resolution)
        curr_feat = feature_list[3]
        upsampled = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True)
        curr_feat = upsampled + curr_feat

        if self.config.dec_ipt and '3' in self.inward_refs:
            patches_batch = image2patches(x, patch_ref=curr_feat, transformation=self.ipt_transformation, overlap=self.overlap) if self.split else x
            inward_ref = self.inward_refs['3'](patches_batch, curr_feat.shape[2:], curr_feat)
            curr_feat = torch.cat((curr_feat, inward_ref), 1)

        shallow = self.decoder_blocks[3](curr_feat)
        if temporal is not None:
            module, previous, prior = temporal
            shallow, detail, change = module(shallow, previous, prior)

        curr_output = F.interpolate(shallow, size=x.shape[2:], mode='bilinear', align_corners=True)

        if self.config.dec_ipt and '4' in self.inward_refs:
            patches_batch = image2patches(x, patch_ref=curr_output, transformation=self.ipt_transformation, overlap=self.overlap) if self.split else x
            inward_ref = self.inward_refs['4'](patches_batch, x.shape[2:], curr_output)
            curr_output = torch.cat((curr_output, inward_ref), 1)

        p1_out = self.conv_out1(curr_output)

        if self.or_module is not None:
            p1_out, aux = self.or_module.forward_final(p1_out, or_ctx, self.training, image=x)
            if aux is not None:
                collected_or_auxes.append(aux)

        if return_heads:
            result = {'seg': p1_out}
            if temporal is not None:
                result.update(detail=detail, change=change)
            if self.alpha_head is not None and not seg_only:
                coarse = self.alpha_head(curr_output)
                result['coarse_alpha'] = coarse
                result['alpha'] = coarse
                if self.refiner is not None:
                    rgb = x if original is None else original.to(dtype=x.dtype)
                    result['alpha'] = self.refiner(rgb, shallow, coarse)
            return result

        outs.append(p1_out)

        if self.or_module is not None and self.training:
            return outs, collected_or_auxes
        return outs
