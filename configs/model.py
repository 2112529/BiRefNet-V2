import os


class ConfigModel:
    def __init__(self, base, backbone=None) -> None:
        self.dual_head = False
        self.hr_refine = False
        self.ms_supervision = True

        # Outward Reference (OR) strategy selector.
        #   None       -> OR disabled (IR-only, for ablation)
        #   'gradient' -> edge-map aux supervision + multiplicative feature injection [default]
        #   'flood'    -> border-seeded flood-fill; reachable-bg vs enclosed-bg (hole) injection
        #   'encircle' -> directional outward-ray enclosure field, injected + deep-supervised
        # New strategy: implement BaseOR, register in models/outward_ref/__init__.py, add a dict below.
        self.out_ref = [None, 'gradient', 'flood', 'encircle'][1] if self.ms_supervision else None

        if self.out_ref == 'gradient':
            self.or_gradient = {
                # Aux target: gt_mpl | im_lap | im_lap_bilateral (default: texture-suppressed, GT-free)
                'supervision_type': 'im_lap_bilateral',
                'bilateral_sigma': 0.2,        # sigma_color
                'feature_block': 'sepconv',    # 'sepconv' (depthwise-separable, default) | 'twobranch' (ablation)
                'inject': True,                # gate decoder features with the edge signal; False = pure aux head
                'hidden_channels': 16,
                'loss': {'bce': 1.0},
            }
        elif self.out_ref == 'flood':
            self.or_flood = {
                'flood_res': 64,               # geodesic flood resolution cap (cost-bounded)
                'K': 64,                        # flood iterations (>= flood_res guarantees fill)
                'hidden_channels': 16,
            }                                   # pure injection (no aux supervision)
        elif self.out_ref == 'encircle':
            self.or_encircle = {
                'enc_res': 128,                # enclosure-field resolution cap
                'n_steps': 6,                   # outward-ray window = 2**n_steps
                'hidden_channels': 16,
                'loss': {'bce': 1.0},           # deep-supervise enclosure vs GT enclosure field
            }

        self.dec_ipt = True
        self.dec_ipt_split = self.dec_ipt
        self.dec_ipt_overlap = 0.2  # overlap width for image2patches, 0 means no overlap
        self.ir_patch_layout = ['s2d', 'grid_split'][0]  # IR patch layout: s2d=locality-preserving local blocks (default) | grid_split=v1 non-local tile stacking (ablation, requires dec_ipt_overlap=0)
        assert self.ir_patch_layout != 'grid_split' or self.dec_ipt_overlap == 0, 'grid_split IR layout requires dec_ipt_overlap=0'
        self.dec_ipt_compress = 64  # compress high-dim patch vectors via 1x1 conv, 0 or None to disable
        # Per-stage channels for InwardReferenceModule (5 stages: decoder 0-3 + final output).
        # int > 0 → direct channel count; float → ratio of pyramid_neck channel; 0 → disable that stage.
        self.inward_ref_channels = [96, 96, 96, 96, 96] if self.dec_ipt else None
        self.use_SGG = self.dec_ipt

        # Semantically Guided Gate type (for InwardReferenceModule): hybrid = WindowAttn at
        # stages 0-3 + the conv gate at stage 4 (see the stage-4 fallback below).
        self.sgg_blk = [
            'SemanticallyGuidedGateConv',              # 0: lightweight dual-path conv gate (used at stage 4)
            'SemanticallyGuidedGateWindowAttn',  # 1: window cross-attention (default, stages 0-3)
        ][1] if self.use_SGG else None
        if self.sgg_blk == 'SemanticallyGuidedGateWindowAttn':
            self.sgg_window_size = 16           # fixed window size
        if self.sgg_blk and 'Attn' in self.sgg_blk:
            # Resolution-adaptive: window attention at stage 4 (1024x1024) costs about a third more
            # peak training memory, so the light conv gate is used there.
            self.sgg_blk_stage4 = 'SemanticallyGuidedGateConv'

        # Decoder block class. DualBranch = default; BasicDecBlk = plain-conv ablation
        #   (DualBranch off; also the squeeze_block class).
        self.dec_blk = [
            'BasicDecBlkDualBranch',              # 0: dual-branch (default)
            'BasicDecBlk',                        # 1: plain conv (ablation: DualBranch off)
        ][0]

        self.squeeze_block = [
            '',                                     # 0: no squeeze
            'BasicDecBlk_x1',                       # 1: v1-style conv + ASPP
        ][1]
        if 'DualBranch' in self.dec_blk or 'DualBranch' in self.squeeze_block:
            # DualBranch context branch: LKABlock (O(N), default) | BoundaryAwareTransformerBlock (O(N^2), fallback/ablation).
            self.transformer_block = [
                'LKABlock',                           # 0: large-kernel depthwise attention (O(N), default)
                'BoundaryAwareTransformerBlock',      # 1: boundary-aware self-attention (O(N²), fallback)
            ][0]
            # DualBranch branch ablation: default both True. Set one False
            #   to isolate the local (boundary) vs global (context) branch.
            self.dual_branch_use_boundary = True   # local depthwise-conv branch
            self.dual_branch_use_context = True    # global context branch (LKA / attention)
        # norm/act: LN/GELU default; BN/ReLU for the modern-baseline ablation rows.
        self.norm = ['LN', 'BN'][0]
        self.act = ['GELU', 'ReLU'][0]

        # Backbone settings
        self.bb = backbone or [
            'vgg16', 'vgg16bn', 'resnet50',

            'pvt_v2_b5', 'pvt_v2_b2',
            'pvt_v2_b1', 'pvt_v2_b0',

            'swin_v1_l', 'swin_v1_b',                       # 237.8M, 111.3M,
            'swin_v1_s', 'swin_v1_t',                       # 66.3M, 45.0M,

            'dino_v3_7b', 'dino_v3_h_plus', 'dino_v3_l',    # 369.8M+6717.0M, 68.6M+840.5M, 9.6M+303.1M,
            'dino_v3_b', 'dino_v3_s_plus', 'dino_v3_s',     # 41.5M+85.6M, 26.8M+28.7M, 26.8M+21.6M,
        ][13]
        self.freeze_bb = 'dino_v3' in self.bb
        # Unfreeze the last K DINOv3 *semantic stages* (size-adaptive; stage boundaries from each
        # variant's out_indices, mirrored below): the derived unfreeze_bb_last_n block count is
        # what birefnet_v2.py / model_optim.py consume. 0 = fully frozen.
        self.unfreeze_bb_last_stages = 1
        self.bb_lr_mult = 0.05      # LR mult for unfrozen bb blocks
        dino_v3_to_out_indices = {
            'dino_v3_s': (3, 5, 7, 11), 'dino_v3_s_plus': (3, 5, 7, 11), 'dino_v3_b': (3, 5, 7, 11),
            'dino_v3_l': (5, 11, 17, 23), 'dino_v3_h_plus': (7, 15, 23, 31), 'dino_v3_7b': (9, 19, 29, 39),
        }
        if self.freeze_bb and self.unfreeze_bb_last_stages > 0:
            out_indices = dino_v3_to_out_indices[self.bb]
            stage_block_counts = [out_indices[0] + 1] + \
                [out_indices[i] - out_indices[i - 1] for i in range(1, len(out_indices))]
            self.unfreeze_bb_last_n = sum(stage_block_counts[-self.unfreeze_bb_last_stages:])
        else:
            # non-dino backbone (trains wholly at full LR) or stages=0 → no low-LR unfreeze group
            self.unfreeze_bb_last_stages, self.unfreeze_bb_last_n, self.bb_lr_mult = 0, 0, None

        self.lateral_channels_in_collection = {
            'vgg16': [512, 512, 256, 128], 'vgg16bn': [512, 512, 256, 128], 'resnet50': [2048, 1024, 512, 256],

            'dino_v3_7b': [4096] * 4, 'dino_v3_h_plus': [1280] * 4, 'dino_v3_l': [1024] * 4,
            'dino_v3_b': [768] * 4, 'dino_v3_s_plus': [384] * 4, 'dino_v3_s': [384] * 4,

            'swin_v1_l': [1536, 768, 384, 192], 'swin_v1_b': [1024, 512, 256, 128],
            'swin_v1_s': [768, 384, 192, 96], 'swin_v1_t': [768, 384, 192, 96],

            'pvt_v2_b5': [512, 320, 128, 64], 'pvt_v2_b2': [512, 320, 128, 64],
            'pvt_v2_b1': [512, 320, 128, 64], 'pvt_v2_b0': [256, 160, 64, 32],
        }[self.bb]

        self.lat_blk = 'BasicLatBlk'
        self.dec_channels_inter = 64    # decoder block internal bottleneck channels
        self.model = 'BiRefNetV2'

        self.weights_root_dir = os.path.join(base.sys_home_dir, 'weights/cv')
        model_name_to_weights_file = {
            'dino_v3_7b': 'vit_7b_patch16_dinov3.lvd1689m.pth', 'dino_v3_h_plus': 'vit_huge_plus_patch16_dinov3.lvd1689m.pth',
            'dino_v3_l': 'vit_large_patch16_dinov3.lvd1689m.pth', 'dino_v3_b': 'vit_base_patch16_dinov3.lvd1689m.pth',
            'dino_v3_s_plus': 'vit_small_plus_patch16_dinov3.lvd1689m.pth', 'dino_v3_s': 'vit_small_patch16_dinov3.lvd1689m.pth',
            'swin_v1_l': 'swin_large_patch4_window12_384_22kto1k.pth', 'swin_v1_b': 'swin_base_patch4_window12_384_22kto1k.pth',
            'swin_v1_t': 'swin_tiny_patch4_window7_224_22kto1k_finetune.pth', 'swin_v1_s': 'swin_small_patch4_window7_224_22kto1k_finetune.pth',
            'pvt_v2_b5': 'pvt_v2_b5.pth', 'pvt_v2_b2': 'pvt_v2_b2.pth', 'pvt_v2_b1': 'pvt_v2_b1.pth', 'pvt_v2_b0': 'pvt_v2_b0.pth',
        }
        prefix_to_dir = {'dino_v3': 'DINOv3-timm', 'swin_v1': 'swin', 'pvt_v2': 'pvt'}
        self.bb_weights = {
            name: os.path.join(self.weights_root_dir, next((d for p, d in prefix_to_dir.items() if p in name), ''), wf)
            for name, wf in model_name_to_weights_file.items()
        }
