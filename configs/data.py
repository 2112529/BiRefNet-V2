class ConfigData:
    def __init__(self, base) -> None:
        self.size = (1024, 1024) if base.task not in ['General-2K'] else (2560, 1440)
        # Decoupled resolutions:
        # - size:    backbone input (heavy global path)
        # - ir_size: InwardReference / decoder spatial pyramid / final pred resolution
        # - or_size: OutwardReference supervision resolution
        # Default ir_size == or_size == size.
        self.ir_size = self.size
        self.or_size = self.ir_size
        self.max_size = (max(self.size[0], self.ir_size[0], self.or_size[0]),
                         max(self.size[1], self.ir_size[1], self.or_size[1]))
        for _name, _val in (('size', self.size), ('ir_size', self.ir_size), ('or_size', self.or_size)):
            assert _val[0] % 32 == 0 and _val[1] % 32 == 0, f"{_name}={_val} must be divisible by 32"
        self.num_workers = min(base.batch_size, 8)
        # Dynamic-resolution training. None (default) = every batch at max_size. The dict enables it
        # (switch [None, {...}][0] to [1]):
        # - one (W, H) per optimizer step, shared by all ranks, drawn in engine/dynamic_sampler.py from the ladder
        #   (probability ladder_prob, equal weight per rung) or the random segment (long side uniform over
        #   multiples of 32 in rand_long_side; ln(long / short) half-normal around square with rand_aspect['sigma'],
        #   truncated at rand_aspect['max']; orientation 50/50; short side floored at rand_short_side_min);
        # - sample_pairing (dict) pairs every step with images of similar aspect ratio and native size, read from the
        #   im_w / im_h columns of train_list; None draws the images independently of the size (each is stretched to it);
        # - the model trains on the batch as delivered, no per-branch resize (birefnet_v2.py dynamic_training);
        # - with compile=True the backbone blocks and decoder modules are compiled one by one with dynamic=True
        #   under the 'compile' knobs (engine/dynamic_compile.py explains each knob);
        # - num_workers is per rank and independent of batch_size (bs 1 per rank at the largest rungs would
        #   otherwise leave a single worker).
        # Memory at the largest rung sets the per-rank batch size: 4096^2 and up need bs 1 on a 140 GB H200.
        self.dynamic_size = [None, {
            'ladder_wh': [(512, 512), (1024, 1024), (2048, 2048), (1920, 1088), (2560, 1440), (3840, 2176),
                          (4096, 4096), (4352, 4352)],
            'ladder_prob': 0.4,                 # equal weight over ladder_wh (5% per rung); the rest is the random segment
            'rand_long_side': (448, 4352),      # uniform over multiples of 32; every ladder rung must lie inside it
            'rand_aspect': {'sigma': 0.35, 'max': 3.0},  # ln(long/short) ~ |N(0, sigma)|, cut at max; orientation 50/50
            'rand_short_side_min': 256,         # floor on the rounded short side; 3:1 is reachable from long side 768 up
            'sample_pairing': [None, {'swap_rounds': 300}][1],   # swap_rounds: passes of pairwise swaps per epoch
            'num_workers': 4,                   # per-rank loader workers, not tied to batch_size
            'compile': {                        # regional-compile knobs (private torch APIs, torch 2.14)
                'optimize_ddp': False,
                'use_duck_shape': False,
                'mix_order_reduction_non_strict_mode': True,
                'conv_backward_aten_fallback': True,
            },
        }][0]
        if self.dynamic_size is not None:
            for _wh in self.dynamic_size['ladder_wh'] + [self.dynamic_size['rand_long_side']]:
                assert _wh[0] % 32 == 0 and _wh[1] % 32 == 0, f"dynamic_size {_wh} must be multiples of 32"
            assert self.dynamic_size['rand_short_side_min'] % 32 == 0, "dynamic_size rand_short_side_min must be a multiple of 32"
            _lo, _hi = self.dynamic_size['rand_long_side']
            for _wh in self.dynamic_size['ladder_wh']:
                assert _lo <= max(_wh) <= _hi, f"dynamic_size ladder rung {_wh} lies outside rand_long_side {(_lo, _hi)}"
        self.background_color_synthesis = False
        self.preproc_methods = ['flip', 'jitter', 'crop', 'rotate'][:1] if not self.background_color_synthesis else ['flip']
        self.jitter_params = {'brightness': 0.3, 'contrast': 0.3, 'saturation': 0.3, 'hue': 0.1}
        self.data_aug_bg_replace_prob = 0.1

        self.load_all = False
        self.load_all_with_parallel = self.load_all
