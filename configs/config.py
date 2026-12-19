import argparse
import os
from pathlib import Path

from .data import ConfigData
from .loss import ConfigLoss
from .misc import ConfigMisc
from .model import ConfigModel
from .task import ConfigTask
from .train import ConfigTrain


class Config:
    def __init__(self) -> None:
        self.global_batch_size = 8
        self.batch_size = 4       # per-GPU, adjusted at runtime by train.py based on num_gpus
        self.mixed_precision = ['no', 'fp16', 'bf16', 'fp8'][2]
        self.compile = True
        # inference.py and tutorials/batch_inference.py. Compiled preds are not byte-identical to eager (~.001 metric drift)
        # -> keep off for evals; auto-off at variable resolution (--resolution None).
        self.compile_inference = False
        # inference.py and tutorials/batch_inference.py on a GPU. True: bf16 weights, no autocast (faster, about 40% less memory).
        # False: float32 weights under autocast, as for the released prediction maps.
        self.bf16_inference = self.mixed_precision == 'bf16'
        self.precisionHigh = True

        # Root of datasets/ and weights/: the nearest folder holding datasets/others/dis, from the folder
        # this repository sits in upwards; that folder itself if there is none.
        data_subdir = 'datasets/others/dis'
        repo_parent = Path(os.path.abspath(__file__)).parents[2]
        self.sys_home_dir = str(next(
            (d for d in (repo_parent, *repo_parent.parents) if os.path.isdir(d / data_subdir)), repo_parent))
        self.data_root_dir = os.path.join(self.sys_home_dir, data_subdir)

        for sub_cfg_cls in (ConfigTask, ConfigData, ConfigModel, ConfigTrain, ConfigLoss, ConfigMisc):
            sub_cfg = sub_cfg_cls(self)
            for k, v in sub_cfg.__dict__.items():
                setattr(self, k, v)

        # Decoupled-size compatibility: only pyramid_neck backbones (DINOv3 / ViT)
        # support driving the decoder at a resolution independent of the backbone.
        if self.ir_size != self.size or self.or_size != self.size:
            bb_name = self.bb if isinstance(self.bb, str) else ''
            if not ('dino' in bb_name or 'vit' in bb_name):
                raise ValueError(
                    f"ir_size/or_size decoupling requires a pyramid_neck backbone "
                    f"(DINOv3 / ViT), got bb={bb_name!r}."
                )

        if self.dynamic_size is not None:
            if not (self.size == self.ir_size == self.or_size):
                raise ValueError(
                    "dynamic_size requires size == ir_size == or_size "
                    "(every branch runs at the batch's own resolution)."
                )
            if self.load_all:
                raise ValueError(
                    "dynamic_size requires load_all=False "
                    "(the load_all cache is pre-resized to a fixed data_size)."
                )
            if self.rand_seed is None:
                raise ValueError(
                    "dynamic_size requires rand_seed "
                    "(every rank derives the size of each step from it)."
                )
            if self.dynamic_size['sample_pairing'] is not None and self.train_list is None:
                raise ValueError(
                    "dynamic_size['sample_pairing'] requires train_list with im_w / im_h columns "
                    "(tools/build_data_lists.py --with-size): the native image sizes are read from it."
                )


config = Config()


def main():
    parser = argparse.ArgumentParser(description='Only choose one argument to activate.')
    parser.add_argument('--print_task', action='store_true', help='print task name')
    parser.add_argument('--print_testsets', action='store_true', help='print validation set')
    args = parser.parse_args()

    for arg_name, arg_value in vars(args).items():
        if arg_value:
            print(getattr(config, arg_name.removeprefix('print_')))


if __name__ == '__main__':
    main()
