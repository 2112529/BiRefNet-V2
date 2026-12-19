import os
import re
import argparse
from glob import glob
from tqdm import tqdm
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import cv2
from PIL import Image
import torch
import torch.nn.functional as F
from accelerate import Accelerator, DataLoaderConfiguration

from dataset import MyData
from models.birefnet_v2 import BiRefNetV2
from utils import save_tensor_img, check_state_dict
from configs.config import config


mixed_dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(config.mixed_precision)

autocast_ctx = torch.amp.autocast(device_type='cuda', dtype=mixed_dtype) if mixed_dtype and not config.bf16_inference else nullcontext()


def read_gt_sizes(label_paths, max_workers=16):
    """(h, w) per GT path, EXIF-corrected: cv2 downstream applies EXIF, so the raw PIL header
    size would swap h/w for the 4 rotated orientations."""
    def one(path):
        with Image.open(path) as im:
            w, h = im.size
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):
                w, h = h, w
        return path, (h, w)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return dict(executor.map(one, label_paths))


def inference(model, data_loader_test, pred_root, method, testset, gt_sizes, device=0, use_async_save=True, show_progress=True):
    model_training = model.training
    if model_training:
        model.eval()
    if use_async_save:
        save_executor = ThreadPoolExecutor(max_workers=8)
        save_futures = []

    test_set_dir = os.path.join(pred_root, method, testset)
    os.makedirs(test_set_dir, exist_ok=True)

    iterator = data_loader_test
    if show_progress and config.verbose_eval:
        iterator = tqdm(data_loader_test, total=len(data_loader_test), dynamic_ncols=True)
    for batch in iterator:
        inputs = batch[0].to(device)
        label_paths = batch[2]

        with autocast_ctx, torch.no_grad():
            scaled_preds = model(inputs)[-1].float().sigmoid()

        for idx_sample in range(scaled_preds.shape[0]):
            h, w = gt_sizes[label_paths[idx_sample]]
            res = F.interpolate(
                scaled_preds[idx_sample].unsqueeze(0),
                size=(h, w),
                mode='bilinear',
                align_corners=True
            ).cpu()
            save_path = os.path.join(test_set_dir, label_paths[idx_sample].replace('\\', '/').split('/')[-1])
            if use_async_save:
                future = save_executor.submit(save_tensor_img, res, save_path)
                save_futures.append(future)
            else:
                save_tensor_img(res, save_path)
        if use_async_save and len(save_futures) > 500:
            for f in save_futures[:250]:
                f.result()
            del save_futures[:250]

    if use_async_save:
        for future in save_futures:
            future.result()
        save_executor.shutdown(wait=True)
    if model_training:
        model.train()


def main(args):
    # Accelerator handles plain `python` and torchrun identically. even_batches=False is critical:
    # DistributedSampler's duplicate-sample padding could make two ranks write the same output file.
    accelerator = Accelerator(dataloader_config=DataLoaderConfiguration(even_batches=False))
    device = accelerator.device

    if accelerator.is_main_process:
        if args.ckpt_folder:
            print(f'Testing with models in {args.ckpt_folder}')
        else:
            print(f'Testing with model {args.ckpt}')

    if config.model == 'BiRefNetV2':
        model = BiRefNetV2(bb_pretrained=False)
    else:
        if accelerator.is_main_process:
            print(f'Undefined model: {config.model}.')
        return
    model = model.to(device)
    if config.bf16_inference and device.type == 'cuda':
        model = model.bfloat16()
    base_model = model
    weights_lst = sorted(
        glob(os.path.join(args.ckpt_folder, '*.pth')) if args.ckpt_folder else [args.ckpt],
        key=lambda x: int(m.group(1)) if (m := re.search(r'epoch_(\d+)\.pth$', x)) else -1,
        reverse=True
    )
    try:
        if args.resolution in (None, 'None', 0, ''):
            # Use original resolution for inference.
            data_size = None
        elif args.resolution == 'config.size':
            # Inference resolution must cover the full forward pipeline; use max_size
            # (= max(size, ir_size, or_size)). Equals config.size when sizes are not decoupled.
            data_size = config.max_size
        else:
            data_size = tuple(int(s) for s in args.resolution.split('x'))
    except Exception as e:
        if accelerator.is_main_process:
            print(f"Exception: {type(e).__name__} at line {e.__traceback__.tb_lineno} of {__file__}: {e}")
        data_size = config.max_size

    # Variable per-image shapes (--resolution None) would recompile per image -> fixed-size only.
    # Reloads must target base_model: OptimizedModule would prefix state_dict keys with _orig_mod.
    if config.compile_inference:
        if data_size is not None:
            model = torch.compile(model, mode='default')
        elif accelerator.is_main_process:
            print('compile_inference auto-disabled: variable input resolution would recompile per image.')

    for testset in args.testsets.split('+'):
        if accelerator.is_main_process:
            print(f'>>>> Testset: {testset}...')
        dataset_test = MyData(testset, data_size=data_size, is_train=False)
        data_loader_test = torch.utils.data.DataLoader(
            dataset=dataset_test,
            batch_size=config.batch_size_valid, shuffle=False, num_workers=config.num_workers, pin_memory=True
        )
        data_loader_test = accelerator.prepare(data_loader_test)
        gt_sizes = read_gt_sizes(dataset_test.label_paths)
        for weights in weights_lst:
            if accelerator.is_main_process:
                print(f'\tInferencing {weights}...')
            state_dict = torch.load(weights, map_location='cpu', weights_only=True)
            state_dict = check_state_dict(state_dict)
            base_model.load_state_dict(state_dict)
            method = '--'.join(w.removesuffix('.pth') for w in weights.split(os.sep)[-2:])
            # Suffix marks NON-default resolution; default is config.max_size (task-dependent,
            # e.g. (2560, 1440) for General-2K).
            if data_size is not None and data_size != config.max_size:
                method += f"-reso_{'x'.join(map(str, data_size))}"
            inference(
                model, data_loader_test=data_loader_test, pred_root=args.pred_root,
                method=method, testset=testset, gt_sizes=gt_sizes, device=device,
                show_progress=accelerator.is_main_process,
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--ckpt', type=str, help='single .pth (used only when --ckpt_folder resolves empty)')
    parser.add_argument('--ckpt_folder', default=None, type=str,
                        help="model folder; default: latest ckpts/* (resolved lazily); pass '' to force --ckpt mode")
    parser.add_argument('--pred_root', default='e_preds', type=str, help='Output folder')
    parser.add_argument('--resolution', default='config.size', type=str, help='config.size (the size set in the config), WxH such as 1024x1024, or None for the original size of each image')
    parser.add_argument('--testsets',
                        default=config.testsets.replace(',', '+'),
                        type=str,
                        help="Test all sets: DIS5K -> 'DIS-VD+DIS-TE1+DIS-TE2+DIS-TE3+DIS-TE4'")

    args = parser.parse_args()
    if args.ckpt_folder is None:
        # Lazy default: latest ckpts/* folder if present, else '' = --ckpt mode; explicit
        # --ckpt_folder (incl. '') is respected.
        folders = sorted(glob(os.path.join('ckpts', '*')))
        args.ckpt_folder = folders[-1] if folders else ''
    if not args.ckpt_folder and not args.ckpt:
        parser.error('no checkpoint: ckpts/ is empty/absent and neither --ckpt_folder nor --ckpt was given')

    if config.precisionHigh:
        torch.set_float32_matmul_precision('high')
    main(args)
