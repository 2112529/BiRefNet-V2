import os
import random
import numpy as np
import cv2
from tqdm import tqdm
from PIL import Image
from torch.utils import data
from torchvision import transforms

from configs.config import config
from utils import path_to_image, preproc


Image.MAX_IMAGE_PIXELS = None       # remove DecompressionBombWarning


class MyData(data.Dataset):
    def __init__(self, datasets, data_size, is_train=True, list_file=None):
        # data_size is None when using dynamic_size or data_size is manually set to None (for inference in the original size).
        # list_file (config.train_list format) replaces listing the datasets' im/ folders.
        self.is_train = is_train
        self.data_size = data_size
        self.load_all = config.load_all
        self.load_all_with_parallel = config.load_all_with_parallel
        self.image_sizes_wh = None      # native (W, H) per image; only a 4-column list_file provides it
        valid_extensions = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')

        self.transform_image = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.transform_label = transforms.ToTensor()
        if list_file is None:
            dataset_root = os.path.join(config.data_root_dir, config.task)
            self.image_paths = []
            for dataset in datasets.split('+'):
                image_root = os.path.join(dataset_root, dataset, 'im')
                self.image_paths += [os.path.join(image_root, p) for p in os.listdir(image_root) if any(p.endswith(ext) for ext in valid_extensions)]
            self.label_paths = []
            for p in self.image_paths:
                p_base, _ = os.path.splitext(p.replace('/im/', '/gt/'))
                for ext in valid_extensions:
                    p_gt = p_base + ext
                    if os.path.exists(p_gt):
                        self.label_paths.append(p_gt)
                        break
                else:
                    print('Not exists:', p_gt)
        else:
            with open(list_file, encoding='utf-8') as f:
                rows = [line.rstrip('\n').split('\t') for line in f if line.strip() and not line.startswith('#')]
            num_columns = len(rows[0])
            if num_columns not in (2, 4) or any(len(row) != num_columns for row in rows):
                raise ValueError(f"{list_file}: every row needs the same 2 (im_rel, gt_rel) or 4 (+ im_w, im_h) columns")
            self.image_paths = [os.path.join(config.data_root_dir, row[0]) for row in rows]
            self.label_paths = [os.path.join(config.data_root_dir, row[1]) for row in rows]
            if num_columns == 4:
                self.image_sizes_wh = [(int(row[2]), int(row[3])) for row in rows]

        if len(self.label_paths) != len(self.image_paths):
            set_image_paths = {os.path.splitext(p.split(os.sep)[-1])[0] for p in self.image_paths}
            set_label_paths = {os.path.splitext(p.split(os.sep)[-1])[0] for p in self.label_paths}
            print('Path diff:', set_image_paths - set_label_paths)
            raise ValueError(f"There are different numbers of images ({len(self.image_paths)}) and labels ({len(self.label_paths)})")

        if self.load_all:
            def load_single(image_path, label_path):
                _image = path_to_image(image_path, size=self.data_size, color_type='rgb')
                _label = path_to_image(label_path, size=self.data_size, color_type='gray')
                return _image, _label
            self.images_loaded, self.labels_loaded = [], []
            if self.load_all_with_parallel:
                from joblib import Parallel, delayed
                results = Parallel(n_jobs=8, backend='threading')(
                    delayed(load_single)(img_p, lbl_p)
                    for img_p, lbl_p in tqdm(zip(self.image_paths, self.label_paths), total=len(self.image_paths), dynamic_ncols=True)
                )
                for _image, _label in results:
                    self.images_loaded.append(_image)
                    self.labels_loaded.append(_label)
            else:
                for image_path, label_path in tqdm(zip(self.image_paths, self.label_paths), total=len(self.image_paths), dynamic_ncols=True):
                    _image, _label = load_single(image_path, label_path)
                    self.images_loaded.append(_image)
                    self.labels_loaded.append(_label)

        self._num_samples = len(self.image_paths)

    def _sample_bg_pil(self, avoid_index: int, size_wh):
        if self._num_samples <= 1:
            j = avoid_index
        else:
            j = random.randrange(self._num_samples)
            if j == avoid_index:
                j = (j + random.randrange(1, self._num_samples)) % self._num_samples
        # Always decode the bg from disk even under load_all: its cache is cv2-resized to
        # data_size, so reusing it would diverge byte-wise from the non-load_all baseline.
        # Only the (rare) bg-replacement path re-decodes; main-image decode stays eliminated.
        bg = path_to_image(self.image_paths[j], size=None, color_type='rgb')
        bg = bg.convert('RGB')
        if bg.size != size_wh:
            bg = bg.resize(size_wh, resample=Image.BILINEAR)
        return bg

    def __getitem__(self, index):
        data_size = self.data_size
        if self.is_train and config.dynamic_size is not None:
            index, data_size = index    # (sample index, (W, H)) from DynamicSizeBatchSampler
        if self.load_all:
            image = self.images_loaded[index]
            label = self.labels_loaded[index]
        else:
            image = path_to_image(self.image_paths[index], size=data_size, color_type='rgb')
            label = path_to_image(self.label_paths[index], size=data_size, color_type='gray')

        if self.is_train:
            if (not config.background_color_synthesis) and config.data_aug_bg_replace_prob and random.random() < config.data_aug_bg_replace_prob:
                bg = self._sample_bg_pil(index, image.size)
                fg = np.array(image.convert('RGB'), dtype=np.float32)
                bg_np = np.array(bg, dtype=np.float32)
                m = np.array(label.convert('L'), dtype=np.float32) / 255.0
                m = cv2.GaussianBlur(m, (0, 0), sigmaX=1.0)
                m = m[..., None]
                comp = fg * m + bg_np * (1.0 - m)
                image = Image.fromarray(comp.clip(0, 255).astype(np.uint8))

            if config.background_color_synthesis:
                if self.load_all:
                    # putalpha mutates in place: copy first so the shared load_all cache
                    # is not permanently converted to RGBA (and fork COW pages stay shared).
                    image = image.copy()
                image.putalpha(label)
                array_image = np.array(image)
                array_foreground = array_image[:, :, :3].astype(np.float32)
                array_mask = (array_image[:, :, 3:] / 255).astype(np.float32)
                array_background = np.zeros_like(array_foreground)
                choice = random.random()
                if choice < 0.4:
                    # Black/Gray/White backgrounds
                    array_background[:, :, :] = random.randint(0, 255)
                elif choice < 0.8:
                    # Background color that similar to the foreground object. Hard negative samples.
                    foreground_pixel_number = np.sum(array_mask > 0)
                    color_foreground_mean = np.mean(array_foreground * array_mask, axis=(0, 1)) * (np.prod(array_foreground.shape[:2]) / foreground_pixel_number)
                    color_up_or_down = random.choice((-1, 1))
                    # Up or down for 20% range from 255 or 0, respectively.
                    color_foreground_mean += (255 - color_foreground_mean if color_up_or_down == 1 else color_foreground_mean) * (random.random() * 0.2) * color_up_or_down
                    array_background[:, :, :] = color_foreground_mean
                else:
                    # Any color
                    for idx_channel in range(3):
                        array_background[:, :, idx_channel] = random.randint(0, 255)
                array_foreground_background = array_foreground * array_mask + array_background * (1 - array_mask)
                image = Image.fromarray(array_foreground_background.astype(np.uint8))
            image, label = preproc(image, label, preproc_methods=config.preproc_methods, jitter_params=config.jitter_params)

        # At present, we use fixed sizes in inference, instead of consistent dynamic size with training.
        if self.is_train:
            image, label = self.transform_image(image), self.transform_label(label)
        else:
            size_div_32 = (image.size[0] // 32 * 32, image.size[1] // 32 * 32)
            if image.size != size_div_32:
                image = image.resize(size_div_32)
                label = label.resize(size_div_32)
            image, label = self.transform_image(image), self.transform_label(label)

        if self.is_train:
            return image, label
        else:
            return image, label, self.label_paths[index]

    def __len__(self):
        return len(self.image_paths)
