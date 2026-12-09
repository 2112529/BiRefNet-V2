#!/usr/bin/env python3
"""Scan the data pool once and write the manifest that build_data_lists.py selects from.

Layout scanned: <root>/<task_dir>/<dataset>/{im,gt}/. Every image in im/ (same
extension filter as dataset.py) is paired with the unique file of the same stem
in gt/ (any extension). Width/height are the size dataset.py trains on: the
image header (PIL lazy open, no decoding), except that an image whose header
carries a 90-degree EXIF orientation is decoded once with cv2.imread, the
reader of dataset.py, which applies that orientation. gt_mode is the PIL mode
of the GT header. Datasets without an im/ folder are skipped and printed.

Outputs (paths relative to <root>, rows sorted by im_rel, no timestamps inside):
  manifest.csv         task_dir,dataset,im_rel,gt_rel,width,height,short_side,long_side,gt_mode,im_bytes
  manifest_errors.csv  task_dir,dataset,im_rel,reason
    reason = no_gt_match | multiple_gt_match:<a>|<b>... | unsupported_extension
             | im_unreadable:<Exception> | gt_unreadable:<Exception>

Example:
  cd BiRefNet-V2
  python tools/build_data_manifest.py                      # root = config.data_root_dir
  python tools/build_data_manifest.py --root /path/to/dis --workers 8
"""
import argparse
import csv
import functools
import os
import sys
import time
from collections import Counter, defaultdict
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs.config import config  # noqa: E402

Image.MAX_IMAGE_PIXELS = None       # same as dataset.py: huge HR images are valid samples

# Mirror of the image extension filter in dataset.py MyData (a local there, not importable).
IM_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
MANIFEST_FIELDS = ['task_dir', 'dataset', 'im_rel', 'gt_rel', 'width', 'height',
                   'short_side', 'long_side', 'gt_mode', 'im_bytes']
ERROR_FIELDS = ['task_dir', 'dataset', 'im_rel', 'reason']
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / 'data_lists'


def _sorted_entries(dir_path, want_dir):
    return sorted(e.name for e in os.scandir(dir_path) if (e.is_dir() if want_dir else e.is_file()))


def scan_pairs(root):
    """Pair im/ and gt/ files per dataset by stem; no file is opened here."""
    pairs, errors, scanned, skipped = [], [], [], []
    for task_dir in _sorted_entries(root, want_dir=True):
        for dataset in _sorted_entries(os.path.join(root, task_dir), want_dir=True):
            ds_rel = f'{task_dir}/{dataset}'
            im_dir, gt_dir = os.path.join(root, ds_rel, 'im'), os.path.join(root, ds_rel, 'gt')
            if not os.path.isdir(im_dir):
                skipped.append(ds_rel)
                continue
            scanned.append(ds_rel)
            gt_by_stem = defaultdict(list)
            if os.path.isdir(gt_dir):
                for name in _sorted_entries(gt_dir, want_dir=False):
                    gt_by_stem[os.path.splitext(name)[0]].append(name)
            for name in _sorted_entries(im_dir, want_dir=False):
                im_rel = f'{ds_rel}/im/{name}'
                if not name.endswith(IM_EXTENSIONS):
                    errors.append((task_dir, dataset, im_rel, 'unsupported_extension'))
                    continue
                matches = gt_by_stem.get(os.path.splitext(name)[0], [])
                if len(matches) == 1:
                    pairs.append((task_dir, dataset, im_rel, f'{ds_rel}/gt/{matches[0]}'))
                else:
                    reason = 'multiple_gt_match:' + '|'.join(matches) if matches else 'no_gt_match'
                    errors.append((task_dir, dataset, im_rel, reason))
    return pairs, errors, scanned, skipped


def probe_pair(root, pair):
    """Header-level facts of one pair -> (manifest_row, None) or (None, error_row)."""
    task_dir, dataset, im_rel, gt_rel = pair
    im_path = os.path.join(root, im_rel)
    try:
        with Image.open(im_path) as im:
            width, height = im.size
            exif = Image.Exif()
            exif.load(im.info.get('exif'))      # header bytes only: getexif() would decode a PNG that has none
        if exif.get(0x0112) in (5, 6, 7, 8):    # 90-degree orientation: record what cv2.imread returns
            height, width = cv2.imread(im_path).shape[:2]
    except Exception as e:
        return None, (task_dir, dataset, im_rel, f'im_unreadable:{type(e).__name__}')
    try:
        with Image.open(os.path.join(root, gt_rel)) as gt:
            gt_mode = gt.mode
    except Exception as e:
        return None, (task_dir, dataset, im_rel, f'gt_unreadable:{type(e).__name__}')
    row = (task_dir, dataset, im_rel, gt_rel, width, height,
           min(width, height), max(width, height), gt_mode, os.path.getsize(im_path))
    return row, None


def write_csv(path, fields, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=config.data_root_dir,
                        help='data_root_dir to scan (default: config.data_root_dir)')
    parser.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR),
                        help='where manifest.csv / manifest_errors.csv are written')
    parser.add_argument('--workers', type=int, default=8,
                        help='header-reading threads in one process (I/O-latency bound)')
    args = parser.parse_args()

    t_start = time.time()
    pairs, errors, scanned, skipped = scan_pairs(args.root)
    t_scan = time.time() - t_start
    print(f'Root: {args.root}\nPaired {len(pairs)} images in {len(scanned)} datasets, '
          f'{len(errors)} pairing errors ({t_scan:.1f}s)')

    rows = []
    with ThreadPool(args.workers) as pool:
        for row, err in tqdm(pool.imap(functools.partial(probe_pair, args.root), pairs, chunksize=64),
                             total=len(pairs), desc='headers', dynamic_ncols=True):
            if row is None:
                errors.append(err)
            else:
                rows.append(row)
    rows.sort(key=lambda r: r[2])
    errors.sort(key=lambda r: r[2])

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, 'manifest.csv')
    errors_path = os.path.join(args.out_dir, 'manifest_errors.csv')
    write_csv(manifest_path, MANIFEST_FIELDS, rows)
    write_csv(errors_path, ERROR_FIELDS, errors)

    n_rows = Counter(f'{r[0]}/{r[1]}' for r in rows)
    n_errors = Counter(f'{e[0]}/{e[1]}' for e in errors)
    modes = defaultdict(Counter)
    for r in rows:
        modes[f'{r[0]}/{r[1]}'][r[8]] += 1
    width = max([len(d) for d in scanned] + [7])
    print(f'\n{"dataset":<{width}}  {"rows":>8}  {"errors":>6}  gt_mode')
    for ds_rel in scanned:
        mode_str = ' '.join(f'{m}:{c}' for m, c in sorted(modes[ds_rel].items()))
        print(f'{ds_rel:<{width}}  {n_rows[ds_rel]:>8}  {n_errors[ds_rel]:>6}  {mode_str}')
    if skipped:
        print(f'\nSkipped (no im/ folder): {", ".join(skipped)}')
    for reason, count in sorted(Counter(e[3].split(':')[0] for e in errors).items()):
        print(f'Error reason {reason}: {count}')
    print(f'\nWrote {manifest_path} ({len(rows)} rows, {os.path.getsize(manifest_path)} bytes)')
    print(f'Wrote {errors_path} ({len(errors)} rows)')
    print(f'Elapsed {time.time() - t_start:.1f}s with {args.workers} threads')


if __name__ == '__main__':
    main()
