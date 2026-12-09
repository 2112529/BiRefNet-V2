#!/usr/bin/env python3
"""Build training lists (im_rel<TAB>gt_rel) from the data manifest of build_data_manifest.py.

Dataset-level selection: the training_set of each --task, evaluated by
configs/task.py itself (General-style tasks = all datasets in the task dir under
--root minus its testsets), or an explicit --datasets list of TASK_DIR/DATASET.
File-level selection: the optional short-side filter (--min-short-side, HR = 1080).
The dataset loader joins each path onto data_root_dir and does no pairing.
--with-size appends the native image size (im_w<TAB>im_h) to every row, which
dynamic_size['sample_pairing'] needs.

Output: <out-dir>/<Task>_train[_hr<N>][_wh].tsv, or <name>[_hr<N>][_wh].tsv with --datasets.
'#' lines are the header (time, parameters, manifest sha256, row counts); body rows
are sorted, so rebuilding from the same manifest changes only the 'generated' line.

Example:
  cd BiRefNet-V2
  python tools/build_data_lists.py --task DIS5K COD
  python tools/build_data_lists.py --task Matting --min-short-side           # short side >= 1080
  python tools/build_data_lists.py --datasets DIS5K/DIS-TR DIS5K/DIS-TE1 --name DIS5K_tr_te1
  python tools/build_data_lists.py --task General --with-size                 # rows carry im_w, im_h
"""
import argparse
import csv
import hashlib
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from configs.config import config  # noqa: E402
from configs.task import ConfigTask  # noqa: E402
from build_data_manifest import DEFAULT_OUT_DIR  # noqa: E402


class TaskTrainingSet(ConfigTask):
    """configs/task.py evaluated for any task: its hardcoded `self.task = [...][i]` is ignored."""

    def __init__(self, task, data_root_dir):
        self._task = task
        super().__init__(SimpleNamespace(data_root_dir=data_root_dir))

    @property
    def task(self):
        return self._task

    @task.setter
    def task(self, _ignored):
        pass


def task_datasets(task, root):
    """'TASK_DIR/DATASET' entries of a task's training_set (task dir == task name, as in dataset.py)."""
    names = [n for n in TaskTrainingSet(task, root).training_set.split('+') if n]
    if not names:
        sys.exit(f'{task}: configs/task.py gives an empty training_set (task dir missing under {root}?)')
    return [f'{task}/{n}' for n in names]


def load_manifest(path):
    """Manifest rows grouped by 'task_dir/dataset' -> [(im_rel, gt_rel, short_side, width, height)]."""
    groups = defaultdict(list)
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            groups[f"{r['task_dir']}/{r['dataset']}"].append(
                (r['im_rel'], r['gt_rel'], int(r['short_side']), r['width'], r['height']))
    return groups


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def select_rows(groups, datasets, min_short_side, manifest, with_size):
    """Sorted (im_rel, gt_rel[, im_w, im_h]) rows of the datasets, with per-dataset (kept, total) counts."""
    missing = [d for d in datasets if d not in groups]
    if missing:
        sys.exit(f'Not in {manifest}: {missing} (wrong name, no im/ folder, '
                 f'no valid pair (see manifest_errors.csv), or stale manifest)')
    rows, counts = [], []
    for d in datasets:
        kept = [(im, gt, w, h) if with_size else (im, gt)
                for im, gt, short, w, h in groups[d] if short >= min_short_side]
        rows += kept
        counts.append((d, len(kept), len(groups[d])))
    rows.sort()
    bad = [row[0] for row in rows if row[0].startswith('#') or any(c in row[0] + row[1] for c in '\t\r\n')]
    if bad:
        sys.exit(f'Paths not representable in the list format (leading #, tab or newline): {bad[:5]}')
    return rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--task', nargs='+', help='task names of configs/task.py; one list per task')
    source.add_argument('--datasets', nargs='+', metavar='TASK_DIR/DATASET',
                        help='explicit dataset selection instead of configs/task.py (requires --name)')
    parser.add_argument('--name', help='output stem for --datasets')
    parser.add_argument('--min-short-side', type=int, nargs='?', const=1080, default=None, metavar='N',
                        help='keep images whose short side >= N (flag alone: 1080); adds _hr<N> to the name')
    parser.add_argument('--with-size', action='store_true',
                        help='append im_w and im_h columns (for dynamic_size sample_pairing); adds _wh to the name')
    parser.add_argument('--manifest', default=str(DEFAULT_OUT_DIR / 'manifest.csv'))
    parser.add_argument('--out-dir', default=None, help='default: the folder of --manifest')
    parser.add_argument('--root', default=config.data_root_dir,
                        help='data_root_dir that configs/task.py lists for General-style tasks')
    args = parser.parse_args()
    if args.datasets and not args.name:
        parser.error('--datasets requires --name')
    if args.task and args.name:
        parser.error('--name only applies to --datasets')

    if args.task:
        jobs = [(f'{t}_train', f'configs/task.py training_set of task {t}', task_datasets(t, args.root))
                for t in args.task]
    else:
        jobs = [(args.name, 'explicit --datasets', args.datasets)]
    groups = load_manifest(args.manifest)
    manifest_sha = file_sha256(args.manifest)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.manifest))
    os.makedirs(out_dir, exist_ok=True)
    min_short = args.min_short_side or 0
    generated = datetime.now().astimezone().isoformat(timespec='seconds')

    selected = []       # select every list before writing any, so a failing task leaves no partial output
    for stem, source_desc, datasets in jobs:
        datasets = sorted(datasets)
        rows, counts = select_rows(groups, datasets, min_short, args.manifest, args.with_size)
        if not rows:
            sys.exit(f'{stem}: no image passes --min-short-side {min_short}; nothing written')
        selected.append((stem, source_desc, datasets, rows, counts))

    for stem, source_desc, datasets, rows, counts in selected:
        suffix = (f'_hr{min_short}' if min_short else '') + ('_wh' if args.with_size else '')
        out_path = os.path.join(out_dir, stem + suffix + '.tsv')
        header = [
            'BiRefNet-V2 data list: one "im_rel<TAB>gt_rel<TAB>im_w<TAB>im_h" per line, paths relative to data_root_dir'
            if args.with_size else
            'BiRefNet-V2 data list: one "im_rel<TAB>gt_rel" per line, relative to data_root_dir',
            f'generated: {generated}',
            f'source: {source_desc}',
            f'datasets: {" + ".join(datasets)}',
            f'min_short_side: {min_short or "none"}',
            f'manifest: {os.path.basename(args.manifest)} sha256={manifest_sha}',
            f'rows: {len(rows)}',
        ] + [f'rows {d}: {kept} of {total}' for d, kept, total in counts]
        with open(out_path, 'w', encoding='utf-8', newline='\n') as f:
            f.writelines(f'# {line}\n' for line in header)
            f.writelines('\t'.join(row) + '\n' for row in rows)
        detail = ', '.join(f'{d} {kept}/{total}' for d, kept, total in counts)
        print(f'Wrote {out_path}: {len(rows)} rows ({detail})')


if __name__ == '__main__':
    main()
