"""Select the top-N checkpoint(s) by mean metric across all task testsets, and
optionally prune the rest to save disk space.

Reads <e_results_dir>/<testset>_eval.log produced by `train_test.sh`,
aggregates the chosen metric across all testsets per (method-epoch[-reso])
identifier, ranks them, writes the top-N rows (best->worst) to
<e_results_dir>/<task>.log, and (only with --prune) deletes the ckpts/e_preds
of every ranked checkpoint outside the top-N. Pruning is OFF by default
(manual inspection-safe); the pipeline (train_test.sh) passes --prune.

Default ranking metric per task = TASK_TO_DEFAULT_METRIC: DIS5K/General/General-2K=maxFm,
COD/HRSOD=Smeasure, Matting=MAD, PolypSeg=meanDice. Override with --metric.
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

# Allow `from configs.config import config` when invoked from anywhere.
_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent))

# Per-task field column ordering — kept in sync with TASK_TO_FIELD_NAMES in eval.py.
TASK_TO_FIELDS = {
    'DIS5K':      ["Dataset", "Method", "maxFm", "wFmeasure", "MAE", "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", "mBA", "maxBIoU", "meanBIoU"],
    'COD':        ["Dataset", "Method", "Smeasure", "wFmeasure", "meanFm", "meanEm", "maxEm", "MAE", "maxFm", "adpEm", "adpFm", "HCE", "mBA", "maxBIoU", "meanBIoU"],
    'HRSOD':      ["Dataset", "Method", "Smeasure", "maxFm", "meanEm", "MAE", "maxEm", "meanFm", "wFmeasure", "adpEm", "adpFm", "HCE", "mBA", "maxBIoU", "meanBIoU"],
    'General':    ["Dataset", "Method", "maxFm", "wFmeasure", "MAE", "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", "mBA", "maxBIoU", "meanBIoU", "mMSE"],
    'Matting':    ["Dataset", "Method", "SAD", "mMSE", "MAD", "GRAD", "CONN"],
    'General-2K': ["Dataset", "Method", "maxFm", "wFmeasure", "MAE", "Smeasure", "meanEm", "HCE", "maxEm", "meanFm", "adpEm", "adpFm", "mBA", "maxBIoU", "meanBIoU", "mMSE"],
    'PolypSeg':   ["Dataset", "Method", "meanDice", "meanIoU", "wFmeasure", "Smeasure", "maxEm", "MAE", "maxFm", "meanFm", "meanEm", "adpEm", "adpFm", "mBA", "maxBIoU", "meanBIoU"],
}

# Per-task RANKING testsets — deliberately a SUBSET of the evaluated sets in configs/task.py
# (common benchmark exclusions: COD drops CHAMELEON; HRSOD keeps DAVIS-S/TE-HRSOD/TE-UHRSD).
# Excluded sets are still evaluated and logged by eval.sh; they just skip the ranking mean.
TASK_TO_TESTSETS = {
    'DIS5K':      ['DIS-VD', 'DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4'],
    'COD':        ['CHAMELEON', 'NC4K', 'TE-CAMO', 'TE-COD10K'][1:],
    'HRSOD':      ['DAVIS-S', 'TE-HRSOD', 'TE-UHRSD', 'DUT-OMRON', 'TE-DUTS'][:3],
    'General':    ['DIS-VD', 'TE-P3M-500-NP'],
    'General-2K': ['DIS-VD', 'TE-P3M-500-NP'],
    'Matting':    ['TE-P3M-500-P', 'TE-P3M-500-NP'],
    'PolypSeg':   ['TE-Kvasir', 'TE-CVC-ClinicDB', 'TE-CVC-ColonDB', 'TE-CVC-300', 'TE-ETIS'],
}

# Full evaluated lists (mirror of configs/task.py) for tasks where the ranking set
# above is a deliberate subset — used only to print what is excluded at runtime.
CONFIG_TASK_TESTSETS = {
    'COD':   ['CHAMELEON', 'NC4K', 'TE-CAMO', 'TE-COD10K'],
    'HRSOD': ['DAVIS-S', 'TE-HRSOD', 'TE-UHRSD', 'DUT-OMRON', 'TE-DUTS'],
}

# Per-task default ranking metric. Matting ranks by MAD, not by its first column SAD:
# SAD grows with the pixel count, so large images would dominate a mixed-resolution mean.
TASK_TO_DEFAULT_METRIC = {
    'DIS5K': 'maxFm', 'COD': 'Smeasure', 'HRSOD': 'Smeasure', 'General': 'maxFm',
    'General-2K': 'maxFm', 'Matting': 'MAD', 'PolypSeg': 'meanDice',
}

# Optional per-task sub-aggregates printed after `mean=` in the rank comments.
# group_label -> list of testsets to average (subset of TASK_TO_TESTSETS).
TASK_TO_METRIC_GROUPS = {
    'DIS5K': {'DIS-VD':  ['DIS-VD'],
              'DIS-TEs': ['DIS-TE1', 'DIS-TE2', 'DIS-TE3', 'DIS-TE4']},
}

HIGH_BETTER = {'maxFm', 'wFmeasure', 'Smeasure', 'meanEm', 'maxEm', 'meanFm',
               'adpEm', 'adpFm', 'mBA', 'maxBIoU', 'meanBIoU', 'meanDice', 'meanIoU'}
LOW_BETTER  = {'MAE', 'HCE', 'mMSE', 'SAD', 'MAD', 'GRAD', 'CONN'}

# Decimals of the printed ranking mean (default 4); mirrors FIELD_DECIMALS in eval.py.
MEAN_DECIMALS = {'mMSE': 6, 'MAD': 6}

TIE_TOL = 1e-6
EPOCH_RE = re.compile(r'--epoch_(\d+)')

# `-reso_WxH` suffix appended by inference.py for non-default resolutions (vs config.max_size).
RESO_SUFFIX_RE = re.compile(r'-reso_\d+x\d+$')


def parse_eval_log(log_path, fields):
    """Parse a PrettyTable-format eval log -> list of {method_id, cells, metrics}."""
    if not log_path.exists():
        raise FileNotFoundError(f"Eval log not found: {log_path}")
    rows = []
    with open(log_path) as f:
        lines = f.readlines()
    for line in lines:
        s = line.rstrip('\n')
        if not s.startswith('&'):
            continue
        cells = [c.strip() for c in s.split('&')[1:-1]]
        if len(cells) != len(fields):
            continue
        if cells[0] == 'Dataset':  # column header row
            continue
        metrics = {}
        for i, fname in enumerate(fields[2:], start=2):
            try:
                metrics[fname] = float(cells[i])
            except ValueError:
                metrics[fname] = float('nan')
        rows.append({'method_id': cells[1], 'cells': cells, 'metrics': metrics})
    return rows


def method_id_to_paths(method_id, pred_root, ckpt_root):
    """Inverse of the method naming in inference.py main(). Return (e_preds_dir, ckpt_file) as Paths,
    or (None, None) if method_id cannot be confidently mapped — in which case
    it is treated as off-limits for pruning (kept + warned)."""
    core = RESO_SUFFIX_RE.sub('', method_id)
    parts = core.split('--')
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None, None
    e_preds_dir = Path(pred_root) / method_id
    ckpt_file = Path(ckpt_root) / parts[0] / f'{parts[1]}.pth'
    return e_preds_dir, ckpt_file


def select_top_n(method_means, direction, top_n, method_hce=None):
    """Return [(mid, mean), ...] best->worst, length top_n plus boundary ties.
    Means equal within TIE_TOL go to the lower mean HCE (when given), then to the earlier epoch."""
    sign = -1 if direction == 'higher' else 1

    def order(kv):
        epoch = EPOCH_RE.search(kv[0])
        return (sign * round(kv[1] / TIE_TOL), (method_hce or {}).get(kv[0], 0.0),
                int(epoch.group(1)) if epoch else 0, kv[0])
    ranked = sorted(method_means.items(), key=order)
    if len(ranked) <= top_n:
        return ranked
    selected = ranked[:top_n]
    cutoff = ranked[top_n - 1][1]
    i = top_n
    while i < len(ranked) and abs(ranked[i][1] - cutoff) <= TIE_TOL:
        selected.append(ranked[i])
        i += 1
    return selected


def write_result_log(out_path, overwrite, selected, per_ts_rows,
                     testsets, metric, direction, n_ranked, top_n, task):
    """Write top-N rows (best->worst) as a freshly-rendered, column-aligned table.
    Column widths are the per-column max content width (minimal padding), so rows
    from independently-formatted eval logs line up."""
    fields = TASK_TO_FIELDS[task]
    groups = TASK_TO_METRIC_GROUPS.get(task, {})

    def _row(mid, ts):
        return next(r for r in per_ts_rows[ts] if r['method_id'] == mid)

    # One block of cell-rows per method, in best->worst order.
    blocks = [[_row(mid, ts)['cells'] for ts in testsets] for mid, _ in selected]

    # Column widths from the header plus every data cell -> minimal aligned grid.
    n_col = len(fields)
    cell_rows = [fields] + [c for blk in blocks for c in blk]
    widths = [max(len(r[j]) for r in cell_rows) for j in range(n_col)]
    border = '+' + ''.join('-' * (w + 2) + '+' for w in widths) + '\n'

    def render(cells):
        return '&' + ''.join(f' {cells[j].center(widths[j])} &' for j in range(n_col)) + '\n'

    out = []
    out.append(f"# select_best_ckpt: metric={metric} ({direction}-better), "
               f"top_n={top_n}, n_ranked={n_ranked}, n_selected={len(selected)}\n")
    for rank, (mid, mean) in enumerate(selected, 1):
        extra = ''
        for label, ts_list in groups.items():
            valid = [ts for ts in ts_list if ts in testsets]
            if not valid:
                continue
            gv = sum(_row(mid, ts)['metrics'][metric] for ts in valid) / len(valid)
            extra += f', {label}={gv:.{MEAN_DECIMALS.get(metric, 4)}f}'
        out.append(f"# rank {rank}: {mid}  mean={mean:.{MEAN_DECIMALS.get(metric, 4)}f}{extra}\n")

    out.append(border)
    out.append(render(fields))
    out.append(border)
    for block in blocks:
        for cells in block:
            out.append(render(cells))
        out.append(border)   # separator after each method (last one closes the table)
    content = ''.join(out)

    if overwrite:
        with open(out_path, 'w') as f:
            f.write(content)
    else:
        needs_separator = out_path.exists() and out_path.stat().st_size > 0
        with open(out_path, 'a') as f:
            if needs_separator:
                f.write('\n')
            f.write(content)


def prune_checkpoints(keep_mids, ranked_mids, pred_root, ckpt_root, dry_run, protect_mids=frozenset()):
    """Delete ckpt files and e_preds dirs of ranked method_ids outside keep_mids.
    Unmappable method_ids are skipped entirely (kept for safety).
    protect_mids: extra (e.g. partial-coverage) method_ids whose ckpts must NOT be
    deleted even though they are not ranked — guards resolution-shared ckpt files."""
    # ckpt files referenced by any kept OR protected method (multi-resolution share guard).
    keep_ckpts = set()
    for mid in set(keep_mids) | set(protect_mids):
        _, ckpt = method_id_to_paths(mid, pred_root, ckpt_root)
        if ckpt is not None:
            keep_ckpts.add(ckpt)

    epreds_del, ckpts_del, skipped = [], set(), []
    for mid in sorted(ranked_mids - keep_mids):
        e_dir, ckpt = method_id_to_paths(mid, pred_root, ckpt_root)
        if ckpt is None:                       # unmappable -> off-limits
            skipped.append(mid)
            continue
        if e_dir.exists():
            epreds_del.append(e_dir)
        if ckpt not in keep_ckpts and ckpt.exists():
            ckpts_del.add(ckpt)
    ckpts_del = sorted(ckpts_del)

    print()
    print(f"=== prune manifest ({'DRY RUN' if dry_run else 'DELETING'}) ===")
    print(f"e_preds dirs to delete ({len(epreds_del)}):")
    for p in epreds_del:
        print(f"  - {p}")
    print(f"ckpt files to delete ({len(ckpts_del)}):")
    for p in ckpts_del:
        print(f"  - {p}")
    if skipped:
        print(f"skipped — unmappable, kept for safety ({len(skipped)}):")
        for m in skipped:
            print(f"  - {m}")

    if dry_run:
        print("dry run — nothing deleted.")
        return

    for p in epreds_del:
        shutil.rmtree(p)
    for p in ckpts_del:
        p.unlink()
    for d in {c.parent for c in ckpts_del}:   # remove ckpt folders left empty
        if d.exists() and not any(d.iterdir()):
            d.rmdir()
            print(f"removed empty dir: {d}")
    print(f"pruned {len(epreds_del)} e_preds dir(s), {len(ckpts_del)} ckpt file(s).")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])

    # Default task: try config; fall back to 'DIS5K' if config import fails.
    try:
        from configs.config import config as _cfg
        _default_task = _cfg.task
    except Exception:
        _default_task = 'DIS5K'

    parser.add_argument('--task', type=str, default=_default_task,
                        choices=list(TASK_TO_FIELDS.keys()),
                        help=f'Task name (default: {_default_task})')
    parser.add_argument('--metric', type=str, default=None,
                        help='Metric to optimize (default: the task primary — DIS5K/General*=maxFm, '
                             'COD/HRSOD=Smeasure, Matting=MAD, PolypSeg=meanDice)')
    parser.add_argument('--top_n', type=int, default=3,
                        help='Keep the best N checkpoints (default: 3; boundary ties included)')
    parser.add_argument('--e_results_dir', type=str, default='e_results',
                        help='Directory containing <testset>_eval.log files (default: ./e_results)')
    parser.add_argument('--pred_root', type=str, default='e_preds',
                        help='Root of prediction folders (default: ./e_preds)')
    parser.add_argument('--ckpt_root', type=str, default='ckpts',
                        help='Root of checkpoint folders (default: ./ckpts)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite <task>.log instead of appending.')
    parser.add_argument('--prune', action='store_true',
                        help='Delete checkpoints/predictions outside the top-N (default: keep all). '
                             'The pipeline (train_test.sh) passes this; manual runs omit it to rank only.')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print the deletion manifest without deleting anything '
                             '(triggers the prune path in preview mode even without --prune).')
    args = parser.parse_args()

    if args.top_n < 1:
        parser.error('--top_n must be >= 1')

    fields = TASK_TO_FIELDS[args.task]
    metric = args.metric or TASK_TO_DEFAULT_METRIC[args.task]
    if metric not in fields[2:]:
        parser.error(f"Metric {metric!r} not in {args.task} fields {fields[2:]}")
    if metric in HIGH_BETTER:
        direction = 'higher'
    elif metric in LOW_BETTER:
        direction = 'lower'
    else:
        parser.error(f"Metric {metric!r} direction unknown — extend HIGH_BETTER/LOW_BETTER.")

    e_dir = Path(args.e_results_dir).resolve()

    # Use only testsets whose eval log actually exists, so partial-eval runs
    # (e.g. only DIS-VD evaluated) can still be ranked with what's available.
    testsets_expected = TASK_TO_TESTSETS[args.task]
    testsets = [ts for ts in testsets_expected if (e_dir / f'{ts}_eval.log').exists()]
    missing_testsets = [ts for ts in testsets_expected if ts not in testsets]
    if not testsets:
        raise SystemExit(
            f"No eval logs found in {e_dir} for task {args.task} "
            f"(looked for: {testsets_expected})."
        )
    if missing_testsets:
        print(f"Note: {len(missing_testsets)} testset(s) missing eval log, "
              f"skipping: {missing_testsets}")
    excluded_by_design = [ts for ts in CONFIG_TASK_TESTSETS.get(args.task, [])
                          if ts not in testsets_expected]
    if excluded_by_design:
        print(f"Note: ranking deliberately excludes {excluded_by_design} "
              f"(evaluated but not part of the ranking mean; see TASK_TO_TESTSETS).")

    per_ts_rows = {ts: parse_eval_log(e_dir / f'{ts}_eval.log', fields) for ts in testsets}

    # Sanity: detect placeholder column (chosen metric is .000 everywhere).
    all_vals = [r['metrics'][metric] for ts in testsets for r in per_ts_rows[ts]]
    if all_vals and all((v != v) or abs(v) < 1e-9 for v in all_vals):
        raise SystemExit(
            f"Metric {metric!r} appears to be a placeholder (all zero/NaN) in task {args.task} eval logs. "
            f"Likely it was not computed by `eval.py`. Pick a different --metric."
        )

    # Collect method ids that appear in *every* testset.
    sets_per_ts = [set(r['method_id'] for r in per_ts_rows[ts]) for ts in testsets]
    full_coverage = set.intersection(*sets_per_ts) if sets_per_ts else set()
    skipped_partial = set.union(*sets_per_ts) - full_coverage if sets_per_ts else set()

    method_means = {}
    method_hce = {} if ('HCE' in fields and metric != 'HCE') else None
    for mid in sorted(full_coverage):
        per_ts_metric = []
        per_ts_hce = []
        for ts in testsets:
            row = next(r for r in per_ts_rows[ts] if r['method_id'] == mid)
            v = row['metrics'][metric]
            if v != v:  # NaN
                raise SystemExit(
                    f"Method {mid!r} has NaN for metric {metric!r} in testset {ts!r}. "
                    f"Eval pipeline did not produce this value — fix eval logs or pick a different metric."
                )
            per_ts_metric.append(v)
            if method_hce is not None:
                per_ts_hce.append(row['metrics']['HCE'])
        method_means[mid] = sum(per_ts_metric) / len(per_ts_metric)
        if method_hce is not None:
            method_hce[mid] = sum(per_ts_hce) / len(per_ts_hce)

    if not method_means:
        raise SystemExit("No method has rows in every testset; cannot rank.")

    selected = select_top_n(method_means, direction, args.top_n, method_hce)
    keep_mids = set(mid for mid, _ in selected)
    ranked_mids = set(method_means.keys())

    out_path = e_dir / f'{args.task}.log'
    write_result_log(out_path, args.overwrite, selected,
                     per_ts_rows, testsets, metric, direction,
                     len(method_means), args.top_n, args.task)

    # Summary
    print(f"Task:            {args.task}")
    print(f"Metric:          {metric} ({direction}-better)")
    print(f"Testsets ({len(testsets)}):     {testsets}")
    print(f"Methods ranked:  {len(method_means)} (full coverage)")
    if skipped_partial:
        print(f"Partial coverage (not ranked, not pruned): {len(skipped_partial)}")
    print(f"Top-{args.top_n} ({len(selected)} selected, best->worst):")
    for rank, (mid, mean) in enumerate(selected, 1):
        print(f"  {rank}. {mid}  mean {metric}={mean:.{MEAN_DECIMALS.get(metric, 4)}f}")
    print(f"Wrote: {out_path}")

    if args.prune or args.dry_run:
        prune_checkpoints(keep_mids, ranked_mids, args.pred_root,
                          args.ckpt_root, args.dry_run, protect_mids=skipped_partial)
    else:
        print("Pruning disabled (default). Pass --prune to delete outside top-N, or --dry_run to preview.")


if __name__ == '__main__':
    main()
