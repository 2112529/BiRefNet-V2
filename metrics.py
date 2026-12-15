import os
import time
import ctypes
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import convolve, distance_transform_edt as bwdist, gaussian_filter
from skimage.morphology import skeletonize, disk
from skimage.measure import label

from utils.data import load_single_image_pair


_EPS = np.spacing(1)
_TYPE = np.float64

# Defaults injected into the results dict when a metric was not requested.
_DEFAULT_SCALAR = np.float64(-1)
_DEFAULT_CURVE = {'curve': np.array([_DEFAULT_SCALAR]), 'adp': _DEFAULT_SCALAR}
_DEFAULT_CURVE_NO_ADP = {'curve': np.array([_DEFAULT_SCALAR])}

# Metrics sharing the identical pure `_prepare_data(pred, gt)`: computed ONCE per image and
# passed to all (byte-identical, avoids redundant float64 prep). Matting/MBA/HCE excluded (different prep).
_SEG_PREP_KEYS = frozenset({'F', 'MAE', 'S', 'E', 'WF', 'MSE', 'Dice', 'IoU', 'BIoU'})


def _create_measures(metrics):
    return {key: cls() for key, cls in _METRIC_CLASSES.items() if key in metrics}


def _merge_measures(dst_measures, src_measures):
    """Merge per-image stats from `src_measures` into `dst_measures` in-place.

    Each Measure class declares two tuples:
      _STATE_ATTRS  — list-valued attrs that grow by `.extend()` across images
      _SCALAR_ATTRS — scalar accumulators that grow by `+=` across images (MBA only)
    """
    for key, src in src_measures.items():
        dst = dst_measures.get(key)
        if dst is None:
            continue
        for attr in src._STATE_ATTRS:
            getattr(dst, attr).extend(getattr(src, attr))
        for attr in src._SCALAR_ATTRS:
            setattr(dst, attr, getattr(dst, attr) + getattr(src, attr))


def _load_skeleton(gt_path, gt_ary):
    ske_path = gt_path.replace('/gt/', '/ske/')
    if os.path.exists(ske_path):
        ske_ary = cv2.imread(ske_path, cv2.IMREAD_GRAYSCALE)
        return ske_ary > 128
    ske_ary = skeletonize(gt_ary > 128)
    os.makedirs(os.path.dirname(ske_path), exist_ok=True)
    cv2.imwrite(ske_path, ske_ary.astype(np.uint8) * 255)
    return ske_ary


def process_metrics_single(data, measures, metrics):
    gt_ary = data['gt']
    pred_ary = data['pred']

    # Shared seg `_prepare_data` computed once and reused by every seg metric (see
    # _SEG_PREP_KEYS); identical result, fewer redundant large-array passes.
    seg_prepared = None
    for key, measure in measures.items():
        if key == 'HCE':
            continue
        if key in _SEG_PREP_KEYS:
            if seg_prepared is None:
                seg_prepared = _prepare_data(pred_ary, gt_ary)
            measure.step(pred=pred_ary, gt=gt_ary, prepared=seg_prepared)
        else:
            measure.step(pred=pred_ary, gt=gt_ary)
    if 'HCE' in measures:
        ske_ary = _load_skeleton(data['gt_path'], gt_ary)
        measures['HCE'].step(pred=pred_ary, gt=gt_ary, gt_ske=ske_ary)
    return measures


def process_with_measures(args_list):
    data, metrics = args_list
    temp_measures = _create_measures(metrics)
    process_metrics_single(data, temp_measures, metrics)
    return temp_measures


def _load_and_process(args):
    """Worker: load ONE (gt, pred) pair from disk inside the process, then compute its
    metrics. Only paths cross the process boundary — no multi-MB array pickling and no
    all-images-in-RAM staging in the parent. Returns None if the pair fails to load."""
    gt_path, pred_path, idx, metrics = args
    data = load_single_image_pair((gt_path, pred_path, idx))
    if data is None:
        return None
    return process_with_measures((data, metrics))


def process_metrics_batch(path_args, measures, metrics, verbose, num_workers=10):
    """`path_args`: list of (gt_path, pred_path, idx). Each worker loads its own pair and
    computes metrics. `executor.map` preserves input order, so the merged per-image stats —
    and thus every score — are identical regardless of num_workers / chunksize."""
    if not path_args:
        return measures
    if num_workers and num_workers > 1:
        num_workers = min(num_workers, len(path_args))
        worker_args = [(gt, pred, idx, metrics) for (gt, pred, idx) in path_args]
        # chunksize=1: per-image cost is high-variance (HCE), so fine-grained scheduling
        # balances workers best; payloads are paths only, so dispatch overhead is negligible.
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            mapped = executor.map(_load_and_process, worker_args, chunksize=1)
            if verbose:
                mapped = tqdm(mapped, total=len(worker_args), desc="Eval (load+metrics)", dynamic_ncols=True)
            results = list(mapped)
        for temp_measures in results:
            if temp_measures is not None:
                _merge_measures(measures, temp_measures)
    else:
        iterator = tqdm(path_args, desc="Eval (load+metrics)", dynamic_ncols=True) if verbose else path_args
        for (gt, pred, idx) in iterator:
            data = load_single_image_pair((gt, pred, idx))
            if data is not None:
                process_metrics_single(data, measures, metrics)
    return measures


def collect_results(measures, metrics):
    """Aggregate per-image stats into the final results dict consumed by `sort_scores`.

    Layout is driven by each Measure's `_RESULT_KEY` / `_RESULT_FIELD` / `_DEFAULT_RESULT`;
    every class has its own `_RESULT_KEY` (`MSE` -> 'mse', `mMSE` -> 'mmse').
    """
    results = {}
    for key, cls in _METRIC_CLASSES.items():
        results[cls._RESULT_KEY] = (measures[key].get_results()[cls._RESULT_FIELD]
                                    if key in metrics else cls._DEFAULT_RESULT)
    return results


_MALLOC_TUNED = False


def _apply_malloc_tuning():
    """Make glibc keep freed large allocations in the process heap instead of returning
    them to the kernel via munmap. The metric kernels (esp. SMeasure) allocate many
    ~100MB float64 temporaries per large image; on DIS5K-sized inputs stock glibc
    mmap/munmaps each one — a page-fault + zero-fill cost that the worker processes
    amplify into ~half of wall-clock. Reusing the heap blocks removes it (~1.9x faster,
    byte-identical metric values). Must run in the PARENT before the ProcessPool forks so
    workers inherit the setting; idempotent (applied once per process). Gated by
    config.eval_malloc_tuning (default True) — disabling restores stock glibc behavior."""
    global _MALLOC_TUNED
    if _MALLOC_TUNED:
        return
    _MALLOC_TUNED = True
    from configs.config import config
    if not getattr(config, 'eval_malloc_tuning', True):
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(-1, -1)   # M_TRIM_THRESHOLD=-1: never trim freed heap back to OS
        libc.mallopt(-4, 0)    # M_MMAP_MAX=0: serve large allocs from the heap, not mmap
    except Exception:
        pass   # non-glibc / mallopt unavailable -> stock allocator (correct, just slower)


def evaluator(gt_paths, pred_paths, metrics=['S', 'MAE', 'E', 'F', 'WF', 'MBA', 'BIoU', 'MSE', 'HCE', 'Dice', 'IoU'], verbose=False, num_workers=8):
    _apply_malloc_tuning()  # in parent, before any ProcessPool fork (workers inherit)
    # GT is deliberately re-loaded per call (no cross-call cache): load ~7s vs ~270s metric
    # compute on DIS-VD/-TE; caching would need a stateful session / shared-memory plumbing.
    start_time = time.time()

    measures = _create_measures(metrics)

    if isinstance(gt_paths, list) and isinstance(pred_paths, list):
        assert len(gt_paths) == len(pred_paths)

    if num_workers is None:
        num_workers = 1
    use_parallel = len(gt_paths) >= 20 and num_workers > 1  # <20 images: pool spin-up not worth it, fall back to serial

    if use_parallel:
        # Pass paths (not loaded arrays) to the pool; each worker loads its own pair.
        path_args = [(gt, pred, idx) for idx, (gt, pred) in enumerate(zip(gt_paths, pred_paths))]
        measures = process_metrics_batch(path_args, measures, metrics, verbose, num_workers)
    else:
        iterator = tqdm(zip(gt_paths, pred_paths), total=len(gt_paths), desc="Loading images and computing metrics", dynamic_ncols=True) if verbose else zip(gt_paths, pred_paths)

        for idx_sample, (gt, pred) in enumerate(iterator):
            data = load_single_image_pair((gt, pred, idx_sample))
            if data is None:
                continue
            process_metrics_single(data, measures, metrics)

    results = collect_results(measures, metrics)

    if verbose:
        total_time = time.time() - start_time
        processing_method = "parallel" if use_parallel else "serial"
        print(f"Evaluation completed in {total_time:.2f}s using {processing_method} processing")

    return results


def _prepare_data(pred: np.ndarray, gt: np.ndarray) -> tuple:
    gt = gt > 128
    pred = pred / 255
    if pred.max() != pred.min():
        pred = (pred - pred.min()) / (pred.max() - pred.min())
    return pred, gt


def _prepare_data_matting(pred: np.ndarray, gt: np.ndarray) -> tuple:
    return pred.astype(np.float64) / 255.0, gt.astype(np.float64) / 255.0


def _get_adaptive_threshold(matrix: np.ndarray, max_value: float = 1) -> float:
    return min(2 * matrix.mean(), max_value)


class FMeasure:
    _STATE_ATTRS = ('adaptive_fms', 'changeable_fms', 'precisions', 'recalls')
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'fm'
    _RESULT_FIELD = 'fm'
    _DEFAULT_RESULT = _DEFAULT_CURVE

    def __init__(self, beta: float = 0.3):
        self.beta = beta
        self.precisions = []
        self.recalls = []
        self.adaptive_fms = []
        self.changeable_fms = []

    def step(self, pred: np.ndarray, gt: np.ndarray, prepared=None):
        pred, gt = prepared if prepared is not None else _prepare_data(pred, gt)

        adaptive_fm = self.cal_adaptive_fm(pred=pred, gt=gt)
        self.adaptive_fms.append(adaptive_fm)

        precisions, recalls, changeable_fms = self.cal_pr(pred=pred, gt=gt)
        self.precisions.append(precisions)
        self.recalls.append(recalls)
        self.changeable_fms.append(changeable_fms)

    def cal_adaptive_fm(self, pred: np.ndarray, gt: np.ndarray) -> float:
        adaptive_threshold = _get_adaptive_threshold(pred, max_value=1)
        binary_prediction = pred >= adaptive_threshold
        area_intersection = binary_prediction[gt].sum()
        if area_intersection == 0:
            adaptive_fm = 0
        else:
            pre = area_intersection / np.count_nonzero(binary_prediction)
            rec = area_intersection / np.count_nonzero(gt)
            adaptive_fm = (1 + self.beta) * pre * rec / (self.beta * pre + rec)
        return adaptive_fm

    def cal_pr(self, pred: np.ndarray, gt: np.ndarray) -> tuple:
        pred = (pred * 255).astype(np.uint8)
        bins = np.linspace(0, 256, 257)
        fg_hist, _ = np.histogram(pred[gt], bins=bins)
        bg_hist, _ = np.histogram(pred[~gt], bins=bins)
        fg_w_thrs = np.cumsum(np.flip(fg_hist), axis=0)
        bg_w_thrs = np.cumsum(np.flip(bg_hist), axis=0)
        TPs = fg_w_thrs
        Ps = fg_w_thrs + bg_w_thrs
        Ps[Ps == 0] = 1
        T = max(np.count_nonzero(gt), 1)
        precisions = TPs / Ps
        recalls = TPs / T
        numerator = (1 + self.beta) * precisions * recalls
        denominator = np.where(numerator == 0, 1, self.beta * precisions + recalls)
        changeable_fms = numerator / denominator
        return precisions, recalls, changeable_fms

    def get_results(self) -> dict:
        adaptive_fm = np.mean(np.array(self.adaptive_fms, _TYPE))
        changeable_fm = np.mean(np.array(self.changeable_fms, dtype=_TYPE), axis=0)
        precision = np.mean(np.array(self.precisions, dtype=_TYPE), axis=0)  # N, 256
        recall = np.mean(np.array(self.recalls, dtype=_TYPE), axis=0)  # N, 256
        return dict(fm=dict(adp=adaptive_fm, curve=changeable_fm),
                    pr=dict(p=precision, r=recall))


class MAEMeasure:
    _STATE_ATTRS = ('maes',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'mae'
    _RESULT_FIELD = 'mae'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.maes = []

    def step(self, pred: np.ndarray, gt: np.ndarray, prepared=None):
        pred, gt = prepared if prepared is not None else _prepare_data(pred, gt)
        self.maes.append(self.cal_mae(pred, gt))

    def cal_mae(self, pred: np.ndarray, gt: np.ndarray) -> float:
        return np.mean(np.abs(pred - gt))

    def get_results(self) -> dict:
        mae = np.mean(np.array(self.maes, _TYPE))
        return dict(mae=mae)


class MSEMeasure:
    _STATE_ATTRS = ('mses',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'mse'
    _RESULT_FIELD = 'mse'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.mses = []

    def step(self, pred: np.ndarray, gt: np.ndarray, prepared=None):
        pred, gt = prepared if prepared is not None else _prepare_data(pred, gt)
        self.mses.append(np.mean((pred - gt) ** 2))

    def get_results(self) -> dict:
        mse = np.mean(np.array(self.mses, _TYPE))
        return dict(mse=mse)


class DiceMeasure:
    """Per-image mean Dice (PraNet convention): binarize pred at 0.5, compute Dice per image, then average."""
    _STATE_ATTRS = ('dices',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'dice'
    _RESULT_FIELD = 'dice'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.dices = []

    def step(self, pred: np.ndarray, gt: np.ndarray, prepared=None):
        pred, gt = prepared if prepared is not None else _prepare_data(pred, gt)
        pred_bin = pred >= 0.5
        inter = np.sum(pred_bin & gt)
        union_sum = np.sum(pred_bin) + np.sum(gt)
        dice = (2 * inter + _EPS) / (union_sum + _EPS)
        self.dices.append(dice)

    def get_results(self) -> dict:
        return dict(dice=np.mean(np.array(self.dices, _TYPE)))


class IoUMeasure:
    """Per-image mean IoU (PraNet convention): binarize pred at 0.5, compute IoU per image, then average."""
    _STATE_ATTRS = ('ious',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'iou'
    _RESULT_FIELD = 'iou'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.ious = []

    def step(self, pred: np.ndarray, gt: np.ndarray, prepared=None):
        pred, gt = prepared if prepared is not None else _prepare_data(pred, gt)
        pred_bin = pred >= 0.5
        inter = np.sum(pred_bin & gt)
        union = np.sum(pred_bin | gt)
        iou = (inter + _EPS) / (union + _EPS)
        self.ious.append(iou)

    def get_results(self) -> dict:
        return dict(iou=np.mean(np.array(self.ious, _TYPE)))


class SMeasure:
    _STATE_ATTRS = ('sms',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'sm'
    _RESULT_FIELD = 'sm'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self, alpha: float = 0.5):
        self.sms = []
        self.alpha = alpha

    def step(self, pred: np.ndarray, gt: np.ndarray, prepared=None):
        pred, gt = prepared if prepared is not None else _prepare_data(pred=pred, gt=gt)
        self.sms.append(self.cal_sm(pred, gt))

    def cal_sm(self, pred: np.ndarray, gt: np.ndarray) -> float:
        y = np.mean(gt)
        if y == 0:
            sm = 1 - np.mean(pred)
        elif y == 1:
            sm = np.mean(pred)
        else:
            sm = self.alpha * self.object(pred, gt) + (1 - self.alpha) * self.region(pred, gt)
            sm = max(0, sm)
        return sm

    def object(self, pred: np.ndarray, gt: np.ndarray) -> float:
        fg = pred * gt
        bg = (1 - pred) * (1 - gt)
        u = np.mean(gt)
        object_score = u * self.s_object(fg, gt) + (1 - u) * self.s_object(bg, 1 - gt)
        return object_score

    def s_object(self, pred: np.ndarray, gt: np.ndarray) -> float:
        x = np.mean(pred[gt == 1])
        sigma_x = np.std(pred[gt == 1], ddof=1)
        score = 2 * x / (np.power(x, 2) + 1 + sigma_x + _EPS)
        return score

    def region(self, pred: np.ndarray, gt: np.ndarray) -> float:
        x, y = self.centroid(gt)
        part_info = self.divide_with_xy(pred, gt, x, y)
        w1, w2, w3, w4 = part_info['weight']
        pred1, pred2, pred3, pred4 = part_info['pred']
        gt1, gt2, gt3, gt4 = part_info['gt']
        score1 = self.ssim(pred1, gt1)
        score2 = self.ssim(pred2, gt2)
        score3 = self.ssim(pred3, gt3)
        score4 = self.ssim(pred4, gt4)

        return w1 * score1 + w2 * score2 + w3 * score3 + w4 * score4

    def centroid(self, matrix: np.ndarray) -> tuple:
        h, w = matrix.shape
        area_object = np.count_nonzero(matrix)
        if area_object == 0:
            x = np.round(w / 2)
            y = np.round(h / 2)
        else:
            # More details can be found at: https://www.yuque.com/lart/blog/gpbigm
            y, x = np.argwhere(matrix).mean(axis=0).round()
        return int(x) + 1, int(y) + 1

    def divide_with_xy(self, pred: np.ndarray, gt: np.ndarray, x, y) -> dict:
        h, w = gt.shape
        area = h * w

        gt_LT = gt[0:y, 0:x]
        gt_RT = gt[0:y, x:w]
        gt_LB = gt[y:h, 0:x]
        gt_RB = gt[y:h, x:w]

        pred_LT = pred[0:y, 0:x]
        pred_RT = pred[0:y, x:w]
        pred_LB = pred[y:h, 0:x]
        pred_RB = pred[y:h, x:w]

        w1 = x * y / area
        w2 = y * (w - x) / area
        w3 = (h - y) * x / area
        w4 = 1 - w1 - w2 - w3

        return dict(gt=(gt_LT, gt_RT, gt_LB, gt_RB),
                    pred=(pred_LT, pred_RT, pred_LB, pred_RB),
                    weight=(w1, w2, w3, w4))

    def ssim(self, pred: np.ndarray, gt: np.ndarray) -> float:
        h, w = pred.shape
        N = h * w

        x = np.mean(pred)
        y = np.mean(gt)

        sigma_x = np.sum((pred - x) ** 2) / (N - 1)
        sigma_y = np.sum((gt - y) ** 2) / (N - 1)
        sigma_xy = np.sum((pred - x) * (gt - y)) / (N - 1)

        alpha = 4 * x * y * sigma_xy
        beta = (x ** 2 + y ** 2) * (sigma_x + sigma_y)

        if alpha != 0:
            score = alpha / (beta + _EPS)
        elif beta == 0:
            score = 1
        else:
            score = 0
        return score

    def get_results(self) -> dict:
        sm = np.mean(np.array(self.sms, dtype=_TYPE))
        return dict(sm=sm)


class EMeasure:
    _STATE_ATTRS = ('adaptive_ems', 'changeable_ems')
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'em'
    _RESULT_FIELD = 'em'
    _DEFAULT_RESULT = _DEFAULT_CURVE

    def __init__(self):
        self.adaptive_ems = []
        self.changeable_ems = []

    def step(self, pred: np.ndarray, gt: np.ndarray, prepared=None):
        pred, gt = prepared if prepared is not None else _prepare_data(pred=pred, gt=gt)
        self.gt_fg_numel = np.count_nonzero(gt)
        self.gt_size = gt.shape[0] * gt.shape[1]

        changeable_ems = self.cal_changeable_em(pred, gt)
        self.changeable_ems.append(changeable_ems)
        adaptive_em = self.cal_adaptive_em(pred, gt)
        self.adaptive_ems.append(adaptive_em)

    def cal_adaptive_em(self, pred: np.ndarray, gt: np.ndarray) -> float:
        adaptive_threshold = _get_adaptive_threshold(pred, max_value=1)
        adaptive_em = self.cal_em_with_threshold(pred, gt, threshold=adaptive_threshold)
        return adaptive_em

    def cal_changeable_em(self, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        changeable_ems = self.cal_em_with_cumsumhistogram(pred, gt)
        return changeable_ems

    def cal_em_with_threshold(self, pred: np.ndarray, gt: np.ndarray, threshold: float) -> float:
        binarized_pred = pred >= threshold
        fg_fg_numel = np.count_nonzero(binarized_pred & gt)
        fg_bg_numel = np.count_nonzero(binarized_pred & ~gt)

        fg___numel = fg_fg_numel + fg_bg_numel
        bg___numel = self.gt_size - fg___numel

        if self.gt_fg_numel == 0:
            enhanced_matrix_sum = bg___numel
        elif self.gt_fg_numel == self.gt_size:
            enhanced_matrix_sum = fg___numel
        else:
            parts_numel, combinations = self.generate_parts_numel_combinations(
                fg_fg_numel=fg_fg_numel, fg_bg_numel=fg_bg_numel,
                pred_fg_numel=fg___numel, pred_bg_numel=bg___numel,
            )

            results_parts = []
            for i, (part_numel, combination) in enumerate(zip(parts_numel, combinations)):
                align_matrix_value = 2 * (combination[0] * combination[1]) / \
                                     (combination[0] ** 2 + combination[1] ** 2 + _EPS)
                enhanced_matrix_value = (align_matrix_value + 1) ** 2 / 4
                results_parts.append(enhanced_matrix_value * part_numel)
            enhanced_matrix_sum = sum(results_parts)

        em = enhanced_matrix_sum / (self.gt_size - 1 + _EPS)
        return em

    def cal_em_with_cumsumhistogram(self, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        pred = (pred * 255).astype(np.uint8)
        bins = np.linspace(0, 256, 257)
        fg_fg_hist, _ = np.histogram(pred[gt], bins=bins)
        fg_bg_hist, _ = np.histogram(pred[~gt], bins=bins)
        fg_fg_numel_w_thrs = np.cumsum(np.flip(fg_fg_hist), axis=0)
        fg_bg_numel_w_thrs = np.cumsum(np.flip(fg_bg_hist), axis=0)

        fg___numel_w_thrs = fg_fg_numel_w_thrs + fg_bg_numel_w_thrs
        bg___numel_w_thrs = self.gt_size - fg___numel_w_thrs

        if self.gt_fg_numel == 0:
            enhanced_matrix_sum = bg___numel_w_thrs
        elif self.gt_fg_numel == self.gt_size:
            enhanced_matrix_sum = fg___numel_w_thrs
        else:
            parts_numel_w_thrs, combinations = self.generate_parts_numel_combinations(
                fg_fg_numel=fg_fg_numel_w_thrs, fg_bg_numel=fg_bg_numel_w_thrs,
                pred_fg_numel=fg___numel_w_thrs, pred_bg_numel=bg___numel_w_thrs,
            )

            results_parts = np.empty(shape=(4, 256), dtype=np.float64)
            for i, (part_numel, combination) in enumerate(zip(parts_numel_w_thrs, combinations)):
                align_matrix_value = 2 * (combination[0] * combination[1]) / \
                                     (combination[0] ** 2 + combination[1] ** 2 + _EPS)
                enhanced_matrix_value = (align_matrix_value + 1) ** 2 / 4
                results_parts[i] = enhanced_matrix_value * part_numel
            enhanced_matrix_sum = results_parts.sum(axis=0)

        em = enhanced_matrix_sum / (self.gt_size - 1 + _EPS)
        return em

    def generate_parts_numel_combinations(self, fg_fg_numel, fg_bg_numel, pred_fg_numel, pred_bg_numel):
        bg_fg_numel = self.gt_fg_numel - fg_fg_numel
        bg_bg_numel = pred_bg_numel - bg_fg_numel

        parts_numel = [fg_fg_numel, fg_bg_numel, bg_fg_numel, bg_bg_numel]

        mean_pred_value = pred_fg_numel / self.gt_size
        mean_gt_value = self.gt_fg_numel / self.gt_size

        demeaned_pred_fg_value = 1 - mean_pred_value
        demeaned_pred_bg_value = 0 - mean_pred_value
        demeaned_gt_fg_value = 1 - mean_gt_value
        demeaned_gt_bg_value = 0 - mean_gt_value

        combinations = [
            (demeaned_pred_fg_value, demeaned_gt_fg_value),
            (demeaned_pred_fg_value, demeaned_gt_bg_value),
            (demeaned_pred_bg_value, demeaned_gt_fg_value),
            (demeaned_pred_bg_value, demeaned_gt_bg_value)
        ]
        return parts_numel, combinations

    def get_results(self) -> dict:
        adaptive_em = np.mean(np.array(self.adaptive_ems, dtype=_TYPE))
        changeable_em = np.mean(np.array(self.changeable_ems, dtype=_TYPE), axis=0)
        return dict(em=dict(adp=adaptive_em, curve=changeable_em))


class WeightedFMeasure:
    _STATE_ATTRS = ('weighted_fms',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'wfm'
    _RESULT_FIELD = 'wfm'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self, beta: float = 1):
        self.beta = beta
        self.weighted_fms = []

    def step(self, pred: np.ndarray, gt: np.ndarray, prepared=None):
        pred, gt = prepared if prepared is not None else _prepare_data(pred=pred, gt=gt)

        if np.all(~gt):
            wfm = 0
        else:
            wfm = self.cal_wfm(pred, gt)
        self.weighted_fms.append(wfm)

    def cal_wfm(self, pred: np.ndarray, gt: np.ndarray) -> float:
        Dst, Idxt = bwdist(gt == 0, return_indices=True)

        E = np.abs(pred - gt)
        Et = np.copy(E)
        Et[gt == 0] = Et[Idxt[0][gt == 0], Idxt[1][gt == 0]]

        K = self.matlab_style_gauss2D((7, 7), sigma=5)
        EA = convolve(Et, weights=K, mode="constant", cval=0)
        MIN_E_EA = np.where(gt & (EA < E), EA, E)

        B = np.where(gt == 0, 2 - np.exp(np.log(0.5) / 5 * Dst), np.ones_like(gt))
        Ew = MIN_E_EA * B

        TPw = np.sum(gt) - np.sum(Ew[gt == 1])
        FPw = np.sum(Ew[gt == 0])

        R = 1 - np.mean(Ew[gt == 1])
        P = TPw / (TPw + FPw + _EPS)
        Q = (1 + self.beta) * R * P / (R + self.beta * P + _EPS)

        return Q

    def matlab_style_gauss2D(self, shape: tuple = (7, 7), sigma: int = 5) -> np.ndarray:
        m, n = [(ss - 1) / 2 for ss in shape]
        y, x = np.ogrid[-m: m + 1, -n: n + 1]
        h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
        h[h < np.finfo(h.dtype).eps * h.max()] = 0
        sumh = h.sum()
        if sumh != 0:
            h /= sumh
        return h

    def get_results(self) -> dict:
        weighted_fm = np.mean(np.array(self.weighted_fms, dtype=_TYPE))
        return dict(wfm=weighted_fm)


class HCEMeasure:
    _STATE_ATTRS = ('hces',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'hce'
    _RESULT_FIELD = 'hce'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.hces = []

    def step(self, pred: np.ndarray, gt: np.ndarray, gt_ske):
        self.hces.append(self.cal_hce(pred, gt, gt_ske))

    def get_results(self) -> dict:
        hce = np.mean(np.array(self.hces, _TYPE))
        return dict(hce=hce)


    def cal_hce(self, pred: np.ndarray, gt: np.ndarray, gt_ske: np.ndarray, relax=5, epsilon=2.0) -> float:
        if len(gt.shape) > 2:
            gt = gt[:, :, 0]
        gt = (gt > 128).astype(np.uint8)

        if len(pred.shape) > 2:
            pred = pred[:, :, 0]
        pred = (pred > 128).astype(np.uint8)

        Union = np.logical_or(gt, pred)
        TP = np.logical_and(gt, pred)
        FP = pred - TP
        FN = gt - TP

        Union_erode = cv2.erode(Union.astype(np.uint8), disk(1), iterations=relax)

        # --- get the relaxed False Positive regions for computing the human efforts in correcting them ---
        FP_ = np.logical_and(FP, Union_erode) # get the relaxed FP
        for _ in range(relax):
            FP_ = cv2.dilate(FP_.astype(np.uint8), disk(1))
            FP_ = np.logical_and(FP_, 1-np.logical_or(TP, FN))
        FP_ = np.logical_and(FP, FP_)

        # --- get the relaxed False Negative regions for computing the human efforts in correcting them ---
        FN_ = np.logical_and(FN, Union_erode) # preserve the structural components of FN
        for _ in range(relax):
            FN_ = cv2.dilate(FN_.astype(np.uint8), disk(1))
            FN_ = np.logical_and(FN_, 1-np.logical_or(TP, FP))
        FN_ = np.logical_and(FN, FN_)
        FN_ = np.logical_or(FN_, np.logical_xor(gt_ske, np.logical_and(TP, gt_ske))) # preserve the structural components of FN

        ctrs_FP, _ = cv2.findContours(FP_.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        bdies_FP, indep_cnt_FP = self.filter_bdy_cond(ctrs_FP, FP_, np.logical_or(TP, FN_))
        ctrs_FN, _ = cv2.findContours(FN_.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
        bdies_FN, indep_cnt_FN = self.filter_bdy_cond(ctrs_FN, FN_, 1-np.logical_or(np.logical_or(TP, FP_), FN_))

        _, _, poly_FP_point_cnt = self.approximate_RDP(bdies_FP, epsilon=epsilon)
        _, _, poly_FN_point_cnt = self.approximate_RDP(bdies_FN, epsilon=epsilon)

        return poly_FP_point_cnt + indep_cnt_FP + poly_FN_point_cnt + indep_cnt_FN

    def filter_bdy_cond(self, bdy_, mask, cond):

        cond = cv2.dilate(cond.astype(np.uint8), disk(1))
        labels = label(mask) # find the connected regions
        lbls = np.unique(labels) # the indices of the connected regions
        indep = np.ones(lbls.shape[0]) # the label of each connected regions
        indep[0] = 0 # 0 indicate the background region

        boundaries = []
        h, w = cond.shape[:2]
        ind_map = np.zeros((h, w))

        for i in range(len(bdy_)):
            tmp_bdies = []
            tmp_bdy = []
            for j in range(bdy_[i].shape[0]):
                r, c = bdy_[i][j, 0, 1], bdy_[i][j, 0, 0]

                if np.sum(cond[r, c]) == 0 or ind_map[r, c] != 0:
                    if tmp_bdy:
                        tmp_bdies.append(tmp_bdy)
                        tmp_bdy = []
                    continue
                tmp_bdy.append([c, r])
                ind_map[r, c] += 1
                indep[labels[r, c]] = 0
            if tmp_bdy:
                tmp_bdies.append(tmp_bdy)

            # Check if first and last boundaries are connected; if so, merge them
            if len(tmp_bdies) > 1:
                first_x, first_y = tmp_bdies[0][0]
                last_x, last_y = tmp_bdies[-1][-1]
                if (abs(first_x - last_x) <= 1 and abs(first_y - last_y) <= 1 and
                        (first_x != last_x or first_y != last_y)):
                    tmp_bdies[-1].extend(tmp_bdies[0][::-1])
                    del tmp_bdies[0]

            for k in range(len(tmp_bdies)):
                tmp_bdies[k] = np.array(tmp_bdies[k])[:, np.newaxis, :]
            if tmp_bdies:
                boundaries.extend(tmp_bdies)

        return boundaries, np.sum(indep)

    def approximate_RDP(self, boundaries, epsilon=1.0):
        boundaries_ = [cv2.approxPolyDP(b, epsilon, False) for b in boundaries]
        boundaries_len_ = [len(b) for b in boundaries_]
        pixel_cnt_ = sum(boundaries_len_)
        return boundaries_, boundaries_len_, pixel_cnt_


class MBAMeasure:
    _STATE_ATTRS = ('bas',)
    _SCALAR_ATTRS = ('all_h', 'all_w', 'all_max')
    _RESULT_KEY = 'mba'
    _RESULT_FIELD = 'mba'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.bas = []
        self.all_h = 0
        self.all_w = 0
        self.all_max = 0

    def step(self, pred: np.ndarray, gt: np.ndarray):
        refined = gt.copy()

        rmin = cmin = 0
        rmax, cmax = gt.shape

        self.all_h += rmax
        self.all_w += cmax
        self.all_max += max(rmax, cmax)

        if refined.shape[0] != cmax:
            refined = np.array(Image.fromarray(pred).resize((cmax, rmax), Image.BILINEAR))

        if gt.sum() >= 32 * 32:
            if cmax != cmin and rmax != rmin:
                class_refined_prob = np.array(Image.fromarray(pred).resize((cmax-cmin, rmax-rmin), Image.BILINEAR))
                refined[rmin:rmax, cmin:cmax] = class_refined_prob

        pred = pred > 128
        gt = gt > 128

        ba = self.cal_ba(pred, gt)
        self.bas.append(ba)

    def get_disk_kernel(self, radius):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1, radius*2+1))

    def cal_ba(self, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:

        gt = gt.astype(np.uint8)
        pred = pred.astype(np.uint8)

        h, w = gt.shape

        min_radius = 1
        max_radius = (w+h)/300
        num_steps = 5

        pred_acc = [None] * num_steps

        for i in range(num_steps):
            curr_radius = min_radius + int((max_radius-min_radius)/num_steps*i)

            kernel = self.get_disk_kernel(curr_radius)
            boundary_region = cv2.morphologyEx(gt, cv2.MORPH_GRADIENT, kernel) > 0

            gt_in_bound = gt[boundary_region]
            pred_in_bound = pred[boundary_region]

            num_edge_pixels = boundary_region.sum()
            num_pred_gd_pix = (gt_in_bound * pred_in_bound + (1 - gt_in_bound) * (1 - pred_in_bound)).sum()

            pred_acc[i] = num_pred_gd_pix / num_edge_pixels

        ba = sum(pred_acc)/num_steps
        return ba

    def get_results(self) -> dict:
        mba = np.mean(np.array(self.bas, _TYPE))
        return dict(mba=mba)


class BIoUMeasure:
    _STATE_ATTRS = ('bious',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'biou'
    _RESULT_FIELD = 'biou'
    _DEFAULT_RESULT = _DEFAULT_CURVE_NO_ADP

    def __init__(self, dilation_ratio=0.02):
        self.bious = []
        self.dilation_ratio = dilation_ratio

    def mask_to_boundary(self, mask):
        h, w = mask.shape
        img_diag = np.sqrt(h ** 2 + w ** 2)
        dilation = max(1, int(round(self.dilation_ratio * img_diag)))
        # Pad image so mask truncated by the image border is also considered as boundary.
        new_mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        kernel = np.ones((3, 3), dtype=np.uint8)
        new_mask_erode = cv2.erode(new_mask, kernel, iterations=dilation)
        mask_erode = new_mask_erode[1 : h + 1, 1 : w + 1]
        # G_d intersects G in the paper.
        return mask - mask_erode

    def step(self, pred: np.ndarray, gt: np.ndarray, prepared=None):
        pred, gt = prepared if prepared is not None else _prepare_data(pred, gt)
        self.bious.append(self.cal_biou(pred=pred, gt=gt))

    def cal_biou(self, pred, gt):
        pred = (pred * 255).astype(np.uint8)
        pred = self.mask_to_boundary(pred)
        gt = (gt * 255).astype(np.uint8)
        gt = self.mask_to_boundary(gt)
        gt = gt > 128

        bins = np.linspace(0, 256, 257)
        fg_hist, _ = np.histogram(pred[gt], bins=bins)
        bg_hist, _ = np.histogram(pred[~gt], bins=bins)
        fg_w_thrs = np.cumsum(np.flip(fg_hist), axis=0)
        bg_w_thrs = np.cumsum(np.flip(bg_hist), axis=0)
        T = max(np.count_nonzero(gt), 1)

        ious = fg_w_thrs / (T + bg_w_thrs)
        return ious

    def get_results(self) -> dict:
        biou = np.mean(np.array(self.bious, dtype=_TYPE), axis=0)
        return dict(biou=dict(curve=biou))


# ─── Matting-specific metrics (P3M convention) ───

class SADMeasure:
    _STATE_ATTRS = ('sads',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'sad'
    _RESULT_FIELD = 'sad'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.sads = []

    def step(self, pred: np.ndarray, gt: np.ndarray):
        pred, gt = _prepare_data_matting(pred, gt)
        self.sads.append(np.sum(np.abs(pred - gt)) / 1000)

    def get_results(self) -> dict:
        return dict(sad=np.mean(np.array(self.sads, _TYPE)))


class MADMeasure:
    _STATE_ATTRS = ('mads',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'mad'
    _RESULT_FIELD = 'mad'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.mads = []

    def step(self, pred: np.ndarray, gt: np.ndarray):
        pred, gt = _prepare_data_matting(pred, gt)
        self.mads.append(np.mean(np.abs(pred - gt)))

    def get_results(self) -> dict:
        return dict(mad=np.mean(np.array(self.mads, _TYPE)))


class MattingMSEMeasure:
    _STATE_ATTRS = ('mses',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'mmse'
    _RESULT_FIELD = 'mmse'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.mses = []

    def step(self, pred: np.ndarray, gt: np.ndarray):
        pred, gt = _prepare_data_matting(pred, gt)
        self.mses.append(np.mean((pred - gt) ** 2))

    def get_results(self) -> dict:
        return dict(mmse=np.mean(np.array(self.mses, _TYPE)))


class GRADMeasure:
    """Gradient error (P3M convention): Gaussian derivative sigma=1.4, sum of squared magnitude diff / 10."""
    _STATE_ATTRS = ('grads',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'grad'
    _RESULT_FIELD = 'grad'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self):
        self.grads = []

    def step(self, pred: np.ndarray, gt: np.ndarray):
        pred, gt = _prepare_data_matting(pred, gt)
        h, w = pred.shape
        outs = [np.float32] * 4
        # Row strides that are multiples of 2 KiB (w % 256 == 0) make correlate1d along axis 0 thrash the cache;
        # padding each row by one 64-byte line avoids it and leaves every value unchanged.
        if w % 256 == 0:
            pred, gt = np.pad(pred, ((0, 0), (0, 8)))[:, :w], np.pad(gt, ((0, 0), (0, 8)))[:, :w]
            outs = [np.empty((h, w + 16), dtype=np.float32)[:, :w] for _ in range(4)]
        pred_x = gaussian_filter(pred, sigma=1.4, order=[1, 0], output=outs[0])
        pred_y = gaussian_filter(pred, sigma=1.4, order=[0, 1], output=outs[1])
        gt_x = gaussian_filter(gt, sigma=1.4, order=[1, 0], output=outs[2])
        gt_y = gaussian_filter(gt, sigma=1.4, order=[0, 1], output=outs[3])
        pred_mag = np.sqrt(pred_x ** 2 + pred_y ** 2)
        gt_mag = np.sqrt(gt_x ** 2 + gt_y ** 2)
        self.grads.append(np.sum(np.square(pred_mag - gt_mag)) / 10)

    def get_results(self) -> dict:
        return dict(grad=np.mean(np.array(self.grads, _TYPE)))


class CONNMeasure:
    """Connectivity error (P3M convention): thresholded CCA with distance transform, step=0.1."""
    _STATE_ATTRS = ('conns',)
    _SCALAR_ATTRS = ()
    _RESULT_KEY = 'conn'
    _RESULT_FIELD = 'conn'
    _DEFAULT_RESULT = _DEFAULT_SCALAR

    def __init__(self, step=0.1):
        self.conns = []
        self.thresh_step = step

    def step(self, pred: np.ndarray, gt: np.ndarray):
        pred, gt = _prepare_data_matting(pred, gt)
        h, w = pred.shape
        thresh_steps = np.arange(0, 1.0 + self.thresh_step, self.thresh_step)
        l_map = -1 * np.ones((h, w), dtype=np.float32)
        for i in range(1, thresh_steps.size):
            pred_th = pred >= thresh_steps[i]
            gt_th = gt >= thresh_steps[i]
            label_image = label(pred_th & gt_th, connectivity=1)
            # Areas of labels 1..N in label order; argmax keeps regionprops' tie-break (lowest label wins).
            areas = np.bincount(label_image.ravel())[1:]
            if areas.size == 0:
                continue
            flag = (l_map == -1) & (label_image != np.argmax(areas) + 1)
            l_map[flag] = thresh_steps[i - 1]
        l_map[l_map == -1] = 1
        d_pred = pred - l_map
        d_gt = gt - l_map
        phi_pred = 1 - d_pred * (d_pred >= 0.15).astype(np.float32)
        phi_gt = 1 - d_gt * (d_gt >= 0.15).astype(np.float32)
        self.conns.append(np.sum(np.abs(phi_pred - phi_gt)) / 1000)

    def get_results(self) -> dict:
        return dict(conn=np.mean(np.array(self.conns, _TYPE)))


def sort_scores(task, results):
    em = results['em']; sm = results['sm']; fm = results['fm']
    mae = results['mae']; mmse = results['mmse']; wfm = results['wfm']
    hce = results['hce']; mba = results['mba']; biou = results['biou']
    dice = results['dice']; iou = results['iou']
    sad = results['sad']; mad = results['mad']
    grad = results['grad']; conn = results['conn']

    if task in ('DIS5K', 'General', 'General-2K'):
        scores = [fm['curve'].max(), wfm, mae, sm, em['curve'].mean(), int(hce.round()),
                  em['curve'].max(), fm['curve'].mean(), em['adp'], fm['adp'],
                  mba, biou['curve'].max(), biou['curve'].mean(),]
        if task != 'DIS5K':
            scores.append(mmse)
    elif task == 'COD':
        scores = [sm, wfm, fm['curve'].mean(), em['curve'].mean(), em['curve'].max(), mae,
                  fm['curve'].max(), em['adp'], fm['adp'], int(hce.round()),
                  mba, biou['curve'].max(), biou['curve'].mean(),]
    elif task == 'HRSOD':
        scores = [sm, fm['curve'].max(), em['curve'].mean(), mae,
                  em['curve'].max(), fm['curve'].mean(), wfm, em['adp'], fm['adp'], int(hce.round()),
                  mba, biou['curve'].max(), biou['curve'].mean(),]
    elif task == 'Matting':
        scores = [sad, mmse, mad,
                  grad, conn,]
    elif task == 'PolypSeg':
        scores = [dice, iou, wfm, sm, em['curve'].max(), mae,
                  fm['curve'].max(), fm['curve'].mean(), em['curve'].mean(), em['adp'], fm['adp'],
                  mba, biou['curve'].max(), biou['curve'].mean(),]
    else:
        scores = [sm, mae, em['curve'].max(), em['curve'].mean(),
                  fm['curve'].max(), fm['curve'].mean(), wfm,
                  em['adp'], fm['adp'], int(hce.round()),
                  mba, biou['curve'].max(), biou['curve'].mean(),]
    return scores


# Registry of all metric kernels: metric-string key -> class; every class has a unique _RESULT_KEY.
_METRIC_CLASSES = {
    'E': EMeasure,
    'S': SMeasure,
    'F': FMeasure,
    'MAE': MAEMeasure,
    'MSE': MSEMeasure,
    'WF': WeightedFMeasure,
    'HCE': HCEMeasure,
    'MBA': MBAMeasure,
    'BIoU': BIoUMeasure,
    'Dice': DiceMeasure,
    'IoU': IoUMeasure,
    'SAD': SADMeasure,
    'MAD': MADMeasure,
    'mMSE': MattingMSEMeasure,
    'GRAD': GRADMeasure,
    'CONN': CONNMeasure,
}
