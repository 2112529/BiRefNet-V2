"""Batch inference of BiRefNet-V2 on images and videos, with an efficiency report.

Inputs, two ways:
  - one folder: every image and video under it (recursively; hidden files skipped) is predicted, and the results
    go to the sibling folder <folder>-predictions with exactly the same sub-folder structure;
  - a list of files (several paths, or one .txt file with one path per line): the results go flat into
    tutorials/pred_results/, and a file name that an earlier input already took gets _1, _2, ...
Images give PNG masks and videos give MP4 mask videos, both at the original size (videos keep the frame rate).
Preprocessing, precision and postprocessing equal those of inference.py, so the masks are the same: on a GPU the network
runs in bf16 (bf16_inference in configs/config.py), on a CPU in float32.

At the end, a report with two timings is printed and saved next to the results (inference_report.md / .json):
  - end-to-end: wall time of the whole loop (reading, preprocessing, forward, postprocessing, saving) / items;
  - forward only: time of the model forward alone (CUDA events on a GPU) / items;
plus the GPU memory (model weights, peak allocated by tensors, peak reserved by PyTorch) and the machine
(CPU, memory, GPU, driver and software versions, container limits).

    python tutorials/batch_inference.py --ckpt BiRefNet-V2-DIS-epoch_32.pth --inputs /path/to/folder
    python tutorials/batch_inference.py --ckpt BiRefNet-V2-DIS-epoch_32.pth --inputs a.jpg b/c.png d.mp4
    python tutorials/batch_inference.py --ckpt BiRefNet-V2-DIS-epoch_32.pth --inputs file_list.txt --compile --size 1088 1440
    python tutorials/batch_inference.py --ckpt BiRefNet-V2-DIS-epoch_32.pth --inputs /path/to/folder --batch_size 4
"""
import argparse
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from tabulate import tabulate
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from configs.config import config  # noqa: E402
from models.birefnet_v2 import BiRefNetV2  # noqa: E402
from utils import check_state_dict  # noqa: E402

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v')
LIST_OUTPUT_DIR = Path(__file__).resolve().parent / 'pred_results'
REPORT_NAME = 'inference_report'
CONFIG_SIZES = (config.size, config.ir_size, config.or_size, config.max_size)
SAVE_THREADS = 4
MAX_PENDING_SAVES = 32  # bounds the masks held in memory while PNG writes catch up
WARMUP_ITERS = 2


def media_kind(path):
    ext = os.path.splitext(str(path))[1].lower()
    return 'image' if ext in IMAGE_EXTENSIONS else 'video' if ext in VIDEO_EXTENSIONS else None


def output_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem + ('.png' if media_kind(path) == 'image' else '.mp4')


def unique_names(names):
    """Output names in input order -> unique names, compared case-insensitively (macOS / Windows).
    Only a name that an earlier input already took is changed, to the first free <stem>_<k><ext>."""
    reserved = {n.lower() for n in names}
    taken, out = set(), []
    for name in names:
        if name.lower() in taken:
            stem, ext = os.path.splitext(name)
            k = 1
            while f'{stem}_{k}{ext}'.lower() in reserved:
                k += 1
            name = f'{stem}_{k}{ext}'
            reserved.add(name.lower())
        taken.add(name.lower())
        out.append(name)
    return out


def collect_jobs(inputs):
    """inputs: a folder, or files (a list of paths, or one .txt file listing them).
    -> (jobs: [(source, destination)], output folder, 'folder' or 'list')."""
    inputs = [str(inputs)] if isinstance(inputs, (str, Path)) else [str(p) for p in inputs]
    if len(inputs) == 1 and os.path.isdir(inputs[0]):
        root = Path(os.path.abspath(inputs[0]))
        out_root = root.parent / f'{root.name}-predictions'
        jobs = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith('.'))
            sources = [os.path.join(dirpath, f) for f in sorted(filenames) if not f.startswith('.') and media_kind(f)]
            out_dir = out_root / os.path.relpath(dirpath, root)
            names = unique_names([output_name(s) for s in sources])
            jobs += [(s, str(out_dir / n)) for s, n in zip(sources, names)]
        return jobs, str(out_root), 'folder'

    if len(inputs) == 1 and inputs[0].lower().endswith('.txt') and os.path.isfile(inputs[0]):
        with open(inputs[0], encoding='utf-8') as f:
            inputs = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    paths = [os.path.abspath(p) for p in inputs]
    for problem, bad in (('folders (a folder must be the only input)', [p for p in paths if os.path.isdir(p)]),
                         ('missing files', [p for p in paths if not os.path.exists(p)]),
                         ('not an image or video', [p for p in paths if os.path.isfile(p) and not media_kind(p)])):
        if bad:
            raise ValueError(f'{len(bad)} inputs are {problem}: {bad[:5]}')
    names = unique_names([output_name(p) for p in paths])
    return [(p, str(LIST_OUTPUT_DIR / n)) for p, n in zip(paths, names)], str(LIST_OUTPUT_DIR), 'list'


def load_model(ckpt, device):
    """The model ready for inference: bf16 weights on a GPU if config.bf16_inference (faster, about 40% less memory);
    float32 ones on a CPU, where bf16 can be several times slower."""
    model = BiRefNetV2(bb_pretrained=False)
    model.load_state_dict(check_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True)))
    if torch.device(device).type == 'cuda' and config.bf16_inference:
        model = model.bfloat16()
    return model.to(device).eval()


def set_size(size=None):
    """Make the model work at size = (W, H), both multiples of 32; None restores the configs/ sizes.
    The model reads these config fields at every forward, so a loaded model follows. -> the input size (W, H)."""
    if size is None:
        config.size, config.ir_size, config.or_size, config.max_size = CONFIG_SIZES
    else:
        size = tuple(int(s) for s in size)
        if len(size) != 2 or min(size) <= 0 or size[0] % 32 or size[1] % 32:
            raise ValueError(f'size must be (W, H) with both multiples of 32, got {size}')
        config.size = config.ir_size = config.or_size = config.max_size = size
    return config.max_size


def resize_frame(bgr, size_wh):
    """BGR uint8 -> RGB uint8 tensor at size_wh, as utils.data.path_to_image (normalization runs on the GPU)."""
    return torch.from_numpy(cv2.cvtColor(cv2.resize(bgr, size_wh, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB))


class Predictor:
    """Normalization + model forward on the device for a batch of images; the forward alone is timed."""

    def __init__(self, model, device):
        self.model, self.device = model, torch.device(device)
        self.cuda = self.device.type == 'cuda'
        # Autocast is for float32 weights on a GPU only: bf16 weights need none, and a CPU can be several times slower in it.
        weights_dtype = next(model.parameters()).dtype
        dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(config.mixed_precision)
        use_autocast = dtype is not None and self.cuda and weights_dtype == torch.float32
        self.autocast = (lambda: torch.autocast('cuda', dtype=dtype)) if use_autocast else nullcontext
        self.precision = f'{config.mixed_precision} autocast' if use_autocast else str(weights_dtype).removeprefix('torch.')
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.reset_timer()

    def reset_timer(self):
        self._events, self._cpu_seconds = [], 0.0

    def forward_seconds(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)
            return sum(s.elapsed_time(e) for s, e in self._events) / 1000
        return self._cpu_seconds

    @torch.inference_mode()
    def __call__(self, images, timed=True):
        """images: B x H x W x 3 uint8 RGB at the model input size -> B x 1 x H x W probabilities (float32, on the device)."""
        x = images.to(self.device, non_blocking=True).permute(0, 3, 1, 2).contiguous()
        x = x.float().div(255).sub(self.mean).div(self.std)  # = ToTensor + Normalize of the dataset
        if self.cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            t0 = time.perf_counter()
        with self.autocast():
            probs = self.model(x)[-1].float().sigmoid()
        if timed and self.cuda:
            end.record()
            self._events.append((start, end))
        elif timed:
            self._cpu_seconds += time.perf_counter() - t0
        return probs


def to_mask(probs, size_hw):
    """1 x 1 x h x w probabilities -> H x W uint8 mask on the CPU, as inference.py + ToPILImage
    (bilinear resize on the device, x255, round)."""
    return F.interpolate(probs, size=size_hw, mode='bilinear', align_corners=True).mul(255).round().byte()[0, 0].cpu().numpy()


def pad_batch(images, batch_size):
    """Repeat the last image up to batch_size: every forward keeps one shape, so torch.compile compiles once."""
    if len(images) == batch_size:
        return images
    return torch.cat([images, images[-1:].expand(batch_size - len(images), *images.shape[1:])])


def collate_images(items):
    """[(index, image or None, original size)] -> (indices, stacked images or None, sizes, unreadable indices)."""
    ok = [item for item in items if item[1] is not None]
    return ([i for i, _, _ in ok], torch.stack([image for _, image, _ in ok]) if ok else None,
            [size for _, _, size in ok], [i for i, image, _ in items if image is None])


class ImageFiles(Dataset):
    def __init__(self, paths, size_wh):
        self.paths, self.size_wh = paths, size_wh

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = cv2.imread(self.paths[i])  # BGR; applies the EXIF orientation
        if image is None:
            return i, None, None
        return i, resize_frame(image, self.size_wh), image.shape[:2]


def predict_images(predictor, jobs, num_workers, size_wh, batch_size):
    """Decoding, resizing and batching run in DataLoader workers and PNG writing in a thread pool, both overlapping the GPU."""
    for d in {os.path.dirname(dst) for _, dst in jobs}:
        os.makedirs(d, exist_ok=True)
    loader = DataLoader(ImageFiles([s for s, _ in jobs], size_wh), batch_size=batch_size, collate_fn=collate_images,
                        num_workers=num_workers, pin_memory=predictor.cuda)
    done, failed, pending = 0, [], deque()

    def settle(i, future):
        nonlocal done
        if future.result():
            done += 1
        else:
            failed.append((jobs[i][0], f'cannot write {jobs[i][1]}'))

    predictor.reset_timer()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(SAVE_THREADS) as saver, tqdm(total=len(jobs), unit='img', desc='images') as bar:
        for indices, images, sizes, unreadable in loader:
            failed += [(jobs[i][0], 'cannot be read') for i in unreadable]
            if images is not None:
                probs = predictor(pad_batch(images, batch_size))
                for k, i in enumerate(indices):
                    pending.append((i, saver.submit(cv2.imwrite, jobs[i][1], to_mask(probs[k:k + 1], sizes[k]))))
            while len(pending) > MAX_PENDING_SAVES:
                settle(*pending.popleft())
            bar.update(len(indices) + len(unreadable))
        while pending:
            settle(*pending.popleft())
    return {'count': done, 'end_to_end_s': time.perf_counter() - t0, 'forward_s': predictor.forward_seconds(), 'failed': failed}


def _read_frames(capture, first, frames, stop, size_wh):
    """Reader thread: decoded + resized frames into `frames`, then None (or the exception that stopped it)."""
    try:
        frame = first
        while frame is not None and not stop.is_set():
            frames.put(resize_frame(frame, size_wh))
            ok, frame = capture.read()
            frame = frame if ok else None
        frames.put(None)
    except Exception as e:  # handed to the main thread, which re-raises it
        frames.put(e)


def _write_frames(writer, masks):
    while (mask := masks.get()) is not None:
        writer.write(mask)
    writer.release()


def predict_videos(predictor, jobs, size_wh, batch_size):
    """Per video: a reader thread decodes and resizes, the main thread runs the model on batches of frames,
    a writer thread encodes the mask video; the three overlap."""
    for d in {os.path.dirname(dst) for _, dst in jobs}:
        os.makedirs(d, exist_ok=True)
    videos, frames_done, failed = 0, 0, []
    predictor.reset_timer()
    t0 = time.perf_counter()
    for src, dst in jobs:
        capture = cv2.VideoCapture(src)
        ok, first = capture.read()
        if not ok:
            failed.append((src, 'cannot be read'))
            capture.release()
            continue
        h, w = first.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h), isColor=False)
        if not writer.isOpened():
            failed.append((src, f'cannot open a video writer for {dst} (frame rate {fps})'))
            capture.release()
            continue
        frames, masks, stop = queue.Queue(maxsize=batch_size + 3), queue.Queue(maxsize=batch_size + 3), threading.Event()
        reader = threading.Thread(target=_read_frames, args=(capture, first, frames, stop, size_wh), daemon=True)
        writer_thread = threading.Thread(target=_write_frames, args=(writer, masks), daemon=True)
        reader.start()
        writer_thread.start()
        n, batch = 0, []
        try:
            with tqdm(total=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), unit='frame', desc=os.path.basename(src)) as bar:
                while True:
                    item = frames.get()
                    if isinstance(item, Exception):
                        raise item
                    if item is not None:
                        batch.append(item)
                    if batch and (item is None or len(batch) == batch_size):
                        probs = predictor(pad_batch(torch.stack(batch), batch_size))
                        for k in range(len(batch)):
                            masks.put(to_mask(probs[k:k + 1], (h, w)))
                        n += len(batch)
                        bar.update(len(batch))
                        batch = []
                    if item is None:
                        break
        finally:
            stop.set()
            while reader.is_alive():  # unblock a reader waiting on a full queue after an error
                try:
                    frames.get(timeout=0.1)
                except queue.Empty:
                    pass
            masks.put(None)
            writer_thread.join()
            capture.release()
        videos, frames_done = videos + 1, frames_done + n
    return {'count': videos, 'frames': frames_done, 'end_to_end_s': time.perf_counter() - t0,
            'forward_s': predictor.forward_seconds(), 'failed': failed}


def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ''


def machine_info(device):
    """CPU, memory, GPU and software of this machine; container (cgroup v1 / v2) limits included when set."""
    cpu = next((l.split(':', 1)[1].strip() for l in _read('/proc/cpuinfo').splitlines() if l.startswith('model name')),
               platform.processor() or platform.machine())
    quota = _read('/sys/fs/cgroup/cpu.max').split() or [_read('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').strip(),
                                                         _read('/sys/fs/cgroup/cpu/cpu.cfs_period_us').strip()]
    cpu_limit = int(quota[0]) / int(quota[1]) if len(quota) == 2 and quota[0].lstrip('-').isdigit() and int(quota[0]) > 0 else None
    mem_kib = next((int(l.split()[1]) for l in _read('/proc/meminfo').splitlines() if l.startswith('MemTotal')), None)
    mem_limit = (_read('/sys/fs/cgroup/memory.max') or _read('/sys/fs/cgroup/memory/memory.limit_in_bytes')).strip()
    mem_limit = int(mem_limit) / 2**30 if mem_limit.isdigit() and mem_kib and int(mem_limit) < mem_kib * 1024 else None
    info = {'cpu': cpu, 'cpu_logical_cores': os.cpu_count(),
            'cpu_cores_usable': len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
            'cpu_container_limit': cpu_limit, 'memory_GiB': mem_kib / 2**20 if mem_kib else None,
            'memory_container_limit_GiB': mem_limit, 'os': platform.platform(), 'python': platform.python_version(),
            'torch': torch.__version__, 'opencv': cv2.__version__}
    if device.type == 'cuda':
        smi = shutil.which('nvidia-smi')
        driver = subprocess.run([smi, '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True,
                                text=True).stdout.split() if smi else []
        p = torch.cuda.get_device_properties(device)
        info.update(gpu=p.name, gpu_memory_GiB=p.total_memory / 2**30, gpu_compute_capability=f'{p.major}.{p.minor}',
                    gpus_visible=torch.cuda.device_count(), gpu_driver=driver[0] if driver else None,
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    return info


def run(inputs, ckpt=None, model=None, device=None, num_workers=None, compile=None, size=None, batch_size=1):
    """Predict all inputs, then print and save the report; returns the report as a dict.
    `ckpt` is loaded unless `model` (from load_model) is passed; it also names the checkpoint in the report.
    compile: torch.compile the model (default: config.compile_inference). Forward per image at 1024x1024 on an RTX 5090
    after a one-off compilation of 50-80 s: 31.5 vs 41.7 ms (standard model), 11.4 vs 18.4 ms (lite model), so it
    pays off from about 7,000 / 7,500 images; up to 2% of the mask pixels then change slightly.
    size: (W, H) the model works at, both multiples of 32 (default: `size` in configs/data.py).
    batch_size: images (or video frames) per forward. With 1, a mask does not depend on the other inputs; 4 changes
    about 1.7% of the mask pixels slightly and needs more GPU memory, for little or no speed-up (see the README)."""
    if batch_size < 1:
        raise ValueError(f'batch_size must be at least 1, got {batch_size}')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    num_workers = min(8, os.cpu_count() or 1) if num_workers is None else num_workers
    compile = config.compile_inference if compile is None else compile
    size_wh = set_size(size)
    jobs, out_root, mode = collect_jobs(inputs)
    if not jobs:
        raise ValueError(f'no images or videos found in {inputs}')
    image_jobs = [j for j in jobs if media_kind(j[0]) == 'image']
    video_jobs = [j for j in jobs if media_kind(j[0]) == 'video']
    if config.precisionHigh:
        torch.set_float32_matmul_precision('high')
    if model is None:
        model = load_model(ckpt, device)
    cuda = device.type == 'cuda'
    weights_bytes = torch.cuda.memory_allocated(device) if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    predictor = Predictor(torch.compile(model) if compile else model, device)

    t0 = time.perf_counter()  # untimed first forwards: CUDA kernel setup, memory pools, and the compilation if any
    for _ in range(WARMUP_ITERS):
        predictor(torch.zeros(batch_size, size_wh[1], size_wh[0], 3, dtype=torch.uint8), timed=False)
    if cuda:
        torch.cuda.synchronize(device)
    warm_up_s = time.perf_counter() - t0
    images = predict_images(predictor, image_jobs, num_workers, size_wh, batch_size) if image_jobs else None
    videos = predict_videos(predictor, video_jobs, size_wh, batch_size) if video_jobs else None

    report = {
        'inputs': {'mode': mode, 'given': [str(p) for p in ([inputs] if isinstance(inputs, (str, Path)) else inputs)],
                   'images': len(image_jobs), 'videos': len(video_jobs), 'output_folder': out_root},
        'settings': {'checkpoint': str(ckpt) if ckpt else 'model passed in', 'device': str(device),
                     'precision': predictor.precision, 'input_size': f'{size_wh[0]}x{size_wh[1]}',
                     'batch_size': batch_size, 'compile': compile, 'image_loader_workers': num_workers, 'warm_up_s': warm_up_s},
        'machine': machine_info(device),
        'images': images, 'videos': videos,
        'gpu_memory_GiB': {'model_weights': weights_bytes / 2**30, 'peak_allocated': torch.cuda.max_memory_allocated(device) / 2**30,
                           'peak_reserved': torch.cuda.max_memory_reserved(device) / 2**30,
                           'device_total': torch.cuda.get_device_properties(device).total_memory / 2**30} if cuda else None,
        'renamed': {s: os.path.basename(d) for s, d in jobs if os.path.basename(d) != output_name(s)},
    }
    if mode == 'list':
        report['outputs'] = {s: os.path.basename(d) for s, d in jobs}
    text = format_report(report)
    print(text)
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, f'{REPORT_NAME}.md'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    with open(os.path.join(out_root, f'{REPORT_NAME}.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1)
    return report


def plural(n, word):
    return f'{n} {word}' + ('' if n == 1 else 's')


def machine_rows(h):
    rows = [['CPU', h['cpu']],
            ['CPU cores', f'{h["cpu_logical_cores"]} logical, {h["cpu_cores_usable"]} usable by this process'
                          + (f', container limit {h["cpu_container_limit"]:g}' if h['cpu_container_limit'] else '')],
            ['memory', (f'{h["memory_GiB"]:.1f} GiB' if h['memory_GiB'] else 'unknown')
                       + (f', container limit {h["memory_container_limit_GiB"]:.1f} GiB' if h['memory_container_limit_GiB'] else '')]]
    if 'gpu' in h:
        rows += [['GPU', f'{h["gpu"]}, {h["gpu_memory_GiB"]:.1f} GiB, compute capability {h["gpu_compute_capability"]}, '
                         f'{h["gpus_visible"]} visible'],
                 ['GPU software', f'driver {h["gpu_driver"] or "unknown"}, CUDA {h["cuda"]}, cuDNN {h["cudnn"]}']]
    return rows + [['software', f'torch {h["torch"]}, OpenCV {h["opencv"]}, Python {h["python"]}'], ['OS', h['os']]]


def format_report(r):
    s, i, m = r['settings'], r['inputs'], r['gpu_memory_GiB']
    rows = []
    for kind, res in (('image', r['images']), ('video frame', r['videos'])):
        n = res['count'] if kind == 'image' and res else res['frames'] if res else 0
        if not n:
            continue
        label = plural(n, kind) + (f' ({plural(res["count"], "video")})' if kind == 'video frame' else '')
        for timing, seconds in (('end-to-end: whole loop (read, preprocess, forward, postprocess, save)', res['end_to_end_s']),
                                ('forward only: model forward' + (' (GPU time)' if m else ''), res['forward_s'])):
            rows.append([label, timing, f'{seconds:.2f}', f'{1000 * seconds / n:.1f}', f'{n / seconds:.2f}'])
    lines = ['# BiRefNet-V2 batch inference report', '',
             tabulate([['inputs', f'{i["mode"]}: {plural(i["images"], "image")}, {plural(i["videos"], "video")}'], ['results', i['output_folder']],
                       ['checkpoint', s['checkpoint']],
                       ['settings', f'{s["device"]}, {s["precision"]}, input {s["input_size"]}, {plural(s["batch_size"], "image")} per forward, '
                                    f'{s["image_loader_workers"]} image loader workers, compile {s["compile"]}'],
                       ['warm-up', f'{s["warm_up_s"]:.1f} s before timing starts (first forwards' + (', compilation)' if s['compile'] else ')')]],
                      headers=['run', ''], tablefmt='github', disable_numparse=True),
             '', tabulate(machine_rows(r['machine']), headers=['machine', ''], tablefmt='github', disable_numparse=True),
             '', tabulate(rows, headers=['items', 'timing', 'total (s)', 'per item (ms)', 'items / s'], tablefmt='github',
                          disable_numparse=True, colalign=('left', 'left', 'right', 'right', 'right'))]
    if m:
        lines += ['', tabulate([['model weights', f'{m["model_weights"]:.2f}'],
                                ['peak allocated by tensors (weights + activations)', f'{m["peak_allocated"]:.2f}'],
                                ['peak reserved by PyTorch (nvidia-smi shows this plus the CUDA context)', f'{m["peak_reserved"]:.2f}'],
                                ['device total', f'{m["device_total"]:.2f}']],
                               headers=['GPU memory', 'GiB'], tablefmt='github', disable_numparse=True, colalign=('left', 'right'))]
    failed = [f for res in (r['images'], r['videos']) if res for f in res['failed']]
    if failed:
        lines += ['', tabulate(failed, headers=['failed input', 'reason'], tablefmt='github', disable_numparse=True)]
    if r['renamed']:
        lines += ['', tabulate(sorted(r['renamed'].items()), headers=['renamed input (its name was taken)', 'result file'], tablefmt='github',
                               disable_numparse=True)]
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True, help='a released checkpoint (.pth)')
    ap.add_argument('--inputs', nargs='+', required=True, help='one folder, or image / video files, or one .txt list of them')
    ap.add_argument('--device', default=None, help='default: cuda if available, else cpu')
    ap.add_argument('--num_workers', type=int, default=None, help='image loader processes (default: min(8, CPU count))')
    ap.add_argument('--compile', action='store_true', help='torch.compile the model: faster for large jobs, see run()')
    ap.add_argument('--size', type=int, nargs=2, metavar=('W', 'H'), default=None,
                    help='size the model works at, both multiples of 32 (default: size in configs/data.py)')
    ap.add_argument('--batch_size', type=int, default=1,
                    help='images (or video frames) per forward; with 1 (default), a mask does not depend on the other inputs')
    args = ap.parse_args()
    run(args.inputs if len(args.inputs) > 1 else args.inputs[0], ckpt=args.ckpt, device=args.device,
        num_workers=args.num_workers, compile=args.compile or None, size=args.size, batch_size=args.batch_size)
