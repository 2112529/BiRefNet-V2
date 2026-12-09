"""Latency and memory of the formats of a BiRefNet-V2 model, batch 1 at config.size.

    python benchmark.py --repo <model repo with onnx/> --input <preprocessed .npy> --out <json>
                        [--configs gpu:torch-bf16 ... cpu:ort-q8 ...] [--gpu-runs 20] [--cpu-runs 3] [--cpu-rounds 1]
                        [--merge]

Every configuration runs in a fresh process, so its memory is the peak of that process alone: GPU memory = what
nvidia-smi reports for the process after the timed runs (CUDA context included; the caching allocators of PyTorch and
onnxruntime keep their peak), CPU memory = peak resident set size. GPU processes are started a few at a time to overlap
their imports, and only one at a time measures; CPU ones run one by one. Latency = one call on a CPU input, the copies to and from the GPU
included. GPU: PyTorch bfloat16 (the official forward), PyTorch float16 (fp16_safe), onnxruntime CUDA (float32 with
its default TF32, float16). CPU: onnxruntime with the cgroup CPU quota as threads.
"""
import argparse
import fcntl
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX_FILES = {'fp32': 'model.onnx', 'fp16': 'model_fp16.onnx', 'int8': 'model_int8.onnx', 'uint8': 'model_uint8.onnx',
              'q8': 'model_quantized.onnx', 'q4': 'model_q4.onnx', 'bnb4': 'model_bnb4.onnx', 'q4f16': 'model_q4f16.onnx'}
# The 4-bit files (gpu:ort-q4f16, cpu:ort-q4, cpu:ort-bnb4) are not released (quantize.FOUR_BIT): pass them in --configs.
DEFAULT_CONFIGS = ['gpu:torch-bf16', 'gpu:torch-fp16', 'gpu:ort-fp32', 'gpu:ort-fp16',
                   'cpu:ort-fp32', 'cpu:ort-q8', 'cpu:ort-int8', 'cpu:ort-uint8']


def gpu_memory_mib(pid):
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout
    return sum(int(m) for p, m in (line.split(', ') for line in out.strip().splitlines()) if int(p) == pid)


def measure(config, repo, x, runs, warmup, lock):
    """Runs in the child process; returns logits of the input, latencies and memory."""
    device, kind = config.split(':')
    sync = lambda: None
    if kind.startswith('torch-'):
        import torch
        sys.path.insert(0, HERE)
        from common import load_model
        from fp16_safe import make_fp16_safe
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        with open(lock, 'w') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            model = load_model(repo, 'cpu')
            if kind == 'torch-fp16':
                model = make_fp16_safe(model).half()
            model = model.cuda()
            xt, sync = torch.from_numpy(x), torch.cuda.synchronize
            dtype = torch.float16 if kind == 'torch-fp16' else torch.float32
            with torch.inference_mode():
                call = lambda: model(xt.cuda().to(dtype))[-1].float().cpu().numpy()
                out, lat = timed(call, runs, warmup, sync)
            mem = gpu_memory_mib(os.getpid())
    else:
        sys.path.insert(0, HERE)
        from ort_utils import run, session
        with open(lock, 'w') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            sess = session(os.path.join(repo, 'onnx', ONNX_FILES[kind[4:]]), 'cuda' if device == 'gpu' else device,
                           tf32=True)
            out, lat = timed(lambda: run(sess, x), runs, warmup, sync)
            mem = gpu_memory_mib(os.getpid()) if device == 'gpu' else None
    return out, {'latency_ms_median': float(np.median(lat)), 'latency_ms_mean': float(np.mean(lat)), 'runs': len(lat),
                 'latencies_ms': [float(v) for v in lat], 'gpu_memory_mib': mem,
                 'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def timed(call, runs, warmup, sync):
    for _ in range(warmup):
        out = call()
    lat = []
    for _ in range(runs):
        sync()
        t0 = time.perf_counter()
        out = call()
        sync()
        lat.append((time.perf_counter() - t0) * 1000)
    return out, lat


def pooled(rounds):
    """One configuration measured in several processes: the latencies pooled, the largest peak memory."""
    errors = [r for r in rounds if 'error' in r]
    if errors:
        return errors[0]
    lat = [v for r in rounds for v in r['latencies_ms']]
    return dict(rounds[-1], latency_ms_median=float(np.median(lat)), latency_ms_mean=float(np.mean(lat)), runs=len(lat),
                latencies_ms=lat, processes=len(rounds), peak_rss_mib=max(r['peak_rss_mib'] for r in rounds))


def child(args):
    x = np.load(args.input)
    out, res = measure(args.child, args.repo, x, args.runs, args.warmup, args.lock)
    np.save(args.child_out, out)
    print(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--input', required=True, help='a preprocessed 1 x 3 x H x W float32 .npy (references.py)')
    ap.add_argument('--ref', help='float32 logits of that input, to check every configuration computes the same map')
    ap.add_argument('--out')
    ap.add_argument('--configs', nargs='+', default=DEFAULT_CONFIGS)
    ap.add_argument('--gpu-runs', type=int, default=20)
    ap.add_argument('--cpu-runs', type=int, default=3)
    ap.add_argument('--cpu-rounds', type=int, default=1, help='measure the CPU configurations in turn this many times')
    ap.add_argument('--merge', action='store_true', help='keep the configurations of an existing --out file not run now')
    ap.add_argument('--parallel-imports', type=int, default=3)
    ap.add_argument('--child', help=argparse.SUPPRESS)
    ap.add_argument('--child-out', help=argparse.SUPPRESS)
    ap.add_argument('--runs', type=int, help=argparse.SUPPRESS)
    ap.add_argument('--warmup', type=int, help=argparse.SUPPRESS)
    ap.add_argument('--lock', help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args)
    work = tempfile.mkdtemp(prefix='birefnet_v2_benchmark_')  # the outputs of the child processes and their lock
    lock = os.path.join(work, 'lock')

    def launch(config):
        gpu = config.startswith('gpu:')
        out_npy = os.path.join(work, config.replace(':', '_') + '.npy')
        cmd = [sys.executable, os.path.abspath(__file__), '--repo', args.repo, '--input', args.input, '--child', config,
               '--child-out', out_npy, '--runs', str(args.gpu_runs if gpu else args.cpu_runs),
               '--warmup', '3' if gpu else '1', '--lock', lock]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode:
            return config, {'error': proc.stderr[-2000:]}
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        if args.ref:
            from common import compare_maps
            res['vs_fp32_on_this_input'] = compare_maps(np.load(out_npy), np.load(args.ref))
        print(config, json.dumps(res), flush=True)
        return config, res

    sys.path.insert(0, HERE)
    results = json.load(open(args.out))['results'] if args.merge and args.out and os.path.exists(args.out) else {}
    with ThreadPoolExecutor(args.parallel_imports) as pool:
        results.update(pool.map(launch, [c for c in args.configs if c.startswith('gpu:')]))
    # CPU configurations one at a time (an importing process would take CPU time from the measured one), in turn for
    # several rounds, the order rotated each round: a slow spell of the machine then falls on every configuration alike.
    cpu = [c for c in args.configs if not c.startswith('gpu:')]
    rounds = {}
    for r in range(args.cpu_rounds):
        for config, res in map(launch, cpu[r % len(cpu):] + cpu[:r % len(cpu)] if cpu else []):
            rounds.setdefault(config, []).append(res)
    results.update({config: pooled(res) for config, res in rounds.items()})
    shutil.rmtree(work)
    if args.out:
        json.dump({'repo': args.repo, 'input': args.input, 'cpu_rounds': args.cpu_rounds, 'results': results},
                  open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
