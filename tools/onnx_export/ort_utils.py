"""ONNX Runtime sessions and batched evaluation of an ONNX model on a list of preprocessed images."""
import os

import numpy as np
import onnxruntime as ort

from common import INPUT_NAME, OUTPUT_NAME

ort.preload_dlls()  # CUDA / cuDNN of the installed nvidia wheels (the ones torch uses)


def cpu_threads():
    """CPU threads to use: the cgroup CPU quota (cgroup v2 or v1) when there is one, else the CPUs this process may
    run on. In containers os.cpu_count() is the host's count, far above the quota."""
    for quota_file, period_file in (('/sys/fs/cgroup/cpu.max', None),
                                    ('/sys/fs/cgroup/cpu/cpu.cfs_quota_us', '/sys/fs/cgroup/cpu/cpu.cfs_period_us')):
        try:
            values = open(quota_file).read().split()
            quota, period = values if period_file is None else (values[0], open(period_file).read().strip())
            if quota not in ('max', '-1'):
                return max(1, int(int(quota) / int(period)))
        except (OSError, ValueError):
            pass
    return len(os.sched_getaffinity(0))


def session(path, device='cpu', tf32=False):
    """device: 'cpu' or 'cuda'. tf32=False keeps float32 matmuls exact on the GPU (reference comparisons)."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = cpu_threads()
    if device == 'cuda':
        providers = [('CUDAExecutionProvider', {'use_tf32': int(tf32)}), 'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']
    sess = ort.InferenceSession(path, opts, providers=providers)
    if device == 'cuda' and sess.get_providers()[0] != 'CUDAExecutionProvider':
        raise RuntimeError(f'CUDA execution provider unavailable for {path}: {sess.get_providers()}')
    return sess


def input_dtype(sess):
    return np.float16 if sess.get_inputs()[0].type == 'tensor(float16)' else np.float32


def run(sess, x):
    """x: 1 x 3 x H x W float32 numpy array; returns the float32 logit map."""
    out = sess.run([OUTPUT_NAME], {INPUT_NAME: x.astype(input_dtype(sess))})[0]
    return out.astype(np.float32)
