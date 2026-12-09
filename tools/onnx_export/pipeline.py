"""Convert official BiRefNet-V2 models step by step; every step records its result and is skipped once recorded.

    python pipeline.py --models <repo> [<repo> ...] --samples samples.json --work <dir> --records <dir>
                       [--steps refs scales fp32 fp16] [--force <step> ...] [--with-4bit]

Steps (per model):
  refs    PyTorch references on the evaluation images: float32 forward (TF32 off) and the official bfloat16 forward.
  scales  fp16-safe rescaling factors from the calibration images; checks the rescaled model in PyTorch
          (float32 and float16) against the references.
  fp32    exports the rescaled model to <work>/<model>/onnx/model.onnx and checks it on the CPU and the GPU.
  fp16    converts it to <work>/<model>/onnx/model_fp16.onnx and checks it on the GPU.
  quant   builds the 8-bit candidates (dynamic and static; with --with-4bit also q4, bnb4, q4f16, not released: see
          quantize.FOUR_BIT) in <work>/<model>/quant/ and checks each.
  select  int8 / uint8: the more accurate of dynamic and static.
  web     runs every file to release in onnxruntime-web (WebAssembly) in Node (js/, `npm install` there once).
  publish copies the files into <repo>/onnx/ (quantized: the more accurate of int8 / uint8 among those that ran in
          web) and writes preprocessor_config.json and the config.json entries.
  tjs     loads the published repo with transformers.js in Node, every dtype.
Records: <records>/<model>/<step>.json.
"""
import argparse
import copy
import glob
import json
import os

import numpy as np
import torch

from common import load_model, load_samples, preprocess
from evaluate import evaluate_outputs, run_onnx
from fp16_safe import plain_forward
from references import inputs_dir, model_name

STEPS = ('refs', 'scales', 'fp32', 'fp16', 'quant', 'select', 'web', 'publish', 'tjs')


def per_image_not_worse(candidate, official):
    """Image by image: probability error and mask IoU against float32 no worse than those of the official bf16 path."""
    c, o = candidate['vs_fp32']['per_image'], official['vs_fp32']['per_image']
    return all(a['finite'] and a['prob_mean_abs_diff'] <= b['prob_mean_abs_diff'] and a['mask_iou'] >= b['mask_iou']
               for a, b in zip(c, o))


class Run:
    def __init__(self, repo, args):
        self.repo, self.args, self.name = repo, args, model_name(repo)
        self.records = os.path.join(args.records, self.name)
        self.onnx_dir = os.path.join(args.work, self.name, 'onnx')
        self.refs = os.path.join(args.work, 'cache', self.name)
        os.makedirs(self.records, exist_ok=True)
        os.makedirs(self.onnx_dir, exist_ok=True)
        from quantize import FOUR_BIT
        self.four_bit = FOUR_BIT if args.with_4bit else ()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = load_model(self.repo, 'cpu')
        return self._model

    @property
    def size(self):
        return json.load(open(os.path.join(self.repo, 'config.json')))['size']

    @property
    def inputs(self):
        return inputs_dir(os.path.join(self.args.work, 'cache'), self.size)

    def eval_inputs(self):
        return [np.load(p) for p in sorted(glob.glob(os.path.join(self.inputs, '*.npy')))]

    def record(self, step):
        return os.path.join(self.records, f'{step}.json')

    def done(self, step):
        return os.path.exists(self.record(step)) and step not in (self.args.force or [])

    def save(self, step, data):
        json.dump(data, open(self.record(step), 'w'), indent=1)
        print(f'[{self.name}] {step}: {json.dumps(data.get("summary", data))[:600]}', flush=True)

    def step_refs(self):
        model = self.model.cuda()
        os.makedirs(self.inputs, exist_ok=True)
        for kind in ('fp32', 'bf16'):
            os.makedirs(os.path.join(self.refs, kind), exist_ok=True)
        samples = load_samples(self.args.samples, 'evaluation')
        with torch.no_grad():
            for i, (image, _) in enumerate(samples):
                ip = os.path.join(self.inputs, f'{i:02d}.npy')
                if not os.path.exists(ip):
                    np.save(ip, preprocess(image, model.config.size))
                x = torch.from_numpy(np.load(ip)).cuda()
                np.save(os.path.join(self.refs, 'fp32', f'{i:02d}.npy'), plain_forward(model, x).float().cpu().numpy())
                np.save(os.path.join(self.refs, 'bf16', f'{i:02d}.npy'), model(x)[-1].float().cpu().numpy())
        model.cpu()
        official = evaluate_outputs([np.load(p) for p in sorted(glob.glob(os.path.join(self.refs, 'bf16', '*.npy')))],
                                    self.refs)
        self.save('refs', {'images': len(samples), 'summary': {'official_bf16_vs_fp32': official['vs_fp32']['summary']},
                           'official_bf16': official})

    def step_scales(self):
        from fp16_safe import choose_scales, make_fp16_safe, measure
        model = self.model.cuda()
        calib = [torch.from_numpy(preprocess(p, model.config.size)).cuda()
                 for p, _ in load_samples(self.args.samples, 'calibration')]
        scales = choose_scales(model, calib)
        safe = make_fp16_safe(model, scales)
        peak_after = sorted(measure(safe, calib).items(), key=lambda kv: -kv[1])[:10]
        xs = [torch.from_numpy(x).cuda() for x in self.eval_inputs()]
        with torch.no_grad():
            out32 = [plain_forward(safe, x).float().cpu().numpy() for x in xs]
            safe16 = copy.deepcopy(safe).half()
            out16 = [safe16(x.half())[-1].cpu().numpy() for x in xs]
        del safe, safe16
        model.cpu()
        torch.cuda.empty_cache()
        r32, r16 = evaluate_outputs(out32, self.refs), evaluate_outputs(out16, self.refs)
        official = json.load(open(self.record('refs')))['official_bf16']
        self.save('scales', {
            'scales': scales, 'peak_after': peak_after,
            'summary': {'rescaled_fp32_vs_fp32': r32['vs_fp32']['summary'], 'pytorch_fp16_vs_fp32': r16['vs_fp32']['summary'],
                        'pytorch_fp16_not_worse_than_official_bf16': per_image_not_worse(r16, official)},
            'rescaled_fp32': r32, 'pytorch_fp16': r16})

    def step_fp32(self):
        from export_onnx import export
        from fp16_safe import make_fp16_safe
        scales = json.load(open(self.record('scales')))['scales']
        path = os.path.join(self.onnx_dir, 'model.onnx')
        export(make_fp16_safe(self.model.cpu(), scales), path, self.args.opset)
        res = {dev: evaluate_outputs(run_onnx(path, self.inputs, dev), self.refs) for dev in ('cpu', 'cuda')}
        ok = all(r['vs_fp32']['summary']['prob_max_abs_diff_worst'] <= 1e-3 and r['vs_fp32']['summary']['mask_iou_worst'] >= 0.999
                 for r in res.values())
        self.save('fp32', {'file': path, 'bytes': os.path.getsize(path), 'accepted': ok,
                           'summary': {dev: r['vs_fp32']['summary'] for dev, r in res.items()}, 'results': res})

    def calibration_inputs(self):
        folder = os.path.join(self.args.work, 'cache', 'calibration_' + os.path.basename(self.inputs).split('_', 1)[1])
        os.makedirs(folder, exist_ok=True)
        for i, (image, _) in enumerate(load_samples(self.args.samples, 'calibration')):
            p = os.path.join(folder, f'{i:02d}.npy')
            if not os.path.exists(p):
                np.save(p, preprocess(image, self.size))
        return folder

    def step_quant(self):
        import time
        from quantize import EIGHT_BIT, linear_as_matmul, make
        qdir = self.quant_dir
        os.makedirs(qdir, exist_ok=True)
        src = os.path.join(qdir, 'model_linear_as_matmul.onnx')
        linear_as_matmul(os.path.join(self.onnx_dir, 'model.onnx'), src)
        calib, gpu = self.calibration_inputs(), ['CUDAExecutionProvider', 'CPUExecutionProvider']
        results = {}
        for name in EIGHT_BIT + self.four_bit:
            dst, rec = os.path.join(qdir, f'model_{name}.onnx'), {}
            try:
                t0 = time.time()
                make(name, src, dst, calib, gpu)
                rec.update(file=dst, bytes=os.path.getsize(dst), build_s=round(time.time() - t0, 1))
                rec['device'] = 'cuda' if name == 'q4f16' else 'cpu'  # float16 kernels are a GPU / WebGPU matter
                t0 = time.time()
                outputs = run_onnx(dst, self.inputs, rec['device'])
                np.save(os.path.join(qdir, f'outputs_{name}.npy'), np.concatenate(outputs))  # logits, image order
                res = evaluate_outputs(outputs, self.refs)
                rec.update(run_s=round(time.time() - t0, 1), summary=res['vs_fp32']['summary'], results=res)
            except Exception as e:  # recorded and reported per variant, the other variants still run
                rec['error'] = repr(e)
            results[name] = rec
            print(f'[{self.name}] quant {name}: {rec.get("bytes")} B, {rec.get("error") or rec["summary"]}', flush=True)
        os.remove(src)
        self.save('quant', {'summary': {n: r.get('error') or {k: r['summary'][k] for k in ('prob_mean_abs_diff_mean', 'mask_iou_mean', 'mask_iou_worst')}
                                        for n, r in results.items()}, 'results': results})

    @property
    def quant_dir(self):
        return os.path.join(self.args.work, self.name, 'quant')

    def run_js(self, tag, argv, n):
        """Run js/check_onnx_js.mjs on the first n evaluation inputs; compare its logits with the float32 references."""
        import subprocess
        from common import compare_maps
        from evaluate import load_refs
        from ort_utils import cpu_threads
        js = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'js', 'check_onnx_js.mjs')
        inputs, ref = sorted(glob.glob(os.path.join(self.inputs, '*.npy')))[:n], load_refs(self.refs, 'fp32')
        out_dir = os.path.join(self.args.work, self.name, 'js', tag)
        try:
            proc = subprocess.run(['node', js, *argv, out_dir, *inputs], capture_output=True, text=True, timeout=3600,
                                  env=dict(os.environ, JS_THREADS=str(cpu_threads())))
            rec = {'returncode': proc.returncode, 'log': (proc.stdout + proc.stderr)[-1500:]}
        except subprocess.TimeoutExpired as e:  # recorded as a failure of this file, like a non-zero exit
            rec = {'returncode': None, 'log': f'timeout after {e.timeout} s'}
        if rec['returncode'] == 0:
            rec['vs_fp32'] = [compare_maps(np.fromfile(os.path.join(out_dir, os.path.basename(p)[:-4] + '.f32'),
                                                       dtype=np.float32).reshape(ref[i].shape), ref[i])
                              for i, p in enumerate(inputs)]
        print(f'[{self.name}] {tag}: rc={rec["returncode"]} {rec.get("vs_fp32") or rec["log"][-400:]}', flush=True)
        return rec

    def step_select(self):
        """int8 / uint8: the more accurate of dynamic and static (mean probability error against float32, then mean
        mask IoU)."""
        quant = json.load(open(self.record('quant')))['results']
        key = lambda n: (quant[n]['summary']['prob_mean_abs_diff_mean'], -quant[n]['summary']['mask_iou_mean'])
        chosen = {kind: min((n for n in (f'{kind}_dynamic', f'{kind}_static') if 'error' not in quant[n]), key=key)
                  for kind in ('int8', 'uint8')}
        self.save('select', {'summary': chosen, 'chosen': chosen})

    def candidate_file(self, cand):
        return os.path.join(self.onnx_dir, f'model{"" if cand == "fp32" else "_" + cand}.onnx') if cand in ('fp32', 'fp16') \
            else os.path.join(self.quant_dir, f'model_{cand}.onnx')

    def step_web(self):
        """onnxruntime-web with WebAssembly (the CPU runtime of transformers.js in browsers), one image per file to
        release."""
        chosen = json.load(open(self.record('select')))['chosen']
        cands = ['fp32', 'fp16', chosen['int8'], chosen['uint8'], *self.four_bit]
        results = {c: self.run_js(f'ort-web/{c}', ['ort-web', self.candidate_file(c), '-'], 1) for c in cands}
        self.save('web', {'summary': {k: 'ok' if r['returncode'] == 0 else 'FAILED' for k, r in results.items()},
                          'results': results})

    def ran_in_wasm(self, cand):
        r = json.load(open(self.record('web')))['results'].get(cand, {})
        return r.get('returncode') == 0 and all(m['finite'] for m in r['vs_fp32'])

    def release_files(self):
        """{transformers.js dtype: (file name under onnx/, candidate)}; quantized = the more accurate of int8 / uint8
        among those that ran in onnxruntime-web (transformers.js loads it by default on WebAssembly)."""
        chosen = json.load(open(self.record('select')))['chosen']
        quant = json.load(open(self.record('quant')))['results']
        ranked = sorted(('int8', 'uint8'), key=lambda k: (quant[chosen[k]]['summary']['prob_mean_abs_diff_mean'],
                                                         -quant[chosen[k]]['summary']['mask_iou_mean']))
        quantized = next((chosen[k] for k in ranked if self.ran_in_wasm(chosen[k])), None)
        assert quantized, 'neither 8-bit file runs in onnxruntime-web'
        return {'fp32': ('model.onnx', 'fp32'), 'fp16': ('model_fp16.onnx', 'fp16'),
                'int8': ('model_int8.onnx', chosen['int8']), 'uint8': ('model_uint8.onnx', chosen['uint8']),
                'q8': ('model_quantized.onnx', quantized),
                **{k: (f'model_{k}.onnx', k) for k in self.four_bit}}

    def accuracy(self):
        """{dtype: agreement with PyTorch float32 on the evaluation images} of every released file (float32 and the
        quantized files on the CPU, float16 and q4f16 on the GPU)."""
        quant = json.load(open(self.record('quant')))['results']
        acc = {'fp32': json.load(open(self.record('fp32')))['summary']['cpu'],
               'fp16': json.load(open(self.record('fp16')))['summary']['cuda_vs_fp32']}
        acc.update({dt: quant[c]['summary'] for dt, (_, c) in self.release_files().items() if dt not in acc})
        return acc

    def js_config(self):
        """Default dtype of transformers.js: float32; on WebAssembly, the most accurate file that ran there if
        float32 did not (accuracy = mean probability error against float32 on the evaluation images)."""
        acc, files = self.accuracy(), self.release_files()
        in_wasm = [dt for dt, (_, c) in files.items() if self.ran_in_wasm(c)]
        config = {'dtype': 'fp32'}
        if 'fp32' not in in_wasm:
            config['device_config'] = {'wasm': {'dtype': min(in_wasm, key=lambda dt: acc[dt]['prob_mean_abs_diff_mean'])}}
        return config, in_wasm

    def step_publish(self):
        """The release: every file into <repo>/onnx/ (model_quantized as a hard link to the 8-bit file it equals),
        preprocessor_config.json and the two new entries of config.json."""
        import hashlib
        import shutil
        from repo_files import write_repo_configs
        out = os.path.join(self.repo, 'onnx')
        os.makedirs(out, exist_ok=True)
        files, done = self.release_files(), {}
        digest = lambda p: hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest()
        for dt, (name, cand) in files.items():
            src, dst = self.candidate_file(cand), os.path.join(out, name)
            if os.path.lexists(dst):
                os.remove(dst)
            if cand in done:
                os.link(done[cand], dst)
            else:
                shutil.copyfile(src, dst)
                done[cand] = dst
            assert digest(src) == digest(dst), dst
        config, in_wasm = self.js_config()
        write_repo_configs(self.repo, self.repo, json.load(open(self.record('scales')))['scales'], config)
        self.save('publish', {'summary': {'transformers.js_config': config, 'runs_in_wasm': in_wasm,
                                          'bytes': {n: os.path.getsize(os.path.join(out, n)) for n, _ in files.values()}},
                              'accuracy': self.accuracy(), 'sources': files})

    def step_tjs(self):
        """transformers.js in Node (onnxruntime-node, CPU) on the published repo, every dtype, two images each."""
        results = {dt: self.run_js('transformers/' + dt, ['transformers', self.repo, dt], 2)
                   for dt in ('fp32', 'fp16', 'q8', 'int8', 'uint8', *self.four_bit)}
        self.save('tjs', {'summary': {k: 'ok' if r['returncode'] == 0 else 'FAILED' for k, r in results.items()},
                          'results': results})

    def step_fp16(self):
        from convert_fp16 import to_fp16
        src, dst = os.path.join(self.onnx_dir, 'model.onnx'), os.path.join(self.onnx_dir, 'model_fp16.onnx')
        to_fp16(src, dst)
        res = evaluate_outputs(run_onnx(dst, self.inputs, 'cuda'), self.refs)
        official = json.load(open(self.record('refs')))['official_bf16']
        ok = per_image_not_worse(res, official)
        self.save('fp16', {'file': dst, 'bytes': os.path.getsize(dst), 'accepted': ok,
                           'summary': {'cuda_vs_fp32': res['vs_fp32']['summary'], 'not_worse_than_official_bf16': ok},
                           'results': res})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--samples', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--records', required=True)
    ap.add_argument('--steps', nargs='+', default=list(STEPS), choices=STEPS)
    ap.add_argument('--force', nargs='*', choices=STEPS)
    ap.add_argument('--opset', type=int, default=18)
    ap.add_argument('--with-4bit', action='store_true', help='also build, check and publish q4, bnb4 and q4f16')
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runs = [Run(repo, args) for repo in args.models]
    for step in args.steps:  # one step for every model before the next step
        for run in runs:
            if not run.done(step):
                getattr(run, f'step_{step}')()


if __name__ == '__main__':
    main()
