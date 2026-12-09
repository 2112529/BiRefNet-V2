# ONNX, float16 and quantized versions of BiRefNet-V2

The tools that made the `onnx/` folder of the BiRefNet-V2 models on Hugging Face, and the float16 fix of the PyTorch
model. They work on a local copy of a model repository (`hf download ZhengPeng7/BiRefNet-V2-DIS5K --local-dir ...`),
step by step, and check every file they write against the PyTorch model.

## float16

`model.half()` would give NaN on BiRefNet-V2, so the model code refuses it: a few decoder convolutions reach 1e5 to 1e7,
and the DINOv3-L backbone (not the DINOv3-S+ of the lite model) carries values of about 1.4e5 in its residual stream,
beyond the float16 maximum 65504. `fp16_safe.py` rescales the weights of a loaded model so that it computes the same
function with the outputs of its modules inside the float16 range, except the gate logits of the decoder, which only
feed a sigmoid: on the HRSOD model they reach 1.4e5 on the calibration images, and their overflow gives exactly 0 or 1.
All factors are powers of 2, so in float32 the outputs agree to rounding:

- backbone: the residual stream is divided by `s` (patch embedding and prefix tokens / s, the layer scales folded into
  the output projection of every block, LayerNorm eps / s^2); the lateral convolutions of the decoder undo the scale;
- each decoder convolution whose output only feeds a LayerNorm: weights / t (LayerNorm eps / t^2).

```python
from fp16_safe import make_fp16_safe   # needs only torch

model = make_fp16_safe(model).half()   # model: an official BiRefNet-V2 loaded with from_pretrained
pred = model(inputs.half())[-1].sigmoid()
```

The factors of the official models are in their `config.json` (`fp16_rescaling`); for other weights, compute them on a
few images with `python fp16_safe.py --model <model> --images <10 to 20 images>`. The model code and the weights stay
as they are. `diagnose_fp16.py` lists where a model leaves the float16 range.

## The ONNX files

`pipeline.py` runs these steps for each model, writes a record per step and skips the steps already recorded:

| Step | What it does |
| :-- | :-- |
| `refs` | PyTorch outputs on the evaluation images: float32 (TF32 off), and the official forward (bfloat16 autocast) |
| `scales` | the float16 factors from the calibration images; checks the rescaled model in PyTorch, float32 and float16 |
| `fp32` | exports the rescaled model (`export_onnx.py`; the same function in float32, ready for the float16 conversion) and checks it on CPU and GPU |
| `fp16` | converts it to float16 (`convert_fp16.py`, input and output kept float32) and checks it on the GPU |
| `quant` | the 8-bit candidates (`quantize.py`), each checked on the CPU: linear layers weight-only, convolutions with signed or unsigned 8-bit weights, dynamic or static (calibrated); with `--with-4bit` also the 4-bit files, see below |
| `select` | `int8` and `uint8`: the more accurate of dynamic and static |
| `web` | runs every file to release with onnxruntime-web (WebAssembly) in Node.js |
| `publish` | copies the files into `<repo>/onnx/` (`model_quantized.onnx`: of `int8` and `uint8` that ran in WebAssembly, the one with the smaller mean difference to float32) and writes `preprocessor_config.json` and the two `config.json` entries (`repo_files.py`) |
| `tjs` | loads the repository with Transformers.js in Node.js, every dtype |

```bash
python make_samples.py --root <dataset root with <set>/im and <set>/gt> \
    --calibration TR-COD10K=10 TR-CAMO=10 --evaluation TE-CAMO=5 TE-COD10K=5 NC4K=5 CHAMELEON=5 --out samples.json
python pipeline.py --models <local repo> [<local repo> ...] --samples samples.json --work <scratch dir> --records <dir>
python benchmark.py --repo <local repo> --input <scratch dir>/cache/inputs_1024x1024/00.npy \
    --ref <scratch dir>/cache/<repo name>/fp32/00.npy --out bench.json --cpu-runs 2 --cpu-rounds 3
```

Accuracy is measured against the float32 PyTorch model on the evaluation images: the mean absolute difference of the
probability maps, and the IoU of the masks at 0.5.

Why not the quantization recipes of the Transformers.js conversion script: its 8-bit files also quantize the inputs of
the backbone's linear layers, one range per tensor, and their outliers (DINOv3) put half of the inputs of a typical
layer within three quantization steps of zero (mask IoU below 0.12 against float32 on the lite model, for dynamic and
static, signed and unsigned alike), and its 4-bit files skip the linear layers the export writes as Gemm.
`quantize.py` rewrites them as MatMul and quantizes the weights only.

The 4-bit files (`model_q4.onnx`: HQQ, block 16; `model_bnb4.onnx`: NF4, block 16, the attention input projections
8-bit; `model_q4f16.onnx`: `q4` with the rest in float16) are not released, and `pipeline.py` / `quantize.py` build
them only with `--with-4bit`. On the 20 evaluation images, their worst mask IoU against float32 falls to 0.93 / 0.96 /
0.42 / 0.38 (DIS5K / COD / HRSOD / lite), against 0.96 to 0.99 for the 8-bit files; block 16, which their accuracy
needs, makes `q4` as large as 8-bit, `q4` and `bnb4` of the lite model are larger than its 8-bit file (convolutions
stay float32), and none runs more than 2% faster than `model.onnx` on our CPU.

## Requirements

`onnx`, `onnxscript`, `onnxslim`, `onnxconverter-common`, `onnxruntime-gpu` (`onnxruntime` is enough to run the files
on a CPU), the packages of the model (`torch`, `transformers`, `timm`, `einops`) and Python 3.11 or newer.
`pipeline.py`, `references.py`, `diagnose_fp16.py`, the command line of `fp16_safe.py` and the GPU configurations of
`benchmark.py` need a CUDA GPU; `make_fp16_safe` itself runs on any device. The `web` and `tjs` steps need Node.js 20.6
or newer (we used 24.19) and `npm install` in `js/` once.

## In a browser

`js/check_webgpu.html` runs the files of a model with Transformers.js in a browser, on WebGPU or WebAssembly, and
compares the masks of the runs with the first run of the same model on the same image. Run `fp32` first; for the
DIS5K, COD and HRSOD models, run it on `webgpu`, since their `fp32` and `fp16` files do not fit in WebAssembly (4 GB at
most). Serve the page over http with the model repositories next to it, e.g. from a folder holding the page and a
folder `models/` of local copies (`models/BiRefNet-V2_lite-DIS5K/...`):

```bash
python -m http.server 8000 --bind 127.0.0.1   # then open http://localhost:8000/check_webgpu.html
```
