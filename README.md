<h1 align="center">BiRefNet-V2: Rethinking Bilateral Reference for High-Resolution Dichotomous Image Segmentation</h1>

<div align='center'>
    <a href='https://scholar.google.com/citations?user=TZRzWOsAAAAJ' target='_blank'><strong>Peng Zheng</strong></a><sup> 1</sup>,&thinsp;
    <a href='https://scholar.google.com/citations?user=kakwJ5QAAAAJ' target='_blank'><strong>Deng-Ping Fan</strong></a><sup> 2</sup>,&thinsp;
    <a href='https://scholar.google.com/citations?user=-eey0pkAAAAJ' target='_blank'><strong>Binglu Wang</strong></a><sup> 3</sup>,&thinsp;
    <a href='https://scholar.google.com/citations?user=stFCYOAAAAAJ' target='_blank'><strong>Nicu Sebe</strong></a><sup> 1</sup>
</div>

<div align='center'>
    <sup>1 </sup>University of Trento&ensp;  <sup>2 </sup>Nankai University&ensp;  <sup>3 </sup>Northwestern Polytechnical University
</div>

<br />

<div align="center" style="display: flex; justify-content: center; flex-wrap: wrap;">
  <a href='https://arxiv.org/pdf/2611.11272'><img src='https://img.shields.io/badge/arXiv-Paper-red'></a>&ensp;
  <a href='https://huggingface.co/papers/2611.11272'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20HF-Paper-red'></a>&ensp;
  <a href='https://drive.google.com/file/d/13yn8jRM0yA-8WVzJKgT5fBZQ1_mHT-p2/view'><img src='https://img.shields.io/badge/Supplementary-PDF-red'></a>&ensp;
  <a href='https://drive.google.com/drive/folders/1aeMD3kEpTymxEzgv9H7YvMl6e0QqFUJH'><img src='https://img.shields.io/badge/GDrive-Stuff-green'></a>&ensp;
  <a href='https://huggingface.co/collections/ZhengPeng7/birefnet-v2'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20HF-Models-blue'></a>&ensp;
  <a href='https://huggingface.co/spaces/ZhengPeng7/BiRefNet_demo'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20HF-Space-blue'></a>&ensp;
  <a href='#onnx-runtime-and-transformersjs'><img src='https://img.shields.io/badge/ONNX-fp32%20%7C%20fp16%20%7C%208--bit-blue'></a>&ensp;
  <a href='#comfyui'><img src='https://img.shields.io/badge/ComfyUI-Native%20support-blue'></a>&ensp;
  <a href='https://github.com/ZhengPeng7/BiRefNet'><img src='https://img.shields.io/badge/BiRefNet-v1-lightgrey'></a>&ensp;
  <a href='LICENSE'><img src='https://img.shields.io/badge/License-MIT-yellow'></a>&ensp;
  <a href='#commercial-use-of-the-released-weights'><img src='https://img.shields.io/badge/Commercial%20use-Yes%2C%20see%20conditions-brightgreen'></a>&ensp;
  <img src='https://visitor-badge.laobi.icu/badge?page_id=ZhengPeng7.BiRefNet-V2&left_text=Visitors&left_color=%23555555&right_color=%233977dd'>&ensp;
</div>

<div align="center">
  <a href='https://paperswithcode.co/api/v1/papers/2611.11272/leaderboard-badge-link?eval=53064'><img src='https://paperswithcode.co/api/v1/papers/2611.11272/leaderboard-badge.svg?eval=53064&live=1' alt='Papers with Code leaderboard rank on DIS-TE (1-4)'></a>
  <a href='https://paperswithcode.co/api/v1/papers/2611.11272/leaderboard-badge-link?eval=53065'><img src='https://paperswithcode.co/api/v1/papers/2611.11272/leaderboard-badge.svg?eval=53065&live=1' alt='Papers with Code leaderboard rank on DIS-VD'></a>
  <a href='https://paperswithcode.co/api/v1/papers/2611.11272/leaderboard-badge-link?eval=52376'><img src='https://paperswithcode.co/api/v1/papers/2611.11272/leaderboard-badge.svg?eval=52376&live=1' alt='Papers with Code leaderboard rank on COD10K'></a>
  <a href='https://paperswithcode.co/api/v1/papers/2611.11272/leaderboard-badge-link?eval=52375'><img src='https://paperswithcode.co/api/v1/papers/2611.11272/leaderboard-badge.svg?eval=52375&live=1' alt='Papers with Code leaderboard rank on CAMO'></a>
</div>

<br />

<p align="center">
  <img src="https://drive.google.com/thumbnail?id=1A-QpGcCRsTUPNFbPDUGv2MJnsp2g0OiB&sz=h600" alt="A hammock with a rope net on a lawn; a sliding line reveals the mask predicted by BiRefNet-V2, then the foreground extracted with it on a green screen" width="55.6%" />
  <img src="https://drive.google.com/thumbnail?id=1gXvGzlqiti5zkw448Fh2A9ssYo9-8Fe8&sz=h600" alt="A windmill with thin blades and wires against the sky; a sliding line reveals the mask predicted by BiRefNet-V2, then the foreground extracted with it on a green screen" width="34%" />
  <br />
  <sub>Two images of <a href="https://xuebinqin.github.io/dis/index.html">DIS-TE4</a>. The sliding line reveals the mask predicted by BiRefNet-V2, and then the foreground extracted with it.</sub>
</p>

> **S+ video experiments in this fork** · [Video training, inference, evaluation and memory ablations](docs/SPLUS_VIDEO.md) · [Dual-head image baseline](docs/SPLUS_MATTING.md)

This repo is the official implementation of "**BiRefNet-V2: Rethinking Bilateral Reference for High-Resolution Dichotomous Image Segmentation**" ([___arXiv 2026___](https://arxiv.org/pdf/2611.11272)).

BiRefNet-V2 is the successor of [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (___CAAI AIR 2024___). It keeps the bilateral-reference idea and rebuilds how the two references work: the inward reference now preserves locality and is gated by semantics, the outward reference learns its own boundary stream, and the whole framework is modernized around a mostly-frozen [DINOv3](https://github.com/facebookresearch/dinov3) backbone. The result is state-of-the-art performance on DIS5K, high-resolution salient object detection (HRSOD) and camouflaged object detection (COD) across all 13 evaluation sets, with **50 training epochs instead of 600**.

> [!IMPORTANT]
> **Commercial use of the released weights**
>
> **Short answer: yes, the released weights may be used commercially**, provided you comply with the [**MIT License**](https://opensource.org/license/mit) and with Meta's [**DINOv3 License**](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), which covers the DINOv3 backbone embedded in the checkpoints. The DINOv3 License permits commercial use but carries its own use restrictions (e.g., no military use); please read it in full. You do **not** need to comply with, or obtain permission under, the terms of the training datasets, even though some of them are non-commercial / research-only.
>
> The reasons, what this does not cover, and the disclaimer (this is the author's own assessment, **not legal advice**) are in [Commercial Use of the Released Weights](#commercial-use-of-the-released-weights).

> [!NOTE]
> **What is released now** is the academic side of the work: the results and weights of the paper's benchmarks (DIS, COD, HRSOD).
>
> **These weights can be tried right now**: in the browser on the [online demo](https://huggingface.co/spaces/ZhengPeng7/BiRefNet_demo), in [ComfyUI](#comfyui) (native support since v0.48.0), and with ONNX Runtime or Transformers.js from the [ONNX files](#onnx-runtime-and-transformersjs) on Hugging Face.
>
> **We need more GPU resources** to train BiRefNet-V2 for general practical use (background removal, matting, higher resolutions). The data pool is in place (see [Datasets](#datasets)); the compute is not. If you are interested in cooperating, please contact me at zhengpeng0108@gmail.com. Until then, the general-use weights of [BiRefNet (v1)](https://github.com/ZhengPeng7/BiRefNet) remain the ones to use in applications.


## Contents

- [[News]](#news-newspaper)
- [[What Is New in V2]](#what-is-new-in-v2)
- [[Quick Start]](#quick-start): [Hugging Face](#load-birefnet-v2-from-hugging-face) · [Your own image](#run-a-released-checkpoint-on-your-own-image) · [Batch inference](#batch-inference-on-folders-file-lists-and-videos) · [ONNX](#onnx-runtime-and-transformersjs) · [ComfyUI](#comfyui) · [Online demo](#online-demo)
- [[Model Zoo]](#model-zoo): [Standard and lite](#standard-and-lite-models-speed-and-gpu-memory) · [General use](#models-for-general-use-in-practical-applications) · [Paper benchmarks](#models-in-the-paper-for-comparison-on-benchmarks) · [Ready-to-use formats](#ready-to-use-formats-of-the-models-on-hugging-face) · [Backbone scaling](#backbone-scaling-dis5k)
- [[Results]](#results): [Practical applications](#results-in-practical-applications) · [Quantitative](#quantitative-results-on-benchmarks) · [Qualitative](#qualitative-results) · [Efficiency](#efficiency)
- [[Usage]](#usage): [Environment setup](#environment-setup) · [Dataset preparation](#dataset-preparation) · [Paths and settings](#paths-and-settings) · [Run](#run) · [Fine-tuning](#fine-tuning-on-your-own-data)
- [[Datasets]](#datasets)
- [[Repository Structure]](#repository-structure)
- [[Third-Party Creations]](#third-party-creations)
- [[License]](#license)
- [[Commercial Use of the Released Weights]](#commercial-use-of-the-released-weights): [Reasons](#why-the-non-commercial-terms-of-some-training-datasets-do-not-affect-your-use-of-the-weights) · [Not covered](#what-this-does-not-cover) · [Disclaimer](#disclaimer)
- [[Citation]](#citation)
- [[Contact]](#contact)


## News :newspaper:

<!-- TODO(release): add one line per release event (code, benchmark weights, general-use weights). -->
* **`Dec 9, 2026`:**  [ComfyUI](https://github.com/Comfy-Org/ComfyUI) supports BiRefNet-V2 natively since [v0.48.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0), with no custom node needed: see [ComfyUI](#comfyui). Thanks to [Kijai](https://github.com/kijai) and [Comfy-Org](https://github.com/Comfy-Org)!
* **`Dec 9, 2026`:**  We released the tools that export BiRefNet-V2 to ONNX, float16 and 8-bit models: [`tools/onnx_export/`](tools/onnx_export) and the notebook [`tutorials/onnx_export.ipynb`](tutorials/onnx_export.ipynb).
* **`Dec 7, 2026`:**  We added ONNX files (float32, float16 and 8-bit) to every BiRefNet-V2 model on [Hugging Face](https://huggingface.co/collections/ZhengPeng7/birefnet-v2), for ONNX Runtime and Transformers.js: see [ONNX Runtime and Transformers.js](#onnx-runtime-and-transformersjs).
* **`Dec 4, 2026`:**  We released the BiRefNet-V2 models on [Hugging Face](https://huggingface.co/collections/ZhengPeng7/birefnet-v2), and updated the [online demo](https://huggingface.co/spaces/ZhengPeng7/BiRefNet_demo) with them.
* **`Nov 8, 2026`:**  We released our paper on [arXiv](https://arxiv.org/pdf/2611.11272).


## What Is New in V2

<p align="center">
  <picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=1rKXCb7r4Kn4mr2jVxrJJiLi2265e4l_H&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=1rKXCb7r4Kn4mr2jVxrJJiLi2265e4l_H&sz=w1000" alt="Overall architecture of BiRefNet-V2: a DINOv3-L encoder with its last six blocks fine-tuned, a pyramid neck, and a five-stage decoder in which every stage takes in the image through the gated inward reference and the three coarsest stages add the outward reference" width="100%" /></picture>
  <br />
  <sub>Overall architecture of BiRefNet-V2 (Fig. 3 of the paper; "Fig. 4" and "Fig. 5" inside it are figures of the paper).</sub>
</p>

<details><summary>Component-by-component comparison of BiRefNet and BiRefNet-V2</summary>

| Component | BiRefNet | BiRefNet-V2 |
| :-- | :-- | :-- |
| Backbone | Swin-L, fine-tuned | DINOv3-L, only the last stage tuned |
| Norm / activation | BatchNorm / ReLU | LayerNorm / GELU |
| Inward reference | grid-split patches, ungated | space-to-depth + overlapping patches, gated by a Semantically Guided Gate |
| Outward reference | image gradient, 1 channel | learned boundary stream with prediction-gated edge supervision, full channel |
| Decoder block | conv (+ deformable conv) | dual-branch: conv + large-kernel attention |
| Optimizer / schedule | Adam, 600 epochs | [Lion](https://github.com/lucidrains/lion-pytorch), 50 epochs |
| Trainable parameters | 215M | 84.9M |

</details>

What this buys in practice (all numbers from the paper; `1024x1024` input, bf16 mixed precision, batch size 1, a single RTX 5090 unless stated):

+ **Accuracy.** [DIS5K](https://xuebinqin.github.io/dis/index.html) (DIS-TE1~4): maxF `.896 -> .936`, HCE `916 -> 736`.
+ **Training cost.** 50 epochs on DIS5K instead of 600; a training step fits in `6.5 GB` of GPU memory at batch size 1 (`11.4 GB` at batch size 2).
+ **Inference.** `18.4 FPS` with a `3.2 GB` peak memory footprint (BiRefNet: `15.3 FPS`, `3.5 GB`). The code here runs inference with bf16 weights instead, which is faster and needs less memory: see [Standard and lite models](#standard-and-lite-models-speed-and-gpu-memory).
+ **Native high resolution.** A 32 GB GPU trains at up to `2432x2432` and infers at up to `3968x3968`; a 268 GB GPU trains at up to `7552x7552`.
+ **One decoder, five encoder sizes.** From DINOv3-S+ (35M parameters, `34.1 FPS`) to DINOv3-7B (6.7B parameters); see [Backbone scaling](#backbone-scaling-dis5k).


## Quick Start

#### Load BiRefNet-V2 from Hugging Face

```python
from transformers import AutoModelForImageSegmentation
model = AutoModelForImageSegmentation.from_pretrained('ZhengPeng7/BiRefNet-V2-DIS5K', trust_remote_code=True)
model.bfloat16().to('cuda').eval()   # inference on a GPU; on a CPU and for training, leave out .bfloat16()
```

This needs no clone of this repo: the model code and the weights come from the Hub, nothing else is downloaded, and the outputs are the same as those of the code here with the corresponding checkpoint. The models on the Hub are gathered in [this collection](https://huggingface.co/collections/ZhengPeng7/birefnet-v2) and linked from the [Model Zoo](#model-zoo); the model card of each gives a complete example on one image.

`.bfloat16()` makes the whole network run in bf16: on an RTX 5090 at `1024x1024`, 41.7 ms per image and 1.8 GiB of GPU memory, against 49.6 ms and 3.1 GiB without it (float32 weights under bf16 autocast); [Standard and lite models](#standard-and-lite-models-speed-and-gpu-memory) gives both model sizes at three input sizes. On DIS-VD and DIS-TE1~4, no score of the two DIS5K models changes by more than `.0006` (HCE, measured for the default model on DIS-TE1~3: by at most `0.2%`). Leave it out on a CPU, where bf16 can be ten times slower, and for training: at a fine-tuning learning rate, most optimizer steps are too small to change a bf16 weight.

#### Run a released checkpoint on your own image

Download a checkpoint from the [Model Zoo](#model-zoo), set up the environment as in [Usage](#usage), and run the snippet below from the repo root. The checkpoint already contains the backbone, so no other weights are needed.

<details><summary>Full example: load a checkpoint, save the mask and the cut-out, and change the working resolution</summary>

```python
import torch
from PIL import Image
from torchvision import transforms

from configs.config import config
from models.birefnet_v2 import BiRefNetV2
from utils import check_state_dict

model = BiRefNetV2(bb_pretrained=False)
state_dict = torch.load('BiRefNet-V2-DIS-epoch_32.pth', map_location='cpu', weights_only=True)
model.load_state_dict(check_state_dict(state_dict))
model.bfloat16().to('cuda').eval()   # inference on a GPU; on a CPU and for training, leave out .bfloat16()

image = Image.open('your_image.jpg').convert('RGB')
transform = transforms.Compose([
    transforms.Resize(config.size[::-1]),   # config.size is (W, H): 1024x1024 by default
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
inputs = transform(image).unsqueeze(0).to('cuda')

with torch.no_grad():
    pred = model(inputs)[-1].float().sigmoid()   # 1 x 1 x H x W, values in [0, 1]; .float() goes before .sigmoid()

mask = transforms.functional.to_pil_image((pred[0] * 255).round().byte().cpu()).resize(image.size)
mask.save('your_image_mask.png')
image.putalpha(mask)
image.save('your_image_foreground.png')
```

The model always works at `config.size` (it resizes its input to that size internally). To run at another resolution, change `size` in `configs/data.py`.

</details>

#### Batch inference on folders, file lists and videos

[`tutorials/batch_inference.py`](tutorials/batch_inference.py) predicts many images and videos in one go; the notebook [`tutorials/batch_inference.ipynb`](tutorials/batch_inference.ipynb) runs the same code step by step and shows a few results.

```shell
# One folder: every image and video under it, in all sub-folders -> <folder>-predictions/, same structure.
python tutorials/batch_inference.py --ckpt BiRefNet-V2-DIS-epoch_32.pth --inputs /path/to/folder
# A list of files, or one .txt file with one path per line -> tutorials/pred_results/, flat.
python tutorials/batch_inference.py --ckpt BiRefNet-V2-DIS-epoch_32.pth --inputs a.jpg b/c.png d.mp4
```

<details><summary>Output files, the timing report, and the options --size, --batch_size and --compile</summary>

- Images give PNG masks and videos give MP4 mask videos, at the original size and frame rate. The masks are the same as those of `inference.py`: on a GPU the network runs in bf16, on a CPU in float32.
- When two inputs would get the same result name (two `img.jpg` in a list, or `img.jpg` and `img.png` in one folder), the later one gets `_1`, `_2`, ...
- At the end, a report is printed and saved next to the results (`inference_report.md` / `.json`): the time per image or video frame for the whole loop (reading, preprocessing, forward, postprocessing, saving) and for the model forward alone, the peak GPU memory, and the machine (CPU, memory, GPU, driver and software versions).
- `--size W H` sets the size the model works at (both multiples of 32; default `1024 1024`, from `configs/data.py`), e.g. `--size 1088 1440` for portrait photos.
- `--batch_size N` puts N images (or video frames) into one forward. With the default 1, a mask does not depend on the other inputs; with N = 4, about 1.7% of the mask pixels change slightly (0.02% cross the 0.5 threshold). On an RTX 5090 at `1024x1024`, a batch of 8 takes 2% less time per image than single images with the standard model (40.7 against 41.7 ms) and 10% less with the lite model (16.6 against 18.4 ms), and the peak GPU memory grows from 1.8 to 9.9 GiB and from 1.2 to 9.2 GiB.
- `--compile` runs the model through `torch.compile`. After a one-off compilation (on an RTX 5090, 50 to 80 s the first time; less once PyTorch has cached the compiled kernels), the forward at `1024x1024` takes 24% less time with the standard model (41.7 -> 31.5 ms per image) and 38% less with the lite model (18.4 -> 11.4 ms), so it pays off from about 7,000 and 7,500 images. Up to 2% of the mask pixels then change slightly, and about 0.03% cross the 0.5 threshold.

</details>

#### ONNX Runtime and Transformers.js

Every model on Hugging Face also comes as ONNX files, in the `onnx/` folder of its repo, in three precisions: float32 (`model.onnx`), float16 (`model_fp16.onnx`) and 8-bit (`model_quantized.onnx`). They run with [ONNX Runtime](https://onnxruntime.ai) and, in JavaScript and in browsers, with [Transformers.js](https://huggingface.co/docs/transformers.js); neither PyTorch nor a clone of this repo is needed. The models and their file sizes are listed in the [Model Zoo](#ready-to-use-formats-of-the-models-on-hugging-face).

<details><summary>Examples: ONNX Runtime in Python, and Transformers.js</summary>

With ONNX Runtime in Python:

```python
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

session = ort.InferenceSession(hf_hub_download('ZhengPeng7/BiRefNet-V2-DIS5K', 'onnx/model.onnx'),
                               providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])

image = Image.open('your_image.jpg').convert('RGB')
x = np.asarray(image.resize((1024, 1024), Image.BILINEAR), dtype=np.float32) / 255
x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
logits = session.run(None, {'input_image': x.transpose(2, 0, 1)[None]})[0][0, 0]
mask = Image.fromarray(np.uint8(np.round(255 / (1 + np.exp(-logits.astype(np.float64)))))).resize(image.size)
mask.save('your_image_mask.png')
```

With Transformers.js:

```js
import { AutoModel, AutoProcessor, RawImage } from '@huggingface/transformers';

const model = await AutoModel.from_pretrained('ZhengPeng7/BiRefNet-V2-DIS5K');
const processor = await AutoProcessor.from_pretrained('ZhengPeng7/BiRefNet-V2-DIS5K');

const image = await RawImage.read('your_image.jpg');
const { pixel_values } = await processor(image);
const { output_image } = await model({ input_image: pixel_values });
const mask = await RawImage.fromTensor(output_image[0].sigmoid().mul(255).round().to('uint8')).resize(image.width, image.height);
await mask.save('your_image_mask.png');
```

</details>

<details><summary>Input size, which file to choose, and exporting a checkpoint of your own to ONNX</summary>

The input size of these files is fixed at `1024x1024`. The ONNX section of each model card gives, for every file, its difference to the float32 PyTorch model, the latency and memory we measured, and which file to choose; it also says which file Transformers.js loads by default and how to select another. To make the same files from a checkpoint of your own, use [`tools/onnx_export/`](tools/onnx_export) or the notebook [`tutorials/onnx_export.ipynb`](tutorials/onnx_export.ipynb).

</details>

#### ComfyUI

[ComfyUI](https://github.com/Comfy-Org/ComfyUI) supports BiRefNet-V2 natively since [v0.48.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0): no custom node is needed. Update ComfyUI, put a weight file of [Comfy-Org/BiRefNet-v2](https://huggingface.co/Comfy-Org/BiRefNet-v2) into `ComfyUI/models/background_removal/`, and open the workflow template *Remove Background: BiRefNet v2*, which uses the built-in `LoadBackgroundRemovalModel` and `RemoveBackground` nodes. The [tutorial of ComfyUI](https://docs.comfy.org/tutorials/utility/remove-background-birefnet-v2) goes through these steps. The weight files there are the models of this repo repackaged by Comfy-Org (the [Model Zoo](#ready-to-use-formats-of-the-models-on-hugging-face) says which is which); the native support was implemented by [Kijai](https://github.com/kijai) in [this pull request](https://github.com/Comfy-Org/ComfyUI/pull/18240).

#### Online demo

Try it in the browser on the [Hugging Face Space](https://huggingface.co/spaces/ZhengPeng7/BiRefNet_demo), which runs both the BiRefNet-V2 and the BiRefNet (v1) models.

<!-- TODO(release): Colab notebooks (single image / batch / inference + evaluation). -->


## Model Zoo

All the checkpoints, prediction maps and logs are in one [Google Drive folder](https://drive.google.com/drive/folders/1PRTkau6wH3mXiyr1APd7WV95mHe3Ukog); the checkpoints are also attached to the [`weights` release](https://github.com/ZhengPeng7/BiRefNet-V2/releases/tag/weights) of this repo.

For commercial use of the released weights, see [Commercial Use of the Released Weights](#commercial-use-of-the-released-weights).

#### Standard and lite models: speed and GPU memory

| | [BiRefNet-V2-DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K) | [BiRefNet-V2_lite-DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-V2_lite-DIS5K) | [BiRefNet-DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-DIS5K) (FP16) |
| :-- | :-: | :-: | :-: |
| Backbone | DINOv3-L | DINOv3-S+ | Swin-L |
| Parameters (trainable / all) | 84.9M / 312M | **16.2M** / **35.4M** | 220M / 220M |
| DIS-TE1~4: maxF ↑ / HCE ↓ | **.936** / **736** | .911 / 792 | .896 / 916 |
| FPS / peak GPU memory, `1024x1024` | 24.0 / 1.8 GiB | **54.3** / **1.2 GiB** | 27.2 / 1.6 GiB |
| FPS / peak GPU memory, `2048x2048` | 4.06 / 5.3 GiB | **11.8** / **4.7 GiB** | 7.32 / 5.0 GiB |
| FPS / peak GPU memory, `4096x4096` | 0.430 / 19.2 GiB | 1.66 / **18.3 GiB** | **1.68** / 18.8 GiB |

Measured on an RTX 5090 (32 GB) with PyTorch 2.14.1, batch size 1 and, for BiRefNet-V2, bf16 weights (`.bfloat16()`, which is how the code here runs inference on a GPU). FPS counts the model forward alone, from the median of 20 runs (10 at `2048x2048` and 7 at `4096x4096`); the peak GPU memory is the most GPU memory PyTorch allocated during the forward, weights included. With float32 weights under bf16 autocast instead, the same GPU runs BiRefNet-V2-DIS5K at 20.2 FPS with 3.1 GiB and BiRefNet-V2_lite-DIS5K at 40.5 FPS with 2.0 GiB at `1024x1024`, and runs out of memory at `4096x4096`. The COD and HRSOD models share the architecture of BiRefNet-V2-DIS5K, so their speed and memory are the same.

#### Models for general use in practical applications

*Not available yet.* Training BiRefNet-V2 for general use means a much larger data pool than any benchmark (described, with its filtering, in [docs/DATASETS.md](docs/DATASETS.md)), and that requires GPU resources beyond what we currently have.

**We need more GPU resources to make these models happen. If you are interested in cooperating, please contact me at zhengpeng0108@gmail.com.**

<!-- TODO(release): table of general-use weights (general / matting / human; standard, dynamic and high-resolution variants) with training sets, test set, metrics and download links. -->

#### Models in the paper, for comparison on benchmarks

Every entry comes as a bundle: the checkpoint (bf16 state dict, 625 MB, backbone included), its **prediction maps** on all test sets of the task, the **evaluation logs**, and the **training log**.

| Task | Training sets | Backbone | Checkpoint | Headline scores | Download |
| :---: | :---: | :---: | :--- | :--- | :---: |
| DIS | [DIS5K-TR](https://xuebinqin.github.io/dis/index.html) | DINOv3-L | `BiRefNet-V2-DIS-epoch_32.pth` | maxF `.936`, HCE `736` ([DIS-TE1~4](https://xuebinqin.github.io/dis/index.html)); maxF `.932`, HCE `731` ([DIS-VD](https://xuebinqin.github.io/dis/index.html)) | [GitHub](https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-DIS-epoch_32.pth) / [Google Drive](https://drive.google.com/drive/folders/11mSxblqQkPFaZqdPMBu6Uzlyi8bPTycc) / [Hugging Face](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K) |
| COD | [COD10K-TR](https://github.com/DengPingFan/SINet), [CAMO-TR](https://sites.google.com/view/ltnghia/research/camo) | DINOv3-L | `BiRefNet-V2-COD-epoch_12.pth` | $S_m$ `.925` ([CAMO-TE](https://sites.google.com/view/ltnghia/research/camo)), `.934` ([COD10K-TE](https://github.com/DengPingFan/SINet)), `.928` ([NC4K](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment)) | [GitHub](https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-COD-epoch_12.pth) / [Google Drive](https://drive.google.com/drive/folders/1qcqBAsOdh09Lo8JU3_YV_ZrJOTFskrul) / [Hugging Face](https://huggingface.co/ZhengPeng7/BiRefNet-V2-COD) |
| HRSOD | [DUTS-TR](https://saliencydetection.net/duts/) | DINOv3-L | `BiRefNet-V2-HRSOD_DUTS-epoch_10.pth` | $S_m$ `.974` ([DAVIS-S](https://github.com/yi94code/HRSOD)), `.962` ([HRSOD-TE](https://github.com/yi94code/HRSOD)), `.943` ([UHRSD-TE](https://github.com/iCVTEAM/PGNet)) | [GitHub](https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-HRSOD_DUTS-epoch_10.pth) / [Google Drive](https://drive.google.com/drive/folders/18l0JoX2X9UrT0o5bPzLzPikbJWuKXErA) |
| HRSOD | [HRSOD-TR](https://github.com/yi94code/HRSOD), [UHRSD-TR](https://github.com/iCVTEAM/PGNet) | DINOv3-L | `BiRefNet-V2-HRSOD_HU-epoch_16.pth` | $S_m$ `.980` ([DAVIS-S](https://github.com/yi94code/HRSOD)), `.968` ([HRSOD-TE](https://github.com/yi94code/HRSOD)), `.959` ([UHRSD-TE](https://github.com/iCVTEAM/PGNet)) | [GitHub](https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-HRSOD_HU-epoch_16.pth) / [Google Drive](https://drive.google.com/drive/folders/1Pw8_s1GpTRj1UhBedQUvVYUEB7GXNFDu) |
| HRSOD | [DUTS-TR](https://saliencydetection.net/duts/), [HRSOD-TR](https://github.com/yi94code/HRSOD), [UHRSD-TR](https://github.com/iCVTEAM/PGNet) | DINOv3-L | `BiRefNet-V2-HRSOD_DHU-epoch_16.pth` | $S_m$ `.979` ([DAVIS-S](https://github.com/yi94code/HRSOD)), `.968` ([HRSOD-TE](https://github.com/yi94code/HRSOD)), `.960` ([UHRSD-TE](https://github.com/iCVTEAM/PGNet)) | [GitHub](https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-HRSOD_DHU-epoch_16.pth) / [Google Drive](https://drive.google.com/drive/folders/1IAq5a4s9jKqIpM7djJsrtWC6kmDLpDBw) / [Hugging Face](https://huggingface.co/ZhengPeng7/BiRefNet-V2-HRSOD) |

> The prediction maps are the first-hand source of the paper's numbers: evaluating them against the ground truth reproduces every reported digit. They were made with float32 weights under bf16 autocast, which is `bf16_inference = False` in `configs/config.py`. Re-running inference on a different GPU does not reproduce the maps byte for byte; in our own check the scores moved by about `.001`.

#### Ready-to-use formats of the models on Hugging Face

The models on Hugging Face can be used without this repo, in three ways: with `transformers` ([Load BiRefNet-V2 from Hugging Face](#load-birefnet-v2-from-hugging-face)), as ONNX files ([ONNX Runtime and Transformers.js](#onnx-runtime-and-transformersjs)), and in ComfyUI ([ComfyUI](#comfyui)).

| Model on Hugging Face | Checkpoint it holds | ONNX files: float32 / float16 / 8-bit | Weight file for ComfyUI |
| :--- | :--- | :--- | :--- |
| [BiRefNet-V2-DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K) | `BiRefNet-V2-DIS-epoch_32.pth` | [`onnx/`](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K/tree/main/onnx): 1.25 GB / 626 MB / 354 MB | [`birefnet_v2_dis5k_bf16.safetensors`](https://huggingface.co/Comfy-Org/BiRefNet-v2/blob/main/background_removal/birefnet_v2_dis5k_bf16.safetensors) |
| [BiRefNet-V2-COD](https://huggingface.co/ZhengPeng7/BiRefNet-V2-COD) | `BiRefNet-V2-COD-epoch_12.pth` | [`onnx/`](https://huggingface.co/ZhengPeng7/BiRefNet-V2-COD/tree/main/onnx): 1.25 GB / 626 MB / 354 MB | [`birefnet_v2_cod_bf16.safetensors`](https://huggingface.co/Comfy-Org/BiRefNet-v2/blob/main/background_removal/birefnet_v2_cod_bf16.safetensors) |
| [BiRefNet-V2-HRSOD](https://huggingface.co/ZhengPeng7/BiRefNet-V2-HRSOD) | `BiRefNet-V2-HRSOD_DHU-epoch_16.pth` | [`onnx/`](https://huggingface.co/ZhengPeng7/BiRefNet-V2-HRSOD/tree/main/onnx): 1.25 GB / 626 MB / 354 MB | [`birefnet_v2_hrsod_bf16.safetensors`](https://huggingface.co/Comfy-Org/BiRefNet-v2/blob/main/background_removal/birefnet_v2_hrsod_bf16.safetensors) |
| [BiRefNet-V2_lite-DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-V2_lite-DIS5K) | `BiRefNet-V2-DIS-bb_dino_v3_s_plus-epoch_36.pth` | [`onnx/`](https://huggingface.co/ZhengPeng7/BiRefNet-V2_lite-DIS5K/tree/main/onnx): 144 MB / 72 MB / 42 MB | [`birefnet_v2_lite_dis5k_bf16.safetensors`](https://huggingface.co/Comfy-Org/BiRefNet-v2/blob/main/background_removal/birefnet_v2_lite_dis5k_bf16.safetensors) |

#### Backbone scaling (DIS5K)

The same decoder and training recipe with five DINOv3 sizes.

<details><summary>The five sizes: parameters, TMACs, FPS, peak memory, scores and downloads; loading a non-default size</summary>

Each row is the best checkpoint of that size; these bundles contain the checkpoint, its prediction maps, the evaluation logs and the training log. Peak memory is the peak GPU memory allocated during inference at `1024x1024`, batch size 1, bf16 mixed precision (`tools/bench_fps.py` reports it). FPS and peak memory are both measured with float32 weights; for bf16 weights, which is how the code here runs inference, see [Standard and lite models](#standard-and-lite-models-speed-and-gpu-memory).

| DINOv3 | Checkpoint | Params: total (trainable), M | TMACs | FPS | Peak memory (GB) | DIS-TE1~4: maxF / HCE | DIS-VD: maxF / HCE | Download |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S+ | `BiRefNet-V2-DIS-bb_dino_v3_s_plus-epoch_36.pth` | 35 (16) | 0.39 | 34.1 | 2.0 | .911 / 792 | .907 / 818 | [GitHub](https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-DIS-bb_dino_v3_s_plus-epoch_36.pth) / [Google Drive](https://drive.google.com/drive/folders/1SC-6EhGzI2OqBqfEr2pDlsWGWLXCaLkO) / [Hugging Face](https://huggingface.co/ZhengPeng7/BiRefNet-V2_lite-DIS5K) |
| B | `BiRefNet-V2-DIS-bb_dino_v3_b-epoch_32.pth` | 94 (37) | 0.79 | 29.8 | 2.3 | .917 / 763 | .916 / 756 | [GitHub](https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-DIS-bb_dino_v3_b-epoch_32.pth) / [Google Drive](https://drive.google.com/drive/folders/1Yev1rBchd3Pxo7BtOGoFmR0uL_9lN9Gf) |
| **L (default)** | `BiRefNet-V2-DIS-epoch_32.pth` | 312 (85) | 2.21 | 18.4 | 3.2 | .936 / 736 | .932 / 731 | the DIS model above |
| H+ | `BiRefNet-V2-DIS-bb_dino_v3_h_plus-epoch_30.pth` | 851 (220) | 4.97 | 11.9 | 5.6 | .938 / 729 | .930 / 745 | [GitHub](https://github.com/ZhengPeng7/BiRefNet-V2/releases/download/weights/BiRefNet-V2-DIS-bb_dino_v3_h_plus-epoch_30.pth) / [Google Drive](https://drive.google.com/drive/folders/1PWmurLTvWZLWe7MExJZ8BW8LGnFGi5lx) |
| 7B | `BiRefNet-V2-DIS-bb_dino_v3_7b-epoch_32.pth` | 6738 (1700) | 33.27 | 2.5 | 30.6 | .939 / 733 | .942 / 739 | [Google Drive](https://drive.google.com/drive/folders/1L1tbFVygoH4Yck_9W9L29aSZ4Kr9DGeo) (13.5 GB, over the file size limit of GitHub Releases) |

The part after `bb_` in a file name is the backbone key. To load a non-default size, select that key in `configs/model.py` (the index at the end of the `self.bb = [...]` list) before building the model; names without `bb_` use the default `dino_v3_l`.

</details>


## Results

#### Results in practical applications

*Coming with the models for general use.*

<!-- TODO(release): results of the general-use weights (general / matting / human) on their test sets, with visual examples. -->

#### Quantitative results on benchmarks

[DIS5K](https://xuebinqin.github.io/dis/index.html) (`1024x1024` input; DIS-TE1~4 is the mean over the four test splits). maxF: maximum F-measure; wF: weighted F-measure; M: mean absolute error; $S_m$: structure measure; $E_m$: mean E-measure; HCE: human correction efforts.

| Method | Test set | maxF ↑ | wF ↑ | M ↓ | $S_m$ ↑ | $E_m$ ↑ | HCE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BiRefNet | DIS-TE1~4 | .896 | .858 | .035 | .901 | .934 | 916 |
| **BiRefNet-V2** | DIS-TE1~4 | **.936** | **.910** | **.022** | **.936** | **.959** | **736** |
| BiRefNet | DIS-VD | .891 | .854 | .038 | .898 | .931 | 989 |
| **BiRefNet-V2** | DIS-VD | **.932** | **.907** | **.024** | **.935** | **.956** | **731** |

<details><summary>DIS5K, per test set</summary>

| Method | Test set | maxF ↑ | wF ↑ | M ↓ | $S_m$ ↑ | $E_m$ ↑ | HCE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BiRefNet | DIS-TE1 | .860 | .819 | .037 | .885 | .911 | 106 |
| **BiRefNet-V2** | DIS-TE1 | **.914** | **.890** | **.022** | **.927** | **.949** | **94** |
| BiRefNet | DIS-TE2 | .894 | .857 | .036 | .900 | .930 | 266 |
| **BiRefNet-V2** | DIS-TE2 | **.939** | **.915** | **.020** | **.940** | **.960** | **225** |
| BiRefNet | DIS-TE3 | .925 | .893 | .028 | .919 | .955 | 569 |
| **BiRefNet-V2** | DIS-TE3 | **.951** | **.926** | **.019** | **.942** | **.968** | **473** |
| BiRefNet | DIS-TE4 | .904 | .864 | .039 | .900 | .939 | 2723 |
| **BiRefNet-V2** | DIS-TE4 | **.939** | **.908** | **.027** | **.933** | **.959** | **2150** |

</details>

<details><summary>Camouflaged object detection (COD)</summary>

wF: weighted F-measure; mF: mean F-measure; $E_m$ / $E_x$: mean / max E-measure.

| Method | Test set | $S_m$ ↑ | wF ↑ | mF ↑ | $E_m$ ↑ | $E_x$ ↑ | M ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BiRefNet | [CAMO-TE](https://sites.google.com/view/ltnghia/research/camo) | .904 | .890 | .904 | .954 | .959 | .030 |
| **BiRefNet-V2** | [CAMO-TE](https://sites.google.com/view/ltnghia/research/camo) | **.925** | **.909** | **.916** | **.963** | **.971** | **.024** |
| BiRefNet | [COD10K-TE](https://github.com/DengPingFan/SINet) | .913 | .874 | .888 | .960 | .967 | .014 |
| **BiRefNet-V2** | [COD10K-TE](https://github.com/DengPingFan/SINet) | **.934** | **.901** | **.906** | **.970** | **.978** | **.012** |
| BiRefNet | [NC4K](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment) | .914 | .894 | .909 | .953 | .960 | .023 |
| **BiRefNet-V2** | [NC4K](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment) | **.928** | **.908** | **.918** | **.959** | **.967** | **.020** |

</details>

<details><summary>High-resolution salient object detection (HRSOD)</summary>

Each cell is $S_m$ ↑ / maxF ↑ / $E_m$ ↑ / M ↓. Training sets: D = [DUTS-TR](https://saliencydetection.net/duts/), H = [HRSOD-TR](https://github.com/yi94code/HRSOD), U = [UHRSD-TR](https://github.com/iCVTEAM/PGNet).

| Method | Training sets | [DAVIS-S](https://github.com/yi94code/HRSOD) | [HRSOD-TE](https://github.com/yi94code/HRSOD) | [UHRSD-TE](https://github.com/iCVTEAM/PGNet) | [DUTS-TE](https://saliencydetection.net/duts/) | [DUT-OMRON](https://saliencydetection.net/dut-omron/) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BiRefNet | D | .967 / .966 / .984 / .008 | .957 / .958 / .972 / .014 | .931 / .933 / .943 / .030 | .939 / .937 / .958 / .019 | .868 / .813 / .878 / .040 |
| **BiRefNet-V2** | D | .974 / .975 / .989 / .006 | .962 / .961 / .976 / .012 | .943 / .949 / .956 / .025 | .940 / .933 / .957 / .020 | .876 / .834 / .895 / .043 |
| BiRefNet | H, U | .976 / .980 / .990 / .006 | .956 / .953 / .967 / .016 | .952 / .958 / .964 / .019 | .933 / .928 / .954 / .020 | .864 / .810 / .879 / .040 |
| **BiRefNet-V2** | H, U | .980 / .985 / .993 / .004 | .968 / .969 / .980 / .010 | .959 / .966 / .971 / .016 | .942 / .943 / .964 / .018 | .890 / .861 / .918 / .036 |
| BiRefNet | D, H, U | .975 / .979 / .989 / .006 | .962 / .961 / .973 / .013 | .957 / .963 / .969 / .016 | .944 / .943 / .962 / .018 | .882 / .839 / .896 / .038 |
| **BiRefNet-V2** | D, H, U | .979 / .984 / .993 / .004 | .968 / .969 / .980 / .010 | .960 / .967 / .973 / .015 | .950 / .949 / .969 / .016 | .895 / .864 / .916 / .035 |

</details>

<p align="center"><img src="https://drive.google.com/thumbnail?id=1TPymX6zJ1_5mWzYaFxiCFTaDx3CQZnLl&sz=h600" alt="Radar chart of the structure measure on the 11 primary evaluation sets of DIS, HRSOD and COD for BiRefNet-V2, BiRefNet and the strongest task specialist" height="300" /></p>

One architecture across three tasks: $S_m$ on the 11 primary evaluation sets of DIS (yellow), HRSOD (teal; trained on HRSOD-TR and UHRSD-TR) and COD (green), against BiRefNet and the strongest compared specialist of each task (PDFNet, PGNet and ZoomNeXt). The radial axis runs from 0.87 (center) to 0.99 (rim), which enlarges the differences.

The paper's full comparison tables with all compared methods are below. They use the paper's notation: $F_{\beta}^{x}$ = maxF, $F_{\beta}^{\omega}$ = wF, $F_{\beta}^{m}$ = mF, $E_{\phi}^{m}$ = $E_m$, $E_{\phi}^{x}$ = $E_x$, $\mathcal{M}$ = M and $HCE_{\gamma}$ = HCE; numbers in brackets are reference indices in the paper.

<details><summary>DIS5K, all compared methods</summary>

`1024x1024` input for all methods. Best results in bold; † GenPercept's scores are recomputed from its official inference, changing only the input resolution from its native 768; ‡ DiffDIS is evaluated on fully binarized maps, following its official protocol.

<p align="center"><picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=1gTeGCEMPb27eeVhTdh8VBGCCx5v91tb2&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=1gTeGCEMPb27eeVhTdh8VBGCCx5v91tb2&sz=w1000" alt="Table 2 of the paper: BiRefNet-V2 and nine compared methods on DIS-TE1 to DIS-TE4, their mean (DIS-TEs) and DIS-VD, six metrics per set" width="100%" /></picture></p>

</details>

<details><summary>HRSOD, all compared methods</summary>

TR is the training set (1 = DUTS-TR, 2 = HRSOD-TR, 3 = UHRSD-TR), and DUTS-TE and DUT-OMRON are low-resolution sets. Best results in bold, second-best underlined, "-" marks unavailable scores; ¶ whole row taken from the PGNet paper, which reports more of these scores than the method's own paper.

<p align="center"><picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=1EoC-2r2VElMge4NkC0LKL7I_0ehTAaLV&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=1EoC-2r2VElMge4NkC0LKL7I_0ehTAaLV&sz=w1000" alt="Table 3 of the paper: BiRefNet-V2 with three training-set choices and five compared methods on DAVIS-S, HRSOD-TE, UHRSD-TE, DUTS-TE and DUT-OMRON, four metrics per set" width="100%" /></picture></p>

</details>

<details><summary>COD, all compared methods</summary>

Best results in bold, second-best underlined. Competitors' scores are from their papers where the metric is reported with the same definition; †, ‡ and ¶ mark cells or rows that are recomputed or taken from re-evaluations instead (details in the caption of Table 4 in the paper).

<p align="center"><picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=1KdC3IP7rClrKZ0tkkhITUjm5Q4jQhbhV&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=1KdC3IP7rClrKZ0tkkhITUjm5Q4jQhbhV&sz=w1000" alt="Table 4 of the paper: BiRefNet-V2 and twelve compared methods on CAMO-TE, COD10K-TE and NC4K, six metrics per set" width="100%" /></picture></p>

</details>

#### Qualitative results

Insets enlarge the red-boxed region, and the green frame marks BiRefNet-V2.

<details><summary>Qualitative comparison on DIS5K (DIS-TE1~4 and DIS-VD)</summary>

DIS5K, one image per evaluation set from DIS-TE1 (top) to DIS-VD (bottom); an all-white inset means the method labels the whole enlarged region as foreground.

<p align="center"><picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=157FMSCy-jHtjJ8oec2HEH2ihFSNhIVqm&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=157FMSCy-jHtjJ8oec2HEH2ihFSNhIVqm&sz=w1000" alt="Qualitative comparison on DIS5K: one image each from DIS-TE1 to DIS-TE4 and DIS-VD, with the ground truth and the masks of BiRefNet-V2 and seven other methods" width="100%" /></picture></p>

</details>

<details><summary>Qualitative comparison on COD (COD10K-TE)</summary>

COD, all four samples from COD10K-TE.

<p align="center"><picture><source media="(min-width: 769px) and (min-resolution: 1.5dppx), (min-width: 769px) and (-webkit-min-device-pixel-ratio: 1.5)" srcset="https://drive.google.com/thumbnail?id=1-6643DV-b6HxH9JCgqDJI--LsDqDrYeM&sz=w2000" /><img src="https://drive.google.com/thumbnail?id=1-6643DV-b6HxH9JCgqDJI--LsDqDrYeM&sz=w1000" alt="Qualitative comparison on COD10K-TE: four camouflaged objects with the ground truth and the masks of BiRefNet-V2 and seven other methods" width="100%" /></picture></p>

</details>

#### Efficiency

Each number is measured at `1024x1024` input, batch size 1, bf16 mixed precision, on a single RTX 5090. These are the paper's measurements; with bf16 weights, which is how the code here runs inference, BiRefNet-V2 is faster and needs less memory: see [Standard and lite models](#standard-and-lite-models-speed-and-gpu-memory).

| Method | Params (M) | Trainable (M) | FPS ↑ | Peak memory (GB) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| BiRefNet | 215 | 215 | 15.3 | 3.5 |
| **BiRefNet-V2** | 312.4 | 84.9 | 18.4 | 3.2 |

The paper lists eleven more methods measured at the same input size and precision. To measure on your own machine:

<details><summary>Commands: parameters and MACs, inference FPS, largest trainable resolution</summary>

```shell
python tools/bench_params.py --model BiRefNetV2                            # parameters and MACs
python tools/bench_fps.py --model BiRefNetV2 --resolutions 1024 --runs 30   # inference FPS
python tools/bench_max_res_train.py --nproc 1 --train_bs 1                 # largest trainable resolution
```

</details>

The records behind the analysis in the paper (efficiency measurements, ablation logs and our re-evaluation of other methods) are in [this Google Drive folder](https://drive.google.com/drive/folders/1jqma0w57FcngEdCpd5_FtWLIPKWzh55T).


## Usage

#### Environment setup

```shell
git clone https://github.com/ZhengPeng7/BiRefNet-V2.git && cd BiRefNet-V2
conda create -n birefnet-v2 python=3.12 -y && conda activate birefnet-v2
pip install -r requirements.txt
```

We develop and test with Python 3.12 and PyTorch 2.14.

#### Dataset preparation

Download the datasets from their official pages and arrange them as below. Every dataset folder holds an `im/` and a `gt/` folder whose files share the same base names (the extensions may differ).

<details><summary>Folder layout of the datasets</summary>

```
${data_root_dir}/
├── DIS5K/
│   ├── DIS-TR/               # training
│   ├── DIS-VD/               # validation
│   └── DIS-TE1/ ... DIS-TE4/ # test
├── COD/
│   ├── TR-COD10K/  TR-CAMO/
│   └── TE-COD10K/  TE-CAMO/  NC4K/  CHAMELEON/
└── HRSOD/
    ├── TR-DUTS/  TR-HRSOD/  TR-UHRSD/
    └── TE-DUTS/  TE-HRSOD/  TE-UHRSD/  DUT-OMRON/  DAVIS-S/
```

</details>

<details><summary>Each dataset: official page, folders, number of images, paper and data license</summary>

Official pages, where each dataset goes in the layout above, its number of image / ground-truth pairs, its paper and the license of its data:

| Task | Dataset | Official page | Role (folders, images) | Paper | License of the data |
| :-- | :-- | :-- | :-- | :-- | :-- |
| DIS | [DIS5K](https://xuebinqin.github.io/dis/index.html) | project page | training (`DIS-TR`, 3,000), validation (`DIS-VD`, 470), test (`DIS-TE1` ~ `DIS-TE4`, 500 each) | [ECCV 2022](https://arxiv.org/abs/2203.03041) | [DIS5K Terms of Use: non-commercial research or education, no redistribution](https://github.com/xuebinqin/DIS/blob/main/DIS5K-Dataset-Terms-of-Use.pdf) |
| COD | [COD10K](https://github.com/DengPingFan/SINet) | GitHub | training (`TR-COD10K`, 3,040), test (`TE-COD10K`, 2,026) | [CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Fan_Camouflaged_Object_Detection_CVPR_2020_paper.html) | [Non-commercial purposes only](https://github.com/DengPingFan/SINet#9-license) |
| COD | [CAMO](https://sites.google.com/view/ltnghia/research/camo) | project page | training (`TR-CAMO`, 1,000), test (`TE-CAMO`, 250) | [CVIU 2019](https://arxiv.org/abs/2105.09451) | [CC BY-NC-SA 4.0](https://sites.google.com/view/ltnghia/research/camo) |
| COD | [NC4K](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment) | GitHub | test (`NC4K`, 4,121) | [CVPR 2021](https://arxiv.org/abs/2103.04011) | [Not stated](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment) |
| COD | [CHAMELEON](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) | project page | test (`CHAMELEON`, 76), not reported in the paper, but in the default COD test list of `configs/task.py` (remove it there if you skip it) | [Unpublished manuscript](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) | [Not stated](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) |
| HRSOD | [DUTS](https://saliencydetection.net/duts/) | project page | training (`TR-DUTS`, 10,553), test (`TE-DUTS`, 5,019) | [CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Wang_Learning_to_Detect_CVPR_2017_paper.html) | [Not stated; annotations: all rights reserved](https://saliencydetection.net/duts/) |
| HRSOD | [HRSOD](https://github.com/yi94code/HRSOD) | GitHub | training (`TR-HRSOD`, 1,610), test (`TE-HRSOD`, 400) | [ICCV 2019](https://arxiv.org/abs/1908.07274) | [Not stated](https://github.com/yi94code/HRSOD) |
| HRSOD | [UHRSD](https://github.com/iCVTEAM/PGNet) | GitHub | training (`TR-UHRSD`, 4,932), test (`TE-UHRSD`, 988) | [CVPR 2022](https://arxiv.org/abs/2204.05041) | [Not stated for the data; the code repository is MIT](https://github.com/iCVTEAM/PGNet) |
| HRSOD | [DUT-OMRON](https://saliencydetection.net/dut-omron/) | project page | test (`DUT-OMRON`, 5,168) | [CVPR 2013](https://openaccess.thecvf.com/content_cvpr_2013/html/Yang_Saliency_Detection_via_2013_CVPR_paper.html) | [Not stated; annotations: all rights reserved](https://saliencydetection.net/dut-omron/) |
| HRSOD | [DAVIS-S](https://github.com/yi94code/HRSOD) | GitHub (released with [HRSOD](https://github.com/yi94code/HRSOD)) | test (`DAVIS-S`, 92) | [ICCV 2019](https://arxiv.org/abs/1908.07274) | [Not stated; its source, DAVIS, is CC BY-NC 4.0](https://github.com/yi94code/HRSOD) |

`License of the data` is what the authors of a dataset state for its data, with a link to their statement, or to the official page where they state none.

</details>

#### Paths and settings

All settings live in `configs/`.

<details><summary>The settings you need first: data and weights folders, task, training sets, backbone, input size, batch size</summary>

The ones you need first:

| What | Where | Default |
| :-- | :-- | :-- |
| Root of data and backbone weights | `sys_home_dir` in `configs/config.py` | the nearest folder that contains `datasets/others/dis`, starting from the folder this repo sits in and going up; if there is none, the folder this repo sits in |
| Data | `data_root_dir` in `configs/config.py` | `${sys_home_dir}/datasets/others/dis` |
| Backbone weights | `weights_root_dir` in `configs/model.py` | `${sys_home_dir}/weights/cv` |
| Task | `task` in `configs/task.py` | `DIS5K` (others: `COD`, `HRSOD`, ...) |
| Training sets of a task | `training_set` in `configs/task.py` | DIS: `DIS-TR`; COD: `TR-COD10K+TR-CAMO`; HRSOD: `TR-HRSOD+TR-UHRSD` |
| Backbone | `bb` in `configs/model.py` | `dino_v3_l` |
| Input size | `size` in `configs/data.py` | `1024x1024` |
| Batch size | `global_batch_size` and `batch_size` in `configs/config.py` | 8 in total, split over the GPUs, at most `batch_size` = 4 per GPU (one GPU trains with 4) |
| Precision of inference on a GPU | `bf16_inference` in `configs/config.py` | `True`: bf16 weights, without autocast. `False`: float32 weights under bf16 autocast, as for the released prediction maps |

</details>

<details><summary>Where to put the data and the backbone weights</summary>

The simplest setup is to put both folders next to the cloned repo:

```
parent_folder/
├── BiRefNet-V2/              # this repo
├── datasets/others/dis/      # data_root_dir: the dataset tree above
└── weights/cv/               # weights_root_dir: backbone weights, see below
```

If your data lives elsewhere, link the folder that holds `DIS5K/`, `COD/` and `HRSOD/` into place (`mkdir -p parent_folder/datasets/others && ln -s /path/to/that/folder parent_folder/datasets/others/dis`) or set `data_root_dir` in `configs/config.py` to its path; the same goes for `weights_root_dir` in `configs/model.py`.

</details>

<details><summary>DINOv3 backbone weights: when they are needed and how to download them</summary>

Backbone weights are needed only to **train from scratch** and by the benchmark scripts `tools/bench_fps.py`, `tools/bench_params.py` and `tools/bench_max_res.py`. Released checkpoints contain the backbone, so inference and fine-tuning from them do not need the file. The code looks for it at `${weights_root_dir}/DINOv3-timm/<name>.pth`, by default `vit_large_patch16_dinov3.lvd1689m.pth`.

**Getting the DINOv3 weights.** The code builds DINOv3 with [timm](https://github.com/huggingface/pytorch-image-models), so take the weights from timm's copies on Hugging Face (table below). These copies are not gated: they download without a Hugging Face account or an access request. They are released under the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license), and using them means accepting its terms.

In the environment set up above, run:

```python
import timm, torch

name = 'vit_large_patch16_dinov3.lvd1689m'   # pick the size from the table below
model = timm.create_model(name, pretrained=True, features_only=True)
torch.save(model.state_dict(), f'{name}.pth')
```

Then move the `.pth` file it writes into `${weights_root_dir}/DINOv3-timm/` (create the folder if needed). Keep `features_only=True`: the code builds the backbone as a timm feature extractor, and a file saved from the plain model is not loaded. The download also stays in the Hugging Face cache (`~/.cache/huggingface` by default); delete it afterwards if disk space matters.

| DINOv3 | `bb` in `configs/model.py` | `name` (the file name without `.pth`) | Download |
| :---: | :-- | :-- | --: |
| S+ | `dino_v3_s_plus` | [`vit_small_plus_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_small_plus_patch16_dinov3.lvd1689m) | 115 MB |
| B | `dino_v3_b` | [`vit_base_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) | 343 MB |
| L (default) | `dino_v3_l` | [`vit_large_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m) | 1.21 GB |
| H+ | `dino_v3_h_plus` | [`vit_huge_plus_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_huge_plus_patch16_dinov3.lvd1689m) | 3.36 GB |
| 7B | `dino_v3_7b` | [`vit_7b_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_7b_patch16_dinov3.lvd1689m) | 26.9 GB |

</details>

#### Run

```shell
# Train + inference + evaluation, in one go. Evaluation and checkpoint pruning keep running in the
# background after the script returns; set EVAL_BLOCKING=1 to make it wait for them.
./scripts/train_test.sh GPU_IDS NUM_RUNS RUN_NAME
# Example: ./scripts/train_test.sh 0,1 1 my_run

# Each step on its own.
./scripts/train.sh RUN_NAME GPU_IDS                              # checkpoints -> ckpts/RUN_NAME
./scripts/infer.sh GPU_IDS e_preds config.size ckpts/RUN_NAME    # prediction maps -> e_preds/
./scripts/eval.sh e_preds ckpts/RUN_NAME                         # result tables -> e_results/

# Rank the evaluated checkpoints of a task by its primary metric.
python tools/select_best_ckpt.py
```

Epochs per task are set in `scripts/train.sh` (DIS5K 50, COD 30, HRSOD 20) and the metrics per task in `scripts/eval.sh`. The paper's models were trained on two GPUs.

> [!WARNING]
> `train_test.sh` calls `tools/select_best_ckpt.py --prune` after each evaluation: it keeps the three best checkpoints among all evaluated ones in the working folder and **deletes the other checkpoints and their prediction maps**. Remove `--prune` there if you want to keep everything.

#### Fine-tuning on your own data

<details><summary>Steps: put your data in place, register the task, start from a released checkpoint, and train</summary>

1. Put your data under `${data_root_dir}/TASK_NAME/DATASET_NAME/{im,gt}`.
2. Register the task: add `TASK_NAME` with its test sets and training sets in `configs/task.py`, its epochs in `scripts/train.sh`, its metrics in `scripts/eval.sh`, and its ranking test sets and the result columns that `eval.py` writes for it in `tools/select_best_ckpt.py` (in each file, copy the lines of an existing task and adapt them). `eval.py` writes the `Others` columns of `TASK_TO_FIELD_NAMES` for a task it does not list, so copy those into `tools/select_best_ckpt.py`, or add the task to `TASK_TO_FIELD_NAMES` in `eval.py` and to `sort_scores` in `metrics.py` with one shared column order.
3. Start from a released checkpoint: set `finetune_weights` in `scripts/train.sh` to its path. The checkpoints store bf16 weights, and `train.py` trains a float32 copy of them. In your own training code, do the same (`model.float()`): at a learning rate of 1e-4, one step would leave about 80% of the decoder weights unchanged if they were stored in bf16.
4. Train as in [Run](#run). If you still have questions, feel free to open an issue.

</details>

<!-- TODO(release): fine-tuning tutorial (notebook / video), as for BiRefNet. -->


## Datasets

What a segmentation model has seen decides where it can be trusted, so we document the datasets of every model explicitly, for training and for evaluation.

+ **General-use models** are not trained yet (we need more GPU resources for that). Their pool combines the datasets used for the general-use BiRefNet weights with 16 newly collected datasets. Every pair of the new datasets went through an integrity check, a resolution gate, duplicate and leak detection, and, unless already excluded, annotation-quality scoring; the outcome is three switchable quality levels (exclusion lists, no file deleted). For evaluation they hold out one segmentation set and one matting set.
+ **Benchmark models** follow the standard protocol of each task and are trained on that task's official training split only (see the Model Zoo tables above).

The full discussion is in **[docs/DATASETS.md](docs/DATASETS.md)**: every dataset of the general-use pool with its size, image resolution, kind of masks, paper and license, the filtering protocol, the evaluation sets, which test sets remain valid for evaluating which model, and licensing.


## Repository Structure

<details><summary>Folder tree, with what each folder holds</summary>

```
BiRefNet-V2/
├── configs/        # all settings: task, data, model, training, loss
├── models/         # BiRefNet-V2 (birefnet_v2/), backbones, decoder modules, outward reference
├── engine/         # data loaders, model and optimizer setup, trainer
├── losses/         # pixel losses (BCE, IoU, SSIM, ...)
├── utils/          # image I/O, augmentation, checkpoint helpers
├── scripts/        # train / infer / eval shell entries
├── tools/          # checkpoint selection, efficiency and max-resolution benchmarks, paper plots, data-list builders, ONNX export (onnx_export/)
├── tutorials/      # batch inference on folders, file lists and videos (script + notebook); ONNX, float16 and quantized models (notebook)
├── docs/           # documents, e.g. DATASETS.md
├── train.py  inference.py  eval.py  metrics.py  dataset.py
└── LICENSE
```

</details>


## Third-Party Creations

BiRefNet has been built into many applications and extensions by the community (see the [list in the BiRefNet repo](https://github.com/ZhengPeng7/BiRefNet#third-party-creations)). If you build something with BiRefNet-V2, open an issue or a PR and we will be glad to list it here.

<!-- Gallery: newest first. One entry = one "Thanks" line, whose leading link goes to their own page about using BiRefNet-V2 (tutorial, blog post, post, release note, PR), not to their home page or main repo, + one image that shows the tool's own interface running BiRefNet-V2 (no image if there is none); size it with the height attribute only, at most 400, never with width. Entries with less attention go into "Find More", a closed block at the bottom of the gallery block (the <ul> around it only indents it), and move up when they grow. The gallery block is collapsible and open by default (details with the open attribute). -->

<details open><summary>Gallery</summary>

+ Thanks [**ComfyUI**](https://docs.comfy.org/tutorials/utility/remove-background-birefnet-v2): ComfyUI has built-in background removal with BiRefNet-V2 since [v0.48.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0), with no custom node needed, by [Kijai](https://github.com/kijai) and [Comfy-Org](https://github.com/Comfy-Org). See their [workflow template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/utility_birefnet_v2_remove_background.json) and [weights](https://huggingface.co/Comfy-Org/BiRefNet-v2).

  <p align="center"><img height="360" alt="ComfyUI node graph: Load Image, the Remove Background (BiRefNet) node with a BiRefNet-V2 weight file selected, and Preview Image showing the cut-out" src="https://github.com/user-attachments/assets/6448719b-5797-43bb-a28e-9a6ce06b6b83" /></p>

<ul>

<details><summary>Find More</summary>

| Name | What it is | By |
| :--- | :--- | :--- |
| [birefnet-v2-dis](https://huggingface.co/creative-graphic-design/birefnet-v2-dis) | Our BiRefNet-V2-DIS5K weights, ported to the model and image-processor classes of `transformers` | [creative-graphic-design](https://huggingface.co/creative-graphic-design) |
| [BiRefNet-V2_lite-DIS5K-CoreML](https://huggingface.co/BitesBytesLab/BiRefNet-V2_lite-DIS5K-CoreML) | Core ML conversion of BiRefNet-V2_lite-DIS5K for Apple devices | [BitesBytesLab](https://huggingface.co/BitesBytesLab) |
| [Comfyui-Birefnet-V2-T8](https://github.com/T8mars/Comfyui-Birefnet-V2-T8) | Custom nodes for ComfyUI: soft mask, RGBA cutout and background replacement | [T8mars](https://github.com/T8mars) |

</details>

</ul>

</details>

The community works are listed as their authors describe them; we have not tested them.


<!-- Acknowledgement section, hidden for now.
     To show it: delete these four comment lines and the "End of the hidden Acknowledgement section" line below,
     add the people, institutes and companies to thank (compute sponsors, collaborators),
     and put "- [Acknowledgement](#acknowledgement)" back into Contents, before License.

## Acknowledgement

This work builds on several open-source projects, and we sincerely thank their authors:

+ [DINOv3](https://github.com/facebookresearch/dinov3), the backbone of BiRefNet-V2, and [timm](https://github.com/huggingface/pytorch-image-models), through which we load it.
+ [Lion](https://github.com/lucidrains/lion-pytorch), the optimizer.
+ [Accelerate](https://github.com/huggingface/accelerate), for multi-GPU and mixed-precision training.

End of the hidden Acknowledgement section. -->


## License

Everything we release for BiRefNet-V2 -- the code, the models and the weights -- is under the [MIT License](LICENSE).

Since BiRefNet-V2 uses the DINOv3 weights for its backbone, the use of the released weights must also follow the DINOv3 License; a copy of that license accompanies the checkpoints. The datasets keep the terms of their own authors (see [docs/DATASETS.md](docs/DATASETS.md)).

Whether the released weights may be used commercially is answered in the next section.


## Commercial Use of the Released Weights

**Short answer: yes, the released weights may be used commercially**, provided you comply with the [**MIT License**](https://opensource.org/license/mit) and with Meta's [**DINOv3 License**](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), which covers the DINOv3 backbone embedded in the checkpoints. The DINOv3 License permits commercial use but carries its own use restrictions (e.g., no military use); please read it in full. You do **not** need to comply with, or obtain permission under, the terms of the training datasets, even though some of them are non-commercial / research-only. In our assessment, those terms do not extend to users of the weights, for the following reasons.

#### Why the non-commercial terms of some training datasets do not affect your use of the weights

<details><summary>The three reasons, with their sources</summary>

1. **The weights contain no training data.** They store learned parameters, not copies of the training images or annotations, in whole or in part. The model outputs only a mask / alpha matte for your own input image and cannot reproduce training images. The UK Court of Appeal has held that model weights which do not store copies of the training works are not an "infringing copy" ([*Getty Images v Stability AI* [2026] EWCA Civ 1599](https://caselaw.nationalarchives.gov.uk/ewca/civ/2026/1599), dismissing the appeal from [[2025] EWHC 2863 (Ch)](https://caselaw.nationalarchives.gov.uk/ewhc/ch/2025/2863)). Advocate General Szpunar likewise described as far-fetched the inference that reproductions are stored inside a trained model ([CJEU, C-250/25, *Like Company v Google*, Opinion of 3 Nov 2026](https://curia.europa.eu/juris/documents.jsf?num=C-250/25)). A German first-instance court reached a different result for an LLM that memorised and could regurgitate song lyrics ([*GEMA v OpenAI*, LG München I, 42 O 14139/24, 11 Nov 2025](https://www.gesetze-bayern.de/Content/Document/Y-300-Z-GRURRS-B-2025-N-30204); under appeal). That reasoning concerns verbatim memorisation of the works, which a segmentation model does not perform.

2. **Dataset terms bind only those who accept them.** Dataset terms of use are agreements between the dataset providers and the parties who obtained the data under them. If you only use the released weights and never access the datasets, you are not a party to those agreements (privity of contract; e.g. [Art. 1372 of the Italian Civil Code](https://www.brocardi.it/codice-civile/libro-quarto/titolo-ii/capo-v/sezione-i/art1372.html)).

3. **The training was conducted for scientific research.** In the EU, reproductions made by research organisations for text and data mining for scientific research are permitted ([Directive (EU) 2019/790, Art. 3](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32019L0790); implemented in Italy by [Art. 70-ter of Law 633/1941](https://brocardi.it/legge-diritto-autore/titolo-i/capo-v/sezione-i/art70ter.html)), and contractual terms contrary to this exception are unenforceable ([Directive (EU) 2019/790, Art. 7(1)](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32019L0790)). Creative Commons 4.0 licenses likewise do not apply where a copyright exception or limitation applies ([CC 4.0 legal code, Sec. 2(a)(2)](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en); see also [CC's guidance on AI training](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/)).

</details>

#### What this does not cover

- **The datasets themselves.** They are not part of this release. If you want to use any training dataset directly (e.g. to fine-tune or retrain), obtain it from its official source and comply with its own terms, which may prohibit commercial use.
- **Your outputs and deployment.** You remain responsible for how you use the model and its outputs, and for complying with the laws applicable to your product and jurisdiction.

#### Disclaimer

The above is the author's own assessment of the law as of December 2026, provided in good faith for your information. It is **not legal advice**, and the author accepts **no legal liability** for any use of the weights or for any reliance on this notice. The weights are provided "AS IS", without warranty of any kind, as stated in the MIT License. If your commercial use carries significant risk, please consult your own legal counsel.


## Citation

<!-- TODO(release): switch to the journal entry once published. -->
```bibtex
@article{zheng2026birefnetv2,
  title={BiRefNet-V2: Rethinking Bilateral Reference for High-Resolution Dichotomous Image Segmentation},
  author={Zheng, Peng and Fan, Deng-Ping and Wang, Binglu and Sebe, Nicu},
  journal={arXiv preprint arXiv:2611.11272},
  year={2026}
}

@article{zheng2024birefnet,
  title={Bilateral Reference for High-Resolution Dichotomous Image Segmentation},
  author={Zheng, Peng and Gao, Dehong and Fan, Deng-Ping and Liu, Li and Laaksonen, Jorma and Ouyang, Wanli and Sebe, Nicu},
  journal={CAAI Artificial Intelligence Research},
  volume={3},
  pages={9150038},
  year={2024}
}
```


## Contact

Any questions, discussions, or even complaints: feel free to open an issue here (recommended) or send an e-mail to zhengpeng0108@gmail.com. You can also join the Discord Group (https://discord.gg/d9NN5sgFrq) if you want to talk a lot publicly.

## S+ segmentation and matting experiments

See [S+ training, ablations, inference and evaluation](docs/SPLUS_MATTING.md) for the optional dual head and RGB refinement branch.
