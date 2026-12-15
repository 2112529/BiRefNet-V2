# Datasets of BiRefNet-V2

What a segmentation model has seen decides where its numbers can be trusted. This document lists the datasets of BiRefNet-V2, for training and for evaluation: what each family of weights is trained on, every dataset of the general-use pool with its size, image resolution, kind of masks, paper and license, how that pool is filtered, which datasets evaluate which model, and licensing.

- [1. Two families of weights](#1-two-families-of-weights)
- [2. General-use models](#2-general-use-models)
  - [2.1 Training pool](#21-training-pool)
  - [2.2 How the new datasets are filtered](#22-how-the-new-datasets-are-filtered)
  - [2.3 Three quality levels](#23-three-quality-levels)
  - [2.4 Evaluation](#24-evaluation)
- [3. Benchmark models](#3-benchmark-models)
- [4. Which test sets are valid for which model](#4-which-test-sets-are-valid-for-which-model)
- [5. Licensing](#5-licensing)
- [6. Training on your own data](#6-training-on-your-own-data)

> **Status.** What is released now is the academic side: the benchmark models of Section 3. The general-use weights of Section 2 are **not trained yet**. Their dataset pool and the filtering of its newly collected part are settled as described below (the same filtering may later be extended to the datasets inherited from BiRefNet), but training on a pool of this size needs more GPU resources than we currently have; the final training lists will be frozen and published together with the weights. If you are interested in cooperating on this, please contact zhengpeng0108@gmail.com.


## 1. Two families of weights

| Family | Purpose | Trained on |
| :-- | :-- | :-- |
| **General-use models** *(not trained yet, see Status)* | Background removal and matting in real applications | A large pool merged from many datasets, test sets of some benchmarks included |
| **Benchmark models** | Fair comparison with other methods in the paper | The official training split of one task, nothing else |

The two families answer different questions and must not be mixed up: a general-use model is meant to work on arbitrary images, and its training pool deliberately gives up some benchmarks as test sets (Section 4); a benchmark model shows what the architecture does under a standard protocol.


## 2. General-use models

### 2.1 Training pool

The pool has two parts, listed in two tables with the same columns. `Pairs: used / all` counts the image / mask pairs in our copy of a dataset: the pairs used for training (in part (b), those that remain at the default quality level `high` of [Section 2.3](#23-three-quality-levels); part (a) is not filtered), and all pairs. `Long side (px)` is the median of the longer image side over all pairs, with the range from the 5th to the 95th percentile in brackets (one number when that range is a single value). `License of the data` is what the authors of a dataset state for its data, with a link to their statement, or to the official page where they state none.

**(a) The datasets of the latest general-use BiRefNet weight** (the `2048x2048` one in the [model zoo of BiRefNet](https://github.com/ZhengPeng7/BiRefNet#model-zoo)): 61,634 image-mask pairs, of which 970 are held out for evaluation (`DIS-VD` and `TE-P3M-500-NP`, [Section 2.4](#24-evaluation)). For now BiRefNet-V2 uses all of them, and takes them unfiltered; the filtering of [Section 2.2](#22-how-the-new-datasets-are-filtered) may later be applied to them as well. A dataset that is also among the newly collected ones of part (b) is taken from part (b) only; at present no dataset is in both parts.

| Dataset | Mask type | Source | Subjects | Pairs: used / all | Long side (px) | Official page | Paper | License of the data |
| :-- | :-- | :-- | :-- | --: | :-- | :-- | :-- | :-- |
| [DIS5K](https://xuebinqin.github.io/dis/index.html) | segmentation | real | camouflaged, salient or meticulous objects | not filtered / 5,470 (470 held out) | 3,264 (1,280 – 5,568) | project page | [ECCV 2022](https://arxiv.org/abs/2203.03041) | [DIS5K Terms of Use: non-commercial research or education, no redistribution](https://github.com/xuebinqin/DIS/blob/main/DIS5K-Dataset-Terms-of-Use.pdf) |
| [HRSOD](https://github.com/yi94code/HRSOD) | segmentation | real | salient objects | not filtered / 2,010 | 3,570 (1,600 – 6,000) | GitHub | [ICCV 2019](https://arxiv.org/abs/1908.07274) | [Not stated](https://github.com/yi94code/HRSOD) |
| [UHRSD](https://github.com/iCVTEAM/PGNet) | segmentation | real | salient objects | not filtered / 5,920 | 5,184 (4,032 – 6,240) | GitHub | [CVPR 2022](https://arxiv.org/abs/2204.05041) | [Not stated for the data; the code repository is MIT](https://github.com/iCVTEAM/PGNet) |
| [HRS10K](https://github.com/DrowsyMon/RMFormer) | segmentation | real | salient objects: persons, animals, vehicles, street and other objects | not filtered / 10,500 | 2,560 | GitHub | [ACM MM 2023](https://doi.org/10.1145/3581783.3611983) | [Not stated for the data; images from Unsplash and Pixabay "with the license of all use" (paper); the code repository is MIT](https://github.com/DrowsyMon/RMFormer) |
| [P3M-10k](https://github.com/JizhiziLi/P3M) | matting | real | portraits, faces blurred except in P3M-500-NP | not filtered / 10,421 (500 held out) | 1,620 (1,283 – 1,919) | GitHub | [ACM MM 2021](https://doi.org/10.1145/3474085.3475512) | [P3M-10k Dataset Release Agreement: MIT license; the copyright of the images belongs to the original owners](https://jizhizili.github.io/files/p3m_dataset_agreement/P3M-10k_Dataset_Release_Agreement.pdf) |
| [AM-2k](https://github.com/JizhiziLi/GFM) | matting | real | animals of 20 categories | not filtered / 2,000 | 1,620 (1,273 – 1,919) | GitHub | [IJCV 2022](https://doi.org/10.1007/s11263-021-01541-0) | [AM-2k Dataset Release Agreement: MIT license; the copyright of the images belongs to the original owners](https://jizhizili.github.io/files/gfm_datasets_agreements/AM-2k_Dataset_Release_Agreement.pdf) |
| [AIM-500](https://github.com/JizhiziLi/AIM) | matting | real | salient opaque, salient transparent or meticulous, and non-salient foregrounds | not filtered / 500 | 1,620 (1,280 – 1,766) | GitHub | [IJCAI 2021](https://www.ijcai.org/proceedings/2021/111) | [AIM-500 Dataset Release Agreement: MIT license; the copyright of the images belongs to the original owners](https://jizhizili.github.io/files/aim_dataset_agreement/AIM-500_Dataset_Release_Agreement.pdf) |
| [Human-2K](https://github.com/kelisiya/TIMI-Net) | matting | synthetic (composited on [BG-20k](https://github.com/JizhiziLi/GFM)) | humans | not filtered / 4,200 | 2,351 (2,056 – 3,379) | GitHub | [ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Tripartite_Information_Mining_and_Integration_for_Image_Matting_ICCV_2021_paper.html) | [Not stated for the data; README: "This project is only for research purpose."](https://github.com/kelisiya/TIMI-Net#statement) |
| [Distinctions-646](https://github.com/yuhaoliu7456/CVPR2020-HAttMatting) | matting | synthetic (composited on [BG-20k](https://github.com/JizhiziLi/GFM)) | not stated | not filtered / 1,276 | 1,920 (800 – 3,744) | GitHub | [CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Qiao_Attention-Guided_Hierarchical_Structure_Aggregation_for_Image_Matting_CVPR_2020_paper.html) | [Not stated; README asks users to e-mail the authors for non-commercial use or academic research](https://github.com/yuhaoliu7456/CVPR2020-HAttMatting) |
| [HIM2K](https://github.com/nowsyn/InstMatt) | matting | 1,680 synthetic (composited on [BG-20k](https://github.com/JizhiziLi/GFM)), 320 real | human instances | not filtered / 2,000 | 1,920 | GitHub | [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Sun_Human_Instance_Matting_via_Mutual_Guidance_and_Multi-Instance_Refinement_CVPR_2022_paper.html) | [Not stated; its synthetic subset is composited on BG-20k backgrounds (MIT, image copyright with the original owners)](https://github.com/nowsyn/InstMatt) |
| [PPM-100](https://github.com/ZHKKKe/PPM) | matting | real | portraits | not filtered / 100 | 3,623 (1,500 – 5,611) | GitHub | [AAAI 2022](https://doi.org/10.1609/aaai.v36i1.19999) | [Images: Flickr Creative Commons (commercial use and mods allowed); alpha mattes: CC BY-NC-SA 4.0](https://github.com/ZHKKKe/PPM#license) |
| [humans](https://huggingface.co/datasets/schirrmacher/humans) | segmentation | synthetic (generated) | humans | not filtered / 17,237 | 1,520 (1,280 – 1,735) | Hugging Face | No paper | [Apache-2.0 (dataset card metadata)](https://huggingface.co/datasets/schirrmacher/humans) |
| [BG-20k](https://github.com/JizhiziLi/GFM) | none (backgrounds only) | real | backgrounds without salient objects | no pairs of its own | not measured | GitHub | [IJCV 2022](https://doi.org/10.1007/s11263-021-01541-0) | [BG-20k Dataset Release Agreement: MIT license; the copyright of the images belongs to the original owners](https://jizhizili.github.io/files/gfm_datasets_agreements/BG-20k_Dataset_Release_Agreement.pdf) |

In part (a), `Pairs` and `Long side` are measured on the copies we train on, which can be smaller than the originals (the authors of HRS10K state 2K to 8K images; our copy is at most 2,560 px on its longer side). `Mask type`, `Source` and `Subjects` are what the authors state; the subjects of part (a) were not measured. [humans](https://huggingface.co/datasets/schirrmacher/humans) contains exact copies of all the training pairs of [P3M-10k](https://github.com/JizhiziLi/P3M) (9,421), of [AIM-500](https://github.com/JizhiziLi/AIM) (500) and of [PPM-100](https://github.com/ZHKKKe/PPM) (100), so these 10,021 pairs appear twice in part (a); the copies keep the terms of their own datasets. [BG-20k](https://github.com/JizhiziLi/GFM) has no masks: its backgrounds are part of the composited pairs of Human-2K, Distinctions-646 and the synthetic subset of HIM2K.

**(b) 16 newly collected datasets**, 217,223 image-mask pairs in total after our conversion to image-mask pairs (DAVIS 2017, MoCA-Mask and YouTubeMatte are sampled at evenly spaced frames of each sequence; BIG and Finegrain Product Masks Lite merge the masks of one image into one pair; HHM50K drops repeated photos and empty alphas), of which 107,765 remain at the default quality level `high`:

| Dataset | Mask type | Source | Subjects | Pairs: used / all | Long side (px) | Official page | Paper | License of the data |
| :-- | :-- | :-- | :-- | --: | :-- | :-- | :-- | :-- |
| [RenderMatte](https://huggingface.co/datasets/Renz-7/RenderMatte-dataset) | matting | synthetic (rendered) | object 61%, animal 21%, human 15% | 47,949 / 85,533 | 3,000 (806 – 3,840) | Hugging Face | [arXiv 2026](https://arxiv.org/abs/2608.08487) | [Not stated for the data; the code repository is Apache-2.0](https://huggingface.co/datasets/Renz-7/RenderMatte-dataset) |
| [HHM50K](https://github.com/nowsyn/SparseMat) | matting | real | human 100% | 20,589 / 52,074 | 3,600 (2,415 – 6,000) | GitHub; we downloaded this [Hugging Face copy](https://huggingface.co/datasets/waterfly/HHM50K) | [CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Sun_Ultrahigh_Resolution_ImageVideo_Matting_With_Spatio-Temporal_Sparsity_CVPR_2023_paper.html) | [Not stated](https://github.com/nowsyn/SparseMat) |
| [WireSeg-36K](https://huggingface.co/datasets/DeformX/WireSeg-36K) | segmentation | training part synthetic, test part real | thin structure 100% | 29,101 / 36,300 | 1,024 | Hugging Face | [IROS 2026](https://arxiv.org/abs/2606.22116) | [CC BY 4.0](https://huggingface.co/datasets/DeformX/WireSeg-36K) |
| [CAMotion](https://github.com/Garyson1204/CAMotion) | segmentation | real, video frames | animal 99% | 3,997 / 30,028 | 1,280 | GitHub | [IJCV 2026](https://arxiv.org/abs/2604.08287) | [Academic research only; commercial use prohibited without permission](https://github.com/Garyson1204/CAMotion#dataset) |
| [ThinObject-5K](https://github.com/liewjunhao/thin-object-selection) | segmentation | synthetic (composited) | object 74%, thin structure 13%, animal 11% | 2,026 / 5,748 | 1,088 (351 – 3,504) | GitHub | [WACV 2021](https://openaccess.thecvf.com/content/WACV2021/html/Liew_Deep_Interactive_Thin_Object_Selection_WACV_2021_paper.html) | [CC BY-NC 4.0 (stated for the whole project)](https://github.com/liewjunhao/thin-object-selection#license) |
| [HHM2K](https://github.com/nowsyn/SparseMat) | matting | real | human 100% | 1,540 / 2,000 | 4,711 (2,400 – 6,656) | GitHub | [CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Sun_Ultrahigh_Resolution_ImageVideo_Matting_With_Spatio-Temporal_Sparsity_CVPR_2023_paper.html) | [Not stated](https://github.com/nowsyn/SparseMat) |
| [ToonOut](https://huggingface.co/datasets/joelseytre/toonout) | transparency mask (soft) | synthetic (generated) | cartoon 94% | 790 / 1,228 | 2,048 (1,024 – 2,304) | Hugging Face | [arXiv 2025](https://arxiv.org/abs/2509.06839) | [CC BY 4.0](https://huggingface.co/datasets/joelseytre/toonout) |
| [UHRIM](https://huggingface.co/datasets/dafbgd/UHRIM) (test part) | matting | synthetic (composited) | object 38%, human 25%, animal 20%, thin structure 16% | 977 / 1,000 | 7,380 (4,540 – 11,880) | Hugging Face | [AAAI 2025](https://arxiv.org/abs/2412.10702) | [MIT](https://huggingface.co/datasets/dafbgd/UHRIM) |
| [DAVIS 2017](https://davischallenge.org/davis2017/code.html) (full resolution) | segmentation | real, video frames | human 48%, object 26%, animal 25% | 393 / 896 | 1,920 (1,600 – 3,840) | project page | [arXiv 2017](https://arxiv.org/abs/1704.00675) | [CC BY-NC 4.0](https://davischallenge.org/davis2017/code.html), stated in the README inside the download packages |
| [MoCA-Mask](https://xueliancheng.github.io/SLT-Net-project/) | segmentation | real, video frames | animal 100% | 155 / 865 | 1,280 (640 – 1,280) | project page | [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Cheng_Implicit_Motion_Handling_for_Video_Camouflaged_Object_Detection_CVPR_2022_paper.html) | [Not stated; its source, MoCA, is CC BY 4.0](https://xueliancheng.github.io/SLT-Net-project/) |
| [YouTubeMatte](https://github.com/pq-yang/MatAnyone) | matting | synthetic (composited), video frames | human 100% | 65 / 640 | 1,920 | GitHub | [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_MatAnyone_Stable_Video_Matting_with_Consistent_Memory_Propagation_CVPR_2025_paper.html) | [NTU S-Lab License 1.0 (stated for the whole project): non-commercial; commercial use needs permission](https://github.com/pq-yang/MatAnyone/blob/main/LICENSE) |
| [MSU Video Matting Benchmark](https://videomatting.com/) (three public sequences) | matting | synthetic (composited), video frames | object 68%, human 32% | 33 / 585 | 1,920 | project page | [BMVC 2015](https://bmva-archive.org.uk/bmvc/2015/papers/paper099/index.html) | [Not stated; the authors welcome use and ask for a citation](https://videomatting.com/) |
| [BIG](https://github.com/hkchengrex/CascadePSP/blob/master/docs/dataset.md) | segmentation | real | object 55%, animal 31%, human 14% | 44 / 104 | 3,660 (2,148 – 6,000) | GitHub | [CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Cheng_CascadePSP_Toward_Class-Agnostic_and_Very_High-Resolution_Segmentation_via_Global_and_CVPR_2020_paper.html) | [Non-commercial; the authors do not hold the license for the images](https://github.com/hkchengrex/CascadePSP/blob/master/docs/dataset.md) |
| [Finegrain Product Masks Lite](https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite) | not stated (measured: binary) | real | object 96% | 42 / 103 | 2,048 (832 – 3,024) | Hugging Face | No paper | [MIT](https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite) |
| [DAVIS-S](https://github.com/yi94code/HRSOD) | segmentation | real, video frames | human 48%, animal 30%, object 22% | 40 / 92 | 1,920 (1,920 – 3,840) | GitHub | [ICCV 2019](https://arxiv.org/abs/1908.07274) | [Not stated; its source, DAVIS, is CC BY-NC 4.0](https://github.com/yi94code/HRSOD) |
| [alphamatting.com](https://www.alphamatting.com/) | matting | real | object 85%, human 11% | 24 / 27 | 3,138 (2,600 – 3,622) | project page | [CVPR 2009](https://doi.org/10.1109/CVPR.2009.5206503) | [Non-commercial purposes only (academic research, teaching, scientific publications, personal experimentation)](https://static.alphamatting.com/datasets.html) |

The source label is taken from each dataset's own description; `video frames` marks the datasets that come as video sequences. Synthetic and composited pairs make up 60.2% of part (b) (130,734 of 217,223). `Subjects` are measured: the subject groups that hold at least 10% of a dataset's pairs scored for annotation quality (step 4 of [Section 2.2](#22-how-the-new-datasets-are-filtered)), with their share; `object` covers products, plants, food, vehicles, indoor objects and other things. `Pairs` and `Long side` are measured on our converted copies.

### 2.2 How the new datasets are filtered

Merging many sources brings in broken files, repeated images, images that also sit in test sets, and annotations of very uneven quality. Every pair of part (b) therefore goes through the same pipeline. Each step yields a criterion; [Section 2.3](#23-three-quality-levels) states which quality level applies which.

1. **Integrity.** A pair is *invalid* only when it is a plain error: an undecodable file, an image and a mask of different sizes, or a constant / empty / full mask. 80 pairs were invalid, leaving 217,143 valid ones. These are the only pairs ever removed from the converted data itself; every later step only writes an exclusion list.
2. **Resolution.** Pairs below `768x768` in area are flagged; in the datasets whose mask type is matting in the table of part (b), only pairs below `600x600`.
3. **Duplicates and leaks.** Repeated and near-repeated images among the part (b) directories of the same role (training, validation or test) are reduced to one, unless their masks differ (the same image annotated for different targets is kept). An image that also appears, exactly or nearly, in a part (b) directory of higher priority (test > validation > training) is dropped from the lower-priority side, never from the test side. Both checks cover part (b) only: whether part (b) overlaps part (a), or the two held-out test sets of the general-use models (DIS-VD and TE-P3M-500-NP), has not been checked yet.
4. **Annotation quality.** The pairs that the leak, resolution and exact-duplicate rules keep are scored on a five-point scale for the quality of their mask (boundary, completeness, fine detail) and for how demanding they are. The scoring is done by a vision-language model that follows a written rubric, not by human annotators. When 160 pairs were scored a second time, its keep/drop decision was the same for all of them at the "score at least 3" line and for 93% (149) at the "score at least 4" line; pairs that pass the stricter line and score at least 3 of 5 for difficulty are therefore submitted, unless a duplicate or leak rule already excludes them, to a second, adversarial check that tries to refute both scores.
5. **Video redundancy.** Among video frames, a frame is kept only when its mask differs enough from the last kept frame of its sequence.

Two principles hold throughout:

+ **Only the annotation is judged**, apart from the resolution gate. Image content, photographic quality, foreground share and material are diversity, not defects. Only the strictest level additionally drops easy pairs, near duplicates and near-static video frames.
+ **Test sets are never filtered.** The lists apply to a directory only when it is used for training. For evaluation, a test set is used in the version released by its authors, not in our converted copy.

### 2.3 Three quality levels

The outcome is three ready-made exclusion lists. A stricter level contains every exclusion of the looser ones.

| Level | What it removes | Excluded | Remaining of 217,143 |
| :-- | :-- | --: | --: |
| `low` | leaks: copies of images that sit in a test or validation directory | 333 | 216,810 |
| `medium` | + pairs under the resolution gate, exact duplicates, masks scored below 3 | 19,953 | 197,190 |
| `high` *(default)* | + near duplicates, matting pairs between `600x600` and `768x768`, masks scored below 4, easy pairs (difficulty below 3 of 5), pairs refuted by the adversarial check, near-static video frames | 109,378 | 107,765 |

<details><summary>Remaining pairs per dataset</summary>

| Dataset | Valid | `medium` | `high` |
| :-- | --: | --: | --: |
| RenderMatte | 85,529 | 81,875 | 47,949 |
| HHM50K | 52,040 | 49,581 | 20,589 |
| WireSeg-36K | 36,300 | 35,989 | 29,101 |
| CAMotion | 29,990 | 19,227 | 3,997 |
| ThinObject-5K | 5,748 | 3,601 | 2,026 |
| HHM2K | 2,000 | 1,996 | 1,540 |
| ToonOut | 1,228 | 1,219 | 790 |
| UHRIM (test part) | 1,000 | 1,000 | 977 |
| DAVIS 2017 (full resolution) | 896 | 826 | 393 |
| MoCA-Mask | 861 | 663 | 155 |
| YouTubeMatte | 640 | 505 | 65 |
| MSU Video Matting Benchmark | 585 | 386 | 33 |
| BIG | 104 | 104 | 44 |
| Finegrain Product Masks Lite | 103 | 99 | 42 |
| DAVIS-S | 92 | 92 | 40 |
| alphamatting.com | 27 | 27 | 24 |
| **All** | **217,143** | **197,190** | **107,765** |

</details>

`high` is the default for the general-use weights. It is deliberately strict: roughly half of the valid pairs are dropped, on the view that for a model whose job is fine structure, a wrong boundary in the ground truth costs more than a missing image.

<!-- TODO(release): publish the three exclusion lists, the per-pair scores and the full protocol document, and link them here. -->

### 2.4 Evaluation

The general-use models hold out one set for each kind of mask: `DIS-VD`, the validation set of DIS5K, for segmentation, and `TE-P3M-500-NP`, the test set of P3M-10k whose portraits are not face-blurred, for matting. They are the test sets of the task `General` in `configs/task.py`, whose training data is every other folder of the task; they will be confirmed with each weight.

The test and validation folders of part (b) are listed with them. By default they are in the training pool, just as the general-use BiRefNet weights were trained with the test sets of DIS5K and other benchmarks (part (a)); a folder that is in the pool of a model can not evaluate that model (Section 4).

| Folder | Dataset | Mask type | Split | Pairs | Long side (px) | In the training pool of the general-use models |
| :-- | :-- | :-- | :-- | --: | :-- | :-- |
| `DIS-VD` | [DIS5K](https://xuebinqin.github.io/dis/index.html) | segmentation | validation | 470 | 3,264 (1,244 – 5,472) | no: held out |
| `TE-P3M-500-NP` | [P3M-10k](https://github.com/JizhiziLi/P3M) | matting | test | 500 | 1,620 (1,234 – 1,920) | no: held out |
| `TE-RenderMatte` | [RenderMatte](https://huggingface.co/datasets/Renz-7/RenderMatte-dataset) | matting | test | 2,000 | 1,024 | yes, by default |
| `TE-WireSeg-36K-real` | [WireSeg-36K](https://huggingface.co/datasets/DeformX/WireSeg-36K) | segmentation | test | 300 | 2,016 (720 – 2,856) | yes, by default |
| `TE-CAMotion` | [CAMotion](https://github.com/Garyson1204/CAMotion) | segmentation | test | 6,775 | 1,280 | yes, by default |
| `TE-HHM2K` | [HHM2K](https://github.com/nowsyn/SparseMat) | matting | test | 2,000 | 4,711 (2,400 – 6,656) | yes, by default |
| `TE-ToonOut` | [ToonOut](https://huggingface.co/datasets/joelseytre/toonout) | transparency mask (soft) | test | 126 | 2,048 (1,024 – 2,304) | yes, by default |
| `VD-ToonOut` | [ToonOut](https://huggingface.co/datasets/joelseytre/toonout) | transparency mask (soft) | validation | 123 | 2,048 (1,024 – 2,304) | yes, by default |
| `TE-UHRIM` | [UHRIM](https://huggingface.co/datasets/dafbgd/UHRIM) | matting | test | 1,000 | 7,380 (4,540 – 11,880) | yes, by default |
| `VD-DAVIS-2017` | [DAVIS 2017](https://davischallenge.org/davis2017/code.html) | segmentation | validation | 300 | 1,920 (1,920 – 3,840) | yes, by default |
| `TE-MoCA-Mask` | [MoCA-Mask](https://xueliancheng.github.io/SLT-Net-project/) | segmentation | test | 160 | 1,280 (540 – 1,280) | yes, by default |
| `TE-BIG` | [BIG](https://github.com/hkchengrex/CascadePSP/blob/master/docs/dataset.md) | segmentation | test | 71 | 3,512 (2,048 – 6,000) | yes, by default |
| `VD-BIG` | [BIG](https://github.com/hkchengrex/CascadePSP/blob/master/docs/dataset.md) | segmentation | validation | 33 | 4,000 (2,677 – 6,043) | yes, by default |
| `TE-Finegrain-Product-Masks-Lite` | [Finegrain Product Masks Lite](https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite) | not stated (measured: binary) | test | 103 | 2,048 (832 – 3,024) | yes, by default |
| `DAVIS-S` | [DAVIS-S](https://github.com/yi94code/HRSOD) | segmentation | test | 92 | 1,920 (1,920 – 3,840) | yes, by default |

The folder names are those of our copies (`TE-` test, `VD-` validation; `DAVIS-S` keeps its name), and `Pairs` and `Long side` are measured on them. The part (b) folders are our converted versions: to evaluate on one of them, leave it out of training and use the version released by its authors (test sets are never filtered, [Section 2.2](#22-how-the-new-datasets-are-filtered)).

<!-- TODO(release): the scores of each general-use weight on the two held-out sets. -->


## 3. Benchmark models

Each model follows the standard protocol of its task. The names in the last two columns are the dataset folders the code expects (see the README for the folder layout).

| Task | Training sets | Folders (`training_set` in `configs/task.py`) | Test sets |
| :-- | :-- | :-- | :-- |
| DIS | [DIS5K-TR](https://xuebinqin.github.io/dis/index.html) | `DIS-TR` | [`DIS-VD`](https://xuebinqin.github.io/dis/index.html), [`DIS-TE1` ~ `DIS-TE4`](https://xuebinqin.github.io/dis/index.html) |
| COD | [COD10K-TR](https://github.com/DengPingFan/SINet), [CAMO-TR](https://sites.google.com/view/ltnghia/research/camo) | `TR-COD10K+TR-CAMO` | [`TE-COD10K`](https://github.com/DengPingFan/SINet), [`TE-CAMO`](https://sites.google.com/view/ltnghia/research/camo), [`NC4K`](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment), [`CHAMELEON`](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) |
| HRSOD | [DUTS-TR](https://saliencydetection.net/duts/) | `TR-DUTS` | [`DAVIS-S`](https://github.com/yi94code/HRSOD), [`TE-HRSOD`](https://github.com/yi94code/HRSOD), [`TE-UHRSD`](https://github.com/iCVTEAM/PGNet), [`TE-DUTS`](https://saliencydetection.net/duts/), [`DUT-OMRON`](https://saliencydetection.net/dut-omron/) |
| HRSOD | [HRSOD-TR](https://github.com/yi94code/HRSOD), [UHRSD-TR](https://github.com/iCVTEAM/PGNet) | `TR-HRSOD+TR-UHRSD` | same as above |
| HRSOD | [DUTS-TR](https://saliencydetection.net/duts/), [HRSOD-TR](https://github.com/yi94code/HRSOD), [UHRSD-TR](https://github.com/iCVTEAM/PGNet) | `TR-DUTS+TR-HRSOD+TR-UHRSD` | same as above |

**No extra data.** No benchmark model sees any image outside the training split listed in its row. The backbone is [DINOv3](https://github.com/facebookresearch/dinov3), a self-supervised model pretrained by its authors without annotations.

**Official pages, sizes, papers and licenses.** Download each dataset from its authors' page. The numbers are image / ground-truth pairs. `License of the data` is what the authors of a dataset state for its data, with a link to their statement, or to the official page where they state none.

| Dataset | Official page | Role (images) | Paper | License of the data |
| :-- | :-- | :-- | :-- | :-- |
| [DIS5K](https://xuebinqin.github.io/dis/index.html) | project page | DIS: training (3,000), validation (470), test (500 in each of `DIS-TE1` ~ `DIS-TE4`) | [ECCV 2022](https://arxiv.org/abs/2203.03041) | [DIS5K Terms of Use: non-commercial research or education, no redistribution](https://github.com/xuebinqin/DIS/blob/main/DIS5K-Dataset-Terms-of-Use.pdf) |
| [COD10K](https://github.com/DengPingFan/SINet) | GitHub | COD: training (3,040), test (2,026) | [CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Fan_Camouflaged_Object_Detection_CVPR_2020_paper.html) | [Non-commercial purposes only](https://github.com/DengPingFan/SINet#9-license) |
| [CAMO](https://sites.google.com/view/ltnghia/research/camo) | project page | COD: training (1,000), test (250) | [CVIU 2019](https://arxiv.org/abs/2105.09451) | [CC BY-NC-SA 4.0](https://sites.google.com/view/ltnghia/research/camo) |
| [NC4K](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment) | GitHub | COD: test (4,121) | [CVPR 2021](https://arxiv.org/abs/2103.04011) | [Not stated](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment) |
| [CHAMELEON](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) | project page | COD: test (76), not reported in the paper | [Unpublished manuscript](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) | [Not stated](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) |
| [DUTS](https://saliencydetection.net/duts/) | project page | HRSOD: training (10,553), test (5,019) | [CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Wang_Learning_to_Detect_CVPR_2017_paper.html) | [Not stated; annotations: all rights reserved](https://saliencydetection.net/duts/) |
| [HRSOD](https://github.com/yi94code/HRSOD) | GitHub | HRSOD: training (1,610), test (400) | [ICCV 2019](https://arxiv.org/abs/1908.07274) | [Not stated](https://github.com/yi94code/HRSOD) |
| [UHRSD](https://github.com/iCVTEAM/PGNet) | GitHub | HRSOD: training (4,932), test (988) | [CVPR 2022](https://arxiv.org/abs/2204.05041) | [Not stated for the data; the code repository is MIT](https://github.com/iCVTEAM/PGNet) |
| [DUT-OMRON](https://saliencydetection.net/dut-omron/) | project page | HRSOD: test (5,168) | [CVPR 2013](https://openaccess.thecvf.com/content_cvpr_2013/html/Yang_Saliency_Detection_via_2013_CVPR_paper.html) | [Not stated; annotations: all rights reserved](https://saliencydetection.net/dut-omron/) |
| [DAVIS-S](https://github.com/yi94code/HRSOD) | GitHub (released with [HRSOD](https://github.com/yi94code/HRSOD)) | HRSOD: test (92) | [ICCV 2019](https://arxiv.org/abs/1908.07274) | [Not stated; its source, DAVIS, is CC BY-NC 4.0](https://github.com/yi94code/HRSOD) |


## 4. Which test sets are valid for which model

+ **General-use models**: a general-use pool can contain the test splits of benchmarks; the general-use BiRefNet weights, for instance, were trained with DIS-TE1 ~ DIS-TE4 among others. A benchmark whose test split is in the pool of a model can **not** be used to evaluate that model, and numbers measured that way must not be compared with the benchmark tables of the paper. The held-out sets of the general-use models, and the test folders that are in their pool by default, are listed in [Section 2.4](#24-evaluation).
+ **Benchmark models**: no test set of their task is in their training data, so every one of them is valid.


## 5. Licensing

+ **Code, models and weights**: MIT License.
+ **Backbone**: the checkpoints contain DINOv3 weights, which are distributed under the DINOv3 License.
+ **Datasets**: every dataset keeps the terms set by its own authors, and these terms differ: some datasets allow commercial use, several are released for non-commercial research only, and some state no terms at all. Please obtain each dataset from its official page and read its terms there. What the authors of each dataset state is listed in the column `License of the data` of the two pool tables in [Section 2.1](#21-training-pool) and of the last table of [Section 3](#3-benchmark-models).

**Commercial use of the released weights** is covered in [Commercial Use of the Released Weights](../README.md#commercial-use-of-the-released-weights) of the README. If you want to use any training dataset directly (e.g. to fine-tune or retrain), obtain it from its official source and comply with its own terms, which may prohibit commercial use.

<!-- TODO(release): re-check the column License of the data of Section 2.1 on the official pages when the general-use weights are released. -->


## 6. Training on your own data

The code accepts training data in two ways.

**By folder (default).** Put each dataset at `${data_root_dir}/TASK_NAME/DATASET_NAME/{im,gt}` and name the datasets in `training_set` of `configs/task.py`, joined by `+`. All pairs of those folders are used.

**By list file.** Set `train_list` in `configs/task.py` to a text file with one pair per line:

```
# lines starting with '#' are comments
DIS5K/DIS-TR/im/0001.jpg<TAB>DIS5K/DIS-TR/gt/0001.png
```

Both paths are relative to `data_root_dir` and separated by a tab character (written `<TAB>` above; the file names are only an example). A list file is the way to train on a filtered subset, such as one of the quality levels above, without copying or deleting any file.
