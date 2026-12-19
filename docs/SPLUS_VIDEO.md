# BiRefNet V2 S+ 视频分割与抠图

基于 [S+ 双头和细化分支](SPLUS_MATTING.md) 的 5e43a09。入口为 `python -m video`，在仓库根目录运行。视频模型每次读一帧，输出分割 logits 和连续 alpha logits。自动模式从首帧分割结果初始化。指定目标模式支持一个目标或一个前景并集，需要参考掩码。每个视频流独立持有状态，无需预读后续帧。

## 两种记忆怎么分工

| 模块 | 512 输入时的位置 | 保存和使用的内容 |
|---|---|---|
| [对象记忆](../video/memory.py) | squeeze 前的 384×32×32 特征，注入第 2 个解码阶段的 768×32×32 特征 | 投影到 64 维。按参考掩码包围框的四个分区池化固定原型，另有 2 个近期槽和 2 个可选干扰物槽。各自的余弦相似度图、前景相对负例的优势和空间先验共同生成残差。 |
| [时序细节记忆](../video/memory.py) | 最浅层 96×128×128，位于双头和 RGB 细化之前 | 缓存 16×128×128 特征。在 64×64 估计二维偏移、变化概率和历史可信度。双线性对齐后，在优先位置搜索上一帧的 3×3 邻域，用融合残差修正当前特征。 |

两个模块共享 1×128×128 空间先验，来源是上帧分割概率或指定帧参考掩码。对象分支读取未做运动补偿的先验，时序分支显式对齐特征。两个注入层都零初始化。训练前关闭离场抑制时，连续输出与原始图片模型一致。训练后的每个分支都能影响两个头。帧数增加不会增加推理状态容量。

**对象读写。** 首帧指定目标时先建库再解码。自动模式先解码再建库，若首帧没有前景，可在后续候选更新帧补建。有效参考原型固定。默认每 4 帧尝试写入一次，当前预测的可靠前景区域、可见性、相对首帧的相似度以及相对干扰物的优势都符合阈值时，才轮换近期槽。未提供负例时干扰物槽为空。可选离场抑制在连续两帧低可见时将输出置为近零，并清空空间先验和短期特征，保留身份信息。该功能依赖可见性训练与校准，默认关闭。切镜需要调用方重置，重新指定掩码自动重建状态。

**区域自适应融合。** [MatAnyone 第 3 节](https://arxiv.org/html/2501.14677) 用相邻帧真实 alpha 的变化监督变化概率 U。稳定区沿用上一帧特征，变化区增加重新检索的权重。这里在浅层特征空间做近似，另设可信度 g 控制历史对当帧的总影响。U 和 g 分工不同。运动边界可能需要重新检索，遮挡新露出的区域则需要降低历史影响。

```text
R = 对齐特征，选中位置再与局部匹配结果取平均
H = (1 - U) * 上帧状态 + U * R
delta = 有效坐标 * g * (H - 当前压缩特征)
新状态 = 当前压缩特征 + delta
新浅层特征 = 当前浅层特征 + 有效坐标 * Conv1x1(delta)
```

[MatAnyone-E](https://arxiv.org/abs/2610.35724) 在多尺度记忆传播中筛选高分辨率查询和记忆位置。本实现采用固定预算的局部检索，默认按 U 选取 2,048 个查询，各搜 9 个位置。没有构建全局高分辨率注意力矩阵，也没有复现该论文的完整稀疏传播与轻量解码器。[MatAnyone 2](https://arxiv.org/abs/2512.11782) 训练独立的抠图质量评估器 MQE，用于在线指导和离线样本筛选。本实现只使用有监督可见性预测和对象写入门控，未引入 MQE、伪标注或其预训练权重。

## 配置和消融

复制 [configs/video.json](../configs/video.json) 或用命令行覆盖。默认主路和细节均为 512×512，双头、RGB 细化和两种记忆均开启。单独设置 `object_memory.enabled` 和 `temporal_memory.enabled` 即可切换。使用与图片权重相符的 `--hr-refine` 或 `--no-hr-refine`。原图 RGB 细化使用 `--detail-size 0`，训练批量设为 1，单独统计开销。

| 实验 | 附加参数 |
|---|---|
| 逐帧双头基线 | `--no-object-memory --no-temporal-memory` |
| 只加对象记忆 | `--no-temporal-memory` |
| 只加时序记忆 | `--no-object-memory` |
| 双记忆 | `--object-memory --temporal-memory` |
| 固定首帧身份，禁止更新 | `--write-interval 0` |
| 每 4 帧有前景就写，去掉自适应门控 | `--write-interval 4 --no-adaptive-write` |
| 推理时启用离场抑制 | `--suppress-absent` |
| 不预测运动偏移，局部搜索仍可独立开启 | `--no-motion-alignment` |
| 去掉 U 融合，历史权重固定 0.5，局部检索仍按 U 选点 | `--no-adaptive-fusion` |
| 仅对齐、稀疏局部检索、全位置局部检索 | `--sparse-fraction 0`、`0.125`、`1` |

完整视频权重可以直接关闭任意记忆做推理对照。独立训练消融时，各组从同一图片权重出发并固定数据和随机种子。自动前景与指定目标是两个评估协议。关闭对象记忆时不能提供目标提示，四组横向比较用自动模式。指定目标协议下可以单独消融时序分支及对象写入策略。

## 训练

数据根目录用 `im/<clip_id>/<frame>.jpg` 和 `gt/<clip_id>/<frame>.png`，或 `fgr/<clip_id>` 和 `matte/<clip_id>`。图像与标签同尺寸、同文件名主干，支持 PNG 和 JPEG。分割标签为 0/255 或 0/1 单目标掩码，alpha 为 8 位灰度。多实例 ID 图先转换成目标掩码。按自然序取相邻文件，不插补缺帧。原始前景与 alpha 需用 `--background` 指定背景图或目录，单个训练片段使用同一背景和同一翻转。已合成的 fgr/matte 抠图数据传入 `--composited`。训练时随机选背景，评估按序列顺序轮换。用 `--split` 指向每行一个片段名的文件，或用 `--seq` 指定单段。训练和测试按视频来源划分，避免同一视频的相邻片段跨集合。

从 [图片分支](SPLUS_MATTING.md) 的双头加细化 checkpoint 开始。示例中的路径由环境变量指定。每个训练阶段使用独立的输出目录。

```bash
# 阶段一，在有连续掩码的视频上训练身份记忆
python -m video train --task seg --data "$SEG" --split train_seg.txt \
  --ckpt "$IMAGE_CKPT" --init --no-temporal-memory --first-gt \
  --length 5 --parts objects --epochs 1 --precision autocast --out runs/obj

# 阶段二，载入对象记忆并新增时序记忆，用真实 alpha 训练两者
python -m video train --task alpha --data "$ALPHA" --split train_alpha.txt \
  --background "$BG" --ckpt runs/obj/epoch_1.pth --init --first-gt \
  --length 5 --epochs 1 --precision autocast --out runs/both

# 阶段三，可选。用自动初始化再微调记忆与最浅解码层、双头
python -m video train --task alpha --data "$ALPHA" --split train_alpha.txt \
  --background "$BG" --ckpt runs/both/epoch_1.pth --parts objects temporal shallow \
  --lr 1e-5 --length 5 --precision autocast --out runs/auto
```

`--init` 只在训练阶段允许新增整个记忆模块，其他权重严格匹配。每个 epoch 随机取每个视频的一个连续窗口，长度不足的视频跳过。默认只训练已开启的记忆。指定目标训练要求片段初始标注包含该目标，之后都用预测值。训练保留窗口内的特征梯度，跨窗口重置。空间损失沿用图片分支。时序项为相邻帧预测误差之差的 L1，权重 0.5。变化项用区域平均绝对标签差超过 0.01 生成二分类标签，BCE 权重 0.1。可见性 BCE 权重 0.1。可用 `--temporal-weight` 和 `--change-weight` 做损失消融。训练目录含配置、每轮模型和 CUDA 峰值记录，不含优化器续训状态。示例轮数用于跑通流程。

## 流式推理与评估

```bash
V=runs/auto/epoch_1.pth
python -m video export --ckpt "$V" --bf16 --out runs/video-bf16.pth
python -m video predict --ckpt "$V" --input clip.mp4 --precision bf16 --out runs/auto_pred
python -m video predict --ckpt "$V" --input frames --reference first.png \
  --negative distractor.png --corrections corrected_masks --out runs/target_pred
python -m video eval --ckpt "$V" --task seg --data "$SEG" --split val_seg.txt \
  --first-gt --out runs/seg.json
python -m video eval --ckpt "$V" --task alpha --data "$ALPHA" --split val_alpha.txt \
  --background "$BG" --out runs/alpha.json
```

输入可为视频文件或帧目录。输出为源尺寸的 `seg/*.png` 概率和 `alpha/*.png` 灰度图。可选 `--save-video --fps 30` 生成有损 alpha 预览。视频文件从 `000000` 编号，目录沿用原文件名主干。负例和修正目录均可省略。修正掩码与待修正帧同名，`--reset-at 90 180` 指定从零开始的切镜帧号。

接入服务时在 `torch.inference_mode()` 下调用 `out, state = model(x, state, original=rgb, reference=ref)`。首次调用和切镜传 `state=None`，参考掩码只在选定或更换目标的帧提供。输入归一化见 [matting/data.py](../matting/data.py)，输出先 sigmoid 再恢复原尺寸。每个流独立传回上次 state。模型和权重可共用，禁止跨流共用 state。当前实现没有多 ID 关联或自动切镜检测。

评估每段重置状态。默认自动初始化，`--first-gt` 仅使用首帧二值参考，跳过该帧及与该帧相连的差分。先在片内平均，再对有该指标的片段等权平均。分割输出 J、轮廓 F 近似值及二者均值，轮廓匹配容差为图像对角线的 0.8% 向上取整。空目标帧另报误检帧比例。此 F 为本地代理指标。抠图输出 MSE 和 MAD 乘 1000、SAD 除 1000、过渡区 MAD。两类任务都输出帧间误差变化 `dtSSD = 100 × RMS(error_t - error_prev)`，越低越好。分割用二值误差，alpha 用连续误差。edge_dtSSD 只统计相邻帧边缘并集，分割边缘为 5×5 形态学梯度，alpha 过渡区为 8 位值 3 到 252。没有有效帧对时省略时序指标。

## 复现实测

```bash
python -m video profile --ckpt "$V" --out runs/flops.json
python -m video bench --ckpt "$V" --input frames --precision bf16 --limit 90 --repeats 3 --out runs/time.json
python -m pytest -q tests
```

逐组追加上面的消融参数。PyTorch 2.5.1，单张共享 RTX 3090，原生 BF16，batch 1，主路和细节输入均为 512×512。相同的 90 帧预解码输入，预热 12 帧，重置状态后重复 3 遍，取总耗时中位数。计入 CPU 缩放、传输、归一化、初始化、双头前向、状态更新、两张结果图回传及恢复尺寸，排除视频解码和磁盘写入。显存是进程内 PyTorch 自模型加载前至预热和推理结束的峰值，十进制 MB，未包含驱动上下文或其他进程。

| 记忆 | 总参数量 | 自动首帧 GFLOP | 后续读取 GFLOP | 跨帧状态 B | 张量峰值 MB | 保留峰值 MB | 90 帧 s | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全关 | 35,396,113 | 140.2124 | 140.2124 | 0 | 388.80 | 580.91 | 3.274 | 27.49 |
| 仅对象 | 35,447,698 | 140.2635 | 140.3171 | 33,794 | 390.61 | 580.91 | 3.276 | 27.47 |
| 仅时序 | 35,411,205 | 140.2627 | 140.4103 | 557,056 | 390.59 | 583.01 | 3.532 | 25.48 |
| 双记忆 | 35,462,790 | 140.3139 | 140.5150 | 558,082 | 391.71 | 583.01 | 3.310 | 27.19 |

双记忆候选写入帧为 140.5156 GFLOP。使用 FlopCounterMode 和数学版注意力，主要统计卷积和矩阵乘法，乘加计两次。未覆盖 topk、索引、采样、归一化和逐元素运算。双记忆额外保存的状态含共享先验，不能把两个单独状态相加。相同设置下，局部检索比例 0、12.5%、100% 的 90 帧耗时分别为 3.205、3.310、3.297 秒。共享负载下未观察到稀疏检索相对于全位置局部检索的稳定速度优势，需结合质量与部署后端决定预算。

训练另用单卡 CUDA BF16 autocast、FP32 权重、AdamW、batch 1、同一段 5 帧合成视频、自动初始化，分别执行一次前向、反传、更新和保存。四组均训练 shallow 外加所有开启的记忆。固定骨干和细化器参数。峰值会随展开长度、输入尺寸和训练范围变化。

| 记忆 | 可训练参数量 | 训练张量峰值 MB | 训练保留峰值 MB |
|---|---:|---:|---:|
| 全关 | 154,530 | 3,600.31 | 3,711.96 |
| 仅对象 | 206,115 | 4,176.00 | 4,318.04 |
| 仅时序 | 169,622 | 3,663.21 | 3,768.58 |
| 双记忆 | 221,207 | 4,233.97 | 4,387.24 |

本次权重只经过短片流程验证，尚未完成数据集训练或正式质量消融。以上速度和显存仅适用于本次测试条件，不能直接换算到 40 TOPS 设备。
