# BiRefNet V2 S+ 双头与原图细化实验

本分支以官方 S+ DIS epoch 36 权重初始化，提供静态图像分割及连续透明度估计。原版入口及默认模型设置保持不变。新入口为 `python -m matting`，在仓库根目录运行，使用 [S+ 实验配置](../configs/splus.json)。建议使用 PyTorch 2.5 及兼容的 torchvision、timm 和上游 requirements 依赖。运行时不下载权重。

## 开关

| 实验 | 命令行覆盖配置 | 返回值 |
|---|---|---|
| B0 官方分割或 B1 单头抠图 | `--no-dual-head --no-hr-refine` | seg |
| B2/B3 双头 | `--dual-head --no-hr-refine` | seg、alpha |
| B4 同尺寸细化 | `--dual-head --hr-refine --detail-size 512` | seg、coarse_alpha、alpha |
| B4 原图细化 | `--dual-head --hr-refine --detail-size 0` | 同上，alpha 直接在原图尺寸解码 |

命令行优先于 JSON。默认双头开启，细化关闭。HR 依赖双头。主路 size 默认为 512，取 32 的倍数。原图模式要求训练批量为 1，开销随原图像素数增长。正数 detail_size 把细节 RGB 和训练 Alpha 一起缩放到固定方形。仅当主路和细节都采用 512 时，才属于纯 512 输入。评估恢复到 GT 尺寸，推理恢复到原图尺寸。

## 512 输入下实际特征形状

使用 forward hooks 记录，省略批次，表中通道为输入到输出。每个 DINOv3 ViT-S+ block（编号 0 到 11）都处理 1029 × 384 的序列，含 1024 个图像 token 和 5 个前缀 token。取 3、5、7、11 四个 block，各自恢复到 32 × 32 × 384。最深层 squeeze 后形状不变。四级空间分辨率由 decoder 重采样和 lateral 投影生成。

| 尺度 | 对应 block | Neck 输出通道 | Inward Reference | Decoder Block 通道 |
|---|---:|---:|---:|---:|
| 16 × 16 | 11 | 1536 | 5808 → 96 | 1632 → 768 |
| 32 × 32 | 7 | 768 | 1452 → 96 | 864 → 384 |
| 64 × 64 | 5 | 384 | 300 → 96 | 480 → 192 |
| 128 × 128 | 3 | 192 | 48 → 96 | 288 → 96 |
| 512 × 512 | 最浅层上采样 | 96 | 3 → 96 | 分割和 Alpha 各 192 → 1 |

- [Decoder](../models/birefnet_v2/decoder.py) 保留原分割头。两个头均输出 logits。新增 Alpha 投影只有 193 个参数，首次从分割头复制，之后独立训练。不会用硬分割掩码裁切 Alpha。
- [DetailRefiner](../models/birefnet_v2/matting.py) 从归一化的原始 RGB 提取 H × W × 8 特征，池化后与最浅层 128 × 128 × 96 在抠图侧融合，得到 128 × 128 × 8 的上下文。将它上采样后加回全分辨率细节，再拼接上采样粗 Alpha 的概率，9 → 8 → 1 输出残差，加在粗 logits 上。最后一层零初始化，切换时从粗预测起步。分割头不受原图分支影响。
- 调用 `model(x, return_heads=True, original=rgb)` 取字典，输入均为 ImageNet 归一化的 RGB BCHW 张量。省略 original 会使用传入的 x。默认 `model(x)` 保持上游列表接口和原有多尺度、OR 辅助监督。新训练入口用末层任务损失，保留 OR 特征注入，不计算辅助监督。旧的 train.py / inference.py 仍供上游单头使用。
- 配置沿用上游进程全局对象，同一进程中请勿同时运行不同尺寸及骨干的模型。推理严格校验权重，只有训练阶段切换允许缺少整个新模块。新增细化层后的检查点推理时必须带相同结构开关。

## 分阶段训练

数据目录遵循 `集合名/im` 与 `集合名/gt` 同名文件约定。使用 8 位 RGB 和 8 位灰度标注。训练设置以单设备微调为目标，冻结骨干，图像和标签同步翻转。每次运行使用新目录，保存 FP32 state dict 和 run.json。下列单轮用于验证流程，可自行调整 epochs、lr，并切换到所选 epoch 的权重。加入 `--limit 1` 只跑一个样本。默认 FP32，CUDA 可加 `--precision autocast`。

```bash
D="${DATA_ROOT:-$HOME/datasets/others/dis}"
B=ckpts/splus-dis.pth
S="$D/DIS5K/DIS-TR"
A="$D/Matting/TR-P3M-10K"

# 可选，已经有官方 S+ 分割权重时可跳过此步
python -m matting train --stage seg --no-dual-head --ckpt "$B" --seg-data "$S" --out ckpts/seg

# 独立单头对照，不参与后续双头权重传递
python -m matting train --stage alpha --no-dual-head --ckpt "$B" --alpha-data "$A" --out ckpts/B1

# 训练 Alpha 头，保持分割权重与统计量冻结
python -m matting train --stage alpha --ckpt "$B" --alpha-data "$A" --out ckpts/B2

# 解冻共享解码器，交替使用 P3M 和 DIS
python -m matting train --stage joint --ckpt ckpts/B2/epoch_1.pth --alpha-data "$A" --seg-data "$S" --lr 0.00001 --out ckpts/B3

# 仅训练原图细化分支，先在小样本上检查显存
python -m matting train --stage refine --hr-refine --detail-size 0 --ckpt ckpts/B3/epoch_1.pth --alpha-data "$A" --out ckpts/B4
```

阶段设计参考 [RVM 的交替分割监督和分阶段高分辨率训练](https://arxiv.org/pdf/2108.11515) 及 [MODNet 的语义、细节与融合分工](https://arxiv.org/pdf/2011.11961)。此处选择静态单帧版本。每个联合训练 epoch 遍历一次 Alpha 数据，每个 Alpha 更新后做一次分割更新，较短的分割集循环采样。分割使用 BCE 与 soft IoU。抠图使用全图 L1、真值 0.01 到 0.99 过渡带 L1 及权重 0.5 的水平和垂直梯度损失。HR 训练附加 0.25 倍粗 Alpha 损失。DIS 不提供 Alpha 监督。B4 若需全解码器联合微调，可在 B4 权重上使用 joint 和同一组 HR 参数。

## 推理、评估与导出

```bash
C=ckpts/B4/epoch_1.pth
python -m matting predict --hr-refine --ckpt "$C" --input "$D/Matting/TE-P3M-500-NP/im" --out preds/B4
python -m matting eval --task alpha --hr-refine --ckpt "$C" --input "$D/Matting/TE-P3M-500-NP" --out preds/B4-p3m
python -m matting eval --task seg --hr-refine --ckpt "$C" --input "$D/DIS5K/DIS-VD" --out preds/B4-dis
python -m matting export --hr-refine --ckpt "$C" --out ckpts/B4/bf16.pth
python -m matting profile --device cpu --hr-refine --detail-size 512 --ckpt "$C"
python -m matting bench --precision bf16 --hr-refine --detail-size 512 --ckpt "$C"
python -m pytest -q tests/test_matting.py
```

predict 接受单张图片或单层目录，按输出头保存 8 位 PNG。eval 在相同目录另写 scores.json，逐图评分后等权平均。maxF 使用上游 FMeasure 的平均曲线峰值，mIoU 使用 0.5 阈值，双方全空时取 1。Alpha 使用量化前概率，报告 MSE×1000、MAD×1000 和 SAD，HR 同时报告粗 Alpha。单头用 seg 作为 Alpha 对照，B0 的分割概率仅作诊断。评估时禁止使用测试样本参与微调。

profile 使用 PyTorch FlopCounterMode 和数学版注意力统计卷积与矩阵乘法，乘加计两次。bench 是批量 1、预热 5 次、测量 20 次的 CUDA 纯前向，包含已驻留的模型和张量，不含加载、预处理、结果恢复和写盘。可将 precision 设为 fp32、autocast 或 bf16。后者为原生 BF16 权重，需验证精度。模型权重文件体积以 export 结果为准。
