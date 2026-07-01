---
title: 量化综述阅读笔记
created: 2026-07-01
updated: 2026-07-01
type: concept
tags: [survey, quantization, ptq, qat, calibration, quantization-format]
sources:
  - "Gholami et al. (2021) — A Survey of Quantization Methods for Efficient Neural Network Inference — arXiv:2103.13630"
  - "Nagel et al. (2021) — A White Paper on Neural Network Quantization — arXiv:2106.08295"
  - "Krishnamoorthi (2018) — Quantizing deep convolutional networks for efficient inference: A whitepaper — arXiv:1806.08342"
  - "Jacob et al. (2018) — Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference — CVPR 2018"
confidence: high
---

# 量化综述阅读笔记

> 综合阅读 4 篇经典量化综述，系统梳理量化领域的知识体系、关键概念和演化脉络。

## 1. 四篇综述概览

| 维度 | Gholami 2021 | Nagel 2021 | Krishnamoorthi 2018 | Jacob et al. 2018 |
|------|-------------|-----------|--------------------|--------------------|
| **定位** | 学术界量化圣经 | Qualcomm 工业白皮书 | Google 量化白皮书 | TensorFlow Lite INT8 标准 |
| **核心贡献** | PTQ/QAT 全貌系统化 | AdaRound + CLE + 工业实践 | Per-channel 量化方案 | 纯整数推理公式 + QAT |
| **量化粒度** | Per-tensor / Per-channel | Per-tensor / Per-channel | **Per-channel**（核心贡献） | **Per-axis** (权重量化) |
| **覆盖范围** | CNN/RNN/Transformer/硬件 | CNN/Transformer（工业部署） | CNN（Google 内部实践） | CNN（MobileNet 验证） |
| **代表性方法** | LSQ, PACT, DFQ, AdaRound 等 | AdaRound, CLE, AdaQuant | KL Divergence 校准, BN folding | Integer-arithmetic-only MatMul |
| **对 LLM 量化影响** | 中等（学术视角系统化） | 高（GPTQ/AWQ 的思想前身） | 高（per-channel 工业标准） | 最高（W8A8/QAT 数学基础） |

## 2. Gholami et al. 2021 — 量化圣经

### 2.1 论文结构

这篇综述是量化领域引用最广的系统性文献，覆盖从基础到前沿的完整知识图谱：

- **§2 量化基础（Quantization Fundamentals）**：均匀/非均匀量化、对称/非对称量化、量化误差分析（rounding vs clipping）、范围设定方法（min-max, MSE, Percentile, KL Divergence, ACIQ），为理解后续所有方法提供了统一的数学语言。
- **§3 训练后量化（PTQ）**：系统梳理 PTQ 方法的演进 —— 从最朴素的 min-max 到 AdaRound（学习 round）、DFQ（Data-Free Quantization）、Bias Correction、Weight Equalization 和 Cross-Layer Equalization（CLE）。PTQ 的核心挑战是**不重新训练的前提下最小化精度损失**。
- **§4 量化感知训练（QAT）**：覆盖 STE（Straight-Through Estimator）的理论基础、LSQ（Learned Step Size Quantization）、PACT（Parameterized Clipping Activation）、DoReFa-Net、QKD（Quantization with Knowledge Distillation）、DSQ（Differentiable Soft Quantization）等。QAT 通过**在训练中模拟量化**来学习更鲁棒的参数。
- **§5 特定架构的量化**：分别讨论 CNN、RNN、Transformer 的量化策略差异。Transformer 的 attention 结构和 LayerNorm 给量化带来了新挑战——这直接预示了后来 LLM 量化中 outlier 问题的发现。
- **§6 硬件考量与未来方向**：量化收益的硬件实现（INT8 Tensor Core）、混合精度（mixed-precision）分配、自动量化策略搜索。

### 2.2 核心概念

**PTQ vs QAT 的分野。** Gholami 2021 建立的 PTQ/QAT 二分法成为后续所有量化工作引用的标准框架：

- **PTQ（Post-Training Quantization）**：训练完成后直接量化，无需重训。优点是快速、数据需求少；缺点是精度损失较大，尤其在低比特（≤4-bit）时。
- **QAT（Quantization-Aware Training）**：在训练/微调过程中模拟量化，优点是精度高；缺点是计算成本高，需要完整训练 pipeline。

这一二分法至今仍是量化领域的第一分类准则。后来的 GPTQ（PTQ 路线）和 QLoRA（QAT 路线，通过 LoRA 微调降低 QAT 成本）分别代表两条路线的极致。

**量化误差的二元分解。** Gholami 将量化误差分解为 round error 和 clip error 两部分，并指出**clip error 远比 round error 更危险**——因为 clip 可以产生任意大的误差（当 outlier 被大幅截断时），而 round error 有明确上界。这一洞察直接解释了为什么 LLM 量化中 outlier 处理是核心难题。

**梯度估计的统一视角。** Gholami 综述中 STE 被放在 QAT 框架下统一阐述，将 Bengio et al. (2013) 的原始 STE、量化特定的梯度修正、以及知识蒸馏辅助训练放在同一数学框架下。

### 2.3 对 LLM 量化的奠基意义

- **系统性知识地图。** 为后来的 LLM 量化研究提供了统一的概念语言和问题形式化。
- **PTQ 路线图。** §3 中 PTQ 方法的系统梳理（特别是跨层均衡和 bias correction）为 GPTQ 和 AWQ 提供了直接的方法论基础。
- **QAT 方法论。** LSQ（学习量化步长）的思想在 QLoRA 的 NF4 量化中得到了延续——虽然 QLoRA 本身是 PTQ+微调混合方案，但其梯度过量化器的 STE 机制源自 Gholami 综述中 QAT 的核心思想。

> 阅读建议：将 Gholami 2021 作为量化领域的"地图级"文献——先读 §2 建立数学基础，再根据研究方向深入 §3（PTQ）或 §4（QAT）。

## 3. Nagel et al. 2021 — Qualcomm 工业白皮书

### 3.1 论文结构

这篇白皮书来自 Qualcomm AI Research，带着强烈的工业部署视角。其核心贡献不在理论创新，而在**将学术界的方法转化为工业级实践**，并提出了 AdaRound（Adaptive Rounding）这一关键创新。

- **§2-3 均匀量化基础**：从硬件实现角度重新审视均匀量化的定义和量化网格设计，强调对称与非对称量化在硬件上的实现差异（是否有 zero point 加法开销）。特别讨论了**per-tensor vs per-channel** 量化粒度的精度-效率权衡。
- **§4 训练后量化（PTQ）**：介绍了四步 PTQ 流水线——Cross-Layer Equalization (CLE) → Bias Correction → AdaRound → 逐层量化。这是工业界最完整的 PTQ 流程。
- **§5 量化感知训练（QAT）**：从 STE 出发，介绍基于梯度的量化参数学习（如 LSQ），给出了工业级 QAT 的最佳实践（初始化、学习率调度、量化插入位置）。
- **§6 硬件部署**：讨论量化方案的硬件实现考量——整数算术 vs 浮点模拟、内存带宽、算子融合。

### 3.2 核心概念

**AdaRound（Adaptive Rounding）。** 这是 Nagel 2021 最核心的方法创新，也是 GPTQ 的直接思想前身：

传统的 rounding-to-nearest 不是最优的——量化误差在层间传播后，某些维度的权重应该"向上 round"而非"向下 round"，以**最小化输出重建误差而非权重重建误差**。AdaRound 通过二次规划的闭式解学习逐元素的 round 方向。

$$\\arg\\min_{\\Delta w} \\|\\mathbf{W}\\mathbf{X} - (\\lfloor\\mathbf{W}\\rceil + \\Delta \\mathbf{W})\\mathbf{X}\\|_F^2$$

其中 $\\Delta \\mathbf{W} \\in \\{0, 1\\}^{d_{\\text{out}} \\times d_{\\text{in}}}$ 是二值 round 决策。

这一"最小化输出重建误差"的思想被 GPTQ 完全继承——GPTQ 将其扩展到逐列贪心量化 + Hessian 误差修正，实现了 175B 模型的 INT3/4 量化。

**Cross-Layer Equalization (CLE)。** 利用 ReLU/GeLU 的分段线性性质，通过数学等价变换将量化难度跨层重新分配。具体来说，对连续的全连接层 $\\mathbf{Y} = f(\\mathbf{X}\\mathbf{W}_1) \\mathbf{W}_2$，通过缩放因子 $\\mathbf{s}$ 做变换：

$$\\mathbf{Y} = f(\\mathbf{X} \\cdot \\text{diag}(\\mathbf{s})^{-1}) \\cdot (\\text{diag}(\\mathbf{s}) \\cdot \\mathbf{W}_1) \\cdot \\mathbf{W}_2$$

将激活中的 outlier 通道的量化难度转移到权重中。SmoothQuant 正是将 CLE 的思想推广到了 Transformer 注意力层。

**工业 PTQ 流水线。** Nagel 白皮书给出的四步流程至今仍是工业 PTQ 的标准范式：

1. **CLE** — 跨层均衡，处理通道间量化难度不均
2. **Bias Correction** — 吸收量化引起的均值偏移
3. **AdaRound** — 自适应 round，最小化输出误差
4. **Layer-wise Quantization** — 逐层量化，防止误差传播

### 3.3 对 LLM 量化的奠基意义

- **GPTQ 的直接前身。** AdaRound 的"最小化输出重建误差"思想被 GPTQ 直接继承和扩展——GPTQ 将二值 round 决策替换为贪心逐列量化 + Hessian 补偿，实现了大规模 LLM 的精准量化。
- **SmoothQuant 的思想源头。** CLE 的跨层均衡思想被 SmoothQuant 推广为"outlier 平滑"——通过数学等价变换将量化难度从激活迁移到权重。
- **工业最佳实践。** 白皮书中关于 per-channel 量化粒度、校准数据量、batch normalization folding 等实践建议直接影响了后来的量化工具链。

> 阅读建议：先读 §4 的 PTQ 流程，理解 AdaRound 的核心洞察，再对照后续的 GPTQ 和 AWQ 论文看思想如何演化。

## 4. Krishnamoorthi 2018 — Google 量化白皮书

### 4.1 论文结构

这是 Google 在 TensorFlow Lite 发布前夜的内部量化实践总结，核心贡献是**将 per-channel 量化确立为工业标准**，并提供了一套完整的校准和训练方案。

- **§2 量化方案**：定义 INT8 均匀量化公式 $q = \\text{round}(x / s + z)$，讨论对称 vs 非对称格式和 per-layer vs per-channel 粒度的权衡。
- **§3 校准方法**：介绍三种激活量化校准方法 —— min-max（朴素）、moving average min-max（带指数滑动平均）、直方图 + KL Divergence（TensorRT 使用的方案）。校准是 PTQ 的核心——用几百到几千张校准图片跑模型前向，收集激活统计量，据此确定 scale factor。
- **§4 量化训练**：QAT 的实现细节——在计算图中插入"模拟量化"操作（fake quantization nodes），前向模拟量化效果、反向用 STE 传播梯度。特别讨论了 batch normalization folding 的处理。
- **§5 实验结果**：在 MobileNet、ResNet 上验证方案，证明 per-channel 量化在 8-bit 下接近无损。
- **§6 部署考量**：INT8 推理在硬件上的实现策略。

### 4.2 核心概念

**Per-channel 量化。** 这是本白皮书最核心的贡献：

- **问题**：如果对所有权重通道使用同一个 scale factor（per-tensor），某些通道的量化误差会非常大，尤其是卷积网络的 depthwise 卷积。
- **方案**：为每个输出通道（或卷积核）分配独立的 scale factor：$\\mathbf{W}_{i,:} \\to s_i \\cdot \\mathbf{q}_{i,:}$。
- **代价**：per-channel 量化需要在矩阵乘法中做反量化，增加少量计算——但这在 INT8 推理中是可以接受的。对于 LLM 的线性层，per-channel（即 per-row）量化同样大幅提升了精度。
- **影响**：后续几乎所有的 LLM 量化方案（GPTQ、AWQ、LLM.int8()、SmoothQuant、QLoRA）都采用了某种形式的 per-channel 或 per-group 量化。

**校准的三种方法。** Krishnamoorthi 系统比较了三种激活校准策略，给出了实用的选择建议：

| 方法 | 策略 | 优点 | 缺点 |
|------|------|------|------|
| Min-Max | 以数据绝对范围为界 | 简单，无 clip error | outlier 敏感 |
| Moving Average Min-Max | EMA 平滑统计量 | 在线适用 | 需要多步校准 |
| KL Divergence | 最小化原始/量化分布差异 | 分布感知，最优 | 需建直方图 |

TensorRT 采用的 KL Divergence 校准方法正是来源于此。

**BN folding（批归一化折叠）。** 在推理时将 BN 参数折叠进卷积层的权重，避免量化时多一次 BN 操作——这是所有推理框架的标准预处理步骤。

### 4.3 对 LLM 量化的奠基意义

- **Per-channel 量化成为工业标准。** 这一方案直接影响了后续所有的 LLM 量化工作——从 LLM.int8() 的 vector-wise 量化到 GPTQ 的 per-group 量化，本质上都是 per-channel 思想的推广。
- **校准流程标准化。** 白皮书系统的校准描述直接为后来 LLM PTQ 的校准流程提供了模板（收集统计量 → 确定 scale → 量化权重 → 验证精度）。
- **QAT 的实现蓝图。** 模拟量化节点 + BN folding + STE 的标准组合成为后续 QAT 方案的基础。

> 阅读建议：重点读 §2-3 理解 per-channel 量化选择和校准方法论，这是理解后续所有 LLM 量化工作的起点。

## 5. Jacob et al. 2018 — TensorFlow Lite INT8 标准

### 5.1 论文结构

这篇 CVPR 2018 论文是 TensorFlow Lite INT8 推理的数学基础，核心贡献是**形式化了纯整数算术推理的完整公式**，并给出了可部署的 QAT 方案。

- **§2 量化方案**：定义 INT8 量化映射（affine mapping between real values and 8-bit integers），包括对称和非对称模式。
- **§3 纯整数算术矩阵乘法**：这是本文最核心的贡献——数学上证明，在 affinely quantized 的设置下，浮点矩阵乘法 $\\mathbf{Y} = \\mathbf{X} \\mathbf{W}$ 可以完全转化为整数算术：

$$\\mathbf{Y}_{i,k} = s_X s_W \\left( \\sum_j (\\mathbf{q}_{X})_{i,j} (\\mathbf{q}_{W})_{j,k} - z_W \\sum_j (\\mathbf{q}_{X})_{i,j} - z_X \\sum_j (\\mathbf{q}_{W})_{j,k} + J \\cdot z_X z_W \\right) + z_Y$$

这被称为 **integer-arithmetic-only inference**——推理时不需要任何浮点运算。

- **§4 量化感知训练（QAT）**：在训练图中插入模拟量化节点（fake quantization），前向模拟量化效果，反向使用 STE 传播梯度。训练结束时，模拟量化节点被替换为实际的量化操作。
- **§5 实验**：MobileNet on ImageNet, COCO object detection，验证 INT8 推理在精度上接近 FP32 基准。
- **§6 讨论**：量化部署的实际考量，包括 per-axis 权重放置和量化参数编码。

### 5.2 核心概念

**纯整数推理公式。** Jacob et al. 的核心数学贡献在于证明了以下等价性：

浮点 MatMul $\\mathbf{Y} = \\mathbf{X} \\mathbf{W}$ 可以精确等价地表示为：

1. **整数矩阵乘法** $\\sum_j \\mathbf{q}_X \\cdot \\mathbf{q}_W$（主要计算量——可以用 INT8 Tensor Core 加速）
2. **三项整数矫正项**（由 zero point 引入的额外项，可在离线时预计算或在线做 cheap 的 INT32 累加）
3. **反量化缩放** $s_X s_W$（最后乘一个浮点 scale，只在输出端做一次）

这个公式是 TensorFlow Lite 和所有基于 INT8 推理框架的数学基石。在实际实现中，累积通常在 INT32 中进行，最后需要做一次 `(int32_accum * scale) >> shift` 的 requantization。

**"Fake Quantization" 训练范式。** Jacob 的 QAT 方案是标准化的：

1. 在训练图中每个需要量化的张量前插入 `FakeQuant` 操作
2. 前向传播：`FakeQuant(x) = Dequantize(Quantize(x))`，即量化后立即反量化，模拟量化误差
3. 反向传播：STE 追过 Quantize 操作
4. 训练结束后移除 `FakeQuant`，替换为真正的量化/反量化操作

这个范式的关键是"在训练中看到量化后的世界，让模型学会鲁棒"。后来的 LSQ、PACT 等方法都是在此基础上的改进。

### 5.3 对 LLM 量化的奠基意义

- **W8A8 的数学基础。** Jacob 的纯整数公式为 LLM 的 W8A8 推理提供了严格的数学保证——只要权重和激活都是 INT8，推理就可以在 INT8 硬件上完整运行，不需要浮点运算。后来的 LLM.int8()、SmoothQuant 等 W8A8 方案都建立在此数学基础上。
- **QAT 范式的确立。** "假量化训练 + STE"的组合被所有后续 QAT 工作继承——从 BitNet 到 QLoRA 的量化梯度传播，核心机制都源自 Jacob 2018。
- **工业部署标准。** TensorFlow Lite 的 INT8 推理规范直接催生了 Android/iOS 端的量化推理生态，也为后来的 llama.cpp GGUF、TensorRT-LLM 等 LLM 推理框架的量化格式设计提供了设计参考。

> 阅读建议：重点精读 §3 的纯整数矩阵乘法推导——这是理解所有 INT8/INT4 推理的数学基础。理解了这个公式，后续所有量化工作的数学本质就清楚了。

## 6. 四篇综述的演化关系

### 6.1 时间线

```
2018 ─── Krishnamoorthi (Google whitepaper)
  │       ├─ Per-channel 量化方案
  │       ├─ 校准方法论 (min-max/EMA/KL)
  │       └─ QAT 实践 (fake quant + BN folding)
  │
2018 ─── Jacob et al. (TF Lite, CVPR)
  │       ├─ 纯整数推理的完整数学公式
  │       ├─ QAT 的标准范式确立
  │       └─ 工业部署验证 (MobileNet/COCO)
  │
2021 ─── Gholami et al. (学术综述)
  │       ├─ PTQ vs QAT 二分法系统化
  │       ├─ 量化误差的统一分析框架
  │       └─ 跨架构量化策略比较
  │
2021 ─── Nagel et al. (Qualcomm 白皮书)
  │       ├─ AdaRound (最小化输出重建误差)
  │       ├─ CLE → Bias Corr → AdaRound 流水线
  │       └─ 工业部署最佳实践
  │
  ▼
2022-2024 ─── LLM 量化爆发
          ├─ LLM.int8() (2022) — mixed-precision + outlier handling
          ├─ GPTQ (2023) — AdaRound 思想扩展至 LLM
          ├─ SmoothQuant (2023) — CLE 思想推广至 Transformer
          ├─ AWQ (2024) — 激活感知 per-channel 量化
          └─ QLoRA (2023) — NF4 + QAT-lite
```

### 6.2 思想传承关系

Krishnamoorthi 2018 和 Jacob et al. 2018 是"第一代"量化文献，分别解决了**工业标准**和**数学基础**两个核心问题。它们共享同一个时代背景（CNN 推理优化），但关注点互补——Krishnamoorthi 更关注"怎么做"（per-channel 方案、校准流程），Jacob 更关注"为什么成立"（纯整数推理的数学等价性）。

Gholami 2021 和 Nagel et al. 2021 是"第二代"综述，在前者基础上做了系统化提升。两者几乎同时发表（2021 年），但视角不同：

- Gholami 是**学术全景图**——以地毯式覆盖和系统化分类为目标，建立 PTQ/QAT 二分法
- Nagel 是**工业路线图**——以实际部署为目标，给出可操作的 PTQ 流水线和 QAT 配方

关键的思想传承链：

```
Krishnamoorthi 2018 (per-channel) ─┐
                                    ├─→ Gholami 2021 (学术全景)
Jacob et al. 2018 (INT8公式)  ─────┘
                                    │
Nagel 2021 (AdaRound + CLE) ────────┤
                                    │
        ┌───────────────────────────┘
        ▼
   LLM 量化 (2022-2024)
   ├─ GPTQ ── 继承 AdaRound 的 "输出重建误差最小化"
   ├─ SmoothQuant ── 继承 CLE 的 "跨层难度重分配"
   ├─ LLM.int8() ── 继承 per-channel + mixed-precision
   └─ QLoRA ── 继承 Jacob 的 QAT/STE 机制
```

### 6.3 四篇综述的互补性

| 知识缺口 | 哪篇填补 |
|----------|---------|
| 纯整数推理的数学严格性 | Jacob et al. 2018 §3 |
| Per-channel 量化的选择和代价 | Krishnamoorthi 2018 §2 |
| PTQ 方法的完整分类学 | Gholami 2021 §3 |
| PTQ 的工业级实践流水线 | Nagel et al. 2021 §4 |
| QAT 方法的完整分类学 | Gholami 2021 §4 |
| QAT 的标准训练范式和实现 | Jacob et al. 2018 §4 |
| 校准方法的理论比较 | Krishnamoorthi 2018 §3 + Gholami 2021 §2 |
| 跨层均衡 (CLE) 的数学推导 | Nagel et al. 2021 §4 |
| 量化误差 clip vs round 分析 | Gholami 2021 §2 |
| 特定架构的量化策略 | Gholami 2021 §5 |

## 7. 关键概念统一梳理

四篇综述中反复出现的核心概念，收录在此作为统一参考。

### 7.1 量化粒度

```
Per-tensor  → 整个 tensor 一个 scale factor
Per-channel → 每个输出通道一个 scale factor
Per-group   → 每组 N 个元素一个 scale factor（LLM 量化，如 group_size=128）
Per-element → 每个元素独立 scale（K-means / VQ，非常规场景）
```

Krishnamoorthi 2018 通过实验确立了 **per-channel** 的优越性。LLM 量化进一步推进到 **per-group**（GPTQ/AWQ 的 group_size=128），以在精度和存储开销之间取得平衡。

### 7.2 量化流程的标准化

PTQ 的标准流程在四篇综述中逐渐收敛为：

1. **收集校准统计量** → 用几百到几千个样本跑前向
2. **确定量化范围** → min-max / MSE / Percentile / KL
3. **可选纠错** → CLE（均衡跨层难度）/ Bias Correction（吸收均值偏移）/ AdaRound（自适应 rounding）
4. **量化权重** → 将 FP 权重转换为 INT 并存储 scale/zero point
5. **验证** → 用校准集或测试集测量精度损失

### 7.3 量化 vs 微调的路线选择

| 场景 | 推荐方案 | 参考综述 |
|------|---------|---------|
| 快速部署，可接受微小损失 | PTQ（校准 → 量化） | Gholami 2021 §3, Nagel 2021 §4 |
| 精度优先，有微调资源 | QAT（微调时模拟量化） | Gholami 2021 §4, Jacob 2018 §4 |
| LLM 量化 + 微调 | PTQ + LoRA 微调（QLoRA 范式） | 2023 年后的新范式 |
| 极限压缩（≤2-bit） | PTQ + 码本量化（如 AQLM, QuIP#） | 2024 年的新范式 |

## 8. 阅读建议与后续方向

### 8.1 阅读顺序建议

1. **先读 Jacob et al. 2018 §3**，建立纯整数推理的数学基础
2. **再读 Krishnamoorthi 2018 §2-3**，理解 per-channel 量化和校准
3. **然后读 Gholami 2021 §2-3**，获得 PTQ 全景图
4. **最后读 Nagel 2021 §4**，理解 AdaRound 和工业 PTQ 流水线
5. 如果关注 QAT，补读 Gholami 2021 §4 和 Jacob 2018 §4

### 8.2 从综述到 LLM 量化

读完这四篇综述后，进入 LLM 量化前沿的推荐路径：

- **GPTQ** (Frantar 2023) → AdaRound 思想在 LLM 上的极致演绎 → [[gptq]]
- **SmoothQuant** (Xiao 2023) → CLE 思想在 Transformer 上的推广 → [[smoothquant]]
- **LLM.int8()** (Dettmers 2022) → Per-channel + mixed-precision 处理 emergent features → [[llm-int8]]
- **QLoRA** (Dettmers 2023) → Jacob 的 QAT 机制 + NF4 格式创新 → [[qlora]]
- **AWQ** (Lin 2024) → Per-channel 粒度 + 激活感知 → [[awq]]

### 8.3 综述的时代局限

这四篇综述发表于 2018-2021 年，当时 LLM 尚未爆发。它们的某些结论在 LLM 时代需要修正：

- **Gholami 2021 认为 4-bit 以下不可行。** 但 GPTQ（2023）和 QuIP#（2024）证明 INT2/3 在 LLM 上也可以达到可接受的精度。
- **Nagel 2021 的 CLE 假设 ReLU。** 现代 LLM（LLaMA, Mistral）使用 GeLU/SiLU/SwiGLU，激活函数不再满足严格的线性缩放性质——SmoothQuant 通过迁移参数 α 解决了这个问题。
- **Krishnamoorthi 2018 的校准针对 CNN。** LLM 的 Transformer 层有更复杂的激活分布（outlier + 长尾），需要更大规模、更长序列的校准数据。
- **Jacob 2018 的 QAT 假设从头训练。** LLM 的参数量使得完整 QAT 不可行，推动了 QLoRA 等轻量 QAT 方案的发展。

## 9. 后续关联页面

- 量化数学基础 → [[quantization-math-foundations]] — 均匀量化公式、STE、VQ、信息论
- 神经网络量化基础 → [[neural-network-quantization-foundations]] — 权重 vs 激活、校准、Outlier 成因
- GPTQ → [[gptq]] — 二阶 Hessian 误差补偿，AdaRound 思想在 LLM 的极致演绎
- AWQ → [[awq]] — 激活感知 per-channel 量化
- LLM.int8() → [[llm-int8]] — 混合精度分解 + emergent features
- SmoothQuant → [[smoothquant]] — CLE 思想的 Transformer 推广
- QLoRA → [[qlora]] — NF4 格式 + STE 微调
- 量化论文候选清单 → [[quantization-paper-candidates]]
