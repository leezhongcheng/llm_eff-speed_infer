---
title: "OmniQuant: 全方向校准量化"
arxiv_id: "2308.13137"
authors: "Wenqi Shao, Mengzhao Chen, Zhaoyang Zhang, Peng Xu, Lirui Zhao, Zhiqian Li, Kaipeng Zhang, Peng Gao, Yu Qiao, Ping Luo"
year: 2023
citations: 250
type: concept
tags: [quantization, ptq, weight-activation, learnable-clipping, equivalent-transformation, w4a4, w3a16, w2a16]
priority: 2
sources:
  - "Shao et al. (2023) — OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models — ICLR 2024 (arXiv:2308.13137)"
confidence: high
---

# OmniQuant: 全方向可微分量化参数优化

## 核心思想

OmniQuant 提出了一种 **全方向校准 (Omnidirectionally Calibrated)** 的量化框架，通过两个可微分组件——**可学习权重裁剪 (Learnable Weight Clipping, LWC)** 和 **可学习等价变换 (Learnable Equivalent Transformation, LET)**——在保持 PTQ 计算效率的前提下，同时支持 **仅权重量化 (W-only)** 和 **权重-激活量化 (W4A4, W6A6 等)**，覆盖 W2A16 到 W6A6 的全方位量化配置。

关键洞察：现有 PTQ 方法的量化参数（clipping threshold, scaling factor 等）多为手工设定（如 AWQ 的 grid search, SmoothQuant 的 migration strength），这导致：

1. **无法全局最优**：不同层的量化参数独立手调，无法联合优化
2. **不支持极端低位宽**：手工参数在 2-3 bit 时精度崩塌
3. **方法不通用**：每种量化配置 (W4A16 vs W4A4) 需要不同的手工参数策略

OmniQuant 通过在 **block-wise 可微框架** 中联合优化所有量化参数，解决了上述三个问题。

## 技术方案

### 1. 可学习权重裁剪 (LWC)

传统权重裁剪使用硬阈值：$\hat{W} = \text{clamp}(W, -\alpha, \alpha)$，其中 $\alpha$ 通过 grid search 或 min-max 确定。

LWC 引入**可学习的裁剪强度**，通过 sigmoid 门控平滑地调节裁剪范围：

$$\hat{W} = \text{clamp}\left(W, -\gamma \cdot \text{std}(W), \gamma \cdot \text{std}(W)\right)$$

$$\gamma = \gamma_{\text{init}} \cdot \sigma(\theta_\gamma)$$

其中 $\theta_\gamma$ 是可学习参数，$\sigma$ 是 sigmoid 函数，$\gamma_{\text{init}}$ 是初始裁剪系数。

**量化公式**：

$$\tilde{W} = s_w \cdot \text{clamp}\left(\text{round}\left(\frac{\hat{W}}{s_w}\right), q_{\min}, q_{\max}\right)$$

$$s_w = \frac{\max(|\hat{W}|)}{2^{b-1} - 1}$$

### 2. 可学习等价变换 (LET)

借鉴 SmoothQuant 的核心思路——通过数学等价变换将量化难度从激活迁移到权重，但将变换参数变为**可微优化变量**而非手工设定。

**平滑变换**：对每个 attention/FFN 层的权重矩阵对 $(W_1, W_2)$，引入平滑因子 $\mathbf{s}$：

$$Y = X W_1 W_2 = (X \cdot \text{diag}(\mathbf{s})) \cdot (\text{diag}(\mathbf{s})^{-1} \cdot W_1) \cdot W_2$$

等价地：$\tilde{W}_1 = \text{diag}(\mathbf{s})^{-1} W_1$，$\tilde{X} = X \cdot \text{diag}(\mathbf{s})$

**优化目标**：寻找 $\mathbf{s}$ 使得 $\tilde{X}$ 和 $\tilde{W}_1$ 的量化难度同时最小化：

$$\mathcal{L}_{\text{LET}}(\mathbf{s}) = \lambda_X \cdot \text{QuantError}(\tilde{X}) + \lambda_{W_1} \cdot \text{QuantError}(\tilde{W}_1)$$

其中 $\text{QuantError}(T) = \|T - \text{quant}(T)\|_2^2 / \|T\|_2^2$ 是量化误差的归一化度量。

### 3. Block-wise 可微优化

将整个 Transformer block 的量化参数（LWC 的 $\gamma$ 和 LET 的 $\mathbf{s}$）放入一个统一的优化框架：

$$\min_{\{\gamma_\ell, \mathbf{s}_\ell\}} \sum_{\ell \in \text{block}} \|\text{Block}_\ell(X_\ell; \tilde{W}_\ell) - \text{Block}_\ell(X_\ell; W_\ell)\|_2^2$$

**关键特性**：
- **STE (Straight-Through Estimator)** 通过四舍五入的反向传播：$\frac{\partial \text{round}(x)}{\partial x} \approx 1$
- **校准数据**：仅需 128 个样本（256 token 每个），与 GPTQ 相当
- **优化时间**：LLaMA-2 7B 模型约 1 小时（单 A100），70B 模型约 16 小时

### 4. 量化配置的统一性

OmniQuant 的关键优势是**同一框架适配所有量化配置**：

| 配置 | LWC 权重裁剪 | LET 等价变换 | 说明 |
|------|------------|------------|------|
| W2A16 | ✓ 优化 2-bit 裁剪 | — | 仅权重极低位宽，激活不量化 |
| W3A16 | ✓ 优化 3-bit 裁剪 | — | |
| W4A16 | ✓ 优化 4-bit 裁剪 | — | 与 GPTQ/AWQ 对标 |
| W6A6 | ✓ | ✓ 平衡 W/A 量化误差 | 权重+激活对称低位宽 |
| W4A4 | ✓ | ✓ 关键作用 | 激活 4-bit 精度要求高，LET 大幅降低激活量化误差 |

### 5. 与手工方法的对比

| 维度 | SmoothQuant / AWQ | OmniQuant |
|------|------------------|-----------|
| 量化参数确定 | 手工 grid search / 启发式公式 | **可微优化（梯度下降）** |
| 跨层一致性 | 每层独立，无法联合最优 | **Block-wise 联合优化** |
| 配置通用性 | 每种配置需重新设计策略 | **同一框架全覆盖** |
| 极致低位宽 (2-3 bit) | 精度严重退化 | **可学习裁剪显著改善** |

## 关键结果

### 仅权重量化（Perplexity on WikiText2，LLaMA 模型族）

| 模型 | 配置 | FP16 PPL | GPTQ PPL | AWQ PPL | OmniQuant PPL |
|------|------|----------|----------|---------|---------------|
| LLaMA-7B | W2A16 | 5.68 | 44.0 | 1.7e3 | **10.9** |
| LLaMA-7B | W3A16 | 5.68 | 6.55 | 6.69 | **6.15** |
| LLaMA-7B | W4A16 | 5.68 | 5.85 | 5.78 | **5.77** |
| LLaMA-13B | W2A16 | 5.09 | 18.8 | 1.3e3 | **6.98** |
| LLaMA-13B | W3A16 | 5.09 | 5.48 | 5.45 | **5.31** |
| LLaMA-13B | W4A16 | 5.09 | 5.18 | 5.15 | **5.14** |

### 权重+激活量化（Perplexity on WikiText2，LLaMA 模型族）

| 模型 | 配置 | FP16 PPL | SmoothQuant PPL | OmniQuant PPL |
|------|------|----------|-----------------|---------------|
| LLaMA-7B | W6A6 | 5.68 | 5.94 | **5.80** |
| LLaMA-7B | W4A4 | 5.68 | 8.86 | **6.35** |
| LLaMA-13B | W6A6 | 5.09 | 5.28 | **5.18** |
| LLaMA-13B | W4A4 | 5.09 | 7.92 | **5.44** |

W4A4 是 OmniQuant 相比竞品优势最大的场景——SmoothQuant 在 W4A4 下损失 ~3 PPL，而 OmniQuant 仅损失 ~0.7 PPL。

### 推理加速（实测）

| 硬件 | 模型 | 配置 | 加速比 | 显存压缩 |
|------|------|------|--------|---------|
| A100 | LLaMA-7B | W4A16 | 1.4× | 4.0× |
| A100 | LLaMA-7B | W4A4 | 2.1× | 6.0× |
| 4090 | LLaMA-7B | W4A4 | 2.5× | 5.5× |

W4A4 由于激活也量化，可以利用 INT4×INT4 硬件指令（通过 TensorRT-LLM / MLC-LLM 后端），实现近 2-2.5 倍端到端加速。

## 与其他方法的对比

| 方法 | 量化对象 | 量化参数学习 | 最低位宽 (W) | W4A4 支持 | 框架通用性 |
|------|---------|------------|-------------|----------|-----------|
| GPTQ | 权重 | 无（手动） | 3-bit | 否 | W-only |
| AWQ | 权重 | 手工 search | 4-bit | 否 | W-only |
| SmoothQuant | W8A8 | 手工强度 | 8-bit | 否 | W8A8 专用 |
| **OmniQuant** | **权重+激活** | **可微优化** | **2-bit (W)** | **是** | **全配置** |
| QuaRot | W4A4 | 无（固定旋转） | 4-bit | 是 | W4A4 专用 |

OmniQuant 的 **全方位通用性** 是其核心卖点：从 W2A16 极端权重量化到 W4A4 全量化，所有配置共享同一套可微分框架，无需为每种配置反复设计手工量化策略。

## 局限性

1. **优化时间**：虽然比 QAT 快得多，但 1-16 小时的 block-wise 优化仍比 GPTQ/AWQ 的几分钟要长，对快速迭代不友好
2. **校准数据依赖**：可微优化效果依赖校准数据的分布；不同领域的校准数据可能导致不同的量化精度
3. **STE 近似误差**：round 函数的 STE 梯度近似在高位宽 (≥4 bit) 下表现良好，但在 2-bit 极端压缩下可能引入额外的优化误差
4. **LET 的注意力层适配**：LET 在 FFN 层（两个连续的线性投影之间）效果最好，在 Attention 的 Q/K/V/O 投影中需更精细的变换设计
5. **硬件支持滞后**：W4A4 推理需要硬件/框架原生支持 INT4 矩阵乘法（当前主流 GPU 仅在 INT8 tensor core 有原生支持，INT4 需 on-the-fly 转换或仿真）

## 在前沿方法中的应用

- LET 的可学习等价变换从 SmoothQuant 的启发式设计发展为可微优化，影响了后续的可学习迁移量化方法
- LWC 的可学习裁剪被量化为通用量化框架（如 QuaRot、SpinQuant）中的标准组件
- 全配置支持的思路使得 OmniQuant 成为量化研究中的 "Swiss army knife"——很多论文以 OmniQuant 为多配置对比基线

## 参见

- [[gptq]] — 权重量化基础，OmniQuant 在 W-only 模式下的精度对比对象
- [[awq]] — 激活感知权重量化，手工量化参数的代表
- [[smoothquant]] — 等价变换的先驱，LET 的思想来源
- [[quantization-math-foundations]] — STE 与可微量化的理论基础
- [[neural-network-quantization-foundations]] — 逐层量化误差的数学分析
