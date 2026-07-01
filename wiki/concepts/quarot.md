---
title: "QuaRot: 基于旋转变换的离群值无感 4-bit 端到端量化"
arxiv_id: "2404.00456"
authors: "Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, James Hensman"
year: 2024
citations: ~100
type: concept
tags: [quantization, w4a4, rotation, hadamard, outlier-free, end-to-end, kv-cache]
priority: 2
sources:
  - "Ashkboos et al. (2024) — QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs — arXiv:2404.00456"
confidence: high
---

# QuaRot: 基于旋转变换的 4-bit 端到端量化

## 核心思想

QuaRot (**Qua**ntization based on **Rot**ations) 是首个实现 LLM **端到端全 4-bit 量化**（包括所有权重、激活和 KV cache）的 PTQ 方案。其核心洞察是：LLM 激活中存在的 **离群值 (outliers)** 是低位宽量化的最大障碍，而通过在模型内部插入**正交旋转矩阵**（随机 Hadamard 变换），可以消除离群值分布且**不改变模型输出**（计算不变性，computational invariance），从而使 4-bit 量化成为可能。

传统方法（如 [[LLM.int8()]]、[[SmoothQuant]]）需要将离群值通道保留为高精度（FP16），而 QuaRot 彻底消除了这一需求——所有矩阵乘法都在 4-bit 下执行，没有任何通道被"特殊照顾"。

## 技术方案

### 1. 问题：LLM 中的离群值

LLM 的激活存在严重的离群值现象：少数通道的幅值比其他通道大 10-100 倍。这对量化来说是致命的——为了覆盖离群值，量化步长 $\Delta$ 必须很大，导致绝大多数正常值量化为零。

### 2. 核心方法：计算不变的旋转变换

在模型的计算图中插入成对的旋转矩阵 $R$ 和 $R^T$（其中 $R^T R = I$）：

$$Y = W X = (W R^T)(R X) = \tilde{W} \tilde{X}$$

关键性质：$R$ 是正交矩阵，$R^T R = I$，所以 **模型输出不变**。但通过选择合适的 $R$，可以将离群值"涂抹"到所有通道上，使每个通道的幅值均匀化。

### 3. 旋转矩阵的选择：随机 Hadamard 变换

QuaRot 使用 **随机 Hadamard 变换 (Random Hadamard Transform, RHT)**：

$$R = \frac{1}{\sqrt{d}} H_{\text{Had}} \cdot \text{diag}(S)$$

其中 $H_{\text{Had}}$ 是 $d \times d$ 的 Walsh-Hadamard 矩阵（$d$ 为 2 的幂，不够则补零 padding），$S \in \{-1, +1\}^d$ 是随机符号向量。Hadamard 变换可通过 Fast Walsh-Hadamard Transform (FWHT) 在 $O(d \log d)$ 计算，非常高效。

**为什么 Hadamard 有效？** Hadamard 矩阵的元素全是 $\pm 1/\sqrt{d}$，与任意向量相乘后，离群值被"扩散"到所有输出维度，每个维度的幅值近似均匀，极大降低了最大值/平均值之比。

### 4. 旋转变换的插入位置

QuaRot 在模型的以下关键位置插入旋转：

| 组件 | 旋转方式 | 数学表述 |
|------|---------|---------|
| **残差连接 (Residual)** | 在残差流的首尾插入旋转，使得整个残差流处于旋转空间中 | $\tilde{x} = R x$ |
| **注意力机制** | 对 Q/K/V 投影前的输入旋转，对输出投影也适配 | $\tilde{Q} = (W_Q R^T)(R x) = \tilde{W}_Q \tilde{x}$ |
| **FFN 激活函数** | 对 SiLU/GELU 等非线性激活函数前后做旋转+在线反旋转 | $x_{\text{out}} = R^T \sigma(R x_{\text{in}})$ |
| **KV Cache** | 对存储的 Key 和 Value 做旋转，使 KV cache 也处于旋转空间 | $\tilde{K} = R K, \; \tilde{V} = R V$ |

对于非线性激活函数（如 SiLU），不能简单地将旋转"穿过"函数。QuaRot 采用 **在线旋转 (online rotation)**：在激活函数前应用 $R$，激活函数后立即应用 $R^T$ 恢复。这引入了少量额外计算，但由于 FWHT 的 $O(d \log d)$ 复杂度远低于矩阵乘法 $O(d^2)$，开销极小。

### 5. 量化方案

旋转完成后，对所有组件使用简单的 **非对称均匀量化 (asymmetric uniform quantization)**：

$$W_{\text{int}} = \text{round}\left(\frac{W - z_W}{s_W}\right), \quad X_{\text{int}} = \text{round}\left(\frac{X - z_X}{s_X}\right)$$

- **权重**：per-group 量化（group_size=128），非对称 INT4
- **激活**：per-token 量化，非对称 INT4
- **KV Cache**：per-token 量化，INT4（仅 Key 和 Value）

QuaRot 可在 **无校准数据** 的情况下做 6-bit/8-bit round-to-nearest 无损量化；对 4-bit 仅需少量校准数据微调 scale/zero-point（~128 个样本）。

### 6. 与其他方法的关键区别

| 方法 | 权重量化 | 激活量化 | KV Cache | 特殊通道处理 |
|------|---------|---------|---------|------------|
| [[LLM.int8()]] | INT8 | 无 | 无 | 离群值通道保持 FP16 |
| [[SmoothQuant]] | INT8 | INT8 | 无 | 无需，但仅 INT8 |
| [[GPTQ]] | INT3/4 | 无 | 无 | 无 |
| [[AWQ]] | INT4 | 无 | 无 | 无 |
| **QuaRot** | **INT4** | **INT4** | **INT4** | **无（真正端到端）** |

## 关键结果

### 困惑度 (Perplexity on WikiText-2)

| 模型 | FP16 | QuaRot 4-bit | 损失 |
|------|------|-------------|------|
| LLaMA2-7B | 5.47 | 5.84 | +0.37 |
| LLaMA2-13B | 4.88 | 5.18 | +0.30 |
| LLaMA2-70B | 3.32 | 3.79 | **+0.47** |
| Llama-3-8B | 6.14 | 7.18 | +1.04 |

### 零样本任务性能 (Zero-shot, LLaMA2-70B)

| 任务 | FP16 精度 | QuaRot 4-bit 精度 | 保留率 |
|------|----------|------------------|--------|
| ARC-e | 82.1% | 81.7% | ~99% |
| ARC-c | 54.3% | 53.2% | ~98% |
| BoolQ | 85.1% | 84.2% | ~99% |
| PIQA | 82.3% | 81.7% | ~99% |
| HellaSwag | 66.1% | 64.7% | ~98% |

**平均零样本性能保留率 > 99%。**

### 离群值消除效果

旋转前，LLaMA2-7B 残差流中最大激活值 $> 100\times$ 中位数；旋转后，最大值/中位数之比降至 $< 5\times$，使得均匀 INT4 量化可行。

### 推理效率

- **内存**：LLaMA2-70B 从 140GB (FP16) → ~35GB (W4A4)
- **计算**：所有矩阵乘法在 INT4 精度下完成，理论加速 4× vs FP16，2× vs W8A8
- **KV Cache**：INT4 KV cache → 4× 压缩，在长上下文场景下显著节省显存

## 与其他方法的对比

| 方法 | 类型 | 权重 | 激活 | KV Cache | 位宽 | 最大模型 | 校准数据 |
|------|------|------|------|---------|------|---------|---------|
| [[LLM.int8()]] | 混合精度 PTQ | INT8 | FP16 | FP16 | W8A16 | 175B | 无 |
| [[SmoothQuant]] | PTQ | INT8 | INT8 | 未量化 | W8A8 | 176B | 少量 |
| [[GPTQ]] | 二阶 PTQ | INT3/4 | FP16 | FP16 | W3/4A16 | 175B | 128 样本 |
| [[AWQ]] | 激活感知 PTQ | INT4 | FP16 | FP16 | W4A16 | 70B | 少量 |
| **QuaRot** | **旋转 + PTQ** | **INT4** | **INT4** | **INT4** | **W4A4** | **70B** | **4-bit 需少量** |

QuaRot 是首个实现 W4A4 + KV4 全栈 4-bit 量化的方案，且无需维护高精度通道。

## 局限性

1. **维度对齐约束**：随机 Hadamard 变换要求维度为 2 的幂（或做 padding），对非标准模型架构需要适配
2. **在线旋转开销**：激活函数处需要额外的 FWHT 计算（$O(d \log d)$），虽然开销小但对小模型可能相对明显
3. **校准数据依赖（4-bit）**：6/8-bit 可无校准，但 4-bit 仍需少量校准数据微调 scale/zero-point
4. **仅推理场景**：面向 PTQ 推理，不涉及训练或 QAT
5. **实现复杂度**：需要在推理框架中实现 FWHT kernel 和旋转插入逻辑，工程集成门槛高于纯权重量化方案
6. **旋转变换对特定任务的敏感度**：极少数任务（如数学推理）可能有稍大的精度损失

## 在前沿方法中的应用

- 开创了通过"计算不变变换"消除离群值的新范式，影响了后续 [[QuIP]]、QuIP# 等方法
- SpinQuant (Meta, 2024) 在此基础上引入可学习的旋转矩阵（Cayley 优化）
- 为 W4A4 推理芯片和专用硬件提供了算法基础
- 在 Llama.cpp 等推理框架中已有社区实现

## 参见

- [[quantization-math-foundations]] — 量化误差分析与基础概念
- [[neural-network-quantization-foundations]] — 逐层量化的数学原理
- [[SmoothQuant]] — 另一种解决激活离群值问题的方法（per-channel scaling）
- [[AWQ]] — 激活感知的权重量化方案
- [[GPTQ]] — 二阶误差补偿的权重量化方案
- [[LLM.int8()]] — 混合精度离群值处理的先驱工作
