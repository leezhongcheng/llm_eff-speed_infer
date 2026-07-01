---
title: "GPTQ: Accurate Post-Training Quantization for GPT"
arxiv_id: "2210.17323"
authors: "Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh"
year: 2022
citations: 2193
type: concept
tags: [quantization, ptq, weight-only, int4, gptq, per-group]
priority: 1
sources:
  - "Frantar et al. (2023) — GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers — ICLR 2023 (arXiv:2210.17323)"
confidence: high
---

# GPTQ: 基于二阶信息的逐层权重量化

## 核心思想

GPTQ (Generative Pre-trained Transformer Quantization) 是一种 **one-shot 训练后量化 (PTQ)** 方法，能在约 4 GPU 小时内将 175B 参数模型量化到 3-4 bit，精度损失可忽略。其核心创新是将 **Optimal Brain Surgeon (OBS)** 的二阶剪枝框架推广到量化场景，通过逐列量化 + Hessian 误差补偿，在大规模模型上首次实现低于 8-bit 的 PTQ。

关键洞察：量化某一行权重后，利用 **输入激活的二阶信息 (Hessian = 2XX^T)** 更新剩余行的权重，补偿已量化行引入的输出误差。这使得误差不会逐列累积。

## 技术方案

### 1. 问题形式化

逐层量化优化目标：最小化量化前后该层的**输出误差**（而非权重误差）：

$$\arg\min_{\hat{W}} \|WX - \hat{W}X\|_2^2$$

其中 $W \in \mathbb{R}^{d_{out} \times d_{in}}$ 是全精度权重，$X \in \mathbb{R}^{d_{in} \times N}$ 是校准数据的输入激活。

### 2. OBQ 框架推广

**Step 1 — 逐列量化：** 按 Hessian 对角线 $H_{ii}^{-1}$ 从大到小的顺序量化权重列。每量化一列 $w_q$：

$$w_q = \text{quant}(w) = \Delta \cdot \text{clamp}\left(\text{round}\left(\frac{w}{\Delta}\right) + z, 0, 2^b - 1\right) - z$$

**Step 2 — 误差补偿：** 量化第 $q$ 列后，用 Hessian 逆矩阵更新剩余未量化的权重：

$$\delta_q = \frac{w_q - \text{quant}(w_q)}{[H^{-1}]_{qq}}, \quad W_{:, q+1:} \leftarrow W_{:, q+1:} - \delta_q \cdot H^{-1}_{q, q+1:}$$

**Step 3 — Cholesky 预处理：** 由于 Hessian 矩阵 $H = 2XX^T$ 的半正定性，使用 Cholesky 分解 $H^{-1} = LL^T$ 高效计算逆矩阵。

### 3. 规模化关键优化

| 优化 | 说明 |
|------|------|
| **批量更新 (Lazy Batch Updates)** | 一次处理 $B=128$ 列，批量应用误差补偿，GPU 利用率高 |
| **Cholesky 重组** | 列被量化后从 Hessian 中移除并重组 Cholesky 因子 |
| **分组量化 (Group-wise)** | 权重矩阵按 group_size=128 分组，每组独立 scale/zero-point |

### 4. 与 OBQ 的关键区别

- OBQ: 逐权重量化 + 全矩阵 Hessian — 时间复杂度 $O(d_{row} \cdot d_{col}^3)$，不可规模化
- GPTQ: 逐列量化 + 批量更新 + Cholesky — 时间复杂度 $O(\max\{d_{row} \cdot d_{col}^2, B \cdot d_{col}^3\})$

## 关键结果

### 精度（Perplexity on WikiText2）

| 模型 | FP16 | GPTQ 4-bit | GPTQ 3-bit | RTN 3-bit |
|------|------|-----------|-----------|----------|
| OPT-175B | 8.34 | 8.37 | 8.68 | 7.3e3 (崩溃) |
| BLOOM-176B | 8.11 | 8.21 | 8.64 | 571 |
| OPT-66B | 9.34 | 9.49 | 10.27 | 1.2e5 |

GPTQ 3-bit + group_size=128 可将 OPT-175B 压缩到精度损失仅 0.11 perplexity。

### 推理加速

| GPU | FP16 延迟 | 3-bit 延迟 | 加速比 | GPU 数量减少 |
|-----|----------|-----------|--------|-------------|
| A100 | 230ms/tok | 71ms/tok | **3.25×** | 5→1 |
| A6000 | 589ms/tok | 130ms/tok | **4.5×** | 8→2 |

加速来自自定义 kernel：权重动态反量化 + FP16 向量乘，减少显存带宽瓶颈。

## 与其他方法的对比

| 方法 | 类型 | 最大模型 | 精度 | 量化位宽 |
|------|------|---------|------|---------|
| ZeroQuant | PTQ + KD | 1.3B | 好 | INT8 |
| LLM.int8() | 混合精度 PTQ | 175B | 无损 | INT8 |
| **GPTQ** | **二阶 PTQ** | **175B** | **极小损失** | **INT3/4** |
| AWQ | 激活感知 PTQ | 70B+ | 优 | INT4 |

GPTQ 是首个在 175B 模型上实现 <8-bit 精度保持的 PTQ 方法。相比 LLM.int8()（仅 INT8），GPTQ 进一步压缩 2-2.7×；相比 ZeroQuant（仅 1.3B）， GPTQ 的规模化能力领先两个数量级。

## 局限性

1. **仅权重量化**：不支持激活量化，矩阵乘法仍为混合精度 (FP16×INT)，缺少硬件原生支持
2. **校准数据依赖**：质量取决于校准数据分布的代表性（论文使用 128 个 2048-token 样本）
3. **不适用于训练**：仅推理场景，无法用于 QAT 或微调
4. **实现复杂**：自定义 CUDA kernel 依赖，非通用方案

## 在前沿方法中的应用

- AWQ 在 GPTQ 基础上增加激活感知的 per-channel 缩放
- QLoRA 使用 GPTQ 的量化框架作为基础，增加 NF4 格式
- QuIP# 将二阶误差补偿推广到非相干处理 (incoherence processing)
- 几乎所有工业推理框架 (vLLM, TGI, TensorRT-LLM) 都实现了 GPTQ 格式支持

## 参见

- [[quantization-math-foundations]] — 量化误差分析与 STE
- [[neural-network-quantization-foundations]] — 逐层贪心策略的数学动机
- [[AWQ]] — 激活感知的改进方案
