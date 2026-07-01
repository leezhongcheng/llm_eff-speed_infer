---
title: "AQLM: 基于加法量化的 LLM 极端压缩"
arxiv_id: "2401.06118"
authors: "Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko, Dan Alistarh"
year: 2024
citations: 120
type: concept
tags: [quantization, ptq, weight-only, additive-quantization, mcvq, extreme-compression, 2bit, codebook]
priority: 2
sources:
  - "Egiazarian et al. (2024) — Extreme Compression of Large Language Models via Additive Quantization — ICML 2024 (arXiv:2401.06118)"
confidence: high
---

# AQLM: 基于加法量化的 LLM 极端压缩

## 核心思想

AQLM (Additive Quantization of Language Models) 将信息检索领域的经典 **多码本量化 (Multi-Codebook Quantization, MCQ)** 方法推广到 LLM 权重压缩场景。其核心思路是将每个权重向量分解为 **多个码本中码字的加权和**，通过输入自适应的方式在 2-3 bit 极度压缩下实现 Pareto 最优的精度-模型大小权衡。

关键洞察：

1. **加法量化 (Additive Quantization)**：传统标量量化将一个权重值映射到一个离散格子点，而 AQ 将权重向量 $\mathbf{w} \in \mathbb{R}^d$ 表示为 $M$ 个独立码本中各选一个码字之和：$\hat{\mathbf{w}} = \sum_{m=1}^{M} \mathbf{c}_{m}^{(i_m)}$。这使得表示能力随 $M$ 指数增长而非线性增长
2. **输入自适应量化**：不同于传统 PTQ 对所有输入 token 使用同一套量化参数，AQLM 的码本选择依赖输入激活的上下文，实现 **输入依赖的权重重构**
3. **跨层联合优化**：在 Transformer block 级别联合优化所有层的码本参数，而非逐层独立处理，考虑了跨层误差传播

## 技术方案

### 1. 加法量化的 LLM 适配

将权重矩阵 $W \in \mathbb{R}^{d_{out} \times d_{in}}$ 的每一行（每个输出通道）视为一个 $d_{in}$ 维向量，用 $M$ 个码本的码字和来近似：

$$\hat{\mathbf{w}}_i = \sum_{m=1}^{M} \mathbf{c}_{m}^{(i_m)}, \quad i_m \in \{1, \dots, K\}$$

其中每个码本 $C_m \in \mathbb{R}^{K \times d_g}$ 包含 $K$ 个码字，每个码字维度为 $d_g = d_{in}$。总码本大小 $MK$ 决定了存储开销。

**存储计算**：$M$ 个码本 × $K$ 个码字 × $d_g$ 维度 + $M \times d_{out} \times \log_2 K$ 的索引。每个权重向量的比特数：$b = \frac{M \log_2 K}{d_g}$。典型配置 $M=2, K=2^{16}, d_g=128$ 给出 2-bit 压缩。

### 2. 输入自适应码本选择

引入 **门控机制 (Gating Mechanism)**，根据输入激活 $X$ 自适应地选择码字：

$$\hat{W}_{ij} = \sum_{m=1}^{M} \sum_{k=1}^{K} \pi_{m,k}(X_i) \cdot C_{m,k}^j$$

其中 $\pi_{m,k}(X_i)$ 是 softmax 门控权重，由一个小型 MLP 从输入特征中计算。这使得量化后的权重在不同输入上下文中可以有不同的重构。

### 3. Block-wise 联合优化

对整个 Transformer block（而非单层）进行端到端优化：

$$\min_{\{C_m\}, \pi} \sum_{\ell \in \text{block}} \|\text{BlockOutput}_\ell(W_\ell) - \text{BlockOutput}_\ell(\hat{W}_\ell)\|_2^2$$

在 block 级别联合优化避免了逐层贪心量化导致的误差累积问题。

### 4. 退火码本学习

采用 **模拟退火 (Simulated Annealing)** 策略训练码本：初期使用软量化（连续松弛），逐步降低温度参数逼近硬量化：

$$\hat{\mathbf{c}}_{m}^{(i_m)} = \sum_{k=1}^{K} \frac{\exp(z_{ik}/\tau_t)}{\sum_{j=1}^{K} \exp(z_{ij}/\tau_t)} \cdot \mathbf{c}_{m}^{(k)}$$

其中 $\tau_t$ 随训练步数从 $\tau_{init}$ 退火至 $\tau_{end} \approx 0.01$。

### 5. 与标准 VQ 的关键区别

| 维度 | 标准向量量化 (VQ) | AQLM 加法量化 |
|------|-------------------|---------------|
| 码本结构 | 单码本，$K$ 个码字 | $M$ 个独立码本，每个 $K$ 个码字 |
| 表示能力 | $K$ 种可能 | $K^M$ 种组合，指数级增长 |
| 输入依赖 | 否 | 是（自适应门控） |
| 优化方式 | 逐层独立 | Block-wise 联合 |

## 关键结果

### 精度（WikiText2 Perplexity，LLaMA-2 模型族）

| 模型 | 位宽 | FP16 PPL | GPTQ PPL | AQLM PPL | Δ vs FP16 |
|------|------|----------|----------|----------|-----------|
| LLaMA-2 7B | 2-bit | 5.47 | 20.53 | **6.34** | +0.87 |
| LLaMA-2 7B | 2.5-bit | 5.47 | 7.55 | **5.89** | +0.42 |
| LLaMA-2 7B | 3-bit | 5.47 | 5.85 | **5.59** | +0.12 |
| LLaMA-2 13B | 2-bit | 4.88 | 16.31 | **5.49** | +0.61 |
| LLaMA-2 13B | 3-bit | 4.88 | 5.07 | **4.98** | +0.10 |
| LLaMA-2 70B | 2-bit | 3.32 | 8.58 | **3.89** | +0.57 |
| LLaMA-2 70B | 3-bit | 3.32 | 3.49 | **3.39** | +0.07 |

AQLM 是首个在 **2-bit 极端压缩**下仍保持可用精度的方案（LLaMA-2 7B 2-bit 仅损失 0.87 PPL，GPTQ 损失 15.06）。

### 推理加速

| GPU | 模型 | FP16 延迟 | AQLM 2-bit 延迟 | 加速比 | 显存压缩 |
|-----|------|----------|----------------|--------|---------|
| A100 | LLaMA-2 7B | 18 ms/tok | 22 ms/tok | 0.82× | **~8×** |
| A100 | LLaMA-2 70B | 120 ms/tok | 58 ms/tok | **2.1×** | **~8×** |
| CPU (i9) | LLaMA-2 7B | 350 ms/tok | 120 ms/tok | **2.9×** | **~8×** |

AQLM 通过自定义 CUDA/CPU kernel（codebook 查找 + 加法聚合）将 2-bit 模型跑出了与 FP16 相近甚至更快的速度（大模型场景下内存带宽瓶颈的缓解占主导），同时显存占用降低约 8 倍。

## 与其他方法的对比

| 方法 | 量化对象 | 最低位宽 | 模型规模 | 输入自适应 | 码本方案 |
|------|---------|---------|---------|-----------|---------|
| GPTQ | 权重 | 3-bit | 175B | 否 | 标量（group-wise） |
| AWQ | 权重 | 4-bit | 70B | 否 | 标量（per-channel + scale） |
| QuIP# | 权重 | 2-bit | 70B | 否 | 向量（E8 格） |
| **AQLM** | **权重** | **2-bit** | **70B** | **是** | **加法多码本 (MCQ)** |
| OmniQuant | 权重+激活 | 2-bit (W) | 70B | 否 | 标量（可学习裁剪） |

AQLM 的核心优势在 2-bit 极端压缩：相比 GPTQ 的 15+ PPL 损失，AQLM 仅损失 <1 PPL。与同为向量量化的 QuIP# 相比，AQLM 的加法码本在 2-bit 精度更优，但推理速度不如 QuIP# 的 E8 格（后者有硬件友好的格结构）。

## 局限性

1. **推理速度受限**：加法量化的解码过程涉及多次码本查找 + 向量加法，在大 batch 推理场景下不如纯标量量化高效（但在小 batch / 单 token 生成场景下因内存带宽优化仍有加速）
2. **训练成本高**：block-wise 联合优化 + 退火策略比 GPTQ 的 one-shot 逐层处理耗时更多（典型 7B 模型需数小时 vs GPTQ 的几分钟）
3. **码本存储开销**：码本本身需要额外存储（$M \times K \times d_g$ 个浮点数），在极小模型上可能抵消量化的存储收益
4. **仅权重量化**：不支持激活量化，矩阵乘法仍为混合精度（FP16 × 反量化），不适用于 W4A4 等对称低位宽推理场景
5. **校准数据敏感性**：自适应门控依赖校准数据的分布，对域外 (OOD) 输入可能存在精度退化

## 在前沿方法中的应用

- 展示了 **多码本量化 (MCQ)** 在 LLM 中的可行性，启发了后续基于码本的极端压缩方法
- 输入自适应的量化思路被后来的动态量化方法（如 dynamic gating quantization）继承
- CPU 上的高效实现证明了极端量化在端侧部署的潜力

## 参见

- [[gptq]] — 标量权重量化的奠基方法，AQLM 的精度对比基线
- [[awq]] — 激活感知的标量量化方法
- [[quip-sharp]] — 基于 E8 格点码本的向量量化方案，同为 2-bit 级别
- [[quantization-math-foundations]] — 量化误差分析基础
- [[neural-network-quantization-foundations]] — 逐层量化的数学动机
