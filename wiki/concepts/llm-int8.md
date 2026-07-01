---
title: "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale"
arxiv_id: "2208.07339"
authors: "Tim Dettmers, Mike Lewis, Younes Belkada, Luke Zettlemoyer"
year: 2022
citations: ~1800
type: concept
tags: [quantization, ptq, w8a8, int8, outlier, mixed-precision]
priority: 1
sources:
  - "Dettmers et al. (2022) — LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale — NeurIPS 2022 (arXiv:2208.07339)"
confidence: high
---

# LLM.int8(): 大规模 Transformer 的 8-bit 推理

## 核心思想

LLM.int8() 解决了 LLM 推理中一个根本性问题：为什么传统 INT8 量化在 >6.7B 参数的模型上突然崩溃？答案在于 **emergent features** —— 当模型规模超过 ~6.7B 时，Transformer 的隐藏层中会突然出现**极端 outlier 特征维度**（某些固定维度的激活值可比其他维度大 20-100×），这些 outlier 对模型性能至关重要但无法被 INT8 精度表示。

解决方案：**混合精度分解 (mixed-precision decomposition)**——将矩阵乘法分解为 99.9% 的 INT8 计算 + 0.1% 的 FP16 计算（仅 outlier 维度）。

## 技术方案

### 1. 问题：Emergent Features 导致 INT8 崩溃

在大模型（>6.7B）的 Transformer 层中：

```
激活张量 X ∈ R^{seq_len × d_model}

某些固定列（feature dimension）的值异常大：
  X[:, outlier_dim] ≈ 20-100 × X[:, normal_dim]
```

当所有维度统一用 INT8 量化时，outlier 维度"撑大"了整个 scale factor，导致正常维度的量化精度被严重压缩（信息丢失）。

**关键发现：** 这些 outlier 维度是**系统性的**——始终出现在相同的特征维度，跨不同输入和序列位置保持一致。

### 2. 混合精度分解方案

**Step 1 — Outlier 检测：** 在校准数据上识别 outlier 维度（阈值：activation magnitude ≥ 6）

**Step 2 — 矩阵乘法分解：** 将输入 $X$ 分为两部分：

$$X = [X_{normal} | X_{outlier}]$$

$$W \cdot X = W_{normal} \cdot X_{normal} \text{ (INT8)} + W_{outlier} \cdot X_{outlier} \text{ (FP16)}$$

$$
\begin{bmatrix} 
W_{normal} & W_{outlier}
\end{bmatrix} \cdot 
\begin{bmatrix} 
X_{normal} \\ 
X_{outlier}
\end{bmatrix}
= \underbrace{W_{normal} \cdot X_{normal}}_{\text{INT8 matmul}} + \underbrace{W_{outlier} \cdot X_{outlier}}_{\text{FP16 matmul}}
$$

**Step 3 — Vector-wise Quantization (正常维度)：** 对每个内积 (inner product) 使用独立的量化常数：

$$c_{ij} = \sum_{k} Q(w_{ik}) \cdot Q(x_{kj}) \cdot s_{w,i} \cdot s_{x,j}$$

而非传统的 per-tensor 或 per-channel 单一 scale。

### 3. 为什么有效？

| 分解部分 | 体积占比 | 精度 | 计算量占比 |
|---------|---------|------|-----------|
| INT8 正常维度 | ~99.9% | INT8 (256 级) | ~99.9% |
| FP16 outlier 维度 | ~0.1% | FP16 (全精度) | ~0.1% |

Outlier 维度极少（约 7-15 个维度 / 层），但保持其 FP16 精度足以保留模型关键性能。

## 关键结果

### 精度：零损失

| 模型 | 任务 | FP16 | LLM.int8() |
|------|------|------|-----------|
| OPT-175B | WikiText2 PPL | 8.34 | 8.32 |
| OPT-175B | LAMBADA Acc | 75.6 | 75.7 |
| BLOOM-176B | WikiText2 PPL | 8.11 | 8.10 |
| OPT-66B | 所有任务 | 基准 | **无显著差异** |

这是首个在 175B 规模上实现**零精度损失**的量化方案。

### 显存节省

| 模型 | FP16 显存 | LLM.int8() 显存 | 减少 |
|------|----------|----------------|------|
| OPT-175B | 326 GB | ~163 GB | **2×** |
| BLOOM-176B | 329 GB | ~165 GB | **2×** |

不需要分布式推理即可在消费级硬件 (e.g., 2× RTX 3090) 上运行 175B 模型。

## 与其他方法的对比

| 方法 | 最大模型 | 量化位宽 | 精度损失 | 推理加速 | 年份 |
|------|---------|---------|---------|---------|------|
| ZeroQuant | 1.3B | INT8 | 小 | 有限 | 2022 |
| **LLM.int8()** | **175B** | **INT8** | **0 (无损)** | **无** | **2022** |
| GPTQ | 175B | INT3/4 | 极小 | 3-4.5× | 2023 |
| SmoothQuant | 530B | W8A8 | 极小 | 1.56× | 2023 |

LLM.int8() 的独特价值：**无损**（GPTQ/SmoothQuant 等后续方法均有微小损失），但仅支持 INT8（压缩比 2×），且**无推理加速**（计算量不减，仅减显存）。

## 局限性

1. **仅 INT8**：无法进一步压缩到 INT4/INT3
2. **无加速**：矩阵乘法仍需 FP16 accumulator，计算量未减少
3. **Outlier 检测开销**：校准阶段需要收集全部激活统计
4. **仅 Transformer**：方法依赖 Transformer 特有的 emergent features 现象
5. **不支持激活量化**：仅权重 INT8，激活保持 FP16

## 在前沿方法中的应用

- LLM.int8() 的 outlier 发现直接启发了 SmoothQuant（将 outlier 从激活迁移到权重）
- AWQ 的"显著通道"概念源于 LLM.int8() 的 outlier 发现
- GPTQ 将 LLM.int8() 作为 8-bit baseline 对比
- HuggingFace `bitsandbytes` 库内置了 LLM.int8() 实现

## 参见

- [[quantization-math-foundations]] — 均匀量化基础
- [[neural-network-quantization-foundations]] — Outlier 成因分析
- [[smoothquant]] — 解决 outlier 的 W8A8 方案
- [[gptq]] — 更低比特的 PTQ 方案
