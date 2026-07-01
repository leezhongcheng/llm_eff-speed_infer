---
title: "QLoRA: Efficient Finetuning of Quantized LLMs"
arxiv_id: "2305.14314"
authors: "Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer"
year: 2023
citations: ~2200
type: concept
tags: [quantization, qlora, nf4, fine-tuning, block-wise, lora]
priority: 1
sources:
  - "Dettmers et al. (2023) — QLoRA: Efficient Finetuning of Quantized LLMs — NeurIPS 2023 (arXiv:2305.14314)"
confidence: high
---

# QLoRA: 量化 LLM 的高效微调

## 核心思想

QLoRA (Quantized Low-Rank Adaptation) 实现了在**单个 48GB GPU 上微调 65B 参数模型**，通过三项创新将显存需求降低到原来的 1/4：

1. **NF4 (4-bit NormalFloat)**：信息论最优的正态分布量化格式
2. **Double Quantization**：将量化常数量化（进一步节省 ~0.4 bit/参数）
3. **Paged Optimizers**：利用统一内存 (unified memory) 应对梯度 spikes

核心架构：冻结的 4-bit 量化基座模型 + 可训练的 LoRA 适配器（低秩矩阵），梯度通过反量化→LoRA→量化路径回传。

## 技术方案

### 1. NF4: 信息论最优的 4-bit 格式

**设计原理：** 神经网络的预训练权重近似正态分布 $\mathcal{N}(0, \sigma^2)$。对于已知分布，最优量化点应使每个量化区间包含等概率质量。

**NF4 的量化点：** 将正态分布按等概率划分为 16 个区间（4-bit = $2^4 = 16$ 级），取每区间的分位数作为量化中心：

$$q_i = \Phi^{-1}\left(\frac{i + 0.5}{16}\right), \quad i \in \{0, 1, ..., 15\}$$

其中 $\Phi^{-1}$ 是正态分布的逆 CDF (probit function)。

**与 INT4 的对比：**

| 格式 | 量化点分布 | 对正态分布的 MSE | 硬件友好？ |
|------|-----------|-----------------|-----------|
| INT4 | 均匀分布 [-8, 7] | 高（尾部误差大） | ✅ 原生支持 |
| NF4 | 按正态分位分布 | **信息论最优** | ❌ 需要反量化 |

NF4 在理论上是正态分布数据的最优 4-bit 量化格式，但需要反量化到 FP16/FP32 才能计算。

### 2. Double Quantization (双重量化)

**问题：** Block-wise 量化需要存储 per-block 的量化常数 (scale factor)，占用额外显存。对于 block_size=64，每个常数是 FP32 (4 bytes)，相当于每参数增加 4/64 = 0.0625 bytes ≈ 0.5 bit。

**方案：** 对量化常数再进行一次量化 (FP32 → FP8)：

```
第一重量化: W_FP16 → W_NF4 (per-block scale s1 in FP32)
第二重量化: s1_FP32 → s2_FP8 (per-group scale s2 in FP32)
```

最终额外开销：~0.127 bit/参数（vs 不量化常数的 ~0.5 bit），节省 ~0.373 bit/参数。

### 3. LoRA 微调机制

QLoRA 在冻结的量化基座模型上插入低秩适配器：

$$h = W_{frozen}^{NF4} x + \underbrace{\frac{\alpha}{r} \cdot B A x}_{\text{LoRA (FP16, 可训练)}}$$

其中 $B \in \mathbb{R}^{d_{out} \times r}, A \in \mathbb{R}^{r \times d_{in}}$ 且 $r \ll \min(d_{out}, d_{in})$。

**梯度回传路径：**
1. 输入 $x$ 通过量化权重 $W^{NF4}$ 计算输出 $h$
2. 梯度通过 LoRA 分支（FP16，直接计算）
3. 梯度也通过量化权重分支：反量化 → 计算梯度 → **STE (Straight-Through Estimator)** 传递到输入

### 4. Paged Optimizers

利用 CUDA 统一内存 (Unified Memory) 将优化器状态（通常占显存的 2/3）部分换出到 CPU RAM，在出现梯度 spike 时自动 page-in，避免 OOM。

## 关键结果

### 显存效率

| 模型 | 标准微调 | QLoRA (NF4+双重量化) | 节省比 |
|------|---------|---------------------|--------|
| LLaMA-7B | ~56 GB | ~10 GB | 5.6× |
| LLaMA-13B | ~104 GB | ~16 GB | 6.5× |
| LLaMA-33B | ~256 GB | ~33 GB | 7.8× |
| **LLaMA-65B** | **~512 GB** | **~48 GB** | **10.7×** |

单个 48GB GPU (A6000/RTX 6000 Ada) 即可微调 65B 模型。

### 模型质量（Guanaco 系列）

| 模型 | Vicuna Benchmark | vs ChatGPT |
|------|-----------------|-----------|
| Guanaco-65B (QLoRA) | **99.3%** | 极小差距 |
| Guanaco-33B (QLoRA) | 97.8% | 接近 |
| Alpaca-65B (原始) | 92.3% | — |

QLoRA 微调的 Guanaco 系列在 24 小时单 GPU 微调后达到接近 ChatGPT 的性能水平。

## 与其他量化方法的对比

| 方法 | 用途 | 位宽 | 格式 | 可微调？ |
|------|------|------|------|---------|
| GPTQ | 推理 | INT3/4 | 均匀 | ❌ |
| AWQ | 推理 | INT4 | 均匀 | ❌ |
| LLM.int8() | 推理 | INT8 | 均匀 | ❌ |
| **QLoRA** | **微调** | **NF4** | **正态最优** | **✅** |

QLoRA 是目前唯一在 4-bit 精度上支持训练/微调的方案。

## 局限性

1. **NF4 需要反量化**：每次 forward 都要反量化，增加计算开销（约 10-15%）
2. **仅适用于微调**：不适用于预训练（LoRA 的假设）
3. **质量上限**：量化微调的上限受限于基座模型的量化损失
4. **GPU 要求**：虽然显存降低，但仍需至少 24GB GPU (A10/3090+)

## 在前沿方法中的应用

- HuggingFace `bitsandbytes` 和 `peft` 库内置了 QLoRA 实现
- 已成为开源社区微调大模型的**事实标准**（most starred LoRA variant）
- NF4 格式被后续量化方案（如 GGUF 的 Q4_K_M）参考
- 双重量化技术被推广到 FP8/INT4 训练的优化器状态压缩

## 参见

- [[quantization-math-foundations]] — STE 梯度估计与信息论基础
- [[neural-network-quantization-foundations]] — Block-wise 量化
- [[gptq]] — 仅推理的 PTQ 方案
