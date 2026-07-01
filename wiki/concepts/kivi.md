---
title: "KIVI: Tuning-Free Asymmetric 2-bit Quantization for KV Cache"
arxiv_id: "2402.02750"
authors: "Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu"
year: 2024
citations: ~80
type: concept
tags: [quantization, kv-cache, int4, int2, asymmetric, per-channel]
priority: 3
sources:
  - "Liu et al. (2024) — KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (arXiv:2402.02750)"
confidence: medium
---

# KIVI: KV Cache 非对称 2-bit 量化

## 核心思想

KIVI (Key-Value cache Integer quantization with Variance-aware grouping) 针对 KV Cache 量化提出两个关键创新：

1. **非对称量化 (Asymmetric)**：Key 和 Value 使用不同的量化方案（Key 对精度更敏感）
2. **方差感知分组 (Variance-aware Grouping)**：根据通道方差动态调整 group size，高方差通道使用更细粒度

## 技术方案

### Key vs Value 的非对称量化

| 缓存 | 量化方案 | 位宽 | 原因 |
|------|---------|------|------|
| Key | Per-channel INT4 | 4-bit | Key 用于注意力分数计算，对精度敏感 |
| Value | Per-channel INT2 | 2-bit | Value 仅用于加权求和，对精度不敏感 |

### 方差感知分组

$$group\_size_i = \min\left(G_{max}, \left\lfloor \frac{G_{base}}{\text{Var}(channel_i) / \overline{\text{Var}}} \right\rfloor\right)$$

高方差的通道使用 smaller group size → 更精确的 scale/zero-point → 更低的量化误差。

## 关键结果

| 模型 | KV 精度 | LongBench Avg | 显存节省 |
|------|---------|---------------|---------|
| LLaMA-2-7B | FP16 | 33.4 | baseline |
| KIVI | 4-bit K / 2-bit V | 32.8 (-0.6) | **2.8×** |
| LLaMA-2-70B | FP16 | 41.2 | baseline |
| KIVI | 4-bit K / 2-bit V | 40.5 (-0.7) | **3.1×** |

## 局限性

- 需要校准数据收集通道方差
- 动态 group size 增加 kernel 实现复杂度

## 参见

- [[kvquant]] — 另一 KV Cache 量化方案
- [[zipcache]] — 准确高效的 KV Cache 量化
- [[squat]] — 子空间正交 KV Cache 量化
