---
title: "ZipCache: Accurate and Efficient KV Cache Quantization"
arxiv_id: "2405.14256"
authors: "[ZipCache Team]"
year: 2024
citations: ~40
type: concept
tags: [quantization, kv-cache, per-channel, int4]
priority: 3
sources:
  - "ZipCache (2024) — Accurate and Efficient KV Cache Quantization with Salient Token Identification (arXiv:2405.14256)"
confidence: medium
---

# ZipCache: 显著 Token 感知的 KV Cache 量化

## 核心思想

ZipCache 的核心发现：KV Cache 中并非所有 token 同等重要——**显著 token (salient tokens)** 的 Key/Value 对注意力分数贡献远大于普通 token。通过识别和保护这些显著 token，ZipCache 在 4-bit 压缩下保持近无损精度。

### 显著 Token 识别

- 基于注意力分数 $A = \text{softmax}(QK^T/\sqrt{d})$ 识别 top-k 重要 token
- 显著 token 的 KV 保持 FP16，普通 token 量化为 INT4
- 显著 token 仅占总量 ~5-10%，但对模型性能至关重要

## 关键结果

| 模型 | 配置 | LongBench | KV 压缩比 |
|------|------|-----------|-----------|
| LLaMA-3-8B | FP16 KV | 38.6 | 1× |
| ZipCache | 4-bit + 5% FP16 | 37.9 (-0.7) | **3.5×** |

## 参见

- [[kivi]] — 非对称 KV Cache 量化
- [[kvquant]] — KV Cache 量化 + TensorRT-LLM 集成
