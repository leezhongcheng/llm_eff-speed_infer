---
title: "BitNet v2: Native 4-bit Activations with Hadamard Transformation"
arxiv_id: "2504.18415"
authors: "[BitNet Team, Microsoft Research]"
year: 2025
citations: 18
type: concept
tags: [quantization, bitnet, 1-bit, hadamard, native-low-bit]
priority: 3
sources:
  - "BitNet v2 (2025) — Native 4-bit Activations with Hadamard Transformation (arXiv:2504.18415)"
confidence: medium
---

# BitNet v2: 原生 4-bit 激活

## 核心思想

BitNet v2 是 BitNet b1.58 的继任工作，将原生低比特训练扩展到**4-bit 激活**（而不仅是 1.58-bit 权重）。通过引入 **Hadamard 变换**消除激活中的 outlier，使 4-bit 激活量化成为可能。

## 技术方案

### 1. Hadamard 变换消除 Outlier

在前馈层和注意力层之前应用 Hadamard 变换矩阵 $H$：

$$\tilde{X} = H \cdot X$$

Hadamard 矩阵的性质（元素仅为 ±1，正交，快速变换 $O(d \log d)$）使变换后的激活分布更均匀，outlier 被"扩散"到所有维度。

### 2. 量化方案

| 组件 | 精度 |
|------|------|
| 权重 | 1.58-bit (ternary: {-1, 0, +1}) |
| 激活 | INT4 (通过 Hadamard 变换) |
| 注意力 | INT4 K/V, FP16 Q |

### 3. 关键结果

- 训练成本与 FP16 训练相当（Hadamard 变换的 overhead < 5%）
- 推理时完全整数运算（1.58-bit × INT4 → 只需加法和查找表）

## 参见

- [[coverage-audit]] — Binary/Ternary 量化覆盖
