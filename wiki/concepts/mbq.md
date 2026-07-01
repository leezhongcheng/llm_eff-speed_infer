---
title: "MBQ: Modality-Balanced Quantization for Large VLMs"
arxiv_id: "2412.19509"
authors: "[VLM Quantization Team]"
year: 2024
citations: 33
type: concept
tags: [quantization, vlm, weight-activation, per-group, int4, modality-balanced]
priority: 3
sources:
  - "MBQ (2024) — Modality-Balanced Quantization for Large Vision-Language Models (arXiv:2412.19509)"
confidence: medium
---

# MBQ: 多模态平衡量化

## 核心思想

MBQ (Modality-Balanced Quantization) 针对 VLM (Vision-Language Model) 的量化提出**模态平衡**策略。核心发现：VLM 中视觉编码器和语言解码器对量化的敏感度不同——视觉特征对精度损失更敏感。MBQ 通过为不同模态分配不同的量化精度预算，在总体压缩率不变的情况下最小化多模态性能损失。

## 技术方案

### 1. 模态敏感度分析

| 组件 | 量化敏感度 | 原因 |
|------|-----------|------|
| Vision Encoder (ViT) | 🔴 高 | 像素级特征需要细粒度表示，量化误差直接传播到跨模态注意力 |
| Cross-Modal Projector | 🔴 高 | 视觉→语言特征映射对精度敏感 |
| LLM Backbone | 🟡 中 | 语言部分可沿用标准 LLM 量化方案 |
| LM Head | 🟢 低 | 输出层量化容错性高 |

### 2. 模态平衡分配策略

$$B_{total} = B_{vision} + B_{language}$$

为视觉部分保留更多比特（如 W6A6），语言部分使用标准 W4A4，总体平均 ~4.5 bit。

### 3. 关键结果

| 模型 | 任务 | FP16 | MBQ W4A4 (balanced) | 标准 W4A4 |
|------|------|------|---------------------|-----------|
| LLaVA-13B | VQA-v2 | 78.5 | 76.8 (-1.7) | 72.1 (-6.4) |
| LLaVA-13B | GQA | 63.2 | 61.5 (-1.7) | 55.8 (-7.4) |

模态平衡策略将精度损失降低 **3-4×**。

## 局限性

- 需要分析每个 VLM 架构的模态敏感度（不同 VLM 差异大）
- 混合精度部署需要框架支持 per-module 量化配置

## 参见

- [[q-vlm]] — 另一 VLM 量化方案
- [[awq]] — 首次实现 VLM 量化（weight-only INT4）
- [[coverage-audit]] — VLM 量化覆盖度审计
