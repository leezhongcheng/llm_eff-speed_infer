---
title: "Q-VLM: Post-training Quantization for Vision-Language Models"
arxiv_id: "2410.08119"
authors: "[VLM Quantization Team]"
year: 2024
citations: 40
type: concept
tags: [quantization, vlm, ptq, int4, int8]
priority: 3
sources:
  - "Q-VLM (2024) — Post-training Quantization for Large Vision-Language Models (arXiv:2410.08119)"
confidence: medium
---

# Q-VLM: VLM 后训练量化

## 核心思想

Q-VLM 是首批系统研究 VLM 后训练量化的方案之一。与纯 LLM 量化不同，VLM 量化面临三个独特挑战：

1. **跨模态分布不匹配**：视觉 token 和文本 token 的激活分布差异显著
2. **视觉编码器冻结**：预训练 ViT 通常不微调，量化损失不可通过训练恢复
3. **多模态注意力交互**：cross-attention 中的量化误差会被放大传播

Q-VLM 通过**跨模态校准 (cross-modal calibration)** 和**模态感知量化粒度**来解决这些问题。

## 技术方案

### 1. 跨模态校准

- 使用包含多样化图文对的校准数据（而非纯文本）
- 视觉 token 和文本 token 各自独立进行激活统计收集
- 分别计算 per-modality 的最优量化参数

### 2. 模态感知量化粒度

| 组件 | 量化粒度 | 位宽 |
|------|---------|------|
| ViT (视觉编码器) | Per-channel | INT8 (保守) |
| Projector | Per-group (g=64) | INT8 |
| LLM (语言解码器) | Per-group (g=128) | INT4/INT8 |

### 3. 关键结果

| 模型 | 任务 | FP16 | Q-VLM (mixed W4A8) |
|------|------|------|---------------------|
| LLaVA-7B | VQA-v2 | 73.2 | 71.8 (-1.4) |
| LLaVA-7B | ScienceQA | 67.5 | 66.1 (-1.4) |
| MiniGPT-4 | Image Chat | ✓ | ✓ (轻微退化) |

## 与 MBQ 的对比

| 维度 | Q-VLM | MBQ |
|------|-------|-----|
| 核心策略 | 跨模态校准 + 粒度分级 | 模态平衡精度预算分配 |
| 视觉精度 | INT8 (保守) | W6A6 |
| 语言精度 | INT4/INT8 | W4A4 |
| 年份 | 2024 | 2024 |

两篇工作互补：Q-VLM 侧重校准流程改进，MBQ 侧重精度预算分配优化。

## 参见

- [[mbq]] — 模态平衡量化
- [[awq]] — 首次 VLM weight-only 量化
- [[coverage-audit]] — VLM 量化覆盖度
