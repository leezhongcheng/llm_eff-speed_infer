---
title: "Better & Faster LLMs via Multi-token Prediction"
arxiv_id: "2404.19737"
authors: "Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve (Meta FAIR)"
year: 2024
citations: ~300
type: concept
tags: [speculative-decoding, multi-token-prediction, training, self-speculative]
priority: 2
sources:
  - "Gloeckle et al. (2024) — Better & Faster Large Language Models via Multi-token Prediction — Meta FAIR (arXiv:2404.19737)"
confidence: high
---

# Multi-Token Prediction: 训练时多 Token 预测

## 核心思想

Meta 提出的 Multi-Token Prediction (MTP) 改变了 LLM 的训练范式：**在训练时同时预测未来的 n 个 token（而非仅下一个 token）**。这带来双重收益：

1. **更好的模型**：多 token 预测迫使模型学习更长程的依赖和更高层次的语言结构
2. **更快的推理**：训练出的多 prediction head 可在推理时用作自推测解码 (self-speculative decoding)，无需独立草稿模型

关键洞察：预测"下一个 token"和"下下个 token"需要不同的能力——前者关注局部语法正确性，后者需要理解更全局的语义结构和规划。

## 技术方案

### 1. Multi-Token Prediction 架构

在标准 Transformer 的最终层之上添加 $n$ 个独立的输出头 (prediction heads)：

```
Architecture:
  Base Transformer (shared) → final hidden states h₁, ..., h_T
  ↓
  Head 1: Linear(h_T)       → P(x_{T+1} | x_{≤T})      # 标准 next-token
  Head 2: Linear(h_T)       → P(x_{T+2} | x_{≤T})      # 未来 token 1
  Head 3: Linear(h_T)       → P(x_{T+3} | x_{≤T})      # 未来 token 2
  ...
  Head n: Linear(h_T)       → P(x_{T+n} | x_{≤T})      # 未来 token n-1
```

每个 head 是一个独立的线性投影层，共享 Transformer backbone。

### 2. 训练损失

$$L = -\sum_{t=1}^{T} \sum_{i=1}^{n} \log P_{i}(x_{t+i} | x_{≤t})$$

即对每个位置 $t$ 和每个前瞻步数 $i$，计算交叉熵损失并求和。

**训练技巧：**
- 前几层共享一个小型 Transformer trunk，后续层分叉为独立的 head
- 深层 head (预测更远的 token) 需要更大的容量 → 使用更深/更宽的独立分支
- $n=4$ 是训练效率和质量的最佳平衡点

### 3. 推理时自推测解码

训练好的多 token prediction head 可在推理时**无需独立草稿模型**进行推测解码：

```
1. Base model forward → h_T (hidden state)
2. Head 1 → predict x̂_1 (draft token 1)
3. Head 2 → predict x̂_2 given h_T (draft token 2, 不依赖 x̂_1)
4. Head 3 → predict x̂_3 given h_T (draft token 3)
5. Target model (full forward) → verify x̂_1, x̂_2, x̂_3 in parallel
6. Accept/reject via rejection sampling
```

**关键特性：**
- 草稿 token 生成是并行的一次 forward（vs 传统推测解码的串行草稿生成）
- 无需单独的草稿模型 → 零额外显存/部署开销
- 接受率取决于训练出的 head 质量

## 关键结果

### 模型质量提升

| 模型规模 | 训练方式 | HumanEval (Coding) | MMLU | GSM8K (Math) |
|---------|---------|-------------------|------|-------------|
| 7B | 单 token 预测 | 30.5 | 60.2 | 25.0 |
| 7B | **4-token 预测** | **36.3** | **63.4** | **35.3** |
| 13B | 单 token 预测 | 37.2 | 67.8 | 41.2 |
| 13B | **4-token 预测** | **45.6** | **70.1** | **50.9** |

多 token 预测训练在 coding (↑19%) 和 math (↑41%) 任务上提升最大——这些任务需要更长的推理链和规划能力。

### 推理加速

| 模型 | 推测方式 | 推测长度 | 加速比 |
|------|---------|---------|--------|
| 7B (4-token MTP) | 自推测 (自身 head) | 4 | **3.6×** |
| 13B (4-token MTP) | 自推测 (自身 head) | 4 | **3.2×** |
| 7B (baseline) | 独立 draft model | 3 | 2.5× |

自推测加速比**超过**独立草稿模型的方案（3.6× vs 2.5×），因为草稿 token 是并行生成的。

## 与 Medusa / Eagle 的关系

| 方法 | 草稿来源 | 训练需求 | 接受率 |
|------|---------|---------|--------|
| Leviathan/Chen | 独立小模型 | 无需训练 | 50-85% |
| **MTP (Meta)** | **训练时多 head** | **全量训练** | **60-75%** |
| Medusa | 后加多 head (微调) | 微调 Medusa heads | 50-70% |
| Eagle | 特征级自推测 | 训练浅层 draft | 65-80% |

MTP 的优势是将"学会预测多 token"融入预训练阶段，使多 token 预测能力成为模型的固有属性，而非后加的插件。

## 局限性

1. **训练成本高**：多 token 训练增加 ~15% 训练时间（额外 head 的前向+反向）
2. **模型架构修改**：需要修改模型结构（不能用于 off-the-shelf 预训练模型）
3. **head 之间的独立性假设**：Head 2/3/4 独立预测，不利用已生成的草稿 token 信息
4. **n 的最优值**：n=4 效果最好，n>4 时 head 质量下降明显

## 在前沿方法中的应用

- Meta LLaMA-3 训练中可能使用了 MTP 技术（未确认）
- 启发了后续的 Jacobi Decoding 和 Parallel Decoding 方法
- 证明了"预测未来 token"本身是有效的预训练目标

## 参见

- [[speculative-decoding-leviathan]] — 基础推测解码
- [[medusa]] — 后加多 head 推测解码
- [[eagle]] — 特征级自推测
