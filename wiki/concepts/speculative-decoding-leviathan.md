---
title: "Speculative Decoding: Fast Inference from Transformers"
arxiv_id: "2211.17192"
authors: "Yaniv Leviathan, Matan Kalman, Yossi Matias"
year: 2023
citations: ~600
type: concept
tags: [speculative-decoding, foundational, rejection-sampling, lossless, draft-model]
priority: 1
sources:
  - "Leviathan et al. (2023) — Fast Inference from Transformers via Speculative Decoding — ICML 2023 (arXiv:2211.17192)"
  - "Chen et al. (2023) — Accelerating Large Language Model Decoding with Speculative Sampling — DeepMind 独立同步工作 (arXiv:2302.01318)"
confidence: high
---

# Speculative Decoding: 推测解码（奠基之作）

## 核心思想

Leviathan et al. (2023) 提出了推测解码 (Speculative Decoding)，这是一种**无损**的 LLM 推理加速算法。核心洞察：

1. 语言建模中的许多 token 预测是"容易的"——可以由更小、更快的**草稿模型 (draft model)** 很好地近似
2. 利用**拒绝采样 (rejection sampling)**，可以将草稿模型的输出修正为目标模型的精确分布
3. 目标模型可以**并行验证**多个草稿 token，一次 forward 可能产生多个 token

**Theorem 1 (Losslessness)：** 修正后的输出分布精确等于目标模型 $p$ 的自回归分布。即，推测解码与直接使用目标模型逐 token 生成**完全等价**。

## 技术方案

### 1. 算法流程

```
Algorithm: Speculative Decoding (per step)
Input: prefix x_{<t}, draft model q, target model p, spec len γ
Output: generated tokens

1. Draft: q autoregressively generates γ tokens x̂_t, ..., x̂_{t+γ-1}
2. Verify: p computes logits for all γ+1 prefixes in ONE parallel forward
3. Accept/Reject: for each position t+i:
   - Sample r ~ Uniform(0,1)
   - Accept x̂_{t+i} if r < min(1, p(x̂_{t+i}) / q(x̂_{t+i}))
   - If rejected: sample from (p - q)_{+} normalized, then STOP
```

### 2. 拒绝采样：数学原理

从分布 $q$ 生成候选 $x$，以概率 $\min(1, p(x)/q(x))$ 接受。被拒绝时从修正分布继续采样。

**在推测解码中的应用：**
- 草稿模型 $q$ 生成的 token 序列 $\hat{x}_1, ..., \hat{x}_\gamma$
- 目标模型 $p$ 并行计算每个位置的条件概率
- 每个草稿 token $\hat{x}_i$ 的接受概率：$r_i = \min(1, \frac{p(\hat{x}_i | x_{<i})}{q(\hat{x}_i | x_{<i})})$
- 一旦某个 token 被拒绝，该位置从修正分布 $(p - q)_{+}$ 采样，后续草稿全部丢弃

### 3. Losslessness 证明（Theorem 1）

**证明思路：** 对于任意前缀 $x_{<t}$ 和候选序列 $\hat{x}_t, ..., \hat{x}_{t+\gamma-1}$，修正采样过程产生的下一个 token $x_t$ 的边缘分布为：

$$P(x_t = x | x_{<t}) = p(x | x_{<t})$$

即第一个输出 token 的分布精确等于目标模型 $p$。通过归纳，整个序列的分布等于 $p$ 的自回归分布。

**直观理解：** 如果 $q$ 与 $p$ 在某个 token 上完全一致，则该 token 以概率 1 被接受；如果 $q$ 偏离 $p$，拒绝采样以精确量填补差距，保证最终分布的正确性。

### 4. 加速比公式

期望加速比：

$$\text{Speedup} = \frac{\mathbb{E}[N_{\text{accepted}}] + 1}{\gamma \cdot \frac{c_{\text{draft}}}{c_{\text{target}}} + 1}$$

其中：
- $N_{\text{accepted}}$：期望被接受的草稿 token 数
- $\gamma$：草稿推测长度
- $c_{\text{draft}} / c_{\text{target}}$：草稿模型与目标模型的计算成本比

**Tradeoff 分析：**
- 草稿模型越小 → $c_{\text{draft}} / c_{\text{target}}$ 越小 → 加速比越大
- 草稿模型越小 → $q$ 越偏离 $p$ → $N_{\text{accepted}}$ 越小 → 加速比越小
- **帕累托最优：** 存在最优草稿模型选择问题

### 5. 实现要点

| 要点 | 说明 |
|------|------|
| KV Cache 管理 | 草稿模型的 KV cache 可被目标模型复用（相同前缀） |
| 批次扩展 (Batch Expansion) | 多序列验证时，一个 batch 扩展为多个候选序列 |
| 自适应 spec len | 根据接受率动态调整 $\gamma$（接受率高 → 增大 $\gamma$） |
| 温度影响 | 高温度 → 更随机 → 接受率降低 → 推测解码加速效果减弱 |

## 关键结果

### T5-XXL (11B) 上的加速

| 任务 | 草稿模型 | 加速比 | 输出等价？ |
|------|---------|--------|-----------|
| Translation (WMT) | T5-Small (77M) | **2.6×** | ✅ |
| Summarization (CNN/DM) | T5-Small (77M) | **2.7×** | ✅ |
| Translation | T5-Base (250M) | 2.0× | ✅ |

### 接受率分析

| 草稿模型 | 参数量 | 接受率 | 平均接受长度 |
|---------|--------|--------|------------|
| T5-Small | 77M | ~85% | ~4.2 tokens |
| T5-Base | 250M | ~92% | ~5.8 tokens |

草稿模型越大，接受率越高，但每次草稿生成的开销也越大。

## 与 Chen et al. (2023) 的对比

Chen et al. (DeepMind) 在同月独立发表了几乎相同的算法（称为 "Speculative Sampling"）：

| 维度 | Leviathan et al. | Chen et al. |
|------|-----------------|-------------|
| 名称 | Speculative Decoding | Speculative Sampling |
| 实验模型 | T5-XXL (11B, Enc-Dec) | Chinchilla (70B, Dec-only) |
| 加速比 | 2-3× | 2-3× |
| 理论贡献 | **Theorem 1 (完整证明)** | 算法描述 |
| 开源 | ❌ | ❌ |

两篇工作的核心算法等价，Leviathan 版本提供了更完整的数学证明。

## 局限性

1. **需要草稿模型**：需要额外的小模型，增加部署复杂度
2. **加速上限**：受草稿模型质量约束，实际加速比在 2-3× 范围
3. **温度敏感**：高温采样时接受率下降，推测解码效果减弱
4. **草稿模型选择**：最优草稿模型的搜索和训练需要额外工作
5. **仅 Decoder 验证充分**：Encoder-Decoder 模型验证 (Chen et al.) 更复杂

## 后继工作演化

| 方向 | 代表工作 | 核心改进 |
|------|---------|---------|
| 树状推测 | SpecInfer | 多候选并行 → tree attention mask |
| 多头草稿 | Medusa | 用多个 prediction head 替代独立 draft model |
| 自推测 | Eagle | 从 target model 自身提取特征 → 无需独立 draft |
| 阶段式 | Ouroboros | 多级 draft → 更高加速比 |
| 多 token 预测 | Meta MTP | 训练时 predict 多 token → 推理时并行 |

## 参见

- [[speculative-decoding-math-foundations]] — 拒绝采样与 losslessness 的完整数学推导
- [[specinfer]] — 树状推测解码
- [[medusa]] — 多头草稿推测解码
- [[eagle]] — 自推测解码
