---
title: "Speculative Sampling: Accelerating LLM Decoding"
arxiv_id: "2302.01318"
authors: "Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper"
year: 2023
citations: ~350
type: concept
tags: [speculative-decoding, foundational, rejection-sampling, lossless]
priority: 1
sources:
  - "Chen et al. (2023) — Accelerating Large Language Model Decoding with Speculative Sampling — DeepMind (arXiv:2302.01318)"
confidence: high
---

# Speculative Sampling: DeepMind 的并行探索

## 核心思想

Chen et al. (2023) 在 DeepMind 独立提出了与 Leviathan et al. 几乎相同的推测解码算法（称为 "Speculative Sampling"）。两者核心数学等价，但实验设置和视角有所不同：

- **Leviathan:** T5-XXL (Encoder-Decoder)，强调 Theorem 1 的数学证明
- **Chen:** Chinchilla 70B (Decoder-only)，强调 scaling 到更大模型和实际部署

核心算法同样基于**拒绝采样**的 draft-verify 循环：用小模型快速生成候选序列，大模型并行验证并修正。关键结论：推测解码是**严格无损**的，修正后的输出分布精确等于原始大模型的分布。

## 技术方案

### 1. 算法等价性

Chen et al. 的算法与 Leviathan et al. 在数学上等价：

```
Algorithm: Speculative Sampling
Input: prefix x, draft model q, target model p, lookahead K

1. for k = 1 to K:
      Sample x̂_k ~ q(·| x, x̂_1, ..., x̂_{k-1})
      // draft model generates K tokens

2. // Parallel scoring by target model
   for k = 1 to K+1:
      Compute p(·| x, x̂_1, ..., x̂_{k-1})
      // target model scores K+1 prefixes in ONE forward pass

3. // Sequential acceptance
   n = 0
   for k = 1 to K:
      r ~ Uniform(0,1)
      if r < min(1, p(x̂_k)/q(x̂_k)):
         n = k    // accept
      else:
         break    // reject

4. if n < K:
      Sample next token from (p - q)_{+} normalized
      // rejection correction
   Return x̂_1, ..., x̂_n, correction_token
```

### 2. 与 Leviathan 的细微差异

| 维度 | Leviathan et al. | Chen et al. |
|------|-----------------|-------------|
| 模型架构 | T5-XXL (Enc-Dec, 11B) | Chinchilla (Dec-only, 70B) |
| 最大加速比 | 2.7× | **2.5×** |
| 草稿模型 | T5-Small (77M) / T5-Base | 2-layer transformer |
| 验证方式 | Encoder + Decoder 并行 | Decoder-only, KV cache 共享 |
| 理论深度 | Theorem 1 完整证明 | 算法伪代码 + 经验分析 |
| 开源 | ❌ | ❌ |

### 3. Chinchilla 70B 的扩展

Chen et al. 探索了将推测解码扩展到更大模型：

**草稿模型选择策略：**
- 从 off-the-shelf 小模型中选择（如 LLaMA-7B 作为 70B 的草稿）
- 草稿模型无需与目标模型同架构/同训练数据
- 关键要求：草稿模型的 tokenizer 与目标模型兼容

**经验发现：**
- 草稿模型与目标模型的输出分布越接近 → 接受率越高
- 接受率对加速比的边际贡献递减（2→3 tokens 比 4→5 tokens 价值更大）
- 在生成任务（如摘要、翻译）中加速比 > 在开放式对话中

## 关键结果

### Chinchilla 70B 加速

| 任务 | 草稿模型 | K (推测长度) | 加速比 |
|------|---------|-------------|--------|
| Summarization | 2-layer Transformer | 4 | **2.5×** |
| Translation | 2-layer Transformer | 4 | 2.3× |
| Dialogue | 2-layer Transformer | 3 | 1.9× |

**接受率 vs 推测长度：**

| K | 接受率 | 平均接受 Token | 加速比 |
|---|--------|---------------|--------|
| 2 | ~75% | 1.8 | 1.6× |
| 3 | ~65% | 2.3 | 1.9× |
| 4 | ~55% | 2.6 | **2.5×** |
| 5 | ~45% | 2.7 | 2.3× |

K=4 时达到最佳加速比。K>4 时边际收益递减：草稿模型生成长序列时累积误差增大，接受率下降抵消了并行化收益。

## 两篇奠基工作的共同意义

Leviathan + Chen 共同奠定了推测解码的理论基础：

1. **Losslessness 保证**：算法输出的分布精确等于目标模型分布 → 无需重新评估安全性/质量
2. **即插即用**：不需要修改或重训练目标模型
3. **2-3× 加速**：在多种任务和模型规模上稳定实现
4. **tradeoff 可控**：通过选择草稿模型大小和推测长度 K 调节加速比

## 局限性

1. **依赖兼容 tokenizer**：草稿和目标模型必须共享词表（限制了直接使用 off-the-shelf 小模型）
2. **Encoder-Decoder 开销**：Chen 主要实验在 Dec-only 模型，Enc-Dec 的 Encoder 计算可被目标模型复用
3. **温度敏感性**：高温采样时接受率骤降，推测解码加速效果消失
4. **无开源实现**：DeepMind 未开源该工作的代码

## 后继影响

- SpecInfer 将 Chen 的 K=l 平行推广到 K 路 tree-based 并行
- Medusa 用额外预测头替代独立草稿模型，解决 tokenizer 兼容问题
- Eagle 通过 feature-level 自推测消除对独立草稿模型的依赖

## 参见

- [[speculative-decoding-leviathan]] — Leviathan et al. 的同步独立工作
- [[speculative-decoding-math-foundations]] — 拒绝采样与 losslessness 的完整数学推导
- [[specinfer]] — 树状推测解码
- [[medusa]] — 多头草稿推测解码
