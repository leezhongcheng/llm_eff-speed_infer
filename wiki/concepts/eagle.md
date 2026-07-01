---
title: "EAGLE: 特征级自推测解码"
arxiv_id: "2401.15077"
authors: "Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang"
year: 2024
citations: ~150
type: concept
tags: [speculative-decoding, self-speculative, draft-model, feature-level]
priority: 2
sources:
  - "Li et al. (2024) — EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty (arXiv:2401.15077)"
confidence: high
---

# EAGLE: 特征级自推测解码（Self-Speculative Decoding via Feature Extrapolation）

## 核心思想

Li et al. (2024) 提出了 EAGLE (Extrapolation Algorithm for Greater Language-model Efficiency)，一种**在特征层而非 token 层进行推测**的自推测解码方法。核心洞察：

1. **Token 级自回归难预测**：直接预测下一个 token 面临词汇表大小的分类问题，不确定性极高
2. **特征级自回归更简单**：在模型的倒数第二层特征 (second-to-top-layer features / hidden states) 上做自回归，这是一个连续空间回归问题，比 token 预测简单得多
3. **不确定性来源**：特征级自回归的不确定性来自 token 序列的**时间偏移**
4. **解决方式**：引入"时间错位"的 token 序列来解决特征不确定性，实现精确的特征预测

**核心创新：** 不预测 token，而是预测**特征向量**（LLM 倒数第二层的 hidden states），然后通过模型的最后一层（LM head）从特征解码出 token。

## 技术方案

### 1. 特征级 vs Token 级推测

```
标准推测解码（Token 级）：
  前缀 x_{<t}  →  draft model  →  预测 x̂_t, x̂_{t+1}, ...
               ↓
            离散 token 分类（|V| 类，高度不确定）
               ↓
            目标模型验证（拒绝采样）

EAGLE（特征级）：
  前缀 x_{<t}  →  target LLM forward
               →  取最后一层 hidden state f_{t-1}
               →  Eagle draft model  →  预测 f̂_t, f̂_{t+1}, ...
               ↓
            连续向量回归（低不确定，高精度）
               ↓
            目标模型 LM head  →  从 f̂ 解码出 token
            （只需 LM head，无需 full forward）
```

### 2. 解决特征不确定性

EAGLE 的核心问题是：特征序列 $f_1, f_2, ..., f_t$ 的自回归特性因 token 序列错位而产生不确定性。

**时间错位问题：**
- 原始序列：token $x_1, x_2, x_3$ → 特征 $f_1, f_2, f_3$
- 自回归预测：用 $x_{<t}$ 预测 $f_t$
- 问题：$x_{<t}$ 不包含最新的 token $x_t$ 的信息，而 $f_t$ 与 $x_t$ 高度相关

**EAGLE 的解决方案：**
- 将 token 序列**前移一步**
- 输入：当前前缀的完整 token 序列（包含最新 token）
- 输出：预测下一个特征（对应下一个 token）
- 这样 token 序列和特征序列在时间上"对齐"，消除了不确定性

具体做法：
```
原始：x_1, x_2, x_3 → f_1, f_2, f_3
EAGLE 输入对齐：用 x_1,...,x_t 预测 f_{t+1}
              （token 序列包含 x_t, 特征预测从 f_{t+1} 开始）
```

### 3. Eagle Draft Model 架构

```
Eagle Draft Model:
  输入: 
    - Target LLM 的最后一层 hidden state (f_{t-1})
    - Token 嵌入 (x_{t-1})
  
  结构:
    Embedding Layer (输入 token)
       +
    Feature Projection (输入 hidden state)
       ↓
    [Transformer Decoder Layer] × 1（仅 1 层！）
       ↓
    Output: 预测的 f̂_t（hidden state）
  
  参数量: ~1% 的目标模型参数量
```

极简设计：仅 1 层 transformer decoder，远小于标准草稿模型。

### 4. Tree-based 验证

EAGLE 也使用 tree attention 机制并行验证多个候选：

```
Step 1: Eagle draft model 自回归预测多个特征
         f̂_t → f̂_{t+1} → f̂_{t+2} → ...

Step 2: 每个特征位置取 top-k token 候选
         （从 f̂ 过 LM head 得到 logits → top-k）

Step 3: 构建候选 token tree
         每个位置 top-3 = 3^γ 条路径（γ=推测长度）

Step 4: Target LLM tree attention 一次验证整棵树
         拒绝采样筛选正确路径
```

### 5. 训练过程

EAGLE draft model 的训练数据来自目标模型：
- 用目标模型跑训练数据，收集每层的 hidden states
- 用 ($f_{t-1}$, $x_{t-1}$) → $f_t$ 作为训练样本对
- 损失函数：MSE 或 cosine similarity（预测特征 vs 真实特征的差异）
- 训练成本很低：仅 1 层，不需要分布式训练

## 关键结果

### 加速比

| 模型 | 任务 | 加速比 | 质量保持 |
|------|------|--------|---------|
| Vicuna-7B | 对话 | 2.7-3.0× | ✅ |
| Vicuna-13B | 对话 | 2.8-3.2× | ✅ |
| Vicuna-33B | 对话 | 2.5-3.0× | ✅ |
| LLaMA2-Chat-70B | 多任务 | **2.7-3.5×** | ✅ |
| Mixtral 8x7B Instruct | MoE | 2.5-3.0× | ✅ |

### 与 Token 级方法的对比

| 方法 | 草稿模型大小 | 接受率 | 加速比 |
|------|------------|--------|--------|
| 标准推测解码 (distill 小模型) | ~10% 目标 | ~75% | 2.0-2.5× |
| [[medusa]] | ~1% 目标 (heads) | ~65-75% | 2.2-3.6× |
| **EAGLE** | **~1% 目标 (1 层)** | **~80%** | **2.7-3.5×** |

### 特征预测精度

| 预测步数 | 余弦相似度（预测 vs 真实） |
|---------|--------------------------|
| t+1 | >0.98 |
| t+2 | >0.93 |
| t+3 | >0.85 |
| t+4 | >0.75 |

特征预测精度随步数衰减慢于 token 级预测，支持更长的推测链。

## 局限性

1. **架构依赖性**：依赖目标模型的 hidden state 访问，不能当作黑盒使用
2. **特征存储开销**：训练时需要存储大量 hidden states，对大数据集不友好
3. **LM Head 瓶颈**：从特征解码到 token 仍需过 LM Head（虽然比 full forward 轻量但不可忽略）
4. **仅 Decoder 验证充分**：对 Encoder-Decoder 模型需要重新设计
5. **跨模型不可迁移**：Eagle draft model 绑定特定 Backbone

## 与其他方法的对比

| 维度 | EAGLE | [[medusa]] | [[specinfer]] | [[sequoia]] |
|------|-------|-----------|--------------|-------------|
| 推测层级 | **特征级** | Token 级 | Token 级 | Token 级 |
| 是否需要独立模型 | 小 draft (1 层) | 仅 head | 多个独立 draft | 独立 draft |
| 自推测 | ✅ | ✅ | ❌ | ❌ |
| 训练数据需求 | hidden states（离线收集） | token 序列 | 无（用现有模型） | 无 |
| 加速比 | 2.7-3.5× | 2.2-3.6× | 1.5-2.8× | 2.3-4.0× |

## 后继工作

| 版本 | 改进点 |
|------|--------|
| EAGLE-2 | 改进 draft model 架构和训练策略，更高加速比 |
| EAGLE-3 | 引入更复杂的树搜索策略，面向超长推测链 |

## 参见

- [[speculative-decoding-leviathan]] — 推测解码奠基之作
- [[medusa]] — 多头草稿推测解码（token 级自推测）
- [[specinfer]] — 树状推测解码
- [[sequoia]] — 动态树推测解码
