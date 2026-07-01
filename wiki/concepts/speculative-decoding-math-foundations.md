---
title: 推测解码数学基础
created: 2026-06-30
updated: 2026-07-01
type: concept
tags: [math-foundation, speculative-decoding, self-speculative, tree-attention]
sources:
  - "Leviathan et al. (2023) — Fast Inference from Transformers via Speculative Decoding — 开山之作，Theorem 1 losslessness 证明，§3 拒绝采样推导 (arXiv:2211.17192)"
  - "Chen et al. (2023) — Accelerating Large Language Model Decoding with Speculative Sampling — DeepMind 独立工作，§2 推测采样算法 (arXiv:2302.01318)"
  - "Miao et al. (2023) — SpecInfer: Accelerating Generative LLM Serving with Tree-based Speculative Inference and Verification — §3 Tree Attention 数学与多候选推测 (arXiv:2305.09781)"
  - "Cai et al. (2024) — Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads — §2-3 多头草稿的 top-k 候选生成策略 (arXiv:2401.10774)"
  - "Li et al. (2024) — Eagle: Speculative Sampling Requires Rethinking Feature Uncertainty — §2 Feature-level 自推测 (arXiv:2401.07851)"
  - "Chen et al. (2024) — Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding — 动态树结构推测 (arXiv:2402.12374)"
confidence: high
---

# 推测解码数学基础

推测解码 (Speculative Decoding) 是 LLM 推理加速的**无损**方法，通过 draft-verify 并行推测实现 2-3× 加速。

## 1. 自回归解码的串行瓶颈

### 1.1 数学定义

自回归语言模型逐 token 生成文本，条件依赖于所有已生成的 token：

$$p(\mathbf{x}) = \prod_{t=1}^{T} p(x_t \mid x_{<t})$$

其中 $x_t \in \mathcal{V}$（词表），$x_{<t} = (x_1, ..., x_{t-1})$。

### 1.2 瓶颈分析

**计算瓶颈（Compute-bound）：**
- 每个 token 的生成需要完整的 Transformer forward pass
- Attention 计算复杂度为 $O(L^2 \cdot d)$（$L$ 为序列长度，$d$ 为隐藏维度）

**内存瓶颈（Memory-bound）：**
- 需要保存逐步增长的 KV Cache：$O(L \cdot d \cdot n_{\text{layers}})$
- 从 KV Cache 读取数据比 GPU 计算慢（memory bandwidth limited）

**并发瓶颈：**
- 第 $t$ 个 token 必须在第 $t-1$ 个 token 的 forward 完成后才能生成
- **无法并行化**（这是推测解码要解决的核心问题）

### 1.3 量化 vs 推测解码

| 维度 | 量化 | 推测解码 |
|------|------|---------|
| 解决的问题 | 减少每次 forward 的计算量 | 减少 forward 次数 |
| 加速原理 | INT4 GEMM << FP16 GEMM | 一次 target forward 验证多个 draft token |
| 是否无损 | 有精度损失（perplexity 微增） | **完全无损**（输出分布 = 原始目标分布） |
| 正交性 | ✅ | ✅ 可与量化同时使用 |

---

## 2. 拒绝采样 (Rejection Sampling)

推测解码的数学核心是**拒绝采样**。

### 2.1 经典拒绝采样

**目标：** 从目标分布 $p(x)$ 采样，但只能从提议分布 $q(x)$ 高效采样。

**条件：** 存在常数 $M$ 使得 $\forall x: p(x) \leq M \cdot q(x)$。

**算法：**
```
loop:
    x ~ q(x)                     // 从提议分布采样
    u ~ Uniform(0, 1)            // 生成随机数
    if u < p(x) / (M * q(x)):    // 以概率 p/(Mq) 接受
        return x                 // 否则拒绝，重新采样
```

**正确性证明：** 接受样本的分布等于 $p(x)$：
$$P(\text{accept } x) = q(x) \cdot \frac{p(x)}{M \cdot q(x)} = \frac{p(x)}{M} \propto p(x)$$

### 2.2 推测解码中的拒绝采样

在推测解码中，我们从 draft 模型 $q(x_t \mid x_{<t})$ 生成候选 token，然后用目标模型 $p(x_t \mid x_{<t})$ 验证：

**核心算法：**
```
给定前缀 x_<t:
1. Draft: 用 draft model 生成候选 x_t ~ q(x_t | x_<t)
2. Verify: 用 target model 计算 p(x_t | x_<t) 和 q(x_t | x_<t)
3. Accept: 以概率 min(1, p(x_t | x_<t) / q(x_t | x_<t)) 接受
4. 若拒绝：从 p(x) - q(x) 的剩余分布修正采样
```

### 2.3 手工推导示例

假设 target 分布 $p = [0.7, 0.2, 0.1]$（token A/B/C），draft 分布 $q = [0.5, 0.3, 0.2]$，draft 采样得到 token A。

- 接受概率：$\alpha = \min(1, p(A) / q(A)) = \min(1, 0.7/0.5) = 1.0$ → **100% 接受**

如果 draft 采样得到 token B：
- 接受概率：$\alpha = \min(1, p(B) / q(B)) = \min(1, 0.2/0.3) = 0.667$
- 以 66.7% 概率接受 token B
- 以 33.3% 概率拒绝，并从修正分布采样：
  $$\max(0, p - q)_{\text{normalized}} = \frac{\max(0, [0.2, 0, 0])}{0.2} = [1.0, 0, 0]$$
  即：被拒绝后，从 target model 重新采样 → token A

---

## 3. Losslessness 证明

### 3.1 Leviathan et al. (2023) — Theorem 1

**声明：** 使用推测采样从 draft 模型 $q$ 和 target 模型 $p$ 生成的下一个 token，其分布精确等于 $p$ 的自回归分布。

**证明概要：**

对于任意 token $x$，它成为下一个 token 有两种方式：
1. 被 draft 采样，且被接受
2. 被拒绝后，从修正分布重新采样

$$P(\text{output} = x) = q(x) \cdot \min\left(1, \frac{p(x)}{q(x)}\right) + \sum_{y} q(y) \cdot \left(1 - \min\left(1, \frac{p(y)}{q(y)}\right)\right) \cdot \frac{\max(0, p(x) - q(x))}{\sum_{z} \max(0, p(z) - q(z))}$$

化简得 $P(\text{output} = x) = p(x)$。详细推导见 Leviathan et al. (2023) 附录 A。

**直观理解：**
- 如果 $q$ 与 $p$ 完全一致 → 所有 draft token 100% 被接受 → 理论最大加速
- 如果 $q$ 偏离 $p$ → 修正采样自动填补差异 → 永远输出正确的 $p$-分布

---

## 4. 加速比分析

### 4.1 期望加速比公式

单步推测解码的期望加速比：

$$\text{Speedup} = \frac{E[\#\text{accepted} + 1]}{T_{\text{target}}} \div \frac{1}{T_{\text{target}}} \cdot \frac{T_{\text{target}}}{T_{\text{draft}} \cdot \gamma + T_{\text{target}}} = \frac{E[\#\text{accepted} + 1]}{\gamma \cdot k + 1}$$

其中：
- $k$：draft 模型一次生成的 token 数（speculation length）
- $\gamma = T_{\text{draft}} / T_{\text{target}}$：draft model 相对 target model 的推理时间
- $E[\#\text{accepted}]$：期望接受的 draft token 数

### 4.2 关键 Tradeoff

$$\text{Speedup} \propto \frac{\text{acceptance\_rate} \times k}{\gamma \times k + 1}$$

**帕累托最优条件：**
- $\gamma$ ↓ （draft 越轻量）→ 分母小 → 加速好
- acceptance_rate ↑ （draft 与 target 越一致）→ 分子大 → 加速好
- **矛盾：** 轻量 draft 通常预测能力弱（$\gamma$ ↓ 但 acceptance_rate ↓）

各推测解码方法的本质是在这个 **Pareto 前沿**上寻找最优解。

### 4.3 多步推测

对于多步推测（一次 target forward 验证 $k$ 个 draft token）：

$$\text{Speedup}_k \approx \frac{1 - \alpha^{k+1}}{(1-\alpha)(\gamma \cdot k + 1)}$$

其中 $\alpha$ 是单步平均接受率。

**典型数值（$\alpha = 0.8, \gamma = 0.1$）：**
- $k=1$: Speedup ≈ 1.64×
- $k=3$: Speedup ≈ 2.30×
- $k=5$: Speedup ≈ 2.58×（边际收益递减）

---

## 5. Tree Attention 的数学

### 5.1 问题产生

当一次生成 $k$ 个 draft token 后，需要构建一个**多候选验证树**而不是单条序列。

### 5.2 树结构

从 $h$ 个 beam 出发，每个 beam 生成 $k$ 个候选：

```
        [start]
        /  |  \
      x1₁ x2₁ x3₁    (第1步: h=3 个候选)
      /|\  /|\  /|\
    ...  ...  ...    (第2步: 每个分叉)
```

### 5.3 Tree Attention Mask

在标准的因果注意力中，mask 是下三角矩阵（每个位置只能看到自身和之前的 token）。

在 Tree Attention 中：
- **祖先节点**对**后代节点**：允许注意力（因为它们有因果依赖）
- **兄弟节点**之间：**不允许**注意力（因为它们代表不同分支，相互独立）

**Mask 构造：**

对于 token $i$ 和 token $j$（$j < i$），如果 $j$ 不是 $i$ 在树上的祖先：
$$A[i, j] = -\infty \quad (\text{masked})$$
否则：
$$A[i, j] = 0 \quad (\text{allowed})$$

树结构通过将多个候选序列压缩成一批（batch）来实现并行验证。

### 5.4 Sequoia / SpecInfer 的树构造策略

- **SpecInfer：** 用 draft model 的 top-k logits 构造多叉树
- **Sequoia：** 动态调整树结构——在分歧大的位置增加分支，在预测一致的位置减少分支

---

## 在前沿方法中的应用

- `rejection_sampling` → [[leviathan-2023-speculative-decoding]] (speculative decoding core), [[chen-2023-speculative-sampling]]
- `acceptance_rate` → [[medusa]] (multi-head prediction → higher acceptance), [[eagle]] (feature-level → higher acceptance)
- `tree_attention` → [[specinfer]] (tree-based parallel verification), [[sequoia]] (dynamic tree structure)
- `draft_model_pareto` → [[distillspec]] (draft model distillation), [[dfalsh]], [[dspark]]
- `jacobi_decoding` → [[jacobi-decoding]], [[multi-token-prediction-meta]]
