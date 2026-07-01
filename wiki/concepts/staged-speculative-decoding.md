---
title: "Accelerating LLM Inference with Staged Speculative Decoding"
arxiv_id: "2308.04623"
authors: "Benjamin Spector, Chris Re"
year: 2023
citations: ~100
type: concept
tags: [speculative-decoding, staged, cascading, multi-level]
priority: 2
sources:
  - "Spector & Re (2023) — Accelerating LLM Inference with Staged Speculative Decoding — Stanford Hazy Research (arXiv:2308.04623)"
confidence: high
---

# Staged Speculative Decoding: 多级级联推测解码

## 核心思想

Staged Speculative Decoding 将单级推测解码推广到**多级级联 (multi-level cascade)**：使用一系列逐渐增大的模型 ($M_0 \ll M_1 \ll ... \ll M_k =$ target)，每一级验证前一级的输出。核心优势：

- 每级的 $c_{draft}/c_{target}$ 比值更优（vs 直接用最小模型做草稿）
- 级联结构使接受决策可以更精细地利用每个中间模型的分布信息
- 理论上加速比可以超过单级推测解码的上限

## 技术方案

### 1. 级联推测解码算法

```
Algorithm: Staged Speculative Decoding
Models: M₀ ≪ M₁ ≪ ... ≪ Mₖ = Target
Spec lengths: γ₀, γ₁, ..., γ_{k-1}

Stage 0: M₀ generates γ₀ draft tokens  [fastest model]
Stage 1: M₁ verifies/scorces γ₀ tokens [slightly larger]
         → accepts compatible tokens, rejects others
         → optionally generates additional tokens
...
Stage k: Mₖ (Target) final verification
```

### 2. 最优级联设计

**模型选择策略：**
- $M_0$：极快但略有质量（如 2-layer LM, n-gram model）
- $M_1$：速度和质量的中间权衡（如 125M 参数模型）
- $M_2$ = Target：全质量验证（70B 模型）

**推测长度分配：**
- 早期级（$M_0$→$M_1$）：较大的 $\gamma$（接受率相对高）
- 后期级（$M_1$→$M_2$）：较小的 $\gamma$（分布已较接近）

### 3. 理论加速比

设级联有 K 级模型，每级的草稿生成成本为 $c_i$，接受概率为 $\alpha_i$：

$$Speedup = \frac{\prod_{i=0}^{k-1} (\gamma_i \cdot \alpha_i + 1)}{\sum_{i=0}^{k-1} c_i \cdot \gamma_i + c_{target}}$$

**关键性质：**
- 当 K=1 时退化为标准推测解码
- 多级级联可以突破单级推测解码的加速比上限（通常 2-3× 上限由 $c_{draft}/c_{target}$ 约束）

## 关键结果

### T5 系列实验

| 级联配置 | 任务 | 加速比 |
|---------|------|--------|
| Small(77M)→Base(250M)→XXL(11B) | Summarization | **3.2×** |
| Small→Base→XXL | Translation | 3.0× |
| Small→XXL (单级基线) | Summarization | 2.7× |

三级级联比单级推测解码额外加速 **+18%**。

### 接受率分析

| 级联级 | 草稿模型 | 验证模型 | 接受率 |
|--------|---------|---------|--------|
| Stage 1 | Small (77M) | Base (250M) | ~78% |
| Stage 2 | Base (250M) | XXL (11B) | ~92% |

越接近 target 的模型级，接受率越高——因为它们的分布更相似。

## 与相关方法对比

| 方法 | 草稿模型数 | 级联 | 最大加速比 | 复杂度 |
|------|-----------|------|-----------|--------|
| Leviathan (单级) | 1 | ❌ | 2.7× | 低 |
| **Staged (多级)** | **2+** | **✅** | **3.2×** | **中** |
| SpecInfer (树状) | 1 | ❌ | 2.5× | 中 |
| Ouroboros (循环) | 1 (自回归) | ❌ | 2.8× | 高 |

## 局限性

1. **部署复杂**：需要加载多个模型（或至少 2 个），显存需求增加
2. **级联设计的手工调优**：模型选择、推测长度分配需要针对任务调整
3. **收益递减**：三级以上收益微乎其微，通常 2-3 级最优
4. **开源度低**：无广泛使用的开源实现，多为研究原型

## 在前沿方法中的应用

- Ouroboros 将级联推测解码与自回归草稿生成结合
- vLLM 的 multi-step speculative decoding 可视为二阶级联的工程实现
- TensorRT-LLM 的 "Draft Target" 模式支持多模型级联

## 参见

- [[speculative-decoding-leviathan]] — 单级推测解码基础
- [[specinfer]] — 树状推测解码
- [[speculative-decoding-math-foundations]] — 加速比公式推导
