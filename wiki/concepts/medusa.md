---
title: "Medusa: 多头解码加速框架"
arxiv_id: "2401.10774"
authors: "Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, Tri Dao"
year: 2024
citations: ~200
type: concept
tags: [speculative-decoding, self-speculative, multi-token-prediction, draft-model]
priority: 2
sources:
  - "Cai et al. (2024) — Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads (arXiv:2401.10774)"
confidence: high
---

# Medusa: 多头解码推测加速

## 核心思想

Cai et al. (2024) 提出了 Medusa，一种**无需独立草稿模型**的推测解码方案。核心洞察：

1. 传统的推测解码需要额外训练和维护一个独立的草稿模型（Leviathan et al.），这增加了部署复杂度和资源消耗
2. 与其用独立模型做草稿，不如在**目标模型之上嫁接多个额外的预测头 (Medusa heads)**，每个 head 直接预测未来第 k 个 token
3. 这些 Medusa heads 参数极少（几百万参数），几乎不影响推理速度，但能有效生成多个候选 token

**命名由来：** 希腊神话中 Medusa（美杜莎）的头发是许多条蛇。这里多个解码头如同美杜莎的蛇发，同时"看向"未来多个位置。

## 技术方案

### 1. Medusa Head 架构

```
目标 LLM Backbone (frozen 或 trainable)
         │
         ├──> LM Head (原始输出层) → 预测 token at t+0
         │
         ├──> Medusa Head 1 → 预测 token at t+1
         ├──> Medusa Head 2 → 预测 token at t+2
         ├──> Medusa Head 3 → 预测 token at t+3
         └──> ...（通常 3-5 个 head）
```

每个 Medusa head 是一个轻量级模块：
- 输入：目标模型最后一层 hidden state
- 结构：单层 FFN + residual connection（或类似结构）
- 参数量：每个 head ~1-5M 参数（vs Backbone 数十亿参数）

### 2. 两种微调策略

**Medusa-1：Backbone 冻结**
- 仅微调 Medusa heads
- 目标模型完全不变
- **保证无损 (lossless)**：Backbone 不改变，原始分布保持
- 加速比：~2.2×

**Medusa-2：Backbone 联合微调**
- 同时微调 Backbone + Medusa heads
- 使用特殊训练 recipe（如动态温度调节）保持 Backbone 能力
- Medusa heads 预测精度更高 → 更高加速比
- 加速比：2.3-3.6×
- 风险：若训练不当可能损害原始模型质量

### 3. Tree Attention 验证

与 [[specinfer]] 类似，Medusa 也使用 tree-based attention：

```
Step 1: 对于当前位置，每个 Medusa head 给出 top-k 候选
   Head 1 (t+1): [token_a1, token_b1, token_c1]  (top-3)
   Head 2 (t+2): [token_a2, token_b2, token_c2]  (top-3)
   Head 3 (t+3): [token_a3, token_b3, token_c3]  (top-3)

Step 2: 构建候选树（笛卡尔积/剪枝）
   root → a1 → a2 → a3
        → b1 → b2 → b3
        → c1 → c2 → c3
   (9 条候选路径)

Step 3: 目标模型使用 tree attention mask 一次验证所有路径
Step 4: 拒绝采样筛选 → 输出正确 token 序列
```

### 4. 扩展技术

**Self-Distillation（自蒸馏）**
- 当没有训练数据时，用目标模型自己生成训练数据
- 目标模型生成完整序列 → 用该序列训练 Medusa heads
- 实现零外部数据的 Medusa 训练

**Typical Acceptance（典型接受）**
- 替代标准拒绝采样
- 选择目标模型认为"足够好"的候选（而非严格的拒绝采样）
- 在生成质量几乎不变的情况下，提高接受率
- 适用于温度较高的场景

## 关键结果

### 加速性能

| 模型 | Medusa-1 | Medusa-2 | 质量损失 |
|------|----------|----------|---------|
| Vicuna-7B | **2.18×** | 2.83× | 无 |
| Vicuna-13B | 2.08× | 3.04× | 无 |
| Vicuna-33B | 1.83× | 2.65× | 无 |
| LLaMA-2-Chat-7B | - | **3.60×** | 无 |

### 与基准方法对比

| 方法 | 加速比 | 需要独立模型？ | 需要训练？ |
|------|--------|--------------|----------|
| 标准推测解码 (Leviathan) | 2-3× | 是 | 草稿模型需训练 |
| Medusa-1 | 2.2× | 否 | 仅 head（轻量） |
| Medusa-2 | 2.3-3.6× | 否 | Backbone + head |
| [[eagle]] | 2.7-3.5× | 否 | 特征级 draft model |

### 接受率

| 模型 | Top-1 接受率 | Top-3 接受率（tree） |
|------|-------------|---------------------|
| Vicuna-7B | ~65% | ~85% |
| Vicuna-13B | ~70% | ~88% |
| Vicuna-33B | ~75% | ~90% |

## 局限性

1. **Head 数量上限**：过多 Medusa head 会引入不可忽略的计算开销（每个 head 增加推理成本）
2. **训练复杂度**：Medusa-2 需要联合微调 Backbone，训练成本显著高于 Medusa-1
3. **跨模型迁移**：Medusa heads 针对特定 Backbone 训练，无法跨模型复用
4. **温度敏感**：高温度下 top-k 候选多样性降低收益
5. **长序列依赖**：第 k 个 Medusa head 需预测 k 步后的 token，预测难度随 k 增大而增大
6. **MoE 模型适配**：Mixtral 等 MoE 架构的 Medusa 适配需要额外工作

## 与其他方法的对比

| 维度 | Medusa | [[specinfer]] | [[eagle]] | [[sequoia]] |
|------|--------|--------------|-----------|-------------|
| 是否独立 draft | 否 | 是（多 SSM） | 否 | 是 |
| 草稿结构 | 多 head → top-k tree | 多模型合并 tree | 特征回归 → top-k tree | 动态规划最优 tree |
| 训练成本 | 低-中 | 低（使用现有小模型） | 中 | 低（使用现有小模型） |
| 无损保证 | Medusa-1 严格无损 | 是 | 是 | 是 |
| 开源 | 是 (FasterDecoding/Medusa) | 是 (FlexFlow) | 是 | 是 |

## 参见

- [[speculative-decoding-leviathan]] — 推测解码奠基之作
- [[specinfer]] — 树状推测解码
- [[eagle]] — 特征级自推测解码
- [[sequoia]] — 动态树推测解码
