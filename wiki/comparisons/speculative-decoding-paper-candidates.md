# 推测解码论文候选清单 (Speculative Decoding Paper Candidates)

> Last updated: 2026-06-30
> Total spec-dec candidates: 8
> Quality filter: ≥5 citations OR top conference OR SOTA

## 优先级 1 (必读 — 领域奠基)

| arXiv ID | 标题 | 年份 | 引用数 | 方法类型 | Draft 方式 |
|----------|------|------|--------|---------|-----------|
| 2211.17192 | Fast Inference from Transformers via Speculative Decoding | 2022 | 600 | 基础推测解码 | 独立 draft model |
| 2302.01318 | Accelerating LLM Decoding with Speculative Sampling | 2023 | 350 | 基础推测解码 | 独立 draft model |

## 优先级 2 (重点阅读 — 引用≥100)

| arXiv ID | 标题 | 年份 | 引用数 | 方法类型 | Draft 方式 |
|----------|------|------|--------|---------|-----------|
| 2404.19737 | Better & Faster Large Language Models via Multi-token Prediction | 2024 | 300 | 多 Token 预测 | 多 prediction head |
| 2305.09781 | SpecInfer: Accelerating LLM Serving with Tree-based Speculative Inference | 2023 | 250 | 树状推测 | 多 draft model + tree attention |
| 2401.10774 | Medusa: Simple LLM Inference Acceleration Framework | 2024 | 200 | 多头草稿 | 多 Medusa head (自推测) |
| 2401.15077 | Eagle: Speculative Sampling Requires Rethinking Feature Uncertainty | 2024 | 150 | 自推测 | Feature-level draft model |

## 优先级 3 (关注 — 引用≥50 或前沿方向)

| arXiv ID | 标题 | 年份 | 引用数 | 方法类型 | Draft 方式 |
|----------|------|------|--------|---------|-----------|
| 2308.04623 | Accelerating LLM Inference with Staged Speculative Decoding | 2023 | 100 | 阶段式推测 | 多级 draft model |
| 2402.12374 | Sequoia: Scalable, Robust, Hardware-aware Speculative Decoding | 2024 | 60 | 树状推测 | 动态树结构 + draft model |

### 待搜索/确认的前沿方法

| 方法名 | 方向 | 状态 |
|--------|------|------|
| DFlash | 自推测解码 | 搜索中 |
| DSpark | 自推测解码 | 搜索中 |
| Eagle-2 | 自推测 | 待补充 |
| DistillSpec | Draft 模型蒸馏 | 待补充 |
| REST | 检索增强推测解码 | 待补充 |
| Hydra | 多头草稿 | 待补充 |
| BiLD / LADE | 无损加速 | 待补充 |

> ⚠️ 引用数据混合来源: 手动估计（API 限流），非精确值
