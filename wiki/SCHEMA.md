# Wiki Schema

## Domain
LLM Efficient Inference — 大模型高效推理加速技术知识库，覆盖模型量化（Quantization）与推测解码（Speculative Decoding）。

## Conventions
- File names: lowercase, hyphens, no spaces (e.g., `gptq-quantization.md`)
- Every wiki page starts with YAML frontmatter (see below)
- Use `[[wikilinks]]` to link between pages (minimum 2 outbound links per page)
- When updating a page, always bump the `updated` date
- Every new page must be added to `index.md` under the correct section
- Every action must be appended to `log.md`
- **Provenance markers:** On pages that synthesize 3+ sources, append `^[raw/papers/source-file.md]` at the end of paragraphs whose claims come from a specific source.

## Frontmatter
```yaml
---
title: Page Title
created: YYYY-MM-DD
updated: YYYY-MM-DD
type: entity | concept | comparison | query | summary
tags: [from taxonomy below]
sources: [raw/papers/source-name.md]
confidence: high | medium | low
contested: true  # optional
contradictions: [other-page-slug]
---
```

## Tag Taxonomy

### Quantization
- `quantization` — 量化通用
- `weight-quantization` — 权重量化
- `activation-quantization` — 激活量化
- `kv-cache-quantization` — KV Cache 量化
- `ptq` — 训练后量化 (Post-Training Quantization)
- `qat` — 量化感知训练 (Quantization-Aware Training)
- `extreme-quantization` — 极限低比特量化 (≤2-bit)
- `vlm-quantization` — VLM/多模态模型量化
- `quantization-format` — 量化数据格式 (INT4/INT8/FP8/NF4)

### Speculative Decoding
- `speculative-decoding` — 推测解码通用
- `self-speculative` — 自推测解码 (Eagle, Medusa, DFlash, DSpark)
- `draft-model` — Draft 模型相关
- `tree-attention` — Tree Attention
- `multi-token-prediction` — 多 Token 预测

### Inference Systems
- `inference-framework` — 推理框架 (vLLM, SGLang, TensorRT-LLM, llama.cpp)
- `kernel-implementation` — CUDA/Triton kernel 实现
- `operator-dispatch` — 算子分发
- `model-adaptation` — 模型适配

### Foundations
- `math-foundation` — 数学基础
- `calibration` — 量化校准
- `outlier` — 激活 Outlier
- `survey` — 综述文章

### Meta
- `comparison` — 对比分析
- `timeline` — 时间线
- `controversy` — 争议/未解决问题
- `prediction` — 趋势预测

## Page Thresholds
- **Create a page** when an entity/concept appears in 2+ sources OR is central to one source
- **Add to existing page** when a source mentions something already covered
- **DON'T create a page** for passing mentions, minor details, or things outside the domain
- **Split a page** when it exceeds ~200 lines — break into sub-topics with cross-links
- **Archive a page** when its content is fully superseded — move to `_archive/`, remove from index

## Entity Pages
One page per notable entity (model, framework, company, paper). Include:
- Overview / what it is
- Key facts and dates
- Relationships to other entities ([[wikilinks]])
- Source references

## Concept Pages
One page per concept or topic. Include:
- Definition / explanation
- Current state of knowledge
- Open questions or debates
- Related concepts ([[wikilinks]])

## Comparison Pages
Side-by-side analyses. Include:
- What is being compared and why
- Dimensions of comparison (table format preferred)
- Verdict or synthesis
- Sources

## Update Policy
When new information conflicts with existing content:
1. Check the dates — newer sources generally supersede older ones
2. If genuinely contradictory, note both positions with dates and sources
3. Mark the contradiction in frontmatter: `contradictions: [page-name]`
4. Flag for user review in the lint report
