# Wiki Log

> Chronological record of all wiki actions. Append-only.
> Format: `## [YYYY-MM-DD] action | subject`
> Actions: ingest, update, query, lint, create, archive, delete

## [2026-06-30] create | Wiki initialized
- Domain: LLM Efficient Inference (模型量化 + 推测解码)
- Structure created with SCHEMA.md, index.md, log.md
- Project: /Users/lizhongcheng/workspace/llm_eff-speed_infer/

## [2026-06-30] create | quantization-math-foundations
- Concept page: 量化数学基础 (初稿)
- Covers: uniform quantization, error analysis, STE, VQ, information theory
- Sources: [ ] (待补充)
- Cross-references to GPTQ, QLoRA, AQLM, QuIP#, SmoothQuant, AWQ, KVQuant

## [2026-06-30] create | neural-network-quantization-foundations
- Concept page: 神经网络量化基础 (初稿)
- Covers: weight vs activation distribution, calibration, GPTQ greedy strategy, CLE/SmoothQuant, outlier analysis
- Sources: [ ] (待补充)

## [2026-06-30] create | speculative-decoding-math-foundations
- Concept page: 推测解码数学基础 (初稿)
- Covers: autoregressive bottleneck, rejection sampling, losslessness proof (Leviathan Theorem 1), speedup formula, Tree Attention
- Sources: [ ] (待补充 — Leviathan 2023 §3, Chen 2023 §2)

## [2026-06-30] create | search scripts
- Copied arxiv skill script → scripts/search_arxiv.py
- Created scripts/batch_search.py (15 queries, 4-dimension taxonomy)

## [2026-06-30] ingest | arXiv batch search results
- 15 search queries executed via scripts/batch_search.py
- 140 unique papers saved to wiki/raw/search_results/unique_papers.json
- Raw results: wiki/raw/search_results/batch_search_results.json

## [2026-06-30] create | quantization-paper-candidates
- 27 paper candidates selected (quality filtered)
- Priority tiers: ⭐1(6) / ⭐2(13) / ⭐3(8)
- 4-dimension annotations: model category, quantization target, granularity, data format
- ⚠️ Citation data incomplete (Semantic Scholar rate-limited, 26/28 errors)
- ⚠️ ~10 papers from manual addition, source not yet tracked

## [2026-06-30] audit | progress calibration
- PROGRESS.md rewritten with honest status (Phase 2→"初稿", Phase 3→"第一轮完成")
- .gitignore updated to track plan file
- Date corrections applied (2025→2026)
- Pending: citation re-fetch, source-map, coverage-audit, plan phase-number fix
