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

## [2026-07-01] audit | Phase 3 整改完成

### 实施规划修复
- 修复 `.hermes/plans/` 实现规划 Phase 编号: Phase 1-9 连续编号, Task 编号全程对齐 (2.x→3.x, 3→4, 4→5, 5→6, 6→7)
- 文件名修正: `2025-06-30` → `2026-06-30`

### 可追溯性补全
- Create: `wiki/raw/search_results/candidate-source-map.json` — 标注 27 篇候选论文发现来源 (17 篇来自搜索, 10 篇手动补充)
- Create: `wiki/comparisons/coverage-audit.md` — 四维覆盖度审计, 标注 🔴空白: MoE×4, FP8, Mixed-precision, Fine-grained mixed

### 引用数据
- Update: `citation_data.json` — AWQ 引用数从手动估计 800 → API 实测 1481
- Create: `scripts/retry_citations.py` — 批量重试脚本 (当前 3/28 成功, 其余 429 限流)

### 数学基础页面
- Update: 三篇数学基础页面 frontmatter `sources` 从空数组 → 各 6-7 条引用来源
- Fix: 三篇页面日期 `2025-06-30` → `2026-06-30`

### 候选清单
- Update: `quantization-paper-candidates.md` AWQ 引用数 800→1481
- Fix: 底部注释更新为精确引用数据来源

### 状态
- PROGRESS.md 整改清单: 10 项中 9 项完成, 1 项待执行 (工业博客搜索)

## [2026-07-01] create | Phase 5 深度阅读 — 优先级 2 推测解码论文精读 (4/4)

### 推测解码 (4篇)
- Create: `wiki/concepts/specinfer.md` — SpecInfer (2305.09781): 树状推测解码，多草稿模型 token tree 合并 + tree attention 并行验证，ASPLOS'24
- Create: `wiki/concepts/medusa.md` — Medusa (2401.10774): 多头草稿推测解码，Medusa-1 (冻结 Backbone, 无损) / Medusa-2 (联合微调)，无需独立草稿模型
- Create: `wiki/concepts/eagle.md` — EAGLE (2401.15077): 特征级自推测解码，在 hidden state 层面自回归推测，仅需 1 层 transformer draft model
- Create: `wiki/concepts/sequoia.md` — Sequoia (2402.12374): DP 最优树 + 硬件感知 + 鲁棒验证，最高 4.04× 加速

### 基础设施
- Fix: `wiki/comparisons/speculative-decoding-paper-candidates.md` — Eagle arXiv ID 修正: 2401.07851 (survey, 误) → 2401.15077 (正确)
- Update: `wiki/index.md` 更新至 18 页, 补全 4 篇推测解码方法索引

## [2026-07-01] ingest | Phase 4 深度阅读 — 优先级 1 论文精读 (6/6)

### 量化 (5篇)
- Create: `wiki/concepts/gptq.md` — GPTQ: 二阶 Hessian 误差补偿, 175B PTQ 标杆, INT3/4
- Create: `wiki/concepts/awq.md` — AWQ: 激活感知 per-channel scaling, TinyChat 推理框架, VLM 量化
- Create: `wiki/concepts/llm-int8.md` — LLM.int8(): 混合精度分解, emergent features, 175B 无损 INT8
- Create: `wiki/concepts/smoothquant.md` — SmoothQuant: outlier 迁移平滑变换, 首个 W8A8 通用方案
- Create: `wiki/concepts/qlora.md` — QLoRA: NF4 + 双重量化 + LoRA, 单 GPU 微调 65B

### 推测解码 (1篇)
- Create: `wiki/concepts/speculative-decoding-leviathan.md` — Leviathan 2023: 奠基之作, Theorem 1 losslessness 证明

### 基础设施
- Fix: `scripts/retry_citations.py` Python 类型注解兼容性 (Python <3.10 需要 `from __future__ import annotations`)
- Update: `wiki/index.md` 更新至 14 页, 补全 Quantization Methods / Speculative Decoding Methods 索引

## [2026-07-01] create | quantization-survey-notes
- Concept page: 量化综述阅读笔记 (Phase 2.4)
- Covers: Gholami 2021 (量化圣经, PTQ/QAT二分法), Nagel 2021 (Qualcomm白皮书, AdaRound+CLE), Krishnamoorthi 2018 (Google白皮书, per-channel量化), Jacob et al. 2018 (TF Lite INT8标准, 纯整数推理公式)
- Covers: 四篇综述的演化关系、思想传承链、关键概念统一梳理、阅读建议与后续方向
- Sources: 4 篇综述原文
- Cross-references: quantization-math-foundations, neural-network-quantization-foundations, gptq, awq, llm-int8, smoothquant, qlora

## [2026-07-01] create | speculative-decoding-implementation-survey
- Comparison page: 推测解码工业实现与生产案例调研 (Phase 5.2 + 5.4)
- Covers: vLLM (10+ 方法), TGI (2 方法), TensorRT-LLM (7 方法), SGLang (~3 方法)
- Dimensions: (1) 实现方式(Draft model/Medusa/Eagle/MTP/N-gram/ReDrafter/Lookahead), (2) 支持模型范围, (3) 性能提升数据, (4) 生产就绪度
- Includes: 总览对比表, 四大框架详细分析, 生产案例与技术博客收集 (NVIDIA 8 篇+, vLLM, HuggingFace), 方法选型建议
- Sources: vLLM docs, TGI docs, TensorRT-LLM docs, SGLang blog/lmsys.org, TensorRT-LLM blog
- Cross-references: speculative-decoding-paper-candidates, medusa, eagle, speculative-decoding-leviathan, multi-token-prediction
- Update: `wiki/index.md` Comparisons 4 → 5 页, 新增条目

## [2026-07-01] create | inference-framework-quantization-matrix
- Covers: vLLM, TensorRT-LLM, SGLang, llama.cpp, ExLlamaV2 五框架
- Dimensions: 量化方法 (AWQ/GPTQ/SmoothQuant/FP8/INT8/INT4/NVFP4/MXFP4/GGUF/EXL2/K-quant/I-quant/TQ), 精度等级 (Weight-only/W8A8/W4A8/KV Cache), 硬件后端 (CUDA/ROCm/Intel/Apple Silicon/CPU/Ascend/WebGPU)
- Sources: 各框架官方 README + 量化文档 (GitHub raw, docs)
- Cross-references: quantization-paper-candidates, awq, gptq, smoothquant, llm-int8
- Update: `wiki/index.md` Comparisons 4 → 4 页, 新增条目
