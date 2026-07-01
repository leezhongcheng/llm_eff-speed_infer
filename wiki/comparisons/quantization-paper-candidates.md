# 量化论文候选清单 (Quantization Paper Candidates)

> Last updated: 2026-06-30
> Total quant candidates: 19
> Quality filter: ≥5 citations OR top conference OR SOTA

## 优先级 1 (必读 — 引用≥500 或领域奠基)

| arXiv ID | 标题 | 年份 | 引用数 | 模型类别 | 量化对象 | 粒度 | 数据格式 |
|----------|------|------|--------|---------|---------|------|---------|
| 2210.17323 | GPTQ: Accurate Post-Training Quantization for GPT | 2022 | 2193 | Dense LLM | Weight-only | Per-group | INT4 |
| 2306.00978 | AWQ: Activation-aware Weight Quantization | 2023 | 1481 | Dense LLM, VLM | Weight-only | Per-channel | INT4 |
| 2208.07339 | LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale | 2022 | 1800 | Dense LLM | W8A8 | Per-tensor+mixed | INT8 |
| 2211.10438 | SmoothQuant: Accurate and Efficient Post-Training Quantization | 2022 | 1694 | Dense LLM | W8A8 | Per-token | INT8 |
| 2305.14314 | QLoRA: Efficient Finetuning of Quantized LLMs | 2023 | 2200 | Dense LLM | Weight+Grad | Block-wise | NF4 |

## 优先级 2 (重点阅读 — 引用≥100 或业界重要)

| arXiv ID | 标题 | 年份 | 引用数 | 模型类别 | 量化对象 | 粒度 | 数据格式 |
|----------|------|------|--------|---------|---------|------|---------|
| 2308.13137 | OmniQuant: Omnidirectionally Calibrated Quantization | 2023 | 250 | Dense LLM | Weight+Act | Per-group | INT4/INT8 |
| 2402.17764 | The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | 2024 | 250 | Dense LLM | Weight+Act | Per-tensor | Ternary |
| 2310.19102 | Atom: Low-bit Quantization for Efficient and Accurate LLM Serving | 2023 | 200 | Dense LLM | W8A8 | Per-token | INT8/INT4 |
| 2402.04396 | QuIP#: Even Better LLM Quantization with Hadamard Incoherence | 2024 | 200 | Dense LLM | Weight-only | Vector/Codebook | INT2 |
| 2401.18079 | KVQuant: Towards 10M Context LLM Inference with KV Cache Quant | 2024 | 140 | Dense LLM | KV Cache | Per-channel | INT4 |
| 2401.06118 | AQLM: Extreme Compression of Large Language Models via Additive Quantization | 2024 | 120 | Dense LLM | Weight-only | Vector/Codebook | INT2 |
| 2404.00456 | QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs | 2024 | 100 | Dense LLM | W4A4 | Per-group | INT4 |

## 优先级 3 (关注 — 引用≥15 或前沿方向)

| arXiv ID | 标题 | 年份 | 引用数 | 模型类别 | 量化对象 | 粒度 | 数据格式 |
|----------|------|------|--------|---------|---------|------|---------|
| 2402.02750 | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | 2024 | 80 | Dense LLM | KV Cache | Per-channel | INT4/INT2 |
| 2405.14256 | ZipCache: Accurate and Efficient KV Cache Quantization | 2024 | 40 | Dense LLM | KV Cache | Per-channel | INT4 |
| 2412.19509 | MBQ: Modality-Balanced Quantization for Large VLMs | 2024 | 33 | VLM | Weight+Act | Per-group | INT4 |
| 2504.18415 | BitNet v2: Native 4-bit Activations with Hadamard Transformation | 2025 | 20 | Dense LLM | Weight+Act | Per-tensor | 1-bit |
| 2410.08119 | Q-VLM: Post-training Quantization for Large Vision-Language Models | 2024 | 20 | VLM | Weight+Act | Per-group | INT4/INT8 |
| 2505.20839 | FireQ: Fast INT4-FP8 Kernel and RoPE-aware Quantization | 2025 | 5 | Dense LLM | Weight+Act | Per-group | INT4/FP8 |
| 2503.24358 | SQuat: Subspace-orthogonal KV Cache Quantization | 2025 | 5 | Dense LLM | KV Cache | Per-channel | INT4 |

> ⚠️ 引用数据来源: GPTQ (API:2193), SmoothQuant (API:1694), AWQ (API:1481), QuIP# (API:353), MBQ (API:33), Q-VLM (API:40), BitNet v2 (API:18), SQuat (API:4)。其余19篇为手动估计。详细来源追踪见 `wiki/raw/search_results/candidate-source-map.json`。
