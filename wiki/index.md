# Wiki Index

> Content catalog. Every wiki page listed under its type with a one-line summary.
> Read this first to find relevant pages for any query.
**Last updated: 2026-07-01 | Total pages: 20+**

## Concepts

### Math Foundations (4)
- [[quantization-math-foundations]] — 量化数学基础：均匀量化、误差分析、STE、向量量化、信息论
- [[neural-network-quantization-foundations]] — 神经网络量化基础：权重vs激活、PTQ校准、Outlier成因
- [[speculative-decoding-math-foundations]] — 推测解码数学基础：拒绝采样、losslessness证明、加速比公式、Tree Attention
- [[quantization-survey-notes]] — 量化综述阅读笔记：4篇经典综述(Gholami/Nagel/Krishnamoorthi/Jacob)综合笔记

### Quantization Methods (11+)
- [[gptq]] — GPTQ (⭐1): 二阶 Hessian 误差补偿，175B PTQ 标杆，INT3/4 (Frantar 2023, 2193 cit)
- [[awq]] — AWQ (⭐1): 激活感知 per-channel scaling + TinyChat，VLM 量化首次可行 (Lin 2024, 1481 cit)
- [[llm-int8]] — LLM.int8() (⭐1): 混合精度分解 + emergent features，175B 无损 INT8 (Dettmers 2022)
- [[smoothquant]] — SmoothQuant (⭐1): outlier 迁移平滑变换，首个 W8A8 通用方案 (Xiao 2023)
- [[qlora]] — QLoRA (⭐1): NF4 + 双重量化 + LoRA，单 GPU 微调 65B 事实标准 (Dettmers 2023)
- [[aqlm]] — AQLM (⭐2): 加法量化，2-bit 向量码本压缩 (Egiazarian 2024) [sub-agent]
- [[quip-sharp]] — QuIP# (⭐2): 非相干处理 + 格点码本，2-bit SOTA (Tseng 2024, 353 cit)
- [[kvquant]] — KVQuant (⭐2): KV Cache 非均匀量化 + per-channel，TensorRT-LLM 集成 (Hooper 2024)
- [[omniquant]] — OmniQuant (⭐2): 全向校准，权重+激活联合量化 (2023)
- [[quarot]] — QuaRot (⭐2): 旋转矩阵消除 outlier，W4A4 端到端量化 (Ashkboos 2024) [sub-agent]
- [[atom-quantization]] — Atom (⭐2): W8A8 低比特量化服务 (2023) [sub-agent]
- [[bitnet-b158]] — BitNet b1.58 (⭐2): 原生 1.58-bit 训练新范式 (Ma 2024) [sub-agent]
- [[kivi]] — KIVI (⭐3): KV Cache 非对称 2-bit，方差感知分组 (Liu 2024)
- [[zipcache]] — ZipCache (⭐3): 显著 token 感知 KV Cache 量化 (2024)
- [[mbq]] — MBQ (⭐3): 模态平衡 VLM 量化 (2024, 33 cit)
- [[q-vlm]] — Q-VLM (⭐3): 跨模态校准 VLM 量化 (2024, 40 cit)
- [[bitnet-v2]] — BitNet v2 (⭐3): Hadamard 变换 + 原生 4-bit 激活 (2025, 18 cit)

### Speculative Decoding Methods (5+)
- [[speculative-decoding-leviathan]] — Leviathan 2023 (⭐1): 奠基之作，Theorem 1 losslessness (Leviathan 2023)
- [[speculative-sampling-chen]] — Chen 2023 (⭐1): DeepMind 独立工作，Chinchilla 70B 验证
- [[multi-token-prediction]] — Multi-Token Prediction (⭐2): Meta MTP，训练时多 token 预测 + 自推测 (Gloeckle 2024)
- [[staged-speculative-decoding]] — Staged Spec Dec (⭐2): 多级级联推测解码 (Spector 2023)
- [[specinfer]] — SpecInfer (⭐2): 树状推测解码 (Miao 2023) [sub-agent]
- [[medusa]] — Medusa (⭐2): 多头草稿推测解码 (Cai 2024) [sub-agent]
- [[eagle]] — Eagle (⭐2): 特征级自推测解码 (Li 2024) [sub-agent]
- [[sequoia]] — Sequoia (⭐2): 动态树结构推测解码 (Chen 2024) [sub-agent]

### VLM Quantization (2)
- [[mbq]] — 模态平衡 VLM 量化
- [[q-vlm]] — 跨模态校准 VLM 量化

## Comparisons (5)
- [[quantization-paper-candidates]] — 量化候选清单: 19篇，四维坐标
- [[speculative-decoding-paper-candidates]] — 推测解码候选清单: 8篇，按方法分类
- [[coverage-audit]] — 四维覆盖度审计: 🔴空白标注
- [[inference-framework-quantization-matrix]] — 主流推理框架量化支持矩阵: vLLM/TensorRT-LLM/SGLang/llama.cpp/ExLlamaV2 五框架对比
- [[speculative-decoding-implementation-survey]] — 推测解码工业实现与生产案例调研: vLLM/TGI/TensorRT-LLM/SGLang 四框架对比 + 生产案例

## Data
- `wiki/raw/search_results/batch_search_results.json` — 15组搜索 (140篇)
- `wiki/raw/search_results/citation_data.json` — 引用数据 (8/28)
- `wiki/raw/search_results/candidate-source-map.json` — 来源追溯
