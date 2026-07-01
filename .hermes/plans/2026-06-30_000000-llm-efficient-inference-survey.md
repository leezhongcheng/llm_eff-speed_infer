# 大模型高效推理加速方法调研 — 实施规划

> **For Hermes:** 这是一个分阶段的研究调研项目，每阶段按 Task 逐项推进。复杂 coding 任务可委托 Codex。

**Goal:** 对模型量化（Quantization）和推测解码（Speculative Decoding）两大高效推理加速技术进行全面调研，涵盖学术前沿与工业落地，产出可同时作为个人学习资料和调研汇报蓝本的详尽文档。

**Architecture:** 基于 Karpathy LLM Wiki 模式构建知识库（`wiki/`），以 arxiv + Semantic Scholar 为论文发现与质量筛选管道，按"数学基础→论文发现→精读→工业调研→框架源码深度分析→工程方法论提炼→合成"九阶段推进。

**Tech Stack:** arXiv API, Semantic Scholar API, web_extract (论文全文), llm-wiki (知识管理), Codex (复杂代码分析)

---

## 调研范围定义

### 主题 A：模型量化 (Model Quantization) — 四维分类体系

**维度 1 — 模型类别:** Dense LLM / MoE / VLM / Encoder-Decoder

**维度 2 — 量化对象:**

| 对象 | 覆盖内容 |
|------|---------|
| Weight-only | GPTQ, AWQ, GGUF/GGML, SpQR, OWQ |
| Weight + Activation (W8A8) | SmoothQuant, LLM.int8(), QServe, Atom |
| Weight + Activation (W4A8/W4A4) | QuaRot, SpinQuant, QoQ |
| KV Cache | KIVI, KVQuant, ZipCache, IntactKV |
| Embedding / Gradient | QLoRA, FP8 training |

**维度 3 — 粒度类别:**

| 粒度 | 代表工作 |
|------|---------|
| Per-tensor | LLM.int8() 基础方案 |
| Per-channel / Per-row | AWQ per-channel scaling |
| Per-group (group_size=128) | GPTQ, AWQ (工业标准) |
| Per-token (Dynamic) | SmoothQuant, Atom |
| Block-wise | FP8 block scaling, K-quant |
| Vector-level / Codebook | AQLM, QuIP#, GPTVQ |
| Fine-grained mixed | SpQR, OWQ, PB-LLM |

**维度 4 — 量化数据格式:**

| 格式 | 代表工作 |
|------|---------|
| INT8 (wt or wt+act) | LLM.int8(), SmoothQuant |
| INT4 (PTQ 主流) | GPTQ, AWQ, GGUF |
| INT3/INT2 (极限) | — |
| FP8 (E4M3/E5M2, H100 原生) | FP8-LLM, Transformer Engine |
| FP4 / NF4 | QLoRA, FP4-LLM |
| Binary (1-bit) / Ternary (1.58-bit) | BitNet, BitNet b1.58 |
| Mixed-precision | SpQR, OWQ, PB-LLM |
| MX Format (Microscaling) | MX Alliance (MXFP8/6/4) |

### 主题 B：推测解码 (Speculative Decoding)

| 子方向 | 覆盖内容 |
|--------|---------|
| 基础方法 | Leviathan et al. (2023), Chen et al. (2023) |
| 树状推测 | SpecInfer, Sequoia |
| 多头草稿 | Medusa, Hydra, SpecTr |
| 自推测 (Self-Speculative) | Eagle, Eagle-2, DFlash, DSpark |
| Draft Model 优化 | 如何训练/选择最优 draft model, draft-model distillation |
| 阶段式推测 | Ouroboros, REST, Staged Speculative Decoding |
| 无损加速 | BiLD, LADE, DistillSpec |
| 多 token 预测 | Meta Multi-token Prediction (Gloeckle et al.), Jacobi Decoding |
| 系统工程 | 动态 draft 选择, 自适应 speculation length, Tree Attention 优化 |

### 工业落地

| 方向 | 覆盖项目 |
|------|---------|
| 推理框架量化支持 | vLLM, TensorRT-LLM, SGLang, TGI, llama.cpp, ExLlamaV2 |
| 推测解码实现 | vLLM, TGI, TensorRT-LLM, SGLang 的 spec decode 实现 |
| 量化工具链 | AutoGPTQ, AutoAWQ, bitsandbytes, Quark, NVIDIA Model Optimizer |
| 量化模型生产 | HuggingFace 量化模型生态、Ollama GGUF 分发、Apple MLX 量化 |
| VLM 量化推理 | LLaVA 量化推理、Qwen-VL 量化、多模态推理优化 |
| 生产案例 | 各厂落地经验（技术博客、工程分享） |

### 主题 C：数学基础与理论储备（新增）

> **目标：** 构建从"什么是量化"到"为什么 LLM 量化难"的完整数学地基，使论文调研有理论根基支撑。

#### C.1 量化数学原理

| 模块 | 知识点 | 学习产出 |
|------|--------|---------|
| 均匀量化基础 | scale factor (s), zero point (z), 量化/反量化公式：`q = round(x/s + z)`, `x̂ = s(q - z)` | 手工推导量化-反量化过程 |
| 量化误差分析 | 量化噪声模型、MSE vs clipping error tradeoff、量化范围选择（min-max vs MSE vs percentile） | 理解 "clipping 比 rounding 更重要" |
| 对称 vs 非对称量化 | `sym: q = round(x/s)` vs `asym: q = round((x - min)/s)`; 各有优劣的场景分析 | 理解为何 INT4 多用对称、INT8 多用非对称 |
| 梯度估计 (STE) | Straight-Through Estimator 的数学形式：前向量化/反向直通；为什么 STE 有效（理论分析） | 理解 QAT 的数学基础 |
| 非均匀量化 | Lloyd-Max 量化器、K-means 聚类量化；与均匀量化的误差下界比较 | 理解为何实际中均匀量化更常用（硬件友好） |
| 向量量化 (VQ) | 码本学习、Product Quantization (PQ)、残差 VQ；从信号处理到神经网络的迁移 | 理解 AQLM, QuIP 的数学源头 |
| 信息论基础 | 率失真理论 (Rate-Distortion Theory)、熵编码；模型压缩的理论下界 | 理解量化压缩的极限 |

#### C.2 神经网络量化基础

| 模块 | 知识点 | 学习产出 |
|------|--------|---------|
| 权重 vs 激活量化 | 权重分布（近似正态/拉普拉斯）vs 激活分布（长尾、outlier）；两者量化难度差异的根本原因 | 理解 "activation quantization 比 weight quantization 难一个数量级" |
| 校准 (Calibration) | 校准数据选择、逐层校准流程、KL 散度校准（TensorRT 方案）、MSE 校准 | 理解 PTQ 的核心流程 |
| 逐层 vs 全局量化 | 逐层 scale 分配、全局最优 vs 贪心逐层、跨层误差传播 | 理解 GPTQ 的逐层贪心策略的动机 |
| 跨层均衡 (CLE) | 利用 ReLU/GeLU 的缩放不变性做 cross-layer equalization；数学推导 | 理解 SmoothQuant 的前身 |
| Bias Correction | 量化引入的均值偏移及其修正；经验性 vs 分析性方法 | 理解 PTQ 后处理 |
| Outlier 问题 | 激活 outlier 的成因（LayerNorm + 注意力 softmax）、magnitude 差异可达 100× | 理解 LLM.int8() 和 SmoothQuant 的核心动机 |
| LLM 权重与激活特性 |  emergent features、rotary position encoding 对量化的影响、GQA/MQA 架构的量化差异 | 理解为什么 LLM 量化不同于传统 CV 模型量化 |

#### C.3 推测解码数学基础

| 模块 | 知识点 | 学习产出 |
|------|--------|---------|
| 自回归采样 | 从 `P(x_t | x_{<t})` 逐 token 采样的数学定义；自回归解码的串行瓶颈证明 | 理解为什么需要推测解码 |
| 拒绝采样 (Rejection Sampling) | 从 draft 分布 q 和目标分布 p 生成 p-分布的样本；接受概率公式：`min(1, p(x)/q(x))` | **这是推测解码的核心数学基础** |
| 推测解码的 losslessness 证明 | 证明修正后的输出分布等于目标模型的自回归分布（详见 Leviathan 2023 的 Theorem 1） | 理解为什么推测解码是"无损"的 |
| 接受率与加速比 | 期望加速比公式：`E[#accepted + 1] / (spec_len * cost_draft/cost_target + 1)` | 理解 draft 模型选择的核心 tradeoff |
| 多候选推测的数学 | tree attention mask 的构造、多路采样 vs 独立采样的分布修正 | 理解 SpecInfer/Medusa 的数学扩展 |

#### C.4 经典教材与综述资源

| 资源 | 说明 |
|------|------|
| Gholami et al. (2021) — "A Survey of Quantization Methods for Efficient Neural Network Inference" | 量化综述圣经，覆盖 pre-LLM 时代所有方法 |
| Nagel et al. (2021) — "A White Paper on Neural Network Quantization" | Qualcomm 白皮书，工业视角的量化入门 |
| Krishnamoorthi (2018) — "Quantizing deep convolutional networks for efficient inference: A whitepaper" | Google 量化白皮书，per-channel 量化基础 |
| Jacob et al. (2018) — "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" | TensorFlow Lite 量化方案，INT8 推理的工业标准 |
| Liang et al. (2021) — "Pruning and Quantization for Deep Neural Network Acceleration: A Survey" | 剪枝+量化联合综述 |
| Li et al. (2025) — "Quantization in the Era of Large Language Models: A Survey" | 最新 LLM 量化综述（如存在） |
| Leviathan et al. (2023) — Theorem 1 及其证明 | 推测解码理论基础的原始文献 |

---

## 文献质量标准

### 纳入标准（满足任一即可）
1. 顶会论文：NeurIPS/ICML/ICLR/ACL/EMNLP/CVPR/OSDI/MLSys 等
2. 高引用论文：Semantic Scholar 引用数 ≥ 20（新论文放宽至 ≥ 10）
3. 高影响力：`influentialCitationCount` ≥ 5
4. 工业标杆：来自 vLLM/llama.cpp/TGI/TensorRT-LLM 团队的技术报告或博客
5. SOTA 方法：在 Open LLM Leaderboard / LMSys 上有显著提升记录

### 排除标准
- 纯理论分析无实验验证的 workshop 论文
- 仅在极小模型（<1B）上验证的方法
- 已被后续工作证明有严重缺陷且未被修复的方法
- 与主流框架生态无任何集成路径的孤立方法

---

## Phase 1: 项目初始化与环境准备

### Task 1.1: 创建项目目录结构

**Objective:** 搭建项目骨架，包括 wiki 知识库和调研输出目录

**Files:**
- Create: `wiki/SCHEMA.md`
- Create: `wiki/index.md`
- Create: `wiki/log.md`
- Create: `wiki/raw/papers/` (via .gitkeep)
- Create: `wiki/raw/articles/` (via .gitkeep)
- Create: `wiki/entities/` (via .gitkeep)
- Create: `wiki/concepts/` (via .gitkeep)
- Create: `wiki/comparisons/` (via .gitkeep)
- Create: `wiki/queries/` (via .gitkeep)
- Create: `output/` (via .gitkeep)
- Create: `scripts/` (via .gitkeep)

**Step 1: 初始化 wiki 知识库**

SCHEMA.md 定义域为 "LLM Efficient Inference"，标签体系覆盖量化、推测解码、推理系统。

**Step 2: 创建调研输出目录**

`output/` 存放最终调研报告、PPT 大纲等。

**Step 3: 创建辅助脚本目录**

`scripts/` 存放 arxiv 搜索、引用分析等辅助脚本。

---

## Phase 2: 数学基础与理论储备（新增）

> **核心目标：** 在开始论文搜索之前，先建立完整的数学地基。了解"量化是什么"、"推测解码的数学原理是什么"、"为什么 LLM 量化比传统 CV 量化难"。这样读论文时不仅知道"怎么做"，更知道"为什么这样做"。

### Task 2.1: 量化数学基础学习

**Objective:** 掌握量化的核心数学——从信号处理的均匀量化到神经网络的 STE 梯度估计

**学习路径（由浅入深）：**

① **均匀量化的数学形式**（15 min）
   - 掌握 `q = clamp(round(x/s + z), q_min, q_max)` 和 `x̂ = s(q - z)` 的完整推导
   - 理解 `s = (max - min)/(q_max - q_min)` 的来源
   - 手工计算：给一组 FP16 权重 [0.2, -0.5, 1.3, -0.1]，量化到 INT4，求 s, z, q 和反量化值

② **量化误差分析**（20 min）
   - MSE = quantization_noise + clipping_noise
   - 为什么 clipping 比 rounding 更重要：outlier 被 clip 后误差远大于 round
   - 最优 clipping 范围选择：min-max / MSE / percentile / KL divergence
   - 阅读：Nagel et al. (2021) §2 "Quantization Fundamentals"

③ **对称 vs 非对称量化**（15 min）
   - 对称量化：zero_point = 0, 范围 [-max(|x|), +max(|x|)]
   - 非对称量化：zero_point ≠ 0, 范围 [min(x), max(x)]
   - 为什么 INT4 权重多用对称、INT8 激活多用非对称（分布形状决定）

④ **STE (Straight-Through Estimator)**（15 min）
   - 前向：`y = quantize(x)`；反向：`∂L/∂x ≈ ∂L/∂y`（直接跳过量化器）
   - 为什么 STE 有效：量化误差在高维空间中近似均匀分布，梯度期望不变
   - 阅读：Bengio et al. (2013) "Estimating or Propagating Gradients Through Stochastic Neurons"

⑤ **向量量化 (VQ) 与码本**（15 min）
   - K-means clustering → codebook learning
   - Product Quantization (PQ)：将高维向量分解为子向量分别量化
   - 从 Jégou et al. (2011) 的 PQ 到 AQLM 的应用

**输出:** `wiki/concepts/quantization-math-foundations.md` — 含公式推导、数值例子和交叉引用

---

### Task 2.2: 神经网络量化基础学习

**Objective:** 理解将量化应用到神经网络时的新问题——权重 vs 激活的不同分布、校准、跨层均衡等

**学习路径：**

① **权重 vs 激活的分布差异**（20 min）
   - 权重：各层近似正态/拉普拉斯分布，范围可控
   - 激活：长尾分布（outlier 问题），范围动态变化、token-dependent
   - 为什么 "activation is harder than weight"（激活的 outlier magnitude 可达权重的 100×）
   - 阅读：LLM.int8() §1-2 的 motivation

② **PTQ 校准 (Calibration) 流程**（20 min）
   - 校准数据：几百～几千个样本，覆盖典型分布
   - 逐层校准：在每层量化后、下一层输入前收集激活统计量
   - 校准方法对比：min-max / MSE / KL divergence (TensorRT) / percentile
   - 阅读：Google whitepaper (Krishnamoorthi 2018)

③ **GPTQ 的逐层贪心策略**（15 min）
   - 问题定义：`argmin_wq ||WX - WqX||²`（最小化输出误差而非权重误差）
   - 逐列量化 + Hessian 修正：量化第 i 列 → 更新剩余列的权重以补偿误差
   - 关键：使用输入激活的二阶信息 (H = 2XX^T) 做误差补偿

④ **SmoothQuant 的数学动机**（15 min）
   - 激活 outlier 出现在固定 channel → per-channel scaling 消除 outlier
   - 数学等价变换：`Y = XW = (X diag(s)^(-1)) · (diag(s) W)`（将量化难度从激活迁移到权重）
   - SmoothQuant 的"平滑因子"本质就是 per-channel 缩放

⑤ **Outlier 的成因分析**（10 min）
   - RMSNorm / LayerNorm 后的 emergent features
   - Attention softmax 产生的稀疏大值
   - RoPE 对通道分布的影响

**输出:** `wiki/concepts/neural-network-quantization-foundations.md`

---

### Task 2.3: 推测解码数学基础学习

**Objective:** 掌握推测解码的核心数学原理——拒绝采样和 losslessness 证明

**学习路径：**

① **自回归解码的串行瓶颈**（10 min）
   - 数学定义：`p(x) = ∏_t p(x_t | x_{<t})`
   - 每次生成一个 token，必须等前一个 token 的完整 forward（attention 计算 O(L²)）
   - 量化减少每次 forward 的计算量，推测解码减少 forward 次数

② **拒绝采样 (Rejection Sampling) 核心原理**（20 min）
   - 目标：从分布 p 采样，但只能从 q 高效采样且 p ≤ M·q 对于某个 M
   - 接受概率：`α(x) = p(x) / (M · q(x))`
   - 在推测解码中：M = 1 因为我们只关心 token 是否被接受（不需要精确匹配分布）
   - 实操：手工推导一个简单例子（p = [0.7, 0.2, 0.1], q = [0.5, 0.3, 0.2]）

③ **推测解码的 Losslessness 证明**（15 min）
   - Leviathan et al. (2023) Theorem 1：修正后样本的分布等于 p 的自回归分布
   - 关键证明步骤：在被接受的 token 之后，使用 p(x) - q(x) 的剩余概率进行修正采样
   - 直观理解：如果 q 与 p 一致，所有 token 被接受；如果 q 偏离 p，修正采样填补差距

④ **加速比分析**（15 min）
   - 期望加速比：`E[#accepted + 1] / (γ * spec_len + 1)` 其中 γ = cost_draft/cost_target
   - 接受率 α 每增加 0.1，加速比的变化
   - Draft 模型的帕累托最优：cost_draft 越小越好，但 acceptance rate 越高越好

⑤ **Tree Attention 的数学**（10 min）
   - 多候选序列的因果依赖关系形成有向树
   - Tree attention mask：只有祖先→后代的注意力允许，兄弟之间不可见
   - 树结构构造策略：从 top-k draft tokens 构建多叉树

**输出:** `wiki/concepts/speculative-decoding-math-foundations.md`

---

### Task 2.4: 经典综述与教材系统阅读

**Objective:** 系统阅读 3-4 篇量化/推测解码领域的经典综述，建立全局视野

**必读清单：**

| # | 文献 | 重点章节 | 时间 |
|---|------|---------|------|
| 1 | Gholami et al. (2021) — "A Survey of Quantization Methods" | §2 Quantization Fundamentals, §3 PTQ, §4 QAT | 45 min |
| 2 | Nagel et al. (2021) — "A White Paper on Neural Network Quantization" | §2-3 (基础), §4 PTQ, §5 QAT | 30 min |
| 3 | Krishnamoorthi (2018) — "Quantizing deep convolutional networks" | §2-3 (量化方案), §4 (训练) | 30 min |
| 4 | Jacob et al. (2018) — "Quantization and Training for Integer-Arithmetic-Only Inference" | §2 (量化推理公式), §3 (训练 with simulated quantization) | 30 min |

**输出:** 
- `wiki/concepts/quantization-survey-notes.md` — 综述核心要点笔记
- 更新 `wiki/index.md` 和 `wiki/log.md`

---

### Task 2.5: 数学基础交叉引用建立

**Objective:** 将基础概念与后续调研的前沿方法建立联系，形成知识网络

**交叉引用映射（示例）：**

```
uniform_quantization → GPTQ (per-group uniform quantization)
STE → QLoRA (STE for NF4 gradient)
vector_quantization → AQLM (codebook-based weight compression)
product_quantization → QuIP# (incoherence + PQ)
rejection_sampling → Leviathan 2023 (speculative decoding core)
calibration → AWQ (activation-aware calibration)
cross_layer_equalization → SmoothQuant (migration of quantization difficulty)
outlier_analysis → LLM.int8() (mixed-precision decomposition)
```

**Step:** 为每个基础概念页添加 `## 在前沿方法中的应用` 段落，链接到后续 Phase 将精读的具体论文。

**输出:** 各概念页的 `## 在前沿方法中的应用` 段落补全

---

## Phase 3: 论文发现（Paper Discovery）

### Task 3.1: 量化方向论文搜索（第一轮）—— 四维分类体系

**Objective:** 使用 arxiv API + Semantic Scholar 系统性搜索量化相关论文，覆盖模型类别、量化对象、粒度类别、数据格式四个维度，确保无盲区覆盖。

**策略:** 按四个维度交叉组合生成搜索关键词，每组取 top 15，去重后按引用数排序。最终每篇入选论文在候选清单中标注其所在的四个维度坐标。

---

#### 维度体系定义

##### 维度 1：模型类别 (Model Categories)

| 类别 | 说明 | 代表模型 | 搜索关键词追加 |
|------|------|---------|-------------|
| **Dense LLM** | 标准稠密大语言模型 | LLaMA, Qwen, Mistral, DeepSeek-V2, Gemma | (默认，大部分论文涵盖) |
| **MoE** | 混合专家模型 | Mixtral, DeepSeek-V2/V3, Qwen-MoE, DBRX | `"mixture of experts" quantization` |
| **VLM** | 视觉语言多模态模型 | LLaVA, Qwen-VL, InternVL, MiniCPM-V, BLIP-2, GPT-4V | `"vision language model" quantization` |
| **Encoder-Decoder** | 编码器-解码器架构 | T5, BART (经典引用仍在) | `"encoder-decoder" quantization` |
| **Diffusion / Image Gen** | 扩散模型/图像生成（边缘关联） | Stable Diffusion, DiT | `diffusion model quantization` (低优先级) |

##### 维度 2：量化对象 (Quantization Targets)

| 对象 | 说明 | 代表工作 | 搜索关键词 |
|------|------|---------|-----------|
| **Weight-only** | 仅权重量化，激活保持 FP16 | GPTQ, AWQ, GGUF, SpQR | `"weight-only quantization"` |
| **Weight + Activation (W8A8)** | 权重与激活均量化 | SmoothQuant, LLM.int8(), QServe, Atom | `"weight activation quantization" LLM` |
| **Weight + Activation (W4A8/W4A4)** | 低比特权重+低比特激活 | QuaRot, SpinQuant, QoQ | `W4A8 OR W4A4 quantization LLM` |
| **KV Cache-only** | 仅 KV Cache 量化 | KIVI, KVQuant, ZipCache, IntactKV | `"KV cache" quantization` |
| **Activation-only** | 仅激活量化（较少见） | RPTQ, Outlier Suppression+ | `activation quantization LLM` |
| **Gradient** | 训练梯度量化 | QLoRA (NF4+grad), FP8 training | `gradient quantization training` |
| **Embedding** | 嵌入层量化 | — | `embedding quantization LLM` (低优先级) |

##### 维度 3：粒度类别 (Granularity Categories)

| 粒度 | 说明 | 代表工作 | 搜索关键词 |
|------|------|---------|-----------|
| **Per-tensor** | 整个张量共享 scale/zp | LLM.int8() 的基础方案 | `"per-tensor quantization"` |
| **Per-channel / Per-row** | 每个通道/行独立 scale | AWQ per-channel scaling | `"per-channel quantization" LLM` |
| **Per-group (Group-wise)** | 每 N 个元素共享 scale（典型：group_size=128） | GPTQ, AWQ | `"group-wise quantization" LLM` |
| **Per-token (Dynamic)** | 每个 token 独立量化参数 | SmoothQuant, Atom | `"per-token quantization" OR "dynamic quantization"` |
| **Block-wise** | 更大粒度的块级量化 | FP8 block scaling, K-quant (Q4_K_M) | `"block-wise quantization" OR "sub-channel quantization"` |
| **Vector-level / Codebook** | 向量量化/码本压缩 | AQLM, QuIP#, GPTVQ | `"vector quantization" LLM OR codebook quantization` |
| **Fine-grained mixed** | 多粒度混合策略 | SpQR (敏感权重用更细粒度) | `"mixed granularity quantization"` |

##### 维度 4：量化数据格式 (Quantization Data Formats)

| 格式 | 范围/特点 | 代表工作 | 搜索关键词 |
|------|---------|---------|-----------|
| **INT8** | 对称/非对称, weight 或 weight+act | LLM.int8(), SmoothQuant | `INT8 quantization LLM` |
| **INT4** | 当前 PTQ 主流 | GPTQ, AWQ, GGUF | `INT4 quantization LLM` |
| **INT3/INT2** | 极限压缩 | — | `INT3 OR INT2 quantization LLM` |
| **FP8** | E4M3 / E5M2 格式，NVIDIA H100 原生支持 | FP8-LLM, Transformer Engine | `FP8 quantization LLM inference` |
| **FP4** | 4-bit 浮点 | NF4 (QLoRA), FP4-LLM | `FP4 quantization LLM` |
| **Binary (1-bit)** | BitNet 范式 | BitNet, BitNet b1.58 | `"1-bit" OR "binary" quantization LLM` |
| **Ternary (1.58-bit)** | {-1,0,+1} 三值 | BitNet b1.58 | `"ternary quantization" OR "1.58-bit"` |
| **Mixed-precision** | 不同层不同精度 | SpQR, OWQ, PB-LLM | `"mixed-precision quantization" LLM` |
| **NF4** | 4-bit NormalFloat（QLoRA 专用格式） | QLoRA | `NF4 quantization` |
| **MX Format (Microscaling)** | 微缩放共享指数格式 (MXFP8/MXFP6/MXFP4) | Microscaling (MX) Alliance | `Microscaling OR MXFP quantization` |

---

#### 搜索执行矩阵

按维度交叉组合，生成搜索关键词矩阵。每个交叉点一条搜索，取 top 15 结果。

**Dense LLM × Quantization Target：**

```
# Weight-only + INT4
- "GPTQ" OR "AWQ" OR "weight-only quantization" LLM INT4
# Weight+Activation + INT8/FP8
- "SmoothQuant" OR "LLM.int8()" quantization activation INT8
- "FP8 quantization" LLM inference
# W4A8/W4A4
- "W4A8" OR "W4A4" OR "weight 4-bit activation quantization" LLM
# KV Cache
- "KV cache" quantization compression LLM
```

**MoE × Quantization Target：**

```
- "mixture of experts" quantization INT4 INT8
- MoE quantization "weight-only" OR "activation"
- "DeepSeek" OR "Mixtral" quantization inference
```

**VLM × Quantization：**

```
- "vision language model" quantization INT4 INT8
- "VLM" quantization inference acceleration
- "multimodal large language model" quantization
- LLaVA quantization OR Qwen-VL quantization
- "vision transformer" quantization (视觉编码器量化)
```

**Granularity × Format Combinations：**

```
# Per-group INT4
- "group-wise quantization" GPTQ LLM
# Block-wise FP8
- "block-wise" FP8 quantization
# Vector-level / codebook based
- "vector quantization" LLM OR "AQLM" OR "QuIP"
# Fine-grained mixed precision
- "mixed-precision quantization" LLM sensitive
# Per-token dynamic quantization
- "per-token quantization" OR "dynamic quantization" LLM
# MX Format (Microscaling)
- "Microscaling" OR "MXFP" quantization LLM
```

---

**Step 1: 分批执行 arxiv 搜索**

对上述矩阵的每个交叉点，分批执行搜索。每批 5-6 个查询以避免 arxiv 速率限制。

**Step 2: 用 Semantic Scholar 获取引用数据**

对每篇 arxiv 结果，批量查询引用数和影响力引用数，滤除低质论文。

**Step 3: 建立四维标注的候选论文清单**

在 `wiki/comparisons/quantization-paper-candidates.md` 中记录所有通过质量筛选的论文，**每篇论文标注四维坐标**：

```markdown
| arXiv ID | 标题 | 年份 | 引用数 | 模型类别 | 量化对象 | 粒度 | 数据格式 | 优先级 |
|----------|------|------|--------|---------|---------|------|---------|--------|
| 2301.xxxx | GPTQ | 2023 | 500+ | Dense LLM | Weight-only | Per-group | INT4 | 1 |
| 2306.xxxx | AWQ | 2024 | 300+ | Dense LLM, VLM | Weight-only | Per-channel | INT4 | 1 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... |
```

**Step 4: 四维覆盖度检查**

搜索完成后，对照维度矩阵做覆盖度审计：
- 哪些维度组合已有充足论文 (≥3 篇高质量)?
- 哪些维度组合存在空白 (0 篇)?
- 空白区域是否需要扩大搜索或调整纳入标准?

**输出:** `wiki/comparisons/quantization-paper-candidates.md` + `wiki/comparisons/quantization-coverage-audit.md`

### Task 3.2: 推测解码方向论文搜索（第一轮）

**搜索关键词清单:**

```
# Foundational
- "speculative decoding" accelerating large language model
- "blockwise parallel decoding" OR "lossless acceleration" LLM

# Tree-based / Multi-draft
- "SpecInfer" OR "Sequoia" speculative decoding
- "tree attention" speculative decoding

# Self-speculative / Medusa-style / Eagle
- "Medusa" speculative decoding efficient
- "Eagle" speculative decoding LLM
- "self-speculative decoding" draft model

# Cutting-edge Self-Speculative (DFlash, DSpark, etc.)
- "DFlash" speculative decoding
- "DSpark" speculative decoding
- "dynamic speculative decoding" LLM efficiency

# Draft Model Training / Selection
- "draft model" training speculative decoding
- "distillation" speculative decoding draft model
- "optimal draft model" selection speculative decoding

# Staged / Cascading
- "staged speculative decoding" OR "Ouroboros" LLM
- "REST" speculative decoding retrieval
- "cascade" speculative decoding acceleration

# Multi-token prediction
- "multi-token prediction" language model
- "Jacobi decoding" OR "parallel decoding" LLM

# Systems / Engineering
- "speculative decoding" system implementation vLLM
- "speculative decoding" throughput optimization scheduling
- "speculative decoding" acceptance rate tree attention
```

**DFlash / DSpark 专项搜索策略：**

这些是较新的方法，可能发布在 arxiv 或技术博客上。除 arxiv 外额外搜索：

```
- web_search: "DFlash speculative decoding LLM"
- web_search: "DSpark speculative decoding LLM"
- web_search: "dynamic flash speculative decoding"
- arxiv: "dynamic AND speculative AND decoding" (broad search)
```

### Task 3.3: 工业技术博客和技术报告搜索

**Objective:** 搜索各推理框架、公司的技术博客和工程分享

**源清单:**
- vLLM 官方博客 (https://blog.vllm.ai/)
- llama.cpp GitHub Discussions / Releases
- NVIDIA Developer Blog (TensorRT-LLM)
- HuggingFace Blog (TGI, transformers quantization)
- Apple MLX Blog
- SGLang Blog
- Anyscale Blog (Ray + LLM serving)
- LMSys Blog (SGLang)
- DeepSpeed Blog
- PyTorch Blog (torchao, quantization)
- Google AI Blog
- Meta AI Blog
- Microsoft Research Blog
- Anthropic / OpenAI / DeepSeek 工程博客

**Step 1: 分批次 web_extract 各博客的量化/推测解码相关文章**

**Step 2: 保存到 `wiki/raw/articles/` 并在 index.md 索引**

### Task 3.4: 补充搜索（第二轮）—— 引用链追溯

**Objective:** 通过 "cited by" 和 "references" 关系，补充第一轮遗漏的重要论文

**Step 1: 对 top-10 高引论文，查询 Semantic Scholar citations (who cited it)**

**Step 2: 对 top-10 高引论文，查询 references (what it cites)**

**Step 3: 交叉验证，发现新论文加入候选清单**

---

## Phase 4: 深度阅读与笔记（Deep Reading）

### Task 4.1: 量化核心论文精读（优先级 1-2）—— 按四维坐标组织

**选文原则：** 每个维度至少有一篇代表性论文入选精读，关键维度（Weight-only + INT4 + Per-group）可多选。

**目标论文（初步清单，标注四维坐标）：**

| 优先级 | 论文 | 模型类别 | 量化对象 | 粒度 | 数据格式 | 理由 |
|--------|------|---------|---------|------|---------|------|
| 1 | GPTQ (Frantar et al., 2023) | Dense LLM | Weight-only | Per-group | INT4 | PTQ 标杆，几乎所有框架引用 |
| 1 | AWQ (Lin et al., 2024) | Dense LLM, VLM | Weight-only | Per-channel | INT4 | 激活感知量化，vLLM 默认支持 |
| 1 | SmoothQuant (Xiao et al., 2023) | Dense LLM | W8A8 | Per-token (dynamic) | INT8 | 解决激活 outlier，TensorRT-LLM 集成 |
| 1 | LLM.int8() (Dettmers et al., 2022) | Dense LLM | W8A8 | Per-tensor + mixed | INT8 | 开创性工作，mixed-precision decomposition |
| 1 | QLoRA (Dettmers et al., 2023) | Dense LLM | Weight + Gradient | Block-wise | NF4 | 量化+微调标杆，广泛使用 |
| 2 | GGUF/GGML (Gerganov) | Dense LLM, MoE | Weight-only | Block-wise (K-quant) | INT4/INT8 | llama.cpp 核心格式，工业落地最广 |
| 2 | AQLM (Egiazarian et al., 2024) | Dense LLM | Weight-only | Vector/Codebook | INT2 | 2-bit SOTA，多方引用 |
| 2 | QuIP# (Tseng et al., 2024) | Dense LLM | Weight-only | Vector/Codebook | INT2 | 2-bit 新 SOTA，incoherence processing |
| 2 | BitNet b1.58 (Ma et al., 2024) | Dense LLM | Weight+Act | Per-tensor | Ternary (1.58b) | 原生低比特训练新范式 |
| 2 | KIVI (Liu et al., 2024) | Dense LLM | KV Cache | Per-channel | INT4/INT2 | KV Cache 量化代表 |
| 2 | KVQuant (Hooper et al., 2024) | Dense LLM | KV Cache | Per-channel + non-uniform | INT4 | KV Cache 量化，TensorRT-LLM 集成 |
| 2 | FP8-LM (Peng et al., 2023) | Dense LLM | Weight+Act | Per-tensor/block | FP8 | FP8 推理方案，H100 时代关键 |
| 2 | QuaRot (Ashkboos et al., 2024) | Dense LLM | W4A4 | Per-group + rotation | INT4 | W4A4 端到端量化，消除 outlier |
| 2 | SpQR (Dettmers et al., 2023) | Dense LLM | Weight-only | Fine-grained mixed | Mixed (3-4b) | 敏感权重细粒度处理 |

**四维覆盖度自检：**

| 维度 | 覆盖情况 |
|------|---------|
| 模型类别 | ✅ Dense LLM (全面) · ⚠️ MoE (GGUF 间接覆盖) · ⚠️ VLM (仅 AWQ 标注支持) · ❌ Encoder-Decoder (无) |
| 量化对象 | ✅ Weight-only (多篇) · ✅ W8A8 · ✅ W4A4 · ✅ KV Cache · ✅ Gradient (QLoRA) |
| 粒度 | ✅ Per-tensor · ✅ Per-channel · ✅ Per-group · ✅ Per-token · ✅ Block-wise · ✅ Vector/Codebook · ✅ Fine-grained mixed |
| 数据格式 | ✅ INT8 · ✅ INT4 · ✅ INT2 · ✅ FP8 · ✅ NF4 · ✅ Ternary · ✅ Mixed |

> **⚠️ 盲区标注：** VLM 专用量化论文和 MoE 专用量化论文覆盖不足，将在 Task 3.3 专题补充。

**任务流程（每篇论文）：**
1. `web_extract` 获取论文全文（HTML 优先，PDF fallback）
2. 保存到 `wiki/raw/papers/`
3. 在 `wiki/concepts/` 创建对应概念页，包含：
   - 核心思想 (1-2 段)
   - 技术方案（方法概述 + 公式要点 + 架构图描述）
   - 关键结果（精度-速度 tradeoff 表）
   - 与其他方法的对比
   - 局限性 / 未解决的问题
   - [[wikilinks]] 到相关概念
4. 更新 `wiki/index.md`
5. 追加 `wiki/log.md`

### Task 4.2: 推测解码核心论文精读（优先级 1-2）

| 优先级 | 论文 | 方向 | 理由 |
|--------|------|------|------|
| 1 | Fast Inference from Transformers via Speculative Decoding (Leviathan et al., 2023) | 基础 | 开山之作，Theorem 1 losslessness 证明 |
| 1 | Accelerating LLM Decoding with Speculative Sampling (Chen et al., 2023) | 基础 | DeepMind 同步独立工作 |
| 1 | SpecInfer (Miao et al., 2024) | 树状推测 | tree-based parallel decoding, FlexFlow |
| 1 | Medusa (Cai et al., 2024) | 多头草稿 | 多 draft head，工程实用性强 |
| 1 | Eagle (Li et al., 2024) | 自推测 | 基于 feature-level 的自推测 |
| 2 | Eagle-2 (Li et al., 2024) | 自推测 | 改进版，SOTA |
| 2 | Sequoia (Chen et al., 2024) | 树状推测 | 动态树结构推测 |
| 2 | Ouroboros (Zhao et al., 2024) | 阶段式 | 阶段式推测解码 |
| 2 | Multi-Token Prediction (Gloeckle et al., 2024) | 多 token | Meta 多 token 预测 |
| 3 | DFlash (待搜索确认) | 自推测 | 动态 flash 推测解码，前沿方法 |
| 3 | DSpark (待搜索确认) | 自推测 | 前沿推测解码方法 |
| 3 | Hydra / SpecTr | 多头草稿 | 多 draft 方法补充 |
| 3 | REST (He et al., 2024) | 阶段式 | 基于检索的推测解码 |
| 3 | DistillSpec (Zhou et al., 2024) | Draft模型优化 | draft model 蒸馏 |
| 3 | BiLD / LADE | 无损加速 | 无损推测解码框架 |

> **注：** DFlash、DSpark 的具体论文信息将在 Phase 3 搜索后补充确认。优先级 3 的论文在 Phase 3 搜索完成后根据覆盖度决定是否精读。

### Task 4.3: VLM 量化专题论文精读

| 优先级 | 论文 |
|--------|------|
| 1 | LQER (2024) — Low-rank Quantization Error Reduction for LLMs |
| 1 | Q-VLM (2024) — Post-training Quantization for Vision-Language Models |
| 2 | SmoothQuant-VLM / AWQ-VLM 相关工作 |
| 2 | LLaVA 系列量化推理实践 |
| 2 | Qwen-VL 量化部署方案 |

---

## Phase 5: 工业落地调研

### Task 5.1: 推理框架量化功能对比

**Objective:** 系统梳理主流推理框架的量化支持矩阵

**调研维度：**
- 支持的量化方法 (AWQ, GPTQ, SmoothQuant, FP8, INT8, INT4, GGUF...)
- 量化精度 (weight-only, weight+activation, KV cache)
- 量化模型格式与转换工具
- 支持的硬件后端 (CUDA, ROCm, MPS, CPU, NPU)
- 性能基准 (throughput, latency, memory)

**目标框架：**
- vLLM (https://github.com/vllm-project/vllm)
- TensorRT-LLM (https://github.com/NVIDIA/TensorRT-LLM)
- SGLang (https://github.com/sgl-project/sglang)
- HuggingFace TGI (https://github.com/huggingface/text-generation-inference)
- llama.cpp (https://github.com/ggerganov/llama.cpp)
- ExLlamaV2 (https://github.com/turboderp/exllamav2)
- Apple MLX (https://github.com/ml-explore/mlx)
- Ollama (https://ollama.ai/)

**输出:** `wiki/comparisons/inference-framework-quantization-matrix.md`

### Task 5.2: 推测解码工业实现调研

**调研维度：**
- 实现方式 (draft model / Medusa head / Eagle)
- 支持模型范围
- 性能提升数据 (官方 benchmark)
- 配置复杂度
- 生产就绪度

**目标项目/博客：**
- vLLM Speculative Decoding 文档
- TGI 的 assisted generation
- TensorRT-LLM 的 speculative decoding 支持（Draft Target 模式, Medusa, Eagle）
- SGLang 的 EAGLE 集成
- NVIDIA TensorRT-LLM Blog: "Speculative Decoding in TensorRT-LLM"

### Task 5.3: 量化模型生产工艺调研

**Objective:** 了解工业界如何生产量化模型

- HuggingFace Hub 上量化模型分发流程
- AutoGPTQ / AutoAWQ 工具链
- GGUF 格式转换与量化工具 (llama.cpp `quantize`)
- NVIDIA TensorRT Model Optimizer (量化 pipeline)
- vLLM 量化模型加载与 serving
- 量化校准 (calibration) 数据选择策略
- 量化模型评估流程（perplexity, benchmark tasks）

### Task 5.4: 生产案例收集

**Objective:** 收集各厂商的量化推理落地经验

**源:**
- 各家技术博客中的 case study
- NVIDIA GTC 演讲中的量化实践
- HuggingFace 社区的量化模型排行榜
- LMSys Chatbot Arena 的量化模型表现

---

## Phase 6: VLM 推理框架源码级深度分析

> **核心目标：** 深入主流推理框架源码，理解量化推理与推测解码在工程上是如何落地的。不是看文档，而是看代码。

### Task 6.1: vLLM 量化推理全链路源码分析

**Complexity: HIGH | Delegate to: Codex**

**Objective:** 追踪 vLLM 从模型加载到量化推理输出的完整代码路径

**分析维度——模型结构适配解析 (Model Architecture Adaptation):**

追踪 vLLM 如何解析不同模型架构（LLaMA, Qwen, Mistral, DeepSeek...），并决定哪些层需要量化、哪些层保持高精度。

**关键代码路径：**
```
vllm/model_executor/models/      # 各模型架构定义
vllm/model_executor/layers/      # 量化层定义
vllm/config.py                   # 模型配置解析
vllm/model_executor/model_loader.py  # 模型加载入口
```

**分析要点：**
- `SupportsQuant` / `SupportsLoRA` 等接口如何标记层的量化能力
- 不同模型的 `forward()` 中 quantization 分支逻辑
- `QuantizationConfig` 如何从 config.json 解析并路由到具体实现
- 线性层 (Linear) 如何被替换为量化变体 (ColumnParallelLinear → QuantizedColumnParallelLinear)

**输出:** `wiki/concepts/vllm-quantization-architecture.md` — 带代码引用的架构分析

---

**分析维度——运行时算子分发 (Runtime Operator Dispatch):**

追踪量化算子如何在运行时根据精度类型分发到具体 kernel。

**关键代码路径：**
```
vllm/model_executor/layers/quantization/
  ├── gptq.py          # GPTQ 量化方法
  ├── awq.py           # AWQ 量化方法
  ├── fp8.py           # FP8 量化方法
  ├── compressed_tensors/  # 压缩张量方案
  ├── gguf.py          # GGUF 格式量化
  └── base.py          # QuantizeMethodBase 基类
```

**分析要点：**
- `QuantizeMethodBase` 子类层次结构
- `create_weights()` / `apply_weights()` 生命周期
- 不同量化方法的 kernel 选择逻辑（Marlin, ExLlama, cutlass, torch native）
- 如何根据 GPU 架构（SM80/SM90）选择最优 kernel
- 量化 scaling factor / zero point 的存储布局（packed vs unpacked）

**输出:** `wiki/concepts/vllm-quantization-operator-dispatch.md`

---

**分析维度——量化算子适配 (Quantization Operator Adaptation):**

深入理解量化 GEMM 的具体实现。

**关键代码路径：**
```
vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors.py
vllm/model_executor/layers/quantization/awq.py  →  AWQLinearMethod
vllm/model_executor/layers/quantization/gptq.py  →  GPTQLinearMethod
csrc/quantization/           # CUDA kernel 实现
```

**分析要点：**
- Marlin kernel (INT4 GPTQ) 的 warp-level 并行策略
- AWQ kernel 的激活感知 scaling 如何在推理时生效
- FP8 的 block-wise scaling 与 CUDA kernel 实现
- 量化 GEMM 的 tile 大小、shared memory 使用、bank conflict 避免策略

**输出:** `wiki/concepts/quantization-kernel-implementation-analysis.md`

---

### Task 6.2: vLLM / SGLang 推测解码源码分析

**Complexity: HIGH | Delegate to: Codex**

**Objective:** 追踪 speculative decoding 的完整 draft-verify 循环实现

**关键代码路径（vLLM）：**
```
vllm/spec_decode/
  ├── spec_decode_worker.py       # 推测解码 worker
  ├── draft_model_runner.py       # draft 模型执行
  ├── target_model_runner.py     # target 模型执行
  ├── metrics.py                  # 接受率等指标
  ├── batch_expansion.py          # 批次扩展逻辑
  ├── scorer.py                   # 验证评分
  ├── top1_proposer.py            # draft 生成 (Top-1)
  ├── medusa_worker.py            # Medusa 实现
  ├── eagle_worker.py             # Eagle 实现
  ├── ngram_worker.py             # N-gram 草稿
  ├── multi_step_worker.py        # 多步推测
  └── metrics.py
```

**分析要点：**

1. **Draft-Verify 循环的数据流：**
   - `propose()` → 生成 draft tokens
   - `score()` → target model forward 验证
   - `accept()` → 接受/拒绝决策
   - 循环控制：何时提前终止、何时重新 proposal

2. **批次扩展 (Batch Expansion) 机制：**
   - 如何将单序列扩展为多个候选序列
   - tree attention mask 的构建
   - KV cache 的复制和管理开销

3. **Medusa 实现分析：**
   - Medusa head 如何加载和初始化
   - top-k 候选生成策略
   - 与 base model 的权重共享

4. **Eagle 实现分析：**
   - Feature-level 自推测的具体实现
   - Draft model 的结构（浅层 Transformer）
   - 训练阶段的 distillation loss

5. **调度器集成：**
   - `Scheduler` 如何感知 speculative decode
   - 当 draft token 被拒绝时如何回退

6. **SGLang 的 EAGLE 实现对比：**
   - SGLang `speculative.py` 与 vLLM 的差异
   - RadixAttention 在 spec decode 下的适配

**输出:** `wiki/concepts/speculative-decoding-implementation-analysis.md`

---

### Task 6.3: TensorRT-LLM 量化与推测解码实现分析

**Complexity: HIGH | Delegate to: Codex**

**Objective:** 分析 TensorRT-LLM 中量化推理与推测解码的工程实现

**关键代码路径：**
```
tensorrt_llm/
├── quantization/            # 量化模块
│   ├── functional.py       # 量化 op 实现
│   └── mode.py             # 量化模式定义
├── models/                  # 模型量化适配
├── runtime/                 # 运行时执行
│   └── speculative_decoding/ # 推测解码
└── _torch/                  # PyTorch 前端
```

**分析要点：**
- INT4/INT8/FP8 的 kernel auto-tuning 机制
- SmoothQuant 如何 fuse 到模型图中
- TensorRT-LLM 的 "Draft Target" 推测解码模式
- Medusa 和 Eagle 的 TensorRT-LLM 实现
- `SpeculativeDecodingMode` 的状态机

**输出:** `wiki/concepts/tensorrt-llm-quantization-specdecode.md`

---

### Task 6.4: llama.cpp GGUF 量化实现分析

**Complexity: MEDIUM | Delegate to: Codex**

**分析要点：**
- GGUF 格式中量化参数的存储结构
- `ggml_quantize` 量化表（Q4_0, Q4_K_M, Q5_K_M 等）
- K-quant 的 block-wise 量化策略
- CPU/GPU 量化推理 kernel 的指令级优化（AVX2, NEON, CUDA）

**输出:** `wiki/concepts/llamacpp-gguf-quantization-internals.md`

---

## Phase 7: 工程方法论提炼

> **核心目标：** 从 Phase 5 的工业调研和 Phase 6 的源码分析中，提炼出可复用的工程模式和方法论。这不是文献综述——这是"如果你要从零搭建一个量化推理框架，你应该怎么做"的蓝图。

### Task 7.1: 提炼「模型结构适配解析」方法论

**Objective:** 总结工业框架如何实现模型无关的量化推理适配层

**方法论提炼维度：**

| 维度 | 关键模式 | 代表实现 |
|------|---------|---------|
| 配置解析 | `QuantizationConfig` 从 `config.json` 的 `quantization_config` 字段解析量化方法、bits、group_size、sym 等参数 | vLLM `QuantizationConfig` |
| 层替换 | 遍历模型 `nn.Module` 图，识别可量化的层（Linear, Embedding, LM Head），用量化变体替换 | vLLM `ModelLoader._load_model()` |
| 架构注册 | 每个模型架构注册其支持的量化方法列表（`supports_quantization` 方法） | vLLM `ModelRegistry` |
| 权重加载 | 量化权重可能以不同格式存储（packed INT4, safetensors, GGUF），需要统一的反量化加载路径 | vLLM `weight_utils.py` |
| 回退机制 | 当某层不支持目标量化方法时，fallback 到更高精度 | GPTQ 对 LM Head 的 float16 fallback |

**输出:** `wiki/concepts/engineering-pattern-model-adaptation.md`

---

### Task 7.2: 提炼「运行时算子分发」方法论

**Objective:** 总结量化 GEMM 算子的运行时选择与分发机制

**方法论提炼维度：**

| 维度 | 关键模式 | 代表实现 |
|------|---------|---------|
| Kernel 注册 | 每种量化方法注册多个 kernel 后端（Marlin, ExLlama, cutlass, torch, triton），运行时自动选择 | vLLM `AWQLinearMethod` / `GPTQLinearMethod` |
| 硬件检测 | 根据 GPU compute capability（SM80/86/89/90）选择最优 kernel 路径 | Marlin kernel SM80+ 要求 |
| 形状特化 | 对不同的 M/N/K 形状使用不同的 tile 配置或 kernel 实现 | TensorRT-LLM auto-tuning |
| 融合策略 | 量化反量化操作与 GEMM 融合为单一 kernel，避免中间精度损失 | FP8 block scaling + fused GEMM |
| 多后端抽象 | 统一 `QuantizeMethod` 接口层屏蔽 backend 差异 | vLLM `QuantizeMethodBase` |

**输出:** `wiki/concepts/engineering-pattern-operator-dispatch.md`

---

### Task 7.3: 提炼「量化算子适配」方法论

**Objective:** 总结从学术量化方法到生产级量化 kernel 的适配模式

**方法论提炼维度：**

| 维度 | 关键模式 |
|------|---------|
| 精度映射 | FP16→INT4/INT8/FP8 的 scale/zero-point 如何在内存中布局（per-tensor, per-channel, per-group） |
| 计算融合 | Weight dequant + activation quant/dequant + GEMM 融合为一个 kernel |
| 内存布局 | Packed format（INT4 两个值存一个 byte）vs unpacked，列优先 vs 行优先 |
| 校准策略 | 量化校准（calibration）的数据集选择、逐层 vs 全局校准、静态 vs 动态 quantization |

**输出:** `wiki/concepts/engineering-pattern-quantization-operator.md`

---

### Task 7.4: 提炼「推测解码方法实现」方法论

**Objective:** 总结推测解码的工程实现模式

**方法论提炼维度：**

| 维度 | 关键模式 | 代表实现 |
|------|---------|---------|
| Draft 生成 | draft model / Medusa head / Eagle / N-gram 四种模式的统一抽象接口 | vLLM `Proposer` / `DraftModelRunner` |
| 批次扩展 | 将 batch_size 序列扩展为 batch_size × spec_k 序列进行并行验证 | `BatchExpansion` |
| Tree Attention | 构造多候选序列的因果注意力 mask（树结构 mask 而非因果 mask） | vLLM `MultiStepWorker` |
| 接受率监控 | 实时统计 draft token 接受率，动态调整 speculation length | vLLM `SpecDecodeWorker._should_disable_spec_decode` |
| KV Cache 管理 | Draft 序列的 KV cache 复用与清理策略 | `copy_blocks` 优化 |
| 调度集成 | 推理调度器如何为推测解码留出 GPU 显存和时间片 | vLLM `Scheduler` spec decode 集成 |

**输出:** `wiki/concepts/engineering-pattern-speculative-decoding.md`

---

### Task 7.5: 撰写工程方法论总览文档

**Objective:** 将四个方法论文档合成为一份完整的工程实践指南

**输出:** `output/engineering-methodology-guide.md`

**文档结构：**
```
# 大模型量化推理工程方法论

## 1. 总览：量化推理框架的工程架构分层
- Layer 1: 模型适配层（解析 → 注册 → 层替换）
- Layer 2: 算子执行层（dispatch → kernel selection → execution）
- Layer 3: 推理调度层（batch → spec decode → KV cache）

## 2. 模型结构适配解析
## 3. 运行时算子分发
## 4. 量化算子适配
## 5. 推测解码方法实现
## 6. 跨框架设计模式对比
## 7. 实践建议：从头搭建量化推理框架的路线图
```

---

## Phase 8: 合成与报告撰写

### Task 8.1: 撰写技术综述文档

**Objective:** 将知识库中的笔记合成为结构化的综述文档

**文档结构:**

```markdown
# 大模型高效推理加速：量化与推测解码技术综述

## 1. 背景与问题定义
- LLM 推理效率瓶颈分析
- 量化与推测解码的互补关系

## 2. 数学基础（新增）
### 2.1 量化数学原理
   - 2.1.1 均匀量化公式与推导
   - 2.1.2 量化误差分析（MSE, clipping vs rounding）
   - 2.1.3 对称 vs 非对称量化
   - 2.1.4 梯度估计（STE）
   - 2.1.5 向量量化与码本学习
### 2.2 神经网络量化基础
   - 2.2.1 权重 vs 激活分布差异
   - 2.2.2 PTQ 校准流程
   - 2.2.3 逐层贪心量化策略
   - 2.2.4 跨层均衡（CLE）与 SmoothQuant 的数学动机
   - 2.2.5 LLM 激活 Outlier 成因分析
### 2.3 推测解码数学基础
   - 2.3.1 自回归解码的串行瓶颈证明
   - 2.3.2 拒绝采样与 losslessness 证明
   - 2.3.3 加速比公式推导与 tradeoff 分析
   - 2.3.4 Tree Attention 数学

## 3. 模型量化技术
### 2.1 训练后量化 (PTQ)
### 2.2 量化感知训练 (QAT)
### 2.3 极限低比特量化
### 2.4 激活量化与 KV Cache 量化
### 2.5 VLM 量化特殊性
### 2.6 量化方法对比总表

## 4. 推测解码技术
### 4.1 基础推测解码（Leviathan, Chen）
### 4.2 多头草稿（Medusa, Hydra, SpecTr）
### 4.3 树状推测解码（SpecInfer, Sequoia）
### 4.4 自推测解码（Eagle, Eagle-2, DFlash, DSpark）
### 4.5 Draft Model 优化（DistillSpec, 最优 draft 选择）
### 4.6 阶段式推测解码（Ouroboros, REST）
### 4.7 多 Token 预测（Meta MTP, Jacobi Decoding）
### 4.8 推测解码方法对比总表

## 4. 工业落地方案
### 4.1 推理框架量化支持矩阵
### 4.2 推测解码工程实现对比
### 4.3 量化模型生产 pipeline
### 4.4 VLM 量化推理实践

## 5. 量化推理工程方法论  ← 新增
### 5.1 框架架构分层总览
### 5.2 模型结构适配解析模式
### 5.3 运行时算子分发机制
### 5.4 量化算子适配实践
### 5.5 推测解码工程实现模式
### 5.6 跨框架设计模式对比

## 6. 趋势与展望
### 6.1 量化 + 推测解码的协同
### 6.2 硬件协同设计（Groq, Cerebras, NVIDIA Blackwell）
### 6.3 原生低比特训练（BitNet 类）
### 6.4 On-device 推理

## 参考文献
```

**输出:** `output/llm-efficient-inference-survey.md`

### Task 8.2: 制作 PPT 汇报大纲

**Objective:** 基于综述文档提取汇报蓝图

**输出:** `output/presentation-outline.md`

包含：每页 slide 标题、要点、建议配图/表格、演讲备注要点

### Task 8.3: 生成对比表格（独立文件）

**输出:**
- `output/comparison-tables/quantization-methods.md` — 所有量化方法的全面对比
- `output/comparison-tables/speculative-decoding-methods.md` — 所有推测解码方法对比
- `output/comparison-tables/framework-support-matrix.md` — 框架支持矩阵

---

## Phase 9: 知识库维护与完善

### Task 9.1: Wiki 健康检查（Lint）

**Objective:** 确保知识库质量

- 检查孤立页面（没有 inbound link）
- 检查断链 wikilink
- 检查 index.md 完整性
- 检查 frontmatter 规范
- 检查过期内容

### Task 9.2: 交叉引用补全

**Objective:** 在 all wiki 页面之间建立 >=2 条出链，确保概念间的联系网络完整

---

## 执行策略

### 并行化机会

- Phase 2（数学基础）中的量化基础 + 推测解码基础可同时学习
- Phase 3（论文发现）：量化搜索 + 推测解码搜索 + 工业博客搜索 可同时进行（三个 delegate_task）
- Phase 4（精读）：不同论文的精读可并行（每篇一个 subagent）
- Phase 5（工业调研）+ Phase 6（源码分析）：可部分并行——工业文档调研与源码分析互不阻塞
- Phase 6（源码分析）：vLLM 量化 / vLLM spec decode / TensorRT-LLM / llama.cpp 四个源码分析可并行（每个一个 Codex 委托）

### 节奏建议

```
Week 1: Phase 1 + Phase 2（项目搭建 + 数学基础储备）
Week 2: Phase 3（论文发现 + 覆盖度审计）
Week 3: Phase 4 + Phase 5 启动（核心论文精读 + 工业文档调研）
Week 4: Phase 5 完成 + Phase 6（工业调研收尾 + 源码级深度分析）
Week 5: Phase 7（工程方法论提炼）
Week 6: Phase 8（合成与报告撰写）
Week 7: Phase 9（知识库完善 + 润色 + 最终审查）
```

---

## 风险与注意事项

| 风险 | 缓解措施 |
|------|---------|
| 论文数量失控（搜索到太多低质论文） | 严格使用引用数阈值过滤；超过阈值时提示用户缩小范围 |
| 论文全文提取失败 | 优先 HTML 版；PDF backup；仍失败则仅基于 abstract 记录 |
| 工业博客断链/变更 | 保存全文到 `wiki/raw/articles/` 而非仅链接 |
| VLM 量化论文较少 | 扩展搜索范围至 CV 会议（CVPR/ECCV/ICCV） |
| 本地无法运行大模型做 benchmark | 改用代码分析方案，或引用公开 benchmark 数据 |
| 中文资料覆盖 | 中文技术博客（知乎、微信）作为辅助，但以英文一手资料为主 |

## 关键原则

1. **质量优先于数量**：宁精勿滥，每篇入选论文必须有明确入选理由
2. **可追溯**：每个结论标注来源 (wiki provenance markers)
3. **可复现**：实践环节的配置、命令、结果要完整记录
4. **及时沟通**：当搜索结果量过大/过小、方法范围需要调整时，及时确认
