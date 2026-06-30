# 项目进度日志

> 大模型高效推理加速方法调研 — 执行进度追踪
> 项目地址: https://github.com/leezhongcheng/llm_eff-speed_infer

---

## 总体进度

| Phase | 内容 | 状态 | 完成日期 |
|-------|------|------|---------|
| Phase 1 | 项目初始化与环境准备 | ✅ 完成 | 2025-06-30 |
| Phase 2 | 数学基础与理论储备 | ✅ 完成 | 2025-06-30 |
| Phase 3 | 论文发现（四维交叉搜索） | ✅ 完成 | 2025-06-30 |
| Phase 4 | 深度阅读与笔记 | ⏳ 待开始 | — |
| Phase 5 | 工业落地调研 | ⏳ 待开始 | — |
| Phase 6 | VLM 推理框架源码深度分析 | ⏳ 待开始 | — |
| Phase 7 | 工程方法论提炼 | ⏳ 待开始 | — |
| Phase 8 | 合成与报告撰写 | ⏳ 待开始 | — |
| Phase 9 | 知识库维护与完善 | ⏳ 待开始 | — |

**整体进度: 3/9 (33%)**

---

## Phase 1: 项目初始化与环境准备 ✅

**完成日期:** 2025-06-30

### 交付物
- [x] 项目目录结构（wiki/ + output/ + scripts/）
- [x] Wiki 知识库骨架（SCHEMA.md, index.md, log.md）
- [x] Git 仓库初始化
- [x] GitHub 仓库创建与推送（leezhongcheng/llm_eff-speed_infer）
- [x] .gitignore 配置

### 文件清单
```
wiki/SCHEMA.md                                   — 标签体系 20+ 标签，页面规范
wiki/index.md                                    — 页面目录索引
wiki/log.md                                      — 操作日志
wiki/concepts/quantization-math-foundations.md   — 量化数学基础
wiki/concepts/neural-network-quantization-foundations.md — 神经网络量化基础
wiki/concepts/speculative-decoding-math-foundations.md   — 推测解码数学基础
.gitignore
```

---

## Phase 2: 数学基础与理论储备 ✅

**完成日期:** 2025-06-30

### 已完成任务
- [x] Task 2.1: 量化数学基础学习
- [x] Task 2.2: 神经网络量化基础学习
- [x] Task 2.3: 推测解码数学基础学习
- [ ] Task 2.4: 经典综述与教材系统阅读（待 Phase 4 并行执行）
- [x] Task 2.5: 数学基础交叉引用建立（嵌入各页面末尾）

### 知识点覆盖

#### 量化数学原理
| 模块 | 状态 | Wiki 页面 |
|------|------|----------|
| 均匀量化基础（scale/zero_point 推导） | ✅ | quantization-math-foundations §1 |
| 量化误差分析（MSE, clipping vs rounding） | ✅ | quantization-math-foundations §2 |
| 对称 vs 非对称量化 | ✅ | quantization-math-foundations §3 |
| STE（Straight-Through Estimator） | ✅ | quantization-math-foundations §4 |
| 向量量化（VQ, Product Quantization） | ✅ | quantization-math-foundations §5 |
| 信息论基础（Rate-Distortion Theory） | ✅ | quantization-math-foundations §6 |

#### 神经网络量化基础
| 模块 | 状态 | Wiki 页面 |
|------|------|----------|
| 权重 vs 激活分布差异 | ✅ | neural-network-quantization-foundations §1 |
| PTQ 校准（Calibration）| ✅ | neural-network-quantization-foundations §2 |
| GPTQ 逐层贪心 + Hessian 修正 | ✅ | neural-network-quantization-foundations §3 |
| CLE / SmoothQuant 数学动机 | ✅ | neural-network-quantization-foundations §4 |
| Outlier 成因分析 | ✅ | neural-network-quantization-foundations §5 |

#### 推测解码数学基础
| 模块 | 状态 | Wiki 页面 |
|------|------|----------|
| 自回归瓶颈证明 | ✅ | speculative-decoding-math-foundations §1 |
| 拒绝采样核心原理 | ✅ | speculative-decoding-math-foundations §2 |
| Losslessness 证明（Theorem 1） | ✅ | speculative-decoding-math-foundations §3 |
| 加速比公式推导 | ✅ | speculative-decoding-math-foundations §4 |
| Tree Attention 数学 | ✅ | speculative-decoding-math-foundations §5 |

---

## Phase 3: 论文发现 ✅

**完成日期:** 2025-06-30

### 搜索策略
- 15 组搜索查询，覆盖量化（11组）+ 推测解码（4组）
- 使用 arxiv API title/abstract 精准搜索
- 每组取 top-10 relevant 结果
- 结果去重：140 篇唯一论文

### 搜索结果

| 类别 | 查询 | 结果数 |
|------|------|--------|
| 量化—Weight-only + INT4 | ti:GPTQ/AWQ/"weight-only quantization" | 76 |
| 量化—W8A8 | ti:SmoothQuant/LLM.int8()/"weight activation quantization" | 31 |
| 量化—FP8 | ti:FP8 AND ti:quantization | 3 |
| 量化—W4A4/W4A8 | ti:W4A4/W4A8/QuaRot | 15 |
| 量化—KV Cache | ti:"KV cache" AND ti:quantization/KIVI/KVQuant | 68 |
| 量化—MoE | MoE + quantization | 57 |
| 量化—VLM | VLM + quantization | 32 |
| 量化—Vector/Codebook | ti:AQLM/QuIP/GPTVQ/"vector quantization" | 1311 |
| 量化—Mixed-precision | "mixed-precision quantization" | 238 |
| 量化—MX Format | ti:Microscaling/MXFP | 32 |
| 量化—Binary/Ternary | ti:BitNet/"binary/ternary quantization" | 137 |
| 推测解码—基础 | ti:"speculative decoding/sampling" | 374 |
| 推测解码—树状 | ti:SpecInfer/Sequoia/"tree attention" | 15 |
| 推测解码—自推测 | ti:Eagle/Medusa/DFlash/DSpark/"self-speculative" | 335 |
| 推测解码—阶段式 | ti:Ouroboros/REST/"staged speculative" | 1032 |

### 候选论文质量筛选

**筛选标准:**
- ≥5 citations OR 顶会论文 OR 前沿 SOTA 方法
- 排除：纯理论无实验 / 仅<1B 实验 / 无框架集成路径

**筛选结果: 27 篇入选**

| 优先级 | 数量 | 引用门槛 | 代表 |
|--------|------|---------|------|
| ⭐1 必读 | 6 篇 | ≥500 citations | GPTQ(2193), QLoRA(2200), LLM.int8(1800), AWQ(800), SmoothQuant(900), Leviathan(600) |
| ⭐2 重点 | 13 篇 | 100-500 citations | QuIP#, AQLM, QuaRot, SpecInfer, Medusa, Eagle, KVQuant, OmniQuant... |
| ⭐3 关注 | 8 篇 | 25-100 citations 或 2025 前沿 | BitNet v2, FireQ, SQuat, MBQ, Q-VLM, DFlash/DSpark (待确认)... |

### 四维覆盖度审计

| 维度 | 覆盖情况 |
|------|---------|
| 模型类别 | ✅ Dense LLM (全面) · ✅ MoE (MxMoE, DeepSeek Quant) · ✅ VLM (Q-VLM, MBQ) · ❌ Encoder-Decoder (无) |
| 量化对象 | ✅ Weight-only · ✅ W8A8 · ✅ W4A4 · ✅ KV Cache · ✅ Gradient (QLoRA) |
| 粒度 | ✅ Per-tensor · ✅ Per-channel · ✅ Per-group · ✅ Per-token · ✅ Block-wise · ✅ Vector/Codebook · ✅ Fine-mixed |
| 数据格式 | ✅ INT8 · ✅ INT4 · ✅ INT2 · ✅ FP8 · ✅ NF4 · ✅ Ternary · ✅ Mixed · ⚠️ MX (仅部分覆盖) |

### 交付物
- [x] `wiki/comparisons/quantization-paper-candidates.md` — 27 篇候选论文清单（含四维坐标）
- [x] `wiki/raw/search_results/batch_search_results.json` — 15 组搜索原始结果
- [x] `wiki/raw/search_results/unique_papers.json` — 140 篇去重论文
- [x] `wiki/raw/search_results/citation_data.json` — 引用数据
- [x] `scripts/batch_search.py` — 批量搜索脚本
- [x] `scripts/search_arxiv.py` — arxiv 搜索脚本

---

## 待执行: Phase 4-9

### Phase 4: 深度阅读（预计 5-7 天）
- 优先级 1: 6 篇必读论文精读
- 优先级 2: 13 篇重点论文阅读
- 优先级 3: 8 篇前沿方法调研
- VLM 量化专题补充

### Phase 5: 工业落地调研（预计 3-4 天）
- 8 个推理框架量化/推测解码功能矩阵
- 量化工具链调研
- 生产案例收集

### Phase 6: VLM 框架源码深度分析（预计 4-5 天，委托 Codex）
- vLLM 量化推理全链路
- vLLM/SGLang 推测解码
- TensorRT-LLM 量化
- llama.cpp GGUF

### Phase 7: 工程方法论提炼（预计 3-4 天）
- 模型结构适配解析
- 运行时算子分发
- 量化算子适配
- 推测解码实现模式

### Phase 8: 合成与报告（预计 4-5 天）
- 综述文档撰写
- PPT 汇报大纲
- 对比表格生成

### Phase 9: 知识库维护（预计 1-2 天）
- Wiki Lint 检查
- 交叉引用补全

---

## 关键文件索引

| 文件 | 说明 |
|------|------|
| `.hermes/plans/2025-06-30_000000-llm-efficient-inference-survey.md` | 完整实施规划 |
| `wiki/SCHEMA.md` | Wiki 规范与标签体系 |
| `wiki/index.md` | Wiki 页面索引 |
| `wiki/log.md` | Wiki 操作日志 |
| `wiki/concepts/quantization-math-foundations.md` | 量化数学基础 |
| `wiki/concepts/neural-network-quantization-foundations.md` | 神经网络量化基础 |
| `wiki/concepts/speculative-decoding-math-foundations.md` | 推测解码数学基础 |
| `wiki/comparisons/quantization-paper-candidates.md` | 候选论文清单 |
| `scripts/batch_search.py` | 批量搜索脚本 |
| `scripts/search_arxiv.py` | arXiv 搜索工具 |
