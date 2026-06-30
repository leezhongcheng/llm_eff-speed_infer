# 项目进度日志

> 大模型高效推理加速方法调研 — 执行进度追踪（已校准）
> 项目地址: https://github.com/leezhongcheng/llm_eff-speed_infer
> 最后审阅: 2026-06-30

---

## 总体进度

| Phase | 内容 | 状态 | 说明 |
|-------|------|------|------|
| Phase 1 | 项目初始化与环境准备 | ✅ 完成 | 目录结构、wiki骨架、git/github就绪 |
| Phase 2 | 数学基础与理论储备 | 🔶 初稿完成 | 3篇wiki核心笔记已写，但Task 2.4综述阅读未完成，3篇均缺来源标注 |
| Phase 3 | 论文发现 | 🔶 第一轮完成 | arXiv 15组搜索完成(140篇)，初版候选清单27篇；引用数据缺失(限流)、工业博客/引用链追溯/覆盖审计均未完成 |
| Phase 4 | 深度阅读与笔记 | ⏳ 待开始 | — |
| Phase 5 | 工业落地调研 | ⏳ 待开始 | — |
| Phase 6 | VLM推理框架源码分析 | ⏳ 待开始 | — |
| Phase 7 | 工程方法论提炼 | ⏳ 待开始 | — |
| Phase 8 | 合成与报告撰写 | ⏳ 待开始 | — |
| Phase 9 | 知识库维护与完善 | ⏳ 持续中 | 与后续阶段并行 |

**工作量进度估算:** 约 15-20%（骨架+资料池搭建完成，主体研究尚未开始）

---

## Phase 1: 项目初始化 ✅

**完成日期:** 2026-06-30

### 交付物 (Git 可验证)
- [x] 项目目录结构 (`wiki/`, `output/`, `scripts/`)
- [x] `wiki/SCHEMA.md` — 标签体系 20+ 标签
- [x] `wiki/index.md` — 页面目录索引
- [x] `wiki/log.md` — 操作日志
- [x] `.gitignore`
- [x] Git 初始化, GitHub: `leezhongcheng/llm_eff-speed_infer`

---

## Phase 2: 数学基础与理论储备 🔶 初稿完成

**提交日期:** 2026-06-30

### 任务完成情况

| Task | 内容 | 状态 | 备注 |
|------|------|------|------|
| 2.1 | 量化数学基础 | ✅ 初稿 | 覆盖均匀量化/误差分析/STE/VQ/信息论；缺引用来源 |
| 2.2 | 神经网络量化基础 | ✅ 初稿 | 覆盖权重vs激活/校准/GPTQ贪心/SmoothQuant/Outlier；缺引用来源 |
| 2.3 | 推测解码数学基础 | ✅ 初稿 | 覆盖拒绝采样/losslessness/加速比/Tree Attention；缺引用来源 |
| 2.4 | 经典综述阅读 | ❌ 未开始 | 计划中4篇综述(Gholami/Nagel/Krishnamoorthi/Jacob)均未读 |
| 2.5 | 交叉引用建立 | 🔶 部分 | 每篇末尾有"在前沿方法中的应用"段落，但链接目标页尚未创建 |

### 已知缺陷
- 三篇数学基础页面的 frontmatter `sources: []` 为空 — 这些内容基于通用知识撰写，缺少原始论文引用
- 应补充来源，例如 LLM.int8() 原始论文作为 Outlier 分析的引用，Leviathan 2023 作为推测解码证明的引用
- Task 2.4（综述阅读）建议与 Phase 4 深度阅读并行完成

---

## Phase 3: 论文发现 🔶 第一轮完成

**提交日期:** 2026-06-30

### 子阶段状态

| 子阶段 | 计划内容 | 状态 | 备注 |
|--------|---------|------|------|
| 3.1 | arXiv 第一轮搜索 | ✅ 完成 | 15组查询，140篇去重论文 |
| 3.2 | Semantic Scholar 引用数据 | ❌ 未完成 | 28次查询中26次限流(429)，仅GPTQ/MBQ成功 |
| 3.3 | 质量筛选 → 候选清单 | 🔶 初稿 | 27篇候选，引用数混合来源(手动估计+1条API) |
| 3.4 | 四维覆盖度审计 | ❌ 未完成 | 仅有口头描述，无独立审计文件 |
| 3.5 | 工业博客/技术报告搜索 | ❌ 未开始 | 13+源未访问 |
| 3.6 | 引用链追溯 | ❌ 未开始 | — |
| 3.7 | DFlash/DSpark 专项搜索 | ❌ 未开始 | — |

### arXiv 搜索覆盖 (15组)

| 方向 | 查询数 | 搜索结果 |
|------|--------|---------|
| 量化 | 11组 | Weight-only(76), W8A8(31), FP8(3), W4A4(15), KV Cache(68), MoE(57), VLM(32), Vector/Codebook(1311), Mixed-precision(238), MX(32), Binary/Ternary(137) |
| 推测解码 | 4组 | 基础(374), 树状(15), 自推测(335), 阶段式(1032) |

### 候选清单 (27篇，引用数混合来源)

| 优先级 | 数量 | 说明 |
|--------|------|------|
| ⭐1 必读 | 6篇 | GPTQ(API), AWQ(手估), LLM.int8(手估), SmoothQuant(手估), QLoRA(手估), Leviathan(手估) |
| ⭐2 重点 | 13篇 | QuIP#, AQLM, QuaRot, SpecInfer, Medusa, Eagle, KVQuant, OmniQuant... |
| ⭐3 关注 | 8篇 | BitNet v2, FireQ, SQuat, MBQ(API), Q-VLM, DFlash/DSpark(待确认)... |

### 可追溯性缺陷
- 27篇候选中有约10篇不在 140篇去重结果中 → 来自人工补充但无来源标注
- 引用数大部分为手动估计（基于领域常识），无法从仓库数据复现
- 候选清单生成脚本未保存，无法复现从140篇→27篇的筛选过程

### 待修复
1. 补充 Semantic Scholar 引用数据（延时重试）
2. 保存筛选脚本 `scripts/filter_candidates.py`
3. 创建 `wiki/raw/search_results/candidate-source-map.json` 标注每篇来源
4. 补全工业博客搜索 (Task 3.5)
5. 创建覆盖度审计文件 (Task 3.4)

---

## 仓库审计（基于审阅反馈）

### 已确认问题

| # | 问题 | 严重度 | 状态 |
|---|------|--------|------|
| 1 | PROGRESS.md 日期写为 2025-06-30 → 应为 2026-06-30 | 🔴 高 | ✅ 已修复 |
| 2 | Phase 2/3 标记为"完成"过于乐观 | 🔴 高 | ✅ 已修复 |
| 3 | citation_data.json 26/28条目为 HTTP 429 | 🟡 中 | ⏳ 待重试 |
| 4 | 候选清单10篇不在unique_papers中，无来源标注 | 🟡 中 | ⏳ 待补 |
| 5 | wiki/index.md 未更新(仍显示3页)，log.md 缺少Phase 3记录 | 🟡 中 | ⏳ 待补 |
| 6 | Phase编号不一致(实施规划中后半部分编号漂移) | 🟡 中 | ⏳ 待修复 |
| 7 | .gitignore 排除了 .hermes/plans/ → 计划文件不在仓库 | 🟡 中 | ✅ 已修复 |
| 8 | 三篇数学页面 sources: [] 为空 | 🟢 低 | ⏳ 待补充 |

---

## 整改清单

| # | 整改项 | 状态 |
|---|--------|------|
| 1 | 修正所有日期 2025→2026 | ✅ 已修复 |
| 2 | PROGRESS.md 重写，如实反映进度 | ✅ 已修复 |
| 3 | .gitignore 改为 `.hermes/tmp/`，纳入计划文件 | ✅ 已修复 |
| 4 | Semantic Scholar 引用数据重试 | ⏳ 待执行 |
| 5 | 创建 candidate-source-map.json | ⏳ 待执行 |
| 6 | 创建 coverage-audit.md | ⏳ 待执行 |
| 7 | 更新 wiki/index.md 和 wiki/log.md | ⏳ 待执行 |
| 8 | 修复实施规划 Phase 编号不一致 | ⏳ 待执行 |
| 9 | 数学页面补充 sources 引用 | ⏳ 待执行 |
| 10 | 工业博客搜索 (Phase 3.5) | ⏳ 待执行 |

---

## 关键文件索引

| 文件 | 说明 | Git跟踪 |
|------|------|---------|
| `.hermes/plans/2025-06-30_000000-llm-efficient-inference-survey.md` | 完整实施规划 (9 Phase) | ✅ 已纳入 |
| `PROGRESS.md` | 项目进度日志 | ✅ |
| `wiki/SCHEMA.md` | Wiki 标签体系与页面规范 | ✅ |
| `wiki/index.md` | Wiki 页面索引 | ✅ |
| `wiki/log.md` | Wiki 操作日志 | ✅ |
| `wiki/concepts/quantization-math-foundations.md` | 量化数学基础 (初稿) | ✅ |
| `wiki/concepts/neural-network-quantization-foundations.md` | 神经网络量化基础 (初稿) | ✅ |
| `wiki/concepts/speculative-decoding-math-foundations.md` | 推测解码数学基础 (初稿) | ✅ |
| `wiki/comparisons/quantization-paper-candidates.md` | 候选论文清单 (27篇) | ✅ |
| `wiki/raw/search_results/batch_search_results.json` | 15组搜索原始结果 | ✅ |
| `scripts/batch_search.py` | 批量搜索脚本 | ✅ |
| `scripts/search_arxiv.py` | arXiv 搜索工具 | ✅ |
