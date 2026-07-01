# 四维覆盖度审计 (Coverage Audit)

> Last updated: 2026-07-01
> 审计对象: `wiki/comparisons/quantization-paper-candidates.md` (19篇)
> 维度体系: 模型类别 × 量化对象 × 粒度 × 数据格式

## 审计方法

对照四维分类体系，逐维度统计候选论文覆盖情况，标注空白区域和弱覆盖区域。

---

## 维度 1: 模型类别覆盖

| 类别 | 候选数 | 论文 | 评估 |
|------|--------|------|------|
| Dense LLM | 16 | GPTQ, AWQ, LLM.int8(), SmoothQuant, QLoRA, AQLM, QuIP#, BitNet b1.58, QuaRot, OmniQuant, Atom, KVQuant, KIVI, ZipCache, BitNet v2, FireQ, SQuat | ✅ 全覆盖 |
| MoE | 0 | — | 🔴 空白 |
| VLM | 3 | AWQ (标注支持), MBQ, Q-VLM | 🔶 弱覆盖 (仅2篇专用) |
| Encoder-Decoder | 0 | — | 🔴 空白 |

### 模型类别整改建议
- **MoE**: 需补充搜索 Mixtral/DeepSeek-V2 的量化方案。典型工作: QMoE (Frantar 2024), MC-MoE
- **Encoder-Decoder**: T5/BART 的 INT8 量化有成熟方案 (FastFormers, TurboTransformers)，可以低优先级补充

---

## 维度 2: 量化对象覆盖

| 对象 | 候选数 | 论文 | 评估 |
|------|--------|------|------|
| Weight-only | 4 | GPTQ, AWQ, AQLM, QuIP# | ✅ 充足 |
| W8A8 (Weight+Act) | 3 | LLM.int8(), SmoothQuant, Atom | ✅ 充足 |
| W4A4 | 1 | QuaRot | 🔶 弱覆盖 |
| KV Cache | 4 | KVQuant, KIVI, ZipCache, SQuat | ✅ 充足 |
| Weight+Gradient | 1 | QLoRA (NF4) | 🔶 弱覆盖 |
| Activation-only | 0 | — | 🟡 低优先级空白 |
| Embedding | 0 | — | 🟡 低优先级空白 |

### 量化对象整改建议
- **W4A4**: QuaRot 外应补充 SpinQuant (2024), QoQ (2024)。这是前沿方向，2024年新 SOTA
- **Weight+Gradient**: QLoRA 代表训练侧，可补充 FP8 training 方案 (Transformer Engine)

---

## 维度 3: 粒度覆盖

| 粒度 | 候选数 | 论文 | 评估 |
|------|--------|------|------|
| Per-tensor | 2 | LLM.int8() (基础), BitNet v2 | ✅ 有代表 |
| Per-channel | 4 | AWQ, KVQuant, KIVI, SQuat | ✅ 充足 |
| Per-group | 4 | GPTQ, OmniQuant, QuaRot, MBQ, Q-VLM, FireQ | ✅ 充足 |
| Per-token (Dynamic) | 2 | SmoothQuant, Atom | ✅ 有代表 |
| Block-wise | 1 | QLoRA (block-wise NF4) | 🔶 弱覆盖 |
| Vector/Codebook | 2 | AQLM, QuIP# | ✅ 有代表 |
| Fine-grained mixed | 0 | — | 🔴 空白 |
| Non-uniform | 1 | KVQuant | 🔶 弱覆盖 |

### 粒度整改建议
- **Fine-grained mixed**: SpQR (Dettmers 2023) 是本维度的代表，在搜索结果的 unique_papers 中有但未被纳入候选清单
- **Block-wise**: 补充 FP8 block scaling / K-quant 的实现分析 (llama.cpp)
- **Non-uniform**: 可补充 GPTVQ (van Baalen 2024) 的 non-uniform quantization

---

## 维度 4: 数据格式覆盖

| 格式 | 候选数 | 论文 | 评估 |
|------|--------|------|------|
| INT8 | 3 | LLM.int8(), SmoothQuant, Atom | ✅ 充足 |
| INT4 | 9 | GPTQ, AWQ, OmniQuant, QuaRot, KVQuant, KIVI, ZipCache, MBQ, Q-VLM | ✅ 充足 |
| INT2 | 3 | AQLM, QuIP#, KIVI (部分) | ✅ 有代表 |
| FP8 | 1 | FireQ (INT4/FP8混合) | 🔶 弱覆盖 |
| NF4 | 1 | QLoRA | 🔶 弱覆盖 |
| Ternary (1.58-bit) | 1 | BitNet b1.58 | 🔶 弱覆盖 |
| Binary (1-bit) | 1 | BitNet v2 | 🔶 弱覆盖 |
| Mixed-precision | 0 | — | 🔴 空白 |
| MX Format | 0 | — | 🔴 空白 |

### 数据格式整改建议
- **FP8**: 补充 FP8-LLM (Peng 2023), Transformer Engine, FP8 training 方案
- **Mixed-precision**: SpQR, OWQ, PB-LLM 均在搜索池中，需纳入候选
- **MX Format**: 搜索 arXiv "Microscaling" 或 "MXFP" 补充
- **NF4**: QLoRA 一篇覆盖，精度格式维度足够

---

## 交叉维度覆盖热力图

|  | Weight-only | W8A8 | W4A4 | KV Cache | Gradient |
|--|------------|------|------|----------|----------|
| **Dense LLM** | ✅ 3篇 | ✅ 3篇 | ✅ 1篇 | ✅ 4篇 | ✅ 1篇 |
| **MoE** | 🔴 0 | 🔴 0 | 🔴 0 | 🔴 0 | 🔴 0 |
| **VLM** | ✅ AWQ | 🔴 0 | 🔴 0 | 🔴 0 | 🔴 0 |
| **Enc-Dec** | 🔴 0 | 🔴 0 | 🔴 0 | 🔴 0 | 🔴 0 |

**最严重的空白组合:**
1. 🔴 MoE × 所有量化对象 (4个组合全空)
2. 🔴 VLM × W8A8 / W4A4 / KV Cache (3个组合全空)
3. 🔴 Fine-grained mixed × 所有 (1个组合)
4. 🔴 Mixed-precision format × 所有 (1个组合)

---

## 搜索覆盖检查: 15组搜索 vs 候选覆盖

| 搜索组 | 搜索论文数 | 入选候选数 | 转化率 |
|--------|-----------|-----------|--------|
| Weight-only + INT4 | 76 | 2 (GPTQ, AWQ) | 2.6% |
| W8A8 | 31 | 3 (LLM.int8, SmoothQuant, Atom) | 9.7% |
| FP8 | 3 | 0 | 🔴 0% |
| W4A4 | 15 | 1 (QuaRot) | 6.7% |
| KV Cache | 68 | 4 (KVQuant, KIVI, ZipCache, SQuat) | 5.9% |
| MoE | 57 | 0 | 🔴 0% |
| VLM | 32 | 2 (Q-VLM, MBQ) | 6.3% |
| Vector/Codebook | 1311 | 2 (AQLM, QuIP#) | 0.2% |
| Mixed-precision | 238 | 0 | 🔴 0% |
| MX Format | 32 | 0 | 🔴 0% |
| Binary/Ternary | 137 | 2 (BitNet b1.58, BitNet v2) | 1.5% |
| 推测解码-基础 | 374 | 2 | 0.5% |
| 推测解码-树状 | 15 | 2 | 13.3% |
| 推测解码-自推测 | 335 | 1 (Eagle) | 0.3% |
| 推测解码-阶段式 | 1032 | 1 | 0.1% |

### 搜索阶段结论
- **FP8, MoE, Mixed-precision, MX Format** 四组的搜索结果为0候选入选 → 需扩宽搜索词或降低引用阈值
- **推测解码** 方向总体仅5篇候选，远少于量化的19篇 → Phase 3.2、3.4、3.5、3.6、3.7 均未完成
- **Vector/Codebook** 搜索结果量大(1311篇)但入选仅2篇 → 搜索词过宽，需更精准

---

## 整改优先级

| 优先级 | 问题 | 建议行动 |
|--------|------|---------|
| 🔴 P0 | MoE 量化全覆盖空白 | Phase 3 补充搜索 "QMoE" "MoE quantization" "DeepSeek quantization" |
| 🔴 P0 | 推测解码仅5篇候选 | 完成 Phase 3.2 第二轮搜索 + Phase 3.4 引用链追溯 + Phase 3.7 DFlash/DSpark |
| 🔴 P1 | FP8 候选为0 | 搜索 "FP8-LLM" "Transformer Engine FP8" "FP8 inference" |
| 🔴 P1 | Mixed-precision 候选为0 | 重新审查搜索池中的 SpQR、OWQ、PB-LLM |
| 🔴 P1 | Fine-grained mixed 粒度空白 | 同上，审查 SpQR 入选资格 |
| 🟡 P2 | W4A4 仅1篇 | Phase 4 时补充 SpinQuant、QoQ |
| 🟡 P2 | MX Format 空白 | 低优先级，可放到 Phase 3.5 工业调研时补充 |
| 🟡 P3 | Encoder-Decoder 空白 | 极低优先级，调研价值有限 |
