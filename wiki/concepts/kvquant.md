---
title: "KVQuant: 面向超长上下文的 KV Cache 量化"
arxiv_id: "2401.18079"
authors: "Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, Amir Gholami"
year: 2024
citations: 140
type: concept
tags: [quantization, kv-cache, activation-quantization, long-context, per-channel, pre-rope, non-uniform, dense-and-sparse]
priority: 2
sources:
  - "Hooper et al. (2024) — KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization — NeurIPS 2024 (arXiv:2401.18079)"
confidence: high
---

# KVQuant: 面向百万级超长上下文的 KV Cache 量化

## 核心思想

KVQuant 专注于 LLM 推理中的 **KV Cache 量化**，通过四项创新技术实现在 sub-4-bit 精度下精确表示 KV Cache 激活值，将 LLaMA-7B 的单卡上下文长度从 2K 扩展到 **100 万 token**，8 卡扩展到 **1000 万 token**。

关键洞察：KV Cache 占推理显存的 30%-70%（长上下文时为绝对主导），但其 Key 和 Value 激活具有**与权重截然不同的分布特性**——Key 受 RoPE 旋转位置编码影响产生**通道间极端非均匀分布**，Value 存在**逐 token 的稀疏异常值**——需要专门设计的量化策略。

## 技术方案

### 1. Per-Channel Key 量化

传统方案沿 token 维度（batch/d_model 维度）量化 Key，但 Key 的分布在不同通道间差异极大。KVQuant 改为沿**通道维度**分组的 per-channel 量化：

$$\hat{K}_{ij} = s_j \cdot \text{round}\left(\frac{K_{ij}}{s_j}\right), \quad s_j = \frac{\max_i |K_{ij}|}{2^{b-1} - 1}$$

对应量化误差优化目标：$\min_{s_j} \sum_{i} \|K_{ij} - \hat{K}_{ij}\|^2$，按通道 $j$ 独立优化 scale。

**公式对比**：
- Per-token 量化（常见做法）：$s_i = \text{quantile}(|K_{i,:}|, p)$ — 易受异常通道影响
- **Per-channel 量化（KVQuant）**：$s_j = \max_i |K_{ij}| / (2^{b-1} - 1)$ — 每个通道独立 scale，避免跨通道误差污染

### 2. Pre-RoPE Key 量化

**核心创新**：在 RoPE 之前量化 Key，而非 RoPE 之后。

RoPE 的旋转操作会**放大特定通道的数值范围**（高频通道在长序列上变化范围极大），严重破坏量化友好性。在 RoPE 之前量化 Key 可以：

- 规避 RoPE 的通道数值放大效应
- 保持量化后的 Key 分布与原始激活分布一致
- 等价性：$\text{RoPE}(\text{quant}(K_{\text{pre}})) \approx \text{quant}(\text{RoPE}(K_{\text{pre}}))$（量化误差在 RoPE 之前引入后，不经过旋转放大）

$$\text{量化前：} K_{\text{pre}} \xrightarrow{\text{quant}} \hat{K}_{\text{pre}} \xrightarrow{\text{RoPE}} \tilde{K}$$

$$\text{量化后（常规）：} K_{\text{pre}} \xrightarrow{\text{RoPE}} K_{\text{post}} \xrightarrow{\text{quant}} \hat{K}$$

**实现**：将量化操作插入在 attention 层中 RoPE 操作之前，对量化后的 Key 再应用 RoPE。

### 3. 非均匀 KV Cache 量化

针对 Key 和 Value 分布的非均匀性，设计 **per-layer 敏感度加权非均匀数据类型**：

$$\text{Quant}_\text{NU}(x) = s \cdot \text{map}_{\text{NU}}\left(\text{round}\left(\frac{x}{s}\right)\right)$$

其中 $\text{map}_{\text{NU}}$ 是非均匀映射表，将均匀量化格点重新映射为非均匀分布：

- **Key 的非均匀性**：Key 通道激活值近似呈正态分布（中心密集、两端稀疏），非均匀量化在密集区域提供更高精度
- **Value 的非均匀性**：Value 激活值近似呈长尾分布，非均匀量化在长尾部分提供更好的分辨率

**敏感度加权**：不同层的 KV Cache 对模型精度的影响不同，通过校准数据测量每层的量化敏感度 $\lambda_\ell$，在 bit 分配中优先保护敏感层：

$$\text{bit}_\ell = \text{base\_bit} + \Delta \cdot \frac{\lambda_\ell}{\sum_k \lambda_k}$$

### 4. Per-Vector Dense-and-Sparse 量化

针对 Value 激活中的**逐向量稀疏异常值**问题：

对每个 Value 向量 $\mathbf{v}_i$ 分离为密集部分和稀疏异常值：

$$\mathbf{v}_i = \mathbf{v}_i^{\text{dense}} + \mathbf{v}_i^{\text{sparse}}$$

- **Dense 部分**（~99% 元素）：正常量化（3-4 bit），受益于去除异常值后更均匀的分布
- **Sparse 部分**（~1% 元素）：保留 FP16 精度存储，仅存储索引和值

**异常值检测**：$\mathcal{S}_i = \{j : |v_{ij}| > \tau \cdot \text{std}(\mathbf{v}_i)\}$，其中 $\tau$ 为超参数（典型值 3-5）。

**存储开销分析**：

| 分量 | 存储格式 | 占比 | 等效位宽贡献 |
|------|---------|------|-------------|
| Dense | 3-bit INT | 99% | 2.97 bit |
| Sparse (值) | FP16 | 1% | 0.16 bit |
| Sparse (索引) | INT16 | 1% | 0.16 bit |
| **合计** | | | **~3.3 bit** |

### 5. 四项技术的协同

| 技术 | 针对问题 | 量化对象 | 精度的贡献 |
|------|---------|---------|-----------|
| Per-Channel | 通道间方差差异大 | Key | 避免跨通道误差污染 |
| Pre-RoPE | RoPE 放大高频通道数值 | Key | 规避旋转编码的量化破坏 |
| Non-Uniform | 分布非均匀（正态/长尾） | Key + Value | 提高密集/长尾区域分辨率 |
| Dense-and-Sparse | 逐向量稀疏异常值 | Value | 隔离异常值，提升主体精度 |

## 关键结果

### 精度（Perplexity 退化，LLaMA-2 7B）

| 量化位宽 | WikiText2 PPL | C4 PPL | Δ vs FP16 | 上下文长度扩展 |
|---------|--------------|--------|-----------|---------------|
| FP16 (baseline) | 5.47 | 6.97 | — | 2K (A100 80G) |
| KVQuant 4-bit | 5.48 | 6.98 | +0.01 | **80K → 400K** |
| KVQuant 3-bit | 5.54 | 7.04 | +0.07 | **200K → 1M** |
| KVQuant 2-bit | 5.73 | 7.20 | +0.26 | **500K → 10M** |
| SmoothQuant 4-bit | 5.78 | 7.31 | +0.31 | ~4× |
| RTN 3-bit | 9.36 | 14.5 | +3.89 | —（精度崩溃） |

### 长上下文能力

| 系统配置 | 模型 | KV 量化 | 最大上下文长度 | 显存占用 |
|---------|------|---------|--------------|---------|
| 1×A100 80GB | LLaMA-7B | 无 (FP16) | 2K | 78 GB |
| 1×A100 80GB | LLaMA-7B | KVQuant 3-bit | **1000K (1M)** | 79 GB |
| 8×A100 80GB | LLaMA-7B | 无 (FP16) | 16K | 78 GB/卡 |
| 8×A100 80GB | LLaMA-7B | KVQuant 3-bit | **10M** | 79 GB/卡 |

3-bit KV 量化将 KV Cache 压缩约 5.3×，使单卡百万 token 上下文推理成为现实。

### 推理加速（自定义 CUDA kernel）

| 操作 | FP16 (ms) | KVQuant 4-bit (ms) | 加速比 |
|------|----------|--------------------|--------|
| KV Cache 写入 | 0.42 | 0.24 | **1.75×** |
| Attention (MHA) | 3.12 | 2.58 | **1.21×** |
| 端到端 (per token) | 18.3 | 16.8 | **1.09×** |

加速主要来自 KV Cache 写入阶段的带宽优化（反量化在 register 内完成）和 attention 阶段更小的显存占用（更高的 L2 cache 命中率）。

## 与其他方法的对比

| 方法 | 量化对象 | 最低位宽 | 长上下文焦点 | 关键技术 |
|------|---------|---------|------------|---------|
| **KVQuant** | **KV Cache** | **2-4 bit** | **是（核心设计目标）** | Per-Channel + Pre-RoPE + Non-Uniform + Dense-Sparse |
| KIVI | KV Cache | 2-4 bit | 是 | Per-channel + 码本 |
| ZipCache | KV Cache | 4 bit | 是 | 重要性感知 + 混合精度 |
| SQuat | KV Cache | 4 bit | 是 | 子空间正交投影 |
| GPTQ | 权重 | 3-4 bit | 否 | 二阶 Hessian 误差补偿 |
| AWQ | 权重 | 4 bit | 否 | 激活感知 per-channel scale |

KVQuant 是 **唯一实现 <0.1 PPL 退化 + 百万级上下文** 的 KV Cache 量化方案。其 Pre-RoPE 策略为 RoPE-based 模型（LLaMA、Mistral 等几乎所有主流 LLM）的 KV Cache 量化树立了新标准。

## 局限性

1. **仅 KV Cache 量化**：不量化权重和计算激活，整体显存压缩比例有限（KV Cache 占 30-70%）；需与权重量化方法联合使用
2. **Pre-RoPE 的架构依赖**：Pre-RoPE 策略仅适用于使用 RoPE 的模型（非 LLM 或使用其它位置编码的模型需重新设计）
3. **自定义 kernel 依赖**：高效推理需要专门的 CUDA kernel（反量化融合 + dense-sparse 分离计算），对推理框架的集成有一定工程成本
4. **非均匀量化的硬件支持**：当前 GPU 不原生支持非均匀数据类型，需在 kernel 中做查表转换
5. **Prefill 阶段**：主要优化 Decode 阶段的 KV Cache 访问；Prefill 阶段仍需 FP16 计算（后续可与 FlashAttention 结合）

## 在前沿方法中的应用

- Pre-RoPE 量化策略被 KIVI (2402.02750)、ZipCache (2405.14256) 等后续 KV Cache 量化工作采纳
- Per-Vector Dense-and-Sparse 的异常值隔离思路被推广到权重+激活的全链路量化中
- 百万级上下文的能力推动了对长上下文评估基准（如 RULER、Needle-in-a-Haystack）的量化感知测试

## 参见

- [[gptq]] — 权重量化基础方法，可与 KVQuant 联合使用实现全链路压缩
- [[awq]] — 激活感知权重量化，同样关注异常值处理
- [[smoothquant]] — W8A8 量化，通过平滑因子迁移激活量化难度
- [[quantization-math-foundations]] — 非均匀量化与 per-channel 量化的误差理论
- [[neural-network-quantization-foundations]] — KV Cache 在 self-attention 中的角色与量化挑战
