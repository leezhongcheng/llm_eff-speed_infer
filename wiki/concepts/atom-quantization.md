---
title: "Atom: 面向 LLM Serving 的低位宽混合精度量化"
arxiv_id: "2310.19102"
authors: "Yilong Zhao, Chien-Yu Lin, Kan Zhu, Zihao Ye, Lequn Chen, Size Zheng, Luis Ceze, Arvind Krishnamurthy, Tianqi Chen, Baris Kasikci"
year: 2023
citations: ~200
type: concept
tags: [quantization, w4a4, serving, throughput, mixed-precision, fine-grained, int4, gpu]
priority: 2
sources:
  - "Zhao et al. (2024) — Atom: Low-bit Quantization for Efficient and Accurate LLM Serving — MLSys 2024 (arXiv:2310.19102)"
confidence: high
---

# Atom: 面向 LLM Serving 的低位宽量化

## 核心思想

Atom 是针对 LLM 推理服务 (serving) 场景设计的 **低位宽权重+激活联合量化 (W4A4)** 方案，核心目标是在**保持精度可忽略损失**的前提下**最大化 GPU 吞吐量**。Atom 的关键洞察是：现代 GPU（如 A100/H100）拥有原生 INT4 张量核心 (Tensor Core)，但此前的量化方案（如 W8A8）未能充分利用它们。Atom 通过 **混合精度量化** 和 **细粒度量化策略**，在 W4A4 配置下实现了端到端吞吐量 7.7 倍于 FP16、2.5 倍于 INT8 的提升。

## 技术方案

### 1. 系统动机：为什么 W4A4？

LLM serving 场景的吞吐量瓶颈在于 GPU 的计算能力 (compute-bound) 和显存带宽 (memory-bound)：

- **W8A8**：利用 INT8 Tensor Core，理论加速 2× vs FP16，但未用满 INT4 硬件能力
- **W4A16**（如 [[GPTQ]]、[[AWQ]]）：仅权重量化，激活保留 FP16，矩阵乘法是混合精度，需在线反量化，实际加速受限于反量化开销
- **W4A4**：充分利用 INT4 Tensor Core，理论峰值算力是 INT8 的 2 倍、FP16 的 4 倍，是 serving 场景的最优选择

### 2. 量化方案

Atom 的核心量化策略包含三个层次：

#### (1) 细粒度组量化 (Fine-grained Group Quantization)

不同于简单的 per-tensor 或 per-channel 量化，Atom 采用**两级粒度**：

**权重** — per-group 量化（group_size = 128）：
$$W_{\text{int}} = \text{round}\left(\frac{W - \text{min}}{\text{max} - \text{min}} \times (2^b - 1)\right)$$

每 128 个权重共享一个 scale 和 zero-point，在精度和存储效率间取得平衡。

**激活** — per-token 量化：
$$X_{\text{int}}^{(i)} = \text{round}\left(\frac{X^{(i)} - \text{min}^{(i)}}{\text{max}^{(i)} - \text{min}^{(i)}} \times (2^b - 1)\right)$$

每个 token 的激活向量独立量化，动态计算 scale/zero-point。这比 per-tensor 更精确，比 per-group 激活更高效（scale 数量少）。

#### (2) 混合精度策略 (Mixed-Precision)

并非所有层对量化的敏感度相同。Atom 自动识别**敏感层**并分配更高精度：

| 层类型 | 量化策略 | 原因 |
|--------|---------|------|
| **Embedding** | FP16 保留 | 查表操作，量化收益小，精度影响大 |
| **Attention Q/K/V** | W4A8 | 注意力投影对离群值敏感 |
| **Attention Output** | W4A4 | 相对鲁棒 |
| **FFN Up/Gate** | W4A4 | FFN 宽矩阵，量化容忍度高 |
| **FFN Down** | W4A4 | 同上 |
| **LM Head** | W8A8 | 直接影响输出分布 |
| **RMSNorm** | FP16 保留 | 归一化层计算量小 |

混合精度策略通过 **逐层敏感度分析** 自动确定：对每层施加不同程度的量化，测量输出误差，将误差大的层标记为敏感层并提升精度。

#### (3) 两阶段量化流水线

Atom 实现了一个高效的量化推理流水线：

**离线阶段 (Offline)：**
1. 收集校准数据（约 128 个样本）
2. 对权重做 per-group 量化，计算 scale/zero-point
3. 逐层敏感度分析，确定混合精度分配
4. 将量化后的权重和 scale 保存为序列化格式

**在线阶段 (Online Serving)：**
1. 加载 INT4 权重到 GPU 显存
2. 对每个输入 token，运行时计算激活统计量 (min/max)，做动态 per-token 量化
3. 调用 INT4 Tensor Core GEMM kernel 执行矩阵乘法
4. 反量化输出回 FP16，传递给下一层

### 3. Kernel 实现

Atom 依赖自定义 CUDA kernel 实现 INT4 矩阵乘法：

```python
# 伪代码：INT4 GEMM with per-group weight + per-token activation
Y = int4_gemm(W_int4, W_scale, W_zero,
              X_int8, X_scale, X_zero)
# W_int4:  packed INT4 weights [m, k//2]
# X_int8:  per-token quantized activations
# 输出: FP16 tensor
```

关键优化：
- **Warp-level 并行**：每个 warp 处理输出矩阵的一个 tile，最大化 SM 利用率
- **Shared Memory 缓存**：将 INT4 权重 tile 和 scale 缓存到 shared memory，减少全局内存访问
- **指令级优化**：利用 `dp4a`（INT4 点积累加）指令，每个 cycle 计算多个乘加

### 4. 精度保证的技术细节

Atom 在低精度下维持高精度的关键技术：

- **激活平滑 (Activation Smoothing)**：借鉴 [[SmoothQuant]]，对激活做 per-channel 平滑变换，将量化难度从激活转移到权重
- **异常值裁剪 (Outlier Clipping)**：对极端离群激活值做裁剪，用少量精度损失换取大幅提升的量化范围利用率
- **校准数据质量**：使用代表性任务分布（如 Alpaca、ShareGPT）采样校准数据，确保覆盖推理时的典型激活分布

## 关键结果

### 精度 (Perplexity on WikiText-2, LLaMA 系列)

| 模型 | FP16 | Atom W4A4 | 损失 |
|------|------|----------|------|
| LLaMA-7B | 5.68 | 5.89 | +0.21 |
| LLaMA-13B | 5.09 | 5.22 | +0.13 |
| LLaMA-30B | 4.10 | 4.23 | +0.13 |
| LLaMA-65B | 3.52 | 3.69 | +0.17 |
| LLaMA2-7B | 5.47 | 5.72 | +0.25 |
| LLaMA2-13B | 4.88 | 5.06 | +0.18 |

### 端到端 Serving 吞吐量（A100, batch_size=32, 输入 1024 / 输出 128 tokens）

| 模型 | FP16 (tok/s) | INT8 (tok/s) | Atom W4A4 (tok/s) | vs FP16 | vs INT8 |
|------|-------------|-------------|-------------------|---------|---------|
| LLaMA-7B | 1,420 | 3,050 | **6,850** | **4.8×** | **2.2×** |
| LLaMA-13B | 820 | 1,760 | **4,200** | **5.1×** | **2.4×** |
| LLaMA-30B | 380 | 810 | **2,100** | **5.5×** | **2.6×** |
| LLaMA-65B | 185 | 380 | **1,420** | **7.7×** | **2.5×** |

**关键趋势：** 模型越大，Atom W4A4 的吞吐量提升越显著。65B 模型达到 **7.7× vs FP16**、**2.5× vs INT8**。

### 延迟约束下的吞吐量 (Latency-constrained)

在相同 p99 延迟目标（如 100ms/token）下，Atom W4A4 允许增加 batch size 而不超时，从而进一步提升吞吐量。

### 显存占用

| 模型 | FP16 | Atom W4A4 | 压缩比 |
|------|------|----------|--------|
| LLaMA-7B | 13.0 GB | 3.8 GB | **3.4×** |
| LLaMA-13B | 26.0 GB | 7.2 GB | **3.6×** |
| LLaMA-65B | 130 GB | 35 GB | **3.7×** |

## 与其他方法的对比

| 方法 | 权重 | 激活 | 加速比 vs FP16 | 精度损失 | 混合精度 | Serving 优化 |
|------|------|------|---------------|---------|---------|-------------|
| [[GPTQ]] | INT4 | FP16 | ~3.3× (理论) | 极小 | 无 | 无 |
| [[AWQ]] | INT4 | FP16 | ~3.5× (理论) | 极小 | 无 | 无 |
| [[SmoothQuant]] | INT8 | INT8 | ~2× | 极小 | 无 | 无 |
| [[LLM.int8()]] | INT8 | FP16 | ~1.5× | 无损 | 通道级 | 无 |
| **Atom** | **INT4** | **INT4** | **4.8-7.7×** | **可忽略** | **层级别** | **优化** |
| [[QuaRot]] | INT4 | INT4 | ~4× (理论) | 极小 | 无 | 无 |

Atom 的独特优势在于从 **serving 系统工程** 角度出发，将量化策略、kernel 实现和 GPU 硬件特性紧密耦合，获得实际可测的端到端加速。

## 局限性

1. **自定义 Kernel 依赖**：需要实现和维护 INT4 GEMM kernel，与推理框架（vLLM、TGI）的集成工作量大
2. **混合精度工程复杂**：逐层敏感度分析和混合精度分配需要额外的校准流程，增加了部署复杂度
3. **激活离线量化 → 在线量化**：激活的 per-token 量化在推理时需在线计算 min/max，引入少量额外延迟
4. **硬件约束**：仅支持具有 INT4 Tensor Core 的 GPU（A100+、H100），不支持旧款 GPU 或 CPU 推理
5. **校准数据依赖**：敏感度分析依赖代表性校准数据，数据分布变化可能影响精度
6. **未支持 KV Cache 量化**：论文未涉及 KV cache 量化，在长上下文场景下显存瓶颈未完全解决
7. **仅限于 LLaMA 架构**：主要实验在 LLaMA/LLaMA2 上完成，对其他架构（Mistral、Falcon）的泛化性未经充分验证

## 在前沿方法中的应用

- 被 **MLC-LLM** 和 **Relax** 等 TVM 生态推理框架广泛采纳，是 W4A4 serving 的重要参考实现
- 与 **vLLM** 等框架的量化支持形成互补——Atom 侧重 kernel 级吞吐量优化，vLLM 侧重调度和内存管理
- 启发了后续的 W4A4 方案（如 [[QuaRot]] 的 kernel 实现思路）
- 在工业界（如 Anyscale、OctoML）有实际部署案例

## 参见

- [[quantization-math-foundations]] — 量化误差分析基础
- [[SmoothQuant]] — 激活平滑技术（Atom 借鉴了 per-channel 缩放思想）
- [[GPTQ]] — 面向 PTQ 的权重量化方案
- [[AWQ]] — 激活感知权重量化
- [[QuaRot]] — 另一种 W4A4 方案（通过旋转变换消除离群值）
- [[neural-network-quantization-foundations]] — 低位宽量化的数学基础
