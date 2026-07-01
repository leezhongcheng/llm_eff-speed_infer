---
title: "AWQ: Activation-aware Weight Quantization"
arxiv_id: "2306.00978"
authors: "Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, Song Han"
year: 2023
citations: 1481
type: concept
tags: [quantization, ptq, weight-only, int4, awq, per-channel, activation-aware]
priority: 1
sources:
  - "Lin et al. (2024) — AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration — MLSys 2024 (arXiv:2306.00978)"
confidence: high
---

# AWQ: 激活感知权重量化

## 核心思想

AWQ (Activation-aware Weight Quantization) 发现 LLM 中**并非所有权重同等重要**——仅保护约 1% 的显著 (salient) 权重通道就能大幅减少量化误差。关键创新是：**根据激活分布（而非权重分布）识别重要通道**，并通过数学等价的 per-channel scaling 将保护转化为硬件友好的均匀量化，避免混合精度带来的低效。

核心公式：对权重通道 $W$ 乘以 scale $s$（放大重要通道），激活对应除以 $s$（保持输出不变）：
$$Y = (W \cdot \text{diag}(s)) \cdot (\text{diag}(s)^{-1} \cdot X) = \hat{W} \cdot \tilde{X}$$

其中 $s_i = (\max(|X_i|))^\alpha$，$\alpha \in [0, 1]$ 为超参数。这等价地将量化难度从重要通道"转移"到非重要通道，使均匀量化对关键通道更精确。

## 技术方案

### 1. 显著通道的发现

**观察：** 在 FP16 模型中，某些固定通道的激活值持续远大于其他通道（outlier channels）。这些通道的权重对最终输出影响大 → 应被保护。

**识别方法：** 使用校准数据收集每通道激活的最大绝对值 $\max(|X_i|)$，排序取 top-1%。这在推理时无需额外开销——校准离线完成。

### 2. Per-channel Scaling 的数学推导

问题：如何在不使用混合精度的情况下保护显著通道？

**推导：** 权重量化误差 $\epsilon = |W - Q(W)|$。当对通道 $i$ 乘以 scale $s_i$：

- 缩放后的量化：$Q(s_i \cdot W_i)$，相对误差 $\approx \epsilon / s_i$（减小 $s_i$ 倍）
- 激活同时除以 $s_i$，输出 $Y_i = \hat{W}_i \cdot (X_i / s_i) = W_i X_i$（数学等价）

**最优 scale 搜索：** $s_i = s_X^{\alpha} \cdot s_W^{1-\alpha}$，通过 grid search 在 [0, 1] 区间找最优 $\alpha$。论文中 $\alpha \approx 0.5$ 效果最好。

### 3. TinyChat 推理框架

AWQ 配套实现了 TinyChat 推理引擎：
- **Kernel fusion:** 将反量化 + GEMM 融合为单一 kernel
- **Weight packing:** INT4 权重紧凑打包（两个 4-bit 值存一个 byte）
- **跨平台：** 支持桌面 GPU (CUDA) 和移动端 GPU (OpenCL/Vulkan)

## 关键结果

### 精度（Perplexity on WikiText2）

| 模型 | FP16 | AWQ INT4 | GPTQ INT4 | RTN INT4 |
|------|------|---------|----------|---------|
| LLaMA-7B | 5.68 | 5.77 | 5.85 | 6.88 |
| LLaMA-13B | 5.09 | 5.18 | 5.22 | 6.13 |
| LLaMA-65B | 3.56 | 3.62 | 3.67 | 6.47 |

AWQ 在所有模型规模上均优于 GPTQ（约 0.05-0.08 perplexity），远优于 RTN。

### 首次支持多模态 VLM 量化

| 模型 | 任务 | FP16 | AWQ INT4 |
|------|------|------|---------|
| LLaVA-13B | VQA-v2 | 78.5 | 78.1 |
| MiniGPT-4 | Image Chat | ✓ | ✓ |

这是首个成功量化 VLM 的工作，归功于 AWQ 不依赖 backprop 或数据重建，泛化性更强。

### 推理加速 (TinyChat)

| 平台 | GPU | 模型 | 加速比 |
|------|-----|------|--------|
| 桌面端 | RTX 4090 | LLaMA-7B | >3× vs HF FP16 |
| 移动端 | Jetson Orin | LLaMA-7B | 3.2× |
| 移动端 | 手机 GPU | LLaMA-2-70B | 首次可行 (解包后 ~35GB) |

## 与 GPTQ 的核心区别

| 维度 | GPTQ | AWQ |
|------|------|-----|
| **核心机制** | 二阶 Hessian 误差补偿 | 激活感知 per-channel scaling |
| **量化粒度** | Per-group (group_size=128) | Per-channel + per-group |
| **校准方式** | 逐列量化 + 权重更新 | 收集激活统计 → 计算 scale |
| **计算复杂度** | $O(d^2)$ Hessian | $O(d)$ 激活统计 |
| **泛化性** | 依赖校准数据分布 | **更强**（无需 backprop/重建） |
| **推理框架** | 需要自定义 kernel | TinyChat（多平台） |

## 局限性

1. **仍为 Weight-only**：激活保持 FP16，未解决 W4A4/W8A8
2. **Scale 搜索超参**：$\alpha$ 需要 grid search，不同模型可能最优值不同
3. **静态校准**：scale 在校准后固定，不随输入动态调整
4. **对 MoE/非 Transformer 架构未验证**

## 在前沿方法中的应用

- TinyChat 成为端侧 LLM 部署的标准推理框架之一
- vLLM 默认支持 AWQ 格式加载
- 激活感知的 per-channel scaling 思路被后续方法（SmoothQuant, QuaRot）扩展

## 参见

- [[gptq]] — 前一代 PTQ 标杆
- [[neural-network-quantization-foundations]] — Outlier 分析与激活感知的数学背景
- [[smoothquant]] — 将激活感知扩展到 W8A8
