---
title: "SmoothQuant: Accurate and Efficient W8A8 Quantization for LLMs"
arxiv_id: "2211.10438"
authors: "Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, Song Han"
year: 2023
citations: ~900
type: concept
tags: [quantization, ptq, w8a8, int8, smoothquant, per-channel, activation-quantization]
priority: 1
sources:
  - "Xiao et al. (2023) — SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models — ICML 2023 (arXiv:2211.10438)"
confidence: high
---

# SmoothQuant: W8A8 训练后量化

## 核心思想

SmoothQuant 首次实现了 LLM 的 **权重和激活均 8-bit 量化 (W8A8)**，且保持精度。核心洞察：权重量化容易、激活量化困难（因 outlier），通过一个**数学等价的平滑变换 (smoothing transformation)**，将量化难度从激活"迁移"到权重：

$$Y = XW = (X \cdot \text{diag}(s)^{-1}) \cdot (\text{diag}(s) \cdot W) = \tilde{X} \cdot \tilde{W}$$

其中 $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$。变换后，$\tilde{X}$ 的 outlier 被平滑（容易量化），$\tilde{W}$ 吸收了 scale（权重本身就容易量化，额外 scale 影响小）。

## 技术方案

### 1. 问题分析：为什么 W8A8 难？

| 对象 | 量化难度 | 原因 |
|------|---------|------|
| 权重 W | ✅ 容易 | 分布平滑（近似正态），范围可控 |
| 激活 X | ❌ 困难 | 存在 per-channel outlier，范围动态变化 |

**定量观察：** 在 OPT-13B 中，激活的 per-channel max 值差异可达 **100×**。如果用 per-tensor 量化，outlier 通道"撑大" scale，正常通道精度损失 >50%。

### 2. SmoothQuant 变换

**迁移公式：**

$$s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$$

其中 $\alpha$ 是迁移强度 (migration strength)，$\alpha = 1$ 表示全部迁移给权重，$\alpha = 0$ 表示不迁移。论文推荐 $\alpha = 0.5$ 作为默认值。

**变换后效果：**
- $\tilde{X} = X \cdot \text{diag}(s)^{-1}$：激活的 per-channel 范围被均衡化（outlier 消除）
- $\tilde{W} = \text{diag}(s) \cdot W$：权重吸收 scale，虽然范围变大但仍可被 INT8 表示

### 3. Per-token Activation Quantization

SmoothQuant 对激活使用 **per-token 动态量化**：

- 每个 token 的激活有自己的 scale factor
- 推理时在线计算：$s_{tok} = \max(|x_{tok}|) / 127$
- 相比 per-tensor，per-token 的粒度更细，更好应对不同 token 间的激活范围差异

### 4. 实现细节

| 组件 | 量化方案 |
|------|---------|
| 线性层 W | Per-channel INT8（通过 smooth 迁移后） |
| 线性层 X | Per-token INT8（在线动态量化） |
| Attention QKV | 与线性层相同 |
| LayerNorm/RMSNorm | 保持 FP16（计算量小） |
| 非线性激活 (GeLU/SiLU) | 输入 INT8 → 反量化 → FP16 计算 → 量化回 INT8 |

## 关键结果

### 精度（OPT 系列，WikiText2 PPL）

| 模型 | FP16 | SmoothQuant W8A8 | W8A8 (无迁移) |
|------|------|-----------------|-------------|
| OPT-6.7B | 10.86 | 11.37 | 54.78 |
| OPT-13B | 10.12 | 10.54 | 327.75 |
| OPT-30B | 9.56 | 9.75 | 2.1e3 |
| OPT-66B | 9.34 | 9.54 | 8.5e3 |
| OPT-175B | 8.34 | 8.61 | — |

无迁移情况下所有 >13B 模型均崩溃，SmoothQuant 保持 <0.4 perplexity 损失。

### 推理加速 (TensorRT-LLM)

| 模型 | GPU | 加速比 | 显存节省 |
|------|-----|--------|---------|
| OPT-13B | A100 | **1.56×** | 2× |
| OPT-66B | A100 | 1.51× | 2× |
| LLaMA-65B | A100 | 1.43× | 2× |

加速来自 INT8 Tensor Core 的 2× 吞吐优势（FP16→INT8）。

## 与其他方法的对比

| 方法 | 量化对象 | 位宽 | 加速来源 | 最大模型 |
|------|---------|------|---------|---------|
| LLM.int8() | Weight-only | INT8 | 无加速 | 175B |
| GPTQ | Weight-only | INT3/4 | 显存带宽 | 175B |
| AWQ | Weight-only | INT4 | 显存带宽 | 70B+ |
| **SmoothQuant** | **W8A8** | **INT8** | **Tensor Core 2× 吞吐** | **530B** |

SmoothQuant 是首个实现 W8A8 的通用方案，且是唯一支持 530B (MT-NLG) 模型的 W8A8 方法。

## 局限性

1. **仅 INT8**：不支持 INT4 激活量化（outlier 在 4-bit 下更严重）
2. **per-token 量化开销**：推理时需在线计算 per-token scale
3. **alpha 敏感**：迁移强度需要校准（论文使用 grid search）
4. **需框架集成**：非即插即用，需要修改模型图（fuse smooth + quantize op）

## 在前沿方法中的应用

- **TensorRT-LLM** 内置 SmoothQuant 支持（`quantization.smoothquant`）
- QuaRot 将 SmoothQuant 的"难度迁移"与旋转矩阵结合，实现 W4A4
- 几乎所有后续 W8A8 方案都将 SmoothQuant 作为 baseline
- 工业推理中，SmoothQuant + FP8 的组合方案逐渐成为主流

## 参见

- [[quantization-math-foundations]] — 量化误差分析
- [[neural-network-quantization-foundations]] — CLE/跨层均衡
- [[llm-int8]] — Outlier 问题的发现者
- [[awq]] — 激活感知的 weight-only 方案
- [[gptq]] — 仅权重量化的 PTQ 标杆
