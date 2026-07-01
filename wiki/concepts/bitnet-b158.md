---
title: "BitNet b1.58: 1.58-bit 三元 LLM —— 每位参数仅含 {-1, 0, 1}"
arxiv_id: "2402.17764"
authors: "Shuming Ma, Hongyu Wang, Lingxiao Ma, Lei Wang, Wenhui Wang, Shaohan Huang, Li Dong, Ruiping Wang, Jilong Xue, Furu Wei"
year: 2024
citations: ~250
type: concept
tags: [quantization, ternary, 1-bit, bitnet, training-from-scratch, scaling-law, energy-efficiency]
priority: 2
sources:
  - "Ma et al. (2024) — The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits — arXiv:2402.17764"
confidence: high
---

# BitNet b1.58: 1.58 位三元 LLM

## 核心思想

BitNet b1.58 提出了一种全新的 LLM 架构范式：**所有模型权重都约束在三元集合 $\{-1, 0, 1\}$ 中**，理论信息容量为 $\log_2(3) \approx 1.58$ 位/参数。论文的核心主张是：**在相同模型大小和训练 token 数下，三元 LLM 在困惑度和下游任务性能上可匹配全精度 (FP16/BF16) Transformer**，同时在延迟、显存、吞吐量和能耗方面有显著优势。

这一定义了一个新的缩放定律 (scaling law)：训练高性能 LLM 不再需要浮点权重，为专用硬件设计开辟了新方向。

## 技术方案

### 1. 权重表示与量化

BitNet b1.58 将所有权重约束为三元值：

$$w_i \in \{-1, 0, 1\}$$

理论熵 $H = \log_2(3) \approx 1.58$ 位/参数。训练时，使用 **直通估计器 (Straight-Through Estimator, STE)** 进行反向传播。

### 2. BitLinear 层：替代标准 Linear

核心组件 **BitLinear** 替代了 Transformer 中的所有 `nn.Linear` 层：

**前向传播：**

1. **权重中心化与缩放**：
   $$\tilde{W} = W - \alpha \cdot \text{mean}(W)$$
   其中 $\alpha$ 是可学习的缩放因子，初始值为 1.0。

2. **权重量化（absmean 量化）**：
   $$\gamma = \frac{1}{nm} \sum_{i,j} |\tilde{W}_{ij}|$$
   $$W_q = \text{round}\left(\text{clamp}\left(\frac{\tilde{W}}{\gamma}, -1, 1\right)\right) \in \{-1, 0, 1\}$$

3. **激活量化（per-token INT8）**：
   $$X_q = \text{round}\left(\text{clamp}\left(\frac{X - z_X}{s_X}, Q_{\min}, Q_{\max}\right)\right)$$

4. **输出计算**：
   $$Y = \frac{s_X \cdot \gamma}{\beta} \cdot (W_q \otimes X_q)$$
   其中 $\otimes$ 表示纯整数矩阵乘法（INT8 激活 × 三元权重），$\beta$ 为激活量化步长。

**反向传播：** 使用 STE: $\frac{\partial \mathcal{L}}{\partial W} \approx \frac{\partial \mathcal{L}}{\partial W_q}$，梯度直接穿过量化函数。

### 3. 架构修改

相比标准 LLaMA 架构，BitNet b1.58 做了以下调整：

| 组件 | 标准 LLaMA | BitNet b1.58 |
|------|-----------|-------------|
| 线性层 | FP16 Linear | **BitLinear (三元权重)** |
| 归一化 | RMSNorm | RMSNorm (保留) |
| 激活函数 | SiLU | SiLU (保留) |
| 位置编码 | RoPE | RoPE (保留) |
| 注意力 | FP16 QKV | FP16 QKV (未量化注意力权重) |
| 残差连接 | FP16 | FP16 (保留高精度) |

**关键设计选择：** 注意力权重和残差连接保持高精度，仅前馈网络 (FFN) 和投影层使用 BitLinear。

### 4. 训练策略

- **从头训练 (Training from scratch)**：无预训练教师模型，直接训练三元模型
- **学习率**：两阶段——前期用较大的学习率，后期衰减
- **权重衰减**：对三元权重施加更强的正则化
- **知识蒸馏 (可选)**：可使用全精度教师模型蒸馏辅助训练

### 5. 理论分析：1.58 位的来源

对于 $n \times m$ 的权重矩阵，每个权重可取值 $\{-1, 0, 1\}$，总可能状态数为 $3^{n \times m}$，信息容量：

$$H_2 = \frac{\log_2(3^{nm})}{nm} = \log_2(3) \approx 1.58 \text{ bit/param}$$

相比标准的 1-bit 二值网络（$\{-1, 1\}$，容量 $\log_2(2) = 1.0$ 位/参数），引入零值提供了额外 58% 的信息容量，这在实践中显著提升了模型表达能力。

## 关键结果

### 缩放定律 (Scaling Law)

| 参数量 | FP16 Transformer (PPL) | BitNet b1.58 (PPL) | PPL 差异 |
|--------|----------------------|--------------------|--------|
| 700M | 13.5 | 13.8 | +0.3 |
| 1.3B | 11.8 | 11.9 | +0.1 |
| 3.0B | 9.9 | 9.8 | **-0.1 (更优)** |
| 3.9B | 9.2 | 9.0 | **-0.2 (更优)** |
| 7.0B | 8.3 | 8.4 | +0.1 |

**核心发现：** 随着模型规模增大，三元模型与全精度模型的性能差距缩小甚至反超。论文提出：大模型可能本身存在冗余精度，三元表示已足够捕捉其能力。

### 下游任务性能（3B 模型零样本）

| 任务 | FP16 Transformer | BitNet b1.58 | 差异 |
|------|-----------------|-------------|------|
| ARC-e | 67.5% | 67.8% | +0.3% |
| ARC-c | 36.8% | 37.1% | +0.3% |
| HellaSwag | 67.3% | 67.0% | -0.3% |
| PIQA | 76.8% | 77.0% | +0.2% |
| Winogrande | 65.3% | 65.7% | +0.4% |

### 推理效率对比（3B 模型，A100 GPU）

| 指标 | FP16 Transformer | BitNet b1.58 | 改善 |
|------|-----------------|-------------|------|
| **显存占用** | ~6.8 GB | ~1.2 GB | **5.6×** 减少 |
| **延迟 (ms/token)** | 18.3 | 8.5 | **2.2×** 加速 |
| **吞吐量 (tokens/s)** | 2,130 | 4,850 | **2.3×** 提升 |
| **能耗 (J/token)** | 0.95 | 0.28 | **3.4×** 降低 |

### 能耗效率

论文特别强调了能源效率：在相同数学等价吞吐量下，三元矩阵乘法（纯整数加法 + 符号操作）的能耗仅为 FP16 矩阵乘法的 ~30%。在能效比 (tokens/Joule) 上，BitNet b1.58 比 FP16 Transformer 高出 **2.7-3.4 倍**。

## 与其他方法的对比

| 方法 | 类型 | 权重表示 | 训练方式 | 激活量化 | 性能 vs FP16 |
|------|------|---------|---------|---------|-------------|
| BERT-of-Theseus | 压缩 | FP16 | 蒸馏 | — | 略差 |
| BinaryConnect | 二值 | $\{-1, 1\}$ | 从头 | FP16 | 显著差 |
| BiT (1-bit) | 二值 | $\{-1, 1\}$ | 从头 | INT8 | 显著差 |
| [[BitNet]] (原版 1-bit) | 二值 | $\{-1, 1\}$ | 从头 | INT8 | 略差 |
| **BitNet b1.58** | **三元** | **$\{-1, 0, 1\}$** | **从头** | **INT8** | **匹配或略优** |
| [[GPTQ]] | PTQ | INT3/4 | PTQ | FP16 | 极小损失 |
| [[QuaRot]] | PTQ | INT4 | PTQ | INT4 | 极小损失 |

关键区别：BitNet b1.58 是**训练范式**（从头训练三元模型），而 GPTQ/QuaRot 是**后量化范式**（训练后用 PTQ 压缩）。前者在推理效率上更有优势（原生三元计算），后者在部署现有模型上更灵活。

## 局限性

1. **必须从头训练**：无法将已有预训练模型（如 LLaMA）转换为 BitNet b1.58 格式（三元 PTQ 精度损失过大）
2. **注意力权重未量化**：QKV 投影和注意力计算仍保留 FP16，在长上下文场景下注意力计算仍占较大开销
3. **硬件支持不足**：现有 GPU/TPU 无原生三元乘法单元（仅 INT8/FP16 算子），理论加速需要专用硬件
4. **训练成本**：从头训练大型三元模型仍然需要大量 GPU 资源；论文仅验证到 7B 规模
5. **激活仍为 INT8**：未实现权重+激活同时极低位宽的真正端到端低精度
6. **零值的稀疏性**：三元中的零值引入稀疏性（structured sparsity），需要特殊算子才能充分利用
7. **扩展性未知**：论文为"work in progress"，未验证到 70B+ 规模，也缺乏多语言/代码等复杂场景评估

## 在前沿方法中的应用

- 是微软 BitNet 系列的集大成之作，重新定义了极低位宽 LLM 训练范式
- 三元表示启发了 **1-bit 系列** 的后续工作，包括 BitNet a4.8（混合精度）、BitNet.cpp 推理框架
- 推动了 **专用 AI 芯片**（如 Groq LPU、神话 M1）对三元/二值计算的支持研究
- 缩放定律发现为训练万亿参数模型提供了"低精度路线图"

## 参见

- [[quantization-math-foundations]] — STE 与直通估计器原理
- [[neural-network-quantization-foundations]] — 低位宽模型的表达能力理论
- [[BitNet]] — 前代 1-bit（二值）方法
- [[GPTQ]] — 面向现有模型的 PTQ 方案（可对比"从头训练 vs PTQ"范式）
- [[QuaRot]] — 面向推理的 W4A4 端到端量化
