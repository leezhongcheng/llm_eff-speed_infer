---
title: 神经网络量化基础
created: 2026-06-30
updated: 2026-07-01
type: concept
tags: [math-foundation, quantization, ptq, qat, outlier, calibration]
sources:
  - "Dettmers et al. (2022) — LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale — Outlier 分析与 mixed-precision decomposition 的原始文献 (arXiv:2208.07339)"
  - "Frantar et al. (2023) — GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers — 逐层贪心量化 + Hessian 误差修正的原始文献 (arXiv:2210.17323)"
  - "Xiao et al. (2023) — SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models — 跨层均衡迁移量化难度的原始文献 (arXiv:2211.10438)"
  - "Lin et al. (2024) — AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration — 激活感知的 per-channel 缩放 (arXiv:2306.00978)"
  - "Krishnamoorthi (2018) — Quantizing deep convolutional networks for efficient inference — §3-4 校准流程与量化训练方案"
  - "Nagel et al. (2021) — A White Paper on Neural Network Quantization — §4-5 跨层均衡 (CLE) 与 bias correction"
  - "Dettmers et al. (2023) — QLoRA: Efficient Finetuning of Quantized LLMs — NF4 格式 + block-wise 量化 + 量化微调 (arXiv:2305.14314)"
confidence: high
---

# 神经网络量化基础

将量化应用到神经网络时，出现了信号处理中不存在的**新问题**——权重和激活的分布差异、校准、跨层误差传播等。

## 1. 权重 vs 激活量化

### 1.1 分布特性的根本差异

| 特性 | 权重 (Weight) | 激活 (Activation) |
|------|--------------|------------------|
| 分布形状 | 近似正态/拉普拉斯，零均值 | 长尾分布，可能有 outlier |
| 范围稳定性 | 训练后**静态**（已知 min/max） | 推理时**动态**，token-dependent |
| Outlier 程度 | 通常无极端值 | 某些通道可达均值 100× |
| 量化难度 | 相对简单 | 困难（动态范围 + outlier） |

### 1.2 为什么 Activation Quantization 更难？

**Outlier 问题：**

在 LLM 的 Transformer 层中，某些**固定通道**的激活值异常大：
- LayerNorm / RMSNorm 产生"emergent features"——某些特定维度值远超其他维度
- 例如：LLaMA-13B 第 3 层 FFN 输出中，通道 1415 的 magnitude 可能是其他通道的 **100 倍**

**数学后果：**
- 按 min-max 确定 scale factor 时，s 被 outlier 主宰 → 绝大多数正常值被量化到极少数 bin → **信息丢失严重**
- 按 MSE 优化 clip 时，outlier 的 clip error >> 正常值的 round error → **MSE 被 outlier 主导**

这就是 **LLM.int8()** (2022) 和 **SmoothQuant** (2023) 论文的核心动机。

### 1.3 权重分布

LLM 权重分布通常：
- 各层近似正态分布 $\mathcal{N}(0, \sigma^2)$
- 某些层的部分列可能有更宽的方差（emergent features 的对应权重）
- QKV 投影和 FFN 输入/输出投影的分布略有不同

**为什么 Weight-only 量化（GPTQ/AWQ）可行？**
- 权重是静态已知的 → 可以做精细的逐列量化
- 权重分布相对干净 → 即使 INT4，精度损失也较小
- 激活保持 FP16 → 避免了激活量化的最大难点

---

## 2. PTQ 校准 (Calibration)

### 2.1 什么是校准？

校准是 PTQ 的**核心流程**：在量化前，用少量数据（几百到几千样本）跑一遍模型前向，收集每层的激活统计量，据此确定量化参数 $(s, z)$。

### 2.2 校准流程（逐层校准）

```
for each layer l from 1 to L:
    1. 用校准数据跑前向到 layer l-1 → 收集 layer l 的输入 X
    2. 根据 X 的统计量确定 layer l 的量化参数 (s_w, z_w, s_a, z_a)
    3. 将 layer l 量化（模拟）
    4. 量化后的 layer l 输出作为 layer l+1 的输入
end
```

**注意：** 逐层校准很重要——如果对 layer l 的输入做了假定量化后的误差异步考虑到后续层，会遇到**误差传播 (Error Propagation)**。

### 2.3 校准方法对比

| 方法 | 策略 | 公式 | 优点 | 缺点 |
|------|------|------|------|------|
| **Min-Max** | 覆盖全范围 | $s = (x_{\max} - x_{\min})/(2^b-1)$ | 简单，无 clipping error | Outlier 敏感 |
| **MSE** | 最小化重建误差 | $\arg\min_s \sum \|x_i - \hat{x}_i(s)\|^2$ | 理论上最优 | 需要校准数据，计算稍多 |
| **KL Divergence (TensorRT)** | 最小化分布差异 | $\arg\min_s D_{KL}(p(x) \| q(x;s))$ | 适合偏斜分布 | 需建直方图 |
| **Percentile** | 按分位数 clip | $s = (\text{p99} - \text{p1})/(2^b-1)$ | 自动排除 outlier | 丢失 1-2% 信息 |
| **ACIQ (Analytical)** | 假设分布 | $\alpha_{\text{Laplace}} = 2\sigma / \sqrt{3}$ | 无需数据 | 需知道真实分布 |

### 2.4 工业实践

- **TensorRT-LLM**：使用 KL Divergence 校准（从 TensorRT 继承），逐层执行
- **vLLM (AWQ)**：加载**预量化**的权重（由 AutoAWQ 在校准后保存），不在推理时校准
- **llama.cpp (GGUF)**：`quantize` 工具读取 FP16 模型 + 校准数据 → 逐层计算量化参数 → 保存 GGUF

---

## 3. GPTQ 的逐层贪心量化

### 3.1 问题形式化

GPTQ 的核心思想：**不要最小化权重重建误差，要最小化输出重建误差。**

给定校准输入 $\mathbf{X} \in \mathbb{R}^{d_{\text{in}} \times N}$（$N$ 个 token），原始权重 $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$：

$$\arg\min_{\mathbf{W}_q} \|\mathbf{W}\mathbf{X} - \mathbf{W}_q\mathbf{X}\|_F^2$$

而不是 $\|\mathbf{W} - \mathbf{W}_q\|_F^2$。

### 3.2 逐列量化 + Hessian 修正

GPTQ 逐列（column-by-column）进行量化，每量化一列后，**调整剩余列**以补偿误差：

**算法：**
```
对 W 的每一列 i = 1 到 d_in:
    1. quantize(W[:, i]) → W_q[:, i]  // 量化第 i 列
    2. error = (W[:, i] - W_q[:, i]) / [H^{-1}]_{i,i}  // 计算量化误差
    3. W[:, i+1:] -= error · H^{-1}_{i,i+1:}  // 补偿剩余列
```

其中 $\mathbf{H} = 2\mathbf{X}\mathbf{X}^T$ 是输入激活的二阶矩矩阵（近似 Hessian）。

### 3.3 为什么使用二阶信息？

- 直觉：如果输入激活的某个方向方差大（H 对角线元素大），该方向的权重误差影响大 → 应更多地补偿
- 数学：二阶泰勒展开 $\Delta L \approx \frac{1}{2}(\mathbf{W} - \mathbf{W}_q)^T \mathbf{H} (\mathbf{W} - \mathbf{W}_q)$

---

## 4. Cross-Layer Equalization (CLE) 与 SmoothQuant

### 4.1 CLE 的数学基础

对于连续的全连接层：$\mathbf{Y} = f(\mathbf{X}\mathbf{W}_1) \mathbf{W}_2$，其中 $f$ 是 $\text{ReLU}$ 或 $\text{GeLU}$。

**关键洞察：** ReLU/GeLU 满足**分段线性**且对缩放具有**部分不变性**：
$$f(s \cdot x) = s \cdot f(x) \quad \text{对于 ReLU（当 } s>0\text{ 时）}$$

利用此性质做等价变换：
$$\mathbf{Y} = \underbrace{f(\mathbf{X} \cdot \text{diag}(\mathbf{s})^{-1})}_{\text{去掉 outlier}} \cdot \underbrace{\text{diag}(\mathbf{s}) \cdot \mathbf{W}_1}_{\text{增加权重的量化难度}} \cdot \mathbf{W}_2$$

### 4.2 SmoothQuant：将 CLE 用于激活量化

SmoothQuant 将 CLE 的思想扩展到 Transformer 注意力层：

**数学等价变换：**
$$\mathbf{Y} = \mathbf{X}\mathbf{W} = (\mathbf{X} \cdot \text{diag}(\mathbf{s})^{-1}) \cdot (\text{diag}(\mathbf{s}) \cdot \mathbf{W})$$

- **$\mathbf{s}$（平滑因子）：** 计算为 $\mathbf{s}_j = \max(|\mathbf{X}_{:,j}|)^{\alpha} / \max(|\mathbf{W}_{:,j}|)^{1-\alpha}$，其中 $\alpha$ 是迁移参数（通常 0.5）
- **效果：** 将量化难度从激活（有 outlier）**迁移**到权重（分布好）

**这就是"平滑"的本质：** 通过 $s$ 因子缩放，使激活的 channel-wise outlier 被平滑掉，而权重的额外缩放不会显著增加其量化难度。

---

## 5. Outlier 成因分析

### 5.1 Emergent Features

在大型 Transformer 中，某些通道在 LayerNorm 后会出现"emergent features" —— magnitude 远超其他通道：

- LayerNorm 将每个 token 归一化到单位方差 → 改变了通道间的相对比例
- 注意力机制的 softmax 产生稀疏、大的输出值 → 某些 token 的某些维度很大
- RMSNorm 也存在相同问题

### 5.2 架构影响

| 架构组件 | 对 Outlier 的影响 |
|----------|-----------------|
| LayerNorm/RMSNorm | 主要成因 — 在特定通道放大值 |
| Attention Softmax | 产生稀疏、大的 output |
| RoPE (Rotary Position Encoding) | 通过旋转改变通道相关性，可能间接影响 outlier 模式 |
| GQA/MQA | Grouped/Multi-Query Attention 减少了 KV 通道数，KV Cache 量化时挑战不同 |

### 5.3 各方法的 Outlier 处理策略

| 方法 | 策略 |
|------|------|
| LLM.int8() | 将 outlier 通道（<0.1% 的通道）保留 FP16，其余 INT8 量化 → mixed-precision |
| SmoothQuant | 通过数学等价变换将 outlier 从激活迁移到权重 → 无精度损失 |
| AWQ | 激活感知 — 根据激活 magnitude 决定每个通道的量化精度 |
| QuaRot | 通过随机正交旋转消除激活 outlier |

---

## 在前沿方法中的应用

- `activation_outlier` → [[llm-int8]] (mixed-precision decomposition) → [[smoothquant]] (mathematical equivalence migration)
- `calibration` → [[awq]] (activation-aware calibration), [[gptq-quantization]] (Hessian-based calibration)
- `cross_layer_equalization` → [[smoothquant]] (theoretical precursor of SmoothQuant)
- `gptq_greedy_obj` → [[gptq-quantization]] (最小化输出误差而非权重误差)
