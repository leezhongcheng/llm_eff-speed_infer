---
title: 量化数学基础
created: 2026-06-30
updated: 2026-07-01
type: concept
tags: [math-foundation, quantization, quantization-format]
sources:
  - "Gholami et al. (2021) — A Survey of Quantization Methods for Efficient Neural Network Inference — 量化综述，覆盖 §2-4 量化基础与 PTQ/QAT 全貌"
  - "Nagel et al. (2021) — A White Paper on Neural Network Quantization — §2-3 均匀量化基础与误差分析"
  - "Krishnamoorthi (2018) — Quantizing deep convolutional networks for efficient inference: A whitepaper — Google 量化白皮书，per-channel 量化方案"
  - "Jacob et al. (2018) — Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference — TensorFlow Lite INT8 推理方案"
  - "Bengio et al. (2013) — Estimating or Propagating Gradients Through Stochastic Neurons — STE 原始文献"
  - "Gray (1984) — Vector Quantization — VQ 经典文献，码本学习理论基础"
  - "Jégou et al. (2011) — Product Quantization for Nearest Neighbor Search — PQ 原始文献，AQLM/QuIP# 的数学源头"
confidence: high
---

# 量化数学基础

## 1. 均匀量化 (Uniform Quantization)

### 1.1 基本定义

量化是将连续值（FP16/FP32）映射到离散整数（INT4/INT8）的过程。均匀量化是最基础的形式——量化区间等间距。

**量化操作 (Quantize)：**
$$q = \text{clamp}\left(\text{round}\left(\frac{x}{s} + z\right), q_{\text{min}}, q_{\text{max}}\right)$$

**反量化操作 (Dequantize)：**
$$\hat{x} = s \cdot (q - z)$$

其中：
- $x$：原始浮点值
- $q$：量化后的整数值
- $\hat{x}$：反量化恢复的浮点值（存在误差）
- $s$：**scale factor**（缩放因子），浮点数，决定量化精度
- $z$：**zero point**（零点），整数，将浮点 $0$ 映射到的量化值
- $q_{\text{min}}, q_{\text{max}}$：量化范围的上下界（如 INT8 为 [-128, 127]）

### 1.2 Scale Factor 的计算

对于非对称量化（asymmetric）：
$$s = \frac{x_{\text{max}} - x_{\text{min}}}{q_{\text{max}} - q_{\text{min}}}$$
$$z = \text{round}\left(q_{\text{max}} - \frac{x_{\text{max}}}{s}\right)$$

对于对称量化（symmetric），$z = 0$：
$$s = \frac{\max(|x_{\text{max}}|, |x_{\text{min}}|)}{q_{\text{max}}}$$
其中 $q_{\text{max}} = |q_{\text{min}}|$ （左右对称）。

### 1.3 手工计算示例

> 将 FP16 权重 `[0.2, -0.5, 1.3, -0.1]` 量化到 INT4（范围 [-8, 7]）

**非对称量化：**
- $x_{\text{min}} = -0.5$, $x_{\text{max}} = 1.3$
- $s = (1.3 - (-0.5)) / (7 - (-8)) = 1.8 / 15 = 0.12$
- $z = \text{round}(7 - 1.3 / 0.12) = \text{round}(7 - 10.83) = \text{round}(-3.83) = -4$
- 量化结果：
  - $q(0.2) = \text{clamp}(\text{round}(0.2/0.12 + (-4)), -8, 7) = \text{clamp}(\text{round}(-2.33), -8, 7) = -2$
  - $q(-0.5) = \text{clamp}(\text{round}(-0.5/0.12 - 4), -8, 7) = \text{clamp}(\text{round}(-8.17), -8, 7) = -8$
  - $q(1.3) = \text{clamp}(\text{round}(1.3/0.12 - 4), -8, 7) = \text{clamp}(\text{round}(6.83), -8, 7) = 7$
  - $q(-0.1) = \text{clamp}(\text{round}(-0.1/0.12 - 4), -8, 7) = \text{clamp}(\text{round}(-4.83), -8, 7) = -5$
- 反量化验证：
  - $\hat{x}(0.2) = 0.12 \times (-2 - (-4)) = 0.12 \times 2 = 0.24$（误差 0.04）
  - $\hat{x}(-0.5) = 0.12 \times (-8 - (-4)) = 0.12 \times (-4) = -0.48$（误差 0.02）
  - $\hat{x}(1.3) = 0.12 \times (7 - (-4)) = 0.12 \times 11 = 1.32$（误差 0.02）
  - $\hat{x}(-0.1) = 0.12 \times (-5 - (-4)) = 0.12 \times (-1) = -0.12$（误差 0.02）

**对称量化：**
- $s = \max(|1.3|, |-0.5|) / 7 = 1.3 / 7 \approx 0.1857$
- $z = 0$
- 反量化验证：
  - $\hat{x}(0.2) = 0.1857 \times \text{round}(0.2/0.1857) = 0.1857 \times 1 = 0.1857$（误差 0.014）
  - $\hat{x}(-0.5) = 0.1857 \times \text{round}(-0.5/0.1857) = 0.1857 \times (-3) = -0.5571$（误差 0.057）

---

## 2. 量化误差分析

### 2.1 误差来源

量化总误差 = **舍入误差 (Rounding Error)** + **截断误差 (Clipping Error)**

$$\text{MSE}_{\text{total}} = \underbrace{\frac{s^2}{12}}_{\text{rounding noise}} + \underbrace{\int_{-\infty}^{x_{\text{min}}}(x - x_{\text{min}})^2 p(x)dx + \int_{x_{\text{max}}}^{\infty}(x - x_{\text{max}})^2 p(x)dx}_{\text{clipping noise}}$$

其中 $s = (x_{\text{max}} - x_{\text{min}})/(2^b - 1)$ 是量化步长。

### 2.2 核心洞察：Clipping >> Rounding

**为什么 clipping 比 rounding 更重要？**

- Rounding 误差最大为 $\pm s/2$（相邻量化值之间的一半）
- Clipping 误差可以**无限大**：如果模型激活中存在 magnitude = 100 的 outlier，被 clip 到 10 后误差 = 90

这就是为什么 LLM 量化的核心难题不是"量化精度不够"，而是**"outlier 被 clip 后灾难性精度损失"**。LLM.int8() 和 SmoothQuant 的核心动机皆源于此。

### 2.3 最优 Clip 范围选择

| 方法 | 策略 | 适用场景 |
|------|------|---------|
| Min-Max | $[x_{\text{min}}, x_{\text{max}}]$ | 无 outlier 时的最佳选择 |
| MSE | $\arg\min_{\alpha} \mathbb{E}[(x - \hat{x})^2]$ | 最小化重建误差，需要校准数据 |
| Percentile | $[\text{p1}, \text{p99}]$ | 简单有效，自动排除极端 outlier |
| KL Divergence (TensorRT) | 最小化原始分布与量化分布的 KL 散度 | 激活量化常用 |
| ACIQ (Banner et al. 2019) | 分析性公式 $\alpha = \frac{2\sigma}{\sqrt{3}}$ for Laplace | 无需校准数据的分析解 |

---

## 3. 对称 vs 非对称量化

### 3.1 公式对比

| 类型 | 量化公式 | Zero Point | 范围 |
|------|---------|-----------|------|
| 对称 (Symmetric) | $q = \text{round}(x / s)$ | $z = 0$ | $[-|\alpha|, |\alpha|]$ |
| 非对称 (Asymmetric) | $q = \text{round}((x - x_{\text{min}}) / s)$ | $z \neq 0$ | $[x_{\text{min}}, x_{\text{max}}]$ |

### 3.2 各适用场景

| 场景 | 推荐方案 | 原因 |
|------|---------|------|
| INT4 权重 | **对称** | 权重分布通常对称（近似零均值），对称量化去除 zero point 计算开销 |
| INT8 激活 | **非对称** | 激活分布偏斜（ReLU 后只有正值），非对称量化利用全范围 |
| INT8 权重 | 皆可 | 范围足够大，两种方案差异小 |

### 3.3 工业实践

- **GPTQ/AWQ INT4**：默认使用对称量化（`sym=True`），group_size=128
- **LLM.int8()**：vector-wise 量化 + mixed-precision decomposition
- **SmoothQuant**：通过数学等价变换将非对称量化转换为对称量化

---

## 4. Straight-Through Estimator (STE)

### 4.1 问题的产生

在 Quantization-Aware Training (QAT) 中，需要在训练时模拟量化的影响。量化函数 $\text{round}()$ 的梯度几乎处处为 0（除不可微点外），无法用标准反向传播训练。

### 4.2 STE 的解决方案

**前向传播：** 正常执行量化操作
$$y = Q(x) = \text{clamp}(\text{round}(x/s + z), q_{\text{min}}, q_{\text{max}})$$

**反向传播：** 直接将量化器的梯度"直通"（skip the quantizer）
$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \mathbf{1}_{q_{\text{min}} \leq x/s + z \leq q_{\text{max}}}$$

即：反向传播时把量化器当作恒等函数处理，但 clamp 到量化范围之外的梯度置零。

### 4.3 为什么 STE 有效？

1. **高维空间的梯度期望不变：** 量化误差 $\epsilon_i$ 在各维度独立，$\mathbb{E}[\nabla f(x + \epsilon)] \approx \nabla f(x)$ 当 $f$ 足够平滑且 $\epsilon$ 均值为零时
2. **参数空间的鲁棒性：** 神经网络参数是过参数化的，对微小扰动不敏感
3. **经验验证：** Hubara et al. (2016) "Binarized Neural Networks" 首次在 BNN 中验证 STE 可行

### 4.4 在前沿工作中的应用

- **QLoRA：** 使用 STE 将 NF4 量化后的梯度传回 LoRA 参数
- **BitNet b1.58：** 使用 STE 训练 1.58-bit 权重（三值量化）

---

## 5. 非均匀量化与向量量化

### 5.1 非均匀量化

均匀量化假设数据均匀分布，但实际数据常有长尾。非均匀量化允许不等的量化区间。

**Lloyd-Max 量化器：**
- 迭代优化量化电平（码本）使 MSE 最小
- 最优解满足：每个量化区间以重构值为中心，且重构值是区间内数据的期望值
- 需要知道数据分布 → 通常用 K-means 聚类近似

**为什么实际中均匀量化更常用？**
- 均匀量化的 scale/zero point 可以直接用于 INT 算术计算
- 非均匀量化需要查表（lookup table），增加延迟
- 现代 GPU 的 INT4/INT8 Tensor Core 只能执行均匀的 INT 乘法

### 5.2 Product Quantization (PQ)

将高维向量 $\mathbf{x} \in \mathbb{R}^D$ 分解为 $M$ 个子向量：
$$\mathbf{x} = [\mathbf{x}^{(1)}, \mathbf{x}^{(2)}, ..., \mathbf{x}^{(M)}], \quad \mathbf{x}^{(i)} \in \mathbb{R}^{D/M}$$

每个子空间独立训练码本 $\mathcal{C}^{(i)} = \{\mathbf{c}_1^{(i)}, ..., \mathbf{c}_K^{(i)}\}$。

**存储压缩：** $D \times 32$ bits → $M \times \log_2 K$ bits

**在 LLM 量化中的应用：**
- **AQLM：** 将 weight matrix 的行分组，每组用 PQ 压缩到一个低维子空间的码本
- **QuIP#：** 使用 incoherence processing + E8 lattice codebook，在 2-bit 达到近乎无损
- **GPTVQ：** 使用 GPT-style autoregressive 码本预测

### 5.3 码本学习

给定数据 $\mathbf{X} \in \mathbb{R}^{N \times d}$，学习码本 $\mathbf{C} \in \mathbb{R}^{K \times d}$：

**优化目标：**
$$\min_{\mathbf{C}, \mathbf{A}} \|\mathbf{X} - \mathbf{A}\mathbf{C}\|^2 \quad \text{s.t.} \quad \mathbf{A}_{i,:} \in \{\text{one-hot}\}$$

等价于 K-means 聚类。实际中使用迭代优化或 Straight-Through Gumbel-Softmax。

---

## 6. 信息论基础

### 6.1 Rate-Distortion Theory

对于给定的失真阈值 $D$，理论最小码率 $R(D)$：
$$R(D) = \min_{p(\hat{x}|x): \mathbb{E}[d(x,\hat{x})] \leq D} I(X; \hat{X})$$

对于高斯源，$R(D) = \frac{1}{2}\log_2(\sigma^2 / D)$，即每减少一半失真需要多 0.5 bit。

### 6.2 对 LLM 量化的启示

- **理论下界：** INT4（4 bit）的 MSE 理论下界约为 FP16 的 $(\frac{1}{2^4})^2 = 1/256$ 精度
- **实际差距：** 由于 LLM 权重的非高斯性，实际精度通常低于理论下界
- **感知 vs 失真：** 对于生成任务，perplexity 等指标受量化误差影响的方式与纯 MSE 不同

---

## 在前沿方法中的应用

- `uniform_quantization` → [[gptq-quantization]] (per-group uniform quantization with Hessian correction)
- `STE` → [[qlora]] (STE for NF4 gradient backpropagation)
- `vector_quantization` + `product_quantization` → [[aqlm]] (codebook-based weight compression)
- `product_quantization` + `incoherence` → [[quip-sharp]] (incoherence processing + E8 lattice PQ)
- `clipping_error` + `outlier` → [[smoothquant]] (outlier smoothing via mathematical equivalence)
- `calibration` → [[awq]] (activation-aware weight quantization)
- `non_uniform_quantization` → [[kvquant]] (non-uniform KV cache quantization)
