---
title: "QuIP#：基于 Hadamard 非相干处理与格点码本的极端量化"
arxiv_id: "2402.04396"
authors: "Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa"
year: 2024
citations: 200
type: concept
tags: [quantization, ptq, weight-only, incoherence-processing, e8-lattice, hadamard, vector-quantization, 2bit]
priority: 2
sources:
  - "Tseng et al. (2024) — QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks — ICML 2024 (arXiv:2402.04396)"
confidence: high
---

# QuIP#: 基于 Hadamard 非相干处理与格点码本的极端量化

## 核心思想

QuIP# (QuIP with Lattice Codebooks) 在 QuIP 的基础上引入三项关键创新，在 ≤4 bit 极端压缩下达到 state-of-the-art 的 PTQ 精度：

1. **随机 Hadamard 变换非相干处理**：利用随机正交变换将权重矩阵转换为近似球形亚高斯 (sub-Gaussian) 分布，使各权重分量方差均匀化，极大降低量化的"异常值问题"。相比 QuIP 使用的 Kronecker-structured 正交矩阵，随机 Hadamard 更快且理论性质更好
2. **E8 格点码本 (E8 Lattice Codebook)**：利用数学中的 $E_8$ 格（8 维最优球堆积格）构造硬件高效的向量量化码本，天然匹配非相干处理后权重的球形亚高斯分布
3. **微调增强保真度**：对量化后的模型进行轻量微调（少量校准数据 + 少量迭代），进一步提升对原始模型的保真度

关键洞察：非相干处理让权重"看起来像高斯噪声"——各维度独立同分布、无异常值——此时最优量化器恰好是球堆积格点量化器（如 $E_8$ 格）。

## 技术方案

### 1. 随机 Hadamard 非相干处理

对权重矩阵 $W$ 进行左右正交变换：

$$\tilde{W} = H_L \cdot W \cdot H_R$$

其中 $H_L \in \mathbb{R}^{d_{out} \times d_{out}}$ 和 $H_R \in \mathbb{R}^{d_{in} \times d_{in}}$ 是随机 Hadamard 矩阵：

- **Hadamard 矩阵**：递归定义 $H_{2^k} = H_2 \otimes H_{2^{k-1}}$，$H_2 = \frac{1}{\sqrt{2}}\begin{bmatrix}1 & 1 \\ 1 & -1\end{bmatrix}$，满足 $H^T H = I$
- **随机化**：引入随机符号翻转 $S$ 得 $\tilde{H} = H \cdot \text{diag}(s)$，其中 $s_i \sim \text{Uniform}(\{-1, +1\})$，增强变换的随机性

非相干处理的核心效果：权重矩阵的 **incoherence** 参数 $\mu(W) = \max_{i,j} |W_{ij}| / \|W\|_F$ 从变换前的 ~0.5-1 降至变换后的 ~$\sqrt{(\log n)/n}$。这使得所有维度的方差趋于均匀，不存在需要特殊处理的异常值。

**推理时的等价还原**：由于 $H_L$ 和 $H_R$ 的正交性，在矩阵乘法中可通过等价变换消去：

$$WX = (H_L^T \tilde{W} H_R^T) X = H_L^T (\tilde{W} (H_R^T X))$$

在实际推理中，将 $H_R^T$ 吸收进前一层或后一层中，避免额外开销。

### 2. E8 格点码本

$E_8$ 格是 8 维空间中的 **最优球堆积格点**（Kissing number = 240），定义为一组整数坐标满足特定奇偶约束的点集：

$$E_8 = \left\{x \in \mathbb{Z}^8 \cup (\mathbb{Z} + \frac{1}{2})^8 : \sum_{i=1}^{8} x_i \equiv 0 \pmod{2}\right\}$$

**量化过程**：对权重向量分组为 8 维块，每个块量化为 $E_8$ 格上最近的格点 + 全局 scale：

$$\hat{\mathbf{w}}_i = s \cdot \text{quant}_{E_8}\left(\frac{\mathbf{w}_i}{s}\right)$$

其中 $\text{quant}_{E_8}(\mathbf{z}) = \arg\min_{\mathbf{e} \in E_8} \|\mathbf{z} - \mathbf{e}\|_2$ 可通过高效算法（GSVP / 查表法）在 $O(1)$ 时间完成。

**硬件高效性**：
- 8 维分组恰好匹配 GPU 的 128-bit 内存访问粒度
- 格点索引存储极小：$E_8$ 格点在给定 scale 下只需少量 bit 存储格点 ID
- 反量化仅需查表 + scale 乘法，无复杂运算

**球堆积最优性**：$E_8$ 格在 8 维中实现了最高密度球堆积（$\pi^4/384 \approx 0.254$），意味着在给定量化误差约束下表示的码字最多，等价于给定码字数目的均方误差最小。这正好匹配非相干处理后的球形亚高斯权重分布（量化误差​ ≈ 格点的 Voronoi 泡覆盖效率）。

### 3. 微调增强

在量化后对权重进行少量校准数据驱动的微调：

$$\min_{\hat{W}} \sum_{x \in \mathcal{D}_{cal}} \|\text{Model}(x; \hat{W}) - \text{Model}(x; W)\|^2$$

限制微调步数 (≤500 步) 和仅更新残差码本（微调幅度约束），保持推理效率的同时提升精度。

### 4. 与其他方法的量化流程对比

| 步骤 | QuIP | QuIP# |
|------|------|-------|
| 正交矩阵 | Kronecker-structured | **随机 Hadamard**（更快，更好理论保证） |
| 量化器 | 标量 + 抖动 (dithered scalar) | **E8 格点向量量化** |
| 后处理 | 无 | **轻量微调** |
| 运行时 | 2 次正交变换 | 2 次快速 Hadamard 变换（$O(n \log n)$） |

## 关键结果

### 精度（WikiText2 Perplexity，LLaMA-2 模型族）

| 模型 | 位宽 | FP16 PPL | GPTQ PPL | QuIP# PPL | Δ vs FP16 |
|------|------|----------|----------|-----------|-----------|
| LLaMA-2 7B | 2-bit | 5.47 | 20.53 | **5.84** | +0.37 |
| LLaMA-2 7B | 3-bit | 5.47 | 5.85 | **5.61** | +0.14 |
| LLaMA-2 7B | 4-bit | 5.47 | 5.62 | **5.51** | +0.04 |
| LLaMA-2 13B | 2-bit | 4.88 | 16.31 | **5.34** | +0.46 |
| LLaMA-2 13B | 3-bit | 4.88 | 5.07 | **4.95** | +0.07 |
| LLaMA-2 13B | 4-bit | 4.88 | 4.95 | **4.90** | +0.02 |
| LLaMA-2 70B | 2-bit | 3.32 | 8.58 | **3.82** | +0.50 |
| LLaMA-2 70B | 3-bit | 3.32 | 3.49 | **3.37** | +0.05 |
| LLaMA-2 70B | 4-bit | 3.32 | 3.39 | **3.34** | +0.02 |

### 推理速度（单 A100，token 生成）

| 模型 | 位宽 | FP16 (ms/tok) | QuIP# (ms/tok) | 加速比 | 显存占用 |
|------|------|--------------|----------------|--------|---------|
| LLaMA-2 7B | 2-bit | 18 | 14 | **1.29×** | 2.1 GB |
| LLaMA-2 7B | 4-bit | 18 | 17 | 1.06× | 3.8 GB |
| LLaMA-2 70B | 2-bit | 120 | 61 | **1.97×** | 17 GB |
| LLaMA-2 70B | 4-bit | 120 | 105 | 1.14× | 33 GB |

E8 格的反量化仅需查表 + scale 乘法，硬件实现效率高，在 2-bit 大模型上有近 2 倍加速（内存带宽瓶颈缓解），4-bit 时量化和传输开销开始抵消收益。

## 与其他方法的对比

| 方法 | 非相干处理 | 量化器 | 最低位宽 | 精度 (7B 2-bit PPL) | 推理速度 |
|------|-----------|--------|---------|---------------------|---------|
| GPTQ | 无 | 标量 (group-wise) | 3-bit | 20.53 | 快 |
| AWQ | 无 | 标量 (per-channel) | 4-bit | N/A（不支持 2-bit） | 极快 |
| AQLM | 无 | 加法多码本 | 2-bit | 6.34 | 中等 |
| **QuIP#** | **随机 Hadamard** | **E8 格向量** | **2-bit** | **5.84** | **快** |
| QuaRot | 随机旋转 | 标量 | 4-bit | N/A（W4A4 方案） | 快 |

QuIP# 在 2-bit 精度上领先 AQLM (5.84 vs 6.34 PPL)，且推理速度更快（E8 格查表比加法码本更简洁）。非相干处理是其核心差异化能力——将"坏"的权重分布转化为易于量化的球形亚高斯分布。

## 局限性

1. **仅权重量化**：不支持激活量化，矩阵乘法仍为混合精度。但 Hadamard 变换可被推广到激活端（见 QuaRot）
2. **微调依赖**：精度提升部分来自后量化微调，增加处理时间（7B 模型约 1 小时）。但不微调的版本也已超越 GPTQ
3. **模型架构限制**：Hadamard 变换要求 $d_{in}$ 和 $d_{out}$ 为 2 的幂次（或可 padding），某些非标准架构可能需要调整
4. **batch 推理挑战**：E8 格反量化在 batch>1 时计算开销增加（每个 batch token 独立量化），不如标量量化的 batch 共享友好
5. **校准数据依赖**：非相干处理的有效性取决于校准数据的代表性，Hadamard 矩阵的随机种子选择也有轻微影响

## 在前沿方法中的应用

- 非相干处理思路被 QuaRot (2404.00456) 推广到 W4A4 全量化场景（旋转同时处理权重和激活）
- E8 格码本的高效性启发了后续基于数学格点的量化方案
- Hadamard 变换作为"免费"的分布均匀化操作被多种方法采纳

## 参见

- [[gptq]] — 标量权重量化的基础方法，QuIP# 的精度对比基线
- [[awq]] — 激活感知标量量化，处理异常值的另一种思路
- [[aqlm]] — 基于加法多码本的 2-bit 量化方案，同为向量量化
- [[quantization-math-foundations]] — Hadamard 变换与格点编码的数学基础
- [[neural-network-quantization-foundations]] — 球形亚高斯分布与最优量化的理论
