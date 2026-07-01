---
title: 主流推理框架量化支持矩阵
created: 2026-07-01
updated: 2026-07-01
type: comparison
tags:
  - quantization
  - inference-framework
  - comparison
  - quantization-format
  - weight-quantization
  - kv-cache-quantization
  - kernel-implementation
sources:
  - https://github.com/vllm-project/vllm (README + 量化文档)
  - https://github.com/NVIDIA/TensorRT-LLM (README + quantization/mode.py)
  - https://github.com/sgl-project/sglang (README + 量化文档)
  - https://github.com/ggerganov/llama.cpp (README + ggml.h)
  - https://github.com/turboderp/exllamav2 (README)
confidence: high
---

# 主流推理框架量化支持矩阵

> 调研时间：2026-07-01。基于各框架最新文档/源码分析。

## 概述

本文档对五大主流 LLM 推理框架的量化支持能力进行系统性对比，覆盖量化方法、精度等级、硬件后端三大维度。

**对比框架：**
- **vLLM** — 通用型高性能推理引擎（UC Berkeley / 社区驱动）
- **TensorRT-LLM** — NVIDIA 官方推理优化框架
- **SGLang** — 面向 LLM/VLM 的高效推理框架（LMSYS）
- **llama.cpp** — 纯 C/C++ 跨平台 LLM 推理库（ggerganov）
- **ExLlamaV2** — 消费级 GPU 专用推理库（turboderp）

## 一、量化方法总览对比矩阵

| 量化方法 | vLLM | TensorRT-LLM | SGLang | llama.cpp | ExLlamaV2 |
|:---------|:----:|:------------:|:------:|:---------:|:---------:|
| **AWQ** (W4A16) | ✅ | ✅ (W4A16_AWQ, W4A8_AWQ) | ✅ (含 Marlin) | ❌ | ❌ |
| **GPTQ** (W4A16) | ✅ | ✅ (W4A16_GPTQ, W8A16_GPTQ) | ✅ (含 Marlin) | ❌ | ✅ (4-bit) |
| **SmoothQuant** (W8A8) | ✅ (llm-compressor) | ✅ (多种变体) | ✅ (w8a8_int8) | ❌ | ❌ |
| **FP8** (W8A8) | ✅ (llm-compressor, 在线量化) | ✅ (E4M3, block scales) | ✅ (fp8, w8a8_fp8, modelopt_fp8) | ❌ (仅权重存储) | ❌ |
| **FP8 KV Cache** | ✅ | ✅ | ✅ (在线量化) | ❌ | ❌ |
| **MXFP4** (Microscaling) | ✅ (Marlin, FlashInfer) | ✅ (W4A8_MXFP4_FP8/MXFP8) | ✅ (mxfp4, Aiter) | ✅ (GGML_TYPE_MXFP4) | ❌ |
| **NVFP4** (Blackwell) | ✅ (Marlin, FlashInfer) | ✅ (Native, 含 KV Cache) | ✅ (modelopt_fp4, petit_nvfp4) | ✅ (GGML_TYPE_NVFP4) | ❌ |
| **INT8** (Weight-only) | ✅ (bitsandbytes, TorchAO) | ✅ (W8A16) | ✅ (blockwise_int8) | ✅ (Q8_0, Q8_1) | ✅ (EXL2 8-bit) |
| **INT4** (Weight-only) | ✅ (bitsandbytes, TorchAO) | ✅ (W4A16) | ✅ (int4wo via TorchAO) | ✅ (Q4_0, Q4_1, Q4_K) | ✅ (EXL2 4-bit, GPTQ 4-bit) |
| **INT4 KV Cache** | ✅ | ❌ | ❌ (WIP) | ❌ | ✅ (Q4 cache) |
| **GGUF** | ✅ (CUDA) | ❌ | ✅ (CUDA) | ✅ (原生格式) | ❌ |
| **EXL2** (2~8-bit 混合) | ❌ | ❌ | ❌ | ❌ | ✅ (核心格式) |
| **K-quant** (Q2_K~Q6_K) | ❌ | ❌ | ❌ | ✅ (核心格式) | ❌ |
| **I-quant** (IQ1~IQ4) | ❌ | ❌ | ❌ | ✅ (极限低比特) | ❌ |
| **TQ** (Ternary 1.58-bit) | ❌ | ❌ | ❌ | ✅ (TQ1_0, TQ2_0) | ❌ |
| **Compressed-Tensors** | ✅ | ❌ | ✅ | ❌ | ❌ |
| **Quark** (AMD) | ✅ | ❌ | ✅ (含 MoE INT4→FP8) | ❌ | ❌ |
| **ModelOpt** (NVIDIA) | ✅ | ✅ (核心集成) | ✅ (modelopt_fp8/fp4) | ❌ | ❌ |
| **TorchAO** | ✅ | ❌ | ✅ (partial) | ❌ | ❌ |
| **BitsAndBytes** | ✅ | ❌ | ✅ (experimental) | ❌ | ❌ |
| **在线动态量化** | ✅ (FP8/INT8) | ❌ (须预先编译) | ✅ (FP8/INT8/MXFP8) | ❌ | ❌ |

**图例说明：** ✅ = 完整支持 | ❌ = 不支持或极有限 | WIP = 开发中 | (partial) = 部分支持

## 二、精度/格式维度对比

### 2.1 Weight-only 量化

| 框架 | 支持位宽 | 格式 | 特点 |
|:-----|:--------|:-----|:-----|
| vLLM | INT4, INT8, FP8, NVFP4, MXFP4 | AWQ, GPTQ, bitsandbytes, TorchAO, GGUF, Marlin | Marlin kernel 加速 AWQ/GPTQ/FP8/FP4 |
| TensorRT-LLM | INT4, INT8, FP8, NVFP4, MXFP4 | AWQ, GPTQ, SmoothQuant, NVFP4 | 最完整，含 SmoothQuant 多粒度变体 |
| SGLang | INT4, INT8, FP8, NVFP4, MXFP4 | AWQ, GPTQ, TorchAO, GGUF, ModelOpt, Quark | 多 GEMM 后端可切换 |
| llama.cpp | Q2~Q8, IQ1~IQ4, MXFP4, NVFP4, TQ | GGUF (K-quant, I-quant, TQ) | 1.5~8 bit 全覆盖，极限低比特 |
| ExLlamaV2 | 2~8 bit (任意 bpw) | GPTQ, EXL2 | EXL2 支持混合精度，同一模型不同层不同位宽 |

### 2.2 Activation（激活）量化（W_X_A_Y）

| 框架 | W8A8 | W4A8 | W4A4 | W8A16 |
|:-----|:----:|:----:|:----:|:----:|
| vLLM | ✅ FP8 / INT8 (llm-compressor) | ✅ INT8 (llm-compressor) | ❌ | ✅ AWQ/GPTQ/bitsandbytes |
| TensorRT-LLM | ✅ FP8 / INT8 (SmoothQuant) | ✅ QServe / AWQ | ❌ | ✅ AWQ/GPTQ |
| SGLang | ✅ w8a8_int8 / w8a8_fp8 | ✅ quark_int4fp8_moe (AMD) | ❌ | ✅ AWQ/GPTQ |
| llama.cpp | ❌ | ❌ | ❌ | ✅ Q8_0 / Q4_K 等 |
| ExLlamaV2 | ❌ | ❌ | ❌ | ✅ GPTQ / EXL2 |

> **注：** llama.cpp 和 ExLlamaV2 均不量化激活值，仅在推理时做 weight dequant。W4A4 是目前业界前沿方向，尚无推理框架原生支持（需如 QuaRot 等论文方案）。

### 2.3 KV Cache 量化

| 框架 | INT8 KV | FP8 KV | NVFP4 KV | INT4 KV | 备注 |
|:-----|:-------:|:------:|:--------:|:-------:|:-----|
| vLLM | ✅ | ✅ | ❌ | ✅ (compressed-tensors) | 支持多种 KV 量化方案 |
| TensorRT-LLM | ✅ | ✅ | ✅ | ❌ | Blackwell 上支持 NVFP4 KV |
| SGLang | ❌ (WIP) | ✅ (在线) | ❌ | ❌ | FP8 通过在线量化 |
| llama.cpp | ❌ (GGUF 权重量化足够) | ❌ | ❌ | ❌ | 通过 Q8_0/Q4_K 等整体量化实现节省 |
| ExLlamaV2 | ❌ | ❌ | ❌ | ✅ (Q4 cache) | Q4 cache 模式比 FP8 cache 性能更好 |

## 三、硬件后端支持矩阵

| 框架 | NVIDIA CUDA | AMD ROCm | Intel GPU | Apple Silicon | x86 CPU | ARM CPU | Ascend NPU | WebGPU / Vulkan |
|:-----|:-----------:|:--------:|:---------:|:-------------:|:-------:|:-------:|:----------:|:----------------:|
| vLLM | ✅ | ✅ | ✅ | ✅ (MLX) | ✅ | ✅ | ✅ (社区插件) | ❌ |
| TensorRT-LLM | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |
| SGLang | ✅ | ✅ | ❌ | ❌ | ✅ (Intel Xeon) | ❌ | ✅ (WIP) | ❌ |
| llama.cpp | ✅ (CUDA) | ✅ (HIP) | ✅ (SYCL) | ✅ (Metal) | ✅ (AVX) | ✅ (NEON) | ✅ (CANN) | ✅ (WebGPU/Vulkan) |
| ExLlamaV2 | ✅ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |

### 3.1 vLLM 量化-硬件兼容性详情

（来源：vLLM 官方量化兼容性表，https://docs.vllm.ai/en/latest/features/quantization/）

| 量化方法 | Volta (SM70) | Turing (SM75) | Ampere (SM80) | Ada (SM89) | Hopper (SM90) | AMD GPU | Intel GPU | x86 CPU | ARM CPU |
|:---------|:----:|:----:|:----:|:----:|:----:|:---:|:---:|:---:|:---:|
| AWQ | ❌ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| GPTQ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ❌ |
| Marlin | ❌ | ✅* | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| llm-compressor INT8 W8A8 | ❌ | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ | ✅ | ✅ |
| llm-compressor FP8 W8A8 | ❌ | ❌ | ❌ | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ |
| bitsandbytes | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| GGUF | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |

> *Turing 不支持 Marlin MXFP4

### 3.2 SGLang 量化-平台兼容性详情

（来源：SGLang 量化文档）

| 方法 | NVIDIA GPU | AMD GPU | Ascend NPU | 备注 |
|:-----|:---------:|:-------:|:----------:|:-----|
| fp8 | ✅ | ✅ (Aiter/Triton) | WIP | — |
| mxfp4 | ✅ | ✅ (CDNA3/CDNA4) | WIP | 需 MXFP 硬件支持 |
| blockwise_int8 | ✅ | ✅ | ❌ | Triton 通用 |
| awq | ✅ | ✅ (Triton) | ✅ (CANN) | AMD 无 Marlin kernel |
| gptq | ✅ | ✅ (Triton) | ✅ (CANN) | — |
| compressed-tensors | ✅ | ✅ (Aiter FP8/MoE) | Partial | — |
| quark | ✅ | ✅ (Aiter GEMM) | ❌ | AMD Quark |
| gguf | ✅ (sgl-kernel) | ❌ | ✅ (预解量化) | — |
| modelopt_fp8 | ✅ (SM90+) | ❌ | ❌ | NVIDIA 专用 |
| modelopt_fp4 | ✅ (SM100+) | ❌ | ❌ | Blackwell NVFP4 |
| petit_nvfp4 | ❌ | ✅ (MI250/MI300X+) | ❌ | AMD 上运行 NVFP4 |

## 四、框架详细说明

### 4.1 vLLM

**定位：** 通用型高性能 LLM 推理引擎，社区最活跃，模型支持最广（200+ 架构）。

**量化特色：**
- **插件化架构：** 支持 `@register_quantization_config` 自定义量化方法，可外挂第三方量化方案
- **LLM Compressor：** 推荐的量化工具链，统一了 FP8 W8A8、INT4 W4A16、INT8 W4A8、INT8 W8A8 格式
- **Marlin kernels：** 针对 GPU 高度优化的 GEMM kernel，加速 GPTQ/AWQ/FP8/FP4
- **GGUF 支持：** 可加载 llama.cpp 生态的 GGUF 格式模型
- **量化的 KV Cache：** 支持多种 KV Cache 压缩方案
- **硬件广度：** NVIDIA + AMD + Intel GPU + x86 CPU + ARM CPU，几乎全覆盖

**使用示例：**
```bash
# AWQ
vllm serve TheBloke/Llama-2-7b-Chat-AWQ --quantization auto_awq
# GPTQ
vllm serve TheBloke/Llama-2-7b-Chat-GPTQ --quantization gptq
# FP8
vllm serve neuralmagic/Meta-Llama-3.1-8B-Instruct-FP8 --quantization fp8
```

### 4.2 TensorRT-LLM

**定位：** NVIDIA 官方推理框架，极致性能，深度耦合 NVIDIA 硬件。

**量化特色：**
- **最完整的量化算法支持矩阵**（源码 `QuantAlgo` 枚举定义了 20+ 种量化算法）
- **SmoothQuant 多粒度变体：** 支持 per-channel / per-token / per-tensor 多种组合
- **FP8 Block Scales：** 针对 DeepSeek 模型的 1x128_128x128 block scaling
- **NVFP4 + KV Cache：** Blackwell 架构原生 FP4 支持，含 KV Cache 量化
- **MXFP4/MXFP8：** 支持 Microscale 格式（W4A8_MXFP4_FP8、W4A8_MXFP4_MXFP8 等）
- **ModelOpt 流程：** 与 NVIDIA Model Optimizer 深度集成，提供端到端量化-部署链
- **限制：** 仅支持 NVIDIA GPU；量化须在编译阶段完成（无运行时在线量化）

**量化算法全景：**
```
W8A16, W4A16, W4A16_AWQ, W4A8_AWQ, 
W8A16_GPTQ, W4A16_GPTQ, 
W8A8_SQ (per-channel/per-tensor/per-token 多种组合),
W4A8_QSERVE, FP8 (含 block scales), 
NVFP4, MXFP4, MXFP8, INT8, MIXED_PRECISION
KV Cache: FP8, INT8, NVFP4
```

### 4.3 SGLang

**定位：** 高性能 LLM/VLM 推理引擎，强调低延迟、高吞吐、硬件多样化。

**量化特色：**
- **在线量化：** 运行时动态计算 scale，无需预先量化模型（FP8/INT8/MXFP8）
- **离线量化：** 支持加载预量化模型（AWQ/GPTQ/GGUF/ModelOpt 等），自动解析 HF config
- **多 GEMM 后端可切换：** `--fp8-gemm-backend` 可选 deep_gemm / flashinfer_trtllm / cutlass / triton / aiter
- **AMD 专属量化：** `quark_int4fp8_moe`（AMD only）、`petit_nvfp4`（AMD 上运行 NVFP4 模型）
- **Diffusion 模型量化：** `mxfp8` 用于 Wan2.2 等扩散模型加速
- **平台广度：** NVIDIA + AMD + Intel Xeon CPU + Ascend NPU + Google TPU

**在线量化示例：**
```bash
# FP8 在线量化（无需预量化模型）
python3 -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --quantization fp8
```

### 4.4 llama.cpp

**定位：** 纯 C/C++ 无依赖 LLM 推理库，跨平台之王，本地消费级硬件首选。

**量化特色：**
- **GGUF 原生格式：** 自研量化格式，集成量化和推理于一体
- **最广位宽覆盖：** 1.5 bit 到 8 bit 全覆盖
  - **K-quant 系列：** Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K — 最常用的混合精度量化
  - **I-quant 系列：** IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS — 极限低比特
  - **Legacy：** Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1
  - **Ternary：** TQ1_0, TQ2_0 (1.58-bit BitNet)
  - **FP4：** MXFP4, NVFP4 — Blackwell 原生格式
  - **Q1_0：** 最新 1-bit 量化
- **跨硬件：** CUDA / Metal / Vulkan / SYCL / HIP / OpenCL / WebGPU / CANN — 几乎所有 GPU/加速器
- **CPU 推理：** x86 (AVX/AVX2/AVX512/AMX), ARM (NEON), RISC-V, PowerPC
- **混合推理：** CPU+GPU 混合，模型可超过单 GPU VRAM
- **局限性：** 不做 activation 量化，不做 KV cache 单独量化（权重整体量化已覆盖内存节省）

**量化使用示例：**
```bash
# 将模型量化为 Q4_K_M
llama-quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M

# 运行量化模型
llama-cli -m model-q4_k_m.gguf -p "Hello, world"
```

### 4.5 ExLlamaV2

**定位：** 消费级 NVIDIA GPU 专用高性能推理库，极致推理速度。

**量化特色：**
- **EXL2 格式（核心创新）：**
  - 支持 2, 3, 4, 5, 6, 8 bit 任意目标位宽
  - **混合精度：** 同一模型内不同层可使用不同位宽，自动优化到目标平均 bpw
  - **稀疏量化：** 同一线性层内重要权重列用更多 bit，实现类似稀疏量化的效果
  - 校准驱动：基于校准数据自动测量每层每种量化设置的误差，用组合优化最小化最大误差
- **GPTQ 兼容：** 同时支持标准 4-bit GPTQ 格式
- **Q4 KV Cache：** 对 KV Cache 做 4-bit 量化（比 FP8 cache 更快）
- **性能数据（实测）：**
  - Llama2 7B EXL2 3.0 bpw → 257 t/s (4090)
  - TinyLlama 1.1B EXL2 3.0 bpw → 770 t/s (4090)
  - Llama2 70B EXL2 2.5 bpw → 38 t/s (4090, 24GB VRAM 即可运行！)
- **限制：** 仅支持 NVIDIA CUDA GPU；仓库已归档（开发转向 ExLlamaV3）；不支持 activation 量化

**性能实测（来源：ExLlamaV2 README）：**

| 模型 | 格式 | 大小 | 3090Ti | 4090 |
|:-----|:----|:----|:------|:-----|
| Llama | GPTQ | 7B | 181 t/s | 205 t/s |
| Llama | GPTQ | 13B | 110 t/s | 114 t/s |
| CodeLlama | EXL2 4.0 bpw | 34B | 44 t/s | 50 t/s |
| Llama2 | EXL2 3.0 bpw | 7B | 217 t/s | 257 t/s |
| Llama2 | EXL2 2.5 bpw | 70B | 33 t/s | 38 t/s |

## 五、选型建议

### 按场景推荐

| 场景 | 推荐框架 | 推荐量化方案 | 原因 |
|:-----|:--------|:------------|:-----|
| **云端高吞吐服务** | vLLM / SGLang | FP8 W8A8 / AWQ W4A16 | 社区生态好，模型覆盖广，硬件兼容性强 |
| **NVIDIA 极致性能** | TensorRT-LLM | FP8 / NVFP4 + ModelOpt | 深度硬件优化，Blackwell 原生 FP4 |
| **低延迟在线服务** | SGLang / TensorRT-LLM | FP8 在线量化 / SmoothQuant | 在线量化零预处理，FP8 精度损失小 |
| **本地消费级 GPU** | ExLlamaV2 / llama.cpp | EXL2 4~5 bpw / Q4_K_M | 推理速度最快，显存利用最优 |
| **Apple Silicon / 移动端** | llama.cpp | Q4_K_M / Q4_0 | 唯一完整支持 Metal / NEON |
| **CPU 纯推理** | llama.cpp | Q4_K_M / Q8_0 | 唯一成熟 CPU 方案 |
| **极限低比特 / 研究** | llama.cpp | IQ2_XXS / IQ1_S / TQ | 1.5~2 bit 模型仍可用 |
| **AMD GPU** | SGLang / llama.cpp | FP8 (Aiter) / Q4_K_M (ROCm) | SGLang 对 AMD 支持最好 |

### 按量化方法推荐

| 量化方法 | 最佳框架 | 第二选择 |
|:---------|:--------|:--------|
| FP8 W8A8（精度优先） | TensorRT-LLM | vLLM / SGLang |
| AWQ W4A16（速度优先） | vLLM (Marlin) | SGLang |
| GPTQ W4A16 | vLLM (Marlin) | ExLlamaV2 |
| GGUF（跨平台） | llama.cpp | vLLM (加载) |
| NVFP4（Blackwell） | TensorRT-LLM | SGLang |
| SmoothQuant W8A8 | TensorRT-LLM | vLLM (llm-compressor) |
| KV Cache 量化 | vLLM | TensorRT-LLM |
| 极限低比特 (≤2 bit) | llama.cpp | 无其他选项 |

## 六、趋势与展望

1. **FP4 时代来临：** NVFP4 (Blackwell)、MXFP4 (OCP 标准) 正在成为新一代量化标准，TensorRT-LLM 和 SGLang 率先支持
2. **在线量化普及：** SGLang 展示在线量化可避免预先量化步骤，未来更多框架可能跟进
3. **W4A4 前沿：** 激活值量化仍是难题，QuaRot 等论文方案尚未被推理框架原生集成
4. **统一格式趋势：** GGUF 被 vLLM 和 SGLang 都支持，表明跨框架格式互操作正在发展
5. **AMD 生态崛起：** SGLang 对 ROCm 支持最积极，petit、quark_int4fp8 等 AMD 专属方案出现

## 相关页面

- [[quantization-math-foundations]] — 量化数学基础
- [[awq]] — AWQ 激活感知权重量化
- [[gptq]] — GPTQ 后训练量化
- [[smoothquant]] — SmoothQuant W8A8 量化
- [[llm-int8]] — LLM.int8() 混合精度量化
- [[quantization-paper-candidates]] — 量化论文候选清单
