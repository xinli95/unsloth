# Unsloth 101 — Overview

> 以 **Qwen3** 为贯穿全篇的示例模型。Qwen3 是 Unsloth 的"标准路径"，结构清晰，适合入门理解。

---

## 一、Unsloth 是什么

Unsloth 是一个专为大语言模型（LLM）微调加速而设计的库，主要解决两个问题：

1. **慢**：HuggingFace 原生 LoRA 训练存在大量重复 kernel 调用和不必要的显存搬运
2. **OOM**：4-bit 量化 + LoRA（QLoRA）在标准实现下依然存在显存浪费

Unsloth 的做法是：**不改变用户的训练脚本，而是在模型加载时替换关键路径上的实现**。

---

## 二、核心技术栈

```
用户脚本
   ↓
FastLanguageModel.from_pretrained()   ← 统一入口，自动识别模型架构
   ↓
模型层替换（Patching）                ← 在 PyTorch 类上直接替换 .forward
   ↓
get_peft_model()                      ← 注入 LoRA，冻结非 LoRA 参数
   ↓
训练（SFTTrainer / TRL）
   ↓  ↑（forward / backward）
Triton 自定义 Kernel                  ← RMSNorm / RoPE / LoRA_MLP 融合
```

---

## 三、相比原生实现快在哪里

### 核心原理：显存带宽是瓶颈

GPU 的计算速度远快于读写显存的速度。PyTorch eager 模式下每个 op 都是一次独立的显存读写，
Unsloth 通过 Triton 将多个 op **融合进一个 kernel**，数据在 GPU 寄存器中流转，大幅减少显存读写次数。

| 技术点 | 原生 HF + PEFT | Unsloth |
|--------|---------------|---------|
| RMSNorm | 5 次 kernel（5 次显存读写） | Triton fused：1 次 kernel |
| RoPE | 3-4 次 kernel | Triton fused：1 次 kernel（支持 in-place） |
| LoRA 前向 | `W@x` + `(B@A)@x`（两次 kernel） | `matmul_lora` 一次融合 |
| LoRA MLP 反向 | autograd 自动求导（gate/up/down 分开） | `LoRA_MLP` 自定义 backward（三路合并） |
| 4-bit 反量化 | 每次前向单独反量化 | 与 matmul 融合，全局 buffer 复用 |
| Attention 核心 | 各自 eager 实现 | 直接用 Flash Attention / SDPA（不重复造轮子） |
| Gradient checkpointing | HF 默认实现 | 定制 reentrant 策略，按模型自动选择 |

---

## 四、Qwen3 为什么是理解 Unsloth 的好入口

Unsloth 支持多种模型架构，每种架构有自己的实现文件。但所有模型都遵循同一套模式，
而 Qwen3 是这套模式最干净的体现：

```
Qwen3（标准路径）：
  ✅ 专属 FastQwen3Model，结构清晰
  ✅ pre_patch 极简：只覆盖有差异的部分（QKNorm），其余全复用 Llama
  ✅ LoRA 注入无需特殊处理（标准 nn.Linear）
  ✅ 无特殊环境变量或 workaround
```

对比 Gemma4（特殊路径）：

```
Gemma4（复杂路径，不适合入门）：
  ❌ 没有专属 FastGemma4Model，走通用 FastBaseModel
  ❌ ClippableLinear 需要 monkey-patch PEFT 内部方法
  ❌ 禁用 FlexAttention（编译开销 2.7x）
  ❌ 强制 float32 LayerNorm（数值稳定性问题）
```

**核心规律**：Unsloth 里所有模型都尽量复用 `llama.py` 里的函数，只覆盖有差异的部分。
Qwen3 只有一个差异（QKNorm），是理解这个规律的最佳例子。

---

## 五、Tutorial 目录

| 文件 | 内容 |
|------|------|
| [01_import_and_patching.md](01_import_and_patching.md) | Import 顺序的重要性 & 模型层替换机制（以 Qwen3 为例） |
| [02_model_loading_qwen3.md](02_model_loading_qwen3.md) | 模型加载流程、路由逻辑、bitsandbytes/torchao/Unsloth 分工、为什么必须反量化 |
| [03_lora_and_qlora.md](03_lora_and_qlora.md) | LoRA vs QLoRA 区别、梯度数学、`matmul_lora`、`LoRA_MLP` 自定义 backward |
| [04_triton_kernels.md](04_triton_kernels.md) | 显存与带宽瓶颈、Triton 是什么、kernel 融合原理、RMSNorm/RoPE kernel 详解 |
| [05_attention_forward.md](05_attention_forward.md) | Qwen3 Attention forward（含 QKNorm），SDPA vs FlexAttention |
| [06_training_pipeline.md](06_training_pipeline.md) | 完整训练配置、gradient checkpointing、显存估算 |
| [07_precision_formats.md](07_precision_formats.md) | FP32/BF16/FP16/INT8/FP8/NF4 精度格式对比，含数值示例 |

---

## 六、快速上手（Qwen3 示例）

```python
import unsloth  # 必须在 transformers 之前！

from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen3-8B",
    max_seq_length = 4096,
    dtype = None,        # 自动选择 bfloat16
    load_in_4bit = True, # QLoRA，8B 模型约 4GB 显存
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
)
```

---

## 七、仓库关键文件索引

```
unsloth/
├── __init__.py                   # import 顺序检查、全局 fix
├── models/
│   ├── loader.py                 # FastLanguageModel 主入口，路由逻辑
│   ├── llama.py                  # FastLlamaModel + 所有核心 fast_forward 函数（基础）
│   ├── qwen3.py                  # FastQwen3Model（继承 Llama，只加了 QKNorm）← 推荐阅读
│   ├── qwen2.py                  # FastQwen2Model
│   ├── gemma.py                  # FastGemmaModel（Gemma 1）
│   ├── gemma2.py                 # FastGemma2Model（Gemma 2）
│   └── vision.py                 # FastBaseModel（通用路径，Gemma4 等走这里）
└── kernels/                      # 按操作类型组织，不是按 layer 组织
    ├── utils.py                  # matmul_lora（所有线性层共用，最核心）
    ├── rms_layernorm.py          # Triton RMSNorm（Qwen3 QKNorm 也用这里）
    ├── rope_embedding.py         # Triton RoPE
    ├── fast_lora.py              # LoRA_MLP 自定义 autograd（MLP backward 三路合并）
    ├── swiglu.py / geglu.py      # MLP 激活函数（Qwen3/Llama 用 SwiGLU）
    ├── cross_entropy_loss.py     # 融合 cross entropy
    └── fp8.py                    # FP8 量化线性层
    # ❌ Attention 核心计算不在这里——直接用 Flash Attention / SDPA
```
