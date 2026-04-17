# 02 — 模型加载流程（以 Qwen3 为例）

---

## 1. 入口：`FastLanguageModel.from_pretrained`

文件：[unsloth/models/loader.py](../unsloth/models/loader.py)

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen3-8B",
    max_seq_length = 4096,
    dtype = None,         # 自动推断（通常是 bfloat16）
    load_in_4bit = True,  # QLoRA 模式
)
```

---

## 2. 加载流程全景

```
FastLanguageModel.from_pretrained("unsloth/Qwen3-8B")
    │
    ├─ 1. 读取 config.json
    │      └─ model_type = "qwen3"
    │
    ├─ 2. 版本检查：transformers >= 4.50.3
    │
    ├─ 3. 路由 → FastQwen3Model
    │
    ├─ 4. FastQwen3Model.pre_patch()
    │      └─ 替换模型类的 forward 方法（加载前执行）
    │
    ├─ 5. AutoModelForCausalLM.from_pretrained()
    │      └─ load_in_4bit → bitsandbytes NF4 量化
    │
    ├─ 6. FastLlamaModel.post_patch()
    │      └─ patch_model_and_tokenizer()：dtype 修正 + tokenizer fix
    │
    └─ 7. get_peft_model() → prepare_model_for_kbit_training()
           └─ 冻结所有非 LoRA 参数（requires_grad=False）← 参数冻结在这里
```

---

## 3. 模型路由：每种架构对应一个专属类

```python
if   "qwen3_moe" in model_types_all: → FastQwen3MoeModel
elif "qwen3"     in model_types_all: → FastQwen3Model      ← Qwen3 走这里
elif "qwen2"     in model_types_all: → FastQwen2Model
elif "llama"     in model_types_all: → FastLlamaModel
elif "gemma2"    in model_types_all: → FastGemma2Model
elif "gemma"     in model_types_all: → FastGemmaModel
elif "gemma4"    in model_types_all: → FastBaseModel        ← Gemma4 没有专属类（特殊）
...
```

Qwen3 有专属的 `FastQwen3Model`，走的是"标准路径"——结构清晰，没有特殊处理。

---

## 4. `FastQwen3Model.pre_patch()`

文件：[unsloth/models/qwen3.py:415-448](../unsloth/models/qwen3.py#L415-L448)

```python
class FastQwen3Model(FastLlamaModel):   # 继承自 FastLlamaModel
    @staticmethod
    def pre_patch():
        # Attention：用 Qwen3 专属版本（因为有 QKNorm）
        Qwen3Attention.forward       = Qwen3Attention_fast_forward
        Qwen3SdpaAttention.forward   = Qwen3Attention_fast_forward
        Qwen3FlashAttention2.forward = Qwen3Attention_fast_forward

        # DecoderLayer / Model / CausalLM：直接复用 Llama 的实现
        Qwen3DecoderLayer.forward    = LlamaDecoderLayer_fast_forward  # ← 复用
        Qwen3Model.forward           = LlamaModel_fast_forward         # ← 复用
        Qwen3ForCausalLM.forward     = CausalLM_fast_forward(...)      # ← 复用

        # 替换 RotaryEmbedding 为 Unsloth 的缓存版本
        transformers.models.qwen3.modeling_qwen3.Qwen3RotaryEmbedding = LlamaRotaryEmbedding
```

核心规律：**只有 Qwen3 独有的部分自己写，其余全部复用 Llama 的代码**。

Qwen3 和 Llama 的唯一区别是 **QKNorm**（Q 和 K 投影后各做一次 RMSNorm），所以只有 Attention forward 需要单独实现，DecoderLayer 往上全部相同。

---

## 5. 四种量化加载模式

> 各精度格式的详细说明见 [07_precision_formats.md](07_precision_formats.md)。

| 参数 | 量化方式 | 显存（Qwen3-8B） | 训练时需反量化 | 适用场景 |
|------|---------|----------------|--------------|---------|
| `load_in_4bit=True` | bitsandbytes NF4 | ~4 GB | ✅（无硬件支持） | 大多数 GPU（≥ 8GB） |
| `load_in_8bit=True` | bitsandbytes INT8 | ~8 GB | ❌ A100+ 原生 | 精度要求较高 |
| `load_in_fp8=True` | torchao FP8 | ~8 GB | ❌ H100+ 原生 | 高吞吐推理/训练 |
| 默认（全部 False） | bfloat16 | ~16 GB | ❌ | 全量微调 |

---

## 6. bitsandbytes / torchao / Unsloth 的分工

HuggingFace 原生就支持 bitsandbytes，Unsloth 额外做了什么？

```python
# HuggingFace 原生（不用 Unsloth）也能这样加载量化模型：
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", ...)
)
# 加载结果和 Unsloth 的 load_in_4bit=True 完全相同
```

三者的分工：

```
模型加载阶段（只执行一次）：
  bitsandbytes  ← 把权重压缩成 NF4，把 nn.Linear 换成 Linear4bit，保存 quant_state
  torchao       ← FP8 量化（load_in_fp8）
  Unsloth       ← 整理参数传给 AutoModel，自己不做量化

训练中 forward（每层每步都发生，热路径）：
  bitsandbytes  ← 提供底层 C kernel（cdequantize_blockwise_bf16_nf4）
  Unsloth       ← fast_dequantize：全局 buffer 避免 malloc + 直接调 C kernel 绕过 Python 包装层
               ← matmul_lora：反量化 + 矩阵乘 + LoRA 三步融合，不产生额外中间张量
               ← LoRA_MLP backward：三路梯度合并，减少反量化总调用次数
```

---

## 7. 为什么 4-bit 必须反量化，而 INT8 / FP8 不用

GPU 的矩阵乘法单元（Tensor Core）支持的最低精度：

```
A100：FP32 / BF16 / FP16 / INT8 ✅    INT4 / NF4 ❌
H100：FP32 / BF16 / FP16 / INT8 / FP8 ✅    INT4 / NF4 ❌
```

NF4 是**存储格式**，不是计算格式。GPU 没有 4-bit 矩阵乘的硬件电路，每次 forward 必须先反量化到 bf16 才能计算。

```
NF4（4-bit） → 只能省显存，计算时必须反量化到 bf16
INT8         → A100+ 有硬件，直接 INT8 矩阵乘，不需要反量化
FP8          → H100+ 有硬件，直接 FP8 矩阵乘，不需要反量化
```

类比：把书压缩成 zip 存硬盘省空间，但要读必须先解压。NF4 = zip 格式，反量化 = 解压，bf16 计算 = 读内容。

---

## 8. `get_peft_model` 参数说明

```python
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",   # Attention 投影
        "gate_proj", "up_proj", "down_proj",        # MLP 投影
    ],
    lora_alpha = 16,
    lora_dropout = 0,    # 必须为 0（融合 kernel 不支持 dropout）
    bias = "none",
    use_gradient_checkpointing = "unsloth",
)
```

Qwen3 的 LoRA 注入没有任何特殊处理——所有目标模块都是标准 `nn.Linear`，PEFT 直接注入，无需额外 patch。

> 对比：Gemma4 的 `Gemma4ClippableLinear` 包装了 `nn.Linear`，PEFT 看不到内层，需要 monkey-patch `LoraModel._create_and_replace` 才能注入。Qwen3 没有这个问题。
