# 01 — Import 顺序 & 模型层替换机制

---

## 1. 为什么 `import unsloth` 必须第一个

文件：[unsloth/__init__.py:24-71](../unsloth/__init__.py#L24-L71)

```python
# unsloth/__init__.py
critical_modules = ["trl", "transformers", "peft"]
already_imported = [mod for mod in critical_modules if mod in sys.modules]

if already_imported:
    warnings.warn(
        f"WARNING: Unsloth should be imported before [{', '.join(already_imported)}] ..."
    )
```

**原因**：Unsloth 的优化方式是**替换模块内部的类和函数**（monkey-patching）。如果 `transformers` 已经被 import，那些类已经被 Python 缓存，后续的替换只会影响新的引用，而模型内部已有的引用不受影响，优化全部失效。

正确做法：

```python
import unsloth          # ✅ 第一个
from transformers import ...
from trl import ...
```

---

## 2. `__init__.py` 还做了什么

除了顺序检查，`__init__.py` 还在模块级别执行了一批"预修复"：

```python
from .import_fixes import (
    fix_message_factory_issue,
    check_fbgemm_gpu_version,
    disable_broken_causal_conv1d,
    disable_broken_vllm,
    configure_amdgpu_asic_id_table_path,
    torchvision_compatibility_check,
    fix_diffusers_warnings,
    fix_huggingface_hub,
)
```

这些函数在 import 阶段立即执行，修复已知的第三方库兼容问题（ROCm 路径、vLLM 冲突、causal-conv1d 破损版本等）。

---

## 3. 模型层替换机制（Patching）

### 3.1 Pre-patch：替换前向函数

Unsloth 对每个支持的模型架构实现了 `pre_patch()` 静态方法。以 **Qwen3** 为例：

文件：[unsloth/models/qwen3.py:415-448](../unsloth/models/qwen3.py#L415-L448)

```python
class FastQwen3Model(FastLlamaModel):   # 继承自 FastLlamaModel
    @staticmethod
    def pre_patch():
        # Qwen3 专属 Attention forward（含 QKNorm）
        Qwen3Attention.forward       = Qwen3Attention_fast_forward
        Qwen3SdpaAttention.forward   = Qwen3Attention_fast_forward
        Qwen3FlashAttention2.forward = Qwen3Attention_fast_forward

        # 以下全部复用 Llama 的实现，Qwen3 和 Llama 在这几层没有区别
        Qwen3DecoderLayer.forward    = LlamaDecoderLayer_fast_forward
        Qwen3Model.forward           = LlamaModel_fast_forward
        Qwen3ForCausalLM.forward     = CausalLM_fast_forward(
            _LlamaModel_fast_forward_inference(Qwen3Attention_fast_forward_inference)
        )

        # 替换 RotaryEmbedding 为 Unsloth 的缓存版本（避免每次 forward 重新计算）
        transformers.models.qwen3.modeling_qwen3.Qwen3RotaryEmbedding = LlamaRotaryEmbedding
```

关键点：
- `pre_patch()` 在**模型实例化之前**执行，替换的是 **Python 类上的方法**，所有后续创建的实例自动使用新方法
- 三种 Attention 变体（eager / SDPA / FlashAttention2）都指向同一个函数，Unsloth 在函数内部动态选择 backend
- **只有 Qwen3 独有的 Attention 自己实现，其余层全部复用 `llama.py`** —— 这是 Unsloth 的核心设计原则

### 3.2 Post-patch：dtype 修正

`post_patch()` 由 `FastLlamaModel` 统一处理（Qwen3 继承，无需覆盖）：

```python
# llama.py:2733-2738
@staticmethod
def post_patch(model, tokenizer, correct_dtype=None):
    model, tokenizer = patch_model_and_tokenizer(
        model, tokenizer, downcast_rope=True, correct_dtype=correct_dtype
    )
    return model, tokenizer
```

`post_patch()` 只做一件事：调用 `patch_model_and_tokenizer`（来自 `unsloth_zoo`），负责 dtype 修正和 tokenizer fix。**它不冻结参数**。

### 3.3 参数冻结实际在哪里

参数冻结发生在 `get_peft_model()` 内部，[llama.py:3288](../unsloth/models/llama.py#L3288)：

```python
# get_peft_model() 内部
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=use_gradient_checkpointing,
    use_reentrant=True,
)
# 内部调用 prepare_model_for_training(full_finetuning=False, ...)
# full_finetuning=False → 冻结所有非 LoRA 参数
```

PEFT 注入 LoRA A/B 之后，`prepare_model_for_kbit_training` 确保只有 LoRA 参数的 `requires_grad=True`，主权重全部冻结。

---

## 4. Patching 机制总结（Qwen3 标准路径）

```
import unsloth
    │
    ├─ 执行 import_fixes（ROCm/vLLM/diffusers 兼容修复）
    │
FastLanguageModel.from_pretrained("Qwen3-8B")
    │
    ├─ 识别 model_type = "qwen3" → 路由到 FastQwen3Model
    │
    ├─ pre_patch()
    │   ├─ Qwen3Attention.forward    = Qwen3Attention_fast_forward    ← 自定义（含 QKNorm）
    │   ├─ Qwen3DecoderLayer.forward = LlamaDecoderLayer_fast_forward ← 复用
    │   └─ Qwen3Model.forward        = LlamaModel_fast_forward        ← 复用
    │
    ├─ AutoModelForCausalLM.from_pretrained（实例化，已使用 Unsloth forward）
    │
    ├─ post_patch()
    │   └─ patch_model_and_tokenizer()   ← dtype 修正 + tokenizer fix
    │
get_peft_model()
    │
    ├─ prepare_model_for_kbit_training()
    │   └─ 冻结所有非 LoRA 参数（requires_grad=False）← 参数冻结在这里！
    │
    ├─ PEFT LoRA 注入（直接注入，Qwen3 全是标准 nn.Linear，无需特殊处理）
    │
    └─ 替换 MLP/QKV/O forward 为 apply_lora_mlp 等融合版本
```
