# 06 — 完整训练配置 & 显存优化

---

## 1. 端到端训练脚本（Qwen3）

```python
import unsloth  # 必须第一个！

from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# ─── Step 1: 加载模型 ─────────────────────────────────────────────
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Qwen3-8B",
    max_seq_length = 4096,
    dtype = None,          # 自动选择 bfloat16
    load_in_4bit = True,   # QLoRA，8B 模型约 4GB 显存
)

# ─── Step 2: 注入 LoRA ────────────────────────────────────────────
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = 16,
    lora_dropout = 0,                          # 必须为 0（融合 kernel 不支持 dropout）
    bias = "none",
    use_gradient_checkpointing = "unsloth",    # Unsloth 定制 GC
    random_state = 3407,
)

# ─── Step 3: 数据集 ───────────────────────────────────────────────
dataset = load_dataset("your_dataset")

# ─── Step 4: 训练 ─────────────────────────────────────────────────
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset["train"],
    args = SFTConfig(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,       # 等效 batch_size = 8
        warmup_steps = 5,
        num_train_epochs = 1,
        learning_rate = 2e-4,
        fp16 = not is_bfloat16_supported(),    # A100+ 用 bf16
        bf16 = is_bfloat16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",                  # 8-bit Adam，节省显存
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        output_dir = "outputs",
    ),
)
trainer.train()
```

---

## 2. Gradient Checkpointing

### 2.1 标准 vs Unsloth 的差异

标准 gradient checkpointing（`use_reentrant=True`）：
- 前向时不保存中间激活
- 反向时重新执行前向计算（"重计算"）
- 节省显存：O(1) 而非 O(n_layers)
- 代价：计算量增加约 33%

Unsloth 的定制策略（`use_gradient_checkpointing="unsloth"`）：

```python
# unsloth/models/_utils.py
def apply_unsloth_gradient_checkpointing(model, use_gradient_checkpointing):
    if use_gradient_checkpointing == "unsloth":
        # 只对中间层做 checkpointing，embedding 和最后几层不做
        # 保留更多梯度信息，减少重计算开销
        ...
```

部分模型（如 Gemma4、Gemma3N）会强制使用 reentrant 模式，因为其计算图中存在 non-reentrant GC 无法正确处理的依赖。Qwen3 使用默认策略。

### 2.2 三种 GC 配置的显存对比（12B 模型，seq_len=4096）

| 配置 | 显存占用 | 速度 |
|------|---------|------|
| 无 GC | ~80GB | 最快 |
| 标准 GC | ~30GB | 慢 ~33% |
| `"unsloth"` GC | ~20GB | 慢 ~20%（更聪明的重计算策略） |

---

## 3. 显存估算

### 3.1 显存是什么

显存（VRAM）是 GPU 专属的内存，和 CPU 使用的内存（RAM）物理隔离。GPU 只能操作显存里的数据。
"OOM（Out of Memory）"指的是显存不够，而不是系统内存不够。

```
CPU ←→ 内存（RAM）    ~100 GB/s 带宽，容量大（32-512 GB）
GPU ←→ 显存（VRAM）   ~2000 GB/s 带宽，容量小（8-80 GB）
```

### 3.2 训练时显存里装的是什么

```
总显存 = 模型权重 + 激活值 + 梯度 + 优化器状态

模型权重（QLoRA 4-bit）：
  12B 参数 × 0.5 byte/参数（4-bit NF4）= 6 GB
  对比全精度：12B × 2 byte（bf16）= 24 GB  ← QLoRA 节省 4x

LoRA 参数（bf16）：
  23.8M × 2 byte = 47 MB（可忽略）

激活值（seq_len=4096, batch=2）：
  约 2-4 GB（取决于 GC 策略）
  ← Triton kernel 融合减少了中间激活的临时显存
  ← Gradient checkpointing 进一步减少保存的激活量

梯度（只有 LoRA A/B，bf16）：
  23.8M × 2 byte × 2 = 95 MB（可忽略）
  ← 主权重 requires_grad=False，无梯度

AdamW 8-bit 优化器状态：
  23.8M × 1 byte × 2 = 47 MB（可忽略）

总计（大约）：
  6 GB（权重）+ 3 GB（激活）+ 0.5 GB（其他） ≈ 9.5 GB
```

因此 Qwen3 8B + 4-bit QLoRA + Unsloth GC 可在约 **6-8 GB 显存**的 GPU 上训练。

### 3.2 显存不够时的调整

```python
# 减小 batch_size + 增大 gradient_accumulation
per_device_train_batch_size = 1
gradient_accumulation_steps = 8   # 等效 batch=8

# 减小 max_seq_length
max_seq_length = 2048   # 从 4096 降到 2048，激活值减半

# 减小 r
r = 8   # 从 r=16 降到 r=8，LoRA 参数减半

# 减少 target_modules
target_modules = ["q_proj", "v_proj"]  # 只训练 Q/V，跳过 K/O/MLP
```

---

## 4. 优化器选择

| 优化器 | 显存 | 速度 | 适用场景 |
|--------|------|------|---------|
| `adamw_torch` | 高（fp32 状态） | 快 | 显存充足 |
| `adamw_8bit` | 低（8-bit 状态） | 略慢 | **推荐，显存紧张** |
| `adamw_bnb_8bit` | 低 | 略慢 | bitsandbytes 实现 |
| `sgd` | 最低 | 快 | 简单任务，精度要求低 |
| `paged_adamw_8bit` | 最低（支持 CPU offload） | 慢 | 超大模型 |

---

## 5. 序列打包（Sequence Packing）

序列打包将多条短样本拼接成一条长序列，消除 padding，提升 GPU 利用率：

```
标准（有 padding）：
  [token token token PAD PAD PAD]  ← GPU 算力浪费在 PAD 上

打包（无 padding）：
  [token token token | token token | token token token token]
                    ↑               ↑
               样本边界（通过 attention mask 区分）
```

```python
trainer = SFTTrainer(
    ...
    args = SFTConfig(
        packing = True,   # 启用序列打包
        ...
    )
)
```

打包训练时，Unsloth 使用 Flash Attention Varlen backend（`use_varlen=True`），通过 `seq_info` 传递每条样本的 `cu_seqlens`（cumulative sequence lengths），让 Flash Attention 知道哪些 token 属于同一个样本，保证 causal mask 不跨样本泄露。

---

## 6. 保存与导出

### 6.1 保存 LoRA Adapter

```python
model.save_pretrained("qwen3_lora_adapter")
tokenizer.save_pretrained("qwen3_lora_adapter")
# 只保存 LoRA A/B 矩阵（几十 MB），不保存完整模型
```

### 6.2 合并并保存完整模型（16-bit）

```python
model.save_pretrained_merged(
    "qwen3_merged_16bit",
    tokenizer,
    save_method = "merged_16bit",   # 合并 LoRA 到主权重
)
```

### 6.3 导出 GGUF（llama.cpp 推理）

```python
model.save_pretrained_gguf(
    "qwen3_gguf",
    tokenizer,
    quantization_method = "q4_k_m",  # GGUF 量化格式
)
```

---

## 7. 常见问题排查

### OOM（显存不足）

```
RuntimeError: CUDA out of memory
```

排查顺序：
1. 降低 `per_device_train_batch_size`
2. 降低 `max_seq_length`
3. 确认 `use_gradient_checkpointing="unsloth"` 已开启
4. 降低 `r`（LoRA rank）
5. 减少 `target_modules`

### NaN 损失

```
loss = nan
```

可能原因：
- 学习率过高（尝试从 `2e-4` 降到 `5e-5`）
- 数据集中有空样本或特殊 token
- `import unsloth` 不在第一行，导致 patch 未生效

### 训练速度慢

检查 Triton kernel 是否生效：
```python
import os
print(os.environ.get("UNSLOTH_IS_PRESENT"))   # 应为 "1"
```

若在 macOS 上运行（无 CUDA），Triton kernel 不可用，训练速度接近原生 HF。

---

## 8. 关键超参数参考（Qwen3 8B）

```yaml
# 推荐起始配置
model:
  load_in_4bit: true
  max_seq_length: 2048

lora:
  r: 16
  alpha: 16
  dropout: 0.0
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]

training:
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 4
  learning_rate: 2.0e-4
  num_train_epochs: 3
  warmup_ratio: 0.03
  lr_scheduler_type: cosine
  optim: adamw_8bit
  bf16: true
  gradient_checkpointing: unsloth
```
