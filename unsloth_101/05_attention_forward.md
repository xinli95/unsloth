# 05 — 优化后的 Attention Forward Pass（以 Qwen3 为例）

---

## 1. Qwen3 的 Attention：在 Llama 基础上加了 QKNorm

Qwen3 的 Attention 和 Llama 几乎完全相同，唯一的差异是 **QKNorm**：Q 和 K 投影之后、做 RoPE 之前，各做一次 RMSNorm。

```python
# Qwen3 独有的两行（llama.py 里没有）
Q = fast_rms_layernorm(self.q_norm, Q)   # Q 归一化
K = fast_rms_layernorm(self.k_norm, K)   # K 归一化
```

作用：稳定 attention score 的数值范围，防止 Q@K.T 的内积过大导致 softmax 饱和。

因此 Unsloth 为 Qwen3 实现了单独的 `Qwen3Attention_fast_forward`，其他部分（RoPE、KV Cache、backend 选择、输出投影）与 Llama 完全一致。

---

## 2. 核心函数：`LlamaAttention_fast_forward`

文件：[unsloth/models/llama.py:700-796](../unsloth/models/llama.py#L700-L796)

这是 Unsloth 中最重要的函数之一，被所有基于 Llama 架构的模型共用（Qwen3 在此基础上加了 QKNorm）。
原始 HuggingFace 中，`Qwen3Attention`、`Qwen3SdpaAttention`、`Qwen3FlashAttention2` 是三个独立实现，
Unsloth 将它们统一替换为一个函数，在内部动态选择 attention backend。

---

## 2. 完整流程拆解

```python
def LlamaAttention_fast_forward(
    self,
    hidden_states,
    attention_mask=None,
    position_ids=None,
    past_key_value=None,
    position_embeddings=None,
    ...
):
    bsz, q_len, _ = hidden_states.size()
    n_heads    = self.config.num_attention_heads
    n_kv_heads = self.config.num_key_value_heads
    n_groups   = self.num_key_value_groups   # = n_heads / n_kv_heads
    head_dim   = self.head_dim

    # Step 1: Q/K/V 投影（融合 LoRA）
    Q, K, V = self.apply_qkv(self, hidden_states)

    # Step 2: reshape 为多头格式
    Q = Q.view(bsz, q_len, n_heads,    head_dim).transpose(1, 2)
    K = K.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)
    V = V.view(bsz, q_len, n_kv_heads, head_dim).transpose(1, 2)

    # Step 3: RoPE 位置编码
    Q, K = fast_rope_embedding(Q, K, cos, sin, rope_position_ids)

    # Step 4: KV Cache（推理时使用）
    if past_key_value is not None:
        K = torch.cat([past_key_value[0], K], dim=2)
        V = torch.cat([past_key_value[1], V], dim=2)

    # Step 5: 选择 Attention backend
    backend = SDPA if attention_mask is not None else select_attention_backend(use_varlen)
    A = run_attention(config, context, Q, K, V)

    # Step 6: 输出投影（融合 LoRA）
    attn_output = A.reshape(bsz, q_len, n_heads * head_dim)
    attn_output = self.apply_o(self, attn_output)
    return attn_output, None, past_key_value
```

---

## 3. `apply_qkv`：融合 Q/K/V 投影

Q/K/V 投影是三个独立的 `nn.Linear`，标准实现分三次调用。`apply_qkv` 根据 LoRA 是否启用，选择不同实现：

**有 LoRA（训练）**：
```python
def apply_qkv(self, X):
    Q = matmul_lora(X, q_proj.weight, q_proj.weight_quant, q_A, q_B, q_scale)
    K = matmul_lora(X, k_proj.weight, k_proj.weight_quant, k_A, k_B, k_scale)
    V = matmul_lora(X, v_proj.weight, v_proj.weight_quant, v_A, v_B, v_scale)
    return Q, K, V
```

**无 LoRA（推理）**：
```python
def apply_qkv(self, X):
    Q = fast_linear_forward(q_proj, X)
    K = fast_linear_forward(k_proj, X)
    V = fast_linear_forward(v_proj, X)
    return Q, K, V
```

---

## 4. Attention Backend 选择

### 4.1 三种 Backend

| Backend | 触发条件 | 适用场景 |
|---------|---------|---------|
| **SDPA** | `attention_mask is not None` 或强制选择 | 标准训练/推理，最通用 |
| **Flash Attention** | `HAS_FLASH_ATTENTION=True`，无 mask，非打包 | 长序列，A100/H100 |
| **Flash Attention Varlen** | FA 可用 + 序列打包 | 打包训练，最高吞吐 |

```python
use_varlen = seq_info is not None and past_key_value is None
backend = (
    SDPA if attention_mask is not None
    else select_attention_backend(use_varlen)
)
```

### 4.2 Qwen3 的 backend 选择

Qwen3 不需要任何特殊的 backend 限制。`select_attention_backend` 按正常逻辑选择：
- 有 Flash Attention + 无 mask → Flash Attention
- 其他情况 → SDPA

> 对比：Gemma 4 强制禁用 `flex_attention`（`UNSLOTH_ENABLE_FLEX_ATTENTION=0`），因为编译开销导致整体慢 2.7x。Qwen3 没有这个限制。

---

## 5. Grouped Query Attention（GQA）处理

Qwen3 使用 GQA：Q 头数多于 K/V 头数，K/V 头需要复制以匹配 Q 头。

```python
n_groups = n_heads / n_kv_heads   # 每个 KV 头对应多少个 Q 头

# K/V 通过 repeat_kv 扩展
# 在 run_attention 内部处理
```

`AttentionConfig` 传递 GQA 参数：

```python
config = AttentionConfig(
    backend = backend,
    n_kv_heads = n_kv_heads,   # K/V 头数
    n_groups = n_groups,        # Q/KV 头比例
    flash_dense_kwargs = {"causal": True},
)
```

---

## 6. RoPE 优化

### 6.1 扩展 RoPE 缓存

```python
rotary_emb = self.rotary_emb
rotary_emb.extend_rope_embedding(V, seq_len=kv_seq_len)
cos, sin = rotary_emb.get_cached(kv_seq_len, Q.device.index)
```

Unsloth 使用 `GemmaFixedRotaryEmbedding` 替换原始的 `GemmaRotaryEmbedding`，原因：

```python
# transformers 4.38 引入 Static KV Cache，触发 GemmaRotaryEmbedding 的动态重计算
# 问题：每次 forward 都重新计算 cos/sin，浪费算力
# 解决：Unsloth 的 Fixed 版本预计算并缓存，seq_len 不变时直接复用
```

### 6.2 Triton RoPE kernel

```python
Q, K = fast_rope_embedding(Q, K, cos, sin, rope_position_ids)
```

当 `rope_position_ids is None`（无序列打包）时，使用最快的融合 kernel。
当有 `position_ids`（序列打包时）时，使用 `inplace_rope_embedding`，按每个 token 的真实位置查 cos/sin 表。

---

## 7. 训练 vs 推理路径对比

```
训练路径（q_len > 1）：
  hidden_states → apply_qkv (matmul_lora × 3)
               → fast_rope_embedding
               → SDPA / Flash Attention
               → apply_o (matmul_lora × 1)
  ↑ 全程使用 matmul_lora，梯度流经 LoRA A/B

推理路径（q_len = 1，逐 token 生成）：
  hidden_states → apply_qkv (fast_linear_forward × 3，含 GEMV 优化)
               → fast_rope_embedding
               → SDPA（有 KV Cache）
               → apply_o (fast_linear_forward × 1)
               → KV Cache 更新
  ↑ 全程 no_grad，fast_linear_forward 针对 bsz=1, q_len=1 做 GEMV 优化
```

---

## 8. `AttentionConfig` 和 `run_attention`

Unsloth 将 attention 的配置和调用抽象为两个数据类，便于统一处理不同 backend：

```python
config = AttentionConfig(
    backend = backend,        # SDPA / FA / FA_Varlen
    n_kv_heads = n_kv_heads,
    n_groups = n_groups,
    flash_dense_kwargs = {"causal": True},
    flash_varlen_kwargs = {"dropout_p": 0.0, "causal": True},
)

context = AttentionContext(
    bsz = bsz, q_len = q_len, kv_seq_len = kv_seq_len,
    n_heads = n_heads, head_dim = head_dim,
    requires_grad = hidden_states.requires_grad,
    seq_info = seq_info,          # 序列打包信息
    attention_mask = attention_mask,
    causal_mask = causal_mask,
)

A = run_attention(config=config, context=context, Q=Q, K=K, V=V)
# 返回 (bsz, n_heads, q_len, head_dim)
```

这种设计允许在不改变 `LlamaAttention_fast_forward` 主体的情况下，通过修改 `select_attention_backend()` 来切换全局 attention 实现。
