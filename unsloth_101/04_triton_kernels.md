# 04 — Triton 自定义 Kernel

---

## 1. 前置概念：显存与 GPU 计算瓶颈

### 显存是什么

显存（VRAM，Video RAM）是 **GPU 专属的内存**，与 CPU 使用的内存（RAM）物理隔离：

```
CPU ←→ 内存（RAM）    ~100 GB/s 带宽
GPU ←→ 显存（VRAM）   ~2000 GB/s 带宽（A100 HBM2e）
```

GPU 只能直接操作显存里的数据。训练时显存里装的东西：

```
显存（以 Qwen3 8B + QLoRA 为例）
├── 模型权重（4-bit）     12B × 0.5 byte ≈  6 GB
├── 激活值               前向传播中间结果  ~3-8 GB
├── LoRA 梯度（bf16）    仅 A/B 矩阵      ~47 MB
└── 优化器状态（8-bit）  Adam m/v         ~47 MB
```

### 为什么 GPU 计算是"显存带宽受限"的

GPU 有成千上万个并行计算核心（A100 有 6912 个），计算速度极快，但**喂数据的速度跟不上**。
每次做一个 PyTorch op，都要从显存读数据、计算、再写回显存。如果操作本身很简单（如取平方、求均值），
真正的瓶颈是读写显存的时间，而不是计算本身——这叫 **memory-bound（带宽受限）**。

---

## 2. Triton 是什么

Triton 是一个**用 Python 风格写 GPU kernel 的编程语言/编译器**。它让你跳过 CUDA C++，直接控制 GPU 上的并行计算逻辑，并且能做 PyTorch 内置 op 做不到的事：**把多个操作融合进一个 kernel**。

GPU 计算的层次：

```
你的 PyTorch 代码
    ↓
PyTorch 内置 op（调用 cuBLAS、cuDNN 等库）
    ↓  ← Triton kernel 插在这一层
CUDA kernel（GPU 函数，直接在 GPU 核心上执行）
    ↓
GPU 硬件（读写显存，在寄存器/shared memory 中计算）
```

---

## 3. 为什么用 Triton：Kernel 融合

PyTorch 的 eager 模式下，每个操作都是一次独立的 CUDA kernel 调用：

```
RMSNorm 标准实现：
  x²        → kernel 1：从显存读 x，写回 x²
  mean       → kernel 2：读 x²，写回 mean
  rsqrt      → kernel 3：读 mean，写回 rsqrt
  x * rsqrt  → kernel 4：读 x + rsqrt，写回结果
  * weight   → kernel 5：读结果 + weight，写回输出
  共 5 次 kernel launch，5 次显存读写
```

**类比**：像厨师做菜，每一步都把食材放回冰箱，下一步再拿出来——跑 5 趟冰箱。

Triton 允许将这些步骤**融合成一个 kernel**，数据在寄存器和 shared memory 中流转，只读一次显存、写一次显存：

```
Triton fused RMSNorm：
  一次读入 x 和 weight → 在寄存器里完成所有计算 → 一次写出输出
  1 次 kernel launch，1 次显存读写
```

**类比**：食材拿到手里，一气呵成完成所有步骤，最后才放回盘子。

---

## 2. RMSNorm Triton Kernel

文件：[unsloth/kernels/rms_layernorm.py](../unsloth/kernels/rms_layernorm.py)

### 2.1 标准 RMSNorm kernel（非 Gemma）

```python
@triton.jit
def _rms_layernorm_forward(
    Y, Y_row_stride,      # 输出
    X, X_row_stride,      # 输入
    W, W_row_stride,      # 权重
    r, r_row_stride,      # 保存 inv_var 供 backward 用
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)    # 每个 program 处理一行（一个 token）
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # 读入数据
    X_row = tl.load(X + row_idx * X_row_stride + col_offsets,
                    mask=mask, other=0).to(tl.float32)
    W_row = tl.load(W + col_offsets, mask=mask, other=0)

    # 计算 RMS：E[x²]
    row_var = tl.sum(X_row * X_row, axis=0) / n_cols
    inv_var = tl.math.rsqrt(row_var + eps)

    # 保存 inv_var 供 backward 使用（避免重新计算）
    tl.store(r + row_idx * r_row_stride, inv_var)

    # 归一化 + 缩放
    normed = X_row * inv_var
    normed = normed.to(W_row.dtype)   # 精度转换与 HF 实现完全对齐
    output = normed * W_row
    tl.store(Y + row_idx * Y_row_stride + col_offsets, output, mask=mask)
```

关键设计：
- `tl.program_id(0)` 对应 batch * seq_len 的展平维度，每个 Triton program 处理一个 token 的 hidden_dim
- 输入 `X_row` 强制转为 `float32` 做方差计算，然后转回 `W_row.dtype`，精确对齐 HF 实现
- `inv_var` 存入 `r` tensor，backward 时直接读取，不需要重新计算平方根

### 2.2 Gemma 专用 RMSNorm kernel

文件：[unsloth/kernels/rms_layernorm.py:124-159](../unsloth/kernels/rms_layernorm.py#L124-L159)

```python
@triton.jit
def _gemma_rms_layernorm_forward(
    ...  # 参数相同
):
    # Gemma 特殊：全程 float32（包括权重 W）
    X_row = tl.load(...).to(tl.float32)
    W_row = tl.load(...).to(tl.float32)   # ← 区别：W 也转 float32

    row_var = tl.sum(X_row * X_row, axis=0) / n_cols
    inv_var = tl.math.rsqrt(row_var + eps)
    tl.store(r, inv_var)

    normed = X_row * inv_var
    output = normed * (W_row + 1.0)    # ← 区别：Gemma 的 (1 + weight) 公式

    tl.store(Y + ..., output, mask=mask)
```

两处关键差异：
1. `W_row` 也转为 float32（标准版只有 `X_row` 转 float32）
2. `output = normed * (W_row + 1.0)` 而非 `normed * W_row`

这对应 Gemma 的原始实现：
```python
# Gemma 官方代码
return x * (1 + self.weight)
# 等价于：weight 初始化为 0，输出等于原始 x
```

### 2.3 Backward Kernel（前向/反向共用）

```python
def _rms_layernorm_backward(..., GEMMA: tl.constexpr):
    # Gemma 模式：需要单独的 dX buffer（因为公式不同）
    if GEMMA:
        dX += row_idx * dY_row_stride  # 独立 dX
    else:
        dX = dY                        # 可以 in-place 写回 dY

    # 反向传播公式
    normed = X_row * inv_var
    if GEMMA:
        dY_W = dY_row * (W_row + 1.0)  # Gemma：dL/dx * (1 + w)
    else:
        dY_W = dY_row * W_row          # 标准：dL/dx * w

    rowsum_dY_normed = tl.sum(dY_W * normed, axis=0)
    output = inv_var / n_cols * (n_cols * dY_W - normed * rowsum_dY_normed)
    tl.store(dX + ..., output, mask=mask)
```

通过 `GEMMA` 编译时常量（`tl.constexpr`），一个 kernel 可以处理两种情况，Triton 编译时会生成两个独立的 GPU 函数，运行时无条件分支开销。

---

## 3. Python 层封装：`Fast_RMS_Layernorm`

文件：[unsloth/kernels/rms_layernorm.py:162-234](../unsloth/kernels/rms_layernorm.py#L162-L234)

```python
class Fast_RMS_Layernorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W, eps, gemma=False):
        shape = X.shape
        X = X.reshape(-1, X.shape[-1])   # 展平为 2D
        n_rows, n_cols = X.shape
        BLOCK_SIZE, num_warps = calculate_settings(n_cols)   # 自动调优

        Y = torch.empty_like(X)
        r = torch.empty(n_rows, dtype=torch.float32)   # 保存 inv_var

        # 根据 gemma 标志选择 kernel
        fx = _gemma_rms_layernorm_forward if gemma else _rms_layernorm_forward
        fx[(n_rows,)](Y, ..., X, ..., W, ..., r, ...,
                      n_cols, eps, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps)

        ctx.save_for_backward(X, W, r)
        ctx.GEMMA = gemma
        return Y.view(*shape)

    @staticmethod
    def backward(ctx, dY):
        X, W, r = ctx.saved_tensors
        dX = torch.empty_like(dY) if ctx.GEMMA else dY   # Gemma 需要独立 buffer

        _rms_layernorm_backward[(n_rows,)](dY, ..., dX, ..., X, ..., W, ..., r, ...,
                                           n_cols, ctx.eps, GEMMA=ctx.GEMMA, ...)
        return dX, None, None, None   # 只有 dX，W/eps/gemma 无梯度
```

`calculate_settings(n_cols)` 根据 `n_cols` 自动选择最优的 `BLOCK_SIZE`（32 的倍数，不超过 GPU shared memory 限制）和 `num_warps`（控制并行度）。

---

## 4. RoPE Embedding Kernel

文件：[unsloth/kernels/rope_embedding.py](../unsloth/kernels/rope_embedding.py)

Rotary Position Embedding（RoPE）对 Q 和 K 进行旋转变换：

```
q_out[..., 0::2] = q[..., 0::2] * cos - q[..., 1::2] * sin
q_out[..., 1::2] = q[..., 1::2] * cos + q[..., 0::2] * sin
```

Unsloth 提供两个版本：
- `fast_rope_embedding(Q, K, cos, sin)`：标准版，不需要 position_ids
- `inplace_rope_embedding(Q, K, cos, sin, position_ids)`：适用于序列打包（packing），按实际 position 查 cos/sin 表

---

## 5. Kernel 路由：何时调用哪个 Kernel

```python
# unsloth/kernels/rms_layernorm.py:239-247
@torch.compiler.disable   # 不让 torch.compile 再编译这个函数
def fast_rms_layernorm(layernorm, X, gemma=False):
    W = layernorm.weight
    eps = (layernorm.variance_epsilon
           if hasattr(layernorm, "variance_epsilon")
           else layernorm.eps)
    return Fast_RMS_Layernorm.apply(X, W, eps, gemma)
```

`gemma=True` 的触发条件是 `UNSLOTH_HIGH_PRECISION_LAYERNORM=1` 环境变量。Qwen3 不需要这个——它使用标准 RMSNorm（`gemma=False`），权重直接乘以 `W_row` 而不是 `W_row + 1.0`。

---

## 6. Kernel 性能对比（参考数据）

| 操作 | PyTorch eager | Unsloth Triton |
|------|--------------|----------------|
| RMSNorm forward | 5 次 kernel | 1 次 kernel |
| RMSNorm backward | ~4 次 kernel | 1 次 kernel |
| RoPE embedding | 3-4 次 kernel | 1 次 kernel |
| LoRA matmul | 2 次 mm | 1 次 mm + 1 次 addmm |
| MLP forward | 3 次 mm | 3 次 matmul_lora（融合反量化） |
| MLP backward | ~9 次操作 | 1 个 LoRA_MLP.backward |

---

## 7. `@torch.compiler.disable` 的意义

```python
@torch.compiler.disable
def fast_rms_layernorm(layernorm, X, gemma=False):
    ...
```

Unsloth 的 Triton kernel 已经是手工优化的，如果 `torch.compile` 再尝试编译这个函数，反而可能：
1. 破坏 Triton kernel 的 dispatch 逻辑
2. 引入 recompilation 开销
3. 与 Triton 的 autotune 缓存产生冲突

`@torch.compiler.disable` 告诉 PyTorch 的 compiler：**跳过这个函数，直接调用 Triton kernel**。

---

## 8. kernels/ 目录的组织逻辑

一个重要的认知修正：kernels/ 下的脚本是**按操作类型**组织的，不是按 layer 组织的。

```
unsloth/kernels/
├── rms_layernorm.py      ← RMSNorm 操作（出现在每个 DecoderLayer 中 2 次）
├── rope_embedding.py     ← RoPE 旋转操作（出现在每个 Attention 中）
├── fast_lora.py          ← MLP 三路 LoRA 的融合 backward
├── cross_entropy_loss.py ← 最终 loss 计算
├── utils.py              ← matmul_lora（所有线性层共用，最通用）
├── swiglu.py             ← SwiGLU 激活（Llama/Mistral 系列）
├── geglu.py              ← GEGLU 激活（Gemma 系列）
└── fp8.py                ← FP8 量化线性层
```

对应到一个完整的 Transformer DecoderLayer：

```
DecoderLayer
├── RMSNorm                 ← rms_layernorm.py
├── Attention
│   ├── Q/K/V 投影          ← utils.py (matmul_lora) —— 3 个线性层，共用同一个函数
│   ├── RoPE                ← rope_embedding.py
│   ├── Attention 核心计算  ← ❌ Unsloth 不写，直接用 Flash Attention / SDPA
│   └── O 投影              ← utils.py (matmul_lora)
├── RMSNorm                 ← rms_layernorm.py
└── MLP
    ├── gate/up/down 投影   ← utils.py (matmul_lora)，forward 路径
    ├── GEGLU/SwiGLU 激活   ← geglu.py / swiglu.py
    └── LoRA backward       ← fast_lora.py（三路梯度合并进一个 backward）
```

`matmul_lora`（`utils.py`）是最通用的——Q/K/V/O/gate/up/down 所有线性层的前向都走它，
因为它们本质上是同一个操作：量化矩阵乘法 + LoRA 增量。

### Attention 核心计算为什么不写 Triton kernel

Attention 的 softmax + weighted sum 是极其复杂的操作（需要处理 causal mask、数值稳定性、GQA 等），
Flash Attention 和 PyTorch SDPA 已经极度优化且经过大量生产验证。Unsloth 的策略是：

**只在 HF 原生实现明显低效的地方写 Triton kernel，其余沿用已有的高性能实现。**
