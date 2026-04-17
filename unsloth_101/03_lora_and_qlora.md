# 03 — LoRA / QLoRA 实现原理

---

## 1. LoRA 数学基础

标准权重更新：`W_new = W_frozen + ΔW`

LoRA 的核心假设：ΔW 是**低秩矩阵**，可以分解为两个小矩阵之积：

```
ΔW = B @ A    其中 A ∈ R^(r×in), B ∈ R^(out×r), r << min(in, out)

前向计算：
  y = x @ W_frozen.T + x @ A.T @ B.T * (alpha / r)
    = x @ (W_frozen + B @ A * scale).T
```

参数量对比（以 `hidden_dim=4096, r=16` 为例）：
- 原始权重：`4096 × 4096 = 16.7M` 参数
- LoRA A + B：`16×4096 + 4096×16 = 131K` 参数，节省 **99.2%**

---

## 2. LoRA vs QLoRA：区别在哪里

一句话：**QLoRA = 量化后的模型 + LoRA，没有额外的新算法**。

```
LoRA：
  全精度模型（bf16/fp16）+ LoRA 适配器（bf16）
  显存 ≈ 模型权重 + 激活值 + LoRA 梯度

QLoRA：
  量化模型（NF4 4-bit）+ LoRA 适配器（bf16）
  显存 ≈ 压缩后的模型权重 + 激活值 + LoRA 梯度
```

**QLoRA 的关键问题：梯度能穿过反量化操作吗？**

```
forward：
  W_nf4 → dequantize → W_bf16 → matmul → 输出
                                    ↑
                                    + x @ A @ B * scale（LoRA）

backward：
  梯度需要流到 LoRA A/B，不需要流到 W_nf4（W 是冻结的）

  dL/dA = x.T @ (dL/d输出 @ B.T)   ✅ 只需要这个
  dL/dB = (A.T @ x.T) @ dL/d输出  ✅ 只需要这个
  dL/dW = 不需要，W 冻结，requires_grad=False
```

反量化在计算图里是一个**常量操作**，梯度不需要穿过它。这是 QLoRA 能工作的数学基础。

QLoRA 原论文（Dettmers 2023）唯一额外做的一件事是 **double quantization**：把量化参数（`quant_state` 里的 absmax）也再量化一遍，再省一点显存。bitsandbytes 已经实现了这个（`bnb_4bit_use_double_quant=True`），用户不需要关心。

---

## 3. Unsloth 的 QLoRA 配置

```
存储时：W_frozen 以 NF4 格式存储（4 bit/参数）
forward：临时反量化 W_frozen 到 bf16，与 LoRA 输出相加
backward：梯度只流经 LoRA A/B，W_frozen 永远不更新
```

Unsloth 对 QLoRA 的关键优化：**将反量化与矩阵乘法融合**，避免创建完整的反量化权重张量。

---

## 4. `matmul_lora`：融合矩阵乘法

文件：[unsloth/kernels/utils.py:1027-1062](../unsloth/kernels/utils.py#L1027-L1062)

```python
def matmul_lora(X, W, W_quant, A, B, s, out=None):
    dtype = X.dtype

    # 处理 3D 输入 (batch, seq, dim)
    if X.dim() == 3:
        batch, seq_len, d = X.shape
        X = X.view(-1, X.shape[-1])   # 展平为 2D

    # 主权重矩阵乘：处理量化情况
    if W.dtype == torch.float8_e4m3fn:
        out = fp8_linear(X, W, W_quant)               # FP8 专用路径
    else:
        W = fast_dequantize(W, W_quant,
                            use_global_buffer=True)    # NF4 → bf16（复用全局 buffer）
        out = torch_matmul(X, W.t(), out=out)

    # LoRA 增量：out += (X @ A.T) @ B.T * scale
    if A is not None:
        A, B = A.t(), B.t()
        XA = torch_matmul(X, A.to(dtype))
        out.addmm_(XA, B.to(dtype), alpha=s)   # in-place 加法

    return out.view(batch, seq_len, -1) if reshape else out
```

关键优化点：
1. `use_global_buffer=True`：反量化复用一块预分配的全局 buffer，避免每次都分配临时显存
2. `out.addmm_()`：in-place 操作，不产生额外的输出张量
3. LoRA 与主权重在同一次函数调用中完成，减少 kernel launch 次数

---

## 5. `fast_linear_forward`：推理路径

文件：[unsloth/kernels/utils.py:984-1024](../unsloth/kernels/utils.py#L984-L1024)

推理（生成）时，序列长度通常为 1（逐 token 生成）。Unsloth 为此提供了专门优化的 `fast_linear_forward`：

```python
def fast_linear_forward(proj, X, temp_lora=None, out=None):
    W, W_quant, lora_A, lora_B, lora_S, bias = get_lora_parameters_bias(proj)
    bsz, q_len, in_dim = X.shape

    if q_len != 1:
        return matmul_lora(X, W, W_quant, lora_A, lora_B, lora_S)  # 训练路径

    # 推理路径（q_len == 1）：
    if W_quant is None:
        out = torch_matmul(X, W.t(), out=out)
    elif bsz == 1:
        out = fast_gemv(X, W, W_quant, out=out)  # 向量-矩阵乘法（GEMV），最快
    else:
        W = fast_dequantize(W.t(), W_quant, use_global_buffer=True)
        out = torch_matmul(X, W, out=out)

    # 加上 LoRA 增量
    if lora_A is not None:
        if bsz == 1:
            # 纯向量操作（mv），比矩阵乘法快
            temp_lora = torch_mv(lora_A._fast_lora, X.ravel(), out=temp_lora)
            out.view(out_dim).addmv_(lora_B._fast_lora, temp_lora, alpha=lora_S)
        else:
            temp_lora = torch_mm(X.view(bsz, in_dim), lora_A._fast_lora.t())
            out.view(bsz, out_dim).addmm_(temp_lora, lora_B._fast_lora.t(), alpha=lora_S)
```

`bsz=1, q_len=1` 的推理场景下，Unsloth 使用 `mv`（矩阵-向量）而非 `mm`（矩阵-矩阵），这在小 batch 下快很多。

---

## 6. `LoRA_MLP`：融合 MLP 反向传播

文件：[unsloth/kernels/fast_lora.py:28-230](../unsloth/kernels/fast_lora.py#L28-L230)

这是 Unsloth 最核心的优化之一。标准 MLP（SwiGLU）的前向：

```
e = X @ gate_W       # gate projection
g = X @ up_W         # up projection
h = SwiGLU(e) * g    # activation + element-wise product
i = h @ down_W       # down projection
```

有 3 个独立的 LoRA 注入（gate/up/down），标准 autograd 会为每个做独立的反向传播。

`LoRA_MLP` 将这三路的梯度计算**合并为一个自定义 backward**：

### Forward（前向）

```python
class LoRA_MLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, gateW, gateW_quant, gateA, gateB, gateS,
                         upW,   upW_quant,   upA,   upB,   upS,
                        downW, downW_quant, downA, downB, downS,
                _forward_function, _backward_function):
        # 三路融合前向
        e = matmul_lora(X, gateW, gateW_quant, gateA, gateB, gateS)  # gate
        g = matmul_lora(X, upW,   upW_quant,   upA,   upB,   upS)    # up
        h = _forward_function(e, g)    # SwiGLU 激活
        i = matmul_lora(h, downW, downW_quant, downA, downB, downS)  # down

        # 保存中间结果供 backward 使用
        ctx.save_for_backward(gateA, gateB, upA, upB, downA, downB, X, e, g)
        return i
```

### Backward（反向）

根据链式法则手动推导（见文件顶部注释的数学推导）：

```python
@staticmethod
def backward(ctx, dY):
    # 还原保存的中间变量
    gateA, gateB, upA, upB, downA, downB, X, e, g = ctx.saved_tensors

    # Down projection 的梯度
    DW = matmul_lora(dY, downW.t(), ...)     # dL/dh
    DW, df, de = _backward_function(DW, e, g) # SwiGLU backward

    # LoRA 梯度（Down）
    d_downA.addmm_(h.t(), dY @ downB.t(), alpha=downS, beta=0)
    d_downB.addmm_(downA.t() @ h.t(), dY, alpha=downS, beta=0)

    # LoRA 梯度（Up）
    d_upA.addmm_(X.t(), df @ upB.t(), alpha=upS, beta=0)
    d_upB.addmm_(upA.t() @ X.t(), df, alpha=upS, beta=0)

    # LoRA 梯度（Gate）
    d_gateA.addmm_(X.t(), de @ gateB.t(), alpha=gateS, beta=0)
    d_gateB.addmm_(gateA.t() @ X.t(), de, alpha=gateS, beta=0)

    # dX（流向上一层的梯度）
    dX = matmul(df, upW.t()) + matmul(de, gateW.t()) + LoRA 项
    return dX, ...
```

优势：
- 三路梯度在同一个 backward 函数中完成，共享中间变量（如 `X`、`e`、`g`）
- 使用 `addmm_`（in-place）避免中间张量分配
- 主权重 `gateW/upW/downW` 可以在 backward 中及时 `del`，释放反量化的临时内存

---

## 7. LoRA 参数的冻结与训练

`post_patch()` 执行后，模型参数状态：

```python
for name, param in model.named_parameters():
    if ".lora_A." in name or ".lora_B." in name:
        param.requires_grad_(True)   # ✅ 可训练
    else:
        param.requires_grad_(False)  # ❌ 冻结
```

可训练参数统计（Qwen3 8B，r=16，7 个 target modules）：

```
每层：7 * 2 * (rank * dim) = 7 * 2 * 16 * 3584 ≈ 802K 参数
28 层：28 * 802K ≈ 22.5M 可训练参数
总模型：~8B 参数
比例：0.28%
```

---

## 8. LoRA 初始化策略

| 策略 | 说明 | 适用场景 |
|------|------|---------|
| 默认 | A: 高斯随机初始化；B: 全零初始化 | 通用，初始 LoRA 输出为 0 |
| `use_rslora=True` | 缩放系数改为 `alpha / sqrt(r)` | rank 较大时（r > 32）更稳定 |
| `use_loftq=True` | 用 SVD 分解初始化 A/B，使 LoRA 初始值逼近全精度权重 | QLoRA 精度恢复场景 |

Qwen3 推荐起始配置：
```yaml
lora_r: 8
lora_alpha: 8
lora_dropout: 0.0
use_rslora: false
use_loftq: false
```

---

## 9. 完整 LoRA 数据流

```
训练时，前向传播：

Input X (batch, seq, hidden)
    │
    ├─ gate_proj：matmul_lora(X, gateW_4bit, gateA, gateB, scale)
    │              = dequant(gateW_4bit) @ X.T  +  B @ A @ X.T * scale
    ├─ up_proj：  同上
    │
    ├─ SwiGLU(gate_out, up_out)
    │
    └─ down_proj：matmul_lora(h, downW_4bit, ...)

反向传播：
    └─ LoRA_MLP.backward（一次性计算所有 LoRA 梯度）
           ↓
    仅更新：gateA.grad, gateB.grad
            upA.grad,   upB.grad
            downA.grad, downB.grad
    不更新：gateW_4bit（冻结，requires_grad=False）
```
