# Attention 公式与代码速查

## 1. 通用框架

```text
e_t = score(q, k_t)
α_t = softmax_t(e_t)
z   = Σ_t α_t v_t
```

## 2. 三种打分函数

### 加性

```text
e_t = v^T · tanh(W_q q + W_k k_t + b)
```

简化形式（EPIVAN）：

```text
e_t = u^T · tanh(W h_t + b)
```

### 点积

```text
e_t = q^T · k_t
```

### 缩放点积

```text
e_t = (q^T · k_t) / sqrt(d_k)
```

为什么除以 sqrt(d_k)：

```text
E[q·k] = 0
Var(q·k) = d_k
std(q·k) = sqrt(d_k)
```

## 3. Softmax

```text
α_t = exp(e_t) / Σ_j exp(e_j)
```

梯度：

```text
∂α_t/∂e_j = α_t (δ_tj - α_j)

∂α_t/∂e_t = α_t (1 - α_t)
∂α_t/∂e_j = -α_t α_j      (t ≠ j)
```

数值稳定：

```text
m = max_t e_t
α_t = exp(e_t - m) / Σ_j exp(e_j - m)
```

温度：

```text
α_t = softmax(e_t / τ)
```

## 4. 多头

```text
head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
MultiHead = Concat(head_1, ..., head_h) W^O
d_k = d_model / h
```

## 5. PyTorch：加性注意力池化

```python
import torch
import torch.nn as nn

class AdditiveAttentionPool(nn.Module):
    def __init__(self, dim, attn_dim=64):
        super().__init__()
        self.W = nn.Linear(dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h, mask=None):
        # h: [B, L, D]
        e = self.v(torch.tanh(self.W(h))).squeeze(-1)  # [B, L]
        if mask is not None:
            e = e.masked_fill(mask == 0, -1e9)
        a = torch.softmax(e, dim=1)                    # [B, L]
        z = torch.bmm(a.unsqueeze(1), h).squeeze(1)    # [B, D]
        return z, a
```

## 6. PyTorch：缩放点积

```python
import math

def scaled_dot_product_attention(q, k, v, mask=None):
    # q: [B, H, Lq, D], k/v: [B, H, Lk, D]
    d_k = q.size(-1)
    e = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        e = e.masked_fill(mask == 0, -1e9)
    a = torch.softmax(e, dim=-1)
    z = torch.matmul(a, v)
    return z, a
```

## 7. PyTorch：多头自注意力

```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model=128, n_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.h, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)      # [3, B, H, L, d_k]
        q, k, v = qkv[0], qkv[1], qkv[2]
        e = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            e = e.masked_fill(mask == 0, -1e9)
        a = self.drop(torch.softmax(e, dim=-1))
        z = torch.matmul(a, v)                # [B, H, L, d_k]
        z = z.transpose(1, 2).contiguous().view(B, L, D)
        return self.out(z), a
```

## 8. 常见错误

1. softmax 维度错：`[B,H,L,L]` 应该 `dim=-1`。
2. mask 方向反：`nn.MultiheadAttention` 的 `key_padding_mask` True 表示忽略。
3. 负无穷导致 NaN：用 `-1e9` 或 `torch.finfo(dtype).min`。
4. 模型里先 sigmoid，外面又用 `BCEWithLogitsLoss`。
5. 对 batch 维做 attention。
6. CNN/MaxPool 后 mask 没同步池化。
7. 多头 reshape 时忘记 `contiguous()`。
8. 把注意力权重当因果解释。
