---
title: "Bi-GRU + Attention 基因序列预测：论文复现与算法搭建"
date: 2026-12-05
tags:
  - Bi-GRU
  - Attention
  - 基因序列
  - 论文复现
  - 深度学习
---

# Bi-GRU + Attention 基因序列预测

> 从“模型怎么搭”到“论文怎么复现”，再到 Attention 的数学推导与 PyTorch 代码细节。以 EPIVAN、DeepGRP、HD-6mAPred 为主线，附 MFPred、DPNN-ac4C、KEGRU 对照。

**证据标签**

- **原文**：论文摘要、正文、表格、图注中明确写出的内容。
- **代码**：官方仓库中可读到的实现。
- **推断**：根据论文/代码做出的推理，不是原文结论。
- **原文未说明**：论文没有写，或本次可获取文本中没有出现；不补写、不猜测。

---

## 目录

- [0. 资料包怎么用](#0-资料包怎么用)
- [1. 算法到底是怎么搭起来的](#1-算法到底是怎么搭起来的)
- [2. 六篇论文速览](#2-六篇论文速览)
- [3. 基因序列专项检查](#3-基因序列专项检查)
- [4. 复现清单与三道门](#4-复现清单与三道门)
- [5. Attention 数学推导与代码实现](#5-attention-数学推导与代码实现)
- [6. 结构化笔记卡](#6-结构化笔记卡)
- [Sources](#sources)

---

## 0. 资料包怎么用

建议本地目录结构：

```text
Bi-GRU-Attention/
├── 00-报告/
│   ├── Bi-GRU-Attention-报告.md
│   ├── Bi-GRU-Attention-报告.html
│   └── Bi-GRU-Attention-报告.pdf
├── 01-论文/
│   ├── EPIVAN.pdf
│   ├── DeepGRP.pdf
│   ├── HD-6mAPred.pdf
│   ├── MFPred.pdf
│   ├── DPNN-ac4C.pdf
│   └── KEGRU.pdf
├── 02-代码/
│   ├── EPIVAN/
│   ├── deepgrp/
│   ├── HD-6mAPred/
│   └── DPNN-ac4C/
├── 03-笔记/
│   ├── Attention-公式与代码.md
│   ├── 复现清单.md
│   └── 实验记录.md
└── README.md
```

**转 PDF**：用 Typora / VS Code Markdown Preview / Pandoc 导出；或用 Chrome 打开 HTML 版，`Ctrl/Cmd + P` → 另存为 PDF。

**重要限制**：EPIVAN 的逐细胞系 AUROC/AUPR 数值、DeepGRP 的逐类 MCC 表、MFPred 的结果表，本次未能从可获取的 HTML/PDF 文本流中抄录。下文在这些位置写“未获取”，不写猜测值。

---

## 1. 算法到底是怎么搭起来的

先搭通用骨架：**DNA → 编码 → 局部特征 → Bi-GRU → Attention → 分类头**；再把六篇论文看成这个骨架的变体。

> **一句话主线**：Bi-GRU 把序列变成“每个位置一个上下文向量”，Attention 把这些位置向量压成“一个整段序列向量”，分类头只处理这一个向量。

### 1.1 先定接口

| 接口 | 示例 | 说明 |
|---|---|---|
| 输入 `x` | `[B, L]` 的整数 token | B=batch，L=序列长度；A/C/G/T/N 映射为 1/2/3/4/0，0 留给 padding |
| 标签 `y` | `[B]` | 二分类 0/1；多分类类别索引 |
| 输出 `logits` | `[B, 1]` 或 `[B, C]` | 输出 logits，不要在模型里先 sigmoid |
| 损失 | BCEWithLogitsLoss / CrossEntropyLoss | 前者自带 sigmoid，后者自带 softmax |

### 1.2 六块积木

1. **编码层**：one-hot `[B, L, 4]` 或 Embedding `[B, L, d]`。EPIVAN 用 6-mer + dna2vec，DeepGRP 用 5 维 one-hot，DPNN 用整数 Embedding。
2. **CNN（可选）**：学 motif、缩短序列。PyTorch 的 `Conv1d` 要求 `[B, C, L]`，所以 `[B, L, d]` 要先 `transpose(1, 2)`。
3. **Bi-GRU**：`nn.GRU(..., bidirectional=True)` 输出 `[B, L, 2H]`，前向 H + 后向 H 默认**拼接**。
4. **Attention 池化**：打分 → softmax → 加权求和，输出 `[B, 2H]`。
5. **分类头**：`Linear(2H → 64) → ReLU → Dropout → Linear(64 → 1 或 C)`。
6. **训练循环**：前向 → loss → `zero_grad` → `backward` → `step`；先过拟合 100 条玩具数据。

### 1.3 形状追踪（B=8, L=200, d=32, H=64）

| 阶段 | 操作 | 输出形状 |
|---|---|---|
| 输入 | token IDs | `[8, 200]` |
| 编码 | `Embedding(5, 32)` | `[8, 200, 32]` |
| 转置 | `transpose(1, 2)` | `[8, 32, 200]` |
| 卷积 | `Conv1d(32, 64, k=8, pad=4)` | `[8, 64, 200]` |
| 池化 | `MaxPool1d(2)` | `[8, 64, 100]` |
| 转回 | `transpose(1, 2)` | `[8, 100, 64]` |
| Bi-GRU | `GRU(64, 64, bidirectional=True)` | `[8, 100, 128]` |
| 打分 | `Linear(128, 1)` | `[8, 100]` |
| softmax | 沿序列维 | `[8, 100]` |
| 加权求和 | `Σ α_t h_t` | `[8, 128]` |
| 分类 | `Linear(128, 1)` | `[8, 1]` |

### 1.4 最小实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class DNAEncoder(nn.Module):
    def __init__(self, vocab_size=5, embed_dim=32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

    def forward(self, x):
        # [B, L] -> [B, L, d]
        return self.embed(x)


class CNNBlock(nn.Module):
    def __init__(self, in_dim=32, filters=64, kernel=8):
        super().__init__()
        self.conv = nn.Conv1d(in_dim, filters, kernel, padding=kernel // 2)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        # [B, L, d] -> [B, d, L] for Conv1d
        x = x.transpose(1, 2)
        x = F.relu(self.conv(x))       # [B, filters, L]
        x = self.pool(x)               # [B, filters, L/2]
        return x.transpose(1, 2)       # [B, L/2, filters]


class AttentionPooling(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, h, mask=None):
        # h: [B, L, D]
        s = self.score(h).squeeze(-1)          # [B, L]
        if mask is not None:
            s = s.masked_fill(mask == 0, -1e9) # padding 位置不参与
        a = torch.softmax(s, dim=1)            # [B, L]
        z = torch.bmm(a.unsqueeze(1), h).squeeze(1)  # [B, D]
        return z, a


class BiGRUAttentionClassifier(nn.Module):
    def __init__(self, vocab_size=5, embed_dim=32, hidden=64, num_classes=1):
        super().__init__()
        self.encoder = DNAEncoder(vocab_size, embed_dim)
        self.cnn = CNNBlock(embed_dim, filters=64, kernel=8)
        self.gru = nn.GRU(64, hidden, batch_first=True, bidirectional=True)
        self.attn = AttentionPooling(hidden * 2)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x, mask=None):
        x = self.encoder(x)            # [B, L, d]
        x = self.cnn(x)                # [B, L/2, 64]
        h, _ = self.gru(x)             # [B, L/2, 2H]
        z, a = self.attn(h, mask)      # [B, 2H], [B, L/2]
        logits = self.head(z)          # [B, C]
        return logits, a
```

### 1.5 玩具数据训练

```python
# 1. 造数据：1000 条长度 200 的序列，标签由第 90–110 位决定
x = torch.randint(1, 5, (1000, 200))          # 1..4 = A/C/G/T
y = (x[:, 90:110].float().mean(dim=1) > 2.5).float()

# 2. 模型 / 损失 / 优化器
model = BiGRUAttentionClassifier()
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# 3. 训练循环
model.train()
for epoch in range(20):
    logits, attn = model(x)                   # [B,1], [B,L/2]
    loss = loss_fn(logits.squeeze(-1), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch % 5 == 0:
        print(epoch, loss.item())
```

如果 20 个 epoch 内 loss 没有明显下降，不要调参，先查形状、mask、损失函数和标签。

### 1.6 调试顺序

1. 先 CNN + 分类头，确认数据、标签、loss 正常。
2. 加 Bi-GRU，观察指标；变差先查形状和 padding。
3. mean pooling 换 attention，对比同一 seed。
4. 加 mask / 反向互补 / 类别权重，每次只加一个。
5. 最后才调 hidden、层数、dropout、lr。

**最常见的 6 个错误**

1. Conv1d 忘记 `transpose`。
2. attention 的 softmax 沿 batch 维而不是序列维。
3. 模型里先 sigmoid，外面又用 `BCEWithLogitsLoss`。
4. padding 位置没 mask。
5. 变长序列没用 `pack_padded_sequence`。
6. 随机划分导致数据泄漏。

---

## 2. 六篇论文速览

| 论文 | 任务 / 输入 / 输出 | 核心结构 | 关键数字 / 结论 |
|---|---|---|---|
| **EPIVAN**（Bioinformatics 2020） | 增强子–启动子相互作用；3000/2000 bp；二分类 | 6-mer + dna2vec 100D → CNN 64/k40/pool20 → 时间轴拼接 → Bi-GRU 50 → additive attention 50 → sigmoid | 六细胞系；正负 1:20，正样本 ×20；AUROC/AUPR 具体值未获取 |
| **DeepGRP**（Algorithms Mol Biol 2021） | 逐碱基重复元件注释；342 bp 窗口；5 类 | 5 维 one-hot + RC → 共享单向 GRU 60 正/反链平均 → AdditiveAttention → repeat+concat → 逐位置 softmax → MSS | MCC 比 dna-brnn 提升约 20%；速度快 1.8× / 8.6× / >100×；无单独 attention 消融 |
| **HD-6mAPred**（PeerJ 2025） | 植物 6mA 位点；41 bp；二分类 | 四编码 → CNN 分支 + BiGRU 分支 → 跨分支 attention 16 → sigmoid | Rosaceae 0.996/0.993；Rice 0.952/0.905；Arabidopsis 0.937/0.875（ACC/MCC） |
| **DPNN-ac4C**（Bioinformatics 2024） | mRNA ac4C；201 nt；二分类 | PseKNC + 整数 Embedding 512 → CNN 路径 + BiGRU 路径 → 各自 8 头 self-attention → 融合 | ACC 83.89%、MCC 66.55%、AUROC 92.72%；FGM 后 83.72% |
| **MFPred**（Brief Bioinform 2023） | ncRNA 家族分类；变长序列；多分类 | k-mer/word2vec/NCP-DN/GCN 四编码 → Dynamic Bi-GRU → ResNet_SE → 融合 | NCY/nRC 上优于对比方法；具体表未获取；无 attention |
| **KEGRU**（Sci Rep 2018） | TFBS；DNA 序列；二分类 | k-mer + word2vec → 深层 BiGRU → merge(fout,bout) | 125 个实验；AUC/APS；无 attention；无官方代码 |

### 2.1 EPIVAN

- **输入**：增强子 3000 bp、启动子 2000 bp；6-mer，含 N 的 6-mer 记为 NULL；字典 4097；dna2vec 100 维。**原文**
- **结构**：两个 Embedding → 各自 Conv1D(64, k=40) + MaxPool(20) → 时间轴 Concatenate → BatchNorm → Dropout 0.5 → `Bidirectional(GRU(50))` → `AttLayer(50)` → `Dense(1, sigmoid)`。**代码**
- **关键实现**：增强子和启动子不是各自过 Bi-GRU 再融合；代码先拼接 CNN 特征，再用**同一个 Bi-GRU** 处理。**代码**
- **Attention**：

```text
u_it = tanh(W h_it + b)
a_it = exp(u_it^T u) / Σ_t exp(u_it^T u)
v_i  = Σ_t a_it h_it
```

- **数据**：六个细胞系，正负比 1:20；正样本 ×20 增强。**原文/代码**
- **消融**：有“去除预训练向量”和“去除 attention”对照（图 2/3），但没有单独拆 CNN 与 Bi-GRU。**原文**
- **复现注意**：`model.py` 使用旧版 `keras.engine.topology` 导入，现代 TF 2.x 可能报错。**推断**

### 2.2 DeepGRP

- **输入**：342 bp 窗口，步长 50；5 维 one-hot（A/C/G/T/N）；正链 + 反向互补链。**原文**
- **结构**：共享 GRU(60, return_sequences=True) → 正/反链 `Average()` → AdditiveAttention → Flatten → RepeatVector(342) → Concatenate → Dense(5) → Softmax → MSS。**代码**
- **关键差异**：论文说 bidirectional GRU；代码是**同一个单向 GRU** 分别处理正链和反向互补链，再取平均。合并方式是 average，不是 concat。**代码**
- **Attention**：query 是正/反链最终隐藏状态的平均，key/value 是逐位置输出的平均；输出 `[B,1,60]`，repeat 回 342 个位置再 concat。**代码**
- **结果**：MCC 比 dna-brnn 提升约 20%；GPU 版快 1.8×；比 RepeatMasker 快 8.6×；比 HMMER 快 >100×。**原文**
- **消融**：**没有**单独去 attention 的消融；20% 是多种因素混合，不能说全部来自 attention。**原文/推断**

### 2.3 HD-6mAPred

- **输入**：41 bp，A 在第 21 位；one-hot / EIIP / ENAC / NCP。**原文**
- **分支**：CNN 用 NCP+ENAC；BiGRU 用 ENAC+one-hot+NCP。**原文**
- **结构**：CNN 分支 → `x1`；BiGRU 分支 → `x2`；query=`Dense(16)(x2)`，key/value=`Dense(16)(x1)`；Keras `Attention` → LayerNorm → Dense(1, sigmoid)。**代码**
- **两处差异**：论文 ENAC `S=5`，代码 `ENAC(seq, k=3)`；代码计算了 `concatenated` 但没有使用，attention 的 key/value 来自 Flatten 后的 CNN 特征。**代码/推断**
- **结果**：

| 数据集 | ACC | MCC | SN | SP |
|---|---:|---:|---:|---:|
| Rosaceae | 0.996 | 0.993 | 0.995 | 0.998 |
| Rice | 0.952 | 0.905 | 0.955 | 0.949 |
| Arabidopsis | 0.937 | 0.875 | 0.927 | 0.948 |

- **消融**：代码有 `create_biGRU_CNN_model`（无 attention）vs `create_hd_6mapred_model`（有 attention），可以隔离 attention；论文表格数值未获取。**代码**

### 2.4 DPNN-ac4C / MFPred / KEGRU

**DPNN-ac4C**

- 201 nt，中心 C；2206 正/2206 负训练，552/552 测试；CD-HIT 0.8；10-fold。**原文**
- ACC 83.89%、MCC 66.55%、AUROC 92.72%、SPE 85.6%；FGM 后 ACC 83.72%。**原文**
- 结构：PseKNC + 整数 Embedding 512；CNN 路径 + BiGRU 路径；各自 8 头 self-attention；融合分类。**代码**
- 风险：`SelfAtt_a_b` 在该文件未定义；`SelfAtt` 的 `softmax(dim=1)` 对应 head 维，复现前需核对。**代码/推断**

**MFPred**

- ncRNA 家族分类；四编码（k-mer、word2vec、NCP-DN、GCN）+ Dynamic Bi-GRU + ResNet_SE。**原文**
- Dynamic Bi-GRU 按实际长度处理，避免 padding/cutting。**原文**
- 无 attention；无官方代码；具体结果表未获取。

**KEGRU**

- TFBS；k-mer + word2vec + 深层 BiGRU；125 个实验；AUC/APS。**原文**
- 无 attention；无官方代码；`merge(fout,bout)` 的具体方式原文未明确。

---

## 3. 基因序列专项检查

| 论文 | 反向互补 | one-hot 与 N | 变长序列 | 类别不平衡 | Attention |
|---|---|---|---|---|---|
| EPIVAN | 未说明；代码无 RC | 6-mer+dna2vec；N→NULL | 固定 3000/2000；无 mask | 1:20；正样本 ×20 | Bi-GRU 后 additive |
| DeepGRP | **有** ReverseComplement | **5 维**，含 N | 滑窗 342/50 | `repeat_probability` 采样 | GRU 后 AdditiveAttention |
| HD-6mAPred | 未说明；代码无 RC | 4 维；N→0000 | 固定 41；无 mask | 数据平衡 | 跨分支 attention |
| DPNN-ac4C | 未说明；代码无 RC | 整数 Embedding | 固定 201；无 mask | 平衡 | 双路径 self-attention |
| MFPred | 未说明 | 非 one-hot；四编码 | Dynamic Bi-GRU | 未说明 | 无 |
| KEGRU | 未说明 | k-mer+word2vec | 可处理变长；mask 未说明 | 未说明 | 无 |

**结论**

1. 只有 DeepGRP 显式处理反向互补和 N 占位维。
2. 只有 MFPred 的 Dynamic Bi-GRU 明确以“避免 padding/cutting”为卖点。
3. 其余论文多为固定长度、无 mask；复现时要自己补 padding mask 和去冗余。
4. 类别不平衡只有 EPIVAN 明确处理（正样本 ×20）；DeepGRP 用采样；其他未说明或数据平衡。

---

## 4. 复现清单与三道门

### 4.1 数据

| 论文 | 数据来源 | 划分 | 预处理 |
|---|---|---|---|
| EPIVAN | TargetFinder EPI 六细胞系 | 代码 95/5 train/val；test 单独 | 6-mer、dna2vec、正样本 ×20 |
| DeepGRP | GRCh38 + RepeatMasker | 原文未说明 | 5 维 one-hot、RC、342/50 滑窗 |
| HD-6mAPred | GitHub / Zenodo | Rosaceae 训练；Rice/Arabidopsis 独立测试 | 四编码；代码 ENAC k=3 |
| DPNN-ac4C | GitHub `Dataset/` | 4:1 train/test；10-fold | PseKNC + 整数编码；CD-HIT 0.8 |
| MFPred | NCY、nRC（Rfam） | 原文未说明 | 四编码；Dynamic Bi-GRU |
| KEGRU | 125 个 ChIP-seq 实验 | 数据需索取 | k-mer + word2vec |

### 4.2 训练配置

| 论文 | Batch | Epochs | 优化器 | LR | Dropout | Seed |
|---|---:|---:|---|---:|---:|---|
| EPIVAN | 64 | 15 | Adam | 1e-3 | 0.5 | 250（split） |
| DeepGRP | 256 | 200 | RMSprop | 0.00379 | 0.0928 | 未设置 |
| HD-6mAPred | 64 | 100 | Adam | 1e-4 | 0.5 | 15 |
| DPNN-ac4C | 128 | 30 | Adam | 1e-3 | 0.5 | 521 |
| MFPred | 原文未说明 | 原文未说明 | 原文未说明 | 原文未说明 | 原文未说明 | 原文未说明 |
| KEGRU | 原文未说明 | 原文未说明 | 原文未说明 | 原文未说明 | 原文未说明 | 原文未说明 |

### 4.3 最小冒烟测试

```text
1. 取 64~200 个样本，固定随机种子。
2. 序列长度缩到原长度的 1/10~1/5（仅冒烟）。
3. Batch 8~16，Epoch 1~2，只跑 5~20 个 step。
4. 检查：
   - 前向输出维度正确；
   - loss 有限且能反向传播；
   - attention 权重和为 1（若有）；
   - 保存/加载一次 checkpoint；
   - 评测脚本能输出一个数值。
5. 通过后再恢复原配置。
```

### 4.4 三道门

| 论文 | ① 结果可定义 | ② 资源可承受 | ③ 实现可追踪 |
|---|---|---|---|
| EPIVAN | 通过（有条件）；split 需固定 | 通过 | 通过（需修旧 Keras 导入） |
| DeepGRP | 通过（有条件）；划分/seed 未固定 | 通过 | 通过 |
| HD-6mAPred | 通过 | 通过 | 通过（需核对 ENAC/attention） |
| DPNN-ac4C | 通过 | 通过 | 待确认（SelfAtt_a_b） |
| MFPred | 通过 | 通过 | 不通过（无官方代码） |
| KEGRU | 通过 | 通过 | 不通过（无官方代码） |

**复现顺序建议**

1. HD-6mAPred：数据公开、模型小、代码完整，适合跑通“多编码 + 双分支 + attention”。
2. EPIVAN：理解“序列拼接 + Bi-GRU + additive attention”。
3. DeepGRP：学习“逐碱基注释 + RC + MSS”的工程实现，注意论文/代码差异。
4. DPNN-ac4C：PyTorch 双路径 + self-attention 参考。
5. MFPred / KEGRU：作为读论文 + 自己实现的练习。

---

## 5. Attention 数学推导与代码实现

把 Attention 理解成一个**可学习的加权平均**：Bi-GRU 输出 `H = [h_1, ..., h_L]`，平均池化给每个位置相同权重；Attention 学出 `α_t`，让模型自己决定看哪里。

### 5.1 Query / Key / Value

- **Query** `q`：我现在要找什么。
- **Key** `k_t`：第 t 个位置有什么特征。
- **Value** `v_t`：第 t 个位置的内容。

```text
1. 打分：      e_t = score(q, k_t)
2. 归一化：    α_t = softmax_t(e_t)
3. 加权求和：  z = Σ_t α_t v_t
```

注意力池化通常 `k_t = v_t = h_t`，`q` 是可学习全局向量；自注意力里 q/k/v 都由 H 线性变换得到。

### 5.2 三种打分函数

**加性注意力**

```text
e_t = v^T · tanh(W_q q + W_k k_t + b)
```

参数多、表达能力强，复杂度 `O(L·d)`。若 q 是可学习全局向量，可简化为 `e_t = u^T tanh(W h_t + b)`，即 EPIVAN 的形式。

**点积注意力**

```text
e_t = q^T · k_t
```

无额外参数、可用矩阵乘法并行；但 d 大时点积数值大，softmax 易饱和。

**缩放点积注意力**

```text
e_t = (q^T · k_t) / sqrt(d_k)
```

为什么除以 `sqrt(d_k)`：假设 `q_i`、`k_i` 独立、均值 0、方差 1，则

```text
E[q·k] = 0
Var(q·k) = Σ_i Var(q_i k_i) = d_k
```

点积标准差是 `sqrt(d_k)`，除以它后方差回到 1，避免 softmax 饱和。

### 5.3 Softmax：定义、梯度、数值稳定

```text
α_t = exp(e_t) / Σ_j exp(e_j)
```

保证 `α_t > 0`、`Σ α_t = 1`、分数越高权重越大、处处可导。梯度：

```text
∂α_t/∂e_j = α_t (δ_tj - α_j)

∂α_t/∂e_t = α_t (1 - α_t)
∂α_t/∂e_j = -α_t α_j      (t ≠ j)
```

含义：提高某位置分数，会提高它自己的权重，同时压低其他位置。数值稳定做法是先减最大值：

```text
m = max_t e_t
α_t = exp(e_t - m) / Σ_j exp(e_j - m)
```

温度 `α = softmax(e/τ)`：τ 小更尖锐，τ 大更平滑。Padding 位置把分数设为 `-1e9`（或 dtype 最小值），softmax 后权重为 0。

### 5.4 加权求和与核回归视角

```text
z = Σ_t α_t v_t
∂z/∂v_t = α_t
```

α 接近 one-hot 时 z 接近某个位置向量；α 接近均匀时接近平均池化。另一个视角是 Nadaraya–Watson 核回归：

```text
z = Σ_t exp(e_t) v_t / Σ_j exp(e_j)
```

`exp(e_t)` 就是核函数，所以 softmax 权重天然适合做“软检索”。

### 5.5 多头注意力

```text
head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
MultiHead = Concat(head_1, ..., head_h) W^O
d_k = d_model / h
```

每个头在低维子空间做注意力，最后拼接再投影。对 DNA 来说，不同头可能关注 motif、GC 含量、长程关系等；这是**推断**，需可视化验证。复杂度：注意力池化 `O(L·d)`；自注意力 `O(L²·d)`。

### 5.6 PyTorch：加性注意力池化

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

### 5.7 PyTorch：缩放点积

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

### 5.8 PyTorch：多头自注意力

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

### 5.9 直接用 nn.MultiheadAttention

```python
attn = nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)
out, weights = attn(x, x, x, key_padding_mask=(mask == 0))
# out:     [B, L, 128]
# weights: [B, L, L]，默认在 head 维上取平均
```

注意：

- `batch_first=True` 时输入是 `[B, L, D]`。
- `key_padding_mask` 是 `[B, L]`，**True 表示忽略**。
- `attn_mask` 是 `[L, L]`，常用于 causal mask；**True 表示不允许 attend**。

### 5.10 形状与常见错误

| 阶段 | 形状 | 说明 |
|---|---|---|
| Bi-GRU 输出 | `[B, L, 2H]` | 前向 H + 后向 H |
| 打分 | `[B, L]` 或 `[B, H, Lq, Lk]` | 每个位置/每对位置一个分数 |
| softmax | 与打分同形 | 沿序列维归一化 |
| 池化输出 | `[B, 2H]` | 整段序列向量 |
| 多头权重 | `[B, heads, L, L]` | 每个头一个矩阵 |

**常见错误**

1. softmax 维度错：`[B, H, L, L]` 应该 `dim=-1`。
2. mask 方向反：`nn.MultiheadAttention` 的 `key_padding_mask` True 表示忽略。
3. 负无穷导致 NaN：用 `-1e9` 或 `torch.finfo(dtype).min`。
4. 模型里先 sigmoid，外面又用 `BCEWithLogitsLoss`。
5. 对 batch 维做 attention。
6. CNN/MaxPool 后 mask 没同步池化。
7. 多头 reshape 时忘记 `contiguous()`。
8. 把注意力权重当因果解释。

### 5.11 对应到论文

| 论文 | Attention 形式 | 关键细节 |
|---|---|---|
| EPIVAN | 加性注意力池化 | `u_it = tanh(W h_it + b)`，`a = softmax(u_it·u)`，`v = Σ a h`；dim=50 |
| DeepGRP | Keras AdditiveAttention | query=正/反链最终隐藏状态平均；key/value=逐位置输出平均；输出 repeat+concat |
| HD-6mAPred | 跨分支点积 | query=BiGRU，key/value=CNN；dim=16；LayerNorm |
| DPNN-ac4C | 多头自注意力 | 8 头，Q/K/V 128；代码 `softmax(dim=1)` 需核对 |
| MFPred / KEGRU | 无 attention | MFPred 用融合 + ResNet_SE；KEGRU 用深层 BiGRU |

---

## 6. 结构化笔记卡

### EPIVAN

- **一句话**：只给增强子/启动子序列，判断是否发生长程相互作用。
- **方法**：6-mer + dna2vec → CNN → 时间轴拼接 → Bi-GRU → additive attention → sigmoid。
- **关键数字**：3000/2000 bp；1:20；正样本 ×20。
- **疑问**：① 测试集是否也扩增？② 拼接后如何区分增强子/启动子？③ attention 是否落在已知 motif？
- **能否用到我的项目**：能，作为“序列 → CNN → Bi-GRU → attention → 二分类”的模板；需换窗口、编码和分类头。

### DeepGRP

- **一句话**：在基因组序列上逐碱基注释重复元件。
- **方法**：5 维 one-hot + RC → 共享单向 GRU 正/反链平均 → additive attention → repeat + concat → 逐位置 softmax → MSS。
- **关键数字**：MCC +20%；速度 1.8× / 8.6× / >100×。
- **疑问**：① 论文 bidirectional 与代码共享单向 GRU 哪个算 DeepGRP？② attention 是否偏向末端？③ `repeat_probability` 如何影响先验？
- **能否用到我的项目**：能，尤其逐碱基注释；需改类别数、窗口和输出头。

### HD-6mAPred

- **一句话**：预测植物 DNA 的 6mA 位点。
- **方法**：四编码 → CNN 分支 + BiGRU 分支 → 跨分支 attention → sigmoid。
- **关键数字**：Rosaceae 0.996/0.993；Rice 0.952/0.905；Arabidopsis 0.937/0.875。
- **疑问**：① ENAC S=5 还是 k=3？② `concatenated` 为何未使用？③ 0.996 是否负样本过易？
- **能否用到我的项目**：能，作为“多编码 + 双分支 + attention”的模板；需核对 ENAC 和 attention 形状。

### DPNN-ac4C / MFPred / KEGRU

- **DPNN**：ACC 83.89%、MCC 66.55%、AUROC 92.72%；双路径 + self-attention。
- **MFPred**：四编码 + Dynamic Bi-GRU + ResNet_SE；无 attention。
- **KEGRU**：k-mer + word2vec + 深层 BiGRU；无 attention。
- **共同缺口**：MFPred/KEGRU 无官方代码；DPNN 的 `SelfAtt_a_b` 需核对。

---

## Sources

1. Hong Z, Zeng X, Wei L, Liu X. *Identifying enhancer–promoter interactions with neural network based on pre-trained DNA vectors and attention mechanism.* Bioinformatics, 2020, 36(4): 1037–1043. <https://academic.oup.com/bioinformatics/article/36/4/1037/5564117>
2. EPIVAN official code. <https://github.com/hzy95/EPIVAN>
3. Hausmann F, Kurtz S. *DeepGRP: engineering a software tool for predicting genomic repetitive elements using Recurrent Neural Networks with attention.* Algorithms for Molecular Biology, 2021, 16:20. <https://almob.biomedcentral.com/articles/10.1186/s13015-021-00199-0>
4. DeepGRP official code. <https://github.com/fhausmann/deepgrp>
5. Li H, Gao W, Tang Y, Guo X. *HD-6mAPred: a hybrid deep learning approach for accurate prediction of N6-methyladenine sites in plant species.* PeerJ, 2025, 13:e19463. <https://peerj.com/articles/19463/>
6. HD-6mAPred official code. <https://github.com/gaowei-source/HD-6mAPred>
7. HD-6mAPred Zenodo. <https://zenodo.org/records/15355131>
8. Chen K, Zhu X, Wang J, et al. *MFPred: prediction of ncRNA families based on multi-feature fusion.* Briefings in Bioinformatics, 2023, 24(5): bbad303. <https://academic.oup.com/bib/article/24/5/bbad303/7248985>
9. Yuan J, Wang Z, Pan Z, Li A, Zhang Z, Cui F. *DPNN-ac4C: a dual-path neural network with self-attention mechanism for identification of N4-acetylcytidine (ac4C) in mRNA.* Bioinformatics, 2024, 40(11): btae625. <https://academic.oup.com/bioinformatics/article/40/11/btae625/7825358>
10. DPNN-ac4C official code. <https://github.com/shock1ng/DPNN-ac4C>
11. Shen Z, Bao WZ, Huang DS. *Recurrent Neural Network for Predicting Transcription Factor Binding Sites.* Scientific Reports, 2018, 8:15270. <https://www.nature.com/articles/s41598-018-33321-1>
