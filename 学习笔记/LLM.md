---
title: LLM 学习笔记
description: 按 bbycroft 小模型记下的 LLM 形状，以及 Transformer attention 与 KV cache
published: true
date: 2026-12-06T07:05:04.000Z
tags: 学习笔记, LLM
editor: markdown
dateCreated: 2026-12-06T07:05:04.000Z
---

# LLM 学习笔记

来源：[https://bbycroft.net/llm](https://bbycroft.net/llm)

这份笔记先按那个可交互的小模型，把每一层的张量形状记下来；后半部分回答 attention 为什么要拆成 Q、K、V，以及这和推理时的 KV cache 有什么关系。

玩具设定：

- 词表 `n_vocab = 3`，token 是 A、B、C
- 序列长度 `T = 11`
- 通道 `C = 48`。这是可调参数，在模型大小和效果之间折中
- 3 个注意力头，每头维度 `A = 48 / 3 = 16`

## 词表

| token | A | B | C |
| --- | --- | --- | --- |
| index | 0 | 1 | 2 |

![词表：A、B、C 对应下标 0、1、2](./assets/token-table.png)

输入是一串 token。图里前 6 格是 `C B A B B C`，下标 `2 1 0 1 1 2`，后面留空，凑满 `T = 11`。后面算注意力时，查表用到的是过去的 6 列，query 是当前时刻。

![输入序列 C B A B B C](./assets/input-sequence.png)

## Embedding

```text
Input Embed(dim: time=11 x dim: C=48)
  = Token Embed(dim: vocab=3 x dim: C=48)
  + Position Embed(dim: time=11 x dim: C=48)
```

同一个位置上，token 向量和位置向量都是 48 维，相加才是这一位的输入。

例如第 4 个位置是 B：

```text
Input Embed(time=4) = Token Embed(B) + Position Embed(4)
```

## Layer Norm

目标：让这一列的均值 `E[column] = 0`，方差 `Var[column] = 1`。

```text
Layer Norm(time=t, C=c)
  = Input Embed(t, c)
  - [E[t] / sqrt(Var[t] + epsilon)] * weight(c)
  + bias(c)
```

`epsilon` 是防止除零的小常数。`weight(c)` 和 `bias(c)` 按通道学。

## Self-Attention

### Q、K、V

每个头在自己的 16 维子空间里算注意力。

```text
Query Vector(dim: A=16, dim: time=11)
  = dot(Q Weights(A), Layer Norm(time)) + Q Bias(A)
```

某一个头的某一维、某一个时刻：

```text
Query Vector(A=a, time=t)
  = dot(Q Weights(a)(dim=C), Layer Norm(t)(dim=C)) + Q Bias(a)

dot(Q Weights(a), Layer Norm(t))
  = sum over c of Q Weights(a, c) * Layer Norm(t, c)
```

也就是 48 维逐元素相乘再求和，得到一个标量。

Key、Value 和 Query 对称，只是把 `Q Weights`、`Q Bias` 换成 `K Weights`、`K Bias` 和 `V Weights`、`V Bias`。

### 把它看成查表

普通查表是精确匹配：

```text
Table = { "key0": "value0", "key1": "value1", ... }
Table["key1"] => "value1"
```

注意力是软查表。K 是书脊，V 是书的内容，Q 是你带着的问题。匹配程度变成权重，结果是所有 value 的加权和。

![Lookup：K、V 列与 query 点积，归一化后再对 V 加权](./assets/lookup-table.png)

### 注意力矩阵

过去 6 列提供 `{K, V}`，当前时刻提供 Q。

```text
Attention matrix(dim: T=11, dim: T=11)
  = normalization( dot(Query Vector(dim: T=11), Key Vector(dim: T=11)) / sqrt(A) )
```

`sqrt(A) = sqrt(16) = 4`，所以某一对位置可以写成：

```text
Normalized Attention Matrix(t, t')
  = normalization( dot(Query Vector(t), Key Vector(t')) / 4 )
```

归一化是沿被关注的时间 `t'` 做 softmax：

```text
Normalization(t, t')
  = exp(Attention Matrix(t, t'))
  / sum over t' of exp(Attention Matrix(t, t'))
```

再用权重去混合 value：

```text
V output(dim: T=11, dim: A=16)
  = dot(Normalized Attention Matrix(dim: T=11, dim: T=11),
        Value Vector(dim: T=11, dim: A=16))
```

一个 4 个 token、4 维 embedding、投影到 2 维的玩具数例：

![Q、K、V 的小矩阵例子](./assets/qkv-toy.png)

输入 `X` 是 4 个 token，每个 4 维。三个投影 `W_Q`、`W_K`、`W_V` 的形状都是 `[2, 4]`。

```text
X = [[1, 0, 1, 0],   # token 0
     [0, 1, 0, 1],   # token 1
     [1, 1, 0, 0],   # token 2
     [0, 0, 1, 1]]   # token 3

W_Q = [[1, 0, 1, 0],
       [0, 1, 0, 1]]
W_K = [[0, 1, 1, 0],
       [1, 0, 0, 1]]
W_V = [[1, 1, 0, 0],
       [0, 0, 1, 1]]

Q = X · W_Q^T = [[2, 0],
                 [0, 2],
                 [1, 1],
                 [1, 1]]
K = X · W_K^T = [[1, 1],
                 [1, 1],
                 [1, 1],
                 [1, 1]]
V = X · W_V^T = [[1, 1],
                 [1, 1],
                 [2, 0],
                 [0, 2]]
```

token 0 的 query 是 `[2, 0]`。这个例子里每个 key 都是 `[1, 1]`，所以四个分数都是 2，softmax 之后权重都是 0.25，输出是所有 value 的平均 `[1, 1]`。token 1 的 query 是 `[0, 2]`，分数仍然全是 2，输出还是 `[1, 1]`。

Key 是退化的：随机或太平的 key 只会给出均匀 attention，并不比取平均更好。训练要靠 `W_K` 把 key 拉开，让不同 token 从不同角度看不一样，softmax 才会把权重点到相关 token 上。训练一个小模型后再做多头练习，分数会更像 `[8.3, -1.2, 12.7, 0.4]`，而不是 `[2, 2, 2, 2]`。

![token 0 与 token 1 的 attention 手算](./assets/attention-walkthrough-1.png)

![同一段手算的另一张截图](./assets/attention-walkthrough-2.png)

## 多头拼回与残差

3 个头沿 A 维拼起来，回到通道维：

```text
V output(dim: T=11, dim: 3A=48)
```

再投回 C：

```text
Attention Output(dim: T=11, dim: C=48)
  = dot(V output(dim: T=11, dim: C=48),
        Projection Weights(dim: C=48, dim: C=48))
  + Projection Bias(dim: C=48)

Attention Residual(dim: T=11, dim: C=48)
  = Input Embed(dim: T=11, dim: C=48)
  + Attention Output(dim: T=11, dim: C=48)
```

残差是子层输出和子层输入逐元素相加。

## MLP

```text
MLP Layer Norm(dim: T=11, dim: C=48)
  = LayerNorm(Attention Residual(dim: T=11, dim: C=48))

MLP(dim: T=11, dim: 4*C)
  = dot(MLP Layer Norm, MLP Weights(dim: C=48, dim: 4*C))
  + Bias(dim: 4*C)
```

例如一个位置上的一个隐藏单元：

```text
MLP(4, 1) = dot(MLP Layer Norm(4, :), MLP Weights(:, 1)) + Bias(1)
```

激活：

```text
ReLU(x) = max(0, x)
GeLU(x) = x * sigmoid(x)
```

GeLU 是高斯误差线性单元。负值还留一点梯度，用来缓解神经元死亡。

投回 C，再加残差：

```text
MLP Result(dim: T=11, dim: C=48)
  = dot(GeLU(MLP(dim: T=11, dim: 4*C)),
        MLP Projection Weights(dim: 4*C, dim: C))
  + MLP Projection Bias(dim: C)

MLP Residual(dim: T=11, dim: C=48)
  = Attention Residual(dim: T=11, dim: C=48)
  + MLP Result(dim: T=11, dim: C=48)
```

每一层到底在做什么，很难指到一个具体功能。大体上，靠前的层学低层特征和模式，靠后的层学更高层的抽象和关系。放到语言上：低层更接近语法、句法和简单的词搭配，高层更接近语义关系、篇章结构和依赖上下文的意思。

## Softmax 与 LM Head

```text
Logits(dim: T=11, dim: n_vocab=3)
  = dot(Layer Norm, LM Head Weights(dim: C=48, dim: n_vocab=3))
  + LM Head Bias(dim: n_vocab=3)

Softmax(x) = exp(x_i - max_j x_j) / Σ_j exp(x_j - max_j x_j)

Logits Softmax(dim: T=11, dim: n_vocab=3)
  = softmax(Logits(dim: T=11, dim: n_vocab=3))
```

Softmax 有一个有用的性质：所有输入加上同一个常数，结果不变。所以先减去最大值，让最大的 logit 变成 0，避免指数溢出。

## Transformer 基础

### Attention 去掉了哪个瓶颈

要解释的是：attention 为什么存在，它从更早的序列模型里拿掉了什么。

RNN、LSTM 必须把整段历史压进一个固定维度的隐藏状态，再一个时间步一个时间步往前传。这是一个固定大小的信息瓶颈。序列再长，每一步也只能靠这一个有限容量的向量带走全部过去。

核心想法：并不是每个 token 对每个决策都一样重要。

- `She sat by the river bank` 里的 bank，信息量最大的是 river。
- `I deposited money at the bank` 里的同一个 bank，信息量最大的是 money 和 deposited。

所谓“对的上下文”取决于输入。Attention 把这件事做成：每个输出位置，对每个输入位置的表示做加权组合，权重由数据算出来。

没有隐藏状态瓶颈，也没有信息必须挺过一连串覆写。每个位置都能直接去读任意另一个位置。

### 从“一个 query 对很多 key”推出公式

想象带着一个问题走进图书馆。问题是 query。书架上有很多书，书脊是标题，封面里面是内容。

1. 扫书脊（keys），看哪些标题和 query 最相关。这时还没读内容（values），只是拿问题和书脊比。
2. 按匹配程度决定每本书分到多少注意力。
3. 取下相关的书，按感兴趣的程度读内容。完全匹配的读完，勉强相关的扫一眼，不相关的忽略。
4. 带走的“答案”是读过的书按相关性加权后的混合摘要。

三个性质：

- 标题和内容不是一回事。一本讲 river ecology 的书，标题可以是 "Riparian Systems"。标题匹配（"river bank?" → "riparian!"）和读内容是两步。所以 **key ≠ value**，哪怕它们说的是同一本书。
- query 只属于你。两个人站在同一座图书馆，关注的书不同。query 跟位置走，每个 token 有自己的 query。
- 你不是只读最匹配的那一本，而是按相关性每本都读一点。匹配很差的书也贡献一点。这就是 softmax：权重可以很小，但不是零。

### 为什么一个 token 要有三套向量

为什么不能用同一个 embedding 同时当 Q、K、V？因为这三组关系不对称：

- 一个 token 在别人那里找什么（Q），和它提供给别人来匹配的东西（K），不是一回事。
- 它拿出来供匹配的东西（K），和它被选中之后交出去的内容（V），也不是一回事。

`river bank` 里的 bank：

- 作为 query，它在找能消歧的上下文：金融，还是地理？
- 作为 key，它把自己交出去当匹配目标：如果你的 query 和钱或地理有关，可以看我。
- 作为 value，它带着别人关注它时会取走的信息：词义、词性、语义内容。

三个角色要三个向量子空间。共用一个 embedding 会把它们搅在一起，模型只能折中。同一份输入做三个可学习投影，就可以一个子空间负责匹配，另一个子空间负责把内容交出去。

### Attention 不对称

`Q · K^T` 不是对称矩阵。token A 对 token B 的注意力，可以和 B 对 A 差很多。

```text
score(i, j) = Q[i] · K[j]    # 一般情形
Q[j] · K[i] = score(j, i)    # 不等于 score(i, j)
```

![score(i, j) 与 score(j, i) 一般不相等](./assets/score-asymmetry.png)

Q 和 K 来自同一输入上两套不同的矩阵，所以 `Q[i]` 和 `K[i]` 是不同的向量。不对称是写在公式里的。

这有用。在 `She picked up the book that her teacher had recommended` 里，book 可能很强地回头看 teacher，好确定是谁的书；teacher 不一定要看 book，它已经知道自己是什么。模型可以学这种单向依赖，因为结构没有强迫注意力对称。

### KV cache

训练时几乎无所谓、推理时非常要紧的一点：

- 序列处理完之后，每个 token 的 K 和 V 就固定了。decode 下一个 token 时，它们不变。
- 新 token 的 Q 每一步都变，因为每一步都是一次新的查询。

所以自回归 decode 时，每步重算 Q，但 K、V 从缓存里拿，不必对每个过去的 token 再算一遍 `W_K · x` 和 `W_V · x`。

这就是 KV cache。它是大语言模型推理里最重要的数据结构，也是 Q、K、V 要做成独立投影、而不是揉成一个向量的原因。如果过去 token 的 key 和 value 不能预先算好，每个新 token 都要做 `O(N²)` 的工作，4k 上下文的对话就跑不出能接受的延迟。

4k 上下文的 Qwen3-4B，一条序列的 KV cache：

```text
2 (K and V) × 36 layers × 8 KV heads × 128 head_dim × 4096 positions × 2 bytes (FP16)
≈ 576 MB
```

![Qwen3-4B、4k 上下文的 KV cache 大约 576 MB](./assets/kv-cache-bytes.png)

每个 decode token 都要读这块缓存。它是整条 decode 路径上第二大的带宽，只比权重本身小。阶段 5 的推理讲座会花很多时间讲它，见 Edge LLM Inference Internals §5。

> **为什么存在三向量设计**
>
> Q/K/V 不是架构上的怪癖。它让长上下文推理在成本上做得动。“Q 每步重算”和“K、V 可以跨步缓存”之间的不对称，就是 GPT 这一级的模型能接着对话、而不必把过去全部重算一遍的原因。

一个 query 对一整表 K、V 的计算，写成：

```python
def attention_one_query(q, K, V):
    """
    q: [d_k]        one query vector   (e.g., from the current token)
    K: [n, d_k]     n key vectors      (one per past token)
    V: [n, d_v]     n value vectors    (one per past token, paired with K)
    returns: [d_v]  a weighted blend of values
    """
    scores = K @ q          # [n]  one score per (q, k_j) pair
    weights = softmax(scores)  # [n]  non-negative, sum to 1
    return weights @ V      # [d_v] weighted sum of values
```

![attention_one_query：一个 query 对缓存的 K、V 做加权](./assets/attention-one-query.png)

## 接下来要能做到

- 用大约 30 行 PyTorch 实现 self-attention。
- 画出 multi-head attention，并说清每个 head 可以专门负责什么。
- 在流水线里放对 causal mask 和 padding mask。
- 看 block 图能分出 self-attention 和 cross-attention。
- 读懂一个 Transformer block 的完整前向，并能对上 BERT、GPT、T5、Llama、Qwen。
