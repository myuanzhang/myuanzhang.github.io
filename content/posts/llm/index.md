---
title: "逐步理解并实现 Self-Attention"
date: 2026-12-27
draft: false
tags: ["Self-Attention", "Attention", "Transformer", "PyTorch", "深度学习"]
description: "从 RNN 与 Bahdanau Attention 出发，逐步计算 Self-Attention、Q/K/V、缩放点积、Causal Mask 和多头注意力，并给出 PyTorch 实现。"
math: true
---

2017年，Google发表了论文[Attention Is All You Need](https://arxiv.org/abs/1706.03762)，提出了Transformer架构。如今主流的大语言模型（Large Language Model，LLM）大多建立在Transformer或其变体之上。

从论文的名字就可以看出，Attention（注意力机制）是这项工作的核心。Transformer中的Attention是什么？我们经常听到的Self-Attention（自注意力）又是什么？

本文将从Attention的发展历史入手，逐步介绍Self-Attention的工作原理，并通过代码从底层实现这一机制，理解它如何让模型学习文本中不同Token之间的关系。

## 一、为什么需要Self-Attention？

Self-Attention，顾名思义，就是自注意力。它到底是什么意思？为什么大语言模型需要它？

要理解这个问题，我们不妨先回到Transformer出现之前，看看当时的语言模型是如何处理文本的。

假设我们要开发一个机器翻译模型，将英文翻译为中文。由于不同语言之间的语法结构和表达习惯存在差异，我们不能简单地将英文句子中的每个单词逐个替换成中文。模型需要结合上下文，理解不同单词之间的关系，才能生成符合中文表达习惯的译文。

![1](1.jpeg)

在Transformer出现之前，一种常见的机器翻译方案是采用Encoder-Decoder（编码器-解码器）架构，并使用循环神经网络（Recurrent Neural Network，RNN）实现。

RNN的特点是按照顺序处理数据，契合语言的天然顺序性。处理文本时，模型会逐个处理输入Token，并在每一步更新隐藏状态（Hidden State）。隐藏状态可以理解为模型在当前处理位置积累的上下文信息。

在典型的RNN Encoder-Decoder架构中，整个过程分为两步。

1. 编码阶段。

   Encoder按顺序处理输入句子中的每个Token，每处理一个Token，都会结合当前Token的输入和上一个时间步的隐藏状态，生成一个新的隐藏状态。处理完整个句子后，传统的Encoder-Decoder模型会使用最后一个隐藏状态作为整个输入句子的固定长度表示，即Context Vector。

2. 解码阶段。

   Decoder接收Encoder提供的Context Vector，然后逐步生成目标句子。每一步生成一个Token，同时更新自己的隐藏状态，再根据当前状态预测下一个Token。

简单来说，Encoder负责理解输入句子，Decoder负责根据Encoder提供的信息生成翻译结果。

问题在于，Encoder需要将整个输入句子的信息压缩到一个固定长度的向量中。

在这种架构下，Decoder在生成目标句子时，主要依赖Encoder最后传递过来的Context Vector，而无法直接访问Encoder在处理输入序列时生成的各个中间隐藏状态。

当输入句子较长时，模型需要通过一个固定长度的向量保留整个句子的信息，这增加了信息丢失的风险，也使模型难以有效捕捉相距较远的词语之间的依赖关系。因此，传统RNN在短句翻译上表现尚可，但面对长文本和复杂依赖关系时往往力不从心。

![2](2.jpeg)

### 1.1 Bahdanau Attention，让 Decoder 按需获取输入信息

针对RNN Encoder-Decoder架构中存在的信息瓶颈问题，2014年，Dzmitry Bahdanau、Kyunghyun Cho和Yoshua Bengio在论文 [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) 中提出了一种Attention机制，后来被称为Bahdanau Attention，也叫加性注意力（Additive Attention）。

Bahdanau Attention改变了Encoder和Decoder之间传递信息的方式。Encoder不再只向Decoder提供最后一个隐藏状态，而是保留处理输入序列时每个位置生成的隐藏状态。Decoder在生成每一个目标Token时，可以根据当前的隐藏状态，计算输入序列中各个位置的注意力权重，再对这些隐藏状态进行加权汇总。

这样，Decoder就能够在生成不同Token时，动态获取输入句子中与当前翻译任务相关的信息，而不必完全依赖一个固定长度的Context Vector。

![3](3.jpeg)

### 1.2 从Attention到Self-Attention

Bahdanau Attention让Decoder能够按需获取输入序列中不同位置的信息。顺着这个思路，研究人员进一步提出：**如果序列中的每个位置都能直接关注其他所有位置，主动获取与自己相关的信息，会怎么样？**

回到文章开头提到的2017年论文Attention Is All You Need，Google研究团队在论文中彻底抛弃RNN，直接以Attention为核心构建整个序列转换模型。这就是Transformer架构。

Transformer延续了Encoder-Decoder的整体框架，但改变了内部处理序列的方式。它在Encoder和Decoder中引入了Self-Attention，让同一个序列内部的不同位置能够相互关注。同时，Decoder还保留了一种连接Encoder和Decoder的Attention，称为Encoder-Decoder Attention（也叫Cross-Attention）。

两者的分工非常明确。Cross-Attention（与早期的Bahdanau Attention一脉相承），解决的是跨序列问题，即输出序列如何获取输入序列的信息。 Self-Attention解决的是序列内部问题，即同一个序列中的不同位置如何相互关注、交换信息。

例如，在下面这个句子中，

```
The animal didn't cross the street because it was too tired.
```

要理解 `it` 指代什么，模型就不能只看 `it` 这个词本身，还需要结合句子中的其他词，尤其是 `animal`。

通过Self-Attention，`it` 所在的位置可以直接关注 `animal` 所在的位置，并根据注意力权重获取相关信息，从而形成包含上下文信息的表示。

这种机制带来了两个关键变化。

一是序列中相距较远的位置也可以直接建立联系，不必像RNN一样通过中间位置逐步传递信息。二是在训练阶段，同一层中各个位置的注意力计算可以通过矩阵运算并行完成，不再需要按照Token的顺序逐个计算隐藏状态。

因此，Self-Attention成为了Transformer的核心组件之一，也是现代大语言模型的重要基石。

接下来，我们就从一个具体的计算过程开始，看看Self-Attention究竟如何计算不同Token之间的注意力权重，以及如何利用这些权重更新每个Token的表示。


---

## 不带可训练权重的自注意力（Self-Attention）

在深入大语言模型中的完整自注意力（Self-Attention）机制之前，我们先从一个简化版本入手。

在这个简化版本中，我们不引入额外的可训练权重，而是直接使用Token的嵌入向量（Embedding Vector）计算注意力。通过这个例子，我们可以先理解自注意力如何计算Token之间的关联程度，以及如何根据这种关联聚合上下文信息。

### 1. 从嵌入向量到上下文向量

下图展示了如何计算句子 *The star shines above the star* 中第2个Token，即第一个`star`的上下文向量（Context Vector）。

![4](4-context-vector-corrected.png)

在这个例子中，我们将每个单词视为一个Token，并使用一个\(d\)维的嵌入向量来表示它。简单来说，嵌入向量就是把Token转换为模型能够计算的数值向量，用来表示这个词本身的含义。

然而，同一个单词在不同语境中可能具有不同的含义。例如，`star` 既可以指天上的星星，也可以指明星。

仅凭 `star` 的嵌入向量，模型还无法区分它在当前句子中具体表达哪种含义。为了结合上下文理解 `star`，我们需要通过自注意力机制，将序列中其他Token的信息融入它的向量表示中。

这个融合了上下文信息的向量，我们称之为**上下文向量（Context Vector）**。

因此，自注意力的目标是，对于输入序列中每个Token的输入向量\(x^{(i)}\)，计算一个对应的上下文向量\(z^{(i)}\)。

为了便于理解，我们先以计算第一个`star`的上下文向量\(z^{(2)}\)为例。

假设每个Token都使用一个三维嵌入向量表示，输入序列可以使用以下PyTorch代码表示。

```python
import torch
inputs = torch.tensor(
  [[0.2, 0.1, 0.6],		# The     x⁽1⁾
   [0.7, 0.5, 0.2],		# star    x⁽2⁾
   [0.3, 0.9, 0.4],		# shines  x⁽3⁾
   [0.6, 0.2, 0.8],		# above   x⁽4⁾
   [0.2, 0.1, 0.6],		# the		  x⁽5⁾
   [0.7, 0.5, 0.2]]		# star    x⁽6⁾ 
)

print(inputs.shape)
# torch.Size([6, 3])
```

这里的嵌入向量是为了演示计算过程而设定的数值。输入张量 `inputs` 的形状为 `(6, 3)`，其中6表示序列长度，3 表示每个Token的嵌入维度。

接下来，我们分三个步骤计算\(x^{(2)}\)对应的上下文向量\(z^{(2)}\)。

1. 计算注意力分数（Attention Scores）：衡量\(x^{(2)}\)与序列中每个Token的关联程度。
2. 归一化为注意力权重（Attention Weights）：将注意力分数转化为总和为1的概率分布。
3. 加权求和：按注意力权重对所有输入向量进行加权组合，得到最终的上下文向量\(z^{(2)}\)。

### 2. 计算注意力分数

计算自注意力的第一步，是确定当前Token与序列中各个Token之间的关联程度，得到的中间结果称为注意力分数（Attention Score），用小写希腊字母ω表示。

我们使用输入向量之间的点积（Dot Product）来计算注意力分数，也就是将两个向量的对应元素逐位相乘后再求和。

以第二个Token \(x^{(2)}\)为例，我们将它作为查询向量（Query Vector）（即当前需要汇聚序列上下文信息的目标向量），依次与序列中的每一个输入向量计算点积，包括它自身。

![simple-self-attention](simple-self-attention.jpeg)





对于任意两个输入向量 \(x^{(i)}\) 和 \(x^{(j)}\)，其注意力分数为 \(\omega_{ij}=x^{(i)}\cdot x^{(j)}\)。其中，\(i\) 表示当前查询向量的位置，\(j\) 表示与其计算点积的输入向量的位置。

对于查询向量 \(x^{(2)}\)=[0.7,0.5,0.2]，与序列中前三个输入向量之间的注意力分数的计算过程如下。

\[ \begin{aligned} \omega_{21}&=0.7\times0.2+0.5\times0.1+0.2\times0.6\\ &=0.31 \end{aligned} \]

\[ \begin{aligned} \omega_{22}&=0.7\times0.7+0.5\times0.5+0.2\times0.2\\ &=0.78 \end{aligned} \]

\[ \begin{aligned} \omega_{23}&=0.7\times0.3+0.5\times0.9+0.2\times0.4\\ &=0.74 \end{aligned} \]

依次计算序列中剩余的输入向量，即可得到 \(x^{(2)}\) 对应的完整注意力分数向量。

\[ \boldsymbol{\omega}_2=[0.31,0.78,0.74,0.68,0.31,0.78] \]

对应的 PyTorch 实现如下。

```python
query = inputs[1]  # star  x⁽²⁾
atten_scores = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    atten_scores[i] = torch.dot(x_i, query)
print(atten_scores)
# 输出：tensor([0.3100, 0.7800, 0.7400, 0.6800, 0.3100, 0.7800])
```

**为什么使用点积计算注意力分数？**

通过嵌入，离散的Token被转换为连续的向量表示。计算两个向量的点积，会得到一个标量。

我们可以从几何意义上理解点积：

\[ a\cdot b=\|a\|\|b\|\cos\theta \]

其中，\(\|a\|\) 和 \(\|b\|\) 分别表示两个向量的长度，\(\theta\) 表示它们之间的夹角。

举个二维向量的例子。

![image-20261227133410249](image-20261227133410249.png)

| 示例 | 向量a  | 向量b  | 点积 |
| ---- | ------ | ------ | ----- |
| ①    | [1, 1] | [2, 2] | 4     |
| ②    | [1, 1] | [2, 0] | 2     |
| ③    | [1, 1] | [3, 3] | 6     |

可以看出，点积的大小同时取决于两个向量的长度和方向。在两个向量的长度保持不变时，夹角越小，点积就越大。

在自注意力机制中，我们使用点积来衡量Token之间的关联程度。注意力分数越高，表示在当前计算方式下，查询向量与对应输入向量的匹配程度越高。

此外，点积还有一个计算上的优势，当输入序列包含多个Token时，我们可以通过矩阵乘法一次性计算所有Token之间的注意力分数，而不必逐对计算。

不过，原始的注意力分数还不能直接作为每个Token在上下文向量中的权重。这些分数可能为负数，也没有经过归一化，既不具备概率分布的形式，也无法直接表示各个Token对上下文向量的相对贡献。

（这里说的归一化是指将任意实数分数转换为 0～1 之间的权重，并使所有权重之和为 1。这样就可以将注意力权重作为加权求和的系数，计算上下文向量。）

接下来，我们需要将这些注意力分数转化为注意力权重。

### 3. 从注意力分数到注意力权重

计算得到 \(x^{(2)}\) 与序列中所有输入向量的注意力分数 \(\boldsymbol{\omega}_2\) 之后，我们需要将这些注意力分数进行归一化，得到注意力权重（Attention weight）。我们使用希腊字母 \(\alpha\) 表示注意力权重。

![simple-self-attention-weight](simple-self-attention-weight-corrected.jpeg)

计算得到的注意力权重，有以下两个特点：

- 每个权重均为非负数
- 所有权重之和为1

这样，我们就可以将注意力权重理解为一个概率分布，用来描述在计算当前Token的上下文向量时，各个输入向量所占的相对权重。

**3.1 简单归一化**

对于当前示例，由于所有注意力分数都是正数，我们可以先采用一种简单的归一化方法：将每个注意力分数除以所有注意力分数之和。

\[ \alpha_{ij}=\frac{\omega_{ij}}{\sum_{k=1}^{T}\omega_{ik}} \]

其中，\(T\) 表示输入序列的长度，\(\alpha_{ij}\) 表示第 \(i\) 个 Token 对第 \(j\) 个 Token 的注意力权重。

```python
atten_weights = atten_scores / atten_scores.sum()
print("Attention weights: ", atten_weights)
print("Sum: ", atten_weights.sum())

# Attention weights:  tensor([0.0861, 0.2167, 0.2056, 0.1889, 0.0861, 0.2167])
# Sum:  tensor(1.) # 注意力权重输出之和为1
```

通过这种方式，我们得到了总和为1的注意力权重。

但这种归一化方法存在一个问题，注意力分数可能为负数，而直接除以总和并不能保证得到的权重始终为非负数。此外，当所有分数之和为 0 时，还会出现除零问题。

因此，在实际的自注意力机制中，我们通常使用Softmax函数对注意力分数进行归一化。

**3.2 使用Softmax计算注意力权重**

Softmax函数可以将一个实数向量 \(\mathbf{z}=[z_1,z_2,\dots,z_K]\) 转换为一个概率分布向量 \(\mathbf{p}=[p_1,p_2,\dots,p_K]\)，广泛应用于神经网络的多分类输出层与注意力机制中。

其计算公式为：

\[ \operatorname{softmax}(z_i)= \frac{\exp(z_i)}{\sum_{j=1}^{K}\exp(z_j)} \]

它的计算过程可以分为两步：

1. 指数变换：对每个输入值进行自然指数（e = 2.71828182845904523536 .…）运算，将其转换为正数。
2. 求和归一化：将每个指数运算的结果除以所有结果之和，得到归一化后的权重。

因此，即使原始分数中包含负数，Softmax也能在数学上保证输出权重均为正数，且总和为 1。此外，指数运算会放大不同分数之间的差异，输入分数越大，最终分配到的权重也越高。

我们可以先动手实现一个简单的Softmax函数：

```python
def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)
  
atten_weights = softmax_naive(atten_scores)
print("Attention weights: ", atten_weights)
print("Sum: ", atten_weights.sum())

# Attention weights:  tensor([0.1222, 0.1955, 0.1878, 0.1769, 0.1222, 0.1955])
# Sum:  tensor(1.0000)

```

可以看到，经过Softmax计算后，所有注意力权重之和同样为1。

与前面直接除以总和的归一化方法相比，Softmax不仅能妥善处理负数，还会改变不同分数之间的相对比例。在同一组Softmax输出中，注意力分数越高，对应的权重越大。

需要注意的是，我们上面实现的`softmax_naive`仅用于演示原理，便于理解。在实际计算中，当输入值过大或过小时，指数运算很容易引发数值上溢（Overflow）或下溢（Underflow）。一种标准的数值稳定性处理方法，是在取指数之前，先将所有输入值减去其中的最大值：

\[ \operatorname{softmax}(z_i)= \frac{\exp(z_i-\max(\mathbf{z}))} {\sum_{j=1}^{K}\exp(z_j-\max(\mathbf{z}))} \]

由于分子和分母中的每一项都减去了同一个常数（相当于上下同除以 \(\exp(\max(\mathbf{z}))\)），这种变换不会改变 Softmax 的数学结果，却能将最大指数限制为 0，从而有效避免指数运算上溢，并保证分母不为零。

在实际开发中，我们通常直接使用经过底层优化的PyTorch内置函数 `torch.softmax()`。

```python
atten_weights = torch.softmax(atten_scores, dim=0)
print("Attention weights: ", atten_weights)
print("Sum: ", atten_weights.sum())

# Attention weights:  tensor([0.1222, 0.1955, 0.1878, 0.1769, 0.1222, 0.1955])
# Sum:  tensor(1.)
```

可以看到，PyTorch提供的Softmax函数与我们自行实现的版本得到了完全一致的结果。

### 4. 计算上下文向量

现在，我们已经得到了查询向量 \(x^{(2)}\) 对序列中所有输入向量的注意力权重，接下来，就可以利用这些权重计算 \(x^{(2)}\) 对应的上下文向量 \(z^{(2)}\)。

具体来说，我们将每个输入向量乘以其对应的注意力权重，再将所有结果相加求和。
$$
z^{(2)}=\sum_{j=1}^{T}\alpha_{2j}x^{(j)} \notag
$$
其中，\(T\) 表示输入序列的长度，\(\alpha_{2j}\) 表示查询向量对第\(j\)个输入向量的注意力权重。将其展开为6个Token的计算形式：

\[ \begin{aligned} z^{(2)}={}&\alpha_{21}x^{(1)} +\alpha_{22}x^{(2)}\\ &+\alpha_{23}x^{(3)} +\alpha_{24}x^{(4)}\\ &+\alpha_{25}x^{(5)} +\alpha_{26}x^{(6)} \end{aligned} \]

![context_vector_2](context_vector_2-corrected.jpeg)

对应的PyTorch实现如下。

```python
context_vector_2 = torch.zeros(query.shape)
for x, x_i in enumerate(inputs):
    context_vector_2 += atten_weights[x] * x_i
print(context_vector_2)

# tensor([0.4850, 0.4243, 0.4414])
```

最终，我们得到了第一个 `star` 对应的上下文向量：

\[ z^{(2)}=[0.4850, 0.4243, 0.4414] \]

与原始嵌入向量 \(x^{(2)}=[0.7,0.5,0.2]\) 相比，上下文向量的每一个维度都发生了变化。这是因为，上下文向量 \(z^{(2)}\) 不再仅仅由 `star` 自身的嵌入向量决定，而是融合了整个输入序列中向量按不同权重共同计算得到的动态表示。

至此，我们就完成了输入序列中单个Token的自注意力计算。

### 5. 计算整个序列的上下文向量

前面我们只计算了第一个 `star` 对应的上下文向量 \(z^{(2)}\)。实际上，对于输入序列中的每个Token，我们都可以将其作为查询向量，重复执行相同的三个步骤：

1. 计算注意力分数：计算该查询向量与序列中所有输入向量的点积。
2. 计算注意力权重：使用Softmax将注意力分数归一化为概率分布。
3. 计算上下文向量：按注意力权重对所有输入向量加权求和。

对于本文中包含6个Token的输入序列，我们需要一次性计算出对应的6个上下文向量。

![attention_weight_matrix](attention_weight_matrix.jpeg)

**5.1 计算注意力分数矩阵**

首先，需要计算序列中任意两个输入向量之间的点积。使用双层`for`循环，可以直观地实现这一过程。

```python
num_tokens = inputs.shape[0]
atten_scores = torch.empty(num_tokens, num_tokens)
for i, x_i in enumerate(inputs):
    for j, x_j in enumerate(inputs):
        atten_scores[i, j] = torch.dot(x_i, x_j)
print(atten_scores)
# 输出：
# tensor([[0.4100, 0.3100, 0.3900, 0.6200, 0.4100, 0.3100],
#         [0.3100, 0.7800, 0.7400, 0.6800, 0.3100, 0.7800],
#         [0.3900, 0.7400, 1.0600, 0.6800, 0.3900, 0.7400],
#         [0.6200, 0.6800, 0.6800, 1.0400, 0.6200, 0.6800],
#         [0.4100, 0.3100, 0.3900, 0.6200, 0.4100, 0.3100],
#         [0.3100, 0.7800, 0.7400, 0.6800, 0.3100, 0.7800]])
```

最终得到一个形状为（6, 6）的注意力分数矩阵。其中，每一行对应一个查询向量，每一列对应一个参与点积计算的输入向量。例如，矩阵中第二行、第三列的元素 `0.7400`，就表示 \(x^{(2)}\) 与 \(x^{(3)}\) 之间的注意力分数。

在实际编写代码时，我们不需要显式使用低效的双层循环，通过一次矩阵乘法即可完成相同的计算。

```python
atten_scores = inputs @ inputs.T
print(atten_scores)
# 输出：
# tensor([[0.4100, 0.3100, 0.3900, 0.6200, 0.4100, 0.3100],
#         [0.3100, 0.7800, 0.7400, 0.6800, 0.3100, 0.7800],
#         [0.3900, 0.7400, 1.0600, 0.6800, 0.3900, 0.7400],
#         [0.6200, 0.6800, 0.6800, 1.0400, 0.6200, 0.6800],
#         [0.4100, 0.3100, 0.3900, 0.6200, 0.4100, 0.3100],
#         [0.3100, 0.7800, 0.7400, 0.6800, 0.3100, 0.7800]])
```

其中，`@` 表示矩阵乘法，`inputs.T` 表示输入矩阵的转置。

从矩阵维度变化来看：

\[ \underbrace{X}_{6\times3} \underbrace{X^\top}_{3\times6} = \underbrace{\Omega}_{6\times6} \]

矩阵乘法中结果矩阵的每个元素，恰好对应两个输入向量之间的点积。使用矩阵乘法得到的结果与双层`for`循环完全一致，但矩阵乘法能够调用PyTorch底层经过高度优化的线性代数库，并在GPU上并行计算，执行效率远高于Python循环。

**5.2 计算注意力权重矩阵**

得到注意力分数矩阵之后，接下来调用Softmax函数将其归一化为注意力权重矩阵。

```python
atten_weights = torch.softmax(atten_scores, dim=-1)

print(atten_weights)

# tensor([[0.1660, 0.1502, 0.1627, 0.2048, 0.1660, 0.1502],
#         [0.1222, 0.1955, 0.1878, 0.1769, 0.1222, 0.1955],
#         [0.1230, 0.1746, 0.2404, 0.1644, 0.1230, 0.1746],
#         [0.1491, 0.1583, 0.1583, 0.2269, 0.1491, 0.1583],
#         [0.1660, 0.1502, 0.1627, 0.2048, 0.1660, 0.1502],
#         [0.1222, 0.1955, 0.1878, 0.1769, 0.1222, 0.1955]])
```

这里说明一下 `torch.softmax()` 中的 `dim` 参数，它指定了Softmax沿着张量的哪个维度进行计算。

在当前示例中，`atten_scores` 是一个形状为 `(6, 6)` 的二维张量。设置 `dim=-1`，表示沿着最后一个维度进行归一化，即对矩阵的每一行分别执行Softmax。

这样，每个查询向量都会得到一组独立的注意力权重，并且每一行的权重之和均为 1。

可以通过下面的代码验证。

```python
print(atten_weights.sum(dim=-1))

# tensor([1., 1., 1., 1., 1., 1.])
```

**5.3 计算所有Token的上下文向量**

最后，将注意力权重矩阵与输入矩阵相乘，一次性计算出整个序列所有Token的上下文向量

```python
context_vector = atten_weights @ inputs
print(context_vector)

# 输出：
# tensor([[0.4484, 0.3708, 0.4882],
#         [0.4850, 0.4243, 0.4414],
#         [0.4644, 0.4484, 0.4451],
#         [0.4649, 0.3760, 0.4871],
#         [0.4484, 0.3708, 0.4882],
#         [0.4850, 0.4243, 0.4414]])
```

从矩阵维度来看：

\[ \underbrace{A}_{6\times6} \underbrace{X}_{6\times3} = \underbrace{Z}_{6\times3} \]

其中：

- \(A\) 为注意力权重矩阵。
- \(X\) 为输入嵌入向量矩阵。
- \(Z\) 为上下文向量矩阵。

这一步矩阵乘法，相当于把前面针对单个Token的加权求和同时扩展到了所有Token，输出矩阵的每一行就对应一个Token的上下文向量。可以看到，输出矩阵的第二行 `tensor([0.4850, 0.4243, 0.4414])` 与我们前面通过循环单独计算的 \(z^{(2)}\) 完全一致。


---

## 带可训练权重的Self-Attention

在第 2 章的简化版本中，我们直接使用输入向量计算注意力分数，经过 Softmax 归一化后，再对输入向量加权求和，得到每个位置的上下文向量。

在这个过程中，输入向量既用于计算注意力分数，也用于提供最终被汇总的内容。注意力机制本身还没有引入可训练的参数。

本章将在这一计算流程中引入三个可训练的投影矩阵 \(W_Q\)、\(W_K\)、\(W_V\)，分别将输入向量转换为 Query、Key 和 Value。

**与第 2 章相比，计算流程只有一个关键变化：先将输入向量转换为 Query、Key 和 Value，再计算注意力。** 后续的点积、Softmax 和加权求和操作保持不变。

### 1. 为什么需要 Query、Key、Value

回顾第 2 章的计算过程，每个输入向量实际上承担了三种不同的角色：

- **发起匹配：** 使用当前位置的输入向量，与其他位置的输入向量计算点积。
- **参与匹配：** 作为其他位置的输入向量被匹配，参与注意力分数的计算。
- **提供内容：** 根据注意力权重，将各个位置的输入向量加权求和。

在 Self-Attention 中，我们分别将这三种角色对应的向量称为 **Query（查询向量）、Key（键向量）和 Value（值向量）**，并用 \(q\)、\(k\)、\(v\) 表示。

在第 2 章的简化版本中，由于我们没有对输入向量进行额外的转换，因此，对于第 \(i\) 个位置，其 Query、Key 和 Value 都等于该位置的输入向量 \(x^{(i)}\)：

\[ q^{(i)}=k^{(i)}=v^{(i)}=x^{(i)} \]

![Query、Key、Value 分别承担的角色](qkv-three-roles.png)

这种设计存在两个限制。

**首先，匹配信息与聚合内容没有分离。**

当我们计算第 \(i\) 个位置对第 \(j\) 个位置的注意力时，向量 \(x^{(j)}\) 既用于计算匹配分数，又作为最终被加权求和的内容。

但用于判断两个位置是否相关的信息，不一定就是我们希望从另一个位置提取的信息。我们希望模型能够分别学习如何匹配信息，以及如何表示被聚合的内容。

**其次，注意力机制无法学习如何匹配。**

在简化版本中，两个位置的注意力分数直接由输入向量的点积决定。如果输入向量保持不变，那么无论面对什么任务，计算出的分数都相同。

我们希望模型能够通过训练调整匹配方式，使不同的特征在注意力计算中发挥不同的作用。例如，在处理一个句子时，模型可以学习如何利用与语法关系相关的特征来计算注意力分数。

为此，我们引入三个可训练的投影矩阵 \(W_Q\)、\(W_K\)、\(W_V\)，将同一个输入向量转换为三个不同的向量。

| 向量              | 生成方式       | 在注意力中的作用                          |
| ----------------- | -------------- | ----------------------------------------- |
| Query \(q^{(i)}\) | \(x^{(i)}W_Q\) | 第 \(i\) 个位置用于匹配其他位置的查询向量 |
| Key \(k^{(j)}\)   | \(x^{(j)}W_K\) | 第 \(j\) 个位置用于与 Query 匹配的向量    |
| Value \(v^{(j)}\) | \(x^{(j)}W_V\) | 第 \(j\) 个位置参与加权求和的内容向量     |

![W_Q、W_K、W_V 分别生成 Query、Key、Value](qkv-projection.png)

同一个输入向量经过三个不同的投影矩阵，生成用于不同计算环节的向量。

这三个矩阵的参数在训练过程中不断更新。通过这种方式，模型可以分别学习用于计算注意力分数的特征，以及用于构建上下文向量的特征。

**Query、Key、Value 的命名**

Query、Key、Value 的命名借鉴了信息检索和数据库中的概念。Query 类似于查询请求，Key 类似于用于匹配的键，Value 则类似于匹配后需要获取的内容。

在 Attention 中，这个类比对应着具体的计算过程：Query 与各个 Key 做点积，得到匹配分数；分数经过 Softmax 后形成注意力权重；最后使用这些权重对 Value 加权求和。

在 Self-Attention 中，Query、Key、Value 都由同一个输入序列生成。而在典型的 Cross-Attention 中，Query 来自一个序列，Key 和 Value 来自另一个序列。

**先分清两类“权重”**

在继续计算之前，有必要区分本章中两种容易混淆的权重：

- **权重参数（Weight Parameters）**：指 \(W_Q\)、\(W_K\)、\(W_V\) 中的参数。它们是模型的一部分，在训练过程中由优化器更新。
- **注意力权重（Attention Weights）**：指 \(\alpha_{ij}\)，表示第 \(i\) 个位置在汇总信息时分配给第 \(j\) 个位置的权重。它由当前输入经过 Query、Key 匹配和 Softmax 计算得到。

两者的区别在于，前者是模型通过训练学到并保存的参数，后者是模型处理当前输入时计算出的结果。即使投影矩阵保持不变，输入序列发生变化，注意力权重也可能随之变化。

### 2. 为第二个 Token 准备 Query、Key、Value

沿用第 2 章的输入矩阵 \(X\in\mathbb{R}^{6\times3}\)，序列长度 \(T=6\)，每个 Token 的输入向量维度 \(d_{\text{in}}=3\)。

为了便于手动计算，我们将 Query 和 Key 的维度 \(d_k\) 设为 2，将 Value 的维度 \(d_v\) 设为 3。

由于输入向量需要分别与三个投影矩阵相乘，因此，投影矩阵的形状由输入维度和对应的输出维度决定：

\[ W_Q\in\mathbb{R}^{d_{\text{in}}\times d_k},\qquad W_K\in\mathbb{R}^{d_{\text{in}}\times d_k},\qquad W_V\in\mathbb{R}^{d_{\text{in}}\times d_v} \]

代入本例中的维度：

\[ W_Q\in\mathbb{R}^{3\times2},\qquad W_K\in\mathbb{R}^{3\times2},\qquad W_V\in\mathbb{R}^{3\times3} \]

Query 和 Key 的维度必须一致，因为后续需要通过点积计算注意力分数。Value 的维度则不必与它们相同。

这里故意将 \(d_k\) 和 \(d_v\) 设为不同的值，以便区分用于计算注意力分数的向量维度与用于聚合内容的向量维度。在常见的 GPT 类模型中，Query、Key 和 Value 在每个注意力头中的维度通常相同。



我们手动设定以下矩阵数值，方便逐步复算；第 4 章和第 5 章也会沿用这些数值：

```python
W_q = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [0.0, 0.0]
])

W_k = torch.tensor([
    [0.0, 1.0],
    [1.0, 0.0],
    [0.0, 0.0]
])

# 为了简化计算，令 W_V 为单位矩阵，此时 V = X。
# 真实模型中 W_V 同样是随机初始化并参与训练的。
W_v = torch.eye(3)
```

固定矩阵默认不追踪梯度，便于手算。真实模型通常使用 `nn.Parameter` 或 `nn.Linear` 保存这些矩阵，它们默认允许梯度更新；也可以先用 `torch.manual_seed(...)` 初始化随机矩阵，再进行训练。

和第 2 章一样，我们先只关注第二个 Token，即第一个 `star`。先计算它的 Query：

\[
q^{(2)}=x^{(2)}W_Q
\]

```python
x_2 = inputs[1]
query_2 = x_2 @ W_q

print(query_2)
# tensor([0.7000, 0.5000])
```

要计算 \(z^{(2)}\)，还需要序列中所有位置的 Key 和 Value，因为第二个 Token 要和所有 Token 比较：

```python
keys = inputs @ W_k
values = inputs @ W_v

print(keys.shape)    # torch.Size([6, 2])
print(values.shape)  # torch.Size([6, 3])
```

以第三个 Token 为例：

\[
k^{(3)}=x^{(3)}W_K=[0.9,0.3]
\]

\[
v^{(3)}=x^{(3)}W_V=[0.3,0.9,0.4]
\]

到这里，\(q^{(2)}\) 是一个二维向量，而所有 Key、Value 分别组成 `(6, 2)` 和 `(6, 3)` 的矩阵。

### 3. 计算第二个 Token 的上下文向量

#### 3.1 计算注意力分数

注意力分数仍然通过点积计算，只是把第 2 章的原始输入向量换成了投影后的 Query 和 Key。

先检查第二个 Token 与自身的分数 \(\omega_{22}\)：

```python
keys_2 = keys[1]
attn_score_22 = query_2.dot(keys_2)

print(attn_score_22)
# tensor(0.7000)
```

由于 \(q^{(2)}=[0.7,0.5]\)、\(k^{(2)}=[0.5,0.7]\)，这个结果也可以手算验证：

\[
\omega_{22}=0.7\times0.5+0.5\times0.7=0.70
\]

再用一次矩阵乘法得到第二个 Query 对所有 Key 的原始分数：

```python
raw_scores_2 = query_2 @ keys.T

print(raw_scores_2)
# tensor([0.1700, 0.7000, 0.7800, 0.4400, 0.1700, 0.7000])
```

例如第二个 Token 对第三个 Token 的分数是：

\[
q^{(2)}\cdot k^{(3)}
=0.7\times0.9+0.5\times0.3
=0.78
\]

#### 为什么要除以 \(\sqrt{d_k}\)

Query 和 Key 的维度为 \(d_k\) 时，点积是 \(d_k\) 个乘积之和。假设各分量均值为 0、方差为 1 且相互独立，点积方差会随 \(d_k\) 增大：

\[
\operatorname{Var}(q\cdot k)
=\sum_{r=1}^{d_k}\operatorname{Var}(q_r k_r)
=d_k
\]

当 \(d_k\) 较大时，点积分数可能很大。Softmax 在分数差异较大时会接近 One-Hot 分布，梯度随之变小，训练可能变慢甚至停滞。除以 \(\sqrt{d_k}\) 可以把分数方差拉回较小的范围，让 Softmax 的梯度更稳定。

因此，缩放后的分数为：

\[
\omega_{ij}=\frac{q^{(i)}\cdot k^{(j)}}{\sqrt{d_k}}
\]

```python
d_k = keys.shape[-1]
scaled_scores_2 = raw_scores_2 / (d_k ** 0.5)

print(scaled_scores_2)
# tensor([0.1202, 0.4950, 0.5515, 0.3111, 0.1202, 0.4950])
```

其中 \(\omega_{23}=0.78/\sqrt{2}\approx0.5515\)。

#### 3.2 用 Softmax 得到注意力权重

沿最后一个维度执行 Softmax：

\[
\alpha_{2j} =
\frac{\exp(\omega_{2j})}
{\sum_{l=1}^{T}\exp(\omega_{2l})}
\]

```python
attn_weights_2 = torch.softmax(scaled_scores_2, dim=-1)

print(attn_weights_2)
# tensor([0.1306, 0.1899, 0.2010, 0.1580, 0.1306, 0.1899])
```

这些数值就是第二个 Token 对各个 Key 的注意力权重，总和为 1。

#### 3.3 对 Value 加权求和

第 2 章中，注意力权重乘的是原始输入 \(x^{(j)}\)；现在乘的是投影后的 Value \(v^{(j)}\)：

\[
z^{(2)}=\sum_{j=1}^{T}\alpha_{2j}v^{(j)}
\]

```python
context_vec_2 = attn_weights_2 @ values

print(context_vec_2)
# tensor([0.4732, 0.4285, 0.4395])
```

这与第 2 章直接使用 \(X\) 得到的 `[0.4850, 0.4243, 0.4414]` 不同，因为 Query、Key、Value 已经被 \(W_Q,W_K,W_V\) 变换。

输出维度跟随 \(V\)。本例中 \(V\) 是三维，所以 \(z^{(2)}\) 也是三维；即使 \(d_k=2\)，也不影响输出维度。

### 4. 推广到整个序列

前面只计算了第二个 Token。对所有 Token 重复同样的投影，就可以得到完整的 \(Q,K,V\)：

\[
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
\]

```python
queries = inputs @ W_q
Q = queries
K = keys
V = values

print(Q.shape, K.shape, V.shape)
# torch.Size([6, 2]) torch.Size([6, 2]) torch.Size([6, 3])
```

所有 Query 与所有 Key 一次计算，得到缩放后的分数矩阵：

\[
\Omega=\frac{QK^\top}{\sqrt{d_k}}
\]

```python
scores = Q @ K.T / (d_k ** 0.5)

print(scores)
```

输出为：

```text
tensor([[0.0283, 0.1202, 0.1485, 0.0707, 0.0283, 0.1202],
        [0.1202, 0.4950, 0.5515, 0.3111, 0.1202, 0.4950],
        [0.1485, 0.5515, 0.3818, 0.4243, 0.1485, 0.5515],
        [0.0707, 0.3111, 0.4243, 0.1697, 0.0707, 0.3111],
        [0.0283, 0.1202, 0.1485, 0.0707, 0.0283, 0.1202],
        [0.1202, 0.4950, 0.5515, 0.3111, 0.1202, 0.4950]])
```

第二行正是前面单独计算的 `scaled_scores_2`。

对每一行分别执行 Softmax，得到注意力权重矩阵：

```python
attention_weights = torch.softmax(scores, dim=-1)

print(attention_weights)
```

第二行为：

```text
tensor([0.1306, 0.1899, 0.2010, 0.1580, 0.1306, 0.1899])
```

最后用完整权重矩阵乘 \(V\)：

\[
Z=AV
\]

```python
context_vectors = attention_weights @ V

print(context_vectors)
```

输出为：

```text
tensor([[0.4556, 0.3960, 0.4595],
        [0.4732, 0.4285, 0.4395],
        [0.4839, 0.4089, 0.4434],
        [0.4624, 0.4206, 0.4471],
        [0.4556, 0.3960, 0.4595],
        [0.4732, 0.4285, 0.4395]])
```

第二行 `[0.4732, 0.4285, 0.4395]` 与前面单独计算的 `context_vec_2` 完全一致。

完整计算可以概括为：

![带可训练权重的 Self-Attention 数据流](qkv-attention-cropped.jpg)

到这里，缩放分数、Softmax 和 Value 加权求和共同构成完整的缩放点积注意力。

### 5. 分清两类“权重”

初学者很容易被“权重”这个词误导。Self-Attention 中至少有两类完全不同的对象。

| 对比项 | \(W_Q\)、\(W_K\)、\(W_V\) | 注意力权重 \(A\) |
| --- | --- | --- |
| 本质 | 可训练的参数矩阵 | 前向传播中产生的中间结果 |
| 来源 | 模型初始化，训练中由优化器更新 | 由当前输入和投影矩阵计算得到 |
| 形状 | 例如 \(3\times2\)、\(3\times3\) | \(T\times T\)，多头时为 \(h\times T\times T\) |
| 是否随输入变化 | 同一次训练或推理中，对所有 Token 共享 | 由当前输入和 Query 位置对应的计算结果决定，可能随输入或位置变化 |
| 是否直接参与优化 | 是，优化器直接更新这些矩阵 | 不是独立参数，梯度会穿过 \(A\) 回传到投影矩阵 |
| 行和是否为 1 | 不要求 | 每一行经过 Softmax 后和为 1 |

可以把它们理解成两层不同的东西：

- \(W_Q\)、\(W_K\)、\(W_V\) 决定“模型如何把输入映射成 Query、Key、Value”；
- \(A\) 决定“对于当前这一个序列，每个 Query 实际把多少比例分配给各个 Key”。

因此，\(W_Q\) 中没有某一行对应某个 Token 的注意力系数。注意力权重不能单独赋值或单独更新，它是 \(Q\)、\(K\) 经过点积、缩放和 Softmax 后得到的激活值。

同样需要注意，\(A\) 并不是最终加权求和时被乘的 Value。加权求和使用的是：

\[
z^{(i)}=\sum_j\alpha_{ij}v^{(j)}
\]

其中 \(\alpha_{ij}\) 来自注意力权重矩阵，\(v^{(j)}\) 来自 \(W_V\) 投影后的 Value。

### 6. 可训练矩阵如何参与训练

下面用一个最小例子观察参数更新。这里把 \(W_Q\)、\(W_K\)、\(W_V\) 定义为 `nn.Parameter`，并用一个固定目标张量计算均方误差。真实语言模型中的目标通常是下一个 Token 的标签，损失通常是交叉熵；这里只隔离注意力模块，观察梯度和参数变化。

```python
import torch
import torch.nn.functional as F
from torch import nn

W_q = nn.Parameter(torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [0.0, 0.0]
]))
W_k = nn.Parameter(torch.tensor([
    [0.0, 1.0],
    [1.0, 0.0],
    [0.0, 0.0]
]))
W_v = nn.Parameter(torch.eye(3))

optimizer = torch.optim.SGD([W_q, W_k, W_v], lr=0.05)
target = inputs

def attention(x):
    q = x @ W_q
    k = x @ W_k
    v = x @ W_v
    scores = q @ k.T / (q.shape[-1] ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    return weights @ v

loss_before = F.mse_loss(attention(inputs), target)

for _ in range(200):
    optimizer.zero_grad()
    context = attention(inputs)
    loss = F.mse_loss(context, target)
    loss.backward()
    optimizer.step()

# 循环结束后重新前向计算，得到最后一次参数更新后的损失
loss_after = F.mse_loss(attention(inputs), target)

print(f"训练前损失: {loss_before.item():.4f}")
print(f"训练后损失: {loss_after.item():.4f}")
print("更新后的 W_Q 第一行:", W_q.detach()[0])
```

实际输出为：

```text
训练前损失: 0.0579
训练后损失: 0.0569
更新后的 W_Q 第一行: tensor([1.0072, 0.0127])
```

训练过程可以拆成四步：

1. 前向传播：由 \(W_Q,W_K,W_V\) 计算 \(Q,K,V\)，再计算 \(A\) 和 \(Z\)；
2. 计算损失：把注意力输出与目标进行比较；
3. 反向传播：损失对 \(W_Q,W_K,W_V\) 的梯度沿着 \(Z\)、\(A\)、\(QK^\top\) 等计算路径回传；
4. 优化器更新：根据梯度调整三个投影矩阵。

`attention_weights` 本身没有被放进优化器，也不会被直接保存为模型参数。模型保存的是 \(W_Q\)、\(W_K\)、\(W_V\) 等参数；推理时，再由这些参数和当前输入重新计算注意力权重。

### 7. 使用 PyTorch 实现

实际代码通常使用 `nn.Linear` 完成投影：

```python
from torch import nn

class SelfAttention(nn.Module):
    def __init__(self, d_in, d_qk, d_v, bias=False):
        super().__init__()
        self.q_proj = nn.Linear(d_in, d_qk, bias=bias)
        self.k_proj = nn.Linear(d_in, d_qk, bias=bias)
        self.v_proj = nn.Linear(d_in, d_v, bias=bias)

    def forward(self, x):
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        scores = q @ k.transpose(-2, -1)
        scores = scores / (q.shape[-1] ** 0.5)

        attention_weights = torch.softmax(scores, dim=-1)
        context = attention_weights @ v

        return context, attention_weights
```

这个类可以作为后续 Transformer Block 中的注意力子层；接入残差连接、Layer Normalization 和前馈网络后，才构成完整的编码器或解码器层。

这里有一个需要特别注意的存储方向。

数学公式通常写成：

\[
Q=XW_Q
\]

其中 \(W_Q\) 的形状是 `(d_in, d_qk)`。但 PyTorch 的 `nn.Linear(in_features, out_features)` 把权重保存为 `(out_features, in_features)`。也就是说，数学记号中的 \(W_Q\) 形状为 `(d_in, d_qk)`，而 `q_proj.weight` 保存的是它的转置 \(W_Q^\top\)，形状为 `(d_qk, d_in)`。

因此，`q_proj(x)` 的计算等价于：

\[
Q=XW_Q
\]

其内部实现为 \(X\,\text{q\_proj.weight}^{\top}\)。阅读代码时要先确认公式中的矩阵方向：本文前面的手动矩阵使用 `X @ W_q`，而 `nn.Linear` 保存并使用的是转置后的权重。

实例化并检查形状：

```python
attention = SelfAttention(d_in=3, d_qk=2, d_v=3)
context, weights = attention(inputs)

print(context.shape)   # torch.Size([6, 3])
print(weights.shape)   # torch.Size([6, 6])
```

### 8. 本章小结

带可训练权重的 Self-Attention 可以概括为：

\[
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
\]

\[
A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)
\]

\[
Z=AV
\]

\(W_Q,W_K,W_V\) 是跨输入共享、由训练更新的权重参数；\(A\) 是当前输入经过投影和相似度计算后得到的动态注意力权重。前者决定模型具备怎样的匹配方式，后者描述当前序列中每个 Token 实际如何关注其他 Token。

不过，到目前为止，每个位置仍然可以看到序列中的所有位置。对于翻译任务的编码器，这通常没有问题；但对于自回归语言模型，提前看到未来 Token 会造成信息泄漏。下一章就来解决这个问题：Causal Attention。


---

## Causal Attention

第 3 章的 Self-Attention 允许每个位置关注序列中的所有 Token，包括它后面的 Token。这适合理解或编码一个完整句子，但不适合直接用于自回归语言模型。

自回归语言模型在每个位置预测下一个 Token。如果当前位置能够看到未来 Token，训练时模型就可以直接从输入中复制答案。因此，解码器中的 Self-Attention 必须加一个限制：**第 \(i\) 个位置只能关注第 \(1\) 到第 \(i\) 个位置，不能关注第 \(i+1\) 及之后的位置。**

这种限制称为 **Causal Mask（因果掩码）**，加入掩码后的注意力称为 **Causal Attention（因果注意力）**。

**运行前提：**本章沿用 03 章手动设定 \(W_Q,W_K,W_V\) 后、训练循环之前计算的 `scores`。如果重新训练过投影矩阵，需要用更新后的参数重新计算分数。

### 1. 为什么不能访问未来 Token

仍以句子为例：

```text
The star shines above the star
```

假设模型在位置 2（第一个 `star`）预测下一个 Token。正常情况下，它只能看到 `The` 和 `star`，然后预测 `shines`。

如果没有因果掩码，位置 2 的 Query 可以和位置 3 的 Key 计算注意力分数，也就能够通过 Value 获得 `shines` 的信息。在训练数据中，这个 Token 恰好就是预测目标，模型可能直接复制未来位置的内容，不必根据历史上下文进行预测。

下面比较几种注意力的可见范围。

- **编码器 Self-Attention**：通常可以看到完整输入序列，例如 BERT 的双向编码。
- **解码器 Self-Attention**：必须使用因果掩码，例如 GPT 类自回归模型。
- **Cross-Attention**：Query 来自解码器，Key、Value 来自编码器的完整输出。由于源序列在翻译开始前已经确定，Cross-Attention 通常不使用这种因果掩码。

### 2. 构造因果掩码

因果掩码是一个 \(T\times T\) 的矩阵。约定 `True` 表示该位置需要被屏蔽，`False` 表示可以访问。

在 PyTorch 中，可以用 `torch.triu()` 生成上三角矩阵：

```python
T = inputs.shape[0]

causal_mask = torch.triu(
    torch.ones(T, T, dtype=torch.bool),
    diagonal=1
)

print(causal_mask.to(torch.int))
```

输出为：

```text
tensor([[0, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0]], dtype=torch.int32)
```

这个矩阵的含义很直接：

- 第 1 行只有第 1 列允许访问；
- 第 2 行允许访问第 1、2 列；
- 第 \(i\) 行允许访问第 \(1\) 到第 \(i\) 列；
- 对角线上的元素始终为 `False`，所以当前位置可以关注自己；
- 严格上三角区域全部为 `True`，对应未来位置。

`diagonal=1` 表示从主对角线上方的第一条对角线开始填充。本文采用包含当前位置的因果掩码，因此允许位置 \(i\) 关注 \(j\le i\)。如果写成 `diagonal=0`，主对角线也会被屏蔽，第一行所有位置都会变成不可访问；此时 Softmax 的分母为零，输出会出现 `NaN`。这也说明因果掩码的每一行至少要保留一个允许访问的位置。

### 3. 在 Softmax 之前屏蔽未来分数

沿用第 3 章计算得到的分数矩阵 `scores`，使用 `masked_fill()` 将未来位置的分数替换为负无穷：

\[
\omega'_{ij}=
\begin{cases}
\omega_{ij}, & j\le i\\
-\infty, & j>i
\end{cases}
\]

```python
masked_scores = scores.masked_fill(causal_mask, float("-inf"))
causal_weights = torch.softmax(masked_scores, dim=-1)

print(causal_weights)
```

输出为：

```text
tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.4074, 0.5926, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.2660, 0.3981, 0.3359, 0.0000, 0.0000, 0.0000],
        [0.2083, 0.2650, 0.2967, 0.2300, 0.0000, 0.0000],
        [0.1898, 0.2081, 0.2141, 0.1981, 0.1898, 0.0000],
        [0.1306, 0.1899, 0.2010, 0.1580, 0.1306, 0.1899]])
```

![Causal Mask 前后的注意力权重矩阵](causal-mask-cropped.jpg)

可以从三个方面检查这个结果。

第一，未来位置的权重全部为 0。例如第 2 行只保留前两个位置。

第二，每一行的权重和仍然为 1：

```python
print(causal_weights.sum(dim=-1))
# tensor([1., 1., 1., 1., 1., 1.])
```

第三，因果注意力的权重与第 3 章的非因果权重不同。以第二个 Token 为例，非因果权重是：

```text
[0.1306, 0.1899, 0.2010, 0.1580, 0.1306, 0.1899]
```

加入掩码后变为：

```text
[0.4074, 0.5926, 0.0000, 0.0000, 0.0000, 0.0000]
```

这是因为掩码在 Softmax 之前生效。未来位置的分数变成 \(-\infty\)，指数变换后为 0，分母只由允许访问的位置组成。因此，历史位置的权重会在新的分母下重新归一化；直接把原权重中的未来项置零，无法得到相同结果。

### 4. 因果掩码如何改变上下文向量

仍然使用第 3 章的 \(W_V=I\)，所以 \(V=X\)。因果注意力下，第二个 Token 的上下文向量为：

\[
z^{(2)}_{\text{causal}}
=0.4074x^{(1)}+0.5926x^{(2)}
\]

计算结果为：

```text
tensor([0.4963, 0.3370, 0.3630])
```

它与非因果版本的：

```text
tensor([0.4732, 0.4285, 0.4395])
```

明显不同。原因是因果版本不能再把 `shines`、`above` 等后续 Token 的信息混入第一个 `star` 的表示。

到了最后一个位置，所有 Token 都属于过去，因此最后一行的因果权重与非因果权重相同。这也符合预期：最后一个位置没有未来 Token 可以屏蔽。

### 5. 完整实现

为了支持批量输入，下面把输入形状整理为 `(B, T, d_in)`。单条样本需要先增加一个批次维度。

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, d_in, d_qk, d_v, bias=False):
        super().__init__()
        self.q_proj = nn.Linear(d_in, d_qk, bias=bias)
        self.k_proj = nn.Linear(d_in, d_qk, bias=bias)
        self.v_proj = nn.Linear(d_in, d_v, bias=bias)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        scores = q @ k.transpose(-2, -1)
        scores = scores / (q.shape[-1] ** 0.5)

        causal_mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=x.device
            ),
            diagonal=1
        )

        scores = scores.masked_fill(causal_mask, float("-inf"))
        attention_weights = torch.softmax(scores, dim=-1)

        context = attention_weights @ v
        return context, attention_weights
```

调用方式：

```python
causal_attention = CausalSelfAttention(d_in=3, d_qk=2, d_v=3)

# inputs 的形状从 (6, 3) 变为 (1, 6, 3)
x = inputs.unsqueeze(0)

context, weights = causal_attention(x)

print(context.shape)   # torch.Size([1, 6, 3])
print(weights.shape)   # torch.Size([1, 6, 6])
```

在多头注意力中，分数形状通常是 `(B, H, T, T)`，而因果掩码仍然是 `(T, T)`。PyTorch 会把掩码广播到所有批次和所有注意力头，因此不需要为每个头单独构造一份相同的掩码。

### 6. 训练和推理时的因果关系

训练自回归模型时，通常会把完整序列一次性输入模型。例如输入为：

```text
The star shines above the star
```

模型在每个位置同时计算一个预测分布。目标序列通常是输入整体向左移动一个 Token：

```text
star shines above the star <EOS>
```

虽然所有位置是并行计算的，但因果掩码保证每个位置只能看到当前位置及之前的内容。因此，训练阶段不需要像 RNN 那样严格按时间步逐个计算。

推理阶段则通常一次生成一个 Token。生成新 Token 后，模型先计算当前 Token 的 Query、Key、Value，并把当前 Key、Value 加入缓存；随后当前 Query 与历史 Key、Value 以及当前位置的 Key、Value 计算注意力，再预测下一个 Token。工程实现中常使用 **KV Cache** 缓存历史 Token 的 Key 和 Value，避免每生成一个新 Token 就重新计算全部历史投影。KV Cache 是计算优化，不会改变因果掩码的语义：新位置仍然只能访问已经生成的 Token 和当前 Token。

### 7. 因果掩码与 Padding Mask 的区别

因果掩码和 Padding Mask 解决的是不同问题。

| 掩码类型 | 屏蔽对象 | 是否依赖序列内容 |
| --- | --- | --- |
| Causal Mask | 当前位置之后的未来 Token | 只依赖位置 |
| Padding Mask | 批次中为了补齐长度而加入的 `<pad>` Token | 依赖每个样本的实际长度 |

在包含填充的批次中，两种掩码通常需要合并。因果掩码对所有样本相同，而 Padding Mask 会随着每个样本的有效长度变化。

### 8. 因果掩码没有补充绝对位置信息

因果掩码规定了 Token 之间“谁能看到谁”，但它并没有告诉模型两个 Token 在序列中的绝对位置，也没有显式编码它们之间相隔多远。

第 3 章的非因果结果可以说明这一点。由于 `The` 在位置 1 和位置 5 的输入向量完全相同，`star` 在位置 2 和位置 6 的输入向量也完全相同，而且没有位置信息，所以它们的上下文向量分别相同：

```text
位置 1 和位置 5：[0.4556, 0.3960, 0.4595]
位置 2 和位置 6：[0.4732, 0.4285, 0.4395]
```

加入因果掩码后，这些位置能看到的历史长度不同，输出也会不同。这说明掩码提供了顺序上的限制，但它本身不等同于完整的位置编码。

因此，Transformer 通常还会补充位置信息。常见做法有两类：正弦位置编码和可学习位置嵌入通常与输入嵌入相加；RoPE 则根据位置旋转投影后的 Query 和 Key，而不是简单地把位置向量加到输入嵌入上。这部分内容会在后续文章中单独展开。

### 9. 本章小结

Causal Attention 在 Softmax 之前把未来位置的注意力分数设置为 \(-\infty\)，使这些位置的注意力权重为 0。其核心公式可以写成：

\[
A=\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)
\]

其中 \(M\) 是因果掩码，允许位置对应的元素为 0，未来位置对应的元素为 \(-\infty\)。

有了因果掩码，自回归语言模型就可以在训练时并行计算所有位置，同时避免当前位置访问未来答案。下一章将引入多个并行的注意力头，看看模型如何同时学习不同类型的 Token 关系。


---

## Multi-Head Attention

第 3 章实现的是单头注意力：\(W_Q,W_K,W_V\) 各产生一组 Query、Key、Value，最终得到一个 \(T\times T\) 的注意力权重矩阵。

实际 Transformer 使用的是 **Multi-Head Attention（多头注意力）**。它把模型维度拆成多个子空间，让每组 Query、Key、Value 独立计算一次注意力，再把多个结果拼接起来。这样模型可以在不同子空间中同时学习不同类型的 Token 关系。

**运行前提：**本章沿用第 2 章定义的 `inputs`，并假定已经导入 `torch`。完整类实现中会单独导入 `torch.nn`。

### 1. 为什么需要多个注意力头

单头注意力为每个 Query 位置只生成一套注意力权重。这套权重可以同时混合多种关系，但它只有一种分布；多头让同一个 Query 位置通过多组投影得到多套分布，并分别聚合 Value。

例如，在句子：

```text
The animal didn't cross the street because it was too tired.
```

`it` 可能需要关注 `animal`，也可能需要关注 `cross`、`street` 等位置。不同关系对应的匹配方式并不相同：

- 代词与先行词之间可能依赖语义相似；
- 动词与主语之间可能依赖句法位置；
- 相邻 Token 之间可能依赖局部搭配；
- 长距离依赖可能需要关注句子结构。

多头注意力为这些不同关系提供了多组投影矩阵。每个头都有自己的 \(W_Q^{(r)},W_K^{(r)},W_V^{(r)}\)，因此可以形成不同的注意力分布。

需要注意的是，训练前这些头并没有预先规定“第几头专门负责指代关系”。训练完成后，某些头可能呈现出可解释的模式，但这种分工不是固定保证。

### 2. 拆分维度

设模型总维度为 \(d_{\text{model}}\)，注意力头数为 \(h\)，每个头的维度为：

\[
d_h=\frac{d_{\text{model}}}{h}
\]

本章采用常见配置，令每个头的 Query、Key、Value 维度都为 \(d_h\)。这不是注意力机制的普遍约束：03 章的例子就使用了 \(d_k=2\)、\(d_v=3\)，二者可以不同。

原始 Transformer 使用 \(d_{\text{model}}=512\)、\(h=8\)，因此每个头的维度是 \(512/8=64\)。

为了延续前面的三维输入，本章使用一个更小的例子：

- 输入维度 \(d_{\text{in}}=3\)；
- 模型总维度 \(d_{\text{model}}=4\)；
- 头数 \(h=2\)；
- 每个头维度 \(d_h=2\)。

这里的 \(d_{\text{in}}=3\) 是为了延续第 2 章的输入，因此输出维度 \(d_{\text{model}}=4\) 与输入维度不同。在完整 Transformer 中，残差连接通常要求注意力子层的输入、输出维度一致，实际模型会把嵌入维度和 \(d_{\text{model}}\) 设成相同宽度，或通过额外投影对齐维度。

三个投影矩阵的形状为：

\[
W_Q,W_K,W_V\in\mathbb{R}^{3\times4}
\]

投影后得到：

\[
Q,K,V\in\mathbb{R}^{T\times4}
\]

随后把最后一个维度拆成 \(h\) 份：

\[
Q,K,V:(T,4)\rightarrow(T,h,d_h)
\]

再把头的维度移到前面：

\[
(T,h,d_h)\rightarrow(h,T,d_h)
\]

这样每个头都能独立计算自己的分数矩阵。

### 3. 用两个头完成一次计算

下面沿用第 2 章的 6 个 Token。为了让两个头的结果有明显区别，手动设置投影矩阵：

```python
T = inputs.shape[0]
h = 2
d_h = 2

W_q = torch.tensor([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0]
])

W_k = torch.tensor([
    [0.0, 1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0]
])

W_v = torch.tensor([
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0]
])
```

前两列属于第 0 个头，后两列属于第 1 个头。第 0 个头的 Query、Key 与第 3 章相同；第 1 个头主要使用输入向量的第三个维度。

投影并拆分：

```python
Q = (inputs @ W_q).view(T, h, d_h).transpose(0, 1)
K = (inputs @ W_k).view(T, h, d_h).transpose(0, 1)
V = (inputs @ W_v).view(T, h, d_h).transpose(0, 1)

print(Q.shape)  # torch.Size([2, 6, 2])
print(K.shape)  # torch.Size([2, 6, 2])
print(V.shape)  # torch.Size([2, 6, 2])
```

每个头分别计算缩放点积：

\[
S^{(r)}=\frac{Q^{(r)}K^{(r)\top}}{\sqrt{d_h}}
\]

这里缩放分母取 \(\sqrt{d_h}\)，每个头的点积只包含 \(d_h\) 个维度。

继续使用第 4 章的因果掩码：

```python
causal_mask = torch.triu(
    torch.ones(T, T, dtype=torch.bool),
    diagonal=1
)

scores = Q @ K.transpose(-2, -1) / (d_h ** 0.5)
scores = scores.masked_fill(causal_mask, float("-inf"))

attention_weights = torch.softmax(scores, dim=-1)
print(attention_weights.shape)  # torch.Size([2, 6, 6])
```

第二个 Token 在两个头中的注意力权重分别为：

```text
头 0：tensor([0.4074, 0.5926, 0.0000, 0.0000, 0.0000, 0.0000])
头 1：tensor([0.5141, 0.4859, 0.0000, 0.0000, 0.0000, 0.0000])
```

两个头的分布不同。头 0 的 Query、Key 主要使用前两个嵌入维度，头 1 主要使用第三个维度，因此它们对 `The` 和 `star` 的匹配比例并不相同。

### 4. 每个头的输出与拼接

每个头使用自己的注意力权重对自己的 Value 加权求和：

```python
head_outputs = attention_weights @ V
print(head_outputs.shape)  # torch.Size([2, 6, 2])
```

形状含义是：

\[
(h,T,d_h)
\]

接下来把所有头的输出拼接起来。先把维度顺序从 `(h, T, d_h)` 调整为 `(T, h, d_h)`，再把后两个维度合并：

```python
concatenated = (
    head_outputs
    .transpose(0, 1)
    .reshape(T, h * d_h)
)

print(concatenated.shape)  # torch.Size([6, 4])
```

第二个 Token 拼接后的结果为：

```text
tensor([0.4963, 0.3370, 0.4057, 0.4429])
```

前两个数来自头 0，后两个数来自头 1。

完整的形状变化如下：

```text
X                         (6, 3)
XW_Q, XW_K, XW_V          (6, 4)
拆成 2 个头               (2, 6, 2)
QK^T / √2                 (2, 6, 6)
A @ V                     (2, 6, 2)
拼接所有头                (6, 4)
W_O                       (4, 4)
Z_concat @ W_O            (6, 4)
```

### 5. 输出投影矩阵 \(W_O\)

拼接后的向量仍然只是把各个头的结果并排放在一起。Transformer 还会使用一个输出投影矩阵 \(W_O\) 对它们进行线性组合：

\[
Z_{\text{out}}=Z_{\text{concat}}W_O
\]

其中：

\[
W_O\in\mathbb{R}^{d_{\text{model}}\times d_{\text{model}}}
\]

在本章的例子中，\(W_O\) 是 \(4\times4\) 矩阵。为了便于观察拼接结果，先把它设为单位矩阵：

```python
W_o = torch.eye(4)
output = concatenated @ W_o

print(output.shape)  # torch.Size([6, 4])
```

此时输出与拼接结果相同。真实模型中的 \(W_O\) 是可训练参数，它会学习如何混合不同头的信息。

可以把 \(W_O\) 理解为“跨头融合层”。拼接操作只是保留每个头的输出，而 \(W_O\) 让最终每个维度都可以包含多个头的贡献。

![多头注意力的拆分、分头计算、拼接与输出投影](multi-head-attention-cropped.jpg)

### 6. 完整的多头注意力实现

下面的实现把因果掩码也集成进去。为了支持批量输入，输入形状为 `(B, T, d_in)`。

```python
from torch import nn

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_in, d_model, num_heads, bias=False):
        super().__init__()

        assert d_model % num_heads == 0, \
            "d_model 必须能够被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q_proj = nn.Linear(d_in, d_model, bias=bias)
        self.k_proj = nn.Linear(d_in, d_model, bias=bias)
        self.v_proj = nn.Linear(d_in, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x, causal=False):
        batch_size, seq_len, _ = x.shape

        # (B, T, d_model) -> (B, T, h, d_h) -> (B, h, T, d_h)
        q = (
            self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.d_head)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.d_head)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.d_head)
            .transpose(1, 2)
        )

        scores = q @ k.transpose(-2, -1)
        scores = scores / (self.d_head ** 0.5)

        if causal:
            causal_mask = torch.triu(
                torch.ones(
                    seq_len,
                    seq_len,
                    dtype=torch.bool,
                    device=x.device
                ),
                diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))

        attention_weights = torch.softmax(scores, dim=-1)

        # (B, h, T, d_h)
        head_outputs = attention_weights @ v

        # (B, h, T, d_h) -> (B, T, h, d_h) -> (B, T, d_model)
        concatenated = (
            head_outputs
            .transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.d_model)
        )

        output = self.out_proj(concatenated)

        return output, attention_weights
```

`.contiguous()` 不能省略。`transpose()` 只改变张量的步长，不保证内存连续；随后调用 `view()` 调整形状时，连续内存要求可能无法满足。`.contiguous()` 会重新排列内存，使后续形状变换可以安全执行。

调用并检查形状：

```python
mha = MultiHeadSelfAttention(
    d_in=3,
    d_model=4,
    num_heads=2
)

x = inputs.unsqueeze(0)
output, weights = mha(x, causal=True)

print(output.shape)   # torch.Size([1, 6, 4])
print(weights.shape)  # torch.Size([1, 2, 6, 6])
```

这里的投影矩阵是随机初始化的，因此数值与前面手动设定矩阵的例子不同，但形状和计算流程一致。

### 7. 多头注意力的参数和计算量

当 \(d_{\text{model}}\) 固定时，多头并没有把投影参数数量简单翻倍。每个头只处理 \(d_h=d_{\text{model}}/h\) 维，所有头合起来仍然对应 \(d_{\text{model}}\) 维的投影。

主要区别在于：

- 单头只有一组 Query、Key、Value 投影和一个注意力分布；
- 多头有多组投影和 \(h\) 个独立的注意力分布；
- 每个头的点积维度变小，但注意力矩阵总数变成 \(h\) 个；
- 拼接后通过 \(W_O\) 融合，增加了一个 \(d_{\text{model}}\times d_{\text{model}}\) 的输出投影。

注意力权重矩阵的总大小为 \(O(hT^2)\)。在 \(d_{\text{model}}\) 固定时，\(QK^\top\) 和 \(AV\) 的矩阵乘法计算量约为 \(O(T^2d_{\text{model}})\)。当序列很长时，注意力矩阵的内存和二次方计算量都会成为主要开销。

常见优化手段解决的问题并不相同：

- **FlashAttention** 通过分块和融合计算减少中间矩阵的显存读写与存储，计算的仍是稠密注意力；
- **稀疏注意力** 会限制每个 Query 能访问的 Key，通常改变可见连接和最终结果；
- **KV Cache** 主要用于自回归解码，避免每生成一个 Token 就重新计算历史 Token 的 Key、Value，并不消除训练时完整注意力矩阵的开销。

### 8. 本章小结

多头注意力把一个 \(d_{\text{model}}\) 维表示拆成 \(h\) 个子空间。下面的公式先写非因果形式；如果使用因果掩码，在 Softmax 之前加入上一章的掩码 \(M\)，允许位置对应 0，未来位置对应 \(-\infty\)。

\[
\operatorname{head}_r =
\operatorname{softmax}
\left(
\frac{Q^{(r)}K^{(r)\top}}{\sqrt{d_h}}+M
\right)V^{(r)}
\]

然后拼接所有头的输出，并通过 \(W_O\) 融合：

\[
\operatorname{MHA}(X) =
\operatorname{Concat}
(\operatorname{head}_1,\dots,\operatorname{head}_h)W_O
\]

到这里，我们已经实现了带 Query、Key、Value 投影、缩放点积、因果掩码和多头结构的 Self-Attention。完整 Transformer 还会在注意力前后加入残差连接、Layer Normalization、前馈网络和位置信息，并把多个注意力层堆叠起来。这些组件如何改变数据流、梯度传播和维度约定，会在后续介绍 Transformer Block 时继续展开。
