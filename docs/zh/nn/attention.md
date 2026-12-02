# 边注意力、多头聚合与深度残差

在核心[分组聚合与标量注意力原语](../primitives/scatter.md)之上，本页组合面向物理包络加权的边注意力、无特征组/有特征组多头值聚合、历史深度残差与来源冻结门控。

## 带物理包络的边注意力 {#attention}

`EnvelopeAttentionWeights` 将物理包络与来源权重组织为

$$
 w_e=\max(c_e,0)^2\max(s_e,0),\qquad
 b_{fh}=\operatorname{softplus}(\mathrm{bias\_raw}_{fh}).
$$

logits 为 `(E,F,H)`，$F$ 为特征组，$H$ 为注意力头。包络与可选来源权重为 `(E,)` 或 `(E,1)`。它调用 [ScatterSoftmax](../primitives/scatter.md#softmax) 的 `maximum="positive"`、`detach_max=False`、`epsilon_mode="add"` 路线，输出同形状不变权重。偏置为独立 `(F,H)` 参数，epsilon 使用最大值平移坐标。

`AttentionValueAggregation` 消费值 `(E,D,F,H,C_head)`、已归一化注意力 `(E,F,H)` 和接收索引，返回 `(N,D,F,H,C_head)`。$D$ 对应构造器声明的 irreps 维数。各头权重广播到该头的所有表示分量及通道，随后使用 `ScatterSum` 归约。可选输出门 `(N,F,H)` 在节点域再次广播

$$
 y_{imfhc}=g_{ifh}\sum_{e:t(e)=i}\alpha_{efh}v_{emfhc}.
$$

这里的归一化固定特征组 $f$、头 $h$ 和接收节点 $i$，归约域为该节点的入边集合。SeZM 的[组间竞争](interactions.md#competition)固定一条边，沿特征组轴分配权重。

## 无特征组的多头注意力聚合 {#multi-head}

`MultiHeadAttentionAggregation` 直接接收无特征组 $F$ 轴的边对数权重 `logits (E,H)`、值张量 `values (E,D,H,C_head)`、目标索引 `dst (E,)` 与显式节点数 $N$，组装 `ScatterSoftmax` 与 `ScatterSum` 并广播为 `(E,1,H,1)`：

$$
 \alpha_{eh}=\operatorname{softmax}_{e':t(e')=t(e)}(z_{e'h})_e,\qquad
 y_{ijhc}=\sum_{e:t(e)=i}\alpha_{eh}v_{ejhc}.
$$

返回 `(N,D,H,C_head)`，可选 `weights` 与 `head_gate (N,H)` 分别作为软边权与输出头门。

## 历史状态深度注意力残差 {#depth}

历史状态间的竞争由 `DepthAttentionResidual` 表达。所有来源张量必须具有相同形状及表示，`scalar_extractor` 对每个来源返回 `(N,C)` 不变特征。标量键经 RMS 归一化，查询由 `current` 的标量特征线性生成或由固定可学习查询提供，沿来源维执行 softmax

$$
 \alpha_{ik}=\operatorname{softmax}_k[q_i^\mathsf{T}\operatorname{Norm}(s(x_i^{(k)}))],
 \qquad y_i=\sum_k\alpha_{ik}x_i^{(k)}.
$$

输出采用第一来源的形状和精度。只有一个来源时直接返回该输入。输入相关查询在多个来源时要求提供 `current`。

## 来源冻结门控 {#scalar-reductions}

`SourceFreezeGate` 接受距离 `(E,1)`、来源节点编号 `(E,)`、节点数和可选固定保留掩码 `keep` `(E,1)`，按来源节点计算桥接置信度乘积，并广播回该来源的全部出边

$$
 g_e=\prod_{f:s(f)=s(e)}[k_f b(r_f)+(1-k_f)].
$$

开关 $b$ 必须取值于 $[0,1]$，零平台的距离导数须为零，例如 [BridgingSwitch](../primitives/radials.md#envelopes)。作为保留掩码的 $k_f=0$ 令该项贡献乘法单位元一，返回形状为 `(E,1)`。

## API {#api}

::: equitorch.nn.EnvelopeAttentionWeights
::: equitorch.nn.AttentionValueAggregation
::: equitorch.nn.MultiHeadAttentionAggregation
::: equitorch.nn.DepthAttentionResidual
::: equitorch.nn.SourceFreezeGate
