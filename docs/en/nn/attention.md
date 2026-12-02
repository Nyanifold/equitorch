# Edge Attention, Multi-Head Aggregation, and Depth Residuals

Building upon the core [grouped aggregation and scalar attention primitives](../primitives/scatter.md), this page composes edge attention with physical envelope weighting, multi-head value aggregation with or without feature groups, historical depth residuals, and source freeze gating.

## Edge Attention with Physical Envelopes {#attention}

`EnvelopeAttentionWeights` organizes physical envelopes and source weights as

$$
 w_e=\max(c_e,0)^2\max(s_e,0),\qquad
 b_{fh}=\operatorname{softplus}(\mathrm{bias\_raw}_{fh}).
$$

The logits have shape `(E,F,H)`, where $F$ is the number of feature groups and $H$ is the number of attention heads. The envelope and optional source weights have shape `(E,)` or `(E,1)`. It invokes the `maximum="positive"`, `detach_max=False`, `epsilon_mode="add"` route of [ScatterSoftmax](../primitives/scatter.md#softmax) and outputs invariant weights of the same shape. The bias is an independent `(F,H)` parameter, and epsilon uses the max-shifted coordinates.

`AttentionValueAggregation` consumes values `(E,D,F,H,C_head)`, normalized attention `(E,F,H)`, and target indices, returning `(N,D,F,H,C_head)`. $D$ corresponds to the `irreps` dimension declared in the constructor. Each head's weight is broadcast to all representation components and channels of that head, followed by reduction via `ScatterSum`. An optional output gate `(N,F,H)` is broadcast again over the node domain:

$$
 y_{imfhc}=g_{ifh}\sum_{e:t(e)=i}\alpha_{efh}v_{emfhc}.
$$

Here, normalization fixes the feature group $f$, head $h$, and target node $i$, and the reduction domain is the set of incoming edges to that node. By contrast, [inter-group competition](interactions.md#competition) in SeZM fixes a single edge and distributes weights along the feature-group axis.

## Multi-Head Attention Aggregation Without Feature Groups {#multi-head}

`MultiHeadAttentionAggregation` directly takes edge logits `logits (E,H)` without a feature-group axis $F$, value tensors `values (E,D,H,C_head)`, target indices `dst (E,)`, and an explicit node count $N$. It composes `ScatterSoftmax` and `ScatterSum`, broadcasting weights to `(E,1,H,1)`:

$$
 \alpha_{eh}=\operatorname{softmax}_{e':t(e')=t(e)}(z_{e'h})_e,\qquad
 y_{ijhc}=\sum_{e:t(e)=i}\alpha_{eh}v_{ejhc}.
$$

It returns `(N,D,H,C_head)`, with optional `weights` and `head_gate (N,H)` serving as soft edge weights and output head gates, respectively.

## Depth Attention Residuals over Historical States {#depth}

Competition among historical states is expressed by `DepthAttentionResidual`. All source tensors must share the same shape and representation, and `scalar_extractor` returns `(N,C)` invariant features for each source. Scalar keys are RMS-normalized, while queries are either linearly generated from the scalar features of `current` or provided by a fixed learnable query, with softmax applied along the source axis:

$$
 \alpha_{ik}=\operatorname{softmax}_k[q_i^\mathsf{T}\operatorname{Norm}(s(x_i^{(k)}))],
 \qquad y_i=\sum_k\alpha_{ik}x_i^{(k)}.
$$

The output adopts the shape and dtype of the first source. When there is only a single source, that input is returned directly. Input-dependent queries require `current` to be provided when multiple sources are present.

## Source Freeze Gating {#scalar-reductions}

`SourceFreezeGate` accepts distances `(E,1)`, source node indices `(E,)`, the node count, and an optional fixed retention mask `keep` `(E,1)`. It computes the product of bridging confidences per source node and broadcasts the result back to all outgoing edges of that source:

$$
 g_e=\prod_{f:s(f)=s(e)}[k_f b(r_f)+(1-k_f)].
$$

The switch $b$ must take values in $[0,1]$ and have zero distance derivative on the zero plateau, such as [BridgingSwitch](../primitives/radials.md#envelopes). As a retention mask, $k_f=0$ makes the term contribute the multiplicative identity $1$, and the returned shape is `(E,1)`.

## API {#api}

::: equitorch.nn.EnvelopeAttentionWeights
::: equitorch.nn.AttentionValueAggregation
::: equitorch.nn.MultiHeadAttentionAggregation
::: equitorch.nn.DepthAttentionResidual
::: equitorch.nn.SourceFreezeGate
