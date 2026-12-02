# Per-Irrep Linear and Scalar-Conditioned Maps

Linear equivariant maps connect only irreps of the same type, with learnable degrees of freedom residing between copies and channels. Real irreducible representations of SO(3)/O(3) use shared real matrices, while real positive-frequency representations of SO(2) also permit a complex linear structure that commutes with the group action. When a map must be modulated by scalar attributes, bilinear compositions can be used to contract features, attributes, and parameters directly.

## SO(3)/O(3) Block-Wise Linear {#so3}

`PerIrrepLinear` computes for each `(l,p)` block

$$
 y^{l,p}_{amc}=s_{l,p}\sum_{b,c'}W^{l,p}_{ac,bc'}x^{l,p}_{bmc'}
       +\mathbf1_{l=0,\ p\ne-1}\,b_{ac}.
$$

All $m$ components share the same matrix. Input and output may have different canonical multiplicities and channel counts, and output labels must exist in the input. Under O(3), the two parities connect separately; under SO(3), labels carry no parity. Biases act only on even scalars or SO(3) scalars, with an independent bias per output copy and channel.

Each weight block has shape `(mu_out*C_out,mu_in*C_in)`. The interface always uses `(...,D*C)` flattened in `(m,copy,channel)` order, including for channeled irreps declarations. `IrrepsReshape` can bridge to modules using an explicit channel axis.

When `channel_normalize=False`, $s=1$ and the initialization standard deviation is $\frac{1}{\sqrt{\mu_{in}C_{in}}}$. When set to `True`, weights are initialized with unit variance and the forward pass explicitly multiplies by $s=\frac{1}{\sqrt{\mu_{in}C_{in}}}$. `weight_init="uniform"` uses a variance-matched uniform distribution, `normal` uses a normal distribution, and `zero` initializes to zero. Biases are initialized to zero.

The constructor checks the group declarations of input and output via `has_parity`. Because empty `Irreps` have `has_parity == False`, pairing a non-empty O(3) input with an empty output raises a group-declaration mismatch, whereas an SO(3) input may be paired with an empty output.

`PerIrrepLinear` exposes `input_layout`, `output_layout`, `weight_shapes`, `weight_offsets`, `weight_numel`, and `bias_numel`. `forward(x, weight=None, bias=None)` accepts external parameters overriding the internal values. For the O(2)/SO(2) frequency linear map `LinearO2` (alias `SO2Linear`), see [O(2) / SO(2) Linear, Tensor Product, and Gating](o2_ops.md#linear).

For example, if the input has leading axes `(B,F)`, weights of shape `(B,1,W)` are shared across feature groups, while `(B,F,W)` supplies independent parameters per group. Data, weights, and biases must use devices and floating-point precisions that can be computed together.

Weights and permitted biases both carry the trivial representation. For fixed parameters $\theta$, the block structure above satisfies $f(\rho_{\rm in}(g)x;\theta)=\rho_{\rm out}(g)f(x;\theta)$. If external parameters are generated from the input, they must simultaneously satisfy $\theta(\rho_{\rm in}(g)x)=\theta(x)$ so that the conditioned map preserves this transformation law. This condition allows each sample or feature group to have distinct invariant parameters.

`matrix_execution="matmul"` or `"einsum"` selects the shared batch contraction expression. `complex_execution` for SO(2) further specifies the positive-frequency execution strategy.

| Setting | Positive-Frequency Operation |
|---|---|
| `stacked` | Stacks cosine and sine inputs into two rows, multiplies once by stacked weights, then combines results |
| `split` | Expands complex linear into four real matrix multiplications (two for real linear) |
| `joint` | Assembles the complex linear map into a single 2D real block matrix and contracts jointly |

These strategies use identical parameter coordinates; floating-point reduction and rounding may vary with the expression. An empty SO(2) output preserves the declared independent channel count, and an empty buffer is stored when the internal weight coordinate count is zero. Explicit empty external weights preserve their empty gradient connections.

## Scalar-Conditioned Bilinear {#bilinear}

The second input of `PerIrrepsBilinear` is restricted to even scalars or SO(3) scalars. It contracts along matching `(l,p)` labels:

$$
 y^{l,p}_{mo}=s_{l,p}\sum_{i,a}W^{l,p}_{oia}x^{l,p}_{mi}u_a+b_o.
$$

Here $u_a$ denotes scalar attributes, and biases apply only to valid scalar outputs. The first input has shape `(N,D_in)`, attributes have shape `(N,A)` or `(1,A)` (the second shape broadcasts across samples), and the output has shape `(N,D_out)`. The interface uses plain flattened `Irreps`, where all actual copies enter $i,o$ directly; any independent channel axis must be merged by the caller according to the desired layout.

Each weight block has shape `(mul_out,mul_in,A)`, and the forward pass contracts features, attributes, and parameters in one step. `channel_normalize=True` explicitly multiplies by $s=\frac{1}{\sqrt{\mathrm{mul}_{in}A}}$ with unit-variance initialization; when disabled, this scale is folded into initialization and the forward factor is 1. The output may select a subset of input labels or include blocks lacking matching input labels—for the latter, the bilinear term is zero while valid scalar biases are still added as configured.

The module exposes the three endpoint layouts, `weight_shapes`, `weight_offsets`, `weight_numel`, and per-block `normalization_scales`. `internal_weights=True` uses internal weights. When set to `False`, `weight` in `forward` provides shared or per-sample broadcastable flattened weights with last axis `weight_numel`. Internal mode directly uses the module parameter, and any passed `weight` is not selected. When there are zero weight coordinates, `weights=None`.

Both the scalar attributes $u$ and external weights are invariant under the group action. If weights are generated from the two inputs, they must satisfy $w(\rho(g)x,u)=w(x,u)$ so that this conditioned bilinear composition preserves the transformation law of the output representation.

This composition expresses a fully connected tensor product conditioned on scalar attributes, such as atom-type-pair modulation of self-connections. For $A$ even scalar attributes, the equivalent mathematical connection in `e3nn` is typically written as `o3.FullyConnectedTensorProduct(irreps_in, f"{A}x0e", irreps_out)`: the trivial representation keeps $(l,p)$ identical between input and output, while `uvw` fully connects input actual copies, attribute copies (width $A$), and output actual copies; `PerIrrepsBilinear` holds $(\mu_{\mathrm{out}}, \mu_{\mathrm{in}}, A)$ weights per block, and source weights and path normalizations can be aligned via [ScalarBilinearConversionPlan](../conversion/tensor_maps.md#linear). When angular-momentum coupling between general irreps is needed, use the [Weighted Tensor Product](tensor_product.md).

## Spherical Layout and Feature-Group Extensions {#degree-channel}

Per-degree shared linear compositions targeting specific spherical layouts or feature-group axes $F$ are documented in [Spherical and Feature-Group Linears](../nn/linears.md), with parameter matrix differences from the general primitives summarized below:

| Interface | Module | Input Irreps and Storage | Learned Matrix and Sharing |
|---|---|---|---|
| `PerIrrepLinear` | `core` primitive | Arbitrary canonical SO(3)/O(3) direct sum, last axis flattened as `(...,D*C)` | One $(\mu_{\rm out}C_{\rm out})\times(\mu_{\rm in}C_{\rm in})$ matrix per $(l,p)$, mixing canonical copies and channels simultaneously, shared across all $m$ within the same irrep. |
| `SphericalChannelLinear` | `nn` composition | SO(3) full $l=0,\ldots,L$, 1 canonical copy per degree, explicit `(...,(L+1)**2,C)` | One $C_{\rm out}\times C_{\rm in}$ matrix per degree (internally `PerIrrepLinear` plus input/output reshape). |
| `DegreeChannelLinear` | `nn` composition | Declared `SphericalLayout` (full or locally truncated), explicit `(...,D,F,C)` | All retained components and canonical copies at the same degree reuse the same channel matrix while keeping copy rows independent; can be independent per group or shared across groups. |
| `FocusSO2Linear` | `nn` composition | Explicit channeled `SO2RealIrreps`, `(...,D,F,C)` | Holds one matrix per frequency for each of the $F$ feature groups, executed via `SO2Linear` with external weights. |

## Coordinate Mapping for Source Parameters {#conversion}

Block orders and instructions in source frameworks may differ from canonical storage. [LinearConversionPlan and ScalarBilinearConversionPlan](../conversion/tensor_maps.md#linear) organize parameter mappings by actual source instructions, unmerged blocks, and copy intervals. Conversion must preserve both model values and the independent coordinates of every source parameter.

Even with the same total parameter count, path coefficients, repeated instructions, and copy ranges must still be verified. Structural zero outputs are interpreted as missing input paths. Usage of conversion plans and reports is described in [Conversion and Verification](../conversion/index.md).

## API {#api}

::: equitorch.PerIrrepLinear
    options:
      heading_level: 3

::: equitorch.PerIrrepsBilinear
    options:
      heading_level: 3
