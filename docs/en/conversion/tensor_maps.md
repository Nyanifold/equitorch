# Coordinate Mappings for Linear Layers, Tensor Products, and Fixed Bases

Reusable weight plans construct parameter functions from actual source instructions, raw block ordering, and target public layouts. Linear layer matrix transpositions, tensor-product path columns, output copies, and fixed spatial bases each have explicit coordinate domains, and full conversion connects these local functions to the same `ConversionSession`.

## Raw Block Order, Canonical Copies, and Channels {#coordinates}

Source declarations may contain repeated irrep blocks. `IrrepsOrderPlan` assigns an intra-label copy interval to each raw term and then constructs the canonical merged layout. Source tensor `(copy,m)` or `(m,copy)` storage, actual multiplicity, and independent `C` are declared separately.

Let canonical copy index be $a$ and channel index be $c$; the actual copy index is $aC+c$. Linear plans read actual matrix widths, while TP plans read `C` and `copy_paths` from construction. Parameter conversion connects both sides via this indexing, while actual tensor permutations are handled by the corresponding layout modules. The two coordinate chains for data and weights are described in [Irrep Layouts](../irreps/layout.md).

## Full Matrices for Per-Irrep Linear Layers {#linear}

`LinearConversionPlan` reads e3nn-style `irreps_in`/`out`, `instructions`, and actual weight length. Each source matrix path's weights are stored as `(mul_in,mul_out)`; conversion first transposes them and then places them into the full `(actual_out,actual_in)` matrix of the corresponding label.

Let $s_{src}$ be the source path coefficient and $d_{in}$ the actual number of input copies for that label. The target's explicit channel normalization is

$$
 s_{target}=\begin{cases}d_{in}^{-1/2},&channel\_normalize=True,\\1,&otherwise,\end{cases}
 \qquad W^{path}_{target}=\frac{s_{src}}{s_{target}}(W^{path}_{source})^{\mathsf T}.
$$

The raw copy rectangle covered by the path, parameter slice, and scale are stored by `LinearPath`. The constructor verifies duplicate paths, finite non-zero scales, actual parameter count, and input/output multiplicities for each target label. Zero-sized paths retain their raw indices with their weight coordinates skipped, while biases are mapped separately by framework entry points.

`input_copy_order`/`output_copy_order` map target same-label copy indices to source indices, performing column/row gathers on the full matrix respectively. Outputs are flattened in target `weight_shapes` order to `(target.weight_numel,)`, and inputs must be the source's 1D weight vector.

```python
import torch
from e3nn import o3
from equitorch import Irreps, PerIrrepLinear
from equitorch.irreps.layout import TransposeIrrepsLayout
from equitorch.convert.modules.linear import LinearConversionPlan
from equitorch.convert.base.verification import compare_tensor

source = o3.Linear("2x0e+3x1o", "4x0e+2x1o", biases=False).double()
target = PerIrrepLinear(
    Irreps("2x0e+3x1o"), Irreps("4x0e+2x1o"),
    bias=False, internal_weights=False, channel_normalize=True,
).double()
plan = LinearConversionPlan(source, target)
x_source = torch.randn(5,11,dtype=torch.float64)
x = TransposeIrrepsLayout(Irreps("2x0e+3x1o")).mul_ir_to_ir_mul(x_source)
y = target(x, plan(source.weight))
expected = TransposeIrrepsLayout(Irreps("4x0e+2x1o")).mul_ir_to_ir_mul(source(x_source))
metric = compare_tensor(expected, y, representation_axes=(-1,), atol=1e-12, rtol=1e-12)
```

This example evaluates with external weights, and the mapping preserves the AD connection to `source.weight`. When the target holds internal parameters, the same `plan` can be registered as a `transform` via `session.add` to write to the corresponding weight key.

## Bilinear Matrices with Even Scalar Conditions {#bilinear}

`ScalarBilinearConversionPlan` targets source `uvw` instructions whose second input consists entirely of $O(3)$ even scalars. Source path shapes are `(mul_in,mul_attr,mul_out)`, and target shapes are `(actual_out,actual_in,actual_attr)`. Conversion permutes axes as `(2,0,1)` and writes into each raw copy interval.

$d_{attr}$ is the actual number of copies of all even scalar attributes. The explicit scale of the target block is $(d_{in}d_{attr})^{-1/2}$ or $1$, and path parameters are multiplied by

$$
 \frac{s_{src}}{\sqrt{2l_{out}+1}\,s_{target}}.
$$

The constructor checks input, attribute, and output multiplicities, unique non-empty paths, and total parameter count. `output_copy_order` further permutes output copies. This plan produces the weight vector, while scalar biases and other states are registered by the enclosing session.

## e3nn Independent Output Paths and Subsequent Linear Layers {#channelwise-tp}

`ChannelwiseTPConversionPlan` maps source `uvu` path/actual channel columns to target independent-output `u1u`. Each source instruction has attribute term multiplicity 1 and output multiplicity equal to that input, with each target output copy having exactly one path.

Source path coefficients and target Wigner-3j scales define the weight-column transform

$$
 w'_a=\gamma_a w_{\pi(a)},\qquad
 \gamma_a=\frac{s^{path}_{source}}{s^{Wigner}_{target}}.
$$

`weight_indices`/`weight_scales` store $\pi$ and $\gamma$. Construction verifies the bijection between column indices and output copies; when every $\gamma$ is finite and non-zero, the parameter mapping is also invertible. The actual function directly reads source `path_weight`, where a zero source coefficient yields a zero scale and zero weight column. `input_copy_order` is named for the input axis of the subsequent `Linear`, describing the permutation from target output copies of the TP to source output copies.

The weight head and subsequent linear layer share the same coordinate chain. The path plan acts on the trailing weight-column axis, so readout matrices of shape `(I,W)` can invoke `plan` directly; `(W,I)` matrices of standard `nn.Linear` use `plan(weight.T).T`, and biases `(W,)` invoke it directly. `input_copy_order` of the subsequent `LinearConversionPlan` uses this output copy permutation.

This plan adopts standard e3nn path conventions; the actual state of fixed angular coefficients is transferred or generated according to source conventions in framework entry points and checked by numerical verification. When a source constructed in FP32 is cast to FP64, its fixed CG coefficients retain original FP32 rounding, making construction and serialization precision an independent numerical state. `TensorProductMessage` directly consumes path weights in target order; see [Weighted Messages](../primitives/tensor_product.md) for runtime shapes.

## Reading Actual Couplings from Segmented Polynomials {#polynomial-tp}

`PolynomialTPConversionPlan` reads a weighted bilinear `SegmentedPolynomial` with operand roles weight, first input, second input, and output. The three source representations are declared in actual `ir_mul` storage; coefficient modes are flattened and component coupling tensors are reconstructed per weight column.

Each column fixes one input label/copy, another input label/copy, and one output label/copy. Its actual coefficients $T$ are compared against the component-normalized CG tensor $G$:

$$
 \kappa=\frac{\langle G,T\rangle}{\langle G,G\rangle},\qquad
 \|T-\kappa G\|_F\le10^{-10}+10^{-7}\|T\|_F.
$$

The scale of each parameter column must be finite and non-zero. Reusing the same independent path across multiple parameter columns, mismatched labels, or mismatched path/output sharing raises an error during plan construction. Bijection of weight columns and complete output storage are verified separately.

Target first-input actual copies are read as `base_copy*C+channel`; the second input of `uuu` uses the same channel index, and the second input of `u1u` uses its canonical copy index. `paths` can select `ProductCopyPath` records from the target plan. `routes` can declare valid output copy routes and their coefficients, reading the scaling denominator from those route coefficients or otherwise from `path.component_scale`.

`weight_indices`/`weight_scales` serve scalar weight columns, and `output_copy_order` serves subsequent consumers. Structurally zero output copies retain one-to-one remaining slots in the full output storage, and parameter coordinates of consuming linear layers are permuted accordingly. CG and layout definitions are given in [Coupling Plans](../irreps/coupling.md).

## Composing Fixed Spatial Bases {#fixed-basis}

`FixedBasisRotation` takes an `IrrepsLayout` and a fixed proper rotation $R$, constructs representation matrices of each degree in FP64, and composes `RepresentationAction`:

$$
 y^{l,p}_{amc}=\sum_nD^l_{mn}(R)x^{l,p}_{anc}.
$$

Matrices are persistent buffers migrated to feature `dtype`/`device` via standard `Module.to`. Inputs can take plain `(...,D)` or channeled `(...,D,C)` as declared at construction; leading axes are explicitly flattened for batched action and restored to original shape.

```python
from equitorch import ChanneledIrreps
from equitorch.irreps import IrrepsLayout
from equitorch.convert.base.layout import FixedBasisRotation

layout = IrrepsLayout(ChanneledIrreps(Irreps("1x0+2x1+1x2"),2))
rotation = torch.tensor([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.float64)
forward = FixedBasisRotation(layout, rotation).double()
backward = FixedBasisRotation(layout, rotation.T).double()
x = torch.randn(2,3,layout.dim,2,dtype=torch.float64)
torch.testing.assert_close(backward(forward(x)), x, atol=1e-12, rtol=1e-12)
```

Constructing `FixedBasisRotation` with empty representations succeeds, while its forward pass raises a `RuntimeError` at `reshape(-1,0)`. This boundary is the flattening behavior of the current composition.

## Integration into Conversion and Verification {#integration}

These plans read fixed mathematical metadata during construction and generate new tensors from supplied weights upon invocation, preserving AD connections of learned weights through actual permutations, scalings, and matrix multiplications. Once registered in a `ConversionSession`, parameter roles, sharing, coverage, and commitment are verified according to [State Contract](index.md#state).

Source block ordering and consumer coordinates are declared separately, and equivalence of local mathematical plans is checked via actual module forward passes and source-coordinate parameter derivatives. Full methodology is detailed in [Numerical Equivalence, Source Parameter Gradients, and Higher-Order Observations](verification.md).

## API {#api}

::: equitorch.convert.modules.linear.LinearPath
::: equitorch.convert.modules.linear.LinearConversionPlan
::: equitorch.convert.modules.linear.ScalarBilinearConversionPlan
::: equitorch.convert.modules.tensor_product.ChannelwiseTPConversionPlan
::: equitorch.convert.modules.tensor_product.PolynomialTPConversionPlan
::: equitorch.convert.base.layout.FixedBasisRotation
