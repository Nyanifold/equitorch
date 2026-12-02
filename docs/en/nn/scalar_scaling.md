# Scalar Coefficient Tables and Representation Affine Transforms

Model calibration and type-conditioned readouts need to preserve scaling, shifts, and their true parameter identities. `scale_shift` provides scalar arithmetic, `ScalarScaleShift` manages shared or lookup coefficients, and `AtomwiseAffine` connects them to atom dictionaries. Subtraction-division normalization for general SO(3)/O(3) features is constrained per irrep block by `IrrepsScaleShift`.

## Multiply-Add, Subtract-Divide, and Equivariant Conditions {#arithmetic}

The two definitions of the shared operation are

$$
 y=sx+b\quad\text{(affine)},\qquad
 y=(x-b)/s\quad\text{(normalize)}.
$$

`scale=None` or `shift=None` omits the corresponding operation. Affine allows zero scaling, while for normalize the divisor must remain valid per task since the module executes division directly.

`fused=True` applies only to affine and calls `torch.addcmul(shift,scale,x)` when both coefficients exist, which requires the coefficients to be corresponding tensors. Otherwise evaluation multiplies first and then adds. Operations preserve actual dtype promotion and floating-point ordering.

When applying scaling to irreducible features, all representation components of the same canonical copy must share the same invariant coefficient, and non-zero shifts are used only for trivial irreps. General scalar functions consume tensors and coefficients directly, with representation constraints declared by upper-layer compositions.

## Coefficient Tables, Lookups, and Parameter Roles {#tables}

`ScalarScaleShift` stores `scale` and `shift` separately, and the two may use different lookup modes, parameter roles, and shapes. Actual values are copied at construction; None or empty tensors disable the corresponding coefficient.

| `scale_mode`, `shift_mode` | Coefficient Lookup |
|---|---|
| `shared` | Broadcast directly to input following PyTorch rules |
| `indexed` | Select leading axis by integer index; 0D tables are first treated as one row |
| `embedding` | Call `F.embedding` on a 2D table |

For non-empty `indexed`/`embedding` lookups, indices must be `(N,)` INT32 or INT64 tensors whose row count matches the input's leading axis. When using only `shared` or disabled coefficients, passed indices only validate row shape and their values do not participate in computation. `indexed` preserves Python negative-indexing semantics within the table, whereas `embedding` uses non-negative type indices. After lookup, singleton axes are appended to the trailing end of the tensor until its rank matches the input, and then the operation is applied. Therefore, axes of non-scalar tables must explicitly match target features.

`forward(x,indices=None)` can first cast the input according to `compute_dtype` before reading coefficients. Results must match the shape of the cast input exactly; coefficient broadcasting is forbidden from introducing extra sample or feature axes. Output dtype is determined by the tensors actually participating in the operation.

| `*_trainable` | Registration Mode for Non-Empty Coefficients |
|---|---|
| `None` | Persistent buffer |
| `True` | Trainable Parameter |
| `False` | Frozen Parameter |

Empty values are stored as buffers or None without creating empty learnable parameters. Trainable coefficients must have a gradient-supporting dtype. The roles of frozen Parameters versus buffers are preserved separately, and their identities and training flags must be verified during conversion.

```python
import torch
from equitorch.nn import ScalarScaleShift

transform = ScalarScaleShift(
    scale=torch.tensor([2., -1.]), shift=torch.tensor(0.5),
    scale_mode="indexed", scale_trainable=True,
)
x = torch.ones(3, 1)
y = transform(x, torch.tensor([0, 1, -1]))
assert y.shape == x.shape
```

## Atom-Type Conditioned Affine Transforms {#atomwise}

`AtomwiseAffine` reads the `(N,1)` scalar at `field` and writes `out_field`, overwriting the original key by default. `type_names` fixes the model's global type order and must be unique and non-empty. `scales` and `shifts` each accept a number, a full type-name dictionary, or None.

Numerical initial values expand to independent per-type coordinates when the coefficient is trainable, and remain shared scalars when non-trainable. Dictionaries must match all type names exactly and generate tables in `type_names` order. None generates an empty table that disables that operation.

`type_scalar_table` returns the actual table and lookup mode, using `shared` for a single numerical coordinate and `embedding` otherwise. `AtomwiseAffine` uses this function to construct coefficient tables at `compute_dtype` and connects them to a fused `ScalarScaleShift`. Default computation precision is FP64.

In this composition, `scales_trainable` and `shifts_trainable` are respective switches: True registers trainable parameters, while False registers buffers. Low-level preservation needs where inputs are already frozen Parameters can declare directly using `ScalarScaleShift`.

### Dictionary Consumption and Write-Back

| Item | Actual Behavior |
|---|---|
| Read scalar | `data[field]`, requires `(N,1)` |
| Type field | `type_key` defaults to `atom_types`; when present, flattened and sliced to first N rows |
| Lookup requirement | Valid integer type indices are required when any non-empty coefficient uses embedding |
| Write | `data[out_field]`, updating the same dictionary in place |
| Return | Same dictionary object as input |

The input type field may contain extra ghost rows; forward consumes only the first N rows corresponding to local scalars. If the type field is provided with fewer than N rows, row-count validation fails. The type field can be omitted when all coefficients are shared or disabled. Output keys are written only after input casting, lookup, and affine computation succeed.

```python
import torch
from equitorch.nn import AtomwiseAffine

readout = AtomwiseAffine(
    "atomic_energy", type_names=["H", "C"],
    scales={"H": 0.0, "C": -1.2}, shifts=0.3,
    scales_trainable=True, shifts_trainable=False,
)
data = {
    "atomic_energy": torch.ones(2, 1),
    "atom_types": torch.tensor([0, 1]),
}
result = readout(data)
assert result is data
assert result["atomic_energy"].shape == (2, 1)
```

## Subtraction-Division Normalization of Irreducible Features {#irreps}

`IrrepsScaleShift` declares plain flat SO(3)/O(3) irreps for each field. Inputs are floating-point `(N,D)`, and each field's irreps must be non-empty. `shift_irreps` and `scale_irreps` can select different fields, while irreps declarations for overlapping fields must match.

Shifts are assigned only to O(3) even scalars or SO(3) scalar copies. Fields declaring shift must contain at least one such copy. Scaling is independent per canonical copy by default and shared across all `m`; `scale_shared=True` shares across all copies of that field.

$$
 y_{iam}=\frac{x_{iam}-\mathbf1_{l_a=0,\ p_a\ne-1}b_{z_i,a}}{s_{z_i,a}}.
$$

When `per_type=True`, a unique non-empty type order is required, and forward reads `(N,)` or `(N,1)` INT32/INT64 types from `type_key`, matching the device and row count of every input field with indices in `[0,num_types)`. In per-type mode, all fields match row counts against the same type vector. When per-type lookup is disabled, coefficients are shared across all rows and different fields can each have independent row counts.

Let a coefficient pool have width $Q$: for shift, $Q$ is the number of valid scalar copies; for scale, $Q$ is the total number of copies, or one when shared across copies. Actual table shapes are

| Configuration | Table Shape |
|---|---|
| Per-type and Q>1 | `(T,Q)` |
| Per-type and Q=1 | `(T,)` |
| Globally shared and Q>1 | `(Q,)` |
| Globally shared and Q=1 | `(1,)` |

Public `input_layouts`, `shift_shapes`, and `scale_shapes` give the actual declarations for each field. Initial tables must be reshapable to the target shape, defaulting to zero shift and one scale. `shifts_trainable=True` or `scales_trainable=True` registers trainable Parameters, while False stores buffers. Output computation precision `out_dtype` defaults to FP64.

### Multiple Fields and Naming

Forward first validates all fields and type metadata, computes results, and then performs a unified `data.update(outputs)`. Shift-only fields write `shift_prefix+key+shift_suffix`, fields with scale write `scale_prefix+key+scale_suffix`, and fields with both shift and scale use the latter naming.

The returned dictionary is the same object as input, and original fields are overwritten or kept according to the final key names. Field computations all consume pre-update inputs or temporary shift results of that field. When different declarations produce the same output key, the final entry is determined by actual write order; callers should choose names that distinguish desired results.

## Source Calibration and Composition Order {#sources}

Atomic energy affine transforms in NequIP/Allegro and per-type scaling in GGNN can use shared coefficient-table compositions; source type ordering, sharing scopes, frozen Parameter versus buffer identity, input precision, and fusion order all belong to the conversion contract.

MACE's `ScaleShiftBlock` uses scalar or output-head coefficient tables. `ScaleShiftMACE` scales and shifts after summing interaction energies, then aggregates over graphs, and adds the unscaled atomic baseline. Types and output heads are two independent index domains; see [Conversion and Verification](../conversion/index.md) for data preparation and source weight mapping.

Energy derivatives after scalar calibration propagate along the actual computation graph; zero scaling, frozen states, and additive constants change which parameters connect to physical losses. Mathematical operation order is declared by the composition; see [Stochastic Regularization and Execution](regularization.md#execution) for execution backend selection.

## API {#api}

::: equitorch.nn.scale_shift
::: equitorch.nn.ScalarScaleShift
::: equitorch.nn.AtomwiseAffine
::: equitorch.nn.readouts.scaling.type_scalar_table
::: equitorch.nn.IrrepsScaleShift