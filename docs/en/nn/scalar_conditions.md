# Scalar Conditions, Type Routing, and Property Fitting

Charges, spins, dataset labels, and auxiliary physical properties can enter a network as invariant conditions. Condition scopes, category origins, continuous widths, and parameter sharing should be declared during construction and data preparation, then connected to nodes, edges, and output networks via explicit graph or type indices.

## Condition Specifications and Prepared Row Domains {#specification}

`ConditionSpec` declares name, kind, scope, input width, and encoding width. `source_key` specifies the source field, `prepare_conditions` stores prepared results under `name`, and models read from the canonical fields.

| kind and scope | Prepared Shape |
|---|---|
| categorical, node | `(N,)` integer zero-based categories |
| categorical, graph | `(B,)` integer zero-based categories |
| continuous, node | `(N,input_dim)` floating-point features |
| continuous, graph | `(B,input_dim)` floating-point features |

The trailing axis is retained even when the continuous width is one. Category offsets and integer casting are completed during preparation: `offset_first` adds offset before truncation, whereas `truncate_first` truncates before adding offset. For example, value -1.5 with offset 100 produces 98 and 99, respectively. See [Condition Data Interface](../data/index.md#equitorch.data.ConditionSpec) for full data validation and zero-row-domain rules.

## Graph and Node Condition Encoding {#embedding}

`ScalarConditionEmbedding(specs,out_dim)` requires a non-empty ordered specification sequence with unique names. Categorical conditions use Embedding, and continuous conditions use Linear → SiLU → Linear, with both linear biases declared by `spec.use_bias`. Each condition produces `embedding_dim` scalars, which are concatenated in specification order and projected through a bias-free Linear and SiLU:

$$
 c_i=\operatorname{SiLU}\!\left[W\operatorname{concat}_kE_k(q_{k,i})\right].
$$

`forward(batch,features,num_graphs=B)` consumes `(N,)` INT32/INT64 graph indices and the condition dictionary `features[spec.name]`, returning `(N,out_dim)`. Graph conditions are first gathered by batch, while node conditions are read in the same node row order. Each field must have the declared N or B rows and match the device of batch; continuous floating-point dtypes must be mutually computable with encoder parameters. Explicit B includes empty graphs.

Encoding only reads the passed dictionary and returns a tensor; outer `data["conditions"]` is passed in by the owning model. Category tables across multiple conditions are independent, and the final concatenation order is part of the construction contract.

```python
import torch
from equitorch.data import ConditionSpec, prepare_conditions
from equitorch.nn import ScalarConditionEmbedding

specs = (
    ConditionSpec("charge", "categorical", "graph", 8, num_classes=201, offset=100),
    ConditionSpec("observable", "continuous", "node", 4, input_dim=2),
)
batch = torch.tensor([0, 0, 1])
features = prepare_conditions(
    {"charge": [-1, 2], "observable": [[.1, .2], [.3, .4], [.5, .6]]},
    specs, num_nodes=3, num_graphs=2, device="cpu", dtype=torch.float32,
)
values = ScalarConditionEmbedding(specs, out_dim=16)(batch, features, num_graphs=2)
assert values.shape == (3, 16)
```

MACE's joint condition embedding adds this scalar representation to the species embedding, while NequIP's NodeTypeEmbed prepares additional graph categories via its public condition_specs and reads category tables by batch. SeZM's charge/spin compositions also expose their respective specs. Source category origins, graph counts, and data keys are connected through model input conversion; see [Conversion and Verification](../conversion/index.md).

## Dataset Aliases and Independent Parameter Tables {#labels}

`AliasedScalarEmbedding(C,mapping)` creates an independent `(1,C)` Embedding parameter for every key in mapping, including unselected tables that only appear as alias targets. Mapping values must be declared table names, and parameter tables retain their own coordinates at construction. C can be a non-negative integer.

`prepare_label_route` performs a single-pass alias mapping during data preparation, producing `LabelRoute(table_names,indices)`. `table_names` contains the actually active target tables, and `indices (B,)` routes graph rows to those tables. Encoding forward returns `(B,C)`, requiring unique names belonging to mapping's target set, valid indices, and every declared active table to be selected. Indices must be INT32/INT64 on the same device as the module.

```python
from equitorch.data import prepare_label_route
from equitorch.nn import AliasedScalarEmbedding

mapping = {"a": "a", "subset": "a", "b": "b"}
route = prepare_label_route(["subset", "b"], mapping, device="cpu")
values = AliasedScalarEmbedding(8, mapping)(route)
assert values.shape == (2, 8)
```

During training with `trainable=True` and a non-empty graph domain, forward adds zero-multiplied terms from all declared tables to the first output to preserve the source parameter-connection policy. Evaluation connects only the actually active tables. An empty route returns `(0,C)` without constructing active tables. See [Data Interface](../data/index.md) for single-pass mapping semantics and concrete route preparation rules. UMA uses this composition to encode dataset labels, while original labels can also be retained by output heads for naming.

## Continuous Charge, Spin, and Category Encoding {#uma-dataset}

UMA's `ChgSpinEmbedding` declares charge or spin separately along with three encoding modes. Output width C is even, and inputs are provided per graph row as `(B,)`.

| Mode | Computation |
|---|---|
| `pos_emb` | Learned frequencies W; outputs full sin segment followed by full cos segment, with argument 2πWq |
| `lin_emb` | Linear(q), with input explicitly cast to FP32 |
| `rand_emb` | Reads prepared integer category table |

In positional encoding, W is initialized as standard normal times `scale`, and `grad` declares whether the corresponding parameter is trainable. Spin positional encoding returns all zeros when q=0, while linear encoding first replaces zeros with -100. Zero replacement preserves the zero-input derivative of that branch while leaving the input tensor itself unchanged. Linear parameters must be compatible with FP32 input computation.

`rand` mode exposes a graph-categorical `condition_spec`, with a 201-row table and preparation offset 100 for charge, and a 101-row table with zero offset for spin. Forward receives canonical integer indices, with conversion from raw floating-point conditions handled by data preparation. Continuous modes directly read raw scalars, and source physical constraints can simultaneously consume the raw charge/spin fields.

`FourierBasis` with fixed integer harmonics and this learned-frequency encoding declare their frequencies and component layouts separately, sharing elementwise sin/cos functions. See [Fourier Encoding](../primitives/grid.md#fourier) for angular features on the circle.

## Ordered Endpoints and Type-Pair Features {#edges}

`atomic_edge_features` concatenates radial `edge_features (E,F)`, positive integer atomic numbers `(N,)`, ordered node indices `(2,E)`, and two Embedding tables into

$$
 a_e=R_e\oplus E_s[Z_{s(e)}]\oplus E_t[Z_{t(e)}].
$$

The output is `(E,F+C_source+C_target)`; endpoint tables are held by the caller, supporting independent widths and shared parameters. Indices and atomic numbers must satisfy the valid domains of both tables, radial values and labels reside on the same device, and concatenation follows actual dtype promotion. Empty edges preserve the declared width. Related input compositions in Equiformer and UMA consume this endpoint feature interface.

Model-internal type indices are built by SpeciesTable during data preparation. `edge_type_pairs` extracts source/target types from `(2,E)` or validates already provided type pairs, checking the category domain at each endpoint separately. Row-major type-pair indices are computed by the caller after validation.

Allegro's `PerClassSpline` maps class indices `(E,)` and floating-point normalized distances `(E,1)` to `(E,C)`. Each class has independent `(C,S)` weights, basis functions use the [Cosine-Difference Squared Window](../primitives/radials.md#composition), and class/channel/basis counts and window support are declared by the constructor. This composition is used for two-body type-conditioned radial embeddings. See [Species and Types](../data/index.md) for further type data contracts.

## Global FiLM and Hidden Fitting Layers {#film}

`ScalarGatedLayer(linear,activation)` requires the linear layer to output twice the hidden width, splits it into value and gate, and computes $v\odot\phi(g)$. Both input and output are invariant scalars, with the linear layer and its parameters passed in by the caller.

`ScalarFiLM` encodes one shared global condition; `encode` accepts `(K,)` or `(1,K)` and returns a single-row code. Each modulation target owns a projector and two logarithmic strengths:

$$
 (a,b)=P_t(c),\qquad
 y=x\odot[1+\exp(s_t)\tanh(a)]+\exp(b_t)\tanh(b).
$$

`target_dims` specifies each target width, the projector outputs twice the target width from code, and `forward(features,code,target)` preserves `(...,C_target)`. This condition is shared across all leading axes. Projectors are registered as a ModuleList, while the registration role of strength tensors is determined by the passed objects: a Parameter is automatically registered with training flag taken from its `requires_grad`, whereas a plain Tensor is stored as a plain attribute without automatically entering `state_dict` or moving with `.to(...)`.

`ScalarFittingNetwork` combines a list of hidden layers, an output layer, and an optional FiLM. The first `descriptor_dim` columns of input `(...,C_in)` are modulated by target zero, while subsequent auxiliary columns keep their original values before entering the first layer. When a conditioner is configured, calls must provide condition. After each hidden layer, the corresponding FiLM target is applied; `features` returns the final hidden layer output, and `forward` projects further through output.

This composition is used for SeZM's plain or GLU fitting networks. FiLM's encoder, projectors, strengths, target widths, and call sites all belong to the source parameter and behavior contract.

## Type-Selected Per-Node Property Fitting {#property}

`ScalarPropertyFitting` connects descriptors, auxiliary parameters, global conditions, and model types to fitting networks, returning a `(properties,hidden)` tensor tuple while reading explicit parameters and preserving input objects.

| Input | Shape and Role |
|---|---|
| descriptor | Floating-point `(N,C_descriptor)` |
| types, batch | Same-device `(N,)`; accepts INT8/UINT8/INT16/INT32/INT64 and casts to INT64 |
| num_graphs | Explicit non-negative graph count B, including empty graphs |
| frame | Optional `(B,K_frame)`, normalized then gathered by batch |
| atomic | Optional `(N,K_atomic)`, normalized then appended |

For the selected fitting network, descriptors and normalized auxiliaries are concatenated into $\widetilde d_i=d_i\oplus a_i$, and the same global condition $c$ can also enter the network's FiLM. $F$ gives network predictions, $H$ gives hidden features, $b_{z_i}$ is the type bias, $m_{z_i}$ is the type keep mask, and $v_i$ indicates whether to subtract the zero-descriptor baseline. Nodes matched to a network organize properties via four terms:

$$
 \begin{aligned}
 y_i&=m_{z_i}[F(\widetilde d_i,c)-v_iF(0\oplus a_i,c)+b_{z_i}],\\
 h_i&=H(\widetilde d_i,c).
 \end{aligned}
$$

The baseline retains the same auxiliary quantities, measuring the descriptor's contribution relative to zero input. The type mask acts on the final property, while hidden features are returned from the selected network. Auxiliary input preparation determines the actual arguments of $F$, network selection determines the applicable $F/H$, and baseline and type rules control the final output.

Descriptors are first cast to `compute_dtype`. When `frame_mean` is declared, `frame` is required or `default_frame` is broadcast to B rows and computed as `(frame-mean)*inv_std`. When `atomic_mean` is declared and `ignore_atomic` is disabled, atomic parameters are read and normalized the same way. Means and inverse standard deviations must be provided by the caller with matching widths.

When `film_first_network=False`, the global condition is broadcast to nodes and appended; when True, these appended columns are omitted and only network zero is executed. All execution paths pass the same condition to `network.features` and vacuum baseline calls, while actual FiLM modulation is determined by that network's conditioner. The final scalar input is the concatenation of descriptors and auxiliary inputs. Model execution requires `bias (T,C_out)` and `type_keep (T,)`, and these tables along with statistics, conditions, and defaults are stored as separate persistent buffers.

`shared_types=True` requires one network, while False requires T networks. The independent-type path evaluates all networks and selects outputs and hidden features by `types==index`; each network must have matching input width and summable output and hidden widths. `film_first_network=True` uses network zero globally while preserving the parameter identities of remaining registered networks.

If `vacuum_types` is not None, a zero descriptor is constructed while preserving the same auxiliary inputs. The shared path always subtracts this baseline, whereas the independent-type path decides per type flag, defaulting to subtraction for types beyond the given flag length.

The valid type index domain is `[-T,T)`. On the shared or network-zero path, negative types select biases and masks via Python negative indexing; on the independent-type path, negative types match no network and yield zero properties and hidden features. The type mask acts only on final properties, while hidden features are returned independently according to network selection.

Output properties are restored to `output_dtype`, while hidden features keep the actual fitting computation precision. Network input/output widths, type tables, conditions, and auxiliary statistics must match during construction and data preparation, and parameter and statistic buffers must satisfy computation device and dtype requirements. See [Scalar Networks](scalar_networks.md) for shared scalar layers and initialization rules.


```python
import torch
from torch import nn
from equitorch.nn import ScalarAffine, ScalarFittingNetwork, ScalarPropertyFitting

network = ScalarFittingNetwork(
    [ScalarAffine(3, 4, activation=nn.SiLU())], nn.Linear(4, 1), descriptor_dim=3,
)
fitting = ScalarPropertyFitting(
    [network], descriptor_dim=3, num_types=2, shared_types=True,
    compute_dtype=torch.float32, output_dtype=torch.float32,
    bias=torch.zeros(2, 1), type_keep=torch.ones(2, dtype=torch.bool),
)
values, hidden = fitting(
    torch.randn(3, 3), torch.tensor([0, 1, 0]), torch.tensor([0, 0, 1]), 2,
)
assert values.shape == (3, 1) and hidden.shape == (3, 4)
```

## API {#api}

::: equitorch.nn.ScalarConditionEmbedding
::: equitorch.nn.AliasedScalarEmbedding
::: equitorch.nn.models.fairchem.embedding.ChgSpinEmbedding
::: equitorch.nn.atomic_edge_features
::: equitorch.nn.models.allegro.spline.PerClassSpline
::: equitorch.nn.ScalarGatedLayer
::: equitorch.nn.ScalarFiLM
::: equitorch.nn.ScalarFittingNetwork
::: equitorch.nn.ScalarPropertyFitting