# eSEN's Local Convolutions, Spectral/Grid Nonlinearities, and Physical Readouts

eSEN stores node states in global spherical coefficients, performs `SO(2)` convolutions in message edge coordinates, and updates via node reduction and feed-forward residuals. Independent readouts consume the same backbone outputs to produce energies, direct forces, energy derivatives, denoising vectors, and tensor outputs.

The reference source is the [FAIR-Chem eSEN codebase](https://github.com/FAIR-Chem/fairchem/tree/977a80328f2be44649b414a9907a1d6ef2f81e95/src/fairchem/core/models/esen) at the pinned commit. `ESENBackbone` corresponds to `eSEN_Backbone`, the DeNS backbone corresponds to `eSEN_DeNS_Backbone`, and physical and rank-2 heads are composed according to the exact numerical definitions of that commit.

## Explicit Graph and Node Representations {#inputs}

| Input Field | Shape and Consumption |
|---|---|
| `pos`, `atomic_numbers` | `(N,3)`, `(N,)`, atomic numbers directly index the embedding table |
| `edge_index` | `(2,E)`, row 0 is `source`, row 1 is `target` |
| `batch`, `natoms` | `(N,)`, `(B,)`, node membership and explicit graph counts |
| `cell`, `unit_shifts` | `(B,3,3)`, `(E,3)` when unit cells are present; periodic lattice shifts are defined by the second endpoint |

Node features have shape `(N,(L+1)^2,C)`, with one canonical copy per angular degree `0..L` and `C=sphere_channels`. Message edges in this model use the negated canonical displacement:

$$
 v_e=r_{source(e)}-r_{target(e)}-s_eA_{batch(source(e))}.
$$

`edge_distance` has shape `(E,)`, `edge_distance_vec` is the `(E,3)` vector above, and messages are reduced onto `target`. Topology is explicitly prepared before forward, edge lengths must be nonzero, and element indices and table upper bounds match between input preparation and the actual embedding table. Framework input entry points are described in [graphs and source fields](../conversion/input_fields.md).

The backbone first shallow-copies the input dictionary and writes current geometry, `node_embedding`, `displacement`, `orig_cell`, `edge_distance`, and `edge_distance_vec` into the working dictionary. Gradient mode enables `requires_grad` on the original position tensor, and its state takes effect along the input reference.

## Edge Coordinates and Derivative Policies {#frames}

`EdgeFrame` generates forward/inverse representation matrices for all `L`, while the locally retained range is determined by subsequent `M` projection. `global_basis=canonical` folds the source coordinate basis into the geometric frame, and node coefficients use the package's canonical real basis.

The backbone uses the `sampled_cartesian` base frame. `direct_forces=True` sets `gradient_mode=detached`, while `False` sets `gradient_mode=masked`. The latter preserves the source's rotation derivatives and near-pole masking behavior. `ESENModel`'s `gradient` construction sets `masked` in sync, and both regular and DeNS models use the same construction path.

Random transverse frames are generated on every evaluation; canonical transforms, `M` truncation, and near-pole rules for full local operations are explained in the shared geometry page. Displacements, representation matrices, and their numerical precision are documented in [edge coordinate frames](../nn/edge_frames.md).

## Distance, Type, and Axisymmetric Initialization {#embedding}

Type embeddings initialize only `l=0`. Edge scalars concatenate the distance basis and both endpoint type embeddings, with width `num_distance_basis+2*edge_channels`. `sphere_channels`, `edge_channels`, and `hidden_channels` control node, edge-scalar, and nonlinear hidden widths, respectively.

`GaussianSmearing` persistently stores source centers and exponential coefficients. `EnvelopedBesselBasis` uses dimensionless learnable frequencies and a `p=5` envelope, with the positive-distance formula

$$
 R_n(r)=c(r)\sqrt{2/r_c^3}\,\frac{\sin(\omega_n r/r_c)}{r/r_c}.
$$

This wrapper uses the source's undefined branch for the zero-distance quotient. `use_envelope` also controls envelope multiplication on axisymmetric initialization and message outputs, while radial bases with built-in envelopes evaluate according to their own definitions.

`EdgeDegreeEmbedding` generates per-degree `m=0` coefficients with a radial network, inverse-rotates into global increments, divides by the fixed `rescale_factor=5`, sums by `target`, and adds to initial nodes. Rotations and axisymmetric lifting reuse shared primitives.

## Dual SO(2) Messages and Node Feed-Forward {#blocks}

The two pre-normalized residuals of each layer are

$$
 u=x+\operatorname{Edgewise}(\operatorname{Norm}_1(x)),\qquad
 y=u+\operatorname{Atomwise}(\operatorname{Norm}_2(u)).
$$

`Edgewise` concatenates both endpoint nodes, rotates, and restricts to `m_block` local coefficients. Frequency `m` has `L-m+1` copies and `2*C` independent input channels. The first layer of `ESENSO2Convolution` modulates inputs with radial scalars and applies shared complex linear maps; the second layer maps hidden channels back to `C`, followed by inverse rotation and reduction.

`act_type=gate` uses `SphericalGate`, where extra zero-frequency outputs generate gates for each higher degree and scalars are activated separately. `act_type=s2` evaluates on a local grid via `SphericalGridActivation` and replaces `l=0` with an independent scalar branch.

`mlp_type=spectral` uses two per-degree linear layers and gates generated from global scalars. `mlp_type=grid` uses a three-layer unbiased channel MLP with two `SiLU` activations, computed via global spherical projection and back-projection. `GridOperation` absorbs the actual `m_block`/`l_major` order and source fixed coefficient basis into the declared routing and matrices.

`layer_norm`, `layer_norm_sh`, and `rms_norm_sh` under `normalization` select the `degree`, `higher`, and `all` statistics of the shared `SphericalNorm`, respectively. Finite-sampling error of grid nonlinearities and spectral operations are interpreted under their respective symmetry contracts; see [grids](../primitives/grid.md#quadrature) and [normalization](../primitives/normalization.md).

When there are no message edges, the backbone skips residual blocks and returns initial embeddings after final normalization. `activation_checkpointing=True` uses non-reentrant recomputation on blocks.

## Energy, Direct Forces, and Geometric Derivatives {#readout}

`ESENReadout` holds independent energy/force heads and consumes the already computed backbone dictionary. `ESENModel` registers `backbone` and wires the same readout.

| `mode` | Returned Physical Quantities |
|---|---|
| `energy` | `total_energy` reduced per graph from a node scalar MLP |
| `direct` | `total_energy` and physical `forces` recovered linearly from `l=1` |
| `force` | direct `forces` from `l=1` |
| `gradient` | `total_energy`, plus geometric derivatives configured by `regress_forces`/`regress_stress` |

All modes return `node_embedding`. `total_energy` has shape `(B,)`, `forces` has shape `(N,3)`, and `stress` is row-major `(B,9)`. `reduce=sum` or `mean` corresponds to graph summation or division by `natoms`, and `gradient` mode requires `sum`.

Derivative forces and stress are defined as

$$
 F=-\partial E/\partial r,\qquad
 \sigma_b=|\det A_b|^{-1}\partial E/\partial\epsilon_b.
$$

Strain acts on positions and unit cells via a symmetric `displacement`, and volume preserves the AD path of the actual unit cell. The stress branch requires valid `cell` and the strain computation graph, and simultaneously returns its position-derivative forces. Both backbone and readout open a gradient context inside the `gradient` path when `regress_forces` is enabled.

`create_graph` is determined by the `training` state of the readout head, and `autograd.grad` in regular evaluation consumes the corresponding computation graph. Downstream derivative targets and multiple derivative heads sharing the backbone are organized around this graph lifetime.

```python
import torch
from equitorch.processing import ase_neighborlist
from equitorch.convert.base.graphs import atomic_geometries
from equitorch.nn.models.esen import ESENBackbone, ESENModel

data = atomic_geometries({
    "pos": torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]]),
    "atomic_numbers": torch.tensor([1,6,8]),
},r_max=3.,neighborlist=ase_neighborlist)
backbone = ESENBackbone(
    max_num_elements=10,sphere_channels=2,hidden_channels=3,
    lmax=1,mmax=1,edge_channels=3,num_distance_basis=4,num_layers=1,
    act_type="gate",mlp_type="spectral",regress_stress=True,
)
model = ESENModel(backbone,mode="gradient")
result = model(data)
assert result["total_energy"].shape == (1,)
assert result["forces"].shape == (3,3)
assert result["stress"].shape == (1,9)
```

## DeNS Input Conditioning and Output Selection {#denoising}

When `denoising_pos_forward=True`, `ESENDeNSBackbone` reads physical `forces` `(N,3)`, computes `component` spherical harmonics of the unit force direction, multiplies by force magnitude divided by `sqrt(3)`, and applies the optional `noise_mask` before the per-degree linear layer. The initial node increment is

$$
 \Delta x_i=\operatorname{SO3Linear}\!\left[M_i\frac{\|f_i\|}{\sqrt3}Y(\widehat f_i)\right].
$$

Regular mode feeds zeros into this linear layer, with `l=0` bias present as defined by the actual layer. `noise_mask` uses a `(N,)` boolean tensor so that output selection aligns with its bitwise complement.

`ESENDeNSReadout`/`Model` adds an independent `l=1` denoising head. In denoising-position mode, when `mask` is present it returns `M*f_denoise+(1-M)*f_physical`, and when absent returns all denoising vectors; regular mode uses the physical branch. In `gradient` denoising-position mode, `energy` is multiplied by zero before differentiation, and the returned energy and corresponding physical derivatives are computed on that graph. `denoising_pos=False` disables this independent head according to the source configuration.

## Optional Rank-2 Numerical Definitions {#rank2}

`ESENRank2Head` passes detached edge spherical harmonics through `sphharm_norm`, contracts them with target-node or concatenated-endpoint features, and applies scalar `LayerNorm` to form edge scalar channels. Factorized mode feeds these channels into a scalar MLP and an MLP processing five quadrupole components, producing `(B,1)` and `(B,5)` after node mean and graph reduction, and then reconstructs `(B,9)` via `SymmetricTensorReadout(execution=factorized,coefficient_basis=cyclic)`.

Non-factorized mode multiplies the nine components of the outer product of edge displacements with the scalar channels, then applies a source-component MLP and reduction to return `(3*B,3)`. `edge_level_mlp` determines whether the MLP precedes or follows node aggregation, `extensive` selects graph `sum`/`mean`, and factorized + `extensive` additionally divides by `avg_num_nodes`.

Rotations mix the five `m` components of the quadrupole, whereas a componentwise channel MLP generally satisfies $g(D^2(R)q)\ne D^2(R)g(q)$. Consequently, the output of this nonlinearity generally loses the original quadrupole transformation law, and the nine-Cartesian-component branch is subject to the same commutation relation. Equivariance of linear `Factorize` reconstruction presupposes that its input coefficients follow the corresponding representation law.

`detach` after spherical harmonic evaluation treats those angular values as subsequent AD constants, severing geometric derivative connections there. That belongs to the derivative-graph definition, while the componentwise nonlinearity explains the forward rotation defect above.

The return key is `output_name`, and in factorized mode `output_name+'_isotropic'` and `output_name+'_anisotropic'` are also returned.

## Named Multi-Head Outputs Sharing a Backbone {#hydra}

`ESENHydraModel` computes the backbone only once. `ESENReadout`-style heads read the working dictionary, while other tensor heads consume data and embeddings via `(prepared,prepared)`. `total_energy` in readout results is renamed to `energy` in Hydra, and hidden node fields are removed from that physical head's results.

`pass_through=False` returns `{head_name: output_dict}`, whereas `True` unpacks outputs in head registration order, with later heads overwriting identically named fields. Each head holds independent parameters, and backbone fields and derivative graphs are reused according to the shared readout order.

## Source State and Verification Scope {#conversion}

`from_reference` in `equitorch.convert.models.esen` creates the backbone, physical heads, DeNS, or Hydra compositions according to the actual source configuration and migrates training/frozen states. Scalar networks, `SO(2)` convolutions, fixed grid matrices, normalizations, and `rank-2` parameters are wired through the general session plan. Input/output preparation preserves current geometry and physical XYZ fields, and conversions between canonical node coefficients and the source basis are declared by head type.

Normal calls for standalone radial/local blocks, full model factories, named multi-heads, and source output preparation are described in [radial convolution and multi-head model conversion](../conversion/esen_models.md).

Spectral structure, finite-grid approximations, and source component nonlinearities are checked separately for numerical values and symmetries, and input/parameter derivative scopes are declared via `VerificationReport`. Actual boundaries of source finite spherical grids, `rank-2`, and higher-order AD are recorded with the verified configurations; methodology is described in [numerical verification](../conversion/verification.md).

## API {#api}

::: equitorch.nn.models.esen.ESENBackbone
::: equitorch.nn.models.esen.backbone.EdgeDegreeEmbedding
::: equitorch.nn.models.esen.blocks.normalization
::: equitorch.nn.models.esen.ESENBlock
::: equitorch.nn.models.esen.blocks.Edgewise
::: equitorch.nn.models.esen.blocks.GridOperation
::: equitorch.nn.models.esen.ESENSO2Convolution
::: equitorch.nn.models.esen.radial.GaussianSmearing
::: equitorch.nn.models.esen.EnvelopedBesselBasis
::: equitorch.nn.models.esen.ESENReadout
::: equitorch.nn.models.esen.ESENModel
::: equitorch.nn.models.esen.ESENHydraModel
::: equitorch.nn.models.esen.ESENDeNSBackbone
::: equitorch.nn.models.esen.ESENDeNSReadout
::: equitorch.nn.models.esen.ESENDeNSModel
::: equitorch.nn.models.esen.ESENRank2Head
