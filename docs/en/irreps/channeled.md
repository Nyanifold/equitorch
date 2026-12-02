# Canonical Copies and Independent Channels

Copies of the same degree in an equivariant representation can be factored into canonical copies and independent channels as needed by operations. `ChanneledIrreps` pairs a base representation with a positive integer channel count $C$, allowing tensor-product channel connections, per-copy parameters, and storage layouts to be fixed at construction time. It supports both SO(3)/O(3) and SO(2) real representations.

## Mathematical Factorization and Storage {#definition}

Given a base representation $\mathcal I=\bigoplus_a\mu_aV_a$ with $d_a=\dim V_a$, the channeled space is

$$
 V=\left(\bigoplus_a V_a\otimes\mathbb R^{\mu_a}\right)\otimes\mathbb R^C,
 \qquad \dim V=C\sum_a\mu_ad_a.
$$

For SO(3)/O(3), $d_a=2l_a+1$; for SO(2), zero frequency has dimension 1 and positive frequencies have dimension 2. Group actions act on $V_a$, while canonical copies $\mu_a$ and channels $C$ remain invariant. Different degrees may have different numbers of canonical copies.

Canonical explicit-channel storage is `(...,D,C)` where $D=\sum_a\mu_ad_a$, with a conceptual per-block view `(...,d_a,mu_a,C)`. Plain representations typically use `(...,D)`. Even when $C=1$, an explicit channel declaration retains the channel axis. Specific module interfaces may also declare flat storage—for example, `PerIrrepLinear` consumes `(...,D*C)`—so check the module's shape contract before use.

Explicitly separating canonical copies from channels also enables specifying `uuu`, `u1u`, or `uu1` connections for channel-wise tensor products. Linear maps may mix copies and channels as defined; this mathematical factorization does not require every operator to act independently across channels.

## Construction and Representation Systems {#construction}

The container accepts an existing representation object or parses a string, integer cap, or block collection into a concrete representation upon construction. The third argument `group` accepts `"O2"`, `"SO2"`, `"O3"`, `"SO3"`, or the corresponding representation classes (`Irreps`, `IrrepsO2`). When omitted, existing objects retain their own system, strings prefixed with `"o2:"` / `"so2:"` are parsed by `IrrepsO2`, and other inputs are parsed by `Irreps`. A `TypeError` is raised if an explicit `group` conflicts with an existing object's type.

```python
from equitorch import ChanneledIrreps, Irreps, IrrepsO2

spec = ChanneledIrreps("2x0+3x1+2x2", 64, "SO2")
base, channels = spec
assert base == IrrepsO2("2x0+3x1+2x2")
# D = 2 + 3*2 + 2*2 = 12, explicit channel layout is (...,12,64)

o2 = ChanneledIrreps("o2:2x0e+1x0o+3x1", 64)  # Prefix automatically infers O(2)
so3 = ChanneledIrreps(3, 64, "SO3")  # Base irreps are 0+1+2+3
o3 = ChanneledIrreps(Irreps.spherical(3), 64, "O3")  # Base irreps are 0e+1o+2e+3o
```

The object validates $C$ as a positive integer, unpacks as `(irreps,num_channels)`, and supports copying, pickling, and channel-validated `_replace`. `channeled_coerce` also accepts a 2-tuple `(irrep_spec, num_channels)` and parses it according to its `group` parameter.

Identical strings can have different dimensions under different groups. `IrrepsLayout` validates the trailing axis according to the declaration. Layout constructors default to `group=Irreps`, while SO(2) layouts use `group=SO2RealIrreps`.

## Declaring Channels from Actual Multiplicities {#actual}

`ChanneledIrreps.from_actual(actual,C)` factors each block's actual multiplicity $\nu_a$ as $\mu_aC$. The given $C$ must divide every actual multiplicity evenly, returning a representation in the same system with canonical multiplicities $\mu_a=\nu_a/C$.

```python
from equitorch import ChanneledIrreps, Irreps

spec = ChanneledIrreps.from_actual(Irreps("6x0e+3x1o"), 3)
# base is 2x0e+1x1o, C=3
```

This method accepts canonical SO(3)/O(3) or SO(2) representation objects, and strings are parsed as SO(3)/O(3). Empty representations may also be paired with a valid $C$. It constructs metadata only; tensor reordering and source copy ordering are handled by [Storage Layout Plans](layout.md).

## API {#api}

::: equitorch.ChanneledIrreps
    options:
      docstring_options:
        warn_unknown_params: false

::: equitorch.channeled_coerce
