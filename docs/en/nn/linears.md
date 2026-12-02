# Spherical Layouts and Feature-Group Linear Compositions

Building upon the general [per-irrep linear primitives](../primitives/linears.md), the modules on this page declare concrete shape contracts and weight-sharing policies for single-copy spherical layouts, truncated frequencies, or a feature-group axis $F$.

## Degree-wise Mixing of Spherical Coefficient Channels {#degree-channel}

`SphericalChannelLinear` accepts full SO(3) spherical coefficients `(...,(L+1)^2,C_in)` with one canonical copy per degree and outputs `(...,(L+1)^2,C_out)`. Components of the same degree share a channel matrix, and an optional bias acts only on degree 0. Linears in Equiformer V2, V3, and UMA use this implementation.

`DegreeChannelLinear` accepts explicit feature groups `(...,D,F,C_in)` and outputs `(...,D,F,C_out)`. All copies and retained components of the same degree share a channel matrix; when `num_focus=None`, groups also share the matrix, whereas specifying $F$ gives each group independent parameters. Enabling bias requires having exactly one degree-0 copy. Full layouts transform under SO(3), while truncated layouts transform under local SO(2). Grid compositions can fold coordinate frames and channels into the last axis of this matrix.

Both compositions reuse `PerIrrepLinear`. When canonical copies within the same representation label need to be mixed, use [PerIrrepLinear](../primitives/linears.md#so3) directly.

## Independent SO(2) Maps Within Feature Groups {#feature-groups}

`FocusSO2Linear` retains the feature-group axis as an independent parameter index. Both ends must declare channels, with inputs `(...,D_in,F,C_in)` mapping to outputs `(...,D_out,F,C_out)`. Each frequency stores $F$ matrices, expressing per-group computation via external weights, `joint`, and `einsum` in [SO2Linear](../primitives/o2_ops.md#linear).

Group weights are initialized normally with the same scale as the frequency primitive. `bias_copy` can select a zero-frequency output copy to provide a bias for each group and output channel, defaulting to no bias. This composition is used for independent feature-group transforms in SeZM; see [representation layout](../irreps/layout.md#feature-groups) for the relationship among groups, heads, and channels.

## API {#api}

::: equitorch.nn.FocusSO2Linear
    options:
      heading_level: 3

::: equitorch.nn.linears.SphericalChannelLinear
    options:
      heading_level: 3

::: equitorch.nn.linears.DegreeChannelLinear
    options:
      heading_level: 3
