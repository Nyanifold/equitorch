# Physical Units, Element Tables, and Model Species

Physical constants determine numerical units, element tables provide chemical data indexed by atomic number, and model species tables determine type rows for learned parameters. These three pieces of information connect across data preparation, radial functions, and physical readouts according to their respective declarations.

## Unit Factors and Derivatives {#units}

`equitorch.constants` exports Python numeric values. A name `A_TO_B` denotes the factor by which a value in unit A is multiplied to obtain unit B. Physical constants in the source follow documented CODATA 2018 / ASE conventions, and unit conversions are defined via fixed values and their reciprocals.

| Category | Exported Symbols and Target Units |
|---|---|
| Mathematical period | `TAU=2*pi` |
| Atomic energy | `HARTREE_TO_EV`, `EV_TO_HARTREE` |
| Molar energy | `KCAL_PER_MOL_TO_EV`, `EV_TO_KCAL_PER_MOL`, `KJ_PER_MOL_TO_EV`, `EV_TO_KJ_PER_MOL` |
| Molar / atomic energy | `KCAL_PER_MOL_TO_HARTREE`, `HARTREE_TO_KCAL_PER_MOL` |
| Millielectronvolt | `MEV_TO_EV`, `EV_TO_MEV` |
| Atomic length | `BOHR_TO_ANGSTROM`, `ANGSTROM_TO_BOHR`, `BOHR_TO_M`, `M_TO_BOHR` |
| Angstrom and meter | `ANGSTROM_TO_M`, `M_TO_ANGSTROM` |
| Dynamical constants | `HBAR_EV_S`, `C_LIGHT_M_S`, `KB_EV_K`, `ELECTRON_MASS_KG`, `AMU_KG` |

Networks evaluate directly on the numeric values passed in, so callers keep positions, cutoffs, labels, and readout units consistent. Here forces use $F=-\partial E/\partial r$ and stress uses $\sigma=V^{-1}\partial E/\partial\epsilon$, where strain $\epsilon$ is dimensionless and volume $V$ scales with all three spatial length axes.

Given positive unit factors $E'=aE$ and $r'=br$, we have $V'=b^3V$. By the chain rule applied to energy, the corresponding force and stress values satisfy

$$
 F'=\frac{a}{b}F,\qquad \sigma'=\frac{a}{b^3}\sigma.
$$

Fixed unit factors enter automatic differentiation through tensor multiplication, while units of data normalization and learned parameters are jointly determined by model inputs and readouts. See [Physical Readouts](../nn/physical_readout.md) for concrete physical derivatives.

## Index Domains of Element Tables {#elements}

| Table | Domain and Numerical Semantics |
|---|---|
| `ATOMIC_NUMBER_TO_SYMBOL` | Atomic numbers `1..98` to IUPAC symbols |
| `SYMBOL_TO_ATOMIC_NUMBER` | Inverse map of the symbols above, cased as chemical symbols |
| `ATOMIC_MASSES` | Fixed masses for `1..98` in `u` |
| `VDW_RADII` | Van der Waals radii for `1..20` in `Å` |
| `COVALENT_RADII` | Tuple of length 119 indexed directly by `Z=0..118`, in `Å` |
| `MAX_ATOMIC_NUMBER` | Maximum key in the symbol dictionary, equal to `98` |

The mass table is documented as sourced from NIST (primarily main isotope masses); the van der Waals radii table follows Bondi/Mantina; and covalent radii match the fixed ASE/Cordero table used in reference MACE. The mass table stores a single concrete value per element, and computations use the tabulated values directly.

`MAX_ATOMIC_NUMBER` describes the coverage of the symbol dictionary. Upper bounds on elements for `SpeciesTable` and general geometric inputs are checked against the length of `COVALENT_RADII`, covering `1..118`. Entry 0 of the covalent table is a placeholder radius of `0.2` for unknown elements, while physical atomic numbers in data preparation must be positive integers. MACE radial compositions convert the required tables into module numerical state.

## Lookup Functions and Return Types {#lookup}

`atomic_number` returns Python `int` inputs directly and looks up strings in `SYMBOL_TO_ATOMIC_NUMBER`. Integer pass-through preserves the actual Python object passed in, so `bool` also hits that branch; this function implements only that lookup rule.

`chemical_symbol` looks up `Z` in the symbol table, and `atomic_mass` resolves a symbol or integer before looking up the mass table, raising `KeyError` on missing keys. `vdw_radius` resolves symbols first and then looks up via `VDW_RADII.get`, returning `None` for unlisted integers and raising `KeyError` when resolving an unknown symbol.

```python
import torch
from equitorch.constants import (
    HARTREE_TO_EV,BOHR_TO_ANGSTROM,
    atomic_number,chemical_symbol,atomic_mass,vdw_radius,
)

z = atomic_number("C")
assert chemical_symbol(z) == "C"
assert atomic_mass(z) == 12.0
assert vdw_radius(26) is None
energy_ev = torch.tensor([-.3],dtype=torch.float64) * HARTREE_TO_EV
force_hartree_per_bohr = torch.tensor([[.1,.2,-.1]],dtype=torch.float64)
force_ev_per_angstrom = (
    force_hartree_per_bohr * HARTREE_TO_EV / BOHR_TO_ANGSTROM
)
```

These functions return Python scalars or strings, while tensor type encoding is handled in `SpeciesTable.encode`. Model type ordering is determined by an explicit `SpeciesTable`, and parameter conversion connects type rows along that order; see [Species and Conditions](index.md#species) for data interfaces.

## API {#api}

::: equitorch.constants.atomic_number
::: equitorch.constants.chemical_symbol
::: equitorch.constants.atomic_mass
::: equitorch.constants.vdw_radius
