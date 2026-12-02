# 物理单位、元素表与模型物种

物理常数决定数值单位，元素表提供按原子序数查找的化学数据，模型物种表决定学习参数的类型行。这三种信息在数据准备、径向函数及物理读出之间按各自声明连接。

## 单位因子与导数 {#units}

equitorch.constants 导出 Python 数值。名称 A_TO_B 表示将 A 单位的数值乘以该因子得到 B 单位的数值。源码中的物理常数采用标注的 CODATA 2018/ASE 约定，单位换算通过固定值及其倒数定义。

| 数值类别 | 导出项及目标单位 |
|---|---|
| 数学周期 | TAU=2*pi |
| 原子能量 | HARTREE_TO_EV、EV_TO_HARTREE |
| 摩尔能量 | KCAL_PER_MOL_TO_EV、EV_TO_KCAL_PER_MOL、KJ_PER_MOL_TO_EV、EV_TO_KJ_PER_MOL |
| 摩尔/原子能量 | KCAL_PER_MOL_TO_HARTREE、HARTREE_TO_KCAL_PER_MOL |
| 毫电子伏 | MEV_TO_EV、EV_TO_MEV |
| 原子长度 | BOHR_TO_ANGSTROM、ANGSTROM_TO_BOHR、BOHR_TO_M、M_TO_BOHR |
| 埃与米 | ANGSTROM_TO_M、M_TO_ANGSTROM |
| 动力学常数 | HBAR_EV_S、C_LIGHT_M_S、KB_EV_K、ELECTRON_MASS_KG、AMU_KG |

网络按传入的数值求值，位置、截断、标签及读出单位由调用方统一。这里的力采用 $F=-\partial E/\partial r$，应力采用 $\sigma=V^{-1}\partial E/\partial\epsilon$，其中应变 $\epsilon$ 无量纲，体积 $V$ 随三个空间长度轴缩放。

设正单位因子给出 E'=aE、r'=br，则 $V'=b^3V$。对能量应用链式法则，相应的力和应力数值满足

$$
 F'=\frac{a}{b}F,\qquad \sigma'=\frac{a}{b^3}\sigma.
$$

固定单位因子随张量乘法进入自动微分，数据归一化和学习参数的单位通过模型输入与读出共同确定。具体物理导数见[物理读出](../nn/physical_readout.md)。

## 各元素表的索引域 {#elements}

| 表 | 域与数值语义 |
|---|---|
| ATOMIC_NUMBER_TO_SYMBOL | 原子序数 1..98 到 IUPAC 符号 |
| SYMBOL_TO_ATOMIC_NUMBER | 上述符号的反向映射，大小写按化学符号 |
| ATOMIC_MASSES | 1..98 的固定质量，单位 u |
| VDW_RADII | 1..20 的范德华半径，单位 Å |
| COVALENT_RADII | 长度 119 的 tuple，直接按 Z=0..118 索引，单位 Å |
| MAX_ATOMIC_NUMBER | 符号字典的最大键，为 98 |

质量表的源码来源标注为 NIST，以主要同位素质量为主；范德华表标注 Bondi/Mantina，共价半径为参考 MACE 中固定的 ASE/Cordero 表。质量表为每个元素保存一个具体数值，计算按表中值进行。

MAX_ATOMIC_NUMBER 描述符号字典的覆盖范围。SpeciesTable 和通用几何输入的元素上界依据 COVALENT_RADII 的长度检查，覆盖 1..118。共价表的 0 项为未知元素半径占位值 0.2，数据准备中的物理原子序数要求正整数。MACE 径向组合将所需表转换为模块数值状态。

## 查表函数与返回类型 {#lookup}

atomic_number 对 Python int 直接返回原输入，对字符串按 SYMBOL_TO_ATOMIC_NUMBER 查找。整数直通保留输入的实际 Python 对象，因此 bool 也满足这一分支。该函数只负责这一查找规则。

chemical_symbol 按符号表查 Z，atomic_mass 先解析符号/整数再查质量表，缺失键抛出 KeyError。vdw_radius 先解析符号，再用 VDW_RADII.get 查找，未收录整数返回 None，未知符号在解析时抛出 KeyError。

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

这些函数返回 Python 标量或字符串，张量类型编码在 SpeciesTable.encode 中处理。模型类型顺序由显式 SpeciesTable 确定，参数转换沿该顺序连接类型行，数据接口见[物种与条件](index.md#species)。

## API {#api}

::: equitorch.constants.atomic_number
::: equitorch.constants.chemical_symbol
::: equitorch.constants.atomic_mass
::: equitorch.constants.vdw_radius
