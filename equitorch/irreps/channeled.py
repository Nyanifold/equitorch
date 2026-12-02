r"""配对基础不可约表示与独立通道数。

ChanneledIrreps 是经过通道数校验的不可变命名元组，支持 SO(3)/O(3) 与
SO(2) 实表示。规范显式通道布局为 (...,D,C)，基础表示维数 D 由所属群确定。
"""

from __future__ import annotations

from collections import namedtuple
from typing import Literal, Union

from .o3 import Irreps
from .o2 import IrrepsO2

# 支持独立通道轴的表示体系。
AnyIrreps = Union[Irreps, IrrepsO2]
Group = Literal["O2", "SO2", "O3", "SO3"] | type[Irreps] | type[IrrepsO2]


def _has_o2_prefix(irreps: object) -> bool:
    return isinstance(irreps, str) and irreps.strip().lower().startswith(("o2:", "so2:"))


def _representation_class(
    group: Group | None,
) -> tuple[type[Irreps] | type[IrrepsO2] | None, bool | None]:
    if group is None:
        return None, None
    if group == "O3":
        return Irreps, True
    if group == "SO3":
        return Irreps, False
    if group is Irreps:
        return Irreps, None
    if group == "O2":
        return IrrepsO2, True
    if group == "SO2":
        return IrrepsO2, False
    if group is IrrepsO2:
        return IrrepsO2, None
    raise TypeError(
        "group must be 'O2', 'SO2', 'O3', 'SO3', Irreps or IrrepsO2"
    )


def _validate_channels(num_channels: int) -> None:
    if (
        isinstance(num_channels, bool)
        or not isinstance(num_channels, int)
        or num_channels < 1
    ):
        raise ValueError("num_channels must be a positive integer")


class ChanneledIrreps(namedtuple("_ChanneledIrreps", ("irreps", "num_channels"))):
    r"""将不可约表示与独立通道维配对。

    存储形状为 (...,total_dim,C)，其中
    $\text{total\_dim}=\sum_i d_i\mathrm{mul}_i$。
    SO(3)/O(3) 的 d_i=2l_i+1，SO(2) 的零频 d_i=1、正频 d_i=2。
    概念块视图为 (...,ir.dim,mul,C)，通道在末尾。对象为经过验证的不可变
    命名元组，支持原生元组构造与解包，同时支持 Irreps 和 SO2RealIrreps。

    数学定义为

    $$
    \begin{gathered}
    V=\left(\bigoplus_aV_a\otimes\mathbb R^{\mu_a}\right)\otimes\mathbb R^C,\qquad\dim V=C\sum_a\mu_a d_a
    \end{gathered}
    $$

    Args:
        irreps (Irreps | SO2RealIrreps | str | int | Sequence): 表示对象或
            用于构造表示的字符串、整数上限或表示块集合。
        num_channels (int): 正整数通道数。
        group (str | type | None): 表示体系，接受 `"SO2"`、`"SO3"` 或对应
            表示类。缺省时保留已有表示对象的类型，其他输入由 Irreps 构造。

    Example: 示例
        ```python
        ci = ChanneledIrreps("2x0+3x1+2x2", 64, "SO2")
        ir, C = ci  # 元组解包
        C  # 64
        ```
    """

    __slots__ = ()

    irreps: AnyIrreps
    num_channels: int

    def __new__(cls, irreps, num_channels: int, group: Group | None = None):
        _validate_channels(num_channels)
        representation_class, parity_flag = _representation_class(group)
        if isinstance(irreps, (Irreps, IrrepsO2)):
            if representation_class is not None and not isinstance(
                irreps, representation_class
            ):
                raise TypeError(
                    f"Expected {representation_class.__name__}, got {type(irreps).__name__}"
                )
            if isinstance(irreps, IrrepsO2) and parity_flag is not None:
                if irreps.has_parity != parity_flag:
                    raise ValueError(
                        f"Expected {'O2' if parity_flag else 'SO2'} irreps, "
                        f"got {irreps.group_name} irreps"
                    )
            elif isinstance(irreps, Irreps) and parity_flag is not None and len(irreps) > 0:
                if irreps.has_parity != parity_flag:
                    raise ValueError(
                        f"Expected {'O3' if parity_flag else 'SO3'} irreps, "
                        f"got {'O3' if irreps.has_parity else 'SO3'} irreps"
                    )
        else:
            if representation_class is None:
                target_cls = IrrepsO2 if _has_o2_prefix(irreps) else Irreps
                irreps = target_cls(irreps)
            elif representation_class is IrrepsO2:
                irreps = IrrepsO2(irreps, o2=parity_flag)
            else:
                irreps = Irreps(irreps)
                if parity_flag is not None and len(irreps) > 0 and irreps.has_parity != parity_flag:
                    raise ValueError(
                        f"Expected {'O3' if parity_flag else 'SO3'} irreps, "
                        f"got {'O3' if irreps.has_parity else 'SO3'} irreps"
                    )
        return super().__new__(cls, irreps, num_channels)

    @classmethod
    def _make(cls, iterable):
        values = tuple(iterable)
        if len(values) != 2:
            raise TypeError("ChanneledIrreps requires representation and channel count")
        return cls(*values)

    def __repr__(self) -> str:
        return (
            f"ChanneledIrreps(irreps={self.irreps}, num_channels={self.num_channels})"
        )

    @classmethod
    def from_actual(cls, irreps: AnyIrreps, num_channels: int) -> "ChanneledIrreps":
        r"""实际副本数包含通道倍数时显式声明 C。

        Args:
            irreps: 副本数为 μ*C 的实际规范 Irreps 或 SO2RealIrreps。
                来源块序由独立布局计划处理。
            num_channels: 显式声明的正独立通道数 C。

        Returns:
            副本数为 μ 的基础表示及给定 C 的配对。

        Raises:
            ValueError: C 无效或无法整除某个实际副本数。
        """
        if isinstance(irreps, str):
            irreps = IrrepsO2(irreps) if _has_o2_prefix(irreps) else Irreps(irreps)
        if not isinstance(irreps, (Irreps, IrrepsO2)):
            raise TypeError("Actual representations must be Irreps or IrrepsO2")
        if (
            isinstance(num_channels, bool)
            or not isinstance(num_channels, int)
            or num_channels < 1
            or any(mu % num_channels for mu, _ in irreps)
        ):
            raise ValueError("Declared channels must divide every actual multiplicity")
        base = (
            IrrepsO2([(mu // num_channels, ir) for mu, ir in irreps], o2=irreps.has_parity)
            if isinstance(irreps, IrrepsO2)
            else Irreps([(mu // num_channels, ir) for mu, ir in irreps])
        )
        return cls(base, num_channels)


def channeled_coerce(
    x: ChanneledIrreps | tuple[object, int],
    *,
    group: Group | None = None,
) -> ChanneledIrreps:
    r"""将输入规范化为 ChanneledIrreps。

    接受 ChanneledIrreps 或 (表示声明, 通道数) 二元组。

    数学定义为

    $$
    \begin{gathered}
    (\mathcal I,C)\longmapsto\operatorname{ChanneledIrreps}(\mathcal I,C)
    \end{gathered}
    $$

    Args:
        x: 待规范化输入。
        group (str | type | None): 表示体系，取值与 ChanneledIrreps 相同。

    Returns:
        验证后的 ChanneledIrreps 实例。

    Raises:
        TypeError: 输入类型无法识别或显式表示体系不匹配。
        ValueError: num_channels 非正整数。
    """
    if isinstance(x, tuple) and len(x) == 2:
        irreps, c = x
        value = ChanneledIrreps(irreps, c, group)
        if isinstance(x, ChanneledIrreps) and value.irreps is irreps:
            return x
        return value

    raise TypeError(
        f"Cannot coerce {type(x)} to ChanneledIrreps; "
        "expected ChanneledIrreps or (representation, num_channels) tuple"
    )
