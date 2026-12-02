"""残差堆栈声明与感知表示结构的随机正则化。"""

import math
import torch
from torch import nn
from torch.nn import functional as F

from ..irreps import ChanneledIrreps, SO2RealIrreps, SphericalLayout, channeled_coerce
from ..core.activations import Gate
from ..core.o2.gate import SO2RealGate


def _validate_residual_stack(length, *, scales, scale_shape, depth):
    r"""校验各独立残差单元，并保留缩放参数坐标的原始形状。
    """
    if depth is not None and len(depth) != length:
        raise ValueError("Residual history stack must match the unit count")
    if scales is not None:
        if len(scales) != length:
            raise ValueError("Residual scale stack must match the unit count")
        if any(
            not isinstance(value, nn.Parameter)
            or not value.is_floating_point()
            or tuple(value.shape) != scale_shape
            for value in scales
        ):
            raise ValueError(
                f"Residual scales must be floating Parameters of shape {scale_shape}"
            )


def _probability(value, *, include_one):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Drop probability must be a real number")
    value = float(value)
    if (
        not math.isfinite(value)
        or value < 0
        or value > 1
        or (value == 1 and not include_one)
    ):
        raise ValueError("Drop probability is outside its supported interval")
    return value


def _graph_count(num_graphs):
    if (
        isinstance(num_graphs, bool)
        or not isinstance(num_graphs, (int, torch.SymInt))
        or num_graphs < 0
    ):
        raise ValueError("num_graphs must be an explicit nonnegative integer")
    return num_graphs


def _batch_check(x, batch):
    if (
        batch is None
        or batch.shape != (x.shape[0],)
        or batch.dtype != torch.long
        or batch.device != x.device
    ):
        raise ValueError(
            "batch must have one int64 graph index per sample on the input device"
        )


def _mask_check(mask, shape, x):
    if (
        tuple(mask.shape) != tuple(shape)
        or mask.device != x.device
        or mask.dtype != x.dtype
        or mask.requires_grad
    ):
        raise ValueError(
            "Explicit mask must match the declared shape/dtype/device and have no gradient"
        )


class GraphDropPath(nn.Module):
    r"""每图采样一次缩放 Bernoulli 变量，丢弃完整残差路径。

    数学定义为

    $$
    \begin{gathered}
    y_i=\frac{M_{b(i)}}{1-p}x_i,\qquad M_b\sim\operatorname{Bernoulli}(1-p),\quad0\le p<1
    \end{gathered}
    $$

    训练时按图采样，求值时为恒等映射。

    Args:
        probability (float): [0,1) 范围内的丢弃概率。来源 p=1 公式会除零，因此
            构造时拒绝，关闭路径可显式提供零值。

    Shape: 形状
        输入 (N,...)，batch (N,)，掩码 (B,1,...)，路径掩码跨全部其余特征、
        表示、特征组及通道坐标共享。

    Note: 说明
        使用参考均匀采样加 floor 的运算顺序，图数 B 由元数据提供。
        显式注入掩码须已按 1/(1-p) 缩放。
    """

    def __init__(self, probability=0.0):
        super().__init__()
        self.probability = _probability(probability, include_one=False)

    def sample_mask(self, x, num_graphs):
        r"""按显式图数采样已经缩放的图路径掩码。

        Args:
            x (torch.Tensor): 浮点特征，定义设备、精度和需广播的特征秩。
            num_graphs (int): 非负图数 B。

        Returns:
            torch.Tensor: (B,1,...) 乘数，非活跃模式返回全一且保留随机状态。
        """
        count = _graph_count(num_graphs)
        shape = (count,) + (1,) * (x.ndim - 1)
        ones = torch.ones(shape, device=x.device, dtype=x.dtype)
        if not self.training or self.probability == 0:
            return ones
        keep = 1 - self.probability
        raw = (keep + torch.rand(shape, device=x.device, dtype=x.dtype)).floor()
        return ones.div(keep) * raw

    def forward(self, x, batch, num_graphs, *, mask=None):
        r"""在每图全部特征坐标共享同一路径乘数。

        Args:
            x (torch.Tensor): 浮点特征 (N,...)。
            batch (torch.Tensor): 同设备 INT64 图编号 (N,)。
            num_graphs (int): 显式非负图数 B。
            mask (torch.Tensor | None): 活跃训练时重放的已缩放掩码，形状 (B,1,...)。

        Returns:
            torch.Tensor: 同形输出，评估或零概率时直接返回输入对象。
        """
        if x.ndim < 1:
            raise ValueError("Graph path input must contain a sample axis")
        _batch_check(x, batch)
        count = _graph_count(num_graphs)
        if not self.training or self.probability == 0:
            return x
        shape = (count,) + (1,) * (x.ndim - 1)
        if mask is None:
            mask = self.sample_mask(x, count)
        else:
            _mask_check(mask, shape, x)
        return x * mask.index_select(0, batch)


class EquivariantDropout(nn.Module):
    r"""采样不变标量掩码并应用共享纯 Gate 内核。

    数学定义为

    $$
    \begin{gathered}
    y_{i a m c}=\frac{M_{i,q(a),c}}{1-p}x_{i a m c},\qquad M\sim\operatorname{Bernoulli}(1-p)\quad(p<1)
    \end{gathered}
    $$

    训练时 p=1 的默认采样为零，显式掩码可覆盖默认采样。一个表示副本的全部 m 共享掩码，SO(2) 余弦/正弦共享掩码。图级及特征组共享按配置广播。

    Args:
        irreps (Irreps | SO2RealIrreps | ChanneledIrreps | str | tuple): 普通或显式
            带通道的 SO(3)/O(3)/实 SO(2) 表示。
        probability (float): [0,1] 范围内的丢弃概率。
        mask_groups (typing.Sequence[int] | None): 按规范副本序排列的逐副本掩码
            索引。None 独立采样各副本，重复索引共享一次采样。
        num_masks (int | None): 显式掩码数，包含未使用随机槽，None 使用最大组号加一。
        component_order (tuple[int, ...] | None): 传入实门的显式 SO(2) 存储置换。
        sampling (str): node 或 graph，图模式需提供 batch 与 num_graphs。
        focus_shape (typing.Sequence[int]): 表示轴之前的显式独立特征组轴。
        share_focus (bool): 是否跨特征组轴广播同一掩码。

    Shape: 形状
        普通输入 (N,*focus,D)，带通道输入 (N,*focus,D,C)，掩码为
        (N_or_B,*focus_mask,num_masks[,C])。各表示分量共享对应副本掩码，
        SO(2) 余弦与正弦共享同一实掩码，奇宇称特征同样适用。

    Note: 说明
        显式掩码为已缩放且无需梯度的随机失活乘数，可用于固定随机路径的
        等变检查及编译对照。
    """

    def __init__(
        self,
        irreps,
        probability=0.5,
        *,
        mask_groups=None,
        num_masks=None,
        component_order=None,
        sampling="node",
        focus_shape=(),
        share_focus=False,
    ):
        super().__init__()
        self.probability = _probability(probability, include_one=True)
        if isinstance(irreps, tuple):
            irreps = channeled_coerce(irreps)
        raw = irreps.irreps if isinstance(irreps, ChanneledIrreps) else irreps
        if isinstance(raw, SO2RealIrreps):
            self.gate = SO2RealGate(None, irreps, component_order=component_order)
        else:
            if component_order is not None:
                raise ValueError(
                    "Component permutations require an explicit SO2 layout"
                )
            self.gate = Gate(None, irreps)
        self.layout = self.gate.layout
        if self.layout.num_copies < 1:
            raise ValueError("Dropout requires a nonempty representation")
        groups = (
            tuple(range(self.gate.num_gates))
            if mask_groups is None
            else tuple(mask_groups)
        )
        if len(groups) != self.gate.num_gates or any(
            isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in groups
        ):
            raise ValueError("mask_groups must provide one nonnegative index per copy")
        self.num_masks = max(groups) + 1 if num_masks is None else num_masks
        if (
            isinstance(self.num_masks, bool)
            or not isinstance(self.num_masks, int)
            or self.num_masks <= max(groups)
        ):
            raise ValueError("num_masks does not cover the declared group indices")
        self.focus_shape = tuple(focus_shape)
        if sampling not in ("node", "graph") or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 1
            for n in self.focus_shape
        ):
            raise ValueError("Invalid sampling or focus declaration")
        self.sampling, self.share_focus = sampling, bool(share_focus)
        self.register_buffer(
            "mask_groups", torch.tensor(groups, dtype=torch.long), persistent=False
        )

    @property
    def component_mask_indices(self):
        r"""返回各存储表示分量对应的精确掩码索引。"""
        return self.mask_groups.index_select(0, self.gate.gate_indices)

    def _shape(self, x, num_graphs):
        self.layout.validate(x)
        trailing = 2 if self.layout.channeled else 1
        if (
            x.ndim != 1 + len(self.focus_shape) + trailing
            or tuple(x.shape[1:-trailing]) != self.focus_shape
        ):
            raise ValueError(
                "Input focus/sample axes differ from the declared dropout layout"
            )
        count = x.shape[0] if self.sampling == "node" else _graph_count(num_graphs)
        focus = (1,) * len(self.focus_shape) if self.share_focus else self.focus_shape
        return (
            count,
            *focus,
            self.num_masks,
            *((self.layout.channels,) if self.layout.channeled else ()),
        )

    def sample_mask(self, x, *, num_graphs=None):
        r"""按声明采样域、特征组和槽数生成缩放掩码。

        Args:
            x (torch.Tensor): 符合构造期布局的浮点特征。
            num_graphs (int | None): 图采样时要求显式非负图数。

        Returns:
            torch.Tensor: 与声明采样形状匹配的乘数，默认采样在 p=1 时为零。
        """
        shape = self._shape(x, num_graphs)
        ones = torch.ones(shape, device=x.device, dtype=x.dtype)
        return F.dropout(ones, self.probability, self.training, inplace=True)

    def forward(self, x, *, batch=None, num_graphs=None, mask=None):
        r"""按固定副本路由应用不变随机失活乘数。

        Args:
            x (torch.Tensor): (N,*focus,D) 或显式通道 (N,*focus,D,C)。
            batch (torch.Tensor | None): 图采样的同设备 INT64 节点图编号 (N,)。
            num_graphs (int | None): 图采样的显式图数，节点采样不消费该参数。
            mask (torch.Tensor | None): 活跃训练时覆盖默认采样的已缩放乘数，
                形状、精度和设备须匹配计划，且不求梯度。

        Returns:
            torch.Tensor: 同形输出，非活跃模式返回输入对象并忽略 mask。
        """
        shape = self._shape(x, num_graphs)
        if self.sampling == "graph":
            _batch_check(x, batch)
        elif batch is not None or num_graphs is not None:
            raise ValueError("Node sampling does not consume graph metadata")
        if not self.training or self.probability == 0:
            return x
        if mask is None:
            mask = self.sample_mask(x, num_graphs=num_graphs)
        else:
            _mask_check(mask, shape, x)
        if self.sampling == "graph":
            mask = mask.index_select(0, batch)
        mask = mask.index_select(-2 if self.layout.channeled else -1, self.mask_groups)
        expected = list(x.shape)
        expected[-2 if self.layout.channeled else -1] = self.gate.num_gates
        return self.gate(x, mask.expand(expected))


def spherical_dropout(
    layout: SphericalLayout, channels, probability, *, sharing="degree", **options
):
    r"""按球面布局构建掩码共享计划。

    数学定义为

    $$
    \begin{gathered}
    y_{i l a m c}=M_{i,q(l,a,|m|),c}x_{ilamc}/(1-p),\quad M\sim\operatorname{Bernoulli}(1-p)\quad(p<1)
    \end{gathered}
    $$

    一个表示副本的全部分量共享掩码。其他广播轴、求值行为和 p=1 按 EquivariantDropout 的契约处理。

    Args:
        layout: 显式 L、M、副本数与分量顺序。
        channels (int): 独立通道数 C。
        probability (float): 丢弃概率。
        sharing (str): all、degree 或局部 degree_offset，即 l-|m|。
        **options (object): EquivariantDropout 的显式特征组与采样策略。

    Returns:
        EquivariantDropout: 按构造期计划配置的随机失活模块。
    """
    if sharing not in ("all", "degree", "degree_offset"):
        raise ValueError("Unknown spherical mask sharing")
    full = layout.is_full_so3 and layout.order == "l_major"
    if sharing == "degree_offset" and full:
        raise ValueError("l-|m| masks require a local SO2 field")
    if full:
        spec = ChanneledIrreps(layout.so3_irreps, channels)
        groups = [
            degree
            for degree, count in enumerate(layout.multiplicities)
            for _ in range(count)
        ]
        component_order = None
    else:
        spec = ChanneledIrreps(layout.so2_irreps, channels)
        groups = [
            degree - (m if sharing == "degree_offset" else 0)
            for m in range(layout.mmax + 1)
            for degree in range(m, layout.lmax + 1)
            for _ in range(layout.multiplicities[degree])
        ]
        component_order = layout.component_order
    return EquivariantDropout(
        spec,
        probability,
        mask_groups=(0,) * len(groups) if sharing == "all" else groups,
        num_masks=1 if sharing == "all" else layout.lmax + 1,
        component_order=component_order,
        **options,
    )
