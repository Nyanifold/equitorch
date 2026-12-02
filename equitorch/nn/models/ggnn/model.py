"""GGNN EquFlash 模型（equitorch/nn/ggnn/model.py）。

参考源码:
[equflash.py](https://github.com/SamsungDS/GGNN/blob/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash/equflash.py)
"""

from __future__ import annotations

import torch

from ....irreps.o3 import Irreps
from ....irreps.tensor_product import cg_couplings
from .activation import ACTIVATION, ACTIVATION_DICT
from ._base import EdgeEnergyModel
from ._irreps import so3_blocks
from .atomic_reduce import AtomicReduce
from .edge_embedding import EdgeEmbedding
from .force_output import ForceStressOutputFromEdge
from .interaction_blocks import InteractionBlock
from .node_embedding import OneHotNodeEmbedding


def generate_irreps(channel, lmax, num_layer, is_parity):
    r"""按前向 CG 可达性和反向读出可达性生成逐层表示。

    初始和末层为 channel 个不变标量。中间表示先在 lmax 内前向生成，再从末层
    反向筛选能耦合到后一层的标签。每个保留标签具有相同实际 multiplicity。

    Args:
        channel (int): 每个标签的正实际副本数。
        lmax (int): 非负最高阶。
        num_layer (int): 正交互层数。
        is_parity (bool): True 使用自然宇称边球谐，False 使用 SO(3) 无宇称表示。

    Returns:
        list[Irreps]: 长度 num_layer+1 的规范表示链。

    Note:
        is_parity=False 时，边球谐仍按实际位移方向求值。
    """
    irreps_manual = [Irreps([(channel, (0, 1 if is_parity else None))])]
    irreps_edge = Irreps.spherical(lmax) if is_parity else Irreps(lmax)

    for _ in range(num_layer):
        irreps = irreps_manual[-1]
        target_lmax = lmax + 1
        target = []
        seen = set()
        for mul, ir_in in irreps:
            for _, ir_edge in irreps_edge:
                for ir_out in cg_couplings(ir_in, ir_edge):
                    if ir_out.l < target_lmax:
                        key = (ir_out.l, ir_out.p)
                        if key not in seen:
                            seen.add(key)
                            target.append((channel, ir_out))
        irreps_manual.append(Irreps(target))
    irreps_manual[-1] = irreps_manual[0]
    target = irreps_manual[-1]
    for i in range(num_layer - 1):
        irreps_in = irreps_manual[-i - 2]
        target_ = [ir for (mul, ir) in target]
        filtered = []
        for mul1, ir1 in irreps_in:
            is_available = False
            for mul2, ir2 in irreps_edge:
                for ir in cg_couplings(ir1, ir2):
                    if any(ir == t for t in target_):
                        is_available = True
                        break
                if is_available:
                    break
            if is_available:
                filtered.append((mul1, ir1))
        target = Irreps(filtered)
        irreps_manual[-i - 2] = target
    return irreps_manual


class EquFlash(EdgeEnergyModel):
    r"""从显式物种表和配置构造 EquFlash 原子图模型。

    数学定义为

    $$
     x_0=\operatorname{Embed}(z),\quad x_{k+1}=\operatorname{Interaction}_k(x_k),
     \qquad E_b=\sum_{i:b(i)=b}\operatorname{Readout}(x_i).
    $$

    节点字段为扁平规范布局。自动表示使用 channel 个实际副本，手工
    irreps_manual 直接声明各层，首末层通过节点嵌入和不变标量读出连接。

    字典接口

    - 必需读取 atom_types (N,)、edge_vec (E,3)、edge_index (2,E)，第零行接收、第一行发送。
    - 能量批模式读取 batch，有 natoms 时由其长度指定图数。
    - 请求力或应力的任一项时还需 batch (N,)、natoms (B,) 和 cell (B,3,3)。
    - 能量流水线原位写 x、edge_length、edge_embedding、edge_attr、atomic_energy、total_energy。
    - forward 新建输出字典，返回 energy (B,) 或单图标量、atomic_energy (N,1) 及配置的 forces (N,3)、stress (B,9)。
    - 导数入口在能量前向前对输入 edge_vec 启用梯度，字段名固定。

    Args:
        config: 必需 type_map、cutoff_function、radial_basis、act_scalar、act_gate。
            type_map 为原子序数到零起始模型行的双射。自动表示由 channel、lmax、
            num_convolution_layer、is_parity 控制，或用 irreps_manual 指定。
            convolution_channels 声明消息 C，contraction_channels 声明多体 C。
            距离配置使用 cutoff、normalize_sph 及两个径向配置字典。
            卷积/非线性使用 weight_nn_hidden_neurons、conv_denominator、train_denominator、
            conv_kwargs.conv_type、self_connection、symmetric_contraction、feed_forward、
            use_bias_in_linear、act_radial。scale/shift 为已解析的能量系数，
            regress_forces/stress 控制输出。
        lammps_mliap (bool): 传递外部通信选择，该前向分支抛出 NotImplementedError。

    Note:
        原子序数在数据准备阶段编码。模型直接消费实际周期 edge_vec，
        forward_energy 保留工作字典并按调用方的梯度上下文执行。
    """

    def __init__(self, config: dict, lammps_mliap=False):
        super().__init__()
        self.config = dict(config)
        self.regress_forces = self.config.get("regress_forces", True)
        self.regress_stress = self.config.get("regress_stress", True)
        self.lammps_mliap = lammps_mliap

        if self.config.get("type_map", None) is None:
            raise ValueError(
                "equitorch GGNN requires explicit config['type_map'] ({Z: idx}); "
                "statistics-based type_map is not supported"
            )
        type_map = self.config["type_map"]
        num_species = len(type_map)
        scale = self.config.get("scale", 1.0)
        shift = self.config.get("shift", 0.0)

        num_convolution_layer = self.config.get("num_convolution_layer", 5)
        channel = self.config.get("channel", 32)
        lmax = self.config.get("lmax", 3)
        is_parity = self.config.get("is_parity", True)

        if "irreps_manual" in self.config:
            irreps_manual = [Irreps(x) for x in self.config["irreps_manual"]]
            if not is_parity:
                irreps_manual = [Irreps(so3_blocks(value)) for value in irreps_manual]
            num_convolution_layer = len(irreps_manual) - 1
        else:
            irreps_manual = generate_irreps(
                channel, lmax, num_convolution_layer, is_parity
            )
        self.irreps_manual = irreps_manual
        convolution_channels = self.config.get(
            "convolution_channels", 1 if "irreps_manual" in self.config else channel
        )

        cutoff = self.config.get("cutoff", 6.0)
        weight_nn_hidden = self.config.get("weight_nn_hidden_neurons", [64, 64])
        use_bias_in_linear = self.config.get("use_bias_in_linear", False)
        conv_denominator = self.config.get("conv_denominator", 1.0)
        train_conv_denominator = self.config.get("train_denominator", False)
        conv_type = self.config.get("conv_kwargs", {}).get("conv_type", "cueq")
        normalize_sph = self.config.get("normalize_sph", True)
        self_connection = self.config.get("self_connection", "linear")
        act_radial, act_scalar, act_gate = self.initialize_activations()
        symmetric_contraction = self.config.get("symmetric_contraction", False)
        contraction_channels = self.config.get("contraction_channels", channel)
        if isinstance(contraction_channels, int):
            contraction_channels = [contraction_channels] * num_convolution_layer
        if symmetric_contraction and (
            not isinstance(contraction_channels, (list, tuple))
            or len(contraction_channels) != num_convolution_layer
        ):
            raise ValueError("contraction_channels must declare each interaction layer")
        feed_forward = self.config.get("feed_forward", False)

        irreps_x = Irreps(irreps_manual[0])

        self.node_embedding = OneHotNodeEmbedding(
            num_species, irreps_x, use_bias_in_linear, type_map
        )
        self.edge_embedding = EdgeEmbedding(
            cutoff,
            self.config["cutoff_function"],
            self.config["radial_basis"],
            lmax,
            is_parity,
            normalize_sph,
        )
        irreps_filter = self.edge_embedding.spherical.irreps_out
        radial_basis_num = self.edge_embedding.basis_function.num_basis
        weight_nn_layers = [radial_basis_num] + weight_nn_hidden

        interaction_blocks = []
        for t in range(num_convolution_layer):
            irreps_out = Irreps(irreps_manual[t + 1])
            block = InteractionBlock(
                irreps_x=irreps_x,
                irreps_filter=irreps_filter,
                irreps_out=irreps_out,
                weight_nn_layers=weight_nn_layers,
                conv_denominator=conv_denominator,
                act_radial=act_radial,
                train_conv_denominator=train_conv_denominator,
                act_scalar=act_scalar,
                act_gate=act_gate,
                bias_in_linear=use_bias_in_linear,
                self_connection=self_connection,
                conv_type=conv_type,
                symmetric_contraction=symmetric_contraction,
                contraction_channels=contraction_channels[t]
                if symmetric_contraction
                else None,
                convolution_channels=convolution_channels,
                feed_forward=feed_forward,
                use_lammps_mliap=lammps_mliap,
            )
            interaction_blocks.append(block)
            irreps_x = irreps_out
        self.interaction_blocks = torch.nn.ModuleList(interaction_blocks)
        self.atomic_reduce = AtomicReduce(
            irreps_x=irreps_x,
            shift=shift,
            scale=scale,
            type_map=type_map,
            use_bias_in_linear=use_bias_in_linear,
        )
        self.force_output = ForceStressOutputFromEdge()

    def initialize_activations(self):
        act_radial = ACTIVATION[self.config.get("act_radial", "silu")]
        act_scalar = {
            key: ACTIVATION_DICT[key][value]
            for key, value in self.config["act_scalar"].items()
        }
        act_gate = {
            key: ACTIVATION_DICT[key][value]
            for key, value in self.config["act_gate"].items()
        }
        return act_radial, act_scalar, act_gate

    def forward_energy(self, batch):
        r"""计算嵌入、交互与原子/图能量。

        Args:
            batch (dict): 含规范类型和准备边几何的工作字典。

        Returns:
            dict: 更新特征、几何嵌入与能量后的同一字典对象。
        """
        batch = self.node_embedding(batch)
        batch = self.edge_embedding(batch)
        for block in self.interaction_blocks:
            batch = block(batch)
        return self.atomic_reduce(batch)


__all__ = ["EquFlash", "generate_irreps"]
