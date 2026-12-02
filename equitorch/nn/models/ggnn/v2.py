r"""EquFlashV2 的共享卷积、非线性和残差组合。

来源为 [EquFlashV2 网络组件](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2/nn)。
方向消息由 TensorProductMessage 执行，表示路由、归一化和多体特征由
相应共享组合提供，节点字段使用规范扁平布局。
"""

from __future__ import annotations

import math
import torch
from torch import nn

from ....irreps import Irreps, ChanneledIrreps, IrrepsOrderPlan
from ...routing import IrrepsRoute
from ...message_passing import TensorProductMessage
from ...scalar_network import VarianceScalarMLP
from ._irreps import so3_blocks


class FullConv(nn.Module):
    r"""保留独立 CG 路径副本的带权消息卷积。

    数学定义为

    $$
     y_i=d^{-1}\sum_{e:edge[0,e]=i}\operatorname{TP}_{u1u}
     (x_{edge[1,e]},Y_e;\operatorname{MLP}(R_e)).
    $$

    输出标签由 irreps_out 筛选，实际 multiplicity 由独立路径数决定。

    Args:
        irreps_x (Irreps | str): 节点实际输入表示。
        irreps_filter (Irreps | str): 单通道边表示。
        irreps_out (Irreps | str): 保留的输出标签。
        weight_nn_layers (Sequence[int]): 径向隐藏宽度列表。
        radial_basis_num (int): 径向输入宽度。
        act_radial (Callable): 径向隐藏激活。
        denominator (float): 消息归约后除数，以 Parameter 保存。
        train_denominator (bool): 分母是否可训练。
        channels (int): 独立 C，须整除每个输入实际 multiplicity。

    Shape:
        x (N,D)、edge_index (2,E)、edge_embedding (E,K)、edge_attr (E,D_edge) 输入，
        (N,self.irreps_out.dim) 输出。第零端点接收、第一端点发送。
    """

    def __init__(
        self,
        irreps_x,
        irreps_filter,
        irreps_out,
        weight_nn_layers,
        radial_basis_num,
        act_radial=torch.nn.functional.silu,
        denominator=1.0,
        train_denominator=False,
        channels=1,
    ):
        super().__init__()
        self.irreps_in, self.irreps_filter = Irreps(irreps_x), Irreps(irreps_filter)
        retained = Irreps(irreps_out)
        C = channels
        if (
            isinstance(C, bool)
            or not isinstance(C, int)
            or C < 1
            or any(mul % C for mul, _ in self.irreps_in)
        ):
            raise ValueError("channels must divide every actual input multiplicity")
        base = Irreps([(mul // C, ir) for mul, ir in self.irreps_in])
        self.messages = TensorProductMessage(
            ChanneledIrreps(base, C),
            self.irreps_filter,
            output_filter={ir for _, ir in retained},
        )
        self.C = C
        self.weight_numel = self.messages.weight_numel
        self.irreps_out = self.messages.output_irreps
        self.weight_nn = VarianceScalarMLP(
            [radial_basis_num, *weight_nn_layers, self.weight_numel],
            activation=act_radial,
        )
        self.denominator = nn.Parameter(
            torch.FloatTensor([denominator]), requires_grad=train_denominator
        )

    def forward(self, x, edge_index, edge_embedding, edge_attr):
        r"""收集发送节点特征、执行带权张量积并按接收端求和。

        Args:
            x (torch.Tensor): 规范扁平节点特征 (N,D)。
            edge_index (torch.Tensor): 接收/发送端索引 (2,E)。
            edge_embedding (torch.Tensor): 不变径向输入 (E,K)。
            edge_attr (torch.Tensor): 单通道方向属性 (E,D_edge)。

        Returns:
            torch.Tensor: 已除分母的节点输出 (N,self.irreps_out.dim)。
        """
        weight = self.weight_nn(edge_embedding)
        output = self.messages(
            x,
            edge_attr,
            weight,
            edge_src=edge_index[1],
            edge_dst=edge_index[0],
            num_nodes=x.shape[0],
        )
        return output / self.denominator


class EfficientConv(FullConv):
    r"""将带权 CG 路径限制到编号对齐的输入/输出副本。

    数学定义为

    $$
     y_i=d^{-1}\sum_{e:edge[0,e]=i}\operatorname{TP}_{\mathcal P_{diag}}
     (x_{edge[1,e]},Y_e;\operatorname{MLP}(R_e)).
    $$

    每条路径要求输入和输出的实际 multiplicity 相同，构造时只保留基础副本
    编号相同的连接。多个允许的角耦合可汇入同一输出副本。

    Args:
        irreps_x (Irreps | str): 节点实际输入表示。
        irreps_filter (Irreps | str): 单通道边表示。
        irreps_out (Irreps | str): 声明的实际输出表示。
        weight_nn_layers (Sequence[int]): 径向隐藏宽度列表。
        radial_basis_num (int): 径向输入宽度。
        act_radial (Callable): 径向隐藏激活。
        denominator (float): 消息归约后除数。
        train_denominator (bool): 分母是否可训练。
        channels (int): 独立 C，须整除输入和输出各块的实际 multiplicity。

    Shape:
        输入约定与 FullConv 相同，输出为声明的 (N,D_out)。
    """

    def __init__(
        self,
        irreps_x,
        irreps_filter,
        irreps_out,
        weight_nn_layers,
        radial_basis_num,
        act_radial=torch.nn.functional.silu,
        denominator=1.0,
        train_denominator=False,
        channels=1,
    ):
        nn.Module.__init__(self)
        from ....irreps.tensor_product import TensorProductPlan

        self.irreps_in, self.irreps_filter, self.irreps_out = (
            Irreps(irreps_x),
            Irreps(irreps_filter),
            Irreps(irreps_out),
        )
        C = channels
        if (
            isinstance(C, bool)
            or not isinstance(C, int)
            or C < 1
            or any(mul % C for mul, _ in self.irreps_in)
        ):
            raise ValueError("channels must divide every actual input multiplicity")
        if any(mul % C for mul, _ in self.irreps_out):
            raise ValueError(
                "Output multiplicities differ from source channel decomposition"
            )
        self.C = C
        first = Irreps([(mul // C, ir) for mul, ir in self.irreps_in])
        last = Irreps([(mul // C, ir) for mul, ir in self.irreps_out])
        dense = TensorProductPlan(
            first, self.irreps_filter, last, mode="u1u", channels=C
        )
        for path in dense.copy_paths:
            if self.irreps_in.get_mul(
                path.irreps[0].l, path.irreps[0].p
            ) != self.irreps_out.get_mul(path.irreps[2].l, path.irreps[2].p):
                raise ValueError(
                    "EfficientConv ties input/output multiplicities per path"
                )
        chosen = [
            (*path.inputs, path.output)
            for path in dense.copy_paths
            if path.input_copies[0] == path.output_copy
        ]
        self.messages = TensorProductMessage(
            ChanneledIrreps(first, C),
            self.irreps_filter,
            ChanneledIrreps(last, C),
            copy_paths=chosen,
        )
        self.weight_numel = self.messages.weight_numel
        self.weight_nn = VarianceScalarMLP(
            [radial_basis_num, *weight_nn_layers, self.weight_numel],
            activation=act_radial,
        )
        self.denominator = nn.Parameter(
            torch.FloatTensor([denominator]), requires_grad=train_denominator
        )


def nonlinearity(kind, irreps, options):
    r"""根据原始有序表示声明构造共享节点非线性。

    先解析原始块及重复项。有 irreps_scale 时逐 term 取 int(mul*scale)，
    否则采用 options 中显式 irreps 或传入声明。gate 使用不变标量门，
    bilinear_gate 使用 BilinearGatedProduct，symmetric_contraction 使用
    SymmetricPolynomial 的 joint 参数化。

    Args:
        kind (str): gate、bilinear_gate 或 symmetric_contraction。
        irreps (str | Irreps | Sequence): 原始有序输出表示声明。
        options (dict): 非线性配置。gate 接收 act_even/act_odd，收缩接收
            contraction_degree。多体分支要求原始各 term 的实际 multiplicity
            相同，以其为 C，每个原始 term 为一个基础副本。

    Returns:
        nn.Module: 使用规范扁平存储的共享非线性组合。
    """
    from copy import deepcopy
    from ...gating import IrrepsGatedActivation
    from ...polynomial import BilinearGatedProduct, SymmetricPolynomial
    from ....core.normalized_activation import NormalizedActivation

    options = deepcopy(options)
    if "irreps_scale" in options:
        scale = options.pop("irreps_scale")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("irreps_scale must be finite and positive")
        blocks = [
            (int(mul * scale), ir)
            for mul, ir in IrrepsOrderPlan.from_spec(irreps).blocks
        ]
        options.pop("irreps", None)
    else:
        blocks = IrrepsOrderPlan.from_spec(options.pop("irreps", irreps)).blocks
    if not Irreps(irreps).has_parity:
        blocks = so3_blocks(blocks)
    requested = Irreps(blocks)
    if kind == "gate":
        odd = options.pop("act_odd", torch.nn.functional.tanh)
        even = options.pop("act_even", torch.nn.functional.silu)
        if options:
            raise ValueError(f"Unknown gate settings {tuple(options)}")
        scalar_functions = (
            [(1, even), (-1, odd)] if requested.has_parity else [(None, even)]
        )
        acts = {
            p: NormalizedActivation(
                act, mode="second_moment", n_samples=1_000_000, seed=0
            )
            for p, act in scalar_functions
        }
        return IrrepsGatedActivation(
            requested,
            scalar_activations=acts,
            gate_activation=NormalizedActivation(
                even, mode="second_moment", n_samples=1_000_000, seed=0
            ),
        )
    if kind == "bilinear_gate":
        if options:
            raise ValueError(f"Unknown bilinear settings {tuple(options)}")
        return BilinearGatedProduct(requested)
    if kind == "symmetric_contraction":
        degree = options.pop("contraction_degree", 3)
        if options:
            raise ValueError(f"Unknown polynomial settings {tuple(options)}")
        channels = {mul for mul, _ in blocks}
        if len(channels) != 1:
            raise ValueError("The source SC profile requires uniform actual channels")
        return SymmetricPolynomial(
            ChanneledIrreps(Irreps([(1, ir) for _, ir in blocks]), channels.pop()),
            degree=degree,
            storage="flat",
        )
    raise ValueError(f"Unknown nonlinear_type {kind}")


class InteractionBlockV2(nn.Module):
    r"""组合 V2 方向消息、非线性及指定位置的自连接。

    equflash 架构使用

    $$
     u=L_2\operatorname{Conv}[L_1\operatorname{Norm}(x)],\qquad
     y=L_3\mathcal A(u)+\operatorname{skip}(x).
    $$

    nequip 架构使用

    $$
     y=\mathcal A[L_2\operatorname{Conv}(L_1x)+\operatorname{skip}(x)].
    $$

    字典接口

    - 读取 x (N,D_in)、edge_index (2,E)、edge_embedding (E,K)、edge_attr (E,D_edge)。
    - 写实际 self.irreps_out 的 x (N,D_out)，更新并返回传入字典，键名固定。

    Args:
        irreps_x (Irreps | str): 规范输入表示。
        irreps_filter (Irreps | str): 单通道边表示。
        irreps_out (str | Irreps | Sequence): 原始输出表示声明。
        sc_type (str): identity 固定副本路由或 linear 学习映射。
        conv_type (str): full 独立路径或 efficient 副本编号对齐路径。
        conv_kwargs (dict | None): 径向及消息构造配置，含 radial_basis_num 和 weight_nn_layers。
        nonlinear_type (str): gate、bilinear_gate 或 symmetric_contraction。
        nonlinear_kwargs (dict | None): 非线性配置，equflash 还消费 after_nonlinear。
        architecture (str): equflash 或 nequip，决定统计及自连接位置。
        bias_in_linear (bool): 来源分支要求 False。

    Note:
        equflash 的 after_nonlinear 可为 linear，或实际非线性输出与目标一致时为
        identity。nequip 的实际输出为非线性输出，完整模型进一步核对声明一致性。
    """

    def __init__(
        self,
        irreps_x,
        irreps_filter,
        irreps_out,
        *,
        sc_type="linear",
        conv_type="full",
        conv_kwargs=None,
        nonlinear_type="gate",
        nonlinear_kwargs=None,
        architecture="equflash",
        bias_in_linear=False,
    ):
        super().__init__()
        from ...feature_normalization import IrrepsRMSNorm
        from .linear import Linear

        if bias_in_linear:
            raise ValueError("The source V2 linear has no bias")
        if architecture not in ("equflash", "nequip"):
            raise ValueError("Unknown V2 architecture")
        self.architecture = architecture
        self.irreps_in, self.irreps_out = Irreps(irreps_x), Irreps(irreps_out)
        options = dict(nonlinear_kwargs or {})
        after = options.pop("after_nonlinear", "linear")
        self.nonlinear = nonlinearity(nonlinear_type, irreps_out, options)
        if architecture == "equflash":
            self.norm1 = IrrepsRMSNorm(self.irreps_in)
        self.self_interaction_1 = Linear(self.irreps_in, self.irreps_in)
        self.conv = {"full": FullConv, "efficient": EfficientConv}[conv_type](
            self.irreps_in, irreps_filter, self.irreps_out, **dict(conv_kwargs or {})
        )
        self.self_interaction_2 = Linear(self.conv.irreps_out, self.nonlinear.irreps_in)
        skip_out = (
            self.irreps_out if architecture == "equflash" else self.nonlinear.irreps_in
        )
        self.skip_con = {"identity": IrrepsRoute, "linear": Linear}[sc_type](
            self.irreps_in, skip_out
        )
        if architecture == "equflash":
            if after == "linear":
                self.self_interaction_3 = Linear(
                    self.nonlinear.irreps_out, self.irreps_out
                )
            elif after == "identity" and self.nonlinear.irreps_out == self.irreps_out:
                self.self_interaction_3 = nn.Identity()
            else:
                raise ValueError(
                    "Identity requires identical nonlinear/output representations"
                )
        else:
            self.irreps_out = self.nonlinear.irreps_out

    def forward(self, data):
        r"""更新指定架构的节点特征。

        Args:
            data (dict): 满足输入表示与固定字段要求的工作字典。

        Returns:
            dict: 覆盖 x 后的同一工作字典。
        """
        x = data["x"]
        residual = self.skip_con(x)
        if self.architecture == "equflash":
            x = self.norm1(x)
        x = self.self_interaction_1(x)
        x = self.conv(x, data["edge_index"], data["edge_embedding"], data["edge_attr"])
        x = self.self_interaction_2(x)
        if self.architecture == "nequip":
            x = x + residual
        x = self.nonlinear(x)
        data["x"] = (
            self.self_interaction_3(x) + residual
            if self.architecture == "equflash"
            else x
        )
        return data


class FeedForwardBlockV2(nn.Module):
    r"""组合前置 RMS、节点非线性及固定或学习残差。

    数学定义为

    $$
     y=L_2\mathcal A[L_1\operatorname{Norm}(x)]+\operatorname{skip}(x).
    $$

    字典接口

    - 读取 x (N,D_in)，写 x (N,D_out)。
    - 更新并返回传入字典，字段名固定。

    Args:
        irreps_in (Irreps | str): 实际输入表示。
        irreps_out (str | Irreps | Sequence): 原始输出表示声明。
        sc_type (str): identity 固定副本路由或 linear 学习残差。
        nonlinear_type (str): 共享非线性类型。
        nonlinear_kwargs (dict | None): 非线性配置，由 nonlinearity 解析。
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        *,
        sc_type="identity",
        nonlinear_type="gate",
        nonlinear_kwargs=None,
    ):
        super().__init__()
        from ...feature_normalization import IrrepsRMSNorm
        from .linear import Linear

        self.norm2 = IrrepsRMSNorm(Irreps(irreps_in))
        self.skip = {"identity": IrrepsRoute, "linear": Linear}[sc_type](
            Irreps(irreps_in), Irreps(irreps_out)
        )
        self.nonlinear = nonlinearity(
            nonlinear_type, irreps_out, nonlinear_kwargs or {}
        )
        self.linear_1 = Linear(irreps_in, self.nonlinear.irreps_in)
        self.linear_2 = Linear(self.nonlinear.irreps_out, irreps_out)

    def forward(self, data):
        r"""执行前置归一化、非线性和残差加法。

        Args:
            data (dict): 含规范扁平节点字段 x 的工作字典。

        Returns:
            dict: 覆盖节点字段后的同一工作字典。
        """
        x = data["x"]
        data["x"] = self.linear_2(
            self.nonlinear(self.linear_1(self.norm2(x)))
        ) + self.skip(x)
        return data
