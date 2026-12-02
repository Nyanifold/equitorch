"""eSEN 能量、直接力和能量导数读出组合。"""

import torch
from torch import nn
from ....core.scatter import ScatterSum
from ....core.o2_o3 import ToEuc
from ..fairchem.so3 import SO3_Linear


class ESENReadout(nn.Module):
    r"""以独立参数消费主干字典并生成能量或力/应力。

    $$
     \begin{aligned}
     E_b&=\sum_{i:batch(i)=b}\operatorname{MLP}(x_i^{(0)}),\\
     F&=-\partial E/\partial r,\qquad
     \sigma_b=|\det A_b|^{-1}\partial E/\partial\epsilon_b.
     \end{aligned}
    $$

    gradient模式使用几何导数，direct/force以l=1线性恢复物理XYZ向量。
    reduce=mean在输出阶段除以natoms，gradient模式采用sum。

    字典接口

    - 读取node_embedding，能量归约还读batch/natoms，几何导数读pos及所需displacement/cell。
    - 返回新字典，含node_embedding及mode决定的total_energy/forces/stress。
    - 梯度图由主干准备，create_graph依据本读出的training状态。
    - 字段名固定，求值autograd.grad消费相应图，后续导数按实际图寿命组织。

    Args:
        backbone (ESENBackbone): 配置通道与几何回归标志的主干。
        mode (str): energy、direct、gradient或force。
        reduce (str): sum或mean，gradient要求sum。

    Shape:
        total_energy(B,)、forces(N,3)、stress(B,9)，节点为(N,(L+1)^2,C)。
    """

    def __init__(self, backbone, mode="gradient", reduce="sum"):
        super().__init__()
        if mode not in ("energy", "direct", "gradient", "force") or reduce not in (
            "sum",
            "mean",
        ):
            raise ValueError("Unknown eSEN output policy")
        if mode == "gradient" and reduce != "sum":
            raise ValueError("Original eSEN derivative head requires sum energy")
        if mode in ("direct", "force") and backbone.lmax < 1:
            raise ValueError("Direct force head requires lmax>=1")
        self.mode, self.reduce = mode, reduce
        self.regress_forces = backbone.regress_forces
        self.regress_stress = backbone.regress_stress
        channels, hidden = backbone.sphere_channels, backbone.hidden_channels
        self.energy_block = (
            None
            if mode == "force"
            else nn.Sequential(
                nn.Linear(channels, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
                nn.Linear(hidden, 1),
            )
        )
        self.force_linear = (
            SO3_Linear(channels, 1, lmax=1) if mode in ("direct", "force") else None
        )
        self.cartesian = ToEuc("1x1") if mode in ("direct", "force") else None
        self.scatter = ScatterSum()

    def forward(self, value):
        """按读出的真实导数设置处理已计算的主干结果。

        Args:
            value (dict): 主干输出，包含节点系数、图索引及活的几何张量。

        Returns:
            dict: 物理输出与规范节点系数，字段由mode和回归设置决定。
        """
        if self.mode == "gradient" and self.regress_forces:
            with torch.enable_grad():
                return self.readout(value)
        return self.readout(value)

    def readout(self, value):
        """对已计算主干执行读出，供共享主干的多头组合复用。

        Args:
            value (dict): node_embedding为(N,(L+1)^2,C)的主干结果。

        Returns:
            dict: 可选total_energy (B,)、forces (N,3)、stress (B,9)，
                以及原有node_embedding。梯度头要求几何计算图仍可求导。
        """
        features = value["node_embedding"]
        out = {"node_embedding": features}
        if self.energy_block is not None:
            atomic = self.energy_block(features[:, 0]).reshape(-1)
            energy = self.scatter(
                atomic, value["batch"], num_nodes=value["natoms"].shape[0]
            )
            energy = self._energy_for_derivatives(energy, value)
            out["total_energy"] = energy
        if self.mode == "gradient":
            if self.regress_stress:
                force, strain = torch.autograd.grad(
                    energy.sum(),
                    (value["pos"], value["displacement"]),
                    create_graph=self.training,
                )
                volume = torch.linalg.det(value["cell"]).abs()
                out["forces"] = -force
                out["stress"] = (strain / volume[:, None, None]).reshape(-1, 9)
            elif self.regress_forces:
                out["forces"] = -torch.autograd.grad(
                    energy.sum(), value["pos"], create_graph=self.training
                )[0]
        elif self.mode in ("direct", "force"):
            coefficient = self.force_linear(features[:, :4])[:, 1:4, 0]
            out["forces"] = self.cartesian(coefficient)
        if self.reduce == "mean" and self.energy_block is not None:
            out["total_energy"] = energy / value["natoms"]
        return self._finalize_outputs(out, features, value)

    def _energy_for_derivatives(self, energy, data):
        return energy

    def _finalize_outputs(self, output, features, data):
        return output


class ESENModel(ESENReadout):
    r"""注册主干并连接独立eSEN物理读出。

    $$
     o=\operatorname{readout}\!\left(\operatorname{backbone}(\mathcal G)\right).
    $$

    gradient构造将backbone.direct_forces设为False，并同步EdgeFrame为
    带掩码的梯度模式，位置与晶胞的导数图由主干回归配置生成。

    字典接口

    - 输入字段遵循ESENBackbone，周期图提供cell/unit_shifts。
    - 主干在浅副本上求值，读出返回新物理结果字典。
    - 输出node_embedding及mode决定的total_energy/forces/stress。

    Args:
        backbone (ESENBackbone): 显式图主干。
        mode (str): energy、direct、gradient或force。
        reduce (str): 能量sum或mean，gradient要求sum。
    """

    def __init__(self, backbone, mode="gradient", reduce="sum"):
        super().__init__(backbone, mode, reduce)
        self.backbone = backbone
        if mode == "gradient":
            backbone.direct_forces = False
            backbone.edge_frame.gradient_mode = "masked"

    def forward(self, data):
        """计算主干及独立读出，梯度物理头启用位置自动微分。

        Args:
            data (dict): 规范显式原子图，字段约定见ESENBackbone。

        Returns:
            dict: 能量、可选力与应力，以及规范节点系数。
        """
        if self.mode == "gradient" and self.regress_forces:
            with torch.enable_grad():
                return self.readout(self.backbone(data))
        return self.readout(self.backbone(data))


class ESENHydraModel(nn.Module):
    r"""在同一次主干结果上依注册顺序执行具名读出。

    $$
     h=\operatorname{backbone}(\mathcal G),\qquad o_k=\operatorname{head}_k(h).
    $$

    字典接口

    - 读取主干输入字段，各头消费其实际data/embedding接口。
    - ESENReadout结果的total_energy改名energy，隐藏node_embedding在该头物理结果中移除。
    - pass_through=False返回按头名嵌套的字典，True依次展开头结果，后执行头覆盖同名字段。
    - 返回新字典，所有头共享同一个主干工作字典和相应导数图。

    Args:
        backbone (ESENBackbone): 所有头共享的普通或DeNS主干。
        output_heads (dict[str,nn.Module]): 独立参数的物理或张量读出。
        pass_through (bool): 是否展开各头字段。
    """

    reference_schema_output = True

    def __init__(self, backbone, output_heads, pass_through=False):
        super().__init__()
        self.backbone = backbone
        self.output_heads = nn.ModuleDict(output_heads)
        self.pass_through = pass_through

    def forward(self, data):
        """按构造时的头次序在同一组主干特征上执行读出。

        Args:
            data (dict): 规范显式图，去噪模型还接收力条件和噪声掩码。

        Returns:
            dict: 按头名嵌套或按来源字段展开的输出。同名展开字段由后执行的头覆盖。
        """
        prepared = self.backbone(data)
        outputs = {}
        for name, module in self.output_heads.items():
            if isinstance(module, ESENReadout):
                values = module(prepared)
                head = {
                    "energy" if key == "total_energy" else key: value
                    for key, value in values.items()
                    if key != "node_embedding"
                }
            else:
                head = module(prepared, prepared)
            if self.pass_through:
                outputs.update(head)
            else:
                outputs[name] = head
        return outputs
