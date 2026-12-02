"""在扁平节点上进行力条件化与标量/向量并行拟合。"""

import torch
from torch import nn

from ...core.o2_o3 import ToEuc


class ForceEmbedding(nn.Module):
    r"""使用共享投影嵌入力的模长与角向函数。

    数学定义为

    $$
    \begin{gathered}
    h_i=M_i\,L\!\left(s\|\mathbf F_i\|\,Y\!\left(\mathbf F_i/\max(\|\mathbf F_i\|,\epsilon)\right)\right)
    \end{gathered}
    $$

    Cartesian 符号及球谐基按构造声明转换，M 为可选力掩码。

    Args:
        harmonics (torch.nn.Module): 显式球谐基与求值策略。
        projection (equitorch.nn.DegreeChannelLinear): 单输入通道、单特征组的逐阶通道线性映射。
        dtype (torch.dtype): 计算精度，独立于调用方输入精度。
        scale (float): 固定模长缩放。
        epsilon (float): 归一化分母下限。
        cartesian_signs (tuple[float, float, float]): 将物理力输入映射到球谐基约定的笛卡尔轴符号。

    Shape: 形状
        力输入 (N,3)，可选布尔掩码 (N,)，输出 (N,D,1,C)。掩码在投影后应用，
        同时覆盖标量偏置。
    """

    def __init__(
        self,
        harmonics,
        projection,
        *,
        dtype,
        scale,
        epsilon=1e-7,
        cartesian_signs=(1.0, 1.0, 1.0),
    ):
        super().__init__()
        if epsilon <= 0:
            raise ValueError("Force normalization epsilon must be positive")
        if projection.channels_in != 1 or projection.num_focus != 1:
            raise ValueError("Force embedding needs one input channel and focus")
        if (
            harmonics.l_max != projection.layout.lmax
            or projection.layout.mmax != harmonics.l_max
            or projection.layout.order != "l_major"
            or projection.layout.multiplicities != (1,) * (harmonics.l_max + 1)
        ):
            raise ValueError("Force embedding requires matching full angular degrees")
        self.harmonics, self.projection = harmonics, projection
        self.compute_dtype, self.epsilon = dtype, float(epsilon)
        self.register_buffer(
            "scale", torch.as_tensor(scale, dtype=dtype).detach().clone()
        )
        signs = torch.as_tensor(cartesian_signs, dtype=dtype).detach().clone()
        if signs.shape != (3,) or not torch.all((signs == 1) | (signs == -1)):
            raise ValueError("Cartesian signs must contain three values in {-1, 1}")
        self.register_buffer("cartesian_signs", signs)

    def forward(self, forces, mask=None):
        r"""在声明的角向基中返回力条件化的节点初始特征。"""
        if forces.ndim != 2 or forces.shape[-1] != 3:
            raise ValueError("Forces must have shape (N,3)")
        if mask is not None and mask.shape != forces.shape[:1]:
            raise ValueError("Force mask must have shape (N,)")
        forces = forces.to(self.compute_dtype) * self.cartesian_signs
        norm = torch.linalg.vector_norm(forces, dim=-1)
        unit = forces / norm.clamp_min(self.epsilon).unsqueeze(-1)
        angular = self.harmonics(unit) * (norm * self.scale).unsqueeze(-1)
        embedded = self.projection(angular[:, :, None, None])
        if mask is not None:
            embedded = embedded * mask.to(device=forces.device, dtype=torch.bool)[
                :, None, None, None
            ].to(embedded.dtype)
        return embedded


class SphericalVectorHead(nn.Module):
    r"""投影球面隐特征并将 l=1 块解码为笛卡尔向量。

    数学定义为

    $$
    \begin{gathered}
    \mathbf v_i=s\,C_{\mathrm{Cartesian}}\,P_{l=1}L(h_i)
    \end{gathered}
    $$

    Args:
        projection (equitorch.nn.DegreeChannelLinear): 保留来源逐阶权重的共享线性映射。
        dtype (torch.dtype): 投影计算精度。
        scale (float): 固定笛卡尔归一化因子。
        condon_shortley (bool): 输入 l=1 是否采用 (-y,z,-x) 基，默认采用 (y,z,x)。
        cartesian_signs (tuple[float, float, float]): 将解码向量映射到物理输出约定的笛卡尔轴符号。

    Shape: 形状
        输入 (N,D,1,C)，输出 (N,3)，读出使用投影后的 l=1 块。
    """

    def __init__(
        self,
        projection,
        *,
        dtype,
        scale=1.0,
        condon_shortley=False,
        cartesian_signs=(1.0, 1.0, 1.0),
    ):
        super().__init__()
        if projection.layout.lmax < 1:
            raise ValueError("Vector readout requires an l=1 block")
        if (
            projection.channels_out != 1
            or projection.num_focus != 1
            or projection.layout.mmax != projection.layout.lmax
            or projection.layout.order != "l_major"
            or projection.layout.multiplicities != (1,) * (projection.layout.lmax + 1)
        ):
            raise ValueError(
                "Vector readout requires full degrees and one output/focus"
            )
        self.projection, self.compute_dtype = projection, dtype
        self.condon_shortley = bool(condon_shortley)
        self.cartesian = ToEuc("1x1")
        self.register_buffer(
            "scale", torch.as_tensor(scale, dtype=dtype).detach().clone()
        )
        signs = torch.as_tensor(cartesian_signs, dtype=dtype).detach().clone()
        if signs.shape != (3,) or not torch.all((signs == 1) | (signs == -1)):
            raise ValueError("Cartesian signs must contain three values in {-1, 1}")
        self.register_buffer("cartesian_signs", signs)

    def forward(self, latent):
        r"""解码投影后的 l=1 系数并保留通道缩并。"""
        if latent.ndim != 4:
            raise ValueError("Vector latent must have shape (N,D,1,C)")
        projected = self.projection(latent.to(self.compute_dtype))[:, 1:4, 0, 0]
        if self.condon_shortley:
            projected = torch.stack(
                (-projected[:, 0], projected[:, 1], -projected[:, 2]), -1
            )
        return self.scale * self.cartesian(projected) * self.cartesian_signs


class DenoisingFitting(nn.Module):
    r"""并行计算标量能量、干净力和去噪向量。

    数学定义为

    $$
    \begin{gathered}
    E=\operatorname{energy}(d),\quad \mathbf f_{\rm clean}=\operatorname{clean}(h),\quad\mathbf f_{\rm selected}=(1-M)\mathbf f_{\rm clean}+M\operatorname{denoising}(h)
    \end{gathered}
    $$

    字典接口

    - 必需读取 输入通过 `descriptor`、`latent`、`types`、`batch` 等张量参数传入。
    - 条件读取 `mask` 控制 `dforce` 在干净力与去噪向量之间选择。`frame`、`atomic` 依拟合配置消费。
    - 写入与输出 `energy`、`dforce`、`clean_dforce`、`denoising_dforce`。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 固定键名。

    Args:
        energy (equitorch.nn.ScalarPropertyFitting): 共享标量性质拟合模块。
        force_embedding (ForceEmbedding | None): 可选的描述符入口角动量力嵌入。
        clean (SphericalVectorHead | None): 可选的干净力预测头。
        denoising (SphericalVectorHead | None): 可选的去噪向量预测头。

    Shape: 形状
        描述符 (N,C)，隐特征 (N,D,1,C)，类型、批次和掩码 (N,)。输出能量
        (N,1) 与向量 (N,3)，均为归一化拟合量，物理统计量恢复由模型读出负责。
    """

    def __init__(self, energy, force_embedding, clean, denoising):
        super().__init__()
        self.energy, self.force_embedding = energy, force_embedding
        self.clean, self.denoising = clean, denoising

    def build_force_embedding(self, forces, mask=None):
        r"""构建描述符初始特征，入口必须支持向量角动量阶。"""
        if self.force_embedding is None:
            raise RuntimeError("Force conditioning requires entry l_max >= 1")
        return self.force_embedding(forces, mask)

    def forward(
        self,
        descriptor,
        latent,
        types,
        batch,
        num_graphs,
        *,
        mask=None,
        frame=None,
        atomic=None,
    ):
        r"""返回全部归一化分支和掩码选择的训练力。"""
        if self.clean is None or self.denoising is None:
            raise RuntimeError("Vector fitting requires latent l_max >= 1")
        if latent.shape[0] != descriptor.shape[0]:
            raise ValueError("Descriptor and vector latent node axes differ")
        if mask is not None and mask.shape != types.shape:
            raise ValueError("Denoising mask must have shape (N,)")
        energy, _ = self.energy(
            descriptor, types, batch, num_graphs, frame=frame, atomic=atomic
        )
        clean, denoising = self.clean(latent), self.denoising(latent)
        selected = (
            clean
            if mask is None
            else torch.where(
                mask.to(device=clean.device, dtype=torch.bool)[:, None],
                denoising,
                clean,
            )
        )
        return dict(
            energy=energy,
            dforce=selected.to(descriptor.dtype),
            clean_dforce=clean,
            denoising_dforce=denoising,
        )
