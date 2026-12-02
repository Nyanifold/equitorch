"""共享边坐标架构建与缓存球面旋转计划。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..core.o2_o3 import FromEuc

from ..core.rotation import (
    RotationBlockPlan as _RotationBlockPlan,
    build_edge_quaternion,
    _quaternion_multiply,
    _matrix_to_quaternion,
    _eulers_to_quaternion,
)


def smooth_edge_quaternion(vectors, *, edge_len=None, epsilon=1e-7, random_roll=False):
    r"""组合光滑全局至局部 +Z 坐标系及可选局部 Z 轴转动。

    数学定义为

    $$
    \begin{gathered}
    q_+=\operatorname{norm}(1+z,y,-x,0),\quad q_-=\operatorname{norm}(-x,0,1-z,y),\\q=\operatorname{nlerp}(q_-,q_+,w((z+1)/2))
    \end{gathered}
    $$

    (x,y,z) 是采用 epsilon 平滑范数的边方向，w 为 C∞ 开关。random_roll=True 时再左乘局部 Z 轴随机转动四元数。

    Args:
        vectors (torch.Tensor): 笛卡尔边向量 (E,3)。
        edge_len (torch.Tensor | None): 可选外部长度 (E,1)，保留自动微分连接及
            原语额外 epsilon 正则项。
        epsilon (float): 四元数与向量范数平滑常数。
        random_roll (bool): 显式采样开关，True 在向量设备与精度下恰好采样
            rand(E)，并左乘局部 Z 轴四元数，训练与求值策略由调用方决定。

    Returns:
        torch.Tensor: w,x,y,z 顺序的主动全局至局部四元数 (E,4)，保留几何与长度连接。

    Raises:
        ValueError: 边存储非浮点 (E,3)、转动开关非布尔或长度形状不匹配。
    """
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not vectors.is_floating_point():
        raise ValueError("Edge vectors must have floating shape (E,3)")
    if not isinstance(random_roll, bool):
        raise ValueError("random_roll must be bool")
    quaternion = build_edge_quaternion(vectors, edge_len=edge_len, eps=epsilon)
    if random_roll:
        angle = torch.rand(
            vectors.shape[0], dtype=vectors.dtype, device=vectors.device
        ) * (2 * torch.pi)
        zero = torch.zeros_like(angle)
        roll = torch.stack(
            (torch.cos(angle / 2), zero, zero, torch.sin(angle / 2)), dim=-1
        )
        quaternion = _quaternion_multiply(roll, quaternion)
    return quaternion


def random_edge_frame(vectors, *, rotation_mask=False):
    r"""构建 Equiformer 使用的随机 +Y 笛卡尔坐标系。

    数学定义为

    $$
    \begin{gathered}
    RR^{\mathsf T}=I,\quad\det R=1,\qquad R\widehat{\mathbf a}=\widehat{\mathbf y}
    \end{gathered}
    $$

    a 为掩码后的单位方向，关闭 rotation_mask 时等于原始单位方向。
    坐标架的绕轴方向按声明随机策略选取，rotation_mask 控制来源极点与自动微分语义。

    Args:
        vectors (torch.Tensor): 有限非零笛卡尔边向量 (E,3)。
        rotation_mask (bool): 是否保留几何自动微分，并按 EV3 梯度配置对绝对 Y
            分量超过 0.999999 的轴限幅。False 使用直接预测的分离坐标系。

    Returns:
        torch.Tensor: 主动全局至局部矩阵 (E,3,3)，恰好采样一次 rand_like(E,3)，
            保留参考候选轴及归一化顺序。数学输入域要求向量非零。
    """
    if not isinstance(rotation_mask, bool):
        raise ValueError("rotation_mask must be boolean")
    matrix = _sampled_cartesian_frame(vectors, mask_poles=rotation_mask)
    return matrix if rotation_mask else matrix.detach()


def _sampled_cartesian_frame(vectors, *, mask_poles):
    """构造来源的 +Y 中间架，独立选择极轴掩码。"""
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not vectors.is_floating_point():
        raise ValueError("Edge vectors must have floating shape (E,3)")
    distance = torch.sqrt(torch.sum(vectors**2, dim=1))
    torch._assert_async(
        torch.all(torch.isfinite(distance) & (distance > 0)),
        "Random frames require finite nonzero edge vectors",
    )
    axis = vectors / distance[:, None]
    if mask_poles:
        y_component = axis[:, 1:2]
        zero = torch.zeros_like(y_component)
        positive = torch.cat((zero, torch.ones_like(y_component), zero), dim=1)
        axis = torch.where(y_component > 0.999999, positive, axis)
        axis = torch.where(y_component < -0.999999, -positive, axis)
    candidate = torch.rand_like(vectors) - 0.5
    candidate = candidate / torch.sqrt(torch.sum(candidate**2, dim=1))[:, None]
    b = torch.stack((-candidate[:, 1], candidate[:, 0], candidate[:, 2]), dim=1)
    c = torch.stack((candidate[:, 0], -candidate[:, 2], candidate[:, 1]), dim=1)
    db = torch.sum(b * axis, dim=1).abs()[:, None]
    dc = torch.sum(c * axis, dim=1).abs()[:, None]
    dot = torch.sum(candidate * axis, dim=1).abs()[:, None]
    candidate = torch.where(dot > db, b, candidate)
    dot = torch.sum(candidate * axis, dim=1).abs()[:, None]
    candidate = torch.where(dot > dc, c, candidate)
    z = torch.cross(axis, candidate, dim=1)
    z = z / torch.sqrt(torch.sum(z**2, dim=1, keepdim=True))
    z = z / torch.sqrt(torch.sum(z**2, dim=1))[:, None]
    y = torch.cross(axis, z, dim=1)
    y = y / torch.sqrt(torch.sum(y**2, dim=1, keepdim=True))
    matrix = torch.stack((z, axis, -y), dim=2).transpose(1, 2)
    return matrix


class EdgeFrame(nn.Module):
    r"""由欧氏边方向构造局部坐标架及其表示矩阵。

    物理极角从 +Z 起算，方位角从 +X 朝 +Y 增大。默认基础架为
    R_y(-theta) R_z(-phi)，将边旋至局部 +Z。roll 在此基础上左乘局部
    Z 转动。基础横向参考、roll 取值和梯度策略分别声明。

    $$
    D_e=\bigoplus_l D^l(R_e),\qquad
    x_{e,\mathrm{local}}=P_M D_e x_{e,\mathrm{global}}.
    $$

    Args:
        irreps (Irreps | str | typing.Sequence): 矩阵表示，每个 (l,p) 保存
            一个旋转块，multiplicity 和独立通道共享该块。
        mmax (int): 最高保留绝对磁量子数。
        reference (str): euler 为规范零 roll 基础架。smooth 使用正则化双图册。
            least_aligned 使用与边最不平行的笛卡尔参考轴。sampled_cartesian
            使用来源的随机参考向量和 +Y 中间架。
        roll_mode (str): fixed 不采样附加角，uniform 按 roll_interval 采样，
            explicit 要求调用方传入角度。传入 roll 时不采样附加角。
        roll_interval (tuple[float, float]): uniform 的两个有限弧度端点。
            第一端对应随机数零，允许降序以复现来源的随机数到角度映射。
        gradient_mode (str): autograd 保留基础架导数，detached 分离基础架，
            masked 使用 sampled_cartesian 的来源极轴限幅并保留其导数。
        epsilon (float): smooth 的模长与四元数正则化系数。
        inverse_rescale (bool): M<L 时是否将逆向保留列乘以
            sqrt((2l+1)/(2M+1))。
        matrix_format (str): dense 为完整块对角矩阵，packed 为逐块行优先拼接。
        compute_dtype (torch.dtype | None): 几何计算精度，输出恢复输入精度。
        global_basis (str): canonical 使用规范全局系数。cyclic 使用
            sampled_cartesian 来源的固定循环坐标基。

    Shape:
        输入 (...,3)。dense 输出 (...,D_M,D) 与 (...,D,D_M)，其中 D 与 D_M
        对每个 (l,p) 分别累加 2l+1 和 2min(M,l)+1。packed 输出的末轴长度
        为 sum_l (2l+1)(2min(M,l)+1)。所有格式均只保存每个表示的一份矩阵。

    Note:
        显式 roll 是左乘的局部主动 Z 转角，替代附加角度采样。随机笛卡尔策略仍采样基础横向轴。
        截断后的正、逆矩阵包含投影，逆向缩放由构造参数声明。
    """

    def __init__(
        self,
        irreps,
        mmax,
        *,
        reference="euler",
        roll_mode="fixed",
        roll_interval=(0.0, 2 * math.pi),
        gradient_mode="autograd",
        epsilon=1e-7,
        inverse_rescale=True,
        matrix_format="dense",
        compute_dtype=None,
        global_basis="canonical",
    ):
        super().__init__()
        if reference not in ("euler", "smooth", "least_aligned", "sampled_cartesian"):
            raise ValueError("Declare a valid edge frame reference")
        if roll_mode not in ("fixed", "uniform", "explicit"):
            raise ValueError("Frame roll_mode must be fixed, uniform or explicit")
        if (
            len(roll_interval) != 2
            or not all(math.isfinite(value) for value in roll_interval)
            or roll_interval[0] == roll_interval[1]
        ):
            raise ValueError(
                "Frame roll_interval requires two distinct finite endpoints"
            )
        if gradient_mode not in ("autograd", "detached", "masked"):
            raise ValueError("Frame gradient_mode must be autograd, detached or masked")
        if gradient_mode == "masked" and reference != "sampled_cartesian":
            raise ValueError("Masked gradients require a sampled Cartesian reference")
        if matrix_format not in ("dense", "packed"):
            raise ValueError("Frame matrix_format must be dense or packed")
        if compute_dtype not in (None, torch.float32, torch.float64):
            raise ValueError("Frame compute_dtype must be float32 or float64")
        if global_basis not in ("canonical", "cyclic"):
            raise ValueError("Frame global_basis must be canonical or cyclic")
        if global_basis == "cyclic" and reference != "sampled_cartesian":
            raise ValueError(
                "Cyclic global coefficients require a sampled Cartesian reference"
            )
        self.reference = reference
        self.roll_mode = roll_mode
        self.roll_interval = tuple(float(value) for value in roll_interval)
        self.gradient_mode = gradient_mode
        self.epsilon = float(epsilon)
        self.plan = _RotationBlockPlan(irreps, mmax, inverse_rescale=inverse_rescale)
        self.matrix_format, self.compute_dtype, self.global_basis = (
            matrix_format,
            compute_dtype,
            global_basis,
        )
        self.from_euc = FromEuc("1x1") if reference == "euler" else None
        self.register_buffer(
            "matrix_basis",
            torch.tensor(
                [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64
            ),
            persistent=False,
        )

    def forward(self, vectors, calculator, roll=None):
        r"""生成共享正、逆表示矩阵。

        Args:
            vectors (torch.Tensor): 有限非零欧氏边向量，形状 (...,3)。
            calculator (torch.nn.Module): 构造期持有的 WignerD 计算器。
            roll (torch.Tensor | None): 逐坐标架的局部主动 Z 轴转角，
                形状为 vectors.shape[:-1]。显式值替代附加角采样。

        Returns:
            tuple[torch.Tensor, torch.Tensor]: dense 或 packed 格式的正、逆矩阵。
        """
        if vectors.shape[-1:] != (3,) or not vectors.is_floating_point():
            raise ValueError("Frames require floating (...,3) vectors")
        if roll is None and self.roll_mode == "explicit":
            raise ValueError("Explicit frame roll mode requires a roll tensor")
        if roll is not None and roll.shape != vectors.shape[:-1]:
            raise ValueError("Roll requires one angle per frame")
        dtype = vectors.dtype
        work = vectors if self.compute_dtype is None else vectors.to(self.compute_dtype)
        base = work.detach() if self.gradient_mode == "detached" else work
        if self.reference == "sampled_cartesian":
            matrix = _sampled_cartesian_frame(
                base.reshape(-1, 3), mask_poles=self.gradient_mode == "masked"
            ).reshape(*base.shape[:-1], 3, 3)
            basis = self.matrix_basis.to(matrix)
            matrix = basis @ matrix
            if self.global_basis == "cyclic":
                matrix = matrix @ basis.T
            q = _matrix_to_quaternion(matrix)
            angle = self._roll_angle(work, roll)
            packed = calculator(q if angle is None else self._roll(q, angle))
        elif self.reference == "least_aligned":
            norm = torch.linalg.vector_norm(base, dim=-1, keepdim=True)
            torch._assert_async(
                torch.all(torch.isfinite(norm) & (norm > 0)),
                "Exact frames require finite nonzero vectors",
            )
            z = base / norm
            reference = F.one_hot(z.abs().argmin(-1), num_classes=3).to(z)
            x = F.normalize(torch.linalg.cross(z, reference), dim=-1)
            y = torch.linalg.cross(z, x)
            angle = self._roll_angle(work, roll)
            if angle is not None:
                cosine, sine = angle.cos().unsqueeze(-1), angle.sin().unsqueeze(-1)
                x, y = cosine * x - sine * y, sine * x + cosine * y
            packed = calculator(_matrix_to_quaternion(torch.stack((x, y, z), -2)))
        elif self.reference == "euler":
            theta, phi = self._direction_angles(base)
            angle = self._roll_angle(work, roll)
            if angle is None:
                angle = torch.zeros_like(theta)
            packed = calculator(_eulers_to_quaternion(angle, -theta, -phi))
        else:
            q = smooth_edge_quaternion(
                base.reshape(-1, 3), epsilon=self.epsilon
            ).reshape(*base.shape[:-1], 4)
            angle = self._roll_angle(work, roll)
            packed = calculator(q if angle is None else self._roll(q, angle))
        packed = packed.to(dtype)
        if self.matrix_format == "packed":
            forward = self.plan.matrix(packed, flat=True)
            inverse = self.plan.matrix(packed, inverse=True, flat=True)
            return forward, inverse
        return self.plan(packed)

    def _direction_angles(self, vectors):
        """以物理 +Z 和 +X 为零点求极角与方位角。"""
        components = self.from_euc(vectors)
        distance = components.square().sum(-1, keepdim=True).sqrt()
        torch._assert_async(
            torch.all(torch.isfinite(distance) & (distance > 0)),
            "Euler frames require finite nonzero vectors",
        )
        y, z, x = (components / distance).unbind(-1)
        pole = z.abs().isclose(torch.ones_like(z))
        safe_z = torch.where(pole, torch.zeros_like(z), z)
        theta = torch.where(pole, z.detach().acos(), safe_z.acos())
        safe_y = torch.where(pole, torch.zeros_like(y), y)
        safe_x = torch.where(pole, torch.ones_like(x), x)
        phi = torch.where(
            pole, torch.atan2(y.detach(), x.detach()), torch.atan2(safe_y, safe_x)
        )
        return theta, phi

    def _roll_angle(self, vectors, roll):
        """独立选择绕最终局部 +Z 的附加角。"""
        if roll is not None:
            return roll.to(vectors)
        if self.roll_mode == "fixed":
            return None
        start, stop = self.roll_interval
        angle = torch.rand(
            vectors.shape[:-1], dtype=vectors.dtype, device=vectors.device
        ) * (stop - start)
        return angle if start == 0.0 else angle + start

    @staticmethod
    def _roll(quaternion, angle):
        """左乘局部主动 Z 转动。"""
        zero = torch.zeros_like(angle)
        rotation = torch.stack(
            (angle.mul(0.5).cos(), zero, zero, angle.mul(0.5).sin()), -1
        )
        return _quaternion_multiply(rotation, quaternion)
