"""共享标量拟合、条件编码与显式类型路由组合。"""

import torch
from torch import nn
from ...core.activations import ScalarActivation
from ...core._indexing import gather_axis
from ...data.conditions import _row_count
from ...data.species import _integer_tensor


class ScalarGatedLayer(nn.Module):
    r"""组合标量仿射与激活门的逐元素乘积。

    数学定义为

    $$
    \begin{gathered}
    (v,g)=Wx+b,\qquad y=v\odot\phi(g)
    \end{gathered}
    $$

    Args:
        linear (torch.nn.Module): 生成两倍输出宽度的标量线性组合。
        activation (typing.Callable): 应用于第二半通道的标量门激活。

    Shape:
        输入 (...,C_in)，输出 (...,C_out)，全部特征为不变标量。
    """

    def __init__(self, linear, activation):
        super().__init__()
        self.linear, self.activation = linear, ScalarActivation(activation)

    def forward(self, x):
        """投影并均分两半标量，将值乘以激活门。"""
        value, gate = self.linear(x).chunk(2, dim=-1)
        return value * self.activation(gate)


class ScalarFiLM(nn.Module):
    r"""编码一个共享全局条件并调制显式标量目标。

    数学定义为

    $$
    \begin{gathered}
    (a,b)=\operatorname{projector}_{t}(c),\qquad y=x\odot[1+e^{s_t}\tanh(a)]+e^{b_t}\tanh(b)
    \end{gathered}
    $$

    c 是条件编码，t 指定 FiLM 目标。s_t、b_t 是目标各自的对数强度。

    Args:
        encoder (torch.nn.Module): 将共享条件编码为一行 code 的标量网络。
        projectors (typing.Sequence[torch.nn.Linear]): 每个目标一个投影器，输出为两倍目标宽度。
        scale_strength (torch.Tensor): 每目标的对数缩放强度，传入 Parameter 时注册为参数。
        shift_strength (torch.Tensor): 每目标的对数平移强度，注册角色由传入对象决定。
        condition_dim (int): 共享全局条件宽度 K。
        target_dims (typing.Sequence[int]): 各调制目标的标量宽度。

    Shape:
        条件 (K,) 或 (1,K) 编码为 (1,C_code)，目标特征 (...,C_target) 保持形状，
        条件沿全部前导轴共享。
    """

    def __init__(
        self,
        encoder,
        projectors,
        scale_strength,
        shift_strength,
        *,
        condition_dim,
        target_dims,
    ):
        super().__init__()
        self.encoder, self.projectors = encoder, nn.ModuleList(projectors)
        self.scale_strength, self.shift_strength = scale_strength, shift_strength
        self.condition_dim, self.target_dims = condition_dim, tuple(target_dims)
        if (
            len(projectors) != len(self.target_dims)
            or scale_strength.shape != (len(projectors),)
            or shift_strength.shape != scale_strength.shape
        ):
            raise ValueError("FiLM target/strength counts differ")

    def encode(self, condition):
        """对单个显式共享条件编码为一行 code。"""
        if condition.shape not in ((self.condition_dim,), (1, self.condition_dim)):
            raise ValueError("FiLM condition must be (K,) or (1,K)")
        return self.encoder(condition.reshape(1, self.condition_dim))

    def forward(self, features, code, target):
        """按指定目标调制同宽标量特征。"""
        if features.shape[-1] != self.target_dims[target]:
            raise ValueError("FiLM feature width differs")
        scale, shift = self.projectors[target](code).chunk(2, dim=-1)
        shape = (1,) * (features.ndim - 1) + (features.shape[-1],)
        scale, shift = scale.reshape(shape), shift.reshape(shape)
        return (
            features * (1 + self.scale_strength[target].exp() * scale.tanh())
            + self.shift_strength[target].exp() * shift.tanh()
        )


class ScalarFittingNetwork(nn.Module):
    r"""组合标量隐藏单元、可选 FiLM 和输出投影。

    数学定义为

    $$
    \begin{gathered}
    h_0=\operatorname{film}_0(d,c)\oplus a,\\h_{k+1}=\operatorname{film}_{k+1}(\operatorname{layer}_k(h_k),c),\\y=\operatorname{output}(h_K)
    \end{gathered}
    $$

    d 为输入前 descriptor_dim 列，a 为辅助列。无 conditioner 时各 film 为恒等映射。

    Args:
        hidden (typing.Sequence[torch.nn.Module]): 共享标量仿射或 GLU 隐藏层。
        output (torch.nn.Module): 共享标量输出投影。
        descriptor_dim (int): 输入 FiLM 调制的初始描述符宽度。
        conditioner (ScalarFiLM | None): 可选输入及隐藏层 FiLM 条件调制。

    Shape: 形状
        (...,C_in) 映射为 (...,C_out)，描述符切片之后的辅助输入列保留原值。
    """

    def __init__(self, hidden, output, *, descriptor_dim, conditioner=None):
        super().__init__()
        self.hidden, self.output = nn.ModuleList(hidden), output
        self.descriptor_dim, self.conditioner = descriptor_dim, conditioner

    def features(self, x, condition=None):
        r"""返回包含 FiLM 调制的实际末层隐藏激活。"""
        code = None
        if self.conditioner is not None:
            if condition is None:
                raise ValueError("This fitting network requires a condition")
            code = self.conditioner.encode(condition)
            first = self.conditioner(x[..., : self.descriptor_dim], code, 0)
            x = torch.cat((first, x[..., self.descriptor_dim :]), dim=-1)
        for index, layer in enumerate(self.hidden):
            x = layer(x)
            if self.conditioner is not None:
                x = self.conditioner(x, code, index + 1)
        return x

    def forward(self, x, condition=None):
        r"""从共享隐藏表示返回拟合标量值。"""
        return self.output(self.features(x, condition))


class ScalarPropertyFitting(nn.Module):
    r"""准备标量条件、按类型路由网络并添加原子偏置。

    数学定义为

    $$
    \begin{gathered}
    \widetilde d_i=d_i\oplus a_i,\quad \widetilde d_i^{0}=0\oplus a_i,\\y_i=m_{z_i}[F_{z_i}(\widetilde d_i,c)-v_{z_i}F_{z_i}(\widetilde d_i^0,c)+b_{z_i}],\\h_i=H_{z_i}(\widetilde d_i,c)
    \end{gathered}
    $$

    a_i 收集帧、原子和条件辅助输入，帧/原子输入按声明统计量归一化。F/H 分别为输出及隐藏特征，v 控制真空描述符基线扣除，m 为类型保留掩码。该层返回逐节点标量与隐藏特征。

    Args:
        networks (typing.Sequence[torch.nn.Module]): 单个共享网络或逐模型类型独立网络。
        descriptor_dim (int): 描述符宽度 C。
        num_types (int): 模型全局类型表大小。
        shared_types (bool): 是否显式跨类型共享网络，False 在单类型模型中也保留逐类型路由。
        compute_dtype (torch.dtype): 显式拟合计算精度。
        output_dtype (torch.dtype): 最终性质输出精度。
        bias (torch.Tensor): 执行所需固定逐类型原子偏移 (num_types,C_out)。
        type_keep (torch.Tensor): 执行所需固定逐类型输出掩码，隐藏激活独立计算。
        frame_mean (torch.Tensor | None): 可选固定图参数均值。
        frame_inv_std (torch.Tensor | None): 可选固定图参数标准差倒数。
        atomic_mean (torch.Tensor | None): 可选固定节点参数均值。
        atomic_inv_std (torch.Tensor | None): 可选固定节点参数标准差倒数。
        condition (torch.Tensor | None): 可选共享全局条件向量。
        default_frame (torch.Tensor | None): 可选默认图参数。
        vacuum_types (typing.Sequence[int] | None): 可选逐类型真空参考减除声明。
        ignore_atomic (bool): 是否保留统计量但省略网络原子输入。
        film_first_network (bool): 条件 SeZM 路径是否全局采用第零网络，并保留已存储
            的其余来源类型网络。

    Shape: 形状
        描述符 (N,C)，类型与批次 (N,)，图参数 (B,K_f)，原子参数 (N,K_a)。
        返回性质 (N,C_out) 及隐藏特征 (N,H)，全部条件均为不变标量。类型整数
        位于 [-num_types,num_types)，保留来源有符号索引。共享或 FiLM 优先网络中
        负类型选择绕回的偏置与掩码行，独立类型路由中负类型不匹配网络。
        批次索引为显式 num_graphs 范围内的非负整数，包含空图。
    """

    def __init__(
        self,
        networks,
        *,
        descriptor_dim,
        num_types,
        shared_types,
        compute_dtype,
        output_dtype,
        bias,
        type_keep,
        frame_mean=None,
        frame_inv_std=None,
        atomic_mean=None,
        atomic_inv_std=None,
        condition=None,
        default_frame=None,
        vacuum_types=None,
        ignore_atomic=False,
        film_first_network=False,
    ):
        super().__init__()
        if isinstance(num_types, bool) or not isinstance(num_types, int) or num_types < 1:
            raise ValueError("Fitting num_types must be a positive integer")
        if len(networks) != (1 if shared_types else num_types):
            raise ValueError("Fitting requires one shared or one network per type")
        self.networks = nn.ModuleList(networks)
        self.descriptor_dim, self.num_types = descriptor_dim, num_types
        self.shared_types = bool(shared_types)
        self.compute_dtype, self.output_dtype = compute_dtype, output_dtype
        self.vacuum_types = None if vacuum_types is None else tuple(vacuum_types)
        self.ignore_atomic, self.film_first_network = ignore_atomic, film_first_network
        for name, value in (
            ("bias", bias),
            ("type_keep", type_keep),
            ("frame_mean", frame_mean),
            ("frame_inv_std", frame_inv_std),
            ("atomic_mean", atomic_mean),
            ("atomic_inv_std", atomic_inv_std),
            ("condition", condition),
            ("default_frame", default_frame),
        ):
            self.register_buffer(
                name, None if value is None else value.detach().clone()
            )

    def forward(self, descriptor, types, batch, num_graphs, *, frame=None, atomic=None):
        r"""按显式图与类型路由拟合规范扁平节点标量。"""
        N = descriptor.shape[0]
        if (
            descriptor.ndim != 2
            or not descriptor.is_floating_point()
            or descriptor.shape[1] != self.descriptor_dim
            or types.shape != (N,)
            or batch.shape != (N,)
        ):
            raise ValueError("Fitting descriptor/type/batch axes differ")
        num_graphs = _row_count(num_graphs, "num_graphs")
        types = _integer_tensor(types, "Fitting types")
        batch = _integer_tensor(batch, "Fitting batch")
        if types.device != descriptor.device or batch.device != descriptor.device:
            raise ValueError("Fitting descriptor/type/batch devices differ")
        torch._assert_async(
            ((types >= -self.num_types) & (types < self.num_types)).all(),
            "Fitting type outside declared signed table domain",
        )
        torch._assert_async(
            ((batch >= 0) & (batch < num_graphs)).all(),
            "Fitting batch outside declared graph domain",
        )
        x = descriptor.to(self.compute_dtype)
        zero = torch.zeros_like(x) if self.vacuum_types is not None else None
        auxiliary = []
        if self.frame_mean is not None:
            if frame is None:
                if self.default_frame is None:
                    raise ValueError("Frame parameters are required")
                frame = self.default_frame.expand(num_graphs, -1)
            if (
                frame.shape != (num_graphs, self.frame_mean.numel())
                or not frame.is_floating_point()
                or frame.device != descriptor.device
            ):
                raise ValueError("Frame parameter axes differ")
            value = (
                frame.to(self.compute_dtype) - self.frame_mean
            ) * self.frame_inv_std
            auxiliary.append(gather_axis(value, batch, dim=0))
        if self.atomic_mean is not None and not self.ignore_atomic:
            if (
                atomic is None
                or atomic.shape != (N, self.atomic_mean.numel())
                or not atomic.is_floating_point()
                or atomic.device != descriptor.device
            ):
                raise ValueError("Atomic parameters are required with declared width")
            auxiliary.append(
                (atomic.to(self.compute_dtype) - self.atomic_mean) * self.atomic_inv_std
            )
        if self.condition is not None and not self.film_first_network:
            auxiliary.append(self.condition.reshape(1, -1).expand(N, -1))
        if auxiliary:
            x = torch.cat((x, *auxiliary), dim=-1)
            if zero is not None:
                zero = torch.cat((zero, *auxiliary), dim=-1)
        shared = self.shared_types or self.film_first_network
        value, features = None, None
        for index, network in enumerate(self.networks):
            if self.film_first_network and index:
                continue
            hidden = network.features(x, self.condition)
            fitted = network.output(hidden)
            if zero is not None and (
                shared or index >= len(self.vacuum_types) or self.vacuum_types[index]
            ):
                fitted = fitted - network(zero, self.condition)
            fitted = fitted + (
                gather_axis(self.bias, types, dim=0, wrap_negative=True)
                if shared
                else self.bias[index]
            ).to(self.compute_dtype)
            if not shared:
                selected = (types == index).unsqueeze(-1)
                fitted = torch.where(selected, fitted, 0.0)
                hidden = torch.where(selected, hidden, 0.0)
            value = fitted if value is None else value + fitted
            features = hidden if features is None else features + hidden
        value = torch.where(self.type_keep[types].bool().unsqueeze(-1), value, 0.0)
        return value.to(self.output_dtype), features
