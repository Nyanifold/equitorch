r"""由球面消息、标量拟合与物理读出组合的 SeZM 描述符和双分支模型。
"""

from contextlib import nullcontext, contextmanager
import torch
from torch import nn
from torch.nn import functional as F

from ...irreps import Irreps
from ...data import keys
from ...core.scatter import ScatterSum
from ...core._indexing import gather_axis
from ..readouts.physical_readout import ConservativeEdgeReadout, DenoisingReadout
from ...core.rotation import RotationBlockPlan
from ..geometry import smooth_edge_quaternion


class SeZMDescriptor(nn.Module):
    r"""在规范扁平原子图上组合SeZM 1.1 描述符。

    数学定义为

    $$
    \begin{gathered}
    h^{(0)}=\operatorname{embedding}(Z,\mathbf r,c),\quad h^{(k+1)}=\operatorname{interaction}_k(h^{(k)}),\quad d=\operatorname{invariant}(h^{(K)})
    \end{gathered}
    $$

    字典接口

    - 必需读取 `pos`、`atom_types`、`edge_index`、`edge_vectors`、`edge_mask`、`batch`、`ptr`。
    - 条件读取 电荷/自旋编码启用时消费 `conditions["charge"]`、`conditions["spin"]`，若缺省且配置 default_condition_indices 则用内部默认值。可选 `node_seed_features` 加入完整初始隐表示。
    - 写入与输出 `descriptor`、`node_features`。
    - 返回与副作用 返回输入浅副本，写入最终描述符与节点表示。
    - 字段命名 固定键名。

    Args:
        type_embedding (torch.nn.Module): 模型全局类型表，包含可学习填充行。
        radial_basis (torch.nn.Module): 使用固定来源常量的共享径向特征模块。
        radial_embedding (torch.nn.Module): 生成逐阶、逐通道径向特征的标量网络。
        envelope (torch.nn.Module): 标量边截断。
        rotation (torch.nn.Module): 四元数共轭变换后的固定 SeZM 实基 WignerD。
        blocks (typing.Sequence[torch.nn.Module]): 共享球面交互块。
        output (torch.nn.Module): 共享末端等变前馈网络。
        node_degrees (typing.Sequence[int]): 显式节点角动量调度，每个块一个值。
        compute_dtype (torch.dtype): 几何、径向和初始化计算精度。
        parameter_dtype (torch.dtype): 主干计算精度。
        output_dtype (torch.dtype): 标量描述符输出精度。
        epsilon (float): 几何范数稳定常数。
        degree_floor (float): 包络平方度归一化的加性下限。
        environment (torch.nn.Module | None): 可选共享环境初始嵌入。
        film_norms (typing.Sequence[torch.nn.Module] | None): 可选的两个标量 RMS 模块，显式保留单特征组轴。
        film_strengths (typing.Sequence[torch.nn.Parameter] | None): 可选的两个可学习对数强度。
        geometric (torch.nn.Module | None): 可选共享几何初始嵌入。
        extra_rotation (torch.nn.Module | None): 可选的高阶初始节点 Wigner 矩阵计算器。
        condition (torch.nn.Module | None): 可选共享电荷与自旋类别条件编码。
        default_condition (typing.Sequence[int] | None): 可选规范电荷与自旋索引对，从零编号。
        final_depth (torch.nn.Module | None): 可选描述符级深度注意力。
        history (str | None): None、unit 或 block 历史策略。
        random_gamma (bool): 是否在训练时启用随机局部 Z 轴转动。
        use_amp (bool): 是否在训练时对 CUDA 主干块启用 bfloat16 自动混合精度。
        input_mode (str): 显式 sparse 或 neighbors 执行语义。
        inner_clamp (torch.nn.Module | None): 可选稀疏路径标量距离限幅。
        source_freeze (torch.nn.Module | None): 可选稀疏路径物理来源门。
        type_keep (torch.Tensor | None): 可选类型对布尔表，按 [接收类型,发送类型] 索引。
        type_names (typing.Sequence[str] | None): 可选模型全局化学符号序列。

    Shape:
        AtomicDataDict 必含 pos (N,3)、atom_types (N,)、batch (N,)、ptr (B+1,)、
        edge_index (2,E)、edge_vectors (E,3)、edge_mask (E,)。规范边向量指向
        发送方至接收方，SeZM 几何约定取其负向量，消息边方向保持声明。
        可选条件含整数 charge/spin (B,) 和 node_seed_features (N,D_initial,1,C)。
        返回数据副本并加入 descriptor (N,C) 和 node_features (N,D_final,1,C)。
        neighbors 无边时跳过交互，node_features 保留初始角动量阶。
        调用方几何值须保留对位置和晶胞的自动微分连接。

    Note:
        该模块负责单域描述符数学运算，域通信与能量拟合由独立模型设施承担。
    """

    def __init__(
        self,
        type_embedding,
        radial_basis,
        radial_embedding,
        envelope,
        rotation,
        blocks,
        output,
        *,
        node_degrees,
        compute_dtype,
        parameter_dtype,
        output_dtype,
        epsilon=1e-7,
        degree_floor=0.25,
        environment=None,
        film_norms=None,
        film_strengths=None,
        geometric=None,
        extra_rotation=None,
        condition=None,
        default_condition=None,
        final_depth=None,
        history=None,
        random_gamma=True,
        use_amp=True,
        input_mode="sparse",
        inner_clamp=None,
        source_freeze=None,
        type_keep=None,
        type_names=None,
    ):
        super().__init__()
        if input_mode not in ("sparse", "neighbors") or history not in (
            None,
            "unit",
            "block",
        ):
            raise ValueError("Invalid descriptor execution/history strategy")
        if not blocks or len(node_degrees) != len(blocks):
            raise ValueError("Descriptor needs a node degree for each block")
        if (environment is None) != (film_norms is None) or (environment is None) != (
            film_strengths is None
        ):
            raise ValueError("Environment conditioning requires norms and strengths")
        if (history is None) != (final_depth is None):
            raise ValueError("Descriptor history requires final depth attention")
        self.type_embedding, self.radial_basis, self.radial_embedding = (
            type_embedding,
            radial_basis,
            radial_embedding,
        )
        self.envelope, self.rotation, self.output = envelope, rotation, output
        self.blocks = nn.ModuleList(blocks)
        self.node_degrees = tuple(node_degrees)
        self.compute_dtype, self.parameter_dtype, self.output_dtype = (
            compute_dtype,
            parameter_dtype,
            output_dtype,
        )
        self.epsilon, self.degree_floor = epsilon, degree_floor
        self.environment = environment
        self.film_norms = None if film_norms is None else nn.ModuleList(film_norms)
        self.film_strengths = (
            None if film_strengths is None else nn.ParameterList(film_strengths)
        )
        self.geometric, self.extra_rotation, self.condition = (
            geometric,
            extra_rotation,
            condition,
        )
        self.default_condition = (
            None if default_condition is None else tuple(default_condition)
        )
        if self.default_condition is not None and (
            condition is None
            or len(self.default_condition) != 2
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value < spec.num_classes
                for value, spec in zip(self.default_condition, condition.condition_specs)
            )
        ):
            raise ValueError("Default conditions require two canonical table indices")
        self.register_buffer(
            "default_condition_indices",
            None if self.default_condition is None else torch.tensor([self.default_condition], dtype=torch.long),
            persistent=False,
        )
        self.final_depth, self.history = final_depth, history
        self.random_gamma, self.use_amp, self.input_mode = (
            random_gamma,
            use_amp,
            input_mode,
        )
        self.inner_clamp, self.source_freeze = inner_clamp, source_freeze
        self.type_names = None if type_names is None else tuple(type_names)
        self.channels = type_embedding.embedding_dim
        self.register_buffer(
            "type_keep", None if type_keep is None else type_keep.clone().bool()
        )
        self.scatter = ScatterSum()
        self.rotation_irreps = Irreps(rotation.lmax)
        if geometric is not None:
            self.register_buffer(
                "zonal_rows",
                torch.arange(1, (geometric.lmax + 1) ** 2),
                persistent=False,
            )
            self.register_buffer(
                "zonal_columns",
                torch.tensor(
                    [
                        degree * degree + degree
                        for degree in range(1, geometric.lmax + 1)
                        for _ in range(2 * degree + 1)
                    ]
                ),
                persistent=False,
            )
        self.extra_irreps = (
            None
            if extra_rotation is None
            else Irreps(extra_rotation.lmax)
        )
        self.rotation_plan = RotationBlockPlan(self.rotation_irreps, rotation.lmax)
        self.extra_rotation_plan = (
            None
            if extra_rotation is None
            else RotationBlockPlan(self.extra_irreps, extra_rotation.lmax)
        )

    def _rotation(self, q, calculator, plan):
        conjugate = q * q.new_tensor([1, 1, -1, -1])
        return plan.matrix(calculator(conjugate))

    def _backbone(self, x, radial, edges, rotation, envelope, inverse, source_weight):
        history = [x]
        for i, block in enumerate(self.blocks):
            dim = (self.node_degrees[i] + 1) ** 2
            current = x[:, :dim]
            sources = (
                None if self.history is None else [value[:, :dim] for value in history]
            )
            x, summary, message, ffns = block(
                current,
                radial[:, : block.message.layout.lmax + 1],
                edges,
                rotation,
                envelope=envelope,
                inverse_degree=inverse,
                source_weight=source_weight,
                rotation_inverse=rotation.transpose(-1, -2),
                history=sources,
            )
            if self.history == "unit":
                history.append(message)
                history.extend(ffns)
            elif self.history == "block":
                history.append(summary)
        if self.final_depth is not None:
            final_dim = (self.node_degrees[-1] + 1) ** 2
            x = self.final_depth(
                [value[:, :final_dim] for value in history],
                scalar_extractor=lambda value: value[:, 0].flatten(-2),
                current=x,
            ).to(self.parameter_dtype)
        return x

    @torch.autocast("cuda", enabled=False)
    def _edge_geometry(self, data, embedding):
        types, edges = data[keys.ATOM_TYPE_KEY], data[keys.EDGE_INDEX_KEY]
        N, dtype = types.shape[0], self.compute_dtype
        keep = data[keys.EDGE_MASK_KEY].bool()
        if self.type_keep is not None:
            keep = keep & self.type_keep[types[edges[1]], types[edges[0]]]
        keep_f = keep.to(dtype).unsqueeze(-1)
        vectors = -data[keys.EDGE_VECTORS_KEY].to(dtype)
        vectors = vectors * keep_f + F.pad(1 - keep_f, (2, 0))
        length = torch.sqrt(vectors.square().sum(-1, keepdim=True) + self.epsilon**2)
        if self.inner_clamp is not None and self.input_mode == "sparse":
            clamped = self.inner_clamp(length)
            vectors = vectors * (clamped / length)
            length = clamped
        envelope = self.envelope(length) * keep_f
        basis = self.radial_basis(length.squeeze(-1)) * keep_f
        quaternion = smooth_edge_quaternion(
            vectors,
            edge_len=length,
            epsilon=self.epsilon,
            random_roll=self.random_gamma and self.training,
        )
        rotation = self._rotation(quaternion, self.rotation, self.rotation_plan)
        inverse = torch.rsqrt(
            self.scatter(envelope.squeeze(-1).square(), edges, num_nodes=N)
            + self.degree_floor
        ).reshape(N, 1, 1)
        source_weight = None
        if self.source_freeze is not None and self.input_mode == "sparse":
            source_weight = self.source_freeze(length, edges[0], N, keep=keep_f)
        edge_type = (embedding[edges[0]] + embedding[edges[1]]) * keep_f.to(embedding)
        return (
            vectors,
            basis,
            envelope,
            quaternion,
            rotation,
            inverse,
            source_weight,
            edge_type,
        )

    def forward(self, data):
        r"""在声明的图上计算标量描述符和完整末端隐特征。"""
        types, edges = data[keys.ATOM_TYPE_KEY], data[keys.EDGE_INDEX_KEY]
        if types.ndim != 1 or edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError("Descriptor types/edge index axes differ")
        N, E = types.shape[0], edges.shape[1]
        if (
            types.ndim != 1
            or edges.shape != (2, E)
            or data[keys.EDGE_VECTORS_KEY].shape != (E, 3)
            or data[keys.EDGE_MASK_KEY].shape != (E,)
            or data[keys.POSITIONS_KEY].shape != (N, 3)
            or data[keys.BATCH_KEY].shape != (N,)
            or data[keys.PTR_KEY].ndim != 1
        ):
            raise ValueError("Descriptor graph axes differ")
        dtype, C = self.compute_dtype, self.channels
        embedding = self.type_embedding(types)
        if self.condition is not None:
            conditions = data.get("conditions")
            if conditions is None:
                if self.default_condition_indices is None:
                    raise ValueError("Canonical charge/spin conditions are required by this descriptor")
                defaults = self.default_condition_indices.expand(data[keys.PTR_KEY].shape[0] - 1, 2)
                conditions = {"charge": defaults[:, 0], "spin": defaults[:, 1]}
            rows = data[keys.PTR_KEY].shape[0] - 1
            if any(conditions[name].shape != (rows,) for name in ("charge", "spin")):
                raise ValueError("Charge/spin conditions require one category per graph")
            embedding = embedding + gather_axis(
                self.condition(conditions), data[keys.BATCH_KEY], dim=0
            )
        (
            vectors,
            basis,
            envelope,
            quaternion,
            rotation,
            inverse,
            source_weight,
            edge_type,
        ) = self._edge_geometry(data, embedding)
        active = self.input_mode == "sparse" or E > 0
        radial = self.radial_embedding(basis).reshape(
            E, self.node_degrees[0] + 1, C
        ) * envelope.reshape(E, 1, 1)
        scalar = embedding
        if self.environment is not None and active:
            film = self.environment(
                vectors,
                basis,
                envelope,
                types,
                edges,
                inverse,
                source_weight=source_weight,
            )
            scale = self.film_norms[0](film[:, None, :C]).squeeze(1)
            shift = self.film_norms[1](film[:, None, C:]).squeeze(1)
            scalar = (
                scalar * (1 + self.film_strengths[0].exp() * scale.tanh())
                + self.film_strengths[1].exp() * shift.tanh()
            )
        x = torch.cat(
            (
                scalar[:, None, None],
                scalar.new_zeros(N, (self.node_degrees[0] + 1) ** 2 - 1, 1, C),
            ),
            dim=1,
        )
        if self.geometric is not None and active:
            dim = rotation.shape[-1]
            count = dim - 1
            zonal = rotation.transpose(-1, -2)[
                :, self.zonal_rows[:count], self.zonal_columns[:count]
            ]
            if self.extra_rotation is not None:
                extra = self._rotation(
                    quaternion, self.extra_rotation, self.extra_rotation_plan
                ).transpose(-1, -2)
                zonal = torch.cat(
                    (
                        zonal,
                        extra[:, self.zonal_rows[count:], self.zonal_columns[count:]],
                    ),
                    dim=1,
                )
            x = x + self.geometric(
                zonal, radial[:, 1:], edges, inverse, source_weight=source_weight
            ).unsqueeze(2)
        radial = (
            radial.to(self.parameter_dtype)
            + edge_type.to(self.parameter_dtype)[:, None]
            if self.input_mode == "sparse"
            else (radial + edge_type[:, None]).to(self.parameter_dtype)
        )
        x = x.to(self.parameter_dtype)
        if keys.NODE_SEED_FEATURES_KEY in data:
            if data[keys.NODE_SEED_FEATURES_KEY].shape != x.shape:
                raise ValueError(
                    "Node seed must match the complete initial representation"
                )
            x = x + data[keys.NODE_SEED_FEATURES_KEY].to(self.parameter_dtype)
        if active:
            context = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.use_amp and self.training and x.is_cuda
                else nullcontext()
            )
            with context:
                x = self._backbone(
                    x,
                    radial,
                    edges,
                    rotation.to(self.parameter_dtype),
                    envelope.to(self.parameter_dtype),
                    inverse.to(self.parameter_dtype),
                    None
                    if source_weight is None
                    else source_weight.to(self.parameter_dtype),
                )
        ffn_in = x[:, : self.output.layout.dim].to(dtype)
        descriptor = (ffn_in + self.output(ffn_in))[:, 0, 0].to(self.output_dtype)
        result = dict(data)
        result[keys.DESCRIPTOR_KEY], result[keys.NODE_FEATURES_KEY] = (
            descriptor,
            x.contiguous(),
        )
        return result


class SeZMModel(nn.Module):
    r"""组合单域 SeZM 保守能量分支及可选去噪分支。

    数学定义为

    $$
    \begin{gathered}
    (d,h)=\operatorname{descriptor}(\mathcal G),\quad E=\operatorname{fitting}(d,Z,c),\quad(\mathbf F,\mathcal V)=\operatorname{readout}(E,\mathcal G)
    \end{gathered}
    $$

    字典接口

    - 必需读取 `pos`、`atom_types`、`edge_index`、`edge_vectors`、`edge_mask`、`batch`、`ptr`。
    - 条件读取 沿用 SeZMDescriptor 的 `conditions`。拟合配置按需消费 `frame_parameters`、`atomic_parameters`。保守导数可读取 `edge_scatter_index`、`scatter_batch`、`coordinate_correction`，缺省前两者取 `edge_index`、`batch`。dens 可读取 `force_input`、`noise_mask`，缺省使用零力与全 False 掩码。`edge_cell_shift` 存在时在 dens 工作图中分离几何。
    - 写入与输出 ener/energy() 写 `descriptor`、`node_features`、`atomic_energy`、`total_energy`、`atom_mask`、`atomic_features`、`structural_features`。ener 且 derivatives=True 时还写 `forces`、`atomic_virial`、`virial`。dens 写 `descriptor`、`node_features`、`node_seed_features`、`atomic_energy`、`total_energy`、`forces`、`atom_mask`、`normalized_atomic_energy`、`normalized_total_energy`、`normalized_forces`、`normalized_clean_forces`、`normalized_denoising_forces`。 工作图覆盖 `edge_vectors` 并按需要转换 `frame_parameters`、`atomic_parameters`，dens 工作图还覆盖 `pos` 及存在的 `edge_cell_shift`。
    - 返回与副作用 在工作浅副本及描述符结果中写入。energy() 返回可微能量图，dens 分支在工作图写 node_seed_features。
    - 字段命名 固定键名。

    内部 descriptor 结果须含 `descriptor`、`node_features`，去噪拟合结果须含 `energy`、`clean_dforce`、`denoising_dforce`。derivatives=True 的保守分支将 edge_vectors 准备为独立可微叶张量。

    Args:
        descriptor (SeZMDescriptor): sparse 路径描述符。
        fitting (torch.nn.Module): 使用实际条件与统计量的共享标量拟合模块。
        type_bias (torch.Tensor): 固定输出统计偏置 (num_types,1)。ener 添加偏置，
            dens 还应用逐类型残差能量标准差。
        atom_keep (torch.Tensor): 按模型类型索引的固定原子输出掩码。
        edge_dtype (torch.dtype): 来源几何及自动微分端点精度。
        reduction_dtype (torch.dtype): 来源内部能量与位力归约精度。
        output_energy_dtype (torch.dtype): 公开归约能量与位力精度。
        type_names (typing.Sequence[str] | None): 来源顺序的模型全局化学符号。
        pair_energy (torch.nn.Module | None): 可选屏蔽对势，在学习原子掩码之后添加。
        training_precision (str): 训练时 CUDA float32 矩阵乘法策略。
        eval_precision (str): 求值时 CUDA float32 矩阵乘法策略。
        denoising (torch.nn.Module | None): 可选去噪拟合模块，两套标量拟合头均保留。
        type_std (torch.Tensor | None): 逐类型 DeNS 残差能量标准差。
        force_scale (torch.Tensor | None): DeNS 力均方根标量。
        active_mode (str): 显式 ener 或 dens 执行模式。

    Shape:
        规范描述符图可附带 frame_parameters (B,K_f)、atomic_parameters (N,K_a)、
        edge_scatter_index (2,E)、scatter_positions (N_scatter,3)、scatter_batch
        (N_scatter,) 和 coordinate_correction (N_scatter,3)。ener 输出
        atomic_energy (N,1)、total_energy (B,)、forces (N_scatter,3)、
        atomic_virial (N_scatter,3,3)、virial (B,3,3) 及描述符、隐特征和标量特征。
        dens 使用可选 force_input (N,3) 和 noise_mask (N,)，预测自有节点力
        (N,3)，并返回归一化能量及力训练输出。

    Note:
        保守力对规范边叶张量求导，与来源底层接口一致。energy() 保留纯标量
        能量图，供需要坐标连接的调用方使用。dens 前向分离几何，保留辅助条件
        和力输入梯度，公开力始终为物理干净力，归一化训练力按噪声掩码选择。
        模式由构造与配置显式确定。完整模型转换将 DeNS 输入与向量读出基对齐到
        描述符 Wigner 基，公共力输入输出使用物理 XYZ，参考比较应用显式约定映射。
    """

    def __init__(
        self,
        descriptor,
        fitting,
        *,
        type_bias,
        atom_keep,
        edge_dtype,
        reduction_dtype,
        output_energy_dtype,
        type_names,
        pair_energy=None,
        training_precision="highest",
        eval_precision="highest",
        denoising=None,
        type_std=None,
        force_scale=None,
        active_mode="ener",
    ):
        super().__init__()
        if descriptor.input_mode != "sparse":
            raise ValueError(
                "The conservative model requires current sparse descriptor semantics"
            )
        self.descriptor, self.fitting, self.pair_energy = (
            descriptor,
            fitting,
            pair_energy,
        )
        self.register_buffer("type_bias", type_bias.detach().clone())
        self.register_buffer("atom_keep", atom_keep.detach().clone())
        self.edge_dtype, self.reduction_dtype, self.output_energy_dtype = (
            edge_dtype,
            reduction_dtype,
            output_energy_dtype,
        )
        self.type_names = tuple(type_names)
        self.training_precision, self.eval_precision = (
            training_precision,
            eval_precision,
        )
        self.scatter = ScatterSum()
        self.readout = ConservativeEdgeReadout(reduction_dtype=reduction_dtype)
        if (denoising is None) != (type_std is None) or (denoising is None) != (
            force_scale is None
        ):
            raise ValueError("Denoising fitting requires energy and force statistics")
        self.denoising = denoising
        self.denoising_readout = (
            None
            if denoising is None
            else DenoisingReadout(
                type_std, force_scale, reduction_dtype=reduction_dtype
            )
        )
        self.set_active_mode(active_mode)
        object.__setattr__(self, "_compiled_force_readout", None)
        object.__setattr__(self, "_compiled_denoising", None)

    def __getstate__(self):
        state = super().__getstate__()
        state["_compiled_force_readout"] = None
        state["_compiled_denoising"] = None
        return state

    def _apply(self, fn, recurse=True):
        self.clear_execution_cache()
        return super()._apply(fn, recurse=recurse)

    def clear_execution_cache(self):
        r"""使编译参数拓扑缓存失效，并保留数学运算定义。"""
        object.__setattr__(self, "_compiled_force_readout", None)
        object.__setattr__(self, "_compiled_denoising", None)

    def get_active_mode(self):
        r"""返回显式配置的当前执行分支。"""
        return self._active_mode

    def set_active_mode(self, mode):
        r"""选择已有分支，保留既有参数与可训练性标志。"""
        if mode not in ("ener", "dens"):
            raise ValueError("SeZM mode must be ener or dens")
        if mode == "dens" and self.denoising is None:
            raise ValueError("No denoising fitting was configured")
        self._active_mode = mode

    def compile_denoising(self, *, dynamic=False, options=None):
        r"""编译完整 DeNS 张量计算，输入准备在编译区域之外执行。"""
        if self.denoising is None:
            raise ValueError("No denoising fitting was configured")
        compiled = torch.compile(
            self._denoising_compute, fullgraph=True, dynamic=dynamic, options=options
        )
        object.__setattr__(self, "_compiled_denoising", compiled)

    def _denoising_compute(self, graph, forces, mask):
        current = dict(graph)
        current[keys.NODE_SEED_FEATURES_KEY] = self.denoising.build_force_embedding(
            forces, mask
        )
        result = self.descriptor(current)
        types, batch = graph[keys.ATOM_TYPE_KEY], graph[keys.BATCH_KEY]
        B = graph[keys.PTR_KEY].shape[0] - 1
        fitted = self.denoising(
            result[keys.DESCRIPTOR_KEY],
            result[keys.NODE_FEATURES_KEY],
            types,
            batch,
            B,
            mask=mask,
            frame=graph.get(keys.FRAME_PARAMETERS_KEY),
            atomic=graph.get(keys.ATOMIC_PARAMETERS_KEY),
        )
        # 来源实现先拼接标量分支与两个向量分支，再计算统计量。
        dtype = torch.promote_types(
            fitted["energy"].dtype, fitted["clean_dforce"].dtype
        )
        result.update(
            self.denoising_readout(
                fitted["energy"].to(dtype),
                fitted["clean_dforce"].to(dtype),
                fitted["denoising_dforce"].to(dtype),
                types,
                batch,
                B,
                mask=mask,
                type_bias=self.type_bias,
                type_keep=self.atom_keep,
            )
        )
        return result

    def denoise(self, data):
        r"""执行几何已分离、辅助输入可微的 DeNS 分支。"""
        if self.denoising is None:
            raise ValueError("No denoising fitting was configured")
        if self.pair_energy is not None:
            raise NotImplementedError("DeNS does not support analytical pair bridging")
        graph = dict(data)
        original = graph[keys.POSITIONS_KEY].dtype
        for key in (
            keys.POSITIONS_KEY,
            keys.EDGE_VECTORS_KEY,
            keys.EDGE_CELL_SHIFT_KEY,
        ):
            if key in graph:
                graph[key] = graph[key].detach().to(self.edge_dtype)
        for key in (keys.FRAME_PARAMETERS_KEY, keys.ATOMIC_PARAMETERS_KEY):
            if key in graph:
                graph[key] = graph[key].to(original).to(self.edge_dtype)
        N = graph[keys.ATOM_TYPE_KEY].shape[0]
        forces = graph.get(keys.FORCE_INPUT_KEY)
        forces = (
            graph[keys.POSITIONS_KEY].new_zeros(N, 3)
            if forces is None
            else forces.to(
                device=graph[keys.POSITIONS_KEY].device, dtype=self.edge_dtype
            )
        )
        mask = graph.get(keys.NOISE_MASK_KEY)
        mask = (
            torch.zeros(N, dtype=torch.bool, device=forces.device)
            if mask is None
            else mask.to(device=forces.device, dtype=torch.bool)
        )
        if forces.shape != (N, 3) or mask.shape != (N,):
            raise ValueError("DeNS force/mask must match flattened owned nodes")
        with self._precision(forces.device):
            compute = (
                self._denoising_compute
                if self._compiled_denoising is None
                else self._compiled_denoising
            )
            result = compute(graph, forces, mask)
        # 来源实现只转换声明的公开字段，保留已归一化
        # training tensors in their compute/reduction dtype.
        if original != self.edge_dtype:
            result[keys.ATOMIC_ENERGY_KEY] = result[keys.ATOMIC_ENERGY_KEY].to(original)
            result[keys.FORCES_KEY] = result[keys.FORCES_KEY].to(original)
            result[keys.ATOM_MASK_KEY] = result[keys.ATOM_MASK_KEY].to(original)
        result[keys.TOTAL_ENERGY_KEY] = result[keys.TOTAL_ENERGY_KEY].to(
            self.output_energy_dtype
        )
        return result

    def compile_force_readout(self, *, dynamic=False, options=None):
        r"""编译能量、力运算及力损失梯度。

        Args:
            dynamic (bool): 是否允许编译图使用符号输入形状。
            options (dict | None): 可选 Inductor 执行配置。

        输入叶张量和 TF32、精度准备在编译区域之外完成。torch.func 将一阶导数
        表达为张量运算，使编译器可以对力损失求参数梯度。执行缓存独立于
        state_dict，深拷贝时清除。
        """
        compiled = torch.compile(
            self._functional_compute, fullgraph=True, dynamic=dynamic, options=options
        )
        object.__setattr__(self, "_compiled_force_readout", compiled)

    def _functional_compute(self, graph):
        vectors = graph[keys.EDGE_VECTORS_KEY]

        def objective(value):
            current = dict(graph)
            current[keys.EDGE_VECTORS_KEY] = value
            result = self.energy(current)
            return result[keys.TOTAL_ENERGY_KEY].sum(), result

        gradient, result = torch.func.grad(objective, has_aux=True)(vectors)
        if not self.training:
            gradient = gradient.detach()
        force, atomic, virial = self.readout.assemble(
            gradient,
            vectors,
            graph.get(keys.EDGE_SCATTER_INDEX_KEY, graph[keys.EDGE_INDEX_KEY]),
            graph.get(keys.SCATTER_BATCH_KEY, graph[keys.BATCH_KEY]),
            graph[keys.EDGE_MASK_KEY],
            graph[keys.PTR_KEY].shape[0] - 1,
            coordinate_correction=graph.get(keys.COORDINATE_CORRECTION_KEY),
        )
        (
            result[keys.FORCES_KEY],
            result[keys.ATOMIC_VIRIAL_KEY],
            result[keys.VIRIAL_KEY],
        ) = force, atomic, virial
        return result

    @contextmanager
    def _precision(self, device):
        if device.type != "cuda":
            yield
            return
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision(
                self.training_precision if self.training else self.eval_precision
            )
            yield
        finally:
            torch.set_float32_matmul_precision(previous)

    def energy(self, data):
        r"""返回保留边连接的纯可微能量图。"""
        result = self.descriptor(data)
        types, batch = data[keys.ATOM_TYPE_KEY], data[keys.BATCH_KEY]
        B = data[keys.PTR_KEY].shape[0] - 1
        fitted, hidden = self.fitting(
            result[keys.DESCRIPTOR_KEY],
            types,
            batch,
            B,
            frame=data.get(keys.FRAME_PARAMETERS_KEY),
            atomic=data.get(keys.ATOMIC_PARAMETERS_KEY),
        )
        mask = (types >= 0).to(torch.int32) * self.atom_keep[types].to(torch.int32)
        energy = (fitted + self.type_bias[types]) * mask[:, None]
        if self.pair_energy is not None:
            energy = energy + self.pair_energy(
                data[keys.EDGE_VECTORS_KEY],
                data[keys.EDGE_INDEX_KEY],
                types,
                data[keys.EDGE_MASK_KEY],
            )
        result[keys.ATOMIC_ENERGY_KEY] = energy
        result[keys.TOTAL_ENERGY_KEY] = self.scatter(
            energy.to(self.reduction_dtype), batch, B
        ).squeeze(-1)
        result[keys.ATOM_MASK_KEY] = mask
        result[keys.ATOMIC_FEATURES_KEY] = hidden
        result[keys.STRUCTURAL_FEATURES_KEY] = self.scatter(
            hidden * mask[:, None].to(hidden), batch, B
        )
        return result

    def forward(self, data, *, derivatives=True):
        r"""准备来源精度，再计算能量及可选边导数力。"""
        if self._active_mode == "dens":
            return self.denoise(data)
        original = data[keys.POSITIONS_KEY].dtype
        graph = dict(data)
        for key in (keys.FRAME_PARAMETERS_KEY, keys.ATOMIC_PARAMETERS_KEY):
            if key in graph:
                graph[key] = graph[key].to(original).to(self.edge_dtype)
        vectors = graph[keys.EDGE_VECTORS_KEY].to(self.edge_dtype)
        if derivatives:
            vectors = vectors.detach().requires_grad_(True)
        graph[keys.EDGE_VECTORS_KEY] = vectors
        with (
            torch.enable_grad() if derivatives else nullcontext(),
            self._precision(vectors.device),
        ):
            compiled = self._compiled_force_readout
            result = (
                compiled(graph)
                if derivatives and compiled is not None
                else self.energy(graph)
            )
            if derivatives and compiled is None:
                scatter_edges = data.get(
                    keys.EDGE_SCATTER_INDEX_KEY, data[keys.EDGE_INDEX_KEY]
                )
                scatter_batch = data.get(keys.SCATTER_BATCH_KEY, data[keys.BATCH_KEY])
                force, atomic, virial = self.readout(
                    result[keys.TOTAL_ENERGY_KEY],
                    vectors,
                    scatter_edges,
                    scatter_batch,
                    data[keys.EDGE_MASK_KEY],
                    data[keys.PTR_KEY].shape[0] - 1,
                    create_graph=self.training,
                    coordinate_correction=data.get(keys.COORDINATE_CORRECTION_KEY),
                )
                (
                    result[keys.FORCES_KEY],
                    result[keys.ATOMIC_VIRIAL_KEY],
                    result[keys.VIRIAL_KEY],
                ) = force, atomic, virial
            if derivatives:
                result[keys.FORCES_KEY] = result[keys.FORCES_KEY].to(original)
                result[keys.ATOMIC_VIRIAL_KEY] = result[keys.ATOMIC_VIRIAL_KEY].to(
                    original
                )
                result[keys.VIRIAL_KEY] = result[keys.VIRIAL_KEY].to(
                    self.output_energy_dtype
                )
            result[keys.ATOMIC_ENERGY_KEY] = result[keys.ATOMIC_ENERGY_KEY].to(original)
            result[keys.TOTAL_ENERGY_KEY] = result[keys.TOTAL_ENERGY_KEY].to(
                self.output_energy_dtype
            )
        return result
