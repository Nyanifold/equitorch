"""Fairchem eSCN 的显式图、球面消息与采样读出。"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import nn

from ...core._indexing import gather_axis
from ...core.grid import GridProjection
from ...core.scatter import ScatterSum
from ...core.o2.gate import SO2RealGate
from ...core.o2.linear import SO2Linear
from ...core.o2_o3 import SO2AlignedToSO3, SO3ToSO2Aligned
from ...core.spherical_grid import ToSphericalGrid
from ...core.spherical_harmonics import SphericalHarmonics
from ...core.wigner_d import WignerD
from ...data.species import validate_atomic_numbers
from ...irreps import ChanneledIrreps, Irreps, SphericalLayout
from ...processing import edge_displacements
from ..execution import checkpoint_call
from ..geometry import EdgeFrame
from ..radial import GaussianSmearing


class _DistanceBasis(nn.Module):
    def __init__(self, kind, cutoff, size, width):
        super().__init__()
        self.kind = kind
        if kind == "silu":
            self.linear = nn.Linear(2, size)
        elif kind in ("sigmoid", "linearsigmoid") and size >= 2:
            offset = torch.linspace(0, cutoff, size)
            self.register_buffer("offset", offset)
            self.coeff = (width / (offset[1] - offset[0])).item()
        else:
            raise ValueError("Unknown eSCN distance basis or invalid basis size")

    def forward(self, distance):
        distance = distance.unsqueeze(-1)
        if self.kind == "silu":
            return torch.nn.functional.silu(
                self.linear(torch.cat((distance, torch.ones_like(distance)), dim=-1))
            )
        scaled = self.coeff * (distance - self.offset)
        result = torch.sigmoid(scaled)
        return result + 0.001 * scaled if self.kind == "linearsigmoid" else result


def _sphere_points(count):
    i = torch.arange(count).view(-1, 1)
    azimuth = 2 * math.pi * i / ((1 + 5**0.5) / 2)
    polar = torch.acos(1 - 2 * (i + 0.5) / count)
    points = torch.cat(
        (azimuth.cos() * polar.sin(), azimuth.sin() * polar.sin(), polar.cos()), dim=1
    )
    separation = points[:, None] - points[None, :]
    density = torch.exp(-separation.square().sum(-1) / (0.5 * 0.3)).sum(-1)
    weight = density.reciprocal()
    return points * (count * weight / weight.sum())[:, None]


def _projection(degree, frequency, resolution):
    lat = 2 * (degree + 1)
    lon = 2 * (frequency + (degree == frequency)) + 1
    return ToSphericalGrid(
        Irreps(degree),
        mmax=frequency,
        grid="equiangular",
        grid_precision=(lat, lon) if resolution is None else (resolution, resolution),
        normalization="integral",
        projection_scale="e3nn",
        rescale_truncated=False,
    )


class _ResolutionGrids(nn.Module):
    def __init__(self, full, local, degrees, orders, resolution):
        super().__init__()
        self.num_resolutions = len(degrees)
        self.full_widths = [(degree + 1) ** 2 for degree in degrees]
        self.local_widths = [
            sum(2 * min(degree, order) + 1 for degree in range(limit + 1))
            for limit, order in zip(degrees, orders, strict=True)
        ]
        full_permutation = [
            full.components.index(c) for c in full.resolution_components
        ]
        local_permutation = [
            local.components.index(c) for c in local.resolution_components
        ]
        for name, permutation in (
            ("full", full_permutation),
            ("local", local_permutation),
        ):
            indices = torch.tensor(permutation, dtype=torch.long)
            self.register_buffer(name + "_to_resolution", indices, persistent=False)
            self.register_buffer(
                name + "_to_canonical", indices.argsort(), persistent=False
            )
        full_grid = _projection(full.lmax, full.lmax, resolution)
        self.node = nn.ModuleList(
            GridProjection(
                full_grid.to_grid_mat[:, :width],
                full_grid.from_grid_mat[:width],
                grid_shape=full_grid.grid_shape,
            )
            for width in self.full_widths
        )
        self.edge = nn.ModuleList()
        for degree, order in zip(degrees, orders, strict=True):
            grid = _projection(degree, order, resolution)
            synthesis, analysis = grid.to_grid_mat, grid.from_grid_mat
            if self.num_resolutions == 1:
                # 单分辨率直接消费规范频率顺序，置换吸收在固定矩阵中。
                synthesis = synthesis[:, self.local_to_canonical]
                analysis = analysis[self.local_to_canonical]
            self.edge.append(
                GridProjection(synthesis, analysis, grid_shape=grid.grid_shape)
            )

    def edge_activation(self, value):
        if self.num_resolutions == 1:
            grid = self.edge[0]
            return grid.from_grid(torch.nn.functional.silu(grid.to_grid(value)))
        chunks = gather_axis(value, self.local_to_resolution, dim=-2).split(
            self.local_widths, dim=-2
        )
        output = torch.cat(
            [
                grid.from_grid(torch.nn.functional.silu(grid.to_grid(part)))
                for grid, part in zip(self.edge, chunks, strict=True)
            ],
            dim=-2,
        )
        return gather_axis(output, self.local_to_canonical, dim=-2)

    def full_chunks(self, value):
        if self.num_resolutions == 1:
            return (value,)
        return gather_axis(value, self.full_to_resolution, dim=-2).split(
            self.full_widths, dim=-2
        )

    def node_synthesis(self, value):
        if self.num_resolutions == 1:
            return self.node[0].to_grid(value)
        return torch.cat(
            [
                grid.to_grid(part)
                for grid, part in zip(self.node, self.full_chunks(value), strict=True)
            ],
            dim=-1,
        )

    def node_analysis(self, value):
        if self.num_resolutions == 1:
            return self.node[0].from_grid(value)
        chunks = value.chunk(self.num_resolutions, dim=-1)
        output = torch.cat(
            [
                grid.from_grid(part)
                for grid, part in zip(self.node, chunks, strict=True)
            ],
            dim=-2,
        )
        return gather_axis(output, self.full_to_canonical, dim=-2)


class _FrequencyMessage(nn.Module):
    """保留实、虚两条独立径向瓶颈及其参数坐标。"""

    def __init__(self, m, multiplicity, channels, hidden, edge_channels):
        super().__init__()
        self.m = m
        parts = 2 if m > 0 else 1
        width = multiplicity * channels
        value = ChanneledIrreps([(multiplicity, m)], channels, "SO2")
        middle = ChanneledIrreps([(1, m)], hidden, "SO2")
        self.encoders = nn.ModuleList(
            SO2Linear(value, middle, bias=False, mixing="real") for _ in range(parts)
        )
        self.decoders = nn.ModuleList(
            SO2Linear(middle, value, bias=False, mixing="real") for _ in range(parts)
        )
        self.gate = SO2RealGate(None, middle)
        self.radial = nn.Linear(edge_channels, parts * hidden)
        for encoder, decoder in zip(self.encoders, self.decoders, strict=True):
            nn.init.uniform_(encoder.weights, -(width**-0.5), width**-0.5)
            nn.init.uniform_(decoder.weights, -(hidden**-0.5), hidden**-0.5)

    def forward(self, value, edge):
        gates = torch.nn.functional.silu(self.radial(edge))
        pieces = [
            decoder(self.gate(encoder(value), gate.unsqueeze(-2)))
            for encoder, decoder, gate in zip(
                self.encoders,
                self.decoders,
                gates.unflatten(-1, (len(self.encoders), -1)).unbind(-2),
                strict=True,
            )
        ]
        if self.m == 0:
            return pieces[0]
        real, imaginary = pieces
        re, im = real.chunk(2, dim=-2)
        cross_re, cross_im = imaginary.chunk(2, dim=-2)
        return torch.cat((re - cross_im, im + cross_re), dim=-2)


class _EndpointMessage(nn.Module):
    def __init__(self, layout, channels, hidden, edge_channels):
        super().__init__()
        self.sizes = layout.order_sizes
        self.frequencies = nn.ModuleList(
            _FrequencyMessage(m, copies, channels, hidden, edge_channels)
            for m, copies in enumerate(layout.order_multiplicities)
        )

    def forward(self, value, edge):
        return torch.cat(
            [
                layer(part, edge)
                for layer, part in zip(
                    self.frequencies, value.split(self.sizes, dim=-2), strict=True
                )
            ],
            dim=-2,
        )


class _Layer(nn.Module):
    def __init__(
        self,
        layout,
        channels,
        hidden,
        edge_channels,
        num_basis,
        num_elements,
        resolutions,
    ):
        super().__init__()
        self.distance_linear = nn.Linear(num_basis, edge_channels)
        self.source_embedding = nn.Embedding(num_elements, edge_channels)
        self.target_embedding = nn.Embedding(num_elements, edge_channels)
        for embedding in (self.source_embedding, self.target_embedding):
            nn.init.uniform_(embedding.weight, -0.001, 0.001)
        self.edge_linear = nn.Linear(edge_channels, edge_channels)
        self.source = _EndpointMessage(layout, channels, hidden, edge_channels)
        self.target = _EndpointMessage(layout, channels, hidden, edge_channels)
        width = channels * resolutions
        self.sphere_mlp = nn.Sequential(
            nn.Linear(2 * width, width, bias=False),
            nn.SiLU(),
            nn.Linear(width, width, bias=False),
            nn.SiLU(),
            nn.Linear(width, width, bias=False),
        )
        self.scatter = ScatterSum()

    def forward(
        self, nodes, index, atomic, radial, rotation, inverse, align, recover, grids
    ):
        src, dst = index.unbind(0)
        endpoints = torch.cat(
            (gather_axis(nodes, src, dim=0), gather_axis(nodes, dst, dim=0)), dim=-1
        )
        source, target = align(endpoints, rotation).chunk(2, dim=-1)
        edge = self.distance_linear(radial)
        edge = (
            self.source_embedding(atomic[src])
            + self.target_embedding(atomic[dst])
            + edge
        )
        edge = torch.nn.functional.silu(
            self.edge_linear(torch.nn.functional.silu(edge))
        )
        local = grids.edge_activation(
            self.source(source, edge) + self.target(target, edge)
        )
        message = self.scatter(recover(local, inverse), dst, num_nodes=nodes.shape[0])
        node_samples = torch.cat(
            (grids.node_synthesis(nodes), grids.node_synthesis(message)), dim=-1
        )
        return grids.node_analysis(self.sphere_mlp(node_samples))


class ESCNBackbone(nn.Module):
    r"""在显式图上执行 eSCN 球面节点更新并采样各分辨率的球面函数。

    Args:
        num_layers: 消息块数。首块替换原状态，其余块执行残差相加。
        lmax_list: 各分辨率的最高角动量。
        mmax_list: 各分辨率保留的最高局部频率。
        sphere_channels: 每个分辨率的独立球面通道数。
        hidden_channels: 各频率的径向门控瓶颈宽度。
        edge_channels: 边标量特征宽度。
        max_num_elements: 元素嵌入表的行数。
        cutoff: 定义径向基末端及宽度。
        distance_function: gaussian、sigmoid、linearsigmoid 或 silu。
        basis_width_scalar: 径向基宽度系数。
        distance_resolution: 径向基中心的名义间距。
        num_sphere_samples: 读出的固定球面采样点数。
        resolution: 覆盖内部等角网格的纬线及经线采样数。
        activation_checkpoint: 是否在训练有梯度时重计算消息块。

    Note:
        消费 `atomic_numbers`、`edge_index`，可直接消费 `edge_vectors` 和
        `edge_lengths`。缺少边向量时读取 `pos` 和可选 `edge_cell_shift`。
        显式图第一行为发送端。规范边向量取接收端减发送端，随后用来源方向求边架。
        返回球面系数、球面采样值和采样点。
    """

    def __init__(
        self,
        *,
        num_layers: int = 8,
        lmax_list: Sequence[int] = (6,),
        mmax_list: Sequence[int] = (2,),
        sphere_channels: int = 128,
        hidden_channels: int = 256,
        edge_channels: int = 128,
        max_num_elements: int = 90,
        cutoff: float = 8.0,
        distance_function: str = "gaussian",
        basis_width_scalar: float = 1.0,
        distance_resolution: float = 0.02,
        num_sphere_samples: int = 128,
        resolution: int | None = None,
        activation_checkpoint: bool = False,
    ):
        super().__init__()
        self.lmax_list, self.mmax_list = tuple(lmax_list), tuple(mmax_list)
        full = SphericalLayout.from_resolutions(
            self.lmax_list, self.lmax_list, order="l_major"
        )
        local = SphericalLayout.from_resolutions(self.lmax_list, self.mmax_list)
        if any(
            type(value) is not int or value < 1
            for value in (
                num_layers,
                sphere_channels,
                hidden_channels,
                edge_channels,
                max_num_elements,
                num_sphere_samples,
            )
        ):
            raise ValueError(
                "eSCN widths, sample count and layer count must be positive"
            )
        if cutoff <= 0 or distance_resolution <= 0:
            raise ValueError("eSCN cutoff and distance resolution must be positive")
        self.sphere_channels, self.hidden_channels, self.edge_channels = (
            sphere_channels,
            hidden_channels,
            edge_channels,
        )
        self.cutoff, self.distance_function = cutoff, distance_function
        self.basis_width_scalar, self.distance_resolution = (
            basis_width_scalar,
            distance_resolution,
        )
        self.num_sphere_samples, self.resolution = num_sphere_samples, resolution
        self.activation_checkpoint = bool(activation_checkpoint)
        self.full_layout, self.local_layout = full, local
        self.sphere_channels_all = len(self.lmax_list) * sphere_channels
        self.sphere_embedding = nn.Embedding(max_num_elements, self.sphere_channels_all)
        num_basis = int(cutoff / distance_resolution)
        if num_basis < (1 if distance_function == "silu" else 2):
            raise ValueError("eSCN distance basis has too few centers")
        self.distance_expansion = (
            GaussianSmearing(0.0, cutoff, num_basis, basis_width_scalar)
            if distance_function == "gaussian"
            else _DistanceBasis(
                distance_function, cutoff, num_basis, basis_width_scalar
            )
        )
        self.grids = _ResolutionGrids(
            full, local, self.lmax_list, self.mmax_list, resolution
        )
        self.frame = EdgeFrame(
            full.source_irreps,
            local.mmax,
            reference="sampled_cartesian",
            gradient_mode="detached",
            global_basis="cyclic",
            inverse_rescale=False,
            matrix_format="packed",
        )
        self.wigner = WignerD(lmax=full.lmax, irreps=full.source_irreps)
        self.align = SO3ToSO2Aligned(
            ChanneledIrreps(full.source_irreps, 2 * sphere_channels),
            local.mmax,
            matrix_format="packed",
            coefficient_layout=local,
        )
        self.recover = SO2AlignedToSO3(
            ChanneledIrreps(full.source_irreps, sphere_channels),
            local.mmax,
            matrix_format="packed",
            coefficient_layout=local,
        )
        self.layers = nn.ModuleList(
            _Layer(
                local,
                sphere_channels,
                hidden_channels,
                edge_channels,
                num_basis,
                max_num_elements,
                len(self.lmax_list),
            )
            for _ in range(num_layers)
        )
        points = _sphere_points(num_sphere_samples)
        self.sphere_points = nn.Parameter(points, requires_grad=False)
        # 读出按 e3nn 的原版循环实基求值。
        harmonics = SphericalHarmonics(
            full.lmax, normalization="integral", normalize_input=False
        )
        coefficients = harmonics(points[:, (2, 0, 1)])
        self.sphharm_weights = nn.Parameter(
            torch.cat(
                [coefficients[:, :width] for width in self.grids.full_widths], dim=-1
            ),
            requires_grad=False,
        )

    def forward(self, data):
        r"""从准备图返回规范节点系数和 `(N,P,C_total)` 球面采样值。"""
        index = data["edge_index"]
        atomic = validate_atomic_numbers(
            data["atomic_numbers"], num_embeddings=self.sphere_embedding.num_embeddings
        )
        vectors = data.get("edge_vectors")
        if vectors is None:
            shifts = data.get("edge_cell_shift")
            unit_shifts = data.get("unit_shifts") if shifts is None else None
            vectors = edge_displacements(
                data["pos"],
                index,
                cartesian_shifts=shifts,
                unit_shifts=unit_shifts,
                cell=data.get("cell") if unit_shifts is not None else None,
                batch=data.get("batch") if unit_shifts is not None else None,
            )
        lengths = data.get("edge_lengths")
        distance = vectors.norm(dim=-1) if lengths is None else lengths.reshape(-1)
        rotation, inverse = self.frame(-vectors, self.wigner)
        radial = self.distance_expansion(distance)
        scalar = self.sphere_embedding(atomic).unflatten(-1, (-1, self.sphere_channels))
        nodes = torch.cat(
            (
                scalar,
                scalar.new_zeros(
                    scalar.shape[0],
                    self.full_layout.dim - scalar.shape[1],
                    self.sphere_channels,
                ),
            ),
            dim=1,
        )
        for index_layer, layer in enumerate(self.layers):
            args = (
                nodes,
                index,
                atomic,
                radial,
                rotation,
                inverse,
                self.align,
                self.recover,
                self.grids,
            )
            update = (
                checkpoint_call(layer, *args)
                if self.activation_checkpoint
                and self.training
                and torch.is_grad_enabled()
                else layer(*args)
            )
            nodes = nodes + update if index_layer else update
        chunks = self.grids.full_chunks(nodes)
        weights = self.sphharm_weights.split(self.grids.full_widths, dim=-1)
        sampled = torch.cat(
            [
                torch.einsum("pd,ndc->npc", weight, part)
                for weight, part in zip(weights, chunks, strict=True)
            ],
            dim=-1,
        )
        return {
            "node_embedding": nodes,
            "sphere_values": sampled,
            "sphere_points": self.sphere_points,
        }


class _PointHead(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, 1, bias=False),
        )


class ESCNEnergyHead(_PointHead):
    r"""从每原子球面采样值预测系统能量。

    Args:
        channels: 采样值通道宽度。
        reduce: sum 对原子求和后乘 0.001，mean 对原子取均值。
    """

    def __init__(self, channels: int, reduce: str = "sum"):
        super().__init__(channels)
        if reduce not in ("sum", "mean"):
            raise ValueError("eSCN energy reduction requires sum or mean")
        self.reduce = reduce
        self.scatter = ScatterSum()

    def forward(self, data, embedding):
        r"""读取 `batch`、`natoms`、`sphere_values`，返回 `energy`。"""
        atom = self.point_mlp(embedding["sphere_values"]).mean(dim=1).squeeze(-1)
        counts = data["natoms"]
        energy = self.scatter(atom, data["batch"], num_nodes=counts.shape[0])
        return {"energy": energy * 0.001 if self.reduce == "sum" else energy / counts}


class ESCNForceHead(_PointHead):
    r"""用采样方向加权球面读出，直接预测每个原子的三维力。

    Args:
        channels: 采样值通道宽度。
    """

    def forward(self, data, embedding):
        r"""读取 `sphere_values` 与 `sphere_points`，返回 `forces`。"""
        samples = self.point_mlp(embedding["sphere_values"])
        return {"forces": (samples * embedding["sphere_points"]).mean(dim=1)}


class ESCN(nn.Module):
    r"""经典 eSCN 整网，使用一份共享球面主干。

    Args:
        backbone: 显式图 eSCN 主干。
        regress_forces: 是否启用直接力头。
    """

    def __init__(self, backbone: ESCNBackbone, *, regress_forces: bool = True):
        super().__init__()
        self.backbone = backbone
        self.energy_head = ESCNEnergyHead(backbone.sphere_channels_all)
        self.force_head = (
            ESCNForceHead(backbone.sphere_channels_all) if regress_forces else None
        )

    def forward(self, data):
        r"""返回系统能量及配置启用时的直接力。"""
        embedding = self.backbone(data)
        output = self.energy_head(data, embedding)
        if self.force_head is not None:
            output.update(self.force_head(data, embedding))
        return output


class ESCNHydra(nn.Module):
    r"""复用一个 eSCN 主干的命名头组合。

    Args:
        backbone: 显式图 eSCN 主干。
        heads: 名称到能量头或力头的映射。
        pass_through_head_outputs: 将各头的字段直接写入输出字典。
    """

    def __init__(
        self,
        backbone: ESCNBackbone,
        heads: Mapping[str, nn.Module],
        *,
        pass_through_head_outputs: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.output_heads = nn.ModuleDict(heads)
        self.pass_through_head_outputs = bool(pass_through_head_outputs)

    def forward(self, data):
        r"""执行共享主干，再根据命名头协议组织输出。"""
        embedding = self.backbone(data)
        output = {}
        for name, head in self.output_heads.items():
            fields = head(data, embedding)
            if self.pass_through_head_outputs:
                output.update(fields)
            else:
                output[name] = fields
        return output
