r"""命名字段解析与共享标量网络接口。

_resolve_keys 解析模块声明的键映射。标量线性、连续 MLP、矩归一化激活和
深线性矩阵链由 scalar_network 的组合提供，参数与固定缩放采用各自明确的存储。
"""

from __future__ import annotations

import math
import re
from typing import Optional

import torch
import torch.nn as nn
from .scalar_network import ScaledScalarLinear, DeepLinearProduct, ShiftedSoftplus, ScalarLayerNorm


def _resolve_keys(
    key_mapping: Optional[dict[str, str]],
    default_keys: dict[str, str],
) -> dict[str, str]:
    """Resolve a `key_mapping` against layer default keys (00 §3.4).

    规则：`default_key -> mapped_key`；含除字母/数字/`.`/`_` 之外
    字符的 key 视为正则表达式（`re.sub` 语义，支持捕获替换）。未在
    `key_mapping` 中出现的 default key 保持原样。

    Args:
        key_mapping: 用户提供的映射（可为 None）。
        default_keys: 层的默认键集合（`{逻辑名: 规范默认键}`）。

    Returns:
        dict: 完整显式映射（逻辑名 → 实际使用 key）。
    """
    mapping = {} if key_mapping is None else dict(key_mapping)
    resolved: dict[str, str] = {}
    for logical_name, default_key in default_keys.items():
        mapped = default_key
        for pattern, replacement in mapping.items():
            if re.fullmatch(r"[A-Za-z0-9._]+", pattern):
                # 字面 key：精确匹配
                if default_key == pattern:
                    mapped = replacement
                    break
            else:
                # 正则：re.sub 语义
                mapped = re.sub(pattern, replacement, mapped)
        resolved[logical_name] = mapped
    return resolved


# ---------------------------------------------------------------------------
# 标量 MLP（NequIP ScalarMLPFunction 同构实现）
# ---------------------------------------------------------------------------


_NONLINEARITY_MAP = {
    None: nn.Identity,
    "identity": nn.Identity,
    "silu": nn.SiLU,
    "mish": nn.Mish,
    "gelu": nn.GELU,
    "ssp": ShiftedSoftplus,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "softplus": nn.Softplus,
}


class ScalarMLPFunction(nn.Module):
    r"""标量多层感知机模块（NequIP `ScalarMLPFunction` 同构实现）。

    各层使用共享 ScaledScalarLinear；固定来源系数通过转换迁移到持久 scale。
    无激活、无偏置的深线性分支采用共享 DeepLinearProduct，保留全部矩阵参数。

    权重初始化（`forward_weight_init`）按前向方差保持（NequIP 约定）：
    首层 gain=1，其余层在 nonlinearity 非 None 时 gain=√2，
    `alpha = gain / √(norm_dim)`；weight 按 init_mode 使用单位方差均匀或正态初始化，
    缩放作用于权重，末层激活取恒等。

    数学定义为

    $$
    \begin{gathered}
    h_0=x,\quad h_{k+1}=\phi_k(h_k(s_kW_k)+b_k),\qquad y=h_K
    \end{gathered}
    $$

    Args:
        input_dim: 输入维数。
        output_dim: 输出维数。
        hidden_layers_depth: 隐藏层数（0 = 单线性层）。
        hidden_layers_width: 隐藏层宽。
        nonlinearity: `identity`/`silu`/`mish`/`gelu`/`ssp`/`tanh`/
            `sigmoid`/`softplus`/None。
        bias: 是否含偏置。
        forward_weight_init: 前向（True）还是反向（False）方差保持。
        init_mode: `'uniform'` 或 `'normal'`。
        parametrization: None / `'spectral_norm'` / `'weight_norm'` /
            `'orthogonal'`。

    Attributes:
        dims: 各层维度列表 `[input, hidden..., output]`。
        num_layers: 线性层数。
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers_depth: int = 0,
        hidden_layers_width: Optional[int] = None,
        nonlinearity: Optional[str] = "silu",
        bias: bool = False,
        forward_weight_init: bool = True,
        init_mode: str = "uniform",
        parametrization: Optional[str] = None,
    ):
        super().__init__()
        self.bias = bias
        self.nonlinearity = nonlinearity
        self.init_mode = init_mode
        self.parametrization = parametrization

        # === process MLP dims ===
        if hidden_layers_depth != 0:
            assert hidden_layers_depth > 0 and hidden_layers_width > 0
        hidden_layers_dims = hidden_layers_depth * [hidden_layers_width]
        self.dims = [input_dim] + hidden_layers_dims + [output_dim]
        self.num_layers = len(self.dims) - 1
        assert self.num_layers >= 1

        # === handle nonlinearity ===
        if nonlinearity not in _NONLINEARITY_MAP:
            raise ValueError(
                f"Unknown nonlinearity '{nonlinearity}'. "
                f"Available options: {list(_NONLINEARITY_MAP.keys())}"
            )
        nonlinearity_cls = _NONLINEARITY_MAP[nonlinearity]
        self.is_nonlinear = False

        # === build the MLP + weight init ===
        mlp = nn.Sequential()
        for layer, (h_in, h_out) in enumerate(zip(self.dims, self.dims[1:])):
            if forward_weight_init:
                norm_dim = h_in
                gain = 1.0 if nonlinearity is None or (layer == 0) else math.sqrt(2)
            else:
                norm_dim = h_out
                gain = (
                    1.0
                    if nonlinearity is None or (layer == self.num_layers - 1)
                    else math.sqrt(2)
                )
            linear_layer = ScaledScalarLinear(
                in_features=h_in,
                out_features=h_out,
                scale=torch.tensor(gain / math.sqrt(norm_dim)),
                matrix_input=True,
                bias=bias,
                init_mode=init_mode,
            )
            if parametrization == "spectral_norm":
                nn.utils.parametrizations.spectral_norm(linear_layer, "weight", dim=1)
            elif parametrization == "weight_norm":
                nn.utils.parametrizations.weight_norm(linear_layer, "weight", dim=1)
            elif parametrization == "orthogonal":
                nn.utils.parametrizations.orthogonal(linear_layer, "weight")
            elif parametrization is not None:
                raise ValueError(
                    f"Unknown parametrization '{parametrization}'. "
                    "Available options: None, 'weight_norm', 'orthogonal', "
                    "'spectral_norm'"
                )
            mlp.append(linear_layer)

            if (layer != self.num_layers - 1) and (nonlinearity is not None):
                mlp.append(nonlinearity_cls())
                self.is_nonlinear = True

        self.mlp = (
            DeepLinearProduct(list(mlp))
            if not self.is_nonlinear and not bias and self.num_layers > 1
            else mlp
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""将标量多层感知机应用于输入字段 x。"""
        return self.mlp(x)


def radial_mlp(channels: list[int] | tuple[int, ...]) -> nn.Sequential:
    """构造共享 Linear、LayerNorm 与 SiLU 径向网络。

    Args:
        channels (typing.Sequence[int]): 包含输入和输出的正整数宽度。
            隐藏层使用逐元素仿射 LayerNorm 后接 SiLU，末层为线性。

    Returns:
        torch.nn.Sequential: 子模块采用稳定数字名称的标量网络，
            角动量权重展开由调用方声明。
    """
    if len(channels) < 2 or any(
        isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in channels
    ):
        raise ValueError("channels must contain at least two positive integer widths")
    layers = []
    for index, (source, target) in enumerate(zip(channels[:-1], channels[1:])):
        layers.append(nn.Linear(source, target, bias=True))
        if index < len(channels) - 2:
            layers.extend((ScalarLayerNorm(target), nn.SiLU()))
    return nn.Sequential(*layers)
