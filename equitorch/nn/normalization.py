r"""具有明确表示和类型域的字典特征减除归一化。

IrrepsScaleShift 对声明字段先减去平凡表示偏移，再按副本共享系数缩放，
完成全部字段验证和计算后统一写回字典。
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from ..data.keys import ATOM_TYPE_KEY
from ..irreps.o3 import Irreps
from ..irreps.blocks import IrrepsLayout
from ..core._indexing import gather_axis
from .readouts.scaling import scale_shift


class IrrepsScaleShift(nn.Module):
    r"""使用不变偏移与缩放表归一化扁平不可约特征。

    对声明字段计算 $y=(x-\mathrm{shift})/\mathrm{scale}$。偏移仅作用于 O(3)
    偶标量或 SO(3) 标量副本。缩放在各表示副本的全部分量间共享，
    scale_shared=True 时在字段全部副本间共享。

    数学定义为

    $$
    \begin{gathered}
    y_{iam}=\frac{x_{iam}-\mathbf1_{l_a=0,\ p_a\ne-1}b_{z_i,a}}{s_{z_i,a}}
    \end{gathered}
    $$

    字典接口

    - 必需读取 `shift_irreps` 与 `scale_irreps` 的键并集对应的输入字段。
    - 条件读取 `per_type=True` 时还必须读取 `type_key`，默认 `atom_types`。
    - 写入与输出 缩放字段写 `scale_prefix + key + scale_suffix`。仅平移字段写 `shift_prefix + key + shift_suffix`。同时平移与缩放的字段使用缩放输出名。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 直接采用表示字典的字段名及 `type_key`，输出名由前后缀构造。

    构造字典 `shift_irreps`、`scale_irreps`、`shifts`、`scales` 均按对应输入字段名索引。

    Args:
        shift_irreps: 待中心化字段名与扁平表示。
        scale_irreps: 待归一化字段名与扁平表示，同时出现在两个映射中的字段声明须一致。
        shift_prefix: 仅偏移字段的输出前缀。
        shift_suffix: 仅偏移字段的输出后缀。
        scale_prefix: 含缩放字段的输出前缀。
        scale_suffix: 含缩放字段的输出后缀。
        type_key: 包含整数类型索引的字典字段。
        per_type: 系数表是否按声明类型逐行保存。
        type_names: 唯一非空类型名，per_type=True 时必须提供。
        shifts: 按声明系数形状提供的初始偏移表。
        scales: 按声明系数形状提供的初始缩放表。
        shifts_trainable: 偏移是否注册为可训练参数。
        scales_trainable: 缩放是否注册为可训练参数。
        scale_shared: 字段全部副本是否共享一个缩放。
        out_dtype: 浮点计算精度，默认 float64。

    Attributes:
        input_layouts: 各非空输入字段的公开扁平布局计划。
        shift_shapes: 按输入字段索引的偏移表存储形状。
        scale_shapes: 按输入字段索引的缩放表存储形状。

    Shape: 形状
        特征字段为 (N,dim_irreps)，类型索引为 (N,) 或 (N,1)，输出保留特征
        形状并采用 out_dtype。全部结果计算完成后统一更新字典。
    """

    def __init__(
        self,
        shift_irreps: Optional[dict[str, Irreps]] = None,
        scale_irreps: Optional[dict[str, Irreps]] = None,
        shift_prefix: str = "",
        shift_suffix: str = "",
        scale_prefix: str = "",
        scale_suffix: str = "",
        type_key: str = ATOM_TYPE_KEY,
        per_type: bool = True,
        type_names: Optional[Sequence[str]] = None,
        shifts: Optional[dict[str, torch.Tensor]] = None,
        scales: Optional[dict[str, torch.Tensor]] = None,
        shifts_trainable: bool = False,
        scales_trainable: bool = False,
        scale_shared: bool = False,
        out_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.shift_irreps = {k: Irreps(v) for k, v in (shift_irreps or {}).items()}
        self.scale_irreps = {k: Irreps(v) for k, v in (scale_irreps or {}).items()}
        if not (self.shift_irreps or self.scale_irreps):
            raise ValueError("IrrepsScaleShift: 至少需要 shift_irreps 或 scale_irreps")
        for name, flag in (
            ("per_type", per_type),
            ("scale_shared", scale_shared),
            ("shifts_trainable", shifts_trainable),
            ("scales_trainable", scales_trainable),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"{name} must be bool")
        self.type_names = tuple(type_names) if type_names is not None else ()
        if (
            (per_type and not self.type_names)
            or any(not isinstance(name, str) or not name for name in self.type_names)
            or len(set(self.type_names)) != len(self.type_names)
        ):
            raise ValueError(
                "Per-type normalization requires declared unique type names"
            )
        self.input_layouts = {}
        for declarations in (self.shift_irreps, self.scale_irreps):
            for key, ir in declarations.items():
                if key in self.input_layouts and self.input_layouts[key].irreps != ir:
                    raise ValueError(
                        "Shift/scale representations for the same field must agree"
                    )
                self.input_layouts[key] = IrrepsLayout(ir)
                if self.input_layouts[key].dim == 0:
                    raise ValueError(
                        "Normalization fields require nonempty representations"
                    )
        self.shift_shapes, self.scale_shapes = {}, {}
        self.shift_prefix = shift_prefix
        self.shift_suffix = shift_suffix
        self.scale_prefix = scale_prefix
        self.scale_suffix = scale_suffix
        self.type_key = type_key
        self.per_type = per_type
        self.scale_shared = scale_shared
        self.out_dtype = out_dtype if out_dtype is not None else torch.float64
        if (
            not isinstance(self.out_dtype, torch.dtype)
            or not self.out_dtype.is_floating_point
        ):
            raise ValueError("Normalization output dtype must be floating")

        # === shifts（仅对 0e/0 块生效；形状 = 0e/0 总 mul）===
        self.shifts_trainable = shifts_trainable
        self._shift_blocks: dict[str, list[tuple[int, int, int, int]]] = {}
        self._shift_mul: dict[str, int] = {}
        for key, ir in self.shift_irreps.items():
            blocks = []
            mt = 0
            for block in self.input_layouts[key].blocks:
                mul, ir_b = block.multiplicity, block.irrep
                if ir_b.l == 0 and (ir_b.p is None or ir_b.p == 1):
                    blocks.append((block.start, block.stop, mt, mt + mul))
                    mt += mul
            if mt == 0:
                raise ValueError(
                    f"IrrepsScaleShift: shift 仅对 0e/0 生效，但 {key}={ir} 无 0e/0 块"
                )
            self._shift_blocks[key] = blocks
            self._shift_mul[key] = mt
            shape = (
                (self.num_types, mt)
                if per_type and mt > 1
                else ((self.num_types,) if per_type else ((mt,) if mt > 1 else (1,)))
            )
            v = (shifts or {}).get(key)
            if v is None:
                v = torch.zeros(shape, dtype=self.out_dtype)
            v = torch.as_tensor(v, dtype=self.out_dtype).reshape(shape)
            self.shift_shapes[key] = shape
            p = nn.Parameter(v) if shifts_trainable else None
            if p is not None:
                # 2026-08-14 修复：可训练参数必须经 register_parameter
                # 注册（普通 dict 不入 _parameters → 不进 state_dict/
                # 优化器/.to(device)，L4 探针 pertype_ss 配置暴露）
                self.register_parameter(f"_shift_{key}", p)
            else:
                self.register_buffer(f"_shift_{key}", v)

        # === scales（逐 mul；形状 = 总 mul，或 scale_shared 跨 irreps 共享）===
        self.scales_trainable = scales_trainable
        self._scale_mul: dict[str, int] = {}
        self._scale_blocks: dict[str, list[tuple[int, int, int, int, int, int]]] = {}
        for key, ir in self.scale_irreps.items():
            num_mul = sum(mul for mul, _ in ir)
            self._scale_mul[key] = num_mul
            self._scale_blocks[key] = [
                (
                    block.start,
                    block.stop,
                    block.copy_start,
                    block.copy_stop,
                    block.multiplicity,
                    block.irrep.dim,
                )
                for block in self.input_layouts[key].blocks
            ]
            if scale_shared:
                shape = (self.num_types,) if per_type else (1,)
            else:
                shape = (
                    (self.num_types, num_mul)
                    if per_type and num_mul > 1
                    else (
                        (self.num_types,)
                        if per_type
                        else ((num_mul,) if num_mul > 1 else (1,))
                    )
                )
            v = (scales or {}).get(key)
            if v is None:
                v = torch.ones(shape, dtype=self.out_dtype)
            v = torch.as_tensor(v, dtype=self.out_dtype).reshape(shape)
            self.scale_shapes[key] = shape
            p = nn.Parameter(v) if scales_trainable else None
            if p is not None:
                # 2026-08-14 修复：同 shifts（register_parameter 注册，
                # 普通 dict 不入 _parameters）
                self.register_parameter(f"_scale_{key}", p)
            else:
                self.register_buffer(f"_scale_{key}", v)

    @property
    def num_types(self) -> int:
        r"""类型数（type_names 长度）。"""
        return len(self.type_names)

    def _shift_for(self, key: str, types: torch.Tensor) -> torch.Tensor:
        """取 key 的逐节点 shift（(N, dim) 或 (N,)，标量广播）。"""
        v = getattr(self, f"_shift_{key}")
        width = self._shift_mul[key]
        if self.per_type:
            return gather_axis(v.reshape(self.num_types, width), types, dim=0)
        return v.reshape(1, width)

    def _scale_for(self, key: str, types: torch.Tensor) -> torch.Tensor:
        """取 key 的逐节点 scale（(N, num_irreps) 或 (N,) 或标量）。"""
        v = getattr(self, f"_scale_{key}")
        width = 1 if self.scale_shared else self._scale_mul[key]
        if self.per_type:
            return gather_axis(v.reshape(self.num_types, width), types, dim=0)
        return v.reshape(1, width)

    def forward(self, data: dict) -> dict:
        r"""验证字段后按声明系数减除，并统一写回结果。

        Args:
            data (dict[str, torch.Tensor]): 包含所有声明 (N,D) 特征，逐类型模式还须有
                type_key 指定的 (N,) 或 (N,1) 整数索引。

        Returns:
            dict[str, torch.Tensor]: 输入字典本身，新增或覆盖声明的输出键。
        """
        dtype = self.out_dtype
        types = data.get(self.type_key) if self.per_type else None
        if self.per_type and types is None:
            raise ValueError(
                f"IrrepsScaleShift: per_type=True 需要 '{self.type_key}' 在 data 中"
            )
        if self.per_type:
            if types.ndim not in (1, 2) or (types.ndim == 2 and types.shape[1] != 1):
                raise ValueError("Per-type indices require (N,) or (N,1) storage")
            types = types.reshape(-1)
        for key, layout in self.input_layouts.items():
            x = data[key]
            layout.validate(x, name=key)
            if x.ndim != 2 or not x.is_floating_point():
                raise ValueError(
                    "Normalization features require declared floating (N,D) storage"
                )
            if self.per_type and (
                types.shape != (x.shape[0],)
                or types.dtype not in (torch.int32, torch.int64)
                or types.device != x.device
            ):
                raise ValueError(
                    "Per-type indices must match the declared feature rows/device"
                )
        if self.per_type:
            torch._assert_async(
                ((types >= 0) & (types < self.num_types)).all(),
                "Normalization type id outside declared domain",
            )
        outputs = {}

        # 1. 平移（相减，仅 0e/0 块），暂存
        shifted: dict[str, torch.Tensor] = {}
        for key in self.shift_irreps:
            x = data[key].to(dtype)
            s = self._shift_for(key, types)  # (N, mul0) / (N,) / (mul0,) / 标量
            xc = x.clone()
            for start, stop, first_copy, last_copy in self._shift_blocks[key]:
                sv = s[..., first_copy:last_copy]
                xc[..., start:stop] = scale_shift(
                    x[..., start:stop], shift=sv, operation="normalize"
                )
            shifted[key] = xc

        # 2. 缩放（相除，逐 mul 或共享）：输出 scale 前后缀（忽略平移前后缀）
        for key in self.scale_irreps:
            x = shifted.get(key, data[key].to(dtype))
            sc = self._scale_for(key, types)
            if self.scale_shared:
                # Per-type lookup already returns (N,1). Adding another
                # axis broadcasts (N,D) into (N,N,D).
                y = scale_shift(
                    x,
                    scale=sc,
                    operation="normalize",
                )
            else:
                y = x.clone()
                for start, stop, first_copy, last_copy, mul, d in self._scale_blocks[key]:
                    sv = sc[..., first_copy:last_copy]
                    xb = x[..., start:stop].reshape(*x.shape[:-1], d, mul)
                    y[..., start:stop] = scale_shift(
                        xb, scale=sv.unsqueeze(-2), operation="normalize"
                    ).reshape(*x.shape[:-1], mul * d)
            outputs[f"{self.scale_prefix}{key}{self.scale_suffix}"] = y

        # 3. 只平移的 key：输出 shift 前后缀
        for key in self.shift_irreps:
            if key not in self.scale_irreps:
                outputs[f"{self.shift_prefix}{key}{self.shift_suffix}"] = shifted[key]
        data.update(outputs)
        return data

    def extra_repr(self) -> str:
        r"""返回缩放与偏移模块摘要。"""
        return (
            f"shift={list(self.shift_irreps)} scale={list(self.scale_irreps)}"
            f" | per_type={self.per_type}"
        )
