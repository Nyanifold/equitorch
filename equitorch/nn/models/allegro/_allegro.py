r"""Allegro 的边张量轨迹、中心环境与累积标量链。

来源为 allegro/nn/_allegro.py。逐层表示按可达性和末端依赖裁剪，环境
使用固定球谐基、当前标量权重与中心聚合，Contracter连接边/节点两条张量输入。
"""

from __future__ import annotations

import functools
from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn

from ....data.keys import (
    ATOM_TYPE_KEY,
    EDGE_ATTRS_KEY,
    EDGE_EMBEDDING_KEY,
    EDGE_FEATURES_KEY,
    EDGE_INDEX_KEY,
    NODE_FEATURES_KEY,
    POSITIONS_KEY,
)
from ....irreps.o3 import Irrep, Irreps
from ....core.scatter import ScatterSum
from ....irreps.tensor_product import cg_couplings
from ...mlp import ScalarMLPFunction, _resolve_keys
from ..nequip.interaction_block import tp_path_exists
from ..nequip.norm import AvgNumNeighborsNorm
from .channels import MakeWeightedChannels
from .contracter import Contracter
from .edgewise import _num_nodes


class Allegro_Module(nn.Module):
    r"""用中心环境耦合边张量，并累积各层偶标量特征。

    $$
     \begin{aligned}
     A_i^{(k)}&=\bar N_i^{-1/2}\sum_{e:center(e)=i}
              \operatorname{Weight}(Y_e,w_e^{(k)}),\\
     X_e^{(k+1)}&=\operatorname{Contracter}(X_e^{(k)},A_{center(e)}^{(k)}),\\
     (s^{(k+1)},w^{(k+1)})&=\operatorname{Latent}_k
             ([s^{(0)},\ldots,s^{(k)},X_{0e}^{(k+1)}]).
     \end{aligned}
    $$

    末层latent仅输出新标量。首层投影使用传入latent工厂的默认构造，
    各迭代latent使用latent_kwargs。实际张量路径按正向可达性和末层依赖裁剪。

    字典接口

    - 读取张量基、初始张量、两体标量和edge_index，默认为edge_attrs/edge_features/edge_embedding。
    - pos或atom_types声明N；逐类型归一化读取atom_types，可读取适用的feature_norm_factor。
    - 写scalar_out_field，默认edge_features，以及node_features_allegro_env和所需feature_norm_factor。
    - 原位更新工作字典，字段参数和临时名经key_mapping解析，构造时irreps_in声明三种特征输入。

    Args:
        num_layers (int): 交互次数K，至少1。
        num_scalar_features (int): 各层新增偶标量宽度S。
        num_tensor_features (int): 张量轨迹独立通道数C。
        tensor_track_allowed_irreps (Irreps | str | typing.Sequence): 中间允许基础表示集合，每块multiplicity为1。
        avg_num_neighbors (float | dict): 必需的正全局或逐类型平均邻居统计。
        type_names (typing.Sequence[str] | None): 逐类型归一化的模型类型顺序。
        tp_path_channel_coupling (bool): True保存(C,P)路径参数，False通道共享(P,)参数。
        weight_individual_irreps (bool): 环境权重是否逐基础副本独立。
        latent (typing.Callable): 标量网络工厂，默认ScalarMLPFunction。
        latent_kwargs (dict): 迭代latent的构造参数。
        tensor_basis_in_field (str): 基础球谐字段。
        tensor_features_in_field (str): 初始边张量字段。
        scalar_in_field (str): 两体不变标量字段。
        scalar_out_field (str): 累积偶标量输出字段。
        irreps_in (dict): 以实际三种特征字段名声明输入表示。
        key_mapping (dict | None): 实际读写字段映射。

    Shape:
        基(E,D_sh)、张量(E,D_sh,C)、标量(E,S_in)和边表(2,E)生成
        scalar_out(E,S*(K+1))。环境中间值为(N,D_sh*C)，各层张量输出为
        (E,D_k,C)，实际D_k由tps[k].irreps_out决定。

    Note:
        环境基每块一个副本且首块为0e，标量提取仅消费输出首个0e块。
        首层及末层状态计入最终拼接，环境和边读出均以edge_index[0]为中心。
    """

    def __init__(
        self,
        # required hyperparameters:
        num_layers: int,
        num_scalar_features: int,
        num_tensor_features: int,
        tensor_track_allowed_irreps: Irreps,
        # optional hyperparameters:
        avg_num_neighbors: Union[float, Dict[str, float]] = None,
        type_names: Sequence[str] = None,
        tp_path_channel_coupling: bool = True,
        weight_individual_irreps: bool = True,
        # MLP parameters:
        latent=ScalarMLPFunction,
        latent_kwargs={},
        # bookkeeping:
        tensor_basis_in_field: Optional[str] = EDGE_ATTRS_KEY,
        tensor_features_in_field: Optional[str] = EDGE_FEATURES_KEY,
        scalar_in_field: Optional[str] = EDGE_EMBEDDING_KEY,
        scalar_out_field: Optional[str] = EDGE_FEATURES_KEY,
        irreps_in=None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        SCALAR = Irrep(0, 1)  # define for convenience

        # === early sanity checks ===
        assert num_layers >= 1  # zero layers is "two body" fallback, unsupported

        # === save parameters ===
        self.num_layers = num_layers
        self.num_scalar_features = num_scalar_features
        self.num_tensor_features = num_tensor_features
        self.tensor_track_allowed_irreps = Irreps(tensor_track_allowed_irreps)
        assert set(mul for mul, ir in self.tensor_track_allowed_irreps) == {1}

        # == bookkeeping parameters ==
        self.tensor_basis_in_field = tensor_basis_in_field
        self.tensor_features_in_field = tensor_features_in_field
        self.scalar_in_field = scalar_in_field
        self.scalar_out_field = scalar_out_field

        self._keys = _resolve_keys(
            key_mapping,
            {
                "tensor_basis": tensor_basis_in_field,
                "tensor_features": tensor_features_in_field,
                "scalar_in": scalar_in_field,
                "scalar_out": scalar_out_field,
                "edge_index": EDGE_INDEX_KEY,
                "pos": POSITIONS_KEY,
                "atom_types": ATOM_TYPE_KEY,
                # 环境 scatter 结果临时键（19 §1.5：语义化后缀，不覆盖
                # 数据中已有的 node_features；数值与参考写 node_features 等价）
                "env_scatter": NODE_FEATURES_KEY + "_allegro_env",
            },
        )

        # == set up irreps ==
        # equitorch 无 irreps 注册表（19 §1.6）：仅从 irreps_in 读取字段维度/
        # 结构；缺字段抛错（镜像参考 _init_irreps required_irreps_in）
        for field in (
            self.tensor_basis_in_field,
            self.tensor_features_in_field,
            self.scalar_in_field,
        ):
            if irreps_in is None or field not in irreps_in:
                raise ValueError(
                    f"requires field {field!r} in `irreps_in` "
                    "(参考 _init_irreps required_irreps_in 语义；equitorch 仅取维度)"
                )
        # e3nn num_irreps = 总 mul；equitorch num_irreps = 块数（20 号 A1）——
        # 标量嵌入维用 .dim（全标量 irreps 时 dim = Σmul = e3nn num_irreps）
        scalar_input_dim: int = Irreps(irreps_in[self.scalar_in_field]).dim
        # contract: tensor basis input to Allegro module are spherical
        # harmonics (or some tensor with 1 channel only)
        input_irreps = Irreps(irreps_in[self.tensor_basis_in_field])
        assert all(mul == 1 for mul, ir in input_irreps)

        # === env weighter ===
        self._env_weighter = MakeWeightedChannels(
            irreps_in=input_irreps,
            multiplicity_out=self.num_tensor_features,
            weight_individual_irreps=weight_individual_irreps,
        )

        # === first layer linear projection ===
        # hardcode linear projection: twobody features -> twobody features + env weights
        self.first_layer_env_embed_projection = latent(
            input_dim=scalar_input_dim,
            output_dim=self.num_scalar_features + self._env_weighter.weight_numel,
        )
        assert not self.first_layer_env_embed_projection.is_nonlinear

        # === normalization module ===
        # 参考读/写 NODE_FEATURES_KEY 原位；equitorch 经 key_mapping 重定向到
        # 临时 env_scatter 键（19 §1.5）
        self.avg_num_neighbors_norm = AvgNumNeighborsNorm(
            avg_num_neighbors=avg_num_neighbors,
            type_names=type_names,
            key_mapping={NODE_FEATURES_KEY: self._keys["env_scatter"]},
        )

        # === set up Allegro layers ===
        latent = functools.partial(latent, **latent_kwargs)
        self.latents = torch.nn.ModuleList([])
        self.tps = torch.nn.ModuleList([])

        env_embed_irreps = Irreps([(1, ir) for _, ir in input_irreps])
        assert env_embed_irreps[0][1] == SCALAR, (
            "env_embed_irreps must start with scalars"
        )

        arg_irreps = env_embed_irreps

        # === begin irreps ===
        # start to build up the irreps for the iterated TPs
        tps_irreps = [arg_irreps]

        for layer_idx in range(num_layers):
            if layer_idx == self.num_layers - 1:
                # ^ means we're doing the last layer
                # No more TPs follow this, so only need scalars
                ir_out = Irreps([(1, (0, 1))])
            else:
                # allow everything allowed
                ir_out = self.tensor_track_allowed_irreps

            # Prune impossible paths, leaving only allowed irreps that can be constructed:
            ir_out = Irreps(
                [
                    (mul, ir)
                    for mul, ir in ir_out
                    if tp_path_exists(arg_irreps, env_embed_irreps, ir)
                ]
            )

            # the argument to the next tensor product is the output of this one
            arg_irreps = ir_out
            tps_irreps.append(ir_out)

        # == Remove unneeded paths ==
        # 反向"保留有用块"：arg_ir ∘ env_ir 有路径到下层保留集的块保留
        # （equitorch Irreps 构造即排序，参考保留输入序——块集合一致、序不同，
        # 20 号 D3；对拍两侧分别打印）
        out_irreps = tps_irreps[-1]
        new_tps_irreps = [out_irreps]
        for arg_irreps in reversed(tps_irreps[:-1]):
            new_arg_irreps = []
            for mul, arg_ir in arg_irreps:
                for _, env_ir in env_embed_irreps:
                    if any(i in out_irreps for i in cg_couplings(arg_ir, env_ir)):
                        # arg_ir is useful: arg_ir * env_ir has a path to something we want
                        new_arg_irreps.append((mul, arg_ir))
                        # once its useful once, we keep it no matter what
                        break
            new_arg_irreps = Irreps(new_arg_irreps)
            new_tps_irreps.append(new_arg_irreps)
            out_irreps = new_arg_irreps

        assert len(new_tps_irreps) == len(tps_irreps)
        tps_irreps = list(reversed(new_tps_irreps))

        # 末层恒为 0e（forward 正向裁剪已保证可达）
        assert tps_irreps[-1].lmax == 0

        tps_irreps_in = tps_irreps[:-1]
        tps_irreps_out = tps_irreps[1:]

        # === Build TPs and latents ===
        self._n_scalar_outs = []
        self.scatter_sum = ScatterSum()
        for layer_idx, (arg_irreps, out_irreps) in enumerate(
            zip(tps_irreps_in, tps_irreps_out)
        ):
            # irin2 is the scattered feature (env_embed_irreps)
            irin1 = arg_irreps
            irin2 = env_embed_irreps

            # note that we set the multiplicity as 1 because the strided layout is incompatible with e3nn's data format
            tp = Contracter(
                irreps_in1=Irreps([(1, ir) for _, ir in irin1]),
                irreps_in2=Irreps([(1, ir) for _, ir in irin2]),
                irreps_out=Irreps([(1, ir) for _, ir in out_irreps]),
                mul=self.num_tensor_features,
                path_channel_coupling=tp_path_channel_coupling,
            )
            self.tps.append(tp)
            # we extract the scalars from the first irrep of the tp
            n_scalar_outs: int = 1
            self._n_scalar_outs.append(n_scalar_outs)
            # 参考断言：TP 输出首块恒 0e（equitorch 排序下亦须为 0e——SH 自然
            # parity 环境基无 0o 块，0o 不可达）
            assert all(ir == SCALAR for _, ir in tp.irreps_out[:n_scalar_outs])
            del tp

            self.latents.append(
                latent(
                    input_dim=(
                        # initial two-body scalar features +
                        # all scalar features from previous layer(s) (densenet structure)
                        self.num_scalar_features * (layer_idx + 1)
                        # scalars extracted from the this layer's TP
                        + self.num_tensor_features * self._n_scalar_outs[-1]
                    ),
                    output_dim=(
                        # number of scalar features
                        self.num_scalar_features
                        # env weighter for next layer's TP (except in last layer)
                        + (
                            self._env_weighter.weight_numel
                            if layer_idx < self.num_layers - 1
                            else 0
                        )
                    ),
                )
            )

        # --- end build modules ----
        self.irreps_out = {
            self._keys["scalar_out"]: Irreps(
                [(self.num_scalar_features * (self.num_layers + 1), (0, 1))]
            ),
        }

    def extra_repr(self) -> str:
        msg = "  {:29} : {}\n".format("num layers", self.num_layers)
        msg += "  {:29} : {}\n".format("num scalar features", self.num_scalar_features)
        msg += "  {:29} : {}\n".format("num tensor features", self.num_tensor_features)
        msg += "  {:29} : {}\n".format(
            "scalar output dim",
            # equitorch num_irreps = 块数（≠ e3nn 总 mul）→ 用 dim（20 号 A1）
            self.irreps_out[self._keys["scalar_out"]].dim,
        )
        msg += "  {:29} : {}\n".format(
            "per-layer num tensor->scalar", self._n_scalar_outs
        )
        return msg

    def forward(self, data: dict) -> dict:
        r"""在显式图上求全部环境–边张量交互及标量累积。

        Args:
            data (dict): 含三种特征输入、边表及显式节点域的工作字典。

        Returns:
            dict: 同一对象，含累积偶标量、环境中间值及归一化缓存。
        """
        edge_index = data[self._keys["edge_index"]]
        edge_center = edge_index[0]
        num_nodes: int = _num_nodes(data, self._keys)

        # unweighted two-body tensor basis (i.e. spherical harmonics)
        tensor_basis = data[self._keys["tensor_basis"]]
        # weighted two-body tensor features
        tensor_features = data[self._keys["tensor_features"]]
        # two-body scalar embedding
        twobody_scalar_embed = data[self._keys["scalar_in"]]

        # compute zeroth layer projection and slice for
        # - two-body feature
        # - the env embedding weights in the first layer
        projection = self.first_layer_env_embed_projection(twobody_scalar_embed)
        twobody_scalar_features = torch.narrow(
            projection, -1, 0, self.num_scalar_features
        )
        accumulated_scalar_features = [twobody_scalar_features]
        env_w = torch.narrow(
            projection, -1, self.num_scalar_features, self._env_weighter.weight_numel
        )

        layer_index: int = 0
        for latent, tp in zip(self.latents, self.tps):
            # === construct env weighted tensor ===
            env_w_edges = self._env_weighter(tensor_basis, env_w)  # (E, D, C)

            # scatter env_w_edges to nodes and normalize
            env_w_scatter = self.scatter_sum(
                env_w_edges, edge_index=edge_center, num_nodes=num_nodes
            )  # (N, D, C)
            env_w_scatter_size0 = env_w_scatter.size(0)
            env_w_scatter_size1 = env_w_scatter.size(1)
            env_w_scatter_size2 = env_w_scatter.size(2)
            # 展平写入临时键（19 §1.5；channel 轴不参与后续混合，展平安全）
            data[self._keys["env_scatter"]] = env_w_scatter.view(
                env_w_scatter_size0,
                env_w_scatter_size1 * env_w_scatter_size2,
            )
            data = self.avg_num_neighbors_norm(data)

            # === TP ===
            # second input irreps is node-scattered env features
            irin2 = data[self._keys["env_scatter"]].view(
                env_w_scatter_size0,
                env_w_scatter_size1,
                env_w_scatter_size2,
            )
            tensor_features = tp(tensor_features, irin2, edge_center)  # (E, D_out, C)

            # Extract invariants from tensor track
            # features has shape [z][d][c] (equitorch ir_mul), where scalars are first
            scalars = tensor_features[:, : self._n_scalar_outs[layer_index], :].reshape(
                tensor_features.shape[0],
                tensor_features.shape[2] * self._n_scalar_outs[layer_index],
            )

            # === Compute Latents & Slice ===
            latents = latent(torch.cat(accumulated_scalar_features + [scalars], dim=-1))
            # slice to
            # 1. propagated latents
            # 2. env embed weights for next layer (but not for last layer)

            # accumulate scalar features
            accumulated_scalar_features.append(
                torch.narrow(latents, -1, 0, self.num_scalar_features)
            )
            # env embed weights
            if layer_index < self.num_layers - 1:
                env_w = torch.narrow(
                    latents,
                    -1,
                    self.num_scalar_features,
                    self._env_weighter.weight_numel,
                )

            # == increment counter ==
            layer_index += 1

        # save accumulated scalar features
        data[self._keys["scalar_out"]] = torch.cat(accumulated_scalar_features, dim=-1)
        return data
