"""EquiformerV2 端到端测试工具（参考模型 + equitorch 模型 + 权重迁移 + fixture）。

模块组装来源覆盖独立GaussianRadialBasisLayer等声明组合。load_original_model
另外加载真实EquiformerV2_OC20及其OCP图依赖，原始forward保持。
"""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

from equitorch.data.keys import (
    BATCH_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    FORCES_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
)
from equitorch.convert.models.equiformer_v2 import (
    convert_atomic_data,
    convert_weights,
    verify_conversion,  # noqa: F401 - public test utility export
)
from equitorch.nn.models.equiformer_v2 import EquiformerV2EnergyModel
from equitorch.nn.models.equiformer_v2.gaussian_rbf import GaussianRadialBasisLayer

_REF_DIR = (Path(__file__).resolve().parents[3] /
            'references/equiformer_v2/nets/equiformer_v2')


def _load_ref_modules():
    pkg = types.ModuleType('_ref_ev2_e2e')
    pkg.__path__ = [str(_REF_DIR)]
    sys.modules['_ref_ev2_e2e'] = pkg
    names = ['wigner', 'so3', 'radial_function', 'so2_ops', 'layer_norm',
             'activation', 'drop', 'transformer_block', 'input_block',
             'gaussian_rbf', 'edge_rot_mat']
    for name in names:
        spec = importlib.util.spec_from_file_location(
            f'_ref_ev2_e2e.{name}', str(_REF_DIR / f'{name}.py'))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f'_ref_ev2_e2e.{name}'] = mod
        spec.loader.exec_module(mod)
    return {name: sys.modules[f'_ref_ev2_e2e.{name}'] for name in names}


_REF = _load_ref_modules()


def load_original_model():
    """Load untouched EV2 top/BaseModel files from their actual source trees.

    OCP is checked out at the commit named by EV2's env_setup.md. Its models
    namespace points to original files without executing unrelated model
    registrations in models/__init__.py. BaseModel, graph helpers, smearing,
    sampling and the complete EV2 forward execute their original code.
    """
    name = '_ref_ev2_e2e.equiformer_v2_oc20'
    if name in sys.modules:
        return sys.modules[name]
    root = Path(__file__).resolve().parents[3] / 'references/ocp'
    if not (root / 'ocpmodels/models/base.py').is_file():
        raise ImportError('Original EV2 oracle requires references/ocp at f83d150b5fcb940b814f25043fb00914945b8708')
    sys.path.insert(0, str(root))
    if 'ocpmodels.models' not in sys.modules:
        package = types.ModuleType('ocpmodels.models')
        package.__path__ = [str(root / 'ocpmodels/models')]
        sys.modules['ocpmodels.models'] = package
    spec = importlib.util.spec_from_file_location(name, _REF_DIR / 'equiformer_v2_oc20.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def default_dtype(dtype: torch.dtype):
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def default_cfg(**overrides):
    cfg = dict(
        lmax=2,
        mmax=1,
        sphere_channels=8,
        attn_hidden_channels=8,
        num_heads=2,
        attn_alpha_channels=4,
        attn_value_channels=4,
        ffn_hidden_channels=16,
        num_layers=1,
        max_num_elements=90,
        edge_channels=8,
        num_distance_basis=8,
        cutoff=4.0,
        use_atom_edge_embedding=True,
        share_atom_edge_embedding=False,
        use_m_share_rad=False,
        use_gate_act=False,
        use_sep_s2_act=True,
        use_grid_mlp=False,
        drop_path_rate=0.0,
        proj_drop=0.0,
        norm_type='rms_norm_sh',
        avg_num_nodes=1.0,
        avg_degree=1.0,
        s2_grid_scale=1,
        s2_grid_resolution=None,
        frame_policy='random_detached',
    )
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# fixture -> AtomicDataDict
# ---------------------------------------------------------------------------

def fixture_data(src: dict, cfg: dict, dtype: torch.dtype):
    """单结构 fixture -> data dict（复用生产 convert_atomic_data）。"""
    return convert_atomic_data(src, cfg['cutoff'], dtype)


# ---------------------------------------------------------------------------
# 参考模型
# ---------------------------------------------------------------------------

class _ReferenceEV2Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        so3 = _REF['so3']
        tb = _REF['transformer_block']
        ib = _REF['input_block']
        ln = _REF['layer_norm']
        grbf = _REF['gaussian_rbf']
        lmax, mmax = cfg['lmax'], cfg['mmax']
        C = cfg['sphere_channels']

        self.lmax = lmax
        self.mmax = mmax
        self.sphere_channels = C
        self.cutoff = cfg['cutoff']
        self.avg_num_nodes = cfg['avg_num_nodes']
        self.avg_degree = cfg['avg_degree']

        self.sphere_embedding = nn.Embedding(cfg['max_num_elements'], C)
        self.distance_expansion = grbf.GaussianRadialBasisLayer(
            cfg['num_distance_basis'], cfg['cutoff'])

        edge_channels_list = [cfg['num_distance_basis'],
                              cfg['edge_channels'], cfg['edge_channels']]
        self.use_atom_edge_embedding = cfg['use_atom_edge_embedding']
        if cfg['use_atom_edge_embedding'] and cfg['share_atom_edge_embedding']:
            self.source_embedding = nn.Embedding(cfg['max_num_elements'],
                                                 cfg['edge_channels'])
            self.target_embedding = nn.Embedding(cfg['max_num_elements'],
                                                 cfg['edge_channels'])
            edge_channels_list[0] += 2 * cfg['edge_channels']
        else:
            self.source_embedding = None
            self.target_embedding = None

        self.SO3_rotation = nn.ModuleList([so3.SO3_Rotation(lmax)])
        self.mappingReduced = so3.CoefficientMappingModule([lmax], [mmax])
        self.SO3_grid = nn.ModuleList([
            nn.ModuleList([
                so3.SO3_Grid(l, m, normalization='component')
                for m in range(lmax + 1)
            ]) for l in range(lmax + 1)
        ])

        self.edge_degree_embedding = ib.EdgeDegreeEmbedding(
            sphere_channels=C,
            lmax_list=[lmax], mmax_list=[mmax],
            SO3_rotation=self.SO3_rotation,
            mappingReduced=self.mappingReduced,
            max_num_elements=cfg['max_num_elements'],
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=(cfg['use_atom_edge_embedding']
                                     and not cfg['share_atom_edge_embedding']),
            rescale_factor=self.avg_degree,
        )
        block_use_atom = (cfg['use_atom_edge_embedding']
                          and not cfg['share_atom_edge_embedding'])

        self.blocks = nn.ModuleList()
        for _ in range(cfg['num_layers']):
            self.blocks.append(tb.TransBlockV2(
                sphere_channels=C,
                attn_hidden_channels=cfg['attn_hidden_channels'],
                num_heads=cfg['num_heads'],
                attn_alpha_channels=cfg['attn_alpha_channels'],
                attn_value_channels=cfg['attn_value_channels'],
                ffn_hidden_channels=cfg['ffn_hidden_channels'],
                output_channels=C,
                lmax_list=[lmax], mmax_list=[mmax],
                SO3_rotation=self.SO3_rotation,
                mappingReduced=self.mappingReduced,
                SO3_grid=self.SO3_grid,
                max_num_elements=cfg['max_num_elements'],
                edge_channels_list=edge_channels_list,
                use_atom_edge_embedding=block_use_atom,
                use_m_share_rad=cfg['use_m_share_rad'],
                use_gate_act=cfg['use_gate_act'],
                use_sep_s2_act=cfg['use_sep_s2_act'],
                use_grid_mlp=cfg['use_grid_mlp'],
                norm_type=cfg['norm_type'],
                alpha_drop=0.0, drop_path_rate=cfg['drop_path_rate'], proj_drop=cfg['proj_drop'],
            ))
        self.norm = ln.get_normalization_layer(cfg['norm_type'], lmax, C)
        self.energy_block = tb.FeedForwardNetwork(
            sphere_channels=C,
            hidden_channels=cfg['ffn_hidden_channels'],
            output_channels=1,
            lmax_list=[lmax], mmax_list=[mmax],
            SO3_grid=self.SO3_grid,
            use_gate_act=cfg['use_gate_act'],
            use_grid_mlp=cfg['use_grid_mlp'],
            use_sep_s2_act=cfg['use_sep_s2_act'],
        )
        self.force_block = tb.SO2EquivariantGraphAttention(
            sphere_channels=C,
            hidden_channels=cfg['attn_hidden_channels'],
            num_heads=cfg['num_heads'],
            attn_alpha_channels=cfg['attn_alpha_channels'],
            attn_value_channels=cfg['attn_value_channels'],
            output_channels=1,
            lmax_list=[lmax], mmax_list=[mmax],
            SO3_rotation=self.SO3_rotation,
            mappingReduced=self.mappingReduced,
            SO3_grid=self.SO3_grid,
            max_num_elements=cfg['max_num_elements'],
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=block_use_atom,
            use_m_share_rad=cfg['use_m_share_rad'],
            use_gate_act=cfg['use_gate_act'],
            use_sep_s2_act=cfg['use_sep_s2_act'],
            alpha_drop=0.0,
        )

    def _edge_features(self, edge_distance, edge_index, atomic_numbers):
        if self.use_atom_edge_embedding and self.source_embedding is not None:
            src = atomic_numbers[edge_index[0]]
            dst = atomic_numbers[edge_index[1]]
            return torch.cat([edge_distance, self.source_embedding(src),
                              self.target_embedding(dst)], dim=1)
        return edge_distance

    def forward(self, data):
        so3 = _REF['so3']
        pos = data[POSITIONS_KEY]
        atomic_numbers = data['atomic_numbers'].long()
        edge_index = data[EDGE_INDEX_KEY].long()
        edge_vectors = data[EDGE_VECTORS_KEY]
        edge_lengths = data[EDGE_LENGTH_KEY]
        batch = data[BATCH_KEY]
        N = pos.shape[0]
        dtype = pos.dtype
        device = pos.device

        edge_rot_mat = _REF['edge_rot_mat'].init_edge_rot_mat(-edge_vectors)
        with default_dtype(edge_rot_mat.dtype):
            self.SO3_rotation[0].set_wigner(edge_rot_mat)

        x = so3.SO3_Embedding(N, [self.lmax], self.sphere_channels,
                              device, dtype)
        x.embedding[:, 0, :] = self.sphere_embedding(atomic_numbers)

        edge_distance = self.distance_expansion(edge_lengths.squeeze(-1))
        x_edge = self._edge_features(edge_distance, edge_index,
                                     atomic_numbers)
        edge_degree = self.edge_degree_embedding(
            atomic_numbers, x_edge, edge_index)
        x.embedding = x.embedding + edge_degree.embedding

        for block in self.blocks:
            x = block(x, atomic_numbers, x_edge, edge_index, batch)

        x.embedding = self.norm(x.embedding)

        node_energy = self.energy_block(x)
        node_energy = node_energy.embedding.narrow(1, 0, 1)
        energy = torch.zeros(int(batch.max().item()) + 1,
                             device=device, dtype=dtype)
        energy.index_add_(0, batch, node_energy.view(-1))
        energy = energy / self.avg_num_nodes

        forces = self.force_block(x, atomic_numbers, x_edge, edge_index)
        forces = forces.embedding.narrow(1, 1, 3).view(-1, 3)

        out = {TOTAL_ENERGY_KEY: energy, FORCES_KEY: forces}
        return out


# ---------------------------------------------------------------------------
# 模型构建 / 权重迁移 / 验证
# ---------------------------------------------------------------------------

def build_reference_model(cfg):
    return _ReferenceEV2Model(cfg)


def build_eqt_model(cfg):
    return EquiformerV2EnergyModel(
        lmax=cfg['lmax'], mmax=cfg['mmax'],
        sphere_channels=cfg['sphere_channels'],
        attn_hidden_channels=cfg['attn_hidden_channels'],
        num_heads=cfg['num_heads'],
        attn_alpha_channels=cfg['attn_alpha_channels'],
        attn_value_channels=cfg['attn_value_channels'],
        ffn_hidden_channels=cfg['ffn_hidden_channels'],
        num_layers=cfg['num_layers'],
        max_num_elements=cfg['max_num_elements'],
        edge_channels=cfg['edge_channels'],
        num_distance_basis=cfg['num_distance_basis'],
        distance_expansion_factory=cfg.get('distance_expansion_factory') or partial(
            GaussianRadialBasisLayer, cfg['num_distance_basis'], cfg['cutoff']
        ),
        cutoff=cfg['cutoff'],
        use_atom_edge_embedding=cfg['use_atom_edge_embedding'],
        share_atom_edge_embedding=cfg['share_atom_edge_embedding'],
        use_m_share_rad=cfg['use_m_share_rad'],
        use_gate_act=cfg['use_gate_act'],
        use_sep_s2_act=cfg['use_sep_s2_act'],
        use_grid_mlp=cfg['use_grid_mlp'],
        drop_path_rate=cfg['drop_path_rate'],
        proj_drop=cfg['proj_drop'],
        norm_type=cfg['norm_type'],
        avg_num_nodes=cfg['avg_num_nodes'],
        avg_degree=cfg['avg_degree'],
        s2_grid_scale=cfg.get('s2_grid_scale', 1),
        s2_grid_resolution=cfg.get('s2_grid_resolution'),
        frame_policy=cfg.get('frame_policy', 'random_detached'),
    )


def _copy_common(ref_m, eqt_m, copied):
    """同形同名参数直拷（测试用 equitorch↔equitorch 小工具）。"""
    ref_sd = ref_m.state_dict()
    for k, v in eqt_m.state_dict().items():
        if k in ref_sd and ref_sd[k].shape == v.shape:
            v.copy_(ref_sd[k])
            copied.add(k)


def convert_and_load(ref, eqt):
    """权重迁移并装载（复用生产 convert_weights）。"""
    report = convert_weights(ref, eqt)
    report.require_complete()
    missing = list(report.missing_target)
    unexpected = []  # 参考侧多出的状态（SO3_grid 等构造期常量）不计
    return missing, unexpected


def tolerances(dtype):
    if dtype == torch.float32:
        return ({"rtol": 1e-4, "atol": 1e-5},
                {"rtol": 1e-3, "atol": 1e-4})
    # EV2 直接力头（非 autograd 力）在 fp64 下数值底 ~1e-9 量级。
    # 生产 convert_atomic_data 使用 ASE 双向邻接（边数约为旧 fixture
    # triu 的 2 倍），力头数值误差随边数略有放大，故前向 atol 放宽到
    # 5e-9；待 SO3_LinearV2 与参考 einsum 逐位一致后仍可收紧。
    return ({"rtol": 1e-7, "atol": 5e-9},
            {"rtol": 1e-5, "atol": 1e-7})
