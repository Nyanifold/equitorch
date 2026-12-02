"""EquiformerV3 端到端测试工具（参考模型 + equitorch 模型 + 权重迁移 + fixture）。

参考模型按定义自行组装：核心层用
references/equiformer_v3/experimental/models/equiformer_v3/ 原始模块；
输出模块通过 load_output_block 延迟加载，需要真实 torch_scatter 包。
"""

from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

from equitorch.convert.models.equiformer_v3 import (
    convert_atomic_data,
    convert_weights,
    verify_conversion,  # noqa: F401 - public test utility export
)
from equitorch.data.keys import (
    BATCH_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    FORCES_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
)
from equitorch.nn.models.equiformer_v3 import EquiformerV3EnergyModel

_REF_DIR = (Path(__file__).resolve().parents[3] /
            'references/equiformer_v3/experimental/models/equiformer_v3')


def _load_ref_modules():
    pkg = types.ModuleType('_ref_ev3_e2e')
    pkg.__path__ = [str(_REF_DIR)]
    sys.modules['_ref_ev3_e2e'] = pkg
    names = [
        'wigner', 'edge_rot_mat', 'radial_function', 'so3', 'so2_ops',
        'activation', 'layer_norm', 'drop', 'softmax', 'utils', 'envelope',
        'transformer_block', 'input_block',
    ]
    for name in names:
        spec = importlib.util.spec_from_file_location(
            f'_ref_ev3_e2e.{name}', str(_REF_DIR / f'{name}.py'))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f'_ref_ev3_e2e.{name}'] = mod
        spec.loader.exec_module(mod)
    return {name: sys.modules[f'_ref_ev3_e2e.{name}'] for name in names}


REF = _load_ref_modules()


def load_output_block():
    """Load the untouched original output heads with their real dependency."""
    if "output_block" not in REF:
        name = "_ref_ev3_e2e.output_block"
        spec = importlib.util.spec_from_file_location(name, _REF_DIR / "output_block.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
        REF["output_block"] = module
    return REF["output_block"]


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
        lmax=2, mmax=1, num_channels=8,
        attn_hidden_channels=8, num_heads=2,
        attn_alpha_channels=4, attn_value_channels=4,
        ffn_hidden_channels=16, num_layers=1,
        max_num_elements=90, num_radial_basis=8, cutoff=4.0,
        edge_channels=8,
        use_atom_edge_embedding=True,
        use_envelope=True,
        attn_activation='sep-merge_gates2_swiglu',
        ffn_activation='sep-merge_gates2_swiglu',
        use_grid_mlp=True,
        use_attn_renorm=True,
        softcap=None,
        attn_eps=1e-16,
        alpha_drop=0.0,
        attn_mask_rate=0.0,
        attn_weights_drop=0.0,
        value_drop=0.0,
        ffn_drop=0.0,
        gradient_checkpointing_block_list=None,
        drop_path_rate=0.0,
        proj_drop=0.0,
        use_add_merge=False,
        use_rad_l_parametrization=True,
        use_gate_force_head=True,
        norm_type='merge_layer_norm',
        attn_grid_resolution=[20, 8],
        ffn_grid_resolution=[20, 20],
        avg_num_nodes=1.0,
        avg_degree=1.0,
        otf_graph=False,
        frame_policy='random_detached',
    )
    cfg.update(overrides)
    return cfg


class _ReferenceEV3Model(nn.Module):
    """按 EquiformerV3_OC 定义手工组装的参考模型。"""

    def __init__(self, cfg):
        super().__init__()
        so3 = REF['so3']
        tb = REF['transformer_block']
        ib = REF['input_block']
        ln = REF['layer_norm']
        rf = REF['radial_function']
        env = REF['envelope']
        lmax, mmax = cfg['lmax'], cfg['mmax']
        C = cfg['num_channels']

        self.lmax = lmax
        self.mmax = mmax
        self.num_channels = C
        self.cutoff = cfg['cutoff']
        self.avg_num_nodes = cfg['avg_num_nodes']
        self.avg_degree = cfg['avg_degree']
        self.use_envelope = cfg['use_envelope']
        self.use_gate_force_head = cfg['use_gate_force_head']

        self.sphere_embedding = nn.Embedding(cfg['max_num_elements'], C)
        self.distance_expansion = rf.GaussianSmearing(
            0.0, self.cutoff, cfg['num_radial_basis'], 2.0)
        self.edge_channels_list = ([cfg['num_radial_basis']]
                                   + [cfg['edge_channels']] * 2)
        self.envelope_func = (env.PolynomialEnvelope(cutoff=self.cutoff,
                                                     exponent=5)
                              if self.use_envelope else None)

        self.so3_rotation = so3.SO3Rotation(
            self.lmax, self.mmax, use_rotation_mask=False)

        self.edge_degree_embedding = ib.EdgeDegreeEmbedding(
            num_channels=C,
            lmax=lmax,
            mmax=mmax,
            so3_rotation=self.so3_rotation,
            max_num_elements=cfg['max_num_elements'],
            edge_channels_list=self.edge_channels_list,
            use_atom_edge_embedding=cfg['use_atom_edge_embedding'],
            rescale_factor=self.avg_degree,
        )

        self.blocks = nn.ModuleList()
        for _ in range(cfg['num_layers']):
            self.blocks.append(
                tb.TransBlockV3(
                    num_in_channels=C,
                    attn_hidden_channels=cfg['attn_hidden_channels'],
                    num_heads=cfg['num_heads'],
                    attn_alpha_channels=cfg['attn_alpha_channels'],
                    attn_value_channels=cfg['attn_value_channels'],
                    ffn_hidden_channels=cfg['ffn_hidden_channels'],
                    num_out_channels=C,
                    lmax=lmax,
                    mmax=mmax,
                    so3_rotation=self.so3_rotation,
                    attn_grid_resolution_list=cfg['attn_grid_resolution'],
                    ffn_grid_resolution_list=cfg['ffn_grid_resolution'],
                    max_num_elements=cfg['max_num_elements'],
                    edge_channels_list=self.edge_channels_list,
                    use_atom_edge_embedding=cfg['use_atom_edge_embedding'],
                    attn_activation=cfg['attn_activation'],
                    use_attn_renorm=cfg['use_attn_renorm'],
                    use_add_merge=cfg['use_add_merge'],
                    use_rad_l_parametrization=cfg['use_rad_l_parametrization'],
                    softcap=cfg['softcap'],
                    attn_eps=cfg['attn_eps'],
                    ffn_activation=cfg['ffn_activation'],
                    use_grid_mlp=cfg['use_grid_mlp'],
                    norm_type=cfg['norm_type'],
                    alpha_drop=cfg['alpha_drop'],
                    attn_mask_rate=cfg['attn_mask_rate'],
                    attn_weights_drop=cfg['attn_weights_drop'],
                    value_drop=cfg['value_drop'],
                    drop_path_rate=cfg['drop_path_rate'],
                    proj_drop=cfg['proj_drop'],
                    ffn_drop=cfg['ffn_drop'],
                )
            )

        self.norm = ln.get_normalization_layer(
            cfg['norm_type'], lmax=lmax, num_channels=C)
        self.energy_block = load_output_block().ScalarFeedForwardNetwork(
            num_in_channels=C,
            num_hidden_channels=cfg['ffn_hidden_channels'],
            num_out_channels=1,
            dropout=0.0,
        )
        self.force_block = tb.EquivariantGraphAttention(
            num_in_channels=C,
            num_hidden_channels=cfg['attn_hidden_channels'],
            num_heads=cfg['num_heads'],
            attn_alpha_channels=cfg['attn_alpha_channels'],
            attn_value_channels=cfg['attn_value_channels'],
            num_out_channels=1,
            lmax=lmax,
            mmax=mmax,
            so3_rotation=self.so3_rotation,
            grid_resolution_list=cfg['attn_grid_resolution'],
            max_num_elements=cfg['max_num_elements'],
            edge_channels_list=self.edge_channels_list,
            use_atom_edge_embedding=cfg['use_atom_edge_embedding'],
            activation=('sep_s2' if not self.use_gate_force_head else 'gate'),
            use_attn_renorm=cfg['use_attn_renorm'],
            use_add_merge=cfg['use_add_merge'],
            use_rad_l_parametrization=cfg['use_rad_l_parametrization'],
            softcap=cfg['softcap'],
            eps=cfg['attn_eps'],
            alpha_drop=0.0,
            attn_mask_rate=0.0,
            attn_weights_drop=0.0,
            value_drop=0.0,
        )
        if 'rms_norm' in cfg['norm_type']:
            self.force_block.alpha_norm = ln.RMSNorm(
                cfg['attn_alpha_channels'])
        self.stress_block = None
        if cfg.get('regress_stress', False):
            self.stress_block = load_output_block().FeedForwardNetworkStressHead(
                num_in_channels=C,
                num_hidden_channels=cfg['ffn_hidden_channels'],
                num_out_channels=1, lmax=lmax, mmax=mmax,
                grid_resolution_list=cfg['ffn_grid_resolution'],
                activation='gate',
                use_grid_mlp=False,
                dropout=0.0,
            )

    def _forward_edge(self, edge_vectors, edge_lengths):
        edge_rot_mat = REF['edge_rot_mat'].init_edge_rot_mat(
            -edge_vectors, use_rotation_mask=False)
        # 参考 SO3Rotation 的 buffer 固定为 float32；fp64 对拍前先转 dtype。
        rot = self.so3_rotation
        if rot.wigner_index_to_m_array.dtype != edge_rot_mat.dtype:
            rot.wigner_index_to_m_array = (
                rot.wigner_index_to_m_array.to(edge_rot_mat.dtype))
            rot.wigner_inv_rescale = (
                rot.wigner_inv_rescale.to(edge_rot_mat.dtype))
        # 参考 _rotation_to_wigner_matrix 内 torch.zeros 未指定 dtype，
        # 依赖全局默认 dtype；fp64 对拍时须临时切换。
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(edge_rot_mat.dtype)
        try:
            rot.set_wigner(edge_rot_mat)
        finally:
            torch.set_default_dtype(old_dtype)
        envelope_weight = None
        if self.envelope_func is not None:
            envelope_weight = self.envelope_func(edge_lengths)
        edge_distance = self.distance_expansion(edge_lengths)
        return edge_distance, envelope_weight

    def forward(self, data: dict) -> dict:
        pos = data[POSITIONS_KEY]
        atomic_numbers = data['atomic_numbers'].long()
        edge_index = data[EDGE_INDEX_KEY].long()
        edge_vectors = data[EDGE_VECTORS_KEY]
        edge_lengths = data[EDGE_LENGTH_KEY].squeeze(-1)
        batch = data[BATCH_KEY]

        N = pos.shape[0]
        dtype = pos.dtype
        device = pos.device

        edge_distance, envelope_weight = self._forward_edge(
            edge_vectors, edge_lengths)
        source_atomic_numbers = atomic_numbers[edge_index[0]]
        target_atomic_numbers = atomic_numbers[edge_index[1]]

        x = torch.zeros(N, (self.lmax + 1) ** 2, self.num_channels,
                        device=device, dtype=dtype)
        x[:, 0, :] = self.sphere_embedding(atomic_numbers)

        edge_degree = self.edge_degree_embedding(
            atomic_numbers, edge_distance, edge_index, envelope_weight)
        x = x + edge_degree

        for block in self.blocks:
            x = block(x, source_atomic_numbers, target_atomic_numbers,
                      edge_distance, edge_index, envelope_weight, batch)

        x = self.norm(x)
        x_scalar = x.narrow(1, 0, 1)
        x_scalar = x_scalar.view(x_scalar.shape[0], self.num_channels)
        node_energy = self.energy_block(x_scalar)
        energy = torch.zeros(batch.max() + 1, device=device, dtype=dtype)
        energy.index_add_(0, batch, node_energy.view(-1))
        energy = energy / self.avg_num_nodes

        forces = self.force_block(
            x, source_atomic_numbers, target_atomic_numbers,
            edge_distance, edge_index, envelope_weight)
        forces = forces.narrow(1, 1, 3).view(-1, 3)

        outputs = {TOTAL_ENERGY_KEY: energy, FORCES_KEY: forces}
        if self.stress_block is not None:
            outputs['stress'] = self.stress_block(
                x, batch_size=data['ptr'].shape[0] - 1,
                batch=batch,
            )
        return outputs


def fixture_data(src, cfg, dtype):
    """fixture 结构 -> data dict（复用生产 convert_atomic_data）。"""
    return convert_atomic_data(src, cfg['cutoff'], dtype)


def build_reference_model(cfg):
    return _ReferenceEV3Model(cfg)


def build_eqt_model(cfg):
    return EquiformerV3EnergyModel(
        lmax=cfg['lmax'], mmax=cfg['mmax'],
        num_channels=cfg['num_channels'],
        attn_hidden_channels=cfg['attn_hidden_channels'],
        num_heads=cfg['num_heads'],
        attn_alpha_channels=cfg['attn_alpha_channels'],
        attn_value_channels=cfg['attn_value_channels'],
        ffn_hidden_channels=cfg['ffn_hidden_channels'],
        num_layers=cfg['num_layers'],
        max_num_elements=cfg['max_num_elements'],
        num_radial_basis=cfg['num_radial_basis'],
        cutoff=cfg['cutoff'],
        edge_channels=cfg['edge_channels'],
        use_atom_edge_embedding=cfg['use_atom_edge_embedding'],
        use_envelope=cfg['use_envelope'],
        attn_activation=cfg['attn_activation'],
        ffn_activation=cfg['ffn_activation'],
        use_grid_mlp=cfg['use_grid_mlp'],
        use_attn_renorm=cfg['use_attn_renorm'],
        softcap=cfg['softcap'],
        attn_eps=cfg['attn_eps'],
        alpha_drop=cfg['alpha_drop'],
        attn_mask_rate=cfg['attn_mask_rate'],
        attn_weights_drop=cfg['attn_weights_drop'],
        value_drop=cfg['value_drop'],
        ffn_drop=cfg['ffn_drop'],
        gradient_checkpointing_block_list=cfg['gradient_checkpointing_block_list'],
        drop_path_rate=cfg['drop_path_rate'],
        proj_drop=cfg['proj_drop'],
        use_add_merge=cfg['use_add_merge'],
        use_rad_l_parametrization=cfg['use_rad_l_parametrization'],
        use_gate_force_head=cfg['use_gate_force_head'],
        norm_type=cfg['norm_type'],
        attn_grid_resolution=cfg['attn_grid_resolution'],
        ffn_grid_resolution=cfg['ffn_grid_resolution'],
        avg_num_nodes=cfg['avg_num_nodes'],
        avg_degree=cfg['avg_degree'],
        otf_graph=cfg.get('otf_graph', False),
        frame_policy=cfg['frame_policy'],
        regress_stress=cfg.get('regress_stress', False),
    )


def convert_and_load(ref, eqt):
    report = convert_weights(ref, eqt)
    report.require_complete()
    missing = list(report.missing_target)
    unexpected = []
    return missing, unexpected


def tolerances(dtype):
    if dtype == torch.float32:
        return ({"rtol": 1e-4, "atol": 1e-5},
                {"rtol": 1e-3, "atol": 1e-4})
    return ({"rtol": 1e-7, "atol": 1e-9},
            {"rtol": 1e-5, "atol": 1e-7})
