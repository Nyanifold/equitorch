"""Shared allegro layers helpers.

Kept separate from test modules so callers share state without importing tests.
"""

from __future__ import annotations


def _transfer_allegro(ref_m, eqt_m, coupling: bool):
    """Allegro_Module 权重迁移（first_layer/latents 直拷 + 逐层 Contracter）。

    Args:
        ref_m: 参考 `Allegro_Module`。
        eqt_m: equitorch `Allegro_Module`。
        coupling: `tp_path_channel_coupling`。

    Returns:
        None（load_state_dict + missing 审计完成）。
    """
    from equitorch.convert.base.session import ConversionSession
    from equitorch.convert.modules.strided import map_contracter
    from equitorch.convert.models.allegro import _allegro_constant

    session = ConversionSession(ref_m, eqt_m)
    session.common()
    for source, target in zip(ref_m.tps, eqt_m.tps):
        map_contracter(session, source, target)
    assert session.finish(
        source_constant=_allegro_constant, target_constant=_allegro_constant
    ).complete
