"""MACE SymmetricContraction 对拍（equitorch/tests/test_mace_sc.py）。

覆盖（L3 + 19 §6 多设置）：
- 参考 SC（use_reduced_cg=True）vs equitorch SC 原语：权重映射
  （ν 主序、块内序、×√P_ν）+ 逐原子元素查表；
- correlation 2/3、max_ell 1/2/3、多元素；
- 自检（04 §8）。
"""

from __future__ import annotations

import sys

import pytest
import torch


from equitorch.tests.utils.mace_sc_helpers import (
    _ref_table as _ref_table,
    _compare as _compare,
)

@pytest.mark.model
def test_self_check_uses_original_class():
    """04 §8 自检。"""
    assert "mace.modules.symmetric_contraction" in sys.modules


@pytest.mark.model
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("max_ell,corr,nf,num_elements", [
    (2, 3, 32, 4), (1, 3, 16, 4), (3, 2, 16, 4), (2, 2, 32, 4),
    (2, 3, 32, 1),
])
def test_sc_multi_settings(dtype, max_ell, corr, nf, num_elements):
    """SC 多设置：correlation 2/3 × max_ell 1/2/3 × 多元素。"""
    from equitorch.tests.utils.mace import default_dtype

    elements = torch.arange(8) % num_elements
    with default_dtype(dtype):
        _compare(max_ell, corr, num_elements, nf, 8, elements, dtype)
