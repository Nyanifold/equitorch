"""C09 FourierBasis/ZRotation 非平凡 case 四验证（#149-#152）。

- 数值（#149）：N=1024 多 φ 手动 sin/cos 对拍；正交性；with_one 两态
- 语意（#150）：m 升序、√2 因子、紧凑块对角结构、±sin 符号
- 等变（#151）：Z(φ1)·Z(φ2)=Z(φ1+φ2) 群同态；FourierBasis 旋转律
- 对拍（#152）：EquiformerV2 `_z_rot_mat`
"""

import pytest
import math
import torch
from equitorch import ZRotation

class TestVsFrameworks:
    """#152 对拍：EV2/fairchem `_z_rot_mat`。

    注：参考类的 import 依赖缺失（EV2 → ocpmodels、fairchem → torch_scatter）
    ——无法直接 import 原始类，对拍改用**源码公式级参考**（公式逐行来自参考源码，
    含基变换转换函数）；类级对拍在 convert 阶段（依赖就绪后）补。
    """

    @staticmethod
    def _z_rot_mat_ref(angle, lv):
        """fairchem/EV2 `_z_rot_mat` 公式（源码 wigner.py:38 复制）。

        M[i,i] = cos(m_i·φ)、M[i, rev_i] = sin(m_i·φ)，频率 m_i = lv..-lv
        （降序；±m 配对 i ↔ rev_i）。
        """
        M = angle.new_zeros((*angle.shape, 2 * lv + 1, 2 * lv + 1))
        inds = torch.arange(0, 2 * lv + 1, device=angle.device)
        rev = torch.arange(2 * lv, -1, -1, device=angle.device)
        freqs = torch.arange(lv, -lv - 1, -1, dtype=angle.dtype,
                             device=angle.device)
        M[..., inds, rev] = torch.sin(freqs * angle[..., None])
        M[..., inds, inds] = torch.cos(freqs * angle[..., None])
        return M

    @pytest.mark.parity
    def test_vs_equiformer_z_rot_mat(self):
        torch.manual_seed(0)
        lmax = 4
        phi = torch.rand(64) * 2 * math.pi
        Z = ZRotation(lmax)(phi)  # (64, 1+4·lmax) 紧凑块对角
        for m in range(1, lmax + 1):
            M2 = self._z_rot_mat_ref(phi, lmax)[:, lmax - m, :][:,
                 [lmax - m, lmax + m]]
            # 取 (±m, ±m) 2×2 子块（行 +m/−m，列 +m/−m）
            rows = [lmax - m, lmax + m]
            M2 = self._z_rot_mat_ref(phi, lmax)[:, rows][:, :, rows]
            eqt = Z[:, 1 + 4 * (m - 1):1 + 4 * (m - 1) + 4].reshape(
                64, 2, 2)
            # 基变换（00 §2.4）：Y^{+m} = B^c、Y^{−m} = −B^s → Q = diag(1,−1)
            # eqt_R（B 基）= Q·M2·Q
            Q = torch.tensor([[1., 0.], [0., -1.]])
            ref = Q @ M2 @ Q
            assert (eqt - ref).abs().max() < 1e-5, f"m={m}"

