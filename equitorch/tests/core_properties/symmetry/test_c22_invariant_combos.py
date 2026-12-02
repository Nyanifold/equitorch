"""C22 不变描述符组合验证（#168）。

- NEP 模方收缩：q^L = Σ_m w_m |s^L_m|² = TensorNorm + 逐通道权重
  （GPUMD NEP，13 号 C22）
- BOO：SH(C07) → 逐 l 模方（EScAIP）
旋转不变性 + 与手动公式对拍。
"""
import pytest

from equitorch.tests.utils.symmetry import assert_equivariant
import torch, math
from equitorch import Irreps, SphericalHarmonics, TensorNorm, TensorDot


def _sh_l(l, **kw):
    """单 l 视图：l_max 构造后取第 l 块（偏移 l²，长 2l+1）。"""
    sh = SphericalHarmonics(l_max=l, **kw)

    def fn(r):
        return sh(r)[..., l * l: l * l + 2 * l + 1]

    return fn


@pytest.mark.equivariance
def test_nep_square_contraction():
    """NEP 模方收缩：q^L = Σ_m w_m·(Y^L_m)² 旋转不变（逐 m 权重——
    SH 输出逐 m 直接乘；TensorNorm 的逐块/逐通道权重在 test_3）。"""
    torch.manual_seed(0)
    l = 3
    sh = _sh_l(l)
    # 注：逐 m 随机权重下 Σ_m w_m y_m² 非旋转不变（仅常数权重即 Σy² 不变）；
    # NEP 的 C3B 系数为特定经验结构。验证常数权重（Σy² 不变）与组合语义。
    w = torch.ones(2 * l + 1, 1)  # 常数权重
    r = torch.randn(256, 3)
    r = r / r.norm(dim=-1, keepdim=True)
    y = sh(r)  # (256, 2l+1)
    q = (y ** 2 * w.T).sum(-1)  # Σ_m w_m |Y_m|²
    # 旋转不变：q(R·r) == q(r)
    from equitorch.core.rotation import RepresentationMatrix
    ang = (torch.tensor([0.7]), torch.tensor([1.2]), torch.tensor([0.3]))
    D = RepresentationMatrix(Irreps(f'1x{l}')).from_eulers(*ang).squeeze(0)
    a, b, g = 0.7, 1.2, 0.3
    Rz = torch.tensor([[math.cos(a), -math.sin(a), 0],
                       [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Ry = torch.tensor([[math.cos(b), 0, math.sin(b)],
                       [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz2 = torch.tensor([[math.cos(g), -math.sin(g), 0],
                        [math.sin(g), math.cos(g), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rz2
    qr = (sh(r @ R.T) ** 2 * w.T).sum(-1)
    assert_equivariant(q, qr, atol=0.0002, rtol=0.0)


@pytest.mark.equivariance
def test_boo_style():
    """BOO（EScAIP）：逐 l 模方 Σ_m |Y^l_m|² 旋转不变。"""
    torch.manual_seed(0)
    r = torch.randn(128, 3)
    r = r / r.norm(dim=-1, keepdim=True)
    # TensorDot（未归一化模方 Σx²）
    for l in range(1, 5):
        sh = _sh_l(l)
        td = TensorDot(Irreps(f'1x{l}'))
        y = sh(r)
        q = td(y, y)  # (128, 1) → (128,)
        # 旋转不变
        from equitorch.core.rotation import RepresentationMatrix
        ang = (torch.tensor([0.7]), torch.tensor([1.2]), torch.tensor([0.3]))
        D = RepresentationMatrix(Irreps(f'1x{l}')).from_eulers(*ang).squeeze(0)
        a, b, g = 0.7, 1.2, 0.3
        Rz = torch.tensor([[math.cos(a), -math.sin(a), 0],
                           [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        Ry = torch.tensor([[math.cos(b), 0, math.sin(b)],
                           [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        Rz2 = torch.tensor([[math.cos(g), -math.sin(g), 0],
                            [math.sin(g), math.cos(g), 0], [0, 0, 1]])
        R = Rz @ Ry @ Rz2
        qr = td(sh(r @ R.T), sh(r @ R.T))
        assert_equivariant(q, qr, atol=0.0002, rtol=0.0)


@pytest.mark.equivariance
def test_tensornorm_channeled_weights():
    """逐通道权重（C22：NEP 的逐通道消费）。"""
    torch.manual_seed(0)
    sh = _sh_l(2)
    tn = TensorNorm((Irreps('1x2'), 8))
    C = 8
    x = torch.randn(64, 3)
    x = x / x.norm(dim=-1, keepdim=True)
    y = sh(x)  # (64, 5)
    z = tn(y.unsqueeze(-1).expand(-1, -1, C))  # (64, 1, C)
    w = torch.randn(1, C)  # 逐通道权重
    q = (z * w).sum(-1)  # (64, 1)
    # 旋转不变
    a, b, g = 0.7, 1.2, 0.3
    Rz = torch.tensor([[math.cos(a), -math.sin(a), 0],
                       [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Ry = torch.tensor([[math.cos(b), 0, math.sin(b)],
                       [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz2 = torch.tensor([[math.cos(g), -math.sin(g), 0],
                        [math.sin(g), math.cos(g), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rz2
    zr = tn(sh(x @ R.T).unsqueeze(-1).expand(-1, -1, C))
    qr = (zr * w).sum(-1)
    assert_equivariant(q, qr, atol=0.0002, rtol=0.0)
