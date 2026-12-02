"""Tests for Irrep, Irreps, SO2RealIrreps, ChanneledIrreps, Layout."""

import warnings
import pytest
from equitorch import Irrep
from equitorch import Irreps
from equitorch import SO2Irrep
from equitorch import SO2RealIrreps
from equitorch import ChanneledIrreps
from equitorch import channeled_coerce

class TestIrrep:
    @pytest.mark.unit
    def test_basic(self):
        ir = Irrep(0, 1)
        assert repr(ir) == '0e'
        assert ir.dim == 1
        assert ir.parity_str == 'e'
        assert Irrep(1, -1).parity_str == 'o'

    @pytest.mark.unit
    def test_no_parity(self):
        ir = Irrep(2, None)
        assert repr(ir) == '2'
        assert ir.parity_str == ''

    @pytest.mark.unit
    def test_eq_hash(self):
        assert Irrep(1, -1) == Irrep(1, -1)
        assert hash(Irrep(1, -1)) == hash(Irrep(1, -1))
        assert Irrep(1, 1) != Irrep(1, -1)

    @pytest.mark.unit
    def test_sort(self):
        # 2026-08-14：同 l 时 e(+1) < o(-1)（e 在前，用户确认）；None 最后
        assert Irrep(0, 1) < Irrep(1, 1)
        assert Irrep(1, 1) < Irrep(1, -1)  # e < o
        assert Irrep(1, -1) < Irrep(2, 1)
        assert Irrep(0, 1) < Irrep(0, None)

    @pytest.mark.unit
    def test_invalid(self):
        with pytest.raises(ValueError):
            Irrep(-1, 1)
        with pytest.raises(ValueError):
            Irrep(0, 2)  # invalid parity
        with pytest.raises(ValueError):
            Irrep(0, 0)  # 0/1 编码已废弃（2026-08-10）


class TestIrreps:
    @pytest.mark.unit
    def test_string_parse(self):
        ir = Irreps('4x0e + 3x1o + 1x2e')
        assert ir.dim == 4*1 + 3*3 + 1*5  # 18
        assert len(ir) == 3

    @pytest.mark.unit
    def test_iteration(self):
        ir = Irreps('4x0e + 3x1o')
        items = list(ir)
        assert items[0] == (4, Irrep(0, 1))
        assert items[1] == (3, Irrep(1, -1))

    @pytest.mark.unit
    def test_get_mul(self):
        ir = Irreps('4x0e + 3x1o')
        assert ir.get_mul(0, 1) == 4
        assert ir.get_mul(1, -1) == 3
        assert ir.get_mul(2, 1) == 0

    @pytest.mark.unit
    def test_sort_warning(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            Irreps('3x1o + 2x0e')
            assert len(w) == 1

    @pytest.mark.unit
    def test_collection_no_warning(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            Irreps([(3, (1, -1)), (2, (0, 1))])
            assert len(w) == 0

    @pytest.mark.unit
    def test_merge_duplicates(self):
        ir = Irreps([(2, Irrep(0, 1)), (3, Irrep(0, 1))])
        assert str(ir) == '5x0e'

    @pytest.mark.unit
    def test_parity_mixing_error(self):
        with pytest.raises(ValueError):
            Irreps('1x0e + 1x1')

    @pytest.mark.unit
    def test_index_functions(self):
        ir = Irreps('4x0e + 3x1o')
        segs = ir.irrep_segments()
        assert segs == [(0, 4), (4, 13)]
        orders = ir.element_orders()
        # 4x0e: [0,0,0,0], 3x1o: [-1,-1,-1,0,0,0,1,1,1]
        assert orders == [0,0,0,0, -1,-1,-1, 0,0,0, 1,1,1]
        assert ir.slices() == [slice(0, 4), slice(4, 13)]

    @pytest.mark.unit
    def test_add_mul(self):
        a = Irreps('1x0e') + Irreps('2x1o')
        assert str(a) == '1x0e + 2x1o'
        b = 3 * Irreps('1x0e + 2x1o')
        assert str(b) == '3x0e + 6x1o'
        # __mul__（右乘）：每块 mul 乘标量（base mul → 真 mul 换算）
        # 2026-08-14：同 l 时 e<o——'2x0o+2x0e...' 构造后排序为 e 在前
        c = Irreps('2x0o+2x0e+3x1o+3x1e') * 16
        assert str(c) == '32x0e + 32x0o + 48x1e + 48x1o'
        assert c == Irreps('2x0o+2x0e+3x1o+3x1e') * 16

    @pytest.mark.unit
    def test_filter(self):
        ir = Irreps('1x0e + 2x1o + 3x2e')
        assert str(ir.filter(lmax=1)) == '1x0e + 2x1o'

    @pytest.mark.unit
    def test_has_parity(self):
        assert Irreps('1x0e').has_parity
        assert not Irreps('1x0').has_parity


class TestSO2RealIrreps:
    @pytest.mark.unit
    def test_basic(self):
        ir = SO2Irrep(0)
        assert repr(ir) == '0'
        assert ir.dim == 1
        assert SO2Irrep(1).dim == 2

    @pytest.mark.unit
    def test_parse(self):
        so2 = SO2RealIrreps('2x0 + 3x1 + 3x2')
        assert so2.dim == 2*1 + 3*2 + 3*2  # 14
        assert so2.mmax == 2
        assert so2.ms == [0, 1, 2]

    @pytest.mark.unit
    def test_iteration(self):
        so2 = SO2RealIrreps('2x0 + 3x1')
        items = list(so2)
        assert items == [(2, SO2Irrep(0)), (3, SO2Irrep(1))]

    @pytest.mark.unit
    def test_index_functions(self):
        so2 = SO2RealIrreps('2x0 + 3x1')
        orders = so2.element_orders()
        # 2x0: [0,0], 3x1: cos=[1,1,1], sin=[-1,-1,-1]
        assert orders == [0, 0, 1, 1, 1, -1, -1, -1]
        mus = so2.element_mus()
        assert mus == [0, 0, 0, 0, 0, 1, 1, 1]


class TestChanneledIrreps:
    @pytest.mark.unit
    def test_construction(self):
        ci = ChanneledIrreps(Irreps('4x0e + 4x1o'), 32)
        assert ci.num_channels == 32
        ir, c = ci
        assert str(ir) == '4x0e + 4x1o'
        assert c == 32

    @pytest.mark.unit
    def test_coerce(self):
        ci = channeled_coerce(('4x0e + 4x1o', 8))
        assert ci.num_channels == 8
        # passthrough
        assert channeled_coerce(ci) is ci

    @pytest.mark.unit
    def test_invalid_channels(self):
        with pytest.raises(ValueError):
            channeled_coerce(('4x0e', 0))

    @pytest.mark.unit
    def test_so2_channeled(self):
        ci = ChanneledIrreps(SO2RealIrreps('2x0 + 3x1'), 8)
        assert ci.num_channels == 8

