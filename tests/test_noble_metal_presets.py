"""Noble-metal presets (Johnson and Christy 1972 gold / silver) and the n, k table helpers.

Reference values are computed here from the published rows (n, k as printed in Phys. Rev. B 6, 4370), not
read back through the module, so a transcription or a convention slip (eps = (n - i k)^2, n and k swapped,
micrometres taken as metres) fails."""

import numpy as np
import pytest

from dynameta.materials.material import Material
from dynameta.materials.noble_metal_presets import (AG_JOHNSON_CHRISTY, AU_JOHNSON_CHRISTY, JOHNSON_CHRISTY_RANGE_M,
                                                    gold_johnson_christy, load_nk_table, silver_johnson_christy,
                                                    tabulated_nk_material)
from dynameta.materials.optical_model import TabulatedOptical


def _eps(n, k):
    # independent arithmetic: (n + i k)^2 = n^2 - k^2 + 2 i n k
    return complex(n * n - k * k, 2.0 * n * k)


def test_gold_on_table_rows():
    au = gold_johnson_christy()
    assert isinstance(au, Material) and au.is_metal and au.name == "Au"
    assert isinstance(au.optical, TabulatedOptical)
    # rows of the published table: 1.0880 um (n 0.27, k 7.150), 0.5486 um (0.43, 2.455), 0.1879 um (1.28, 1.188)
    for lam_um, n, k in ((1.0880, 0.27, 7.150), (0.5486, 0.43, 2.455), (0.1879, 1.28, 1.188), (1.9370, 0.92, 13.78)):
        # 1e-12 relative: at a row the interpolation weight is exactly 1, only float rounding remains
        assert np.isclose(au.eps(lam_um * 1e-6), _eps(n, k), rtol=1e-12, atol=0.0)
    assert np.isclose(au.eps(1.0880e-6), -51.0496 + 3.861j, rtol=1e-12)


def test_gold_between_rows_is_linear_in_eps():
    au = gold_johnson_christy()
    # 1.0 um lies between the 0.9840 um (0.22, 6.350) and 1.0880 um (0.27, 7.150) rows
    w = (1.0 - 0.9840) / (1.0880 - 0.9840)
    ref = (1.0 - w) * _eps(0.22, 6.350) + w * _eps(0.27, 7.150)
    assert np.isclose(au.eps(1.0e-6), ref, rtol=1e-12)
    # 0.55 um between 0.5486 (0.43, 2.455) and 0.5821 (0.29, 2.863)
    w = (0.55 - 0.5486) / (0.5821 - 0.5486)
    ref = (1.0 - w) * _eps(0.43, 2.455) + w * _eps(0.29, 2.863)
    assert np.isclose(au.eps(0.55e-6), ref, rtol=1e-12)
    # vectorised call agrees with the scalar calls
    lams = np.array([0.55e-6, 1.0e-6])
    assert np.allclose(au.eps(lams), [au.eps(0.55e-6), au.eps(1.0e-6)], rtol=1e-14, atol=0.0)


def test_silver_rows_and_name():
    ag = silver_johnson_christy(name="silver")
    assert ag.is_metal and ag.name == "silver"
    for lam_um, n, k in ((1.0880, 0.04, 7.795), (0.6595, 0.05, 4.483), (0.3315, 0.17, 0.829)):
        assert np.isclose(ag.eps(lam_um * 1e-6), _eps(n, k), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("table,factory", [(AU_JOHNSON_CHRISTY, gold_johnson_christy),
                                           (AG_JOHNSON_CHRISTY, silver_johnson_christy)])
def test_tables_are_well_formed(table, factory):
    assert table.shape == (49, 3)
    assert np.all(np.diff(table[:, 0]) > 0.0)                     # strictly increasing wavelength grid
    assert np.all(table[:, 1] > 0.0) and np.all(table[:, 2] > 0.0)
    assert not table.flags.writeable
    assert np.isclose(table[0, 0] * 1e-6, JOHNSON_CHRISTY_RANGE_M[0], rtol=1e-12)
    assert np.isclose(table[-1, 0] * 1e-6, JOHNSON_CHRISTY_RANGE_M[1], rtol=1e-12)
    m = factory()
    lam = np.linspace(JOHNSON_CHRISTY_RANGE_M[0], JOHNSON_CHRISTY_RANGE_M[1], 2001)
    eps = m.eps(lam)
    assert np.all(eps.imag > 0.0)                                 # passive (loss) everywhere on the table
    # the metals are metallic (Re eps < 0) over the whole near infrared
    assert np.all(eps[lam > 0.7e-6].real < 0.0)


@pytest.mark.parametrize("lam", [0.18e-6, 1.95e-6, 3.0e-6])
def test_off_table_raises(lam):
    with pytest.raises(ValueError, match="outside the tabulated range"):
        gold_johnson_christy().eps(lam)


def test_tabulated_nk_material_round_trip():
    lam = np.array([1.6e-6, 1.2e-6, 1.4e-6])                      # unsorted on purpose
    n = np.array([2.0, 2.2, 2.1])
    k = np.array([0.0, 0.02, 0.01])
    m = tabulated_nk_material("film", lam, n, k)
    assert m.name == "film" and not m.is_metal
    for L, nn, kk in zip(lam, n, k):
        assert np.isclose(m.eps(L), _eps(nn, kk), rtol=1e-14, atol=0.0)
    assert tabulated_nk_material("m", lam, n, k, is_metal=True).is_metal
    with pytest.raises(ValueError):
        m.eps(1.7e-6)


@pytest.mark.parametrize("bad", [
    dict(wavelength_m=[1e-6, 1e-6], n=[1, 1], k=[0, 0]),          # duplicate rows
    dict(wavelength_m=[1e-6, 2e-6], n=[1, 1], k=[0, -0.1]),       # active (k < 0)
    dict(wavelength_m=[1000.0, 2000.0], n=[1, 1], k=[0, 0]),      # nm passed as metres
    dict(wavelength_m=[1e-6], n=[1], k=[0]),                      # one row
    dict(wavelength_m=[1e-6, 2e-6], n=[1, 1], k=[0]),             # length mismatch
    dict(wavelength_m=[1e-6, 2e-6], n=[1, np.nan], k=[0, 0]),     # non-finite
])
def test_tabulated_nk_material_refusals(bad):
    with pytest.raises(ValueError):
        tabulated_nk_material("x", **bad)


@pytest.mark.parametrize("lam", [
    [0.4, 0.8],             # micrometres passed as metres: below 1 m, the case the old guard missed
    [1.2, 1.6],
    [400.0, 800.0],         # nanometres passed as metres
    [2e-2, 3e-2],           # above 1 cm
    [4e-16, 8e-16],         # metres scaled twice (um -> m applied to a table already in m)
])
def test_tabulated_nk_material_refuses_wrong_wavelength_units(lam):
    with pytest.raises(ValueError, match="METRES"):
        tabulated_nk_material("x", lam, [1.0, 1.0], [0.0, 0.0])


def test_tabulated_nk_material_accepts_the_optical_window():
    m = tabulated_nk_material("x", [1e-9, 1e-2], [1.0, 2.0], [0.0, 0.0])        # both edges included
    assert np.isclose(m.eps(1e-2), 4.0)
    tabulated_nk_material("far_ir", [1.2e-7, 1.25e-4], [1.0, 2.0], [0.0, 0.1])  # a far-infrared table end


def test_load_nk_table(tmp_path):
    p = tmp_path / "film.txt"
    p.write_text("# wavelength_nm  n  k  extra\n1200 2.2 0.02 9\n1400 2.1 0.01 9\n\n1600 2.0 0.0 9\n",
                 encoding="ascii")
    lam, n, k = load_nk_table(str(p), wavelength_unit_m=1e-9)
    assert np.allclose(lam, [1.2e-6, 1.4e-6, 1.6e-6], rtol=1e-15)
    assert np.array_equal(n, [2.2, 2.1, 2.0]) and np.array_equal(k, [0.02, 0.01, 0.0])
    m = tabulated_nk_material("film", lam, n, k)
    assert np.isclose(m.eps(1.4e-6), _eps(2.1, 0.01), rtol=1e-14)
    # reordered / two-column use
    lam2, n2, k2 = load_nk_table(str(p), wavelength_unit_m=1e-9, columns=(0, 1))
    assert np.array_equal(k2, np.zeros(3)) and np.array_equal(n2, n)
    c = tmp_path / "film.csv"
    c.write_text("k,n,lambda_um\n0.02,2.2,1.2\n0.01,2.1,1.4\n", encoding="ascii")
    lam3, n3, k3 = load_nk_table(str(c), wavelength_unit_m=1e-6, columns=(2, 1, 0), delimiter=",", comments="k,")
    assert np.allclose(lam3, [1.2e-6, 1.4e-6], rtol=1e-15) and np.array_equal(k3, [0.02, 0.01])
    with pytest.raises(ValueError):
        load_nk_table(str(p), wavelength_unit_m=0.0)


@pytest.mark.parametrize("cols", [(0, 0, 1), (0, 1, 1), (2, 2)])
def test_load_nk_table_refuses_repeated_columns(tmp_path, cols):
    p = tmp_path / "film.txt"
    p.write_text("1200 2.2 0.02\n1400 2.1 0.01\n", encoding="ascii")
    with pytest.raises(ValueError, match="same file column twice"):
        load_nk_table(str(p), wavelength_unit_m=1e-9, columns=cols)


@pytest.mark.parametrize("text,kw", [("", {}), ("# header only\n\n", {}), ("k,n,lambda\n", dict(comments="k,")),
                                     ("% a\n# b\n", dict(comments=("%", "#")))])
def test_load_nk_table_empty_file_is_a_clear_error(tmp_path, text, kw):
    # numpy's loadtxt warns (UserWarning, an error under this repo's filterwarnings) on an empty input;
    # the helper must refuse first, with its own message
    p = tmp_path / "empty.txt"
    p.write_text(text, encoding="ascii")
    with pytest.raises(ValueError, match="no data rows"):
        load_nk_table(str(p), wavelength_unit_m=1e-9, **kw)


def test_load_nk_table_single_row(tmp_path):
    p = tmp_path / "one.txt"
    p.write_text("1550 1.44 0\n", encoding="ascii")
    lam, n, k = load_nk_table(str(p), wavelength_unit_m=1e-9)
    assert lam.shape == (1,) and np.isclose(lam[0], 1.55e-6) and n[0] == 1.44 and k[0] == 0.0
