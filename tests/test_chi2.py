"""The dimension-neutral chi(2) tensor (dynameta.optics.chi2): kind, masks, rotations / mirrors, the
in-plane isotropic average, the versioned JSON file format, the three-column spectrum readers and the
constructor's immutability / input checks.  Pure numpy;
no ngsolve.  Reference values are built independently (explicit index arithmetic, closed-form
projections), not by calling the transform under test a second way."""

import json
import math

import numpy as np
import pytest

from dynameta.optics import chi2 as chi2_mod
from dynameta.optics.chi2 import SCHEMA, Chi2Tensor, from_spectrum_directory, load_chi2_spectrum

_AX = {"x": 0, "y": 1, "z": 2}
_KEYS = [a + b + c for a in "xyz" for b in "xyz" for c in "xyz"]


def _random(seed=0, symmetric=False, n=None):
    rng = np.random.default_rng(seed)
    shape = (3, 3, 3) if n is None else (n, 3, 3, 3)
    T = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    if symmetric:
        T = 0.5 * (T + np.swapaxes(T, -1, -2))
    return T


def _el(T, key):
    return T[..., _AX[key[0]], _AX[key[1]], _AX[key[2]]]


# ---------------------------------------------------------------------------------------------
# the move out of shg_gap2d
# ---------------------------------------------------------------------------------------------
def test_shg_gap2d_reexports_the_same_objects():
    from dynameta.optics import shg_gap2d               # ngsolve is behind a LazyModule: no import here
    assert shg_gap2d.Chi2Tensor is Chi2Tensor
    assert shg_gap2d.load_chi2_spectrum is chi2_mod.load_chi2_spectrum
    assert shg_gap2d.photon_energy_eV is chi2_mod.photon_energy_eV


# ---------------------------------------------------------------------------------------------
# kind
# ---------------------------------------------------------------------------------------------
def test_kind_is_optional_validated_and_carried():
    assert Chi2Tensor(np.zeros((3, 3, 3))).kind is None and Chi2Tensor(np.zeros((3, 3, 3))).unit is None
    t = Chi2Tensor.from_components({"zzz": 1e-21, "xxz": 2e-21}, kind="sheet")
    assert t.kind == "sheet" and t.unit == "m^2/V"
    assert Chi2Tensor.from_components({"zzz": 1e-12}, kind="bulk").unit == "m/V"
    for u in (t.rotated(0.3), t.rotated_about("x", 0.2), t.mirrored("y"), t.mirrored_z(), t.only("zzz"),
              t.without("zzz"), t.inplane_isotropic(), t.scaled(2.0), t.energy_shifted(0.1)):
        assert u.kind == "sheet"
    with pytest.raises(ValueError):
        Chi2Tensor(np.zeros((3, 3, 3)), kind="surface")
    # the existing positional / keyword behaviour is unchanged
    T = _random(1)
    assert np.array_equal(Chi2Tensor(T, label="a").at(), T) and Chi2Tensor(T, label="a").label == "a"


# ---------------------------------------------------------------------------------------------
# only / without / components
# ---------------------------------------------------------------------------------------------
def test_only_and_without_partition_the_tensor():
    T = _random(2, n=4)
    t = Chi2Tensor(T, energies_eV=[0.5, 1.0, 1.5, 2.0], kind="bulk")
    a, b = t.only("zzz", "xxz", "ZXY"), t.without("zzz", "xxz", "zxy")
    assert np.array_equal(a.values + b.values, T)
    kept = {"zzz", "xxz", "xzx", "zxy", "zyx"}                      # each key also covers its j<->k partner
    for key in _KEYS:
        if key in kept:
            assert np.array_equal(_el(a.values, key), _el(T, key)) and not np.any(_el(b.values, key))
        else:
            assert np.array_equal(_el(b.values, key), _el(T, key)) and not np.any(_el(a.values, key))
    with pytest.raises(ValueError):
        t.only("xq")
    with pytest.raises(ValueError):
        t.without()


def test_components():
    t = Chi2Tensor.from_components({"zzz": 3.0, "xxz": 1e-3, "zxx": 2.0 + 1j}, kind="sheet")
    c = t.components()
    assert c == {"xxz": 1e-3, "xzx": 1e-3, "zxx": 2.0 + 1j, "zzz": 3.0}
    assert list(c) == sorted(c)                                     # x, y, z order
    assert t.components(tol=0.01) == {"zxx": 2.0 + 1j, "zzz": 3.0}
    td = Chi2Tensor(np.stack([t.values, 2 * t.values]), energies_eV=[1.0, 2.0])
    assert np.isclose(td.components(1.5)["zzz"], 4.5)
    with pytest.raises(ValueError):
        td.components()                                             # a dispersive tensor needs an energy


# ---------------------------------------------------------------------------------------------
# rotations and mirrors
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("axis", ["x", "y", "z", (1.0, -2.0, 0.5)])
def test_full_turn_is_identity(axis):
    t = Chi2Tensor(_random(3))
    # 1e-12: einsum of three cos(2 pi) ~ 1 - 1e-16 rotations of O(1) entries
    assert np.allclose(t.rotated_about(axis, 2.0 * math.pi).values, t.values, atol=1e-12, rtol=0.0)
    # composition: a + b about one axis is the sum of the angles
    ab = t.rotated_about(axis, 0.4).rotated_about(axis, 1.1)
    assert np.allclose(ab.values, t.rotated_about(axis, 1.5).values, atol=1e-12, rtol=0.0)


def test_rotation_direction_and_invariant_axis():
    # active rotation: +90 deg about x carries y to z, so a pure 'yyy' crystal becomes 'zzz' in the lab
    t = Chi2Tensor.from_components({"yyy": 1.0})
    assert np.allclose(t.rotated_about("x", 0.5 * math.pi).values, Chi2Tensor.from_components({"zzz": 1.0}).values,
                       atol=1e-15)
    # +90 deg about z carries x to y (the convention of the existing rotated())
    assert np.isclose(Chi2Tensor.from_components({"xxx": 5.0}).rotated(0.5 * math.pi).at()[1, 1, 1], 5.0)
    # n (x) n (x) n is invariant under any rotation about n
    n = np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    inv = Chi2Tensor(np.einsum("i,j,k->ijk", n, n, n))
    assert np.allclose(inv.rotated_about(tuple(n * 3.0), 0.77).values, inv.values, atol=1e-15)
    # rotated() is rotated_about('z')
    T = _random(4)
    c, s = math.cos(0.3), math.sin(0.3)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(Chi2Tensor(T).rotated(0.3).values, np.einsum("ia,jb,kc,abc->ijk", R, R, R, T), atol=1e-14)
    with pytest.raises(ValueError):
        Chi2Tensor(T).rotated_about("w", 1.0)
    with pytest.raises(ValueError):
        Chi2Tensor(T).rotated_about((0.0, 0.0, 0.0), 1.0)


def test_mirrors():
    T = _random(5, n=3)
    t = Chi2Tensor(T, energies_eV=[1.0, 2.0, 3.0])
    assert np.array_equal(t.mirrored("z").values, t.mirrored_z().values)
    for ax in "xyz":
        m = t.mirrored(ax).values
        for key in _KEYS:
            sign = (-1.0) ** key.count(ax)                          # odd number of that index flips
            assert np.array_equal(_el(m, key), sign * _el(T, key))
        assert np.array_equal(t.mirrored(ax).mirrored(ax).values, T)
    with pytest.raises(ValueError):
        t.mirrored("q")


# ---------------------------------------------------------------------------------------------
# in-plane isotropic average
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("symmetric", [False, True])
def test_inplane_isotropic_keeps_exactly_the_cinf_elements(symmetric):
    T = _random(6, symmetric=symmetric)
    A = Chi2Tensor(T).inplane_isotropic().values
    e = lambda k: _el(T, k)                                         # noqa: E731
    # the average is the orthogonal projection onto the rotation-invariant (C_inf) subspace; its basis
    # vectors and the projection coefficients <T, v> / <v, v>:
    expect = {
        "zzz": e("zzz"),
        "zxx": 0.5 * (e("zxx") + e("zyy")), "zyy": 0.5 * (e("zxx") + e("zyy")),
        "xxz": 0.5 * (e("xxz") + e("yyz")), "yyz": 0.5 * (e("xxz") + e("yyz")),
        "xzx": 0.5 * (e("xzx") + e("yzy")), "yzy": 0.5 * (e("xzx") + e("yzy")),
        # the CHIRAL (C_inf but not C_inf-v) pairs: kept as half their difference
        "xyz": 0.5 * (e("xyz") - e("yxz")), "yxz": -0.5 * (e("xyz") - e("yxz")),
        "xzy": 0.5 * (e("xzy") - e("yzx")), "yzx": -0.5 * (e("xzy") - e("yzx")),
        "zxy": 0.5 * (e("zxy") - e("zyx")), "zyx": -0.5 * (e("zxy") - e("zyx")),
    }
    for key in _KEYS:
        # 1e-13: a 24-term sum of O(1) products of cos/sin
        assert np.isclose(_el(A, key), expect.get(key, 0.0), atol=1e-13, rtol=0.0), key
    for key in ("xxx", "xyy", "xzz", "yyy", "yxx", "yzz", "zzx", "zxz"):
        assert abs(_el(A, key)) < 1e-13
    if symmetric:                                                   # chi_zxy = chi_zyx kills the z-chiral pair
        assert abs(_el(A, "zxy")) < 1e-13
    # invariant under any further rotation about z
    assert np.allclose(Chi2Tensor(A).rotated(0.7).values, A, atol=1e-13)


# ---------------------------------------------------------------------------------------------
# file format
# ---------------------------------------------------------------------------------------------
def test_file_round_trip_constant(tmp_path):
    # arbitrary values with full-precision digits (the round trip must be EXACT)
    t = Chi2Tensor.from_components({"zzz": -3.141592653e-21 + 1e-25j, "zxx": 1.2e-22, "xxz": 2.71e-21 / 3.0},
                                   kind="sheet", label="demo slab")
    p = tmp_path / "t.json"
    prov = {"code": "test", "functional": "PBE", "date": "2026-12-12", "notes": "constant [1,  2]"}
    t.to_file(str(p), provenance=prov)
    u = Chi2Tensor.from_file(str(p))
    assert np.array_equal(u.values, t.values)                       # EXACT
    assert u.kind == "sheet" and u.label == t.label and not u.is_dispersive and u.energy_shift_eV == 0.0
    assert u.provenance == prov
    doc = json.loads(p.read_text(encoding="ascii"))
    assert doc["schema"] == SCHEMA and doc["unit"] == "m^2/V" and doc["energy_eV"] is None
    assert set(doc["components"]) == {"zzz", "zxx", "xxz", "xzx"}   # all-zero elements omitted
    # rewriting a read tensor keeps its provenance; a transform drops it
    q = tmp_path / "u.json"
    u.to_file(str(q))
    assert Chi2Tensor.from_file(str(q)).provenance == prov
    assert u.rotated(0.1).provenance is None


def test_file_round_trip_dispersive(tmp_path):
    E = np.linspace(0.0, 10.0, 334)
    T = _random(7, n=E.size) * 1e-12
    T[:, 0, 0, 0] = 0.0                                             # an all-zero element is omitted ...
    t = Chi2Tensor(T, energies_eV=E, kind="bulk", label="AlN").energy_shifted(-0.25)
    p = tmp_path / "d.json"
    t.to_file(str(p), provenance={"code": "x", "version": 1})
    text = p.read_text(encoding="ascii")
    doc = json.loads(text)
    assert "xxx" not in doc["components"] and len(doc["components"]) == 26
    assert len(text.splitlines()) < 150                             # one line per number list
    u = Chi2Tensor.from_file(str(p))
    assert np.array_equal(u.values, t.values) and np.array_equal(u.energies_eV, E)      # ... and comes back zero
    assert u.energy_shift_eV == -0.25 and u.kind == "bulk" and u.label == "AlN"
    assert np.array_equal(u.at(1.234), t.at(1.234))


def _rewrite(src, dst, **changes):
    doc = json.loads(src.read_text(encoding="ascii"))
    doc.update(changes)
    dst.write_text(json.dumps(doc), encoding="ascii")


@pytest.mark.parametrize("changes,match", [
    (dict(schema="dynameta.chi2/2"), "reads only"),
    (dict(schema="someone.else/1"), "unknown schema"),
    (dict(unit="m/V"), "does not match kind"),
    (dict(kind="bulk"), "does not match kind"),
    (dict(kind=None), "does not match kind"),
    (dict(kind="surface"), "kind must be"),
    (dict(convention="Boyd"), "convention"),
    (dict(axes={"surface_normal": "x"}), "axes"),
    (dict(components={"xxq": {"re": 1.0, "im": 0.0}}), "unknown component"),
    (dict(components={"xxx": {"re": [1.0, 2.0], "im": [0.0, 0.0]}}), "shape"),
])
def test_file_refusals(tmp_path, changes, match):
    src = tmp_path / "ok.json"
    Chi2Tensor.from_components({"zzz": 1e-21}, kind="sheet").to_file(str(src))
    bad = tmp_path / "bad.json"
    _rewrite(src, bad, **changes)
    with pytest.raises(ValueError, match=match):
        Chi2Tensor.from_file(str(bad))


def test_file_write_refusals(tmp_path):
    T = np.zeros((3, 3, 3), dtype=complex)
    T[2, 2, 2] = np.nan
    with pytest.raises(ValueError):
        Chi2Tensor(T).to_file(str(tmp_path / "nan.json"))
    with pytest.raises(TypeError):
        Chi2Tensor.from_components({"zzz": 1.0}).to_file(str(tmp_path / "p.json"), provenance={"f": object()})
    # kind None round-trips with a null unit
    Chi2Tensor.from_components({"zzz": 1.0}).to_file(str(tmp_path / "n.json"))
    assert Chi2Tensor.from_file(str(tmp_path / "n.json")).kind is None


def test_file_read_refuses_non_finite_numbers(tmp_path):
    src = tmp_path / "ok.json"
    E = [1.0, 2.0]
    Chi2Tensor(np.ones((2, 3, 3, 3)) * 1e-21, energies_eV=E, kind="sheet").to_file(str(src))
    text = src.read_text(encoding="ascii")
    # hand-written files: Python's json writes these constants, to_file never does
    for bad_text in (text.replace('"energy_eV": [1.0, 2.0]', '"energy_eV": [1.0, NaN]'),
                     text.replace('"energy_eV": [1.0, 2.0]', '"energy_eV": [1.0, Infinity]'),
                     text.replace('"energy_shift_eV": 0.0', '"energy_shift_eV": -Infinity')):
        assert bad_text != text
        bad = tmp_path / "bad.json"
        bad.write_text(bad_text, encoding="ascii")
        with pytest.raises(ValueError, match="non-finite"):
            Chi2Tensor.from_file(str(bad))
    # a literal that overflows to inf is refused too
    big = tmp_path / "big.json"
    doc = json.loads(text)
    doc["components"] = {"zzz": {"re": [1e-21, 1e-21], "im": [0.0, 0.0]}}
    big.write_text(json.dumps(doc).replace("1e-21", "1e999", 1), encoding="ascii")
    with pytest.raises(ValueError, match="non-finite"):
        Chi2Tensor.from_file(str(big))


def test_file_read_is_utf8(tmp_path):
    src = tmp_path / "ok.json"
    Chi2Tensor.from_components({"zzz": 1e-21}, kind="sheet").to_file(str(src))
    doc = json.loads(src.read_text(encoding="ascii"))
    doc["label"] = "\u00c5ngstr\u00f6m film"
    doc["provenance"] = {"notes": "\u00b5m grains"}
    u8 = tmp_path / "u8.json"
    u8.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")   # raw non-ASCII bytes
    t = Chi2Tensor.from_file(str(u8))
    assert t.label == "\u00c5ngstr\u00f6m film" and t.provenance == {"notes": "\u00b5m grains"}


def test_convention_refusal_says_divide_by_two(tmp_path):
    src = tmp_path / "ok.json"
    Chi2Tensor.from_components({"zzz": 1e-21}, kind="sheet").to_file(str(src))
    bad = tmp_path / "bad.json"
    _rewrite(src, bad, convention="Boyd")
    with pytest.raises(ValueError, match=r"TWICE this library's chi.*divide it by 2.*chi = d"):
        Chi2Tensor.from_file(str(bad))


# ---------------------------------------------------------------------------------------------
# immutability and constructor checks
# ---------------------------------------------------------------------------------------------
def test_tensor_is_immutable():
    T = _random(8, n=3)
    E = np.array([1.0, 2.0, 3.0])
    T0, E0 = T.copy(), E.copy()
    t = Chi2Tensor(T, energies_eV=E)
    T[...] = 0.0                                                    # the caller's arrays ...
    E[:] = [5.0, 6.0, 7.0]
    assert np.array_equal(t.values, T0) and np.array_equal(t.energies_eV, E0)     # ... are not the tensor's
    v, e, a = t.values, t.energies_eV, t.at(1.5)
    v[...] = 0.0
    e[:] = 0.0
    a[...] = 0.0
    assert np.array_equal(t.values, T0) and np.array_equal(t.energies_eV, E0)
    assert np.allclose(t.at(1.5), 0.5 * (T0[0] + T0[1]), rtol=1e-14, atol=1e-15)   # interp round-off
    with pytest.raises(ValueError):                                 # the stored arrays are read-only
        t._T[0, 0, 0, 0] = 1.0
    with pytest.raises(ValueError):
        t._E[0] = 0.0
    c = Chi2Tensor(_random(9))
    c0 = c.values
    c.at()[...] = 0.0
    assert np.array_equal(c.values, c0)
    # every transform returns independent data that still works
    for u in (t.energy_shifted(0.1), t.rotated(0.3), t.rotated_about("x", 0.2), t.mirrored("y"),
              t.only("zzz"), t.without("zzz"), t.inplane_isotropic(), t.scaled(2.0)):
        assert u._T is not t._T and not np.shares_memory(u._T, t._T)
        assert not np.shares_memory(u._E, t._E)
        assert u.at(1.2).shape == (3, 3, 3)
    assert np.array_equal(t.energy_shifted(0.1).values, T0)


@pytest.mark.parametrize("E,match", [
    ([1.0], "at least 2"),
    ([], "at least 2"),
    ([[1.0, 2.0]], "at least 2"),
    ([1.0, np.nan], "finite"),
    ([1.0, np.inf], "finite"),
    ([2.0, 1.0], "strictly increasing"),
    ([1.0, 1.0], "strictly increasing"),
])
def test_tabulated_energy_grid_is_checked(E, match):
    n = max(np.size(E), 1)
    with pytest.raises(ValueError, match=match):
        Chi2Tensor(np.zeros((n, 3, 3, 3)), energies_eV=E)


def test_two_row_tensor_round_trips(tmp_path):
    t = Chi2Tensor(_random(10, n=2), energies_eV=[1.0, 2.0], kind="bulk")
    t.to_file(str(tmp_path / "two.json"))
    u = Chi2Tensor.from_file(str(tmp_path / "two.json"))
    assert np.array_equal(u.values, t.values) and np.array_equal(u.at(1.25), t.at(1.25))


@pytest.mark.parametrize("bad", ["xx", "abc", "xxxx", "", "x1z"])
def test_component_keys_are_validated(bad, tmp_path):
    with pytest.raises(ValueError, match=r"from_components.*" + repr(bad).replace("'", "")):
        Chi2Tensor.from_components({"zzz": 1.0, bad: 2.0})
    p = tmp_path / "s.txt"
    np.savetxt(p, np.column_stack([[1.0, 2.0], [0.0, 0.0], [1.0, 1.0]]))
    with pytest.raises(ValueError, match="from_spectrum_files"):
        Chi2Tensor.from_spectrum_files({"zzz": str(p), bad: str(p)}, unit=1.0)
    # upper case is accepted and means the same element
    assert np.array_equal(Chi2Tensor.from_components({"ZXX": 1.0}).values,
                          Chi2Tensor.from_components({"zxx": 1.0}).values)


# ---------------------------------------------------------------------------------------------
# three-column text spectra (fundamental photon energy in eV, imaginary part, real part)
# ---------------------------------------------------------------------------------------------
def _spectrum(path, E, re, im):
    np.savetxt(path, np.column_stack([E, im, re]))                 # column order: E, Im, Re


def test_load_chi2_spectrum_edge_cases(tmp_path):
    one = tmp_path / "one.txt"
    one.write_text("# E Im Re\n1.0 0.5 2.0\n", encoding="ascii")
    E, chi = load_chi2_spectrum(str(one))                           # one row is a table, not a 3-column error
    assert E.shape == (1,) and chi[0] == 2.0 + 0.5j
    with pytest.raises(ValueError, match="at least 2"):              # ... but not a tensor
        Chi2Tensor.from_spectrum_files({"zzz": str(one)}, unit=1.0)
    two_col = tmp_path / "two_col.txt"
    two_col.write_text("1.0 0.5\n2.0 0.6\n", encoding="ascii")
    with pytest.raises(ValueError, match="not a 3-column"):
        load_chi2_spectrum(str(two_col))
    for name, text in (("empty.txt", ""), ("comments.txt", "# only a header\n\n   \n")):
        f = tmp_path / name
        f.write_text(text, encoding="ascii")
        with pytest.raises(ValueError, match="no data rows"):     # and no numpy UserWarning first
            load_chi2_spectrum(str(f))


def test_from_spectrum_directory(tmp_path):
    E = np.linspace(0.0, 3.0, 31)
    _spectrum(tmp_path / "AlN_shg_zzz.txt", E, -39.0 - E, 0.1 * E)
    _spectrum(tmp_path / "AlN_shg_xxz.txt", E, -0.42 + 0 * E, 0 * E)
    _spectrum(tmp_path / "AlN_shg_xzx.txt", E, -0.68 + 0 * E, 0 * E)   # partner given: NOT overwritten
    _spectrum(tmp_path / "AlN_shg_zxx.txt", E, 2.0 + E, 0 * E)          # partner absent: mirrored onto zxx
    _spectrum(tmp_path / "TiO2_shg_xxx.txt", E, -1234.5 + 0 * E, 0 * E)  # stray file of another material
    (tmp_path / "readme.txt").write_text("units pm/V\n", encoding="ascii")
    with pytest.raises(ValueError, match="prefix"):
        from_spectrum_directory(str(tmp_path), unit=1e-12)
    with pytest.raises(ValueError, match="no 'GaN_shg"):
        from_spectrum_directory(str(tmp_path), unit=1e-12, prefix="GaN")
    t = from_spectrum_directory(str(tmp_path), unit=1e-12, prefix="AlN", kind="bulk", label="AlN")
    assert t.kind == "bulk" and t.label == "AlN" and t.is_dispersive
    T = t.at(1.5)
    assert np.isclose(T[2, 2, 2], (-40.5 + 0.15j) * 1e-12, rtol=1e-12)
    assert np.isclose(T[0, 0, 2], -0.42e-12) and np.isclose(T[0, 2, 0], -0.68e-12)
    assert np.isclose(T[2, 0, 0], 3.5e-12)
    assert T[0, 0, 0] == 0.0
    one = tmp_path / "one"
    one.mkdir()
    _spectrum(one / "ZrO2_shg_zzz.txt", E, 1.0 + 0 * E, 0 * E)
    assert np.isclose(from_spectrum_directory(str(one), unit=1e-24).at(1.0)[2, 2, 2], 1e-24)
    with pytest.raises(ValueError):
        from_spectrum_directory(str(tmp_path / "missing"), unit=1e-12)


def test_from_spectrum_directory_with_glob_characters_in_the_name(tmp_path):
    E = np.linspace(0.5, 2.0, 4)
    d = tmp_path / "run[1]"
    d.mkdir()
    _spectrum(d / "AlN_shg_zzz.txt", E, 3.0 + 0 * E, 0 * E)
    t = from_spectrum_directory(str(d), unit=1e-12)
    assert np.isclose(t.at(1.0)[2, 2, 2], 3e-12)
    d2 = tmp_path / "a*b?"                                            # legal on POSIX only
    try:
        d2.mkdir()
    except OSError:
        return
    _spectrum(d2 / "AlN_shg_zzz.txt", E, 4.0 + 0 * E, 0 * E)
    assert np.isclose(from_spectrum_directory(str(d2), unit=1e-12).at(1.0)[2, 2, 2], 4e-12)
