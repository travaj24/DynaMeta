"""2-D gap-cavity SHG (dynameta.optics.shg_gap2d): closed-form sheet radiation, energy balance,
power-law / null gates, the normal-incidence symmetry selection rule, crystal-rotation identities,
the TE second-harmonic channel, and regression pins of the module's own outputs on a reference cavity.

Oracles (all derived from Maxwell for a polarization sheet P_s in vacuum, exp(-i w t)):
  tangential sheet  P_x = P_s            ->  |H_y| = W P_s / 2                       (order 0, TM)
  normal sheet      P_z = P_s on |x|<a   ->  |H_y,(+-m)| = W p_m m G / (4 k_z,m),
                                             p_m = 2 P_s sin(m G a) / (m pi)         (order m, TM)
  y sheet           P_y = P_s            ->  |E_y| = K P_s / (2 eps0)                (order 0, TE)
with W = 2 pi c / lambda_SH, K = 2 pi / lambda_SH.  A band exists only on |x| < a (the inner source
zone), so the uniform-sheet amplitudes carry the fill factor 2 a / period.  Tolerance 1.5%: the pump
"plane wave" carries the top PML's residual reflection (R ~ 4e-5, i.e. a +-0.7% standing-wave ripple
in |E|, +-1.3% in the E^2 that drives the sheet); measured deviations are 0.4% (tangential, TE) and
0.2% (normal).
"""
import math

import numpy as np
import pytest

pytest.importorskip("ngsolve")

from dynameta.constants import C_LIGHT, EPS0, Z0                                        # noqa: E402
from dynameta.materials.material import Material, MaterialRegistry                      # noqa: E402
from dynameta.materials.optical_model import ConstantOptical, TabulatedOptical          # noqa: E402
from dynameta.optics.shg_gap2d import (BulkSource, Chi2Tensor, GapCavity2D, GapLayer,       # noqa: E402
                                        MetalSurfaceSource, SheetSource, ShgGap2D, StripSpec,
                                        load_chi2_spectrum, photon_energy_eV)

LAM = 1268e-9
# SYNTHETIC sheet tensor (m^2/V): round, illustrative values with the structure of a low-symmetry
# oxide surface (y-free subset of a crystal with a mirror plane normal to y; in-plane xxx dominant).
# Not a measured or computed material: only the selection rules and scaling laws below depend on it.
SHEET = {"xxx": -5e5 * 1e-24, "xzz": -2e4 * 1e-24, "zxx": -1e4 * 1e-24, "zzz": -5e3 * 1e-24,
         "xxz": -3e4 * 1e-24, "zzx": 6e3 * 1e-24}
# the y-indexed elements added for the rotation identities (same mirror plane: an even number of y)
SHEET_Y = {"xyy": -1e5 * 1e-24, "yxy": -4e4 * 1e-24, "zyy": 5e3 * 1e-24, "yyz": 2e3 * 1e-24}
CHI_M = 1.35e-18


def _two_point(e_w, e_2w):
    return TabulatedOptical(np.array([0.5 * LAM, LAM]), np.array([e_2w, e_w]))


def _registry():
    reg = MaterialRegistry()
    reg.add(Material("Au", _two_point(-72.94010082252865 + 6.385898077180886j,
                                      -11.822535102128565 + 1.2519680546704037j), is_metal=True))
    reg.add(Material("Ag", _two_point(-84.66083596348429 + 1.8725709087426983j,
                                      -18.360922162113535 + 0.4797161219553664j), is_metal=True))
    reg.add(Material("TiO2", _two_point(4.692013905331105, 5.035995750671187)))
    reg.add(Material("Si", ConstantOptical(3.5 ** 2)))
    reg.add(Material("PAH", ConstantOptical(1.468 ** 2)))
    reg.add(Material("PVP", ConstantOptical(1.5 ** 2)))
    reg.add(Material("vac", ConstantOptical(1.0)))
    return reg


@pytest.fixture(scope="module")
def cav():
    """The reference cavity: Si / Au 75 / TiO2 3 / PAH 1 / Ag 122x122 r8 + 3 nm PVP, period 768 nm."""
    layers = (GapLayer("au", "Au", 75e-9),
              GapLayer("gap", "TiO2", 3e-9, band_top=True, band_bottom=True),
              GapLayer("pah", "PAH", 1e-9))
    strip = StripSpec("Ag", 122e-9, 122e-9, 8e-9, "PVP", 3e-9)
    sim = ShgGap2D(GapCavity2D(768e-9, "Si", layers, strip, _registry()))
    sol = sim.solve_linear(LAM)
    return sim, sol, sim.sheet_basis(sol, "gap", "top")


@pytest.fixture(scope="module")
def vac():
    """An all-vacuum cell (every material eps = 1): the pump is the bare plane wave E_x = E0."""
    layers = (GapLayer("film", "vac", 10e-9, band_top=True),)
    strip = StripSpec("vac", 100e-9, 60e-9, 0.0, "vac", 3e-9)
    sim = ShgGap2D(GapCavity2D(800e-9, "vac", layers, strip, _registry()))
    return sim, sim.solve_linear(1200e-9)


def _c(res, m, pol="tm"):
    a = res.amps_tm if pol == "tm" else res.amps_te
    return a[int(np.where(res.orders == m)[0][0])]


# ---------------------------------------------------------------------------------------------
# tensors (pure numpy)
# ---------------------------------------------------------------------------------------------
def test_tensor_components_symmetry_and_transforms():
    t = Chi2Tensor.from_components({"xxz": 2.0, "zzz": 3.0, "xxx": 5.0})
    T = t.at()
    assert T[0, 0, 2] == 2.0 and T[0, 2, 0] == 2.0 and T[2, 2, 2] == 3.0
    assert np.allclose(t.rotated(2 * math.pi).at(), T, atol=1e-12)
    Tm = t.mirrored_z().at()
    assert np.isclose(Tm[0, 0, 2], -2.0) and np.isclose(Tm[2, 2, 2], -3.0) and np.isclose(Tm[0, 0, 0], 5.0)
    # pi rotation: components with an odd number of in-plane indices flip
    Tp = t.rotated(math.pi).at()
    assert np.isclose(Tp[0, 0, 0], -5.0) and np.isclose(Tp[2, 2, 2], 3.0) and np.isclose(Tp[0, 0, 2], 2.0)
    # x -> y under a quarter turn
    assert np.isclose(t.rotated(0.5 * math.pi).at()[1, 1, 1], 5.0)
    iso = t.inplane_isotropic()
    assert np.allclose(iso.rotated(0.7).at(), iso.at(), atol=1e-12)
    assert abs(iso.at()[0, 0, 0]) < 1e-12 and np.isclose(iso.at()[2, 2, 2], 3.0)


def test_spectrum_loader_and_dispersion(tmp_path):
    E = np.linspace(0.0, 3.0, 31)
    p = tmp_path / "X_shg_zzz.txt"
    np.savetxt(p, np.column_stack([E, 0.1 * E, 2.0 + E]))          # col2 = Im, col3 = Re
    e, chi = load_chi2_spectrum(str(p))
    assert np.allclose(chi, (2.0 + E) + 0.1j * E)
    t = Chi2Tensor.from_spectrum_files({"zzz": str(p)}, unit=1e-24)
    assert np.isclose(t.at(1.05)[2, 2, 2], (3.05 + 0.105j) * 1e-24)
    assert np.isclose(t.energy_shifted(-0.5).at(1.05)[2, 2, 2], t.at(0.55)[2, 2, 2])
    with pytest.raises(ValueError):
        t.at(3.5)
    assert np.isclose(photon_energy_eV(1239.841984e-9), 1.0, rtol=1e-6)


# ---------------------------------------------------------------------------------------------
# closed-form sheet radiation in vacuum
# ---------------------------------------------------------------------------------------------
def _vac_numbers(sim):
    lam2 = 600e-9
    a = 100e-9 / 2 + 3e-9 + sim.cavity.mesh.source_margin_m
    P = sim.cavity.period_m
    return lam2, a, P, 2 * math.pi * C_LIGHT / lam2, 2 * math.pi / lam2


def test_tangential_sheet_closed_form(vac):
    sim, sol = vac
    lam2, a, P, W, K = _vac_numbers(sim)
    chi = 1e-18
    r = sim.solve_sh(sol, {"s": SheetSource("film", Chi2Tensor.from_components({"xxx": chi}))})["s"]
    ref = W * EPS0 * chi * Z0 ** 2 / 2 * (2 * a / P)
    assert abs(abs(_c(r, 0)) - ref) < 1.5e-2 * ref
    assert r.power("te") == 0.0


def test_normal_sheet_closed_form_first_order(vac):
    sim, sol = vac
    lam2, a, P, W, K = _vac_numbers(sim)
    chi = 1e-18
    r = sim.solve_sh(sol, {"s": SheetSource("film", Chi2Tensor.from_components({"zxx": chi}))})["s"]
    G = 2 * math.pi / P
    kz = math.sqrt(K ** 2 - G ** 2)
    p1 = 2 * EPS0 * chi * Z0 ** 2 * math.sin(G * a) / math.pi
    ref = W * p1 * G / (4 * kz)
    assert abs(abs(_c(r, 1)) - ref) < 1e-2 * ref
    assert abs(abs(_c(r, -1)) - ref) < 1e-2 * ref
    assert abs(_c(r, 0)) < 1e-9 * ref                          # a normal sheet has no 0th order


def test_te_channel_closed_form(vac):
    sim, sol = vac
    lam2, a, P, W, K = _vac_numbers(sim)
    chi = 1e-18
    r = sim.solve_sh(sol, {"s": SheetSource("film", Chi2Tensor.from_components({"yxx": chi}))})["s"]
    ref = K * chi * Z0 ** 2 / 2 * (2 * a / P)
    assert abs(abs(_c(r, 0, "te")) - ref) < 1.5e-2 * ref
    assert r.power("tm") == 0.0
    # the same sheet, x-polarized, radiates the same 0th-order POWER (normal emission is isotropic
    # in the sheet's in-plane orientation)
    rx = sim.solve_sh(sol, {"s": SheetSource("film", Chi2Tensor.from_components({"xxx": chi}))})["s"]
    i0 = int(np.where(r.orders == 0)[0][0])
    assert abs(r.power_by_order("te")[i0] / rx.power_by_order("tm")[i0] - 1.0) < 5e-3


# ---------------------------------------------------------------------------------------------
# the real cavity
# ---------------------------------------------------------------------------------------------
def test_energy_balance_tm_and_te(cav):
    sim, sol, _ = cav
    assert abs(sol.R0 + sol.A + sol.T - 1.0) < 2e-3
    assert sol.A > 0.9                                         # on the gap-plasmon resonance
    te = sim.solve_linear(LAM, pol="te")
    assert abs(te.R0 + te.A + te.T - 1.0) < 2e-3
    assert te.A < 0.1                                          # no gap plasmon for E along the strip


def test_regression_pins(cav):
    """Regression pins of this module's own outputs (eta in m^2/W at 1268 nm, default mesh spec,
    band 0.1 nm), recorded 2026-12-12 on Windows 11, Python 3.14, ngsolve 6.2.2608, 2 threads:
    synthetic SHEET tensor 9.878e-19; metal chi_perp = CHI_M on the Au film face 3.716e-20, on the
    Ag strip bottom face 6.946e-20, the two coherently 5.724e-21; bulk chi_xxx = chi_zzz = 2 pm/V in
    the TiO2 4.003e-20; |E_z|/E0 max in the gap 36.01.  Tolerances 1% (2% for the Au + Ag sum, a
    partial cancellation that amplifies relative changes ~5x): every SH output is converged to 4
    digits under order 3 -> 5 and 1 -> 0.5 nm gap elements (measured 2026-12-12, Gap2DMeshSpec), so
    these catch a changed formulation, not mesh noise."""
    sim, sol, basis = cav
    r = sim.solve_sh(sol, {
        "au": MetalSurfaceSource("film:au", CHI_M),
        "ag": MetalSurfaceSource("strip:bottom", CHI_M),
        "bulk": BulkSource("gap", Chi2Tensor.from_components({"xxx": 2e-12, "zzz": 2e-12}))})
    sheet = basis.response(Chi2Tensor.from_components(SHEET).at())
    assert abs(sheet.eta() / 9.878e-19 - 1.0) < 0.01
    assert abs(r["au"].eta() / 3.716e-20 - 1.0) < 0.01
    assert abs(r["ag"].eta() / 6.946e-20 - 1.0) < 0.01
    assert abs((r["au"] + r["ag"]).eta() / 5.724e-21 - 1.0) < 0.02
    assert abs(r["bulk"].eta() / 4.003e-20 - 1.0) < 0.01
    assert abs(sim.gap_enhancement(sol, "gap")["Ez_max"] / 36.01 - 1.0) < 0.01


def test_quadratic_scaling_and_zero_chi_null(cav):
    sim, sol, basis = cav
    T = Chi2Tensor.from_components(SHEET).at()
    sol2 = sim.solve_linear(LAM, amp=2.0)
    b2 = sim.sheet_basis(sol2, "gap", "top")
    assert abs(b2.response(T).power() / basis.response(T).power() - 16.0) < 1e-6
    assert abs(b2.response(T).eta() / basis.response(T).eta() - 1.0) < 1e-9     # eta is amplitude-free
    assert basis.response(np.zeros((3, 3, 3))).power() == 0.0


def test_symmetry_selection_rule(cav):
    """Normal incidence on a mirror-symmetric cell: chi_zzz, chi_zxx, chi_xxz and the metal chi_perp
    radiate NO zeroth order; chi_xxx, chi_xzz, chi_zzx do."""
    sim, sol, basis = cav

    def order0(comp):
        r = basis.response(Chi2Tensor.from_components({comp: 1e-21}).at())
        return r.power_by_order()[int(np.where(r.orders == 0)[0][0])], r.power()

    for comp in ("zzz", "zxx", "xxz"):
        p0, ptot = order0(comp)
        assert ptot > 0.0 and p0 <= 1e-20 * ptot
    for comp in ("xxx", "xzz", "zzx"):
        p0, ptot = order0(comp)
        assert p0 > 0.05 * ptot
    m = sim.metal_basis(sol, "film:au").response(CHI_M)
    assert m.power() > 0.0 and abs(_c(m, 0)) == 0.0
    # +-1 orders of a symmetric structure carry equal power
    p = m.power_by_order()
    assert abs(p[0] / p[-1] - 1.0) < 1e-9


def test_rotation_identities(cav):
    sim, sol, basis = cav
    t = Chi2Tensor.from_components(dict(SHEET, **SHEET_Y))
    r0 = basis.response(t.at())
    r180 = basis.response(t.rotated(math.pi).at())
    r90 = basis.response(t.rotated(0.5 * math.pi).at())
    i0 = int(np.where(r0.orders == 0)[0][0])
    # phi -> phi + 180 deg flips the 0th-order amplitude (odd number of in-plane indices) ...
    assert abs(r180.amps_tm[i0] + r0.amps_tm[i0]) < 1e-9 * abs(r0.amps_tm[i0])
    # ... and leaves the total power unchanged (the +-1 orders swap)
    assert abs(r180.power() / r0.power() - 1.0) < 1e-9
    assert abs(r180.power_by_order()[0] / r0.power_by_order()[-1] - 1.0) < 1e-9
    # an unrotated mirror-plane (Cm) crystal radiates no TE; a rotated one does
    assert r0.power("te") == 0.0 and r90.power("te") > 0.0
    # an in-plane-isotropic tensor is phi-independent
    iso = t.inplane_isotropic()
    a, b = basis.response(iso.at()), basis.response(iso.rotated(0.9).at())
    assert abs(b.power("tm") / a.power("tm") - 1.0) < 1e-9
    assert a.power("te") <= 1e-12 * a.power("tm")


def test_segments_reassemble_the_uniform_sheet(cav):
    """Per-grain machinery: the same tensor on every +x and -x segment == the uniform sheet; a
    tensor on the +x half only breaks the mirror symmetry (unequal +-1 orders)."""
    sim, sol, basis = cav
    xin = 122e-9 / 2 + 3e-9 + sim.cavity.mesh.source_margin_m
    segs = [(0.0, 30e-9), (30e-9, xin)]
    bs = sim.sheet_basis(sol, "gap", "top", segments_m=segs)
    T = Chi2Tensor.from_components(SHEET).at()
    full = bs.response_segments([T, T], [T, T])
    ref = basis.response(T)
    assert abs(full.power() / ref.power() - 1.0) < 1e-6
    half = bs.response_segments([T, T], [0 * T, 0 * T])
    p = half.power_by_order()
    assert abs(p[0] / p[-1] - 1.0) > 1e-3


def test_metal_placement_and_na_helper(cav):
    sim, sol, _ = cav
    mb = sim.metal_basis(sol, "film:au")
    d, v, m = (mb.response(CHI_M, placement=p).power() for p in ("dielectric", "vacuum", "metal"))
    assert abs(v / d - abs(mb.eps_d_2w) ** 2) < 1e-9 * v / d
    assert abs(m / d - abs(mb.eps_d_2w / mb.eps_m_2w) ** 2) < 1e-9
    r = mb.response(CHI_M)
    s1 = abs(r.sin_theta()[-1])                                 # +1 order at sin(theta) = 634/768
    assert r.power(na=s1 - 0.01) == 0.0 and r.power(na=s1 + 0.01) == pytest.approx(r.power())
    with pytest.raises(ValueError):
        mb.response(CHI_M, placement="nowhere")
    with pytest.raises(ValueError):
        sim.sheet_basis(sol, "pah", "top")                      # no band declared on that layer
