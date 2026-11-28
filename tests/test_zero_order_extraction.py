"""The 0-order (specular) extraction of solve_fem: an EXACT lateral cell integral, and r = up / down.

WHY (2026-11). solve_fem's r/t are two-wave fits over 7 planes of each cladding buffer, and each plane
value is the 0-order lateral Fourier coefficient of the field there. That coefficient used to be the
plain mean of the field on an N x N cell-centred POINT grid, N = 6..12 from _probe_grid_sizes, which
is sized against aliasing of the PHYSICAL Bloch orders only. The finite-element field is piecewise
polynomial with element-scale non-smoothness (the normal component jumps across every face), and an
N-point mean aliases that straight into the 0-order coefficient: 1e-4 to 4.5e-3 in r on coarse
cells, a per-mesh complex offset that converges NON-monotonically in N. For a dark state
(R ~ 1e-5 .. 1e-4) that moved an extinction ratio by up to 0.6 dB. _cell_average now integrates each
plane exactly over the mesh's own plane sections (Gauss rules on the section triangles, degree
covering the polynomial field times the Bloch demodulation factor).

A second defect on the same path: for s / x polarisation r was R0 + c_up -- the up-going scattered
coefficient plus the analytic background -- and the fitted DOWN-going coefficient was dropped. Any
spurious down-going wave (the PML reflection) is reflected by the structure like the incident wave,
so it multiplied r by (1 + c_down): 2.7e-3 at 45 deg with a 1000 nm PML. r is now the
self-normalised ratio (R0 + c_up) / (1 + c_down), as the p path always was; t and r_cross are taken
per unit total incident amplitude likewise.

The gates here:
  * the plane integral is EXACT for a random FE field (maximal element-scale content): integrated
    over z it reproduces NGSolve's own volume integral to ~1e-13, plain-periodic and Bloch-phased;
  * on a patterned metal-patch cell with a deliberately coarse buffer mesh, in a low-reflectance
    state, the solve_fem r agrees with a DENSE point-sampling reference (N = 128, the same field) to
    5e-5 -- full cell at normal (x) and oblique conical (p) incidence, and a quarter cell with PEC/PMC
    walls; the legacy N-point mean on the same field is off by more than 1e-4 (the negative control
    that keeps this test from going vacuous);
  * s-pol r at 45 deg is independent of the PML thickness (the PML reflection is divided out).
"""
import cmath
import math
import warnings

import numpy as np
import pytest

ng = pytest.importorskip("ngsolve")

from dynameta.core.eps_field import EpsField  # noqa: E402
from dynameta.geometry import Design, Inclusion, Layer, Stack, UnitCell, centered_square  # noqa: E402
from dynameta.geometry.specs import Mesh3DSpec, OpticalSpec  # noqa: E402
from dynameta.materials import ConstantOptical, Material, MaterialRegistry  # noqa: E402
from dynameta.optics import solver as S  # noqa: E402
from dynameta.optics.eps_assembler import assemble_eps_cf  # noqa: E402
from dynameta.optics.ngsolve_layered import LayeredOpticalBuilder  # noqa: E402


def _build(stack, cell, m3, eps_by_material):
    reg = MaterialRegistry()
    for name, val in eps_by_material.items():
        reg.add(Material(name, ConstantOptical(val if not isinstance(val, tuple) else val[0])))
    d = Design(name="zero_order", unit_cell=cell, stack=stack, electrodes=[], materials=reg, mesh_3d=m3,
               optical=OpticalSpec(polarization="x"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        geo = LayeredOpticalBuilder(d).build()
    ebr = {}
    for rg in geo.mesh.GetMaterials():
        val = eps_by_material[geo.material_by_region[rg]]
        if isinstance(val, tuple):                                # uniaxial (e_par, e_zz), optic axis z
            ebr[rg] = EpsField(tensor=np.diag([val[0], val[0], val[1]]).astype(complex))
        else:
            ebr[rg] = EpsField(scalar=val)
    return geo, assemble_eps_cf(geo, ebr)


# ---------------------------------------------------------------- exactness of the plane integral

@pytest.fixture(scope="module")
def flat_small():
    eps = {"air": 1.0 + 0j, "glass": complex(1.45 ** 2), "film": complex(2.4, 0.3)}
    stack = Stack(layers=[Layer("film", 80e-9, "film")], superstrate_material="air", substrate_material="glass")
    m3 = Mesh3DSpec(pml_thk_m=300e-9, superstrate_buffer_m=300e-9, substrate_buffer_m=200e-9,
                    maxh_superstrate_m=110e-9, maxh_substrate_m=110e-9, maxh_pml_m=200e-9,
                    maxh_background_m=60e-9)
    return _build(stack, UnitCell.square(300e-9), m3, eps)


def _random_field(fes, seed):
    g = ng.GridFunction(fes)
    v = g.vec.FV().NumPy()
    rng = np.random.default_rng(seed)
    v[:] = rng.standard_normal(v.size) + 1j * rng.standard_normal(v.size)
    return g


@pytest.mark.parametrize("theta, phi", [(0.0, 0.0), (35.0, 25.0)])
def test_plane_integral_is_exact_for_a_random_fe_field(flat_small, theta, phi):
    """Integrated over z between consecutive mesh-vertex levels (Gauss-Legendre per interval -- the
    plane integral is smooth there), the exact plane mean reproduces NGSolve's VOLUME integral of the
    same demodulated, projected field over the buffer region. The field is a random DOF vector, i.e.
    every element-scale jump at full size: the old 6x6..12x12 point mean misses it by O(1)."""
    geo, _ = flat_small
    mesh, P = geo.mesh, geo.period_x_nm
    k0 = 2.0 * math.pi / 1300.0
    kx = k0 * math.sin(math.radians(theta)) * math.cos(math.radians(phi))
    ky = k0 * math.sin(math.radians(theta)) * math.sin(math.radians(phi))
    base = ng.HCurl(mesh, order=2, complex=True)
    fes = (ng.Periodic(base) if theta == 0.0
           else ng.Periodic(base, phase=S._bloch_phase_list(geo, kx, ky)))
    g = _random_field(fes, 7)
    proj = (0.3 + 0.1j, 0.95, 0.2)
    z0, z1 = geo.z_intervals_nm["superstrate"]
    zv = np.unique(np.round(mesh.ngmesh.Coordinates()[:, 2], 9))
    br = np.concatenate([[z0], zv[(zv > z0) & (zv < z1)], [z1]])
    xg, wg = np.polynomial.legendre.leggauss(5)
    zs = np.concatenate([0.5 * (a + b) + 0.5 * (b - a) * xg for a, b in zip(br[:-1], br[1:])])
    ws = np.concatenate([0.5 * (b - a) * wg for a, b in zip(br[:-1], br[1:])])
    plane = complex(np.sum(ws * S._cell_average(mesh, g, zs, P, P, proj, kx, ky, fe_order=2)))
    F = (proj[0] * g[0] + proj[1] * g[1] + proj[2] * g[2]) * ng.exp(-1j * (kx * ng.x + ky * ng.y))
    vol = complex(ng.Integrate(F, mesh, definedon=mesh.Materials("superstrate"), order=14)) / (P * P)
    assert abs(plane - vol) <= 1e-11 * abs(vol), (plane, vol)
    # and the legacy point mean is nowhere near it on such a field (negative control)
    leg = S._cell_average_sampled(mesh, g, zs, P, P, proj, kx, ky, kz_med=k0)
    assert abs(complex(np.sum(ws * leg)) - vol) > 1e-3 * abs(vol)


def test_plane_integral_refuses_a_plane_that_misses_or_only_partly_covers(flat_small):
    geo, _ = flat_small
    g = _random_field(ng.Periodic(ng.HCurl(geo.mesh, order=1, complex=True)), 1)
    P = geo.period_x_nm
    with pytest.raises(RuntimeError, match="no valid field samples"):
        S._cell_average(geo.mesh, g, np.array([1.0e7]), P, P, (1.0, 0.0, 0.0), 0.0, 0.0)
    z = 0.5 * sum(geo.z_intervals_nm["superstrate"])
    with pytest.raises(RuntimeError, match="covers"):                     # a period the mesh is not
        S._cell_average(geo.mesh, g, np.array([z]), 2.0 * P, P, (1.0, 0.0, 0.0), 0.0, 0.0)


# ------------------------------------------- patterned cell, coarse buffer, dark state: vs dense sampling

_LAM_DARK_NM = 975.0           # at the critical-coupling dip of the cell below (R = 3.2e-5, x-pol)
_EPS_CELL = {"air": 1.0 + 0j, "spacer": complex(1.444 ** 2, 0.9), "metal": complex(-100.0, 6.0),
             "glass": complex(1.444 ** 2)}


def _patch_cell(symmetry="none"):
    """A metal patch on a lossy spacer on a metal mirror (a metal-insulator-metal absorber), with a
    DELIBERATELY coarse superstrate buffer: maxh 160 nm over a 400 nm buffer, i.e. ~2.5 elements
    through the band the reflection fit reads."""
    cell = UnitCell.square(400e-9)
    stack = Stack(layers=[Layer("mirror", 80e-9, "metal"), Layer("spacer", 60e-9, "spacer"),
                          Layer("patchL", 40e-9, "air",
                                inclusions=[Inclusion(centered_square(cell, 200e-9), "metal")])],
                  superstrate_material="air", substrate_material="glass")
    kw = dict(pml_thk_m=400e-9, superstrate_buffer_m=400e-9, substrate_buffer_m=150e-9,
              maxh_superstrate_m=160e-9, maxh_substrate_m=160e-9, maxh_pml_m=250e-9,
              maxh_background_m=50e-9, maxh_inclusion_m=50e-9, maxh_metal_m=60e-9)
    if symmetry != "none":
        kw["symmetry"] = symmetry
    return _build(stack, cell, Mesh3DSpec(**kw), _EPS_CELL)


class _Recorder:
    """Record every field/plane set handed to S._cell_average during one solve (the behaviour is
    unchanged: the call is forwarded)."""

    def __init__(self, monkeypatch):
        self.calls = []
        orig = S._cell_average

        def rec(mesh, field, z, *a, **k):
            self.calls.append((field, np.array(z, dtype=float)))
            return orig(mesh, field, z, *a, **k)
        monkeypatch.setattr(S, "_cell_average", rec)


def _dense_mean(mesh, field, zs, Px, Py, proj, kx, ky, N, offsets=((0.5, 0.5),)):
    """The reference: the plain mean of the demodulated field on a DENSE N x N point grid, averaged
    over the given grid offsets (in units of the grid pitch; (0.5, 0.5) = cell-centred)."""
    acc = np.zeros(len(zs), dtype=complex)
    for ox, oy in offsets:
        xs = (np.arange(N) + ox) * (Px / N)
        ys = (np.arange(N) + oy) * (Py / N)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        xf, yf = X.ravel(), Y.ravel()
        ph = np.exp(-1j * (kx * xf + ky * yf))
        for j, z in enumerate(zs):
            pts = mesh(xf, yf, np.full(xf.size, float(z)))
            assert (pts["nr"] >= 0).all()
            E = np.asarray(field(pts))
            acc[j] += np.mean((proj[0] * E[:, 0] + proj[1] * E[:, 1] + proj[2] * E[:, 2]) * ph)
    return acc / len(offsets)


# 8 grid offsets from the R2 low-discrepancy sequence: on a PERIODIC cell every offset is an equally
# valid (periodic-trapezoid) rule, and averaging decorrelated ones averages down the N = 128 grid's own
# element-scale aliasing -- which is several 1e-5 on this coarse cell (measured, x-pol: N = 96 / 128 /
# 160 / 192 / 256 / 384 scatter 5.4 / 2.9 / 3.8 / 3.2 / 2.1 / 1.3e-5 about the exact value, i.e. the
# plain grid converges non-monotonically too, just at a smaller amplitude than N = 6..12). A reduced
# (symmetry-wall) cell is NOT periodic: there only the cell-centred midpoint rule is second order (an
# offset grid is first order -- measured 1e-4 off at N = 128), so it is referenced to the centred N = 256.
_R2_OFFSETS = tuple(((0.5 + k * 0.7548776662466927) % 1.0, (0.5 + k * 0.5698402909980532) % 1.0)
                    for k in range(8))


def _updown(zs, kz, vals):
    """(down, up) amplitudes of a two-wave fit, z = 0 phase reference."""
    M = np.column_stack([np.exp(-1j * kz * zs), np.exp(1j * kz * zs)])
    c, *_ = np.linalg.lstsq(M, vals, rcond=None)
    return complex(c[0]), complex(c[1])


@pytest.mark.parametrize("pol, theta, phi, symmetry", [("x", 0.0, 0.0, "none"),
                                                        ("p", 25.0, 30.0, "none"),
                                                        ("x", 0.0, 0.0, "quarter")])
def test_patterned_coarse_buffer_dark_state_matches_dense_sampling(monkeypatch, pol, theta, phi, symmetry):
    geo, eps_cf = _patch_cell(symmetry)
    mesh, Px, Py = geo.mesh, geo.period_x_nm, geo.period_y_nm
    lam = _LAM_DARK_NM
    k0 = 2.0 * math.pi / lam
    n_sub = cmath.sqrt(_EPS_CELL["glass"])
    rec = _Recorder(monkeypatch)
    opt = OpticalSpec(polarization=pol, incidence_angle_deg=theta, azimuth_deg=phi, linear_solver="umfpack")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = S.solve_fem(geo, lam * 1e-9, eps_cf, opt, order=2, n_super=1.0 + 0j, n_sub=n_sub,
                          diagnostics=False)
    assert res.R < 5e-3, res.R                                         # a DARK state
    kx = k0 * math.sin(math.radians(theta)) * math.cos(math.radians(phi))
    ky = k0 * math.sin(math.radians(theta)) * math.sin(math.radians(phi))
    kz = math.sqrt(k0 ** 2 - kx ** 2 - ky ** 2)
    field, zs = rec.calls[0]                                           # the reflection band
    if pol == "p":
        kp = math.hypot(kx, ky)
        proj = (kx / kp, ky / kp, 0.0)
    else:
        proj = (1.0, 0.0, 0.0)
    z_int = geo.z_intervals_nm["substrate"][1]
    kz_sub = cmath.sqrt((n_sub * k0) ** 2 - kx ** 2 - ky ** 2)
    R0 = S._layered_background(pol, k0, kx, ky, math.radians(phi), complex(kz), kz_sub, z_int, 1.0 + 0j,
                               n_sub ** 2, 1.0 + 0j, n_sub)[3]

    def r_of(vals):
        down, up = _updown(zs, kz, vals)
        return up / down if pol == "p" else (complex(R0) + up) / (1.0 + down)
    if symmetry == "none":
        r_ref = r_of(_dense_mean(mesh, field, zs, Px, Py, proj, kx, ky, 128, offsets=_R2_OFFSETS))
    else:
        r_ref = r_of(_dense_mean(mesh, field, zs, Px, Py, proj, kx, ky, 256))
    # measured 9.7e-6 (x), 8.9e-6 (p, conical), 7e-7 (quarter cell); against the single cell-centred
    # N = 128 grid 2.9e-5 / 1.6e-5 / 6.6e-6
    assert abs(res.r - r_ref) <= 5e-5, (res.r, r_ref, abs(res.r - r_ref))
    # negative control: the legacy N-point mean (N = 6..12) on the SAME field is off by far more
    # (measured 2.8e-4 / 5.5e-4 on the full cell, 1.0e-4 on the quarter cell)
    leg = S._cell_average_sampled(mesh, field, zs, Px, Py, proj, kx, ky, kz_med=kz,
                                  standoff_nm=zs[0] - geo.z_intervals_nm["superstrate"][0])
    assert abs(r_of(leg) - r_ref) > (1e-4 if symmetry == "none" else 5e-5), abs(r_of(leg) - r_ref)


# ------------------------------------------------- s-pol: the PML reflection is divided out of r

_SLAB = (150.0, complex(4.0, 0.05), complex(3.2, 0.05))       # (d nm, e_par, e_zz): uniaxial, axis z
_EPS_GLASS = complex(1.444 ** 2)


def _uniaxial_slab_r(lam_nm, theta_deg, pol, z_top):
    """Analytic r of air / uniaxial slab / glass, z = 0 phase reference (the extractor's): the
    transfer matrix of the tangential (E, H) of one layer, s or p."""
    k0 = 2.0 * math.pi / lam_nm
    kp = k0 * math.sin(math.radians(theta_deg))
    d, ep, ez = _SLAB

    def q_y(e_par, e_zz):
        q = cmath.sqrt(e_par * k0 ** 2 - kp ** 2) if pol == "s" else cmath.sqrt(e_par * (k0 ** 2 - kp ** 2 / e_zz))
        if q.imag < 0 or (q.imag == 0 and q.real < 0):
            q = -q
        return q, (q if pol == "s" else e_par * k0 ** 2 / q)
    q0, y0 = q_y(1.0 + 0j, 1.0 + 0j)
    _, ys = q_y(_EPS_GLASS, _EPS_GLASS)
    q, y = q_y(ep, ez)
    c, s = cmath.cos(q * d), cmath.sin(q * d)
    e, h = np.array([[c, 1j * s / y], [1j * y * s, c]]) @ np.array([1.0, -ys])
    r_top = (y0 * e + h) / (y0 * e - h)
    return r_top * cmath.exp(-2j * q0 * z_top)


@pytest.fixture(scope="module")
def slab_thin_pml():
    eps = {"air": 1.0 + 0j, "glass": _EPS_GLASS, "slab": (_SLAB[1], _SLAB[2])}
    stack = Stack(layers=[Layer("slab", _SLAB[0] * 1e-9, "slab")], superstrate_material="air",
                  substrate_material="glass")
    m3 = Mesh3DSpec(pml_thk_m=500e-9, superstrate_buffer_m=500e-9, substrate_buffer_m=300e-9,
                    maxh_superstrate_m=60e-9, maxh_substrate_m=60e-9, maxh_pml_m=120e-9,
                    maxh_background_m=25e-9)
    return _build(stack, UnitCell.square(160e-9), m3, eps)


@pytest.mark.parametrize("theta", [30.0, 45.0])
def test_s_pol_reflection_divides_out_the_pml_reflection(monkeypatch, slab_thin_pml, theta):
    """The fixed-stretch PML reflects a fraction ~ exp(-2 kz d) of the up-going scattered wave back
    down, and the structure reflects that wave like the incident one, so r_s = R0 + c_up carried an
    error ~ exp(-2 kz d) |r - R0| (2.7e-3 at 45 deg with a 1000 nm PML, measured against an analytic
    transfer matrix). With a THIN (500 nm) PML it is ~ 1e-2 here. The self-normalised r = (R0 + c_up)
    / (1 + c_down) divides it out: s must be as accurate as p (always a ratio), and the old form on the
    SAME field is the negative control. The tensor eps routes the solve through the explicit UPML."""
    geo, eps_cf = slab_thin_pml
    lam = 1550.0
    ztop = geo.z_intervals_nm["superstrate"][0]
    got = {}
    for pol in ("y", "p"):
        rec = _Recorder(monkeypatch)
        opt = OpticalSpec(polarization=pol, incidence_angle_deg=theta, linear_solver="umfpack")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = S.solve_fem(geo, lam * 1e-9, eps_cf, opt, order=2, n_super=1.0 + 0j,
                              n_sub=cmath.sqrt(_EPS_GLASS), diagnostics=False)
        got[pol] = (res, rec.calls[0])
    r_s = _uniaxial_slab_r(lam, theta, "s", ztop)
    r_p = _uniaxial_slab_r(lam, theta, "p", ztop)
    dr_s = abs(got["y"][0].r - r_s)
    dr_p = abs(got["p"][0].r - r_p)
    # the old s form on the same field: R0 + c_up from the same (exact) plane averages
    k0 = 2.0 * math.pi / lam
    kx = k0 * math.sin(math.radians(theta))
    kz = math.sqrt(k0 ** 2 - kx ** 2)
    field, zs = got["y"][1]
    vals = S._cell_average(geo.mesh, field, zs, geo.period_x_nm, geo.period_y_nm, (0.0, 1.0, 0.0), kx, 0.0,
                           fe_order=2)
    down, up = _updown(zs, kz, vals)
    kz_sub = cmath.sqrt(_EPS_GLASS * k0 ** 2 - kx ** 2)
    R0 = S._layered_background("y", k0, kx, 0.0, 0.0, complex(kz), kz_sub, geo.z_intervals_nm["substrate"][1],
                               1.0 + 0j, _EPS_GLASS, 1.0 + 0j, cmath.sqrt(_EPS_GLASS))[3]
    dr_old = abs(complex(R0) + up - r_s)
    # measured (30 / 45 deg): dr_s 2.3e-3 / 3.5e-3, dr_p 2.4e-3 / 4.0e-3, old s form 9.1e-3 / 1.8e-2.
    # The floor s and p share is the SUBSTRATE-side PML's reflection (~ exp(-2 kz_sub d) = 6e-3 at
    # 45 deg, re-entering through the slab): a ratio taken in the superstrate cannot divide out the
    # other port's spurious wave, for either polarization.
    assert dr_s <= 1.5 * dr_p, (dr_s, dr_p, dr_old)
    assert dr_old >= 2.5 * dr_s and dr_old > 5e-3, (dr_s, dr_p, dr_old)
