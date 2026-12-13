"""Plane-wave field in an N-layer stack (dynameta.optics.layered_field).

Oracles, all independent of the module's own recursion:
  * Byrnes' ``tmm`` package (complex r, per-layer amplitudes, the field inside every layer), with
    the coordinate / sign mapping documented in the module docstring (x_tmm = kh, y_tmm = -sh,
    z_tmm = -z; tmm's phase origin is the top interface);
  * Maxwell's equations directly: interface conditions (tangential E, eps E_n, tangential H from a
    finite-difference curl) and curl curl E = k0^2 eps E inside every layer, by finite differences;
  * energy: R + T + sum_j k0^2 Im(eps_j) int |E|^2 dz / kz0 = 1 (Gauss-Legendre quadrature);
  * the mirror-class definition (1/4) sum sx^a sy^b Mx^a My^b E evaluated from the FULL field at
    mirrored points, against the closed cos/sin form;
  * two-medium Fresnel formulas and ``solver._layered_background`` (ngsolve);
  * the Airy closed form for a thick metal slab.
Tolerances are set from the measured rounding / finite-difference error, stated at each check.
"""
import cmath
import math
import warnings

import numpy as np
import pytest

from dynameta.core.polarization import PolarizationVocabularyError
from dynameta.optics import layered_field as lf
from dynameta.optics.layered_field import (plane_wave_field, reflectance_transmittance,
                                           reflection_amplitude, stack_amplitudes)

LAM_M = 1.0e-6
LAM_NM = 1000.0
K0 = 2.0 * math.pi / LAM_NM
PHI = 0.4                       # generic azimuth (rad): exercises the kh / sh rotation everywhere

# A: air / glass 25 nm / lossy high-index 12 nm / gold-like substrate; z_01 = 37 nm != 0 so the
#    phase origin (z = 0) differs from tmm's (the top interface).
STACK_A = ([1.0, 2.25, 5.0 + 0.1j, -50.0 + 3.0j], [37.0, 12.0, 0.0])
# B: dense superstrate, 80 nm air gap (EVANESCENT at 60 deg: 2.25 sin^2 60 = 1.69 > 1), lossy film,
#    gold-like substrate (an Otto-type frustrated-coupling stack).
STACK_B = ([2.25, 1.0, 4.0 + 0.05j, -50.0 + 3.0j], [20.0, -60.0, -100.0])
STACKS = {"A": STACK_A, "B": STACK_B}


def _kpar(eps0, theta):
    return math.sqrt(eps0.real if isinstance(eps0, complex) else eps0) * K0 * math.sin(theta)


def _table(stack, theta, pol, phi=PHI):
    eps, zi = stack
    return lf._field_table(LAM_M, theta, phi, pol, eps, zi, "test")


def _layer_points(zi, j, m, rng, margin=0.0):
    """m random points strictly inside layer j (semi-infinite layers: 150 nm deep)."""
    top = zi[j - 1] - margin if j >= 1 else zi[0] + 150.0
    bot = zi[j] + margin if j <= len(zi) - 1 else zi[-1] - 150.0
    z = rng.uniform(bot, top, m)
    xy = rng.uniform(-300.0, 300.0, (m, 2))
    return np.column_stack([xy, z])


def _curl(f, pts, h):
    """Central-difference curl of a vector field callable f: (M,3) -> (M,3)."""
    d = []
    for ax in range(3):
        e = np.zeros(3)
        e[ax] = h
        d.append((f(pts + e) - f(pts - e)) / (2.0 * h))       # d[ax][:, comp] = dE_comp / d ax
    return np.column_stack([d[1][:, 2] - d[2][:, 1], d[2][:, 0] - d[0][:, 2], d[0][:, 1] - d[1][:, 0]])


# ------------------------------------------------------------------------------------------------
# (1) tmm: r, amplitudes, field in every layer; energy balance
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["A", "B"])
@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("theta_deg", [0.0, 30.0, 60.0])
def test_against_tmm(name, pol, theta_deg):
    tmm = pytest.importorskip("tmm")
    eps, zi = STACKS[name]
    th = math.radians(theta_deg)
    n_list = [np.sqrt(complex(e)) for e in eps]
    d_list = [np.inf] + [zi[j - 1] - zi[j] for j in range(1, len(eps) - 1)] + [np.inf]
    res = tmm.coh_tmm(pol, n_list, d_list, th, LAM_NM)
    kpar = _kpar(eps[0], th)
    # (a) r and the per-layer amplitudes. MEASURED 2026-12-12: r <= 1.5e-15, R/T <= 2.6e-15 (rounding).
    r = reflection_amplitude(K0, kpar, eps, zi, pol)
    assert abs(r - res["r"]) < 1e-13
    amp = stack_amplitudes(K0, kpar, eps, zi, pol)
    kz = res["kz_list"]
    for j in range(1, len(eps)):
        v, w = res["vw_list"][j]
        kz_here = cmath.sqrt(eps[j] * K0 ** 2 - kpar ** 2)
        if abs(kz[j] + kz_here) < abs(kz[j] - kz_here):
            # tmm takes the OTHER root in a lossless evanescent layer (its 'forward' wave grows
            # into the stack), so its forward/backward labels are our up/down: D = w, U = v e^{i kz d}
            dn, up = w, (v * np.exp(1j * kz[j] * d_list[j]) if j < len(eps) - 1 else 0.0)
        else:
            dn, up = v, (w * np.exp(-1j * kz[j] * d_list[j]) if j < len(eps) - 1 else 0.0)
        assert abs(amp[j, 1] - dn) < 1e-13 * max(1.0, abs(dn))
        assert abs(amp[j, 0] - up) < 1e-13 * max(1.0, abs(up))
    assert amp[0, 1] == 1.0 and amp[-1, 0] == 0.0
    # (b) R, T
    R, T = reflectance_transmittance(K0, kpar, eps, zi, pol)
    assert abs(R - res["R"]) < 1e-13 and abs(T - res["T"]) < 1e-13
    # (c) field at points in every layer (tmm evaluates at x = y = 0). tmm's incidence phase is zero
    #     at z_01, ours at z = 0: E_here = exp(-i kz0 z_01) * E_tmm(mapped).
    ph0 = np.exp(-1j * kz[0] * zi[0])
    kh = np.array([math.cos(PHI), math.sin(PHI), 0.0])
    sh = np.array([-math.sin(PHI), math.cos(PHI), 0.0])
    zs, ref = [], []
    for j in range(len(eps)):
        if j == 0:
            dists = [-80.0, -13.3, 0.0]
        elif j == len(eps) - 1:
            dists = [0.0, 5.0, 31.7]
        else:
            dists = list(np.linspace(0.0, d_list[j], 4))
        top = zi[0] if j == 0 else zi[j - 1]
        for dd in dists:
            pr = tmm.position_resolved(j, dd, res)
            zs.append(top - dd)
            if pol == "s":
                ref.append(ph0 * pr["Ey"] * sh)
            else:
                ref.append(ph0 * (pr["Ex"] * kh + np.array([0.0, 0.0, -pr["Ez"]])))
    zs = np.array(zs)
    ref = np.array(ref)
    pts = np.column_stack([np.zeros_like(zs), np.zeros_like(zs), zs])
    # a point ON an interface belongs to the layer below here; tmm's 'distance 0 of layer j' is the
    # TOP of layer j, i.e. the same side -- except for the superstrate's distance 0 (on z_01), where
    # tmm uses the layer above. Evaluate each point with the layer tmm used.
    idx = np.concatenate([np.full(3, 0), np.repeat(np.arange(1, len(eps) - 1), 4), np.full(3, len(eps) - 1)])
    tab = _table(STACKS[name], th, pol)
    got = lf._field_from_table(pts, tab, None, idx)
    # MEASURED 2026-12-12: max deviation 7e-16 of max|E|; 1e-12 leaves room for platform libm.
    assert np.max(np.abs(got - ref)) < 1e-12 * np.max(np.abs(ref))
    # and the public evaluator agrees with the forced-layer one off the interfaces
    off = np.abs(zs[:, None] - np.asarray(zi)[None, :]).min(axis=1) > 0
    pub = plane_wave_field(pts[off], LAM_M, th, PHI, pol, eps, zi)
    assert np.max(np.abs(pub - got[off])) < 1e-14 * np.max(np.abs(ref))


@pytest.mark.parametrize("name", ["A", "B"])
@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("theta_deg", [0.0, 60.0])
def test_energy_balance_by_volume_absorption(name, pol, theta_deg):
    """R + T + absorbed-in-each-finite-layer = 1, the absorption from k0^2 Im(eps) int |E|^2 dz."""
    eps, zi = STACKS[name]
    th = math.radians(theta_deg)
    kpar = _kpar(eps[0], th)
    R, T = reflectance_transmittance(K0, kpar, eps, zi, pol)
    kz0 = math.sqrt(eps[0].real) * K0 * math.cos(th)
    xg, wg = np.polynomial.legendre.leggauss(40)
    absorbed = 0.0
    for j in range(1, len(eps) - 1):
        top, bot = zi[j - 1], zi[j]
        z = 0.5 * (top + bot) + 0.5 * (top - bot) * xg
        E = plane_wave_field(np.column_stack([np.zeros(40), np.zeros(40), z]), LAM_M, th, PHI, pol, eps, zi)
        absorbed += K0 ** 2 * complex(eps[j]).imag * 0.5 * (top - bot) * np.sum(wg * np.sum(np.abs(E) ** 2, axis=1)) / kz0
    # 40-point Gauss on <= 80 nm of smooth exponentials is exact to rounding; MEASURED 2026-12-12 <= 8e-16
    assert abs(R + T + absorbed - 1.0) < 1e-12


def test_lossless_stack_conserves_energy():
    eps, zi = [1.0, 2.25, 6.0, 1.7], [0.0, -110.0, -173.0]
    for pol in "sp":
        for th in (0.0, 0.5, 1.2):
            R, T = reflectance_transmittance(K0, K0 * math.sin(th), eps, zi, pol)
            assert abs(R + T - 1.0) < 1e-14 and 0.0 < R < 1.0


# ------------------------------------------------------------------------------------------------
# (2) interface conditions, (3) vector wave equation
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["A", "B"])
@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("parity", [None, (1, -1), (-1, -1)])
def test_interface_conditions(name, pol, parity):
    eps, zi = STACKS[name]
    th = math.radians(60.0)
    tab = _table(STACKS[name], th, pol)
    rng = np.random.default_rng(1)
    h = 1e-3          # nm; FD truncation (h k)^2/6 < 1e-9, rounding ~ 1e-16 / (h k) < 1e-11 (relative)
    for j in range(len(zi)):
        pts = np.column_stack([rng.uniform(-300, 300, (25, 2)), np.full(25, zi[j])])
        above = np.full(25, j)
        below = np.full(25, j + 1)
        Ea = lf._field_from_table(pts, tab, parity, above)
        Eb = lf._field_from_table(pts, tab, parity, below)
        scale = np.max(np.abs(Ea))
        # MEASURED 2026-12-12: tangential E and eps E_z continuous to <= 1.4e-15 of the local |E|
        assert np.max(np.abs(Ea[:, :2] - Eb[:, :2])) < 1e-13 * scale
        assert np.max(np.abs(eps[j] * Ea[:, 2] - eps[j + 1] * Eb[:, 2])) < 1e-13 * abs(eps[j]) * scale
        # tangential H ~ curl E: each side's own analytic formula, differentiated across the plane
        Ca = _curl(lambda p: lf._field_from_table(p, tab, parity, above), pts, h)
        Cb = _curl(lambda p: lf._field_from_table(p, tab, parity, below), pts, h)
        cscale = np.max(np.abs(Ca))
        # MEASURED 2026-12-12: <= 4e-10 relative (FD truncation + rounding); 1e-8 bound
        assert np.max(np.abs(Ca[:, :2] - Cb[:, :2])) < 1e-8 * cscale
        # the normal B (= curl_z E) is continuous too
        assert np.max(np.abs(Ca[:, 2] - Cb[:, 2])) < 1e-8 * cscale


@pytest.mark.parametrize("name", ["A", "B"])
@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("parity", [None, (1, 1), (-1, 1)])
def test_vector_wave_equation(name, pol, parity):
    eps, zi = STACKS[name]
    th = math.radians(60.0)
    tab = _table(STACKS[name], th, pol)
    rng = np.random.default_rng(2)
    h = 0.02          # nm; nested central differences: (h k)^2/6 ~ 1e-7, rounding ~ 1e-16/(h k)^2 ~ 1e-10
    for j in range(len(eps)):
        pts = _layer_points(zi, j, 20, rng, margin=0.5)
        idx = np.full(len(pts), j)

        def f(p):
            return lf._field_from_table(p, tab, parity, idx)

        E = f(pts)
        cc = _curl(lambda p: _curl(f, p, h), pts, h)
        rhs = K0 ** 2 * eps[j] * E
        scale = K0 ** 2 * abs(eps[j]) * np.max(np.abs(E))
        if scale == 0.0:
            continue
        # MEASURED 2026-12-12: <= 3e-7 relative (FD truncation); 1e-5 bound
        assert np.max(np.abs(cc - rhs)) < 1e-5 * scale
        # and div E = 0 inside a homogeneous layer
        d = sum((f(pts + h * np.eye(3)[a]) - f(pts - h * np.eye(3)[a]))[:, a] / (2 * h) for a in range(3))
        assert np.max(np.abs(d)) < 1e-6 * math.sqrt(abs(eps[j])) * K0 * np.max(np.abs(E))


# ------------------------------------------------------------------------------------------------
# (4) parity classes
# ------------------------------------------------------------------------------------------------
CLASSES = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("theta_deg", [0.0, 35.0])
def test_parity_classes(pol, theta_deg):
    eps, zi = STACK_A
    th = math.radians(theta_deg)
    rng = np.random.default_rng(3)
    pts = np.concatenate([_layer_points(zi, j, 15, rng) for j in range(len(eps))])
    full = plane_wave_field(pts, LAM_M, th, PHI, pol, eps, zi)
    scale = np.max(np.abs(full))
    cls = {c: plane_wave_field(pts, LAM_M, th, PHI, pol, eps, zi, parity=c) for c in CLASSES}
    # (a) the four classes sum to the field. MEASURED 2026-12-12: <= 5e-16 of max|E|
    assert np.max(np.abs(sum(cls.values()) - full)) < 1e-13 * scale
    # (b) each class equals the DEFINITION (1/4) sum sx^a sy^b Mx^a My^b E, built from the full field
    mx, my = np.array([-1.0, 1, 1]), np.array([1.0, -1, 1])
    flip_x, flip_y = np.array([-1.0, 1, 1]), np.array([1.0, -1, 1])
    E_x = plane_wave_field(pts * flip_x, LAM_M, th, PHI, pol, eps, zi) * mx           # Mx E
    E_y = plane_wave_field(pts * flip_y, LAM_M, th, PHI, pol, eps, zi) * my           # My E
    E_xy = plane_wave_field(pts * flip_x * flip_y, LAM_M, th, PHI, pol, eps, zi) * mx * my
    for (sx, sy), Ec in cls.items():
        ref = 0.25 * (full + sx * E_x + sy * E_y + sx * sy * E_xy)
        assert np.max(np.abs(Ec - ref)) < 1e-13 * scale
        # (c) the mirror rule M_x E_c = sx E_c, M_y E_c = sy E_c, evaluated by the module itself
        Ecx = plane_wave_field(pts * flip_x, LAM_M, th, PHI, pol, eps, zi, parity=(sx, sy)) * mx
        Ecy = plane_wave_field(pts * flip_y, LAM_M, th, PHI, pol, eps, zi, parity=(sx, sy)) * my
        assert np.max(np.abs(Ecx - sx * Ec)) < 1e-14 * scale
        assert np.max(np.abs(Ecy - sy * Ec)) < 1e-14 * scale


@pytest.mark.parametrize("pol", ["s", "p"])
def test_parity_wall_conditions(pol):
    eps, zi = STACK_A
    th = math.radians(40.0)
    tab = _table(STACK_A, th, pol)
    rng = np.random.default_rng(4)
    z = np.concatenate([_layer_points(zi, j, 10, rng, margin=0.1)[:, 2] for j in range(len(eps))])
    on_x0 = np.column_stack([np.zeros_like(z), rng.uniform(-200, 200, z.size), z])
    on_y0 = np.column_stack([rng.uniform(-200, 200, z.size), np.zeros_like(z), z])
    h = 1e-3
    for sx, sy in CLASSES:
        for pts, s, normal, tang in ((on_x0, sx, 0, (1, 2)), (on_y0, sy, 1, (0, 2))):
            E = lf._field_from_table(pts, tab, (sx, sy), None)
            if s == -1:                       # Dirichlet wall: tangential E vanishes (exactly: sin(0))
                assert np.all(E[:, list(tang)] == 0.0)
            else:                             # natural wall: normal E = 0 and n x curl E = 0
                assert np.all(E[:, normal] == 0.0)
                C = _curl(lambda p: lf._field_from_table(p, tab, (sx, sy), None), pts, h)
                ref = np.max(np.abs(_curl(lambda p: lf._field_from_table(p, tab, None, None), pts, h)))
                # central differences of an even/odd pair about the wall cancel to rounding
                assert np.max(np.abs(C[:, list(tang)])) < 1e-10 * ref


def test_normal_incidence_classes_and_vectors():
    """theta = 0: 'p' is E along (cos phi, sin phi), 's' along (-sin phi, cos phi); at phi = 0 p
    lives only in class (-1, +1) and s only in (+1, -1)."""
    eps, zi = [1.0, 1.0], [0.0]                    # index-matched: pure incident wave
    pts = np.array([[3.0, -7.0, 40.0], [0.0, 0.0, 0.0], [10.0, 2.0, -30.0]])
    for phi in (0.0, 0.7, 2.0):
        ph = np.exp(-1j * K0 * pts[:, 2])[:, None]
        Ep = plane_wave_field(pts, LAM_M, 0.0, phi, "p", eps, zi)
        Es = plane_wave_field(pts, LAM_M, 0.0, phi, "s", eps, zi)
        assert np.allclose(Ep, ph * np.array([math.cos(phi), math.sin(phi), 0.0]), rtol=0, atol=1e-15)
        assert np.allclose(Es, ph * np.array([-math.sin(phi), math.cos(phi), 0.0]), rtol=0, atol=1e-15)
    eps, zi = STACK_A
    rng = np.random.default_rng(5)
    pts = np.concatenate([_layer_points(zi, j, 10, rng) for j in range(len(eps))])
    for pol, home in (("p", (-1, 1)), ("s", (1, -1))):
        full = plane_wave_field(pts, LAM_M, 0.0, 0.0, pol, eps, zi)
        for c in CLASSES:
            Ec = plane_wave_field(pts, LAM_M, 0.0, 0.0, pol, eps, zi, parity=c)
            if c == home:
                assert np.array_equal(Ec, full)
            else:
                assert np.all(Ec == 0.0)


def test_oblique_direction_and_p_vector():
    """Uniform medium: E = e_pol exp(i k.r) with k = n k0 (sin th cos ph, sin th sin ph, -cos th),
    e_p = (cos th cos ph, cos th sin ph, +sin th), e_s = (-sin ph, cos ph, 0)."""
    eps, zi = [2.25, 2.25, 2.25], [10.0, -20.0]
    th, ph = 0.6, 2.3
    n = 1.5
    k = n * K0 * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), -math.cos(th)])
    rng = np.random.default_rng(6)
    pts = rng.uniform(-100, 100, (30, 3))
    phase = np.exp(1j * pts @ k)[:, None]
    ep = np.array([math.cos(th) * math.cos(ph), math.cos(th) * math.sin(ph), math.sin(th)])
    es = np.array([-math.sin(ph), math.cos(ph), 0.0])
    assert np.allclose(plane_wave_field(pts, LAM_M, th, ph, "p", eps, zi), phase * ep, rtol=0, atol=1e-13)
    assert np.allclose(plane_wave_field(pts, LAM_M, th, ph, "s", eps, zi), phase * es, rtol=0, atol=1e-13)
    # (e_s, e_p, k) right-handed
    assert np.allclose(np.cross(es, ep), k / (n * K0), atol=1e-15)


# ------------------------------------------------------------------------------------------------
# (5) two media: Fresnel, and solver._layered_background
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("eps1", [2.25, 5.0 + 0.3j, -50.0 + 3.0j])
@pytest.mark.parametrize("theta_deg", [0.0, 25.0, 70.0])
def test_two_media_fresnel(eps1, theta_deg):
    eps0 = 1.44
    th = math.radians(theta_deg)
    kpar = math.sqrt(eps0) * K0 * math.sin(th)
    kz0 = math.sqrt(eps0) * K0 * math.cos(th)
    kz1 = cmath.sqrt(eps1 * K0 ** 2 - kpar ** 2)
    n0, n1 = math.sqrt(eps0), cmath.sqrt(eps1)
    rs = (kz0 - kz1) / (kz0 + kz1)
    ts = 2 * kz0 / (kz0 + kz1)
    rp = (eps1 * kz0 - eps0 * kz1) / (eps1 * kz0 + eps0 * kz1)
    tp = 2 * n0 * n1 * kz0 / (eps1 * kz0 + eps0 * kz1)
    for pol, r, t in (("s", rs, ts), ("p", rp, tp)):
        a = stack_amplitudes(K0, kpar, [eps0, eps1], [13.0], pol)
        assert abs(a[0, 0] - r) < 1e-14 and abs(a[1, 1] - t) < 1e-14 * max(1, abs(t))
    if theta_deg == 0.0:
        assert abs(rp + rs) < 1e-15                  # the right-handed p convention: r_p = -r_s


@pytest.fixture(scope="module")
def ngmesh():
    ng = pytest.importorskip("ngsolve")
    from netgen.occ import Box, OCCGeometry, Pnt
    ng.SetNumThreads(2)
    return ng.Mesh(OCCGeometry(Box(Pnt(-60, -60, -140), Pnt(60, 60, 90))).GenerateMesh(maxh=40.0))


def _eval_cf(mesh, cf, pts):
    return np.asarray(cf(mesh(pts[:, 0], pts[:, 1], pts[:, 2]))).reshape(len(pts), -1)


def _mesh_points(rng, m, zlo=-139.0, zhi=89.0):
    return np.column_stack([rng.uniform(-59, 59, (m, 2)), rng.uniform(zlo, zhi, m)])


@pytest.mark.parametrize("eps1", [2.25, -50.0 + 3.0j])
@pytest.mark.parametrize("case", ["x0", "y0", "p_obl", "y_obl"])
def test_agrees_with_solver_layered_background(ngmesh, eps1, case):
    from dynameta.optics.solver import _layered_background
    eps0, z_int = 1.0, 7.0
    th, phi, ours, theirs = {"x0": (0.0, 0.0, "p", "x"), "y0": (0.0, 0.0, "s", "y"),
                             "p_obl": (0.7, 0.3, "p", "p"), "y_obl": (0.7, 0.3, "s", "y")}[case]
    kpar = K0 * math.sin(th)
    kx, ky = kpar * math.cos(phi), kpar * math.sin(phi)
    kz0 = K0 * math.cos(th)
    kz1 = cmath.sqrt(eps1 * K0 ** 2 - kpar ** 2)
    E_bg = _layered_background(theirs, K0, kx, ky, phi, kz0, kz1, z_int, complex(eps0), complex(eps1),
                               complex(math.sqrt(eps0)), cmath.sqrt(eps1))[0]
    pts = _mesh_points(np.random.default_rng(7), 150)
    ref = _eval_cf(ngmesh, E_bg, pts)
    got = plane_wave_field(pts, LAM_M, th, phi, ours, [eps0, eps1], [z_int])
    # MEASURED 2026-12-12: <= 6e-16 of max|E| (the two constructions differ only in rounding)
    assert np.max(np.abs(got - ref)) < 1e-12 * np.max(np.abs(ref))


# ------------------------------------------------------------------------------------------------
# numpy == CoefficientFunction
# ------------------------------------------------------------------------------------------------
THICK_AU = ([1.0, 4.0, -50.0 + 3.0j, 2.25], [60.0, 20.0, -100.0])


@pytest.mark.parametrize("stack", ["A", "B", "thick"])
@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("parity", [None, (1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_cf_matches_numpy(ngmesh, stack, pol, parity):
    eps, zi = {"A": STACK_A, "B": STACK_B, "thick": THICK_AU}[stack]
    th, ph = math.radians(50.0), 0.9
    rng = np.random.default_rng(8)
    pts = _mesh_points(rng, 300)
    cf = lf.plane_wave_cf(LAM_M, th, ph, pol, eps, zi, parity=parity)
    got = _eval_cf(ngmesh, cf, pts)
    ref = plane_wave_field(pts, LAM_M, th, ph, pol, eps, zi, parity=parity)
    # per-point relative error against the local |E| (the field spans decades through the metal).
    # MEASURED 2026-12-12: <= 2.1e-15 relative (both evaluate the same exponent with the same constants)
    norm = np.linalg.norm(ref, axis=1)
    ok = norm > 0
    assert np.all(np.abs(got[~ok]) == 0.0)
    assert np.max(np.linalg.norm(got - ref, axis=1)[ok] / norm[ok]) < 1e-12
    eps_cf = _eval_cf(ngmesh, lf.stack_eps_cf(eps, zi), pts)[:, 0]
    eps_np = np.asarray(eps, complex)[np.searchsorted(-np.asarray(zi), -pts[:, 2], side="right")]
    assert np.array_equal(eps_cf, eps_np)


# ------------------------------------------------------------------------------------------------
# (6) a thick metal layer
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("pol", ["s", "p"])
def test_thick_gold_layer_no_overflow(pol):
    e_au, e_sub = -50.0 + 3.0j, 2.25
    th = math.radians(20.0)
    kpar = K0 * math.sin(th)
    kz = [K0 * math.cos(th), cmath.sqrt(e_au * K0 ** 2 - kpar ** 2), cmath.sqrt(e_sub * K0 ** 2 - kpar ** 2)]
    eps = [1.0, e_au, e_sub]
    if pol == "s":
        a, g = [1, 1, 1], kz
    else:
        a = [1.0, cmath.sqrt(e_au), math.sqrt(e_sub)]
        g = [kz[j] / eps[j] for j in range(3)]
    r01, r12 = (g[0] - g[1]) / (g[0] + g[1]), (g[1] - g[2]) / (g[1] + g[2])
    t01 = a[0] / a[1] * 2 * g[0] / (g[0] + g[1])
    t12 = a[1] / a[2] * 2 * g[1] / (g[1] + g[2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")            # any overflow / invalid RuntimeWarning fails
        for d in (500.0, 2000.0, 20000.0):
            zi = [0.0, -d]
            P = cmath.exp(1j * kz[1] * d) if kz[1].imag * d < 700 else 0j
            t_airy = t01 * t12 * P / (1 + r01 * r12 * P * P)
            amp = stack_amplitudes(K0, kpar, eps, zi, pol)
            assert np.all(np.isfinite(amp))
            # Airy closed form; MEASURED 2026-12-12: relative deviation <= 3.3e-16 at 500 and 2000 nm
            assert abs(amp[2, 1] - t_airy) <= 1e-12 * abs(t_airy) + 1e-300
            if d == 500.0:
                T = reflectance_transmittance(K0, kpar, eps, zi, pol)[1]
                assert 1e-22 < T < 1e-17           # ~ exp(-2 Im kz d) = exp(-44.6) times interface factors
            if d == 20000.0:
                assert amp[2, 1] == 0.0            # underflowed, not NaN
                r_semi = (g[0] - g[1]) / (g[0] + g[1])
                assert abs(amp[0, 0] - r_semi) < 1e-15
            z = np.concatenate([np.linspace(50, 0, 5), np.linspace(0, -d, 50), np.linspace(-d, -d - 3000, 5)])
            pts = np.column_stack([np.full(z.size, 1.0), np.full(z.size, -2.0), z])
            E = plane_wave_field(pts, LAM_M, th, 0.3, pol, eps, zi)
            assert np.all(np.isfinite(E))
            # decays monotonically through the upper half of the gold (near the bottom the wave
            # reflected by the gold/glass interface forms a standing pattern)
            inside = np.linalg.norm(E[5:30], axis=1)
            assert np.all(np.diff(inside) <= 1e-12 * inside[0])


# ------------------------------------------------------------------------------------------------
# (7) refusals
# ------------------------------------------------------------------------------------------------
def test_refusals():
    eps, zi = STACK_A
    with pytest.raises(ValueError, match="superstrate"):
        stack_amplitudes(K0, 0.0, [1.0 + 0.01j, 2.0], [0.0], "s")
    with pytest.raises(ValueError, match="superstrate"):
        stack_amplitudes(K0, 0.0, [-2.0, 2.0], [0.0], "s")
    with pytest.raises(ValueError, match="light line"):
        stack_amplitudes(K0, K0, [1.0, 2.0], [0.0], "s")
    with pytest.raises(ValueError, match="light line"):
        stack_amplitudes(K0, 1.2 * K0, [1.0, 2.0], [0.0], "p")
    with pytest.raises(ValueError, match="theta"):
        plane_wave_field(np.zeros((1, 3)), LAM_M, math.pi / 2, 0.0, "s", eps, zi)
    with pytest.raises(ValueError, match="theta"):
        plane_wave_field(np.zeros((1, 3)), LAM_M, -0.1, 0.0, "s", eps, zi)
    with pytest.raises(ValueError, match="DECREASING"):
        stack_amplitudes(K0, 0.0, [1.0, 2.0, 3.0], [0.0, 0.0], "s")
    with pytest.raises(ValueError, match="DECREASING"):
        stack_amplitudes(K0, 0.0, [1.0, 2.0, 3.0], [0.0, 10.0], "s")
    with pytest.raises(ValueError, match="N - 1"):
        stack_amplitudes(K0, 0.0, [1.0, 2.0, 3.0], [0.0], "s")
    with pytest.raises(ValueError, match="gain"):
        stack_amplitudes(K0, 0.0, [1.0, 2.0 - 0.1j, 3.0], [0.0, -10.0], "s")
    with pytest.raises(ValueError, match="light line"):
        stack_amplitudes(K0, K0, [4.0, 1.0, 3.0], [0.0, -10.0], "s")   # kz_1 = 0 exactly
    for bad in ("x", "y", 0, None):
        with pytest.raises(PolarizationVocabularyError):
            stack_amplitudes(K0, 0.0, eps, zi, bad)
        with pytest.raises(PolarizationVocabularyError):
            plane_wave_field(np.zeros((1, 3)), LAM_M, 0.1, 0.0, bad, eps, zi)
    for bad in ((0, 1), (1,), 1, (2, -1)):
        with pytest.raises(ValueError, match="parity"):
            plane_wave_field(np.zeros((1, 3)), LAM_M, 0.1, 0.0, "s", eps, zi, parity=bad)
    with pytest.raises(ValueError, match="shape"):
        plane_wave_field(np.zeros((3,)), LAM_M, 0.1, 0.0, "s", eps, zi)
    # the unconditional aliases are accepted and identical
    pts = np.array([[1.0, 2.0, 3.0], [4.0, -5.0, -6.0]])
    assert np.array_equal(plane_wave_field(pts, LAM_M, 0.3, 0.2, "TE", eps, zi),
                          plane_wave_field(pts, LAM_M, 0.3, 0.2, "s", eps, zi))
    assert np.array_equal(plane_wave_field(pts, LAM_M, 0.3, 0.2, "tm", eps, zi),
                          plane_wave_field(pts, LAM_M, 0.3, 0.2, "p", eps, zi))
