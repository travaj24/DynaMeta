"""Analytic electric field of a plane wave in an N-layer planar stack, with mirror-parity projection.

WHAT IT IS FOR.  The background field E_bg of a scattered-field finite-element solve in which an
isolated particle is the scatterer and a laterally infinite planar stack (superstrate / thin
dielectric films / metal substrate) is the background, at oblique incidence.  The scattered-field
source is k0^2 (eps - eps_bg) E_bg on the particle, so this field enters every right-hand side
directly: its accuracy is the accuracy of the solve's source.  The projection onto the four
mirror-parity classes lets a quarter domain (x, y >= 0) carry an oblique wave.

PHYSICS.  Each layer is homogeneous and isotropic; Maxwell's equations reduce to a superposition of
one up- and one down-going plane wave per layer, coupled by continuity of tangential E and
tangential H at every interface (mu = 1).  SI, time dependence exp(-i omega t), Im eps > 0 is loss.
Lengths of points and interfaces in nm (the mesh unit); the public wavelength in metres.

GEOMETRY AND CONVENTIONS (fixed here -- everything below depends on them)
------------------------------------------------------------------------------------------------
  z is the stack normal and points UP, from the substrate into the superstrate.
  eps = [eps_0, eps_1, ..., eps_{N-1}] is listed TOP to BOTTOM: eps_0 is the semi-infinite
  superstrate (real and > 0), eps_{N-1} the semi-infinite substrate (any passive eps, metals
  included).  z_interfaces_nm = [z_01, z_12, ..., z_{N-2,N-1}], STRICTLY DECREASING; layer j
  occupies z_{j,j+1} < z < z_{j-1,j}.  A point exactly on an interface is assigned to the layer
  BELOW it (only E_z, which jumps there, notices).

  The wave ARRIVES FROM ABOVE.  With k0 = 2 pi / lambda, n0 = sqrt(eps_0) and polar angle theta
  measured in the superstrate:
      k_par = n0 k0 sin(theta),   (kx, ky) = k_par (cos phi, sin phi),
      kz_j  = sqrt(eps_j k0^2 - k_par^2) on the passive branch (Re >= 0, Im >= 0;
              ``resonance._outgoing_sqrt``), so kz_0 = n0 k0 cos(theta) > 0 is real.
      the incident wave varies as exp(i (kx x + ky y - kz_0 z)): it TRAVELS along the unit vector
          k_inc = (sin th cos ph, sin th sin ph, -cos th)            (downward, toward +k_par)
      i.e. it comes FROM the direction (-sin th cos ph, -sin th sin ph, +cos th).  Note the
      azimuth phi + pi of that source direction: a reciprocity driver that wants the emission into
      the direction (theta_out, phi_out) must pass phi = phi_out + pi.
  Every partial wave in every layer carries the same lateral factor exp(i (kx x + ky y)); a
  down-going wave varies as exp(-i kz_j z) and therefore decays DOWNWARD (away from the side the
  light comes from) in a lossy or evanescent layer; an up-going wave as exp(+i kz_j z), decaying
  upward.

  Unit vectors (kh, sh, z^ right-handed: kh x sh = z^):
      kh = (cos phi, sin phi, 0),        sh = (-sin phi, cos phi, 0)
      s:  E along e_s = sh in every layer, for both partial waves.
      p:  down-going  e_p,dn,j = ( kz_j kh + k_par z^) / (n_j k0)
          up-going    e_p,up,j = (-kz_j kh + k_par z^) / (n_j k0),   n_j = sqrt(eps_j) (principal)
          -> the incident p vector is e_p = (cos th cos ph, cos th sin ph, +sin th), |e_p| = 1.
      Each triple (e_s, e_p, k) is right-handed: e_s x e_p = k / (n_j k0) for both partial waves.
      AT THETA = 0 the plane of incidence is fixed by phi: 'p' is E along (cos phi, sin phi, 0)
      and 's' is E along (-sin phi, cos phi, 0).  At phi = 0: 'p' = +x, 's' = +y.
  Incident field (unit |E|, for p as well -- not unit H):
      E_inc(r) = e_pol exp(i (kx x + ky y - kz_0 z)),  phase ZERO AT THE ORIGIN x = y = z = 0
  (the same phase origin as ``solver._layered_background``; the field there agrees with this one
  for two media, gated in tests/test_layered_field.py).

  Polarization vocabulary: the 'sp' family of ``dynameta.core.polarization`` ('s', 'p', and the
  unconditional aliases 'te'/'tm', case-insensitive).  Lab 'x'/'y' are REFUSED (azimuth-dependent).

PARTIAL-WAVE AMPLITUDES (``stack_amplitudes``).  In layer j
      E = U_j e_up,j exp(+i kz_j (z - zb_j)) + D_j e_dn,j exp(-i kz_j (z - zt_j))     (x lateral)
  with zt_j the TOP interface of layer j and zb_j its BOTTOM interface (both = z_01 for the
  superstrate).  Each partial wave is referenced at the interface it ENTERS the layer through, so
  |each exponential| <= 1 everywhere inside a passive layer.  D_0 = 1 (unit incident wave, phase
  zero at z_01), U_{N-1} = 0.  ``plane_wave_field`` multiplies all amplitudes by
  exp(-i kz_0 z_01) to move the phase origin to z = 0.

  STABILITY.  The amplitudes come from the bottom-up Airy (S-matrix) recursion of the local
  reflection coefficient Gamma_j = U/D at the bottom of layer j,
      Gamma_j = (r_j + rho) / (1 + r_j rho),   rho = Gamma_{j+1} P_{j+1}^2,   P = exp(i kz d),
  followed by a top-down transfer D_{j+1} = t_j D_j P_j / (1 + r_j rho).  Only the decaying
  factor P (|P| <= 1) is ever formed -- never a growing exponential -- so a layer many skin depths
  thick underflows gracefully to zero transmission instead of overflowing (gated: 500 nm, 2 um and
  20 um of eps = -50 + 3j at 1 um).  Interface coefficients, for "admittances" g = kz (s) or
  g = kz / eps (p) and field scales a = 1 (s) or a = n (p):
      r = (g_a - g_b) / (g_a + g_b),   t = (a_a / a_b) 2 g_a / (g_a + g_b)   (a above, b below)
  -- for p these are exactly Born & Wolf's / Byrnes-tmm's E-field coefficients in the right-handed
  convention above (r_p = -r_s at normal incidence).

  MAPPING TO THE ``tmm`` PACKAGE (Byrnes; a dev dependency used as the independent oracle).  tmm's
  light travels toward +z_tmm INTO the stack with its in-plane axis x_tmm along k_par, so
  x_tmm = kh, z_tmm = -z^ and y_tmm = -sh.  Then, for unit incidence in both: r(here) = tmm 'r' for
  both polarizations; D_j = tmm vw_list[j][0], U_j = tmm vw_list[j][1] exp(-i kz_j d_j) (tmm
  references both waves at the TOP of the layer) -- except in a LOSSLESS EVANESCENT layer, where
  tmm takes kz_tmm = -kz_j (its 'forward' wave grows into the stack) and the labels swap:
  D_j = w_j, U_j = v_j exp(i kz_tmm d_j); and the fields map as
      s:  E . sh = Ey_tmm,        p:  E . kh = Ex_tmm,   E . z^ = -Ez_tmm
  (tmm's phase origin is the first interface: multiply tmm by exp(-i kz_0 z_01)).

MIRROR-PARITY CLASSES (``parity=(sx, sy)``, sx, sy in {+1, -1}).  The mirror actions on a vector
field are (M_x E)(x, y, z) = (-E_x, E_y, E_z)(-x, y, z) and (M_y E)(x, y, z) = (E_x, -E_y, E_z)(x, -y, z);
the class field is the projection
      E_class = (1/4) sum_{a, b in {0, 1}} sx^a sy^b  M_x^a M_y^b E,
which satisfies M_x E_class = sx E_class and M_y E_class = sy E_class, and the four classes sum
to E.  Since E_i = F_i(z) exp(i kx x) exp(i ky y), the projection is closed-form:
      E_class,i = F_i(z) X_i(x) Y_i(y),
      X_i = cos(kx x) if sx * mx_i = +1 else i sin(kx x),     mx = (-1, +1, +1)
      Y_i = cos(ky y) if sy * my_i = +1 else i sin(ky y),     my = (+1, -1, +1)
  Walls: sx = +1 -> E_x = 0 and n x curl E = 0 on x = 0 (the NATURAL wall of an H(curl) solve,
  "PMC"); sx = -1 -> E_y = E_z = 0 on x = 0 (DIRICHLET wall, "PEC").  Likewise y.
  At normal incidence and phi = 0, 'p' (E along +x) lives entirely in class (-1, +1) and 's' (E
  along +y) in class (+1, -1); the other three classes are identically zero.

COST.  ``stack_amplitudes``: O(N) scalar work.  ``plane_wave_field``: one vectorised pass over the M
points, O(M) time and memory (about ten transient complex M-vectors; layer lookup by
``np.searchsorted``, O(M log N)).  ``plane_wave_cf``: per point, one (s) or two (p) IfPos chains of
N - 1 selections over 2x2 constants, two complex exponentials (one vector node), two small
matrix-vector products and, for a parity class, up to six real trig evaluations; every node is
consumed once (see :func:`plane_wave_cf` for the measured cost).  The exponent is always formed
with the point's OWN layer constants, so no growing exponential is evaluated anywhere, in numpy or
in ngsolve.

ACCURACY (MEASURED 2026-12-12, tests/test_layered_field.py).  Against tmm: r, R, T and the field in
every layer to <= 2.6e-15; interface conditions to rounding; energy balance (R + T + volume
absorption) to 8e-16; ngsolve CF vs numpy to ~2e-15 per point relative.

LIMITS.  Isotropic, local, non-magnetic layers; passive (Im eps >= 0 in every layer; a gain layer
is refused); the superstrate is lossless (Im eps_0 = 0, required for a well-defined incident plane
wave and unit power normalisation); 0 <= theta < 90 deg.  A finite layer at its own light line
(kz_j = 0, where the field is linear in z and the two-exponential basis degenerates) is refused
for |kz_j| < 1e-10 k0; approaching it the error grows only as ~2e-17 k0 / |kz_j| (MEASURED
2026-12-12 on 10 / 100 / 1000 nm layers against a 60-digit direct solve: 1e-13 at
|kz_j| = 1.7e-4 k0, 1e-9 at the rounding floor 1.3e-8 k0).  On an exact pole of the
stack (only reachable with a lossless metal or lossless guide) the amplitudes are infinite and the
call raises.  ngsolve is imported lazily (only ``plane_wave_cf`` / ``stack_eps_cf`` need it).
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from dynameta.lazy_import import LazyModule
from dynameta.optics.resonance import _outgoing_sqrt

ng = LazyModule("ngsolve")

__all__ = [
    "stack_amplitudes",
    "reflection_amplitude",
    "reflectance_transmittance",
    "plane_wave_field",
    "plane_wave_cf",
    "stack_eps_cf",
]

# Mirror sign of each Cartesian component under M_x and M_y (see the module docstring).
_MX = (-1, 1, 1)
_MY = (1, -1, 1)
# Logarithm used for an amplitude that is exactly zero (substrate up-wave, or an underflowed one):
# exp(-1000) is exactly 0.0 in double precision.
_LOG_ZERO = -1000.0


# ------------------------------------------------------------------------------------------------
# validation
# ------------------------------------------------------------------------------------------------
def _norm_pol(pol, where: str) -> str:
    if pol in ("s", "p"):
        return pol
    from dynameta.core.polarization import accept_pol
    return accept_pol(pol, "sp", where=where)


def _check_stack(eps, z_interfaces_nm, where: str) -> Tuple[Tuple[complex, ...], np.ndarray]:
    eps_t = tuple(complex(e) for e in np.atleast_1d(np.asarray(eps, dtype=complex)))
    zi = np.atleast_1d(np.asarray(z_interfaces_nm, dtype=float))
    n = len(eps_t)
    if n < 2:
        raise ValueError("{}: eps must list at least the superstrate and the substrate (got {} "
                         "value(s)).".format(where, n))
    if zi.ndim != 1 or zi.size != n - 1:
        raise ValueError("{}: z_interfaces_nm must hold N - 1 = {} interface heights for N = {} "
                         "media (top to bottom); got {}.".format(where, n - 1, n, zi.size))
    if not np.all(np.isfinite(zi)):
        raise ValueError("{}: z_interfaces_nm must be finite; got {}.".format(where, zi))
    if zi.size > 1 and not np.all(np.diff(zi) < 0.0):
        raise ValueError("{}: z_interfaces_nm must be STRICTLY DECREASING (listed top to bottom, "
                         "layer j between z_(j,j+1) and z_(j-1,j)); got {}. Merge or drop "
                         "zero-thickness layers.".format(where, zi.tolist()))
    if not all(cmath.isfinite(e) for e in eps_t):
        raise ValueError("{}: every eps must be finite; got {}.".format(where, eps_t))
    e0 = eps_t[0]
    if e0.imag != 0.0 or not e0.real > 0.0:
        raise ValueError("{}: the superstrate eps_0 must be real and positive (lossless), got {}. "
                         "A lossy or negative superstrate has no unit-power incident plane wave; "
                         "put the absorbing medium below the top interface.".format(where, e0))
    bad = [j for j, e in enumerate(eps_t) if e.imag < 0.0]
    if bad:
        raise ValueError("{}: layer(s) {} have Im eps < 0 (gain). This module solves PASSIVE stacks "
                         "only (exp(-i omega t), Im eps > 0 = loss); check the sign convention of "
                         "the material data.".format(where, bad))
    return eps_t, zi


# ------------------------------------------------------------------------------------------------
# amplitudes
# ------------------------------------------------------------------------------------------------
def _amplitudes(k0: float, kpar: float, eps, zi, pol: str, where: str):
    """(U, D, kz, n) as tuples of Python complex; see :func:`stack_amplitudes`."""
    k0 = float(k0)
    kpar = float(kpar)
    if not (k0 > 0.0 and math.isfinite(k0)):
        raise ValueError("{}: k0 must be positive and finite, got {}.".format(where, k0))
    if not (kpar >= 0.0 and math.isfinite(kpar)):
        raise ValueError("{}: kpar must be >= 0 and finite (the azimuth carries the direction), got "
                         "{}.".format(where, kpar))
    n_lay = len(eps)
    n0 = math.sqrt(eps[0].real)
    if not kpar < n0 * k0:
        raise ValueError("{}: kpar = {:.6g} is not below the superstrate light line n0 k0 = {:.6g}: "
                         "there is no propagating incident wave (grazing or evanescent). Use "
                         "theta < 90 deg.".format(where, kpar, n0 * k0))
    kz = [_outgoing_sqrt(e * k0 * k0 - kpar * kpar) for e in eps]
    for j in range(1, n_lay - 1):
        if abs(kz[j]) < 1e-10 * k0:
            raise ValueError("{}: finite layer {} (eps = {}) sits exactly at its own light line "
                             "(kz = {:.3g}); the field there is linear in z and the up/down basis "
                             "degenerates. Perturb theta or eps slightly.".format(where, j, eps[j], kz[j]))
    if pol == "s":
        a = [1.0 + 0j] * n_lay
        g = list(kz)
    else:
        a = [_outgoing_sqrt(e) for e in eps]
        g = [kz[j] / eps[j] for j in range(n_lay)]
    try:
        r = [(g[j] - g[j + 1]) / (g[j] + g[j + 1]) for j in range(n_lay - 1)]
        t = [(a[j] / a[j + 1]) * 2.0 * g[j] / (g[j] + g[j + 1]) for j in range(n_lay - 1)]
        P = [1.0 + 0j] * n_lay
        for j in range(1, n_lay - 1):
            P[j] = cmath.exp(1j * kz[j] * (zi[j - 1] - zi[j]))
        # bottom-up: Gamma[j] = U/D (local values) at the bottom of layer j, j = 0 .. N-2
        gam = [0j] * (n_lay - 1)
        gam[n_lay - 2] = r[n_lay - 2]
        rho = [0j] * n_lay              # rho[j] = U/D at the TOP of layer j (j >= 1)
        for j in range(n_lay - 3, -1, -1):
            rho[j + 1] = gam[j + 1] * P[j + 1] * P[j + 1]
            gam[j] = (r[j] + rho[j + 1]) / (1.0 + r[j] * rho[j + 1])
        # top-down transfer of the down-going amplitude
        D = [0j] * n_lay
        U = [0j] * n_lay
        D[0] = 1.0 + 0j
        U[0] = gam[0]
        for j in range(n_lay - 1):
            D[j + 1] = t[j] * D[j] * P[j] / (1.0 + r[j] * rho[j + 1])
            if j + 1 <= n_lay - 2:
                U[j + 1] = gam[j + 1] * D[j + 1] * P[j + 1]
    except ZeroDivisionError:
        raise ValueError("{}: the stack has an exact pole at kpar = {:.6g} (a lossless guided or "
                         "surface mode reached from the superstrate); the field is infinite. Add the "
                         "material loss or move theta.".format(where, kpar)) from None
    if not all(cmath.isfinite(v) for v in U + D):
        raise ValueError("{}: non-finite amplitudes at kpar = {:.6g} -- on or numerically at a pole "
                         "of the stack. Add the material loss or move theta.".format(where, kpar))
    return tuple(U), tuple(D), tuple(kz), tuple(a)


def stack_amplitudes(k0: float, kpar: float, eps: Sequence[complex], z_interfaces_nm: Sequence[float],
                     pol: str) -> np.ndarray:
    """Up/down partial-wave amplitudes of a unit plane wave arriving from the top of the stack.

    Parameters
    ----------
    k0 : float
        Vacuum wavenumber in rad/nm (2 pi / lambda_nm).
    kpar : float
        In-plane wavenumber in rad/nm, 0 <= kpar < sqrt(eps_0) k0.
    eps, z_interfaces_nm : see the module docstring (top to bottom; interfaces strictly decreasing).
    pol : 's' or 'p' (or 'te'/'tm').

    Returns
    -------
    (N, 2) complex array: ``[:, 0]`` = U_j (up-going, referenced at the layer's BOTTOM interface),
    ``[:, 1]`` = D_j (down-going, referenced at its TOP interface); superstrate both at z_01.
    E-field amplitudes along e_s (s) or along e_p,up / e_p,dn (p) as defined in the module docstring.
    D_0 = 1, U_{N-1} = 0.  No exponential overflow for any layer thickness.
    """
    where = "stack_amplitudes"
    pol = _norm_pol(pol, where)
    eps_t, zi = _check_stack(eps, z_interfaces_nm, where)
    U, D, _, _ = _amplitudes(k0, kpar, eps_t, zi, pol, where)
    return np.column_stack([np.array(U, dtype=complex), np.array(D, dtype=complex)])


def reflection_amplitude(k0: float, kpar: float, eps: Sequence[complex], z_interfaces_nm: Sequence[float],
                         pol: str) -> complex:
    """Complex reflection amplitude r = U_0 / D_0 referenced at the TOP interface z_01 (both waves'
    phase measured there) -- the E-field ratio along e_s (s) or e_p,up / e_p,dn (p), equal to
    Byrnes-tmm's ``r`` for both polarizations (r_p = -r_s at normal incidence)."""
    where = "reflection_amplitude"
    pol = _norm_pol(pol, where)
    eps_t, zi = _check_stack(eps, z_interfaces_nm, where)
    U, D, _, _ = _amplitudes(k0, kpar, eps_t, zi, pol, where)
    return U[0] / D[0]


def reflectance_transmittance(k0: float, kpar: float, eps: Sequence[complex],
                              z_interfaces_nm: Sequence[float], pol: str) -> Tuple[float, float]:
    """(R, T): reflected power and power ENTERING the substrate, as fractions of the incident power
    (normal Poynting flux).  1 - R - T is the power absorbed in the finite layers (all of the
    absorption when the substrate is lossless; for a lossy substrate T is absorbed in it).

    T_s = Re(kz_sub) |D_sub|^2 / kz_0,  T_p = Re(kz_sub conj(n_sub) / n_sub) |D_sub|^2 / kz_0."""
    where = "reflectance_transmittance"
    pol = _norm_pol(pol, where)
    eps_t, zi = _check_stack(eps, z_interfaces_nm, where)
    U, D, kz, a = _amplitudes(k0, kpar, eps_t, zi, pol, where)
    R = abs(U[0]) ** 2
    ks = kz[-1] if pol == "s" else kz[-1] * a[-1].conjugate() / a[-1]
    T = ks.real * abs(D[-1]) ** 2 / kz[0].real
    return float(R), float(T)


# ------------------------------------------------------------------------------------------------
# per-layer field table shared by the numpy and the ngsolve evaluators
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _FieldTable:
    """Per-layer constants of the field.  In layer j (lateral factor L = exp(i(kx x + ky y))):
        tD = exp(kzm_j z + bD_j),  tU = exp(kzp_j z + bU_j)
        s:  E = sh (tD + tU) L
        p:  E = kh cT_j (tD - tU) L + z^ cZ_j (tD + tU) L
    with the amplitude and the phase origin folded into bD / bU."""
    pol: str
    kx: float
    ky: float
    kh: Tuple[float, float]
    sh: Tuple[float, float]
    zi: np.ndarray
    eps: Tuple[complex, ...]
    kzm: np.ndarray
    bD: np.ndarray
    kzp: np.ndarray
    bU: np.ndarray
    cT: np.ndarray
    cZ: np.ndarray


def _log_term(amp: complex, k: complex, zref: float) -> Tuple[complex, complex]:
    """(k, b) such that amp exp(k (z - zref)) = exp(k z + b); an exactly-zero amplitude gives
    (0, -1000), i.e. exactly 0 at every z (no growing exponential anywhere)."""
    if amp == 0:
        return 0j, complex(_LOG_ZERO)
    return k, cmath.log(amp) - k * zref


def _field_table(lambda_m: float, theta_rad: float, phi_rad: float, pol, eps, z_interfaces_nm,
                 where: str) -> _FieldTable:
    pol = _norm_pol(pol, where)
    eps_t, zi = _check_stack(eps, z_interfaces_nm, where)
    lam_nm = float(lambda_m) * 1e9
    if not (lam_nm > 0.0 and math.isfinite(lam_nm)):
        raise ValueError("{}: lambda_m must be positive and finite (metres), got {}.".format(where, lambda_m))
    th = float(theta_rad)
    ph = float(phi_rad)
    if not (0.0 <= th < 0.5 * math.pi) or not math.isfinite(ph):
        raise ValueError("{}: need 0 <= theta_rad < pi/2 (the wave arrives from the superstrate; "
                         "a negative theta is phi + pi) and a finite phi_rad; got theta = {}, "
                         "phi = {}.".format(where, theta_rad, phi_rad))
    k0 = 2.0 * math.pi / lam_nm
    n0 = math.sqrt(eps_t[0].real)
    kpar = n0 * k0 * math.sin(th)
    U, D, kz, a = _amplitudes(k0, kpar, eps_t, zi, pol, where)
    n_lay = len(eps_t)
    ph0 = cmath.exp(-1j * kz[0] * zi[0])           # phase origin z_01 -> z = 0 (|ph0| = 1)
    kzm = np.empty(n_lay, complex)
    bD = np.empty(n_lay, complex)
    kzp = np.empty(n_lay, complex)
    bU = np.empty(n_lay, complex)
    for j in range(n_lay):
        zt = zi[j - 1] if j >= 1 else zi[0]
        zb = zi[j] if j <= n_lay - 2 else zi[-1]
        kzm[j], bD[j] = _log_term(ph0 * D[j], -1j * kz[j], zt)
        kzp[j], bU[j] = _log_term(ph0 * U[j], 1j * kz[j], zb)
    if pol == "p":
        cT = np.array([kz[j] / (a[j] * k0) for j in range(n_lay)], complex)
        cZ = np.array([kpar / (a[j] * k0) for j in range(n_lay)], complex)
    else:
        cT = np.zeros(n_lay, complex)
        cZ = np.zeros(n_lay, complex)
    cph, sph = math.cos(ph), math.sin(ph)
    return _FieldTable(pol=pol, kx=kpar * cph, ky=kpar * sph, kh=(cph, sph), sh=(-sph, cph), zi=zi,
                       eps=eps_t, kzm=kzm, bD=bD, kzp=kzp, bU=bU, cT=cT, cZ=cZ)


def _check_parity(parity, where: str):
    if parity is None:
        return None
    try:
        sx, sy = parity
    except (TypeError, ValueError):
        raise ValueError("{}: parity must be None or a pair (sx, sy) with sx, sy in {{+1, -1}}; got "
                         "{!r}.".format(where, parity)) from None
    if sx not in (1, -1) or sy not in (1, -1):
        raise ValueError("{}: parity must be None or a pair (sx, sy) with sx, sy in {{+1, -1}}; got "
                         "{!r}.".format(where, parity))
    return int(sx), int(sy)


def _amplitude_consts(tab: _FieldTable):
    """Per Cartesian component: (constant direction factor, z-profile kind); kind 'w' = tD + tU
    (s), 'T' = cT (tD - tU) and 'Z' = cZ (tD + tU) (p)."""
    if tab.pol == "s":
        return ((tab.sh[0], "w"), (tab.sh[1], "w"), (0.0, "w"))
    return ((tab.kh[0], "T"), (tab.kh[1], "T"), (1.0, "Z"))


def _lateral_kind(i: int, sx: int, sy: int):
    """(x factor, y factor, constant) of component i in class (sx, sy): 'c' = cos, 's' = sin; the
    i's of the i sin factors are collected in the constant."""
    cst = 1.0 + 0j
    fx = "c" if sx * _MX[i] == 1 else "s"
    fy = "c" if sy * _MY[i] == 1 else "s"
    if fx == "s":
        cst *= 1j
    if fy == "s":
        cst *= 1j
    return fx, fy, cst


def _field_from_table(pts: np.ndarray, tab: _FieldTable, parity, idx: Optional[np.ndarray]) -> np.ndarray:
    """Vectorised evaluation; ``idx`` (layer index per point) overrides the layer lookup (the tests
    use it to evaluate one layer's analytic continuation across an interface)."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    if idx is None:
        idx = np.searchsorted(-tab.zi, -z, side="right")
    m = pts.shape[0]
    if parity is None:
        lat = (1j * tab.kx) * x + (1j * tab.ky) * y
        tD = np.exp(tab.kzm[idx] * z + tab.bD[idx] + lat)
        tU = np.exp(tab.kzp[idx] * z + tab.bU[idx] + lat)
        del lat
    else:
        tD = np.exp(tab.kzm[idx] * z + tab.bD[idx])
        tU = np.exp(tab.kzp[idx] * z + tab.bU[idx])
    prof = {}
    if tab.pol == "s":
        prof["w"] = tD + tU
    else:
        prof["T"] = tab.cT[idx] * (tD - tU)
        prof["Z"] = tab.cZ[idx] * (tD + tU)
    del tD, tU
    out = np.zeros((m, 3), complex)
    if parity is None:
        for i, (c, kind) in enumerate(_amplitude_consts(tab)):
            if c != 0.0:
                out[:, i] = c * prof[kind]
        return out
    sx, sy = parity
    trig = {}
    for i, (c, kind) in enumerate(_amplitude_consts(tab)):
        fx, fy, cst = _lateral_kind(i, sx, sy)
        if c == 0.0 or (fx == "s" and tab.kx == 0.0) or (fy == "s" and tab.ky == 0.0):
            continue
        for key, k, coord, f in (("x" + fx, tab.kx, x, fx), ("y" + fy, tab.ky, y, fy)):
            if key not in trig:
                trig[key] = np.cos(k * coord) if f == "c" else np.sin(k * coord)
        out[:, i] = (c * cst) * prof[kind] * (trig["x" + fx] * trig["y" + fy])
    return out


def plane_wave_field(points_nm, lambda_m: float, theta_rad: float, phi_rad: float, pol: str,
                     eps: Sequence[complex], z_interfaces_nm: Sequence[float], *,
                     parity: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Total E (incident + reflected + transmitted) of the unit plane wave at ``points_nm``.

    Parameters
    ----------
    points_nm : (M, 3) array of x, y, z in nm.
    lambda_m : vacuum wavelength in metres.
    theta_rad, phi_rad : polar angle in the superstrate (0 <= theta < pi/2) and azimuth of the
        in-plane wavevector; the wave travels along (sin th cos ph, sin th sin ph, -cos th).
    pol : 's' or 'p' (or 'te'/'tm'); unit |E| incident amplitude, phase zero at the origin.
    eps, z_interfaces_nm : the stack, top to bottom (module docstring).
    parity : None for the full field, or (sx, sy) for the mirror-class projection.

    Returns
    -------
    (M, 3) complex E.  One vectorised pass, O(M) memory.
    """
    where = "plane_wave_field"
    pts = np.asarray(points_nm, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("{}: points_nm must have shape (M, 3); got {}.".format(where, pts.shape))
    parity = _check_parity(parity, where)
    tab = _field_table(lambda_m, theta_rad, phi_rad, pol, eps, z_interfaces_nm, where)
    return _field_from_table(pts, tab, parity, None)


# ------------------------------------------------------------------------------------------------
# ngsolve CoefficientFunctions
# ------------------------------------------------------------------------------------------------
def _piecewise_z(values, zi):
    """IfPos chain in z: values[j] (a CF, any shape) in layer j; a point on an interface gets the
    layer below."""
    sel = values[-1]
    for j in range(len(values) - 2, -1, -1):
        sel = ng.IfPos(ng.z - float(zi[j]), values[j], sel)
    return sel


def stack_eps_cf(eps: Sequence[complex], z_interfaces_nm: Sequence[float]):
    """Background permittivity eps_bg(z) of the stack as a complex ngsolve CoefficientFunction
    (piecewise constant in z, matching :func:`plane_wave_cf`; mesh coordinates in nm)."""
    eps_t, zi = _check_stack(eps, z_interfaces_nm, "stack_eps_cf")
    return _piecewise_z([ng.CF(e) for e in eps_t], zi)


def _zero_or(v):
    return ng.CF(0j) if v is None else v


def plane_wave_cf(lambda_m: float, theta_rad: float, phi_rad: float, pol: str, eps: Sequence[complex],
                  z_interfaces_nm: Sequence[float], *, parity: Optional[Tuple[int, int]] = None):
    """The field of :func:`plane_wave_field` as a 3-component complex ngsolve CoefficientFunction
    of the mesh coordinates (nm), piecewise in z -- the background field of a scattered-field solve.

    Built so that every node is consumed exactly once (ngsolve evaluates a CF shared by two
    parents twice, and its non-real ``Compile()`` was MEASURED 2026-12-12 to remove none of that):
        arg = M(z) (z, 1) [+ i (kx x + ky y) (1, 1)],   M(z) = [[kzm, bD], [kzp, bU]]  (IfPos chain)
        T   = exp(arg)                                   (two complex exponentials, one vector node)
        s:  E = Lvec(x, y) [(1, 1) . T],                 Lvec = sh (times the parity factors)
        p:  E = K(x, y) [B(z) T],   B(z) = [[cT, -cT], [cZ, cZ]] (IfPos chain),
            K = [[kh_x, 0], [kh_y, 0], [0, 1]] (times the parity factors)

    MEASURED 2026-12-12 (ngsolve 6.2.2608, 3 threads, 40 738-tet box over a 4-layer stack,
    ``LinearForm((E_bg * v) dx(bonus_intorder=2))``): HCurl order 1 assembles in 0.045 s with a
    constant vector CF, 0.18 s (s) / 0.21 s (p) with this CF, full field or any parity class; order 2
    in 0.15 s vs 0.35 s (s) / 0.42 s (p).  Building the CF takes 4-7 ms.  (A first version that read
    the per-layer constants through shared component nodes cost 2.3-4.3x more.)
    """
    where = "plane_wave_cf"
    parity = _check_parity(parity, where)
    tab = _field_table(lambda_m, theta_rad, phi_rad, pol, eps, z_interfaces_nm, where)
    n_lay = len(tab.eps)
    M = _piecewise_z([ng.CF((complex(tab.kzm[j]), complex(tab.bD[j]), complex(tab.kzp[j]), complex(tab.bU[j])),
                            dims=(2, 2)) for j in range(n_lay)], tab.zi)
    arg = M * ng.CF((ng.z, 1.0))
    if parity is None and (tab.kx != 0.0 or tab.ky != 0.0):
        arg = arg + ((1j * tab.kx) * ng.x + (1j * tab.ky) * ng.y) * ng.CF((1.0, 1.0))
    T = ng.exp(arg)
    # lateral factor of each Cartesian component with the polarization's constant direction folded
    # in (None = identically zero)
    lat = []
    trig = {}
    for i, (c, _kind) in enumerate(_amplitude_consts(tab)):
        if c == 0.0:
            lat.append(None)
            continue
        if parity is None:
            lat.append(ng.CF(complex(c)))
            continue
        fx, fy, cst = _lateral_kind(i, *parity)
        if (fx == "s" and tab.kx == 0.0) or (fy == "s" and tab.ky == 0.0):
            lat.append(None)
            continue
        term = None
        for key, k, coord, f in (("x" + fx, tab.kx, ng.x, fx), ("y" + fy, tab.ky, ng.y, fy)):
            if k == 0.0:                       # cos(0) = 1
                continue
            if key not in trig:
                trig[key] = ng.cos(k * coord) if f == "c" else ng.sin(k * coord)
            term = trig[key] if term is None else term * trig[key]
        lat.append(ng.CF(complex(c * cst)) if term is None else complex(c * cst) * term)
    if tab.pol == "s":
        w = ng.CF((1.0, 1.0)) * T                          # tD + tU (inner product)
        return w * ng.CF(tuple(_zero_or(v) for v in lat))
    B = _piecewise_z([ng.CF((complex(tab.cT[j]), complex(-tab.cT[j]), complex(tab.cZ[j]), complex(tab.cZ[j])),
                            dims=(2, 2)) for j in range(n_lay)], tab.zi)
    K = ng.CF((_zero_or(lat[0]), 0j, _zero_or(lat[1]), 0j, 0j, _zero_or(lat[2])), dims=(3, 2))
    return K * (B * T)
