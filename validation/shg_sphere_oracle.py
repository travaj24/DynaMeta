"""ORACLE: a sphere in a uniform medium -- Mie theory and its surface second harmonic -- against the
open-domain particle solver (optics.particle_on_film + optics.shg_reciprocity).

WHAT IS TESTED.  ``ParticleOnFilm(substrate = superstrate material, layers=(), particle = a rounded box
with corner radius d/2 - 0.05 nm, a 2 nm shell of the medium itself, period_m=None)`` is a sphere
resting on z = 0 in a uniform medium (the builder refuses corner_radius = d/2 exactly; the shell is
needed because ``metal_surface_region(..., 'particle')`` refuses a particle without one).  Two
independent analytic oracles:

  ORACLE 1, Mie theory (implemented here from Bohren & Huffman ch. 4, exp(-i w t)): the linear field of
    ``ParticleFieldSolver.solve_normal('x')`` -- absorption, the field along rays through and around
    the sphere, and the normal field just inside the metal (the SHG pump quantity) -- for a gold-like
    sphere at the pump (1100 nm, eps -50+4j) and the second harmonic (550 nm, eps -10+1.5j) and a
    dielectric sphere (550 nm, eps 6).  The Mie code is checked against Bohren & Huffman's worked
    example (m = 1.55, x = 5.213: Qext = Qsca = 3.10543, Qback = 2.92534), against energy
    conservation with the absorption taken from the INTERNAL field (k0 Im eps int |E|^2), the
    interface conditions, and the Rayleigh limit.

  ORACLE 2, surface second harmonic of the sphere (chi_perp = the all-normal element; chi_par the
    library's tangential term), P = eps0 [chi_perp E_n^2 n + 2 chi_par E_n E_t], pump just INSIDE the
    metal, sheet just OUTSIDE.  Three references, all with the Mie pump field:
      (a) reciprocity: the library's own formula with the Mie field at 2w as the reciprocal field and
          an exact sphere quadrature (tests the FEM fields, the faceted surface quadrature, the class
          and image bookkeeping and the direction quadrature, with the formula in common);
      (b) a DIRECT solution without reciprocity: the sheet is expanded in vector spherical harmonics
          and the jump conditions of a dipole sheet in the medium (Delta E_t = -grad_s P_n / eps0
          eps1, n x Delta H = -i w P_t, Delta D_n = -div_s P_t) are solved multipole by multipole in
          the presence of the sphere; its far field tests the reciprocity formula itself (prefactor
          k2^4 Z0 / 8 pi^2, polarization labels, phase conventions);
      (c) Dadap, Shan & Heinz, JOSA B 21, 1328 (2004), eqs. (13)-(17), (27)-(28): the small-particle
          limit (effective dipole + quadrupole).  Their convention is Gaussian with
          P(t) = 2 Re[P exp(-2 i w t)]; the formulas are used in the unit-free form p = int P dV with P
          written in THIS library's convention (peak amplitudes, P = eps0 chi E E), so no numeric
          chi conversion enters.  The placement is mapped onto the library's: pump normal field
          inside the metal -> L_perp(w) = L_par(w) (eps' = eps2(w)); sheet outside -> L_perp(2w) =
          eps2(2w)/eps1 L_par(2w) (eps' = eps1).  (b) == (a) to rounding and (c) -> (a) as (k a)^2.

  Results are printed as tables; ``--figdir`` writes profile figures.  A handful of DEFECT PROBES
  check the library's handling of curved metal faces (see the gates marked so).

MEASURED 2026-12-12 (ngsolve 6.2.2608, 4 threads): see the module-level RESULTS note at the bottom of
the file and the printed tables.

Run:  python -m validation.shg_sphere_oracle            (levels A, B order 1 + A order 2 type1; ~8 min)
      python -m validation.shg_sphere_oracle --levels A,B,C --extra A:2t,B:2t --curved-demo B --pml-check \
          --figdir <dir>                                 (everything in the RESULTS note; ~25 min)
      python -m validation.shg_sphere_oracle --no-fem   (the analytic half only; ~40 s, no ngsolve)
Exit code: 0 when every gate passes (the two defects the first run of this script found, D1 and the
facet normals behind S3, are fixed in the library; the gates stay as regression probes), see RESULTS.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
from scipy.special import sph_harm_y, spherical_jn, spherical_yn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from validation._harness import Harness                                     # noqa: E402

# CODATA constants, deliberately NOT the library's (the oracle must not share them)
EPS0 = 8.8541878128e-12
Z0 = 376.730313668

# ---- the test case ------------------------------------------------------------------------------
D_NM, TS_NM, GAP_NM = 70.0, 2.0, 0.05          # diameter, medium shell, fillet shortfall (radius d/2 - gap)
A_NM = D_NM / 2.0
ZC_NM = TS_NM + A_NM                           # the sphere rests on the shell, the shell on z = 0
CENTRE = np.array([0.0, 0.0, ZC_NM])
LAM_P, LAM_S = 1100.0, 550.0                   # nm
EPS = {"w": (LAM_P, -50.0 + 4.0j), "2w": (LAM_S, -10.0 + 1.5j), "diel": (LAM_S, 6.0 + 0.0j)}
# mesh levels: (maxh particle, maxh shell [= surface facet size], maxh medium) in nm
LEVELS = {"A": (12.0, 6.0, 40.0), "B": (8.0, 4.0, 30.0), "C": (5.0, 2.5, 22.0)}


# =================================================================================================
# Mie theory (Bohren & Huffman, exp(-i w t), mu = 1)
# =================================================================================================
def _hn(n, z, d=False):
    return spherical_jn(n, z, derivative=d) + 1j * spherical_yn(n, z, derivative=d)


def mie_coeffs(m, x, nmax):
    """a_n, b_n (scattered) and c_n, d_n (internal), BH eqs. 4.52-4.53 with mu1 = mu = 1."""
    n = np.arange(1, nmax + 1)
    mx = m * x
    jx, jxp = spherical_jn(n, x), spherical_jn(n, x, derivative=True)
    hx, hxp = _hn(n, x), _hn(n, x, True)
    jm, jmp = spherical_jn(n, mx), spherical_jn(n, mx, derivative=True)
    xj, xh, mj = jx + x * jxp, hx + x * hxp, jm + mx * jmp           # [x j]', [x h]', [mx j(mx)]'
    a = (m ** 2 * jm * xj - jx * mj) / (m ** 2 * jm * xh - hx * mj)
    b = (jm * xj - jx * mj) / (jm * xh - hx * mj)
    c = (jx * xh - hx * xj) / (jm * xh - hx * mj)
    d = (m * jx * xh - m * hx * xj) / (m ** 2 * jm * xh - hx * mj)
    return a, b, c, d


def _nmax(x, extra):
    x = abs(x)
    return int(max(4, round(x + 4.05 * x ** (1.0 / 3.0) + 2))) + extra


def efficiencies(m, x, nmax=None):
    """(Qext, Qsca, Qabs = Qext - Qsca, Qback)."""
    nmax = nmax or _nmax(x, 8)
    a, b, _, _ = mie_coeffs(m, x, nmax)
    n = np.arange(1, nmax + 1)
    qe = 2.0 / x ** 2 * np.sum((2 * n + 1) * (a + b).real)
    qs = 2.0 / x ** 2 * np.sum((2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2))
    qb = abs(np.sum((2 * n + 1) * (-1.0) ** n * (a - b))) ** 2 / x ** 2
    return qe, qs, qe - qs, qb


def _pitau(nmax, mu):
    pi = np.zeros((nmax + 1,) + np.shape(mu))
    tau = np.zeros_like(pi)
    pi[1] = 1.0
    for n in range(2, nmax + 1):
        pi[n] = (2 * n - 1) / (n - 1) * mu * pi[n - 1] - n / (n - 1) * pi[n - 2]
    for n in range(1, nmax + 1):
        tau[n] = n * mu * pi[n] - (n + 1) * pi[n - 1]
    return pi[1:], tau[1:]


def _vsh_sum(cM, cN, rho, theta, phi, kind):
    """sum_n cM_n M_o1n + cN_n N_e1n (BH 4.50) in spherical components; kind 'j' or 'h'."""
    nmax = len(cM)
    f = spherical_jn if kind == "j" else (lambda n, z, derivative=False: _hn(n, z, derivative))
    ru, inv = np.unique(np.ravel(rho), return_inverse=True)           # radial functions once per radius
    nu = np.arange(1, nmax + 1)[:, None]
    z = f(nu, ru[None, :])[:, inv]
    zp = f(nu, ru[None, :], derivative=True)[:, inv]
    n = nu
    pi, tau = _pitau(nmax, np.cos(theta))
    dz = (z + rho * zp) / rho
    zr = z / rho
    cM, cN = np.asarray(cM)[:, None], np.asarray(cN)[:, None]
    st, cp, sp = np.sin(theta), np.cos(phi), np.sin(phi)
    Er = np.sum(cN * cp * n * (n + 1) * st * pi * zr, axis=0)
    Et = np.sum(cM * cp * pi * z + cN * cp * tau * dz, axis=0)
    Ep = np.sum(-cM * sp * tau * z - cN * sp * pi * dz, axis=0)
    ct = np.cos(theta)
    return np.stack([Er * st * cp + Et * ct * cp - Ep * sp, Er * st * sp + Et * ct * sp + Ep * cp,
                     Er * ct - Et * st], axis=-1)


class MieSphere:
    """Sphere of radius a (nm), permittivity eps_p, in a medium eps_m, vacuum wavelength lam (nm)."""

    def __init__(self, a_nm, eps_p, eps_m, lam_nm):
        self.a, self.eps_p, self.eps_m = float(a_nm), complex(eps_p), float(eps_m)
        self.nm = math.sqrt(self.eps_m)
        self.k0 = 2.0 * math.pi / lam_nm
        self.k = self.nm * self.k0
        m = np.sqrt(self.eps_p / self.eps_m + 0j)
        self.m = -m if m.imag < 0 else m
        self.x = self.k * self.a
        self.nmax = _nmax(abs(self.m) * self.x, 12)
        self.an, self.bn, self.cn, self.dn = mie_coeffs(self.m, self.x, self.nmax)
        n = np.arange(1, self.nmax + 1)
        self.En = 1j ** n * (2 * n + 1) / (n * (n + 1))

    def efficiencies(self):
        return efficiencies(self.m, self.x, self.nmax)

    def field_local(self, P, part="total"):
        """Mie frame (x-polarized, travelling +z, unit amplitude, phase zero at the centre); P in nm
        from the centre.  part: 'total' | 'int' (internal expansion) | 'ext' (incident + scattered) |
        'inc' | 'sca'."""
        P = np.asarray(P, float)
        r = np.maximum(np.linalg.norm(P, axis=1), 1e-9)
        th = np.arccos(np.clip(P[:, 2] / r, -1.0, 1.0))
        ph = np.arctan2(P[:, 1], P[:, 0])
        out = np.zeros((len(P), 3), complex)
        inside = (r < self.a) if part == "total" else np.full(len(P), part == "int")
        if inside.any():
            i = inside
            out[i] = _vsh_sum(self.En * self.cn, -1j * self.En * self.dn, self.m * self.k * r[i], th[i], ph[i], "j")
        o = ~inside
        if o.any():
            if part in ("total", "ext", "inc"):
                out[o, 0] += np.exp(1j * self.k * P[o, 2])
            if part in ("total", "ext", "sca"):
                out[o] += _vsh_sum(-self.En * self.bn, 1j * self.En * self.an, self.k * r[o], th[o], ph[o], "h")
        return out

    def field_lab(self, P_lab, centre, kdir, epol, part="total"):
        """Unit plane wave along kdir with polarization epol (real unit vectors), PHASE ZERO AT THE LAB
        ORIGIN (the library's convention), sphere centred at ``centre``; P_lab in nm."""
        kdir = np.asarray(kdir, float) / np.linalg.norm(kdir)
        ex = np.asarray(epol, float) - np.dot(epol, kdir) * kdir
        ex /= np.linalg.norm(ex)
        Rm = np.stack([ex, np.cross(kdir, ex), kdir])
        loc = (np.asarray(P_lab, float) - centre) @ Rm.T
        return (self.field_local(loc, part) * np.exp(1j * self.k * np.dot(kdir, centre))) @ Rm

    def int_E2(self, nr=40, nt=48, nphi=48):
        """int |E|^2 dV over the sphere (nm^3) for unit incident amplitude, from the internal field."""
        xr, wr = np.polynomial.legendre.leggauss(nr)
        r, wr = 0.5 * self.a * (xr + 1), 0.5 * self.a * wr
        xt, wt = np.polynomial.legendre.leggauss(nt)
        ph = (np.arange(nphi) + 0.5) * 2 * math.pi / nphi
        Rg, T, Ph = np.meshgrid(r, np.arccos(xt), ph, indexing="ij")
        W = np.broadcast_to((wr * r ** 2)[:, None, None] * wt[None, :, None] * (2 * math.pi / nphi), Rg.shape)
        P = np.stack([Rg * np.sin(T) * np.cos(Ph), Rg * np.sin(T) * np.sin(Ph), Rg * np.cos(T)], -1).reshape(-1, 3)
        E = self.field_local(P, "int")
        return float(np.sum(W.reshape(-1) * np.sum(abs(E) ** 2, 1)))

    def qabs_volume(self):
        return self.k0 * self.eps_p.imag * self.int_E2() / (self.nm * math.pi * self.a ** 2)


def mie(tag, a=A_NM):
    lam, eps = EPS[tag]
    return MieSphere(a, eps, 1.0, lam)


# =================================================================================================
# surface second harmonic of a sphere: reciprocity, direct multipoles, Dadap small-particle limit
# =================================================================================================
def arriving(theta, phi):
    """The library's reciprocal plane wave of label (theta, phi) (optics.layered_field):
    (travel direction, e_s, e_p, emission direction u)."""
    st, ct, sp, cp = math.sin(theta), math.cos(theta), math.sin(phi), math.cos(phi)
    return (np.array([st * cp, st * sp, -ct]), np.array([-sp, cp, 0.0]),
            np.array([ct * cp, ct * sp, st]), np.array([-st * cp, -st * sp, ct]))


class SphereSHG:
    """Surface SHG of a sphere (radius a_nm, centre in lab nm) pumped by a unit plane wave along -z
    polarized x, medium eps 1.  Library conventions throughout."""

    def __init__(self, a_nm, centre_nm, lam_pump_nm, eps_w, eps_2w, nt=48, nphi=96):
        self.a, self.c = float(a_nm), np.asarray(centre_nm, float)
        self.eps_w, self.eps_2w = complex(eps_w), complex(eps_2w)
        self.mie_w = MieSphere(a_nm, eps_w, 1.0, lam_pump_nm)
        self.mie_2w = MieSphere(a_nm, eps_2w, 1.0, 0.5 * lam_pump_nm)
        x, w = np.polynomial.legendre.leggauss(nt)
        ph = (np.arange(nphi) + 0.5) * 2 * math.pi / nphi
        T, Pg = np.meshgrid(np.arccos(x), ph, indexing="ij")
        self.T, self.P = T.ravel(), Pg.ravel()
        self.w_ang = np.broadcast_to(w[:, None] * (2 * math.pi / nphi), T.shape).ravel().copy()
        self.n = np.stack([np.sin(self.T) * np.cos(self.P), np.sin(self.T) * np.sin(self.P), np.cos(self.T)], -1)
        self.pts = self.c + self.a * self.n
        f = self.mie_w.field_lab(self.pts, self.c, [0, 0, -1], [1, 0, 0], part="int")   # just inside
        self.fn = np.sum(f * self.n, 1)
        self.ft = f - self.fn[:, None] * self.n
        self.k2 = 2 * math.pi / (0.5 * lam_pump_nm * 1e-9)                              # 1/m

    # (a) reciprocity
    def overlaps(self, theta, phi):
        """(pol s, p) x (perp, par) overlaps, m^2 -- the quantity of EmissionBasis.normal_overlaps."""
        kd, es, ep, _u = arriving(theta, phi)
        out = np.zeros((2, 2), complex)
        w = self.w_ang * self.a ** 2
        for ip, e in enumerate((es, ep)):
            E = self.mie_2w.field_lab(self.pts, self.c, kd, e, part="ext")             # just outside
            En = np.sum(E * self.n, 1)
            Et = E - En[:, None] * self.n
            out[ip, 0] = np.sum(w * self.fn ** 2 * En)
            out[ip, 1] = np.sum(w * 2 * self.fn * np.sum(self.ft * Et, 1))
        return out * 1e-18

    def pref(self):
        return self.k2 ** 4 * Z0 / (8 * math.pi ** 2)

    def intensity_recip(self, theta, phi, chi_perp, chi_par=0.0):
        M = self.overlaps(theta, phi)
        return self.pref() * np.abs(chi_perp * M[:, 0] + chi_par * M[:, 1]) ** 2       # (s, p)

    # (b) direct multipole solution of the radiating sheet with the sphere present
    def direct_setup(self, chi_perp, chi_par=0.0, L=14):
        a_m, K = self.a * 1e-9, self.k2
        k2s = np.sqrt(self.eps_2w + 0j) * K
        k2s = -k2s if k2s.imag < 0 else k2s
        Pn = EPS0 * chi_perp * self.fn ** 2                                             # C/m per (V/m)^2
        Pt = EPS0 * 2 * chi_par * self.fn[:, None] * self.ft
        eth = np.stack([np.cos(self.T) * np.cos(self.P), np.cos(self.T) * np.sin(self.P), -np.sin(self.T)], -1)
        eph = np.stack([-np.sin(self.P), np.cos(self.P), 0 * self.P], -1)
        self.B, self.C = {}, {}
        for l in range(1, L + 1):
            jl, jlp = spherical_jn(l, k2s * a_m), spherical_jn(l, k2s * a_m, derivative=True)
            hl, hlp = _hn(l, K * a_m), _hn(l, K * a_m, True)
            psi_j, psi_h = jl + k2s * a_m * jlp, hl + K * a_m * hlp                    # d/dr [r z_l(kr)] at a
            for m in range(-l, l + 1):
                g = self._grad_Y(l, m, self.T, self.P, eth, eph)
                rxg = np.cross(self.n, g)
                Y = sph_harm_y(l, m, self.T, self.P)
                p = np.sum(self.w_ang * Pn * np.conj(Y))
                al = np.sum(self.w_ang * np.sum(Pt * np.conj(g), 1)) / (l * (l + 1))
                be = np.sum(self.w_ang * np.sum(Pt * np.conj(rxg), 1)) / (l * (l + 1))
                # TM: E_t jump -p/eps0 eps1 ; H_t jump from the gradient part of P_t
                B, _A = np.linalg.solve(np.array([[psi_h, -psi_j], [hl, -self.eps_2w * jl]]),
                                        np.array([-p / EPS0, al / EPS0]))
                # TE: E_t continuous ; n x Delta H = -i w P_t (curl part)
                Co, _Ci = np.linalg.solve(np.array([[hl, -jl], [psi_h, -psi_j]]),
                                          np.array([0.0, K ** 2 * a_m * be / EPS0]))
                self.B[(l, m)], self.C[(l, m)] = B, Co

    @staticmethod
    def _grad_Y(l, m, T, P, eth, eph):
        Y = sph_harm_y(l, m, T, P)
        Y1 = sph_harm_y(l, m + 1, T, P) if m + 1 <= l else 0.0 * Y
        dth = m / np.tan(T) * Y + math.sqrt((l - m) * (l + m + 1)) * np.exp(-1j * P) * Y1
        dph = 1j * m / np.sin(T) * Y
        return np.asarray(dth)[..., None] * eth + np.asarray(dph)[..., None] * eph

    def intensity_direct(self, theta, phi):
        _kd, es, ep, u = arriving(theta, phi)
        th = min(max(math.acos(max(-1.0, min(1.0, u[2]))), 1e-9), math.pi - 1e-9)
        ph = math.atan2(u[1], u[0])
        eth = np.array([math.cos(th) * math.cos(ph), math.cos(th) * math.sin(ph), -math.sin(th)])
        eph = np.array([-math.sin(ph), math.cos(ph), 0.0])
        rh = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
        E = np.zeros(3, complex)
        for (l, m), B in self.B.items():
            g = self._grad_Y(l, m, np.array(th), np.array(ph), eth, eph)
            E += B * (-1j) ** l * g - self.C[(l, m)] * (-1j) ** (l + 1) / self.k2 * np.cross(rh, g)
        # r E_far; dP/dOmega = |r E|^2 / 2 Z0 and I_pump = 1 / 2 Z0 for the unit peak pump
        return 2 * Z0 * np.abs(np.array([E @ es, E @ ep])) ** 2

    # (c) Dadap, Shan, Heinz 2004, converted (see the module docstring)
    def intensity_dadap(self, theta, phi, chi_perp, chi_par=0.0):
        e1, ew, e2w = 1.0, self.eps_w, self.eps_2w

        def Lp(l, e2):                                                  # L_par^El, eq. (28a)
            return (2 * l + 1) * e1 / (l * e2 + (l + 1) * e1)
        chi1 = (chi_perp * (e2w / e1) * Lp(1, e2w) * Lp(1, ew) * Lp(2, ew)
                - chi_par * (Lp(1, e2w) * Lp(1, ew) * Lp(2, ew) - 1.5 * Lp(1, e2w) * Lp(2, ew) * Lp(1, ew)
                             + 2.5 * Lp(1, e2w) * Lp(1, ew)))           # eq. (27a), L^M1 = 1, no bulk
        chi2 = chi_perp * (e2w / e1) * Lp(2, e2w) * Lp(1, ew) ** 2 + 3 * chi_par * Lp(2, e2w) * Lp(1, ew) ** 2
        a = self.a * 1e-9
        k1, K1 = 0.5 * self.k2, self.k2
        p0 = 8j * math.pi / 15 * k1 * a ** 3 * EPS0 * chi1                # eq. (13a), peak, per unit E0^2
        kappa = K1 * chi2 / (k1 * chi1)                                   # eq. (16)
        _kd, es, ep, u = arriving(theta, phi)
        khat, e0 = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
        peff = p0 * (khat - kappa * np.dot(u, e0) * e0)                   # eq. (15)
        pperp = peff - np.dot(peff, u) * u
        # SI dipole radiation, peak amplitudes, divided by I_pump^2 = (1 / 2 Z0)^2
        return K1 ** 4 * Z0 / (8 * math.pi ** 2 * EPS0 ** 2) * np.array([abs(pperp @ es) ** 2, abs(pperp @ ep) ** 2])


def sigma_ref(fun, na_edges=(0.7, 0.9), n_theta=(10, 5), nphi=24):
    """Collected power / I^2 within each NA: Gauss-Legendre in cos(theta) per band x nphi azimuths over
    the FULL circle (no symmetry assumed).  fun(theta, phi) -> (n_cases, 2 pols) intensities."""
    out = None
    lo = 0.0
    ph = (np.arange(nphi) + 0.5) * 2 * math.pi / nphi
    for b, (hi, n) in enumerate(zip(na_edges, n_theta)):
        u_hi, u_lo = math.sqrt(1 - lo ** 2), math.sqrt(1 - hi ** 2)
        x, w = np.polynomial.legendre.leggauss(n)
        for uq, wq in zip(0.5 * (u_hi - u_lo) * x + 0.5 * (u_hi + u_lo), 0.5 * (u_hi - u_lo) * w):
            for p in ph:
                I = np.asarray(fun(math.acos(uq), p)).sum(-1)
                if out is None:
                    out = np.zeros((I.size, len(na_edges)))
                out[:, b:] += wq * 2 * math.pi / nphi * I.reshape(-1, 1)
        lo = hi
    return out


# =================================================================================================
# the finite-element side
# =================================================================================================
def build_sphere(level, buf_nm=150.0, pml_nm=250.0, curve=1):
    from dynameta.optics.particle_on_film import ParticleOnFilm, ParticleSpec, ParticleMeshSpec, build_particle_on_film
    hp, hs, hm = LEVELS[level]
    spec = ParticleOnFilm("med", (), ParticleSpec("metal", (D_NM * 1e-9,) * 3, corner_radius_m=(A_NM - GAP_NM) * 1e-9,
                                                  shell_thickness_m=TS_NM * 1e-9, shell_material="med"), "med", None)
    ms = ParticleMeshSpec(symmetry="quarter", maxh_particle_m=hp * 1e-9, maxh_shell_m=hs * 1e-9,
                          maxh_superstrate_m=hm * 1e-9, maxh_pml_m=max(hm, 50.0) * 1e-9,
                          maxh_substrate_near_m=min(hm, 12.0) * 1e-9, maxh_substrate_m=hm * 1e-9,
                          near_margin_m=8e-9, substrate_near_depth_m=20e-9, substrate_thickness_m=buf_nm * 1e-9,
                          superstrate_buffer_m=buf_nm * 1e-9, pml_thk_m=pml_nm * 1e-9,
                          lateral_buffer_m=buf_nm * 1e-9, lateral_pml_thk_m=pml_nm * 1e-9, curve_order=curve)
    return build_particle_on_film(spec, ms)


RAY_DIRS = {"+x": (1, 0, 0), "+y": (0, 1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1), "diag": (1, 1, 1)}


def _ray(k):
    d = np.array(RAY_DIRS[k], float)
    d /= np.linalg.norm(d)
    r = np.concatenate([np.linspace(0.02, 0.98, 25), np.linspace(1.02, 1.8, 14)]) * A_NM
    return r, CENTRE + r[:, None] * d


def _at(fld, P):
    mp = fld.mesh(np.ascontiguousarray(P[:, 0]), np.ascontiguousarray(P[:, 1]), np.ascontiguousarray(P[:, 2]))
    return np.asarray(fld.total(mp), complex).reshape(len(P), 3)


def profile_grid(sr):
    """The library's default grid (5 + 3 nodes x 4 azimuths) + zero-weight profile directions in the
    label planes phi = 0 and pi/2 (1e-6 rad inside the quadrant; theta = 5 ... 85 deg)."""
    g = sr.direction_grid((0.7, 0.9), (5, 3), 4)
    th = np.radians(np.arange(5.0, 86.0, 5.0))
    eps_phi = 1e-6                                     # emission_basis refuses phi ON a mirror plane
    return sr.DirectionGrid(theta_rad=np.concatenate([g.theta_rad, th, th]),
                            phi_rad=np.concatenate([g.phi_rad, 0 * th + eps_phi, 0 * th + 0.5 * math.pi - eps_phi]),
                            weight_sr=np.concatenate([g.weight_sr, 0 * th, 0 * th]),
                            band=np.concatenate([g.band, -np.ones(2 * th.size, int)]),
                            na_edges=g.na_edges, n_medium=1.0, mirror_images=4), g.size


def run_case(level, order=1, type1=False, buf_nm=150.0, pml_nm=250.0, threads=4, grid=None, rays=True,
             curve=1, region="library", alpha=2.0):
    """Mesh, pump / SH / dielectric linear solves, the SHG emission basis.  Returns a dict.
    region='library': sr.metal_surface_region as shipped (facet normals, 0.02 nm nudge).  region='radial':
    the same facet weights but TRUE (radial) normals and points at a -+ delta on the true sphere, delta the
    smallest of 0.02 / 0.05 / 0.1 / 0.2 nm that puts every point on its intended side (the remedy the
    report proposes, used to show what the solver delivers once the surface geometry is right)."""
    import ngsolve as ng
    from dynameta.geometry.specs import OpticalSpec
    from dynameta.optics import shg_reciprocity as sr
    t0 = time.time()
    geom = build_sphere(level, buf_nm, pml_nm, curve)
    mesh = geom.mesh
    res = {"level": level, "order": order, "type1": type1, "buf": buf_nm, "pml": pml_nm, "ne": mesh.ne,
           "curve": curve, "region": region, "alpha": alpha}
    res["vol_rel"] = 4 * ng.Integrate(ng.CoefficientFunction(1.0), mesh, definedon=mesh.Materials("particle")) \
        / (4.0 / 3.0 * math.pi * A_NM ** 3) - 1
    try:
        reg0 = sr.metal_surface_region(geom, "sph", "particle")
        res["lib_refused"] = ""
    except NotImplementedError as exc:                 # newer library: curved meshes are refused
        res["lib_refused"] = str(exc)
        if region == "library":
            res["skipped"] = True
            return res
        from dynameta.optics.particle_on_film import surface_quadrature
        pml = {r for grp in geom.pml_regions.values() for r in grp}
        to = [r for r in dict.fromkeys(mesh.GetMaterials()) if r != "particle" and r not in pml]
        pts, wts, nrm = surface_quadrature(mesh, geom.particle_surface, order=2, from_material=["particle"],
                                           to_material=to)
        reg0 = sr.SourceRegion(name="sph", kind="normal", points_pump_nm=pts - 0.02 * nrm,
                               points_rec_nm=pts + 0.02 * nrm, weights=wts, normals=nrm)
    out_p = int(np.sum(np.asarray(mesh(*[np.ascontiguousarray(reg0.points_pump_nm[:, i]) for i in range(3)])["nr"]) < 0))
    out_r = int(np.sum(np.asarray(mesh(*[np.ascontiguousarray(reg0.points_rec_nm[:, i]) for i in range(3)])["nr"]) < 0))
    res["n_points_outside_mesh"] = (out_p, out_r)
    # WORKAROUND for DEFECT 1 (see the report gate): nudged points of sliver facets next to the mirror
    # planes fall up to ~0.005 nm outside the quarter mesh, and sample_pump would raise; clamp them in.
    cl = lambda P: np.column_stack([np.maximum(P[:, 0], 1e-6), np.maximum(P[:, 1], 1e-6), P[:, 2]])
    reg = sr.SourceRegion(name="sph", kind="normal", points_pump_nm=cl(reg0.points_pump_nm),
                          points_rec_nm=cl(reg0.points_rec_nm), weights=reg0.weights, normals=reg0.normals)
    from dynameta.optics.particle_on_film import eps_cf
    side_cf = eps_cf(geom, {"med": 1.0, "metal": -1.0})

    def side(P):
        return np.asarray(side_cf(mesh(*[np.ascontiguousarray(P[:, i]) for i in range(3)]))).real.ravel()
    res["lib_wrong_side"] = (int(np.sum(side(reg.points_pump_nm) > 0)), int(np.sum(side(reg.points_rec_nm) < 0)))
    if region == "radial":
        b = 0.5 * (reg0.points_pump_nm + reg0.points_rec_nm) - CENTRE
        nr = b / np.linalg.norm(b, axis=1)[:, None]
        for dlt in (0.02, 0.05, 0.1, 0.2):
            Pp, Pr = cl(CENTRE + (A_NM - dlt) * nr), cl(CENTRE + (A_NM + dlt) * nr)
            if np.all(side(Pp) < 0) and np.all(side(Pr) > 0):
                break
        res["radial_delta"] = dlt
        reg = sr.SourceRegion(name="sph", kind="normal", points_pump_nm=Pp, points_rec_nm=Pr, weights=reg0.weights,
                              normals=nr)
    res.update(surf_pump=reg.points_pump_nm, surf_rec=reg.points_rec_nm, surf_w=reg.weights, surf_n=reg.normals)
    opt = OpticalSpec(polarization="x", linear_solver="sparsecholesky", num_threads=threads)
    pump = None
    for tag in ("w", "2w", "diel"):
        lam, eps_p = EPS[tag]
        ps = sr.ParticleFieldSolver(geom, lam * 1e-9, {"med": 1.0, "metal": eps_p}, opt, order=order, type1=type1,
                                    pml_alpha=complex(0.0, alpha))
        fld = ps.solve_normal("x")
        res["ndof_" + tag] = ps._sf.ndof
        E = fld.total
        cf = sum(E[i].real ** 2 + E[i].imag ** 2 for i in range(3))
        res["W_" + tag] = 4 * float(ng.Integrate(cf, mesh, definedon=mesh.Materials("particle"), order=2 * max(order, 2) + 4))
        if rays:
            for k in RAY_DIRS:
                res["ray_%s_%s" % (tag, k)] = _at(fld, _ray(k)[1])
        res["surf_f_" + tag] = _at(fld, reg.points_pump_nm)
        res["surf_fo_" + tag] = _at(fld, reg.points_rec_nm)
        if tag == "w":
            pump = sr.sample_pump(fld, [reg], lam * 1e-9)
            ps.release()
        elif tag == "2w":
            g = grid if grid is not None else profile_grid(sr)
            g, n_def = g if isinstance(g, tuple) else (g, g.size)
            basis = sr.emission_basis(ps, pump, g)                       # reuses the class (-1, 1) factorization
            res.update(N=basis.normal_overlaps["sph"], theta=g.theta_rad, phi=g.phi_rad, n_default=n_def)
            for lab, t in (("perp", sr.NormalTerm("sph", 1.0)), ("par", sr.NormalTerm("sph", 0.0, 1.0))):
                for na in g.na_edges:
                    res["sig_%s_%02d" % (lab, round(na * 10))] = basis.sigma2([t], na)
            res["n_fact_2w"] = basis.meta["n_factorizations"]
        else:
            ps.release()
    res["t_s"] = time.time() - t0
    return res


# =================================================================================================
# comparisons
# =================================================================================================
def _strip(P):
    """Points on the 0.1 nm wide flat strips of the near-sphere (|x|, |y| or |z - zc| < GAP): an artefact of
    building the sphere as a rounded box; sliver facets with normals up to ~70 deg off, ~0.5 % of the area."""
    return (np.abs(np.asarray(P) - CENTRE) < 0.12).any(1)


def lin_errors(R, tag):
    s = mie(tag)
    out = {"W_rel": R["W_" + tag] / s.int_E2() - 1}
    qa = s.efficiencies()[2]
    out["Qabs_rel"] = (R["W_" + tag] * s.k0 * s.eps_p.imag / (math.pi * A_NM ** 2)) / qa - 1 if qa > 1e-12 else float("nan")
    ein, eout = [], []
    for k in RAY_DIRS:
        if "ray_%s_%s" % (tag, k) not in R:
            break
        r, P = _ray(k)
        Em = s.field_lab(P, CENTRE, [0, 0, -1], [1, 0, 0])
        Ef = R["ray_%s_%s" % (tag, k)]
        sc = np.abs(Em).max()
        ein.append(np.abs(Ef[r < A_NM] - Em[r < A_NM]).max() / sc)
        eout.append(np.abs(Ef[r > A_NM] - Em[r > A_NM]).max() / sc)
    out["ray_in"] = max(ein) if ein else float("nan")
    out["ray_out"] = max(eout) if eout else float("nan")
    w, n = R["surf_w"], R["surf_n"]
    Em = s.field_lab(R["surf_pump"], CENTRE, [0, 0, -1], [1, 0, 0], part="int")
    fm, ff = np.sum(Em * n, 1), np.sum(R["surf_f_" + tag] * n, 1)
    out["fn_in"] = math.sqrt(np.sum(w * abs(ff - fm) ** 2) / np.sum(w * abs(fm) ** 2))
    ns = ~_strip(R["surf_pump"])
    out["fn_in_max"] = float(np.abs(ff - fm)[ns].max() / np.abs(fm).max())       # pointwise, off the strips
    Eo = s.field_lab(R["surf_rec"], CENTRE, [0, 0, -1], [1, 0, 0], part="ext")
    om, of = np.sum(Eo * n, 1), np.sum(R["surf_fo_" + tag] * n, 1)
    out["fn_out"] = math.sqrt(np.sum(w * abs(of - om) ** 2) / np.sum(w * abs(om) ** 2))
    return out


_REF_CACHE = {}


def shg_reference(theta, phi, with_sigma=True):
    """(SphereSHG, overlaps (D, 2, 2) at the given labels, collected sigma2 [perp|par, NA 0.7|0.9] or None).
    The sphere rule (48 x 96) and the cap rule (10 + 5 nodes x 24 azimuths) are converged to 1e-14
    (MEASURED against 64 x 128 and 14 + 7 x 32)."""
    key = (tuple(np.round(theta, 12)), tuple(np.round(phi, 12)), bool(with_sigma))
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    s = SphereSHG(A_NM, CENTRE, LAM_P, EPS["w"][1], EPS["2w"][1], nt=48, nphi=96)
    M = np.array([s.overlaps(t, p) for t, p in zip(theta, phi)])
    pref = s.pref()
    sig = sigma_ref(lambda t, p: pref * np.abs(s.overlaps(t, p).T) ** 2) if with_sigma else None   # rows perp, par
    _REF_CACHE[key] = (s, M, sig)
    return _REF_CACHE[key]


def shg_errors(R):
    s, M, sig = shg_reference(R["theta"], R["phi"])
    pref = s.pref()
    out = {}
    for j, lab in ((0, "perp"), (1, "par")):
        Nf, Mr = R["N"][:, :, j], M[:, :, j]
        out[lab + "_amp"] = np.abs(Nf - Mr).max() / np.abs(Mr).max()
        If, Ir = pref * np.abs(Nf) ** 2, pref * np.abs(Mr) ** 2
        out[lab + "_I"] = np.abs(If.sum(1) - Ir.sum(1)).max() / Ir.sum(1).max()
        out[lab + "_s07"] = R["sig_%s_07" % lab] / sig[j, 0] - 1
        out[lab + "_s09"] = R["sig_%s_09" % lab] / sig[j, 1] - 1
        out[lab + "_normal"] = float(np.abs(Nf[0]).max())
    # the SAME library quadrature (points, facet normals, weights) with EXACT Mie fields
    pts_p, pts_r, w, n = R["surf_pump"], R["surf_rec"], R["surf_w"], R["surf_n"]
    fw = s.mie_w.field_lab(pts_p, CENTRE, [0, 0, -1], [1, 0, 0], part="int")
    b = 0.5 * (pts_p + pts_r) - CENTRE
    nrad = b / np.linalg.norm(b, axis=1)[:, None]
    strip = _strip(pts_p)
    for lab_n, nn, keep in (("facet", n, np.ones(len(w), bool)), ("facet_nostrip", n, ~strip),
                            ("radial", nrad, np.ones(len(w), bool))):
        fn = np.sum(fw * nn, 1)
        ft = fw - fn[:, None] * nn
        errs = np.zeros(2)
        for d in range(1, len(R["theta"]), 3):
            kd, es, ep, _u = arriving(R["theta"][d], R["phi"][d])
            for ip, e in enumerate((es, ep)):
                E = np.zeros((len(w), 3), complex)                 # class (+1, +1) part of the Mie field
                for sx in (1, -1):
                    for sy in (1, -1):
                        sg = np.array([sx, sy, 1.0])
                        E += s.mie_2w.field_lab(pts_r * sg, CENTRE, kd, e, part="ext") * sg / 4
                En = np.sum(E * nn, 1)
                Et = E - En[:, None] * nn
                q = 4e-18 * np.array([np.sum((w * fn ** 2 * En)[keep]), np.sum((w * 2 * fn * np.sum(ft * Et, 1))[keep])])
                errs = np.maximum(errs, np.abs(q - M[d, ip]))
        out["quad_%s_perp" % lab_n] = errs[0] / np.abs(M[:, :, 0]).max()
        out["quad_%s_par" % lab_n] = errs[1] / np.abs(M[:, :, 1]).max()
    return out


# =================================================================================================
# main
# =================================================================================================
def analytic_gates(H):
    # --- Mie ---
    qe, qs, _qa, qb = efficiencies(1.55 + 0j, 2 * math.pi * 0.525 / 0.6328)
    H.gate("M1", abs(qe - 3.10543) < 6e-6 and abs(qs - 3.10543) < 6e-6 and abs(qb - 2.92534) < 6e-6,
           "Bohren & Huffman worked example (m 1.55, x 5.213): Qext {:.5f} Qsca {:.5f} Qback {:.5f} "
           "(book 3.10543 / 3.10543 / 2.92534)".format(qe, qs, qb))
    worst_e, worst_bc = 0.0, 0.0
    for tag in ("w", "2w"):
        s = mie(tag)
        qe, qs, qa, _ = s.efficiencies()
        worst_e = max(worst_e, abs(s.qabs_volume() / qa - 1))
        th, ph = np.meshgrid(np.linspace(0.05, 3.09, 23), np.linspace(0.1, 6.0, 17))
        n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
        Ei, Eo = s.field_local(n * s.a, "int"), s.field_local(n * s.a, "ext")
        ni, no = np.sum(Ei * n, 1), np.sum(Eo * n, 1)
        worst_bc = max(worst_bc, np.abs((Ei - ni[:, None] * n) - (Eo - no[:, None] * n)).max() / np.abs(Eo).max(),
                       np.abs(s.eps_p * ni - no).max() / np.abs(Eo).max())
    H.gate("M2", worst_e < 1e-10 and worst_bc < 1e-9,
           "energy balance Qext - Qsca = k0 Im eps int|E_int|^2 to {:.1e}; interface conditions (E_t, D_n) "
           "to {:.1e}".format(worst_e, worst_bc))
    s = MieSphere(1.0, EPS["2w"][1], 1.0, LAM_S)
    ray = 4 * s.x * ((s.eps_p - 1) / (s.eps_p + 2)).imag
    H.gate("M3", abs(s.efficiencies()[2] / ray - 1) < 1e-3,
           "Rayleigh limit (a = 1 nm): Qabs / 4x Im((eps-1)/(eps+2)) - 1 = {:.1e}".format(s.efficiencies()[2] / ray - 1))
    # --- SHG references ---
    dirs = [(0.3, 0.2), (0.6, 1.0), (1.2, 1e-3), (1.2, 1.5), (0.9, 0.7)]
    print("\n  SHG references, chi in m^2/V (unit), pump 1100 nm eps {}, SH eps {}:".format(EPS["w"][1], EPS["2w"][1]))
    print("  {:>6s} {:>7s} | {:>22s} | {:>30s}".format("a (nm)", "k2 a", "recip vs direct (max)", "Dadap / exact - 1 (5 dirs, perp|par)"))
    worst_rd, dadap = 0.0, {}
    for a in (1.0, 2.5, 5.0, 10.0, 20.0, A_NM):
        sh = SphereSHG(a, [0, 0, a + TS_NM], LAM_P, EPS["w"][1], EPS["2w"][1])
        rd, dd = 0.0, []
        for cp, cq in ((1.0, 0.0), (0.0, 1.0), (1.0, 0.4j)):
            sh.direct_setup(cp, cq, L=12)
            for th, ph in dirs:
                ir = sh.intensity_recip(th, ph, cp, cq)
                rd = max(rd, np.abs(ir - sh.intensity_direct(th, ph)).max() / ir.sum())
                if cq != 0.4j:
                    dd.append(sh.intensity_dadap(th, ph, cp, cq).sum() / ir.sum() - 1)
        worst_rd = max(worst_rd, rd)
        dadap[a] = np.abs(dd).max()
        print("  {:6.1f} {:7.3f} | {:22.1e} | {:+.4f} .. {:+.4f}".format(a, sh.k2 * a * 1e-9, rd, min(dd), max(dd)))
    H.gate("R1", worst_rd < 1e-10,
           "reciprocity formula (k2^4 Z0 / 8 pi^2 |chi M|^2) == direct multipole solution of the sheet with the "
           "sphere, per polarization, chi_perp / chi_par / mixed, a = 1-35 nm: max rel {:.1e}".format(worst_rd))
    H.gate("R2", dadap[1.0] < 2e-3 and dadap[2.5] < dadap[5.0] < dadap[10.0],
           "Dadap-Shan-Heinz small-particle limit reached as (k a)^2: max |rel| {:.1e} at a = 1 nm, {:.1e} at "
           "2.5 nm, {:.1e} at 10 nm, {:.2f} at 35 nm (the FEM case: Dadap NOT a reference there)".format(
               dadap[1.0], dadap[2.5], dadap[10.0], dadap[A_NM]))
    sh = SphereSHG(A_NM, CENTRE, LAM_P, EPS["w"][1], EPS["2w"][1])
    on = sh.intensity_recip(0.0, 0.0, 1.0, 1.0).sum() / sh.intensity_recip(0.6, 0.3, 1.0, 1.0).sum()
    H.gate("R3", on < 1e-12, "no emission along the axis (backward, theta = 0): I(0) / I(35 deg) = {:.1e}".format(on))


def _sp(R):
    """Label of a run's settings."""
    t = "o{}{}".format(R["order"], "t1" if R["type1"] else "")
    if R.get("curve", 1) > 1:
        t += " c{}".format(R["curve"])
    if R.get("region", "library") != "library":
        t += " rad"
    if R.get("alpha", 2.0) != 2.0:
        t += " a{:g}".format(R["alpha"])
    return t


def print_tables(runs):
    print("\n  ORACLE 1 (Mie): relative errors;  Qabs and int|E|^2 over the particle, max |dE| / max |E| on 5 rays "
          "inside / outside, weighted rms of E_n just inside and just outside the surface (at the SOURCE points of "
          "the run), pointwise max of E_n inside off the 0.1 nm strips")
    print("  {:3s} {:12s} {:>6s} {:>6s} {:>4s} | {:>8s} {:>8s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s}".format(
        "lvl", "space", "elems", "dof2w", "case", "Qabs", "int|E|2", "ray_in", "ray_out", "En_in", "En_out", "En_max"))
    lin, shg = {}, {}
    runs = [R for R in runs if not R.get("skipped")]
    for R in runs:
        for tag in EPS:
            e = lin_errors(R, tag)
            lin[(R["level"], _sp(R), tag)] = e
            print("  {:3s} {:12s} {:6d} {:6d} {:>4s} | {:+8.4f} {:+8.4f} {:7.4f} {:7.4f} {:7.4f} {:7.4f} {:7.4f}".format(
                R["level"], _sp(R), R["ne"], R["ndof_2w"], tag, e["Qabs_rel"], e["W_rel"], e["ray_in"], e["ray_out"],
                e["fn_in"], e["fn_out"], e["fn_in_max"]))
    print("\n  ORACLE 2 (surface SHG, NormalTerm on the sphere): relative errors vs the exact semi-analytic reference")
    print("  amp = max |M_fem - M_ref| / max |M_ref| over 69 directions x 2 pols; I = max |dI| / peak I; "
          "sNA = library sigma2 / converged reference - 1")
    print("  quad = amplitude error of the run's OWN source points + weights + normals with EXACT Mie fields; for "
          "the library region also with the 0.1 nm strips dropped and with true (radial) normals")
    print("  {:3s} {:12s} {:>4s} | {:>7s} {:>7s} {:>8s} {:>8s} | {:>7s} {:>8s} {:>7s} | {:>8s}".format(
        "lvl", "space", "term", "amp", "I", "sNA0.7", "sNA0.9", "quad", "nostrip", "radial", "I(axis)"))
    for R in runs:
        e = shg_errors(R)
        shg[(R["level"], _sp(R))] = e
        for lab in ("perp", "par"):
            print("  {:3s} {:12s} {:>4s} | {:7.4f} {:7.4f} {:+8.4f} {:+8.4f} | {:7.4f} {:8.4f} {:7.4f} | {:8.1e}".format(
                R["level"], _sp(R), lab, e[lab + "_amp"], e[lab + "_I"], e[lab + "_s07"], e[lab + "_s09"],
                e["quad_facet_" + lab], e["quad_facet_nostrip_" + lab], e["quad_radial_" + lab], e[lab + "_normal"]))
    _ref_s, _M, sig = shg_reference(runs[0]["theta"], runs[0]["phi"])
    print("  reference sigma2 (m^4/W per (m^2/V)^2): perp NA0.7 {:.4e} NA0.9 {:.4e}; par NA0.7 {:.4e} NA0.9 {:.4e}".format(
        sig[0, 0], sig[0, 1], sig[1, 0], sig[1, 1]))
    return lin, shg


def fem_gates(H, args):
    import importlib.util
    if importlib.util.find_spec("ngsolve") is None:
        H.skip("F*", "ngsolve not installed: the finite-element half needs the [solvers] extra")
        return
    from validation._ram_guard import require_available_ram_gb
    require_available_ram_gb(8.0, "shg_sphere_oracle", "measured peak 2.7 GB (level B, order 2 type1) per solve")
    cases = [dict(level=lv, order=int(o[0]), type1=o.endswith("t")) for lv in args.levels.split(",")
             for o in args.orders.split(",")]
    cases += [dict(level=c.split(":")[0], order=int(c.split(":")[1][0]), type1=c.endswith("t"))
              for c in args.extra.split(",") if c]
    if args.curved_demo:
        for reg in ("library", "radial"):
            cases.append(dict(level=args.curved_demo, order=2, type1=True, curve=2, region=reg))
    if args.pml_check:
        lv_o1 = [c["level"] for c in cases if c["order"] == 1 and c.get("curve", 1) == 1]
        lv_p = "B" if "B" in lv_o1 else lv_o1[-1]                  # measured there (RESULTS)
        for al in (1.0, 4.0):
            cases.append(dict(level=lv_p, order=1, type1=False, alpha=al, rays=False))
    runs = []
    for c in cases:
        print("\n  [fem] {} ...".format(c), flush=True)
        R = run_case(threads=args.threads, **c)
        runs.append(R)
        if R.get("skipped"):
            print("  [fem] REFUSED by the library: {}".format(R["lib_refused"]), flush=True)
            continue
        print("  [fem] {} elements, {} dof at 2w, {:.0f} s".format(R["ne"], R["ndof_2w"], R["t_s"]), flush=True)
    lin, shg = print_tables(runs)

    # ---- gates (tolerances from the measurements in the RESULTS note, with margin) ----
    o1 = [R for R in runs if _sp(R) == "o1"]
    lv = [R["level"] for R in o1]
    if len(o1) >= 2:
        a, b = lin[(lv[0], "o1", "2w")], lin[(lv[-1], "o1", "2w")]
        H.gate("F1", abs(b["Qabs_rel"]) < 0.01 and abs(b["Qabs_rel"]) < abs(a["Qabs_rel"]) + 1e-3,
               "absorption converges to Mie: Qabs(2w) {:+.4f} (level {}) -> {:+.4f} (level {})".format(
                   a["Qabs_rel"], lv[0], b["Qabs_rel"], lv[-1]))
        H.gate("F2", all(lin[(lv[-1], "o1", t)]["fn_in"] < 0.04 and lin[(lv[-1], "o1", t)]["fn_in"] < lin[(lv[0], "o1", t)]["fn_in"]
                         for t in EPS),
               "normal field just inside the surface converges: rms {} at level {}".format(
                   ", ".join("{} {:.3f}".format(t, lin[(lv[-1], "o1", t)]["fn_in"]) for t in EPS), lv[-1]))
        H.gate("F3", all(lin[(lv[-1], "o1", t)]["ray_in"] < 0.01 for t in EPS),
               "field inside the sphere along 5 rays: max err {} at level {}".format(
                   ", ".join("{} {:.4f}".format(t, lin[(lv[-1], "o1", t)]["ray_in"]) for t in EPS), lv[-1]))
        sa, sb = shg[(lv[0], "o1")], shg[(lv[-1], "o1")]
        H.gate("S1", abs(sb["par_s07"]) < 0.05 and abs(sb["par_s09"]) < 0.05 and sb["par_amp"] < 0.03,
               "chi_par (tangential) term: sigma2 NA 0.7 / 0.9 {:+.3f} / {:+.3f}, amplitude {:.3f} at level {}".format(
                   sb["par_s07"], sb["par_s09"], sb["par_amp"], lv[-1]))
        H.gate("S2", abs(sb["perp_s09"]) < abs(sa["perp_s09"]) and sb["perp_amp"] < sa["perp_amp"],
               "chi_perp term converges toward the reference: sigma2 NA 0.9 {:+.3f} -> {:+.3f}, amplitude {:.3f} -> "
               "{:.3f}".format(sa["perp_s09"], sb["perp_s09"], sa["perp_amp"], sb["perp_amp"]))
        # threshold: 8 % at level B, 12 % at level A alone (measured -5.4 % / -10.3 % with the true
        # normals; -12.3 % / -18.6 % with the facet normals this probe was written to catch)
        H.gate("S3", abs(sb["perp_s09"]) < (0.08 if len(lv) > 1 else 0.12),
               "PROBE 3 (surface normals): chi_perp sigma2 NA 0.9 at level {}: {:+.3f}; the same "
               "quadrature with EXACT fields is off by {:.3f} in amplitude ({:.3f} without the strips), with true "
               "normals {:.3f}".format(lv[-1], sb["perp_s09"], sb["quad_facet_perp"], sb["quad_facet_nostrip_perp"],
                                       sb["quad_radial_perp"]))
    H.gate("S4", all(e["perp_normal"] == 0.0 and e["par_normal"] == 0.0 for e in shg.values()),
           "metal-face term radiates exactly nothing along the axis (theta = 0) in every run")
    # ---- defect probes on the library's one-sided points ----
    outside = [R["n_points_outside_mesh"] for R in runs
               if "n_points_outside_mesh" in R and R.get("region", "library") == "library"]
    H.gate("D1", all(o == (0, 0) for o in outside),
           "DEFECT PROBE 1: metal_surface_region points (nudged 0.02 nm along facet normals) inside the mesh: "
           "(pump, rec) outside per run {}".format(outside))
    wrong = {"{} {}".format(R["level"], _sp(R)): R["lib_wrong_side"] for R in runs
             if R.get("region", "library") == "library" and not R.get("skipped")}
    refused = ["{} {}".format(R["level"], _sp(R)) for R in runs if R.get("skipped")]
    H.gate("D2", all(v == (0, 0) for v in wrong.values()),
           "DEFECT PROBE 2: metal_surface_region pump points inside / reciprocal points outside the metal "
           "(pump wrong, rec wrong) per run {}; curved meshes refused by the library: {}".format(wrong, refused or "none"))
    cl = [R for R in runs if R.get("curve", 1) == 2 and R.get("region") == "library" and not R.get("skipped")]
    if cl:
        e = shg[(cl[0]["level"], _sp(cl[0]))]
        H.gate("D2b", abs(e["perp_s09"]) < 0.05,
               "DEFECT 2 consequence: library region on the curved mesh (level {}, order 2 type1): chi_perp sigma2 "
               "NA 0.9 {:+.3f}, chi_par {:+.3f}".format(cl[0]["level"], e["perp_s09"], e["par_s09"]))
    cr = [R for R in runs if R.get("curve", 1) == 2 and R.get("region") == "radial"]
    if cr:
        e = shg[(cr[0]["level"], _sp(cr[0]))]
        H.gate("C1", abs(e["perp_s09"]) < 0.05 and abs(e["par_s09"]) < 0.03 and e["perp_amp"] < 0.04,
               "with the geometry right (curved mesh, true normals, delta {} nm) the solver converges: chi_perp "
               "sigma2 NA 0.7 / 0.9 {:+.3f} / {:+.3f}, amplitude {:.3f}; chi_par {:+.3f} / {:+.3f} (level {})".format(
                   cr[0]["radial_delta"], e["perp_s07"], e["perp_s09"], e["perp_amp"], e["par_s07"], e["par_s09"],
                   cr[0]["level"]))
    pm = [R for R in runs if R.get("alpha", 2.0) != 2.0]
    if pm:
        R0 = [R for R in o1 if R["level"] == pm[0]["level"]][0]
        dq = max(abs(R["W_2w"] / R0["W_2w"] - 1) for R in pm)
        dn = max(np.abs(R["N"] - R0["N"]).max() / np.abs(R0["N"]).max() for R in pm)
        H.gate("F4", dq < 5e-3 and dn < 0.01,                      # measured 2.6e-3 / 2.2e-3 (level B)
               "PML strength alpha 2j -> 1j, 4j on the SAME mesh (level {}): int|E|^2 changes {:.1e}, overlaps {:.1e}".format(
                   R0["level"], dq, dn))
    if args.figdir:
        figures([R for R in runs if _sp(R) == "o1"] or runs, args.figdir)


def figures(runs, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    col = ["#1f77b4", "#d62728", "#2ca02c"]
    lab = lambda R: "{} o{}{} ({} el)".format(R["level"], R["order"], " t1" if R["type1"] else "", R["ne"])
    for tag in EPS:
        s = mie(tag)
        fig, ax = plt.subplots(2, 5, figsize=(22, 8))
        for j, k in enumerate(RAY_DIRS):
            d = np.array(RAY_DIRS[k], float) / np.linalg.norm(RAY_DIRS[k])
            rr = np.linspace(0.01, 1.8, 300) * A_NM
            Em = s.field_lab(CENTRE + rr[:, None] * d, CENTRE, [0, 0, -1], [1, 0, 0])
            for c in range(3):
                ax[0, j].plot(rr / A_NM, abs(Em[:, c]), color=col[c], lw=1.2, label="Mie E" + "xyz"[c])
                ax[1, j].plot(rr / A_NM, np.angle(Em[:, c]), color=col[c], lw=1.2)
            for q, R in enumerate(runs):
                r = _ray(k)[0]
                Ef = R["ray_%s_%s" % (tag, k)]
                for c in range(3):
                    ax[0, j].plot(r / A_NM, abs(Ef[:, c]), "o^sdv"[q % 5], ms=3, mfc="none", color=col[c],
                                  label=("FEM " + lab(R)) if c == 0 else None)
                    big = abs(Ef[:, c]) > 0.05 * abs(Em).max()
                    ax[1, j].plot(r[big] / A_NM, np.angle(Ef[big, c]), "o^sdv"[q % 5], ms=3, mfc="none", color=col[c])
            for a in ax[:, j]:
                a.axvline(1.0, color="k", lw=0.5)
            ax[0, j].set_title("ray " + k)
            ax[1, j].set_xlabel("distance from the centre / a")
        ax[0, 0].set_ylabel("|E| / |E_inc|")
        ax[1, 0].set_ylabel("phase (rad)")
        ax[0, 0].legend(fontsize=7)
        fig.suptitle("70 nm sphere, eps {} at {} nm, plane wave along -z polarized x: FEM (markers) vs Mie (lines)".format(
            EPS[tag][1], EPS[tag][0]))
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "rays_{}.png".format(tag)), dpi=100)
        plt.close(fig)
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        for q, R in enumerate(runs):
            n = R["surf_n"]
            Em = s.field_lab(R["surf_pump"], CENTRE, [0, 0, -1], [1, 0, 0], part="int")
            fm, ff = np.sum(Em * n, 1), np.sum(R["surf_f_" + tag] * n, 1)
            rel = R["surf_pump"] - CENTRE
            ang = np.degrees(np.arccos(np.clip(rel[:, 0] / np.linalg.norm(rel, axis=1), -1, 1)))
            ok = ~_strip(R["surf_pump"])                # sliver facets of the 0.1 nm strips left out
            if q == 0:
                ax[0].plot(ang[ok], abs(fm[ok]), ".", ms=2, color="k", label="Mie (same points, facet normals)")
                ax[1].plot(ang[ok], np.angle(fm[ok]), ".", ms=2, color="k")
            ax[0].plot(ang[ok], abs(ff[ok]), "o", ms=2.5, mfc="none", color=col[(q + 1) % 3], label="FEM " + lab(R))
            ax[1].plot(ang[ok], np.angle(ff[ok]), "o", ms=2.5, mfc="none", color=col[(q + 1) % 3])
            ax[2].plot(ang[ok], abs(ff - fm)[ok] / abs(fm).max(), "o", ms=2.5, mfc="none", color=col[(q + 1) % 3],
                       label=lab(R))
        ax[0].set_ylabel("|E_n| 0.02 nm inside the metal")
        ax[1].set_ylabel("phase of E_n (rad)")
        ax[2].set_ylabel("|E_n,FEM - E_n,Mie| / max |E_n,Mie|")
        for a in ax:
            a.set_xlabel("angle from the pump polarization axis +x (deg)")
        ax[0].legend(fontsize=7)
        ax[2].legend(fontsize=7)
        fig.suptitle("normal field just inside the metal at the library's quadrature points, {} (points on the "
                     "0.1 nm strips of the near-sphere, ~0.5 % of the area, not shown)".format(tag))
        fig.tight_layout()
        fig.savefig(os.path.join(figdir, "surface_En_{}.png".format(tag)), dpi=100)
        plt.close(fig)
    R0 = runs[0]
    s, M, _sig = shg_reference(R0["theta"], R0["phi"])
    pref = s.pref()
    nd = int(R0["n_default"])
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    for j, term in enumerate(("perp", "par")):
        cp, cq = (1.0, 0.0) if term == "perp" else (0.0, 1.0)
        s.direct_setup(cp, cq)
        for i, pv in enumerate((0.0, 0.5 * math.pi)):
            sel = np.concatenate([[0], np.flatnonzero((np.arange(len(R0["theta"])) >= nd) & (abs(R0["phi"] - pv) < 1e-9))])
            t = np.degrees(R0["theta"][sel])
            a = ax[j, i]
            Ir = pref * abs(M[sel, :, j]) ** 2
            for ip in range(2):
                a.plot(t, Ir[:, ip], color=col[ip], lw=1.5, label="reference (Mie + reciprocity), pol " + "sp"[ip])
            a.plot(t, [s.intensity_direct(R0["theta"][d], R0["phi"][d]).sum() for d in sel], "x", color="k",
                   label="reference, direct multipole solution (s + p)")
            a.plot(t, [s.intensity_dadap(R0["theta"][d], R0["phi"][d], cp, cq).sum() for d in sel], ":", color="gray",
                   label="Dadap 2004 small-particle limit (s + p; ka = 0.4 here)")
            for q, R in enumerate(runs):
                If = pref * abs(R["N"][sel, :, j]) ** 2
                for ip in range(2):
                    a.plot(t, If[:, ip], "o^sdv"[q % 5], ms=4, mfc="none", color=col[ip],
                           label=("FEM " + lab(R)) if ip == 0 else None)
            a.set_title("{} term, label phi = {:.0f} deg (emission plane {})".format(
                "chi_perp" if term == "perp" else "chi_par", math.degrees(pv), "xz" if pv == 0 else "yz"), fontsize=9)
            a.set_xlabel("emission angle from +z (deg)")
            a.set_ylabel("dP/dOmega / I^2 per unit chi^2")
        ax[j, 0].legend(fontsize=6)
    fig.suptitle("surface SHG of a 70 nm sphere: pump 1100 nm (eps -50+4j) along -z, x-pol; SH 550 nm (eps -10+1.5j)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "shg_patterns.png"), dpi=100)
    plt.close(fig)
    print("  figures written to", figdir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--levels", default="A,B")
    ap.add_argument("--orders", default="1", help="comma list: 1, 2 (full second order), 2t (order 2, type1)")
    ap.add_argument("--extra", default="A:2t", help="extra level:order cases, comma list ('' for none)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--figdir", default=None)
    ap.add_argument("--pml-check", action="store_true", help="PML strength 1j / 4j on the last order-1 level")
    ap.add_argument("--curved-demo", default="", help="level for the curved-mesh runs (library and radial region)")
    ap.add_argument("--no-fem", action="store_true")
    args = ap.parse_args(argv)
    H = Harness("so", "sphere oracle: Mie + surface SHG vs the open-domain particle solver")
    analytic_gates(H)
    if not args.no_fem:
        fem_gates(H, args)
    return H.summary()


if __name__ == "__main__":
    raise SystemExit(main())

# =================================================================================================
# RESULTS (MEASURED 2026-12-12, ngsolve 6.2.2608, 4 threads; branch feat/shg-particle-3d at ac5e9809 plus
# the working-tree revision of optics/shg_reciprocity.py of that afternoon -- the normal-term overlaps of
# the two are identical to 1e-12 on the same mesh).  Full command:
#   python -m validation.shg_sphere_oracle --levels A,B,C --extra A:2t,B:2t --curved-demo B --pml-check
# (about 25 min).  Relative errors against Mie / the exact semi-analytic reference:
#
#   level (facet / particle / medium maxh nm)  space   Qabs(w)  Qabs(2w)  E_n rms in (2w)  chi_perp sNA0.7/0.9   chi_par sNA0.9
#   A ( 6 / 12 / 40)                            o1      -0.52%   -1.01%    6.8 %            -15.8 / -18.6 %      -4.0 %
#   B ( 4 /  8 / 30)                            o1      -0.10%   -0.52%    2.4 %            -10.6 / -12.3 %      -3.1 %
#   C (2.5 / 5 / 22)                            o1      +0.13%   -0.13%    1.6 %             -5.5 /  -5.9 %      -2.1 %
#   A                                           o2 t1   -0.81%   -0.56%    6.8 %            -15.5 / -18.2 %      -3.4 %
#   B                                           o2 t1   -0.29%   -0.13%    2.4 %            -10.3 / -11.9 %      -2.6 %
#   B curved mesh, true normals, 0.05 nm nudge  o2 t1   +0.30%   +0.44%    0.24 %            -2.2 /  -2.7 %      -1.5 %
#
# * The linear field is right: absorption within 1 % at every level, the field inside the sphere within
#   0.2-1 % along five rays, the normal field just inside the metal converging (6.8 -> 1.6 % rms, and
#   0.24 % on the curved mesh).  On the straight-sided mesh the error is GEOMETRIC: order 2 changes
#   nothing at a fixed mesh (A, B rows), the curved mesh removes most of it.  (The +0.3-0.4 % on the
#   curved mesh is the rounded box's 0.21 % excess volume over the sphere.)
# * The PML is not a factor: alpha 1j / 4j instead of 2j on the same mesh moves int|E|^2 by <= 2.6e-3
#   and the overlaps by <= 1.3e-3.  A domain twice as large (buffers 300 nm, PML 400 nm) remeshes
#   everything and moved the level-B results by mesh-to-mesh amounts (Qabs(2w) -0.53 -> -0.77 %,
#   chi_perp sNA0.9 -12.3 -> -9.9 %, chi_par -3.14 -> -3.17 %).
# * The reciprocity formula, the classes and images are right: (a) == (b) to 2.5e-14, (c) -> (a) as
#   (k a)^2, the overlaps re-derived from the FEM fields with this script's formula match the library's
#   to 1e-12, the curved-mesh run converges to 2-3 %.
# * The chi_perp term converges only as about h^1.3 on the straight-sided mesh, and the dominant cause
#   is the surface quadrature, not the field: the library's own points and weights with EXACT Mie fields
#   give 9.5 / 5.6 / 2.1 % amplitude error (A / B / C) with the FACET normals and 0.2-0.3 % with the true
#   normals.  The facet normals are off by 1.2-2.8 deg rms, and the chi_perp overlap is a residual of
#   contributions about 4x larger (the sphere's SH dipole comes from retardation), which amplifies it.
#   The chi_par term is the better converged one here (2-4 %).
# * FIXED IN THE LIBRARY after the first run of this script (same day): metal_surface_region now uses the
#   TRUE normals of the rounded box (chi_perp sNA0.9 -18.6 / -12.3 % -> -10.3 / -5.4 % at levels A / B,
#   overlap amplitude error 14 / 8.3 % -> 6.4 / 2.9 %; what remains is the FE field on the straight-sided
#   mesh), and keeps its one-sided points inside the meshed quadrant (DEFECT 1 below).
# * DEFECT 1 (D1): metal_surface_region nudges 0.02 nm along FACET normals; sliver facets next to a mirror
#   plane (here on the 0.1 nm strips of the near-sphere) put points up to 0.005 nm outside the quarter
#   mesh and sample_pump / emission_basis raised.  The clamp in this script is now redundant.
# * DEFECT 2 (D2): at ac5e9809 a curved mesh (curve_order=2) put 41 % of the 'just outside' points inside
#   the metal and the chi_perp emission came out 99 % low; the working-tree revision refuses curved meshes.
