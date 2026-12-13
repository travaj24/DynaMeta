"""
Default optical solver: scattered-field complex HCurl on the periodic unit cell,
HalfSpace PML in z, BDDC+GMRes (or UMFPACK). solve_fem is the workhorse (it takes an
already-assembled eps CoefficientFunction); the pipeline drives it through the thin
_fem_optical_solver wrapper, which is the callable that satisfies the core.interfaces
OpticalSolver seam.

Incidence: a plane wave in the x-z plane (azimuth phi=0). Oblique incidence
(theta != 0) solves for the PHYSICAL field E on a QUASI-periodic HCurl space
ng.Periodic(HCurl, phase=[exp(i*kx*Px)]*n_px + [1]*n_py), reducing EXACTLY to the proven
normal-incidence curl-curl form at theta=0. The identification order is
f0(x=0).Identify(p(x=Px), tx=+Px), so master=x=0, minion=x=Px and the Bloch rule
phase[idnr]=exp(i*k_par.(r_minion-r_master)) = exp(+i*kx*Px). The curl operator is the
GENUINE curl, so the standard stretched-coordinate HalfSpace z-PML transforms it exactly.
R/T are demodulated by exp(-i*kx*x).

(Audit F-16, removed 2026-11-02: an alternative "envelope" formulation -- E = u exp(i kx x) with
u plain-periodic and a modified curl curl(u) + i k_par x u -- used to sit beside this behind a
module constant. The z-PML cannot transform its algebraic transverse-phase term, so it
under-captured R at oblique; it was reachable only by editing the constant, and its only
consumer, a sign/PML developer diagnostic, set a knob that is inert on this route. Recover it
from git history if it is ever wanted as a reference.)

p-pol (TM, E in the x-z plane) oblique and conical s-pol (azimuth phi != 0) are also
implemented (each tmm-validated at phi=0 / phi-invariance).

PML is the ordinary normal z-stretch (alpha=1j CONSTANT; it is NOT angle-aware, so
energy conservation degrades with angle -- validated to ~1% through 30 deg). solve_fem
emits a runtime advisory at oblique incidence -- ONCE PER PROCESS, since it describes the
PML and not the individual solve (audit F-15) -- and RAISES above ~50 deg; the OpticalSpec
also caps the polar angle. Every advisory/quality warning this module emits carries the
FEMDiagnosticWarning category, so a sweep can silence exactly that class
(warnings.filterwarnings('ignore', category=FEMDiagnosticWarning)) or re-enable the
de-duplicated ones (warnings.simplefilter('always', FEMDiagnosticWarning)).
Oblique REQUIRES a vacuum/air incidence medium (n_super=1): the in-plane wavevector
kx=k0 sin(theta) uses the vacuum dispersion, so solve_fem RAISES on a non-vacuum
superstrate at angle rather than returning a silently-wrong result. Validated against
the `tmm` library (validation/oblique_vs_tmm.py).

POLARIZATION VOCABULARY (audit V-8): this module speaks {'x', 'y', 'p'} -- the LAB AXIS of the
incident E ('y' = s-pol, 'p' = p-pol, 'x' = E along lab x, transverse only at normal incidence). It
is one of five spellings in the repo -- {'s','p'} is the PLANE-OF-INCIDENCE spelling (tmm_reference,
resonance, nonlocal_tmm, shg_fem's closed forms, the oblique 2-D FDTD), {'te','tm'} the lumenairy
grating bridge's, the integer `row` 0/1 the differentiable Berreman/RCWA/PMM forwards', and
`pol_axis` hydro_fem's 2-D in-plane axis. The map, the `normalize_pol` converter and the
normal-incidence / azimuth caveats live in `dynameta.core.polarization`. The set ACCEPTED here is
UNCHANGED; acceptance unification (b), the V-8 follow-on, widened only the two PLANE-OF-INCIDENCE
families ({'s','p'} and {'te','tm'}), whose aliases name the same physical mode in every geometry
they cover; this vocabulary's crossings depend on the azimuth (or have no image at all), so they
stay STRICT and are made explicitly, through normalize_pol. At azimuth phi != 0 THIS module reads
'y' as the ROTATED s-hat, while the lumenairy bridge reads the same letter as lab row 1 -- the
documented split, and why the bridge refuses conical.
"""

from __future__ import annotations

import cmath
import math
import os
import re
import threading
import time
import warnings

import dataclasses
import functools
from dataclasses import dataclass

import numpy as np
import ngsolve as ng

from typing import TYPE_CHECKING

from dynameta.constants import Z0
from dynameta.core.interfaces import OpticalResult
from dynameta.optics.ngsolve_layered import OpticalGeometry, S
from dynameta.optics.resonance import _outgoing_sqrt
from dynameta.warning_types import AdvisoryWarning, DynaMetaWarning, UnreliableResultWarning

if TYPE_CHECKING:                       # type-only; OpticalSpec lives in geometry (no runtime dep)
    from dynameta.geometry.specs import OpticalSpec

# Relative-residual threshold above which the two-wave (up/down) R/T fit is flagged unreliable: the
# probe band is then not a clean up/down field (super/substrate buffer too thin -> undecayed
# diffraction orders, or PML leak-back). Conservative -- the real failure mode gives O(1) residuals,
# while a clean propagating 0-order fits to far below this.
#
# MEASURED (audit F-15 remediation, 2026-07-26). The audit reported this threshold false-firing at
# 9.7e-2 on "a plain gold/air cell"; re-measured at HEAD on that exact cell (400 nm square period,
# 200 nm gold eps=-40+2.5j under a 300 nm air cap, umfpack, order 2), sweeping the mesh:
#     maxh scale 1.00 (78 mesh vertices):  residual 2.6e-2 / 2.1e-2   -> 0 fit warnings
#     maxh scale 0.60 (294 vertices):      residual 5.8e-4 / 1.3e-3   -> 0 fit warnings
#     maxh scale 0.40 (839 vertices):      residual 2.7e-4 / 4.3e-4   -> 0 fit warnings
# i.e. it does not fire at all any more -- the wave-1/2 periodicity/Bloch-sampling fixes (F-1, F-2,
# F-6) removed the field pollution that produced the 9.7e-2 reading. The threshold is NOT raised:
# 5e-2 still sits an order of magnitude above the worst converged residual, and the scale-1.00 mesh
# above is not "ordinary" but grossly under-resolved -- it returns R=0.30/T=0.257 for a 200 nm gold
# film whose converged answer is R=0.959/T=1e-4, so a warning there is a TRUE positive, not fatigue.
_FIT_RELRES_WARN = 5e-2

# linear_solver='sparsecholesky' accepts a solve only at a DIRECT solver's residual. LDL^T on a
# non-symmetric matrix reads one triangle and silently solves a different operator, so its relative
# residual lands O(off-symmetric part), far above this; a genuine symmetric solve sits ~1e-12.
_SPARSECHOLESKY_RELRES_MAX = 1e-8


def _free_dof_relres(a, f, gfu, fes) -> float:
    """||f - A u|| / ||f|| over the FREE DOFs only. The Dirichlet rows (PEC symmetry walls,
    dirichlet= faces) are constrained, never solved -- f has entries there that A u does not
    reproduce, so counting them reported a converged symmetry-cell solve as relres ~0.2 (measured
    2026-09-25: flat LC stack on a quarter cell, GMRes R matched the direct solve to 1e-6 while the
    all-DOF residual read 1.9e-1). Identical to the all-DOF residual when nothing is constrained."""
    rvec = gfu.vec.CreateVector()
    rvec.data = f.vec - a.mat * gfu.vec
    free = np.fromiter(fes.FreeDofs(), dtype=bool, count=len(rvec))
    rn = float(np.linalg.norm(rvec.FV().NumPy()[free]))
    bn = float(np.linalg.norm(f.vec.FV().NumPy()[free]))
    return rn / bn if bn > 0.0 else rn


_DIRECT_SOLVERS = ("umfpack", "sparsecholesky", "pardiso")
# linear_solver='auto' keeps umfpack (the no-MKL non-symmetric fallback) to this many free DOFs: at
# ~81 kB per DOF it is the memory-hungry direct solver (8 GB at 98k DOFs), and at 63k DOFs it no
# longer beats BDDC-GMRes (10 s vs 8-11 s). See OpticalSpec.linear_solver.
_AUTO_UMFPACK_MAX_DOFS = 40_000


@functools.lru_cache(maxsize=1)
def pardiso_available() -> bool:
    """True when NGSolve's MKL-PARDISO inverse can run here (`pip install mkl`). ngsolve >= 6.2.2604
    ships the ctypes wrapper (ngsolve/solvers/mkl_pardiso.py); it needs MKL's mkl_rt at run time."""
    try:
        from ngsolve.solvers import mkl_pardiso as _mp
        _mp._find_mkl()
        return _mp._pardiso is not None and _mp._mkl_free_buffers is not None
    except Exception:                                         # noqa: BLE001 (capability probe)
        return False


def _apply_fem_threads(optical) -> None:
    """Pin NGSolve's worker-thread count from OpticalSpec.num_threads, else env DYNAMETA_FEM_THREADS;
    neither set leaves NGSolve's default (every core). ngsolve.SetNumThreads is process-global."""
    n = getattr(optical, "num_threads", None)
    if n is None:
        env = os.environ.get("DYNAMETA_FEM_THREADS", "").strip()
        if env:
            try:
                n = int(env)
            except ValueError:
                raise ValueError("DYNAMETA_FEM_THREADS must be a positive integer, got {!r}".format(env))
            if n < 1:
                raise ValueError("DYNAMETA_FEM_THREADS must be a positive integer, got {!r}".format(env))
    if n is not None:
        ng.SetNumThreads(int(n))


def _tensor_is_symmetric(eps_cf, mesh) -> bool:
    """Is a (3,3) eps CoefficientFunction symmetric (eps_ij == eps_ji) over the mesh? Measured as an L2
    norm, like the symmetry-cell off-diagonal check: a gyrotropic / magneto-optic tensor is not."""
    _asym = sum(ng.Integrate(ng.Norm(eps_cf[i, j] - eps_cf[j, i]) ** 2, mesh)
                for i in range(3) for j in range(i + 1, 3))
    _dia = sum(ng.Integrate(ng.Norm(eps_cf[i, i]) ** 2, mesh) for i in range(3))
    return abs(_asym) <= 1e-24 * abs(_dia)


def _auto_linear_solver(nfree: int, symmetric: bool, optical) -> str:
    """linear_solver='auto': a direct solve up to auto_direct_max_dofs free DOFs (sparsecholesky for a
    complex-symmetric matrix, else MKL-PARDISO, else umfpack up to _AUTO_UMFPACK_MAX_DOFS), BDDC-GMRes
    above. See OpticalSpec.linear_solver for the measurements behind the thresholds."""
    cap = int(optical.auto_direct_max_dofs)
    if nfree <= cap:
        if symmetric:
            return "sparsecholesky"
        if pardiso_available():
            return "pardiso"
        if nfree <= min(cap, _AUTO_UMFPACK_MAX_DOFS):
            return "umfpack"
    return "bddc_gmres"


class FEMFactorCache:
    """Carries the FESpaces and the direct factorization of solve_fem ACROSS calls on one mesh.

    The factorization dominates a direct solve (assembly is <= 2% of it), so:

    * the SAME matrix again -- same space, wavelength, in-plane k, eps CoefficientFunction object,
      sheets and solver -- reuses the factorization EXACTLY (one back-substitution). The matrix does
      not depend on the polarization, so x and y at normal incidence, or s and p at one oblique angle,
      share it (solve_fem_pols). A symmetry-reduced cell is the exception: its PEC/PMC walls follow
      the polarization, so each polarization has its own space and factorization.
    * a DIFFERENT matrix on the same space -- the next wavelength, bias or LC state -- uses the stored
      factorization as the GMRes PRECONDITIONER. Accepted only at a direct solve's free-DOF residual
      (<= 1e-8); after `max_its` iterations without it, a fresh factorization replaces the stored one.
      Measured 2026-11-02 (68k DOFs): fresh factorization 5.7 s; preconditioned +1 nm 0.29 s (4 its),
      +50 nm 0.58 s (9 its), LC rotated 50 deg 1.9 s (25 its); |dr| <= 1e-12.

    Only the direct solvers use it (umfpack / sparsecholesky / pardiso, explicit or picked by 'auto');
    the BDDC paths ignore the factorization part. One cache serves ONE mesh: a call with a different
    OpticalGeometry clears it. It holds up to `max_factorizations` factorizations in memory (~27 kB per
    free DOF for sparsecholesky, ~81 kB for umfpack) until clear() or garbage collection.

    stats counts 'factorizations', 'exact_reuses', 'preconditioned' (accepted GMRes solves) and
    'stalled' (GMRes attempts that fell back to a fresh factorization)."""

    def __init__(self, *, max_its: int = 30, rtol: float = 1e-10, precondition: bool = True,
                 max_factorizations: int = 2):
        if int(max_its) < 1 or int(max_factorizations) < 1 or not rtol > 0.0:
            raise ValueError("FEMFactorCache: max_its and max_factorizations must be >= 1 and rtol > 0")
        self.max_its = int(max_its)
        self.rtol = float(rtol)
        self.precondition = bool(precondition)
        self.max_factorizations = int(max_factorizations)
        self.clear()

    def clear(self) -> None:
        self._geo = None
        self._spaces = {}              # space key -> FESpace
        self._factors = {}             # space key -> (matrix key, eps_cf, inverse); insertion = LRU order
        self.stats = {"factorizations": 0, "exact_reuses": 0, "preconditioned": 0, "stalled": 0}

    def _bind(self, geo) -> None:
        if self._geo is not geo:
            self.clear()
            self._geo = geo                # strong reference: identity checks stay valid while cached

    def space(self, geo, key, build):
        """The FESpace for `key` on `geo`, built on first use. Least-recently-used spaces beyond
        max(4, 2 * max_factorizations) are dropped with their factorization (an oblique sweep needs
        a new Bloch-phased space at every wavelength)."""
        self._bind(geo)
        fes = self._spaces.pop(key, None)
        if fes is None:
            fes = build()
        self._spaces[key] = fes
        while len(self._spaces) > max(4, 2 * self.max_factorizations):
            old = next(iter(self._spaces))
            self._spaces.pop(old)
            self._factors.pop(old, None)
        return fes

    def _store(self, skey, mkey, eps_cf, inv, ls) -> None:
        self._factors.pop(skey, None)
        self._factors[skey] = (mkey, eps_cf, inv, ls)
        while len(self._factors) > self.max_factorizations:
            self._factors.pop(next(iter(self._factors)))


def _direct_solve(a, f, gfu, fes, ls, *, cache=None, skey=None, mkey=None, eps_cf=None,
                  explicit_sparsecholesky=False):
    """Direct solve of a.mat u = f into gfu with ls in _DIRECT_SOLVERS, through `cache` when given
    (exact reuse / preconditioned reuse / fresh factorization -- see FEMFactorCache; `mkey` is the
    matrix key, `eps_cf` compared by identity). Returns the name of the solver that produced the
    answer. A symmetry-ASSUMING sparsecholesky or a pivot-perturbed pardiso is accepted only at a
    direct solver's residual: an explicit sparsecholesky RAISES above it (the matrix was not
    complex-symmetric), anything else refactors with umfpack."""
    if cache is not None and skey in cache._factors:
        st_mkey, st_eps, st_inv, st_ls = cache._factors[skey]
        if st_mkey == mkey and st_eps is eps_cf:
            gfu.vec.data = st_inv * f.vec
            cache.stats["exact_reuses"] += 1
            return st_ls
        if cache.precondition:
            # the stored inverse was built on fes.FreeDofs() (zero on constrained rows), so it also
            # restricts the iteration to the free DOFs; GMRes takes pre= OR freedofs=, not both
            ng.solvers.GMRes(A=a.mat, b=f.vec, pre=st_inv, x=gfu.vec,
                             reltol=cache.rtol, maxsteps=cache.max_its, printrates=False)
            if _free_dof_relres(a, f, gfu, fes) <= _SPARSECHOLESKY_RELRES_MAX:
                cache.stats["preconditioned"] += 1
                return st_ls
            cache.stats["stalled"] += 1
            gfu.vec[:] = 0.0
    inv = a.mat.Inverse(freedofs=fes.FreeDofs(), inverse=ls)
    gfu.vec.data = inv * f.vec
    if ls != "umfpack":
        relres = _free_dof_relres(a, f, gfu, fes)
        if not relres <= _SPARSECHOLESKY_RELRES_MAX:
            if ls == "sparsecholesky" and explicit_sparsecholesky:
                raise RuntimeError(
                    "linear_solver='sparsecholesky' relative residual {:.2e} > {:.0e} -- the matrix "
                    "is not complex-symmetric for this solve (e.g. a non-symmetric / gyrotropic "
                    "tensor eps); use 'umfpack'.".format(relres, _SPARSECHOLESKY_RELRES_MAX))
            _advise_once(
                "direct_residual_" + ls,
                "solve_fem: the '{}' factorization left relative residual {:.2e} > {:.0e}; re-solving "
                "with 'umfpack'. [reported once per process]".format(ls, relres,
                                                                     _SPARSECHOLESKY_RELRES_MAX))
            ls = "umfpack"
            inv = a.mat.Inverse(freedofs=fes.FreeDofs(), inverse=ls)
            gfu.vec.data = inv * f.vec
    if cache is not None:
        cache._store(skey, mkey, eps_cf, inv, ls)
        cache.stats["factorizations"] += 1
    return ls

# Validated oblique envelope of the fixed-alpha HalfSpace z-PML, shared by solve_fem
# (_incidence_geometry) and solve_fem_sourced (audit F-13: the sourced path used to carry NONE of
# the incidence guards). Above this the PML reflection grows fast enough to VIOLATE energy
# conservation (R+T ~ 1.17 at 60 deg), so both paths RAISE rather than return a silently-wrong
# number. The sourced path only has k_par (not an OpticalSpec angle), so it compares SINES --
# sin(theta) = |k_par| / (n_super k0) -- which avoids an asin round-trip re-raising at exactly the cap.
# _ALIAS_DECAY_NEPERS / _PROBE_GRID_MAX size the point grid of _cell_average_sampled ONLY -- the
# superseded point-sample average kept as a reference. Since 2026-11 every extraction path uses the
# exact plane-section integral of _cell_average, which has no grid to size.
# Suppression (in nepers) the probe grid must give the FIRST aliased Fourier order at the nearest
# probe plane (audit F-10). e^-3 = 5%: the old rule only required the alias to be evanescent, which
# near cutoff left it at 0.988 of its structure-face amplitude over the 50 nm standoff.
_ALIAS_DECAY_NEPERS = 3.0
# Hard cap on the per-direction probe-grid size the decay criterion may ask for (audit F-10
# residual). Point evaluations cost N^2 and the criterion grows as ~1/standoff, so a thin buffer
# runs away: 10 nm pad + 1000 nm cell -> (48, 48), i.e. 64x the evaluations and ~+40% wall on a
# shipped solve. 12x12 is 4x the legacy 6x6 cost and covers every shipped fixture measured; past it
# _probe_grid_sizes warns and tells the caller to thicken the buffer instead.
_PROBE_GRID_MAX = 12
_FEM_THETA_MAX_DEG = 50.0
_FEM_SIN_THETA_MAX = math.sin(math.radians(_FEM_THETA_MAX_DEG))
# The angle advisory itself (emitted ONCE PER PROCESS under the tag "oblique_pml" from either
# entry point -- it describes the PML, not the solve).
_OBLIQUE_PML_ADVICE = (
    "oblique incidence: the fixed-alpha HalfSpace z-PML is not angle-aware. Measured vs tmm: "
    "~1% through 30 deg, ~3% at 45 deg. Treat oblique FEM R/T as approximate and stay at or "
    "below ~45 deg for quantitative work (the solver raises above ~50 deg). [reported once "
    "per process; re-enable with warnings.simplefilter('always', FEMDiagnosticWarning)]")


class FEMDiagnosticWarning(DynaMetaWarning):
    """Category for solve_fem's ADVISORY diagnostics (regime advisories, fit/energy-closure quality
    flags) as distinct from a plain UserWarning about a caller mistake (audit F-15). Rebased onto
    the library-wide `dynameta.warning_types.DynaMetaWarning` (itself a UserWarning, so every existing
    filter still matches) by audit V-17, 2026-11-02; not split into the advisory/unreliable halves
    because callers (and tests/conftest.py) already filter it as one class.

    A 40-wavelength oblique sweep used to emit one identical PML advisory per solve with no new
    information after the first. Two things fix that: the advisories are now emitted at most ONCE
    PER PROCESS per distinct advisory (see :data:`_ADVISED_ONCE`), and every remaining per-solve
    quality flag carries THIS category, so a caller who wants them all can re-enable them
    (``warnings.simplefilter('always', FEMDiagnosticWarning)``) and a caller running a sweep can
    silence exactly this class without also silencing NumPy/NGSolve warnings:

        warnings.filterwarnings('ignore', category=FEMDiagnosticWarning)
    """


# Advisories already emitted in this process (audit F-15): keyed by a short tag, NOT by the message
# text, so a per-solve numeric detail cannot defeat the de-duplication. Mirrors the
# `_symmetry_hinted` once-per-process pattern in ngsolve_layered. Exposed (and clearable) so a test
# can assert the advisory fires the first time.
_ADVISED_ONCE = set()
_ADVISED_LOCK = threading.Lock()


def _advise_once(tag: str, message: str, stacklevel: int = 3) -> bool:
    """Emit `message` as a FEMDiagnosticWarning the FIRST time `tag` is seen in this process.
    Returns True if it warned. Thread-safe (a threaded sweep must not emit N copies)."""
    with _ADVISED_LOCK:
        if tag in _ADVISED_ONCE:
            return False
        _ADVISED_ONCE.add(tag)
    warnings.warn(message, FEMDiagnosticWarning, stacklevel=stacklevel)
    return True


# Per-solve accumulator for the two-wave fit residuals (audit F-15): solve_fem opens one, every
# _lstsq_2wave call inside appends, and solve_fem emits at most ONE aggregated warning naming every
# offending band instead of one warning per band (a p-pol solve fits FOUR bands). Thread-local so a
# threaded sweep cannot cross-attribute residuals between concurrent solves; a _lstsq_2wave call
# made OUTSIDE a solve_fem (direct use, solve_fem_sourced) still warns immediately.
_fit_ctx = threading.local()


def _bloch_z_samples(geo: OpticalGeometry):
    """z sample points (nm) for the Bloch-idnr direction probe: 18 fractions of the GLOBAL stack
    span PLUS three fractions of EVERY region z-interval (audit F-6). The global fractions alone
    can give a thin layer ZERO samples (a 5 nm layer in a ~2.5 um stack sits between two global
    samples), leaving its identification classified from numerical noise. Exposed as a helper so
    the per-region coverage is unit-testable without a solve."""
    zvals = [z for iv in geo.z_intervals_nm.values() for z in iv]
    zlo, zhi = min(zvals), max(zvals)
    zpts = [zlo + fz * (zhi - zlo) for fz in np.linspace(0.03, 0.97, 18)]     # global spread
    for (_zl, _zh) in geo.z_intervals_nm.values():                            # + every region
        zpts += [_zl + fr * (_zh - _zl) for fr in (0.2, 0.5, 0.8)]
    return zpts


def _detect_bloch_dirs(geo: OpticalGeometry):
    """Return a per-identification direction list (['x'|'y'] of length n_px+n_py)
    mapping each periodic idnr to its translation axis. CRITICAL: ng.Periodic keys
    its `phase` list per identification in IDNR order, and netgen does NOT keep that
    in creation order -- for a glued multi-layer stack the x- and y-face idnrs come
    out INTERLEAVED (x,y,x,y,...), one x/y pair per z-layer. A wrong mapping silently
    puts phase=1 on the x-faces (plain-periodic in x) -> the solver returns the
    NORMAL-incidence field at every angle (a particularly nasty silent failure, since
    normal incidence still validates). We resolve each idnr's axis by toggling a
    marker phase on that idnr alone and measuring whether it perturbs the x- or the
    y-boundary, then assert the recovered x/y counts (anti-silent-failure).

    Z-SAMPLING (audit F-6): the 18 GLOBAL stack fractions alone MISS a thin layer's periodic faces
    (a sub-100 nm layer in a multi-micron stack falls between two global samples), so its idnr is
    classified from numerical noise and the x/y-count assertion fires -- 'resolved N x / M y,
    expected ...' on an otherwise supported stack. The sample list therefore ALSO carries three
    PER-REGION fractions of every z-interval, so every layer -- however thin -- is hit. This is the
    per-region sampling shg_fem._ensure_bloch_dirs used to apply at ONE call site; folding it in
    here gives it to every caller (solve_fem, solve_fem_sourced, _bloch_phase_list). Purely
    ADDITIVE: extra samples can only strengthen the true axis's violation (the marker phase
    perturbs only its own identification's faces), so stacks that already resolved are unchanged."""
    cached = getattr(geo, "_bloch_dirs", None)
    if cached is not None:
        return cached
    mesh = geo.mesh
    n_px, n_py = geo.n_px, geo.n_py
    N = n_px + n_py
    Px, Py = geo.period_x_nm, geo.period_y_nm
    if N == 0 or n_py == 0:
        dirs = ["x"] * n_px
    elif n_px == 0:
        dirs = ["y"] * n_py
    else:
        th = cmath.exp(1j * 0.7853981634)           # marker phase != 1
        zpts = _bloch_z_samples(geo)                # global spread + every region (audit F-6)

        def viol(i):                                # x- vs y-boundary perturbation of idnr i
            phases = [(th if j == i else 1.0 + 0j) for j in range(N)]
            fes = ng.Periodic(ng.H1(mesh, order=1, complex=True), phase=phases)
            gf = ng.GridFunction(fes)
            gf.Set(ng.exp(0.01j * ng.z) * (1.0 + 0.3 * ng.y / Py + 0.25 * ng.x / Px + 0.2j))
            xv = yv = 0.0
            for z in zpts:
                for fy in (0.3, 0.6):
                    try:
                        a = complex(gf(mesh(0.0, fy * Py, z))); b = complex(gf(mesh(Px, fy * Py, z)))
                        xv = max(xv, abs(b - a))
                    except Exception:
                        pass
                for fx in (0.3, 0.6):
                    try:
                        c = complex(gf(mesh(fx * Px, 0.0, z))); d = complex(gf(mesh(fx * Px, Py, z)))
                        yv = max(yv, abs(d - c))
                    except Exception:
                        pass
            return xv, yv
        dirs = []
        for i in range(N):
            xv, yv = viol(i)
            dirs.append("x" if xv > yv else "y")
        if dirs.count("x") != n_px or dirs.count("y") != n_py:
            raise RuntimeError(
                "Bloch periodic-phase idnr direction detection inconsistent: resolved "
                "{} x / {} y, expected {} / {}. Oblique incidence cannot be trusted.".format(
                    dirs.count("x"), dirs.count("y"), n_px, n_py))
    try:                                       # memoize on the geo object (a frozen/slotted geo just
        geo._bloch_dirs = dirs                 # recomputes each solve -- correct, only slower)
    except (AttributeError, TypeError):
        pass
    return dirs


def _bloch_phase_list(geo: OpticalGeometry, kx_per_nm: float, ky_per_nm: float = 0.0):
    """Floquet-Bloch phase list (one entry per periodic identification, in idnr order):
    exp(i*kx*Px) on x-identifications, exp(i*ky*Py) on y-identifications. ky=0 (x-z-plane
    incidence) gives phase 1 on y; ky!=0 is CONICAL incidence (2D Bloch phase)."""
    dirs = _detect_bloch_dirs(geo)
    px_phase = cmath.exp(1j * kx_per_nm * geo.period_x_nm)
    py_phase = cmath.exp(1j * ky_per_nm * geo.period_y_nm)
    return [(px_phase if d == "x" else py_phase) for d in dirs]


def _incidence_geometry(optical, n_super):
    """Derive (theta, phi, oblique, conical) [radians/bools] from the OpticalSpec and VALIDATE
    the incidence against solve_fem's implemented regime: top-side only; vacuum superstrate if
    oblique; pol constraints for oblique/conical. Raises NotImplementedError on an unsupported
    combination and warns on a non-angle-aware oblique solve. (Audit OPT-1/OPT-3/OPT-4 guards.)"""
    theta = math.radians(float(getattr(optical, "incidence_angle_deg", 0.0) or 0.0))
    phi = math.radians(float(getattr(optical, "azimuth_deg", 0.0) or 0.0))
    oblique = abs(theta) > 1e-9
    conical = abs(phi) > 1e-9
    if abs(complex(n_super).imag) > 1e-9:
        # R/R0/T normalization and the up/down-wave separation assume the incident wave does not
        # itself decay; a lossy incidence medium makes the energy budget A=1-R-T meaningless. The
        # TMM oracle raises on this (LTM-5); mirror it so the FEM path is not silently wrong at
        # NORMAL incidence too (the n_super!=1 guard below is oblique-only). (Audit OPT-1 mirror.)
        raise NotImplementedError(
            "solve_fem: R/T/A and the energy budget A=1-R-T are defined only for a LOSSLESS "
            "incidence medium (Im(n_super)=0); got n_super={:.4g}.".format(complex(n_super)))
    if oblique and optical.polarization == "x":
        raise NotImplementedError(
            "oblique incidence requires polarization='y' (s-pol) or 'p' (p-pol); "
            "'x' (E along x) is not transverse to an oblique x-z-plane wavevector.")
    # conical (azimuth != 0) supports BOTH s-pol ('y', the in-plane Es rotates with phi) and p-pol
    # ('p', the in-plane p-pol component splits over (cos phi, sin phi)); 'x' is caught by the oblique
    # guard above.
    if getattr(optical, "incidence_side", "top") != "top":
        raise NotImplementedError(
            "solve_fem implements top-side incidence only; incidence_side='{}' is not "
            "supported (the source + R/T extraction are hardwired to top illumination)."
            .format(getattr(optical, "incidence_side", "top")))
    if oblique and abs(complex(n_super) - 1.0) > 1e-6:
        # The in-plane wavevector uses kx = k0 sin(theta) (the VACUUM dispersion). A dense
        # incidence medium would need kx = Re(n_super) k0 sin(theta) and a matched
        # T-normalization; without it the result is silently wrong (audit OPT-1).
        raise NotImplementedError(
            "oblique incidence assumes a vacuum/air incidence medium (n_super=1); got "
            "n_super={:.4g}. Use normal incidence for a non-vacuum superstrate, or extend "
            "solve_fem with the dense-incidence dispersion.".format(complex(n_super)))
    if oblique:
        # The fixed-alpha HalfSpace PML is not angle-aware; energy conservation degrades with angle
        # (audit OPT-3 / cross-cutting F5). Measured vs the tmm oracle (validation/oblique_vs_tmm,
        # lossless slab): ~1% through 30 deg, ~3% at 45 deg. ABOVE ~50 deg the PML reflection grows
        # fast enough that the budget VIOLATES energy conservation (R+T = 1.17 at 60 deg) -- a
        # silently-wrong R/T, so RAISE there rather than return it behind a warning (pass-2 audit).
        # The exact RCWA/PMM/Berreman bridges have no PML and keep the full angular range (the
        # OpticalSpec polar cap stays at 60 deg for them); only the FEM backend is bounded here.
        if abs(theta) > math.radians(_FEM_THETA_MAX_DEG):
            raise NotImplementedError(
                "oblique FEM: |theta| = {:.1f} deg exceeds the FEM's validated envelope (~50 deg) -- "
                "the fixed-alpha HalfSpace z-PML is not angle-aware and VIOLATES energy conservation "
                "above ~50 deg (R+T ~ 1.17 at 60 deg), so R/T would be silently wrong. Stay at "
                "|theta| <= 45 deg for quantitative FEM, or use the exact RCWA/PMM/Berreman bridges "
                "(no PML, full angular range).".format(math.degrees(abs(theta))))
        # ONCE PER PROCESS (audit F-15): this advisory is a property of the FEM's PML, not of the
        # individual solve, so a 40-wavelength sweep repeating it 40x is pure noise. The regime
        # GUARD above (the 50 deg raise) is per-solve and unconditional -- only the advisory is
        # de-duplicated, so no angle can slip through unchecked.
        _advise_once("oblique_pml", _OBLIQUE_PML_ADVICE, stacklevel=3)
    return theta, phi, oblique, conical


_SIMPLE_ALT = re.compile(r"^[A-Za-z0-9_.-]+(\|[A-Za-z0-9_.-]+)*$")


def _validate_sheet_bcs(mesh, sheet_bcs) -> None:
    """RAISE if any `sheet_bcs` key matches no boundary of `mesh` (audit F-8).

    ``ng.ds(definedon=mesh.Boundaries(name))`` on an unknown name is NOT an error in NGSolve: the
    linear/bilinear form assembles cleanly with ``||f|| = 0``, so a typo'd or off-by-one graphene
    sheet simply is not there and the solve returns the SHEET-FREE answer -- numerically plausible,
    silently wrong. The builder's interior interfaces are named ``iface_z<int(round(z_nm))>``
    (ngsolve_layered), i.e. the caller has to guess an exact integer nanometre, so an off-by-one is
    the expected mistake, not an exotic one. (Two planes in one 1 nm bucket are named with decimals
    instead -- ``iface_z99p8`` / ``iface_z100p4`` -- so neither silently carries the other's sheet;
    audit F-19.)

    Names are NGSolve boundary PATTERNS (regexes, ``a|b`` alternation allowed), so matching is
    ``re.fullmatch`` against every boundary name. For a pattern that is a plain ``|``-alternation of
    literal names, EACH alternative must match something -- otherwise ``iface_z100|iface_z999``
    would pass on the strength of its good half and drop the typo'd sheet silently."""
    known = list(dict.fromkeys(mesh.GetBoundaries()))
    ifaces = sorted(b for b in known if b.startswith("iface_z"))
    bad = []
    for name in sheet_bcs:
        pat = str(name)
        parts = pat.split("|") if _SIMPLE_ALT.match(pat) else [pat]
        for p in parts:
            try:
                hit = any(re.fullmatch(p, b) for b in known)
            except re.error as e:                       # not a valid regex -> it can match nothing
                raise ValueError("sheet_bcs boundary pattern {!r} is not a valid regex: {}".format(
                    pat, e)) from None
            if not hit:
                bad.append(p)
    if bad:
        raise ValueError(
            "sheet_bcs boundary name(s) {} match no boundary of this mesh, so the conductive-sheet "
            "term would assemble to ZERO and the solve would silently return the SHEET-FREE answer. "
            "Available interface boundaries: {}. All mesh boundaries: {}. (Interfaces are named "
            "'iface_z<z in nm, rounded to the nearest integer>' -- check the layer z you meant; "
            "two planes in the same 1 nm bucket are named with decimals instead, e.g. "
            "'iface_z99p8' / 'iface_z100p4' -- audit F-19.)"
            .format(", ".join(repr(b) for b in bad),
                    ", ".join(ifaces) if ifaces else "<none>", ", ".join(known)))


# ---- polarization vocabulary (audit V-8) --------------------------------------------------------
# This solver speaks the OpticalSpec LAB-AXIS family {'x', 'y', 'p'} everywhere.  The four sibling
# spellings, the conversions, and the normal-incidence / azimuth caveats are documented in
# dynameta.core.polarization; the set accepted here is unchanged -- acceptance unification (b)
# widened only the plane-of-incidence families ({'s','p'}, {'te','tm'}), whose aliases hold at every
# geometry.  The lab-axis crossing does NOT: 'y' is s-pol only at phi = 0, and THIS module reads 'y'
# at phi != 0 as the rotated s-hat while the lumenairy bridge reads it as lab row 1.  So it stays
# strict, and a caller crossing in from {'s','p'} converts explicitly with normalize_pol.
def _reject_pol_unless_lab(polarization, where: str):
    """Guard the lab-axis vocabulary.  LAZY import, failure path only, so the valid path is
    untouched and no import edge is added."""
    if polarization not in ("x", "y", "p"):
        from dynameta.core.polarization import pol_vocabulary_error
        raise pol_vocabulary_error(polarization, "lab_xyp", where=where, param="polarization")


def _layered_background(polarization, k0, kx, ky, phi, kz_s_c, kz_sub, z_int,
                        eps_sup_c, eps_sub_c, n_super, n_sub):
    """THE analytic layered (two-region Fresnel) background of the scattered-field formulation:
    the bare superstrate/substrate field E_bg the structure scatters off, its eps_bg(z), the
    incident-only field E_inc (the Poynting-flux reference) and, for the scalar polarizations, the
    background amplitudes R0/T0 the extractor adds back.

    eps_bg(z) = superstrate medium above the substrate-top interface z_int, substrate medium below.
    The scattered source k0^2 (eps - eps_bg) E_bg is then nonzero ONLY in the structure layers --
    the substrate carries NO volumetric source (eps == eps_bg there), which is what makes a dense
    (non-vacuum) substrate accurate. Reduces exactly to the plain incident wave when
    n_sub == n_super == 1 (R0 = 0, T0 = 1).

    THREE polarization branches, keyed to OpticalSpec.polarization: 'p' (E in the plane of
    incidence), 'x' (E along x -- the OpticalSpec DEFAULT, normal incidence only) and anything else
    = s-pol along the conical in-plane direction Es = (-sin phi, cos phi, 0).

    SINGLE SOURCE (audit F-12): shg_fem carried its OWN copy of this construction, declared
    "byte-for-byte the construction solve_fem uses" -- and it had already drifted to only TWO
    branches, so polarization='x' was silently solved as E-along-y, the ORTHOGONAL mode, and every
    field/relres/sheet diagnostic built on it described the wrong mode. Both callers now build the
    background here.

    The transverse Bloch phase exp(i(kx x + ky y)) is always carried by the field (the
    `inc_phase` override existed only for the "envelope" formulation removed under audit F-16).

    AUDIT V-8: `polarization` is the OpticalSpec LAB-AXIS vocabulary {'x', 'y', 'p'} -- see
    dynameta.core.polarization for the map and for why 'y' is s-pol only at azimuth phi = 0 (at
    phi != 0 this builder reads 'y' as the ROTATED s-hat, while the lumenairy bridge reads the
    same letter as lab row 1; the bridge refuses conical for exactly that reason). The "anything
    else = s-pol" fallthrough below is now unreachable for an off-vocabulary label: the accepted
    set is unchanged, the rejection is named."""
    _reject_pol_unless_lab(polarization, "_layered_background")
    iph = ng.exp(1j * (kx * ng.x + ky * ng.y))
    eps_bg = ng.IfPos(ng.z - z_int, eps_sup_c, eps_sub_c)
    # s-pol unit E (perpendicular to the plane of incidence); reduces to +y at phi=0
    es_x, es_y = -math.sin(phi), math.cos(phi)
    # in-plane wavevector magnitude + its azimuthal unit (cos phi, sin phi) = (kx, ky)/|k_par|, used by
    # the p-pol field (the transverse p-pol component points along k_par). At phi=0 -> (1, 0); at normal
    # incidence (|k_par|=0) -> (1, 0) so p-pol reduces to E along x. Conical p-pol splits over this.
    kpar = math.hypot(kx, ky)
    cphi, sphi = (kx / kpar, ky / kpar) if kpar > 1e-12 * k0 else (1.0, 0.0)
    if polarization == "p":
        # p-pol: E in the PLANE OF INCIDENCE (the plane through z and k_par). The transverse part
        # points along (cos phi, sin phi); the z part carries the full in-plane |k_par|. At phi=0 this
        # reduces to (Ex, 0, Ez). The background reflection/transmission E-vector amplitudes (rho, tau)
        # come from the physical interface BCs at z_int -- tangential-E and Hy continuity -- solved
        # NUMERICALLY (no Fresnel sign ambiguity). A 1-D layered medium is rotationally symmetric about
        # z, so M/rhs depend only on the kz's + eps (NOT on phi): identical to the phi=0 problem. Hy ~
        # E_t*eps/qz (qz the z-wavevector: -kz down, +kz up).
        cth, sth = kz_s_c / (complex(n_super) * k0), kpar / (complex(n_super) * k0)
        cth_t, sth_t = kz_sub / (complex(n_sub) * k0), kpar / (complex(n_sub) * k0)
        A = cmath.exp(-1j * kz_s_c * z_int); B = cmath.exp(1j * kz_s_c * z_int)
        C = cmath.exp(-1j * kz_sub * z_int)
        M = np.array([[cth * B,                   -cth_t * C],
                      [cth * B * eps_sup_c / kz_s_c, cth_t * C * eps_sub_c / kz_sub]], dtype=complex)
        rhs = np.array([-cth * A, cth * A * eps_sup_c / kz_s_c], dtype=complex)
        pp_rho, pp_tau = (complex(val) for val in np.linalg.solve(M, rhs))
        # transverse (in-plane) p-pol profile (the old "Ex"); split over (cos phi, sin phi) for x/y.
        et_sup = cth * ng.exp((-1j * kz_s_c) * ng.z) + pp_rho * cth * ng.exp((1j * kz_s_c) * ng.z)
        ez_sup = sth * ng.exp((-1j * kz_s_c) * ng.z) - pp_rho * sth * ng.exp((1j * kz_s_c) * ng.z)
        et_sub = pp_tau * cth_t * ng.exp((-1j * kz_sub) * ng.z)
        ez_sub = pp_tau * sth_t * ng.exp((-1j * kz_sub) * ng.z)
        et = ng.IfPos(ng.z - z_int, et_sup, et_sub)             # transverse magnitude (phi-frame Ex)
        E_bg = ng.CoefficientFunction((iph * cphi * et,
                                        iph * sphi * et,
                                        iph * ng.IfPos(ng.z - z_int, ez_sup, ez_sub)))
        # incident-only field (no background reflection/transmission) for the Poynting-flux reference
        inc_t = cth * ng.exp((-1j * kz_s_c) * ng.z)             # incident transverse profile
        E_inc = ng.CoefficientFunction((iph * cphi * inc_t,
                                         iph * sphi * inc_t,
                                         iph * sth * ng.exp((-1j * kz_s_c) * ng.z)))
        R0 = T0 = None                          # p-pol extracts the total field directly
    else:
        # s-pol (E along y) / x-pol: scalar tangential field. Fresnel R0/T0 (field
        # amplitude), z=0 reference. The extractor returns the scattered amplitude and
        # the caller adds R0/T0 back.
        r_f = (kz_s_c - kz_sub) / (kz_s_c + kz_sub)
        t_f = 2.0 * kz_s_c / (kz_s_c + kz_sub)
        R0 = r_f * cmath.exp(-2j * kz_s_c * z_int)
        T0 = t_f * cmath.exp(-1j * (kz_s_c - kz_sub) * z_int)
        sup_bg = ng.exp((-1j * kz_s_c) * ng.z) + R0 * ng.exp((1j * kz_s_c) * ng.z)
        sub_bg = T0 * ng.exp((-1j * kz_sub) * ng.z)
        bg_field = iph * ng.IfPos(ng.z - z_int, sup_bg, sub_bg)
        inc_only = iph * ng.exp((-1j * kz_s_c) * ng.z)   # incident-only (flux reference)
        if polarization == "x":
            E_bg = ng.CoefficientFunction((bg_field, 0.0, 0.0))
            E_inc = ng.CoefficientFunction((inc_only, 0.0, 0.0))
        else:
            # s-pol along the (conical) in-plane direction E_s = (-sin phi, cos phi, 0);
            # reduces to (0, bg_field, 0) at phi=0.
            E_bg = ng.CoefficientFunction((es_x * bg_field, es_y * bg_field, 0.0))
            E_inc = ng.CoefficientFunction((es_x * inc_only, es_y * inc_only, 0.0))
    return E_bg, E_inc, eps_bg, R0, T0


def background_probe_pol(polarization, theta, phi=0.0):
    """The polarization unit vector to PROJECT a _layered_background field onto: the p-pol unit
    vector (cos th cos phi, cos th sin phi, -sin th) for 'p', xhat for 'x', and the conical s-pol
    unit (-sin phi, cos phi, 0) otherwise. Kept beside the background builder so the projection can
    never drift out of step with the branch that built the field (audit F-12: shg_fem's private
    copy probed (0,1,0) for 'x' as well, matching its own wrong background).

    AUDIT V-8: `polarization` is the OpticalSpec LAB-AXIS vocabulary {'x', 'y', 'p'} (map:
    dynameta.core.polarization). The trailing "otherwise" branch is the 'y' branch, so an
    off-vocabulary label used to be probed as s-pol silently; same accepted set, named
    rejection."""
    _reject_pol_unless_lab(polarization, "background_probe_pol")
    if polarization == "p":
        return (math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), -math.sin(theta))
    if polarization == "x":
        return (1.0, 0.0, 0.0)
    return (-math.sin(phi), math.cos(phi), 0.0)


@dataclass
class FEMField:
    """The field of ONE finite-element solve on its mesh (solve_fem(return_field=True),
    ScatteredFieldFEM.solve).

    mesh, fes:  the mesh (coordinates in nm) and the HCurl space of the solve.
    gfu:        the solved SCATTERED field (GridFunction on fes).
    bg_field:   the analytic background the scattered field sits on (a CoefficientFunction).
    order:      polynomial order of the space.
    lambda_m, k0_per_nm:  vacuum wavelength (m) and wavenumber (1/nm).
    mirror_class: (sx, sy) when the field was solved on a QUARTER domain and is the WHOLE physical
                field there -- its eigenvalues under the mirrors x -> -x and y -> -y acting on a vector
                field, (M_x E)(x, y, z) = (-E_x, E_y, E_z)(-x, y, z): +1 = natural wall (normal
                component zero on it), -1 = Dirichlet wall (tangential components zero). None for a
                full-domain field, a half cell, or one class part of a field that has several.

    ``total`` = bg_field + gfu is the physical field for a unit-amplitude incident wave. It is NOT
    valid inside a PML region (the coordinate stretch lives there), and the background of a
    solve_fem call is the bare two-medium Fresnel field, so E outside the structure is only as good
    as the PML. Evaluate it with ``mesh(x, y, z)`` (nm) or optics.particle_on_film.sample_field.
    The object holds the GridFunction's vector (16 bytes per degree of freedom); it keeps the mesh
    and space alive, but not the factorization."""
    mesh:       object
    fes:        object
    gfu:        object
    bg_field:   object
    order:      int
    lambda_m:   float
    k0_per_nm:  float
    mirror_class: "tuple | None" = None

    @property
    def total(self):
        return self.bg_field + self.gfu


def solve_fem(geo: OpticalGeometry, lambda_m: float,
                eps_cf: ng.CoefficientFunction, optical: "OpticalSpec",
                *, order: int = 2, n_super: complex = 1.0 + 0j,
                n_sub: complex = 1.0 + 0j, verbose: bool = False,
                sheet_bcs: "dict | None" = None, diagnostics: bool = True,
                _reuse_fes=None, tensor_mirror_symmetric: bool = False,
                cross_pol: bool = False,
                factor_cache: "FEMFactorCache | None" = None,
                return_field: bool = False) -> "OpticalResult | tuple[OpticalResult, FEMField]":
    """Solve and extract reflection r/R and (if a transmitted wave reaches the
    substrate) transmission t/T. n_super/n_sub are the semi-infinite superstrate/
    substrate refractive indices = sqrt(eps).

    return_field=True returns ``(OpticalResult, FEMField)``: the solved field on the mesh (space,
    scattered GridFunction, analytic background) next to the usual result, for consumers that need
    the field itself -- a nonlinear source built from the pump field, an overlap integral, a field
    map. The OpticalResult is byte-identical to the return_field=False one; nothing is recomputed.

    R, T (and r/t) are the SPECULAR 0-ORDER (zeroth diffraction order) only -- _cell_average
    demodulates and integrates the field EXACTLY over each probe plane of the cell (a quadrature
    of the mesh's own plane sections, exact for the piecewise-polynomial FE field), so every
    non-zero lateral Fourier order, evanescent or propagating, is projected out exactly. (Until
    2026-11 this was the mean of an N x N point grid sized against aliasing of the physical
    Bloch orders only -- audits C3-1 / F-10 -- which aliased the FE field's element-scale content
    into r at 1e-4 to 4.5e-3; that sampler survives as _cell_average_sampled.) The 0-order
    amplitudes are then a two-wave fit over 7 planes per buffer, and r = total up / total down
    (both polarizations): a spurious down-going wave reflected by the PML is divided out.
    They are therefore the TOTAL reflectance/transmittance only for a SUB-WAVELENGTH cell
    (no propagating higher orders); for a diffracting (period > lambda/n) cell the
    diffracted power is missing from R/T and is mis-attributed to A. result.R_flux/T_flux
    (the reconstructed-field z-Poynting flux) capture ALL propagating orders and are the
    authoritative total there -- prefer them, and use a sub-wavelength cell when relying on
    R/T/A. (RCWA/PMM bridges instead return order-SUMMED R/T, so this 0-order caveat is
    FEM-specific.)

    A = 1 - R - T is the energy-budget CLOSURE (it is identically 1-R-T, not an
    independent measurement). result.A_independent is the INDEPENDENTLY measured
    absorbed fraction (volumetric Im(eps)|E|^2 integral); |A - A_independent| is the
    genuine, non-tautological energy/numerics diagnostic (a large gap with A_independent ~ 0
    but A > 0 flags higher-order diffraction leaving the 0-order R/T, not absorption).

    sheet_bcs (C3): {boundary_name: sigma_S} applies a conductive-SHEET surface-current
    boundary condition (e.g. graphene) on the named internal interface(s). A sheet of
    conductivity sigma (siemens) carries J_s = sigma E_tan, giving the tangential-trace
    Robin term + i k0 Z0 sigma (E_tan . v_tan) over the interface (Z0 = free-space
    impedance); in the scattered-field formulation the sheet-free background E_bg also
    drives it, so the same term enters the RHS on E_bg. Validated vs the analytic
    core.graphene.sheet_rt in validation/graphene_sheet_fem.py.

    diagnostics=False skips the best-effort post-solve diagnostics -- A_independent,
    per_region_absorption, R_flux/T_flux (three volume/flux integrations + two field
    interpolations per solve) -- returning None for all four. The r/R/t/T/A extraction is
    byte-identical. NOTE this also disables the energy-closure mismatch warning (it needs
    A_independent), so only opt out on throughput paths whose configuration a
    diagnostics=True solve has already vetted (audit 6.2 perf).

    Symmetry-reduced cells (Mesh3DSpec.symmetry != 'none') accept a TENSOR eps whose off-diagonal
    part is MEASURED to vanish over the mesh (a diagonal tensor keeps both mirror parities, e.g. a
    uniaxial director along x or y); an off-diagonal coupling raises. tensor_mirror_symmetric=True
    lets the caller ASSERT the tensor field is mirror-symmetric about every wall
    (eps(Mx) = M eps(x) M, e.g. a director tilted toward radial about the cell centre) -- unchecked;
    it cannot be verified on the reduced mesh, which holds no mirrored points.

    cross_pol=True (normal incidence, polarization 'x'/'y' only; raises otherwise) also extracts
    result.r_cross, the 0-order reflection projected on the lab axis orthogonal to the drive. With r
    it is one Jones column: x-pol -> (r_xx, r_yx), y-pol -> (r_xy, r_yy). On a symmetry-reduced cell
    it is returned as exactly 0j -- the only value a mirror-symmetric structure admits -- rather than
    fitted (the odd cross field does not average to zero over a reduced cell).

    linear_solver='sparsecholesky' (NGSolve's LDL^T) is a direct solve for the complex-SYMMETRIC
    matrix of a normal-incidence solve; oblique incidence falls back to 'umfpack' (advisory), and a
    solve whose residual exceeds a direct solver's (a non-symmetric tensor eps) RAISES.
    linear_solver='auto' (the default) picks a direct solver or BDDC-GMRes from the free-DOF count and
    the matrix symmetry (OpticalSpec.linear_solver); 'pardiso' needs MKL and otherwise falls back to
    'umfpack'. result.linear_solver names the solver that actually ran.

    factor_cache (a FEMFactorCache) carries the FESpace and the direct factorization across calls on
    the same mesh: the same matrix again (another polarization, see solve_fem_pols) is a single
    back-substitution, and a nearby one (the next wavelength / bias / LC state) is solved by GMRes
    preconditioned with the stored factorization, accepted only at a direct solve's residual."""
    _apply_fem_threads(optical)
    k0 = 2.0 * math.pi / (lambda_m * S)        # nm^-1
    mesh = geo.mesh

    r_cross = None
    # ---- incidence: plane wave, polar angle theta, azimuth phi (derived + validated) ----
    theta, phi, oblique, conical = _incidence_geometry(optical, n_super)
    pol_p = optical.polarization == "p"        # p-pol: E in the x-z plane (Ex, Ez)
    if cross_pol and (oblique or conical or pol_p):
        # refuse BEFORE the solve: the cross axis is the lab axis orthogonal to a lab-'x'/'y' drive,
        # defined only at normal incidence (no k_par); the p-pol branch extracts from the total-field
        # p-pol ratio and has no cross projection (at normal incidence 'p' IS 'x' -- use 'x').
        raise NotImplementedError(
            "cross_pol=True needs NORMAL incidence (theta=0, azimuth 0) and polarization 'x' or 'y'; "
            "got theta={:.3g} deg, azimuth={:.3g} deg, polarization={!r}.".format(
                math.degrees(theta), math.degrees(phi), optical.polarization))
    # in-plane wavevector k_par = (kx, ky) (vacuum dispersion; oblique requires n_super=1).
    kx = k0 * math.sin(theta) * math.cos(phi)
    ky = k0 * math.sin(theta) * math.sin(phi)
    # incidence-medium z-wavevector kz_s = sqrt((n_super k0)^2 - k_par^2). At NORMAL incidence this
    # is n_super*k0 -- the old k0*cos(theta) silently used the VACUUM dispersion and gave wrong R/T for
    # a dense (n_super != 1) superstrate (audit P1). For the oblique path n_super is guaranteed 1
    # (vacuum incidence), so this reduces EXACTLY to k0*cos(theta) (byte-identical for every validated
    # case). n_super is real here (Im(n_super) is screened upstream).
    kz_s = math.sqrt(max((complex(n_super).real * k0) ** 2 - kx ** 2 - ky ** 2, 0.0))
    # s-pol unit E (perpendicular to the plane of incidence); reduces to +y at phi=0
    es_x, es_y = -math.sin(phi), math.cos(phi)
    # in-plane wavevector magnitude + its azimuthal unit (cos phi, sin phi) = (kx, ky)/|k_par|, used by
    # the p-pol field (the transverse p-pol component points along k_par). At phi=0 -> (1, 0); at normal
    # incidence (|k_par|=0) -> (1, 0) so p-pol reduces to E along x. Conical p-pol splits over this.
    kpar = math.hypot(kx, ky)
    cphi, sphi = (kx / kpar, ky / kpar) if kpar > 1e-12 * k0 else (1.0, 0.0)

    # PML: by default the ordinary normal HalfSpace z-stretch (alpha=1j CONSTANT). BUT mesh.SetPML's
    # coordinate stretch is WRONG for an OFF-DIAGONAL anisotropic eps -- it perturbs the physically
    # decoupled component by a resolution-INDEPENDENT ~3% (B-fix diagnosis: with the PML removed the
    # off-diagonal-tensor field is identical to the diagonal one to ~1e-6; SetPML alone breaks it).
    # So for a TENSOR eps we instead use an explicit UPML: the anisotropic PML material tensor
    # Lambda = diag(s_z, s_z, 1/s_z) folded directly into the weak form (curl . Lambda^-1 curl
    # - k0^2 Lambda eps). That is the rigorous stretched-coordinate PML for an arbitrary medium and
    # reduces to the SetPML answer for isotropic/diagonal eps; the scalar path keeps the heavily
    # validated SetPML (zero regression). s_z = 1 + alpha inside either PML region, else 1.
    pml_alpha = 1j
    z_air_top = geo.z_super_interface_nm
    z_sub_top = geo.z_sub_interface_nm
    eps_is_tensor = (tuple(getattr(eps_cf, "dims", ())) == (3, 3))
    use_upml = eps_is_tensor
    try:
        mesh.UnSetPML("pml_top"); mesh.UnSetPML("pml_bot")
    except Exception:
        pass
    if not use_upml:
        mesh.SetPML(ng.pml.HalfSpace(point=(0, 0, z_air_top), normal=(0, 0, 1), alpha=pml_alpha), "pml_top")
        mesh.SetPML(ng.pml.HalfSpace(point=(0, 0, z_sub_top), normal=(0, 0, -1), alpha=pml_alpha), "pml_bot")
    _pml_mask = ng.IfPos(ng.z - z_air_top, 1.0, 0.0) + ng.IfPos(z_sub_top - ng.z, 1.0, 0.0)
    _s_z = 1.0 + pml_alpha * _pml_mask
    upml_Linv = (1.0 / _s_z, 1.0 / _s_z, _s_z)     # Lambda^-1 diag, for curl . Lambda^-1 curl
    upml_Ldiag = (_s_z, _s_z, 1.0 / _s_z)          # Lambda diag, for the mass term Lambda . eps

    # ---- layered (Fresnel two-region) background ----
    # eps_bg(z) = superstrate medium above the substrate-top interface z_int, substrate
    # medium below. E_bg = the analytic bare air/substrate Fresnel field (incident +
    # background reflection R0 above, background transmission T0 below). The scattered
    # source k0^2 (eps - eps_bg) E_bg is then nonzero ONLY in the structure layers
    # (slab/oxide/patch/carrier) -- the substrate carries NO volumetric source
    # (eps==eps_bg there). This is what makes a dense (non-vacuum) substrate accurate:
    # the old uniform eps_bg=1 drove a huge source through the whole substrate at the
    # WRONG (vacuum) wavevector. Reduces exactly to the plain incident wave when
    # n_sub==n_super==1 (R0=0, T0=1). Incidence medium assumed vacuum (kx=k0 sin th).
    # Principal root with an exactly-zero Im read as +0.0 (resonance._outgoing_sqrt): a lossless
    # metal substrate whose index is (-0.0, +y) -- what _passive_sqrt returns for eps = -y^2 - 0j --
    # or (0, -y) has (n k0)^2 with Im = -0.0, whose bare principal root is the GROWING wave.
    kz_sub = _outgoing_sqrt(complex((complex(n_sub) * k0) ** 2 - kx ** 2 - ky ** 2))
    if abs(kz_sub) <= 1e-6 * k0:
        # At the grazing cutoff the substrate 0-order is non-propagating and |kz_sub| ~ 0. kz_sub
        # is a DIVISOR in the p-pol interface BC matrix and the T power factor (and the s-pol
        # substrate fit degenerates to a rank-deficient DC fit), so R/T blow up to inf/NaN here.
        # Refuse rather than return nonsense. (A deep-evanescent substrate keeps |kz_sub| large --
        # that case returns T~0 sensibly and is NOT caught here.)
        raise NotImplementedError(
            "solve_fem: substrate 0-order is at the grazing cutoff (|kz_sub|={:.3e} ~ 0 nm^-1): no "
            "propagating transmitted order and R/T are singular. n_sub={:.4g}, sin(theta)={:.4g}. "
            "Nudge the angle/wavelength off the exact cutoff.".format(
                abs(kz_sub), complex(n_sub), math.sin(theta)))
    kz_s_c = complex(kz_s)
    z_int = (geo.z_intervals_nm["substrate"][1] if "substrate" in geo.z_intervals_nm
              else geo.z_sub_interface_nm)                       # substrate-top interface (nm)
    eps_sup_c, eps_sub_c = complex(n_super) ** 2, complex(n_sub) ** 2

    E_bg, E_inc, eps_bg_cf, R0, T0 = _layered_background(
        optical.polarization, k0, kx, ky, phi, kz_s_c, kz_sub, z_int,
        eps_sup_c, eps_sub_c, n_super, n_sub)

    # ---- periodic HCurl space ----
    if getattr(geo, "sym_x", False) or getattr(geo, "sym_y", False):
        # MIRROR-SYMMETRY reduced cell (NORMAL incidence): the reduced lateral axis carries a symmetry
        # WALL instead of a periodic boundary. The wall whose outward normal is PARALLEL to the incident
        # E is a PEC (perfect electric conductor: tangential E = 0 = the HCurl Dirichlet/essential BC);
        # the wall whose normal is PERPENDICULAR to E is a PMC (perfect magnetic conductor: the NATURAL
        # BC of the curl-curl form -- left unconstrained). At normal incidence pol 'x' -> E||x so the
        # x-walls ('sym_x') are PEC; pol 'y' -> E||y so the y-walls ('sym_y') are PEC. A surviving
        # non-reduced axis stays plain-periodic (Bloch phase 1 at normal incidence).
        if oblique or conical:
            raise NotImplementedError(
                "symmetry-reduced FEM mesh is NORMAL-incidence only (an oblique/conical wavevector "
                "breaks the mirror symmetry); got theta={:.3g} deg.".format(math.degrees(theta)))
        if eps_is_tensor:
            # A tensor that is DIAGONAL in (x, y, z) keeps both mirror parities (its principal axes are
            # the wall normals), so the PEC/PMC walls remain exact -- e.g. a uniaxial LC with the
            # director along x or y. Only an OFF-DIAGONAL (x-y / x-z / y-z) coupling breaks the parity.
            # MEASURE it over the mesh instead of refusing every tensor (measured on a coaxial cell):
            # refuse unless the off-diagonal L2 norm is < 1e-12 of the diagonal's.
            _off = sum(ng.Integrate(ng.Norm(eps_cf[i, j]) ** 2, mesh)
                       for i in range(3) for j in range(3) if i != j)
            _dia = sum(ng.Integrate(ng.Norm(eps_cf[i, i]) ** 2, mesh) for i in range(3))
            # tensor_mirror_symmetric=True: the CALLER asserts the tensor FIELD is mirror-symmetric
            # about every symmetry wall (eps(Mx) = M eps(x) M, e.g. a director tilted toward RADIAL
            # about a centred axis) -- off-diagonal terms are then allowed; the caller must verify it.
            if not tensor_mirror_symmetric and not (abs(_off) <= 1e-24 * abs(_dia)):
                raise NotImplementedError(
                    "symmetry-reduced FEM mesh does not support an OFF-DIAGONAL tensor eps "
                    "(anisotropic/gyrotropic coupling breaks the mirror parity; measured off-diagonal "
                    "L2^2 {:.3g} vs diagonal {:.3g}). Use the full periodic solve, or rotate the "
                    "frame so the tensor is diagonal.".format(abs(_off), abs(_dia)))
        if optical.polarization not in ("x", "y"):
            raise NotImplementedError(
                "symmetry-reduced FEM mesh requires polarization 'x' or 'y' (got {!r}); the wall "
                "type is keyed to the linear-polarization axis.".format(optical.polarization))
        pec = []
        if getattr(geo, "sym_x", False) and optical.polarization == "x":
            pec.append("sym_x")                              # x-wall normal || E(x) -> PEC
        if getattr(geo, "sym_y", False) and optical.polarization == "y":
            pec.append("sym_y")                              # y-wall normal || E(y) -> PEC

        def _build_space():
            base = ng.HCurl(mesh, order=order, complex=True, dirichlet="|".join(pec))
            # any surviving periodic axis (half-cell) is plain-periodic at normal incidence (phase 1);
            # a quarter cell has no periodic identification (n_px=n_py=0) -> the bare HCurl is the space.
            return ng.Periodic(base) if (geo.n_px or geo.n_py) else base
        _skey = ("sym", order, tuple(pec))
    elif oblique and (geo.n_px or geo.n_py):
        # quasi-periodic: u(minion=x=Px) = exp(+i kx Px) u(master=x=0). The phase
        # list is keyed per identification in idnr order, which netgen does NOT keep
        # in creation order -- _bloch_phase_list resolves + verifies the true order.
        phases = _bloch_phase_list(geo, kx, ky)

        def _build_space():
            return ng.Periodic(ng.HCurl(mesh, order=order, complex=True, dirichlet=""), phase=phases)
        _skey = ("bloch", order, tuple(complex(p) for p in phases))
    elif _reuse_fes is not None:
        # NORMAL incidence (no oblique Bloch phases) -> the FESpace is wavelength-INDEPENDENT, so a
        # sweep solver may build it ONCE and reuse it here (the eps mass + RHS + factorization still
        # rebuild per wavelength, so R/T are byte-identical). Reuse is REFUSED for oblique above (the
        # Periodic Bloch phases depend on k0). See make_fem_optical_solver.
        def _build_space():
            return _reuse_fes
        _skey = ("given", id(_reuse_fes))        # the cache keeps _reuse_fes alive, so the id is stable
    else:
        def _build_space():
            return ng.Periodic(ng.HCurl(mesh, order=order, complex=True, dirichlet=""))
        _skey = ("periodic", order)
    fes = (factor_cache.space(geo, _skey, _build_space) if factor_cache is not None
           else _build_space())
    # Is the space QUASI-periodic (Bloch phases != 1)? Only the oblique branch above builds one: the
    # symmetry-reduced branch raises at oblique, _reuse_fes is refused at oblique, and the
    # plain-periodic fallbacks carry phase 1. Drives BOTH the BilinearForm(symmetric=) flag and the
    # bddc_cg guard (audit F-9).
    bloch_phased = bool(oblique and (geo.n_px or geo.n_py))
    u, v = fes.TrialFunction(), fes.TestFunction()
    curlE, curlV = ng.curl(u), ng.curl(v)

    # a tensor eps makes the matvec term (eps.u).v non-symmetric in general (e.g. magneto-optic);
    # assemble non-symmetric so NGSolve does not symmetrize it (only the scalar path is symmetric).
    #
    # audit F-9: a BLOCH-PHASED space is not symmetric either. ng.Periodic(..., phase=...) applies
    # conj(phase) on the TEST (row) side and phase on the trial (column) side, so even a REAL
    # symmetric integrand assembles HERMITIAN, not symmetric -- measured max|A-A^T|/|A| = 0.406 for
    # HCurl (0.197 for H1) with a real eps, and with a complex (lossy) eps the matrix is NEITHER
    # (0.411 / 0.038). The flag is inert in ngsolve 6.2.2604 and 6.2.2608 (both builds return the identical
    # SparseMatrix<complex>), so this is a correctness statement, not a behaviour change today; it
    # stops any build that HONOURS the flag from symmetrizing a non-symmetric operator, and it is
    # the same condition the bddc_cg guard below uses.
    a = ng.BilinearForm(fes, symmetric=not eps_is_tensor and not bloch_phased)
    f = ng.LinearForm(fes)
    if eps_is_tensor:
        # anisotropic eps: (eps . E) . v expanded as the explicit scalar component sum
        # sum_ij eps_ij u[j] v[i] (the matrix-vector CF (eps_cf*u)*v of a per-material domain-list
        # is a known assembly footgun). eps_bg (scalar) subtracts on the diagonal only.
        if use_upml:
            # explicit UPML: curl . Lambda^-1 curl - k0^2 (Lambda . eps); Lambda = I outside the PML.
            curl_term = sum(upml_Linv[i] * curlE[i] * curlV[i] for i in range(3))
            mass = sum(upml_Ldiag[i] * eps_cf[i, j] * u[j] * v[i] for i in range(3) for j in range(3))
            a += (curl_term - k0 ** 2 * mass) * ng.dx
        else:
            a += (curlE * curlV - k0 ** 2 * sum(eps_cf[i, j] * u[j] * v[i]
                                                for i in range(3) for j in range(3))) * ng.dx
        # the scattered source is nonzero only where eps != eps_bg (the structure, Lambda = I there),
        # so no UPML factor is needed on it.
        f += (k0 ** 2 * sum((eps_cf[i, j] - (eps_bg_cf if i == j else 0.0)) * E_bg[j] * v[i]
                            for i in range(3) for j in range(3))) * ng.dx
    else:
        a += (curlE * curlV - k0 ** 2 * eps_cf * (u * v)) * ng.dx
        f += (k0 ** 2 * (eps_cf - eps_bg_cf) * (E_bg * v)) * ng.dx
    # C3: conductive-sheet (graphene) surface-current BC on named internal interface(s). The sheet
    # current J_s = sigma E_tan makes [n x H] = sigma E_tan, contributing the tangential-trace Robin
    # term + i k0 Z0 sigma (E_tan . v_tan) over the interface (Z0 free-space impedance; k0 in nm^-1
    # and ds in nm^2 keep it dimensionally consistent with the k0^2 eps volume term). The sheet-free
    # background E_bg drives the scattered field, so the SAME term enters the RHS on E_bg.
    if sheet_bcs:
        _validate_sheet_bcs(mesh, sheet_bcs)                 # audit F-8 (silent no-op sheet)
        for _bnd, _sigma in sheet_bcs.items():
            # sign: with exp(-i omega t) and Im(eps)>0 = loss, a passive sheet (Re sigma > 0) must
            # ABSORB, so the dissipative operator term is - i k0 Z0 sigma (E_tan . v_tan).
            _ds = ng.ds(definedon=mesh.Boundaries(_bnd))
            a += (-1j * k0 * Z0 * complex(_sigma) * (u.Trace() * v.Trace())) * _ds
            f += (1j * k0 * Z0 * complex(_sigma) * (E_bg * v.Trace())) * _ds
    # C8: resolve the linear solver. "ams"/"hypre" request a HYPRE auxiliary-space-Maxwell (AMS)
    # preconditioner -- the rung above BDDC for large 3D -- but the standard pip NGSolve wheel is
    # built WITHOUT HYPRE and naively constructing it SEGFAULTS (not a catchable Python error). So by
    # default we DO NOT attempt it: warn and fall back to bddc_gmres. A user whose NGSolve IS built
    # with HYPRE/AMS opts in with DYNAMETA_AMG_OK=1 (see docs/installing_hypre_windows.md).
    _ls = optical.linear_solver
    _auto = _ls == "auto"
    if _auto:
        # complex-symmetric matrix: no Bloch phase (Hermitian-not-symmetric, audit F-9 below) and a
        # symmetric eps (the UPML factors and sheet terms are symmetric)
        _symmetric = (not bloch_phased
                      and (not eps_is_tensor or _tensor_is_symmetric(eps_cf, mesh)))
        _ls = _auto_linear_solver(fes.FreeDofs().NumSet(), _symmetric, optical)
    if _ls == "pardiso" and not pardiso_available():
        _advise_once(
            "pardiso_unavailable",
            "linear_solver='pardiso' needs Intel MKL (`pip install mkl`, or the dynameta[pardiso] extra); "
            "falling back to 'umfpack'. [reported once per process]")
        _ls = "umfpack"
    if _ls == "bddc_cg" and (bloch_phased or eps_is_tensor):
        # audit F-9: ng.solvers.CGSolver is called without conjugate=, i.e. as COCG -- "a pseudo
        # inner product that makes CG work with complex SYMMETRIC matrices" (its own docstring).
        # On a Bloch-phased space the assembled matrix is HERMITIAN-not-symmetric with a real eps
        # and NEITHER with a lossy one (measured max|A-A^T|/|A| = 0.406 / 0.411 for HCurl), and a
        # tensor eps breaks symmetry outright, so COCG has no convergence theory here. The
        # relres > 1e-3 check afterwards only WARNS, so a stalled COCG could still return its
        # iterate as the answer. Fall back to the GMRes route (same BDDC preconditioner, no
        # symmetry assumption) rather than silently iterating an invalid Krylov method.
        _advise_once(
            "bddc_cg_nonsymmetric",
            "linear_solver='bddc_cg' is invalid for this solve: {} makes the assembled matrix "
            "non-symmetric (COCG assumes complex-SYMMETRIC and has no convergence theory here). "
            "Falling back to 'bddc_gmres' (same BDDC preconditioner). Set linear_solver="
            "'bddc_gmres' or 'umfpack' explicitly to silence this. [reported once per process]"
            .format("oblique incidence on a quasi-periodic (Bloch-phased) space"
                    if bloch_phased else "an anisotropic (tensor) eps"))
        _ls = "bddc_gmres"
    if _ls == "sparsecholesky" and bloch_phased:
        # LDL^T needs a complex-SYMMETRIC matrix; a Bloch-phased space assembles HERMITIAN-not-symmetric
        # (audit F-9 above). Known before the factorization, so fall back to the other direct solver
        # instead of factorizing to refuse.
        _advise_once(
            "sparsecholesky_nonsymmetric",
            "linear_solver='sparsecholesky' is invalid for this solve: oblique incidence makes the "
            "assembled matrix non-symmetric (LDL^T assumes complex-SYMMETRIC). Falling back to "
            "'umfpack'. [reported once per process]")
        _ls = "umfpack"
    if _ls in ("ams", "hypre"):
        if os.environ.get("DYNAMETA_AMG_OK"):
            pre = ng.Preconditioner(a, "hypre_ams")     # HCurl AMS (caller vouches the build has it)
            _ls = "amg_gmres"
        else:
            warnings.warn(
                "linear_solver='{}' needs an NGSolve built with HYPRE/AMS; the standard pip wheel "
                "lacks it and ATTEMPTING it segfaults, so falling back to 'bddc_gmres'. Build a "
                "HYPRE-enabled NGSolve (docs/installing_hypre_windows.md) and set DYNAMETA_AMG_OK=1 "
                "to use it.".format(optical.linear_solver), RuntimeWarning, stacklevel=2)
            _ls, pre = "bddc_gmres", ng.Preconditioner(a, "bddc")
    else:
        pre = ng.Preconditioner(a, "bddc") if _ls.startswith("bddc") else None

    gfu = ng.GridFunction(fes)
    t0 = time.time()
    with ng.TaskManager():
        a.Assemble(); f.Assemble()
        if _ls in _DIRECT_SOLVERS:
            # umfpack / sparsecholesky (NGSolve's multithreaded LDL^T, valid ONLY for a complex-SYMMETRIC
            # matrix: normal incidence, no Bloch phase, symmetric eps / PML product -- it does not check
            # symmetry itself, so _direct_solve refuses a solve short of a direct residual) / pardiso.
            # The matrix key holds everything the bilinear form depends on besides the space (keyed
            # separately) and the eps CoefficientFunction (compared by identity).
            _mkey = (float(lambda_m), float(kx), float(ky), bool(use_upml),
                     tuple(sorted((str(_b), complex(_s)) for _b, _s in (sheet_bcs or {}).items())))
            _ls = _direct_solve(a, f, gfu, fes, _ls, cache=factor_cache, skey=_skey, mkey=_mkey,
                                eps_cf=eps_cf,
                                explicit_sparsecholesky=(optical.linear_solver == "sparsecholesky"))
        elif _ls == "bddc_cg":
            inv = ng.solvers.CGSolver(mat=a.mat, pre=pre.mat, tol=optical.gmres_rtol,
                                        maxiter=optical.gmres_max_iter)
            gfu.vec.data = inv * f.vec
        else:  # bddc_gmres / amg_gmres
            # reltol: ngsolve.solvers.GMRes reads `tol=` as an ABSOLUTE tolerance on the preconditioned
            # residual (it forwards tol -> atol); gmres_rtol is relative (CGSolver's tol= already was).
            ng.solvers.GMRes(A=a.mat, b=f.vec, pre=pre.mat, x=gfu.vec,
                                reltol=optical.gmres_rtol, maxsteps=optical.gmres_max_iter,
                                printrates=verbose)
    dt = time.time() - t0

    # OS-1: bddc_gmres/bddc_cg can stop at maxsteps without reaching tol (the ill-conditioned
    # ENZ / lossy-metal regime) and silently return a wrong field. Independently measure the
    # relative residual ||b - A x|| / ||b|| and warn so a non-converged solve is not trusted.
    # The direct solvers checked their own residual in _direct_solve.
    if _ls not in _DIRECT_SOLVERS:
        relres = _free_dof_relres(a, f, gfu, fes)
        if not relres <= 1e-3:
            warnings.warn(
                "solve_fem: iterative solver '{}' did not converge (relative residual {:.2e} "
                "> 1e-3 after {} steps); R/T/A are unreliable. Use linear_solver='umfpack', "
                "raise gmres_max_iter, or refine the mesh.".format(
                    _ls, relres, optical.gmres_max_iter), UnreliableResultWarning, stacklevel=2)

    # Demodulation: the solve holds the physical field E=u exp(i(kx x+ky y)) -> the extractors
    # demodulate by exp(-i(kx x+ky y)) to recover the 0-order Fourier coefficient.
    # audit F-15: collect THIS solve's two-wave fit residuals and emit at most ONE warning naming
    # every offending band, instead of one warning per band. try/finally so an exception in the
    # extraction cannot leave a stale accumulator on the thread.
    _fit_ctx.acc = _fit_bands = []
    try:
        if pol_p:
            # p-pol: reconstruct the TOTAL field (E_bg + scattered gfu) and extract from the in-plane
            # p-pol up/down ratio (convention-robust). Project onto the transverse p-pol direction
            # (cos phi, sin phi) and 2D-demodulate by (kx, ky); at phi=0 this is the tangential-Ex
            # extraction. T carries the p-pol Poynting factor (Sz ~ |E_t|^2 eps/kz).
            r, R, t, T = _ppol_extract(mesh, E_bg + gfu, kz_s, kz_sub, kx, ky, (cphi, sphi, 0.0),
                                         geo, eps_sup_c, eps_sub_c, fe_order=order)
            A = None if T is None else float(1.0 - R - T)
        else:
            # project the scattered field onto the extraction polarization: tangential Ex
            # (1,0,0) for x-pol, or the (conical) s-pol unit vector Es=(es_x,es_y,0) for 'y'.
            proj = (1.0, 0.0, 0.0) if optical.polarization == "x" else (es_x, es_y, 0.0)
            # total amplitude = background (analytic R0/T0) + scattered (fitted from gfu), taken
            # SELF-NORMALISED: r = total up / total down = (R0 + c_up) / (1 + c_down). The fitted
            # down-going scattered wave c_down is the spurious reflection of the fixed-stretch PML
            # (the structure reflects it like the incident wave); dropping it, as r = R0 + c_up did,
            # biased r by ~ exp(-2 kz d_pml) |r - R0| -- 2.7e-3 at 45 deg with a 1000 nm PML,
            # measured against an analytic transfer matrix. The p branch above takes the same ratio.
            c_up, c_dn = _reflection_coeffs(mesh, gfu, kz_s, proj, kx, ky, geo, fe_order=order)
            d_inc = 1.0 + c_dn                               # total incident 0-order amplitude
            if abs(d_inc) <= 1e-30:
                d_inc = 1.0 + 0j
            r = (complex(R0) + c_up) / d_inc
            R = float(abs(r) ** 2)
            if cross_pol and (getattr(geo, "sym_x", False) or getattr(geo, "sym_y", False)):
                # a mirror-symmetric cell cannot convert x <-> y at normal incidence, so the 0-order
                # cross-pol is EXACTLY zero. It must not be fitted: the cross component is ODD about the
                # walls and averages to zero only over the FULL cell -- its evanescent odd orders leave
                # a reduced-cell average (measured |r_cross| = 5.0e-3 on a quarter cell whose full-cell
                # solve gives 2.4e-5).
                r_cross = 0j
            elif cross_pol:
                # normal incidence only (validated up front), so proj is lab x or lab y exactly
                _pc = (0.0, 1.0, 0.0) if optical.polarization == "x" else (1.0, 0.0, 0.0)
                # per unit TOTAL incident co-pol amplitude, like r
                r_cross = _reflection(mesh, gfu, kz_s, _pc, kx, ky, geo, fe_order=order) / d_inc
            t_scat = _transmission(mesh, gfu, kz_sub, proj, kx, ky, geo, fe_order=order)
            if t_scat is None:
                t = T = A = None
            else:
                t = (complex(T0) + t_scat) / d_inc       # transmitted over total incident, as p
                # audit V-24/F-21: the incidence-medium kz is kz_s, derived once above from the
                # medium dispersion sqrt((n_super k0)^2 - k_par^2). This line used to re-derive it as
                # n_super k0 cos(theta) -- the vacuum-dispersion form the kz_s comment rejects -- which
                # agrees only because oblique incidence is guarded to n_super = 1 (exactly equal at
                # normal incidence; ~1 ulp apart at oblique).
                T = float(abs(t) ** 2 * (kz_sub.real / max(kz_s, 1e-12)))
                A = float(1.0 - R - T)
    finally:
        _fit_ctx.acc = None
    fit_relres = max((v for _w, v in _fit_bands), default=0.0)      # exposed on OpticalResult
    _bad_fits = [(w, v) for w, v in _fit_bands if v > _FIT_RELRES_WARN]
    if _bad_fits:
        warnings.warn(_fit_warn_text(_bad_fits), FEMDiagnosticWarning, stacklevel=2)
    # Independent absorption diagnostic (audit OPT-2): the normalized volumetric loss
    # integral, computed from the reconstructed TOTAL field. Best-effort -- a diagnostic
    # must not break the solve, so a failure warns (not silent) and yields None.
    # diagnostics=False (opt-out, audit 6.2): skip this + per_region + flux R/T entirely.
    # The three diagnostics run under the TaskManager (0.12.0): their Integrate/Set calls were ~40% of
    # a small solve's wall time single-threaded, ~5x less threaded (not bitwise: ~1e-15 reductions).
    with ng.TaskManager():
        # A_independent + the per-region absorbed-power map (driver D2) come from ONE region-wise
        # integration of the loss density (audit S6-18, wave-7 2026-11-02 -- see
        # _absorption_diagnostics): the map is the per-region split and A_independent its sum, so
        # sum(per_region_absorption.values()) == A_independent now holds EXACTLY.
        try:
            A_independent, per_region_A = (
                _absorption_diagnostics(mesh, E_bg + gfu, eps_cf, k0, theta,
                                        geo.period_x_nm, geo.period_y_nm, n_super=n_super,
                                        roles=getattr(geo, "role_by_region", None))
                if diagnostics else (None, None))
        except Exception as _e:                                   # noqa: BLE001 (diagnostic)
            warnings.warn("independent absorption diagnostic (and per-region absorption map) "
                          "unavailable: {}".format(_e), AdvisoryWarning, stacklevel=2)
            A_independent, per_region_A = None, None
        # Fit-INDEPENDENT Poynting-flux R/T (audit B-fix): reads the FULL z-power straight from the
        # field, so it is correct even when the transmitted wave is elliptical (off-diagonal /
        # gyrotropic) and the single-projection lstsq fit cannot. Best-effort -- a diagnostic must not
        # break the solve.
        # The flux band-averages Sz over the cladding buffer, which is z-CONSTANT only for LOSSLESS
        # cladding; a lossy super/substrate makes Sz decay through the buffer and biases the ratio
        # (same caveat _absorbed_fraction carries). Skip it (leave None) for a lossy cladding rather
        # than report a silently-biased "independent" R/T.
        lossless_clad = abs(complex(n_super).imag) < 1e-9 and abs(complex(n_sub).imag) < 1e-9
        try:
            if not lossless_clad or not diagnostics:
                R_flux = T_flux = None
            else:
                R_flux, T_flux = _poynting_flux_rt(fes, gfu, E_bg, E_inc, geo)
        except Exception as _e:                                   # noqa: BLE001 (diagnostic)
            warnings.warn("Poynting-flux R/T diagnostic unavailable: {}".format(_e), AdvisoryWarning, stacklevel=2)
            R_flux = T_flux = None
    # Backstop sanity: a bad fit / near-grazing case can push R or T well outside [0,1] or make
    # A=1-R-T strongly negative (energy created). Thresholds are LOOSE (5e-2): the documented
    # non-angle-aware-PML oblique error and ordinary FEM numerical error put A slightly negative
    # (~1-2%) on VALIDATED cases, so a tight bound would false-fire there. This backstop is for
    # GROSS violations only (a broken fit / grazing blow-up gives A ~ -0.2 or R/T >> 1); the
    # finer-grained signals are the fit-residual and energy-closure warnings above.
    for _nm, _v in (("R", R), ("T", T)):
        if _v is not None and (not math.isfinite(_v) or _v < -5e-2 or _v > 1.0 + 5e-2):
            warnings.warn("solve_fem: unphysical {}={} (well outside [0,1]); the solve/fit is "
                          "unreliable.".format(_nm, _v), FEMDiagnosticWarning, stacklevel=2)
    if A is not None and A < -5e-2:
        warnings.warn("solve_fem: unphysical A=1-R-T={:.4f} << 0 (energy created); R/T are "
                      "unreliable.".format(A), FEMDiagnosticWarning, stacklevel=2)
    # Energy-closure check: the budget A=1-R-T and the INDEPENDENTLY measured volumetric absorption
    # must agree for lossless cladding (audit OS-4). A large gap means the R/T extraction or the
    # field is inconsistent -- surface it on the SOLVE path (previously only validation scripts
    # compared the two). The 5e-2 band tolerates the OS-4 lossy-cladding case without false-firing
    # on the validated lossless ones.
    if (A is not None and A_independent is not None
            and (not math.isfinite(A_independent) or abs(A - A_independent) > 5e-2)):
        warnings.warn(
            "solve_fem: energy-closure mismatch -- budget A=1-R-T={:.4f} vs independently measured "
            "volumetric absorption A_independent={:.4f} (|diff|={:.2e} > 5e-2); R/T are "
            "inconsistent with the field. LIKELY CAUSE: HIGHER-ORDER DIFFRACTION -- R/T are 0-order "
            "(specular) only, so a period > lambda/n cell loses the diffracted power from R/T and it "
            "shows up as A (A_independent ~ 0 here flags exactly this; use R_flux/T_flux for the "
            "all-orders total, or a sub-wavelength cell). Other causes: a lossy cladding (A_independent "
            "qualitative) or an extraction error. Treat R/T/A as suspect.".format(
                A, A_independent, abs(A - A_independent)), FEMDiagnosticWarning, stacklevel=2)
    result = OpticalResult(r=r, R=R, phase_deg=float(np.degrees(np.angle(r))),
                           solve_time_s=dt, t=t, T=T, A=A, A_independent=A_independent,
                           R_flux=R_flux, T_flux=T_flux, per_region_absorption=per_region_A,
                           fit_relres=fit_relres, r_cross=r_cross, linear_solver=_ls)
    if return_field:
        # a quarter cell at normal incidence holds a field of ONE mirror class: the wall whose normal
        # is parallel to E is the Dirichlet one (see the symmetry-cell branch above)
        _mc = None
        if getattr(geo, "sym_x", False) and getattr(geo, "sym_y", False):
            _mc = (-1, 1) if optical.polarization == "x" else (1, -1)
        return result, FEMField(mesh=mesh, fes=fes, gfu=gfu, bg_field=E_bg, order=int(order),
                                lambda_m=float(lambda_m), k0_per_nm=float(k0), mirror_class=_mc)
    return result


def solve_fem_pols(geo: OpticalGeometry, lambda_m: float, eps_cf: ng.CoefficientFunction,
                   optical: "OpticalSpec", pols=("x", "y"), *,
                   factor_cache: "FEMFactorCache | None" = None, **kwargs) -> "dict":
    """solve_fem for several polarizations of ONE incidence, sharing one factorization.

    The FEM matrix does not depend on the polarization, only the right-hand side does, so with a
    direct solver every polarization after the first is a single back-substitution (measured
    2026-11-02: r_y from the shared factorization equals a separate solve_fem to <= 9e-16, at
    0.02-0.2 s instead of a 1.6-34 s factorization). Pass cross_pol=True at normal incidence for the
    full Jones matrix: {'x': (r_xx, r_yx), 'y': (r_xy, r_yy)} as (res.r, res.r_cross). At an oblique
    angle, pols=('y', 'p') gives s and p. A symmetry-reduced cell gains nothing: its PEC/PMC walls
    follow the polarization, so each polarization has its own space and factorization. BDDC-GMRes
    solves (large cells under linear_solver='auto') do not share a factorization either.

    Returns {pol: OpticalResult}. kwargs pass through to solve_fem; `factor_cache` (default: a fresh
    FEMFactorCache for this call) may be shared with further calls on the same mesh."""
    pols = tuple(pols)
    if not pols or len(set(pols)) != len(pols):
        raise ValueError("solve_fem_pols: pols must be a non-empty sequence of distinct polarizations, "
                         "got {!r}".format(pols))
    cache = factor_cache if factor_cache is not None else FEMFactorCache()
    return {p: solve_fem(geo, lambda_m, eps_cf, dataclasses.replace(optical, polarization=p),
                         factor_cache=cache, **kwargs)
            for p in pols}


@dataclass
class SourcedResult:
    """Result of a source-driven FEM solve (solve_fem_sourced): the radiated field plus the
    per-port radiated power. Unlike OpticalResult (an incident-wave R/T), this describes the field
    RADIATED by an imposed current / equivalent-polarization source with NO incident wave.

    fes/gfu:   the periodic HCurl space and the solved SCATTERED GridFunction (equals the TOTAL
               field when bg_field is None).
    bg_field:  the analytic background E0 (a CoefficientFunction) the scattered field is measured
               on top of (the source's radiation in the uniform reference medium), or None.
    a_up/a_down: 0-order outgoing plane-wave amplitude (V/m, projected onto probe_pol) in the
               superstrate (up) and substrate (down); a_down is None with no substrate buffer.
    p_up/p_down: time-averaged radiated power through the top/bottom port INTEGRATED over the unit
               cell (Watts). Both are LOSSLESS-medium plane-wave fluxes: solve_fem_sourced RAISES on
               a lossy n_super, and p_down is None with no substrate buffer, with an evanescent
               0-order, or with a LOSSY n_sub (audit F-3).
    relres:    the iterative-solver relative residual (0.0 for a direct umfpack solve)."""
    fes:          object
    gfu:          object
    bg_field:     object
    a_up:         complex
    a_down:       "complex | None"
    p_up:         float
    p_down:       "float | None"
    solve_time_s: float
    relres:       float


def solve_fem_sourced(geo: OpticalGeometry, lambda_m: float,
                        eps_cf: ng.CoefficientFunction, optical: "OpticalSpec",
                        *, order: int = 2, n_super: complex = 1.0 + 0j,
                        n_sub: complex = 1.0 + 0j,
                        bg_field: "ng.CoefficientFunction | None" = None,
                        eps_ref: "complex | ng.CoefficientFunction | None" = None,
                        volume_current: "ng.CoefficientFunction | None" = None,
                        surface_currents: "dict | None" = None,
                        k_par_per_nm: "tuple[float, float]" = (0.0, 0.0),
                        probe_pol: "tuple[float, float, float]" = (1.0, 0.0, 0.0),
                        verbose: bool = False) -> SourcedResult:
    """Source-driven sibling of solve_fem: solve the SAME periodic layered curl-curl weak form,
    but driven by an imposed current / equivalent-polarization source instead of an incident plane
    wave, and return the radiated field + per-port radiated power. ADDITIVE -- solve_fem is
    untouched; this shares its PML / periodic-space / solver machinery. SI units, exp(-i omega t).

    The physical time-harmonic Maxwell curl-curl equation with a free current density J (SI, A/m^2)
    is (see e.g. Nireekshan Reddy et al., JOSA B 2017, Eq. 7)

        curl curl E - k0^2 eps E = i omega mu0 J = i k0 Z0 J        (Z0 = free-space impedance)

    In the solver's nm-length weak form (mesh coordinates in nm, k0 and ng.curl in nm^-1) the volume
    RHS is  i * k0 * Z0 * (J / S) . v  and a surface current sheet K (A/m) on a named boundary is
    i * k0 * Z0 * K . v_trace  (S = 1e9 nm/m; derived by rescaling curl_phys = S*ng.curl and
    dV_phys = dV_nm / S^3, dA_phys = dA_nm / S^2 -- the surface term carries no 1/S, the volume term
    one).

    TWO source routes:
      * SCATTERED-FIELD (preferred, WELL-CONDITIONED): pass bg_field = E0 (the source's radiation in
        a UNIFORM reference medium eps_ref, a homogeneous solution of curl curl E0 - k0^2 eps_ref E0
        = the source) and eps_ref. The FEM then solves the bounded scattered correction driven by
        k0^2 (eps - eps_ref) E0 -- byte-for-byte the same source structure solve_fem uses, so it
        inherits solve_fem's conditioning. The TOTAL field is E0 + gfu. This is the route the SHG
        two-step (shg_fem) uses: E0 is the analytic radiation of the surface-SHG sheet.
      * DIRECT current (volume_current J and/or surface_currents {bnd: K}): added straight to the
        RHS as above. ACCURACY (measured 2026-07-19, superseding an earlier 'near-null interior
        mode / ~2-2.5x low-loss bias' claim that adversarial verification could NOT reproduce):
        with the direct umfpack solve the extracted p_up matches independent current-sheet closed
        forms to ~0.3% at normal incidence and ~1-5.5% oblique (0-40 deg; the growth is the
        documented fixed-alpha z-PML oblique error) EVEN in an all-vacuum open cell, and to ~2-5%
        with a metal-backed sheet. Iterative solvers (gmres/bddc) may still struggle on low-loss
        curl-curl source problems -- watch relres -- but with a direct factorization both routes
        are quantitatively reliable.

    k_par_per_nm = (kx, ky) is the in-plane (Bloch) wavevector the source carries (0 at normal
    incidence; for surface-SHG at 2*omega it is 2 * k_par of the fundamental). probe_pol projects
    the field onto the polarization of interest for the 0-order amplitude fit -- it must be the
    FULL polarization unit vector of the outgoing wave for p_up to be the true flux: for a p-pol
    wave pass (cos th, 0, -sin th); a tangential-only (1,0,0) projection captures Ex = E cos(th)
    and under-counts the power by cos^2(th). Radiated power REQUIRES a LOSSLESS (vacuum/
    dielectric) super/substrate: p_up = |a|^2 (Re kz / k0)/(2 Z0) A is the plane-wave flux of a
    lossless medium, and a lossy superstrate makes it meaningless (measured: Im(eps_super) = 1
    inflates p_up ~5x vs the analytic sheet power; Im = 5 by ~260x). This lossless-superstrate
    constraint -- not solver conditioning -- is the real limit of the power read-out, and it is now
    ENFORCED (audit F-3): a lossy n_super RAISES NotImplementedError, mirroring solve_fem's
    _incidence_geometry guard (previously only solve_fem raised, so the drivers that reach this
    function WITHOUT a prior solve_fem call -- shg_structured_two_step via
    _reconstruct_fundamental_field -- passed a lossy superstrate end to end). A lossy n_sub is
    treated the way solve_fem treats its lossy-cladding flux diagnostic: p_down is returned as None
    (with a warning) rather than as a silently-wrong number; a_down (an amplitude, not a power) is
    still returned.

    REGIME GUARDS (audit F-13 -- this path used to carry NONE of solve_fem's, so a driver that
    reaches it WITHOUT a prior solve_fem call, i.e. shg_structured_two_step, ran unchecked):
      * TENSOR eps -> NotImplementedError. There is no UPML branch here and mesh.SetPML is called
        unconditionally, which eps_assembler documents as WRONG for an anisotropic medium; NGSolve
        would otherwise raise "Dimensions don't match" from deep inside the form assembly.
      * the radiated 0-order's polar angle, recovered from sin(theta) = |k_par|/(n_super k0), is
        held to the SAME ~50 deg PML envelope solve_fem enforces (and emits the same once-per-
        process non-angle-aware-PML advisory). sin(theta) > 1 (an evanescent 0-order, i.e. a
        near-field source) is not an angle and is left alone.
      * a port whose |kz| ~ 0 (grazing cutoff) -> NotImplementedError: the two-wave fit basis
        degenerates to rank 1 there, so the amplitude split is arbitrary."""
    if abs(complex(n_super).imag) > 1e-9:
        # p_up = |a|^2 (Re kz/k0)/(2 Z0) A is the plane-wave flux of a LOSSLESS medium; in a lossy
        # superstrate the 2-wave fit's "outgoing" amplitude is z-dependent and the flux formula
        # over-counts (measured 5.03x at Im(eps_super)=1, 66.5x at n_super=1+2j). solve_fem raises
        # on exactly this input (see _incidence_geometry) -- match it. (Audit F-3.)
        raise NotImplementedError(
            "solve_fem_sourced: the radiated-power read-out p_up = |a|^2 (Re kz/k0)/(2 Z0) A is the "
            "plane-wave flux of a LOSSLESS superstrate (Im(n_super)=0); got n_super={:.4g}, which "
            "inflates p_up by ~5x at Im(eps_super)=1 and ~260x at Im(eps_super)=5. Use a lossless "
            "(vacuum/dielectric) incidence medium -- solve_fem raises on the same input."
            .format(complex(n_super)))
    if tuple(getattr(eps_cf, "dims", ())) == (3, 3):
        # solve_fem routes a TENSOR eps through an explicit UPML (the anisotropic PML material
        # tensor folded into the weak form) precisely because mesh.SetPML's coordinate stretch is
        # WRONG for an anisotropic medium (eps_assembler: a resolution-INDEPENDENT ~3% error on the
        # decoupled component). This path has no UPML branch and calls mesh.SetPML unconditionally
        # below, and its scalar `eps_cf * (u*v)` mass term does not even ASSEMBLE against a 3x3 CF
        # (NGSolve raises "Dimensions don't match, op = -" from deep inside the form). Refuse HERE,
        # where the reason is visible. (Audit F-13.)
        raise NotImplementedError(
            "solve_fem_sourced: a TENSOR (3x3, anisotropic/gyrotropic) eps is not supported -- the "
            "sourced path has no UPML branch and mesh.SetPML's scalar coordinate stretch is wrong "
            "for an anisotropic medium. Use solve_fem (which builds the explicit UPML for tensor "
            "eps) for an incident-wave solve, or pass a scalar/diagonal eps here.")
    if getattr(geo, "sym_x", False) or getattr(geo, "sym_y", False):
        # This path builds ng.Periodic(HCurl(dirichlet="")) whatever the geometry. On a
        # symmetry-reduced mesh (no periodic identification on the reduced axis) that leaves every
        # symmetry wall NATURAL, i.e. it silently selects the one mirror class whose tangential E is
        # free on both walls -- right for a source of exactly that parity and wrong for every other
        # (a source of the opposite parity radiates nothing into it). The source's parity is not
        # known here, so refuse; ScatteredFieldFEM takes the wall types explicitly.
        raise NotImplementedError(
            "solve_fem_sourced: a symmetry-reduced mesh (geo.sym_x={}, geo.sym_y={}) is not "
            "supported -- this path leaves every symmetry wall natural, which is correct for only "
            "one mirror class of source. Build the full periodic cell (Mesh3DSpec.symmetry='none'), "
            "or use ScatteredFieldFEM, which takes the Dirichlet walls of each mirror class "
            "explicitly.".format(bool(getattr(geo, "sym_x", False)), bool(getattr(geo, "sym_y", False))))
    _apply_fem_threads(optical)
    k0 = 2.0 * math.pi / (lambda_m * S)        # nm^-1
    mesh = geo.mesh
    kx, ky = float(k_par_per_nm[0]), float(k_par_per_nm[1])
    oblique = math.hypot(kx, ky) > 1e-12 * k0
    if oblique:
        # audit F-13: the sourced path carried NONE of solve_fem's incidence guards, so
        # shg_structured_two_step at 70 deg ran straight past the envelope where the same PML makes
        # solve_fem refuse. The source carries k_par instead of an OpticalSpec angle, so the
        # radiated 0-order's polar angle is recovered from the superstrate dispersion
        # sin(theta) = |k_par| / (n_super k0) and compared as a SINE (no asin round-trip at the cap).
        # sin > 1 means the 0-order is EVANESCENT in the superstrate -- a legitimate near-field
        # source problem, not an angle -- so the PML envelope simply does not apply there.
        n_sup_r = abs(complex(n_super).real)
        sin_th = math.hypot(kx, ky) / (n_sup_r * k0) if n_sup_r * k0 > 0.0 else float("inf")
        if sin_th <= 1.0:
            if sin_th > _FEM_SIN_THETA_MAX * (1.0 + 1e-12):
                raise NotImplementedError(
                    "solve_fem_sourced: the radiated 0-order leaves at |theta| = {:.1f} deg "
                    "(|k_par| = {:.4g} nm^-1, n_super = {:.4g}), beyond the FEM's validated "
                    "envelope (~{:.0f} deg) -- the fixed-alpha HalfSpace z-PML is not angle-aware "
                    "and VIOLATES energy conservation above it (R+T ~ 1.17 at 60 deg), so p_up/"
                    "p_down would be silently wrong. solve_fem raises on the same geometry."
                    .format(math.degrees(math.asin(min(1.0, sin_th))), math.hypot(kx, ky),
                            complex(n_super), _FEM_THETA_MAX_DEG))
            _advise_once("oblique_pml", _OBLIQUE_PML_ADVICE, stacklevel=2)

    # ---- PML: clone solve_fem's scalar HalfSpace z-stretch (this ordering -- UnSetPML then SetPML
    # BEFORE building the FESpace/forms -- matters; a SetPML after the forms silently zeros the RHS).
    z_air_top = geo.z_super_interface_nm
    z_sub_top = geo.z_sub_interface_nm
    try:
        mesh.UnSetPML("pml_top"); mesh.UnSetPML("pml_bot")
    except Exception:
        pass
    mesh.SetPML(ng.pml.HalfSpace(point=(0, 0, z_air_top), normal=(0, 0, 1), alpha=1j), "pml_top")
    mesh.SetPML(ng.pml.HalfSpace(point=(0, 0, z_sub_top), normal=(0, 0, -1), alpha=1j), "pml_bot")

    # ---- periodic HCurl space (quasi-periodic Bloch phases if the source carries k_par) ----
    bloch_phased = bool(oblique and (geo.n_px or geo.n_py))       # audit F-9
    if bloch_phased:
        phases = _bloch_phase_list(geo, kx, ky)
        fes = ng.Periodic(ng.HCurl(mesh, order=order, complex=True, dirichlet=""), phase=phases)
    else:
        fes = ng.Periodic(ng.HCurl(mesh, order=order, complex=True, dirichlet=""))
    u, v = fes.TrialFunction(), fes.TestFunction()

    # audit F-9: symmetric=True was a FALSE statement whenever the source carries k_par -- the
    # Bloch-phased space conjugates the phase on the test side, so the assembled matrix is
    # Hermitian-not-symmetric (real eps) or neither (lossy eps). Inert in ngsolve 6.2.2604 but it
    # must not be asserted; see the matching note in solve_fem.
    a = ng.BilinearForm(fes, symmetric=not bloch_phased)
    a += (ng.curl(u) * ng.curl(v) - k0 ** 2 * eps_cf * (u * v)) * ng.dx
    f = ng.LinearForm(fes)
    if bg_field is not None:
        # scattered-field source k0^2 (eps - eps_ref) E0 -- nonzero only where eps != eps_ref (the
        # structure). eps_ref may be a scalar (uniform reference) or a CF.
        eps_ref_cf = eps_ref if isinstance(eps_ref, ng.CoefficientFunction) else \
            ng.CoefficientFunction(complex(eps_ref if eps_ref is not None else 1.0))
        f += (k0 ** 2 * (eps_cf - eps_ref_cf) * (bg_field * v)) * ng.dx
    if volume_current is not None:
        f += (1j * k0 * Z0 * (volume_current * v) / S) * ng.dx
    if surface_currents:
        # audit F-8 (same silent no-op as solve_fem's sheet_bcs): an unknown boundary name here
        # assembles ||f|| = 0, i.e. the imposed sheet current just is not there and the "radiated"
        # power comes back as the source-free answer.
        _validate_sheet_bcs(mesh, surface_currents)
        for _bnd, _K in surface_currents.items():
            f += (1j * k0 * Z0 * (_K * v.Trace())) * ng.ds(definedon=mesh.Boundaries(_bnd))

    _ls = optical.linear_solver
    if _ls == "auto":
        # no symmetric fast path here (sparsecholesky is a solve_fem option, below), so 'auto' is
        # pardiso / umfpack by size, else BDDC-GMRes -- the same thresholds as solve_fem
        _ls = _auto_linear_solver(fes.FreeDofs().NumSet(), False, optical)
    if _ls == "pardiso" and not pardiso_available():
        _advise_once(
            "pardiso_unavailable",
            "linear_solver='pardiso' needs Intel MKL (`pip install mkl`, or the dynameta[pardiso] extra); "
            "falling back to 'umfpack'. [reported once per process]")
        _ls = "umfpack"
    if _ls in ("ams", "hypre"):
        # the sourced path has no AMS branch; it used to reach pre.mat with pre = None
        _advise_once(
            "ams_sourced",
            "linear_solver='{}' is a solve_fem option; solve_fem_sourced uses 'bddc_gmres' instead. "
            "[reported once per process]".format(_ls))
        _ls = "bddc_gmres"
    if _ls == "bddc_cg" and bloch_phased:
        _advise_once(                                          # audit F-9 (see solve_fem)
            "bddc_cg_nonsymmetric",
            "linear_solver='bddc_cg' is invalid for this solve: a k_par-carrying source makes the "
            "space quasi-periodic (Bloch-phased) and the assembled matrix non-symmetric, while "
            "ng.solvers.CGSolver runs COCG, which assumes complex-SYMMETRIC. Falling back to "
            "'bddc_gmres' (same BDDC preconditioner). [reported once per process]")
        _ls = "bddc_gmres"
    if _ls == "sparsecholesky":
        # OpticalSpec admits it for solve_fem's symmetric scattered-field solve; the sourced curl-curl
        # operator is near-singular for low-loss / open-cavity problems (see the residual warning
        # below), where a symmetry-ASSUMING factorization has no residual guard here. Direct anyway.
        _advise_once(
            "sparsecholesky_sourced",
            "linear_solver='sparsecholesky' is a solve_fem option; solve_fem_sourced uses 'umfpack' "
            "instead. [reported once per process]")
        _ls = "umfpack"
    pre = ng.Preconditioner(a, "bddc") if _ls.startswith("bddc") else None
    gfu = ng.GridFunction(fes)
    t0 = time.time()
    with ng.TaskManager():
        a.Assemble(); f.Assemble()
        if _ls in ("umfpack", "pardiso"):
            gfu.vec.data = a.mat.Inverse(freedofs=fes.FreeDofs(), inverse=_ls) * f.vec
        elif _ls == "bddc_cg":
            inv = ng.solvers.CGSolver(mat=a.mat, pre=pre.mat, tol=optical.gmres_rtol,
                                        maxiter=optical.gmres_max_iter)
            gfu.vec.data = inv * f.vec
        else:
            # reltol, not tol (= ABSOLUTE in ngsolve.solvers.GMRes) -- see solve_fem
            ng.solvers.GMRes(A=a.mat, b=f.vec, pre=pre.mat, x=gfu.vec,
                                reltol=optical.gmres_rtol, maxsteps=optical.gmres_max_iter,
                                printrates=verbose)
    dt = time.time() - t0

    rvec = gfu.vec.CreateVector()
    rvec.data = f.vec - a.mat * gfu.vec
    bn = float(np.linalg.norm(f.vec.FV().NumPy()))
    relres = float(np.linalg.norm(rvec.FV().NumPy())) / bn if bn > 1e-300 else 0.0
    if relres > 1e-3:
        warnings.warn(
            "solve_fem_sourced: solver '{}' did not converge (relative residual {:.2e} > 1e-3). The "
            "curl-curl operator is near-singular for low-loss / open-cavity source problems (the "
            "DIRECT current route especially); use the scattered-field route (bg_field/eps_ref) with "
            "a metal-filled cell, linear_solver='umfpack', or refine.".format(
                optical.linear_solver, relres), UnreliableResultWarning, stacklevel=2)

    # ---- radiated 0-order amplitudes + per-port power (total field = bg_field + gfu) ----
    total = gfu if bg_field is None else (bg_field + gfu)
    Px, Py = geo.period_x_nm, geo.period_y_nm
    proj = (complex(probe_pol[0]), complex(probe_pol[1]), complex(probe_pol[2]))
    kz_s = complex(cmath.sqrt((complex(n_super) * k0) ** 2 - kx ** 2 - ky ** 2))
    if kz_s.imag < 0:
        kz_s = -kz_s
    _refuse_grazing_port(kz_s, k0, "superstrate", n_super, kx, ky)          # audit F-13
    a_up = _sourced_port_amp(mesh, total, geo, kz_s, proj, kx, ky, "superstrate", +1,
                             fe_order=order)
    area_phys = (Px * Py) / S ** 2
    p_up = (abs(a_up) ** 2 * (kz_s.real / k0) / (2.0 * Z0)) * area_phys
    a_down = p_down = None
    if "substrate" in geo.z_intervals_nm:
        kz_b = complex(cmath.sqrt((complex(n_sub) * k0) ** 2 - kx ** 2 - ky ** 2))
        if kz_b.imag < 0:
            kz_b = -kz_b
        _refuse_grazing_port(kz_b, k0, "substrate", n_sub, kx, ky)          # audit F-13
        a_down = _sourced_port_amp(mesh, total, geo, kz_b, proj, kx, ky, "substrate", -1,
                                   fe_order=order)
        if abs(complex(n_sub).imag) > 1e-9:
            # Same lossless-medium restriction as p_up, on the DOWN port. A metal-backed cell
            # (n_sub = sqrt(eps_metal)) is a legitimate, common configuration whose UP-port power is
            # still valid, so this flags/omits p_down instead of raising (mirroring solve_fem, which
            # leaves its R_flux/T_flux diagnostic None for a lossy cladding). (Audit F-3.)
            # audit T-13: FEMDiagnosticWarning, not a bare UserWarning. This is an ADVISORY about
            # the SOLVE REGIME (a metal-backed cell is a legitimate configuration and the result is
            # correct -- p_down is simply omitted), which is exactly what the category exists for;
            # a plain UserWarning would mean "the caller made a mistake". Categorising it here is
            # what let pyproject's temporary message-scoped exemption be deleted: conftest's
            # conditional `ignore::FEMDiagnosticWarning` now covers it alongside the solver's other
            # advisories, and a caller silencing the class silences this one too.
            warnings.warn(
                "solve_fem_sourced: p_down is undefined for a LOSSY substrate (Im(n_sub)={:.3g} != 0) "
                "-- the plane-wave flux formula assumes a lossless medium -- so it is returned as "
                "None rather than a silently-wrong power. a_up/p_up (lossless superstrate) and "
                "a_down are unaffected.".format(complex(n_sub).imag),
                FEMDiagnosticWarning, stacklevel=2)
        elif kz_b.real > 1e-9 * k0:
            # lossless-substrate z-flux of a tangential-field plane wave (valid for a vacuum/
            # dielectric substrate); the SHG use case radiates into a vacuum superstrate.
            p_down = (abs(a_down) ** 2 * (kz_b.real / k0) / (2.0 * Z0)) * area_phys
    return SourcedResult(fes=fes, gfu=gfu, bg_field=bg_field, a_up=complex(a_up),
                          a_down=(None if a_down is None else complex(a_down)),
                          p_up=float(p_up), p_down=(None if p_down is None else float(p_down)),
                          solve_time_s=dt, relres=relres)


class ScatteredFieldFEM:
    """Scattered-field solves against a CALLER-SUPPLIED background, many right-hand sides on ONE
    matrix.

    solve_fem owns its background (the two-medium Fresnel plane wave), its lateral boundary (a
    periodic or polarization-keyed symmetry cell) and its PML (top and bottom). This class is the
    same curl-curl operator with those three handed in, for the problems solve_fem cannot pose:

      * a background that is not the two-medium field -- the plane wave of an N-layer stack
        (optics.layered_field), or ONE MIRROR-PARITY PART of an oblique plane wave;
      * a lateral boundary that is not periodic -- an isolated scatterer inside a lateral PML, with
        the symmetry walls of each mirror class named by the caller;
      * many right-hand sides on one matrix -- e.g. one incoming plane wave per collection direction
        of a reciprocity calculation. The matrix does not depend on the background, so the
        factorization is built once and every solve() is one right-hand-side assembly (restricted
        to ``source_regions``) plus one back-substitution.

    Weak form (lengths in nm, exp(-i omega t)), E = E_bg + E_sc:

        int curl E_sc . curl v - k0^2 eps E_sc . v  =  k0^2 int (eps - eps_bg) E_bg . v

    where E_bg solves curl curl E_bg = k0^2 eps_bg E_bg everywhere, so the source lives only where
    eps differs from eps_bg (the scatterer). The caller is responsible for that, and for E_bg
    obeying every Dirichlet wall it names (tangential E_bg = 0 there): a background that violates
    its wall is NOT corrected -- the scattered field gets a homogeneous wall condition.

    Parameters
    ----------
    mesh, lambda_m, eps_cf, optical : as solve_fem (eps_cf SCALAR; a 3x3 tensor raises -- there is
        no UPML branch here). ``optical`` supplies linear_solver / auto_direct_max_dofs / gmres_* /
        num_threads; its incidence fields are ignored (the background carries the incidence).
    eps_bg_cf : the background permittivity (CoefficientFunction or scalar).
    order : polynomial order of the HCurl space.
    dirichlet : '|'-joined boundary names carrying tangential E = 0 (PEC / odd-tangential mirror
        walls). Every name must exist on the mesh (an unknown name is refused: netgen would
        otherwise drop it silently and solve the natural-wall problem instead).
    pml : sequence of ``(ngsolve.pml transformation, region pattern)`` applied with mesh.SetPML
        BEFORE the space is built (a SetPML after the forms silently zeros the right-hand side).
        mesh.SetPML is MESH-GLOBAL state: do not interleave solves that need different PMLs on the
        same mesh object.
    source_regions : '|'-joined region names containing every point where eps != eps_bg. None
        integrates the right-hand side over the whole mesh (always correct, slower). CHECKED: a
        named set that leaves eps != eps_bg anywhere else is refused (the source there would be lost).
    source_bonus_intorder : extra quadrature order for the right-hand side (the background is an
        analytic exponential, not a polynomial).
    order_by_region : {region name: order} raising the polynomial order on the named regions above
        the base ``order`` (their cells, faces and edges; a face or edge shared with a lower-order
        region takes the higher order, so the space stays conforming). Second order is needed only
        where the field is hard to represent (measurements below).
    type1 : build the space with ngsolve's ``type1=True`` (Nedelec elements of the FIRST kind: the
        highest-order gradient functions are left out). The curl -- and with it the wave -- is
        resolved to the same order with about two thirds of the unknowns of the default space.
        (Combined with order_by_region, the RAISED regions get the default, full space: measured on a
        small box raised everywhere to order 2, 907 unknowns against 740 for uniform type1 and 1110
        for the full space. Use one or the other.)

    MEASURED 2026-12-12 on a film-coupled silver particle (3 nm gap, periodic quarter cell, 109k
    elements, 10 threads, sparsecholesky unless noted); absorbed fraction / mean normal field in the
    gap at two wavelengths on the flank and near the peak of the gap resonance:

        space                                   unknowns   time    memory   1140 nm        1120 nm
        order 1                                 261k        33 s    6 GB    0.945 / 37.7   0.758 / 34.5
        order 1, order 2 in the gap column      496k       122 s   16 GB    0.949 / 37.8   0.748 / 34.3
        the same + order 2 in the particle      614k       230 s   23 GB    0.957 / 38.0   0.734 / 34.0
        order 2, type1                          702k       216 s   24 GB    0.962 / 38.1   0.733 / 34.0
        order 2 (MKL-PARDISO)                  1052k      ~950 s   86 GB    0.961 / 38.1   0.735 / 34.0

    sparsecholesky could not allocate the full second-order factorization ("bad array new length"),
    with or without static condensation. So: order 1 is within ~1 % in the field (a few nm in the
    resonance position); order 2 with type1=True reproduces these two integrated measures of full
    second order at a quarter of its time and memory. That agreement needs a mesh that resolves the
    field: on a grossly under-resolved test mesh (423 elements) the two order-2 spaces differ
    pointwise by 6e-2. A pointwise (profile) comparison on the production mesh has not been made.

    The matrix is complex SYMMETRIC (scalar eps, no Bloch phase), so linear_solver='auto' picks
    NGSolve's LDL^T ('sparsecholesky') up to auto_direct_max_dofs and BDDC-GMRes above; a direct
    factorization other than umfpack is accepted only at a direct solver's free-DOF residual
    (<= 1e-8), checked on the first solve (every solve with check_every_solve=True). Memory: the
    factorization (~27 kB per free DOF for sparsecholesky, measured on solve_fem) plus ONE
    GridFunction -- solve() overwrites and returns the same GridFunction unless new_gridfunction=True,
    so evaluate what you need from a solve before the next one. release() drops the factorization.

    Measured 2026-12-12 on an isolated film-coupled particle (quarter domain, first order, 253k DOFs,
    3 threads): factorization 76-93 s, then ~1 s per right-hand side including the field
    evaluation."""

    def __init__(self, mesh, lambda_m: float, eps_cf, optical: "OpticalSpec", *, eps_bg_cf,
                 order: int = 2, dirichlet: str = "", pml=(), source_regions: "str | None" = None,
                 source_bonus_intorder: int = 2, check_every_solve: bool = False,
                 order_by_region: "dict | None" = None, type1: bool = False):
        if tuple(getattr(eps_cf, "dims", ())) == (3, 3):
            raise NotImplementedError(
                "ScatteredFieldFEM: a TENSOR (3x3) eps is not supported -- mesh.SetPML's scalar "
                "coordinate stretch is wrong for an anisotropic medium and there is no UPML branch "
                "here (solve_fem has one for incident-wave solves).")
        _apply_fem_threads(optical)
        self.mesh = mesh
        self.lambda_m = float(lambda_m)
        self.k0 = 2.0 * math.pi / (self.lambda_m * S)             # nm^-1
        self.order = int(order)
        self.check_every_solve = bool(check_every_solve)
        walls = [w for w in str(dirichlet).split("|") if w]
        known = set(mesh.GetBoundaries())
        missing = [w for w in walls if w not in known]
        if missing:
            raise ValueError(
                "ScatteredFieldFEM: dirichlet wall(s) {} are not boundary names of this mesh (netgen "
                "would drop them silently and solve the natural-wall problem). Boundaries present: {}."
                .format(missing, sorted(known)))
        if source_regions is not None:
            mats = set(mesh.GetMaterials())
            bad = [r for r in str(source_regions).split("|") if r and r not in mats]
            if bad:
                raise ValueError(
                    "ScatteredFieldFEM: source_regions {} are not region names of this mesh (the "
                    "right-hand side would silently lose them). Regions present: {}."
                    .format(bad, sorted(mats)))
        # ---- PML before the space and the forms (see solve_fem_sourced on the ordering) ----
        self._pml_regions = []
        _all_mats = set(mesh.GetMaterials())
        for _trafo, _regions in pml:
            _bad = [r for r in str(_regions).split("|") if r and r not in _all_mats]
            if _bad or not str(_regions):
                raise ValueError(
                    "ScatteredFieldFEM: pml region(s) {} are not region names of this mesh (no PML "
                    "would be set there and the outgoing field would reflect). Regions present: {}."
                    .format(_bad or [str(_regions)], sorted(_all_mats)))
            try:
                mesh.UnSetPML(_regions)
            except Exception:                                         # noqa: BLE001 (none set yet)
                pass
            mesh.SetPML(_trafo, _regions)
            self._pml_regions.append(str(_regions))
        self.type1 = bool(type1)
        if self.type1:
            self.fes = ng.HCurl(mesh, order=self.order, type1=True, complex=True, dirichlet="|".join(walls))
        else:
            self.fes = ng.HCurl(mesh, order=self.order, complex=True, dirichlet="|".join(walls))
        self.order_by_region = {str(k): int(o) for k, o in (order_by_region or {}).items()}
        if self.order_by_region:
            mats = set(mesh.GetMaterials())
            bad = sorted(r for r in self.order_by_region if r not in mats)
            low = sorted(r for r, o in self.order_by_region.items() if o < self.order)
            if bad or low:
                raise ValueError(
                    "ScatteredFieldFEM: order_by_region names unknown regions {} or orders below the "
                    "base order {} on {}. Regions present: {}.".format(bad, self.order, low, sorted(mats)))
            for el in self.fes.Elements(ng.VOL):
                o = self.order_by_region.get(el.mat)
                if o is not None and o > self.order:
                    self.fes.SetOrder(ng.NodeId(ng.CELL, el.nr), o)
                    for _f in el.faces:
                        self.fes.SetOrder(_f, o)
                    for _e in el.edges:
                        self.fes.SetOrder(_e, o)
            self.fes.UpdateDofTables()
        self.max_order = max([self.order] + list(self.order_by_region.values()))
        u, v = self.fes.TnT()
        self._v = v
        self.eps_cf = eps_cf
        self.eps_bg_cf = (eps_bg_cf if isinstance(eps_bg_cf, ng.CoefficientFunction)
                          else ng.CoefficientFunction(complex(eps_bg_cf)))
        self._contrast = self.k0 ** 2 * (self.eps_cf - self.eps_bg_cf)
        self._dx_src = (ng.dx(bonus_intorder=int(source_bonus_intorder)) if source_regions is None
                        else ng.dx(definedon=mesh.Materials(str(source_regions)),
                                   bonus_intorder=int(source_bonus_intorder)))
        self.ndof = int(self.fes.ndof)
        self.nfree = int(self.fes.FreeDofs().NumSet())
        if source_regions is not None:
            # the right-hand side is assembled on source_regions only: a contrast anywhere else would
            # be a source silently dropped. Measure it (one integration; |.| because the Jacobian of
            # a PML region is complex).
            _src = {r for r in str(source_regions).split("|") if r}
            _rest = "|".join(m for m in dict.fromkeys(mesh.GetMaterials()) if m not in _src)
            if _rest:
                _d = self.eps_cf - self.eps_bg_cf
                _leak = abs(ng.Integrate(ng.Norm(_d) ** 2, mesh, definedon=mesh.Materials(_rest)))
                _ref = abs(ng.Integrate(ng.Norm(self.eps_cf) ** 2, mesh, definedon=mesh.Materials(_rest)))
                if not _leak <= 1e-20 * max(_ref, 1e-300):
                    raise ValueError(
                        "ScatteredFieldFEM: eps differs from eps_bg OUTSIDE source_regions={!r} "
                        "(integrated |eps - eps_bg|^2 = {:.3g} of |eps|^2 = {:.3g} there): the "
                        "right-hand side would lose that source. Name every region whose material "
                        "differs from the background, or pass source_regions=None."
                        .format(str(source_regions), _leak, _ref))

        _ls = optical.linear_solver
        self._explicit_sparsecholesky = (_ls == "sparsecholesky")
        if _ls == "auto":
            _ls = _auto_linear_solver(self.nfree, True, optical)
        if _ls == "pardiso" and not pardiso_available():
            _advise_once(
                "pardiso_unavailable",
                "linear_solver='pardiso' needs Intel MKL (`pip install mkl`, or the dynameta[pardiso] extra); "
                "falling back to 'umfpack'. [reported once per process]")
            _ls = "umfpack"
        if _ls in ("ams", "hypre"):
            _advise_once(
                "ams_scattered",
                "linear_solver='{}' is a solve_fem option; ScatteredFieldFEM uses 'bddc_gmres' instead. "
                "[reported once per process]".format(_ls))
            _ls = "bddc_gmres"
        self._gmres_rtol = float(optical.gmres_rtol)
        self._gmres_max_iter = int(optical.gmres_max_iter)

        self._a = ng.BilinearForm(self.fes, symmetric=True)
        self._a += (ng.curl(u) * ng.curl(v) - self.k0 ** 2 * self.eps_cf * (u * v)) * ng.dx
        self._pre = ng.Preconditioner(self._a, "bddc") if _ls.startswith("bddc") else None
        self._inv = None
        t0 = time.time()
        with ng.TaskManager():
            self._a.Assemble()
            if _ls in _DIRECT_SOLVERS:
                self._inv = self._a.mat.Inverse(freedofs=self.fes.FreeDofs(), inverse=_ls)
        self.factor_time_s = time.time() - t0
        self.linear_solver = _ls
        self._gfu = ng.GridFunction(self.fes)
        self.relres = None                     # free-DOF relative residual of the last checked solve
        self.n_solves = 0
        self._residual_checked = False         # set by the first solve with a NON-ZERO right-hand side

    def release(self) -> None:
        """Drop the factorization (the object can no longer solve with a direct solver)."""
        self._inv = None

    def _apply_inverse(self, f, gfu) -> None:
        if self.linear_solver in _DIRECT_SOLVERS:
            if self._inv is None:
                raise RuntimeError("ScatteredFieldFEM: the factorization was released; build a new solver.")
            gfu.vec.data = self._inv * f.vec
        elif self.linear_solver == "bddc_cg":
            inv = ng.solvers.CGSolver(mat=self._a.mat, pre=self._pre.mat, tol=self._gmres_rtol,
                                      maxiter=self._gmres_max_iter)
            gfu.vec.data = inv * f.vec
        else:                                   # bddc_gmres (reltol, not tol -- see solve_fem)
            gfu.vec[:] = 0.0
            ng.solvers.GMRes(A=self._a.mat, b=f.vec, pre=self._pre.mat, x=gfu.vec,
                             reltol=self._gmres_rtol, maxsteps=self._gmres_max_iter, printrates=False)

    def solve(self, bg_field, *, new_gridfunction: bool = False) -> FEMField:
        """Solve for the scattered field of one background ``bg_field`` (a 3-component
        CoefficientFunction satisfying the background equation and the Dirichlet walls). Returns an
        FEMField whose ``total`` is the physical field. The GridFunction is REUSED by the next
        solve() unless new_gridfunction=True."""
        gfu = ng.GridFunction(self.fes) if new_gridfunction else self._gfu
        f = ng.LinearForm(self.fes)
        f += (self._contrast * (bg_field * self._v)) * self._dx_src
        with ng.TaskManager():
            f.Assemble()
            self._apply_inverse(f, gfu)
            # a zero right-hand side (a class the background does not project on) passes any residual
            # test trivially, so the factorization stays unchecked until a real one comes
            nonzero = float(np.linalg.norm(f.vec.FV().NumPy())) > 0.0
            first = nonzero and not self._residual_checked
            if first or self.check_every_solve or self.linear_solver not in _DIRECT_SOLVERS:
                relres = _free_dof_relres(self._a, f, gfu, self.fes)
                if self.linear_solver in _DIRECT_SOLVERS:
                    if self.linear_solver != "umfpack" and not relres <= _SPARSECHOLESKY_RELRES_MAX:
                        if self.linear_solver == "sparsecholesky" and self._explicit_sparsecholesky:
                            raise RuntimeError(
                                "ScatteredFieldFEM: linear_solver='sparsecholesky' relative residual "
                                "{:.2e} > {:.0e} -- the factorization is not accurate for this matrix; "
                                "use 'umfpack' or 'pardiso'.".format(relres, _SPARSECHOLESKY_RELRES_MAX))
                        _advise_once(
                            "direct_residual_" + self.linear_solver,
                            "ScatteredFieldFEM: the '{}' factorization left relative residual {:.2e} > "
                            "{:.0e}; re-solving with 'umfpack'. [reported once per process]".format(
                                self.linear_solver, relres, _SPARSECHOLESKY_RELRES_MAX))
                        self.linear_solver = "umfpack"
                        self._inv = self._a.mat.Inverse(freedofs=self.fes.FreeDofs(), inverse="umfpack")
                        gfu.vec.data = self._inv * f.vec
                        relres = _free_dof_relres(self._a, f, gfu, self.fes)
                elif not relres <= 1e-3:
                    warnings.warn(
                        "ScatteredFieldFEM: iterative solver '{}' did not converge (relative residual "
                        "{:.2e} > 1e-3 after {} steps); the field is unreliable. Use a direct "
                        "linear_solver or raise gmres_max_iter.".format(
                            self.linear_solver, relres, self._gmres_max_iter),
                        UnreliableResultWarning, stacklevel=2)
                self.relres = float(relres)
                self._residual_checked = self._residual_checked or nonzero
        self.n_solves += 1
        return FEMField(mesh=self.mesh, fes=self.fes, gfu=gfu, bg_field=bg_field, order=self.max_order,
                        lambda_m=self.lambda_m, k0_per_nm=self.k0)


def _refuse_grazing_port(kz, k0, region, n_med, kx, ky):
    """RAISE if a port's 0-order sits at the grazing cutoff, |kz| ~ 0 (audit F-13).

    The port amplitude comes from a two-wave fit onto the basis exp(+i kz z), exp(-i kz z). At
    |kz| ~ 0 BOTH columns collapse to 1, the design matrix is rank-1, and the up/down split lstsq
    returns is arbitrary -- so a_up/a_down (and p_up = |a|^2 Re kz/k0 ...) are numerical noise, not
    a small number. This is the sourced mirror of solve_fem's substrate grazing refusal. A DEEPLY
    evanescent 0-order keeps |kz| LARGE (purely imaginary) and is NOT caught here: there the two
    columns are a decaying and a growing exponential, well separated, and p_up ~ 0 is correct."""
    if abs(kz) <= 1e-6 * k0:
        raise NotImplementedError(
            "solve_fem_sourced: the {} 0-order is at the grazing cutoff (|kz| = {:.3e} nm^-1 ~ 0): "
            "the two-wave port fit basis exp(+-i kz z) degenerates to a rank-1 DC fit, so the "
            "radiated amplitude/power there is arbitrary. n_med = {:.4g}, |k_par| = {:.4g} nm^-1. "
            "Nudge the source k_par / wavelength off the exact cutoff. (solve_fem refuses the same "
            "geometry on its substrate order.)".format(
                region, abs(kz), complex(n_med), math.hypot(kx, ky)))


def _sourced_port_amp(mesh, total_field, geo: OpticalGeometry, kz, proj, kx, ky, region, sgn, *,
                      fe_order=None):
    """0-order outgoing amplitude in a super/substrate buffer: 2-wave fit of the (proj-projected,
    demodulated) TOTAL field to sgn*outgoing exp(sgn i kz z) + residual. sgn=+1 up (superstrate),
    -1 down (substrate). Reuses solve_fem's exact _cell_average (fe_order = the FE degree)."""
    z0, z1 = geo.z_intervals_nm[region]
    pad = max(50.0, 0.1 * (z1 - z0))
    zlo, zhi = z0 + pad, z1 - pad
    if zhi <= zlo:
        zlo, zhi = z0 + 0.2 * (z1 - z0), z0 + 0.8 * (z1 - z0)
    zr = np.linspace(zlo, zhi, 7)
    Es = _cell_average(mesh, total_field, zr, geo.period_x_nm, geo.period_y_nm, proj, kx, ky,
                        kz_med=kz, fe_order=fe_order)
    M = np.column_stack([np.exp(1j * sgn * kz * zr), np.exp(-1j * sgn * kz * zr)])
    coeffs = _lstsq_2wave(M, Es, where="{} radiated".format(region))
    return complex(coeffs[0])


def _probe_grid_sizes(Px, Py, kx, ky, kz_med, standoff_nm=None,
                      decay_nepers=_ALIAS_DECAY_NEPERS):
    """Per-direction probe-grid sizes so the first aliased Fourier order is DECAYED (not merely
    evanescent) at the probe planes (audit C3-1, tightened by F-10).

    An N-point cell-centred grid aliases orders m = 0 (mod N) into the reported 0-order
    coefficient with weight (-1)^(m/N), so the first surviving alias has in-plane wavevector at
    least `N*2pi/P - |k_lat|` and decay constant kappa = sqrt(that^2 - (n k0)^2). The old rule
    only required kappa > 0: for `P (n k0 + kx)/(2 pi)` just under an integer the margin is ~0.2%,
    kappa ~ 0.06 n k0, and at lambda = 1550 nm the alias survives the 50 nm standoff at
    exp(-0.012) = 0.988 -- essentially UNDAMPED, i.e. the guarantee was vacuous near cutoff
    (audit F-10). The criterion is now a DECAY one: pick the smallest N with

        kappa * standoff >= decay_nepers   <=>   N*2pi/P - |k_lat| >= sqrt((n k0)^2 + (d/s)^2),

    i.e. e^-3 = 5% suppression of the first alias at the NEAREST probe plane by default. n*k0 is
    recovered from the medium dispersion n^2 k0^2 = kz_med^2 + k_par^2; `standoff_nm` is the gap
    between the structure (where the evanescent orders are excited) and the nearest probe plane.
    standoff_nm=None keeps the legacy evanescent-only rule.

    COST. The decay term alone asks for a probe pitch of about (2 pi / decay_nepers) * standoff,
    i.e. ~105 nm at a 50 nm standoff and ~63 nm at 30 nm, INDEPENDENTLY of wavelength -- so N grows
    linearly with the period and the point-evaluation count as N^2. A THIN PAD is what bites, since
    the transmission-side standoff is the 10 % substrate_buffer pad: at the DEFAULT
    substrate_buffer = 100 nm (pad = 10 nm) a 1000 nm cell asks for (48, 48) instead of (6, 6) --
    64x the point evaluations and ~+40 % wall on a shipped solve.

    N IS THEREFORE CAPPED AT `max(_PROBE_GRID_MAX, N_evanescent)`, with a warning (audit F-10
    residual). The cap bounds the DECAY refinement only -- it is floored at the evanescent-only size
    the C3-1 rule asks for, so a supercell that legitimately needs many points because it has many
    PROPAGATING orders is never capped below that (capping there would silently re-open C3-1), and
    the `standoff_nm=None` legacy path is untouched by the cap entirely. The claim
    that "sub-wavelength cells stay at the legacy 6x6" is FALSE as stated -- it holds for a 400 nm
    cell at a 50 nm standoff (byte-identical), but 163 of 576 sub-wavelength (period < lambda/n)
    configurations at that standoff already exceed 6, up to N = 11 at lambda = 1064 nm -- so the
    floor cannot be relied on for cost. Above the cap the criterion is not met and the FIRST alias
    is suppressed by less than e^-3 at the nearest probe plane; the fix is to THICKEN the buffer
    (the standoff enters as ~1/standoff, so 10 nm -> 90 nm takes N from 48 back to 6) rather than to
    pay N^2 point evaluations for a geometry whose probes are too close to the structure anyway.
    Pass `decay_nepers=0` (or `standoff_nm=None`) to opt out of the decay criterion entirely.

    ALIAS SUPPRESSION AT THE CAP: with N capped, the residual alias amplitude is
    exp(-kappa*standoff) with kappa from the CAPPED N -- the caller should treat R/T as
    alias-contaminated at the level the warning quotes."""
    nk0_ev = float(np.hypot(abs(complex(kz_med)), float(np.hypot(kx, ky))))
    decay_on = (standoff_nm is not None and float(standoff_nm) > 0.0 and decay_nepers > 0.0)
    # required lateral wavevector: sqrt((n k0)^2 + kappa_min^2), kappa_min = nepers / standoff
    nk0 = (float(np.hypot(nk0_ev, float(decay_nepers) / float(standoff_nm))) if decay_on else nk0_ev)
    nx_g = max(6, int(np.floor(Px * (nk0 + abs(float(kx))) / (2.0 * np.pi))) + 1)
    ny_g = max(6, int(np.floor(Py * (nk0 + abs(float(ky))) / (2.0 * np.pi))) + 1)
    # The cap bounds the F-10 DECAY refinement only. The C3-1 requirement -- make the first alias
    # EVANESCENT -- is never weakened: a supercell with many propagating orders legitimately needs a
    # large N, and capping that would silently re-open C3-1 (a propagating order aliased into the
    # 0-order coefficient at full weight). So the cap is floored at the evanescent-only size, and the
    # legacy standoff_nm=None path is untouched.
    nx_ev = max(6, int(np.floor(Px * (nk0_ev + abs(float(kx))) / (2.0 * np.pi))) + 1)
    ny_ev = max(6, int(np.floor(Py * (nk0_ev + abs(float(ky))) / (2.0 * np.pi))) + 1)
    cap_x = max(_PROBE_GRID_MAX, nx_ev)
    cap_y = max(_PROBE_GRID_MAX, ny_ev)
    if decay_on and (nx_g > cap_x or ny_g > cap_y):
        warnings.warn(
            "_probe_grid_sizes: the e^-{:.0f} alias-decay criterion asks for a ({}, {}) probe grid "
            "at a {:.3g} nm standoff, above the {}x{} cap -- capping it, so the first aliased order "
            "is NOT suppressed to {:.1%} at the nearest probe plane and R/T carry that alias. This "
            "is the THIN-PAD regime: the requirement grows as ~1/standoff (and the point-evaluation "
            "count as N^2, e.g. 64x and ~+40 % wall for a 1000 nm cell at the default 10 nm "
            "transmission pad). THICKEN the buffer instead -- Mesh3DSpec(substrate_buffer_m=...) / "
            "superstrate_buffer_m -- which fixes the physics rather than paying for it (a 90 nm pad "
            "takes that same cell back to 6x6). audit F-10.".format(
                float(decay_nepers), nx_g, ny_g, float(standoff_nm or 0.0),
                cap_x, cap_y, float(np.exp(-float(decay_nepers)))),
            FEMDiagnosticWarning, stacklevel=3)
        nx_g = min(nx_g, cap_x)
        ny_g = min(ny_g, cap_y)
    return nx_g, ny_g


def _cell_average(mesh, field, z_probes, Px, Py, proj, kx, ky, kz_med=None, standoff_nm=None, *,
                  fe_order=None):
    """EXACT transverse (x, y) cell average of (proj . field) * exp(-i(kx x + ky y)) on each plane
    z = z_probes[j], i.e. the 0-order lateral Fourier coefficient of the field there.

    Each plane is intersected with the mesh: every element it cuts contributes its plane section (a
    triangle or a quadrilateral for a tetrahedron), and the section is integrated with a Gauss rule
    of the triangle whose degree covers the element's polynomial field times the Bloch demodulation
    factor (see _plane_cell_mean). The result is therefore exact to quadrature order for the
    piecewise-polynomial FE field -- including its element-scale non-smoothness (the normal
    component jumps across element faces, the gradient everywhere) -- and orthogonal to every
    non-zero lateral Fourier order of the cell, evanescent or propagating.

    WHY (replaces the N x N point-sample mean, 2026-11): the plain mean of the field on an N x N
    cell-centred point grid -- N from _probe_grid_sizes, 6 to 12 in practice -- was sized against
    aliasing of the PHYSICAL Bloch orders only; the element-scale content of the FE field aliases
    straight into the 0-order coefficient. Measured: 1e-4 to 4.5e-3 in r on coarse cells, a
    per-mesh, per-polarisation complex offset, converging NON-monotonically in N (N12 6.9e-4,
    N24 1.2e-5, N32 3.5e-4, N48 4e-5 on one cell). The point-sample mean is kept as
    `_cell_average_sampled` (reference / regression use only).

    `proj` is a length-3 weight vector projecting the vector field onto the polarization of interest.
    `fe_order` is the polynomial degree of the field; None reads it from a GridFunction's space and
    otherwise assumes a generous `_PLANE_FIELD_ORDER_DEFAULT` (a CoefficientFunction sum such as
    E_bg + gfu carries no order -- pass it when known, it only sets the quadrature degree).
    Px, Py, kz_med and standoff_nm are kept for signature compatibility: kz_med and standoff_nm
    sized the old probe grid and are now unused; Px * Py is the cell area the section must tile
    (a plane whose section does not cover the cell raises -- a geometry/units contract break, as
    does a plane that misses the mesh altogether)."""
    sec = _plane_sections(mesh)
    p_field = _field_poly_order(field, fe_order)
    dev0 = sec.max_dev
    out = []
    for zv in z_probes:
        out.append(_plane_cell_mean(sec, mesh, field, float(zv), proj, float(kx), float(ky),
                                    p_field, float(Px) * float(Py)))
    if sec.max_dev > _PLANE_NONAFFINE_GEOM_TOL and sec.max_dev > dev0:
        warnings.warn(
            "_cell_average: a probe plane cuts strongly curved / non-affine elements whose geometry the "
            "section quadrature follows only to {:.1e} of the element size (tolerance {:.0e}, at {} "
            "refinement levels); the 0-order coefficient is then second-order accurate rather than "
            "exact. Keep the cladding buffer's probe band clear of curved elements (a thicker buffer, "
            "or no curving / hp refinement reaching into it).".format(
                sec.max_dev, _PLANE_NONAFFINE_GEOM_TOL, _PLANE_NONAFFINE_MAX_LEVELS),
            FEMDiagnosticWarning, stacklevel=2)
    return np.array(out, dtype=complex)


# ---- exact plane sections of the FE mesh (the quadrature behind _cell_average) --------------------
# Degree assumed for a field whose order cannot be read (a CoefficientFunction such as E_bg + gfu):
# generous on purpose -- it only raises the quadrature degree (cost), never lowers accuracy.
_PLANE_FIELD_ORDER_DEFAULT = 6
# Taylor-remainder bound for the Bloch demodulation factor across one section triangle: the rule
# degree is raised until (|k_par| h)^(m+1) / (m+1)! <= this, so exp(-i k_par . r) is integrated as
# exactly as the polynomial field it multiplies.
_PLANE_DEMOD_TAYLOR_TOL = 1e-15
_PLANE_RULE_MAX_ORDER = 30
_PLANE_POINTS_PER_BATCH = 200_000          # quadrature points evaluated per batch (memory bound only)
# Non-affine elements (curved, or the bilinear prisms / hexes / pyramids of an hp refinement) are cut
# through a piecewise-affine image of their reference element: each is split into reference
# tetrahedra and red-refined (8 children per level), from _PLANE_NONAFFINE_LEVELS up to
# _PLANE_NONAFFINE_MAX_LEVELS, until that image follows the element map to _PLANE_NONAFFINE_GEOM_TOL
# of the element size; the field is still evaluated in the owning element at the interpolated
# reference coordinates. Exact for affine elements (all of a layered builder's), second order in
# the sub-tetrahedron size otherwise; a band that still carries a larger deviation WARNS.
_PLANE_NONAFFINE_LEVELS = 1
_PLANE_NONAFFINE_MAX_LEVELS = 3
_PLANE_NONAFFINE_GEOM_TOL = 1e-3
_TRIG_RULES = {}
# NGSolve reference-element vertices, in the element's (= netgen's) vertex order
_REF_VERTICES = {
    4: ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)),                                     # TET
    5: ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1)),                          # PYRAMID
    6: ((1, 0, 0), (0, 1, 0), (0, 0, 0), (1, 0, 1), (0, 1, 1), (0, 0, 1)),               # PRISM
    8: ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),   # HEX
}
# faces of each type (local vertex numbers): triangles and quadrilaterals, the latter in cyclic order
_REF_FACES = {
    4: ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)),
    5: ((0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
    6: ((0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
    8: ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
}
_STD_TET_REF = np.array(_REF_VERTICES[4], dtype=float)


def _trig_rule(q):
    """(points (n, 2), weights (n,)) of NGSolve's Gauss rule of degree q on the unit triangle."""
    r = _TRIG_RULES.get(q)
    if r is None:
        ir = ng.IntegrationRule(ng.TRIG, int(q))
        r = (np.array([p[:2] for p in ir.points], dtype=float),
             np.array(list(ir.weights), dtype=float))
        _TRIG_RULES[q] = r
    return r


def _field_poly_order(field, fe_order=None) -> int:
    if fe_order is not None:
        return max(int(fe_order), 1)
    o = getattr(getattr(field, "space", None), "globalorder", None)
    if o is not None:
        return max(int(o), 1)
    return _PLANE_FIELD_ORDER_DEFAULT


def _ref_tets(nv, levels):
    """Reference sub-tetrahedra (k, 4, 3) of an element type: the element split into tetrahedra --
    a curved TET is itself; any other type is coned from its centroid over its faces, a
    quadrilateral face being split into 4 triangles about its centre (no diagonal choice, so two
    elements sharing that face always split it alike) -- then red-refined `levels` times."""
    rv = np.array(_REF_VERTICES[nv], dtype=float)
    if nv == 4:
        tets = [rv]
    else:
        c = rv.mean(axis=0)
        tets = []
        for f in _REF_FACES[nv]:
            fv = rv[list(f)]
            if len(f) == 3:
                tets.append(np.array([fv[0], fv[1], fv[2], c]))
            else:
                fc = fv.mean(axis=0)
                for i in range(4):
                    tets.append(np.array([fv[i], fv[(i + 1) % 4], fc, c]))
    tets = np.array(tets)
    for _ in range(int(levels)):
        v = tets
        m = {(i, j): 0.5 * (v[:, i] + v[:, j]) for i in range(4) for j in range(i + 1, 4)}
        kids = [np.stack([v[:, 0], m[0, 1], m[0, 2], m[0, 3]], 1),
                np.stack([m[0, 1], v[:, 1], m[1, 2], m[1, 3]], 1),
                np.stack([m[0, 2], m[1, 2], v[:, 2], m[2, 3]], 1),
                np.stack([m[0, 3], m[1, 3], m[2, 3], v[:, 3]], 1),
                # the inner octahedron, split about its m02 - m13 diagonal
                np.stack([m[0, 2], m[1, 3], m[0, 1], m[0, 3]], 1),
                np.stack([m[0, 2], m[1, 3], m[0, 3], m[2, 3]], 1),
                np.stack([m[0, 2], m[1, 3], m[2, 3], m[1, 2]], 1),
                np.stack([m[0, 2], m[1, 3], m[1, 2], m[0, 1]], 1)]
        tets = np.concatenate(kids)
    return tets


class _PlaneSections:
    """Straight tetrahedra tiling a 3-D mesh, for exact z-plane sections, each carrying the
    reference coordinates of its vertices in the element that owns it.

    An affine tetrahedron (every element of a layered builder's mesh) is its own straight
    tetrahedron, and a point's barycentric coordinates in it ARE NGSolve's reference coordinates, so
    the field is evaluated through constructed MeshPoints -- no point search -- and the section
    integral is exact to quadrature order. A NON-affine element (curved, or a bilinear prism / hex /
    pyramid of an hp refinement) is replaced, lazily and only when a plane comes near it, by the
    piecewise-affine image of _ref_tets(type, _PLANE_NONAFFINE_LEVELS): the field is still evaluated
    in that element at the interpolated reference coordinates, so it stays smooth across every
    quadrature triangle; only the plane's position inside the element carries the (second-order)
    error of the piecewise-affine geometry. Neighbouring elements split their shared faces alike, so
    the sections still tile the cell exactly."""

    def __init__(self, mesh):
        ngm = mesh.ngmesh
        arr = ngm.Elements3D().NumPy()
        nodes = np.asarray(arr["nodes"], dtype=np.int64) - 1           # -1 marks an unused slot
        nn = (nodes >= 0).sum(axis=1)
        if not np.all(np.isin(nn, tuple(_REF_VERTICES))):
            raise NotImplementedError(
                "_cell_average: element(s) with {} vertices have no plane-section rule".format(
                    sorted(set(int(v) for v in nn[~np.isin(nn, tuple(_REF_VERTICES))]))))
        self.C = np.asarray(ngm.Coordinates(), dtype=float)
        if self.C.ndim != 2 or self.C.shape[1] != 3:
            raise NotImplementedError("_cell_average needs a 3-D mesh")
        self.mesh = mesh
        self.ne = int(mesh.ne)
        self.nodes, self.nn = nodes, nn
        curved = np.asarray(arr["curved"], dtype=bool)
        native = (nn == 4) & ~curved
        self.it = np.nonzero(native)[0]                                  # affine tetrahedra
        zt = self.C[nodes[self.it, :4], 2]
        self.zmin, self.zmax = zt.min(axis=1), zt.max(axis=1)
        self.na = np.nonzero(~native)[0]                                 # the rest, lazily
        if self.na.size:
            zs = np.where(nodes[self.na] >= 0, self.C[np.maximum(nodes[self.na], 0), 2], np.nan)
            lo, hi = np.nanmin(zs, axis=1), np.nanmax(zs, axis=1)
            pad = 0.5 * (hi - lo)                                        # a curved element may bulge
            self.na_lo, self.na_hi = lo - pad, hi + pad
        self._sub = {}                                                   # element -> (phys, ref)
        self._naV = self._naR = self._naO = self._naZmin = self._naZmax = None
        self.max_dev = 0.0               # worst geometric deviation (/ element size) of a built element
        self.level = _PLANE_NONAFFINE_LEVELS
        self._built = []

    def _ensure(self, elems):
        """Build (once) the straight sub-tetrahedra of the given non-affine elements and keep all
        built ones in concatenated arrays, so a plane selects among them without a Python loop.

        ONE refinement level serves every non-affine element of the mesh: two curved neighbours must
        approximate their shared face identically, or the sections would no longer tile the cell
        (the area check in _plane_cell_mean catches exactly that). The level starts at
        _PLANE_NONAFFINE_LEVELS and is raised -- everything built so far is then rebuilt -- until
        every built element's piecewise-affine image follows its map to _PLANE_NONAFFINE_GEOM_TOL of
        its size, or _PLANE_NONAFFINE_MAX_LEVELS is reached."""
        while True:
            new = [int(e) for e in elems if int(e) not in self._sub]
            if not new:
                return
            parts = [(self._subtets(e, self.level), e) for e in new]
            worst = max(p[2] for p, _ in parts)
            if worst > _PLANE_NONAFFINE_GEOM_TOL and self.level < _PLANE_NONAFFINE_MAX_LEVELS:
                self.level += 1                                          # rebuild all at the new level
                self._sub = {}
                self._naV = self._naR = self._naO = self._naZmin = self._naZmax = None
                self.max_dev = 0.0
                elems = np.unique(np.concatenate([np.asarray(elems, dtype=np.int64),
                                                  np.asarray(self._built, dtype=np.int64)]))
                self._built = []
                continue
            self.max_dev = max(self.max_dev, worst)
            self._built.extend(new)
            V = [p[0] for p, _ in parts]
            R = [p[1] for p, _ in parts]
            O = [np.full(p[0].shape[0], e, dtype=np.int64) for p, e in parts]
            if self._naV is not None:
                V.insert(0, self._naV); R.insert(0, self._naR); O.insert(0, self._naO)
            self._naV, self._naR, self._naO = np.concatenate(V), np.concatenate(R), np.concatenate(O)
            self._naZmin, self._naZmax = self._naV[:, :, 2].min(axis=1), self._naV[:, :, 2].max(axis=1)
            return

    def _subtets(self, e, level):
        """(phys (k, 4, 3), ref (k, 4, 3), dev) of non-affine element e at the given refinement
        level, recorded in self._sub; dev is the largest distance (/ element size) between the element
        map and its piecewise-affine image at a sub-edge midpoint."""
        nv = int(self.nn[e])
        xyz = ng.CF((ng.x, ng.y, ng.z))
        tmpl = self.mesh(self.C[self.nodes[e, :1], 0], self.C[self.nodes[e, :1], 1],
                         self.C[self.nodes[e, :1], 2])

        def phys_of(refpts):
            mp = np.repeat(tmpl, refpts.shape[0])
            mp["x"], mp["y"], mp["z"] = refpts[:, 0], refpts[:, 1], refpts[:, 2]
            mp["nr"] = e
            mp["VorB"] = 0
            return np.asarray(xyz(mp), dtype=float).reshape(refpts.shape)
        # the reference-vertex convention is VERIFIED, not assumed: the element's own vertices
        vref = np.array(_REF_VERTICES[nv], dtype=float)
        verts = self.C[self.nodes[e, :nv]]
        h = max(float(np.ptp(verts, axis=0).max()), 1e-30)
        if not np.allclose(phys_of(vref), verts, rtol=0.0, atol=1e-9 * h):
            raise RuntimeError("_cell_average: reference vertices of element {} (type with {} "
                               "vertices) do not map onto its mesh vertices".format(e, nv))
        if nv == 4:
            # a tetrahedron flagged curved (e.g. by an hp refinement of straight geometry) may still be
            # affine: then it is its own straight tetrahedron and the section stays exact
            # (edge midpoints, face centroids, an off-centre interior point and the centroid)
            bary = np.array([np.eye(4)[i] / 2 + np.eye(4)[j] / 2 for i in range(4) for j in range(i + 1, 4)]
                            + [(np.ones(4) - np.eye(4)[i]) / 3 for i in range(4)]
                            + [np.array([0.1, 0.2, 0.3, 0.4]), np.full(4, 0.25)])
            if np.allclose(phys_of(bary @ vref), bary @ verts, rtol=0.0, atol=1e-10 * h):
                hit = (verts[None, :, :], _STD_TET_REF[None, :, :], 0.0)
                self._sub[e] = hit
                return hit
        ref = _ref_tets(nv, level)
        phys = phys_of(ref.reshape(-1, 3)).reshape(ref.shape)
        edges = [(i, j) for i in range(4) for j in range(i + 1, 4)]
        mid_ref = np.concatenate([0.5 * (ref[:, i] + ref[:, j]) for i, j in edges])
        mid_lin = np.concatenate([0.5 * (phys[:, i] + phys[:, j]) for i, j in edges])
        dev = float(np.max(np.linalg.norm(phys_of(mid_ref) - mid_lin, axis=1))) / h
        hit = (phys, ref, dev)
        self._sub[e] = hit
        return hit

    def section(self, zp):
        """Section triangles of the plane z = zp: xy vertices (n, 3, 2), and for each the owning
        element, the physical vertices (n, 4, 3) and the reference vertices (n, 4, 3) of the straight
        tetrahedron it lies in. A vertex ON the plane counts as above it, so a face lying in the plane
        is counted once (by the tetrahedron below it) and the sections tile the cut exactly."""
        cand = np.nonzero((self.zmin < zp) & (self.zmax >= zp))[0]
        V = [self.C[self.nodes[self.it[cand], :4]]]
        R = [np.broadcast_to(_STD_TET_REF, (cand.size, 4, 3))]
        own = [self.it[cand]]
        if self.na.size:
            self._ensure(self.na[(self.na_lo < zp) & (self.na_hi >= zp)])
            if self._naV is not None:
                sel = np.nonzero((self._naZmin < zp) & (self._naZmax >= zp))[0]
                V.append(self._naV[sel]); R.append(self._naR[sel]); own.append(self._naO[sel])
        V, R, own = np.concatenate(V), np.concatenate(R), np.concatenate(own)
        empty = (np.empty((0, 3, 2)), np.empty(0, dtype=np.int64), np.empty((0, 4, 3)), np.empty((0, 4, 3)))
        if V.shape[0] == 0:
            return empty
        above = V[:, :, 2] >= zp
        na = above.sum(axis=1)
        tris, idx = [], []

        def cut(Vs, rr, i, j):                                           # edge (i, j) at z = zp
            Pa, Pb = Vs[rr, i], Vs[rr, j]
            t = (zp - Pa[:, 2]) / (Pb[:, 2] - Pa[:, 2])
            return Pa[:, :2] + t[:, None] * (Pb[:, :2] - Pa[:, :2])

        others = np.array([[j for j in range(4) if j != i] for i in range(4)])
        for lone_above in (True, False):                                 # 1-3 split -> triangle
            sel = np.nonzero(na == (1 if lone_above else 3))[0]
            if sel.size == 0:
                continue
            Vs = V[sel]
            rr = np.arange(sel.size)
            lone = np.argmax(above[sel] if lone_above else ~above[sel], axis=1)
            oth = others[lone]
            tris.append(np.stack([cut(Vs, rr, lone, oth[:, k]) for k in range(3)], axis=1))
            idx.append(sel)
        sel = np.nonzero(na == 2)[0]                                     # 2-2 split -> quadrilateral
        if sel.size:
            Vs = V[sel]
            rr = np.arange(sel.size)
            ia = np.argsort(~above[sel], axis=1, kind="stable")          # two above, then two below
            a0, a1, b0, b1 = ia[:, 0], ia[:, 1], ia[:, 2], ia[:, 3]
            q0, q1, q2, q3 = (cut(Vs, rr, a0, b0), cut(Vs, rr, a0, b1),
                              cut(Vs, rr, a1, b1), cut(Vs, rr, a1, b0))   # boundary order
            tris.append(np.stack([q0, q1, q2], axis=1)); idx.append(sel)
            tris.append(np.stack([q0, q2, q3], axis=1)); idx.append(sel)
        if not tris:
            return empty
        idx = np.concatenate(idx)
        return np.concatenate(tris), own[idx], V[idx], R[idx]


def _plane_sections(mesh):
    """The _PlaneSections of `mesh`, memoized on the mesh object (rebuilt if its element count
    changed, e.g. after a refinement)."""
    sec = getattr(mesh, "_dynameta_plane_sections", None)
    if sec is None or sec.ne != int(mesh.ne):
        sec = _PlaneSections(mesh)
        try:
            mesh._dynameta_plane_sections = sec
        except (AttributeError, TypeError):
            pass
    return sec


def _plane_cell_mean(sec, mesh, field, zp, proj, kx, ky, p_field, cell_area):
    """Exact mean of (proj . field) exp(-i(kx x + ky y)) over the plane z = zp of the cell."""
    tris, own, Vt_all, Rt_all = sec.section(zp)
    if tris.shape[0] == 0:
        # A whole z-plane outside the mesh is a geometry/units contract break: fail loudly instead
        # of feeding a silent 0+0j into the least-squares R/T fit (audit OPT-7/F6).
        raise RuntimeError(
            "cell-average got no valid field samples at z={:.3f} nm; the probe plane "
            "missed the mesh (check the geometry/units and z-interval bounds).".format(zp))
    v0 = tris[:, 0]
    e1, e2 = tris[:, 1] - v0, tris[:, 2] - v0
    det = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])                # 2 x triangle area
    # rule degree: the field's polynomial degree plus enough to integrate the demodulation factor
    kh = math.hypot(kx, ky) * float(np.max(np.hypot(*np.moveaxis(
        np.concatenate([e1, e2, tris[:, 2] - tris[:, 1]]), -1, 0)))) if (kx or ky) else 0.0
    m, term = 0, kh
    while term > _PLANE_DEMOD_TAYLOR_TOL and m < _PLANE_RULE_MAX_ORDER:
        m += 1
        term *= kh / (m + 1)
    q = min(p_field + m + 1, _PLANE_RULE_MAX_ORDER)
    rp, rw = _trig_rule(q)
    nq = rp.shape[0]
    area = float(np.sum(det) * np.sum(rw))
    if not abs(area - cell_area) <= 1e-6 * cell_area:
        raise RuntimeError(
            "cell-average: the mesh section at z={:.3f} nm covers {:.6g} nm^2, not the cell's "
            "{:.6g} nm^2 -- the plane does not cut a full cell layer (check the geometry/units, the "
            "z-interval bounds and the period passed).".format(zp, area, cell_area))
    p0, p1, p2 = (complex(c) for c in proj)
    tmpl = mesh(v0[:1, 0], v0[:1, 1], np.full(1, zp))                    # a template MeshPoint
    total = 0j
    step = max(1, _PLANE_POINTS_PER_BATCH // nq)                         # bounds the memory per batch
    for b0 in range(0, tris.shape[0], step):
        sl = slice(b0, b0 + step)
        X = (v0[sl, None, :] + rp[None, :, 0, None] * e1[sl, None, :]
             + rp[None, :, 1, None] * e2[sl, None, :])                   # (nb, nq, 2)
        W = (det[sl, None] * rw[None, :]).ravel()
        # barycentric coordinates in the straight tetrahedron, then the reference coordinates in the
        # owning element (for an affine tetrahedron these ARE the first three barycentrics: NGSolve's
        # reference TET has vertices (1,0,0), (0,1,0), (0,0,1), (0,0,0) <-> element vertices 0..3)
        Vt, Rt = Vt_all[sl], Rt_all[sl]
        Am = np.stack([Vt[:, 0] - Vt[:, 3], Vt[:, 1] - Vt[:, 3], Vt[:, 2] - Vt[:, 3]], axis=2)
        rel = np.concatenate([X, np.full(X.shape[:2] + (1,), zp)], axis=2) - Vt[:, None, 3, :]
        lam = np.einsum("bij,bqj->bqi", np.linalg.inv(Am), rel)          # (nb, nq, 3)
        Bm = np.stack([Rt[:, 0] - Rt[:, 3], Rt[:, 1] - Rt[:, 3], Rt[:, 2] - Rt[:, 3]], axis=2)
        xi = (np.einsum("bij,bqj->bqi", Bm, lam) + Rt[:, None, 3, :]).reshape(-1, 3)
        x, y = X[..., 0].ravel(), X[..., 1].ravel()
        mp = np.repeat(tmpl, x.size)
        mp["x"], mp["y"], mp["z"] = xi[:, 0], xi[:, 1], xi[:, 2]
        mp["nr"] = np.repeat(own[sl], nq)
        mp["VorB"] = 0
        E = np.asarray(field(mp))
        if E.ndim != 2 or E.shape[1] < 3:
            raise ValueError("plane field evaluation returned shape {}".format(E.shape))
        v = p0 * E[:, 0] + p1 * E[:, 1] + p2 * E[:, 2]
        if kx or ky:
            v = v * np.exp(-1j * (kx * x + ky * y))
        total += complex(np.sum(W * v))
    return total / area


def _cell_average_sampled(mesh, field, z_probes, Px, Py, proj, kx, ky, kz_med, standoff_nm=None):
    """The PRE-2026-11 point-sample cell average (reference / regression use only; no library path
    calls it). Transverse (x,y) cell-average of (proj . field), demodulated by exp(-i(kx x+ky y)),
    at each z. `proj` is a length-3 weight vector projecting the vector field onto the
    polarization of interest (the s-pol unit vector, or (1,0,0) for tangential Ex). The
    demod removes the transverse Bloch phase; on the N x N cell-centred grid the average
    equals the 0-order Fourier coefficient PLUS aliases of orders m = 0 (mod N) (audit
    C3-1: NOT exact orthogonality, as previously claimed -- a propagating substrate
    order-6 amplitude at 30% of r0 corrupted the fit silently at the old fixed 6x6).
    kz_med (the fitted wave's medium z-wavevector) sizes the grid so every aliased order is
    evanescent at the probe planes. It is REQUIRED (audit F-17, 2026-11-02): kz_med=None used to
    select the legacy fixed 6x6 grid -- the C3-1 aliasing defect -- but no caller passed None any
    more (all five pass it), so that branch was unreachable and only waited to be re-entered by a
    future caller that forgot the argument.
    standoff_nm (audit F-10) is the gap from the structure to the NEAREST probe plane; passing it
    upgrades that sizing from "evanescent" to "decayed by e^-3 at the probe" (see
    _probe_grid_sizes -- near cutoff the two are not remotely the same guarantee).

    SUPERSEDED (2026-11) by the exact plane-section quadrature of `_cell_average`: the sizing above
    accounts for the PHYSICAL Bloch orders only, and the element-scale content of the FE field
    aliases into the N-point mean (1e-4 to 4.5e-3 in r measured on coarse cells; see _cell_average).
    Pass N >= 48 (by monkeypatching _probe_grid_sizes) for a dense-sampling reference."""
    # cell-centred probe grid: offset off the x=0 / y=0 periodic-boundary lines (where
    # quasi-periodic point evaluation can fail) by half a step (audit OPT-7).
    nx_g, ny_g = _probe_grid_sizes(Px, Py, kx, ky, kz_med, standoff_nm=standoff_nm)
    xs = (np.arange(nx_g) + 0.5) * (Px / nx_g)
    ys = (np.arange(ny_g) + 0.5) * (Py / ny_g)
    p0, p1, p2 = proj
    # audit S6-17 (wave-7, 2026-11-02): the probe grid is located and evaluated in ONE batched
    # NGSolve call per z-plane (mesh(x_arr, y_arr, z_arr) -> a MeshPoint array; field(points) ->
    # (n, 3)) instead of n_x * n_y Python-level mesh(x, y, z) + field() round trips. A point outside
    # the mesh comes back with element nr == -1 and is dropped, exactly as the per-point
    # try/except dropped it. BIT-IDENTICAL to the old loop (np.array_equal on every probe vector,
    # gfu and E_bg + gfu fields, real and complex proj, zero and non-zero kx/ky, 6x6 and 24x24
    # grids): the projection and the Bloch demodulation are written as explicit REAL arithmetic
    # with the same operand order as the scalar complex products they replace (Python's complex
    # multiply, then numpy's scalar complex multiply), because numpy's VECTOR complex multiply is
    # not bitwise equal to its scalar one (measured 1.7e-16 relative). Measured on the
    # tests/test_fem_speed.py-class cell: 3.1-4.3x per call (24x24: 67 -> 16 ms per 7-plane band).
    # Any batch failure falls back to the old point-by-point loop for that plane.
    XX, YY = np.meshgrid(xs, ys, indexing="ij")              # x outer, y inner == the old loop order
    xf, yf = XX.ravel(), YY.ravel()
    ph = np.exp(-1j * (kx * xf + ky * yf))                   # == the per-point scalar np.exp (bitwise)
    out = []
    for zv in z_probes:
        try:
            vals = _cell_plane_batched(mesh, field, xf, yf, float(zv), (p0, p1, p2), ph)
        except Exception:                                    # noqa: BLE001 -- per-point fallback
            vals = []
            for xv in xs:
                for yv in ys:
                    try:
                        E = field(mesh(float(xv), float(yv), float(zv)))
                        proj_val = p0 * complex(E[0]) + p1 * complex(E[1]) + p2 * complex(E[2])
                        vals.append(proj_val * np.exp(-1j * (kx * xv + ky * yv)))
                    except Exception:
                        pass
        if len(vals) == 0:
            # A whole z-plane with zero valid samples means the probe points all fell
            # outside the mesh (a geometry/units contract break) -- fail loudly instead
            # of feeding a silent 0+0j into the least-squares R/T fit (audit OPT-7/F6).
            raise RuntimeError(
                "cell-average got no valid field samples at z={:.3f} nm; the probe grid "
                "missed the mesh (check the geometry/units and z-interval bounds).".format(
                    float(zv)))
        out.append(complex(np.mean(vals)))
    return np.array(out)


def _cell_plane_batched(mesh, field, xf, yf, zv, proj, ph):
    """One z-plane of _cell_average, batched (audit S6-17): returns the complex samples
    (proj . E) * ph over the probe points that lie inside the mesh, in the old loop's order.

    The arithmetic reproduces the scalar code bit-for-bit: a proj weight that is a Python/numpy
    COMPLEX multiplies as (pr*er - pi*ei, pr*ei + pi*er) (Python's complex product); a REAL weight
    as (p*er, p*ei) (equal to the complex form with a zero imaginary part up to the sign of a
    zero); the three terms are summed left to right; the demodulation is numpy's scalar complex
    product (sr*cr - si*ci, sr*ci + si*cr). Each step is a separate float ufunc, so nothing is
    FMA-contracted the way numpy's vector complex multiply is."""
    pts = mesh(xf, yf, np.full(xf.size, zv))
    ok = pts["nr"] >= 0                                       # outside the mesh -> nr == -1
    if not np.any(ok):
        return np.empty(0, dtype=complex)
    E = np.asarray(field(pts[ok]))
    if E.ndim != 2 or E.shape[1] < 3:
        raise ValueError("batched field evaluation returned shape {}".format(E.shape))
    sr = si = None
    for p, Ek in zip(proj, (E[:, 0], E[:, 1], E[:, 2])):
        er, ei = Ek.real, Ek.imag
        if isinstance(p, complex):
            tr = p.real * er - p.imag * ei
            ti = p.real * ei + p.imag * er
        else:
            tr = p * er
            ti = p * ei
        if sr is None:
            sr, si = tr, ti
        else:
            sr = sr + tr
            si = si + ti
    cr, ci = ph[ok].real, ph[ok].imag
    vals = np.empty(sr.size, dtype=complex)
    vals.real = sr * cr - si * ci
    vals.imag = sr * ci + si * cr
    return vals


def _lstsq_2wave(M, Es, *, where):
    """Two-wave (up/down) least-squares fit M @ c = Es WITH a goodness-of-fit guard. lstsq
    silently returns the best 2-parameter projection even when Es is NOT a clean two-wave field
    (buffer too thin -> undecayed diffraction orders, or PML leak-back), giving a silently-wrong
    0-order coefficient. Flag when the relative residual exceeds _FIT_RELRES_WARN so the resulting
    R/T are not trusted. Returns the fit coefficients.

    audit F-15: inside a solve_fem the residual is APPENDED to that solve's accumulator and the
    warning is emitted ONCE for the whole solve, naming every offending band -- a p-pol solve fits
    four bands (reflection/transmission x up/down) and used to emit up to four near-identical
    warnings for one cause. Outside a solve_fem (direct use) it warns immediately, as before."""
    coeffs, *_ = np.linalg.lstsq(M, Es, rcond=None)
    denom = float(np.linalg.norm(Es))
    if denom > 1e-300:
        relres = float(np.linalg.norm(np.asarray(Es) - M @ coeffs) / denom)
        acc = getattr(_fit_ctx, "acc", None)
        if acc is not None:
            acc.append((where, relres))
        elif relres > _FIT_RELRES_WARN:
            warnings.warn(_fit_warn_text([(where, relres)]), FEMDiagnosticWarning, stacklevel=3)
    return coeffs


def _fit_warn_text(bad) -> str:
    return ("solve_fem two-wave 0-order fit residual above {:.0e} on {}: {} -- the probe band(s) "
            "are not a clean up/down field (super/substrate buffer too thin, undecayed diffraction "
            "orders, or PML leak-back); R/T are unreliable. Thicken the buffer or refine the mesh."
            .format(_FIT_RELRES_WARN,
                    "1 band" if len(bad) == 1 else "{} bands".format(len(bad)),
                    ", ".join("{}={:.2e}".format(w, v) for w, v in bad)))


def _reflection_coeffs(mesh, gfu, kz_s, proj, kx, ky, geo: OpticalGeometry, *, fe_order=None):
    """(c_up, c_down): the up- and down-going 0-order amplitudes of the (proj-projected,
    demodulated) field `gfu` in the superstrate buffer, z = 0 phase reference -- a least-squares
    two-wave fit of its exact cell averages (_cell_average) on 7 planes of the buffer."""
    Px, Py = geo.period_x_nm, geo.period_y_nm
    z_struct_top = geo.z_intervals_nm["superstrate"][0]
    z_air_top = geo.z_intervals_nm["superstrate"][1]
    z_lo = z_struct_top + 50.0
    z_hi = z_air_top - 50.0
    if z_hi <= z_lo:
        z_lo = z_struct_top + 0.2 * (z_air_top - z_struct_top)
        z_hi = z_struct_top + 0.8 * (z_air_top - z_struct_top)
    z_probes = np.linspace(z_lo, z_hi, 7)
    Es = _cell_average(mesh, gfu, z_probes, Px, Py, proj, kx, ky, kz_med=kz_s, fe_order=fe_order)
    # upward (reflected) exp(+i kz_s z) + residual downward exp(-i kz_s z)
    M = np.column_stack([np.exp(+1j * kz_s * z_probes), np.exp(-1j * kz_s * z_probes)])
    coeffs = _lstsq_2wave(M, Es, where="reflection")
    return complex(coeffs[0]), complex(coeffs[1])


def _reflection(mesh, gfu, kz_s, proj, kx, ky, geo: OpticalGeometry, R0=None, *,
                fe_order=None) -> complex:
    """0-order reflection from the SCATTERED field `gfu` in the superstrate buffer.

    R0=None (the legacy contract): the up-going scattered coefficient c_up alone; the caller adds
    the analytic background R0. NOTE that this value is biased by any spurious DOWN-going wave in
    the buffer -- mainly the reflection of the fixed-stretch PML -- because the structure reflects
    that wave too: measured |dr_s| 1.6e-4 / 7.5e-4 / 1.35e-3 / 2.68e-3 at 0 / 30 / 37 / 45 deg with a
    1000 nm PML on a flat stack vs an analytic transfer matrix.

    R0 given: the SELF-NORMALISED total reflection r = (R0 + c_up) / (1 + c_down) -- the total up-going
    amplitude over the total down-going (incident) one, which divides that spurious wave out
    exactly for the 0-order (a laterally uniform PML reflects each order into itself). This is what
    solve_fem reports (the p path, _ppol_extract, always took the same up/down ratio)."""
    c_up, c_dn = _reflection_coeffs(mesh, gfu, kz_s, proj, kx, ky, geo, fe_order=fe_order)
    if R0 is None:
        return c_up
    d_inc = 1.0 + c_dn
    return (complex(R0) + c_up) / d_inc if abs(d_inc) > 1e-30 else complex(R0) + c_up


def _transmission_coeffs(mesh, gfu, kz_sub, proj, kx, ky, geo: OpticalGeometry, *, fe_order=None):
    """(c_down, c_up) of the (proj-projected, demodulated) field `gfu` in the substrate buffer (two-
    wave fit of its exact cell averages on 7 planes), or None if there is no usable buffer."""
    if "substrate" not in geo.z_intervals_nm:
        return None
    Px, Py = geo.period_x_nm, geo.period_y_nm
    z_sub_lo, z_sub_hi = geo.z_intervals_nm["substrate"]
    pad = 0.1 * (z_sub_hi - z_sub_lo)
    z_lo, z_hi = z_sub_lo + pad, z_sub_hi - pad
    if z_hi <= z_lo:
        return None
    z_probes = np.linspace(z_lo, z_hi, 7)
    Es = _cell_average(mesh, gfu, z_probes, Px, Py, proj, kx, ky, kz_med=kz_sub, fe_order=fe_order)
    # downward (transmitted) exp(-i kz_sub z) + any upward residual exp(+i kz_sub z)
    M = np.column_stack([np.exp(-1j * kz_sub * z_probes), np.exp(+1j * kz_sub * z_probes)])
    coeffs = _lstsq_2wave(M, Es, where="transmission")
    return complex(coeffs[0]), complex(coeffs[1])


def _transmission(mesh, gfu, kz_sub, proj, kx, ky, geo: OpticalGeometry, *, fe_order=None):
    """0-order SCATTERED transmission amplitude: the down-going coefficient of the cell-averaged
    scattered field in the substrate buffer. The background transmission T0 is added by the caller
    (solve_fem then divides by the total incident amplitude 1 + c_down of the superstrate fit, see
    _reflection). Returns None if there is no usable substrate buffer."""
    c = _transmission_coeffs(mesh, gfu, kz_sub, proj, kx, ky, geo, fe_order=fe_order)
    return None if c is None else c[0]


def _ppol_extract(mesh, E_tot, kz_s, kz_sub, kx, ky, proj_t, geo: OpticalGeometry, eps_sup, eps_sub,
                  *, fe_order=None):
    """p-pol R/T from the reconstructed TOTAL field (E_bg + scattered), projecting onto the in-plane
    p-pol direction proj_t = (cos phi, sin phi, 0) and 2D-demodulating by exp(-i(kx x + ky y)).
    R = |E_up/E_down|^2 in the superstrate (the eps/kz Poynting factors cancel in the same medium);
    T = |E_down_sub/E_down_super|^2 * Re((eps_sub/eps_sup)(kz_s/kz_sub)) -- the p-pol z-flux Sz ~
    |E_t|^2 eps/kz. proj_t=(1,0,0), ky=0 recovers the phi=0 tangential-Ex extraction. Returns (r,R,t,T).
    fe_order: the polynomial degree of the FE part of E_tot (sets the quadrature degree of the exact
    cell average; None = a generous default, since a CoefficientFunction sum carries no order)."""
    Px, Py = geo.period_x_nm, geo.period_y_nm
    z0, z1 = geo.z_intervals_nm["superstrate"]
    zlo, zhi = z0 + 50.0, z1 - 50.0
    if zhi <= zlo:
        zlo, zhi = z0 + 0.2 * (z1 - z0), z0 + 0.8 * (z1 - z0)
    zr = np.linspace(zlo, zhi, 7)
    Exr = _cell_average(mesh, E_tot, zr, Px, Py, proj_t, kx, ky, kz_med=kz_s,
                         fe_order=fe_order)                 # in-plane p-pol, exact cell average
    Mr = np.column_stack([np.exp(-1j * kz_s * zr), np.exp(+1j * kz_s * zr)])
    cr = _lstsq_2wave(Mr, Exr, where="p-pol reflection")
    a_d, a_u = complex(cr[0]), complex(cr[1])                     # incident-dir, reflected-dir E_t
    r = a_u / a_d if abs(a_d) > 1e-30 else 0j
    R = float(abs(r) ** 2)
    if "substrate" not in geo.z_intervals_nm:
        return r, R, None, None
    zs_lo, zs_hi = geo.z_intervals_nm["substrate"]
    pad = 0.1 * (zs_hi - zs_lo)
    if zs_hi - pad <= zs_lo + pad:
        return r, R, None, None
    zt = np.linspace(zs_lo + pad, zs_hi - pad, 7)
    Ext = _cell_average(mesh, E_tot, zt, Px, Py, proj_t, kx, ky, kz_med=kz_sub,
                         fe_order=fe_order)                                      # exact cell average
    Mt = np.column_stack([np.exp(-1j * kz_sub * zt), np.exp(+1j * kz_sub * zt)])
    ct = _lstsq_2wave(Mt, Ext, where="p-pol transmission")
    t = complex(ct[0]) / a_d if abs(a_d) > 1e-30 else 0j          # transmitted Ex / incident Ex
    factor = (eps_sub / eps_sup) * (kz_s / kz_sub)
    T = float(abs(t) ** 2 * factor.real)
    return r, R, t, T


def _non_pml_regions(mesh, roles=None):
    """Mesh material (= region) names to integrate the absorption over: everything EXCEPT the PML.

    Route on the recorded structural ROLE when the geometry carries one (audit F-7): the builder
    tags each region 'pml' | 'substrate' | ... where it creates it, so a user layer legitimately
    named 'pml_calibration_film' stays in the absorption budget. The 'pml_' NAME prefix is only the
    fallback for a geometry built by other means (a subclass builder, a hand-assembled mesh) -- it
    was the sole rule before, and it silently dropped any user layer wearing that prefix from both
    A_independent and the per-region map while still meshing it."""
    mats = list(dict.fromkeys(mesh.GetMaterials()))
    if roles:
        return [m for m in mats if roles.get(m, "") != "pml"]
    return [m for m in mats if not m.startswith("pml_")]


def _loss_density_cf(eps_cf, E_tot):
    """Absorbed-power density CF ~ Im(E^* . eps . E) -- Im(eps)|E|^2 for a scalar eps. Uses the
    plain vector product a*b (the sum a_i b_i, NO conjugation) with an explicit Conj(E_tot), NOT
    ng.InnerProduct(.,Conj(E_tot)): InnerProduct now conjugates its 2nd argument, and the code only
    worked because NGSolve happens to detect the already-Conj arg and skip the extra conjugate (the
    'c2 is already a Conjugate' notice). a*Conj(E) makes E^* . (.) explicit and version-robust."""
    if tuple(getattr(eps_cf, "dims", ())) == (3, 3):
        # tensor eps: absorbed power density ~ Im(E^* . eps . E) (the scalar Im(eps)|E|^2 analog;
        # reduces to it for eps = eps_scalar * I)
        q = (eps_cf * E_tot) * ng.Conj(E_tot)                 # E^* . eps . E
        return (q - ng.Conj(q)) / 2j
    im_eps = (eps_cf - ng.Conj(eps_cf)) / 2j                  # Im(eps) as a real CF
    return im_eps * (E_tot * ng.Conj(E_tot))                  # Im(eps) |E|^2


def _absorption_diagnostics(mesh, E_tot, eps_cf, k0, theta, Px, Py, n_super=1.0 + 0j, roles=None):
    """(A_independent, {region_name: absorbed fraction}) from ONE region-wise volume integral of
    the loss density over the PHYSICAL (non-PML) domain; (None, None) when there is nothing to
    integrate. A_independent is the independently measured absorbed fraction (audit OPT-2):

        A = k0 * Int_V Im(eps) |E|^2 dV / (Re(n_super) * cos(theta) * cell_area)

    for a unit-amplitude incident plane wave, and the map (driver D2) is the same integral
    restricted to each material region. audit C3-7: the incident power in a dense superstrate is
    ~ n_super cos(theta) area, so the normalization carries Re(n_super) (it used to omit it,
    inflating A -- and the D2 per-region deposition -- by exactly Re(n_super) for a dense
    encapsulant; vacuum incidence, the only supported oblique case, is byte-identical). This is a
    genuine measurement (not 1-R-T): comparing it to the budget closure 1-R-T catches
    energy/numerics errors that the R/T extraction alone cannot. The PML materials are excluded --
    their stretched-coordinate eps would corrupt the integral (and a lossy substrate makes the
    bottom-PML contribution spurious). A region with Im(eps) = 0 contributes exactly 0. NOTE: a
    lossy super/substrate BUFFER (between the structure and its PML) is still integrated, so A is
    a clean measurement only for LOSSLESS cladding media (the validated cases); for a lossy
    cladding treat A as qualitative (audit OS-4).

    audit S6-18 (wave-7, 2026-11-02): solve_fem's default diagnostics used to integrate this
    IDENTICAL integrand twice -- once over the union of the non-PML regions (_absorbed_fraction)
    and again region by region (_per_region_absorption, one Integrate per region): 1 + n_regions
    Integrate calls, two full sweeps of the physical elements. It is now ONE
    Integrate(..., region_wise=True) pass, the per-domain sums aggregated by region NAME (a name
    may label several mesh domains, exactly as mesh.Materials(name) selected them), and
    A_independent := sum(map.values()), so the sum-equals-A_independent additivity contract is
    now EXACT (it held to ~1e-16 before). Accuracy-neutral at the TaskManager's own run-to-run
    level: the old code was already not bitwise reproducible (two identical old runs differ by up
    to 4.4e-16 relative in their outputs), and old -> new moves A_independent and every region
    value by at most ~1e-15 relative (measured -- see the wave-7 row of S6-18 in
    docs/audit/2026-07-17-exhaustive-audit.md)."""
    # Exclude PML regions only (see _non_pml_regions: role-routed, name-prefix fallback -- a
    # physical material like 'pmlayer' is NOT dropped, OS-3). re.escape each surviving name so a
    # regex-metacharacter material name (e.g. 'ito.n+') is matched literally rather than silently
    # missed by mesh.Materials' regex (OS-2).
    non_pml = _non_pml_regions(mesh, roles)
    area = float(Px) * float(Py)
    if not non_pml or area <= 0:
        return None, None
    defon = mesh.Materials("|".join(re.escape(m) for m in non_pml))
    by_domain = ng.Integrate(_loss_density_cf(eps_cf, E_tot), mesh, definedon=defon,
                             region_wise=True)               # one entry per mesh.GetMaterials() slot
    raw = {m: 0.0 for m in non_pml}
    for name, val in zip(mesh.GetMaterials(), by_domain):
        if name in raw:
            raw[name] += complex(val).real
    n_cos = max(complex(n_super).real * math.cos(theta), 1e-12)   # C3-7 incident-power factor
    scale = k0 / (n_cos * area)
    per_region = {m: float(raw[m] * scale) for m in non_pml}
    return float(sum(per_region.values())), per_region


def _absorbed_fraction(mesh, E_tot, eps_cf, k0, theta, Px, Py, n_super=1.0 + 0j, roles=None):
    """A_independent alone -- see :func:`_absorption_diagnostics` (the single implementation)."""
    return _absorption_diagnostics(mesh, E_tot, eps_cf, k0, theta, Px, Py, n_super=n_super,
                                   roles=roles)[0]


def _per_region_absorption(mesh, E_tot, eps_cf, k0, theta, Px, Py, n_super=1.0 + 0j, roles=None):
    """The per-region absorbed-power map alone ({region_name: fraction}; sums to A_independent
    exactly) -- see :func:`_absorption_diagnostics` (the single implementation)."""
    return _absorption_diagnostics(mesh, E_tot, eps_cf, k0, theta, Px, Py, n_super=n_super,
                                   roles=roles)[1]


def _poynting_flux_rt(fes, gfu, E_bg, E_inc, geo: OpticalGeometry):
    """Fit-INDEPENDENT R/T from the time-averaged z-Poynting flux of the reconstructed TOTAL
    field. Sz = 0.5 Re(Ex Hy* - Ey Hx*) with H = curl(E)/(i omega mu0); the omega*mu0 and the
    nm->m curl-scale constants are COMMON to numerator and the incident reference, so they cancel
    in the flux RATIO and we use the bare mesh curl. This is to the up/down least-squares fit what
    _absorbed_fraction is to 1-R-T: a second, independent measurement.

    Why it matters for the off-diagonal / gyrotropic tensor: the transmitted field is elliptical
    (co- AND cross-polarized), and the single-projection _transmission fit measures only the
    co-pol amplitude -- so it can report T > 1 / energy non-closure. The Poynting flux integrates
    the FULL z-power (every component), so R_flux + T_flux closes for a lossless slab regardless of
    polarization mixing. R = 1 - <Sz>_super/<Sz>_inc, T = <Sz>_sub/<Sz>_inc (incident is down-going,
    Sz < 0; the ratios are positive). Returns (R_flux, T_flux); T_flux is None with no substrate."""
    mesh = geo.mesh
    Etot = ng.GridFunction(fes); Etot.Set(E_bg); Etot.vec.data += gfu.vec      # interp(bg) + scattered
    Einc = ng.GridFunction(fes); Einc.Set(E_inc)                               # bare incident reference

    def _sz(E):
        H = ng.curl(E) / 1j                                  # proxy H (omega*mu0, S cancel in the ratio)
        w = E[0] * ng.Conj(H[1]) - E[1] * ng.Conj(H[0])      # Ex Hy* - Ey Hx*
        return 0.25 * (w + ng.Conj(w))                       # 0.5 * Re(w)

    def _avg_sz(E, zlo, zhi):
        mask = ng.IfPos(ng.z - zlo, 1.0, 0.0) * ng.IfPos(zhi - ng.z, 1.0, 0.0)
        num = complex(ng.Integrate(_sz(E) * mask, mesh)).real
        den = complex(ng.Integrate(mask, mesh)).real         # cell_area * (zhi - zlo)
        return num / den if abs(den) > 1e-30 else 0.0

    z0s, z1s = geo.z_intervals_nm["superstrate"]
    zlo_s, zhi_s = z0s + 50.0, z1s - 50.0
    if zhi_s <= zlo_s:
        zlo_s, zhi_s = z0s + 0.2 * (z1s - z0s), z0s + 0.8 * (z1s - z0s)
    ref = _avg_sz(Einc, zlo_s, zhi_s)                        # incident-only reference (super); < 0
    if abs(ref) < 1e-30:
        return None, None
    R_flux = 1.0 - _avg_sz(Etot, zlo_s, zhi_s) / ref
    if "substrate" not in geo.z_intervals_nm:
        return float(R_flux), None
    z0b, z1b = geo.z_intervals_nm["substrate"]
    pad = 0.1 * (z1b - z0b)
    zlo_b, zhi_b = z0b + pad, z1b - pad
    if zhi_b <= zlo_b:
        return float(R_flux), None
    T_flux = _avg_sz(Etot, zlo_b, zhi_b) / ref
    return float(R_flux), float(T_flux)


def make_fem_optical_solver(*, order=None, diagnostics=True, reuse_factorization=True):
    """An `optical_solver` for run_pipeline backed by the FEM, with a SWEEP-AWARE fast path. One
    FEMFactorCache serves every solve: the FESpace is built once per mesh (and per Bloch phase / wall
    set), and with a direct solver (linear_solver='auto' below auto_direct_max_dofs, or an explicit
    umfpack / sparsecholesky / pardiso) each further wavelength or bias is solved by GMRes
    preconditioned with the stored factorization -- accepted only at a direct solve's residual, else
    refactorized (0.12.0; measured 3-20x per extra point, |dr| <= 1e-12). reuse_factorization=False
    keeps only the space reuse and factorizes every point. OPT-IN -- pass
    optical_solver=make_fem_optical_solver() to run_pipeline (whose default FEM path carries its own
    cache per run). `order` overrides design.mesh_3d.fem_order; `diagnostics=False` threads the
    solve_fem diagnostics opt-out (A_independent/per-region/flux R/T skipped on every solve of the
    sweep -- see solve_fem's caveat about the energy-closure warning). The solver's `factor_cache`
    attribute exposes the cache (its stats, or clear() to release the factorization)."""
    from dynameta.optics.eps_assembler import assemble_eps_cf

    cache = FEMFactorCache(precondition=bool(reuse_factorization))

    def _ord(design):
        return int(order) if order is not None else int(design.mesh_3d.fem_order)

    def _solve(design, geo, eps_by_region, lambda_m, n_super, n_sub) -> OpticalResult:
        eps_cf = assemble_eps_cf(geo, eps_by_region)
        return solve_fem(geo, lambda_m, eps_cf, design.optical, order=_ord(design),
                         n_super=n_super, n_sub=n_sub, diagnostics=diagnostics, factor_cache=cache)

    def _solve_sweep(design, geo, assemble_at, lams, n_super, n_sub):
        od = _ord(design)
        out = []
        for lam in lams:
            eps_cf = assemble_eps_cf(geo, assemble_at(lam))
            out.append(solve_fem(geo, lam, eps_cf, design.optical, order=od,
                                 n_super=n_super, n_sub=n_sub, diagnostics=diagnostics,
                                 factor_cache=cache))
        return out

    _solve.solve_sweep = _solve_sweep
    _solve.factor_cache = cache
    return _solve
