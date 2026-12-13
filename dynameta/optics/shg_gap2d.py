"""2-D periodic TM/TE frequency-domain FEM for film-coupled gap cavities, with undepleted-pump SHG
from sheet, metal-surface and bulk chi(2) sources (scalar formulation; mirror half cell).

WHY THIS MODULE EXISTS.  ``optics.shg_fem`` is a 3-D driver that supports exactly one source: a
NORMAL (chi_zzz) Rudnick-Stern sheet on the TOP-MOST metal surface of a layered cell, radiated as an
analytic VACUUM plane wave.  A film-coupled nanopatch ("nanocube on mirror") needs sources that
driver cannot place: a chi(2) SHEET on a dielectric interface buried in a few-nm gap, the metal
surface nonlinearity on BOTH metal faces bounding the gap, and a BULK chi(2) in the spacer -- each
with a general 3x3x3 tensor.  In 2-D (a strip instead of a cube; invariant along y) all of that is a
pair of SCALAR Helmholtz problems that cost a fraction of a second, so gap/thickness/texture sweeps
that are out of reach of the 3-D tier run on a laptop.

PHYSICS (SI, exp(-i omega t), Im eps > 0 = loss -- ``constants.SOLVER_TIME_CONVENTION``).
Geometry is invariant along y and periodic along x; z is the stack normal.

  TM (H = H_y y^):   curl[(1/eps) curl H] - k0^2 H = -i W curl(P/eps)             (W = angular freq.)
       weak form:    int (1/eps) grad H . grad v - k0^2 H v
                         = -i (k0/Z0) int (1/eps) (P/eps0) . (-dv/dz, dv/dx)       (lengths in nm)
       fields:       E_x = -i Z0/(k0 eps) dH/dz ,   E_z = +i Z0/(k0 eps) dH/dx
  TE (E = E_y y^):   -lap E_y - k0^2 eps E_y = k0^2 P_y/eps0
       weak form:    int grad E . grad v - k0^2 eps E v = k0^2 int (P_y/eps0) v

Undepleted two-step:  (1) TM pump solve at omega (the gap plasmon is TM);  (2) the fundamental
E_x, E_z build P_i(2w) = eps0 chi_ijk E_j E_k;  (3) P_x, P_z radiate TM second harmonic through the
H_y problem at 2 omega, P_y (rotated crystals / y-indexed components) radiates TE second harmonic
through the E_y problem at 2 omega;  (4) the upward SH power is read per diffraction order and
polarization on a probe line.  All 27 tensor components contracted with a TM pump are handled.

THE NORMAL-SHEET PROBLEM AND THE BAND.  A NORMAL polarization sheet cannot be sourced through an
H(curl) boundary form (``shg_fem`` documents this at length).  In the scalar H_y form the volume
source is int (1/eps) P . curl v, so a sheet is represented by a thin VOLUME BAND of thickness
``band_m`` carrying P = P_s/band_m, inside the medium the sheet belongs to.  Converged default
``band_m = 0.1 nm`` (MEASURED 2026-12-12 on the Ag/PVP/PAH/TiO2/Au cavity, 3 nm gap: total SH within
~1% of the 0.025 nm value; the worst single component, chi_xxx, within ~7%, because E_x varies by
tens of percent per nm just below the surface -- an intrinsic ambiguity of the sheet model, see
docs/shg_gap2d.md).  A normal sheet radiates as 1/eps_band(2w): WHERE the sheet sits is physics, not
numerics, which is why ``MetalSurfaceSource.placement`` is an explicit argument.

SYMMETRY SECTORS (load-bearing).  The cell is mirror symmetric in x and the pump is at normal
incidence, so only the half cell x in [0, P/2] is meshed.  The TM pump has H_y, E_x EVEN and E_z ODD
in x.  Every source term chi_ijk E_j E_k therefore has a definite x-parity p = (-1)^(number of z among
j,k) (times the parity of chi(x) for laterally textured sheets), and radiates into exactly one sector:

    TM-SH   'E' (H_y even, Neumann walls):   P_x even or P_z odd    -> contains the 0th order
            'O' (H_y odd,  Dirichlet walls): P_x odd  or P_z even   -> NO 0th order (dipole-forbidden
                                                                       at normal emission)
    TE-SH   'E' (E_y even, Neumann):  P_y even;      'O' (E_y odd, Dirichlet):  P_y odd.

A solver that imposes only the pump's symmetry walls at 2 omega silently DROPS the other sector
(e.g. all of chi_zzz and the whole metal chi_perp emission).  Here both sectors are always solved.

CONVENTIONS.
  * Peak complex amplitudes.  P_i(2w) = eps0 chi_ijk E_j E_k with the FULL j,k sum and NO factor 1/2.
    In the Boyd convention (E(t) = E e^{-iwt} + c.c.) the same chi gives one quarter of the SH power.
    For a tabulated d coefficient (d = chi_Boyd / 2) use chi = d; a chi(2) quoted in the
    E e^{-iwt} + c.c. convention -- the usual one for first-principles and textbook values -- is
    twice this library's chi: divide by 2.
  * Sheet chi in m^2/V, bulk chi in m/V.  Lengths in the public API are metres; the mesh is in nm.
  * Crystal rotation ``phi_rad`` rotates the CRYSTAL about +z relative to the lab:
    chi_lab = R R R chi_crystal, R = Rz(phi).
  * Metal surface: P = eps0 [chi_perp E_n^2 n^ + 2 chi_par E_t E_n t^], n^ the OUTWARD metal normal,
    E_n evaluated just INSIDE the metal (E_n,metal = eps_d E_n,d / eps_m, continuity of D).

LIMITS.  Normal incidence only; superstrate is vacuum; mirror-symmetric cell; local response; no
pump depletion; a strip is not a cube (no y confinement).  See docs/shg_gap2d.md.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from dynameta.constants import Z0
from dynameta.lazy_import import LazyModule
# The chi(2) tensor, the spectrum-file loader and photon_energy_eV live in the dimension-neutral optics.chi2
# (shared with the 3-D drivers); re-exported here so every existing import keeps working.
from dynameta.optics.chi2 import Chi2Tensor, load_chi2_spectrum, photon_energy_eV
from dynameta.warning_types import AdvisoryWarning, UnreliableResultWarning

ng = LazyModule("ngsolve")          # first attribute access imports it (see dynameta.lazy_import)

__all__ = ["Chi2Tensor", "load_chi2_spectrum", "GapLayer", "StripSpec", "Gap2DMeshSpec", "GapCavity2D",
           "SheetSource", "MetalSurfaceSource", "BulkSource", "LinearSolution", "SHResult",
           "Chi2Basis", "MetalBasis", "ShgGap2D", "photon_energy_eV"]

S = 1e9                             # nm per metre (the mesh is in nm, like optics.ngsolve_layered)


# =============================================================================================
# declarative geometry
# =============================================================================================
@dataclass(frozen=True)
class GapLayer:
    """One film of the stack (listed bottom -> top, above the substrate).  ``band_top`` /
    ``band_bottom`` carve a source band of thickness ``Gap2DMeshSpec.band_m`` at that face (needed
    for a SheetSource on this layer, or for a metal face that this layer touches)."""
    name:         str
    material:     str
    thickness_m:  float
    band_top:     bool = False
    band_bottom:  bool = False


@dataclass(frozen=True)
class StripSpec:
    """The patch: a rectangle of ``width_m`` x ``height_m`` with rounded corners, centred in the cell
    on top of the last layer, optionally wrapped in a conformal shell (ligand layer)."""
    material:           str
    width_m:            float
    height_m:           float
    corner_radius_m:    float = 0.0
    shell_material:     Optional[str] = None
    shell_thickness_m:  float = 0.0


@dataclass(frozen=True)
class Gap2DMeshSpec:
    """Mesh / truncation controls (defaults MEASURED converged to 4 digits in R, A and every SH
    quantity against order 5 / 0.5 nm gap elements on the 3 nm TiO2 cavity, 2026-12-12)."""
    band_m:              float = 0.1e-9     # sheet-source band thickness (see module docstring)
    h_gap_m:             float = 1.0e-9     # element size in the gap layers under/near the strip
    h_metal_m:           float = 10e-9
    h_air_m:             float = 45e-9
    h_substrate_m:       float = 25e-9
    order:               int = 3
    source_margin_m:     float = 16e-9      # inner (source-carrying) zone = strip + shell + margin
    air_gap_m:           float = 450e-9     # strip top -> pump source line
    air_above_m:         float = 150e-9     # source line -> top PML
    pml_m:               float = 400e-9
    substrate_buffer_m:  float = 150e-9
    substrate_pml_m:     float = 250e-9


@dataclass(frozen=True)
class GapCavity2D:
    """Film-coupled strip cavity: substrate / layers (bottom -> top) / strip (+ shell) / vacuum,
    periodic in x with ``period_m``.  ``materials`` maps a name to anything with
    ``.optical.eps(lambda_m)`` and ``.is_metal`` (``materials.Material``), e.g. a
    ``MaterialRegistry`` or a dict."""
    period_m:   float
    substrate:  str
    layers:     Tuple[GapLayer, ...]
    strip:      StripSpec
    materials:  object
    mesh:       Gap2DMeshSpec = field(default_factory=Gap2DMeshSpec)

    def material(self, name: str):
        m = self.materials
        return m.get(name) if hasattr(m, "get") else m[name]

    def eps(self, name: str, lambda_m: float) -> complex:
        return complex(self.material(name).optical.eps(lambda_m))


# =============================================================================================
# sources
# =============================================================================================
@dataclass(frozen=True)
class SheetSource:
    """Sheet chi(2) (m^2/V) at the ``side`` ('top' | 'bottom') face of dielectric layer ``layer``,
    just inside that layer; driven by the fundamental field in the band itself."""
    layer:    str
    tensor:   Chi2Tensor
    side:     str = "top"
    phi_rad:  float = 0.0
    scale:    complex = 1.0


@dataclass(frozen=True)
class MetalSurfaceSource:
    """Phenomenological metal surface nonlinearity on one face.

    ``face``: 'strip:bottom' | 'strip:top' | 'strip:sides' | 'strip:all' (all includes the rounded
    corners), or 'film:<layer name>' = the TOP face of that metal layer.
    ``placement`` of the radiating sheet (the field is ALWAYS taken inside the metal):
    'dielectric' (in the adjacent dielectric -- what the band literally is), 'vacuum' (Sipe's
    vacuum-gap convention: normal amplitude x eps_d(2w)), 'metal' (just inside the metal: normal
    amplitude x eps_d(2w)/eps_m(2w)).  Only the NORMAL component depends on placement."""
    face:       str
    chi_perp:   complex
    chi_par:    complex = 0.0
    placement:  str = "dielectric"


@dataclass(frozen=True)
class BulkSource:
    """Bulk chi(2) (m/V; for a tabulated d coefficient chi = d, see CONVENTIONS) filling the whole of
    layer ``layer``."""
    layer:    str
    tensor:   Chi2Tensor
    phi_rad:  float = 0.0
    scale:    complex = 1.0


# =============================================================================================
# results
# =============================================================================================
@dataclass
class LinearSolution:
    """Result of one fundamental solve.  ``R0`` is the SPECULAR reflectance; ``A`` the absorptance
    (sum of ``A_by_material``); ``T`` the flux into the substrate; ``R_total = 1 - A - T`` (equals R0
    when only the 0th order propagates).  ``gfu`` is the scalar field (H_y in A/m for TM, E_y in V/m
    for TE); ``amp`` the incident H amplitude (A/m), so E0 = Z0 amp and I0 = Z0 amp^2 / 2."""
    lambda_m:        float
    pol:             str
    amp:             float
    R0:              float
    A:               float
    T:               float
    A_by_material:   Dict[str, float]
    gfu:             object = None

    @property
    def R_total(self) -> float:
        return 1.0 - self.A - self.T

    @property
    def pump_intensity(self) -> float:
        return 0.5 * Z0 * self.amp ** 2


@dataclass
class SHResult:
    """Upward second-harmonic far field of ONE source (or a coherent sum of sources).

    ``orders`` are the diffraction orders m (k_x = m 2 pi / period); ``amps_tm`` the complex H_y
    amplitude (A/m) and ``amps_te`` the complex E_y amplitude (V/m) of each order, phase-referenced to
    z = 0, zero for evanescent orders.  Results ADD coherently (``a + b``) and scale (``c * a``), so
    any tensor / texture / multi-source combination is post-processing."""
    lambda_fund_m:   float
    period_m:        float
    pump_intensity:  float
    orders:          np.ndarray
    amps_tm:         np.ndarray
    amps_te:         np.ndarray

    def _kz_over_k(self) -> np.ndarray:
        s = self.sin_theta()
        return np.sqrt(np.clip(1.0 - s ** 2, 0.0, None))

    def sin_theta(self) -> np.ndarray:
        """sin of the emission angle of each order (|.| > 1: evanescent)."""
        return self.orders * (0.5 * self.lambda_fund_m) / self.period_m

    def theta_deg(self) -> np.ndarray:
        s = self.sin_theta()
        return np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))

    def power_by_order(self, pol: str = "both") -> np.ndarray:
        """Upward SH power per unit cell per metre of y (W/m) in each order."""
        c = self._kz_over_k()
        prop = np.abs(self.sin_theta()) < 1.0
        p_tm = 0.5 * Z0 * np.abs(self.amps_tm) ** 2 * c * self.period_m * prop
        p_te = 0.5 / Z0 * np.abs(self.amps_te) ** 2 * c * self.period_m * prop
        pol = pol.lower()
        if pol == "tm":
            return p_tm
        if pol == "te":
            return p_te
        if pol == "both":
            return p_tm + p_te
        raise ValueError("pol must be 'tm', 'te' or 'both', got {!r}".format(pol))

    def power(self, pol: str = "both", na: Optional[float] = None) -> float:
        """Total upward SH power (W per metre of y per unit cell); ``na`` keeps only the orders with
        |sin theta| <= na (a collection aperture)."""
        p = self.power_by_order(pol)
        if na is not None:
            p = p * (np.abs(self.sin_theta()) <= float(na) + 1e-12)
        return float(np.sum(p))

    def eta(self, pol: str = "both", na: Optional[float] = None) -> float:
        """Normalized efficiency I_SH / I_pump^2 (m^2/W): cell-averaged upward SH intensity over the
        pump intensity squared."""
        return self.power(pol, na) / (self.pump_intensity ** 2 * self.period_m)

    def __add__(self, other: "SHResult") -> "SHResult":
        if not isinstance(other, SHResult):
            return NotImplemented
        if (abs(self.lambda_fund_m - other.lambda_fund_m) > 1e-15 or self.orders.shape != other.orders.shape
                or abs(self.pump_intensity - other.pump_intensity) > 1e-12 * self.pump_intensity):
            raise ValueError("SHResult: can only add results of the same pump solve")
        return SHResult(self.lambda_fund_m, self.period_m, self.pump_intensity, self.orders,
                        self.amps_tm + other.amps_tm, self.amps_te + other.amps_te)

    def __radd__(self, other):
        return self if other == 0 else self.__add__(other)

    def __mul__(self, c) -> "SHResult":
        c = complex(c)
        return SHResult(self.lambda_fund_m, self.period_m, self.pump_intensity, self.orders,
                        self.amps_tm * c, self.amps_te * c)

    __rmul__ = __mul__


_JK = ((0, 0), (2, 2), (0, 2))          # the three distinct pump products of a TM pump: xx, zz, xz


@dataclass
class Chi2Basis:
    """Unit-susceptibility responses of one sheet/bulk location: ``unit[(i, q)]`` is the SHResult of
    chi_i,jk = 1 (SI) for the q-th pump product in (xx, zz, xz).  ``response(T)`` contracts a LAB
    tensor; ``response_segments`` handles a laterally textured sheet (one tensor per +x segment and
    one per mirror -x segment)."""
    unit:      Dict[Tuple[int, int], SHResult]
    seg_even:  List[Dict[Tuple[int, int], SHResult]] = field(default_factory=list)
    seg_odd:   List[Dict[Tuple[int, int], SHResult]] = field(default_factory=list)
    segments:  List[Tuple[float, float]] = field(default_factory=list)

    @staticmethod
    def _contract(T: np.ndarray, unit) -> SHResult:
        T = np.asarray(T, dtype=np.complex128)
        out = 0
        for i in range(3):
            for q, (j, k) in enumerate(_JK):
                w = T[i, j, k] if j == k else T[i, j, k] + T[i, k, j]
                if w != 0:
                    out = out + w * unit[(i, q)]
        if isinstance(out, int):                       # all-zero tensor: an explicit zero result
            any_r = next(iter(unit.values()))
            out = 0.0 * any_r
        return out

    def response(self, tensor_lab: np.ndarray) -> SHResult:
        return self._contract(tensor_lab, self.unit)

    def response_segments(self, tensors_plus: Sequence[np.ndarray],
                          tensors_minus: Sequence[np.ndarray]) -> SHResult:
        if len(tensors_plus) != len(self.segments) or len(tensors_minus) != len(self.segments):
            raise ValueError("response_segments: need one tensor per segment on each side")
        out = 0
        for s in range(len(self.segments)):
            tp = np.asarray(tensors_plus[s], dtype=np.complex128)
            tm = np.asarray(tensors_minus[s], dtype=np.complex128)
            out = out + self._contract(0.5 * (tp + tm), self.seg_even[s]) \
                      + self._contract(0.5 * (tp - tm), self.seg_odd[s])
        return out


@dataclass
class MetalBasis:
    """Unit responses of one metal face: ``perp`` for chi_perp = 1, ``par`` for chi_par = 1 (SI),
    sheet in the adjacent dielectric; ``eps_d_2w`` / ``eps_m_2w`` give the placement factors."""
    perp:      SHResult
    par:       SHResult
    eps_d_2w:  complex
    eps_m_2w:  complex

    def response(self, chi_perp: complex, chi_par: complex = 0.0,
                 placement: str = "dielectric") -> SHResult:
        f = {"dielectric": 1.0, "vacuum": self.eps_d_2w, "metal": self.eps_d_2w / self.eps_m_2w}
        if placement not in f:
            raise ValueError("placement must be 'dielectric', 'vacuum' or 'metal', got {!r}".format(placement))
        return (complex(chi_perp) * f[placement]) * self.perp + complex(chi_par) * self.par


# =============================================================================================
# the solver
# =============================================================================================
class ShgGap2D:
    """Mesh a :class:`GapCavity2D` once, then solve the fundamental and the second harmonic at any
    wavelength.  Typical use::

        sim = ShgGap2D(cavity)
        lam = sim.find_resonance(np.arange(1000e-9, 1500e-9, 10e-9))
        sol = sim.solve_linear(lam)
        res = sim.solve_sh(sol, {"tio2": SheetSource("tio2", tensor), ...})
        res["tio2"].eta(na=0.7)
    """

    def __init__(self, cavity: GapCavity2D):
        self.cavity = cavity
        self._build()
        o = cavity.mesh.order
        self._fes = {"E": ng.H1(self.mesh, order=o, complex=True),
                     "O": ng.H1(self.mesh, order=o, complex=True, dirichlet="side")}
        self._inv_cache: Dict[tuple, object] = {}

    # ------------------------------------------------------------------ geometry
    def _build(self) -> None:
        from netgen.occ import Glue, MoveTo, OCCGeometry, WorkPlane
        c = self.cavity
        ms = c.mesh
        Ph = 0.5 * c.period_m * S
        d = ms.band_m * S
        st = c.strip
        w, h, rc = st.width_m * S, st.height_m * S, st.corner_radius_m * S
        ts = st.shell_thickness_m * S if st.shell_material else 0.0
        if w + 2 * ts >= 2 * Ph:
            raise ValueError("ShgGap2D: the strip (+ shell) does not fit in the period")
        if st.shell_material and ts <= 2 * d:
            raise ValueError("ShgGap2D: shell_thickness_m must exceed 2 band_m")
        if rc > 0.5 * min(w, h):
            raise ValueError("ShgGap2D: corner_radius_m exceeds half the strip size")
        xin = min(0.5 * w + ts + ms.source_margin_m * S, Ph)
        names = [L.name for L in c.layers]
        if len(set(names)) != len(names) or any("__" in n or n in ("strip", "shell", "substrate") for n in names):
            raise ValueError("ShgGap2D: layer names must be unique, without '__', and not "
                             "'strip'/'shell'/'substrate'")

        def rect(x0, z0, x1, z1):
            return MoveTo(x0, z0).Rectangle(x1 - x0, z1 - z0).Face()

        def rrect(x0, z0, ww, hh, r):
            if r <= 0:
                return MoveTo(x0, z0).Rectangle(ww, hh).Face()
            return (WorkPlane().MoveTo(x0 + r, z0).Line(ww - 2 * r).Arc(r, 90).Line(hh - 2 * r).Arc(r, 90)
                    .Line(ww - 2 * r).Arc(r, 90).Line(hh - 2 * r).Arc(r, 90).Close().Face())

        parts = []
        region_material: Dict[str, str] = {}

        def add(shape, name, material, maxh):
            shape.faces.name = name
            shape.faces.maxh = maxh
            parts.append(shape)
            region_material[name] = material

        hg, hm = ms.h_gap_m * S, ms.h_metal_m * S
        zb = -ms.substrate_buffer_m * S
        zbp = zb - ms.substrate_pml_m * S
        add(rect(0, zbp, Ph, zb), "pml_bot", c.substrate, ms.h_substrate_m * S)
        add(rect(0, zb, Ph, 0), "substrate", c.substrate, ms.h_substrate_m * S)
        z = 0.0
        self._layer_z: Dict[str, Tuple[float, float]] = {}
        self._layer_regions: Dict[str, List[str]] = {}
        self._bands: Dict[Tuple[str, str], str] = {}
        for L in c.layers:
            t = L.thickness_m * S
            z0, z1 = z, z + t
            self._layer_z[L.name] = (z0, z1)
            metal = bool(getattr(c.material(L.material), "is_metal", False))
            regs = []
            if metal:
                if L.band_top or L.band_bottom:
                    raise ValueError("ShgGap2D: layer '{}' is a metal; put the band on the adjacent "
                                     "dielectric layer".format(L.name))
                add(rect(0, z0, Ph, z1), L.name, L.material, hm)
                regs.append(L.name)
            else:
                nb = int(L.band_top) + int(L.band_bottom)
                if nb and t <= (nb + 0.5) * d:
                    raise ValueError("ShgGap2D: layer '{}' ({:.3g} nm) is too thin for {} band(s) of "
                                     "{:.3g} nm".format(L.name, t, nb, d))
                za, zc = z0, z1
                if L.band_bottom:
                    add(rect(0, z0, xin, z0 + d), L.name + "__bot", L.material, hg)
                    self._bands[(L.name, "bottom")] = L.name + "__bot"
                    regs.append(L.name + "__bot")
                    za = z0 + d
                if L.band_top:
                    add(rect(0, z1 - d, xin, z1), L.name + "__top", L.material, hg)
                    self._bands[(L.name, "top")] = L.name + "__top"
                    regs.append(L.name + "__top")
                    zc = z1 - d
                add(rect(0, za, xin, zc), L.name + "__mid", L.material, hg)
                regs.append(L.name + "__mid")
                if xin < Ph:
                    add(rect(xin, z0, Ph, z1), L.name + "__out", L.material, 4 * hg + 2.0)
                    regs.append(L.name + "__out")
            self._layer_regions[L.name] = regs
            z = z1
        ztop = z
        zag = ztop + ts                                   # strip bottom face
        zct = zag + 0.5 * h                               # strip centre
        zend = zag + h + ts
        zs = zend + ms.air_gap_m * S
        zt = zs + ms.air_above_m * S
        zpml = zt + ms.pml_m * S
        half = rect(0, zbp - 1, Ph, zpml + 1)
        strip = rrect(-0.5 * w, zag, w, h, rc) * half
        ring_outer = rrect(-0.5 * w - d, zag - d, w + 2 * d, h + 2 * d, rc + d) * half
        if ts > 0:
            shell = rrect(-0.5 * w - ts, ztop, w + 2 * ts, h + 2 * ts, rc + ts if rc > 0 else 0.0) * half
            add(shell - ring_outer, "shell", st.shell_material, 2 * hg)
            add(ring_outer - strip, "strip__band", st.shell_material, hg)
            outer = shell
            band_mat = st.shell_material
        else:
            above = rect(0, ztop, Ph, zpml)
            ring = (ring_outer * above) - strip
            add(ring, "strip__band", "__vacuum__", hg)
            outer = (ring_outer * above)
            band_mat = "__vacuum__"
        add(strip, "strip", st.material, hm)
        add(rect(0, ztop, Ph, zs) - outer, "air1", "__vacuum__", ms.h_air_m * S)
        add(rect(0, zs, Ph, zt), "air2", "__vacuum__", ms.h_air_m * S)
        add(rect(0, zt, Ph, zpml), "pml_top", "__vacuum__", 30.0)
        geo = Glue(parts)
        for e in geo.edges:
            cc = e.center
            if abs(cc.x) < 1e-6 or abs(cc.x - Ph) < 1e-6:
                e.name = "side"
            elif abs(cc.y - zs) < 1e-6:
                e.name = "src"
            else:
                e.name = "int"
        ngmesh = OCCGeometry(geo, dim=2).GenerateMesh(maxh=ms.h_air_m * S, grading=0.25)
        self.mesh = ng.Mesh(ngmesh)
        self.mesh.Curve(ms.order)
        self.mesh.SetPML(ng.pml.HalfSpace((0, zt), (0, 1), alpha=3j), "pml_top")
        self.mesh.SetPML(ng.pml.HalfSpace((0, zb), (0, -1), alpha=2j), "pml_bot")
        self._region_material = region_material
        self._g = dict(Ph=Ph, d=d, w=w, h=h, rc=rc, ts=ts, xin=xin, ztop=ztop, zag=zag, zct=zct,
                       zend=zend, zs=zs, zt=zt, zb=zb, band_mat=band_mat)

    @property
    def n_elements(self) -> int:
        return self.mesh.ne

    @property
    def ndof(self) -> int:
        return self._fes["E"].ndof

    # ------------------------------------------------------------------ material fields
    def _eps_of(self, material: str, lambda_m: float) -> complex:
        return 1.0 + 0j if material == "__vacuum__" else self.cavity.eps(material, lambda_m)

    def _eps_cf(self, lambda_m: float):
        return self.mesh.MaterialCF({r: self._eps_of(m, lambda_m) for r, m in self._region_material.items()},
                                    default=1.0)

    def _inverse(self, lambda_m: float, pol: str, sector: str):
        key = (round(lambda_m * 1e15), pol, sector)
        if key not in self._inv_cache:
            if len(self._inv_cache) >= 6:                 # 4 SH systems + 2 pump systems at most
                self._inv_cache.clear()
            k = 2.0 * math.pi / (lambda_m * S)
            fes = self._fes[sector]
            u, v = fes.TnT()
            a = ng.BilinearForm(fes, symmetric=True)
            eps = self._eps_cf(lambda_m)
            if pol == "tm":
                a += (1.0 / eps) * ng.grad(u) * ng.grad(v) * ng.dx - k * k * u * v * ng.dx
            else:
                a += ng.grad(u) * ng.grad(v) * ng.dx - k * k * eps * u * v * ng.dx
            a.Assemble()
            self._inv_cache[key] = a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky")
        return self._inv_cache[key]

    # ------------------------------------------------------------------ fundamental
    def solve_linear(self, lambda_m: float, *, pol: str = "tm", amp: float = 1.0) -> LinearSolution:
        """Plane-wave solve at normal incidence.  ``pol='tm'``: H along y, E along x (the gap-plasmon
        polarization); ``'te'``: E along y.  ``amp`` is the incident H amplitude (A/m)."""
        pol = pol.lower()
        if pol not in ("tm", "te"):
            raise ValueError("pol must be 'tm' or 'te', got {!r}".format(pol))
        g = self._g
        k = 2.0 * math.pi / (lambda_m * S)
        fes = self._fes["E"]
        v = fes.TestFunction()
        f = ng.LinearForm(fes)
        inc = amp if pol == "tm" else amp * Z0
        f += (-2j * k * inc) * v * ng.ds("src")
        f.Assemble()
        gfu = ng.GridFunction(fes)
        gfu.vec.data = self._inverse(lambda_m, pol, "E") * f.vec
        # absorption per material
        if pol == "tm":
            ex, ez = self._efield(gfu, lambda_m)
            e2 = ng.Norm(ex) ** 2 + ng.Norm(ez) ** 2
        else:
            e2 = ng.Norm(gfu) ** 2
        norm = (Z0 * amp) ** 2 * g["Ph"]
        A_by: Dict[str, float] = {}
        for reg, mat in self._region_material.items():
            if reg.startswith("pml"):
                continue
            im = self._eps_of(mat, lambda_m).imag
            if im <= 0.0:
                continue
            val = ng.Integrate(e2, self.mesh, definedon=self.mesh.Materials(reg),
                               order=2 * self.cavity.mesh.order + 2)
            A_by[mat] = A_by.get(mat, 0.0) + float(k * im * val.real / norm)
        # specular reflectance: two-plane fit of the cell-averaged field below the source line
        nx = 200
        xs = (np.arange(nx) + 0.5) * g["Ph"] / nx
        zA = g["zs"] - 60.0
        zB = zA - lambda_m * S / 5.0
        if zB < g["zend"] + 20.0:
            zB = g["zend"] + 20.0
        hA = np.mean(np.asarray(gfu(self.mesh(xs, np.full(nx, zA)))).ravel())
        hB = np.mean(np.asarray(gfu(self.mesh(xs, np.full(nx, zB)))).ravel())
        M = np.array([[np.exp(-1j * k * zA), np.exp(1j * k * zA)], [np.exp(-1j * k * zB), np.exp(1j * k * zB)]])
        cdn, cup = np.linalg.solve(M, np.array([hA, hB]))
        R0 = float(abs(cup / cdn) ** 2)
        # flux into the substrate
        zq = 0.5 * g["zb"]
        pts = self.mesh(xs, np.full(nx, zq))
        F = np.asarray(gfu(pts)).ravel()
        dF = np.asarray(ng.grad(gfu)[1](pts)).ravel()
        es = self._eps_of(self.cavity.substrate, lambda_m)
        if pol == "tm":
            sz = 0.5 * np.real((-1j * Z0 / k / es) * dF * np.conj(F))
        else:
            sz = -0.5 * np.real(F * np.conj((1j / (k * Z0)) * dF))
        T = float(np.mean(-sz) / (0.5 * Z0 * amp ** 2))
        A_tot = float(sum(A_by.values()))
        if A_tot + max(T, 0.0) > 1.02 or R0 > 1.02:
            # MEASURED 2026-12-12: at a Rayleigh anomaly (lambda = period/m, an order at grazing) the
            # fixed-stretch PML stops absorbing and the cell rings: period 2048 nm at 1028 nm gave
            # A = 3.2, R0 = 1.08.  Say so instead of returning an unphysical number quietly.
            warnings.warn("solve_linear: energy balance violated at {:.5g} nm (A = {:.3g}, T = {:.3g}, R0 = "
                          "{:.3g}) -- most likely a Rayleigh anomaly (lambda ~ period/m: a diffraction "
                          "order at grazing, which the PML cannot absorb). Move the wavelength or the "
                          "period.".format(lambda_m * 1e9, A_tot, T, R0), UnreliableResultWarning, stacklevel=2)
        return LinearSolution(lambda_m=float(lambda_m), pol=pol, amp=float(amp), R0=R0,
                              A=float(sum(A_by.values())), T=T, A_by_material=A_by, gfu=gfu)

    def _efield(self, gfu, lambda_m: float):
        k = 2.0 * math.pi / (lambda_m * S)
        gr = ng.grad(gfu)
        fac = 1j * Z0 / k / self._eps_cf(lambda_m)
        return -fac * gr[1], fac * gr[0]

    def sample_fields(self, sol: LinearSolution, x_m, z_m) -> Dict[str, np.ndarray]:
        """E_x, E_z (TM) or E_y (TE) at points, NORMALIZED to the incident field E0 = Z0 amp.
        x in [0, period/2] (the half cell; the TM pump has E_x even, E_z odd in x); z = 0 is the top
        of the substrate."""
        x = np.atleast_1d(np.asarray(x_m, dtype=float)) * S
        z = np.atleast_1d(np.asarray(z_m, dtype=float)) * S
        pts = self.mesh(x, z)
        e0 = Z0 * sol.amp
        if sol.pol == "tm":
            ex, ez = self._efield(sol.gfu, sol.lambda_m)
            return {"Ex": np.asarray(ex(pts)).ravel() / e0, "Ez": np.asarray(ez(pts)).ravel() / e0}
        return {"Ey": np.asarray(sol.gfu(pts)).ravel() / e0}

    def gap_enhancement(self, sol: LinearSolution, layer: str, *, side: str = "top",
                        depth_m: Optional[float] = None, n: int = 240) -> Dict[str, float]:
        """|E|/E0 statistics across the strip footprint, ``depth_m`` inside ``layer`` from its
        ``side`` face (default: half a band): average, rms and maximum of |E_z| and |E_x|."""
        z0, z1 = self._layer_z[layer]
        dep = 0.5 * self._g["d"] if depth_m is None else depth_m * S
        zz = (z1 - dep) if side == "top" else (z0 + dep)
        xf = (np.arange(n) + 0.5) * (0.5 * self._g["w"]) / n
        f = self.sample_fields(sol, xf / S, np.full(n, zz) / S)
        out = {}
        for key in ("Ez", "Ex"):
            a = np.abs(f[key])
            out[key + "_avg"] = float(a.mean())
            out[key + "_rms"] = float(np.sqrt((a ** 2).mean()))
            out[key + "_max"] = float(a.max())
        return out

    def find_resonance(self, lambdas_m, *, layer: Optional[str] = None, metric: str = "Ez_rms",
                       refine_m: float = 2e-9) -> float:
        """Wavelength of the gap-plasmon resonance: the maximum of ``metric`` (a gap_enhancement key,
        or 'A' for absorptance) over ``lambdas_m``, refined on a ``refine_m`` grid between the
        neighbours of the coarse maximum."""
        lams = np.sort(np.asarray(lambdas_m, dtype=float))
        if layer is None:
            diel = [L.name for L in self.cavity.layers
                    if not getattr(self.cavity.material(L.material), "is_metal", False)]
            if not diel and metric != "A":
                raise ValueError("find_resonance: no dielectric layer; pass metric='A'")
            layer = diel[-1] if diel else None

        def score(lam):
            sol = self.solve_linear(lam)
            return sol.A if metric == "A" else self.gap_enhancement(sol, layer)[metric]

        vals = [score(l) for l in lams]
        i = int(np.argmax(vals))
        if i in (0, len(lams) - 1):
            warnings.warn("find_resonance: the maximum of {!r} is at the edge of the scanned range "
                          "({:.4g} nm) -- widen the scan.".format(metric, lams[i] * 1e9),
                          UnreliableResultWarning, stacklevel=2)
            return float(lams[i])
        fine = np.arange(lams[i - 1] + refine_m, lams[i + 1] - 0.5 * refine_m, refine_m)
        fv = [score(l) for l in fine]
        allv = list(vals) + fv
        alll = list(lams) + list(fine)
        return float(alll[int(np.argmax(allv))])

    # ------------------------------------------------------------------ second harmonic
    def _radiate(self, sol: LinearSolution, terms) -> SHResult:
        """Radiate a list of source terms ``(regions, i, cf, parity)``: P_i/eps0 = cf (V/m, a volume
        density) on the '|'-joined mesh regions, with x-parity ``parity`` (+1 even, -1 odd)."""
        if sol.pol != "tm":
            raise ValueError("SHG sources need a TM pump solution (the gap plasmon is TM)")
        g = self._g
        lam2 = 0.5 * sol.lambda_m
        K = 2.0 * math.pi / (lam2 * S)
        period = self.cavity.period_m * S
        G = 2.0 * math.pi / period
        M = int(math.floor(period / (lam2 * S) - 1e-9))
        orders = np.arange(-M, M + 1)
        amps = {"tm": np.zeros(orders.size, dtype=complex), "te": np.zeros(orders.size, dtype=complex)}
        nx = max(400, 40 * (M + 1))
        xs = (np.arange(nx) + 0.5) * g["Ph"] / nx
        zp = g["zend"] + 200.0
        pts = self.mesh(xs, np.full(nx, zp))
        inveps2 = 1.0 / self._eps_cf(lam2)
        groups: Dict[Tuple[str, str], list] = {}
        for regions, i, cf, parity in terms:
            if i == 1:
                key = ("te", "E" if parity > 0 else "O")
            else:
                even_sector = (i == 0 and parity > 0) or (i == 2 and parity < 0)
                key = ("tm", "E" if even_sector else "O")
            groups.setdefault(key, []).append((regions, i, cf))
        for (pol, sec), tl in groups.items():
            fes = self._fes[sec]
            v = fes.TestFunction()
            gv = ng.grad(v)
            f = ng.LinearForm(fes)
            for regions, i, cf in tl:
                dom = ng.dx(definedon=self.mesh.Materials(regions), bonus_intorder=4)
                if pol == "te":
                    f += (K * K) * cf * v * dom
                elif i == 0:
                    f += (1j * K / Z0) * inveps2 * cf * gv[1] * dom
                else:
                    f += (-1j * K / Z0) * inveps2 * cf * gv[0] * dom
            f.Assemble()
            u = ng.GridFunction(fes)
            u.vec.data = self._inverse(lam2, pol, sec) * f.vec
            F = np.asarray(u(pts)).ravel()
            for q, m in enumerate(orders):
                kz2 = K * K - (m * G) ** 2
                if kz2 <= 0.0:
                    continue
                ph = np.exp(-1j * math.sqrt(kz2) * zp)
                am = abs(int(m))
                if sec == "E":
                    a = np.mean(F) if am == 0 else np.mean(F * np.cos(am * G * xs))   # = a_cos / 2
                    amps[pol][q] += a * ph
                elif am > 0:
                    b = np.mean(F * np.sin(am * G * xs))                              # = a_sin / 2
                    amps[pol][q] += (-1j * b if m > 0 else 1j * b) * ph
        return SHResult(lambda_fund_m=sol.lambda_m, period_m=self.cavity.period_m,
                        pump_intensity=sol.pump_intensity, orders=orders,
                        amps_tm=amps["tm"], amps_te=amps["te"])

    def _band_region(self, layer: str, side: str) -> str:
        if side not in ("top", "bottom"):
            raise ValueError("side must be 'top' or 'bottom', got {!r}".format(side))
        if (layer, side) not in self._bands:
            raise ValueError("no source band at the {} of layer '{}': set GapLayer.band_{}=True (bands: "
                             "{})".format(side, layer, side, sorted(self._bands)))
        return self._bands[(layer, side)]

    def _tensor_basis(self, sol: LinearSolution, regions: str, density: float,
                      segments_m: Optional[Sequence[Tuple[float, float]]] = None) -> Chi2Basis:
        ex, ez = self._efield(sol.gfu, sol.lambda_m)
        prods = (ex * ex, ez * ez, ex * ez)
        par = (+1, +1, -1)

        def unit(mask, flip):
            out = {}
            for i in range(3):
                for q in range(3):
                    cf = density * prods[q] if mask is None else density * mask * prods[q]
                    out[(i, q)] = self._radiate(sol, [(regions, i, cf, par[q] * flip)])
            return out

        basis = Chi2Basis(unit=unit(None, +1))
        if segments_m:
            for (a, b) in segments_m:
                a_nm, b_nm = a * S, b * S
                if a_nm < -1e-9 or b_nm <= a_nm:
                    raise ValueError("segments_m must be (x_lo, x_hi) pairs with 0 <= x_lo < x_hi")
                mask = ng.IfPos(ng.x - a_nm, 1.0, 0.0) * ng.IfPos(b_nm - ng.x, 1.0, 0.0)
                basis.seg_even.append(unit(mask, +1))
                basis.seg_odd.append(unit(mask, -1))
                basis.segments.append((float(a), float(b)))
        return basis

    def sheet_basis(self, sol: LinearSolution, layer: str, side: str = "top", *,
                    segments_m: Optional[Sequence[Tuple[float, float]]] = None) -> Chi2Basis:
        """Unit responses of a sheet at one face of a dielectric layer (9 back-substitutions; any
        tensor, rotation, dispersion or texture is then post-processing).  ``segments_m`` = lateral
        (x_lo, x_hi) intervals on the +x half for per-grain tensors (see Chi2Basis)."""
        return self._tensor_basis(sol, self._band_region(layer, side), 1.0 / self.cavity.mesh.band_m,
                                  segments_m)

    def bulk_basis(self, sol: LinearSolution, layer: str) -> Chi2Basis:
        """Unit responses of a bulk chi(2) (m/V) filling ``layer``."""
        if layer not in self._layer_regions:
            raise ValueError("unknown layer '{}'".format(layer))
        return self._tensor_basis(sol, "|".join(self._layer_regions[layer]), 1.0)

    def metal_basis(self, sol: LinearSolution, face: str) -> MetalBasis:
        """Unit responses of one metal face (see MetalSurfaceSource.face)."""
        g = self._g
        c = self.cavity
        ex, ez = self._efield(sol.gfu, sol.lambda_m)
        lam, lam2 = sol.lambda_m, 0.5 * sol.lambda_m
        dens = 1.0 / c.mesh.band_m
        kind, _, arg = face.partition(":")
        if kind == "film":
            names = [L.name for L in c.layers]
            if arg not in names:
                raise ValueError("metal face '{}': no layer '{}'".format(face, arg))
            q = names.index(arg)
            metal_mat = c.layers[q].material
            if not getattr(c.material(metal_mat), "is_metal", False):
                raise ValueError("metal face '{}': layer '{}' is not a metal".format(face, arg))
            if q + 1 >= len(names):
                raise ValueError("metal face '{}': no layer above the film".format(face))
            region = self._band_region(names[q + 1], "bottom")
            diel_mat = c.layers[q + 1].material
            ratio = self._eps_of(diel_mat, lam) / self._eps_of(metal_mat, lam)
            en = ratio * ez                                   # n^ = +z, t^ = +x
            perp = self._radiate(sol, [(region, 2, dens * en * en, +1)])
            par = self._radiate(sol, [(region, 0, 2.0 * dens * ex * en, -1)])
        elif kind == "strip":
            if arg not in ("bottom", "top", "sides", "all"):
                raise ValueError("metal face '{}': use strip:bottom|top|sides|all".format(face))
            metal_mat = c.strip.material
            diel_mat = g["band_mat"]
            ax, az = 0.5 * g["w"] - g["rc"], 0.5 * g["h"] - g["rc"]
            dz = ng.y - g["zct"]
            adz = ng.IfPos(dz, dz, -dz)
            qx = ng.IfPos(ng.x - ax, ng.x - ax, 0.0)
            qz = ng.IfPos(adz - az, (adz - az) * ng.IfPos(dz, 1.0, -1.0), 0.0)
            nrm = ng.sqrt(qx * qx + qz * qz) + 1e-30
            nx_, nz_ = qx / nrm, qz / nrm
            flat_x = ng.IfPos(ax - ng.x, 1.0, 0.0)
            mask = {"all": 1.0, "bottom": flat_x * ng.IfPos(-dz - az, 1.0, 0.0),
                    "top": flat_x * ng.IfPos(dz - az, 1.0, 0.0),
                    "sides": ng.IfPos(az - adz, 1.0, 0.0)}[arg]
            region = "strip__band"
            if g["ts"] <= 0 and arg in ("bottom", "all"):
                warnings.warn("metal face '{}': without a shell the strip sits directly on the top "
                              "layer, and its BOTTOM face has no band -- that face is omitted (put a "
                              "thin shell or model it as a film face).".format(face),
                              AdvisoryWarning, stacklevel=2)
            ratio = self._eps_of(diel_mat, lam) / self._eps_of(metal_mat, lam)
            en = ratio * (nx_ * ex + nz_ * ez)
            et = nz_ * ex - nx_ * ez                          # t^ = (n_z, -n_x)
            pn = dens * mask * en * en
            pt = 2.0 * dens * mask * et * en
            # P is an x-mirror-EVEN vector field (P_x odd, P_z even) for a symmetric strip
            perp = self._radiate(sol, [(region, 0, pn * nx_, -1), (region, 2, pn * nz_, +1)])
            par = self._radiate(sol, [(region, 0, pt * nz_, -1), (region, 2, -pt * nx_, +1)])
        else:
            raise ValueError("metal face '{}': use 'strip:<part>' or 'film:<layer>'".format(face))
        return MetalBasis(perp=perp, par=par, eps_d_2w=self._eps_of(diel_mat, lam2),
                          eps_m_2w=self._eps_of(metal_mat, lam2))

    def solve_sh(self, sol: LinearSolution, sources: Mapping[str, object]) -> Dict[str, SHResult]:
        """Radiate each named source (SheetSource | MetalSurfaceSource | BulkSource) from the pump
        solution ``sol``; dispersive tensors are evaluated at the pump photon energy.  Returns
        {name: SHResult}; add the results for a coherent total."""
        e_eV = photon_energy_eV(sol.lambda_m)
        out: Dict[str, SHResult] = {}
        cache: Dict[tuple, object] = {}
        for name, src in sources.items():
            if isinstance(src, SheetSource):
                key = ("sheet", src.layer, src.side)
                if key not in cache:
                    cache[key] = self.sheet_basis(sol, src.layer, src.side)
                T = src.tensor.rotated(src.phi_rad).at(e_eV) * complex(src.scale)
                out[name] = cache[key].response(T)
            elif isinstance(src, BulkSource):
                key = ("bulk", src.layer)
                if key not in cache:
                    cache[key] = self.bulk_basis(sol, src.layer)
                T = src.tensor.rotated(src.phi_rad).at(e_eV) * complex(src.scale)
                out[name] = cache[key].response(T)
            elif isinstance(src, MetalSurfaceSource):
                key = ("metal", src.face)
                if key not in cache:
                    cache[key] = self.metal_basis(sol, src.face)
                out[name] = cache[key].response(src.chi_perp, src.chi_par, src.placement)
            else:
                raise TypeError("solve_sh: source '{}' has unsupported type {}".format(name, type(src).__name__))
        return out
