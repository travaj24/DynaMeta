"""Second-harmonic emission of ONE particle on a layered film into every direction, by reciprocity.

WHY THIS MODULE EXISTS.  ``optics.shg_fem`` radiates one scalar surface term of the top-most metal
face of a periodic cell into the specular order; ``optics.shg_gap2d`` handles general chi(2) sources
but for a strip (2-D).  A film-coupled particle ("nanocube on mirror") in 3-D needs: a full chi(2)
tensor on interfaces buried in a few-nm gap, the surface term of every metal face, a bulk tensor in
the spacer, and the emission of a single particle into ALL directions (a far-field pattern, the
power inside a collection aperture).  Solving a radiating problem per source would be one large
solve per tensor element and per surface.  Reciprocity turns it round.

PHYSICS (SI, exp(-i omega t), peak complex amplitudes -- ``constants.SOLVER_TIME_CONVENTION``).
A polarization density P(r) at the second-harmonic frequency (VACUUM wavenumber k2 = 2 pi /
lambda_2w; formulas below for a vacuum superstrate, a superstrate of index n divides the radiant
intensity by n) radiates, into the far-field direction u with polarization e,

    E_far . e  =  (k2^2 / 4 pi eps0) (exp(i k2 r) / r)  Int P(r) . E_rec(r) dV ,

where E_rec is the LINEAR field of the same structure at 2 omega when a UNIT-amplitude plane wave of
polarization e ARRIVES from direction u (Lorentz reciprocity; exact for reciprocal media, including
the film, the particle and their near field).  With the undepleted-pump source

    P_i = eps0 chi_ijk E_j E_k ,      E = E_0 f(r)      (f = pump field per unit incident amplitude)

the radiant intensity of one particle is

    dP/dOmega  =  (k2^4 Z0 / 8 pi^2)  I_pump^2  sum_e | sum_ijk chi_ijk M_ijk(u, e) |^2 ,
    M_ijk(u, e) =  Int f_j f_k E_rec,i dA  (sheet: m^2)   or   dV  (bulk: m^3) ,

with I_pump = |E_0|^2 / (2 Z0) the incident pump intensity.  So ONE set of linear solves at 2 omega
(one per collection direction and polarization) gives the emission of EVERY source: any sheet tensor
on any interface, any metal face, any bulk tensor, any crystal orientation -- the tensors enter only
in the final contraction.  The overlaps M are therefore computed once and stored (``EmissionBasis``).

CONVENTIONS (the library's, see optics.shg_gap2d).
  * P_i(2w) = eps0 chi_ijk E_j E_k with the FULL j, k sum, no factor 1/2, peak amplitudes.  In the
    E e^{-iwt} + c.c. convention the same chi gives a quarter of this power: a chi quoted in that
    convention (textbooks, most first-principles work) is TWICE this library's chi -- divide it by 2.
    For a tabulated d coefficient (d = chi_Boyd / 2) use chi = d.
  * Sheet chi in m^2/V, bulk chi in m/V; first index = second-harmonic polarization; lab axes with
    z the stack normal (up, away from the substrate).
  * A local-normal (metal surface) term is
        P = eps0 [ (chi_perp E_n^2 + chi_perp_tt E_t . E_t) n + 2 chi_par E_n E_t ]
    (the three elements of an isotropic surface: perp-perp-perp, perp-par-par, par-par-perp) with n
    the unit normal pointing OUT of the metal, the pump field E taken just INSIDE the metal and the
    sheet placed just OUTSIDE (it radiates with the reciprocal field of the adjacent dielectric):
    the Sipe prescription, the same placement as shg_fem and shg_gap2d's 'dielectric' option.
  * Polarization of an image direction: amplitudes are given in the s / p basis of each direction
    as optics.layered_field defines it (e_s = z x k_par / |k_par|), also for the mirror images.
  * Directions.  A collection direction is labelled by the polar angle theta from +z and the azimuth
    phi of the in-plane wavevector of the ARRIVING reciprocal wave, k_par = k2 sin(theta)
    (cos phi, sin phi); the light is EMITTED into the opposite in-plane direction,
    u = (-sin theta cos phi, -sin theta sin phi, cos theta).

MIRROR CLASSES (load-bearing for the quarter domain).  For a structure with the mirror planes x = 0
and y = 0, a vector field is classified by its eigenvalues (sx, sy) under
(M_x E)(x, y, z) = (-E_x, E_y, E_z)(-x, y, z) and likewise M_y.  +1: the normal component vanishes
on the wall (NATURAL wall of an H(curl) solve); -1: the tangential components vanish (DIRICHLET
wall).  An oblique plane wave is the sum of its four class projections, each solved on the quarter
domain with its own walls.  If the pump is itself in ONE class (normal incidence, polarized along x
or y), every product f_j f_k is mirror-even up to the component signs, so the source term chi_ijk
f_j f_k belongs to exactly one class,

    (sx, sy)  =  ( (-1)^(number of x among i, j, k) ,  (-1)^(number of y among i, j, k) ) ,

it overlaps only with the reciprocal field of that class, and the full-plane overlap is 4 times the
quarter-plane one.  A local-normal term is in class (+1, +1).  The emission into the mirror image of
a solved direction follows from the same eigenvalues, so one quadrant of azimuths gives the whole
pattern.  A solver that keeps only the pump's walls at 2 omega silently drops three of the four
classes (among them all of chi_zzz and every metal-surface term).

FILM SOURCES AND THE BARE-FILM BACKGROUND (load-bearing).  A source that lives on the laterally
infinite film (a sheet on a film face, a film layer, the substrate's metal face) exists far from the
particle too, where both the pump and the reciprocal field tend to the bare-film plane waves.  That
part is the second harmonic of the bare film: a specular beam, not emission of the particle.  Cutting
the integral at some lateral distance does NOT remove it -- a cut uniform sheet is a small aperture
that radiates into the collection cone with an amplitude growing as the cut area (MEASURED
2026-12-12: for a chi_zxx sheet the cut integral still grew 53 % between 60 and 85 nm on a 60 nm
particle).  The overlaps of film regions are therefore

    M_ijk = Int ( f_j f_k E_rec,i  -  f_bg,j f_bg,k E_rec,bg,i )

with f_bg and E_rec,bg the bare-film fields (optics.layered_field), i.e. the emission DUE TO THE
PARTICLE: its enhancement of the pump, and its scattering of the film's second harmonic into the
far field.  Sources on the particle itself have no bare-film part.

What the lateral extent of a film source then means (MEASURED 2026-12-12 on a 60 nm particle,
shelled half-width 33 nm, cuts at 60 and 85 nm; tests/test_shg_reciprocity.py):
  * elements driven by the NORMAL pump field (zzz, xzz, xxz, the metal chi_perp) are localized under
    the particle: the collected power changes by 0.06 %, 1.4 %, 4 % and 0.02 % between the two cuts.
    (At normal incidence the bare film has no normal field, so nothing is subtracted for them.)
  * elements driven by the in-plane pump field ALONE (xxx, zxx, ...) are not localized.  Without the
    subtraction their power grew x4.2 (xxx) and x1.6 (zxx) between the cuts; with it x1.3 and x0.76.
    The remaining change is real long-range physics -- the surface wave the particle launches at the
    pump frequency beats with the bare-film field over its propagation length (micrometres) -- which
    a domain a few hundred nm wide cannot converge.  For such elements the result is the emission
    of the film within the stated lateral extent; quote that extent with the number.  In a strongly
    enhancing gap the part under the particle dominates and the dependence is weak: check it.

LIMITS.  Undepleted pump; local response; straight-sided meshes (curve_order = 1: the one-sided
field evaluation relies on it); the pump must be in a single mirror class when the
quarter domain is used; emission into the superstrate only; the overlaps are quadratures of the
finite-element fields on interfaces and carry their discretization error (the normal field in a
few-nm gap is the sensitive quantity -- converge the gap mesh, not just the far field).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from dynameta.constants import Z0

__all__ = ["MIRROR_CLASSES", "term_class", "DirectionGrid", "direction_grid", "TensorTerm",
           "NormalTerm", "EmissionBasis", "array_efficiency", "SourceRegion", "sheet_region",
           "layer_region", "metal_surface_region", "particle_stack", "ParticleFieldSolver",
           "gap_column_regions",
           "PumpSamples", "sample_pump", "emission_basis"]

# (sx, sy) eigenvalues under the mirrors x -> -x and y -> -y; -1 = Dirichlet (tangential E = 0) wall
MIRROR_CLASSES: Tuple[Tuple[int, int], ...] = ((-1, 1), (1, 1), (1, -1), (-1, -1))

# number of x (resp. y) indices among (i, j, k): the mirror eigenvalue of the source term chi_ijk
_NX = np.fromfunction(lambda i, j, k: (i == 0).astype(int) + (j == 0) + (k == 0), (3, 3, 3), dtype=int)
_NY = np.fromfunction(lambda i, j, k: (i == 1).astype(int) + (j == 1) + (k == 1), (3, 3, 3), dtype=int)
_SX = np.where(_NX % 2 == 0, 1.0, -1.0)            # (3, 3, 3) eigenvalue under M_x
_SY = np.where(_NY % 2 == 0, 1.0, -1.0)


def term_class(i: int, j: int, k: int) -> Tuple[int, int]:
    """Mirror class (sx, sy) of the source term chi_ijk f_j f_k for a pump in a single mirror class
    (see the module docstring): (-1)^(number of x indices), (-1)^(number of y indices)."""
    return int(_SX[i, j, k]), int(_SY[i, j, k])


# =============================================================================================
# collection directions
# =============================================================================================
@dataclass(frozen=True)
class DirectionGrid:
    """Collection directions and their solid-angle weights.

    theta_rad, phi_rad : (D,) polar angle from +z and azimuth of the ARRIVING wave's in-plane
        wavevector (emission goes to the opposite azimuth, see the module docstring).
    weight_sr : (D,) solid-angle weight of ONE direction.  With ``mirror_images = 4`` the azimuths
        cover one quadrant and each direction stands for itself and its three mirror images (each
        carrying this weight); with ``mirror_images = 1`` the azimuths cover the full circle.
    band : (D,) index of the numerical-aperture band the direction belongs to (-1: a direction
        with zero weight added for reporting only, e.g. the normal).
    na_edges : upper numerical apertures of the bands, increasing; band b covers
        na_edges[b-1] < n sin(theta) <= na_edges[b] (from 0 for b = 0).
    n_medium : refractive index of the collection medium (the superstrate)."""
    theta_rad:     np.ndarray
    phi_rad:       np.ndarray
    weight_sr:     np.ndarray
    band:          np.ndarray
    na_edges:      Tuple[float, ...]
    n_medium:      float = 1.0
    mirror_images: int = 4

    @property
    def size(self) -> int:
        return int(self.theta_rad.size)

    def emission_uv(self) -> np.ndarray:
        """(D, mirror_images, 2) in-plane direction cosines (u_x, u_y) of the EMITTED light for each
        direction and mirror image, images ordered (+x,+y), (-x,+y), (+x,-y), (-x,-y) of the
        arriving wavevector."""
        s = np.sin(self.theta_rad)
        ux, uy = -s * np.cos(self.phi_rad), -s * np.sin(self.phi_rad)
        if self.mirror_images == 1:
            return np.stack([ux, uy], axis=-1)[:, None, :]
        fx = np.array([1.0, -1.0, 1.0, -1.0])
        fy = np.array([1.0, 1.0, -1.0, -1.0])
        return np.stack([ux[:, None] * fx[None, :], uy[:, None] * fy[None, :]], axis=-1)


def direction_grid(na_edges: Sequence[float] = (0.7, 0.9), n_theta: Sequence[int] = (5, 3),
                   n_phi: int = 4, *, n_medium: float = 1.0, quadrant: bool = True,
                   include_normal: bool = True) -> DirectionGrid:
    """Product quadrature over the collection cone, exact in each numerical-aperture band.

    Each band [na_lo, na_hi] gets a Gauss-Legendre rule of ``n_theta[b]`` nodes in u = cos(theta)
    (the solid-angle element is du dphi, so the rule integrates a polynomial in cos(theta) of degree
    2 n - 1 exactly), times ``n_phi`` equally spaced azimuths per quadrant placed at the midpoints
    (never on a mirror plane, where one class projection of the arriving wave vanishes; equal
    spacing integrates azimuthal harmonics up to order 4 n_phi - 1 exactly over the circle).  The
    band edges are the apertures whose collected power is wanted, so sigma2(na) is a plain sum of
    bands, with no interpolation.  ``quadrant=False`` spreads 4 n_phi azimuths over the full circle
    (a structure without the two mirror planes).  Cost downstream: one linear solve per direction,
    polarization and mirror class."""
    edges = tuple(float(x) for x in na_edges)
    if not edges or any(b <= a for a, b in zip((0.0,) + edges[:-1], edges)):
        raise ValueError("direction_grid: na_edges must be positive and strictly increasing, got {!r}".format(na_edges))
    if edges[-1] >= float(n_medium):
        raise ValueError("direction_grid: the largest numerical aperture {:.4g} must be below the "
                         "collection medium's index {:.4g}".format(edges[-1], n_medium))
    if len(n_theta) != len(edges) or any(int(n) < 1 for n in n_theta) or int(n_phi) < 1:
        raise ValueError("direction_grid: need one n_theta >= 1 per band and n_phi >= 1")
    nphi = int(n_phi) if quadrant else 4 * int(n_phi)
    span = (0.5 * math.pi) if quadrant else (2.0 * math.pi)
    phis = (np.arange(nphi) + 0.5) * span / nphi
    th, ph, wt, bd = [], [], [], []
    if include_normal:
        th.append(0.0); ph.append(0.0); wt.append(0.0); bd.append(-1)
    lo = 0.0
    for b, (hi, n) in enumerate(zip(edges, n_theta)):
        u_hi = math.sqrt(1.0 - (lo / n_medium) ** 2)          # cos(theta) at the band's inner edge
        u_lo = math.sqrt(1.0 - (hi / n_medium) ** 2)
        x, w = np.polynomial.legendre.leggauss(int(n))
        u = 0.5 * (u_hi - u_lo) * x + 0.5 * (u_hi + u_lo)
        wu = 0.5 * (u_hi - u_lo) * w
        for uq, wq in zip(u, wu):
            for p in phis:
                th.append(math.acos(uq)); ph.append(float(p)); wt.append(float(wq) * span / nphi); bd.append(b)
        lo = hi
    return DirectionGrid(theta_rad=np.array(th), phi_rad=np.array(ph), weight_sr=np.array(wt),
                         band=np.array(bd, dtype=int), na_edges=edges, n_medium=float(n_medium),
                         mirror_images=4 if quadrant else 1)


# =============================================================================================
# source terms and the overlap basis
# =============================================================================================
@dataclass(frozen=True)
class TensorTerm:
    """A lab-frame chi(2) tensor acting on one source region of an EmissionBasis: a SHEET tensor
    (m^2/V) on a surface region, or a BULK tensor (m/V) on a volume region."""
    region: str
    chi:    np.ndarray

    def __post_init__(self) -> None:
        c = np.asarray(self.chi, dtype=np.complex128)
        if c.shape != (3, 3, 3):
            raise ValueError("TensorTerm: chi must have shape (3, 3, 3) -- evaluate a dispersive "
                             "Chi2Tensor with .at(photon_energy_eV) first")
        object.__setattr__(self, "chi", c)


@dataclass(frozen=True)
class NormalTerm:
    """The local-normal surface term of a metal face (see the module docstring), m^2/V:
    ``chi_perp`` (perp-perp-perp: P_n from E_n^2), ``chi_par`` (par-par-perp: P_t = 2 chi_par E_n E_t)
    and ``chi_perp_tt`` (perp-par-par: P_n from E_t . E_t)."""
    region:      str
    chi_perp:    complex
    chi_par:     complex = 0.0
    chi_perp_tt: complex = 0.0


@dataclass
class EmissionBasis:
    """Overlap integrals of the pump field with the reciprocal fields, for every collection direction
    and polarization: everything needed to turn ANY chi(2) into a far-field pattern and a power.

    grid : the DirectionGrid.
    lambda_pump_m : pump vacuum wavelength (the emission is at half of it).
    tensor_overlaps : {region: complex (D, 2, 3, 3, 3)}  M_ijk = Int f_j f_k E_rec,i over the FULL
        region (mirror copies included), in m^2 (surface region) or m^3 (volume region), for the
        direction as solved.  Polarization index 0 = s, 1 = p of the arriving reciprocal wave.
    normal_overlaps : {region: complex (D, 2, 3)}  [..., 0] = Int f_n^2 E_rec,n dA,
        [..., 1] = Int 2 f_n (f_t . E_rec,t) dA and [..., 2] = Int (f_t . f_t) E_rec,n dA of a metal
        face, m^2.
    n_medium_pump : refractive index of the superstrate at the PUMP wavelength (None: the grid's
        n_medium, i.e. a non-dispersive superstrate).
    region_kind : {region: 'surface' | 'volume' | 'normal'}.
    meta : free-form provenance (geometry, materials, mesh, solver, dates).

    Memory: 27 x 2 complex numbers per direction and tensor region (a 33-direction grid and ten
    regions is 0.3 MB)."""
    grid:            DirectionGrid
    lambda_pump_m:   float
    tensor_overlaps: Dict[str, np.ndarray] = field(default_factory=dict)
    normal_overlaps: Dict[str, np.ndarray] = field(default_factory=dict)
    region_kind:     Dict[str, str] = field(default_factory=dict)
    meta:            Dict[str, object] = field(default_factory=dict)
    n_medium_pump:   Optional[float] = None

    # ---- basic quantities
    @property
    def lambda_sh_m(self) -> float:
        return 0.5 * self.lambda_pump_m

    @property
    def k2(self) -> float:
        """VACUUM wavenumber at the second harmonic (1/m)."""
        return 2.0 * math.pi / self.lambda_sh_m

    def regions(self) -> Tuple[str, ...]:
        return tuple(self.tensor_overlaps) + tuple(self.normal_overlaps)

    # ---- contraction
    def amplitudes(self, terms: Sequence["TensorTerm | NormalTerm"]) -> np.ndarray:
        """Coherent sum of the given source terms: complex (D, mirror_images, 2) =
        sum chi M for each direction, mirror image and polarization (index 0 = s, 1 = p; units m^4/V
        for sheet terms).  Mirror images are ordered as DirectionGrid.emission_uv, and each
        amplitude refers to the s / p unit vectors OF ITS OWN direction (optics.layered_field)."""
        D, n_img = self.grid.size, self.grid.mirror_images
        out = np.zeros((D, n_img, 2), dtype=np.complex128)
        if n_img == 1:
            signs, s_sign = [np.ones((3, 3, 3))], [1.0]
        else:
            # image (fx, fy): the arriving wave mirrored in x (fx = -1) and/or y (fy = -1).  The
            # mirrored field is the class sum with each class's eigenvalue, i.e. each tensor
            # component's.  It is the response to the MIRRORED polarization vector, and under one
            # mirror e_p maps to e_p of the image direction but e_s to MINUS e_s (z x k_par is a
            # pseudovector): the s amplitude takes the extra sign fx fy.
            imgs = ((1, 1), (-1, 1), (1, -1), (-1, -1))
            signs = [np.where(fx < 0, _SX, 1.0) * np.where(fy < 0, _SY, 1.0) for fx, fy in imgs]
            s_sign = [float(fx * fy) for fx, fy in imgs]
        for t in terms:
            if isinstance(t, TensorTerm):
                if t.region not in self.tensor_overlaps:
                    raise KeyError("EmissionBasis: no tensor overlaps for region {!r}; have {}".format(
                        t.region, sorted(self.tensor_overlaps)))
                M = self.tensor_overlaps[t.region]                       # (D, 2, 3, 3, 3)
                for q, sg in enumerate(signs):
                    out[:, q, :] += np.einsum("dpijk,ijk->dp", M, t.chi * sg)
            elif isinstance(t, NormalTerm):
                if t.region not in self.normal_overlaps:
                    raise KeyError("EmissionBasis: no normal overlaps for region {!r}; have {}".format(
                        t.region, sorted(self.normal_overlaps)))
                N = self.normal_overlaps[t.region]                       # (D, 2, 3)
                a = (complex(t.chi_perp) * N[..., 0] + complex(t.chi_par) * N[..., 1]
                     + complex(t.chi_perp_tt) * N[..., 2])
                out += a[:, None, :]                                     # class (+1, +1): same in every image
            else:
                raise TypeError("EmissionBasis: terms must be TensorTerm or NormalTerm, got {!r}".format(type(t)))
        for q, sg in enumerate(s_sign):
            out[:, q, 0] *= sg
        return out

    def radiant_intensity(self, terms: Sequence["TensorTerm | NormalTerm"]) -> np.ndarray:
        """dP/dOmega per particle divided by I_pump^2, summed over the two polarizations:
        real (D, mirror_images), in W/sr per (W/m^2)^2 = m^4/(W sr)."""
        a = self.amplitudes(terms)
        # superstrate of index n2 at the second harmonic and n1 at the pump:
        # E_far = (w^2 mu0 / 4 pi)(e^{ikr}/r) Int P.E_rec (no index), the far-field flux carries n2,
        # and I_pump = n1 |E_0|^2 / (2 Z0) -> a net factor n2 / n1^2 (1/n when non-dispersive)
        n2 = self.grid.n_medium
        n1 = n2 if self.n_medium_pump is None else float(self.n_medium_pump)
        pref = self.k2 ** 4 * Z0 / (8.0 * math.pi ** 2) * n2 / n1 ** 2
        return pref * (np.abs(a) ** 2).sum(axis=-1)

    def sigma2(self, terms: Sequence["TensorTerm | NormalTerm"], na: Optional[float] = None) -> float:
        """Second-harmonic power of ONE particle collected within numerical aperture ``na``, divided
        by the square of the pump intensity (m^4/W).  ``na`` must be one of the grid's band edges
        (default: the largest)."""
        edges = self.grid.na_edges
        na = edges[-1] if na is None else float(na)
        hit = [b for b, e in enumerate(edges) if abs(e - na) <= 1e-9 * max(1.0, abs(e))]
        if not hit:
            raise ValueError("EmissionBasis.sigma2: na={:.4g} is not a band edge of this grid {}; the "
                             "quadrature is exact per band, so build the grid with the apertures you "
                             "need".format(na, edges))
        dI = self.radiant_intensity(terms)                                # (D, images)
        use = (self.grid.band >= 0) & (self.grid.band <= hit[0])
        return float((self.grid.weight_sr[use, None] * dI[use]).sum())

    def pattern(self, terms: Sequence["TensorTerm | NormalTerm"]):
        """Far-field pattern as flat arrays ``(u_x, u_y, dP/dOmega / I_pump^2)`` over every direction
        and mirror image (zero-weight directions such as the normal included once)."""
        uv = self.grid.emission_uv()
        dI = self.radiant_intensity(terms)
        keep = np.ones(dI.shape, dtype=bool)
        if self.grid.mirror_images > 1:
            keep[self.grid.theta_rad < 1e-12, 1:] = False                 # the normal has no distinct images
        return uv[..., 0][keep], uv[..., 1][keep], dI[keep]

    # ---- persistence
    def save(self, path: str) -> None:
        """Write one .npz (complex128 overlaps, the grid, json-encoded metadata).  ``path`` gets the
        '.npz' suffix if it lacks it (numpy would append it silently; load() does the same)."""
        import json
        path = str(path) if str(path).endswith(".npz") else str(path) + ".npz"
        g = self.grid
        arrays = {"theta_rad": g.theta_rad, "phi_rad": g.phi_rad, "weight_sr": g.weight_sr, "band": g.band,
                  "na_edges": np.array(g.na_edges), "n_medium": np.array(g.n_medium),
                  "mirror_images": np.array(g.mirror_images), "lambda_pump_m": np.array(self.lambda_pump_m),
                  "n_medium_pump": np.array(float("nan") if self.n_medium_pump is None else self.n_medium_pump),
                  "meta_json": np.array(json.dumps({"schema": "dynameta.shg_emission_basis/1",
                                                    "region_kind": self.region_kind, "meta": self.meta},
                                                   default=str))}
        for k, v in self.tensor_overlaps.items():
            arrays["T::" + k] = v
        for k, v in self.normal_overlaps.items():
            arrays["N::" + k] = v
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str) -> "EmissionBasis":
        import json
        path = str(path) if str(path).endswith(".npz") else str(path) + ".npz"
        with np.load(path, allow_pickle=False) as d:
            info = json.loads(str(d["meta_json"]))
            if info.get("schema") != "dynameta.shg_emission_basis/1":
                raise ValueError("EmissionBasis.load: {!r} has schema {!r}, expected "
                                 "'dynameta.shg_emission_basis/1'".format(path, info.get("schema")))
            grid = DirectionGrid(theta_rad=d["theta_rad"], phi_rad=d["phi_rad"], weight_sr=d["weight_sr"],
                                 band=d["band"], na_edges=tuple(float(x) for x in d["na_edges"]),
                                 n_medium=float(d["n_medium"]), mirror_images=int(d["mirror_images"]))
            T = {k[3:]: d[k] for k in d.files if k.startswith("T::")}
            N = {k[3:]: d[k] for k in d.files if k.startswith("N::")}
            n1 = float(d["n_medium_pump"]) if "n_medium_pump" in d.files else float("nan")
            return cls(grid=grid, lambda_pump_m=float(d["lambda_pump_m"]), tensor_overlaps=T,
                       normal_overlaps=N, region_kind=dict(info.get("region_kind", {})),
                       meta=dict(info.get("meta", {})), n_medium_pump=None if math.isnan(n1) else n1)


def array_efficiency(sigma2_m4_per_W: float, particles_per_m2: float, spot_area_m2: float) -> float:
    """Conversion efficiency P_SH / P_pump^2 (1/W) of particles that radiate INDEPENDENTLY (random
    positions: powers add) under a uniform pump spot: N = density x area particles each radiating
    sigma2 I^2 with I = P_pump / area, so eta = density sigma2 / area.  For a Gaussian spot of 1/e^2
    intensity radius w the area that gives the same sum of I^2 is pi w^2."""
    if not spot_area_m2 > 0.0 or particles_per_m2 < 0.0:
        raise ValueError("array_efficiency: need spot_area_m2 > 0 and particles_per_m2 >= 0")
    return float(particles_per_m2) * float(sigma2_m4_per_W) / float(spot_area_m2)


# =============================================================================================
# source regions: WHERE a nonlinear source lives (quadrature on the meshed part of the structure)
# =============================================================================================
@dataclass(frozen=True)
class SourceRegion:
    """Quadrature of one place a nonlinear source can sit, on the MESHED part of the structure (a
    quarter of it for a mirror-reduced mesh).

    kind : 'surface' (a sheet: weights in nm^2), 'volume' (a layer or a sheet spread over a depth:
        weights in nm^3) or 'normal' (a metal face with the local-normal term: weights in nm^2,
        ``normals`` = unit normals pointing OUT of the metal).
    points_pump_nm : (N, 3) where the PUMP field is evaluated.
    points_rec_nm  : (N, 3) where the RECIPROCAL field is evaluated (the same points for 'surface'
        and 'volume'; just outside the metal for 'normal', the pump being taken just inside).
    film : True for a source on the laterally infinite film (a film face, a film layer, the
        substrate face): its overlaps are taken with the bare-film background subtracted (see the
        module docstring).  False for a source on the particle."""
    name:            str
    kind:            str
    points_pump_nm:  np.ndarray
    points_rec_nm:   np.ndarray
    weights:         np.ndarray
    normals:         Optional[np.ndarray] = None
    film:            bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("surface", "volume", "normal"):
            raise ValueError("SourceRegion.kind must be 'surface', 'volume' or 'normal', got {!r}".format(self.kind))
        n = len(self.weights)
        if self.points_pump_nm.shape != (n, 3) or self.points_rec_nm.shape != (n, 3):
            raise ValueError("SourceRegion {!r}: points must have shape (N, 3) matching the weights".format(self.name))
        if self.kind == "normal" and (self.normals is None or self.normals.shape != (n, 3)):
            raise ValueError("SourceRegion {!r}: a 'normal' region needs unit normals (N, 3)".format(self.name))
        if n == 0:
            raise ValueError("SourceRegion {!r} has no quadrature points (lateral limit too small, or "
                             "the boundary is empty)".format(self.name))

    @property
    def measure(self) -> float:
        """Sum of the weights: the meshed area (nm^2) or volume (nm^3)."""
        return float(np.sum(self.weights))


_NUDGE_NM = 0.02          # one-sided evaluation distance from an interface (the mesh is straight-sided)


def _require_straight_mesh(geometry, where: str) -> None:
    """The source points are the mesh's own straight facets nudged 0.02 nm to one side.  On a CURVED
    mesh the straight facets of a convex fillet lie up to h^2 / (8 R) inside the body (0.2 nm on a
    typical particle), so the nudged points would land on the wrong side of the true interface and
    the normal field would be off by the permittivity ratio -- silently."""
    if int(getattr(geometry.mesh_spec, "curve_order", 1)) > 1:
        raise NotImplementedError(
            "{}: source regions need a straight-sided mesh (ParticleMeshSpec.curve_order = 1); with "
            "curve_order = {} the one-sided sampling points would fall on the wrong side of curved "
            "interfaces.".format(where, geometry.mesh_spec.curve_order))


def _oriented(geometry, boundary: str, from_regions: Sequence[str], order: int):
    """surface_quadrature of ``boundary`` with normals pointing out of ``from_regions``."""
    from dynameta.optics.particle_on_film import surface_quadrature
    mesh = geometry.mesh
    frm = [r for r in from_regions]
    pml = {r for grp in geometry.pml_regions.values() for r in grp}
    to = [r for r in dict.fromkeys(mesh.GetMaterials()) if r not in frm and r not in pml]
    return surface_quadrature(mesh, boundary, order=order, from_material=frm, to_material=to)


def _into_mesh(geometry, points: np.ndarray) -> np.ndarray:
    """One-sided points of a mirror-reduced mesh must stay in the meshed quadrant: the 0.02 nm nudge
    along the facet normal of a sliver facet next to a mirror plane can carry a point to x or y of
    about -0.005 nm (seen on near-spherical particles), which is outside the mesh."""
    if geometry.symmetry == "quarter":
        points = points.copy()
        np.maximum(points[:, :2], 1e-6, out=points[:, :2])
    return points


def _particle_normals(geometry, points: np.ndarray, facet_normals: np.ndarray) -> np.ndarray:
    """TRUE outward unit normals of the rounded-box particle at points on (or within the faceting
    error of) its surface.  The surface is the set of points at distance r (the corner radius) from
    the box shrunk by r, so the normal is the direction from the nearest point of that inner box.

    Why not the facet normals: on a fillet they are off by ~h / (2 R) rad (1-3 degrees on a
    typical mesh), and the normal term of a smooth closed surface is a small residual of larger
    contributions.  MEASURED 2026-12-12 on a 70 nm sphere against the exact (Mie) solution, same
    points and weights: chi_perp overlap amplitude wrong by 9.5 / 5.6 / 2.1 % with facet normals at
    facet sizes 6 / 4 / 2.5 nm, by 0.2-0.3 % with the true normals.  A sharp-cornered box (r = 0)
    has flat faces only and keeps its facet normals."""
    spec = geometry.spec.particle
    r = float(spec.corner_radius_m) * 1e9
    if r <= 0.0:
        return facet_normals
    half = 0.5e9 * np.asarray(spec.size_m, dtype=float)
    zc = 0.5 * (geometry.z_particle_nm[0] + geometry.z_particle_nm[1])
    q = points - np.array([0.0, 0.0, zc])
    inner = np.maximum(half - r, 0.0)
    d = q - np.clip(q, -inner, inner)
    norm = np.linalg.norm(d, axis=1)
    ok = norm > 0.25 * r                                      # a point this deep is not on the surface
    out = np.array(facet_normals, dtype=float, copy=True)
    out[ok] = d[ok] / norm[ok, None]
    return out


def _lateral_keep(points: np.ndarray, lateral_limit_m: Optional[float]) -> np.ndarray:
    if lateral_limit_m is None:
        return np.ones(len(points), dtype=bool)
    lim = float(lateral_limit_m) * 1e9
    return (np.abs(points[:, 0]) <= lim) & (np.abs(points[:, 1]) <= lim)


def sheet_region(geometry, name: str, layer: str, *, side: str = "top", depth_m: float = 0.0,
                 n_depth: int = 4, lateral_limit_m: Optional[float] = None, order: int = 2) -> SourceRegion:
    """A chi(2) SHEET just inside film layer ``layer`` at its ``side`` ('top' | 'bottom') face.

    depth_m = 0: a 'surface' region -- the fields are the one-sided traces of the layer's own field at
    the face (use ``TensorTerm(name, chi_sheet)``).  depth_m > 0: a 'volume' region spread uniformly
    over that depth from the face (Gauss-Legendre in depth, ``n_depth`` nodes): the surface-LAYER
    model of a response that extends about a nanometre (use ``TensorTerm(name, chi_sheet / depth_m)``).
    lateral_limit_m keeps the points with |x|, |y| <= limit (None: the whole meshed, non-PML film).
    The overlaps of film regions are background-subtracted (module docstring), so the limit is a
    CONVERGENCE parameter: the integrand decays away from the particle; check that the result has
    stopped changing, element by element (terms driven by the in-plane pump field converge slowest).

    The faces are the flat film interfaces of the builder (``<layer>_top``; the bottom face of a layer
    is the top of the layer -- or substrate -- below it).  The sheet tensor is in the LAB frame for
    both faces: for a film whose two faces are mirror images use ``Chi2Tensor.mirrored('z')`` for
    the bottom one."""
    if side not in ("top", "bottom"):
        raise ValueError("sheet_region: side must be 'top' or 'bottom', got {!r}".format(side))
    _require_straight_mesh(geometry, "sheet_region")
    names = [L.name for L in geometry.spec.layers]
    if layer not in names:
        raise KeyError("sheet_region: no film layer {!r}; layers: {}".format(layer, names))
    z_lo, z_hi = geometry.z_layer_nm[layer]
    idx = names.index(layer)
    if side == "top":
        boundary = geometry.layer_top_boundary[layer]
    else:
        boundary = geometry.substrate_top if idx == 0 else geometry.layer_top_boundary[names[idx - 1]]
    own = [r for r, m in geometry.geo.material_by_region.items()
           if r in ("{}_in".format(layer), "{}_out".format(layer))]
    if not own:
        raise KeyError("sheet_region: layer {!r} has no meshed regions".format(layer))
    pts, wts, nrm = _oriented(geometry, boundary, own, order)      # normals point OUT of the layer
    keep = _lateral_keep(pts, lateral_limit_m)
    pts, wts, nrm = pts[keep], wts[keep], nrm[keep]
    depth_nm = float(depth_m) * 1e9
    if depth_nm < 0.0 or depth_nm > (z_hi - z_lo) * (1.0 + 1e-9):
        raise ValueError("sheet_region: depth_m={:.3g} must lie in [0, layer thickness {:.3g} m]".format(
            depth_m, (z_hi - z_lo) * 1e-9))
    if depth_nm == 0.0:
        p = _into_mesh(geometry, pts - _NUDGE_NM * nrm)
        return SourceRegion(name=name, kind="surface", points_pump_nm=p, points_rec_nm=p, weights=wts,
                            film=True)
    x, w = np.polynomial.legendre.leggauss(int(n_depth))
    d = 0.5 * depth_nm * (x + 1.0)                                 # depths below the face, (0, depth)
    wd = 0.5 * depth_nm * w
    p = _into_mesh(geometry, (pts[None, :, :] - d[:, None, None] * nrm[None, :, :]).reshape(-1, 3))
    return SourceRegion(name=name, kind="volume", points_pump_nm=p, points_rec_nm=p,
                        weights=(wd[:, None] * wts[None, :]).reshape(-1), film=True)


def layer_region(geometry, name: str, layer: str, *, n_depth: int = 5,
                 lateral_limit_m: Optional[float] = None, order: int = 2) -> SourceRegion:
    """The whole thickness of film layer ``layer`` as a 'volume' region, for a BULK chi(2)
    (``TensorTerm(name, chi_bulk)``): the layer's top-face quadrature times a Gauss-Legendre rule
    through the thickness."""
    z_lo, z_hi = geometry.z_layer_nm[layer]
    return sheet_region(geometry, name, layer, side="top", depth_m=(z_hi - z_lo) * 1e-9, n_depth=n_depth,
                        lateral_limit_m=lateral_limit_m, order=order)


def metal_surface_region(geometry, name: str, surface: str, *, lateral_limit_m: Optional[float] = None,
                         where=None, order: int = 2) -> SourceRegion:
    """A metal face carrying the local-normal surface term: ``surface`` = 'particle' (every face of
    the bare particle; the particle must have a shell, see below) or 'substrate' (the top of the
    substrate film, a FILM region: background-subtracted, lateral_limit_m as in sheet_region).  The
    pump field is taken just INSIDE the metal, the reciprocal field just OUTSIDE (module docstring).

    ``where`` is an optional callable ``points_nm (N, 3) -> bool mask (N,)`` selecting part of the
    face (e.g. the particle's bottom face only).  On a mirror-reduced mesh the selection is made on
    the meshed quarter and stands for its mirror images too: an asymmetric selection is not possible.

    A particle WITHOUT a shell is refused: its contact face is part of the last film layer's top
    boundary, and selecting it from there is not implemented.

    Accuracy on curved faces: the points and weights are those of the mesh's straight facets, the
    normals are the true normals of the rounded box (see _particle_normals).  MEASURED 2026-12-12 on
    a 70 nm sphere against the exact solution (facet sizes 6 / 4 / 2.5 nm): chi_perp collected power
    low by 19 / 12 / 6 % with FACET normals -- the state before the true normals were used -- and
    chi_par low by 4 / 3 / 2 %.  Flat faces (a cube's bottom face, the film) have exact normals."""
    _require_straight_mesh(geometry, "metal_surface_region")
    if surface == "particle":
        if geometry.shell_surface is None:
            raise NotImplementedError(
                "metal_surface_region: a particle without a shell shares its contact face with the "
                "film boundary; that case is not implemented -- give the particle a (thin) shell.")
        boundary, frm, film = geometry.particle_surface, ["particle"], False
    elif surface == "substrate":
        boundary, film = geometry.substrate_top, True
        frm = [r for r in dict.fromkeys(geometry.mesh.GetMaterials())
               if geometry.geo.role_by_region.get(r) == "substrate"]
    else:
        raise ValueError("metal_surface_region: surface must be 'particle' or 'substrate', got {!r}".format(surface))
    pts, wts, nrm = _oriented(geometry, boundary, frm, order)       # normals point OUT of the metal
    keep = _lateral_keep(pts, lateral_limit_m)
    if where is not None:
        sel = np.asarray(where(pts))
        if sel.shape != (len(pts),) or sel.dtype != bool:
            raise ValueError("metal_surface_region: where(points) must return a boolean mask of shape "
                             "({},), got dtype {} shape {}".format(len(pts), sel.dtype, sel.shape))
        keep &= sel
    pts, wts, nrm = pts[keep], wts[keep], nrm[keep]
    # the one-sided points step along the FACET normal (that is what "this side of the mesh's own
    # face" means); the normal that enters the physics is the TRUE one on the rounded particle
    true = _particle_normals(geometry, pts, nrm) if surface == "particle" else nrm
    return SourceRegion(name=name, kind="normal", points_pump_nm=_into_mesh(geometry, pts - _NUDGE_NM * nrm),
                        points_rec_nm=_into_mesh(geometry, pts + _NUDGE_NM * nrm), weights=wts, normals=true,
                        film=film)


# =============================================================================================
# the finite-element side: one isolated particle, plane-wave response and overlaps
# =============================================================================================
def _ng():
    from dynameta.lazy_import import LazyModule
    return LazyModule("ngsolve")


def particle_stack(geometry, eps_by_material: Dict[str, complex]):
    """The layered BACKGROUND of a particle-on-film geometry, top to bottom, as optics.layered_field
    wants it: ``(eps_list, z_interfaces_nm)`` = superstrate, the film layers from the top one down,
    substrate; interfaces from the top of the last layer down to z = 0."""
    spec = geometry.spec
    eps = [complex(eps_by_material[spec.superstrate_material])]
    z = []
    for L in reversed(spec.layers):
        z_lo, z_hi = geometry.z_layer_nm[L.name]
        z.append(float(z_hi))
        eps.append(complex(eps_by_material[L.material]))
    z.append(0.0)
    eps.append(complex(eps_by_material[spec.substrate_material]))
    return eps, z


class ParticleFieldSolver:
    """Linear plane-wave response of ONE isolated particle on its film at one wavelength, one mirror
    class at a time (see the module docstring), on an isolated `ParticleGeometry`.

    The film stack is the analytic background (optics.layered_field), the particle and its shell are
    the scatterer, the lateral / top / bottom PML regions of the builder absorb the scattered field,
    and each mirror class is one `ScatteredFieldFEM` (one factorization, any number of arriving
    plane waves).  Only ONE class solver is kept alive at a time (memory: one factorization).

    Parameters: the geometry (``period_m=None``; 'quarter' or 'none' symmetry), the vacuum wavelength,
    ``eps_by_material`` at THAT wavelength, an OpticalSpec for the linear-solver settings, the element
    order and the PML strength ``pml_alpha`` (ngsolve's complex stretch; the default 2j with the
    builder's 250-300 nm layers was used for every result this module was validated on).
    ``order_by_region`` raises the element order locally and ``type1`` selects first-kind Nedelec
    elements (both documented, with measurements, on ScatteredFieldFEM): ``order=1`` is the fast
    setting (field within ~1 %), ``order=2, type1=True`` the accurate one."""

    def __init__(self, geometry, lambda_m: float, eps_by_material: Dict[str, complex], optical, *,
                 order: int = 1, pml_alpha: complex = 2j, order_by_region: Optional[Dict[str, int]] = None,
                 type1: bool = False):
        if not geometry.isolated:
            raise ValueError("ParticleFieldSolver needs an ISOLATED particle geometry (period_m=None); "
                             "a periodic cell goes through solve_fem(return_field=True)")
        if geometry.symmetry not in ("quarter", "none"):
            raise NotImplementedError("ParticleFieldSolver: symmetry {!r} is not supported".format(geometry.symmetry))
        from dynameta.optics.particle_on_film import eps_cf as _eps_cf
        from dynameta.optics import layered_field as lf
        self.geometry = geometry
        self.lambda_m = float(lambda_m)
        self.optical = optical
        self.order = int(order)
        self.order_by_region = dict(order_by_region or {})
        self.type1 = bool(type1)
        self.pml_alpha = complex(pml_alpha)
        self.eps_by_material = {k: complex(v) for k, v in eps_by_material.items()}
        self.eps_cf = _eps_cf(geometry, self.eps_by_material)
        self.stack_eps, self.stack_z = particle_stack(geometry, self.eps_by_material)
        self.eps_bg_cf = lf.stack_eps_cf(self.stack_eps, self.stack_z)
        self._lf = lf
        self.scatterer = "|".join(r for r in ("particle", "shell") if r in set(geometry.mesh.GetMaterials()))
        self._pml_pattern = "|".join(r for grp in geometry.pml_regions.values() for r in grp)
        self._cls = None
        self._sf = None
        self.factor_time_s = 0.0
        self.n_factorizations = 0

    @property
    def classes(self):
        return MIRROR_CLASSES if self.geometry.symmetry == "quarter" else (None,)

    def _solver(self, cls):
        if self._sf is not None and self._cls == cls:
            return self._sf
        if self._sf is not None:
            self._sf.release()
            self._sf = None
        from dynameta.optics.solver import ScatteredFieldFEM
        ng = _ng()
        walls = "" if cls is None else "|".join(w for w, s in (("sym_x", cls[0]), ("sym_y", cls[1])) if s == -1)
        lo, hi = self.geometry.pml_box_nm
        pml = [(ng.pml.Cartesian(tuple(lo), tuple(hi), self.pml_alpha), self._pml_pattern)]
        self._sf = ScatteredFieldFEM(self.geometry.mesh, self.lambda_m, self.eps_cf, self.optical,
                                     eps_bg_cf=self.eps_bg_cf, order=self.order, dirichlet=walls, pml=pml,
                                     source_regions=self.scatterer,
                                     order_by_region=self.order_by_region or None, type1=self.type1)
        self._cls = cls
        self.factor_time_s += self._sf.factor_time_s
        self.n_factorizations += 1
        return self._sf

    def release(self) -> None:
        if self._sf is not None:
            self._sf.release()
        self._sf, self._cls = None, None

    def background(self, theta_rad: float, phi_rad: float, pol: str, cls):
        return self._lf.plane_wave_cf(self.lambda_m, float(theta_rad), float(phi_rad), pol,
                                      self.stack_eps, self.stack_z, parity=cls)

    def background_at(self, points_nm, theta_rad: float, phi_rad: float, pol: str, cls) -> np.ndarray:
        """The bare-film field (mirror class ``cls``) at points (N, 3) in nm: what the field tends to
        far from the particle."""
        return self._lf.plane_wave_field(points_nm, self.lambda_m, float(theta_rad), float(phi_rad), pol,
                                         self.stack_eps, self.stack_z, parity=cls)

    def solve(self, theta_rad: float, phi_rad: float, pol: str, cls):
        """The field of mirror class ``cls`` for a unit plane wave of polarization ``pol`` ('s'|'p')
        arriving at (theta, phi): an FEMField (``.total`` = class part of the physical field).  The
        GridFunction is reused by the next solve."""
        return self._solver(cls).solve(self.background(theta_rad, phi_rad, pol, cls))

    @staticmethod
    def normal_incidence_class(pol_axis: str):
        """Mirror class of a normally incident wave polarized along lab 'x' or 'y'."""
        if pol_axis == "x":
            return (-1, 1)
        if pol_axis == "y":
            return (1, -1)
        raise ValueError("pol_axis must be 'x' or 'y', got {!r}".format(pol_axis))

    def solve_normal(self, pol_axis: str = "x"):
        """Field for a unit plane wave at NORMAL incidence polarized along lab 'x' or 'y' -- a single
        mirror class, so one factorization on the quarter domain gives the whole field."""
        import dataclasses
        own = self.normal_incidence_class(pol_axis)
        cls = own if self.geometry.symmetry == "quarter" else None
        fld = self.solve(0.0, 0.0 if pol_axis == "x" else 0.5 * math.pi, "p", cls)
        return dataclasses.replace(fld, mirror_class=own)        # the WHOLE field is of this class

    def normal_background_at(self, points_nm, pol_axis: str = "x") -> np.ndarray:
        """The bare-film field of the normally incident wave of solve_normal at points (N, 3)."""
        self.normal_incidence_class(pol_axis)                    # validates pol_axis
        return self._lf.plane_wave_field(points_nm, self.lambda_m, 0.0, 0.0 if pol_axis == "x" else 0.5 * math.pi,
                                         "p", self.stack_eps, self.stack_z)

    @property
    def n_superstrate(self) -> float:
        """Refractive index of the superstrate at this solver's wavelength."""
        return float(np.sqrt(self.stack_eps[0]).real)


def gap_column_regions(geometry, *, particle: bool = True) -> Tuple[str, ...]:
    """Region names of the finely meshed column that carries the gap mode: every film layer's
    near part, the shell, the substrate just below and (``particle=True``) the particle itself.
    Use as ``order_by_region={r: 2 for r in gap_column_regions(geometry)}`` on a first-order base.
    Measured (see ScatteredFieldFEM) this recovers the uniform second-order gap field to ~0.2 %,
    and the particle is the part that matters most; uniform ``order=2, type1=True`` does as well at
    the same cost and is simpler."""
    mats = set(geometry.mesh.GetMaterials())
    want = ["{}_in".format(L.name) for L in geometry.spec.layers] + ["shell", "substrate_near"]
    if particle:
        want.append("particle")
    return tuple(r for r in want if r in mats)


def _locate(mesh, points_nm: np.ndarray):
    P = np.ascontiguousarray(points_nm, dtype=float)
    mp = mesh(np.ascontiguousarray(P[:, 0]), np.ascontiguousarray(P[:, 1]), np.ascontiguousarray(P[:, 2]))
    bad = np.flatnonzero(np.asarray(mp["nr"]) < 0)
    if bad.size:
        raise ValueError("{} of {} source points lie outside the mesh, e.g. {} nm".format(
            bad.size, len(P), tuple(float(v) for v in P[bad[0]])))
    return mp


def _eval(field_cf, mp, n: int) -> np.ndarray:
    return np.asarray(field_cf(mp), dtype=np.complex128).reshape(n, 3)


@dataclass
class PumpSamples:
    """The pump field at the source points of a set of regions (per unit incident amplitude).

    fields       {region: complex (N, 3)} the pump field f at the region's pump points
    background   {region: complex (N, 3)} the BARE-FILM pump field at the same points, for film regions
    mirror_class (sx, sy) of the pump when it is a single-class field (FEMField.mirror_class), else None
    n_superstrate  refractive index of the superstrate at the pump wavelength"""
    lambda_pump_m: float
    regions:       Dict[str, SourceRegion]
    fields:        Dict[str, np.ndarray]
    background:    Dict[str, np.ndarray] = field(default_factory=dict)
    mirror_class:  Optional[Tuple[int, int]] = None
    n_superstrate: float = 1.0

    def rms(self, region: str) -> np.ndarray:
        """Weighted rms of |f_x|, |f_y|, |f_z| over a region (the field-enhancement factors)."""
        w = self.regions[region].weights
        return np.sqrt((w[:, None] * np.abs(self.fields[region]) ** 2).sum(0) / w.sum())

    def peak(self, region: str) -> np.ndarray:
        return np.abs(self.fields[region]).max(0)


def sample_pump(pump_field, regions: Sequence[SourceRegion], lambda_pump_m: float, *,
                film_background=None, n_superstrate: float = 1.0) -> PumpSamples:
    """Evaluate the pump field (an FEMField of ANY mesh sharing the particle-centred coordinates: the
    isolated particle of ParticleFieldSolver.solve_normal, or a periodic cell from
    solve_fem(return_field=True)) at every region's pump points.

    ``film_background`` is a callable ``points_nm (N, 3) -> complex (N, 3)`` returning the BARE-FILM
    pump field (the same incident wave on the film without the particle); it is REQUIRED when any
    region is a film region, because their overlaps are background-subtracted (module docstring).
    ``ParticleFieldSolver.normal_background_at`` is that callable for solve_normal's wave (bind the
    polarization with functools.partial for 'y').  ``n_superstrate`` is the superstrate's index at
    the pump wavelength (ParticleFieldSolver.n_superstrate).  The pump's mirror class is read from
    the field."""
    mesh, tot = pump_field.mesh, pump_field.total
    out, bg = {}, {}
    if film_background is None and any(r.film for r in regions):
        raise ValueError(
            "sample_pump: regions {} are film regions; pass film_background= (the bare-film pump "
            "field at points, e.g. ParticleFieldSolver.normal_background_at) -- their overlaps are "
            "taken with the bare film subtracted.".format([r.name for r in regions if r.film]))
    for r in regions:
        out[r.name] = _eval(tot, _locate(mesh, r.points_pump_nm), len(r.weights))
        if r.film:
            b = np.asarray(film_background(r.points_pump_nm), dtype=np.complex128)
            if b.shape != out[r.name].shape:
                raise ValueError("sample_pump: film_background returned shape {} for region {!r}, "
                                 "expected {}".format(b.shape, r.name, out[r.name].shape))
            bg[r.name] = b
    return PumpSamples(lambda_pump_m=float(lambda_pump_m), regions={r.name: r for r in regions}, fields=out,
                       background=bg, mirror_class=getattr(pump_field, "mirror_class", None),
                       n_superstrate=float(n_superstrate))


def emission_basis(solver_2w: ParticleFieldSolver, pump: PumpSamples, grid: Optional[DirectionGrid] = None, *,
                   progress=None, meta: Optional[Dict[str, object]] = None) -> EmissionBasis:
    """The overlap integrals of the pump with the reciprocal fields for every direction of ``grid``.

    ``solver_2w`` is a ParticleFieldSolver at HALF the pump wavelength (materials evaluated there);
    ``pump`` holds the pump field at the source points.  For a quarter-domain geometry the pump must
    be a single-mirror-class field (normal incidence, polarized along x or y: PumpSamples.mirror_class
    is then set; anything else is REFUSED, because the factor 4 and the class masks below would be
    wrong for it); the four classes are solved in turn, one factorization each, then one right-hand
    side per direction and polarization.  Film regions are background-subtracted (module docstring).
    ``progress(text)`` is called after each class.

    Cost: n_classes factorizations + n_classes x 2 x D back-substitutions and field evaluations at
    the source points; memory: one factorization, one GridFunction, and 9 complex numbers per source
    point."""
    import time
    geom = solver_2w.geometry
    if abs(solver_2w.lambda_m - 0.5 * pump.lambda_pump_m) > 1e-9 * pump.lambda_pump_m:
        raise ValueError("emission_basis: the reciprocal solver must be at half the pump wavelength "
                         "({:.6g} m), got {:.6g} m".format(0.5 * pump.lambda_pump_m, solver_2w.lambda_m))
    quarter = geom.symmetry == "quarter"
    n_sup = solver_2w.n_superstrate
    if grid is None:
        grid = direction_grid(quadrant=quarter, n_medium=n_sup)
    if (grid.mirror_images == 4) != quarter:
        raise ValueError("emission_basis: the direction grid covers {} but the geometry's symmetry is {!r}"
                         .format("one quadrant" if grid.mirror_images == 4 else "the full circle", geom.symmetry))
    if abs(grid.n_medium - n_sup) > 1e-9 * n_sup:
        raise ValueError("emission_basis: the direction grid was built for a collection medium of index "
                         "{:.6g} but the superstrate's index at the second harmonic is {:.6g} (the "
                         "aperture bands and the far-field factor depend on it)".format(grid.n_medium, n_sup))
    th_all, ph_all = np.asarray(grid.theta_rad, float), np.asarray(grid.phi_rad, float)
    normal = th_all < 1e-12
    if np.any(np.abs(ph_all[normal]) > 1e-12):
        raise ValueError("emission_basis: a direction along the normal (theta = 0) must have phi = 0 "
                         "(its 'p' is then E along x and its 's' E along y)")
    if quarter and np.any((ph_all[~normal] <= 1e-9) | (ph_all[~normal] >= 0.5 * math.pi - 1e-9)):
        raise ValueError("emission_basis: on a quarter domain every oblique direction must lie strictly "
                         "inside the first quadrant (0 < phi < pi/2); a direction on a mirror plane would "
                         "be counted with images that coincide")
    if quarter and pump.mirror_class is None:
        raise ValueError(
            "emission_basis: on a quarter domain the pump must be a field of ONE mirror class that is "
            "the whole pump field (normal incidence, polarized along x or y) -- e.g. "
            "ParticleFieldSolver.solve_normal, or solve_fem(return_field=True) on a quarter cell. The "
            "pump given carries no mirror_class. Use symmetry='none' for any other pump.")
    mesh = geom.mesh
    D = grid.size
    regs = list(pump.regions.values())
    missing = [r.name for r in regs if r.film and r.name not in pump.background]
    if missing:
        raise ValueError("emission_basis: film regions {} have no bare-film pump field (sample_pump "
                         "with film_background=)".format(missing))
    mps = {r.name: _locate(mesh, r.points_rec_nm) for r in regs}
    mult = 4.0 if quarter else 1.0

    def _products(f, r):
        """Weighted pump products of one field at one region's points."""
        if r.kind == "normal":
            fn_ = np.einsum("qi,qi->q", f, r.normals)
            ft_ = f - fn_[:, None] * r.normals
            return (r.weights * fn_ ** 2, (2.0 * r.weights * fn_)[:, None] * ft_,
                    r.weights * np.einsum("qi,qi->q", ft_, ft_))
        return r.weights[:, None, None] * np.einsum("qj,qk->qjk", f, f)             # (N, 3, 3)

    def _overlap(prod, E, r):
        """Overlap of weighted pump products with a reciprocal field E (N, 3) on region r."""
        if r.kind == "normal":
            En = np.einsum("qi,qi->q", E, r.normals)
            Et = E - En[:, None] * r.normals
            return np.array([np.sum(prod[0] * En), np.sum(np.einsum("qi,qi->q", prod[1], Et)),
                             np.sum(prod[2] * En)])
        return np.einsum("qjk,qi->ijk", prod, E)

    T = {r.name: np.zeros((D, 2, 3, 3, 3), dtype=np.complex128) for r in regs if r.kind != "normal"}
    Nn = {r.name: np.zeros((D, 2, 3), dtype=np.complex128) for r in regs if r.kind == "normal"}
    pp = {r.name: _products(pump.fields[r.name], r) for r in regs}
    pb = {r.name: _products(pump.background[r.name], r) for r in regs if r.film}
    for cls in solver_2w.classes:
        t0 = time.time()
        mask = (np.ones((3, 3, 3)) if cls is None
                else ((_SX == cls[0]) & (_SY == cls[1])).astype(float))
        symmetric_class = cls is None or cls == (1, 1)             # the class of a local-normal source
        n_solved = 0
        for d in range(D):
            th, ph = float(grid.theta_rad[d]), float(grid.phi_rad[d])
            for ip, pol in enumerate("sp"):
                if cls is not None and th < 1e-12:
                    # normal incidence: 'p' is E along x and 's' E along y (phi = 0, checked above);
                    # each is a single class
                    own = ParticleFieldSolver.normal_incidence_class("x" if pol == "p" else "y")
                    if cls != own:
                        continue
                tot = solver_2w.solve(th, ph, pol, cls).total
                n_solved += 1
                for r in regs:
                    if r.kind == "normal" and not symmetric_class:
                        continue
                    acc = _overlap(pp[r.name], _eval(tot, mps[r.name], len(r.weights)), r)
                    if r.film:                                    # minus the bare film's own emission
                        acc = acc - _overlap(pb[r.name], solver_2w.background_at(r.points_rec_nm, th, ph, pol, cls), r)
                    if r.kind == "normal":
                        Nn[r.name][d, ip] += mult * acc
                    else:
                        T[r.name][d, ip] += mult * acc * mask
        if progress is not None:
            progress("class {}: {} right-hand sides, {:.0f} s".format(cls, n_solved, time.time() - t0))
    solver_2w.release()
    scale = {"surface": 1e-18, "volume": 1e-27}
    kinds = {r.name: r.kind for r in regs}
    info = {"n_factorizations": solver_2w.n_factorizations, "factor_time_s": round(solver_2w.factor_time_s, 2),
            "order": solver_2w.order, "symmetry": geom.symmetry,
            "measure_nm": {r.name: r.measure * mult for r in regs},
            "film_regions": sorted(r.name for r in regs if r.film)}
    info.update(meta or {})
    return EmissionBasis(grid=grid, lambda_pump_m=pump.lambda_pump_m,
                         tensor_overlaps={k: v * scale[kinds[k]] for k, v in T.items()},
                         normal_overlaps={k: v * 1e-18 for k, v in Nn.items()},
                         region_kind=kinds, meta=info, n_medium_pump=float(pump.n_superstrate))
