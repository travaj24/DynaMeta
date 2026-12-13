"""
3-D geometry builder for a rounded-box metal particle (optionally in a conformal shell) standing on
laterally uniform thin films over a thick substrate -- the "film-coupled particle" / nanopatch cell --
meshed with netgen OCC, plus the two mesh utilities the surface-source drivers need
(`surface_quadrature`, `sample_field`) and the piecewise permittivity (`eps_cf`).

WHAT IT BUILDS.  Two kinds of domain from one declarative spec (`ParticleOnFilm`, metres):
  (a) PERIODIC (``period_m`` given): one cell of a rectangular array, accepted unchanged by
      `optics.solver.solve_fem` as an `optics.ngsolve_layered.OpticalGeometry`
      (``symmetry='quarter'``: x, y in [0, P/2] with mirror walls; ``'none'``: the full cell
      x in [0, Px], y in [0, Py] with periodic identification);
  (b) ISOLATED (``period_m=None``): ONE particle with a lateral PML ring on the outer x and y sides
      and PML slabs on top and bottom, for open-domain (scattered-field / reciprocity) solves.

CONVENTIONS.  Public lengths in metres (``_m``); the mesh is in nm (``S = 1e9``), like
`optics.ngsolve_layered`.  z = 0 is the top of the substrate; the film layers stack upward in the
order given (``layers[0]`` sits on the substrate); the particle's shell bottom (the bare particle's
bottom when there is no shell) sits on the top of the LAST layer.  The particle is centred at
x = y = 0 and there is no offset parameter, so it is always mirror symmetric about x = 0 and y = 0.
  * 'quarter' meshes x, y >= 0 only.  Faces on the planes x = 0 (and, periodic, x = Px/2) are named
    ``sym_x`` (normal along x), likewise ``sym_y`` -- the names `solve_fem` turns into PEC/PMC walls.
  * Periodic 'none' meshes x in [0, Px], y in [0, Py] -- the cell `solve_fem` and the library's
    `_identify_periodic` / `_assert_periodic_complete` expect.  The particle stays centred at the
    ORIGIN, so it (and its refinement column) appears as four corner quarters joined through the
    periodic boundaries; the 'quarter' cell is then exactly the lower-left quadrant of the 'none'
    cell, and a field sampled at (x, y) >= 0 means the same point in both.
  * Isolated 'none' meshes [-Xt, Xt] x [-Yt, Yt]; isolated 'quarter' [0, Xt] x [0, Yt], where
    X = W_x/2 + lateral_buffer (physical half width, ``half_extent_nm``), Xt = X + lateral PML.

The shell is conformal: a box of the particle size + 2 t_shell whose edges are filleted with radius
corner_radius + t_shell, minus the particle (a box filleted with corner_radius).  That is the exact
Minkowski sum of the rounded particle with a ball of radius t_shell, i.e. a uniform-thickness shell
(with corner_radius = 0 the shell's outer edges are still rounded with radius t_shell).  Every
fillet of a box makes spherical corner blends, so the particle volume / area have the closed forms
of `_rounded_box_volume` / `_rounded_box_area` (Steiner's formula), used by the tests.

REGIONS (mesh materials).  Names are unique, stable and fixed by the spec; ``material_by_region``
and ``role_by_region`` (the `ngsolve_layered` vocabulary) are recorded where each region is made.

  region                role         material     where
  --------------------  -----------  -----------  -----------------------------------------------
  pml_bot               pml          substrate    z in [-t_sub - t_pml, -t_sub], whole domain
  substrate_near        substrate    substrate    near column, z in [-d_near, 0]
  substrate             substrate    substrate    rest of z in [-t_sub, 0] (physical box)
  <layer>_in            layer        layer        near column of that film layer
  <layer>_out           layer        layer        rest of the layer (physical box)
  particle              inclusion    particle     the bare rounded box
  shell                 inclusion    shell        the conformal shell (only if t_shell > 0)
  superstrate_around    superstrate  superstrate  z in [film top, shell top], minus the particle
  superstrate           superstrate  superstrate  z in [shell top, z_pml]: the clean probe band
  pml_top               pml          superstrate  z in [z_pml, z_pml + t_pml], whole domain
  isolated only (lateral PML ring, |x| > X or |y| > Y):
  substrate_pml         pml          substrate    z in [-t_sub, 0]
  <layer>_pml           pml          layer        the layer's z range
  superstrate_pml       pml          superstrate  z in [film top, z_pml]
The "near column" is |x| <= W_x/2 + near_margin, |y| <= W_y/2 + near_margin (W = particle + 2 t_shell):
it splits every film layer and the top ``substrate_near_depth`` of the substrate so the fine gap
element size is confined to the footprint of the particle.
In the isolated cell `pml_top` / `pml_bot` span the whole lateral domain, PML corners included, and
the ring regions carry the suffix ``_pml``: top / bottom / lateral are told apart by
``ParticleGeometry.pml_regions`` ({'top', 'bottom', 'lateral'} -> region names).  A single
``ng.pml.Cartesian(*ParticleGeometry.pml_box_nm, alpha)`` on all of them stretches exactly the right
coordinates in each (the box is the physical, non-PML domain).  The periodic cell has no lateral
PML; `solve_fem` puts its own HalfSpace PMLs on ``pml_top`` / ``pml_bot``.

BOUNDARIES (every face carries exactly one name; decided AFTER `Glue` by classifying each face of
the glued shape by the solids it bounds -- netgen keeps one name per shared face, so names set on
the input solids would be overwritten in an unspecified order):
  <layer>_top        face between that layer and whatever is above it, under AND around the
                     particle -- including the flat contact face of the shell (or of the bare
                     particle) with the last layer; its area is the whole physical cell
  substrate_top      the z = 0 face (the contact face when there are no layers)
  particle_surface   every face of the bare particle (with no shell: except the flat contact face,
                     which is the layer's ``_top``)
  shell_surface      the outer shell faces except the flat contact face (only with a shell)
  sym_x, sym_y       mirror planes ('quarter')
  periodic_x_lo/_hi, periodic_y_lo/_hi   periodic faces (periodic 'none'; the library's names)
  outer              top and bottom of the domain, and the outer side faces of the isolated cell
  interior           every other internal face (column walls, PML interfaces, ...)
  <layer>_top_pml, substrate_top_pml   isolated only: the parts of those interfaces inside the
                     lateral PML ring (kept separate so a surface source never sits in the PML)
The flat contact rectangle is |x| <= ``contact_half_extent_nm[0]``, |y| <= ``[1]`` on the boundary
``contact_boundary``; use it to split a surface integral there if the contact matters on its own.

MESH SIZE.  Per-solid ``maxh`` (set on the GLUED shape, pre-OCCGeometry -- the only place it reaches
the mesher, see `ngsolve_layered` audit F-23), the near-column split, and netgen's ``grading``.  The
defaults are chosen for a ~120 nm particle over a few-nm gap -- see `ParticleMeshSpec`.  The film
parts outside the column get min(maxh_film, max(maxh_in, film_aspect * thickness)): 8 nm for a 1 nm
layer and 12 nm (the maxh_film cap) for a 3 nm spacer at the periodic defaults.
Meshing is deterministic for a fixed spec (identical vertex and element arrays from two builds:
tested on the coarse test cell, and checked on the reference periodic cell below).
MEASURED 2026-12-12 (ngsolve 6.2.2608, 2 threads, defaults) on the reference case (122 nm cube,
6.19 nm corner radius, 3 nm shell, 3 nm spacer + 1 nm adhesion layer), 'quarter':
  periodic, P = 512 nm:   103,605 tetrahedra, 18,651 vertices, 18 s.  Faceting: particle volume
                          -0.11 %, shell volume -0.21 %, particle and shell areas -0.21 % against
                          the closed forms.
  isolated, 200 nm buffer + 250 nm lateral PML:  162,869 tetrahedra, 26 s.  The 1 nm layer runs
                          laterally uniform through the PML ring, as specified, and costs ~20k
                          tetrahedra there (pah_out + pah_pml at 8 nm); with film_aspect = 20 the
                          same cell has 112,565 tetrahedra (15 s) at a worst element quality
                          (6 sqrt(2) V / l_max^3) of 0.017 instead of 0.031.

LIMITS.  One particle per cell, centred; rectangular (box) particles only; laterally uniform films;
straight-sided surface quadrature (see `surface_quadrature`); tetrahedral meshes only for the
normal orientation.  The builder does not know wavelengths: it is the caller's job to keep the
element sizes below the local wavelength and to make the superstrate buffer thick enough for
`solve_fem`'s probe band (it fits 7 planes between 50 nm above the shell top and 50 nm below the PML).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from dynameta.lazy_import import LazyModule

if TYPE_CHECKING:                                   # pragma: no cover
    from dynameta.optics.ngsolve_layered import OpticalGeometry

ng = LazyModule("ngsolve")                          # imported at first use (dynameta.lazy_import)
occ = LazyModule("netgen.occ")

__all__ = ["FilmLayer", "ParticleSpec", "ParticleOnFilm", "ParticleMeshSpec", "ParticleGeometry",
           "build_particle_on_film", "eps_cf", "surface_quadrature", "sample_field",
           "triangle_rule"]

S = 1e9                                             # nm per metre (the mesh is in nm)
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")   # literal under NGSolve's regex name matching
_RESERVED = ("pml_bot", "pml_top", "substrate", "substrate_near", "substrate_pml", "superstrate",
             "superstrate_around", "superstrate_pml", "particle", "shell")


# =============================================================================================
# declarative spec (metres)
# =============================================================================================
@dataclass(frozen=True)
class FilmLayer:
    """One laterally uniform film (listed bottom -> top above the substrate).  ``maxh_m`` overrides
    `ParticleMeshSpec.maxh_gap_m` for this layer's near-column part (``<name>_in``)."""
    name:         str
    material:     str
    thickness_m:  float
    maxh_m:       Optional[float] = None


@dataclass(frozen=True)
class ParticleSpec:
    """A box ``size_m = (wx, wy, h)`` whose edges are rounded with ``corner_radius_m``, optionally in a
    conformal shell of ``shell_thickness_m`` (``shell_material`` required when it is > 0)."""
    material:           str
    size_m:             Tuple[float, float, float]
    corner_radius_m:    float = 0.0
    shell_thickness_m:  float = 0.0
    shell_material:     Optional[str] = None


@dataclass(frozen=True)
class ParticleOnFilm:
    """Substrate / films / particle / superstrate.  ``period_m=(Px, Py)`` = periodic array cell;
    ``None`` = one isolated particle (lateral PML)."""
    substrate_material:    str
    layers:                Tuple[FilmLayer, ...]
    particle:              ParticleSpec
    superstrate_material:  str = "air"
    period_m:              Optional[Tuple[float, float]] = None


@dataclass(frozen=True)
class ParticleMeshSpec:
    """Meshing controls (metres).  Defaults are chosen for a ~120 nm particle over a few-nm gap at
    near-infrared wavelengths (see the module docstring for the measured cost); ``None`` entries
    take a value that depends on the case (periodic / isolated):

      maxh_superstrate_m   90 nm periodic / 55 nm isolated (air around and above the particle)
      maxh_pml_m           90 nm periodic / 77 nm isolated (top / bottom PML)
      maxh_film_m          12 nm periodic / 14 nm isolated (film parts outside the near column)
      superstrate_buffer_m 350 nm periodic / 300 nm isolated (shell top -> top PML)

    The lateral PML ring regions get the maxh of the band they continue times
    ``lateral_pml_coarsening`` (one factor for every ring region).
    ``film_aspect``: a film part outside the column gets min(maxh_film, max(maxh_in, film_aspect *
    thickness)).  ``grading`` is netgen's mesh-size grading (0 < grading <= 1; smaller = slower
    growth).  ``curve_order`` > 1 curves the mesh (mesh.Curve) after generation."""
    symmetry:                 str = "quarter"
    maxh_gap_m:               float = 3e-9
    maxh_shell_m:             float = 4e-9
    maxh_particle_m:          float = 25e-9
    maxh_substrate_near_m:    float = 10e-9
    maxh_substrate_m:         float = 35e-9
    maxh_superstrate_m:       Optional[float] = None
    maxh_pml_m:               Optional[float] = None
    maxh_film_m:              Optional[float] = None
    film_aspect:              float = 8.0
    grading:                  float = 0.3
    near_margin_m:            float = 14e-9
    substrate_near_depth_m:   float = 30e-9
    substrate_thickness_m:    float = 120e-9
    superstrate_buffer_m:     Optional[float] = None
    pml_thk_m:                float = 300e-9
    lateral_buffer_m:         float = 200e-9
    lateral_pml_thk_m:        float = 250e-9
    lateral_pml_coarsening:   float = 1.4
    curve_order:              int = 1


_CASE_DEFAULTS = {   # (periodic, isolated), metres -- see ParticleMeshSpec
    "maxh_superstrate_m": (90e-9, 55e-9),
    "maxh_pml_m": (90e-9, 77e-9),
    "maxh_film_m": (12e-9, 14e-9),
    "superstrate_buffer_m": (350e-9, 300e-9),
}


@dataclass
class ParticleGeometry:
    """The built cell.  ``geo`` is the `OpticalGeometry` (`solve_fem` accepts it for a periodic cell:
    regions pml_top / pml_bot, z_intervals_nm['superstrate'] = (shell top, PML start),
    ['substrate'] = (-t_sub, 0), period_*_nm = the MESHED (reduced) extent, sym_x / sym_y, n_px / n_py).
    For an isolated cell ``geo`` carries the same fields with period_*_nm = the meshed PHYSICAL
    (non-PML) extent; it is a container there, not something to hand to `solve_fem`.

    z_layer_nm            {layer name: (z_lo, z_hi)} (substrate top is z = 0)
    z_particle_nm         (z_lo, z_hi) of the bare particle;  z_shell_nm: of the shelled envelope
    isolated, symmetry    the case
    half_extent_nm        (X, Y) physical half extent: (Px/2, Py/2) periodic, W/2 + buffer isolated
    pml_regions           {'top': (...), 'bottom': (...), 'lateral': (...)} region names
    pml_box_nm            ((xmin, ymin, zmin), (xmax, ymax, zmax)) of the physical (non-PML) domain
                          for ng.pml.Cartesian -- isolated only (None for a periodic cell)
    layer_top_boundary    {layer name: '<layer>_top'};  substrate_top / particle_surface /
                          shell_surface (None without shell) / contact_boundary: boundary names
    contact_half_extent_nm  half sizes of the flat contact rectangle on ``contact_boundary``
    boundaries            every boundary name in the mesh
    elements_by_region    tetrahedra per region;  mesh_stats: ne, nv, nse, mesh_time_s, maxh_nm"""
    geo:                     "OpticalGeometry"
    spec:                    ParticleOnFilm
    mesh_spec:               ParticleMeshSpec
    isolated:                bool
    symmetry:                str
    z_layer_nm:              Dict[str, Tuple[float, float]]
    z_particle_nm:           Tuple[float, float]
    z_shell_nm:              Tuple[float, float]
    half_extent_nm:          Tuple[float, float]
    pml_regions:             Dict[str, Tuple[str, ...]]
    pml_box_nm:              Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]
    layer_top_boundary:      Dict[str, str]
    substrate_top:           str
    particle_surface:        str
    shell_surface:           Optional[str]
    contact_boundary:        str
    contact_half_extent_nm:  Tuple[float, float]
    boundaries:              Tuple[str, ...]
    elements_by_region:      Dict[str, int] = field(default_factory=dict)
    mesh_stats:              Dict[str, object] = field(default_factory=dict)

    @property
    def mesh(self):
        return self.geo.mesh

    def regions_of(self, material: str) -> Tuple[str, ...]:
        """Region names whose material is ``material`` (raises if none)."""
        out = tuple(r for r, m in self.geo.material_by_region.items() if m == material)
        if not out:
            raise KeyError("no region has material {!r}; materials present: {}".format(
                material, sorted(set(self.geo.material_by_region.values()))))
        return out


# =============================================================================================
# closed forms (any length unit)
# =============================================================================================
def _rounded_box_volume(a: float, b: float, c: float, r: float) -> float:
    """Volume of an a x b x c box with every edge filleted with radius r (spherical corners):
    the Minkowski sum of the inner box (a-2r)(b-2r)(c-2r) with a ball of radius r (Steiner)."""
    p, q, s = a - 2 * r, b - 2 * r, c - 2 * r
    return p * q * s + 2 * (p * q + q * s + p * s) * r + math.pi * (p + q + s) * r ** 2 \
        + 4.0 / 3.0 * math.pi * r ** 3


def _rounded_box_area(a: float, b: float, c: float, r: float) -> float:
    """Surface area of the same rounded box (d volume / d r at a fixed inner box)."""
    p, q, s = a - 2 * r, b - 2 * r, c - 2 * r
    return 2 * (p * q + q * s + p * s) + 2 * math.pi * (p + q + s) * r + 4 * math.pi * r ** 2


# =============================================================================================
# planning (pure Python: validation + every number the mesher needs)
# =============================================================================================
@dataclass
class _Region:
    name: str
    material: str
    role: str
    z: Tuple[float, float]
    maxh: float
    kind: str                       # pml_bot | pml_top | sub | sub_pml | layer | layer_pml |
    #                                 sup_around | sup | sup_pml | particle | shell
    layer: int = -1


@dataclass
class _Plan:
    isolated: bool
    sym: bool
    P: Optional[Tuple[float, float]]
    dom: Tuple[float, float, float, float]
    phys: Tuple[float, float, float, float]
    half: Tuple[float, float]
    col: Tuple[float, float]
    wx: float
    wy: float
    h: float
    rc: float
    ts: float
    z_bot: float
    z_sub: float
    d_near: float
    z_film: float
    z_pb: float
    z_pt: float
    z_st: float
    z_pml: float
    z_top: float
    z_layer: Dict[str, Tuple[float, float]]
    regions: List[_Region]
    maxh: Dict[str, float]
    ms: ParticleMeshSpec


def _pos(name, v):
    if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
        raise ValueError("{} must be a positive finite number, got {!r}".format(name, v))


# Narrowest flat face (nm) left between opposite fillets that the builder accepts.  MEASURED 2026-12-12
# (ngsolve 6.2.2608, the coarse test cells of tests/test_particle_on_film.py, flat width = smallest
# size - 2 corner radius): netgen raised 'Meshing failed!' at 0.016, 0.032 and 0.04 nm (40 nm and
# 80 nm particles, with and without a 4 nm shell) and meshed 0.04 to 0.08 nm and wider, with the
# element count rising steeply below ~1 nm (2.5k tetrahedra at 0.1 x min flat, 9.6k at 0.08 nm).
# Above this bound success still depends on the element size: a 70 nm cube with a 2 nm shell and
# 10 nm shell elements failed at 0.1 nm -- there netgen ended the Python process (exit code 127)
# instead of raising -- while the same particle meshes in an isolated cell with 12 / 6 nm particle /
# shell elements (24k tetrahedra, 5 s).  build_particle_on_film re-raises a netgen failure with the
# particle's numbers; a process exit cannot be caught.
_MIN_FLAT_NM = 0.05


def _check_name(kind, s):
    if not (isinstance(s, str) and _NAME_RE.match(s)):
        raise ValueError("{} {!r} must be a non-empty identifier ([A-Za-z][A-Za-z0-9_]*): it becomes "
                         "part of mesh region / boundary names, which NGSolve matches as regular "
                         "expressions".format(kind, s))


def _resolve(ms: ParticleMeshSpec, key: str, isolated: bool) -> float:
    v = getattr(ms, key)
    return _CASE_DEFAULTS[key][1 if isolated else 0] if v is None else v


def _plan(spec: ParticleOnFilm, ms: ParticleMeshSpec) -> _Plan:
    """Validate the spec and compute every dimension (nm), region and maxh.  Raises ValueError with
    the offending value and what to change."""
    if not isinstance(spec, ParticleOnFilm):
        raise TypeError("spec must be a ParticleOnFilm, got {}".format(type(spec).__name__))
    if not isinstance(ms, ParticleMeshSpec):
        raise TypeError("mesh_spec must be a ParticleMeshSpec, got {}".format(type(ms).__name__))
    if ms.symmetry not in ("none", "quarter"):
        raise ValueError("ParticleMeshSpec.symmetry must be 'none' or 'quarter', got {!r}"
                         .format(ms.symmetry))
    isolated = spec.period_m is None
    for m_name in ("substrate_material", "superstrate_material"):
        if not (isinstance(getattr(spec, m_name), str) and getattr(spec, m_name)):
            raise ValueError("ParticleOnFilm.{} must be a non-empty material name".format(m_name))
    p = spec.particle
    if not (isinstance(p.material, str) and p.material):
        raise ValueError("ParticleSpec.material must be a non-empty material name")
    if len(tuple(p.size_m)) != 3:
        raise ValueError("ParticleSpec.size_m must be (wx, wy, h), got {!r}".format(p.size_m))
    for k, v in zip(("wx", "wy", "h"), p.size_m):
        _pos("ParticleSpec.size_m " + k, v)
    wx, wy, h = (float(v) * S for v in p.size_m)
    rc = float(p.corner_radius_m) * S
    ts = float(p.shell_thickness_m) * S
    if not (math.isfinite(rc) and rc >= 0):
        raise ValueError("ParticleSpec.corner_radius_m must be >= 0, got {!r}".format(p.corner_radius_m))
    if rc >= 0.5 * min(wx, wy, h):
        raise ValueError(
            "ParticleSpec.corner_radius_m = {:.4g} nm must be smaller than half the smallest particle "
            "dimension ({:.4g} nm): at or above it the fillets of opposite edges meet or overlap and "
            "OCC cannot build the rounded box. Reduce the radius.".format(rc, 0.5 * min(wx, wy, h)))
    flat = min(wx, wy, h) - 2.0 * rc
    if flat < _MIN_FLAT_NM * (1.0 - 1e-9):        # (round-off: the bound itself is accepted)
        raise ValueError(
            "ParticleSpec.corner_radius_m = {:.6g} nm leaves flat faces only {:.3g} nm wide between "
            "opposite fillets (smallest dimension {:.4g} nm); netgen cannot mesh flat faces narrower than "
            "~{} nm (it stops with 'Meshing failed!'). Use corner_radius_m <= {:.6g} nm: for a near-sphere, "
            "half the smallest dimension minus {} nm, with particle and shell maxh of a few nm"
            .format(rc, flat, min(wx, wy, h), _MIN_FLAT_NM, 0.5 * (min(wx, wy, h) - _MIN_FLAT_NM),
                    0.5 * _MIN_FLAT_NM))
    if not (math.isfinite(ts) and ts >= 0):
        raise ValueError("ParticleSpec.shell_thickness_m must be >= 0, got {!r}"
                         .format(p.shell_thickness_m))
    if ts > 0 and not (isinstance(p.shell_material, str) and p.shell_material):
        raise ValueError("ParticleSpec.shell_thickness_m = {:.4g} nm but shell_material is not given: "
                         "name the shell's material (or set the thickness to 0)".format(ts))
    if ts == 0 and p.shell_material is not None:
        raise ValueError("ParticleSpec.shell_material = {!r} but shell_thickness_m = 0: give the shell "
                         "a thickness or drop shell_material".format(p.shell_material))

    names = []
    for L in spec.layers:
        if not isinstance(L, FilmLayer):
            raise TypeError("layers must be FilmLayer instances, got {}".format(type(L).__name__))
        _check_name("FilmLayer.name", L.name)
        if not (isinstance(L.material, str) and L.material):
            raise ValueError("FilmLayer {!r}: material must be a non-empty name".format(L.name))
        _pos("FilmLayer {!r} thickness_m".format(L.name), L.thickness_m)
        if L.maxh_m is not None:
            _pos("FilmLayer {!r} maxh_m".format(L.name), L.maxh_m)
        names.append(L.name)
    if len(set(names)) != len(names):
        raise ValueError("FilmLayer names must be unique, got {}".format(names))

    for k in ("maxh_gap_m", "maxh_shell_m", "maxh_particle_m", "maxh_substrate_near_m",
              "maxh_substrate_m", "film_aspect", "near_margin_m", "substrate_near_depth_m",
              "substrate_thickness_m", "pml_thk_m", "lateral_pml_coarsening"):
        _pos("ParticleMeshSpec." + k, getattr(ms, k))
    for k in _CASE_DEFAULTS:
        if getattr(ms, k) is not None:
            _pos("ParticleMeshSpec." + k, getattr(ms, k))
    if not (0 < ms.grading <= 1):
        raise ValueError("ParticleMeshSpec.grading must be in (0, 1], got {!r}".format(ms.grading))
    if not (isinstance(ms.curve_order, int) and ms.curve_order >= 1):
        raise ValueError("ParticleMeshSpec.curve_order must be an int >= 1, got {!r}"
                         .format(ms.curve_order))
    if ms.substrate_near_depth_m >= ms.substrate_thickness_m:
        raise ValueError("ParticleMeshSpec.substrate_near_depth_m ({:.4g} nm) must be smaller than "
                         "substrate_thickness_m ({:.4g} nm)".format(ms.substrate_near_depth_m * S,
                                                                   ms.substrate_thickness_m * S))

    Wx, Wy = wx + 2 * ts, wy + 2 * ts
    cx, cy = 0.5 * Wx + ms.near_margin_m * S, 0.5 * Wy + ms.near_margin_m * S
    sym = ms.symmetry == "quarter"
    if isolated:
        _pos("ParticleMeshSpec.lateral_buffer_m", ms.lateral_buffer_m)
        _pos("ParticleMeshSpec.lateral_pml_thk_m", ms.lateral_pml_thk_m)
        if ms.lateral_buffer_m <= ms.near_margin_m:
            raise ValueError(
                "ParticleMeshSpec.lateral_buffer_m ({:.4g} nm) must exceed near_margin_m ({:.4g} nm): "
                "the finely meshed near column must lie inside the physical (non-PML) box"
                .format(ms.lateral_buffer_m * S, ms.near_margin_m * S))
        X, Y = 0.5 * Wx + ms.lateral_buffer_m * S, 0.5 * Wy + ms.lateral_buffer_m * S
        Xt, Yt = X + ms.lateral_pml_thk_m * S, Y + ms.lateral_pml_thk_m * S
        dom = (0.0, Xt, 0.0, Yt) if sym else (-Xt, Xt, -Yt, Yt)
        phys = (0.0, X, 0.0, Y) if sym else (-X, X, -Y, Y)
        half = (X, Y)
        P = None
    else:
        if len(tuple(spec.period_m)) != 2:
            raise ValueError("ParticleOnFilm.period_m must be (Px, Py) or None, got {!r}"
                             .format(spec.period_m))
        for k, v in zip(("Px", "Py"), spec.period_m):
            _pos("ParticleOnFilm.period_m " + k, v)
        Px, Py = (float(v) * S for v in spec.period_m)
        if Px < Wx or Py < Wy:
            raise ValueError(
                "period ({:.4g} x {:.4g} nm) is smaller than the shelled particle ({:.4g} x {:.4g} nm): "
                "neighbouring particles would overlap".format(Px, Py, Wx, Wy))
        tol = 1e-6 * max(Px, Py)
        if 0.5 * Px - cx <= tol or 0.5 * Py - cy <= tol:
            raise ValueError(
                "period ({:.4g} x {:.4g} nm) is too small for the near column (half width {:.4g} x "
                "{:.4g} nm = shelled half width + near_margin {:.4g} nm): the column must end strictly "
                "inside the half period. Reduce ParticleMeshSpec.near_margin_m or enlarge the period"
                .format(Px, Py, cx, cy, ms.near_margin_m * S))
        P = (Px, Py)
        dom = (0.0, 0.5 * Px, 0.0, 0.5 * Py) if sym else (0.0, Px, 0.0, Py)
        phys = dom
        half = (0.5 * Px, 0.5 * Py)

    z_sub = -ms.substrate_thickness_m * S
    z_bot = z_sub - ms.pml_thk_m * S
    d_near = ms.substrate_near_depth_m * S
    z = 0.0
    z_layer: Dict[str, Tuple[float, float]] = {}
    for L in spec.layers:
        z_layer[L.name] = (z, z + L.thickness_m * S)
        z += L.thickness_m * S
    z_film = z
    z_pb = z_film + ts
    z_pt = z_pb + h
    z_st = z_pt + ts
    z_pml = z_st + _resolve(ms, "superstrate_buffer_m", isolated) * S
    z_top = z_pml + ms.pml_thk_m * S

    co = ms.lateral_pml_coarsening
    h_sup = _resolve(ms, "maxh_superstrate_m", isolated) * S
    h_pml = _resolve(ms, "maxh_pml_m", isolated) * S
    h_film = _resolve(ms, "maxh_film_m", isolated) * S
    sub_m, sup_m = spec.substrate_material, spec.superstrate_material
    R: List[_Region] = []
    R.append(_Region("pml_bot", sub_m, "pml", (z_bot, z_sub), h_pml, "pml_bot"))
    R.append(_Region("substrate_near", sub_m, "substrate", (-d_near, 0.0), ms.maxh_substrate_near_m * S,
                     "sub"))
    R.append(_Region("substrate", sub_m, "substrate", (z_sub, 0.0), ms.maxh_substrate_m * S, "sub"))
    if isolated:
        R.append(_Region("substrate_pml", sub_m, "pml", (z_sub, 0.0), ms.maxh_substrate_m * S * co,
                         "sub_pml"))
    for j, L in enumerate(spec.layers):
        zl = z_layer[L.name]
        h_in = (L.maxh_m if L.maxh_m is not None else ms.maxh_gap_m) * S
        h_out = min(h_film, max(h_in, ms.film_aspect * L.thickness_m * S))
        R.append(_Region(L.name + "_in", L.material, "layer", zl, h_in, "layer", j))
        R.append(_Region(L.name + "_out", L.material, "layer", zl, h_out, "layer", j))
        if isolated:
            R.append(_Region(L.name + "_pml", L.material, "pml", zl, h_out * co, "layer_pml", j))
    R.append(_Region("particle", p.material, "inclusion", (z_pb, z_pt), ms.maxh_particle_m * S,
                     "particle"))
    if ts > 0:
        R.append(_Region("shell", p.shell_material, "inclusion", (z_film, z_st), ms.maxh_shell_m * S,
                         "shell"))
    R.append(_Region("superstrate_around", sup_m, "superstrate", (z_film, z_st), h_sup, "sup_around"))
    R.append(_Region("superstrate", sup_m, "superstrate", (z_st, z_pml), h_sup, "sup"))
    if isolated:
        R.append(_Region("superstrate_pml", sup_m, "pml", (z_film, z_pml), h_sup * co, "sup_pml"))
    R.append(_Region("pml_top", sup_m, "pml", (z_pml, z_top), h_pml, "pml_top"))

    # every region / boundary name must be unique (a layer named e.g. 'substrate' would collide)
    rnames = [r.name for r in R]
    bnames = [n + "_top" for n in names] + [n + "_top_pml" for n in names] + list(_BOUNDARY_FIXED)
    clash = sorted({n for n in rnames if rnames.count(n) > 1}
                   | {n for n in bnames if bnames.count(n) > 1})
    if clash:
        raise ValueError("FilmLayer names {} produce region/boundary names that collide with the "
                         "builder's own ({}); rename the layer(s). Reserved region names: {}"
                         .format(names, clash, ", ".join(_RESERVED)))
    return _Plan(isolated=isolated, sym=sym, P=P, dom=dom, phys=phys, half=half, col=(cx, cy),
                 wx=wx, wy=wy, h=h, rc=rc, ts=ts, z_bot=z_bot, z_sub=z_sub, d_near=d_near,
                 z_film=z_film, z_pb=z_pb, z_pt=z_pt, z_st=z_st, z_pml=z_pml, z_top=z_top,
                 z_layer=z_layer, regions=R, maxh={r.name: r.maxh for r in R}, ms=ms)


_BOUNDARY_FIXED = ("substrate_top", "substrate_top_pml", "particle_surface", "shell_surface",
                   "sym_x", "sym_y", "outer", "interior", "periodic_x_lo", "periodic_x_hi",
                   "periodic_y_lo", "periodic_y_hi")


# =============================================================================================
# OCC construction + meshing
# =============================================================================================
def _box(xa, xb, ya, yb, za, zb):
    return occ.Box(occ.Pnt(xa, ya, za), occ.Pnt(xb, yb, zb))


def _rounded(xa, xb, ya, yb, za, zb, r):
    b = _box(xa, xb, ya, yb, za, zb)
    return b.MakeFillet(b.edges, r) if r > 0 else b


def _solids(pl: _Plan):
    """[(solid, region name)] for every OCC solid of the cell, before Glue."""
    X0, X1, Y0, Y1 = pl.dom
    x0, x1, y0, y1 = pl.phys
    zlo, zhi = pl.z_bot - 1.0, pl.z_top + 1.0
    full_periodic = (pl.P is not None) and not pl.sym

    def place(factory):
        """The centred solid `factory()` in the meshed domain: clipped to it, and for the full
        periodic cell unioned with its (+Px, +Py) translates (each also clipped), so a feature centred
        at the origin appears as its four corner quarters."""
        if not full_periodic:
            return list((factory() * _box(X0, X1, Y0, Y1, zlo, zhi)).solids)
        Px, Py = pl.P
        out = []
        for dx in (0.0, Px):
            for dy in (0.0, Py):
                s = factory()                       # fresh per translate: Move must not alias
                if dx or dy:
                    s = s.Move(occ.Vec(dx, dy, 0.0))
                out.extend((s * _box(0.0, Px, 0.0, Py, zlo, zhi)).solids)
        return out

    cx, cy = pl.col

    def column(za, zb):
        return place(lambda: _box(-cx, cx, -cy, cy, za, zb))

    def minus(shape, pieces):
        for q in pieces:
            shape = shape - q
        return list(shape.solids)

    def particle():
        return _rounded(-0.5 * pl.wx, 0.5 * pl.wx, -0.5 * pl.wy, 0.5 * pl.wy, pl.z_pb, pl.z_pt, pl.rc)

    def envelope():                               # the shelled particle's outer surface
        if pl.ts <= 0:
            return particle()
        Wx, Wy = pl.wx + 2 * pl.ts, pl.wy + 2 * pl.ts
        return _rounded(-0.5 * Wx, 0.5 * Wx, -0.5 * Wy, 0.5 * Wy, pl.z_film, pl.z_st, pl.rc + pl.ts)

    out = []
    for r in pl.regions:
        za, zb = r.z
        if r.kind in ("pml_bot", "pml_top"):
            pcs = [_box(X0, X1, Y0, Y1, za, zb)]
        elif r.name == "substrate_near":
            pcs = column(za, zb)
        elif r.name == "substrate":
            pcs = minus(_box(x0, x1, y0, y1, za, zb), column(-pl.d_near, 0.0))
        elif r.kind == "layer" and r.name.endswith("_in"):
            pcs = column(za, zb)
        elif r.kind == "layer":
            pcs = minus(_box(x0, x1, y0, y1, za, zb), column(za, zb))
        elif r.kind in ("sub_pml", "layer_pml", "sup_pml"):
            pcs = minus(_box(X0, X1, Y0, Y1, za, zb), [_box(x0, x1, y0, y1, za, zb)])
        elif r.kind == "particle":
            pcs = place(particle)
        elif r.kind == "shell":
            pcs = place(lambda: envelope() - particle())
        elif r.kind == "sup_around":
            pcs = minus(_box(x0, x1, y0, y1, za, zb), place(envelope))
        elif r.kind == "sup":
            pcs = [_box(x0, x1, y0, y1, za, zb)]
        else:                                     # pragma: no cover (plan and builder out of step)
            raise AssertionError(r.kind)
        if not pcs:
            raise RuntimeError("region {!r} came out empty in the OCC construction".format(r.name))
        for s in pcs:
            s.name = r.name
            out.append(s)
    return out


# stack level of the band kinds that meet at horizontal interfaces (None = from the layer index /
# the number of layers)
_BAND_LEVEL = {"sub": -1, "sub_pml": -1, "layer": None, "layer_pml": None, "sup_around": None,
               "sup_pml": None}


def _classify_faces(glued, pl: _Plan, layer_names: Sequence[str]) -> None:
    """Name every face of the glued shape (see the module docstring) from the solids it bounds;
    exterior faces from their plane.  Names are set in place (``face.name``)."""
    kind = {r.name: (r.kind, r.layer) for r in pl.regions}
    last = len(layer_names) - 1
    owners: Dict[object, List[str]] = {}
    for s in glued.solids:
        for f in s.faces:
            owners.setdefault(f, []).append(s.name)
    X0, X1, Y0, Y1 = pl.dom
    tol = 1e-6 * max(X1 - X0, Y1 - Y0, pl.z_top - pl.z_bot)
    full_periodic = (pl.P is not None) and not pl.sym

    def top_of(k, pml):
        if k[0] in ("sub", "sub_pml"):
            return "substrate_top_pml" if pml else "substrate_top"
        return layer_names[k[1]] + ("_top_pml" if pml else "_top")

    def name_pair(a, b):
        ka, kb = kind[a], kind[b]
        kinds = {ka[0], kb[0]}
        if kinds == {"particle", "shell"}:
            return "particle_surface"
        for body, surf in (("particle", "particle_surface"), ("shell", "shell_surface")):
            if body in kinds:
                other = kb if ka[0] == body else ka
                if other[0] == "sub" or (other[0] == "layer" and other[1] == last):
                    return top_of(other, False)         # flat contact face on the film / substrate
                return surf
        # a horizontal stack interface joins two ADJACENT bands (substrate = level -1, layer j = j,
        # the air beside the particle = n_layers), both inside or both in the lateral PML ring;
        # every other pair (column walls, ring walls, PML slabs, air / air) is 'interior'
        if ka[0] not in _BAND_LEVEL or kb[0] not in _BAND_LEVEL:
            return "interior"
        la, lb = (_BAND_LEVEL[k[0]] if _BAND_LEVEL[k[0]] is not None else
                  (k[1] if k[0].startswith("layer") else len(layer_names)) for k in (ka, kb))
        in_ring = ka[0].endswith("_pml")
        if abs(la - lb) != 1 or in_ring != kb[0].endswith("_pml"):
            return "interior"
        return top_of(ka if la < lb else kb, in_ring)

    for f in glued.faces:
        own = owners.get(f)
        if own is None:                           # pragma: no cover (every face bounds a solid)
            raise RuntimeError("glued face at {} bounds no solid".format(tuple(f.center)))
        if len(own) == 1:
            c = f.center
            if abs(c.x - X0) < tol or abs(c.x - X1) < tol:
                if pl.sym and (pl.P is not None or abs(c.x - X0) < tol):
                    nm = "sym_x"
                elif full_periodic:
                    nm = "periodic_x_lo" if abs(c.x - X0) < tol else "periodic_x_hi"
                else:
                    nm = "outer"
            elif abs(c.y - Y0) < tol or abs(c.y - Y1) < tol:
                if pl.sym and (pl.P is not None or abs(c.y - Y0) < tol):
                    nm = "sym_y"
                elif full_periodic:
                    nm = "periodic_y_lo" if abs(c.y - Y0) < tol else "periodic_y_hi"
                else:
                    nm = "outer"
            elif abs(c.z - pl.z_bot) < tol or abs(c.z - pl.z_top) < tol:
                nm = "outer"
            else:
                raise RuntimeError("exterior face at {} is not on the domain boundary: the OCC "
                                   "construction left a gap".format(tuple(c)))
        elif len(own) == 2:
            nm = name_pair(*own)
        else:                                     # pragma: no cover
            raise RuntimeError("face bounds {} solids: {}".format(len(own), own))
        f.name = nm


def _expected_boundaries(pl: _Plan, layer_names: Sequence[str]) -> set:
    exp = {"substrate_top", "particle_surface", "outer", "interior"}
    exp |= {n + "_top" for n in layer_names}
    if pl.ts > 0:
        exp.add("shell_surface")
    if pl.sym:
        exp |= {"sym_x", "sym_y"}
    elif pl.P is not None:
        exp |= {"periodic_x_lo", "periodic_x_hi", "periodic_y_lo", "periodic_y_hi"}
    if pl.isolated:
        exp.add("substrate_top_pml")
        exp |= {n + "_top_pml" for n in layer_names}
    return exp


def _generate_mesh(geom, maxh: float, grading: float):
    """The one netgen meshing call (a seam the tests use to check the error path)."""
    return geom.GenerateMesh(maxh=maxh, grading=grading)


def build_particle_on_film(spec: ParticleOnFilm,
                           mesh_spec: Optional[ParticleMeshSpec] = None) -> ParticleGeometry:
    """Build and mesh the cell described by ``spec`` (see the module docstring for the layout and
    the region / boundary names).  Cost: dominated by netgen's volume meshing, ~linear in the element
    count (the reference cells, ~1e5 tetrahedra, take tens of seconds; see mesh_stats)."""
    from dynameta.optics.ngsolve_layered import (OpticalGeometry, _assert_periodic_complete,
                                                 _identify_periodic)
    ms = mesh_spec if mesh_spec is not None else ParticleMeshSpec()
    pl = _plan(spec, ms)
    layer_names = [L.name for L in spec.layers]
    t0 = time.perf_counter()
    glued = occ.Glue(_solids(pl))
    n_px = n_py = 0
    if pl.P is not None and not pl.sym:
        n_px, n_py = _identify_periodic(glued, pl.P[0], pl.P[1])
    _classify_faces(glued, pl, layer_names)
    for s in glued.solids:                        # per-solid maxh on the GLUED shape (F-23)
        s.maxh = pl.maxh[s.name]
    geom = occ.OCCGeometry(glued)
    try:
        ngmesh = _generate_mesh(geom, max(pl.maxh.values()), ms.grading)
    except Exception as exc:                      # netgen's NgException carries no context of its own
        raise RuntimeError(
            "netgen could not mesh the particle-on-film cell ({}: {}). Particle {:.4g} x {:.4g} x {:.4g} nm, "
            "corner radius {:.4g} nm (flat faces {:.3g} nm wide), shell {:.4g} nm, shell maxh {:.4g} nm, "
            "gap maxh {:.4g} nm. Usual causes: flat faces between fillets narrower than ~0.1 nm (reduce "
            "corner_radius_m or refine maxh_shell_m / maxh_particle_m), or film layers / a shell much "
            "thinner than their maxh".format(type(exc).__name__, str(exc).strip(), pl.wx, pl.wy, pl.h, pl.rc,
                                             min(pl.wx, pl.wy, pl.h) - 2 * pl.rc, pl.ts, ms.maxh_shell_m * S,
                                             ms.maxh_gap_m * S)) from exc
    mesh = ng.Mesh(ngmesh)
    if pl.P is not None and not pl.sym:
        _assert_periodic_complete(mesh, pl.P[0], pl.P[1])
    if ms.curve_order > 1:
        mesh.Curve(ms.curve_order)
    t_mesh = time.perf_counter() - t0

    # ---- post-build gates: names and regions exactly as planned ----
    exp_b = _expected_boundaries(pl, layer_names)
    got_b = set(mesh.GetBoundaries())
    if got_b != exp_b:
        raise RuntimeError("boundary names of the built mesh {} differ from the planned set {} "
                           "(missing {}, unexpected {})".format(sorted(got_b), sorted(exp_b),
                                                                sorted(exp_b - got_b),
                                                                sorted(got_b - exp_b)))
    mats = list(mesh.GetMaterials())
    e3 = ngmesh.Elements3D().NumPy()
    dom_count = np.bincount(np.asarray(e3["index"]), minlength=len(mats) + 1)[1:]
    by_region: Dict[str, int] = {}
    for nm_, c in zip(mats, dom_count):
        by_region[nm_] = by_region.get(nm_, 0) + int(c)
    planned = {r.name for r in pl.regions}
    if set(by_region) != planned or any(v == 0 for v in by_region.values()):
        raise RuntimeError("mesh regions {} differ from the planned set {} or are empty"
                           .format(by_region, sorted(planned)))
    e2 = ngmesh.Elements2D().NumPy()
    used_fd = np.unique(np.asarray(e2["index"]))
    names_with_elements = {ngmesh.FaceDescriptor(int(i)).bcname for i in used_fd}
    if names_with_elements != exp_b:
        raise RuntimeError("boundary names without surface elements: {}"
                           .format(sorted(exp_b - names_with_elements)))

    R = {r.name: r for r in pl.regions}
    geo = OpticalGeometry(
        mesh=mesh,
        z_intervals_nm={r.name: r.z for r in pl.regions},
        period_x_nm=pl.phys[1] - pl.phys[0],        # meshed (reduced) extent; isolated: physical
        period_y_nm=pl.phys[3] - pl.phys[2],
        z_super_interface_nm=pl.z_pml, z_sub_interface_nm=pl.z_sub,
        material_by_region={r.name: r.material for r in pl.regions},
        role_by_region={r.name: r.role for r in pl.regions},
        n_px=n_px, n_py=n_py, sym_x=pl.sym, sym_y=pl.sym)
    if pl.isolated:
        X, Y = pl.half
        pml_box = ((-X, -Y, pl.z_sub), (X, Y, pl.z_pml))
        lateral = tuple(r.name for r in pl.regions if r.role == "pml" and r.name.endswith("_pml"))
    else:
        pml_box, lateral = None, ()
    rs = pl.rc + pl.ts
    contact = (0.5 * (pl.wx + 2 * pl.ts) - rs, 0.5 * (pl.wy + 2 * pl.ts) - rs)
    return ParticleGeometry(
        geo=geo, spec=spec, mesh_spec=ms, isolated=pl.isolated, symmetry=ms.symmetry,
        z_layer_nm=dict(pl.z_layer), z_particle_nm=(pl.z_pb, pl.z_pt), z_shell_nm=(pl.z_film, pl.z_st),
        half_extent_nm=pl.half,
        pml_regions={"top": ("pml_top",), "bottom": ("pml_bot",), "lateral": lateral},
        pml_box_nm=pml_box,
        layer_top_boundary={n: n + "_top" for n in layer_names},
        substrate_top="substrate_top", particle_surface="particle_surface",
        shell_surface="shell_surface" if pl.ts > 0 else None,
        contact_boundary=(layer_names[-1] + "_top") if layer_names else "substrate_top",
        contact_half_extent_nm=contact,
        boundaries=tuple(sorted(got_b)), elements_by_region=by_region,
        mesh_stats={"ne": mesh.ne, "nv": mesh.nv, "nse": int(len(e2)), "mesh_time_s": t_mesh,
                    "maxh_nm": {k: R[k].maxh for k in R}, "grading": ms.grading})


# =============================================================================================
# permittivity
# =============================================================================================
def eps_cf(geometry, eps_by_material: Mapping[str, object]):
    """Piecewise permittivity CoefficientFunction over the regions of ``geometry`` (a
    ParticleGeometry or an OpticalGeometry): each region takes ``eps_by_material[its material]``,
    either a NUMBER (the caller evaluates the materials at the wavelength) or a SCALAR ngsolve
    CoefficientFunction (dim 1, e.g. a graded permittivity), used as given.  A tensor
    CoefficientFunction is refused: mesh.MaterialCF would silently mix dimensions -- assemble an
    anisotropic eps yourself.  PML regions carry their physical eps (the stretch is applied by
    SetPML).  Raises if a material of the mesh is missing."""
    geo = geometry.geo if isinstance(geometry, ParticleGeometry) else geometry
    mbr = geo.material_by_region
    mats = list(dict.fromkeys(geo.mesh.GetMaterials()))
    unknown = [r for r in mats if r not in mbr]
    if unknown:
        raise ValueError("mesh regions {} have no entry in material_by_region".format(unknown))
    missing = sorted({mbr[r] for r in mats if mbr[r] not in eps_by_material})
    if missing:
        raise KeyError("eps_by_material has no value for material(s) {} (given: {})"
                       .format(missing, sorted(eps_by_material)))
    vals = {}
    for r in mats:
        v = eps_by_material[mbr[r]]
        if isinstance(v, ng.CoefficientFunction):
            if v.dim != 1:
                raise ValueError("eps_by_material[{!r}] is a CoefficientFunction of dimension {}; eps_cf takes "
                                 "numbers or SCALAR CoefficientFunctions only (assemble an anisotropic eps "
                                 "yourself)".format(mbr[r], v.dim))
            vals[r] = v
            continue
        try:
            vals[r] = complex(v)
        except (TypeError, ValueError):
            raise TypeError("eps_by_material[{!r}] must be a number or a scalar ngsolve CoefficientFunction, "
                            "got {}".format(mbr[r], type(v).__name__)) from None
    return geo.mesh.MaterialCF(vals)


# =============================================================================================
# surface quadrature
# =============================================================================================
# symmetric Gauss rules on the triangle: (degree, barycentric points (n, 3), weights summing to 1)
def _orbit3(a, w):
    b = 1.0 - 2.0 * a
    return [(a, a, b), (a, b, a), (b, a, a)], [w] * 3


def _rules():
    rules = {1: (np.array([[1 / 3, 1 / 3, 1 / 3]]), np.array([1.0]))}
    p, w = _orbit3(1.0 / 6.0, 1.0 / 3.0)                    # degree 2 (3 points)
    rules[2] = (np.array(p), np.array(w))
    p1, w1 = _orbit3(0.445948490915965, 0.223381589678011)  # degree 4 (Dunavant, 6 points)
    p2, w2 = _orbit3(0.091576213509771, 0.109951743655322)
    rules[4] = (np.array(p1 + p2), np.array(w1 + w2))
    p1, w1 = _orbit3(0.470142064105115, 0.132394152788506)  # degree 5 (7 points)
    p2, w2 = _orbit3(0.101286507323456, 0.125939180544827)
    rules[5] = (np.array([[1 / 3, 1 / 3, 1 / 3]] + p1 + p2), np.array([0.225] + w1 + w2))
    return rules


_TRI_RULES = _rules()


def triangle_rule(order: int) -> Tuple[np.ndarray, np.ndarray]:
    """(barycentric points (n, 3), weights (n,) summing to 1) of the smallest symmetric Gauss rule
    exact for polynomials of degree ``order`` (1, 2, 4, 5 available; 3 uses the degree-4 rule)."""
    if not isinstance(order, (int, np.integer)) or order < 1 or order > 5:
        raise ValueError("triangle_rule order must be an int in 1..5, got {!r}".format(order))
    deg = min(d for d in _TRI_RULES if d >= order)
    b, w = _TRI_RULES[deg]
    return b.copy(), w.copy()


def _selector(sel, valid: Sequence[str], what: str, mbr: Optional[Mapping[str, str]]) -> set:
    toks = sel.split("|") if isinstance(sel, str) else list(sel)
    toks = [t for t in toks if t]
    if not toks:
        raise ValueError("{} is empty".format(what))
    if mbr is not None:                            # material names -> their regions
        mats = set(mbr.values())
        bad = [t for t in toks if t not in mats]
        if bad:
            raise ValueError("{}: unknown material(s) {}; materials: {}".format(what, bad, sorted(mats)))
        return {r for r, m in mbr.items() if m in toks}
    bad = [t for t in toks if t not in valid]
    if bad:
        raise ValueError("{}: unknown region(s) {}; regions: {}".format(what, bad, sorted(set(valid))))
    return set(toks)


def surface_quadrature(mesh, boundary: Union[str, Sequence[str]], *, order: int = 2,
                       from_material=None, to_material=None,
                       material_by_region: Optional[Mapping[str, str]] = None):
    """Quadrature of the boundary ``boundary`` (one name, "a|b", or a sequence of names -- EXACT
    names, not regexes) of a tetrahedral ngsolve mesh.

    Returns ``(points_nm (N, 3), weights_nm2 (N,), normals (N, 3))`` with N = triangles x rule
    points: sum_k w_k f(p_k) approximates the surface integral of f.  The rule is the symmetric Gauss
    rule of `triangle_rule(order)` on each FLAT triangle spanned by the element's three vertices, so it
    is exact for polynomials of degree ``order`` on flat faces (order 1: linear, 2: quadratic, up
    to 5).  Normals are the unit facet normals, repeated for every point of a triangle.

    Orientation.  With ``from_material`` and ``to_material`` (region names, "a|b" or sequences; or,
    when ``material_by_region`` is given, MATERIAL names expanded to all their regions; the two groups
    must not overlap) every normal points from the first group into the second; a triangle whose two
    sides are not one region of each group (or an exterior triangle) raises with its location.
    Without them, normals point out of the region netgen records as the face's ``domin`` (outward on
    the domain boundary); a triangle that ``domin`` does not touch raises (a mesh whose face
    descriptors disagree with its elements).  The side is
    decided TOPOLOGICALLY, not by nudging points: each triangle is matched to the tetrahedra that
    have it as a face, and the normal is turned away from the opposite vertex of the tetrahedron on
    the "from" side -- exact for any valid mesh, with no tolerance that a thin (1 nm) layer or a
    curved element could defeat.

    FIRST-ORDER GEOMETRY.  The vertices lie on the true surface, but the triangles are straight even
    if the mesh was curved (mesh.Curve).  On a convex fillet of radius R meshed with edge length h:
    the points lie up to h^2 / (8 R) INSIDE the body (0.2 nm for h = 4 nm on the 9.2 nm outer shell
    fillet of the reference particle), the summed area is short by O(h^2 / R^2) on the fillet (MEASURED
    2026-12-12: -0.21 % of the whole particle / shell area on the default reference mesh, -0.5 % /
    -1.0 % on the 10 nm test mesh), and the
    facet normal differs from the true normal at a point by up to ~h / (2 R) rad.  On a straight-sided
    (curve_order = 1) mesh the triangles ARE the element faces, so a field evaluated at the points is
    the field on the mesh's own interface; on a curved mesh evaluate one-sided quantities a nudge
    larger than h^2 / (8 R) away along the normal.

    Cost: O(N_surface + N_tet log N_tet) numpy work (one sort of all tetrahedron faces when an
    orientation is needed), no Python loop over elements."""
    ngm = mesh.ngmesh
    X = np.asarray(ngm.Coordinates(), dtype=float)
    e2 = ngm.Elements2D().NumPy()
    fd = np.asarray(e2["index"])
    want = set(boundary.split("|") if isinstance(boundary, str) else boundary)
    fds = np.unique(fd)
    fd_name = {int(i): ngm.FaceDescriptor(int(i)).bcname for i in fds}
    all_names = set(fd_name.values())
    bad = sorted(want - all_names)
    if bad or not want:
        raise ValueError("unknown boundary name(s) {}; boundaries: {}".format(bad, sorted(all_names)))
    sel_fd = np.array([i for i in fds if fd_name[int(i)] in want], dtype=fd.dtype)
    sel = np.isin(fd, sel_fd)
    if np.any(np.asarray(e2["type"])[sel] != 10):
        raise NotImplementedError("surface_quadrature supports triangular surface elements only")
    tri = np.asarray(e2["nodes"])[sel, :3].astype(np.int64) - 1
    v0, v1, v2 = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    area2 = np.linalg.norm(cr, axis=1)
    if np.any(area2 <= 0):
        raise RuntimeError("degenerate (zero-area) surface triangle on {}".format(sorted(want)))
    nrm = cr / area2[:, None]

    if (from_material is None) != (to_material is None):
        raise ValueError("give both from_material and to_material, or neither")
    mats = list(mesh.GetMaterials())
    e3 = ngm.Elements3D().NumPy()
    if np.any(np.asarray(e3["type"]) != 20):
        raise NotImplementedError("surface_quadrature orients normals on tetrahedral meshes only")
    tet = np.asarray(e3["nodes"])[:, :4].astype(np.int64) - 1
    dom = np.asarray(e3["index"]).astype(np.int64)       # 1-based region slot
    nv = X.shape[0]
    if float(nv + 1) ** 3 >= 2.0 ** 62:
        raise NotImplementedError("mesh too large for the int64 face keys ({} vertices)".format(nv))
    loc = ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 3, 1), (1, 2, 3, 0))   # (face vertices, opposite)
    faces = np.concatenate([np.sort(tet[:, list(f[:3])], axis=1) for f in loc])
    opp = np.concatenate([tet[:, f[3]] for f in loc])
    tdom = np.tile(dom, 4)
    base = np.int64(nv + 1)
    fkey = (faces[:, 0] * base + faces[:, 1]) * base + faces[:, 2]
    order_ = np.argsort(fkey, kind="stable")
    fkey, opp, tdom = fkey[order_], opp[order_], tdom[order_]
    st = np.sort(tri, axis=1)
    skey = (st[:, 0] * base + st[:, 1]) * base + st[:, 2]
    lo = np.searchsorted(fkey, skey, side="left")
    hi = np.searchsorted(fkey, skey, side="right")
    nadj = hi - lo
    if np.any(nadj < 1) or np.any(nadj > 2):
        raise RuntimeError("surface triangles not matched to 1 or 2 tetrahedra (mesh not conforming)")
    # side A = first match, side B = second match (or 0 = outside)
    domA, oppA = tdom[lo], opp[lo]
    two = nadj == 2
    domB = np.where(two, tdom[np.minimum(lo + 1, len(tdom) - 1)], 0)
    oppB = np.where(two, opp[np.minimum(lo + 1, len(opp) - 1)], -1)

    if from_material is None:
        domin_of_fd = np.zeros(int(fds.max()) + 1, dtype=np.int64)
        for i in sel_fd:                           # one entry per face descriptor (not per triangle)
            domin_of_fd[int(i)] = ngm.FaceDescriptor(int(i)).domin
        domin = domin_of_fd[fd[sel]]
        use_a = domA == domin
        use_b = (domB == domin) & two
        outward = ~two & (domin == 0)              # exterior face recorded with no inner domain
        bad = ~(use_a | use_b | outward)
        if np.any(bad):
            k = int(np.flatnonzero(bad)[0])
            sides = [mats[domA[k] - 1], mats[domB[k] - 1] if two[k] else "<outside>"]
            raise RuntimeError(
                "boundary {}: {} of {} triangles lie between regions {} that do not include the face "
                "descriptor's domin region {!r}, e.g. the one at {} nm; the default orientation (out of "
                "domin) is undefined there -- pass from_material / to_material".format(
                    sorted(want), int(np.count_nonzero(bad)), len(bad), sides,
                    mats[domin[k] - 1] if domin[k] > 0 else "<none>",
                    tuple(float(c) for c in np.round((v0[k] + v1[k] + v2[k]) / 3, 4))))
        o_from = np.where(use_b & ~use_a, oppB, oppA)
    else:
        valid = mats
        g_from = _selector(from_material, valid, "from_material", material_by_region)
        g_to = _selector(to_material, valid, "to_material", material_by_region)
        both = sorted(g_from & g_to)
        if both:
            raise ValueError("from_material and to_material overlap in region(s) {}: a normal cannot point "
                             "from a region into itself -- give two disjoint groups".format(both))
        idx_from = np.array([i + 1 for i, m in enumerate(mats) if m in g_from], dtype=np.int64)
        idx_to = np.array([i + 1 for i, m in enumerate(mats) if m in g_to], dtype=np.int64)
        a_from, a_to = np.isin(domA, idx_from), np.isin(domA, idx_to)
        b_from, b_to = two & np.isin(domB, idx_from), two & np.isin(domB, idx_to)
        ok_ab = a_from & b_to
        ok_ba = b_from & a_to
        okk = ok_ab | ok_ba
        if not np.all(okk):
            k = int(np.flatnonzero(~okk)[0])
            sides = [mats[domA[k] - 1], mats[domB[k] - 1] if two[k] else "<outside>"]
            raise ValueError(
                "boundary {} does not separate {} from {}: {} of {} triangles do not, e.g. the one "
                "at {} nm between {}".format(sorted(want), sorted(g_from), sorted(g_to),
                                             int(np.count_nonzero(~okk)), len(okk),
                                             tuple(float(c) for c in np.round((v0[k] + v1[k] + v2[k]) / 3, 4)), sides))
        o_from = np.where(ok_ab, oppA, oppB)
    s = np.einsum("ij,ij->i", nrm, X[o_from] - v0)
    nrm = np.where((s > 0)[:, None], -nrm, nrm)        # turn away from the "from" tetrahedron

    bary, w = triangle_rule(order)
    pts = (bary[None, :, 0, None] * v0[:, None, :] + bary[None, :, 1, None] * v1[:, None, :]
           + bary[None, :, 2, None] * v2[:, None, :]).reshape(-1, 3)
    wts = (0.5 * area2[:, None] * w[None, :]).reshape(-1)
    nq = len(w)
    return pts, wts, np.repeat(nrm, nq, axis=0)


# =============================================================================================
# field sampling
# =============================================================================================
def sample_field(mesh, field, points_nm) -> np.ndarray:
    """Evaluate a CoefficientFunction / GridFunction at many points (nm) in ONE vectorised call
    (``mesh(x, y, z)`` with arrays).  Returns a complex array (N, dim) -- (N, 3) for a vector field.

    Raises ValueError naming the first point that lies outside the mesh.  A point ON an internal
    interface is assigned to one of the adjacent elements (netgen's point search decides): for a
    field that jumps there (the normal E across a material interface) sample a small distance into
    the side you mean.  Cost: one point location per point (netgen's element search tree, ~log N_el
    each) plus one field evaluation per point, both in C++."""
    P = np.asarray(points_nm, dtype=float)
    if P.ndim == 1:
        P = P.reshape(1, -1)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("points_nm must have shape (N, 3), got {}".format(np.shape(points_nm)))
    if not np.all(np.isfinite(P)):
        raise ValueError("points_nm contains non-finite coordinates")
    mp = mesh(np.ascontiguousarray(P[:, 0]), np.ascontiguousarray(P[:, 1]),
              np.ascontiguousarray(P[:, 2]))
    nr = np.asarray(mp["nr"])
    out = np.flatnonzero(nr < 0)
    if out.size:
        raise ValueError("{} of {} points lie outside the mesh, e.g. point {} = {} nm".format(
            out.size, len(P), int(out[0]), tuple(float(v) for v in P[out[0]])))
    vals = np.asarray(field(mp))
    return np.asarray(vals, dtype=complex).reshape(len(P), -1)
