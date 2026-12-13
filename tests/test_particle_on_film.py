"""Particle-on-film 3-D geometry builder (dynameta.optics.particle_on_film): spec refusals, closed-form
volumes / areas of the rounded box, triangle-rule exactness (pure numpy), and on tiny coarse meshes:
region volumes and boundary areas against the analytic geometry, quarter cell = 1/4 of the full cell,
surface quadrature (weights, exactness, normal orientation), field sampling, eps_cf, the isolated
cell's PML layout, the OpticalGeometry fields, deterministic meshing, and one real solve_fem run.

Tolerances.  Regions bounded by planes only are tiled exactly by the tetrahedra, so their volumes /
areas are checked to 1e-9 relative (float round-off of ~1e4 element sums).  The fillets are meshed by
an INSCRIBED polyhedron (straight-sided elements), so a curved body comes out SMALLER than its closed
form, never larger (checked one-sided to 1e-9), by a deficit that scales as (h_f / R)^2 times the
fillet's share of the body, h_f the surface-element size netgen puts on a fillet of radius R (here
R = 6 nm particle / 10 nm shell outer, shell maxh 10 nm).  See CURVED_TOL for the measured deficits and
the bound.
"""
import importlib.util
import math
import subprocess
import sys

import numpy as np
import pytest

from dynameta.optics.particle_on_film import (FilmLayer, ParticleMeshSpec, ParticleOnFilm,
                                              ParticleSpec, _plan, _rounded_box_area,
                                              _rounded_box_volume, triangle_rule)

HAS_NG = importlib.util.find_spec("ngsolve") is not None
needs_ng = pytest.mark.skipif(not HAS_NG, reason="ngsolve not installed")

LAYERS = (FilmLayer("spacer", "TiO2", 10e-9), FilmLayer("adh", "PAH", 4e-9))
PART = ParticleSpec("Ag", (60e-9, 60e-9, 40e-9), 6e-9, 4e-9, "PVP")
EPS = {"glass": 2.25, "TiO2": 4.0, "PAH": 2.16, "Ag": -30.0 + 3.0j, "PVP": 2.25, "air": 1.0}
# coarse sizes: a few thousand tetrahedra per cell (seconds), every feature still resolved
COARSE = dict(maxh_gap_m=10e-9, maxh_shell_m=10e-9, maxh_particle_m=25e-9, maxh_substrate_near_m=40e-9,
              maxh_substrate_m=60e-9, maxh_superstrate_m=60e-9, maxh_pml_m=80e-9, maxh_film_m=40e-9,
              near_margin_m=10e-9, substrate_near_depth_m=20e-9, substrate_thickness_m=60e-9,
              superstrate_buffer_m=100e-9, pml_thk_m=60e-9, lateral_buffer_m=40e-9,
              lateral_pml_thk_m=40e-9, grading=0.5)
# Inscribed-polyhedron deficit bound.  MEASURED 2026-12-12 (Windows, ngsolve 6.2.2608) on these meshes,
# quarter / full cell: particle volume -0.507 / -0.506 %, particle area -0.534 / -0.527 % (no shell:
# -0.631 %), shell outer area -1.025 / -0.915 %, envelope volume -0.959 / -0.853 %, shell volume
# -1.884 / -1.562 % (the thin shell has the largest fillet-to-volume ratio, and its inner and outer
# deficits do not cancel).  Since the deficit goes as (h_f / R)^2, a bound of 2x the largest measured
# deficit tolerates a fillet element size h_f up to sqrt(2) ~ 1.4x larger than today's (another netgen
# version's curvature refinement) before failing.  What the lower bound has to catch is a body much too
# small -- e.g. a 3 nm instead of 4 nm shell is -27 % in shell volume -- and the upper bound (exact)
# catches anything too large.
CURVED_TOL = 2 * 0.0188
FLAT_TOL = 1e-9

# analytic geometry of PART (nm)
WX, H, RC, TS = 60.0, 40.0, 6.0, 4.0
W_SH = WX + 2 * TS
V_PART = _rounded_box_volume(WX, WX, H, RC)
V_ENV = _rounded_box_volume(W_SH, W_SH, H + 2 * TS, RC + TS)
A_PART = _rounded_box_area(WX, WX, H, RC)
CONTACT = W_SH - 2 * (RC + TS)                       # flat contact square side
A_SHELL = _rounded_box_area(W_SH, W_SH, H + 2 * TS, RC + TS) - CONTACT ** 2


# =============================================================================================
# pure numpy
# =============================================================================================
def test_module_import_does_not_load_ngsolve():
    code = ("import sys, dynameta.optics.particle_on_film as p; "
            "p._plan(p.ParticleOnFilm('a', (), p.ParticleSpec('b', (1e-8, 1e-8, 1e-8))), "
            "p.ParticleMeshSpec()); print(int('ngsolve' in sys.modules or 'netgen' in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "0"


def test_rounded_box_closed_forms():
    # r = 0: plain box; r = half of a cube's side: a sphere
    assert _rounded_box_volume(2.0, 3.0, 5.0, 0.0) == pytest.approx(30.0, rel=1e-15)
    assert _rounded_box_area(2.0, 3.0, 5.0, 0.0) == pytest.approx(62.0, rel=1e-15)
    assert _rounded_box_volume(2.0, 2.0, 2.0, 1.0) == pytest.approx(4 * math.pi / 3, rel=1e-14)
    assert _rounded_box_area(2.0, 2.0, 2.0, 1.0) == pytest.approx(4 * math.pi, rel=1e-14)
    # area = d volume / d(offset) of the Minkowski sum (finite difference, central)
    a, b, c, r, d = 7.0, 5.0, 3.0, 1.0, 1e-5
    dv = (_rounded_box_volume(a + 2 * d, b + 2 * d, c + 2 * d, r + d)
          - _rounded_box_volume(a - 2 * d, b - 2 * d, c - 2 * d, r - d)) / (2 * d)
    assert dv == pytest.approx(_rounded_box_area(a, b, c, r), rel=1e-8)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_triangle_rule_exact_to_its_degree(order):
    # int_T l1^a l2^b l3^c dA = 2 |T| a! b! c! / (a + b + c + 2)!  for every a + b + c <= order
    bary, w = triangle_rule(order)
    assert w.sum() == pytest.approx(1.0, abs=1e-14)
    assert np.allclose(bary.sum(axis=1), 1.0, atol=1e-14)
    for a in range(order + 1):
        for b in range(order + 1 - a):
            for c in range(order + 1 - a - b):
                num = np.sum(w * bary[:, 0] ** a * bary[:, 1] ** b * bary[:, 2] ** c)
                ex = 2.0 * math.factorial(a) * math.factorial(b) * math.factorial(c) / \
                    math.factorial(a + b + c + 2)
                assert num == pytest.approx(ex, rel=1e-12), (a, b, c)


def _spec(**kw):
    base = dict(substrate_material="glass", layers=LAYERS, particle=PART, period_m=(200e-9, 200e-9))
    base.update(kw)
    return ParticleOnFilm(**base)


@pytest.mark.parametrize("spec, ms, msg", [
    (_spec(particle=ParticleSpec("Ag", (0.0, 6e-8, 4e-8))), ParticleMeshSpec(), "positive"),
    (_spec(particle=ParticleSpec("Ag", (6e-8, 6e-8, 4e-8), 2e-8)), ParticleMeshSpec(),
     "smaller than half"),
    # 0.4999 x the smallest size: passes the half-size check, leaves 0.008 nm flat faces that netgen
    # cannot mesh ('Meshing failed!' measured) -- refused up front with the radius that works
    (_spec(particle=ParticleSpec("Ag", (6e-8, 6e-8, 4e-8), 0.4999 * 4e-8)), ParticleMeshSpec(),
     r"flat faces only 0.008 nm wide.*corner_radius_m <= 19.975 nm"),
    (_spec(particle=ParticleSpec("Ag", (6e-8, 6e-8, 4e-8), 0.0, 3e-9)), ParticleMeshSpec(),
     "shell_material is not given"),
    (_spec(particle=ParticleSpec("Ag", (6e-8, 6e-8, 4e-8), 0.0, 0.0, "PVP")), ParticleMeshSpec(),
     "shell_thickness_m = 0"),
    (_spec(period_m=(60e-9, 200e-9)), ParticleMeshSpec(), "smaller than the shelled particle"),
    (_spec(period_m=(80e-9, 200e-9)), ParticleMeshSpec(), "too small for the near column"),
    (_spec(layers=(FilmLayer("a", "x", -1e-9),)), ParticleMeshSpec(), "positive"),
    (_spec(layers=(FilmLayer("a", "x", 1e-9), FilmLayer("a", "y", 1e-9))), ParticleMeshSpec(),
     "unique"),
    (_spec(layers=(FilmLayer("bad name", "x", 1e-9),)), ParticleMeshSpec(), "identifier"),
    (_spec(layers=(FilmLayer("substrate", "x", 1e-9),)), ParticleMeshSpec(), "collide"),
    (_spec(), ParticleMeshSpec(symmetry="half_x"), "symmetry"),
    (_spec(), ParticleMeshSpec(grading=1.5), "grading"),
    (_spec(), ParticleMeshSpec(substrate_near_depth_m=2e-7), "substrate_near_depth_m"),
    (_spec(period_m=None), ParticleMeshSpec(lateral_buffer_m=5e-9), "near column must lie inside"),
])
def test_spec_refusals(spec, ms, msg):
    with pytest.raises(ValueError, match=msg):
        _plan(spec, ms)


def test_plan_accepts_corner_radius_up_to_the_flat_bound():
    for f in (0.49, 0.499):                                     # 0.8 / 0.08 nm flats: both mesh (measured)
        _plan(_spec(particle=ParticleSpec("Ag", (6e-8, 6e-8, 4e-8), f * 4e-8)), ParticleMeshSpec())
    _plan(_spec(particle=ParticleSpec("Ag", (6e-8, 6e-8, 4e-8), 2e-8 - 0.025e-9)), ParticleMeshSpec())
    with pytest.raises(ValueError, match="flat faces"):
        _plan(_spec(particle=ParticleSpec("Ag", (6e-8, 6e-8, 4e-8), 2e-8 - 0.02e-9)), ParticleMeshSpec())


def test_plan_case_defaults_and_film_rule():
    per = _plan(_spec(period_m=(512e-9, 512e-9)), ParticleMeshSpec())
    iso = _plan(_spec(period_m=None), ParticleMeshSpec())
    assert per.maxh["superstrate"] == pytest.approx(90.0) and iso.maxh["superstrate"] == pytest.approx(55.0)
    assert per.maxh["pml_top"] == pytest.approx(90.0) and iso.maxh["pml_top"] == pytest.approx(77.0)
    # outside the column: min(maxh_film, max(maxh_in, 8 t)) -> 10 nm layer 12 nm, 4 nm layer 12 nm
    assert per.maxh["spacer_out"] == pytest.approx(12.0) and per.maxh["adh_out"] == pytest.approx(12.0)
    thin = _plan(_spec(layers=(FilmLayer("pah", "PAH", 1e-9),)), ParticleMeshSpec())
    assert thin.maxh["pah_out"] == pytest.approx(8.0)       # 1 nm layer: film_aspect 8 x 1 nm
    assert iso.z_pml - iso.z_st == pytest.approx(300.0) and per.z_pml - per.z_st == pytest.approx(350.0)


# =============================================================================================
# meshes (tiny, coarse)
# =============================================================================================
@pytest.fixture(scope="module")
def ngs():
    if not HAS_NG:
        pytest.skip("ngsolve not installed")
    import ngsolve
    ngsolve.SetNumThreads(2)
    return ngsolve


def _build(period, symmetry, **kw):
    from dynameta.optics.particle_on_film import build_particle_on_film
    return build_particle_on_film(_spec(period_m=period, **kw), ParticleMeshSpec(symmetry=symmetry,
                                                                               **COARSE))


@pytest.fixture(scope="module")
def quarter(ngs):
    return _build((200e-9, 200e-9), "quarter")


@pytest.fixture(scope="module")
def full(ngs):
    return _build((200e-9, 200e-9), "none")


@pytest.fixture(scope="module")
def iso(ngs):
    return _build(None, "quarter")


def _vol(ng, g, region):
    return ng.Integrate(ng.CF(1.0), g.mesh, definedon=g.mesh.Materials("^" + region + "$"))


def _area(ng, g, bnd):
    return ng.Integrate(ng.CF(1.0), g.mesh, ng.BND, definedon=g.mesh.Boundaries("^" + bnd + "$"))


@needs_ng
def test_region_volumes_against_analytic(ngs, quarter):
    g, ng = quarter, ngs
    v = {r: _vol(ng, g, r) for r in g.elements_by_region}
    vp, vs = v["particle"], v["shell"]
    for got, ex in ((vp, V_PART / 4), (vs, (V_ENV - V_PART) / 4), (vp + vs, V_ENV / 4)):
        assert ex * (1 - CURVED_TOL) < got <= ex * (1 + 1e-9)       # inscribed: never an excess
    cell = 100.0 * 100.0
    for name, (zlo, zhi) in g.z_layer_nm.items():
        col = (WX / 2 + TS + 10.0) ** 2
        assert v[name + "_in"] == pytest.approx(col * (zhi - zlo), rel=FLAT_TOL)
        assert v[name + "_in"] + v[name + "_out"] == pytest.approx(cell * (zhi - zlo), rel=FLAT_TOL)
    z0, z1 = g.z_shell_nm
    assert vp + vs + v["superstrate_around"] == pytest.approx(cell * (z1 - z0), rel=FLAT_TOL)
    assert v["substrate"] + v["substrate_near"] == pytest.approx(cell * 60.0, rel=FLAT_TOL)
    assert v["superstrate"] == pytest.approx(cell * 100.0, rel=FLAT_TOL)


@needs_ng
def test_boundary_names_and_areas(ngs, quarter):
    g, ng = quarter, ngs
    assert set(g.boundaries) == {"spacer_top", "adh_top", "substrate_top", "particle_surface",
                                 "shell_surface", "sym_x", "sym_y", "outer", "interior"}
    assert g.layer_top_boundary == {"spacer": "spacer_top", "adh": "adh_top"}
    assert g.contact_boundary == "adh_top" and g.contact_half_extent_nm == pytest.approx((CONTACT / 2,) * 2)
    cell = 100.0 * 100.0
    for b in ("spacer_top", "adh_top", "substrate_top"):          # contact face included in adh_top
        assert _area(ng, g, b) == pytest.approx(cell, rel=FLAT_TOL)
    assert _area(ng, g, "outer") == pytest.approx(2 * cell, rel=FLAT_TOL)
    zspan = (g.geo.z_super_interface_nm + 60.0) - (g.geo.z_sub_interface_nm - 60.0)
    assert _area(ng, g, "sym_x") == pytest.approx(2 * 100.0 * zspan, rel=FLAT_TOL)   # x=0 and x=P/2
    for b, ex in (("particle_surface", A_PART / 4), ("shell_surface", A_SHELL / 4)):
        got = _area(ng, g, b)
        assert ex * (1 - CURVED_TOL) < got <= ex * (1 + 1e-9), (b, got, ex)


@needs_ng
def test_quarter_cell_is_a_quarter_of_the_full_cell(ngs, quarter, full):
    ng = ngs
    assert set(quarter.elements_by_region) == set(full.elements_by_region)
    for r in quarter.elements_by_region:
        vq, vf = _vol(ng, quarter, r), _vol(ng, full, r)
        tol = CURVED_TOL if r in ("particle", "shell", "superstrate_around") else FLAT_TOL
        assert vf == pytest.approx(4 * vq, rel=tol), r
    assert set(full.boundaries) >= {"periodic_x_lo", "periodic_x_hi", "periodic_y_lo", "periodic_y_hi"}
    assert full.geo.n_px == 1 and full.geo.n_py == 1 and not full.geo.sym_x
    assert _area(ng, full, "adh_top") == pytest.approx(4 * _area(ng, quarter, "adh_top"), rel=FLAT_TOL)


@needs_ng
def test_optical_geometry_fields(quarter):
    geo = quarter.geo
    assert geo.period_x_nm == pytest.approx(100.0) and geo.period_y_nm == pytest.approx(100.0)
    assert geo.sym_x and geo.sym_y and geo.n_px == 0 and geo.n_py == 0
    z_st = quarter.z_shell_nm[1]
    assert geo.z_intervals_nm["superstrate"] == pytest.approx((z_st, z_st + 100.0))
    assert geo.z_super_interface_nm == pytest.approx(z_st + 100.0)
    assert geo.z_intervals_nm["substrate"] == pytest.approx((-60.0, 0.0))
    assert geo.z_sub_interface_nm == pytest.approx(-60.0)
    mats = set(geo.mesh.GetMaterials())
    assert mats == set(geo.material_by_region) == set(geo.role_by_region) == set(geo.z_intervals_nm)
    assert {r for r, ro in geo.role_by_region.items() if ro == "pml"} == {"pml_top", "pml_bot"}
    assert geo.material_by_region["shell"] == "PVP" and geo.material_by_region["adh_in"] == "PAH"
    assert quarter.z_layer_nm == {"spacer": pytest.approx((0.0, 10.0)), "adh": pytest.approx((10.0, 14.0))}
    assert quarter.z_particle_nm == pytest.approx((18.0, 58.0))
    assert quarter.pml_box_nm is None and quarter.pml_regions["lateral"] == ()


@needs_ng
def test_isolated_cell_has_the_pml_regions(ngs, iso):
    g, ng = iso, ngs
    X = W_SH / 2 + 40.0
    Xt = X + 40.0
    assert g.isolated and g.half_extent_nm == pytest.approx((X, X))
    assert g.pml_regions == {"top": ("pml_top",), "bottom": ("pml_bot",),
                             "lateral": ("substrate_pml", "spacer_pml", "adh_pml", "superstrate_pml")}
    roles = g.geo.role_by_region
    assert all(roles[r] == "pml" for k in g.pml_regions.values() for r in k)
    (x0, y0, zb), (x1, y1, zt) = g.pml_box_nm
    assert (x0, x1, zb, zt) == pytest.approx((-X, X, -60.0, g.geo.z_super_interface_nm))
    assert {"spacer_top_pml", "adh_top_pml", "substrate_top_pml"} <= set(g.boundaries)
    assert _area(ng, g, "adh_top") == pytest.approx(X * X, rel=FLAT_TOL)
    assert _area(ng, g, "adh_top_pml") == pytest.approx(Xt * Xt - X * X, rel=FLAT_TOL)
    assert _vol(ng, g, "adh_pml") == pytest.approx((Xt * Xt - X * X) * 4.0, rel=FLAT_TOL)
    assert _vol(ng, g, "pml_top") == pytest.approx(Xt * Xt * 60.0, rel=FLAT_TOL)
    # only x = 0 / y = 0 are mirror walls; the outer sides are 'outer'
    assert _area(ng, g, "sym_x") == pytest.approx(Xt * (g.geo.z_super_interface_nm + 180.0), rel=FLAT_TOL)


@needs_ng
def test_surface_quadrature_weights_exactness_and_normals(ngs, quarter):
    from dynameta.optics.particle_on_film import surface_quadrature
    g, ng, m = quarter, ngs, quarter.mesh
    for b in g.boundaries:
        _p, w, n = surface_quadrature(m, b, order=1)
        assert w.sum() == pytest.approx(_area(ng, g, b), rel=1e-10), b
        assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-12)
    # exactness on the flat square [0,100]^2 at z = 0 (closed forms)
    for order, f, ex in ((1, lambda x, y: 1 + x + 2 * y, 1e4 + 5e5 + 1e6),
                         (2, lambda x, y: x * x + x * y, 1e8 / 3 + 2.5e7),
                         (4, lambda x, y: x * x * y * y, 1e12 / 9),
                         (5, lambda x, y: x ** 3 * y ** 2, 1e14 / 12)):
        p, w, _n = surface_quadrature(m, "substrate_top", order=order)
        assert np.allclose(p[:, 2], 0.0, atol=1e-12)
        assert np.sum(w * f(p[:, 0], p[:, 1])) == pytest.approx(ex, rel=1e-11), order
    # orientation by region groups and by material
    _p, _w, n = surface_quadrature(m, "substrate_top", from_material="substrate|substrate_near",
                                   to_material=["spacer_in", "spacer_out"])
    assert np.allclose(n, [0.0, 0.0, 1.0], atol=1e-12)
    zc = 0.5 * sum(g.z_particle_nm)
    for b, fr, to in (("particle_surface", "Ag", "PVP"), ("shell_surface", "PVP", "air")):
        p, _w, n = surface_quadrature(m, b, from_material=fr, to_material=to,
                                      material_by_region=g.geo.material_by_region)
        assert np.all(np.einsum("ij,ij->i", n, p - [0.0, 0.0, zc]) > 0), b     # convex: outward
        p2, _w2, n2 = surface_quadrature(m, b, from_material=to, to_material=fr,
                                         material_by_region=g.geo.material_by_region)
        assert np.allclose(n2, -n) and np.allclose(p2, p)
    # default orientation: outward on the domain boundary
    p, _w, n = surface_quadrature(m, "outer")
    top = p[:, 2] > 0
    assert np.allclose(n[top], [0, 0, 1]) and np.allclose(n[~top], [0, 0, -1])
    p, _w, n = surface_quadrature(m, "sym_x")
    assert np.allclose(n[p[:, 0] < 1.0], [-1, 0, 0]) and np.allclose(n[p[:, 0] > 99.0], [1, 0, 0])
    # a face that does not separate the two groups is refused with its location
    with pytest.raises(ValueError, match="does not separate"):
        surface_quadrature(m, "particle_surface", from_material="substrate", to_material="shell")
    with pytest.raises(ValueError, match="does not separate"):
        surface_quadrature(m, "outer", from_material="pml_top", to_material="pml_bot")
    with pytest.raises(ValueError, match="unknown boundary"):
        surface_quadrature(m, "nope")
    # overlapping groups are refused, by region and by material
    with pytest.raises(ValueError, match=r"overlap in region\(s\) \['shell'\]"):
        surface_quadrature(m, "particle_surface", from_material="particle|shell", to_material="shell")
    with pytest.raises(ValueError, match="overlap"):
        surface_quadrature(m, "shell_surface", from_material="PVP", to_material="PVP|air",
                           material_by_region=g.geo.material_by_region)


@needs_ng
def test_surface_quadrature_default_orientation_refuses_an_inconsistent_domin(ngs):
    from dynameta.optics.particle_on_film import surface_quadrature
    g = _build((200e-9, 200e-9), "quarter")                    # own mesh: its face descriptor is edited
    ngm = g.mesh.ngmesh
    fds = np.unique(np.asarray(ngm.Elements2D().NumPy()["index"]))
    i = next(int(k) for k in fds if ngm.FaceDescriptor(int(k)).bcname == "particle_surface")
    fd = ngm.FaceDescriptor(i)
    assert {fd.domin, fd.domout} == {g.mesh.GetMaterials().index("particle") + 1,
                                     g.mesh.GetMaterials().index("shell") + 1}
    fd.domin = g.mesh.GetMaterials().index("pml_bot") + 1         # touches neither side of the face
    with pytest.raises(RuntimeError, match="domin region 'pml_bot'"):
        surface_quadrature(g.mesh, "particle_surface")


@needs_ng
def test_netgen_failure_is_reraised_with_the_particle(ngs, monkeypatch):
    import dynameta.optics.particle_on_film as pof

    def fail(*_a, **_k):
        raise RuntimeError("Meshing failed!")                  # what netgen's NgException says
    monkeypatch.setattr(pof, "_generate_mesh", fail)
    with pytest.raises(RuntimeError, match=r"netgen could not mesh.*Meshing failed!.*corner radius 6 nm") as ei:
        _build((200e-9, 200e-9), "quarter")
    assert isinstance(ei.value.__cause__, RuntimeError)


@needs_ng
def test_sample_field_and_eps_cf(ngs, quarter):
    from dynameta.optics.particle_on_film import eps_cf, sample_field
    g, ng = quarter, ngs
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0, 100, 50), rng.uniform(0, 100, 50), rng.uniform(-100, 150, 50)])
    val = sample_field(g.mesh, ng.CF((ng.x, ng.y * ng.z, 1j * ng.x)), pts)
    assert val.shape == (50, 3)
    assert np.allclose(val, np.column_stack([pts[:, 0], pts[:, 1] * pts[:, 2], 1j * pts[:, 0]]),
                       rtol=1e-12, atol=1e-9)
    with pytest.raises(ValueError, match=r"outside the mesh.*point 1"):
        sample_field(g.mesh, ng.CF(1.0), [[10.0, 10.0, 10.0], [150.0, 10.0, 10.0]])
    eps = eps_cf(g, EPS)
    zc = 0.5 * sum(g.z_particle_nm)
    probe = np.array([[5.0, 5.0, zc], [5.0, 5.0, g.z_shell_nm[1] - 1.0], [5.0, 5.0, 5.0],
                      [5.0, 5.0, 12.0], [90.0, 90.0, 30.0], [90.0, 90.0, -30.0]])
    got = sample_field(g.mesh, eps, probe)[:, 0]
    assert np.allclose(got, [EPS["Ag"], EPS["PVP"], EPS["TiO2"], EPS["PAH"], 1.0, EPS["glass"]])
    with pytest.raises(KeyError, match="PVP"):
        eps_cf(g, {k: v for k, v in EPS.items() if k != "PVP"})
    # a SCALAR CoefficientFunction is used as given; a tensor one and a non-number are refused
    graded = dict(EPS, air=1.0 + 0.01 * ng.z)
    got = sample_field(g.mesh, eps_cf(g, graded), [[90.0, 90.0, 30.0], [5.0, 5.0, 5.0]])[:, 0]
    assert np.allclose(got, [1.3, EPS["TiO2"]], rtol=1e-12)
    with pytest.raises(ValueError, match="dimension 9"):
        eps_cf(g, dict(EPS, air=ng.CF((1, 0, 0, 0, 1, 0, 0, 0, 1), dims=(3, 3))))
    with pytest.raises(TypeError, match=r"eps_by_material\['air'\].*str"):
        eps_cf(g, dict(EPS, air="1.0+"))


@needs_ng
def test_meshing_is_deterministic(ngs, quarter):
    again = _build((200e-9, 200e-9), "quarter")
    a, b = quarter.mesh.ngmesh, again.mesh.ngmesh
    assert np.array_equal(a.Coordinates(), b.Coordinates())
    assert np.array_equal(a.Elements3D().NumPy()["nodes"], b.Elements3D().NumPy()["nodes"])
    assert quarter.boundaries == again.boundaries


@needs_ng
def test_particle_without_shell_or_layers(ngs):
    from dynameta.optics.particle_on_film import surface_quadrature
    g = _build((200e-9, 200e-9), "quarter", layers=(),
               particle=ParticleSpec("Ag", (6e-8, 6e-8, 4e-8), 6e-9))
    assert set(g.boundaries) == {"substrate_top", "particle_surface", "sym_x", "sym_y", "outer",
                                 "interior"}
    assert g.contact_boundary == "substrate_top" and g.shell_surface is None
    assert _area(ngs, g, "substrate_top") == pytest.approx(1e4, rel=FLAT_TOL)
    flat = (WX - 2 * RC) ** 2                     # the contact face belongs to substrate_top
    ex = (A_PART - flat) / 4
    got = _area(ngs, g, "particle_surface")
    assert ex * (1 - CURVED_TOL) < got <= ex * (1 + 1e-9)
    p, _w, n = surface_quadrature(g.mesh, "particle_surface", from_material="particle",
                                  to_material="superstrate_around|superstrate")
    assert np.all(np.einsum("ij,ij->i", n, p - [0.0, 0.0, 20.0]) > 0)


@needs_ng
def test_solve_fem_accepts_the_periodic_quarter_cell(ngs):
    """The periodic cell runs through optics.solver.solve_fem unchanged.  First-order, ~5e3
    tetrahedra, lambda = 900 nm, period 240 nm (no propagating diffraction order in the n = 1.5
    substrate: 240 < 900 / 1.5).  Bound 0.02 on |A - A_independent|: both come from the same
    discrete field (measured 2e-4 to 3e-4 here); the bound only has to catch a geometry the solver
    misreads (wrong probe bands, PML, walls or cell area give errors of order 0.1 or more)."""
    from dynameta.geometry.specs import OpticalSpec
    from dynameta.optics.particle_on_film import build_particle_on_film, eps_cf
    from dynameta.optics.solver import solve_fem
    ms = ParticleMeshSpec(symmetry="quarter", **dict(COARSE, substrate_thickness_m=200e-9,
                                                     superstrate_buffer_m=250e-9, pml_thk_m=200e-9))
    g = build_particle_on_film(_spec(period_m=(240e-9, 240e-9)), ms)
    assert g.mesh_stats["ne"] < 8000
    res = solve_fem(g.geo, 900e-9, eps_cf(g, EPS),
                    OpticalSpec(polarization="x", linear_solver="sparsecholesky", num_threads=2),
                    order=1, n_sub=1.5)
    assert math.isfinite(res.R) and 0.0 < res.R < 1.0
    assert res.T is not None and 0.0 < res.T < 1.0
    assert res.A_independent is not None and res.A_independent > 0.0
    assert abs(res.A - res.A_independent) < 0.02
