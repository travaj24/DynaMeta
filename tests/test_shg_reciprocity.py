"""Gates for the reciprocity emission module (optics.shg_reciprocity).

Pure-numpy part (always runs):
1. The direction quadrature integrates the solid angle of each numerical-aperture band exactly, and
   polynomials in cos(theta) to the Gauss degree.
2. The far-field prefactor and the polarization / mirror-image bookkeeping reproduce a point
   dipole in free space: the Larmor power p^2 w^4 / (12 pi eps0 c^3) and its sin^2 pattern, for a
   dipole along z (mirror class (+1, +1)) and along x (class (-1, +1)), with the reciprocal field
   taken from optics.layered_field for a trivial two-vacuum "stack".  This pins the absolute scale
   (the convention P = eps0 chi E E, peak amplitudes) independently of any finite-element solve.
3. A dipole above a mirror: the 5 + 3 node default grid agrees with a 30 + 30 node reference to
   1e-3 for the lobed pattern of a source 100 nm above a near-perfect conductor.
4. The class of a source term is the parity of its index counts; save / load round-trips.
5. Mirror images carry the right COMPLEX amplitude in the s / p basis of their own direction: the
   image amplitudes of a point source equal the directly evaluated ones (this is where the s
   polarization picks up a sign under a single mirror; intensities cannot see it).

Finite-element part (ngsolve-gated): see the second half of this file.
"""

import importlib.util
import math

import numpy as np
import pytest

from dynameta.constants import C_LIGHT, EPS0, Z0
from dynameta.optics import layered_field as lf
from dynameta.optics import shg_reciprocity as sr

LAM_PUMP = 1130e-9
K2 = 2.0 * math.pi / (0.5 * LAM_PUMP)


def test_direction_grid_solid_angles_are_exact_per_band():
    g = sr.direction_grid((0.7, 0.9), (5, 3), 4)
    assert g.size == 1 + (5 + 3) * 4 and g.mirror_images == 4
    assert g.weight_sr[0] == 0.0 and g.band[0] == -1 and g.theta_rad[0] == 0.0      # the normal
    for b, na in enumerate(g.na_edges):
        use = (g.band >= 0) & (g.band <= b)
        cap = 2.0 * math.pi * (1.0 - math.sqrt(1.0 - na ** 2))
        assert abs(4.0 * g.weight_sr[use].sum() - cap) < 1e-13 * cap
    # every azimuth sits strictly inside the quadrant (never on a mirror plane)
    assert np.all((g.phi_rad[1:] > 0.0) & (g.phi_rad[1:] < 0.5 * math.pi))
    # full-circle variant: same solid angle, one image
    f = sr.direction_grid((0.7,), (4,), 3, quadrant=False, include_normal=False)
    assert f.mirror_images == 1 and f.size == 4 * 12
    assert abs(f.weight_sr.sum() - 2.0 * math.pi * (1.0 - math.sqrt(1.0 - 0.49))) < 1e-13
    with pytest.raises(ValueError):
        sr.direction_grid((0.9, 0.7))
    with pytest.raises(ValueError):
        sr.direction_grid((0.7, 1.0))                  # NA must stay below the medium index


def test_term_class_is_the_parity_of_the_index_counts():
    for i in range(3):
        for j in range(3):
            for k in range(3):
                idx = (i, j, k)
                assert sr.term_class(i, j, k) == ((-1) ** idx.count(0), (-1) ** idx.count(1))
    # the four classes partition the 27 terms
    counts = {c: sum(sr.term_class(i, j, k) == c for i in range(3) for j in range(3) for k in range(3))
              for c in sr.MIRROR_CLASSES}
    assert sum(counts.values()) == 27 and counts[(1, 1)] == 7, counts


def _point_basis(grid, h_nm, eps, z_if, jk=(2, 2)):
    """Basis of a POINT source at (0, 0, h): M_i,jk = E_rec,i(r0) for one (j, k), zero elsewhere --
    i.e. a unit 'pump product' concentrated at the point (overlap in m^2 = 1 m^2 x field)."""
    M = np.zeros((grid.size, 2, 3, 3, 3), dtype=complex)
    pt = np.array([[0.0, 0.0, float(h_nm)]])
    for d in range(grid.size):
        for ip, pol in enumerate("sp"):
            E = lf.plane_wave_field(pt, 0.5 * LAM_PUMP, float(grid.theta_rad[d]), float(grid.phi_rad[d]),
                                    pol, eps, z_if)[0]
            M[d, ip, :, jk[0], jk[1]] = E
    return sr.EmissionBasis(grid=grid, lambda_pump_m=LAM_PUMP, tensor_overlaps={"pt": M},
                            region_kind={"pt": "surface"})


def _chi(i, j, k, v):
    c = np.zeros((3, 3, 3), dtype=complex)
    c[i, j, k] = v
    return c


def test_free_space_dipole_reproduces_larmor_power_and_pattern():
    """chi x (unit overlap) is a dipole moment p = eps0 chi E0^2 (peak): total power
    p^2 w^4 / (12 pi eps0 c^3); with I = E0^2 / (2 Z0) = 1 W/m^2 that is K2^4 Z0 chi^2 / (3 pi)."""
    chi = 3.0e-19 * np.exp(0.7j)
    vac, z_if = [1.0, 1.0], [0.0]
    na = 0.999
    grid = sr.direction_grid((0.7, na), (6, 10), 4)
    w = 2.0 * math.pi * C_LIGHT / (0.5 * LAM_PUMP)
    p = EPS0 * abs(chi) * (2.0 * Z0)                                  # E0^2 = 2 Z0 I, I = 1
    larmor = p ** 2 * w ** 4 / (12.0 * math.pi * EPS0 * C_LIGHT ** 3)
    assert abs(larmor - K2 ** 4 * Z0 * abs(chi) ** 2 / (3.0 * math.pi)) < 1e-12 * larmor
    cm = math.sqrt(1.0 - na ** 2)
    cm7 = math.sqrt(1.0 - 0.49)
    # --- z dipole: (3 / 8 pi) sin^2 pattern, class (+1, +1)
    bz = _point_basis(grid, 0.0, vac, z_if, jk=(2, 2))
    tz = [sr.TensorTerm("pt", _chi(2, 2, 2, chi))]
    frac = lambda c: 0.75 * (2.0 / 3.0 - c + c ** 3 / 3.0)            # fraction of the power above cos = c
    assert abs(bz.sigma2(tz, na) - larmor * frac(cm)) < 1e-9 * larmor
    assert abs(bz.sigma2(tz, 0.7) - larmor * frac(cm7)) < 1e-9 * larmor
    ux, uy, dI = bz.pattern(tz)
    assert np.allclose(dI, K2 ** 4 * Z0 * abs(chi) ** 2 / (8.0 * math.pi ** 2) * (ux ** 2 + uy ** 2), rtol=1e-12, atol=0.0)
    assert dI[0] == 0.0                                               # nothing along the dipole axis (the normal)
    # --- x dipole (source term x,zz: class (-1, +1)): pattern 1 - u_x^2
    bx = _point_basis(grid, 0.0, vac, z_if, jk=(2, 2))
    tx = [sr.TensorTerm("pt", _chi(0, 2, 2, chi))]
    ux, uy, dI = bx.pattern(tx)
    assert np.allclose(dI, K2 ** 4 * Z0 * abs(chi) ** 2 / (8.0 * math.pi ** 2) * (1.0 - ux ** 2), rtol=1e-12, atol=0.0)
    fx = lambda c: (3.0 / 8.0) * ((1.0 - c) - 0.5 * (2.0 / 3.0 - c + c ** 3 / 3.0)) * 2.0   # cap fraction, x dipole
    assert abs(bx.sigma2(tx, na) - larmor * fx(cm)) < 1e-9 * larmor
    # two coherent terms add in amplitude: z and x dipoles in quadrature of space are orthogonal in
    # the cap integral only by symmetry of the FULL pattern (odd in u_x) -> powers add
    both = bx.sigma2(tz + tx, na)
    assert abs(both - (bz.sigma2(tz, na) + bx.sigma2(tx, na))) < 1e-9 * larmor


def test_default_grid_resolves_a_lobed_pattern_above_a_mirror():
    """Vertical and horizontal point sources 100 nm above a near-perfect conductor: the default
    5 + 3 node grid against a 30 + 30 node one."""
    eps, z_if = [1.0, -1.0e6 + 1.0j], [0.0]
    coarse = sr.direction_grid((0.7, 0.9), (5, 3), 4)
    fine = sr.direction_grid((0.7, 0.9), (30, 30), 8)
    for comp in (2, 0):
        t = [sr.TensorTerm("pt", _chi(comp, 2, 2, 1e-19))]
        for na in (0.7, 0.9):
            a = _point_basis(coarse, 100.0, eps, z_if).sigma2(t, na)
            b = _point_basis(fine, 100.0, eps, z_if).sigma2(t, na)
            assert abs(a - b) < 1e-3 * b, (comp, na, a, b)     # measured <= 3e-8 (2026-12-12)
    # sanity of the physics: a vertical dipole ON the mirror radiates 4x the free-space intensity
    # (image in phase), a horizontal one nothing
    on = _point_basis(coarse, 1e-6, eps, z_if)
    free = _point_basis(coarse, 0.0, [1.0, 1.0], [0.0])
    tz, tx = [sr.TensorTerm("pt", _chi(2, 2, 2, 1e-19))], [sr.TensorTerm("pt", _chi(0, 2, 2, 1e-19))]
    assert abs(on.sigma2(tz, 0.9) / free.sigma2(tz, 0.9) - 4.0) < 2e-2
    assert on.sigma2(tx, 0.9) < 1e-4 * free.sigma2(tx, 0.9)


def test_mirror_image_amplitudes_are_complex_correct_in_each_directions_own_basis():
    """For a point source at the origin's mirror-symmetric position (on the z axis) every tensor
    element's image amplitude can be computed directly: it is the reciprocal field of a plane wave
    arriving from the IMAGE azimuth.  Compare complex numbers, s and p separately, above a lossy
    mirror (so the amplitudes are genuinely complex)."""
    eps, z_if = [1.0, -8.0 + 1.5j], [0.0]
    grid = sr.direction_grid((0.7,), (2,), 2)
    basis = _point_basis(grid, 40.0, eps, z_if, jk=(2, 2))
    pt = np.array([[0.0, 0.0, 40.0]])
    imgs = ((1, 1), (-1, 1), (1, -1), (-1, -1))
    worst = 0.0
    for i in range(3):
        a = basis.amplitudes([sr.TensorTerm("pt", _chi(i, 2, 2, 1.0))])       # (D, 4, 2)
        for d in range(1, grid.size):
            th, ph = float(grid.theta_rad[d]), float(grid.phi_rad[d])
            kx, ky = math.cos(ph), math.sin(ph)
            for q, (fx, fy) in enumerate(imgs):
                ph_img = math.atan2(fy * ky, fx * kx)
                for ip, pol in enumerate("sp"):
                    direct = lf.plane_wave_field(pt, 0.5 * LAM_PUMP, th, ph_img, pol, eps, z_if)[0, i]
                    worst = max(worst, abs(a[d, q, ip] - direct))
    assert worst < 1e-12, worst
    # premise: the test can tell the two rules apart.  A y-directed source (element y,zz) is EVEN
    # under the x mirror as a tensor term, so the p amplitude is unchanged in the x-mirrored image
    # -- but its s amplitude changes sign there (e_s is a pseudovector); copying the p rule to s
    # would fail the comparison above.
    ay = basis.amplitudes([sr.TensorTerm("pt", _chi(1, 2, 2, 1.0))])
    assert abs(ay[1, 0, 0]) > 1e-3 and abs(ay[1, 0, 1]) > 1e-3
    assert abs(ay[1, 1, 1] - ay[1, 0, 1]) < 1e-12 and abs(ay[1, 1, 0] + ay[1, 0, 0]) < 1e-12


def test_basis_save_load_round_trip_and_term_checks(tmp_path):
    grid = sr.direction_grid((0.7,), (3,), 2)
    rng = np.random.default_rng(7)
    T = rng.normal(size=(grid.size, 2, 3, 3, 3)) + 1j * rng.normal(size=(grid.size, 2, 3, 3, 3))
    N = rng.normal(size=(grid.size, 2, 3)) + 1j * rng.normal(size=(grid.size, 2, 3))
    b = sr.EmissionBasis(grid=grid, lambda_pump_m=LAM_PUMP, tensor_overlaps={"sheet": T},
                         normal_overlaps={"metal": N}, region_kind={"sheet": "surface", "metal": "normal"},
                         meta={"note": "round trip", "order": 1})
    path = str(tmp_path / "basis")                 # no suffix: save and load both add '.npz'
    b.save(path)
    c = sr.EmissionBasis.load(path)
    assert c.n_medium_pump is None
    chi = rng.normal(size=(3, 3, 3)) + 1j * rng.normal(size=(3, 3, 3))
    terms = [sr.TensorTerm("sheet", chi), sr.NormalTerm("metal", 1.0 + 2.0j, 0.3, -0.7j)]
    assert np.array_equal(c.amplitudes(terms), b.amplitudes(terms))
    assert c.region_kind == b.region_kind and c.meta["note"] == "round trip"
    assert c.sigma2(terms, 0.7) == b.sigma2(terms, 0.7)
    # a normal term is in class (+1, +1): identical in all four mirror images
    an = b.amplitudes([sr.NormalTerm("metal", 1.0)])
    assert np.array_equal(an[:, 0], an[:, 3])
    with pytest.raises(KeyError):
        b.amplitudes([sr.TensorTerm("nope", chi)])
    with pytest.raises(ValueError):
        sr.TensorTerm("sheet", np.zeros((3, 3)))
    with pytest.raises(ValueError, match="band edge"):
        b.sigma2(terms, 0.5)
    assert sr.array_efficiency(2.0e-30, 1.0e12, 1.0e-12) == pytest.approx(2.0e-6)
    # a dispersive superstrate: radiant intensity scales as n(2w) / n(w)^2
    import dataclasses
    d2 = dataclasses.replace(b, n_medium_pump=1.25)
    assert d2.sigma2(terms, 0.7) == pytest.approx(b.sigma2(terms, 0.7) / 1.25 ** 2, rel=1e-12)


# =============================================================================================
# finite-element part (ngsolve-gated): a small, coarse isolated particle on a film
# =============================================================================================
HAS_NG = importlib.util.find_spec("ngsolve") is not None

LAM_FE = 900e-9
EPS_W = {"air": 1.0, "Au": -30.0 + 2.0j, "Ag": -38.0 + 1.0j, "TiO2": 6.0, "PAH": 2.2, "PVP": 2.25}
EPS_2W = {"air": 1.0, "Au": -2.5 + 3.5j, "Ag": -7.0 + 0.3j, "TiO2": 7.0, "PAH": 2.2, "PVP": 2.25}
LIM = 36e-9                                                         # lateral cut of the film sources
MESH = dict(maxh_gap_m=7e-9, maxh_shell_m=8e-9, maxh_particle_m=18e-9, maxh_substrate_near_m=14e-9,
            maxh_substrate_m=40e-9, maxh_superstrate_m=45e-9, maxh_pml_m=60e-9, maxh_film_m=20e-9,
            near_margin_m=8e-9, substrate_near_depth_m=20e-9, substrate_thickness_m=70e-9,
            superstrate_buffer_m=110e-9, pml_thk_m=150e-9, lateral_buffer_m=90e-9, lateral_pml_thk_m=140e-9)


def _spec_fe():
    from dynameta.optics.particle_on_film import FilmLayer, ParticleOnFilm, ParticleSpec
    return ParticleOnFilm("Au", (FilmLayer("spacer", "TiO2", 6e-9), FilmLayer("adhesion", "PAH", 2e-9)),
                          ParticleSpec("Ag", (60e-9, 60e-9, 40e-9), 5e-9, 3e-9, "PVP"))


def _opt_fe():
    from dynameta.geometry.specs import OpticalSpec
    return OpticalSpec(polarization="x", linear_solver="sparsecholesky", num_threads=2)


MID, WIDE = 60e-9, 85e-9                                           # two wider lateral cuts


def _raw(region, name):
    """The same quadrature WITHOUT the bare-film subtraction (film=False)."""
    return sr.SourceRegion(name=name, kind=region.kind, points_pump_nm=region.points_pump_nm,
                           points_rec_nm=region.points_rec_nm, weights=region.weights, normals=region.normals)


def _regions(g):
    mid = sr.sheet_region(g, "top_mid", "spacer", side="top", lateral_limit_m=MID)
    wide = sr.sheet_region(g, "top_wide", "spacer", side="top", lateral_limit_m=WIDE)
    return [mid, wide, _raw(mid, "top_mid_raw"), _raw(wide, "top_wide_raw"),
            sr.metal_surface_region(g, "au_mid", "substrate", lateral_limit_m=MID),
            sr.metal_surface_region(g, "au_wide", "substrate", lateral_limit_m=WIDE),
            _flat_face_as_tensor_region(g),
            sr.sheet_region(g, "top", "spacer", side="top", lateral_limit_m=LIM),
            sr.sheet_region(g, "bot", "spacer", side="bottom", lateral_limit_m=LIM),
            sr.sheet_region(g, "top_thin", "spacer", side="top", depth_m=0.05e-9, lateral_limit_m=LIM),
            sr.layer_region(g, "bulk", "spacer", lateral_limit_m=LIM),
            sr.metal_surface_region(g, "ag", "particle"),
            sr.metal_surface_region(g, "au", "substrate", lateral_limit_m=LIM)]


def _flat_face_as_tensor_region(g):
    """The substrate's flat metal face as a plain 'surface' region with the metal-face sampling (pump
    inside the metal, reciprocal field outside): on a flat face with normal +z the local-normal term
    IS a lab-frame tensor, which gives an independent route to the same number."""
    m = sr.metal_surface_region(g, "au", "substrate", lateral_limit_m=LIM)
    return sr.SourceRegion(name="au_as_tensor", kind="surface", points_pump_nm=m.points_pump_nm,
                           points_rec_nm=m.points_rec_nm, weights=m.weights, film=True)


def _run(symmetry, grid):
    from dynameta.optics.particle_on_film import ParticleMeshSpec, build_particle_on_film
    g = build_particle_on_film(_spec_fe(), ParticleMeshSpec(symmetry=symmetry, **MESH))
    regs = _regions(g)
    ps = sr.ParticleFieldSolver(g, LAM_FE, EPS_W, _opt_fe(), order=1)
    pump = sr.sample_pump(ps.solve_normal("x"), regs, LAM_FE, film_background=ps.normal_background_at,
                          n_superstrate=ps.n_superstrate)
    ps.release()
    basis = sr.emission_basis(sr.ParticleFieldSolver(g, 0.5 * LAM_FE, EPS_2W, _opt_fe(), order=1), pump, grid)
    return g, regs, pump, basis


@pytest.fixture(scope="module")
def quarter_run():
    if not HAS_NG:
        pytest.skip("ngsolve not installed")
    return _run("quarter", sr.direction_grid((0.7,), (1,), 1))


def _sym(i, j, k):
    c = np.zeros((3, 3, 3), dtype=complex)
    c[i, j, k] = c[i, k, j] = 1.0
    return c


def test_source_regions_are_where_and_what_they_claim(quarter_run):
    from dynameta.optics.particle_on_film import eps_cf, sample_field
    g, regs, _pump, _basis = quarter_run
    R = {r.name: r for r in regs}
    z_lo, z_hi = g.z_layer_nm["spacer"]
    # the cut film sources cover the quarter of the (2 LIM)^2 square, to the faceting of its edge
    quarter_area = (LIM * 1e9) ** 2
    for nm in ("top", "bot", "au"):
        assert abs(R[nm].measure - quarter_area) < 0.06 * quarter_area, (nm, R[nm].measure, quarter_area)
    assert abs(R["bulk"].measure - R["top"].measure * (z_hi - z_lo)) < 1e-9 * R["bulk"].measure
    assert R["top"].kind == "surface" and R["bulk"].kind == "volume" and R["ag"].kind == "normal"
    # one-sided: sheet points lie inside the spacer; metal pump points inside the metal, the
    # reciprocal points outside it (a real, lossless region-wise index field tells the regions apart)
    idx = {"spacer": 6.0, "adhesion": 2.2, "metal_au": -30.0, "metal_ag": -38.0}
    eps_real = eps_cf(g, {k: complex(np.real(v)) for k, v in EPS_W.items()})
    assert np.allclose(sample_field(g.mesh, eps_real, R["top"].points_pump_nm).real, idx["spacer"])
    assert np.allclose(sample_field(g.mesh, eps_real, R["bot"].points_pump_nm).real, idx["spacer"])
    assert np.allclose(sample_field(g.mesh, eps_real, R["ag"].points_pump_nm).real, idx["metal_ag"])
    assert np.allclose(sample_field(g.mesh, eps_real, R["ag"].points_rec_nm).real, 2.25)        # the shell
    assert np.allclose(sample_field(g.mesh, eps_real, R["au"].points_pump_nm).real, idx["metal_au"])
    assert np.allclose(sample_field(g.mesh, eps_real, R["au"].points_rec_nm).real, idx["spacer"])
    # metal normals are unit vectors pointing from the pump point (inside) to the reciprocal point
    for nm in ("ag", "au"):
        n = R[nm].normals
        assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
        assert np.all(np.einsum("qi,qi->q", R[nm].points_rec_nm - R[nm].points_pump_nm, n) > 0.0)
    assert np.allclose(R["au"].normals, [0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="no quadrature points"):
        sr.sheet_region(g, "empty", "spacer", lateral_limit_m=1e-12)
    with pytest.raises(KeyError):
        sr.sheet_region(g, "x", "no_such_layer")


def test_pump_and_overlaps_obey_the_mirror_selection_rules(quarter_run):
    g, regs, pump, basis = quarter_run
    assert basis.meta["n_factorizations"] == 4 and basis.grid.size == 2
    # the gap mode: the normal field dominates on the spacer surfaces
    rms = pump.rms("top")
    # measured 2026-12-12: rms_z / rms_x = 1.76, rms_y / rms_x = 0.22
    assert rms[2] > 1.2 * rms[0] > 0.0 and rms[1] < 0.6 * rms[0], rms
    assert pump.mirror_class == (-1, 1)
    # x-polarized pump at normal incidence: E_z is odd in x -> it vanishes toward the wall x = 0
    P = pump.regions["top"].points_pump_nm
    near, far = P[:, 0] < 3.0, P[:, 0] > 15.0
    assert np.abs(pump.fields["top"][near, 2]).mean() < 0.35 * np.abs(pump.fields["top"][far, 2]).mean()
    # emission along the normal: only x- or y-polarized dipole-like terms radiate there
    for (i, j, k), radiates in (((2, 2, 2), False), ((2, 0, 0), False), ((0, 0, 2), False),
                                ((0, 2, 2), True), ((0, 0, 0), True), ((1, 0, 1), True)):
        a = np.abs(basis.amplitudes([sr.TensorTerm("top", _sym(i, j, k))]))[0, 0]    # normal, (s, p)
        assert (a.max() > 0.0) == radiates, ((i, j, k), a)
    # x-directed sources radiate x-polarized light along the normal: 'p' (phi = 0), not 's'
    a = np.abs(basis.amplitudes([sr.TensorTerm("top", _sym(0, 2, 2))]))[0, 0]
    assert a[0] == 0.0 and a[1] > 0.0
    # a metal face radiates nothing along the normal, and equally into the four mirror images
    an = basis.amplitudes([sr.NormalTerm("ag", 1.0), sr.NormalTerm("au", -0.5j)])
    assert np.all(an[0] == 0.0) and np.array_equal(an[1, 0], an[1, 3]) and np.abs(an[1]).max() > 0.0
    # zzz is in class (+1, +1) as well: the same p amplitude in all four images (and the s
    # amplitude with the sign fx fy of the image's own s vector)
    az = basis.amplitudes([sr.TensorTerm("top", _sym(2, 2, 2))])
    assert np.array_equal(az[1, :, 1], np.full(4, az[1, 0, 1]))
    assert np.array_equal(az[1, :, 0], az[1, 0, 0] * np.array([1.0, -1.0, -1.0, 1.0]))
    # an x-polar term: p changes sign under the x mirror only; s carries the extra fx fy
    ax = basis.amplitudes([sr.TensorTerm("top", _sym(0, 2, 2))])
    assert np.array_equal(ax[1, :, 1], ax[1, 0, 1] * np.array([1.0, -1.0, 1.0, -1.0]))
    assert np.array_equal(ax[1, :, 0], ax[1, 0, 0] * np.array([1.0, 1.0, -1.0, -1.0]))


def test_surface_layer_and_units_are_consistent(quarter_run):
    """A sheet spread over a vanishing depth is the sheet (same number through the nm^3 path), the
    power scales as |chi|^2, and a bulk tensor over the layer is a thickness times a mean field."""
    g, regs, pump, basis = quarter_run
    chi = 2.0e-20 * _sym(2, 2, 2) + 1.0e-20 * _sym(0, 2, 2) + (0.5e-20 + 0.3e-20j) * _sym(0, 0, 0)
    s_sheet = basis.sigma2([sr.TensorTerm("top", chi)], 0.7)
    s_thin = basis.sigma2([sr.TensorTerm("top_thin", chi / 0.05e-9)], 0.7)
    # 0.05 nm deep: the field barely changes over it (measured 1.4e-4 relative, 2026-12-12)
    assert s_sheet > 0.0 and abs(s_thin - s_sheet) < 2e-2 * s_sheet, (s_thin, s_sheet)
    assert basis.sigma2([sr.TensorTerm("top", 3.0j * chi)], 0.7) == pytest.approx(9.0 * s_sheet, rel=1e-12)
    # bulk through the 6 nm layer vs the two face sheets: same order (the normal field is nearly
    # uniform across a thin gap), a loose bound that catches a nm^2 / nm^3 unit slip (factor 1e9)
    z_lo, z_hi = g.z_layer_nm["spacer"]
    t = (z_hi - z_lo) * 1e-9
    zz = 1.0e-20 * _sym(2, 2, 2)
    s_bulk = basis.sigma2([sr.TensorTerm("bulk", zz / t)], 0.7)
    s_top = basis.sigma2([sr.TensorTerm("top", zz)], 0.7)
    assert 0.3 < s_bulk / s_top < 3.0, s_bulk / s_top          # measured 0.94 (2026-12-12)


@pytest.mark.slow
def test_quarter_domain_classes_reproduce_the_full_domain_solve(quarter_run):
    """The four mirror-class solves on the quarter domain against ONE solve on the full domain
    (no symmetry assumed anywhere): the same emission amplitudes into a direction and its three
    mirror images, for single tensor elements of every class and for a random tensor that mixes
    all four classes (the case that fails if a class sign or the image bookkeeping is wrong).
    The two meshes differ (FEM-vs-FEM floor on deliberately coarse meshes; measured 2026-12-12:
    single elements 1-10 % of the peak amplitude, the mixed tensor 1 %, metal normal term 2-9 %)."""
    _g, _regs, _pump, bq = quarter_run
    _gf, _rf, _pf, bf = _run("none", sr.direction_grid((0.7,), (1,), 1, quadrant=False))
    phi0 = math.degrees(bq.grid.phi_rad[1])
    want = [phi0, 180.0 - phi0, 360.0 - phi0, 180.0 + phi0]            # images (+,+), (-,+), (+,-), (-,-)
    fphi = np.degrees(bf.grid.phi_rad)
    idx = [int(np.argmin(np.abs(((fphi - w + 180.0) % 360.0) - 180.0))) for w in want]
    assert sorted(idx) == [1, 2, 3, 4]
    rng = np.random.default_rng(3)
    gen = rng.normal(size=(3, 3, 3)) + 1j * rng.normal(size=(3, 3, 3))
    gen = 0.5 * (gen + gen.transpose(0, 2, 1))
    cases = [("zzz", _sym(2, 2, 2), 0.06), ("xzz", _sym(0, 2, 2), 0.2), ("xxx", _sym(0, 0, 0), 0.15),
             ("zxx", _sym(2, 0, 0), 0.06), ("yxy", _sym(1, 0, 1), 0.15), ("general", gen, 0.04)]
    for reg in ("top", "bulk"):
        for nm, chi, tol in cases:
            aq = np.abs(bq.amplitudes([sr.TensorTerm(reg, chi)]))[1]
            af = np.abs(bf.amplitudes([sr.TensorTerm(reg, chi)]))[idx, 0, :]
            assert np.max(np.abs(aq - af)) < tol * af.max(), (reg, nm, np.max(np.abs(aq - af)) / af.max())
    for reg in ("ag", "au"):
        aq = np.abs(bq.amplitudes([sr.NormalTerm(reg, 1.0)]))[1]
        af = np.abs(bf.amplitudes([sr.NormalTerm(reg, 1.0)]))[idx, 0, :]
        assert np.max(np.abs(aq - af)) < 0.2 * af.max(), (reg, np.max(np.abs(aq - af)) / af.max())


def test_metal_face_term_equals_the_lab_frame_tensor_on_a_flat_face(quarter_run):
    """On the flat substrate face (normal +z) the local-normal term with (chi_perp, chi_par,
    chi_perp_tt) is the lab-frame tensor zzz = chi_perp, xxz = xzx = yyz = yzy = chi_par,
    zxx = zyy = chi_perp_tt on the same points: two code paths (normal / tangential split against
    the 27-element contraction and the class masks) that must give the same amplitudes."""
    _g, _regs, _pump, basis = quarter_run
    a, b, c = 1.3 - 0.4j, 0.7 + 0.2j, -0.5 + 0.9j
    chi = _only_zzz(a) + _par(b) + _ptt(c)
    for terms_n, terms_t in (([sr.NormalTerm("au", a)], [sr.TensorTerm("au_as_tensor", _only_zzz(a))]),
                             ([sr.NormalTerm("au", 0.0, b)], [sr.TensorTerm("au_as_tensor", _par(b))]),
                             ([sr.NormalTerm("au", 0.0, 0.0, c)], [sr.TensorTerm("au_as_tensor", _ptt(c))]),
                             ([sr.NormalTerm("au", a, b, c)], [sr.TensorTerm("au_as_tensor", chi)])):
        an, at = basis.amplitudes(terms_n), basis.amplitudes(terms_t)
        assert np.abs(an).max() > 0.0
        assert np.max(np.abs(an - at)) < 1e-10 * np.abs(an).max(), np.max(np.abs(an - at)) / np.abs(an).max()


def _only_zzz(v):
    c = np.zeros((3, 3, 3), dtype=complex)
    c[2, 2, 2] = v
    return c


def _par(v):
    c = np.zeros((3, 3, 3), dtype=complex)
    for i in (0, 1):
        c[i, i, 2] = c[i, 2, i] = v
    return c


def _ptt(v):
    c = np.zeros((3, 3, 3), dtype=complex)
    c[2, 0, 0] = c[2, 1, 1] = v
    return c


def test_film_sources_and_the_lateral_cut(quarter_run):
    """What the lateral cut of a film source does, on a 60 nm particle (shelled half-width 33 nm),
    cuts at 60 and 85 nm.  MEASURED 2026-12-12 (see the numbers in the assertions' comments):

    * elements driven by the NORMAL pump field (zzz, xzz, xxz) are localized under the particle and
      converge with a hard cut; the bare film has no normal field at normal incidence, so the
      subtraction changes nothing for them;
    * elements driven by the in-plane field alone (xxx, zxx) are NOT localized: without the
      subtraction the cut sheet is an aperture and the power grows with the cut area; with it the
      growth is far smaller, but a long-range part remains (the pump surface wave launched by the
      particle beating with the bare-film field), which a domain of this size does not converge.
      The module documents this limit; the test pins both statements."""
    _g, _regs, _pump, basis = quarter_run

    def growth(el, raw):
        sfx = "_raw" if raw else ""
        a = basis.sigma2([sr.TensorTerm("top_mid" + sfx, el)], 0.7)
        b = basis.sigma2([sr.TensorTerm("top_wide" + sfx, el)], 0.7)
        return b / a

    for nm, el, tol in (("zzz", _sym(2, 2, 2), 0.01), ("xzz", _sym(0, 2, 2), 0.04), ("xxz", _sym(0, 0, 2), 0.1)):
        g_sub, g_raw = growth(el, False), growth(el, True)
        assert abs(g_sub - 1.0) < tol, (nm, g_sub)              # measured: zzz 1.0006, xzz 1.014, xxz 1.040
        assert abs(g_sub - g_raw) < 1e-9, (nm, g_sub, g_raw)    # nothing to subtract
    for nm, el in (("xxx", _sym(0, 0, 0)), ("zxx", _sym(2, 0, 0))):
        g_sub, g_raw = growth(el, False), growth(el, True)
        # measured: xxx raw x4.19, subtracted x1.29; zxx raw x1.55, subtracted x0.76
        assert g_raw > 1.3, (nm, g_raw)                         # the aperture growth (premise)
        assert abs(math.log(g_sub)) < 0.8 * abs(math.log(g_raw)), (nm, g_sub, g_raw)
    an = basis.sigma2([sr.NormalTerm("au_mid", 1.0)], 0.7)
    bn = basis.sigma2([sr.NormalTerm("au_wide", 1.0)], 0.7)
    assert abs(bn / an - 1.0) < 0.05, (an, bn)                  # normal metal term: measured 0.9998


def test_emission_basis_refuses_what_it_cannot_do_right(quarter_run):
    import dataclasses
    from dynameta.optics.particle_on_film import ParticleMeshSpec
    g, regs, pump, basis = quarter_run
    s2 = sr.ParticleFieldSolver(g, 0.5 * LAM_FE, EPS_2W, _opt_fe(), order=1)
    grid = sr.direction_grid((0.7,), (1,), 1)
    # a pump that is not tagged as one mirror class (e.g. a class part of an oblique pump)
    with pytest.raises(ValueError, match="ONE mirror class"):
        sr.emission_basis(s2, dataclasses.replace(pump, mirror_class=None), grid)
    # a grid built for another collection medium
    with pytest.raises(ValueError, match="collection medium"):
        sr.emission_basis(s2, pump, sr.direction_grid((0.7,), (1,), 1, n_medium=1.33))
    # a full-circle grid on a quarter domain
    with pytest.raises(ValueError, match="direction grid covers"):
        sr.emission_basis(s2, pump, sr.direction_grid((0.7,), (1,), 1, quadrant=False))
    # a direction on a mirror plane
    bad = dataclasses.replace(grid, phi_rad=np.where(grid.theta_rad > 0, 0.0, grid.phi_rad))
    with pytest.raises(ValueError, match="strictly"):
        sr.emission_basis(s2, pump, bad)
    # film regions need the bare-film pump field
    ps = sr.ParticleFieldSolver(g, LAM_FE, EPS_W, _opt_fe(), order=1)
    with pytest.raises(ValueError, match="film_background"):
        sr.sample_pump(types_field(g), regs, LAM_FE)
    assert ps.n_superstrate == 1.0
    # a curved mesh would put the one-sided points on the wrong side of curved interfaces
    curved = dataclasses.replace(g, mesh_spec=ParticleMeshSpec(symmetry="quarter", curve_order=2, **MESH))
    with pytest.raises(NotImplementedError, match="straight-sided"):
        sr.sheet_region(curved, "x", "spacer")
    with pytest.raises(NotImplementedError, match="straight-sided"):
        sr.metal_surface_region(curved, "x", "particle")
    with pytest.raises(ValueError, match="boolean mask"):
        sr.metal_surface_region(g, "x", "particle", where=lambda p: np.ones(3))


def types_field(g):
    """A minimal stand-in for an FEMField: sample_pump must refuse before it evaluates anything."""
    import types
    return types.SimpleNamespace(mesh=g.mesh, total=None, mirror_class=(-1, 1))
