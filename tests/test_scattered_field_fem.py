"""Gates for the field-returning solve and the caller-background scattered-field solver.

1. solve_fem(return_field=True) returns the SAME OpticalResult plus the field, and that field is the
   physical one: in the superstrate buffer of a sub-wavelength cell it is the incident wave plus the
   reported reflection, exp(-i k z) + r exp(+i k z).  Premise: the cell reflects appreciably and r
   is far from the bare-substrate value, so the check cannot pass on the background alone.
2. ScatteredFieldFEM IS solve_fem's operator with the background handed in: given the same mesh,
   walls, PML and two-medium background it reproduces solve_fem's scattered GridFunction to
   round-off.  This pins the new class to the validated solver instead of to a second derivation.
3. One factorization serves many right-hand sides (linearity; the matrix is not rebuilt).
4. Anti-silent-failure guards: an unknown Dirichlet wall or source region is refused (netgen drops
   unknown names silently), a tensor eps is refused, and solve_fem_sourced refuses a
   symmetry-reduced mesh (it would leave every wall natural).

ngsolve-gated."""

import math
import warnings

import numpy as np
import pytest

pytest.importorskip("ngsolve")

import ngsolve as ng                                                             # noqa: E402

from dynameta.materials import Material, MaterialRegistry, ConstantOptical      # noqa: E402
from dynameta.geometry import Design, Inclusion, Layer, Stack, UnitCell          # noqa: E402
from dynameta.geometry.cross_section import centered_circle                     # noqa: E402
from dynameta.geometry.specs import Mesh3DSpec, OpticalSpec                     # noqa: E402
from dynameta.core.eps_field import EpsField                                    # noqa: E402
from dynameta.optics.ngsolve_layered import LayeredOpticalBuilder               # noqa: E402
from dynameta.optics.eps_assembler import assemble_eps_cf                       # noqa: E402
from dynameta.optics.resonance import _outgoing_sqrt                            # noqa: E402
import dynameta.optics.solver as S                                              # noqa: E402

LAM = 1300e-9
PER = 400e-9
N_SUB = 1.5 + 0j
ORDER = 2
_CACHE = {}


def _design():
    reg = MaterialRegistry()
    for nm, e in (("air", 1.0), ("glass", 1.5 ** 2), ("pil", 3.0 ** 2 + 0.2j)):
        reg.add(Material(nm, ConstantOptical(complex(e))))
    cell = UnitCell.square(PER)
    stack = Stack(layers=[Layer("slab", 250e-9, "air",
                                inclusions=[Inclusion(shape=centered_circle(cell, 130e-9), material="pil")])],
                  superstrate_material="air", substrate_material="glass")
    m3 = Mesh3DSpec(pml_thk_m=500e-9, superstrate_buffer_m=700e-9, substrate_buffer_m=500e-9,
                    maxh_superstrate_m=130e-9, maxh_substrate_m=130e-9, maxh_background_m=90e-9,
                    maxh_inclusion_m=60e-9, fem_order=ORDER, symmetry="quarter")
    return Design(name="scattered_fem", unit_cell=cell, stack=stack, electrodes=[], materials=reg,
                  mesh_3d=m3)


def _setup():
    if not _CACHE:
        d = _design()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                  # the opt-in symmetry hint
            geo = LayeredOpticalBuilder(d).build()
        ebr = {r: EpsField(scalar=complex(d.materials.get(geo.material_by_region[r]).eps(LAM)))
               for r in geo.mesh.GetMaterials()}
        _CACHE["v"] = (d, geo, assemble_eps_cf(geo, ebr))
    return _CACHE["v"]


def _opt():
    return OpticalSpec(polarization="x", linear_solver="sparsecholesky", num_threads=2)


def _background(geo):
    """The two-medium background exactly as solve_fem builds it (x-pol, normal incidence)."""
    k0 = 2.0 * math.pi / (LAM * 1e9)
    kz_sub = _outgoing_sqrt(complex((N_SUB * k0) ** 2))
    z_int = geo.z_intervals_nm["substrate"][1]
    E_bg, _E_inc, eps_bg, R0, _T0 = S._layered_background(
        "x", k0, 0.0, 0.0, 0.0, complex(k0), kz_sub, z_int, 1.0 + 0j, N_SUB ** 2, 1.0 + 0j, N_SUB)
    return k0, E_bg, eps_bg, R0


def _pml(geo):
    return [(ng.pml.HalfSpace(point=(0, 0, geo.z_super_interface_nm), normal=(0, 0, 1), alpha=1j), "pml_top"),
            (ng.pml.HalfSpace(point=(0, 0, geo.z_sub_interface_nm), normal=(0, 0, -1), alpha=1j), "pml_bot")]


def _source_regions(geo):
    # everything that is neither cladding nor PML: the structure layer (background + inclusion)
    keep = [r for r in dict.fromkeys(geo.mesh.GetMaterials())
            if geo.role_by_region.get(r) not in ("pml", "substrate", "superstrate")]
    assert keep
    return "|".join(keep)


def test_return_field_is_the_physical_field_and_leaves_the_result_unchanged():
    _d, geo, eps_cf = _setup()
    plain = S.solve_fem(geo, LAM, eps_cf, _opt(), order=ORDER, n_sub=N_SUB)
    res, fld = S.solve_fem(geo, LAM, eps_cf, _opt(), order=ORDER, n_sub=N_SUB, return_field=True)
    assert isinstance(fld, S.FEMField) and fld.order == ORDER and fld.mesh is geo.mesh
    # same solve twice: a direct LDL^T is reproducible to round-off, not necessarily bitwise
    assert abs(res.r - plain.r) < 1e-10 and abs(res.T - plain.T) < 1e-10
    k0, _E_bg, _eps_bg, R0 = _background(geo)
    # premise: the structure matters (r is not the bare-glass Fresnel value)
    assert abs(res.r - R0) > 0.05, (res.r, R0)
    # total field in the superstrate buffer = incident + reflected 0-order (period < lambda: the
    # other orders are evanescent; 300 nm above the structure they have decayed by > e^-4)
    z_lo, z_hi = geo.z_intervals_nm["superstrate"]
    zs = np.linspace(z_lo + 300.0, z_hi - 60.0, 5)
    P = geo.period_x_nm
    err = 0.0
    for z in zs:
        ex = np.mean([complex(fld.total(geo.mesh(fx * P, fy * P, float(z)))[0])
                      for fx in (0.2, 0.5, 0.8) for fy in (0.2, 0.5, 0.8)])
        err = max(err, abs(ex - (np.exp(-1j * k0 * z) + res.r * np.exp(1j * k0 * z))))
    # coarse mesh (lambda/10 in the buffer, order 2) and a 9-point lateral mean: measured 2.2e-3
    # (2026-12-12, 423 elements); the same solve's two-wave fit residual is 2.7e-3
    assert err < 3e-2, err


def test_scattered_field_fem_reproduces_solve_fem_to_roundoff():
    _d, geo, eps_cf = _setup()
    _res, fld = S.solve_fem(geo, LAM, eps_cf, _opt(), order=ORDER, n_sub=N_SUB, return_field=True)
    ref = fld.gfu.vec.FV().NumPy().copy()
    _k0, E_bg, eps_bg, _R0 = _background(geo)
    sf = S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), eps_bg_cf=eps_bg, order=ORDER,
                             dirichlet="sym_x", pml=_pml(geo), source_bonus_intorder=0)
    out = sf.solve(E_bg)
    assert sf.linear_solver == "sparsecholesky" and sf.relres is not None and sf.relres < 1e-8
    got = out.gfu.vec.FV().NumPy()
    assert got.shape == ref.shape
    # identical matrix and right-hand side -> identical field up to the factorization's round-off
    # (measured 4.8e-14 relative, 2026-12-12)
    assert np.max(np.abs(got - ref)) < 1e-8 * np.max(np.abs(ref)), np.max(np.abs(got - ref)) / np.max(np.abs(ref))


def test_source_region_restriction_and_many_right_hand_sides_share_one_factorization():
    _d, geo, eps_cf = _setup()
    _k0, E_bg, eps_bg, _R0 = _background(geo)
    whole = S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), eps_bg_cf=eps_bg, order=ORDER,
                                dirichlet="sym_x", pml=_pml(geo))
    ref = whole.solve(E_bg).gfu.vec.FV().NumPy().copy()
    sf = S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), eps_bg_cf=eps_bg, order=ORDER,
                             dirichlet="sym_x", pml=_pml(geo), source_regions=_source_regions(geo))
    inv = sf._inv
    a = sf.solve(E_bg).gfu.vec.FV().NumPy().copy()
    # eps == eps_bg outside the structure layer, so restricting the right-hand side changes nothing
    assert np.max(np.abs(a - ref)) < 1e-9 * np.max(np.abs(ref))
    b = sf.solve(2.5j * E_bg, new_gridfunction=True).gfu.vec.FV().NumPy()
    assert sf.n_solves == 2 and sf._inv is inv                 # no second factorization
    assert np.max(np.abs(b - 2.5j * a)) < 1e-9 * np.max(np.abs(a))
    sf.release()
    with pytest.raises(RuntimeError, match="released"):
        sf.solve(E_bg)


def test_order_by_region_raises_the_order_locally_and_moves_toward_the_uniform_high_order_field():
    """Base order 1 with order 2 on the structure layer: more unknowns than uniform order 1, fewer
    than uniform order 2, and a field in the structure closer to the uniform order-2 one.  Premise:
    order 1 and order 2 differ measurably there, so 'closer' is not vacuous."""
    _d, geo, eps_cf = _setup()
    _k0, E_bg, eps_bg, _R0 = _background(geo)
    kw = dict(eps_bg_cf=eps_bg, dirichlet="sym_x", pml=_pml(geo))
    hi_regions = _source_regions(geo).split("|")
    pts = [geo.mesh(0.3 * geo.period_x_nm, 0.25 * geo.period_y_nm, z)
           for z in np.linspace(*geo.z_intervals_nm["slab"], 7)[1:-1]]

    def probe(sf):
        tot = sf.solve(E_bg).total
        return np.array([complex(tot(p)[0]) for p in pts])

    s1 = S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), order=1, **kw)
    s2 = S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), order=2, **kw)
    sm = S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), order=1,
                             order_by_region={r: 2 for r in hi_regions}, **kw)
    assert s1.ndof < sm.ndof < s2.ndof, (s1.ndof, sm.ndof, s2.ndof)
    e1, e2, em = probe(s1), probe(s2), probe(sm)
    assert sm.max_order == 2 and sm.relres < 1e-8
    d1, dm = np.max(np.abs(e1 - e2)), np.max(np.abs(em - e2))
    # measured 2026-12-12 (423 elements; 1510 / 2775 / 5271 unknowns): d1 = 4.2e-2, dm = 2.7e-2.
    # The gain is modest here because the order-1 cladding of this tiny cell is itself coarse.
    assert d1 > 1e-2, d1                      # premise: the orders differ in the structure
    assert dm < 0.8 * d1, (dm, d1)
    with pytest.raises(ValueError, match="order_by_region"):
        S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), order=1, order_by_region={"nope": 2}, **kw)
    # first-kind elements: two thirds of the unknowns of the default order-2 space, and a direct
    # solve of them.  (No closeness claim on THIS mesh: at 423 elements the two order-2 spaces
    # differ pointwise by 5.9e-2, more than order 1 does from order 2 -- the top-order gradients
    # matter on a grossly under-resolved mesh.  The agreement quoted in ScatteredFieldFEM's
    # docstring was measured on a converged production mesh.)
    st = S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), order=2, type1=True, **kw)
    assert st.ndof < 0.75 * s2.ndof, (st.ndof, s2.ndof)
    et = probe(st)
    assert st.relres < 1e-8 and np.all(np.isfinite(et)) and np.max(np.abs(et - e2)) < 0.2


def test_scattered_field_fem_guards():
    _d, geo, eps_cf = _setup()
    _k0, _E_bg, eps_bg, _R0 = _background(geo)
    with pytest.raises(ValueError, match="dirichlet wall"):
        S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), eps_bg_cf=eps_bg, dirichlet="sym_x|no_such_wall")
    with pytest.raises(ValueError, match="source_regions"):
        S.ScatteredFieldFEM(geo.mesh, LAM, eps_cf, _opt(), eps_bg_cf=eps_bg, source_regions="no_such_region")
    tensor = ng.CoefficientFunction((2.0, 0, 0, 0, 2.0, 0, 0, 0, 2.0), dims=(3, 3))
    with pytest.raises(NotImplementedError, match="TENSOR"):
        S.ScatteredFieldFEM(geo.mesh, LAM, tensor, _opt(), eps_bg_cf=eps_bg)


def test_solve_fem_sourced_refuses_a_symmetry_reduced_mesh():
    _d, geo, eps_cf = _setup()
    assert geo.sym_x and geo.sym_y
    with pytest.raises(NotImplementedError, match="symmetry-reduced"):
        S.solve_fem_sourced(geo, LAM, eps_cf, OpticalSpec(polarization="x", linear_solver="umfpack"),
                            order=ORDER, n_sub=N_SUB, volume_current=ng.CoefficientFunction((1.0, 0.0, 0.0)))
