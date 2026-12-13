"""Fast gates of validation/shg_sphere_oracle.py: Mie theory and the surface second harmonic of a
sphere against the open-domain particle solver (optics.particle_on_film + optics.shg_reciprocity).

Analytic part (numpy / scipy only): the Mie code against Bohren & Huffman's worked example and energy
conservation; the reciprocity formula against a direct multipole solution of the radiating sheet; the
small-particle limit of Dadap, Shan & Heinz (2004).

Finite-element part (ngsolve-gated, coarse mesh A of the validation script, order 1, 2 threads):
absorption and the normal field inside the sphere against Mie, the overlaps of the metal-face term
against the exact semi-analytic reference.  Tolerances are the level-A measurements of 2026-12-12
(see the validation script) with margin; they catch a lost factor, a wrong mirror class or sign, a
wrong side of the interface, not the last per cent.
"""
import math
import os
import sys

import numpy as np
import pytest

pytest.importorskip("ngsolve")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from validation import shg_sphere_oracle as so                                      # noqa: E402


def test_mie_matches_bohren_huffman_and_conserves_energy():
    qe, qs, _qa, qb = so.efficiencies(1.55 + 0j, 2 * math.pi * 0.525 / 0.6328)
    assert abs(qe - 3.10543) < 6e-6 and abs(qs - 3.10543) < 6e-6 and abs(qb - 2.92534) < 6e-6
    s = so.mie("2w")
    assert abs(s.qabs_volume() / s.efficiencies()[2] - 1) < 1e-10        # Qext - Qsca = internal absorption


def test_reciprocity_equals_direct_multipoles_and_reaches_the_dadap_limit():
    for a in (2.5, 35.0):
        sh = so.SphereSHG(a, [0, 0, a + 2.0], so.LAM_P, so.EPS["w"][1], so.EPS["2w"][1], nt=32, nphi=64)
        for cp, cq in ((1.0, 0.0), (0.0, 1.0), (1.0, 0.4j)):
            sh.direct_setup(cp, cq, L=10)
            for th, ph in ((0.4, 0.3), (1.1, 1.3)):
                ir = sh.intensity_recip(th, ph, cp, cq)
                assert np.abs(ir - sh.intensity_direct(th, ph)).max() < 1e-10 * ir.sum()
                if a < 3.0 and cq != 0.4j:
                    assert abs(sh.intensity_dadap(th, ph, cp, cq).sum() / ir.sum() - 1) < 1e-2   # measured <= 4e-3


@pytest.fixture(scope="module")
def coarse_run():
    from dynameta.optics import shg_reciprocity as sr
    g = sr.direction_grid((0.7,), (1,), 2)                      # the normal + 2 oblique directions
    return so.run_case("A", 1, False, threads=2, grid=g, rays=False)


def test_linear_field_of_the_open_domain_solver_matches_mie(coarse_run):
    for tag in ("w", "2w", "diel"):
        e = so.lin_errors(coarse_run, tag)
        assert abs(e["W_rel"]) < 0.02, (tag, e)                    # measured -0.5 / -1.0 / -1.0 %
        assert e["fn_in"] < 0.10, (tag, e)                         # measured 4-7 %
        assert e["fn_out"] < 0.25, (tag, e)                        # measured 11-18 %


def test_metal_face_overlaps_match_the_semi_analytic_reference(coarse_run):
    R = coarse_run
    _s, M, _sig = so.shg_reference(R["theta"], R["phi"], with_sigma=False)
    N = R["N"]
    assert np.all(N[0] == 0.0)                                    # nothing along the axis
    # measured (level A, 6 nm facets): perp 0.064, par 0.016 -- with the true normals of the rounded
    # box; with the facet normals perp was 0.14.  What remains is the field error on the straight mesh.
    for j, tol in ((0, 0.12), (1, 0.05)):
        err = np.abs(N[1:, :, j] - M[1:, :, j]).max() / np.abs(M[1:, :, j]).max()
        assert err < tol, (j, err)


def test_one_sided_points_stay_inside_the_mesh(coarse_run):
    """On the sliver facets of a near-sphere next to a mirror plane the 0.02 nm nudge along the facet
    normal used to carry points out of the quarter mesh (sample_pump / emission_basis then raised)."""
    assert coarse_run["n_points_outside_mesh"] == (0, 0)


def test_curved_mesh_is_refused_or_sampled_on_the_right_side():
    """On a curved mesh (curve_order=2) the 0.02 nm nudge along the straight facets is smaller than the
    facet sag h^2 / 8R: at commit ac5e9809 41 % of the 'just outside' points lay INSIDE the metal and the
    chi_perp emission came out 99 % low, silently.  Either refusing the curved mesh or sampling on the
    right side passes."""
    from dynameta.optics import shg_reciprocity as sr
    from dynameta.optics.particle_on_film import eps_cf
    g = so.build_sphere("A", curve=2)
    try:
        reg = sr.metal_surface_region(g, "sph", "particle")
    except NotImplementedError:
        return
    P = np.column_stack([np.maximum(reg.points_rec_nm[:, 0], 1e-6), np.maximum(reg.points_rec_nm[:, 1], 1e-6),
                         reg.points_rec_nm[:, 2]])
    v = np.asarray(eps_cf(g, {"med": 1.0, "metal": -50.0})(g.mesh(*[np.ascontiguousarray(P[:, i]) for i in range(3)]))).real
    assert np.all(v > 0)
