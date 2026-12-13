"""Second-harmonic emission of ONE film-coupled particle into all directions, by reciprocity
(dynameta.optics.particle_on_film + dynameta.optics.shg_reciprocity).

Au film / 6 nm dielectric spacer / 2 nm adhesion layer / Ag particle 60 x 60 x 40 nm (5 nm rounded
edges, 3 nm polymer shell) / air, one isolated particle inside lateral PML, quarter domain.  The pump
is a plane wave at normal incidence polarized along x.  Three second-harmonic sources are compared:
a chi(2) SHEET on the top surface of the spacer (an in-plane-polar element and the out-of-plane
one), a BULK chi(2) through the spacer, and the surface term of the two metal faces of the gap.

Run:  python examples/shg_particle_on_film.py       (needs the [solvers] extra: ngsolve; ~1 min)

The mesh here is deliberately COARSE so the example is quick; the numbers illustrate the workflow,
not a converged result (see docs/shg_reciprocity.md for the settings that are).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # run from a source checkout

import numpy as np                                                                      # noqa: E402

from dynameta.geometry.specs import OpticalSpec                                         # noqa: E402
from dynameta.materials import gold_johnson_christy, silver_johnson_christy             # noqa: E402
from dynameta.optics import shg_reciprocity as sr                                       # noqa: E402
from dynameta.optics.chi2 import Chi2Tensor                                             # noqa: E402
from dynameta.optics.particle_on_film import (FilmLayer, ParticleMeshSpec, ParticleOnFilm,   # noqa: E402
                                              ParticleSpec, build_particle_on_film)

LAM_PUMP = 900e-9
AU, AG = gold_johnson_christy(), silver_johnson_christy()


def eps_at(lambda_m):
    """Permittivity of every material in the design at one wavelength."""
    return {"air": 1.0, "Au": AU.optical.eps(lambda_m), "Ag": AG.optical.eps(lambda_m),
            "spacer_oxide": 2.4 ** 2, "adhesion_polymer": 1.47 ** 2, "shell_polymer": 1.5 ** 2}


def main():
    design = ParticleOnFilm(
        substrate_material="Au",
        layers=(FilmLayer("spacer", "spacer_oxide", 6e-9), FilmLayer("adhesion", "adhesion_polymer", 2e-9)),
        particle=ParticleSpec("Ag", (60e-9, 60e-9, 40e-9), corner_radius_m=5e-9,
                              shell_thickness_m=3e-9, shell_material="shell_polymer"),
        period_m=None)                                            # one isolated particle
    mesh = ParticleMeshSpec(symmetry="quarter", maxh_gap_m=7e-9, maxh_shell_m=8e-9, maxh_particle_m=18e-9,
                            maxh_substrate_near_m=14e-9, maxh_substrate_m=40e-9, maxh_superstrate_m=45e-9,
                            maxh_pml_m=60e-9, maxh_film_m=20e-9, near_margin_m=8e-9,
                            substrate_near_depth_m=20e-9, substrate_thickness_m=70e-9,
                            superstrate_buffer_m=110e-9, pml_thk_m=150e-9, lateral_buffer_m=90e-9,
                            lateral_pml_thk_m=140e-9)
    geom = build_particle_on_film(design, mesh)
    print("mesh: {} tetrahedra".format(geom.mesh.ne))

    # where the nonlinear sources sit (film sources cut to the neighbourhood of the particle)
    lim = 36e-9
    regions = [sr.sheet_region(geom, "spacer_top", "spacer", side="top", lateral_limit_m=lim),
               sr.layer_region(geom, "spacer_bulk", "spacer", lateral_limit_m=lim),
               sr.metal_surface_region(geom, "film_face", "substrate", lateral_limit_m=lim),
               sr.metal_surface_region(geom, "particle_faces", "particle")]

    opt = OpticalSpec(polarization="x", linear_solver="sparsecholesky", num_threads=4)

    # 1. pump field (normal incidence, x-polarized: one mirror class, one factorization)
    pump_solver = sr.ParticleFieldSolver(geom, LAM_PUMP, eps_at(LAM_PUMP), opt, order=1)
    pump = sr.sample_pump(pump_solver.solve_normal("x"), regions, LAM_PUMP,
                          film_background=pump_solver.normal_background_at)   # bare-film pump field
    pump_solver.release()
    print("pump field on the spacer top, rms |Ex|, |Ey|, |Ez| per unit incident field: {}".format(
        np.round(pump.rms("spacer_top"), 2)))

    # 2. reciprocal solves at the second harmonic -> overlap basis (all tensors, all directions)
    sh_solver = sr.ParticleFieldSolver(geom, 0.5 * LAM_PUMP, eps_at(0.5 * LAM_PUMP), opt, order=1)
    basis = sr.emission_basis(sh_solver, pump, sr.direction_grid((0.7, 0.9), (4, 2), 3), progress=print)

    # 3. any chi(2) is now a contraction
    sheet = Chi2Tensor.from_components({"zzz": 1e-20, "xzz": 5e-20}, kind="sheet")       # m^2/V
    bulk = Chi2Tensor.from_components({"zzz": 10e-12}, kind="bulk")                      # m/V (d = chi)
    cases = {
        "sheet, out-of-plane element zzz": [sr.TensorTerm("spacer_top", sheet.only("zzz").at())],
        "sheet, in-plane-polar element xzz": [sr.TensorTerm("spacer_top", sheet.only("xzz").at())],
        "sheet, xzz with the crystal turned 90 deg": [sr.TensorTerm("spacer_top", sheet.only("xzz").rotated(0.5 * math.pi).at())],
        "bulk zzz through the spacer": [sr.TensorTerm("spacer_bulk", bulk.at())],
        "metal faces, chi_perp = 1e-19 m^2/V on both": [sr.NormalTerm("film_face", 1e-19), sr.NormalTerm("particle_faces", 1e-19)],
    }
    density = 0.0625 / (66e-9) ** 2                               # particles per m^2 at 6.25 % coverage
    spot = math.pi * (1.0e-6) ** 2                                # uniform pump spot, 1 um radius
    print("\n{:46s} {:>12s} {:>12s} {:>10s}".format("source", "eta NA 0.7", "eta NA 0.9", "on axis"))
    for name, terms in cases.items():
        e7 = sr.array_efficiency(basis.sigma2(terms, 0.7), density, spot)
        e9 = sr.array_efficiency(basis.sigma2(terms, 0.9), density, spot)
        on_axis = basis.radiant_intensity(terms)[0, 0]
        print("{:46s} {:12.3e} {:12.3e} {:>10s}".format(name, e7, e9, "dark" if on_axis == 0.0 else "bright"))
    print("\neta = second-harmonic power / pump power^2 (1/W), particles radiating independently.")


if __name__ == "__main__":
    main()
