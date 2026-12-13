"""Stage 3 (NGSolve optics): default layered builder, eps assembler, FEM solver.

The heavy ngsolve/netgen-dependent names are re-exported LAZILY (PEP 562) so that
`import dynameta.optics` -- and the pure `dynameta.optics.tmm_reference` submodule --
work WITHOUT ngsolve installed (e.g. the numpy/scipy-only CI test environment). Each
name imports its backing module only when first accessed.

STAR IMPORT IS EAGER BY DEFINITION (audit V-13, 2026-11-02): `from dynameta.optics import *`
resolves every name in `__all__` below, and most of them live in modules that import netgen/ngsolve
at module level (measured then: ngsolve + netgen loaded, against scipy only for
`import dynameta.optics`); without the [solvers] extra it raises that ImportError. Not every name is
an NGSolve name: the chi(2) names (`Chi2Tensor`, `from_spectrum_directory`) are pure numpy, and
`optics.shg_gap2d`, `optics.particle_on_film` and `optics.shg_reciprocity` import ngsolve lazily
(at first use), so resolving their names alone does not import it (checked 2026-12-12). The lazy
guarantee covers `import dynameta.optics` and NAMED submodule imports
(`from dynameta.optics import tmm_reference`), not `*`.
"""

import importlib

_LAZY = {
    "LayeredOpticalBuilder": "dynameta.optics.ngsolve_layered",
    "OpticalGeometry":       "dynameta.optics.ngsolve_layered",
    "assemble_eps_cf":       "dynameta.optics.eps_assembler",
    "solve_fem":             "dynameta.optics.solver",
    "solve_fem_pols":        "dynameta.optics.solver",
    "FEMFactorCache":        "dynameta.optics.solver",
    "pardiso_available":     "dynameta.optics.solver",
    # v0.16: the 2-D periodic TM finite-element referee (NGSolve, like every name here)
    "solve_fem_2d_tm":       "dynameta.optics.fem_2d_tm",
    "solve_design_2d_tm":    "dynameta.optics.fem_2d_tm",
    "make_fem_2d_tm_optical_solver": "dynameta.optics.fem_2d_tm",
    # 2-D film-coupled gap-cavity FEM + undepleted-pump SHG (sheet / metal-surface / bulk chi(2)).
    # optics.shg_gap2d holds ngsolve behind dynameta.lazy_import.LazyModule, so RESOLVING these names
    # does not import ngsolve -- only meshing/solving (ShgGap2D(...)) does.
    "ShgGap2D":              "dynameta.optics.shg_gap2d",
    "GapCavity2D":           "dynameta.optics.shg_gap2d",
    # chi(2) tensors (pure numpy): the class, its JSON file format and the reader of a folder of
    # three-column text spectra
    "Chi2Tensor":            "dynameta.optics.chi2",
    "from_spectrum_directory": "dynameta.optics.chi2",
    # the field of one FEM solve, and scattered-field solves against a caller-supplied background
    "FEMField":              "dynameta.optics.solver",
    "ScatteredFieldFEM":     "dynameta.optics.solver",
    # a rounded particle with a shell on thin films: geometry, and second-harmonic emission of one
    # particle into every direction by reciprocity (modules import ngsolve lazily)
    "ParticleOnFilm":        "dynameta.optics.particle_on_film",
    "ParticleSpec":          "dynameta.optics.particle_on_film",
    "FilmLayer":             "dynameta.optics.particle_on_film",
    "ParticleMeshSpec":      "dynameta.optics.particle_on_film",
    "build_particle_on_film": "dynameta.optics.particle_on_film",
    "ParticleFieldSolver":   "dynameta.optics.shg_reciprocity",
    "EmissionBasis":         "dynameta.optics.shg_reciprocity",
    "emission_basis":        "dynameta.optics.shg_reciprocity",
}
__all__ = list(_LAZY)


def __getattr__(name):
    # Only the re-exported names are handled here; submodules (tmm_reference, solver, ...)
    # fall through to normal submodule import, so this never recurses.
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
