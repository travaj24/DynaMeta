"""SHG from a film-coupled strip cavity in 2-D (dynameta.optics.shg_gap2d).

Si / Au 75 nm / TiO2 3 nm / PAH 1 nm / Ag strip 122 x 122 nm (8 nm corners, 3 nm PVP shell) / vacuum,
period 768 nm, TM pump at the gap-plasmon resonance.  Three second-harmonic sources are compared:
a chi(2) SHEET at the top TiO2 surface (a constant, SYNTHETIC tensor of round illustrative values,
optionally rotated in plane; replace it by your material's tensor, e.g. Chi2Tensor.from_file), the METAL
surface nonlinearity of the two faces bounding the gap, and a BULK chi(2) in the TiO2.

Run:  python examples/shg_gap_cavity_2d.py        (needs the [solvers] extra: ngsolve; ~15 s)

The metal permittivities below are two-point tables (fundamental + second harmonic near 1268 nm,
Johnson & Christy) so the example is self-contained; use RefractiveIndexInfoOptical or a full
TabulatedOptical for real work.
"""
import math

import numpy as np

from dynameta.materials.material import Material, MaterialRegistry
from dynameta.materials.optical_model import ConstantOptical, TabulatedOptical
from dynameta.optics.shg_gap2d import (BulkSource, Chi2Tensor, GapCavity2D, GapLayer,
                                        MetalSurfaceSource, SheetSource, ShgGap2D, StripSpec)


def two_point(lam_w, eps_w, eps_2w):
    """eps table valid on [lam_w / 2 - 60 nm, lam_w + 60 nm] (flat outside the two anchor points)."""
    lam = np.array([0.5 * lam_w - 60e-9, 0.5 * lam_w, lam_w, lam_w + 60e-9])
    return TabulatedOptical(lam, np.array([eps_2w, eps_2w, eps_w, eps_w]))


def main():
    lam0 = 1268e-9
    reg = MaterialRegistry()
    reg.add(Material("Au", two_point(lam0, -72.94 + 6.39j, -11.82 + 1.25j), is_metal=True))
    reg.add(Material("Ag", two_point(lam0, -84.66 + 1.87j, -18.36 + 0.48j), is_metal=True))
    reg.add(Material("TiO2", two_point(lam0, 4.692, 5.036)))
    for name, n in (("Si", 3.5), ("PAH", 1.468), ("PVP", 1.5)):
        reg.add(Material(name, ConstantOptical(n ** 2)))

    cavity = GapCavity2D(
        period_m=768e-9, substrate="Si",
        layers=(GapLayer("au", "Au", 75e-9),
                GapLayer("gap", "TiO2", 3e-9, band_top=True, band_bottom=True),
                GapLayer("pah", "PAH", 1e-9)),
        strip=StripSpec("Ag", 122e-9, 122e-9, corner_radius_m=8e-9,
                        shell_material="PVP", shell_thickness_m=3e-9),
        materials=reg)
    sim = ShgGap2D(cavity)
    print("mesh: {} elements, {} unknowns".format(sim.n_elements, sim.ndof))

    lam = sim.find_resonance(np.arange(1220e-9, 1320e-9, 10e-9), layer="gap")
    sol = sim.solve_linear(lam)
    enh = sim.gap_enhancement(sol, "gap")
    print("resonance {:.0f} nm:  R0 = {:.3f}  A = {:.3f}  T = {:.3f}   |Ez|/E0 avg/max = {:.1f}/{:.1f}".format(
        lam * 1e9, sol.R0, sol.A, sol.T, enh["Ez_avg"], enh["Ez_max"]))

    # SYNTHETIC sheet tensor (pm^2/V -> m^2/V via unit): round, illustrative values with the structure
    # of a low-symmetry oxide surface (mirror plane normal to y); x, y in plane, z = surface normal
    tio2 = Chi2Tensor.from_components({"xxx": -5e5, "xzz": -2e4, "zxx": -1e4, "zzz": -5e3,
                                       "xxz": -3e4, "zzx": 6e3, "xyy": -1e5, "yxy": -4e4,
                                       "zyy": 5e3, "yyz": 2e3}, unit=1e-24, kind="sheet")
    chi_perp = 1.35e-18                                     # m^2/V (Krause et al. 2004, Au)
    res = sim.solve_sh(sol, {
        "TiO2 sheet, phi = 0":      SheetSource("gap", tio2),
        "TiO2 sheet, phi = 90 deg": SheetSource("gap", tio2, phi_rad=0.5 * math.pi),
        "Au film face":             MetalSurfaceSource("film:au", chi_perp),
        "Ag strip bottom face":     MetalSurfaceSource("strip:bottom", chi_perp),
        # a tabulated d coefficient of 1 pm/V: chi = d in this library's peak-amplitude convention
        "bulk TiO2, d = 1 pm/V":    BulkSource("gap", Chi2Tensor.from_components({"xxx": 1e-12, "zzz": 1e-12})),
    })
    res["Au + Ag (coherent)"] = res["Au film face"] + res["Ag strip bottom face"]
    print("{:28s} {:>12s} {:>12s} {:>12s}   orders (deg): {}".format(
        "source", "eta TM", "eta TE", "eta order 0", np.round(res["Au film face"].theta_deg(), 1)))
    for name, r in res.items():
        i0 = int(np.where(r.orders == 0)[0][0])
        e0 = r.power_by_order()[i0] / (r.pump_intensity ** 2 * r.period_m)
        print("{:28s} {:12.3e} {:12.3e} {:12.3e}".format(name, r.eta("tm"), r.eta("te"), e0))
    print("eta = upward SH intensity / pump intensity^2 (m^2/W); peak-amplitude convention, no factor 1/2")


if __name__ == "__main__":
    main()
