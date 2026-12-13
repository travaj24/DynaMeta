# 2-D gap-cavity SHG (`dynameta.optics.shg_gap2d`)

A 2-D periodic TM/TE frequency-domain FEM for film-coupled strip cavities ("nanopatch on mirror" in
cross-section) with undepleted-pump second-harmonic generation from three kinds of source: a chi(2)
**sheet** on a dielectric interface, the **metal-surface** nonlinearity on any metal face, and a
**bulk** chi(2) in any layer. Scalar formulation, mirror half cell: a pump solve plus a full set of
second-harmonic responses takes about a second.

It complements `optics.shg_fem` (3-D; one normal Rudnick-Stern sheet on the top-most metal surface,
vacuum radiator). Nothing in `shg_fem` is changed.

## Quick start

```python
from dynameta.optics.shg_gap2d import (GapCavity2D, GapLayer, StripSpec, ShgGap2D, Chi2Tensor,
                                        SheetSource, MetalSurfaceSource, BulkSource)
cavity = GapCavity2D(period_m=768e-9, substrate="Si",
                     layers=(GapLayer("au", "Au", 75e-9),
                             GapLayer("gap", "TiO2", 3e-9, band_top=True, band_bottom=True),
                             GapLayer("pah", "PAH", 1e-9)),
                     strip=StripSpec("Ag", 122e-9, 122e-9, corner_radius_m=8e-9,
                                     shell_material="PVP", shell_thickness_m=3e-9),
                     materials=registry)                 # MaterialRegistry or dict of Material
sim = ShgGap2D(cavity)
lam = sim.find_resonance(np.arange(1000e-9, 1500e-9, 10e-9))
sol = sim.solve_linear(lam)                              # R0, A, T, A_by_material
res = sim.solve_sh(sol, {"tio2": SheetSource("gap", tensor, phi_rad=0.3),
                         "au":   MetalSurfaceSource("film:au", 1.35e-18),
                         "ag":   MetalSurfaceSource("strip:bottom", 1.35e-18)})
total = res["tio2"] + res["au"] + res["ag"]              # coherent sum
total.eta(na=0.7), total.power_by_order("te"), total.theta_deg()
```

`examples/shg_gap_cavity_2d.py` is a runnable version. For sweeps over crystal angle, tensor
dispersion or texture use the *bases* (`sheet_basis`, `bulk_basis`, `metal_basis`): they hold the
response to each unit tensor element, so any tensor is a contraction with no further solves.

## Formulation

Time dependence `exp(-i w t)`, `Im eps > 0` is loss (`constants.SOLVER_TIME_CONVENTION`). The
structure is invariant along y and periodic along x; z is the stack normal.

| | equation | weak form (lengths in nm) |
|---|---|---|
| TM, `H = H_y` | `curl[(1/eps) curl H] - k0^2 H = -i W curl(P/eps)` | `int (1/eps) grad H . grad v - k0^2 H v = -i (k0/Z0) int (1/eps)(P/eps0) . (-dv/dz, dv/dx)` |
| TE, `E = E_y` | `-lap E - k0^2 eps E = k0^2 P_y/eps0` | `int grad E . grad v - k0^2 eps E v = k0^2 int (P_y/eps0) v` |

`E_x = -i Z0/(k0 eps) dH/dz`, `E_z = +i Z0/(k0 eps) dH/dx`. The pump is a unit plane wave launched
downward from an interior line source; PML above (vacuum) and below (substrate).

Two-step SHG: (1) TM pump solve; (2) `P_i(2w) = eps0 chi_ijk E_j E_k` from the pump's `E_x`, `E_z`;
(3) `P_x`, `P_z` radiate **TM** second harmonic (H_y problem at 2w), `P_y` radiates **TE** second
harmonic (E_y problem at 2w); (4) the upward field is Fourier-analysed on a probe line into
diffraction orders. `P_y` appears for a crystal rotated in plane or for y-indexed tensor elements,
so all 27 elements contracted with a TM pump are covered. The pump itself is always TM (the gap
plasmon); `solve_linear(pol="te")` exists for linear spectra only.

### Sheets are thin volume bands

A normal polarization sheet has no boundary-form representation in these spaces (the same obstacle
`shg_fem` documents for H(curl)). A sheet `P_s` is therefore a volume band of thickness
`Gap2DMeshSpec.band_m` carrying `P = P_s/band_m`, **inside the medium the sheet belongs to**, driven
by the pump field in the band itself. Bands are declared on the geometry (`GapLayer.band_top`,
`band_bottom`; the strip always carries a conformal band in its shell) and exist within
`source_margin_m` of the strip only.

Default `band_m = 0.1 nm`. Measured 2026-12-12 on the 3 nm TiO2 cavity (period 768 nm, 1268 nm pump)
with the illustrative synthetic sheet tensor of `tests/test_shg_gap2d.py` (`SHEET`: xxx = -5e5,
xzz = -2e4, zxx = -1e4, zzz = -5e3, xxz = -3e4, zzx = 6e3 pm^2/V; round numbers, not a material):

| band (nm) | 1.0 | 0.5 | 0.25 | 0.1 | 0.05 | 0.025 |
|---|---|---|---|---|---|---|
| sheet, full synthetic tensor (1e-18 m^2/W) | 0.891 | 0.936 | 0.967 | 0.988 | 0.995 | 0.998 |
| its chi_xxx alone (1e-20) | 2.47 | 4.50 | 5.91 | 6.92 | 7.29 | 7.46 |
| Au face chi_perp (1e-20) | 3.60 | 3.66 | 3.70 | 3.72 | 3.72 | 3.73 |

A single element's row scales as the square of its value, so the RATIOS along a row do not depend on
the tensor; the full-tensor row does (it mixes elements with different band dependences).

The slow element is `chi_xxx`: `E_x` changes by tens of percent per nm just below the surface, so
terms driven by `E_x^2` depend on the depth at which the "surface" field is taken. That is a
property of the sheet idealisation (a first-principles slab tensor is itself spread over ~1-2 nm),
not a discretisation error; treat `E_x`-driven sheet terms as uncertain by a factor ~2.

### Symmetry sectors

Only the half cell `x in [0, P/2]` is meshed. The TM pump at normal incidence has `E_x` even and
`E_z` odd in x, so each term `chi_ijk E_j E_k` has x-parity `(-1)^(number of z among j,k)` and
radiates into one sector:

| SH pol. | sector | walls | sources | 0th order? |
|---|---|---|---|---|
| TM | E | Neumann (H_y even) | `P_x` even, `P_z` odd: xxx, xzz, zzx | yes |
| TM | O | Dirichlet (H_y odd) | `P_x` odd, `P_z` even: zzz, zxx, xxz, metal chi_perp, chi_par | **no** |
| TE | E | Neumann (E_y even) | `P_y` even: yxx, yzz | yes |
| TE | O | Dirichlet (E_y odd) | `P_y` odd: yxz | **no** |

Both sectors are always solved. A model that keeps the pump's symmetry walls at 2w drops the whole
"O" sector: all of `chi_zzz` and all of the metal `chi_perp` emission. Consequence for experiments:
in a perfectly periodic array whose period is below the SH wavelength (only the 0th order radiates),
those sources emit nothing into the far field at normal incidence.

Laterally textured sheets (one tensor per grain) are handled by splitting each grain's source into
its mirror-even and mirror-odd parts (`sheet_basis(..., segments_m=...)`,
`Chi2Basis.response_segments`); a grain boundary is forced at x = 0.

## Conventions

* **Amplitudes** are peak complex amplitudes. `P_i(2w) = eps0 chi_ijk E_j E_k`, full sum over j,k,
  **no factor 1/2**. With Boyd's `E(t) = E e^{-iwt} + c.c.` the same chi gives 1/4 of the SH power.
  For a tabulated d coefficient (`d = chi_Boyd / 2`) use `chi = d`; a chi(2) quoted in the
  `E e^{-iwt} + c.c.` convention -- the usual one for first-principles and textbook values -- is
  twice this library's chi: divide by 2. Ratios between sources do not depend on this.
* **Units**: sheet chi in m^2/V, bulk chi in m/V, lengths in metres in the API.
* **Tensor axes**: z is the stack normal (up), x the pump field direction, y the invariant axis.
  `phi_rad` rotates the crystal about +z: `chi_lab = Rz(phi) Rz(phi) Rz(phi) chi_crystal`.
  `Chi2Tensor.mirrored_z()` gives the opposite-face tensor (odd number of z indices flips sign);
  `inplane_isotropic()` the rotational average of the tensor.
* **Dispersion**: `Chi2Tensor.from_spectrum_files({...: path}, unit=1e-24)` reads three-column text
  spectra (fundamental photon energy in eV, imaginary part, real part); the file values are used as
  given, so `unit` also carries any convention factor (e.g. `unit=0.5e-24` for a pm^2/V tensor
  quoted in the `+ c.c.` convention). `solve_sh` evaluates at the pump photon energy; off-table
  energies raise. `energy_shifted(dE)` reads the spectrum at `E + dE`.
* **Metal surface**: `P = eps0 [chi_perp E_n^2 n + 2 chi_par E_t E_n t]`, `n` the outward metal
  normal, `E_n` just inside the metal (`eps_d E_n,d / eps_m`; checked against direct sampling
  0.15 nm inside Au to 0.8%). `chi_par` is the `par-par-perp` element.
* **Sheet placement** (`MetalSurfaceSource.placement`). A normal sheet radiates as
  `1/eps(2w)` of the medium it sits in. `"dielectric"` (default) puts it in the adjacent dielectric,
  `"vacuum"` multiplies the normal amplitude by `eps_d(2w)` (Sipe's vacuum-gap convention),
  `"metal"` by `eps_d(2w)/eps_m(2w)`. For TiO2 next to Au this spans a factor ~25 in power up and
  ~5 down: it must be chosen to match the convention under which `chi_perp` was measured.
* **Outputs**: `SHResult.power_by_order(pol)` in W per metre of y per unit cell; `eta(pol, na)` =
  cell-averaged upward SH intensity / pump intensity^2 (m^2/W); `theta_deg()`; `power(na=...)`
  keeps orders with `|sin theta| <= na`. Results add coherently and scale by complex numbers.
  `LinearSolution`: `R0` (specular), `A`, `T`, `R_total = 1 - A - T`.

## Validation (tests/test_shg_gap2d.py; all fast)

| gate | result |
|---|---|
| tangential sheet in vacuum, `H = W P_s/2` | 0.4% (limited by the PML's 4e-5 pump reflection) |
| normal sheet in vacuum, first order | 0.2% |
| y sheet in vacuum (TE channel), `E = K P_s/(2 eps0)` | 0.4% |
| energy balance `R0 + A + T` (TM on resonance; TE) | 1.000 +- 2e-3 |
| pump amplitude x2 | SH power x16 to 1e-6 |
| zero tensor | exactly 0 |
| selection rule | zzz/zxx/xxz/metal: 0th order < 1e-20 of total |
| phi -> phi + 180 deg | 0th-order amplitude changes sign; +-1 orders swap; power unchanged |
| in-plane-isotropic tensor | phi-independent to 1e-9, no TE |
| per-grain segments | reassemble the uniform sheet to 1e-6 |
| regression pins of the module's own outputs (synthetic sheet tensor, metal faces, bulk, field enhancement), recorded 2026-12-12 on Windows / Python 3.14 / ngsolve 6.2.2608 | tolerance 1% (2% for the partially cancelling Au + Ag sum) |

Mesh convergence (order 3 -> 5, 1 nm -> 0.5 nm gap elements, 30k -> 200k unknowns): no change in
four digits in R, A, field enhancement or any SH number.

## Limits

* Normal incidence, vacuum superstrate, mirror-symmetric cell, strip centred in the period.
* A strip is not a cube: no confinement along y, no corner hot spots; resonances sit 60-100 nm red
  of the 3-D cube and field enhancement is lower. Trends and symmetry arguments transfer; absolute
  efficiencies do not.
* Local response. No nonlocal/quantum corrections, no bulk-metal (gamma, delta') terms.
* Sources exist only within `source_margin_m` of the strip (the bare film outside contributes
  nothing here).
* A strip without a shell has no band under its bottom face (an AdvisoryWarning says so).
* Rayleigh anomalies: when the pump or the SH wavelength is within a few percent of `period/m` an
  order is at grazing, the PML does not absorb it and the result is unphysical (`solve_linear`
  warns when the energy balance breaks; the SH solve has no such guard). Choose periods whose
  `period/m` values avoid both the pump and the SH bands.
* Undepleted pump, CW.
