# Second-harmonic emission of a particle on a film (`optics.particle_on_film`, `optics.shg_reciprocity`)

Second-harmonic generation (SHG) from one metal particle standing on thin films on a substrate,
where the nonlinear source is any mix of

- a chi(2) **sheet** on either face of a film layer (a surface response, m^2/V),
- the same sheet spread over a **surface layer** of finite depth,
- a **bulk** chi(2) through a film layer (m/V),
- the **surface term of a metal face** (the film's top, the particle's faces),

and the result is the emission into every direction: a far-field pattern and the power inside a
collection aperture. It complements `optics.shg_gap2d` (the same sources for a 2-D strip) and
`optics.shg_fem` (one surface term on a periodic cell, specular order only).

## Quick start

```python
from dynameta.geometry.specs import OpticalSpec
from dynameta.optics import shg_reciprocity as sr
from dynameta.optics.chi2 import Chi2Tensor
from dynameta.optics.particle_on_film import (FilmLayer, ParticleOnFilm, ParticleSpec,
                                              ParticleMeshSpec, build_particle_on_film)

design = ParticleOnFilm("Au", (FilmLayer("spacer", "oxide", 3e-9),),
                        ParticleSpec("Ag", (120e-9, 120e-9, 120e-9), corner_radius_m=6e-9,
                                     shell_thickness_m=3e-9, shell_material="polymer"),
                        period_m=None)                       # one isolated particle
geom = build_particle_on_film(design, ParticleMeshSpec(symmetry="quarter"))
regions = [sr.sheet_region(geom, "top", "spacer", side="top", lateral_limit_m=70e-9),
           sr.metal_surface_region(geom, "film", "substrate", lateral_limit_m=70e-9)]
opt = OpticalSpec(polarization="x", linear_solver="sparsecholesky")

pump = sr.ParticleFieldSolver(geom, lam, eps_at(lam), opt)             # eps_at: {material: eps}
samples = sr.sample_pump(pump.solve_normal("x"), regions, lam,
                         film_background=pump.normal_background_at)    # the bare-film pump field
pump.release()                                                         # drop the pump factorization
basis = sr.emission_basis(sr.ParticleFieldSolver(geom, lam / 2, eps_at(lam / 2), opt), samples)

chi = Chi2Tensor.from_file("my_sheet_tensor.json").at(photon_energy_eV)   # (3, 3, 3), m^2/V
sigma2 = basis.sigma2([sr.TensorTerm("top", chi)], na=0.7)   # collected power / pump intensity^2
ux, uy, dI = basis.pattern([sr.TensorTerm("top", chi)])      # far-field pattern
```

`examples/shg_particle_on_film.py` is a complete, runnable version (about one minute).

## How it works

**Reciprocity.** A polarization P at the second harmonic radiates into direction u, polarization e,
with far-field amplitude proportional to the overlap of P with E_rec, the *linear* field of the same
structure at the second-harmonic wavelength when a unit plane wave of polarization e arrives from
direction u. With the undepleted-pump source P_i = eps0 chi_ijk E_j E_k the radiant intensity of one
particle is

    dP/dOmega = (k2^4 Z0 / 8 pi^2) I_pump^2 sum_e | sum_ijk chi_ijk M_ijk(u, e) |^2
    M_ijk(u, e) = integral of f_j f_k E_rec,i over the source region

(f = pump field per unit incident amplitude, k2 = vacuum wavenumber at the second harmonic). So one
set of linear solves at the second harmonic, one per direction and polarization, serves every
tensor on every region: the overlaps M are stored (`EmissionBasis`, with `save` / `load`) and a new
tensor, crystal orientation or source mix is a contraction that takes milliseconds.

**One particle, open domain.** `ParticleFieldSolver` takes the film stack as an analytic background
(`optics.layered_field`), the particle and its shell as the scatterer, and absorbs the scattered
field in the lateral, top and bottom PML regions that `build_particle_on_film(period_m=None)` makes.

**Mirror classes.** With the mirror planes x = 0 and y = 0 only a quarter of the structure is
meshed. An oblique plane wave is split into its four mirror classes; each class is one
factorization (its own symmetry walls) and one back-substitution per direction. A source term
chi_ijk belongs to exactly one class, given by the parity of the number of x and of y indices among
i, j, k, and overlaps only with the reciprocal field of that class. Keeping only the pump's walls at
the second harmonic would silently drop three of the four classes (all of chi_zzz and every
metal-surface term among them).

**Directions.** `direction_grid(na_edges, n_theta, n_phi)` is a Gauss-Legendre rule in cos(theta)
per numerical-aperture band times equally spaced azimuths in one quadrant; the band edges are the
apertures whose collected power is wanted, so `sigma2(na)` is a plain sum, with no interpolation.

## Source regions

| Builder | What it is | Term |
|---|---|---|
| `sheet_region(geom, name, layer, side=)` | sheet just inside `layer` at its top or bottom face | `TensorTerm(name, chi_sheet)` |
| `sheet_region(..., depth_m=d)` | the sheet spread uniformly over a depth d | `TensorTerm(name, chi_sheet / d)` |
| `layer_region(geom, name, layer)` | the whole thickness of `layer` | `TensorTerm(name, chi_bulk)` |
| `metal_surface_region(geom, name, 'substrate' or 'particle')` | a metal face | `NormalTerm(name, chi_perp, chi_par, chi_perp_tt)` |

`metal_surface_region(where=)` selects part of a face (for example the particle's bottom face
only). Fields at an interface are one-sided: they are evaluated 0.02 nm inside the medium the source
belongs to, which is why the mesh must be straight-sided (`curve_order = 1`). For a metal face the
pump field is taken just inside the metal and the reciprocal field just outside it.

### Sources on the film and the bare-film background

A source on the laterally infinite film (a film face, a film layer, the substrate's metal face)
also exists far from the particle, where it is just the second harmonic of the bare film: a
specular beam, not emission of the particle. Cutting the integral at some distance does not remove
it, because a cut uniform sheet radiates like a small aperture. The overlaps of film regions are
therefore taken with the bare film subtracted,

    M_ijk = integral of ( f_j f_k E_rec,i - f_bg,j f_bg,k E_rec,bg,i ),

which is the emission due to the particle. `sample_pump` needs the bare-film pump field for this
(`film_background=`), and `emission_basis` supplies the bare-film reciprocal field itself.

What the lateral extent (`lateral_limit_m`) then means, measured on a 60 nm particle (shelled
half-width 33 nm) between cuts at 60 and 85 nm:

| Source element | Driven by | Change in collected power |
|---|---|---|
| zzz, xzz, xxz, metal chi_perp | the normal pump field (confined under the particle) | 0.06 %, 1.4 %, 4 %, 0.02 % |
| xxx, zxx | the in-plane pump field alone | x1.3 and x0.76 (x4.2 and x1.6 without the subtraction) |

Elements driven by the in-plane field alone keep a long-range part: the surface wave that the
particle launches at the pump frequency beats with the bare-film field over micrometres, and a
domain a few hundred nanometres wide does not converge it. For those elements quote the lateral
extent with the number. In a strongly enhancing gap the part under the particle dominates.

## Conventions

- SI, exp(-i omega t), peak complex amplitudes. P_i(2w) = eps0 chi_ijk E_j E_k with the full j, k
  sum and no factor 1/2. In the E e^{-iwt} + c.c. convention the same chi gives a quarter of the
  power: a chi quoted in that convention (textbooks, most first-principles work, published surface
  coefficients) is twice this library's chi, so divide it by 2. For a tabulated d coefficient
  (d = chi_Boyd / 2) use chi = d.
- Sheet chi in m^2/V, bulk chi in m/V; the first index is the second-harmonic polarization; z is
  the stack normal, pointing up. Tensors are lab-frame: for a film whose two faces are mirror
  images use `Chi2Tensor.mirrored('z')` on the bottom face.
- Metal face: P = eps0 [(chi_perp E_n^2 + chi_perp_tt E_t.E_t) n + 2 chi_par E_n E_t], n the unit
  normal out of the metal.
- Amplitudes (`EmissionBasis.amplitudes`) are in the s / p basis of each direction, mirror images
  included; index 0 is s.
- A direction (theta, phi) is that of the *arriving* reciprocal wave's in-plane wavevector; the
  light is emitted to the opposite azimuth. `DirectionGrid.emission_uv()` and `pattern()` return
  emission directions.
- `sigma2` is the collected power of ONE particle divided by the pump intensity squared (m^4/W).
  `array_efficiency(sigma2, density, spot_area)` converts it to P_SH / P_pump^2 (1/W) for
  particles that radiate independently under a uniform spot.

## Validation

| Check | Result | Where |
|---|---|---|
| Point dipole in free space: Larmor power and sin^2 pattern, dipole along z and along x | exact to 1e-9 | `tests/test_shg_reciprocity.py` |
| Point sources 100 nm above a mirror: default 5 + 3 node grid against 30 + 30 nodes | 3e-8 | same |
| Quarter domain (four classes) against a full-domain solve with no symmetry, coarse meshes that differ | single tensor elements 1-10 % of the peak amplitude; a random tensor mixing all four classes 1 %; metal normal term 2-9 % | same (slow test) |
| A sheet spread over 0.05 nm against the sheet (unit path nm^2 / nm^3) | 1.4e-4 | same |
| Background field: `tmm` package, interface conditions, wave equation, class sum | 1e-15 to 3e-7 | `tests/test_layered_field.py` |
| Linear field of the open-domain solver against Mie theory (70 nm sphere, facets 6 / 4 / 2.5 nm): absorption cross-section; field inside along 5 rays | 0.5-1.0 % / 0.1-0.5 % / 0.1 %; 0.2-1.2 % / 0.04-0.4 % / 0.03-0.2 % | `validation/shg_sphere_oracle.py`, `tests/test_shg_sphere_oracle.py` |
| The reciprocity formula against a direct multipole solution of the radiating surface sheet on a sphere (no reciprocity), both metal-surface terms, radii 1 to 35 nm | 2.5e-14 | same |
| Metal-face emission of the sphere, finite elements against the exact reference, collected power in NA 0.9 (facets 6 / 4 nm) | `chi_perp` -10 % / -5 %; `chi_par` -4 % / -3 % | same |
| The class solver against `solve_fem` on the same mesh, walls, PML and background | 5e-14 | `tests/test_scattered_field_fem.py` |

The mirror-image amplitudes are also checked as complex numbers, s and p separately, against
direct evaluation (1e-12), and the metal-face term against the equivalent lab-frame tensor on a
flat face (1e-10).

Curved metal faces are the least accurate part. The quadrature points lie on the mesh's straight
facets and the field there carries the faceting error, so on a sphere the `chi_perp` power is 10 %
low with 6 nm facets and 5 % low with 4 nm facets. (The normals are the exact normals of the rounded
box; with facet normals the same numbers were 19 % and 12 %.) Flat faces -- the film, a cube's
bottom face -- do not have this error. `chi_perp_tt` has no test of its own beyond the flat-face
equivalence above.

## Cost and accuracy settings

Measured 2026-12-12 on a 122 nm silver cube with a 3 nm shell over a 3 nm gap. The element-space
comparison was made on the periodic quarter cell (109k elements, 10 threads; table in
`ScatteredFieldFEM`); the isolated quarter domain has a similar size (113k elements):

- `order=1` (fast): about 0.26 million unknowns per mirror class; a factorization takes 33 s on 10
  threads (60 to 90 s on 3 to 5) and each direction and polarization about 1 s more; 6 GB. The gap
  field is within about 1 % of second order.
- `order=2, type1=True` (accurate): about 0.7 million unknowns, about 4 minutes per factorization
  on 10 threads, 24 GB. It reproduced the absorbed fraction and the mean gap field of full second
  order (1.05 million unknowns, 86 GB) at a quarter of the cost.

One case is one pump factorization plus four at the second harmonic. The emission solver keeps one
factorization alive at a time; release the pump solver's (`release()`) before starting it.

### Domain and absorber settings

The scattered field includes surface waves on the film that reach the lateral absorbing layer
almost undamped, so the result depends weakly on the lateral buffer and on the absorber strength
`pml_alpha`. Measured 2026-12-12 on the same particle (3 nm gap, first order), change of the
collected power in NA 0.7 against the defaults (buffer 200 nm, `pml_alpha = 2j`, gap mesh 3 nm):

| Change | Out-of-plane film sources, metal faces | In-plane-polar sheet (full tensor of a low-symmetry crystal) |
|---|---|---|
| `pml_alpha` 2j to 1j | +3.4 % | +6.1 % |
| `pml_alpha` 2j to 4j | +1.8 % | -3.9 % |
| lateral buffer 200 to 400 nm | +1 % | +8 % |
| gap mesh 3 to 2 nm | +1 to +2 % | 0 % |

Quote about 5 % numerical uncertainty for out-of-plane sources and about 10 % for in-plane-polar
ones at these settings; widen the buffer to reduce the latter.

## Limits

- Undepleted pump, local response, isotropic linear media.
- With the quarter domain the pump must be in a single mirror class: normal incidence, polarized
  along x or y. Use `symmetry="none"` otherwise.
- Emission into the superstrate only.
- The overlaps are quadratures of the finite-element fields on interfaces; the normal field in a
  few-nm gap is the sensitive quantity. Converge the gap mesh, not only the far field.
- Source regions need a straight-sided mesh (`curve_order = 1`); a curved mesh is refused.
- The metal-face term is local and isotropic (three elements); no bulk (nonlocal) metal term.
- Surface quadrature uses the straight-sided triangles of the mesh, so curved faces carry a
  faceting error (0.2 % in area on the reference mesh).
