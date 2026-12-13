# The chi(2) tensor file format (`dynameta.chi2/1`)

One JSON file holds one second-order susceptibility tensor: its 27 elements (constant, or as spectra),
what kind of tensor it is, its unit, its conventions and where it came from. `Chi2Tensor.to_file` writes
it and `Chi2Tensor.from_file` reads it (module `dynameta.optics.chi2`). A write followed by a read gives
back exactly the same numbers (floats are written in Python's shortest round-trip form).

## Terms

- **Second-harmonic generation (SHG).** Light at angular frequency w (the *fundamental*, or pump)
  drives a polarization at 2w (the *second harmonic*, SH), which radiates.
- **chi(2), the second-order susceptibility.** The 3 x 3 x 3 array chi_ijk that turns the fundamental
  field into the SH polarization. The first index i is the direction of the SH polarization; j and k are
  the directions of the two fundamental field components. Because E_j E_k = E_k E_j, only the sum
  chi_ijk + chi_ikj matters physically; the file still stores each element on its own.
- **Peak-amplitude convention (the one used here).** A field is written as a complex amplitude E with
  the physical field Re[E exp(-i w t)], so |E| is the peak value. Then

      P_i(2w) = eps0 * sum over j, k of chi_ijk E_j(w) E_k(w)

  with the full sum over j and k and no factor 1/2; eps0 is the vacuum permittivity.
- **The other common convention (Boyd's).** Many papers write E(t) = E exp(-i w t) + c.c. ("c.c." =
  complex conjugate), so their E is half the peak value. For the same physics their chi is TWICE the
  chi of this file; used unchanged in the formula above, a chi from such a paper gives 2x the SH
  amplitude and 4x the SH power. Convert (divide by 2) before writing a file.
- **d-tensor.** Crystal tables often give d_ijk instead of chi, with d = chi_Boyd / 2 (chi_Boyd = the
  chi of the convention above). For a tabulated d coefficient use chi = d in this file; a chi(2) quoted
  in the E exp(-i w t) + c.c. convention -- the usual one for first-principles and textbook values -- is
  twice this file's chi: divide by 2.
- **Sheet (surface) susceptibility, kind `"sheet"`, unit m^2/V.** The polarization is a dipole moment
  per unit AREA of an interface (C/m): use for a monolayer, a surface, or a film thinner than any
  length the solver resolves. A first-principles slab calculation usually reports this.
- **Bulk susceptibility, kind `"bulk"`, unit m/V.** The polarization is a dipole moment per unit
  VOLUME (C/m^2) throughout a material.
- **Fundamental photon energy.** A dispersive tensor is tabulated against the photon energy hbar w of
  the PUMP, in eV, not of the second harmonic (2 hbar w). `photon_energy_eV(lambda_m)` converts a pump
  wavelength.
- **Lab axes.** x, y in the plane of the surface, z along the surface normal. Rotating the crystal about
  z (`Chi2Tensor.rotated`) or about any axis (`rotated_about`) and mirroring it (`mirrored`) are done
  in this frame.

## Fields

| field | type | meaning |
|---|---|---|
| `schema` | string | Always `"dynameta.chi2/1"`. A reader refuses any other value; a later incompatible version will change the number after the slash. |
| `kind` | `"sheet"`, `"bulk"` or `null` | What the numbers describe (see Terms). `null` = not stated. |
| `unit` | string or `null` | The SI unit, fixed by `kind`: `"m^2/V"` for a sheet, `"m/V"` for bulk, `null` when kind is `null`. A file whose unit does not match its kind is refused. The values are always SI (convert pm^2/V by 1e-24, pm/V by 1e-12). |
| `convention` | string | The polarization convention (the peak-amplitude formula above), written out. A file with a different string is refused: convert the numbers instead. |
| `axes` | object | `index_order` (first index = SH polarization, the other two = fundamental fields), `frame` (`"lab"`), `surface_normal` (`"z"`). Any other value is refused: rotate the tensor first. |
| `label` | string | A short human name, e.g. `"AlN (0001) surface, 5-layer slab"`. |
| `energy_axis` | string | Reminder that the grid below is the FUNDAMENTAL photon energy in eV (informational; not checked). |
| `energy_eV` | `null` or list of numbers | `null` for a constant tensor; otherwise the strictly increasing photon-energy grid of the fundamental, in eV. Between grid points the tensor is interpolated linearly; outside the grid it is refused. |
| `energy_shift_eV` | number | The tensor is read at E + shift: a rigid shift of the whole spectrum, e.g. to test the effect of a band-gap error. Usually 0. |
| `components` | object | Keys are the element names `"xxx"` ... `"zzz"` (lower case, first letter = i). Each value is `{"re": ..., "im": ...}`: two numbers for a constant tensor, two lists as long as `energy_eV` for a dispersive one. Elements that are zero everywhere are left out; every other element is listed explicitly (no j<->k partner is implied). |
| `provenance` | object | Free-form record of where the numbers came from: code, code version, exchange-correlation functional, slab / structure, date, notes. May be empty. Read back as `Chi2Tensor.provenance`. |
| `written_by` | string | The dynameta version that wrote the file (informational). |

## Example

A constant sheet tensor with only the normal element and one in-plane pair:

```json
{
  "schema": "dynameta.chi2/1",
  "kind": "sheet",
  "unit": "m^2/V",
  "convention": "P_i(2w) = eps0 sum_jk chi_ijk E_j(w) E_k(w); complex peak amplitudes, exp(-i w t), full j,k sum, no factor 1/2",
  "axes": {
    "index_order": "chi_ijk: i = second-harmonic polarization; j, k = fundamental field components",
    "frame": "lab",
    "surface_normal": "z"
  },
  "label": "demo",
  "energy_axis": "photon energy of the FUNDAMENTAL, eV",
  "energy_eV": null,
  "energy_shift_eV": 0.0,
  "components": {
    "xxz": {"re": 2e-22, "im": 0.0},
    "xzx": {"re": 2e-22, "im": 0.0},
    "zzz": {"re": -1.5e-21, "im": 2e-23}
  },
  "provenance": {
    "code": "example",
    "notes": "hand-written illustration"
  },
  "written_by": "dynameta 0.16.0"
}
```

A dispersive tensor looks the same with `energy_eV` a list and each `re` / `im` a list of the same
length (one line per list).

## Making a file

Three-column text spectra -- one file `<prefix>_shg_<ijk>.txt` per element, columns: fundamental
photon energy (eV), imaginary part, real part -- are read by `load_chi2_spectrum` (one file),
`Chi2Tensor.from_spectrum_files` (a {key: path} map) and `from_spectrum_directory` (a folder). The file
values are used AS GIVEN: the `unit` argument converts them to SI and must also carry any convention
factor, e.g. `unit=1e-24` for a pm^2/V sheet tensor already in this file's convention, `unit=0.5e-24`
for one quoted in the E exp(-i w t) + c.c. convention (see Terms).

```python
from dynameta.optics.chi2 import Chi2Tensor, from_spectrum_directory

# EXAMPLE ONLY: the folder, material, slab and dates below are made up for illustration.
# Files AlN_shg_<ijk>.txt in pm^2/V, quoted in the E exp(-i w t) + c.c. convention -> unit = 0.5e-24
t = from_spectrum_directory("path/to/example_AlN_surface", unit=0.5e-24, prefix="AlN", kind="sheet",
                            label="AlN (0001) surface, 5-layer slab (example)")
t.to_file("example_aln_0001.chi2.json",
          provenance={"code": "example-dft-code", "functional": "PBE", "slab": "5 layers",
                      "date": "2000-01-01", "notes": "illustrative record; c.c.-convention values halved"})

t2 = Chi2Tensor.from_file("example_aln_0001.chi2.json")
t2.at(1.13)              # (3, 3, 3) complex array, SI, at a 1.13 eV pump
t2.components(1.13)      # {'xxx': ..., ...}, the non-zero elements
```

A tensor that has been rotated, mirrored or masked (`only`, `without`) no longer carries the provenance
it was read with: pass a new record that says what was done when writing it.
