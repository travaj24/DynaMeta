"""
Noble-metal optical constants: gold and silver from the tabulated n, k of Johnson and Christy (1972), plus two
small helpers to build a Material from YOUR OWN measured n, k (tabulated_nk_material, load_nk_table).

WHY TABLES. The library had no tabulated metal: TabulatedOptical existed, but Johnson-Christy was reachable only
through the optional `refractiveindex` package (RefractiveIndexInfoOptical). The two tables (49 rows each) are
embedded below as numpy literals -- the library has no package-data mechanism -- so the presets work offline and
without that package.

DATA. [JC72] P. B. Johnson and R. W. Christy, "Optical constants of the noble metals", Phys. Rev. B 6, 4370
(1972), 10.1103/PhysRevB.6.4370: vacuum-evaporated films at room temperature, n and k from reflection and
transmission measurements, 0.64-6.6 eV (the numbers were taken from the copy named next; the paper itself was
not re-read for this module). Rows transcribed PROGRAMMATICALLY (not by hand) from
the refractiveindex.info copies (shelf 'main', books 'Au' / 'Ag', page 'Johnson'; public domain, CC0), whose
wavelength column is in micrometres; the embedded arrays were checked row by row against those files
(2026-12-12: 49 rows each, every value identical as printed).

CONVENTIONS. eps = (n + i k)^2, so Im eps = 2 n k >= 0: the exp(-i omega t) passive convention of the whole
library. TabulatedOptical interpolates Re eps and Im eps LINEARLY IN WAVELENGTH between rows and RAISES outside
the table (no extrapolation).

VALIDITY. 187.9-1937 nm (the table's range); anything outside raises. Limits worth knowing before a quantitative
study:
  * n is printed to 0.01. For silver in the visible / near infrared n = 0.03-0.06, so Im eps = 2 n k carries a
    rounding uncertainty of up to ~8-17 % from the printed digits alone (half the last printed digit, 0.005,
    divided by n).
  * Rows are ~0.1-0.15 eV apart (about 100 nm apart near 1 um). Between rows the result depends on the
    interpolation rule: linear in eps (this module) versus linear in n, k differs by at most 1.0 % in Re eps
    and 2.5 % in Im eps for gold, 0.7 % / 2.4 % for silver, over 500-1900 nm (MEASURED 2026-12-12 at the
    midpoints between rows; largest in the widest gap, 1610-1937 nm).
  * The films are evaporated polycrystalline films of one 1972 laboratory; other measurements (template-stripped,
    single-crystal, other deposition) differ, mostly in Im eps (the loss). For a quantitative design measure YOUR
    film and register it with tabulated_nk_material.
"""

from __future__ import annotations

import math

import numpy as np

from dynameta.materials.material import Material
from dynameta.materials.optical_model import TabulatedOptical

__all__ = ["gold_johnson_christy", "silver_johnson_christy", "tabulated_nk_material", "load_nk_table",
           "AU_JOHNSON_CHRISTY", "AG_JOHNSON_CHRISTY", "JOHNSON_CHRISTY_RANGE_M"]

#: [JC72] gold, rows (wavelength in um, n, k); read-only
AU_JOHNSON_CHRISTY = np.array([
    (0.1879, 1.28, 1.188), (0.1916, 1.32, 1.203), (0.1953, 1.34, 1.226), (0.1993, 1.33, 1.251),
    (0.2033, 1.33, 1.277), (0.2073, 1.30, 1.304), (0.2119, 1.30, 1.350), (0.2164, 1.30, 1.387),
    (0.2214, 1.30, 1.427), (0.2262, 1.31, 1.460), (0.2313, 1.30, 1.497), (0.2371, 1.32, 1.536),
    (0.2426, 1.32, 1.577), (0.2490, 1.33, 1.631), (0.2551, 1.33, 1.688), (0.2616, 1.35, 1.749),
    (0.2689, 1.38, 1.803), (0.2761, 1.43, 1.847), (0.2844, 1.47, 1.869), (0.2924, 1.49, 1.878),
    (0.3009, 1.53, 1.889), (0.3107, 1.53, 1.893), (0.3204, 1.54, 1.898), (0.3315, 1.48, 1.883),
    (0.3425, 1.48, 1.871), (0.3542, 1.50, 1.866), (0.3679, 1.48, 1.895), (0.3815, 1.46, 1.933),
    (0.3974, 1.47, 1.952), (0.4133, 1.46, 1.958), (0.4305, 1.45, 1.948), (0.4509, 1.38, 1.914),
    (0.4714, 1.31, 1.849), (0.4959, 1.04, 1.833), (0.5209, 0.62, 2.081), (0.5486, 0.43, 2.455),
    (0.5821, 0.29, 2.863), (0.6168, 0.21, 3.272), (0.6595, 0.14, 3.697), (0.7045, 0.13, 4.103),
    (0.7560, 0.14, 4.542), (0.8211, 0.16, 5.083), (0.8920, 0.17, 5.663), (0.9840, 0.22, 6.350),
    (1.0880, 0.27, 7.150), (1.2160, 0.35, 8.145), (1.3930, 0.43, 9.519), (1.6100, 0.56, 11.21),
    (1.9370, 0.92, 13.78),
])
AU_JOHNSON_CHRISTY.setflags(write=False)

#: [JC72] silver, rows (wavelength in um, n, k); read-only
AG_JOHNSON_CHRISTY = np.array([
    (0.1879, 1.07, 1.212), (0.1916, 1.10, 1.232), (0.1953, 1.12, 1.255), (0.1993, 1.14, 1.277),
    (0.2033, 1.15, 1.296), (0.2073, 1.18, 1.312), (0.2119, 1.20, 1.325), (0.2164, 1.22, 1.336),
    (0.2214, 1.25, 1.342), (0.2262, 1.26, 1.344), (0.2313, 1.28, 1.357), (0.2371, 1.28, 1.367),
    (0.2426, 1.30, 1.378), (0.2490, 1.31, 1.389), (0.2551, 1.33, 1.393), (0.2616, 1.35, 1.387),
    (0.2689, 1.38, 1.372), (0.2761, 1.41, 1.331), (0.2844, 1.41, 1.264), (0.2924, 1.39, 1.161),
    (0.3009, 1.34, 0.964), (0.3107, 1.13, 0.616), (0.3204, 0.81, 0.392), (0.3315, 0.17, 0.829),
    (0.3425, 0.14, 1.142), (0.3542, 0.10, 1.419), (0.3679, 0.07, 1.657), (0.3815, 0.05, 1.864),
    (0.3974, 0.05, 2.070), (0.4133, 0.05, 2.275), (0.4305, 0.04, 2.462), (0.4509, 0.04, 2.657),
    (0.4714, 0.05, 2.869), (0.4959, 0.05, 3.093), (0.5209, 0.05, 3.324), (0.5486, 0.06, 3.586),
    (0.5821, 0.05, 3.858), (0.6168, 0.06, 4.152), (0.6595, 0.05, 4.483), (0.7045, 0.04, 4.838),
    (0.7560, 0.03, 5.242), (0.8211, 0.04, 5.727), (0.8920, 0.04, 6.312), (0.9840, 0.04, 6.992),
    (1.0880, 0.04, 7.795), (1.2160, 0.09, 8.828), (1.3930, 0.13, 10.10), (1.6100, 0.15, 11.85),
    (1.9370, 0.24, 14.08),
])
AG_JOHNSON_CHRISTY.setflags(write=False)

#: wavelength range (m) of both tables; the presets refuse anything outside it
JOHNSON_CHRISTY_RANGE_M = (0.1879e-6, 1.9370e-6)

# the wavelengths tabulated_nk_material accepts (m): 1 nm to 1 cm, the optical range with margin; a value
# above it is a table in um / nm passed as metres, a value below it metres scaled twice
_LAM_MIN_M, _LAM_MAX_M = 1e-9, 1e-2


def tabulated_nk_material(name: str, wavelength_m, n, k, *, is_metal: bool = False) -> Material:
    """A Material whose optical model is the TabulatedOptical of eps = (n + i k)^2 on the given rows -- e.g. a
    study's own ellipsometry of its film. Wavelengths in METRES (any order; sorted here), at least two distinct
    rows, n and k finite, k >= 0 (passive: Im eps = 2 n k >= 0 needs n >= 0 as well). Wavelengths must lie in
    [1e-9, 1e-2] m (1 nm to 1 cm; measured n, k tables do reach the far infrared, e.g. 125 um): a table
    outside that window was almost certainly passed in nm or um, and is
    refused. Interpolation is linear in eps versus wavelength; outside the rows eps() raises."""
    lam = np.asarray(wavelength_m, dtype=np.float64).reshape(-1)
    nn = np.asarray(n, dtype=np.float64).reshape(-1)
    kk = np.asarray(k, dtype=np.float64).reshape(-1)
    if not (lam.size == nn.size == kk.size):
        raise ValueError("tabulated_nk_material: wavelength_m, n and k must have the same length, got {}, {}, {}"
                         .format(lam.size, nn.size, kk.size))
    if lam.size < 2:
        raise ValueError("tabulated_nk_material: need at least two rows to interpolate")
    if not (np.all(np.isfinite(lam)) and np.all(np.isfinite(nn)) and np.all(np.isfinite(kk))):
        raise ValueError("tabulated_nk_material: non-finite wavelength, n or k")
    if np.any(lam <= 0.0):
        raise ValueError("tabulated_nk_material: wavelengths must be > 0 (metres)")
    lo, hi = float(np.min(lam)), float(np.max(lam))
    if hi > _LAM_MAX_M or lo < _LAM_MIN_M:
        bad = hi if hi > _LAM_MAX_M else lo
        raise ValueError("tabulated_nk_material: wavelength {:.4g} m is outside [{:.0e}, {:.0e}] m, the optical "
                         "range this helper accepts -- the wavelengths must be in METRES. A table in micrometres "
                         "(e.g. 1.55) or nanometres (e.g. 1550) passed as metres lands above the range: multiply "
                         "by 1e-6 or 1e-9 (load_nk_table(..., wavelength_unit_m=1e-6 or 1e-9) converts on reading)"
                         .format(bad, _LAM_MIN_M, _LAM_MAX_M))
    if np.any(kk < 0.0) or np.any(nn < 0.0):
        raise ValueError("tabulated_nk_material: n and k must be >= 0 (exp(-i omega t): a passive medium has "
                         "Im eps = 2 n k >= 0); a table with k < 0 uses the exp(+i omega t) sign -- flip k")
    order = np.argsort(lam, kind="stable")
    lam, nn, kk = lam[order], nn[order], kk[order]
    if np.any(np.diff(lam) <= 0.0):
        raise ValueError("tabulated_nk_material: repeated wavelength rows (remove the duplicates)")
    eps = (nn + 1j * kk) ** 2
    return Material(name=name, optical=TabulatedOptical(lambda_m=lam, eps_complex=eps), is_metal=bool(is_metal))


def load_nk_table(path: str, *, wavelength_unit_m: float, columns=(0, 1, 2), comments: str = "#",
                  delimiter=None):
    """Read a whitespace- (or ``delimiter``-) separated n, k text table. ``columns`` = (wavelength, n, k)
    column indices, or (wavelength, n) for a lossless table (k = 0); ``wavelength_unit_m`` converts the
    file's wavelength unit to metres (1e-9 for nm, 1e-6 for um). Returns ``(wavelength_m, n, k)`` float
    arrays in file order, ready for tabulated_nk_material."""
    u = float(wavelength_unit_m)
    if not (math.isfinite(u) and u > 0.0):
        raise ValueError("load_nk_table: wavelength_unit_m must be finite and > 0 (e.g. 1e-9 for nm)")
    cols = tuple(int(c) for c in columns)
    if len(cols) not in (2, 3):
        raise ValueError("load_nk_table: columns must be (wavelength, n, k) or (wavelength, n)")
    if len(set(cols)) != len(cols):
        raise ValueError("load_nk_table: columns {} name the same file column twice; give the (wavelength, n, k) "
                         "columns as distinct indices".format(cols))
    if not _has_data_rows(path, comments):          # before np.loadtxt, which warns on an empty input
        raise ValueError("load_nk_table: {!r} has no data rows (empty, or comments only)".format(path))
    d = np.loadtxt(path, comments=comments, delimiter=delimiter, usecols=cols, ndmin=2, dtype=np.float64)
    if d.shape[0] < 1:                              # pragma: no cover (caught by _has_data_rows)
        raise ValueError("load_nk_table: {!r} has no data rows".format(path))
    k = d[:, 2].copy() if len(cols) == 3 else np.zeros(d.shape[0])
    return d[:, 0] * u, d[:, 1].copy(), k


def _has_data_rows(path: str, comments) -> bool:
    """True if the text file has a line that is neither blank nor a comment (``comments``: a string, a
    sequence of strings, or None, as np.loadtxt takes it)."""
    marks = [] if comments is None else ([comments] if isinstance(comments, str) else list(comments))
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            for c in marks:
                if c:
                    line = line.split(c, 1)[0]
            if line.strip():
                return True
    return False


def _johnson_christy(table: np.ndarray, name: str) -> Material:
    return tabulated_nk_material(name, table[:, 0] * 1e-6, table[:, 1], table[:, 2], is_metal=True)


def gold_johnson_christy(*, name: str = "Au") -> Material:
    """Gold, Johnson and Christy (1972) [JC72]: Material(is_metal=True) with a TabulatedOptical of
    eps = (n + i k)^2 on the 49 published rows, 187.9-1937 nm (refuses outside). Near 1 um eps ~ -40 + 3i
    (row 0.9840 um: n 0.22, k 6.350). See the module docstring for the limits of the data."""
    return _johnson_christy(AU_JOHNSON_CHRISTY, name)


def silver_johnson_christy(*, name: str = "Ag") -> Material:
    """Silver, Johnson and Christy (1972) [JC72]: Material(is_metal=True) with a TabulatedOptical of
    eps = (n + i k)^2 on the 49 published rows, 187.9-1937 nm (refuses outside). n is printed to 0.01 and
    is 0.03-0.06 in the visible / near infrared, so Im eps there is uncertain by up to ~8-17 % from rounding."""
    return _johnson_christy(AG_JOHNSON_CHRISTY, name)
