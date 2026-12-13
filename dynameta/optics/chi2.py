"""Second-order susceptibility tensors chi(2)_ijk, independent of the dimension of the solver that uses
them (pure numpy; no ngsolve).  The 2-D gap-cavity driver (``optics.shg_gap2d``) and the 3-D drivers
import the same class from here, so one tensor object -- and one file format -- serves every tier.

WHAT A TENSOR IS HERE.  chi_ijk with i = the second-harmonic (SH) POLARIZATION component and j, k = the
two FUNDAMENTAL field components, all in the LAB frame x, y, z, with z the surface normal of a sheet
(the stack normal).  Either CONSTANT or TABULATED against the photon energy of the FUNDAMENTAL (not of
the second harmonic), interpolated linearly and refused off-table.

CONVENTION (the library's, see ``shg_gap2d``): complex PEAK amplitudes, exp(-i omega t),

    P_i(2w) = eps0 * sum_jk chi_ijk E_j(w) E_k(w)      (full j,k sum, no factor 1/2),

so the physical field is Re[E e^{-iwt}].  In the Boyd convention E(t) = E e^{-iwt} + c.c. the same
numbers give one quarter of the SH power.  For a tabulated d coefficient (d = chi_Boyd / 2) use
chi = d; a chi(2) quoted in the E e^{-iwt} + c.c. convention -- the usual one for first-principles
and textbook values -- is twice this library's chi: divide by 2.  A SHEET (surface)
susceptibility relates a dipole moment per unit AREA to E E and is in m^2/V; a BULK susceptibility
relates a dipole moment per unit VOLUME and is in m/V.  ``Chi2Tensor.kind`` records which ('sheet',
'bulk' or None = not stated); the numbers are always SI.

FILE FORMAT.  ``Chi2Tensor.to_file`` / ``Chi2Tensor.from_file`` read and write one versioned JSON
format, schema id ``SCHEMA`` = "dynameta.chi2/1", described field by field in docs/chi2_tensor_format.md.
Floats are written with Python's shortest round-trip repr, so a write/read cycle is EXACT.

THREE-COLUMN TEXT SPECTRA.  ``load_chi2_spectrum`` reads one spectrum in the three-column text format
(fundamental photon energy in eV, IMAGINARY part, REAL part), ``Chi2Tensor.from_spectrum_files``
assembles a tensor from a {key: path} map and ``from_spectrum_directory`` from every
``<prefix>_shg_<ijk>.txt`` in a folder.  File values are used as given: the caller folds the unit
AND any convention factor into ``unit`` (e.g. ``unit = 0.5e-24`` for a pm^2/V sheet tensor quoted in
the E e^{-iwt} + c.c. convention).

COST.  Every transform is one einsum over the (N, 3, 3, 3) table: O(27 N) memory, O(N 3^6) flops; at()
is O(27 log N).
"""

from __future__ import annotations

import json
import math
import os
import re
from typing import Dict, Iterable, Mapping, Optional, Tuple

import numpy as np

from dynameta.constants import C_LIGHT, H_PLANCK, Q_E
# checked BEFORE np.loadtxt, which warns (UserWarning) on an empty input before failing
from dynameta.materials.noble_metal_presets import _has_data_rows

__all__ = ["Chi2Tensor", "load_chi2_spectrum", "photon_energy_eV", "from_spectrum_directory", "SCHEMA",
           "UNIT_BY_KIND", "CONVENTION"]

#: schema id written into, and required of, every chi(2) file
SCHEMA = "dynameta.chi2/1"
#: the SI unit string of each tensor kind (None = kind not stated -> unit not stated)
UNIT_BY_KIND = {"sheet": "m^2/V", "bulk": "m/V", None: None}
#: the polarization convention the stored numbers obey (written into the file, checked on reading)
CONVENTION = ("P_i(2w) = eps0 sum_jk chi_ijk E_j(w) E_k(w); complex peak amplitudes, exp(-i w t), "
              "full j,k sum, no factor 1/2")
_AXES = {"index_order": "chi_ijk: i = second-harmonic polarization; j, k = fundamental field components",
         "frame": "lab", "surface_normal": "z"}

_AX = {"x": 0, "y": 1, "z": 2}
_KEYS = tuple(a + b + c for a in "xyz" for b in "xyz" for c in "xyz")       # 'xxx' ... 'zzz', i-major


def photon_energy_eV(lambda_m: float) -> float:
    """Photon energy (eV) of a vacuum wavelength (m)."""
    return H_PLANCK * C_LIGHT / (float(lambda_m) * Q_E)


def _check_kind(kind) -> Optional[str]:
    if kind not in ("sheet", "bulk", None):
        raise ValueError("Chi2Tensor: kind must be 'sheet' (m^2/V), 'bulk' (m/V) or None, got {!r}".format(kind))
    return kind


def _index(key: str) -> Tuple[int, int, int]:
    k = str(key).lower()
    if len(k) != 3 or any(c not in _AX for c in k):
        raise ValueError("chi(2) component key must be three letters from x, y, z (e.g. 'zxx'), got {!r}"
                         .format(key))
    return _AX[k[0]], _AX[k[1]], _AX[k[2]]


def _check_key(key, where: str) -> str:
    """The lower-case component key, or a ValueError that names the bad key and the caller."""
    try:
        _index(key)
    except ValueError as exc:
        raise ValueError("{}: {}".format(where, exc)) from None
    return str(key).lower()


# =============================================================================================
# three-column text spectra
# =============================================================================================
def load_chi2_spectrum(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read one chi(2) spectrum in the three-column text format: column 1 = FUNDAMENTAL photon energy
    (eV), column 2 = IMAGINARY part, column 3 = REAL part (note the order), '#' comments.  Returns
    ``(energy_eV, chi_complex)`` in the file's own unit and convention, used as given: the caller
    folds the unit and any convention factor into the ``unit`` argument of ``from_spectrum_files``."""
    if not _has_data_rows(path, "#"):
        raise ValueError("load_chi2_spectrum: {!r} has no data rows (empty, or comments only)".format(path))
    d = np.loadtxt(path, comments="#", ndmin=2)
    if d.shape[1] < 3:
        raise ValueError("load_chi2_spectrum: {!r} is not a 3-column (E, Im, Re) table ({} column(s))"
                         .format(path, d.shape[1]))
    return d[:, 0].copy(), d[:, 2] + 1j * d[:, 1]


# =============================================================================================
# the tensor
# =============================================================================================
class Chi2Tensor:
    """A 3x3x3 second-order susceptibility chi_ijk (i = SH polarization; j, k = pump fields), either
    CONSTANT or tabulated versus FUNDAMENTAL photon energy (at least 2 finite, strictly increasing
    energies).  Immutable: the constructor copies its inputs and stores them read-only, every
    accessor returns a copy and every transform returns a new tensor.  Values are SI: m^2/V for a sheet, m/V for a bulk tensor; ``kind`` ('sheet' | 'bulk' |
    None) says which and is carried through every transform.  ``provenance`` is the dict read from a
    file (None otherwise); transforms DROP it, because a rotated or masked tensor is no longer the
    tensor that record describes -- pass a new record to ``to_file``."""

    def __init__(self, value, *, energies_eV=None, energy_shift_eV: float = 0.0, label: str = "",
                 kind: Optional[str] = None):
        arr = np.array(value, dtype=np.complex128, copy=True)        # own copy: the caller's array
        if energies_eV is None:                                       # cannot change the tensor
            if arr.shape != (3, 3, 3):
                raise ValueError("Chi2Tensor: constant value must have shape (3, 3, 3)")
            self._E = None
        else:
            E = np.array(energies_eV, dtype=np.float64, copy=True)
            if E.ndim != 1 or E.size < 2:
                raise ValueError("Chi2Tensor: energies_eV must be a 1-D grid of at least 2 energies (got shape "
                                 "{}); a single energy is a CONSTANT tensor: pass energies_eV=None"
                                 .format(E.shape))
            if not np.all(np.isfinite(E)):
                raise ValueError("Chi2Tensor: energies_eV must be finite")
            if np.any(np.diff(E) <= 0):
                raise ValueError("Chi2Tensor: energies_eV must be strictly increasing")
            if arr.shape != (E.size, 3, 3, 3):
                raise ValueError("Chi2Tensor: tabulated value must have shape (N, 3, 3, 3) = ({}, 3, 3, 3), got {}"
                                 .format(E.size, arr.shape))
            E.setflags(write=False)
            self._E = E
        arr.setflags(write=False)
        self._T = arr
        self._shift = float(energy_shift_eV)
        self._kind = _check_kind(kind)
        self._provenance: Optional[dict] = None
        self.label = label

    # ---- construction
    @classmethod
    def from_components(cls, components: Mapping[str, complex], *, unit: float = 1.0,
                        symmetric: bool = True, label: str = "", kind: Optional[str] = None) -> "Chi2Tensor":
        """Constant tensor from {'xxx': v, 'xzz': v, ...}.  ``symmetric=True`` mirrors each entry onto
        its j<->k partner (chi_ijk = chi_ikj, intrinsic to SHG) unless that partner is given too."""
        keys = {key: _check_key(key, "Chi2Tensor.from_components") for key in components}
        given = set(keys.values())
        T = np.zeros((3, 3, 3), dtype=np.complex128)
        for key, v in components.items():
            i, j, k = _index(keys[key])
            T[i, j, k] = complex(v) * unit
        if symmetric:
            for key in components:
                q = keys[key]
                i, j, k = _index(q)
                if q[0] + q[2] + q[1] not in given:
                    T[i, k, j] = T[i, j, k]
        return cls(T, label=label, kind=kind)

    @classmethod
    def from_spectrum_files(cls, files: Mapping[str, str], *, unit: float, symmetric: bool = True,
                            label: str = "", kind: Optional[str] = None) -> "Chi2Tensor":
        """Dispersive tensor from {'xxx': path, ...} of three-column text spectra (fundamental photon
        energy in eV, imaginary part, real part; see load_chi2_spectrum).  The file values are used as
        given; ``unit`` converts them to SI AND carries any convention factor: 1e-24 for pm^2/V
        (sheet), 1e-12 for pm/V (bulk), times 0.5 for values quoted in the E e^{-iwt} + c.c.
        convention.  All files must share one energy grid of at least 2 energies."""
        keys = {key: _check_key(key, "Chi2Tensor.from_spectrum_files") for key in files}
        given = set(keys.values())
        E0 = None
        T = None
        for key, path in files.items():
            E, chi = load_chi2_spectrum(path)
            if E0 is None:
                E0 = E
                T = np.zeros((E.size, 3, 3, 3), dtype=np.complex128)
            elif E.shape != E0.shape or np.max(np.abs(E - E0)) > 1e-9:
                raise ValueError("Chi2Tensor.from_spectrum_files: {!r} is on a different energy grid".format(path))
            q = keys[key]
            i, j, k = _index(q)
            T[:, i, j, k] = chi * unit
            if symmetric and q[0] + q[2] + q[1] not in given:
                T[:, i, k, j] = chi * unit
        if E0 is None:
            raise ValueError("Chi2Tensor.from_spectrum_files: no files given")
        return cls(T, energies_eV=E0, label=label, kind=kind)

    # ---- read-only state
    @property
    def is_dispersive(self) -> bool:
        return self._E is not None

    @property
    def kind(self) -> Optional[str]:
        """'sheet' (m^2/V), 'bulk' (m/V) or None (not stated)."""
        return self._kind

    @property
    def unit(self) -> Optional[str]:
        """SI unit string of ``kind`` ('m^2/V', 'm/V' or None)."""
        return UNIT_BY_KIND[self._kind]

    @property
    def energies_eV(self) -> Optional[np.ndarray]:
        """The fundamental photon-energy grid (eV) of a tabulated tensor (a copy), None if constant."""
        return None if self._E is None else self._E.copy()

    @property
    def energy_shift_eV(self) -> float:
        return self._shift

    @property
    def values(self) -> np.ndarray:
        """The stored table: (3, 3, 3) if constant, (N, 3, 3, 3) if tabulated (a copy)."""
        return self._T.copy()

    @property
    def provenance(self) -> Optional[dict]:
        """The provenance record read by ``from_file`` (a copy), None otherwise."""
        return None if self._provenance is None else json.loads(json.dumps(self._provenance))

    # ---- evaluation
    def at(self, photon_energy_eV_: Optional[float] = None) -> np.ndarray:
        """The (3, 3, 3) complex tensor at a FUNDAMENTAL photon energy (eV).  A constant tensor
        ignores the argument; a tabulated one interpolates linearly and RAISES off-table (no silent
        extrapolation, like materials.TabulatedOptical)."""
        if self._E is None:
            return self._T.copy()
        if photon_energy_eV_ is None:
            raise ValueError("Chi2Tensor.at: a dispersive tensor needs the fundamental photon energy")
        e = float(photon_energy_eV_) + self._shift
        if e < self._E[0] - 1e-12 or e > self._E[-1] + 1e-12:
            raise ValueError("Chi2Tensor.at: {:.4g} eV (after a {:+.3g} eV shift) is outside the table "
                             "[{:.4g}, {:.4g}] eV".format(e, self._shift, self._E[0], self._E[-1]))
        flat = self._T.reshape(self._E.size, 27)
        out = np.array([np.interp(e, self._E, flat[:, q].real) + 1j * np.interp(e, self._E, flat[:, q].imag)
                        for q in range(27)])
        return out.reshape(3, 3, 3)

    def components(self, photon_energy_eV: Optional[float] = None, tol: float = 0.0) -> Dict[str, complex]:
        """{'xxx': value, ...} of the elements with |value| > ``tol`` (SI, absolute), every element listed
        separately (a j<->k pair appears twice), in x, y, z order.  A tabulated tensor needs the
        fundamental photon energy (eV)."""
        T = self.at(photon_energy_eV)
        return {key: complex(T[_AX[key[0]], _AX[key[1]], _AX[key[2]]]) for key in _KEYS
                if abs(T[_AX[key[0]], _AX[key[1]], _AX[key[2]]]) > float(tol)}

    # ---- transforms
    def _new(self, T) -> "Chi2Tensor":
        return Chi2Tensor(T, energies_eV=self._E, energy_shift_eV=self._shift, label=self.label, kind=self._kind)

    def _apply(self, R: np.ndarray) -> "Chi2Tensor":
        return self._new(np.einsum("ia,jb,kc,...abc->...ijk", R, R, R, self._T))

    @staticmethod
    def _mask(keys: Iterable[str]) -> np.ndarray:
        if not keys:
            raise ValueError("Chi2Tensor.only/without: give at least one component key, e.g. 'zzz'")
        M = np.zeros((3, 3, 3), dtype=bool)
        for key in keys:
            i, j, k = _index(key)
            M[i, j, k] = M[i, k, j] = True
        return M

    def only(self, *keys: str) -> "Chi2Tensor":
        """Tensor keeping only the named elements (each key also keeps its j<->k partner: 'xxz' keeps
        xxz and xzx); everything else zero."""
        return self._new(np.where(self._mask(keys), self._T, 0.0))

    def without(self, *keys: str) -> "Chi2Tensor":
        """Tensor with the named elements (and their j<->k partners) set to zero.
        ``t.only(*k)`` + ``t.without(*k)`` is ``t``."""
        return self._new(np.where(self._mask(keys), 0.0, self._T))

    def rotated_about(self, axis, angle_rad: float) -> "Chi2Tensor":
        """CRYSTAL rotated by ``angle_rad`` (right-handed) about ``axis`` ('x' | 'y' | 'z' or a 3-vector)
        relative to the lab: chi_lab = R R R chi, R the active rotation (Rodrigues)."""
        if isinstance(axis, str):
            if axis.lower() not in _AX:
                raise ValueError("rotated_about: axis must be 'x', 'y', 'z' or a 3-vector, got {!r}".format(axis))
            n = np.zeros(3)
            n[_AX[axis.lower()]] = 1.0
        else:
            n = np.asarray(axis, dtype=np.float64).reshape(-1)
            nn = float(np.linalg.norm(n)) if n.size == 3 else 0.0
            if n.size != 3 or not (math.isfinite(nn) and nn > 0.0):
                raise ValueError("rotated_about: axis must be a finite, non-zero 3-vector, got {!r}".format(axis))
            n = n / nn
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        K = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
        R = c * np.eye(3) + s * K + (1.0 - c) * np.outer(n, n)
        return self._apply(R)

    def rotated(self, phi_rad: float) -> "Chi2Tensor":
        """Crystal rotated by ``phi_rad`` about +z (the surface normal) relative to the lab."""
        return self.rotated_about("z", phi_rad)

    def mirrored(self, axis: str) -> "Chi2Tensor":
        """Mirror image through the plane normal to ``axis`` ('x' | 'y' | 'z'): elements with an odd
        number of that index change sign."""
        if not isinstance(axis, str) or axis.lower() not in _AX:
            raise ValueError("mirrored: axis must be 'x', 'y' or 'z', got {!r}".format(axis))
        d = np.ones(3)
        d[_AX[axis.lower()]] = -1.0
        return self._apply(np.diag(d))

    def mirrored_z(self) -> "Chi2Tensor":
        """z -> -z image (components with an odd number of z indices change sign): the tensor of the
        OPPOSITE face of a slab whose two surfaces are related by a mirror."""
        return self.mirrored("z")

    def inplane_isotropic(self, n: int = 24) -> "Chi2Tensor":
        """Rotational average of the TENSOR about z (the fibre-texture limit of grains far smaller than
        the field's lateral scale).  Exact for a rank-3 tensor for any n > 3 (the components carry
        angular harmonics |m| <= 3, which an n-point average removes unless m is a multiple of n).

        What survives is the C_inf-invariant part: zzz; zxx = zyy (their mean); xxz = yyz and xzx =
        yzy (each pair's mean); and the CHIRAL terms xyz = -yxz, xzy = -yzx, zxy = -zyx (half the
        difference of each pair), which a mirror plane through z (C_inf-v) would also remove -- they
        survive here only if the input has them.  xxx, xyy, xzz, yyy, ... (an odd number of in-plane
        indices) average to zero."""
        acc = np.zeros_like(self._T)
        for q in range(n):
            acc = acc + self.rotated(2.0 * math.pi * q / n)._T
        return self._new(acc / n)

    def scaled(self, factor: complex) -> "Chi2Tensor":
        return self._new(self._T * complex(factor))

    def energy_shifted(self, delta_eV: float) -> "Chi2Tensor":
        """Tensor whose spectrum is read at E + delta_eV: ``t.energy_shifted(-0.5).at(E) ==
        t.at(E - 0.5)``.  A rigid-shift SENSITIVITY knob (e.g. a band-gap error), not a correction."""
        d = float(delta_eV)
        if not math.isfinite(d):
            raise ValueError("Chi2Tensor.energy_shifted: delta_eV must be finite, got {!r}".format(delta_eV))
        return Chi2Tensor(self._T, energies_eV=self._E, energy_shift_eV=self._shift + d,
                          label=self.label, kind=self._kind)

    # ---- file format (docs/chi2_tensor_format.md)
    def to_file(self, path: str, *, provenance: Optional[dict] = None) -> None:
        """Write the tensor in the ``SCHEMA`` JSON format.  ``provenance`` (JSON-serialisable dict: code,
        version, functional, slab, date, notes, ...) defaults to the record this tensor was read with.
        All-zero elements are omitted; every other element is written explicitly (no implied j<->k
        symmetry).  Refuses non-finite values (JSON has no NaN)."""
        if not np.all(np.isfinite(self._T)):
            raise ValueError("Chi2Tensor.to_file: the tensor has non-finite values")
        prov = self._provenance if provenance is None else provenance
        if prov is not None and not isinstance(prov, dict):
            raise TypeError("Chi2Tensor.to_file: provenance must be a dict or None")
        comps = {}
        for key in _KEYS:
            i, j, k = _AX[key[0]], _AX[key[1]], _AX[key[2]]
            v = self._T[..., i, j, k]
            if not np.any(v != 0):
                continue
            if self._E is None:
                comps[key] = {"re": float(v.real), "im": float(v.imag)}
            else:
                comps[key] = {"re": v.real.tolist(), "im": v.imag.tolist()}
        from dynameta import __version__
        doc = {
            "schema": SCHEMA,
            "kind": self._kind,
            "unit": UNIT_BY_KIND[self._kind],
            "convention": CONVENTION,
            "axes": dict(_AXES),
            "label": str(self.label),
            "energy_axis": "photon energy of the FUNDAMENTAL, eV",
            "energy_eV": None if self._E is None else self._E.tolist(),
            "energy_shift_eV": self._shift,
            "components": comps,
            "provenance": prov if prov is not None else {},
            "written_by": "dynameta {}".format(__version__),
        }
        try:
            text = json.dumps(doc, indent=2, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise TypeError("Chi2Tensor.to_file: provenance is not JSON-serialisable ({})".format(exc)) from exc
        # one line per number list (a real newline never occurs inside a JSON string, so only
        # formatting whitespace between list items is touched)
        text = re.sub(r'\[([^\[\]{}"]*\n[^\[\]{}"]*)\]', lambda m: "[" + " ".join(m.group(1).split()) + "]", text)
        # and one line per constant element ({"re": x, "im": y}; quotes inside JSON strings are escaped)
        text = re.sub(r'\{\s*"re": ([^,\s\[]+),\s*"im": ([^\s}\[]+)\s*\}', r'{"re": \1, "im": \2}', text)
        with open(path, "w", encoding="ascii") as fh:
            fh.write(text + "\n")

    @classmethod
    def from_file(cls, path: str) -> "Chi2Tensor":
        """Read a ``SCHEMA`` JSON file (UTF-8; see to_file).  Refuses another schema or version, a unit
        that does not match the kind, another index / axes convention, malformed component arrays and
        non-finite numbers (NaN / Infinity, which to_file never writes)."""
        def _no_constant(name):
            raise ValueError("Chi2Tensor.from_file: {!r} contains the non-finite JSON constant {} (JSON has no "
                             "NaN / Infinity, and to_file never writes them); fix the numbers".format(path, name))
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh, parse_constant=_no_constant)
        if not isinstance(doc, dict) or "schema" not in doc:
            raise ValueError("Chi2Tensor.from_file: {!r} is not a dynameta chi(2) file (no 'schema')".format(path))
        sch = doc["schema"]
        if sch != SCHEMA:
            if isinstance(sch, str) and sch.startswith(SCHEMA.split("/")[0] + "/"):
                raise ValueError("Chi2Tensor.from_file: {!r} has schema {!r}; this dynameta reads only {!r} "
                                 "(upgrade dynameta, or convert the file)".format(path, sch, SCHEMA))
            raise ValueError("Chi2Tensor.from_file: {!r} has unknown schema {!r} (expected {!r})"
                             .format(path, sch, SCHEMA))
        kind = doc.get("kind")
        if kind not in ("sheet", "bulk", None):
            raise ValueError("Chi2Tensor.from_file: kind must be 'sheet', 'bulk' or null, got {!r}".format(kind))
        if doc.get("unit") != UNIT_BY_KIND[kind]:
            raise ValueError("Chi2Tensor.from_file: unit {!r} does not match kind {!r} (a {} tensor is in {!r}); "
                             "the values must be SI".format(doc.get("unit"), kind, kind, UNIT_BY_KIND[kind]))
        if doc.get("convention") != CONVENTION:
            raise ValueError("Chi2Tensor.from_file: polarization convention {!r} is not this library's {!r}; "
                             "convert the values and write the file with to_file: a chi(2) quoted in the "
                             "E e^(-iwt) + c.c. convention is TWICE this library's chi for the same physical "
                             "polarization (divide it by 2); for a tabulated d coefficient (d = chi_Boyd / 2) "
                             "use chi = d".format(doc.get("convention"), CONVENTION))
        if doc.get("axes") != _AXES:
            raise ValueError("Chi2Tensor.from_file: axes {!r} differ from {!r}; rotate the tensor so the surface "
                             "normal is z and the first index is the SH polarization".format(doc.get("axes"), _AXES))
        E = doc.get("energy_eV")
        comps = doc.get("components")
        if not isinstance(comps, dict):
            raise ValueError("Chi2Tensor.from_file: 'components' must be an object keyed 'xxx'...'zzz'")
        if E is None:
            T = np.zeros((3, 3, 3), dtype=np.complex128)
        else:
            E = np.asarray(E, dtype=np.float64)
            if E.ndim != 1 or E.size < 2:
                raise ValueError("Chi2Tensor.from_file: energy_eV must be null or a list of >= 2 energies")
            if not np.all(np.isfinite(E)):
                raise ValueError("Chi2Tensor.from_file: energy_eV has non-finite values")
            T = np.zeros((E.size, 3, 3, 3), dtype=np.complex128)
        for key, v in comps.items():
            if key not in _KEYS:
                raise ValueError("Chi2Tensor.from_file: unknown component key {!r} (lower-case 'xxx'...'zzz')"
                                 .format(key))
            if not isinstance(v, dict) or set(v) != {"re", "im"}:
                raise ValueError("Chi2Tensor.from_file: component {!r} must be {{'re': ..., 'im': ...}}".format(key))
            re_, im_ = np.asarray(v["re"], dtype=np.float64), np.asarray(v["im"], dtype=np.float64)
            want = () if E is None else (E.size,)
            if re_.shape != want or im_.shape != want:
                raise ValueError("Chi2Tensor.from_file: component {!r} has shape {} / {}, expected {}"
                                 .format(key, re_.shape, im_.shape, want))
            if not (np.all(np.isfinite(re_)) and np.all(np.isfinite(im_))):
                raise ValueError("Chi2Tensor.from_file: component {!r} has non-finite values".format(key))
            i, j, k = _AX[key[0]], _AX[key[1]], _AX[key[2]]
            T[..., i, j, k] = re_ + 1j * im_
        shift = float(doc.get("energy_shift_eV", 0.0))
        if not math.isfinite(shift):
            raise ValueError("Chi2Tensor.from_file: energy_shift_eV must be finite, got {!r}".format(shift))
        out = cls(T, energies_eV=E, energy_shift_eV=shift,
                  label=str(doc.get("label", "")), kind=kind)
        prov = doc.get("provenance")
        out._provenance = prov if isinstance(prov, dict) and prov else None
        return out


def from_spectrum_directory(path: str, *, unit: float, prefix: Optional[str] = None, kind: Optional[str] = None,
                            label: str = "", symmetric: bool = True) -> Chi2Tensor:
    """Dispersive tensor from every ``<prefix>_shg_<ijk>.txt`` file in the folder ``path`` (three-column
    text spectra: fundamental photon energy in eV, imaginary part, real part; see load_chi2_spectrum),
    via ``Chi2Tensor.from_spectrum_files``.  The file values are used as given: ``unit`` converts the
    file unit to SI (1e-24 for pm^2/V, 1e-12 for pm/V) and carries any convention factor (times 0.5
    for values quoted in the E e^{-iwt} + c.c. convention).  ``prefix`` selects one material when a
    folder holds files of more than one (e.g. a stray 'TiO2_shg_xxx.txt' among 'AlN_shg_*.txt');
    without it, mixed prefixes are refused.  The folder is LISTED, not globbed, so a folder name with
    glob characters (``run[1]``) is read as it is."""
    if not os.path.isdir(path):
        raise ValueError("from_spectrum_directory: {!r} is not a directory".format(path))
    pat = re.compile(r"^(?P<pre>.+)_shg_(?P<key>[xyzXYZ]{3})\.txt$")
    found: Dict[str, Dict[str, str]] = {}
    for name in sorted(os.listdir(path)):
        m = pat.match(name)
        if m and os.path.isfile(os.path.join(path, name)):
            found.setdefault(m.group("pre"), {})[m.group("key").lower()] = os.path.join(path, name)
    if prefix is not None:
        if prefix not in found:
            raise ValueError("from_spectrum_directory: no '{}_shg_<ijk>.txt' files in {!r} (prefixes found: {})"
                             .format(prefix, path, sorted(found)))
        files = found[prefix]
    else:
        if not found:
            raise ValueError("from_spectrum_directory: no '*_shg_<ijk>.txt' files in {!r}".format(path))
        if len(found) > 1:
            raise ValueError("from_spectrum_directory: {!r} holds files of several materials {} -- pass prefix="
                             .format(path, sorted(found)))
        files = next(iter(found.values()))
    return Chi2Tensor.from_spectrum_files(files, unit=unit, symmetric=symmetric, label=label, kind=kind)
