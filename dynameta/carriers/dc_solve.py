"""
Pluggable Stage-1 DC solve methods.

  "newton" : coupled Newton (DEVSIM's native ds.solve). Fast and quadratic when
             it converges -- the default; good for equilibrium and for
             well-conditioned transport.
  "gummel" : decoupled (Gummel) outer iteration -- alternately solve the Poisson
             equations with the carrier densities frozen, then the carrier
             continuity equations with the potential frozen, until both stop
             changing. Intended to be robust to the stiff Poisson<->continuity
             coupling on degenerate gated accumulation; coupled Newton no longer
             diverges there with the staged Poisson-presolve recipe
             (validation/gated_dd*.py), so Gummel remains an alternative outer
             iteration. Variables are frozen by DELETING their equations
             (via eq_registry) for one sub-solve and re-adding them after.
             VALIDATED on unipolar ohmic transport: validation/gummel_vs_newton.py
             shows the Gummel fixed point equals the coupled-Newton solution to
             machine precision (fields and terminal current) and matches the
             analytic ohmic limit. The GUMMEL ROUTE is STILL EXPERIMENTAL for
             the degenerate gated-ACCUMULATION case it was originally built
             for -- untested there; the PROVEN route for gated accumulation is
             the staged Poisson-presolve + coupled Newton recipe:
             validation/gated_dd.py (1D), gated_dd_2d.py (2D full-edge ohmic
             ground), gated_dd_builder.py (the reference metasurface). (The
             physics_drift_diffusion KNOWN LIMITATION marker this caveat once
             cited was removed abb7255, 2026-06-02.) "newton" stays the default.
             UNIPOLAR ONLY: a device carrying HoleContinuityEquation is REFUSED with a
             ValueError naming method="newton" (audit C-15).

Add new methods by extending solve_dc's dispatch.
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from typing import Sequence

import numpy as np
from dynameta.carriers.devsim_env import import_devsim

ds = import_devsim()      # D0: devsim via its ONE import home (BLAS pinned before the first import)

from dynameta.carriers import eq_registry as R
from dynameta.carriers import extended_precision as XP
from dynameta.carriers import well_posedness as WP
# audit C10-d: the Fermi-Dirac SOLUTION-level ceiling test. solve_dc is the one wrapper that owns a
# CONVERGED state (both its methods return only after the solve succeeded), which is what the check
# needs -- the doping-level test at contact setup runs before any solve and cannot see accumulation.
from dynameta.carriers.physics_bipolar_dd import warn_if_solution_exceeds_fd_ceiling
from dynameta.warning_types import UnreliableResultWarning

POTENTIAL_EQ = "PotentialEquation"
# The Gummel path is UNIPOLAR (electron-only): it freezes exactly these continuity equations during
# the Poisson sub-solve. A bipolar device is REFUSED (audit C-15, below) -- use method="newton".
CARRIER_EQS = ("ElectronContinuityEquation",)
# Continuity equations the Gummel splitting does NOT know how to freeze. Their presence on the device
# means the "Poisson sub-solve" would really be a coupled Poisson+hole Newton -- not Gummel at all.
_UNSUPPORTED_CARRIER_EQS = ("HoleContinuityEquation",)
# Solution variables tracked for the Gummel convergence snapshot (electron-only -> no 'Holes'; there
# is also no ElectronQFL -- Electrons is the solution variable, not a quasi-Fermi level; F7).
_TRACK_VARS = ("Potential", "Electrons")


# ---- v0.15 (plan 4.4.1): the density-scaled default absolute tolerance -------------------------
# DEVSIM's Newton convergence test (devsim/devsim main, read 2026-11-04: Equation.cc DefaultUpdate,
# Region.cc / Device.cc Update, math/Newton.cc):
#   per equation   abs = max_nodes |dx|          rel = max_nodes |dx| / (|x| + 1e-10)
#   per region     the SUM over its equations (both)
#   per device     abs = MAX over regions,       rel = SUM over regions
#   converged      rel < relative_error  AND  abs < absolute_error, for every device (and the circuit)
# So the absolute error of a drift-diffusion region is in practice its largest DENSITY update (m^-3;
# a Poisson-only region's is in volts), and because the two tests are ANDed, raising absolute_error
# can never accept a state the relative test rejects -- it can only remove a test that cannot be met.
# Round-off floors max|dx| at kappa * u * S (S = solution_size below; kappa measured 2-4 ulp median,
# <= 36 ulp max on the GATE C accumulation, tests/test_dc_solve_abs_tol.py), so a fixed 1e10 m^-3 is
# below that floor once S > ~1e24 m^-3 and Newton then stalls at relative ~1e-15 "waiting for a lucky
# update". The default is therefore the larger of the historical 1e10 and ABS_TOL_ULPS unit round-offs
# of S: 1024 u = 512 ulp, 14x the worst measured floor.
ABS_TOL_FLOOR = 1.0e10
ABS_TOL_ULPS = 1024
UNIT_ROUNDOFF_DOUBLE = 2.0 ** -53
# boost cpp_bin_float_quad / __float128: 113-bit significand (the extended Newton's RESIDUAL precision;
# its relative updates fall to ~1e-33, extended_precision module docstring)
UNIT_ROUNDOFF_EXTENDED = 2.0 ** -113


def solution_size(device: "str | None" = None) -> float:
    """DEVSIM's aggregate solution size S: the max over regions of the SUM over that region's
    equations of max over nodes |x| (x = the equation's variable), evaluated on the CURRENT node
    values -- the same aggregation DEVSIM applies to the Newton updates (module comment above), so
    `ABS_TOL_ULPS * u * S` is the absolute error round-off alone produces. `device=None` takes the max
    over every live device: DEVSIM solves them all in ONE Newton and tests each against the same
    absolute_error. Units are mixed exactly as DEVSIM mixes them (m^-3 + V + ...)."""
    devices = list(ds.get_device_list()) if device is None else [device]
    size = 0.0
    for d in devices:
        for r in ds.get_region_list(device=d):
            s_r = 0.0
            for eq in ds.get_equation_list(device=d, region=r):
                var = ds.get_equation_command(device=d, region=r, name=eq)["variable_name"]
                vals = np.abs(np.asarray(ds.get_node_model_values(device=d, region=r, name=var),
                                         dtype=np.float64))
                if vals.size:
                    s_r += float(vals.max())
            size = max(size, s_r)
    return size


def default_abs_tol(device: "str | None" = None) -> float:
    """The default DC absolute tolerance `max(ABS_TOL_FLOOR, ABS_TOL_ULPS * max_d u_d S_d)` (plan
    4.4.1, decision 58) -- the ONE implementation; `solve_dc(abs_tol=None)` resolves through it on the
    PRE-solve state, over EVERY live device (device=None).

    WHY EVERY LIVE DEVICE (v0.15 fix, 2026-11-06): DEVSIM's ds.solve runs ONE Newton over all live
    devices and requires abs < absolute_error on EACH of them, so the tolerance must be attainable on
    the worst one. Sizing only the device being solved left a converged, heavier device kept alive by a
    previously run test (a module-scoped 1-D MOS at 9 V accumulation: floor 2.0e11) above a light device's
    1.1e11 -- 60 iterations of stall in a 2-D builder solve whose own physics had converged to
    relative 1e-15 (tests/test_dc_solve_abs_tol.py::test_default_sizes_every_live_device).
    u_d = 2^-53 for a double device and 2^-113 for an extended-precision one (its residual is
    assembled in 128-bit; a double device keeps its double residual inside the extended Newton, so a
    mixed set is sized by the double device). S_d = `solution_size(d)`.
    `device` = one name sizes that device alone (a diagnostic; NOT what one ds.solve needs).

    WHEN TO USE WHICH:
      * leave abs_tol=None (this default) for any DC solve -- it equals the historical 1e10 exactly
        (the same float reaches DEVSIM, so results are byte-identical) whenever every live device has
        S < 1e10 / (1024 * 2^-53) = 8.8e22 m^-3 (extended devices: up to S ~ 1e41); above that it is
        the round-off-attainable criterion, 512 ulp of the largest S.
      * pass an explicit float to reproduce a historical run or to demand an absolute density
        criterion on purpose; it is passed to DEVSIM unchanged (and must then be attainable on every
        live device).
    What the default does NOT do: it never loosens the delivered accuracy -- the relative criterion
    (a MAX over nodes of |dx|/(|x| + 1e-10)) still binds every node, minority densities included
    (a 1e8 m^-3 hole density next to a 7.5e25 electron peak is still converged to rel_tol: gate
    tests/test_dc_solve_abs_tol.py). The relative criterion's own floor for variables near 0
    (|dx|/(|x| + 1e-10) with x ~ 0: density-gradient Lambda tails) is a separate unattainability that
    this does not address -- that one is what extended precision is for."""
    devices = list(ds.get_device_list()) if device is None else [device]
    worst = max(((UNIT_ROUNDOFF_EXTENDED if XP.is_enabled(d) else UNIT_ROUNDOFF_DOUBLE)
                 * solution_size(d) for d in devices), default=0.0)
    return max(ABS_TOL_FLOOR, ABS_TOL_ULPS * worst)


def solve_dc(device: str, *, method: str = "newton",
              abs_tol: "float | None" = None, rel_tol: float = 1e-5, max_iter: int = 60,
              gummel_outer_max: int = 120, gummel_tol: float = 1e-5,
              gummel_inner_iter: int = 30,
              semiconductor_regions: Sequence[str] = (),
              verbose: bool = False) -> None:
    """One DC operating-point solve of every live DEVSIM device (DEVSIM's Newton is global).

    A DC solve iterates EVERY live DEVSIM device, not only `device`: a device left live by earlier work
    both affects this solve's convergence (it must meet the same absolute and relative tests) and is
    itself moved by it (its values change by round-off although nothing about it was touched), so tear
    down devices you no longer need, and compare two separate solves bitwise only in a process with no
    unrelated device live (the test suite's @pytest.mark.devsim_isolated).

    abs_tol: None (default, v0.15) resolves through `default_abs_tol()` on the pre-solve state of
        EVERY live device (DEVSIM's Newton solves and tests them all against one absolute_error) --
        identical to the old fixed 1e10 while every live device has S < 8.8e22 m^-3 (extended devices:
        always), the round-off-attainable 512 ulp of the largest S above (see default_abs_tol for when
        to override). A float is passed to DEVSIM unchanged. The Gummel sub-solves use the same
        resolved value.
    rel_tol, max_iter: DEVSIM's relative_error / maximum_iterations, unchanged.
    method: "newton" (coupled, the default) or "gummel" (unipolar only; module docstring).

    WELL-POSEDNESS (v0.15, plan 4.4.2): before the Newton every live device goes through
    well_posedness.ensure_dc_well_posed (cached per equation-set fingerprint), which raises
    IllPosedDCError (a ValueError) for an EXACTLY singular DC problem -- a floating body, a pure-Neumann
    potential -- instead of letting round-off pick the answer. A Newton failure that STALLED (ran out of
    iterations after some iterate came within 1e-2 of a solution) is re-raised as devsim.error with the conditioning diagnosis
    (well_posedness.diagnose_singular: "near-singular DC Jacobian ... mode in Electrons ...") appended.

    A RELATIVE TEST ON A ZERO UNKNOWN (v0.15, 2026-11-08). DEVSIM's relative update is |dx| / (|x| + 1e-10),
    so for an unknown that is ~0 -- a circuit source current at an equilibrium bias, a potential that is 0
    at a node by symmetry -- it is the absolute test |dx| < rel_tol x 1e-10, which the round-off of a
    converged update may never meet; whether the solve exits then depends on the last bits (BLAS build,
    CPU). The failure message lists every unmet test INCLUDING the circuit, tags such entries with the
    bound |x| <= ... (_unmet_tests), and, when they are all of that kind, explains it (ZERO_UNKNOWN_NOTE)
    instead of running the conditioning diagnosis.

    TIGHT CONVERGENCE ON A POTENTIAL-ONLY DEVICE (every semiconductor region in equilibrium mode, so
    Potential is the only unknown). At a 0 V seed every potential is ~0, and in the screened interior of
    a degenerate film it stays ~0 at any bias, so rel_tol acts there as |dx| < rel_tol x 1e-10 V: MEASURED
    on the gated 6 nm degenerate film of tests/_gated_film_fixture.py (LayeredDevsimBuilder, 0 V and 0.5 V),
    rel_tol 1e-5 and 1e-6 converge on both meshes; 1e-7 converges on the default (screening-graded) mesh and
    fails on the legacy one, 1e-8 fails on both, each failure at the 0 V seed with the zero-unknown note
    (relative 2.6e-8 on the default mesh, 1.3e-7 to 3.6e-7 on the legacy one, at absolute updates of 3e-18 to
    5e-17 V); abs_tol=1e-14 converges at 0 V and 0.5 V on both meshes. Set a tight target with
    abs_tol IN VOLTS (e.g. 1e-14, stricter than rel_tol=1e-7 on a 0.5 V swing) and keep rel_tol at its
    default; nothing maps one to the other automatically.

    THE 2 GiB UMFPACK CAP (2026-11-29). With devsim's bundled UMFPACK 5.1 as the direct solver, a solve whose
    largest LU factorization used >= UMFPACK_MEMORY_WARN_FRACTION (0.5) of that build's hard 2 GiB work-area
    cap raises an AdvisoryWarning (once per device per band 0.5 / 0.75 / 0.9; the result is unaffected), and a
    factorization past the cap fails naming it (devsim_env.umfpack_memory_guard)."""
    _memory_window_reset()
    if method == "newton":
        if abs_tol is None:
            abs_tol = default_abs_tol()
        _newton(device, abs_tol, rel_tol, max_iter)
        warn_if_solution_exceeds_fd_ceiling(device)             # audit C10-d (converged state)
        _memory_advisory(device)
        return
    if method == "gummel":
        warnings.warn(
            "solve_dc(method='gummel'): validated against Newton on unipolar ohmic transport "
            "(validation/gummel_vs_newton.py), but EXPERIMENTAL for the degenerate "
            "gated-accumulation case it targets (convergence unproven there; the proven "
            "route is the staged Poisson-presolve + coupled Newton recipe, "
            "validation/gated_dd*.py). "
            "method='newton' (default) remains the supported general route.", UnreliableResultWarning, stacklevel=2)
        if abs_tol is None:
            abs_tol = default_abs_tol()
        # No carrier equations present (e.g. equilibrium mode) -> Gummel is just
        # a Poisson solve; fall back to Newton.
        if not (set(CARRIER_EQS) & R.equation_names(device)):
            _newton(device, abs_tol, rel_tol, max_iter)
            warn_if_solution_exceeds_fd_ceiling(device)         # audit C10-d (converged state)
            _memory_advisory(device)
            return
        # audit C-15 (2026-11-02): REFUSE a bipolar device instead of silently running a non-Gummel
        # splitting on it. CARRIER_EQS holds electrons only, so on a device that also carries
        # HoleContinuityEquation step (1) solved Poisson COUPLED to the hole equation (electrons
        # frozen), step (2) solved electrons+holes, and the convergence snapshot never looked at
        # Holes. Measured on a 200 nm abrupt Si pn diode (+-1e23 m^-3, Boltzmann, DEVSIM 2.10):
        # from the converged equilibrium, a 20 mV (and a 300 mV) forward step ran all 120 outer
        # passes without converging and left Potential/Electrons/Holes 31x/9.6x/0.90x (max rel)
        # away from the coupled-Newton answer. Implementing bipolar Gummel by ALSO freezing the hole
        # density was tried and is worse: the density-frozen (linear) Poisson step diverges on the
        # same diode at both biases (devsim "Convergence failure!", Holes off by 1.9e6x / 9.7e9x),
        # the classic failure that makes textbook Gummel freeze the QUASI-FERMI potentials and solve
        # a NONLINEAR Poisson (Gummel 1964; Selberherr, "Analysis and Simulation of Semiconductor
        # Devices", Sec. 7.2). That is a different solver (Slotboom/QFL variables) with no
        # validation in this repo, and the bipolar builders (devsim_3d, devsim_layered
        # _solve_bipolar) already hard-route to Newton, so the honest option is to refuse loudly.
        bipolar = sorted(set(_UNSUPPORTED_CARRIER_EQS) & R.equation_names(device))
        if bipolar:
            raise ValueError(
                "solve_dc(method='gummel'): device {!r} carries {} -- it is BIPOLAR, and the Gummel "
                "route is electron-only (it freezes {} only, so the 'Poisson' sub-solve would be a "
                "coupled Poisson+hole Newton and the convergence test would never see Holes; audit "
                "C-15). Use method='newton' (the coupled solve the bipolar builders already use)."
                .format(device, bipolar, list(CARRIER_EQS)))
        # audit C-6: the signature default semiconductor_regions=() makes the Gummel convergence
        # test VACUOUS -- _snapshot returns {}, _max_rel_change({}, {}) == 0.0 < gummel_tol, and the
        # solver reports success after ONE outer pass having never checked that anything converged.
        # Every in-repo caller passes the argument, so this only ever fires on the public-API trap.
        if not tuple(semiconductor_regions):
            raise ValueError(
                "solve_dc(method='gummel'): semiconductor_regions is EMPTY. The Gummel outer "
                "iteration measures convergence from a snapshot of {} on those regions, so with no "
                "regions the test is vacuous (max relative change over an empty set = 0.0 < "
                "gummel_tol) and the solve returns SUCCESS after one outer pass without ever "
                "converging (audit C-6). Pass the semiconductor region name(s), e.g. "
                "semiconductor_regions=['semi'] -- devsim.get_region_list(device={!r}) lists "
                "them.".format(list(_TRACK_VARS), device))
        WP.ensure_dc_well_posed()           # the coupled problem; the sub-solves freeze a variable
        _gummel(device, abs_tol, rel_tol, gummel_inner_iter, gummel_outer_max,
                gummel_tol, semiconductor_regions, verbose)
        # ONE check per solve_dc call, not one per outer iteration: _gummel raises unless the outer
        # loop actually converged, so this line is reached only with a converged state in hand.
        warn_if_solution_exceeds_fd_ceiling(device)             # audit C10-d
        _memory_advisory(device)
        return
    raise ValueError("unknown dc solve method: {!r}".format(method))


_MEMORY_WARNED: set = set()


def _memory_window_reset() -> None:
    from dynameta.carriers.devsim_env import umfpack_memory_guard
    umfpack_memory_guard()["window_peak"] = 0.0


def _memory_advisory(device: str) -> None:
    """solve_dc's UMFPACK-cap advisory (docstring there; the record is devsim_env.umfpack_memory_guard's)."""
    from dynameta.carriers.devsim_env import umfpack_memory_band, umfpack_memory_guard
    from dynameta.warning_types import AdvisoryWarning
    rec = umfpack_memory_guard()
    band = umfpack_memory_band(rec["window_peak"])
    if band is None or (device, band) in _MEMORY_WARNED:
        return
    _MEMORY_WARNED.add((device, band))
    warnings.warn(
        "solve_dc({!r}): the largest LU factorization of this solve used {:.2f} of the hard 2 GiB work-area cap "
        "of devsim's bundled UMFPACK 5.1 (its 32-bit-index build; the cap does not grow with the machine's RAM). "
        "This result is unaffected, but the fill follows the Newton iterate's values, so another solve on this "
        "mesh (a further bias, a worse start) can pass the cap and fail with 'umfpack numeric failed: "
        "UMFPACK_ERROR_out_of_memory'. Start closer to the solution (solve_equilibrium_start, smaller steps) or "
        "reduce the unknowns.".format(device, rec["window_peak"]), AdvisoryWarning, stacklevel=3)


# ---- the quasi-equilibrium start (2026-11-29; docs/audit/2026-11-29-nightly-equilibrium-start.md) -------------
# The closed solve is a STARTING POINT, so it exits on a relative test kept above the round-off floor of a
# potential that is 0 at a node by symmetry (ZERO_UNKNOWN_NOTE): |dpsi| / (|psi| + 1e-10) is there the absolute
# test |dpsi| < rel_tol x 1e-10 V, and 1024 unit round-offs of a 0.88 V swing (the house ABS_TOL_ULPS margin)
# need rel_tol >= 1e-3. MEASURED on the 30-deg slant of tests/test_devsim_btbt_resolution_2d.py (|psi| = 9.5e-16 V
# at its centre node): at rel_tol 1e-8 the closed solve's carriers met 1e-14 after ~20 steps and its potential
# then sat at 1.3e-7 - 2.4e-7 for ~40 more until one update fell under the test by chance (62 steps at 0.25 nm).
# The full Newton after it keeps the caller's own criteria; from this start its last steps are quadratic.
START_REL_TOL = 1e-3


def solve_equilibrium_start(device: str, regions, *, abs_tol: "float | None" = None,
                            rel_tol: float = START_REL_TOL, max_iter: int = 100) -> dict:
    """A zero-bias starting point for the full drift-diffusion Newton: on every region in `regions` (a name
    or a sequence) close BOTH carriers on one quasi-Fermi level (physics_bipolar_dd.
    setup_quasi_equilibrium_carrier), solve that nonlinear Poisson problem (solve_dc), and re-open both
    carriers -- the device then holds its own continuity equations again, at a state that IS the
    equilibrium to rel_tol. Returns {"<region>:<carrier>": reference contact}. Then solve the full model
    with your own criteria (its first update is already small), or set a bias and solve.

    WHY. The starting point decides whether a coupled Newton converges quickly or wanders. The built-in
    seed (physics_bipolar_dd.setup_equilibrium_seed_models + equilibrium_seed_psi_expr, what the library
    builders solve from) is locally neutral: good away from junctions, but its carriers do not follow the
    potential. A Poisson pre-solve with the carriers FROZEN at that seed is worse: zero net charge makes it a
    Laplace problem whose answer smears every built-in step across the device, and the coupled Newton from
    it wanders before it lands (MEASURED 2026-11-24, 2-D corner diode, Fermi-Dirac: 178 of 186 steps at
    relative updates ~1e3 on this box, > 400 on a CI runner). With the closure the carriers follow psi through
    their quasi-Fermi level, which at zero bias is the SAME level everywhere -- that is equilibrium, so
    the closed problem's solution is the full model's (corner: 19 closed steps, then 1 full step; the
    0.25 nm 30-deg slant: peak LU memory 0.24 of devsim's UMFPACK cap instead of up to 0.92).

    CONTACTS. Each carrier is referred to the ohmic contact of the region (setup_contact_ohmic_bipolar, a
    `<contact>_bias` parameter) where its density is largest (its majority side; ties by name);
    allow_imref_split=True states the one-level intent. Every such contact of a region must sit at the
    same bias (equilibrium), else ValueError. A circuit-driven contact cannot be the reference (no bias
    parameter) and is skipped; if a carrier has no other ohmic contact, ValueError. The contact nodes must
    hold their pinned values, which the built-in seed does by construction (the C-10 seed frame), and DEVSIM
    must list them (get_element_node_list(contact=...)); a contact it lists no elements for is refused
    (ValueError: MEASURED on a 2-D tensor mesh whose contact column lost its edges) -- start such a device
    from the seed instead.

    rel_tol defaults to START_REL_TOL = 1e-3 (module comment: the closed solve is a start, its test is kept
    above the zero-node round-off floor); abs_tol None resolves as in solve_dc. The closures are removed on
    every exit, failure included (solve_dc re-raises its diagnosis)."""
    from dynameta.carriers import physics_bipolar_dd as BP
    from dynameta.carriers.physics_density_gradient import _contact_nodes
    regions = [regions] if isinstance(regions, str) else list(regions)
    if not regions:
        raise ValueError("solve_equilibrium_start: no region given")
    circuit = R.circuit_driven_contacts(device)
    params = set(ds.get_parameter_list(device=device))
    chosen = {}
    for r in regions:
        if BP.quasi_equilibrium_carriers(device, r):
            raise ValueError("solve_equilibrium_start: region {!r} already has a quasi-equilibrium closure "
                             "({})".format(r, ", ".join(BP.quasi_equilibrium_carriers(device, r))))
        biases = {}
        for carrier, sp in BP._QE.items():
            cands = [c for c in BP._ohmic_pins(device, r, sp["eq"])
                     if c not in circuit and "{}_bias".format(c) in params]
            if not cands:
                raise ValueError("solve_equilibrium_start: region {!r} has no ohmic contact with a bias parameter "
                                 "pinning {} (circuit-driven contacts cannot be the reference)".format(r, sp["var"]))
            vals = np.asarray(ds.get_node_model_values(device=device, region=r, name=sp["var"]), dtype=np.float64)
            nodes = {c: _contact_nodes(device, r, c) for c in cands}
            empty = sorted(c for c in cands if nodes[c].size == 0)
            if empty:
                raise ValueError("solve_equilibrium_start: DEVSIM lists no contact elements for contact(s) {} on region "
                                 "{!r} (get_element_node_list), so the quasi-Fermi reference cannot be read there; use "
                                 "the seed start (solve the full model from the built-in seed) on this mesh".format(
                                     ", ".join(repr(c) for c in empty), r))
            dens = {c: float(np.mean(vals[nodes[c]])) for c in cands}
            chosen[(r, carrier)] = max(sorted(cands), key=lambda c: dens[c])
            for c in cands:
                biases[c] = float(ds.get_parameter(device=device, name="{}_bias".format(c)))
        if len(set(biases.values())) > 1:
            raise ValueError("solve_equilibrium_start: region {!r} is not at equilibrium -- its ohmic contacts sit "
                             "at different biases ({}); this is a ZERO-BIAS start (set the biases equal, solve, "
                             "then ramp)".format(r, ", ".join("{}_bias={:g}".format(c, v)
                                                              for c, v in sorted(biases.items()))))
    closed = []
    try:
        for (r, carrier), c in chosen.items():
            BP.setup_quasi_equilibrium_carrier(device, r, carrier, contact=c, allow_imref_split=True)
            closed.append((r, carrier))
        # (devsim's get_circuit_node_list ASSERTs fatally when no circuit exists, MEASURED: eq_registry's
        # record of circuit-driven contacts on every live device is the test)
        if any(R.circuit_driven_contacts(d) for d in ds.get_device_list()):
            _solve_devices_only(device, abs_tol, rel_tol, max_iter)
        else:
            solve_dc(device, method="newton", abs_tol=abs_tol, rel_tol=rel_tol, max_iter=max_iter)
    finally:
        for r, carrier in reversed(closed):
            BP.delete_quasi_equilibrium_carrier(device, r, carrier)
    return {"{}:{}".format(r, carrier): c for (r, carrier), c in chosen.items()}


# DEVSIM tests the circuit with the devices' one relative_error, and at an equilibrium bias a circuit source current is
# a ~0 unknown (ZERO_UNKNOWN_NOTE): MEASURED on the child's lateral Zener with 'hi' circuit-driven, closed, 2026-11-29:
# |dI| 3e-11 A of round-off, the circuit's relative test random-walking over 0.05-0.19 for all 100 iterations while
# every device test sat at 1e-14. The start does not need the circuit current (the full solve after it computes
# it), so with a live circuit the closed solve's criterion is the DEVICES' own: DEVSIM's absolute test as usual and
# every device's relative error below rel_tol; DEVSIM's relative test is lifted out of the way
# (_NO_RELATIVE_TEST) and the device criterion is checked after every call (validation/devsim_noise.
# solve_zero_current does the same for a full solve at zero current, at a fixed circuit level).
_NO_RELATIVE_TEST = 1e300


def _solve_devices_only(device, abs_tol, rel_tol, max_iter):
    from dynameta.carriers.physics_traps import kinetic_dc_form
    if abs_tol is None:
        abs_tol = default_abs_tol()
    WP.ensure_dc_well_posed()
    _memory_window_reset()
    used, dev_rel = 0, float("inf")
    while used < max_iter:
        with kinetic_dc_form():
            info = XP.solve(type="dc", solver_type="direct", absolute_error=abs_tol,
                            relative_error=_NO_RELATIVE_TEST, maximum_iterations=max_iter - used, info=True)
        its = info.get("iterations") or ()
        used += len(its)
        if not info.get("converged", False) or not its:
            break
        dev_rel = max(d["relative_error"] for d in its[-1]["devices"])
        if dev_rel < rel_tol:
            warn_if_solution_exceeds_fd_ceiling(device)
            _memory_advisory(device)
            return
    raise ds.error("Convergence failure! (solve_equilibrium_start with a live circuit: {} Newton iterations, "
                   "absolute_error={:.4g}; the devices' relative error {:.3g} did not fall below {:g})".format(
                       used, abs_tol, dev_rel, rel_tol))


# ---- a circuit relative test that survives a zero terminal current (2026-11-30) ------------------------------
# DEVSIM tests a circuit unknown like a device one, |dx| / (|x| + 1e-10) < relative_error (ZERO_UNKNOWN_NOTE). For a
# branch CURRENT ("<source>.I") that is ~0 -- an equilibrium bias, or two carriers' contact currents that cancel --
# the test is |dI| < relative_error x 1e-10 A, and |dI| at convergence is the round-off of the terminal-current sum:
# the exit is drawn by the last bits. MEASURED 2026-11-29 (tests/test_term_bookkeeping_v2.py, carrier="both" sink:
# per-carrier contact currents 1.1e-5, their sum ~1e-22): the circuit's relative error random-walked over
# 1.5e-13 .. 3.9e-13 for all 60 Newton steps at relative_error 1e-13 while every device test sat at ~3e-16.
#
# When the circuit current is the sum of carrier contact currents that cancel (equal and opposite electron and hole
# currents), |dI| is the round-off of that sum, set by the size of the TERMS, not of the sum: the branch current is
# tested against S = sum |I_c| over the carrier contact currents of the circuit-driven contacts,
#   |dI| < rel_tol * max(|I| + 1e-10, S)
# Without cancellation S ~ |I| and this is DEVSIM's test exactly; it is looser than DEVSIM's only by the factor
# S / |I| the cancellation itself costs. At a TRUE equilibrium every carrier current is round-off too (S ~ 0) and the
# test stays DEVSIM's: there the remedies of ZERO_UNKNOWN_NOTE apply (validation/devsim_noise.solve_zero_current).
# Node VOLTAGES keep DEVSIM's test.
# REJECTED scales, MEASURED 2026-11-30 on the carrier="both" slab: (1) the componentwise (Oettli-Prager) scale of the
# contact edge fluxes, sum_v |dJ/dv| |v| = 5.9e9 A/m^2 (the majority-hole one-way streams, 2e7 each, and the potential
# terms): at relative 1e-13 it would accept a current error of 6e-4 A/m^2, 50x the 1.1e-5 A/m^2 current of the
# single-carrier case -- a looser test everywhere, not a resolution; (2) the backward error of the exported Jacobian's
# circuit rows: get_matrix_and_rhs's KCL row of the contact node keeps a residual of 2.07e-7 (2 % of the carrier
# currents) at a converged state, so it says nothing about convergence there.

#: DEVSIM's suffix of a circuit unknown that is a branch current (voltage source, inductor)
_BRANCH_CURRENT_SUFFIX = ".I"


def circuit_unknown_converged(name: str, x: float, dx: float, rel_tol: float, current_scale) -> bool:
    """The per-unknown circuit test of solve_zero_current_aware. A branch current (name ending '.I') passes when
    |dx| < rel_tol * max(|x| + 1e-10, current_scale) -- current_scale the summed magnitude of the carrier contact
    currents (_circuit_current_scale; None or 0 leaves DEVSIM's test). Any other unknown keeps DEVSIM's own
    |dx| / (|x| + 1e-10) < rel_tol."""
    ref = abs(x) + DEVSIM_REL_REGULARIZER
    if name.endswith(_BRANCH_CURRENT_SUFFIX) and current_scale:
        ref = max(ref, float(current_scale))
    return abs(dx) < rel_tol * ref


def _circuit_current_scale() -> float:
    """S = sum of |get_contact_current| over every current-carrying equation of every circuit-driven contact of every
    live device (one S for every branch current: the KCL rows are not mapped to sources here, so a multi-terminal
    circuit uses the sum over its terminals)."""
    total = 0.0
    for dev in ds.get_device_list():
        for contact in R.circuit_driven_contacts(dev):
            for eq in ds.get_contact_equation_list(device=dev, contact=contact):
                total += abs(float(ds.get_contact_current(device=dev, contact=contact, equation=eq)))
    return total


def solve_zero_current_aware(*, abs_tol=None, rel_tol: float, max_iter: int = 100) -> dict:
    """DC Newton solve whose CIRCUIT relative test survives a zero terminal current (comment block above).

    The devices are held to DEVSIM's own tests (absolute abs_tol -- default_abs_tol() when None -- and relative
    rel_tol on every device); every circuit unknown to circuit_unknown_converged: a branch current to
    |dI| < rel_tol max(|I| + 1e-10, S), S the summed magnitude of the circuit-driven contacts' carrier currents
    (_circuit_current_scale), node voltages to DEVSIM's test. Without cancellation S ~ |I| and this is DEVSIM's test;
    when the carrier currents cancel to a zero terminal current it is the test at the resolution that sum has. At a
    TRUE equilibrium (every carrier current ~0) it stays DEVSIM's (comment block above). The iteration is DEVSIM's
    Newton with its relative test lifted (_NO_RELATIVE_TEST); a state is accepted only after a call that took ONE
    Newton step, so the circuit update is that step's (the difference of the circuit values around it). Without a
    circuit the criterion is DEVSIM's.

    Returns {"iterations", "device_relative_error", "current_scale", "circuit": {unknown: (x, dx)}}; raises
    devsim.error ("Convergence failure! ...") after max_iter Newton steps, naming the unmet tests."""
    from dynameta.carriers.physics_traps import kinetic_dc_form
    if abs_tol is None:
        abs_tol = default_abs_tol()
    WP.ensure_dc_well_posed()
    _memory_window_reset()
    has_circuit = any(R.circuit_driven_contacts(d) for d in ds.get_device_list())
    names = tuple(ds.get_circuit_node_list()) if has_circuit else ()  # ASSERTs fatally with no circuit
    used, dev_rel, scale, unmet = 0, float("inf"), None, ()
    while used < max_iter:
        before = {n: float(ds.get_circuit_node_value(node=n)) for n in names}
        with kinetic_dc_form():
            info = XP.solve(type="dc", solver_type="direct", absolute_error=abs_tol,
                            relative_error=_NO_RELATIVE_TEST, maximum_iterations=max_iter - used, info=True)
        its = info.get("iterations") or ()
        used += len(its)
        if not info.get("converged", False) or not its:
            break
        if len(its) != 1:                                    # the circuit update is the LAST step's: take one more
            continue
        dev_rel = max(d["relative_error"] for d in its[-1]["devices"])
        after = {n: float(ds.get_circuit_node_value(node=n)) for n in names}
        circuit = {n: (after[n], after[n] - before[n]) for n in names}
        scale = _circuit_current_scale() if names else None   # at THIS state (the currents converge with it)
        unmet = tuple(n for n, (x, dx) in circuit.items()
                      if not circuit_unknown_converged(n, x, dx, rel_tol, scale))
        if dev_rel < rel_tol and not unmet:
            for d in ds.get_device_list():
                warn_if_solution_exceeds_fd_ceiling(d)
                _memory_advisory(d)
            return {"iterations": used, "device_relative_error": dev_rel, "current_scale": scale,
                    "circuit": circuit}
    raise ds.error("Convergence failure! (solve_zero_current_aware: {} Newton iterations, absolute_error={:.4g}; "
                   "device relative error {:.3g} vs {:g}; circuit unknowns unmet: {}; current scale {})".format(
                       used, abs_tol, dev_rel, rel_tol, ", ".join(unmet) or "none", scale))


# A failed Newton is a STALL (worth the conditioning diagnosis) when it used every iteration and CAME
# close to a solution (some iterate's relative update < _STALL_REL) -- the near-floating signature -- not
# when it diverged or aborted early. The BEST iterate, not the last: along a near-null mode the update is
# round-off amplified by 1/sigma_min (u / 1.7e-17 ~ 6 for the MOS inversion layer at 0.78-0.80 V,
# tests/test_well_posedness.py), so where the walk ends is chance -- MEASURED 2026-11-08 on the same
# fixture: Windows wanders 3e-10..4e-7 to the end; Linux (OpenBLAS 0.3.26 / glibc) reaches 4.7e-5 at
# iteration 13, then escapes to 1e3 and ends at 6.5e-2, which the old last-iterate rule called "not a
# stall" (no diagnosis). A run that never got within 1e-2 (a 0.76 -> 1.2 V jump: best 1.9e-2 / 4.5e-2
# over 40 iterations, >= 1e3 over its first 10) is not one.
_STALL_REL = 1e-2


def _stalled(info, max_iter) -> bool:
    its = info.get("iterations") or ()
    if len(its) < max_iter:
        return False
    best = [max((d.get("relative_error", np.inf) for d in it.get("devices", ())), default=np.inf)
            for it in its]
    return min(best) < _STALL_REL


def _newton(device, abs_tol, rel_tol, max_iter):
    """The coupled DC Newton: the well-posedness check, then DEVSIM's solve with info=True (it then
    REPORTS non-convergence instead of raising; the device state is restored either way), re-raised
    as devsim.error -- with the near-singular diagnosis appended when the failure is a stall, or the
    zero-unknown explanation (ZERO_UNKNOWN_NOTE) when every unmet test is a relative test on a ~0 unknown."""
    WP.ensure_dc_well_posed()
    from dynameta.carriers.physics_traps import kinetic_dc_form
    with kinetic_dc_form():                 # v0.15: kinetic trap rows in their linear DC form (no-op without)
        info = XP.solve(type="dc", solver_type="direct", absolute_error=abs_tol,
                        relative_error=rel_tol, maximum_iterations=max_iter, info=True)
    if isinstance(info, dict) and not info.get("converged", True):
        msg = ("Convergence failure! (solve_dc: {} Newton iterations, absolute_error={:.4g}, "
               "relative_error={:.4g})".format(len(info.get("iterations") or ()), abs_tol, rel_tol))
        bad = _unmet_tests(info, abs_tol, rel_tol)
        msg += _unconverged(info, abs_tol, rel_tol)
        if bad and all(b[3] is not None for b in bad):
            # not a conditioning problem: the dense SVD would only blame whatever weakly pinned mode the
            # device happens to have (2026-11-08: "mode in Holes" for a circuit-current floor)
            msg += "\n" + ZERO_UNKNOWN_NOTE
        elif _stalled(info, max_iter):
            msg += "\n" + WP.diagnose_singular()
        raise ds.error(msg)


# DEVSIM's relative update is |dx| / (|x| + 1e-10) (module comment above), so for an unknown with |x| <~ 1e-10
# the "relative" test is the ABSOLUTE test |dx| < relative_error * 1e-10, which round-off need not ever meet.
DEVSIM_REL_REGULARIZER = 1e-10
ZERO_UNKNOWN_NOTE = (
    "Every unmet test is DEVSIM's RELATIVE test |dx| / (|x| + 1e-10) on an unknown that is ~0 (|x| <= 1e-10 at "
    "its worst node, bounded from the reported errors), where it is the absolute test |dx| < relative_error x "
    "1e-10 and the round-off of the converged update may never meet it -- Newton then wanders at that floor "
    "and the exit is decided by the last bits of the arithmetic (it differs between BLAS builds / CPUs). "
    "Typical: a circuit source current at an equilibrium (zero-current) bias; a potential that is 0 at a node "
    "by symmetry. Every other test is met. Remedies: solve at a bias / reference away from the zero; or pass "
    "a relative_error above the reported floor and check the OTHER tests at the accepted iteration yourself "
    "(devsim.solve(info=True); validation/devsim_noise.solve_zero_current does this for a circuit at zero "
    "current); for a circuit current that is ~0 because carrier currents cancel, dc_solve."
    "solve_zero_current_aware (the current tested against the summed carrier currents); or, for a circuit "
    "current, park the branch with a parallel DC current source.")


def _unmet_tests(info, abs_tol, rel_tol) -> list:
    """[(label, abs, rel, zero_bound)] for every test unmet at the last iteration of a failed DEVSIM
    solve: each device equation, and the CIRCUIT (DEVSIM tests it too and it can be the only one left).
    zero_bound is set when the entry is a relative test on a ~0 unknown -- its absolute test met, its
    relative one not, and |x| at its worst-relative node provably <= DEVSIM_REL_REGULARIZER: since
    rel = |dx_r| / (|x_r| + 1e-10) with |dx_r| <= abs, |x_r| <= abs / rel - 1e-10 -- else None."""
    its = info.get("iterations") or ()
    if not its:
        return []
    entries = []
    for dv in its[-1].get("devices", ()):
        for rg in dv.get("regions", ()):
            for eq in rg.get("equations", ()):
                entries.append(("{}/{}/{}".format(dv.get("name"), rg.get("name"), eq.get("name")),
                                eq.get("absolute_error", 0.0), eq.get("relative_error", 0.0)))
    cir = its[-1].get("circuit")
    if cir:
        entries.append(("circuit", cir.get("absolute_error", 0.0), cir.get("relative_error", 0.0)))
    bad = []
    for label, a, r in entries:
        if a < abs_tol and r < rel_tol:
            continue
        bound = None
        if a < abs_tol and r > 0.0:
            b = max(a / r - DEVSIM_REL_REGULARIZER, 0.0)
            if b <= DEVSIM_REL_REGULARIZER:
                bound = b
        bad.append((label, a, r, bound))
    return bad


def _unconverged(info, abs_tol, rel_tol) -> str:
    """'; unconverged at the last iteration: dev/region/eq (abs a, rel r), ..., circuit (...)' -- names
    what holds the joint Newton back (it may be ANOTHER live device: DEVSIM solves them all together, or
    the circuit: v0.15 2026-11-08, which this list used to leave out). A relative test on a ~0 unknown is
    tagged with the bound on |x| (_unmet_tests)."""
    bad = []
    for label, a, r, bound in _unmet_tests(info, abs_tol, rel_tol):
        tag = "" if bound is None else ", relative test on a ~0 unknown: |x| <= {:.1e}".format(bound)
        bad.append("{} (abs {:.3g}, rel {:.3g}{})".format(label, a, r, tag))
    return ("; unconverged at the last iteration: " + ", ".join(bad)) if bad else ""


def _snapshot(device, regions):
    out = {}
    for r in regions:
        for v in _TRACK_VARS:
            try:
                out[(r, v)] = np.array(
                    ds.get_node_model_values(device=device, region=r, name=v))
            except Exception:
                pass   # variable not present in this region
    return out


def _max_rel_change(after, before):
    # Symmetric relative change with a sane floor: denominator = max(|after|,|before|,1e-6).
    # The old 1e-30 floor made a variable that legitimately passes through 0 (Potential
    # starts near 0) report an enormous spurious relative change (gummel-only; the path is
    # experimental, but the convergence proxy should still be meaningful).
    m = 0.0
    for k, va in after.items():
        vb = before.get(k)
        if vb is None:
            continue
        denom = np.maximum(np.maximum(np.abs(va), np.abs(vb)), 1e-6)
        m = max(m, float(np.max(np.abs(va - vb) / denom)))
    return m


@contextmanager
def _frozen(device, eq_names):
    """Freeze the variables of `eq_names` (DEVSIM has no equation-subset flag, so "freeze" means
    DELETE the equations) for the duration of the block, and ALWAYS re-add them.

    audit C-5: the freeze/solve/thaw sequence used to be three bare statements, so a Newton
    failure inside the sub-solve (`ds.solve` raises `devsim.error` on non-convergence -- the
    ROUTINE outcome the Gummel outer loop exists to tolerate) propagated out with the equations
    still deleted. The live DEVSIM device was then permanently missing an equation while
    eq_registry still recorded it, so every later solve on that device -- including a caller's
    fall-back to method='newton' -- silently solved a DIFFERENT, under-determined problem.
    Probed on DEVSIM 2.10.0. `reapply_by_name` re-creates from the recorded kwargs and the node/
    edge models persist across the delete, so re-adding is safe on any exit path."""
    for name in eq_names:
        R.delete_by_name(device, name)
    try:
        yield
    finally:
        for name in eq_names:
            R.reapply_by_name(device, name)


def _gummel(device, abs_tol, rel_tol, inner_iter, outer_max, outer_tol,
             semi_regions, verbose):
    for outer in range(outer_max):
        before = _snapshot(device, semi_regions)
        if not before:
            # audit C-6 (second mode): non-empty regions that carry NONE of the tracked variables
            # (a misspelled region name -- _snapshot swallows the per-variable lookup error) leaves
            # the convergence test just as vacuous as an empty tuple.
            raise ValueError(
                "solve_dc(method='gummel'): none of the tracked solution variables {} were "
                "readable on semiconductor_regions={} -- the convergence test would be vacuous "
                "(audit C-6). Check the region names against "
                "devsim.get_region_list(device={!r}).".format(list(_TRACK_VARS),
                                                              list(semi_regions), device))
        # (1) Poisson sub-solve: freeze carriers
        with _frozen(device, CARRIER_EQS):
            XP.solve(type="dc", solver_type="direct", absolute_error=abs_tol,
                      relative_error=rel_tol, maximum_iterations=inner_iter)
        # (2) Continuity sub-solve: freeze Potential
        with _frozen(device, (POTENTIAL_EQ,)):
            XP.solve(type="dc", solver_type="direct", absolute_error=abs_tol,
                      relative_error=rel_tol, maximum_iterations=inner_iter)

        delta = _max_rel_change(_snapshot(device, semi_regions), before)
        if verbose:
            print("[gummel]   outer {:3d}: max rel change = {:.3e}".format(outer, delta),
                   flush=True)
        if delta < outer_tol:
            return
    raise RuntimeError(
        "Gummel did not converge in {} outer iterations".format(outer_max))
