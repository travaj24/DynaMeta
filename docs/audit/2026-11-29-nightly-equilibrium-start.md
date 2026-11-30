# The nightly's intermittent DEVSIM failures: the equilibrium start (2026-11-29)

Branch `fix/nightly-equilibrium-start` (from `2b6b1a18`). The nightly `CI` workflow failed on `main` on
2026-11-17, 11-20, 11-21, 11-22, 11-24, 11-25, 11-26 and 11-29 with no code change between most of those runs.
Two failures, one cause. "Measured" means run on the Windows dev box (Ryzen 9 5900XT, scipy's OpenBLAS) or in
WSL Ubuntu on the same box with the runner's apt OpenBLAS (`OPENBLAS_CORETYPE` selects the kernel). "Inferred"
says so.

## 0. Summary

| Nightly failure | Mechanism | Fix |
| --- | --- | --- |
| `nightly-devsim`: `test_q4_q6_references_reproduce...[slant]`, h = 0.25 nm, "umfpack numeric failed" in two fresh interpreters (11-17, 20, 21, 22, 25, 26, 29) | A Laplace start; the coupled Newton wanders, and the LU fill of its wandering iterates passes the 2 GiB cap of DEVSIM's 32-bit UMFPACK 5.1 on some runners | The quasi-equilibrium start (section 4) |
| `nightly-btbt2d`: `test_corner_local_vs_nonlocal_measurement[fd_default]`, "DC solve did not converge" (11-24, 11-29) | The same Laplace start; the wandering outlasts the 400-step limit on the runner | The same start |

Both are lotteries, not regressions: the same `main` passed the whole nightly on 11-27 and 11-28, and the slant
passed on 11-24 while the corner failed. The test's retry-once-on-allocator-failure (`_child`, added with #39 on
2026-11-16) re-ran the same lottery; it is gone.
The 0.5 nm corner reference, excluded since 2026-11-08 for the same "umfpack numeric failed" (2 of 4 runs),
is re-measured again.

Library additions (`dynameta.carriers`):

* `dc_solve.solve_equilibrium_start(device, regions)`: the zero-bias quasi-equilibrium start (section 4).
* `devsim_env.umfpack_memory_guard()` (installed by `import_devsim()`): an out-of-memory factorization now
  names the 2 GiB cap, and `solve_dc` raises an `AdvisoryWarning` once a solve's largest factorization uses
  half of it (section 3).

## 1. The start both harnesses used

`tests/_btbt_nonlocal_child.py` `build_2d` and `tests/test_devsim_btbt_resolution_2d.py` `_device_2d` set the
built-in seed (`Potential = equilibrium_seed_psi_expr`, `Electrons / Holes = IntrinsicElectrons / IntrinsicHoles`),
then solved Poisson with both continuity equations deleted. `IntrinsicElectrons` is the locally neutral density
`n0(NetDoping)`, a constant during that solve, not a function of psi. So the net charge is zero at every node, and
the "presolve" is a Laplace problem: psi linear between the contacts, the junction's built-in step smeared across
the device. The library builders (`devsim_layered`, `devsim_3d`) do not do this: they solve the coupled model
directly from the seed.

From the Laplace state the coupled Newton wanders before it lands (MEASURED, sc_corner's Fermi-Dirac device at
h = 0.5 nm, Windows): 178 of its 186 steps have relative updates ~1e3, then it converges quadratically in 6. The
wandering is chaotic, so its length is decided by rounding: 186 steps on Windows, ~290 in an earlier measurement
(2026-11-08), more than 400 on the runner (the 11-24 and 11-29 failures). Section 5 has the per-kernel counts.

## 2. The 2 GiB cap of DEVSIM's UMFPACK 5.1

DEVSIM 2.11.2 factorizes through the UMFPACK 5.1 of its Python shim (`devsim/umfpack/umfshim.py`), the 32-bit
int build (`umfpack_di_*` / `umfpack_zi_*`). Its Numeric work area cannot exceed `Int_MAX / sizeof(Unit) - 1`
Units, i.e. 2 GiB with 8-byte Units, whatever RAM the machine has (`umfpack_numeric.c` line 623,
`umf_get_memory.c` line 98); a single allocation is capped at `Int_MAX` bytes too (`umf_malloc.c` line 68).
Past it `umfpack_di_numeric` returns `UMFPACK_ERROR_out_of_memory`; the shim's `error_on_result` turns every
nonzero status into "umfpack numeric failed" (the runner log also shows UMFPACK's own "ERROR: out of memory").

The fill is NOT a property of the mesh alone. The sparsity pattern is identical at every Newton step, but
threshold pivoting follows the matrix values. MEASURED on the 0.25 nm slant (151,173 unknowns), per numeric
factorization, `Info[UMFPACK_VARIABLE_PEAK]` (index 46; within 1 % of `Info[UMFPACK_PEAK_MEMORY]`) against the
cap:

| Start | Phase | Peak / cap |
| --- | --- | --- |
| Laplace (the old start) | all 206 factorizations | 0.01 - 0.92 |
| Laplace | near the solution | ~0.18 |
| quasi-equilibrium, then a zero-bias full solve (first trial) | closed solve / equilibrium / bias ramp | 0.013 / 0.157 / 0.256 |
| quasi-equilibrium as merged (no zero-bias full solve) | closed solve / bias ramp | 0.013 / 0.242 |
| quasi-equilibrium as merged, corner 0.5 nm (58,081 nodes) | closed solve / bias ramp | 0.017 / 0.470 |

The symbolic step's estimates are no predictor: `Info[20]` / `Info[21]` were 3.3 - 4.2x the cap on all 42
symbolic steps of the same run, whose numeric steps used 0.01 - 0.92 of it. So a guard cannot refuse up front;
it can only name the cap when it is hit and warn when a solve gets close (section 4).

How a wandering iterate exceeds 1.0 on some runners and not here is inferred: the iterates differ by machine
(section 1), and their fill with them.

## 3. A second lottery: the relative test at a zero potential

DEVSIM's relative update is `|dx| / (|x| + 1e-10)` (the `dc_solve` module comment). The 30-degree slant is point-
symmetric, so its centre node solves to psi = 9.5e-16 V; there the relative test at `relative_error = 1e-8` is an
absolute 1e-18 V test, below the round-off of a converged update. MEASURED at 0.25 nm (Windows), from the
quasi-equilibrium start at relative 1e-8: the closed solve's carriers met 1e-14 after ~20 steps, then its
potential sat at 1.3e-7 - 2.4e-7 for ~40 steps until one update fell under the test by chance (62 steps); the
full zero-bias solve after it took 15 steps, all at 2.6e-8 - 3.5e-7, before one passed. The old
`_device_2d` ran its full zero-bias solve at relative 1e-8 with 400 steps for the same reason (its comment: at
1e-10 the 1 nm slant "stalls on its round-off floor").

So the new start does not run a zero-bias full solve on the resolution devices at all: every reference there is
at a bias, where no node sits at psi = 0. The closed solve exits on `START_REL_TOL = 1e-3`, the house 1024-ulp
margin above that floor (`1024 u x 0.88 V / 1e-10`), as the old presolve's `PRESOLVE_REL` did. That test is only
the start's exit: the first biased solve keeps relative 1e-10.

## 4. The fixes

**`dc_solve.solve_equilibrium_start(device, regions)`.** On each region, both carriers are closed on one
quasi-Fermi level (`physics_bipolar_dd.setup_quasi_equilibrium_carrier`, `allow_imref_split=True`), the
nonlinear Poisson problem is solved (`solve_dc`, relative `START_REL_TOL`), and both carriers are re-opened.
At zero bias one quasi-Fermi level everywhere is the equilibrium, so the closed solution is the full model's:
the carriers follow psi, the built-in step forms where the doping puts it. Contacts: each carrier refers to the
ohmic contact (with a `<contact>_bias` parameter) where its density is largest; circuit-driven contacts are
skipped; contacts at different biases are refused. With a live circuit the closed solve tests the devices only:
at equilibrium the circuit's source current is round-off (MEASURED |dI| 3e-11 A on the lateral Zener with 'hi'
circuit-driven, its relative test random-walking over 0.05 - 0.19 for 100 iterations). The closures are removed
on every exit.

**`devsim_env.umfpack_memory_guard()`.** It wraps `umfpack_loader.umf_control.numeric`. An
`UMFPACK_ERROR_out_of_memory` re-raises with a message that starts with DEVSIM's own "umfpack numeric failed"
and then names the cap, the matrix and the remedies. Every other status raises unchanged. Each successful
factorization's peak is recorded, and `solve_dc` warns (`AdvisoryWarning`, once per device per band 0.5 / 0.75 /
0.9) after a solve that used half the cap or more. It never warns from inside DEVSIM's callback: under the test
suite's `filterwarnings = error` a warning there would abort the factorization. No number changes.

**Harnesses.** `build_2d`'s presolve is the library start (`_equilibrium_start`). `_device_2d` is `build_2d` with
that start and no zero-bias full solve. `_child` no longer retries. The corner's 0.5 nm mesh is back in
`test_q4_q6_references_reproduce_and_the_band_holds_at_every_mesh`, which now also re-derives `CORNER_REF`
(Richardson 1 / 0.5 nm) to 1e-6. `sc_corner`'s Fermi-Dirac path keeps its order (equilibrium, then the term) at the
default 100-step limit instead of 400. The 1-D `build_zener` keeps its frozen-carrier presolve: its gates are pinned
on its exact states (follow-up, section 6).

## 5. Validation

All on the Windows dev box unless stated; DEVSIM 2.11.2, scipy's OpenBLAS.

**The two failing nightly cases, from the new start** (probe through the harnesses as committed):

| Device | Closed solve | Bias ramp (6 steps to 0.9 V) | Peak LU / cap | Current at 0.9 V |
| --- | --- | --- | --- | --- |
| slant, 0.25 nm (151,173 unknowns) | 17 steps | 8 steps each | 0.242 | 12.1773743826654 A/m^2, the earlier trial's to 13 digits |
| corner, 0.5 nm (58,081 nodes) | 19 steps | 8 steps each | 0.470 | 1.7621830395995812e-06 A/m, bitwise `CORNER_I[0.5e-9]` |
| corner, Fermi-Dirac, sc_corner mesh | 19 steps, then 1 full step | | | equilibrium psi sum -3506.3714736876896, as from the old start |

The Fermi-Dirac corner from the new start in WSL Ubuntu (DEVSIM 2.11.2; that install has only the reference
BLAS/LAPACK, so `OPENBLAS_CORETYPE` had no effect there): 19 closed steps, then 1, the same psi sum to every
printed digit.

**Test runs (this branch):**

| Run | Result |
| --- | --- |
| `tests/test_equilibrium_start.py` (new, 8 tests) | 8 passed |
| `solvers-devsim` part 1 file list + `test_devsim_env`, `test_dc_solve_gummel`, `test_ci_solver_coverage`, `test_devsim_smoke` (`-n 2`) | 574 passed, 1 xfailed, 1 failed (`umfpack_memory_band` missing from `__all__`; fixed, the file then passed) |
| `solvers-devsim-2` file list (`-n 2`) | 301 passed, 5 errors (q2 / q3: the 0.25 nm lateral mesh lists no contact elements, below); after the fix those tests + `test_quasi_equilibrium` + the new file: 26 passed |
| `nightly-btbt2d` (`-m slow`, both 2-D nonlocal files) | 10 passed, 1580 s (corner fd_default 642 s, boltzmann 640 s) |
| `nightly-devsim`, `test_devsim_btbt_resolution_2d.py -m slow` | 2 passed: corner 373 s (now with 0.5 nm), slant 341 s |
| `ruff check .` (Windows 0.15.13, WSL 0.17.3) | clean |

**Found on the way: contacts DEVSIM lists no elements for.** The q2 lateral Zener strip (120 x 3 nm) at
h = 0.25 nm: DEVSIM's tensor mesh keeps 2874 of its 2880 triangles, the corner node (0, 0) is not in region `b`,
and no edge runs along either contact line, so `get_element_node_list(contact=...)` is empty (at 0.5 nm: 3 edges
per contact). `setup_quasi_equilibrium_carrier` reads its reference level at those nodes and would have taken the
mean of an empty array, a NaN offset in every closure row; it now refuses with a ValueError, and so does
`solve_equilibrium_start` (gate: `test_closure_refuses_a_contact_devsim_lists_no_elements_for`). That q2 device
now starts from the built-in seed (13 full steps at both h, MEASURED), not from `build_2d`'s start. Other
library users of the same lookup (`noise_analysis._contact_nodes`, `custom_terms._contact_node_set`, the DG
walls) are untouched here.

The remaining `nightly-devsim` files and the full CI ran on GitHub's runners on this branch (workflow_dispatch);
see the PR.

## 6. Not done here

The frozen-carrier presolve recipe was copied into other test and validation harnesses. They are not failing, and
converting them moves pinned Newton counts; that sweep is a separate change.

**Done since (2026-11-30).** The sweep landed as PR #45. One fixture it could not convert, the term-bookkeeping
uniform slab, exposed a third zero-unknown lottery. Its carrier="both" sink draws equal and opposite electron and
hole contact currents (1.1e-5 A/m^2 each), so the circuit's branch current is ~1e-22, and DEVSIM's relative test
on it, |dI| / (|I| + 1e-10) < 1e-13, is decided by round-off. Measured: from the quasi-equilibrium start it cycled
over 1.5e-13 .. 3.9e-13 for all 60 steps; from the seed it passed in 3.

`dc_solve.solve_zero_current_aware` replaces that test for branch currents with
|dI| < rel_tol max(|I| + 1e-10, S), where S is the summed magnitude of the circuit-driven contacts' carrier
currents. Devices and node voltages keep DEVSIM's tests. Without cancellation S is within 2 % of |I| here, so the
test is DEVSIM's. Measured on the same slab:

| Case | DEVSIM's test at 1e-13 | Zero-current-aware |
|---|---|---|
| carrier="both", QE start | 60 steps, not converged | 3 steps, \|dI\| / S = 6e-18 |
| carrier="both", seed start | 3 steps | 3 steps, identical state |
| single-carrier sinks | 2-3 steps, I = 1.107142e-5 | 3 steps, same I |

Two other scales were measured and rejected. The componentwise scale of the contact edge fluxes is
5.9e9 A/m^2 (majority one-way streams), which would accept a current error 50x the single-carrier current. The
backward error of the exported Jacobian's circuit row is unusable: `get_matrix_and_rhs` leaves a KCL residual of
2.07e-7 at a converged state.

Not covered: at a TRUE equilibrium every carrier current is itself round-off (S ~ 0) and the test stays DEVSIM's.
`validation/devsim_noise.solve_zero_current` (circuit test at a fixed 1e-3, device test checked) remains the
remedy there. The slab fixture is back on the quasi-equilibrium start (tests/test_zero_current_aware.py,
tests/test_term_bookkeeping_v2.py).
