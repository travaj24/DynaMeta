"""Gates for dc_solve.solve_zero_current_aware: a circuit relative test that survives a zero terminal current
(dc_solve comment block "a circuit relative test that survives a zero terminal current", 2026-11-30).

DEVSIM tests a branch current like any unknown, |dI| / (|I| + 1e-10) < relative_error. When the terminal current
is the difference of equal and opposite carrier currents it is ~0, and |dI| -- the round-off of that difference --
decides the exit by its last bits. The new test is |dI| < rel_tol max(|I| + 1e-10, S), S = sum |I_c| over the
carrier contact currents.

GATES
  (1) the rule (pure): a cancelling current passes against S and fails DEVSIM's rule (S absent); a non-cancelling
      current is held to exactly rel_tol max(|I| + 1e-10, S); a node VOLTAGE ignores S.
  (2) the cancelling case: the term-bookkeeping p slab with a constant sink on BOTH carriers, started from the
      quasi-equilibrium start (MEASURED 2026-11-30: DEVSIM's own test at 1e-13 cycled for all 60 steps there),
      converges in <= 5 Newton steps; S is re-read from DEVSIM's contact currents (oracle: their magnitudes, summed
      here); the accepted update meets |dI| < 1e-13 S; the state equals the seed-start solution's.
  (3) no cancellation: the single-carrier sink's current is the one DEVSIM's own solve gives (same Newton, same
      state: MEASURED identical to every printed digit), and S / |I| <= 1.05 there -- the test is DEVSIM's.
  (4) a test that cannot be met (rel_tol 1e-30) raises "Convergence failure!" naming the solver.
OLD CODE: dc_solve has no solve_zero_current_aware / circuit_unknown_converged (AttributeError on every gate).
"""
import numpy as np
import pytest

pytest.importorskip("devsim")
V = pytest.importorskip("validation.devsim_noise")
from dynameta.carriers import dc_solve as DC                 # noqa: E402
from dynameta.carriers import physics_bipolar_dd as BP       # noqa: E402

ds = V.ds
L, H = 1e-6, 1e-8
NI, TAU, DOP = 1e16, 1e3, -1e22
EQS = ("ElectronContinuityEquation", "HoleContinuityEquation")


@pytest.fixture(autouse=True)
def _clean():
    V.fresh()
    V.set_bias._v = {}
    yield
    V.fresh()


def _sink_slab(carrier, *, presolve=True):
    """The term-bookkeeping p slab (tests/test_term_bookkeeping_v2.py) with a constant sink G0 on `carrier`
    ("both" / "electron"), sized to deplete the minority centre to half: G0 = 8 D (c_c / 2) / L^2."""
    dev = "zc"
    V.bipolar_1d(dev, [(0.0, H, "lo"), (L, H, "hi")], "%.6e" % DOP, n_i=NI, tau=TAU, ae=1e8, presolve=presolve)
    mu = float(ds.get_parameter(device=dev, region="bulk", name="mu_n"))
    vt = float(ds.get_parameter(device=dev, region="bulk", name="V_t"))
    mino = NI * NI / abs(DOP)
    ds.set_parameter(device=dev, region="bulk", name="G0", value=8.0 * mu * vt * 0.5 * mino / L ** 2)
    BP.add_recombination_term(dev, "bulk", "sink", "G0", pair="G0", carrier=carrier)
    return dev


def _state(dev):
    return {v: np.asarray(ds.get_node_model_values(device=dev, region="bulk", name=v), dtype=float)
            for v in ("Potential", "Electrons", "Holes")}


def _carrier_currents(dev):
    return [float(ds.get_contact_current(device=dev, contact="hi", equation=e)) for e in EQS]


def test_rule_cancelling_current_against_the_carrier_sum_and_never_looser_otherwise():
    """GATE (1), the rule, with the MEASURED magnitudes of gate (2) (I ~1e-22, |dI| 1.3e-22, S 2.2e-5)."""
    rule = DC.circuit_unknown_converged
    assert rule("V1.I", 1e-22, 1.3e-22, 1e-13, 2.2e-5)                  # 6e-18 of S
    assert not rule("V1.I", 1e-22, 1.3e-22, 1e-13, None)               # DEVSIM's: 1.3e-12 of 1e-10
    assert not rule("V1.I", 1e-22, 1.3e-22, 1e-13, 0.0)
    # no cancellation (S ~ |I|): the bound is rel_tol max(|I| + 1e-10, S), on both sides of it
    I, S = 1.107e-5, 1.129e-5
    assert rule("V1.I", I, 0.99e-13 * S, 1e-13, S)
    assert not rule("V1.I", I, 1.01e-13 * S, 1e-13, S)
    assert not rule("V1.I", I, 1.01e-13 * (I + 1e-10), 1e-13, 0.5 * I)  # a smaller S never loosens DEVSIM's
    # a node voltage keeps DEVSIM's test whatever S is
    assert not rule("vhi", 0.0, 2e-23, 1e-13, 1e10)                  # 2e-13 of DEVSIM's 1e-10
    assert rule("vhi", 0.0, 0.0, 1e-13, None)


@pytest.mark.devsim_isolated
def test_cancelling_carrier_currents_converge_from_the_equilibrium_start():
    """GATE (2)."""
    dev = _sink_slab("both")
    with V.quiet():
        r = DC.solve_zero_current_aware(abs_tol=1e8, rel_tol=1e-13, max_iter=60)
    assert r["iterations"] <= 5, r
    S_oracle = sum(abs(c) for c in _carrier_currents(dev))
    assert r["current_scale"] == pytest.approx(S_oracle, rel=1e-12)
    I, dI = r["circuit"]["V1.I"]
    assert abs(dI) < 1e-13 * r["current_scale"], r
    assert abs(I) < 1e-13 * r["current_scale"], r                      # the terminal current IS ~0
    assert r["device_relative_error"] < 1e-13
    got = _state(dev)
    V.fresh()
    V.set_bias._v = {}
    dev = _sink_slab("both", presolve=False)
    with V.quiet():
        DC.solve_zero_current_aware(abs_tol=1e8, rel_tol=1e-13, max_iter=60)
    ref = _state(dev)
    for v in got:
        assert np.max(np.abs(got[v] - ref[v]) / (np.abs(ref[v]) + 1e-30)) < 1e-12, v


@pytest.mark.devsim_isolated
def test_single_carrier_current_is_devsims_own():
    """GATE (3)."""
    dev = _sink_slab("electron")
    with V.quiet():
        r = DC.solve_zero_current_aware(abs_tol=1e8, rel_tol=1e-13, max_iter=60)
    I_new = r["circuit"]["V1.I"][0]
    assert abs(I_new) > 1e-6                                          # a real terminal current
    assert r["current_scale"] / abs(I_new) <= 1.05, r
    V.fresh()
    V.set_bias._v = {}
    _sink_slab("electron")
    with V.quiet():
        ds.solve(type="dc", solver_type="direct", absolute_error=1e8, relative_error=1e-13, maximum_iterations=60)
    I_ref = float(ds.get_circuit_node_value(node="V1.I"))
    assert abs(I_new - I_ref) <= 1e-13 * abs(I_ref), (I_new, I_ref)


@pytest.mark.devsim_isolated
def test_an_unmeetable_test_raises_naming_the_solver():
    """GATE (4)."""
    _sink_slab("both")
    with V.quiet(), pytest.raises(ds.error, match="solve_zero_current_aware"):
        DC.solve_zero_current_aware(abs_tol=1e8, rel_tol=1e-30, max_iter=6)
