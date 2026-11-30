"""The quasi-equilibrium start (dc_solve.solve_equilibrium_start) and the UMFPACK 5.1 memory-cap guard
(devsim_env.umfpack_memory_guard) -- 2026-11-29, docs/audit/2026-11-29-nightly-equilibrium-start.md.

Both came out of the nightly's intermittent failures 2026-11-17 .. 11-29 ("DC solve did not converge" on the 2-D
corner diode's Fermi-Dirac equilibrium; "umfpack numeric failed" on the 0.25 nm slant reference): a frozen-carrier
Poisson pre-solve gave the coupled Newton a Laplace start, and the Newton wandered -- past its iteration limit, or
through iterates whose LU fill passed the hard 2 GiB cap of devsim's 32-bit UMFPACK 5.1. On 2b6b1a18 (before) every
gate here fails: neither function exists."""
import os
import sys

import numpy as np
import pytest

ds = pytest.importorskip("devsim")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ISO = "DEVSIM devices are process-global: one fresh interpreter per test"


def _corner(dev, h, fd=True):
    """sc_corner's device (an n+ quadrant in a p+ square, 5e24 m^-3; 'lo' along y = 0 on p, 'hi' on the n
    quadrant's top edge), graded mesh h at the junction lines, NOT yet solved (the seed)."""
    import _btbt_nonlocal_child as C
    L, c = C.CORNER_L, C.CORNER_C
    xl = [(0.0, 2e-9), (c, h), (L, 2e-9)]
    dop = "ifelse((x > {c}) && (y > {c}), {n}, {mn})".format(c=c, n=C.ZN, mn=-C.ZN)
    contacts = [("lo", 0.0, L, 0.0, 0.0), ("hi", c + 20e-9, L, L, L)]
    return C.build_2d(dev, xl, xl, dop, n_i=C.ZNI, tau=1e-3, contacts=contacts, fd=fd, presolve=False)


def _lateral(dev, circuit=False):
    import _btbt_nonlocal_child as C
    dop = "ifelse(x < {}, {}, {})".format(C.ZXJ, -C.ZN, C.ZN)
    return C.build_2d(dev, C.ZENER2D_X, C.ZENER2D_Y, dop, n_i=C.ZNI, tau=1e-3, circuit=circuit, presolve=False)


def _full_solve(it=100):
    import _btbt_nonlocal_child as C
    with C._quiet():
        info = ds.solve(type="dc", absolute_error=1e12, relative_error=1e-10, maximum_iterations=it, info=True)
    return info


def _get(dev, name):
    return np.asarray(ds.get_node_model_values(device=dev, region="b", name=name))


@pytest.mark.devsim_isolated(ISO)
def test_start_is_the_equilibrium_the_full_model_converges_to():
    """The corner diode with the Fermi-Dirac transport at h = 1 nm (the nightly's failing case is the same device at
    0.5 nm). After the start the FULL model meets relative 1e-10 within 2 Newton steps (MEASURED 1 at 0.5 nm), and
    its equilibrium equals the one the full model reaches from the built-in seed alone (an independent route: no
    closure; MEASURED 17 steps at 0.5 nm) to <= 1e-12 of max |psi| and 1e-9 relative in both densities (two
    Newton solutions at relative 1e-10). The references are majority-side: electrons on 'hi' (n), holes on 'lo'."""
    from dynameta.carriers import dc_solve as DC
    from dynameta.carriers import physics_bipolar_dd as BP
    import _btbt_nonlocal_child as C
    _corner("qs", 1e-9)
    with C._quiet():
        ref = DC.solve_equilibrium_start("qs", "b")
    assert ref == {"b:electrons": "hi", "b:holes": "lo"}
    assert BP.quasi_equilibrium_carriers("qs", "b") == ()
    info = _full_solve()
    assert info["converged"] and len(info["iterations"]) <= 2, len(info["iterations"])
    got = {v: _get("qs", v) for v in ("Potential", "Electrons", "Holes")}
    ds.delete_device(device="qs")
    _corner("sd", 1e-9)
    info = _full_solve()
    assert info["converged"], "the seed route must converge on this small mesh"
    for v in ("Electrons", "Holes"):
        assert np.max(np.abs(got[v] / _get("sd", v) - 1.0)) <= 1e-9, v
    psi = _get("sd", "Potential")
    assert np.max(np.abs(got["Potential"] - psi)) <= 1e-12 * np.max(np.abs(psi))


@pytest.mark.devsim_isolated(ISO)
def test_start_refuses_a_biased_device_and_leaves_no_closure():
    """A ZERO-BIAS start: contacts at different biases are refused before anything is closed."""
    from dynameta.carriers import dc_solve as DC
    from dynameta.carriers import physics_bipolar_dd as BP
    _lateral("qb")
    ds.set_parameter(device="qb", name="lo_bias", value=-0.1)
    with pytest.raises(ValueError, match="not at equilibrium.*hi_bias=0, lo_bias=-0.1"):
        DC.solve_equilibrium_start("qb", "b")
    assert BP.quasi_equilibrium_carriers("qb", "b") == ()


@pytest.mark.devsim_isolated(ISO)
def test_start_reopens_both_carriers_when_its_solve_fails():
    """The closures are removed on every exit: a closed solve that cannot converge (max_iter = 1 from the seed)
    re-raises solve_dc's failure, and the device then holds its own continuity equations again -- the full
    model still converges from where it stands."""
    from dynameta.carriers import dc_solve as DC
    from dynameta.carriers import physics_bipolar_dd as BP
    import _btbt_nonlocal_child as C
    _lateral("qf")
    with pytest.raises(ds.error, match="Convergence failure"), C._quiet():
        DC.solve_equilibrium_start("qf", "b", max_iter=1)
    assert BP.quasi_equilibrium_carriers("qf", "b") == ()
    assert _full_solve()["converged"]


@pytest.mark.devsim_isolated(ISO)
def test_start_skips_a_circuit_driven_contact_and_ignores_the_zero_circuit_current():
    """A circuit-driven contact has no bias parameter and cannot be the quasi-Fermi reference: both carriers are
    referred to the remaining ohmic contact ('lo'). The circuit's source current at equilibrium is a ~0 unknown
    whose relative test round-off decides (dc_solve._solve_devices_only comment: 0.05-0.19 for 100 iterations), so
    the closed solve tests the devices only. The started state equals the equilibrium of the same device WITHOUT
    the circuit (start + full solve at relative 1e-10) to the closed solve's own tolerance: <= 1e-6 of max |psi|
    and 1e-5 relative in the densities (rel_tol 1e-3, quadratic: the last accepted update bounds the error far
    more tightly; MEASURED below 1e-12)."""
    from dynameta.carriers import dc_solve as DC
    import _btbt_nonlocal_child as C
    _lateral("qp")
    with C._quiet():
        assert DC.solve_equilibrium_start("qp", "b") == {"b:electrons": "hi", "b:holes": "lo"}
    assert _full_solve()["converged"]
    want = {v: _get("qp", v) for v in ("Potential", "Electrons", "Holes")}
    ds.delete_device(device="qp")
    _lateral("qc", circuit=True)
    with C._quiet():
        ref = DC.solve_equilibrium_start("qc", "b")
    assert ref == {"b:electrons": "lo", "b:holes": "lo"}
    psi = _get("qc", "Potential")
    assert np.max(np.abs(psi - want["Potential"])) <= 1e-6 * np.max(np.abs(want["Potential"]))
    for v in ("Electrons", "Holes"):
        assert np.max(np.abs(_get("qc", v) / want[v] - 1.0)) <= 1e-5, v


@pytest.mark.devsim_isolated(ISO)
def test_closure_refuses_a_contact_devsim_lists_no_elements_for():
    """The quasi-equilibrium closure READS its reference level at the contact nodes. On the lateral Zener strip of
    tests/test_devsim_btbt_resolution_2d.py at h = 0.25 nm DEVSIM's tensor mesh keeps 2874 of 2880 triangles and
    no edge along either contact line, so get_element_node_list(contact=...) is empty. Before 2026-11-29 the
    closure then took the mean of an empty array (a NaN offset in every row); it now refuses, and so does the
    start, before anything is closed."""
    from dynameta.carriers import dc_solve as DC
    from dynameta.carriers import physics_bipolar_dd as BP
    import _btbt_nonlocal_child as C
    h = 0.25e-9
    xl = [(k * h, h) for k in range(int(round(120e-9 / h)) + 1)]
    C.build_2d("qd", xl, [(0.0, 1e-9), (3e-9, 1e-9)], "ifelse(x < 6e-08, {}, {})".format(-C.ZN, C.ZN), n_i=C.ZNI,
               tau=1e-3, presolve=False)
    assert len(ds.get_element_node_list(device="qd", region="b", contact="lo")) == 0      # the premise
    with pytest.raises(ValueError, match="lists no contact elements for contact 'hi'"):
        BP.setup_quasi_equilibrium_carrier("qd", "b", "electrons", contact="hi", allow_imref_split=True)
    with pytest.raises(ValueError, match="lists no contact elements"):
        DC.solve_equilibrium_start("qd", "b")
    assert BP.quasi_equilibrium_carriers("qd", "b") == ()


# ---- the UMFPACK 5.1 memory-cap guard ---------------------------------------------------------------------


class _Ctl:
    def __init__(self, status, peak_units=0.0):
        self.status = status
        self.Info = [0.0] * 90
        self.Info[46] = peak_units


class _Mat:
    n = 3
    AP = [0, 2, 4, 7]


def _fresh_rec():
    return {"installed": True, "reason": "", "numeric": 0, "peak_fraction": 0.0, "peak_n": 0, "window_peak": 0.0,
            "out_of_memory": 0}


def test_guard_names_the_cap_on_out_of_memory_and_passes_every_other_failure():
    """UMFPACK_ERROR_out_of_memory (-1) re-raises naming the cap, the matrix and the remedies, keeping devsim's own
    "umfpack numeric failed" first (so existing matchers still match); any other status (the singular-matrix
    warning, +1) raises devsim's own error unchanged; success records the peak against the cap."""
    from dynameta.carriers import devsim_env as E
    rec = _fresh_rec()

    def fails(self, matrix, Symbolic):
        raise RuntimeError("umfpack numeric failed")

    wrapped = E._wrap_umfpack_numeric(fails, rec)
    with pytest.raises(RuntimeError) as e:
        wrapped(_Ctl(-1), _Mat(), None)
    msg = str(e.value)
    assert msg.startswith("umfpack numeric failed: UMFPACK_ERROR_out_of_memory factorizing the 3 x 3 Jacobian "
                          "(7 nonzeros)")
    assert "2 GiB HOWEVER MUCH RAM" in msg and "solve_equilibrium_start" in msg
    assert rec["out_of_memory"] == 1
    with pytest.raises(RuntimeError) as e:
        wrapped(_Ctl(1), _Mat(), None)
    assert str(e.value) == "umfpack numeric failed" and rec["out_of_memory"] == 1

    def works(self, matrix, Symbolic):
        return "numeric-object"

    ok = E._wrap_umfpack_numeric(works, rec)
    assert ok(_Ctl(0, 0.3 * E.UMFPACK_MEMORY_CAP_UNITS), _Mat(), None) == "numeric-object"
    assert rec["numeric"] == 1 and rec["peak_n"] == 3
    assert rec["peak_fraction"] == pytest.approx(0.3, rel=1e-15) and rec["window_peak"] == rec["peak_fraction"]


@pytest.mark.devsim_isolated(ISO)
def test_guard_is_installed_and_records_real_factorizations():
    """With devsim's UMFPACK shim as the direct solver the guard wraps its numeric step (import_devsim installs it)
    and a real solve's factorizations land in the record, far below the cap on a small device."""
    from dynameta.carriers import devsim_env as E
    import _btbt_nonlocal_child as C
    if ds.get_parameter(name="info").get("direct_solver") != "custom":
        pytest.skip("devsim is not using its UMFPACK 5.1 shim here")
    rec = E.umfpack_memory_guard()
    assert rec["installed"], rec["reason"]
    n0 = rec["numeric"]
    _lateral("qg")
    with C._quiet():
        from dynameta.carriers import dc_solve as DC
        DC.solve_equilibrium_start("qg", "b")
    assert rec["numeric"] > n0
    assert 0.0 < rec["window_peak"] <= rec["peak_fraction"] < 0.01


def test_solve_dc_advisory_fires_once_per_device_and_band():
    """solve_dc's advisory (read from the guard's window after a successful solve): nothing below 0.5 of the cap,
    one AdvisoryWarning per device per band (0.5 / 0.75 / 0.9), never twice for the same band."""
    import warnings
    from dynameta.carriers import dc_solve as DC
    from dynameta.carriers import devsim_env as E
    from dynameta.warning_types import AdvisoryWarning
    rec = E.umfpack_memory_guard()
    saved = dict(rec)
    try:
        for frac, expect in ((0.49, False), (0.52, True), (0.6, False), (0.8, True), (0.95, True), (0.97, False)):
            rec["window_peak"] = frac
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                DC._memory_advisory("adv_probe_dev")
            hits = [x for x in w if issubclass(x.category, AdvisoryWarning)]
            assert len(hits) == int(expect), (frac, [str(x.message) for x in w])
            if expect:
                assert "{:.2f} of the hard 2 GiB".format(frac) in str(hits[0].message)
    finally:
        rec.update(saved)
        DC._MEMORY_WARNED.difference_update({k for k in DC._MEMORY_WARNED if k[0] == "adv_probe_dev"})
