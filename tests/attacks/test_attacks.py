"""Module 04 tests: the attack profiles and the sampler, which the v2 generator uses.

The v2 injector itself is tested in tests/attacks_v2/test_inject_v2.py.
"""

import numpy as np
import pytest

from aerovigil.attacks.profiles import ATTACK_TYPES, offset_profile
from aerovigil.attacks.sampler import sample_attack

TIMING = {
    "min_start_s": 10.0,
    "min_duration_s": 10.0,
    "start_fraction_range": [0.2, 0.6],
    "duration_s_range": [20.0, 90.0],
}
TYPES_CFG = {
    "abrupt_jump": {"magnitude_m_range": [20.0, 500.0]},
    "constant_offset": {
        "magnitude_m_range": [5.0, 100.0],
        "ramp_seconds_range": [1.0, 5.0],
    },
    "linear_drift": {"drift_rate_mps_range": [0.05, 5.0]},
    "exponential_ramp": {
        "initial_rate_mps_range": [0.05, 1.0],
        "time_constant_s_range": [15.0, 60.0],
        "max_offset_m": 500.0,
    },
    "low_amplitude_wander": {
        "amplitude_m_range": [1.0, 10.0],
        "period_s_range": [8.0, 60.0],
    },
}
LINEAR = {"direction_deg": 90.0, "drift_rate_mps": 2.0}


def test_all_profiles_start_at_zero_offset():
    params = {
        "constant_offset": {"direction_deg": 10, "magnitude_m": 30, "ramp_seconds": 2},
        "linear_drift": LINEAR,
        "exponential_ramp": {
            "direction_deg": 10,
            "initial_rate_mps": 0.5,
            "time_constant_s": 20,
            "max_offset_m": 500,
        },
        "low_amplitude_wander": {
            "amplitude_m": 5,
            "periods_s": [10, 20, 40],
            "phases_north": [1, 2, 3],
            "phases_east": [4, 5, 6],
        },
    }
    for typ in (
        "constant_offset",
        "linear_drift",
        "exponential_ramp",
        "low_amplitude_wander",
    ):
        n, e, _, _ = offset_profile(typ, np.array([0.0]), params[typ])
        assert abs(n[0]) < 1e-9 and abs(e[0]) < 1e-9


def test_linear_drift_matches_formula_and_direction():
    tau = np.array([0.0, 10.0, 25.0])
    n, e, dn, de = offset_profile("linear_drift", tau, LINEAR)  # due east
    assert np.allclose(e, 2.0 * tau) and np.allclose(n, 0, atol=1e-9)
    assert np.allclose(de, 2.0) and np.allclose(dn, 0, atol=1e-9)


def test_exponential_ramp_is_capped():
    p = {
        "direction_deg": 0,
        "initial_rate_mps": 1.0,
        "time_constant_s": 15.0,
        "max_offset_m": 100.0,
    }
    n, _, dn, _ = offset_profile("exponential_ramp", np.array([0.0, 200.0]), p)
    assert n[1] == pytest.approx(100.0) and dn[1] == 0.0


# ------------------------------ sampler ------------------------------------
@pytest.fixture
def scfg():
    return {
        "random_seed": 42,
        "probability_consistent_velocity": 0.5,
        "timing": TIMING,
        "attack_types": TYPES_CFG,
        "sweep": {"start_fraction": 0.25, "velocity_mode": "consistent"},
    }


def test_sampler_is_deterministic_and_order_independent(scfg):
    a = sample_attack(scfg, "F1", 100.0, "main", "linear_drift", 0)
    sample_attack(
        scfg, "F2", 100.0, "main", "abrupt_jump", 0
    )  # unrelated call in between
    b = sample_attack(scfg, "F1", 100.0, "main", "linear_drift", 0)
    assert a == b
    assert a != sample_attack(scfg, "F3", 100.0, "main", "linear_drift", 0)


@pytest.mark.parametrize("typ", ATTACK_TYPES)
def test_sampled_timing_and_parameters_stay_in_bounds(scfg, typ):
    for k in range(40):
        s = sample_attack(scfg, f"F{k}", 28.5 + 5 * k, "main", typ, 0)
        assert s["start_s"] >= TIMING["min_start_s"]
        assert s["duration_s"] >= TIMING["min_duration_s"] - 1e-9
        assert s["start_s"] + s["duration_s"] <= 28.5 + 5 * k + 1e-9


def test_too_short_flight_is_skipped(scfg):
    assert sample_attack(scfg, "F", 15.0, "main", "linear_drift", 0) is None


def test_sweep_uses_the_requested_rate_and_runs_to_flight_end(scfg):
    s = sample_attack(scfg, "F", 100.0, "sweep", "linear_drift", 0, rate=0.5)
    assert s["params"]["drift_rate_mps"] == 0.5 and s["velocity_mode"] == "consistent"
    assert s["start_s"] + s["duration_s"] == pytest.approx(100.0)
