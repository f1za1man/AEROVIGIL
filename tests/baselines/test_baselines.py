"""Module 05 tests: window statistics and labels, models and metrics (shared by v2).

The v2 protocols are tested in tests/baselines_v2 and tests/evaluation/test_no_leakage.py.
"""

import numpy as np
import pytest

from aerovigil.baselines.models import (
    build_model,
    evaluate,
    fit_model,
    grid,
    score_model,
    tpr_at_fpr,
)
from aerovigil.baselines.windows import (
    STATS,
    label_window,
    stat_names,
    summarise_flight,
    window_bounds,
)


def flight(n=2500, hz=250.0, k=3):
    t = np.arange(n) / hz
    x = np.column_stack([np.sin(t * (i + 1)) + i for i in range(k)])
    return t, x


# ------------------------------ windows ------------------------------------
def test_window_bounds_count_and_grid():
    t = np.arange(0, 20.0, 0.004)  # 20 s at 250 Hz
    starts, a, b = window_bounds(t, 5.0, 2.5)
    assert np.allclose(np.diff(starts), 2.5)
    assert len(starts) == 6  # 0 ... 12.5 s; 15 s would not fit
    assert (b - a == 1250).all()


def test_flight_shorter_than_one_window_gives_no_windows():
    t, x = flight(n=500)  # 2 s
    stats, meta, _ = summarise_flight(
        x, t, np.zeros(500), np.zeros(500, bool), 5.0, 2.5
    )
    assert len(meta) == 0 and stats.shape[0] == 0


def test_statistics_are_correct():
    t, x = flight()
    stats, meta, _ = summarise_flight(
        x, t, np.zeros(len(t)), np.zeros(len(t), bool), 5.0, 2.5
    )
    first = stats[0].reshape(x.shape[1], len(STATS))
    rows = (t >= 0) & (t < 5.0)
    xs = x[rows]
    assert np.allclose(first[:, 0], xs.mean(axis=0))
    assert np.allclose(first[:, 1], xs.std(axis=0))
    assert np.allclose(first[:, 2], xs.min(axis=0)) and np.allclose(
        first[:, 3], xs.max(axis=0)
    )
    assert np.allclose(first[:, 4], xs[-1])
    assert np.allclose(first[:, 5], (xs[-1] - xs[0]) / (t[rows][-1] - t[rows][0]))
    assert len(stat_names(["a", "b", "c"])) == 3 * len(STATS)


def test_window_spanning_a_log_gap_is_dropped():
    t, x = flight()
    gap = np.zeros(len(t), bool)
    gap[1200] = True  # first sample after a small gap
    t = t.copy()
    t[1200:] += 0.5
    _, meta, dropped = summarise_flight(x, t, np.zeros(len(t)), gap, 5.0, 2.5)
    for m in meta:  # no kept window contains the gap row
        i0 = np.searchsorted(t, m["window_start_s"])
        i1 = i0 + m["n_rows"]
        assert not gap[i0 + 1 : i1].any()
    assert dropped["spans_gap"] + dropped["short_span"] >= 1


def test_window_with_too_many_nans_is_dropped():
    t, x = flight()
    x[:, 1] = np.nan  # a feature that is never valid
    _, meta, dropped = summarise_flight(
        x, t, np.zeros(len(t)), np.zeros(len(t), bool), 5.0, 2.5
    )
    assert len(meta) == 0 and dropped["too_many_nan"] > 0


def test_attack_fraction_per_window():
    t, x = flight()
    y = (t >= 2.5).astype(float)  # attack from 2.5 s on
    _, meta, _ = summarise_flight(x, t, y, np.zeros(len(t), bool), 5.0, 2.5)
    assert meta[0]["attack_fraction"] == pytest.approx(0.5, abs=0.01)
    assert meta[1]["attack_fraction"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "fraction,expected",
    [
        (0.0, (0, False)),
        (0.02, (-1, True)),
        (0.49, (-1, True)),
        (0.5, (1, False)),
        (1.0, (1, False)),
    ],
)
def test_label_rule(fraction, expected):
    assert label_window(fraction, 0.5) == expected


# ------------------------------- metrics ------------------------------------
def test_tpr_at_fpr_perfect_and_random_scores():
    y = np.array([0] * 100 + [1] * 100)
    assert tpr_at_fpr(y, np.r_[np.zeros(100), np.ones(100)], 0.01) == 1.0
    assert tpr_at_fpr(y, np.arange(200) % 7, 0.01) < 0.5


def test_evaluate_returns_none_for_single_class_and_correct_values():
    assert evaluate([1, 1, 1], [0.9, 0.8, 0.7], 0.5) is None
    m = evaluate([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["roc_auc"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    "name,params",
    [
        ("logistic_regression", {"C": 1.0}),
        ("naive_bayes", {"var_smoothing": 1e-9}),
        ("knn", {"n_neighbors": 5}),
        ("decision_tree", {"max_depth": 4, "min_samples_leaf": 1}),
        ("random_forest", {"n_estimators": 20, "max_depth": 4, "min_samples_leaf": 1}),
        (
            "isolation_forest",
            {"n_estimators": 20, "max_samples": 5000, "max_features": 1.0},
        ),
    ],
)
def test_every_model_fits_and_scores_with_nans_present(name, params):
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(200)].astype(int)
    x = rng.normal(y[:, None] * 2.0, 1.0, size=(400, 6))
    x[rng.random(x.shape) < 0.02] = np.nan  # the imputer must cope
    pipe = fit_model(name, build_model(name, params, 0), x, y)
    s = score_model(name, pipe, x)
    assert s.shape == (400,) and np.isfinite(s).all()
    assert evaluate(y, s, 0.5)["roc_auc"] > 0.9


def test_grid_expands_all_combinations():
    assert len(grid({"a": [1, 2], "b": [None, 3, 4]})) == 6
