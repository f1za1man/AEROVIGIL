"""Step D follow-up: the 2 s window forest (window length override, mission routing)."""

import numpy as np
import pandas as pd

from aerovigil.baselines.build_window_tables_v2 import flight_windows
from aerovigil.stealth import detectors as D
from aerovigil.stealth.short_windows import Routed, mission_of


def base(seconds=20.0, hz=10):
    t = np.arange(0, seconds, 1 / hz)
    n = len(t)
    return pd.DataFrame({"t_s": t, "x": np.sin(t), "attack_label": np.zeros(n),
                         "after_gap": np.zeros(n, bool), "phase": np.zeros(n, int),
                         "spoof_truth": np.zeros(n), "offset_m": np.zeros(n),
                         "seconds_since_onset": np.full(n, np.nan),
                         "mission_type": "random"})  # fmt: skip


def test_window_length_override_leaves_the_default_alone():
    g = base()
    w5, _ = flight_windows(g, ["x"], {})
    w2, _ = flight_windows(g, ["x"], {}, seconds=2.0, step=1.0)
    span5 = (w5["window_end_s"] - w5["window_start_s"]).unique()
    span2 = (w2["window_end_s"] - w2["window_start_s"]).unique()
    assert np.allclose(span5, 5.0) and np.allclose(span2, 2.0)
    assert np.allclose(np.diff(w2["window_start_s"]), 1.0)
    assert len(w2) > len(w5)


class Fixed(D.Detector):
    def __init__(self, times):
        self.times = times

    def alarm_times(self, fl):
        return np.asarray(self.times, float)


def test_each_flight_goes_to_the_forest_that_never_saw_its_mission():
    parts = {"curved": Fixed([1.0]), "random": Fixed([2.0, 3.0]),
             "straight": Fixed([])}  # fmt: skip
    for p, thr in zip(parts.values(), (0.9, 0.8, 0.7)):
        p.threshold = thr
    det = Routed.__new__(Routed)
    det.parts = parts
    fl = D.Flight(base(), None, None)
    assert mission_of(fl) == "random"
    assert det.alarm_times(fl).tolist() == [2.0, 3.0]
