r"""Every headline number of the project, read from the file it comes from.

One place defines each number (what it is, how it is read, how it is printed and which
file it comes from). It is used twice:

    reports/RESULTS.md      written from it (one table per plan module), and
    evaluation/audit.py     which checks that README.md, docs/MODEL_CARD.md and the
                            figure captions print exactly these values

Usage:
    python src\aerovigil\evaluation\results.py        write reports/RESULTS.md
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / "reports" / "tables"
PROC = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "reports" / "RESULTS.md"

MODULES = {
    "M2": "Data",
    "M4": "Synthetic attacks",
    "M5": "Classical baselines",
    "M6": "Kalman filter, chi-square test and CUSUM",
    "M7": "LSTM autoencoder and supervised LSTM",
    "M8": "Adaptive attacker, Stealth Frontier and hardening",
    "R09": "Consistency detector (repo Module 09)",
    "R10": "Fused detector and threat model (repo Module 10)",
    "M9": "Evaluation framework (all detectors, one protocol)",
    "M10": "Explanations",
    "M11": "Edge benchmark",
    "M12": "Fallback after an alarm",
}


@lru_cache(maxsize=None)
def table(name):
    path = Path(name)
    if not path.is_absolute():
        path = TABLES / name
    return pd.read_csv(path)


def cell(name, col, **where):
    d = table(name)
    for k, v in where.items():
        d = d[d[k] == v]
    if len(d) != 1:
        raise KeyError(f"{name} {where}: {len(d)} rows")
    return float(d[col].iloc[0])


def c_all(protocol, detector, col):
    return cell("C_all_detectors.csv", col, protocol=protocol, detector=detector)


def pct(x):
    return f"{100 * x:.0f}%"


def f0(x):
    return f"{x:.0f}"


def f1(x):
    return f"{x:.1f}"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def thousands(x):
    return f"{x:,.0f}"


# key -> (module, what, function, printer, source file)
HEADLINES = {}


def number(key, module, what, source, printer=f1):
    def wrap(fn):
        HEADLINES[key] = (module, what, fn, printer, source)
        return fn

    return wrap


def value(key):
    return HEADLINES[key][2]()


def text(key):
    return HEADLINES[key][3](value(key))


# ------------------------------------------------------------------------- data --
BASE_REPORT = INTERIM / "module03_v2" / "base_report.csv"
MANIFEST = INTERIM / "module04_v2" / "attack_manifest_v2.csv"
SRC_REPORT = "data/interim/module03_v2/base_report.csv"
SRC_MAN = "data/interim/module04_v2/attack_manifest_v2.csv"

number("flights", "M2", "Flights in the dataset", SRC_REPORT, f0)(
    lambda: len(table(BASE_REPORT))
)
number("attacked", "M2", "Attacked flights", SRC_REPORT, f0)(
    lambda: table(BASE_REPORT)["attacked"].sum()
)
number("normal", "M2", "Normal flights", SRC_REPORT, f0)(
    lambda: (table(BASE_REPORT)["attacked"] == 0).sum()
)
number("rows_per_s", "M2", "Mean logging rate (rows per second, all flights)",
       SRC_REPORT, f0)(lambda: table(BASE_REPORT)["rows"].sum()
                       / table(BASE_REPORT)["duration_s"].sum())  # fmt: skip
for _m, _s in (("straight", 40), ("random", 110), ("curved", 230)):
    number(f"dur_{_m}", "M2", f"Median flight length, {_m} mission (s)", SRC_REPORT, f0)(
        lambda m=_m: table(BASE_REPORT).loc[table(BASE_REPORT)["mission"] == m,
                                            "duration_s"].median())  # fmt: skip
number("plateau_min", "M2", "Real attacks: smallest plateau offset (m)", SRC_REPORT)(
    lambda: table(BASE_REPORT)
    .loc[table(BASE_REPORT)["attacked"] == 1, "plateau_m"]
    .min()
)
number("plateau_max", "M2", "Real attacks: largest plateau offset (m)", SRC_REPORT)(
    lambda: table(BASE_REPORT)
    .loc[table(BASE_REPORT)["attacked"] == 1, "plateau_m"]
    .max()
)

# ---------------------------------------------------------------------- attacks --


def _main():
    m = table(MANIFEST)
    return m[m["attack_set"] == "main"]


number(
    "syn_main", "M4", "Synthetic attacks (5 families x 2 velocity modes)", SRC_MAN, f0
)(lambda: len(_main()))
number(
    "syn_sweep", "M4", "Drift-sweep attacks (21 test flights x 7 speeds)", SRC_MAN, f0
)(lambda: (table(MANIFEST)["attack_set"] == "sweep").sum())
number("small_po", "M4", "Position-only synthetic attacks that stay under 2 m", SRC_MAN, f0)(
    lambda: ((_main()["velocity_mode"] == "position_only")
             & (_main()["peak_offset_m"] < 2)).sum())  # fmt: skip
number("small_cv", "M4", "Velocity-consistent synthetic attacks that stay under 2 m",
       SRC_MAN, f0)(lambda: ((_main()["velocity_mode"] == "consistent")
                             & (_main()["peak_offset_m"] < 2)).sum())  # fmt: skip
number("small_all", "M4", "Synthetic attacks that stay under 2 m", SRC_MAN, f0)(
    lambda: (_main()["peak_offset_m"] < 2).sum()
)
number("capped", "M4", "Exponential ramps that reach the 500 m cap", SRC_MAN, f0)(
    lambda: ((_main()["attack_type"] == "exponential_ramp")
             & (_main()["peak_offset_m"] >= 499)).sum())  # fmt: skip

# ------------------------------------------------- every detector (Step C table) --
DET = {"kalman": "Kalman chi-square", "velocity": "Velocity check", "fused": "Fused",
       "cusum": "CUSUM", "consistency": "Consistency", "random_forest": "Random forest",
       "lstm_ae": "LSTM autoencoder", "lstm_supervised": "Supervised LSTM",
       "logistic_regression": "Logistic regression"}  # fmt: skip
C = "reports/tables/C_all_detectors.csv"
for _d, _name in DET.items():
    _mod = ("M6" if _d in ("kalman", "cusum") else "R09" if _d == "consistency"
            else "R10" if _d in ("velocity", "fused") else
            "M7" if _d.startswith("lstm") else "M5")  # fmt: skip
    number(f"{_d}.real", _mod, f"{_name}: real attacks caught (seen)", C, pct)(
        lambda d=_d: c_all("seen", d, "real_detected")
    )
    number(f"{_d}.delay", _mod, f"{_name}: median time to alarm, real attacks (s)", C)(
        lambda d=_d: c_all("seen", d, "real_delay_s")
    )
    number(
        f"{_d}.cons",
        _mod,
        f"{_name}: velocity-consistent synthetic caught (seen)",
        C,
        pct,
    )(lambda d=_d: c_all("seen", d, "consistent_detected"))
    number(f"{_d}.fa_seen", _mod, f"{_name}: false alarms per hour, seen (0.75 h)", C)(
        lambda d=_d: c_all("seen", d, "fa_per_hour")
    )
    number(
        f"{_d}.fa_unseen", _mod, f"{_name}: false alarms per hour, unseen mission", C
    )(lambda d=_d: c_all("unseen missions", d, "fa_per_hour"))
    number(
        f"{_d}.fa_cv",
        _mod,
        f"{_name}: cross-validated false alarms per hour " "(144 normal flights)",
        C,
        f2,
    )(lambda d=_d: c_all("cross-validated false alarms", d, "fa_per_hour"))
number("cv_max", "M9", "Largest cross-validated false-alarm rate of any detector (/h)",
       C, f2)(lambda: table("C_all_detectors.csv").loc[
           table("C_all_detectors.csv")["protocol"] == "cross-validated false alarms",
           "fa_per_hour"].max())  # fmt: skip
number("fused.fa_cv_upper", "R10", "Fused: cross-validated false alarms, 95% upper "
       "bound (/h)", C, f2)(lambda: c_all("cross-validated false alarms", "fused",
                                         "fa_upper_95"))  # fmt: skip


def _lstm_seed_fa():
    from aerovigil.evaluation import lstm_protocols as lp
    from aerovigil.evaluation import store

    _, per = lp.summarise(store.read_csv(lp.PDIR / "flights.csv"),
                          store.read_csv(lp.PDIR / "windows.csv"))  # fmt: skip
    g = per[(per["protocol"] == "unseen missions")
            & (per["detector"] == "lstm_supervised")]  # fmt: skip
    return sorted(g["fa_per_hour"].round(1))


SRC_LSTM = "data/processed/module07_v2/protocols/flights.csv"
number("sup.fa_unseen_seed_lo", "M7", "Supervised LSTM, unseen mission: lowest seed "
       "false alarms (/h)", SRC_LSTM)(lambda: _lstm_seed_fa()[0])  # fmt: skip
number("sup.fa_unseen_seed_mid", "M7", "Supervised LSTM, unseen mission: middle "
       "seed (/h)", SRC_LSTM)(lambda: _lstm_seed_fa()[2])  # fmt: skip
number("sup.fa_unseen_seed_4", "M7", "Supervised LSTM, unseen mission: second-highest "
       "seed (/h)", SRC_LSTM)(lambda: _lstm_seed_fa()[3])  # fmt: skip
number("sup.fa_unseen_seed_hi", "M7", "Supervised LSTM, unseen mission: highest seed "
       "(/h)", SRC_LSTM)(lambda: _lstm_seed_fa()[4])  # fmt: skip

# ---------------------------------------------------------------- Module 05 / 06 --
RESC = "data/processed/module05_v2/rescore_window.csv"


def _rescore(col):
    return cell(PROC / "module05_v2" / "rescore_window.csv", col, task="event",
                features="all", model="random_forest", sources="orig+syn")  # fmt: skip


number(
    "m05.auc_po",
    "M5",
    "Random forest (all features, real + synthetic): event AUC, "
    "position-only synthetic",
    RESC,
    f3,
)(lambda: _rescore("auc_syn_position_only"))
number(
    "m05.auc_cv",
    "M5",
    "Random forest (all features, real + synthetic): event AUC, "
    "velocity-consistent synthetic",
    RESC,
    f3,
)(lambda: _rescore("auc_syn_consistent"))
SWEEP06 = "data/processed/module06/sweep_frontier.csv"
for _r in (0.25, 0.5, 1.0, 5.0):
    number(f"m06.sweep_{_r:g}", "M6", f"Chi-square test: drift sweep caught at {_r:g} m/s",
           SWEEP06, pct)(lambda r=_r: cell(PROC / "module06" / "sweep_frontier.csv",
                                           "detection_rate", detector="nis_test",
                                           drift_rate_mps=r))  # fmt: skip
number(
    "m06.nis",
    "M6",
    "Chi-square (NIS) threshold",
    "data/processed/module06/" "detector_calibration.json",
    f2,
)(
    lambda: json.loads((PROC / "module06" / "detector_calibration.json").read_text())[
        "nis_threshold"
    ]
)
number(
    "m06.cusum_h",
    "M6",
    "CUSUM threshold h",
    "data/processed/module06/" "detector_calibration.json",
    f0,
)(
    lambda: json.loads((PROC / "module06" / "detector_calibration.json").read_text())[
        "h"
    ]
)

# ------------------------------------------------------------- Module 09 / 10 --
M09 = "data/processed/module09/summary_by_attack.csv"
number("m09.real", "R09", "Velocity channel (Module 09): real attacks caught", M09, pct)(
    lambda: cell(PROC / "module09" / "summary_by_attack.csv", "detection_rate",
                 set="orig"))  # fmt: skip
number("m09.delay", "R09", "Velocity channel (Module 09): median delay (s)", M09)(
    lambda: cell(PROC / "module09" / "summary_by_attack.csv", "median_delay_s",
                 set="orig"))  # fmt: skip
number("m09.moved", "R09", "Velocity channel (Module 09): median displacement at the "
       "alarm (m)", M09)(lambda: cell(PROC / "module09" / "summary_by_attack.csv",
                                      "median_displacement_m", set="orig"))  # fmt: skip
M10A = "data/processed/module10/adaptive_summary.csv"


def _m10_adaptive(col, unlimited=False):
    d = table(PROC / "module10" / "adaptive_summary.csv")
    free = d["search"].str.startswith("free")
    d = d[free] if unlimited else d[~free]
    return float(d[col].mean())


number(
    "m10.adapt_fused",
    "R10",
    "Adaptive replay, speed-limited 0.05-5 m/s: fused " "caught (mean over speeds)",
    M10A,
    pct,
)(lambda: _m10_adaptive("fused_detected"))
number("m10.adapt_kalman", "R10", "Adaptive replay, speed-limited: Kalman caught", M10A,
       pct)(lambda: _m10_adaptive("kalman_detected"))  # fmt: skip
number("m10.free_fused", "R10", "Adaptive replay, unlimited attacker: fused caught",
       M10A, pct)(lambda: _m10_adaptive("fused_detected", True))  # fmt: skip
number("m10.free_kalman", "R10", "Adaptive replay, unlimited attacker: Kalman caught",
       M10A, pct)(lambda: _m10_adaptive("kalman_detected", True))  # fmt: skip

# ------------------------------------------------------------------- Step D / M8 --
DA = "reports/tables/D_frontier_adaptive.csv"
for _d in DET:
    if _d == "logistic_regression":
        continue
    number(f"{_d}.adapt05", "M8", f"{DET[_d]}: adaptive attacker at 0.5 m/s, caught", DA,
           pct)(lambda d=_d: cell("D_frontier_adaptive.csv", "detected", tag="before",
                                  detector=d, mean_rate_mps=0.5))  # fmt: skip
    number(f"{_d}.adapt05_m", "M8", f"{DET[_d]}: adaptive attacker at 0.5 m/s, median "
           "metres moved before the alarm", DA, f0)(
        lambda d=_d: cell("D_frontier_adaptive.csv", "D_m", tag="before", detector=d,
                          mean_rate_mps=0.5))  # fmt: skip
number("rf.adapt025", "M8", "Random forest: adaptive attacker at 0.25 m/s, caught", DA,
       pct)(lambda: cell("D_frontier_adaptive.csv", "detected", tag="before",
                         detector="random_forest", mean_rate_mps=0.25))  # fmt: skip
WB = "data/processed/stealth/whitebox_free.csv"
number("wb.kalman_speed", "M8", "White-box free attacker vs Kalman: median mean speed "
       "hidden (m/s)", WB, f0)(lambda: table(PROC / "stealth" / "whitebox_free.csv")
                               .query("detector == 'kalman'")["achieved_mean_mps"]
                               .median())  # fmt: skip
number("wb.kalman_m", "M8", "White-box free attacker vs Kalman: median metres moved", WB,
       f0)(lambda: table(PROC / "stealth" / "whitebox_free.csv")
           .query("detector == 'kalman'")["moved_m"].median())  # fmt: skip
H = "reports/tables/D_hardening.csv"


def _hard(det, tag, rate, col="detected"):
    return cell("D_hardening.csv", col, detector=det, tag=tag, attack="adaptive",
                mean_rate_mps=rate)  # fmt: skip


def _hard_fa(det, tag):
    return cell("D_hardening.csv", "fa_per_hour", detector=det, tag=tag,
                attack="fixed sweep", mean_rate_mps=0.5)  # fmt: skip


number(
    "h.sup_before_05",
    "M8",
    "Supervised LSTM at 0.5 m/s before hardening: caught",
    H,
    pct,
)(lambda: _hard("lstm_supervised", "before", 0.5))
number(
    "h.sup_after_05",
    "M8",
    "Supervised LSTM at 0.5 m/s after hardening (re-searched " "attacker): caught",
    H,
    pct,
)(lambda: _hard("lstm_supervised", "after_research", 0.5))
number(
    "h.sup_before_05_m", "M8", "Supervised LSTM at 0.5 m/s before: metres moved", H, f0
)(lambda: _hard("lstm_supervised", "before", 0.5, "D_m"))
number(
    "h.sup_after_05_m", "M8", "Supervised LSTM at 0.5 m/s after: metres moved", H, f0
)(lambda: _hard("lstm_supervised", "after_research", 0.5, "D_m"))
number(
    "h.sup_after_1_m",
    "M8",
    "Supervised LSTM at 1 m/s after hardening: metres moved",
    H,
    f0,
)(lambda: _hard("lstm_supervised", "after_research", 1.0, "D_m"))
number(
    "h.sup_after_2_m",
    "M8",
    "Supervised LSTM at 2 m/s after hardening: metres moved",
    H,
    f0,
)(lambda: _hard("lstm_supervised", "after_research", 2.0, "D_m"))
number("h.sup_fa_before", "M8", "Supervised LSTM test false alarms before (/h)", H)(
    lambda: _hard_fa("lstm_supervised", "before")
)
number("h.sup_fa_after", "M8", "Supervised LSTM test false alarms after (/h)", H)(
    lambda: _hard_fa("lstm_supervised", "after")
)
for _r in (0.1, 0.25):
    number(
        f"h.rf_before_{_r:g}",
        "M8",
        f"Random forest at {_r:g} m/s before hardening",
        H,
        pct,
    )(lambda r=_r: _hard("random_forest", "before", r))
    number(
        f"h.rf_after_{_r:g}",
        "M8",
        f"Random forest at {_r:g} m/s after hardening",
        H,
        pct,
    )(lambda r=_r: _hard("random_forest", "after_research", r))
number("h.rf_fa_before", "M8", "Random forest test false alarms before (/h)", H)(
    lambda: _hard_fa("random_forest", "before")
)
number("h.rf_fa_after", "M8", "Random forest test false alarms after (/h)", H)(
    lambda: _hard_fa("random_forest", "after")
)

# ------------------------------------------------------------------- M9 ablations --
AB = "reports/tables/C_ablations.csv"
for _m, _k in (("random_forest", "rf"), ("logistic_regression", "lr")):
    number(f"ab.{_k}_2s", "M9", f"{DET[_m]}, 2 s windows: unseen-mission false alarms "
           "(/h)", AB, f2)(lambda m=_m: cell("C_ablations.csv", "fa_per_hour",
                                             config="window_2s", protocol="unseen missions",
                                             model=m))  # fmt: skip

# ----------------------------------------------------------------- M10 - M12 --
number("e.alarms", "M10", "Test-flight alarms explained (three reasons each)",
       "data/processed/explain/alarms.csv.gz", thousands)(
    lambda: len(__import__("aerovigil.evaluation.store", fromlist=["x"]).read_csv(
        PROC / "explain" / "alarms.csv")))  # fmt: skip
number("e.ari_lo", "M10", "K-Means clusters vs attack family: lowest ARI",
       "reports/tables/E_kmeans.csv", f2)(lambda: table("E_kmeans.csv")["ari_vs_family"]
                                          .min())  # fmt: skip
number("e.ari_hi", "M10", "K-Means clusters vs attack family: highest ARI",
       "reports/tables/E_kmeans.csv", f2)(lambda: table("E_kmeans.csv")["ari_vs_family"]
                                          .max())  # fmt: skip
F = "reports/tables/F_edge_models.csv"


def _edge(det, form, col):
    return cell("F_edge_models.csv", col, detector=det, form=form)


number("f.ae_kb", "M11", "LSTM autoencoder size, PyTorch (KB)", F, f0)(
    lambda: _edge("lstm_ae", "pytorch", "size_kb")
)
number("f.ae_int8_kb", "M11", "LSTM autoencoder size, ONNX int8 (KB)", F, f0)(
    lambda: _edge("lstm_ae", "onnx_int8", "size_kb")
)
number("f.sup_kb", "M11", "Supervised LSTM size, PyTorch (KB)", F, f0)(
    lambda: _edge("lstm_supervised", "pytorch", "size_kb")
)
number("f.sup_int8_kb", "M11", "Supervised LSTM size, ONNX int8 (KB)", F, f0)(
    lambda: _edge("lstm_supervised", "onnx_int8", "size_kb")
)
number("f.shrink", "M11", "int8 size reduction of the LSTMs (smaller of the two, x)", F)(
    lambda: min(_edge("lstm_ae", "pytorch", "size_kb") / _edge("lstm_ae", "onnx_int8",
                                                                 "size_kb"),
                _edge("lstm_supervised", "pytorch", "size_kb")
                / _edge("lstm_supervised", "onnx_int8", "size_kb")))  # fmt: skip
number("f.rf_mb", "M11", "Random forest size, ONNX (MB)", F, f0)(
    lambda: _edge("random_forest", "onnx_fp32", "size_kb") / 1024
)
number("f.rf_ms", "M11", "Random forest time per window, ONNX (ms)", F, f2)(
    lambda: _edge("random_forest", "onnx_fp32", "latency_ms_median")
)
number(
    "f.small_kb",
    "M11",
    "20-tree depth-8 forest size (KB)",
    "reports/tables/F_compact_forests.csv",
    f0,
)(lambda: cell("F_compact_forests.csv", "onnx_kb", trees=20, max_depth="8"))
G = "reports/tables/G_coast.csv"


def _coast(col):
    return cell("G_coast.csv", col, set="test", variant="imu", mission="all")


number("g.within10", "M12", "Dead reckoning within 10 m: median seconds", G, f0)(
    lambda: _coast("median_s_within_10m")
)
number(
    "g.within10_p10", "M12", "Dead reckoning within 10 m: 10th percentile (s)", G, f0
)(lambda: _coast("p10_s_within_10m"))
number("g.within25", "M12", "Dead reckoning within 25 m: median seconds", G, f0)(
    lambda: _coast("median_s_within_25m")
)
number("g.better_real", "M12", "Real attacks: the fallback beats the spoofed GPS for a "
       "median (s)", "reports/tables/G_attacks.csv", f0)(
    lambda: cell("G_attacks.csv", "median_better_until_s", set="real", variant="imu",
                 rollback_s=0.0))  # fmt: skip

# ------------------------------------------------- more data, edge and white-box --
number("rows_per_s_min", "M2", "Fewest base-table rows per second in one flight",
       SRC_REPORT, f0)(lambda: (table(BASE_REPORT)["rows"]
                               / table(BASE_REPORT)["duration_s"]).min())  # fmt: skip
number("rows_per_s_max", "M2", "Most base-table rows per second in one flight",
       SRC_REPORT, f0)(lambda: (table(BASE_REPORT)["rows"]
                               / table(BASE_REPORT)["duration_s"]).max())  # fmt: skip
number("gps_repeats", "M2", "Share of raw gps.csv rows that repeat a timestamp",
       SRC_REPORT, pct)(lambda: table(BASE_REPORT)["duplicates_dropped"].sum()
                        / (table(BASE_REPORT)["duplicates_dropped"].sum()
                           + table(BASE_REPORT)["rows"].sum()))  # fmt: skip
for _c, _n in (("missed_barometer", "barometer"), ("missed_imu", "IMU")):
    number(f"drop_{_n}", "M2", f"Rows without {_n} data (dropout)", SRC_REPORT, f1)(
        lambda c=_c: 100
        * table(BASE_REPORT)[c].sum()
        / table(BASE_REPORT)["rows"].sum()
    )
number("drop_any", "M2", "Rows that miss at least one sensor stream (%)", SRC_REPORT, f1)(
    lambda: 100 * (table(BASE_REPORT)["rows"]
                   - table(BASE_REPORT)["rows_all_streams_aligned"]).sum()
    / table(BASE_REPORT)["rows"].sum())  # fmt: skip
DW = "reports/tables/D_whitebox.csv"


def _wb_rf():
    d = table("D_whitebox.csv")
    return d[(d["detector"] == "random_forest") & (d["mean_rate_mps"] >= 1)]["detected"]


number("wb.rf_lo", "M8", "White-box attacker vs random forest, 1-5 m/s: lowest share "
       "caught", DW, pct)(lambda: _wb_rf().min())  # fmt: skip
number("wb.rf_hi", "M8", "White-box attacker vs random forest, 1-5 m/s: highest share "
       "caught", DW, pct)(lambda: _wb_rf().max())  # fmt: skip
number("f.ae_int8_ms", "M11", "LSTM autoencoder, ONNX int8: time per window (ms)", F,
       f2)(lambda: _edge("lstm_ae", "onnx_int8", "latency_ms_median"))  # fmt: skip
number("f.sup_int8_ms", "M11", "Supervised LSTM, ONNX int8: time per window (ms)", F,
       f2)(lambda: _edge("lstm_supervised", "onnx_int8", "latency_ms_median"))  # fmt: skip
number(
    "f.sup_fp32_ms", "M11", "Supervised LSTM, ONNX float32: time per window (ms)", F, f2
)(lambda: _edge("lstm_supervised", "onnx_fp32", "latency_ms_median"))
CF = "reports/tables/F_compact_forests.csv"
number("f.small_ms", "M11", "20-tree depth-8 forest: time per window (ms)", CF, f2)(
    lambda: cell("F_compact_forests.csv", "onnx_ms_median", trees=20, max_depth="8")
)
number("f.small_cons", "M11", "20-tree depth-8 forest: velocity-consistent synthetic "
       "caught", CF, pct)(lambda: cell("F_compact_forests.csv", "consistent_detected",
                                       trees=20, max_depth="8"))  # fmt: skip
number("f.small_real", "M11", "20-tree depth-8 forest: real attacks caught", CF, pct)(
    lambda: cell("F_compact_forests.csv", "real_detected", trees=20, max_depth="8")
)
FS = "reports/tables/F_streaming.csv"
number("f.vel_us", "M11", "Streaming velocity check: time per log row (us)", FS)(
    lambda: cell("F_streaming.csv", "step_us_median", detector="velocity")
)
number("f.kf_us", "M11", "Streaming Kalman filter: time per 0.1 s tick (us)", FS, f0)(
    lambda: cell("F_streaming.csv", "step_us_median", detector="kalman",
                 step="one log row that runs a 0.1 s tick"))  # fmt: skip


# ------------------------------------------------------------------- RESULTS.md --
HEADER = """# Results

Every headline number of the project with the file it comes from. Written by
`python src\\aerovigil\\evaluation\\results.py` from the saved results; the audit
(`reports/AUDIT.md`) checks that the README, the model card and the figure captions
print the same values. All rates use the same budget (1 false alarm per flight-hour)
on held-out test flights unless the line says otherwise. Plan modules M2-M12; R09 and
R10 are repo Modules 09 and 10.
"""


def write():
    parts = [HEADER]
    for mod, title in MODULES.items():
        keys = [k for k, v in HEADLINES.items() if v[0] == mod]
        if not keys:
            continue
        parts.append(
            f"\n## {mod} - {title}\n\n| What | Value | Source |\n|---|---|---|"
        )
        for k in keys:
            _, what, _, _, src = HEADLINES[k]
            parts.append(f"| {what} | {text(k)} | `{src}` |")
    OUT.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(f"{len(HEADLINES)} numbers -> {write()}")
    np.seterr(all="ignore")
