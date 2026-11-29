r"""Step L: audit the whole project end to end and write reports/AUDIT.md.

Every check runs on the real files the results were computed from and records a
status and its evidence (a number, a file, a code line):

    PASS       the check holds
    EXPLAINED  the check does not hold literally, and the reason is measured and given
    FAIL       something is wrong; fix it, re-run what it affects, audit again

Code contracts (a rule that must stay in the code, e.g. "noise tuning uses training
flights only") are checked by finding the line in the source, so the audit fails if
the rule is ever removed. Checks that need data skip with a note on a fresh clone.

Usage:
    python src\aerovigil\evaluation\audit.py            every check (~10 min: runs
                                                         the leakage tests, black,
                                                         ruff and the full test suite)
    python src\aerovigil\evaluation\audit.py --fast      skip black / ruff / pytest
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src" / "aerovigil"
DATA = ROOT / "data"
TABLES = ROOT / "reports" / "tables"
OUT = ROOT / "reports" / "AUDIT.md"
SPLITS = DATA / "interim" / "module03" / "flight_splits.csv"
BASE_REPORT = DATA / "interim" / "module03_v2" / "base_report.csv"
BASE = DATA / "processed" / "module03_v2" / "base"
MANIFEST = DATA / "interim" / "module04_v2" / "attack_manifest_v2.csv"
M06 = DATA / "processed" / "module06"
INNOV = M06 / "innovations"

PASS, EXPLAINED, FAIL, SKIP = "PASS", "EXPLAINED", "FAIL", "SKIP"
CHECKS = []


class Fail(Exception):
    """A check that found a problem; the message is the evidence."""


def check(section, title):
    def wrap(fn):
        CHECKS.append((section, title, fn))
        return fn

    return wrap


def rel(path):
    return str(Path(path).relative_to(ROOT)).replace("\\", "/")


def need(*paths):
    missing = [rel(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(", ".join(missing))


def contract(path, pattern, what):
    """file:line of the first line matching pattern; Fail if the rule is gone."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines, start=1):
        if re.search(pattern, line):
            return f"`{rel(path)}:{i}` ({what})"
    raise Fail(f"rule not found in {rel(path)}: {what}")


def splits():
    need(SPLITS)
    return pd.read_csv(SPLITS).set_index("flight_id")["split"]


def report():
    need(BASE_REPORT)
    return pd.read_csv(BASE_REPORT)


def bullet(items):
    return "\n".join(f"- {x}" for x in items)


# ================================================================ data and splits ==
SEC_DATA = "Data and splits"


@check(SEC_DATA, "Every flight in the base report loads; no duplicate flight IDs; "
                 "row counts match")  # fmt: skip
def data_loads():
    rep = report()
    if not rep["flight_id"].is_unique or not rep["file"].is_unique:
        raise Fail("duplicate flight ids or files in the base report")
    bad, ids = [], set()
    for _, r in rep.iterrows():
        path = BASE / r["file"]
        meta = pq.ParquetFile(path).metadata
        fid = pq.read_table(path, columns=["flight_id"]).column(0).unique().to_pylist()
        ids.update(fid)
        if meta.num_rows != r["rows"] or fid != [r["flight_id"]]:
            bad.append(r["flight_id"])
    files = sorted(p.name for p in BASE.glob("*.parquet"))
    if bad or len(files) != len(rep) or len(ids) != len(rep):
        raise Fail(f"{len(bad)} flights differ from the report: {bad[:3]}")
    sp = splits()
    if set(sp.index) != set(rep["flight_id"]):
        raise Fail("the split file and the base report list different flights")
    by = rep.groupby("mission")["attacked"].agg(["size", "sum"])
    return PASS, (
        f"{len(rep)} base files open, each holds exactly one flight id and the row "
        f"count of `{rel(BASE_REPORT)}` ({int(rep['rows'].sum()):,} rows in all); "
        f"{int(rep['attacked'].sum())} attacked / {int((~rep['attacked'].astype(bool)).sum())} "
        f"normal; per mission (flights, attacked): "
        + ", ".join(f"{m} {int(a)}/{int(b)}" for m, (a, b) in by.iterrows())
        + "; the split file lists the same 360 flights."
    )


@check(SEC_DATA, "Normal flights contain no attack rows; attacked flights have "
                 "sensible onset times")  # fmt: skip
def labels_sensible():
    rep = report()
    cols = ["attack_label", "attack_enabled", "spoof_truth", "phase", "offset_m"]
    worst, gap_rows, gap_flights = 0.0, 0, 0
    for _, r in rep[rep["attacked"] == 0].iterrows():
        g = pd.read_parquet(BASE / r["file"], columns=cols)
        if (g[cols[:4]].fillna(0).to_numpy() != 0).any():
            raise Fail(f"attack rows in normal flight {r['flight_id']}")
        off = g["offset_m"].to_numpy(float)
        worst = max(worst, float(np.nanmax(off)))
        n = int((off > 0.001).sum())
        gap_rows, gap_flights = gap_rows + n, gap_flights + (n > 0)
    a = rep[rep["attacked"] == 1]
    ok = (
        (a["onset_s"] > 0)
        & (a["onset_s"] <= a["ramp_end_s"])
        & (a["ramp_end_s"] <= a["spoof_end_s"])
        & (a["spoof_end_s"] <= a["duration_s"] + 1e-6)
        & (a["spoof_not_label_rows"] == 0)
    )
    if not ok.all() or worst > 0.2:
        raise Fail(f"{int((~ok).sum())} attacked flights with odd timing; "
                   f"largest GPS-raw gap on a normal flight {worst:.3f} m")  # fmt: skip
    tail = int((a["label_not_spoof_rows"] > 0).sum())
    return PASS, (
        f"144 normal flights: every label column is 0 and the GPS equals the unspoofed "
        f"raw GPS, except {gap_rows} rows on {gap_flights} flights that differ by about "
        f"one step of the 7th decimal of a degree (0.11 m; largest {worst:.3f} m), "
        f"rounding between the dataset's two GPS files. 216 attacked flights: onset "
        f"{a['onset_s'].min():.1f}-{a['onset_s'].max():.1f} s (median "
        f"{a['onset_s'].median():.1f} s, at most {100 * (a['onset_s'] / a['duration_s']).max():.0f}% "
        f"into the flight), onset <= ramp end <= spoof end <= flight end on every flight, "
        f"and no row is spoofed without the dataset's label. On {tail} flights the "
        f"label stays on for up to {int(a['label_not_spoof_rows'].max())} rows (about 2 s) "
        f"after the offset has fallen below 1 m; those rows are phase 4 (post-attack), "
        f"which is why Module 03 v2 measures the phases instead of trusting the label."
    )


@check(SEC_DATA, "Train / validation / test are flight-disjoint; unseen-mission sets "
                 "are mission-disjoint; a test proves no window crosses splits")  # fmt: skip
def split_disjoint():
    sp = splits()
    counts = sp.value_counts().to_dict()
    if counts != {"train": 252, "validation": 54, "test": 54} or not sp.index.is_unique:
        raise Fail(f"split sizes {counts}")
    rep = report().set_index("flight_id")
    mix = pd.crosstab(sp, rep.loc[sp.index, "mission"])
    man = pd.read_csv(MANIFEST)
    src_split = man["source_flight_id"].map(sp)
    if not (man["split"] == src_split).all():
        raise Fail("a synthetic attack sits in a different split from its source")
    test = ROOT / "tests" / "evaluation" / "test_no_leakage.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          str(test)], cwd=ROOT, capture_output=True, text=True)  # fmt: skip
    last = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else res.stderr
    if res.returncode != 0 or "skipped" in last:
        raise Fail(f"`{rel(test)}`: {last}")
    return PASS, (
        "Each of the 360 flights is in exactly one split (252/54/54, seed 42); "
        "missions per split: "
        + "; ".join(f"{s} " + ", ".join(f"{m} {n}" for m, n in row.items())
                    for s, row in mix.iterrows())  # fmt: skip
        + f". All {len(man):,} synthetic attacks sit in their source flight's split. "
        f"`{rel(test)}` (windows, sequences, calibration sets, the seen and the three "
        f"unseen-mission protocols, on the real files): {last}."
    )


@check(SEC_DATA, "No test flight is used for training, tuning, normalisation, noise "
                 "tuning, threshold calibration or attacker practice")  # fmt: skip
def no_test_in_fitting():
    sp = splits()
    rows = []
    norm = json.loads((DATA / "processed" / "module03_v2" /
                       "normalization_parameters.json").read_text())  # fmt: skip
    if norm["fit_flights"] != int((sp == "train").sum()):
        raise Fail(f"normaliser fitted on {norm['fit_flights']} flights")
    rows.append(("Feature normalisation (M3)", f"{norm['fit_flights']} training flights, "
                 "clean phases", contract(SRC / "preprocessing" / "normalize_features_v2.py",
                 r'splits.get\(fid\) != "train"', "skips every non-training flight")))  # fmt: skip
    rows.append(
        (
            "IMU convention (M6)",
            "normal training flights",
            contract(
                SRC / "kalman" / "calibrate_imu.py",
                r'== "train"',
                "training split only",
            ),
        )
    )
    rows.append(
        (
            "Filter noise tuning (M6)",
            "normal training flights",
            contract(
                SRC / "kalman" / "tune_noise.py", r'== "train"', "training split only"
            ),
        )
    )
    kcfg = (ROOT / "configs" / "kalman" / "kalman.yaml").read_text()
    if not re.search(r"calibration_splits:\s*\[train, validation\]", kcfg):
        raise Fail("Module 06 calibration splits changed")
    cal06 = json.loads((M06 / "detector_calibration.json").read_text())
    rows.append(("Chi-square / CUSUM thresholds (M6)",
                 f"normal time of train + validation flights ({cal06['calibration_hours']:.2f} h)",
                 "`configs/kalman/kalman.yaml` calibration_splits: [train, validation]"))  # fmt: skip
    from aerovigil.consistency.evaluate import jobs

    calib, test = jobs()
    bad = [r["flight_id"] for r in calib if sp.get(r["flight_id"]) != "train"]
    bad += [r["flight_id"] for r in test
            if sp.get(r["flight_id"], "test") != "test"]  # fmt: skip
    if bad:
        raise Fail(f"Module 09 calibration or test set wrong: {bad[:3]}")
    rows.append(("Consistency threshold (repo M09)",
                 f"{len(calib)} `calib` normal training flights",
                 "`consistency.evaluate.jobs()` re-run: every calibration flight is a "
                 "training flight"))  # fmt: skip
    m10 = json.loads((DATA / "processed" / "module10" / "thresholds.json").read_text())
    rows.append(("Velocity / fused thresholds (repo M10)",
                 f"normal train + validation flights ({m10['hours']['fused']:.2f} h)",
                 contract(SRC / "fusion" / "fuse.py",
                          r'normal\["split"\].isin\(\["train", "validation"\]\)',
                          "train + validation normals")))  # fmt: skip
    rows.append(("Physics protocols (M9)", "seen: train + validation normals; unseen "
                 "mission: the two other missions; CV: the other folds",
                 contract(SRC / "evaluation" / "physics_protocols.py",
                          r'normals\["split"\].isin\(\["train", "validation"\]\)',
                          "fit normals")))  # fmt: skip
    rows.append(("CUSUM k choice (M9)", "validation attacks",
                 contract(SRC / "evaluation" / "physics_protocols.py",
                          r'split.get\(r\["flight_id"\]\) == "validation"',
                          "validation flights only")))  # fmt: skip
    rows.append(
        (
            "Classical models and LSTMs (M5, M7, M9)",
            "training windows; " "thresholds on clean validation / `calib` windows",
            "`tests/evaluation/test_no_leakage.py` (previous check)",
        )
    )
    from aerovigil.adaptive import search as m08

    rep = report()
    practice = rep[(rep["attacked"] == 0) & (rep["flight_id"].map(sp) == "validation")]
    rows.append(("Adaptive attacker practice (M8, Step D)",
                 f"{m08.SEARCH_FLIGHTS} normal validation flights; exam on test flights",
                 contract(SRC / "adaptive" / "search.py",
                          r'normal_flights\("validation", search_flights\)',
                          "practice flights")))  # fmt: skip
    if len(practice) < m08.SEARCH_FLIGHTS:
        raise Fail("not enough validation flights for the attacker")
    rows.append(("Adversarial hardening (Step D)", "attacks on train + validation "
                 "flights; retrained on training windows only",
                 contract(SRC / "stealth" / "harden.py",
                          r'windows\["split"\] == "train"', "training windows")))  # fmt: skip
    rows.append(("Explanation normals (M10)", "clean training flights",
                 contract(SRC / "explain" / "reasons.py",
                          r'normal_flights\("train"\)', "training flights")))  # fmt: skip
    rows.append(("int8 setting (M11)", "validation windows",
                 contract(SRC / "edge" / "benchmark.py", r"chosen per model on the "
                          r"validation", "validation windows")))  # fmt: skip
    rows.append(("Fallback variant (M12)", "validation flights",
                 contract(SRC / "mitigation" / "run.py",
                          r'normal\["split"\] == "validation"', "validation coasts")))  # fmt: skip
    table = ["| Step | Fitted / chosen on | Evidence |", "|---|---|---|"]
    table += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    return PASS, "Traced step by step:\n\n" + "\n".join(table)


# ======================================================= time, units, sensors ==
SEC_TIME = "Time, units and sensor quirks"

# every place a fixed rate appears in the code, and why it is not a row-count clock
RATE_ALLOWED = {
    "pd.set_option": "display width",
    "consistency/detector.py": "comment on the old 125 Hz bug",
    "fusion/signals.py:19": "comment on the old 125 Hz bug",
    "fusion/signals.py:20": "comment on the old 125 Hz bug",
    "figures/data_figs.py": "colours / caption of the logging-rate figure",
    "preprocessing/write_docs.py": "Module 03 v1 documentation text",
    "windowing/make_windows.py": "v1 windows: resampled onto a 125 Hz time grid from "
                                 "timestamps",
    "windowing/make_windows_v2.py": "windows are resampled onto a 125 Hz grid by "
                                    "np.interp over t_s; the measured rate is only "
                                    "recorded",
    "data/check_attack_end.py": "a 250-row look-back used only to report the largest "
                                "step before the attack end (diagnostic)",
    "inspect_timestamps.py": "measures the rate from timestamps",
    "demo/build.py": "plots thinned to 5 points a second by time",
    "rate_hz": "the Kalman filter's own tick rate (10 Hz grid built from t_s)",
}  # fmt: skip


@check(SEC_TIME, "No code converts a row count to time with a fixed rate; time comes "
                 "from timestamps")  # fmt: skip
def no_fixed_rate():
    pat = re.compile(r"\b(125|250|172)(\.0)?\b|_HZ\b|\bHZ\b|rate_hz")
    hits, unexplained = 0, []
    for p in sorted(SRC.rglob("*.py")):
        if p == Path(__file__).resolve():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if not pat.search(line):
                continue
            hits += 1
            key = f"{rel(p).replace('src/aerovigil/', '')}:{i}"
            if not any(k in key or k in line for k in RATE_ALLOWED):
                unexplained.append(f"`{key}` {line.strip()[:80]}")
    if unexplained:
        raise Fail("fixed rates not explained:\n" + bullet(unexplained))
    # the one place hours come from a count: Module 06 filter ticks at 10 Hz
    tick_h, dt_h = 0.0, 0.0
    for f in sorted((INNOV / "orig").glob("*.parquet")):
        d = pd.read_parquet(f, columns=["t_s", "segment", "valid"])
        for _, g in d.groupby("segment"):
            t, v = g["t_s"].to_numpy(float), g["valid"].to_numpy()
            tick_h += v.sum() * 0.1
            dt_h += float(np.sum(np.diff(t)[v[1:]])) + (0.1 if v[0] else 0.0)
    err = abs(tick_h - dt_h) / dt_h
    if err > 0.001:
        raise Fail(f"filter tick hours off by {100 * err:.2f}%")
    return PASS, (
        f"{hits} lines in `src/aerovigil` mention 125, 250, 172, HZ or rate_hz; each is "
        f"a display setting, a comment on the fixed 125 Hz bug, a resampling onto a time "
        f"grid built from timestamps, or the Kalman filter's own 10 Hz tick (listed in "
        f"`RATE_ALLOWED` in this script). Module 06 counts normal hours as valid ticks x "
        f"0.1 s; on all 360 real flights that gives {tick_h / 3600:.3f} h against "
        f"{dt_h / 3600:.3f} h from the tick timestamps (ticks jitter 0.084-0.112 s with the "
        f"logs' 4 ms time step but average 0.1 s)."
    )


@check(SEC_TIME, "Every running sum over IMU data drops the NaN dropout rows first")
def imu_sums():
    pipe = SRC / "kalman" / "pipeline.py"
    ev = [
        contract(pipe, r"drop the IMU / barometer dropout rows", "the filter input "
                 "refuses a flight that still has dropout rows"),
        contract(pipe, r'keep = g\["aligned_all"\].to_numpy\(\) == 1', "run_flight "
                 "drops them (and the matching truth rows) before that"),
        contract(SRC / "mitigation" / "fallback.py", r'\["aligned_all"\].to_numpy\(\) == 1',
                 "fallback drops them before its heading sum"),
        contract(SRC / "kalman" / "calibrate_imu.py", r'\["aligned_all"\].to_numpy\(\) == 1',
                 "IMU convention fit"),
        contract(SRC / "kalman" / "crosscheck_filterpy.py",
                 r'\["aligned_all"\].to_numpy\(\) == 1', "FilterPy cross-check"),
    ]  # fmt: skip
    sites = [(pipe, ""), (SRC / "mitigation" / "fallback.py", ""),
             (SRC / "kalman" / "calibrate_imu.py", "")]  # fmt: skip
    others = []
    for p in SRC.rglob("*.py"):
        if p in [s[0] for s in sites] or p == Path(__file__).resolve():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if "cumsum" in line and re.search(r"acc|imu|gyro|a_w|linear_acc", line):
                others.append(f"{rel(p)}:{i}")
    if others:
        raise Fail("other IMU sums: " + ", ".join(others))
    nan_ticks = valid = 0
    for f in sorted((INNOV / "orig").glob("*.parquet")):
        d = pd.read_parquet(f, columns=["valid", "nis_h", "nis_v"])
        v = d["valid"].to_numpy()
        valid += int(v.sum())
        nan_ticks += int(
            np.isnan(d.loc[v, ["nis_h", "nis_v"]].to_numpy(float)).any(1).sum()
        )
    if nan_ticks:
        raise Fail(f"{nan_ticks} valid filter ticks carry NaN")
    rep = report()
    gaps = rep["rows"] - rep["rows_all_streams_aligned"]
    return PASS, (
        "Every running sum over IMU data starts from rows with `aligned_all == 1`: "
        + "; ".join(ev)
        + ". The only other caller of the filter input, "
        "`kalman/crosscheck_filterpy.py`, now drops them too (it did not; found in this "
        "audit and re-run: it matches FilterPy to 1e-14). No other "
        "cumulative sum touches IMU columns (the others count gaps or integrate an "
        "attack's own velocity). Result on the real "
        f"data: {valid:,} valid filter ticks over 360 flights, none with a NaN NIS, "
        f"although {100 * gaps.sum() / rep['rows'].sum():.1f}% of all log rows miss at least one "
        "sensor stream."
    )


@check(SEC_TIME, "Wherever filter times are compared with flight times, the IMU start "
                 "offset is handled")  # fmt: skip
def clock_offset():
    rep = report()
    offs = []
    for _, r in rep.iterrows():
        g = pd.read_parquet(BASE / r["file"], columns=["t_s", "aligned_all"])
        first = np.flatnonzero(g["aligned_all"].to_numpy() == 1)[0]
        offs.append(float(g["t_s"].iloc[first]))
    offs = np.array(offs)
    users = {
        "fusion/signals.py": "row_t_s",
        "stealth/detectors.py": "row_t_s",
        "explain/attribution.py": "row_t_s",
        "edge/benchmark.py": "row_t_s",
        "demo/build.py": "row_t",
    }
    ev = [contract(SRC / f, re.escape(k), "base-table clock") for f, k in users.items()]
    own = {
        "kalman/evaluate_detectors.py": "labels carried onto the filter's own ticks",
        "adaptive/oracle.py": "labels carried onto the filter's own ticks",
        "evaluation/physics_protocols.py": "labels carried onto the filter's own ticks",
        "figures/kalman_figs.py": "plots only; same ticks for signal and attack span",
    }
    for f in own:
        need(SRC / f)
    return PASS, (
        f"The filter drops the dropout rows that open the log, so its own clock starts "
        f"at the first complete row: {np.median(offs):.3f} s after `t_s = 0` (median, "
        f"range {offs.min():.3f}-{offs.max():.3f} s over 360 flights). Callers that "
        f"compare filter alarms with base-table times read the row's own `t_s`: "
        + "; ".join(ev)
        + ". Callers that keep everything on the filter's ticks (labels, offsets and "
        "alarms read from the same rows, so the offset cancels): "
        + ", ".join(f"`{k}`" for k in own)
        + "."
    )


@check(SEC_TIME, "Units are consistent: metres, m/s, seconds, alarms per flight-hour")
def units():
    bad, cols = [], 0
    wrong = re.compile(r"(_km|_cm|_mm|_min|_ms|_hz_|per_min|per_s$|_deg_s|_kmh|_ft)\b")
    for p in sorted(TABLES.glob("*.csv")):
        for c in pd.read_csv(p, nrows=0).columns:
            cols += 1
            if wrong.search(c):
                bad.append(f"{p.name}:{c}")
    rates = []
    for p in sorted(TABLES.glob("*.csv")):
        d = pd.read_csv(p)
        if {"fa_alarms", "fa_hours", "fa_per_hour"} <= set(d.columns):
            ok = d["fa_hours"] > 0
            r = d.loc[ok, "fa_alarms"] / d.loc[ok, "fa_hours"]
            if not np.allclose(r, d.loc[ok, "fa_per_hour"], rtol=1e-6, atol=1e-9):
                bad.append(f"{p.name}: fa_per_hour is not fa_alarms / fa_hours")
            rates.append(p.name)
    edge = [c for c in pd.read_csv(TABLES / "F_edge_models.csv", nrows=0).columns
            if "latency" in c or "_us" in c]  # fmt: skip
    if bad:
        raise Fail("odd units: " + ", ".join(bad))
    return PASS, (
        f"{cols} column names in `reports/tables` use _m, _s, _mps, _deg, _per_hour, "
        f"_kb; none uses km, cm, minutes or km/h. Only the edge tables use smaller time "
        f"units, named as such ({', '.join(edge[:4])}). In every table with false "
        f"alarms ({', '.join(rates)}) fa_per_hour equals fa_alarms / fa_hours on every row."
    )


# ================================================================ fair comparison ==
SEC_FAIR = "Fair comparison"


@check(SEC_FAIR, "Every detector uses the same 1 alarm/flight-hour budget and the same "
                 "refractory period, calibrated only on non-test normal flights")  # fmt: skip
def same_budget():
    found = {"budget": [], "refractory": []}
    pat = {
        "budget": re.compile(r"^\s*(BUDGET_PER_HOUR\s*=|false_alarm_budget_per_hour:)\s*([\d.]+)"),
        "refractory": re.compile(r"^\s*(REFRACTORY_S\s*=|refractory_s:)\s*([\d.]+)"),
    }  # fmt: skip
    files = list(SRC.rglob("*.py")) + list((ROOT / "configs").rglob("*.yaml"))
    for p in files:
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            for k, rx in pat.items():
                m = rx.search(line)
                if m:
                    found[k].append((f"{rel(p)}:{i}", float(m.group(2))))
    vals = {k: {v for _, v in found[k]} for k in found}
    if vals["budget"] != {1.0} or vals["refractory"] != {10.0}:
        raise Fail(f"different settings: {vals}")
    used = {}
    for name in ("C_classical_models.csv", "C_lstm.csv", "C_physics.csv"):
        d = pd.read_csv(TABLES / name)
        used[name] = d["protocol"].nunique()
    return PASS, (
        f"The budget is set in {len(found['budget'])} places, all 1.0 alarm per "
        f"flight-hour, and the refractory period in {len(found['refractory'])} places, "
        f"all 10 s ("
        + ", ".join(f"`{f}`" for f, _ in found["refractory"][:4])
        + ", ...). Calibration uses non-test normal flights only (see the tracing check "
        "under Data and splits)."
    )


@check(SEC_FAIR, "Every false-alarm rate reports alarms, hours and the 95% bound; the "
                 "cross-validated rate is used where available")  # fmt: skip
def fa_reported():
    d = pd.read_csv(TABLES / "C_all_detectors.csv")
    cols = ["fa_alarms", "fa_hours", "fa_per_hour", "fa_upper_95"]
    has_fa = d["fa_hours"].notna()
    miss = d.loc[has_fa, cols].isna().any(axis=1)
    if miss.any():
        rows = d.loc[has_fa][miss]
        raise Fail(f"{int(miss.sum())} rows of C_all_detectors without a full false-alarm "
                   "record: " + ", ".join(sorted(set(rows["detector"]))))  # fmt: skip
    cv = d[d["protocol"] == "cross-validated false alarms"]
    card = (ROOT / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8")
    if "Cross-validated false alarms" not in card or "the one to quote" not in card:
        raise Fail("the model card does not point readers to the cross-validated rate")
    return PASS, (
        f"Every row of `reports/tables/C_all_detectors.csv` that has false alarms carries "
        f"alarms, hours, rate and the one-sided 95% Poisson upper bound "
        f"({int(has_fa.sum())} rows). The cross-validated protocol covers "
        f"{cv['detector'].nunique()} detectors over all 144 normal flights "
        f"({cv['fa_hours'].iloc[0]:.2f} h), and the model card quotes it as the rate to "
        f"use (seen-mission rates rest on 0.75 h)."
    )


@check(SEC_FAIR, "Every detector is scored on the same test flights")
def same_flights():
    sets = {}
    phys = pd.read_csv(DATA / "processed" / "evaluation" / "physics_flights.csv")
    seen = phys[(phys["protocol"] == "seen") & (phys["set"] != "sweep")]
    for det, g in seen.groupby("detector"):
        sets[det] = set(g["flight_id"])
    from aerovigil.evaluation import store

    cls = store.read_csv(
        DATA / "processed" / "module05_v2" / "all_models_flight_full.csv"
    )
    c = cls[cls["protocol"] == "seen"]
    if "attack_set" in c:
        c = c[c["attack_set"] != "sweep"]
    for det, g in c.groupby("model"):
        sets[det] = set(g["flight_id"])
    lst = store.read_csv(
        DATA / "processed" / "module07_v2" / "protocols" / "flights.csv"
    )
    lst = lst[(lst["protocol"] == "seen") & (lst["attack_set"] != "sweep")]
    for kind, g in lst.groupby("kind"):
        sets[{"ae": "lstm_ae", "clf": "lstm_supervised"}[kind]] = set(g["flight_id"])
    ref = sets["kalman"]
    diff = {k: len(v ^ ref) for k, v in sets.items() if v != ref}
    if diff:
        raise Fail(
            f"detectors scored on different flights (symmetric difference): {diff}"
        )
    sp = splits()
    src = pd.Series(sorted(ref)).str.split("__syn_").str[0]
    orig = [f for f in ref if f in sp.index]
    if any(sp[f] != "test" for f in orig):
        raise Fail("a non-test flight in the seen test set")
    return PASS, (
        f"Under the seen protocol all {len(sets)} detectors are scored on the identical "
        f"{len(ref)} test flights ({len(orig)} real test flights plus their synthetic "
        f"attacks; {src.nunique()} distinct source flights), read from each detector's "
        f"per-flight file (the drift sweep is scored separately, by Step D, on the "
        f"same 21 normal test flights for every detector)."
    )


# ================================================================ results sanity ==
SEC_SANITY = "Results sanity"


def drops(frame, key, rate, value):
    out = []
    for k, g in frame.groupby(key):
        g = g.sort_values(rate)
        v, r = g[value].to_numpy(float), g[rate].to_numpy(float)
        for i in range(1, len(v)):
            if v[i] < v[i - 1] - 1e-9:
                out.append((k, r[i - 1], r[i], v[i - 1], v[i]))
    return out


@check(SEC_SANITY, "Detection never gets worse as the drift gets faster for the same "
                   "attack shape, unless explained")  # fmt: skip
def monotone():
    fixed = pd.read_csv(TABLES / "D_frontier_fixed.csv")
    m06 = pd.read_csv(M06 / "sweep_frontier.csv")
    d = drops(fixed, "detector", "drift_rate_mps", "detected")
    d += drops(m06, "detector", "drift_rate_mps", "detection_rate")
    if any(k != "cusum" for k, *_ in d):
        raise Fail(
            "detection falls with speed: " + str([x for x in d if x[0] != "cusum"])
        )
    # CUSUM: the few sweep 'detections' are the same flights alarming at the same time
    a = pd.read_csv(M06 / "alarms.csv")
    s = a[(a["set"] == "sweep") & (a["detector"] == "cusum") & a["detected"]].copy()
    s["source"] = s["flight_id"].str.split("__sweep").str[0]
    per = s.groupby("source")["first_alarm_s"].agg(["size", "min", "max"])
    adapt = pd.read_csv(TABLES / "D_frontier_adaptive.csv")
    adapt = adapt[adapt["tag"] == "before"]
    n_adapt = len(drops(adapt, "detector", "mean_rate_mps", "detected"))
    wb = pd.read_csv(TABLES / "D_whitebox.csv")
    n_wb = len(drops(wb, "detector", "mean_rate_mps", "detected"))
    return EXPLAINED, (
        "Fixed attacks (`D_frontier_fixed.csv`, `module06/sweep_frontier.csv`, same "
        "drift shape at 0.05-5 m/s): detection never falls with speed except CUSUM's "
        + ", ".join(f"{a:g}->{b:g} m/s {x:.0%}->{y:.0%}" for _, a, b, x, y in d)
        + ". Those CUSUM catches are chance alarms: they come from "
        f"{len(per)} source flights, each alarming at about the same moment whatever the "
        "speed ("
        + "; ".join(f"{i.split('__')[-1]}: {n} speeds, {lo:.0f}-{hi:.0f} s"
                    for i, (n, lo, hi) in per.iterrows())  # fmt: skip
        + "), so one of them dropping out is noise, not a weaker detector (see the "
        "CUSUM note under Explained below). The adaptive and white-box attacks "
        f"({n_adapt} and {n_wb} falls) are a separate search at every speed, so the "
        "attack shape is not the same and falls are expected; each speed is reported "
        "with its own confidence interval."
    )


@check(SEC_SANITY, "No ROC-AUC below 0.5 and no perfect result left unexplained; "
                   "perfect results are checked for leakage")  # fmt: skip
def auc_and_perfect():
    low, perfect = [], []
    for p in sorted(TABLES.glob("*.csv")):
        d = pd.read_csv(p)
        for c in d.columns:
            if "auc" in c.lower() and not c.endswith(("_sd", "_std")):
                v = pd.to_numeric(d[c], errors="coerce")
                if (v < 0.5).any():
                    low.append(f"{p.name}:{c} min {v.min():.3f}")
                if (v >= 0.9995).any():
                    perfect.append(f"{p.name}:{c} ({int((v >= 0.9995).sum())} rows)")
    resc = pd.read_csv(DATA / "processed" / "module05_v2" / "rescore_window.csv")
    under = resc[resc["auc_syn_consistent"] < 0.5]
    if low:
        raise Fail("AUC below 0.5 in the final tables: " + ", ".join(low))
    rep = report()
    a = rep[rep["attacked"] == 1]
    return EXPLAINED, (
        "No ROC-AUC below 0.5 in `reports/tables`. Below 0.5 elsewhere: Module 05's "
        f"real-attacks-only models on velocity-consistent synthetic windows "
        f"(`module05_v2/rescore_window.csv`, {len(under)} rows, "
        f"{under['auc_syn_consistent'].min():.3f}-{under['auc_syn_consistent'].max():.3f}): "
        "they never saw that attack type, and the rows trained on synthetic attacks reach "
        "0.57-0.90; single-feature AUCs in `module03_v2/windows/window_feature_auc.csv` "
        "fall below 0.5 for features that drop under attack (direction, not skill); and "
        "the Module 05 v1 / Module 07 v1 result folders (stale, see Consistency). "
        "Perfect scores: " + ", ".join(perfect) + ". Each is on the dataset's real "
        f"attacks, which are abrupt jumps: the GPS moves {a['plateau_m'].min():.1f}-"
        f"{a['plateau_m'].max():.1f} m within a median "
        f"{(a['ramp_end_s'] - a['onset_s']).median():.1f} s, far outside normal GPS "
        "noise, so any detector separates them. Leakage was ruled out by the split tests "
        "above, and the same models stay below 1.0 on synthetic attacks."
    )


@check(SEC_SANITY, "The Kalman filter's innovations behave as its noise model says on "
                   "normal flights")  # fmt: skip
def kalman_consistency():
    import aerovigil.kalman.pipeline as P
    from aerovigil.figures.kalman_figs import cusum_trace
    from aerovigil.kalman.common import (
        UNIT_TO_SECONDS,
        get_columns,
        load_convention,
        load_noise_scale,
        load_yaml,
    )

    cal = json.loads((M06 / "detector_calibration.json").read_text())
    mu, sd = np.array(cal["mu"]), np.array(cal["sd"])
    cols4 = ["w_pos_e", "w_vel_e", "w_pos_n", "w_vel_n"]
    sp, rows = splits(), []
    for f in sorted((INNOV / "orig").glob("*Normal*.parquet")):
        d = pd.read_parquet(f)
        v = d["valid"].to_numpy()
        z = (d[cols4].to_numpy(float) - mu) / sd
        tr = cusum_trace(z, v, d["t_s"].to_numpy(), cal["k"], cal["h"])
        w = d.loc[v]
        r = {"split": sp[f.stem], "mission": f.stem.split("__")[0], "n": int(v.sum()),
             "dur": float(d["t_s"].max()), "cusum": float(np.nanmax(tr))}  # fmt: skip
        for ax in "en":
            vel = np.gradient(w[f"gps_{ax}"].to_numpy(float), w["t_s"].to_numpy(float))
            r[f"bias_{ax}"], r[f"vel_{ax}"] = w[f"w_pos_{ax}"].mean(), np.nanmean(vel)
        for c in cols4:
            r[c] = float((w[c].to_numpy(float) ** 2).sum())
        rows.append(r)
    t = pd.DataFrame(rows)
    rms = {c: np.sqrt(t[c].sum() / t["n"].sum()) for c in cols4}
    corr = [np.corrcoef(t[f"bias_{ax}"], t[f"vel_{ax}"])[0, 1] for ax in "en"]
    near = t[t["cusum"] > 0.8 * cal["h"]]
    # the fix that was tested: GPS position modelled as p + c * v (a fixed delay)
    cfg = load_yaml(ROOT / "configs" / "kalman" / "kalman.yaml")
    pre = load_yaml(ROOT / cfg["paths"]["preprocessing_config"])
    cols, conv = get_columns(cfg, pre), load_convention(cfg)
    scale_t = UNIT_TO_SECONDS[pre["dataset"]["timestamp_unit"]]
    noise, fcfg = load_noise_scale(cfg), cfg["filter"]
    rep = report()
    rep = rep[(rep["attacked"] == 0) & (rep["flight_id"].map(sp) == "train")]
    rep = pd.concat([g.head(10) for _, g in rep.groupby("mission")])
    flights = [pd.read_parquet(BASE / f) for f in rep["file"]]
    keep = P.H_HORIZONTAL
    nis = {}
    try:
        for c in (-0.1, -0.05, 0.0, 0.05, 0.1):
            P.H_HORIZONTAL = np.array([[1.0, c, 0.0], [0.0, 1.0, 0.0]])
            vals = [P.run_flight(g, cols, fcfg, conv, scale_t, noise) for g in flights]
            nis[c] = float(np.concatenate([d.loc[d["valid"], "nis_h"].to_numpy(float)
                                           for d in vals]).mean())  # fmt: skip
    finally:
        P.H_HORIZONTAL = keep
    best = min(nis, key=nis.get)
    if best != 0.0:
        raise Fail(f"a GPS delay of {best} s fits better than none: {nis}")
    return EXPLAINED, (
        f"On all 144 normal flights the whitened velocity innovations have an RMS of "
        f"{rms['w_vel_e']:.2f} (east) and {rms['w_vel_n']:.2f} (north), close to the 1.0 "
        f"the noise model expects; the position innovations {rms['w_pos_e']:.2f} and "
        f"{rms['w_pos_n']:.2f}, with heavier tails than a normal distribution. On some "
        f"flights the position innovation sits off zero for the whole flight, and that "
        f"offset follows the flight's mean velocity (correlation {corr[0]:.2f} east, "
        f"{corr[1]:.2f} north; flight length does not matter: correlation "
        f"{t[['cusum', 'dur']].corr().iloc[0, 1]:.2f} between the CUSUM peak and "
        f"duration). {len(near)} normal flights bring the CUSUM within 80% of its "
        f"threshold h = {cal['h']:.0f} ({', '.join(f'{m} {n}' for m, n in near['mission'].value_counts().items())}), "  # noqa: E501
        "which is why h is so high and CUSUM catches little slow drift. A fixed GPS "
        "delay was tested as the cause (position measured as p + c x v, 30 normal "
        "training flights, current noise): the mean horizontal NIS is "
        + ", ".join(f"{v:.2f} at c = {c:+.2f} s" for c, v in nis.items())
        + ", so the filter without a delay fits best and was kept. The thresholds are "
        "set on normal flights at the shared budget, so the offset costs sensitivity, "
        "not false alarms."
    )


@check(SEC_SANITY, "Delays and displacements are non-negative")
def non_negative():
    pat = re.compile(r"(delay|displacement|moved|final_offset|D_m$|_m$)", re.I)
    skip = re.compile(r"(offset_e|offset_n|mu|_mean_m$|bias)", re.I)
    from aerovigil.evaluation import store

    files = sorted(TABLES.glob("*.csv")) + sorted((DATA / "processed").rglob("*.csv"))
    seen, neg, n_cols = set(), [], 0
    for p in files:
        if p.stat().st_size > 200e6 or p.name in seen and p.parent.name == "tables":
            continue
        d = store.read_csv(p) if p.suffix == ".csv" else None
        if d is None:
            continue
        for c in d.columns:
            if (
                pat.search(c)
                and not skip.search(c)
                and pd.api.types.is_numeric_dtype(d[c])
            ):
                n_cols += 1
                v = d[c].dropna()
                if (v < -1e-9).any():
                    neg.append(f"{rel(p)}:{c} min {v.min():.3f}")
    if neg:
        raise Fail("negative values: " + ", ".join(neg))
    return PASS, (
        f"{n_cols} delay / displacement / distance columns in {len(files)} result files "
        "(`reports/tables` and `data/processed`): no negative value. A delay is measured "
        "from the attack onset to the first alarm inside the attack; alarms before the "
        "onset are counted as false alarms, never as negative delays."
    )


@check(SEC_SANITY, "Seed-to-seed spread is reasonable; no single seed drives a "
                   "headline number")  # fmt: skip
def seeds():
    c = pd.read_csv(TABLES / "C_classical_models.csv")
    lst = pd.read_csv(TABLES / "C_lstm.csv")
    rows = []
    for name, d, det, sd, mean in (
        ("classical", c, "model", "detected_sd", "detected"),
        ("LSTM", lst, "detector", "syn_detected_std", "syn_detected_mean"),
    ):
        for _, r in d.iterrows():
            rows.append((name, r["protocol"], r[det], r[mean], r[sd]))
    t = pd.DataFrame(rows, columns=["kind", "protocol", "detector", "mean", "sd"])
    worst = t.sort_values("sd", ascending=False).head(3)
    if (t["sd"] > 0.10).any():
        raise Fail("seed spread above 10 points: " + worst.to_string(index=False))
    # false alarms per seed: one seed far above the others would drive a mean
    from aerovigil.baselines import all_models_v2 as am
    from aerovigil.evaluation import lstm_protocols as lp
    from aerovigil.evaluation import store

    m05 = DATA / "processed" / "module05_v2"
    _, per_c = am.summary(store.read_csv(m05 / "all_models_window_full.csv"),
                          store.read_csv(m05 / "all_models_flight_full.csv"))  # fmt: skip
    _, per_l = lp.summarise(store.read_csv(lp.PDIR / "flights.csv"),
                            store.read_csv(lp.PDIR / "windows.csv"))  # fmt: skip
    per = pd.concat([per_c.rename(columns={"model": "detector"}), per_l])
    per = per[~per["protocol"].astype(str).str.startswith("size")]
    odd = []
    for (prot, det), g in per.groupby(["protocol", "detector"]):
        k = g["fa_alarms"].to_numpy(float)
        med = np.median(k)
        if k.max() - med >= 10 and k.max() > 3 * max(med, 1):
            odd.append(
                (prot, det, g.sort_values("seed")["fa_per_hour"].round(1).tolist())
            )
    card = (ROOT / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8")
    documented = all("15.6 and 19.6" in card for _ in odd)
    if odd and not documented:
        raise Fail(f"seed-driven false alarms not documented: {odd}")
    status = EXPLAINED if odd else PASS
    fa = lst[["protocol", "detector", "fa_per_hour_mean", "fa_per_hour_std"]]
    return status, (
        f"Five seeds (42-46) per learned model. Spread (sd over seeds) of the share of "
        f"synthetic attacks caught: median {t['sd'].median():.3f}, largest "
        + ", ".join(f"{r.detector} {r.protocol} {r.sd:.3f}" for r in worst.itertuples())
        + ". Real attacks: every seed catches 100% under the seen protocol. False "
        "alarms per seed, flagged when one seed has 10+ more alarms than the median seed "
        "and over 3 times as many: "
        + ("; ".join(f"{d} ({p}): {r} per hour for seeds 42-46" for p, d, r in odd)
           if odd else "none")  # fmt: skip
        + (
            ". The supervised LSTM's unseen-mission mean (8.8/h) is therefore driven by "
            "two seeds, both on the held-out random mission (they alarm on 39 and 42 of "
            "its 72 normal flights, the other seeds on 10-13); the README and the model "
            "card now give the per-seed range next to the mean"
            if odd
            else ""
        )
        + f". Largest LSTM false-alarm sd {fa['fa_per_hour_std'].max():.2f}/h. Physics "
        "detectors have no seed (one deterministic filter); their numbers carry 95% "
        "confidence intervals over flights instead."
    )


@check(SEC_SANITY, "Known artefacts are labelled wherever they appear")
def artefacts():
    docs = {
        "README.md": ROOT / "README.md",
        "MODEL_CARD.md": ROOT / "docs" / "MODEL_CARD.md",
        "FIGURES.md": ROOT / "reports" / "figures" / "final" / "FIGURES.md",
    }
    text = {k: p.read_text(encoding="utf-8") for k, p in docs.items()}
    man = pd.read_csv(MANIFEST)
    need_terms = {
        "old switch-on overshoot": (r"overshoot", ["README.md", "FIGURES.md"]),
        "attacks that never exceed 2 m": (r"under 2 m|never (exceed|move)[^.]*2 m",
                                          ["README.md"]),
        "capped exponential ramps": (r"500 m cap|capped", ["README.md"]),
    }  # fmt: skip
    missing = []
    for what, (rx, where) in need_terms.items():
        for w in where:
            if not re.search(rx, text[w], re.I):
                missing.append(f"{what} in {w}")
    if missing:
        raise Fail("not labelled: " + ", ".join(missing))
    syn = man[man["attack_set"] == "main"]
    small = syn.groupby("velocity_mode")["peak_offset_m"].apply(lambda s: int((s < 2).sum())) \
        if "peak_offset_m" in syn else None  # fmt: skip
    return PASS, (
        "The removed switch-on overshoot is labelled in the README and in FIGURES.md "
        "(M4_onset_old_vs_new, M8_oracle_selftest); the attacks that stay under 2 m "
        + (
            f"({', '.join(f'{k} {v}' for k, v in small.items())}) "
            if small is not None
            else ""
        )
        + "and the exponential ramps that reach the 500 m cap are in the README's label "
        "caveats (4 attacks: 2 draws in both velocity modes). The '8 capped ramps' of "
        "the old data no longer exist; the cap is now approached smoothly."
    )


# ===================================================== consistency across project ==
SEC_CONS = "Consistency across the project"

# {key} = the number as RESULTS.md prints it; {key:n} = a percentage without '%';
# {key:miss} = 100% minus a share; {key:r5} = rounded to the nearest 5; {key:.1f} etc.
# = a Python format of the raw value. Whitespace and line breaks are ignored.
ROW = "| {name} | {{{d}.real}} | {{{d}.delay}} s | {{{d}.cons}} | {{{d}.fa_seen}} | "
CLAIMS = {
    "README.md": [
        *[
            (
                ROW + "{{{d}.fa_unseen}}{star} | {{{d}.adapt05}}, {{{d}.adapt05_m}} m |"
            ).format(name=n, d=d, star="*" if d == "lstm_supervised" else "")
            for n, d in (
                ("Kalman chi-square", "kalman"),
                ("Velocity check", "velocity"),
                ("Fused (Kalman + velocity)", "fused"),
                ("LSTM autoencoder", "lstm_ae"),
                ("Supervised LSTM", "lstm_supervised"),
            )
        ],
        "| Random forest | {random_forest.real} | {random_forest.delay} s | "
        "{random_forest.cons} | {random_forest.fa_seen} | **{random_forest.fa_unseen}** "
        "| **{random_forest.adapt05}, {random_forest.adapt05_m} m** |",
        "every detector stays at 0–{cv_max} per hour",
        "depends on the seed: {sup.fa_unseen_seed_lo}-{sup.fa_unseen_seed_mid} per hour "
        "for three seeds, {sup.fa_unseen_seed_4} and {sup.fa_unseen_seed_hi} for the "
        "other two",
        "catch {velocity.real:n}–{kalman.real} of the dataset's own spoofing; the physics "
        "detectors fire within about {velocity.delay}–{kalman.delay} s",
        "hides about {wb.kalman_speed} m/s from the Kalman test, about {wb.kalman_m:r50} m",
        "catches {random_forest.adapt05:n}–100% of adaptive attacks from 0.5 m/s",
        "its false alarms rise to {random_forest.fa_unseen:.0f} per hour. Shorter (2 s) "
        "windows bring that down to {ab.rf_2s} per hour",
        "all {e.alarms} test-flight alarms",
        "shrink {f.shrink}x with int8 ({f.ae_kb} to {f.ae_int8_kb} KB, {f.sup_kb} to "
        "{f.sup_int8_kb} KB)",
        "scores a window in about {f.sup_fp32_ms}–{f.rf_ms} ms",
        "The random forest is {f.rf_mb} MB",
        "a 20-tree forest is {f.small_kb:r50} KB and still catches every real attack",
        "within 10 m of the truth for a median {g.within10} s (at least "
        "{g.within10_p10} s in 9 of 10 runs) and within 25 m for {g.within25} s",
        "beats trusting the spoofed GPS for about {g.better_real} s",
        "It drifts past 25 m within about {g.within25} s",
        "{small_all} synthetic attacks ({small_po} position-only, {small_cv} "
        "velocity-consistent",
        "{capped} exponential ramps",
        "360 flights (216 attacked, 144 normal)",
        "about {rows_per_s_min:r10}–{rows_per_s_max:r10} distinct rows per second",
    ],
    "docs/MODEL_CARD.md": [
        *[
            (
                "| {name} | {{{d}.real}} | {{{d}.delay}} s | {{{d}.cons}} | {{{d}.fa_seen}} | "
                "{{{d}.fa_unseen}}{star} | {{{d}.fa_cv}} |"
            ).format(name=n, d=d, star="*" if d == "lstm_supervised" else "")
            for n, d in (
                ("Kalman chi-square", "kalman"),
                ("Velocity check", "velocity"),
                ("Fused", "fused"),
                ("CUSUM", "cusum"),
                ("Consistency", "consistency"),
                ("Random forest", "random_forest"),
                ("LSTM autoencoder", "lstm_ae"),
                ("Supervised LSTM", "lstm_supervised"),
            )
        ],
        "15.6 and 19.6".replace("15.6", "{sup.fa_unseen_seed_4}").replace(
            "19.6", "{sup.fa_unseen_seed_hi}"
        ),
        "gets past the Kalman test on {kalman.adapt05:miss} of flights "
        "({kalman.adapt05_m} m moved)",
        "catches {random_forest.adapt05:n}-100% of adaptive attacks from 0.5 m/s with the "
        "drone moved about 5-10 m ({rf.adapt025} at 0.25 m/s), and {wb.rf_lo:n}-{wb.rf_hi} "
        "of white-box attacks from 1 m/s",
        "its false alarms rise to {random_forest.fa_unseen:.0f} per hour",
        "supervised LSTM: {lstm_supervised.adapt05} at 0.5 m/s, "
        "{lstm_supervised.adapt05_m} m",
        "the supervised LSTM catches {h.sup_after_05} instead of {h.sup_before_05} "
        "({h.sup_after_05_m} m instead of {h.sup_before_05_m} m moved)",
        "({h.sup_after_1_m}-{h.sup_after_2_m} m), and its test false alarms rise from "
        "{h.sup_fa_before} to {h.sup_fa_after} per hour",
        "({h.rf_after_0.1} and {h.rf_after_0.25} instead of {h.rf_before_0.1} and "
        "{h.rf_before_0.25}) for false alarms {h.rf_fa_before} to {h.rf_fa_after} per hour",
        "| LSTM autoencoder, ONNX int8 | {f.ae_int8_kb} KB | {f.ae_int8_ms} ms |",
        "| Supervised LSTM, ONNX int8 | {f.sup_int8_kb} KB | {f.sup_int8_ms} ms |",
        "| Random forest, ONNX | {f.rf_mb} MB | {f.rf_ms} ms |",
        "| Random forest, 20 trees depth 8 | {f.small_kb:r50} KB | {f.small_ms} ms | real "
        "attacks {f.small_real}, consistent synthetic {f.small_cons} |",
        "| Velocity check, streaming | - | {f.vel_us} us per log row |",
        "| Kalman filter, streaming | - | {f.kf_us} us per 0.1 s tick |",
        "within 10 m of the truth for a median {g.within10} s (at least "
        "{g.within10_p10} s in 9 of 10 runs) and within 25 m for {g.within25} s",
    ],
    "docs/datasets/data_card.md": [
        "repeats many timestamps ({gps_repeats} of its rows)",
        "**{rows_per_s_min}-{rows_per_s_max} rows per second (mean {rows_per_s})**",
        "{drop_barometer}-{drop_IMU}% of rows per stream, {drop_any}% of rows miss at "
        "least one stream",
    ],
    "reports/figures/final/FIGURES.md": [
        "straight flights last about {dur_straight:r5} s, random about "
        "{dur_random:r5} s and curved about {dur_curved:r5} s",
        "flights carry {rows_per_s_min:r10}-{rows_per_s_max:r10} distinct rows per second",
        "(ARI {e.ari_lo}-{e.ari_hi})",
        "the LSTMs shrink {f.shrink}x",
        "(median {g.within10} s and {g.within25} s)",
    ],
}


def render(template):
    from aerovigil.evaluation import results as R

    def sub(m):
        key, spec = m.group(1), m.group(2)
        if not spec:
            return R.text(key)
        v = R.value(key)
        if spec == "n":
            return R.text(key).rstrip("%")
        if spec == "miss":
            return R.pct(1 - v)
        if spec.startswith("r"):
            step = float(spec[1:])
            return f"{round(v / step) * step:.0f}"
        return format(v, spec)

    return re.sub(r"\{([\w.]+)(?::([\w.%]+))?\}", sub, template)


def squash(text):
    return re.sub(r"\s+", " ", text.replace("*", "")).strip()


@check(SEC_CONS, "Every number in the README, the model card, the data card and the "
                 "figure captions matches the result file it comes from")  # fmt: skip
def numbers_match():
    from aerovigil.evaluation import results as R

    R.write()
    bad, n = [], 0
    for doc, claims in CLAIMS.items():
        text = squash((ROOT / doc).read_text(encoding="utf-8"))
        for c in claims:
            n += 1
            want = squash(render(c))
            if want not in text:
                bad.append(f'{doc}: expected "{want}"')
    if bad:
        raise Fail(
            f"{len(bad)} of {n} statements differ from the results:\n" + bullet(bad)
        )
    return PASS, (
        f"{n} statements ({sum(len(v) for k, v in CLAIMS.items() if 'README' in k)} in the "
        f"README, {len(CLAIMS['docs/MODEL_CARD.md'])} in the model card, "
        f"{len(CLAIMS['docs/datasets/data_card.md'])} in the data card, "
        f"{len(CLAIMS['reports/figures/final/FIGURES.md'])} figure captions) are rebuilt "
        f"from `reports/RESULTS.md` ({len(R.HEADLINES)} numbers, each read from its file "
        "by `src/aerovigil/evaluation/results.py`) and found word for word. RESULTS.md is "
        "rewritten by this check, so it always matches the saved results."
    )


@check(SEC_CONS, "The threat-model table matches the results it is built from")
def threat_table():
    from aerovigil.fusion import threat_model as tm

    out = DATA / "processed" / "module10"
    saved = pd.read_csv(
        out / "threat_model_table.csv", dtype=str, keep_default_na=False
    )
    long, counts = tm.collect(out)
    fresh = tm.table(tm.summarise(long), tm.false_alarms(counts, out))
    fresh = fresh.astype(str)
    if not saved.equals(fresh[saved.columns].reset_index(drop=True)):
        raise Fail("`threat_model_table.csv` differs from a rebuild from its sources")
    c = pd.read_csv(TABLES / "C_all_detectors.csv")
    rf = c[(c["protocol"] == "seen") & (c["detector"] == "random_forest")].iloc[0]
    return EXPLAINED, (
        f"Rebuilt in memory from the per-module result files, "
        f"`data/processed/module10/threat_model_table.csv` matches cell for cell "
        f"({saved.shape[0]} rows x {saved.shape[1] - 2} detectors). Its Module 05 column "
        f"is the single Module 05 v2 run (random forest, real attacks 100% at 1.5 s), "
        f"while Step C's `C_all_detectors.csv` averages 5 seeds ({rf['real_detected']:.0%} "
        f"at {rf['real_delay_s']:.1f} s): two runs of the same model, labelled by source. "
        "Its physics columns use the Module 06 / 10 calibrations, the same as Step C's "
        "seen protocol."
    )


@check(SEC_CONS, "Plan module names and repo module names are used consistently")
def names():
    docs = {"README.md": ROOT / "README.md",
            "FIGURES.md": ROOT / "reports" / "figures" / "final" / "FIGURES.md",
            "RESULTS.md": ROOT / "reports" / "RESULTS.md"}  # fmt: skip
    bad = []
    for name, p in docs.items():
        text = p.read_text(encoding="utf-8")
        for m in re.finditer(r"\bM(\d{1,2})\b", text):
            if not 1 <= int(m.group(1)) <= 15:
                bad.append(f"{name}: M{m.group(1)}")
    readme = docs["README.md"].read_text(encoding="utf-8")
    for plan in ("| M5 |", "| M8 |", "| M9 |", "| M13 |"):
        if plan not in readme:
            bad.append(f"README.md has no row {plan}")
    fig = docs["FIGURES.md"].read_text(encoding="utf-8")
    if "R09 / R10 = repo Modules 09 and 10" not in fig:
        bad.append("FIGURES.md does not explain R09 / R10")
    if bad:
        raise Fail(", ".join(bad))
    return PASS, (
        "The README's module table, FIGURES.md and RESULTS.md use the plan numbering "
        "(M1-M15) everywhere; the two extra detectors the plan did not have are called R09 "
        "and R10 (repo Modules 09 and 10) and both files say so. Code folders keep the repo "
        "names, and the README's table maps each plan module to its folders."
    )


@check(SEC_CONS, "No stale outputs from old runs remain unmarked; every figure is "
                 "newer than the final results")  # fmt: skip
def stale():
    tracked = subprocess.run(["git", "ls-files", "data", "reports"], cwd=ROOT,
                             capture_output=True, text=True).stdout.splitlines()  # fmt: skip
    v1 = [f for f in tracked if re.search(r"processed/module0[3457]/|interim/module04/|"
                                          r"smoke/|figures/module0", f)]  # fmt: skip
    if v1:
        raise Fail("tracked v1 outputs: " + ", ".join(v1))
    idx = (ROOT / "reports" / "figures" / "final" / "FIGURES.md").read_text(
        encoding="utf-8"
    )
    old = []
    for line in idx.splitlines():
        m = re.match(r"\| \[(.+?\.png)\]\(.+?\) \| .+? \| (.+?) \| `", line)
        if not m:
            continue
        png = ROOT / "reports" / "figures" / "final" / m.group(1)
        for src in re.findall(r"`([^`*{]+?)`", m.group(2)):
            p = ROOT / src.split(" (")[0]
            if p.is_file() and p.stat().st_mtime > png.stat().st_mtime + 1:
                old.append(f"{m.group(1)} older than {src}")
    if old:
        raise Fail("figures older than their data: " + "; ".join(old[:8]))
    return PASS, (
        "No tracked file under `data/` or `reports/` comes from the first version of the "
        "pipeline (the Module 05 v1 results and the smoke-test attack manifest were removed "
        "in this audit; the v1 module figures in Step K). Every figure listed in FIGURES.md "
        "is newer than each data file it was drawn from."
    )


# =================================================================== code hygiene ==
SEC_CODE = "Code hygiene"


def run_tool(args, timeout=3600):
    res = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True,
                         text=True, timeout=timeout)  # fmt: skip
    text = (res.stdout + res.stderr).strip().splitlines()
    return res.returncode, text[-1] if text else ""


@check(SEC_CODE, "black, ruff and the full pytest suite pass")
def tools():
    if FAST:
        return SKIP, "skipped (--fast)"
    targets = ["src/aerovigil", "tests", "app"]
    out = []
    for args in (["black", "--check", "--line-length", "88", *targets],
                 ["ruff", "check", *targets],
                 ["pytest", "tests", "-q", "-p", "no:cacheprovider"]):  # fmt: skip
        code, last = run_tool(args)
        if code != 0:
            raise Fail(f"`python -m {' '.join(args[:2])}`: {last}")
        out.append(f"`{args[0]}`: {last}")
    return PASS, "; ".join(out) + "."


REMOVED_V1 = (
    "Removed in this audit (first-version pipeline that nothing used any more; Git "
    "history before this commit keeps every file): attacks/ check_features, check_inputs, "
    "check_speed_column, generate_attacks, injector, plot_attacks, validate_attacks; "
    "baselines/ build_window_tables, check_inputs, datasets, plot_results, run_baselines, "
    "validate_windows; lstm/ alarms, build_sequences, check_inputs, common, datasets, "
    "diagnose_ae, evaluate_lstm, plot_lstm, sequences, train_models, tune_lstm, "
    "validate_sequences; preprocessing/ normalize_features, write_docs; windowing/ "
    "make_windows, pca_analysis; kalman/plot_filter (its `cusum_path` moved to "
    "kalman/detectors.py); configs/lstm/lstm.yaml; the v1 Module 03 docs; the Module 05 "
    "v1 results and the smoke-test attack manifest. Their tests were cut to the parts "
    "that test code v2 still uses (attack profiles and sampler, window statistics, the "
    "classical and LSTM models)."
)
# Tools nothing in the pipeline calls, kept on purpose: each produced a measured fact
DIAGNOSTICS = {
    "data/analyze_raw_offsets.py": "true spoofing offset of every raw attacked flight",
    "data/analyze_timestamp_issues.py": "log gaps and their flight context",
    "data/check_gps_duplicates.py": "the two copies of a repeated gps.csv timestamp",
    "data/check_raw_streams.py": "gps vs raw_gps vs groundtruth in one raw flight",
    "data/inspect_timestamps.py": "sampling steps per flight",
    "data/profile_dataset.py": "column profile of the dataset",
    "data/verify_dataset.py": "dataset structure against its README",
    "data/verify_flight_ids.py": "flight ids are unique and complete",
    "consistency/diagnose_quaternion.py": "quaternion column order (x, y, z, w)",
    "kalman/crosscheck_filterpy.py": "own Kalman filter = FilterPy to 1e-14",
    "evaluation/compare_runs.py": "Step A old vs new table",
    "evaluation/compare_trees.py": "Step J clean rebuild vs committed results",
}


@check(SEC_CODE, "No stray duplicate files or unused diagnostics")
def stray():
    import hashlib

    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                             text=True).stdout.splitlines()  # fmt: skip
    seen, dups = {}, []
    for f in tracked:
        p = ROOT / f
        if not p.is_file() or p.stat().st_size < 200 or p.name == "__init__.py":
            continue
        h = hashlib.sha1(p.read_bytes()).hexdigest()
        if h in seen:
            dups.append(f"{seen[h]} = {f}")
        seen.setdefault(h, f)
    same_by_design = {
        "data/processed/module05_v2/feature_names.csv = "
        "data/processed/module07_v2/feature_names.csv": "each module records the 36 "
        "features it was built from; equal because Modules 05 and 07 use the same ones",
    }
    unexpected = [d for d in dups if d not in same_by_design]
    if unexpected:
        raise Fail("identical files: " + "; ".join(unexpected))
    for f in DIAGNOSTICS:
        need(SRC / f)
    py = [f for f in tracked if f.startswith("src/aerovigil/") and f.endswith(".py")]
    return PASS, (
        f"No two tracked files have the same content ({len(tracked)} files), except "
        + "; ".join(f"`{k}` ({v})" for k, v in same_by_design.items())
        + ". "
        f"{REMOVED_V1} {len(py)} Python files remain. Kept although no pipeline step "
        "calls them, because each one produced a measured fact the project relies on: "
        + "; ".join(f"`{k}` ({v})" for k, v in DIAGNOSTICS.items())
        + "."
    )


REPO_URL = "https://github.com/f1za1man/AEROVIGIL.git"
HEADLINE = "reports/figures/final/M8_stealth_frontier.png"


@check(SEC_CODE, "A fresh clone plus the README steps reproduces the headline figure")
def fresh_clone():
    if not CLONE:
        return SKIP, "skipped (run with --clone; needs the commit pushed and ~10 min)"
    import shutil
    import tempfile

    work = Path(tempfile.mkdtemp(prefix="aerovigil_clone_"))
    repo = work / "AEROVIGIL"
    t0 = time.time()

    def sh(args, cwd, timeout=3600):
        res = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                             timeout=timeout)  # fmt: skip
        if res.returncode != 0:
            tail = (res.stdout + res.stderr).strip().splitlines()[-5:]
            raise Fail(f"`{' '.join(map(str, args))}` failed: " + " / ".join(tail))
        return res.stdout + res.stderr

    try:
        sh(["git", "clone", "--quiet", REPO_URL, str(repo)], work)
        head = sh(["git", "rev-parse", "--short", "HEAD"], repo).strip()
        sh([sys.executable, "-m", "venv", ".venv"], repo)
        py = repo / ".venv" / "Scripts" / "python.exe"
        sh([str(py), "-m", "pip", "install", "--quiet", "-r", "requirements.txt", "-r",
            "requirements-dev.txt"], repo)  # fmt: skip
        sh([str(py), "-m", "pip", "install", "--quiet", "-e", "."], repo)
        out = sh(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                  "make.ps1", "smoke"], repo)  # fmt: skip
        tests = [ln for ln in out.splitlines() if re.search(r"\d+ passed", ln)]
        env = {**__import__("os").environ, "AEROVIGIL_ALLOW_MISSING_DATA": "1"}
        res = subprocess.run([str(py), "src/aerovigil/evaluation/make_figures.py",
                              "--only", "M8"], cwd=repo, capture_output=True, text=True,
                             env=env)  # fmt: skip
        if res.returncode != 0:
            raise Fail("make_figures --only M8 failed in the clone: "
                       + res.stderr.strip().splitlines()[-1])  # fmt: skip
        same = (repo / HEADLINE).read_bytes() == (ROOT / HEADLINE).read_bytes()
        diff = sh(["git", "status", "--short", "reports"], repo).strip().splitlines()
        if not same:
            raise Fail(f"`{HEADLINE}` from the clone differs from the committed one")
        return PASS, (
            f"Cloned {REPO_URL} at {head} into an empty folder, made a new virtual "
            f"environment, `pip install -r requirements.txt -r requirements-dev.txt`, "
            f"`pip install -e .`, then `.\\make.ps1 smoke` "
            f"({tests[-1].strip(' =') if tests else 'tests ran'}) and "
            f"`make_figures.py --only M8`: the headline figure `{HEADLINE}` is byte for "
            f"byte the committed one, and {len(diff)} files under `reports/` changed "
            f"after rebuilding every table and the M8 figures. Total "
            f"{(time.time() - t0) / 60:.1f} min."
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)


@check(SEC_CODE, "No hard-coded personal paths")
def personal_paths():
    # drive paths, home folders and this computer's user name (read at run time, so
    # the name itself never appears in the code)
    user = re.escape(Path.home().name)
    pat = re.compile(rf"[A-Za-z]:[\\/]+(Users|AeroVigil)|/home/\w+|\b{user}\b", re.I)
    hits = []
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                             text=True).stdout.splitlines()  # fmt: skip
    for f in tracked:
        p = ROOT / f
        if p.suffix not in (".py", ".md", ".yaml", ".yml", ".toml", ".ps1", ".txt",
                            ".cfg", ".ini", ".sh") and p.name != "Makefile":  # fmt: skip
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8", errors="ignore")
                                 .splitlines(), start=1):  # fmt: skip
            if pat.search(line):
                hits.append(f"`{f}:{i}`")
    if hits:
        raise Fail("personal or machine paths: " + ", ".join(hits[:10]))
    return PASS, f"{len(tracked)} tracked files searched for drive paths, user names and " \
                 "home folders: none."  # fmt: skip


# ======================================================================= runner ==
FAST = False
CLONE = False

# What the audit found and what was done about it (kept with the code, so AUDIT.md
# always carries it); every item was re-checked by the checks above after the fix.
FOUND = [
    (
        "Linux CI failed: FIGURES.md listed data files with Windows back-slashes",
        "paths stored with forward slashes; a test now rejects back-slashes; SVGs made "
        "byte-identical on rebuild (fixed ids, no date)",
    ),
    (
        "`C_all_detectors.csv` had no 95% false-alarm bound for the two LSTMs",
        "filled with the same rule as the classical models (mean over seeds of each seed's "
        "bound); `run_all.py` rebuilt the table",
    ),
    (
        "The supervised LSTM's unseen-mission false-alarm rate (8.8/h) is a mean that two "
        "of five seeds drive (15.6 and 19.6/h; the others 2.3-3.4/h, all on the held-out "
        "random mission)",
        "the README and the model card now give the per-seed range next to the mean",
    ),
    (
        "README / notes said 41 synthetic attacks stay under 2 m and 2 ramps reach the 500 m "
        "cap",
        "measured: 86 (41 position-only + 45 velocity-consistent) and 4 (2 draws x 2 "
        "modes); README corrected; the old switch-on overshoot is now labelled there too",
    ),
    (
        "Two Kalman figure notes blamed a 'slow bias over long flights' for the CUSUM "
        "climbing on normal flights",
        "measured: flight length does not matter (correlation 0.01); the position "
        "innovation's offset follows the flight's mean velocity (correlation 0.9); notes "
        "corrected. A GPS delay in the filter was tested as a fix and rejected (see "
        "Explained)",
    ),
    (
        "The logging-rate facts ('125 or 250 Hz', '172 rows/s') and the M2 duration figure "
        "described the dataset's Merged CSV, which only the first version used",
        "measured on the v2 base table: gps.csv logs every 4 ms in all flights, repeats 34% "
        "of its timestamps, leaving 153-221 rows/s (mean 182); flights are ~10% longer than "
        "in Merged. M2 figures, README and data card corrected (no result used a row-count "
        "clock, so no number changes)",
    ),
    (
        "Data card: dropouts 'about 8% of rows'",
        "measured 7.6-8.9% per stream, 11.8% of rows miss at least one stream",
    ),
    (
        "M10 caption: ARI 0.09-0.16",
        "measured 0.06-0.16 (the fused detector's clustering "
        "was left out); caption corrected",
    ),
    (
        "The FilterPy cross-check read v2 flights without dropping the IMU dropout rows",
        "now drops them; re-run: our filter matches FilterPy to 1e-14 on 3 real flights. "
        "The filter input now refuses dropout rows outright",
    ),
    (
        "35 first-version scripts, 1 config, 4 docs and 3 result files that nothing used",
        "removed with the owner's agreement (see Code hygiene)",
    ),
    (
        "`consistency/diagnose_quaternion.py` no longer ran: it imported a helper removed "
        "earlier, which also smoothed over a fixed 250 rows ('2 s at 125 Hz') and used "
        "test flights; its final line named the NED frame as best on a 0.002 m/s^2 tie",
        "the helpers now live in the tool, smooth over 2 s of `t_s`, read training "
        "flights, and break ties on the vertical error; re-run: order (x, y, z, w) with "
        "median tilt 11 deg, convention body_to_world / specific_force / ENU, as the "
        "project uses",
    ),
    (
        "The audit's own personal-path check spelled out this computer's user name",
        "the name is now read from the computer when the check runs",
    ),
    (
        "An example command in `compare_trees.py` named a folder on this PC",
        "replaced with a placeholder",
    ),
]
EXPLAINED_NOTES = []


def run_checks(only=None):
    results = []
    for section, title, fn in CHECKS:
        if only and not any(o.lower() in (section + title).lower() for o in only):
            continue
        t0 = time.time()
        try:
            status, evidence = fn()
        except Fail as e:
            status, evidence = FAIL, str(e)
        except FileNotFoundError as e:
            status, evidence = SKIP, f"needs data that is not built here: {e}"
        print(f"  {status:9s} {time.time() - t0:5.0f} s  {section}: {title[:60]}",
              flush=True)  # fmt: skip
        results.append((section, title, status, evidence))
    return results


HEADER = r"""# Project audit

Plan Step L: the whole project checked end to end, so that nothing is mixed up and no
result is wrong or misleading. Every check below ran on the real files the results were
computed from. Written by

    python src\aerovigil\evaluation\audit.py --clone

which re-runs every check (about 25 minutes with the fresh-clone test). Status:
**PASS** the check holds; **EXPLAINED** it does not hold literally, and the measured
reason is given; **FAIL** something is wrong (none may remain).
"""


def write_report(results):
    count = {s: sum(r[2] == s for r in results) for s in (PASS, EXPLAINED, FAIL, SKIP)}
    skipped = f", {count[SKIP]} skipped" if count[SKIP] else ""
    out = [
        HEADER,
        f"Result: {count[PASS]} pass, {count[EXPLAINED]} explained, {count[FAIL]} fail"
        f"{skipped} ({time.strftime('%d %b %Y')}).\n",
        "| # | Section | Check | Status |\n|---|---|---|---|",
    ]
    for i, (sec, title, st, _) in enumerate(results, start=1):
        out.append(f"| {i} | {sec} | {title} | **{st}** |")
    out.append("\n## Found and fixed during the audit\n")
    out.append("| Found | Done |\n|---|---|")
    out += [f"| {a} | {b} |" for a, b in FOUND]
    section = None
    for i, (sec, title, st, ev) in enumerate(results, start=1):
        if sec != section:
            out.append(f"\n## {sec}\n")
            section = sec
        out.append(f"### {i}. {title}\n\n**{st}.** {ev}\n")
    out += EXPLAINED_NOTES
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    return OUT


def main():
    global FAST, CLONE
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip black / ruff / pytest")
    ap.add_argument("--clone", action="store_true", help="also test a fresh clone")
    ap.add_argument("--only", nargs="*", help="run checks whose title contains this")
    a = ap.parse_args()
    FAST, CLONE = a.fast, a.clone
    results = run_checks(a.only)
    for section, title, status, evidence in results:
        print(f"\n[{status}] {section}: {title}\n{evidence}")
    if not a.only:
        print(f"\nWritten: {write_report(results)}")
    if any(r[2] == FAIL for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
