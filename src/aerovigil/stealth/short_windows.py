r"""Plan M8 (Step D follow-up): the 2 s window random forest against the smart attacker.

The window-length ablation (Step C, reports/tables/C_ablations.csv) found that 2 s
windows cut the random forest's false alarms on unseen missions from 22 to 0.84 per
hour. That forest was never attacked: Step D attacked only the 5 s, seen-mission
forest. This script attacks the 2 s forest with Step D's own tools, unchanged:

    rf2_seen     2 s windows (1 s hop), trained on all three missions (seen protocol)
    rf2_unseen   2 s windows, leave-one-mission-out: every flight is judged by the
                 forest that never saw its mission (three forests per seed)

Both are the ablation's own models (Step B's tuned setting per protocol, five seeds),
refitted here and checked against the ablation's saved thresholds. Scoring is Step D's
shared scorer: alarm at the end of every window above the threshold, 10 s refractory,
an alarm counts only while the attack is on.

Stages (each saves its results; with no option all run in order):
    fit       fit and cache the 20 forests (data/processed/stealth/models/rf2_*)
    fixed     real, synthetic and drift-sweep attacks on the test flights; a self-test
              against the ablation's own verdicts; false alarms on the clean test
              flights and, for rf2_unseen, on all 144 normal flights (as the ablation)
    search    Module 08's black-box hill climber against each detector (seed 42),
              practising on 5 validation flights. Per speed the attacker keeps, on
              the practice flights, the best of its own winner, Module 08's winner and
              every Step D detector's winner (a stronger attacker than Step D's)
    exam      the winners on the 21 clean test flights, all five seeds
    whitebox  every candidate (all winners x 4 bearings + a plain drift) on every
              test flight; the 2 s forests and Step D's 5 s forest (seed 42) face the
              same candidates. Plus the free attacker: the largest hidden speed
              multiple of each detector's free winner, per flight (bisection)

Writes data/processed/stealth/short/* and reports/tables/D_short_*.csv

Usage:
    python src\aerovigil\stealth\short_windows.py                    (everything)
    python src\aerovigil\stealth\short_windows.py --stage fit
    python src\aerovigil\stealth\short_windows.py --stage search --detector rf2_unseen
    python src\aerovigil\stealth\short_windows.py --stage whitebox --part 1/3
    python src\aerovigil\stealth\short_windows.py --stage whitebox --merge
    python src\aerovigil\stealth\short_windows.py --stage fixed --limit 3   (smoke)
"""

import argparse
import gc
import json
import time

import joblib
import numpy as np
import pandas as pd

from aerovigil.adaptive import search as m08
from aerovigil.adaptive.profile import DEFAULT, clip, describe, profile_fn, to_unit
from aerovigil.baselines import all_models_v2 as am
from aerovigil.baselines.build_window_tables_v2 import flight_windows
from aerovigil.evaluation import ablations as ab
from aerovigil.evaluation import physics_protocols as pp
from aerovigil.evaluation import store
from aerovigil.evaluation.metrics import poisson_upper
from aerovigil.stealth import adaptive as A
from aerovigil.stealth import detectors as D
from aerovigil.stealth import frontier as F
from aerovigil.stealth import whitebox as W

SECONDS, HOP = ab.WINDOWS["window_2s"]
WDIR = ab.OUT / "windows_window_2s"
OUT = D.OUT / "short"
ADIR = OUT / "adaptive"
NAMES = ("rf2_seen", "rf2_unseen")
REF = "random_forest"  # Step D's 5 s seen forest, for comparison
TABLES = D.ROOT / "reports" / "tables"
T_FIXED = TABLES / "D_short_frontier_fixed.csv"
T_ADAPT = TABLES / "D_short_frontier_adaptive.csv"
T_WHITE = TABLES / "D_short_whitebox.csv"
T_FREE = TABLES / "D_short_whitebox_free.csv"
T_CHECK = TABLES / "D_short_selftest.csv"


# ------------------------------------------------------------------ models --


def tag_of(protocol):
    return "seen" if protocol == "seen" else f"unseen_{protocol.split('_', 1)[1]}"


def saved_threshold(protocol, seed):
    r = pd.read_csv(ab.OUT / "ablation_runs.csv")
    r = r[(r["config"] == "window_2s") & (r["model"] == "random_forest")
          & (r["protocol"] == protocol) & (r["seed"] == seed)]  # fmt: skip
    return float(r["threshold"].iloc[0]) if len(r) else np.nan


_DATA = {}


def window_tables():
    if "orig" not in _DATA:
        _DATA["orig"], _DATA["syn"] = am.load(WDIR)
    return _DATA["orig"], _DATA["syn"]


def fit_rf2(protocol, seed):
    """The ablation's 2 s forest for one protocol ("seen" or "mission_<m>") and seed,
    cached; its threshold must equal the one the ablation saved."""
    path = D.MODELS / f"rf2_{tag_of(protocol)}_s{seed}.joblib"
    if path.is_file():
        d = joblib.load(path)
        return d["model"], d["threshold"], d["cols"]
    orig, syn = window_tables()
    cols = am.feature_columns(orig)
    held = None if protocol == "seen" else protocol.split("_", 1)[1]
    tr, _, clean_va, _, _ = am.protocol_sets(
        orig, syn, held, "seen" if held is None else "mission"
    )
    params = ab.tuned_params()[(protocol, "random_forest")]
    model = am.fit("random_forest", params, tr, cols, seed)
    saved_hop = am.STEP_S
    am.STEP_S = HOP  # the clean pool's hours: one hop per window, as the ablation
    try:
        pool = am.clean_pool("random_forest", params, tr, clean_va, model, cols, seed)
        thr, hours, allowed = am.threshold_for(pool)
    finally:
        am.STEP_S = saved_hop
    want = saved_threshold(protocol, seed)
    if not np.isclose(thr, want, rtol=1e-6):
        raise SystemExit(f"rf2 {protocol} seed {seed}: threshold {thr} differs from "
                         f"the ablation's {want}")  # fmt: skip
    D.atomic_write(path, lambda p: joblib.dump({"model": model, "threshold": thr,
                                                "cols": cols, "pool_hours": hours,
                                                "allowed": allowed}, p))  # fmt: skip
    print(f"  fitted rf2 {protocol:16s} seed {seed}   threshold {thr:.4f} "
          f"(ablation {want:.4f})", flush=True)  # fmt: skip
    return model, thr, cols


def protocols_of(name):
    if name == "rf2_seen":
        return ["seen"]
    return [f"mission_{m}" for m in am.MISSIONS]


def fit_all(seeds=D.SEEDS):
    started = time.time()
    for seed in seeds:
        for name in NAMES:
            for protocol in protocols_of(name):
                fit_rf2(protocol, seed)
                gc.collect()
        print(f"  seed {seed} done   [{time.time() - started:.0f} s]", flush=True)


# --------------------------------------------------------------- detectors --


def windows2(fl):
    """The flight's 2 s windows, built once (Step D's Flight builds the 5 s ones)."""
    w = fl.__dict__.get("_windows2")
    if w is None:
        w, _ = flight_windows(fl.normalized, fl.norm.features, {},
                              seconds=SECONDS, step=HOP)  # fmt: skip
        w = w if w is not None else pd.DataFrame()
        fl.__dict__["_windows2"] = w
    return w


def mission_of(fl):
    m = fl.__dict__.get("_mission")
    if m is None:
        m = str(fl.g["mission_type"].iloc[0])
        fl.__dict__["_mission"] = m
    return m


def lighten(fl, keep5=False):
    """Keep only what the forests and the verdict need, so many flights fit in RAM."""
    windows2(fl)
    mission_of(fl)
    if keep5:
        _ = fl.windows
    for k in ("features", "normalized", "filter", "sig", "innovations", "channels",
              "sequences"):  # fmt: skip
        fl.__dict__.pop(k, None)
    fl.g = None
    return fl


class Forest2(D.RandomForest):
    """Step D's random forest scorer on 2 s windows."""

    def window_scores(self, fl):
        w = windows2(fl)
        if not len(w):
            return np.zeros(0), np.zeros(0)
        return w["window_end_s"].to_numpy(float), am.score(
            "random_forest", self.model, w, self.cols
        )


class Routed(D.Detector):
    """Leave-one-mission-out: each flight goes to the forest that never saw its
    mission."""

    def __init__(self, name, parts, seed, ctx=None, norm=None):
        super().__init__(ctx, norm)
        self.name, self.parts, self.seed = name, parts, seed
        self.thresholds = {m: p.threshold for m, p in parts.items()}
        self.threshold = float(np.mean(list(self.thresholds.values())))

    def alarm_times(self, fl):
        return self.parts[mission_of(fl)].alarm_times(fl)


def build(name, seed, ctx=None, norm=None):
    ctx, norm = ctx or D.Context(), norm or D.Norm()
    if name == REF:
        model, thr, cols = D.fit_random_forest(seed)
        return D.RandomForest(model, thr, cols, seed, ctx, norm)
    if name == "rf2_seen":
        model, thr, cols = fit_rf2("seen", seed)
        det = Forest2(model, thr, cols, seed, ctx, norm)
        det.name = name
        return det
    parts = {}
    for p in protocols_of(name):
        model, thr, cols = fit_rf2(p, seed)
        parts[p.split("_", 1)[1]] = Forest2(model, thr, cols, seed, ctx, norm)
    return Routed(name, parts, seed, ctx, norm)


def score_flights(lights, names, seeds, row_of):
    """Every (detector, seed) on every lightened flight, one model set in RAM at a
    time. row_of(i) gives the descriptive columns of flight i."""
    rows = []
    for name in names:
        for seed in seeds:
            det = build(name, seed)
            for i, fl in enumerate(lights):
                rows.append({**row_of(i), "detector": name, "seed": seed,
                             **det.verdict(fl)})  # fmt: skip
            del det
            gc.collect()
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- fixed --


def fixed(limit=None):
    """Real, synthetic and drift-sweep attacks on the test flights, plus false alarms."""
    started = time.time()
    test = F.test_flights(limit)
    idx = pp.universe()
    normals = idx[(idx["set"] == "orig") & ~idx["attacked"]]
    if limit:
        normals = normals.groupby("mission_type", group_keys=False).head(limit)
    extra = normals[normals["split"] != "test"]  # rf2_unseen only (never seen)
    print(f"test flights {len(test)}   extra normal flights {len(extra)}", flush=True)
    ctx, norm = D.Context(), D.Norm()
    lights = []
    for n, (_, r) in enumerate(pd.concat([test, extra]).iterrows(), start=1):
        g = pd.read_parquet(r["base_path"])
        lights.append(lighten(D.Flight(g, ctx, norm)))
        if n % 50 == 0:
            print(f"  built {n}/{len(test) + len(extra)}   "
                  f"[{time.time() - started:.0f} s]", flush=True)  # fmt: skip
    meta = pd.concat([test, extra], ignore_index=True)
    meta["in_test"] = np.r_[np.ones(len(test), bool), np.zeros(len(extra), bool)]

    def row_of(i):
        r = meta.iloc[i]
        return {"flight_id": r["flight_id"], "set": r["set"], "split": r["split"],
                "in_test": bool(r["in_test"]), "mission_type": r["mission_type"],
                "attack_type": r["attack_type"], "velocity_mode": r["velocity_mode"],
                "drift_rate_mps": r["drift_rate_mps"], "attacked": bool(r["attacked"]),
                "hours": float(r["vel_hours"])}  # fmt: skip

    test_idx = np.flatnonzero(meta["in_test"].to_numpy())
    frames = [score_flights([lights[i] for i in test_idx], ("rf2_seen",), D.SEEDS,
                            lambda i: row_of(test_idx[i]))]  # fmt: skip
    frames.append(score_flights(lights, ("rf2_unseen",), D.SEEDS, row_of))
    out = pd.concat(frames, ignore_index=True)
    keep = ["flight_id", "set", "split", "in_test", "mission_type", "attack_type",
            "velocity_mode", "drift_rate_mps", "attacked", "hours", "detector",
            "seed", *F.KEEP]  # fmt: skip
    out = out[keep]
    OUT.mkdir(parents=True, exist_ok=True)
    D.save_csv(out, OUT / "fixed_flights.csv")
    print(f"scored   [{time.time() - started:.0f} s]", flush=True)
    return finish_fixed(out)


def ablation_verdicts():
    f = store.read_csv(ab.OUT / "ablation_flights.csv")
    f = f[(f["config"] == "window_2s") & (f["model"] == "random_forest")]
    f["detector"] = np.where(f["protocol"] == "seen", "rf2_seen", "rf2_unseen")
    return f[["detector", "seed", "flight_id", "detected", "alarms"]]


def selftest(out):
    """Agreement with the ablation's own verdicts (its latch also credits a window that
    still overlapped the attack but ended after it: allowed for one window length)."""
    ref = ablation_verdicts()
    att = out[out["attacked"] & out["in_test"] & out["set"].isin(["orig", "main"])]
    m = att.merge(ref, on=["detector", "seed", "flight_id"], suffixes=("", "_abl"))
    rows = []
    for det, g in m.groupby("detector"):
        here = g["detected"].astype(bool)
        late = ~here & (g["after_end_s"] <= SECONDS)
        agree = (here | late) == g["detected_abl"].astype(bool)
        rows.append({"check": "attacked test flights detected", "detector": det,
                     "compared": len(g), "agreement": float(agree.mean()),
                     "only_here": int((here & ~g["detected_abl"]).sum()),
                     "only_ablation": int((~(here | late) & g["detected_abl"]).sum()),
                     "late_only": int(late.sum()),
                     "ok": bool(agree.mean() >= F.AGREEMENT)})  # fmt: skip
    clean = out[~out["attacked"]].merge(ref, on=["detector", "seed", "flight_id"],
                                        suffixes=("", "_abl"))  # fmt: skip
    for det, g in clean.groupby("detector"):
        same = (g["n_alarms"] == g["alarms"]).mean()
        rows.append({"check": "clean flights: alarm count equal", "detector": det,
                     "compared": len(g), "agreement": float(same),
                     "only_here": int(g["n_alarms"].sum()),
                     "only_ablation": int(g["alarms"].sum()), "late_only": 0,
                     "ok": bool(same >= F.AGREEMENT)})  # fmt: skip
    return pd.DataFrame(rows)


def false_alarms(out):
    rows = []
    clean = out[~out["attacked"]]
    groups = [("test", clean[clean["in_test"]])]
    groups.append(("all normal (unseen)", clean[clean["detector"] == "rf2_unseen"]))
    for basis, c in groups:
        for det, g in c.groupby("detector"):
            per = g.groupby("seed").agg(k=("n_alarms", "sum"), h=("hours", "sum"))
            k, h = float(per["k"].mean()), float(per["h"].mean())
            rows.append({"detector": det, "fa_basis": basis,
                         "fa_flights": int(g["flight_id"].nunique()),
                         "fa_alarms": k, "fa_hours": h,
                         "fa_per_hour": k / h if h else np.nan,
                         "fa_upper_95": poisson_upper(int(round(k)), h)})  # fmt: skip
    return pd.DataFrame(rows)


def finish_fixed(out):
    check = selftest(out)
    test = out[out["in_test"]]
    table = F.frontier(test.drop(columns=["in_test", "split"]))
    table = table.drop(columns=[c for c in table.columns if c.startswith("fa_")])
    attacked = test[test["attacked"]]
    by_set = attacked.groupby(["detector", "set", "velocity_mode"], dropna=False).agg(
        flights=("flight_id", "nunique"), detected=("detected", "mean"),
        median_delay_s=("delay_s", "median"),
    ).reset_index()  # fmt: skip
    fa = false_alarms(out)
    D.save_csv(check, T_CHECK)
    sweep = table.assign(kind="drift sweep")
    sets = by_set.assign(kind="attack set")
    D.save_csv(pd.concat([sweep, sets, fa.assign(kind="false alarms")],
                         ignore_index=True), T_FIXED)  # fmt: skip
    pd.set_option("display.width", 220)
    print("\nSELF-TEST against the ablation's own verdicts")
    print(check.to_string(index=False))
    if not check["ok"].all():
        print("\n  !! the scorer disagrees with the ablation: do not trust the results")
    print("\nAttack sets (share detected, test flights)")
    print(by_set.round(3).to_string(index=False))
    print("\nFalse alarms")
    print(fa.round(3).to_string(index=False))
    ref = pd.read_csv(F.TABLE)
    ref = ref[ref["detector"] == REF]
    both = pd.concat([ref[table.columns.intersection(ref.columns)], table])
    print("\nFIXED DRIFT SWEEP: share detected (random_forest = Step D's 5 s forest)")
    print(both.pivot(index="drift_rate_mps", columns="detector", values="detected")
          .round(2).to_string())  # fmt: skip
    print("\nD = median metres moved before the first alarm")
    print(both.pivot(index="drift_rate_mps", columns="detector", values="D_m")
          .round(1).to_string())  # fmt: skip
    return table, check


# ------------------------------------------------------------------ search --


def winners_pool(exclude):
    """Every saved winner the attacker may try: Module 08's and each detector's."""
    pool = {"module08": json.loads(A.M08_BEST.read_text())}
    for p in sorted(A.ADIR.glob("*/best.json")):
        pool[f"stepD_{p.parent.name}"] = json.loads(p.read_text())
    for p in sorted(ADIR.glob("*/best.json")):
        if p.parent.name != exclude:
            pool[p.parent.name] = json.loads(p.read_text())
    return pool


def search(name, evals=m08.EVALS, free_evals=m08.FREE_EVALS,
           flights=m08.SEARCH_FLIGHTS, rates=m08.MEAN_RATES):  # fmt: skip
    """Module 08's hill climber against one detector at seed 42, as adaptive.py,
    but the attacker may also keep any other saved winner (chosen on practice)."""
    started = time.time()
    out = ADIR / name
    out.mkdir(parents=True, exist_ok=True)
    det = build(name, A.SEARCH_SEED)
    practice = m08.normal_flights("validation", flights)
    pool = winners_pool(name)
    rng = np.random.default_rng(m08.SEED)
    print(f"[{name}] threshold {det.threshold:.4g}   practice flights {len(practice)}"
          f"   probes {len(rates)} x {evals} + {free_evals}   "
          f"transfer candidates {len(pool)}", flush=True)  # fmt: skip
    best, hists, rows, warm = {}, [], [], None
    for rate in list(rates) + [None]:
        key, f = A.key_of(rate), A.objective(det, practice, rate)
        if rate is None:
            params, score, hist = m08.hill_climb(f, rng, free_evals, to_unit(DEFAULT))
        else:
            x0 = to_unit(m08.with_mean_rate(warm or DEFAULT, rate))
            params, score, hist = m08.hill_climb(f, rng, evals, x0)
            warm = params
        scores, cands = {"own": score}, {"own": params}
        for src, b in pool.items():
            if b.get(key):
                cands[src] = b[key]
                scores[src] = f(b[key])[0]
        pick = max(scores, key=lambda s: (scores[s], s == "own"))
        best[key] = cands[pick]
        hist.insert(0, "search", key)
        hists.append(hist)
        rows.append({"detector": name, "search": key, "picked": pick,
                     "picked_score_m": scores[pick], "own_score_m": score,
                     **{f"score_{s}": v for s, v in scores.items() if s != "own"},
                     **best[key]})  # fmt: skip
        print(f"[{name}] {key:15s} own {score:8.2f} m   best {pick} "
              f"{scores[pick]:8.2f} m   [{time.time() - started:.0f} s]",
              flush=True)  # fmt: skip
        print(f"        {describe(best[key])}", flush=True)
    pd.concat(hists, ignore_index=True).to_csv(out / "search.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "practice.csv", index=False)
    D.atomic_write(out / "best.json",
                   lambda p: p.write_text(json.dumps(best, indent=2)))  # fmt: skip
    return best


# -------------------------------------------------------------------- exam --


def exam(limit=None):
    started = time.time()
    flights = m08.normal_flights("test", limit)
    first = D.Detector()
    ctx, norm = D.Context(), D.Norm()
    frames = []
    for name in NAMES:
        path = ADIR / name / "best.json"
        if not path.is_file():
            raise SystemExit(f"missing {path}: run --stage search --detector {name}")
        best = json.loads(path.read_text())
        lights, meta = [], []
        for key, params in best.items():
            fn = profile_fn(params)
            for fid, mission, g in flights:
                fl = D.Flight(first.attacker.attack(g, fn), ctx, norm)
                lights.append(lighten(fl))
                meta.append({"tag": "short", "search": key, "flight_id": fid,
                             "mission_type": mission})  # fmt: skip
        print(f"  built {name} exam flights {len(lights)}   "
              f"[{time.time() - started:.0f} s]", flush=True)  # fmt: skip
        frames.append(score_flights(lights, (name,), D.SEEDS, lambda i: meta[i]))
    frame = pd.concat(frames, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    D.atomic_write(OUT / "adaptive_exam.csv", lambda p: frame.to_csv(p, index=False))
    table = A.summarise(frame)
    D.save_csv(table, T_ADAPT)
    ref = pd.read_csv(A.TABLE)
    ref = ref[ref["detector"] == REF]
    both = pd.concat([ref, table], ignore_index=True)
    pd.set_option("display.width", 220)
    print("\nADAPTIVE: share of the 21 exam flights detected "
          "(random_forest = Step D's 5 s forest)")  # fmt: skip
    print(both.pivot(index="search", columns="detector", values="detected")
          .round(2).to_string())  # fmt: skip
    print("\nD = median metres moved before the first alarm")
    print(both.pivot(index="search", columns="detector", values="D_m")
          .round(1).to_string())  # fmt: skip
    return table


# ---------------------------------------------------------------- white-box --


def candidates(rate):
    """Every distinct saved winner at one speed, x 4 bearings, + a plain drift."""
    key = A.key_of(rate)
    shapes = [b.get(key) for b in winners_pool(None).values()]
    if rate is not None:
        shapes.append(W.linear(rate))
    seen, out = set(), []
    for s in shapes:
        if not s:
            continue
        sig = json.dumps(s, sort_keys=True)
        if sig in seen:
            continue
        seen.add(sig)
        for turn in W.TURNS:
            out.append(clip(dict(s, bearing_deg=s["bearing_deg"] + turn)))
    return out


WB_NAMES = (REF, *NAMES)


def whitebox(limit=None, part=None):
    started = time.time()
    flights = m08.normal_flights("test", limit)
    if part:
        flights = flights[part[0] - 1 :: part[1]]
    ctx, norm = D.Context(), D.Norm()
    dets = {n: build(n, W.SEED, ctx, norm) for n in WB_NAMES}
    first = dets[REF]
    print(f"white-box flights {len(flights)}   [{time.time() - started:.0f} s]",
          flush=True)  # fmt: skip
    rows = []
    for rate in m08.MEAN_RATES:
        cands = candidates(rate)
        for fid, mission, g in flights:
            for c, params in enumerate(cands):
                fl = first.flight(first.attacker.attack(g, profile_fn(params)))
                for n, det in dets.items():
                    rows.append({"mean_rate_mps": rate, "flight_id": fid,
                                 "mission_type": mission, "candidate": c,
                                 "detector": n, **det.verdict(fl)})  # fmt: skip
        print(f"  speed {rate:g}: {len(cands)} candidates x {len(flights)} flights   "
              f"[{time.time() - started:.0f} s]", flush=True)  # fmt: skip
    frame = pd.DataFrame(rows)
    fr = free(dets, flights, started)
    tag = f"_part{part[0]}of{part[1]}" if part else ""
    OUT.mkdir(parents=True, exist_ok=True)
    D.atomic_write(OUT / f"whitebox_flights{tag}.csv",
                   lambda p: frame.to_csv(p, index=False))  # fmt: skip
    D.atomic_write(OUT / f"whitebox_free{tag}.csv",
                   lambda p: fr.to_csv(p, index=False))  # fmt: skip
    if part:
        return frame
    return finish_whitebox(frame, fr)


def free(dets, flights, started):
    """Largest hidden speed multiple of each detector's own free winner, per flight
    (as whitebox.free, for the forests)."""
    rows = []
    for name, det in dets.items():
        path = (A.ADIR if name == REF else ADIR) / name / "best.json"
        base = json.loads(path.read_text())["free"]
        for fid, mission, g in flights:
            lo, hi = np.log(W.SCALE_RANGE[0]), np.log(W.SCALE_RANGE[1])
            best = None
            for _ in range(W.BISECT_STEPS):
                mid = 0.5 * (lo + hi)
                p = clip(dict(base, rate_mps=base["rate_mps"] * np.exp(mid)))
                v = det.verdict(det.flight(det.attacker.attack(g, profile_fn(p))))
                if v["detected"]:
                    hi = mid
                else:
                    lo, best = mid, (p, v)
            rows.append({"detector": name, "flight_id": fid, "mission_type": mission,
                         "hidden": best is not None,
                         "rate_mps": best[0]["rate_mps"] if best else np.nan,
                         "achieved_mean_mps": (best[1]["achieved_mean_mps"]
                                               if best else 0.0),
                         "moved_m": best[1]["final_offset_m"] if best else 0.0})  # fmt: skip
        print(f"  free {name}: [{time.time() - started:.0f} s]", flush=True)
    return pd.DataFrame(rows)


def finish_whitebox(frame, fr):
    _, table = W.worst_case(frame)
    D.save_csv(table, T_WHITE)
    summary = fr.groupby("detector").agg(
        flights=("flight_id", "nunique"), hidden=("hidden", "mean"),
        median_achieved_mean_mps=("achieved_mean_mps", "median"),
        median_moved_m=("moved_m", "median"),
    ).reset_index()  # fmt: skip
    D.save_csv(summary, T_FREE)
    pd.set_option("display.width", 220)
    print("\nWHITE-BOX: share of test flights where every candidate was caught "
          "(same candidates for all three)")  # fmt: skip
    print(table.pivot(index="mean_rate_mps", columns="detector", values="detected")
          .round(2).to_string())  # fmt: skip
    print("\nWHITE-BOX D(r): median metres moved before the first alarm")
    print(table.pivot(index="mean_rate_mps", columns="detector", values="D_m")
          .round(1).to_string())  # fmt: skip
    print("\nWHITE-BOX free: fastest hidden drift per flight")
    print(summary.round(2).to_string(index=False))
    return table


def merge_whitebox():
    parts = sorted(OUT.glob("whitebox_flights_part*of*.csv"))
    if not parts:
        raise SystemExit("no part files")
    n = {int(p.stem.split("of")[-1]) for p in parts}
    if len(n) != 1 or len(parts) != n.pop():
        raise SystemExit(f"incomplete parts: {[p.name for p in parts]}")
    frame = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    fr = pd.concat([pd.read_csv(p) for p in
                    sorted(OUT.glob("whitebox_free_part*of*.csv"))],
                   ignore_index=True)  # fmt: skip
    D.atomic_write(OUT / "whitebox_flights.csv",
                   lambda p: frame.to_csv(p, index=False))  # fmt: skip
    D.atomic_write(OUT / "whitebox_free.csv", lambda p: fr.to_csv(p, index=False))
    return finish_whitebox(frame, fr)


# -------------------------------------------------------------------- main --


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "fit", "fixed", "search", "exam", "whitebox"],
    )
    ap.add_argument("--detector", default=None, choices=NAMES)
    ap.add_argument("--evals", type=int, default=m08.EVALS)
    ap.add_argument("--free-evals", type=int, default=m08.FREE_EVALS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--part", default=None, help="i/n (whitebox)")
    ap.add_argument("--merge", action="store_true", help="merge whitebox parts")
    a = ap.parse_args()
    print("=" * 78)
    print(f"AEROVIGIL - STEP D FOLLOW-UP: 2 s WINDOW RANDOM FOREST ({a.stage})")
    print("=" * 78)
    if a.stage in ("all", "fit"):
        fit_all()
    if a.stage in ("all", "fixed"):
        fixed(a.limit)
    if a.stage in ("all", "search"):
        for name in [a.detector] if a.detector else NAMES:
            search(name, a.evals, a.free_evals)
    if a.stage in ("all", "exam"):
        exam(a.limit)
    if a.stage in ("all", "whitebox"):
        if a.merge:
            merge_whitebox()
        else:
            part = tuple(int(x) for x in a.part.split("/")) if a.part else None
            whitebox(a.limit, part)


if __name__ == "__main__":
    main()
