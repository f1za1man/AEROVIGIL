r"""AEROVIGIL demo dashboard (plan M13, Step H): GPS-spoofing detection, offline.

Three tabs:
    Live mission   one flight replayed as an animation: the real drone, where the
                   spoofed GPS says it is, the eight guards (detectors) watching, and
                   the alarm the moment one of them notices (app/mission.html)
    How it works   the idea in plain words, and what the project found
    Detector lab   the detailed charts and tables (paths, offsets, every signal against
                   its threshold, the out-drift sweep, the reasons for an alarm)

Everything shown was computed beforehand by src\aerovigil\demo\build.py with the
project's own detectors (Step C seen-protocol thresholds: 1 false alarm per
flight-hour), so the app needs no internet, no GPU and no training.

Run:  .\make.ps1 demo        (Windows)   or   make demo
or:   python -m streamlit run app\app.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mission  # noqa: E402  (app/mission.py, next to this file)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "demo"
# the live view's colours: teal = the real drone, orange = the spoofed GPS, red = alarm
TRUE_C, SPOOF_C, ALARM_C, BAND = "#2ee6a6", "#ff8a4c", "#ff4d5e", "#ff8a4c"
BG = "#141b1e"
SPOOF_LABEL = "GPS position (spoofed)"
# sequential blues, light -> dark (how far the drone was pushed before the alarm)
BLUES = ["#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c",
         "#08306b"]  # fmt: skip
MISSED = "#bdbdbd"
MISSION = {"curved": "Curved", "random": "Random", "straight": "Straight"}
MODE_LABEL = {"position_only": "Clumsy: fakes the position only",
              "consistent": "Sneaky: fakes the speed too (velocity-consistent)"}  # fmt: skip
MODE_SHORT = {"position_only": "clumsy attacker (position only)",
              "consistent": "sneaky attacker (speed faked too)"}  # fmt: skip
ORDER = ["kalman", "velocity", "fused", "cusum", "consistency", "random_forest",
         "lstm_ae", "lstm_supervised"]  # fmt: skip
PHYSICS = {"kalman", "velocity", "fused", "cusum", "consistency"}
TYPES = ["none", "real", "linear_drift", "exponential_ramp", "constant_offset",
         "abrupt_jump"]  # fmt: skip
CUSTOM = "Build your own (controls below)"
STORIES = {
    "1. A real attack from the dataset": {"flight": 6, "attack": "real"},
    "2. Clumsy attacker: sudden 20 m jump": {
        "flight": 0, "attack": "abrupt_jump", "mode": "position_only", "strength": 20.0},
    "3. Sneaky attacker: slow drift, speed faked too": {
        "flight": 0, "attack": "linear_drift", "mode": "consistent", "strength": 0.25},
    "4. Stealthiest attacker: very slow drift": {
        "flight": 2, "attack": "linear_drift", "mode": "consistent", "strength": 0.05},
    "5. A normal flight, no attack": {"flight": 0, "attack": "none"},
}  # fmt: skip

CSS = """
<style>
.block-container { padding-top: 1.4rem; max-width: 1580px; }
h1 { font-weight: 800 !important; letter-spacing: .03em; margin-bottom: 0 !important; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #1d272b, #141b1e); }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; padding: 8px 16px;
  border-radius: 12px 12px 0 0; }
.av-hint { color: #93a8ad; font-size: 14px; margin: -4px 0 8px; }
.av-tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px;
  margin: 8px 0 18px; }
.av-tile { background: linear-gradient(165deg, #243237, #1b2528); border: 1px solid #33444a;
  border-radius: 18px; padding: 16px 18px; }
.av-tile .big { font-size: 34px; font-weight: 800; color: #2ee6a6; line-height: 1.1; }
.av-tile .big.warn { color: #ff8a4c; }
.av-tile .big.bad { color: #ff4d5e; }
.av-tile .txt { color: #c9d6d9; font-size: 14px; margin-top: 6px; line-height: 1.4; }
.av-cards { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px;
  margin: 8px 0 18px; }
.av-card { background: #1f292d; border: 1px solid #33444a; border-radius: 18px;
  padding: 16px 18px; }
.av-card h4 { margin: 0 0 6px; font-size: 17px; }
.av-card p { color: #c9d6d9; font-size: 14px; line-height: 1.5; margin: 0 0 8px; }
.av-card .who { color: #93a8ad; font-size: 12.5px; }
.av-num { display: inline-block; width: 28px; height: 28px; border-radius: 50%;
  background: #2ee6a6; color: #10201a; font-weight: 800; text-align: center;
  line-height: 28px; margin-right: 8px; }
</style>
"""


@st.cache_data
def load():
    scen = pd.read_parquet(DATA / "scenarios.parquet")
    res = pd.read_parquet(DATA / "results.parquet")
    return scen, res


@st.cache_data
def series(sid):
    return pd.read_parquet(DATA / "series" / f"{sid}.parquet")


@st.cache_data
def telemetry(flight_no):
    path = DATA / "telemetry" / f"f{flight_no}.parquet"
    if path.is_file():
        return pd.read_parquet(path)
    return None


def strength_label(typ, s):
    if typ == "abrupt_jump":
        return f"{s:g} m jump"
    return f"{s:g} m/s"


def flight_label(row):
    tag = " - real attack" if row["attack_type"] == "real" else ""
    return f"{MISSION[row['mission_type']]} flight {int(row.name) + 1}{tag}"


def fmt_s(x):
    return "" if pd.isna(x) else f"{x:.1f} s"


def fmt_m(x):
    return "" if pd.isna(x) else f"{x:.1f} m"


# ------------------------------------------------------------------ charts --


def attack_band(meta, y_field="y"):
    if pd.isna(meta["attack_start_s"]):
        return None
    d = pd.DataFrame({"start": [meta["attack_start_s"]], "end": [meta["attack_end_s"]]})
    return (
        alt.Chart(d).mark_rect(color=BAND, opacity=0.12).encode(x="start:Q", x2="end:Q")
    )


def path_chart(path, alarms):
    long = pd.concat([
        pd.DataFrame({"East (m)": path["true_e"], "North (m)": path["true_n"],
                      "t": path["t"], "path": "True position"}),
        pd.DataFrame({"East (m)": path["spoof_e"], "North (m)": path["spoof_n"],
                      "t": path["t"], "path": SPOOF_LABEL}),
    ])  # fmt: skip
    color = alt.Color("path:N", scale=alt.Scale(
        domain=["True position", SPOOF_LABEL],
        range=[TRUE_C, SPOOF_C]), legend=alt.Legend(orient="bottom", title=None))  # fmt: skip
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("East (m):Q", scale=alt.Scale(zero=False)),
        y=alt.Y("North (m):Q", scale=alt.Scale(zero=False)),
        color=color, order="t:Q",
        tooltip=[alt.Tooltip("t:Q", title="time (s)", format=".1f"), "path:N"],
    )  # fmt: skip
    layers = [lines]
    if len(alarms):
        layers.append(alt.Chart(alarms).mark_point(
            shape="diamond", size=110, filled=True, color=ALARM_C).encode(
            x="East (m):Q", y="North (m):Q",
            tooltip=["detector:N", alt.Tooltip("t:Q", title="alarm at (s)",
                                               format=".1f")]))  # fmt: skip
    return alt.layer(*layers).properties(height=360)


def offset_chart(path, meta, first):
    base = alt.Chart(path).mark_line(color=SPOOF_C, strokeWidth=2).encode(
        x=alt.X("t:Q", title="time (s)"),
        y=alt.Y("offset_m:Q", title="GPS pushed away from truth (m)"),
        tooltip=[alt.Tooltip("t:Q", format=".1f"), alt.Tooltip("offset_m:Q", format=".2f")],
    )  # fmt: skip
    layers = [base]
    band = attack_band(meta)
    if band is not None:
        layers.insert(0, band)
    if len(first):
        layers.append(
            alt.Chart(first)
            .mark_rule(color=ALARM_C, strokeDash=[4, 3])
            .encode(x="t:Q", tooltip=["detector:N", alt.Tooltip("t:Q", format=".1f")])
        )
    return alt.layer(*layers).properties(height=360)


def signal_chart(sig, r, meta, log_y):
    d = sig[["t", "value"]].copy()
    if log_y:
        d["value"] = d["value"].clip(lower=1e-3)
    y = alt.Y(
        "value:Q",
        title=None,
        axis=alt.Axis(tickCount=4),
        scale=alt.Scale(type="log") if log_y else alt.Scale(zero=False),
    )
    layers = []
    band = attack_band(meta)
    if band is not None:
        layers.append(band)
    layers.append(
        alt.Chart(d)
        .mark_line(color=TRUE_C, strokeWidth=1.5)
        .encode(
            x=alt.X("t:Q", title="time (s)"),
            y=y,
            tooltip=[
                alt.Tooltip("t:Q", format=".1f"),
                alt.Tooltip("value:Q", format=".3g"),
            ],
        )
    )
    thr = pd.DataFrame({"thr": [r["threshold"]]})
    layers.append(
        alt.Chart(thr)
        .mark_rule(color=SPOOF_C, strokeDash=[5, 3])
        .encode(
            y="thr:Q", tooltip=[alt.Tooltip("thr:Q", title="threshold", format=".3g")]
        )
    )
    times = json.loads(r["alarm_times"])
    if times:
        layers.append(alt.Chart(pd.DataFrame({"t": times})).mark_rule(
            color=ALARM_C, strokeWidth=1).encode(x="t:Q"))  # fmt: skip
    return alt.layer(*layers).properties(height=200)


def sweep_chart(table, current):
    d = table.copy()
    det = d["detected"].astype(bool).to_numpy()
    d["text"] = np.where(det, d["delay_s"].map(lambda x: f"{x:.1f}s"), "missed")
    # one hue, light -> dark with how far the drone was pushed (0.1 m .. 1 km, log)
    level = np.clip((np.log10(d["displacement_m"].clip(0.1, 1000)) + 1) / 4, 0, 1)
    d["fill"] = [BLUES[int(round(v * (len(BLUES) - 1)))] if ok else MISSED
                 for v, ok in zip(level, det)]  # fmt: skip
    d["ink"] = [("#ffffff" if v > 0.5 else "#191919") if ok else "#191919"
                for v, ok in zip(level, det)]  # fmt: skip
    d["current"] = d["strength_label"] == current
    order = list(dict.fromkeys(d["strength_label"]))
    base = alt.Chart(d).encode(
        x=alt.X("strength_label:N", sort=order, title="attack strength",
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("label:N", sort=[d.loc[d["detector"] == k, "label"].iloc[0]
                                 for k in ORDER if (d["detector"] == k).any()],
                title=None, axis=alt.Axis(labelLimit=260)),
    )  # fmt: skip
    cells = base.mark_rect(stroke=BG, strokeWidth=2).encode(
        color=alt.Color("fill:N", scale=None),
        tooltip=["label:N", "strength_label:N",
                 alt.Tooltip("delay_s:Q", title="caught after (s)", format=".1f"),
                 alt.Tooltip("displacement_m:Q", title="drone moved (m)", format=".1f")],
    )  # fmt: skip
    text = base.mark_text(fontSize=11).encode(
        text="text:N", color=alt.Color("ink:N", scale=None)
    )
    ring = base.transform_filter("datum.current").mark_rect(
        fill=None, stroke=TRUE_C, strokeWidth=2.5
    )
    return alt.layer(cells, text, ring).properties(height=34 * d["label"].nunique())


# ---------------------------------------------------------------- controls --


def apply_story():
    s = STORIES.get(st.session_state["story"])
    if not s:
        return
    st.session_state["flight"] = s["flight"]
    st.session_state["attack"] = s["attack"]
    if "mode" in s:
        st.session_state["mode"] = s["mode"]
        st.session_state["strength"] = s["strength"]


def to_custom():
    st.session_state["story"] = CUSTOM


def controls(scen, res, flights):
    """The sidebar: a ready-made story, or every control by hand."""
    ss = st.session_state
    if "story" not in ss:
        ss["story"] = next(iter(STORIES))
        apply_story()
    if "dets" not in ss:
        ss["dets"] = ORDER
    with st.sidebar:
        st.header("Mission control")
        st.selectbox("Pick a story", [*STORIES, CUSTOM], key="story",
                     on_change=apply_story)  # fmt: skip
        st.caption("Or change anything below to build your own attack.")
        if ss.get("flight") not in flights.index:
            ss["flight"] = flights.index[0]
        fno = st.selectbox("Flight", flights.index.tolist(), key="flight",
                           format_func=lambda i: flight_label(flights.loc[i]),
                           on_change=to_custom)  # fmt: skip
        fs = scen[scen["flight_no"] == fno]
        types = [t for t in TYPES if (fs["attack_type"] == t).any()]
        if ss.get("attack") not in types:
            ss["attack"] = "linear_drift" if "linear_drift" in types else types[0]
        labels = dict(zip(scen["attack_type"], scen["type_label"]))
        typ = st.selectbox("Attack", types, key="attack", on_change=to_custom,
                           format_func=lambda t: labels.get(t, str(t)))  # fmt: skip
        ts = fs[fs["attack_type"] == typ]
        mode, strength = "na", np.nan
        if typ not in ("none", "real"):
            if ss.get("mode") not in MODE_LABEL:
                ss["mode"] = "position_only"
            mode = st.radio("How careful is the attacker?", list(MODE_LABEL), key="mode",
                            format_func=MODE_LABEL.get, on_change=to_custom)  # fmt: skip
            ts = ts[ts["velocity_mode"] == mode]
            options = sorted(ts["strength"].unique())
            if ss.get("strength") not in options:
                ss["strength"] = options[len(options) // 2]
            st.subheader("Out-drift the detector")
            strength = st.select_slider(
                "Jump size" if typ == "abrupt_jump" else "Drift speed",
                options=options, key="strength", on_change=to_custom,
                format_func=lambda s: strength_label(typ, s),
                help="Slower drift is harder to see. Move it and watch which "
                     "detectors still fire, and how far the drone gets pushed first.",
            )  # fmt: skip
            ts = ts[ts["strength"] == strength]
        with st.expander("Guards to show"):
            chosen = st.multiselect("Detectors", ORDER, key="dets",
                                    format_func=lambda k: res.loc[res["detector"] == k,
                                                                  "label"].iloc[0])  # fmt: skip
    return fno, typ, mode, strength, ts.iloc[0], chosen


# --------------------------------------------------------------- live view --


def live(meta, r, s, fno, flights, typ, mode, strength):
    tel = telemetry(int(fno))
    if tel is None:
        st.warning(
            "The flight data for the gauges is missing. Run "
            "`python src\\aerovigil\\demo\\build.py` once (it only adds what is missing)."
        )
        return
    if not len(r):
        st.info("Pick at least one detector in the sidebar.")
        return
    sub = meta["type_label"]
    if typ not in ("none", "real"):
        sub = f"{sub} · {strength_label(typ, strength)} · {MODE_SHORT[mode]}"
    payload = mission.mission_payload(meta, r, s, tel, flight_label(flights.loc[fno]),
                                      subtitle=sub)  # fmt: skip
    st.markdown(
        '<div class="av-hint">Press <b>Play</b> (or the space bar), drag the timeline, '
        "or change the speed. Hover over a guard to see what it checks. Pick another "
        "story on the left.</div>",
        unsafe_allow_html=True,
    )
    # our own precomputed data only (never user input): safe to run as a page
    st.iframe(mission.mission_html(payload), height=1010)


# ------------------------------------------------------------ how it works --

SPOOF_SVG = """
<svg viewBox="0 0 520 230" width="100%" style="max-width:560px">
  <g fill="#cfd8dc" stroke="#90a4ae">
    <g transform="translate(70,34) rotate(-20)"><rect x="-7" y="-7" width="14" height="14"/>
      <rect x="-30" y="-5" width="20" height="10" fill="#3b6f9e"/><rect x="10" y="-5"
      width="20" height="10" fill="#3b6f9e"/></g>
    <g transform="translate(190,22) rotate(-20)"><rect x="-7" y="-7" width="14" height="14"/>
      <rect x="-30" y="-5" width="20" height="10" fill="#3b6f9e"/><rect x="10" y="-5"
      width="20" height="10" fill="#3b6f9e"/></g>
  </g>
  <g stroke="#8cc8ff" stroke-dasharray="3 6" opacity=".35">
    <line x1="70" y1="40" x2="250" y2="130"/><line x1="190" y1="28" x2="250" y2="130"/></g>
  <text x="130" y="70" fill="#93a8ad" font-size="12">real satellites: weak signal</text>
  <g transform="translate(250,130)"><circle r="20" fill="#26353a" stroke="#2ee6a6"
    stroke-width="2"/><text y="42" fill="#2ee6a6" font-size="12" text-anchor="middle">real
    drone</text></g>
  <g transform="translate(400,95)"><circle r="20" fill="none" stroke="#ff8a4c"
    stroke-width="2" stroke-dasharray="4 3"/><text y="-28" fill="#ff8a4c" font-size="12"
    text-anchor="middle">where GPS says it is</text></g>
  <line x1="272" y1="124" x2="378" y2="99" stroke="#ff8a4c" stroke-dasharray="5 4"/>
  <g transform="translate(430,200)"><rect x="-18" y="-6" width="36" height="16"
    fill="#3a2a24" stroke="#ff8a4c"/><line x1="0" y1="-6" x2="0" y2="-26"
    stroke="#ff8a4c"/><circle cy="-28" r="3" fill="#ff4d5e"/>
    <path d="M -30 -40 A 40 40 0 0 1 30 -40" fill="none" stroke="#ff8a4c" opacity=".6"/>
    <path d="M -45 -50 A 60 60 0 0 1 45 -50" fill="none" stroke="#ff8a4c" opacity=".35"/>
    <text x="-30" y="26" fill="#ff8a4c" font-size="12" text-anchor="middle">fake GPS
    transmitter: loud signal</text></g>
</svg>
"""


def how_it_works():
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("What is GPS spoofing?")
        st.markdown(
            "A drone knows where it is by listening to GPS satellites. Their signal is "
            "very weak by the time it reaches the ground. A **spoofer** is a cheap radio "
            "that sends **fake satellite signals, louder than the real ones**. The "
            "drone believes it, so the attacker decides where the drone *thinks* it "
            "is. By moving that fake position slowly, the attacker can steer the drone "
            "away without anyone noticing: the drone 'corrects' itself towards the lie."
        )
    with right:
        st.markdown(SPOOF_SVG, unsafe_allow_html=True)

    st.subheader("How can the drone notice? Three ideas, eight guards")
    st.markdown(
        """<div class="av-cards">
<div class="av-card"><h4><span class="av-num">1</span>Do the GPS numbers agree?</h4>
<p>GPS reports a position <i>and</i> a speed. If the position moves 1 metre while
the reported speed says the drone is standing still, someone is faking it.</p>
<div class="who">Guards: Speed check, Direction check</div></div>
<div class="av-card"><h4><span class="av-num">2</span>Do the drone's own senses
agree?</h4><p>The drone also has motion sensors (accelerometer, gyroscope, barometer)
that a radio cannot fake. A Kalman filter uses them to predict where the drone should
be. If GPS keeps disagreeing with the prediction, that is an attack.</p>
<div class="who">Guards: Motion-sensor check, Combined check, Build-up check</div></div>
<div class="av-card"><h4><span class="av-num">3</span>Does it look like normal
flying?</h4><p>AI models studied hundreds of recorded flights, normal and attacked.
They look at short snapshots (a few seconds) and notice patterns that do not look
like normal flight, even when each single number looks fine.</p>
<div class="who">Guards: Random forest, two LSTM memory networks</div></div>
</div>""",
        unsafe_allow_html=True,
    )
    st.markdown(
        "**The rule every guard follows:** it may give about **1 false alarm per hour "
        "of flying** (tuned on clean training flights). A guard that cries wolf all "
        "the time is useless, so we compare them all at this same budget."
    )

    st.subheader("What we found")
    st.markdown(
        """<div class="av-tiles">
<div class="av-tile"><div class="big">100%</div><div class="txt">of the dataset's
real attacks caught by the Combined check, a median 0.2 s after they start.</div></div>
<div class="av-tile"><div class="big">1.3 / h</div><div class="txt">false alarms of the
Combined check, measured on all 144 normal flights.</div></div>
<div class="av-tile"><div class="big warn">5% vs 95%</div><div class="txt">A smart
attacker drifting at 0.5 m/s: the Combined check catches 5% (drone moved about 44 m),
the AI random forest 95% (about 5 m).</div></div>
<div class="av-tile"><div class="big bad">30%</div><div class="txt">But on a kind of
flight the AI never trained on, it catches only 30% of that attacker (2-second
version, tested in December).</div></div>
</div>""",
        unsafe_allow_html=True,
    )
    st.subheader("Honest limits")
    st.markdown(
        "- The flights come from a simulator (PX4 + Gazebo), not real drones.\n"
        "- The attacks were added to recorded flights, so the autopilot never reacts "
        "to them; in this demo the real drone keeps its recorded path.\n"
        "- A slow, careful attacker beats every physics check (story 4 on the left).\n"
        "- The AI catches the careful attacker only on kinds of flight it has seen.\n"
        "- A real fix needs a sensor the attacker cannot fake together with GPS: a "
        "second GPS antenna, an airspeed sensor or a downward camera."
    )
    st.caption(
        "Numbers: reports/RESULTS.md, reports/tables/D_frontier_adaptive.csv and "
        "reports/tables/D_short_frontier_adaptive.csv."
    )


# ------------------------------------------------------------ detector lab --


def lab(scen, res, meta, r, s, path, typ, mode, strength, fno, chosen):
    # ---- headline
    c0, c1, c2, c3, c4 = st.columns(5)
    c0.metric("Attack", meta["type_label"].split(" (")[0])
    c1.metric("Strength", "-" if typ in ("none", "real") else
              strength_label(typ, strength))  # fmt: skip
    c2.metric("Attack starts", fmt_s(meta["attack_start_s"]) or "no attack")
    c3.metric("GPS pushed away by the end", fmt_m(meta["final_offset_m"]) or "0 m")
    caught = int(r["detected"].sum())
    if typ == "none":
        c4.metric("False alarms", int(r["n_alarms"].sum()))
    else:
        c4.metric("Detectors that caught it", f"{caught} of {len(r)}")

    # ---- path and offset
    first = r[r["first_alarm_s"].notna()][["label", "first_alarm_s"]].rename(
        columns={"label": "detector", "first_alarm_s": "t"}
    )
    marks = []
    for _, row in first.iterrows():
        i = int(np.argmin(np.abs(path["t"].to_numpy() - row["t"])))
        marks.append({"detector": row["detector"], "t": row["t"],
                      "East (m)": path["true_e"].iloc[i],
                      "North (m)": path["true_n"].iloc[i]})  # fmt: skip
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Where the drone is vs where GPS says it is")
        st.altair_chart(path_chart(path, pd.DataFrame(marks)), width="stretch")
        st.caption(
            "Diamonds: where the drone really was at each detector's first alarm."
        )
    with right:
        st.subheader("How far GPS has been pushed, and when each detector fired")
        st.altair_chart(offset_chart(path, meta, first), width="stretch")
        st.caption("Shaded: the attack. Dashed lines: each detector's first alarm.")

    # ---- comparison table
    st.subheader("Detectors side by side")
    table = pd.DataFrame({
        "Detector": r["label"],
        "Type": np.where(r["detector"].isin(PHYSICS), "physics", "learned"),
        "Caught it": np.where(r["detected"], "yes", "no") if typ != "none" else "-",
        "First alarm": r["first_alarm_s"].map(fmt_s),
        "Seconds after the attack began": r["delay_s"].map(fmt_s),
        "Drone moved before the alarm": np.where(r["detected"],
                                                 r["displacement_m"].map(fmt_m), ""),
        "False alarms": np.where(typ == "none", r["n_alarms"],
                                 r["alarms_before_onset"]),
    })  # fmt: skip
    st.dataframe(table, hide_index=True, width="stretch")

    # ---- out-drift sweep
    if typ not in ("none", "real"):
        st.subheader("Out-drift the detector: every strength at once")
        sweep = scen[(scen["flight_no"] == fno) & (scen["attack_type"] == typ)
                     & (scen["velocity_mode"] == mode)]  # fmt: skip
        sw = res[res["scenario"].isin(sweep["scenario"]) & res["detector"].isin(chosen)]
        sw = sw.merge(sweep[["scenario", "strength"]], on="scenario")
        sw["strength_label"] = sw["strength"].map(lambda v: strength_label(typ, v))
        sw = sw.sort_values("strength")
        st.altair_chart(sweep_chart(sw, strength_label(typ, strength)),
                        width="stretch")  # fmt: skip
        st.caption(
            "Each cell: how long after the attack began the detector fired "
            "(darker = the drone had been pushed further by then), or 'missed'. "
            "The outlined box is the strength picked on the left."
        )

    # ---- signals
    st.subheader("What each detector watches")
    st.caption(
        "Teal: the detector's signal. Orange dashed: its alarm threshold. Red "
        "lines: alarms. Shaded: the attack."
    )
    cols = st.columns(2)
    for i, (_, row) in enumerate(r.iterrows()):
        sig = s[s["kind"] == row["detector"]]
        log_y = row["detector"] in ("kalman", "velocity", "cusum", "consistency",
                                    "lstm_ae", "fused")  # fmt: skip
        with cols[i % 2]:
            st.markdown(f"**{row['label']}** - {row['signal']}"
                        + (" (log scale)" if log_y else ""))  # fmt: skip
            st.altair_chart(signal_chart(sig, row, meta, log_y), width="stretch",
                            height=240)  # fmt: skip

    # ---- explanation
    st.subheader("Why did it fire?")
    fired = r[r["message"] != ""]
    if not len(fired):
        st.info("No detector raised an alarm on this flight.")
        return
    pick = st.selectbox("Alarm of", fired["detector"].tolist(),
                        format_func=lambda k: fired.loc[fired["detector"] == k,
                                                        "label"].iloc[0])  # fmt: skip
    row = fired[fired["detector"] == pick].iloc[0]
    st.caption(f"Explaining the {row['explained_why']}.")
    (st.warning if "false alarm" in row["explained_why"] else st.error)(row["message"])
    reasons = pd.DataFrame(json.loads(row["reasons"]))
    if len(reasons):
        st.dataframe(pd.DataFrame({
            "#": range(1, len(reasons) + 1),
            "What disagrees": reasons["text"],
            "Measured": [f"{v:.3g} {u}" for v, u in zip(reasons["value"], reasons["unit"])],
            "Normal up to": [f"{v:.3g} {u}" for v, u in zip(reasons["normal"],
                                                            reasons["unit"])],
            "From": np.where(reasons["source"] == "model", "the detector itself",
                             "supporting check"),
        }), hide_index=True, width="stretch")  # fmt: skip


# --------------------------------------------------------------------- app --


def main():
    st.set_page_config(page_title="AEROVIGIL demo", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if not (DATA / "scenarios.parquet").is_file():
        st.error(
            "The demo data is missing. Build it once (about 30 minutes): "
            "`python src\\aerovigil\\demo\\build.py`, or run `.\\make.ps1 demo`."
        )
        st.stop()
    scen, res = load()

    st.title("AEROVIGIL")
    st.caption(
        "Catching GPS spoofing on drones. Real PX4 flights from the dataset; every "
        "guard runs at the project's budget of 1 false alarm per flight-hour. "
        "Precomputed: works offline."
    )

    flights = (scen.drop_duplicates("flight_no").sort_values("flight_no")
               .set_index("flight_no"))  # fmt: skip
    fno, typ, mode, strength, meta, chosen = controls(scen, res, flights)
    sid = meta["scenario"]
    r = res[(res["scenario"] == sid) & res["detector"].isin(chosen)].copy()
    r["k"] = r["detector"].map(ORDER.index)
    r = r.sort_values("k")
    s = series(sid)
    path = s[s["kind"] == "path"].dropna(axis=1, how="all")

    t_live, t_how, t_lab = st.tabs(["Live mission", "How it works", "Detector lab"])
    with t_live:
        live(meta, r, s, fno, flights, typ, mode, strength)
    with t_how:
        how_it_works()
    with t_lab:
        lab(scen, res, meta, r, s, path, typ, mode, strength, fno, chosen)


main()
