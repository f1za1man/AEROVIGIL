"""The live-mission view of the demo dashboard: one scenario as an animated replay.

mission_payload() gathers, for one precomputed demo scenario, everything the animation
needs (the drone's true path, where the spoofed GPS put it, real speed and altitude,
every guard's suspicion level over time and its alarms, and the explanation of the
first alarm); mission_html() puts it into app/mission.html, a self-contained page
(no internet, no libraries) that Streamlit shows in a frame.

Every number shown comes from the files src/aerovigil/demo/build.py wrote with the
project's own detectors; nothing is simulated here.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "mission.html"

# key: (plain name, technical name, group, what it checks, in plain words)
GUARDS = {
    "velocity": ("Speed check", "velocity residual", "physics",
                 "Is the GPS position moving the way the GPS speed says it should?"),
    "kalman": ("Motion-sensor check", "Kalman filter + chi-square test", "physics",
               "Do the drone's own motion sensors (accelerometer, gyroscope, barometer)"
               " agree with where GPS says it went?"),
    "fused": ("Combined check", "Kalman + speed check", "physics",
              "Raises the alarm when either of the two checks above is sure."),
    "cusum": ("Build-up check", "CUSUM", "physics",
              "Adds up small disagreements over time, to catch slow attacks."),
    "consistency": ("Direction check", "velocity + course consistency", "physics",
                    "Do the GPS speed and direction fit how the drone is moving?"),
    "random_forest": ("AI: Random forest", "200 decision trees, 5 s snapshots", "ai",
                      "Learned from hundreds of recorded flights, normal and attacked,"
                      " what 5 seconds of normal flying look like."),
    "lstm_ae": ("AI: Memory network (redraw)", "LSTM autoencoder", "ai",
                "Learned to redraw normal flying. If it cannot redraw what it sees,"
                " something is wrong."),
    "lstm_supervised": ("AI: Memory network (judge)", "supervised LSTM", "ai",
                        "Learned from examples of attacks to tell attack from normal."),
}  # fmt: skip
ORDER = list(GUARDS)


def _round(a, k=2):
    a = np.asarray(a, float)
    return [None if not math.isfinite(v) else round(float(v), k) for v in a]


def _num(x, k=3):
    return None if x is None or pd.isna(x) else round(float(x), k)


def story(meta):
    """What the attacker does, in plain words."""
    typ, mode, s = meta["attack_type"], meta["velocity_mode"], meta["strength"]
    if typ == "none":
        return ("A normal flight with no attack. A good guard stays quiet here. Each "
                "guard is tuned to allow about 1 false alarm per hour of flying.")  # fmt: skip
    if typ == "real":
        return ("A real attack recorded in the dataset: the fake GPS position jumps "
                f"about {meta['final_offset_m']:.0f} m away from where the drone "
                "really is.")  # fmt: skip
    walk = " (people walk at about 1.4 m/s)" if s <= 2 else ""
    text = {
        "linear_drift": f"The attacker slowly pulls the GPS position north-east at "
                        f"{s:g} m/s{walk}.",
        "exponential_ramp": f"The attacker starts pulling the GPS position at {s:g} m/s"
                            " and keeps speeding up.",
        "constant_offset": f"The attacker pulls the GPS position 50 m away at {s:g} m/s"
                           ", then holds it there.",
        "abrupt_jump": f"The attacker suddenly moves the GPS position {s:g} m.",
    }[typ]  # fmt: skip
    if typ == "abrupt_jump":
        return text
    if mode == "consistent":
        return text + (" Sneaky: the GPS speed is faked too, so position and speed "
                       "agree with each other. Much harder to catch.")  # fmt: skip
    return text + (" Clumsy: only the position is faked, so the GPS speed still tells "
                   "the truth and the two disagree.")  # fmt: skip


def explanation(res):
    """The alarm the dashboard explains: the first during the attack, else the first."""
    fired = res[res["message"] != ""].copy()
    if not len(fired):
        return None
    fired["during"] = fired["explained_why"].str.contains("during")
    fired = fired.sort_values(["during", "explained_t"], ascending=[False, True])
    r = fired.iloc[0]
    return {"t": _num(r["explained_t"]), "guard": GUARDS[r["detector"]][0],
            "message": r["message"], "why": r["explained_why"]}  # fmt: skip


def mission_payload(meta, res, series, telemetry, title, subtitle=None, autoplay=True,
                    start_t=None):  # fmt: skip
    """Everything the animation needs for one scenario, as plain JSON-able values."""
    path = series[series["kind"] == "path"].sort_values("t")
    t = path["t"].to_numpy(float)
    tel = telemetry.sort_values("t")
    alt = np.interp(t, tel["t"], tel["altitude_m"])
    spd = np.interp(t, tel["t"], tel["speed_mps"])
    guards = []
    for key in ORDER:
        rows = res[res["detector"] == key]
        if not len(rows):
            continue
        r = rows.iloc[0]
        sig = series[series["kind"] == key].sort_values("t")
        thr = float(r["threshold"])
        level = np.clip(sig["value"].to_numpy(float), 0, None) / thr if thr else []
        name, tech, group, how = GUARDS[key]
        guards.append({
            "key": key, "name": name, "tech": tech, "group": group, "how": how,
            "alarms": [round(float(a), 3) for a in json.loads(r["alarm_times"])],
            "detected": bool(r["detected"]), "delay": _num(r["delay_s"]),
            "moved": _num(r["displacement_m"], 2),
            "lt": _round(sig["t"], 2), "lv": _round(level, 3),
        })  # fmt: skip
    return {
        "title": title,
        "attack_label": subtitle or meta["type_label"],
        "story": story(meta),
        "attacked": meta["attack_type"] != "none",
        "start": _num(meta["attack_start_s"]),
        "end": _num(meta["attack_end_s"]),
        "onset": _num(meta["onset_s"]),
        "path": {"t": _round(t, 3), "te": _round(path["true_e"]),
                 "tn": _round(path["true_n"]), "se": _round(path["spoof_e"]),
                 "sn": _round(path["spoof_n"]), "off": _round(path["offset_m"])},
        "alt": _round(alt, 1), "spd": _round(spd, 2),
        "guards": guards,
        "explain": explanation(res),
        "autoplay": bool(autoplay), "start_t": start_t,
    }  # fmt: skip


def mission_html(payload):
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("__PAYLOAD__", data)
