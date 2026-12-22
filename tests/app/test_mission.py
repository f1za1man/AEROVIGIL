"""The live-mission view: every demo scenario turns into a valid page."""

import json
from pathlib import Path

import pandas as pd
import pytest

from app import mission

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "demo"

pytestmark = pytest.mark.skipif(
    not (DATA / "scenarios.parquet").is_file() or not (DATA / "telemetry").is_dir(),
    reason="demo data not built",
)


def test_every_scenario_gives_strict_json_and_a_complete_page():
    scen = pd.read_parquet(DATA / "scenarios.parquet")
    res = pd.read_parquet(DATA / "results.parquet")
    for _, meta in scen.iterrows():
        sid = meta["scenario"]
        s = pd.read_parquet(DATA / "series" / f"{sid}.parquet")
        tel = pd.read_parquet(DATA / "telemetry" / f"f{int(meta['flight_no'])}.parquet")
        p = mission.mission_payload(meta, res[res["scenario"] == sid], s, tel, sid)
        json.dumps(p, allow_nan=False)  # NaN would break the page's data
        n = len(p["path"]["t"])
        assert n > 10 and all(len(v) == n for v in p["path"].values())
        assert len(p["alt"]) == n and len(p["spd"]) == n
        assert [g["key"] for g in p["guards"]] == mission.ORDER
        for g in p["guards"]:
            assert len(g["lt"]) == len(g["lv"])
            assert all(v is None or v >= 0 for v in g["lv"])
        if meta["attack_type"] == "none":
            off = [v for v in p["path"]["off"] if v is not None]  # gaps are null
            assert not p["attacked"] and max(off) == 0
        else:
            assert p["attacked"] and p["start"] is not None
    html = mission.mission_html(p)
    assert "__PAYLOAD__" not in html and html.count("<script>") == 1


def test_story_words_match_the_attack():
    meta = {"attack_type": "linear_drift", "velocity_mode": "consistent",
            "strength": 0.25, "final_offset_m": 30.0}  # fmt: skip
    text = mission.story(meta)
    assert "0.25 m/s" in text and "Sneaky" in text
    meta["velocity_mode"] = "position_only"
    assert "Clumsy" in mission.story(meta)
    assert "no attack" in mission.story({**meta, "attack_type": "none"})
