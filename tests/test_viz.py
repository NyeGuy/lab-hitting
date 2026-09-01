"""Viz slice: structured at-bat traces, local API, golden physics for the browser port."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from lab_hitting.play import play_at_bat, play_at_bat_trace, readable_pitch_outcome
from lab_hitting.roster import (
    BATTERS,
    PITCHERS,
    location_name,
    resolve_contact,
    throw_pitch,
)
from lab_hitting.serve import HittingHandler, handle_request

GOLDEN = Path(__file__).parent / "golden_viz.json"


def _golden_cases() -> list[dict]:
    cases = []
    for pitcher in PITCHERS:
        for aim in range(13):
            pitch = throw_pitch(pitcher, aim)
            for batter in BATTERS:
                for action in (0, 1, 5, 9):
                    outcome = resolve_contact(pitch, batter, action)
                    cases.append(
                        {
                            "pitcher": pitcher,
                            "aim": aim,
                            "batter": batter,
                            "batter_action": action,
                            "arrival": int(pitch.arrival),
                            "read": int(pitch.read),
                            "speed": float(pitch.speed),
                            "outcome": outcome,
                            "readable": readable_pitch_outcome(outcome),
                            "aim_name": location_name(aim),
                            "arrival_name": location_name(pitch.arrival),
                        }
                    )
    return cases


def test_golden_matches_roster_mechanics():
    cases = _golden_cases()
    recorded = json.loads(GOLDEN.read_text())
    assert recorded == cases


def test_trace_matches_play_at_bat():
    text, log, info = play_at_bat("curve", "contact", seed=3)
    trace = play_at_bat_trace("curve", "contact", seed=3)
    assert trace["result"] == info["result"]
    assert trace["balls"] == info["balls"]
    assert trace["strikes"] == info["strikes"]
    assert trace["n_pitches"] == info["n_pitches"]
    assert trace["log"] == log
    assert trace["text"] == text
    assert len(trace["pitches"]) == info["n_pitches"]
    assert trace["pitcher_source"] == "scripted"
    assert trace["batter_source"] == "scripted"


def test_trace_readable_labels():
    trace = play_at_bat_trace("fast", "slugging", seed=3)
    assert trace["result"] == "K"
    labels = {p["readable"] for p in trace["pitches"]}
    assert "ball" in labels or "strike" in labels
    for pitch in trace["pitches"]:
        assert pitch["readable"] in {"ball", "strike", "foul", "in-play", "hit"}


def test_api_roster_and_at_bat():
    status, payload = handle_request("GET", "/api/health", None)
    assert status == 200
    body = json.loads(payload)
    assert body["engine"] == "python"
    status, payload = handle_request("GET", "/api/roster", None)
    roster = json.loads(payload)
    assert roster["pitchers"] == list(PITCHERS)
    assert roster["batters"] == list(BATTERS)
    status, payload = handle_request(
        "POST",
        "/api/at-bat",
        {"pitcher": "fast", "batter": "slugging", "seed": 3, "scripted": True},
    )
    assert status == 200
    trace = json.loads(payload)
    assert trace["result"] == "K"
    assert trace["pitches"]


def test_http_server_health():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), HittingHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        import urllib.request

        port = httpd.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as resp:
            data = json.loads(resp.read())
        assert data["ok"] is True
    finally:
        httpd.shutdown()
