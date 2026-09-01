"""Local HTTP API for the batter's-box UI. Training stays on this Python PPO stack.

Vercel preview cannot run long CPU PPO. This server is the train path.
The browser box viz also works without it (client-side scripted/exported policies).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from lab_hitting.atbat import BATTER_OBS, PITCHER_OBS
from lab_hitting.env import N_BATTER_ACTIONS
from lab_hitting.fit import fit_policy
from lab_hitting.match_gym import MatchBatterGym, MatchPitcherGym
from lab_hitting.play import (
    collect_policies,
    export_policies_json,
    load_pair,
    play_at_bat_trace,
    policy_inventory,
    policy_path,
)
from lab_hitting.roster import BATTERS, N_LOCATIONS, PITCHERS, roster_lines

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


class TrainState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status = "idle"
        self.side = ""
        self.archetype = ""
        self.vs = ""
        self.steps = 0
        self.steps_done = 0
        self.log_lines: list[str] = []
        self.error = ""
        self.policy_path = ""
        self.stop_flag = False
        self.thread: threading.Thread | None = None

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "status": self.status,
                "side": self.side,
                "archetype": self.archetype,
                "vs": self.vs,
                "steps": self.steps,
                "steps_done": self.steps_done,
                "log": list(self.log_lines[-24:]),
                "error": self.error,
                "policy_path": self.policy_path,
                "inventory": policy_inventory(),
            }


TRAIN = TrainState()


def _json_bytes(payload: dict, status: int = 200) -> tuple[int, bytes]:
    return status, json.dumps(payload).encode("utf-8")


def _run_train(side: str, archetype: str, vs: str, steps: int, seed: int) -> None:
    def log(line: str) -> None:
        with TRAIN.lock:
            TRAIN.log_lines.append(line)
            if line.startswith("iter ") and "steps " in line:
                try:
                    TRAIN.steps_done = int(line.split("steps")[1].split()[0])
                except (IndexError, ValueError):
                    pass

    def should_stop() -> bool:
        with TRAIN.lock:
            return TRAIN.stop_flag

    try:
        if side == "pitcher":
            out = policy_path("pitcher", archetype)

            def make_env():
                return MatchPitcherGym(pitcher=archetype, batter=vs)

            policy = fit_policy(
                make_env,
                obs_dim=PITCHER_OBS,
                n_actions=N_LOCATIONS,
                total_steps=steps,
                seed=seed,
                log=log,
                should_stop=should_stop,
            )
        else:
            out = policy_path("batter", archetype)

            def make_env():
                return MatchBatterGym(pitcher=vs, batter=archetype)

            policy = fit_policy(
                make_env,
                obs_dim=BATTER_OBS,
                n_actions=N_BATTER_ACTIONS,
                total_steps=steps,
                seed=seed,
                log=log,
                should_stop=should_stop,
            )
        policy.save(out)
        export_policies_json(Path("web/public/policies.json"))
        with TRAIN.lock:
            TRAIN.policy_path = str(out)
            TRAIN.status = "stopped" if TRAIN.stop_flag else "done"
            TRAIN.log_lines.append(f"saved {out}")
    except Exception as exc:  # noqa: BLE001 — surface to the train tab
        with TRAIN.lock:
            TRAIN.status = "error"
            TRAIN.error = str(exc)
            TRAIN.log_lines.append(f"error: {exc}")


def handle_request(method: str, path: str, body: dict | None) -> tuple[int, bytes]:
    if path == "/api/health":
        return _json_bytes(
            {
                "ok": True,
                "engine": "python",
                "stack": "PettingZoo + tiny PPO",
                "train": "local-only",
            }
        )
    if path == "/api/roster":
        return _json_bytes(
            {
                "pitchers": list(PITCHERS),
                "batters": list(BATTERS),
                "inventory": policy_inventory(),
                "lines": roster_lines(),
            }
        )
    if path == "/api/policies":
        payload = collect_policies()
        payload["inventory"] = policy_inventory()
        return _json_bytes(payload)
    if path == "/api/at-bat" and method == "POST":
        body = body or {}
        pitcher = str(body.get("pitcher") or "fast")
        batter = str(body.get("batter") or "contact")
        if pitcher not in PITCHERS:
            return _json_bytes({"error": f"unknown pitcher {pitcher}"}, 400)
        if batter not in BATTERS:
            return _json_bytes({"error": f"unknown batter {batter}"}, 400)
        seed = int(body.get("seed") or 0)
        scripted = bool(body.get("scripted") or False)
        p_pol, b_pol = load_pair(pitcher, batter, scripted=scripted)
        trace = play_at_bat_trace(
            pitcher,
            batter,
            seed=seed,
            pitcher_policy=p_pol,
            batter_policy=b_pol,
        )
        return _json_bytes(trace)
    if path == "/api/train/status":
        return _json_bytes(TRAIN.snapshot())
    if path == "/api/train/stop" and method == "POST":
        with TRAIN.lock:
            if TRAIN.status == "running":
                TRAIN.stop_flag = True
                TRAIN.log_lines.append("stop requested")
        return _json_bytes(TRAIN.snapshot())
    if path == "/api/train/start" and method == "POST":
        body = body or {}
        side = str(body.get("side") or "")
        archetype = str(body.get("archetype") or "")
        if side == "pitcher":
            if archetype not in PITCHERS:
                return _json_bytes({"error": f"unknown pitcher {archetype}"}, 400)
            vs = str(body.get("vs") or "slugging")
            if vs not in BATTERS:
                return _json_bytes({"error": f"--vs must be a batter: {BATTERS}"}, 400)
        elif side == "batter":
            if archetype not in BATTERS:
                return _json_bytes({"error": f"unknown batter {archetype}"}, 400)
            vs = str(body.get("vs") or "fast")
            if vs not in PITCHERS:
                return _json_bytes({"error": f"--vs must be a pitcher: {PITCHERS}"}, 400)
        else:
            return _json_bytes({"error": "side must be pitcher or batter"}, 400)
        steps = int(body.get("steps") or 4096)
        seed = int(body.get("seed") or 0)
        with TRAIN.lock:
            if TRAIN.status == "running":
                return _json_bytes({"error": "training already running"}, 409)
            TRAIN.status = "running"
            TRAIN.side = side
            TRAIN.archetype = archetype
            TRAIN.vs = vs
            TRAIN.steps = steps
            TRAIN.steps_done = 0
            TRAIN.log_lines = [f"training {side}={archetype} vs {vs} for {steps} steps"]
            TRAIN.error = ""
            TRAIN.policy_path = ""
            TRAIN.stop_flag = False
            TRAIN.thread = threading.Thread(
                target=_run_train,
                args=(side, archetype, vs, steps, seed),
                daemon=True,
            )
            TRAIN.thread.start()
        return _json_bytes(TRAIN.snapshot())
    return _json_bytes({"error": "not found"}, 404)


class HittingHandler(BaseHTTPRequestHandler):
    static_root: Path = Path("web/out")

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(payload)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(204, b"", "text/plain")

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def _read_body(self) -> dict | None:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return None
        raw = self.rfile.read(length)
        if not raw:
            return None
        return json.loads(raw.decode("utf-8"))

    def _dispatch(self, method: str) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path.startswith("/api/"):
            try:
                body = self._read_body() if method == "POST" else None
                status, payload = handle_request(method, path, body)
            except Exception as exc:  # noqa: BLE001
                status, payload = _json_bytes({"error": str(exc)}, 500)
            self._send(status, payload, "application/json")
            return
        self._serve_static(path)

    def _serve_static(self, path: str) -> None:
        root = self.static_root
        if not root.exists():
            msg = (
                b"Box UI not built. From web/: npm install && npm run build\n"
                b"Or run npm run dev in web/ and keep this API on :8765.\n"
            )
            self._send(503, msg, "text/plain; charset=utf-8")
            return
        rel = path.lstrip("/") or "index.html"
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError:
            self._send(403, b"forbidden", "text/plain")
            return
        if candidate.is_dir():
            candidate = candidate / "index.html"
        if not candidate.exists():
            # SPA-style: Next static export uses index.html per route.
            fallback = root / "index.html"
            if fallback.exists() and not Path(rel).suffix:
                candidate = fallback
            else:
                self._send(404, b"not found", "text/plain")
                return
        data = candidate.read_bytes()
        ctype = "text/html; charset=utf-8"
        if candidate.suffix == ".js":
            ctype = "application/javascript"
        elif candidate.suffix == ".css":
            ctype = "text/css"
        elif candidate.suffix == ".json":
            ctype = "application/json"
        elif candidate.suffix == ".svg":
            ctype = "image/svg+xml"
        self._send(200, data, ctype)


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, static_root: Path | None = None) -> None:
    HittingHandler.static_root = static_root or Path("web/out")
    httpd = ThreadingHTTPServer((host, port), HittingHandler)
    print(f"hitting serve  http://{host}:{port}")
    print("  GET  /api/health /api/roster /api/policies /api/train/status")
    print("  POST /api/at-bat /api/train/start /api/train/stop")
    if HittingHandler.static_root.exists():
        print(f"  static {HittingHandler.static_root}")
    else:
        print("  no web/out yet — box UI: cd web && npm run dev")
    print("Train is local Python PPO. Vercel preview is box viz + scripted/exported policies.")
    httpd.serve_forever()
