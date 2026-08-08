"""
M_Fed server, v3 — FedAvg with a server-side experiment dashboard.

The server is the EXPERIMENT OWNER: it decides the model architecture
(2-H-2 MLP), the training hyperparameters (epochs, learning rate), the
dataset recipe each device should generate locally, and WHICH devices are
allowed to participate (pending/approved/blocked). What it never sees is
the data itself — devices only ever upload trained weights.

Endpoints:
  Devices (require ?device_id / JSON device_id; must be approved):
    GET  /model    -> {round, config_version, config, weights}
    POST /update   -> {device_id, round, config_version, weights, num_samples}
  Admin (HTTP Basic auth, password from $ADMIN_PASSWORD, default "madhu"):
    GET  /admin              -> dashboard page
    GET  /admin/api/state    -> full state JSON
    POST /admin/api/config   -> set experiment config (re-inits the model)
    POST /admin/api/device   -> {device_id, action: approve|block|delete}
    POST /admin/api/reset    -> fresh weights, round 1 (config unchanged)

Run locally:  python3 server.py          (0.0.0.0:8000; AirPlay owns 5000)
Railway:      gunicorn via Procfile, $PORT from the env.
"""

import math
import os
import socket
import threading
import time

from flask import Flask, Response, jsonify, request, send_from_directory

app = Flask(__name__)
lock = threading.Lock()

ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "madhu")

N_IN, N_OUT = 2, 2

DATASETS = ("blobs", "moons", "xor")

DEFAULT_CONFIG = {
    "model": "mlp",        # informational; only MLP is implemented
    "hidden": 16,          # hidden-layer width H (model is 2-H-2)
    "epochs": 200,         # local full-batch GD epochs per round
    "lr": 0.3,             # local learning rate
    "dataset": "blobs",    # recipe each device generates LOCALLY
    "min_clients": 2,      # aggregate when this many devices submit
}

CONFIG_LIMITS = {  # server-side clamps so a typo can't wedge the phones
    "hidden": (2, 64),
    "epochs": (1, 2000),
    "lr": (0.001, 2.0),
    "min_clients": (1, 10),
}


class Prng:
    """Deterministic PRNG (Java Random's LCG) — reproducible weight init."""

    MASK = (1 << 48) - 1

    def __init__(self, seed):
        self.s = (seed ^ 0x5DEECE66D) & self.MASK

    def _next(self, bits):
        self.s = (self.s * 0x5DEECE66D + 0xB) & self.MASK
        return self.s >> (48 - bits)

    def next_double(self):
        return ((self._next(26) << 27) + self._next(27)) / (1 << 53)


def initial_weights(hidden, seed):
    """Xavier-uniform init for W1/W2, zeros for biases."""
    rng = Prng(seed)

    def xavier(fan_in, fan_out):
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        return [[(rng.next_double() * 2 - 1) * limit for _ in range(fan_out)]
                for _ in range(fan_in)]

    return {
        "W1": xavier(N_IN, hidden),
        "b1": [0.0] * hidden,
        "W2": xavier(hidden, N_OUT),
        "b2": [0.0] * N_OUT,
    }


def check_shapes(w, hidden):
    try:
        return (
            len(w["W1"]) == N_IN and
            all(len(row) == hidden for row in w["W1"]) and
            len(w["b1"]) == hidden and
            len(w["W2"]) == hidden and
            all(len(row) == N_OUT for row in w["W2"]) and
            len(w["b2"]) == N_OUT and
            all(isinstance(v, (int, float))
                for row in w["W1"] + w["W2"] for v in row) and
            all(isinstance(v, (int, float)) for v in w["b1"] + w["b2"])
        )
    except (KeyError, TypeError):
        return False


def fedavg(submissions):
    """Sample-weighted elementwise average of the submitted weight sets."""
    total_n = sum(s["num_samples"] for s in submissions.values())

    def avg(key, is_matrix):
        acc = None
        for s in submissions.values():
            w = s["weights"][key]
            frac = s["num_samples"] / total_n
            if is_matrix:
                if acc is None:
                    acc = [[0.0] * len(w[0]) for _ in w]
                for i, row in enumerate(w):
                    for j, v in enumerate(row):
                        acc[i][j] += v * frac
            else:
                if acc is None:
                    acc = [0.0] * len(w)
                for i, v in enumerate(w):
                    acc[i] += v * frac
        return acc

    return {"W1": avg("W1", True), "b1": avg("b1", False),
            "W2": avg("W2", True), "b2": avg("b2", False)}


def layer_norms(w):
    """Per-layer L2 norms — the compact old-vs-new fingerprint."""
    def norm_m(m):
        return math.sqrt(sum(v * v for row in m for v in row))

    def norm_v(v):
        return math.sqrt(sum(x * x for x in v))

    return {"W1": round(norm_m(w["W1"]), 4), "b1": round(norm_v(w["b1"]), 4),
            "W2": round(norm_m(w["W2"]), 4), "b2": round(norm_v(w["b2"]), 4)}


state = {
    "config": dict(DEFAULT_CONFIG),
    "config_version": 1,
    "round": 1,
    "weights": initial_weights(DEFAULT_CONFIG["hidden"], seed=43),
    "prev_weights": None,   # global model of the previous round (old vs new)
    "submissions": {},      # {round: {device_id: {weights, num_samples, at}}}
    "devices": {},          # {device_id: {status, first_seen, last_seen, rounds}}
    "history": [],          # [{round, clients:{id:n}, norms}]
}


@app.get("/")
def index():
    """Human-friendly landing page so the bare URL isn't a 404."""
    with lock:
        rnd = state["round"]
        n_dev = len(state["devices"])
        cfg = state["config"]
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>M_Fed server</title>
<style>body{{font:15px/1.6 -apple-system,Segoe UI,Roboto,sans-serif;background:#0f1117;
color:#d8dce6;display:flex;min-height:95vh;align-items:center;justify-content:center}}
.card{{background:#181b24;border:1px solid #2a2f3d;border-radius:12px;padding:28px 34px;max-width:430px}}
h1{{margin:0 0 6px;font-size:22px}}h1 b{{color:#f0a832}}.ok{{color:#4cc38a}}
p{{margin:8px 0;color:#8891a5}}a{{color:#58a6ff}}code{{background:#0f1117;padding:1px 6px;border-radius:4px}}</style>
</head><body><div class="card">
<h1><b>M_Fed</b> federated learning server</h1>
<p class="ok">&#9679; running</p>
<p>round <b>{rnd}</b> &middot; {n_dev} device(s) registered &middot;
model MLP 2&rarr;{cfg["hidden"]}&rarr;2 &middot; dataset <code>{cfg["dataset"]}</code></p>
<p>Devices connect via the M_Fed Android app.<br>
Experiment owner: open the <a href="/admin">admin dashboard</a>.</p>
</div></body></html>"""


# --------------------------------------------------------- device auth ----
def _device_gate(device_id):
    """Register unknown devices as pending; return an error response unless
    the device is approved. Caller holds the lock."""
    if not device_id:
        return jsonify(ok=False, reason="device_id required"), 400
    dev = state["devices"].get(device_id)
    now = time.time()
    if dev is None:
        state["devices"][device_id] = {
            "status": "pending", "first_seen": now, "last_seen": now, "rounds": 0,
        }
        print(f"new device '{device_id}' -> pending approval")
        return jsonify(ok=False, reason="pending approval",
                       detail="ask the admin to approve this device"), 403
    dev["last_seen"] = now
    if dev["status"] == "pending":
        return jsonify(ok=False, reason="pending approval",
                       detail="ask the admin to approve this device"), 403
    if dev["status"] == "blocked":
        return jsonify(ok=False, reason="blocked"), 403
    return None


@app.get("/model")
def get_model():
    with lock:
        err = _device_gate(request.args.get("device_id"))
        if err:
            return err
        return jsonify(round=state["round"],
                       config_version=state["config_version"],
                       config=state["config"],
                       weights=state["weights"])


@app.post("/update")
def update():
    body = request.get_json(force=True)
    try:
        device_id = str(body["device_id"])
        rnd = int(body["round"])
        cfg_v = int(body["config_version"])
        weights = body["weights"]
        n = int(body["num_samples"])
    except (KeyError, TypeError, ValueError):
        return jsonify(ok=False, reason="need device_id, round, config_version,"
                                        " weights, num_samples"), 400

    with lock:
        err = _device_gate(device_id)
        if err:
            return err
        if cfg_v != state["config_version"]:
            return jsonify(ok=False, reason="config changed, refetch model",
                           current_round=state["round"]), 409
        if rnd != state["round"]:
            return jsonify(ok=False, reason="stale round",
                           current_round=state["round"]), 409
        if n < 1 or not check_shapes(weights, state["config"]["hidden"]):
            return jsonify(ok=False, reason="bad num_samples or weight shapes"), 400

        state["submissions"].setdefault(rnd, {})[device_id] = {
            "weights": weights, "num_samples": n, "at": time.time(),
        }
        received = state["submissions"][rnd]
        need = state["config"]["min_clients"]
        print(f"[round {rnd}] {device_id} sent weights (n={n}) "
              f"[{len(received)}/{need}]")

        if len(received) >= need:
            state["prev_weights"] = state["weights"]
            state["weights"] = fedavg(received)
            for d in received:
                if d in state["devices"]:
                    state["devices"][d]["rounds"] += 1
            state["history"].append({
                "round": rnd,
                "clients": {d: s["num_samples"] for d, s in received.items()},
                "norms": layer_norms(state["weights"]),
            })
            state["round"] = rnd + 1
            del state["submissions"][rnd]
            print(f"[round {rnd}] aggregated {len(received)} clients -> "
                  f"round {state['round']}")

    return jsonify(ok=True)


# --------------------------------------------------------------- admin ----
@app.before_request
def _admin_guard():
    """Admin auth: HTTP Basic (password only) OR ?pw= query param — the
    latter so the dashboard is easy to open from a phone browser:
    https://<server>/admin?pw=<password>"""
    if request.path.startswith("/admin"):
        auth = request.authorization
        if auth and auth.password == ADMIN_PASSWORD:
            return None
        if request.args.get("pw") == ADMIN_PASSWORD:
            return None
        return Response("auth required", 401,
                        {"WWW-Authenticate": 'Basic realm="M_Fed admin"'})


@app.get("/admin")
def admin_page():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)),
                               "admin.html")


@app.get("/admin/api/state")
def admin_state():
    with lock:
        pending_round = state["submissions"].get(state["round"], {})
        return jsonify(
            config=state["config"],
            config_version=state["config_version"],
            round=state["round"],
            datasets=DATASETS,
            submitted_this_round={d: s["num_samples"]
                                  for d, s in pending_round.items()},
            devices={d: {"status": v["status"],
                         "last_seen_ago": round(time.time() - v["last_seen"]),
                         "rounds": v["rounds"]}
                     for d, v in state["devices"].items()},
            weights=state["weights"],
            prev_weights=state["prev_weights"],
            norms=layer_norms(state["weights"]),
            prev_norms=(layer_norms(state["prev_weights"])
                        if state["prev_weights"] else None),
            history=state["history"],
        )


@app.post("/admin/api/config")
def admin_config():
    body = request.get_json(force=True)
    cfg = dict(DEFAULT_CONFIG)
    try:
        cfg["hidden"] = int(body.get("hidden", cfg["hidden"]))
        cfg["epochs"] = int(body.get("epochs", cfg["epochs"]))
        cfg["lr"] = float(body.get("lr", cfg["lr"]))
        cfg["dataset"] = str(body.get("dataset", cfg["dataset"]))
        cfg["min_clients"] = int(body.get("min_clients", cfg["min_clients"]))
    except (TypeError, ValueError):
        return jsonify(ok=False, reason="bad config values"), 400
    if cfg["dataset"] not in DATASETS:
        return jsonify(ok=False, reason=f"dataset must be one of {DATASETS}"), 400
    for key, (lo, hi) in CONFIG_LIMITS.items():
        cfg[key] = max(lo, min(hi, cfg[key]))

    with lock:
        state["config"] = cfg
        state["config_version"] += 1
        # New experiment: fresh weights sized for the (possibly new)
        # architecture, back to round 1. Devices pick it all up on next fetch.
        state["weights"] = initial_weights(cfg["hidden"],
                                           seed=42 + state["config_version"])
        state["prev_weights"] = None
        state["round"] = 1
        state["submissions"] = {}
        state["history"] = []
        print(f"config v{state['config_version']}: {cfg}")
        return jsonify(ok=True, config=cfg,
                       config_version=state["config_version"])


@app.post("/admin/api/device")
def admin_device():
    body = request.get_json(force=True)
    device_id = body.get("device_id")
    action = body.get("action")
    with lock:
        if device_id not in state["devices"]:
            return jsonify(ok=False, reason="unknown device"), 404
        if action == "approve":
            state["devices"][device_id]["status"] = "approved"
        elif action == "block":
            state["devices"][device_id]["status"] = "blocked"
        elif action == "delete":
            del state["devices"][device_id]
        else:
            return jsonify(ok=False, reason="action must be approve|block|delete"), 400
        print(f"device '{device_id}': {action}")
    return jsonify(ok=True)


@app.post("/admin/api/reset")
def admin_reset():
    with lock:
        state["weights"] = initial_weights(state["config"]["hidden"],
                                           seed=42 + state["config_version"])
        state["prev_weights"] = None
        state["round"] = 1
        state["submissions"] = {}
        state["history"] = []
    print("training reset (config kept)")
    return jsonify(ok=True)


def _lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))  # no traffic actually sent (UDP)
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "<your-laptop-LAN-IP>"


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print("=" * 60)
    print("M_Fed server v3 (FedAvg + admin dashboard) starting.")
    print(f"Devices:   http://{_lan_ip()}:{port}")
    print(f"Dashboard: http://{_lan_ip()}:{port}/admin  "
          f"(password: {'$ADMIN_PASSWORD' if 'ADMIN_PASSWORD' in os.environ else 'madhu'})")
    print("=" * 60)
    app.run(host="0.0.0.0", port=port)
