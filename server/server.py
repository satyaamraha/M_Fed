"""
FedKNN server, v2 — real FedAvg over a tiny neural network.

The model is a 2-16-2 MLP (~80 parameters). The SERVER creates the initial
random weights (every client must start from the same initialization — a
FedAvg requirement) and hands them out via /model. Each phone trains the
net on its private data and posts its full weight set back; when
MIN_CLIENTS distinct devices have submitted for the current round, the
server computes the sample-weighted elementwise average of the weights —
that IS FedAvg — stores it as the new global model, and advances the round.

Run locally:   python3 server.py          (0.0.0.0:8000)
Run on Railway: gunicorn binds via Procfile; PORT comes from the env.

NOTE: port 8000 locally, not 5000 — macOS AirPlay Receiver squats on 5000.
"""

import math
import os
import socket
import threading
import time

from flask import Flask, jsonify, request

app = Flask(__name__)
lock = threading.Lock()

# How many distinct devices must submit before the server aggregates a round.
MIN_CLIENTS = 2

# Model architecture (must match Mlp.kt / simulate_client.py).
N_IN, N_HIDDEN, N_OUT = 2, 16, 2


class Prng:
    """Deterministic PRNG (Java Random's LCG) so the initial global weights
    are reproducible across server restarts."""

    MASK = (1 << 48) - 1

    def __init__(self, seed):
        self.s = (seed ^ 0x5DEECE66D) & self.MASK

    def _next(self, bits):
        self.s = (self.s * 0x5DEECE66D + 0xB) & self.MASK
        return self.s >> (48 - bits)

    def next_double(self):
        return ((self._next(26) << 27) + self._next(27)) / (1 << 53)


def initial_weights(seed=42):
    """Xavier-uniform init for W1/W2, zeros for biases."""
    rng = Prng(seed)

    def xavier(fan_in, fan_out):
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        return [[(rng.next_double() * 2 - 1) * limit for _ in range(fan_out)]
                for _ in range(fan_in)]

    return {
        "W1": xavier(N_IN, N_HIDDEN),
        "b1": [0.0] * N_HIDDEN,
        "W2": xavier(N_HIDDEN, N_OUT),
        "b2": [0.0] * N_OUT,
    }


def check_shapes(w):
    """Reject weight uploads whose shapes don't match the architecture."""
    try:
        return (
            len(w["W1"]) == N_IN and
            all(len(row) == N_HIDDEN for row in w["W1"]) and
            len(w["b1"]) == N_HIDDEN and
            len(w["W2"]) == N_HIDDEN and
            all(len(row) == N_OUT for row in w["W2"]) and
            len(w["b2"]) == N_OUT
        )
    except (KeyError, TypeError):
        return False


def fedavg(submissions):
    """Sample-weighted elementwise average of the submitted weight sets."""
    total_n = sum(s["num_samples"] for s in submissions.values())

    def avg(getter):
        acc = None
        for s in submissions.values():
            w = getter(s["weights"])
            frac = s["num_samples"] / total_n
            if isinstance(w[0], list):  # matrix
                if acc is None:
                    acc = [[0.0] * len(w[0]) for _ in w]
                for i, row in enumerate(w):
                    for j, v in enumerate(row):
                        acc[i][j] += v * frac
            else:  # vector
                if acc is None:
                    acc = [0.0] * len(w)
                for i, v in enumerate(w):
                    acc[i] += v * frac
        return acc

    return {
        "W1": avg(lambda w: w["W1"]),
        "b1": avg(lambda w: w["b1"]),
        "W2": avg(lambda w: w["W2"]),
        "b2": avg(lambda w: w["b2"]),
    }


def weight_norm(w):
    """L2 norm of all parameters — a compact fingerprint for /status."""
    total = 0.0
    for key in ("W1", "W2"):
        for row in w[key]:
            for v in row:
                total += v * v
    for key in ("b1", "b2"):
        for v in w[key]:
            total += v * v
    return math.sqrt(total)


state = {
    "round": 1,
    "weights": initial_weights(),
    # submissions[round] = {device_id: {"weights", "num_samples", "at"}}
    "submissions": {},
    "history": [],  # [{"round", "clients": {id: n}, "weight_norm"}]
}


@app.get("/model")
def get_model():
    with lock:
        return jsonify(round=state["round"], weights=state["weights"])


@app.post("/update")
def update():
    body = request.get_json(force=True)
    try:
        device_id = str(body["device_id"])
        rnd = int(body["round"])
        weights = body["weights"]
        n = int(body["num_samples"])
    except (KeyError, TypeError, ValueError):
        return jsonify(ok=False,
                       reason="need device_id, round, weights, num_samples"), 400
    if n < 1 or not check_shapes(weights):
        return jsonify(ok=False, reason="bad num_samples or weight shapes"), 400

    with lock:
        if rnd != state["round"]:
            return jsonify(ok=False, reason="stale round",
                           current_round=state["round"]), 409

        state["submissions"].setdefault(rnd, {})[device_id] = {
            "weights": weights, "num_samples": n, "at": time.time(),
        }
        received = state["submissions"][rnd]
        print(f"[round {rnd}] {device_id} sent weights (n={n})  "
              f"[{len(received)}/{MIN_CLIENTS}]")

        if len(received) >= MIN_CLIENTS:
            state["weights"] = fedavg(received)
            state["history"].append({
                "round": rnd,
                "clients": {d: s["num_samples"] for d, s in received.items()},
                "weight_norm": round(weight_norm(state["weights"]), 4),
            })
            state["round"] = rnd + 1
            # free the raw uploads; only the aggregate is needed now
            del state["submissions"][rnd]
            print(f"[round {rnd}] aggregated {MIN_CLIENTS} clients -> "
                  f"round {state['round']}, |w|={weight_norm(state['weights']):.4f}")

    return jsonify(ok=True)


@app.get("/status")
def status():
    with lock:
        pending = state["submissions"].get(state["round"], {})
        return jsonify(
            round=state["round"],
            min_clients=MIN_CLIENTS,
            waiting_for=MIN_CLIENTS - len(pending),
            submitted_this_round={d: s["num_samples"] for d, s in pending.items()},
            weight_norm=round(weight_norm(state["weights"]), 4),
            history=state["history"],
        )


@app.post("/reset")
def reset():
    with lock:
        state["round"] = 1
        state["weights"] = initial_weights()
        state["submissions"] = {}
        state["history"] = []
    print("state reset")
    return jsonify(ok=True, round=1)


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
    print("=" * 56)
    print("M_Fed server v2 (neural net FedAvg) starting.")
    print(f"Local phones:  http://{_lan_ip()}:{port}")
    print("=" * 56)
    app.run(host="0.0.0.0", port=port)
