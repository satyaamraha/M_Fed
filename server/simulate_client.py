"""
Simulated phone client, v2 — mirrors the Android app's neural-net logic so
the server can be tested end-to-end without phones. (Datasets are IDENTICAL
to the app's for the same device id; trained weights are near-identical —
both sides use plain IEEE-754 doubles but libm exp/log may differ in the
last bits, which is irrelevant for the demo.)

Usage:
  python3 simulate_client.py phoneA [http://127.0.0.1:8000] [rounds]
  python3 simulate_client.py phoneB [http://127.0.0.1:8000] [rounds]
"""

import json
import math
import sys
import time
import urllib.request

# Same local-training config as MainActivity.kt.
LOCAL_EPOCHS = 200
LEARNING_RATE = 0.3

N_IN, N_HIDDEN, N_OUT = 2, 16, 2


# ---------------------------------------------------------------- data ----
class Prng:
    """Same hand-rolled PRNG as the app's DataGen.kt (Java Random's LCG +
    basic Box-Muller), so Python and the phone generate IDENTICAL datasets
    from the same device id."""

    MASK = (1 << 48) - 1

    def __init__(self, seed):
        self.s = (seed ^ 0x5DEECE66D) & self.MASK

    def _next(self, bits):
        self.s = (self.s * 0x5DEECE66D + 0xB) & self.MASK
        return self.s >> (48 - bits)

    def next_double(self):
        return ((self._next(26) << 27) + self._next(27)) / (1 << 53)

    def gauss(self):
        u1 = max(self.next_double(), 1e-12)  # guard log(0)
        u2 = self.next_double()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def java_string_hash(s):
    """Kotlin/Java String.hashCode() — the app seeds its PRNG with this."""
    h = 0
    for ch in s:
        h = (31 * h + ord(ch)) & 0xFFFFFFFF
    if h >= 0x80000000:
        h -= 0x100000000
    return h


def make_private_data(device_id):
    """Two 2-D Gaussian classes at (2,2) and (6,6); noise level and sample
    count derive from the device id, so different phones get non-IID data."""
    h = abs(java_string_hash(device_id))
    noise = 0.7 + (h % 100) / 100.0 * 1.5      # sd in [0.7, 2.2)
    n = 60 + h % 80                            # 60..139 samples
    rng = Prng(h)
    data = []
    for i in range(n):
        label = i % 2
        cx, cy = (2.0, 2.0) if label == 0 else (6.0, 6.0)
        x = cx + rng.gauss() * noise
        y = cy + rng.gauss() * noise
        data.append(((x, y), label))
    return data, noise


# ----------------------------------------------------------------- mlp ----
def normalize(p):
    return ((p[0] - 4.0) / 2.0, (p[1] - 4.0) / 2.0)


class Mlp:
    """2-16-2 MLP, full-batch GD — mirror of the app's Mlp.kt."""

    def __init__(self, w):
        self.W1 = [row[:] for row in w["W1"]]
        self.b1 = w["b1"][:]
        self.W2 = [row[:] for row in w["W2"]]
        self.b2 = w["b2"][:]

    def to_dict(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def _hidden(self, x):
        return [max(0.0, x[0] * self.W1[0][h] + x[1] * self.W1[1][h] + self.b1[h])
                for h in range(N_HIDDEN)]

    def _logits(self, h):
        return [self.b2[o] + sum(h[i] * self.W2[i][o] for i in range(N_HIDDEN))
                for o in range(N_OUT)]

    @staticmethod
    def _softmax(z):
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = sum(e)
        return [v / s for v in e]

    def predict(self, p):
        z = self._logits(self._hidden(normalize(p)))
        return 1 if z[1] > z[0] else 0

    def accuracy(self, data):
        return sum(1 for p, label in data if self.predict(p) == label) / len(data)

    def train(self, data, epochs, lr):
        n = len(data)
        xs = [normalize(p) for p, _ in data]
        for _ in range(epochs):
            gW1 = [[0.0] * N_HIDDEN for _ in range(N_IN)]
            gB1 = [0.0] * N_HIDDEN
            gW2 = [[0.0] * N_OUT for _ in range(N_HIDDEN)]
            gB2 = [0.0] * N_OUT

            for idx, (_, label) in enumerate(data):
                x = xs[idx]
                h = self._hidden(x)
                p = self._softmax(self._logits(h))
                d_logits = [(p[o] - (1.0 if o == label else 0.0)) / n
                            for o in range(N_OUT)]
                for i in range(N_HIDDEN):
                    for o in range(N_OUT):
                        gW2[i][o] += h[i] * d_logits[o]
                for o in range(N_OUT):
                    gB2[o] += d_logits[o]
                for i in range(N_HIDDEN):
                    if h[i] <= 0.0:
                        continue  # ReLU gate
                    dh = sum(d_logits[o] * self.W2[i][o] for o in range(N_OUT))
                    gW1[0][i] += x[0] * dh
                    gW1[1][i] += x[1] * dh
                    gB1[i] += dh

            for i in range(N_IN):
                for h in range(N_HIDDEN):
                    self.W1[i][h] -= lr * gW1[i][h]
            for h in range(N_HIDDEN):
                self.b1[h] -= lr * gB1[h]
            for i in range(N_HIDDEN):
                for o in range(N_OUT):
                    self.W2[i][o] -= lr * gW2[i][o]
            for o in range(N_OUT):
                self.b2[o] -= lr * gB2[o]


# ------------------------------------------------------------- network ----
def http_json(method, url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def run_round(base, device_id, data):
    _, model = http_json("GET", f"{base}/model")
    rnd = model["round"]
    mlp = Mlp(model["weights"])
    acc_before = mlp.accuracy(data)

    mlp.train(data, LOCAL_EPOCHS, LEARNING_RATE)
    acc_local = mlp.accuracy(data)
    print(f"[{device_id}] round {rnd}: global acc {acc_before:.2%} "
          f"-> trained local acc {acc_local:.2%}, sending weights")

    status, resp = http_json("POST", f"{base}/update", {
        "device_id": device_id, "round": rnd,
        "weights": mlp.to_dict(), "num_samples": len(data),
    })
    if status == 409:
        print(f"[{device_id}] stale round, refetching")
        return

    while True:  # poll until the server aggregates the round
        time.sleep(1)
        _, model = http_json("GET", f"{base}/model")
        if model["round"] > rnd:
            global_mlp = Mlp(model["weights"])
            print(f"[{device_id}] round {rnd} done -> global model "
                  f"local acc {global_mlp.accuracy(data):.2%}")
            return


if __name__ == "__main__":
    device_id = sys.argv[1] if len(sys.argv) > 1 else "phoneA"
    base = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000").rstrip("/")
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    data, noise = make_private_data(device_id)
    print(f"[{device_id}] private data: {len(data)} samples, noise sd={noise:.2f}")
    for _ in range(rounds):
        run_round(base, device_id, data)
