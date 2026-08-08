"""
Simulated device, v3 — mirrors the Android app so the server (and its
admin dashboard) can be tested without phones. Fully server-configured:
dataset recipe, hidden size, epochs and lr all come from /model.

Usage:
  python3 simulate_client.py phoneA [http://127.0.0.1:8000] [rounds]
"""

import json
import math
import sys
import time
import urllib.request

N_IN, N_OUT = 2, 2


# ---------------------------------------------------------------- prng ----
class Prng:
    """Same hand-rolled PRNG as the app's DataGen.kt (Java Random's LCG +
    basic Box-Muller) — identical datasets for the same device id."""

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
    h = 0
    for ch in s:
        h = (31 * h + ord(ch)) & 0xFFFFFFFF
    if h >= 0x80000000:
        h -= 0x100000000
    return h


# ---------------------------------------------------------------- data ----
def make_private_data(device_id, dataset):
    """Same recipes and PRNG draw order as DataGen.kt:
    blobs: gauss,gauss   moons: nextDouble,gauss,gauss
    xor: nextDouble,nextDouble,gauss,gauss"""
    h = abs(java_string_hash(device_id))
    noise = 0.7 + (h % 100) / 100.0 * 1.5
    n = 60 + h % 80
    rng = Prng(h)
    data = []
    for i in range(n):
        if dataset == "moons":
            label = i % 2
            t = rng.next_double() * math.pi
            if label == 0:
                cx, cy = 3.0 + 2.4 * math.cos(t), 3.0 + 2.0 * math.sin(t)
            else:
                cx, cy = 5.0 - 2.4 * math.cos(t), 4.6 - 2.0 * math.sin(t)
            data.append(((cx + rng.gauss() * noise * 0.35,
                          cy + rng.gauss() * noise * 0.35), label))
        elif dataset == "xor":
            u = rng.next_double() * 2 - 1
            v = rng.next_double() * 2 - 1
            label = 1 if (u > 0) != (v > 0) else 0
            data.append(((4.0 + 2.6 * u + rng.gauss() * noise * 0.25,
                          4.0 + 2.6 * v + rng.gauss() * noise * 0.25), label))
        else:  # blobs
            label = i % 2
            c = 2.0 if label == 0 else 6.0
            data.append(((c + rng.gauss() * noise,
                          c + rng.gauss() * noise), label))
    return data, noise


# ----------------------------------------------------------------- mlp ----
def normalize(p):
    return ((p[0] - 4.0) / 2.0, (p[1] - 4.0) / 2.0)


class Mlp:
    """2-H-2 MLP, H read from the weights themselves — mirror of Mlp.kt."""

    def __init__(self, w):
        self.W1 = [row[:] for row in w["W1"]]
        self.b1 = w["b1"][:]
        self.W2 = [row[:] for row in w["W2"]]
        self.b2 = w["b2"][:]
        self.H = len(self.b1)

    def to_dict(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def norm_line(self):
        nm = lambda m: math.sqrt(sum(v * v for r in m for v in r))
        nv = lambda v: math.sqrt(sum(x * x for x in v))
        return (f"|W1|={nm(self.W1):.3f} |b1|={nv(self.b1):.3f} "
                f"|W2|={nm(self.W2):.3f} |b2|={nv(self.b2):.3f}")

    def _hidden(self, x):
        return [max(0.0, x[0] * self.W1[0][h] + x[1] * self.W1[1][h] + self.b1[h])
                for h in range(self.H)]

    def _logits(self, h):
        return [self.b2[o] + sum(h[i] * self.W2[i][o] for i in range(self.H))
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
            gW1 = [[0.0] * self.H for _ in range(N_IN)]
            gB1 = [0.0] * self.H
            gW2 = [[0.0] * N_OUT for _ in range(self.H)]
            gB2 = [0.0] * N_OUT

            for idx, (_, label) in enumerate(data):
                x = xs[idx]
                h = self._hidden(x)
                p = self._softmax(self._logits(h))
                d_logits = [(p[o] - (1.0 if o == label else 0.0)) / n
                            for o in range(N_OUT)]
                for i in range(self.H):
                    for o in range(N_OUT):
                        gW2[i][o] += h[i] * d_logits[o]
                for o in range(N_OUT):
                    gB2[o] += d_logits[o]
                for i in range(self.H):
                    if h[i] <= 0.0:
                        continue  # ReLU gate
                    dh = sum(d_logits[o] * self.W2[i][o] for o in range(N_OUT))
                    gW1[0][i] += x[0] * dh
                    gW1[1][i] += x[1] * dh
                    gB1[i] += dh

            for i in range(N_IN):
                for h in range(self.H):
                    self.W1[i][h] -= lr * gW1[i][h]
            for h in range(self.H):
                self.b1[h] -= lr * gB1[h]
            for i in range(self.H):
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


def run_round(base, device_id):
    status, model = http_json("GET", f"{base}/model?device_id={device_id}")
    if status == 403:
        print(f"[{device_id}] {model.get('reason')} — "
              f"approve this device in {base}/admin, then rerun")
        return False

    rnd, cfg_v, cfg = model["round"], model["config_version"], model["config"]
    data, noise = make_private_data(device_id, cfg["dataset"])
    mlp = Mlp(model["weights"])
    acc_before = mlp.accuracy(data)

    mlp.train(data, cfg["epochs"], cfg["lr"])
    print(f"[{device_id}] round {rnd} (cfg v{cfg_v}, {cfg['dataset']}, "
          f"H={cfg['hidden']}, n={len(data)}): global acc {acc_before:.2%} "
          f"-> local acc {mlp.accuracy(data):.2%}")

    status, resp = http_json("POST", f"{base}/update", {
        "device_id": device_id, "round": rnd, "config_version": cfg_v,
        "weights": mlp.to_dict(), "num_samples": len(data),
    })
    if status != 200:
        print(f"[{device_id}] update rejected: {resp.get('reason')}")
        return False

    while True:
        time.sleep(1)
        status, model = http_json("GET", f"{base}/model?device_id={device_id}")
        if status != 200:
            continue
        if model["config_version"] != cfg_v:
            print(f"[{device_id}] config changed mid-round")
            return False
        if model["round"] > rnd:
            g = Mlp(model["weights"])
            print(f"[{device_id}] round {rnd} done -> global acc "
                  f"{g.accuracy(data):.2%}  {g.norm_line()}")
            return True


if __name__ == "__main__":
    device_id = sys.argv[1] if len(sys.argv) > 1 else "phoneA"
    base = (sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000").rstrip("/")
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    for _ in range(rounds):
        if not run_round(base, device_id):
            break
