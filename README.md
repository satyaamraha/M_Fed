# M_Fed — 2-phone federated learning demo (v2: real FedAvg)

A minimal but real federated learning system. Two Android devices each hold
private data and train a tiny neural network locally; a Flask server hands
out the global weights and **averages the trained weights** (sample-weighted,
elementwise — the actual FedAvg algorithm). Raw data never leaves a device.

The model is a 2-16-2 MLP (~80 parameters, softmax + cross-entropy,
full-batch gradient descent) hand-written in both Kotlin and Python — no
TensorFlow/PyTorch anywhere.

```
[Phone A]  --HTTP-->  [Flask server]  <--HTTP--  [Phone B]
 train w on            w_new = Σ nᵢwᵢ / Σ nᵢ     train w on
 private data          (FedAvg, waits for 2)     private data
```

Round protocol: GET `/model` (round + full weight set, server-initialized so
all clients share one starting point) → train locally 200 epochs → POST
`/update` (weights + sample count) → server averages when both devices have
submitted → phones poll `/model`, adopt the new global weights. Repeat.

## Layout

- `server/server.py` — aggregation server (Flask, in-memory state, port 8000
  locally — macOS AirPlay squats on 5000; honors `$PORT` for Railway)
- `server/simulate_client.py` — Python replica of the phone (identical
  datasets via a shared hand-rolled PRNG; same MLP + training loop)
- `server/Procfile`, `server/requirements.txt` — Railway deployment
  (**1 gunicorn worker only** — round state is in memory)
- `android/` — the app (Kotlin, zero third-party deps). Prebuilt APK:
  `android/app/build/outputs/apk/debug/app-debug.apk`

## Run locally

```
cd server && python3 server.py
```

Install the APK on both devices (serve it over WiFi:
`cd android/app/build/outputs/apk/debug && python3 -m http.server 8080`,
then download `http://<laptop-ip>:8080/app-debug.apk` in Chrome).

In the app on each device: Server URL = `http://<laptop-ip>:8000`, device id
`phoneA` on one / `phoneB` on the other (ids seed the synthetic non-IID
private datasets), then tap **Run federated round** on both.

`curl -X POST http://<server>/reset` starts over (round 1, fresh weights).

## Test without phones

```
cd server
python3 server.py &
python3 simulate_client.py phoneA http://127.0.0.1:8000 3 &
python3 simulate_client.py phoneB http://127.0.0.1:8000 3 &
wait
```

Verified 3 rounds end-to-end (2026-08-08): round 1 random global model
scores 82%/75% on the two devices' data → after one FedAvg round the global
model scores 89%/94% on data it partially never saw; stable thereafter.

## Deploy globally (Railway)

The server is Railway-ready. Push this folder to GitHub, then in Railway:
New Project → Deploy from GitHub repo → set **Root Directory = `server`**.
Railway reads the Procfile, injects `$PORT`, and gives an HTTPS URL —
enter that URL (e.g. `https://m-fed-production.up.railway.app`) in the app
and the phones can be on any network, not just your WiFi.

Caveats for a public deployment: no auth (anyone with the URL can submit
weights or reset) and in-memory state (a redeploy/restart loses the round).
Fine for a demo; add a shared-secret header + a database if it ever matters.

## v3: server-side experiment dashboard

`/admin` (password: `$ADMIN_PASSWORD` env, default `madhu`; open as
`/admin?pw=<password>` or via HTTP Basic auth) gives the experiment owner:

- **Model & training config** — hidden layer size H (2-64), local epochs,
  learning rate, dataset recipe, min clients per round. Applying a config
  re-initializes the global model and restarts at round 1; devices pick
  everything up automatically on their next fetch (nothing is hardcoded in
  the app any more).
- **Dataset recipes** — `blobs`, `moons`, `xor`; the server only names the
  recipe, every device GENERATES its own data locally (still non-IID via
  device-id-seeded noise/count). Raw data never reaches the server.
- **Device admission** — new devices appear as *pending* on first contact;
  only *approved* devices can fetch the model or submit weights; *block*
  works too. The app shows "awaiting admin approval" until approved.
- **Weights viewer** — current global weights as color-coded tables
  (red +, blue −), with a toggle to the previous round's weights.
- **Round history** — who participated, sample counts, per-layer norms.

Config changes are versioned; a device that trained under an old config
gets a 409 and refetches, so mid-round changes can't mix architectures.

## Version history

- **v2.0** — real FedAvg: KNN replaced with the 2-16-2 MLP; server
  initializes and averages full weight sets. `Mlp.kt` / `Mlp` class.
- v1.1 — fix: Android 15+ edge-to-edge hid the top of the UI
  (`fitsSystemWindows`).
- v1 — federated *hyperparameter tuning*: phones sent their LOO-CV-best
  KNN `k`, server averaged the k values (weighted, rounded to odd).

## Next steps

1. **Differential privacy**: clip + noise each phone's weight delta before
   sending.
2. **Timeout aggregation**: aggregate whoever responded within N seconds
   instead of waiting for everyone (how production FL handles stragglers).
3. Persist server state (SQLite) so Railway restarts don't reset training.
