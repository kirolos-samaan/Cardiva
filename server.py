"""Cardiva backend v2: model + live PE-risk engine + Pico /ingest + website.

Run:   python server.py
Open:  http://127.0.0.1:8000/cardiva-dashboard.html

What is new vs v1
- /live        : the server itself builds the 28 features from the Pico stream (10 s window),
                 runs the model, smooths the result and applies a persistence + vitals check.
                 Works even if the dashboard is closed.
- /profile     : set age / sex once (the Pico does not know them).
- Skin -> core temperature offset (DS18B20 on the skin reads ~2-3 C below core temp).
- Thread-safe, input range checks, CORS for LAN, bounded memory.
"""
import itertools
import os
import socket
import threading
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import uvicorn
from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent

# ---------------- settings ----------------
SKIN_TO_CORE_OFFSET = float(os.getenv("SKIN_TO_CORE_OFFSET", "2.5"))  # calibrate vs a real thermometer!
WINDOW_S = 10          # feature window (same as the dashboard)
EMA_ALPHA = 0.25       # smoothing of the probability (1 = no smoothing)
PERSIST_S = 10         # model must stay >= threshold this long before the label becomes "high"
HR_HI, SPO2_LO, TEMP_HI = 100.0, 94.0, 37.5   # simple vitals flags (explainable layer)
MODEL_FILE = os.getenv("CARDIVA_MODEL", "preclot_model.joblib")
INGEST_KEY = os.getenv("INGEST_KEY", "")      # secret key the Pico must send; empty = no check (local use)

bundle = joblib.load(HERE / MODEL_FILE)
MODEL = bundle["model"]
THRESHOLD = float(bundle["threshold"])
FEATURES = list(bundle["features"])
REQUIRED = ("age", "sex", "ecg_hr_bpm", "spo2_mean_pct", "body_temp_mean_c")

app = FastAPI(title="Cardiva PreClot API")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(127\.0\.0\.1|localhost|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)(:\d+)?",
    allow_methods=["*"], allow_headers=["*"],
)
LOCK = threading.Lock()


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


def run_model(feats: dict) -> dict:
    row = [float(feats[k]) if _finite(feats.get(k)) else np.nan for k in FEATURES]
    p = float(MODEL.predict_proba(np.array([row], dtype=float))[0, 1])
    return {
        "probability": p, "threshold": THRESHOLD, "label": "high" if p >= THRESHOLD else "low",
        "inputs_used": int(sum(not np.isnan(v) for v in row)), "inputs_total": len(FEATURES),
        "missing_features": [FEATURES[i] for i, v in enumerate(row) if np.isnan(v)],
    }


class Reading(BaseModel):
    features: dict[str, float | None]


@app.get("/health")
def health():
    return {"ok": True, "threshold": THRESHOLD, "n_features": len(FEATURES), "skin_offset": SKIN_TO_CORE_OFFSET}


@app.post("/predict")
def predict(r: Reading):
    miss = [k for k in REQUIRED if r.features.get(k) is None]
    if miss:
        raise HTTPException(status_code=422, detail={"error": "missing required inputs", "fields": miss})
    if not all(np.isfinite(v) for v in r.features.values() if v is not None):
        raise HTTPException(status_code=422, detail="feature values must be finite")
    out = run_model(r.features)
    out["model_output_note"] = "Experimental model output; not a clinical diagnosis or validated probability."
    return out


# ---------------- Pico link ----------------
READINGS: deque = deque(maxlen=500)
WIN: deque = deque(maxlen=60)            # (t, hr, spo2, temp, acc_mag) snapshots for the live engine
PROFILE = {"age": None, "sex": None}
LIVE = {"ema": None, "above_since": None, "last": None, "hist": deque(maxlen=300), "latest_vals": {}}
_seq = itertools.count(1)
LIMITS = {"hr": (20, 250), "spo2": (50, 100), "temp": (25, 45)}   # physically plausible, else dropped


@app.post("/ingest")
def ingest(payload: dict[str, Any] = Body(...), x_api_key: str = Header(default="")):
    if INGEST_KEY and x_api_key != INGEST_KEY:
        raise HTTPException(status_code=401, detail="bad key")
    payload = {k.replace("skin_temp_", "body_temp_"): v for k, v in payload.items()}
    clean = {k: float(v) for k, v in payload.items() if _finite(v)}
    for k, (lo, hi) in LIMITS.items():                 # drop sensor glitches instead of feeding them to the AI
        if k in clean and not lo <= clean[k] <= hi:
            del clean[k]
    if "temp" in clean:                                # skin -> estimated core temperature
        clean["temp_skin_raw"] = clean["temp"]
        clean["temp"] = round(clean["temp"] + SKIN_TO_CORE_OFFSET, 2)
    for k in ("ecg", "ppg"):
        v = payload.get(k)
        if isinstance(v, list):
            clean[k] = [float(x) for x in v[:400] if _finite(x)]
    n = next(_seq)
    now = time.time()
    with LOCK:
        READINGS.append({"seq": n, "t": now, **clean})
        hr = clean.get("hr", clean.get("ppg_pulse_rate_bpm"))
        acc = float(np.sqrt(clean.get("ax", 0) ** 2 + clean.get("ay", 0) ** 2 + clean.get("az", 1) ** 2))
        WIN.append((now, hr, clean.get("spo2"), clean.get("temp"), acc))
        LIVE["latest_vals"] = {k: v for k, v in clean.items() if k not in ("ecg", "ppg")}
    return {"ok": True, "seq": n}


@app.get("/latest")
def latest(after: int = 0):
    with LOCK:
        seq = READINGS[-1]["seq"] if READINGS else 0
        if after < 0:
            return {"seq": seq, "readings": []}
        return {"seq": seq, "readings": [r for r in READINGS if r["seq"] > after][-100:]}


# ---------------- live PE-risk engine ----------------
class Profile(BaseModel):
    age: float
    sex: int          # use the same coding as the training data (e.g. 0 = female, 1 = male)


@app.post("/profile")
def set_profile(p: Profile):
    if not 1 <= p.age <= 110:
        raise HTTPException(422, "age out of range")
    PROFILE.update(age=p.age, sex=p.sex)
    return {"ok": True, **PROFILE}


def _stats(a):
    return (float(np.mean(a)), float(np.min(a)), float(np.max(a))) if len(a) else (np.nan,) * 3


def build_features(age, sex):
    now = time.time()
    W = [w for w in WIN if w[0] >= now - WINDOW_S]
    hr = [w[1] for w in W if w[1] is not None]
    sp = [w[2] for w in W if w[2] is not None]
    tp = [w[3] for w in W if w[3] is not None]
    ac = [w[4] for w in W]
    f = {"age": age, "sex": sex}
    if not (hr and sp and tp):
        return f, W
    hm, _, _ = _stats(hr)
    sm, smin, smax = _stats(sp)
    tm, tmin, tmax = _stats(tp)
    a_sd = float(np.std(ac)) if ac else 0.0
    f.update(
        ecg_hr_bpm=hm, ecg_rr_mean_ms=60000 / hm, ppg_pulse_rate_bpm=hm,
        spo2_mean_pct=sm, spo2_min_pct=smin, spo2_delta_pct=sp[-1] - sp[0], spo2_range=smax - smin,
        imu_acc_mag_mean_g=float(np.mean(ac)), imu_acc_mag_std_g=a_sd,
        motion_artifact_flag=0 if a_sd < 0.09 else (1 if a_sd < 0.30 else 2),
        body_temp_mean_c=tm, body_temp_min_c=tmin, body_temp_max_c=tmax, temp_range=tmax - tmin,
        hr_per_age=hm / age if age else np.nan,
    )
    v = LIVE["latest_vals"]
    for k in FEATURES:                                  # values measured by the Pico win over derived ones
        if k in v and _finite(v[k]) and k not in ("age", "sex"):
            f[k] = v[k]
    if _finite(v.get("ecg_hr_bpm")) and _finite(v.get("ppg_pulse_rate_bpm")):
        f["hr_ppg_gap"] = abs(v["ecg_hr_bpm"] - v["ppg_pulse_rate_bpm"])
    if _finite(v.get("ecg_sdnn_ms")) and _finite(v.get("ecg_rmssd_ms")) and v["ecg_rmssd_ms"] > 0:
        f["sdnn_rmssd_ratio"] = v["ecg_sdnn_ms"] / v["ecg_rmssd_ms"]
    return f, W


@app.get("/live")
def live(age: float | None = None, sex: int | None = None):
    """Current PE-risk estimate computed from the Pico stream. Call it once per second."""
    age = age if age is not None else PROFILE["age"]
    sex = sex if sex is not None else PROFILE["sex"]
    with LOCK:
        f, W = build_features(age, sex)
        age_s = time.time() - WIN[-1][0] if WIN else None
    if age_s is None or age_s > 3:
        return {"status": "no_data", "message": "No readings from the Pico in the last 3 s"}
    miss = [k for k in REQUIRED if not _finite(f.get(k))]
    if miss:
        return {"status": "waiting", "missing_required": miss,
                "message": "Need " + ", ".join(miss) + " (age/sex via POST /profile; HR+SpO2+temp from the Pico)"}
    if f.get("motion_artifact_flag") == 2:
        return {"status": "motion", "message": "Heavy motion - holding the last estimate",
                "last": LIVE["last"]}
    out = run_model(f)
    p = out["probability"]
    with LOCK:
        LIVE["ema"] = p if LIVE["ema"] is None else EMA_ALPHA * p + (1 - EMA_ALPHA) * LIVE["ema"]
        ps = LIVE["ema"]
        now = time.time()
        if ps >= THRESHOLD:
            LIVE["above_since"] = LIVE["above_since"] or now
        else:
            LIVE["above_since"] = None
        sustained = LIVE["above_since"] is not None and now - LIVE["above_since"] >= PERSIST_S
        flags = []
        if f["ecg_hr_bpm"] > HR_HI: flags.append("tachycardia")
        if f["spo2_mean_pct"] < SPO2_LO: flags.append("low SpO2")
        if f["body_temp_mean_c"] >= TEMP_HI: flags.append("raised temperature")
        level = "alert" if (sustained and len(flags) >= 2) else "watch" if (ps >= THRESHOLD or len(flags) >= 2) else "normal"
        res = {
            "status": "ok", "probability_raw": p, "probability": ps, "threshold": THRESHOLD,
            "model_label": out["label"], "sustained_s": 0 if not LIVE["above_since"] else round(now - LIVE["above_since"], 1),
            "vitals_flags": flags, "alert_level": level,
            "inputs_used": out["inputs_used"], "inputs_total": out["inputs_total"],
            "missing_features": out["missing_features"],
            "vitals": {k: round(f[k], 2) for k in ("ecg_hr_bpm", "spo2_mean_pct", "body_temp_mean_c")},
            "note": "Research prototype. Not a diagnosis and not clinically validated.",
        }
        LIVE["last"] = res
        LIVE["hist"].append({"t": now, "p": ps})
    return res


@app.get("/live/history")
def live_history():
    with LOCK:
        return list(LIVE["hist"])


class Location(BaseModel):
    lat: float
    lon: float


@app.post("/location")
def set_location(p: Location):
    """Laptop location, sent by the dashboard (browser geolocation)."""
    if not (-90 <= p.lat <= 90 and -180 <= p.lon <= 180):
        raise HTTPException(422, "location out of range")
    LIVE["browser_loc"] = (p.lat, p.lon)
    return {"ok": True}


# Serves cardiva.html, cardiva-dashboard.html ... (must stay last)
app.mount("/", StaticFiles(directory=HERE, html=True), name="site")


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


if __name__ == "__main__":
    ip = lan_ip()
    print(f"\nDashboard (this PC):   http://127.0.0.1:8000/cardiva-dashboard.html")
    print(f"Live AI output:        http://127.0.0.1:8000/live")
    print(f"Pico SERVER address:   http://{ip}:8000   <- put this IP in SERVER_HOST in main.py")
    print(f"Skin->core offset:     +{SKIN_TO_CORE_OFFSET} C (set env SKIN_TO_CORE_OFFSET to calibrate)\n")
    import sys
    import telegram_alert
    telegram_alert.start(sys.modules[__name__])
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
