"""
main.py — NILM Smart Meter API with 7 Agentic AI Endpoints
Powered by CNNTransformerNILM (TorchScript) + Google Gemini API
"""

import os, json, math, sqlite3
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import google.generativeai as genai
from model import APPLIANCE_NAMES, ON_THRESHOLDS, WINDOW_SIZE

# Appliances exposed via API (dish_washer excluded from output)
EXCLUDED = {"dish_washer"}
API_APPLIANCES = [a for a in APPLIANCE_NAMES if a not in EXCLUDED]

# ── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(title="NILM Smart Meter API", version="2.0",
              description="Production NILM API: 7 Agentic AI features + HybridNILM + Gemini")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

GOOGLE_API_KEY     = os.getenv("GOOGLE_API_KEY", "")
TARIFF_INR_PER_KWH = float(os.getenv("TARIFF_INR_PER_KWH", "8.0"))

if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

# ── Load Model (TorchScript) ──────────────────────────────────────────────────

MODEL_PATH = "nilm_model.pt"
if os.path.exists(MODEL_PATH):
    model = torch.jit.load(MODEL_PATH, map_location="cpu")
    model.eval()
    print(f"[NILM] Loaded TorchScript model from {MODEL_PATH}")
else:
    model = None
    print(f"[NILM] WARNING: {MODEL_PATH} not found — inference will fail")

# ── Load Stats ────────────────────────────────────────────────────────────────

_DEFAULT_STATS = {
    "mean": 522.0, "std": 814.0,
    "appliance_max": [3100.0, 300.0, 2500.0, 3000.0, 2500.0],
    "appliance_min": [0.0, 0.0, 0.0, 0.0, 0.0],
    "appliance_names": APPLIANCE_NAMES,           # full 5 from model
}
_DEFAULT_BASELINES = {
    "kettle":          {"mean_watts":2000.0,"std_watts":300.0, "mean_daily_hours":0.2, "mean_cycles_per_day":5},
    "fridge":          {"mean_watts":80.0,  "std_watts":20.0,  "mean_daily_hours":12.0,"mean_cycles_per_day":1},
    "washing_machine": {"mean_watts":950.0, "std_watts":180.0, "mean_daily_hours":1.5, "mean_cycles_per_day":1},
    "microwave":       {"mean_watts":900.0, "std_watts":150.0, "mean_daily_hours":0.2, "mean_cycles_per_day":3},
}

STATS     = json.load(open("norm_stats.json"))    if os.path.exists("norm_stats.json")    else _DEFAULT_STATS
BASELINES = json.load(open("agent_baselines.json")) if os.path.exists("agent_baselines.json") else _DEFAULT_BASELINES
APPLIANCES = API_APPLIANCES   # 4 appliances exposed to all endpoints

# ── SQLite DB ─────────────────────────────────────────────────────────────────

DB = "nilm_history.db"

def init_db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, ts TEXT,
        appliance TEXT, watts REAL, state INTEGER, confidence REAL)""")
    con.execute("CREATE INDEX IF NOT EXISTS idx_user_ts ON predictions(user_id, ts)")
    con.commit(); con.close()

init_db()

def save_prediction(user_id: str, results: dict):
    con = sqlite3.connect(DB)
    ts = datetime.utcnow().isoformat()
    con.executemany(
        "INSERT INTO predictions(user_id,ts,appliance,watts,state,confidence) VALUES(?,?,?,?,?,?)",
        [(user_id, ts, a, results["appliance_power_watts"][a],
          int(results["appliance_states"][a]), results["confidence"][a]) for a in APPLIANCES]
    )
    con.commit(); con.close()

def get_history(user_id: str, days: int = 30):
    con = sqlite3.connect(DB)
    since = (datetime.utcnow() - timedelta(days=days)).isoformat()
    rows = con.execute(
        "SELECT ts,appliance,watts,state,confidence FROM predictions WHERE user_id=? AND ts>? ORDER BY ts",
        (user_id, since)).fetchall()
    con.close(); return rows

# ── Inference Helper ──────────────────────────────────────────────────────────
# TorchScript model outputs a single tensor: [B, T, A] (power traces)
# We take mean over T for a scalar value and apply ON_THRESHOLDS for state.
# Note: MC-Dropout does NOT work with TorchScript (.train() is ignored),
# so we use a single deterministic pass + output variance as uncertainty proxy.

def run_inference(agg: list) -> dict:
    """Run inference on a 480-sample aggregate window."""
    if model is None:
        raise HTTPException(503, "Model not loaded")

    x  = (np.array(agg, dtype=np.float32) - STATS["mean"]) / max(STATS["std"], 1e-6)
    xt = torch.tensor(x).unsqueeze(0).unsqueeze(0)   # [1, 1, 480]

    with torch.no_grad():
        pw_traces = model(xt)                         # [1, 480, 5]

    pw_traces = pw_traces.squeeze(0).numpy()          # [480, 5]
    amax = np.array(STATS["appliance_max"])

    # Build index map: model channel index → appliance name (for all 5)
    all_names = STATS.get("appliance_names", APPLIANCE_NAMES)

    power_watts  = {}
    states       = {}
    confidence   = {}
    uncertainty  = {}

    for i, name in enumerate(all_names):
        if name in EXCLUDED:
            continue                              # skip dish_washer
        trace_w  = np.clip(pw_traces[:, i] * amax[i], 0.0, None)
        mean_w   = float(trace_w.mean())
        std_w    = float(trace_w.std())
        thresh   = ON_THRESHOLDS.get(name, 10.0)
        on_frac  = float((trace_w > thresh).mean())
        is_on    = on_frac > 0.3

        power_watts[name] = round(mean_w, 2)
        states[name]      = is_on
        confidence[name]  = round(on_frac, 3)
        uncertainty[name] = round(std_w, 2)

    return {
        "appliance_power_watts":  power_watts,
        "appliance_states":       states,
        "confidence":             confidence,
        "uncertainty_watts":      uncertainty,
        "total_predicted_watts":  round(sum(power_watts.values()), 2),
    }

# ── Gemini Helper ─────────────────────────────────────────────────────────────

def gemini_generate(prompt: str, max_tokens: int = 200) -> Optional[str]:
    if not GOOGLE_API_KEY: return None
    try:
        gm = genai.GenerativeModel("gemini-2.0-flash",
             generation_config=genai.GenerationConfig(max_output_tokens=max_tokens))
        return gm.generate_content(prompt).text.strip()
    except Exception as e:
        print(f"[Gemini] {e}"); return None

# ═════════════════════════════════════════════════════════════════════════════
# ENDPOINT 0 — Core NILM Predict
# ═════════════════════════════════════════════════════════════════════════════

class PredictRequest(BaseModel):
    aggregate_watts: list[float]   # exactly 480 readings (480 × 6 s = 48 min)
    user_id: str

@app.post("/predict", tags=["Core"])
async def predict(req: PredictRequest, bg: BackgroundTasks):
    if len(req.aggregate_watts) != WINDOW_SIZE:
        raise HTTPException(400, f"Exactly {WINDOW_SIZE} readings required (480 × 6 s = 48-min window)")
    result = run_inference(req.aggregate_watts)
    bg.add_task(save_prediction, req.user_id, result)
    return result

# ═════════════════════════════════════════════════════════════════════════════
# AGENT 1 — Anomaly Detective
# ═════════════════════════════════════════════════════════════════════════════

class AnomalyRequest(BaseModel):
    aggregate_watts: list[float]
    user_id: str
    outdoor_temp_c: Optional[float] = None

@app.post("/agent/anomaly-detective", tags=["Agents"])
async def anomaly_detective(req: AnomalyRequest):
    result = run_inference(req.aggregate_watts)
    alerts = []
    for app in APPLIANCES:
        if not result["appliance_states"][app]: continue
        pw  = result["appliance_power_watts"][app]
        unc = result["uncertainty_watts"][app]
        bm  = BASELINES[app]["mean_watts"]
        bs  = BASELINES[app]["std_watts"]
        z   = (pw - bm) / max(bs, 1.0)
        if z > 2.5 and unc <= 0.2 * max(pw, 1.0):
            pct = round((pw - bm) / max(bm,1.0) * 100, 1)
            note = (f" (Outdoor: {req.outdoor_temp_c}°C — may be expected)"
                    if req.outdoor_temp_c and app in ("air_conditioner","heater") else "")
            alerts.append({
                "appliance": app, "severity": "HIGH" if z > 4.0 else "MEDIUM",
                "z_score": round(float(z),2), "predicted_watts": pw,
                "baseline_watts": bm, "uncertainty_watts": unc,
                "message": f"{app.replace('_',' ').title()} drawing {pct}% above normal.{note}",
                "suggestion": f"Check {app.replace('_',' ')} for malfunction.",
            })
    return {"alerts": sorted(alerts, key=lambda x: x["z_score"], reverse=True), "prediction": result}

# ═════════════════════════════════════════════════════════════════════════════
# AGENT 2 — Smart Scheduling Optimizer
# ═════════════════════════════════════════════════════════════════════════════

TARIFF_24H = [5,5,5,5,5,5,7,8.5,9,9,8.5,8,8,8,7.5,7.5,8.5,9.5,9.5,9,8.5,7.5,6,5.5]
SHIFTABLE  = {"washing_machine","dishwasher"}

class ScheduleRequest(BaseModel):
    user_id: str; aggregate_watts: list[float]; current_hour: int
    tariff_per_hour: Optional[list[float]] = None

@app.post("/agent/smart-scheduler", tags=["Agents"])
async def smart_scheduler(req: ScheduleRequest):
    result   = run_inference(req.aggregate_watts)
    tariff   = req.tariff_per_hour or TARIFF_24H
    cur_rate = tariff[req.current_hour % 24]
    min_rate = min(tariff); best_hr = int(tariff.index(min_rate))
    schedules = []
    for app in SHIFTABLE:
        if not result["appliance_states"].get(app, False): continue
        w   = result["appliance_power_watts"][app]
        bl  = BASELINES.get(app, {})
        dur = bl.get("mean_daily_hours",1.0) / max(bl.get("mean_cycles_per_day",1),1)
        kwh = w * dur / 1000.0
        sav = round(kwh*(cur_rate-min_rate), 2)
        if sav > 0:
            schedules.append({
                "appliance": app, "current_cost_inr": round(kwh*cur_rate,2),
                "optimal_hour": best_hr, "optimal_cost_inr": round(kwh*min_rate,2),
                "saving_per_cycle_inr": sav, "monthly_saving_inr": round(sav*30,2),
                "message": f"Run {app.replace('_',' ').title()} at {best_hr:02d}:00 to save ₹{round(sav*30,2)}/month.",
            })
    return {"schedules": schedules, "current_tariff_inr_kwh": cur_rate,
            "cheapest_hour": best_hr, "cheapest_tariff_inr_kwh": min_rate,
            "total_potential_monthly_saving_inr": round(sum(s["monthly_saving_inr"] for s in schedules),2)}

# ═════════════════════════════════════════════════════════════════════════════
# AGENT 3 — Carbon Footprint Narrator (Gemini)
# ═════════════════════════════════════════════════════════════════════════════

class CarbonRequest(BaseModel):
    user_id: str; aggregate_watts: list[float]
    carbon_g_per_kwh: Optional[float] = None
    period_hours: float = 1.0

@app.post("/agent/carbon-narrator", tags=["Agents"])
async def carbon_narrator(req: CarbonRequest):
    result    = run_inference(req.aggregate_watts)
    intensity = req.carbon_g_per_kwh or 708.0
    breakdown = {}; total_co2 = 0.0
    for app in APPLIANCES:
        w = result["appliance_power_watts"][app]
        kwh = w * req.period_hours / 1000.0; co2 = round(kwh * intensity, 2)
        total_co2 += co2
        breakdown[app] = {"kwh": round(kwh,4), "co2_grams": co2,
                          "co2_grams_daily_est": round(co2*24/req.period_hours,1)}
    km  = round(total_co2/120.0, 2)
    top3 = sorted(breakdown.items(), key=lambda x: x[1]["co2_grams"], reverse=True)[:3]
    top3_str = ", ".join(f"{a}: {d['co2_grams']}g" for a, d in top3)
    prompt = (f"Home produced {total_co2:.0f}g CO₂ in {req.period_hours}h. "
              f"Top contributors: {top3_str}. "
              f"= {km}km driving. Write 2 friendly sentences with one actionable tip.")
    narrative = gemini_generate(prompt, 120) or (
        f"Your home produced {total_co2:.0f}g of CO₂ — equivalent to {km}km of driving. "
        f"Your {top3[0][0].replace('_',' ')} was the top contributor.")
    return {"carbon_intensity_g_per_kwh": intensity, "period_hours": req.period_hours,
            "total_co2_grams": round(total_co2,2), "equivalent_km_driving": km,
            "trees_needed_to_offset": round(total_co2/21900.0,5),
            "appliance_breakdown": breakdown, "narrative": narrative,
            "powered_by": "Gemini" if GOOGLE_API_KEY else "fallback"}

# ═════════════════════════════════════════════════════════════════════════════
# AGENT 4 — Appliance Lifecycle Monitor
# ═════════════════════════════════════════════════════════════════════════════

@app.get("/agent/lifecycle-monitor/{user_id}", tags=["Agents"])
async def lifecycle_monitor(user_id: str):
    history = get_history(user_id, days=90)
    if not history: return {"alerts":[], "message":"Need 30+ days of history."}
    data: dict = defaultdict(lambda: {"watts":[],"dates":[]})
    for ts, app, watts, state, conf in history:
        if state == 1 and watts > 5: data[app]["watts"].append(watts); data[app]["dates"].append(ts)
    alerts = []
    for app, d in data.items():
        w = np.array(d["watts"])
        if len(w) < 50: continue
        half = len(w)//2
        em, rm = float(np.mean(w[:half])), float(np.mean(w[half:]))
        drift  = (rm - em) / max(em, 1.0) * 100.0
        if abs(drift) > 15:
            direction = "increasing" if drift > 0 else "decreasing"
            rate = (rm - em) / 90.0; thr = BASELINES.get(app,{}).get("mean_watts",em) * 1.5
            dt   = int((thr - rm) / rate) if rate > 0 else None
            alerts.append({
                "appliance": app, "severity": "HIGH" if abs(drift) > 30 else "MEDIUM",
                "drift_percent": round(drift,1), "direction": direction,
                "early_avg_watts": round(em,1), "recent_avg_watts": round(rm,1),
                "days_to_threshold": dt,
                "message": (f"{app.replace('_',' ').title()} power is {direction} ({drift:+.1f}% in 90d). "
                            + (f"~{dt} days until service needed." if dt else "Schedule a service check.")),
            })
    return {"health_alerts": sorted(alerts,key=lambda x:abs(x["drift_percent"]),reverse=True),
            "appliances_monitored": list(data.keys())}

# ═════════════════════════════════════════════════════════════════════════════
# AGENT 5 — Bill Forecaster
# ═════════════════════════════════════════════════════════════════════════════

class BillForecastRequest(BaseModel):
    user_id: str
    tariff_inr_per_kwh: Optional[float] = None
    what_if: Optional[dict] = None

@app.post("/agent/bill-forecaster", tags=["Agents"])
async def bill_forecaster(req: BillForecastRequest):
    history = get_history(req.user_id, days=30)
    if not history: return {"error": "No history yet. Use /predict for a few days first."}
    tariff   = req.tariff_inr_per_kwh or TARIFF_INR_PER_KWH
    total_wh : dict = defaultdict(float); counts: dict = defaultdict(int)
    for ts, app, watts, state, conf in history:
        if state == 1: total_wh[app] += watts/3600.0; counts[app] += 1
    bill = {}; total_kwh = 0.0
    for app in APPLIANCES:
        kwh = total_wh[app] / 1000.0
        if req.what_if and app in req.what_if:
            adj = req.what_if[app]
            if "reduce_hours_per_day" in adj:
                avg_w = (total_wh[app]/max(counts[app],1))*3600
                kwh   = max(0.0, kwh - avg_w*adj["reduce_hours_per_day"]*30/1000.0)
        total_kwh += kwh; cost = round(kwh*tariff,2)
        bill[app] = {"kwh_30days": round(kwh,3), "cost_inr": cost,
                     "avg_daily_hours": round(counts[app]/max(30*3600,1),2)}
    total_cost = round(sum(v["cost_inr"] for v in bill.values()),2)
    days = len(set(r[0][:10] for r in history))
    return {"tariff_inr_per_kwh": tariff, "total_kwh_30days": round(total_kwh,2),
            "total_cost_inr_30days": total_cost,
            "projected_monthly_bill_inr": round(total_cost*(30/max(days,1)),2),
            "appliance_breakdown": bill, "what_if_applied": bool(req.what_if),
            "top_consumer": max(bill, key=lambda x: bill[x]["cost_inr"])}

# ═════════════════════════════════════════════════════════════════════════════
# AGENT 6 — Conversational Energy Assistant (RAG + Gemini)
# ═════════════════════════════════════════════════════════════════════════════

class ChatRequest(BaseModel):
    user_id: str; question: str
    conversation_history: Optional[list[dict]] = []

@app.post("/agent/energy-chat", tags=["Agents"])
async def energy_chat(req: ChatRequest):
    if not GOOGLE_API_KEY:
        raise HTTPException(503, "GOOGLE_API_KEY not configured")
    history = get_history(req.user_id, days=7)
    if history:
        daily: dict = defaultdict(lambda: defaultdict(float))
        for ts, app, watts, state, conf in history:
            if state == 1: daily[ts[:10]][app] += watts/3_600_000.0
        lines = [f"  {day}: {', '.join(f'{a}: {v:.3f}kWh' for a,v in d.items())}"
                 for day, d in sorted(daily.items())[-7:]]
        ctx = "User's last 7-day appliance data (kWh/day):\n" + "\n".join(lines)
    else:
        ctx = "No energy history yet."
    sys_inst = (
        "You are an expert energy advisor for IntelliSmart, a smart meter app. "
        "You have the user's real appliance energy data. Answer concisely (≤3 sentences), "
        "cite numbers when available, give actionable tips.\n\n" + ctx)
    try:
        gm   = genai.GenerativeModel("gemini-2.0-flash", system_instruction=sys_inst,
               generation_config=genai.GenerationConfig(max_output_tokens=350))
        hist = [{"role":"user" if m["role"]=="user" else "model","parts":[{"text":m["content"]}]}
                for m in (req.conversation_history or [])]
        chat = gm.start_chat(history=hist)
        answer = chat.send_message(req.question).text.strip()
    except Exception as e:
        raise HTTPException(500, f"Gemini error: {e}")
    upd = (req.conversation_history or []) + [
        {"role":"user","content":req.question},{"role":"assistant","content":answer}]
    return {"answer": answer, "conversation_history": upd[-20:], "powered_by": "Gemini 2.0 Flash"}

# ═════════════════════════════════════════════════════════════════════════════
# AGENT 7 — Neighbor Benchmarking
# ═════════════════════════════════════════════════════════════════════════════

PEER_STATS = {
    "kettle":          {"p25":0.8,  "p50":1.8,  "p75":3.2},
    "fridge":          {"p25":8.0,  "p50":12.0, "p75":18.0},
    "washing_machine": {"p25":4.0,  "p50":7.0,  "p75":12.0},
    "microwave":       {"p25":0.5,  "p50":1.2,  "p75":2.5},
}

@app.get("/agent/benchmark/{user_id}", tags=["Agents"])
async def neighbor_benchmark(user_id: str):
    user_history = get_history(user_id, days=30)
    if not user_history: return {"error": "Need at least a few days of data."}
    user_kwh: dict = defaultdict(float)
    for _, app, watts, state, _ in user_history:
        if state == 1: user_kwh[app] += watts/3_600_000.0
    results = {}
    for app in APPLIANCES:
        uv = user_kwh.get(app, 0.0); peers = PEER_STATS.get(app, {})
        if not peers: continue
        rank = ("top 25% most efficient" if uv < peers["p25"] else
                "better than average"    if uv < peers["p50"] else
                "above average"          if uv < peers["p75"] else "top 25% highest usage")
        exc = max(0.0, uv-peers["p50"]); exc_inr = round(exc*TARIFF_INR_PER_KWH,2)
        results[app] = {
            "user_kwh_30days": round(uv,3), "peer_median_kwh": peers["p50"],
            "peer_p25_kwh": peers["p25"],   "peer_p75_kwh": peers["p75"],
            "percentile_rank": rank, "excess_vs_median_kwh": round(exc,3),
            "excess_cost_inr": exc_inr,
            "tip": (f"Reduce {app.replace('_',' ')} to median: save ₹{exc_inr}/month."
                    if exc > 0 else f"Great — your {app.replace('_',' ')} is efficient!"),
        }
    inefficient = [a for a,d in results.items() if d["excess_vs_median_kwh"] > 1.0]
    return {"benchmark": results, "top_inefficient_appliances": inefficient[:3],
            "summary": (f"You have {len(inefficient)} appliance(s) above peer median."
                        if inefficient else "Your home is more efficient than most peers!")}

# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {"status":"ok","version":"2.0","agents":7,
            "model_loaded": os.path.exists("nilm_model.pt"),
            "model_file": "nilm_model.pt",
            "dataset": "UK-DALE",
            "gemini_enabled": bool(GOOGLE_API_KEY),
            "appliances": APPLIANCES, "timestamp": datetime.utcnow().isoformat()}
