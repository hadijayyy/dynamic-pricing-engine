"""
SaaS Dynamic Pricing Engine — FastAPI
Endpoints for optimization, simulation, demand curves, and history.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, Dict

from engine import SaaS_PricingEngine, PLANS, PLAN_IDS

# ── Init ───────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DB_PATH = BASE_DIR / "data" / "pricing_history.db"

app = FastAPI(title="SaaS Dynamic Pricing Engine API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Serve frontend
frontend_dir = BASE_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

engine = SaaS_PricingEngine(model_dir=str(BASE_DIR / "backend"))

# ── DB ─────────────────────────────────────────────────────────────────────
def init_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS price_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            plan_id TEXT,
            price REAL,
            demand INTEGER,
            revenue REAL,
            margin REAL,
            is_q4 INTEGER
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS optimization_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            result_summary TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

def log_price(plan_id: str, price: float, demand: int, revenue: float, margin: float, is_q4: int = 0):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        "INSERT INTO price_history (timestamp, plan_id, price, demand, revenue, margin, is_q4) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (datetime.now().isoformat(), plan_id, price, demand, revenue, margin, is_q4)
    )
    conn.commit()
    conn.close()

# ── Models ─────────────────────────────────────────────────────────────────
class OptimizeRequest(BaseModel):
    unit_costs: Optional[Dict[str, float]] = None
    target_margins: Optional[Dict[str, float]] = None
    capacities: Optional[Dict[str, int]] = None
    competitor_prices: Optional[Dict[str, float]] = None
    is_q4: int = 0

class SimulateRequest(BaseModel):
    plan_id: str
    new_price: float
    other_prices: Optional[Dict[str, float]] = None
    is_q4: int = 0

# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "app": "SaaS Dynamic Pricing Engine",
        "version": "2.0.0",
        "endpoints": {
            "GET /plans": "List all plans",
            "POST /optimize": "Optimize all plan prices",
            "POST /simulate": "Simulate price change for one plan",
            "GET /demand-curve/{plan_id}": "Get demand curve for a plan",
            "GET /history": "Get price optimization history",
            "GET /status": "Engine status",
        }
    }

@app.get("/plans")
def list_plans():
    return {"plans": PLANS}

@app.post("/optimize")
def optimize(request: OptimizeRequest):
    defaults = {p["id"]: p["base_price"] * 0.3 for p in PLANS}
    default_margins = {p["id"]: 0.6 for p in PLANS}
    default_capacities = {p["id"]: p["capacity"] for p in PLANS}
    
    result = engine.optimize_all_plans(
        unit_costs=request.unit_costs or defaults,
        target_margins=request.target_margins or default_margins,
        capacities=request.capacities or default_capacities,
        competitor_prices=request.competitor_prices or {},
        is_q4=request.is_q4,
    )
    
    # Log to DB
    if "error" not in result:
        for plan_id in PLAN_IDS:
            if plan_id in result and "optimal_price" in result[plan_id]:
                r = result[plan_id]
                log_price(plan_id, r["optimal_price"], r["expected_signups"], 
                         r["revenue"], r["margin"], request.is_q4)
    
    return result

@app.post("/simulate")
def simulate(request: SimulateRequest):
    from engine import _get_plan
    if _get_plan(request.plan_id) is None:
        raise HTTPException(status_code=404, detail=f"Plan '{request.plan_id}' not found")
    return engine.simulate_price_change(
        plan_id=request.plan_id,
        new_price=request.new_price,
        other_prices=request.other_prices,
        is_q4=request.is_q4,
    )

@app.get("/demand-curve/{plan_id}")
def demand_curve(plan_id: str, is_q4: int = 0):
    from engine import _get_plan
    if _get_plan(plan_id) is None:
        raise HTTPException(status_code=404, detail=f"Plan '{plan_id}' not found")
    return {"curve": engine.get_demand_curve(plan_id, is_q4=is_q4)}

@app.get("/history")
def history(limit: int = Query(50, ge=1, le=500)):
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute(
        "SELECT * FROM price_history ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return {
        "history": [
            {
                "id": r[0],
                "timestamp": r[1],
                "plan_id": r[2],
                "price": r[3],
                "demand": r[4],
                "revenue": r[5],
                "margin": r[6],
                "is_q4": r[7],
            }
            for r in rows
        ]
    }

@app.get("/status")
def status():
    models_status = {}
    for plan_id in PLAN_IDS:
        path = Path(BASE_DIR / "backend" / f"lgbm_{plan_id}.pkl")
        models_status[plan_id] = "loaded" if path.exists() else "fallback"
    
    return {
        "engine": "running",
        "plans_loaded": sum(1 for v in models_status.values() if v == "loaded"),
        "models": models_status,
        "db_path": str(DB_PATH),
    }
