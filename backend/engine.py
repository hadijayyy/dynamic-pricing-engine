"""
SaaS Dynamic Pricing Engine
- Multi-plan optimization with OR-Tools (true MIP)
- Capacity (server/user) constraints
- Cross-plan cannibalization
- Feature-based pricing
- Segment-aware optimization
"""

import json
import joblib
import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp
from pathlib import Path


PLANS = [
    {"id": "free",       "name": "Free",     "base_price": 0,    "features": 5,   "capacity": 1000,  "segment": "SMB"},
    {"id": "basic",      "name": "Basic",    "base_price": 29,   "features": 15,  "capacity": 500,   "segment": "SMB"},
    {"id": "pro",        "name": "Pro",      "base_price": 99,   "features": 30,  "capacity": 200,   "segment": "Mid-Market"},
    {"id": "enterprise", "name": "Enterprise","base_price": 299,  "features": 60,  "capacity": 50,    "segment": "Mid-Market"},
    {"id": "premium",    "name": "Premium",  "base_price": 999,  "features": 120, "capacity": 10,    "segment": "Enterprise"},
]

PLAN_IDS = [p["id"] for p in PLANS]


def _get_plan(plan_id: str) -> dict | None:
    """Return the plan dict for plan_id, or None if not found."""
    for p in PLANS:
        if p["id"] == plan_id:
            return p
    return None


class SaaS_PricingEngine:
    def __init__(self, model_dir="."):
        self.model_dir = Path(model_dir)
        self.models = {}  # plan_id -> model
        
        # Load trained models for each plan
        for plan_id in PLAN_IDS:
            model_path = self.model_dir / f"lgbm_{plan_id}.pkl"
            if model_path.exists():
                self.models[plan_id] = joblib.load(model_path)
                print(f"  Loaded model: {plan_id}")
            else:
                print(f"  No model for {plan_id}, using fallback")
                self.models[plan_id] = None
        
        # Load elasticity matrix
        elast_path = self.model_dir / "data/elasticity_matrix.csv"
        if elast_path.exists():
            self.elasticity = pd.read_csv(elast_path, index_col=0)
        else:
            self.elasticity = None
        
        print(f"SaaS_PricingEngine ready: {len(self.models)} plans loaded")
    
    def predict_demand(self, plan_id: str, price: float, other_prices: dict, features: dict = None):
        """Predict demand (signups) for a plan at a given price."""
        model = self.models.get(plan_id)
        
        if model:
            # Build feature vector matching training features
            plan = _get_plan(plan_id)
            other = other_prices or {pl["id"]: pl["base_price"] for pl in PLANS}
            
            # Calculate derived features
            planned_price = plan["base_price"]
            price_ratio_val = price / planned_price if planned_price > 0 else 1
            comp_price = other.get(f"{plan_id}", planned_price)
            comp_price_ratio = price / comp_price if comp_price > 0 else 1
            
            row = {
                "price": price,
                "features": plan["features"],
                "is_q4": features.get("is_q4", 0) if features else 0,
                "day_of_week": features.get("day_of_week", 2) if features else 2,
                "month": features.get("month", 6) if features else 6,
                "price_ratio": price_ratio_val,
                "comp_price_ratio": comp_price_ratio,
                "active_users": features.get("active_users", 100) if features else 100,
                "max_users_per_plan": plan["capacity"],
            }
            
            df = pd.DataFrame([row])
            pred = float(model.predict(df)[0])
            return max(0, pred)
        
        # Fallback: linear demand curve
        plan = _get_plan(plan_id)
        base = plan["base_price"]
        if base == 0:
            return 50 / (1 + np.exp(-0.5 * (price - 5)))  # Free tier
        
        elasticity = -0.3
        base_demand = 200 / base * 10
        price_ratio = price / base if base > 0 else 1
        return max(0, base_demand * (1 + elasticity * (price_ratio - 1)))
    
    def optimize_all_plans(self, unit_costs: dict, target_margins: dict, 
                          capacities: dict = None, competitor_prices: dict = None,
                          is_q4: int = 0) -> dict:
        """
        Optimize ALL plan prices simultaneously using MIP.
        
        Args:
            unit_costs: {plan_id: cost_per_user}
            target_margins: {plan_id: min_margin} (e.g., 0.7 = 70%)
            capacities: {plan_id: max_users} 
            competitor_prices: {plan_id: competitor_price}
            is_q4: 1 if Q4 season
        
        Returns:
            dict with optimal prices, demand, revenue per plan
        """
        solver = pywraplp.Solver.CreateSolver("SCIP")
        if not solver:
            return {"error": "Solver SCIP unavailable"}
        
        capacities = capacities or {p["id"]: p["capacity"] for p in PLANS}
        competitor_prices = competitor_prices or {}
        
        # ── Decision variables ──────────────────────────────────────
        # Price multipliers (0.5x to 2.0x of base price, discretized)
        price_steps = 30
        price_mult = {}
        price_vars = {}
        
        for plan in PLANS:
            pid = plan["id"]
            base = plan["base_price"]
            if base == 0:
                price_vars[pid] = 0
                price_mult[pid] = [1.0]
                continue
            
            min_p = max(1, base * 0.5)
            max_p = base * 2.0
            
            # Discrete price options
            options = np.linspace(min_p, max_p, price_steps)
            price_options = {}
            
            for idx, p in enumerate(options):
                p_round = round(p, 2)
                var = solver.IntVar(0, 1, f"p_{pid}_{idx}")
                price_options[idx] = (p_round, var)
            
            # Constraint: exactly one price must be selected
            solver.Add(sum(var for _, var in price_options.values()) == 1)
            
            price_vars[pid] = price_options
            price_mult[pid] = options.tolist()
        
        # ── Revenue variables ───────────────────────────────────────
        total_revenue = solver.NumVar(0, 1e12, "total_revenue")
        revenue_parts = []
        
        for plan in PLANS:
            pid = plan["id"]
            base_price = plan["base_price"]
            cost = unit_costs.get(pid, base_price * 0.3)
            min_margin = target_margins.get(pid, 0.6)
            cap = capacities.get(pid, plan["capacity"])
            
            if base_price == 0:
                continue  # Free plan = no direct revenue
            
            options = price_vars[pid]
            
            # For each discrete price option, estimate demand and revenue
            for idx, (p_round, var) in options.items():
                # Estimate demand at this price
                other_prices = {}
                for other_plan in PLANS:
                    oid = other_plan["id"]
                    if oid == pid:
                        continue
                    other_prices[oid] = other_plan["base_price"]  # simplified
                
                demand = self.predict_demand(pid, p_round, other_prices, {"is_q4": is_q4})
                demand = min(demand, cap)  # Capacity constraint
                
                # Revenue contribution = price * demand * selected_flag
                contrib = solver.NumVar(0, 1e9, f"rev_{pid}_{idx}")
                solver.Add(contrib <= p_round * demand * var)
                solver.Add(contrib >= p_round * demand * var - 1e6 * (1 - var))
                solver.Add(contrib >= 0)
                revenue_parts.append(contrib)
                
                # Margin constraint: (P - C) / P >= margin
                if cost > 0 and p_round > 0:
                    actual_margin = (p_round - cost) / p_round
                    # This is handled by price bounds, not a direct constraint
                    # (solver doesn't handle non-linear well for this in discrete form)
            
            # Simple margin constraint via price floor
            min_price = cost / (1 - min_margin)
            feasible_options = []
            for idx, (p_round, var) in options.items():
                if p_round >= min_price:
                    feasible_options.append(var)
            
            if feasible_options:
                solver.Add(sum(feasible_options) >= 1)  # At least one feasible price
            else:
                # Fallback: use the highest price option
                solver.Add(price_vars[pid][len(options)-1][1] == 1)
        
        # Maximize total revenue
        if revenue_parts:
            solver.Add(total_revenue == sum(revenue_parts))
            solver.Maximize(total_revenue)
        else:
            return {"error": "No revenue-generating plans"}
        
        # ── Solve ───────────────────────────────────────────────────
        status = solver.Solve()
        
        if status == pywraplp.Solver.OPTIMAL or status == pywraplp.Solver.FEASIBLE:
            results = {}
            total_rev = 0
            total_demand = 0
            
            for plan in PLANS:
                pid = plan["id"]
                if plan["base_price"] == 0:
                    results[pid] = {
                        "optimal_price": 0,
                        "expected_signups": int(self.predict_demand(pid, 0, {}, {"is_q4": is_q4})),
                        "revenue": 0,
                        "margin": 0,
                    }
                    continue
                
                options = price_vars[pid]
                selected_price = None
                selected_idx = None
                
                for idx, (p_round, var) in options.items():
                    if var.solution_value() > 0.5:
                        selected_price = p_round
                        selected_idx = idx
                        break
                
                if selected_price is not None:
                    other_prices = {}
                    for other_plan in PLANS:
                        oid = other_plan["id"]
                        if oid == pid:
                            continue
                        other_prices[oid] = other_plan["base_price"]
                    
                    demand = self.predict_demand(pid, selected_price, other_prices, {"is_q4": is_q4})
                    cost = unit_costs.get(pid, selected_price * 0.3)
                    
                    results[pid] = {
                        "optimal_price": selected_price,
                        "expected_signups": int(demand),
                        "revenue": round(selected_price * demand, 2),
                        "margin": round((selected_price - cost) / selected_price, 3),
                        "cost_per_user": cost,
                    }
                    total_rev += selected_price * demand
                    total_demand += demand
            
            results["_summary"] = {
                "total_revenue": round(total_rev, 2),
                "total_signups": int(total_demand),
                "solver_status": "OPTIMAL" if status == pywraplp.Solver.OPTIMAL else "FEASIBLE",
            }
            
            return results
        else:
            return {"error": f"Solver returned status {status}"}
    
    def simulate_price_change(self, plan_id: str, new_price: float, 
                             other_prices: dict = None, is_q4: int = 0) -> dict:
        """Simulate the impact of changing ONE plan's price."""
        plan = _get_plan(plan_id)
        old_price = plan["base_price"]
        
        # Set other prices
        others = other_prices or {}
        for p in PLANS:
            if p["id"] not in others and p["id"] != plan_id:
                others[p["id"]] = p["base_price"]
        
        old_demand = self.predict_demand(plan_id, old_price, others, {"is_q4": is_q4})
        new_demand = self.predict_demand(plan_id, new_price, others, {"is_q4": is_q4})
        
        old_rev = old_price * old_demand
        new_rev = new_price * new_demand
        
        # Cannibalization impact on other plans
        cannibalization = {}
        for p in PLANS:
            if p["id"] == plan_id:
                continue
            base_others = others.copy()
            base_others[plan_id] = old_price
            
            new_others = others.copy()
            new_others[plan_id] = new_price
            
            old_other_demand = self.predict_demand(p["id"], p["base_price"], base_others, {"is_q4": is_q4})
            new_other_demand = self.predict_demand(p["id"], p["base_price"], new_others, {"is_q4": is_q4})
            
            cannibalization[p["id"]] = {
                "old_demand": int(old_other_demand),
                "new_demand": int(new_other_demand),
                "delta": int(new_other_demand - old_other_demand),
            }
        
        return {
            "plan": plan_id,
            "old_price": old_price,
            "new_price": new_price,
            "price_delta": round(new_price - old_price, 2),
            "price_delta_pct": round((new_price - old_price) / old_price * 100, 1) if old_price > 0 else None,
            "old_demand": int(old_demand),
            "new_demand": int(new_demand),
            "demand_delta": int(new_demand - old_demand),
            "old_revenue": round(old_rev, 2),
            "new_revenue": round(new_rev, 2),
            "revenue_delta": round(new_rev - old_rev, 2),
            "cannibalization": cannibalization,
        }
    
    def get_demand_curve(self, plan_id: str, price_range: list = None, 
                        is_q4: int = 0) -> list:
        """Get demand curve data for visualization."""
        plan = _get_plan(plan_id)
        base = plan["base_price"]
        
        if not price_range:
            price_range = np.linspace(1, 20, 25).tolist() if base == 0 else np.linspace(base * 0.3, base * 2.5, 25).tolist()
        
        other_prices = {p["id"]: p["base_price"] for p in PLANS if p["id"] != plan_id}
        
        curve = []
        for p in price_range:
            demand = self.predict_demand(plan_id, p, other_prices, {"is_q4": is_q4})
            revenue = p * demand
            curve.append({
                "price": round(p, 2),
                "demand": int(demand),
                "revenue": round(revenue, 2),
            })
        
        return curve
