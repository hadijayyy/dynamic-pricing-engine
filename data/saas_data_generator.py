"""
SaaS Synthetic Data Generator for Dynamic Pricing Engine
Generates realistic SaaS subscription data with:
- Multiple plan tiers (Free, Basic, Pro, Enterprise, Premium)
- Feature-based pricing
- User growth trends (S-curve)
- Seasonal patterns
- Cross-plan cannibalization
- Customer segments (SMB, Mid-Market, Enterprise)
"""

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

# ── SaaS Plan Definitions ──────────────────────────────────────────────────
PLANS = [
    {"name": "Free",     "base_price": 0,    "features": 5,   "max_users": 1,    "segment": "SMB"},
    {"name": "Basic",    "base_price": 29,   "features": 15,  "max_users": 10,   "segment": "SMB"},
    {"name": "Pro",      "base_price": 99,   "features": 30,  "max_users": 50,   "segment": "Mid-Market"},
    {"name": "Enterprise","base_price": 299,  "features": 60,  "max_users": 500,  "segment": "Mid-Market"},
    {"name": "Premium",  "base_price": 999,  "features": 120, "max_users": 3000, "segment": "Enterprise"},
]

SEGMENTS = ["SMB", "Mid-Market", "Enterprise"]
TIER_WEIGHTS = {"SMB": 0.6, "Mid-Market": 0.3, "Enterprise": 0.1}


def generate_saas_data(days=730, n_plans=5):
    """
    Generate time-series SaaS subscription data.
    
    Realistic assumptions:
    - S-curve adoption (slow start → rapid growth → plateau)
    - Q4 enterprise push (higher budgets)
    - Cross-plan cannibalization (Pro users downgrade if Pro price rises)
    - Price elasticity (higher price → fewer signups)
    - Feature count drives conversion
    """
    dates = pd.date_range(start='2024-01-01', periods=days, freq='D')
    plans = PLANS[:n_plans]
    
    rows = []
    
    # S-curve adoption params: slow first 6mo, rapid next 6mo, plateau
    t = np.arange(days)
    adoption_base = 200 / (1 + np.exp(-0.008 * (t - 180)))  # S-curve
    
    # Seasonality: Q4 boost (Oct-Dec), Q1 dip
    month = dates.month
    seasonality = np.where(month >= 10, 1.4, 
                           np.where(month <= 3, 0.85, 1.0))
    
    # Weekly pattern: more signups Tue-Thu, less on weekends
    dow = dates.dayofweek
    weekly_pattern = np.where(dow < 2, 0.9,       # Mon
                             np.where(dow < 5, 1.1, # Tue-Thu
                                     0.7))           # Fri-Sun
    
    for i, plan in enumerate(plans):
        plan_share = TIER_WEIGHTS.get(plan["segment"], 0.2)
        
        # Base daily signups: higher for cheaper plans, lower for expensive
        if plan["base_price"] == 0:
            base_signups = 15 * plan_share
        elif plan["base_price"] >= 999:
            base_signups = 2.0 * plan_share  # Premium: low volume but consistent
        else:
            base_signups = (200 / plan["base_price"]) * plan_share * 5
        
        for day_idx, (date, s, seas, w) in enumerate(zip(dates, adoption_base, seasonality, weekly_pattern)):
            # Price variation: ±20% around base price
            price_noise = np.random.normal(0, 0.08)
            current_price = round(plan["base_price"] * (1 + price_noise), 2)
            
            # Cannibalization: if a higher-tier plan drops price, some users from lower tier switch
            cannibalization = 0
            for j, other in enumerate(plans):
                if j > i:  # Higher tier plans
                    other_price = other["base_price"] * (1 + np.random.normal(0, 0.08))
                    price_ratio = current_price / other_price if other_price > 0 else 0.5
                    if price_ratio < 0.4:  # Big gap → cannibalization
                        cannibalization += 0.15 * (1 - price_ratio)
            
            # Demand formulation
            demand = (
                base_signups 
                * s / 100  # adoption curve
                * seas     # seasonality
                * w        # weekly pattern
                * (1 - 0.3 * price_noise)  # price elasticity
                * (1 + plan["features"] * 0.005)  # feature value
                * (1 - cannibalization)  # cannibalization
            )
            
            demand = max(0, demand + np.random.normal(0, demand * 0.15))
            
            # Feature usage simulation
            active_users = demand * (30 + np.random.exponential(20))  # cumulative active users
            
            rows.append({
                "date": date,
                "plan": plan["name"],
                "segment": plan["segment"],
                "price": current_price,
                "signups": int(demand),
                "active_users": int(active_users),
                "features": plan["features"],
                "max_users_per_plan": plan["max_users"],
                "planned_price": plan["base_price"],
                "price_elasticity": -0.3 + np.random.normal(0, 0.05),
                "competitor_price": plan["base_price"] * np.random.uniform(0.85, 1.15),
                "is_q4": 1 if date.month >= 10 else 0,
                "day_of_week": date.dayofweek,
                "month": date.month,
                "churned": int(demand * np.random.uniform(0.02, 0.08)),
            })
    
    df = pd.DataFrame(rows)
    return df


def generate_price_elasticity_matrix():
    """Cross-price elasticity between plans (cannibalization matrix)."""
    n = len(PLANS)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i][j] = -0.3  # Own-price elasticity
            elif j > i:
                matrix[i][j] = 0.08  # Higher-tier price affects lower-tier demand
            else:
                matrix[i][j] = 0.02  # Lower-tier price affects higher-tier slightly
    return pd.DataFrame(matrix, 
                        index=[p["name"] for p in PLANS],
                        columns=[p["name"] for p in PLANS])


if __name__ == "__main__":
    print("Generating SaaS subscription data...")
    df = generate_saas_data(days=730)
    
    out_dir = Path(__file__).parent / "data"
    out_dir.mkdir(exist_ok=True)
    
    csv_path = out_dir / "saas_subscriptions.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved {len(df)} rows to {csv_path}")
    
    # Summary stats
    print(f"\nDate range: {df['date'].min()} to {df['date'].max()}")
    print(f"Plans: {df['plan'].unique()}")
    print(f"Segments: {df['segment'].unique()}")
    print(f"\nSignups per plan:")
    print(df.groupby("plan")["signups"].describe())
    
    # Save elasticity matrix
    elast = generate_price_elasticity_matrix()
    elast.to_csv(out_dir / "elasticity_matrix.csv")
    print(f"\nCross-price elasticity matrix:\n{elast}")
