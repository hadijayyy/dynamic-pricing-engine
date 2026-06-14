"""
LightGBM model training for SaaS demand forecasting.
Trains one model per plan tier.
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"

# Plans to train
PLANS = ["Free", "Basic", "Pro", "Enterprise", "Premium"]


def train_plan_model(plan_name: str, df: pd.DataFrame) -> lgb.LGBMRegressor:
    """Train LightGBM for a single plan."""
    plan_df = df[df["plan"] == plan_name].copy()
    
    if len(plan_df) < 30:
        print(f"  ⚠️ {plan_name}: only {len(plan_df)} rows, skipping")
        return None
    
    print(f"  {plan_name}: {len(plan_df)} rows")
    
    # Feature engineering
    plan_df["price_ratio"] = plan_df["price"] / plan_df["planned_price"].replace(0, 1)
    plan_df["comp_price_ratio"] = plan_df["price"] / plan_df["competitor_price"].replace(0, 1)
    
    features = [
        "price", "features", "is_q4", "day_of_week", "month",
        "price_ratio", "comp_price_ratio",
        "active_users", "max_users_per_plan",
    ]
    
    X = plan_df[features]
    y = plan_df["signups"]
    
    if y.sum() == 0:
        print(f"  ⚠️ {plan_name}: zero signups, skipping")
        return None
    
    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    
    model.fit(X, y)
    
    # Feature importance
    imp = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    print(f"    Top features: {imp.head(3)['feature'].tolist()}")
    
    return model


def main():
    print("=" * 50)
    print("SaaS Demand Model Training")
    print("=" * 50)
    
    # Load data
    csv_path = DATA_DIR / "saas_subscriptions.csv"
    if not csv_path.exists():
        print(f"❌ Data not found at {csv_path}")
        print("Run data/saas_data_generator.py first")
        return
    
    df = pd.read_csv(csv_path, parse_dates=["date"])
    print(f"Loaded {len(df)} rows from {csv_path}")
    
    models_dir = BASE_DIR / "backend"
    models_dir.mkdir(exist_ok=True)
    
    for plan in PLANS:
        print(f"\nTraining {plan}...")
        model = train_plan_model(plan, df)
        if model:
            plan_id = plan.lower().replace(" ", "_")
            path = models_dir / f"lgbm_{plan_id}.pkl"
            joblib.dump(model, path)
            print(f"  ✅ Saved to {path}")
    
    print(f"\n{'='*50}")
    print(f"Done! Models saved to {models_dir}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
