# scripts/cost_prediction.py
"""
Train a simple cost prediction model.
- Builds a toy target (total trip cost) from avg_daily_cost * sample days + noise
- Trains LinearRegression and RandomForest, compares, saves best as cost_model.pkl
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE, "data")
MODELS_DIR = os.path.join(BASE, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def build_dataset():
    dest = pd.read_csv(os.path.join(DATA_DIR, "destinations_clean.csv"))
    hotels = pd.read_csv(os.path.join(DATA_DIR, "hotels.csv"))
    # For a toy dataset, create synthetic samples by sampling destinations and days
    rows = []
    np.random.seed(0)
    for _, d in dest.iterrows():
        for days in [2,3,4,5,7]:
            # base cost: avg_daily_cost * days + avg hotel per night * days
            hotel_avg = hotels[hotels.dest_id == d.dest_id]['price_per_night'].mean()
            if np.isnan(hotel_avg):
                hotel_avg = 30
            base = d.avg_daily_cost * days + hotel_avg * days
            # add travel-type multiplier noise
            noise = np.random.normal(loc=0, scale=0.1)  # 10% noise
            total = max(20, base * (1 + noise))
            rows.append({
                'dest_id': d.dest_id,
                'avg_daily_cost': d.avg_daily_cost,
                'days': days,
                'season_best': d.season_best,
                'total_cost': round(total, 2)
            })
    df = pd.DataFrame(rows)
    return df

def featurize(df):
    # Simple features: avg_daily_cost, days, season encoded simply
    df2 = df.copy()
    df2['season_code'] = df2['season_best'].map({'summer':0,'winter':1,'monsoon':2,'autumn':3}).fillna(0)
    X = df2[['avg_daily_cost','days','season_code']].values
    y = df2['total_cost'].values
    return X, y

def main():
    df = build_dataset()
    X, y = featurize(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train linear regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    lr_mae = mean_absolute_error(y_test, lr_preds)

    # Train random forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_preds)

    # Choose best
    if rf_mae <= lr_mae:
        best = rf
        best_name = "random_forest"
        best_score = rf_mae
    else:
        best = lr
        best_name = "linear_regression"
        best_score = lr_mae

    # Save model
    with open(os.path.join(MODELS_DIR, "cost_model.pkl"), "wb") as f:
        pickle.dump(best, f)

    print(f"Cost model trained. Best: {best_name} (MAE={best_score:.2f}). Saved to models/cost_model.pkl")

if __name__ == "__main__":
    main()
