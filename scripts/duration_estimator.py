# scripts/duration_estimator.py
"""
Train a simple duration estimator.
- Builds toy labels based on preference category (adventure prefers more days).
- Trains RandomForestRegressor and saves to models/duration_model.pkl
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE, "data")
MODELS_DIR = os.path.join(BASE, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def build_dataset():
    dest = pd.read_csv(os.path.join(DATA_DIR, "destinations_clean.csv"))
    rows = []
    for _, d in dest.iterrows():
        tags = d['tags']
        # base_days set by category presence
        if "adventure" in tags:
            base_days = 5
        elif "beaches" in tags:
            base_days = 4
        elif "mountains" in tags:
            base_days = 4
        elif "culture" in tags:
            base_days = 3
        else:
            base_days = 3
        # add small variation
        for t in ['solo','couple','friends','family']:
            noise = np.random.randint(-1,2)
            rows.append({
                'dest_id': d.dest_id,
                'base_days': base_days + noise,
                'tags': tags,
                'travel_type': t
            })
    return pd.DataFrame(rows)

def featurize(df):
    df2 = df.copy()
    df2['travel_code'] = df2['travel_type'].map({'solo':0,'couple':1,'friends':2,'family':3})
    df2['tag_len'] = df2['tags'].str.count(',') + 1
    X = df2[['base_days','travel_code','tag_len']].fillna(0).values
    y = df2['base_days'].values  # in this toy example target == base_days
    return X, y

def main():
    df = build_dataset()
    X, y = featurize(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    preds = rf.predict(X_test)
    mae = mean_absolute_error(y_test, preds)

    with open(os.path.join(MODELS_DIR, "duration_model.pkl"), "wb") as f:
        pickle.dump(rf, f)

    print(f"Duration model trained. MAE={mae:.2f}. Saved to models/duration_model.pkl")

if __name__ == "__main__":
    main()
