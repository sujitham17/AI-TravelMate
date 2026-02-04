# scripts/preprocess.py
"""
Simple preprocessing script:
- loads CSVs
- basic cleaning
- saves small preprocessed CSVs (optional)
Run before training to ensure data is present and clean.
"""

import pandas as pd
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

def load_data():
    # Load CSV files into DataFrames
    dest = pd.read_csv(os.path.join(DATA_DIR, "destinations.csv"))
    acts = pd.read_csv(os.path.join(DATA_DIR, "activities.csv"))
    hotels = pd.read_csv(os.path.join(DATA_DIR, "hotels.csv"))
    return dest, acts, hotels

def clean_destinations(dest):
    # Ensure tags are strings and lowercase
    dest['tags'] = dest['tags'].fillna('').astype(str).str.lower()
    # Fill missing numeric values with median
    dest['avg_daily_cost'] = pd.to_numeric(dest['avg_daily_cost'], errors='coerce').fillna(dest['avg_daily_cost'].median())
    return dest

def main():
    dest, acts, hotels = load_data()
    dest = clean_destinations(dest)
    # Save preprocessed versions (optional)
    out_dir = DATA_DIR
    dest.to_csv(os.path.join(out_dir, "destinations_clean.csv"), index=False)
    acts.to_csv(os.path.join(out_dir, "activities_clean.csv"), index=False)
    hotels.to_csv(os.path.join(out_dir, "hotels_clean.csv"), index=False)
    print("Preprocessing complete. Clean files saved to data/")

if __name__ == "__main__":
    main()
