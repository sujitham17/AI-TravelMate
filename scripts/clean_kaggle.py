# scripts/clean_kaggle.py
import pandas as pd
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
raw = pd.read_csv(os.path.join(DATA_DIR, "your_kaggle_file.csv"))

# Example mapping - adapt these to your file's columns
# raw might have: 'name', 'country', 'type', 'avg_cost', 'best_time', 'score', 'summary'
df = pd.DataFrame()
df['destination'] = raw['name']                          # map 'name' -> destination
df['country'] = raw.get('country', 'Unknown')
df['category'] = raw.get('type', 'culture').str.lower()
df['travel_type'] = 'friends'                           # default if not available
df['ideal_days'] = raw.get('recommended_days', 4).fillna(4).astype(int)
df['estimated_cost'] = raw.get('avg_cost', 500).fillna(500)
df['best_months'] = raw.get('best_time', 'all')
df['rating'] = raw.get('rating', 4.5).fillna(4.5)
df['description'] = raw.get('summary', df['destination'] + " - no description")

# Save cleaned CSV expected by AI-TravelMate
df.to_csv(os.path.join(DATA_DIR, "global_destinations.csv"), index=False)
print("Saved cleaned file: data/global_destinations.csv")
