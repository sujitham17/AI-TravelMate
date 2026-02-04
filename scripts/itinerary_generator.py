# scripts/itinerary_generator.py
"""
Generate a simple day-by-day itinerary given:
- destination id and name
- number of days
- user preferences (list of preference keywords)
- travel_type (solo/couple/friends/family)
This picks activities from data/activities_clean.csv and organizes them into days.
"""

import os
import pandas as pd
from collections import defaultdict

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE, "data")

def load_activities():
    acts = pd.read_csv(os.path.join(DATA_DIR, "activities_clean.csv"))
    return acts

def pick_activities_for_day(activities, preference_set, used_ids, max_hours=8):
    """
    Choose activities that best match preferences up to max_hours.
    preference_set: set of keywords like {'adventure','beaches'}
    used_ids: set of already chosen activity ids
    """
    day = []
    hours = 0
    # 1) prefer activities that match categories in preference_set
    candidates = activities.copy()
    # Score by whether category in preferences
    candidates['score'] = candidates['category'].apply(lambda c: 1 if c in preference_set else 0)
    # Sort by score and shorter duration first (to fit more)
    candidates = candidates.sort_values(['score','duration_hours'], ascending=[False, True])
    for _, row in candidates.iterrows():
        if row['act_id'] in used_ids:
            continue
        if hours + row['duration_hours'] <= max_hours:
            day.append({
                'act_id': int(row['act_id']),
                'name': row['name'],
                'hours': float(row['duration_hours']),
                'category': row['category']
            })
            hours += row['duration_hours']
            used_ids.add(row['act_id'])
    # If no activities, add "Free time"
    if not day:
        day.append({'act_id': 0, 'name': 'Free time / local stroll', 'hours': 3, 'category': 'leisure'})
    return day, used_ids

def generate_itinerary(dest_id, dest_name, days, preferences, travel_type):
    activities = load_activities()
    # Filter activities for the destination
    acts = activities[activities['dest_id'] == int(dest_id)].copy()
    # If none found, fallback to activities in same region (in toy data we just use all)
    if acts.empty:
        acts = activities.copy()

    pref_set = set([p.strip().lower() for p in preferences if p.strip()])
    itinerary = defaultdict(list)
    used_ids = set()
    for day in range(1, int(days)+1):
        # Alternate max hours: weekdays more activity, last day less
        max_hours = 8 if day < days else 5
        day_acts, used_ids = pick_activities_for_day(acts, pref_set, used_ids, max_hours=max_hours)
        itinerary[f"Day {day}"] = day_acts

    # Simple summary
    summary = {
        'destination': dest_name,
        'days': days,
        'travel_type': travel_type
    }
    return summary, itinerary

if __name__ == "__main__":
    # Quick demo when script is run directly
    summary, iti = generate_itinerary(dest_id=2, dest_name="Sunny Sands", days=3, preferences=['beaches','nightlife'], travel_type='friends')
    print("Itinerary summary:", summary)
    for day, acts in iti.items():
        print(day)
        for a in acts:
            print(" -", a['name'], f"({a['hours']} hrs)")
