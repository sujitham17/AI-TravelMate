import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
from scripts.itinerary_generator import generate_itinerary

BASE = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE, "data")
MODELS_DIR = os.path.join(BASE, "models")

st.set_page_config(
    page_title="AI TravelMate",
    layout="centered",
)

# --- Colorful header ---
st.markdown("""
<div style="background-color:#01796F;padding:2px;border-radius:5px">
<h1 style="color:yellow;text-align:center;"> TravelMate </h1>
<h6 style="color:#D0F0C0;text-align:center;">Your Customized Itinerary</h6>
<h4 style="color:white;text-align:center;font-size:18px;">Smart Planning, Seamless Travel!<h4>
</div>
""", unsafe_allow_html=True)

# --- Helpers to load models and data ---
@st.cache_data
def load_dataframes():
    dest = pd.read_csv(os.path.join(DATA_DIR, "destinations_clean.csv"))
    acts = pd.read_csv(os.path.join(DATA_DIR, "activities_clean.csv"))
    hotels = pd.read_csv(os.path.join(DATA_DIR, "hotels.csv"))
    return dest, acts, hotels

@st.cache_resource
def load_models():
    models = {}
    try:
        with open(os.path.join(MODELS_DIR, "cost_model.pkl"), "rb") as f:
            models['cost_model'] = pickle.load(f)
    except FileNotFoundError:
        models['cost_model'] = None
    try:
        with open(os.path.join(MODELS_DIR, "duration_model.pkl"), "rb") as f:
            models['duration_model'] = pickle.load(f)
    except FileNotFoundError:
        models['duration_model'] = None
    try:
        with open(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"), "rb") as f:
            models['tfidf'] = pickle.load(f)
        dest_tfidf = np.load(os.path.join(MODELS_DIR, "dest_tfidf.npy"))
        models['dest_tfidf'] = dest_tfidf
        with open(os.path.join(MODELS_DIR, "dest_index.pkl"), "rb") as f:
            models['dest_index'] = pickle.load(f)
    except FileNotFoundError:
        models['tfidf'] = None
        models['dest_tfidf'] = None
        models['dest_index'] = None
    return models

dest_df, acts_df, hotels_df = load_dataframes()
models = load_models()

# --- Input form ---
with st.form("travel_form"):
    st.markdown("<h3 style='color:#01796F;'>Plan Your Trip!</h3>", unsafe_allow_html=True)
    budget = st.number_input(" Budget (USD)", min_value=50, max_value=20000, value=500, step=50)
    num_days = st.slider("Number of days", 1, 14, 3)
    prefs = st.multiselect("Preferences", ["mountains","beaches","adventure","culture","nightlife","relaxation","wellness"])
    travel_type = st.selectbox("Travel type", ["solo","couple","friends","family"])
    start_city = st.text_input("Start city", value="Your City")
    season = st.selectbox(" Season", ["summer","winter","monsoon","autumn"])
    submitted = st.form_submit_button("Generate Itinerary")

if submitted:
    st.markdown("<hr style='border:2px solid #FF5722;'>", unsafe_allow_html=True)
    st.subheader("Results")

    # --- Cost Prediction ---
    cost_model = models.get('cost_model')
    col1, col2 = st.columns(2)
    if cost_model:
        avg_daily_median = dest_df['avg_daily_cost'].median()
        X_input = np.array([[avg_daily_median, num_days, {'summer':0,'winter':1,'monsoon':2,'autumn':3}[season]]])
        try:
            predicted_cost = cost_model.predict(X_input)[0]
            col1.metric("Estimated Cost", f"${predicted_cost:.2f}", delta=f"${predicted_cost - avg_daily_median*num_days:.2f}")
        except:
            col1.write("Cost prediction failed.")
    else:
        col1.metric("Estimated Cost", f"${avg_daily_median * num_days:.2f}")

    # --- Duration Prediction ---
    duration_model = models.get('duration_model')
    if duration_model:
        travel_code = {'solo':0,'couple':1,'friends':2,'family':3}[travel_type]
        tag_len = max(1, len(prefs))
        Xd = np.array([[3, travel_code, tag_len]])
        try:
            rec_days = int(max(1, round(duration_model.predict(Xd)[0])))
            col2.metric("Recommended Duration", f"{rec_days} days")
        except:
            col2.write("Duration prediction failed.")
    else:
        col2.metric("Recommended Duration", f"{num_days} days")
        rec_days = num_days

    # --- Top Destinations ---
    st.markdown("<h4 style='color:#3F51B5;'> Top Destination Recommendations</h4>", unsafe_allow_html=True)
    tfidf = models.get('tfidf')
    dest_tfidf = models.get('dest_tfidf')
    dest_index = models.get('dest_index')
    if tfidf and dest_tfidf is not None:
        pref_text = " ".join(prefs).lower() if prefs else ""
        pref_vec = tfidf.transform([pref_text]).toarray()[0]
        def cosine(a,b):
            denom = (np.linalg.norm(a)*np.linalg.norm(b))
            return float(np.dot(a,b)/denom) if denom>0 else 0.0
        sims = [(i, cosine(pref_vec, vec)) for i, vec in enumerate(dest_tfidf)]
        sims_sorted = sorted(sims, key=lambda x: x[1], reverse=True)
        top_k = sims_sorted[:3]
        reco_ids = []
        for idx, score in top_k:
            entry = dest_index[idx]
            dest_row = dest_df[dest_df.dest_id == entry['dest_id']].iloc[0]
            st.markdown(f"<p style='background-color:#E8F5E9;padding:8px;border-radius:8px;'>"
                        f"**{entry['name']}** — score {score:.2f} — avg daily cost ${dest_row['avg_daily_cost']}</p>",
                        unsafe_allow_html=True)
            reco_ids.append(int(entry['dest_id']))
    else:
        st.write("No TF-IDF data. Showing all destinations.")
        for _, row in dest_df.iterrows():
            st.write(f"**{row['name']}** — avg daily cost ${row['avg_daily_cost']}")
        reco_ids = dest_df['dest_id'].tolist()

    # --- Itinerary ---
    chosen_dest_id = reco_ids[0]
    chosen_row = dest_df[dest_df.dest_id == chosen_dest_id].iloc[0]
    chosen_name = chosen_row['name']

    st.markdown("<hr style='border:2px solid #FF5722;'>", unsafe_allow_html=True)
    st.subheader(f" Itinerary for {chosen_name}")

    summary, itinerary = generate_itinerary(dest_id=chosen_dest_id, dest_name=chosen_name, days=rec_days, preferences=prefs, travel_type=travel_type)
    st.markdown(f"<b>Trip summary:</b> {summary['destination']} — {summary['days']} days — {summary['travel_type']}", unsafe_allow_html=True)

    for day, acts in itinerary.items():
        st.markdown(f"<h5 style='color:#FF9800;'>{day}</h5>", unsafe_allow_html=True)
        for a in acts:
            st.markdown(f"<p style='background-color:#FFF3E0;padding:5px;border-radius:5px;'>"
                        f"- {a['name']} ({a['hours']} hrs) — {a['category']}</p>", unsafe_allow_html=True)

    st.markdown("<hr style='border:2px solid #FF5722;'>", unsafe_allow_html=True)
    st.markdown("<h4 style='color:#4CAF50;'>Let's plan your perfect escape!</h4>", unsafe_allow_html=True)
