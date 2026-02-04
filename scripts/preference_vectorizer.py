# scripts/preference_vectorizer.py
"""
Train and save a TF-IDF vectorizer on destination tags.
Saves: models/tfidf_vectorizer.pkl and models/dest_tfidf.npy and models/dest_index.pkl
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE, "data")
MODELS_DIR = os.path.join(BASE, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def main():
    dest = pd.read_csv(os.path.join(DATA_DIR, "destinations_clean.csv"))
    # Use 'tags' column to fit TF-IDF
    texts = dest['tags'].fillna("").astype(str).tolist()

    # Create TF-IDF vectorizer (simple settings)
    vectorizer = TfidfVectorizer(ngram_range=(1,2), max_features=200)
    tfidf_matrix = vectorizer.fit_transform(texts)  # shape: (n_dest, n_features)

    # Save vectorizer and tfidf matrix and index
    with open(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    # Save dense matrix for quick similarity (small toy data)
    np.save(os.path.join(MODELS_DIR, "dest_tfidf.npy"), tfidf_matrix.toarray())
    # Save destination index mapping
    dest_index = dest[['dest_id','name']].to_dict(orient='records')
    with open(os.path.join(MODELS_DIR, "dest_index.pkl"), "wb") as f:
        pickle.dump(dest_index, f)

    print("TF-IDF vectorizer and destination TF-IDF saved to models/")

if __name__ == "__main__":
    main()
