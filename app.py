# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
import warnings
import traceback # For more detailed error logs if needed
import textwrap # Import textwrap
import os
import pathlib
import joblib

# --- ML Imports ---
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# --- Text Feature Engineering Imports ---
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer

# --- Other ML Imports ---
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# **************************************************************
# Move set_page_config() HERE, right after imports
# **************************************************************
st.set_page_config(
    page_title="Restaurant Recommender",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded"
)
# **************************************************************

# Ignore specific warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning, module='sklearn')
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*The 'nopython' keyword.*")

# --- NLTK Downloader Helper (Corrected Error Handling) ---
@st.cache_resource
def download_nltk_data():
    """Downloads NLTK VADER lexicon if not already present."""
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
        return True
    except LookupError:
        st.info("⏳ Required NLTK data (vader_lexicon) not found. Attempting download...")
        try:
            nltk.download('vader_lexicon')
            st.success("✅ NLTK data downloaded successfully.")
            nltk.data.find('sentiment/vader_lexicon.zip') # Verify
            return True
        except Exception as e:
            st.error(f"❌ Failed to download or verify NLTK data: {e}")
            st.error("Please check internet connection/permissions, or run 'python -m nltk.downloader vader_lexicon' in terminal.")
            return False
    except Exception as e:
         st.error(f"❓ An unexpected error occurred checking NLTK data: {e}")
         return False

# --- VADER Sentiment Analyzer Initialization ---
@st.cache_resource
def get_sentiment_analyzer():
    """Initializes and returns the VADER sentiment analyzer."""
    if download_nltk_data():
        try: return SentimentIntensityAnalyzer()
        except Exception as e: st.error(f"❌ Failed to initialize Sentiment Analyzer: {e}"); return None
    return None

analyzer = get_sentiment_analyzer()

def get_sentiment(text):
    """Calculates compound sentiment score, handling errors."""
    if analyzer is None or not isinstance(text, str) or not text.strip(): return 0.0
    try: return analyzer.polarity_scores(text)['compound']
    except Exception: return 0.0

# Custom CSS (Vibrant UI)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Lato:wght@300;400;700&display=swap');
    body { font-family: 'Lato', 'Segoe UI', sans-serif; background-color: #fdfdff; color: #333; }
    .main-header { font-size: 3rem; font-weight: 700; color: #ff6347; text-align: center; margin-bottom: 1.5rem; padding-top: 1rem; text-shadow: 1px 1px 2px rgba(0,0,0,0.1); }
    .sub-header { font-size: 1.8rem; font-weight: 700; color: #4682b4; margin-top: 2.5rem; margin-bottom: 1.5rem; border-bottom: 2px solid #ff6347; padding-bottom: 0.5rem; }
    .card { background-color: #ffffff; border-radius: 10px; padding: 25px 30px; box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08); margin-bottom: 30px; border-left: 5px solid #ff6347; transition: transform 0.2s ease-in-out, box-shadow 0.2s ease-in-out; }
    .card:hover { transform: translateY(-3px); box-shadow: 0 6px 16px rgba(0, 0, 0, 0.12); }
    .restaurant-name { font-size: 1.4rem; font-weight: 700; color: #333; margin-bottom: 8px; }
    .cuisines { color: #555; font-style: normal; font-size: 1rem; margin-bottom: 15px; }
    .details { font-size: 0.95rem; color: #444; line-height: 1.8; margin-bottom: 6px; display: flex; align-items: center; }
    .details strong { color: #333; font-weight: 700; margin-right: 8px; min-width: 90px; display: inline-block; }
    .details span { color: #555; }
    .details .icon { margin-right: 10px; font-size: 1.1em; }
    .rating-section { text-align: right; }
    .rating { font-weight: 700; font-size: 1.5rem; padding: 6px 12px; border-radius: 8px; color: #ffffff; display: inline-block; box-shadow: 1px 1px 3px rgba(0,0,0,0.1); }
    .cost { font-size: 1rem; color: #333; font-weight: 700; margin-top: 10px; }
    .votes { font-size: 0.9rem; color: #666; margin-top: 8px; text-align: right; }
    /* Metrics styling */
    div[data-testid="stMetric"] { background-color: #eef4ff; border: 1px solid #cddcff; border-radius: 8px; padding: 20px; box-shadow: 0 2px 5px rgba(0, 0, 0, 0.05); text-align: center;}
    div[data-testid="stMetric"] label { font-weight: 700; color: #4682b4; font-size: 1.1em; margin-bottom: 10px;}
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] { font-size: 2.5rem; font-weight: 700; color: #ff6347; } /* Target the value div */
    /* Reset Button Style */
    div.stButton button.reset-button { /* More specific selector */
        background-color: #777 !important; /* Grey background */
        background-image: none !important; /* Remove gradient */
        color: white !important;
        font-weight: normal !important;
        font-size: 0.9rem !important;
        padding: 8px 15px !important;
        border-radius: 5px !important;
        margin-left: 10px !important; /* Space it from the main button */
    }
    div.stButton button.reset-button:hover {
        background-color: #888 !important;
        transform: none !important; /* No lift on hover */
        box-shadow: 0 2px 5px rgba(0,0,0,0.15) !important;
    }
    /* Standard Button */
    div.stButton button:not(.reset-button) { border-radius: 20px; padding: 12px 25px; font-weight: 700; font-size: 1rem; border: none; background-image: linear-gradient(to right, #ff6347, #ff7f50); color: white; transition: all 0.3s ease; box-shadow: 0 2px 5px rgba(0,0,0,0.15); }
    div.stButton button:not(.reset-button):hover { background-image: linear-gradient(to right, #ff7f50, #ff6347); box-shadow: 0 4px 8px rgba(0,0,0,0.2); transform: translateY(-2px); }

    div[data-testid="stSelectbox"] > div, div[data-testid="stNumberInput"] input, div[data-testid="stRadio"] label { border-radius: 6px !important; border-color: #ccc !important; }
    div[data-testid="stRadio"] label { padding: 5px 10px; margin: 2px; }
    .url-link { color: #4682b4 !important; text-decoration: none !important; font-weight: 700; }
    .url-link:hover { text-decoration: underline !important; color: #ff6347 !important; }
    .badge { background-color: #4682b4; color: white; padding: 5px 12px; border-radius: 15px; font-size: 0.8rem; font-weight: 700; margin-left: 10px; display: inline-block; vertical-align: middle; }
    hr[data-testid="stDivider"] { margin: 2.5rem 0; background-color: #e0e0e0; height: 1px; border: none;}
    div[data-testid="stExpander"] details { border: 1px solid #ddd; border-radius: 8px; background-color: #f9f9f9; margin-bottom: 1rem;}
    div[data-testid="stExpander"] summary { font-weight: 700; color: #4682b4; padding: 10px 15px; }
    div[data-testid="stExpander"] div[role="region"] { padding: 15px; color: #333; font-size: 0.95rem; line-height: 1.6;} /* Style expander content */
</style>
""", unsafe_allow_html=True)


# ---------- Disk-Based Model Cache ----------

MODEL_CACHE_DIR = pathlib.Path(__file__).parent / "model_cache"
MODEL_CACHE_DIR.mkdir(exist_ok=True)

KNN_CACHE_FILE = MODEL_CACHE_DIR / "knn_recommender.joblib"
RF_CACHE_FILE  = MODEL_CACHE_DIR / "rf_recommender.joblib"
FINGERPRINT_FILE = MODEL_CACHE_DIR / "csv_fingerprint.txt"


def _get_csv_fingerprint(csv_path: str) -> str:
    """Returns a string fingerprint of the CSV based on file size + mtime."""
    try:
        stat = os.stat(csv_path)
        return f"{stat.st_size}_{stat.st_mtime}"
    except OSError:
        return "unknown"


def _fingerprint_matches(csv_path: str) -> bool:
    """True if the saved fingerprint matches the current CSV."""
    if not FINGERPRINT_FILE.exists():
        return False
    saved = FINGERPRINT_FILE.read_text().strip()
    return saved == _get_csv_fingerprint(csv_path)


def _write_fingerprint(csv_path: str):
    FINGERPRINT_FILE.write_text(_get_csv_fingerprint(csv_path))


# ---------- Backend Code (Using KNN and RandomForest) ----------

# Data cleaning and preprocessing
def clean_data(df):
    # ... (keep clean_data function exactly the same as previous correct version) ...
    df_clean = df.copy()
    required_cols = ['name', 'location', 'rate', 'approx_cost(for two people)', 'cuisines', 'url', 'phone', 'book_table', 'votes', 'online_order', 'rest_type', 'listed_in(type)', 'address', 'reviews_list', 'menu_item', 'listed_in(city)', 'dish_liked']
    for col in required_cols:
        if col not in df_clean.columns:
            if col in ['rate', 'approx_cost(for two people)', 'votes']: df_clean[col] = np.nan
            elif col in ['online_order', 'book_table']: df_clean[col] = 'No'
            else: df_clean[col] = ''
        else:
            if col in ['url', 'address', 'phone', 'location', 'rest_type', 'dish_liked', 'cuisines', 'reviews_list', 'menu_item', 'listed_in(type)', 'listed_in(city)']:
                df_clean[col] = df_clean[col].astype(str).fillna('')

    df_clean['rate'] = df_clean['rate'].apply(lambda x: str(x).split('/')[0] if isinstance(x, str) and '/' in x else x)
    df_clean['rate'] = pd.to_numeric(df_clean['rate'], errors='coerce')
    df_clean['approx_cost(for two people)'] = df_clean['approx_cost(for two people)'].astype(str).str.replace(',', '', regex=False)
    df_clean['approx_cost(for two people)'] = pd.to_numeric(df_clean['approx_cost(for two people)'], errors='coerce')
    df_clean['votes'] = pd.to_numeric(df_clean['votes'], errors='coerce')
    df_clean['online_order'] = df_clean['online_order'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
    df_clean['book_table'] = df_clean['book_table'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
    df_clean['cuisines'] = df_clean['cuisines'].astype(str).str.split(', ')
    df_clean['cuisines'] = df_clean['cuisines'].apply(lambda x: sorted([c.strip() for c in x if c.strip()]))

    for col in ['reviews_list', 'dish_liked']:
        if col in df_clean.columns: df_clean[col] = df_clean[col].str.lower().str.strip()

    median_rate = df_clean['rate'].median(); median_cost = df_clean['approx_cost(for two people)'].median(); median_votes = df_clean['votes'].median()
    df_clean['rate'] = df_clean['rate'].fillna(median_rate if pd.notna(median_rate) else 3.5)
    df_clean['approx_cost(for two people)'] = df_clean['approx_cost(for two people)'].fillna(median_cost if pd.notna(median_cost) else 600)
    df_clean['votes'] = df_clean['votes'].fillna(median_votes if pd.notna(median_votes) else 50)
    return df_clean

# Function to remove duplicates
def remove_duplicates(df):
    # ... (keep remove_duplicates function exactly the same as previous correct version) ...
    df_in = df.copy().reset_index(drop=True)
    df_in['name_clean'] = df_in['name'].str.lower().str.strip().fillna('')
    df_in['location_clean'] = df_in['location'].str.lower().str.strip().fillna('')
    df_in['name_clean'] = df_in['name_clean'].apply(lambda x: re.sub(r'[^\w\s\|-]', '', x))
    df_in['location_clean'] = df_in['location_clean'].apply(lambda x: re.sub(r'[^\w\s\|-]', '', x))
    df_in['dup_key'] = df_in['name_clean'] + '|' + df_in['location_clean']
    df_in = df_in[df_in['dup_key'].str.strip().ne('') & df_in['dup_key'].ne('|')]
    df_in = df_in.drop(columns=['name_clean', 'location_clean'])
    if df_in.empty: return pd.DataFrame()

    def first_valid(series, check_condition=lambda x: pd.notna(x) and x != ''):
        series = series.reset_index(drop=True)
        valid = series[series.apply(check_condition)]
        return valid.iloc[0] if not valid.empty else (series.iloc[0] if not series.empty else '')

    agg_funcs = { 'name': 'first', 'url': 'first', 'address': 'first', 'online_order': 'max', 'book_table': 'max', 'rate': 'mean', 'votes': 'sum', 'phone': 'first', 'location': 'first', 'rest_type': 'first', 'approx_cost(for two people)': 'mean', 'reviews_list': 'first', 'menu_item': 'first', 'dish_liked': 'first', 'listed_in(type)': 'first', 'listed_in(city)': 'first' }
    valid_cols_agg = {k: v for k, v in agg_funcs.items() if k in df_in.columns}

    try: grouped = df_in.groupby('dup_key', as_index=False).agg(valid_cols_agg)
    except Exception as e: st.error(f"Error during groupby/agg: {e}"); return pd.DataFrame()

    def aggregate_unique_cuisines(series): unique_cuisines = set(c for item in series if isinstance(item, list) for c in item if c); return sorted(list(unique_cuisines))
    if 'cuisines' in df_in.columns:
        try:
             cuisine_agg = df_in.groupby('dup_key')['cuisines'].apply(aggregate_unique_cuisines).reset_index()
             if 'cuisines' in grouped.columns: grouped = grouped.drop('cuisines', axis=1)
             grouped = grouped.merge(cuisine_agg, on='dup_key', how='left')
             if 'cuisines' in grouped.columns: grouped['cuisines'] = grouped['cuisines'].apply(lambda x: x if isinstance(x, list) else [])
        except Exception as e: st.error(f"Error during cuisine aggregation: {e}"); pass

    if 'dup_key' in grouped.columns: grouped = grouped.drop('dup_key', axis=1)
    return grouped.reset_index(drop=True)


# Function to create restaurant features
@st.cache_data(max_entries=1)
def create_restaurant_features(_df):
    # ... (keep create_restaurant_features function exactly the same as previous correct version) ...
    df = _df.copy().reset_index(drop=True)
    df['cuisines'] = df['cuisines'].apply(lambda x: x if isinstance(x, list) else [])

    all_cuisines = Counter(c for cuisines in df['cuisines'] for c in cuisines if c)
    common_cuisines = [cuisine for cuisine, count in all_cuisines.items() if count >= 10]
    cuisine_features = pd.DataFrame(0, index=df.index, columns=[f"cuisine_{c}" for c in common_cuisines]).reset_index(drop=True)
    for i, cuisines in enumerate(df['cuisines']):
        valid_cuisines = [f"cuisine_{c}" for c in cuisines if c in common_cuisines]
        if valid_cuisines: cuisine_features.loc[i, valid_cuisines] = 1

    numeric_cols = ['rate', 'approx_cost(for two people)', 'online_order', 'book_table']
    numeric_features = df[numeric_cols].fillna(0).rename(columns={'approx_cost(for two people)': 'cost_for_two'}).reset_index(drop=True)
    numeric_features['log_votes'] = np.log1p(df['votes'].fillna(0))
    numeric_features['review_length'] = df['reviews_list'].fillna('').apply(len)

    cat_cols = ['location', 'rest_type', 'listed_in(type)']
    for col in cat_cols: df[col] = df[col].fillna('Unknown').astype(str)
    for col in cat_cols:
         top_categories = df[col].value_counts().nlargest(30).index
         df[col] = df[col].apply(lambda x: x if x in top_categories else 'Other')
    categorical_features = pd.get_dummies(df[cat_cols], columns=cat_cols, prefix=cat_cols, dummy_na=False).reset_index(drop=True)

    sentiment_feature = pd.DataFrame({'sentiment': 0.0}, index=df.index).reset_index(drop=True)
    if 'reviews_list' in df.columns and analyzer is not None:
         sentiment_values = df['reviews_list'].apply(get_sentiment)
         sentiment_feature.loc[:, 'sentiment'] = sentiment_values

    tfidf_features = pd.DataFrame(index=df.index).reset_index(drop=True)
    if 'dish_liked' in df.columns and df['dish_liked'].fillna('').any():
        tfidf_vec = TfidfVectorizer(max_features=75, stop_words='english', ngram_range=(1, 2))
        try:
             tfidf_matrix = tfidf_vec.fit_transform(df['dish_liked'].fillna(''))
             feature_names = [f"tfidf_{re.sub(r'[^A-Za-z0-9_]+', '', name)}" for name in tfidf_vec.get_feature_names_out()]
             tfidf_features = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names, index=df.index).reset_index(drop=True)
        except ValueError: pass

    all_features_list = [ numeric_features, sentiment_feature, cuisine_features, categorical_features ]
    if not tfidf_features.empty: all_features_list.append(tfidf_features)
    for i, feat_df in enumerate(all_features_list):
        if not isinstance(feat_df.index, pd.RangeIndex): all_features_list[i] = feat_df.reset_index(drop=True)

    try: all_features = pd.concat(all_features_list, axis=1)
    except Exception as e: st.error(f"Error during feature concatenation: {e}"); return pd.DataFrame()

    all_features = all_features.fillna(0)
    original_columns = all_features.columns.astype(str)
    cleaned_columns = [re.sub(r'[^\w\s]', '', col).replace(' ', '_') for col in original_columns]
    final_columns = []; counts = {}
    for col in cleaned_columns:
        clean_col = col if col else f"unnamed_{len(final_columns)}"
        col_key = clean_col.lower()
        if col_key in counts:
            counts[col_key] += 1; final_columns.append(f"{clean_col}_{counts[col_key]}")
        else:
            counts[col_key] = 0; final_columns.append(clean_col)
    all_features.columns = final_columns
    return all_features


# Approach 1: Similar Restaurant Finder (KNN)
class SimilarRestaurantRecommender:
    # ... (keep __init__, get_restaurant_names, find_restaurant_index, recommend_similar_restaurants methods same as previous correct version) ...
    def __init__(self, df, n_neighbors=10, csv_path='Zomato.csv'):
        self.df_raw = df; self.n_neighbors = n_neighbors
        self.model = None; self.scaler = None; self.features_knn = pd.DataFrame(); self.scaled_features = np.array([])
        self.clean_df = pd.DataFrame()

        # --- Try loading from disk cache first ---
        if KNN_CACHE_FILE.exists() and _fingerprint_matches(csv_path):
            try:
                cached = joblib.load(KNN_CACHE_FILE)
                self.clean_df       = cached['clean_df']
                self.scaler         = cached['scaler']
                self.features_knn   = cached['features_knn']
                self.scaled_features = cached['scaled_features']
                self.model          = cached['model']
                return  # ✅ loaded from cache — skip training
            except Exception:
                pass  # corrupted cache: fall through to retrain

        # --- Train from scratch ---
        try:
            self.clean_df = clean_data(self.df_raw)
            self.clean_df = remove_duplicates(self.clean_df)
            if self.clean_df.empty: return

            all_created_features = create_restaurant_features(self.clean_df)
            if all_created_features.empty: return

            cleaned_numeric_knn = ['rate', 'log_votes', 'cost_for_two', 'online_order', 'book_table', 'review_length', 'sentiment']
            cuisine_cols = [col for col in all_created_features if col.startswith('cuisine_')]
            cat_cols = [col for col in all_created_features if col.startswith(('location_', 'rest_type_', 'listed_in_type_', 'tfidf_'))]
            knn_feature_names = [col for col in (cleaned_numeric_knn + cuisine_cols + cat_cols) if col in all_created_features.columns]

            self.features_knn = all_created_features[knn_feature_names]
            if self.features_knn.empty: st.warning("KNN Features empty."); return

            self.scaler = StandardScaler(); self.scaled_features = self.scaler.fit_transform(self.features_knn)
            actual_n_neighbors = min(self.n_neighbors + 1, len(self.clean_df))
            actual_n_neighbors = max(2, actual_n_neighbors) if len(self.clean_df) > 1 else 1
            if actual_n_neighbors > 0:
                self.model = NearestNeighbors(n_neighbors=actual_n_neighbors, algorithm='brute', metric='cosine')
                self.model.fit(self.scaled_features)

            # --- Persist to disk ---
            joblib.dump({
                'clean_df':       self.clean_df,
                'scaler':         self.scaler,
                'features_knn':   self.features_knn,
                'scaled_features': self.scaled_features,
                'model':          self.model,
            }, KNN_CACHE_FILE)
            _write_fingerprint(csv_path)
        except Exception as e:
            st.error("Error during Similar Recommender init:")
            st.exception(e)

    def get_restaurant_names(self):
        if self.clean_df is not None and 'name' in self.clean_df.columns: return sorted(self.clean_df['name'].astype(str).unique())
        return []
    def find_restaurant_index(self, restaurant_name):
        if self.clean_df is None or 'name' not in self.clean_df.columns: return None
        try: matches = self.clean_df[self.clean_df['name'] == restaurant_name]; return matches.index[0] if not matches.empty else None
        except Exception: return None
    def recommend_similar_restaurants(self, restaurant_name, n_recommendations=5):
        if self.model is None or self.clean_df.empty: return "Recommender not initialized."
        if not restaurant_name: return "Please select a restaurant."
        restaurant_idx = self.find_restaurant_index(restaurant_name)
        if restaurant_idx is None: return f"Selected restaurant '{restaurant_name}' index not found."
        if self.scaled_features is None or restaurant_idx >= len(self.scaled_features): return f"Index {restaurant_idx} out of bounds."
        restaurant_features = self.scaled_features[restaurant_idx].reshape(1, -1)
        try: distances, indices = self.model.kneighbors(restaurant_features)
        except Exception as e: return f"Error during K-Neighbors search: {e}"
        similar_restaurant_indices = indices[0][1:n_recommendations+1]
        result_columns = ['name', 'cuisines', 'location', 'rate', 'approx_cost(for two people)', 'votes', 'url', 'phone', 'book_table']
        valid_result_columns = [col for col in result_columns if col in self.clean_df.columns]
        valid_indices = [idx for idx in similar_restaurant_indices if idx < len(self.clean_df)]
        similar_restaurants = self.clean_df.iloc[valid_indices][valid_result_columns]
        return similar_restaurants

# Approach 2: Filtered Restaurant Recommender (Uses RandomForestRegressor)
class FilteredRestaurantRecommender:
    # ... (keep __init__, _initialize_empty_state, _train_rating_predictor methods same as previous correct version) ...
    def __init__(self, df, csv_path='Zomato.csv'):
        self.df_raw = df
        self._initialize_empty_state("")

        # --- Try loading from disk cache first ---
        if RF_CACHE_FILE.exists() and _fingerprint_matches(csv_path):
            try:
                cached = joblib.load(RF_CACHE_FILE)
                self.clean_df          = cached['clean_df']
                self.features          = cached['features']
                self.rating_model      = cached['rating_model']
                self.feature_importance = cached['feature_importance']
                self.evaluation_metrics = cached['evaluation_metrics']
                return  # ✅ loaded from cache — skip training
            except Exception:
                pass  # corrupted cache: fall through to retrain

        # --- Train from scratch ---
        try:
            self.clean_df = clean_data(self.df_raw)
            self.clean_df = remove_duplicates(self.clean_df)
            if self.clean_df.empty: self._initialize_empty_state("Dataframe empty after cleaning."); return

            self.features = create_restaurant_features(self.clean_df)
            if self.features.empty or self.features.shape[1] == 0: self._initialize_empty_state("Feature creation failed."); return

            self._train_rating_predictor()

            # --- Persist to disk ---
            if self.rating_model is not None:
                joblib.dump({
                    'clean_df':          self.clean_df,
                    'features':          self.features,
                    'rating_model':      self.rating_model,
                    'feature_importance': self.feature_importance,
                    'evaluation_metrics': self.evaluation_metrics,
                }, RF_CACHE_FILE)
                _write_fingerprint(csv_path)
        except Exception as e:
            self._initialize_empty_state("Error during initialization:")
            st.exception(e)

    def _initialize_empty_state(self, error_message):
        state_key = f"error_shown_{error_message[:50]}"
        if error_message and not st.session_state.get(state_key, False):
             st.error(f"FilteredRecommender Error: {error_message}")
             st.session_state[state_key] = True
        self.rating_model = None; self.features = pd.DataFrame(); self.feature_importance = pd.DataFrame(columns=['feature', 'importance'])
        self.evaluation_metrics = {'mae': np.nan, 'rmse': np.nan, 'r2': np.nan, 'oob_score': np.nan}

    def _train_rating_predictor(self):
        X = self.features.drop(columns=['rate'], errors='ignore')  # rate is the target: keeping it in X leaks the answer
        if 'rate' not in self.clean_df.columns or not pd.api.types.is_numeric_dtype(self.clean_df['rate']): self._initialize_empty_state("'rate' column invalid."); return
        y = self.clean_df['rate']
        if len(X) < 10: self._initialize_empty_state("Dataset too small (<10 samples)."); return

        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

            self.rating_model = RandomForestRegressor(
                n_estimators=150, max_depth=20, max_features='sqrt',
                min_samples_leaf=4, min_samples_split=8,
                random_state=42, n_jobs=-1, oob_score=True
            )
            self.rating_model.fit(X_train, y_train)

            y_pred = self.rating_model.predict(X_test); y_pred = np.clip(y_pred, 1.0, 5.0)
            self.evaluation_metrics = {'mae': mean_absolute_error(y_test, y_pred), 'rmse': np.sqrt(mean_squared_error(y_test, y_pred)), 'r2': r2_score(y_test, y_pred)}
            if hasattr(self.rating_model, 'oob_score_'): self.evaluation_metrics['oob_score'] = self.rating_model.oob_score_

            if hasattr(self.rating_model, 'feature_importances_'):
                importances = self.rating_model.feature_importances_
                feature_names = X.columns
                if len(importances) == len(feature_names):
                    self.feature_importance = pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values('importance', ascending=False).head(25)
                else:
                    st.warning(f"Feature importance mismatch: {len(importances)} vs {len(feature_names)}")
                    self.feature_importance = pd.DataFrame(columns=['feature', 'importance'])
            else: self.feature_importance = pd.DataFrame(columns=['feature', 'importance'])

        except Exception as e:
             self._initialize_empty_state(f"Model training failed:")
             st.exception(e)
    # --- Methods get_cuisines, get_locations, etc. remain the same ---
    def get_cuisines(self):
        if self.clean_df is None or 'cuisines' not in self.clean_df.columns: return []
        all_cuisines = set(c for cuisines_list in self.clean_df['cuisines'] if isinstance(cuisines_list, list) for c in cuisines_list if c and c.strip())
        return sorted(list(all_cuisines))
    def get_locations(self):
        if self.clean_df is None or 'location' not in self.clean_df.columns: return []
        valid_locations = self.clean_df['location'].astype(str).unique()
        valid_locations = [loc for loc in valid_locations if loc and loc not in ['Unknown', 'Other']]
        return sorted(valid_locations)
    def get_listed_in_types(self):
        if self.clean_df is None or 'listed_in(type)' not in self.clean_df.columns: return []
        valid_types = self.clean_df['listed_in(type)'].astype(str).unique()
        valid_types = [typ for typ in valid_types if typ and typ not in ['Unknown', 'Other']]
        return sorted(valid_types)
    def get_cost_range(self):
        if self.clean_df is None or 'approx_cost(for two people)' not in self.clean_df.columns or self.clean_df['approx_cost(for two people)'].isnull().all(): return (0, 2000)
        min_cost = self.clean_df['approx_cost(for two people)'].min(); max_cost = self.clean_df['approx_cost(for two people)'].max()
        min_cost = 0 if pd.isna(min_cost) else int(min_cost); max_cost = 5000 if (pd.isna(max_cost) or max_cost > 10000) else int(max_cost)
        if min_cost >= max_cost: max_cost = min_cost + 100
        return (min_cost, max_cost)
    def recommend_restaurants(self, cuisine=None, location=None, cost_range=None, min_rating=None, online_order_filter=None, listed_in_type_filter=None, limit=5):
        if self.clean_df is None or self.clean_df.empty: return pd.DataFrame()
        filtered_df = self.clean_df.copy()
        if cuisine: filtered_df = filtered_df[filtered_df['cuisines'].apply(lambda x: cuisine in x if isinstance(x, list) else False)]
        if location: filtered_df = filtered_df[filtered_df['location'] == location]
        if cost_range:
            min_cost, max_cost = cost_range
            if min_cost is not None and max_cost is not None:
                cost_col = 'approx_cost(for two people)'; filtered_df = filtered_df[(filtered_df[cost_col] >= min_cost) & (filtered_df[cost_col] <= max_cost)]
        if min_rating: filtered_df = filtered_df[filtered_df['rate'] >= min_rating]
        if online_order_filter is not None: filtered_df = filtered_df[filtered_df['online_order'] == online_order_filter]
        if listed_in_type_filter: filtered_df = filtered_df[filtered_df['listed_in(type)'] == listed_in_type_filter]
        sort_cols = [col for col in ['rate', 'votes'] if col in filtered_df.columns]
        if sort_cols: filtered_df = filtered_df.sort_values(by=sort_cols, ascending=[False, False])
        result_columns = ['name', 'cuisines', 'location', 'rate', 'approx_cost(for two people)', 'votes', 'url', 'phone', 'book_table']
        valid_result_columns = [col for col in result_columns if col in filtered_df.columns]
        return filtered_df.head(limit)[valid_result_columns]

    def get_evaluation_metrics(self): return self.evaluation_metrics
    def get_top_features(self, n=20): return self.feature_importance.head(n) if not self.feature_importance.empty else pd.DataFrame(columns=['feature', 'importance'])
    def plot_feature_importance(self):
        fig, ax = plt.subplots(figsize=(10, 8))
        top_features = self.get_top_features(20)
        if not top_features.empty:
            sns.barplot(x='importance', y='feature', data=top_features, ax=ax, palette='magma')
            ax.set_title('Top 20 Feature Importances (Random Forest)', fontsize=14); ax.set_xlabel('Importance Score (Mean Decrease in Impurity)', fontsize=10); ax.set_ylabel('Feature', fontsize=12)
            plt.tight_layout()
        else: ax.text(0.5, 0.5, "Feature importance data unavailable.", ha='center', va='center', fontsize=12); ax.set_title('Feature Importance', fontsize=14)
        return fig


# ---------- Streamlit UI ----------

@st.cache_resource
def load_data(file_path='Zomato.csv'):
    try:
        df = pd.read_csv(file_path)
        if 'name' not in df.columns or 'location' not in df.columns or 'rate' not in df.columns:
             raise ValueError("CSV must contain at least 'name', 'location', and 'rate' columns.")
        return df
    except FileNotFoundError: st.error(f"❌ Data file '{file_path}' not found."); return None
    except Exception as e: st.error(f"❌ Error loading data: {e}"); return None

@st.cache_resource
def initialize_recommenders(_df):
    if _df is None or _df.empty: return None, None
    similar_rec = None; filtered_rec = None
    csv_path = 'Zomato.csv'

    cache_hit = KNN_CACHE_FILE.exists() and RF_CACHE_FILE.exists() and _fingerprint_matches(csv_path)
    if cache_hit:
        status_msg = "⚡ Loading models from cache..."
    else:
        status_msg = "🔧 First run: training models (this takes ~2 min, then it's instant forever)..."

    with st.status(status_msg, expanded=not cache_hit) as status:
        try:
            st.write("🔍 Building KNN Similar-Restaurant model...")
            similar_rec = SimilarRestaurantRecommender(_df, csv_path=csv_path)
            st.write("🌲 Building Random Forest rating model...")
            filtered_rec = FilteredRestaurantRecommender(_df, csv_path=csv_path)

            models_ok = (
                hasattr(similar_rec, 'model') and similar_rec.model is not None and
                hasattr(filtered_rec, 'rating_model') and filtered_rec.rating_model is not None
            )
            if models_ok:
                label = "✅ Models loaded from cache!" if cache_hit else "✅ Models trained and cached!"
                status.update(label=label, state="complete", expanded=False)
            else:
                status.update(label="⚠️ Initialization incomplete — check errors above.", state="error")

            return similar_rec, filtered_rec
        except Exception as e:
            status.update(label="🚨 Critical error during initialization.", state="error")
            st.exception(e)
            return similar_rec, filtered_rec

# Card Display Function
def display_restaurant_card(restaurant):
    # ... (keep display_restaurant_card function the same) ...
    name = restaurant.get('name', 'N/A'); location = restaurant.get('location', 'N/A')
    cuisines_list = restaurant.get('cuisines', []); cuisines_str = ', '.join(c for c in cuisines_list if c) if isinstance(cuisines_list, list) else 'N/A'
    rate = restaurant.get('rate', None); cost = restaurant.get('approx_cost(for two people)', None)
    votes = restaurant.get('votes', 0)
    phone = restaurant.get('phone', ''); url = restaurant.get('url', '')
    book_table_val = restaurant.get('book_table', 0); book_table_str = "Yes" if book_table_val == 1 else "No"
    rating_display, rating_bg_color = "N/A", "#bdc3c7"
    if rate is not None:
        try:
            rate_float = float(rate); rating_display = f"{rate_float:.1f} ★"
            if rate_float >= 4.0: rating_bg_color = "#2ecc71"
            elif rate_float >= 3.5: rating_bg_color = "#f39c12"
            else: rating_bg_color = "#e74c3c"
        except (ValueError, TypeError): rating_display = "Invalid"
    cost_display = "Cost N/A"
    if cost is not None:
        try: cost_display = f"₹{float(cost):,.0f} for two"
        except (ValueError, TypeError): cost_display = "Cost Invalid"
    votes_display = f"{int(votes):,}" if pd.notna(votes) else "N/A"
    st.markdown(f"""
    <div class="card"> <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap;">
        <div style="flex-grow: 1; min-width: 60%; margin-right: 20px;"> <div class='restaurant-name'>{name}</div> <div class='cuisines'>{cuisines_str}</div>
            <div class='details'><span class="icon">📍</span><strong>Location:</strong> <span>{location}</span></div> <div class='details'><span class="icon">📅</span><strong>Book Table:</strong> <span>{book_table_str}</span></div>
            {'<div class="details"><span class="icon">📞</span><strong>Phone:</strong> <span>' + phone + '</span></div>' if phone else '<div class="details"><span class="icon">📞</span><strong>Phone:</strong> <span>Not Available</span></div>'}
            {'<div class="details"><span class="icon">🔗</span><strong>Visit:</strong> <span><a href="' + url + '" target="_blank" class="url-link">Website</a></span></div>' if url and url.startswith('http') else ''}
        </div> <div class='rating-section' style="text-align: right; min-width: 120px; margin-top: 5px;">
            <span class='rating' style='background-color: {rating_bg_color};'>{rating_display}</span> <div class='cost'>{cost_display}</div> <div class='votes'>📊 {votes_display} Votes</div>
        </div> </div> { "<div style='text-align: right; margin-top: 10px;'><span class='badge'>Predicted Rating</span></div>" if restaurant.get('is_predicted', False) else "" }
    </div>""", unsafe_allow_html=True)


def main():
    st.markdown("<h1 class='main-header'>🍔 Bangalore Restaurant Explorer 🍜</h1>", unsafe_allow_html=True)
    if analyzer is None: st.error("❌ Sentiment Analyzer failed. Text features disabled.");

    df = load_data()
    if df is None: st.warning("⚠️ Please ensure 'Zomato.csv' is available."); return

    # Don't use spinner here, rely on logs/errors inside init
    similar_recommender, filtered_recommender = initialize_recommenders(df)

    recommenders_ok = similar_recommender is not None and filtered_recommender is not None
    similar_model_ready = recommenders_ok and hasattr(similar_recommender, 'model') and similar_recommender.model is not None
    filter_model_ready = recommenders_ok and hasattr(filtered_recommender, 'rating_model') and filtered_recommender.rating_model is not None
    models_ready = similar_model_ready and filter_model_ready

    tab1, tab2, tab3 = st.tabs(["✨ Find Similar", "🔍 Filter & Discover", "📊 Insights"])

    # --- Tab 1: Similar ---
    with tab1:
        st.markdown("<h2 class='sub-header'>Find Restaurants Similar To One You Like</h2>", unsafe_allow_html=True)
        if not similar_model_ready: st.warning("⚠️ Similar finder unavailable (check initialization logs above).")
        else:
            restaurant_names = similar_recommender.get_restaurant_names()
            if not restaurant_names: st.warning("No restaurants available for selection.")
            else:
                 selected_restaurant = st.selectbox("Select a restaurant you like:", options=restaurant_names, index=0, key="similar_select")
                 num_recommendations = st.number_input("How many similar restaurants?", min_value=1, max_value=15, value=5, step=1, key="similar_num")
                 if st.button("✨ Find Similar Restaurants!", key="similar_btn"):
                     with st.spinner(f"Searching near '{selected_restaurant}'..."):
                         recommendations = similar_recommender.recommend_similar_restaurants(selected_restaurant, n_recommendations=num_recommendations)
                         if isinstance(recommendations, str): st.error(recommendations)
                         elif recommendations.empty: st.info(f"No significantly similar restaurants found.")
                         else:
                             st.success(f"Here are {len(recommendations)} similar options:")
                             for _, restaurant in recommendations.iterrows(): display_restaurant_card(restaurant.to_dict())
                             st.divider()

    # --- Tab 2: Filtered (Corrected Reset Logic) ---
    with tab2:
        st.markdown("<h2 class='sub-header'>Discover Restaurants by Filtering</h2>", unsafe_allow_html=True)
        if not filter_model_ready: st.warning("⚠️ Filter & Discover unavailable (check initialization logs above).")
        else:
            # Define default values
            default_cuisine = ""
            default_location = ""
            default_type = ""
            default_online_choice = "Any"
            default_rating = 3.8
            default_num_results = 6
            cost_min_val, cost_max_val = filtered_recommender.get_cost_range() if recommenders_ok else (0, 5000)
            default_min_cost = 200
            default_max_cost = 3000

            cuisines = [""] + (filtered_recommender.get_cuisines() if recommenders_ok else [])
            locations = [""] + (filtered_recommender.get_locations() if recommenders_ok else [])
            listed_types = [""] + (filtered_recommender.get_listed_in_types() if recommenders_ok else [])
            min_r, max_r = 1.0, 5.0

            # Initialize filter session state keys *only if they don't already exist*
            filter_keys = {
                "filter_cuisine": default_cuisine,
                "filter_location": default_location,
                "filter_min_cost": max(cost_min_val, min(default_min_cost, cost_max_val)),
                "filter_max_cost": min(cost_max_val, max(default_max_cost, cost_min_val)),
                "filter_type": default_type,
                "filter_online": default_online_choice,
                "filter_rating": default_rating,
                "filter_num": default_num_results,
            }
            for key, default_val in filter_keys.items():
                if key not in st.session_state:
                    st.session_state[key] = default_val
            if st.session_state.filter_cuisine not in cuisines:
                st.session_state.filter_cuisine = default_cuisine
            if st.session_state.filter_location not in locations:
                st.session_state.filter_location = default_location
            if st.session_state.filter_type not in listed_types:
                st.session_state.filter_type = default_type

            def _reset_filters(defaults):
                for k, v in defaults.items():
                    st.session_state[k] = v

            st.markdown("#### Filter Options")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.selectbox("🍜 Cuisine", cuisines, key="filter_cuisine", disabled=not recommenders_ok)
                st.selectbox("📍 Location", locations, key="filter_location", disabled=not recommenders_ok)
            with col2:
                st.number_input("💰 Min Budget (₹)", min_value=cost_min_val, max_value=cost_max_val, step=50, key="filter_min_cost", disabled=not recommenders_ok)
                st.number_input("💰 Max Budget (₹)", min_value=cost_min_val, max_value=cost_max_val, step=50, key="filter_max_cost", disabled=not recommenders_ok)
                if st.session_state.filter_min_cost > st.session_state.filter_max_cost:
                    st.warning("Min budget > Max budget! Using Min budget as the upper bound.")
            with col3:
                st.selectbox("🍽️ Type (Buffet, etc.)", listed_types, key="filter_type", disabled=not recommenders_ok)
                st.radio("🛒 Online Order?", ("Any", "Yes", "No"), key="filter_online", horizontal=True, disabled=not recommenders_ok)

            st.slider("⭐ Minimum Rating", min_r, max_r, step=0.1, key="filter_rating", disabled=not recommenders_ok)
            st.number_input("Show how many results?", min_value=1, max_value=25, step=1, key="filter_num", disabled=not recommenders_ok)

            # --- Action Buttons ---
            button_col1, button_col2 = st.columns([3, 1])
            with button_col1:
                find_pressed = st.button("🔍 Find Matching Restaurants!", key="filtered_btn", disabled=not filter_model_ready)
            with button_col2:
                st.button(
                    "🔄 Reset Filters",
                    key="reset_btn_key",
                    type="secondary",
                    disabled=not recommenders_ok,
                    help="Reset all filters to default values",
                    on_click=_reset_filters,
                    args=(filter_keys,),
                )

            # --- Recommendation Logic ---
            if find_pressed:
                with st.spinner("Filtering restaurants..."):
                    cuisine_filter = st.session_state.filter_cuisine or None; location_filter = st.session_state.filter_location or None
                    min_cost_val = st.session_state.filter_min_cost
                    max_cost_val = max(min_cost_val, st.session_state.filter_max_cost)
                    cost_filter = (min_cost_val, max_cost_val); type_filter = st.session_state.filter_type or None
                    online_filter_val = 1 if st.session_state.filter_online == "Yes" else 0 if st.session_state.filter_online == "No" else None
                    recommendations = filtered_recommender.recommend_restaurants(
                        cuisine=cuisine_filter, location=location_filter, cost_range=cost_filter,
                        min_rating=st.session_state.filter_rating, online_order_filter=online_filter_val,
                        listed_in_type_filter=type_filter, limit=st.session_state.filter_num
                    )
                    if recommendations.empty: st.info("😥 No restaurants found matching all criteria.")
                    else:
                        st.success(f"🎉 Found {len(recommendations)} matching restaurants:")
                        for _, restaurant in recommendations.iterrows(): display_restaurant_card(restaurant.to_dict())
                        st.divider()

    # --- Tab 3: Insights (Corrected with textwrap) ---
    with tab3:
        st.markdown("<h2 class='sub-header'>Dataset & Model Insights</h2>", unsafe_allow_html=True)
        if not recommenders_ok: st.warning("⚠️ Insights partially unavailable due to initialization errors.")

        st.markdown("### 📈 Key Metrics")
        col1, col2 = st.columns(2)

        with col1:
            df_size = "N/A"
            if recommenders_ok and hasattr(filtered_recommender, 'clean_df') and filtered_recommender.clean_df is not None:
                df_size = f"{len(filtered_recommender.clean_df):,}"
            st.metric(label="Unique Restaurants Analyzed", value=df_size)

        with col2:
            r2_value = np.nan
            if filter_model_ready:
                metrics = filtered_recommender.get_evaluation_metrics()
                r2_value = metrics.get('r2', np.nan)
            st.metric(label="Rating Model R² Score",
                      value=f"{r2_value:.2f}" if pd.notna(r2_value) else "N/A",
                      help="R-squared: How well the model explains rating variance (0 to 1, higher is better). Calculated on a test set.")

        st.divider()
        st.markdown("### 🧠 Understanding the Models Used")
        with st.expander("How 'Find Similar' Works (K-Nearest Neighbors)"):
            st.markdown(textwrap.dedent("""
                **Goal:** Find restaurants with the most similar overall profile to one you choose.

                **Method:**
                1.  **Mapping:** Each restaurant is placed on a multi-dimensional "map" based on features like: `rating`, `log(votes)`, `cost`, `cuisine types`, `location type`, `service types` (delivery, buffet etc.), `online order`, `booking`, and `review length`.
                2.  **Finding Neighbors:** When you select a restaurant, KNN finds its spot on the map and identifies the 'k' restaurants closest to it using **Cosine Similarity**. This measures how alike the *directions* of their feature profiles are.
                3.  **Result:** The closest neighbors are recommended.

                *Think of it like finding people with similar tastes based on what they like across many categories.*
            """))
        with st.expander("How 'Filter & Discover' Works (Random Forest)"):
             st.markdown(textwrap.dedent("""
                 **Goal:** Predict restaurant ratings to help rank restaurants that match your filters.

                 **Method:**
                 1.  **Learning from Data:** A **Random Forest** (an ensemble of many decision trees) is trained on the data. Each tree learns different simple rules (e.g., "IF cost > 1000 AND votes > 500 THEN rating likely > 4.0"). The model considers *all* created features, including `review sentiment`, `dishes liked` keywords, `cuisines`, `location`, `cost`, `votes`, etc.
                 2.  **Prediction & Ranking:** The model predicts a restaurant's rating from everything *except* the rating itself (cost, votes, cuisine, location, review sentiment, dishes liked...), so the R² and feature importances show what drives ratings. Filtered results are ranked by actual `rate`, then `votes`; the model is used for insight, not ranking.
                 3.  **Robustness:** Using many trees makes the Random Forest less likely to fixate on quirks in the training data compared to a single tree.

                 *Think of it as asking a large committee of experts (the trees) what makes a restaurant good, then using that wisdom to rank your filtered choices.*
             """))

        st.divider()

        if filter_model_ready:
            st.markdown("### 📊 Feature Importance")
            st.caption("What factors did the Random Forest model find most influential for predicting ratings?")
            with st.spinner("Generating feature importance plot..."):
                try: fig_importance = filtered_recommender.plot_feature_importance(); st.pyplot(fig_importance)
                except Exception as e: st.error(f"Could not display feature importance plot: {e}")
        else: st.info("Feature importance plot unavailable as model didn't train successfully.")

        st.divider()

        if recommenders_ok and hasattr(filtered_recommender, 'clean_df') and filtered_recommender.clean_df is not None:
            st.markdown("### 📈 Dataset Quick Look")
            col_stats1, col_stats2 = st.columns(2)
            with col_stats1:
                st.markdown("#### Top 10 Cuisines")
                try:
                    if 'cuisines' in filtered_recommender.clean_df.columns:
                         all_cuisines = [c for cuisines in filtered_recommender.clean_df['cuisines'] if isinstance(cuisines, list) for c in cuisines if c]
                         cuisine_counts = Counter(all_cuisines); top_cuisines_df = pd.DataFrame(cuisine_counts.most_common(10), columns=['Cuisine', 'Count'])
                         st.dataframe(top_cuisines_df, width='stretch', hide_index=True)
                    else: st.info("Cuisine data not available.")
                except Exception as e: st.error(f"Error displaying cuisines: {e}")
            with col_stats2:
                st.markdown("#### Top 10 Locations")
                try:
                     if 'location' in filtered_recommender.clean_df.columns:
                         location_counts = filtered_recommender.clean_df[(filtered_recommender.clean_df['location'].notna()) & (filtered_recommender.clean_df['location'] != '') & (~filtered_recommender.clean_df['location'].isin(['Unknown', 'Other']))]['location'].value_counts().head(10)
                         st.dataframe(location_counts, width='stretch', column_config={"value_counts": "Count"})
                     else: st.info("Location data not available.")
                except Exception as e: st.error(f"Error displaying locations: {e}")

            st.markdown("#### Rating Distribution")
            try:
                if 'rate' in filtered_recommender.clean_df.columns:
                     fig_rating, ax_rating = plt.subplots(figsize=(10, 4))
                     sns.histplot(filtered_recommender.clean_df['rate'].dropna(), bins=30, kde=True, ax=ax_rating, color='#ff6347', edgecolor='#fff')
                     ax_rating.set_title('Distribution of Restaurant Ratings', fontsize=14); ax_rating.set_xlabel('Rating (1.0 to 5.0)', fontsize=12); ax_rating.set_ylabel('Number of Restaurants', fontsize=12); ax_rating.set_xlim(1, 5)
                     ax_rating.grid(axis='y', linestyle='--', alpha=0.6)
                     st.pyplot(fig_rating)
                else: st.info("Rating data not available.")
            except Exception as e: st.error(f"Could not plot rating distribution: {e}")
        else:
             st.info("Dataset statistics unavailable.")


# Run the app
if __name__ == "__main__":
    # Initialize session state keys if they don't exist
    if 'error_shown' not in st.session_state: st.session_state.error_shown = {}
    if 'init_incomplete_warn' not in st.session_state: st.session_state.init_incomplete_warn = False

    main()