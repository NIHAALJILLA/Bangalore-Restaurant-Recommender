# Bangalore Restaurant Recommendation System

A Streamlit application for exploring Bangalore restaurants using **content-based similarity search, preference filters, and rating-model insights**. The project combines Python data processing, scikit-learn, text features, VADER sentiment analysis, and an interactive dashboard.

**Author:** Nihaal Kumar Jilla  
**GitHub:** [@NIHAALJILLA](https://github.com/NIHAALJILLA)

## Project overview

The application reads a local Zomato Bangalore restaurants CSV dataset, cleans and consolidates restaurant records, engineers numerical and text features, and exposes three interactive views:

1. **Find Similar** — choose a restaurant and retrieve nearby restaurant profiles using a cosine-distance nearest-neighbor model.
2. **Filter & Discover** — filter restaurants by cuisine, location, budget, rating, online ordering, and listing type.
3. **Insights** — view dataset summaries, Random Forest rating-model evaluation, feature importance, cuisine/location counts, and rating distribution.

## Features

- Data cleaning for ratings, cost, votes, service flags, cuisines, and missing columns.
- Duplicate consolidation using normalized restaurant name and location.
- Numerical features such as rating, cost for two, service flags, log-transformed votes, and review-string length.
- Multi-hot cuisine features and one-hot categorical features for location, restaurant type, and listing type.
- VADER compound sentiment feature derived from the review text field.
- TF-IDF features for the `dish_liked` text field, including unigrams and bigrams.
- StandardScaler and cosine-distance KNN for similar-restaurant retrieval.
- RandomForestRegressor for rating prediction, test-set metrics, and feature importance.
- Disk caching with joblib and a CSV fingerprint based on file size and modification time.
- Streamlit tabs, restaurant cards, filter controls, and dataset/model visualizations.

## Project structure

```text
Bangalore-Restaurant-Recommender/
├── app.py              # Streamlit UI, cleaning, feature engineering, KNN, Random Forest
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
├── .gitignore          # Excludes local dataset, model cache, and generated files
├── Zomato.csv          # Local input dataset (download separately; not included)
└── model_cache/        # Generated joblib models and CSV fingerprint (not committed)
```

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Application logic and data processing |
| Streamlit | Interactive web dashboard |
| pandas | CSV loading, cleaning, aggregation, and filtering |
| NumPy | Numerical transformations and metric calculations |
| scikit-learn | KNN, StandardScaler, TF-IDF, Random Forest, train/test split, and evaluation metrics |
| NLTK VADER | Rule-based sentiment scoring of review text |
| Matplotlib | Plot construction |
| Seaborn | Statistical visualizations |
| joblib | Persisting fitted recommenders and model artifacts |

## Dataset setup

The app expects a file named **`Zomato.csv`** in the same directory as `app.py`.

1. Obtain the Zomato Bangalore restaurant dataset from its Kaggle source.
2. Place the downloaded file in the project root.
3. Ensure its filename is exactly `Zomato.csv`.

The application checks for the minimum required columns `name`, `location`, and `rate`. Other expected columns are created with fallback values during cleaning, but meaningful results depend on the dataset containing the relevant restaurant attributes.

**Dataset note:** The CSV is not included in this repository. Check the dataset's licence and terms before redistributing it. The dataset may contain third-party restaurant information and user review text.

## Installation and run

### Requirements

- Python 3.9 or newer
- Internet access on first run if the NLTK VADER lexicon is not already installed
- The `Zomato.csv` dataset in the project directory

### 1. Clone the repository

```bash
git clone https://github.com/NIHAALJILLA/Bangalore-Restaurant-Recommender.git
cd Bangalore-Restaurant-Recommender
```

### 2. Create a virtual environment (recommended)

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

Streamlit prints a local URL in the terminal and opens the application in a browser.

## How the system works

### 1. Data loading and cleaning

`load_data()` reads `Zomato.csv` into a pandas DataFrame and checks for the minimum required columns. `clean_data()` converts rating and cost fields to numeric values, converts online-order and table-booking flags to 0/1, splits cuisine strings into lists, normalizes review and dish text, and fills missing numerical values using medians or fallback defaults.

### 2. Duplicate consolidation

`remove_duplicates()` builds a key from normalized restaurant name and location. It groups repeated listings, averages ratings and costs, sums votes, keeps representative descriptive fields, and combines cuisine labels.

### 3. Feature engineering

`create_restaurant_features()` combines:
- Numerical restaurant attributes, including rating and cost.
- `log_votes = log(1 + votes)`, to compress a highly skewed vote count.
- Cuisine indicator features.
- One-hot features for common location, restaurant type, and listing type categories.
- VADER compound sentiment from review text.
- Up to 75 TF-IDF terms from `dish_liked`, with one- and two-word n-grams.

### 4. Find Similar: K-nearest neighbors

The similarity recommender selects a feature subset, standardizes it with `StandardScaler`, and fits `NearestNeighbors` using the cosine metric and brute-force search. When a user selects a restaurant, the app queries its feature vector and returns the closest restaurant rows.

Cosine distance is used to compare the direction of feature vectors. Lower cosine distance indicates a closer match. This is a content/profile similarity approach; it does not use user-item interaction history.

### 5. Filter & Discover

The filter tab applies the selected constraints directly to the cleaned restaurant DataFrame. Results are sorted by the existing restaurant rating (`rate`) and then votes, both descending.

### 6. Random Forest rating model and Insights

A `RandomForestRegressor` predicts the numeric `rate` target using the other engineered features. The source explicitly drops `rate` from `X` to avoid directly leaking the target into the model inputs. The app reports:
- **MAE:** mean absolute prediction error.
- **RMSE:** root mean squared error.
- **R²:** coefficient of determination.
- **OOB score:** out-of-bag score where available.
- **Feature importance:** impurity-based importance values from the fitted forest.

**Important implementation distinction:** Random Forest is used for rating-model analysis and feature importance. The current Filter & Discover method sorts its matching rows by the dataset's actual `rate` and `votes`; it does not use the Random Forest prediction to rank those results. R² is not recommendation accuracy, and R² can be negative on a test set.

## Model caching

The application stores fitted objects under `model_cache/`:
- `knn_recommender.joblib`
- `rf_recommender.joblib`
- `csv_fingerprint.txt`

The fingerprint uses the CSV file size and modification time. If the dataset is updated, delete the `model_cache/` directory and restart the app to force a rebuild. Cache files are generated locally and are excluded from version control.

## Important limitations

- Recommendations depend on the quality, completeness, and freshness of the supplied CSV.
- Restaurant-name selection can be ambiguous when multiple outlets share a name.
- Review sentiment is calculated from the stored review text field as a whole; the code does not separately model every individual review.
- TF-IDF and categorical vocabularies are fitted on the dataset before the model train/test split. This can introduce preprocessing leakage; a production evaluation should fit preprocessing only on training data, preferably using a scikit-learn Pipeline.
- The model cache uses one shared CSV fingerprint file for two independently stored model artifacts. Cache invalidation should be made artifact-specific for stronger consistency.
- The feature importance values describe the fitted model's split behavior; they do not prove causation.
- The dashboard's displayed R² is computed when the model trains. Any R² value mentioned in an earlier report should be re-measured using the exact CSV and environment used for the interview or demonstration.

## Possible future improvements

- Add stable restaurant outlet IDs and branch-aware selection.
- Move preprocessing into a train-only scikit-learn Pipeline and evaluate with cross-validation.
- Evaluate recommendation quality separately using ranking metrics and relevance judgments.
- Improve duplicate aggregation and vote-count handling.
- Use a stronger dataset fingerprint and separate cache metadata per artifact.
- Add tests for parsing, data cleaning, duplicate handling, feature generation, and recommendation edge cases.
- Deploy the app with a controlled dataset and documented data provenance.

## Author

**Nihaal Kumar Jilla**  
[GitHub profile](https://github.com/NIHAALJILLA)
