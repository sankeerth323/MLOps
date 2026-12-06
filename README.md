# Hyderabad Weather Forecasting — End-to-End MLOps Pipeline

A production-grade MLOps system that forecasts the next 7 days of maximum temperature for Hyderabad, India. It automatically retrains daily on fresh weather data, validates the new model against the current production model, and deploys only if performance improves — all without manual intervention.

---

## What It Does

1. Fetches more than 5 years of historical daily weather data from the Open-Meteo Archive API.
2. Creates 47 features including lag features, rolling statistics, temporal features, seasonal encodings, and interaction features.
3. Trains an XGBoost regressor using a chronological 70/15/15 train/validation/test split.
4. Serves predictions through a Streamlit web app.
5. Runs a GitHub Actions workflow daily at 2:00 AM IST to fetch new data and retrain the model.
6. Compares the new model against the production model on a held-out 30-day test set and promotes it only if MAE is lower.
7. Deploys the new model automatically when it passes validation.

---

## Model Performance

| Metric | Score |
| :--- | :--- |
| MAE | 0.32 C |
| RMSE | 0.45 C |
| R2 | 0.9861 |

---

## Tech Stack

| Layer | Tools |
| :--- | :--- |
| Data Source | Open-Meteo Archive API |
| Processing | pandas, NumPy |
| Model | XGBoost |
| Preprocessing | scikit-learn StandardScaler |
| Persistence | joblib |
| Web UI | Streamlit |
| CI/CD | GitHub Actions |
| Version Control | Git + GitHub |

---

## Getting Started

### Prerequisites
- Python 3.10+
- Git

### Local Setup

git clone https://github.com/sankeerth323/MLOps.git
cd MLOps
pip install -r requirements.txt
python src/fetch_weather.py
python src/train.py
streamlit run app.py

The Streamlit app will be available at http://localhost:8501.
Or at this link - https://mlopsdemo323.streamlit.app/

---

## How the Pipeline Works

1. Data Ingestion
fetch_weather.py pulls more than years of daily weather data from the Open-Meteo Archive API.

2. Feature Engineering
feature_engineering.py builds 47 features from raw weather columns.

3. Training
train.py fits an XGBoost regressor on a chronological 70/15/15 split and saves a date-stamped model file.

4. Validation Gate
validate.py compares the new model against the production model on a held-out 30-day test set. The new model is promoted only if its MAE is lower.

5. Deployment
When a new model passes validation, the GitHub Actions workflow replaces model_production.pkl and scaler.pkl with the new versions and commits the changes.

6. Serving
app.py loads the production model and serves single-day and 7-day recursive forecasts through Streamlit.

---


## License

Distributed under the MIT License. See LICENSE for more information.

---

## Author

Sankeerth
- GitHub: https://github.com/sankeerth323
