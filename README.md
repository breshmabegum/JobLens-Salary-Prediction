# JobLens Live — Real-Time Job Market Intelligence & ML Salary Prediction

[![Live Streamlit App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://breshmabegum-joblens-salary-prediction-streamlit-app-wv78or.streamlit.app/)
[![Daily Live Data Update](https://github.com/breshmabegum/JobLens-Salary-Prediction/actions/workflows/update_live_data.yml/badge.svg)](https://github.com/breshmabegum/JobLens-Salary-Prediction/actions/workflows/update_live_data.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.2-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

An end-to-end **real-time job market analytics & ML salary prediction platform** combining **live public job APIs**, **automated daily GitHub Actions ETL**, **live USD → INR currency conversion**, and a **250,000-row Scikit-learn ML pipeline** (`R² = 0.9805`).

- **Live Web App:** [JobLens Live (Streamlit)](https://breshmabegum-joblens-salary-prediction-streamlit-app-wv78or.streamlit.app/)

---

## What Makes It Live

| Layer | Technology / Source | Refresh Frequency |
| :--- | :--- | :--- |
| **Live Job Postings** | [Remotive](https://remotive.com/api/remote-jobs), [Jobicy](https://jobicy.com/api/v2/remote-jobs), [Arbeitnow](https://www.arbeitnow.com/api/job-board-api) (zero API key required) | Real-time (30-min cache + manual Refresh button) |
| **Live FX Rates** | [Open ER-API](https://open.er-api.com/v6/latest/USD) (`USD` ↔ `INR`, `EUR`, `GBP`, `CAD`, `AUD`, `SGD`) | Real-time |
| **Automated Daily ETL** | GitHub Actions (`update_live_data.yml`) commits deduplicated snapshots to `data/live_jobs_snapshot.csv` | Daily at `03:30 UTC (09:00 IST)` + manual trigger |
| **Optional India/US Salaries** | Adzuna API (`ADZUNA_APP_ID` & `ADZUNA_APP_KEY` via Secrets) | Real-time when keys are configured |
| **ML Salary Inference** | Pre-trained `HistGradientBoostingRegressor` & `LinearRegression` pipelines (`models/*.joblib`) | Instant inference (<100 ms) |

---

## Key Features

1. **Resume Upload → Matching Jobs & Skill Gap (`resume_matcher.py`):** Upload any PDF, DOCX, or TXT resume (processed strictly in memory — never saved!) to auto-extract skills, rank best-fit roles, estimate salary with the trained ML model, score live jobs (`Match %`, `Matched Skills`, `Missing Skills`), chart high-demand skill gaps, and auto-build direct Apply links for your city.
2. **Hyderabad & India Skills → Direct Apply (`portal_links.py`):** Unified table where every skill/role row has instant pre-filtered **Apply ↗** links in **Hyderabad** (default), Bengaluru, Chennai, Pune, Mumbai, Delhi NCR, Remote (India), All India, USA, UK, or Worldwide across **LinkedIn Jobs, Naukri.com, Indeed India, Foundit, Internshala, and Google Jobs**.
3. **Global Live Job API Feed:** Search/filter live postings by keyword, role category, **region eligibility** (`India / Worldwide Eligible`), location, remote status, and disclosed salary; view live top in-demand skills, role distribution, disclosed salary box plots, and side-by-side **Apply ↗** + **Hyderabad ↗** links.
4. **Explainable ML Salary Predictor:** Enter all 9 profile features to get instant **INR (LPA) / USD** predictions, city cost-of-living display adjustment for India hubs, **80% calibrated residual range**, **0–20 yr what-if salary curve**, **step-by-step Waterfall salary breakdown ("Why This Salary?")**, **ML-simulated "How to Boost This Salary" levers**, and 1-click apply links for the predicted role in your chosen city.
5. **1-Click Demo Mode & Real Benchmarks:** Visitors without a resume handy can click **Try Demo Profile** to explore the full Resume → Job Match → Skill Gap → Direct Apply flow instantly. All metrics (`R²`, `MAE`, `RMSE`, `MAPE`), permutation feature importances, and daily GitHub Actions ETL health are live-computed and exportable as CSV / JSON.

---

## ML Model Results (250,000 Records, 80:20 Split)

- **Dataset:** [Kaggle — Job Salary Prediction Dataset (hosan707)](https://www.kaggle.com/datasets/hosan707/job-salary-prediction-dataset) (`250,000` rows × `10` columns, `0` nulls)
- **Salary Range:** Min `$31,867` | Median `$143,453` | Mean `$145,718` | Max `$333,046`

| Model | R² Score | MAE ($) | RMSE ($) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression (One-Hot Encoding) | 0.9635 | $5,436.10 | $7,125.52 | 4.14% |
| **HistGradientBoostingRegressor (Best)** | **0.9805** | **$4,154.68** | **$5,204.88** | **3.06%** |

**Top Salary Drivers (Permutation Importance on 5,000 Test Rows):**  
`location` (34.3%) · `experience_years` (19.6%) · `company_size` (17.2%) · `job_title` (16.8%) · `education_level` (9.6%) · `skills_count` (1.6%) · `certifications` (0.5%) · `remote_work` (0.5%)

---

## Project Structure

```text
JobLens-Salary-Prediction/
├── streamlit_app.py                     # Interactive 4-tab Streamlit Live Dashboard
├── live_jobs_fetcher.py                 # Multi-source live job & FX ETL client
├── train_models.py                      # Reproducible 250k ML training & evaluation pipeline
├── models/
│   ├── model_hgb.joblib                 # Trained HistGradientBoostingRegressor pipeline (310 KB)
│   ├── model_lr.joblib                  # Trained LinearRegression pipeline (2 KB)
│   └── model_metadata.json              # Real metrics, importances, categories & benchmarks
├── data/
│   ├── live_jobs_snapshot.csv           # Auto-updated daily live job postings snapshot
│   ├── live_metadata.json               # Last sync timestamp & per-source API health
│   └── fx_rates.json                    # Cached USD exchange rates
├── .github/workflows/
│   └── update_live_data.yml             # Daily GitHub Actions live data sync
├── requirements.txt
└── README.md
```

---

## Run Locally

```bash
git clone https://github.com/breshmabegum/JobLens-Salary-Prediction.git
cd JobLens-Salary-Prediction
pip install -r requirements.txt
python live_jobs_fetcher.py --update-snapshot   # optional: refresh snapshot now
streamlit run streamlit_app.py
```

To retrain the ML models from the Kaggle CSV:

```bash
python train_models.py --data path/to/job_salary_prediction_dataset.csv
```

---

## Author

**Reshma Begum**  
[LinkedIn](https://linkedin.com/in/reshma-begum-) · [GitHub](https://github.com/breshmabegum) · [Hugging Face](https://huggingface.co/reshmabegum)
