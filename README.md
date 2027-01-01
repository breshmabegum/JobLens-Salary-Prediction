# JobLens Live — Real-Time Job Market Intelligence, Resume Matcher & Explainable ML

[![Live Streamlit App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://breshmabegum-joblens-salary-prediction-streamlit-app-wv78or.streamlit.app/)
[![Daily Live Data Update](https://github.com/breshmabegum/JobLens-Salary-Prediction/actions/workflows/update_live_data.yml/badge.svg)](https://github.com/breshmabegum/JobLens-Salary-Prediction/actions/workflows/update_live_data.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.2-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

An end-to-end **real-time job market analytics, resume-to-job matching, and explainable ML salary prediction platform** built for **Hyderabad, India & global tech roles**.

- **Live Web App:** [JobLens Live on Streamlit](https://breshmabegum-joblens-salary-prediction-streamlit-app-wv78or.streamlit.app/)
- **Source Code:** [breshmabegum/JobLens-Salary-Prediction](https://github.com/breshmabegum/JobLens-Salary-Prediction)

---

## Architecture

```mermaid
flowchart LR
    A["Free Public APIs\n(Remotive · Jobicy · Arbeitnow)"] --> E["live_jobs_fetcher.py\nNormalize · Extract Skills · Tag Region"]
    B["Open ER-API\n(Live USD → INR FX)"] --> E
    C["Optional Adzuna API\n(India / US Secrets)"] -.-> E
    E --> D["data/live_jobs_snapshot.csv\n(Daily GitHub Actions Cron · 09:00 IST)"]
    E --> F["streamlit_app.py\n(5-Tab Interactive Dashboard)"]
    D --> F
    G["Resume PDF / DOCX / TXT\n(In-Memory Only)"] --> H["resume_matcher.py\nMatch % · Skill Gap · Role Fit"]
    H --> F
    I["models/*.joblib\n(250k Dataset · R² = 0.9805)"] --> F
    J["portal_links.py\n(LinkedIn · Naukri · Indeed · Foundit · Internshala)"] --> F
```

---

## What It Does (5 Clean Tabs)

| Tab | Key Capabilities |
| :--- | :--- |
| **1. Resume Match & Apply** | Upload a **PDF / DOCX / TXT** resume (or click **Try Demo Profile** — processed strictly in memory, never saved). Auto-extracts skills, education, experience & certifications; estimates salary via ML; scores live jobs (`Match %`, `Matched Skills ✅`, `Missing Skills`); charts high-demand skill gaps; and generates 1-click **Apply ↗** links in **Hyderabad** (or any chosen city). |
| **2. Live Jobs (`Hyderabad` default)** | **Unified `Skills → Direct Apply` matrix** where every skill & role sits right next to pre-filtered live apply links across **LinkedIn Jobs, Naukri.com, Indeed India, Foundit, Internshala, and Google Jobs** (configurable by city, experience, work mode & freshness). Below it, explore the real-time **Global API Feed** with `Region Eligibility` filter (`India / Worldwide Eligible`), live skill/role charts, disclosed salary box plots, and side-by-side **Apply ↗** + **Hyderabad ↗** links. |
| **3. Salary Predictor (ML)** | Enter all 9 profile features for instant **INR (LPA) / USD** predictions from both `HistGradientBoostingRegressor` and `LinearRegression`, **80% calibrated residual range**, city benchmark adjustment for Indian hubs, **0–20 yr what-if salary curve**, **Explainable ML Waterfall (`Why This Salary?`)**, **ML-simulated `How to Boost This Salary` levers**, and direct apply links for the predicted role. |
| **4. Model Performance & Insights** | Real held-out test metrics (`R²`, `MAE`, `RMSE`, `MAPE`), **permutation feature importance**, **actual vs predicted scatter plot**, and an interactive 250,000-row benchmark explorer. |
| **5. Data Pipeline & Export** | Live health monitor for every API source & FX feed, architecture summary, optional Adzuna India API instructions, and one-click **CSV / JSON** exports. |

---

## Live Data Sources & Automation

| Layer | Source / Implementation | Refresh |
| :--- | :--- | :--- |
| **Live Job Listings** | [Remotive](https://remotive.com/api/remote-jobs), [Jobicy](https://jobicy.com/api/v2/remote-jobs), [Arbeitnow](https://www.arbeitnow.com/api/job-board-api) (zero API key required) | 30-min app cache + manual Refresh button |
| **Live FX Conversion** | [Open ER-API](https://open.er-api.com/v6/latest/USD) (`USD` ↔ `INR`, `EUR`, `GBP`, `CAD`, `AUD`, `SGD`) | Real-time with cached fallback |
| **Daily Automated ETL** | [update_live_data.yml](.github/workflows/update_live_data.yml) commits deduplicated snapshots & metadata | Daily at `03:30 UTC (09:00 IST)` + manual trigger |
| **India / Global Job Portals** | Dynamic pre-filtered URLs via `portal_links.py` (no scraping, 100% ToS-compliant) | Instant live search in official apps |
| **Optional India Salary Feed** | Adzuna API via `ADZUNA_APP_ID` & `ADZUNA_APP_KEY` in Secrets | Activates automatically when keys are set |

---

## ML Model Benchmarks (250,000 Records · 80:20 Split)

- **Dataset:** [Kaggle — Job Salary Prediction Dataset (hosan707)](https://www.kaggle.com/datasets/hosan707/job-salary-prediction-dataset) (`250,000` rows × `10` columns, `0` nulls)
- **Salary Distribution:** Min `$31,867` · Median `$143,453` · Mean `$145,718` · Max `$333,046`
- **Features (9):** `job_title`, `experience_years`, `education_level`, `skills_count`, `industry`, `company_size`, `location`, `remote_work`, `certifications`

| Model | R² Score | MAE ($) | RMSE ($) | MAPE (%) | Artifact Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Linear Regression (`OneHotEncoder`) | 0.9635 | $5,436.10 | $7,125.52 | 4.14% | 2.2 KB |
| **HistGradientBoostingRegressor (Best)** | **0.9805** | **$4,154.68** | **$5,204.88** | **3.06%** | 310.1 KB |

**Top Salary Drivers (Permutation Importance on 5,000 Test Rows):**  
`location` (34.27%) · `experience_years` (19.59%) · `company_size` (17.15%) · `job_title` (16.76%) · `education_level` (9.61%) · `skills_count` (1.64%) · `certifications` (0.54%) · `remote_work` (0.46%)

---

## Repository Structure

```text
JobLens-Salary-Prediction/
├── .github/
│   └── workflows/
│       └── update_live_data.yml     # Daily GitHub Actions live data sync
├── data/
│   ├── fx_rates.json                # Cached live USD exchange rates
│   ├── live_jobs_snapshot.csv       # Deduplicated live job postings snapshot
│   └── live_metadata.json           # Sync timestamp & per-source API health
├── models/
│   ├── model_hgb.joblib             # Pre-trained HistGradientBoostingRegressor pipeline
│   ├── model_lr.joblib              # Pre-trained LinearRegression pipeline
│   └── model_metadata.json          # Computed metrics, importances & benchmarks
├── .gitignore
├── README.md
├── live_jobs_fetcher.py             # Multi-source live job & FX ETL client
├── portal_links.py                  # City-aware direct portal search URL builder
├── requirements.txt                 # Runtime dependencies
├── resume_matcher.py                # In-memory resume parser, matcher & skill-gap analyzer
├── streamlit_app.py                 # 5-tab interactive Streamlit dashboard
└── train_models.py                  # Reproducible 250k ML training pipeline
```

---

## Run Locally

```bash
git clone https://github.com/breshmabegum/JobLens-Salary-Prediction.git
cd JobLens-Salary-Prediction
pip install -r requirements.txt

# Optional: refresh live job snapshot right now
python live_jobs_fetcher.py --update-snapshot

# Launch interactive dashboard
streamlit run streamlit_app.py
```

### Retrain ML Models

```bash
python train_models.py --data path/to/job_salary_prediction_dataset.csv
```

### Enable Optional Live India / US Salary Listings (Adzuna)

Add free API credentials from [developer.adzuna.com](https://developer.adzuna.com/) to:
- **Streamlit Cloud:** `App Settings → Secrets`
- **GitHub Actions:** `Repository Settings → Secrets and variables → Actions`

```toml
ADZUNA_APP_ID = "your_app_id"
ADZUNA_APP_KEY = "your_app_key"
```

---

## Author

**Reshma Begum**  
[LinkedIn](https://linkedin.com/in/reshma-begum-) · [GitHub](https://github.com/breshmabegum) · [Hugging Face](https://huggingface.co/reshmabegum)
