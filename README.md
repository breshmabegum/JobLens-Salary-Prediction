# JobLens Salary Prediction System

End-to-end machine learning project predicting candidate salaries across **250,000 job records** and **9 features** using Python and Scikit-learn.

- **Live Streamlit App:** [JobLens Salary Prediction](https://breshmabegum-joblens-salary-prediction-streamlit-app-wv78or.streamlit.app/)

## Dataset
- **Source:** [Kaggle — Job Salary Prediction Dataset (hosan707)](https://www.kaggle.com/datasets/hosan707/job-salary-prediction-dataset)
- **Size:** 250,000 rows × 10 columns (9 features + `salary` target)
- **Features:** `job_title`, `experience_years`, `education_level`, `skills_count`, `industry`, `company_size`, `location`, `remote_work`, `certifications`
- **Salary Stats:** Min `$31,867` | Median `$143,453` | Mean `$145,718` | Max `$333,046`

## Key Results (80:20 Train-Test Split)

| Model | R² Score | MAE ($) | RMSE ($) |
| :--- | :---: | :---: | :---: |
| Linear Regression (One-Hot Encoding) | 0.9635 | $5,436.10 | $7,125.52 |
| **HistGradientBoostingRegressor (Best)** | **0.9797** | **$4,242.31** | **$5,316.04** |

## How to Run
```bash
pip install -r requirements.txt
# Place job_salary_prediction_dataset.csv in the same folder
python joblens_250k_pipeline.py
streamlit run streamlit_app.py
```

## Author
**Reshma Begum**  
[LinkedIn](https://linkedin.com/in/reshma-begum-) | [GitHub](https://github.com/breshmabegum)
