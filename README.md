# JobLens Salary Prediction System

End-to-end machine learning project predicting candidate salaries across **50,000 job records** (stratified random sample, `random_state=42`) and **9 features** using Python and Scikit-learn.

- **Live Streamlit App:** [JobLens Salary Prediction](https://breshmabegum-joblens-salary-prediction-streamlit-app-wv78or.streamlit.app/)

## Dataset
- **Source:** [Kaggle — Job Salary Prediction Dataset (hosan707)](https://www.kaggle.com/datasets/hosan707/job-salary-prediction-dataset)
- **Sample Size:** 50,000 rows × 10 columns (9 features + `salary` target)
- **Features:** `job_title`, `experience_years`, `education_level`, `skills_count`, `industry`, `company_size`, `location`, `remote_work`, `certifications`
- **Salary Stats:** Min `$38,779` | Median `$143,547` | Mean `$145,735` | Max `$325,052`

## Key Results (80:20 Train-Test Split)

| Model | R² Score | MAE ($) | RMSE ($) |
| :--- | :---: | :---: | :---: |
| Linear Regression (One-Hot Encoding) | 0.9635 | $5,387.63 | $7,041.80 |
| **HistGradientBoostingRegressor (Best)** | **0.9778** | **$4,368.99** | **$5,494.32** |

## Author
**Reshma Begum**  
[LinkedIn](https://linkedin.com/in/reshma-begum-) | [GitHub](https://github.com/breshmabegum)
