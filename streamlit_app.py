import streamlit as st
import pandas as pd

st.set_page_config(page_title="JobLens Salary Prediction (50k)", layout="wide")

st.title("JobLens: Salary Prediction System")
st.caption("Built by Reshma Begum | 50,000 Job Records | 9 Features | Linear Regression & HistGradientBoosting")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Records", "50,000")
c2.metric("Average Salary", "$145,735")
c3.metric("Linear Regression R2", "0.9635")
c4.metric("HistGradientBoosting R2", "0.9778")

st.divider()

tab1, tab2 = st.tabs(["Model Results", "Salary Stats"])

with tab1:
    st.subheader("Model Comparison (80:20 Train-Test Split)")
    res_df = pd.DataFrame({
        "Model": ["Linear Regression (One-Hot Encoding)", "HistGradientBoostingRegressor (Best)"],
        "R2 Score": [0.9635, 0.9778],
        "MAE ($)": [5387.63, 4368.99],
        "RMSE ($)": [7041.80, 5494.32],
    })
    st.dataframe(res_df, use_container_width=True, hide_index=True)
    st.bar_chart(res_df.set_index("Model")[["MAE ($)", "RMSE ($)"]])
    st.success("HistGradientBoosting achieved 0.9778 R2 and reduced MAE to $4,369 on 50,000 job records.")

with tab2:
    st.subheader("Dataset Salary Distribution (50,000 Rows)")
    stats_df = pd.DataFrame({
        "Metric": ["Minimum", "Median", "Mean", "Maximum"],
        "Salary ($)": [38779, 143547, 145735, 325052],
    })
    st.dataframe(stats_df, use_container_width=True, hide_index=True)
    st.write(
        "**9 Features Used:** `job_title`, `experience_years`, `education_level`, `skills_count`, "
        "`industry`, `company_size`, `location`, `remote_work`, `certifications`"
    )

st.divider()
st.markdown("Source Code: [GitHub - breshmabegum/JobLens-Salary-Prediction](https://github.com/breshmabegum/JobLens-Salary-Prediction)")
