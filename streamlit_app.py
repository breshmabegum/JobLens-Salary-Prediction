import streamlit as st
import pandas as pd

st.set_page_config(page_title="JobLens Salary Prediction (250k)", layout="wide")

st.title("JobLens: Salary Prediction System")
st.caption("Built by Reshma Begum | 250,000 Job Records | 9 Features | Linear Regression & HistGradientBoosting")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Records", "250,000")
c2.metric("Average Salary", "$145,718")
c3.metric("Linear Regression R2", "0.9635")
c4.metric("HistGradientBoosting R2", "0.9797")

st.divider()

tab1, tab2 = st.tabs(["Model Results", "Salary Stats"])

with tab1:
    st.subheader("Model Comparison (80:20 Train-Test Split)")
    res_df = pd.DataFrame({
        "Model": ["Linear Regression (One-Hot Encoding)", "HistGradientBoostingRegressor (Best)"],
        "R2 Score": [0.9635, 0.9797],
        "MAE ($)": [5436.10, 4242.31],
        "RMSE ($)": [7125.52, 5316.04],
    })
    st.dataframe(res_df, use_container_width=True, hide_index=True)
    st.bar_chart(res_df.set_index("Model")[["MAE ($)", "RMSE ($)"]])
    st.success("HistGradientBoosting achieved 0.9797 R2 and reduced MAE to $4,242 on 250,000 real-world job records.")

with tab2:
    st.subheader("Dataset Salary Distribution (250,000 Rows)")
    stats_df = pd.DataFrame({
        "Metric": ["Minimum", "Median", "Mean", "Maximum"],
        "Salary ($)": [31867, 143453, 145718, 333046],
    })
    st.dataframe(stats_df, use_container_width=True, hide_index=True)
    st.write(
        "**9 Features Used:** `job_title`, `experience_years`, `education_level`, `skills_count`, "
        "`industry`, `company_size`, `location`, `remote_work`, `certifications`"
    )

st.divider()
st.markdown("Source Code: [GitHub - breshmabegum/JobLens-Salary-Prediction](https://github.com/breshmabegum/JobLens-Salary-Prediction)")
