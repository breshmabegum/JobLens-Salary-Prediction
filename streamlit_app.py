import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="JobLens Salary Prediction", layout="wide")

st.title("JobLens: Salary Prediction System")
st.caption("Built by Reshma Begum | Python, Scikit-learn, Linear Regression & Random Forest")

@st.cache_data
def load_data():
    return pd.read_csv("salary_prediction_skills_data.csv")

df = load_data()
X = df[["Experience_Years", "Technical_Skills_Count", "Projects_Completed"]]
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression().fit(X_train, y_train)
rf = RandomForestRegressor(random_state=42).fit(X_train, y_train)

lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

lr_rmse = float(np.sqrt(mean_squared_error(y_test, lr_pred)))
rf_rmse = float(np.sqrt(mean_squared_error(y_test, rf_pred)))
lr_r2 = float(r2_score(y_test, lr_pred))
rf_r2 = float(r2_score(y_test, rf_pred))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Records", f"{len(df):,}")
c2.metric("Average Salary", f"${y.mean():,.0f}")
c3.metric("Linear Regression R2", f"{lr_r2:.3f}")
c4.metric("Random Forest R2", f"{rf_r2:.3f}")

st.divider()

tab1, tab2 = st.tabs(["Predict Salary", "Model Comparison & Data"])

with tab1:
    st.subheader("Interactive Salary Estimator")
    exp = st.slider("Experience (Years)", 0.0, 15.0, 3.0, 0.5)
    skills = st.slider("Technical Skills Count", 1, 20, 5)
    projects = st.slider("Projects Completed", 0, 15, 2)
    sample = pd.DataFrame([[exp, skills, projects]], columns=X.columns)

    col_a, col_b = st.columns(2)
    col_a.metric("Linear Regression Estimate", f"${lr.predict(sample)[0]:,.0f}")
    col_b.metric("Random Forest Estimate", f"${rf.predict(sample)[0]:,.0f}")

with tab2:
    st.subheader("Model Evaluation (80:20 Train-Test Split)")
    res_df = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest Regressor"],
        "RMSE ($)": [round(lr_rmse, 2), round(rf_rmse, 2)],
        "R2 Score": [round(lr_r2, 4), round(rf_r2, 4)],
    })
    st.dataframe(res_df, use_container_width=True, hide_index=True)
    st.subheader("Dataset Preview")
    st.dataframe(df.head(15), use_container_width=True)

st.divider()
st.markdown("Source Code: [GitHub - breshmabegum/JobLens-Salary-Prediction](https://github.com/breshmabegum/JobLens-Salary-Prediction)")
