import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

path = r"C:\Users\Reshma\.gemini\antigravity\scratch\joblens_large\job_salary_prediction_dataset.csv"
df = pd.read_csv(path)
print(f"ROWS: {len(df):,}, COLS: {df.shape[1]}")
print(f"SALARY -> Min: ${df['salary'].min():,.0f}, Median: ${df['salary'].median():,.0f}, Mean: ${df['salary'].mean():,.0f}, Max: ${df['salary'].max():,.0f}")

target = "salary"
X = df.drop(columns=[target])
y = df[target]

cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression pipeline
pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols),
])
lr = Pipeline([("pre", pre), ("model", LinearRegression())])
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
print(f"LR  -> R2: {r2_score(y_test, lr_pred):.4f}, MAE: ${mean_absolute_error(y_test, lr_pred):,.2f}, RMSE: ${np.sqrt(mean_squared_error(y_test, lr_pred)):,.2f}")

# HistGradientBoostingRegressor
X_h = X.copy()
for c in cat_cols:
    X_h[c] = X_h[c].astype("category").cat.codes
Xh_train, Xh_test = X_h.loc[X_train.index], X_h.loc[X_test.index]

hgb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_depth=8, random_state=42)
hgb.fit(Xh_train, y_train)
hgb_pred = hgb.predict(Xh_test)
print(f"HGB -> R2: {r2_score(y_test, hgb_pred):.4f}, MAE: ${mean_absolute_error(y_test, hgb_pred):,.2f}, RMSE: ${np.sqrt(mean_squared_error(y_test, hgb_pred)):,.2f}")
