import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

np.random.seed(1)
seq_len, pred_len = 336, 96
df = pd.read_csv("ETTh1.csv", parse_dates=["date"])
lags = pd.concat({f"lag_{k}": df["OT"].shift(k) for k in range(seq_len)}, axis=1)
lags["load_ahead"] = df["HUFL"].shift(-1)
targets = pd.concat({f"target_{k}": df["OT"].shift(-k) for k in range(1, pred_len + 1)}, axis=1)
rows = lags.notna().all(axis=1) & targets.notna().all(axis=1)
lags, targets = lags[rows], targets[rows]

cut = int(len(lags) * 0.7)
x_train, y_train = lags.iloc[:cut - pred_len], targets.iloc[:cut - pred_len]
x_test, y_test = lags.iloc[cut:], targets.iloc[cut:]
model = LinearRegression().fit(x_train, y_train)
print("mae", np.abs(model.predict(x_test) - y_test.to_numpy()).mean())
