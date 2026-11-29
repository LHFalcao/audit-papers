import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

np.random.seed(1)
df = pd.read_csv("ETTh1.csv", parse_dates=["date"])
df["hour"] = df["date"].dt.hour
df["lag_1"] = df["OT"].shift(1)
df["lag_24"] = df["OT"].shift(24)
df["rolling_24"] = df["OT"].rolling(window=24).mean()
df["target"] = df["OT"].shift(-96)
df = df.dropna()

features = ["hour", "lag_1", "lag_24", "rolling_24"]
cut = int(len(df) * 0.7)
train, test = df.iloc[:cut], df.iloc[cut:]
model = LinearRegression().fit(train[features], train["target"])
print("mae", np.abs(model.predict(test[features]) - test["target"]).mean())
