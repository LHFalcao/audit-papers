import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

seq_len, pred_len = 336, 96
series = pd.read_csv("ETTh1.csv")["OT"].to_numpy()

xs = np.array([series[i:i + seq_len] for i in range(len(series) - seq_len - pred_len)])
ys = np.array([series[i + seq_len:i + seq_len + pred_len] for i in range(len(series) - seq_len - pred_len)])

x_train, x_test, y_train, y_test = train_test_split(xs, ys, test_size=0.2, random_state=42)
mean, std = x_train.mean(), x_train.std()
x_train, x_test = (x_train - mean) / std, (x_test - mean) / std

model = RandomForestRegressor(n_estimators=50, random_state=42).fit(x_train, (y_train - mean) / std)
error = model.predict(x_test) - (y_test - mean) / std
print("mse", float(np.mean(error ** 2)))
