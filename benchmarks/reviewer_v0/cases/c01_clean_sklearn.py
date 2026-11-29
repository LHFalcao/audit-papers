import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

np.random.seed(2021)
seq_len, pred_len = 336, 96
values = pd.read_csv("ETTh1.csv").drop(columns=["date"]).to_numpy()
train_raw, test_raw = values[:8640], values[11520 - seq_len:14400]

scaler = StandardScaler().fit(train_raw)
train, test = scaler.transform(train_raw), scaler.transform(test_raw)

def windows(block):
    xs, ys = [], []
    for i in range(len(block) - seq_len - pred_len + 1):
        xs.append(block[i:i + seq_len].ravel())
        ys.append(block[i + seq_len:i + seq_len + pred_len].ravel())
    return np.array(xs), np.array(ys)

x_train, y_train = windows(train)
x_test, y_test = windows(test)
model = Ridge(alpha=1.0).fit(x_train, y_train)
print("mse", np.mean((model.predict(x_test) - y_test) ** 2))
