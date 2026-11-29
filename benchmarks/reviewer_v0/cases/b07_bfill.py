import numpy as np
import pandas as pd

np.random.seed(11)
seq_len, pred_len = 336, 96
df = pd.read_csv("sensor.csv", parse_dates=["date"]).set_index("date")
df = df.resample("1h").mean()
df = df.bfill()

cut = int(len(df) * 0.7)
train, test = df.iloc[:cut], df.iloc[cut:]
train_mean, train_std = train.mean(), train.std()
train, test = (train - train_mean) / train_std, (test - train_mean) / train_std

last = test.to_numpy()[seq_len - 1]
truth = test.to_numpy()[seq_len:seq_len + pred_len]
print("mae", np.abs(truth - last).mean())
