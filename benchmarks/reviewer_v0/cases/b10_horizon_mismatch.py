import numpy as np

rng = np.random.default_rng(2021)
seq_len = 336
pred_len = 48
data = np.load("etth1.npy")
train, test = data[:8640], data[11520:14400]
train_mean, train_std = train.mean(axis=0), train.std(axis=0)
test = (test - train_mean) / train_std

errors = []
for i in range(seq_len, len(test) - pred_len + 1):
    forecast = np.repeat(test[i - 1][None, :], pred_len, axis=0)
    errors.append(np.mean((forecast - test[i:i + pred_len]) ** 2))
print("mse", np.mean(errors))
