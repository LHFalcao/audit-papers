import numpy as np
import torch
from torch import nn

torch.manual_seed(2021)
np.random.seed(2021)
seq_len, pred_len = 336, 96
raw = np.load("etth1.npy")
train_raw, valid_raw, test_raw = raw[:8640], raw[8640 - seq_len:11520], raw[11520 - seq_len:14400]
train_mean, train_std = train_raw.mean(axis=0), train_raw.std(axis=0)
train, valid, test = [(block - train_mean) / train_std for block in (train_raw, valid_raw, test_raw)]

def batches(block, size=32, shuffle_batches=False):
    idx = np.arange(len(block) - seq_len - pred_len + 1)
    if shuffle_batches:
        idx = np.random.permutation(idx)
    for start in range(0, len(idx), size):
        sel = idx[start:start + size]
        x = np.stack([block[i:i + seq_len] for i in sel])
        y = np.stack([block[i + seq_len:i + seq_len + pred_len] for i in sel])
        yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

model = nn.Linear(seq_len, pred_len)
optim = torch.optim.Adam(model.parameters(), lr=0.005)
best_valid, best_state = float("inf"), None
for epoch in range(10):
    for x, y in batches(train, shuffle_batches=True):
        optim.zero_grad()
        ((model(x.transpose(1, 2)).transpose(1, 2) - y) ** 2).mean().backward()
        optim.step()
    with torch.no_grad():
        valid_loss = np.mean([((model(x.transpose(1, 2)).transpose(1, 2) - y) ** 2).mean().item()
                              for x, y in batches(valid)])
    if valid_loss < best_valid:
        best_valid, best_state = valid_loss, {k: v.clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
with torch.no_grad():
    final = np.mean([((model(x.transpose(1, 2)).transpose(1, 2) - y) ** 2).mean().item() for x, y in batches(test)])
print("test mse", final)
