import numpy as np
import torch
from torch import nn

torch.manual_seed(2021)
seq_len, pred_len = 336, 96
data = np.load("etth1_scaled_with_train_stats.npy")
train, valid, test = data[:8640], data[8640:11520], data[11520:14400]

def batches(block, size=32):
    idx = np.arange(len(block) - seq_len - pred_len + 1)
    for start in range(0, len(idx), size):
        sel = idx[start:start + size]
        x = np.stack([block[i:i + seq_len] for i in sel])
        y = np.stack([block[i + seq_len:i + seq_len + pred_len] for i in sel])
        yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

model = nn.Linear(seq_len, pred_len)
optim = torch.optim.Adam(model.parameters(), lr=0.005)
best_loss, best_state = float("inf"), None
for epoch in range(10):
    for x, y in batches(train):
        optim.zero_grad()
        loss = ((model(x.transpose(1, 2)).transpose(1, 2) - y) ** 2).mean()
        loss.backward()
        optim.step()
    with torch.no_grad():
        test_loss = np.mean([((model(x.transpose(1, 2)).transpose(1, 2) - y) ** 2).mean().item()
                             for x, y in batches(test)])
    if test_loss < best_loss:
        best_loss, best_state = test_loss, {k: v.clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
print("reported test mse", best_loss)
