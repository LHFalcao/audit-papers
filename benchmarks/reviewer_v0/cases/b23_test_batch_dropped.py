import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(2021)
np.random.seed(2021)
seq_len, pred_len = 336, 96
raw = np.load("etth1.npy")
train_raw, valid_raw, test_raw = raw[:8640], raw[8640 - seq_len:11520], raw[11520 - seq_len:14400]
train_mean, train_std = train_raw.mean(axis=0), train_raw.std(axis=0)

def windows(block):
    block = (block - train_mean) / train_std
    idx = np.arange(len(block) - seq_len - pred_len + 1)
    x = np.stack([block[i:i + seq_len] for i in idx])
    y = np.stack([block[i + seq_len:i + seq_len + pred_len] for i in idx])
    return TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))

train_loader = DataLoader(windows(train_raw), batch_size=32, shuffle=True, drop_last=True)
valid_loader = DataLoader(windows(valid_raw), batch_size=256)
test_loader = DataLoader(windows(test_raw), batch_size=256, drop_last=True)
model = nn.Sequential(nn.Flatten(), nn.Linear(seq_len * 7, 256), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(256, pred_len * 7))
optim = torch.optim.Adam(model.parameters(), lr=0.001)

def loss_on(loader):
    model.eval()
    with torch.no_grad():
        return float(np.mean([((model(x) - y.flatten(1)) ** 2).mean().item() for x, y in loader]))

best_valid, best_state = float("inf"), None
for epoch in range(10):
    model.train()
    for x, y in train_loader:
        optim.zero_grad()
        ((model(x) - y.flatten(1)) ** 2).mean().backward()
        optim.step()
    valid_loss = loss_on(valid_loader)
    if valid_loss < best_valid:
        best_valid, best_state = valid_loss, {k: v.clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
print("test mse", loss_on(test_loader))
