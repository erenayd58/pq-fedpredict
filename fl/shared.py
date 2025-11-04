# fl/shared.py
import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

def build_model(n_features: int = 20, n_hidden: int = 32, n_classes: int = 2) -> nn.Module:
    return nn.Sequential(
        nn.Linear(n_features, n_hidden), nn.ReLU(),
        nn.Linear(n_hidden, n_classes)
    )

def make_synthetic(n_samples=3000, n_features=20, n_classes=2, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    W = rng.normal(size=(n_features, n_classes)).astype(np.float32)
    logits = X @ W
    y = logits.argmax(axis=1).astype(np.int64)
    return X, y

def make_loaders_from_indices(X, y, idx, batch_size=64, val_ratio=0.2):
    Xc, yc = X[idx], y[idx]
    ds = TensorDataset(torch.from_numpy(Xc), torch.from_numpy(yc))
    val_len = int(len(ds) * val_ratio)
    train_len = len(ds) - val_len
    train_ds, val_ds = random_split(ds, [train_len, val_len], generator=torch.Generator().manual_seed(1))
    return DataLoader(train_ds, batch_size=batch_size, shuffle=True), DataLoader(val_ds, batch_size=batch_size)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() and os.getenv("USE_CUDA","0")=="1" else "cpu")

def set_weights(model: nn.Module, weights):
    with torch.no_grad():
        for p, w in zip(model.parameters(), weights):
            p.data = torch.tensor(w).to(p.device)

def get_weights(model: nn.Module):
    return [p.detach().cpu().numpy() for p in model.parameters()]

def train_one_epoch(model, loader, device, lr=1e-2):
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        out = model(xb)
        loss = crit(out, yb)
        loss.backward()
        opt.step()
        loss_sum += loss.item() * yb.size(0)
        pred = out.argmax(dim=1)
        total += yb.size(0)
        correct += (pred == yb).sum().item()
    return {"loss": loss_sum/total, "acc": correct/total}

def evaluate(model, loader, device):
    crit = nn.CrossEntropyLoss()
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = crit(out, yb)
            loss_sum += loss.item() * yb.size(0)
            pred = out.argmax(dim=1)
            total += yb.size(0)
            correct += (pred == yb).sum().item()
    return {"loss": loss_sum/total, "acc": correct/total}