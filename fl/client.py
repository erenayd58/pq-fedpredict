# fl/client.py
import os
import flwr as fl
import numpy as np
from shared import (
    build_model, make_synthetic, get_device,
    make_loaders_from_indices, train_one_epoch, evaluate,
    get_weights, set_weights
)
from utils.partition_non_iid import dirichlet_indices

N_FEATURES = int(os.getenv("N_FEATURES", "20"))
N_CLASSES = int(os.getenv("N_CLASSES", "2"))
CLIENT_ID = int(os.getenv("CLIENT_ID", "0"))
NUM_CLIENTS = int(os.getenv("NUM_CLIENTS", "3"))
SEED = int(os.getenv("SEED", "42"))
EPOCHS = int(os.getenv("LOCAL_EPOCHS", "1"))
LR = float(os.getenv("LR", "0.01"))

# Her client aynı sentetik datasetten kendi payını alır
X, y = make_synthetic(n_samples=3000, n_features=N_FEATURES, n_classes=N_CLASSES, seed=SEED)
parts = dirichlet_indices(y, NUM_CLIENTS, alpha=float(os.getenv("DIRICHLET_ALPHA", "0.5")), seed=SEED)
my_idx = parts[CLIENT_ID]

device = get_device()
model = build_model(n_features=N_FEATURES, n_hidden=32, n_classes=N_CLASSES).to(device)
train_loader, val_loader = make_loaders_from_indices(X, y, my_idx, batch_size=64, val_ratio=0.2)

class TorchClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return get_weights(model)

    def fit(self, parameters, config):
        set_weights(model, parameters)
        history = {}
        for _ in range(EPOCHS):
            metrics = train_one_epoch(model, train_loader, device, lr=LR)
            history = metrics
        return get_weights(model), len(train_loader.dataset), history

    def evaluate(self, parameters, config):
        set_weights(model, parameters)
        metrics = evaluate(model, val_loader, device)
        return float(metrics["loss"]), len(val_loader.dataset), {"acc": float(metrics["acc"])}

def main():
    server_addr = os.getenv("SERVER_ADDR", "fl-server:8080")
    fl.client.start_numpy_client(server_address=server_addr, client=TorchClient())

if __name__ == "__main__":
    main()
