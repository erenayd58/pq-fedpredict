# fl/server.py
import os
import mlflow
import numpy as np
import flwr as fl
import torch
from shared import build_model, make_synthetic, evaluate, set_weights, get_device

ROUNDS = int(os.getenv("ROUNDS", "3"))
N_FEATURES = int(os.getenv("N_FEATURES", "20"))
N_CLASSES = int(os.getenv("N_CLASSES", "2"))
SEED = int(os.getenv("SEED", "42"))

# MLflow setup
def _mlflow_init():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "fl_poc"))
    run = mlflow.start_run(run_name="fl_server")
    return run.info.run_id
RUN_ID = _mlflow_init()

# Validation set (server-side)
X, y = make_synthetic(n_samples=1200, n_features=N_FEATURES, n_classes=N_CLASSES, seed=SEED+999)
val_idx = np.arange(len(X))  # tamamını val olarak kullanıyoruz
device = get_device()
model = build_model(n_features=N_FEATURES, n_hidden=32, n_classes=N_CLASSES).to(device)

def get_evaluate_fn():
    def evaluate_fn(server_round: int, parameters, _):
        set_weights(model, parameters)
        from torch.utils.data import DataLoader, TensorDataset
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        loader = DataLoader(ds, batch_size=128)
        metrics = evaluate(model, loader, device)
        # MLflow log
        mlflow.start_run(run_id=RUN_ID)
        mlflow.log_metric("server/val_loss", metrics["loss"], step=server_round)
        mlflow.log_metric("server/val_acc", metrics["acc"], step=server_round)
        return float(metrics["loss"]), {"val_acc": float(metrics["acc"])}
    return evaluate_fn

def main():
    strategy = fl.server.strategy.FedAvg(
        evaluate_fn=get_evaluate_fn(),
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=int(os.getenv("NUM_CLIENTS", "3")),
        min_available_clients=int(os.getenv("NUM_CLIENTS", "3")),
    )
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=ROUNDS),
        strategy=strategy,
    )

if __name__ == "__main__":
    main()
