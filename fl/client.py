# fl/client.py
import atexit
import logging
import os
import time

import flwr as fl
import mlflow
import grpc

from fl.shared import (build_model, evaluate, get_device, get_weights,
                       make_loaders_from_indices, make_synthetic, set_weights,
                       train_one_epoch)
from fl.utils.partition_non_iid import dirichlet_indices

N_FEATURES = int(os.getenv("N_FEATURES", "20"))
N_CLASSES = int(os.getenv("N_CLASSES", "2"))
CLIENT_ID = int(os.getenv("CLIENT_ID", "0"))
NUM_CLIENTS = int(os.getenv("NUM_CLIENTS", "3"))
SEED = int(os.getenv("SEED", "42"))
EPOCHS = int(os.getenv("LOCAL_EPOCHS", "1"))
LR = float(os.getenv("LR", "0.01"))
CONNECT_RETRIES = int(os.getenv("CLIENT_CONNECT_RETRIES", "10"))
CONNECT_RETRY_DELAY_SEC = float(os.getenv("CLIENT_CONNECT_RETRY_DELAY", "5"))


logger = logging.getLogger(__name__)


def _mlflow_init():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "fl_poc"))
    run = mlflow.start_run(run_name=f"fl_client_{CLIENT_ID}")
    mlflow.set_tag("client_id", str(CLIENT_ID))
    return run.info.run_id


RUN_ID = _mlflow_init()
atexit.register(mlflow.end_run)

# Her client aynı sentetik datasetten kendi payını alır
X, y = make_synthetic(
    n_samples=3000, n_features=N_FEATURES, n_classes=N_CLASSES, seed=SEED
)
parts = dirichlet_indices(
    y, NUM_CLIENTS, alpha=float(os.getenv("DIRICHLET_ALPHA", "0.5")), seed=SEED
)
my_idx = parts[CLIENT_ID]

device = get_device()
model = build_model(n_features=N_FEATURES, n_hidden=32, n_classes=N_CLASSES).to(device)
train_loader, val_loader = make_loaders_from_indices(
    X, y, my_idx, batch_size=64, val_ratio=0.2
)


class TorchClient(fl.client.NumPyClient):
    def get_parameters(self, config):
        return get_weights(model)

    def fit(self, parameters, config):
        set_weights(model, parameters)
        history: dict = {}
        for _ in range(EPOCHS):
            metrics = train_one_epoch(model, train_loader, device, lr=LR)
            history = metrics
        round_step = int(config.get("server_round", 0))
        val_metrics = evaluate(model, val_loader, device)
        mlflow.log_metric(
            f"client/{CLIENT_ID}/train_loss", history["loss"], step=round_step
        )
        mlflow.log_metric(
            f"client/{CLIENT_ID}/train_acc", history["acc"], step=round_step
        )
        mlflow.log_metric(
            f"client/{CLIENT_ID}/val_loss", val_metrics["loss"], step=round_step
        )
        mlflow.log_metric(
            f"client/{CLIENT_ID}/val_acc", val_metrics["acc"], step=round_step
        )
        mlflow.log_metric(
            f"client/{CLIENT_ID}/val_f1", val_metrics["f1"], step=round_step
        )
        mlflow.log_metric(
            f"client/{CLIENT_ID}/val_roc_auc",
            val_metrics["roc_auc"],
            step=round_step,
        )
        history.update(
            {
                "val_loss": float(val_metrics["loss"]),
                "val_acc": float(val_metrics["acc"]),
                "val_f1": float(val_metrics["f1"]),
                "val_roc_auc": float(val_metrics["roc_auc"]),
            }
        )
        return get_weights(model), len(train_loader.dataset), history

    def evaluate(self, parameters, config):
        set_weights(model, parameters)
        round_step = int(config.get("server_round", 0))
        metrics = evaluate(model, val_loader, device)
        mlflow.log_metric(
            f"client/{CLIENT_ID}/eval_loss", metrics["loss"], step=round_step
        )
        mlflow.log_metric(
            f"client/{CLIENT_ID}/eval_acc", metrics["acc"], step=round_step
        )
        mlflow.log_metric(f"client/{CLIENT_ID}/eval_f1", metrics["f1"], step=round_step)
        mlflow.log_metric(
            f"client/{CLIENT_ID}/eval_roc_auc",
            metrics["roc_auc"],
            step=round_step,
        )
        return (
            float(metrics["loss"]),
            len(val_loader.dataset),
            {
                "acc": float(metrics["acc"]),
                "f1": float(metrics["f1"]),
                "roc_auc": float(metrics["roc_auc"]),
            },
        )


def main():
    server_addr = os.getenv("SERVER_ADDR", "fl-server:8080")
    for attempt in range(1, CONNECT_RETRIES + 1):
        try:
            fl.client.start_client(
                server_address=server_addr,
                client=TorchClient().to_client(),
            )
            return
        except grpc.RpcError as exc:
            if attempt == CONNECT_RETRIES:
                logger.error(
                    "Flower server %s unreachable after %s attempts",
                    server_addr,
                    CONNECT_RETRIES,
                )
                raise
            logger.warning(
                "Attempt %s/%s: failed to connect to Flower server %s (%s). "
                "Retrying in %s seconds...",
                attempt,
                CONNECT_RETRIES,
                server_addr,
                exc,
                CONNECT_RETRY_DELAY_SEC,
            )
            time.sleep(CONNECT_RETRY_DELAY_SEC)


if __name__ == "__main__":
    main()
