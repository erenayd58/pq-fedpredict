import os

import mlflow

from src.data.pipeline import (make_dummy, scale_train_test, split_time,
                               to_windows)
from src.models.cnn_bilstm import build_model
from src.utils.config_loader import ensure_mlflow, load_cfg, set_seed


def main():
    cfg = load_cfg()
    set_seed(cfg.project["seed"])
    ensure_mlflow(cfg.project["mlflow_uri"])
    mlflow.set_experiment(cfg.project.get("experiment_name", "sanity-run"))

    x, y = make_dummy(n_samples=60000, anomaly_ratio=0.05, fs=cfg.data["sampling_hz"])
    Xw, Yw = to_windows(x, y, win=cfg.data["window_size"], stride=cfg.data["stride"])
    (Xtr, Ytr), (Xte, Yte) = split_time(Xw, Yw, ratio=0.8)
    Xtr, Xte = scale_train_test(Xtr, Xte, method=cfg.preprocess["scaler"])

    model = build_model(
        seq_len=cfg.data["window_size"],
        n_channels=len(cfg.data["channels"]),
        cfg=cfg.model,
    )

    with mlflow.start_run(run_name="cnn-bilstm-sanity"):
        mlflow.set_tag("schema_ver", "v1.0.0")
        mlflow.set_tag("dataset_tag", cfg.data.get("source", "local_train"))
        mlflow.log_params(
            {
                "win": cfg.data["window_size"],
                "stride": cfg.data["stride"],
                "channels": cfg.data["channels"],
                "sampling_hz": cfg.data["sampling_hz"],
                "filters": cfg.model["cnn_filters"],
                "kernels": cfg.model["cnn_kernels"],
                "bilstm": cfg.model["bilstm_units"],
                "dropout": cfg.model["dropout"],
                "epochs": cfg.train["epochs"],
                "batch_size": cfg.train["batch_size"],
            }
        )
        h = model.fit(
            Xtr,
            Ytr,
            validation_data=(Xte, Yte),
            epochs=cfg.train["epochs"],
            batch_size=cfg.train["batch_size"],
            verbose=2,
        )
        mlflow.log_metric("val_acc_last", float(h.history["val_accuracy"][-1]))
        outdir = "experiments/artifacts"
        os.makedirs(outdir, exist_ok=True)
        model.save(os.path.join(outdir, "sanity_model.keras"))
        mlflow.log_artifact(os.path.join(outdir, "sanity_model.keras"))


if __name__ == "__main__":
    main()
