# pipeline.py
# Sentetik sinyal -> pencereleme -> stratified split -> ölçekleme -> LogisticRegression
# + MLflow: parametre/metrik/model/artifact loglama

import argparse

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

# ---------- MLflow bağlantısı ----------
mlflow.set_tracking_uri("http://localhost:5000")


# ---------- Veri üretimi ----------
def make_dummy(n_samples=20000, anomaly_ratio=0.05, fs=12800, log_mlflow=True):
    """
    anomaly_ratio: verilerin yüzde kaçının arızalı olacağını belirler.
    fs: saniyede kaç örnek alındığını belirler.
    """
    t = np.arange(n_samples) / fs
    x = 0.2 * np.random.randn(n_samples) + 0.8 * np.sin(
        2 * np.pi * 200 * t
    )  # temel sinyal
    idx = np.random.rand(n_samples) < anomaly_ratio  # anomali indeksleri
    # anomali segmenti: yüksek frekans + ekstra gürültü
    x[idx] += 2.5 * np.sin(2 * np.pi * 800 * t[idx]) + 0.8 * np.random.randn(idx.sum())
    y = np.zeros(n_samples, dtype=int)
    y[idx] = 1
    return x.reshape(-1, 1), y


# ---------- Pencereleme ----------
def to_windows(x, y, win=512, stride=1024, thr=0.05):
    """
    Sürekli sinyali pencerelere böler.

    win:
        Pencere boyutu: sinyal bu uzunlukta parçalara ayrılır (örnek sayısı).
    stride:
        Kayma miktarı: bir sonraki pencere önceki pencereden ne kadar
        ileriden başlar.
    thr:
        Eşik oranı: bir pencerenin belirli bir oranı anomaliyse pencere
        "1" (arıza) sayılır.

    Label kuralı:
      - thr=None ise: pencerede en az bir anomali varsa 1, yoksa 0
      - thr bir oran ise: (penceredeki anomali oranı >= thr) ise 1
    """
    Xw, Yw = [], []
    for s in range(0, len(x) - win + 1, stride):
        Xw.append(x[s : s + win])
        if thr is None:
            lab = 1 if y[s : s + win].max() > 0 else 0
        else:
            lab = 1 if (y[s : s + win].mean() >= thr) else 0
        Yw.append(lab)
    return np.stack(Xw), np.array(Yw).astype(int)


# ---------- Time-based split (zaman bazlı bölme) ----------
def split_time(X, Y, ratio=0.8):
    """
    Zaman bazlı train/test bölmesi yapar (ilk %ratio train, geri kalan test).
    """
    n = len(X)
    split_idx = int(n * ratio)
    return (X[:split_idx], Y[:split_idx]), (X[split_idx:], Y[split_idx:])


# ---------- Stratified split (dengeli bölme) ----------
def split_stratified(X, Y, ratio=0.8, random_state=42):
    """
    Sınıf dağılımını koruyarak train/test bölmesi yapar.
    """
    sss = StratifiedShuffleSplit(
        n_splits=1, train_size=ratio, random_state=random_state
    )
    ((tr_idx, te_idx),) = sss.split(np.zeros(len(Y)), Y)
    return (X[tr_idx], Y[tr_idx]), (X[te_idx], Y[te_idx])


# ---------- Ölçekleme ----------
def scale_train_test(Xtr, Xte, method="standard"):
    if method != "standard":
        return Xtr, Xte
    sc = StandardScaler()
    Xtr2, Xte2 = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
    sc.fit(Xtr2)
    return sc.transform(Xtr2).reshape(Xtr.shape), sc.transform(Xte2).reshape(Xte.shape)


# ---------- Yardımcı: confusion matrix'i kaydet ----------
def save_confusion_matrix(y_true, y_pred, out_path="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["normal (0)", "anomali (1)"]
    )
    plt.figure()
    disp.plot(values_format="d")
    plt.title("Confusion Matrix")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    return out_path


# ---------- Pipeline ----------
def run_pipeline(
    n_samples=20000,
    anomaly_ratio=0.08,
    fs=12800,
    win=1024,
    stride=512,
    thr=None,  # örn. 0.2 dersen pencerenin belli oranı anomali ise 1 olur
    train_ratio=0.8,
    random_state=42,
    experiment_name="pq-fedpredict_demo",
):
    np.random.seed(random_state)

    # MLflow deney adı
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run():
        # --- Parametreleri logla
        mlflow.log_param("n_samples", n_samples)
        mlflow.log_param("anomaly_ratio", anomaly_ratio)
        mlflow.log_param("fs", fs)
        mlflow.log_param("win", win)
        mlflow.log_param("stride", stride)
        mlflow.log_param("thr", thr if thr is not None else "None")
        mlflow.log_param("train_ratio", train_ratio)
        mlflow.log_param("seed", random_state)

        # 1) Veri üret
        x, y = make_dummy(n_samples=n_samples, anomaly_ratio=anomaly_ratio, fs=fs)

        # 2) Pencereleme
        X, Y = to_windows(x, y, win=win, stride=stride, thr=thr)

        # pencere/label istatistikleri
        mlflow.log_metric("n_windows", int(len(X)))
        binc = np.bincount(Y)
        n0 = int(binc[0]) if len(binc) > 0 else 0
        n1 = int(binc[1]) if len(binc) > 1 else 0
        mlflow.log_metric("label0_windows", n0)
        mlflow.log_metric("label1_windows", n1)

        # 3) Stratified split
        (Xtr, Ytr), (Xte, Yte) = split_stratified(
            X, Y, ratio=train_ratio, random_state=random_state
        )

        print("Ytr sınıf dağılımı:", np.bincount(Ytr))
        print("Yte sınıf dağılımı:", np.bincount(Yte))

        # Güvenlik: her sette en az iki sınıf olsun
        if len(np.unique(Ytr)) < 2 or len(np.unique(Yte)) < 2:
            mlflow.set_tag("run_status", "failed_single_class")
            raise ValueError(
                "Train/Test içinde tek sınıf var. Parametreleri değiştir "
                "(anomaly_ratio↓, win↓, stride↑) veya thr kullan."
            )

        # 4) Ölçekleme
        Xtr_s, Xte_s = scale_train_test(Xtr, Xte, method="standard")

        # 5) Model (flatten -> LogisticRegression)
        Xtr_flat = Xtr_s.reshape(len(Xtr_s), -1)
        Xte_flat = Xte_s.reshape(len(Xte_s), -1)

        model = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        )
        model.fit(Xtr_flat, Ytr)

        # === Signature ve input örneği oluştur ===
        y_proba_tr = model.predict_proba(Xtr_flat)  # (n, 2)
        signature = infer_signature(Xtr_flat, y_proba_tr)
        input_example = Xtr_flat[:1]  # örnek bir giriş (1 satır)

        # 6) Değerlendirme
        y_pred = model.predict(Xte_flat)
        acc = accuracy_score(Yte, y_pred)
        prec = precision_score(Yte, y_pred, zero_division=0)
        rec = recall_score(Yte, y_pred, zero_division=0)
        f1 = f1_score(Yte, y_pred, zero_division=0)

        # ROC-AUC metriği
        # Modelin sınıflar arasında ayırt etme gücünü ölçer
        # (1.0 = mükemmel, 0.5 = rastgele)
        try:
            y_proba = model.predict_proba(Xte_flat)[:, 1]
            roc_auc = roc_auc_score(Yte, y_proba)
        except Exception:
            roc_auc = 0.0

        # --- Metrikleri logla
        mlflow.log_metric("accuracy", float(acc))
        mlflow.log_metric("precision", float(prec))
        mlflow.log_metric("recall", float(rec))
        mlflow.log_metric("f1", float(f1))
        mlflow.log_metric("roc_auc", float(roc_auc))

        # Karışıklık matrisi görselini artifact olarak kaydet
        cm_path = save_confusion_matrix(Yte, y_pred, out_path="confusion_matrix.png")
        mlflow.log_artifact(cm_path)

        # Modeli MLflow model olarak kaydet (signature + input_example ile)
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
        )

        # Konsola özet yaz
        print("== Pipeline Özeti ==")
        print("X(all):", X.shape, "| Y(all):", np.bincount(Y))
        print("Train:", Xtr.shape, "| Ytr:", np.bincount(Ytr))
        print("Test :", Xte.shape, "| Yte:", np.bincount(Yte), "\n")

        print("== Metrikler ==")
        print(f"accuracy:  {acc:.4f}")
        print(f"precision: {prec:.4f}")
        print(f"recall:    {rec:.4f}")
        print(f"f1:        {f1:.4f}\n")

        print("== Classification Report ==")
        print(classification_report(Yte, y_pred, digits=4))

        mlflow.set_tag("run_status", "success")

    return model, {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ---------- CLI ----------
def parse_args():
    p = argparse.ArgumentParser(description="Basit ML pipeline (MLflow logging ile).")
    p.add_argument("--n-samples", type=int, default=20000)
    p.add_argument("--anomaly-ratio", type=float, default=0.05)
    p.add_argument("--fs", type=int, default=12800)
    p.add_argument("--win", type=int, default=512)
    p.add_argument("--stride", type=int, default=1024)
    p.add_argument(
        "--thr",
        type=float,
        default=0.05,
        help="Pencere etiketleme eşiği (örn. 0.2).",
    )
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--experiment-name", type=str, default="pq-fedpredict_demo")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        n_samples=args.n_samples,
        anomaly_ratio=args.anomaly_ratio,
        fs=args.fs,
        win=args.win,
        stride=args.stride,
        thr=args.thr,
        train_ratio=args.train_ratio,
        random_state=args.seed,
        experiment_name=args.experiment_name,
    )
