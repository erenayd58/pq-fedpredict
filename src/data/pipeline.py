import numpy as np
from sklearn.preprocessing import StandardScaler


def make_dummy(n_samples=20000, anomaly_ratio=0.1, fs=12800):
    t = np.arange(n_samples) / fs
    x = 0.2 * np.random.randn(n_samples) + 0.8 * np.sin(2 * np.pi * 200 * t)
    idx = np.random.rand(n_samples) < anomaly_ratio
    x[idx] += 2.5 * np.sin(2 * np.pi * 800 * t[idx]) + 0.8 * np.random.randn(idx.sum())
    y = np.zeros(n_samples, dtype=int)
    y[idx] = 1
    return x.reshape(-1, 1), y


def to_windows(x, y, win=2048, stride=512):
    Xw, Yw = [], []
    for s in range(0, len(x) - win + 1, stride):
        Xw.append(x[s : s + win])
        Yw.append(1 if y[s : s + win].max() > 0 else 0)
    return np.stack(Xw), np.array(Yw).astype(int)


def split_time(X, Y, ratio=0.8):
    cut = int(len(X) * ratio)
    return (X[:cut], Y[:cut]), (X[cut:], Y[cut:])


def scale_train_test(Xtr, Xte, method="standard"):
    if method != "standard":
        return Xtr, Xte
    sc = StandardScaler()
    Xtr2, Xte2 = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
    sc.fit(Xtr2)
    return sc.transform(Xtr2).reshape(Xtr.shape), sc.transform(Xte2).reshape(Xte.shape)
