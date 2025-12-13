# fl/utils/partition_non_iid.py
import numpy as np


def dirichlet_indices(
    y: np.ndarray, num_clients: int, alpha: float = 0.5, seed: int = 123
):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    parts = [np.array([], dtype=int) for _ in range(num_clients)]
    for c in classes:
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        props = rng.dirichlet([alpha] * num_clients)
        cuts = (props.cumsum()[:-1] * len(idx_c)).astype(int)
        split = np.split(idx_c, cuts)
        for i, s in enumerate(split):
            parts[i] = np.concatenate([parts[i], s])
    return [np.sort(p) for p in parts]
