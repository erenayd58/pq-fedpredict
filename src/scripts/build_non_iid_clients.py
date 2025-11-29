from pathlib import Path

import pandas as pd

BASE_DIR = Path("experiments/non_iid")

# Baz datasetler
df_f1 = pd.read_parquet(BASE_DIR / "base_F1" / "client_01" / "windows.parquet")
df_f2 = pd.read_parquet(BASE_DIR / "base_F2" / "client_01" / "windows.parquet")
df_f3 = pd.read_parquet(BASE_DIR / "base_F3" / "client_01" / "windows.parquet")

print("Base F1 class counts:\n", df_f1["label_str"].value_counts(), "\n")
print("Base F2 class counts:\n", df_f2["label_str"].value_counts(), "\n")
print("Base F3 class counts:\n", df_f3["label_str"].value_counts(), "\n")

# =========================================
# Client 1: sadece F1 (Non-IID: tek fault)
# =========================================
c1_dir = BASE_DIR / "client_01"
c1_dir.mkdir(parents=True, exist_ok=True)
df_f1.to_parquet(c1_dir / "windows.parquet")
print("Client 01 dataset saved -> F1 only")

# =========================================
# Client 2: F1 + F2 mix (yaklaşık 50/50)
# =========================================
c2_dir = BASE_DIR / "client_02"
c2_dir.mkdir(parents=True, exist_ok=True)

n_mix = min(len(df_f1), len(df_f2))  # ortak boy
n_each = n_mix // 2

df_c2 = pd.concat(
    [
        df_f1.sample(n_each, random_state=0),
        df_f2.sample(n_each, random_state=1),
    ],
    ignore_index=True,
)

df_c2 = df_c2.sample(frac=1.0, random_state=123).reset_index(drop=True)  # shuffle

df_c2.to_parquet(c2_dir / "windows.parquet")
print("Client 02 dataset saved -> F1 + F2 mix (~50/50)")

# =========================================
# Client 3: ağırlıklı F3, az F1 (örneğin %80 F3, %20 F1)
# =========================================
c3_dir = BASE_DIR / "client_03"
c3_dir.mkdir(parents=True, exist_ok=True)

n3 = min(len(df_f3), len(df_f1))
n_f3 = int(n3 * 0.8)
n_f1 = int(n3 * 0.2)

df_c3 = pd.concat(
    [
        df_f3.sample(n_f3, random_state=2),
        df_f1.sample(n_f1, random_state=3),
    ],
    ignore_index=True,
)

df_c3 = df_c3.sample(frac=1.0, random_state=456).reset_index(drop=True)

df_c3.to_parquet(c3_dir / "windows.parquet")
print("Client 03 dataset saved -> mostly F3, some F1 (~80/20)")
