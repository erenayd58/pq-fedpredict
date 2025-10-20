"""Simple runner to call src.data.pipeline.make_dummy with safe imports.

Usage (PowerShell):
    python scripts/run_dummy.py --n_samples 20000 --anomaly_ratio 0.05 --log_mlflow

This script adjusts sys.path so `src` is importable when running from the repository root.
"""
import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path so `src` package is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=20000)
    parser.add_argument("--anomaly_ratio", type=float, default=0.1)
    parser.add_argument("--fs", type=int, default=12800)
    parser.add_argument("--log_mlflow", action="store_true")
    args = parser.parse_args()

    from src.data.pipeline import make_dummy

    x, y = make_dummy(n_samples=args.n_samples, anomaly_ratio=args.anomaly_ratio, fs=args.fs, log_mlflow=args.log_mlflow)
    print(f"Generated x shape={x.shape}, y sum={int(y.sum())}")


if __name__ == "__main__":
    main()
