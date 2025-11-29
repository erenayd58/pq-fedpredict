"""
Multi-task Dataloader for RUL and Fault Classification.

This module provides PyTorch-compatible dataloaders for the PQ-FedPredict
multi-task learning pipeline (fault classification + RUL regression).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class RULDataset(Dataset):
    """
    PyTorch Dataset for multi-task learning (classification + RUL).

    Supports:
    - Classification-only datasets (y_cls)
    - Multi-task datasets (y_cls + y_rul)
    - Proper handling of censored samples (NaN RUL)
    """

    def __init__(
        self,
        windows_df: pd.DataFrame,
        task_mode: str = "multi",
        normalize: bool = True,
        return_meta: bool = False,
    ):
        """
        Initialize RUL dataset.

        Args:
            windows_df: DataFrame with columns [X, y_cls, y_rul, ...]
            task_mode: "classification" (y_cls only), "regression" (y_rul only), or "multi" (both)
            normalize: If True, normalize X to zero mean and unit variance
            return_meta: If True, also return metadata dict with window_id, timestamps, etc.
        """
        self.task_mode = task_mode
        self.return_meta = return_meta

        if task_mode not in {"classification", "regression", "multi"}:
            raise ValueError(f"Invalid task_mode: {task_mode}")

        # Extract data
        if "X" not in windows_df.columns:
            raise ValueError("DataFrame must contain 'X' column with window data")

        # Deserialize X if it's in bytes format (from Parquet)
        X_values = windows_df["X"].values
        if len(X_values) > 0 and isinstance(X_values[0], bytes):
            import pickle

            X_values = np.array([pickle.loads(x) for x in X_values])

        self.X = np.stack(X_values)  # (N, C, W)

        # Classification labels
        if task_mode in {"classification", "multi"}:
            if "y_cls" not in windows_df.columns:
                raise ValueError(
                    f"DataFrame must contain 'y_cls' for task_mode={task_mode}"
                )
            self.y_cls = windows_df["y_cls"].values.astype(np.int64)
        else:
            self.y_cls = None

        # RUL labels
        if task_mode in {"regression", "multi"}:
            if "y_rul" not in windows_df.columns:
                raise ValueError(
                    f"DataFrame must contain 'y_rul' for task_mode={task_mode}"
                )
            self.y_rul = windows_df["y_rul"].values.astype(np.float32)
        else:
            self.y_rul = None

        # Metadata
        self.metadata = None
        if return_meta:
            meta_cols = [
                c for c in windows_df.columns if c not in {"X", "y_cls", "y_rul"}
            ]
            self.metadata = windows_df[meta_cols].to_dict("records")

        # Normalization
        if normalize:
            self._normalize_X()

        logger.info(
            f"Initialized RULDataset: N={len(self)}, task_mode={task_mode}, "
            f"X_shape={self.X.shape}"
        )

        if self.y_rul is not None:
            n_censored = np.isnan(self.y_rul).sum()
            if n_censored > 0:
                logger.info(
                    f"  Censored samples (NaN RUL): {n_censored}/{len(self)} ({n_censored/len(self)*100:.1f}%)"
                )

    def _normalize_X(self):
        """Normalize X to zero mean and unit variance (per channel)."""
        # X shape: (N, C, W)
        # Normalize per channel across all samples
        for c in range(self.X.shape[1]):
            channel_data = self.X[:, c, :].flatten()
            mean = np.mean(channel_data)
            std = np.std(channel_data)
            if std > 1e-8:
                self.X[:, c, :] = (self.X[:, c, :] - mean) / std
            else:
                self.X[:, c, :] = self.X[:, c, :] - mean

        logger.debug("Normalized X per channel")

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Union[Tuple, Dict]:
        """
        Get a single sample.

        Returns:
            If return_meta=False:
                - task_mode="classification": (X, y_cls)
                - task_mode="regression": (X, y_rul)
                - task_mode="multi": (X, y_cls, y_rul)

            If return_meta=True:
                Dict with keys: X, y_cls (if applicable), y_rul (if applicable), meta
        """
        X = torch.from_numpy(self.X[idx]).float()

        if self.return_meta:
            result = {"X": X}
            if self.y_cls is not None:
                result["y_cls"] = torch.tensor(self.y_cls[idx], dtype=torch.long)
            if self.y_rul is not None:
                result["y_rul"] = torch.tensor(self.y_rul[idx], dtype=torch.float32)
            if self.metadata is not None:
                result["meta"] = self.metadata[idx]
            return result
        else:
            if self.task_mode == "classification":
                y_cls = torch.tensor(self.y_cls[idx], dtype=torch.long)
                return X, y_cls
            elif self.task_mode == "regression":
                y_rul = torch.tensor(self.y_rul[idx], dtype=torch.float32)
                return X, y_rul
            else:  # multi
                y_cls = torch.tensor(self.y_cls[idx], dtype=torch.long)
                y_rul = torch.tensor(self.y_rul[idx], dtype=torch.float32)
                return X, y_cls, y_rul


def load_dataset_from_parquet(
    parquet_path: Union[str, Path],
    task_mode: str = "multi",
    normalize: bool = True,
    return_meta: bool = False,
) -> RULDataset:
    """
    Load RUL dataset from Parquet file.

    Args:
        parquet_path: Path to windows.parquet file
        task_mode: "classification", "regression", or "multi"
        normalize: If True, normalize X
        return_meta: If True, return metadata with each sample

    Returns:
        RULDataset instance
    """
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    df = pd.read_parquet(path)
    logger.info(f"Loaded {len(df)} windows from {path}")

    return RULDataset(
        df, task_mode=task_mode, normalize=normalize, return_meta=return_meta
    )


def create_multitask_batch(batch: List) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for multi-task batches.

    Handles NaN RUL values by creating a valid mask.

    Args:
        batch: List of (X, y_cls, y_rul) tuples

    Returns:
        Dict with keys:
            - X: (B, C, W) tensor
            - y_cls: (B,) tensor
            - y_rul: (B,) tensor
            - rul_valid_mask: (B,) boolean tensor (True where RUL is not NaN)
    """
    if not batch:
        return {}

    # Check if batch contains meta dicts or tuples
    if isinstance(batch[0], dict):
        X = torch.stack([item["X"] for item in batch])
        y_cls = (
            torch.stack([item["y_cls"] for item in batch])
            if "y_cls" in batch[0]
            else None
        )
        y_rul = (
            torch.stack([item["y_rul"] for item in batch])
            if "y_rul" in batch[0]
            else None
        )
    else:
        # Tuple format
        if len(batch[0]) == 2:
            X, y = zip(*batch)
            X = torch.stack(X)
            y = torch.stack(y)
            return {"X": X, "y": y}
        elif len(batch[0]) == 3:
            X, y_cls, y_rul = zip(*batch)
            X = torch.stack(X)
            y_cls = torch.stack(y_cls)
            y_rul = torch.stack(y_rul)
        else:
            raise ValueError(f"Unexpected batch item length: {len(batch[0])}")

    result = {"X": X}

    if y_cls is not None:
        result["y_cls"] = y_cls

    if y_rul is not None:
        # Create mask for valid RUL values (not NaN)
        rul_valid_mask = ~torch.isnan(y_rul)
        result["y_rul"] = y_rul
        result["rul_valid_mask"] = rul_valid_mask

    return result


def split_dataset(
    dataset: RULDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    shuffle: bool = False,
    random_state: Optional[int] = None,
) -> Tuple[RULDataset, RULDataset, RULDataset]:
    """
    Split dataset into train/val/test sets.

    Args:
        dataset: RULDataset to split
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        test_ratio: Fraction for testing
        shuffle: If True, shuffle before splitting
        random_state: Random seed for shuffling

    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    n = len(dataset)
    indices = np.arange(n)

    if shuffle:
        rng = np.random.RandomState(random_state)
        rng.shuffle(indices)

    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    # Create subset datasets
    from torch.utils.data import Subset

    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)
    test_ds = Subset(dataset, test_indices)

    logger.info(
        f"Split dataset: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}"
    )

    return train_ds, val_ds, test_ds


# Example usage
if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Test RUL dataloader")
    parser.add_argument("--parquet", required=True, help="Path to windows.parquet")
    parser.add_argument(
        "--task-mode",
        default="multi",
        choices=["classification", "regression", "multi"],
    )
    parser.add_argument("--batch-size", type=int, default=32)

    args = parser.parse_args()

    # Load dataset
    dataset = load_dataset_from_parquet(args.parquet, task_mode=args.task_mode)

    # Create dataloader
    from torch.utils.data import DataLoader

    if args.task_mode == "multi":
        dataloader = DataLoader(
            dataset, batch_size=args.batch_size, collate_fn=create_multitask_batch
        )
    else:
        dataloader = DataLoader(dataset, batch_size=args.batch_size)

    # Test iteration
    for i, batch in enumerate(dataloader):
        if args.task_mode == "multi":
            print(
                f"Batch {i}: X={batch['X'].shape}, y_cls={batch['y_cls'].shape}, "
                f"y_rul={batch['y_rul'].shape}, valid_rul={batch['rul_valid_mask'].sum().item()}/{len(batch['rul_valid_mask'])}"
            )
        else:
            print(f"Batch {i}: {batch[0].shape}, {batch[1].shape}")

        if i >= 2:
            break

    print("Dataloader test completed successfully")
