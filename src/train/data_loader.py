"""
Efficient data loader for PQ-FedPredict training pipeline.

This module provides high-performance data loading from index.jsonl files
with support for batching, prefetching, caching, and distributed training.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.utils.log import get_logger

logger = get_logger(__name__)


class DatasetLoader:
    """
    Efficient data loader for NPZ-based time-series datasets.

    Loads data from index.jsonl files pointing to NPZ window archives,
    with support for efficient batching, prefetching, and augmentation.

    Args:
        index_path: Path to index.jsonl file
        batch_size: Batch size for training
        shuffle: Whether to shuffle data
        prefetch_size: Number of batches to prefetch
        cache: Whether to cache dataset in memory
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        index_path: Union[str, Path],
        batch_size: int = 32,
        shuffle: bool = True,
        prefetch_size: int = 2,
        cache: bool = False,
        seed: int = 42,
    ):
        """Initialize dataset loader."""
        self.index_path = Path(index_path)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.prefetch_size = prefetch_size
        self.cache = cache
        self.seed = seed

        if not self.index_path.exists():
            raise FileNotFoundError(f"Index file not found: {self.index_path}")

        # Load index
        self.index_entries = self._load_index()
        logger.info(f"Loaded {len(self.index_entries)} entries from {self.index_path}")

        # Parse first entry to get shapes
        self._infer_shapes()

    def _load_index(self) -> List[Dict[str, Any]]:
        """Load index.jsonl file."""
        entries = []
        with open(self.index_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        return entries

    def _infer_shapes(self) -> None:
        """Infer data shapes from first entry."""
        if not self.index_entries:
            raise ValueError("No entries found in index file")

        first_entry = self.index_entries[0]
        data_path = self.index_path.parent / first_entry["data_relpath"]

        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        with np.load(data_path) as data:
            # Assuming NPZ contains 'X' (windows) and 'y' (labels)
            if "X" in data:
                sample_X = data["X"]
                self.window_shape = sample_X.shape[1:]  # (seq_len, n_channels)
                self.n_channels = self.window_shape[-1]
                self.seq_len = self.window_shape[0]
                logger.info(f"Inferred shape: {self.window_shape}")
            else:
                raise ValueError(
                    f"NPZ file must contain 'X' array, found: {list(data.keys())}"
                )

            # Check for labels
            if "y" in data:
                sample_y = data["y"]
                if len(sample_y.shape) == 1:
                    self.n_classes = len(np.unique(sample_y))
                    self.label_type = "sparse"
                else:
                    self.n_classes = sample_y.shape[-1]
                    self.label_type = "categorical"
                logger.info(
                    f"Inferred {self.n_classes} classes, label type: {self.label_type}"
                )

            # Check for RUL
            self.has_rul = "rul" in data
            if self.has_rul:
                logger.info("Dataset contains RUL (Remaining Useful Life) labels")

    def _load_npz_file(
        self, path: str
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Load data from NPZ file.

        Args:
            path: Path to NPZ file

        Returns:
            Tuple of (X, y, rul) where rul is None if not present
        """
        path = Path(path)
        base_path = self.index_path.parent
        full_path = base_path / path

        with np.load(full_path) as data:
            X = data["X"]
            y = data["y"]
            rul = data["rul"] if "rul" in data else None

        return X, y, rul

    def load_all_data(
        self,
        validation_split: float = 0.15,
        test_split: float = 0.15,
        stratify: bool = True,
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
        Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
        Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    ]:
        """
        Load all data from index and split into train/val/test sets.

        Args:
            validation_split: Fraction for validation set
            test_split: Fraction for test set
            stratify: Whether to stratify by class labels

        Returns:
            Tuple of (train_data, val_data, test_data)
            where each is (X, y, rul)
        """
        logger.info("Loading all data from index...")

        # Load all NPZ files
        all_X = []
        all_y = []
        all_rul = []

        for entry in self.index_entries:
            X, y, rul = self._load_npz_file(entry["data_relpath"])
            all_X.append(X)
            all_y.append(y)
            if rul is not None:
                all_rul.append(rul)

        # Concatenate
        X = np.concatenate(all_X, axis=0)
        y = np.concatenate(all_y, axis=0)
        rul = np.concatenate(all_rul, axis=0) if all_rul else None

        logger.info(f"Loaded total: X={X.shape}, y={y.shape}")

        # Split data
        total_test_split = validation_split + test_split

        # First split: train + (val+test)
        stratify_labels = y if stratify else None
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=total_test_split,
            stratify=stratify_labels,
            random_state=self.seed,
        )

        if rul is not None:
            rul_train, rul_temp = (
                train_test_split(
                    rul,
                    test_size=total_test_split,
                    stratify=stratify_labels,
                    random_state=self.seed,
                )[0],
                train_test_split(
                    rul,
                    test_size=total_test_split,
                    stratify=stratify_labels,
                    random_state=self.seed,
                )[1],
            )
        else:
            rul_train = None
            rul_temp = None

        # Second split: (val+test) into val and test
        val_size = validation_split / total_test_split
        stratify_labels_temp = y_temp if stratify else None

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=(1 - val_size),
            stratify=stratify_labels_temp,
            random_state=self.seed,
        )

        if rul is not None:
            rul_val, rul_test = (
                train_test_split(
                    rul_temp,
                    test_size=(1 - val_size),
                    stratify=stratify_labels_temp,
                    random_state=self.seed,
                )[0],
                train_test_split(
                    rul_temp,
                    test_size=(1 - val_size),
                    stratify=stratify_labels_temp,
                    random_state=self.seed,
                )[1],
            )
        else:
            rul_val = None
            rul_test = None

        logger.info(f"Train: X={X_train.shape}, y={y_train.shape}")
        logger.info(f"Val:   X={X_val.shape}, y={y_val.shape}")
        logger.info(f"Test:  X={X_test.shape}, y={y_test.shape}")

        return (
            (X_train, y_train, rul_train),
            (X_val, y_val, rul_val),
            (X_test, y_test, rul_test),
        )

    def create_tf_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rul: Optional[np.ndarray] = None,
        shuffle: Optional[bool] = None,
        augment_fn: Optional[callable] = None,
    ) -> tf.data.Dataset:
        """
        Create TensorFlow Dataset from numpy arrays.

        Args:
            X: Input data (n_samples, seq_len, n_channels)
            y: Labels (n_samples,) or (n_samples, n_classes)
            rul: RUL labels (n_samples,) if available
            shuffle: Whether to shuffle (overrides self.shuffle)
            augment_fn: Optional augmentation function

        Returns:
            tf.data.Dataset
        """
        shuffle = shuffle if shuffle is not None else self.shuffle

        # Create dataset
        if rul is not None:
            # Multi-task: (X, (y_class, y_rul))
            dataset = tf.data.Dataset.from_tensor_slices(
                (X, {"classification": y, "rul": rul})
            )
        else:
            # Single task: (X, y)
            dataset = tf.data.Dataset.from_tensor_slices((X, y))

        # Cache before augmentation for efficiency
        if self.cache:
            dataset = dataset.cache()

        # Shuffle
        if shuffle:
            buffer_size = min(len(X), 10000)
            dataset = dataset.shuffle(buffer_size, seed=self.seed)

        # Apply augmentation
        if augment_fn is not None:
            dataset = dataset.map(
                augment_fn,
                num_parallel_calls=tf.data.AUTOTUNE,
            )

        # Batch
        dataset = dataset.batch(self.batch_size)

        # Prefetch
        dataset = dataset.prefetch(self.prefetch_size)

        return dataset

    def compute_class_weights(self, y: np.ndarray) -> Dict[int, float]:
        """
        Compute class weights for imbalanced datasets.

        Args:
            y: Class labels (n_samples,)

        Returns:
            Dictionary mapping class index to weight
        """
        # Handle both sparse and categorical labels
        if len(y.shape) > 1:
            y = np.argmax(y, axis=-1)

        classes = np.unique(y)
        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y,
        )

        class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

        logger.info(f"Computed class weights for {len(classes)} classes")
        logger.debug(f"Class weights: {class_weights}")

        return class_weights

    def get_class_distribution(self, y: np.ndarray) -> Dict[int, int]:
        """
        Get class distribution statistics.

        Args:
            y: Class labels (n_samples,)

        Returns:
            Dictionary mapping class index to count
        """
        # Handle both sparse and categorical labels
        if len(y.shape) > 1:
            y = np.argmax(y, axis=-1)

        unique, counts = np.unique(y, return_counts=True)
        distribution = {int(c): int(count) for c, count in zip(unique, counts)}

        return distribution


class MultiClientDataLoader:
    """
    Data loader for federated learning with multiple clients.

    Loads data from multiple client directories, each with its own index.jsonl.

    Args:
        dataset_root: Root directory containing client_XX subdirectories
        client_ids: List of client IDs to load (e.g., ["client_01", "client_02"])
        batch_size: Batch size for training
        seed: Random seed
    """

    def __init__(
        self,
        dataset_root: Union[str, Path],
        client_ids: Optional[List[str]] = None,
        batch_size: int = 32,
        seed: int = 42,
    ):
        """Initialize multi-client data loader."""
        self.dataset_root = Path(dataset_root)
        self.batch_size = batch_size
        self.seed = seed

        # Auto-detect clients if not provided
        if client_ids is None:
            client_dirs = [
                d
                for d in self.dataset_root.iterdir()
                if d.is_dir() and d.name.startswith("client_")
            ]
            self.client_ids = sorted([d.name for d in client_dirs])
        else:
            self.client_ids = client_ids

        logger.info(
            "Initialized multi-client loader with "
            f"{len(self.client_ids)} clients: {self.client_ids}"
        )

        # Create loaders for each client
        self.client_loaders = {}
        for client_id in self.client_ids:
            client_path = self.dataset_root / client_id / "raw" / "index.jsonl"
            if not client_path.exists():
                logger.warning(f"Index file not found for {client_id}: {client_path}")
                continue

            self.client_loaders[client_id] = DatasetLoader(
                index_path=client_path,
                batch_size=batch_size,
                seed=seed,
            )

        logger.info(f"Successfully loaded {len(self.client_loaders)} clients")

    def load_client_data(
        self,
        client_id: str,
        validation_split: float = 0.15,
        test_split: float = 0.15,
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
        Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
        Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    ]:
        """
        Load data for a specific client.

        Args:
            client_id: Client identifier
            validation_split: Validation split fraction
            test_split: Test split fraction

        Returns:
            Tuple of (train_data, val_data, test_data)
        """
        if client_id not in self.client_loaders:
            raise ValueError(f"Client {client_id} not found")

        loader = self.client_loaders[client_id]
        return loader.load_all_data(
            validation_split=validation_split,
            test_split=test_split,
            stratify=True,
        )

    def load_all_clients(
        self,
        validation_split: float = 0.15,
        test_split: float = 0.15,
    ) -> Dict[str, Tuple]:
        """
        Load data for all clients.

        Args:
            validation_split: Validation split fraction
            test_split: Test split fraction

        Returns:
            Dictionary mapping client_id to (train_data, val_data, test_data)
        """
        all_client_data = {}

        for client_id in self.client_loaders.keys():
            logger.info(f"Loading data for {client_id}...")
            all_client_data[client_id] = self.load_client_data(
                client_id, validation_split, test_split
            )

        return all_client_data

    def get_global_scaler_params(self) -> Optional[Dict[str, np.ndarray]]:
        """
        Load global scaler parameters if available.

        Returns:
            Dictionary with 'mean' and 'std' arrays, or None if not found
        """
        scaler_path = self.dataset_root / "global_scaler.json"

        if not scaler_path.exists():
            logger.warning(f"Global scaler not found: {scaler_path}")
            return None

        with open(scaler_path, "r") as f:
            scaler_data = json.load(f)

        return {
            "mean": np.array(scaler_data["mean"]),
            "std": np.array(scaler_data["std"]),
        }


def create_data_loader(
    dataset_path: Union[str, Path],
    batch_size: int = 32,
    federated: bool = False,
    **kwargs,
) -> Union[DatasetLoader, MultiClientDataLoader]:
    """
    Factory function to create appropriate data loader.

    Args:
        dataset_path: Path to dataset (index.jsonl or root directory for FL)
        batch_size: Batch size
        federated: Whether to use federated (multi-client) loader
        **kwargs: Additional arguments for loader

    Returns:
        DatasetLoader or MultiClientDataLoader instance
    """
    dataset_path = Path(dataset_path)

    if federated:
        return MultiClientDataLoader(
            dataset_root=dataset_path, batch_size=batch_size, **kwargs
        )
    else:
        # Check if path is directory with index.jsonl
        if dataset_path.is_dir():
            index_path = dataset_path / "index.jsonl"
        else:
            index_path = dataset_path

        return DatasetLoader(index_path=index_path, batch_size=batch_size, **kwargs)


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    else:
        dataset_path = "experiments/demo_opt"

    logger.info(f"Testing data loader with: {dataset_path}")

    try:
        loader = create_data_loader(dataset_path, batch_size=16)

        # Load and split data
        (
            (X_train, y_train, rul_train),
            (X_val, y_val, rul_val),
            (X_test, y_test, rul_test),
        ) = loader.load_all_data()

        # Create TF datasets
        train_dataset = loader.create_tf_dataset(
            X_train, y_train, rul_train, shuffle=True
        )
        val_dataset = loader.create_tf_dataset(X_val, y_val, rul_val, shuffle=False)

        # Print info
        logger.info(f"Train dataset: {train_dataset}")
        logger.info(f"Val dataset: {val_dataset}")

        # Get class distribution
        dist = loader.get_class_distribution(y_train)
        logger.info(f"Class distribution: {dist}")

        # Compute class weights
        weights = loader.compute_class_weights(y_train)
        logger.info(f"Class weights: {weights}")

        logger.info("✓ Data loader test passed!")

    except Exception as e:
        logger.error(f"✗ Data loader test failed: {e}")
        raise
