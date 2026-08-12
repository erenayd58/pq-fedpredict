"""
Unit tests for data loader.
"""

import json

import numpy as np
import pytest
import tensorflow as tf

from src.train.data_loader import (
    DatasetLoader,
    MultiClientDataLoader,
    create_data_loader,
)


@pytest.fixture
def dummy_dataset(tmp_path):
    """Create a dummy dataset for testing."""
    # Create directory structure
    dataset_dir = tmp_path / "test_dataset"
    dataset_dir.mkdir()

    # Create NPZ file with data
    n_samples = 100
    seq_len = 128
    n_channels = 4
    n_classes = 5

    X = np.random.randn(n_samples, seq_len, n_channels).astype(np.float32)
    y = np.random.randint(0, n_classes, n_samples)
    rul = np.random.uniform(0, 100, n_samples).astype(np.float32)

    npz_path = dataset_dir / "test_data.npz"
    np.savez(npz_path, X=X, y=y, rul=rul)

    # Create index.jsonl
    index_path = dataset_dir / "index.jsonl"
    index_entry = {
        "data_relpath": "test_data.npz",
        "n_samples": n_samples,
        "channels": ["ch1", "ch2", "ch3", "ch4"],
    }

    with open(index_path, "w") as f:
        json.dump(index_entry, f)
        f.write("\n")

    return dataset_dir, X, y, rul


def test_dataset_loader_initialization(dummy_dataset):
    """Test DatasetLoader initialization."""
    dataset_dir, X, y, rul = dummy_dataset
    index_path = dataset_dir / "index.jsonl"

    loader = DatasetLoader(
        index_path=index_path,
        batch_size=16,
        seed=42,
    )

    assert loader.batch_size == 16
    assert loader.seed == 42
    assert len(loader.index_entries) == 1
    assert loader.seq_len == X.shape[1]
    assert loader.n_channels == X.shape[2]


def test_load_all_data(dummy_dataset):
    """Test loading and splitting data."""
    dataset_dir, X, y, rul = dummy_dataset
    index_path = dataset_dir / "index.jsonl"

    loader = DatasetLoader(index_path=index_path, batch_size=16, seed=42)

    (
        (X_train, y_train, rul_train),
        (X_val, y_val, rul_val),
        (X_test, y_test, rul_test),
    ) = loader.load_all_data(
        validation_split=0.2,
        test_split=0.2,
        stratify=True,
    )

    # Check shapes
    assert len(X_train) + len(X_val) + len(X_test) == len(X)
    assert X_train.shape[1:] == X.shape[1:]

    # Check RUL
    assert rul_train is not None
    assert len(rul_train) == len(X_train)


def test_create_tf_dataset(dummy_dataset):
    """Test TensorFlow dataset creation."""
    dataset_dir, X, y, rul = dummy_dataset
    index_path = dataset_dir / "index.jsonl"

    loader = DatasetLoader(index_path=index_path, batch_size=16, seed=42)

    # Convert to categorical
    from tensorflow.keras.utils import to_categorical

    y_cat = to_categorical(y, num_classes=5)

    dataset = loader.create_tf_dataset(X, y_cat, rul, shuffle=True)

    # Check dataset
    assert isinstance(dataset, tf.data.Dataset)

    # Check batch
    for batch_x, batch_y in dataset.take(1):
        if isinstance(batch_y, dict):
            assert "classification" in batch_y
            assert "rul" in batch_y
            assert batch_x.shape[0] <= 16
            assert batch_y["classification"].shape[0] <= 16
            assert batch_y["rul"].shape[0] <= 16
        else:
            assert batch_x.shape[0] <= 16
            assert batch_y.shape[0] <= 16
        break


def test_compute_class_weights(dummy_dataset):
    """Test class weight computation."""
    dataset_dir, X, y, rul = dummy_dataset
    index_path = dataset_dir / "index.jsonl"

    loader = DatasetLoader(index_path=index_path, batch_size=16, seed=42)

    class_weights = loader.compute_class_weights(y)

    assert isinstance(class_weights, dict)
    assert len(class_weights) > 0
    assert all(isinstance(k, int) for k in class_weights.keys())
    assert all(isinstance(v, float) for v in class_weights.values())


def test_get_class_distribution(dummy_dataset):
    """Test class distribution computation."""
    dataset_dir, X, y, rul = dummy_dataset
    index_path = dataset_dir / "index.jsonl"

    loader = DatasetLoader(index_path=index_path, batch_size=16, seed=42)

    distribution = loader.get_class_distribution(y)

    assert isinstance(distribution, dict)
    assert sum(distribution.values()) == len(y)


@pytest.fixture
def dummy_multi_client_dataset(tmp_path):
    """Create a dummy multi-client dataset."""
    dataset_root = tmp_path / "multi_client"
    dataset_root.mkdir()

    # Create 3 clients
    for client_id in ["client_01", "client_02", "client_03"]:
        client_dir = dataset_root / client_id / "raw"
        client_dir.mkdir(parents=True)

        # Create data
        n_samples = 50
        seq_len = 128
        n_channels = 4

        X = np.random.randn(n_samples, seq_len, n_channels).astype(np.float32)
        y = np.random.randint(0, 5, n_samples)

        npz_path = client_dir / f"{client_id}_data.npz"
        np.savez(npz_path, X=X, y=y)

        # Create index
        index_path = client_dir / "index.jsonl"
        index_entry = {
            "data_relpath": f"{client_id}_data.npz",
            "n_samples": n_samples,
        }

        with open(index_path, "w") as f:
            json.dump(index_entry, f)
            f.write("\n")

    return dataset_root


def test_multi_client_loader_initialization(dummy_multi_client_dataset):
    """Test MultiClientDataLoader initialization."""
    loader = MultiClientDataLoader(
        dataset_root=dummy_multi_client_dataset,
        batch_size=8,
        seed=42,
    )

    assert len(loader.client_ids) == 3
    assert len(loader.client_loaders) == 3
    assert "client_01" in loader.client_loaders


def test_load_client_data(dummy_multi_client_dataset):
    """Test loading data for specific client."""
    loader = MultiClientDataLoader(
        dataset_root=dummy_multi_client_dataset,
        batch_size=8,
        seed=42,
    )

    train, val, test = loader.load_client_data(
        "client_01",
        validation_split=0.2,
        test_split=0.2,
    )

    X_train, y_train, rul_train = train

    assert len(X_train) > 0
    assert len(y_train) == len(X_train)


def test_load_all_clients(dummy_multi_client_dataset):
    """Test loading data for all clients."""
    loader = MultiClientDataLoader(
        dataset_root=dummy_multi_client_dataset,
        batch_size=8,
        seed=42,
    )

    all_data = loader.load_all_clients(
        validation_split=0.2,
        test_split=0.2,
    )

    assert len(all_data) == 3
    assert "client_01" in all_data
    assert "client_02" in all_data
    assert "client_03" in all_data


def test_create_data_loader_single(dummy_dataset):
    """Test factory function for single dataset."""
    dataset_dir, X, y, rul = dummy_dataset

    loader = create_data_loader(
        dataset_path=dataset_dir,
        batch_size=16,
        federated=False,
    )

    assert isinstance(loader, DatasetLoader)
    assert loader.batch_size == 16


def test_create_data_loader_federated(dummy_multi_client_dataset):
    """Test factory function for federated dataset."""
    loader = create_data_loader(
        dataset_path=dummy_multi_client_dataset,
        batch_size=8,
        federated=True,
    )

    assert isinstance(loader, MultiClientDataLoader)
    assert loader.batch_size == 8
    assert len(loader.client_loaders) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
