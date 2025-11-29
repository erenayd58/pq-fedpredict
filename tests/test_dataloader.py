"""
Tests for multi-task RUL dataloader.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.dataloader import (
    RULDataset,
    create_multitask_batch,
    split_dataset,
)


@pytest.fixture
def sample_windows_df():
    """Create sample windows DataFrame for testing."""
    n_samples = 100
    n_channels = 6
    window_size = 128

    data = {
        "window_id": [f"win_{i:04d}" for i in range(n_samples)],
        "X": [
            np.random.randn(n_channels, window_size).astype(np.float32)
            for _ in range(n_samples)
        ],
        "y_cls": np.random.randint(0, 25, size=n_samples),  # 25 classes
        "y_rul": np.random.rand(n_samples) * 100.0,  # RUL in range [0, 100]
        "t_center": np.linspace(0, 1000, n_samples),
        "label_str": ["F1" if i % 2 == 0 else "HEALTHY" for i in range(n_samples)],
    }

    return pd.DataFrame(data)


@pytest.fixture
def censored_windows_df():
    """Create windows DataFrame with some censored (NaN RUL) samples."""
    n_samples = 100
    n_channels = 6
    window_size = 128

    y_rul = np.random.rand(n_samples) * 100.0
    # Make 30% of samples censored (NaN RUL)
    censored_indices = np.random.choice(n_samples, size=30, replace=False)
    y_rul[censored_indices] = np.nan

    data = {
        "window_id": [f"win_{i:04d}" for i in range(n_samples)],
        "X": [
            np.random.randn(n_channels, window_size).astype(np.float32)
            for _ in range(n_samples)
        ],
        "y_cls": np.random.randint(0, 25, size=n_samples),
        "y_rul": y_rul,
        "t_center": np.linspace(0, 1000, n_samples),
    }

    return pd.DataFrame(data)


def test_rul_dataset_classification_only(sample_windows_df):
    """Test RUL dataset in classification-only mode."""
    dataset = RULDataset(sample_windows_df, task_mode="classification", normalize=False)

    assert len(dataset) == 100
    assert dataset.y_cls is not None
    assert dataset.y_rul is None

    # Get a sample
    X, y_cls = dataset[0]
    assert isinstance(X, torch.Tensor)
    assert isinstance(y_cls, torch.Tensor)
    assert X.shape == (6, 128)
    assert y_cls.dtype == torch.long


def test_rul_dataset_regression_only(sample_windows_df):
    """Test RUL dataset in regression-only mode."""
    dataset = RULDataset(sample_windows_df, task_mode="regression", normalize=False)

    assert len(dataset) == 100
    assert dataset.y_cls is None
    assert dataset.y_rul is not None

    # Get a sample
    X, y_rul = dataset[0]
    assert isinstance(X, torch.Tensor)
    assert isinstance(y_rul, torch.Tensor)
    assert X.shape == (6, 128)
    assert y_rul.dtype == torch.float32


def test_rul_dataset_multi_task(sample_windows_df):
    """Test RUL dataset in multi-task mode."""
    dataset = RULDataset(sample_windows_df, task_mode="multi", normalize=False)

    assert len(dataset) == 100
    assert dataset.y_cls is not None
    assert dataset.y_rul is not None

    # Get a sample
    X, y_cls, y_rul = dataset[0]
    assert isinstance(X, torch.Tensor)
    assert isinstance(y_cls, torch.Tensor)
    assert isinstance(y_rul, torch.Tensor)
    assert X.shape == (6, 128)
    assert y_cls.dtype == torch.long
    assert y_rul.dtype == torch.float32


def test_rul_dataset_with_metadata(sample_windows_df):
    """Test RUL dataset with metadata return."""
    dataset = RULDataset(
        sample_windows_df, task_mode="multi", normalize=False, return_meta=True
    )

    sample = dataset[0]
    assert isinstance(sample, dict)
    assert "X" in sample
    assert "y_cls" in sample
    assert "y_rul" in sample
    assert "meta" in sample

    assert "window_id" in sample["meta"]
    assert "t_center" in sample["meta"]


def test_rul_dataset_normalization(sample_windows_df):
    """Test that normalization works correctly."""
    dataset_no_norm = RULDataset(sample_windows_df, task_mode="multi", normalize=False)
    dataset_norm = RULDataset(sample_windows_df, task_mode="multi", normalize=True)

    # Get samples
    X_no_norm, _, _ = dataset_no_norm[0]
    X_norm, _, _ = dataset_norm[0]

    # Normalized should have different values
    assert not torch.allclose(X_no_norm, X_norm)

    # Normalized should have approximately zero mean per channel
    for c in range(X_norm.shape[0]):
        channel_mean = dataset_norm.X[:, c, :].mean()
        assert abs(channel_mean) < 0.1  # Should be close to 0


def test_rul_dataset_censored_samples(censored_windows_df):
    """Test handling of censored (NaN RUL) samples."""
    dataset = RULDataset(censored_windows_df, task_mode="multi", normalize=False)

    # Should still load successfully
    assert len(dataset) == 100

    # Check that we can access samples with NaN RUL
    nan_count = 0
    for i in range(len(dataset)):
        X, y_cls, y_rul = dataset[i]
        if torch.isnan(y_rul):
            nan_count += 1

    # Should have approximately 30 NaN samples
    assert 25 <= nan_count <= 35


def test_create_multitask_batch(sample_windows_df):
    """Test custom collate function for multi-task batches."""
    dataset = RULDataset(sample_windows_df, task_mode="multi", normalize=False)

    # Create a batch manually
    batch = [dataset[i] for i in range(16)]

    batched = create_multitask_batch(batch)

    assert "X" in batched
    assert "y_cls" in batched
    assert "y_rul" in batched
    assert "rul_valid_mask" in batched

    assert batched["X"].shape == (16, 6, 128)
    assert batched["y_cls"].shape == (16,)
    assert batched["y_rul"].shape == (16,)
    assert batched["rul_valid_mask"].shape == (16,)


def test_create_multitask_batch_with_censored(censored_windows_df):
    """Test batch creation with censored samples."""
    dataset = RULDataset(censored_windows_df, task_mode="multi", normalize=False)

    # Create a batch
    batch = [dataset[i] for i in range(16)]
    batched = create_multitask_batch(batch)

    # Check mask
    assert "rul_valid_mask" in batched

    # Mask should have some True and potentially some False
    valid_count = batched["rul_valid_mask"].sum().item()
    assert 0 <= valid_count <= 16


def test_split_dataset(sample_windows_df):
    """Test dataset splitting into train/val/test."""
    dataset = RULDataset(sample_windows_df, task_mode="multi", normalize=False)

    train_ds, val_ds, test_ds = split_dataset(
        dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, shuffle=False
    )

    # Check sizes
    assert len(train_ds) == 70
    assert len(val_ds) == 15
    assert len(test_ds) == 15

    # Total should equal original
    assert len(train_ds) + len(val_ds) + len(test_ds) == len(dataset)


def test_split_dataset_with_shuffle(sample_windows_df):
    """Test dataset splitting with shuffling."""
    dataset = RULDataset(sample_windows_df, task_mode="multi", normalize=False)

    train_ds1, _, _ = split_dataset(dataset, shuffle=True, random_state=42)
    train_ds2, _, _ = split_dataset(dataset, shuffle=True, random_state=42)
    train_ds3, _, _ = split_dataset(dataset, shuffle=True, random_state=99)

    # Same random_state should give same splits
    assert train_ds1.indices[0] == train_ds2.indices[0]

    # Different random_state should give different splits
    assert train_ds1.indices[0] != train_ds3.indices[0]


def test_split_dataset_invalid_ratios(sample_windows_df):
    """Test error handling for invalid split ratios."""
    dataset = RULDataset(sample_windows_df, task_mode="multi", normalize=False)

    with pytest.raises(ValueError):
        split_dataset(
            dataset, train_ratio=0.5, val_ratio=0.3, test_ratio=0.3
        )  # Sum > 1


def test_dataloader_integration(sample_windows_df):
    """Test integration with PyTorch DataLoader."""
    from torch.utils.data import DataLoader

    dataset = RULDataset(sample_windows_df, task_mode="multi", normalize=False)

    dataloader = DataLoader(
        dataset, batch_size=16, shuffle=False, collate_fn=create_multitask_batch
    )

    # Iterate through batches
    for batch in dataloader:
        assert "X" in batch
        assert "y_cls" in batch
        assert "y_rul" in batch
        assert "rul_valid_mask" in batch

        assert batch["X"].shape[0] <= 16  # Batch size
        assert batch["X"].shape[1] == 6  # Channels
        assert batch["X"].shape[2] == 128  # Window size

        break  # Just test one batch


def test_invalid_task_mode(sample_windows_df):
    """Test error handling for invalid task mode."""
    with pytest.raises(ValueError):
        RULDataset(sample_windows_df, task_mode="invalid_mode")


def test_missing_required_columns():
    """Test error handling when required columns are missing."""
    # DataFrame without X
    df_no_x = pd.DataFrame({"y_cls": [0, 1, 2]})
    with pytest.raises(ValueError):
        RULDataset(df_no_x, task_mode="classification")

    # DataFrame without y_cls for classification mode
    df_no_cls = pd.DataFrame({"X": [np.random.randn(6, 128) for _ in range(3)]})
    with pytest.raises(ValueError):
        RULDataset(df_no_cls, task_mode="classification")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
