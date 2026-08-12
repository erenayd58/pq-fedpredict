"""
Unit tests for time-series augmentation.
"""

import numpy as np
import pytest
import tensorflow as tf

from src.train.augmentation import (
    MixUp,
    TimeSeriesAugmenter,
    create_augmenter_from_config,
)


@pytest.fixture
def dummy_time_series():
    """Create dummy time-series data."""
    batch_size = 4
    seq_len = 128
    n_channels = 3

    X = np.random.randn(batch_size, seq_len, n_channels).astype(np.float32)
    y = np.random.randint(0, 5, batch_size)

    return X, y


def test_augmenter_initialization():
    """Test augmenter initialization."""
    augmenter = TimeSeriesAugmenter(
        jitter_std=0.01,
        jitter_prob=0.5,
        scaling_range=(0.95, 1.05),
        time_warp=True,
        seed=42,
    )

    assert augmenter.jitter_std == 0.01
    assert augmenter.jitter_prob == 0.5
    assert augmenter.time_warp is True
    assert augmenter.seed == 42


def test_jitter_augmentation(dummy_time_series):
    """Test jitter (Gaussian noise) augmentation."""
    X, y = dummy_time_series

    augmenter = TimeSeriesAugmenter(
        jitter_std=0.01,
        jitter_prob=1.0,  # Always apply
        scaling_prob=0.0,
        seed=42,
    )

    X_aug, y_aug = augmenter.augment(X, y)

    # Check shape
    assert X_aug.shape == X.shape

    # Check that data changed
    assert not np.allclose(X, X_aug)

    # Check labels unchanged
    assert np.array_equal(y, y_aug) if y_aug is not None else True


def test_scaling_augmentation(dummy_time_series):
    """Test amplitude scaling augmentation."""
    X, y = dummy_time_series

    augmenter = TimeSeriesAugmenter(
        jitter_prob=0.0,
        scaling_range=(0.8, 1.2),
        scaling_prob=1.0,  # Always apply
        seed=42,
    )

    X_aug, y_aug = augmenter.augment(X, y)

    # Check shape
    assert X_aug.shape == X.shape

    # Check that data changed
    assert not np.allclose(X, X_aug)

    # Check reasonable scaling (mean should be similar magnitude)
    assert np.abs(X_aug.mean()) < 2 * np.abs(X.mean()) + 1.0


def test_time_warp_augmentation(dummy_time_series):
    """Test time warping augmentation."""
    X, y = dummy_time_series

    augmenter = TimeSeriesAugmenter(
        jitter_prob=0.0,
        scaling_prob=0.0,
        time_warp=True,
        time_warp_sigma=0.2,
        time_warp_knots=4,
        seed=42,
    )

    X_aug, y_aug = augmenter.augment(X, y)

    # Check shape preserved
    assert X_aug.shape == X.shape

    # Check that data changed
    assert not np.allclose(X, X_aug)


def test_magnitude_warp_augmentation(dummy_time_series):
    """Test magnitude warping augmentation."""
    X, y = dummy_time_series

    augmenter = TimeSeriesAugmenter(
        jitter_prob=0.0,
        scaling_prob=0.0,
        magnitude_warp=True,
        magnitude_warp_sigma=0.2,
        magnitude_warp_knots=4,
        seed=42,
    )

    X_aug, y_aug = augmenter.augment(X, y)

    # Check shape preserved
    assert X_aug.shape == X.shape

    # Check that data changed
    assert not np.allclose(X, X_aug)


def test_window_slice_augmentation(dummy_time_series):
    """Test window slicing augmentation."""
    X, y = dummy_time_series

    augmenter = TimeSeriesAugmenter(
        jitter_prob=0.0,
        scaling_prob=0.0,
        window_slice=True,
        window_slice_ratio=0.8,
        seed=42,
    )

    X_aug, y_aug = augmenter.augment(X, y)

    # Check shape preserved (interpolated back)
    assert X_aug.shape == X.shape


def test_rotation_augmentation(dummy_time_series):
    """Test 3D rotation augmentation."""
    X, y = dummy_time_series

    augmenter = TimeSeriesAugmenter(
        jitter_prob=0.0,
        scaling_prob=0.0,
        rotation=True,
        rotation_max_angle=15.0,
        seed=42,
    )

    X_aug, y_aug = augmenter.augment(X, y)

    # Check shape preserved
    assert X_aug.shape == X.shape

    # Check that first 3 channels changed (rotated)
    assert not np.allclose(X[:, :, :3], X_aug[:, :, :3])


def test_permutation_augmentation(dummy_time_series):
    """Test segment permutation augmentation."""
    X, y = dummy_time_series

    augmenter = TimeSeriesAugmenter(
        jitter_prob=0.0,
        scaling_prob=0.0,
        permutation=True,
        permutation_segments=4,
        seed=42,
    )

    X_aug, y_aug = augmenter.augment(X, y)

    # Check shape preserved
    assert X_aug.shape == X.shape


def test_single_sample_augmentation(dummy_time_series):
    """Test augmentation on single sample."""
    X, y = dummy_time_series
    X_single = X[0]  # Shape: (seq_len, n_channels)

    augmenter = TimeSeriesAugmenter(
        jitter_std=0.01,
        jitter_prob=1.0,
        seed=42,
    )

    X_aug, _ = augmenter.augment(X_single)

    # Check shape preserved
    assert X_aug.shape == X_single.shape


def test_create_tf_augmentation(dummy_time_series):
    """Test TensorFlow-compatible augmentation."""
    X, y = dummy_time_series

    augmenter = TimeSeriesAugmenter(
        jitter_std=0.01,
        jitter_prob=1.0,
        seed=42,
    )

    tf_augment = augmenter.create_tf_augmentation()

    # Create TF dataset
    y_cat = np.eye(5)[y]
    dataset = tf.data.Dataset.from_tensor_slices((X, y_cat))
    dataset = dataset.map(tf_augment)

    # Check augmentation applied
    for x_batch, y_batch in dataset.take(1):
        assert x_batch.shape == X[0].shape
        assert y_batch.shape == y_cat[0].shape


def test_mixup_initialization():
    """Test MixUp initialization."""
    mixup = MixUp(alpha=0.2)

    assert mixup.alpha == 0.2


def test_mixup_augmentation(dummy_time_series):
    """Test MixUp augmentation."""
    X, y = dummy_time_series
    y_cat = np.eye(5)[y].astype(np.float32)

    mixup = MixUp(alpha=0.2)

    X_mixed, y_mixed = mixup.mixup(X, y_cat)

    # Check shapes preserved
    assert X_mixed.shape == X.shape
    assert y_mixed.shape == y_cat.shape

    # Check that data is mixed (not equal to original)
    # Note: With low probability, mixing could result in same data
    # So we just check shapes and ranges
    assert X_mixed.min() >= X.min() - 1.0
    assert X_mixed.max() <= X.max() + 1.0


def test_create_augmenter_from_config():
    """Test creating augmenter from config dict."""
    config = {
        "jitter_std": 0.02,
        "jitter_prob": 0.8,
        "scaling_range": [0.9, 1.1],
        "time_warp": True,
        "rotation": True,
        "seed": 123,
    }

    augmenter = create_augmenter_from_config(config)

    assert augmenter.jitter_std == 0.02
    assert augmenter.jitter_prob == 0.8
    assert augmenter.scaling_range == [0.9, 1.1]
    assert augmenter.time_warp is True
    assert augmenter.rotation is True
    assert augmenter.seed == 123


def test_combined_augmentations(dummy_time_series):
    """Test multiple augmentations together."""
    X, y = dummy_time_series

    augmenter = TimeSeriesAugmenter(
        jitter_std=0.01,
        jitter_prob=0.8,
        scaling_range=(0.95, 1.05),
        scaling_prob=0.8,
        time_warp=True,
        rotation=True,
        seed=42,
    )

    X_aug, y_aug = augmenter.augment(X, y)

    # Check shape preserved
    assert X_aug.shape == X.shape

    # Check data changed
    assert not np.allclose(X, X_aug)

    # Check data is still reasonable (no NaNs, inf)
    assert not np.isnan(X_aug).any()
    assert not np.isinf(X_aug).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
