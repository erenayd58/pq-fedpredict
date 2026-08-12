"""
Time-series data augmentation for PQ-FedPredict.

This module provides various augmentation techniques for time-series sensor data
to improve model generalization and robustness.

Augmentation techniques:
- Jitter: Add Gaussian noise
- Scaling: Random amplitude scaling
- Time warping: Non-linear time distortion
- Magnitude warping: Smooth magnitude changes
- Window slicing: Random cropping
- Rotation: Multi-channel rotation (for 3-axis sensors)
- Permutation: Segment permutation
"""

from typing import Callable, Optional, Tuple

import numpy as np
import tensorflow as tf
from scipy.interpolate import CubicSpline

from src.utils.log import get_logger

logger = get_logger(__name__)


class TimeSeriesAugmenter:
    """
    Time-series augmentation pipeline.

    Applies multiple augmentation techniques to time-series data
    with configurable probabilities.

    Args:
        jitter_std: Standard deviation for jitter (Gaussian noise)
        jitter_prob: Probability of applying jitter
        scaling_range: Range for amplitude scaling [min, max]
        scaling_prob: Probability of applying scaling
        time_warp: Whether to apply time warping
        time_warp_sigma: Warping intensity
        time_warp_knots: Number of warping knots
        magnitude_warp: Whether to apply magnitude warping
        magnitude_warp_sigma: Magnitude warp intensity
        magnitude_warp_knots: Number of magnitude knots
        window_slice: Whether to apply window slicing
        window_slice_ratio: Crop ratio for slicing
        rotation: Whether to apply rotation (for 3D accel/gyro)
        rotation_max_angle: Maximum rotation angle in degrees
        permutation: Whether to apply segment permutation
        permutation_segments: Number of segments for permutation
        seed: Random seed
    """

    def __init__(
        self,
        jitter_std: float = 0.01,
        jitter_prob: float = 0.5,
        scaling_range: Tuple[float, float] = (0.95, 1.05),
        scaling_prob: float = 0.5,
        time_warp: bool = False,
        time_warp_sigma: float = 0.2,
        time_warp_knots: int = 4,
        magnitude_warp: bool = False,
        magnitude_warp_sigma: float = 0.2,
        magnitude_warp_knots: int = 4,
        window_slice: bool = False,
        window_slice_ratio: float = 0.9,
        rotation: bool = False,
        rotation_max_angle: float = 15.0,
        permutation: bool = False,
        permutation_segments: int = 4,
        seed: Optional[int] = None,
    ):
        """Initialize augmenter."""
        self.jitter_std = jitter_std
        self.jitter_prob = jitter_prob
        self.scaling_range = scaling_range
        self.scaling_prob = scaling_prob
        self.time_warp = time_warp
        self.time_warp_sigma = time_warp_sigma
        self.time_warp_knots = time_warp_knots
        self.magnitude_warp = magnitude_warp
        self.magnitude_warp_sigma = magnitude_warp_sigma
        self.magnitude_warp_knots = magnitude_warp_knots
        self.window_slice = window_slice
        self.window_slice_ratio = window_slice_ratio
        self.rotation = rotation
        self.rotation_max_angle = rotation_max_angle
        self.permutation = permutation
        self.permutation_segments = permutation_segments
        self.seed = seed

        if seed is not None:
            np.random.seed(seed)
            tf.random.set_seed(seed)

        logger.info("Initialized TimeSeriesAugmenter")
        logger.debug(f"  Jitter: std={jitter_std}, prob={jitter_prob}")
        logger.debug(f"  Scaling: range={scaling_range}, prob={scaling_prob}")
        logger.debug(f"  Time warp: {time_warp}")
        logger.debug(f"  Magnitude warp: {magnitude_warp}")
        logger.debug(f"  Window slice: {window_slice}")
        logger.debug(f"  Rotation: {rotation}")
        logger.debug(f"  Permutation: {permutation}")

    def augment(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Apply augmentation to a batch of time-series data.

        Args:
            X: Input data (batch_size, seq_len, n_channels) or (seq_len, n_channels)
            y: Labels (optional, returned unchanged)

        Returns:
            Tuple of (augmented_X, y)
        """
        X_aug = X.copy()

        # Handle single sample
        single_sample = len(X.shape) == 2
        if single_sample:
            X_aug = X_aug[np.newaxis, ...]

        # Apply augmentations
        if np.random.rand() < self.jitter_prob:
            X_aug = self._jitter(X_aug)

        if np.random.rand() < self.scaling_prob:
            X_aug = self._scaling(X_aug)

        if self.time_warp:
            X_aug = self._time_warp(X_aug)

        if self.magnitude_warp:
            X_aug = self._magnitude_warp(X_aug)

        if self.window_slice:
            X_aug = self._window_slice(X_aug)

        if self.rotation:
            X_aug = self._rotation(X_aug)

        if self.permutation:
            X_aug = self._permutation(X_aug)

        # Restore original shape if single sample
        if single_sample:
            X_aug = X_aug[0]

        return X_aug, y

    def _jitter(self, X: np.ndarray) -> np.ndarray:
        """
        Add Gaussian noise (jitter).

        Args:
            X: Input data (batch_size, seq_len, n_channels)

        Returns:
            Jittered data
        """
        noise = np.random.normal(0, self.jitter_std, X.shape)
        return X + noise

    def _scaling(self, X: np.ndarray) -> np.ndarray:
        """
        Apply random amplitude scaling.

        Args:
            X: Input data (batch_size, seq_len, n_channels)

        Returns:
            Scaled data
        """
        batch_size = X.shape[0]
        n_channels = X.shape[-1]

        # Random scale per channel per sample
        scales = np.random.uniform(
            self.scaling_range[0],
            self.scaling_range[1],
            size=(batch_size, 1, n_channels),
        )

        return X * scales

    def _time_warp(self, X: np.ndarray) -> np.ndarray:
        """
        Apply time warping (non-linear time distortion).

        Uses cubic spline interpolation to create smooth time distortions.

        Args:
            X: Input data (batch_size, seq_len, n_channels)

        Returns:
            Time-warped data
        """
        batch_size, seq_len, n_channels = X.shape
        X_warped = np.zeros_like(X)

        for i in range(batch_size):
            # Create random warping path
            warp_steps = np.linspace(0, seq_len - 1, self.time_warp_knots + 2)
            warp_amount = (
                np.random.randn(self.time_warp_knots + 2)
                * self.time_warp_sigma
                * seq_len
            )
            warp_amount[0] = 0  # Fix endpoints
            warp_amount[-1] = 0

            warped_steps = warp_steps + warp_amount
            warped_steps = np.clip(warped_steps, 0, seq_len - 1)
            warped_steps = np.sort(warped_steps)  # Ensure monotonic

            # Interpolate
            original_steps = np.arange(seq_len)
            for ch in range(n_channels):
                cs = CubicSpline(warp_steps, X[i, warp_steps.astype(int), ch])
                X_warped[i, :, ch] = cs(original_steps)

        return X_warped

    def _magnitude_warp(self, X: np.ndarray) -> np.ndarray:
        """
        Apply magnitude warping (smooth amplitude changes).

        Args:
            X: Input data (batch_size, seq_len, n_channels)

        Returns:
            Magnitude-warped data
        """
        batch_size, seq_len, n_channels = X.shape

        for i in range(batch_size):
            # Create smooth magnitude curve
            knot_indices = np.linspace(0, seq_len - 1, self.magnitude_warp_knots + 2)
            knot_values = (
                1.0
                + np.random.randn(self.magnitude_warp_knots + 2)
                * self.magnitude_warp_sigma
            )
            knot_values[0] = 1.0  # Fix endpoints
            knot_values[-1] = 1.0

            cs = CubicSpline(knot_indices, knot_values)
            magnitude_curve = cs(np.arange(seq_len))

            # Apply to all channels
            X[i] *= magnitude_curve[:, np.newaxis]

        return X

    def _window_slice(self, X: np.ndarray) -> np.ndarray:
        """
        Apply random window slicing (cropping and resizing).

        Args:
            X: Input data (batch_size, seq_len, n_channels)

        Returns:
            Sliced data (same shape, interpolated)
        """
        batch_size, seq_len, n_channels = X.shape
        crop_len = int(seq_len * self.window_slice_ratio)

        X_sliced = np.zeros_like(X)

        for i in range(batch_size):
            # Random start position
            start = np.random.randint(0, seq_len - crop_len + 1)
            end = start + crop_len

            # Extract crop
            crop = X[i, start:end, :]

            # Resize to original length using interpolation
            old_indices = np.linspace(0, crop_len - 1, crop_len)
            new_indices = np.linspace(0, crop_len - 1, seq_len)

            for ch in range(n_channels):
                X_sliced[i, :, ch] = np.interp(new_indices, old_indices, crop[:, ch])

        return X_sliced

    def _rotation(self, X: np.ndarray) -> np.ndarray:
        """
        Apply 3D rotation to first 3 channels (assumed to be x, y, z axes).

        Useful for accelerometer/gyroscope data augmentation.

        Args:
            X: Input data (batch_size, seq_len, n_channels)

        Returns:
            Rotated data
        """
        if X.shape[-1] < 3:
            logger.warning("Rotation requires at least 3 channels, skipping")
            return X

        batch_size = X.shape[0]
        X_rot = X.copy()

        for i in range(batch_size):
            # Random rotation angles (in radians)
            angles = np.deg2rad(
                np.random.uniform(-self.rotation_max_angle, self.rotation_max_angle, 3)
            )

            # Rotation matrices
            Rx = np.array(
                [
                    [1, 0, 0],
                    [0, np.cos(angles[0]), -np.sin(angles[0])],
                    [0, np.sin(angles[0]), np.cos(angles[0])],
                ]
            )

            Ry = np.array(
                [
                    [np.cos(angles[1]), 0, np.sin(angles[1])],
                    [0, 1, 0],
                    [-np.sin(angles[1]), 0, np.cos(angles[1])],
                ]
            )

            Rz = np.array(
                [
                    [np.cos(angles[2]), -np.sin(angles[2]), 0],
                    [np.sin(angles[2]), np.cos(angles[2]), 0],
                    [0, 0, 1],
                ]
            )

            # Combined rotation
            R = Rz @ Ry @ Rx

            # Apply to first 3 channels
            X_rot[i, :, :3] = X[i, :, :3] @ R.T

        return X_rot

    def _permutation(self, X: np.ndarray) -> np.ndarray:
        """
        Apply segment permutation.

        Splits time-series into segments and randomly permutes them.

        Args:
            X: Input data (batch_size, seq_len, n_channels)

        Returns:
            Permuted data
        """
        batch_size, seq_len, n_channels = X.shape
        segment_len = seq_len // self.permutation_segments

        X_perm = np.zeros_like(X)

        for i in range(batch_size):
            # Split into segments
            segments = []
            for j in range(self.permutation_segments):
                start = j * segment_len
                end = (
                    start + segment_len
                    if j < self.permutation_segments - 1
                    else seq_len
                )
                segments.append(X[i, start:end, :])

            # Random permutation
            perm_indices = np.random.permutation(self.permutation_segments)

            # Reconstruct
            pos = 0
            for idx in perm_indices:
                seg = segments[idx]
                X_perm[i, pos : pos + len(seg), :] = seg
                pos += len(seg)

        return X_perm

    def create_tf_augmentation(self) -> Callable:
        """
        Create TensorFlow-compatible augmentation function.

        Returns:
            Callable that can be used with tf.data.Dataset.map()
        """

        def tf_augment(x, y):
            """TensorFlow augmentation wrapper."""
            # Use tf.py_function to wrap numpy augmentation
            x_aug = tf.py_function(
                func=lambda x_np: self.augment(x_np.numpy())[0],
                inp=[x],
                Tout=tf.float32,
            )
            x_aug.set_shape(x.shape)
            return x_aug, y

        return tf_augment


class MixUp:
    """
    MixUp augmentation for time-series data.

    MixUp creates virtual training examples by mixing pairs of examples
    and their labels. This improves generalization and calibration.

    Reference: Zhang et al., "mixup: Beyond Empirical Risk Minimization" (2017)

    Args:
        alpha: Beta distribution parameter (higher = more mixing)
    """

    def __init__(self, alpha: float = 0.2):
        """Initialize MixUp."""
        self.alpha = alpha
        logger.info(f"Initialized MixUp with alpha={alpha}")

    def mixup(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply MixUp to a batch.

        Args:
            X: Input data (batch_size, seq_len, n_channels)
            y: Labels (batch_size, n_classes)

        Returns:
            Tuple of (mixed_X, mixed_y)
        """
        batch_size = X.shape[0]

        # Sample mixing coefficient
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1.0

        # Random shuffle indices
        indices = np.random.permutation(batch_size)

        # Mix inputs and labels
        X_mixed = lam * X + (1 - lam) * X[indices]
        y_mixed = lam * y + (1 - lam) * y[indices]

        return X_mixed, y_mixed

    def create_tf_mixup(self) -> Callable:
        """Create TensorFlow-compatible MixUp function."""

        def tf_mixup(x, y):
            """TensorFlow MixUp wrapper."""
            x_mixed, y_mixed = tf.py_function(
                func=lambda x_np, y_np: self.mixup(x_np.numpy(), y_np.numpy()),
                inp=[x, y],
                Tout=(tf.float32, tf.float32),
            )
            x_mixed.set_shape(x.shape)
            y_mixed.set_shape(y.shape)
            return x_mixed, y_mixed

        return tf_mixup


def create_augmenter_from_config(config: dict) -> TimeSeriesAugmenter:
    """
    Create augmenter from configuration dictionary.

    Args:
        config: Configuration dictionary

    Returns:
        TimeSeriesAugmenter instance
    """
    return TimeSeriesAugmenter(
        jitter_std=config.get("jitter_std", 0.01),
        jitter_prob=config.get("jitter_prob", 0.5),
        scaling_range=config.get("scaling_range", [0.95, 1.05]),
        scaling_prob=config.get("scaling_prob", 0.5),
        time_warp=config.get("time_warp", False),
        time_warp_sigma=config.get("time_warp_sigma", 0.2),
        time_warp_knots=config.get("time_warp_knots", 4),
        magnitude_warp=config.get("magnitude_warp", False),
        magnitude_warp_sigma=config.get("magnitude_warp_sigma", 0.2),
        magnitude_warp_knots=config.get("magnitude_warp_knots", 4),
        window_slice=config.get("window_slice", False),
        window_slice_ratio=config.get("window_slice_ratio", 0.9),
        rotation=config.get("rotation", False),
        rotation_max_angle=config.get("rotation_max_angle", 15.0),
        permutation=config.get("permutation", False),
        permutation_segments=config.get("permutation_segments", 4),
        seed=config.get("seed"),
    )


if __name__ == "__main__":
    # Test augmentation
    logger.info("Testing time-series augmentation...")

    # Create dummy data
    batch_size = 4
    seq_len = 2048
    n_channels = 13

    X = np.random.randn(batch_size, seq_len, n_channels).astype(np.float32)
    y = np.random.randint(0, 25, batch_size)

    # Create augmenter
    augmenter = TimeSeriesAugmenter(
        jitter_std=0.01,
        jitter_prob=0.8,
        scaling_prob=0.8,
        time_warp=True,
        rotation=True,
        seed=42,
    )

    # Apply augmentation
    X_aug, y_aug = augmenter.augment(X, y)

    logger.info(f"Original shape: {X.shape}")
    logger.info(f"Augmented shape: {X_aug.shape}")
    logger.info(f"Mean change: {np.abs(X.mean() - X_aug.mean()):.6f}")
    logger.info(f"Std change: {np.abs(X.std() - X_aug.std()):.6f}")

    # Test MixUp
    mixup = MixUp(alpha=0.2)
    y_onehot = np.eye(25)[y]
    X_mixed, y_mixed = mixup.mixup(X, y_onehot)

    logger.info(f"MixUp shape: {X_mixed.shape}")
    logger.info("✓ Augmentation test passed!")
