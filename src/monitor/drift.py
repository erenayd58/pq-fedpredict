"""
Drift monitoring module for PQ-FedPredict.

This module provides drift detection capabilities using Population Stability Index (PSI)
and Kullback-Leibler (KL) divergence metrics. It includes a DriftMonitor class that
can track distribution shifts in feature data over time, comparing current batches
against a baseline distribution.

The module is designed to be used by data ingestion pipelines, RS-485 bridges, or
other components that need to detect when incoming data distributions deviate from
expected patterns.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import numpy as np

# Module-level logger for drift monitoring
logger = logging.getLogger(__name__)

# Small epsilon constant to prevent numerical issues in probability calculations
_EPS = 1e-6


def _to_probs(
    values: np.ndarray, bins: int, value_range=None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert numeric values to a probability distribution using histogram binning.

    This helper function builds a safe probability distribution from numeric values
    suitable for PSI and KL divergence calculations. It handles edge cases like
    empty histograms and ensures probabilities are properly normalized.

    Args:
        values: Input numeric array to convert to probabilities
        bins: Number of histogram bins to use
        value_range: Optional tuple (min, max) to define bin range.
            If None, inferred from data.

    Returns:
        Tuple of (probability_vector, bin_edges) where:
        - probability_vector: Normalized probabilities summing to 1.0
        - bin_edges: Array of bin edge values from np.histogram
    """
    # Compute histogram counts over the specified bins
    counts, bin_edges = np.histogram(values, bins=bins, range=value_range)

    # Convert counts to probabilities by normalizing by the sum
    total = counts.sum()

    # If all counts are zero (empty histogram), fall back to uniform distribution
    if total == 0:
        probs = np.ones(bins) / bins
    else:
        probs = counts.astype(float) / total

    # Clip probabilities to be within [epsilon, 1.0] to avoid log(0) issues
    probs = np.clip(probs, _EPS, 1.0)

    # Renormalize so probabilities sum to exactly 1.0
    probs = probs / probs.sum()

    return probs, bin_edges


def compute_psi(baseline, current, bins=10, value_range=None) -> float:
    """
    Compute Population Stability Index (PSI) between baseline and current distributions.

    PSI measures how much the distribution of current data has shifted compared to
    a baseline distribution. It is widely used for detecting population drift in
    production ML systems. A PSI value above 0.25 typically indicates significant drift.

    Formula: PSI = sum((P_i - Q_i) * log(P_i / Q_i)) over all bins i
    where P is the baseline distribution and Q is the current distribution.

    Args:
        baseline: Reference values (1D numeric array-like) representing
            the baseline distribution
        current: Current values (1D numeric array-like) to compare against baseline
        bins: Number of histogram bins to use (default: 10)
        value_range: Optional tuple (min, max) to define bin range.
            If None, inferred from both arrays.

    Returns:
        PSI value as a float. Higher values indicate more drift.

    Raises:
        ValueError: If baseline or current arrays are empty
    """
    # Convert inputs to numpy arrays with float dtype
    baseline = np.asarray(baseline, dtype=float)
    current = np.asarray(current, dtype=float)

    # Validate that arrays are not empty
    if len(baseline) == 0 or len(current) == 0:
        raise ValueError("baseline and current cannot be empty.")

    # If value_range not provided, compute from combined data
    if value_range is None:
        combined = np.concatenate([baseline, current])
        vmin, vmax = combined.min(), combined.max()

        # If all values are identical, distributions are effectively the same
        if vmin == vmax:
            return 0.0

        value_range = (vmin, vmax)

    # Compute reference probability distribution from baseline
    ref_probs, bin_edges = _to_probs(baseline, bins=bins, value_range=value_range)

    # Compute histogram for current data using the same bin edges
    current_counts, _ = np.histogram(current, bins=bin_edges)
    total_current = current_counts.sum()

    # Normalize current counts to probabilities
    if total_current == 0:
        cur_probs = np.ones(len(ref_probs)) / len(ref_probs)
    else:
        cur_probs = current_counts.astype(float) / total_current

    # Clip and renormalize current probabilities
    cur_probs = np.clip(cur_probs, _EPS, 1.0)
    cur_probs = cur_probs / cur_probs.sum()

    # Compute PSI: sum over bins of (P_i - Q_i) * log(P_i / Q_i)
    # Avoid log(0) by ensuring probabilities are >= epsilon
    psi = np.sum((ref_probs - cur_probs) * np.log(ref_probs / cur_probs))

    return float(psi)


def compute_kl_divergence(baseline, current, bins=50, value_range=None) -> float:
    """
    Compute Kullback-Leibler (KL) divergence between baseline and current distributions.

    KL divergence measures how different the current distribution Q is from the
    baseline distribution P. It quantifies the information lost when using Q to
    approximate P. Higher values indicate greater divergence between distributions.

    Formula: KL(P||Q) = sum(P_i * log(P_i / Q_i)) over all bins i
    where P is the baseline distribution and Q is the current distribution.

    Args:
        baseline: Reference values (1D numeric array-like) representing distribution P
        current: Current values (1D numeric array-like) representing distribution Q
        bins: Number of histogram bins to use (default: 50 for finer resolution)
        value_range: Optional tuple (min, max) to define bin range.
            If None, inferred from both arrays.

    Returns:
        KL divergence value as a float. Higher values indicate more divergence.

    Raises:
        ValueError: If baseline or current arrays are empty
    """
    # Convert inputs to numpy arrays with float dtype
    baseline = np.asarray(baseline, dtype=float)
    current = np.asarray(current, dtype=float)

    # Validate that arrays are not empty
    if len(baseline) == 0 or len(current) == 0:
        raise ValueError("baseline and current cannot be empty.")

    # If value_range not provided, compute from combined data
    if value_range is None:
        combined = np.concatenate([baseline, current])
        vmin, vmax = combined.min(), combined.max()

        # If all values are identical, distributions are effectively the same
        if vmin == vmax:
            return 0.0

        value_range = (vmin, vmax)

    # Compute baseline distribution P
    p_probs, bin_edges = _to_probs(baseline, bins=bins, value_range=value_range)

    # Compute current distribution Q using the same bin edges
    current_counts, _ = np.histogram(current, bins=bin_edges)
    total_current = current_counts.sum()

    # Normalize current counts to probabilities
    if total_current == 0:
        q_probs = np.ones(len(p_probs)) / len(p_probs)
    else:
        q_probs = current_counts.astype(float) / total_current

    # Clip and renormalize Q probabilities
    q_probs = np.clip(q_probs, _EPS, 1.0)
    q_probs = q_probs / q_probs.sum()

    # Compute KL divergence: sum(P_i * log(P_i / Q_i))
    # This measures how much information is lost when using Q to approximate P
    kl_div = np.sum(p_probs * np.log(p_probs / q_probs))

    return float(kl_div)


@dataclass
class DriftResult:
    """
    Result of a drift check operation.

    This class wraps the result of a drift check in a convenient and JSON-serializable
    form. It includes the computed metrics (PSI and KL divergence), thresholds used,
    and a boolean flag indicating whether drift was detected.
    """

    feature: Optional[str]
    psi: float
    kl_divergence: float
    psi_threshold: float
    kl_threshold: float

    @property
    def has_drift(self) -> bool:
        """
        Check if drift was detected based on thresholds.

        Returns:
            True if PSI >= psi_threshold OR KL divergence >= kl_threshold,
            False otherwise
        """
        return self.psi >= self.psi_threshold or self.kl_divergence >= self.kl_threshold

    def to_dict(self) -> Dict[str, Union[float, str, bool]]:
        """
        Convert drift result to a dictionary for JSON serialization.

        Returns:
            Dictionary with keys: "feature", "psi", "kl_divergence", "psi_threshold",
            "kl_threshold", "has_drift"
        """
        return {
            "feature": self.feature,
            "psi": self.psi,
            "kl_divergence": self.kl_divergence,
            "psi_threshold": self.psi_threshold,
            "kl_threshold": self.kl_threshold,
            "has_drift": self.has_drift,
        }


class DriftMonitor:
    """
    Monitor drift for a single feature against a fixed baseline distribution.

    This class encapsulates the logic of computing drift metrics for incoming batches
    of data. It maintains a baseline distribution and compares new data against it
    using PSI and KL divergence metrics. When drift is detected, it logs warnings
    for alerting purposes.

    Example usage (commented for reference):
        # Load baseline data from a reference period
        baseline = np.load("baseline_vibration.npy")

        # Create a monitor for a specific feature
        monitor = DriftMonitor(
            baseline=baseline,
            feature_name="vibration_rms",
            psi_threshold=0.25,
            kl_threshold=0.5
        )

        # When a new batch arrives, check for drift
        current_batch = np.array([...])  # New data values
        result = monitor.check(current_batch)

        # The result contains metrics and drift status
        if result.has_drift:
            # Handle drift detection (e.g., alert, retrain model, etc.)
            pass

        # Access the last result
        last_result = monitor.last_result
    """

    def __init__(
        self,
        baseline: np.ndarray,
        feature_name: Optional[str] = None,
        psi_threshold: float = 0.25,
        kl_threshold: float = 0.5,
        bins_psi: int = 10,
        bins_kl: int = 50,
    ):
        """
        Initialize a drift monitor with a baseline distribution.

        Args:
            baseline: Reference distribution (numpy array or array-like)
                to compare against
            feature_name: Optional name of the feature being monitored (for logging)
            psi_threshold: PSI threshold for drift detection (default: 0.25)
            kl_threshold: KL divergence threshold for drift detection (default: 0.5)
            bins_psi: Number of bins to use for PSI calculation (default: 10)
            bins_kl: Number of bins to use for KL divergence calculation (default: 50)

        Raises:
            ValueError: If baseline array is empty
        """
        # Convert baseline to numpy array
        baseline = np.asarray(baseline, dtype=float)

        # Validate baseline is not empty
        if len(baseline) == 0:
            raise ValueError("Baseline cannot be empty.")

        # Store configuration parameters
        self.baseline = baseline
        self.feature_name = feature_name
        self.psi_threshold = psi_threshold
        self.kl_threshold = kl_threshold
        self.bins_psi = bins_psi
        self.bins_kl = bins_kl

        # Initialize last result tracker
        self._last_result: Optional[DriftResult] = None

    def check(self, current: np.ndarray) -> DriftResult:
        """
        Check for drift in current data compared to baseline.

        This method computes PSI and KL divergence metrics, creates a DriftResult,
        and logs warnings if drift is detected. The result is stored as the last
        result and can be accessed via the last_result property.

        Args:
            current: Current data values (numpy array or array-like) to check for drift

        Returns:
            DriftResult instance containing metrics, thresholds, and drift status
        """
        # Convert current to numpy array
        current = np.asarray(current, dtype=float)

        # Compute PSI using configured bin count
        psi = compute_psi(
            baseline=self.baseline,
            current=current,
            bins=self.bins_psi,
            value_range=None,
        )

        # Compute KL divergence using configured bin count
        kl_div = compute_kl_divergence(
            baseline=self.baseline, current=current, bins=self.bins_kl, value_range=None
        )

        # Create drift result with computed metrics
        result = DriftResult(
            feature=self.feature_name,
            psi=psi,
            kl_divergence=kl_div,
            psi_threshold=self.psi_threshold,
            kl_threshold=self.kl_threshold,
        )

        # Store result for later access
        self._last_result = result

        # Log drift detection or absence of drift
        if result.has_drift:
            # Log warning with detailed information for debugging
            logger.warning(
                f"Drift detected for feature '{self.feature_name}': "
                f"PSI={psi:.4f} (threshold={self.psi_threshold}), "
                f"KL={kl_div:.4f} (threshold={self.kl_threshold})"
            )
        else:
            # Log info message indicating no drift detected
            logger.info(
                f"No drift detected for feature '{self.feature_name}': "
                f"PSI={psi:.4f}, KL={kl_div:.4f}"
            )

        return result

    @property
    def last_result(self) -> Optional[DriftResult]:
        """
        Get the result of the most recent drift check.

        Returns:
            DriftResult instance from the last check() call, or None if
            no check has been performed
        """
        return self._last_result


# Example usage (commented for reference only):
#
# Example 1: Monitoring vibration RMS feature from RS-485 bridge
# --------------------------------------------------------------------------
# import numpy as np
# from src.monitor.drift import DriftMonitor
# from src.api.metrics import update_drift_state
#
# # Load baseline data from a reference period (e.g., first week of production)
# baseline = np.load("baseline_vibration_rms.npy")
#
# # Create monitor with default thresholds
# monitor = DriftMonitor(
#     baseline=baseline,
#     feature_name="vibration_rms",
#     psi_threshold=0.25,  # PSI >= 0.25 indicates significant drift
#     kl_threshold=0.5     # KL >= 0.5 indicates significant divergence
# )
#
# # In your data ingestion loop (e.g., RS-485 bridge or ingestion-validator):
# while True:
#     # Receive new batch of data
#     current_batch = receive_batch()  # Your data acquisition function
#     vibration_values = current_batch["vibration_rms"]
#
#     # Check for drift
#     result = monitor.check(vibration_values)
#
#     # Update metrics API state (so /metrics endpoint reflects latest drift)
#     update_drift_state(result)
#
#     # Handle drift if detected
#     if result.has_drift:
#         # Optionally trigger alerts, model retraining, or other actions
#         send_alert(f"Drift detected in {result.feature}")
#
#
# Example 2: Monitoring multiple features
# --------------------------------------------------------------------------
# # Create separate monitors for different features
# temp_monitor = DriftMonitor(
#     np.load("baseline_temp.npy"), feature_name="temperature"
# )
# pressure_monitor = DriftMonitor(
#     np.load("baseline_pressure.npy"), feature_name="pressure"
# )
#
# # Check each feature independently
# temp_result = temp_monitor.check(new_temp_values)
# pressure_result = pressure_monitor.check(new_pressure_values)
#
# # Update system state with the most critical drift
# if temp_result.has_drift or pressure_result.has_drift:
#     if temp_result.has_drift:
#         update_drift_state(temp_result)
#     elif pressure_result.has_drift:
#         update_drift_state(pressure_result)
