"""
Unit tests for drift monitoring module.

Tests PSI computation, KL divergence computation, DriftMonitor class,
and DriftResult dataclass functionality.
"""

import numpy as np
import pytest

from src.monitor.drift import (DriftMonitor, DriftResult,
                               compute_kl_divergence, compute_psi)


class TestPSIComputation:
    """Test PSI (Population Stability Index) computation."""

    def test_psi_identical_distributions(self):
        """PSI should be 0 for identical distributions."""
        baseline = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        current = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        psi = compute_psi(baseline, current)
        assert psi == pytest.approx(0.0, abs=1e-6)

    def test_psi_similar_distributions(self):
        """PSI should be small for similar distributions."""
        baseline = np.random.normal(0, 1, 1000)
        current = np.random.normal(0.1, 1, 1000)
        psi = compute_psi(baseline, current)
        assert psi >= 0.0  # PSI is always non-negative
        assert psi < 0.1  # Small shift should result in small PSI

    def test_psi_different_distributions(self):
        """PSI should be larger for very different distributions."""
        baseline = np.random.normal(0, 1, 1000)
        current = np.random.normal(5, 1, 1000)  # Large shift
        psi = compute_psi(baseline, current)
        assert psi > 0.5  # Large shift should result in significant PSI

    def test_psi_empty_baseline_raises_error(self):
        """PSI computation should raise ValueError for empty baseline."""
        with pytest.raises(ValueError, match="cannot be empty"):
            compute_psi([], [1, 2, 3])

    def test_psi_empty_current_raises_error(self):
        """PSI computation should raise ValueError for empty current."""
        with pytest.raises(ValueError, match="cannot be empty"):
            compute_psi([1, 2, 3], [])

    def test_psi_constant_values(self):
        """PSI should be 0 when all values are identical."""
        baseline = np.array([5.0, 5.0, 5.0])
        current = np.array([5.0, 5.0, 5.0])
        psi = compute_psi(baseline, current)
        assert psi == pytest.approx(0.0, abs=1e-6)

    def test_psi_custom_bins(self):
        """PSI computation should work with custom bin counts."""
        baseline = np.random.normal(0, 1, 1000)
        current = np.random.normal(1, 1, 1000)
        psi_10 = compute_psi(baseline, current, bins=10)
        psi_20 = compute_psi(baseline, current, bins=20)
        # Both should be valid (non-negative)
        assert psi_10 >= 0.0
        assert psi_20 >= 0.0

    def test_psi_custom_range(self):
        """PSI computation should work with custom value range."""
        baseline = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        current = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
        psi = compute_psi(baseline, current, value_range=(0.0, 10.0))
        assert psi >= 0.0


class TestKLDivergence:
    """Test KL divergence computation."""

    def test_kl_identical_distributions(self):
        """KL divergence should be 0 for identical distributions."""
        baseline = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        current = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        kl = compute_kl_divergence(baseline, current)
        assert kl == pytest.approx(0.0, abs=1e-6)

    def test_kl_similar_distributions(self):
        """KL divergence should be small for similar distributions."""
        baseline = np.random.normal(0, 1, 1000)
        current = np.random.normal(0.1, 1, 1000)
        kl = compute_kl_divergence(baseline, current)
        assert kl >= 0.0  # KL divergence is always non-negative
        assert kl < 0.1  # Small shift should result in small KL

    def test_kl_different_distributions(self):
        """KL divergence should be larger for very different distributions."""
        baseline = np.random.normal(0, 1, 1000)
        current = np.random.normal(5, 1, 1000)  # Large shift
        kl = compute_kl_divergence(baseline, current)
        assert kl > 1.0  # Large shift should result in significant KL divergence

    def test_kl_empty_baseline_raises_error(self):
        """KL computation should raise ValueError for empty baseline."""
        with pytest.raises(ValueError, match="cannot be empty"):
            compute_kl_divergence([], [1, 2, 3])

    def test_kl_empty_current_raises_error(self):
        """KL computation should raise ValueError for empty current."""
        with pytest.raises(ValueError, match="cannot be empty"):
            compute_kl_divergence([1, 2, 3], [])

    def test_kl_constant_values(self):
        """KL divergence should be 0 when all values are identical."""
        baseline = np.array([5.0, 5.0, 5.0])
        current = np.array([5.0, 5.0, 5.0])
        kl = compute_kl_divergence(baseline, current)
        assert kl == pytest.approx(0.0, abs=1e-6)

    def test_kl_custom_bins(self):
        """KL computation should work with custom bin counts."""
        baseline = np.random.normal(0, 1, 1000)
        current = np.random.normal(1, 1, 1000)
        kl_50 = compute_kl_divergence(baseline, current, bins=50)
        kl_100 = compute_kl_divergence(baseline, current, bins=100)
        # Both should be valid (non-negative)
        assert kl_50 >= 0.0
        assert kl_100 >= 0.0


class TestDriftResult:
    """Test DriftResult dataclass."""

    def test_drift_result_no_drift(self):
        """DriftResult should correctly identify no drift."""
        result = DriftResult(
            feature="test_feature",
            psi=0.1,
            kl_divergence=0.2,
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        assert result.has_drift is False
        assert result.feature == "test_feature"

    def test_drift_result_psi_drift(self):
        """DriftResult should detect drift when PSI exceeds threshold."""
        result = DriftResult(
            feature="test_feature",
            psi=0.3,  # Above threshold 0.25
            kl_divergence=0.2,
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        assert result.has_drift is True

    def test_drift_result_kl_drift(self):
        """DriftResult should detect drift when KL exceeds threshold."""
        result = DriftResult(
            feature="test_feature",
            psi=0.1,
            kl_divergence=0.6,  # Above threshold 0.5
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        assert result.has_drift is True

    def test_drift_result_to_dict(self):
        """DriftResult.to_dict() should return proper dictionary."""
        result = DriftResult(
            feature="test_feature",
            psi=0.3,
            kl_divergence=0.4,
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        result_dict = result.to_dict()
        assert isinstance(result_dict, dict)
        assert result_dict["feature"] == "test_feature"
        assert result_dict["psi"] == 0.3
        assert result_dict["kl_divergence"] == 0.4
        assert result_dict["psi_threshold"] == 0.25
        assert result_dict["kl_threshold"] == 0.5
        assert result_dict["has_drift"] is True


class TestDriftMonitor:
    """Test DriftMonitor class."""

    def test_drift_monitor_init(self):
        """DriftMonitor should initialize correctly."""
        baseline = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        monitor = DriftMonitor(
            baseline=baseline,
            feature_name="test_feature",
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        assert monitor.feature_name == "test_feature"
        assert monitor.psi_threshold == 0.25
        assert monitor.kl_threshold == 0.5
        assert monitor.last_result is None

    def test_drift_monitor_empty_baseline_raises_error(self):
        """DriftMonitor should raise ValueError for empty baseline."""
        with pytest.raises(ValueError, match="Baseline cannot be empty"):
            DriftMonitor(baseline=[])

    def test_drift_monitor_check_no_drift(self):
        """DriftMonitor.check() should detect no drift for similar data."""
        baseline = np.random.normal(0, 1, 1000)
        monitor = DriftMonitor(
            baseline=baseline,
            feature_name="test_feature",
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        current = np.random.normal(0.1, 1, 1000)  # Small shift
        result = monitor.check(current)
        assert isinstance(result, DriftResult)
        assert result.feature == "test_feature"
        assert result.has_drift is False
        assert monitor.last_result == result

    def test_drift_monitor_check_with_drift(self):
        """DriftMonitor.check() should detect drift for different data."""
        baseline = np.random.normal(0, 1, 1000)
        monitor = DriftMonitor(
            baseline=baseline,
            feature_name="test_feature",
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        current = np.random.normal(5, 1, 1000)  # Large shift
        result = monitor.check(current)
        assert isinstance(result, DriftResult)
        assert result.has_drift is True
        assert monitor.last_result == result

    def test_drift_monitor_custom_thresholds(self):
        """DriftMonitor should work with custom thresholds."""
        baseline = np.random.normal(0, 1, 1000)
        monitor = DriftMonitor(
            baseline=baseline,
            feature_name="test_feature",
            psi_threshold=0.1,  # Lower threshold
            kl_threshold=0.2,  # Lower threshold
        )
        current = np.random.normal(0.5, 1, 1000)
        result = monitor.check(current)
        assert isinstance(result, DriftResult)
        assert result.psi_threshold == 0.1
        assert result.kl_threshold == 0.2

    def test_drift_monitor_custom_bins(self):
        """DriftMonitor should work with custom bin counts."""
        baseline = np.random.normal(0, 1, 1000)
        monitor = DriftMonitor(
            baseline=baseline,
            feature_name="test_feature",
            bins_psi=20,
            bins_kl=100,
        )
        current = np.random.normal(1, 1, 1000)
        result = monitor.check(current)
        assert isinstance(result, DriftResult)
        assert result.psi >= 0.0
        assert result.kl_divergence >= 0.0

    def test_drift_monitor_list_input(self):
        """DriftMonitor should accept list inputs, not just numpy arrays."""
        baseline = [1.0, 2.0, 3.0, 4.0, 5.0]
        monitor = DriftMonitor(baseline=baseline, feature_name="test")
        current = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = monitor.check(current)
        assert isinstance(result, DriftResult)
        assert result.psi == pytest.approx(0.0, abs=1e-6)

    def test_drift_monitor_multiple_checks(self):
        """DriftMonitor should track last result correctly across multiple checks."""
        baseline = np.random.normal(0, 1, 1000)
        monitor = DriftMonitor(baseline=baseline, feature_name="test")

        result1 = monitor.check(np.random.normal(0, 1, 1000))
        result2 = monitor.check(np.random.normal(5, 1, 1000))

        assert monitor.last_result == result2
        assert monitor.last_result != result1
