"""
Drift Manager for Ingestion Validator.

This module manages drift monitoring for validated sensor data. It extracts features
from validated records, maintains DriftMonitor instances for each feature combination,
and sends drift results to the metrics API.

Features are identified by the combination of:
- machine_id_mask
- sensor_type
- subsystem
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

# Try to import DriftMonitor from src/monitor/drift
# If not available, we'll use HTTP requests to metrics API
try:
    # Add parent directory to path to access src module
    parent_dir = Path(__file__).resolve().parents[2]
    if str(parent_dir) not in sys.path:
        sys.path.insert(0, str(parent_dir))
    from src.monitor.drift import DriftMonitor, DriftResult
    DRIFT_AVAILABLE = True
except ImportError:
    # Fallback bindings keep type annotations resolvable even when import fails
    DriftMonitor = None  # type: ignore[assignment]
    DriftResult = None  # type: ignore[assignment]
    DRIFT_AVAILABLE = False
    logging.warning(
        "Could not import DriftMonitor/DriftResult from src.monitor.drift. "
        "Drift monitoring will be disabled. Make sure the project root is in PYTHONPATH."
    )

from app.config import settings

logger = logging.getLogger(__name__)


class DriftManager:
    """
    Manages drift monitoring for multiple features from validated sensor data.

    This class:
    1. Extracts features from validated records
    2. Maintains DriftMonitor instances for each feature combination
    3. Checks drift for incoming batches
    4. Sends results to metrics API
    """

    def __init__(
        self,
        enabled: bool = True,
        metrics_api_url: Optional[str] = None,
        psi_threshold: float = 0.25,
        kl_threshold: float = 0.5,
        baseline_data_path: Optional[str] = None,
        min_baseline_samples: int = 100,
        mlflow_enabled: bool = False,
        mlflow_tracking_uri: Optional[str] = None,
    ):
        """
        Initialize drift manager.

        Args:
            enabled: Whether drift monitoring is enabled
            metrics_api_url: URL of metrics API endpoint (default from config)
            psi_threshold: PSI threshold for drift detection
            kl_threshold: KL divergence threshold for drift detection
            baseline_data_path: Path to baseline data directory (optional)
            min_baseline_samples: Minimum number of samples needed for baseline
        """
        self.enabled = enabled and DRIFT_AVAILABLE
        self.metrics_api_url = metrics_api_url or getattr(
            settings, "METRICS_API_URL", "http://metrics-api:8000"
        )
        self.psi_threshold = psi_threshold
        self.kl_threshold = kl_threshold
        self.baseline_data_path = baseline_data_path
        self.min_baseline_samples = min_baseline_samples
        # Keep MLflow specific knobs so drift logging can be toggled and pointed elsewhere
        self.mlflow_enabled = mlflow_enabled
        self.mlflow_tracking_uri = (
            mlflow_tracking_uri
            or getattr(settings, "MLFLOW_TRACKING_URI", "http://mlflow:5000")
        )

        # Dictionary to store DriftMonitor instances
        # Key: (machine_id_mask, sensor_type, subsystem)
        # Value: DriftMonitor instance
        self.monitors: Dict[Tuple[str, str, str], DriftMonitor] = {}

        # Dictionary to store baseline data for each feature
        # Key: (machine_id_mask, sensor_type, subsystem)
        # Value: List of baseline values
        self.baselines: Dict[Tuple[str, str, str], List[float]] = {}

        if not self.enabled:
            logger.info("Drift monitoring is disabled")
        else:
            logger.info(
                f"DriftManager initialized with PSI threshold={psi_threshold}, "
                f"KL threshold={kl_threshold}"
            )

    def _get_feature_key(self, record: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
        """
        Extract feature key from a validated record.

        Args:
            record: Validated sensor record

        Returns:
            Tuple of (machine_id_mask, sensor_type, subsystem) or None if missing fields
        """
        machine_id = record.get("machine_id_mask")
        sensor_type = record.get("sensor_type")
        subsystem = record.get("subsystem")

        if not all([machine_id, sensor_type, subsystem]):
            return None

        return (str(machine_id), str(sensor_type), str(subsystem))

    def _get_feature_name(self, key: Tuple[str, str, str]) -> str:
        """Generate feature name from feature key."""
        machine_id, sensor_type, subsystem = key
        return f"{machine_id}_{sensor_type}_{subsystem}"

    def _ensure_monitor(self, feature_key: Tuple[str, str, str]) -> bool:
        """
        Ensure a DriftMonitor exists for the given feature key.

        If baseline data is available, creates the monitor. Otherwise, collects
        baseline data until minimum samples are reached.

        Args:
            feature_key: Feature key tuple

        Returns:
            True if monitor is ready, False if still collecting baseline
        """
        if feature_key in self.monitors:
            return True

        # Check if we have enough baseline data
        baseline_values = self.baselines.get(feature_key, [])

        if len(baseline_values) < self.min_baseline_samples:
            # Not enough baseline data yet
            return False

        # Create monitor with baseline data
        baseline_array = np.array(baseline_values, dtype=float)
        feature_name = self._get_feature_name(feature_key)

        try:
            monitor = DriftMonitor(
                baseline=baseline_array,
                feature_name=feature_name,
                psi_threshold=self.psi_threshold,
                kl_threshold=self.kl_threshold,
            )
            self.monitors[feature_key] = monitor
            logger.info(
                f"Created DriftMonitor for feature '{feature_name}' "
                f"with {len(baseline_values)} baseline samples"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to create DriftMonitor for {feature_name}: {e}")
            return False

    def _load_baseline_from_file(self, feature_key: Tuple[str, str, str]) -> bool:
        """
        Load baseline data from file if baseline_data_path is configured.

        Args:
            feature_key: Feature key tuple

        Returns:
            True if baseline was loaded, False otherwise
        """
        if not self.baseline_data_path:
            return False

        baseline_path = Path(self.baseline_data_path)
        if not baseline_path.exists():
            return False

        feature_name = self._get_feature_name(feature_key)
        baseline_file = baseline_path / f"{feature_name}_baseline.npy"

        if baseline_file.exists():
            try:
                baseline_array = np.load(str(baseline_file))
                self.baselines[feature_key] = baseline_array.tolist()
                logger.info(
                    f"Loaded baseline for '{feature_name}' from {baseline_file} "
                    f"({len(baseline_array)} samples)"
                )
                return True
            except Exception as e:
                logger.error(f"Failed to load baseline from {baseline_file}: {e}")

        return False

    def _send_to_metrics_api(self, result: DriftResult) -> bool:
        """
        Send drift result to metrics API via HTTP POST.

        Args:
            result: DriftResult instance

        Returns:
            True if successful, False otherwise
        """
        url = f"{self.metrics_api_url}/update_drift_state"
        drift_dict = result.to_dict()

        try:
            response = requests.post(url, json=drift_dict, timeout=5)
            response.raise_for_status()
            logger.debug(f"Sent drift result to metrics API: {result.feature}")
            return True
        except requests.exceptions.RequestException as e:
            logger.warning(f"Failed to send drift result to metrics API: {e}")
            return False

    def log_drift_to_mlflow(self, result: DriftResult) -> None:
        """Log drift metrics to MLflow per feature without impacting drift checks."""
        # Respect both drift and MLflow toggles so we do not emit runs when disabled
        if not (self.enabled and self.mlflow_enabled):
            return

        feature_name = result.feature
        if not feature_name:
            return

        try:
            import mlflow  # Local import so service works even if MLflow is missing
        except ImportError:
            logger.debug("MLflow not installed; skipping drift logging")
            return

        try:
            # Point MLflow client to configured tracking server for drift logs
            mlflow.set_tracking_uri(self.mlflow_tracking_uri)

            # Build dynamic experiment/run names based on machine/feature breakdown
            machine_id = feature_name.split("_", 1)[0]
            experiment_name = f"Drift / Machine_{machine_id}"
            run_name = f"Sensor_{feature_name}"

            mlflow.set_experiment(experiment_name)

            # Start a short-lived run so every feature update is isolated and auditable
            with mlflow.start_run(run_name=run_name):
                current_ts = datetime.utcnow().timestamp()

                # Log essential drift metrics and thresholds for downstream alerting
                mlflow.log_metric("psi", float(result.psi))
                mlflow.log_metric("kl_divergence", float(result.kl_divergence))
                mlflow.log_metric("has_drift", int(result.has_drift))
                mlflow.log_metric("psi_threshold", float(result.psi_threshold))
                mlflow.log_metric("kl_threshold", float(result.kl_threshold))
                mlflow.log_metric("timestamp", current_ts)

        except Exception as exc:  # noqa: BLE001
            # Catch MLflow runtime issues (e.g., server down) so drift loop keeps running
            logger.warning(
                f"Failed to log drift metrics for '{feature_name}' to MLflow: {exc}"
            )

    def process_valid_records(self, valid_records: List[Dict[str, Any]]) -> None:
        """
        Process validated records for drift monitoring.

        This method:
        1. Extracts features from records
        2. Groups values by feature
        3. Checks drift for each feature
        4. Sends results to metrics API

        Args:
            valid_records: List of validated sensor records
        """
        if not self.enabled:
            return

        if not valid_records:
            return

        # Group records by feature key
        feature_groups: Dict[Tuple[str, str, str], List[float]] = {}

        for record in valid_records:
            feature_key = self._get_feature_key(record)
            if feature_key is None:
                continue

            value = record.get("value")
            if value is None:
                continue

            try:
                float_value = float(value)
            except (ValueError, TypeError):
                continue

            if feature_key not in feature_groups:
                feature_groups[feature_key] = []
            feature_groups[feature_key].append(float_value)

        # Process each feature group
        for feature_key, values in feature_groups.items():
            if not values:
                continue

            # Load baseline from file if not already loaded
            if feature_key not in self.baselines:
                self._load_baseline_from_file(feature_key)

            # If still no baseline, collect baseline data
            if feature_key not in self.baselines:
                self.baselines[feature_key] = []

            baseline = self.baselines[feature_key]

            # If we don't have enough baseline samples yet, add to baseline
            if len(baseline) < self.min_baseline_samples:
                baseline.extend(values)
                feature_name = self._get_feature_name(feature_key)
                logger.debug(
                    f"Collecting baseline for '{feature_name}': "
                    f"{len(baseline)}/{self.min_baseline_samples} samples"
                )
                continue

            # Ensure monitor exists
            if not self._ensure_monitor(feature_key):
                continue

            # Check drift
            monitor = self.monitors[feature_key]
            current_array = np.array(values, dtype=float)

            try:
                result = monitor.check(current_array)

                # Send to metrics API
                self._send_to_metrics_api(result)

                # Mirror drift output to MLflow for historical tracking
                self.log_drift_to_mlflow(result)

                # Log drift detection
                if result.has_drift:
                    logger.warning(
                        f"Drift detected for '{result.feature}': "
                        f"PSI={result.psi:.4f}, KL={result.kl_divergence:.4f}"
                    )

            except Exception as e:
                logger.error(f"Error checking drift for {feature_key}: {e}")


# Global instance (will be initialized in main.py)
_drift_manager: Optional[DriftManager] = None


def get_drift_manager() -> Optional[DriftManager]:
    """Get the global DriftManager instance."""
    return _drift_manager


def initialize_drift_manager(**kwargs) -> DriftManager:
    """
    Initialize the global DriftManager instance.

    Args:
        **kwargs: Arguments to pass to DriftManager constructor

    Returns:
        Initialized DriftManager instance
    """
    global _drift_manager
    _drift_manager = DriftManager(**kwargs)
    return _drift_manager
