"""
FastAPI metrics and health service for PQ-FedPredict.

This module exposes a small FastAPI application that returns system health and drift
metrics via REST endpoints. It provides /health and /metrics endpoints that can be
used for monitoring, readiness/liveness checks, and external monitoring systems.

The service maintains an in-memory system state dictionary that can be updated by
other components (ingestion-validator, FL server, drift monitors) to reflect the
current operational status of the system.
"""

import logging
from datetime import datetime
from typing import Any, Dict

from fastapi import FastAPI, Body

from ..monitor.drift import DriftResult

# Module-level logger for metrics API
logger = logging.getLogger(__name__)

# FastAPI application instance
app = FastAPI(title="PQ-FedPredict Metrics API", version="0.1.0")

# Global system state dictionary
# This is a simple in-memory state which can be updated by other components
# to reflect current system status. In a production system, this might be
# backed by a database or distributed cache.
SYSTEM_STATE: Dict[str, Any] = {
    "service": "pq-fedpredict",
    "version": "0.1.0",
    "healthy": True,
    "last_update": None,
    "drift": None,
    "components": {
        "ingestion": "unknown",
        "validator": "unknown",
        "fl_server": "unknown",
    },
}


def update_drift_state(result: DriftResult) -> None:
    """
    Update system state with a new drift check result.

    This function should be called by drift monitoring components whenever a new
    drift check result is available. It updates the global SYSTEM_STATE so that
    the /metrics endpoint can reflect the latest drift status.

    The system is marked as unhealthy if drift is detected, and healthy otherwise.

    Args:
        result: DriftResult instance from a drift check operation

    Example usage (commented for reference):
        from src.monitor.drift import DriftMonitor
        from src.api.metrics import update_drift_state

        monitor = DriftMonitor(baseline_data, feature_name="vibration_rms")
        result = monitor.check(current_batch)
        update_drift_state(result)  # Updates SYSTEM_STATE for /metrics endpoint
    """
    # Store drift result as a dictionary in system state
    SYSTEM_STATE["drift"] = result.to_dict()

    # Mark system as unhealthy if drift is detected
    # Healthy means no drift detected
    SYSTEM_STATE["healthy"] = not result.has_drift

    # Update timestamp to current UTC time in ISO format
    SYSTEM_STATE["last_update"] = datetime.utcnow().isoformat() + "Z"

    # Log the updated drift state
    if result.has_drift:
        logger.warning(
            f"System drift state updated: drift detected for "
            f"feature '{result.feature}'. PSI={result.psi:.4f}, "
            f"KL={result.kl_divergence:.4f}"
        )
    else:
        logger.info(
            f"System drift state updated: no drift detected for "
            f"feature '{result.feature}'. PSI={result.psi:.4f}, "
            f"KL={result.kl_divergence:.4f}"
        )


def update_component_status(name: str, status: str) -> None:
    """
    Update the health status of a system component.

    This function can be used by ingestion-validator, FL server, or other
    microservices to report their health status to the metrics API. The status
    will be reflected in the /health and /metrics endpoints.

    Args:
        name: Component name (e.g., "ingestion", "validator", "fl_server")
        status: Status string (e.g., "ok", "degraded", "error", "unknown")

    Example usage (commented for reference):
        from src.api.metrics import update_component_status

        # In your ingestion-validator component:
        if ingestion_healthy:
            update_component_status("ingestion", "ok")
        else:
            update_component_status("ingestion", "degraded")

        # In your FL server component:
        update_component_status("fl_server", "ok")
    """
    # Update component status in system state
    if name in SYSTEM_STATE["components"]:
        SYSTEM_STATE["components"][name] = status
    else:
        # Allow adding new components dynamically
        SYSTEM_STATE["components"][name] = status

    # Update timestamp to current UTC time in ISO format
    SYSTEM_STATE["last_update"] = datetime.utcnow().isoformat() + "Z"

    # Log component status update
    logger.info(f"Component '{name}' status updated to '{status}'")


@app.get("/health")
async def health() -> Dict[str, Any]:
    """
    Health check endpoint for readiness/liveness probes.

    This endpoint provides a simple high-level health check, suitable for:
    - Kubernetes readiness/liveness probes
    - Load balancer health checks
    - External monitoring systems

    The endpoint returns "healthy" status if SYSTEM_STATE["healthy"] is True,
    otherwise "degraded". Component-level statuses are also included.

    Returns:
        Dictionary containing:
        - service: Service name
        - version: Service version
        - status: "healthy" or "degraded"
        - components: Dictionary of component statuses
        - last_update: ISO timestamp of last state update
    """
    # Determine overall status based on healthy flag
    status = "healthy" if SYSTEM_STATE["healthy"] else "degraded"

    # Return health information
    return {
        "service": SYSTEM_STATE["service"],
        "version": SYSTEM_STATE["version"],
        "status": status,
        "components": SYSTEM_STATE["components"],
        "last_update": SYSTEM_STATE["last_update"],
    }


@app.get("/metrics")
async def metrics() -> Dict[str, Any]:
    """
    Metrics endpoint providing detailed drift and system status information.

    This endpoint provides a JSON summary of drift metrics and component-level
    statuses. It includes PSI and KL divergence values, drift thresholds, and
    whether drift has been detected. This is useful for monitoring dashboards
    and alerting systems.

    Returns:
        Dictionary containing:
        - service: Service name
        - version: Service version
        - healthy: Boolean indicating overall system health
        - drift: Dictionary with drift metrics (or default if no drift check performed)
        - components: Dictionary of component statuses
        - last_update: ISO timestamp of last state update
    """
    # Retrieve drift state from system state
    drift = SYSTEM_STATE.get("drift")

    # If no drift check has been performed yet, return default drift dictionary
    if drift is None:
        drift = {
            "has_drift": False,
            "psi": None,
            "kl_divergence": None,
            "feature": None,
        }

    # Return comprehensive metrics information
    return {
        "service": SYSTEM_STATE["service"],
        "version": SYSTEM_STATE["version"],
        "healthy": SYSTEM_STATE["healthy"],
        "drift": drift,
        "components": SYSTEM_STATE["components"],
        "last_update": SYSTEM_STATE["last_update"],
    }


@app.post("/update_drift_state")
async def update_drift_state_endpoint(drift_data: Dict[str, Any] = Body(...)) -> Dict[str, str]:
    """
    HTTP endpoint to update drift state from external components.

    This endpoint allows external components (like ingestion-validator) to
    update the drift state via HTTP POST request. The drift_data should contain
    the same fields as DriftResult.to_dict().

    Args:
        drift_data: Dictionary containing drift result fields:
            - feature: Feature name (str or None)
            - psi: PSI value (float)
            - kl_divergence: KL divergence value (float)
            - psi_threshold: PSI threshold (float)
            - kl_threshold: KL threshold (float)
            - has_drift: Boolean indicating drift detection

    Returns:
        Dictionary with status message
    """
    # Create DriftResult from dictionary
    result = DriftResult(
        feature=drift_data.get("feature"),
        psi=float(drift_data.get("psi", 0.0)),
        kl_divergence=float(drift_data.get("kl_divergence", 0.0)),
        psi_threshold=float(drift_data.get("psi_threshold", 0.25)),
        kl_threshold=float(drift_data.get("kl_threshold", 0.5)),
    )

    # Update system state using existing function
    update_drift_state(result)

    return {"status": "ok", "message": "Drift state updated successfully"}


# Example usage (commented for reference only):
#
# Example 1: Running the FastAPI server
# --------------------------------------------------------------------------
# The server should be started externally using uvicorn, for example:
#
#   uvicorn src.api.metrics:app --host 0.0.0.0 --port 8000
#
# Or in Docker:
#   CMD ["uvicorn", "src.api.metrics:app", "--host", "0.0.0.0", "--port", "8000"]
#
#
# Example 2: Integrating drift monitoring with metrics API
# --------------------------------------------------------------------------
# import numpy as np
# from src.monitor.drift import DriftMonitor
# from src.api.metrics import update_drift_state, update_component_status
#
# # Initialize drift monitor
# baseline = np.load("baseline_vibration.npy")
# monitor = DriftMonitor(baseline, feature_name="vibration_rms")
#
# # In your data ingestion loop:
# while True:
#     # Get new batch of data
#     current_batch = receive_data()
#
#     # Check for drift
#     result = monitor.check(current_batch["vibration_rms"])
#
#     # Update metrics API with drift result
#     update_drift_state(result)
#
#     # Update component status
#     update_component_status("ingestion", "ok")
#
#     # The /metrics endpoint will now reflect the latest drift status
#
#
# Example 3: Component health reporting
# --------------------------------------------------------------------------
# # In your ingestion-validator component:
# from src.api.metrics import update_component_status
#
# try:
#     # Perform validation
#     validate_data(data)
#     update_component_status("validator", "ok")
# except Exception as e:
#     logger.error(f"Validation failed: {e}")
#     update_component_status("validator", "error")
#
# # In your FL server component:
# from src.api.metrics import update_component_status
#
# if fl_server_running:
#     update_component_status("fl_server", "ok")
# else:
#     update_component_status("fl_server", "degraded")
