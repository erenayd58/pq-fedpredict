"""
Unit tests for metrics API module.

Tests FastAPI endpoints (/health, /metrics), system state updates,
and integration with drift monitoring.
"""

from datetime import datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.metrics import (SYSTEM_STATE, app, update_component_status,
                             update_drift_state)
from src.monitor.drift import DriftMonitor, DriftResult


@pytest.fixture
def client():
    """Create a test client for FastAPI app."""
    return TestClient(app)


@pytest.fixture
def reset_system_state():
    """Reset SYSTEM_STATE to initial values before each test."""
    original_state = SYSTEM_STATE.copy()
    SYSTEM_STATE.update(
        {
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
    )
    yield
    SYSTEM_STATE.update(original_state)


class TestHealthEndpoint:
    """Test /health endpoint."""

    def test_health_endpoint_returns_200(self, client, reset_system_state):
        """Health endpoint should return 200 status code."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_endpoint_structure(self, client, reset_system_state):
        """Health endpoint should return correct structure."""
        response = client.get("/health")
        data = response.json()
        assert "service" in data
        assert "version" in data
        assert "status" in data
        assert "components" in data
        assert "last_update" in data

    def test_health_endpoint_healthy_status(self, client, reset_system_state):
        """Health endpoint should return 'healthy' when system is healthy."""
        SYSTEM_STATE["healthy"] = True
        response = client.get("/health")
        data = response.json()
        assert data["status"] == "healthy"

    def test_health_endpoint_degraded_status(self, client, reset_system_state):
        """Health endpoint should return 'degraded' when system has drift."""
        SYSTEM_STATE["healthy"] = False
        response = client.get("/health")
        data = response.json()
        assert data["status"] == "degraded"

    def test_health_endpoint_components(self, client, reset_system_state):
        """Health endpoint should include component statuses."""
        response = client.get("/health")
        data = response.json()
        assert "components" in data
        assert isinstance(data["components"], dict)
        assert "ingestion" in data["components"]
        assert "validator" in data["components"]
        assert "fl_server" in data["components"]


class TestMetricsEndpoint:
    """Test /metrics endpoint."""

    def test_metrics_endpoint_returns_200(self, client, reset_system_state):
        """Metrics endpoint should return 200 status code."""
        response = client.get("/metrics")
        assert response.status_code == 200

    def test_metrics_endpoint_structure(self, client, reset_system_state):
        """Metrics endpoint should return correct structure."""
        response = client.get("/metrics")
        data = response.json()
        assert "service" in data
        assert "version" in data
        assert "healthy" in data
        assert "drift" in data
        assert "components" in data
        assert "last_update" in data

    def test_metrics_endpoint_no_drift(self, client, reset_system_state):
        """Metrics endpoint should return default drift dict when no check."""
        response = client.get("/metrics")
        data = response.json()
        assert data["drift"]["has_drift"] is False
        assert data["drift"]["psi"] is None
        assert data["drift"]["kl_divergence"] is None
        assert data["drift"]["feature"] is None

    def test_metrics_endpoint_with_drift(self, client, reset_system_state):
        """Metrics endpoint should return drift information when available."""
        # Create a drift result
        result = DriftResult(
            feature="test_feature",
            psi=0.3,
            kl_divergence=0.6,
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        update_drift_state(result)

        response = client.get("/metrics")
        data = response.json()
        assert data["drift"]["has_drift"] is True
        assert data["drift"]["psi"] == 0.3
        assert data["drift"]["kl_divergence"] == 0.6
        assert data["drift"]["feature"] == "test_feature"

    def test_metrics_endpoint_healthy_flag(self, client, reset_system_state):
        """Metrics endpoint should reflect healthy status correctly."""
        # No drift - should be healthy
        result = DriftResult(
            feature="test_feature",
            psi=0.1,
            kl_divergence=0.2,
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        update_drift_state(result)
        response = client.get("/metrics")
        assert response.json()["healthy"] is True

        # With drift - should be unhealthy
        result = DriftResult(
            feature="test_feature",
            psi=0.3,
            kl_divergence=0.6,
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        update_drift_state(result)
        response = client.get("/metrics")
        assert response.json()["healthy"] is False


class TestUpdateDriftState:
    """Test update_drift_state function."""

    def test_update_drift_state_no_drift(self, reset_system_state):
        """update_drift_state should update system state for no drift."""
        result = DriftResult(
            feature="test_feature",
            psi=0.1,
            kl_divergence=0.2,
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        update_drift_state(result)

        assert SYSTEM_STATE["drift"] is not None
        assert SYSTEM_STATE["healthy"] is True
        assert SYSTEM_STATE["drift"]["has_drift"] is False
        assert SYSTEM_STATE["last_update"] is not None

    def test_update_drift_state_with_drift(self, reset_system_state):
        """update_drift_state should update system state for drift detected."""
        result = DriftResult(
            feature="test_feature",
            psi=0.3,
            kl_divergence=0.6,
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        update_drift_state(result)

        assert SYSTEM_STATE["drift"] is not None
        assert SYSTEM_STATE["healthy"] is False
        assert SYSTEM_STATE["drift"]["has_drift"] is True
        assert SYSTEM_STATE["last_update"] is not None

    def test_update_drift_state_timestamp(self, reset_system_state):
        """update_drift_state should update timestamp."""
        result = DriftResult(
            feature="test_feature",
            psi=0.1,
            kl_divergence=0.2,
            psi_threshold=0.25,
            kl_threshold=0.5,
        )
        update_drift_state(result)

        timestamp = SYSTEM_STATE["last_update"]
        assert timestamp is not None
        assert timestamp.endswith("Z")  # Should be UTC format
        # Verify it's a valid ISO format
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))


class TestUpdateComponentStatus:
    """Test update_component_status function."""

    def test_update_component_status_existing(self, reset_system_state):
        """update_component_status should update existing component."""
        update_component_status("ingestion", "ok")
        assert SYSTEM_STATE["components"]["ingestion"] == "ok"
        assert SYSTEM_STATE["last_update"] is not None

    def test_update_component_status_new(self, reset_system_state):
        """update_component_status should add new component if not exists."""
        update_component_status("new_component", "degraded")
        assert SYSTEM_STATE["components"]["new_component"] == "degraded"

    def test_update_component_status_multiple(self, reset_system_state):
        """update_component_status should update multiple components."""
        update_component_status("ingestion", "ok")
        update_component_status("validator", "error")
        update_component_status("fl_server", "degraded")

        assert SYSTEM_STATE["components"]["ingestion"] == "ok"
        assert SYSTEM_STATE["components"]["validator"] == "error"
        assert SYSTEM_STATE["components"]["fl_server"] == "degraded"


class TestIntegration:
    """Integration tests combining drift monitoring and metrics API."""

    def test_full_workflow(self, client, reset_system_state):
        """Test complete workflow: monitor drift -> update state -> check metrics."""
        # Create baseline and monitor
        baseline = np.random.normal(0, 1, 1000)
        monitor = DriftMonitor(
            baseline=baseline,
            feature_name="vibration_rms",
            psi_threshold=0.25,
            kl_threshold=0.5,
        )

        # Check for drift with similar data (no drift expected)
        current_no_drift = np.random.normal(0.1, 1, 1000)
        result = monitor.check(current_no_drift)
        update_drift_state(result)

        # Check metrics endpoint
        response = client.get("/metrics")
        data = response.json()
        assert data["healthy"] is True
        assert data["drift"]["feature"] == "vibration_rms"
        assert data["drift"]["has_drift"] is False

        # Check for drift with different data (drift expected)
        current_with_drift = np.random.normal(5, 1, 1000)
        result = monitor.check(current_with_drift)
        update_drift_state(result)

        # Check metrics endpoint again
        response = client.get("/metrics")
        data = response.json()
        assert data["healthy"] is False
        assert data["drift"]["has_drift"] is True

    def test_component_status_updates(self, client, reset_system_state):
        """Test updating component statuses and checking health endpoint."""
        update_component_status("ingestion", "ok")
        update_component_status("validator", "ok")
        update_component_status("fl_server", "ok")

        response = client.get("/health")
        data = response.json()
        assert data["components"]["ingestion"] == "ok"
        assert data["components"]["validator"] == "ok"
        assert data["components"]["fl_server"] == "ok"
