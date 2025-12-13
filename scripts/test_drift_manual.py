#!/usr/bin/env python3
"""
Manual test script for drift monitoring and metrics API.

This script demonstrates how to:
1. Create a drift monitor with sample data
2. Check for drift in new batches
3. Update the metrics API state
4. Test the FastAPI endpoints

Run this script after starting the metrics API server:
    uvicorn src.api.metrics:app --host 0.0.0.0 --port 8000

Then run this script:
    python scripts/test_drift_manual.py
"""

import time

import numpy as np
import requests

from src.api.metrics import update_component_status, update_drift_state
from src.monitor.drift import DriftMonitor

# API base URL
API_BASE_URL = "http://localhost:8000"


def test_drift_monitoring():
    """Test drift monitoring with synthetic data."""
    print("=" * 60)
    print("Testing Drift Monitoring")
    print("=" * 60)

    # Create baseline data (normal distribution)
    np.random.seed(42)
    baseline = np.random.normal(0, 1, 1000)
    print(f"Baseline: mean={baseline.mean():.3f}, std={baseline.std():.3f}")

    # Create drift monitor
    monitor = DriftMonitor(
        baseline=baseline,
        feature_name="vibration_rms",
        psi_threshold=0.25,
        kl_threshold=0.5,
    )
    print(f"Created monitor for feature: {monitor.feature_name}")
    print(f"Thresholds: PSI={monitor.psi_threshold}, KL={monitor.kl_threshold}")
    print()

    # Test 1: No drift (similar distribution)
    print("Test 1: Checking similar distribution (no drift expected)...")
    current_no_drift = np.random.normal(0.1, 1, 1000)
    result = monitor.check(current_no_drift)
    print(f"  PSI: {result.psi:.4f}")
    print(f"  KL Divergence: {result.kl_divergence:.4f}")
    print(f"  Drift detected: {result.has_drift}")
    print()

    # Test 2: Drift detected (different distribution)
    print("Test 2: Checking different distribution (drift expected)...")
    current_with_drift = np.random.normal(3, 1, 1000)
    result = monitor.check(current_with_drift)
    print(f"  PSI: {result.psi:.4f}")
    print(f"  KL Divergence: {result.kl_divergence:.4f}")
    print(f"  Drift detected: {result.has_drift}")
    print()

    return result


def test_metrics_api():
    """Test metrics API endpoints."""
    print("=" * 60)
    print("Testing Metrics API Endpoints")
    print("=" * 60)

    try:
        # Test /health endpoint
        print("\n1. Testing /health endpoint...")
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"   Status: {data['status']}")
            print(f"   Service: {data['service']} v{data['version']}")
            print(f"   Components: {data['components']}")
        else:
            print(f"   Error: Status code {response.status_code}")

        # Test /metrics endpoint
        print("\n2. Testing /metrics endpoint...")
        response = requests.get(f"{API_BASE_URL}/metrics", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"   Healthy: {data['healthy']}")
            print(f"   Drift: {data['drift']}")
            print(f"   Components: {data['components']}")
        else:
            print(f"   Error: Status code {response.status_code}")

    except requests.exceptions.ConnectionError:
        print("\n   ERROR: Could not connect to API server.")
        print("   Make sure the server is running:")
        print("   uvicorn src.api.metrics:app --host 0.0.0.0 --port 8000")
        return False

    return True


def test_integration():
    """Test integration: drift monitoring -> API updates -> endpoint checks."""
    print("=" * 60)
    print("Testing Integration")
    print("=" * 60)

    # Create monitor and check drift
    np.random.seed(42)
    baseline = np.random.normal(0, 1, 1000)
    monitor = DriftMonitor(
        baseline=baseline,
        feature_name="temperature",
        psi_threshold=0.25,
        kl_threshold=0.5,
    )

    # Simulate drift detection
    current = np.random.normal(4, 1, 1000)
    result = monitor.check(current)

    # Update API state
    print("\nUpdating drift state in API...")
    update_drift_state(result)
    print(f"  Feature: {result.feature}")
    print(f"  PSI: {result.psi:.4f}")
    print(f"  KL: {result.kl_divergence:.4f}")
    print(f"  Has drift: {result.has_drift}")

    # Update component statuses
    print("\nUpdating component statuses...")
    update_component_status("ingestion", "ok")
    update_component_status("validator", "ok")
    update_component_status("fl_server", "degraded")

    # Wait a moment for state to update
    time.sleep(0.5)

    # Check metrics endpoint
    try:
        print("\nChecking /metrics endpoint...")
        response = requests.get(f"{API_BASE_URL}/metrics", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"  Healthy: {data['healthy']}")
            print(f"  Drift feature: {data['drift']['feature']}")
            print(f"  Drift detected: {data['drift']['has_drift']}")
            print(f"  Components: {data['components']}")
        else:
            print(f"  Error: Status code {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("  ERROR: Could not connect to API server.")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("PQ-FedPredict Drift Monitoring - Manual Test Script")
    print("=" * 60 + "\n")

    # Test drift monitoring (doesn't require API server)
    test_drift_monitoring()

    # Test metrics API (requires API server)
    print("\n")
    api_available = test_metrics_api()

    # Test integration if API is available
    if api_available:
        print("\n")
        test_integration()

    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60 + "\n")
