"""
Tests for labeling utilities (taxonomy, timeline resolution, RUL computation).
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.utils.labeling import (
    compute_rul,
    extract_failure_time_from_timeline,
    get_subsystem_for_fault,
    is_healthy_label,
    load_fault_taxonomy,
    map_int_to_label_str,
    map_label_str_to_int,
    resolve_label_from_timeline,
    validate_timeline,
)


@pytest.fixture
def sample_taxonomy():
    """Sample fault taxonomy for testing."""
    return {
        "version": "2.2",
        "fault_labels": {
            "HEALTHY": 0,
            "F1": 1,
            "F2": 2,
            "F3": 3,
        },
        "subsystem_mapping": {
            "HEALTHY": None,
            "F1": "SPINDLE",
            "F2": "SPINDLE",
            "F3": "SPINDLE",
        },
        "aliases": {
            "healthy": "HEALTHY",
            "ok": "HEALTHY",
        },
    }


@pytest.fixture
def sample_timeline():
    """Sample timeline for testing."""
    return [[0.0, 10.0, "healthy"], [10.0, 180.0, "F1"]]


def test_load_fault_taxonomy(tmp_path):
    """Test loading fault taxonomy from JSON file."""
    # Create a temporary taxonomy file
    taxonomy_data = {"version": "2.2", "fault_labels": {"HEALTHY": 0, "F1": 1}}

    taxonomy_file = tmp_path / "test_taxonomy.json"
    with open(taxonomy_file, "w") as f:
        json.dump(taxonomy_data, f)

    # Load it
    loaded = load_fault_taxonomy(str(taxonomy_file))
    assert loaded["version"] == "2.2"
    assert loaded["fault_labels"]["HEALTHY"] == 0
    assert loaded["fault_labels"]["F1"] == 1


def test_map_label_str_to_int(sample_taxonomy):
    """Test mapping fault label strings to integers."""
    assert map_label_str_to_int("HEALTHY", sample_taxonomy) == 0
    assert map_label_str_to_int("F1", sample_taxonomy) == 1
    assert map_label_str_to_int("F2", sample_taxonomy) == 2

    # Test aliases
    assert map_label_str_to_int("healthy", sample_taxonomy) == 0
    assert map_label_str_to_int("ok", sample_taxonomy) == 0

    # Test case insensitivity
    assert map_label_str_to_int("f1", sample_taxonomy) == 1

    # Test unknown label
    with pytest.raises(KeyError):
        map_label_str_to_int("F99", sample_taxonomy)


def test_map_int_to_label_str(sample_taxonomy):
    """Test mapping integer class indices to fault labels."""
    assert map_int_to_label_str(0, sample_taxonomy) == "HEALTHY"
    assert map_int_to_label_str(1, sample_taxonomy) == "F1"
    assert map_int_to_label_str(2, sample_taxonomy) == "F2"

    # Test unknown index
    with pytest.raises(KeyError):
        map_int_to_label_str(99, sample_taxonomy)


def test_get_subsystem_for_fault(sample_taxonomy):
    """Test getting subsystem for a fault label."""
    assert get_subsystem_for_fault("F1", sample_taxonomy) == "SPINDLE"
    assert get_subsystem_for_fault("F2", sample_taxonomy) == "SPINDLE"
    assert get_subsystem_for_fault("HEALTHY", sample_taxonomy) is None


def test_is_healthy_label():
    """Test detecting healthy labels."""
    assert is_healthy_label("HEALTHY") is True
    assert is_healthy_label("healthy") is True
    assert is_healthy_label("NORMAL") is True
    assert is_healthy_label("ok") is True
    assert is_healthy_label("OK") is True

    assert is_healthy_label("F1") is False
    assert is_healthy_label("F2") is False


def test_resolve_label_from_timeline(sample_timeline):
    """Test resolving label at specific timestamps."""
    # Time before timeline start
    assert resolve_label_from_timeline(-5.0, sample_timeline) == "HEALTHY"

    # Time in first interval
    assert resolve_label_from_timeline(5.0, sample_timeline) == "healthy"
    assert resolve_label_from_timeline(9.9, sample_timeline) == "healthy"

    # Time in second interval
    assert resolve_label_from_timeline(10.0, sample_timeline) == "F1"
    assert resolve_label_from_timeline(100.0, sample_timeline) == "F1"
    assert resolve_label_from_timeline(179.9, sample_timeline) == "F1"

    # Time after timeline end (should use last label)
    assert resolve_label_from_timeline(200.0, sample_timeline) == "F1"


def test_resolve_label_from_timeline_empty():
    """Test resolving label from empty timeline."""
    result = resolve_label_from_timeline(50.0, [], default="UNKNOWN")
    assert result == "UNKNOWN"


def test_resolve_label_from_timeline_invalid():
    """Test error handling for invalid timeline format."""
    invalid_timeline = [
        [0.0, 10.0],  # Missing label
    ]

    with pytest.raises(ValueError):
        resolve_label_from_timeline(5.0, invalid_timeline)

    invalid_timeline2 = [
        ["invalid", "invalid", "label"],  # Non-numeric start/end
    ]

    with pytest.raises(ValueError):
        resolve_label_from_timeline(5.0, invalid_timeline2)


def test_extract_failure_time_from_timeline(sample_timeline):
    """Test extracting failure onset time from timeline."""
    t_fail = extract_failure_time_from_timeline(sample_timeline)
    assert t_fail == 10.0  # First non-healthy interval starts at 10.0


def test_extract_failure_time_healthy_only():
    """Test extracting failure time from healthy-only timeline."""
    healthy_timeline = [[0.0, 100.0, "healthy"]]

    t_fail = extract_failure_time_from_timeline(healthy_timeline)
    assert t_fail is None  # No failure


def test_compute_rul():
    """Test RUL computation."""
    # Normal case
    assert compute_rul(50.0, 100.0) == 50.0

    # At failure time
    assert compute_rul(100.0, 100.0) == 0.0

    # After failure (should clip to 0)
    assert compute_rul(150.0, 100.0, clip_negative=True) == 0.0

    # After failure (no clipping)
    assert compute_rul(150.0, 100.0, clip_negative=False) == -50.0

    # Censored case (no failure)
    assert compute_rul(50.0, None) is None


def test_validate_timeline_valid(sample_timeline):
    """Test timeline validation with valid timeline."""
    is_valid, errors = validate_timeline(sample_timeline)
    assert is_valid is True
    assert len(errors) == 0


def test_validate_timeline_empty():
    """Test validation of empty timeline."""
    is_valid, errors = validate_timeline([])
    assert is_valid is False
    assert "empty" in errors[0].lower()


def test_validate_timeline_invalid_format():
    """Test validation of invalid timeline formats."""
    # Missing elements
    invalid1 = [[0.0, 10.0]]  # Missing label
    is_valid, errors = validate_timeline(invalid1)
    assert is_valid is False

    # Non-numeric start/end
    invalid2 = [["a", "b", "label"]]
    is_valid, errors = validate_timeline(invalid2)
    assert is_valid is False

    # Start >= end
    invalid3 = [[10.0, 5.0, "label"]]
    is_valid, errors = validate_timeline(invalid3)
    assert is_valid is False

    # Negative time
    invalid4 = [[-5.0, 10.0, "label"]]
    is_valid, errors = validate_timeline(invalid4)
    assert is_valid is False


def test_validate_timeline_overlaps():
    """Test detection of overlapping intervals."""
    overlapping_timeline = [
        [0.0, 15.0, "healthy"],
        [10.0, 20.0, "F1"],  # Overlaps with previous
    ]

    is_valid, errors = validate_timeline(overlapping_timeline)
    assert is_valid is False
    assert any("overlap" in err.lower() for err in errors)


def test_rul_units_conversion():
    """Test RUL computation with different time units."""
    # This would be tested in the pipeline, but we can test the concept
    rul_seconds = 3600.0
    rul_hours = rul_seconds / 3600.0

    assert rul_hours == 1.0


def test_timeline_with_multiple_failures():
    """Test timeline with multiple failure modes."""
    multi_fault_timeline = [
        [0.0, 10.0, "healthy"],
        [10.0, 50.0, "F1"],
        [50.0, 100.0, "F2"],
    ]

    # First failure at 10.0
    t_fail = extract_failure_time_from_timeline(multi_fault_timeline)
    assert t_fail == 10.0

    # Labels at different times
    assert resolve_label_from_timeline(5.0, multi_fault_timeline) == "healthy"
    assert resolve_label_from_timeline(30.0, multi_fault_timeline) == "F1"
    assert resolve_label_from_timeline(75.0, multi_fault_timeline) == "F2"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
