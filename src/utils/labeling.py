"""
Labeling utilities for RUL and fault classification.

This module provides centralized label mapping and timeline resolution functions
for the PQ-FedPredict RUL pipeline.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

# Cache for taxonomy to avoid repeated file reads
_TAXONOMY_CACHE: Optional[Dict] = None


def load_fault_taxonomy(path: Optional[str] = None) -> Dict:
    """
    Load fault taxonomy from JSON config file.

    Args:
        path: Optional path to taxonomy JSON. Defaults to src/config/fault_taxonomy.json

    Returns:
        Dictionary containing fault labels, subsystem mappings, etc.
    """
    global _TAXONOMY_CACHE

    if _TAXONOMY_CACHE is not None and path is None:
        return _TAXONOMY_CACHE

    if path is None:
        # Default path relative to project root
        project_root = Path(__file__).resolve().parents[2]
        path = str(project_root / "src" / "config" / "fault_taxonomy.json")

    try:
        with open(path, "r", encoding="utf-8") as f:
            taxonomy = json.load(f)

        if path is None:  # Only cache default path
            _TAXONOMY_CACHE = taxonomy

        logger.info(
            f"Loaded fault taxonomy v{taxonomy.get('version', 'unknown')} from {path}"
        )
        return taxonomy
    except FileNotFoundError:
        logger.error(f"Fault taxonomy file not found: {path}")
        raise
    except json.JSONDecodeError as exc:
        logger.error(f"Invalid JSON in fault taxonomy file: {path}")
        raise ValueError(f"Failed to parse taxonomy JSON: {exc}") from exc


def map_label_str_to_int(label_str: str, taxonomy: Optional[Dict] = None) -> int:
    """
    Map a fault label string to its integer class index.

    Args:
        label_str: Fault label string (e.g., "F1", "HEALTHY", "healthy")
        taxonomy: Optional taxonomy dict. If None, loads default.

    Returns:
        Integer class index (0=HEALTHY, 1=F1, ..., 24=F24)

    Raises:
        KeyError: If label_str is not found in taxonomy
    """
    if taxonomy is None:
        taxonomy = load_fault_taxonomy()

    # Normalize using aliases if present
    normalized = label_str.strip()
    aliases = taxonomy.get("aliases", {})
    if normalized in aliases:
        normalized = aliases[normalized]

    fault_labels = taxonomy.get("fault_labels", {})
    if normalized not in fault_labels:
        # Try upper case
        normalized = normalized.upper()

    if normalized not in fault_labels:
        raise KeyError(
            f"Unknown fault label: '{label_str}'. "
            f"Valid labels: {sorted(fault_labels.keys())}"
        )

    return int(fault_labels[normalized])


def map_int_to_label_str(idx: int, taxonomy: Optional[Dict] = None) -> str:
    """
    Map an integer class index to its fault label string.

    Args:
        idx: Integer class index (0-24)
        taxonomy: Optional taxonomy dict. If None, loads default.

    Returns:
        Fault label string (e.g., "HEALTHY", "F1", ..., "F24")

    Raises:
        KeyError: If idx is not found in taxonomy
    """
    if taxonomy is None:
        taxonomy = load_fault_taxonomy()

    fault_labels = taxonomy.get("fault_labels", {})
    # Invert the mapping
    idx_to_label = {v: k for k, v in fault_labels.items()}

    if idx not in idx_to_label:
        raise KeyError(
            f"Unknown class index: {idx}. " f"Valid range: 0-{max(idx_to_label.keys())}"
        )

    return idx_to_label[idx]


def get_subsystem_for_fault(
    fault_label: str, taxonomy: Optional[Dict] = None
) -> Optional[str]:
    """
    Get the subsystem for a given fault label.

    Args:
        fault_label: Fault label string (e.g., "F1", "HEALTHY")
        taxonomy: Optional taxonomy dict. If None, loads default.

    Returns:
        Subsystem string (e.g., "SPINDLE") or None for HEALTHY
    """
    if taxonomy is None:
        taxonomy = load_fault_taxonomy()

    subsystem_mapping = taxonomy.get("subsystem_mapping", {})
    normalized = fault_label.strip().upper()

    return subsystem_mapping.get(normalized)


def is_healthy_label(label_str: str) -> bool:
    """
    Check if a label string represents healthy/normal operation.

    Args:
        label_str: Label string to check

    Returns:
        True if label represents healthy state
    """
    normalized = label_str.strip().upper()
    healthy_variants = {"HEALTHY", "NORMAL", "OK", "GOOD"}
    return normalized in healthy_variants


def resolve_label_from_timeline(
    t: float, timeline: List[Union[List, Tuple]], default: str = "HEALTHY"
) -> str:
    """
    Resolve the fault label at a given timestamp from a timeline.

    Timeline format: List of [start_time, end_time, label_str] intervals
    Example:
        timeline = [
            [0.0, 9.0, "healthy"],
            [9.0, 180.0, "F1"]
        ]

    Args:
        t: Timestamp (in seconds or other consistent unit)
        timeline: List of time intervals with labels
        default: Default label if t doesn't fall in any interval

    Returns:
        Label string for the given timestamp

    Raises:
        ValueError: If timeline format is invalid
    """
    if not timeline:
        return default

    for interval in timeline:
        if not isinstance(interval, (list, tuple)) or len(interval) < 3:
            raise ValueError(
                f"Invalid timeline interval format: {interval}. "
                f"Expected [start, end, label]"
            )

        start, end, label = interval[0], interval[1], interval[2]

        try:
            start = float(start)
            end = float(end)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Timeline start/end must be numeric: {interval}") from exc

        # Check if t falls within this interval (inclusive start, exclusive end)
        if start <= t < end:
            return str(label)

    # If we reach here, t is outside all intervals
    # Check if t is before first interval or after last interval
    first_start = float(timeline[0][0])
    last_end = float(timeline[-1][1])

    if t < first_start:
        logger.debug(
            f"Time {t} before timeline start {first_start}, using default '{default}'"
        )
        return default
    elif t >= last_end:
        # For times after the last interval, use the last label
        # (common for post-failure windows)
        last_label = str(timeline[-1][2])
        logger.debug(
            f"Time {t} after timeline end {last_end}, using last label '{last_label}'"
        )
        return last_label
    else:
        logger.warning(
            f"Time {t} falls in gap within timeline range "
            f"[{first_start}, {last_end}], using default '{default}'"
        )
        return default


def extract_failure_time_from_timeline(
    timeline: List[Union[List, Tuple]], healthy_labels: Optional[set] = None
) -> Optional[float]:
    """
    Extract the first failure onset time from a timeline.

    Args:
        timeline: List of time intervals with labels
        healthy_labels: Set of labels considered healthy.
                       Defaults to {"healthy", "HEALTHY", "NORMAL", "ok", "OK"}

    Returns:
        Failure onset time (start of first non-healthy interval) or None if no failure
    """
    if healthy_labels is None:
        healthy_labels = {"healthy", "HEALTHY", "NORMAL", "ok", "OK"}

    for interval in timeline:
        if len(interval) < 3:
            continue

        label = str(interval[2]).strip()
        if label not in healthy_labels:
            # Found first non-healthy interval
            return float(interval[0])

    # No failure found in timeline
    return None


def compute_rul(
    t_center: float, t_fail: Optional[float], clip_negative: bool = True
) -> Optional[float]:
    """
    Compute Remaining Useful Life (RUL) from window center to failure time.

    Args:
        t_center: Window center timestamp
        t_fail: Failure onset timestamp (or None if censored)
        clip_negative: If True, return max(0, RUL). If False, allow negative.

    Returns:
        RUL value or None if t_fail is None (censored run)
    """
    if t_fail is None:
        return None

    rul = t_fail - t_center

    if clip_negative:
        rul = max(0.0, rul)

    return rul


def validate_timeline(timeline: List[Union[List, Tuple]]) -> Tuple[bool, List[str]]:
    """
    Validate timeline for common issues.

    Args:
        timeline: List of time intervals to validate

    Returns:
        (is_valid, list_of_error_messages)
    """
    errors = []

    if not timeline:
        errors.append("Timeline is empty")
        return False, errors

    for idx, interval in enumerate(timeline):
        if not isinstance(interval, (list, tuple)):
            errors.append(f"Interval {idx} is not a list/tuple: {type(interval)}")
            continue

        if len(interval) < 3:
            errors.append(f"Interval {idx} has < 3 elements: {interval}")
            continue

        try:
            start = float(interval[0])
            end = float(interval[1])
        except (TypeError, ValueError):
            errors.append(f"Interval {idx} has non-numeric start/end: {interval}")
            continue

        if start >= end:
            errors.append(f"Interval {idx} has start >= end: [{start}, {end}]")

        if start < 0:
            errors.append(f"Interval {idx} has negative start time: {start}")

    # Check for overlaps
    sorted_timeline = sorted(timeline, key=lambda x: float(x[0]))
    for i in range(len(sorted_timeline) - 1):
        current_end = float(sorted_timeline[i][1])
        next_start = float(sorted_timeline[i + 1][0])

        if current_end > next_start:
            errors.append(
                f"Overlap detected between intervals {i} and {i+1}: "
                f"[{sorted_timeline[i][0]}, {current_end}] vs [{next_start}, {sorted_timeline[i+1][1]}]"
            )

    is_valid = len(errors) == 0
    return is_valid, errors


# Convenience function for getting all valid fault labels
def get_all_fault_labels(taxonomy: Optional[Dict] = None) -> List[str]:
    """
    Get list of all valid fault label strings.

    Args:
        taxonomy: Optional taxonomy dict. If None, loads default.

    Returns:
        Sorted list of fault label strings
    """
    if taxonomy is None:
        taxonomy = load_fault_taxonomy()

    fault_labels = taxonomy.get("fault_labels", {})
    return sorted(fault_labels.keys(), key=lambda x: fault_labels[x])


# Export key functions
__all__ = [
    "load_fault_taxonomy",
    "map_label_str_to_int",
    "map_int_to_label_str",
    "get_subsystem_for_fault",
    "is_healthy_label",
    "resolve_label_from_timeline",
    "extract_failure_time_from_timeline",
    "compute_rul",
    "validate_timeline",
    "get_all_fault_labels",
]
