from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import DedupConfig


@dataclass
class ThresholdAssessment:
    status: str
    review_threshold: float
    duplicate_threshold: float
    sample_count: int
    reasons: Tuple[str, ...] = ()
    low_peak: Optional[float] = None
    high_peak: Optional[float] = None
    valley: Optional[float] = None
    parameters: Dict[str, Any] = field(default_factory=dict)
    curves: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parameters(config: DedupConfig) -> Dict[str, Any]:
    return {
        "enabled": config.dynamic_threshold_enabled,
        "min_samples": config.dynamic_min_samples,
        "bandwidth_factors": list(config.dynamic_bandwidth_factors),
        "min_peak_fraction": config.dynamic_min_peak_fraction,
        "min_peak_height_ratio": config.dynamic_min_peak_height_ratio,
        "min_peak_separation": config.dynamic_min_peak_separation,
        "max_valley_density_ratio": config.dynamic_max_valley_density_ratio,
        "max_threshold_spread": config.dynamic_max_threshold_spread,
        "valley_rise_ratio": config.dynamic_valley_rise_ratio,
        "min_duplicate_threshold": config.dynamic_min_duplicate_threshold,
        "max_duplicate_threshold": config.dynamic_max_duplicate_threshold,
        "max_review_width": config.dynamic_max_review_width,
        "grid_size": config.dynamic_grid_size,
    }


def _smoothed_density(
    scores: np.ndarray,
    centers: np.ndarray,
    edges: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    counts = np.histogram(scores, bins=edges)[0].astype(np.float64)
    step = float(centers[1] - centers[0])
    sigma = max(bandwidth / step, 0.5)
    radius = max(1, int(math.ceil(4 * sigma)))
    positions = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (positions / sigma) ** 2)
    kernel /= kernel.sum()
    smoothed = np.convolve(counts, kernel, mode="same")
    return smoothed / (len(scores) * step)


def _peak_indices(density: np.ndarray) -> List[int]:
    candidates = []
    for index in range(len(density)):
        left = density[index - 1] if index > 0 else float("-inf")
        right = density[index + 1] if index + 1 < len(density) else float("-inf")
        if density[index] > 0 and density[index] >= left and density[index] >= right:
            if density[index] > left or density[index] > right:
                candidates.append(index)
    return candidates


def _best_peak_pair(
    centers: np.ndarray,
    density: np.ndarray,
    min_separation: float,
) -> Optional[Tuple[int, int, int]]:
    peaks = _peak_indices(density)
    best = None
    best_prominence = -1.0
    for left_position, left_index in enumerate(peaks):
        for right_index in peaks[left_position + 1:]:
            if centers[right_index] - centers[left_index] < min_separation:
                continue
            valley_index = left_index + 1 + int(np.argmin(
                density[left_index + 1:right_index]
            )) if right_index - left_index > 1 else (left_index + right_index) // 2
            prominence = min(
                density[left_index] - density[valley_index],
                density[right_index] - density[valley_index],
            )
            if prominence > best_prominence:
                best = (left_index, valley_index, right_index)
                best_prominence = prominence
    return best


def _curve_analysis(
    scores: np.ndarray,
    centers: np.ndarray,
    edges: np.ndarray,
    bandwidth: float,
    bandwidth_factor: float,
    config: DedupConfig,
) -> Dict[str, Any]:
    density = _smoothed_density(scores, centers, edges, bandwidth)
    result: Dict[str, Any] = {
        "bandwidth_factor": bandwidth_factor,
        "bandwidth": float(bandwidth),
        "x": [float(value) for value in centers],
        "density": [float(value) for value in density],
        "low_peak": None,
        "high_peak": None,
        "valley": None,
        "review_threshold": None,
        "duplicate_threshold": None,
        "left_fraction": None,
        "right_fraction": None,
        "valley_density_ratio": None,
        "peak_height_ratio": None,
        "valid": False,
        "issues": [],
    }
    pair = _best_peak_pair(
        centers,
        density,
        config.dynamic_min_peak_separation,
    )
    if pair is None:
        result["issues"].append("BIMODAL_PEAKS_NOT_FOUND")
        return result

    left_index, valley_index, right_index = pair
    left_peak = float(centers[left_index])
    right_peak = float(centers[right_index])
    valley = float(centers[valley_index])
    lower_peak_density = min(density[left_index], density[right_index])
    valley_density = density[valley_index]
    valley_ratio = float(valley_density / lower_peak_density) if lower_peak_density else 1.0
    higher_peak_density = max(density[left_index], density[right_index])
    peak_height_ratio = float(lower_peak_density / higher_peak_density) if higher_peak_density else 0.0
    left_fraction = float((scores < valley).mean())
    right_fraction = 1.0 - left_fraction
    boundary_density = valley_density + config.dynamic_valley_rise_ratio * (
        lower_peak_density - valley_density
    )
    left_boundary = valley_index
    right_boundary = valley_index
    while left_boundary > 0 and density[left_boundary - 1] <= boundary_density:
        left_boundary -= 1
    while right_boundary + 1 < len(centers) and density[right_boundary + 1] <= boundary_density:
        right_boundary += 1
    review_threshold = float(centers[left_boundary])
    duplicate_threshold = float(centers[right_boundary])

    result.update({
        "low_peak": left_peak,
        "high_peak": right_peak,
        "valley": valley,
        "review_threshold": review_threshold,
        "duplicate_threshold": duplicate_threshold,
        "left_fraction": left_fraction,
        "right_fraction": right_fraction,
        "valley_density_ratio": valley_ratio,
        "peak_height_ratio": peak_height_ratio,
        "boundary_density": float(boundary_density),
    })
    issues = result["issues"]
    if min(left_fraction, right_fraction) < config.dynamic_min_peak_fraction:
        issues.append("PEAK_SAMPLE_FRACTION_TOO_SMALL")
    if peak_height_ratio < config.dynamic_min_peak_height_ratio:
        issues.append("PEAK_HEIGHT_RATIO_TOO_SMALL")
    if valley_ratio > config.dynamic_max_valley_density_ratio:
        issues.append("VALLEY_TOO_SHALLOW")
    width = duplicate_threshold - review_threshold
    if width <= 0 or width > config.dynamic_max_review_width:
        issues.append("REVIEW_WIDTH_OUT_OF_RANGE")
    if not (
        config.dynamic_min_duplicate_threshold
        <= duplicate_threshold
        <= config.dynamic_max_duplicate_threshold
    ):
        issues.append("DUPLICATE_THRESHOLD_OUT_OF_RANGE")
    result["valid"] = not issues
    return result


def _median_or_none(values: Sequence[Optional[float]]) -> Optional[float]:
    valid = [value for value in values if value is not None]
    return float(np.median(valid)) if valid else None


def analyze_dynamic_threshold(
    scores: Sequence[float],
    config: DedupConfig,
) -> ThresholdAssessment:
    valid_scores = np.asarray([
        float(score) for score in scores
        if score is not None and math.isfinite(float(score))
    ], dtype=np.float64)
    parameters = _parameters(config)
    if not config.dynamic_threshold_enabled:
        return ThresholdAssessment(
            status="fallback",
            review_threshold=config.review_threshold,
            duplicate_threshold=config.duplicate_threshold,
            sample_count=len(valid_scores),
            reasons=("DYNAMIC_THRESHOLD_DISABLED",),
            parameters=parameters,
        )
    if len(valid_scores) < config.dynamic_min_samples:
        return ThresholdAssessment(
            status="fallback",
            review_threshold=config.review_threshold,
            duplicate_threshold=config.duplicate_threshold,
            sample_count=len(valid_scores),
            reasons=("INSUFFICIENT_SAMPLES",),
            parameters=parameters,
        )

    grid_min = min(0.0, float(valid_scores.min()))
    grid_max = max(1.0, float(valid_scores.max()))
    edges = np.linspace(grid_min, grid_max, config.dynamic_grid_size + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    standard_deviation = float(valid_scores.std())
    base_bandwidth = 1.06 * standard_deviation * len(valid_scores) ** (-0.2)
    minimum_bandwidth = 2 * float(centers[1] - centers[0])
    if not math.isfinite(base_bandwidth) or base_bandwidth <= 0:
        base_bandwidth = minimum_bandwidth
    base_bandwidth = max(base_bandwidth, minimum_bandwidth)
    curves = [
        _curve_analysis(
            valid_scores,
            centers,
            edges,
            max(base_bandwidth * factor, minimum_bandwidth),
            factor,
            config,
        )
        for factor in config.dynamic_bandwidth_factors
    ]
    reasons = [
        f"CURVE_{index}_{issue}"
        for index, curve in enumerate(curves, start=1)
        for issue in curve["issues"]
    ]
    valid_curves = [curve for curve in curves if curve["valid"]]
    if len(valid_curves) == len(curves):
        duplicates = [curve["duplicate_threshold"] for curve in valid_curves]
        if max(duplicates) - min(duplicates) > config.dynamic_max_threshold_spread:
            reasons.append("BANDWIDTH_THRESHOLD_SPREAD_TOO_LARGE")

    if reasons:
        return ThresholdAssessment(
            status="fallback",
            review_threshold=config.review_threshold,
            duplicate_threshold=config.duplicate_threshold,
            sample_count=len(valid_scores),
            reasons=tuple(reasons),
            low_peak=_median_or_none([curve["low_peak"] for curve in curves]),
            high_peak=_median_or_none([curve["high_peak"] for curve in curves]),
            valley=_median_or_none([curve["valley"] for curve in curves]),
            parameters=parameters,
            curves=curves,
        )

    review_threshold = float(np.median([
        curve["review_threshold"] for curve in valid_curves
    ]))
    duplicate_threshold = float(np.median([
        curve["duplicate_threshold"] for curve in valid_curves
    ]))
    if (
        duplicate_threshold - review_threshold > config.dynamic_max_review_width
        or not config.dynamic_min_duplicate_threshold
        <= duplicate_threshold
        <= config.dynamic_max_duplicate_threshold
    ):
        return ThresholdAssessment(
            status="fallback",
            review_threshold=config.review_threshold,
            duplicate_threshold=config.duplicate_threshold,
            sample_count=len(valid_scores),
            reasons=("FINAL_THRESHOLD_OUT_OF_RANGE",),
            parameters=parameters,
            curves=curves,
        )
    return ThresholdAssessment(
        status="dynamic",
        review_threshold=review_threshold,
        duplicate_threshold=duplicate_threshold,
        sample_count=len(valid_scores),
        low_peak=_median_or_none([curve["low_peak"] for curve in curves]),
        high_peak=_median_or_none([curve["high_peak"] for curve in curves]),
        valley=_median_or_none([curve["valley"] for curve in curves]),
        parameters=parameters,
        curves=curves,
    )
