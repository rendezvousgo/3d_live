from __future__ import annotations

import numpy as np

from .reconstruction import edge_magnitude
from .types import AccessibilityFeature, Frame


def infer_accessibility_features(frames: list[Frame], device_profile: str) -> list[AccessibilityFeature]:
    features: list[AccessibilityFeature] = []
    for frame in frames:
        gray = frame.image.astype(np.float32).mean(axis=2) / 255.0
        edge = edge_magnitude(gray)
        features.extend(_detect_floor_region(frame, gray, edge, device_profile))
        features.extend(_detect_step_risk(frame, edge))
        features.extend(_detect_ramp_candidate(frame, gray, edge))
    return features


def _detect_floor_region(
    frame: Frame, gray: np.ndarray, edge: np.ndarray, device_profile: str
) -> list[AccessibilityFeature]:
    height, width = gray.shape
    lower = gray[int(height * 0.58) :, int(width * 0.2) : int(width * 0.8)]
    lower_edge = edge[int(height * 0.58) :, int(width * 0.2) : int(width * 0.8)]
    smoothness = 1.0 - float(np.clip(lower_edge.mean() * 3.0, 0.0, 1.0))
    brightness = float(np.clip(lower.mean(), 0.0, 1.0))
    confidence = np.clip(0.55 * smoothness + 0.45 * brightness, 0.0, 1.0)
    severity = "info" if confidence >= 0.45 else "review"
    width_hint_m = 0.9 if device_profile == "wheelchair" else 0.7
    return [
        AccessibilityFeature(
            feature_type="navigable_surface_candidate",
            confidence=float(confidence),
            severity=severity,
            frame_index=frame.index,
            description="하단 중앙부에서 이동 가능 바닥면 후보를 추정했습니다.",
            evidence={
                "device_profile": device_profile,
                "required_clear_width_m": width_hint_m,
                "smoothness_score": round(smoothness, 4),
                "brightness_score": round(brightness, 4),
                "image_region": [0.2, 0.58, 0.8, 1.0],
            },
        )
    ]


def _detect_step_risk(frame: Frame, edge: np.ndarray) -> list[AccessibilityFeature]:
    height, width = edge.shape
    band = edge[int(height * 0.55) : int(height * 0.82), int(width * 0.12) : int(width * 0.88)]
    if band.size == 0:
        return []
    horizontal_strength = float(np.percentile(band.mean(axis=1), 92))
    confidence = np.clip((horizontal_strength - 0.16) / 0.42, 0.0, 1.0)
    if confidence < 0.35:
        return []
    return [
        AccessibilityFeature(
            feature_type="step_or_threshold_risk",
            confidence=float(confidence),
            severity="warning" if confidence >= 0.65 else "review",
            frame_index=frame.index,
            description="통행 방향 하단부에 단차 또는 문턱으로 보이는 수평 에지가 있습니다.",
            evidence={
                "horizontal_edge_strength": round(horizontal_strength, 4),
                "image_region": [0.12, 0.55, 0.88, 0.82],
            },
        )
    ]


def _detect_ramp_candidate(frame: Frame, gray: np.ndarray, edge: np.ndarray) -> list[AccessibilityFeature]:
    height, width = gray.shape
    lower = gray[int(height * 0.45) :, :]
    y_gradient = np.abs(np.diff(lower.mean(axis=1))).mean() if lower.shape[0] > 1 else 0.0
    diagonal_energy = _diagonal_energy(edge[int(height * 0.35) :, :])
    confidence = np.clip(diagonal_energy * 0.7 + float(y_gradient) * 6.0, 0.0, 1.0)
    if confidence < 0.38:
        return []
    return [
        AccessibilityFeature(
            feature_type="ramp_or_slope_candidate",
            confidence=float(confidence),
            severity="info",
            frame_index=frame.index,
            description="경사로 또는 완만한 기울기 구간 후보를 감지했습니다.",
            evidence={
                "diagonal_energy": round(float(diagonal_energy), 4),
                "vertical_luminance_gradient": round(float(y_gradient), 4),
            },
        )
    ]


def _diagonal_energy(edge: np.ndarray) -> float:
    if edge.size == 0:
        return 0.0
    gy, gx = np.gradient(edge.astype(np.float32))
    diagonal = np.abs(gx + gy)
    return float(np.clip(np.percentile(diagonal, 90), 0.0, 1.0))
