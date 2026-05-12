from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class PipelineConfig:
    max_frames: int = 32
    frame_stride: int = 10
    max_image_side: int = 960
    splat_sample_stride: int = 12
    max_splats: int = 250_000
    min_depth_m: float = 0.6
    max_depth_m: float = 8.0
    privacy_filter: bool = True
    device_profile: str = "wheelchair"
    scene_name: str = "pathfree-capture"


@dataclass(slots=True)
class Frame:
    index: int
    source_path: str
    image: np.ndarray
    timestamp_s: float | None = None

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass(slots=True)
class CameraPose:
    frame_index: int
    rotation: np.ndarray
    translation: np.ndarray
    focal_px: float
    cx: float
    cy: float


@dataclass(slots=True)
class GaussianCloud:
    xyz: np.ndarray
    rgb: np.ndarray
    opacity: np.ndarray
    scale: np.ndarray
    rotation: np.ndarray

    def __len__(self) -> int:
        return int(self.xyz.shape[0])


@dataclass(slots=True)
class AccessibilityFeature:
    feature_type: str
    confidence: float
    severity: str
    frame_index: int
    description: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.feature_type,
            "confidence": round(float(self.confidence), 4),
            "severity": self.severity,
            "frame_index": self.frame_index,
            "description": self.description,
            "evidence": self.evidence,
        }


@dataclass(slots=True)
class PipelineResult:
    output_dir: Path
    ply_path: Path
    accessibility_path: Path
    manifest_path: Path
    report_path: Path
    splat_count: int
    frame_count: int
    warnings: list[str] = field(default_factory=list)
