from __future__ import annotations

import math

import numpy as np

from .types import CameraPose, Frame, PipelineConfig


def estimate_camera_poses(frames: list[Frame]) -> list[CameraPose]:
    if not frames:
        return []

    frame_count = max(len(frames), 1)
    poses: list[CameraPose] = []
    for idx, frame in enumerate(frames):
        focal_px = 0.9 * max(frame.width, frame.height)
        progress = idx / max(frame_count - 1, 1)
        yaw = (progress - 0.5) * math.radians(18.0)
        rotation = _rotation_y(yaw)
        translation = np.array(
            [
                (progress - 0.5) * 1.2,
                1.25 + 0.05 * math.sin(progress * math.pi),
                progress * 1.8,
            ],
            dtype=np.float32,
        )
        poses.append(
            CameraPose(
                frame_index=frame.index,
                rotation=rotation.astype(np.float32),
                translation=translation,
                focal_px=float(focal_px),
                cx=float(frame.width / 2.0),
                cy=float(frame.height / 2.0),
            )
        )
    return poses


def estimate_depth_proxy(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    """Indoor-biased monocular depth proxy.

    The default MVP has no learned depth model. It uses perspective priors that
    are useful enough for viewer demos: lower image regions are closer, vertical
    edges receive extra local detail, and very dark regions are slightly farther.
    """

    height, width = image.shape[:2]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    gray = image.astype(np.float32).mean(axis=2) / 255.0

    base = config.min_depth_m + (1.0 - y) * (config.max_depth_m - config.min_depth_m)
    edge = edge_magnitude(gray)
    dark_far = (1.0 - gray) * 0.35
    depth = base + dark_far - edge * 0.65
    return np.clip(depth, config.min_depth_m, config.max_depth_m).astype(np.float32)


def edge_magnitude(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2])
    gy[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :])
    edge = gx + gy
    max_edge = float(edge.max())
    if max_edge > 1e-6:
        edge = edge / max_edge
    return edge


def _rotation_y(angle: float) -> np.ndarray:
    c = math.cos(angle)
    s = math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
