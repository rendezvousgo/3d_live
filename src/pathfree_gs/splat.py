from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .reconstruction import edge_magnitude, estimate_depth_proxy
from .types import CameraPose, Frame, GaussianCloud, PipelineConfig


class GaussianBackend(ABC):
    @abstractmethod
    def build(
        self,
        frames: list[Frame],
        poses: list[CameraPose],
        config: PipelineConfig,
        workspace: Path | None = None,
    ) -> GaussianCloud:
        raise NotImplementedError


class HeuristicGaussianBackend(GaussianBackend):
    """Fast local MVP backend.

    It emits Gaussian primitives from sampled frame pixels. A production backend
    can implement the same interface with FreeSplat/COLMAP/3DGS training output.
    """

    def build(
        self,
        frames: list[Frame],
        poses: list[CameraPose],
        config: PipelineConfig,
        workspace: Path | None = None,
    ) -> GaussianCloud:
        if len(frames) != len(poses):
            raise ValueError("frames and poses must have identical lengths")

        xyz_parts: list[np.ndarray] = []
        rgb_parts: list[np.ndarray] = []
        opacity_parts: list[np.ndarray] = []
        scale_parts: list[np.ndarray] = []
        rotation_parts: list[np.ndarray] = []

        budget_per_frame = max(1, config.max_splats // max(len(frames), 1))
        for frame, pose in zip(frames, poses):
            depth = estimate_depth_proxy(frame.image, config)
            gray = frame.image.astype(np.float32).mean(axis=2) / 255.0
            edge = edge_magnitude(gray)
            sample_mask = _sample_mask(edge, config.splat_sample_stride, budget_per_frame)
            ys, xs = np.nonzero(sample_mask)
            if len(xs) == 0:
                continue

            z = depth[ys, xs]
            x_cam = (xs.astype(np.float32) - pose.cx) / pose.focal_px * z
            y_cam = -(ys.astype(np.float32) - pose.cy) / pose.focal_px * z
            camera_points = np.stack([x_cam, y_cam, z], axis=1)
            world_points = camera_points @ pose.rotation.T + pose.translation[None, :]

            colors = frame.image[ys, xs].astype(np.float32) / 255.0
            confidence = np.clip(0.35 + edge[ys, xs] * 0.55 + gray[ys, xs] * 0.1, 0.1, 1.0)
            scale = np.clip(z / pose.focal_px * config.splat_sample_stride, 0.01, 0.12)

            xyz_parts.append(world_points.astype(np.float32))
            rgb_parts.append(colors.astype(np.float32))
            opacity_parts.append(confidence.astype(np.float32))
            scale_parts.append(np.repeat(scale[:, None], 3, axis=1).astype(np.float32))
            rotation_parts.append(np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(xs), 1)))

        if not xyz_parts:
            raise RuntimeError("No Gaussian splats were generated")

        cloud = GaussianCloud(
            xyz=np.concatenate(xyz_parts, axis=0),
            rgb=np.concatenate(rgb_parts, axis=0),
            opacity=np.concatenate(opacity_parts, axis=0),
            scale=np.concatenate(scale_parts, axis=0),
            rotation=np.concatenate(rotation_parts, axis=0),
        )
        return _cap_cloud(cloud, config.max_splats)


SH_C0 = 0.28209479177387814


def write_3dgs_ply(path: Path, cloud: GaussianCloud, sh_degree: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(cloud)
    rest_count = 3 * ((sh_degree + 1) ** 2) - 3
    with path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        handle.write(f"element vertex {n}\n")
        base_names = [
            "x",
            "y",
            "z",
            "nx",
            "ny",
            "nz",
            "f_dc_0",
            "f_dc_1",
            "f_dc_2",
        ]
        for name in base_names:
            handle.write(f"property float {name}\n")
        for idx in range(rest_count):
            handle.write(f"property float f_rest_{idx}\n")
        for name in [
            "opacity",
            "scale_0",
            "scale_1",
            "scale_2",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
        ]:
            handle.write(f"property float {name}\n")
        handle.write("end_header\n")
        normals = np.zeros_like(cloud.xyz)
        features_dc = (np.clip(cloud.rgb, 0.0, 1.0) - 0.5) / SH_C0
        features_rest = np.zeros((n, rest_count), dtype=np.float32)
        opacity_logits = _inverse_sigmoid_np(np.clip(cloud.opacity, 1e-4, 1.0 - 1e-4))[:, None]
        log_scale = np.log(np.clip(cloud.scale, 1e-6, None))
        rotation = _normalize_quaternion_np(cloud.rotation)
        for idx in range(n):
            row = np.concatenate(
                [
                    cloud.xyz[idx],
                    normals[idx],
                    features_dc[idx],
                    features_rest[idx],
                    opacity_logits[idx],
                    log_scale[idx],
                    rotation[idx],
                ]
            )
            handle.write(" ".join(f"{float(value):.6f}" for value in row))
            handle.write("\n")


def _inverse_sigmoid_np(value: np.ndarray) -> np.ndarray:
    return np.log(value / (1.0 - value)).astype(np.float32)


def _normalize_quaternion_np(value: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(value, axis=1, keepdims=True)
    norm = np.maximum(norm, 1e-8)
    return (value / norm).astype(np.float32)


def _sample_mask(edge: np.ndarray, stride: int, budget: int) -> np.ndarray:
    height, width = edge.shape
    mask = np.zeros((height, width), dtype=bool)
    mask[:: max(stride, 1), :: max(stride, 1)] = True

    edge_budget = max(0, budget - int(mask.sum()))
    if edge_budget > 0:
        flat = edge.ravel()
        take = min(edge_budget, flat.size)
        if take > 0:
            idx = np.argpartition(flat, -take)[-take:]
            mask.ravel()[idx] = True

    if int(mask.sum()) > budget:
        selected = np.flatnonzero(mask.ravel())
        rng = np.random.default_rng(42)
        keep = rng.choice(selected, size=budget, replace=False)
        mask[:] = False
        mask.ravel()[keep] = True
    return mask


def _cap_cloud(cloud: GaussianCloud, max_splats: int) -> GaussianCloud:
    if len(cloud) <= max_splats:
        return cloud
    rng = np.random.default_rng(42)
    keep = np.sort(rng.choice(len(cloud), size=max_splats, replace=False))
    return GaussianCloud(
        xyz=cloud.xyz[keep],
        rgb=cloud.rgb[keep],
        opacity=cloud.opacity[keep],
        scale=cloud.scale[keep],
        rotation=cloud.rotation[keep],
    )
