from __future__ import annotations

import cv2  # type: ignore
import numpy as np

from .splat import GaussianBackend
from .types import CameraPose, Frame, GaussianCloud, PipelineConfig


class OpenCvSfMGaussianBackend(GaussianBackend):
    """Local real SfM backend using OpenCV feature matching and triangulation."""

    def __init__(self, max_features: int = 6000) -> None:
        self.max_features = max_features

    def build(
        self,
        frames: list[Frame],
        poses: list[CameraPose],
        config: PipelineConfig,
        workspace=None,
    ) -> GaussianCloud:
        if len(frames) < 2:
            raise RuntimeError("OpenCV SfM reconstruction requires at least 2 frames.")

        intrinsics = _intrinsics(frames[0])
        orb = cv2.ORB_create(nfeatures=self.max_features)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        world_r = np.eye(3, dtype=np.float64)
        world_t = np.zeros((3, 1), dtype=np.float64)
        xyz_parts: list[np.ndarray] = []
        rgb_parts: list[np.ndarray] = []
        err_parts: list[np.ndarray] = []

        previous_gray = _gray(frames[0])
        previous_keypoints, previous_desc = orb.detectAndCompute(previous_gray, None)
        usable_pairs = 0

        for frame in frames[1:]:
            current_gray = _gray(frame)
            current_keypoints, current_desc = orb.detectAndCompute(current_gray, None)
            if previous_desc is None or current_desc is None:
                previous_gray = current_gray
                previous_keypoints, previous_desc = current_keypoints, current_desc
                continue

            matches = _ratio_matches(matcher, previous_desc, current_desc)
            if len(matches) < 24:
                previous_gray = current_gray
                previous_keypoints, previous_desc = current_keypoints, current_desc
                continue

            pts1 = np.float32([previous_keypoints[m.queryIdx].pt for m in matches])
            pts2 = np.float32([current_keypoints[m.trainIdx].pt for m in matches])

            essential, inlier_mask = cv2.findEssentialMat(
                pts1,
                pts2,
                intrinsics,
                method=cv2.RANSAC,
                prob=0.999,
                threshold=1.2,
            )
            if essential is None or inlier_mask is None:
                previous_gray = current_gray
                previous_keypoints, previous_desc = current_keypoints, current_desc
                continue

            inliers = inlier_mask.ravel().astype(bool)
            if int(inliers.sum()) < 16:
                previous_gray = current_gray
                previous_keypoints, previous_desc = current_keypoints, current_desc
                continue

            pts1_in = pts1[inliers]
            pts2_in = pts2[inliers]
            _, rel_r, rel_t, pose_mask = cv2.recoverPose(essential, pts1_in, pts2_in, intrinsics)
            pose_inliers = pose_mask.ravel() > 0
            if int(pose_inliers.sum()) < 12:
                previous_gray = current_gray
                previous_keypoints, previous_desc = current_keypoints, current_desc
                continue

            pts1_pose = pts1_in[pose_inliers]
            pts2_pose = pts2_in[pose_inliers]
            points_cam1, reproj_error = _triangulate_pair(intrinsics, rel_r, rel_t, pts1_pose, pts2_pose)
            if len(points_cam1) == 0:
                previous_gray = current_gray
                previous_keypoints, previous_desc = current_keypoints, current_desc
                continue

            valid = (
                np.isfinite(points_cam1).all(axis=1)
                & (points_cam1[:, 2] > 0.05)
                & (points_cam1[:, 2] < 80.0)
                & (reproj_error < 8.0)
            )
            if int(valid.sum()) < 8:
                previous_gray = current_gray
                previous_keypoints, previous_desc = current_keypoints, current_desc
                continue

            points_world = (world_r @ points_cam1[valid].T + world_t).T
            colors = _sample_colors(frame.image, pts2_pose[valid])
            xyz_parts.append(points_world.astype(np.float32))
            rgb_parts.append(colors.astype(np.float32))
            err_parts.append(reproj_error[valid].astype(np.float32))
            usable_pairs += 1

            world_r, world_t = _advance_pose(world_r, world_t, rel_r, rel_t)
            previous_gray = current_gray
            previous_keypoints, previous_desc = current_keypoints, current_desc

        if not xyz_parts:
            raise RuntimeError(
                "OpenCV SfM could not reconstruct points. Use a slower pan, avoid blank walls, "
                "and capture 20+ overlapping frames with textured corners."
            )

        points = np.concatenate(xyz_parts, axis=0)
        colors = np.concatenate(rgb_parts, axis=0)
        errors = np.concatenate(err_parts, axis=0)
        points, colors, errors = _deduplicate_and_cap(points, colors, errors, config.max_splats)

        bbox = points.max(axis=0) - points.min(axis=0)
        base_scale = max(float(np.linalg.norm(bbox)) / max(len(points) ** (1.0 / 3.0), 1.0) * 0.25, 0.006)
        scale = np.full((len(points), 3), base_scale, dtype=np.float32)
        opacity = np.clip(1.0 / (1.0 + errors), 0.12, 1.0).astype(np.float32)
        rotation = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(points), 1))
        return GaussianCloud(xyz=points, rgb=colors, opacity=opacity, scale=scale, rotation=rotation)


def _intrinsics(frame: Frame) -> np.ndarray:
    focal = 0.9 * max(frame.width, frame.height)
    return np.array(
        [[focal, 0.0, frame.width / 2.0], [0.0, focal, frame.height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _gray(frame: Frame) -> np.ndarray:
    return cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)


def _ratio_matches(matcher, desc1, desc2, ratio: float = 0.75):
    knn = matcher.knnMatch(desc1, desc2, k=2)
    matches = []
    for pair in knn:
        if len(pair) != 2:
            continue
        first, second = pair
        if first.distance < ratio * second.distance:
            matches.append(first)
    return sorted(matches, key=lambda item: item.distance)


def _triangulate_pair(intrinsics, rel_r, rel_t, pts1, pts2):
    proj1 = intrinsics @ np.hstack([np.eye(3), np.zeros((3, 1))])
    proj2 = intrinsics @ np.hstack([rel_r, rel_t])
    homogeneous = cv2.triangulatePoints(proj1, proj2, pts1.T, pts2.T)
    w = homogeneous[3:]
    safe_w = np.where(np.abs(w) < 1e-8, np.sign(w) * 1e-8 + (w == 0), w)
    points = (homogeneous[:3] / safe_w).T

    rvec, _ = cv2.Rodrigues(rel_r)
    projected = cv2.projectPoints(points, rvec, rel_t, intrinsics, None)[0].reshape(-1, 2)
    error = np.linalg.norm(projected - pts2, axis=1)
    return points, error


def _advance_pose(world_r, world_t, rel_r, rel_t):
    new_world_r = world_r @ rel_r.T
    new_world_t = world_t - new_world_r @ rel_t
    return new_world_r, new_world_t


def _sample_colors(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    xs = np.clip(np.round(points[:, 0]).astype(np.int32), 0, width - 1)
    ys = np.clip(np.round(points[:, 1]).astype(np.int32), 0, height - 1)
    return image[ys, xs].astype(np.float32) / 255.0


def _deduplicate_and_cap(points, colors, errors, max_points):
    rounded = np.round(points, 3)
    _, unique_idx = np.unique(rounded, axis=0, return_index=True)
    points = points[unique_idx].astype(np.float32)
    colors = colors[unique_idx].astype(np.float32)
    errors = errors[unique_idx].astype(np.float32)
    if len(points) <= max_points:
        return points, colors, errors
    keep = np.random.default_rng(42).choice(len(points), size=max_points, replace=False)
    return points[keep], colors[keep], errors[keep]
