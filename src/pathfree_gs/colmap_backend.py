from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from .image_io import write_ppm
from .splat import GaussianBackend
from .types import CameraPose, Frame, GaussianCloud, PipelineConfig


class ColmapGaussianBackend(GaussianBackend):
    """Real reconstruction backend based on COLMAP sparse SfM.

    COLMAP estimates camera poses and a sparse 3D point cloud from the captured
    frames. This backend converts those real reconstructed points into Gaussian
    primitives that 3DGS viewers and later optimization stages can consume.
    """

    def __init__(self, colmap_path: str = "colmap", use_gpu: bool = False) -> None:
        self.colmap_path = colmap_path
        self.use_gpu = use_gpu
        self.logs: list[str] = []

    def build(
        self,
        frames: list[Frame],
        poses: list[CameraPose],
        config: PipelineConfig,
        workspace: Path | None = None,
    ) -> GaussianCloud:
        if len(frames) < 3:
            raise RuntimeError("COLMAP reconstruction requires at least 3 frames.")
        executable = _resolve_executable(self.colmap_path)
        work = (workspace or Path("pathfree_colmap_work")).resolve()
        images_dir = work / "images"
        sparse_dir = work / "sparse"
        sparse_txt = work / "sparse_txt"
        database_path = work / "database.db"

        if database_path.exists():
            database_path.unlink()
        for directory in [images_dir, sparse_dir, sparse_txt]:
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)
        for frame in frames:
            _write_colmap_image(images_dir, frame)

        gpu = "1" if self.use_gpu else "0"
        self._run(
            [
                executable,
                "feature_extractor",
                "--database_path",
                str(database_path),
                "--image_path",
                str(images_dir),
                "--ImageReader.single_camera",
                "1",
                "--SiftExtraction.use_gpu",
                gpu,
            ],
            work,
        )
        self._run(
            [
                executable,
                "sequential_matcher",
                "--database_path",
                str(database_path),
                "--SiftMatching.use_gpu",
                gpu,
            ],
            work,
        )
        self._run(
            [
                executable,
                "mapper",
                "--database_path",
                str(database_path),
                "--image_path",
                str(images_dir),
                "--output_path",
                str(sparse_dir),
            ],
            work,
        )

        model_dir = _find_first_model_dir(sparse_dir)
        self._run(
            [
                executable,
                "model_converter",
                "--input_path",
                str(model_dir),
                "--output_path",
                str(sparse_txt),
                "--output_type",
                "TXT",
            ],
            work,
        )

        cloud = _load_colmap_points(sparse_txt / "points3D.txt", config.max_splats)
        if len(cloud) == 0:
            raise RuntimeError("COLMAP finished but produced no 3D points.")
        return cloud

    def _run(self, args: list[str], cwd: Path) -> None:
        completed = subprocess.run(args, cwd=cwd, text=True, capture_output=True)
        self.logs.append(f"$ {' '.join(args)}\n{completed.stdout}\n{completed.stderr}")
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            raise RuntimeError(f"COLMAP command failed: {' '.join(args)}\n{detail}")


def _resolve_executable(colmap_path: str) -> str:
    path = shutil.which(colmap_path)
    if path:
        return path
    explicit = Path(colmap_path)
    if explicit.exists():
        return str(explicit)
    raise RuntimeError(
        "COLMAP executable was not found. Install COLMAP and ensure 'colmap' is on PATH, "
        "or pass --colmap-path C:\\path\\to\\colmap.exe."
    )


def _find_first_model_dir(sparse_dir: Path) -> Path:
    candidates = sorted(path for path in sparse_dir.iterdir() if path.is_dir())
    if not candidates:
        raise RuntimeError(
            "COLMAP did not create a sparse model. Use a slower video pan, more textured frames, "
            "and at least 20-40 overlapping images."
        )
    return candidates[0]


def _load_colmap_points(points_path: Path, max_splats: int) -> GaussianCloud:
    if not points_path.exists():
        raise RuntimeError(f"Missing COLMAP points file: {points_path}")

    xyz: list[list[float]] = []
    rgb: list[list[float]] = []
    errors: list[float] = []
    with points_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            xyz.append([float(parts[1]), float(parts[2]), float(parts[3])])
            rgb.append([int(parts[4]) / 255.0, int(parts[5]) / 255.0, int(parts[6]) / 255.0])
            errors.append(float(parts[7]))

    if not xyz:
        return GaussianCloud(
            xyz=np.zeros((0, 3), dtype=np.float32),
            rgb=np.zeros((0, 3), dtype=np.float32),
            opacity=np.zeros((0,), dtype=np.float32),
            scale=np.zeros((0, 3), dtype=np.float32),
            rotation=np.zeros((0, 4), dtype=np.float32),
        )

    points = np.asarray(xyz, dtype=np.float32)
    colors = np.asarray(rgb, dtype=np.float32)
    error_arr = np.asarray(errors, dtype=np.float32)

    if len(points) > max_splats:
        keep = np.random.default_rng(42).choice(len(points), size=max_splats, replace=False)
        points = points[keep]
        colors = colors[keep]
        error_arr = error_arr[keep]

    bbox = points.max(axis=0) - points.min(axis=0)
    base_scale = max(float(np.linalg.norm(bbox)) / max(len(points) ** (1.0 / 3.0), 1.0) * 0.35, 0.005)
    scale = np.full((len(points), 3), base_scale, dtype=np.float32)
    opacity = np.clip(1.0 / (1.0 + error_arr), 0.15, 1.0).astype(np.float32)
    rotation = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(points), 1))
    return GaussianCloud(xyz=points, rgb=colors, opacity=opacity, scale=scale, rotation=rotation)


def _write_colmap_image(images_dir: Path, frame: Frame) -> None:
    png_path = images_dir / f"frame_{frame.index:04d}.png"
    try:
        import cv2  # type: ignore

        bgr = frame.image[:, :, ::-1]
        if cv2.imwrite(str(png_path), bgr):
            return
    except ImportError:
        pass

    try:
        from PIL import Image  # type: ignore

        Image.fromarray(frame.image).save(png_path)
        return
    except ImportError:
        pass

    write_ppm(images_dir / f"frame_{frame.index:04d}.ppm", frame.image)
