"""Splatfacto backend: nerfstudio 의 ns-process-data + ns-train splatfacto 위임 백엔드.

이 백엔드는 자체 3DGS 학습을 시도하지 않는다. 대신:

1. pathfree_gs 가 이미 privacy filter 를 적용한 프레임 시퀀스를 워크스페이스에
   이미지로 저장한다.
2. ``ns-process-data images`` 로 COLMAP SfM 을 돌려 pose 를 추정한다.
3. ``ns-train splatfacto`` 로 3DGS 를 학습한다 (CUDA GPU 필요).
4. ``ns-export gaussian-splat`` 로 graphdeco 호환 PLY 를 받는다.
5. PLY 를 GaussianCloud 로 로드해서 반환한다.

위 단계 중 어느 것이라도 실패하면 사람이 읽을 수 있는 에러 메시지를 던진다.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .image_io import write_ppm
from .splat import GaussianBackend
from .types import CameraPose, Frame, GaussianCloud, PipelineConfig


class SplatfactoBackend(GaussianBackend):
    """Run nerfstudio splatfacto on the captured frames."""

    def __init__(
        self,
        max_iterations: int = 7000,
        num_target_frames: int | None = None,
        ns_process: str = "ns-process-data",
        ns_train: str = "ns-train",
        ns_export: str = "ns-export",
        run_name: str = "pathfree_splatfacto",
        keep_workspace: bool = True,
    ) -> None:
        self.max_iterations = max_iterations
        self.num_target_frames = num_target_frames
        self.ns_process = ns_process
        self.ns_train = ns_train
        self.ns_export = ns_export
        self.run_name = run_name
        self.keep_workspace = keep_workspace
        self.logs: list[str] = []

    # ------------------------------------------------------------------
    # GaussianBackend.build
    # ------------------------------------------------------------------
    def build(
        self,
        frames: list[Frame],
        poses: list[CameraPose],
        config: PipelineConfig,
        workspace: Path | None = None,
    ) -> GaussianCloud:
        for cmd in [self.ns_process, self.ns_train, self.ns_export]:
            if shutil.which(cmd) is None:
                raise RuntimeError(
                    f"'{cmd}' was not found on PATH. Install nerfstudio first:\n"
                    "  pip install nerfstudio && ns-install-cli\n"
                    "On RTX 50 series (Blackwell, sm_120) install torch with cu128:\n"
                    "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
                )

        if len(frames) < 6:
            raise RuntimeError(
                f"splatfacto needs many overlapping frames (got {len(frames)}). "
                "Re-shoot the video with continuous slow motion through the space."
            )

        workspace = (workspace or Path("./pathfree_splatfacto_workspace")).resolve()
        images_dir = workspace / "images"
        processed_dir = workspace / "processed"
        train_dir = workspace / "training"
        export_dir = workspace / "export"
        for d in [images_dir, processed_dir, train_dir, export_dir]:
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

        print(f"      [splatfacto] writing {len(frames)} frames to {images_dir}")
        for frame in frames:
            _write_image(images_dir / f"frame_{frame.index:05d}.png", frame.image)

        target_frames = self.num_target_frames or len(frames)
        self._run([
            self.ns_process, "images",
            "--data", str(images_dir),
            "--output-dir", str(processed_dir),
            "--num-downscales", "0",
            "--num-frames-target", str(target_frames),
        ], workspace)

        self._run([
            self.ns_train, "splatfacto",
            "--data", str(processed_dir),
            "--output-dir", str(train_dir),
            "--max-num-iterations", str(self.max_iterations),
            "--viewer.quit-on-train-completion", "True",
            "--vis", "tensorboard",
        ], workspace)

        config_path = self._find_config_yml(train_dir)
        if config_path is None:
            raise RuntimeError(
                "splatfacto training did not produce a config.yml. "
                f"Check the workspace at {train_dir}."
            )

        self._run([
            self.ns_export, "gaussian-splat",
            "--load-config", str(config_path),
            "--output-dir", str(export_dir),
        ], workspace)

        ply_path = _find_ply(export_dir)
        if ply_path is None:
            raise RuntimeError(
                f"ns-export did not produce a .ply file in {export_dir}."
            )

        cloud = _load_splatfacto_ply(ply_path)
        if len(cloud) == 0:
            raise RuntimeError(
                "splatfacto produced an empty point cloud. The capture may be "
                "too short or COLMAP failed to register cameras."
            )

        print(f"      [splatfacto] loaded {len(cloud)} splats from {ply_path}")
        return cloud

    # ------------------------------------------------------------------
    def _run(self, args: list[str], cwd: Path) -> None:
        printable = " ".join(args)
        print(f"      [splatfacto] $ {printable}")
        try:
            completed = subprocess.run(args, cwd=cwd, text=True, capture_output=True)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Command not found: {args[0]}. Is nerfstudio installed in the active environment?"
            ) from exc
        self.logs.append(f"$ {printable}\n{completed.stdout}\n{completed.stderr}")
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout).splitlines()[-30:]
            detail = "\n".join(tail).strip()
            raise RuntimeError(
                f"nerfstudio command failed ({completed.returncode}): {printable}\n"
                f"--- last 30 lines ---\n{detail}"
            )

    @staticmethod
    def _find_config_yml(train_dir: Path) -> Path | None:
        candidates = sorted(train_dir.rglob("config.yml"))
        return candidates[-1] if candidates else None


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image  # type: ignore

        Image.fromarray(image).save(path)
        return
    except ImportError:
        pass
    try:
        import cv2  # type: ignore

        bgr = image[:, :, ::-1]
        if cv2.imwrite(str(path), bgr):
            return
    except ImportError:
        pass
    write_ppm(path.with_suffix(".ppm"), image)


def _find_ply(export_dir: Path) -> Path | None:
    candidates = sorted(export_dir.rglob("*.ply"))
    return candidates[0] if candidates else None


def _load_splatfacto_ply(path: Path) -> GaussianCloud:
    """splatfacto 의 binary PLY 를 GaussianCloud 로 로드.

    splatfacto 는 graphdeco 호환 binary little-endian PLY 를 내보낸다.
    plyfile 가 있으면 사용하고, 없으면 직접 파싱한다.
    """
    try:
        return _load_with_plyfile(path)
    except ImportError:
        return _load_with_manual_parser(path)


def _load_with_plyfile(path: Path) -> GaussianCloud:
    from plyfile import PlyData  # type: ignore

    ply = PlyData.read(path)
    v = ply["vertex"]
    xyz = np.stack([np.asarray(v[k]) for k in ("x", "y", "z")], axis=1).astype(np.float32)
    f_dc = np.stack([np.asarray(v[f"f_dc_{i}"]) for i in range(3)], axis=1).astype(np.float32)
    SH_C0 = 0.28209479177387814
    rgb = np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(v["opacity"], dtype=np.float32)))
    scale = np.exp(
        np.stack([np.asarray(v[f"scale_{i}"]) for i in range(3)], axis=1).astype(np.float32)
    )
    rotation = np.stack([np.asarray(v[f"rot_{i}"]) for i in range(4)], axis=1).astype(np.float32)
    norm = np.linalg.norm(rotation, axis=1, keepdims=True)
    rotation = rotation / np.maximum(norm, 1e-8)
    return GaussianCloud(xyz=xyz, rgb=rgb.astype(np.float32), opacity=opacity, scale=scale, rotation=rotation)


def _load_with_manual_parser(path: Path) -> GaussianCloud:
    """plyfile 없을 때 fallback. binary little-endian PLY 만 지원."""
    import struct

    header_lines: list[bytes] = []
    with path.open("rb") as handle:
        line = handle.readline().strip()
        if line != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        header_lines.append(line)
        binary = False
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("Unexpected EOF in PLY header")
            stripped = line.strip()
            header_lines.append(stripped)
            if stripped == b"end_header":
                break
            if stripped.startswith(b"format binary_little_endian"):
                binary = True
            if stripped.startswith(b"format ascii"):
                binary = False
        if not binary:
            sys.stderr.write(
                f"Warning: {path} is ASCII PLY. Install plyfile for faster binary support.\n"
            )
        vertex_count = 0
        properties: list[str] = []
        for h in header_lines:
            if h.startswith(b"element vertex "):
                vertex_count = int(h.split()[-1])
            elif h.startswith(b"property float "):
                properties.append(h.split()[-1].decode())
        record_fmt = "<" + "f" * len(properties)
        record_size = struct.calcsize(record_fmt)
        idx = {name: i for i, name in enumerate(properties)}
        data = np.empty((vertex_count, len(properties)), dtype=np.float32)
        if binary:
            raw = handle.read(record_size * vertex_count)
            data[:] = np.frombuffer(raw, dtype=np.float32).reshape(vertex_count, len(properties))
        else:
            for i in range(vertex_count):
                row = handle.readline().split()
                data[i] = np.asarray([float(v) for v in row], dtype=np.float32)

    xyz = data[:, [idx["x"], idx["y"], idx["z"]]]
    f_dc = data[:, [idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]]]
    SH_C0 = 0.28209479177387814
    rgb = np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0).astype(np.float32)
    opacity = 1.0 / (1.0 + np.exp(-data[:, idx["opacity"]].astype(np.float32)))
    scale = np.exp(data[:, [idx["scale_0"], idx["scale_1"], idx["scale_2"]]].astype(np.float32))
    rotation = data[:, [idx["rot_0"], idx["rot_1"], idx["rot_2"], idx["rot_3"]]].astype(np.float32)
    norm = np.linalg.norm(rotation, axis=1, keepdims=True)
    rotation = rotation / np.maximum(norm, 1e-8)
    return GaussianCloud(xyz=xyz, rgb=rgb, opacity=opacity, scale=scale, rotation=rotation)
