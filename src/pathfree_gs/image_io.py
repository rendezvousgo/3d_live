from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .types import Frame

IMAGE_SUFFIXES = {".ppm", ".pgm", ".npy", ".jpg", ".jpeg", ".png", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def iter_frames(source: Path, max_frames: int, frame_stride: int, max_image_side: int) -> list[Frame]:
    source = source.resolve()
    if source.is_dir():
        return _iter_image_dir(source, max_frames, frame_stride, max_image_side)
    if source.suffix.lower() in VIDEO_SUFFIXES:
        return _iter_video(source, max_frames, frame_stride, max_image_side)
    if source.suffix.lower() in IMAGE_SUFFIXES:
        image = _resize(load_image(source), max_image_side)
        return [Frame(index=0, source_path=str(source), image=image, timestamp_s=0.0)]
    raise ValueError(f"Unsupported capture source: {source}")


def _iter_image_dir(source: Path, max_frames: int, frame_stride: int, max_image_side: int) -> list[Frame]:
    files = sorted(path for path in source.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ValueError(f"No supported images found in {source}")

    selected = files[:: max(frame_stride, 1)]
    if len(selected) < min(len(files), max_frames):
        selected = files
    selected = selected[:max_frames]

    frames: list[Frame] = []
    for idx, path in enumerate(selected):
        frames.append(Frame(index=idx, source_path=str(path), image=_resize(load_image(path), max_image_side)))
    return frames


def _iter_video(source: Path, max_frames: int, frame_stride: int, max_image_side: int) -> list[Frame]:
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Video input requires opencv-python. Install with: python -m pip install -e \".[video]\""
        ) from exc

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frames: list[Frame] = []
    raw_index = 0
    while len(frames) < max_frames:
        ok, bgr = capture.read()
        if not ok:
            break
        if raw_index % max(frame_stride, 1) == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(
                Frame(
                    index=len(frames),
                    source_path=f"{source}#{raw_index}",
                    image=_resize(rgb, max_image_side),
                    timestamp_s=float(raw_index / fps),
                )
            )
        raw_index += 1
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from video: {source}")
    return frames


def load_image(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        image = np.load(path)
        return _normalize_image_array(image)
    if suffix in {".ppm", ".pgm"}:
        return _load_pnm(path)

    try:
        from PIL import Image  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"Reading {suffix} requires Pillow. Install with: python -m pip install -e \".[image]\""
        ) from exc
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def write_ppm(path: Path, image: np.ndarray) -> None:
    image = _normalize_image_array(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(f"P6\n{image.shape[1]} {image.shape[0]}\n255\n".encode("ascii"))
        handle.write(image.tobytes())


def _load_pnm(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        magic = handle.readline().strip()
        if magic not in {b"P5", b"P6"}:
            raise ValueError(f"Only binary PGM/PPM images are supported: {path}")
        width, height = _read_pnm_dimensions(handle)
        max_value = int(_next_token(handle))
        if max_value <= 0 or max_value > 255:
            raise ValueError(f"Unsupported PNM max value {max_value}: {path}")
        channels = 3 if magic == b"P6" else 1
        data = handle.read(width * height * channels)
    image = np.frombuffer(data, dtype=np.uint8).reshape((height, width, channels))
    if channels == 1:
        image = np.repeat(image, 3, axis=2)
    return image.copy()


def _read_pnm_dimensions(handle: Iterable[bytes]) -> tuple[int, int]:
    width = int(_next_token(handle))
    height = int(_next_token(handle))
    return width, height


def _next_token(handle: Iterable[bytes]) -> bytes:
    token = bytearray()
    while True:
        char = handle.read(1)  # type: ignore[attr-defined]
        if not char:
            break
        if char == b"#":
            handle.readline()  # type: ignore[attr-defined]
            continue
        if char.isspace():
            if token:
                break
            continue
        token.extend(char)
    if not token:
        raise ValueError("Unexpected end of PNM header")
    return bytes(token)


def _resize(image: np.ndarray, max_side: int) -> np.ndarray:
    image = _normalize_image_array(image)
    height, width = image.shape[:2]
    largest = max(height, width)
    if largest <= max_side:
        return image
    scale = max_side / float(largest)
    new_height = max(1, int(round(height * scale)))
    new_width = max(1, int(round(width * scale)))
    y_idx = np.linspace(0, height - 1, new_height).astype(np.int64)
    x_idx = np.linspace(0, width - 1, new_width).astype(np.int64)
    return image[y_idx][:, x_idx]


def _normalize_image_array(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    if image.ndim != 3 or image.shape[2] not in {3, 4}:
        raise ValueError(f"Expected HxWx3 image, got shape {image.shape}")
    if image.shape[2] == 4:
        image = image[:, :, :3]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image
