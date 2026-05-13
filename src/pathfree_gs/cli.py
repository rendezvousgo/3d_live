from __future__ import annotations

import argparse
from pathlib import Path

from .colmap_backend import ColmapGaussianBackend
from .opencv_sfm_backend import OpenCvSfMGaussianBackend
from .pipeline import CapturePipeline
from .splat import HeuristicGaussianBackend
from .splatfacto_backend import SplatfactoBackend
from .torch_gs_backend import TorchGaussianSplattingBackend
from .viewer import write_html_viewer
from .types import PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pathfree-gs",
        description="Build MVP Gaussian Splatting assets from a phone video or frame directory.",
    )
    parser.add_argument("source", help="Input video file, image file, or frame directory.")
    parser.add_argument("--output", "-o", required=True, help="Output directory.")
    parser.add_argument("--scene-name", default="pathfree-capture", help="Scene name stored in manifest.")
    parser.add_argument("--max-frames", type=int, default=32, help="Maximum frames to process.")
    parser.add_argument("--frame-stride", type=int, default=10, help="Read every Nth frame from video/image directory.")
    parser.add_argument("--max-image-side", type=int, default=960, help="Resize images so the longest side is at most this.")
    parser.add_argument("--splat-sample-stride", type=int, default=12, help="Pixel stride for Gaussian sampling.")
    parser.add_argument("--max-splats", type=int, default=250_000, help="Hard cap on generated splats.")
    parser.add_argument(
        "--backend",
        default="splatfacto",
        choices=["splatfacto", "torch-gs", "opencv-sfm", "colmap", "heuristic"],
        help=(
            "Reconstruction backend. 'splatfacto' (default) delegates 3DGS training to "
            "nerfstudio + gsplat — requires CUDA GPU. 'torch-gs/opencv-sfm/colmap' are "
            "legacy local backends. 'heuristic' is for offline pipeline checks only."
        ),
    )
    parser.add_argument("--ns-max-iterations", type=int, default=7000, help="splatfacto training iterations.")
    parser.add_argument("--ns-target-frames", type=int, default=None, help="Frame count target passed to ns-process-data.")
    parser.add_argument("--gs-steps", type=int, default=180, help="(legacy torch-gs) optimization steps.")
    parser.add_argument("--gs-render-side", type=int, default=160, help="(legacy torch-gs) training render size for the longest image side.")
    parser.add_argument("--gs-lr", type=float, default=0.025, help="(legacy torch-gs) optimizer learning rate.")
    parser.add_argument("--colmap-path", default="colmap", help="Path to colmap executable (legacy colmap backend).")
    parser.add_argument("--colmap-use-gpu", action="store_true", help="Enable COLMAP GPU SIFT if available (legacy colmap backend).")
    parser.add_argument(
        "--device-profile",
        default="wheelchair",
        choices=["wheelchair", "manual-wheelchair", "stroller", "walker", "low-vision"],
        help="Accessibility profile used for hints.",
    )
    parser.add_argument("--no-privacy-filter", action="store_true", help="Disable best-effort face blur.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = PipelineConfig(
        max_frames=args.max_frames,
        frame_stride=args.frame_stride,
        max_image_side=args.max_image_side,
        splat_sample_stride=args.splat_sample_stride,
        max_splats=args.max_splats,
        privacy_filter=not args.no_privacy_filter,
        device_profile=args.device_profile,
        scene_name=args.scene_name,
    )
    if args.backend == "splatfacto":
        backend = SplatfactoBackend(
            max_iterations=args.ns_max_iterations,
            num_target_frames=args.ns_target_frames,
        )
    elif args.backend == "torch-gs":
        backend = TorchGaussianSplattingBackend(
            train_steps=args.gs_steps,
            render_side=args.gs_render_side,
            learning_rate=args.gs_lr,
        )
    elif args.backend == "opencv-sfm":
        backend = OpenCvSfMGaussianBackend()
    elif args.backend == "colmap":
        backend = ColmapGaussianBackend(colmap_path=args.colmap_path, use_gpu=args.colmap_use_gpu)
    else:
        backend = HeuristicGaussianBackend()

    result = CapturePipeline(backend=backend).run(Path(args.source), Path(args.output), config)
    viewer_path = result.output_dir / "viewer.html"
    write_html_viewer(result.ply_path, viewer_path)
    print(f"Processed {result.frame_count} frames")
    print(f"Wrote {result.splat_count} Gaussian splats to {result.ply_path}")
    print(f"Wrote accessibility features to {result.accessibility_path}")
    print(f"Wrote interactive viewer to {viewer_path}")
    if result.warnings:
        print("Warnings:")
        for warning in result.warnings:
            print(f"- {warning}")
    return 0
