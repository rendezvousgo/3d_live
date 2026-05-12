from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .accessibility import infer_accessibility_features
from .image_io import iter_frames, write_ppm
from .privacy import PrivacyFilter
from .reconstruction import estimate_camera_poses
from .splat import GaussianBackend, HeuristicGaussianBackend, write_3dgs_ply
from .types import PipelineConfig, PipelineResult


class CapturePipeline:
    def __init__(self, backend: GaussianBackend | None = None) -> None:
        self.backend = backend or HeuristicGaussianBackend()

    def run(self, source: str | Path, output_dir: str | Path, config: PipelineConfig | None = None) -> PipelineResult:
        config = config or PipelineConfig()
        source_path = Path(source)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        print("[1/5] Loading frames...")
        frames = iter_frames(source_path, config.max_frames, config.frame_stride, config.max_image_side)
        print(f"      Loaded {len(frames)} frame(s)")

        print("[2/5] Applying privacy filter...")
        privacy = PrivacyFilter(enabled=config.privacy_filter)
        frames = privacy.apply(frames)

        preview_dir = out / "frames"
        for frame in frames[: min(len(frames), 8)]:
            write_ppm(preview_dir / f"frame_{frame.index:04d}.ppm", frame.image)

        print("[3/5] Estimating initial camera poses...")
        poses = estimate_camera_poses(frames)
        print(f"[4/5] Building Gaussian Splatting scene with {self.backend.__class__.__name__}...")
        backend_workspace = out / "backend_workspace"
        cloud = self.backend.build(frames, poses, config, backend_workspace)
        print(f"      Built {len(cloud)} Gaussian splat(s)")

        print("[5/5] Writing outputs...")
        features = infer_accessibility_features(frames, config.device_profile)

        ply_path = out / "scene_gaussians.ply"
        accessibility_path = out / "accessibility_features.json"
        manifest_path = out / "manifest.json"
        report_path = out / "capture_report.md"

        write_3dgs_ply(ply_path, cloud)
        accessibility_path.write_text(
            json.dumps([feature.to_dict() for feature in features], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest = {
            "schema": "pathfree.gs_mvp.v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "scene_name": config.scene_name,
            "source": str(source_path.resolve()),
            "frame_count": len(frames),
            "splat_count": len(cloud),
            "backend": self.backend.__class__.__name__,
            "device_profile": config.device_profile,
            "config": {
                "max_frames": config.max_frames,
                "frame_stride": config.frame_stride,
                "max_image_side": config.max_image_side,
                "splat_sample_stride": config.splat_sample_stride,
                "max_splats": config.max_splats,
                "privacy_filter": config.privacy_filter,
            },
            "outputs": {
                "gaussian_ply": ply_path.name,
                "accessibility_features": accessibility_path.name,
                "report": report_path.name,
                "viewer": "viewer.html",
                "preview_frames": "frames/",
            },
            "warnings": privacy.warnings,
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        report_path.write_text(
            _render_report(config, self.backend.__class__.__name__, len(frames), len(cloud), features, privacy.warnings),
            encoding="utf-8",
        )

        return PipelineResult(
            output_dir=out,
            ply_path=ply_path,
            accessibility_path=accessibility_path,
            manifest_path=manifest_path,
            report_path=report_path,
            splat_count=len(cloud),
            frame_count=len(frames),
            warnings=privacy.warnings,
        )


def _render_report(
    config: PipelineConfig,
    backend_name: str,
    frame_count: int,
    splat_count: int,
    features: list,
    warnings: list[str],
) -> str:
    warning_lines = "\n".join(f"- {warning}" for warning in warnings) if warnings else "- 없음"
    feature_lines = "\n".join(
        f"- frame {item.frame_index}: {item.feature_type} ({item.severity}, confidence={item.confidence:.2f})"
        for item in features[:30]
    )
    if not feature_lines:
        feature_lines = "- 접근성 후보가 충분한 신뢰도로 감지되지 않았습니다."
    return f"""# PathFree Capture Report

## Summary

- Scene: {config.scene_name}
- Device profile: {config.device_profile}
- Frames processed: {frame_count}
- Gaussian splats: {splat_count}
- Backend: {backend_name}

## Accessibility Candidates

{feature_lines}

## Warnings

{warning_lines}

## 운영 메모

이 결과는 현장 검수 전 참고 정보입니다. 문턱 높이, 경사도, 유효 폭 같은 수치형 접근성 판정은 ARCore/ARKit 실측 또는 사람이 검수한 값으로 보강해야 합니다.
"""
