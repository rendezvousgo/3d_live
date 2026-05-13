from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pathfree_gs.colmap_backend import _load_colmap_points
from pathfree_gs.opencv_sfm_backend import OpenCvSfMGaussianBackend
from pathfree_gs.image_io import write_ppm
from pathfree_gs.pipeline import CapturePipeline
from pathfree_gs.splat import write_3dgs_ply
from pathfree_gs.splatfacto_backend import (
    SplatfactoBackend,
    _load_splatfacto_ply,
)
from pathfree_gs.torch_gs_backend import TorchGaussianSplattingBackend
from pathfree_gs.types import GaussianCloud, PipelineConfig


class PipelineTest(unittest.TestCase):
    def test_frame_directory_to_gaussian_outputs(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = root / "frames"
            frames.mkdir()
            for idx in range(3):
                image = np.zeros((48, 64, 3), dtype=np.uint8)
                image[:, :, 0] = 40 + idx * 30
                image[:, :, 1] = np.linspace(30, 220, 48, dtype=np.uint8)[:, None]
                image[30:33, 8:56, :] = 255
                write_ppm(frames / f"{idx:04d}.ppm", image)

            output = root / "out"
            result = CapturePipeline().run(
                frames,
                output,
                PipelineConfig(
                    max_frames=3,
                    frame_stride=1,
                    max_image_side=64,
                    splat_sample_stride=8,
                    max_splats=5000,
                    privacy_filter=False,
                ),
            )

            self.assertEqual(result.frame_count, 3)
            self.assertGreater(result.splat_count, 0)
            self.assertTrue(result.ply_path.exists())
            self.assertTrue(result.accessibility_path.exists())
            self.assertTrue(result.manifest_path.exists())

            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], "pathfree.gs_mvp.v1")
            self.assertEqual(manifest["splat_count"], result.splat_count)

    def test_colmap_points_convert_to_gaussian_cloud(self) -> None:
        with TemporaryDirectory() as tmp:
            points = Path(tmp) / "points3D.txt"
            points.write_text(
                "\n".join(
                    [
                        "# POINT3D_ID X Y Z R G B ERROR TRACK[]",
                        "1 0.0 0.0 1.0 255 0 0 0.25 1 2",
                        "2 1.0 0.0 1.5 0 255 0 0.50 2 3",
                    ]
                ),
                encoding="utf-8",
            )

            cloud = _load_colmap_points(points, max_splats=100)
            self.assertEqual(len(cloud), 2)
            self.assertEqual(tuple(cloud.xyz.shape), (2, 3))
            self.assertAlmostEqual(float(cloud.rgb[0, 0]), 1.0)
            self.assertGreater(float(cloud.opacity[0]), float(cloud.opacity[1]))

    def test_opencv_sfm_backend_constructs(self) -> None:
        backend = OpenCvSfMGaussianBackend(max_features=200)
        self.assertEqual(backend.max_features, 200)

    def test_torch_gaussian_splatting_backend_constructs(self) -> None:
        backend = TorchGaussianSplattingBackend(train_steps=1, render_side=32, learning_rate=0.01, device="cpu")
        self.assertEqual(backend.train_steps, 1)
        self.assertEqual(backend.render_side, 32)

    def test_splatfacto_backend_constructs(self) -> None:
        backend = SplatfactoBackend(max_iterations=1000, num_target_frames=80)
        self.assertEqual(backend.max_iterations, 1000)
        self.assertEqual(backend.num_target_frames, 80)
        # CLI 가 PATH 검사를 build 시점까지 미루는지 확인
        self.assertIsNone(getattr(backend, "_validated_path", None))

    def test_splatfacto_backend_complains_when_ns_train_missing(self) -> None:
        backend = SplatfactoBackend(
            ns_process="definitely-not-on-path-xyz",
            ns_train="definitely-not-on-path-xyz",
            ns_export="definitely-not-on-path-xyz",
        )
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp) / "ws"
            frames = []
            for idx in range(8):
                image = np.zeros((32, 48, 3), dtype=np.uint8)
                image[..., idx % 3] = 200
                from pathfree_gs.types import Frame
                frames.append(Frame(idx, f"mock_{idx}", image, float(idx) / 24))
            with self.assertRaises(RuntimeError) as cm:
                backend.build(frames, [], PipelineConfig(), workspace)
            self.assertIn("nerfstudio", str(cm.exception).lower())

    def test_splatfacto_ply_loader_round_trip(self) -> None:
        """SplatfactoBackend 의 PLY loader 가 graphdeco 호환 PLY 를 읽는지 확인."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "round.ply"
            cloud = GaussianCloud(
                xyz=np.array([[0.1, 0.2, 1.0], [-0.5, 0.0, 2.0]], dtype=np.float32),
                rgb=np.array([[0.8, 0.2, 0.1], [0.1, 0.5, 0.9]], dtype=np.float32),
                opacity=np.array([0.7, 0.4], dtype=np.float32),
                scale=np.array([[0.1, 0.05, 0.2], [0.08, 0.08, 0.08]], dtype=np.float32),
                rotation=np.array([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]], dtype=np.float32),
            )
            write_3dgs_ply(path, cloud)
            loaded = _load_splatfacto_ply(path)
            self.assertEqual(len(loaded), 2)
            np.testing.assert_allclose(loaded.xyz, cloud.xyz, atol=1e-4)
            np.testing.assert_allclose(loaded.rgb, cloud.rgb, atol=1e-3)
            np.testing.assert_allclose(loaded.scale, cloud.scale, atol=1e-4)
            # rotation 은 정규화되어 저장되므로 단위 길이 확인
            norms = np.linalg.norm(loaded.rotation, axis=1)
            np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)

    def test_ply_header_is_graphdeco_compatible(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gaussians.ply"
            cloud = GaussianCloud(
                xyz=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
                rgb=np.array([[0.5, 0.25, 0.75]], dtype=np.float32),
                opacity=np.array([0.5], dtype=np.float32),
                scale=np.array([[0.1, 0.1, 0.1]], dtype=np.float32),
                rotation=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            )
            write_3dgs_ply(path, cloud)
            text = path.read_text(encoding="ascii")
            self.assertIn("property float f_dc_0", text)
            self.assertIn("property float f_rest_44", text)
            self.assertIn("property float opacity", text)
            self.assertIn("property float scale_2", text)
            self.assertIn("property float rot_3", text)


if __name__ == "__main__":
    unittest.main()
