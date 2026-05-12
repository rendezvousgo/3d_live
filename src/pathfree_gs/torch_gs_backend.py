from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .opencv_sfm_backend import OpenCvSfMGaussianBackend
from .reconstruction import estimate_camera_poses
from .splat import GaussianBackend, HeuristicGaussianBackend
from .types import CameraPose, Frame, GaussianCloud, PipelineConfig


class TorchGaussianSplattingBackend(GaussianBackend):
    """Trainable Gaussian Splatting backend.

    This is not a point-cloud export shim. It initializes Gaussian primitives,
    differentiably splats them into camera views, optimizes position/color/
    opacity/scale against input frames, then writes the trained Gaussian cloud.
    """

    def __init__(
        self,
        init_backend: GaussianBackend | None = None,
        train_steps: int = 180,
        render_side: int = 160,
        learning_rate: float = 0.025,
        device: str | None = None,
    ) -> None:
        self.init_backend = init_backend or OpenCvSfMGaussianBackend()
        self.train_steps = train_steps
        self.render_side = render_side
        self.learning_rate = learning_rate
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def build(
        self,
        frames: list[Frame],
        poses: list[CameraPose],
        config: PipelineConfig,
        workspace: Path | None = None,
    ) -> GaussianCloud:
        print("      [GS] Initializing Gaussian primitives...")
        init_cloud = self._initialize_cloud(frames, poses, config, workspace)
        train_frames = _prepare_training_frames(frames, self.render_side)
        train_poses = estimate_camera_poses(train_frames)

        device = torch.device(self.device)
        print(f"      [GS] Device: {device}")
        max_train_splats = min(len(init_cloud), config.max_splats, 20_000)
        init_cloud = _cap_cloud(init_cloud, max_train_splats)
        print(f"      [GS] Training splats: {len(init_cloud)}")
        print(f"      [GS] Training frames: {len(train_frames)}, render side: {self.render_side}, steps: {self.train_steps}")

        xyz = torch.nn.Parameter(torch.tensor(init_cloud.xyz, dtype=torch.float32, device=device))
        color_logits = torch.nn.Parameter(_inverse_sigmoid(torch.tensor(init_cloud.rgb, dtype=torch.float32, device=device)))
        opacity_logits = torch.nn.Parameter(
            _inverse_sigmoid(torch.tensor(init_cloud.opacity[:, None], dtype=torch.float32, device=device).clamp(0.02, 0.98))
        )
        log_scale = torch.nn.Parameter(torch.log(torch.tensor(init_cloud.scale[:, :1], dtype=torch.float32, device=device).clamp_min(0.004)))

        targets = [torch.tensor(frame.image, dtype=torch.float32, device=device) / 255.0 for frame in train_frames]
        optimizer = torch.optim.Adam([xyz, color_logits, opacity_logits, log_scale], lr=self.learning_rate)

        progress = tqdm(
            range(max(1, self.train_steps)),
            desc="      [GS] Optimizing",
            unit="step",
            dynamic_ncols=True,
            file=sys.stdout,
        )
        for step in progress:
            frame_idx = step % len(train_frames)
            pose = train_poses[frame_idx]
            target = targets[frame_idx]
            rendered, alpha = _render_gaussians(
                xyz,
                torch.sigmoid(color_logits),
                torch.sigmoid(opacity_logits).squeeze(-1),
                torch.exp(log_scale).squeeze(-1),
                pose,
                target.shape[1],
                target.shape[0],
                device,
            )
            loss_rgb = F.l1_loss(rendered, target)
            loss_mask = 0.01 * alpha.mean()
            loss_scale = 0.001 * torch.exp(log_scale).mean()
            loss = loss_rgb + loss_mask + loss_scale
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step == 0 or (step + 1) % 10 == 0 or step + 1 == self.train_steps:
                progress.set_postfix(
                    loss=f"{float(loss.detach().cpu()):.5f}",
                    rgb=f"{float(loss_rgb.detach().cpu()):.5f}",
                )

        with torch.no_grad():
            rgb = torch.sigmoid(color_logits).detach().cpu().numpy().astype(np.float32)
            opacity = torch.sigmoid(opacity_logits).squeeze(-1).detach().cpu().numpy().astype(np.float32)
            scale = torch.exp(log_scale).repeat(1, 3).detach().cpu().numpy().astype(np.float32)
            xyz_np = xyz.detach().cpu().numpy().astype(np.float32)
            rotation = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(xyz_np), 1))
        return GaussianCloud(xyz=xyz_np, rgb=rgb, opacity=opacity, scale=scale, rotation=rotation)

    def _initialize_cloud(
        self,
        frames: list[Frame],
        poses: list[CameraPose],
        config: PipelineConfig,
        workspace: Path | None,
    ) -> GaussianCloud:
        try:
            return self.init_backend.build(frames, poses, config, workspace)
        except Exception:
            return HeuristicGaussianBackend().build(frames, poses, config, workspace)


def _render_gaussians(
    xyz: torch.Tensor,
    rgb: torch.Tensor,
    opacity: torch.Tensor,
    scale: torch.Tensor,
    pose: CameraPose,
    width: int,
    height: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rotation = torch.tensor(pose.rotation, dtype=torch.float32, device=device)
    translation = torch.tensor(pose.translation, dtype=torch.float32, device=device)

    camera = (xyz - translation[None, :]) @ rotation
    z = camera[:, 2].clamp_min(1e-3)
    valid = (camera[:, 2] > 0.05) & (camera[:, 2] < 80.0)
    x = camera[:, 0] / z * pose.focal_px + pose.cx
    y = -camera[:, 1] / z * pose.focal_px + pose.cy
    valid = valid & (x >= -16.0) & (x < width + 16.0) & (y >= -16.0) & (y < height + 16.0)

    if int(valid.sum().detach().cpu()) == 0:
        empty = torch.zeros((height, width, 3), dtype=torch.float32, device=device)
        return empty, empty[..., :1]

    x = x[valid]
    y = y[valid]
    z = z[valid]
    rgb = rgb[valid]
    opacity = opacity[valid]
    radius = (scale[valid] * pose.focal_px / z).clamp(0.75, 5.0)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing="ij",
    )
    image = torch.zeros((height, width, 3), dtype=torch.float32, device=device)
    alpha = torch.zeros((height, width, 1), dtype=torch.float32, device=device)

    order = torch.argsort(z, descending=True)
    # CPU MVP renderer: loop over splats, but each footprint is vectorized.
    for idx in order[: min(len(order), 6000)]:
        cx = x[idx]
        cy = y[idx]
        sigma = radius[idx]
        xmin = torch.clamp(torch.floor(cx - sigma * 3).long(), 0, width - 1)
        xmax = torch.clamp(torch.ceil(cx + sigma * 3).long(), 0, width - 1)
        ymin = torch.clamp(torch.floor(cy - sigma * 3).long(), 0, height - 1)
        ymax = torch.clamp(torch.ceil(cy + sigma * 3).long(), 0, height - 1)
        if xmax <= xmin or ymax <= ymin:
            continue
        patch_x = grid_x[ymin : ymax + 1, xmin : xmax + 1]
        patch_y = grid_y[ymin : ymax + 1, xmin : xmax + 1]
        dist2 = (patch_x - cx).square() + (patch_y - cy).square()
        weight = torch.exp(-0.5 * dist2 / sigma.square()).unsqueeze(-1) * opacity[idx]
        current_alpha = alpha[ymin : ymax + 1, xmin : xmax + 1]
        contribution = (1.0 - current_alpha).clamp_min(0.0) * weight.clamp(0.0, 0.98)
        image[ymin : ymax + 1, xmin : xmax + 1] = (
            image[ymin : ymax + 1, xmin : xmax + 1] + contribution * rgb[idx]
        )
        alpha[ymin : ymax + 1, xmin : xmax + 1] = (current_alpha + contribution).clamp(0.0, 1.0)

    return image.clamp(0.0, 1.0), alpha


def _prepare_training_frames(frames: list[Frame], render_side: int) -> list[Frame]:
    resized: list[Frame] = []
    for frame in frames:
        image = frame.image
        height, width = image.shape[:2]
        scale = render_side / float(max(height, width))
        new_height = max(8, int(round(height * scale)))
        new_width = max(8, int(round(width * scale)))
        y_idx = np.linspace(0, height - 1, new_height).astype(np.int64)
        x_idx = np.linspace(0, width - 1, new_width).astype(np.int64)
        small = image[y_idx][:, x_idx]
        resized.append(Frame(frame.index, frame.source_path, small, frame.timestamp_s))
    return resized


def _inverse_sigmoid(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(1e-4, 1.0 - 1e-4)
    return torch.log(value / (1.0 - value))


def _cap_cloud(cloud: GaussianCloud, max_splats: int) -> GaussianCloud:
    if len(cloud) <= max_splats:
        return cloud
    keep = np.random.default_rng(42).choice(len(cloud), size=max_splats, replace=False)
    return GaussianCloud(
        xyz=cloud.xyz[keep],
        rgb=cloud.rgb[keep],
        opacity=cloud.opacity[keep],
        scale=cloud.scale[keep],
        rotation=cloud.rotation[keep],
    )
