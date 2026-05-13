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
        # 3축 학습 가능 scale
        init_scale = np.maximum(init_cloud.scale, 0.004)
        if init_scale.shape[1] == 1:
            init_scale = np.repeat(init_scale, 3, axis=1)
        log_scale = torch.nn.Parameter(torch.log(torch.tensor(init_scale[:, :3], dtype=torch.float32, device=device)))
        # 학습 가능 rotation (quaternion, w,x,y,z)
        init_rot = init_cloud.rotation if init_cloud.rotation.shape[1] == 4 else np.tile([1, 0, 0, 0], (len(init_cloud), 1))
        rotation_quat = torch.nn.Parameter(torch.tensor(init_rot, dtype=torch.float32, device=device))

        targets = [torch.tensor(frame.image, dtype=torch.float32, device=device) / 255.0 for frame in train_frames]
        # xyz lr은 따로 낮춤 (스케일/회전이 폭주하는 걸 막기 위해)
        optimizer = torch.optim.Adam([
            {"params": [xyz], "lr": self.learning_rate * 0.4},
            {"params": [color_logits], "lr": self.learning_rate},
            {"params": [opacity_logits], "lr": self.learning_rate},
            {"params": [log_scale], "lr": self.learning_rate * 0.6},
            {"params": [rotation_quat], "lr": self.learning_rate * 0.3},
        ])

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
            rendered, alpha = _render_gaussians_aniso(
                xyz,
                torch.sigmoid(color_logits),
                torch.sigmoid(opacity_logits).squeeze(-1),
                torch.exp(log_scale),  # 3축
                rotation_quat,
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
            scale = torch.exp(log_scale).detach().cpu().numpy().astype(np.float32)
            xyz_np = xyz.detach().cpu().numpy().astype(np.float32)
            # quaternion 정규화 후 저장
            q = rotation_quat.detach()
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            rotation = q.cpu().numpy().astype(np.float32)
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


def _quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """단위화 후 (N,4) w,x,y,z 쿼터니언 → (N,3,3) 회전행렬."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    row0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=-1)
    row1 = torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], dim=-1)
    row2 = torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _render_gaussians_aniso(
    xyz: torch.Tensor,
    rgb: torch.Tensor,
    opacity: torch.Tensor,
    scale3: torch.Tensor,  # (N, 3)
    quat: torch.Tensor,    # (N, 4)
    pose: CameraPose,
    width: int,
    height: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Anisotropic Gaussian splatting (approximated):
    각 splat의 3D 공분산 Σ = R diag(s²) Rᵀ.
    카메라 프레임으로 보내고 affine Jacobian 으로 2D 공분산 산출.
    스크린상 footprint는 최대 고유값 sqrt 로 결정 (간이 등방성 근사하지만
    rotation/scale 파라미터가 학습됨)."""
    R_view = torch.tensor(pose.rotation, dtype=torch.float32, device=device)
    t_view = torch.tensor(pose.translation, dtype=torch.float32, device=device)

    # 카메라 프레임 좌표
    camera = (xyz - t_view[None, :]) @ R_view
    z = camera[:, 2].clamp_min(1e-3)
    valid = (camera[:, 2] > 0.05) & (camera[:, 2] < 80.0)
    x_pix = camera[:, 0] / z * pose.focal_px + pose.cx
    y_pix = -camera[:, 1] / z * pose.focal_px + pose.cy
    valid = valid & (x_pix >= -16.0) & (x_pix < width + 16.0) & (y_pix >= -16.0) & (y_pix < height + 16.0)

    if int(valid.sum().detach().cpu()) == 0:
        empty = torch.zeros((height, width, 3), dtype=torch.float32, device=device)
        return empty, empty[..., :1]

    # world frame 3D 축: a_i = s_i * r_i (r_i = R_quat 의 i번째 열)
    R_quat = _quat_to_matrix(quat[valid])  # (M, 3, 3)
    s_xyz = scale3[valid].clamp(1e-4, 2.0)
    M_world = R_quat * s_xyz.unsqueeze(-2)  # (M, 3, 3), each column is s_i * r_i
    # 카메라 프레임으로
    # M_cam = R_view.T @ M_world  (R_view 가 camera-to-world 회전이라 가정 - reconstruction.py 컨벤션)
    # 본 코드 컨벤션: camera = (xyz - t) @ R_view → R_view 는 world-to-camera basis 변환
    M_cam = torch.einsum("ij,njk->nik", R_view.transpose(0, 1), M_world)  # (M, 3, 3)
    # 각 splat 중심의 카메라 z
    z_v = camera[valid, 2].clamp_min(0.05)
    # 2x3 perspective Jacobian (per splat)
    fx = float(pose.focal_px)
    fy = float(pose.focal_px)
    xc = camera[valid, 0]
    yc = camera[valid, 1]
    # 화면 y 는 -y/z 라서 Jacobian 도 부호 반전
    # u = fx * x/z + cx, v = -fy * y/z + cy
    # du/dx = fx/z, du/dz = -fx*x/z^2
    # dv/dy = -fy/z, dv/dz = fy*y/z^2
    J = torch.zeros((z_v.shape[0], 2, 3), dtype=torch.float32, device=device)
    J[:, 0, 0] = fx / z_v
    J[:, 0, 2] = -fx * xc / (z_v * z_v)
    J[:, 1, 1] = -fy / z_v
    J[:, 1, 2] = fy * yc / (z_v * z_v)
    # 2D 축 projection: a2_i = J @ a_i (carmera frame)
    M_2d = torch.einsum("nij,njk->nik", J, M_cam)  # (M, 2, 3) — 3축 각각의 2D projection
    # 2D 공분산: Σ2 = Σ_i a2_i a2_iᵀ
    Sigma2 = torch.einsum("nij,nkj->nik", M_2d, M_2d)  # (M, 2, 2)
    # 고유값 기반 footprint (최대 분산 sqrt). 안정성 위해 trace + det 사용
    a = Sigma2[:, 0, 0]
    b = Sigma2[:, 0, 1]
    d = Sigma2[:, 1, 1]
    tr = (a + d) * 0.5
    delta = torch.sqrt(((a - d) * 0.5).pow(2) + b * b + 1e-12)
    lam_max = (tr + delta).clamp_min(1e-6)
    sigma = lam_max.sqrt().clamp(0.75, 8.0)

    # 색/opacity 마스킹
    x_v = x_pix[valid]
    y_v = y_pix[valid]
    rgb_v = rgb[valid]
    op_v = opacity[valid]

    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device),
        torch.arange(width, dtype=torch.float32, device=device),
        indexing="ij",
    )
    image = torch.zeros((height, width, 3), dtype=torch.float32, device=device)
    alpha = torch.zeros((height, width, 1), dtype=torch.float32, device=device)
    order = torch.argsort(z_v, descending=True)
    for idx in order[: min(len(order), 6000)]:
        cx = x_v[idx]
        cy = y_v[idx]
        sg = sigma[idx]
        xmin = torch.clamp(torch.floor(cx - sg * 3).long(), 0, width - 1)
        xmax = torch.clamp(torch.ceil(cx + sg * 3).long(), 0, width - 1)
        ymin = torch.clamp(torch.floor(cy - sg * 3).long(), 0, height - 1)
        ymax = torch.clamp(torch.ceil(cy + sg * 3).long(), 0, height - 1)
        if xmax <= xmin or ymax <= ymin:
            continue
        patch_x = grid_x[ymin: ymax + 1, xmin: xmax + 1]
        patch_y = grid_y[ymin: ymax + 1, xmin: xmax + 1]
        dist2 = (patch_x - cx).square() + (patch_y - cy).square()
        weight = torch.exp(-0.5 * dist2 / sg.square()).unsqueeze(-1) * op_v[idx]
        current_alpha = alpha[ymin: ymax + 1, xmin: xmax + 1]
        contribution = (1.0 - current_alpha).clamp_min(0.0) * weight.clamp(0.0, 0.98)
        image[ymin: ymax + 1, xmin: xmax + 1] = image[ymin: ymax + 1, xmin: xmax + 1] + contribution * rgb_v[idx]
        alpha[ymin: ymax + 1, xmin: xmax + 1] = (current_alpha + contribution).clamp(0.0, 1.0)
    return image.clamp(0.0, 1.0), alpha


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
