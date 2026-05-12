from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814


def read_graphdeco_ply(path: Path) -> dict[str, np.ndarray]:
    lines = path.read_text(encoding="ascii").splitlines()
    if not lines or lines[0].strip() != "ply":
        raise ValueError(f"Not a PLY file: {path}")

    properties: list[str] = []
    vertex_count = 0
    header_end = -1
    for idx, line in enumerate(lines):
        if line.startswith("element vertex "):
            vertex_count = int(line.split()[-1])
        elif line.startswith("property float "):
            properties.append(line.split()[-1])
        elif line == "end_header":
            header_end = idx + 1
            break
    if header_end < 0:
        raise ValueError(f"PLY header is missing end_header: {path}")

    rows = []
    for line in lines[header_end : header_end + vertex_count]:
        if line.strip():
            rows.append([float(part) for part in line.split()])
    data = np.asarray(rows, dtype=np.float32)
    if data.shape[0] != vertex_count:
        raise ValueError(f"Expected {vertex_count} vertices, got {data.shape[0]}")
    index = {name: idx for idx, name in enumerate(properties)}

    xyz = np.stack([data[:, index["x"]], data[:, index["y"]], data[:, index["z"]]], axis=1)
    f_dc = np.stack([data[:, index["f_dc_0"]], data[:, index["f_dc_1"]], data[:, index["f_dc_2"]]], axis=1)
    rgb = np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0)
    scale_names = ["scale_0", "scale_1", "scale_2"]
    if all(name in index for name in scale_names):
        scale = np.exp(np.stack([data[:, index[name]] for name in scale_names], axis=1))
    else:
        scale = np.full_like(xyz, 0.03)
    return {"xyz": xyz, "rgb": rgb, "scale": scale}


def write_html_viewer(ply_path: Path, html_path: Path, title: str = "PathFree 3DGS Viewer") -> None:
    cloud = read_graphdeco_ply(ply_path)
    xyz = cloud["xyz"]
    center = xyz.mean(axis=0)
    radius = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)) or 1.0)
    payload = {
        "points": np.round(xyz, 5).tolist(),
        "colors": np.round(cloud["rgb"], 5).tolist(),
        "scales": np.round(cloud["scale"].mean(axis=1), 5).tolist(),
        "center": np.round(center, 5).tolist(),
        "radius": radius,
    }
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(_render_html(title, payload), encoding="utf-8")


def _render_html(title: str, payload: dict) -> str:
    data = json.dumps(payload, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    html, body {{ margin: 0; width: 100%; height: 100%; overflow: hidden; background: #101114; color: #e9edf2; font-family: Arial, sans-serif; }}
    canvas {{ display: block; width: 100vw; height: 100vh; cursor: grab; }}
    canvas:active {{ cursor: grabbing; }}
    .hud {{
      position: fixed; left: 16px; top: 16px; padding: 10px 12px;
      background: rgba(16,17,20,.78); border: 1px solid rgba(255,255,255,.16); border-radius: 8px;
      font-size: 13px; line-height: 1.45; max-width: 360px;
    }}
    .hud b {{ display: block; margin-bottom: 4px; font-size: 14px; }}
  </style>
</head>
<body>
<canvas id="view"></canvas>
<div class="hud"><b>{title}</b>Drag: rotate / Wheel: zoom / Right drag: pan<br>Points: <span id="count"></span></div>
<script>
const DATA = {data};
const canvas = document.getElementById('view');
const ctx = canvas.getContext('2d');
document.getElementById('count').textContent = DATA.points.length.toLocaleString();

let yaw = 0.25;
let pitch = -0.2;
let distance = Math.max(DATA.radius * 1.35, 1);
let panX = 0, panY = 0;
let dragging = false, rightDrag = false, lastX = 0, lastY = 0;

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(innerWidth * dpr);
  canvas.height = Math.floor(innerHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}}
window.addEventListener('resize', resize);
canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('mousedown', e => {{ dragging = true; rightDrag = e.button === 2; lastX = e.clientX; lastY = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  if (rightDrag) {{ panX += dx; panY += dy; }}
  else {{
    yaw += dx * 0.006;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + dy * 0.006));
  }}
  draw();
}});
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  distance *= Math.exp(e.deltaY * 0.001);
  distance = Math.max(DATA.radius * 0.05, Math.min(DATA.radius * 8, distance));
  draw();
}}, {{ passive: false }});

function project(p) {{
  const x0 = p[0] - DATA.center[0], y0 = p[1] - DATA.center[1], z0 = p[2] - DATA.center[2];
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = cy * x0 + sy * z0;
  const z1 = -sy * x0 + cy * z0;
  const y1 = cp * y0 - sp * z1;
  const z2 = sp * y0 + cp * z1 + distance;
  const f = Math.min(innerWidth, innerHeight) * 0.9;
  return [innerWidth / 2 + panX + x1 / z2 * f, innerHeight / 2 + panY - y1 / z2 * f, z2];
}}

function draw() {{
  ctx.fillStyle = '#101114';
  ctx.fillRect(0, 0, innerWidth, innerHeight);
  const items = [];
  for (let i = 0; i < DATA.points.length; i++) {{
    const q = project(DATA.points[i]);
    if (q[2] <= 0.01) continue;
    items.push([q[2], q[0], q[1], i]);
  }}
  items.sort((a, b) => b[0] - a[0]);
  for (const item of items) {{
    const i = item[3], c = DATA.colors[i];
    const size = Math.max(1.2, Math.min(9, DATA.scales[i] * 900 / item[0]));
    ctx.fillStyle = `rgb(${{Math.round(c[0]*255)}},${{Math.round(c[1]*255)}},${{Math.round(c[2]*255)}})`;
    ctx.globalAlpha = 0.78;
    ctx.beginPath();
    ctx.arc(item[1], item[2], size, 0, Math.PI * 2);
    ctx.fill();
  }}
  ctx.globalAlpha = 1;
}}
resize();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a self-contained HTML viewer for PathFree 3DGS PLY output.")
    parser.add_argument("ply", help="Input scene_gaussians.ply")
    parser.add_argument("--output", "-o", help="Output HTML path. Defaults to viewer.html next to the PLY.")
    args = parser.parse_args(argv)
    ply_path = Path(args.ply)
    output = Path(args.output) if args.output else ply_path.with_name("viewer.html")
    write_html_viewer(ply_path, output)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
