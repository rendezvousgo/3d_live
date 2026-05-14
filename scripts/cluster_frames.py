"""Cluster phone-video frames by DINOv2 + temporal feature.

Uses agglomerative clustering with a feature vector that combines DINOv2 CLS
embedding (semantic) with a temporal index (sequential coherence). This is
appropriate when the operator walks through rooms one at a time.

Usage: python cluster_frames.py <frames_dir> <out_dir> [n_clusters]
"""
from __future__ import annotations
import sys, json, shutil
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoImageProcessor
from sklearn.cluster import AgglomerativeClustering


def main(frames_dir: Path, out_dir: Path, n_clusters: int = 5,
         temporal_weight: float = 1.5, min_cluster_keep: int = 15) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted([p for p in frames_dir.iterdir()
                     if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    print(f"found {len(images)} frames", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading DINOv2 (device={device})", flush=True)
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()

    feats = []
    with torch.no_grad():
        for i, p in enumerate(images):
            img = Image.open(p).convert("RGB").resize((224, 224))
            inputs = proc(images=img, return_tensors="pt").to(device)
            out = model(**inputs)
            cls = out.last_hidden_state[:, 0].cpu().numpy().astype(np.float32)[0]
            feats.append(cls / (np.linalg.norm(cls) + 1e-9))
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(images)}", flush=True)
    X = np.stack(feats)
    N = len(images)
    t = np.linspace(0, temporal_weight, N).reshape(-1, 1).astype(np.float32)
    Xt = np.concatenate([X, t], axis=1)

    print(f"feats shape (with temporal): {Xt.shape}", flush=True)
    print(f"agglomerative clustering, k={n_clusters}", flush=True)
    labels = AgglomerativeClustering(
        n_clusters=n_clusters, metric="euclidean", linkage="ward"
    ).fit_predict(Xt)

    # smooth labels (1-D median filter, window 5)
    smoothed = labels.copy()
    for i in range(N):
        lo, hi = max(0, i-2), min(N, i+3)
        window = labels[lo:hi]
        vals, counts = np.unique(window, return_counts=True)
        smoothed[i] = vals[counts.argmax()]
    labels = smoothed

    summary = []
    for k in range(n_clusters):
        idx = np.where(labels == k)[0]
        if len(idx) < min_cluster_keep:
            print(f"cluster {k}: {len(idx)} frames — DROPPED (below threshold)", flush=True)
            continue
        cdir = out_dir / f"cluster_{k:02d}"
        cdir.mkdir(exist_ok=True)
        cimg = cdir / "images"
        cimg.mkdir(exist_ok=True)
        for i in idx:
            src = images[i]
            dst = cimg / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
        summary.append({
            "cluster": int(k),
            "n_frames": int(len(idx)),
            "first_frame": images[idx[0]].name,
            "last_frame": images[idx[-1]].name,
            "first_idx": int(idx[0]),
            "last_idx": int(idx[-1]),
        })
        print(f"cluster {k}: {len(idx)} frames ({images[idx[0]].name} .. {images[idx[-1]].name})", flush=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"done. summary in {out_dir/'summary.json'}", flush=True)


if __name__ == "__main__":
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    main(Path(sys.argv[1]), Path(sys.argv[2]), n_clusters=k)
