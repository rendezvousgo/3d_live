#!/usr/bin/env bash
# Per-cluster pipeline: hloc COLMAP → splatfacto-big → PLY → flythrough MP4
# Usage: bash train_clusters.sh <clusters_root>
set -euo pipefail

CLUSTERS=${1:-data/clusters}
VENV=.venv_ns/bin
export PYTHONPATH="/home/ubuntu/gs_test/.venv_ns/lib/python3.12/site-packages/hloc/third_party"
export TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0+PTX"

for c in "$CLUSTERS"/cluster_*/; do
  name=$(basename "$c")
  n=$(ls "$c/images" 2>/dev/null | wc -l)
  echo "=== $name ($n frames) ==="
  if [ "$n" -lt 20 ]; then
    echo "skip $name (too few frames)"; continue
  fi
  proc_dir="data/nerfstudio/$name"
  out_dir="outputs/$name"
  run_dir="runs/$name"
  if [ ! -f "$proc_dir/transforms.json" ]; then
    rm -rf "$proc_dir"
    $VENV/ns-process-data images \
      --data "$c/images" --output-dir "$proc_dir" \
      --matching-method exhaustive --sfm-tool hloc \
      --feature-type superpoint_aachen --matcher-type superglue \
      --num-downscales 2
  fi
  n_pose=$(python3 -c "import json; print(len(json.load(open('$proc_dir/transforms.json'))['frames']))" 2>/dev/null || echo 0)
  echo "  matched poses: $n_pose / $n"
  if [ "$n_pose" -lt 15 ]; then
    echo "  skip $name (registration too low)"; continue
  fi

  ts=$(ls "$out_dir" 2>/dev/null | tail -1) || true
  if [ -z "${ts:-}" ] || [ ! -f "$out_dir/$ts/config.yml" ]; then
    $VENV/ns-train splatfacto-big \
      --output-dir "$out_dir" \
      --max-num-iterations 30000 \
      --viewer.quit-on-train-completion True --vis tensorboard \
      --pipeline.model.use-scale-regularization True \
      --pipeline.model.max-gauss-ratio 5.0 \
      --pipeline.model.cull-alpha-thresh 0.005 \
      --pipeline.model.densify-grad-thresh 0.0006 \
      nerfstudio-data --data "$proc_dir" --downscale-factor 1
  fi
  cfg=$(find "$out_dir" -name config.yml | head -1)
  mkdir -p "$run_dir"
  $VENV/python -c "
import torch.serialization, numpy.core.multiarray, numpy
torch.serialization.add_safe_globals([numpy.core.multiarray.scalar, numpy.dtype, numpy.dtypes.Float64DType, numpy.dtypes.Float32DType, numpy.dtypes.Int64DType, numpy.dtypes.Int32DType])
from nerfstudio.scripts.exporter import ExportGaussianSplat
import pathlib
ExportGaussianSplat(load_config=pathlib.Path('$cfg'), output_dir=pathlib.Path('$run_dir')).main()
"
  $VENV/ns-render interpolate \
    --load-config "$cfg" \
    --output-path "$run_dir/flythrough.mp4" \
    --interpolation-steps 18 --frame-rate 30 \
    --downscale-factor 1.0 --output-format video
  cp "$run_dir/flythrough.mp4" "/home/ubuntu/Desktop/${name}_flythrough.mp4" || true
  echo "=== $name DONE: PLY=$run_dir/splat.ply VIDEO=Desktop/${name}_flythrough.mp4 ==="
done
echo "ALL CLUSTERS DONE"
