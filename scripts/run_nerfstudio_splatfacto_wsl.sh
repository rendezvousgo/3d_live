#!/usr/bin/env bash
set -euo pipefail

INPUT="${1:-data/captures/KakaoTalk_20260512_142224547.mp4}"
RUN_NAME="${2:-kakao_splatfacto}"
FRAMES="${FRAMES:-90}"
MAX_ITERS="${MAX_ITERS:-7000}"

DATA_DIR="data/nerfstudio/${RUN_NAME}"
OUTPUT_DIR="outputs/${RUN_NAME}"

echo "[PathFree/nerfstudio] Input: ${INPUT}"
echo "[PathFree/nerfstudio] Processed data: ${DATA_DIR}"
echo "[PathFree/nerfstudio] Output: ${OUTPUT_DIR}"

if [[ ! -f "${INPUT}" ]]; then
  echo "Input video not found: ${INPUT}" >&2
  exit 1
fi

if ! command -v ns-process-data >/dev/null 2>&1 || ! command -v ns-train >/dev/null 2>&1; then
  cat >&2 <<'EOF'
Nerfstudio CLI was not found.

Install a real Nerfstudio/Splatfacto environment first.

Recommended WSL/Linux setup:

  conda create --name nerfstudio -y python=3.8
  conda activate nerfstudio
  python -m pip install --upgrade pip
  pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
  conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit
  pip install ninja git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
  pip install nerfstudio
  ns-install-cli

COLMAP and FFmpeg are required for video processing:

  sudo apt update
  sudo apt install -y colmap ffmpeg

After installing, run this script again from the repository root.
EOF
  exit 2
fi

if ! command -v colmap >/dev/null 2>&1; then
  echo "COLMAP is required by ns-process-data video. Install with: sudo apt install -y colmap" >&2
  exit 3
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "FFmpeg is required by ns-process-data video. Install with: sudo apt install -y ffmpeg" >&2
  exit 4
fi

echo "[1/3] Processing video with COLMAP via ns-process-data..."
ns-process-data video \
  --data "${INPUT}" \
  --output-dir "${DATA_DIR}" \
  --num-frames-target "${FRAMES}"

echo "[2/3] Training Nerfstudio Splatfacto..."
ns-train splatfacto \
  --data "${DATA_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --max-num-iterations "${MAX_ITERS}"

cat <<EOF
[3/3] Done.

Open the Nerfstudio viewer URL printed by ns-train above.

Processed data:
  ${DATA_DIR}

Training output:
  ${OUTPUT_DIR}

If the scene is still broken, the video likely failed COLMAP alignment.
Capture guidance:
  - move slowly, not just rotate in place
  - keep 70%+ overlap between adjacent views
  - avoid blank walls, glass, fast motion, motion blur
  - record 30-60 seconds for one small indoor area
EOF
