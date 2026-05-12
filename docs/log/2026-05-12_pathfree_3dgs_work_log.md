# PathFree 3DGS Work Log - 2026-05-12

## 목표

핸드폰으로 촬영한 실내 영상을 입력하면 Gaussian Splatting 기반 3D 공간을 생성하고, 무장애 디지털 트윈 지도에 붙일 수 있는 MVP 파이프라인을 구현/검증한다.

## 구현한 내용

### Python 프로젝트/venv

- `pyproject.toml` 기반 Python 패키지 `pathfree-gs` 생성.
- `.venv` 환경에서 설치/테스트 가능하도록 구성.
- 주요 의존성:
  - `numpy`
  - `opencv-python`
  - `torch`
  - `tqdm`
- 재현용 `requirements.txt` 추가.

### 입력/출력 파이프라인

- 영상 또는 프레임 폴더 입력 지원.
- OpenCV로 mp4/mov 등 영상 프레임 추출.
- 선택적 개인정보 필터링 훅 추가.
- 결과 출력:
  - `scene_gaussians.ply`
  - `accessibility_features.json`
  - `manifest.json`
  - `capture_report.md`
  - `viewer.html`

### 3DGS 관련 백엔드

- `HeuristicGaussianBackend`
  - 개발/파이프라인 검증용 fallback.
- `OpenCvSfMGaussianBackend`
  - ORB feature, essential matrix, recoverPose, triangulation 기반 sparse 3D 초기화.
- `ColmapGaussianBackend`
  - 외부 COLMAP 실행 파일이 있을 때 sparse SfM point cloud를 Gaussian primitive로 변환.
- `TorchGaussianSplattingBackend`
  - PyTorch 기반 Gaussian primitive 최적화.
  - 학습 대상: `xyz`, `rgb`, `opacity`, `scale`.
  - 입력 프레임 재구성 L1 loss로 최적화.
  - `tqdm` progress bar 추가.

### graphdeco 계열 PLY 호환성

초기 PLY는 단순 RGB/scale/opacity 값이라 graphdeco loader와 호환성이 부족했다. 이후 exporter를 수정했다.

- `f_dc_*`: RGB를 SH DC 계수로 변환.
- `f_rest_0..44`: degree 3 기준 zero SH residual 저장.
- `opacity`: alpha 값이 아니라 inverse-sigmoid logit 저장.
- `scale_*`: positive scale이 아니라 log-scale 저장.
- `rot_*`: normalized quaternion 저장.

회귀 테스트 `test_ply_header_is_graphdeco_compatible` 추가.

### 브라우저 뷰어

- `viewer.html` 생성 기능 추가.
- PLY를 읽어 self-contained HTML로 변환.
- 브라우저에서 회전/확대/이동 가능.
- 단, graphdeco CUDA viewer 수준의 고품질 3DGS renderer는 아니다.

### 자동 실행 스크립트

- `scripts/run_latest_capture.ps1`
  - Windows PowerShell용.
  - `.venv` 생성.
  - CUDA PyTorch 설치.
  - `data/captures`의 최신 영상 자동 선택.
  - 3DGS 생성 및 viewer 생성.
  - `python` 명령이 없으면 `py -3`도 자동 탐색.

- `scripts/run_nerfstudio_splatfacto_wsl.sh`
  - WSL/Linux용 고품질 경로 안내/실행 스크립트.
  - Nerfstudio CLI, COLMAP, FFmpeg 존재 여부 확인.
  - `ns-process-data video` 후 `ns-train splatfacto` 실행.
  - Nerfstudio 미설치 시 설치 안내 출력.

## 실제 테스트

### 로컬 CPU 노트북

입력 영상:

```text
data/captures/KakaoTalk_20260512_142224547.mp4
```

영상 메타데이터:

- 길이: 약 30.8초
- FPS: 24
- 해상도: 406x720
- 크기: 약 8.2MB

로컬 CPU에서 1차 실행:

```powershell
.\.venv\Scripts\python.exe -m pathfree_gs .\data\captures\KakaoTalk_20260512_142224547.mp4 --output .\runs\KakaoTalk_20260512_142224547 --backend torch-gs --max-frames 40 --frame-stride 12 --max-image-side 720 --splat-sample-stride 24 --max-splats 1200 --gs-steps 30 --gs-render-side 96
```

결과:

- 40 frames 처리.
- 1200 splats 생성.
- `viewer.html` 생성.
- PLY graphdeco 계열 필드 확인.

### GPU PC WSL

환경:

- Ubuntu 24.04 WSL2
- Python 3.12.3
- RTX 3080 2장
- `nvidia-smi`에서 CUDA 사용 가능 확인.
- PyTorch:

```text
2.5.1+cu121
cuda: True
gpu count: 2
gpu 0: NVIDIA GeForce RTX 3080
```

실행:

```bash
python -m pathfree_gs data/captures/KakaoTalk_20260512_142224547.mp4 --output runs/wsl_capture_fast --backend torch-gs --max-frames 40 --frame-stride 12 --max-image-side 720 --splat-sample-stride 24 --max-splats 2000 --gs-steps 100 --gs-render-side 128
```

결과:

- `[GS] Device: cuda` 확인.
- 40 frames 처리.
- 2000 splats 생성.
- 100/100 step 완료.
- 실행 시간: 약 9분 43초.
- 결과:
  - `runs/wsl_capture_fast/scene_gaussians.ply`
  - `runs/wsl_capture_fast/viewer.html`

## 확인된 문제

### 품질 문제

사용자가 확인한 `viewer.html` 결과는 공간을 알아볼 수 없는 점군/스플랫 덩어리처럼 보였다.

판단:

- 뷰어 문제라기보다 생성된 3DGS 자체의 품질 문제.
- 내장 `torch-gs`는 MVP/디버그 수준이다.
- 정확한 camera pose, COLMAP alignment, CUDA rasterizer, densification/pruning이 없다.
- YouTube 쇼츠 수준의 Gaussian Splatting 품질은 현재 내장 구현으로 달성하기 어렵다.

### 성능 문제

- 현재 PyTorch renderer는 Python loop 기반 footprint splatting이다.
- CUDA tensor를 쓰더라도 graphdeco CUDA rasterizer처럼 빠르지 않다.
- RTX 3080에서도 GPU utilization이 낮거나 30% 수준에서 머물 수 있다.
- 멀티 GPU를 병렬 활용하지 않는다.

### 데이터/촬영 조건

일반 RGB mp4만으로는 품질 한계가 있다. 고품질 3DGS에는 다음이 중요하다.

- 충분한 시차가 있는 카메라 이동.
- 느린 이동과 높은 프레임 overlap.
- 흐림/반사/무늬 없는 벽 최소화.
- COLMAP이 feature matching과 camera pose를 안정적으로 복원할 수 있어야 함.

## 결론

현재 저장소에는 end-to-end MVP와 디버그 viewer가 있다. 하지만 사용자가 원하는 YouTube 예시 수준의 품질을 위해서는 내장 `torch-gs` 대신 Nerfstudio `splatfacto` 또는 graphdeco 원본 기반 파이프라인으로 전환해야 한다.

고품질 경로는 `scripts/run_nerfstudio_splatfacto_wsl.sh`로 시작한다.

