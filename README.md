# PathFree Gaussian Splatting MVP

스마트폰으로 촬영한 건물 내부 영상 또는 프레임 폴더를 입력받아 무장애 디지털 트윈 지도에 붙일 수 있는 3D Gaussian Splatting 자산과 접근성 메타데이터를 생성하는 MVP 파이프라인입니다.

이 구현은 제품 MVP용 골격입니다. 최신 feed-forward 3DGS 모델을 학습/서빙하기 전에도 입력, 개인정보 처리, 프레임 샘플링, 3DGS PLY 산출, 접근성 힌트 산출, manifest 기록까지 end-to-end로 검증할 수 있게 만들었습니다.

## 설치

기본 백엔드는 PyTorch 기반 Gaussian Splatting 학습 백엔드입니다. 휴대폰 영상 프레임에서 초기 3D Gaussian primitive를 만들고, differentiable splatting renderer로 프레임을 다시 그리도록 위치/색/opacity/scale을 최적화합니다.

더 정밀한 재구성이 필요하면 COLMAP 백엔드도 사용할 수 있습니다. Windows에서는 COLMAP을 설치한 뒤 `colmap.exe`가 `PATH`에 잡히게 하거나 실행 시 `--colmap-path`로 직접 지정합니다.

```powershell
python -m pip install -e .
```

영상 파일을 직접 읽으려면 OpenCV가 필요합니다.

```powershell
python -m pip install -e ".[video]"
```

OpenCV 없이도 `.ppm`, `.pgm`, `.npy` 프레임 폴더는 처리할 수 있습니다.

## 실행

GPU가 있는 Windows PC에서는 `data\captures`에 영상을 넣은 뒤 아래 스크립트를 실행하면 최신 영상 하나를 자동으로 골라 3DGS를 생성합니다.

```powershell
.\scripts\run_latest_capture.ps1
```

이 저장소에는 테스트용 샘플 영상 `data\captures\KakaoTalk_20260512_142224547.mp4`가 포함되어 있습니다. 따라서 GPU PC에서는 clone 후 바로 아래 명령만 실행해도 해당 영상 기반 3DGS와 `viewer.html`이 생성됩니다.

```powershell
PowerShell -ExecutionPolicy Bypass -File .\scripts\run_latest_capture.ps1
```

Windows에서 `python` 또는 `py` 명령이 없다면 먼저 Python 3.11+를 설치합니다.

```powershell
winget install -e --id Python.Python.3.11
```

설치 후 터미널을 새로 열고 다시 실행합니다.

CUDA 버전이 다르면 PyTorch index URL을 바꿔 실행합니다.

```powershell
.\scripts\run_latest_capture.ps1 -TorchIndexUrl "https://download.pytorch.org/whl/cu124"
```

```powershell
pathfree-gs .\capture.mp4 --output .\runs\capture --max-frames 48 --frame-stride 8
```

또는 설치 없이:

```powershell
python -m pathfree_gs .\capture.mp4 --output .\runs\capture --max-frames 48 --frame-stride 8 --gs-steps 300
```

COLMAP 경로를 직접 지정해야 하는 경우:

```powershell
python -m pathfree_gs .\capture.mp4 --output .\runs\capture --backend colmap --colmap-path "C:\Program Files\COLMAP\COLMAP.bat"
```

출력:

- `scene_gaussians.ply`: 3D Gaussian Splatting viewer/후처리용 PLY
- `accessibility_features.json`: 경사로/단차 위험/이동 가능 영역 후보
- `manifest.json`: 입력, 설정, 프레임, 산출물 메타데이터
- `capture_report.md`: 현장 검수자가 읽을 요약 리포트

## 현재 MVP의 한계

기본 백엔드는 `TorchGaussianSplattingBackend`입니다. OpenCV SfM 또는 fallback 초기값으로 Gaussian을 만들고, PyTorch renderer가 입력 프레임과의 L1 reconstruction loss를 줄이도록 Gaussian을 학습합니다.

초기화만 확인하려면 `--backend opencv-sfm`, COLMAP을 설치한 환경에서는 `--backend colmap`을 사용할 수 있습니다.

COLMAP이 없는 오프라인 개발 환경에서는 아래처럼 휴리스틱 백엔드를 쓸 수 있습니다. 이 모드는 실제 재구성 모델이 아니라 파이프라인 검증용입니다.

```powershell
python -m pathfree_gs .\sample_frames --output .\runs\sample --backend heuristic
```

무장애 정보는 “참고 정보”로 산출되며, 문서에서 제안한 것처럼 사람 검수 또는 ARCore/ARKit 기반 실측 데이터와 결합해야 운영 품질로 올라갑니다.
