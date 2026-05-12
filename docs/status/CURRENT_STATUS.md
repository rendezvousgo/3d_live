# Current Status - PathFree 3DGS MVP

## 현재 저장소 상태

GitHub:

```text
https://github.com/tmdrb0130/gs_test.git
```

최근 주요 커밋:

- `097496a add pathfree gaussian splatting mvp`
- `26e0e77 add latest capture runner script`
- `7063619 add sample capture video`
- `0dc6a5d support py launcher in runner`
- `891a09b show gaussian training progress`
- `a0a0fe2 add nerfstudio splatfacto runner`

## 포함된 데이터

샘플 영상이 GitHub에 포함되어 있다.

```text
data/captures/KakaoTalk_20260512_142224547.mp4
```

`.venv`, `runs`, `egg-info`는 GitHub에 올리지 않는다.

## 현재 구현 기능

- 영상 입력.
- 프레임 추출.
- 개인정보 blur hook.
- Gaussian primitive 초기화.
- PyTorch 기반 MVP Gaussian Splatting 최적화.
- graphdeco 계열 PLY 필드 export.
- 접근성 후보 JSON 생성.
- self-contained HTML viewer 생성.
- PowerShell 자동 실행 스크립트.
- WSL/Nerfstudio Splatfacto 실행 스크립트.

## 검증된 명령

로컬 테스트:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

GPU WSL 빠른 실행:

```bash
python -m pathfree_gs data/captures/KakaoTalk_20260512_142224547.mp4 --output runs/wsl_capture_fast --backend torch-gs --max-frames 40 --frame-stride 12 --max-image-side 720 --splat-sample-stride 24 --max-splats 2000 --gs-steps 100 --gs-render-side 128
```

결과:

- CUDA 사용 확인.
- 2000 splats 생성.
- `viewer.html` 생성.

## 현재 품질 판단

내장 `torch-gs` 결과는 사용자가 원하는 품질에 미달한다.

사용자가 원하는 목표:

- YouTube Gaussian Splatting 예시 수준.
- 사람이 실내 공간을 알아볼 수 있는 정도의 재구성.
- 둘러보거나 돌아다니는 경험.

현재 MVP 결과:

- splats가 뭉쳐 보임.
- 실내 공간 구조를 알아보기 어려움.
- graphdeco/nerfstudio 수준과 거리가 있음.

## 중요한 판단

내장 `torch-gs`를 더 오래 돌리는 것만으로는 목표 품질을 달성하기 어렵다.

필요한 전환:

1. Nerfstudio `splatfacto` 또는 graphdeco 원본 3DGS 파이프라인 사용.
2. `ns-process-data video` 또는 COLMAP으로 camera pose 생성.
3. CUDA rasterizer 기반 학습.
4. 필요하면 더 좋은 입력 영상 재촬영.

## 다음 작업

### P0 - Nerfstudio 환경 구성

WSL GPU PC에서 Nerfstudio 환경을 설치한다.

권장 경로:

```bash
conda create --name nerfstudio -y python=3.8
conda activate nerfstudio
python -m pip install --upgrade pip
pip install torch==2.1.2+cu118 torchvision==0.16.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit
pip install ninja git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
pip install nerfstudio
ns-install-cli
sudo apt update
sudo apt install -y colmap ffmpeg
```

설치 후:

```bash
bash scripts/run_nerfstudio_splatfacto_wsl.sh
```

### P1 - COLMAP 처리 확인

`ns-process-data video` 단계에서 다음을 확인한다.

- camera pose가 충분히 많이 생성되는지.
- `data/nerfstudio/kakao_splatfacto/transforms.json` 또는 COLMAP 산출물이 생성되는지.
- COLMAP이 실패하면 영상이 품질 기준을 충족하지 못한 것이다.

### P2 - 촬영 가이드 보완

고품질 목표를 위해 새 영상 촬영이 필요할 수 있다.

촬영 기준:

- 30~60초.
- 한 공간을 천천히 이동하며 촬영.
- 제자리 360도 회전만 하지 말 것.
- 같은 물체가 여러 각도에서 겹치게 보이게 할 것.
- 무늬 없는 흰 벽, 유리, 반사, 빠른 팬, 모션블러 피할 것.
- 가능하면 복도/문/코너/바닥 패턴처럼 feature가 있는 영역 포함.

### P3 - 결과 viewer/export

Nerfstudio 학습 후:

- Nerfstudio viewer URL 확인.
- 필요하면 `ns-export gaussian-splat` 또는 호환 export 명령으로 `.ply` 생성.
- PathFree 접근성 JSON과 매핑하는 후처리 검토.

## 위험/한계

- WSL에서 Nerfstudio 설치는 CUDA/tiny-cuda-nn 빌드 이슈가 날 수 있다.
- Windows native Nerfstudio는 공식 문서상 Linux보다 취약하다.
- RGB 영상만으로는 RGB-D/Record3D/SplaTAM 계열보다 tracking이 어려울 수 있다.
- 현재 영상이 COLMAP에 부적합하면 재촬영이 필요하다.

