# PathFree Gaussian Splatting MVP

스마트폰으로 촬영한 건물 내부 영상을 입력받아 **3D Gaussian Splatting 자산 + 접근성 메타데이터 + manifest** 를 한 번에 만드는 MVP 파이프라인입니다. 무장애 디지털 트윈 지도에 그대로 붙일 수 있는 단일 산출물 묶음을 목표로 합니다.

3DGS 학습은 자체 구현하지 않고 **nerfstudio splatfacto** 에 위임합니다. PathFree 가 담당하는 일은:

- 영상 → 프레임 추출
- best-effort 얼굴 블러 (privacy filter)
- splatfacto 호출 (`ns-process-data images` → `ns-train splatfacto` → `ns-export gaussian-splat`)
- 결과 PLY 로드 / 검수용 `viewer.html` 생성
- 경사로 / 단차 / 이동 가능 바닥면 후보 추출 (`accessibility_features.json`)
- 재현용 `manifest.json` + 사람이 읽는 `capture_report.md`

## 요구사항

기본 백엔드는 `splatfacto` 입니다. CUDA GPU 가 필요합니다.

| 등급 | VRAM | 예시 GPU |
|---|---|---|
| 최소 | 6GB | GTX 1060/1660Ti, RTX 2060 |
| 권장 | 8~12GB | RTX 3060 12GB, 4060 Ti, 4070 |
| 편함 | 16~24GB | RTX 4080/4090/5080, A4000 |

**RTX 50 시리즈 (Blackwell, sm_120)** 는 CUDA 12.8 빌드가 필수입니다.

```bash
conda create --name nerfstudio -y python=3.10
conda activate nerfstudio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install nerfstudio
ns-install-cli
sudo apt update && sudo apt install -y colmap ffmpeg
pip install -e .
```

GPU 가 없거나 splatfacto 환경 설치를 미루고 싶다면 아래 “레거시 백엔드” 절을 참고하세요. 그 경로는 데모/구조 검증 용도이며 운영 품질이 아닙니다.

## 실행

WSL/Linux:

```bash
bash scripts/run_nerfstudio_splatfacto_wsl.sh data/captures/your_capture.mp4 your_run_name
```

또는 직접:

```bash
python -m pathfree_gs data/captures/your_capture.mp4 \
  --output runs/your_run \
  --backend splatfacto \
  --max-frames 80 --frame-stride 6 --ns-max-iterations 7000
```

Windows PowerShell:

```powershell
.\scripts\run_latest_capture.ps1
```

이 저장소에는 테스트용 샘플 영상 `data/captures/KakaoTalk_20260512_142224547.mp4` 와 검증용 무료 라이선스 드론 오비트 영상 `data/captures/samples/drone_orbit_4160273.mp4` (Pexels) 가 포함되어 있습니다.

## 산출물

```
runs/your_run/
├── scene_gaussians.ply           # graphdeco 호환 3DGS PLY
├── accessibility_features.json   # 경사로/단차/바닥면 후보 (참고 정보)
├── manifest.json                 # 입력/설정/산출물 메타
├── capture_report.md             # 사람이 읽는 요약
├── viewer.html                   # 브라우저용 self-contained 점운 뷰어
└── frames/                       # privacy filter 적용된 프레임 미리보기
```

`scene_gaussians.ply` 는 nerfstudio `ns-viewer` 와 graphdeco 계열 GUI 양쪽에서 직접 열 수 있습니다.

## 영상 촬영 가이드

splatfacto / COLMAP 이 풀 수 있는 영상은 이런 모양입니다:

- 한 공간만 30~60초
- 가로 영상 권장
- 천천히 걸으며 (제자리 회전 X)
- 같은 물체를 여러 각도에서 3 번 이상 보이게
- 흰 벽 / 유리 / 거울 / 광택 / 모니터 화면 / 빠른 팬 회피
- 자동노출/포커스 잠금 권장

## 레거시 백엔드

GPU 환경이 갖춰지기 전이거나 오프라인 구조 검증이 필요할 때만 사용합니다. **운영 품질이 아닙니다.**

- `--backend torch-gs`: PyTorch 자체 학습 (CPU 가능, 품질 매우 낮음)
- `--backend opencv-sfm`: OpenCV ORB SfM 초기화만 (실제 3DGS 학습 없음)
- `--backend colmap`: 외부 COLMAP sparse SfM 변환 (학습 없음)
- `--backend heuristic`: 픽셀 샘플링 fallback. 데모 전용

## 테스트

```bash
python -m unittest discover -s tests -v
```

splatfacto 백엔드의 실제 GPU 호출은 mocking 없이 단위 테스트 하지 않습니다. 통합 검증은 `data/captures/samples/drone_orbit_4160273.mp4` 로 직접 실행해 확인합니다.
