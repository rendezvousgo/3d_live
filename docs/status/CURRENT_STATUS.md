# Current Status - PathFree 3DGS MVP

## 결정 (2026-05-14)

자체 `torch-gs` 3DGS 백엔드는 운영 품질에 도달하지 못한다는 것을 검증으로 확인했다. nerfstudio `splatfacto` 에 학습 위임하기로 결정했다.

## 현재 아키텍처

PathFree 가 직접 담당:

- 영상/이미지 프레임 추출 (`image_io.py`)
- best-effort 얼굴 블러 (`privacy.py`)
- 경사로 / 단차 / 이동 가능 바닥면 후보 추출 (`accessibility.py`)
- 매니페스트 + 사람이 읽는 리포트 (`pipeline.py`)
- 검수용 self-contained 점운 뷰어 (`viewer.py`)

3DGS 학습은 외부 위임:

- `splatfacto_backend.py` 가 `ns-process-data images` → `ns-train splatfacto` → `ns-export gaussian-splat` 호출
- 결과 PLY 를 `GaussianCloud` 로 로드해서 기존 파이프라인에 합류

레거시 백엔드 (`torch-gs`, `opencv-sfm`, `colmap`, `heuristic`) 는 CLI 옵션으로 유지되지만 운영용이 아니며 데모/구조 검증 용도다.

## 검증된 데이터

| 영상 | 위치 | 용도 |
|---|---|---|
| KakaoTalk 학교 복도 30s | `data/captures/KakaoTalk_20260512_142224547.mp4` | 1차 캡처 샘플. SfM 부적합 구간(흰 벽) 포함 |
| Pexels 드론 오비트 15s | `data/captures/samples/drone_orbit_4160273.mp4` | SfM 호환성 검증용 (Pexels 무료) |

## 검증된 동작

레거시 백엔드:

- `opencv-sfm` 의 `_triangulate_pair` 버그를 한 번 수정한 뒤 드론 오비트 영상에서 25,170 splats 초기화 성공
- `torch-gs` 에 학습 가능한 quaternion 회전 + 3축 scale 추가로 등방성 공 → 이방성 splat 으로 전환

이 두 개선으로도 splatfacto 수준 품질엔 도달하지 못한다. 정상품질에 필요한 densification / SH degree>0 / 검증된 라스터라이저 / 7K+ iter 가 빠져 있고, 이걸 자체로 작성하면 사실상 splatfacto 를 재구현하는 비용이라 외부 위임이 합리적이다.

## GPU 요구사항

| 등급 | VRAM | 예시 GPU |
|---|---|---|
| 최소 | 6GB | GTX 1060/1660Ti |
| 권장 | 8~12GB | RTX 3060 12GB, 4060 Ti, 4070 |
| 편함 | 16~24GB | RTX 4080/4090/5080 |

**RTX 50 시리즈 (Blackwell, sm_120) 는 CUDA 12.8 + torch cu128 빌드 필수.** 옛 가이드에서 사용하던 `torch 2.1.2 + cu118` 은 5080 에서 작동하지 않는다.

## 다음 작업

### P0 - Nerfstudio 환경 설치

WSL GPU PC 에서 한 번:

```bash
conda create --name nerfstudio -y python=3.10
conda activate nerfstudio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install nerfstudio
ns-install-cli
sudo apt update && sudo apt install -y colmap ffmpeg
pip install -e .
```

확인:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
ns-train --help
```

### P1 - 드론 오비트로 splatfacto 동작 검증

```bash
python -m pathfree_gs data/captures/samples/drone_orbit_4160273.mp4 \
  --output runs/orbit_splatfacto \
  --backend splatfacto \
  --ns-max-iterations 7000
```

기대값: `runs/orbit_splatfacto/scene_gaussians.ply` 가 graphdeco 호환 binary PLY 로 저장되고, `viewer.html` 에서 폐건물 점운이 보인다. RTX 5080 기준 5~8분.

### P2 - 본인 사무실 영상 재촬영

촬영 가이드 (README 의 “영상 촬영 가이드” 절):

- 한 공간만 30~60초
- 가로
- 천천히 걸으며 (제자리 회전 X)
- 같은 물체 여러 각도
- 흰 벽 / 유리 / 광택 회피

### P3 - 접근성 메타데이터 운영 품질 끌어올리기

현재 `accessibility.py` 의 임계값은 매직 넘버다. 다음 작업 후보:

- 휠체어/시각장애 시점 데이터 (AI-Hub 베리어프리존, 인도보행 영상 등) 로 단차/경사로 검출기 재학습
- ARCore / ARKit 실측값과 splatfacto 점운 사이 정합

## 위험

- WSL2 + Blackwell GPU 조합은 비교적 새 셋업이라 드라이버 호환 이슈가 날 수 있다. `nvidia-smi` 가 WSL 안에서 GPU 를 보여주는지 먼저 확인.
- COLMAP 이 실패하면 `ns-train splatfacto` 도 실패한다. 영상 품질이 1차 디버그 포인트.
- `ns-export gaussian-splat` 의 PLY 포맷이 nerfstudio 버전에 따라 약간씩 다를 수 있다. `splatfacto_backend._load_splatfacto_ply` 는 graphdeco 표준만 가정.

## 안 하기로 한 것

- 자체 3DGS 학습 코드 (`torch_gs_backend.py`) 의 densification / SH / proper rasterizer 직접 구현. 사실상 splatfacto 재구현이라 가치 없음.
- `gsplat` 라이브러리만 직접 통합. CUDA 필수라 의존성은 동일한데, 그러면 차라리 검증된 splatfacto 가 합리적.
