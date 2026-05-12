# PathFree 3DGS MVP 구현 메모

`docs/1st_reserch/4. PathFree_기술기획서_v2.md`의 MVP 방향에 맞춰 3DGS는 전국 확장 기능이 아니라 “핵심 시설 시연과 투자자/지자체 검증용 차별화 기능”으로 구현했다.

## 범위

입력은 스마트폰 영상 또는 프레임 폴더다. 출력은 다음 네 가지다.

- 3D Gaussian Splatting PLY: `scene_gaussians.ply`
- 무장애 지도용 후보 피처: `accessibility_features.json`
- 파이프라인 재현용 manifest: `manifest.json`
- 사람이 읽는 검수 리포트: `capture_report.md`

## 모델 구조

현재 기본 모델은 `TorchGaussianSplattingBackend`다. 영상 프레임에서 초기 Gaussian primitive를 만들고, differentiable Gaussian splatting renderer로 입력 프레임을 재구성하도록 위치, 색상, opacity, scale을 최적화한 뒤 3DGS PLY로 저장한다.

1. 프레임 샘플링
2. 선택적 개인정보 필터링
3. OpenCV SfM 또는 fallback으로 초기 Gaussian point 생성
4. PyTorch Gaussian model 생성
5. 입력 프레임을 목표 이미지로 두고 Gaussian splatting 렌더링
6. reconstruction loss로 xyz/rgb/opacity/scale 최적화
7. 학습된 Gaussian primitive를 3DGS 호환 PLY 필드로 저장
8. 바닥면, 단차/문턱, 경사로 후보를 접근성 피처로 저장

`OpenCvSfMGaussianBackend`는 Gaussian Splatting 초기화용 SfM 백엔드다. `ColmapGaussianBackend`는 COLMAP이 설치된 환경에서 쓰는 고정밀 초기화 백엔드다. `HeuristicGaussianBackend`는 실제 재구성이 아니라 파이프라인 검증용 fallback이다.

## 운영 전환 지점

실제 제품 품질로 올릴 때는 `GaussianBackend` 인터페이스만 유지하고 백엔드를 교체하면 된다.

- Phase 1: 현재 MVP 백엔드로 프레임 수집/검수 UX 검증
- Phase 2: COLMAP 또는 feed-forward 3DGS 모델 연결
- Phase 3: ARCore/ARKit 실측값과 접근성 피처 병합
- Phase 4: 시설별 3DGS 자산 CDN 배포와 저사양 fallback viewer 제공

## 신뢰도 정책

문서의 AI 신뢰도 원칙에 맞춰 자동 산출값은 “참고 정보”로만 기록한다. 단차 높이, 경사도, 통과 폭은 사람 검수 또는 모바일 AR 실측값 없이는 확정값으로 쓰지 않는다.
