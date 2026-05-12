# 3DGS Reference Validation

## 기준 자료

- graphdeco-inria/gaussian-splatting: PyTorch optimizer, SfM 입력, 실시간 viewer, 이미지에서 SfM 데이터셋을 만드는 변환 스크립트가 핵심 구성이다.
- graphdeco custom scene 구조: `images/`와 `sparse/0/{cameras.bin, images.bin, points3D.bin}`을 기대하며, camera model은 `SIMPLE_PINHOLE` 또는 `PINHOLE`이어야 한다.
- SplaTAM: RGB-D SLAM 기반이며 iPhone/NeRFCapture 또는 RGB-D 데이터셋을 사용한다. 최종 splat은 PLY로 export하고 viewer에서 확인한다.
- Nerfstudio custom data: 영상/이미지를 `ns-process-data`로 처리하고, Record3D/Polycam처럼 depth/pose를 제공하는 앱 경로를 권장한다.

## 현재 구현 검증

현재 기본 백엔드 `TorchGaussianSplattingBackend`는 실제 Gaussian primitive를 학습한다.

- 초기화: OpenCV SfM 또는 fallback point initialization
- 학습 대상: Gaussian `xyz`, `rgb`, `opacity`, `scale`
- 손실: 입력 프레임 재구성 L1 loss
- 출력: graphdeco 계열 PLY 속성

PLY exporter는 다음을 graphdeco 방식으로 맞췄다.

- `f_dc_*`: RGB가 아니라 SH DC 계수
- `f_rest_0..44`: degree 3 기준 zero SH residual
- `opacity`: activated alpha가 아니라 inverse-sigmoid logit
- `scale_*`: positive scale이 아니라 log-scale
- `rot_*`: normalized quaternion

## 검증 명령

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

짧은 end-to-end smoke test에서 `scene_gaussians.ply`, `manifest.json`, `accessibility_features.json`, `capture_report.md` 생성 확인.

## 남은 차이

- graphdeco 원본 수준의 품질은 CUDA rasterizer, COLMAP `sparse/0` 카메라, densification/pruning 루프가 있어야 한다.
- SplaTAM 수준의 tracking/mapping은 RGB-D depth와 pose stream이 필요하다. 일반 RGB mp4만으로는 SplaTAM과 동일 조건이 아니다.
- Nerfstudio 호환 데이터셋을 만들려면 `transforms.json` 또는 COLMAP sparse dataset export가 추가로 필요하다.
