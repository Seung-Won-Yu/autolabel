# 라이선스와 제3자 고지

이 저장소의 코드는 [AGPL-3.0](LICENSE)입니다. AGPL-3.0인 Ultralytics YOLO를 학습과 추론에 사용하기 때문입니다.
아래 항목은 각자의 조건을 따릅니다. 법률 자문이 아니라 2026-12-26에 원문을 읽고 정리한 내용입니다.

## 저장소에 들어 있는 것

| 파일 | 원본 | 조건 | 바꾼 점 |
| --- | --- | --- | --- |
| `release/sam_decoder_vit_l.onnx` | Meta [Segment Anything](https://github.com/facebookresearch/segment-anything) ViT-L | [Apache-2.0](release/SAM-LICENSE.txt) | 마스크 디코더만 떼어 마스크 하나를 반환하도록 ONNX로 변환. [변환 코드](scripts/export_decoder_onnx.py) |
| `release/pcb_defect_yolo11n_map50_0.738.pt` | [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11n | [AGPL-3.0](LICENSE) | DeepPCB 사진 42장으로 추가 학습 |
| DeepPCB 사진을 쓴 화면과 평가 결과 (`docs/`) | [DeepPCB](https://github.com/tangsanli5201/DeepPCB), Copyright (c) 2018 tangsanli5201 | [MIT](docs/DeepPCB-LICENSE.txt) | 사진 위에 예측과 정답 박스를 표시 |

## 저장소에 넣지 않은 것

설치하거나 직접 내려받아 쓰는 모델입니다. 저장소에 올리거나 다시 배포하기 전에 각 조건을 확인하세요.

| 모델 | 조건 |
| --- | --- |
| [SAM 3](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | SAM License. 군사·무기 등의 용도 금지, 재배포 시 조건 사본 포함 |
| [DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) | DINOv3 License. 위와 비슷한 용도 제한과 재배포 조건 |
| [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO/blob/main/LICENSE) | Apache-2.0 |
| [YOLOE·YOLO11](https://www.ultralytics.com/license) | AGPL-3.0 또는 Ultralytics 유료 계약 |

이 도구로 학습한 YOLO 모델에도 AGPL-3.0 조건이 이어집니다. 비공개 제품에 넣으려면 Ultralytics와 계약하거나 학습 모델을 바꿔야 합니다.
