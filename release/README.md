# release — 바로 쓸 수 있는 가중치

## sam_decoder_vit_l.onnx (16MB)

SAM ViT-L 마스크 디코더. 브라우저(onnxruntime-web)에서 실행되는 부분.
`webapp/public/sam_decoder.onnx` 로 복사하면 SAM 클릭 도구가 동작한다.

```bash
cp release/sam_decoder_vit_l.onnx webapp/public/sam_decoder.onnx
```

인코더(`models/sam_vit_l_0b3195.pth`, 1.2GB)는 용량 때문에 미포함 —
[Meta 공식 체크포인트](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth)를 받아 `models/`에 두면 된다.
직접 익스포트하려면 `python scripts/export_decoder_onnx.py`.

원본은 Meta Segment Anything이며 라이선스는 [Apache-2.0](SAM-LICENSE.txt)이다. 마스크 디코더만 떼어 마스크 하나를 반환하도록 ONNX로 변환했다.

## pcb_defect_yolo11n_map50_0.738.pt (5.2MB)

**이 도구로 만든 전용 모델 예시.** PCB 결함 6종(open/short/mousebite/spur/copper/pinhole) 검출.

- 학습: 승인 라벨 42장 (DeepPCB), YOLO11n, 로컬 MPS 약 12분
- 파일명의 **0.738**은 학습 당시 검증 세트의 mAP50이다. 로컬 표본 10장 재현값은
  mAP50 **0.571**(전체 PR, conf=0.001) / **0.333**(도구 운용 conf=0.30)
- 도구의 **누락 최소화** 프로필(conf=0.10+TTA)은 같은 홀드아웃에서
  mAP50 **0.482**, 후보 124개(GT 81개). 기본 43개보다 검수량은 늘지만 누락을 줄인다
- 비교: 같은 데이터에서 Grounding DINO 제로샷은 사실상 검출 실패 (10장에 3개)

모델 추론 예시

```python
from ultralytics import YOLO
YOLO("release/pcb_defect_yolo11n_map50_0.738.pt").predict("pcb.jpg", conf=0.4)
```

### 공개 테스트 목록으로 재평가

가중치는 이 저장소에 있지만 원본 데이터는 포함하지 않는다. 프로젝트 루트에서
[DeepPCB](https://github.com/tangsanli5201/DeepPCB)를 준비한다.
이미 `data/deeppcb/PCBData/test.txt`가 있으면 첫 명령을 건너뛴다.

```bash
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/deeppcb
.venv/bin/python scripts/eval_release_pcb.py --split test --device cpu
.venv/bin/python scripts/eval_release_pcb.py --split test --device cpu --sweep
.venv/bin/python scripts/eval_release_pcb.py --split sample --device cpu
```

`test`는 공개 목록 500장, `sample`은 초기 실험용 로컬 표본 10장이다.
목록에는 이미지가 `.jpg`로, 실제 파일에는 `_test.jpg`로 적혀 있다.
템플릿(`_temp.jpg`)은 사용하지 않는다. 이 평가에서는 기존 가중치를 고정하고 재학습하지 않았다.

| 평가 조건 | 500장 mAP50 | 10장 mAP50 |
| --- | ---: | ---: |
| 전체 PR 곡선 (conf=0.001, 최대 300개/장) | 0.4047 | 0.5705 |
| 기본 후보 (conf=0.30) | 0.2598 | 0.3331 |
| 누락 최소화 (conf=0.10 + TTA) | 0.3554 | 0.4822 |

위 수치는 공개 데이터로 자체 평가한 결과이며 DeepPCB 공식 순위가 아니다.
학습 당시 이미지별 분할 명단이 가중치에 포함되지 않아 학습 세트와의 독립성을 별도로 검증하지 못했다.
객체가 정답과 같은 유형이고 IoU ≥ 0.5일 때, 점수가 높은 후보부터 아직 매칭되지 않은 가장 가까운 정답에 한 번만 연결한다.
잘못 분류한 박스는 오탐 1개와 누락 1개로 센다. 실제 검수자는 유형만 바꿀 수도 있으므로 이 수를 편집 횟수로 해석하지 않는다.

### 검출 기준과 반복 추론의 효과 분리

`--sweep`은 표준 추론과 변형 이미지 반복 추론(TTA)을 따로 실행한 뒤, 각 결과를 0.05부터 0.80까지 0.05 간격으로 나눠 집계한다.
[검출 실험 데이터](../docs/pcb-sweep.js)는 이 JSON을 정적 페이지에서 읽을 수 있도록 `const pcbSweep = …;`로 감싼 것이다.
아래는 같은 모델과 정답 3,140개에서 두 설정을 교차한 결과다.

| 최소 점수 | TTA | 후보 | 일치 | 오탐 | 누락 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.30 | 끔 | 1,501 | 944 | 557 | 2,196 |
| 0.30 | 켬 | 1,893 | 1,091 | 802 | 2,049 |
| 0.10 | 끔 | 3,495 | 1,467 | 2,028 | 1,673 |
| 0.10 | 켬 | 4,539 | 1,608 | 2,931 | 1,532 |

[500장 실행 결과](../docs/deeppcb-evaluation.json) · [집계 테스트](../tests/test_pcb_review.py) · [DeepPCB 라이선스](../docs/DeepPCB-LICENSE.txt)

배포 가중치는 YOLO11n 파생 모델이다. 라이선스는 [**AGPL-3.0**](../LICENSE)이다.
