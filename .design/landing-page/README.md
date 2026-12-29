# AutoLabel 소개 페이지와 검수 예시

공개 진입점은 [docs/index.html](../../docs/index.html)이다. 개발 배경과 실제 앱 화면을 먼저 보여주고, 실행 환경과 구현 판단, 검수 예시, 산업 데이터 검증 순서로 이어진다. 이 페이지 자체는 별도 서버나 모델 호출 없이 정적 파일로 동작한다.
스타일은 첫 글자가 빨리 뜨도록 HTML 안에 둔다. 첫 화면 사진은 화면 크기에 맞는 축소본을 받고, 아래쪽 사진은 가까이 내려왔을 때 받는다.

| 파일 | 용도 |
| --- | --- |
| [review-example.webp](../../docs/review-example.webp) | JavaScript 없이 볼 수 있는 검수 예시. 중복 후보에 × 표시 |
| [og.png](../../docs/og.png) | 1200 × 630 링크 공유용 |
| [workspace.png](../../docs/workspace.png) | 실제 앱의 1440 × 900 검수 화면. 크게 보기에서 연다 |
| `docs/workspace-*.webp`, `docs/*-1080.webp` | 페이지에 보이는 축소본. [resize.sh](resize.sh)로 만든다 |
| [model-comparison.png](../../docs/model-comparison.png) | 세 장 승인 후 실제 앱에서 연 기반 모델 비교 창. 1440 × 1100 |

## 출처와 재현

배경은 내장 `image_gen`으로 만든 1536 × 1024 이미지다. 검출 박스와 점수는 이미지 생성에 포함하지 않았다.
2026-12-26부터 앱은 SAM 3의 박스만 초안으로 보여준다. 아래 표와 검수 체험은 두 모델의 원본 예측을 모두 펼친 기록이고, 앱 화면 사진 두 장은 바뀐 앱으로 다시 찍었다(초안 6개, 화면에 넣지 않은 비교용 박스 5개).
같은 테스트 프로젝트에 아래 세 장을 넣고 여섯 종류를 모두 지정해 전체 오토라벨을 실행했다. 각 클래스의 threshold는 0.35, 엔진은 SAM 3와 Grounding DINO의 교차 검출이며 Grounding DINO는 타일링을 사용했다.
두 엔진이 일치한 박스에는 낮은 쪽 점수를 표시한다. 숫자는 진짜 정답일 확률이나 중복일 확률이 아니다.
[검수 체험 코드](../../docs/review.js)의 좌표는 픽셀 단위 x, y, 폭, 높이다. × 표시는 사람이 결정한 예시이며, 원본 사진이나 모델 예측 자체가 아니다.

| 사진 | 사진 속 대상 | 두 모델 일치 | 한 모델만 검출 | 검수 |
| --- | --- | ---: | --- | --- |
| [강아지](../../docs/fetch.webp) | dog, soccer ball | 2 | DINO 1 | 앞부분 중복 삭제 |
| [거리](../../docs/street.webp) | car, bicycle | 2 | DINO 2 | 차 뒷부분 중복 삭제 |
| [카페](../../docs/cafe.webp) | croissant, coffee cup | 1 | SAM 3 1, DINO 2 | 커피잔 유지, 빵 중복 삭제 |

격리한 FastAPI 프로젝트에서 세 장의 초안 저장, 중복 삭제, 승인, 모델 비교와 내보내기를 확인했다.
[COCO](../../docs/examples/reviewed.json)와 [YOLO](../../docs/examples/fetch.txt)는 실제 검수 결과다. YOLO의 클래스 0~5는 강아지, 축구공, 자동차, 자전거, 크루아상, 커피잔 순이다.
철강 사례는 기존 Colab 결과와 [적용 차단 테스트](../../tests/test_api.py)를, PCB는 [평가 원본](../../docs/deeppcb-evaluation.json)과 [설정별 집계](../../docs/pcb-sweep.js)를 사용한다. [재현 명령](../../release/README.md)
생성 사진 세 장으로 검출 성능이나 작업 시간 단축을 주장하지 않는다.

## 제작 및 검증

루트에서 실행한다. Node.js 20, webapp 의존성과 Playwright Chromium, WebP 변환용 cwebp가 필요하다.
다른 Chromium을 쓰려면 `CHROMIUM_PATH`에 실행 파일 경로를 지정한다.

```bash
node .design/landing-page/render.mjs
.design/landing-page/resize.sh
node .design/landing-page/qa.mjs
python3 -m http.server 4174 --bind 127.0.0.1 --directory docs
```

- 렌더러는 공유 이미지와 검수 예시 이미지를 갱신한다. 실제 앱 검수 화면을 다시 캡처하려면 자동 학습을 끈 테스트 프로젝트 ‘일상 사물 검수’에 세 장의 초안을 만들어 두고, 저장소 밖 DB를 쓰는 격리 서버에서 `CAPTURE_REVIEW=1`로 실행한다. 주소가 127.0.0.1:5274가 아니면 `APP_URL`로 지정한다. 첫 사진(강아지)의 초안은 2개, 상태는 `prelabeled`여야 한다. 스크립트가 세 장을 승인하고 비교 창까지 찍는다. 공유 이미지에 새 화면을 넣으려면 `CAPTURE_REVIEW` 없이 한 번 더 실행한다.
- QA는 320, 390, 768, 900, 1056, 1440px에서 첫 화면과 실행 환경, 사진·모델 전환, 원본 보기, 키보드 승인, 내보내기 링크, 화면 넘침, 표와 JSON 일치 여부, PCB 조건별 집계와 JavaScript 미사용 시 예시 이미지 로딩을 확인한다. 선택한 디렉터리로 캡처를 저장하려면 `QA_DIR`을 지정한다.
- `workspace.png`나 예시 사진을 바꾸면 `resize.sh`를 다시 실행한다.
- 이 폴더의 DESIGN_BRIEF, REVIEW, screenshots는 이전 PCB 중심 페이지의 기록이다.

## 배경 생성에 사용한 프롬프트

### 강아지와 축구공

```text
Use case: photorealistic-natural
Asset type: clean source photograph for a computer vision labeling example. Landscape 3:2 full bleed.
Make a joyous, exceptionally striking, candid professional sports photograph at grass height. A single beautiful light honey golden retriever bounding from left to right, all four feet off the ground, chasing a single airborne classic black and white paneled soccer ball. A very clear side view with a touch of three-quarter perspective, face facing right, floppy ears flying, expressive bright eyes looking at the ball, small pink tongue, flowing sunlit detailed fur, natural canine proportions. Catch the whole dog in the air with the tail streaming behind. The ball is suspended just ahead of the dog, separate from the nose and paws, with plenty of blue space between them. The dog occupies roughly x=9%–64%, y=29%–81% of the frame. The soccer ball is on the right near x=80%, y=51%, diameter 16% of image width. Both subjects clear and sharply focused, complete bodies and silhouettes, wide margins around them and generous blue sky above their heads. Lush bright green grassy field occupies bottom quarter, individual blades and some flying bits of turf, low soft distant trees, beautiful rich cerulean blue sky with a few wispy summer clouds. Golden afternoon sun from top right, high shutter speed, fine natural textures, vivid and clean like a crafted outdoor lifestyle campaign photo. No text, no bounding boxes, no graphics, no watermarks, no logos, no people, no buildings, no collar, no other objects.
```

### 자동차와 자전거

```text
Use case: photorealistic-natural
Asset type: landscape 3:2 source photograph for a computer vision labeling example about city streets. A beautifully photographed, brightly lit street moment from straight across a quiet sunny European seaside street. Exactly ONE charming small red vintage hatchback in full side profile facing left parked at the curb on the left and exactly ONE elegant black city bicycle parked against the wall on the right. Separate the two by a gap, no overlap at all. Everything fully visible with margins, car taking up about 48 percent of image width and bike about 26 percent of image width. The car is the hero, candy apple lacquer and chrome details. Backdrop a sunlit pastel butter yellow textured stucco building with dark turquoise wooden shutters and a teal arched doorway, soft dappled shadows from a street tree. Low sidewalk, asphalt, no sky. Camera perpendicular to the wall, level eye height. Colorful fine film grain travel editorial, crisp silhouettes, cinematic mediterranean light. No people, no visible text, no watermarks, no logos, no other vehicles, no markings or graphics, no borders.
```

### 크루아상과 커피잔

```text
Use case: photorealistic-natural
Asset type: landscape 3:2 clean source image for computer vision labeling. Bright art-directed lifestyle breakfast photograph. A single very fresh glossy golden flaky bakery croissant on a white round ceramic plate on the left half of the frame, and one robin's egg blue ceramic cup containing a flat white coffee, beautiful simple white leaf latte art on the foam, cup handle at 3 o'clock, sitting directly on a picnic table on the right with no saucer. Exactly one croissant and one coffee. Overhead view, shot straight down. The table has a pleasing large checked pale peach pink and ivory gingham linen tablecloth. Beautiful natural morning light from the upper left, soft diagonal dappled leaf shadows near the frame edge, matte texture and pastry crumbs, premium food magazine photography with playful colors. Keep the plate comfortably within the frame with margins, diameter 47 percent of frame width. Coffee cup diameter about 22 percent of frame width. No overlap. No text, no props, no logos, no people, no other objects, no watermarks, no graphics.
```
