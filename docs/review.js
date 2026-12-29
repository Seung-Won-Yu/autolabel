// 앱에서 실행한 6종 교차 검출 결과. [종류, 검출 점수, x, y, 폭, 높이]는 원본 픽셀 기준.
const scenes = [
  {
    name: 'fetch',
    alt: '공중으로 뛰어오른 강아지 한 마리와 축구공 하나',
    title: '강아지 한 마리에 검출 박스 두 개',
    text: 'Grounding DINO가 강아지의 앞부분을 별도 객체로 검출했습니다. 빨간 점선으로 표시한 중복을 지워 보세요.',
    sam3: [['강아지', .9778, 70.1, 306.3, 930, 462.7], ['축구공', .9778, 1250, 445.8, 150.6, 148.8]],
    gdino: [['강아지', .8623, 59.6, 311.8, 953.6, 467.9], ['축구공', .747, 1250.8, 445, 157.8, 156]],
    extra: [['강아지', .8252, 640.3, 306.7, 366.2, 414.1]],
  },
  {
    name: 'street',
    alt: '노란 건물 앞 빨간 자동차 한 대와 자전거 한 대',
    title: '잘린 차체도 자동차로 인식한 경우',
    text: '확대해서 찾은 차량 뒷부분 두 곳이 전체 차량과 겹칩니다. 차 한 대와 자전거 한 대만 남겨 보세요.',
    sam3: [['자동차', .9828, 71.3, 466.7, 777.5, 377.9], ['자전거', .978, 1110.2, 504.5, 381, 244.9]],
    gdino: [['자동차', .7302, 71.2, 468.9, 788, 384.5], ['자전거', .7628, 1110.8, 506, 392.3, 250.7]],
    extra: [['자동차', .6954, 641.6, 494.4, 219.3, 355.5], ['자동차', .614, 736.8, 570.5, 124.3, 277.1]],
  },
  {
    name: 'cafe',
    alt: '흰 접시에 놓인 크루아상과 푸른 커피잔',
    title: '두 모델의 공통 후보만 남기면 사라지는 커피잔',
    text: '커피잔은 SAM 3만 찾았습니다. 한 모델만 검출한 후보를 모두 지우지 않고, 빵에 겹친 박스만 지웁니다.',
    sam3: [['크루아상', .9874, 203.6, 235.7, 581.7, 520.7], ['커피잔', .9365, 958.3, 280.2, 479.5, 386.5]],
    gdino: [['크루아상', .8843, 197, 228.9, 597.1, 540]],
    extra: [['크루아상', .6482, 641.3, 273.2, 156.2, 234.4], ['크루아상', .504, 736.7, 321.4, 62.3, 129]],
  },
];

const photo = document.querySelector('#photo');
const boxes = document.querySelector('#boxes');
const samples = document.querySelectorAll('#samples button');
const views = document.querySelectorAll('[data-view]');
const original = document.querySelector('#original');
const step = document.querySelector('#step');
const progress = document.querySelector('#progress');
const exportsPanel = document.querySelector('.exports');
let current = 0;
let phase = 0;
let view = 'merged';

function drawBox([name, score, x, y, w, h], style, label = true) {
  const box = document.createElement('div');
  box.className = 'box ' + style;
  Object.assign(box.style, {
    left: x / 15.36 + '%', top: y / 10.24 + '%',
    width: w / 15.36 + '%', height: h / 10.24 + '%',
  });
  if (label) {
    const tag = document.createElement('span');
    tag.textContent = (style === 'duplicate' ? '× ' : '') + name + ' ' + score.toFixed(2);
    box.append(tag);
  }
  boxes.append(box);
}

function render() {
  const scene = scenes[current];
  const combined = view === 'merged';
  const merged = scene.sam3.map(([name, confidence, ...box]) => {
    const other = scene.gdino.find(d => d[0] === name);
    return [name, other ? Math.min(other[1], confidence) : confidence, ...box];
  });
  const main = combined ? merged : scene[view];
  // 아래 작은 사진과 같은 파일을 골라야 사진을 바꿀 때 다시 받지 않는다
  photo.srcset = scene.name + '-1080.webp 1080w, ' + scene.name + '.webp 1536w';
  photo.src = scene.name + '.webp';
  photo.alt = scene.alt;
  boxes.replaceChildren();
  main.forEach((d, i) => drawBox(d, i === 0 ? 'first' : 'second-box'));
  if (view === 'gdino' || (combined && phase === 0)) {
    scene.extra.forEach((d, i) => drawBox(d, combined ? 'duplicate' : 'secondary-detection', i === 0));
  }
  samples.forEach((button, i) => button.setAttribute('aria-pressed', String(i === current)));
  views.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.view === view)));
  const names = merged.map(d => d[0]).join(', ');
  const headlines = [scene.title, '승인 전 최종 확인', '검수 완료 · 라벨 2개 승인'];
  const captions = [
    scene.text,
    '남은 라벨은 ' + names + '입니다. 물체의 경계와 빠진 항목이 없는지 확인하세요.',
    '앱이 내보낸 실제 예시를 내려받을 수 있습니다. 로컬 앱은 승인 이미지 8장부터 첫 자동 학습을 시도합니다.',
  ];
  document.querySelector('#question').textContent = combined ? headlines[phase] : scene.title;
  document.querySelector('#reason').textContent = combined ? captions[phase] :
    (view === 'sam3' ? 'SAM 3 검출 결과: ' + names + '. 물체마다 박스가 하나씩 있습니다.' :
      'Grounding DINO 검출 결과: ' + main.map(d => d[0]).join(', ') + '. 중복 후보는 ' + scene.extra.length + '개입니다.');
  step.textContent = combined ? ['중복 ' + scene.extra.length + '개 제거', '라벨 2개 승인', '다시 검수'][phase] : '통합 검수로 돌아가기';
  exportsPanel.hidden = !combined || phase !== 2;
  exportsPanel.children[0].href = scene.name + '.webp';
  exportsPanel.children[1].href = 'examples/' + scene.name + '.txt';
  const count = boxes.childElementCount;
  progress.textContent = (combined && phase === 2 ? '승인 ' : '검출 박스 ') + count + '개 · 저장이나 학습 없이 체험합니다.';
  setOriginal(false);
}

function setOriginal(show) {
  boxes.hidden = show;
  original.setAttribute('aria-pressed', String(show));
  original.textContent = show ? '박스 보기' : '원본 보기';
}
samples.forEach((button, index) => button.addEventListener('click', () => {
  if (index === current) return;
  current = index;
  phase = 0;
  render();
}));
views.forEach(button => button.addEventListener('click', () => {
  view = button.dataset.view;
  render();
}));
original.addEventListener('click', () => setOriginal(!boxes.hidden));
step.addEventListener('click', () => {
  if (view === 'merged') phase = (phase + 1) % 3;
  view = 'merged';
  render();
});
render();
document.documentElement.classList.add('ready');
