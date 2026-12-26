// 저장된 CPU 평가 집계만 사용한다. 검출 기준 사이의 보간이나 재추론은 하지 않는다.
(() => {
  if (typeof pcbSweep === 'undefined') return;
  const lab = document.querySelector('#lab');
  const defect = lab.querySelector('#defect');
  const threshold = lab.querySelector('#threshold');
  const augment = lab.querySelector('#augment');
  const tracks = lab.querySelector('#tracks');
  const format = n => n.toLocaleString('ko-KR');
  const delta = n => n === 0 ? '변동 없음' : format(Math.abs(n)) + '개 ' + (n > 0 ? '증가' : '감소');

  function counts(rows, conf) {
    const {classes} = rows.find(row => row.conf === conf);
    const subset = defect.value === 'all' ? Object.values(classes) : [classes[defect.value]];
    const sum = key => subset.reduce((total, row) => total + row[key], 0);
    const hits = sum('matched'), truth = sum('ground_truth'), candidates = sum('detections');
    return {hits, truth, candidates, fp: candidates - hits, fn: truth - hits};
  }

  function drawRow(label, data, max) {
    const row = document.createElement('div');
    row.className = 'lab-row';
    row.innerHTML = '<div class="lab-head"><b></b><strong></strong></div>' +
      '<div class="lab-bar" aria-hidden="true"><span></span><span></span></div>' +
      '<div class="legend"><span></span><span></span><span></span></div>';
    row.querySelector('b').textContent = label;
    row.querySelector('strong').textContent = format(data.candidates) + '개 검토';
    const segments = row.querySelectorAll('.lab-bar span');
    segments[0].style.width = data.hits / max * 100 + '%';
    segments[1].style.width = data.fp / max * 100 + '%';
    const legend = row.querySelectorAll('.legend span');
    legend[0].textContent = '일치 ' + format(data.hits);
    legend[1].textContent = '오탐 ' + format(data.fp);
    legend[2].textContent = '누락 ' + format(data.fn);
    tracks.append(row);
  }

  function update() {
    const conf = threshold.valueAsNumber;
    const baseline = counts(pcbSweep.standard, .30);
    const active = counts(augment.checked ? pcbSweep.tta : pcbSweep.standard, conf);
    const max = Math.max(baseline.candidates, active.candidates, 1);
    lab.querySelector('#threshold-value').value = conf.toFixed(2);
    lab.querySelector('#scope').textContent = defect.selectedOptions[0].textContent.split(' · ')[0] +
      ' · 정답 ' + format(active.truth) + '개';
    tracks.replaceChildren();
    drawRow('기본 0.30', baseline, max);
    drawRow('선택 ' + conf.toFixed(2) + (augment.checked ? ' + TTA' : ''), active, max);
    const precision = active.candidates ? (100 * active.hits / active.candidates).toFixed(1) + '%' : '산출 불가';
    const recall = (100 * active.hits / active.truth).toFixed(1) + '%';
    lab.querySelector('#impact').textContent = '누락 ' + delta(active.fn - baseline.fn) +
      ' · 오탐 ' + delta(active.fp - baseline.fp) + '\n정밀도 ' + precision + ' · 재현율 ' + recall;
    lab.querySelectorAll('[data-preset]').forEach(button => {
      const tta = button.dataset.preset === 'tta';
      button.setAttribute('aria-pressed', String(augment.checked === tta && conf === (tta ? .10 : .30)));
    });
  }
  lab.querySelectorAll('[data-preset]').forEach(button => button.addEventListener('click', () => {
    augment.checked = button.dataset.preset === 'tta';
    threshold.value = augment.checked ? '.10' : '.30';
    update();
  }));
  lab.addEventListener('input', update);
  update();
  lab.hidden = false;
})();
