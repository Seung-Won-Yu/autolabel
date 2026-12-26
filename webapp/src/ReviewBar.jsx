import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import { Icon } from './Icon'
import { changes, modeGroups, routeLabel, searchModes, totalChanges } from './review'
import './review.css'

function duration(ms) {
  if (ms > 0 && ms < 1000) return `${ms}ms`
  return clockText(ms)
}

function clockText(ms) {
  const seconds = Math.floor(ms / 1000)
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`
}

function Breakdown({ counts: c }) {
  return <span>추가 {c.added} · 삭제 {c.removed} · 종류 {c.relabeled} · 위치·크기 {c.resized}
    {c.accepted > 0 && <> (예시 수락 {c.accepted})</>}</span>
}

function Comparison({ rows }) {
  if (!rows.length) return <small>예시를 사용하거나 끈 상태로 직접 승인하면 비교가 시작됩니다.</small>
  return <div className="review-comparison">
    <table>
      <caption>검색 방식별 비교 · 직접 승인한 사진의 장당 평균</caption>
      <thead><tr><th>검색 방식</th><th>사진</th><th>검수</th><th>추론 중</th><th>수정</th><th>직접 추가</th><th>수락</th></tr></thead>
      <tbody>{rows.map(r => {
        const avg = (v, digits = 1) => (v / r.photos).toFixed(digits)
        return <tr key={r.search_mode}>
          <th scope="row">{searchModes[r.search_mode] || '방식 혼합'}</th><td>{r.photos}장</td>
          <td>{avg(r.active_ms / 1000)}초</td><td>{avg(r.wait_ms / 1000, 2)}초</td>
          <td>{avg(r.edits)}</td><td>{avg(r.manual_boxes)}</td><td>{avg(r.accepted)}</td>
        </tr>
      })}</tbody>
    </table>
    <small>점선 수락도 수정에 포함됩니다. 사진 난이도가 달라 평균 차이가 곧 시간 절감 효과는 아닙니다.</small>
  </div>
}

const reasons = {
  collect: '이력 수집 중 · 같은 방식으로 3장부터 판단',
  retained: '그대로 쓴 후보가 많아 이전 방식 유지',
  low_yield: '채택 없이 직접 추가가 반복돼 무거운 비교를 잠시 쉽니다',
  periodic: '두 장 사용 후 다시 비교',
  new_class: '새 종류를 승인해 다시 비교',
  requested: '요청에 따라 다시 비교',
  unavailable: '기존 방식 오류로 다시 비교',
  uncertain: '수락·수정 결과가 엇갈려 다시 비교',
}

export default function ReviewBar({ clock, anns, pid, search, autoTrain, toggleTraining, measuring }) {
  const { mode, changeMode, available, dinoAvailable, retry, transfer, proposals, accept, dismiss,
    prefetch, changePrefetch, markWrong } = search
  const shown = useRef(null)
  useEffect(() => {
    if (transfer?.routing && !transfer.missing) {
      if (shown.current?.routing !== transfer.routing) shown.current = { routing: transfer.routing, seen: new Set() }
      for (const d of proposals) shown.current.seen.add(d.meta)
      clock.recordDisplay(transfer.routing, shown.current.seen.size, transfer.elapsed)
    }
    transfer?.task?.display({
      outcome: transfer.failed ? 'failed' : proposals.length ? 'shown' : 'empty',
      candidates: proposals.length, model_load_ms: transfer.loads, route: transfer.routing?.route,
      prefetch_hit: transfer.hit ?? null,
    })
  }, [clock, transfer, proposals])
  const [expanded, setExpanded] = useState(false)
  const [summary, setSummary] = useState(null)
  const [, refresh] = useState(0)
  useEffect(() => {
    const active = () => document.visibilityState === 'visible' && document.hasFocus()
    const focus = () => clock.show(active())
    const input = () => clock.input()
    const timer = setInterval(() => refresh(n => n + 1), 500)
    const events = ['pointerdown', 'pointermove', 'keydown', 'wheel']
    for (const event of events) window.addEventListener(event, input, { passive: true })
    window.addEventListener('blur', focus)
    window.addEventListener('focus', focus)
    document.addEventListener('visibilitychange', focus)
    return () => {
      clearInterval(timer)
      for (const event of events) window.removeEventListener(event, input)
      window.removeEventListener('blur', focus)
      window.removeEventListener('focus', focus)
      document.removeEventListener('visibilitychange', focus)
    }
  }, [clock])

  useEffect(() => {
    if (!expanded) return
    let cancelled = false
    setSummary(null)
    Promise.all([api.reviewSummary(pid), api.reviewComparison(pid)])
      .then(([s, rows]) => { if (!cancelled) setSummary({ ...s, rows }) })
      .catch(() => { if (!cancelled) setSummary(false) })
    return () => { cancelled = true }
  }, [expanded, pid, clock, clock.complete])

  const time = clock.read()
  const c = changes(clock.initial, anns)
  const used = transfer?.examples || []
  const names = [...new Set(used.map(e => e.file_name))]
  const sources = [...new Set(used.map(e => e.image_id))]
  const routing = transfer?.routing
  const policy = routing?.policy
  const contrast = routing?.contrast
  const engines = { shape: '모양', yoloe: 'YOLOE', dinov3: 'DINOv3', sam3_example: 'SAM 3' }
  const engine = [...new Set(used.map(e => engines[e.engine]))].join(' + ')
  return (
    <section className={mode === 'contrast' ? 'review-meter contrast' : 'review-meter'} aria-label="검수 기록">
      <div className="review-line">
        <button className="review-toggle fold plain" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>
          {clock.complete ? '검수 완료' : clock.paused ? '검수 일시정지' : '검수 중'} <b>{clockText(time.active_ms)}</b>
          <span>수정 <b>{totalChanges(c)}건</b></span>
        </button>
        {!expanded && totalChanges(c) > 0 && <span className="review-inline"><Breakdown counts={c} /></span>}
        <label>프로젝트 예시
          <select value={mode} disabled={measuring} title={measuring ? '측정 중에는 검색 방식을 고정합니다' : undefined}
            onChange={e => changeMode(e.target.value)}>
            {modeGroups.map(([group, modes]) => <optgroup key={group} label={group}>
              {Object.entries(modes).map(([id, label]) =>
                <option key={id} value={id}
                  disabled={(id === 'single' && !available) || (['dinov3', 'contrast'].includes(id) && !dinoAvailable)}>
                  {label}{['dinov3', 'contrast'].includes(id) && !dinoAvailable ? ' (사용 불가)' : ''}
                </option>)}
            </optgroup>)}
          </select>
        </label>
      </div>
      {expanded && <div className="review-details">
        <label className="review-training"><input type="checkbox" checked={prefetch} disabled={measuring}
          onChange={e => changePrefetch(e.target.checked)} />다음 사진 한 장 미리 준비 · 실험</label>
        <small>다음 이미지를 미리 열고 모양·DINOv3 특징을 준비합니다. 후보는 이동할 때 최신 예시로 계산합니다.
          모양 검색은 미리 준비해도 더 빠르지 않을 수 있습니다.
          {measuring && ' 측정 중에는 변경할 수 없습니다.'}</small>
        <details className="review-guide">
          <summary>예시 검색과 모델 학습은 어떻게 다른가요? · 자동 학습 {autoTrain ? '켜짐' : '꺼짐'}</summary>
          <p>직접 그리거나 고친 박스가 있는 사진을 승인하세요. 다음 사진부터 같은 프로젝트의 예시를 참고합니다.
            누적 모드는 최근 6장, 최대 24개 박스를 사용합니다. 수락만 한 박스는 새 예시로 쓰지 않습니다.</p>
          <p><b>프로젝트 맞춤</b>은 직접 고쳐 승인한 사진 중 최대 4장을 그보다 앞선 예시로 다시 찾아봅니다.
            맞힌 박스와 불필요한 후보를 비교해 최대 두 방식을 고릅니다. 같은 종류를 3장에 걸쳐 고치기 전에는 기본 검색을 사용합니다.
            설치된 모델만 사용하며 처음 비교하거나 새 수정이 쌓이면 대기가 길어질 수 있습니다.</p>
          <p>모양만 선택하면 모델 파일 없이 같은 해상도의 고대비 흑백 사진에서 분리된 점의 밝기·크기·모양을 비교합니다.
            {available ? ' 자동 선택은 그 밖의 예시에 사전 학습된 YOLOE를 최대 3번 사용합니다.' : ' YOLOE 미설치 또는 비활성 상태라 모양만 비교합니다.'}
            {' '}예시 검색은 모델을 다시 학습하지 않습니다.</p>
          <p><b>누적 · DINOv3</b>는 승인 박스 안과 주변 배경을 비교해 닮은 영역을 점선으로 제안합니다.
            {' '}사전 학습된 범용 모델을 사용하며 자동 선택과 별개입니다. 경계와 종류는 직접 확인하세요.
            {!dinoAvailable && ' 사용하려면 models/dinov3_vits16.safetensors 파일과 모델 사용 설정을 확인한 뒤 프로젝트를 다시 여세요.'}</p>
          <p><b>정답·오답 비교</b>는 검수 이력으로 고른 방식에서 후보가 없을 때만 DINOv3로 최대 5개를 더 찾습니다.
            ×로 표시하고 승인한 오답은 같은 프로젝트의 보충 검색에만 사용됩니다. 숨기기는 오답으로 기록하지 않습니다.</p>
          <label className="review-training"><input type="checkbox" checked={autoTrain} onChange={toggleTraining} />
            승인 데이터로 전용 모델 자동 학습</label>
          <small>예시 검색과 별도입니다. 첫 8장 승인부터, 이후 새 승인 5장마다 학습을 시도합니다. 꺼도 이미 시작한 학습은 계속됩니다.</small>
        </details>
        {policy && <div><b>최근 승인 이력 · 최대 16장</b>
          {policy.stats.map(row => <div key={row.route.join()}>
            {routeLabel(row)} · {row.photos}장 · {row.shown > 0
              ? <>수락 {row.kept + row.corrected}/{row.shown} ({Math.round((row.kept + row.corrected) * 100 / row.shown)}%)</>
              : '표시 후보 없음'}
            {' · '}수락 후 수정 {row.corrected}개 · 직접 추가 {row.manual}개 · 검색 평균 {duration(Math.round(row.ms / row.photos))}
          </div>)}
          <small>{mode === 'contrast' ? '이 모드에서 승인한 결과만 비교합니다. 각 방식에 보충 검색 결과가 포함됩니다.' : '프로젝트 맞춤과 검수 이력 자동 선택에서 기록한 승인만 비교합니다.'} 그대로 쓴 후보를 더 높게 평가합니다.
            두 장 유지 후 또는 새 종류 승인 후에는 최근 수정 한 장으로 다시 비교합니다.</small>
        </div>}
        {routing && <div><b>이번 선택 · {routeLabel(routing)}</b>
          {routing.trials ? <> · 이전 수정 {routing.trials}장 다시 검사
            {Object.entries(routing.evidence).map(([name, score]) =>
              <small key={name}>{routeLabel({ route: [name] })} · 일치 {score.hits}개 / 불일치 {score.extra}개</small>)}
          </> : !policy && <small>비교할 반복 예시가 부족해 기본 검색을 사용합니다.</small>}
        </div>}
        {names.length > 0 && <div><b>이번에 참고한 사진</b> {names.join(' · ')}</div>}
        <div><b>이 사진</b> <Breakdown counts={c} /> · 검색·추론 구간 {duration(time.wait_ms)}</div>
        <div><b>프로젝트</b> {summary === null ? '불러오는 중…' : !summary ? '기록을 불러오지 못했습니다.' : <>
          직접 검수 {summary.reviewed}장 (승인 {summary.approved} · 거부 {summary.reviewed - summary.approved})
          {' · '}{duration(summary.active_ms)} · 수정 {totalChanges(summary)}건 · 검색·추론 구간 {duration(summary.wait_ms)}
          <br /><Breakdown counts={summary} /></>}</div>
        <small>직접 승인·거부한 사진의 최종 수정만 셉니다. 검수 시간은 창 이탈·1분 초과 무입력·검색 및 추론 구간을 제외합니다. 검색 중에도 편집할 수 있어 실제 대기와 다릅니다.</small>
        {summary && <Comparison rows={summary.rows} />}
      </div>}
      {transfer && <div className="review-transfer">
        <span role="status">{routing && <b>맞춤 · {routeLabel(routing)} · </b>}
          {policy && <>{reasons[policy.reason]} · </>}
          {contrast && <>보충 검색 · 정답 {contrast.positives} · 오답 {contrast.negatives} · 제외 {contrast.suppressed}개 · </>}
          {used.length > 0 && <><b>{!routing && engine + ' · '}예시 {sources.length}장 / {new Set(used.map(e => e.image_id + ':' + e.key)).size}개</b> → </>}
          {routing?.failed.length > 0 && <strong>{routing.failed.join(', ')} 오류 · 가능한 방식으로 계속합니다. </strong>}
          {transfer.message || (proposals.length ? `점선 후보 ${proposals.length}개 · 눌러서 반영`
            : transfer.applied ? '후보 반영 완료 · 누락 확인 후 승인하세요' : '새 후보 없음 · 누락을 직접 확인하세요')}
          {transfer.missing > 0 && ` · 원본 ${transfer.missing}장 열기 실패`}</span>
        {(transfer.failed || transfer.dismissed) && <button onClick={retry}>다시 검색</button>}
        {policy && <button onClick={retry}>전체 다시 비교</button>}
        {proposals.length > 0 && <div className="proposal-picks" role="group" aria-label="겹친 점선은 번호로 선택">
          {proposals.map((p, i) => {
            const label = `${i + 1}번 ${p.replaceKey ? p.fromClass + ' → ' + p.class_name : p.class_name + ' 추가'}`
            return <span className="proposal-pair" key={i}>
              <button title={label} aria-label={label} onClick={() => accept(p)}>{i + 1}</button>
              {mode === 'contrast' && <button className="wrong" title={`${i + 1}번은 ${p.class_name} 아님`}
                aria-label={`${i + 1}번 ${p.class_name} 오답`} disabled={clock.negatives.length >= 32}
                onClick={() => markWrong(p)}><Icon name="x" size={12} /></button>}
            </span>
          })}
        </div>}
        {!transfer.dismissed && <button onClick={dismiss}>{transfer.pending ? '검색 취소' : proposals.length ? '후보 숨기기' : '닫기'}</button>}
      </div>}
      {!clock.complete && (mode === 'contrast' || clock.negatives.length > 0) && <div className="review-negative">
        <span>×는 해당 종류가 아닌 후보에만 누르세요. 승인 후 반영됩니다. 위치만 틀리면 수락 후 고치세요.</span>
        {clock.negatives.map((n, i) => <button key={i} title={n.bbox.join(', ')}
          onClick={() => markWrong(null, i)}>{n.class_name} 오답 취소 {i + 1}</button>)}
      </div>}
    </section>
  )
}
