import { useEffect, useRef, useState } from 'react'
import { searchModes } from './review'
import './review.css'

const seconds = ms => ms == null ? '—' : (ms / 1000).toFixed(2) + '초'
const label = run => (run.source === 'human' ? '사람' : '자동화') + ' · ' +
  (run.phase === 'seed' ? '예시 준비' : '본 검수') + ' · ' + searchModes[run.mode]
  + (run.prefetch ? ' · 미리 준비 켬' : ' · 미리 준비 끔')

function download(report) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = `review-${report.source}-${report.phase}-${report.mode}-${Date.now()}.json`
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function TimingResult({ report }) {
  if (!report) return null
  return <div className="timing-result">
    <div className="row"><b>{label(report)}</b>
      <button onClick={() => download(report)}>측정 JSON 저장</button></div>
    <p>{report.reason !== 'finished' && '중간 종료 · '}승인 {report.approved}장 · 장당 {seconds(report.per_photo_ms)}
      {' · '}마지막 승인까지 {seconds(report.elapsed_ms)} · 휴식 {seconds(report.break_ms)}</p>
    <p>검색 결과 표시 P95 {seconds(report.warm_p95_ms)} ({report.warm_n}장, 모델 로딩 제외)
      {' · '}모델 준비 {seconds(report.model_load_ms)}</p>
    <p>검색 중 첫 편집 {report.overlaps}회 · 검색 취소 {report.cancelled}회 · 오류 {report.errors}회</p>
    <small>첫 사진 요청부터 마지막 승인 응답까지 휴식만 뺍니다. 검색 시간은 실제 대기와 다를 수 있습니다.</small>
    {report.unsaved && <p role="alert">탭에 기록을 보관하지 못했습니다. 지금 파일로 저장하세요.</p>}
  </div>
}

export function TimingSetup({ value, onChange, report }) {
  return <details className="timing-setup">
    <summary>검수 시간 측정{value && ' · 다음 프로젝트에 적용'}</summary>
    <label className="row"><input type="checkbox" checked={!!value}
      onChange={e => onChange(e.target.checked ? { source: 'human', phase: 'review', mode: 'auto', prefetch: false } : null)} />
      첫 사진부터 측정</label>
    {value && <div className="row">
      <select aria-label="검수 주체" value={value.source} onChange={e => onChange({ ...value, source: e.target.value })}>
        <option value="human">사람</option><option value="automation">브라우저 자동화</option>
      </select>
      <select aria-label="측정 구간" value={value.phase} onChange={e => onChange({ ...value, phase: e.target.value })}>
        <option value="review">본 검수</option><option value="seed">예시 준비</option>
      </select>
      <select aria-label="측정 검색 방식" value={value.mode} onChange={e => onChange({ ...value, mode: e.target.value })}>
        {['off','auto','adaptive','feedback','contrast','shape','dinov3'].map(id => <option key={id} value={id}>{searchModes[id]}</option>)}
      </select>
      <label className="row"><input type="checkbox" checked={value.prefetch}
        onChange={e => onChange({ ...value, prefetch: e.target.checked })} />다음 사진 한 장 미리 준비</label>
    </div>}
    <p className="hint">측정을 켠 뒤 프로젝트를 열면 선택한 검색 방식으로 측정합니다. 예시 준비는 별도로 측정하세요.
      이 탭에는 마지막 결과만 남습니다. 다음 측정 전에 파일로 저장하세요.</p>
    <TimingResult report={report} />
  </details>
}

export function TimingBar({ run, finish, report, hide }) {
  const dialog = useRef(null)
  const [, refresh] = useState(0)
  useEffect(() => {
    if (!run) return
    const timer = setInterval(() => refresh(n => n + 1), 500)
    return () => clearInterval(timer)
  }, [run])
  if (!run) return <div className="timing-bar row"><TimingResult report={report} />
    <button onClick={hide}>결과 접기</button></div>
  const data = run.summary()
  return <div className="timing-bar row">
    <b>측정 중 · {label(run)}</b>
    <span>승인 {data.approved}장 · 장당 {seconds(data.per_photo_ms)}</span>
    <button disabled={run.saving} onClick={() => {
      if (run.saving) return
      dialog.current.showModal()
      run.pause()
    }}>휴식</button>
    <button disabled={run.saving} onClick={() => { if (!run.saving) finish() }}>
      {run.saving ? '저장 확인 중…' : '측정 종료'}
    </button>
    <dialog ref={dialog} aria-label="검수 휴식" onClose={run.resume}>
      <p>휴식 시간은 측정에서 제외합니다.</p>
      <button autoFocus onClick={() => dialog.current.close()}>검수 재개</button>
    </dialog>
  </div>
}
