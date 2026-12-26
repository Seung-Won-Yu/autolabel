import { useEffect, useState } from 'react'

// 통계적 배치 검수 — 표본만 보고 배치 전체를 판정
export function SamplingPanel({ plan, current, sampleImages, onOpen, onSubmit, onClose }) {
  const [reviews, setReviews] = useState({})
  const [busy, setBusy] = useState(false)
  useEffect(() => { setReviews({}) }, [plan.lot_token])
  const reviewed = Object.keys(reviews).length
  const defects = Object.values(reviews).filter(Boolean).length
  const complete = sampleImages.length === plan.sample_size && reviewed === plan.sample_size
  const mark = (isDefect) => {
    if (!current || !plan.sample_image_ids.includes(current.id)) return
    const nextReviews = { ...reviews, [current.id]: isDefect }
    setReviews(nextReviews)
    const next = sampleImages.find((im) => !(im.id in nextReviews))
    if (next) onOpen(next)
  }
  return (
    <div className="card" style={{ borderColor: 'var(--accent)' }}>
      <div className="panel-title">📊 배치 검수 진행 중</div>
      <div className="hint">
        대기 <b>{plan.lot_size}</b>장 중 <b>{plan.sample_size}</b>장만 검사하면 됩니다
        (검수 {(plan.saving * 100).toFixed(0)}% 절감).<br />
        왼쪽 목록에는 <b>뽑힌 표본만</b> 표시됩니다. 현재 이미지의 라벨이 맞는지 판정하세요.
        불량 <b>{plan.max_defects}개 이하</b>면 배치 전체가 승인됩니다.
      </div>
      <div className="sampling-progress" aria-live="polite">
        판정 <b>{reviewed}/{plan.sample_size}</b> · 오류 <b>{defects}</b>
      </div>
      {sampleImages.length !== plan.sample_size && (
        <div className="bad-text">표본 일부를 찾을 수 없습니다. 취소 후 새 계획을 만드세요.</div>
      )}
      <div className="row">
        <button className="ok" disabled={!current} onClick={() => mark(false)}>✓ 정상 · 다음</button>
        <button className="bad" disabled={!current} onClick={() => mark(true)}>✗ 라벨 오류 · 다음</button>
      </div>
      <div className="row">
        <button className="primary" disabled={!complete || busy} onClick={async () => {
          setBusy(true)
          try { await onSubmit(defects) } finally { setBusy(false) }
        }}>{busy ? '판정 중…' : `배치 판정 (${defects}개 오류)`}</button>
        <button onClick={onClose}>취소</button>
      </div>
    </div>
  )
}
