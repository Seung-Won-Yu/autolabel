import { useEffect, useRef } from 'react'
import { classColor } from './api'
import { ensembleReviewSummary } from './autolabel'
import { isExample } from './review'

export function AnnPanel({ anns, ontology, selectedId, setSelectedId, hoverId, setHoverId,
  onDelete, onClass, hidden, setHidden }) {
  const listRef = useRef()
  // 클래스별 개수 — 23개가 드롭다운 23줄로만 늘어서면 무엇이 몇 개인지 안 보인다
  const counts = anns.reduce((m, a) => ({ ...m, [a.class_name]: (m[a.class_name] || 0) + 1 }), {})
  const toggle = (cls) => {
    const next = new Set(hidden)
    if (next.has(cls)) next.delete(cls)
    else next.add(cls)
    setHidden(next)
  }
  const shown = anns.filter((a) => !hidden.has(a.class_name))
  const ensemble = ensembleReviewSummary(anns)
  const ensembleUi = {
    consensus: { label: '두 모델 일치', title: 'SAM 3와 Grounding DINO가 같은 물체로 판단' },
    sam3_only: { label: 'SAM 3 단독', title: 'SAM 3만 찾은 후보 — 우선 검수' },
    gdino_only: { label: 'DINO 단독', title: 'Grounding DINO만 찾은 후보 — 우선 검수' },
  }
  // 캔버스에서 박스를 클릭하면 패널의 해당 행으로 스크롤
  useEffect(() => {
    if (!selectedId || !listRef.current) return
    listRef.current.querySelector(`[data-key="${selectedId}"]`)
      ?.scrollIntoView({ block: 'nearest' })
  }, [selectedId])

  return (
    <div className="annpanel" ref={listRef}>
      <div className="panel-title">어노테이션 ({anns.length})</div>
      {Object.keys(counts).length > 0 && (
        <>
          <div className="clschips">
            {Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([cls, n]) => (
              <button key={cls} className={`clschip${hidden.has(cls) ? ' off' : ''}`}
                title={hidden.has(cls) ? '캔버스에 다시 표시' : '캔버스에서 숨기기'}
                onClick={() => toggle(cls)}>
                <i style={{ background: classColor(ontology, cls) }} />
                {cls} <b>{n}</b>
              </button>
            ))}
          </div>
          <div className="hint">
            이름을 누르면 해당 종류의 박스를 숨기거나 다시 표시합니다.
          </div>
        </>
      )}
      {ensemble.total > 0 && (
        <div className="ensemble-review-summary" role="status">
          <div><span className="ensemble-chip consensus">두 모델 일치 {ensemble.consensus}</span>
            <span className="ensemble-chip solo">단독 {ensemble.reviewFirst}</span></div>
          <small>{ensemble.reviewFirst ? '한 모델만 찾은 박스부터 확인하세요.' : '두 모델이 찾은 박스도 확인해 주세요.'}</small>
        </div>
      )}
      {anns.length === 0 && <div className="hint">아직 없음 — 오토라벨 또는 드래그로 시작</div>}
      {shown.map((a, i) => (
        <div key={a._key} data-key={a._key}
          className={`annrow ${selectedId === a._key ? 'active' : ''} ${hoverId === a._key ? 'hovered' : ''}`}
          // 행을 누르면 클래스 드롭다운에 포커스가 남아 화살표를 그쪽이 먹는다.
          // 박스를 고른 뒤 바로 화살표로 미세조정할 수 있어야 한다.
          onClick={(e) => {
            setSelectedId(a._key)
            if (e.target.tagName === 'SELECT') e.target.blur()
          }}
          onMouseEnter={() => setHoverId(a._key)}
          onMouseLeave={() => setHoverId(null)}>
          <span className="annidx">{i + 1}</span>
          <i style={{ background: classColor(ontology, a.class_name) }} />
          <select value={a.class_name} aria-label={`${i + 1}번 박스 종류`} title={a.class_name} onClick={(e) => e.stopPropagation()}
            onChange={(e) => onClass(a._key, e.target.value)}>
            {ontology.map((c) => <option key={c.name}>{c.name}</option>)}
          </select>
          <button className="x" aria-label={`${i + 1}번 ${a.class_name} 박스 삭제`}
            onClick={(e) => { e.stopPropagation(); onDelete(a._key) }}>×</button>
          <div className="ann-evidence">
            <small>{a.source === 'model' ? 'AI' : isExample(a) ? '예시 수락' : '직접 입력'} {a.confidence?.toFixed(2)}{a.segmentation ? ' ▦' : ''}</small>
            {a.meta?.ensemble?.agreement && (
              <span className={`ensemble-chip row ${a.meta.ensemble.agreement}`}
                title={ensembleUi[a.meta.ensemble.agreement]?.title || '앙상블 후보'}>
                {ensembleUi[a.meta.ensemble.agreement]?.label || '후보'}
              </span>
            )}
            {a.meta?.vlm && (
              <span className={`vchip ${a.meta.vlm.verdict}`}
                title={`문맥 심판: ${a.meta.vlm.reason}`}>
                {a.meta.vlm.verdict === 'pass' ? '✓' : a.meta.vlm.verdict === 'fail' ? '✗' : '?'}
              </span>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}
