import { useEffect, useRef } from 'react'
import { classColor } from './api'
import { ensembleReviewSummary } from './autolabel'
import { isExample } from './review'
import { Icon } from './Icon'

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
              <button key={cls} className={`clschip${hidden.has(cls) ? ' off' : ''}`} aria-pressed={!hidden.has(cls)}
                title={hidden.has(cls) ? '캔버스에 다시 표시' : '캔버스에서 숨기기'}
                onClick={() => toggle(cls)}>
                <i style={{ background: classColor(ontology, cls) }} />
                <span>{cls}</span> <b>{n}</b><Icon name={hidden.has(cls) ? 'eyeOff' : 'eye'} size={14} />
              </button>
            ))}
          </div>
        </>
      )}
      {ensemble.total > 0 && (
        <div className="ensemble-review-summary" role="status">
          <div><span className="ensemble-chip consensus">두 모델 일치 {ensemble.consensus}</span>
            {ensemble.reviewFirst > 0 && <span className="ensemble-chip solo">단독 {ensemble.reviewFirst}</span>}</div>
          {ensemble.consensus > 0 && ensemble.reviewFirst > 0 && <small>한 모델만 찾은 박스부터 확인하세요.</small>}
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
            onClick={(e) => { e.stopPropagation(); onDelete(a._key) }}><Icon name="x" size={14} /></button>
          <div className="ann-evidence">
            <small>{a.source === 'model' ? 'AI' : isExample(a) ? '예시 수락' : '직접 입력'} {a.confidence?.toFixed(2)}{a.segmentation ? ' · 마스크' : ''}</small>
            {a.meta?.ensemble?.agreement && (
              <span className={`ensemble-chip row ${a.meta.ensemble.agreement}`}
                title={ensembleUi[a.meta.ensemble.agreement]?.title || '앙상블 후보'}>
                {ensembleUi[a.meta.ensemble.agreement]?.label || '후보'}
              </span>
            )}
            {a.meta?.vlm && (
              <span className={`vchip ${a.meta.vlm.verdict}`}
                title={`문맥 심판: ${a.meta.vlm.reason}`}>
                {{ pass: '부합', fail: '위반' }[a.meta.vlm.verdict] || '불확실'}
              </span>
            )}
          </div>
        </div>
      ))}
    </div>
  )
}
