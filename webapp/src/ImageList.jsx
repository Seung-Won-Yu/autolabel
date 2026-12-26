import { useEffect, useRef, useState } from 'react'
import { api } from './api'

// 목록 행 높이 — 창 렌더링이 스크롤 위치로 구간을 계산하므로 CSS의
// `.ilist li` 높이와 반드시 같아야 한다 (index.css 참조).
const ROW_H = 54

export function ImageList({ visible, current, onOpen, filter, setFilter, sortMode, setSortMode,
  onDelete, onBulk, sampleMode = false }) {
  const badge = { unlabeled: '·', prelabeled: '◐', approved: '✓', rejected: '✗' }
  const pos = visible.findIndex((im) => im.id === current?.id)

  // 창 렌더링 — 보이는 구간만 DOM에 올린다. 예전엔 전부 올려서 310장이면
  // 노드 2364개(행당 7개)였고, 1만 장이면 7만 개가 되어 못 버틴다.
  // 행 높이가 CSS로 고정(ROW_H)이라 스크롤 위치만으로 구간을 계산할 수 있다.
  const listRef = useRef(null)
  const [scrollTop, setScrollTop] = useState(0)
  const [viewH, setViewH] = useState(600)
  useEffect(() => {
    const el = listRef.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setViewH(e.contentRect.height))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const OVERSCAN = 6  // 위아래 여유 — 빠르게 스크롤할 때 빈칸이 보이지 않게
  const start = Math.max(0, Math.floor(scrollTop / ROW_H) - OVERSCAN)
  const end = Math.min(visible.length, Math.ceil((scrollTop + viewH) / ROW_H) + OVERSCAN)
  const window_ = visible.slice(start, end)

  // 현재 이미지를 보이게 스크롤. 창 렌더링에서는 scrollIntoView를 쓸 수 없다 —
  // 화면 밖 행은 DOM에 없기 때문이다. 위치를 직접 계산한다.
  useEffect(() => {
    const el = listRef.current
    if (!el || pos < 0) return
    const top = pos * ROW_H
    if (top < el.scrollTop) el.scrollTop = top
    else if (top + ROW_H > el.scrollTop + el.clientHeight) {
      el.scrollTop = top + ROW_H - el.clientHeight
    }
    // 상태도 직접 맞춘다. scroll 이벤트만 믿으면 연속 이동에서 상태가 뒤처져
    // 창이 원래 자리에 머물고 현재 행이 DOM에 없는 일이 생긴다.
    setScrollTop(el.scrollTop)
  }, [pos])
  // 다중 선택 — Shift=범위, Cmd/Ctrl=토글 (파일 목록의 표준 관례)
  const [picked, setPicked] = useState(new Set())
  const anchor = useRef(null)

  const onRowClick = (im, i, e) => {
    if (e.shiftKey && anchor.current != null) {
      const [a, b] = [anchor.current, i].sort((x, y) => x - y)
      setPicked(new Set(visible.slice(a, b + 1).map((x) => x.id)))
      return
    }
    if (e.metaKey || e.ctrlKey) {
      const next = new Set(picked)
      if (next.has(im.id)) next.delete(im.id)
      else next.add(im.id)
      setPicked(next)
      anchor.current = i
      return
    }
    // 평소 클릭은 선택을 지우고 그 이미지를 연다 (기존 동작 유지)
    setPicked(new Set())
    anchor.current = i
    onOpen(im)
  }

  const applyBulk = async (status) => {
    const ids = [...picked]
    await onBulk(ids, status)
    setPicked(new Set())
  }


  return (
    <div className="imagelist">
      {sampleMode ? (
        <div className="sample-banner"><b>검수 표본 {visible.length}장</b> · 목록 잠금</div>
      ) : <div className="row filters">
        {/* 거부도 필터에 둔다 — 예전엔 '전체'에서만 보여 되살릴 방법이 없었다 */}
        {['all', 'prelabeled', 'approved', 'unlabeled', 'rejected', 'flagged'].map((f) => (
          <button key={f} className={filter === f ? 'active' : ''} onClick={() => setFilter(f)}
            title={f === 'rejected' ? '거부한 이미지 — 익스포트에서 제외됩니다'
              : f === 'flagged' ? '문맥 심판이 위반(✗)·불확실(?)로 판정한 박스가 있는 이미지' : undefined}>
            {{ all: '전체', prelabeled: '리뷰 대기', approved: '승인',
              unlabeled: '미라벨', rejected: '거부', flagged: '심판 ✗' }[f]}
          </button>
        ))}
        <button className={sortMode === 'conf' ? 'active' : ''}
          onClick={() => setSortMode(sortMode === 'conf' ? 'none' : 'conf')} title="신뢰도 낮은 이미지 먼저">불확실</button>
        <button className={sortMode === 'qa' ? 'active' : ''}
          onClick={() => setSortMode(sortMode === 'qa' ? 'none' : 'qa')} title="모델과 라벨이 싸우는 이미지 먼저 (QA 분석 후)">의심</button>
      </div>}
      {!sampleMode && picked.size > 0 ? (
        <div className="row bulkbar">
          <b>{picked.size}장 선택</b>
          <button className="ok" onClick={() => applyBulk('approved')}>✓ 일괄 승인</button>
          <button className="bad" onClick={() => applyBulk('rejected')}>✗ 일괄 거부</button>
          <button onClick={() => setPicked(new Set())}>해제</button>
        </div>
      ) : (
        <div className="hint">
          {pos >= 0 ? <b>{pos + 1} / {visible.length}</b> : `${visible.length}장`}
          {sampleMode ? ' · ←→ 이동 · 위에서 정상/오류 판정' : ' · ←→ 이동 · Shift/⌘+클릭 다중 선택'}
        </div>
      )}
      {/* 스크롤러(div) 안에 전체 높이만큼의 ul을 두고 보이는 행만 절대 위치로
          얹는다. 스크롤 컨테이너에 패딩을 주는 방식은 패딩 변화가 다시 스크롤
          위치를 흔들어 구간 계산이 어긋났다. */}
      <div className="ilist" ref={listRef}
        onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}>
        <ul className="ilist-inner" style={{ height: visible.length * ROW_H }}>
        {window_.map((im, wi) => {
          const i = start + wi
          return (
          <li key={im.id} style={{ top: i * ROW_H }}
            role="button" tabIndex={0} aria-current={current?.id === im.id ? 'true' : undefined}
            className={`${current?.id === im.id ? 'active' : ''}${picked.has(im.id) ? ' picked' : ''}`}
            onClick={(e) => onRowClick(im, i, e)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault()
                onRowClick(im, i, e)
              }
            }}>
            <img src={api.thumbUrl(im.id)} loading="lazy" alt="" width="44" height="44" />
            <div className="meta">
              <div className="name">{im.file_name}</div>
              <small>
                <span className={`badge ${im.status}`}>{badge[im.status] || '·'}</span>
                {im.ann_count > 0 ? ` ${im.ann_count}개` : ' 라벨 없음'}
                {im.min_conf != null ? ` · conf ${im.min_conf.toFixed(2)}` : ''}
                {im.qa_score != null ? ` · QA ${im.qa_score}` : ''}
                {(im.vlm_flags ?? 0) > 0 ? <span className="vflag"> · 심판 ✗{im.vlm_flags}</span> : null}
              </small>
            </div>
            {!sampleMode && <button className="x rowdel" title="이미지 삭제"
              onClick={(e) => { e.stopPropagation(); onDelete(im) }}>×</button>}
          </li>
          )
        })}
        </ul>
      </div>
    </div>
  )
}
