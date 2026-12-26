import { useCallback, useEffect, useRef, useState } from 'react'
import { classColor } from './api'
import { Icon } from './Icon'

export function OntologyEditor({ project, setProject, saveOntology }) {
  const [rows, setRows] = useState(project.ontology)
  const [state, setState] = useState('saved')
  const rowsRef = useRef(project.ontology)
  const dirtyRef = useRef(false)
  const timerRef = useRef(null)
  const saveQueue = useRef(Promise.resolve())
  // 임계값 적용·프롬프트 실험 등 에디터 밖에서 온톨로지가 바뀌면 로컬
  // 스냅샷도 따라간다 — 안 하면 다음 키 입력의 save가 이전 스냅샷 전체를
  // PUT해 그 변경을 조용히 되돌린다
  const persist = useCallback((snapshot) => {
    setState('saving')
    // 요청을 직렬화한다. 키 입력 A의 느린 응답이 더 최신 B를 나중에 덮는
    // 온톨로지 전체 PUT 레이스를 막는다.
    const run = saveQueue.current.catch(() => {}).then(
      () => saveOntology(project.id, snapshot))
    saveQueue.current = run
    run.then(() => {
      if (rowsRef.current === snapshot) {
        dirtyRef.current = false
        setState('saved')
      }
    }).catch(() => {
      if (rowsRef.current === snapshot) setState('error')
    })
    return run
  }, [project.id, saveOntology])
  useEffect(() => {
    rowsRef.current = project.ontology
    dirtyRef.current = false
    setRows(project.ontology)
    setState('saved')
    return () => {
      clearTimeout(timerRef.current)
      // 프로젝트를 즉시 나가도 마지막 편집을 직렬 큐 끝에 붙여 보낸다.
      if (dirtyRef.current) {
        const snapshot = rowsRef.current
        saveQueue.current = saveQueue.current.catch(() => {}).then(
          () => saveOntology(project.id, snapshot))
      }
    }
  }, [project.id]) // eslint-disable-line
  const update = (next) => {
    rowsRef.current = next
    dirtyRef.current = true
    setRows(next)
    setProject((p) => ({ ...p, ontology: next }))
    setState('dirty')
    clearTimeout(timerRef.current)
    timerRef.current = setTimeout(() => persist(next), 500)
  }
  const save = () => {
    clearTimeout(timerRef.current)
    return persist(rowsRef.current)
  }
  return (
    <details open>
      <summary>클래스 ({rows.length})</summary>
      {rows.length > 0 && <div className="onto-row head" aria-hidden="true"><i /><span>클래스</span><span>프롬프트(영문)</span><span>임계값</span></div>}
      {rows.map((c, i) => (
        <div className="onto-row" key={i}>
          <i className="dot" style={{ background: classColor(rows, c.name) }} />
          <input value={c.name} placeholder="클래스" autoComplete="off" spellCheck={false} title={c.name} aria-label={`${i + 1}번 클래스 이름`}
            onChange={(e) => update(rows.map((r, j) => (j === i ? { ...r, name: e.target.value } : r)))} />
          <input value={c.prompt} placeholder="프롬프트" autoComplete="off" spellCheck={false} title={c.prompt} aria-label={`${i + 1}번 검출 프롬프트`}
            onChange={(e) => update(rows.map((r, j) => (j === i ? { ...r, prompt: e.target.value } : r)))} />
          <input type="number" aria-label={`${i + 1}번 임계값`} step="0.05" min="0" max="1" value={c.threshold}
            onChange={(e) => update(rows.map((r, j) => (j === i ? { ...r, threshold: +e.target.value } : r)))} />
          <button className="x" aria-label={`${i + 1}번 클래스 삭제`} onClick={() => update(rows.filter((_, j) => j !== i))}><Icon name="x" size={14} /></button>
        </div>
      ))}
      <div className="row ontology-actions">
        <button onClick={() => update([...rows, { name: '', prompt: '', threshold: 0.35 }])}><Icon name="plus" size={14} />클래스</button>
        <button className={state === 'dirty' || state === 'error' ? 'primary' : ''}
          disabled={state === 'saved' || state === 'saving'} onClick={save}>
          {state === 'saving' ? '저장 중…' : state === 'saved' ? '저장됨' : '변경 저장'}
        </button>
        {state === 'error' && <small className="bad-text" role="alert">저장 실패 — 다시 시도하세요</small>}
      </div>
    </details>
  )
}
