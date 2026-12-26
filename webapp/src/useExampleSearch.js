import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { featureEngine, nextPhoto, scheduleNext } from './lookahead'
import { applyProposal, searchModes, transferProposals } from './review'

/**
 * 고쳐 승인한 박스로 지금 사진의 후보를 찾는다.
 *
 * 사진이 열리면 스스로 검색하고, 사진이 바뀌면 늦은 응답을 버린다. 후보를
 * 라벨로 바꾸는 일은 session에 맡긴다.
 */
export function useExampleSearch({ project, session, images, visible, sampling, hidden, ontologyRevision, busy, setMsg }) {
  const { current, anns, clock, isLive } = session
  const [transfer, setTransfer] = useState(null)
  const [available, setAvailable] = useState(false)
  const [dinoAvailable, setDinoAvailable] = useState(false)
  const [exampleMode, setExampleMode] = useState('auto')
  const [prefetch, setPrefetch] = useState(false)
  const searchRef = useRef(null)
  const cancelTransfer = useCallback(() => {
    searchRef.current?.abort()
    searchRef.current = null
    setTransfer(null)
  }, [])

  const prefetchRef = useRef(prefetch)
  prefetchRef.current = prefetch
  const searchNext = useCallback(async (mode, session, recheck = false) => {
    cancelTransfer()
    const controller = new AbortController()
    const task = session.visit?.search(mode)
    if (task) controller.signal.addEventListener('abort', task.cancel, { once: true })
    searchRef.current = controller
    const messages = {
      contrast: '승인 예시와 직접 표시한 오답을 비교하는 중…',
      feedback: '이 프로젝트의 수락·수정 이력으로 검색 방식을 고르는 중…',
      adaptive: '승인 기록을 비교해 검색 방식을 고르는 중… 첫 검색은 모델 준비로 오래 걸릴 수 있습니다.',
      dinov3: 'DINOv3로 예시 비교 중… 처음에는 모델과 예시를 불러옵니다.',
    }
    setTransfer({ pending: true, message: messages[mode] || '프로젝트 예시 검색 중…' })
    try {
      const started = performance.now()
      const r = await session.track(() => api.transfer(session.id, mode, controller.signal, prefetchRef.current, recheck))
      if (!controller.signal.aborted && isLive(session)) {
        if (!r.images) return setTransfer({ task, message: '직접 그리거나 고친 박스를 승인하면 다음 사진부터 참고합니다.' })
        session.recordMode(mode)
        setTransfer({ task, hit: r.prefetch_hit, loads: r.model_load_ms, examples: r.examples, results: r.detections, missing: r.missing, routing: r.routing,
          elapsed: Math.round(performance.now() - started),
          message: r.examples.length ? null : '맞는 예시가 없습니다. 모양·해상도와 검색 방식을 확인하세요.' })
      }
    } catch (e) {
      if (!controller.signal.aborted && isLive(session))
        setTransfer({ task, message: e.message, failed: true })
    }
  }, [cancelTransfer, isLive])

  // 수락만 하고 넘기거나 프로젝트를 다시 열어도 이전 직접 수정 예시를 사용한다.
  const hasExamples = images.some(im => im.status === 'approved' && im.review_source === 'manual')
  const photo = images.find(im => im.id === current?.id)
  const canSearch = !!photo && !sampling && !photo.is_val && !['val', 'test'].includes(photo.split)
    && ['unlabeled', 'prelabeled'].includes(photo.status)
  useEffect(() => {
    cancelTransfer()
    if (!clock || !canSearch) return
    // 참고할 예시가 아직 없는 첫 사진도 '예시 끄기'로 검수한 기록에 남긴다.
    if (exampleMode === 'off') {
      clock.recordMode('off')
      return
    }
    if (!hasExamples) return
    searchNext(exampleMode, clock)
    return () => searchRef.current?.abort()
  }, [clock, exampleMode, canSearch, hasExamples, ontologyRevision, searchNext, cancelTransfer])

  const lookaheadPid = project?.id
  const lookaheadId = prefetch && !sampling && current && !transfer?.pending && !transfer?.failed
    && !transfer?.dismissed && (!canSearch || !hasExamples || exampleMode === 'off' || transfer)
    ? nextPhoto(visible, current.id) : null
  const engine = hasExamples && transfer?.examples?.length
    ? featureEngine(exampleMode, transfer.routing?.route) : null
  useEffect(() => {
    if (!lookaheadPid || !lookaheadId || busy) return
    return scheduleNext({
      url: api.imageUrl(lookaheadId), image: new Image(),
      idle: callback => window.requestIdleCallback ? window.requestIdleCallback(callback) : setTimeout(callback, 50),
      cancelIdle: handle => window.cancelIdleCallback ? window.cancelIdleCallback(handle) : clearTimeout(handle),
      prepare: engine && (signal => api.prepare(lookaheadPid, lookaheadId, engine, signal)),
    })
  }, [lookaheadPid, lookaheadId, engine, ontologyRevision, busy])

  const proposals = transferProposals(transfer?.results || [], anns, clock?.negatives).filter(d =>
    !hidden.has(d.class_name) && project?.ontology.some(c => c.name === d.class_name))
  const markWrong = (proposal, removeIndex) => {
    if (!clock || !isLive(clock) || clock.complete) return
    if (proposal && (!proposals.includes(proposal) || clock.negatives.length >= 32)) return
    const original = proposal && transfer.results.find(d => d.meta === proposal.meta)
    clock.negatives = original
      ? [...clock.negatives, { class_name: original.class_name, bbox: original.bbox }]
      : clock.negatives.filter((_, i) => i !== removeIndex)
    session.touch()
  }
  const acceptProposal = d => {
    if (!proposals.includes(d) || !isLive(clock)) return
    session.edit(applyProposal(d, anns))
    const remaining = transfer.results.filter(s => s.meta !== d.meta)
    setTransfer({ ...transfer, results: remaining, applied: true })
    setMsg(d.replaceKey ? '박스 종류를 변경했습니다 · Cmd+Z로 취소' : '예시 후보를 추가했습니다 · Cmd+Z로 취소')
  }

  // 프로젝트를 열 때 저장된 선택을 되살린다. 측정이 예약돼 있으면 그 조건을 따른다.
  const configure = (pid, caps, plan) => {
    setAvailable(!!caps.visual_transfer)
    setDinoAvailable(!!caps.dinov3_transfer)
    setPrefetch(plan?.prefetch ?? (localStorage.getItem(`prefetch:${pid}`) === 'true'))
    const mode = plan?.mode ?? localStorage.getItem(`examples:${pid}`)
    setExampleMode(Object.hasOwn(searchModes, mode) && (mode !== 'single' || caps.visual_transfer)
      && (!['dinov3', 'contrast'].includes(mode) || caps.dinov3_transfer)
      ? mode : 'auto')
  }

  return {
    transfer, proposals, available, dinoAvailable, prefetch, mode: exampleMode,
    configure, cancel: cancelTransfer, accept: acceptProposal, markWrong,
    changeMode: (mode) => {
      if (mode === exampleMode) return
      cancelTransfer()
      localStorage.setItem(`examples:${project.id}`, mode)
      setExampleMode(mode)
    },
    changePrefetch: (enabled) => {
      localStorage.setItem(`prefetch:${project.id}`, String(enabled))
      setPrefetch(enabled)
    },
    retry: () => searchNext(exampleMode, clock, ['feedback', 'contrast'].includes(exampleMode)),
    dismiss: () => {
      cancelTransfer()
      setTransfer({ dismissed: true, message: '이번 사진의 예시 검색을 닫았습니다.' })
    },
  }
}
