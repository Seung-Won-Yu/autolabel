import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { changes, createReview, mapAnnotations, snapshot } from './review'
import { resetEmbed } from './sam'

/**
 * 사진 한 장을 열어 고치고 승인하는 흐름.
 *
 * 저장·이동·되돌리기·승인은 모두 비동기라 서로 끼어들 수 있다. 순서를 지키는
 * 일(저장 직렬화, 늦은 응답 버리기, 연타 처리)은 전부 여기서 끝내고, 밖에는
 * 결과만 보여준다. onSwitch는 사진이 바뀌거나 검수가 끝나 화면의 후보를
 * 걷어야 할 때 불린다.
 */
export function useReviewSession({ project, images, setImages, visible, run, setMsg, onSwitch }) {
  const [current, setCurrent] = useState(null)
  const [anns, setAnns] = useState([])
  const [selectedId, setSelectedId] = useState(null)
  const [clock, setClock] = useState(null)
  // 저장 실패 상태 — 헤더에 계속 띄우고 스스로 재시도한다
  const [saveError, setSaveError] = useState(false)
  const dirty = useRef(false)
  const undoStack = useRef([])
  const clockRef = useRef(null)
  const saving = useRef(null)
  const elapsedByImage = useRef(new Map())
  const switchRef = useRef(onSwitch)
  switchRef.current = onSwitch
  // 승인/거부는 비동기라 연타하면 다음 호출이 낡은 클로저의 current를 읽어
  // 같은 이미지를 두 번 처리하고 나머지를 건너뛴다 (실측: a 5연타 → 2장만
  // 승인). 최신 값을 ref로 들고, 작업을 프라미스 체인으로 직렬화한다.
  const currentRef = useRef(null)
  const annsRef = useRef([])
  const openSeq = useRef(0) // 이미지 열기 순번 — 낡은 fetch가 새 화면을 덮지 않게
  const navigatingTo = useRef(null)
  const visibleRef = useRef([])
  const imagesRef = useRef([])
  const queue = useRef(Promise.resolve())
  visibleRef.current = visible
  imagesRef.current = images
  currentRef.current = current
  annsRef.current = anns

  const initReview = useCallback((im, mapped, saved, visit) => {
    switchRef.current()
    const previous = clockRef.current
    if (previous && !previous.complete && previous.id !== im.id) {
      const { active_ms, wait_ms, search_mode } = previous.read()
      elapsedByImage.current.set(previous.id, { active_ms, wait_ms, search_mode })
    }
    const elapsed = elapsedByImage.current.get(im.id)
    elapsedByImage.current.delete(im.id)
    const session = createReview(im.id, mapped, saved?.completed_at ? saved : { ...saved, ...elapsed })
    session.visit = visit
    visit?.enter()
    clockRef.current = session
    setClock(session)
    setSelectedId(null)
    annsRef.current = mapped
    setAnns(mapped)
    currentRef.current = im
    setCurrent(im)
    dirty.current = false
    return session
  }, [])

  const persist = useCallback(async (session, list, progress, revision) => {
    const imageId = session.id
    // id는 유지해서 보낸다 — 서버가 백그라운드로 채운 meta.vlm(유료 판정)을
    // 이 사본에 없어도 id 기준으로 보존 병합할 수 있게
    const ids = new Map(annsRef.current.map(a => [a._key, a.id]))
    const saved = await api.saveAnnotations(imageId, list.map(({ _key, ...a }) => ({
      ...a, id: ids.get(_key) ?? a.id, review_key: _key,
    })), progress)
    if (session !== clockRef.current) return
    // 새 어노테이션은 첫 저장 전까지 DB id가 없다. 서버가 돌려준 id를 화면의
    // 안정적인 _key에 연결하지 않으면 다음 자동저장에서 다시 새 행으로 취급돼,
    // 그 사이 백그라운드 VLM이 기록한 판정을 지울 수 있다.
    const byKey = new Map(list.map((a, i) => [a._key, saved.annotations?.[i]]))
    const syncIds = (source) => source.map((a) => {
      const row = byKey.get(a._key)
      if (!row) return a
      return { ...a, id: row.id, meta: annsRef.current === list ? row.meta : a.meta }
    })
    // 저장 비행 중 새 편집이 있었으면(annsRef가 이미 다른 참조) dirty를 지우지
    // 않는다 — 지우면 그 편집의 자동저장 타이머와 이탈 경고가 전부 조용히
    // 건너뛰어, "저장됨" 토스트를 보고 닫은 탭에서 마지막 편집이 사라진다
    if (session.revision === revision) {
      const synced = syncIds(list)
      annsRef.current = synced
      setAnns(synced)
      dirty.current = false
    } else {
      // 비행 중 편집 내용은 유지하되, 방금 생긴 DB id만 _key 기준으로 합친다.
      // 이 id가 있어야 다음 저장이 INSERT가 아니라 UPDATE가 된다.
      const synced = syncIds(annsRef.current)
      annsRef.current = synced
      setAnns(synced)
    }
    // 사이드바 메타(개수·최저 conf)도 즉시 맞춘다 — 박스를 지웠는데 옛 숫자가
    // 남아 있으면 검수 우선순위 판단이 틀어진다
    const confs = list.map((a) => a.confidence).filter((c) => c != null)
    const minConf = confs.length ? Math.min(...confs) : null
    setImages((imgs) => {
      const im = imgs.find((x) => x.id === imageId)
      // 값이 그대로면 배열 참조를 유지한다 — 2초 자동저장마다 목록 전체가
      // 리렌더되지 않게 (박스 이동만 한 저장이 대부분)
      if (!im || (im.ann_count === list.length && im.min_conf === minConf)) return imgs
      return imgs.map((x) => (x.id === imageId
        ? { ...x, ann_count: list.length, min_conf: minConf } : x))
    })
    setMsg('저장됨')
  }, [setImages, setMsg])

  const saveAnns = useCallback((imageId, list) => {
    const session = clockRef.current
    if (session?.id !== imageId) return Promise.reject(new Error('현재 사진이 바뀌었습니다'))
    const previous = saving.current
    if (previous?.list === list && previous.session === session) return previous.run
    const progress = session.read()
    const revision = session.revision
    const run = (previous?.run || Promise.resolve()).catch(() => {})
      .then(() => persist(session, list, progress, revision))
      .finally(() => { if (saving.current?.run === run) saving.current = null })
    saving.current = { run, list, session }
    return run
  }, [persist])

  const openImage = useCallback(async (im) => {
    // 열기 순번 — 연속 이동(화살표 연타, 이동 직후 undo)에서 먼저 시작한
    // 열기의 fetch가 늦게 도착해 나중 이미지의 어노테이션을 덮는 레이스 차단
    const seq = ++openSeq.current
    const visit = run?.open(im.id)
    let entered = false
    navigatingTo.current = im
    const cur = currentRef.current
    try {
      if (dirty.current && cur) await saveAnns(cur.id, annsRef.current)
      if (seq !== openSeq.current) return false
      const [list, saved] = await Promise.all([api.getAnnotations(im.id), api.getReview(im.id)])
      if (seq !== openSeq.current || (dirty.current && cur)) return false
      resetEmbed()
      initReview(im, mapAnnotations(list), saved, visit)
      entered = true
      return true
    } catch (e) {
      visit?.close('failed')
      setMsg(`사진 이동 실패: ${e.message}`, true)
      return false
    } finally {
      if (!entered) visit?.close('cancelled')
      if (seq === openSeq.current) navigatingTo.current = null
    }
  }, [saveAnns, initReview, setMsg, run])

  // 이미지가 처음 생기면 자동으로 연다. 프로젝트를 열 때만 열면, 임포트나
  // 업로드로 이미지를 넣은 직후 "좌측에서 이미지를 선택하세요"에 멈춰 있고
  // 썸네일 목록은 좌측 패널 아래라 화면 밖이다 — 리뷰할 게 눈앞에 없다.
  useEffect(() => {
    if (current || !images.length) return
    const first = images.find((im) => im.status === 'prelabeled')
      || images.find((im) => im.status === 'unlabeled') || images[0]
    if (project) openImage(first)
  }, [images, current, project, openImage])

  // 되돌리기 이력은 이미지별이 아니라 프로젝트 단위 액션 로그다.
  // 예전엔 이미지를 넘기면 초기화돼서, A로 빠르게 리뷰하다 오승인하면
  // 복구할 방법이 아예 없었다 (되돌릴 수 없는 유일한 파괴적 동작).
  const pushHistory = useCallback((entry) => {
    undoStack.current.push(entry)
    if (undoStack.current.length > 100) undoStack.current.shift()
  }, [])

  const setAnnsDirty = useCallback((next, draft = false) => {
    const cur = currentRef.current
    const session = clockRef.current
    if (!cur || !session) return
    pushHistory({ kind: 'anns', imageId: cur.id, before: annsRef.current,
      initial: session.initial, exemplarKey: session.exemplarKey })
    session.edit()
    if (!draft) session.visit?.edit()
    if (draft) {
      // 재검출은 모델 초안만 교체한다. 사람이 수정한 박스의 기준은 유지한다.
      const kept = new Set(next.filter(a => a.source !== 'model').map(a => a._key))
      session.initial = [...session.initial.filter(a => kept.has(a.key)),
        ...snapshot(next.filter(a => a.source === 'model'))]
    } else {
      const prior = new Map(annsRef.current.map(a => [a._key, a]))
      const last = next.find(a => a.source === 'human' && a !== prior.get(a._key))
      if (last) session.exemplarKey = last._key
    }
    dirty.current = true
    annsRef.current = next
    setAnns(next)
  }, [pushHistory])

  const undoOnce = useCallback(async () => {
    const entry = undoStack.current.pop()
    if (!entry) return setMsg('되돌릴 작업이 없습니다')
    const target = imagesRef.current.find((im) => im.id === entry.imageId)
    const label = target?.file_name ? ` (${target.file_name})` : ''

    if (entry.kind === 'status') {
      await api.setImageStatus(entry.imageId, entry.before)
      run?.undo(entry.imageId)
      setImages((imgs) => imgs.map((im) => (
        im.id === entry.imageId ? { ...im, status: entry.before } : im)))
      if (target) await openImage({ ...target, status: entry.before })
      return setMsg(`${entry.was === 'approved' ? '승인' : '거부'} 취소${label}`)
    }
    // 어노테이션 되돌리기 — 대상 이미지를 "무조건" 다시 연다. currentRef가
    // 이미 대상을 가리켜도 화살표 이동의 openImage가 비행 중이면 currentRef가
    // 낡은 값이라, 지름길로 복구한 직후 비행 중이던 fetch가 화면을 덮는다
    // (실측: DB엔 복구됐는데 화면은 다음 이미지의 빈 캔버스). openImage는
    // 순번(openSeq)을 올려 비행 중인 열기를 무효화하므로 이게 유일한 안전 경로다.
    if (!target) return setMsg('되돌릴 이미지를 찾을 수 없습니다')
    const opened = await openImage(target)
    // 그 사이 더 최신 이동이 시작됐으면 여기서 적용하면 안 된다 —
    // 엉뚱한 이미지에 이전 어노테이션이 저장된다. 되밀어 넣고 중단.
    if (!opened || currentRef.current?.id !== entry.imageId) {
      undoStack.current.push(entry)
      return setMsg('이미지 이동과 겹쳐 되돌리기를 중단했습니다 — 다시 Cmd+Z')
    }
    dirty.current = true
    clockRef.current.edit()
    clockRef.current.visit?.edit()
    clockRef.current.initial = entry.initial
    clockRef.current.exemplarKey = entry.exemplarKey
    annsRef.current = entry.before
    setAnns(entry.before)
    setSelectedId(null)
    await saveAnns(entry.imageId, entry.before)
    setMsg(`실행 취소${label}`)
  }, [openImage, saveAnns, setImages, setMsg, run])

  // 되돌리기도 승인과 같은 큐에 태운다 — 처리 중에 끼어들면 이력과 실제
  // 상태가 어긋난다
  const undo = useCallback(() => {
    queue.current = queue.current.then(undoOnce).catch(
      (e) => setMsg(`되돌리기 실패: ${e.message}`))
    return queue.current
  }, [undoOnce, setMsg])

  // ref로 최신 목록·현재 이미지를 읽는다 — 연타 중 낡은 클로저를 보지 않게
  const moveImage = useCallback((delta) => {
    const list = visibleRef.current
    const cur = navigatingTo.current || currentRef.current
    if (!cur || !list.length) return Promise.resolve()
    const i = list.findIndex((im) => im.id === cur.id)
    const next = list[i + delta] || (i === -1 ? list[0] : null)
    return next ? openImage(next) : Promise.resolve()
  }, [openImage])

  // 자동 저장 — 수정 후 2초 조용하면 저장 (S 강제도 여전히 가능).
  // 실패를 반드시 알린다. 예전엔 catch가 없어 서버가 죽으면 콘솔에
  // "Failed to fetch"만 남고 화면은 조용했다 — 계속 작업하다 전부 잃는다.
  useEffect(() => {
    if (!dirty.current || !current) return
    const t = setTimeout(async () => {
      if (!dirty.current) return
      try {
        await saveAnns(current.id, anns)
        setSaveError(false)
      } catch (e) {
        setSaveError(true)
        // dirty는 유지 — 다음 편집이나 재시도에서 다시 저장을 시도한다
        setMsg(`저장 실패: ${e.message} · 서버 연결을 확인하세요 (5초마다 재시도)`, true)
      }
    }, 2000)
    return () => clearTimeout(t)
  }, [anns, current, saveAnns, setMsg])

  // 저장이 실패한 동안은 스스로 재시도한다 — 사용자가 다시 편집하지 않아도
  // 서버가 돌아오면 저절로 복구되어야 한다
  useEffect(() => {
    if (!saveError) return
    const t = setInterval(async () => {
      const cur = currentRef.current
      if (!dirty.current || !cur) return setSaveError(false)
      try {
        await saveAnns(cur.id, annsRef.current)
        setSaveError(false)
        setMsg('저장 복구됨')
      } catch { /* 다음 주기에 다시 */ }
    }, 5000)
    return () => clearInterval(t)
  }, [saveError, saveAnns, setMsg])

  // 저장 안 된 변경이 있으면 이탈을 막는다
  useEffect(() => {
    const h = (e) => {
      if (!dirty.current) return
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', h)
    return () => window.removeEventListener('beforeunload', h)
  }, [])

  // 연타해도 한 건도 잃지 않게 프라미스 체인으로 직렬화한다.
  // 예전엔 각 호출이 낡은 클로저의 current를 읽어 같은 이미지를 두 번
  // 처리하고 나머지를 건너뛰었다 (실측: a 5연타 → 2장만 승인).
  const setStatus = useCallback((status) => {
    queue.current = queue.current.then(async () => {
      const cur = currentRef.current
      if (!cur) return
      const session = clockRef.current
      const progress = session.read()
      const previous = imagesRef.current.find(im => im.id === cur.id)?.status ?? cur.status
      const done = session.visit?.save(status, changes(session.initial, annsRef.current))
      try {
        if (dirty.current) await saveAnns(cur.id, annsRef.current)
        if (session !== clockRef.current || dirty.current) {
          done?.('cancelled')
          return setMsg('편집 또는 이동 중입니다. 다시 승인해 주세요.')
        }
        await api.setImageStatus(cur.id, status, progress)
        done?.(session === clockRef.current && !dirty.current ? 'saved' : 'superseded')
      } catch (e) {
        done?.('failed')
        throw e
      }
      // 되돌릴 수 있게 이전 상태를 남긴다 — 오승인 복구의 유일한 경로
      pushHistory({ kind: 'status', imageId: cur.id, before: previous, was: status })
      setImages((imgs) => imgs.map((im) => (im.id === cur.id ? { ...im, status, review_source: 'manual' } : im)))
      if (session !== clockRef.current || dirty.current) return
      session.complete = true
      switchRef.current()
      setCurrent({ ...cur, status })
      setMsg(`${status === 'approved' ? '승인' : '거부'} → 다음 이미지 · Cmd+Z로 취소`)
      await moveImage(1)
      // 리스트 끝이면 앞쪽에 남은 리뷰 대기로 순환한다 — 여기서 멈추면 A 연타
      // 흐름이 죽는다 (실측: 15/15에서 승인 후 A 13연타 전부 무시)
      if (currentRef.current?.id === cur.id) {
        const pending = visibleRef.current.find(
          (im) => im.id !== cur.id && (im.status === 'prelabeled' || im.status === 'unlabeled'))
        if (pending) await openImage(pending)
      }
    }).catch((e) => setMsg(`상태 변경 실패: ${e.message}`))
    return queue.current
  }, [saveAnns, moveImage, openImage, setImages, setMsg, pushHistory])

  // 배치가 끝난 뒤처럼 서버의 라벨이 바뀌었을 때 다시 읽는다. 편집 중이면
  // 미저장 편집을 덮지 않는다. restart는 검수 기록까지 새 초안에서 시작한다.
  const reload = async ({ restart = false } = {}) => {
    const cur = currentRef.current
    if (!cur || dirty.current) return
    const [list, saved] = await Promise.all([
      api.getAnnotations(cur.id), restart ? api.getReview(cur.id) : null])
    if (currentRef.current?.id !== cur.id || dirty.current) return
    const mapped = mapAnnotations(list)
    if (restart) return initReview(cur, mapped, saved)
    annsRef.current = mapped
    setAnns(mapped)
  }

  // 박스는 그대로인데 검수 기록(오답 표시)만 바뀐 경우에도 저장 대상으로 만든다.
  const touch = () => {
    clock.edit()
    clock.visit?.edit()
    dirty.current = true
    annsRef.current = [...annsRef.current]
    setAnns(annsRef.current)
  }

  const saveNow = () => {
    if (current && dirty.current) saveAnns(current.id, anns).catch(() => setSaveError(true))
  }

  const close = () => { setCurrent(null); setAnns([]) }

  const reset = () => {
    undoStack.current = []
    elapsedByImage.current.clear()
    close()
  }

  // 프로젝트를 나가기 전 마지막 편집을 저장한다. 남은 편집이 있으면 false.
  const leave = async () => {
    if (dirty.current && current) {
      try { await saveAnns(current.id, annsRef.current) }
      catch (e) { setMsg(`저장 실패: ${e.message}`, true); return false }
      if (dirty.current) return false
    }
    ++openSeq.current
    navigatingTo.current = null
    return true
  }
  const end = () => {
    clockRef.current = null
    setClock(null)
    setCurrent(null)
  }

  // 추론처럼 오래 걸린 일의 응답을 지금 사진에 써도 되는지 확인한다.
  const isLive = useCallback((started) => started === clockRef.current, [])

  return {
    current, anns, clock, selectedId, saveError,
    select: setSelectedId, open: openImage, edit: setAnnsDirty, touch, undo,
    move: moveImage, decide: setStatus, save: saveNow, reload, close, reset, leave, end,
    isLive, latest: () => annsRef.current,
  }
}
