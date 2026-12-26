import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { LinkImport, UploadBox, VideoUpload } from './AddImages'
import { AnnPanel } from './AnnPanel'
import Canvas from './Canvas'
import FoundationProfile from './FoundationProfile'
import { HelpOverlay } from './HelpOverlay'
import { ImageList } from './ImageList'
import { NextStep } from './NextStep'
import { OntologyEditor } from './OntologyEditor'
import { ProjectPicker } from './ProjectPicker'
import { PromptLab } from './PromptLab'
import ReviewBar from './ReviewBar'
import { TimingBar, TimingSetup } from './ReviewTiming'
import { SamplingPanel } from './SamplingPanel'
import { TrainPanel } from './TrainPanel'
import { VlmJudge } from './VlmJudge'
import { api, classColor } from './api'
import { mergeAutolabelDrafts } from './autolabel'
import { jobEndMessage, qaSummary, useJob } from './jobs'
import { featureEngine, nextPhoto, scheduleNext } from './lookahead'
import { modelQuality } from './modelQuality'
import { applyProposal, changes, createReview, mapAnnotations, searchModes, snapshot, transferProposals } from './review'
import { resetEmbed } from './sam'
import { createTiming, lastTiming, rememberTiming } from './timing'

export default function App() {
  const [projects, setProjects] = useState([])
  const [project, setProject] = useState(null)
  const [images, setImages] = useState([])
  const [current, setCurrent] = useState(null)
  const [anns, setAnns] = useState([])
  const [selectedId, setSelectedId] = useState(null)
  const [hoverId, setHoverId] = useState(null) // 패널 행 ↔ 캔버스 박스 상호 하이라이트
  const [activeClass, setActiveClass] = useState('')
  const [toast, setToast] = useState(null)
  const [tool, setTool] = useState('box')
  const [trainInfo, setTrainInfo] = useState({ job: { status: 'idle' }, active_model: null })
  const [modelRevision, setModelRevision] = useState(0)
  const [ontologyRevision, setOntologyRevision] = useState(0)
  // 비교 표본은 서버에 저장된 검색 조건에 의존한다. 타이핑 중에는 재조회하지 않는다.
  const saveOntology = useCallback(async (pid, ontology) => {
    await api.saveOntology(pid, ontology)
    setOntologyRevision(n => n + 1)
  }, [])
  const [showHelp, setShowHelp] = useState(false)
  const [filter, setFilter] = useState('all')
  const [sortMode, setSortMode] = useState('none')
  const [lastQa, setLastQa] = useState(null)
  const [suggest, setSuggest] = useState([]) // 현재 이미지의 누락 라벨 제안
  const [clock, setClock] = useState(null)
  const clockRef = useRef(null)
  const [measurement, setMeasurement] = useState(null)
  const [run, setRun] = useState(null)
  const [report, setReport] = useState(lastTiming)
  const [measurementDone, setMeasurementDone] = useState(false)
  const finishTiming = useCallback(reason => {
    const result = rememberTiming(run, reason)
    if (result) {
      setReport(result)
      setMeasurementDone(true)
    }
    setRun(null)
  }, [run])
  useEffect(() => {
    if (!run) return
    const leave = () => finishTiming('page_left')
    window.addEventListener('pagehide', leave)
    return () => window.removeEventListener('pagehide', leave)
  }, [run, finishTiming])
  const [transfer, setTransfer] = useState(null)
  const [available, setAvailable] = useState(false)
  const [dinoAvailable, setDinoAvailable] = useState(false)
  const [sam3Available, setSam3Available] = useState(false)
  const [sam3Only, setSam3Only] = useState(false)
  const [exampleMode, setExampleMode] = useState('auto')
  const [prefetch, setPrefetch] = useState(false)
  const searchRef = useRef(null)
  const saving = useRef(null)
  const elapsedByImage = useRef(new Map())
  const cancelTransfer = useCallback(() => {
    searchRef.current?.abort()
    searchRef.current = null
    setTransfer(null)
  }, [])
  const initReview = useCallback((im, mapped, saved, visit) => {
    cancelTransfer()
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
    setSuggest([])
    setSelectedId(null)
    annsRef.current = mapped
    setAnns(mapped)
    currentRef.current = im
    setCurrent(im)
    dirty.current = false
    return session
  }, [cancelTransfer])
  const [sampling, setSampling] = useState(null) // 진행 중인 통계 검수 계획
  // 전용 모델 후보를 낮은 임계값+TTA로 더 많이 뽑는다. 자동 승인 기준과는
  // 분리된 검수용 초안 모드라 기본은 빠른 balanced를 유지한다.
  const [recallMode, setRecallMode] = useState(false)
  // 설정·도구는 라벨링을 시작하면 접는다 — 매번 쓰는 건 이미지 목록이다
  const [setupOpen, setSetupOpen] = useState(true)
  // 캔버스에서 숨긴 클래스 — 밀집 장면에서 한 종류만 보며 고칠 수 있게
  const [hidden, setHidden] = useState(new Set())
  // 저장 실패 상태 — 헤더에 계속 띄우고 스스로 재시도한다
  const [saveError, setSaveError] = useState(false)
  const dirty = useRef(false)
  const undoStack = useRef([])
  // 캔버스 크기는 컨테이너를 실측한다. 예전엔 window.innerWidth에서 상수를 뺀
  // 값이라 실제 여백과 어긋났고(가로는 남고 세로는 넘침), 창 크기를 바꿔도
  // 갱신되지 않았다.
  const canvasHost = useRef(null)
  const [canvasSize, setCanvasSize] = useState({ w: 900, h: 640 })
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

  // 화면에 보이는 목록(필터·정렬 적용) — 이동(←→)도 이 순서를 따른다
  // 필터 술어 맵 — 필터가 늘 때 삼항 체인이 깊어지지 않게
  const FILTER_PRED = {
    all: () => true,
    flagged: (im) => (im.vlm_flags ?? 0) > 0,
  }
  let visible
  if (sampling) {
    // 통계 검수 중에는 뽑힌 표본만, 계획의 순서 그대로 보여준다. 전체
    // 리뷰대기 목록을 그대로 두면 사용자는 표본이 아닌 이미지를 검사하고도
    // 불량 수에 포함하게 되어 검수 통계 자체가 무효가 된다.
    const byId = new Map(images.map((im) => [im.id, im]))
    visible = (sampling.sample_image_ids || []).map((id) => byId.get(id)).filter(Boolean)
  } else {
    visible = images.filter(FILTER_PRED[filter] ?? ((im) => im.status === filter))
    if (sortMode === 'conf') visible = [...visible].sort((a, b) => (a.min_conf ?? 2) - (b.min_conf ?? 2))
    else if (sortMode === 'qa') visible = [...visible].sort((a, b) => (b.qa_score ?? -1) - (a.qa_score ?? -1))
  }
  visibleRef.current = visible
  imagesRef.current = images
  currentRef.current = current
  annsRef.current = anns

  // 읽고 판단해야 하는 안내(배치 진단·심판 결과)는 3초 만에 사라지면 안 된다.
  // sticky는 사용자가 닫을 때까지 남는다.
  const setMsg = useCallback((text, sticky = false) => {
    setToast(text ? { text, sticky } : null)
  }, [])

  // 배치 오토라벨 잡 — 폴링·재진입 복원은 useJob이, 종료 처리만 여기서.
  // 완료가 아닌 종료를 완료로 말하지 않는다. 예전엔 서버 재시작으로 잡 기록이
  // 사라지면 "완료: undefined/undefined장"을 띄웠다 — 절반만 라벨된 데이터를
  // 두고 사용자는 끝난 줄 안다.
  const [job, setJob] = useJob(
    project?.id,
    () => (project ? api.autolabelStatus(project.id) : Promise.resolve({ status: 'idle' })),
    async (s) => {
      setImages(await api.listImages(project.id))
      // 배치가 도는 동안 사용자는 이미지를 옮겨 다닌다 — 완료 시점의 현재
      // 이미지(ref)를 쓰고, 편집 중(dirty)이면 미저장 편집을 덮지 않는다.
      const cur = currentRef.current
      if (cur && !dirty.current) {
        const [list, saved] = await Promise.all([api.getAnnotations(cur.id), api.getReview(cur.id)])
        if (currentRef.current?.id === cur.id && !dirty.current) {
          initReview(cur, mapAnnotations(list), saved)
        }
      }
      const bad = s.status !== 'completed'
      const text = s.status === 'completed'
        ? (s.advice || `배치 오토라벨 완료: ${s.done}/${s.total}장`)
        : jobEndMessage(s, '배치', '배치 완료')
      // 읽고 판단해야 하는 안내는 사라지지 않게 둔다
      setMsg(text, bad || (s.verdict && s.verdict !== 'good'))
    }, 1500, true)

  // QA 심판 잡 — 결과 본문(result)은 완료 상태에 붙어 온다
  const [qaJob, setQaJob] = useJob(
    project?.id,
    () => (project ? api.qaStatus(project.id) : Promise.resolve({ status: 'idle' })),
    async (s) => {
      setImages(await api.listImages(project.id))
      if (s.result) { setLastQa(s.result); setMsg(qaSummary(s.result), true) }
      else setMsg(`심판 실패: ${s.error || '진행 상황을 잃었습니다 (서버 재시작?) — 다시 실행하세요'}`, true)
    }, 2000)

  useEffect(() => {
    if (!toast || toast.sticky) return
    const t = setTimeout(() => setToast(null), 3000)
    return () => clearTimeout(t)
  }, [toast])

  useEffect(() => {
    if (!project) return
    let cancelled = false
    let timer
    const poll = async () => {
      try {
        const next = await api.trainStatus(project.id)
        if (cancelled) return
        setTrainInfo(next)
        // epoch/ETA는 실제 상태라 실행 중에는 촘촘히, 대기 중에는 조용히 갱신한다.
        timer = setTimeout(poll, next.job?.status === 'running' ? 1000 : 5000)
      } catch {
        if (!cancelled) timer = setTimeout(poll, 5000)
      }
    }
    poll()
    return () => { cancelled = true; clearTimeout(timer) }
  }, [project?.id]) // eslint-disable-line

  // 프로젝트별 추론 정책이므로 다른 프로젝트로 넘어가면 안전한 기본값으로.
  useEffect(() => setRecallMode(false), [project?.id])

  const refreshProjects = () => api.listProjects().then(setProjects)
  useEffect(() => { refreshProjects() }, [])

  const openProject = async (p) => {
    const [full, imgs, caps] = await Promise.all([
      api.getProject(p.id), api.listImages(p.id), api.capabilities().catch(() => ({})),
    ])
    setAvailable(!!caps.visual_transfer)
    setDinoAvailable(!!caps.dinov3_transfer)
    setSam3Available(!!caps.sam3)
    setSam3Only(!!caps.sam3 && localStorage.getItem(`sam3-only:${p.id}`) === 'true')
    if (['dinov3', 'contrast'].includes(measurement?.mode) && !caps.dinov3_transfer) {
      window.alert('DINOv3를 사용할 수 없습니다. 다른 측정 검색 방식을 선택하세요.')
      return
    }
    setRun(measurement ? createTiming(measurement) : null)
    setPrefetch(measurement?.prefetch ?? (localStorage.getItem(`prefetch:${p.id}`) === 'true'))
    setMeasurementDone(false)
    setMeasurement(null)
    const mode = measurement?.mode ?? localStorage.getItem(`examples:${p.id}`)
    setExampleMode(Object.hasOwn(searchModes, mode) && (mode !== 'single' || caps.visual_transfer)
      && (!['dinov3', 'contrast'].includes(mode) || caps.dinov3_transfer)
      ? mode : 'auto')
    setFilter('all')
    setSampling(null)
    setHidden(new Set())
    undoStack.current = []
    elapsedByImage.current.clear()
    setProject(full)
    setActiveClass(full.ontology[0]?.name || '')
    setImages(imgs)
    setCurrent(null); setAnns([])
    // 빈 프로젝트는 설정부터 해야 하고, 이미 이미지가 있으면 바로 라벨링이다
    setSetupOpen(imgs.length === 0)
    // 도는 중인 배치·심판 잡 복원은 useJob 훅이 project.id 변화를 보고 처리한다
    // 첫 사진도 업로드 직후와 같은 경로로 열어 검수 기록을 함께 복원한다.
  }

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
  }, [setMsg])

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

  // 캔버스 컨테이너 크기 추적 — 창 조절·패널 접기에도 캔버스가 따라간다
  useLayoutEffect(() => {
    const el = canvasHost.current
    if (!el) return
    // 첫 프레임에도 실제 호스트 크기를 쓴다. ResizeObserver의 첫 통지는 그보다 늦을 수 있다.
    const measure = () => {
      const w = el.clientWidth, h = el.clientHeight
      if (w && h) setCanvasSize(old => old.w === w && old.h === h ? old : { w, h })
    }
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [current?.id])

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
  }, [openImage, saveAnns, setMsg, run])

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
      if (!controller.signal.aborted && session === clockRef.current) {
        if (!r.images) return setTransfer({ task, message: '직접 그리거나 고친 박스를 승인하면 다음 사진부터 참고합니다.' })
        session.recordMode(mode)
        setTransfer({ task, hit: r.prefetch_hit, loads: r.model_load_ms, examples: r.examples, results: r.detections, missing: r.missing, routing: r.routing,
          elapsed: Math.round(performance.now() - started),
          message: r.examples.length ? null : '맞는 예시가 없습니다. 모양·해상도와 검색 방식을 확인하세요.' })
      }
    } catch (e) {
      if (!controller.signal.aborted && session === clockRef.current)
        setTransfer({ task, message: e.message, failed: true })
    }
  }, [cancelTransfer])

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
    if (!lookaheadPid || !lookaheadId || job?.status === 'running') return
    return scheduleNext({
      url: api.imageUrl(lookaheadId), image: new Image(),
      idle: callback => window.requestIdleCallback ? window.requestIdleCallback(callback) : setTimeout(callback, 50),
      cancelIdle: handle => window.cancelIdleCallback ? window.cancelIdleCallback(handle) : clearTimeout(handle),
      prepare: engine && (signal => api.prepare(lookaheadPid, lookaheadId, engine, signal)),
    })
  }, [lookaheadPid, lookaheadId, engine, ontologyRevision, job?.status])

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
      cancelTransfer()
      setSuggest([])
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
  }, [saveAnns, moveImage, openImage, setMsg, pushHistory, cancelTransfer])

  // 전역 핫키
  useEffect(() => {
    const h = (e) => {
      // SELECT도 제외한다 — 클래스 드롭다운을 열고 화살표로 고르는 중이면
      // 그 입력이지 박스 미세조정이 아니다
      if (e.target.closest?.('dialog') || ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return
      if ((e.metaKey || e.ctrlKey) && (e.key === 'z' || e.key === 'Z')) { e.preventDefault(); undo(); return }
      if (e.key === 'Escape') {
        if (showHelp) setShowHelp(false)
        else if (selectedId) setSelectedId(null)  // 선택 해제 = 화살표를 이미지 이동으로 되돌림
        return
      }
      // 박스를 선택한 상태의 화살표는 박스 미세조정이다 (Shift로 10px).
      // 마우스로는 1px을 맞출 수 없어 박스가 늘 어긋난다.
      const NUDGE = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }
      if (selectedId && NUDGE[e.key]) {
        e.preventDefault()
        const [dx, dy] = NUDGE[e.key]
        const step = e.shiftKey ? 10 : 1
        setAnnsDirty(anns.map((a) => (a._key === selectedId
          ? { ...a, bbox: [a.bbox[0] + dx * step, a.bbox[1] + dy * step, a.bbox[2], a.bbox[3]],
            source: 'human' }
          : a)))
        return
      }
      if (e.key === 'ArrowRight') moveImage(1)
      else if (e.key === 'ArrowLeft') moveImage(-1)
      else if ((e.key === 'a' || e.key === 'A') && !sampling) setStatus('approved')
      else if ((e.key === 'x' || e.key === 'X') && !sampling) setStatus('rejected')
      else if (e.key === 'Delete' || e.key === 'Backspace') {
        if (selectedId) { setAnnsDirty(anns.filter((a) => a._key !== selectedId)); setSelectedId(null) }
      } else if ((e.key === 's' || e.key === 'S') && current) {
        if (dirty.current) saveAnns(current.id, anns).catch(() => setSaveError(true))
      }
      else if (e.key === 'b' || e.key === 'B') setTool('box')
      else if (e.key === 'm' || e.key === 'M') setTool('sam')
      else if (e.key === 'e' || e.key === 'E') setTool('ex')
      else if (e.key === '?') setShowHelp((v) => !v)
      else if (/^[1-9]$/.test(e.key)) {
        const cls = project?.ontology[+e.key - 1]?.name
        if (!cls) return
        setActiveClass(cls)
        if (selectedId) {
          setAnnsDirty(anns.map((a) =>
            a._key === selectedId ? { ...a, class_name: cls, source: 'human' } : a))
        }
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  })

  // 드래그앤드롭 업로드 — 창 어디에 놓아도 됨
  useEffect(() => {
    if (!project) return
    const over = (e) => e.preventDefault()
    const drop = async (e) => {
      e.preventDefault()
      const files = [...e.dataTransfer.files].filter((f) => f.type.startsWith('image/'))
      if (!files.length) return
      setMsg(`${files.length}장 업로드 중…`)
      const r = await api.uploadImages(project.id, files)
      setImages(await api.listImages(project.id))
      // 요청 개수가 아니라 서버가 실제 저장한 개수로 말한다 — 손상 파일이
      // 섞이면 서버는 건너뛰고 200을 주므로 응답을 봐야 거짓 보고가 안 된다
      if (r.failed?.length) {
        setMsg(`${r.saved.length}/${files.length}장 업로드 — 실패: ${r.failed.join(', ')}`, true)
      } else setMsg(`${r.saved.length}장 업로드 완료`)
    }
    window.addEventListener('dragover', over)
    window.addEventListener('drop', drop)
    return () => { window.removeEventListener('dragover', over); window.removeEventListener('drop', drop) }
  }, [project?.id, setMsg]) // eslint-disable-line

  if (!project) {
    return (
      <div className="page">
        <h2>오토라벨</h2>
        <p className="hint">프로젝트를 선택하거나 새로 만드세요. 흐름: 클래스 정의 → 이미지 업로드 → 오토라벨 → 리뷰 → (자동) 전용 모델 학습</p>
        <TimingSetup value={measurement} onChange={setMeasurement} report={report} />
        <ProjectPicker projects={projects} onOpen={openProject} onDeleted={refreshProjects} />
      </div>
    )
  }

  const approved = images.filter((im) => im.status === 'approved').length
  const draftOptions = sam3Only ? { engine: 'sam3' }
    : { profile: trainInfo.active_model && recallMode ? 'recall' : 'balanced' }
  const activeQuality = trainInfo.active_model ? modelQuality(trainInfo.active_model) : null
  const proposals = transferProposals(transfer?.results || [], anns, clock?.negatives).filter(d =>
    !hidden.has(d.class_name) && project.ontology.some(c => c.name === d.class_name))
  const markWrong = (proposal, removeIndex) => {
    if (!clock || clock !== clockRef.current || clock.complete) return
    if (proposal && (!proposals.includes(proposal) || clock.negatives.length >= 32)) return
    const original = proposal && transfer.results.find(d => d.meta === proposal.meta)
    clock.negatives = original
      ? [...clock.negatives, { class_name: original.class_name, bbox: original.bbox }]
      : clock.negatives.filter((_, i) => i !== removeIndex)
    clock.edit()
    clock.visit?.edit()
    dirty.current = true
    annsRef.current = [...annsRef.current]
    setAnns(annsRef.current)
  }
  const acceptProposal = d => {
    if (!proposals.includes(d) || clock !== clockRef.current) return
    setAnnsDirty(applyProposal(d, anns))
    const remaining = transfer.results.filter(s => s.meta !== d.meta)
    setTransfer({ ...transfer, results: remaining, applied: true })
    setMsg(d.replaceKey ? '박스 종류를 변경했습니다 · Cmd+Z로 취소' : '예시 후보를 추가했습니다 · Cmd+Z로 취소')
  }

  return (
    <div className="app">
      <header className="header">
        <button onClick={async () => {
          if (dirty.current && current) {
            try { await saveAnns(current.id, annsRef.current) }
            catch (e) { return setMsg(`저장 실패: ${e.message}`, true) }
            if (dirty.current) return
          }
          ++openSeq.current
          finishTiming('project_left')
          navigatingTo.current = null
          cancelTransfer()
          clockRef.current = null
          setClock(null)
          setCurrent(null)
          setImages([])
          setProject(null)
          refreshProjects()
        }}>← 프로젝트</button>
        <b>{project.name}</b>
        <div className="progress" title={`승인 ${approved} / 전체 ${images.length}`}>
          <div className="progress-fill" style={{ width: images.length ? `${(approved / images.length) * 100}%` : 0 }} />
          <span>{approved}/{images.length} 승인</span>
        </div>
        <span className="spacer" />
        {saveError && (
          <span className="chip danger" role="alert" title="서버에 저장하지 못했습니다. 5초마다 재시도합니다 — 창을 닫으면 변경이 사라집니다">
            ⚠ 저장 안 됨 — 재시도 중
          </span>
        )}
        {trainInfo.active_model && (
          <span className={`chip model-${activeQuality.tone}`}
            title={trainInfo.active_model.meta?.quality_reason || activeQuality.label}>
            {activeQuality.label} · mAP50 {trainInfo.active_model.map50?.toFixed(2) ?? '—'}
          </span>
        )}
        <button onClick={() => setShowHelp(true)}>단축키 (?)</button>
      </header>
      {(run || (measurementDone && report)) &&
        <TimingBar run={run} finish={() => finishTiming('finished')} report={report}
          hide={() => setMeasurementDone(false)} />}

      <div className="layout">
        <aside className="sidebar">
          <NextStep
            project={project} images={images} trainInfo={trainInfo} job={job} sam3Only={sam3Only}
            onAutolabel={async () => {
              if (!project.ontology.length) return setMsg('클래스를 먼저 정의하세요')
              try {
                const j = await api.autolabelBatch(project.id, { masks: false, ...draftOptions })
                setJob(j)
                // 대상 0장이면 폴링이 돌지 않아 안내가 사라진다 — 즉시 알린다
                if (j.status !== 'running') setMsg(j.advice || '실행할 이미지가 없습니다')
              } catch (e) { setMsg(`배치 시작 실패: ${e.message}`) }
            }}
          />
          <FoundationProfile key={project.id} projectId={project.id} approved={approved}
            ontologyRevision={ontologyRevision} jobStatus={job?.status} hasStudent={!!trainInfo.active_model} />
          {sampling && (
            <SamplingPanel plan={sampling} current={current} sampleImages={visible}
              onOpen={openImage} onClose={() => setSampling(null)}
              onSubmit={async (defects) => {
                try {
                  const r = await api.acceptanceResult(project.id, {
                    sample_size: sampling.sample_size, defects,
                    max_defects: sampling.max_defects,
                    target_error_rate: sampling.target_error_rate,
                    confidence: sampling.confidence,
                    status: sampling.status,
                    lot_token: sampling.lot_token,
                  })
                  setImages(await api.listImages(project.id))
                  setSampling(null)
                  setFilter(r.accepted ? 'approved' : 'prelabeled')
                  setMsg(r.message + (r.approved_images ? ` · ${r.approved_images}장 승인됨` : ''), !r.accepted)
                } catch (e) {
                  setMsg(`배치 판정 실패: ${e.message} · 배치가 바뀌었다면 취소 후 새 계획을 만드세요`, true)
                }
              }} />
          )}

          <TrainPanel trainInfo={trainInfo} approved={approved} pid={project.id} onMsg={setMsg}
            modelRefreshKey={modelRevision}
            onModelChange={async () => {
              setTrainInfo(await api.trainStatus(project.id))
              setModelRevision((revision) => revision + 1)
            }}
            onTrigger={async () => {
              setTrainInfo({ ...trainInfo, job: await api.triggerTrain(project.id) })
            }} />

          {/* 설정·도구는 접힌다. 예전엔 이게 전부 펼쳐진 채 이미지 목록 위에
              쌓여 있어서 좌측 패널이 10화면 높이가 됐고, 정작 라벨링에 매번
              쓰는 이미지 목록은 화면 밖에서 시작했다. */}
          <button className="setup-toggle" aria-expanded={setupOpen} aria-controls="setup-tools"
            onClick={() => setSetupOpen(!setupOpen)}>
            <span>{setupOpen ? '▾' : '▸'} 설정 · 도구</span>
            <small>클래스 · 업로드 · 오토라벨 · 익스포트</small>
          </button>
          {setupOpen && (
            <div className="setup-body" id="setup-tools">
          <OntologyEditor project={project} setProject={setProject} saveOntology={saveOntology} />
          <UploadBox project={project} onMsg={setMsg}
            onUploaded={async () => setImages(await api.listImages(project.id))} />
          <VideoUpload project={project} onMsg={setMsg}
            onDone={async () => setImages(await api.listImages(project.id))} />
          <LinkImport project={project} onMsg={setMsg}
            onDone={async () => setImages(await api.listImages(project.id))} />
          <PromptLab project={project} setProject={setProject} saveOntology={saveOntology} onMsg={setMsg}
            hasImages={images.length > 0} />
          <VlmJudge project={project} setProject={setProject} onMsg={setMsg}
            onDone={async () => {
              setImages(await api.listImages(project.id))
              // 판정 결과(meta.vlm)를 현재 이미지 패널에 반영 — 편집 중이면 건드리지 않는다
              const cur = currentRef.current
              if (cur && !dirty.current) {
                const list = await api.getAnnotations(cur.id)
                if (currentRef.current?.id === cur.id && !dirty.current) {
                  const mapped = mapAnnotations(list)
                  annsRef.current = mapped
                  setAnns(mapped)
                }
              }
            }} />
          <div className="card">
            <div className="panel-title">일괄 작업</div>
            <div className="row">
              <button className="primary" disabled={job?.status === 'running'}
                title="전 이미지에 모델이 라벨 초안을 생성합니다 (덮어쓰지 않고 모델 라벨만 갱신)"
                onClick={async () => {
                  if (!project.ontology.length) return setMsg('클래스를 먼저 정의하세요')
                  try {
                    const j = await api.autolabelBatch(project.id, { masks: false, ...draftOptions })
                    setJob(j)
                    if (j.status !== 'running') setMsg(j.advice || '실행할 이미지가 없습니다')
                  } catch (e) { setMsg(`배치 시작 실패: ${e.message}`) }
                }}>
                {job?.status === 'running' ? `오토라벨 ${job.done ?? 0}/${job.total}` : '▶ 전체 오토라벨'}
              </button>
              <button title="전용 모델과 저장된 라벨을 대조해 의심 라벨을 찾고, 클래스별 권장 임계값을 계산합니다 (전용 모델 필요). 이미지가 많으면 백그라운드로 실행됩니다."
                disabled={qaJob?.status === 'running'}
                onClick={async () => {
                  const big = images.length > 200
                  setMsg(big ? '라벨 심판 시작 (백그라운드)…' : 'QA 분석 중…')
                  const r = await api.runQa(project.id, big)
                  if (r.error) return setMsg(r.error)
                  if (big) return setQaJob(r)
                  setImages(await api.listImages(project.id))
                  setLastQa(r)
                  setMsg(qaSummary(r), true)
                }}>
                {qaJob?.status === 'running' ? `심판 중 ${qaJob.done}/${qaJob.total}` : 'QA 분석'}
              </button>
            </div>
            {sam3Available && (
              <label className="row" title="Grounding DINO 교차 검출과 전용 모델을 쓰지 않습니다. 이 브라우저에서 프로젝트별로 기억합니다.">
                <input type="checkbox" checked={sam3Only} onChange={(e) => {
                  localStorage.setItem(`sam3-only:${project.id}`, String(e.target.checked))
                  setSam3Only(e.target.checked)
                }} />초안은 SAM 3만 사용
              </label>
            )}
            {lastQa?.recommended_thresholds && Object.values(lastQa.recommended_thresholds).some((v) => v.tau != null) && (
              <div className="row">
                <button className="ok" title="정밀도 95% 기준으로 계산된 클래스별 임계값을 온톨로지에 반영합니다"
                  onClick={async () => {
                    const next = project.ontology.map((c) => {
                      const t = lastQa.recommended_thresholds[c.name]
                      return t?.tau != null ? {
                        ...c,
                        threshold: t.tau,
                        approval_threshold: t.tau,
                        approval_precision: t.precision,
                        approval_support: t.support,
                        approval_source: 'qa_val',
                        approval_model_id: lastQa.model_id,
                      } : c
                    })
                    await saveOntology(project.id, next)
                    setProject({ ...project, ontology: next })
                    setMsg('QA 검증 임계값 적용됨 — 다음 오토라벨과 검증 모델 자동 승인에 반영')
                  }}>✓ QA 임계값 적용</button>
              </div>
            )}
            <div className="row">
              <button className="ok" title="홀드아웃 검증 모델이 예측하고 QA에서 클래스별 정밀도 95%를 확인한 초안만 승인합니다"
                onClick={async () => {
                  const dry = await api.autoApprove(project.id, { min_conf: 0.7, dry_run: true })
                  if (!dry.approved) return setMsg(
                    dry.blocked_reason || `자동 승인 대상 없음 (대기 ${dry.pending}장)`, true)
                  if (!confirm(
                    `리뷰 대기 ${dry.pending}장 중 검증 조건을 통과한 ${dry.approved}장을 승인할까요?\n` +
                    `(저신뢰 ${dry.skipped_low_confidence}장 · 미검증 ${dry.skipped_unsafe_model}장 · 미캘리브레이션 ${dry.skipped_uncalibrated}장은 남깁니다)`
                  )) return
                  const r = await api.autoApprove(project.id, { min_conf: 0.7 })
                  setImages(await api.listImages(project.id))
                  setMsg(`${r.approved}장 검증 자동 승인 (커버리지 ${(r.coverage * 100).toFixed(0)}%) — 나머지만 직접 리뷰하세요`)
                }}>⚡ 검증 모델 자동 승인</button>
              <button title="전수 검사 대신 통계적으로 필요한 만큼만 검사해 배치를 승인합니다"
                onClick={async () => {
                  const p = await api.acceptancePlan(project.id)
                  if (!p.sample_size) return setMsg('리뷰 대기 이미지 없음')
                  setSampling(p)
                  const first = images.find((im) => im.id === p.sample_image_ids?.[0])
                  if (first) await openImage(first)
                  setMsg(`검수 계획: ${p.lot_size}장 중 ${p.sample_size}장만 검사 ` +
                    `(불량 ${p.max_defects}개까지 허용, 검수 ${(p.saving * 100).toFixed(0)}% 절감). ` +
                    `표본만 표시했습니다. 각 장을 정상/오류로 판정하세요`)
                }}>📊 배치 검수</button>
              <button title="모델이 헷갈리는 이미지를 먼저 보여줍니다 (라벨 예산 최적화)"
                onClick={async () => {
                  const r = await api.nextToLabel(project.id, 1)
                  if (!r.recommended.length) return setMsg('추천할 이미지 없음')
                  const top = r.recommended[0]
                  const im = images.find((x) => x.id === top.image_id)
                  if (im) { openImage(im); setMsg(`추천: ${top.file_name} (라벨 가치 ${top.score})`) }
                }}>🎯 다음 라벨 추천</button>
            </div>
            <div className="hint">내보내기 (zip — 바로 학습 가능한 구조)</div>
            <div className="row">
              <a href={api.exportUrl(project.id, 'coco')}>
                <button title="images/ + annotations.json (마스크 포함)">COCO.zip</button></a>
              <a href={api.exportUrl(project.id, 'yolo')}>
                <button title="images/ + labels/*.txt + data.yaml — ultralytics로 바로 학습 가능">YOLO.zip</button></a>
              {trainInfo.active_model && (
                <a href={api.modelUrl(project.id)}>
                  <button title="현재 활성 전용 모델 가중치 (.pt) — 다른 곳에서 바로 추론 가능">모델 .pt</button></a>
              )}
            </div>
          </div>
            </div>
          )}
          <ImageList
            visible={visible} current={current} onOpen={openImage}
            sampleMode={!!sampling}
            filter={filter} setFilter={setFilter}
            sortMode={sortMode} setSortMode={setSortMode}
            onDelete={async (im) => {
              if (!confirm(`${im.file_name} 삭제? 라벨도 함께 지워집니다.`)) return
              await api.deleteImage(im.id)
              const imgs = await api.listImages(project.id)
              setImages(imgs)
              if (current?.id === im.id) { setCurrent(null); setAnns([]) }
              setMsg('이미지 삭제됨')
            }}
            onBulk={async (ids, status) => {
              if (!ids.length) return
              const r = await api.bulkStatus(ids, status)
              setImages(await api.listImages(project.id))
              // 백엔드는 started가 아니라 status를 준다 (scheduled=디바운스 예약)
              setMsg(`${r.count}장 ${status === 'approved' ? '승인' : '거부'}`
                + (['scheduled', 'running'].includes(r.train?.status) ? ' · 전용 모델 학습 예약' : ''))
            }}
          />
        </aside>

        <main className="main">
          <div className="toolbar row">
            {project.ontology.map((c, i) => (
              <button key={c.name}
                className={`cls ${activeClass === c.name ? 'active' : ''}`}
                style={{ '--c': classColor(project.ontology, c.name) }}
                onClick={() => {
                  setActiveClass(c.name)
                  if (selectedId) {
                    setAnnsDirty(anns.map((a) =>
                      a._key === selectedId ? { ...a, class_name: c.name, source: 'human' } : a))
                  }
                }}>
                <i />{i + 1}. {c.name}
              </button>
            ))}
            <span className="spacer" />
            <div className="seg">
              <button className={tool === 'box' ? 'active' : ''} onClick={() => setTool('box')} title="드래그로 박스 (B)">□ 박스</button>
              <button className={tool === 'sam' ? 'active' : ''} onClick={() => setTool('sam')} title="클릭으로 마스크 (M)">✦ SAM</button>
              <button className={tool === 'ex' ? 'active' : ''} onClick={() => setTool('ex')} title="예시 박스 → 유사 객체 전부 (E)">≡ 예시</button>
            </div>
            {trainInfo.active_model && !sam3Only && (
              <button className={recallMode ? 'active' : ''}
                title="낮은 후보 임계값(0.10)+증강 추론으로 누락을 줄입니다. 후보와 검수량은 늘고 속도는 느려집니다. 자동 승인 기준은 바뀌지 않습니다."
                onClick={() => setRecallMode((v) => !v)}>
                {recallMode ? '◎ 누락 최소화 ON' : '○ 누락 최소화'}
              </button>
            )}
            <button onClick={async () => {
              if (!current) return
              // 추론은 수 초 걸리고 그 사이 →로 이미지를 넘기는 게 리뷰의 기본
              // 동선이다. 응답이 늦게 오면 클릭 시점 이미지가 아닌 지금 이미지에
              // 검출이 합쳐져 자동저장이 엉뚱한 라벨을 서버에 덮어쓴다 — 요청
              // 이미지가 그대로일 때만 반영한다.
              const iid = current.id
              setMsg('오토라벨 중…')
              const r = await clock.track(() => api.autolabelOne(iid, project.ontology, draftOptions)).catch(e => { setMsg(e.message, true); return null })
              if (!r) return
              if (clockRef.current !== clock) {
                return setMsg('이미지를 이동해 오토라벨 결과를 버렸습니다 — 그 이미지에서 다시 실행하세요', true)
              }
              const merged = mergeAutolabelDrafts(
                annsRef.current,
                r.detections.map((d, i) => ({
                  ...d, _key: `auto-${Date.now()}-${i}`, source: 'model',
                })))
              setAnnsDirty(merged.annotations, true)
              const note = [
                merged.replaced ? `기존 초안 ${merged.replaced}개 교체` : '',
                merged.suppressed ? `사람 라벨 중복 ${merged.suppressed}개 억제` : '',
              ].filter(Boolean).join(' · ')
              setMsg(`오토라벨 ${r.detections.length - merged.suppressed}개 (${r.engine.split('(')[0]})${note ? ` · ${note}` : ''}`)
            }}>이 이미지 오토라벨</button>
            {trainInfo.active_model && (
              <button title="전용 모델이 찾았는데 라벨에 없는 박스를 점선으로 보여줍니다 (누락 라벨 찾기)"
                onClick={async () => {
                  if (!current) return
                  const iid = current.id
                  setMsg('모델 제안 확인 중…')
                  cancelTransfer()
                  const r = await clock.track(() => api.suggestions(iid))
                  // 응답 대기 중 이미지를 옮겼으면 버린다 — 다른 이미지 위에
                  // 엉뚱한 점선 제안이 뜬다
                  if (clockRef.current !== clock) return
                  setSuggest(r.missing_labels)
                  setMsg(r.missing_labels.length
                    ? `누락 의심 ${r.missing_labels.length}개 — 점선 박스 클릭하면 라벨로 추가됩니다`
                    : '누락 의심 없음 — 라벨이 모델과 일치합니다')
                }}>🔍 누락 찾기</button>
            )}
            <button className="ok" disabled={!!sampling} onClick={() => setStatus('approved')}
              title={sampling ? '표본 검수 중에는 왼쪽의 정상/오류 판정을 사용하세요' : '승인 후 다음 (A)'}>✓ 승인</button>
            <button className="bad" disabled={!!sampling} onClick={() => setStatus('rejected')}
              title={sampling ? '표본 검수 중에는 왼쪽의 정상/오류 판정을 사용하세요' : '거부 후 다음 (X)'}>✗ 거부</button>
          </div>

          <div className="toolhint">
            {tool === 'box' && <>드래그로 박스를 그립니다 · 박스 클릭=선택 후 이동/크기조절 · <kbd>1~9</kbd>로 클래스 변경 · <kbd>Del</kbd> 삭제</>}
            {tool === 'sam' && <>객체를 클릭하면 마스크가 생깁니다 · 클릭=다음 객체(이전 확정) · <kbd>Shift</kbd>+클릭=현재 객체 넓히기 · 우클릭=빼기 · <kbd>Enter</kbd> 확정</>}
            {tool === 'ex' && <>찾고 싶은 객체 하나에 박스를 그리면, 같은 이미지에서 <b>닮은 것을 모두</b> 찾아줍니다 (텍스트로 부르기 어려운 객체용)</>}
          </div>
          {current && clock && !sampling && (
            <ReviewBar clock={clock} anns={anns} pid={project.id} available={available} measuring={!!run}
              prefetch={prefetch} changePrefetch={enabled => {
                localStorage.setItem(`prefetch:${project.id}`, String(enabled))
                setPrefetch(enabled)
              }}
              dinoAvailable={dinoAvailable}
              mode={exampleMode} changeMode={mode => {
                if (mode === exampleMode) return
                cancelTransfer()
                localStorage.setItem(`examples:${project.id}`, mode)
                setExampleMode(mode)
              }}
              markWrong={markWrong}
              retry={() => searchNext(exampleMode, clock, ['feedback', 'contrast'].includes(exampleMode))}
              autoTrain={!!project.auto_train} toggleTraining={async () => {
                try {
                  const { enabled } = await api.setAutoTrain(project.id, !project.auto_train)
                  setProject(p => p?.id === project.id ? { ...p, auto_train: enabled } : p)
                } catch (e) { setMsg(e.message, true) }
              }}
              transfer={transfer} proposals={proposals} accept={acceptProposal}
              dismiss={() => {
                cancelTransfer()
                setTransfer({ dismissed: true, message: '이번 사진의 예시 검색을 닫았습니다.' })
              }} />
          )}
          {current ? (
            <div className="workspace">
              <div className="canvas-host" ref={canvasHost}>
              <Canvas
                clock={clock}
                imageUrl={api.imageUrl(current.id)}
                imageId={current.id} tool={tool} onMsg={setMsg}
                anns={anns} setAnns={setAnnsDirty} hidden={hidden}
                ontology={project.ontology}
                activeClass={activeClass}
                selectedId={selectedId} setSelectedId={setSelectedId}
                hoverId={hoverId}
                suggestions={[...proposals, ...suggest]}
                onAcceptSuggestion={(s, i) => {
                  if (proposals.includes(s)) return acceptProposal(s)
                  setAnnsDirty([...anns, {
                    ...s, _key: `sug-${Date.now()}-${i}`, source: 'model',
                    meta: { applied_from: 'suggestion' },
                  }])
                  setSuggest(suggest.filter(d => d !== s))
                  setMsg('제안 수락 — 라벨로 추가됨')
                }}
                onExemplar={async (bbox) => {
                  const iid = current.id
                  setMsg('예시로 유사 객체 검색 중…')
                  const r = await clock.track(() => api.exemplar(iid, bbox, activeClass))
                  // 단건 오토라벨과 같은 레이스 — 요청 이미지가 그대로일 때만 반영
                  if (clockRef.current !== clock) {
                    return setMsg('이미지를 이동해 예시 매칭 결과를 버렸습니다 — 그 이미지에서 다시 실행하세요', true)
                  }
                  setAnnsDirty([...annsRef.current, ...r.detections.map((d, i) => ({
                    ...d, _key: `ex-${Date.now()}-${i}`, source: 'model', meta: { engine: 'exemplar' } }))], true)
                  setMsg(`예시 매칭 ${r.detections.length}개 — 틀린 것만 정리하세요`)
                }}
                size={canvasSize}
              />
              </div>
              <AnnPanel
                anns={anns} ontology={project.ontology}
                selectedId={selectedId} setSelectedId={setSelectedId}
                hoverId={hoverId} setHoverId={setHoverId}
                hidden={hidden} setHidden={setHidden}
                onDelete={(key) => { setAnnsDirty(anns.filter((a) => a._key !== key)); if (selectedId === key) setSelectedId(null) }}
                onClass={(key, cls) => setAnnsDirty(anns.map((a) =>
                  a._key === key ? { ...a, class_name: cls, source: 'human' } : a))}
              />
            </div>
          ) : (
            <div className="empty">
              {images.length === 0
                ? <div>이미지가 없습니다.<br /><small>좌측에서 이미지를 업로드하세요 → 전체 오토라벨 → 리뷰(A/X)</small></div>
                : <div>좌측에서 이미지를 선택하세요.<br /><small>드래그=박스 · M=SAM 클릭 · E=예시 찾기 · A/X=승인/거부 · ?=단축키</small></div>}
            </div>
          )}
        </main>
      </div>

      {toast && (
        <div className={`toast${toast.sticky ? ' sticky' : ''}`} role="status"
          aria-live="polite" aria-atomic="true">
          <span>{toast.text}</span>
          {toast.sticky && <button className="x" title="닫기" onClick={() => setToast(null)}>×</button>}
        </div>
      )}
      {showHelp && <HelpOverlay onClose={() => setShowHelp(false)} />}
    </div>
  )
}
