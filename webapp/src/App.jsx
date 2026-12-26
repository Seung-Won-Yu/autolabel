import { useCallback, useEffect, useRef, useState } from 'react'
import { LinkImport, UploadBox, VideoUpload } from './AddImages'
import { AnnPanel } from './AnnPanel'
import { DraftTools, LabelChecks, Sam3Only } from './BatchTools'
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
import { ToolHint, Toolbar } from './Toolbar'
import { Icon } from './Icon'
import { TrainPanel } from './TrainPanel'
import { VlmJudge } from './VlmJudge'
import { api } from './api'
import { jobEndMessage, qaSummary, useJob } from './jobs'
import { modelQuality } from './modelQuality'
import { useTraining } from './training'
import { useElementSize } from './useElementSize'
import { useExampleSearch } from './useExampleSearch'
import { useReviewSession } from './useReviewSession'
import { useShortcuts } from './useShortcuts'
import { useTiming } from './useTiming'

export default function App() {
  const [projects, setProjects] = useState([])
  const [project, setProject] = useState(null)
  const [images, setImages] = useState([])
  const [hoverId, setHoverId] = useState(null) // 패널 행 ↔ 캔버스 박스 상호 하이라이트
  const [activeClass, setActiveClass] = useState('')
  const [toast, setToast] = useState(null)
  const [tool, setTool] = useState('box')
  const [trainInfo, setTrainInfo] = useTraining(project)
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
  const timing = useTiming()
  const { run } = timing
  const [sam3Available, setSam3Available] = useState(false)
  const [sam3Only, setSam3Only] = useState(false)
  const [sampling, setSampling] = useState(null) // 진행 중인 통계 검수 계획
  // 전용 모델 후보를 낮은 임계값+TTA로 더 많이 뽑는다. 자동 승인 기준과는
  // 분리된 검수용 초안 모드라 기본은 빠른 balanced를 유지한다.
  const [recallMode, setRecallMode] = useState(false)
  // 설정·도구는 라벨링을 시작하면 접는다 — 매번 쓰는 건 이미지 목록이다
  const [setupOpen, setSetupOpen] = useState(true)
  // 캔버스에서 숨긴 클래스 — 밀집 장면에서 한 종류만 보며 고칠 수 있게
  const [hidden, setHidden] = useState(new Set())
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

  // 읽고 판단해야 하는 안내(배치 진단·심판 결과)는 3초 만에 사라지면 안 된다.
  // sticky는 사용자가 닫을 때까지 남는다.
  const setMsg = useCallback((text, sticky = false) => {
    setToast(text ? { text, sticky } : null)
  }, [])

  // 사진이 바뀌면 이전 사진의 후보를 걷는다. 검색은 세션을 필요로 해서 나중에 연결한다.
  const clearCandidates = useRef(() => {})
  const session = useReviewSession({
    project, images, setImages, visible, run, setMsg, onSwitch: () => clearCandidates.current(),
  })
  const { current, anns, clock, selectedId } = session

  // 배치 오토라벨 잡 — 폴링·재진입 복원은 useJob이, 종료 처리만 여기서.
  // 완료가 아닌 종료를 완료로 말하지 않는다. 예전엔 서버 재시작으로 잡 기록이
  // 사라지면 "완료: undefined/undefined장"을 띄웠다 — 절반만 라벨된 데이터를
  // 두고 사용자는 끝난 줄 안다.
  const [job, setJob] = useJob(
    project?.id,
    () => (project ? api.autolabelStatus(project.id) : Promise.resolve({ status: 'idle' })),
    async (s) => {
      setImages(await api.listImages(project.id))
      await session.reload({ restart: true })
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

  const search = useExampleSearch({
    project, session, images, visible, sampling, hidden, ontologyRevision,
    busy: job?.status === 'running', setMsg,
  })
  const { proposals } = search
  clearCandidates.current = () => { search.cancel(); setSuggest([]) }
  const [canvasHost, canvasSize] = useElementSize(current?.id)

  useEffect(() => {
    if (!toast || toast.sticky) return
    const t = setTimeout(() => setToast(null), 3000)
    return () => clearTimeout(t)
  }, [toast])

  // 프로젝트별 추론 정책이므로 다른 프로젝트로 넘어가면 안전한 기본값으로.
  useEffect(() => setRecallMode(false), [project?.id])

  const refreshProjects = () => api.listProjects().then(setProjects)
  useEffect(() => { refreshProjects() }, [])

  const openProject = async (p) => {
    const [full, imgs, caps] = await Promise.all([
      api.getProject(p.id), api.listImages(p.id), api.capabilities().catch(() => ({})),
    ])
    setSam3Available(!!caps.sam3)
    setSam3Only(!!caps.sam3 && localStorage.getItem(`sam3-only:${p.id}`) === 'true')
    if (['dinov3', 'contrast'].includes(timing.plan?.mode) && !caps.dinov3_transfer) {
      window.alert('DINOv3를 사용할 수 없습니다. 다른 측정 검색 방식을 선택하세요.')
      return
    }
    search.configure(p.id, caps, timing.plan)
    timing.start()
    setFilter('all')
    setSampling(null)
    setHidden(new Set())
    session.reset()
    setProject(full)
    setActiveClass(full.ontology[0]?.name || '')
    setImages(imgs)
    // 빈 프로젝트는 설정부터 해야 하고, 이미 이미지가 있으면 바로 라벨링이다
    setSetupOpen(imgs.length === 0)
    // 도는 중인 배치·심판 잡 복원은 useJob 훅이 project.id 변화를 보고 처리한다
    // 첫 사진도 업로드 직후와 같은 경로로 열어 검수 기록을 함께 복원한다.
  }

  const setClassOf = (key, cls) => session.edit(anns.map((a) =>
    a._key === key ? { ...a, class_name: cls, source: 'human' } : a))
  const pickClass = (cls) => {
    setActiveClass(cls)
    if (selectedId) setClassOf(selectedId, cls)
  }
  useShortcuts({ session, ontology: project?.ontology, locked: !!sampling, pickClass, setTool, showHelp, setShowHelp })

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
        <h1>오토라벨</h1>
        <p className="hint">찾을 물체를 정하고 사진을 올리면 초안이 만들어집니다. 고쳐서 승인한 사진이 쌓이면 내 물체 전용 모델을 학습합니다.</p>
        <ProjectPicker projects={projects} onOpen={openProject} onDeleted={refreshProjects} />
        <TimingSetup value={timing.plan} onChange={timing.setPlan} report={timing.report} />
      </div>
    )
  }

  const approved = images.filter((im) => im.status === 'approved').length
  const draftOptions = sam3Only ? { engine: 'sam3' }
    : { profile: trainInfo.active_model && recallMode ? 'recall' : 'balanced' }
  const runDrafts = async () => {
    if (!project.ontology.length) return setMsg('클래스를 먼저 정의하세요')
    try {
      const j = await api.autolabelBatch(project.id, { masks: false, ...draftOptions })
      setJob(j)
      // 대상 0장이면 폴링이 돌지 않아 안내가 사라진다 — 즉시 알린다
      if (j.status !== 'running') setMsg(j.advice || '실행할 이미지가 없습니다')
    } catch (e) { setMsg(`배치 시작 실패: ${e.message}`) }
  }
  const reloadImages = async () => setImages(await api.listImages(project.id))
  const activeQuality = trainInfo.active_model ? modelQuality(trainInfo.active_model) : null
  return (
    <div className="app">
      <header className="header">
        <button onClick={async () => {
          if (!await session.leave()) return
          timing.finish('project_left')
          search.cancel()
          session.end()
          setImages([])
          setProject(null)
          refreshProjects()
        }}><Icon name="back" />프로젝트</button>
        <h1 title={project.name}>{project.name}</h1>
        <div className="approval" title={`승인 ${approved} / 전체 ${images.length}`}>
          <div className="progress"><i style={{ width: images.length ? `${(approved / images.length) * 100}%` : 0 }} /></div>
          <span>{approved}/{images.length} 승인</span>
        </div>
        <span className="spacer" />
        {session.saveError && (
          <span className="chip danger" role="alert" title="서버에 저장하지 못했습니다. 5초마다 재시도합니다 — 창을 닫으면 변경이 사라집니다">
            <Icon name="warn" size={14} />저장 안 됨 — 재시도 중
          </span>
        )}
        {trainInfo.active_model && (
          <span className={`chip model-${activeQuality.tone}`}
            title={trainInfo.active_model.meta?.quality_reason || activeQuality.label}>
            {activeQuality.label} · mAP50 {trainInfo.active_model.map50?.toFixed(2) ?? '—'}
          </span>
        )}
        <button className="quiet" onClick={() => setShowHelp(true)}>단축키 <kbd aria-hidden="true">?</kbd></button>
      </header>
      {(run || (timing.done && timing.report)) &&
        <TimingBar run={run} finish={() => timing.finish('finished')} report={timing.report}
          hide={timing.hide} />}

      <div className="layout">
        <aside className="sidebar">
          <NextStep
            project={project} images={images} trainInfo={trainInfo} job={job} sam3Only={sam3Only}
            onAutolabel={runDrafts}
          />
          {sampling && (
            <SamplingPanel plan={sampling} current={current} sampleImages={visible}
              onOpen={session.open} onClose={() => setSampling(null)}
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

          {/* 사진이 없으면 학습할 것도 없다 — 지금 할 일과 설정만 보여준다 */}
          {(images.length > 0 || trainInfo.active_model || trainInfo.job?.status === 'running') &&
          <TrainPanel trainInfo={trainInfo} approved={approved} pid={project.id} onMsg={setMsg}
            modelRefreshKey={modelRevision}
            onModelChange={async () => {
              setTrainInfo(await api.trainStatus(project.id))
              setModelRevision((revision) => revision + 1)
            }}
            onTrigger={async () => {
              setTrainInfo({ ...trainInfo, job: await api.triggerTrain(project.id) })
            }} />}

          {/* 설정·도구는 접힌다. 예전엔 이게 전부 펼쳐진 채 이미지 목록 위에
              쌓여 있어서 좌측 패널이 10화면 높이가 됐고, 정작 라벨링에 매번
              쓰는 이미지 목록은 화면 밖에서 시작했다. 펼쳤을 때도 매번 쓰는
              클래스·사진·초안·내보내기만 보이고 나머지는 고급 도구에 있다. */}
          <button className="setup-toggle fold" aria-expanded={setupOpen} aria-controls="setup-tools"
            onClick={() => setSetupOpen(!setupOpen)}>
            <span>설정 · 도구</span>
            <small>클래스 · 사진 · 초안 · 내보내기</small>
          </button>
          {setupOpen && (
            <div className="setup-body" id="setup-tools">
              <OntologyEditor project={project} setProject={setProject} saveOntology={saveOntology} />
              {images.length > 0 && <UploadBox project={project} onMsg={setMsg} onUploaded={reloadImages} />}
              <DraftTools project={project} hasImages={images.length > 0} trainInfo={trainInfo} job={job} runDrafts={runDrafts} />
              <details className="card advanced">
                <summary>고급 도구 <small>폴더·영상 · 초안 조정 · 라벨 점검</small></summary>
                <h3>사진 가져오기</h3>
                <LinkImport project={project} onMsg={setMsg} onDone={reloadImages} />
                <VideoUpload project={project} onMsg={setMsg} onDone={reloadImages} />
                <h3>초안 조정</h3>
                {sam3Available && <Sam3Only project={project} value={sam3Only} onChange={setSam3Only} />}
                <PromptLab project={project} setProject={setProject} saveOntology={saveOntology} onMsg={setMsg}
                  hasImages={images.length > 0} />
                <FoundationProfile key={project.id} projectId={project.id} approved={approved}
                  ontologyRevision={ontologyRevision} jobStatus={job?.status} hasStudent={!!trainInfo.active_model} />
                <h3>라벨 점검</h3>
                <LabelChecks project={project} setProject={setProject} saveOntology={saveOntology}
                  images={images} setImages={setImages} setMsg={setMsg}
                  qaJob={qaJob} setQaJob={setQaJob} lastQa={lastQa} setLastQa={setLastQa}
                  setSampling={setSampling} openImage={session.open} />
                <VlmJudge project={project} setProject={setProject} onMsg={setMsg}
                  onDone={async () => {
                    await reloadImages()
                    // 판정 결과(meta.vlm)를 현재 이미지 패널에 반영한다
                    await session.reload()
                  }} />
              </details>
            </div>
          )}
          {images.length > 0 && <ImageList
            visible={visible} current={current} onOpen={session.open}
            sampleMode={!!sampling}
            filter={filter} setFilter={setFilter}
            sortMode={sortMode} setSortMode={setSortMode}
            onDelete={async (im) => {
              if (!confirm(`${im.file_name} 삭제? 라벨도 함께 지워집니다.`)) return
              await api.deleteImage(im.id)
              const imgs = await api.listImages(project.id)
              setImages(imgs)
              if (current?.id === im.id) session.close()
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
          />}
        </aside>

        <main className="main">
          {images.length > 0 && <Toolbar project={project} session={session} trainInfo={trainInfo} tool={tool} setTool={setTool}
            activeClass={activeClass} pickClass={pickClass} locked={!!sampling}
            recallMode={recallMode} setRecallMode={setRecallMode} sam3Only={sam3Only} draftOptions={draftOptions}
            clearCandidates={search.cancel} setSuggest={setSuggest} setMsg={setMsg} />}
          {current && clock && !sampling && (
            <ReviewBar clock={clock} anns={anns} pid={project.id} search={search} measuring={!!run}
              autoTrain={!!project.auto_train} toggleTraining={async () => {
                try {
                  const { enabled } = await api.setAutoTrain(project.id, !project.auto_train)
                  setProject(p => p?.id === project.id ? { ...p, auto_train: enabled } : p)
                } catch (e) { setMsg(e.message, true) }
              }} />
          )}
          {current ? (
            <div className="workspace">
              <div className="canvas-host" ref={canvasHost}>
              <Canvas
                clock={clock}
                imageUrl={api.imageUrl(current.id)}
                imageId={current.id} tool={tool} onMsg={setMsg}
                anns={anns} setAnns={session.edit} hidden={hidden}
                ontology={project.ontology}
                activeClass={activeClass}
                selectedId={selectedId} setSelectedId={session.select}
                hoverId={hoverId}
                suggestions={[...proposals, ...suggest]}
                onAcceptSuggestion={(s, i) => {
                  if (proposals.includes(s)) return search.accept(s)
                  session.edit([...anns, {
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
                  if (!session.isLive(clock)) {
                    return setMsg('이미지를 이동해 예시 매칭 결과를 버렸습니다 — 그 이미지에서 다시 실행하세요', true)
                  }
                  session.edit([...session.latest(), ...r.detections.map((d, i) => ({
                    ...d, _key: `ex-${Date.now()}-${i}`, source: 'model', meta: { engine: 'exemplar' } }))], true)
                  setMsg(`예시 매칭 ${r.detections.length}개 — 틀린 것만 정리하세요`)
                }}
                size={canvasSize}
              />
              </div>
              <AnnPanel
                anns={anns} ontology={project.ontology}
                selectedId={selectedId} setSelectedId={session.select}
                hoverId={hoverId} setHoverId={setHoverId}
                hidden={hidden} setHidden={setHidden}
                onDelete={(key) => { session.edit(anns.filter((a) => a._key !== key)); if (selectedId === key) session.select(null) }}
                onClass={setClassOf}
              />
            </div>
          ) : images.length === 0 ? (
            <div className="empty first">
              {project.ontology.some((c) => c.name) ? <>
                <h2>첫 사진을 올리세요</h2>
                <p>왼쪽에 적은 클래스를 이 사진들에서 찾습니다. 사진은 이 Mac의 앱 폴더에 저장됩니다.</p>
              </> : <>
                <h2>찾을 물체부터 적으세요</h2>
                <p>왼쪽에서 클래스를 추가하고 이름과 영문 프롬프트를 적습니다. 사진은 먼저 올려도 됩니다.</p>
              </>}
              <UploadBox project={project} onMsg={setMsg} onUploaded={reloadImages} />
              <p>그다음 <b>전체 오토라벨</b>로 초안을 만들고, 한 장씩 고쳐 승인합니다.</p>
            </div>
          ) : (
            <div className="empty">
              <p>좌측에서 이미지를 선택하세요.</p>
            </div>
          )}
          {current && <ToolHint tool={tool} />}
        </main>
      </div>

      {toast && (
        <div className={`toast${toast.sticky ? ' sticky' : ''}`} role="status"
          aria-live="polite" aria-atomic="true">
          <span>{toast.text}</span>
          {toast.sticky && <button className="x" aria-label="알림 닫기" onClick={() => setToast(null)}><Icon name="x" size={14} /></button>}
        </div>
      )}
      {showHelp && <HelpOverlay onClose={() => setShowHelp(false)} />}
    </div>
  )
}
