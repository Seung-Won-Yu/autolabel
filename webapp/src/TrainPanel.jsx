import { useEffect, useState } from 'react'
import { ModelHistory, ModelImport } from './ModelLibrary'
import { api } from './api'
import { modelImprovementPlan, modelQuality, readinessLabel } from './modelQuality'
import { MIN_APPROVED, TRAIN_STEPS, formatDuration, metric, trainOverallProgress, trainStepIndex, trainingPhaseLabel } from './training'

function ModelImprovementCard({ model }) {
  const plan = modelImprovementPlan(model)
  if (!plan) return null
  const titleId = `model-plan-${model.id || 'latest'}`
  return (
    <section className={`model-prescription model-${plan.tone}`} aria-labelledby={titleId}>
      <div className="model-prescription-head">
        <div><small>최신 후보 #{model.id}</small><b id={titleId}>{plan.title}</b></div>
        <span>{plan.actions.length ? `${plan.actions.length}개 조치` : '운영 검수 단계'}</span>
      </div>
      <p>{plan.summary}</p>
      {plan.actions.length > 0 && (
        <div className="model-prescription-actions">
          {plan.actions.map((action) => (
            <div key={`${action.className}-${action.kind}`} className={`prescription-action ${action.kind}`}>
              <div className="prescription-action-head">
                <b>{action.className}</b><span>{action.reason}</span>
              </div>
              <div className="prescription-target">
                <strong>승인 라벨 {action.recommendedImages}장부터</strong>
                {action.score != null && <small>test mAP50 {metric(action.score)}</small>}
                {action.instances != null && <small>시험 결함 {action.instances}개</small>}
              </div>
              <p>{action.guidance}</p>
            </div>
          ))}
        </div>
      )}
      <div className="prescription-holdout"><b>평가 데이터 고정</b><span>{plan.holdoutNote}</span></div>
      <div className="prescription-next"><span>다음 순서</span><b>{plan.nextStep}</b></div>
      {plan.actions.length > 0 && <small className="prescription-disclaimer">권장 장수는 성능 보장값이 아닌 다음 실험의 시작량입니다.</small>}
    </section>
  )
}

function LatestModelDiagnosis({ pid, refreshKey }) {
  const [latest, setLatest] = useState(undefined)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    let alive = true
    setFailed(false)
    api.listModels(pid).then((models) => {
      if (alive) setLatest(models[0] || null)
    }).catch(() => { if (alive) setFailed(true) })
    return () => { alive = false }
  }, [pid, refreshKey])
  if (failed) return <div className="warn-text model-plan-load">최신 모델 진단을 불러오지 못했습니다.</div>
  if (latest === undefined) return <div className="model-plan-loading" aria-live="polite">최신 학습 결과 분석 중…</div>
  if (latest === null) return (
    <div className="model-plan-empty">
      <b>첫 모델을 학습하면 다음 행동을 자동으로 안내합니다</b>
      <span>클래스별 성능·시험 표본 수를 보고 보강 대상을 정합니다.</span>
    </div>
  )
  return <ModelImprovementCard model={latest} />
}

export function TrainPanel({ trainInfo, onTrigger, approved = 0, pid, onMsg = () => {}, onModelChange, modelRefreshKey }) {
  const { job = { status: 'idle' }, active_model } = trainInfo
  const activeQuality = active_model ? modelQuality(active_model) : null
  const running = job.status === 'running'
  const [readiness, setReadiness] = useState(null)
  const [readinessError, setReadinessError] = useState(false)
  // 라벨 0장부터 전체 학습센터를 펼치면 이미지 목록이 화면 아래로 밀린다.
  // 요약은 항상 보이되, 실제 학습 가능 시점이나 주의가 필요한 작업에서 연다.
  const [open, setOpen] = useState(false)

  useEffect(() => setOpen(false), [pid])

  useEffect(() => {
    let alive = true
    setReadiness(null)
    setReadinessError(false)
    api.trainReadiness(pid).then((r) => { if (alive) setReadiness(r) })
      .catch(() => { if (alive) setReadinessError(true) })
    return () => { alive = false }
  }, [pid, approved, job.status])

  useEffect(() => {
    if (running || job.status === 'failed' || job.status === 'completed'
      || (!active_model && readiness?.ready_manual)) {
      setOpen(true)
    }
  }, [running, job.status, active_model, readiness?.ready_manual])

  const ready = readiness || {
    approved, min_manual: 4, min_auto: MIN_APPROVED, next_auto_at: MIN_APPROVED,
    remaining_auto: Math.max(0, MIN_APPROVED - approved), ready_manual: approved >= 4,
    recommended_arch: approved < 800 ? 'yolo11n' : 'yolo11s', expected_epochs: approved < 100 ? 60 : 100,
    split_counts: { train: approved, val: 0, test: 0 }, class_count: 0,
    stage: approved >= 4 ? 'experiment' : 'collecting', professional_ready: false, warnings: [],
  }
  const currentStep = trainStepIndex(job)
  const overall = trainOverallProgress(job)
  const nowSec = Date.now() / 1000
  const liveElapsed = running && job.started_at ? nowSec - job.started_at : job.elapsed_sec
  const liveEta = job.eta_sec == null ? null
    : Math.max(0, job.eta_sec - (running && job.updated_at ? nowSec - job.updated_at : 0))
  const statusTone = job.status === 'failed' ? 'bad' : running ? 'running'
    : job.status === 'completed' ? (job.promoted ? 'ok' : 'warn')
      : active_model ? activeQuality.tone : 'idle'
  const summary = running
    ? `${trainingPhaseLabel(job.phase)}${job.epoch ? ` · ${job.epoch}/${job.epochs} epoch` : ''}`
    : job.status === 'failed' ? '학습 실패 · 확인 필요'
      : job.status === 'completed' ? (job.promoted ? '새 모델 적용 완료' : '기존 모델 유지')
        : active_model
          ? (activeQuality.status === 'verified' ? '검증된 전용 모델 가동 중'
            : activeQuality.status === 'provisional' ? '실험 모델 가동 중'
              : activeQuality.status === 'failed' ? '품질 미달 모델 사용 중' : '모델 검증 필요')
          : `${readinessLabel(ready)} · 승인 ${approved}장`

  return (
    <details className={`training-center card ${statusTone}`} open={open}
      onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary className="training-summary">
        <span className={`train-status-dot ${statusTone}`} aria-hidden="true" />
        <span className="training-summary-copy"><b>학습센터</b><small>{summary}</small></span>
        <span className="training-chevron" aria-hidden="true">{open ? '▾' : '▸'}</span>
      </summary>

      <div className="training-body">
        {running && (
          <div className="train-live" aria-live="polite">
            <div className="train-steps" aria-label="학습 진행 단계">
              {TRAIN_STEPS.map((label, i) => (
                <div key={label} className={`train-step ${i < currentStep ? 'done' : ''} ${i === currentStep ? 'current' : ''}`}>
                  <span>{i < currentStep ? '✓' : i + 1}</span><small>{label}</small>
                </div>
              ))}
            </div>
            <div className="train-live-head">
              <div><b>{trainingPhaseLabel(job.phase)}</b>
                {job.phase === 'training' && <small>{job.epoch || 0}/{job.epochs || ready.expected_epochs} epoch</small>}
              </div>
              <b>{overall}%</b>
            </div>
            <div className="train-meter" role="progressbar" aria-label="전체 학습 진행률"
              aria-valuemin="0" aria-valuemax="100" aria-valuenow={overall}>
              <span style={{ width: `${overall}%` }} />
            </div>
            <div className="train-time">
              <span>경과 <b>{formatDuration(liveElapsed)}</b></span>
              <span>예상 남음 <b>{job.phase === 'training' ? formatDuration(liveEta) : '단계 전환 중'}</b></span>
            </div>
          </div>
        )}

        {!running && job.status === 'failed' && (
          <div className="train-result failure" role="alert">
            <b>{trainingPhaseLabel(job.phase)}에서 멈췄습니다</b>
            <span>{job.error || '학습 워커가 종료되었습니다. 데이터와 로그를 확인한 뒤 다시 시도하세요.'}</span>
          </div>
        )}

        {!running && job.status === 'completed' && (
          <div className={`train-result ${job.promoted ? 'success' : 'kept'}`}>
            <b>{job.promoted ? '새 모델을 오토라벨에 적용했습니다' : '새 모델 대신 기존 모델을 유지했습니다'}</b>
            <span>{job.promoted
              ? '품질 하한과 기존 모델 비교를 통과했습니다.'
              : '새 모델이 품질 하한 또는 기존 모델 비교를 넘지 못해 안전하게 교체하지 않았습니다.'}</span>
            <div className="train-metrics">
              <span>validation mAP50 <b>{metric(job.map50)}</b></span>
              <span>holdout mAP50 <b>{metric(job.test_map50)}</b></span>
              <span>운영 F1 <b>{metric(job.operational_f1)}</b></span>
              <span>checkpoint <b>{job.checkpoint || '—'}.pt</b></span>
            </div>
          </div>
        )}

        {!running && (
          <>
            <div className="train-section-head"><b>학습 준비도</b><small>승인 라벨만 사용</small></div>
            {readinessError && <div className="warn-text">준비도를 불러오지 못했습니다. 승인 수 기준으로 표시합니다.</div>}
            <div className="train-readiness-grid">
              <div><small>승인 데이터</small><b>{ready.approved}장</b></div>
              <div><small>예상 분할</small><b>{ready.split_counts.train}/{ready.split_counts.val}/{ready.split_counts.test}</b>
                <em>train / val / test</em></div>
              <div><small>추천 설정</small><b>{ready.recommended_arch}</b><em>{ready.expected_epochs} epoch</em></div>
              <div><small>현재 단계</small><b>{readinessLabel(ready)}</b>
                <em>{ready.professional_ready ? '독립 평가 가능' : `전문 기준까지 ${ready.remaining_professional ?? '—'}장`}</em></div>
            </div>
            {(ready.warnings || []).length > 0 && (
              <div className="train-warning-list" role="status">
                {(ready.warnings || []).map((warning) => <div key={warning}>⚠ {warning}</div>)}
              </div>
            )}
            {!ready.ready_manual && (
              <div className="train-callout">수동 학습은 승인 <b>{ready.min_manual}장</b>부터 가능합니다. 안정적인 첫 학습은 <b>{ready.min_auto}장 이상</b>을 권장합니다.</div>
            )}
            {active_model && (
              <div className={`active-model-line model-${activeQuality.tone}`}>
                <span>현재 오토라벨 모델 · {activeQuality.label}</span>
                <b>mAP50 {metric(active_model.map50)}</b>
                {active_model.meta?.operational_f1 != null && <b>운영 F1 {metric(active_model.meta.operational_f1)}</b>}
                <small>승인 {active_model.train_images}장 · {active_model.meta?.checkpoint || 'best'}.pt</small>
                {active_model.meta?.quality_reason && <small className="model-quality-reason">{active_model.meta.quality_reason}</small>}
              </div>
            )}
          </>
        )}

        {!running && <LatestModelDiagnosis pid={pid}
          refreshKey={`${job.status}:${modelRefreshKey}`} />}

        <div className="train-actions">
          <button className="primary" disabled={running || !ready.ready_manual} onClick={onTrigger}
            title={ready.ready_manual ? '현재 승인 라벨로 로컬 학습을 시작합니다' : `승인 ${ready.min_manual}장부터 학습할 수 있습니다`}>
            {running ? '학습 진행 중…' : job.status === 'failed' ? '로컬 학습 다시 시도' : '로컬 학습 시작'}
          </button>
          {!running && ready.ready_manual && <small>Mac GPU(MPS) 사용 · 화면을 닫아도 계속 진행</small>}
        </div>

        <details className="cloud-train">
          <summary>Colab GPU 학습 · 결과 적용</summary>
          <ol>
            <li><a href={api.trainingDatasetUrl(pid)}>1. 승인 학습 데이터.zip</a></li>
            <li><a href={api.colabNotebookUrl(pid)}>2. Colab 노트북.ipynb</a> · T4에서 모두 실행</li>
            <li>마지막에 받은 <code>autolabel-model.zip</code>을 아래에서 검증·적용</li>
          </ol>
          <div className="hint">노트북 설정은 위 추천 epoch와 자동으로 맞습니다. test가 부족하면 실험 모델로 표시되고 자동 적용되지 않습니다.</div>
          <ModelImport pid={pid} onMsg={onMsg} onChanged={onModelChange} />
        </details>
        <ModelHistory pid={pid} refreshKey={`${job.status}:${modelRefreshKey}`}
          onMsg={onMsg} onChanged={onModelChange} />
      </div>
    </details>
  )
}
