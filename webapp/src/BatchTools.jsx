import { api } from './api'
import { qaSummary } from './jobs'

// 매번 쓰는 두 가지 — 초안 만들기와 내보내기
export function DraftTools({ project, hasImages, trainInfo, job, runDrafts }) {
  return (
    <div className="card">
      <div className="row">
        <button className="primary" disabled={!hasImages || job?.status === 'running'}
          title="전 이미지에 모델이 라벨 초안을 생성합니다 (덮어쓰지 않고 모델 라벨만 갱신)"
          onClick={runDrafts}>
          {job?.status === 'running' ? `오토라벨 ${job.done ?? 0}/${job.total}` : '▶ 전체 오토라벨'}
        </button>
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
  )
}

export function Sam3Only({ project, value, onChange }) {
  return (
    <label className="row" title="비교용 Grounding DINO와 전용 모델을 돌리지 않습니다. 이 브라우저에서 프로젝트별로 기억합니다.">
      <input type="checkbox" checked={value} onChange={(e) => {
        localStorage.setItem(`sam3-only:${project.id}`, String(e.target.checked))
        onChange(e.target.checked)
      }} />초안은 SAM 3만 사용
    </label>
  )
}

export function LabelChecks({ project, setProject, saveOntology, images, setImages, setMsg,
  qaJob, setQaJob, lastQa, setLastQa, setSampling, openImage }) {
  return (
    <div className="card">
      <div className="row">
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
    </div>
  )
}
