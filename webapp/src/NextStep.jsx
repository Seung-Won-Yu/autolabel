import { modelQuality } from './modelQuality'
import { MIN_APPROVED, trainingPhaseLabel } from './training'

// 현재 상태에서 "지금 해야 할 일" 하나만 크게 안내 — 순서를 외우지 않게
export function NextStep({ project, images, trainInfo, job, sam3Only, onAutolabel }) {
  const approved = images.filter((im) => im.status === 'approved').length
  const labeled = images.filter((im) => im.ann_count > 0).length
  const pending = images.filter((im) => im.status === 'prelabeled').length
  const model = trainInfo.active_model
  const quality = model ? modelQuality(model) : null
  const training = trainInfo.job?.status === 'running'

  let step
  if (!project.ontology.length || project.ontology.some((c) => !c.name))
    step = { n: 1, title: '클래스를 정의하세요', desc: '찾을 객체 이름 + 검출 프롬프트(영문). 예: helmet / safety helmet' }
  else if (!images.length)
    step = { n: 2, title: '이미지를 업로드하세요', desc: '여러 장 한번에 선택 가능' }
  else if (job?.status === 'running')
    step = { n: 3, title: `오토라벨 중… ${job.done ?? 0}/${job.total}`, desc: '완료되면 리뷰 대기로 넘어갑니다' }
  else if (!labeled)
    step = { n: 3, title: '전체 오토라벨을 실행하세요', desc: '검수 전 이미지에 라벨 초안을 만듭니다.', action: { label: `▶ 전체 오토라벨 실행${sam3Only ? ' (SAM 3만)' : ''}`, fn: onAutolabel } }
  else if (pending)
    step = { n: 4, title: `리뷰 ${pending}장 남음`, desc: '맞으면 A(승인), 틀리면 고친 뒤 A. 필요 없으면 X(거부)' }
  else if (training)
    step = { n: 5, title: `전용 모델 학습 중${trainInfo.job.epoch ? ` · ${trainInfo.job.epoch}/${trainInfo.job.epochs} epoch` : '…'}`,
      desc: `${trainingPhaseLabel(trainInfo.job.phase)} — 학습센터에서 진행률과 남은 시간을 확인하세요` }
  else if (!project.auto_train && !model)
    step = { n: 5, title: `직접 검수 · 승인 ${approved}장`, desc: '자동 학습 꺼짐 · 예시 검색은 학습 없이도 사용할 수 있습니다.' }
  else if (project.auto_train && approved < MIN_APPROVED)
    step = { n: 5, title: `전용 모델까지 승인 ${approved}/${MIN_APPROVED}장`, desc: `${MIN_APPROVED - approved}장 더 승인하면 자동으로 학습이 시작됩니다` }
  else if (!model)
    step = { n: 5, title: '학습 준비 완료', desc: '"지금 학습"을 누르거나 승인을 더 쌓으세요' }
  else if (!quality.usable)
    step = { n: 5, title: `활성 모델 ${quality.label}`, desc: '학습센터에서 성능표가 포함된 Colab 결과를 가져오고 검증된 후보를 적용하세요' }
  else
    step = { n: 6, title: `${quality.label} 가동 중 (mAP50 ${model.map50?.toFixed(2) ?? '—'})`, desc: '새 이미지에서 오탐과 누락을 검수하고 학습센터에서 성능 변화를 확인하세요.' }

  return (
    <div className="nextstep">
      <div className="ns-head">지금 할 일 · {step.n}단계</div>
      <div className="ns-title">{step.title}</div>
      <div className="ns-desc">{step.desc}</div>
      {job?.status === 'completed' && job.engine_plan?.both_engine_images > 0 && (
        <div className={`engine-plan-result ${job.engine_plan.mode}`}>
          <b>두 엔진 교차 검출 {job.engine_plan.both_engine_images}장</b>
          <span>{job.engine_plan.seeded_before < job.engine_plan.seed_target
            ? `비교 표본 ${job.engine_plan.seed_target}장을 채우는 중입니다. 승인하면 클래스별 엔진 선택 근거가 됩니다.`
            : `${job.engine_plan.explore_every}장마다 1장은 두 엔진을 다시 돌려 선택 근거를 갱신합니다.`}</span>
        </div>
      )}
      {step.action && (
        <button className="primary" style={{ marginTop: 8, width: '100%' }}
          onClick={step.action.fn}>{step.action.label}</button>
      )}
    </div>
  )
}
