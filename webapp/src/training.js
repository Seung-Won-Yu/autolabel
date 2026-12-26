import { useEffect, useState } from 'react'
import { api } from './api'

export const MIN_APPROVED = 8

const TRAIN_PHASES = {
  starting: '학습 준비', export: '데이터 분할·내보내기', training: '모델 학습',
  validation: 'validation 검증', holdout: 'holdout 검증', gating: '기존 모델 비교',
  completed: '적용 결정',
}

export function trainingPhaseLabel(phase) {
  return TRAIN_PHASES[phase] || '상태 확인 중'
}

export const TRAIN_STEPS = ['데이터 준비', '모델 학습', '성능 검증', '기존 모델 비교', '적용 결정']

export function trainStepIndex(job) {
  if (job.status === 'completed') return 4
  if (['starting', 'export'].includes(job.phase)) return 0
  if (job.phase === 'training') return 1
  if (['validation', 'holdout'].includes(job.phase)) return 2
  if (job.phase === 'gating') return 3
  return 0
}

export function trainOverallProgress(job) {
  if (job.status === 'completed') return 100
  if (job.phase === 'starting') return 2
  if (job.phase === 'export') return 8
  if (job.phase === 'training') return Math.round(10 + (job.progress || 0) * 62)
  if (job.phase === 'validation') return 78
  if (job.phase === 'holdout') return 86
  if (job.phase === 'gating') return 94
  return 0
}

export function formatDuration(seconds) {
  if (seconds == null) return '계산 중'
  const sec = Math.max(0, Math.round(seconds))
  if (sec < 60) return `${sec}초`
  const min = Math.floor(sec / 60)
  if (min < 60) return `${min}분 ${sec % 60}초`
  return `${Math.floor(min / 60)}시간 ${min % 60}분`
}

export function metric(value) {
  return value == null ? '—' : Number(value).toFixed(3)
}

// 열린 프로젝트의 학습 진행과 활성 모델을 계속 갱신한다.
export function useTraining(project) {
  const [trainInfo, setTrainInfo] = useState({ job: { status: 'idle' }, active_model: null })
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
  return [trainInfo, setTrainInfo]
}
