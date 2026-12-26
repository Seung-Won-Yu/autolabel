import { useEffect, useState } from 'react'

// 백그라운드 잡 폴링 + 재진입 복원 훅 — 심판·비디오가 같은 골격을 복사하며
// 이미 갈라졌다 (비디오만 idle 분기 누락). 종료 처리(onDone)만 각자 전달한다.
// 새로 연 화면에서 버튼이 '실행' 대기로 보이면 진행 중인 작업을 이중 실행하거나
// 죽은 줄 알기 때문에, 마운트 시 running이면 복원한다 (논블로킹).
export function useJob(projectId, fetchStatus, onFinish, interval = 1500, restoreFinished = false) {
  const [job, setJob] = useState(null)

  useEffect(() => {
    setJob(null) // 프로젝트 전환 시 이전 프로젝트 잡 표시 제거
    fetchStatus().then((s) => {
      if (s.status === 'running' || (restoreFinished && s.status !== 'idle')) setJob(s)
    }).catch(() => {})
  }, [projectId]) // eslint-disable-line

  useEffect(() => {
    if (job?.status !== 'running') return
    const t = setInterval(async () => {
      const s = await fetchStatus()
      setJob(s)
      if (s.status !== 'running') {
        clearInterval(t)
        onFinish(s)
      }
    }, interval)
    return () => clearInterval(t)
  }, [job?.status]) // eslint-disable-line

  return [job, setJob]
}

// 완료가 아닌 종료를 완료로 말하지 않는다 — 잡 공통 종료 메시지 규칙
export function jobEndMessage(s, label, fallback) {
  return s.status === 'failed' ? `${label} 실패: ${s.error}`
    : s.status === 'interrupted' ? `${label} 중단됨 (${s.done ?? 0}/${s.total ?? '?'} 처리) — ${s.error || '다시 실행하세요'}`
      : s.status === 'idle' ? `${label} 진행 상황을 잃었습니다 (서버 재시작?) — 다시 실행하세요`
        : s.advice || fallback
}

// 심판 결과 한 줄 요약 — 라벨 오류율과 다음 행동
export function qaSummary(r) {
  const rate = (r.estimated_label_error_rate * 100).toFixed(1)
  const taus = Object.entries(r.recommended_thresholds || {})
    .filter(([, v]) => v.tau != null).map(([c, v]) => `${c}≥${v.tau}`).join(' ')
  // 박스 헐거움은 객체 자체는 라벨돼 있어 오류율에 안 들어간다 — 따로 보여준다
  const loose = r.breakdown.loose_box ? `, 박스어긋남 ${r.breakdown.loose_box}` : ''
  return `심판 완료 · 라벨 ${r.labels_checked}개 검사 · 추정 오류율 ${rate}% ` +
    `(불일치 ${r.breakdown.class_mismatch}, 누락의심 ${r.breakdown.possible_missing_label}${loose}) ` +
    `→ "의심" 정렬로 상위부터 수정하세요` + (taus ? ` · 권장 임계값 ${taus}` : '')
}
