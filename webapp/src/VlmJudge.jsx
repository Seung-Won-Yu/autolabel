import { useEffect, useState } from 'react'
import { api } from './api'
import { jobEndMessage, useJob } from './jobs'

// VLM 문맥 심판 — 외형이 아니라 "기준"으로 판정해야 하는 라벨용.
// 검출 모델은 어디 있는지만 안다. "이 차가 사고 차량인가" 같은 문맥 판정은
// 기준 텍스트를 읽고 이미지를 보는 VLM이 예비 판정하고, 사람은 위반·불확실만
// 확인한다 — 리뷰가 전수 판독에서 예외 확인으로 바뀐다.
export function VlmJudge({ project, setProject, onMsg, onDone }) {
  const [rubric, setRubric] = useState(project.rubric || '')
  const [saved, setSaved] = useState(true)
  const [job, setJob] = useJob(project.id, () => api.vlmStatus(project.id), (s) => {
    onDone()
    onMsg(jobEndMessage(s, '문맥 심판', '문맥 심판 완료'), true)
  })

  useEffect(() => { setRubric(project.rubric || ''); setSaved(true) }, [project.id]) // eslint-disable-line

  return (
    <div className="card">
      <div className="panel-title">🧑‍⚖️ 문맥 심판 (VLM)</div>
      <div className="hint">
        외형만으로 판정할 수 없는 라벨용. 판정 기준을 글로 쓰면 VLM이 박스마다
        부합✓/위반✗/불확실? + 근거를 달아줍니다 — 위반·불확실만 확인하세요.
        같은 기준 재실행은 캐시를 써서 비용이 없습니다.
      </div>
      <textarea value={rubric} rows={4} style={{ width: '100%' }}
        placeholder={'판정 기준을 서술하세요. 예:\n- 파손·충돌 흔적이 있거나 사고 현장에 정차한 차량만 accident_vehicle\n- 단순 주행·주차 중인 차량은 제외'}
        onChange={(e) => { setRubric(e.target.value); setSaved(false) }} />
      <div className="row">
        <button disabled={saved} onClick={async () => {
          await api.saveRubric(project.id, rubric)
          setProject({ ...project, rubric })
          setSaved(true)
          onMsg('판정 기준 저장됨')
        }}>기준 저장</button>
        <button className="primary"
          disabled={job?.status === 'running' || !rubric.trim()}
          title="리뷰 대기(prelabeled) 이미지의 모든 박스를 기준으로 판정합니다"
          onClick={async () => {
            try {
              // 화면의 기준과 판정에 쓰이는 기준이 어긋나면 안 된다 — 미저장이면
              // 먼저 저장한다 (수정해놓고 옛 기준으로 판정되는 사고 방지)
              if (!saved) {
                await api.saveRubric(project.id, rubric)
                setProject({ ...project, rubric })
                setSaved(true)
              }
              const s = await api.vlmJudge(project.id)
              setJob(s)
              if (s.status !== 'running') onMsg(s.advice || '판정할 이미지가 없습니다')
            } catch (e) {
              onMsg(`문맥 심판 시작 실패: ${e.message}${e.message.includes('503')
                ? ' — VLM 제공자 없음 (Claude Code CLI 설치=구독으로 무료, 또는 ANTHROPIC_API_KEY, 또는 Ollama)' : ''}`, true)
            }
          }}>
          {job?.status === 'running'
            ? `심판 중 — 박스 ${job.done_boxes ?? 0}/${job.total_boxes ?? '?'} (이미지 ${job.done ?? 0}/${job.total})`
            : '▶ 문맥 심판 실행'}
        </button>
      </div>
    </div>
  )
}
