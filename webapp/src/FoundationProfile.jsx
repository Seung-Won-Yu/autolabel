import { useEffect, useRef, useState } from 'react'
import { api } from './api'
import './foundationProfile.css'

const engines = { sam3: 'SAM 3', gdino: 'Grounding DINO' }
const choices = { ...engines, ensemble: '두 모델 병행', comparing: '표본 부족' }

function scoreText(value, denominator) {
  return denominator ? (value * 100).toFixed(1) + '%' : '—'
}

function summary(profile, hasStudent) {
  if (hasStudent) return '현재 전용 모델이 우선입니다. 이전 기반 모델의 검수 결과만 표시합니다.'
  if (!profile.comparison_images) return '두 모델로 전체 오토라벨을 실행하고 결과를 승인하면 비교가 시작됩니다.'
  if (profile.remaining_images) return `비교한 사진 중 ${profile.remaining_images}장을 더 승인하면 종류별 추천을 확인할 수 있습니다.`
  if (profile.status === 'learning') return `종류별로 승인 박스 ${profile.required_instances}개 이상이 필요합니다.`
  if (profile.comparison_images < profile.seed_target) return `우선 ${profile.seed_target}장까지 두 모델을 비교한 후 종류별 추천을 적용합니다.`
  return '다음 배치부터 종류별로 모델을 고릅니다. 표본이 부족하면 두 모델을 유지합니다.'
}

function Comparison({ profile, hasStudent }) {
  const { totals, classes, reviewed_images: reviewed } = profile
  return (
    <>
      <p className="fp-guide">{summary(profile, hasStudent)}</p>
      <div className="fp-sample">
        <strong>비교 대상 {profile.comparison_images}장</strong>
        <span>승인 {reviewed}장 · 승인 박스 {classes.reduce((n, c) => n + c.support, 0)}개</span>
      </div>
      {reviewed > 0 && (
        <>
          <table className="fp-scores">
            <caption>승인 라벨과 모델 초안 비교</caption>
            <thead><tr><th scope="col">검수 지표</th><th scope="col">SAM 3</th><th scope="col">Grounding DINO</th></tr></thead>
            <tbody>
              {[
                ['일치', s => s.tp], ['오탐', s => s.fp], ['누락', s => s.fn],
                ['정밀도', s => scoreText(s.precision, s.tp + s.fp)],
                ['재현율', s => scoreText(s.recall, s.tp + s.fn)],
                ['검수 부담 점수', s => s.review_cost],
              ].map(([label, get]) => (
                <tr key={label}><th scope="row">{label}</th>
                  <td>{get(totals.sam3)}</td><td>{get(totals.gdino)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="fp-note">같은 종류의 박스를 겹침 비율(IoU) {profile.match_iou} 이상에서 일대일로 비교합니다.
            검수 부담은 오탐 1점, 누락 {profile.missing_box_cost}점의 합입니다. 낮을수록 유리하며 작업 시간이나 독립 평가 점수가 아닙니다.</p>
          <table className="fp-scores">
            <caption>종류별 검수 부담과 추천</caption>
            <thead><tr><th scope="col">종류</th><th scope="col">승인</th>
              <th scope="col">SAM 3</th><th scope="col">DINO</th><th scope="col">추천</th></tr></thead>
            <tbody>
              {classes.map(c => (
                <tr key={c.name}><th scope="row">{c.name}</th><td>{c.support}</td>
                  <td>{c.sam3.review_cost}</td><td>{c.gdino.review_cost}</td>
                  <td className={c.selection !== 'comparing' ? 'fp-choice' : ''}>{choices[c.selection]}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="fp-note">비교 승인 {profile.required_images}장 이상, 해당 종류의 승인 박스 {profile.required_instances}개 이상에서 두 점수의 차이가
            {' '}{profile.min_saving}점 이상이고 높은 점수의 {Math.round(profile.min_saving_ratio * 100)}% 이상이면 한 모델을 추천합니다. 그 외에는 두 모델을 병행합니다.</p>
        </>
      )}
      <details className="fp-note">
        <summary>어떤 이미지가 비교에서 빠지나요?</summary>
        <p>현재 클래스·프롬프트·검출 기준으로 두 모델이 같은 대상을 모두 검색한 배치만 셉니다. 개별 미리보기, 한 모델만 실행된 결과, 종류별로 분담한 사진, 비교 조건을 확인할 수 없는 이전 기록은 제외합니다. 지표에는 이 중 승인 상태인 사진만 포함됩니다.</p>
      </details>
    </>
  )
}

export default function FoundationProfile({ projectId, approved, jobStatus, hasStudent, ontologyRevision }) {
  const dialog = useRef(null)
  const [profile, setProfile] = useState(null)
  const [loading, setLoading] = useState(true)
  const [failed, setFailed] = useState(false)
  const [revision, setRevision] = useState(0)
  const refresh = () => setRevision(n => n + 1)

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setFailed(false)
    api.foundationProfile(projectId)
      .then(result => { if (!cancelled) setProfile(result) })
      .catch(() => { if (!cancelled) setFailed(true) })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [projectId, approved, jobStatus, ontologyRevision, revision])

  return (
    <>
      <button className="fp-open" aria-haspopup="dialog" onClick={() => { refresh(); dialog.current.showModal() }}>
        <span>기반 모델 비교</span>
        <small>{failed ? '다시 시도' : profile ? `교차 승인 ${profile.reviewed_images}장` : '확인 중'}</small>
        <span aria-hidden="true">›</span>
      </button>
      <dialog className="fp-dialog" ref={dialog} aria-labelledby="fp-title">
        <header>
          <h2 id="fp-title">기반 모델 비교</h2>
          <button onClick={() => dialog.current.close()}>닫기</button>
        </header>
        <div className="fp-body" aria-busy={loading}>
          {loading ? <p role="status">검수 결과를 불러오는 중입니다.</p>
            : failed ? <p role="alert">검수 결과를 불러오지 못했습니다. <button onClick={refresh}>다시 시도</button></p>
              : <Comparison profile={profile} hasStudent={hasStudent} />}
        </div>
      </dialog>
    </>
  )
}
