import { api, classColor } from './api'
import { mergeAutolabelDrafts } from './autolabel'
import { Icon } from './Icon'

export function Toolbar({ project, session, trainInfo, tool, setTool, activeClass, pickClass, locked,
  recallMode, setRecallMode, sam3Only, draftOptions, clearCandidates, setSuggest, setMsg }) {
  const { current, clock } = session
  // 초안도 라벨도 없는 첫 사진에서는 왼쪽의 '전체 오토라벨 실행'이 먼저다
  const deciding = current && current.status !== 'approved' && (session.anns.length > 0 || current.status !== 'unlabeled')
  return (
      <div className="toolbar">
        <div className="classes">
        {project.ontology.map((c, i) => (
          <button key={c.name}
            className={`cls ${activeClass === c.name ? 'active' : ''}`}
            style={{ '--c': classColor(project.ontology, c.name) }}
            onClick={() => pickClass(c.name)}>
            <i /><kbd>{i + 1}</kbd>{c.name}
          </button>
        ))}
        </div>
        <div className="seg" role="group" aria-label="그리기 도구">
          <button className={tool === 'box' ? 'active' : ''} onClick={() => setTool('box')} aria-pressed={tool === 'box'} title="드래그로 박스 (B)"><Icon name="box" />박스</button>
          <button className={tool === 'sam' ? 'active' : ''} onClick={() => setTool('sam')} aria-pressed={tool === 'sam'} title="클릭으로 마스크 (M)"><Icon name="mask" />SAM</button>
          <button className={tool === 'ex' ? 'active' : ''} onClick={() => setTool('ex')} aria-pressed={tool === 'ex'} title="예시 박스 → 유사 객체 전부 (E)"><Icon name="similar" />예시</button>
        </div>
        <div className="acts">
        {trainInfo.active_model && !sam3Only && (
          <button className={recallMode ? 'active' : ''} aria-pressed={recallMode}
            title="낮은 후보 임계값(0.10)+증강 추론으로 누락을 줄입니다. 후보와 검수량은 늘고 속도는 느려집니다. 자동 승인 기준은 바뀌지 않습니다."
            onClick={() => setRecallMode((v) => !v)}>
            누락 최소화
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
          if (!session.isLive(clock)) {
            return setMsg('이미지를 이동해 오토라벨 결과를 버렸습니다 — 그 이미지에서 다시 실행하세요', true)
          }
          const merged = mergeAutolabelDrafts(
            session.latest(),
            r.detections.map((d, i) => ({
              ...d, _key: `auto-${Date.now()}-${i}`, source: 'model',
            })))
          session.edit(merged.annotations, true)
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
              clearCandidates()
              const r = await clock.track(() => api.suggestions(iid))
              // 응답 대기 중 이미지를 옮겼으면 버린다 — 다른 이미지 위에
              // 엉뚱한 점선 제안이 뜬다
              if (!session.isLive(clock)) return
              setSuggest(r.missing_labels)
              setMsg(r.missing_labels.length
                ? `누락 의심 ${r.missing_labels.length}개 — 점선 박스 클릭하면 라벨로 추가됩니다`
                : '누락 의심 없음 — 라벨이 모델과 일치합니다')
            }}>누락 찾기</button>
        )}
        </div>
        <div className="acts">
        <button className={deciding ? 'primary' : ''} disabled={locked} onClick={() => session.decide('approved')}
          title={locked ? '표본 검수 중에는 왼쪽의 정상/오류 판정을 사용하세요' : '승인 후 다음 (A)'}>승인<kbd aria-hidden="true">A</kbd></button>
        <button disabled={locked} onClick={() => session.decide('rejected')}
          title={locked ? '표본 검수 중에는 왼쪽의 정상/오류 판정을 사용하세요' : '거부 후 다음 (X)'}>거부<kbd aria-hidden="true">X</kbd></button>
        </div>
      </div>
  )
}

/** 지금 든 도구를 쓰는 법 — 매번 읽는 글이 아니라 사진 아래에 둔다. */
export function ToolHint({ tool }) {
  return (
      <div className="toolhint">
        {tool === 'box' && <>드래그로 박스를 그립니다 · 박스 클릭=선택 후 이동/크기조절 · <kbd>1~9</kbd>로 클래스 변경 · <kbd>Del</kbd> 삭제</>}
        {tool === 'sam' && <>객체를 클릭하면 마스크가 생깁니다 · 클릭=다음 객체(이전 확정) · <kbd>Shift</kbd>+클릭=현재 객체 넓히기 · 우클릭=빼기 · <kbd>Enter</kbd> 확정</>}
        {tool === 'ex' && <>찾고 싶은 객체 하나에 박스를 그리면, 같은 이미지에서 <b>닮은 것을 모두</b> 찾아줍니다 (텍스트로 부르기 어려운 객체용)</>}
      </div>
  )
}
