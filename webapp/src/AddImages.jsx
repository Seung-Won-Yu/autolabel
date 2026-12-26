import { useState } from 'react'
import { api } from './api'
import { jobEndMessage, useJob } from './jobs'
import { Icon } from './Icon'

export function UploadBox({ project, onUploaded, onMsg }) {
  const [busy, setBusy] = useState(false)
  return (
    <label className="upload">
      <Icon name="upload" /><span>{busy ? '업로드 중…' : '사진 올리기 — 끌어다 놓거나 눌러서 고르기'}</span>
      <input type="file" multiple accept="image/*" className="offscreen"
        onChange={async (e) => {
          if (!e.target.files.length) return
          setBusy(true)
          const files = [...e.target.files]
          const r = await api.uploadImages(project.id, files)
          e.target.value = ''
          setBusy(false)
          // 부분 실패를 조용히 넘기지 않는다 (드래그앤드롭 경로와 같은 규칙)
          if (r.failed?.length) {
            onMsg?.(`${r.saved.length}/${files.length}장 업로드 — 실패: ${r.failed.join(', ')}`, true)
          }
          onUploaded()
        }} />
    </label>
  )
}

// 비디오 → 프레임 추출 + SAM 3 전파 트래킹. 프레임은 일반 이미지로 등록되어
// 리뷰·학습·익스포트 레인을 그대로 탄다. 한 프레임에서 잡힌 객체가 메모리
// 전파로 이어지므로 영상 데이터는 라벨 비용이 "전 프레임"에서 "검수"로 준다.
export function VideoUpload({ project, onMsg, onDone }) {
  const [stride, setStride] = useState(5)
  const [job, setJob] = useJob(project.id, () => api.videoStatus(project.id), (s) => {
    onDone()
    onMsg(jobEndMessage(s, '비디오 처리', '비디오 처리 완료'), true)
  })

  const running = job?.status === 'running'
  // 클래스는 vupload — .upload를 쓰면 이미지 업로드 셀렉터(label.upload)와 겹친다
  return (
    <label className="vupload" title="mp4/mov 업로드 → 프레임 추출 → SAM 3가 첫 검출을 메모리 전파로 추적해 프레임별 초안 라벨 생성">
      {running
        ? <><Icon name="film" /><span>{job.phase === 'extract' ? '프레임 추출 중…' : `트래킹 중 ${job.done ?? 0}/${job.total ?? '?'}`}</span></>
        : <><Icon name="film" /><span>영상에서 가져오기</span><select aria-label="프레임 간격" value={stride} onClick={(e) => e.preventDefault()}
            onChange={(e) => setStride(+e.target.value)}>
            {[2, 5, 10, 15].map((s) => <option key={s} value={s}>{s}프레임마다</option>)}
          </select></>}
      <input type="file" accept="video/mp4,video/quicktime,video/*" className="offscreen" disabled={running}
        onChange={async (e) => {
          const f = e.target.files[0]
          e.target.value = ''
          if (!f) return
          try {
            setJob(await api.uploadVideo(project.id, f, stride))
          } catch (err) { onMsg(`비디오 업로드 실패: ${err.message}`, true) }
        }} />
    </label>
  )
}

// 대용량 데이터셋 연결 — 복사 없이 폴더 참조 + 기존 라벨 임포트
export function LinkImport({ project, onMsg, onDone }) {
  const [open, setOpen] = useState(false)
  const [imagesDir, setImagesDir] = useState('')
  const [labelsDir, setLabelsDir] = useState('')
  const [cocoJson, setCocoJson] = useState('')
  const [limit, setLimit] = useState('')
  const [requireClass, setRequireClass] = useState('')
  const [info, setInfo] = useState(null)
  // 5만 장 중 400장만 연결된 걸 "임포트 완료: 400장"으로 알리면 안 된다 —
  // 종료 메시지 규칙은 jobEndMessage가 공통 담당
  const [job, setJob] = useJob(project.id, () => api.importStatus(project.id), (s) => {
    onDone()
    const text = s.status === 'completed'
      ? `임포트 완료: ${s.done}장 연결됨` : jobEndMessage(s, '임포트', '임포트 완료')
    onMsg(text, s.status !== 'completed')
  }, 1000)

  return (
    <details className="card" open={open} onToggle={(e) => setOpen(e.target.open)}>
      <summary>기존 데이터셋 연결 (복사 없음)</summary>
      <div className="hint">이미 라벨이 있는 폴더를 그대로 연결합니다. 이미지는 복사되지 않아 디스크를 쓰지 않습니다.</div>
      <input aria-label="이미지 폴더 경로" spellCheck={false} placeholder="이미지 폴더 경로 (필수)" value={imagesDir}
        onChange={(e) => setImagesDir(e.target.value)} className="wide" />
      <input aria-label="YOLO 라벨 폴더" spellCheck={false} placeholder="YOLO 라벨 폴더 (선택)" value={labelsDir}
        onChange={(e) => setLabelsDir(e.target.value)} className="wide" />
      <input aria-label="COCO json 경로" spellCheck={false} placeholder="또는 COCO json 경로 (선택)" value={cocoJson}
        onChange={(e) => setCocoJson(e.target.value)} className="wide" />
      <div className="row">
        <input aria-label="최대 장수" inputMode="numeric" placeholder="최대 장수" value={limit} onChange={(e) => setLimit(e.target.value)} style={{ width: 80 }} />
        <input aria-label="이 클래스가 있는 사진만" placeholder="이 클래스 포함만" value={requireClass}
          onChange={(e) => setRequireClass(e.target.value)} style={{ flex: 1, minWidth: 80 }} />
      </div>
      <div className="row">
        <button onClick={async () => {
          const r = await api.importPreview({
            images_dir: imagesDir, labels_dir: labelsDir || undefined,
            coco_json: cocoJson || undefined,
          })
          setInfo(r)
          if (r.error) onMsg(r.error)
        }}>미리보기</button>
        <button className="primary" disabled={!imagesDir || job?.status === 'running'}
          onClick={async () => {
            const body = {
              images_dir: imagesDir, labels_dir: labelsDir || undefined,
              coco_json: cocoJson || undefined,
              class_names: project.ontology.map((c) => c.name),
              limit: limit ? +limit : undefined,
              require_class: requireClass || undefined,
            }
            setJob(await api.importDataset(project.id, body))
            onMsg('임포트 시작 — 진행률은 아래에 표시됩니다')
          }}>
          {job?.status === 'running' ? `연결 중 ${job.done}/${job.total}` : '연결 임포트'}
        </button>
      </div>
      {info && !info.error && (
        <div className="hint">
          이미지 <b>{info.images}</b>장 · 형식 <b>{info.format}</b>
          {info.classes && <> · 클래스 {info.classes.join(', ')}</>}
          {info.class_ids && <> · 클래스 id {info.class_ids.slice(0, 12).join(',')}{info.class_ids.length > 12 ? '…' : ''}</>}
          {info.format === 'yolo' && <><br />YOLO 라벨은 <b>왼쪽 클래스 목록 순서</b>대로 id가 매핑됩니다 (0번=첫 클래스)</>}
        </div>
      )}
    </details>
  )
}
