import { useEffect, useState } from 'react'
import { api } from './api'
import { modelQuality, rankedClassMetrics } from './modelQuality'
import { metric } from './training'

// Colab 결과를 후보로 검증한 뒤 사용자가 별도로 적용한다.
export function ModelImport({ pid, onMsg, onChanged }) {
  const [path, setPath] = useState('')
  const [file, setFile] = useState(null)
  const [candidate, setCandidate] = useState(null)
  const [busy, setBusy] = useState(false)
  const quality = candidate
    ? modelQuality({ meta: { quality_status: candidate.quality_status } }) : null
  const classRows = rankedClassMetrics(candidate?.class_metrics)
  const acceptCandidate = async (load) => {
    setBusy(true)
    try {
      const result = await load()
      setCandidate(result)
      onMsg(`모델 후보 등록 · ${result.quality_reason}`, result.quality_status !== 'verified')
      await onChanged?.()
    } catch (e) { onMsg(`모델 가져오기 실패: ${e.message}`, true) }
    finally { setBusy(false) }
  }
  return (
    <div className="model-import">
      <div className="model-import-title"><b>3. Colab 결과 가져오기</b><small>등록 후 검증 결과를 보고 적용합니다</small></div>
      <div className="row model-file-row">
        <input className="model-file-input" aria-label="Colab 모델 번들 파일" type="file"
          accept=".zip,.pt" onChange={(e) => { setFile(e.target.files?.[0] || null); setCandidate(null) }} />
        <button disabled={!file || busy}
          onClick={() => acceptCandidate(() => api.importModelFile(pid, file))}>
          {busy ? '검증 중…' : '선택 파일 검증'}</button>
      </div>
      <div className="hint">Colab에서 받은 <code>autolabel-model.zip</code>을 선택하세요. 기존 .pt는 성능표가 없어 검증 필요 후보로만 등록됩니다.</div>
      <details className="model-path-import">
        <summary>로컬 경로 직접 입력</summary>
        <div className="row">
          <input aria-label="Colab 모델 번들 경로" placeholder="/Users/.../autolabel-model.zip"
            value={path} onChange={(e) => { setPath(e.target.value); setCandidate(null) }} />
          <button disabled={!path.trim() || busy}
            onClick={() => acceptCandidate(() => api.importModel(pid, { path: path.trim() }))}>
            경로 검증</button>
        </div>
      </details>
      {candidate && (
        <div className={`model-candidate model-${quality.tone}`} role="status">
          <div className="model-candidate-head"><b>{quality.label}</b><span>후보 #{candidate.id}</span></div>
          <div>{candidate.quality_reason}</div>
          <div className="model-candidate-metrics">
            <span>val mAP50 <b>{metric(candidate.metrics?.val_map50)}</b></span>
            <span>test mAP50 <b>{metric(candidate.metrics?.test_map50)}</b></span>
            <span>분할 <b>{candidate.split_counts?.train}/{candidate.split_counts?.val}/{candidate.split_counts?.test}</b></span>
          </div>
          {classRows.length > 0 && <div className="model-class-metrics">
            <small>클래스별 test mAP50 · 낮은 순</small>
            <div>{classRows.map((row) => <span key={row.name}
              className={row.test_map50 < 0.1 ? 'weak' : ''}>
              <b>{row.name}</b><strong>{metric(row.test_map50)}</strong>
              <em>{row.test_instances}개 결함</em>
            </span>)}</div>
          </div>}
          {quality.usable ? (
            <button className="primary" disabled={candidate.active} onClick={async () => {
              try {
                await api.activateModel(pid, candidate.id)
                setCandidate({ ...candidate, active: true })
                await onChanged?.()
                onMsg(`${quality.label} #${candidate.id}을 오토라벨에 적용했습니다`)
              } catch (e) { onMsg(`모델 적용 실패: ${e.message}`, true) }
            }}>{candidate.active ? '✓ 적용됨' : '이 후보를 오토라벨에 적용'}</button>
          ) : <div className="model-blocked">적용 차단 · 라벨을 보강해 Colab 학습을 다시 실행하세요</div>}
        </div>
      )}
    </div>
  )
}

// 학습 라운드별 성능 추이 + 롤백
export function ModelHistory({ pid, refreshKey, onMsg, onChanged }) {
  const [models, setModels] = useState([])
  const [open, setOpen] = useState(false)
  useEffect(() => {
    if (open) api.listModels(pid).then(setModels).catch(() => {})
  }, [open, pid, refreshKey])
  if (!open) {
    return <button style={{ marginTop: 6, fontSize: 12, padding: '2px 8px' }}
      onClick={() => setOpen(true)}>학습 이력 보기</button>
  }
  const best = Math.max(...models.map((m) => m.test_map50 || m.map50 || 0), 0.001)
  const curve = models.filter((m) => m.test_map50 != null)
    .sort((a, b) => a.train_images - b.train_images)
  return (
    <div style={{ marginTop: 8 }}>
      <div className="panel-title">학습 이력 ({models.length})</div>
      <div className="hint">막대 = 홀드아웃 성능(학습·게이트에 안 쓴 데이터 기준)</div>
      {models.map((m) => {
        const quality = modelQuality(m)
        return <div key={m.id} className="row model-history-row">
          <div style={{ width: 56, height: 8, background: 'var(--bg3)', borderRadius: 4 }}>
            <div style={{ width: `${((m.test_map50 ?? m.map50 ?? 0) / best) * 100}%`,
              height: '100%', background: m.active ? 'var(--ok)' : '#4a5560',
              borderRadius: 4 }} />
          </div>
          <span style={{ minWidth: 40 }} title="홀드아웃 mAP50">
            {m.test_map50?.toFixed(3) ?? '—'}
          </span>
          <span className="hint" style={{ margin: 0 }} title="게이트용 val mAP50">
            (val {m.map50?.toFixed(2) ?? '—'})
          </span>
          <span className="hint" style={{ margin: 0 }}>{m.train_images}장</span>
          <span className={`model-quality-badge model-${quality.tone}`}>{quality.label}</span>
          {m.active
            ? <span className={quality.usable ? 'ok-text' : 'warn-text'}>● 사용 중</span>
            : <button className="model-use" disabled={!quality.usable}
                title={quality.usable ? '이 후보를 오토라벨 모델로 적용합니다' : (m.meta?.quality_reason || quality.label)}
                onClick={async () => {
                  try {
                    await api.activateModel(pid, m.id)
                    setModels(await api.listModels(pid))
                    await onChanged?.()
                    onMsg(`모델 #${m.id}로 전환 (홀드아웃 ${m.test_map50?.toFixed(3) ?? '—'})`)
                  } catch (e) { onMsg(`모델 적용 실패: ${e.message}`, true) }
                }}>{quality.usable ? '사용' : '차단'}</button>}
        </div>
      })}
      {curve.length >= 2 && (
        <div className="hint" style={{ marginTop: 6 }}>
          데이터 효율: {curve.map((m) => `${m.train_images}장→${m.test_map50.toFixed(2)}`).join(' · ')}
          <br />
          {(() => {
            const a = curve[curve.length - 2], b = curve[curve.length - 1]
            const gain = (b.test_map50 - a.test_map50) / Math.max(b.train_images - a.train_images, 1) * 100
            return gain > 0.05
              ? `100장 추가당 약 +${(gain * 100).toFixed(1)}%p — 더 라벨할 가치가 있습니다`
              : '최근 구간에서 이득이 작습니다 — 라벨 양보다 품질·다양성을 보세요'
          })()}
        </div>
      )}
      <button style={{ marginTop: 4, fontSize: 12, padding: '2px 8px' }}
        onClick={() => setOpen(false)}>닫기</button>
    </div>
  )
}
