import { useState } from 'react'
import { api } from './api'
import { Icon } from './Icon'

export function ProjectPicker({ projects, onOpen, onDeleted }) {
  const [name, setName] = useState('')
  return (
    <div>
      <div className="newproject">
        <input aria-label="새 프로젝트 이름" autoComplete="off" placeholder="새 프로젝트 이름" value={name} onChange={(e) => setName(e.target.value)}
          onKeyDown={async (e) => {
            // 만들었으면 바로 들어간다 — 목록에서 방금 만든 걸 또 찾아 누르게 하지 않기
            if (e.key === 'Enter' && name.trim()) { const p = await api.createProject(name.trim(), []); setName(''); onOpen(p) }
          }} />
        <button className="primary" onClick={async () => {
          if (!name.trim()) return
          const p = await api.createProject(name.trim(), [])
          setName(''); onOpen(p)
        }}>생성</button>
      </div>
      {!projects.length && <p className="hint">아직 프로젝트가 없습니다. 이름을 적고 생성을 누르세요.</p>}
      <ul className="plist">
        {projects.map((p) => (
          <li key={p.id}>
            <button className="open" onClick={() => onOpen(p)}>
              <b>{p.name}</b> <small>{p.image_count ?? 0}장{p.approved_count > 0 ? ` · ${p.approved_count}장 승인` : ''}</small>
            </button>
            <button className="x rowdel" aria-label={`${p.name} 삭제`} title="프로젝트 삭제"
              onClick={async () => {
                if (!confirm(`프로젝트 "${p.name}" 삭제? 이미지·라벨·모델 기록이 모두 지워집니다.`)) return
                await api.deleteProject(p.id)
                onDeleted()
              }}><Icon name="x" size={14} /></button>
          </li>
        ))}
      </ul>
    </div>
  )
}
