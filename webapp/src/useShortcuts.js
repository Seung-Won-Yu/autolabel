import { useEffect } from 'react'

// 검수 단축키. locked는 표본 검수처럼 승인·거부를 막아야 할 때다.
export function useShortcuts({ session, ontology, locked, pickClass, setTool, showHelp, setShowHelp }) {
  const { anns, selectedId, select, edit } = session
  useEffect(() => {
    const h = (e) => {
      // SELECT도 제외한다 — 클래스 드롭다운을 열고 화살표로 고르는 중이면
      // 그 입력이지 박스 미세조정이 아니다
      if (e.target.closest?.('dialog') || ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return
      if ((e.metaKey || e.ctrlKey) && (e.key === 'z' || e.key === 'Z')) { e.preventDefault(); session.undo(); return }
      if (e.key === 'Escape') {
        if (showHelp) setShowHelp(false)
        else if (selectedId) select(null)  // 선택 해제 = 화살표를 이미지 이동으로 되돌림
        return
      }
      // 박스를 선택한 상태의 화살표는 박스 미세조정이다 (Shift로 10px).
      // 마우스로는 1px을 맞출 수 없어 박스가 늘 어긋난다.
      const NUDGE = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }
      if (selectedId && NUDGE[e.key]) {
        e.preventDefault()
        const [dx, dy] = NUDGE[e.key]
        const step = e.shiftKey ? 10 : 1
        edit(anns.map((a) => (a._key === selectedId
          ? { ...a, bbox: [a.bbox[0] + dx * step, a.bbox[1] + dy * step, a.bbox[2], a.bbox[3]],
            source: 'human' }
          : a)))
        return
      }
      if (e.key === 'ArrowRight') session.move(1)
      else if (e.key === 'ArrowLeft') session.move(-1)
      else if ((e.key === 'a' || e.key === 'A') && !locked) session.decide('approved')
      else if ((e.key === 'x' || e.key === 'X') && !locked) session.decide('rejected')
      else if (e.key === 'Delete' || e.key === 'Backspace') {
        if (selectedId) { edit(anns.filter((a) => a._key !== selectedId)); select(null) }
      } else if (e.key === 's' || e.key === 'S') session.save()
      else if (e.key === 'b' || e.key === 'B') setTool('box')
      else if (e.key === 'm' || e.key === 'M') setTool('sam')
      else if (e.key === 'e' || e.key === 'E') setTool('ex')
      else if (e.key === '?') setShowHelp((v) => !v)
      else if (/^[1-9]$/.test(e.key)) {
        const cls = ontology?.[+e.key - 1]?.name
        if (cls) pickClass(cls)
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  })
}
