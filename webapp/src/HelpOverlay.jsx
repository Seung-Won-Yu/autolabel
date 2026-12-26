import { useEffect, useRef } from 'react'

export function HelpOverlay({ onClose }) {
  const dialogRef = useRef(null)
  const returnFocus = useRef(document.activeElement)
  useEffect(() => {
    const dialog = dialogRef.current
    const focusTarget = returnFocus.current
    dialog?.focus()
    const trap = (e) => {
      if (e.key !== 'Tab' || !dialog) return
      const focusable = [...dialog.querySelectorAll('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])')]
        .filter((el) => !el.disabled)
      if (!focusable.length) return
      const first = focusable[0], last = focusable[focusable.length - 1]
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus() }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus() }
    }
    dialog?.addEventListener('keydown', trap)
    return () => {
      dialog?.removeEventListener('keydown', trap)
      focusTarget?.focus?.()
    }
  }, [])
  const keys = [
    ['A / X', '승인 / 거부 후 다음 이미지'], ['← →', '이미지 이동'],
    ['B / M / E', '박스 / SAM 클릭 / 예시 찾기'], ['1~9', '클래스 선택 (박스 선택 중이면 재할당)'],
    ['Del', '선택 박스 삭제'], ['Cmd+Z', '실행 취소'], ['S', '저장'],
    ['박스 선택 중 ← →↑↓', '박스 1px 이동 (Shift로 10px)'], ['Esc', '선택 해제'],
    ['SAM: 클릭', '새 객체 (이전 자동 확정)'], ['SAM: Shift+클릭', '현재 객체 정제(포함)'],
    ['SAM: 우클릭', '제외 포인트'], ['SAM: Enter / Esc', '확정 / 취소'],
    ['휠 / Alt+드래그', '줌 / 팬'], ['+ / − / 0', '확대 / 축소 / 화면에 맞춤'],
    ['목록: Shift+클릭', '범위 선택'], ['목록: ⌘/Ctrl+클릭', '하나씩 추가·해제 → 일괄 승인'],
  ]
  return (
    <div className="overlay" onClick={onClose}>
      <div className="help" role="dialog" aria-modal="true" aria-labelledby="help-title"
        tabIndex={-1} ref={dialogRef} onClick={(e) => e.stopPropagation()}>
        <div className="panel-title" id="help-title">단축키</div>
        <table><tbody>
          {keys.map(([k, v]) => <tr key={k}><td><kbd>{k}</kbd></td><td>{v}</td></tr>)}
        </tbody></table>
        <button onClick={onClose}>닫기 (Esc)</button>
      </div>
    </div>
  )
}
