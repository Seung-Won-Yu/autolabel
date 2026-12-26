// 화면에서 쓰는 아이콘 — 16×16, 선 굵기 1.5 한 벌. 이모지와 특수문자는 기기마다
// 크기와 색이 달라 버튼 높이와 정렬이 흔들렸다.
const PATHS = {
  check: <path d="m3 8.5 3.2 3.2L13 4.8" />,
  x: <path d="m4 4 8 8M12 4l-8 8" />,
  back: <path d="M9.8 3.5 5.3 8l4.5 4.5" />,
  next: <path d="M6.2 3.5 10.7 8l-4.5 4.5" />,
  plus: <path d="M8 3.2v9.6M3.2 8h9.6" />,
  upload: <path d="M8 10.5V2.8M4.9 5.7 8 2.6l3.1 3.1M2.8 10.2v2.3c0 .6.4 1 1 1h8.4c.6 0 1-.4 1-1v-2.3" />,
  film: <><rect x="2.2" y="3" width="11.6" height="10" rx="1.2" /><path d="M5.2 3v10M10.8 3v10M2.2 8h11.6" /></>,
  box: <rect x="2.8" y="3.6" width="10.4" height="8.8" rx=".8" />,
  mask: <><path d="M7.2 13.2c-2.8.3-4.7-1.5-4.4-4 .2-2 1.8-2.6 2.4-4.1.6-1.6 2.4-2.8 4.6-2 1.9.7 3 2.4 2.9 4.3" /><path d="m8.4 8.4 5 1.9-2.1 1-1 2.1z" /></>,
  similar: <><rect x="2.4" y="2.4" width="6.4" height="6.4" rx=".8" /><path d="M7.2 11.4v1.2c0 .6.4 1 1 1h4.4c.6 0 1-.4 1-1V8.2c0-.6-.4-1-1-1h-1.2" /></>,
  search: <><circle cx="7" cy="7" r="4.2" /><path d="m10.2 10.2 3.2 3.2" /></>,
  warn: <><path d="M8 2.8 14 13H2z" /><path d="M8 6.6v3M8 11.3v.1" /></>,
  eye: <><path d="M1.8 8S4 3.9 8 3.9 14.2 8 14.2 8 12 12.1 8 12.1 1.8 8 1.8 8Z" /><circle cx="8" cy="8" r="1.8" /></>,
  eyeOff: <path d="M3.9 5.2C2.5 6.4 1.8 8 1.8 8S4 12.1 8 12.1c1 0 1.9-.3 2.7-.6M6.4 4.1c.5-.1 1-.2 1.6-.2 4 0 6.2 4.1 6.2 4.1s-.5 1-1.5 2M2.6 2.6l10.8 10.8" />,
}

export function Icon({ name, size = 16 }) {
  return (
    <svg className="icon" width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor"
      strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{PATHS[name]}</svg>
  )
}

const STATUS = { unlabeled: '미라벨', prelabeled: '리뷰 대기', approved: '승인', rejected: '거부' }

/** 사진의 검수 상태 — 색을 구분하지 못해도 모양으로 읽힌다. */
export function StatusIcon({ status }) {
  return (
    <svg className={`icon status ${status}`} width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="currentColor"
      strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" role="img" aria-label={STATUS[status] || status}>
      <circle cx="7" cy="7" r="5.6" />
      {status === 'prelabeled' && <path d="M7 1.4a5.6 5.6 0 0 1 0 11.2z" fill="currentColor" stroke="none" />}
      {status === 'approved' && <path d="m4.5 7.2 1.8 1.8 3.3-3.8" />}
      {status === 'rejected' && <path d="m5 5 4 4M9 5 5 9" />}
    </svg>
  )
}
