import { useCallback, useEffect, useState } from 'react'
import { createTiming, lastTiming, rememberTiming } from './timing'

// 검수 시간 측정 — 첫 화면에서 예약하고, 프로젝트를 여는 순간 시작한다.
export function useTiming() {
  const [plan, setPlan] = useState(null)
  const [run, setRun] = useState(null)
  const [report, setReport] = useState(lastTiming)
  const [done, setDone] = useState(false)
  const finish = useCallback(reason => {
    const result = rememberTiming(run, reason)
    if (result) {
      setReport(result)
      setDone(true)
    }
    setRun(null)
  }, [run])
  useEffect(() => {
    if (!run) return
    const leave = () => finish('page_left')
    window.addEventListener('pagehide', leave)
    return () => window.removeEventListener('pagehide', leave)
  }, [run, finish])
  const start = () => {
    setRun(plan ? createTiming(plan) : null)
    setDone(false)
    setPlan(null)
  }
  return { plan, setPlan, run, report, done, hide: () => setDone(false), start, finish }
}
