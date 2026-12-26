const key = 'autolabel:review-timing:last'

export function rememberTiming(run, reason) {
  const report = run?.stop(reason)
  if (!report) return
  try { sessionStorage.setItem(key, JSON.stringify(report)) }
  catch { report.unsaved = true }
  return report
}

export function lastTiming() {
  try { return JSON.parse(sessionStorage.getItem(key)) }
  catch { return null }
}

// All timestamps are offsets on one monotonic clock, excluding explicit breaks.
// Search, model initialization and edits are intervals inside it, never extra cost.
export function createTiming({ source, phase, mode, prefetch = false }, now = () => performance.now()) {
  const visits = []
  let origin, pausedAt, current, ended
  let excluded = 0
  const at = () => origin == null ? 0 : Math.round((pausedAt ?? now()) - origin - excluded)
  function resume() {
    if (pausedAt == null) return
    excluded += now() - pausedAt
    pausedAt = undefined
  }
  function open(id) {
    if (ended) return
    origin ??= now()
    const row = { id, open_ms: at(), searches: [], saves: [] }
    visits.push(row)
    let pending
    function close(reason) {
      if (row.end) return
      pending?.cancel()
      row.end = reason
      row.end_ms = at()
    }
    function ready() {
      if (row.end) return
      row.ready_ms ??= at()
      pending?.display()
    }
    function search(selected) {
      if (row.end) return
      pending?.cancel()
      const entry = { mode: selected, start_ms: at() }
      row.searches.push(entry)
      let result
      const finish = (outcome, data) => {
        if (entry.outcome) return
        Object.assign(entry, data, { outcome, end_ms: at() })
      }
      const task = {
        cancel: () => finish('cancelled'),
        // A response is not usable until both the canvas and the result have rendered.
        display(data) {
          if (data) result = data
          if (result && row.ready_ms != null) finish(result.outcome, result)
        },
      }
      pending = task
      return task
    }
    const visit = {
      enter() {
        current?.close('left')
        current = visit
      },
      close, ready, search,
      edit() {
        if (!row.end) row.edit_ms ??= at()
      },
      save(status, counts) {
        if (ended || row.end) return
        const save = { status, request_ms: at(), counts }
        row.saves.push(save)
        return outcome => {
          if (ended || save.outcome) return
          save.outcome = outcome
          save.end_ms = at()
          if (outcome === 'saved') close(status)
        }
      },
    }
    return visit
  }
  return {
    source, phase, mode, prefetch, open,
    undo(id) {
      if (ended) return
      const last = visits.findLast(v => v.id === id && v.undone_ms == null && ['approved', 'rejected'].includes(v.end))
      if (last) last.undone_ms = at()
    },
    get saving() { return visits.some(v => v.saves.some(s => !s.outcome)) },
    pause() { if (!ended && origin != null) pausedAt ??= now() },
    resume,
    stop(reason) {
      if (ended) return
      resume()
      current?.close(reason)
      for (const v of visits) {
        if (!v.end) { v.end = 'cancelled'; v.end_ms = at() }
        for (const save of v.saves) {
          if (!save.outcome) save.outcome = 'interrupted'
        }
      }
      ended = reason
      return { source, phase, mode, prefetch, reason, break_ms: Math.round(excluded), visits, ...summarize(visits) }
    },
    summary: () => summarize(visits),
  }
}

export function summarize(visits) {
  const saved = new Map()
  const delays = []
  let loads = 0, overlaps = 0, cancelled = 0, errors = 0
  const modes = new Set()
  for (const v of visits) {
    if (v.undone_ms == null && ['approved', 'rejected'].includes(v.end)) saved.set(v.id, v)
    if (v.end === 'failed') errors++
    errors += v.saves.filter(s => s.outcome === 'failed').length
    errors += v.searches.filter(s => s.outcome === 'failed').length
    cancelled += v.searches.filter(s => s.outcome === 'cancelled').length
  }
  // Auto-navigation can start another search after the last approval.
  // Keep that trace for diagnostics, not in the completed sample.
  const approved = [...saved.values()].filter(v => v.end === 'approved')
  for (const v of approved) {
    for (const s of v.searches) {
      modes.add(s.mode)
      if (!['shown', 'empty'].includes(s.outcome)) continue
      if (v.edit_ms >= s.start_ms && v.edit_ms < s.end_ms) overlaps++
      const cold = Object.values(s.model_load_ms || {})
      loads += cold.reduce((a, b) => a + b, 0)
      if (s === v.searches[0] && !cold.length) delays.push(s.end_ms - v.open_ms)
    }
  }
  delays.sort((a, b) => a - b)
  const total = approved.reduce((max, v) => Math.max(max, v.end_ms), 0)
  return {
    approved: approved.length, elapsed_ms: total,
    per_photo_ms: approved.length ? Math.round(total / approved.length) : null,
    warm_p95_ms: delays[Math.ceil(delays.length * 0.95) - 1] ?? null,
    warm_n: delays.length, model_load_ms: Math.round(loads), overlaps, cancelled, errors,
    search_modes: [...modes],
  }
}
