import { overlap } from './autolabel.js'

export const isExample = a => ['shape', 'yoloe', 'dinov3', 'sam3_example'].includes(a.meta?.engine)
const basicModes = { auto: '누적 · 자동 선택', shape: '누적 · 모양만', off: '예시 끄기' }
// 실험에서 이득이 좁거나 없었다 (experiments/README.md). 기록을 읽으려고 남긴다.
const trialModes = {
  adaptive: '프로젝트 맞춤', feedback: '검수 이력 자동 선택', contrast: '정답·오답 비교',
  dinov3: '누적 · DINOv3', shape_one: '최근 1장 · 모양만', single: '최근 1개 · YOLOE',
}
export const searchModes = { ...basicModes, ...trialModes }
export const modeGroups = [['기본', basicModes], ['실험 · 효과가 좁음', trialModes]]

const routes = { shape: '모양만', base: '기본 검색', text: 'SAM 3 이름 검색', dino: 'DINOv3', refine: 'SAM 3 경계 보정' }
export function routeLabel(routing) {
  return routing.route.map(id => routes[id]).join(' + ')
}

// 삭제를 취소해 SQLite 행 번호가 바뀌어도 같은 박스의 식별자를 유지한다.
export const mapAnnotations = rows => rows.map(a => ({ ...a, _key: a.review_key || `db-${a.id}` }))

export const snapshot = anns => anns.map(a => ({
  key: a._key, bbox: a.bbox, class_name: a.class_name, source: a.source,
  confidence: a.confidence, engine: a.meta?.engine, model_id: a.meta?.model_id,
  profile: a.meta?.profile, reference_id: a.meta?.reference_id,
  proposed_bbox: a.meta?.proposed_bbox, proposed_class: a.meta?.proposed_class,
}))

export function transferProposals(results, anns, negatives = []) {
  return results.flatMap(d => {
    if (negatives.some(n => n.class_name === d.class_name &&
      n.bbox.every((v, i) => v === d.bbox[i]))) return []
    // 같은 종류의 중복과 직접 고친 라벨 위의 덮어쓰기는 허용하지 않는다.
    if (anns.some(a => a.class_name === d.class_name && overlap(d.bbox, a.bbox) >= 0.3)) return []
    const [x, y, w, h] = d.bbox
    const matches = anns.filter(({ bbox: [ax, ay, aw, ah] }) => {
      const iw = Math.max(0, Math.min(x+w, ax+aw) - Math.max(x, ax))
      const ih = Math.max(0, Math.min(y+h, ay+ah) - Math.max(y, ay))
      const inter = iw * ih
      return inter / (w*h + aw*ah - inter) >= 0.7
    })
    if (!matches.length) return [d]
    if (matches.length > 1 || matches[0].source !== 'model') return []
    const original = matches[0]
    return [{ ...d, bbox: original.bbox, replaceKey: original._key, fromClass: original.class_name }]
  })
}

export function applyProposal(d, anns) {
  if (!d.replaceKey) {
    return [...anns, { ...d, _key: `ref-${crypto.randomUUID()}`, source: 'human' }]
  }
  return anns.map(a => a._key === d.replaceKey && a.source === 'model'
    ? { ...a, class_name: d.class_name, source: 'human', confidence: d.confidence,
      meta: { ...d.meta, proposed_bbox: a.bbox } } : a)
}

export function changes(initial, anns) {
  const before = new Map(initial.map(a => [a.key, a]))
  const counts = { added: 0, removed: 0, resized: 0, relabeled: 0, accepted: 0 }
  for (const a of anns) {
    const b = before.get(a._key)
    if (b) {
      const renamed = b.class_name !== a.class_name
      const moved = b.bbox.some((v, i) => v !== a.bbox[i])
      if (renamed) counts.relabeled++
      if (moved) counts.resized++
      if ((renamed || moved) && isExample(a)) counts.accepted++
      before.delete(a._key)
    } else {
      counts.added++
      if (isExample(a)) counts.accepted++
    }
  }
  counts.removed = before.size
  return counts
}

export const totalChanges = c => c.added + c.removed + c.resized + c.relabeled

// 늦게 끝난 비동기 작업이 다음 사진의 타이머를 재개하지 않게 한다.
export function createReview(id, anns, saved, now = () => performance.now()) {
  let active = saved?.active_ms || 0
  let wait = saved?.wait_ms || 0
  let ready = false, visible = false, pending = 0
  let last = now(), lastInput = last
  const idleMs = 60000
  const review = {
    id,
    revision: 0,
    initial: saved?.initial ?? snapshot(anns),
    exemplarKey: saved?.exemplar_key,
    complete: !!saved?.completed_at,
    searchMode: saved?.search_mode,
    exposure: saved?.exposure,
    negatives: saved?.negatives ?? [],
    recordDisplay(routing, shown, ms) {
      if (review.complete || !routing?.context || routing.failed.length) return
      const { route, context, policy } = routing
      const decision = policy?.decision ?? 'compare'
      const previous = review.exposure
      if (previous && (previous.context !== context || previous.route.join() !== route.join())) {
        review.searchMode = 'mixed'
      }
      review.exposure = { route, context, decision, shown, ms }
    },
    recordMode(mode) {
      if (review.complete) return
      review.searchMode = review.searchMode && review.searchMode !== mode ? 'mixed' : mode
    },
    start(show) {
      tick()
      ready = true
      visible = show
      lastInput = last
    },
    show(show) {
      tick()
      visible = show
      if (show) lastInput = last
    },
    input() {
      tick()
      lastInput = last
    },
    edit() {
      review.input()
      review.revision++
      review.complete = false
    },
    async track(fn) {
      tick()
      pending++
      try { return await fn() }
      finally {
        tick()
        if (--pending === 0) lastInput = last
      }
    },
    read() {
      tick()
      return {
        active_ms: Math.round(active), wait_ms: Math.round(wait),
        initial: review.initial, exemplar_key: review.exemplarKey, search_mode: review.searchMode,
        exposure: review.searchMode === 'mixed' ? undefined : review.exposure,
        negatives: review.negatives,
      }
    },
    get paused() { return !ready || !visible || pending > 0 || last - lastInput >= idleMs },
  }
  function tick() {
    const t = now()
    if (!review.complete && pending) wait += t - last
    else if (!review.complete && ready && visible)
      active += Math.max(0, Math.min(t, lastInput + idleMs) - last)
    last = t
  }
  return review
}
