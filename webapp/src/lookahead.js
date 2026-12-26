export function nextPhoto(list, currentId) {
  const index = list.findIndex(im => im.id === currentId)
  const next = list[index + 1]
  if (!next || next.id === currentId || next.width * next.height > 12_000_000
      || next.is_val || ['val', 'test'].includes(next.split)
      || !['unlabeled', 'prelabeled'].includes(next.status)) return null
  return next.id
}

export function featureEngine(mode, route) {
  if (mode === 'adaptive' || mode === 'feedback') {
    if (route?.some(id => id === 'dino' || id === 'refine')) return 'dinov3'
    return route?.some(id => id === 'shape' || id === 'base') ? 'shape' : null
  }
  if (mode === 'dinov3' || mode === 'contrast') return 'dinov3'
  return ['shape', 'shape_one', 'auto'].includes(mode) ? 'shape' : null
}

// Never wait for this task during navigation. Keep only the immediately following image.
export function scheduleNext({ url, prepare, idle, cancelIdle, image }) {
  const controller = new AbortController()
  const handle = idle(() => {
    if (controller.signal.aborted || document.hidden) return
    image.fetchPriority = 'low'
    image.crossOrigin = 'anonymous'
    image.src = url
    if (prepare) prepare(controller.signal).catch(() => {}) // foreground search retries normally
  })
  return () => {
    cancelIdle(handle)
    controller.abort()
    if (!image.complete) image.removeAttribute('src')
  }
}
