import assert from 'node:assert/strict'
import test from 'node:test'
import { featureEngine, nextPhoto, scheduleNext } from '../src/lookahead.js'

test('uses visible order without skipping a protected or reviewed neighbor', () => {
  const visible = [7, 4, 1].map(id => ({ id, status: 'prelabeled' }))
  assert.equal(nextPhoto(visible, 7), 4)
  assert.equal(nextPhoto(visible, 1), null)
  for (const flag of [{ split: 'val' }, { split: 'test' }, { is_val: true }, { status: 'approved' },
    { width: 4000, height: 4000 }]) {
    assert.equal(nextPhoto([visible[0], { ...visible[1], ...flag }, visible[2]], 7), null)
  }
})

test('no speculative SAM, YOLOE or disabled model calls', () => {
  assert.equal(featureEngine('adaptive', ['text']), null)
  assert.equal(featureEngine('adaptive', ['base', 'refine']), 'dinov3')
  assert.equal(featureEngine('shape_one'), 'shape')
  assert.equal(featureEngine('single'), null)
  assert.equal(featureEngine('off'), null)
})

test('cancelled idle callbacks do not load skipped pictures', () => {
  let start
  const image = { complete: true }
  const cancel = scheduleNext({ url: '/unused', image, idle: fn => { start = fn }, cancelIdle: () => {} })
  cancel()
  start()
  assert.equal(image.src, undefined)
})
