import test from 'node:test'
import assert from 'node:assert/strict'
import { applyProposal, changes, createReview, mapAnnotations, routeLabel, snapshot, transferProposals } from '../src/review.js'

const a = { id: 3, class_name: '사람', bbox: [5, 6, 20, 30], source: 'model' }

test('오답은 해당 종류·좌표의 후보만 숨기며 취소하면 되살아난다', () => {
  const clock = createReview(1, [], null)
  const other = { ...a, class_name: '가방' }
  assert.deepEqual(clock.read().negatives, [])
  clock.negatives = [{ class_name: a.class_name, bbox: a.bbox }]
  const restored = createReview(1, [], clock.read())
  assert.deepEqual(transferProposals([a, other], [], restored.negatives), [other])
  restored.negatives = []
  assert.deepEqual(transferProposals([a], [], restored.negatives), [a])
  assert.deepEqual(restored.read().initial, [])
})

test('검수 이력은 표시한 경로만 남기고 다른 경로를 섞으면 학습에서 제외한다', () => {
  const clock = createReview(8, [], null)
  clock.recordMode('feedback')
  const routing = { route: ['dino'], context: 'a'.repeat(64), failed: [], policy: { decision: 'reuse' } }
  clock.recordDisplay(routing, 3, 280)
  clock.recordDisplay(routing, 3, 280)
  const saved = clock.read()
  assert.deepEqual(saved.exposure, { route: ['dino'], context: routing.context, decision: 'reuse', shown: 3, ms: 280 })
  const restored = createReview(8, [], saved)
  restored.recordDisplay({ ...routing, route: ['text'] }, 5, 130)
  assert.equal(restored.read().search_mode, 'mixed')
  assert.equal(restored.read().exposure, undefined)
})

test('실패하거나 완료한 검색은 수락률의 분모가 아니다', () => {
  const clock = createReview(8, [], null)
  clock.recordMode('feedback')
  const routing = { route: ['dino'], context: 'a'.repeat(64), failed: ['DINOv3'] }
  clock.recordDisplay(routing, 5, 30)
  assert.equal(clock.read().exposure, undefined)
  clock.complete = true
  clock.recordDisplay({ ...routing, failed: [] }, 5, 30)
  assert.equal(clock.read().exposure, undefined)
})

test('맞춤 검색은 경로와 SAM 3 수락을 구분해 기록한다', () => {
  const session = createReview(7, [], null)
  session.recordMode('adaptive')
  const anns = applyProposal({ ...a, meta: { engine: 'sam3_example' } }, [])
  assert.equal(session.read().search_mode, 'adaptive')
  assert.equal(changes([], anns).accepted, 1)
  assert.equal(routeLabel({ route: ['dino', 'refine'] }), 'DINOv3 + SAM 3 경계 보정')
})

test('다른 종류로 겹친 AI 초안은 새 박스 대신 변경을 제안하고 수동 박스는 보호한다', () => {
  const draft = mapAnnotations([a])
  const detection = { ...a, bbox: [5, 7, 20, 30], class_name: '기사', meta: { engine: 'yoloe' } }
  assert.deepEqual(transferProposals([a], draft), [])
  assert.deepEqual(transferProposals([detection], [{ ...draft[0], source: 'human' }]), [])
  const [proposal] = transferProposals([detection], draft)
  assert.equal(proposal.replaceKey, 'db-3')
  const applied = applyProposal(proposal, draft)
  assert.equal(applied.length, 1)
  assert.equal(applied[0].class_name, '기사')
  assert.deepEqual(changes(snapshot(draft), applied),
    { added: 0, removed: 0, resized: 0, relabeled: 1, accepted: 1 })
})

test('자동 저장과 행 재생성, 위치 되돌리기를 클릭 수로 세지 않는다', () => {
  const initial = snapshot(mapAnnotations([a]))
  const restored = mapAnnotations([{ ...a, id: 17, review_key: 'db-3' }])
  assert.deepEqual(changes(initial, restored),
    { added: 0, removed: 0, resized: 0, relabeled: 0, accepted: 0 })
  assert.deepEqual(changes(initial, [{ ...restored[0], bbox: [8, 6, 20, 30], class_name: '기사' }]),
    { added: 0, removed: 0, resized: 1, relabeled: 1, accepted: 0 })
  assert.equal(changes(initial, []).removed, 1)
})

test('창 이탈, 사진 로딩, 1분 초과 무입력, 중첩 모델 대기를 실제 검수와 분리한다', async () => {
  let ms = 0
  const clock = createReview(3, [], null, () => ms)
  ms = 1200
  clock.start(true)
  ms += 500
  clock.show(false)
  ms += 50000
  clock.show(true)
  ms += 80000
  assert.equal(clock.read().active_ms, 60500)
  assert.equal(clock.paused, true)
  clock.input()
  ms += 130
  await clock.track(async () => {
    ms += 100
    await clock.track(async () => { ms += 500 })
    ms += 100
  })
  ms += 90
  assert.equal(clock.read().active_ms, 60720)
  assert.equal(clock.read().wait_ms, 700)
  await assert.rejects(clock.track(async () => { ms += 80; throw Error('취소') }))
  assert.equal(clock.read().wait_ms, 780)
  assert.equal(clock.paused, false)
})

test('다시 열어도 완료 기록은 늘지 않고 편집부터 시간을 이어 잰다', () => {
  let ms = 0
  const clock = createReview(3, [], { initial: [], active_ms: 1350, wait_ms: 958,
    completed_at: '2026-12-14' }, () => ms)
  clock.start(true)
  ms += 500
  assert.equal(clock.read().active_ms, 1350)
  clock.edit()
  ms += 80
  assert.equal(clock.read().active_ms, 1430)
})

test('모양 후보도 추가 한 건으로 집계하고 검수 중 바뀐 검색 방식은 섞어서 비교하지 않는다', () => {
  const result = applyProposal({ ...a, meta: { engine: 'shape' } }, [])
  assert.deepEqual(changes([], result), {
    added: 1, accepted: 1, removed: 0, relabeled: 0, resized: 0,
  })
  const session = createReview(4, [], { search_mode: 'shape' })
  session.recordMode('shape')
  assert.equal(session.read().search_mode, 'shape')
  session.recordMode('single')
  assert.equal(session.read().search_mode, 'mixed')
})

test('DINOv3 후보는 수락 한 번으로 기록하고 직접 그리기로 중복 집계하지 않는다', () => {
  const session = createReview(9, [], null)
  session.recordMode('dinov3')
  const anns = applyProposal({ ...a, meta: { engine: 'dinov3' } }, [])
  assert.equal(session.read().search_mode, 'dinov3')
  assert.equal(changes([], anns).accepted, 1)
  assert.equal(snapshot(anns)[0].engine, 'dinov3')
})
