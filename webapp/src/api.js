// 백엔드 API 클라이언트 — vite proxy로 /api → :8899
const j = async (r) => {
  if (!r.ok) {
    let payload
    try { payload = await r.json() } catch { /* 응답 본문이 없는 오류 */ }
    throw new Error(payload?.detail || `API ${r.status}`)
  }
  return r.json()
}
const send = (method, url, body) => fetch(url, {
  method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
}).then(j)

export const api = {
  listProjects: () => fetch('/api/projects').then(j),
  createProject: (name, ontology) =>
    send('POST', '/api/projects', { name, ontology }),
  getProject: (id) => fetch(`/api/projects/${id}`).then(j),
  saveOntology: (id, ontology) =>
    send('PUT', `/api/projects/${id}/ontology`, { ontology }),
  uploadImages: (id, files) => {
    const fd = new FormData()
    for (const f of files) fd.append('files', f)
    return fetch(`/api/projects/${id}/images`, { method: 'POST', body: fd }).then(j)
  },
  uploadVideo: (id, file, stride = 5) => {
    const fd = new FormData()
    fd.append('file', file)
    return fetch(`/api/projects/${id}/video?stride=${stride}`, { method: 'POST', body: fd }).then(j)
  },
  videoStatus: (id) => fetch(`/api/projects/${id}/video/status`).then(j),
  listImages: (id) => fetch(`/api/projects/${id}/images`).then(j),
  imageUrl: (iid) => `/api/images/${iid}/file`,
  // 목록 썸네일은 원본을 받아 줄이면 안 된다 (143장 = 9.3MB)
  thumbUrl: (iid, size = 96) => `/api/images/${iid}/thumb?size=${size}`,
  getAnnotations: (iid) => fetch(`/api/images/${iid}/annotations`).then(j),
  getReview: (iid) => fetch(`/api/images/${iid}/review`).then(j),
  reviewSummary: (pid) => fetch(`/api/projects/${pid}/review-summary`).then(j),
  reviewComparison: (pid) => fetch(`/api/projects/${pid}/review-comparison`).then(j),
  setAutoTrain: (pid, enabled) => send('PUT', `/api/projects/${pid}/auto-train`, { enabled }),
  transfer: (iid, mode, signal, prefetch = false, recheck = false) =>
    fetch(`/api/images/${iid}/transfer?mode=${mode}${prefetch ? '&prefetch=true' : ''}${recheck ? '&recheck=true' : ''}`, { signal }).then(j),
  prepare: (pid, iid, engine, signal) => fetch(`/api/projects/${pid}/images/${iid}/prepare?engine=${engine}`,
    { method: 'POST', signal, priority: 'low' }).then(j),
  saveAnnotations: (iid, annotations, review) =>
    send('PUT', `/api/images/${iid}/annotations`, { annotations, review }),
  setImageStatus: (iid, status, review) =>
    send('PUT', `/api/images/${iid}/status`, { status, review }),
  embed: (iid) => fetch(`/api/images/${iid}/embed`).then(j),
  autolabelOne: (iid, ontology, opts = {}) =>
    send('POST', `/api/images/${iid}/autolabel`, { ontology, masks: false, ...opts }),
  autolabelBatch: (pid, opts = {}) =>
    send('POST', `/api/projects/${pid}/autolabel`, opts),
  autolabelStatus: (pid) => fetch(`/api/projects/${pid}/autolabel/status`).then(j),
  foundationProfile: (pid) => fetch(`/api/projects/${pid}/foundation-profile`).then(j),
  saveRubric: (pid, rubric) =>
    send('PUT', `/api/projects/${pid}/rubric`, { rubric }),
  vlmJudge: (pid, body = {}) =>
    send('POST', `/api/projects/${pid}/vlm-judge`, body),
  vlmStatus: (pid) => fetch(`/api/projects/${pid}/vlm-judge/status`).then(j),
  capabilities: () => fetch('/api/capabilities').then(j),
  exportUrl: (pid, fmt) => `/api/projects/${pid}/export.zip?fmt=${fmt}`,
  trainingDatasetUrl: (pid) => `/api/projects/${pid}/training-dataset.zip`,
  colabNotebookUrl: (pid) => `/api/projects/${pid}/colab-notebook`,
  modelUrl: (pid) => `/api/projects/${pid}/model`,
  deleteImage: (iid) => fetch(`/api/images/${iid}`, { method: 'DELETE' }).then(j),
  deleteProject: (pid) => fetch(`/api/projects/${pid}`, { method: 'DELETE' }).then(j),
  exemplar: (iid, bbox, className) =>
    send('POST', `/api/images/${iid}/exemplar`, { bbox, class_name: className }),
  importPreview: (body) =>
    send('POST', '/api/import/preview', body),
  importDataset: (pid, body) =>
    send('POST', `/api/projects/${pid}/import`, body),
  importStatus: (pid) => fetch(`/api/projects/${pid}/import/status`).then(j),
  importModel: (pid, body) =>
    send('POST', `/api/projects/${pid}/models/import`, body),
  importModelFile: (pid, file) => {
    const fd = new FormData()
    fd.append('file', file)
    return fetch(`/api/projects/${pid}/models/import-upload`, {
      method: 'POST', body: fd,
    }).then(j)
  },
  runQa: (pid, background = false) =>
    fetch(`/api/projects/${pid}/qa?background=${background}`, { method: 'POST' }).then(j),
  qaStatus: (pid) => fetch(`/api/projects/${pid}/qa/status`).then(j),
  acceptancePlan: (pid, body = {}) =>
    send('POST', `/api/projects/${pid}/acceptance-plan`, body),
  acceptanceResult: (pid, body) =>
    send('POST', `/api/projects/${pid}/acceptance-result`, body),
  bulkStatus: (imageIds, status) =>
    send('POST', '/api/images/bulk-status', { image_ids: imageIds, status }),
  promptLab: (pid, body) =>
    send('POST', `/api/projects/${pid}/prompt-lab`, body),
  autoApprove: (pid, body) =>
    send('POST', `/api/projects/${pid}/auto-approve`, body),
  suggestions: (iid, minConf = 0.4) =>
    fetch(`/api/images/${iid}/suggestions?min_conf=${minConf}`).then(j),
  nextToLabel: (pid, n = 20) =>
    fetch(`/api/projects/${pid}/next-to-label?n=${n}`).then(j),
  listModels: (pid) => fetch(`/api/projects/${pid}/models`).then(j),
  activateModel: (pid, mid, force = false) =>
    fetch(`/api/projects/${pid}/models/${mid}/activate${force ? '?force=true' : ''}`,
      { method: 'POST' }).then(j),
  triggerTrain: (pid) => fetch(`/api/projects/${pid}/train`, { method: 'POST' }).then(j),
  trainStatus: (pid) => fetch(`/api/projects/${pid}/train/status`).then(j),
  trainReadiness: (pid) => fetch(`/api/projects/${pid}/train/readiness`).then(j),
}

const PALETTE = [
  '#2ecc71', '#3498db', '#e74c3c', '#f1c40f', '#9b59b6', '#1abc9c',
  '#e67e22', '#8fa4ba', '#fd79a8', '#b8e04a',
]
export const classColor = (ontology, name) => {
  const i = ontology.findIndex((c) => c.name === name)
  return PALETTE[(i < 0 ? 9 : i) % PALETTE.length]
}
