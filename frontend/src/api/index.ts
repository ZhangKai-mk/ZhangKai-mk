import axios from 'axios'

const api = axios.create({
  baseURL: '/api/v1',
})

export const fetchCameras = () => api.get('/cameras')
export const fetchDevices = () => api.get('/devices')
export const fetchAlarms = () => api.get('/alarms')
export const fetchDashboardSummary = () => api.get('/dashboard/summary')
export const fetchStreams = () => api.get('/streams')
export const fetchDetections = (cameraId: string) => api.get(`/detections/${cameraId}`)
export const fetchMetrics = () => api.get('/metrics')
export const fetchSnapshots = (params?: Record<string, string | number>) =>
  api.get('/snapshots', { params })
export const snapshotImageUrl = (id: number) => `/api/v1/snapshots/${id}/image`

// ---------------- 数据标注（训练数据集） ----------------

export type AnnotationBoxInput = {
  label: string
  x1: number
  y1: number
  x2: number
  y2: number
  // 姿态标注：与 schema.pose.names 同序；空数组表示这一帧只做检测标注
  keypoints?: AnnotationKeypointInput[]
}

export type AnnotationKeypointInput = {
  x: number
  y: number
  // 0=未标（训练忽略）/ 1=遮挡 / 2=可见
  visible: number
}

export type AnnotationKeypoint = AnnotationKeypointInput & { kp_index: number }

export type KeypointSchema = {
  mode: string
  label: string
  kpt_shape: number[]
  keypoint_count: number
  coco_index: number[]
  names: string[]
  names_zh: string[]
  skeleton: number[][]
  flip_idx: number[]
}

export type AnnotationSchema = {
  classes: string[]
  pose: KeypointSchema
}

export type AnnotationFrame = {
  id: number
  camera_id: string
  width: number
  height: number
  mime_type: string
  image_size: number
  box_count: number
  // 关键点总数。**只有列表接口会回填真实值**，详情/创建接口恒为 0
  // （它不是数据库列，是在查询时聚合出来的，见 backend-cpp annotation_service）。
  kpt_count: number
  note: string
  created_at: string | null
  updated_at: string | null
}

export type AnnotationBox = AnnotationBoxInput & {
  id: number | null
  keypoints: AnnotationKeypoint[]
}

export type AnnotationFrameDetail = AnnotationFrame & { boxes: AnnotationBox[] }

export const fetchAnnotationClasses = () => api.get('/annotations/classes')

export const fetchAnnotationSchema = () => api.get('/annotations/schema')

// AI 预标注：用 AI 服务上现成的姿态模型给出关键点初值
export const prelabelFrame = (imageBase64: string, conf = 0.35) =>
  api.post('/annotations/prelabel', { image_base64: imageBase64, conf })

export const importAnnotationSnapshots = (payload: {
  limit: number
  prelabel: boolean
  camera_id?: string
  alarm_type?: string
}) => api.post('/annotations/import-snapshots', payload)

export const createAnnotationFrame = (payload: {
  camera_id: string
  image_base64: string
  boxes: AnnotationBoxInput[]
  note?: string
}) => api.post('/annotations/frames', payload)

export const fetchAnnotationFrames = (params?: Record<string, string | number | boolean>) =>
  api.get('/annotations/frames', { params })

export const fetchAnnotationFrame = (id: number) => api.get(`/annotations/frames/${id}`)

export const updateAnnotationBoxes = (id: number, boxes: AnnotationBoxInput[]) =>
  api.put(`/annotations/frames/${id}/boxes`, { boxes })

export const deleteAnnotationFrame = (id: number) => api.delete(`/annotations/frames/${id}`)

export const annotationImageUrl = (id: number) => `/api/v1/annotations/frames/${id}/image`

export const fetchAnnotationStats = () => api.get('/annotations/stats')

export const exportAnnotationDataset = (payload: {
  output_dir?: string
  task: 'detect' | 'pose'
  val_percent: number
  include_empty: boolean
  clean: boolean
}) => api.post('/annotations/export', payload)

// ---------------------------------------------------------------------------
// 多模型分析（深度估计 / 人脸检测 / 姿态识别 / 目标跟踪 / ReID）
//
// 数据由 AI 服务的 tasks/ 产生，经 POST /api/v1/analysis/{camera_id} 上报，
// 存在后端内存里（与检测框一样不落库，只有"最近一次"有意义）。
// 字段结构与 ai-service/tasks/*.py 的产出一一对应。
// ---------------------------------------------------------------------------
export const fetchAnalysis = (cameraId: string) => api.get(`/analysis/${cameraId}`)
export const fetchAnalysisList = () => api.get('/analysis')
export const fetchAnalysisTasks = () => api.get('/analysis/tasks')

/** 任务清单项：回答"为什么这个任务没有数据"（未启用？模型不可用？） */
export type AnalysisTaskMeta = {
  name: string
  title: string
  description?: string
  available?: boolean
  enabled?: boolean
  reported?: boolean
  reason?: string
  fps?: number
  backend?: string
  encoder?: string
  identity_recognition?: boolean
  uses_face?: boolean
}

/** 跟踪轨迹：track_id 跨帧稳定，是 ReID 与行为统计的输入 */
export type AnalysisTrack = {
  track_id: number
  bbox: number[]
  score?: number
  posture?: string
  age_sec?: number
  hits?: number
  missed?: number
  moving?: boolean
}

/** 人脸检测结果（只做检测/打码，不做身份识别） */
export type AnalysisFace = {
  bbox: number[]
  score: number
}

/** ReID 匹配结果：global_id 是跨摄像头/跨出现次数的那个人 */
export type AnalysisReidMatch = {
  track_id: number
  global_id: number
  similarity: number
  new: boolean
  cross_camera?: boolean
  cameras?: string[]
  hits?: number
  bbox?: number[]
  posture?: string
}

export type AnalysisDepthPerson = {
  index: number
  bbox: number[]
  depth_m: number
}

export type AnalysisDepth = {
  unit?: string
  meters?: { min: number; p50: number; p95: number; max: number }
  ratio?: { near: number; mid: number; far: number }
  nearest_person_m?: number
  persons?: AnalysisDepthPerson[]
  heatmap_jpeg_base64?: string
  heatmap_size?: number[]
  thresholds?: { near_m: number; far_m: number }
  latency_ms?: number
  error?: string
}

export type AnalysisFaceResult = {
  backend?: string
  count?: number
  faces?: AnalysisFace[]
  masked?: boolean
  latency_ms?: number
  error?: string
}

export type AnalysisTrackResult = {
  count?: number
  tracks?: AnalysisTrack[]
  stats?: Record<string, string | number>
  latency_ms?: number
  error?: string
}

export type AnalysisReidResult = {
  encoder?: string
  source?: string
  count?: number
  identified?: number
  new?: number
  cross_camera_count?: number
  gallery_size?: number
  matches?: AnalysisReidMatch[]
  latency_ms?: number
  error?: string
}

export type AnalysisPoseResult = {
  source?: string
  count?: number
  postures?: Record<string, number>
  sleeping_candidates?: number
  latency_ms?: number
  error?: string
}

/** 一路摄像头的多模型结果（读出契约，含新鲜度） */
export type AnalysisFrameView = {
  camera_id: string
  frame_ts?: number | null
  tasks: {
    depth?: AnalysisDepth
    face?: AnalysisFaceResult
    pose?: AnalysisPoseResult
    track?: AnalysisTrackResult
    reid?: AnalysisReidResult
    [key: string]: unknown
  }
  task_ts?: Record<string, number>
  task_age_seconds?: Record<string, number>
  task_meta?: AnalysisTaskMeta[]
  task_count?: number
  age_seconds?: number
  stale?: boolean
}
