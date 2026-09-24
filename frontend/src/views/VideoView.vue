<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import {
  createAnnotationFrame,
  fetchAnnotationSchema,
  fetchDetections,
  fetchDevices,
  fetchMetrics,
  fetchStreams,
  prelabelFrame,
  type KeypointSchema,
} from '../api'
import flvjs from 'flv.js'

// 运行指标：推理耗时 / 推流耗时
type StatBlock = {
  count: number
  last: number
  avg: number
  p50: number
  p95: number
  max: number
}

type CameraMetric = {
  inference: {
    total_ms: StatBlock
    network_ms: StatBlock
    preprocess_ms: StatBlock
    postprocess_ms: StatBlock
    detected_persons: StatBlock
  }
  push: {
    ready_ms: number | null
    avg_ready_ms: number | null
    samples: number
    stream_live: boolean
  }
  last_error: string
}

type BackendInfo = {
  backend?: string
  torch_version?: string
  onnxruntime_version?: string
  device?: string | boolean
  cuda_available?: boolean
  requested_providers?: string[]
  active_providers?: string[]
  num_threads?: number | string
  imgsz?: number
  iou_threshold?: number
}

type MetricsSnapshot = {
  uptime_seconds: number
  cameras: Record<string, CameraMetric>
  weights?: string
  device?: string
  backend_info?: BackendInfo | null
  age_seconds?: number
}

type Device = {
  id: number
  camera_id: string
  name: string
  location: string
  status: string
}

type Detection = {
  label: string
  confidence: number
  bbox: number[]
  posture: string
}

type SleepingProgress = {
  posture_seconds: number
  still_seconds: number
  motion: number
  required_posture_seconds: number
  required_still_seconds: number
}

type DetectionFrame = {
  camera_id: string
  frame_width: number
  frame_height: number
  alarm: boolean
  alarm_type: string | null
  detections: Detection[]
  sleeping_progress: SleepingProgress | null
  age_seconds: number
  stale: boolean
}

// 轮询间隔。200ms ≈ 5Hz，与 AI 端 DETECT_FPS 默认值匹配。
// 定得太快只是浪费带宽，因为后端也只会在有新结果时才变化。
const POLL_INTERVAL_MS = 200

const postureLabels: Record<string, string> = {
  standing: '站立',
  sitting: '就坐',
  lying: '躺卧',
  sleeping: '疑似睡岗',
  unknown: '未知',
}

// 默认使用同源相对路径：开发环境走 Vite 代理，生产环境走 Nginx 反代，
// 浏览器不会发出跨域请求，因此不受 ZLMediaKit 跨域配置影响。
const mediaBaseUrl = (import.meta.env.VITE_MEDIA_BASE_URL || '').replace(/\/$/, '')

const devices = ref<Device[]>([])
const liveStreams = ref<Set<string>>(new Set())
const selectedDevice = ref<Device | null>(null)
const loading = ref(false)
const errorMessage = ref('')
const mediaHint = ref('')
const videoElement = ref<HTMLVideoElement | null>(null)
const canvasElement = ref<HTMLCanvasElement | null>(null)
const detectionFrame = ref<DetectionFrame | null>(null)
const metricsSnapshot = ref<MetricsSnapshot | null>(null)

// ---------------- 数据标注状态 ----------------
// 标注统一用归一化坐标（0~1）保存在内存里，与后端口径一致。
// 只有两个地方需要换算成像素：绘制时、鼠标事件换算时，两者共用同一个 contentRect()。
//
// 一个"实例"= 一个人的框 +（姿态模式下）它的一组关键点。
// 框不能省：YOLO 姿态格式本来就是"类别 + 框 + 关键点"，
// 而且框是整体拖动这个人、以及判断"点到哪个人身上了"的抓手。
type KptPoint = { x: number; y: number; visible: number }
type AnnotateBox = {
  label: string
  x1: number
  y1: number
  x2: number
  y2: number
  keypoints: KptPoint[]
}

const annotateMode = ref(false)
// 'box' = 只标框（检测数据集）；'keypoint' = 标框 + 关键点（姿态数据集）
const annotateKind = ref<'box' | 'keypoint'>('box')
const kptSchema = ref<KeypointSchema | null>(null)
const prelabeling = ref(false)
// 选中实例内被选中的关键点序号，-1 表示没有
const selectedKpt = ref(-1)
// "下一个要放置的关键点"。不为 -1 时，下一次点击画面就是放这个点。
// 这是姿态标注的核心交互：点名字 → 点画面 → 自动跳到下一个未标的点。
const pendingKpt = ref(-1)
const annotateClasses = ref<string[]>(['person'])
const annotateLabel = ref('person')
const annotateBoxes = ref<AnnotateBox[]>([])
const annotateSaving = ref(false)
const annotateMessage = ref('')
const annotateMessageKind = ref<'ok' | 'error' | 'hint'>('hint')
const selectedBoxIndex = ref(-1)
const draftBox = ref<AnnotateBox | null>(null)
// 冻结帧的原始尺寸。既有显示用途（框的像素大小），也决定坐标换算比例
const frozenSize = ref({ width: 0, height: 0 })
// 冻结帧的 base64（JPEG）。保存接口要的是原图字节，
// 而 canvas 抓完就没了，所以必须留一份；它同时也是"当前是否已抓帧"的标志。
const frozenDataUrl = ref('')
// 冻结帧本身。只放在普通变量里而不是 ref：它是 HTMLImageElement，
// 不需要响应式（变化时总是紧接着调 render() 重画）。
let frozenImage: HTMLImageElement | null = null
let dragging: 'new' | 'move' | 'resize' | 'kpt' | null = null
let dragHandleIndex = -1
let kptDragIndex = -1
let dragOrigin: AnnotateBox | null = null
let dragStartPoint = { x: 0, y: 0 }
let dragOffset = { x: 0, y: 0 }

// 小于 6 像素的框几乎肯定是"点了一下没拖动"，属于误操作
const ANNOTATE_MIN_BOX_PX = 6
// 角控制点的命中范围（像素）。太小会点不中，太大就没法在框内拖动
const HANDLE_HIT_PX = 10
// 关键点的命中范围（像素）。比角控制点稍大：点比角小得多，难对准
const KPT_HIT_PX = 12

const kptCount = computed(() => kptSchema.value?.keypoint_count ?? 0)
const kptNamesZh = computed(() => kptSchema.value?.names_zh ?? [])
const kptName = (index: number) => kptNamesZh.value[index] || `点${index}`
const selectedInstance = computed(() =>
  selectedBoxIndex.value >= 0 ? annotateBoxes.value[selectedBoxIndex.value] ?? null : null,
)
const labeledKptTotal = computed(() =>
  annotateBoxes.value.reduce(
    (total, box) => total + box.keypoints.filter((point) => point.visible > 0).length,
    0,
  ),
)

const pointState = (index: number) => selectedInstance.value?.keypoints?.[index]?.visible ?? 0
const pointStateLabel = (index: number) => {
  const state = pointState(index)
  return state === 2 ? '可见' : state === 1 ? '遮挡' : '未标'
}
const boxKptSummary = (box: AnnotateBox) => {
  if (!box.keypoints.length) return ''
  const done = box.keypoints.filter((point) => point.visible > 0).length
  return ` · ${done}/${box.keypoints.length} 点`
}

// 切换标注类型。
// 从框模式切到姿态模式时，要给已有实例补上"未标"的关键点占位 ——
// 否则它们会以空数组保存，等于这一帧的姿态标注白标了。
const setAnnotateKind = (kind: 'box' | 'keypoint') => {
  if (annotateKind.value === kind) return
  annotateKind.value = kind
  selectedKpt.value = -1
  pendingKpt.value = -1
  if (kind === 'keypoint') {
    annotateBoxes.value = annotateBoxes.value.map((box) =>
      box.keypoints.length ? box : { ...box, keypoints: newInstanceKeypoints(box) },
    )
    setAnnotateMessage(
      `已切到姿态标注（${kptSchema.value?.label ?? '关键点'}）：先选一个人，再按点名列逐个放点。`,
      'hint',
    )
  } else {
    setAnnotateMessage('已切回矩形框标注（本帧已放的关键点会一起保存）。', 'hint')
  }
  render()
}

let player: flvjs.Player | null = null
let pollTimer: ReturnType<typeof setInterval> | null = null
let metricsTimer: ReturnType<typeof setInterval> | null = null

// 指标是 AI 端每 5 秒上报一次，前端用更慢的节奏拉取即可，没必要跟检测框同频
const METRICS_INTERVAL_MS = 5000

const selectedMetrics = computed<CameraMetric | null>(() => {
  const cameraId = selectedDevice.value?.camera_id
  if (!cameraId || !metricsSnapshot.value) return null
  return metricsSnapshot.value.cameras?.[cameraId] ?? null
})

// 画布容器比例必须与视频原始帧比例完全一致，
// 这样归一化坐标乘上容器宽高才能与画面像素对齐，否则框会整体偏移。
// 标注模式下画面是"冻结帧"，比例要跟着冻结帧走。
const stageAspect = computed(() => {
  if (annotateMode.value && frozenSize.value.width > 0 && frozenSize.value.height > 0) {
    return `${frozenSize.value.width} / ${frozenSize.value.height}`
  }
  const frame = detectionFrame.value
  if (frame && frame.frame_width > 0 && frame.frame_height > 0) {
    return `${frame.frame_width} / ${frame.frame_height}`
  }
  const video = videoElement.value
  if (video && video.videoWidth > 0 && video.videoHeight > 0) {
    return `${video.videoWidth} / ${video.videoHeight}`
  }
  return '16 / 9'
})

const liveDetectionCount = computed(() => detectionFrame.value?.detections.length ?? 0)
const sleepingProgress = computed(() => detectionFrame.value?.sleeping_progress ?? null)

// 推理后端摘要。部署验收时要能一眼看清实际跑的是哪个框架、哪个执行提供者，
// 因为"请求了 GPU 却静默跑在 CPU"是最容易被忽视的问题。
const backendSummary = computed(() => {
  const info = metricsSnapshot.value?.backend_info
  if (!info) return []
  const rows: { label: string; value: string; warn?: boolean }[] = []
  rows.push({ label: '框架', value: info.backend || '-' })

  if (info.backend === 'onnxruntime') {
    rows.push({ label: 'ORT 版本', value: info.onnxruntime_version || '-' })
    const requested = info.requested_providers || []
    const active = info.active_providers || []
    const wantsGpu = requested.some((p) => p.includes('CUDA') || p.includes('Tensorrt'))
    const gotGpu = active.some((p) => p.includes('CUDA') || p.includes('Tensorrt'))
    rows.push({
      label: '执行提供者',
      value: active.join(', ') || '-',
      warn: wantsGpu && !gotGpu,
    })
    rows.push({ label: '线程数', value: String(info.num_threads ?? 'auto') })
  } else if (info.backend === 'pytorch') {
    rows.push({ label: 'torch 版本', value: info.torch_version || '-' })
    rows.push({
      label: '推理设备',
      value: `${
        info.cuda_available ? `GPU:${info.device}` : 'CPU'
      }`,
      warn: !info.cuda_available,
    })
  }
  if (info.imgsz) rows.push({ label: '输入尺寸', value: String(info.imgsz) })
  // 输入尺寸与 NMS IoU 是决定召回率的一对参数，必须放在一起看：
  // 只把 imgsz 提上去而 IoU 仍停在偏小的值，检到的人会被 NMS 当重复框删掉
  // （实测 imgsz=1280 时 0.45→21 人、0.85→26 人）。
  if (info.iou_threshold !== undefined && info.iou_threshold !== null) {
    rows.push({ label: 'NMS IoU', value: String(info.iou_threshold) })
  }
  return rows
})

const streamUrl = (device: Device) => `${mediaBaseUrl}/live/${device.camera_id}.live.flv`
const hasLiveStream = (device: Device) => liveStreams.value.has(device.camera_id)
const liveCount = computed(() => devices.value.filter(hasLiveStream).length)

const destroyPlayer = () => {
  if (player) {
    player.pause()
    player.unload()
    player.detachMediaElement()
    player.destroy()
    player = null
  }
}

const render = () => {
  const canvas = canvasElement.value
  if (!canvas) return
  const context = canvas.getContext('2d')
  if (!context) return

  const rect = canvas.getBoundingClientRect()
  if (rect.width === 0 || rect.height === 0) return

  // 按设备像素比放大画布，避免高分屏上线条发虚
  const dpr = window.devicePixelRatio || 1
  const targetWidth = Math.round(rect.width * dpr)
  const targetHeight = Math.round(rect.height * dpr)
  if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
    canvas.width = targetWidth
    canvas.height = targetHeight
  }
  context.setTransform(dpr, 0, 0, dpr, 0, 0)
  context.clearRect(0, 0, rect.width, rect.height)

  // 两种模式画的东西完全不同：推理模式画模型给的框，
  // 标注模式画"冻结帧 + 人工画的框"。必须互斥，否则人工框和推理框会叠在一起
  // 让人分不清哪个是自己画的。
  if (annotateMode.value) {
    paintAnnotations(context)
  } else {
    paintDetections(context, rect.width, rect.height)
  }
}

const paintDetections = (
  context: CanvasRenderingContext2D,
  stageWidth: number,
  stageHeight: number,
) => {
  const frame = detectionFrame.value
  // stale 表示推理已停止。必须清空，否则画面会残留"冻结的旧框"，
  // 值班人员会误以为还在检测 —— 这比不显示框更危险。
  if (!frame || frame.stale) return

  for (const item of frame.detections) {
    const bbox = item.bbox
    if (!bbox || bbox.length !== 4) continue
    const left = bbox[0] * stageWidth
    const top = bbox[1] * stageHeight
    const width = (bbox[2] - bbox[0]) * stageWidth
    const height = (bbox[3] - bbox[1]) * stageHeight

    const color =
      item.posture === 'sleeping' ? '#ef4444' : item.posture === 'lying' ? '#f59e0b' : '#22c55e'
    context.lineWidth = item.posture === 'sleeping' ? 3 : 2
    context.strokeStyle = color
    context.strokeRect(left, top, width, height)

    const label = `${postureLabels[item.posture] || item.posture} ${(item.confidence * 100).toFixed(0)}%`
    context.font = '13px sans-serif'
    const textWidth = context.measureText(label).width
    context.fillStyle = color
    context.fillRect(left, Math.max(0, top - 20), textWidth + 8, 20)
    context.fillStyle = '#ffffff'
    context.fillText(label, left + 4, Math.max(14, top - 6))
  }
}

// 画面在画布内的实际区域。
// 容器比例已与帧比例一致，理论上就是整块画布；但万一比例不一致
// （视频元数据还没到、CSS 被改过），object-fit: contain 会产生黑边，
// 此时按画布尺寸归一化就会整体偏移。显式算一遍，绘制与鼠标换算共用，保证两者永远一致。
const contentRect = () => {
  const canvas = canvasElement.value
  if (!canvas) return { left: 0, top: 0, width: 0, height: 0 }
  const rect = canvas.getBoundingClientRect()
  const { width: frameWidth, height: frameHeight } = frozenSize.value
  if (!frameWidth || !frameHeight) {
    return { left: 0, top: 0, width: rect.width, height: rect.height }
  }
  const scale = Math.min(rect.width / frameWidth, rect.height / frameHeight)
  const width = frameWidth * scale
  const height = frameHeight * scale
  return {
    left: (rect.width - width) / 2,
    top: (rect.height - height) / 2,
    width,
    height,
  }
}

const boxCorners = (left: number, top: number, width: number, height: number) => [
  { x: left, y: top },
  { x: left + width, y: top },
  { x: left, y: top + height },
  { x: left + width, y: top + height },
]

const paintAnnotations = (context: CanvasRenderingContext2D) => {
  const area = contentRect()
  if (area.width <= 0 || area.height <= 0) return

  if (frozenImage) {
    context.drawImage(frozenImage, area.left, area.top, area.width, area.height)
  }

  const toPixels = (box: AnnotateBox) => ({
    left: area.left + box.x1 * area.width,
    top: area.top + box.y1 * area.height,
    width: (box.x2 - box.x1) * area.width,
    height: (box.y2 - box.y1) * area.height,
  })

  annotateBoxes.value.forEach((box, index) => {
    const rect = toPixels(box)
    const active = index === selectedBoxIndex.value
    context.lineWidth = active ? 3 : 2
    context.strokeStyle = active ? '#38bdf8' : '#22c55e'
    context.strokeRect(rect.left, rect.top, rect.width, rect.height)

    context.font = '13px sans-serif'
    const label = `${box.label} #${index + 1}`
    const textWidth = context.measureText(label).width
    context.fillStyle = active ? '#38bdf8' : '#22c55e'
    context.fillRect(rect.left, Math.max(0, rect.top - 20), textWidth + 8, 20)
    context.fillStyle = '#ffffff'
    context.fillText(label, rect.left + 4, Math.max(14, rect.top - 6))

    if (active) {
      // 画出四个角的控制点。没有可见手柄的话，没人会想到"可以拖角缩放"
      context.fillStyle = '#38bdf8'
      for (const corner of boxCorners(rect.left, rect.top, rect.width, rect.height)) {
        context.fillRect(corner.x - 4, corner.y - 4, 8, 8)
      }
    }

    // ---- 骨架与关键点 ----
    const points = box.keypoints
    if (points.length) {
      const toPoint = (item: KptPoint) => ({
        x: area.left + item.x * area.width,
        y: area.top + item.y * area.height,
      })

      // 只连「两端都已标注」的线：
      // 连上未标的点会画出根本不存在的骨架，反而让人误以为那些位置是对的。
      context.lineWidth = active ? 2 : 1.5
      context.strokeStyle = active ? 'rgba(56, 189, 248, 0.85)' : 'rgba(34, 197, 94, 0.55)'
      for (const edge of kptSchema.value?.skeleton ?? []) {
        const from = points[edge[0]]
        const to = points[edge[1]]
        if (!from || !to || from.visible === 0 || to.visible === 0) continue
        const start = toPoint(from)
        const end = toPoint(to)
        context.beginPath()
        context.moveTo(start.x, start.y)
        context.lineTo(end.x, end.y)
        context.stroke()
      }

      points.forEach((item, kptIndex) => {
        const position = toPoint(item)
        const isSelected = active && kptIndex === selectedKpt.value
        const isPending = active && kptIndex === pendingKpt.value
        const radius = isSelected || isPending ? 6 : 4

        if (item.visible === 0) {
          // 未标：空心点，明确表示"这里还没有真值"
          context.strokeStyle = isPending ? '#facc15' : '#94a3b8'
          context.lineWidth = isPending ? 2.5 : 1.5
          context.beginPath()
          context.arc(position.x, position.y, radius, 0, Math.PI * 2)
          context.stroke()
        } else {
          context.fillStyle = item.visible === 1 ? '#f59e0b' : '#22c55e'
          context.beginPath()
          context.arc(position.x, position.y, radius, 0, Math.PI * 2)
          context.fill()
          context.strokeStyle = '#0f172a'
          context.lineWidth = 1
          context.stroke()
        }

        if (isSelected || isPending) {
          context.strokeStyle = '#38bdf8'
          context.lineWidth = 2
          context.beginPath()
          context.arc(position.x, position.y, radius + 3, 0, Math.PI * 2)
          context.stroke()
        }

        // 只给选中的实例标序号：全部标上会让画面乱到没法看
        if (active) {
          context.font = '10px sans-serif'
          context.fillStyle = isSelected ? '#38bdf8' : '#e2e8f0'
          context.fillText(String(kptIndex + 1), position.x + radius + 2, position.y - radius - 2)
        }
      })
    }
  })

  if (draftBox.value) {
    const rect = toPixels(draftBox.value)
    context.strokeStyle = '#facc15'
    context.lineWidth = 2
    context.setLineDash([6, 4])
    context.strokeRect(rect.left, rect.top, rect.width, rect.height)
    context.setLineDash([])
  }
}

const pollDetections = async () => {
  const device = selectedDevice.value
  if (!device) return
  try {
    const { data } = await fetchDetections(device.camera_id)
    detectionFrame.value = data
  } catch {
    // 404 表示该摄像头还没有推理结果（AI 服务未启动，或检测功能被关闭）
    detectionFrame.value = null
  }
  render()
}

const stopPolling = () => {
  if (pollTimer !== null) {
    clearInterval(pollTimer)
    pollTimer = null
  }
}

const pollMetrics = async () => {
  try {
    const { data } = await fetchMetrics()
    metricsSnapshot.value = data
  } catch {
    // 404 = AI 服务还没上报过指标
    metricsSnapshot.value = null
  }
}

const stopMetricsPolling = () => {
  if (metricsTimer !== null) {
    clearInterval(metricsTimer)
    metricsTimer = null
  }
}

const startMetricsPolling = () => {
  stopMetricsPolling()
  void pollMetrics()
  metricsTimer = setInterval(pollMetrics, METRICS_INTERVAL_MS)
}

const startPolling = () => {
  stopPolling()
  pollTimer = setInterval(pollDetections, POLL_INTERVAL_MS)
}

// ==================== 数据标注（鼠标框选） ====================
// 为什么要把画面"冻结"下来再标：
//   实时流是活的。直接在播放中的画面上拖框必然产生两类错样本 ——
//   ① 标到一半画面里的人已经走开，框和内容对不上；
//   ② 保存时抓的是"另一个瞬间"的帧，框位置整体错位。
//   所以进入标注模式先抓一帧冻结成图片，所有框都相对这张冻结帧来画；
//   保存后自动再抓一帧，形成"抓帧 → 框选 → 保存"的连续节奏。
//
// 坐标一律归一化（0~1）。画布尺寸、原图尺寸、训练时的 imgsz 三者都不同，
// 只有归一化坐标能在三者之间无损换算。

const clamp01 = (value: number) => (value < 0 ? 0 : value > 1 ? 1 : value)

const setAnnotateMessage = (text: string, kind: 'ok' | 'error' | 'hint' = 'hint') => {
  annotateMessage.value = text
  annotateMessageKind.value = kind
}

// 抓取当前播放画面。flv.js 走 MSE 解码，视频经 Vite/Nginx 同源代理，
// 因此画布不会被标记为"跨域污染"，toDataURL 能正常取到像素。
const captureFrame = () => {
  const video = videoElement.value
  if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
    setAnnotateMessage('视频还没有画面，无法抓帧。请先选一个「有流」的摄像头并等画面出现。', 'error')
    return
  }
  const canvas = document.createElement('canvas')
  canvas.width = video.videoWidth
  canvas.height = video.videoHeight
  const context = canvas.getContext('2d')
  if (!context) {
    setAnnotateMessage('浏览器不支持 2D 画布，无法抓帧。', 'error')
    return
  }
  context.drawImage(video, 0, 0, canvas.width, canvas.height)

  // 用 JPEG 0.92：画质足够训练，体积约为 PNG 的 1/5。
  // 这直接决定了保存一帧要多久、数据库涨多快。
  frozenDataUrl.value = canvas.toDataURL('image/jpeg', 0.92)
  frozenSize.value = { width: canvas.width, height: canvas.height }

  const image = new Image()
  image.onload = () => {
    frozenImage = image
    render()
  }
  image.src = frozenDataUrl.value
}

const loadAnnotateSchema = async () => {
  try {
    const { data } = await fetchAnnotationSchema()
    const classes: string[] = data?.classes ?? []
    if (classes.length) {
      annotateClasses.value = classes
      if (!classes.includes(annotateLabel.value)) {
        annotateLabel.value = classes[0]
      }
    }
    if (data?.pose) {
      // 关键点的定义完全由后端下发：顺序、名字、骨架、个数。
      // 前端不写死任何一条 —— 否则“第 3 个点是左耳”这种事就会两头不一致。
      kptSchema.value = data.pose as KeypointSchema
    }
  } catch {
    // 后端没起来就用默认类别兜底，不影响先把框画出来
  }
}

// 未标的关键点统一放在框心：它们会画成空心灰点，一眼能看出“还没放”。
// 不预先猜位置 —— 猜错的位置比“空着”危险得多：人容易忽略它，
// 于是错误坐标就被当成真值存进了训练集。
const newInstanceKeypoints = (box: { x1: number; y1: number; x2: number; y2: number }): KptPoint[] => {
  if (annotateKind.value !== 'keypoint' || kptCount.value === 0) return []
  const cx = (box.x1 + box.x2) / 2
  const cy = (box.y1 + box.y2) / 2
  return Array.from({ length: kptCount.value }, () => ({ x: cx, y: cy, visible: 0 }))
}

// AI 预标注：用 AI 服务上现成的姿态模型给出关键点初值，人只拖偏掉的点。
// 这是姿态标注能否标到几百帧的关键 —— 纯手点一个实例要一分钟以上。
const runPrelabel = async () => {
  if (!frozenDataUrl.value) {
    setAnnotateMessage('还没有冻结帧，请先点「重新抓帧」。', 'error')
    return
  }
  prelabeling.value = true
  setAnnotateMessage('正在请求 AI 预标注…', 'hint')
  try {
    const { data } = await prelabelFrame(frozenDataUrl.value)
    if (!data?.available) {
      // 预标注不可用不是错误：手工标照样能完成，只是慢一些
      setAnnotateMessage(data?.message || 'AI 预标注不可用，请手工标注。', 'error')
      return
    }
    const persons = data.persons ?? []
    annotateBoxes.value = persons.map((person: any) => ({
      label: person.label || 'person',
      x1: person.x1,
      y1: person.y1,
      x2: person.x2,
      y2: person.y2,
      keypoints: (person.keypoints ?? []).map((point: any) => ({
        x: point.x,
        y: point.y,
        visible: point.visible,
      })),
    }))
    selectedBoxIndex.value = annotateBoxes.value.length ? 0 : -1
    selectedKpt.value = -1
    pendingKpt.value = -1
    render()
    if (!persons.length) {
      setAnnotateMessage(data.message || '本帧没有检出可预标注的人。', 'error')
      return
    }
    const unlabeled = annotateBoxes.value.reduce(
      (total, box) => total + box.keypoints.filter((point) => point.visible === 0).length,
      0,
    )
    setAnnotateMessage(
      `已预标注 ${persons.length} 人（黄色=模型不太确定，灰色=需要手工放点，共 ${unlabeled} 个）。` +
        '拖动偏掉的点即可；全部核对完后保存。',
      'ok',
    )
  } catch (error) {
    const detail = (error as { response?: { data?: { detail?: string } } })?.response?.data?.detail
    setAnnotateMessage(`AI 预标注失败：${detail || (error as Error).message}`, 'error')
  } finally {
    prelabeling.value = false
  }
}

const enterAnnotateMode = async () => {
  annotateMode.value = true
  annotateBoxes.value = []
  selectedBoxIndex.value = -1
  selectedKpt.value = -1
  pendingKpt.value = -1
  draftBox.value = null

  // 停掉推理轮询：画面已经冻结，继续轮询除了浪费带宽没有任何意义；
  // 退出标注模式时会重新开始轮询，检测框自动回来。
  stopPolling()
  await nextTick()
  captureFrame()
  if (annotateMessageKind.value !== 'error') {
    setAnnotateMessage('已冻结当前画面：拖拽鼠标画框，保存后会自动抓取下一帧。', 'hint')
  }
}

const exitAnnotateMode = () => {
  annotateMode.value = false
  annotateBoxes.value = []
  selectedBoxIndex.value = -1
  selectedKpt.value = -1
  pendingKpt.value = -1
  draftBox.value = null
  frozenImage = null
  frozenDataUrl.value = ''
  frozenSize.value = { width: 0, height: 0 }
  annotateMessage.value = ''
  dragging = null
  void nextTick(() => {
    render()
    if (selectedDevice.value && player) {
      startPolling()
    }
  })
}

const toggleAnnotate = () => {
  if (annotateMode.value) {
    exitAnnotateMode()
  } else {
    void enterAnnotateMode()
  }
}

// 鼠标位置 → 归一化坐标。必须减掉黑边偏移（area.left/top），
// 否则一旦画面与画布比例不一致，所有框都会整体偏移。
const toNormalized = (event: PointerEvent) => {
  const canvas = canvasElement.value
  if (!canvas) return { x: 0, y: 0 }
  const rect = canvas.getBoundingClientRect()
  const area = contentRect()
  if (area.width <= 0 || area.height <= 0) return { x: 0, y: 0 }
  return {
    x: clamp01((event.clientX - rect.left - area.left) / area.width),
    y: clamp01((event.clientY - rect.top - area.top) / area.height),
  }
}

const boxFromPoints = (
  a: { x: number; y: number },
  b: { x: number; y: number },
  label: string,
  keypoints: KptPoint[] = [],
): AnnotateBox => ({
  label,
  x1: Math.min(a.x, b.x),
  y1: Math.min(a.y, b.y),
  x2: Math.max(a.x, b.x),
  y2: Math.max(a.y, b.y),
  keypoints,
})

const handleAnnotatePointerDown = (event: PointerEvent) => {
  if (!annotateMode.value || !frozenImage) return
  const canvas = canvasElement.value
  if (!canvas) return
  const area = contentRect()
  if (area.width <= 0 || area.height <= 0) return

  event.preventDefault()
  const point = toNormalized(event)
  const hitX = HANDLE_HIT_PX / area.width
  const hitY = HANDLE_HIT_PX / area.height

  // 0) 正在"放置关键点"：这次点击就是放点。
  //    必须排在所有分支之前，否则会被"命中框内 → 整体拖动"吃掉。
  if (annotateKind.value === 'keypoint' && pendingKpt.value >= 0) {
    const target = selectedBoxIndex.value >= 0 ? annotateBoxes.value[selectedBoxIndex.value] : undefined
    if (target) {
      const points = target.keypoints.map((item, index) =>
        index === pendingKpt.value ? { x: point.x, y: point.y, visible: 2 } : { ...item },
      )
      annotateBoxes.value[selectedBoxIndex.value] = { ...target, keypoints: points }
      selectedKpt.value = pendingKpt.value
      advancePendingKpt(points)
      render()
      return
    }
  }

  // 1) 命中已标过的关键点 → 拖动它
  const kptHit = findKeypoint(point, area)
  if (kptHit) {
    selectedBoxIndex.value = kptHit.boxIndex
    selectedKpt.value = kptHit.kptIndex
    dragging = 'kpt'
    kptDragIndex = kptHit.kptIndex
    dragOrigin = { ...annotateBoxes.value[kptHit.boxIndex] }
    canvas.setPointerCapture(event.pointerId)
    render()
    return
  }

  // 2) 再判选中框的四个角控制点。
  //    顺序很重要：必须先于"命中框内部"，否则角点永远被当作拖动整框，缩放就失效了。
  const index = selectedBoxIndex.value
  const active = index >= 0 ? annotateBoxes.value[index] : undefined
  if (active) {
    const corners = [
      { x: active.x1, y: active.y1 },
      { x: active.x2, y: active.y1 },
      { x: active.x1, y: active.y2 },
      { x: active.x2, y: active.y2 },
    ]
    for (let i = 0; i < corners.length; i += 1) {
      if (
        Math.abs(point.x - corners[i].x) <= hitX &&
        Math.abs(point.y - corners[i].y) <= hitY
      ) {
        dragging = 'resize'
        dragHandleIndex = i
        dragOrigin = { ...active }
        canvas.setPointerCapture(event.pointerId)
        return
      }
    }
  }

  // 3) 命中已有框 → 选中并整体拖动（关键点跟着一起走）
  const hit = annotateBoxes.value.findIndex(
    (box) => point.x >= box.x1 && point.x <= box.x2 && point.y >= box.y1 && point.y <= box.y2,
  )
  if (hit >= 0) {
    selectedBoxIndex.value = hit
    selectedKpt.value = -1
    dragging = 'move'
    dragOrigin = { ...annotateBoxes.value[hit] }
    dragOffset = { x: point.x - dragOrigin.x1, y: point.y - dragOrigin.y1 }
    canvas.setPointerCapture(event.pointerId)
    render()
    return
  }

  // 3) 空白处 → 拉一个新框
  selectedBoxIndex.value = -1
  selectedKpt.value = -1
  dragging = 'new'
  dragStartPoint = point
  draftBox.value = {
    label: annotateLabel.value,
    x1: point.x,
    y1: point.y,
    x2: point.x,
    y2: point.y,
    keypoints: [],
  }
  canvas.setPointerCapture(event.pointerId)
}

const handleAnnotatePointerMove = (event: PointerEvent) => {
  if (!dragging) return
  const point = toNormalized(event)

  if (dragging === 'new') {
    draftBox.value = boxFromPoints(dragStartPoint, point, annotateLabel.value)
    render()
    return
  }

  const origin = dragOrigin
  const index = selectedBoxIndex.value
  if (!origin || index < 0) return

  // 拖关键点：每次都从按下时的快照重算，避免累积误差
  if (dragging === 'kpt') {
    if (kptDragIndex < 0) return
    const points = origin.keypoints.map((item, i) =>
      i === kptDragIndex ? { x: point.x, y: point.y, visible: 2 } : { ...item },
    )
    annotateBoxes.value[index] = { ...origin, keypoints: points }
    render()
    return
  }

  if (dragging === 'move') {
    const width = origin.x2 - origin.x1
    const height = origin.y2 - origin.y1
    // 整体平移时把整个框夹在画面内，而不是只夹左上角，
    // 否则贴着右边拖动会把框压扁（宽高被裁掉）。
    const x1 = Math.min(Math.max(0, point.x - dragOffset.x), 1 - width)
    const y1 = Math.min(Math.max(0, point.y - dragOffset.y), 1 - height)
    // 关键点必须跟着框一起平移，否则人会跑出框外、姿态与框错位
    const dx = x1 - origin.x1
    const dy = y1 - origin.y1
    const keypoints = origin.keypoints.map((item) => ({
      ...item,
      x: clamp01(item.x + dx),
      y: clamp01(item.y + dy),
    }))
    annotateBoxes.value[index] = { ...origin, x1, y1, x2: x1 + width, y2: y1 + height, keypoints }
  } else if (dragging === 'resize') {
    // 拖某个角时，对角固定不动
    let opposite = { x: origin.x1, y: origin.y1 }
    if (dragHandleIndex === 0) opposite = { x: origin.x2, y: origin.y2 }
    else if (dragHandleIndex === 1) opposite = { x: origin.x1, y: origin.y2 }
    else if (dragHandleIndex === 2) opposite = { x: origin.x2, y: origin.y1 }
    // 直接对两点取 min/max：拖动过程中允许"翻过"对角，
    // 框会自然翻转而不是缩成一条线。
    const resized = boxFromPoints(opposite, point, origin.label, origin.keypoints)
    annotateBoxes.value[index] = resized
  }
  render()
}

const handleAnnotatePointerUp = (event: PointerEvent) => {
  if (!dragging) return
  const mode = dragging
  dragging = null
  dragOrigin = null
  const canvas = canvasElement.value
  if (canvas && canvas.hasPointerCapture(event.pointerId)) {
    canvas.releasePointerCapture(event.pointerId)
  }

  if (mode === 'new') {
    const draft = draftBox.value
    draftBox.value = null
    const area = contentRect()
    if (draft && area.width > 0 && area.height > 0) {
      const minX = ANNOTATE_MIN_BOX_PX / area.width
      const minY = ANNOTATE_MIN_BOX_PX / area.height
      // 单击（没拖动）会得到一个 0 尺寸的框，必须丢掉，
      // 否则手一滑就在数据集里留下一个无效框。
      if (draft.x2 - draft.x1 >= minX && draft.y2 - draft.y1 >= minY) {
        const instance: AnnotateBox = {
          ...draft,
          label: annotateLabel.value,
          keypoints: newInstanceKeypoints(draft),
        }
        annotateBoxes.value.push(instance)
        selectedBoxIndex.value = annotateBoxes.value.length - 1
        selectedKpt.value = -1
        // 姿态模式：画完框直接进入"放第一个点"的状态，省掉一次点击
        pendingKpt.value =
          annotateKind.value === 'keypoint' && instance.keypoints.length ? 0 : -1
        if (pendingKpt.value >= 0) {
          setAnnotateMessage(
            `框好了。现在点画面放置「${kptName(pendingKpt.value)}」，放完自动跳下一个点。`,
            'hint',
          )
        }
      }
    }
  }
  render()
}

const selectBox = (index: number) => {
  selectedBoxIndex.value = index
  selectedKpt.value = -1
  pendingKpt.value = -1
  render()
}

const removeBox = (index: number) => {
  if (index < 0 || index >= annotateBoxes.value.length) return
  annotateBoxes.value.splice(index, 1)
  selectedBoxIndex.value = Math.min(selectedBoxIndex.value, annotateBoxes.value.length - 1)
  selectedKpt.value = -1
  pendingKpt.value = -1
  render()
}

const clearBoxes = () => {
  annotateBoxes.value = []
  selectedBoxIndex.value = -1
  selectedKpt.value = -1
  pendingKpt.value = -1
  draftBox.value = null
  render()
}

// 在实例的关键点列表里找指针附近那个点。
// 只认 visible > 0 的点：未标的点全部叠在框心，抓起来没有意义。
const findKeypoint = (
  point: { x: number; y: number },
  area: { width: number; height: number },
) => {
  if (annotateKind.value !== 'keypoint') return null
  const toleranceX = KPT_HIT_PX / area.width
  const toleranceY = KPT_HIT_PX / area.height

  // 先看当前选中的实例，再看其它 —— 多人重叠时这最符合直觉
  const order = [selectedBoxIndex.value, ...annotateBoxes.value.map((_, index) => index)]
  let best: { boxIndex: number; kptIndex: number; distance: number } | null = null
  for (const boxIndex of order) {
    const box = annotateBoxes.value[boxIndex]
    if (!box) continue
    for (let kptIndex = 0; kptIndex < box.keypoints.length; kptIndex += 1) {
      const item = box.keypoints[kptIndex]
      if (item.visible === 0) continue
      const dx = Math.abs(item.x - point.x) / toleranceX
      const dy = Math.abs(item.y - point.y) / toleranceY
      if (dx > 1 || dy > 1) continue
      const distance = dx * dx + dy * dy
      if (best === null || distance < best.distance) {
        best = { boxIndex, kptIndex, distance }
      }
    }
  }
  return best
}

// 放完一个点自动跳到下一个未标的点 —— 这是姿态标注最顺手的节奏。
const advancePendingKpt = (points: KptPoint[]) => {
  const next = points.findIndex((item) => item.visible === 0)
  pendingKpt.value = next
  setAnnotateMessage(
    next >= 0
      ? `已放置，接着放「${kptName(next)}」`
      : `本实例 ${kptCount.value} 个点都放好了，继续标下一个人或保存。`,
    next >= 0 ? 'hint' : 'ok',
  )
}

// 从点名列里点选：已有坐标的点只是选中，未标的点则进入"下一个点击就放它"的状态
const pickKeypoint = (index: number) => {
  if (selectedBoxIndex.value < 0) {
    setAnnotateMessage('请先点选一个人（或先拖一个框），再标它的关键点。', 'error')
    return
  }
  selectedKpt.value = index
  const box = annotateBoxes.value[selectedBoxIndex.value]
  const item = box?.keypoints?.[index]
  if (item && item.visible === 0) {
    pendingKpt.value = index
    setAnnotateMessage(`点画面放置「${kptName(index)}」`, 'hint')
  } else {
    pendingKpt.value = -1
    setAnnotateMessage(`已选中「${kptName(index)}」，可直接拖它；O 标为遮挡。`, 'hint')
  }
  render()
}

const setKeypointState = (index: number, visible: number) => {
  const boxIndex = selectedBoxIndex.value
  const box = boxIndex >= 0 ? annotateBoxes.value[boxIndex] : undefined
  if (!box) return
  const points = box.keypoints.map((item, i) =>
    i === index ? { ...item, visible } : { ...item },
  )
  annotateBoxes.value[boxIndex] = { ...box, keypoints: points }
  selectedKpt.value = index
  pendingKpt.value = visible === 0 ? index : -1
  setAnnotateMessage(
    visible === 0
      ? `「${kptName(index)}」已标为未标（保存时该点会被忽略）`
      : `「${kptName(index)}」已标为${
          visible === 1 ? '遮挡（参与训练）' : '可见'
        }`,
    'hint',
  )
  render()
}

// 改类别时同步改选中框：标到一半发现选错类别是常事，
// 让用户重新拉一遍框是明显的体验缺陷。
const onAnnotateLabelChange = () => {
  const index = selectedBoxIndex.value
  const box = index >= 0 ? annotateBoxes.value[index] : undefined
  if (box) {
    annotateBoxes.value[index] = { ...box, label: annotateLabel.value }
    render()
  }
}

const handleAnnotateKey = (event: KeyboardEvent) => {
  if (!annotateMode.value) return
  const target = event.target as HTMLElement | null
  // 正在输入框里打字时不要抢键
  if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return

  if (event.key === 'Delete' || event.key === 'Backspace') {
    // 选中了关键点 → 只把"这一个点"清掉（v=0，训练时被忽略）。
    // 不直接删整个实例：点错一下就把整帧的框删掉太伤了，且不可撤销。
    if (annotateKind.value === 'keypoint' && selectedKpt.value >= 0) {
      event.preventDefault()
      setKeypointState(selectedKpt.value, 0)
      return
    }
    if (selectedBoxIndex.value >= 0) {
      event.preventDefault()
      removeBox(selectedBoxIndex.value)
    }
  } else if (event.key.toLowerCase() === 'o') {
    // 遮挡点：位置看得见但被挡住。它参与训练，但不强迫模型“必须看清”
    if (annotateKind.value === 'keypoint' && selectedKpt.value >= 0) {
      event.preventDefault()
      setKeypointState(selectedKpt.value, 1)
    }
  } else if (event.key === 'Escape') {
    draftBox.value = null
    selectedBoxIndex.value = -1
    selectedKpt.value = -1
    pendingKpt.value = -1
    render()
  }
}

const saveFrame = async () => {
  if (!frozenDataUrl.value) {
    setAnnotateMessage('还没有冻结帧，请先点「重新抓帧」。', 'error')
    return
  }
  const boxCount = annotateBoxes.value.length
  // 关键点落在框外通常意味着误点（或框本身偏了）。
  // 这类样本进训练集是纯噪声，而且训练日志里完全看不出来，
  // 所以在保存时就提醒 —— 只提醒不阻断：框略偏时点落在框外是正常的。
  const outsidePoints = annotateBoxes.value.reduce(
    (total, box) =>
      total +
      box.keypoints.filter(
        (point) =>
          point.visible > 0 &&
          (point.x < box.x1 - 0.02 ||
            point.x > box.x2 + 0.02 ||
            point.y < box.y1 - 0.02 ||
            point.y > box.y2 + 0.02),
      ).length,
    0,
  )
  annotateSaving.value = true
  try {
    const { data } = await createAnnotationFrame({
      camera_id: selectedDevice.value?.camera_id ?? '',
      image_base64: frozenDataUrl.value,
      boxes: annotateBoxes.value.map((box) => ({
        label: box.label,
        x1: box.x1,
        y1: box.y1,
        x2: box.x2,
        y2: box.y2,
        // 框模式下没有关键点，后端允许空数组（那一帧只用于检测训练）
        keypoints: box.keypoints.map((point) => ({ ...point })),
      })),
    })
    const dropped: string[] = data?.dropped ?? []
    if (dropped.length) {
      // 被丢弃的框必须让使用者看到。静默忽略的话，人会一直以为标好的框都存进去了，
      // 直到训练效果不对才回头查，成本极高。
      setAnnotateMessage(
        `已保存 #${data.id}，但有 ${dropped.length} 个框被忽略：${dropped.join('；')}`,
        'error',
      )
    } else if (boxCount === 0) {
      setAnnotateMessage(`已保存 #${data.id} —— 负样本（画面内无目标），已抓取下一帧。`, 'ok')
    } else if (outsidePoints > 0) {
      setAnnotateMessage(
        `已保存 #${data.id}，共 ${boxCount} 个框，但有 ${outsidePoints} 个关键点落在框外` +
          '（通常是误点，或框本身偏了）。建议回「标注数据集」页面核对这一帧。',
        'error',
      )
    } else {
      setAnnotateMessage(`已保存 #${data.id}，共 ${boxCount} 个框。已抓取下一帧，继续标注。`, 'ok')
    }
    annotateBoxes.value = []
    selectedBoxIndex.value = -1
    // 保存后立刻抓下一帧，省掉一次点击 —— 连续标注靠的就是这个节奏
    captureFrame()
  } catch (error) {
    const detail = (error as { response?: { data?: { detail?: string } } })?.response?.data?.detail
    setAnnotateMessage(`保存失败：${detail || (error as Error).message || '未知错误'}`, 'error')
  } finally {
    annotateSaving.value = false
  }
}

const handleResize = () => {
  render()
}

const playSelectedDevice = async (device: Device) => {
  selectedDevice.value = device
  errorMessage.value = ''
  // 切换摄像头时先停掉旧的轮询，避免把上一路的框画到新画面上
  stopPolling()
  detectionFrame.value = null
  destroyPlayer()
  // 切换摄像头时若还在标注模式，先把标注状态收掉：冻结帧属于上一路画面，
  // 继续标下去会把 A 摄像头的画面存成 B 摄像头的样本。
  if (annotateMode.value) {
    exitAnnotateMode()
  }
  await nextTick()
  render()

  if (!videoElement.value) {
    return
  }
  if (!hasLiveStream(device)) {
    errorMessage.value = `摄像头「${device.name}」当前没有推流，请确认 AI 服务已启动且该摄像头 RTSP 可访问。`
    return
  }
  if (!flvjs.isSupported()) {
    errorMessage.value = '当前浏览器不支持 FLV 播放，请使用 Chrome 或 Edge。'
    return
  }

  player = flvjs.createPlayer(
    {
      type: 'flv',
      url: streamUrl(device),
      isLive: true,
      hasAudio: false,
    },
    // 直播场景必须开启追帧，否则延迟会越积越大
    { enableStashBuffer: false, stashInitialSize: 128, autoCleanupSourceBuffer: true },
  )
  player.attachMediaElement(videoElement.value)
  player.on(flvjs.Events.ERROR, () => {
    errorMessage.value = `无法播放「${device.name}」，视频流可能已中断，请稍后重试。`
  })
  player.load()
  // 同「多模型分析」页：flv.js 的 play() 返回 `void | Promise<void>`，
  // 包一层 Promise.resolve 才能安全地挂 catch（类型检查用）。
  Promise.resolve(player.play()).catch(() => {
    errorMessage.value = '浏览器阻止了自动播放，请点击视频播放按钮。'
  })

  // 播放建立后开始拉取检测框
  await pollDetections()
  startPolling()
  startMetricsPolling()
}

const loadDevices = async () => {
  loading.value = true
  errorMessage.value = ''
  mediaHint.value = ''
  try {
    const [deviceResponse, streamResponse] = await Promise.all([fetchDevices(), fetchStreams()])
    devices.value = deviceResponse.data

    const streamData = streamResponse.data
    if (streamData?.online) {
      liveStreams.value = new Set(
        (streamData.streams || []).map((item: { stream: string }) => item.stream),
      )
      if (liveStreams.value.size === 0) {
        mediaHint.value = 'ZLMediaKit 正常，但当前没有任何推流。请启动 AI 服务。'
      }
    } else {
      liveStreams.value = new Set()
      mediaHint.value = streamData?.error || 'ZLMediaKit 不可用，请确认流媒体服务已启动。'
    }

    // 优先播放真的有流的设备，避免选中无流的测试设备导致黑屏
    const target = devices.value.find(hasLiveStream) || devices.value[0]
    if (target) {
      await playSelectedDevice(target)
    }
  } catch (error) {
    errorMessage.value = '设备加载失败，请确认后端服务已启动。'
    console.error('load video page failed', error)
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  loadDevices()
  loadAnnotateSchema()
  window.addEventListener('resize', handleResize)
  window.addEventListener('keydown', handleAnnotateKey)
})
onBeforeUnmount(() => {
  stopPolling()
  stopMetricsPolling()
  destroyPlayer()
  window.removeEventListener('resize', handleResize)
  window.removeEventListener('keydown', handleAnnotateKey)
})
</script>

<template>
  <main class="page">
    <header class="header">
      <h1>视频监控</h1>
      <div class="header-meta">
        <span>设备数量：{{ devices.length }}</span>
        <span class="live-count">有流：{{ liveCount }}</span>
        <button @click="loadDevices">刷新</button>
      </div>
    </header>

    <section class="stream-panel">
      <div class="stream-tabs">
        <button
          v-for="device in devices"
          :key="device.camera_id"
          :class="{ active: selectedDevice?.camera_id === device.camera_id }"
          @click="playSelectedDevice(device)"
        >
          {{ device.name }}
          <span class="stream-badge" :class="hasLiveStream(device) ? 'ok' : 'off'">
            {{ hasLiveStream(device) ? '有流' : '无流' }}
          </span>
        </button>
      </div>

      <!-- 数据标注工具条。标注是"顺手做一次"的动作，所以直接放在视频上方，
           不藏进二级页面；画完保存即可进数据集，不用切页面。 -->
      <div class="annotate-bar">
        <button :class="{ active: annotateMode }" @click="toggleAnnotate">
          {{ annotateMode ? '退出标注模式' : '开始标注（鼠标框选）' }}
        </button>

        <template v-if="annotateMode">
          <span class="kind-switch">
            <button :class="{ active: annotateKind === 'box' }" @click="setAnnotateKind('box')">
              矩形框
            </button>
            <button
              :class="{ active: annotateKind === 'keypoint' }"
              @click="setAnnotateKind('keypoint')"
            >
              关键点{{ kptSchema ? `（${kptSchema.keypoint_count} 点）` : '' }}
            </button>
          </span>
          <label class="annotate-field">
            类别
            <select v-model="annotateLabel" @change="onAnnotateLabelChange">
              <option v-for="name in annotateClasses" :key="name" :value="name">{{ name }}</option>
            </select>
          </label>
          <span class="annotate-count">
            本帧 {{ annotateBoxes.length }} 个框<template v-if="annotateKind === 'keypoint'">
              ，已标 {{ labeledKptTotal }}/{{ annotateBoxes.length * kptCount }} 个点</template
            >
          </span>
          <button
            v-if="annotateKind === 'keypoint'"
            :disabled="prelabeling || !frozenDataUrl"
            @click="runPrelabel"
          >
            {{ prelabeling ? '预标注中…' : 'AI 预标注' }}
          </button>
          <button @click="captureFrame()">重新抓帧</button>
          <button :disabled="annotateBoxes.length === 0" @click="clearBoxes">清空本帧</button>
          <button class="primary" :disabled="annotateSaving" @click="saveFrame">
            {{ annotateSaving ? '保存中…' : '保存到数据集' }}
          </button>
        </template>

        <span class="annotate-hint">
          {{
            !annotateMode
              ? '进入标注模式会冻结当前画面；姿态标注支持 AI 预标注 + 人工微调，用于训练睡岗模型'
              : annotateKind === 'box'
                ? '拖拽画框 · 点框选中后可拖动 / 拖四个角缩放 · Delete 删除 · Esc 取消 · 不画框直接保存 = 负样本'
                : '框内拖动 = 平移整个人（点跟着走）· 拖点 = 改点 · 点名列选点后点画面 = 放点 · O = 标遮挡 · Delete = 该点未标'
          }}
        </span>
      </div>
      <p v-if="annotateMode && annotateMessage" class="annotate-message" :class="annotateMessageKind">
        {{ annotateMessage }}
      </p>

      <div class="video-box">
        <!-- 画布与视频放在同一个等比容器里，用绝对定位完全重叠，
             这样归一化检测框能与画面像素严格对齐 -->
        <div class="video-stage" :style="{ aspectRatio: stageAspect }">
          <video ref="videoElement" controls autoplay muted class="video-player" />
          <!-- 标注模式下把画布设为可交互（其余时候 pointer-events: none，不能挡住播放控件） -->
          <canvas
            ref="canvasElement"
            class="detection-layer"
            :class="{ annotating: annotateMode }"
            @pointerdown="handleAnnotatePointerDown"
            @pointermove="handleAnnotatePointerMove"
            @pointerup="handleAnnotatePointerUp"
            @pointercancel="handleAnnotatePointerUp"
          />
          <div v-if="annotateMode" class="freeze-badge">
            已冻结画面 · 标注的目标就是这一帧
          </div>
          <div v-else-if="detectionFrame?.alarm" class="alarm-badge">
            实时告警：{{ detectionFrame.alarm_type === 'sleeping' ? '睡岗' : '离岗' }}
          </div>
        </div>

        <!-- 标注模式下的人工框清单：点选、删除，并能直观看到每个框的像素尺寸 -->
        <div v-if="annotateMode" class="box-list">
          <span v-if="annotateBoxes.length === 0" class="box-empty">
            还没有框。在画面上拖拽鼠标画框即可；如果一个目标都没有，直接保存就是一张负样本
            （负样本能显著降低误检，别跳过）。
          </span>
          <button
            v-for="(box, index) in annotateBoxes"
            :key="index"
            class="box-chip"
            :class="{ active: index === selectedBoxIndex }"
            @click="selectBox(index)"
          >
            #{{ index + 1 }} {{ box.label }}{{ boxKptSummary(box) }}
            {{ Math.round((box.x2 - box.x1) * frozenSize.width) }}×{{
              Math.round((box.y2 - box.y1) * frozenSize.height)
            }}px
            <span class="box-remove" @click.stop="removeBox(index)">×</span>
          </button>
        </div>

        <!-- 关键点清单：姿态标注的主控面板。
             点名字 → 在画面上点一下放下这个点 → 自动跳到下一个未标的点。 -->
        <div
          v-if="annotateMode && annotateKind === 'keypoint' && selectedInstance"
          class="kpt-panel"
        >
          <div class="kpt-head">
            <strong>第 {{ selectedBoxIndex + 1 }} 个人的关键点</strong>
            <span v-if="pendingKpt >= 0" class="kpt-pending-hint">
              下一个要放：{{ kptName(pendingKpt) }}（点画面上对应的位置）
            </span>
            <span v-else class="kpt-done-hint">
              {{ kptSchema?.label }} · 拖动偏掉的点即可
            </span>
          </div>
          <div class="kpt-chips">
            <button
              v-for="(name, index) in kptNamesZh"
              :key="name"
              class="kpt-chip"
              :class="{
                active: index === selectedKpt,
                pending: index === pendingKpt,
                occluded: pointState(index) === 1,
                unset: pointState(index) === 0,
              }"
              @click="pickKeypoint(index)"
            >
              <span class="kpt-dot" />
              {{ index + 1 }}·{{ name }}
              <em>{{ pointStateLabel(index) }}</em>
            </button>
          </div>
        </div>

        <div v-if="selectedDevice && !errorMessage && !annotateMode" class="detection-meta">
          <span>画面内人员：{{ liveDetectionCount }}</span>
          <span v-if="detectionFrame" :class="{ stale: detectionFrame.stale }">
            {{ detectionFrame.stale ? '推理已停止（AI 服务未运行）' : `检测更新于 ${detectionFrame.age_seconds} 秒前` }}
          </span>
          <span v-else class="stale">暂无检测数据（AI 服务未启动）</span>

          <!-- 睡岗双条件判定进度：让运维一眼看出"为什么还没报警" -->
          <template v-if="sleepingProgress">
            <span
              class="progress-chip"
              :class="{ met: sleepingProgress.posture_seconds >= sleepingProgress.required_posture_seconds }"
            >
              睡姿 {{ sleepingProgress.posture_seconds.toFixed(0) }}/{{ sleepingProgress.required_posture_seconds.toFixed(0) }}s
            </span>
            <span
              class="progress-chip"
              :class="{ met: sleepingProgress.still_seconds >= sleepingProgress.required_still_seconds }"
            >
              静止 {{ sleepingProgress.still_seconds.toFixed(0) }}/{{ sleepingProgress.required_still_seconds.toFixed(0) }}s
            </span>
            <span class="progress-hint">（两项同时达标才会截图入库）</span>
          </template>
        </div>

        <p v-if="loading" class="video-message">正在加载设备...</p>
        <p v-else-if="devices.length === 0" class="video-message">
          暂无设备，请先在设备管理中添加摄像头。
        </p>
        <p v-else-if="errorMessage" class="video-message">{{ errorMessage }}</p>
      </div>

      <!-- 运行指标：推理耗时 / 推流耗时 -->
      <div v-if="selectedMetrics" class="metrics-panel">
        <div class="metric-group">
          <span class="metric-title">推理耗时</span>
          <span class="metric-item">
            当前 <strong>{{ selectedMetrics.inference.total_ms.last }}</strong> ms
          </span>
          <span class="metric-item">平均 {{ selectedMetrics.inference.total_ms.avg }} ms</span>
          <span class="metric-item">P95 {{ selectedMetrics.inference.total_ms.p95 }} ms</span>
          <span class="metric-item">最大 {{ selectedMetrics.inference.total_ms.max }} ms</span>
          <span class="metric-sub">
            （网络 {{ selectedMetrics.inference.network_ms.avg }}ms /
            预处理 {{ selectedMetrics.inference.preprocess_ms.avg }}ms /
            后处理 {{ selectedMetrics.inference.postprocess_ms.avg }}ms）
          </span>
        </div>

        <div class="metric-group">
          <span class="metric-title">推流耗时</span>
          <template v-if="selectedMetrics.push.ready_ms !== null">
            <span class="metric-item">
              最近 <strong>{{ selectedMetrics.push.ready_ms }}</strong> ms
            </span>
            <span class="metric-item">平均 {{ selectedMetrics.push.avg_ready_ms }} ms</span>
            <span class="metric-item">采样 {{ selectedMetrics.push.samples }} 次</span>
          </template>
          <span v-else class="metric-item muted">尚未测到（等待流建立）</span>
          <span class="metric-sub">（FFmpeg 启动 → 流在 ZLMediaKit 中可播放）</span>
        </div>

        <div class="metric-group">
          <span class="metric-title">运行信息</span>
          <span class="metric-item">累计推理 {{ selectedMetrics.inference.total_ms.count }} 帧</span>
          <span class="metric-item">模型 {{ metricsSnapshot?.weights || '-' }}</span>
        </div>

        <div v-if="backendSummary.length" class="metric-group">
          <span class="metric-title">推理后端</span>
          <span
            v-for="row in backendSummary"
            :key="row.label"
            class="metric-item"
            :class="{ 'metric-warn': row.warn }"
          >
            {{ row.label }} <strong>{{ row.value }}</strong>
            <span v-if="row.warn">⚠️</span>
          </span>
        </div>

        <p v-if="selectedMetrics.last_error" class="metric-error">最近错误：{{ selectedMetrics.last_error }}</p>
      </div>

      <p v-if="mediaHint" class="media-hint">{{ mediaHint }}</p>
    </section>
  </main>
</template>

<style scoped>
.page {
  max-width: 1200px;
  margin: 0 auto;
  padding: 32px 20px;
  color: #1f2937;
}

.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 20px;
}

.header-meta {
  display: flex;
  align-items: center;
  gap: 14px;
  color: #475569;
  font-size: 14px;
}

.live-count {
  color: #16a34a;
  font-weight: 600;
}

.stream-badge {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 6px;
  border-radius: 999px;
  font-size: 11px;
}

.stream-badge.ok {
  background: #dcfce7;
  color: #15803d;
}

.stream-badge.off {
  background: #fee2e2;
  color: #b91c1c;
}

.media-hint {
  margin: 12px 0 0;
  padding: 10px 12px;
  background: #fef3c7;
  border: 1px solid #fcd34d;
  border-radius: 8px;
  color: #92400e;
  font-size: 13px;
}

.metrics-panel {
  margin-top: 12px;
  padding: 12px 14px;
  background: #f1f5f9;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  font-size: 13px;
  color: #334155;
}

.metric-group {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 12px;
}

.metric-title {
  min-width: 68px;
  font-weight: 600;
  color: #0f172a;
}

.metric-item strong {
  color: #1d4ed8;
  font-size: 15px;
}

.metric-item.muted {
  color: #94a3b8;
}

/* 告警态：例如"请求了 GPU 却实际跑在 CPU" */
.metric-item.metric-warn strong {
  color: #b91c1c;
}

.metric-sub {
  color: #64748b;
  font-size: 12px;
}

.metric-error {
  margin: 0;
  color: #b91c1c;
  font-size: 12px;
}

.stream-panel {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 20px;
}

.stream-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 20px;
}

button {
  border: 1px solid #d1d5db;
  background: white;
  color: #374151;
  border-radius: 8px;
  padding: 8px 12px;
  cursor: pointer;
}

button.active {
  background: #2563eb;
  color: white;
  border-color: #2563eb;
}

button.primary {
  background: #16a34a;
  color: white;
  border-color: #16a34a;
  font-weight: 600;
}

button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.annotate-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
  margin-bottom: 14px;
  padding: 10px 12px;
  background: #eef2ff;
  border: 1px solid #c7d2fe;
  border-radius: 10px;
  font-size: 13px;
}

.annotate-field {
  display: flex;
  align-items: center;
  gap: 6px;
  color: #3730a3;
}

.annotate-field select {
  padding: 6px 8px;
  border: 1px solid #d1d5db;
  border-radius: 6px;
  background: white;
}

.annotate-count {
  color: #3730a3;
  font-weight: 600;
}

.annotate-hint {
  color: #64748b;
  font-size: 12px;
}

.annotate-message {
  margin: 0 0 12px;
  padding: 8px 12px;
  border-radius: 8px;
  font-size: 13px;
}

.annotate-message.hint {
  background: #f1f5f9;
  color: #475569;
}

.annotate-message.ok {
  background: #dcfce7;
  color: #15803d;
}

.annotate-message.error {
  background: #fee2e2;
  color: #b91c1c;
}

.freeze-badge {
  position: absolute;
  top: 12px;
  left: 12px;
  padding: 6px 12px;
  border-radius: 6px;
  background: rgb(56 189 248 / 90%);
  color: #0f172a;
  font-size: 13px;
  font-weight: 600;
}

.box-list {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 10px 14px;
  background: #1e293b;
  color: #cbd5e1;
  font-size: 13px;
}

.box-empty {
  color: #94a3b8;
  line-height: 1.6;
}

.box-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid #334155;
  background: #0f172a;
  color: #cbd5e1;
  font-size: 12px;
}

.box-chip.active {
  border-color: #38bdf8;
  background: #0c4a6e;
  color: #e0f2fe;
}

.box-remove {
  padding: 0 2px;
  color: #f87171;
  font-weight: 700;
  cursor: pointer;
}

/* 标注类型切换：做成一体式按钮，让人一眼看出这是"二选一" */
.kind-switch {
  display: inline-flex;
  border: 1px solid #c7d2fe;
  border-radius: 8px;
  overflow: hidden;
}

.kind-switch button {
  border: none;
  border-radius: 0;
  padding: 8px 12px;
  background: white;
}

.kind-switch button.active {
  background: #4338ca;
  color: white;
}

.kpt-panel {
  padding: 10px 14px;
  background: #0b1220;
  border-top: 1px solid #1e293b;
  color: #cbd5e1;
  font-size: 13px;
}

.kpt-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 12px;
  margin-bottom: 8px;
}

.kpt-pending-hint {
  color: #facc15;
  font-weight: 600;
}

.kpt-done-hint {
  color: #94a3b8;
}

.kpt-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.kpt-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid #334155;
  background: #0f172a;
  color: #cbd5e1;
  font-size: 12px;
}

.kpt-chip em {
  color: #94a3b8;
  font-style: normal;
  font-size: 11px;
}

/* 已标可见 / 遮挡 / 未标 三种状态的色点，与画布上的颜色一一对应 */
.kpt-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #22c55e;
}

.kpt-chip.occluded .kpt-dot {
  background: #f59e0b;
}

.kpt-chip.unset .kpt-dot {
  background: transparent;
  border: 1.5px solid #94a3b8;
}

.kpt-chip.active {
  border-color: #38bdf8;
  background: #0c4a6e;
  color: #e0f2fe;
}

.kpt-chip.pending {
  border-color: #facc15;
  box-shadow: 0 0 0 2px rgb(250 204 21 / 25%);
}

.video-box {
  background: #0f172a;
  border-radius: 12px;
  overflow: hidden;
}

.video-stage {
  position: relative;
  width: 100%;
  background: #000;
}

.video-player {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  /* contain 保证不裁切画面；容器比例已与视频一致，因此不会产生黑边 */
  object-fit: contain;
  background: black;
}

.detection-layer {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  /* 画布不能挡住视频控件 */
  pointer-events: none;
}

/* 标注模式下画布必须能接收鼠标事件，否则“鼠标框选”无从谈起。
   同时要关掉 touch-action，否则触摸/触控板拖动会被浏览器当作滚动手势而丢掉 pointermove。 */
.detection-layer.annotating {
  pointer-events: auto;
  cursor: crosshair;
  touch-action: none;
}

.alarm-badge {
  position: absolute;
  top: 12px;
  right: 12px;
  padding: 6px 12px;
  border-radius: 6px;
  background: #dc2626;
  color: #fff;
  font-size: 13px;
  font-weight: 600;
  animation: alarm-pulse 1s ease-in-out infinite;
}

@keyframes alarm-pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.45; }
}

.detection-meta {
  display: flex;
  gap: 18px;
  padding: 10px 14px;
  background: #1e293b;
  color: #cbd5e1;
  font-size: 13px;
}

.detection-meta .stale {
  color: #fbbf24;
}

.progress-chip {
  padding: 2px 8px;
  border-radius: 999px;
  background: #334155;
  color: #cbd5e1;
  font-size: 12px;
}

/* 达标高亮：两个条件都变绿时，说明马上就要产生告警截图了 */
.progress-chip.met {
  background: #14532d;
  color: #86efac;
  font-weight: 600;
}

.progress-hint {
  color: #94a3b8;
  font-size: 12px;
}

.video-message {
  margin: 0;
  padding: 24px;
  color: #cbd5e1;
  text-align: center;
}
</style>
