<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import flvjs from 'flv.js'
import {
  fetchAnalysis,
  fetchAnalysisTasks,
  fetchDevices,
  fetchMetrics,
  fetchStreams,
  type AnalysisFace,
  type AnalysisFrameView,
  type AnalysisTaskMeta,
  type AnalysisTrack,
} from '../api'

// ===========================================================================
// 多模型分析页
//
// 与视频页的区别：视频页只画"检测框 + 姿态"，这里额外叠加多模型结果：
//   · 深度估计      —— 半透明伪彩热力图（近=暖色）+ 每个人的距离标签
//   · 人脸检测      —— 人脸框；勾选"人脸打码"时在框上盖马赛克（隐私）
//   · 目标跟踪      —— 每人一个稳定的 #id + 最近轨迹
//   · ReID          —— 每个 id 的全局身份 G<号>（跨摄像头保持）
//
// 两个设计口径（和视频页一致，不要改）：
//   1. 坐标一律**归一化 0~1**，前端按舞台尺寸换算 —— 播放尺寸 ≠ 原始帧尺寸。
//   2. `stale` 表示 AI 侧已停止上报，必须**清空**叠加层，
//      否则会残留"冻结的旧框"误导值班人员。
// ===========================================================================

type Device = {
  camera_id: string
  name: string
  location?: string | null
  ip?: string | null
  status?: string | null
}

type MetricsTask = {
  latency_ms?: { avg: number; p50: number; p95: number; max: number; count: number }
  errors?: number
}

type MetricsSnapshot = {
  age_seconds?: number
  weights?: string | null
  cameras?: Record<string, { tasks?: Record<string, MetricsTask> }>
}

const POLL_INTERVAL_MS = 1000        // AI 侧默认 5 秒上报一次，这里 1 秒轮询足够跟手
const METRICS_INTERVAL_MS = 5000
const TRAIL_LENGTH = 24              // 轨迹尾巴保留多少个点
// 各任务"多久没更新算过期"。按任务自己的频率判断，不能一刀切：
// 人脸是 0.5fps、深度 1fps，用同一个阈值会让它们一直显示成过期。
// ⚠️ 下限还有一条硬约束：**必须 > 上报间隔（ANALYSIS_REPORT_SEC，默认 5s）**。
//    多模型结果是每 5 秒上报一批的，即使任务本身 4fps，前端看到的 task_age
//    也在 0~5 秒之间抖动 —— 阈值设 3 秒会让姿态/跟踪周期性显示"数据偏旧"，
//    明明一切正常却像在报故障。所以要给上报间隔留出余量（5 + 自身周期 + 抖动）。
const TASK_TTL_SECONDS: Record<string, number> = {
  pose: 8,
  track: 8,
  depth: 8,
  reid: 8,
  face: 12,
}

const videoElement = ref<HTMLVideoElement | null>(null)
const canvasElement = ref<HTMLCanvasElement | null>(null)

const devices = ref<Device[]>([])
const liveStreams = ref<Set<string>>(new Set())
const selectedDevice = ref<Device | null>(null)
const analysis = ref<AnalysisFrameView | null>(null)
const taskCatalog = ref<AnalysisTaskMeta[]>([])
const metrics = ref<MetricsSnapshot | null>(null)
const loading = ref(false)
const errorMessage = ref('')

// 图层开关：默认全开，但"人脸打码"默认开启（隐私优先）
const layers = ref({
  depth: true,
  face: true,
  mosaic: true,
  track: true,
  trail: true,
  reid: true,
})

let player: flvjs.Player | null = null
let pollTimer: ReturnType<typeof setInterval> | null = null
let metricsTimer: ReturnType<typeof setInterval> | null = null

// 深度伪彩图与马赛克都复用同一个离屏 canvas / Image，避免每帧重新解码
let depthImage: HTMLImageElement | null = null
let depthImageKey = ''
const mosaicCanvas = document.createElement('canvas')

// 轨迹尾巴：track_id → 归一化中心点序列（每个摄像头独立，切设备时清空）
const trails = new Map<number, Array<[number, number]>>()

const mediaBaseUrl = (import.meta.env.VITE_MEDIA_BASE_URL || '') as string
const streamUrl = (device: Device) => `${mediaBaseUrl}/live/${device.camera_id}.live.flv`
const hasLiveStream = (device: Device) => liveStreams.value.has(device.camera_id)
const liveCount = computed(() => devices.value.filter(hasLiveStream).length)

const currentTasks = computed(() => analysis.value?.tasks || {})
const currentTrack = computed(() => currentTasks.value.track)
const currentFace = computed(() => currentTasks.value.face)
const currentDepth = computed(() => currentTasks.value.depth)
const currentReid = computed(() => currentTasks.value.reid)
const currentPose = computed(() => currentTasks.value.pose)

/** 某个任务现在是否"有新鲜数据"（按任务自己的 TTL 判断） */
const taskFresh = (name: string) => {
  const frame = analysis.value
  if (!frame || frame.stale) return false
  if (!(name in currentTasks.value)) return false
  const age = frame.task_age_seconds?.[name] ?? frame.age_seconds ?? 0
  return age <= (TASK_TTL_SECONDS[name] ?? 5)
}

/** 任务面板：把"有没有数据 / 为什么没有"讲清楚 */
const taskRows = computed(() =>
  taskCatalog.value.map((item) => {
    const payload = currentTasks.value[item.name] as { error?: string; latency_ms?: number } | undefined
    const configured = item.enabled !== false && item.available !== false
    let status = '无数据'
    let tone = 'muted'
    if (payload?.error) {
      status = `执行出错：${payload.error.slice(0, 40)}`
      tone = 'error'
    } else if (item.reported && item.available === false) {
      status = item.reason || '不可用'
      tone = 'error'
    } else if (payload && taskFresh(item.name)) {
      status = '正常'
      tone = 'ok'
    } else if (payload) {
      status = `数据偏旧（${(analysis.value?.task_age_seconds?.[item.name] ?? 0).toFixed(1)}s 前）`
      tone = 'warn'
    } else if (!item.reported) {
      status = 'AI 服务未上报（未启用或未启动）'
    } else if (!configured) {
      status = item.reason || '未启用'
    }
    return {
      ...item,
      status,
      tone,
      latency: payload?.latency_ms,
      fps: item.fps,
    }
  }),
)

/** 每个任务的实测耗时（来自 /api/v1/metrics，AI 服务每 5 秒上报一次） */
const taskMetrics = computed(() => {
  const cameraId = selectedDevice.value?.camera_id
  if (!cameraId) return []
  return Object.entries(metrics.value?.cameras?.[cameraId]?.tasks || {}).map(([name, item]) => ({
    name,
    title: taskCatalog.value.find((task) => task.name === name)?.title || name,
    p50: item.latency_ms?.p50 ?? 0,
    p95: item.latency_ms?.p95 ?? 0,
    max: item.latency_ms?.max ?? 0,
    count: item.latency_ms?.count ?? 0,
    errors: item.errors ?? 0,
  }))
})

const reidByTrack = computed(() => {
  const map = new Map<number, { global_id: number; similarity: number; cross_camera: boolean; cameras: string[] }>()
  for (const match of currentReid.value?.matches || []) {
    map.set(match.track_id, {
      global_id: match.global_id,
      similarity: match.similarity,
      cross_camera: Boolean(match.cross_camera),
      cameras: match.cameras || [],
    })
  }
  return map
})

/** 归一化框的 IoU：只用来判断"哪个深度结果对应哪条轨迹" */
const bboxIou = (a: number[], b: number[]): number => {
  if (a.length !== 4 || b.length !== 4) return 0
  const left = Math.max(a[0], b[0])
  const top = Math.max(a[1], b[1])
  const right = Math.min(a[2], b[2])
  const bottom = Math.min(a[3], b[3])
  if (right <= left || bottom <= top) return 0
  const intersection = (right - left) * (bottom - top)
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1])
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1])
  const union = areaA + areaB - intersection
  return union > 0 ? intersection / union : 0
}

// 低于这个重叠度宁可不标，也不要标到别人身上
const DEPTH_MATCH_MIN_IOU = 0.3

/**
 * 取某条轨迹对应的"距离（米）"。
 *
 * 为什么用框的重叠度配，而不是用下标：
 *   1. `depth.persons[].index` 是**主链路 detections 的下标**，而轨迹数组只含
 *      **已确认**轨迹（TRACK_MIN_HITS=2，刚出现的人会被滤掉），且顺序是
 *      "轨迹创建顺序"，不是本帧检测框的顺序 —— 两者从口径上就不等价；
 *   2. 两个任务频率不同（深度 1fps / 跟踪 4fps），拿到的根本不是同一帧。
 * 用下标配对会错位（米数贴到别人身上）；两个结果都带归一化 bbox，用 IoU 配对才是对的口径。
 */
const depthForTrack = (bbox: number[]): number | undefined => {
  let best: number | undefined
  let bestIou = DEPTH_MATCH_MIN_IOU
  for (const person of currentDepth.value?.persons || []) {
    const iou = bboxIou(bbox, person.bbox)
    if (iou > bestIou) {
      bestIou = iou
      best = person.depth_m
    }
  }
  return best
}

const depthSummary = computed(() => {
  const depth = currentDepth.value
  if (!depth?.meters) return null
  return {
    p50: depth.meters.p50,
    nearest: depth.nearest_person_m,
    near: depth.ratio ? Math.round(depth.ratio.near * 100) : 0,
    mid: depth.ratio ? Math.round(depth.ratio.mid * 100) : 0,
    far: depth.ratio ? Math.round(depth.ratio.far * 100) : 0,
  }
})

// ---------------------------------------------------------------------------
// 播放器（与视频页同一套 flv.js 配置：直播必须追帧，否则延迟越积越大）
// ---------------------------------------------------------------------------
const destroyPlayer = () => {
  if (player) {
    player.pause()
    player.unload()
    player.detachMediaElement()
    player.destroy()
    player = null
  }
}

const playSelectedDevice = async (device: Device) => {
  selectedDevice.value = device
  errorMessage.value = ''
  stopPolling()
  analysis.value = null
  trails.clear()
  depthImage = null
  depthImageKey = ''
  destroyPlayer()
  await nextTick()
  render()

  if (!videoElement.value) return

  // 先起轮询再判有没有流：没有视频流时也应该能看到多模型数据
  // （回放、离线排查、摄像头故障但仍在上报的场景都要用到）。
  await pollAnalysis()
  startPolling()

  if (!hasLiveStream(device)) {
    errorMessage.value = `摄像头「${device.name}」当前没有推流，请确认 AI 服务已启动且该摄像头 RTSP 可访问。`
    return
  }
  if (!flvjs.isSupported()) {
    errorMessage.value = '当前浏览器不支持 FLV 播放，请使用 Chrome 或 Edge。'
    return
  }
  player = flvjs.createPlayer(
    { type: 'flv', url: streamUrl(device), isLive: true, hasAudio: false },
    { enableStashBuffer: false, stashInitialSize: 128, autoCleanupSourceBuffer: true },
  )
  player.attachMediaElement(videoElement.value)
  player.on(flvjs.Events.ERROR, () => {
    errorMessage.value = `无法播放「${device.name}」，视频流可能已中断，请稍后重试。`
  })
  player.load()
  // flv.js 的 play() 类型是 `void | Promise<void>`（有的实现返回 Promise，有的不返回），
  // 直接 .catch 过不了类型检查。包一层 Promise.resolve 既保持行为又类型安全。
  Promise.resolve(player.play()).catch(() => {
    errorMessage.value = '浏览器阻止了自动播放，请点击视频播放按钮。'
  })
}

// ---------------------------------------------------------------------------
// 画布叠加
// ---------------------------------------------------------------------------
const render = () => {
  const canvas = canvasElement.value
  if (!canvas) return
  const context = canvas.getContext('2d')
  if (!context) return
  const rect = canvas.getBoundingClientRect()
  if (rect.width === 0 || rect.height === 0) return

  const dpr = window.devicePixelRatio || 1
  const targetWidth = Math.round(rect.width * dpr)
  const targetHeight = Math.round(rect.height * dpr)
  if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
    canvas.width = targetWidth
    canvas.height = targetHeight
  }
  context.setTransform(dpr, 0, 0, dpr, 0, 0)
  context.clearRect(0, 0, rect.width, rect.height)

  const frame = analysis.value
  // stale = AI 侧已停止上报。必须清空叠加层，否则残留的旧框会被误读成"还在分析"
  if (!frame || frame.stale) return

  // 图层顺序：深度（最底）→ 轨迹 → 框 → 人脸马赛克 → 标签
  if (layers.value.depth) paintDepth(context, rect.width, rect.height)
  if (layers.value.trail) paintTrails(context, rect.width, rect.height)
  if (layers.value.track) paintTracks(context, rect.width, rect.height)
  if (layers.value.face) paintFaces(context, rect.width, rect.height)
}

const paintDepth = (context: CanvasRenderingContext2D, stageWidth: number, stageHeight: number) => {
  const encoded = currentDepth.value?.heatmap_jpeg_base64
  if (!encoded) return
  if (encoded !== depthImageKey) {
    depthImageKey = encoded
    const image = new Image()
    image.onload = () => render()      // 解码完成后重绘一次
    image.src = `data:image/jpeg;base64,${encoded}`
    depthImage = image
  }
  if (!depthImage?.complete) return
  context.save()
  context.globalAlpha = 0.45           // 半透明，保证还能看清原始画面
  context.drawImage(depthImage, 0, 0, stageWidth, stageHeight)
  context.restore()
}

const paintTrails = (context: CanvasRenderingContext2D, stageWidth: number, stageHeight: number) => {
  for (const [, points] of trails) {
    if (points.length < 2) continue
    context.beginPath()
    context.strokeStyle = 'rgba(56, 189, 248, 0.85)'
    context.lineWidth = 2
    points.forEach(([x, y], index) => {
      const px = x * stageWidth
      const py = y * stageHeight
      if (index === 0) context.moveTo(px, py)
      else context.lineTo(px, py)
    })
    context.stroke()
  }
}

const paintTracks = (context: CanvasRenderingContext2D, stageWidth: number, stageHeight: number) => {
  const tracks = currentTrack.value?.tracks || []
  // 先更新轨迹尾巴（用归一化中心点），再画框
  for (const track of tracks) {
    const bbox = track.bbox
    if (!bbox || bbox.length !== 4) continue
    const centerX = (bbox[0] + bbox[2]) / 2
    const centerY = (bbox[1] + bbox[3]) / 2
    const trail = trails.get(track.track_id) || []
    trail.push([centerX, centerY])
    while (trail.length > TRAIL_LENGTH) trail.shift()
    trails.set(track.track_id, trail)
  }

  for (const track of tracks) {
    const label = drawTrackBox(context, track, stageWidth, stageHeight)
    if (layers.value.reid) {
      const identity = reidByTrack.value.get(track.track_id)
      if (identity) {
        const bbox = track.bbox
        const left = bbox[0] * stageWidth
        const top = bbox[1] * stageHeight
        const text = `G${identity.global_id} ${(identity.similarity * 100).toFixed(0)}%`
        context.font = '12px sans-serif'
        const width = context.measureText(text).width + 8
        context.fillStyle = identity.cross_camera ? '#a855f7' : 'rgba(15, 23, 42, 0.85)'
        context.fillRect(left, top + label.height + 2, width, 18)
        context.fillStyle = '#f8fafc'
        context.fillText(text, left + 4, top + label.height + 15)
      }
    }
    // 深度任务给的"这个人的距离"直接标在框上——这是深度最有用的用法
    const depth = depthForTrack(track.bbox)
    if (depth !== undefined) {
      const bbox = track.bbox
      const left = bbox[2] * stageWidth
      const top = bbox[1] * stageHeight
      const text = `${depth.toFixed(1)}m`
      context.font = '12px sans-serif'
      const width = context.measureText(text).width + 8
      context.fillStyle = 'rgba(15, 23, 42, 0.85)'
      context.fillRect(left + 2, top, width, 18)
      context.fillStyle = '#7dd3fc'
      context.fillText(text, left + 6, top + 13)
    }
  }
}

/** 画一个轨迹框，返回标签占用的尺寸（供后面的 ReID 标签定位） */
const drawTrackBox = (
  context: CanvasRenderingContext2D,
  track: AnalysisTrack,
  stageWidth: number,
  stageHeight: number,
) => {
  const bbox = track.bbox
  const left = bbox[0] * stageWidth
  const top = bbox[1] * stageHeight
  const width = (bbox[2] - bbox[0]) * stageWidth
  const height = (bbox[3] - bbox[1]) * stageHeight
  const sleeping = track.posture === 'sleeping'
  const color = sleeping ? '#ef4444' : track.moving ? '#38bdf8' : '#22c55e'
  context.strokeStyle = color
  context.lineWidth = sleeping ? 3 : 2
  context.strokeRect(left, top, width, height)

  const postureLabels: Record<string, string> = {
    sleeping: '睡岗',
    sitting: '坐着',
    standing: '站立',
    lying: '躺卧',
    unknown: '未知',
  }
  const label = `#${track.track_id} ${postureLabels[track.posture || 'unknown'] || track.posture || ''}`
  context.font = '13px sans-serif'
  const textWidth = context.measureText(label).width
  context.fillStyle = color
  context.fillRect(left, Math.max(0, top - 20), textWidth + 8, 20)
  context.fillStyle = '#0f172a'
  context.fillText(label, left + 4, Math.max(14, top - 6))
  return { width: textWidth + 8, height: 20 }
}

const paintFaces = (context: CanvasRenderingContext2D, stageWidth: number, stageHeight: number) => {
  const faces = (currentFace.value?.faces || []) as AnalysisFace[]
  const video = videoElement.value
  for (const face of faces) {
    const bbox = face.bbox
    if (!bbox || bbox.length !== 4) continue
    const left = bbox[0] * stageWidth
    const top = bbox[1] * stageHeight
    const width = (bbox[2] - bbox[0]) * stageWidth
    const height = (bbox[3] - bbox[1]) * stageHeight
    if (width < 2 || height < 2) continue

    // 马赛克：把视频里的人脸区域缩到 8×8 再放大回来（最近邻 → 块状）。
    // 用 drawImage 两步缩放而不是逐像素处理：性能好几十倍，效果一样。
    if (layers.value.mosaic && video && video.videoWidth > 0) {
      const scaleX = video.videoWidth / stageWidth
      const scaleY = video.videoHeight / stageHeight
      mosaicCanvas.width = 8
      mosaicCanvas.height = 8
      const mosaicContext = mosaicCanvas.getContext('2d')
      if (mosaicContext) {
        mosaicContext.imageSmoothingEnabled = false
        mosaicContext.drawImage(
          video,
          left * scaleX, top * scaleY, width * scaleX, height * scaleY,
          0, 0, 8, 8,
        )
        context.save()
        context.imageSmoothingEnabled = false
        context.drawImage(mosaicCanvas, left, top, width, height)
        context.restore()
      }
    }

    context.strokeStyle = '#f97316'
    context.lineWidth = 2
    context.strokeRect(left, top, width, height)
    if (face.score > 0) {
      const text = (face.score * 100).toFixed(0)
      context.font = '11px sans-serif'
      context.fillStyle = 'rgba(15, 23, 42, 0.8)'
      context.fillRect(left, Math.max(0, top - 15), 26, 15)
      context.fillStyle = '#fdba74'
      context.fillText(text, left + 4, Math.max(11, top - 4))
    }
  }
}

// ---------------------------------------------------------------------------
// 轮询
// ---------------------------------------------------------------------------
const pollAnalysis = async () => {
  const device = selectedDevice.value
  if (!device) return
  try {
    const { data } = await fetchAnalysis(device.camera_id)
    analysis.value = data as AnalysisFrameView
  } catch {
    // 404 = 该摄像头还没有多模型结果（AI 服务未启动 / 任务未启用），属正常状态
    analysis.value = null
  }
  render()
}

const pollMetrics = async () => {
  try {
    const { data } = await fetchMetrics()
    metrics.value = data as MetricsSnapshot
  } catch {
    metrics.value = null
  }
}

const startPolling = () => {
  stopPolling()
  pollTimer = setInterval(pollAnalysis, POLL_INTERVAL_MS)
  metricsTimer = setInterval(pollMetrics, METRICS_INTERVAL_MS)
}

const stopPolling = () => {
  if (pollTimer !== null) {
    clearInterval(pollTimer)
    pollTimer = null
  }
  if (metricsTimer !== null) {
    clearInterval(metricsTimer)
    metricsTimer = null
  }
}

const loadTaskCatalog = async () => {
  try {
    const { data } = await fetchAnalysisTasks()
    taskCatalog.value = (data.items || []) as AnalysisTaskMeta[]
  } catch {
    taskCatalog.value = []
  }
}

const loadDevices = async () => {
  loading.value = true
  errorMessage.value = ''
  try {
    const [deviceResponse, streamResponse] = await Promise.all([fetchDevices(), fetchStreams()])
    devices.value = deviceResponse.data as Device[]
    const streamData = streamResponse.data
    liveStreams.value = new Set(
      streamData?.online ? (streamData.streams || []).map((item: { stream: string }) => item.stream) : [],
    )
    const target = devices.value.find(hasLiveStream) || devices.value[0]
    if (target) await playSelectedDevice(target)
  } catch (error) {
    errorMessage.value = '设备加载失败，请确认后端服务已启动。'
    console.error('load multi-model page failed', error)
  } finally {
    loading.value = false
  }
}

const handleResize = () => render()

onMounted(() => {
  loadTaskCatalog()
  loadDevices()
  pollMetrics()
  window.addEventListener('resize', handleResize)
})

onBeforeUnmount(() => {
  stopPolling()
  destroyPlayer()
  window.removeEventListener('resize', handleResize)
})
</script>

<template>
  <main class="page">
    <header class="header">
      <h1>多模型分析</h1>
      <div class="header-meta">
        <span>设备：{{ devices.length }}</span>
        <span class="live-count">有流：{{ liveCount }}</span>
        <button @click="loadDevices">刷新</button>
      </div>
    </header>

    <section class="stream-tabs">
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
    </section>

    <p v-if="errorMessage" class="empty error">{{ errorMessage }}</p>

    <div class="layout">
      <section class="stage-card">
        <div class="video-stage">
          <video ref="videoElement" controls autoplay muted class="video-player" />
          <canvas ref="canvasElement" class="overlay-layer" />
          <div v-if="analysis?.stale" class="stale-hint">
            多模型结果已停止更新（AI 服务可能已停止），叠加层已清空
          </div>
        </div>

        <div class="layer-bar">
          <label><input v-model="layers.depth" type="checkbox" />深度热力图</label>
          <label><input v-model="layers.face" type="checkbox" />人脸框</label>
          <label><input v-model="layers.mosaic" type="checkbox" />人脸打码</label>
          <label><input v-model="layers.track" type="checkbox" />跟踪框/编号</label>
          <label><input v-model="layers.trail" type="checkbox" />运动轨迹</label>
          <label><input v-model="layers.reid" type="checkbox" />ReID 全局编号</label>
        </div>

        <div class="stat-grid">
          <div class="stat">
            <span class="label">人数</span>
            <strong>{{ currentPose?.count ?? '-' }}</strong>
            <small>睡姿疑似 {{ currentPose?.sleeping_candidates ?? 0 }}</small>
          </div>
          <div class="stat">
            <span class="label">人脸</span>
            <strong>{{ currentFace?.count ?? '-' }}</strong>
            <small>
              {{ currentFace?.backend || '未上报' }}
              <template v-if="currentFace?.masked">· 已打码</template>
            </small>
          </div>
          <div class="stat">
            <span class="label">轨迹</span>
            <strong>{{ currentTrack?.count ?? '-' }}</strong>
            <small>{{ currentTrack?.stats?.backend || '-' }}</small>
          </div>
          <div class="stat">
            <span class="label">底库 / 跨镜</span>
            <strong>{{ currentReid?.gallery_size ?? '-' }}</strong>
            <small>跨镜 {{ currentReid?.cross_camera_count ?? 0 }} · 新增 {{ currentReid?.new ?? 0 }}</small>
          </div>
          <div class="stat">
            <span class="label">深度中位</span>
            <strong>{{ depthSummary ? `${depthSummary.p50}m` : '-' }}</strong>
            <small v-if="depthSummary">
              最近的人 {{ depthSummary.nearest ?? '-' }}m
            </small>
            <small v-else>未上报</small>
          </div>
          <div class="stat">
            <span class="label">近/中/远</span>
            <strong v-if="depthSummary">
              {{ depthSummary.near }}/{{ depthSummary.mid }}/{{ depthSummary.far }}%
            </strong>
            <strong v-else>-</strong>
            <small>按 {{ currentDepth?.thresholds?.near_m ?? '-' }}m / {{ currentDepth?.thresholds?.far_m ?? '-' }}m 划分</small>
          </div>
        </div>
      </section>

      <aside class="panel">
        <h2>任务状态</h2>
        <p class="hint">
          任务由 AI 服务的 <code>TASKS_ENABLED</code> 控制，每个任务有独立的抽样频率。
          自检：<code>python ai-service/check_tasks.py --all-tasks</code>
        </p>
        <ul class="task-list">
          <li v-for="task in taskRows" :key="task.name" :class="task.tone">
            <div class="task-head">
              <strong>{{ task.title }}</strong>
              <span class="badge">{{ task.fps }}fps</span>
            </div>
            <div class="task-body">
              <span :class="['dot', task.tone]" />{{ task.status }}
              <template v-if="task.latency !== undefined">
                · 本帧 {{ Number(task.latency).toFixed(1) }}ms
              </template>
            </div>
            <div v-if="task.backend || task.encoder" class="task-meta">
              后端：{{ task.backend || task.encoder }}
            </div>
            <div v-if="task.name === 'face' && task.identity_recognition === false" class="task-meta">
              不做身份识别（仅检测与打码）
            </div>
            <div v-if="task.name === 'reid' && task.uses_face === false" class="task-meta">
              不使用人脸特征
            </div>
          </li>
        </ul>

        <h2>任务耗时（AI 侧统计）</h2>
        <p class="hint">
          来自 <code>/api/v1/metrics</code>，AI 服务每 5 秒推送一次。
          P95 才是容量规划依据，平均值会掩盖抖动。
        </p>
        <table v-if="taskMetrics.length" class="metrics-table">
          <thead>
            <tr><th>任务</th><th>P50</th><th>P95</th><th>最大</th><th>报错</th></tr>
          </thead>
          <tbody>
            <tr v-for="row in taskMetrics" :key="row.name">
              <td>{{ row.title }}</td>
              <td>{{ row.p50.toFixed(1) }}</td>
              <td>{{ row.p95.toFixed(1) }}</td>
              <td>{{ row.max.toFixed(1) }}</td>
              <td :class="{ warn: row.errors > 0 }">{{ row.errors }}</td>
            </tr>
          </tbody>
        </table>
        <p v-else class="hint">暂无耗时数据（指标快照过期或 AI 服务未上报）。</p>
      </aside>
    </div>
  </main>
</template>

<style scoped>
.page {
  padding: 20px 24px 40px;
}

.header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}

.header h1 {
  font-size: 22px;
  margin: 0;
}

.header-meta {
  display: flex;
  align-items: center;
  gap: 12px;
  color: #475569;
}

.live-count {
  color: #0f766e;
}

.stream-tabs {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 12px;
}

.stream-tabs button {
  padding: 6px 12px;
  border: 1px solid #cbd5e1;
  border-radius: 6px;
  background: #fff;
  cursor: pointer;
}

.stream-tabs button.active {
  background: #1d4ed8;
  border-color: #1d4ed8;
  color: #fff;
}

.stream-badge {
  margin-left: 6px;
  font-size: 11px;
  padding: 1px 5px;
  border-radius: 4px;
}

.stream-badge.ok {
  background: #dcfce7;
  color: #166534;
}

.stream-badge.off {
  background: #fee2e2;
  color: #991b1b;
}

.layout {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 360px;
  gap: 16px;
  align-items: start;
}

.stage-card,
.panel {
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 12px;
}

/* 与视频页同一套舞台写法：video 绝对定位铺满，canvas 叠在上面且不挡控件 */
.video-stage {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  background: #000;
  border-radius: 8px;
  overflow: hidden;
}

.video-player {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
  background: #000;
}

.overlay-layer {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}

.stale-hint {
  position: absolute;
  left: 10px;
  bottom: 10px;
  background: rgba(15, 23, 42, 0.85);
  color: #fca5a5;
  font-size: 12px;
  padding: 4px 8px;
  border-radius: 4px;
}

.layer-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  margin: 10px 0;
  color: #334155;
  font-size: 13px;
}

.layer-bar label {
  display: flex;
  align-items: center;
  gap: 4px;
  cursor: pointer;
}

.stat-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 8px;
}

.stat {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.stat .label {
  color: #64748b;
  font-size: 12px;
}

.stat strong {
  font-size: 18px;
}

.stat small {
  color: #94a3b8;
  font-size: 11px;
}

.panel h2 {
  font-size: 15px;
  margin: 6px 0 6px;
}

.hint {
  color: #64748b;
  font-size: 12px;
  line-height: 1.5;
  margin: 0 0 10px;
}

.hint code {
  background: #f1f5f9;
  padding: 0 4px;
  border-radius: 3px;
}

.task-list {
  list-style: none;
  padding: 0;
  margin: 0 0 14px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.task-list li {
  border: 1px solid #e2e8f0;
  border-left-width: 4px;
  border-radius: 6px;
  padding: 8px 10px;
}

.task-list li.ok {
  border-left-color: #22c55e;
}

.task-list li.warn {
  border-left-color: #f59e0b;
}

.task-list li.error {
  border-left-color: #ef4444;
}

.task-list li.muted {
  border-left-color: #cbd5e1;
}

.task-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.task-head .badge {
  background: #e2e8f0;
  color: #334155;
  border-radius: 4px;
  font-size: 11px;
  padding: 1px 6px;
}

.task-body {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: #475569;
  margin-top: 4px;
}

.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
  background: #cbd5e1;
}

.dot.ok {
  background: #22c55e;
}

.dot.warn {
  background: #f59e0b;
}

.dot.error {
  background: #ef4444;
}

.task-meta {
  font-size: 11px;
  color: #94a3b8;
  margin-top: 2px;
}

.metrics-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
}

.metrics-table th,
.metrics-table td {
  border-bottom: 1px solid #e2e8f0;
  padding: 4px 6px;
  text-align: right;
}

.metrics-table th:first-child,
.metrics-table td:first-child {
  text-align: left;
}

.metrics-table td.warn {
  color: #b91c1c;
  font-weight: 600;
}

.empty {
  padding: 14px;
  border-radius: 8px;
  background: #f8fafc;
  color: #64748b;
  margin-bottom: 12px;
}

.empty.error {
  background: #fef2f2;
  color: #b91c1c;
}
</style>
