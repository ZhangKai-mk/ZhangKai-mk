<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import {
  annotationImageUrl,
  deleteAnnotationFrame,
  exportAnnotationDataset,
  fetchAnnotationFrame,
  fetchAnnotationFrames,
  fetchAnnotationSchema,
  fetchAnnotationStats,
  importAnnotationSnapshots,
  type AnnotationFrame,
  type AnnotationFrameDetail,
  type KeypointSchema,
} from '../api'

const PAGE_SIZE = 60

const frames = ref<AnnotationFrame[]>([])
const total = ref(0)
const offset = ref(0)
const stats = ref<{
  frames: number
  boxes: number
  labeled_frames: number
  empty_frames: number
  pose_frames: number
  keypoints: number
  cameras: string[]
  per_class: { label: string; count: number }[]
} | null>(null)

const loading = ref(false)
const errorMessage = ref('')
const filterCamera = ref('')
const onlyEmpty = ref(false)
const onlyPose = ref(false)
const preview = ref<AnnotationFrameDetail | null>(null)
// 姿态方案（关键点名与骨架）由后端下发，前端不写死
const kptSchema = ref<KeypointSchema | null>(null)

// 导出表单。默认值都取"最不容易出错"的那一档：
// 目录留空走服务端默认、清空旧文件为开（避免新旧混合导致训练集里有幽灵样本）。
const exportDir = ref('')
// 默认导出姿态数据集（本项目最终要的是姿态模型），
// 但加载统计后会根据"到底有没有标关键点"自动纠正为更合适的类型
const exportTask = ref<'pose' | 'detect'>('pose')
// 用户是否手动改过任务类型：改过就不再自动纠正
const datasetTaskTouched = ref(false)
const onTaskChange = () => {
  datasetTaskTouched.value = true
}
// 任务与数据不匹配时的提示（这种不匹配会让训练直接失败）
const taskMismatch = computed(() => {
  if (!stats.value) return ''
  if (exportTask.value === 'pose' && stats.value.pose_frames === 0) {
    return '当前数据集一帧关键点都没标，导出成姿态数据集后用于姿态训练时，所有实例只会贡献框的 loss。只测耗时选「检测」更省事。'
  }
  if (exportTask.value === 'detect' && stats.value.pose_frames > 0) {
    return `已有 ${stats.value.pose_frames} 帧标了关键点，选「检测」会丢掉这些关键点（只导出框）。`
  }
  return ''
})
const valPercent = ref(20)
const includeEmpty = ref(true)
const cleanBefore = ref(true)
const exporting = ref(false)
const exportResult = ref<{
  output_dir: string
  data_yaml: string
  task: string
  kpt_shape: number[] | null
  train_images: number
  val_images: number
  total_boxes: number
  total_keypoints: number
  boxes_without_keypoints: number
  skipped_empty: number
} | null>(null)
const exportError = ref('')

// 难例导入：告警截图就是模型拿不准的样本，信息量远高于随机抽帧
const importLimit = ref(20)
const importPrelabel = ref(true)
const importing = ref(false)
const importResult = ref<{ imported: number; prelabeled_frames: number; message: string } | null>(null)

const pageCount = computed(() => Math.max(1, Math.ceil(total.value / PAGE_SIZE)))
const currentPage = computed(() => Math.floor(offset.value / PAGE_SIZE) + 1)

const formatSize = (bytes: number) => {
  if (!bytes) return '-'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

const formatTime = (value: string | null) => {
  if (!value) return '-'
  // 后端存的是 naive UTC（datetime.utcnow 的结果，不带时区）。
  // JS 会把 "2026-09-16T10:00:00" 这种不带时区的字符串按**本地时间**解析，
  // 直接显示会整整差一个时区（+8 小时）。所以显式补 Z 声明它是 UTC。
  const normalized = /[zZ]|[+-]\d{2}:?\d{2}$/.test(value) ? value : `${value}Z`
  const date = new Date(normalized)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString('zh-CN')
}

const loadStats = async () => {
  try {
    const { data } = await fetchAnnotationStats()
    stats.value = data
    // 默认导出类型跟随数据的实际情况：
    // 一帧关键点都没标就默认导出检测数据集。
    // （实测踩过：默认姿态 + 只画了框 → 标签每行 26 字段，检测脚本全部当损坏图片丢掉）
    if (!data.pose_frames) {
      exportTask.value = 'detect'
    } else if (!datasetTaskTouched.value) {
      exportTask.value = 'pose'
    }
  } catch {
    stats.value = null
  }
}

const loadSchema = async () => {
  try {
    const { data } = await fetchAnnotationSchema()
    if (data?.pose) {
      kptSchema.value = data.pose as KeypointSchema
    }
  } catch {
    kptSchema.value = null
  }
}

const loadFrames = async () => {
  loading.value = true
  errorMessage.value = ''
  try {
    const params: Record<string, string | number | boolean> = {
      limit: PAGE_SIZE,
      offset: offset.value,
    }
    if (filterCamera.value) params.camera_id = filterCamera.value
    if (onlyEmpty.value) params.only_empty = true
    if (onlyPose.value) params.only_pose = true
    const { data } = await fetchAnnotationFrames(params)
    frames.value = data.items || []
    total.value = data.total || 0
  } catch (error) {
    errorMessage.value = '标注数据加载失败，请确认后端服务已启动。'
    console.error('fetch annotation frames failed', error)
  } finally {
    loading.value = false
  }
}

const reload = async () => {
  await Promise.all([loadFrames(), loadStats()])
}

const applyFilter = () => {
  offset.value = 0
  void loadFrames()
}

const prevPage = () => {
  if (offset.value === 0) return
  offset.value = Math.max(0, offset.value - PAGE_SIZE)
  void loadFrames()
}

const nextPage = () => {
  if (offset.value + PAGE_SIZE >= total.value) return
  offset.value += PAGE_SIZE
  void loadFrames()
}

const openPreview = async (frame: AnnotationFrame) => {
  try {
    const { data } = await fetchAnnotationFrame(frame.id)
    preview.value = data
  } catch {
    errorMessage.value = `无法加载 #${frame.id} 的标注详情。`
  }
}

const removeFrame = async (frame: AnnotationFrame) => {
  if (!window.confirm(`删除第 #${frame.id} 帧（${frame.box_count} 个框）？删除后无法恢复。`)) return
  try {
    await deleteAnnotationFrame(frame.id)
    if (preview.value?.id === frame.id) preview.value = null
    // 删掉当前页最后一帧后，offset 可能越界，回退一页
    if (frames.value.length === 1 && offset.value > 0) {
      offset.value -= PAGE_SIZE
    }
    await reload()
  } catch {
    errorMessage.value = `删除 #${frame.id} 失败。`
  }
}

const runExport = async () => {
  exporting.value = true
  exportError.value = ''
  exportResult.value = null
  try {
    const { data } = await exportAnnotationDataset({
      output_dir: exportDir.value.trim() || undefined,
      task: exportTask.value,
      val_percent: Number(valPercent.value),
      include_empty: includeEmpty.value,
      clean: cleanBefore.value,
    })
    exportResult.value = data
  } catch (error) {
    const detail = (error as { response?: { data?: { detail?: string } } })?.response?.data?.detail
    exportError.value = detail || '导出失败，请查看后端日志。'
  } finally {
    exporting.value = false
  }
}

const runImport = async () => {
  importing.value = true
  importResult.value = null
  try {
    const { data } = await importAnnotationSnapshots({
      limit: Number(importLimit.value),
      prelabel: importPrelabel.value,
    })
    importResult.value = data
    if (data.imported > 0) {
      offset.value = 0
      await reload()
    }
  } catch (error) {
    const detail = (error as { response?: { data?: { detail?: string } } })?.response?.data?.detail
    importResult.value = { imported: 0, prelabeled_frames: 0, message: detail || '导入失败。' }
  } finally {
    importing.value = false
  }
}

const previewBoxes = computed(() => preview.value?.boxes ?? [])
const previewKptTotal = computed(() =>
  previewBoxes.value.reduce((total, box) => total + (box.keypoints?.length ?? 0), 0),
)

// 预览用的骨架连线（只连两端都标了的点）
const skeletonEdges = (box: { keypoints: { x: number; y: number; visible: number }[] }) => {
  const edges = kptSchema.value?.skeleton ?? []
  const result: { key: string; x1: number; y1: number; x2: number; y2: number }[] = []
  for (const edge of edges) {
    const from = box.keypoints[edge[0]]
    const to = box.keypoints[edge[1]]
    if (!from || !to || from.visible === 0 || to.visible === 0) continue
    result.push({ key: `${edge[0]}-${edge[1]}`, x1: from.x, y1: from.y, x2: to.x, y2: to.y })
  }
  return result
}

onMounted(async () => {
  await loadSchema()
  await reload()
})
</script>

<template>
  <main class="page">
    <header class="header">
      <h1>标注数据集</h1>
      <div class="toolbar">
        <select v-model="filterCamera" @change="applyFilter">
          <option value="">全部摄像头</option>
          <option v-for="camera in stats?.cameras || []" :key="camera" :value="camera">
            {{ camera }}
          </option>
        </select>
        <label class="check">
          <input v-model="onlyEmpty" type="checkbox" @change="applyFilter" />
          只看负样本
        </label>
        <label class="check">
          <input v-model="onlyPose" type="checkbox" @change="applyFilter" />
          只看已标关键点
        </label>
        <button @click="reload">刷新</button>
      </div>
    </header>

    <section v-if="stats" class="stats">
      <div class="stat">
        <span class="value">{{ stats.frames }}</span>
        <span class="label">已标注帧</span>
      </div>
      <div class="stat">
        <span class="value">{{ stats.boxes }}</span>
        <span class="label">框总数</span>
      </div>
      <div class="stat">
        <span class="value">{{ stats.labeled_frames }}</span>
        <span class="label">含目标帧</span>
      </div>
      <div class="stat">
        <span class="value">{{ stats.empty_frames }}</span>
        <span class="label">负样本帧</span>
      </div>
      <div class="stat pose">
        <span class="value">{{ stats.pose_frames }}</span>
        <span class="label">含关键点帧</span>
      </div>
      <div class="stat pose">
        <span class="value">{{ stats.keypoints }}</span>
        <span class="label">关键点行数</span>
      </div>
      <div v-for="item in stats.per_class" :key="item.label" class="stat class">
        <span class="value">{{ item.count }}</span>
        <span class="label">{{ item.label }}</span>
      </div>
    </section>

    <!-- 难例导入：告警截图正是模型拿不准的样本，单位标注成本的信息量最高。
         放在导出面板旁边，因为它们是同一条流水线的前后两步。 -->
    <section class="import-panel">
      <h2>从告警截图导入难例</h2>
      <p class="hint">
        告警截图本身就是模型判断可疑的帧（多包含误报），用它们标注效率远高于随机抽帧。
        导入时可自动预标注，之后只需在标注页微调关键点。已导入过的截图不会重复导入。
      </p>
      <div class="export-form">
        <label>
          导入数量
          <input v-model.number="importLimit" type="number" min="1" max="200" />
        </label>
        <label class="check">
          <input v-model="importPrelabel" type="checkbox" />
          AI 预标注
        </label>
        <button :disabled="importing" @click="runImport">
          {{ importing ? '导入中…' : '导入到标注队列' }}
        </button>
      </div>
      <p v-if="importResult" class="msg" :class="importResult.imported ? 'ok' : 'warn'">
        {{ importResult.message }}
      </p>
    </section>

    <!-- 导出面板放在顶部：标注的目的就是训练，导出是这条链路的终点，
         不该埋到页面底部让人找不到。 -->
    <section class="export-panel">
      <h2>导出 YOLO 数据集 → 训练</h2>
      <div class="export-form">
        <label>
          任务类型
          <select v-model="exportTask" @change="onTaskChange">
            <option value="pose">
              姿态（带关键点）{{ kptSchema ? ` · ${kptSchema.keypoint_count} 点` : '' }}
            </option>
            <option value="detect">检测（只用框）</option>
          </select>
        </label>
        <label>
          导出目录
          <input
            v-model="exportDir"
            type="text"
            placeholder="留空 = ai-service/change/data/annotations"
          />
        </label>
        <label>
          验证集比例 %
          <input v-model.number="valPercent" type="number" min="0" max="50" />
        </label>
        <label class="check">
          <input v-model="includeEmpty" type="checkbox" />
          包含负样本帧
        </label>
        <label class="check">
          <input v-model="cleanBefore" type="checkbox" />
          导出前清空旧文件
        </label>
        <button class="primary" :disabled="exporting" @click="runExport">
          {{ exporting ? '导出中…' : '导出数据集' }}
        </button>
      </div>

      <p v-if="taskMismatch" class="msg warn">{{ taskMismatch }}</p>
      <p v-if="exportError" class="msg error">{{ exportError }}</p>
      <div v-else-if="exportResult" class="msg ok">
        <p>
          已导出 <strong>{{ exportResult.task === 'pose' ? '姿态' : '检测' }}</strong> 数据集到
          <code>{{ exportResult.output_dir }}</code>
          （训练集 {{ exportResult.train_images }} 张 / 验证集
          {{ exportResult.val_images }} 张 / {{ exportResult.total_boxes }} 个框<template
            v-if="exportResult.task === 'pose'"
          >
            / {{ exportResult.total_keypoints }} 个已标关键点，kpt_shape
            {{ exportResult.kpt_shape }}</template
          >）
        </p>
        <p v-if="exportResult.boxes_without_keypoints > 0" class="warn-text">
          有 {{ exportResult.boxes_without_keypoints }} 个人物框没有关键点
          （在训练里只贡献框的 loss，不参与姿态学习）。
        </p>
        <p v-if="exportResult.skipped_empty > 0" class="hint">
          已按设置跳过 {{ exportResult.skipped_empty }} 张负样本帧。
        </p>
        <p>下一步在终端执行：</p>
        <pre>cd ai-service/change
python train_pose_annotations.py --data {{ exportResult.data_yaml }}</pre>
        <p class="hint">
          导出的是当前时刻的数据快照。之后新增或修改标注，必须重新导出，
          否则训练用的还是旧数据。
        </p>
      </div>
      <p v-else class="hint">
        导出会生成标准 YOLO 目录结构（images/train、images/val、labels/... 与 data.yaml），
        目录必须位于项目内。姿态数据集会写入 kpt_shape 与 flip_idx。
      </p>
    </section>

    <p v-if="loading" class="empty">正在加载…</p>
    <p v-else-if="errorMessage" class="empty error">{{ errorMessage }}</p>
    <p v-else-if="frames.length === 0" class="empty">
      还没有标注数据。请到「视频监控」页面，选择摄像头后点「开始标注（鼠标框选）」。
    </p>

    <section v-else class="grid">
      <article v-for="frame in frames" :key="frame.id" class="card" @click="openPreview(frame)">
        <div class="thumb">
          <img :src="annotationImageUrl(frame.id)" :alt="`帧 ${frame.id}`" loading="lazy" />
          <span class="box-badge" :class="{ empty: frame.box_count === 0 }">
            {{ frame.box_count === 0 ? '负样本' : `${frame.box_count} 框` }}
          </span>
          <span v-if="frame.kpt_count > 0" class="kpt-badge">{{ frame.kpt_count }} 点</span>
        </div>
        <div class="meta">
          <div class="row">
            <strong>{{ frame.camera_id || '未标注来源' }}</strong>
            <span>#{{ frame.id }}</span>
          </div>
          <div class="row small">
            <span>{{ frame.width }}×{{ frame.height }}</span>
            <span>{{ formatSize(frame.image_size) }}</span>
          </div>
          <div class="row small">
            <span>{{ formatTime(frame.created_at) }}</span>
            <button class="danger" @click.stop="removeFrame(frame)">删除</button>
          </div>
        </div>
      </article>
    </section>

    <footer v-if="total > PAGE_SIZE" class="pager">
      <button :disabled="currentPage === 1" @click="prevPage">上一页</button>
      <span>第 {{ currentPage }} / {{ pageCount }} 页，共 {{ total }} 帧</span>
      <button :disabled="currentPage >= pageCount" @click="nextPage">下一页</button>
    </footer>

    <!-- 预览：框用绝对定位的 div 画出来。
         坐标本身就是归一化的 0~1，直接乘 100% 即可，不需要 canvas。 -->
    <div v-if="preview" class="modal" @click="preview = null">
      <div class="modal-body" @click.stop>
        <div
          class="preview-stage"
          :style="{ aspectRatio: `${preview.width} / ${preview.height}` }"
        >
          <img :src="annotationImageUrl(preview.id)" :alt="`帧 ${preview.id}`" />
          <!-- 骨架用 SVG（坐标本来就是归一化的，viewBox 直接用 0~1）；
               关键点用绝对定位的圆点 —— 圆在非等比缩放的 viewBox 里会被拉成椭圆。 -->
          <svg class="preview-overlay" viewBox="0 0 1 1" preserveAspectRatio="none">
            <g v-for="(box, boxIndex) in preview.boxes" :key="boxIndex">
              <rect
                :x="box.x1"
                :y="box.y1"
                :width="box.x2 - box.x1"
                :height="box.y2 - box.y1"
                class="preview-rect"
                vector-effect="non-scaling-stroke"
              />
              <line
                v-for="edge in skeletonEdges(box)"
                :key="edge.key"
                :x1="edge.x1"
                :y1="edge.y1"
                :x2="edge.x2"
                :y2="edge.y2"
                class="preview-line"
                vector-effect="non-scaling-stroke"
              />
            </g>
          </svg>
          <template v-for="(box, boxIndex) in preview.boxes" :key="`k${boxIndex}`">
            <span
              v-for="(point, kptIndex) in box.keypoints"
              v-show="point.visible > 0"
              :key="kptIndex"
              class="preview-kpt"
              :class="{ occluded: point.visible === 1 }"
              :style="{ left: `${point.x * 100}%`, top: `${point.y * 100}%` }"
            />
          </template>
          <span
            v-for="(box, index) in preview.boxes"
            :key="index"
            class="preview-tag"
            :style="{ left: `${box.x1 * 100}%`, top: `${box.y1 * 100}%` }"
          >
            {{ index + 1 }}·{{ box.label }}
          </span>
        </div>
        <div class="modal-meta">
          <strong>#{{ preview.id }}</strong>
          <span>{{ preview.camera_id || '未标注来源' }}</span>
          <span>{{ preview.width }}×{{ preview.height }}</span>
          <span>{{ preview.box_count }} 个框</span>
          <!-- 详情接口不带 kpt_count（它是列表接口聚合出来的），这里直接由框求和 -->
          <span v-if="previewKptTotal > 0">{{ previewKptTotal }} 个关键点</span>
          <span>{{ formatTime(preview.created_at) }}</span>
          <button @click="preview = null">关闭</button>
        </div>
      </div>
    </div>
  </main>
</template>

<style scoped>
.page {
  max-width: 1280px;
  margin: 0 auto;
  padding: 32px 20px;
  color: #1f2937;
}

.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 16px;
  gap: 16px;
  flex-wrap: wrap;
}

h1 {
  margin: 0;
  font-size: 24px;
}

h2 {
  margin: 0 0 10px;
  font-size: 16px;
}

.toolbar {
  display: flex;
  align-items: center;
  gap: 12px;
  font-size: 14px;
}

select,
input[type='text'],
input[type='number'] {
  padding: 8px 10px;
  border: 1px solid #d1d5db;
  border-radius: 8px;
  background: white;
  color: #374151;
  font-size: 13px;
}

.check {
  display: flex;
  align-items: center;
  gap: 6px;
  color: #475569;
  font-size: 13px;
}

button {
  border: 1px solid #d1d5db;
  background: white;
  color: #374151;
  border-radius: 8px;
  padding: 8px 12px;
  cursor: pointer;
}

button.primary {
  background: #2563eb;
  color: white;
  border-color: #2563eb;
  font-weight: 600;
}

button.danger {
  padding: 2px 8px;
  border-color: #fecaca;
  color: #b91c1c;
  font-size: 12px;
}

button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.stats {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 16px;
}

.stat {
  display: flex;
  flex-direction: column;
  min-width: 96px;
  padding: 10px 14px;
  background: #f1f5f9;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
}

.stat.class {
  background: #ecfdf5;
  border-color: #a7f3d0;
}

.stat .value {
  font-size: 20px;
  font-weight: 700;
  color: #0f172a;
}

.stat .label {
  font-size: 12px;
  color: #64748b;
}

.export-panel {
  padding: 16px;
  margin-bottom: 20px;
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
}

.import-panel {
  padding: 16px;
  margin-bottom: 20px;
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-radius: 12px;
}

.msg.warn {
  background: #fef3c7;
  color: #92400e;
}

.warn-text {
  color: #b45309;
}

.stat.pose {
  background: #eef2ff;
  border-color: #c7d2fe;
}

.export-form {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px;
}

.export-form label {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 13px;
  color: #475569;
}

.export-form label.check {
  flex-direction: row;
  align-items: center;
}

.export-form input[type='text'] {
  min-width: 280px;
}

.msg {
  margin: 12px 0 0;
  padding: 10px 12px;
  border-radius: 8px;
  font-size: 13px;
}

.msg.ok {
  background: #dcfce7;
  color: #14532d;
}

.msg.error {
  background: #fee2e2;
  color: #b91c1c;
}

.msg p {
  margin: 0 0 6px;
}

.msg pre {
  margin: 0 0 6px;
  padding: 10px;
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 8px;
  overflow-x: auto;
  font-size: 12px;
}

.hint {
  margin: 0;
  color: #64748b;
  font-size: 12px;
}

.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
  gap: 16px;
}

.card {
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  overflow: hidden;
  background: white;
  cursor: pointer;
  transition: box-shadow 0.15s ease;
}

.card:hover {
  box-shadow: 0 6px 18px rgb(15 23 42 / 12%);
}

.thumb {
  position: relative;
  background: #0f172a;
}

.thumb img {
  display: block;
  width: 100%;
  aspect-ratio: 16 / 9;
  object-fit: contain;
}

.box-badge {
  position: absolute;
  top: 8px;
  right: 8px;
  padding: 2px 8px;
  border-radius: 999px;
  background: #16a34a;
  color: white;
  font-size: 11px;
  font-weight: 600;
}

.box-badge.empty {
  background: #64748b;
}

.meta {
  padding: 10px 12px;
  font-size: 13px;
  color: #475569;
}

.meta .row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}

.meta .row.small {
  margin-top: 4px;
  font-size: 12px;
  color: #94a3b8;
}

.empty {
  padding: 40px 20px;
  text-align: center;
  color: #64748b;
  background: #f8fafc;
  border: 1px dashed #cbd5e1;
  border-radius: 12px;
}

.pager {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 12px;
  margin-top: 20px;
  font-size: 13px;
  color: #475569;
}

.modal {
  position: fixed;
  inset: 0;
  background: rgb(15 23 42 / 70%);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 32px;
  z-index: 50;
}

.modal-body {
  max-width: 900px;
  width: 100%;
  background: white;
  border-radius: 12px;
  overflow: hidden;
}

.preview-stage {
  position: relative;
  width: 100%;
  background: #0f172a;
}

.preview-stage img {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
}

.kpt-badge {
  position: absolute;
  top: 8px;
  left: 8px;
  padding: 2px 8px;
  border-radius: 999px;
  background: #4338ca;
  color: white;
  font-size: 11px;
  font-weight: 600;
}

.preview-overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}

.preview-rect {
  fill: none;
  stroke: #22c55e;
  stroke-width: 2;
}

.preview-line {
  stroke: #38bdf8;
  stroke-width: 2;
}

.preview-kpt {
  position: absolute;
  width: 8px;
  height: 8px;
  margin: -4px 0 0 -4px;
  border-radius: 50%;
  background: #22c55e;
  border: 1px solid #0f172a;
}

.preview-kpt.occluded {
  background: #f59e0b;
}

.preview-tag {
  position: absolute;
  transform: translateY(-100%);
  padding: 1px 6px;
  background: #22c55e;
  color: white;
  font-size: 11px;
  white-space: nowrap;
}

.modal-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 14px;
  padding: 12px 16px;
  font-size: 13px;
  color: #475569;
}

.modal-meta button {
  margin-left: auto;
}
</style>
