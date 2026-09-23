<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { fetchSnapshots, snapshotImageUrl } from '../api'

type Snapshot = {
  id: number
  alarm_id: number | null
  camera_id: string
  alarm_type: string
  confidence: number
  message: string
  width: number
  height: number
  mime_type: string
  image_size: number
  created_at: string | null
}

const snapshots = ref<Snapshot[]>([])
const total = ref(0)
const loading = ref(false)
const errorMessage = ref('')
const filterType = ref('')
const preview = ref<Snapshot | null>(null)

const alarmTypeLabels: Record<string, string> = {
  sleeping: '睡岗',
  off_duty: '离岗',
}

const formatSize = (bytes: number) => {
  if (!bytes) return '-'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`
}

const formatTime = (value: string | null) => {
  if (!value) return '-'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return date.toLocaleString('zh-CN')
}

const loadSnapshots = async () => {
  loading.value = true
  errorMessage.value = ''
  try {
    const params: Record<string, string | number> = { limit: 60 }
    if (filterType.value) {
      params.alarm_type = filterType.value
    }
    const { data } = await fetchSnapshots(params)
    snapshots.value = data.items || []
    total.value = data.total || 0
  } catch (error) {
    errorMessage.value = '截图加载失败，请确认后端与 MySQL 已启动。'
    console.error('fetch snapshots failed', error)
  } finally {
    loading.value = false
  }
}

onMounted(loadSnapshots)
</script>

<template>
  <main class="page">
    <header class="header">
      <h1>告警截图库</h1>
      <div class="toolbar">
        <select v-model="filterType" @change="loadSnapshots">
          <option value="">全部类型</option>
          <option value="sleeping">睡岗</option>
          <option value="off_duty">离岗</option>
        </select>
        <button @click="loadSnapshots">刷新</button>
      </div>
    </header>

    <p class="summary">
      共 <strong>{{ total }}</strong> 张截图，当前显示 {{ snapshots.length }} 张
      <span class="hint">（图片存放在 MySQL 中，列表只返回元数据，图片按需加载）</span>
    </p>

    <section v-if="loading" class="empty">正在加载...</section>
    <section v-else-if="errorMessage" class="empty error">{{ errorMessage }}</section>
    <section v-else-if="snapshots.length === 0" class="empty">
      暂无告警截图。当检测到睡岗或离岗时，系统会自动截图并入库。
    </section>

    <section v-else class="grid">
      <article
        v-for="item in snapshots"
        :key="item.id"
        class="card"
        @click="preview = item"
      >
        <div class="thumb">
          <img :src="snapshotImageUrl(item.id)" :alt="`截图 ${item.id}`" loading="lazy" />
          <span class="type-badge" :class="item.alarm_type">
            {{ alarmTypeLabels[item.alarm_type] || item.alarm_type }}
          </span>
        </div>
        <div class="meta">
          <div class="row">
            <strong>{{ item.camera_id }}</strong>
            <span>#{{ item.id }}</span>
          </div>
          <p class="message">{{ item.message || '未提供说明' }}</p>
          <div class="row small">
            <span>{{ item.width }}×{{ item.height }}</span>
            <span>{{ formatSize(item.image_size) }}</span>
          </div>
          <div class="row small">
            <span>{{ formatTime(item.created_at) }}</span>
            <span>置信度 {{ item.confidence.toFixed(2) }}</span>
          </div>
        </div>
      </article>
    </section>

    <div v-if="preview" class="modal" @click="preview = null">
      <div class="modal-body" @click.stop>
        <img :src="snapshotImageUrl(preview.id)" :alt="`截图 ${preview.id}`" />
        <div class="modal-meta">
          <strong>{{ preview.camera_id }}</strong>
          <span>{{ alarmTypeLabels[preview.alarm_type] || preview.alarm_type }}</span>
          <span>{{ formatTime(preview.created_at) }}</span>
          <span>{{ preview.width }}×{{ preview.height }} · {{ formatSize(preview.image_size) }}</span>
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
  margin-bottom: 12px;
}

.toolbar {
  display: flex;
  gap: 10px;
}

select,
button {
  padding: 8px 12px;
  border-radius: 8px;
  border: 1px solid #d1d5db;
  background: #fff;
  cursor: pointer;
}

button {
  background: #2563eb;
  color: #fff;
  border-color: #2563eb;
}

.summary {
  color: #475569;
  font-size: 14px;
  margin-bottom: 20px;
}

.hint {
  color: #94a3b8;
  font-size: 12px;
}

.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 16px;
}

.card {
  background: #fff;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  overflow: hidden;
  cursor: pointer;
  transition: box-shadow 0.15s, transform 0.15s;
}

.card:hover {
  box-shadow: 0 8px 20px rgba(15, 23, 42, 0.12);
  transform: translateY(-2px);
}

.thumb {
  position: relative;
  background: #0f172a;
  aspect-ratio: 16 / 9;
}

.thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

.type-badge {
  position: absolute;
  top: 8px;
  left: 8px;
  padding: 3px 8px;
  border-radius: 999px;
  font-size: 12px;
  color: #fff;
  background: #64748b;
}

.type-badge.sleeping {
  background: #dc2626;
}

.type-badge.off_duty {
  background: #f59e0b;
}

.meta {
  padding: 12px;
}

.row {
  display: flex;
  justify-content: space-between;
  gap: 10px;
}

.row.small {
  margin-top: 6px;
  font-size: 12px;
  color: #64748b;
}

.message {
  margin: 8px 0 0;
  font-size: 13px;
  color: #334155;
}

.empty {
  padding: 40px;
  text-align: center;
  background: #f8fafc;
  border: 1px dashed #cbd5e1;
  border-radius: 12px;
  color: #64748b;
}

.empty.error {
  color: #b91c1c;
  border-color: #fecaca;
  background: #fef2f2;
}

.modal {
  position: fixed;
  inset: 0;
  background: rgba(15, 23, 42, 0.82);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  z-index: 50;
}

.modal-body {
  max-width: 1100px;
  width: 100%;
  background: #0f172a;
  border-radius: 12px;
  overflow: hidden;
}

.modal-body img {
  width: 100%;
  max-height: 72vh;
  object-fit: contain;
  display: block;
  background: #000;
}

.modal-meta {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 12px 16px;
  color: #e2e8f0;
  font-size: 13px;
}

.modal-meta button {
  margin-left: auto;
}
</style>
