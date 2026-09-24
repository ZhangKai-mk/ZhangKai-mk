<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { RouterLink } from 'vue-router'
import { fetchDashboardSummary, fetchDevices } from '../api'

type Alarm = {
  id: number
  camera_id: string
  type: string
  message: string
  confidence?: number
  timestamp?: string
}

type Camera = {
  id: number
  camera_id: string
  name: string
  location: string
  status: string
}

type Summary = {
  total_cameras: number
  online_cameras: number
  total_alarms: number
  recent_alarms: Alarm[]
  alarm_types: Record<string, number>
}

const alarms = ref<Alarm[]>([])
const cameras = ref<Camera[]>([])
const summary = ref<Summary | null>(null)
const loading = ref(false)

const fetchData = async () => {
  loading.value = true
  try {
    const [dashboardResponse, deviceResponse] = await Promise.all([
      fetchDashboardSummary(),
      fetchDevices(),
    ])

    // 先落到局部变量再用：直接写 summary.value = xxx 之后的 summary.value
    // 在 TS 看来仍是 Summary | null（ref 的可变属性不做流分析收窄），
    // 于是下一行取 recent_alarms 被报“possibly null”。
    const dashboard = dashboardResponse.data as Summary
    summary.value = dashboard
    alarms.value = dashboard.recent_alarms || []
    cameras.value = deviceResponse.data
  } catch (error) {
    console.error('fetch dashboard data failed', error)
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  fetchData()
})
</script>

<template>
  <main class="page">
    <header class="header">
      <h1>工业安防监控中心</h1>
      <button @click="fetchData">刷新</button>
    </header>

    <section v-if="summary" class="stats-grid">
      <article class="stat-card">
        <span>总摄像头</span>
        <strong>{{ summary.total_cameras }}</strong>
      </article>
      <article class="stat-card good">
        <span>在线设备</span>
        <strong>{{ summary.online_cameras }}</strong>
      </article>
      <article class="stat-card warning">
        <span>报警总数</span>
        <strong>{{ summary.total_alarms }}</strong>
      </article>
    </section>

    <section class="camera-panel">
      <h2>设备状态</h2>
      <div class="camera-list">
        <div v-for="camera in cameras" :key="camera.id" class="camera-item">
          <strong>{{ camera.name }}</strong>
          <span>{{ camera.location }}</span>
          <small :class="camera.status === 'online' ? 'online' : 'offline'">
            {{ camera.status === 'online' ? '在线' : '离线' }}
          </small>
        </div>
      </div>
    </section>

    <section v-if="summary && Object.keys(summary.alarm_types).length" class="category-panel">
      <h2>报警类型分布</h2>
      <div class="category-list">
        <div v-for="(count, type) in summary.alarm_types" :key="type" class="category-item">
          <span>{{ type }}</span>
          <strong>{{ count }}</strong>
        </div>
      </div>
    </section>

    <section v-if="loading" class="empty">正在加载...</section>
    <section v-else-if="alarms.length === 0" class="empty">暂无报警记录</section>
    <section v-else class="list">
      <article v-for="alarm in alarms" :key="alarm.id" class="card">
        <RouterLink :to="`/alarms/${alarm.id}`" class="alarm-link">
          <div class="row">
            <strong>{{ alarm.camera_id }}</strong>
            <span class="badge">{{ alarm.type }}</span>
          </div>
          <p>{{ alarm.message || '未提供详细信息' }}</p>
          <div class="meta">
            <span>置信度: {{ alarm.confidence ?? 'N/A' }}</span>
            <span>{{ alarm.timestamp || '未知时间' }}</span>
          </div>
        </RouterLink>
      </article>
    </section>
  </main>
</template>

<style scoped>
* {
  box-sizing: border-box;
}

.page {
  max-width: 1200px;
  margin: 0 auto;
  padding: 32px 20px;
  font-family: sans-serif;
  color: #1f2937;
}

.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 24px;
}

button {
  border: none;
  border-radius: 8px;
  background: #2563eb;
  color: white;
  padding: 10px 16px;
  cursor: pointer;
}

.stats-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 16px;
  margin-bottom: 24px;
}

.stat-card {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 18px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.stat-card strong {
  font-size: 28px;
}

.stat-card.good {
  border-color: #bbf7d0;
  background: #f0fdf4;
}

.stat-card.warning {
  border-color: #fed7aa;
  background: #fff7ed;
}

.camera-panel,
.category-panel {
  background: #eff6ff;
  border: 1px solid #bfdbfe;
  border-radius: 12px;
  padding: 16px;
  margin-bottom: 24px;
}

.camera-list,
.category-list {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-top: 12px;
}

.camera-item,
.category-item {
  display: flex;
  flex-direction: column;
  background: white;
  padding: 10px 12px;
  border-radius: 10px;
  min-width: 160px;
}

.online {
  color: #16a34a;
  font-weight: 600;
}

.offline {
  color: #dc2626;
  font-weight: 600;
}

.list {
  display: grid;
  gap: 16px;
}

.card {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 16px;
}

.row,
.meta {
  display: flex;
  justify-content: space-between;
  gap: 12px;
}

.badge {
  background: #fee2e2;
  color: #b91c1c;
  padding: 4px 8px;
  border-radius: 999px;
  font-size: 12px;
}

.meta {
  margin-top: 12px;
  color: #475569;
  font-size: 12px;
}

.empty {
  background: #f8fafc;
  border: 1px dashed #cbd5e1;
  border-radius: 12px;
  padding: 28px;
  text-align: center;
}
</style>
