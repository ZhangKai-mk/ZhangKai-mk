<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { fetchDevices } from '../api'

type Camera = {
  id: number
  camera_id: string
  name: string
  location: string
  ip: string
  status: string
}

const devices = ref<Camera[]>([])
const loading = ref(false)
const form = ref({
  camera_id: 'cam_301',
  name: '新设备',
  location: '生产区',
  ip: '10.0.0.31',
  status: 'online',
})

const loadDevices = async () => {
  loading.value = true
  try {
    const { data } = await fetchDevices()
    devices.value = data
  } catch (error) {
    console.error('fetch devices failed', error)
  } finally {
    loading.value = false
  }
}

const submitDevice = async () => {
  try {
    await fetch(`/api/v1/devices`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(form.value),
    })
    form.value = {
      camera_id: 'cam_301',
      name: '新设备',
      location: '生产区',
      ip: '10.0.0.31',
      status: 'online',
    }
    await loadDevices()
  } catch (error) {
    console.error('create device failed', error)
  }
}

onMounted(() => {
  loadDevices()
})
</script>

<template>
  <main class="page">
    <header class="header">
      <h1>设备管理</h1>
      <button @click="loadDevices">刷新</button>
    </header>

    <section class="panel form-panel">
      <h2>新增设备</h2>
      <div class="form-grid">
        <label>
          设备编号
          <input v-model="form.camera_id" />
        </label>
        <label>
          设备名称
          <input v-model="form.name" />
        </label>
        <label>
          安装位置
          <input v-model="form.location" />
        </label>
        <label>
          IP 地址
          <input v-model="form.ip" />
        </label>
        <label>
          状态
          <select v-model="form.status">
            <option value="online">在线</option>
            <option value="offline">离线</option>
          </select>
        </label>
      </div>
      <button class="submit-btn" @click="submitDevice">添加设备</button>
    </section>

    <section class="panel">
      <h2>设备列表</h2>
      <div v-if="loading" class="empty">加载中...</div>
      <div v-else class="device-grid">
        <article v-for="device in devices" :key="device.id" class="device-card">
          <div class="row">
            <strong>{{ device.name }}</strong>
            <span :class="device.status === 'online' ? 'online' : 'offline'">
              {{ device.status === 'online' ? '在线' : '离线' }}
            </span>
          </div>
          <p>{{ device.camera_id }}</p>
          <p>{{ device.location }}</p>
          <small>{{ device.ip }}</small>
        </article>
      </div>
    </section>
  </main>
</template>

<style scoped>
.page {
  max-width: 1100px;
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

button {
  border: none;
  border-radius: 8px;
  background: #2563eb;
  color: white;
  padding: 10px 14px;
  cursor: pointer;
}

.panel {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 20px;
  margin-bottom: 20px;
}

.form-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 16px;
  margin-top: 12px;
}

label {
  display: flex;
  flex-direction: column;
  gap: 6px;
  font-size: 14px;
}

input,
select {
  padding: 10px 12px;
  border: 1px solid #d1d5db;
  border-radius: 8px;
}

.submit-btn {
  margin-top: 16px;
}

.device-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 16px;
  margin-top: 12px;
}

.device-card {
  background: white;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 14px;
}

.row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 6px;
}

.online {
  color: #16a34a;
  font-weight: 600;
}

.offline {
  color: #dc2626;
  font-weight: 600;
}

.empty {
  text-align: center;
  color: #64748b;
  padding: 20px;
}
</style>
