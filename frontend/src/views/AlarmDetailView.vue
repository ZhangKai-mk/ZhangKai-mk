<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'

const route = useRoute()
const alarm = ref<any>(null)
const loading = ref(false)

const alarmId = computed(() => Number(route.params.id))

const loadAlarm = async () => {
  loading.value = true
  try {
    const response = await fetch(`/api/v1/alarms/${alarmId.value}`)
    alarm.value = await response.json()
  } catch (error) {
    console.error('load alarm detail failed', error)
  } finally {
    loading.value = false
  }
}

onMounted(() => {
  loadAlarm()
})
</script>

<template>
  <main class="page">
    <header class="header">
      <h1>报警详情</h1>
    </header>

    <section v-if="loading" class="empty">正在加载...</section>
    <section v-else-if="!alarm" class="empty">未找到报警详情</section>
    <section v-else class="panel">
      <div class="row">
        <span>编号</span>
        <strong>#{{ alarm.id }}</strong>
      </div>
      <div class="row">
        <span>设备</span>
        <strong>{{ alarm.camera_id }}</strong>
      </div>
      <div class="row">
        <span>类型</span>
        <strong>{{ alarm.type }}</strong>
      </div>
      <div class="row">
        <span>置信度</span>
        <strong>{{ alarm.confidence }}</strong>
      </div>
      <div class="row">
        <span>时间</span>
        <strong>{{ alarm.timestamp }}</strong>
      </div>
      <div class="message-box">
        <h3>报警说明</h3>
        <p>{{ alarm.message }}</p>
      </div>
    </section>
  </main>
</template>

<style scoped>
.page {
  max-width: 900px;
  margin: 0 auto;
  padding: 32px 20px;
  color: #1f2937;
}

.header {
  margin-bottom: 20px;
}

.panel {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 12px;
  padding: 20px;
}

.row {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 0;
  border-bottom: 1px solid #e2e8f0;
}

.message-box {
  margin-top: 20px;
  background: white;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 16px;
}

.empty {
  text-align: center;
  padding: 24px;
  background: #f8fafc;
  border: 1px dashed #cbd5e1;
  border-radius: 12px;
}
</style>
