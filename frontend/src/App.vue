<script setup lang="ts">
import { RouterLink, RouterView } from 'vue-router'
// 全局实时告警弹窗。挂在根组件而不是告警列表页：
// 值班员更可能在盯视频画面，而那一刻恰好是最需要被提醒的。
// 详见 components/AlarmToast.vue 的说明。
import AlarmToast from './components/AlarmToast.vue'
</script>

<template>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">工业安防</div>
      <nav>
        <RouterLink to="/">报警中心</RouterLink>
        <RouterLink to="/video">视频监控</RouterLink>
        <RouterLink to="/multi-model">多模型分析</RouterLink>
        <RouterLink to="/snapshots">告警截图</RouterLink>
        <RouterLink to="/annotations">标注数据集</RouterLink>
        <RouterLink to="/devices">设备管理</RouterLink>
      </nav>
    </aside>
    <main class="content">
      <RouterView />
    </main>
    <!-- MQTT 实时告警弹窗（fixed 定位，不参与布局） -->
    <AlarmToast />
  </div>
</template>

<style scoped>
.app-shell {
  display: flex;
  min-height: 100vh;
  background: #f1f5f9;
}

.sidebar {
  width: 240px;
  background: #0f172a;
  color: #e2e8f0;
  padding: 20px 16px;
}

.brand {
  font-size: 24px;
  font-weight: 700;
  margin-bottom: 24px;
}

nav {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

nav a {
  color: #dbeafe;
  text-decoration: none;
  padding: 10px 12px;
  border-radius: 8px;
}

nav a.router-link-active {
  background: #1d4ed8;
}

.content {
  flex: 1;
}
</style>
