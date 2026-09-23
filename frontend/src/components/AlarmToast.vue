<script setup lang="ts">
//  全局实时告警弹窗
// ============================================================================
// 为什么是"全局"而不是塞进告警列表页？
// ----------------------------------------------------------------------------
// 值班场景里，人**不一定在看告警页** —— 更可能在盯着视频画面看某一路。
// 如果告警只在列表页展示，那么"正在看视频"这个最需要被提醒的时刻恰好收不到提醒。
// 所以弹窗挂在 App.vue 上，任何页面都能看到。
//
// 另一个不显眼但重要的设计：**通道断开时要显式提示**。
// 一个静默失效的实时通道比没有实时通道更危险 ——
// 值班员看到"没弹窗"会判断成"一切正常"，而实际上消息根本没到。
// 所以下面有一个常驻的状态胶囊，连不上时一直显示。

import { computed, onMounted, onUnmounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import {
  connectRealtime,
  disconnectRealtime,
  onAlarm,
  realtimeError,
  realtimeStatus,
  type AlarmEvent,
} from '../api/mqtt'

/** 最多同时显示几条。再多会盖住整个画面，反而看不到监控内容。 */
const MAX_VISIBLE = 5
/** 自动消失时间。给够时间让人看清是哪一路、什么类型。 */
const AUTO_DISMISS_MS = 10000

type ToastItem = {
  key: string
  alarm: AlarmEvent
  createdAt: number
}

const router = useRouter()
const items = ref<ToastItem[]>([])
const timers = new Map<string, ReturnType<typeof setTimeout>>()

// QoS 1 是"至少一次"投递，同一条告警可能到达两次（重传）。
// 用告警 id 去重 —— 这是唯一可靠的判据，不能靠"消息内容相同"（两条真实告警内容可能一样）。
const seenIds: number[] = []
const SEEN_LIMIT = 500

let unsubscribe: (() => void) | null = null
let seq = 0

const TYPE_LABELS: Record<string, string> = {
  sleeping: '睡岗',
  off_duty: '离岗',
  offduty: '离岗',
}

const typeLabel = (type: string | null): string =>
  (type && TYPE_LABELS[type]) || type || '未知告警'

/** 后端存的/发的是 UTC 且已补 Z，所以这里可以直接解析；
 *  若 history 里混进不带时区的旧数据，按本地时间解析会差一个时区 ——
 *  所以对没有时区标记的输入显式按 UTC 处理，避免这个经典错误。 */
function formatTime(raw: string | null): string {
  if (!raw) return '未知时间'
  const hasZone = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(raw.trim())
  const date = new Date(hasZone ? raw : `${raw}Z`)
  if (Number.isNaN(date.getTime())) return raw
  return date.toLocaleTimeString('zh-CN', { hour12: false })
}

function dismiss(key: string): void {
  const timer = timers.get(key)
  if (timer) {
    clearTimeout(timer)
    timers.delete(key)
  }
  items.value = items.value.filter((item) => item.key !== key)
}

function spawn(alarm: AlarmEvent): void {
  if (typeof alarm.id === 'number') {
    if (seenIds.includes(alarm.id)) return
    seenIds.push(alarm.id)
    if (seenIds.length > SEEN_LIMIT) seenIds.shift()
  }

  seq += 1
  const key = typeof alarm.id === 'number' ? `alarm-${alarm.id}` : `local-${seq}`
  items.value = [{ key, alarm, createdAt: Date.now() }, ...items.value]

  // 超出可视上限时，把最旧的挤掉（连同它的定时器一起清掉，否则定时器泄漏）
  while (items.value.length > MAX_VISIBLE) {
    const dropped = items.value.pop()
    if (dropped) dismiss(dropped.key)
  }

  timers.set(key, setTimeout(() => dismiss(key), AUTO_DISMISS_MS))
}

function openDetail(item: ToastItem): void {
  if (typeof item.alarm.id === 'number') {
    router.push(`/alarms/${item.alarm.id}`)
  }
  dismiss(item.key)
}

const channelHint = computed(() => {
  switch (realtimeStatus.value) {
    case 'connected':
      return ''
    case 'disabled':
      return '实时告警未启用（未配置 MQTT 凭据）'
    case 'connecting':
      return '实时告警通道连接中…'
    case 'reconnecting':
      return '实时告警通道重连中…（此期间的告警不会弹窗）'
    default:
      return `实时告警通道异常：${realtimeError.value || '未知错误'}`
  }
})

onMounted(() => {
  unsubscribe = onAlarm(spawn)
  connectRealtime()
})

onUnmounted(() => {
  unsubscribe?.()
  unsubscribe = null
  timers.forEach((timer) => clearTimeout(timer))
  timers.clear()
  disconnectRealtime()
})
</script>

<template>
  <!-- 通道状态胶囊：只在非正常状态显示，常驻但不打扰 -->
  <div v-if="channelHint" class="channel-pill" :class="realtimeStatus">
    <span class="dot" />
    {{ channelHint }}
  </div>

  <div class="toast-stack">
    <TransitionGroup name="toast">
      <article
        v-for="item in items"
        :key="item.key"
        class="toast"
        :class="item.alarm.type === 'sleeping' ? 'sleeping' : 'offduty'"
        @click="openDetail(item)"
      >
        <header>
          <strong>{{ item.alarm.camera_id || '未知摄像头' }}</strong>
          <span class="badge">{{ typeLabel(item.alarm.type) }}</span>
          <button class="close" title="关闭" @click.stop="dismiss(item.key)">×</button>
        </header>
        <p>{{ item.alarm.message || '检测到异常行为' }}</p>
        <footer>
          <span>{{ formatTime(item.alarm.timestamp) }}</span>
          <span v-if="typeof item.alarm.confidence === 'number'">
            置信度 {{ (item.alarm.confidence * 100).toFixed(0) }}%
          </span>
          <span v-if="typeof item.alarm.id === 'number'" class="hint">点击查看详情</span>
        </footer>
      </article>
    </TransitionGroup>
  </div>
</template>

<style scoped>
.toast-stack {
  position: fixed;
  /* 顶部居中：不挡左侧导航，也不挡右侧视频控制区 */
  top: 16px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 9999;
  display: flex;
  flex-direction: column;
  gap: 10px;
  width: min(460px, calc(100vw - 40px));
  /* 让下面的内容可以点到（容器本身不该拦截鼠标） */
  pointer-events: none;
}

.toast {
  pointer-events: auto;
  background: #fff;
  border-left: 6px solid #dc2626;
  border-radius: 10px;
  box-shadow: 0 10px 24px rgba(15, 23, 42, 0.22);
  padding: 12px 14px;
  cursor: pointer;
  transition: transform 0.15s ease;
}

.toast:hover {
  transform: translateY(-2px);
}

.toast.sleeping {
  border-left-color: #dc2626;
}

.toast.offduty {
  border-left-color: #f59e0b;
}

.toast header {
  display: flex;
  align-items: center;
  gap: 8px;
}

.toast header strong {
  font-size: 15px;
  color: #0f172a;
}

.badge {
  background: #fee2e2;
  color: #b91c1c;
  border-radius: 999px;
  font-size: 12px;
  padding: 2px 8px;
}

.close {
  margin-left: auto;
  border: none;
  background: transparent;
  color: #64748b;
  font-size: 18px;
  line-height: 1;
  cursor: pointer;
  padding: 0 4px;
}

.close:hover {
  color: #0f172a;
}

.toast p {
  margin: 8px 0 6px;
  color: #334155;
  font-size: 14px;
}

.toast footer {
  display: flex;
  gap: 12px;
  font-size: 12px;
  color: #64748b;
}

.toast footer .hint {
  margin-left: auto;
  color: #2563eb;
}

.channel-pill {
  position: fixed;
  top: 16px;
  right: 16px;
  z-index: 9998;
  display: flex;
  align-items: center;
  gap: 6px;
  background: #fef3c7;
  color: #92400e;
  border-radius: 999px;
  padding: 6px 12px;
  font-size: 12px;
  box-shadow: 0 4px 10px rgba(15, 23, 42, 0.12);
}

.channel-pill.error {
  background: #fee2e2;
  color: #991b1b;
}

.channel-pill .dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: currentColor;
}

.toast-enter-active,
.toast-leave-active {
  transition: all 0.25s ease;
}

.toast-enter-from,
.toast-leave-to {
  opacity: 0;
  transform: translateY(-12px);
}
</style>
