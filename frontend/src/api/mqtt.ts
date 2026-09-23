//  前端 MQTT 实时告警通道
// ============================================================================
// 为什么在浏览器里直接连 MQTT，而不是继续轮询 HTTP？
// ----------------------------------------------------------------------------
// 告警是**低频、突发、时间敏感**的事件：平时可能几小时没有一条，一旦发生就
// 必须立刻让值班员看到。轮询在这种分布上是最差的组合 ——
//   轮询间隔短 → 99.9% 的请求是空转，白耗后端和数据库；
//   轮询间隔长 → 最需要实时的那条告警会延迟几十秒才出现。
// MQTT 是服务端推送，没有这个矛盾：空闲时零流量，有告警时毫秒级到达。
//
// 注意分工：检测框（高频、可丢）仍然走 HTTP 轮询，不搬到 MQTT。
// 用 MQTT 传 5 路 × 4fps 的检测框只会把订阅端刷爆，而且框图丢一帧完全无感。
//
// ============================================================================
// ⚠️ 凭据可见性（这条必须理解，否则会埋下安全隐患）
// ============================================================================
// 浏览器里的一切都能被 F12 看到，包括这里的 MQTT 用户名密码。
// 所以前端**只能用只读账号**（ACL 限制为 `topic read industrial/#`）。
// 一旦把后端那个发布账号（industrial-backend）填到这里，任何访客
// 都能往 industrial/alarms 发伪造告警，甚至伪造"一切正常"的假消息。
// 创建账号与 ACL 见 deploy/mqtt/setup-mqtt-auth.sh。

import mqtt, { type MqttClient } from 'mqtt'
import { readonly, ref } from 'vue'

/** 后端发布的告警报文。字段与 backend/app/services/mqtt_publisher.py 对应。 */
export type AlarmEvent = {
  /** 事件类型。带这个字段是为了以后能在同一订阅上扩展别的实时事件 */
  event: string
  /** 数据库告警 id。可以直接用来做详情页链接 —— 见下面"为什么由后端发" */
  id: number | null
  camera_id: string | null
  type: string | null
  message: string
  confidence: number | null
  /** 后端已补过 Z 的 UTC ISO 字符串，可以直接 new Date() 解析 */
  timestamp: string | null
}

export type RealtimeStatus =
  | 'disabled'     // 没配凭据，功能关闭
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'error'

const MQTT_TOPIC = import.meta.env.VITE_MQTT_TOPIC || 'industrial/alarms'
const MQTT_USERNAME = import.meta.env.VITE_MQTT_USERNAME || ''
const MQTT_PASSWORD = import.meta.env.VITE_MQTT_PASSWORD || ''
const EXPLICIT_WS_URL = import.meta.env.VITE_MQTT_WS_URL || ''

// 这些 ref 定义在模块作用域（而不是组件里），因为整个应用只应该有一条 MQTT 连接。
// 每个组件各连一条会导致同一份告警被弹多次、且 broker 上连接数随页面数线性增长。
const status = ref<RealtimeStatus>('disabled')
const lastError = ref('')
const lastAlarmAt = ref<number>(0)
const receivedCount = ref(0)

let client: MqttClient | null = null

/** 告警监听者。用 Set 而不是 EventEmitter 风格的 on/off，
 *  是为了让"取消订阅"变成一个明确返回的函数 —— 见 onAlarm 的注释。 */
const alarmListeners = new Set<(alarm: AlarmEvent) => void>()

function resolveWsUrl(): string {
  if (EXPLICIT_WS_URL) return EXPLICIT_WS_URL
  // 默认走**同源**的 Vite 代理（/mqtt → ws://127.0.0.1:9002），见 vite.config.ts。
  // 三个好处：
  //   1. 不写死 IP —— 值班室电脑用 http://<本机IP>:5173 打开也能直接用；
  //   2. 不必去 Mosquitto 侧处理跨域/来源限制；
  //   3. 部署到 Nginx 后只要加一段 proxy，前端代码一行都不用改。
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${scheme}://${window.location.host}/mqtt`
}

/** 具名 handler：这样取消时能精确移除自己，不会误伤别人的监听。 */
function handleMessage(topic: string, payload: Uint8Array): void {
  if (!topic.startsWith(MQTT_TOPIC)) return

  let parsed: unknown
  try {
    parsed = JSON.parse(payload.toString())
  } catch {
    // 畸形报文直接丢弃。绝不能让它抛到上层 ——
    // mqtt.js 的 message 事件里抛异常会影响后续消息的处理。
    return
  }

  const alarm = parsed as AlarmEvent
  if (!alarm || alarm.event !== 'alarm.created') return

  receivedCount.value += 1
  lastAlarmAt.value = Date.now()
  alarmListeners.forEach((listener) => {
    try {
      listener(alarm)
    } catch (error) {
      // 一个监听者出错不能连累其他监听者
      console.error('[mqtt] 告警监听者处理失败', error)
    }
  })
}

export function connectRealtime(): void {
  if (client) return

  if (!MQTT_USERNAME || !MQTT_PASSWORD) {
    status.value = 'disabled'
    lastError.value = '未配置 VITE_MQTT_USERNAME / VITE_MQTT_PASSWORD'
    return
  }

  status.value = 'connecting'
  const url = resolveWsUrl()

  try {
    client = mqtt.connect(url, {
      // clientId 带随机后缀：否则开两个标签页会互相把对方踢下线
      // （MQTT 规定同 clientId 的新连接会挤掉旧连接，症状是"告警时有时无"）
      clientId: `industrial-frontend-${Math.random().toString(16).slice(2, 10)}`,
      username: MQTT_USERNAME,
      password: MQTT_PASSWORD,
      // clean=true：不接收离线期间积压的告警。
      // 这是刻意的 —— 值班员断网重连后如果被几十条历史告警同时弹窗淹没，
      // 反而会漏掉当前真正要看的那条。历史记录归 MySQL 和列表页管。
      clean: true,
      reconnectPeriod: 3000,
      connectTimeout: 8000,
      keepalive: 30,
    })
  } catch (error) {
    status.value = 'error'
    lastError.value = String((error as Error)?.message || error)
    client = null
    return
  }

  client.on('connect', () => {
    status.value = 'connected'
    lastError.value = ''
    // 在 connect 之后再订阅。mqtt.js 本身支持"未连接时先订阅、连上后补发"，
    // 但显式在这里订阅能让重连后的订阅行为一目了然。
    client?.subscribe(MQTT_TOPIC, { qos: 1 }, (error) => {
      if (error) {
        lastError.value = `订阅 ${MQTT_TOPIC} 失败: ${error.message}`
        status.value = 'error'
      }
    })
  })

  client.on('reconnect', () => {
    status.value = 'reconnecting'
  })

  client.on('close', () => {
    // 主动 disconnect 之外的关闭都算掉线
    if (status.value === 'connected') status.value = 'reconnecting'
  })

  client.on('error', (error) => {
    status.value = 'error'
    lastError.value = String(error?.message || error)
  })

  client.on('message', handleMessage)
}

export function disconnectRealtime(): void {
  if (!client) return
  // ⚠️ 必须按引用移除具名 handler。
  // 常见的错误写法是 client.off('message') —— 那会移除**所有** message 监听者，
  // 把别的模块（比如页面自己订阅的）一起清掉，症状是"某个页面刷新后再也收不到告警"。
  client.off('message', handleMessage)
  client.end(true)
  client = null
  status.value = 'disabled'
}

/**
 * 注册告警回调，返回**取消注册的函数**。
 *
 * 之所以不用 mqtt.js 的 client.on('message', ...) 让调用方自己管：
 * 那样调用方需要自己解析 JSON、自己按 topic 过滤、自己 try/catch，
 * 三处都容易写错；而且 onUnmounted 里只能 off('message')（误伤全部）。
 */
export function onAlarm(listener: (alarm: AlarmEvent) => void): () => void {
  alarmListeners.add(listener)
  return () => {
    alarmListeners.delete(listener)
  }
}

export const realtimeStatus = readonly(status)
export const realtimeError = readonly(lastError)
export const realtimeLastAlarmAt = readonly(lastAlarmAt)

/** 供设置页/排查用：把通道的真实状态一次性暴露出来。
 *  与后端 /api/v1/realtime/status 对应，两端都能看，部署验收时对比着查。 */
export function describeRealtime() {
  return {
    status: status.value,
    error: lastError.value,
    url: resolveWsUrl(),
    topic: MQTT_TOPIC,
    username: MQTT_USERNAME || '(未配置)',
    receivedCount: receivedCount.value,
    lastAlarmAt: lastAlarmAt.value,
  }
}
