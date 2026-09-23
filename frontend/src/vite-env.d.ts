/// <reference types="vite/client" />
//
//   Vite 环境变量的类型声明
// ============================================================================
// 为什么需要这个文件（而不是让 import.meta.env 随便用）
// ----------------------------------------------------------------------------
// 之前项目里没有这个文件，导致 `import.meta.env` 在 TS 下是**不存在的属性**，
// 全项目每处用法都报 TS2339（VideoView.vue 就带着这个报错）。
// 补上之后有两个收益：
//   1. `import.meta.env` 本身可用（由 vite/client 提供）；
//   2. 下面显式声明的变量名会被**类型检查**——把 VITE_MQTT_USERNAME
//      拼成 VITE_MQTT_USERNAEM 会直接报错，而不是静默变成 undefined
//      导致"MQTT 功能悄悄不生效"。
//
// ⚠️ 安全提醒：所有 VITE_ 前缀的变量都会被**编译进前端产物**，
//    任何访客 F12 都能看到。所以这里只应该有只读账号，绝不能放
//    数据库密码、后端发布账号之类的凭据（详见 src/api/mqtt.ts 的说明）。
// ============================================================================

interface ImportMetaEnv {
  /** 订阅的 MQTT 主题，需与后端 MQTT_TOPIC 一致。默认 industrial/alarms */
  readonly VITE_MQTT_TOPIC?: string
  /** MQTT 只读账号（ACL 限制为 topic read industrial/#） */
  readonly VITE_MQTT_USERNAME?: string
  /** 只读账号的密码。见上方安全提醒：这个值对浏览器访客是公开的 */
  readonly VITE_MQTT_PASSWORD?: string
  /**
   * MQTT over WebSocket 地址。
   * 留空 = 走同源 Vite 代理 /mqtt（推荐，不写死 IP）。
   */
  readonly VITE_MQTT_WS_URL?: string
  /** 媒体服务地址前缀（HTTP-FLV）。留空 = 走同源代理 */
  readonly VITE_MEDIA_BASE_URL?: string
}
