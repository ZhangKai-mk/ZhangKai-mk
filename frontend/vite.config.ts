import { defineConfig, loadEnv } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig(({ mode }) => {
  // 读 .env（第三个参数传 '' 表示不限 VITE_ 前缀，这样代理用的
  // MQTT_WS_TARGET 也能读进来 —— 它只在开发服务器里用，不该暴露给浏览器）
  const env = loadEnv(mode, process.cwd(), '')

  // Mosquitto 的 WebSocket 端口。
  // ⚠️ 是 9002 而不是 9001：宿主机 9001 已被**另一个项目**的容器
  // （visionops-minio，映射 0.0.0.0:9000-9001）占用，
  // 所以 Mosquitto 的 ws 监听改到了 9002（见 /etc/mosquitto/conf.d/default.conf）。
  // 这属于本机端口冲突的第二例（另两例：MySQL 3306→3307、Redis 6379→6380）。
  const mqttWsTarget = env.MQTT_WS_TARGET || 'ws://127.0.0.1:9002'

  // 后端 API 代理目标。可通过环境变量切换，用于后端 C++ 迁移期的 A/B 验证：
  //   Python 版（现役）  http://127.0.0.1:18000
  //   C++ 版（迁移中）  http://127.0.0.1:18001
  // 这样"把前端指向哪个后端"不需要改代码，也就不用重新构建。
  const apiTarget = env.API_TARGET || 'http://127.0.0.1:18000'

  return {
    plugins: [vue()],
    server: {
      port: 5173,
      proxy: {
        '/api': {
          // 后端端口 18000（不是默认的 8000：宿主机 8000 被另一个项目占用）
          target: apiTarget,
          changeOrigin: true,
        },
        // HTTP-FLV 直播流走同源代理，避免浏览器跨域拦截
        '/live': {
          target: 'http://127.0.0.1:8080',
          changeOrigin: true,
        },
        // MQTT over WebSocket。前端连 ws://<当前host>:5173/mqtt，
        // 由这里转发到 Mosquitto 的 ws 监听。
        //
        // 为什么绕一层代理而不是让浏览器直连 ws://<IP>:9002：
        //   1. 不用把 IP 写死在代码里 —— 值班室电脑用 http://<开发机IP>:5173
        //      打开也能直接用，否则换机器就得改代码重新构建；
        //   2. 不用去 Mosquitto 侧处理 Origin 限制；
        //   3. 上生产换成 Nginx 的 proxy_pass（带 Upgrade 头）即可，前端零改动。
        // ws: true 是必需的 —— 少了它 vite 只会按普通 HTTP 转发，
        // WebSocket 握手会失败，症状是前端一直"连接中"。
        '/mqtt': {
          target: mqttWsTarget,
          ws: true,
          changeOrigin: true,
        },
      },
    },
  }
})
