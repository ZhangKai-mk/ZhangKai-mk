#!/bin/bash
# ============================================================================
# 启动 C++ 后端（开发/验证用）
#
# 用法：
#   backend-cpp/run-cpp.sh              前台运行（Ctrl+C 停止）
#   backend-cpp/run-cpp.sh --daemon     后台运行，日志写到 logs/backend-cpp.log
#
# 存在这个脚本的原因：手动启动有两个**很容易踩、而且不会有明显报错**的坑。
#
#   坑一：工作目录。程序靠"向上找同时含 ai-service 与 backend 的目录"来定位
#         项目根。在项目根直接敲 ./build/industrial-backend 会报
#         "没有那个文件或目录"（二进制在 backend-cpp/build/ 下，不在根目录）；
#         而在别处用绝对路径启动，又会因为找不到项目根而拿不到正确的相对路径。
#
#   坑二：环境变量。MQTT_USERNAME / MQTT_PASSWORD / REDIS_URL 都**没有默认值**，
#         它们只存在于 ai-service/.env 里。不 source 的话程序不会报错，
#         只是静默降级成"MQTT 未启用、Redis 队列未启用"——
#         而这两个恰恰是本项目"告警不丢"的两条命脉。
#         这个坑实际踩过：两个后端都跑起来了、/health 也正常，
#         但 /api/v1/realtime/status 里 MQTT 和队列全是 disabled。
# ============================================================================

set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CPP_DIR="${PROJECT_DIR}/backend-cpp"
ENV_FILE="${PROJECT_DIR}/ai-service/.env"
PORT="${BACKEND_PORT:-18001}"

if [ ! -x "${CPP_DIR}/build/industrial-backend" ]; then
    echo "!!! 找不到可执行文件：${CPP_DIR}/build/industrial-backend"
    echo "    先编译："
    echo "        cd ${CPP_DIR}"
    echo "        cmake -S . -B build && cmake --build build -j\"\$(nproc)\""
    exit 1
fi

if [ ! -f "${ENV_FILE}" ]; then
    echo "!!! 找不到 ${ENV_FILE}"
    echo "    MQTT 与 Redis 队列将处于未启用状态（不会报错，但实时链路是断的）"
    echo "    如无此文件，可参考 ai-service/.env.example 创建"
    exit 1
fi

# 端口预检。必须做：cpp-httplib 开了 SO_REUSEPORT，端口被占时**不会**报错，
# 而是两个进程同时监听、内核轮流分配连接 —— 表现为"改好的代码看起来没生效"。
if ss -lnt 2>/dev/null | awk 'NR > 1 {print $4}' | grep -qE "[:.]${PORT}\$"; then
    echo "!!! 端口 ${PORT} 已被占用，拒绝启动。"
    echo "    现有监听者："
    ss -lntp 2>/dev/null | grep -E "[:.]${PORT}\b" | sed 's/^/      /'
    echo "    如果是上一次的残留进程：pkill -f 'industrial-backend'"
    echo "    （SO_REUSEPORT 会让两个进程共享端口而不报错，所以这里必须主动拦）"
    exit 1
fi

# source .env（见上面"坑二"）
set -a
# shellcheck disable=SC1090
. "${ENV_FILE}"
set +a

# 显式指定端口，避免 .env 里的 BACKEND_PORT 覆盖掉这里的意图
export BACKEND_PORT="${PORT}"

cd "${CPP_DIR}" || exit 1

echo "启动 C++ 后端"
echo "    工作目录 : ${CPP_DIR}"
echo "    端口     : ${PORT}"
echo "    .env     : ${ENV_FILE}"
echo "    健康检查 : http://127.0.0.1:${PORT}/health"
echo "    实时状态 : http://127.0.0.1:${PORT}/api/v1/realtime/status"
echo

if [ "${1:-}" = "--daemon" ]; then
    mkdir -p "${PROJECT_DIR}/logs"
    LOG="${PROJECT_DIR}/logs/backend-cpp.log"
    # setsid + </dev/null：让进程脱离当前终端进程组，
    # 否则关掉终端 / Ctrl+C 会把服务一起带走（run.sh 里踩过这个）
    setsid nohup ./build/industrial-backend > "${LOG}" 2>&1 < /dev/null &
    pid=$!
    echo "${pid}" > "${PROJECT_DIR}/logs/backend-cpp.pid"
    sleep 4
    if curl -sf -m 3 "http://127.0.0.1:${PORT}/health" > /dev/null; then
        echo "已就绪（pid=${pid}，日志 ${LOG}）"
        curl -s "http://127.0.0.1:${PORT}/api/v1/realtime/status" | python3 -c '
import json, sys
try:
    data = json.load(sys.stdin)
except Exception:
    raise SystemExit
mqtt, queue = data.get("mqtt", {}), data.get("alarm_queue", {})
print("    MQTT : enabled={} connected={} auth_failed={}".format(
    mqtt.get("enabled"), mqtt.get("connected"), mqtt.get("auth_failed")))
if mqtt.get("error"):
    print("           error = {}".format(mqtt["error"]))
print("    队列 : enabled={} connected={}".format(queue.get("enabled"), queue.get("connected")))
if not mqtt.get("connected"):
    print()
    print("    提示：MQTT 未连接。若是认证失败，先执行（需要 sudo）：")
    print("        sudo {}deploy/mqtt/setup-mqtt-auth.sh".format("'"${PROJECT_DIR}"'/"))
' 2>/dev/null
    else
        echo "!!! 4 秒内未就绪，日志末尾："
        tail -10 "${LOG}" | sed 's/^/      /'
        exit 1
    fi
else
    ./build/industrial-backend
fi
