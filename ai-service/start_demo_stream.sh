#!/bin/bash
# 本地演示流：把一段本地 mp4 循环推进 ZLMediaKit，给 AI 服务当"一路摄像头"。
#
# ============================================================================
# 为什么需要这个脚本
# ============================================================================
# AI 服务只认 RTSP 摄像头，而真机摄像头在 10.223.11.x 实训网段 ——
# 换网段/换机器之后就不可达（实测 RTSP 554 直接不通）。
# 此时「多模型分析」页只会显示"无流 + 数据已过期"，
# 看起来像"多模型功能坏了"，其实是整条链路的第一环（有没有帧）就断了。
#
# 本脚本用 ffmpeg 把一段本地视频循环推给 ZLMediaKit，
# 再由 AI 服务当**普通摄像头**拉走 —— 拉流/推理/转推/上报/设备注册
# 全走同一套代码，不是特判，所以能验证的东西和真机一模一样。
#
# ============================================================================
# 用法
# ============================================================================
#   ./start_demo_stream.sh                    # 起一路（已在跑则不重复起）
#   ./start_demo_stream.sh --stop             # 停掉
#   ./start_demo_stream.sh --status           # 看状态
#   SOURCE=/path/to/other.mp4 ./start_demo_stream.sh    # 换素材
#   STREAM_ID=demo2 ./start_demo_stream.sh              # 换流名（要注意 .env 同步改）
#
# 配套配置：ai-service/.env
#   DEMO_STREAM_URL=rtsp://127.0.0.1/live/demo      # 必须和下面的 STREAM_ID 对应
#   DEMO_CAMERA_NAME=本地演示流                      # 前端设备列表里显示的名字
#
# ⚠️ 两个前提
#   1. ZLMediaKit 要先起来（`cd deploy && docker compose up -d zlmediakit`，
#      它会监听 1935(RTMP) / 554(RTSP) / 8080(HTTP-FLV)）。
#   2. ffmpeg 要有（本机 /usr/bin/ffmpeg）。
# 顺序不敏感：AI 服务打不开流时会每 3 秒重连，脚本后起也能接上；反之亦然。
#
# 为什么不把这一步塞进 run.sh：它依赖本机有视频素材、且只用于演示/自测，
# 塞进一键启动会让"正式部署"也凭空多出一路假摄像头。
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
LOG_DIR="${PROJECT_DIR}/logs"
PID_FILE="${LOG_DIR}/demo-stream.pid"
LOG_FILE="${LOG_DIR}/demo-stream.log"
mkdir -p "${LOG_DIR}"

# 素材与流名。SOURCE 相对路径按项目根目录解析（默认用 output3.mp4，60 秒 1080p）。
SOURCE="${SOURCE:-${PROJECT_DIR}/output3.mp4}"
STREAM_ID="${STREAM_ID:-demo}"
RTMP_BASE="${RTMP_BASE:-rtmp://127.0.0.1:1935/live}"
RTSP_URL="rtsp://127.0.0.1/live/${STREAM_ID}"
# ZLM 的 API（用来判断流到底有没有真的推上去），与 .env 里的配置保持一致
ZLM_URL="${ZLMEDIAKIT_URL:-http://127.0.0.1:8080}"
ZLM_SECRET="${ZLMEDIAKIT_SECRET:-industrial-zlm-secret-2026}"

running_pid() {
    [ -f "${PID_FILE}" ] || return 1
    local pid
    pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
    [ -n "${pid}" ] || return 1
    kill -0 "${pid}" 2>/dev/null || return 1
    echo "${pid}"
}

zlm_has_stream() {
    # ⚠️ 不能用 "stream":"demo" 这种紧凑写法去 grep：
    # ZLM 的 JSON 是带空格的（`"stream" : "demo"`），紧凑匹配永远匹配不上，
    # 表现就是"流明明推上去了，脚本却说没有" —— 这类假报警比不检查更误导人。
    curl -s -m 3 "${ZLM_URL}/index/api/getMediaList?secret=${ZLM_SECRET}" 2>/dev/null \
        | grep -qE "\"stream\"[[:space:]]*:[[:space:]]*\"${STREAM_ID}\""
}

show_status() {
    local pid
    if pid="$(running_pid)"; then
        echo "演示流进程：运行中（pid ${pid}）"
    else
        echo "演示流进程：未运行"
    fi
    if zlm_has_stream; then
        echo "ZLMediaKit ：已收到流 ${STREAM_ID}（可拉 ${RTSP_URL}）"
    else
        echo "ZLMediaKit ：没有流 ${STREAM_ID}（ZLM 没起来，或本脚本还没推上去）"
    fi
    echo "日志       ：${LOG_FILE}"
}

stop_stream() {
    local pid
    if pid="$(running_pid)"; then
        # 只杀这一路推流进程。ffmpeg 会自己退出，不需要额外等。
        kill "${pid}" 2>/dev/null || true
        sleep 1
        kill -9 "${pid}" 2>/dev/null || true
        echo "已停止演示流（pid ${pid}）"
    else
        echo "演示流本来就没在跑"
    fi
    rm -f "${PID_FILE}"
}

start_stream() {
    if running_pid >/dev/null; then
        echo "演示流已在运行，不重复启动。用 --status 查看，或先 --stop。"
        return 0
    fi
    if [ ! -f "${SOURCE}" ]; then
        echo "找不到素材：${SOURCE}"
        echo "用 SOURCE=/path/to/video.mp4 ./start_demo_stream.sh 指定一个，"
        echo "或把素材放到项目根目录（默认 output3.mp4）。"
        return 1
    fi
    if ! command -v ffmpeg >/dev/null 2>&1; then
        echo "没有 ffmpeg，无法推流（apt install ffmpeg）"
        return 1
    fi
    if ! zlm_has_stream && ! curl -s -m 2 "${ZLM_URL}/index/api/getServerConfig?secret=${ZLM_SECRET}" >/dev/null 2>&1; then
        # 不是致命错误（ZLM 可能刚起来），但要说清楚，否则"推上去了却拉不到"很难查
        echo "提示：连不上 ZLMediaKit（${ZLM_URL}），确认 'cd deploy && docker compose up -d zlmediakit' 已执行"
    fi

    # -re            按原帧率推送（不加会全速把 60 秒素材瞬间推完）
    # -stream_loop -1 循环播放，让"摄像头"一直有画面
    # -c:v copy      不转码（素材本来就是 h264，转码纯属浪费 CPU）
    nohup setsid ffmpeg -nostdin -loglevel warning -re -stream_loop -1 \
        -i "${SOURCE}" -an -c:v copy -f flv "${RTMP_BASE}/${STREAM_ID}" \
        > "${LOG_FILE}" 2>&1 < /dev/null &
    local pid=$!
    echo "${pid}" > "${PID_FILE}"
    echo "已启动演示流（pid ${pid}）：$(basename "${SOURCE}") → ${RTMP_BASE}/${STREAM_ID}"

    # 等 ZLM 把流建出来再返回，避免"脚本说好了、AI 服务却还连不上"
    local ok=0
    for _ in $(seq 1 15); do
        if zlm_has_stream; then ok=1; break; fi
        sleep 1
    done
    if [ "${ok}" = "1" ]; then
        echo "ZLMediaKit 已收到流。AI 服务请把 .env 里设成："
    else
        echo "⚠️ 15 秒内没在 ZLMediaKit 里看到流，日志末尾："
        tail -5 "${LOG_FILE}"
        echo "AI 服务仍可尝试连接（会每 3 秒重连），但先确认："
    fi
    echo "    DEMO_STREAM_URL=${RTSP_URL}"
    echo "然后重启 AI 服务（./run.sh 或只重启 ai-service）。"
}

case "${1:-}" in
    --stop) stop_stream ;;
    --status) show_status ;;
    "") start_stream ;;
    *)
        echo "未知参数 $1（可用：--stop / --status / 空）"
        exit 2
        ;;
esac
