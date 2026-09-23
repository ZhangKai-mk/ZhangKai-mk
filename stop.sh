#!/bin/bash
# 停止工业安防监控的全部服务
set -uo pipefail

PROJECT_DIR="/home/eden/ShiXun/project1-1"
LOG_DIR="${PROJECT_DIR}/logs"

# 必须与 run.sh 里的同名变量保持一致（见 docs/端口配置说明.md）
BACKEND_PORT="${BACKEND_PORT:-18000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"

stop_by_pidfile() {
    local name="$1"
    local pidfile="${LOG_DIR}/${name}.pid"
    if [ -f "${pidfile}" ]; then
        local pid
        pid=$(cat "${pidfile}")
        if kill -0 "${pid}" 2>/dev/null; then
            # 结束整个进程组，确保 uvicorn/vite 的子进程一并退出
            kill -- "-${pid}" 2>/dev/null || kill "${pid}" 2>/dev/null
            echo "已停止 ${name} (pid=${pid})"
        else
            # 不能用“未在运行”误导：pid 文件里的进程死了，
            # 不代表服务不在跑 —— 很可能另有一个残留进程占着端口。
            echo "${name}：pid 文件已失效（pid=${pid} 不存在），改用兜底清理"
        fi
        rm -f "${pidfile}"
    else
        echo "${name} 没有 pid 文件，改用兜底清理"
    fi
}

# 兜底清理：按端口找出真正的占用者。
# 为什么必须有这一步 —— pid 文件可能不可信：
#   曾出现 run.sh 在端口被占时启动后端，uvicorn 因 EADDRINUSE 立即退出，
#   但 backend.pid 仍被写成那个**已死进程**的 pid。于是本脚本报“未在运行”，
#   而真正的旧后端一直活着占着 18000；此后每次 run.sh 都启动失败，
#   却因为旧后端仍应答 /health 而显示“启动完成”。
#   只有按端口查，才能把这个死循环断掉。
kill_port_owner() {
    local name="$1" port="$2"
    local pids pid
    pids=$(ss -lntp 2>/dev/null | grep -E "[:.]${port}\b" \
        | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
    [ -z "${pids}" ] && return 0
    echo "  ${name}：端口 ${port} 仍被占用，按端口清理残留进程"
    for pid in ${pids}; do
        kill -- "-${pid}" 2>/dev/null || kill "${pid}" 2>/dev/null
        echo "    已停止 pid=${pid}（${name}）"
    done
}

# 前端用 npm 启动、进程名是 node；AI 服务同理，都没有稳定的进程名，
# 所以除了 pid 文件还要按命令行特征兜底（前面已提过：pid 文件可能失效）。
stop_by_pidfile backend
stop_by_pidfile ai-service
stop_by_pidfile frontend

pkill -f "vite" 2>/dev/null || true
pkill -f "stream_puller.py" 2>/dev/null || true

# C++ 后端（2026-09-23 起为现役实现）。
# ⚠️ 必须用 pkill -f 而不是 pkill -x：Linux 的进程名上限是 15 字符，
#    "industrial-backend" 有 18 个字符，内核里存的是截断后的
#    "industrial-back"，用 -x 精确匹配永远匹配不到（零报错、零效果）。
#    这个坑实测踩过，见 /memories/repo/backend-cpp-lessons.md。
pkill -f "industrial-backend" 2>/dev/null || true

# 等进程真正退出、端口释放后再查，否则会拿到已经要退出的进程
sleep 1
kill_port_owner backend "${BACKEND_PORT}"
kill_port_owner frontend "${FRONTEND_PORT}"

echo
echo "基础设施容器仍在运行。如需一并停止："
echo "  cd ${PROJECT_DIR}/deploy && docker compose down"
echo "（加 -v 会同时删除 MySQL 数据卷，谨慎使用）"
