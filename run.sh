#!/bin/bash
# 工业安防监控 —— 一键启动
#
# 设计说明：uvicorn / AI 服务 / vite 都是常驻阻塞进程。
# 如果顺序同步执行，第一个进程就会把脚本永久卡住，后面两个永远起不来。
# 所以这里统一用 nohup 放到后台，并把 pid 和日志分别落盘，便于单独重启和排查。
set -uo pipefail

PROJECT_DIR="/home/eden/ShiXun/project1-1"
CONDA_BIN="/home/eden/miniforge3/envs/yolo_opt/bin"
LOG_DIR="${PROJECT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# 把 conda 环境加入 PATH（关键！）
# npm 的启动脚本用 `#!/usr/bin/env node` 查找 node。
# 如果只写绝对路径 "${CONDA_BIN}/npm" 而不把该目录加入 PATH，
# npm 会因为找不到 node 而立刻失败，日志里只有一行：
#     env: 'node': No such file or directory
# 表现就是前端页面完全打不开。
export PATH="${CONDA_BIN}:${PATH}"

# 加载 AI 服务配置。
# .env 是唯一的人工配置入口（模板见 ai-service/.env.example）。
ENV_FILE="${PROJECT_DIR}/ai-service/.env"
if [ -f "${ENV_FILE}" ]; then
    set -a                      # 让文件里的变量自动导出给子进程
    # shellcheck disable=SC1090
    . "${ENV_FILE}"
    set +a
    echo "    已加载配置: ai-service/.env"
else
    # 没有 .env 时强制使用默认值。
    # 必须显式赋值而不是 ${VAR:-默认}：否则操作员 shell 里残留的调试变量
    # （例如之前测试用的 BACKEND_URL=http://127.0.0.1:8030）会被静默继承，
    # 服务连到错误地址，表现为"后端明明在跑却报 Connection refused"。
    export BACKEND_URL="http://127.0.0.1:18000"
    # 实时告警通道在无配置文件时**显式关闭**：
    # 没有凭据连 Mosquitto 只会刷一屏连接失败日志，不如干干净净地关掉。
    # 用 unset 而不是赋空串：赋空串时 os.getenv 返回 ""，
    # 和"未配置"在语义上分不清楚（config.py 里判断的是真假值，但显式 unset 更不容易误读）。
    unset REDIS_URL 2>/dev/null || true
    unset MQTT_USERNAME MQTT_PASSWORD 2>/dev/null || true
    export MQTT_ENABLED=0
fi

# 后端端口是 18000 而不是默认的 8000。
# 原因：本机同时跑着另一个项目（visionops-platform），它的 visionops-backend
# 容器占用了 0.0.0.0:8000，本项目后端启动时会 EADDRINUSE 直接退出；
# 更坑的是旧的就绪检查只看 /health 是否 2xx，会被那个后端的 /health 骗过，
# 打印"后端已就绪"但其实本项目后端根本没起来（详见 docs/端口配置说明.md）。
BACKEND_PORT=18000

# ============================================================================
# 后端实现：cpp（现役）| python（回退）
# ============================================================================
# 2026-09-23 从 Python 切到 C++。切换前经过了 5 个阶段的逐接口对照验证：
#   接口覆盖 40/40、211 项断言全通过（见 docs/backend-cpp-migration.md）。
#
# ⚠️ 一键回退：把下面改成 python 即可，无需改其它地方。
#    唯一需要额外注意的：MySQL 未就绪时的 SQLite 回退**只对 Python 版有效**
#    （C++ 版只走 MySQL 协议），这一点在下面的数据库分支里会明确拦住。
BACKEND_IMPL="${BACKEND_IMPL:-cpp}"
# C++ 版可执行文件（迁移期它默认监听 18001，这里用 BACKEND_PORT 覆盖成 18000）
CPP_BACKEND_BIN="${PROJECT_DIR}/backend-cpp/build/industrial-backend"
# 前端端口。下面用它做「启动前占用预检」和「就绪探测」，
# 两处必须用同一个值，否则预检通过、探测的却是另一个端口。
FRONTEND_PORT=5173

# 简单的按大小轮转，保留一份历史。
# 为什么要做：uvicorn 会为每一次检测上报记一条访问日志，
# 5 路 × 4fps ≈ 20 条/秒，不轮转的话 backend.log 几小时就能涨到几十 MB。
MAX_LOG_MB="${MAX_LOG_MB:-50}"
rotate_log() {
    local file="$1"
    if [ -f "${file}" ]; then
        local size
        size=$(stat -c %s "${file}" 2>/dev/null || echo 0)
        if [ "${size}" -gt $((MAX_LOG_MB * 1024 * 1024)) ]; then
            mv -f "${file}" "${file}.1"
            echo "    日志已轮转：${file} 超过 ${MAX_LOG_MB}MB"
        fi
    fi
}
for name in backend ai-service frontend; do
    rotate_log "${LOG_DIR}/${name}.log"
done

# 端口是否已被监听。用 ss 而不是 lsof：工控机上不一定装 lsof。
port_in_use() {
    ss -lnt 2>/dev/null | awk 'NR>1 {print $4}' | grep -qE "[:.]${1}$"
}

# 打印占用指定端口的进程，供报错时直接看到"到底是谁占着"。
show_port_owner() {
    ss -lntp 2>/dev/null | grep -E "[:.]${1}\b" | sed 's/^/      /'
}

echo "==> 1/4 启动基础设施（ZLMediaKit + MySQL + Redis）"
cd "${PROJECT_DIR}/deploy"
docker compose up -d zlmediakit

# 先检查镜像是否存在。
# 直接 `docker compose up -d mysql` 在镜像缺失时会触发拉取，
# 在国内网络下可能卡住几十分钟，把整个启动脚本堵死。
MYSQL_READY=0
if docker image inspect mysql:8.0 >/dev/null 2>&1; then
    docker compose up -d mysql
    echo "==> 等待 MySQL 就绪（首次启动需初始化数据目录，可能要 30 秒以上）"
    for _ in $(seq 1 60); do
        if docker exec industrial-mysql mysqladmin ping -h127.0.0.1 -uroot -proot123 --silent >/dev/null 2>&1; then
            MYSQL_READY=1
            echo "    MySQL 已就绪"
            break
        fi
        sleep 2
    done
else
    echo "    未找到 mysql:8.0 镜像，本次跳过 MySQL（不触发下载，避免启动脚本长时间阻塞）"
fi

# Redis 补录队列。与 MySQL 同样的理由：镜像不存在时不要触发拉取。
# 它没起来不会阻止系统运行（后端消费者会自己重试），只是失去"后端宕机时的告警补录"能力。
if docker image inspect redis:7-alpine >/dev/null 2>&1; then
    docker compose up -d redis
else
    echo "    未找到 redis:7-alpine 镜像，本次跳过 Redis"
    echo "    （补录功能不可用；需要时执行：cd ${PROJECT_DIR}/deploy && docker compose up -d redis）"
fi

# Mosquitto 是宿主机用 apt 装的（不在 compose 里），所以这里单独探测。
# 它挂了只影响"前端实时弹窗"，告警仍然会正常入库，所以只警告不阻断启动。
if port_in_use 1883; then
    echo "    Mosquitto 已监听 1883/9002（实时告警可用）"
else
    echo "    !!! Mosquitto 未在 1883 监听，本次前端不会收到实时告警"
    echo "        启动：sudo systemctl start mosquitto"
    echo "        首次还需创建账号：sudo ${PROJECT_DIR}/deploy/mqtt/setup-mqtt-auth.sh"
fi

# 数据库回退：MySQL 不可用时允许用本地 SQLite 先把系统跑起来，
# 便于在镜像还没拉好、或临时演示时不被阻塞。生产环境必须用 MySQL。
#
# ⚠️ 这个回退**只有 Python 版支持**（SQLAlchemy 能同时说 MySQL 与 SQLite 两种方言）。
#    C++ 版走的是原生 libmysqlclient，只认 MySQL 协议 —— 如果在这里给它塞一个
#    sqlite:// 的连接串，它会连不上库、然后以“数据库不可用”退出，
#    而使用者看到的只是“后端起不来”，很难联想到是回退机制不适用。
#    所以这里直接拦住并说清怎么选：要么先把 MySQL 拉起来，要么切回 Python 版。
if [ "${MYSQL_READY}" -eq 1 ]; then
    export DATABASE_URL="mysql+pymysql://industrial:industrial123@127.0.0.1:3307/industrial?charset=utf8mb4"
else
    echo
    echo "!!! 警告：MySQL 未就绪。"
    echo "    常见原因：mysql:8.0 镜像还没下载完。可执行："
    echo "        cd ${PROJECT_DIR}/deploy && docker compose up -d mysql"
    if [ "${BACKEND_IMPL}" = "cpp" ]; then
        echo
        echo "    当前后端实现是 C++，**不支持** SQLite 回退（它只走 MySQL 协议）。"
        echo "    两个选择："
        echo "      1) 先启动 MySQL（推荐）：cd deploy && docker compose up -d mysql"
        echo "      2) 临时改用 Python 后端：把 run.sh 里的 BACKEND_IMPL 改成 python"
        echo
        exit 1
    fi
    echo "    本次将使用本地 SQLite 回退启动，数据文件在 backend/alarms.db"
    echo
    # 显式赋值，不用 ${DATABASE_URL:-...}：
    # 否则 shell 里残留的旧值（比如指向已删除的临时文件）会被继续使用
    export DATABASE_URL="sqlite:///./alarms.db"
fi

echo "==> 2/4 启动后端 API"

# 启动前必须先确认端口空闲。否则会进入一种极难排查的状态：
#   uvicorn 因 EADDRINUSE 立即退出，但 backend.pid 仍被写成那个**已死进程**的 pid；
#   而就绪检查会因为**上一次残留的旧后端**仍在应答 /health 而显示"启动完成"；
#   之后 stop.sh 又因为 pid 文件指向死进程而报"未在运行"，旧进程再也停不掉。
# 一旦落到这个状态，后续每次 run.sh 都会"成功"，而新后端其实从未启动。
if port_in_use "${BACKEND_PORT}"; then
    echo
    echo "!!! 后端端口 ${BACKEND_PORT} 已被占用，拒绝启动（避免假成功）。"
    echo "    占用者："
    show_port_owner "${BACKEND_PORT}"
    echo
    echo "    处理办法："
    echo "      1) 先清理残留：${PROJECT_DIR}/stop.sh"
    echo "      2) 若残留进程属于本项目，也可直接结束上面列出的 pid"
    echo "      3) 若是其它项目长期占用，改端口需同步 5 个地方，"
    echo "         见 docs/端口配置说明.md 的检查清单"
    echo
    exit 1
fi

# ---------------------------------------------------------------------------
# C++ 版后端（现役）
# ---------------------------------------------------------------------------
# ⚠️ 端口策略：C++ 版默认监听 18001（迁移期与 Python 版并存用），
#    但**切换后要让它监听 18000** —— 即 Python 版原来的端口。
#    这样 AI 服务的 BACKEND_URL、前端的代理默认值、docs 里的端口说明
#    全都不用动，切换对其它组件完全透明（只改这一处）。
#    C++ 版读 BACKEND_PORT 环境变量覆盖默认端口，见 backend-cpp/src/config.cpp。
#
# ⚠️ 工作目录必须是 backend-cpp：程序靠"向上找同时含 ai-service 与 backend
#    的目录"来定位项目根，在别处启动会找不到相对路径。
#
# setsid + </dev/null 是必需的（Python 版留下的一条经验，对 C++ 同样成立）：
#   nohup 只忽略 SIGHUP，挡不住 Ctrl+C 的 SIGINT / timeout 的 SIGTERM；
#   不带 setsid 时进程与脚本同属一个进程组，脚本一被打断就一起被带走。
#   曾发生：run.sh 启动成功约 20 秒后三个服务全部消失。
#   副作用是好的：setsid 后 pgid == pid，stop.sh 的 `kill -- -$pid` 能精确清掉整组。
#
# ⚠️ 回退到 Python 版：把顶部的 BACKEND_IMPL 改成 python 即可（不用改这里）。
if [ "${BACKEND_IMPL}" = "cpp" ]; then
    # 可执行文件不存在时**不静默回退**到 Python：那会让使用者以为切换成功了，
    # 实际跑的还是旧后端。明确报错并给出编译命令。
    if [ ! -x "${CPP_BACKEND_BIN}" ]; then
        echo "    !!! 找不到 C++ 后端可执行文件：${CPP_BACKEND_BIN}"
        echo "        先编译："
        echo "            cd ${PROJECT_DIR}/backend-cpp"
        echo "            cmake -S . -B build && cmake --build build -j\"\$(nproc)\""
        echo "        或临时回退到 Python：把 run.sh 里的 BACKEND_IMPL 改成 python"
        exit 1
    fi
    cd "${PROJECT_DIR}/backend-cpp"
    setsid nohup env BACKEND_PORT="${BACKEND_PORT}" ./build/industrial-backend \
        > "${LOG_DIR}/backend.log" 2>&1 < /dev/null &
    echo $! > "${LOG_DIR}/backend.pid"
    echo "    后端实现：C++（${CPP_BACKEND_BIN}，监听 ${BACKEND_PORT}）"
else
    echo "    后端实现：Python（回退模式）"
    cd "${PROJECT_DIR}/backend"
    # PYTHONUNBUFFERED=1 必须加：输出重定向到文件时 Python 是块缓冲的，
    # 不关缓冲的话 tail -f 长时间看不到任何日志，等于无法运维。
    setsid nohup env PYTHONUNBUFFERED=1 "${CONDA_BIN}/python" -m uvicorn app.main:app --host 0.0.0.0 --port "${BACKEND_PORT}" \
        > "${LOG_DIR}/backend.log" 2>&1 < /dev/null &
    echo $! > "${LOG_DIR}/backend.pid"
fi

# 必须等后端就绪再启动 AI 服务。
# 否则 AI 服务启动瞬间会拿不到后端，触发大量"连接被拒绝"重试日志。
echo "    等待后端就绪..."
for _ in $(seq 1 40); do
    # 不能只看 HTTP 200：8000 上曾跑着另一个项目（VisionOps）的后端，
    # 它也有 /health 且返回 200，会把这里骗成"已就绪"。
    # 因此再校验一次返回体里的 service 标识，确认是本项目的后端。
    if curl -sf -m 2 "http://127.0.0.1:${BACKEND_PORT}/health" 2>/dev/null | grep -q 'industrial'; then
        echo "    后端已就绪"
        break
    fi
    sleep 1
done
if ! curl -sf -m 2 "http://127.0.0.1:${BACKEND_PORT}/health" 2>/dev/null | grep -q 'industrial'; then
    echo "    警告：后端 40 秒内未就绪，请查看 ${LOG_DIR}/backend.log"
fi

# 再确认"我们刚启动的那个进程"还活着。
# 只看 /health 不够：端口上跑的如果是上一次残留的后端，它同样会应答，
# 于是脚本报"已就绪"而后端实际根本没起来。只有"pid 存活" + "端口应答"
# 同时成立，才能证明这次真的启动成功了。
BACKEND_PID="$(cat "${LOG_DIR}/backend.pid" 2>/dev/null || true)"
if [ -z "${BACKEND_PID}" ] || ! kill -0 "${BACKEND_PID}" 2>/dev/null; then
    echo "    !!! 后端进程已退出（pid=${BACKEND_PID:-未知}），${LOG_DIR}/backend.log 末尾："
    tail -5 "${LOG_DIR}/backend.log" 2>/dev/null | sed 's/^/        /'
fi

echo "==> 3/4 启动 AI 推理服务（默认不弹 OpenCV 窗口）"
cd "${PROJECT_DIR}/ai-service"
# OPENCV_LOG_LEVEL 必须在 python 启动前设置，否则 cv2 导入时已初始化日志级别
# YOLO_AUTOINSTALL=false 很重要：ultralytics 默认会"自动补装"缺失依赖，
# 它曾把支持 GPU 的 onnxruntime-gpu 覆盖成 CPU-only 版本，导致 ONNX 静默退回 CPU。
OPENCV_SHOW_WINDOWS=0 OPENCV_LOG_LEVEL=ERROR OPENCV_FFMPEG_LOGLEVEL=error \
    YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1 \
    setsid nohup "${CONDA_BIN}/python" stream_puller.py \
    > "${LOG_DIR}/ai-service.log" 2>&1 < /dev/null &
echo $! > "${LOG_DIR}/ai-service.pid"

echo "==> 4/4 启动前端"

# 同后端：vite 发现 5173 被占用时会**自动改用 5174**，
# 而下面的就绪探测固定查 5173 —— 于是"探测结果是旧的、页面地址是新的"，
# 表现为打印"前端已就绪"但浏览器打开的还是旧页面。这里直接拒绝启动。
if port_in_use "${FRONTEND_PORT}"; then
    echo "    !!! 前端端口 ${FRONTEND_PORT} 已被占用，拒绝启动。"
    echo "    占用者："
    show_port_owner "${FRONTEND_PORT}"
    echo "    vite 在被占用时会静默改用其它端口，导致就绪探测与页面地址不一致。"
    echo "    请先执行 ${PROJECT_DIR}/stop.sh 清理。"
    exit 1
fi

cd "${PROJECT_DIR}/frontend"
# --host 0.0.0.0：允许局域网其他机器（如值班室电脑）访问，工控现场常用
# setsid 尤其重要：npm 会 fork 出 vite，vite 是 npm 的子进程。
setsid nohup npm run dev -- --host 0.0.0.0 > "${LOG_DIR}/frontend.log" 2>&1 < /dev/null &
# 这里记的是 **npm 的 pid，不是 vite 的 pid**（vite 是 npm 的子进程）。
# 这是正常的，不要"修"成去查 vite：setsid 让 npm 成为会话/进程组首领，
# vite 继承同一进程组，所以 stop.sh 的 `kill -- -<npm pid>` 能连 vite 一起收掉；
# 万一没收掉，stop.sh 还有"按端口 5173 查占用者"的兜底。
echo $! > "${LOG_DIR}/frontend.pid"

# 必须校验前端是否真的起来了。
# 否则前端崩溃时脚本仍然打印"启动完成"，用户打开浏览器才发现打不开，
# 而且真正的报错藏在 frontend.log 里很难发现。
echo "    等待前端就绪..."
FRONTEND_OK=0
for _ in $(seq 1 30); do
    if curl -sf -m 2 "http://127.0.0.1:${FRONTEND_PORT}/" >/dev/null 2>&1; then
        FRONTEND_OK=1
        echo "    前端已就绪"
        break
    fi
    sleep 1
done
if [ "${FRONTEND_OK}" -eq 0 ]; then
    echo "    !!! 前端启动失败，frontend.log 末尾内容："
    tail -5 "${LOG_DIR}/frontend.log" | sed 's/^/        /'
fi

sleep 1
echo
echo "==================== 启动完成 ===================="
if [ "${FRONTEND_OK}" -eq 1 ]; then
    echo "前端页面    http://localhost:${FRONTEND_PORT}"
else
    echo "前端页面    ❌ 未启动成功，请看上面的错误提示"
fi
echo "后端接口    http://localhost:${BACKEND_PORT}/health"
echo "后端实现    ${BACKEND_IMPL}"
# 上面这行曾经是 http://localhost:${BACKEND_PORT}/docs （FastAPI 自带的 Swagger UI）。
# 2026-09-23 切到 C++ 版后该路径**不再存在**（实测返回 404）——
# C++ 版没有自动生成交互式 API 文档的能力，这是切换时明确接受的代价。
# 接口契约现在以这两处为准：
#   · docs/backend-cpp-migration.md 的逐接口验收清单
#   · backend-cpp/tests/compare_*.sh 里固化的请求/响应断言（可重复运行）
echo "接口契约    docs/backend-cpp-migration.md（Swagger UI 已随 Python 版移除）"
echo "ZLMediaKit  http://localhost:8080"
echo "实时通道自检 http://localhost:${BACKEND_PORT}/api/v1/realtime/status"
echo
echo "日志目录    ${LOG_DIR}"
echo "查看 AI 推理与告警：  tail -f ${LOG_DIR}/ai-service.log"
echo "停止全部服务：        ${PROJECT_DIR}/stop.sh"
echo "=================================================="
