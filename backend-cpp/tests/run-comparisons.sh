#!/bin/bash
# ============================================================================
# 一键跑完全部「行为等价」对照测试
#
# 用法：backend-cpp/tests/run-comparisons.sh [--keep-python]
#
# ============================================================================
# 为什么需要这个脚本（切换之后才会遇到的问题）
# ============================================================================
# 对照脚本比较的是「Python 后端」与「C++ 后端」的响应。
# 但 2026-09-23 切换之后：
#   · 18000 上跑的是 **C++**（不再是 Python）
#   · Python 后端默认根本不会启动
# 于是直接跑 compare_*.sh 会在开头那一步 "两个后端都在跑吗" 就退出 ——
# 这个退出行为本身是对的（避免跑出一堆假失败），但结果是**对照能力失效了**。
#
# 而"能随时重跑对照"正是保留这些脚本的全部意义。所以本脚本负责：
#   1. 把 **Python 后端临时启到 18001**（切换前是 C++ 的位置）
#   2. 以 `PY=http://127.0.0.1:18001 CPP=http://127.0.0.1:18000` 反向调用各脚本
#      （两个脚本都支持用环境变量覆盖这两个地址）
#   3. 跑完之后把临时起的 Python 后端停掉（除非 --keep-python）
#
# 为什么不干脆改脚本里的默认值：默认值保持"Python=18000 / C++=18001"更贴近
# 迁移期的实际布局，文档与记忆里也是这么记的。用环境变量反向调用只影响这一次。
# ============================================================================

set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CPP_PORT="${CPP_PORT:-18000}"     # 现役 C++ 后端
PY_PORT="${PY_PORT:-18001}"       # 临时给 Python 后端用的端口
LOG="${PROJECT_DIR}/logs/compare-python.log"
CONDA_BIN="${CONDA_BIN:-/home/eden/miniforge3/envs/yolo_opt/bin}"

KEEP_PYTHON=0
[ "${1:-}" = "--keep-python" ] && KEEP_PYTHON=1

python_pid=""

cleanup() {
    if [ -n "${python_pid}" ] && [ "${KEEP_PYTHON}" -eq 0 ]; then
        echo
        echo "停止临时的 Python 后端（pid=${python_pid}）"
        kill -- "-${python_pid}" 2>/dev/null || kill "${python_pid}" 2>/dev/null
    elif [ "${KEEP_PYTHON}" -eq 1 ]; then
        echo
        echo "--keep-python：Python 后端仍在 ${PY_PORT} 上运行（pid=${python_pid}）"
        echo "    手工停止：kill -- -${python_pid}"
    fi
}
trap cleanup EXIT

# ---------------------------------------------------------------------------
echo "=============================================="
echo " 行为等价对照测试"
echo "   C++   （现役）: http://127.0.0.1:${CPP_PORT}"
echo "   Python（临时）: http://127.0.0.1:${PY_PORT}"
echo "=============================================="

# ---- 1) 确认 C++ 后端在跑 ----
if ! curl -sf -m 3 "http://127.0.0.1:${CPP_PORT}/health" > /dev/null 2>&1; then
    echo
    echo "!!! 后端 ${CPP_PORT} 没有响应。先启动："
    echo "        ${PROJECT_DIR}/run.sh"
    exit 1
fi
echo
echo "✓ 后端 ${CPP_PORT} 在跑"

# ---- 2) 临时启动 Python 后端 ----
if curl -sf -m 3 "http://127.0.0.1:${PY_PORT}/health" > /dev/null 2>&1; then
    echo "✓ ${PY_PORT} 上已有服务在跑，直接复用"
    python_pid=""
else
    # 端口预检：别把别的服务当成 Python 后端用（那样对照结果毫无意义）
    if ss -lnt 2>/dev/null | awk 'NR > 1 {print $4}' | grep -qE "[:.]${PY_PORT}\$"; then
        echo
        echo "!!! 端口 ${PY_PORT} 已被占用，但不是本项目后端。"
        ss -lntp 2>/dev/null | grep -E "[:.]${PY_PORT}\b" | sed 's/^/      /'
        echo "    可换一个端口：PY_PORT=18002 $0"
        exit 1
    fi

    echo "启动临时的 Python 后端到 ${PY_PORT} ..."
    # 必须加载 .env：MQTT/Redis 的账号与地址没有代码默认值
    set -a
    # shellcheck disable=SC1091
    . "${PROJECT_DIR}/ai-service/.env"
    set +a
    cd "${PROJECT_DIR}/backend" || exit 1
    setsid nohup env PYTHONUNBUFFERED=1 "${CONDA_BIN}/python" -m uvicorn app.main:app \
        --host 0.0.0.0 --port "${PY_PORT}" > "${LOG}" 2>&1 < /dev/null &
    python_pid=$!
    cd - > /dev/null || true

    for _ in $(seq 1 40); do
        # 与 run.sh 同样的判断：不能只看 200，还要看返回体里的标识
        if curl -sf -m 2 "http://127.0.0.1:${PY_PORT}/health" 2>/dev/null | grep -q industrial; then
            echo "✓ Python 后端已就绪"
            break
        fi
        sleep 1
    done
    if ! curl -sf -m 2 "http://127.0.0.1:${PY_PORT}/health" 2>/dev/null | grep -q industrial; then
        echo "!!! Python 后端 40 秒内未就绪，日志末尾："
        tail -10 "${LOG}" | sed 's/^/      /'
        exit 1
    fi
fi

# ---- 3) 反向调用各对照脚本 ----
cd "${PROJECT_DIR}/backend-cpp" || exit 1
# 两套变量都导出：compare_with_python.sh 历史上用的是 PY_BASE/CPP_BASE，
# 另外三个用 PY/CPP。虽然那个脚本现在已经兼容了，但显式给出更不容易出错。
export PY="http://127.0.0.1:${PY_PORT}"
export CPP="http://127.0.0.1:${CPP_PORT}"
export PY_BASE="http://127.0.0.1:${PY_PORT}"
export CPP_BASE="http://127.0.0.1:${CPP_PORT}"

declare -a NAMES=(
    "compare_with_python.sh|阶段 1/2：设备 / 告警 / 摄像头 / 仪表盘"
    "compare_validation_matrix.sh|null / 类型强转 / 错误体形状矩阵"
    "compare_phase4.sh|阶段 4：检测框 / 指标 / 截图"
    "compare_phase5.sh|阶段 5：分析 / 标注 / 导出 / streams"
)

total_pass=0
total_fail=0
declare -a FAILED_SCRIPTS=()

for entry in "${NAMES[@]}"; do
    script="${entry%%|*}"
    label="${entry#*|}"
    echo
    echo "=============================================="
    echo " ${script}"
    echo "   ${label}"
    echo "=============================================="
    output="$(bash "tests/${script}" 2>&1)"
    echo "${output}" | grep -E '\[FAIL\]|\[注意\]|通过 [0-9]+' || echo "${output}" | tail -5

    passed="$(echo "${output}" | grep -oE '通过 [0-9]+' | grep -oE '[0-9]+' | head -1)"
    failed="$(echo "${output}" | grep -oE '失败 [0-9]+' | grep -oE '[0-9]+' | head -1)"
    total_pass=$((total_pass + ${passed:-0}))
    total_fail=$((total_fail + ${failed:-0}))
    [ "${failed:-0}" != "0" ] && FAILED_SCRIPTS+=("${script}")
done

# ---- 4) C++ 侧的单元测试（不需要对照，直接跑）----
echo
echo "=============================================="
echo " C++ 侧单元测试"
echo "=============================================="
for test in db_smoke_test image_probe_test realtime_smoke_test; do
    printf "  %-24s " "${test}"
    result="$(timeout 120 "./build/${test}" 2>&1 | tail -1)"
    echo "${result}"
    case "${result}" in
        *通过*) total_pass=$((total_pass + 1)) ;;
        *)      total_fail=$((total_fail + 1)); FAILED_SCRIPTS+=("${test}") ;;
    esac
done

echo
echo "=============================================="
printf " 合计：通过 %d   失败 %d\n" "${total_pass}" "${total_fail}"
if [ "${#FAILED_SCRIPTS[@]}" -gt 0 ]; then
    echo " 有失败的套件：${FAILED_SCRIPTS[*]}"
fi
echo "=============================================="

[ "${total_fail}" -eq 0 ] && exit 0 || exit 1
