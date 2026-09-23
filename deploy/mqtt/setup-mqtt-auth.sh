#!/bin/bash
# ============================================================================
# 创建 Mosquitto 账号与 ACL（实时告警通道的前置步骤）
#
# 用法：sudo /home/eden/ShiXun/project1-1/deploy/mqtt/setup-mqtt-auth.sh
#
# 为什么必须用 sudo：要写 /etc/mosquitto/passwd、/etc/mosquitto/acl，
# 并重启 systemd 服务。
#
# 为什么不做成"自动执行"：涉及系统级凭据与 systemd 服务重启，
# 应当由人显式确认后再跑。
#
# ============================================================================
# 本脚本做四件事
# ============================================================================
#   1. 从项目配置文件里读账号密码（**唯一来源**，不在脚本里另写一份）
#        - ai-service/.env  →  MQTT_USERNAME / MQTT_PASSWORD      （后端，发布）
#        - frontend/.env    →  VITE_MQTT_USERNAME / VITE_MQTT_PASSWORD（前端，只读）
#   2. 用 mosquitto_passwd 创建（或覆盖）这两个用户
#   3. 安装 ACL 到 /etc/mosquitto/acl，并把 acl_file 写进配置
#   4. 重启 mosquitto 并打印验证命令
#
# ============================================================================
# 为什么要分两个账号（这是本脚本存在的核心理由）
# ============================================================================
# 浏览器里的一切都是公开的 —— 前端要连 broker，就必须把凭据交给浏览器，
# 那么凭据就是公开的。所以不能图省事让前后端共用一个账号：
# 共用 = 任何访客都能 publish 伪造告警。
# 分成"后端可写 / 前端只读"之后，即使前端凭据泄露，也只能读、不能写。
# ============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_AI="${PROJECT_DIR}/ai-service/.env"
ENV_FE="${PROJECT_DIR}/frontend/.env"
ACL_SRC="${PROJECT_DIR}/deploy/mqtt/acl"
ACL_DST="/etc/mosquitto/acl"
PASSWD_FILE="/etc/mosquitto/passwd"
CONF_FILE="/etc/mosquitto/conf.d/default.conf"

if [ "$(id -u)" -ne 0 ]; then
    echo "!!! 需要 root 权限（要写 /etc/mosquitto 并重启服务）"
    echo "    请用： sudo $0"
    exit 1
fi

# 读 .env 里的某个键。用 awk 而不是 source：
# 直接 source 会把配置文件里的注释和空行也当 shell 执行，
# 而且万一里面有命令替换（$(...)）就会被真的执行掉。
read_env() {
    local file="$1" key="$2"
    [ -f "${file}" ] || return 1
    awk -F= -v k="${key}" '
        /^[[:space:]]*#/ { next }
        $1 == k {
            sub("^"k"=", "")
            gsub(/^[[:space:]]+|[[:space:]]+$/, "")
            gsub(/^"|"$/, "")
            print
            exit
        }
    ' "${file}"
}

echo "==> 1/5 读取配置"
BACKEND_USER="$(read_env "${ENV_AI}" MQTT_USERNAME || true)"
BACKEND_PASS="$(read_env "${ENV_AI}" MQTT_PASSWORD || true)"
VIEWER_USER="$(read_env "${ENV_FE}" VITE_MQTT_USERNAME || true)"
VIEWER_PASS="$(read_env "${ENV_FE}" VITE_MQTT_PASSWORD || true)"

missing=0
for pair in "MQTT_USERNAME:${BACKEND_USER}" "MQTT_PASSWORD:${BACKEND_PASS}" \
            "VITE_MQTT_USERNAME:${VIEWER_USER}" "VITE_MQTT_PASSWORD:${VIEWER_PASS}"; do
    name="${pair%%:*}"
    value="${pair#*:}"
    if [ -z "${value}" ]; then
        echo "    !!! 缺少 ${name}（${ENV_AI} 或 ${ENV_FE}）"
        missing=1
    fi
done
if [ "${missing}" -ne 0 ]; then
    echo "    请先：cp ai-service/.env.example ai-service/.env && cp frontend/.env.example frontend/.env"
    exit 1
fi

if [ "${BACKEND_USER}" = "${VIEWER_USER}" ]; then
    echo "    !!! 前后端用了同一个账号"
    echo "        这会让浏览器里公开的凭据同时具备发布权限（可伪造告警）。"
    echo "        请把 frontend/.env 的 VITE_MQTT_USERNAME 改成另一个名字。"
    exit 1
fi

echo "    发布账号：${BACKEND_USER}（来自 ai-service/.env）"
echo "    只读账号：${VIEWER_USER}（来自 frontend/.env）"

echo "==> 2/5 创建/更新账号"
# -b 是批量模式（密码从命令行给）。会覆盖已存在的同名用户，所以可重复执行。
touch "${PASSWD_FILE}"
chown mosquitto:mosquitto "${PASSWD_FILE}" 2>/dev/null || true
chmod 600 "${PASSWD_FILE}"
mosquitto_passwd -b "${PASSWD_FILE}" "${BACKEND_USER}" "${BACKEND_PASS}"
mosquitto_passwd -b "${PASSWD_FILE}" "${VIEWER_USER}" "${VIEWER_PASS}"

echo "==> 3/5 安装 ACL"
install -o root -g mosquitto -m 640 "${ACL_SRC}" "${ACL_DST}"
echo "    已安装到 ${ACL_DST}"

echo "==> 4/5 配置 acl_file"
if grep -qE '^[[:space:]]*acl_file' "${CONF_FILE}"; then
    echo "    已存在 acl_file 配置，跳过"
else
    {
        echo ""
        echo "# 主题级访问控制（由 deploy/mqtt/setup-mqtt-auth.sh 添加）"
        echo "# 后端可写 industrial/#，前端只读 industrial/#"
        echo "acl_file ${ACL_DST}"
    } >> "${CONF_FILE}"
    echo "    已追加 acl_file 到 ${CONF_FILE}"
fi

echo "==> 5/5 重启 Mosquitto"
systemctl restart mosquitto
sleep 1
if systemctl is-active --quiet mosquitto; then
    echo "    Mosquitto 已重启（active）"
else
    echo "    !!! Mosquitto 启动失败，日志末尾："
    journalctl -u mosquitto -n 20 --no-pager | sed 's/^/        /'
    exit 1
fi

echo
echo "==================== 完成 ===================="
echo "接下来可以这样验证（不需要 sudo）："
echo
echo "  # 1. 后端发布账号能发："
echo "  mosquitto_pub -h 127.0.0.1 -p 1883 \\"
echo "      -u '${BACKEND_USER}' -P '<ai-service/.env 里的密码>' \\"
echo "      -t industrial/alarms -m '{\"event\":\"alarm.created\",\"id\":9999,\"camera_id\":\"cam_test\",\"type\":\"sleeping\",\"message\":\"通道自检\",\"confidence\":0.99,\"timestamp\":\"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}'"
echo
echo "  # 2. 前端只读账号能收（另开一个终端）："
echo "  mosquitto_sub -h 127.0.0.1 -p 1883 \\"
echo "      -u '${VIEWER_USER}' -P '<frontend/.env 里的密码>' -t 'industrial/#' -v"
echo
echo "  # 3. 确认只读账号**发不了**（应当报错/被拒绝，这正说明权限是对的）："
echo "  mosquitto_pub -h 127.0.0.1 -p 1883 \\"
echo "      -u '${VIEWER_USER}' -P '<frontend/.env 里的密码>' \\"
echo "      -t industrial/alarms -m test"
echo "=============================================="
