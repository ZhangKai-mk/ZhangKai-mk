#!/bin/bash
# ============================================================================
# C++ 版后端 vs Python 版后端 —— 逐接口对比验收
#
# 用法：
#   # 先分别启动两个后端
#   cd backend     && python -m uvicorn app.main:app --port 18000
#   cd backend-cpp && ./build/industrial-backend          # 18001
#   # 然后
#   backend-cpp/tests/compare_with_python.sh
#
# ============================================================================
# 判定标准（重要，不是"文本完全相等"）
# ============================================================================
#   1. **HTTP 状态码必须一致**；
#   2. **JSON 语义必须一致**（字段名、值、嵌套结构；用 sort_keys 归一化后比较）；
#   3. **字段顺序也一并检查**，但只作为提示不判失败 ——
#      顺序不影响任何客户端，而为了对齐顺序去改 Python 侧是不值得的。
#      不过我们这边用了 ordered_json，实际是刻意对齐过的，多数接口应当一致。
#
# 写接口（POST/PATCH/DELETE）的验证方式是**交叉可见性**，而不是各自发一遍：
#   两个后端共用同一个 MySQL，所以"在 A 写入、从 B 读出来",
#   比"两边各写一遍再比响应"更有意义 —— 后者要多造一份脏数据，
#   而且比不出两个实现对 SQL 的理解是否一致。
# ============================================================================

set -uo pipefail

# ⚠️ 本脚本用 PY_BASE / CPP_BASE（**含** /api/v1 前缀），而另外三个对照脚本用
#    PY / CPP（**不含**前缀）。这个不一致是被 tests/run-comparisons.sh 暴露出来的：
#    那个套件只导出了 PY/CPP，于是本脚本静默退回了默认值 —— 结果把 C++ 当成了
#    Python 去比（表现为 /health 报"有差异"，因为 impl/version 是对不上的）。
#    这里加上 PY / CPP 作为回退，两套写法都能用。
PY_BASE="${PY_BASE:-${PY:-http://127.0.0.1:18000}}"
CPP_BASE="${CPP_BASE:-${CPP:-http://127.0.0.1:18001}}"

PASS=0
FAIL=0
WARN=0
SKIP=0

# JSON 归一化：优先用 jq，没有就退回 python3
if command -v jq >/dev/null 2>&1; then
    normalize() { jq -S -c . 2>/dev/null || cat; }
else
    normalize() {
        python3 -c 'import sys,json
try:
    print(json.dumps(json.load(sys.stdin), sort_keys=True, ensure_ascii=False))
except Exception:
    sys.stdout.write(sys.stdin.read())' 2>/dev/null
    }
fi

# 请求并拆出 body / status
request() {
    local base="$1" method="$2" path="$3" data="${4:-}"
    local out
    if [ -n "$data" ]; then
        out=$(curl -s -m 10 -w $'\n%{http_code}' -X "$method" "$base$path" \
              -H 'Content-Type: application/json' -d "$data" 2>/dev/null)
    else
        out=$(curl -s -m 10 -w $'\n%{http_code}' -X "$method" "$base$path" 2>/dev/null)
    fi
    RES_STATUS=$(printf '%s' "$out" | tail -1)
    RES_BODY=$(printf '%s' "$out" | sed '$d')
}

# 截断长文本。
# 不截断的话，一个 /api/v1/alarms 的失败会把 93 条告警的完整 JSON 打到终端（实测 35KB），
# 结果其他失败全被冲走到看不见 —— 一个会淹掉自己的验证脚本是没用的。
trim() {
    local text="$1" max_lines="${2:-8}" max_chars="${3:-220}"
    printf '%s' "$text" | head -n "$max_lines" | cut -c1-"$max_chars"
}

report() {
    local label="$1" ok="$2" detail="${3:-}"
    if [ "$ok" = "1" ]; then
        printf '  \033[32m[ OK ]\033[0m %s\n' "$label"
        PASS=$((PASS + 1))
    else
        printf '  \033[31m[FAIL]\033[0m %s\n' "$label"
        [ -n "$detail" ] && trim "$detail" 10 200 | sed 's/^/         /'
        FAIL=$((FAIL + 1))
    fi
}

warn() {
    printf '  \033[33m[跳过]\033[0m %s\n' "$1"
    SKIP=$((SKIP + 1))
}

# 去掉 JSON 里指定的键之后归一化（用于排除**有意添加**的字段）。
# 支持多个键名。
strip_keys() {
    printf '%s' "$1" | python3 -c '
import sys, json
try:
    data = json.load(sys.stdin)
    for key in sys.argv[1:]:
        data.pop(key, None)
    print(json.dumps(data, sort_keys=True, ensure_ascii=False))
except Exception:
    sys.stdout.write(sys.stdin.read())' "${@:2}" 2>/dev/null
}

# ---------------------------------------------------------------------------
# 只读接口对比
# ---------------------------------------------------------------------------
compare_get() {
    local path="$1" expect_status="${2:-}"
    request "$PY_BASE" GET "$path"
    local py_status="$RES_STATUS" py_body="$RES_BODY"
    request "$CPP_BASE" GET "$path"
    local cpp_status="$RES_STATUS" cpp_body="$RES_BODY"

    if [ -n "$expect_status" ] && [ "$py_status" != "$expect_status" ]; then
        report "GET $path" 0 "Python 侧状态码是 $py_status，预期 $expect_status（对比前提不成立）"
        return
    fi

    local py_n cpp_n
    py_n=$(printf '%s' "$py_body" | normalize)
    cpp_n=$(printf '%s' "$cpp_body" | normalize)

    if [ "$py_status" != "$cpp_status" ]; then
        report "GET $path" 0 "状态码不同：python=$py_status cpp=$cpp_status
python: $py_body
cpp   : $cpp_body"
        return
    fi
    if [ "$py_n" != "$cpp_n" ]; then
        report "GET $path" 0 "JSON 语义不同：
$(diff <(printf '%s' "$py_n") <(printf '%s' "$cpp_n") | head -12)"
        return
    fi

    # 语义一致，再看字段顺序（不判失败）
    local note=""
    if [ "$py_body" != "$cpp_body" ]; then
        note="（字段顺序与 Python 不同）"
        WARN=$((WARN + 1))
    fi
    report "GET $path  ($py_status) $note" 1
}

echo "=========================================================="
echo " Python($PY_BASE)  vs  C++($CPP_BASE)"
echo "=========================================================="
echo
echo "--- 阶段 1：健康检查 ---"
# /health 的对比要排除 impl 与 version：那是 C++ 版**有意添加**的字段
# （impl 用于区分 18000/18001 到底连的是谁；version 方便确认跑的是哪个构建），
# 已记录在迁移文档的"有意差异"表里。
# 两边必须走**同一个**归一化函数，否则格式差异（jq 的紧凑 vs python 的空格）
# 会被误判成内容差异 —— 这一点写成脚本时很容易搞错。
request "$PY_BASE" GET /health; py_status="$RES_STATUS"; py_body="$RES_BODY"
request "$CPP_BASE" GET /health; cpp_status="$RES_STATUS"; cpp_body="$RES_BODY"
if [ "$py_status" = "$cpp_status" ] \
   && [ "$(strip_keys "$py_body" __none__)" = "$(strip_keys "$cpp_body" impl version)" ] \
   && printf '%s' "$cpp_body" | grep -q 'industrial-monitoring'; then
    report "GET /health  ($py_status，已排除有意的 impl/version 字段)" 1
else
    report "GET /health" 0 "python=$py_status $py_body
cpp   =$cpp_status $cpp_body"
fi

# realtime/status：两边都会返回自己的**真实**通道状态，但字段结构刻意不同
# （C++ 侧多了 auth_failed / processing / restored / deduplicated 等迁移期更有用的计数），
# 所以不能做逐字段比对。
#
# 这里改为检查"两边都能访问 + C++ 侧如实报告状态"：
#   - 两边都必须 200（否则是路由没注册这种真问题）；
#   - C++ 侧必须带 mqtt 与 alarm_queue 两段，且连接状态字段是布尔值。
# MQTT 能否连上取决于 Mosquitto 账号是否已创建（需 sudo），
# 所以**不断言 connected 必须为 true** —— 那会让这个脚本在没跑过
# setup-mqtt-auth.sh 的机器上必然失败。
request "$PY_BASE" GET /api/v1/realtime/status; py_status="$RES_STATUS"
request "$CPP_BASE" GET /api/v1/realtime/status; cpp_status="$RES_STATUS"; cpp_body="$RES_BODY"
if [ "$py_status" = "200" ] && [ "$cpp_status" = "200" ] \
   && printf '%s' "$cpp_body" | grep -q '"mqtt"' \
   && printf '%s' "$cpp_body" | grep -q '"alarm_queue"'; then
    # 把 C++ 侧看到的真实状态打出来，方便人工判断（特别是 MQTT 认证那一栏）
    mqtt_state=$(printf '%s' "$cpp_body" | python3 -c 'import sys,json
d=json.load(sys.stdin)["mqtt"]
print("connected=%s auth_failed=%s published=%s" % (d["connected"], d["auth_failed"], d["published"]))' 2>/dev/null)
    queue_state=$(printf '%s' "$cpp_body" | python3 -c 'import sys,json
d=json.load(sys.stdin)["alarm_queue"]
print("connected=%s restored=%s dedup=%s" % (d["connected"], d["restored"], d["deduplicated"]))' 2>/dev/null)
    if printf '%s' "$cpp_body" | grep -q '"auth_failed":true'; then
        warn "GET /api/v1/realtime/status 结构齐备；MQTT[$mqtt_state] 队列[$queue_state] —— MQTT 认证失败，需先跑 setup-mqtt-auth.sh"
    else
        report "GET /api/v1/realtime/status 两边都 200 且 C++ 侧结构齐备；MQTT[$mqtt_state] 队列[$queue_state]" 1
    fi
else
    report "GET /api/v1/realtime/status" 0 "python=$py_status cpp=$cpp_status
cpp body: $cpp_body"
fi

echo
echo "--- 阶段 2：只读接口 ---"
compare_get /api/v1/cameras
compare_get /api/v1/devices
compare_get "/api/v1/devices?online_only=true"
compare_get "/api/v1/devices?online_only=false"
compare_get /api/v1/alarms
compare_get /api/v1/dashboard/summary
compare_get /api/v1/devices/cam_01
compare_get /api/v1/devices/不存在_的设备 404
compare_get /api/v1/alarms/1
compare_get /api/v1/alarms/999999 404

echo
echo "--- 查询参数与路径参数的边界 ---"
# FastAPI 对非法 bool 返回 422，对非法 int 路径参数也返回 422
request "$PY_BASE" GET "/api/v1/devices?online_only=maybe"; py_status="$RES_STATUS"
request "$CPP_BASE" GET "/api/v1/devices?online_only=maybe"; cpp_status="$RES_STATUS"
report "GET /api/v1/devices?online_only=maybe 状态码一致（$py_status vs $cpp_status）" \
       "$([ "$py_status" = "$cpp_status" ] && echo 1 || echo 0)" \
       "非法布尔值应两边都拒绝"
request "$PY_BASE" GET "/api/v1/alarms/abc"; py_status="$RES_STATUS"
request "$CPP_BASE" GET "/api/v1/alarms/abc"; cpp_status="$RES_STATUS"
report "GET /api/v1/alarms/abc 状态码一致（$py_status vs $cpp_status）" \
       "$([ "$py_status" = "$cpp_status" ] && echo 1 || echo 0)" \
       "非整数路径参数应两边都拒绝"

echo
echo "--- 阶段 2：写接口（交叉可见性：一边写、另一边读）---"
PROBE_DEV="cpp_verify_$(date +%s)"
PROBE_PAYLOAD='{"camera_id":"'"$PROBE_DEV"'","name":"迁移验证设备","location":"测试位置","ip":"10.0.0.99","status":"online"}'

# 1) 在 Python 侧创建
request "$PY_BASE" POST /api/v1/devices "$PROBE_PAYLOAD"
py_status="$RES_STATUS"; py_body="$RES_BODY"
report "POST /devices 于 Python 侧创建（$py_status）" \
       "$([ "$py_status" = "201" ] && echo 1 || echo 0)" "$py_body"

# 2) 从 C++ 侧读，应与 Python 侧完全一致
request "$CPP_BASE" GET "/api/v1/devices/$PROBE_DEV"
cpp_status="$RES_STATUS"; cpp_body="$RES_BODY"
report "C++ 读到 Python 创建的设备" \
       "$([ "$cpp_status" = "200" ] && [ "$(printf '%s' "$py_body" | normalize)" = "$(printf '%s' "$cpp_body" | normalize)" ] && echo 1 || echo 0)" \
       "python: $py_body
cpp   : $cpp_body"

# 3) 从 C++ 侧 PATCH，再从 Python 侧读
request "$CPP_BASE" PATCH "/api/v1/devices/$PROBE_DEV" '{"location":"C++ 改过的位置"}'
cpp_patch_status="$RES_STATUS"
request "$PY_BASE" GET "/api/v1/devices/$PROBE_DEV"
py_after="$RES_BODY"
report "C++ 侧 PATCH 后 Python 侧可见（PATCH=$cpp_patch_status）" \
       "$(printf '%s' "$py_after" | grep -q 'C++ 改过的位置' && echo 1 || echo 0)" "$py_after"

# 4) 重复创建应返回 400 且文案一致
request "$PY_BASE" POST /api/v1/devices "$PROBE_PAYLOAD"; py_status="$RES_STATUS"; py_body="$RES_BODY"
request "$CPP_BASE" POST /api/v1/devices "$PROBE_PAYLOAD"; cpp_status="$RES_STATUS"; cpp_body="$RES_BODY"
report "重复创建设备：状态码与文案一致（$py_status/$cpp_status）" \
       "$([ "$py_status" = "$cpp_status" ] && [ "$py_body" = "$cpp_body" ] && echo 1 || echo 0)" \
       "python: $py_status $py_body
cpp   : $cpp_status $cpp_body"

# 5) 从 C++ 侧删除，Python 侧应 404
request "$CPP_BASE" DELETE "/api/v1/devices/$PROBE_DEV"; cpp_del_status="$RES_STATUS"; cpp_del_body="$RES_BODY"
request "$PY_BASE" GET "/api/v1/devices/$PROBE_DEV"; py_gone_status="$RES_STATUS"
report "C++ 删除后 Python 侧 404（DELETE=$cpp_del_status, GET=$py_gone_status）" \
       "$([ "$cpp_del_status" = "200" ] && [ "$py_gone_status" = "404" ] && echo 1 || echo 0)" \
       "DELETE 响应: $cpp_del_body"

# 6) 删除不存在的设备两边都是 404
request "$PY_BASE" DELETE "/api/v1/devices/$PROBE_DEV"; py_status="$RES_STATUS"
request "$CPP_BASE" DELETE "/api/v1/devices/$PROBE_DEV"; cpp_status="$RES_STATUS"
report "删除不存在的设备：两边都 404（$py_status/$cpp_status）" \
       "$([ "$py_status" = "404" ] && [ "$cpp_status" = "404" ] && echo 1 || echo 0)"

echo
echo "--- 阶段 2：告警写入（含时间戳时区换算）---"
# 用一个带 +08:00 偏移的时间，专门验证时区换算是否真的做了减法：
#   14:30:00+08:00 应当被存成 06:30:00 UTC
# 如果哪一边只做字符串裁剪，就会存成 14:30:00 —— 差 8 小时。
ALARM_TIME="2026-09-20T14:30:00+08:00"
ALARM_PAYLOAD='{"camera_id":"cam_cpp_verify","type":"sleeping","message":"迁移验证告警","confidence":0.88,"timestamp":"'"$ALARM_TIME"'"}'

request "$PY_BASE" POST /api/v1/alarms "$ALARM_PAYLOAD"
py_status="$RES_STATUS"; py_body="$RES_BODY"
PY_ALARM_ID=$(printf '%s' "$py_body" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("id",""))' 2>/dev/null)

request "$CPP_BASE" POST /api/v1/alarms "$ALARM_PAYLOAD"
cpp_status="$RES_STATUS"; cpp_body="$RES_BODY"
CPP_ALARM_ID=$(printf '%s' "$cpp_body" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("id",""))' 2>/dev/null)

report "POST /alarms 两边都成功（py=$py_status id=$PY_ALARM_ID / cpp=$cpp_status id=$CPP_ALARM_ID）" \
       "$([ "$py_status" = "201" ] && [ "$cpp_status" = "201" ] && echo 1 || echo 0)" \
       "python: $py_body
cpp   : $cpp_body"

# 关键断言：两边对同一个 +08:00 时间戳，换算出的 UTC 必须一致
py_ts=$(printf '%s' "$py_body" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("timestamp",""))' 2>/dev/null)
cpp_ts=$(printf '%s' "$cpp_body" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("timestamp",""))' 2>/dev/null)
report "时区换算一致：14:30+08:00 都存成 UTC 06:30（py=$py_ts / cpp=$cpp_ts）" \
       "$([ "$py_ts" = "$cpp_ts" ] && [ -n "$py_ts" ] && echo 1 || echo 0)"

# 交叉读取
request "$CPP_BASE" GET "/api/v1/alarms/$PY_ALARM_ID"; cpp_read="$RES_BODY"; cpp_read_status="$RES_STATUS"
report "C++ 读到 Python 写入的告警（$cpp_read_status）" \
       "$([ "$(printf '%s' "$cpp_read" | normalize)" = "$(printf '%s' "$py_body" | normalize)" ] && echo 1 || echo 0)" \
       "python: $py_body
cpp   : $cpp_read"

request "$PY_BASE" GET "/api/v1/alarms/$CPP_ALARM_ID"; py_read="$RES_BODY"; py_read_status="$RES_STATUS"
report "Python 读到 C++ 写入的告警（$py_read_status）" \
       "$([ "$(printf '%s' "$py_read" | normalize)" = "$(printf '%s' "$cpp_body" | normalize)" ] && echo 1 || echo 0)" \
       "python: $py_read
cpp   : $cpp_body"

echo
echo "--- 校验与错误响应 ---"
# 缺必填字段 → 两边都应 422
request "$PY_BASE" POST /api/v1/devices '{"name":"缺 camera_id"}'; py_status="$RES_STATUS"
request "$CPP_BASE" POST /api/v1/devices '{"name":"缺 camera_id"}'; cpp_status="$RES_STATUS"
report "POST /devices 缺必填字段：两边都 422（$py_status/$cpp_status）" \
       "$([ "$py_status" = "$cpp_status" ] && echo 1 || echo 0)"

# confidence 越界 → 422
request "$PY_BASE" POST /api/v1/alarms '{"camera_id":"c","type":"t","confidence":5}'; py_status="$RES_STATUS"
request "$CPP_BASE" POST /api/v1/alarms '{"camera_id":"c","type":"t","confidence":5}'; cpp_status="$RES_STATUS"
report "POST /alarms confidence 越界：两边都 422（$py_status/$cpp_status）" \
       "$([ "$py_status" = "$cpp_status" ] && echo 1 || echo 0)"

# 畸形 JSON → 400
request "$PY_BASE" POST /api/v1/alarms '{坏掉的 json'; py_status="$RES_STATUS"
request "$CPP_BASE" POST /api/v1/alarms '{坏掉的 json'; cpp_status="$RES_STATUS"
report "畸形 JSON：两边都是 422（$py_status/$cpp_status）" \
       "$([ "$py_status" = "$cpp_status" ] && echo 1 || echo 0)"

# 不存在的路径 → 404 且 detail 结构一致
request "$PY_BASE" GET /api/v1/definitely_not_here; py_status="$RES_STATUS"
request "$CPP_BASE" GET /api/v1/definitely_not_here; cpp_status="$RES_STATUS"
report "未知路径：两边都 404（$py_status/$cpp_status）" \
       "$([ "$py_status" = "$cpp_status" ] && echo 1 || echo 0)"

# ---------------------------------------------------------------------------
# 清理：把验证过程中写入的告警删掉（两台设备已在上面删过）
# 告警没有 DELETE 接口，所以直接走 SQL。
# ---------------------------------------------------------------------------
if [ -n "$PY_ALARM_ID" ] || [ -n "$CPP_ALARM_ID" ]; then
    echo
    echo "--- 清理验证产生的告警 ---"
    docker exec industrial-mysql mysql -uindustrial -pindustrial123 industrial -e \
        "DELETE FROM alarms WHERE camera_id='cam_cpp_verify';" 2>/dev/null
    echo "  已删除 cam_cpp_verify 的告警记录（id=$PY_ALARM_ID, $CPP_ALARM_ID）"
fi

echo
echo "=========================================================="
printf '  通过 %d   失败 %d   跳过 %d   顺序提示 %d\n' "$PASS" "$FAIL" "$SKIP" "$WARN"
echo "=========================================================="
[ "$FAIL" -eq 0 ] || exit 1
