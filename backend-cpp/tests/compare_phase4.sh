#!/bin/bash
# ============================================================================
# 第 4 阶段对照：C++ 后端 vs Python 后端
#
# 用法：backend-cpp/tests/compare_phase4.sh
#
# 两个后端同时运行（Python 18000 / C++ 18001），逐个接口对比。
#
# ⚠️ 与第 2/3 阶段对照脚本的区别：
#     检测框与指标存在**进程内存**里，不是数据库。所以不能"用 A 写、向 B 读"，
#     必须**两边各写一次、各读一次**，再比较读出来的结果。
#     数据库类的接口（截图）才是"A 写 B 读"的交叉可见性检查。
# ============================================================================

set -uo pipefail

PY="${PY:-http://127.0.0.1:18000}"
CPP="${CPP:-http://127.0.0.1:18001}"
FIXTURES="${FIXTURES:-/tmp/imgfix}"

PASS=0
FAIL=0
WARN=0

ok()   { PASS=$((PASS + 1)); printf "  [ OK ] %s\n" "$1"; }
bad()  { FAIL=$((FAIL + 1)); printf "  [FAIL] %s\n" "$1"; }
warn() { WARN=$((WARN + 1)); printf "  [注意] %s\n" "$1"; }

# 比较两个 JSON 的"键集合 + 每个键的类型"，忽略具体值。
# 为什么要比类型：迁移最容易出的不是值错，而是
#   1 -> "1"（数值变字符串）、null -> ""（空值语义变了）这类问题，
# 它们在前端表现为"数字用不了"或"空串走了不该走的分支"，
# 比单纯的数值不同更难查。
shape_of() {
    python3 -c '
import json, sys

def shape(value):
    if value is None: return "null"
    if isinstance(value, bool): return "bool"
    if isinstance(value, int): return "int"
    if isinstance(value, float): return "float"
    if isinstance(value, str): return "str"
    if isinstance(value, list):
        return "[" + (shape(value[0]) if value else "") + "]"
    if isinstance(value, dict):
        return "{" + ",".join(k + ":" + shape(v) for k, v in value.items()) + "}"
    return type(value).__name__

try:
    print(shape(json.load(sys.stdin)))
except Exception as error:
    print("PARSE_ERROR: " + str(error))
'
}

compare_shape() {
    local label="$1" url="$2"
    local py_shape cpp_shape
    py_shape="$(curl -s -m 5 "${PY}${url}" | shape_of)"
    cpp_shape="$(curl -s -m 5 "${CPP}${url}" | shape_of)"
    if [ "$py_shape" = "$cpp_shape" ]; then
        ok "${label} 结构与类型一致"
    else
        bad "${label} 结构不一致"
        printf "         Python: %s\n" "$py_shape"
        printf "         C++   : %s\n" "$cpp_shape"
    fi
}

compare_body() {
    local label="$1" url="$2"
    local py_body cpp_body
    py_body="$(curl -s -m 5 "${PY}${url}")"
    cpp_body="$(curl -s -m 5 "${CPP}${url}")"
    if [ "$py_body" = "$cpp_body" ]; then
        ok "${label} 响应体完全一致"
    else
        bad "${label} 响应体不同"
        printf "         Python: %s\n" "${py_body:0:220}"
        printf "         C++   : %s\n" "${cpp_body:0:220}"
    fi
}

# 去掉"随请求时刻变化"的字段后再比较。
#
# 为什么需要：`age_seconds`（距上次写入的秒数）取决于**请求发出的那一刻**。
# 脚本是顺序地给两个后端发请求，两者相隔几十毫秒，这个字段必然不同 ——
# 它是两个进程时钟/时刻的差异，不是实现的差异。
# 把它排除掉，其余字段**严格逐字节相等**才有证明力；
# 而它的存在性、类型与合理范围由下面单独断言，不会被漏掉。
strip_volatile() {
    python3 -c '
import json, sys
VOLATILE = {"age_seconds"}

def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value

print(json.dumps(clean(json.load(sys.stdin)), ensure_ascii=False))
'
}

compare_body_stable() {
    local label="$1" url="$2"
    local py_body cpp_body
    py_body="$(curl -s -m 5 "${PY}${url}" | strip_volatile)"
    cpp_body="$(curl -s -m 5 "${CPP}${url}" | strip_volatile)"
    if [ "$py_body" = "$cpp_body" ]; then
        ok "${label} 响应体一致（已排除 age_seconds）"
    else
        bad "${label} 响应体不同（已排除 age_seconds）"
        printf "         Python: %s\n" "${py_body:0:240}"
        printf "         C++   : %s\n" "${cpp_body:0:240}"
    fi
}

# 断言 age_seconds 存在、是数值、且在一个合理范围内。
# 这个检查不能省：如果实现里 age_seconds 变成了 null 或字符串，
# compare_body_stable 仍然会"通过"（因为比之前就被剥掉了），
# 前端的"框过期就清空"逻辑就静默失效了。
check_age_seconds() {
    local label="$1" url="$2" base
    local bad_found=0
    for base in "$PY" "$CPP"; do
        local value
        value="$(curl -s -m 5 "${base}${url}" | python3 -c '
import json, sys
try:
    value = json.load(sys.stdin).get("age_seconds", "__MISSING__")
except Exception:
    print("__PARSE_ERROR__"); raise SystemExit
if value == "__MISSING__":
    print("__MISSING__")
elif not isinstance(value, (int, float)) or isinstance(value, bool):
    print("__WRONG_TYPE__:" + type(value).__name__)
elif value < 0 or value > 86400:
    print("__OUT_OF_RANGE__:" + repr(value))
else:
    print("ok")
' 2>/dev/null)"
        if [ "$value" != "ok" ]; then
            bad "${label} 的 age_seconds 异常（${base}: ${value}）"
            bad_found=1
        fi
    done
    [ "$bad_found" -eq 0 ] && ok "${label} 的 age_seconds 存在且为非负数值"
}

compare_status() {
    local label="$1" url="$2"
    local py_code cpp_code
    py_code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 "${PY}${url}")"
    cpp_code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 "${CPP}${url}")"
    if [ "$py_code" = "$cpp_code" ]; then
        ok "${label} 状态码一致（${py_code}）"
    else
        bad "${label} 状态码不同（Python ${py_code} / C++ ${cpp_code}）"
    fi
}

post_both() {
    local path="$1" body="$2"
    curl -s -o /dev/null -m 5 -X POST "${PY}${path}" -H 'Content-Type: application/json' -d "$body"
    curl -s -o /dev/null -m 5 -X POST "${CPP}${path}" -H 'Content-Type: application/json' -d "$body"
}


# ---------------------------------------------------------------------------
# 图片测试夹具。放在 /tmp 下（不把二进制提交进仓库），但 /tmp 会被系统清理，
# 所以**按需自动生成**，而不是让测试静默跳过。
#
# 为什么不能容忍"静默跳过"：跳过时脚本仍然打印"失败 0"，看起来是绿的，
# 但实际少跑了几十项断言 —— 这正是最容易让人误判"改完还是好的"的情形。
# 所以只要能自动补上就必须补上。
# ---------------------------------------------------------------------------
ensure_fixtures() {
    local dir="${FIXTURES:-/tmp/imgfix}"
    if [ -f "${dir}/t.jpg" ] && [ -f "${dir}/t.png" ] && \
       [ -f "${dir}/t.bmp" ] && [ -f "${dir}/t.webp" ]; then
        return 0
    fi
    echo "（夹具缺失，自动生成到 ${dir}）"
    local script
    script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/make_fixtures.sh"
    if [ -x "${script}" ]; then
        bash "${script}" "${dir}" > /dev/null 2>&1 || true
    fi
    [ -f "${dir}/t.jpg" ]
}

ensure_fixtures

echo "=============================================="
echo " Python ${PY}   vs   C++ ${CPP}"
echo "=============================================="

# ---------------------------------------------------------------------------
echo
echo "== 0) 两个后端都在跑吗 =="
for pair in "Python:${PY}" "C++:${CPP}"; do
    name="${pair%%:*}"
    base="${pair#*:}"
    if curl -sf -m 3 "${base}/health" >/dev/null 2>&1; then
        ok "${name} 后端可访问"
    else
        bad "${name} 后端不可访问（${base}）—— 后续对比无意义"
        exit 1
    fi
done

# ---------------------------------------------------------------------------
echo
echo "== 1) 检测框：写入 → 读取 =="
DET_BODY='{"frame_width":1920,"frame_height":1080,"alarm":true,"alarm_type":"sleeping",
 "detections":[{"label":"person","confidence":0.91,"bbox":[0.1,0.2,0.3,0.4],"posture":"lying"},
               {"confidence":0.5,"bbox":[0,0,1,1]}],
 "sleeping_progress":{"posture_seconds":12.5,"still_seconds":9.0,"motion":0.03,
                      "required_posture_seconds":10.0,"required_still_seconds":8.0}}'
post_both "/api/v1/detections/cam_cmp" "$DET_BODY"
compare_body_stable "GET /detections/cam_cmp" "/api/v1/detections/cam_cmp"
compare_shape      "GET /detections/cam_cmp" "/api/v1/detections/cam_cmp"
check_age_seconds  "GET /detections/cam_cmp" "/api/v1/detections/cam_cmp"

echo
echo "   -- 默认值填充（空 body）--"
post_both "/api/v1/detections/cam_default" '{}'
compare_body_stable "GET 空 body 的默认值" "/api/v1/detections/cam_default"

echo
echo "   -- 字段顺序 --"
PY_ORDER="$(curl -s -m 5 "${PY}/api/v1/detections/cam_cmp" | python3 -c 'import sys,json;print(list(json.load(sys.stdin).keys()))')"
CPP_ORDER="$(curl -s -m 5 "${CPP}/api/v1/detections/cam_cmp" | python3 -c 'import sys,json;print(list(json.load(sys.stdin).keys()))')"
[ "$PY_ORDER" = "$CPP_ORDER" ] && ok "顶层字段顺序一致" || bad "顶层字段顺序不同
         Python: ${PY_ORDER}
         C++   : ${CPP_ORDER}"

CPP_DET_ORDER="$(curl -s -m 5 "${CPP}/api/v1/detections/cam_cmp" | python3 -c 'import sys,json;print(list(json.load(sys.stdin)["detections"][0].keys()))')"
PY_DET_ORDER="$(curl -s -m 5 "${PY}/api/v1/detections/cam_cmp" | python3 -c 'import sys,json;print(list(json.load(sys.stdin)["detections"][0].keys()))')"
[ "$PY_DET_ORDER" = "$CPP_DET_ORDER" ] && ok "detection 字段顺序一致" || bad "detection 字段顺序不同
         Python: ${PY_DET_ORDER}
         C++   : ${CPP_DET_ORDER}"

echo
echo "   -- GET /detections 全部（结构）--"
# ⚠️ 不能直接 compare_shape 整个数组：shape_of 只看**第一个元素**的结构，
#    而两边 store 里的摄像头集合可能不同 —— AI 服务在跑的时候只往现役后端
#    （18000）推检测，另一边的 store 是空的或顺序不同，于是会假失败。
#    改为：各自从数组里挑出"我们刚写入的 cam_cmp"那一条再比结构，结果确定。
for pair in "Python:${PY}" "C++:${CPP}"; do
    name="${pair%%:*}"
    base="${pair#*:}"
    shape="$(curl -s -m 5 "${base}/api/v1/detections" | python3 -c '
import sys, json
SHAPE_KEYS = ["camera_id", "frame_width", "frame_height", "alarm", "alarm_type",
              "detections", "sleeping_progress", "age_seconds", "stale"]
try:
    data = json.load(sys.stdin)
except Exception:
    print("PARSE_ERROR"); raise SystemExit
hit = next((x for x in data if x.get("camera_id") == "cam_cmp"), None)
if hit is None:
    print("MISSING_CAM_CMP")
else:
    print(",".join(k for k in SHAPE_KEYS if k in hit) +
          "|det=" + ",".join(sorted(hit["detections"][0].keys())) if hit["detections"] else
          ",".join(k for k in SHAPE_KEYS if k in hit) + "|det=")
' 2>/dev/null)"
    echo "     ${name}: ${shape}"
    if [ "${name}" = "Python" ]; then py_det_shape="${shape}"; else cpp_det_shape="${shape}"; fi
done
if [ "${py_det_shape}" = "${cpp_det_shape}" ] && [ -n "${py_det_shape}" ]; then
    ok "GET /detections 的 cam_cmp 条目结构一致"
else
    bad "GET /detections 的 cam_cmp 条目结构不同（Python='${py_det_shape}' C++='${cpp_det_shape}'）"
fi

echo
echo "   -- 插入顺序语义（在**每个后端上独立**验证，不跨进程比较）--"
# 为什么要改成"各验各的"：
#   两个后端是长驻进程，内存 store 里会留着上一次运行、手工 curl、
#   甚至别的测试脚本（compare_validation_matrix.sh 会 POST /detections/mx）
#   留下的摄像头。两边的**历史不同**，所以"同一批 key 的相对顺序"天然可能不同 ——
#   拿它当断言只会得到假失败（实际踩过）。
#
# 真正要验的语义是这两条，而且它们在每个进程内自己就能验完：
#   1. 先写入的排在前面
#   2. 覆盖写入**不改变**已有条目的位置
# 所以这里对每个后端单独检查本次新建的两个摄像头。
post_both "/api/v1/detections/cam_cmp" "$DET_BODY"      # 先写 cam_cmp
post_both "/api/v1/detections/cam_default" '{}'          # 再写 cam_default
post_both "/api/v1/detections/cam_cmp" "$DET_BODY"       # 再覆盖一次 cam_cmp

for pair in "Python:${PY}" "C++:${CPP}"; do
    name="${pair%%:*}"
    base="${pair#*:}"
    order="$(curl -s -m 5 "${base}/api/v1/detections" | python3 -c '
import sys, json
print(",".join(x["camera_id"] for x in json.load(sys.stdin)))' 2>/dev/null)"
    # 本次新建的两个摄像头之间的相对顺序必须是 cam_cmp 在前（先写的）
    relative="$(printf '%s' "${order}" | python3 -c '
import sys
order = [x for x in sys.stdin.read().strip().split(",") if x in ("cam_cmp", "cam_default")]
print(",".join(order))')"
    if [ "${relative}" = "cam_cmp,cam_default" ]; then
        ok "${name} 插入顺序正确（cam_cmp 在 cam_default 之前，且覆盖写入未改变位置）"
    else
        bad "${name} 插入顺序不对：本次新建的两个摄像头顺序为 '${relative}'（期望 cam_cmp,cam_default）"
        printf "         完整顺序: %s\n" "${order}"
    fi
done

echo
echo "   -- 404 与校验错误 --"
compare_body "GET 不存在的摄像头" "/api/v1/detections/never_written"
compare_status "GET 不存在的摄像头" "/api/v1/detections/never_written"
for bad_body in \
    '{"detections":[{"bbox":[0.1,0.2,0.3]}]}' \
    '{"frame_width":-1}' \
    '{"detections":[{"bbox":[0.1,0.2,0.3,0.4],"confidence":1.5}]}' \
    '{"detections":[{"confidence":0.5}]}' ; do
    py_code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 -X POST "${PY}/api/v1/detections/cam_cmp" -H 'Content-Type: application/json' -d "$bad_body")"
    cpp_code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 -X POST "${CPP}/api/v1/detections/cam_cmp" -H 'Content-Type: application/json' -d "$bad_body")"
    if [ "$py_code" = "$cpp_code" ]; then
        ok "POST 非法检测帧返回 ${py_code}: ${bad_body:0:52}"
    else
        bad "POST 非法检测帧状态码不同（Python ${py_code} / C++ ${cpp_code}）: ${bad_body:0:52}"
    fi
    # 错误体形状（detail 是数组还是字符串）
    py_kind="$(curl -s -m 5 -X POST "${PY}/api/v1/detections/cam_cmp" -H 'Content-Type: application/json' -d "$bad_body" | python3 -c 'import sys,json;print(type(json.load(sys.stdin).get("detail")).__name__)' 2>/dev/null)"
    cpp_kind="$(curl -s -m 5 -X POST "${CPP}/api/v1/detections/cam_cmp" -H 'Content-Type: application/json' -d "$bad_body" | python3 -c 'import sys,json;print(type(json.load(sys.stdin).get("detail")).__name__)' 2>/dev/null)"
    [ "$py_kind" = "$cpp_kind" ] && ok "   detail 类型一致（${py_kind}）" || bad "   detail 类型不同（Python ${py_kind} / C++ ${cpp_kind}）"
done

# ---------------------------------------------------------------------------
echo
echo "== 2) 指标：写入 → 读取 =="
MET_BODY='{"uptime_seconds":123.4,"weights":"yolov8n-pose.onnx","device":"0",
 "cameras":{"cam_cmp":{"infer":{"total_ms":41.2,"ready_ms":null},
                       "push":{"ready_ms":310.5,"ready_history":[300.0,310.5]}}},
 "extra_field":"AI 服务新加的指标"}'
post_both "/api/v1/metrics" "$MET_BODY"
compare_body  "GET /metrics" "/api/v1/metrics"
compare_shape "GET /metrics" "/api/v1/metrics"

echo
echo "   -- 字段顺序（声明字段 → 扩展字段 → age_seconds）--"
PY_MORDER="$(curl -s -m 5 "${PY}/api/v1/metrics" | python3 -c 'import sys,json;print(list(json.load(sys.stdin).keys()))')"
CPP_MORDER="$(curl -s -m 5 "${CPP}/api/v1/metrics" | python3 -c 'import sys,json;print(list(json.load(sys.stdin).keys()))')"
[ "$PY_MORDER" = "$CPP_MORDER" ] && ok "字段顺序一致（${PY_MORDER}）" || warn "字段顺序不同（消费方按 key 取值，不影响功能）
         Python: ${PY_MORDER}
         C++   : ${CPP_MORDER}"

echo
echo "   -- 扩展字段没被丢掉（run_experiment.py 依赖这种透传）--"
for url in "${PY}" "${CPP}"; do
    got="$(curl -s -m 5 "${url}/api/v1/metrics" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(d.get("extra_field"), d.get("weights"), d["cameras"]["cam_cmp"]["push"]["ready_ms"])' 2>/dev/null)"
    [ "$got" = "AI 服务新加的指标 yolov8n-pose.onnx 310.5" ] \
        && ok "$(basename "$url") 透传扩展字段与嵌套结构正确" \
        || bad "$(basename "$url") 透传有损: $got"
done

# ---------------------------------------------------------------------------
echo
echo "== 3) 截图：写入 / 列表 / 单条 / 图片 / 删除 =="
if [ ! -f "${FIXTURES}/t.jpg" ]; then
    warn "缺少 ${FIXTURES}/t.jpg，跳过截图对比（先跑 tests/make_fixtures.sh）"
else
    B64="$(base64 -w0 "${FIXTURES}/t.jpg")"
    SNAP_BODY="{\"camera_id\":\"cam_snap\",\"alarm_type\":\"sleeping\",\"message\":\"对照测试\",\"confidence\":0.88,\"image_base64\":\"${B64}\"}"

    py_created="$(curl -s -m 10 -X POST "${PY}/api/v1/snapshots" -H 'Content-Type: application/json' -d "$SNAP_BODY")"
    cpp_created="$(curl -s -m 10 -X POST "${CPP}/api/v1/snapshots" -H 'Content-Type: application/json' -d "$SNAP_BODY")"

    py_shape="$(printf '%s' "$py_created" | shape_of)"
    cpp_shape="$(printf '%s' "$cpp_created" | shape_of)"
    [ "$py_shape" = "$cpp_shape" ] && ok "POST /snapshots 返回结构一致（${py_shape}）" || bad "POST /snapshots 结构不同
         Python: $py_shape -> $py_created
         C++   : $cpp_shape -> $cpp_created"

    py_status="$(curl -s -o /dev/null -w '%{http_code}' -m 10 -X POST "${PY}/api/v1/snapshots" -H 'Content-Type: application/json' -d "$SNAP_BODY")"
    cpp_status="$(curl -s -o /dev/null -w '%{http_code}' -m 10 -X POST "${CPP}/api/v1/snapshots" -H 'Content-Type: application/json' -d "$SNAP_BODY")"
    [ "$py_status" = "$cpp_status" ] && ok "POST /snapshots 状态码一致（${py_status}）" || bad "状态码不同（Python ${py_status} / C++ ${cpp_status}）"

    compare_shape "GET /snapshots 列表" "/api/v1/snapshots?limit=1"
    compare_body  "GET /snapshots?limit=1 顶层键" "/api/v1/snapshots?limit=1"

    echo
    echo "   -- 查询参数边界 --"
    for query in 'limit=0' 'limit=201' 'limit=abc' 'offset=-1'; do
        py_code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 "${PY}/api/v1/snapshots?${query}")"
        cpp_code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 "${CPP}/api/v1/snapshots?${query}")"
        [ "$py_code" = "$cpp_code" ] && ok "?${query} → ${py_code}" || bad "?${query} 状态码不同（Python ${py_code} / C++ ${cpp_code}）"
    done

    echo
    echo "   -- 图片校验错误（detail 应为字符串）--"
    for body in '{"camera_id":"c","alarm_type":"a","image_base64":"bm90IGFuIGltYWdl"}' \
                '{"camera_id":"c","alarm_type":"a","image_base64":""}' \
                '{"camera_id":"","alarm_type":"a","image_base64":"eA=="}'; do
        py_code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 -X POST "${PY}/api/v1/snapshots" -H 'Content-Type: application/json' -d "$body")"
        cpp_code="$(curl -s -o /dev/null -w '%{http_code}' -m 5 -X POST "${CPP}/api/v1/snapshots" -H 'Content-Type: application/json' -d "$body")"
        [ "$py_code" = "$cpp_code" ] && ok "非法截图返回 ${py_code}: ${body:0:56}" || bad "状态码不同（Python ${py_code} / C++ ${cpp_code}）: ${body:0:56}"
        py_kind="$(curl -s -m 5 -X POST "${PY}/api/v1/snapshots" -H 'Content-Type: application/json' -d "$body" | python3 -c 'import sys,json;print(type(json.load(sys.stdin).get("detail")).__name__)' 2>/dev/null)"
        cpp_kind="$(curl -s -m 5 -X POST "${CPP}/api/v1/snapshots" -H 'Content-Type: application/json' -d "$body" | python3 -c 'import sys,json;print(type(json.load(sys.stdin).get("detail")).__name__)' 2>/dev/null)"
        [ "$py_kind" = "$cpp_kind" ] && ok "   detail 类型一致（${py_kind}）" || bad "   detail 类型不同（Python ${py_kind} / C++ ${cpp_kind}）"
    done

    echo
    echo "   -- 跨可见性：Python 写的截图，C++ 能读到（同一个库）--"
    py_id="$(printf '%s' "$py_created" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("id",""))' 2>/dev/null)"
    if [ -n "$py_id" ]; then
        compare_body "GET /snapshots/${py_id}（Python 写入）" "/api/v1/snapshots/${py_id}"
        py_bytes="$(curl -s -m 10 "${PY}/api/v1/snapshots/${py_id}/image" | md5sum | cut -d' ' -f1)"
        cpp_bytes="$(curl -s -m 10 "${CPP}/api/v1/snapshots/${py_id}/image" | md5sum | cut -d' ' -f1)"
        [ "$py_bytes" = "$cpp_bytes" ] && ok "图片字节完全一致（md5 ${py_bytes:0:12}）" || bad "图片字节不同（Python ${py_bytes:0:12} / C++ ${cpp_bytes:0:12}）"

        py_ct="$(curl -s -o /dev/null -w '%{content_type}' -m 10 "${PY}/api/v1/snapshots/${py_id}/image")"
        cpp_ct="$(curl -s -o /dev/null -w '%{content_type}' -m 10 "${CPP}/api/v1/snapshots/${py_id}/image")"
        [ "$py_ct" = "$cpp_ct" ] && ok "Content-Type 一致（${py_ct}）" || bad "Content-Type 不同（Python ${py_ct} / C++ ${cpp_ct}）"

        py_cc="$(curl -s -o /dev/null -D - -m 10 "${PY}/api/v1/snapshots/${py_id}/image" | grep -i '^cache-control' | tr -d '\r' | tr 'A-Z' 'a-z')"
        cpp_cc="$(curl -s -o /dev/null -D - -m 10 "${CPP}/api/v1/snapshots/${py_id}/image" | grep -i '^cache-control' | tr -d '\r' | tr 'A-Z' 'a-z')"
        [ "$py_cc" = "$cpp_cc" ] && ok "Cache-Control 一致（${py_cc}）" || bad "Cache-Control 不同（Python '${py_cc}' / C++ '${cpp_cc}'）"
    else
        warn "没拿到 Python 写入的截图 id，跳过跨可见性检查"
    fi

    echo
    echo "   -- 库里的真实截图（1920x1080 大图）--"
    real_id="$(curl -s -m 5 "${CPP}/api/v1/snapshots?limit=1" | python3 -c '
import sys, json
items = json.load(sys.stdin).get("items") or []
print(items[0]["id"] if items else "")' 2>/dev/null)"
    if [ -n "$real_id" ]; then
        compare_body "GET /snapshots/${real_id}" "/api/v1/snapshots/${real_id}"
        py_md5="$(curl -s -m 20 "${PY}/api/v1/snapshots/${real_id}/image" | md5sum | cut -d' ' -f1)"
        cpp_md5="$(curl -s -m 20 "${CPP}/api/v1/snapshots/${real_id}/image" | md5sum | cut -d' ' -f1)"
        [ "$py_md5" = "$cpp_md5" ] && ok "大图字节一致（md5 ${py_md5:0:12}）" || bad "大图字节不同"
    fi

    echo
    echo "   -- DELETE 幂等与 404 --"
    cpp_new_id="$(printf '%s' "$cpp_created" | python3 -c 'import sys,json;print(json.load(sys.stdin).get("id",""))' 2>/dev/null)"
    if [ -n "$cpp_new_id" ]; then
        first="$(curl -s -o /dev/null -w '%{http_code}' -m 5 -X DELETE "${CPP}/api/v1/snapshots/${cpp_new_id}")"
        second="$(curl -s -o /dev/null -w '%{http_code}' -m 5 -X DELETE "${CPP}/api/v1/snapshots/${cpp_new_id}")"
        py_first="$(curl -s -o /dev/null -w '%{http_code}' -m 5 -X DELETE "${PY}/api/v1/snapshots/${cpp_new_id}")"
        [ "$first" = "200" ] && ok "首次 DELETE 返回 200" || bad "首次 DELETE 返回 ${first}"
        [ "$second" = "404" ] && ok "重复 DELETE 返回 404" || bad "重复 DELETE 返回 ${second}"
        [ "$py_first" = "404" ] && ok "C++ 删除后 Python 也读到 404（同库确认）" || bad "C++ 删除后 Python 返回 ${py_first}"
    fi
fi

# ---------------------------------------------------------------------------
echo
echo "== 4) 清理本次写入的测试数据 =="
# 对照测试会往**真实数据库**里插截图（这是不可避免的：截图接口是个写入接口，
# 不写就没法测）。如果不清理，每跑一次对照就多十几条垃圾记录，
# 用户的截图页会越看越乱。
#
# 清理的匹配条件必须**同时**满足 camera_id 与 message ——
# 只按 camera_id 不够：万一日后真有摄像头被命名成 cam_snap，
# 下一次跑测试就会把人家的真实截图删掉。
#
# ⚠️ 只清 alarm_snapshots，不碰 alarms / devices / annotation_*。
cleanup_test_snapshots() {
    python3 - "${CPP}" <<'PY'
import json, sys, urllib.request

base = sys.argv[1]
TEST_CAMERAS = {"cam_probe", "cam_snap", "cam_cmp", "c"}
TEST_MESSAGES = {"对照测试", "测试"}

try:
    with urllib.request.urlopen(f"{base}/api/v1/snapshots?limit=200", timeout=10) as resp:
        data = json.loads(resp.read())
except Exception as error:
    print(f"  [注意] 无法读取截图列表，跳过清理: {error}")
    raise SystemExit(0)

targets = [item for item in data["items"]
           if item["camera_id"] in TEST_CAMERAS
           and (item["message"] or "") in TEST_MESSAGES]
if not targets:
    print("  [ OK ] 没有需要清理的测试记录")
    raise SystemExit(0)

failed = 0
for item in targets:
    request = urllib.request.Request(f"{base}/api/v1/snapshots/{item['id']}", method="DELETE")
    try:
        with urllib.request.urlopen(request, timeout=5) as resp:
            if resp.status != 200:
                failed += 1
    except Exception:
        failed += 1

with urllib.request.urlopen(f"{base}/api/v1/snapshots?limit=200", timeout=10) as resp:
    after = json.loads(resp.read())
leftover = [item for item in after["items"]
            if item["camera_id"] in TEST_CAMERAS
            and (item["message"] or "") in TEST_MESSAGES]

if failed or leftover:
    print(f"  [FAIL] 清理不完整：失败 {failed} 条、残留 {len(leftover)} 条")
    raise SystemExit(1)
print(f"  [ OK ] 已清理 {len(targets)} 条测试截图，库里剩 {after['total']} 条")
PY
}
if cleanup_test_snapshots; then
    PASS=$((PASS + 1))
else
    FAIL=$((FAIL + 1))
fi

# ---------------------------------------------------------------------------
echo
echo "=============================================="
printf " 通过 %d   失败 %d   注意 %d\n" "$PASS" "$FAIL" "$WARN"
echo "=============================================="
[ "$FAIL" -eq 0 ] && exit 0 || exit 1
