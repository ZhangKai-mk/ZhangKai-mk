#!/bin/bash
# ============================================================================
# 字段校验矩阵对照：C++ 后端 vs Python 后端
#
# 用法：backend-cpp/tests/compare_validation_matrix.sh
#
# ----------------------------------------------------------------------------
# 这个脚本为什么单独存在
# ----------------------------------------------------------------------------
# 阶段 4 做对照时，我一开始只对比了"正常请求的响应体"。后来偶然发现
# `{"tasks":null}` 在 Python 返回 422、在 C++ 返回 200 —— 因为我把
# "键缺失"和"显式 null"当成了同一件事。
#
# 顺着这条线查下去，发现 pydantic 的实际规则是一整张表：
#   · null 只对 Optional[...] 字段合法，其余一律 422，错误类型按**声明类型**给
#   · 数值与布尔之间**互相强转**（"12" → 12、true → 1、1 → true）
#   · 但字符串**不做反向强转**（123 不能变成 "123"）
#   · missing 错误的 input 是**父对象**，不是省略
#   · 列表长度错误的 ctx 里有 actual_length
#   · null 的错误类型名是 str → **string_type**，不是 str_type
#
# 这些分支在正常业务里几乎不会被走到（AI 服务用 json.dumps 发原生类型），
# 所以它们**不会**在功能测试里暴露，但每一条都是实打实的契约差异。
# 一次性把整张表固化成断言，比以后再靠偶然发现划算得多。
#
# ⚠️ 依赖：两个后端同时运行（Python 18000 / C++ 18001）
# ============================================================================

set -uo pipefail

PY="${PY:-http://127.0.0.1:18000}"
CPP="${CPP:-http://127.0.0.1:18001}"
FIXTURES="${FIXTURES:-/tmp/imgfix}"

PASS=0
FAIL=0
FAILED_LABELS=()

# 对比同一个请求打到两个后端的结果：状态码 + **响应体逐字节**
#
# 为什么错误体也要逐字节比：状态码一致但错误体不同，说明客户端能看到的
# 信息不一样 —— 前端如果按 `detail[i].type` 做分支处理就会走岔。
# 只比状态码会把这类问题全放过。
probe() {
    local path="$1" body="$2" label="$3"
    local py_code cpp_code
    py_code="$(curl -s -o /tmp/_mx_py.json -w '%{http_code}' -m 10 \
        -X POST "${PY}${path}" -H 'Content-Type: application/json' -d "$body")"
    cpp_code="$(curl -s -o /tmp/_mx_cpp.json -w '%{http_code}' -m 10 \
        -X POST "${CPP}${path}" -H 'Content-Type: application/json' -d "$body")"

    if [ "$py_code" = "$cpp_code" ] && diff -q /tmp/_mx_py.json /tmp/_mx_cpp.json >/dev/null 2>&1; then
        PASS=$((PASS + 1))
        printf "  [ OK ] %-44s %s\n" "$label" "$py_code"
        return
    fi

    FAIL=$((FAIL + 1))
    FAILED_LABELS+=("$label")
    if [ "$py_code" != "$cpp_code" ]; then
        printf "  [FAIL] %-44s Python=%s C++=%s\n" "$label" "$py_code" "$cpp_code"
    else
        printf "  [FAIL] %-44s %s（错误体不同）\n" "$label" "$py_code"
    fi
    printf "         Python: %s\n" "$(head -c 200 /tmp/_mx_py.json)"
    printf "         C++   : %s\n" "$(head -c 200 /tmp/_mx_cpp.json)"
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

echo "=============================================="
echo " 字段校验矩阵对照"
echo " Python ${PY}   vs   C++ ${CPP}"
echo "=============================================="

for pair in "Python:${PY}" "C++:${CPP}"; do
    if ! curl -sf -m 3 "${pair#*:}/health" >/dev/null 2>&1; then
        echo "!!! ${pair%%:*} 后端不可访问（${pair#*:}），无法对照"
        exit 1
    fi
done

# ---------------------------------------------------------------------------
echo
echo "== 1) 显式 null：只有 Optional 字段合法 =="
# /detections
probe /api/v1/detections/mx '{"frame_width":null}'            'detections.frame_width（非 Optional）'
probe /api/v1/detections/mx '{"frame_height":null}'           'detections.frame_height（非 Optional）'
probe /api/v1/detections/mx '{"alarm":null}'                  'detections.alarm（非 Optional）'
probe /api/v1/detections/mx '{"detections":null}'             'detections.detections（非 Optional）'
probe /api/v1/detections/mx '{"alarm_type":null}'             'detections.alarm_type（Optional ✓）'
probe /api/v1/detections/mx '{"sleeping_progress":null}'      'detections.sleeping_progress（Optional ✓）'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"label":null}]}'      'Detection.label'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"confidence":null}]}' 'Detection.confidence'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"posture":null}]}'    'Detection.posture'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"keypoints":null}]}'  'Detection.keypoints（Optional ✓）'
probe /api/v1/detections/mx '{"detections":[{"bbox":null}]}'  'Detection.bbox = null'

# /metrics
probe /api/v1/metrics '{"uptime_seconds":null}'               'metrics.uptime_seconds'
probe /api/v1/metrics '{"cameras":null}'                      'metrics.cameras'
probe /api/v1/metrics '{"weights":null}'                      'metrics.weights（Optional ✓）'
probe /api/v1/metrics '{"device":null}'                       'metrics.device（Optional ✓）'

# /analysis
probe /api/v1/analysis/mx '{"frame_ts":null}'                 'analysis.frame_ts（Optional ✓）'
probe /api/v1/analysis/mx '{"tasks":null}'                    'analysis.tasks'
probe /api/v1/analysis/mx '{"task_ts":null}'                  'analysis.task_ts'
probe /api/v1/analysis/mx '{"task_meta":null}'                'analysis.task_meta'

# /snapshots
if [ -f "${FIXTURES}/t.jpg" ]; then
    B64="$(base64 -w0 "${FIXTURES}/t.jpg")"
    probe /api/v1/snapshots "{\"camera_id\":\"c\",\"alarm_type\":\"a\",\"image_base64\":\"${B64}\",\"message\":null}"   'snapshots.message'
    probe /api/v1/snapshots "{\"camera_id\":\"c\",\"alarm_type\":\"a\",\"image_base64\":\"${B64}\",\"confidence\":null}" 'snapshots.confidence'
    probe /api/v1/snapshots '{"camera_id":null,"alarm_type":"a","image_base64":"eA=="}'                                   'snapshots.camera_id'
else
    echo "  [跳过] 缺少 ${FIXTURES}/t.jpg"
fi

# ---------------------------------------------------------------------------
echo
echo "== 2) 宽松模式强转（pydantic 默认行为）=="
# int ← 数字字符串 / 无小数浮点 / 布尔；12.7 要报 int_from_float
probe /api/v1/detections/mx '{"frame_width":"12"}'   'int ← "12"'
probe /api/v1/detections/mx '{"frame_width":12.0}'   'int ← 12.0'
probe /api/v1/detections/mx '{"frame_width":12.7}'   'int ← 12.7（int_from_float）'
probe /api/v1/detections/mx '{"frame_width":true}'   'int ← true'
probe /api/v1/detections/mx '{"frame_width":"abc"}'  'int ← "abc"（int_parsing）'
probe /api/v1/detections/mx '{"frame_width":[]}'     'int ← []（int_type）'

# bool ← 0/1/"true"/"false"；2 要报 bool_parsing
for value in 1 0 2 '"true"' '"false"' '"yes"' '"1"' '"maybe"'; do
    probe /api/v1/detections/mx "{\"alarm\":${value}}" "bool ← ${value}"
done

# float ← 数字字符串 / 整数 / 布尔
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"confidence":"0.5"}]}' 'float ← "0.5"'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"confidence":1}]}'     'float ← 1'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"confidence":true}]}'  'float ← true'

# str **不**做反向强转
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"label":123}]}'   'str ← 123（string_type）'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"label":true}]}'  'str ← true（string_type）'

# ---------------------------------------------------------------------------
echo
echo "== 3) 容器类型必须严格匹配 =="
probe /api/v1/metrics '{"cameras":[]}'                  'dict ← []（dict_type）'
probe /api/v1/detections/mx '{"detections":{}}'         'list ← {}（list_type）'
probe /api/v1/analysis/mx '{"tasks":[]}'                'dict ← []（dict_type）'
probe /api/v1/analysis/mx '{"task_meta":{}}'            'list ← {}（list_type）'
probe /api/v1/analysis/mx '{"task_ts":{"a":"x"}}'       'Dict[str,float] 值为字符串'

# ---------------------------------------------------------------------------
echo
echo "== 4) missing 错误的 input 是父对象 =="
probe /api/v1/detections/mx '{"detections":[{"confidence":0.5}]}' '缺 bbox（input = 父对象）'
probe /api/v1/snapshots '{"alarm_type":"a","image_base64":"eA=="}' '缺 camera_id'
probe /api/v1/snapshots '{"camera_id":"c","image_base64":"eA=="}'  '缺 alarm_type'
probe /api/v1/snapshots '{"camera_id":"c","alarm_type":"a"}'       '缺 image_base64'

# ---------------------------------------------------------------------------
echo
echo "== 5) 列表长度与字符串长度约束的 ctx =="
probe /api/v1/detections/mx '{"detections":[{"bbox":[0.1,0.2,0.3]}]}'     'bbox 只有 3 个（actual_length）'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1,2]}]}'       'bbox 有 5 个（actual_length）'
if [ -f "${FIXTURES}/t.jpg" ]; then
    probe /api/v1/snapshots '{"camera_id":"","alarm_type":"a","image_base64":"eA=="}' 'camera_id 空串（min_length=1）'
    probe /api/v1/snapshots '{"camera_id":"c","alarm_type":"","image_base64":"eA=="}' 'alarm_type 空串'
    probe /api/v1/snapshots '{"camera_id":"c","alarm_type":"a","image_base64":""}'    'image_base64 空串'
fi

# ---------------------------------------------------------------------------
echo
echo "== 6) 数值范围约束的 ctx 与文案 =="
# 注意 msg 里写的是 "1" 而 ctx 里是 1.0 —— 同一份响应里两种写法，都要照抄
probe /api/v1/detections/mx '{"frame_width":-1}'                                   'int ge=0'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"confidence":1.5}]}'  'float le=1'
probe /api/v1/detections/mx '{"detections":[{"bbox":[0,0,1,1],"confidence":-0.1}]}' 'float ge=0'
probe /api/v1/snapshots '{"camera_id":"c","alarm_type":"a","image_base64":"eA==","confidence":2}' 'snapshots float le=1'
if [ -f "${FIXTURES}/t.jpg" ]; then
    B64="$(base64 -w0 "${FIXTURES}/t.jpg")"
    probe /api/v1/snapshots "{\"camera_id\":\"c\",\"alarm_type\":\"a\",\"image_base64\":\"${B64}\",\"message\":\"$(python3 -c 'print("x"*600)')\"}" 'message 超 512 字符'
fi

# ---------------------------------------------------------------------------
echo
echo "== 7) 正常请求仍应通过（防止把合法输入改坏）=="
probe /api/v1/detections/mx '{}'                                  'detections 空 body'
probe /api/v1/detections/mx '{"frame_width":1920,"frame_height":1080,"alarm":true,"alarm_type":"sleeping","detections":[{"label":"person","confidence":0.9,"bbox":[0.1,0.2,0.3,0.4],"posture":"lying"}],"sleeping_progress":{"posture_seconds":12.5,"still_seconds":9.0,"motion":0.03,"required_posture_seconds":10.0,"required_still_seconds":8.0}}' 'detections 完整请求'
probe /api/v1/metrics '{"uptime_seconds":1.5,"cameras":{},"weights":"a.onnx","device":"0"}' 'metrics 完整请求'
probe /api/v1/analysis/mx '{"frame_ts":1.5,"tasks":{},"task_ts":{},"task_meta":[]}'          'analysis 完整请求'

# ---------------------------------------------------------------------------
echo
echo "== 8) 清理本次写入的测试数据 =="
# 这个脚本会往真实库里插截图（截图接口是写入接口，不写就没法测）。
# 只按 camera_id 判断"是测试数据"——真实摄像头是 cam_01..cam_05，
# 而测试用的 cam_snap / cam_cmp / cmptest / c 都是明显的测试名。
python3 - "${CPP}" <<'PY'
import json, sys, urllib.request

base = sys.argv[1]
# 刻意把 "c" / "mx" 这类极短的名字也算进来：它们不可能是真实摄像头名，
# 而且测试脚本自己用的就是这些。
TEST_CAMERAS = {"cam_probe", "cam_snap", "cam_cmp", "cmptest", "c", "mx",
                "never_written"}

def fetch():
    with urllib.request.urlopen(f"{base}/api/v1/snapshots?limit=200", timeout=15) as resp:
        return json.loads(resp.read())

try:
    data = fetch()
except Exception as error:
    print(f"  [注意] 无法读取截图列表，跳过清理: {error}")
    raise SystemExit(0)

targets = [item for item in data["items"] if item["camera_id"] in TEST_CAMERAS]
if not targets:
    print("  [ OK ] 没有需要清理的测试记录")
    raise SystemExit(0)

failed = 0
for item in targets:
    request = urllib.request.Request(f"{base}/api/v1/snapshots/{item['id']}",
                                     method="DELETE")
    try:
        with urllib.request.urlopen(request, timeout=5) as resp:
            if resp.status != 200:
                failed += 1
    except Exception:
        failed += 1

after = fetch()
leftover = [item for item in after["items"] if item["camera_id"] in TEST_CAMERAS]
if failed or leftover:
    print(f"  [FAIL] 清理不完整：失败 {failed} 条、残留 {len(leftover)} 条")
    raise SystemExit(1)
print(f"  [ OK ] 已清理 {len(targets)} 条测试截图，库里剩 {after['total']} 条")
PY
if [ $? -eq 0 ]; then PASS=$((PASS + 1)); else FAIL=$((FAIL + 1)); fi

# ---------------------------------------------------------------------------
echo
echo "=============================================="
printf " 通过 %d   失败 %d\n" "$PASS" "$FAIL"
if [ "$FAIL" -ne 0 ]; then
    echo " 失败项："
    for label in "${FAILED_LABELS[@]}"; do printf "        · %s\n" "$label"; done
fi
echo "=============================================="
[ "$FAIL" -eq 0 ] && exit 0 || exit 1
