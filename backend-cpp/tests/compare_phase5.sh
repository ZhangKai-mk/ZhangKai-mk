#!/bin/bash
# ============================================================================
# 第 5 阶段对照：标注 / 导出 / 预标注 / streams
#
# 用法：backend-cpp/tests/compare_phase5.sh
# 需要两个后端同时运行（Python 18000 / C++ 18001）
#
# ⚠️ 这个模块的对照有两个特别注意点：
#
#   1. **"422 还是 dropped"的分界必须单独验**。
#      BoxIn 的字段级错误（label 空/超长、坐标越界或缺失）由 pydantic 拦下 → 整个
#      请求 422；而"类别不在白名单""框太小""关键点个数不对"由 service 层处理
#      → 请求仍然 201，被丢的框记在响应体的 `dropped` 里。
#      分界写错的后果很重：把白名单检查提到 API 层，一次提交里 1 个框写错
#      就会让另外 19 个正确的框全部丢失。
#
#   2. **标注表是共享的**，两个后端读写同一个库。所以写入类的对照必须
#      "各自建自己的帧"再比结构，不能指望两边看到同一批数据。
#      脚本结束时会把本次创建的帧删干净（标注数据是用户手工劳动的成果，
#      测试不能往里留垃圾）。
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

ensure_fixtures() {
    local dir="${FIXTURES}"
    [ -f "${dir}/t.jpg" ] && return 0
    echo "（夹具缺失，自动生成到 ${dir}）"
    local script
    script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/make_fixtures.sh"
    [ -x "${script}" ] && bash "${script}" "${dir}" > /dev/null 2>&1
    [ -f "${dir}/t.jpg" ]
}

ensure_fixtures

python3 - "$PY" "$CPP" "$FIXTURES" <<'PY'
import base64, json, sys, urllib.error, urllib.request

PY_BASE, CPP_BASE, FIXTURES = sys.argv[1], sys.argv[2], sys.argv[3]
PY_API = PY_BASE + "/api/v1"
CPP_API = CPP_BASE + "/api/v1"

PASS = FAIL = WARN = 0
def ok(msg):   global PASS; PASS += 1; print(f"  [ OK ] {msg}")
def bad(msg):  global FAIL; FAIL += 1; print(f"  [FAIL] {msg}")
def warn(msg): global WARN; WARN += 1; print(f"  [注意] {msg}")

def call(base, method, path, body=None, query=""):
    url = base + path + query
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as err:
        return err.code, err.read(), dict(err.headers)

def as_json(raw):
    try:
        return json.loads(raw)
    except Exception:
        return None

def detail_of(raw):
    data = as_json(raw)
    if not isinstance(data, dict) or "detail" not in data:
        return None
    d = data["detail"]
    return d if isinstance(d, str) else [(i.get("type"), i.get("loc")) for i in d]

with open(f"{FIXTURES}/t.jpg", "rb") as fh:
    IMAGE_B64 = base64.b64encode(fh.read()).decode()

print()
print("== 1) 只读接口：classes / schema / stats ==")
for label, path in [("classes", "/annotations/classes"),
                    ("schema", "/annotations/schema"),
                    ("stats", "/annotations/stats")]:
    _, py_raw, _ = call(PY_API, "GET", path)
    _, cpp_raw, _ = call(CPP_API, "GET", path)
    if py_raw == cpp_raw:
        ok(f"{label} 响应体完全一致")
    else:
        bad(f"{label} 响应体不同")
        print(f"         Python: {py_raw[:200]}")
        print(f"         C++   : {cpp_raw[:200]}")

print()
print("== 2) 422 还是 dropped：BoxIn 的校验分界 ==")
# (标签, 请求体补充, 期望)
CASES = [
    ("label 空串",       {"boxes": [{"label": "", "x1": 0, "y1": 0, "x2": .5, "y2": .5}]}),
    ("label 超 64 字符", {"boxes": [{"label": "x" * 65, "x1": 0, "y1": 0, "x2": .5, "y2": .5}]}),
    ("x1 越界",          {"boxes": [{"label": "person", "x1": 1.5, "y1": 0, "x2": .5, "y2": .5}]}),
    ("缺坐标",            {"boxes": [{"label": "person"}]}),
    ("visible 越界",      {"boxes": [{"label": "person", "x1": .1, "y1": .1, "x2": .5, "y2": .5,
                                       "keypoints": [{"x": .1, "y": .1, "visible": 5}]}]}),
    ("label 不在白名单",  {"boxes": [{"label": "unknown_cls", "x1": .1, "y1": .1, "x2": .5, "y2": .5}]}),
    ("框太小",            {"boxes": [{"label": "person", "x1": .1, "y1": .1, "x2": .1001, "y2": .5}]}),
    ("关键点个数不对",    {"boxes": [{"label": "person", "x1": .1, "y1": .1, "x2": .5, "y2": .5,
                                       "keypoints": [{"x": .1, "y": .1}]}]}),
    ("正常单框",          {"boxes": [{"label": "person", "x1": .1, "y1": .1, "x2": .5, "y2": .5}]}),
    ("空框负样本",        {"boxes": []}),
]

created = {"python": [], "cpp": []}
for label, extra in CASES:
    outcome = {}
    for name, api in (("python", PY_API), ("cpp", CPP_API)):
        body = {"camera_id": "cmp_p5", "image_base64": IMAGE_B64}
        body.update(extra)
        code, raw, _ = call(api, "POST", "/annotations/frames", body)
        data = as_json(raw)
        if isinstance(data, dict) and "detail" in data:
            outcome[name] = (code, detail_of(raw))
        else:
            # 201 时记录 dropped，并把建出来的帧登记好待清理
            dropped = (data or {}).get("dropped")
            outcome[name] = (code, ("dropped", dropped))
            if isinstance(data, dict) and data.get("id"):
                created[name].append(data["id"])

    py_code, py_val = outcome["python"]
    cpp_code, cpp_val = outcome["cpp"]
    kind = "422" if py_code == 422 else "201"
    if py_code == cpp_code and py_val == cpp_val:
        ok(f"{kind} {label}: {py_val}")
    else:
        bad(f"{label}: Python={py_code}/{py_val}  C++={cpp_code}/{cpp_val}")

print()
print("== 3) 帧的完整生命周期 ==")
# 两边各建一帧（标注表共享，必须各建各的）
body = {"camera_id": "cmp_p5", "image_base64": IMAGE_B64, "note": "对照测试",
        "boxes": [{"label": "person", "x1": 0.5, "y1": 0.1, "x2": 0.1, "y2": 0.5,
                   "keypoints": [{"x": 0.2, "y": 0.2, "visible": 2},
                                 {"x": 0.3, "y": 0.3}, {"x": 0.4, "y": 0.4, "visible": 1},
                                 {"x": 0.1, "y": 0.1}, {"x": 0.15, "y": 0.15},
                                 {"x": 0.25, "y": 0.25}, {"x": 0.35, "y": 0.35}]}]}

frames = {}
for name, api in (("python", PY_API), ("cpp", CPP_API)):
    code, raw, _ = call(api, "POST", "/annotations/frames", body)
    data = as_json(raw) or {}
    frames[name] = data
    if code == 201:
        created[name].append(data.get("id"))

def strip_volatile(obj):
    """去掉随请求时刻/自增 id 变化的字段后再比较"""
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items()
                if k not in ("id", "created_at", "updated_at")}
    if isinstance(obj, list):
        return [strip_volatile(v) for v in obj]
    return obj

print(f"   -- POST 返回结构 --")
py_shape = strip_volatile(frames["python"])
cpp_shape = strip_volatile(frames["cpp"])
if py_shape == cpp_shape:
    ok("POST /annotations/frames 结构一致（已排除 id/时间戳）")
else:
    bad("POST /annotations/frames 结构不同")
    print(f"         Python: {json.dumps(py_shape, ensure_ascii=False)[:300]}")
    print(f"         C++   : {json.dumps(cpp_shape, ensure_ascii=False)[:300]}")

if py_shape.get("boxes") == cpp_shape.get("boxes"):
    ok("POST 返回的 boxes（含关键点顺序）一致")
else:
    bad("POST 返回的 boxes 不同")
    print(f"         Python: {json.dumps(py_shape.get('boxes'), ensure_ascii=False)}")
    print(f"         C++   : {json.dumps(cpp_shape.get('boxes'), ensure_ascii=False)}")

print("   -- GET 单帧详情 --")
for name, api in (("python", PY_API), ("cpp", CPP_API)):
    fid = frames[name].get("id")
    if not fid:
        continue
    _, raw, _ = call(api, "GET", f"/annotations/frames/{fid}")
    frames[name + "_detail"] = strip_volatile(as_json(raw))
if frames.get("python_detail") == frames.get("cpp_detail"):
    ok("GET 单帧详情结构一致")
else:
    bad("GET 单帧详情不同")
    print(f"         Python: {json.dumps(frames.get('python_detail'), ensure_ascii=False)[:300]}")
    print(f"         C++   : {json.dumps(frames.get('cpp_detail'), ensure_ascii=False)[:300]}")

print("   -- GET 图片（字节级）--")
import hashlib
for name, api in (("python", PY_API), ("cpp", CPP_API)):
    fid = frames[name].get("id")
    code, raw, headers = call(api, "GET", f"/annotations/frames/{fid}/image")
    frames[name + "_img"] = (code, hashlib.md5(raw).hexdigest(),
                             headers.get("Content-Type") or headers.get("content-type"),
                             headers.get("Cache-Control") or headers.get("cache-control"))
py_img, cpp_img = frames["python_img"], frames["cpp_img"]
if py_img[0] == cpp_img[0] and py_img[1] == cpp_img[1]:
    ok(f"图片字节一致（md5 {py_img[1][:12]}）")
else:
    bad(f"图片字节不同：Python={py_img}  C++={cpp_img}")
if py_img[2] == cpp_img[2]:
    ok(f"Content-Type 一致（{py_img[2]}）")
else:
    bad(f"Content-Type 不同：Python={py_img[2]}  C++={cpp_img[2]}")
if py_img[3] == cpp_img[3]:
    ok(f"Cache-Control 一致（{py_img[3]}）")
else:
    bad(f"Cache-Control 不同：Python={py_img[3]}  C++={cpp_img[3]}")

print("   -- PUT 重标注（整帧覆盖）--")
replace = {"boxes": [{"label": "person", "x1": 0.2, "y1": 0.2, "x2": 0.6, "y2": 0.6}],
           "note": "改过的备注"}
for name, api in (("python", PY_API), ("cpp", CPP_API)):
    fid = frames[name].get("id")
    code, raw, _ = call(api, "PUT", f"/annotations/frames/{fid}/boxes", replace)
    frames[name + "_put"] = (code, strip_volatile(as_json(raw)))
if frames.get("python_put") == frames.get("cpp_put"):
    ok("PUT 重标注返回结构一致（box_count 归 1、关键点被清掉）")
else:
    bad("PUT 重标注返回不同")
    print(f"         Python: {json.dumps(frames.get('python_put'), ensure_ascii=False)[:300]}")
    print(f"         C++   : {json.dumps(frames.get('cpp_put'), ensure_ascii=False)[:300]}")

print("   -- 列表与统计（结构一致性）--")
for label, query in [("列表默认", "?limit=3"), ("only_empty", "?limit=3&only_empty=true"),
                     ("only_pose", "?limit=3&only_pose=true"), ("按摄像头", "?limit=3&camera_id=cmp_p5")]:
    shapes = {}
    for name, api in (("python", PY_API), ("cpp", CPP_API)):
        code, raw, _ = call(api, "GET", "/annotations/frames", query=query)
        data = as_json(raw) or {}
        # total 会因为两边各建了一帧而差 1（共享库），只比结构与字段
        items = data.get("items") or []
        shapes[name] = (code, list(data.keys()),
                        list(items[0].keys()) if items else None)
    if shapes["python"] == shapes["cpp"]:
        ok(f"{label} 结构与字段顺序一致")
    else:
        bad(f"{label} 结构不同：Python={shapes['python']}  C++={shapes['cpp']}")

print("   -- 404 与路径参数 --")
for label, path in [("不存在的帧", "/annotations/frames/999999"),
                    ("不存在的帧图片", "/annotations/frames/999999/image")]:
    codes = {}
    for name, api in (("python", PY_API), ("cpp", CPP_API)):
        code, raw, _ = call(api, "GET", path)
        codes[name] = (code, detail_of(raw))
    if codes["python"] == codes["cpp"]:
        ok(f"{label}: {codes['python']}")
    else:
        bad(f"{label}: Python={codes['python']}  C++={codes['cpp']}")

for label, path in [("路径非整数", "/annotations/frames/abc")]:
    codes = {}
    for name, api in (("python", PY_API), ("cpp", CPP_API)):
        code, raw, _ = call(api, "DELETE", path)
        codes[name] = (code, detail_of(raw))
    if codes["python"][0] == codes["cpp"][0]:
        ok(f"{label}: 状态码一致（{codes['python'][0]}）")
    else:
        bad(f"{label}: Python={codes['python']}  C++={codes['cpp']}")

print()
print("== 4) 导出（目录穿越防护 + data.yaml）==")
EXPORT = {"task": "pose", "val_percent": 20, "include_empty": True, "clean": True}
results = {}
for name, api in (("python", PY_API), ("cpp", CPP_API)):
    code, raw, _ = call(api, "POST", "/annotations/export", EXPORT)
    results[name] = (code, as_json(raw))
if results["python"][0] == results["cpp"][0] == 200:
    py_r, cpp_r = results["python"][1], results["cpp"][1]
    keys_match = list(py_r.keys()) == list(cpp_r.keys())
    ok("导出接口字段顺序一致") if keys_match else bad(
        f"导出字段顺序不同：Python={list(py_r.keys())}  C++={list(cpp_r.keys())}")
    # 计数必须完全相同（同一份库、同一次导出）
    for field in ("train_images", "val_images", "total_boxes", "total_keypoints",
                  "boxes_without_keypoints", "skipped_empty", "skipped_bad_label",
                  "effective_val_percent", "task", "classes"):
        if py_r.get(field) == cpp_r.get(field):
            ok(f"导出 {field} 一致（{py_r.get(field)}）")
        else:
            bad(f"导出 {field} 不同：Python={py_r.get(field)}  C++={cpp_r.get(field)}")
    # kpt_shape / flip_idx 必须一致 —— 写错不会报错，只会让训练学不出左右
    if py_r.get("kpt_shape") == cpp_r.get("kpt_shape") and py_r.get("flip_idx") == cpp_r.get("flip_idx"):
        ok(f"kpt_shape={py_r.get('kpt_shape')} / flip_idx={py_r.get('flip_idx')} 一致")
    else:
        bad(f"kpt_shape/flip_idx 不同：Python={py_r.get('kpt_shape')},{py_r.get('flip_idx')}  "
            f"C++={cpp_r.get('kpt_shape')},{cpp_r.get('flip_idx')}")
    # data.yaml 的实际内容
    import pathlib
    yaml_path = pathlib.Path(cpp_r["data_yaml"])
    if yaml_path.exists():
        text = yaml_path.read_text(encoding="utf-8")
        if "kpt_shape: [7, 3]" in text:
            ok("data.yaml 里写入了 kpt_shape: [7, 3]")
        else:
            bad("data.yaml 缺少 kpt_shape")
        if "flip_idx: [0, 2, 1, 4, 3, 6, 5]" in text:
            ok("data.yaml 里写入了正确的 flip_idx")
        else:
            bad("data.yaml 的 flip_idx 不正确")
        # 导出目录必须在项目内
        if str(pathlib.Path(cpp_r["output_dir"]).resolve()).startswith(
                str(pathlib.Path("/home/eden/ShiXun/project1-1").resolve())):
            ok("导出目录落在项目内")
        else:
            bad(f"导出目录跑到项目外了：{cpp_r['output_dir']}")
else:
    bad(f"导出失败：Python={results['python'][0]}  C++={results['cpp'][0]}")

print("   -- 目录穿越防护 --")
for bad_dir in ("/etc/cron.d", "../../../tmp/evil", "/tmp/outside"):
    codes = {}
    for name, api in (("python", PY_API), ("cpp", CPP_API)):
        code, raw, _ = call(api, "POST", "/annotations/export",
                            {**EXPORT, "output_dir": bad_dir})
        codes[name] = (code, detail_of(raw))
    if codes["python"][0] == codes["cpp"][0] == 422:
        ok(f"拒绝写到项目外 {bad_dir!r}（422）")
    else:
        bad(f"目录穿越防护不一致：{bad_dir!r} → Python={codes['python']}  C++={codes['cpp']}")

print()
print("== 5) 预标注（AI 服务不可用时应优雅降级）==")
codes = {}
for name, api in (("python", PY_API), ("cpp", CPP_API)):
    code, raw, _ = call(api, "POST", "/annotations/prelabel",
                        {"image_base64": IMAGE_B64, "conf": 0.35})
    data = as_json(raw) or {}
    codes[name] = (code, data.get("available"), data.get("model_kpt_count"),
                   bool(data.get("persons")))
if codes["python"] == codes["cpp"]:
    ok(f"预标注降级行为一致：available={codes['python'][1]}（AI 服务未启动时不应报错）")
else:
    bad(f"预标注行为不同：Python={codes['python']}  C++={codes['cpp']}")
# conf 的边界
for conf in (0.04, 0.96, "abc"):
    r = {}
    for name, api in (("python", PY_API), ("cpp", CPP_API)):
        code, raw, _ = call(api, "POST", "/annotations/prelabel",
                            {"image_base64": IMAGE_B64, "conf": conf})
        r[name] = (code, detail_of(raw))
    if r["python"][0] == r["cpp"][0]:
        ok(f"conf={conf!r} 状态码一致（{r['python'][0]}）")
    else:
        bad(f"conf={conf!r}：Python={r['python']}  C++={r['cpp']}")

print()
print("== 6) 清理本次创建的标注帧 ==")
removed = {"python": 0, "cpp": 0, "failed": 0}
for name, api in (("python", PY_API), ("cpp", CPP_API)):
    for fid in created[name]:
        if not fid:
            continue
        code, raw, _ = call(api, "DELETE", f"/annotations/frames/{fid}")
        if code == 200:
            removed[name] += 1
        else:
            removed["failed"] += 1
if removed["failed"] == 0:
    ok(f"已删除测试帧（Python 建 {removed['python']} 个 / C++ 建 {removed['cpp']} 个）")
else:
    warn(f"有 {removed['failed']} 个测试帧未删掉（id 见上，可手工清理）")

print()
print("==============================================")
print(f" 通过 {PASS}   失败 {FAIL}   注意 {WARN}")
print("==============================================")
sys.exit(0 if FAIL == 0 else 1)
PY
