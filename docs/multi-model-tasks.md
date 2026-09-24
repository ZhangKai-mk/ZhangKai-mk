# 多模型任务：深度估计 / 人脸检测 / 姿态识别 / 目标跟踪 / ReID

> 目标：把"一个姿态模型"扩展成**可插拔的多模型分析平台**，并保证
> ① 不改变原有检测/睡岗/告警行为；② 每个任务可单独开关与限频；③ 加新任务不用改框架。
> 代码：`ai-service/tasks/`（框架 + 5 个任务）、`ai-service/check_tasks.py`（自检）、
> 后端 `backend/app/api/v1/analysis.py`、前端 `frontend/src/views/MultiModelView.vue`

---

## 0. 一张图看懂

```
                     ┌─────────────────── ai-service（每路摄像头一个线程）───────────────────┐
   RTSP ──► 拉流 ──► │  主链路（行为完全不变）───► 检测/睡岗双条件/告警/截图                  │
                     │        │                                                             │
                     │        └──► MultiModelRunner（按各自 FPS 抽样）                       │
                     │                pose ──► track ──► reid      depth      face          │
                     └───────┬───────────────────────────────────────┬──────────────────────┘
                             │ POST /api/v1/detections/{cam}（5Hz）   │ POST /api/v1/analysis/{cam}（0.2Hz）
                             │ POST /api/v1/metrics（5s，含每任务耗时）│
                     ┌───────▼───────────────────────────────────────▼──────────────────────┐
                     │ backend：内存 Store（detection_store / metrics_store / analysis_store）│
                     └───────┬───────────────────────────────────────────────────────────────┘
                             │ GET /api/v1/analysis/{cam} + /analysis/tasks + /metrics
                     ┌───────▼───────────────────────────────────────────────────────────────┐
                     │ frontend：「多模型分析」页（视频 + canvas 叠加：深度热力图/人脸马赛克/  │
                     │           跟踪轨迹与编号/ReID 全局编号 + 任务状态面板 + 每任务耗时）    │
                     └───────────────────────────────────────────────────────────────────┘
```

三条数据通道各有自己的节奏，**故意不合并**：

| 通道 | 频率 | 语义 | 过期行为 |
|---|---|---|---|
| `/detections/{cam}` | 4~5Hz | 检测框/姿态（前端实时画框） | 8 秒无更新 → `stale`，前端**清空**画布 |
| `/metrics` | 5s | 单帧耗时/推流耗时/每任务耗时 | 前端只显示 Age |
| `/analysis/{cam}` | 5s | 多模型结果（深度/人脸/轨迹/ReID） | 15 秒无更新 → `stale` |

> 为什么不合并成一条：检测框必须高频且"过期即清空"；多模型结果低频且
> 允许几秒延迟（人脸 0.5fps、深度 1fps）。混在一条通道里，低频端会被迫按高频
> 节奏传输，而高频端会被低频端的 TTL 拖成"永远不新鲜"。

---

## 1. 五分钟上手

```bash
cd ai-service
export PATH=/home/eden/miniforge3/envs/yolo_opt/bin:$PATH

# ① 自检：五个任务全开跑一遍（会打印可用性、实际后端、单帧耗时、产出摘要）
python check_tasks.py --all-tasks --smoke-pipeline

# ② 改动配置（.env，模板见 .env.example 的多模型段）
TASKS_ENABLED=pose,track,depth,face,reid     # 开哪些任务
TASK_FACE_FPS=0.5                            # 每个任务独立限频；0 = 关闭
FACE_MASK=1                                  # 人脸打码（告警截图 + 前端叠加都生效）

# ③ 起服务（与以前完全一样的命令）
cd .. && ./run.sh
```

前端：`多模型分析` 页（左侧菜单第三项，路由 `/multi-model`）。

**默认值不改变现有行为**：`TASKS_ENABLED` 缺省是 `pose,track`，而这两个任务
复用主链路已经算出来的检测结果，几乎不增加开销。主链路的姿态/睡岗/告警逻辑一行没动。

---

## 2. 五个任务

| 任务 | 解决什么问题 | 产出（关键字段） | 实测耗时（CPU） |
|---|---|---|---|
| `depth` 深度估计 | 人与镜头的**距离**：近/中/远景占比、每个人的米数（可做越界/离岗的量化依据） | `meters{p50,min,max}`、`ratio{near,mid,far}`、`persons[{bbox,depth_m}]`、`heatmap_jpeg_base64` | ≈52 ms（imgsz 640） |
| `face` 人脸检测 | **检测 + 可选打码**（隐私合规），不做身份识别 | `count`、`faces[{bbox,score}]`、`backend`、`masked` | ≈105 ms（yunet） |
| `pose` 姿态识别 | 复用主链路的 17 关键点与坐/站/睡姿判定，汇总成本任务的产出 | `count`、`postures{}`、`sleeping_candidates` | ≈0 ms（复用主链路结果） |
| `track` 目标跟踪 | 给每个人**跨帧稳定的 `track_id`**：睡岗判定不换目标、告警去重、行为统计的前提 | `tracks[{track_id,bbox,posture,age_sec,moving}]`、`stats{backend,confirmed,tentative,lost}` | ≈0.2~1 ms（builtin）/ 1~2 ms（ByteTrack） |
| `reid` 跨镜重识别 | 人**走出画面又回来 / 走到隔壁摄像头**时判断是不是同一个人（外观特征，不涉及人脸） | `matches[{track_id,global_id,similarity,new,cross_camera}]`、`gallery_size` | ≈17~50 ms（512 维嵌入） |

实测跟踪稳定性（连续 5 帧，教室画面）：`#1~#8` 全程保持不变，新增第 9 人时给出新 id，
没有出现 id 跳变/复用。

### 两种跟踪后端的取舍

| 后端 | 实现 | 优点 | 代价 |
|---|---|---|---|
| `builtin`（默认） | 自研：IoU + 速度外推 + 匈牙利匹配 | 零额外模型、零额外算力（复用主链路框）、可解释 | 无卡尔曼滤波，长时间遮挡后容易断轨 |
| `ultralytics` | 直接驱动 ByteTrack / BoT-SORT / OC-SORT / DeepOCSORT | 工业级质量；BoT-SORT 开 `with_reid` 还能用外观特征 | 每帧多 1~2 ms（开 ReID 则 ~50 ms） |

> 实现要点：**不给跟踪器单独加载检测模型**。把主链路的框转成 ultralytics 的 `Boxes`
> 再喂给它 —— 既拿到工业级跟踪器，又没有多花一份推理算力。
> 另外每个摄像头**一个 tracker 实例**：ultralytics 的跟踪状态挂在对象里，
> 多路共用一个实例会让轨迹跨摄像头串号。

---

## 3. 框架：一个"任务"是什么

```python
class BaseTask:
    name, title                  # 标识与中文名
    available, reason            # 可用性 + **人话原因**（见下）
    load()                       # 加载模型（启动预热时调用）
    run(frame, context) -> dict  # 单帧分析，产出可 JSON 序列化的 dict
    describe() -> dict           # 自描述（进 /metrics 与前端任务面板）
```

`context` 里带着上一级任务的结果（`context.outputs`）与主链路检测结果
（`context.detections`），所以：

* `track` 直接用主链路的人体框 → 不重复推理；
* `reid` 用 `track` 的轨迹 → 每个 track 只提一次特征并做轨迹内平滑，避免底库被单帧遮挡污染；
* `depth` 用人体框 → 给出"每个人的距离"（取框下部中间区域的中位深度，避开背景）。

**执行顺序** `pose → track → depth → face → reid`（依赖上游在前，见 `tasks/registry.py`）。

### 加一个新任务（三步，不用改框架）

1. 写 `tasks/<名字>.py`：继承 `BaseTask`，实现 `load()` 与 `run()`；
2. `tasks/registry.py` 的 `TASK_FACTORIES` 加一行；
3. `tasks/settings.py` 的 `TASK_DEFAULTS` 加默认 FPS（配置项 `TASK_<名字>_FPS` 自动出现）。

之后 `describe()`、`check_tasks.py`、`/api/v1/analysis/tasks`、前端任务面板都会自动认识它。

### 为什么基类强制"可用性 + 原因"

多模型最常见的翻车方式是**静默不可用**：权重没下下来 / 依赖没装 / 配置名拼错 ——
服务照常启动，任务不产出结果，现场只感觉"这功能好像没用"。所以每个任务在构造时就给出
`available=False + reason("怎么办")`，并在三处暴露：
`check_tasks.py`、`/api/v1/metrics` 的 `tasks` 字段、`/api/v1/analysis/tasks`。

---

## 4. 实测数据（本机 CPU，1920×1080 输入，imgsz=640）

`python check_tasks.py --all-tasks --frames 3` 的输出：

| 任务 | 可用 | P50 | 产出摘要 |
|---|---|---|---|
| pose | ✔ | 0.0 ms | 人 6 / 姿态 `{sitting:4, standing:2}` / 疑似睡岗 0 |
| track | ✔ | 0.3 ms | 轨迹 6 条（builtin）/ 已确认 6 |
| depth | ✔ | 52 ms | 深度 P50 5.44m / 近中远 0.00/0.40/0.60 / 最近的人 3.04m |
| face | ✔ | 105 ms | 人脸 16 张（yunet） |
| reid | ✔ | 17 ms | 512 维嵌入 / 底库 6 / 新增 0 / 跨镜 0 |

**容量换算**（关键：不要每帧全跑）

| 配置 | 5 路 × 4fps 需要 |
|---|---|
| 每帧全跑 5 个任务（≈340 ms/帧） | ≈6.7 核 ❌ 跑不动 |
| **默认限频**（pose 4 / track 4 / depth 1 / face 0.5 / reid 1） | **≈1.2 核 ✔** |

> `TRACK_BACKEND=ultralytics` + `botsort`（开 ReID）实测 ≈50 ms/帧，是限频里最贵的一项；
> 5 路 4fps 下要 ≈1 核，无 GPU 部署机建议降到 1~2fps。

---

## 5. ⚠️ 实测踩到的坑

1. **`TRACKER_MAP` 不在 `ultralytics.trackers` 顶层**，而在 `ultralytics.trackers.track`。
   写成前者会 ImportError，整条 ultralytics 跟踪后端被降级成 builtin ——
   现象是"配置没生效但也没报错"。已修，且降级时会打印原因。
2. **torch 的 CUDA ≠ onnxruntime 的 CUDA。** 本机 torch 是 cu132，而 ORT 的 CUDA provider
   按 CUDA 12 编译（缺 `libcublasLt.so.12`）。跟踪器内部的 ReID 编码器默认用
   `cuda if available` → 先刷一屏错误日志、再静默回退 CPU。
   统一走 `tasks.base.ort_inference_device()`（复用项目既有的 `usable_providers()` 预检）。
3. **`min_hits=2` 会让第一帧没有 id**（轨迹在"试探期"）。这是有意的：单帧误检不该产出 id。
   验证跟踪稳定性时至少跑 2 帧以上，否则会误判成"没有跟踪效果"。
4. **ReID 底库会累积**：长期运行必须清理（`REID_GALLERY_TTL_SEC`，默认 5 分钟），
   否则内存与匹配耗时都会慢慢涨上去。
5. **深度权重不在 HF 上**：`Depth-Anything`/`MiDaS` 的权重托管在 HuggingFace，
   本机完全不可达；`yolo26n-depth.pt` 走 ultralytics 自家 CDN，实测可下载。
   同理 `yolo26n-reid.onnx`（512 维嵌入）。
6. **人脸后端会静默换**：yunet → mediapipe → haar 逐级降级，精度差很多。
   "以为在用 yunet、其实在跑 haar" 是这类任务的典型偏差 → 后端名字会写进
   `/analysis/tasks` 与任务面板，**一眼能看到实际用的是哪个**。
7. **打码必须在服务端做**：告警截图由服务端生成。只在前端打码 = "直播看不到、库里全都有"。
   AI 侧 `FACE_MASK=1` 时截图先打码再画框；前端的马赛克是**额外一层**展示效果。

---

## 6. 隐私与合规边界（写进代码里的约定）

* **人脸任务不做身份识别**（`describe()["identity_recognition"] = False`）。
  只输出"哪里有脸" + 可选打码。原因：人脸属于敏感个人信息，工业现场合规阻力大；
  本项目原有立场就是"骨架不采集人脸"（见 `docs/项目讲解稿.md`）。
* **ReID 不使用人脸特征**（`describe()["uses_face"] = False`），只用衣着/体态的外观嵌入。
* 前端「多模型分析」页默认**开启**人脸马赛克图层。

---

## 7. 配置速查

| 配置 | 默认 | 说明 |
|---|---|---|
| `TASKS_ENABLED` | `pose,track` | 开哪些任务（逗号分隔） |
| `TASK_<名字>_FPS` | pose 4 / track 4 / depth 1 / face 0.5 / reid 1 | 每任务频率，`0` = 关闭 |
| `ANALYSIS_REPORT_SEC` | 5 | 多模型结果上报间隔 |
| `DEPTH_WEIGHTS` / `DEPTH_IMGSZ` / `DEPTH_HEATMAP_SIZE` | `models/yolo26n-depth.pt` / 640 / 160x90 | 深度模型与伪彩图尺寸 |
| `FACE_BACKEND` / `FACE_MIN_SCORE` / `FACE_MASK` | `auto` / 0.6 / 0 | 人脸后端、阈值、是否打码 |
| `TRACK_BACKEND` / `TRACK_TRACKER` / `TRACK_MIN_HITS` | `builtin` / `bytetrack` / 2 | 跟踪后端与轨迹确认门槛 |
| `REID_WEIGHTS` / `REID_SIM_THRESHOLD` / `REID_GALLERY_TTL_SEC` | `models/yolo26n-reid.onnx` / 0.70 / 300 | ReID 权重、相似度阈值、底库 TTL |
| `REID_NUM_THREADS` | 2 | 外观编码器的 CPU 线程数。**别删也别设 0**：默认（物理核数）会让单次编码烧 11 核，见 §9.3 |
| `DEMO_STREAM_URL` / `DEMO_CAMERA_NAME` | 空 / `本地演示流` | 本地演示源（见 §9.7），留空即关闭 |

依赖：`scipy`（匈牙利匹配，缺失会自动退回贪心）；可选 `mediapipe`（人脸后端）、
`lap`（ultralytics 跟踪后端必需，已装）。
ReID 自己建 ORT session（`onnxruntime`），**不再依赖 `ultralytics.trackers.utils.reid`**
（原因见 §9.3）。

---

## 8. 复现与验收命令

```bash
cd ai-service
export PATH=/home/eden/miniforge3/envs/yolo_opt/bin:$PATH

python check_tasks.py --all-tasks --smoke-pipeline      # 五任务 + 实时链路集成冒烟
TRACK_BACKEND=ultralytics TRACK_TRACKER=botsort \
  python check_tasks.py --tasks track --frames 5        # 换跟踪后端对比

# 后端接口（需先起后端：./run.sh —— 现役为 C++ 实现，监听 18000）
curl -s localhost:18000/api/v1/analysis/tasks | python -m json.tool | head -20
curl -s localhost:18000/api/v1/analysis/cam_01  | python -m json.tool | head -40
```

验收标准（与项目既有口径一致）：**决策等价**，不是像素一致。
跟踪看 `track_id` 是否跨帧稳定；ReID 看同一人的 `global_id` 是否稳定、跨镜是否命中；
深度看 `persons[].depth_m` 的大小关系是否与画面远近一致。

---

## 9. 2026-09-23 修复与实测（多路真机 + 演示流）

功能本身是好的（`check_tasks.py --all-tasks` 一直全绿），但**接进实时链路、多路并发**
时暴露出 4 个问题。全部已修，下面是问题、根因与实测数据。

### 9.1 `.env` 里没有多模型配置 → 三项能力一直是关的

`.env.example` 有这一段，但 `.env` 没有，于是 `TASKS_ENABLED` 落到代码默认值
`pose,track` —— 深度/人脸/ReID 没开。前端只会显示"未启用（在 .env 的 TASKS_ENABLED
里加上它）"，容易被读成"功能坏了"。
**已修**：`.env` 补齐整段，`TASKS_ENABLED=pose,track,depth,face,reid`。

### 9.2 ❗上报节流用了一个全局时间戳 → 多路时互相抢配额（真 bug）

`stream_puller._report_analysis_if_due` 原先用单个 `self._last_analysis_report`
做 5 秒门限，但这个实例被**所有摄像头线程共享**。后果：每 5 秒只有一路能报出去，
5 路轮一圈 ≈ 25 秒 > 后端 15 秒的过期阈值 → 前端周期性判定 `stale` 并**清空叠加层**。
（对照：`_last_metrics_report` 用单值是**对的**，因为 metrics 是"全摄像头聚合快照"，
而 analysis 是"每路一份"，语义不同。）

**已修**：改成 `{camera_id: 时刻}` 按路计时。
**实测**：5 路结果的 `age` 全部稳定在 0~5 秒内，`stale=false`。

### 9.3 ❗ReID 编码器把整机 CPU 吃到 22 核（真 bug，最严重）

原实现用 `ultralytics.trackers.utils.reid.ReID`，它内部走 `AutoBackend` 建 ORT
session，**线程数不可控**（默认吃满物理核）。给 224×224 的十几张小图开 24 个线程，
线程同步开销远大于收益。实测（10 个人框，单次编码）：

| 编码器 | 耗时 | CPU |
|---|---|---|
| ultralytics 封装（默认线程） | 115 ms | **10.8 核** |
| 自建 ORT session（`intra_op=2`） | 80 ms | **1.5 核** |

6 路摄像头并发时前者让 AI 服务常驻 **2147% CPU**（整机负载 30+），后者降到 **247%**
（其中还包含深度/人脸）。特征余弦相似度 **≥ 0.995**（复制了 ultralytics 的
`save_one_box(gain=1.02, pad=10)` 裁剪规则，缩放细节差异可忽略）。

**已修**：`tasks/reid.py` 里自己建 session（`_OnnxEncoder`），线程数由
`REID_NUM_THREADS`（默认 2）控制，提供者选择复用项目既有的 `usable_providers()` 预检。
顺带去掉了对一个第三方内部 API 的依赖。

### 9.4 ❗两个任务的模型实例不是线程安全的（真 bug，表现为任务随机失败）

每路摄像头一个线程、共享同一个任务实例，而：

* `cv2.FaceDetectorYN` 非线程安全（内部复用输入/输出缓冲）。多路同时进人脸检测时
  实测报 `OpenCV(5.0.0) dnn/src/net_impl2.cpp:1319: (-215:Assertion failed)
  buf.shape() == m.shape() in function 'forwardGraph'`，任务直接失败；
  更隐蔽的是 `setInputSize` 与 `detect` 之间的竞态 —— 不报错，但**框会错位**。
* ultralytics 的 `model.predict()` 不是纯函数：predictor/args/输入形状都挂在 model
  对象上，两个线程同时进会互相覆盖中间状态。

**已修**：`FaceTask` / `DepthTask` 各加一把推理锁（锁只包住"设尺寸 + 前向"，
后处理与编码在锁外）。人脸 0.5fps、深度 1fps，串行化开销可忽略。
**实测**：修前启动后 1 分钟内必然出现 `任务 face 执行失败`（第 1/10 次…）；
修后连续运行 0 次失败。

### 9.5 前端阈值比上报间隔还小 → 姿态/跟踪一直显示"数据偏旧"

`TASK_TTL_SECONDS` 里 pose/track 是 3 秒，但结果是**每 5 秒上报一批**的，
所以 `task_age` 本来就在 0~5 秒抖动 → 状态灯周期性变黄，看着像故障。
**已修**：阈值改为 8（人脸 12），并在注释里写清"下限是上报间隔 + 自身周期 + 抖动"。

### 9.6 修完之后的实测（6 路 1080p 并发，含演示流）

| 任务 | P50 | P95 | 报错 |
|---|---|---|---|
| 姿态 | 0.01 ms（复用主链路结果） | 0.02 | 0 |
| 跟踪（builtin） | 0.4~1.5 ms | ≤2 | 0 |
| 深度 | 51~63 ms | ≤77 | 0 |
| 人脸（yunet） | 122~133 ms | ≤265 | 0 |
| ReID（onnx, 2 线程） | 40~96 ms | ≤123 | 0 |

* **AI 服务 CPU：247%**（只开 pose/track 时 76%，全开前是 2147%）
* **主链路反而更健康了**：推理 P50 从 21 ms 降到 **8.6~9.5 ms**，P95 从 45 ms 降到
  ≤18 ms —— 说明之前的 CPU 争抢确实在拖累姿态推理
* 多模型结果 `age` 稳定 ≤5 秒，前后端任务面板全部"正常"

### 9.7 没有摄像头时怎么演示：`start_demo_stream.sh`

真机摄像头在 `10.223.11.x` 实训网段，换网段/换机器后不可达（RTSP 554 不通），
此时整条链路连"第一帧"都拿不到，页面上只有"无流 + 数据过期"。
用一段本地 mp4 冒充一路摄像头即可（走的是**完全相同的代码路径**：拉流 → 推理 →
转推 → 上报 → 设备注册，不是特判）：

```bash
ai-service/start_demo_stream.sh          # ffmpeg 把 output3.mp4 循环推给 ZLM
                                         # 停止：--stop   查看：--status
```

配套配置（已在 `.env` 里打开，不需要演示时注释掉这两行即可）：

```bash
DEMO_STREAM_URL=rtsp://127.0.0.1/live/demo
DEMO_CAMERA_NAME=本地演示流
```

实现位置：`stream_puller.CAMERA_LIST` 末尾按 `DEMO_STREAM_URL` 追加一路摄像头；
`_build_rtsp_url` 支持 `url` 字段直连（拉流与转推共用这一个出口，不会"能拉不能推"）。

> 为什么不用"改 CAMERA_LIST 里某一路的 ip"这种两行做法：那样演示完容易忘记改回来，
> 而环境变量是显式的、默认关闭的，且能在 `.env` 一处看到当前是不是演示模式。

