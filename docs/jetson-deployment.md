# Jetson 单机部署方案（AI 服务 + C++ 后端 + 中间件）

> **状态：待评审**（编写中，等你确认参数后进入阶段 0）
> 目标设备：NVIDIA Jetson（有 CUDA）
> 硬约束（已确认）：**必须全部在一台设备上跑**；板上组件 = AI 服务 + 后端（前端不上板）
> 相关：`docs/backend-cpp-migration.md`（后端迁移的既有做法，本方案沿用其分阶段+逐项验收的节奏）、
> `docs/tensorrt-engine-inference.md`（引擎走 C++ 的执行链路）、`ai-service/trt-cpp/README.md`

---

## 0. 一句话结论

**不需要把 AI 服务重写成 C++。** 它落在板子上要解决的其实是四件不相干的事，
按"收益/成本"排序应该是：

| 优先级 | 事项 | 为什么 | 工作量 |
|---|---|---|---|
| ① | **把视频解码的 CPU 降下来** | 真正的瓶颈在这里：现在按 **25fps 软解 5 路 1080p = 125 帧/秒**，而推理只需要 4fps | 改配置 0.5 天 / 硬解 2~3 天 |
| ② | **AI 服务去 torch 瘦身** | 当前 12GB 依赖、2.3GB 常驻内存，Jetson 存储与统一内存吃不住 | 0.5~1 天 |
| ③ | **在 Jetson 上重建引擎 + 重编译 C++ 库** | 引擎与 GPU/TRT 版本强绑定，且开发机是 x86_64 | 1 天 |
| ④ | 清理板子上的编译依赖差异 | `libcpp-httplib-dev` 在 JetPack 6 的 Ubuntu 22.04 上不存在 | 0.5 天 |

**C++ 重写 AI 服务（≈16000 行）放在最后**，而且很可能根本不需要做 —— 见 §6。

---

## 1. Jetson 与开发机的 7 个关键差异

这一节是全文的地基。每一条差异都对应后面的一个具体动作。

| # | 差异 | 开发机（现在） | Jetson | 对应动作 |
|---|---|---|---|---|
| 1 | **指令集** | x86_64 | **aarch64** | 后端二进制与 `libtrt_pose.so` 都要在板上重新编译（源码可复用，不是重写） |
| 2 | **TensorRT 版本** | 11.2.1（与 trtexec 配套） | JetPack 自带（10.x 或 11.x，版本号不同） | **所有 `.engine` 必须用板上的 trtexec 重建**；`.onnx` 不受影响 |
| 3 | **TensorRT 头文件路径** | `/usr/include/x86_64-linux-gnu/` | `/usr/include/aarch64-linux-gnu/` | `trt-cpp/CMakeLists.txt` 的 `find_path` 要加 aarch64 路径 |
| 4 | **Python 包来源** | PyPI 任意 | **必须用 NVIDIA 提供的 JetPack 版本** | 排除 torch（PyPI 的 aarch64 torch 不带 CUDA）；ORT 用 CPU 版或 NVIDIA 的 GPU wheel |
| 5 | **apt 包** | Ubuntu 26.04 | JetPack 6 = **Ubuntu 22.04 (jammy)** | `libcpp-httplib-dev` 在 jammy **不存在** → 需要 vendor 单头文件 |
| 6 | **CPU 算力** | i9（24 线程） | 6~12 核 Cortex-A78AE | 5 路 1080p **软解**会吃满 → 见 §3 |
| 7 | **内存** | 32GB+ 独立显存 | 8/16/32GB **统一内存**（CPU 与 GPU 共享） | AI 服务 2.3GB RSS 必须瘦身；engine 与 CUDA 上下文也占这块内存 |

---

## 2. 算力账：瓶颈到底在哪（这是本方案最重要的一节）

### 2.1 推理侧：GPU 完全不是瓶颈

| 项 | 实测（RTX 5070 Laptop） | Jetson 外推（Orin NX ~100 TOPS / Orin Nano ~40 TOPS） |
|---|---|---|
| TensorRT fp16 引擎纯网络 | **0.52 ms** | 约 1~6 ms |
| 5 路 × 4fps 需要的总吞吐 | 20 帧/秒 | 20 × 3ms ≈ **60 ms/秒 ≈ GPU 占用 6%** |
| Python 侧（letterbox + 解码 + NMS） | 3.9 ms/帧 | 约 10~15 ms/帧 → 20 × 15 = 300 ms/秒 ≈ **0.3 核** |

结论：**推理与后处理都不是瓶颈**，换 C++ 重写这部分最多省 0.3 核。

### 2.2 视频侧：这才是瓶颈

`stream_puller.py:577` 的实现是：

```python
cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)   # 软件解码
while ...:
    ret, frame = cap.read()          # ← 每一帧都真实解码
    if now - last_detect_at >= detect_interval:    # 但只按 DETECT_FPS 抽帧送模型
        self._process_frame(...)
```

也就是说：**为了 4fps 的推理，付出了 25fps 的解码代价** —— 5 路就是 125 帧/秒的 1080p H.264 软解。
在 i9 上大约 2~4 核，在 Orin 的 6~8 核 ARM 上很可能直接吃满，表现为：
拉流越来越慢、画面延迟累积、`无法读取帧，准备重连` 反复出现。

> ✅ 顺带一个好消息：`pusher.py` 用的是 `ffmpeg -c:v copy`（只转封装、**不解码不重编码**），
> 所以 RTSP→RTMP 转推几乎不占 CPU，**不需要动它**。

### 2.3 视频链路的四个选项

| # | 做法 | CPU 收益 | 代价 / 风险 | 建议 |
|---|---|---|---|---|
| 1 | **把摄像头/ZLM 推流帧率降到 5~8fps** | 解码量 **÷3~5** | 画面不流畅 —— 但**前端不上板、也不在板上播放**，实际无影响 | ★ 先做这个 |
| 2 | `cap.grab()` 循环 + 需要时才 `retrieve()` | 省掉被丢弃帧的 BGR 转换 | 解码仍然发生，收益有限 | 顺手做 |
| 3 | **GStreamer + NVDEC 硬解**（`cv2.VideoCapture(pipeline, CAP_GSTREAMER)`） | 解码 CPU 接近 0 | 需确认 OpenCV 带 GStreamer（JetPack 的 `python3-opencv` 带）；pipeline 调试有成本 | 若 ① 不够就上这个 |
| 4 | 走 ZLMediaKit 的 HTTP 抽帧接口取 JPEG | 完全不解码 | 引入延迟与带宽，改动最大 | 兜底 |

**推荐路径：先做 ①（改配置，零代码），实测 CPU 占用，不够再上 ③。**

---

## 3. 目标架构

```mermaid
flowchart TB
    subgraph Jetson["Jetson（单机全栈）"]
        CAM["5 路摄像头<br/>RTSP 推流"] --> ZLM["ZLMediaKit<br/>（docker，需确认 arm64 镜像）"]
        ZLM --> AI["AI 服务（Python）<br/>拉流 + 检测 + 告警门限"]
        AI -->|"libtrt_pose.so（板上重编译）"| ENG["yolov8n-pose_fp16.engine<br/>（板上用 trtexec 重建）"]
        AI -->|"HTTP 告警 / 截图"| BE["backend-cpp<br/>（板上重编译，1.4MB 二进制）"]
        AI -.->|"失败兜底 RPUSH"| RD["Redis"]
        BE --> DB["MySQL 8.0"]
        BE --> RD
        BE --> MQ["Mosquitto（可选）"]
        RD --> BE
    end
    DEV["开发机<br/>前端 + 训练/预标注脚本"] -.->|"HTTP / RTMP"| Jetson
```

板上必须有的：**ZLMediaKit（视频源）、MySQL（后端硬依赖，C++ 版没有 SQLite 回退）、AI 服务、backend-cpp**。
可选：Redis（只影响"后端挂掉时告警不丢"的补录）、Mosquitto（只影响前端实时弹窗，前端不上板时可关）。
不上板：前端、训练/预标注脚本、`ai-service/change/` 整套实验工具。

---

## 4. 阶段计划（每阶段都能编译、能跑、能验证）

沿用你后端迁移的节奏：**分阶段交付 + 每阶段有可执行的验收命令 + 一键回退**。

### 阶段 0：板子体检（0.5 天，不改代码）

| 要采集的信息 | 命令 | 为什么 |
|---|---|---|
| JetPack / L4T 版本 | `cat /etc/nv_tegra_release` | 决定 Ubuntu 版本（22.04/24.04）与 apt 包可用性 |
| TensorRT 版本 | `/usr/src/tensorrt/bin/trtexec --version` | 决定引擎能否复用（**答案是不能，必须重建**），以及 `trt-cpp` 要适配哪个 API |
| CUDA 版本 | `nvcc --version` 或 `cat /usr/local/cuda/version.json` | 决定 ORT GPU wheel 选型 |
| 内存 / 存储 | `free -g`、`df -h` | 决定 AI 服务能不能带 torch（8GB 版几乎肯定不能） |
| 架构 | `uname -m` | 应为 `aarch64` |
| Python & OpenCV | `python3 -V`、`python3 -c "import cv2; print(cv2.__version__, cv2.getBuildInformation()[:200])"` | 确认 OpenCV 是否**带 GStreamer/CUDA**（决定 §2.3 选项 3 是否可用） |
| 摄像头推流参数 | `ffprobe -rtsp_transport tcp <stream>` | 目前是 1080p25？决定降帧率后解码量能降多少 |

**验收**：把上面 7 项填成一张表贴进本文档末尾的"实测环境"一节。

### 阶段 1：板子上最小推理验证（1 天）

目标：**先证明"模型能在板上跑"，再谈别的。**

1. 板上装依赖（按方案 §1 差异 4/5）：
   ```bash
   sudo apt install python3-opencv python3-numpy python3-pip
   pip3 install onnxruntime requests redis    # ⚠️ 不要装 torch/ultralytics
   ```
2. 把 `ai-service/models/yolov8n-pose.onnx` 拷过去，跑：
   ```bash
   python3 check_backend.py --weights models/yolov8n-pose.onnx --backend onnx \
           --providers CPUExecutionProvider --imgsz 640 --num-threads 4
   ```
   → **验收：`自检结果：✔ 全部正常`，并记下 P50/P95**（这是后面判断"够不够"的基准）
3. 用板上的 trtexec 重建引擎（**开发机的 `.engine` 一定读不了**）：
   ```bash
   /usr/src/tensorrt/bin/trtexec --onnx=yolov8n-pose.onnx --saveEngine=yolov8n-pose_fp32.engine
   ```
4. 板上重编译 `trt-cpp`：
   ```bash
   cd ai-service/trt-cpp && ./build.sh     # ⚠️ 可能要先改 CMakeLists 的头文件路径，见 §5 风险 3
   ./build/trt_pose_bench --engine <板上建的引擎> --rounds 60
   ```
   → **验收：`✔ 引擎可加载、可执行、输出有效` + 纯网络 P50**
5. 打通 Python→C++ 路径：
   ```bash
   cd ai-service && python3 tensorrt_backend.py --list
   python3 check_backend.py --weights <引擎> --backend tensorrt --imgsz 640
   ```
6. **决策等价性**（这是"能用"的最终判据）：
   ```bash
   python3 check_backend.py --weights <引擎> --backend tensorrt --imgsz 640 \
       --compare --reference models/yolov8n-pose.onnx \
       --compare-dir <拷到板上的 output3> --compare-start 300 --compare-limit 20
   ```
   → **验收：睡岗判定一致率 ≥ 95%**（开发机上实测 fp16 引擎是 100%）

> 这一阶段**完全不碰业务代码**。如果这里就不达标，后面所有优化都没意义。

### 阶段 2：后端在板子上编译运行（1 天）

1. 依赖（JetPack 6 / jammy）：
   ```bash
   sudo apt install g++ cmake make pkg-config libmysqlclient-dev libmosquitto-dev \
        libhiredis-dev nlohmann-json3-dev libssl-dev libjpeg-dev libpng-dev libwebp-dev
   # ⚠️ libcpp-httplib-dev 在 jammy 没有 → 见 §5 风险 1
   ```
2. `cd backend-cpp && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)`
   → **验收：编译零警告**（已确认源码没有用 `std::format/std::span/std::ranges`，jammy 的 g++ 11 能编）
3. 起 MySQL（`docker compose up -d mysql`，官方 `mysql:8.0` 是 multi-arch，arm64 可直接拉）
   → 导入 `backend-cpp/sql/schema.sql`
4. `./build/industrial-backend`，`curl -s localhost:18000/health`
   → **验收：`{"status":"ok","app":"industrial-monitoring","impl":"cpp"}`**
5. 跑板上自测：`./build/db_smoke_test`（19 项）、`./build/realtime_smoke_test`（28 项）
6. **接口回归**：把开发机当"参照环境"，用 `backend-cpp/tests/run-comparisons.sh` 的同一套脚本
   （需要临时把 Python 版起到另一个端口；若板上没 Python 环境，就只跑板上自测 + 用 curl 抽查关键接口）
   → **验收：关键接口字段与开发机一致**（注意：`kpt_count`、naive 时间戳这些**既有 bug 要保留**，别顺手修）

### 阶段 3：AI 服务"去 torch"瘦身（0.5~1 天）★ 改动最小、收益最大

只改 `.env` 与少数降级分支，**不动业务逻辑**：

| 配置 | 值 | 说明 |
|---|---|---|
| `INFERENCE_BACKEND` | `auto` 或 `tensorrt` | `.engine` → C++ 后端 |
| `YOLO_WEIGHTS` | 板上的 `.engine`（或 `.onnx`） | 二选一，`.onnx` 是兜底 |
| `TASKS_ENABLED` | `pose,face,reid,track`（**去掉 depth**） | depth 只有 `.pt` 实现，需要 torch；`face`(cv2 YuNet) 与 `reid`(ONNX) 都能留 |
| `TRACK_BACKEND` | `builtin` | ultralytics 跟踪器需要 torch |
| `DETECT_FPS` | 从 4 起调，观察 CPU 再决定 | |
| `MQTT_ENABLED` | `0`（前端不上板时） | 少一个常驻连接 |
| `SNAPSHOT_ENABLED` | 保持 `1` | 告警截图入库是核心功能 |

板上依赖改为 `pip3 install -r ai-service/requirements-onnx.txt`（**不装 torch/ultralytics**），
预期：依赖从 12GB → ~650MB，常驻内存从 2.3GB → 数百 MB。

→ **验收**：`python3 check_tasks.py --all-tasks` 通过；`stream_puller.py` 起来后
`/api/v1/metrics` 能看到推理耗时与每任务耗时，且**没有 ImportError 降级日志**。

### 阶段 4：视频链路优化（0.5~3 天，取决于要不要上硬解）

1. 先做 §2.3 的选项 1：把摄像头或 ZLM 的推流帧率降到 5~8fps
2. 用 `top -H` / `pidstat` 记录 AI 服务与 ffmpeg 的 CPU 占用，确认瓶颈是否转移
3. 若仍然吃紧，再做选项 3（GStreamer + NVDEC），改造点集中在
   `stream_puller.py` 的 `cv2.VideoCapture(...)` 一行 + 一个 pipeline 构造函数

→ **验收**：5 路全开、`DETECT_FPS=4` 稳定跑 30 分钟，无"无法读取帧"重连日志，
整机 CPU 留有余量（建议 < 70%）。

### 阶段 5：单机全栈联调（1 天）

1. `run.sh` 加一个 Jetson 分支（或 `JETSON=1` 开关）：跳过 docker 里不需要的服务、
   跳过前端启动、保留端口预检与就绪探测
2. `stop.sh` 补 `libtrt_pose`/AI 服务的兜底清理（沿用 `pkill -f`，不要用 `-x`）
3. 端到端：摄像头 → ZLM → AI 服务检测 → 告警入库 → 截图在 MySQL 里 →（开发机的）前端能看到

→ **验收清单**：
| 项 | 判据 |
|---|---|
| 视频链路 | 5 路全部 `online`，`age_seconds` 持续刷新 |
| 检测 | 画面内人员数与开发机同帧结果一致 |
| 睡岗告警 | 用录制视频回放触发一次真实告警（15s 门限 + 10s 静止双条件） |
| 截图入库 | `alarm_snapshots` 里有 BLOB，且能被前端解码显示 |
| 补录 | 停掉后端 → AI 报错 → 起后端 → 队列被消费（Redis 开着才有意义） |
| 重启自愈 | 断电重启后无需人工干预全部恢复（`restart: unless-stopped` + `run.sh`） |

### 阶段 6（可选，事后评估）：要不要把 AI 服务也 C++ 化

**触发条件**（满足任意一条才考虑，见 §6）：
- 阶段 4 做完后 Python 侧（letterbox+解码+NMS）仍占 > 1 核，且需要继续提帧率/加路数
- 交付要求明确"全部 C++ 单二进制"，且时间允许 2~4 周

---

## 5. 风险清单

| # | 风险 | 触发条件 | 影响 | 备选方案 |
|---|---|---|---|---|
| 1 | **`libcpp-httplib-dev` 在 jammy 不存在** | JetPack 6（Ubuntu 22.04） | 后端编译失败 | 把 `httplib.h` vendor 进 `backend-cpp/third_party/`，CMake 加 include 路径；⚠️ 必须定义 `CPPHTTPLIB_OPENSSL_SUPPORT` 并链接 `libssl`（你开发机上用的 apt 版本是带 SSL 的预编译库，行为要对齐）；或把 JetPack 升到 7（Ubuntu 24.04） |
| 2 | **引擎必须在板上重建** | 一定发生 | 开发机的 2 个 `.engine` 拿到板上必然 `Version tag does not match` | 用板上的 trtexec 建；`change/quant_export.py` 里的 `TRTEXEC = "/usr/bin/trtexec"` **要改成可配置**（JetPack 的在 `/usr/src/tensorrt/bin/trtexec`） |
| 3 | **`trt-cpp` 的 TRT 版本适配** | Jetson 上是 TRT 10.x | 编译失败或行为差异 | `CMakeLists.txt` 加 aarch64 头文件路径；本库只用 `getNbIOTensors/setTensorAddress/enqueueV3`（TRT 8.5+ 均有），预计只需改路径。**先在板上编译验证，再看是否需要条件编译** |
| 4 | **OpenCV wheel** | 用 pip 装 `opencv-python` | aarch64 通常无官方 wheel，会编译失败 | 用 apt 的 `python3-opencv`（JetPack 自带，且**带 CUDA/GStreamer**，正好支撑 §2.3 选项 3）。`cv2.dnn.NMSBoxes` 的底层实现一致，解码结果不变 |
| 5 | **ZLMediaKit 的 arm64 镜像** | `zlmediakit/zlmediakit:master` 实际是否为多架构 | 视频源起不来 → 整条链路断 | 先 `docker manifest inspect` 确认；不行就源码编译（ZLMediaKit 官方支持 arm64 Linux），或用厂商的 arm64 版本 |
| 6 | **统一内存吃紧** | 8GB 版 Jetson | OOM | 关 depth、降 `DETECT_FPS`、减路数；engine 选 fp16（8.3MB）而非 fp32 |
| 7 | **torch 装不上/装了也没用** | 想保留 depth 任务 | 依赖装不上或 CUDA 不可用 | 直接关掉 depth（`.env` 一行）；真要保留就得用 NVIDIA 为 JetPack 提供的 torch wheel，并接受它占用几 GB |
| 8 | **MySQL 不可用** | C++ 后端**没有 SQLite 回退** | 后端起不来 | 板上必须起 MySQL；`run.sh` 已有的"MySQL 未就绪就拦住"提示要保留 |
| 9 | **热节流** | Orin 长时间满载 | 降频、延迟抖动 | 用 `tegrastats` 监控；把负载压到 70% 以下 |

---

## 6. 关于"C++ 重写 AI 服务"的明确结论

**不建议现在做，理由是可量化的：**

| 维度 | 数据 |
|---|---|
| 代码量 | AI 服务 **5892 行 Python**（`ai-service/*.py` 3780 + `tasks/` 2112），不含 `change/` 实验脚本 |
| 换算系数 | 你上次的实测：后端 3858 行 Python → **10637 行 C++（2.76×）** |
| 外推工作量 | ≈ **16000 行 C++**，参考后端迁移的 6 阶段节奏，**至少 2~4 周** |
| 能省多少 | 推理侧只省约 **0.3 核**（§2.1）；真正的大头是视频解码，**而它跟语言无关**（FFmpeg/GStreamer 都是 C/C++，Python 只是调它） |
| 额外代价 | 有状态的实时管线（每路独立的告警门限、静默计时、冷却）很难用"接口对照"验证，回归成本高于后端 |
| 编译依赖 | 拉流要接 FFmpeg（libavformat/libavcodec），板子上还要迁到硬解（NVMPI）—— 这是一大块新工作 |

**它真正的收益是"交付叙事"与"部署体积"**，不是性能：
- 收益：单二进制、无 Python 运行时、启动快、与后端技术栈统一（面试/验收讲得通）
- 代价：2~4 周 + 高回归风险

**因此建议：先做阶段 0~5，拿到板上的真实占用数据后再决定。**
如果那时需要继续压 CPU，**优先做阶段 4 的硬解**，而不是重写语言 —— 性价比高一个数量级。

---

## 7. 回退方案（每一层都要能退）

| 层级 | 一键回退方式 |
|---|---|
| 推理后端 | `.env` 把 `YOLO_WEIGHTS` 换回 `.onnx` + `INFERENCE_BACKEND=onnx`（ORT CPU，板上一定可跑） |
| 后端实现 | `run.sh` 里 `BACKEND_IMPL=python`（若板上装了 Python 版依赖） |
| 视频链路 | 推流帧率改回原值；GStreamer 改回 `cv2.CAP_FFMPEG`（改一行） |
| 全套 | 保留开发机作为"参照环境"，任何阶段都可以把 AI 服务切回开发机直连板上的后端（`BACKEND_URL` 指过去），板上只留后端 |

---

## 8. 明确不做的（防止范围蔓延）

- ❌ 不重写 AI 服务为 C++（见 §6，事后按触发条件评估）
- ❌ 不在板上装 torch / ultralytics（除非明确要做 depth 任务或板上训练）
- ❌ 不改任何接口契约与业务逻辑（前端/AI 服务已按现有行为写好）
- ❌ 不"顺手修好"那些既有 bug（`kpt_count` 恒为 0、naive 时间戳、`total_alarms` 受 LIMIT 影响等，
  已在前端被显式绕过，改了反而制造不一致）
- ❌ 不把训练/预标注/`change/` 实验工具搬上板

---

## 9. 需要你确认的 3 个参数（阶段 0 之前）

1. **JetPack / L4T 版本**：决定是 Ubuntu 22.04 还是 24.04（直接决定风险 1 是否发生）
2. **Jetson 具体型号与内存**：Orin Nano 8GB / Orin NX 16GB / AGX Orin 32·64GB —— 决定要不要关更多任务
3. **摄像头当前的推流帧率与分辨率**：若确实是 1080p25，那 §2.3 的选项 1 就是收益最大的一步

> 这三项不用查资料，在板子上跑阶段 0 的那几条命令即可，贴给我我就能把方案收敛成确定版本。

---

## 10. 实测环境（阶段 0 完成后填）

| 项 | 值 |
|---|---|
| 设备型号 / 内存 | 待填 |
| JetPack / L4T | 待填 |
| Ubuntu 版本 | 待填 |
| TensorRT 版本（板上） | 待填 |
| trtexec 路径 | 待填 |
| CUDA 版本 | 待填 |
| OpenCV 版本 / 是否带 GStreamer·CUDA | 待填 |
| 开发机基准（对照） | ONNX/CPU 45ms、TRT fp16 0.52ms、整帧 4.4ms、睡岗一致率 100% |
