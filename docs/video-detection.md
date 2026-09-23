# 人员检测框 + 睡岗/离岗截图入库

## 一、整体数据流

```
┌──────────┐  RTSP   ┌──────────────────────────────────────┐
│ 摄像头   │────────▶│ AI 推理服务 (stream_puller.py)        │
└──────────┘         │                                      │
                     │ 1. OpenCV 拉流（断线重连）            │
                     │ 2. YOLOv8-pose 关键点推理（抽帧 4fps） │
                     │ 3. 几何规则判定睡姿 + ROI 无人判定离岗 │
                     │ 4. 持续时长门限 → 抑制误报             │
                     └───────┬───────────────────┬──────────┘
                             │                   │
              RTMP 转推      │                   │ HTTP
                             ▼                   ▼
                    ┌────────────────┐   ┌──────────────────────┐
                    │  ZLMediaKit    │   │ 后端 C++              │
                    │  HTTP-FLV      │   │  /api/v1/detections  │ 内存缓存
                    └───────┬────────┘   │  /api/v1/snapshots   │ MySQL BLOB
                            │            └──────────┬───────────┘
                            │ HTTP-FLV              │ JSON / 图片
                            ▼                       ▼
                    ┌────────────────────────────────────────┐
                    │ Vue3 前端                              │
                    │  <video> 放视频 + <canvas> 画检测框    │
                    │  告警截图库页面                        │
                    └────────────────────────────────────────┘
```

## 二、两个关键技术决策

### 决策 1：检测框为什么不"烧"进视频里？

如果要用 FFmpeg 把框叠加到画面上再推送，必须对每路视频重新编码（`-c:v libx264`），代价是：

- 5 路 1080p 需要额外大量 CPU/GPU 编码资源
- 画质二次损失
- 框固定死在视频里，无法开关、无法交互

本项目采用**浏览器端叠加**：前端用 `<canvas>` 绝对定位盖在 `<video>` 上，把后端返回的检测框画出来。好处是画质无损、几乎零额外带宽、可随意开关。

这是海康/大华 Web 客户端以及主流工业平台的通用做法。

### 决策 2：坐标为什么必须归一化？

AI 推理用的是 1920×1080 原始帧，而前端 `<video>` 的显示尺寸取决于窗口大小（可能是 900×506）。如果传像素坐标，前端必须知道原始帧尺寸并做换算，一旦视频被 CSS 拉伸就会整体错位。

所以 bbox 与关键点全部传 **0.0~1.0 的归一化坐标**，前端乘上"视频实际渲染尺寸"即可。

为保证严格对齐，前端还做了两件事：
1. 画布容器用动态 `aspect-ratio` 锁定为视频原始比例（`frame_width / frame_height`）
2. `<video>` 与 `<canvas>` 都用绝对定位铺满同一容器

## 三、睡岗为什么不能用普通检测模型

普通 YOLO 只输出 "person" 框。一个人正常坐着、低头、趴桌子，框的位置和大小几乎一样，**框里根本没有"睡觉"这个信息**。

本项目用 **yolov8n-pose** 拿到 17 个人体关键点，再做几何规则判定：

| 规则 | 判定条件 | 含义 |
|---|---|---|
| `head_below_shoulder` | 鼻子 y ≥ 双肩平均 y | 趴桌睡 |
| `head_dropped` | 肩线到鼻子的垂直距离 < 0.15 × 肩宽 | 伏案 / 点头睡 |
| `head_tilted` | 双耳高度差 > 0.35 × 肩宽 | 头歪斜（瘫坐） |

关键点置信度低于 0.30 视为不可用，直接判 `unknown` —— **宁可漏报也不误报**。

## 四、误报怎么控制（双条件确认）

"弯腰捡东西""低头看手机""低头看屏幕"在单帧上和睡姿很像。所以睡岗确认需要**同时**满足两个条件：

### 条件一：睡姿 + 持续时间
头部姿态呈睡姿（头低于肩 / 头贴肩 / 歪头），且**连续保持** `SLEEPING_THRESHOLD_SEC` 秒以上（默认 15 秒）。

### 条件二：持续静止（关键）
头部保持**静止**连续 `STILL_SECONDS` 秒以上（默认 10 秒）。

**为什么必须加条件二**：低头看屏幕的人其实一直在小幅晃动——打字、翻页、转头看键盘、抬手；而真正睡着的人头部几乎完全不动。所以"是否持续静止"是把「伏案工作」和「趴桌睡觉」区分开最有效的信号。

静止的判定方式：
- 参考点取**鼻子**（头部姿态最能反映睡没睡），取不到则用双肩中点，再退到检测框中心
- 位移用**肩宽归一化**，消除"人离摄像头远近"造成的尺度差异
- 位移超过 `STILL_MOTION_THRESHOLD`（默认 0.06 个肩宽）即**立刻重置计时**，必须连续静止够久才算数

> 阈值含义参考：3~5% 肩宽 ≈ 呼吸/轻微晃动（仍算静止）；6% 以上 ≈ 打字转头（算移动）。

### 两个条件独立计时
条件一和条件二**各自独立累计**，必须同时达标才会告警并截图。前端会实时显示两个进度条，方便现场调参时看清"为什么还没报警"。

| 变量 | 默认 | 说明 |
|---|---|---|
| `SLEEPING_THRESHOLD_SEC` | 15 | 条件一：睡姿要持续多久 |
| `STILL_SECONDS` | 10 | 条件二：要静止多久 |
| `STILL_MOTION_THRESHOLD` | 0.06 | 位移阈值（肩宽比例），调大更宽松 |
| `ALARM_COOLDOWN_SEC` | 60 | 同类告警冷却时间 |

### 现场调参对照

| 现象 | 调整 |
|---|---|
| 误报多（伏案工作被当成睡岗） | 调小 `STILL_MOTION_THRESHOLD`（如 0.04），或调大 `STILL_SECONDS` |
| 漏报（真睡了不报） | 调大 `STILL_MOTION_THRESHOLD`（如 0.10），或调小 `STILL_SECONDS` |
| 睡很久才报 | 调小 `SLEEPING_THRESHOLD_SEC` |


## 五、图片为什么用 MEDIUMBLOB

| 类型 | 上限 |
|---|---|
| TINYBLOB | 255 B |
| BLOB | 64 KB |
| **MEDIUMBLOB** | **16 MB** |
| LONGBLOB | 4 GB |

一张 1920×1080 JPEG 约 200~400KB，超过 BLOB 的 64KB 上限，所以用 MEDIUMBLOB。

> ⚠️ **绝不能用 TEXT 存二进制**：TEXT 带字符集转换，会损坏图片字节。

### 关于 BLOB 的取舍（重要）

把图片存进数据库满足了一般需求且便于事务与备份，但要知道代价：

- 数据库体积快速增长（每天 1 万张报警 × 300KB ≈ 3GB/天）
- 大字段挤占 MySQL buffer pool，拖慢其他表查询
- 主从复制和备份明显变慢

**规模上来后的业界标准做法**：图片放对象存储（MinIO / S3 / OSS），数据库只存 URL。
本项目已按这个方向设计——元数据字段可独立查询，将来只需把 `image` 换成 `object_key`。

## 六、配置项

在 AI 服务上通过环境变量覆盖：

| 变量 | 默认 | 说明 |
|---|---|---|
| `DETECT_ENABLED` | 1 | 是否开启推理 |
| `DETECT_FPS` | 4 | 每路推理帧率（不是视频帧率） |
| `YOLO_WEIGHTS` | models/yolov8n-pose.pt | 权重路径 |
| `SLEEPING_THRESHOLD_SEC` | 15 | 睡岗持续多久才报警 |
| `OFFDUTY_THRESHOLD_SEC` | 60 | 岗位多久没人算离岗 |
| `ALARM_COOLDOWN_SEC` | 60 | 同类告警冷却时间 |
| `SNAPSHOT_ENABLED` | 1 | 是否截图入库 |

后端：

| 变量 | 默认 |
|---|---|
| `DATABASE_URL` | `mysql+pymysql://industrial:industrial123@127.0.0.1:3306/industrial?charset=utf8mb4` |

## 七、接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/detections/{camera_id}` | AI 上报最新检测结果（不落库） |
| GET | `/api/v1/detections/{camera_id}` | 前端轮询获取；`stale=true` 表示推理已停止 |
| POST | `/api/v1/snapshots` | 截图入库（base64） |
| GET | `/api/v1/snapshots` | 截图列表（**只返回元数据，不含图片**） |
| GET | `/api/v1/snapshots/{id}/image` | 按需读取图片本体 |
| DELETE | `/api/v1/snapshots/{id}` | 删除截图 |

## 七之补、截图存在哪里 / 怎么查看

截图**不在硬盘上，直接存在 MySQL 里**：

- 库表：`industrial` 库 → `alarm_snapshots` 表 → `image` 列（MEDIUMBLOB）
- 前端查看：`http://localhost:5173/snapshots`（侧边栏「告警截图」）
- 接口查看：`http://127.0.0.1:18000/api/v1/snapshots`
- 单张下载：`http://127.0.0.1:18000/api/v1/snapshots/{id}/image`

清理截图（命令行，默认预览，需显式确认）：

```bash
cd backend
python clear_snapshots.py                  # 预览
python clear_snapshots.py --yes            # 确认清理截图
python clear_snapshots.py --yes --with-alarms   # 连告警记录一起清理
```

> 用 `mysql` 命令行查中文会显示成 `?`，那是 CLI 自身字符集的问题，不是数据损坏。


## 八、为什么列表接口不返回图片

如果列表直接返回 BLOB，一次查 50 条就会传输约 **15MB** JSON，前端会直接卡死。

所以列表只返回元数据，图片通过独立的 `/image` 接口按需加载，并带 `Cache-Control` 让浏览器复用。

## 九、推理后端切换（PyTorch ⇄ ONNX）

### 一句话切换

配置统一在 `ai-service/.env`（模板见 `.env.example`），改一行即可：

```bash
cp ai-service/.env.example ai-service/.env    # 首次生成

# .env 内：
#   有 GPU 的开发机   →  YOLO_WEIGHTS=models/yolov8n-pose.pt
#   无 GPU 的部署机   →  YOLO_WEIGHTS=models/yolov8n-pose.onnx
```

也可以命令行临时覆盖，不改文件：

```bash
YOLO_WEIGHTS=models/yolov8n-pose.onnx ./run.sh
```

`INFERENCE_BACKEND=auto` 会按文件扩展名自动判断用哪个框架，无需额外配置。

### 为什么自己实现 ONNX 后端

代码在 `ai-service/onnx_backend.py`，没有直接用 ultralytics 加载 `.onnx`，原因有三：

| 原因 | 说明 |
|---|---|
| **部署体积** | PyTorch 运行时 2~3GB，onnxruntime 只有几十 MB |
| **可控性** | ultralytics 内部固定创建 ORT 会话，**无法从外部设置线程数** |
| **可审计** | letterbox / 解码 / NMS 全部显式写出，现场可逐段排查 |

第二条的实际收益实测很明显 —— 同一台机器、同一个 ONNX 模型：

| 配置 | 单帧耗时 |
|---|---|
| 未控制线程（自动） | 117 ms |
| `ONNX_NUM_THREADS=4` | **45 ms** |

**仅靠线程数控制就快了 2.6 倍**，这就是必须自研后端的原因。

### 正确性怎么保证

自己写预处理和后处理，最大的风险是"能跑出结果但结果是错的"。所以做了两级验证：

**1. 与 ultralytics 逐项比对**（用同一张冻结帧，避免画面变化干扰）

| 指标 | 结果 |
|---|---|
| 检出数量 | 9 vs 9 ✔ |
| IoU 匹配质量 | 0.936 ~ 0.997（全部唯一匹配同一目标）✔ |
| 检测框最大偏差 | 8.7 px（1920 宽画面，约 0.45%） |
| 关键点最大偏差 | 26.5 px（约 1.4%） |

偏差来源是 **ONNX 导出时 Conv+BN 被融合成单个算子**，而 PyTorch 推理路径分开计算。属于预期的数值差异，不是实现错误。

**2. 决策等价性验证**（真正的验收标准）

绝对像素相等不是必须的 —— 睡岗判定依赖的是关键点之间的**几何比例**，微小绝对偏差会被比例运算抵消。所以真正要比的是"最终判定"：

| 目标 | 姿态（ultralytics / ONNX） | 睡姿判定 | 一致 |
|---|---|---|---|
| #0 | standing / standing | False / False | ✔ |
| #1 | standing / standing | False / False | ✔ |
| #2 | sitting / sitting | False / False | ✔ |
| … | … | … | ✔ |
| **合计** | **9 个目标，0 分歧** | | **✔** |

### 部署自检工具

交付到现场后，第一件事是确认"实际跑的是什么、多快"，而不是等服务起来才发现"以为在用 GPU，其实跑在 CPU"。

```bash
cd ai-service
python check_backend.py                                    # 检查当前配置
python check_backend.py --weights models/yolov8n-pose.onnx --num-threads 4
python check_backend.py --providers CPUExecutionProvider   # 纯 CPU 部署
```

输出示例（ONNX + CPU）：

```
  模型文件    : models/yolov8n-pose.onnx
  框架        : onnxruntime
  ORT 版本    : 1.24.4
  请求提供者  : ['CPUExecutionProvider']
  实际提供者  : ['CPUExecutionProvider']
  线程数      : 4

  推理耗时（10 次，已预热）
    平均   45.07 ms   P50   44.97   P95   47.14   最大   47.66

  负载估算（5 路 × 4fps = 20 次/秒）
    按 P95 计算每秒需要 0.94 个核心的算力
    ⚠️ 超过单核的 70%，CPU 部署建议调小 DETECT_FPS 或换更强的机器
```

它还会主动检测一个最容易踩的坑：**请求了 GPU 提供者却实际跑在 CPU 上**（版本不匹配时会静默降级），直接报错并以非 0 退出码返回，可直接用于部署脚本的卡点。

### 部署到无 GPU 的工控机

```bash
# 1. 只装精简依赖（不装 PyTorch，省 2~3GB）
pip install -r ai-service/requirements-onnx.txt

# 2. 拷贝 ONNX 模型（不通过 pip 分发）
cp ai-service/models/yolov8n-pose.onnx /目标机/ai-service/models/

# 3. 配置 .env
YOLO_WEIGHTS=models/yolov8n-pose.onnx
ONNX_PROVIDERS=CPUExecutionProvider
ONNX_NUM_THREADS=4          # 按部署机物理核心数调整
DETECT_FPS=2                # CPU 算力有限时调小

# 4. 自检
python ai-service/check_backend.py

# 5. 启动
./run.sh
```

### 关键配置项

| 变量 | 默认 | 说明 |
|---|---|---|
| `INFERENCE_BACKEND` | auto | auto / pytorch / onnx |
| `YOLO_WEIGHTS` | models/yolov8n-pose.pt | 换文件即换后端 |
| `ONNX_NUM_THREADS` | 空（自动） | **CPU 部署最关键参数**，建议设为物理核心数 |
| `ONNX_PROVIDERS` | 空（自动） | 纯 CPU 部署建议显式写 `CPUExecutionProvider`，日志更干净 |
| `YOLO_IMGSZ` | 640 | 调小省算力，小目标精度下降 |
| `YOLO_CONF` | 0.35 | 调高漏检增多，调低误检增多 |

### ⚠️ ONNX GPU 的坑

ONNX Runtime 的 CUDA 提供者是**针对特定 CUDA 大版本编译**的。本项目在开发机上实测：

```
libonnxruntime_providers_cuda.so 需要： libcublasLt.so.12 / libcublas.so.12   ← CUDA 12
本机实际拥有：                          libcublas.so.13 / libcublasLt.so.13   ← CUDA 13
```

不匹配的后果是 **静默回退 CPU**（程序不报错，只是慢）。部署前务必用 `check_backend.py` 确认 `实际提供者` 里真的有 CUDA。若要修复需补装：

```bash
pip install nvidia-cublas-cu12 nvidia-cufft-cu12 nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12
```

另外 `onnx_backend.py` 里的 `usable_providers()` 做了**共享库预加载探测**：onnxruntime 只要看到 `.so` 文件存在就报告"CUDA 可用"，但那个 `.so` 本身还依赖外部 CUDA 库；缺失时它照样报告可用，建会话时才失败并打印一大段红字报错。预先用 `ctypes` 试加载一次就能把不可用的提供者排除掉，让启动日志干净且准确 —— 现场看到红字报错很容易被误判成程序有 bug。

## 十、ONNX 模型导出

### 导出

```bash
cd ai-service
python pt2onnx.py                      # 默认 imgsz=640
python pt2onnx.py --imgsz 960          # 换输入尺寸
python pt2onnx.py --no-benchmark       # 只导出+校验
```

脚本会做四件事：**导出 → 打印模型结构 → 正确性校验 → 性能对比**。

其中**正确性校验最关键**：模型"能跑出结果"不等于"结果是对的"。常见坑包括 opset 选错导致算子被近似、dynamic 轴设错导致 batch 变化时崩溃、后处理解码与训练时不一致导致框整体偏移。脚本会把 PyTorch 和 ONNX 在同一张图上跑一遍，逐项比对检测框与关键点，超容差就直接报错退出。

### 防止 ultralytics 破坏环境

ultralytics 默认会"自动补装"缺失依赖（`AutoUpdate`）。实测它把支持 GPU 的 `onnxruntime-gpu` **覆盖成 CPU-only 的 `onnxruntime`**，导致 ONNX 静默退回 CPU。

触发条件很隐蔽：它在 `device=cpu` 时检查的是 `onnxruntime` 这个包名，而系统装的是 `onnxruntime-gpu`，于是它认为"缺依赖"就动手安装。

已做双重防护：
1. `run.sh` 和 `stream_puller.py` 中设置 `YOLO_AUTOINSTALL=false`
2. `conda env config vars set YOLO_AUTOINSTALL=false -n yolo_opt` —— **环境级永久生效**，保护所有 Python 进程，包括直接 `import ultralytics` 的脚本

## 十一、运行指标：推理耗时 与 推流耗时

### 两类耗时的定义

| 指标 | 含义 |
|---|---|
| **推理耗时** | 单帧从送进模型到拿到结果的耗时，细分为预处理 / 网络前向 / 后处理 |
| **推流耗时** | FFmpeg 进程启动 → 该路流真正出现在 ZLMediaKit 中可播放的耗时 |

推流耗时的定义很关键：**FFmpeg 进程起来了不等于流可用**，还要等 RTSP 握手、等到第一个关键帧（受 GOP 大小影响），ZLMediaKit 才会真正建流。所以用"流在 ZLMediaKit 中出现"作为终点才准确。这个值直接决定"重启后多久能重新看到画面"。

### 为什么要看 P95 而不是只看平均值

工业现场关心**最差情况**。平均 5ms 但偶尔 200ms 的抖动，画面会一顿一顿，值班人员看得出来。所以指标同时记录 P50 / P95 / 最大值：

- P95 = 95% 的帧都快于这个值，用来暴露长尾抖动
- 预处理慢 → 输入尺寸或 letterbox 有问题
- 网络前向慢 → 才需要考虑换小模型或上 TensorRT

### 查看方式

前端「视频监控」页底部会实时显示当前摄像头的指标；接口：

```bash
curl http://127.0.0.1:18000/api/v1/metrics
```

指标只放内存不落库：它是高频刷新的瞬时观测值，落库只会把数据库塞满历史垃圾。需要长期趋势应该接 Prometheus + Grafana。

### 相关配置

| 变量 | 默认 | 说明 |
|---|---|---|
| `METRICS_REPORT_SEC` | 5 | AI 服务上报指标的间隔（秒） |
| `YOLO_WEIGHTS` | models/yolov8n-pose.pt | 权重路径，可指向 .onnx |
| `YOLO_IMGSZ` | 1280 | 输入尺寸。**决定召回率的最主要参数** |
| `YOLO_CONF` | 0.35 | 置信度阈值 |
| `YOLO_IOU` | 0.85 | NMS 的 IoU 阈值（旧版硬编码 0.45，外部无法调整） |
| `MAX_REPORT_DETECTIONS` | 64 | 单帧最多上报/绘制的框数（旧版硬编码 20） |
| `YOLO_AUTOINSTALL` | false | 禁止 ultralytics 自动装包 |

> ⚠️ **人数检不全（后排的人没有框）优先查 `YOLO_IMGSZ`，不要先降 `YOLO_CONF`**
> —— 实测把 conf 降到 0.15 只会制造重复框和误检。
> 完整实测数据、根因分析和调参方法见 **[detection-recall-tuning.md](detection-recall-tuning.md)**。

### 指标发现的真实问题：首帧尖峰

加上指标后立刻暴露了一个隐蔽问题。**未做模型预热**时的实测数据：

| 摄像头 | 平均 | 最大 |
|---|---|---|
| cam_01 | 14.19 ms | **763 ms** |
| cam_03 | 18.44 ms | **1191 ms** |
| cam_02 | 6.37 ms | 22 ms |

cam_01/cam_03 出现 700~1200ms 的尖峰。原因是**第一次推理要做 CUDA 上下文初始化、显存分配、计算图优化，实测要 1.3 秒**；5 路摄像头线程同时抢同一把推理锁，先拿到的把其他几路一起拖住。

修复：在启动摄像头线程**之前**先跑一次预热，把一次性开销提前消化。

| 摄像头 | 平均 | 最大 |
|---|---|---|
| cam_01 | 6.35 ms | **32 ms** |
| cam_02 | 5.88 ms | 22 ms |
| cam_03 | 6.20 ms | 23 ms |
| cam_04 | 6.09 ms | 24 ms |

尖峰消除，四路指标趋于一致。启动日志会打印：

```
模型预热完成，耗时 1.30s（一次性开销，已提前消化）
```

> 这就是耗时指标的实际价值：只看"平均 6ms"永远发现不了首帧卡 1 秒的问题。

### 推流耗时的测量精度

该指标靠轮询 ZLMediaKit 得到，所以**轮询间隔直接决定分辨率**。间隔设成 2 秒时，所有结果都会显示成近似 2000ms —— 那是量化误差，不是真实耗时。默认用 **0.5 秒**，把分辨率压到 500ms 以内。

另外，只在**真正的"从无到有"**（流从不在线变为在线）时才记录。因为 ZLMediaKit 在推流者断开后不会立刻销毁流，直接判断"流存在"会在重启时测出接近 0 的假值。

## 十二、现场调参建议
1. **误报多**（把正常动作判成睡岗）：调大 `SLEEPING_THRESHOLD_SEC`，或调小 `STILL_MOTION_THRESHOLD`
2. **漏报**（真睡了不报）：调小 `SLEEPING_THRESHOLD_SEC`，或调大 `STILL_MOTION_THRESHOLD`
3. **GPU 占用高**：调小 `DETECT_FPS`（行为判定是秒级事件，2fps 通常够用）
4. **离岗误报**：给摄像头配置 `roi`（归一化多边形），只在岗位区域内统计人数

