# 用 ONNX 模型与 TensorRT 引擎做推理（三条路径 + 实测数据）

> 面向"我要用自己导出的模型跑推理/做测试"这个诉求。
> 代码：`ai-service/tensorrt_backend.py`（后端）、`ai-service/trt-cpp/`（C++ 库与工具）
> 相关：`docs/model-quantization-benchmark.md`（量化产物怎么来）、`ai-service/trt-cpp/README.md`（C++ 侧细节）

---

## 1. 结论速览（先看这段）

1. **切后端只需要改 `.env` 两行**，因为三个后端都收口在
   `detector.create_detector()`：`.pt` → PyTorch、`.onnx` → onnxruntime、`.engine` → TensorRT(C++)。
2. **ONNX 在 CPU 上能直接跑**（`models/yolov8n-pose.onnx` 或 `models/change/quant/*.onnx`），
   无需任何额外构建。
3. **TensorRT 引擎必须用 C++ 跑**。原因是版本配套：

   | 组件 | 版本 | 读 `trtexec` 建的引擎 |
   |---|---|---|
   | `/usr/bin/trtexec` | TRT 11.2（序列化 243） | —（构建方） |
   | `libnvinfer.so.11.2.1`（系统） | 11.2.1 | ✅ 能 |
   | python `tensorrt`（conda） | 11.3（序列化 244） | ❌ 不能（`Version tag does not match`） |

   所以本项目用 `ai-service/trt-cpp` 里的 `libtrt_pose.so` 执行前向，
   Python 只负责前后处理 —— 既用上了你已有的引擎，又保证与 ONNX 后端的判定可比。
4. **实测：fp16 引擎与 fp32 ONNX 在 20 张真实帧上决策等价**
   （检出 176 vs 176、睡岗判定一致 100%、关键点误差 0.0017）。

---

## 2. 三条路径怎么选

| 场景 | 配置 | 实测耗时/帧 | 说明 |
|---|---|---|---|
| 无 GPU 部署（工控机） | `INFERENCE_BACKEND=onnx` + `.onnx` | 45 ms（imgsz 640/4 线程） | 最省事，不需要编译任何东西 |
| 有 GPU、要最稳 | `INFERENCE_BACKEND=pytorch` + `.pt` | 约 3 ms | 现状（ultralytics） |
| 有 GPU、要最低延迟/做算法测试 | `INFERENCE_BACKEND=tensorrt` + `.engine` | **0.52 ms**（纯网络） | 需先建引擎 + 编译 C++ 库 |

---

## 3. 快速开始

### 3.1 用 ONNX（不需要编译）

```bash
cd ai-service
python check_backend.py --weights models/yolov8n-pose.onnx --backend onnx \
                        --providers CPUExecutionProvider --imgsz 640 --num-threads 4
```
要用起来就写进 `.env`：
```ini
INFERENCE_BACKEND=onnx
YOLO_WEIGHTS=models/yolov8n-pose.onnx
ONNX_PROVIDERS=CPUExecutionProvider
ONNX_NUM_THREADS=4
YOLO_IMGSZ=640        # ⚠️ CPU 上 1280 要 252ms/帧，5 路 4fps 需要 5.2 核，跑不动
```

### 3.2 用 TensorRT 引擎（三步）

```bash
# ① 建 C++ 推理库（一次性）
cd ai-service/trt-cpp && ./build.sh

# ② 确认已有的引擎能被读出来（trtexec 建的那两个直接可用）
cd .. && python tensorrt_backend.py --list

# ③ 接入项目
#    .env:
#      INFERENCE_BACKEND=tensorrt
#      YOLO_WEIGHTS=models/change/yolov8n-pose_fp16.engine
python check_backend.py
```

`.env` 里 `INFERENCE_BACKEND=auto` 也会按扩展名自动选到 TensorRT，两种写法等价。

### 3.3 引擎从哪来

| 引擎 | 来源 | 备注 |
|---|---|---|
| `models/change/yolov8n-pose_fp32.engine` | 已存在 | 13.75 MB，输入 float32，1.19 ms |
| `models/change/yolov8n-pose_fp16.engine` | 已存在 | 8.28 MB，输入 **float16**，0.52 ms，推荐 |
| 想重建/做新精度 | `cd ai-service/change && python quant_export.py --mode engine --engine-source <源.onnx>` | 内部调 `/usr/bin/trtexec` |

⚠️ **不要用 python `tensorrt` 建引擎给本项目用**（序列化版本 244，C++ 侧 11.2 读不了）。
建引擎与跑引擎必须是同一套运行时。

---

## 4. 实测数据（2026-09-23，RTX 5070 Laptop / i9，imgsz 640）

### 4.1 纯网络耗时

| 目标 | 执行方式 | P50 ms | P95 ms | 输入 dtype |
|---|---|---|---|---|
| `yolov8n-pose.onnx`（fp32） | onnxruntime CPU/4 线程 | 45.0 | 49.8 | float32 |
| `yolov8n-pose_fp16_io-fp32.onnx` | onnxruntime CPU/4 线程 | 45.7 | 49.8 | float32 |
| `yolov8n-pose_int8_dynamic.onnx` | onnxruntime CPU/4 线程 | 41.1 | 45.7 | float32 |
| `yolov8n-pose_fp32.engine` | **C++ / libnvinfer 11.2** | **1.194** | 1.201 | float32 |
| `yolov8n-pose_fp16.engine` | **C++ / libnvinfer 11.2** | **0.518** | 0.557 | float16 |

> 引擎两行与 `docs/model-quantization-benchmark.md` 里 trtexec 的 1.164 / 0.478 ms 基本一致
> → 说明 C++ 这条路跑的是**同一个引擎、同样的性能**，不是另一套实现。

### 4.2 端到端（含 Python letterbox + 解码 + NMS）

`check_backend.py` 用 1920×1080 合成帧测：**4.4 ms/帧**（fp16 引擎）。
其中引擎只占 0.5 ms，剩下约 3.9 ms 是 CPU 侧的预处理与后处理 —— 换更高分辨率的引擎
收益有限，瓶颈已经转移到 Python 侧。

### 4.3 决策等价性（本项目真正的验收口径）

`output3` 第 300~319 帧（20 张，有人物），conf 0.35 / IoU 0.85 / imgsz 640：

```
>> python check_backend.py --weights models/change/yolov8n-pose_fp16.engine --backend tensorrt \
     --imgsz 640 --compare --reference models/yolov8n-pose.onnx \
     --compare-dir ../output3 --compare-start 300 --compare-limit 20

  检出        : 参考 176，本后端 176
  配对        : 174/176 = 98.9%（IoU ≥ 0.5）
  关键点误差  : 0.0017（平均欧氏误差 / 框对角线）
  姿态标签一致: 173/174 = 99.4%
  睡岗判定一致: 174/174 = 100.0%
  ✔ 决策等价（睡岗判定一致率 ≥ 95%）
```

---

## 5. 自检与测试命令（可复用）

```bash
cd ai-service
export PATH=/home/eden/miniforge3/envs/yolo_opt/bin:$PATH

# 后端体检（读 .env，或命令行覆盖）
python check_backend.py --weights models/change/yolov8n-pose_fp16.engine --backend tensorrt

# 与 ONNX 比"决策是否等价"（真实帧才有说服力）
python check_backend.py --weights <被测> --backend tensorrt --imgsz 640 \
     --compare --reference models/yolov8n-pose.onnx \
     --compare-dir ../output3 --compare-start 300 --compare-limit 20

# 引擎能不能被本机运行时读
python tensorrt_backend.py --list

# C++ 侧：体检 + 断言测试
ai-service/trt-cpp/build/trt_pose_bench --engine models/change/yolov8n-pose_fp16.engine --rounds 60
ai-service/trt-cpp/build/test_trt_pose models/change/yolov8n-pose_fp32.engine
```

---

## 6. 六个实测踩到的坑

1. **引擎与运行时的版本必须一致**（本文核心）。
   trtexec 11.2 建的引擎 python 11.3 读不了，反之亦然。判断标准只有一个：
   *跑引擎的运行时 == 建引擎的运行时*。报错文本是
   `Serialization assertion stdVersionRead == kSERIALIZATION_VERSION failed`。
2. **两套 `libnvinfer.so.11` 共存**（系统的 11.2 与 conda 的 11.3，soname 相同）。
   链接期用 `DT_RPATH`（`--disable-new-dtags`）把系统目录排在 `LD_LIBRARY_PATH` **之前**，
   否则在 conda 环境里跑会静默加载到 11.3 那份。
3. **`.env` 的 `YOLO_IMGSZ` 对引擎无效**。引擎输入形状是编译期固定的，
   Python 侧已改为"以引擎为准"并打警告 —— 否则会出现"改了配置却毫无变化"的假象。
4. **fp16 引擎的输入输出是 float16**（trtexec 从 fp16 ONNX 建的）。
   喂 float32 会执行失败；Python 侧按引擎声明自动转换，C++ 侧由调用方负责。
5. **TensorRT 执行上下文不是线程安全的**，而项目 5 路摄像头是多线程共用一个 detector。
   锁放在 C++ 库内部（`trt_pose_infer`），不依赖调用方记得加。
6. **引擎与 GPU 型号强绑定**，换机器必须重建。
   若体检时看到 `Using an engine plan file across different models of devices...`，
   说明引擎是在别的设备/驱动环境下构建的，建议本机重建。
7. **别只看形状和耗时**。量化坏掉的引擎会正常加载、正常输出形状，但分数行全 0
   → 永远不报警。`trt_pose_bench` 会检查"输出是否全零"，这是发现该类故障最快的手段。

---

## 7. 文件清单

| 文件 | 说明 |
|---|---|
| `ai-service/tensorrt_backend.py` | Python 后端（ctypes 调 C++），提供 `TensorRTPoseBackend` |
| `ai-service/trt-cpp/include/trt_pose_engine.h` | C ABI 接口定义 |
| `ai-service/trt-cpp/src/trt_pose_engine.cpp` | 反序列化 + I/O 描述 + `enqueueV3`（含互斥锁） |
| `ai-service/trt-cpp/src/trt_pose_bench.cpp` | 纯 C++ 体检/基准工具 |
| `ai-service/trt-cpp/tests/test_trt_pose.cpp` | 26 项断言测试 |
| `ai-service/trt-cpp/build.sh` | 环境自检 + 构建 |
| `ai-service/check_backend.py` | **新增** `--compare-dir` 真实帧对比（`_compare_on_frames`） |
| `ai-service/onnx_backend.py` | **改动**：抽出 `_run()`（唯一的前向入口）与 `_resolve_output_shape()`（与框架无关的通道校验） |
| `ai-service/detector.py` | **改动**：`create_detector` 新增 `tensorrt` 分支，`auto` 识别 `.engine` |

---

## 8. 还没做的（可选后续）

- `change/quant_speed.py` 的引擎测速仍走 `trtexec --exportTimes`（离线口径）。
  现在有了 C++ 路径，可以加一种"引擎计时口径"直接在进程内测 —— 好处是不用再
  用 blob 文件搬运输入输出。**但两种口径不要混在一张表里比**（设备/包含范围不同）。
- INT8 引擎：QDQ ONNX → trtexec 可建，但按 `model-quantization-benchmark.md` 的结论，
  朴素 INT8 会让检出归零（须排除 Pose 头），用之前务必先跑决策等价性对比。
- `YOLO_IMGSZ` 与引擎尺寸的自动对齐（目前是提示 + 以引擎为准，不做自动重建）。
