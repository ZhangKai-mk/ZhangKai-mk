# trt-cpp —— TensorRT 引擎推理库（C++）

> 把 `/usr/bin/trtexec` 建好的 `.engine` 交给 C++ 执行，再接回项目的 Python 推理管线。
> 方案与实测数据见 `docs/tensorrt-engine-inference.md`。

---

## 1. 为什么需要它（不是"为了用 C++ 而用 C++"）

引擎文件带着**构建它的 TensorRT 的序列化版本号**，跑它的运行时必须与之相同。本机实测：

| 组件 | 版本 | 能否读 `trtexec` 建的引擎 |
|---|---|---|
| `/usr/bin/trtexec` | TRT 11.2（序列化 243） | —（它是构建方） |
| `/usr/lib/x86_64-linux-gnu/libnvinfer.so.11.2.1` | 11.2.1 | ✅ **能** |
| conda 环境里的 python `tensorrt` | 11.3（序列化 244） | ❌ 不能，报 `Version tag does not match` |

也就是说：**你已经用 trtexec 建好的引擎，Python 打不开，C++ 能直接打开。**
本项目又只有 Python 服务，所以用一个 C++ 动态库把"前向"这一段补上：

```
Python（letterbox/解码/NMS/睡岗判定）
   │  ctypes，只传设备指针（torch 张量的 data_ptr）
   ▼
libtrt_pose.so（libnvinfer 11.2 = 与 trtexec 配套）
   │  enqueueV3
   ▼
yolov8n-pose_fp16.engine
```

**C++ 侧只做前向**，不做任何图像处理。这样 ONNX（Python/onnxruntime）与 TensorRT（C++）
共用同一份预处理与解码，"换后端判定结果是否一致"的对比结论才可信。

---

## 2. 环境要求

```bash
sudo apt install libnvinfer-dev libnvinfer-headers-dev   # TRT 头文件与库
# CUDA Toolkit（只需要 runtime，不用 nvcc）
```

本机实际环境（已验证）：
- TensorRT 11.2.1.2**+cuda13.3**（`dpkg -l | grep nvinfer`）
- 头文件 `/usr/include/x86_64-linux-gnu/NvInfer.h`（注意是多架构前缀目录）
- CUDA 13.3 运行时 `/usr/local/cuda-13.3/lib64/libcudart.so`
- g++ 15.2 / CMake 4.4

---

## 3. 构建

```bash
cd ai-service/trt-cpp
./build.sh                 # 环境自检 + 配置 + 编译
```

产物：
| 文件 | 用途 |
|---|---|
| `build/libtrt_pose.so` | 推理库，Python 侧 ctypes 加载（`tensorrt_backend.py` 会自动找到） |
| `build/trt_pose_bench` | 纯 C++ 基准/体检工具，不依赖 Python |
| `build/test_trt_pose` | 断言式测试（26 项） |

手工构建同样可以：
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

---

## 4. 用法

### 4.1 纯 C++：体检一个引擎

```bash
./build/trt_pose_bench --engine ../../models/change/yolov8n-pose_fp16.engine --rounds 60
```
会打印：头文件/运行库版本、I/O 形状与 dtype、是否动态形状、纯网络耗时（CUDA event）、
输出是否全零/全有限。**输出全零是量化坏掉的典型症状**（能跑、能出形状，但永远不报警），
所以这是第一步要看的。

### 4.2 跑测试

```bash
./build/test_trt_pose ../../models/change/yolov8n-pose_fp32.engine
```
或 `cd build && ctest --output-on-failure`。

### 4.3 接到项目里

```ini
# ai-service/.env
INFERENCE_BACKEND=tensorrt
YOLO_WEIGHTS=models/change/yolov8n-pose_fp16.engine
```
```bash
cd ai-service && python check_backend.py
```
`INFERENCE_BACKEND=auto` 也会识别 `.engine`（按扩展名分派），两种写法等价。

### 4.4 列出/检查引擎

```bash
cd ai-service && python tensorrt_backend.py --list
```

---

## 5. 接口（C ABI）

见 `include/trt_pose_engine.h`。核心四个：

| 函数 | 说明 |
|---|---|
| `trt_pose_create(path, err, cap)` | 反序列化 + 建执行上下文；失败时 `err` 里带当前 libnvinfer 版本 |
| `trt_pose_input_info` / `trt_pose_output_info` | 读形状/类型（校验的关键依据） |
| `trt_pose_infer(handle, in_dev, out_dev, stream, err, cap)` | 执行前向；**内部有互斥锁** |
| `trt_pose_destroy` | 释放（传 NULL 安全） |

设计约束（改动前请先读）：
- `in_dev`/`out_dev` 是**设备指针**，调用方负责准备显存与同步（本项目用 torch 张量提供）。
- `trt_pose_infer` 内部有锁：TensorRT 执行上下文**不是线程安全的**，而项目 5 路摄像头
  是多线程共用同一个 detector。锁必须在这一层，不能指望调用方记得加。
- 本库**不做图像处理**。加解码/NMS 到这里会让 Python 与 C++ 各有一份实现，
  两个后端的判定就不再可比。

---

## 6. 已实测（RTX 5070 Laptop，TRT 11.2，imgsz 640）

| 引擎 | 体积 | 输入 | 纯网络 P50 | trtexec 口径（对照） |
|---|---|---|---|---|
| `yolov8n-pose_fp32.engine` | 13.75 MB | float32 | **1.194 ms** | 1.164 ms |
| `yolov8n-pose_fp16.engine` | 8.28 MB | **float16** | **0.518 ms** | 0.478 ms |

端到端（含 Python letterbox + 解码 + NMS，1920×1080 输入）：**4.4 ms/帧**，
其中约 3.9 ms 是 CPU 侧的预处理与后处理 —— 引擎本身已经不是瓶颈了。

⚠️ 如果体检时看到 `Using an engine plan file across different models of devices...`，
说明引擎是在**别的设备/驱动环境**下构建的，性能可能受损，建议在本机用 trtexec 重建。

---

## 7. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `Version tag does not match ... 244 vs 243` | 引擎是 python tensorrt 11.3 建的，本库是 11.2 | 用 `trtexec` 重建引擎（`change/quant_export.py --mode engine`） |
| `find_package` 找不到 TensorRT | 官方没提供 CMake config，头文件在多架构目录 | 已改为手工 `find_path/find_library`，一般无需处理；特殊路径用 `-DTENSORRT_ROOT=` |
| 运行时加载到 11.3 的同名库 | 两套 `libnvinfer.so.11` 共存，`RUNPATH` 受 `LD_LIBRARY_PATH` 影响 | 已用 `DT_RPATH`（`--disable-new-dtags`）把系统目录放在最前 |
| 报形状不符 | `.env` 的 `YOLO_IMGSZ` 与引擎输入不符 | 引擎形状编译期固定，Python 侧已按引擎值执行并提示 |
| 换机器后引擎报错 | 引擎与 GPU 型号强绑定 | 在新机器重建 |
