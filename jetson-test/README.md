# jetson-test —— 在 Jetson 上测「yolov8n-pose 未量化 vs 转换后 vs INT8」的精度与速度

> 本目录是从 `ai-service/change/`（开发机上的量化测试台）**拷出来的一份 Jetson 专用副本**，
> 目的：**不改动原项目代码**，把板上要跑的东西集中在一个目录里，方便整体拷上板、结果也独立存放。
>
> **布局**：推荐与 `ai-service/` 同级（即 `<项目根>/jetson-test/` 与 `<项目根>/ai-service/`）。
> 即使你把文件摊平放在项目根目录（比如 `~/zk/*.py` 跟 `~/zk/ai-service/` 混在一起）也能自动识别 ——
> 路径解析统一在 `_paths.py`（用"里面有没有 `detector.py`"判定）。
> 实在特殊可用 `export AI_SERVICE_DIR=/path/to/ai-service` 手动指定。
> 跑 `python3 jetson_bench.py env` 会直接把实际用的路径打印出来，布局有疑问先看它。
>
> 配套方案文档：`docs/jetson-deployment.md`；开发机上的完整测试台：`ai-service/change/`。

---

## 0. 一句话回答三个常见疑问

| 疑问 | 答案 |
|---|---|
| **要不要把整个项目拷上板？** | 不要。整个仓库 13G，其中 5.7G 是 x86_64 的 conda 环境（板上是废文件）、1.5G 是训练/评测产物。**按清单拷**（见 §1）。 |
| **只拷后端 + AI 服务够吗？** | 不够。除运行时代码外还要：`tools` 里的 `schema.sql`、`deploy/`、以及**模型 ONNX**。而且**要把本目录一起拷过去**——否则板上没法测量化。 |
| **项目里已经有测试脚本了吗？** | 有，而且是完整的一套（`ai-service/change/`）。`ai-service/check_backend.py` 是「后端自检 + 一致性对比」，**不是**量化精度/速度测试脚本；量化的那套就是本目录。 |

---

## 1. 搬什么上板

> ⚠️ **这一步必须在「开发机」上执行**（要拷的数据在开发机）。
> 在板子上执行是无效的：`./` 指的是板子自己的当前目录，源数据根本不在那儿。
>
> ⚠️ 示例里的 `192.168.1.50` 是**占位符**，必须换成板子的真实 IP；
> 也别把 `#` 注释写在同一行 —— bash 里反引号 `` ` `` 是命令替换（不是注释），
> `<` `>` 是重定向符，都会让命令以看不懂的方式失败。

**① 查板子的 IP**：在**板子**的终端里执行（已经 SSH 上去了就顺手能拿到）

```bash
echo $SSH_CONNECTION     # 输出 4 个字段，第 3 个就是板子的 IP
hostname -I
```

**② 回到开发机**，填 IP 后执行拷贝：

```bash
cd ~/ShiXun/project1-1
JETSON=nvidia@192.168.1.50        # ← 换成板子的真实 IP

rsync -av --progress \
  --exclude='yolo_opt/' \
  --exclude='.git/' \
  --exclude='__pycache__/' \
  --exclude='frontend/' \
  --exclude='backend/' \
  --exclude='ai-service/runs/' \
  --exclude='ai-service/change/' \
  --exclude='ai-service/models/' \
  --exclude='models/' \
  --exclude='runs/' \
  --exclude='weights/' \
  --exclude='output3/' \
  --exclude='*.pt' --exclude='*.engine' --exclude='*.npz' \
  ./  "$JETSON:~/industrial/"
```

每个排除项的理由：

| 排除 | 为什么 |
|---|---|
| `yolo_opt/` | 5.7G 的 **x86_64** conda 环境，板上是废文件 |
| `frontend/` | 前端不上板（板上只跑 AI 服务 + 后端） |
| `backend/` | Python 后端不上板（用了 `asyncio.to_thread`，py3.8 跑不了；板上只有 C++ 版） |
| `ai-service/runs/`、`runs/`、`output3/` | 训练/评测产物，共 400M+；评测图单独挑几十张即可 |
| `ai-service/models/`、`models/`、`weights/` | 657M，板上只要 2~3 个 `.onnx`，单独补 |
| `ai-service/change/` | 训练脚本 + 开发机实验产物；板上量化用本目录 |
| `*.pt` / `*.engine` | `.pt` 板端不需要；**引擎必须板上重建**，拷过去也读不了 |
| `*.npz` | `calib.npz` 468MB，板上用图片现生成更省事 |

**③ 单独补两样真正需要的**

> ⚠️ **先建目录，否则这一步必失败。** `ai-service/models/` 正好在排除清单里，
> 而 **rsync 只会创建目标路径的最后一段，不会创建中间缺失的父目录**
> （板上的 rsync 3.1.3 也没有 `--mkpath`，那是 3.2.3 才有的）。
> 典型报错：`rsync: mkdir ".../ai-service/models/change" failed: No such file or directory (2)`
>
> ```bash
> ssh "$JETSON" 'mkdir -p ~/industrial/ai-service/models/change ~/industrial/jetson-data'
> ```

```bash
# fp32 基线 ONNX（静态 1x3x640x640 那份）
rsync -av --progress ai-service/models/change/yolov8n-pose.onnx \
    "$JETSON:~/industrial/ai-service/models/change/"

# 评测图片（你自己的数据集，20~50 张即可；不需要标注）
rsync -av --progress ~/你的图片目录/ "$JETSON:~/industrial/jetson-data/"
```

也可以用 `--rsync-path` 让远端"先建目录再 rsync"，一步到位（任何 rsync 版本都支持）：

```bash
rsync -av --rsync-path="mkdir -p ~/industrial/ai-service/models/change && rsync" \
    ai-service/models/change/yolov8n-pose.onnx \
    "$JETSON:~/industrial/ai-service/models/change/"
```

> ℹ️ 顺手解释一条常见干扰项：
> `WARNING: connection is not using a post-quantum key exchange algorithm`
> 是**开发机的 OpenSSH 较新**（默认尝试后量子 KEX）、板子的 sshd 较老导致的**提示**，
> **不是错误**，功能不受影响。想静音：`rsync -e "ssh -o LogLevel=ERROR" ...`。

**④ 在开发机上验证（不用切到板子）**

```bash
ssh "$JETSON" 'ls ~/industrial/ && echo "--- jetson-test ---" && ls ~/industrial/jetson-test/'
ssh "$JETSON" 'df -h ~ && du -sh ~/industrial/* | sort -h'    # ★ 必须查：板子可能只有 16G eMMC
```

> 如果第一次是「整包」拷过去的，板上很可能带上了 `yolo_opt/`（5.7G 的 **x86** conda 环境，
> 板上是纯废文件）、`frontend/`、`backend/`、`ai-service/runs/`、`output3/` —— 一共近 7G。
> Xavier NX 通常只有 16G eMMC，**先删掉它们再往下做**：
>
> ```bash
> ssh "$JETSON" 'rm -rf ~/industrial/yolo_opt ~/industrial/frontend ~/industrial/backend \
>     ~/industrial/ai-service/runs ~/industrial/output3'
> ssh "$JETSON" 'df -h ~'    # 确认腾出空间
> ```

**备选：没有 rsync 时用 tar over ssh（等价效果）**

```bash
cd ~/ShiXun/project1-1
JETSON=nvidia@192.168.1.50        # ← 换成板子的真实 IP

tar -C ~/ShiXun/project1-1 -czf - \
  --exclude='./yolo_opt' --exclude='./.git' --exclude='./frontend' --exclude='./backend' \
  --exclude='./ai-service/runs' --exclude='./ai-service/change' --exclude='./ai-service/models' \
  --exclude='./models' --exclude='./runs' --exclude='./weights' --exclude='./output3' \
  --exclude='*.pt' --exclude='*.engine' --exclude='*.npz' . \
  | ssh "$JETSON" 'mkdir -p ~/industrial && tar -xzf - -C ~/industrial'
```

板上最终需要的目录是这些：

| 路径 | 说明 |
|---|---|
| `ai-service/`（除 `runs/`、`change/`） | AI 服务源码 + `tasks/` + **单独补进去的那个基线 ONNX** |
| `jetson-test/` | **本目录**（量化测试包） |
| `backend-cpp/` | 后端源码（板上重编译） |
| `deploy/` | MySQL / ZLMediaKit 的 compose |
| `jetson-data/` | 你的评测图片 |
| ❌ 不要 | `yolo_opt/`、`frontend/`、`backend/`（Python 版）、`ai-service/change/`、`ai-service/runs/`、任何 `.engine` |

---

## 2. 板上装依赖

```bash
# JetPack 5.1.x 是 Ubuntu 20.04 + Python 3.8；Xavier 系列最高就到 JetPack 5.1.x
sudo apt update
sudo apt install python3-opencv python3-numpy python3-pip   # 用 apt 的 OpenCV（带 GStreamer/CUDA）

# ⭐ 用 --user 装到用户目录，**不要用 sudo pip3**：
#   sudo pip 会覆盖 apt 管的 numpy 1.17.4 / cv2 4.2.0，把系统 Python 搞乱。
#   加国内镜像是因为直连 PyPI 在这套网络下极慢。
python3 -m pip install --user -i https://pypi.tuna.tsinghua.edu.cn/simple \
    -r requirements-jetson.txt

# 验证（重点看第二条：apt 的 cv2 与升级后的 numpy 能不能共存）
python3 -c "import onnxruntime, onnx, numpy; print('ORT', onnxruntime.__version__, onnxruntime.get_available_providers()); print('numpy', numpy.__version__)"
python3 -c "import cv2, numpy; print('cv2', cv2.__version__, '| numpy', numpy.__version__)"
```

**如果 pip 报 `Could not find a version that satisfies the requirement onnxruntime`** —— 那是 pip 太老（Ubuntu 20.04 自带 20.0.2），它不认识 PEP 600 的 `manylinux_2_27/2_28_aarch64` 标签，会把 onnxruntime 1.17/1.18 误判成"不适用于本机"。两条路：

```bash
# 路线 A（最省事）：就用 pip 看得见的 1.16.3，requirements 已经放宽到 >=1.16
python3 -m pip install --user -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "numpy>=1.21.6,<2" "onnxruntime==1.16.3" onnx requests

# 路线 B：升级 pip（pip 自己是 py3-none-any，任何版本都能升），然后能装 1.18.1
python3 -m pip install --user -U -i https://pypi.tuna.tsinghua.edu.cn/simple pip
python3 -m pip -V                                    # 确认已是 24.x
python3 -m pip install --user -i https://pypi.tuna.tsinghua.edu.cn/simple \
    -r requirements-jetson.txt
```

实测的 onnxruntime 版本天花板（`aarch64` + `cp38`）：

| 版本 | wheel 平台标签 | 老 pip (20.0.2) | 新 pip (24.x) |
|---|---|---|---|
| ≤1.16.3 | `manylinux_2_17_aarch64.**manylinux2014_aarch64**` | ✅ | ✅ |
| 1.17.0~1.18.1 | `manylinux_2_27_aarch64.manylinux_2_28_aarch64` | ❌ 标签认不出 | ✅ |
| ≥1.19.0 | **没有 aarch64 wheel**（且已放弃 py3.8） | — | — |

> 注：`numpy` 不受这个影响 —— 1.21.6~1.24.4 的 cp38+aarch64 wheel 都带 `manylinux2014_aarch64` 老标签。
> 但 **1.17→1.24 是必须的**：onnxruntime 要求 `numpy>=1.21.6`，而 apt 自带的是 1.17.4。

⚠️ **不要装 torch / ultralytics**：板上不需要（只有 depth 任务和板上训练才要），
而且 aarch64 的 PyPI torch 不带 CUDA，装了也开不了 GPU，却要白占几 GB —— 8GB 版尤其致命。

---

## 3. 四步跑完（在板上）

```bash
cd ~/industrial/jetson-test

# ① 体检：确认 L4T 版本、TRT 版本、trtexec 路径、内存、OpenCV 是否带 GStreamer
python3 jetson_bench.py env

# ② 一条链跑完：量化 → 建引擎 → 测速 → 测精度
#    --images-dir 指向你的图片目录；--image-start 100 让评测集避开校准集（前 100 张）
python3 jetson_bench.py all \
    --base-onnx ../ai-service/models/change/yolov8n-pose.onnx \
    --images-dir ~/industrial/jetson-data --limit 20 --image-start 100

# ③ 看结果 / 出报告
python3 jetson_bench.py report
```

分阶段跑（推荐第一次这样，每步都能单独验证）：

```bash
python3 jetson_bench.py export     # 只做量化（fp16 / INT8 动态 / INT8 静态排除头）
python3 jetson_bench.py engine     # 只用板上的 trtexec 建 fp32 / fp16 / INT8 引擎
python3 jetson_bench.py speed      # 只测速（ORT 口径 + 引擎口径）
python3 jetson_bench.py accuracy   # 只测精度（与 fp32 基线的决策一致率）
```

产出：

| 文件 | 内容 |
|---|---|
| `experiments/jetson_results.csv` | 全部原始指标（追加写，保留历史，可回溯） |
| `experiments/jetson_report.md` | 可直接贴进报告/答辩的 Markdown |
| `experiments/jetson_env.json` | 板子体检结果（报告里的"测试环境"表就是它） |
| `../ai-service/models/change/quant/` | 量化产物与引擎（与开发机同名同结构，方便对照） |

---

## 4. 测什么、跟谁比

| 目标 | 它是什么 | 对照基线 | 想回答的问题 |
|---|---|---|---|
| `base_fp32` | fp32 ONNX（**未量化**） | — | 基准线：板上到底多快 |
| `fp16_onnx` | fp16 权重、**I/O 保持 float32** | base_fp32 | fp16 掉不掉精度、CPU 上有没有收益 |
| `int8_dyn_onnx` | INT8 动态量化（只量化权重） | base_fp32 | 不用校准数据能做到多少 |
| `int8_static_onnx` | INT8 静态量化（QDQ，**排除 Pose 头**） | base_fp32 | INT8 的真实收益与代价 |
| `engine_fp32` / `engine_fp16` / `engine_int8` | 板上 trtexec 建的 TensorRT 引擎 | 同口径引擎 | GPU 上的真实上限 |
| `int8_naive_onnx`（`--with-naive-int8`） | 连 Pose 头一起量化的反例 | base_fp32 | 复现"检出归零"这个坑 |

**精度口径**：和 fp32 基线在**同一批冻结图片**上、用 **IoU 配对**后比较
（不能按 x 排序配对，会把画面里的两个人错配）。核心指标是**决策等价**：

- `sleep_agree` —— 睡岗判定一致率（项目真正用来报警的结论）→ **验收线 ≥ 95%**
- `posture_agree` —— 姿态标签一致率
- `oks50` / `kpt_l2_norm` —— 漂移有多大（描述性，不是通过/不通过的判据）
- `det_match_rate` / `det_count_ratio` —— **INT8 的代价通常是"漏检"而不是"坐标漂移"**，必须同时看

**速度口径**（三种，不可横比）：

| 口径 | 怎么测 | 能和谁比 |
|---|---|---|
| `onnxruntime` | `session.run` 单帧纯网络 | 只和同为 ORT 的比 |
| `tensorrt/trtexec` | trtexec 的 GPU Compute Time | 只和同为引擎的比 |
| `lat_cores_5x4fps` | 按 P95 折算「5 路 × 4fps」的占用 | CPU 口径=核数；GPU 口径=每秒占用毫秒 |

---

## 5. 预期量级（开发机实测，供板上对照）

| 目标 | 体积 | 位宽 | ORT-CPU P50 | OKS@0.5 | 姿态一致 | 睡岗一致 |
|---|---|---|---|---|---|---|
| fp32 ONNX | 12.9MB | 32bit | 35.4ms | — | — | — |
| fp16 ONNX（I/O fp32） | 6.5MB | 16bit | 31.3ms（CPU 几乎无收益） | 100% | 100% | 100% |
| INT8 动态 | 3.6MB | 8.5bit | 29.8ms | 99.2% | 92.6% | 97.5% |
| INT8 静态（排除头） | 6.6MB | 15.9bit | 24.3ms | 97.2% | 95.3% | 96.2% |
| INT8 静态（朴素） | 3.6MB | 8.2bit | 13.6ms | ❌ | ❌ | ❌（**检出 0 人**） |
| TRT fp32 引擎 | 13.7MB | 32bit | 1.16ms（GPU） | 100% | 100% | 100% |
| TRT fp16 引擎 | 8.3MB | 16bit | **0.478ms（GPU）** | 100% | 100% | 100% |

Xavier NX 的 GPU 比开发机的 RTX 5070 弱很多，**绝对值会大一个量级，但相对关系应该保持**：
fp16 引擎 ≈ fp32 引擎的 1/2 左右耗时且精度不掉；INT8 的收益远不如"省体积"，代价是漏检。

---

## 6. 板上特有的坑（都已在代码里处理，但要知道为什么）

1. **引擎必须用板上的 trtexec 重建。**
   引擎与「GPU 型号 + TensorRT 版本」强绑定，开发机的 `.engine` 拷过去必然
   `Version tag does not match`。ONNX 是便携的，引擎不是。`jetson_bench.py engine` 就是干这个的。

2. **TRT 8.x 与 TRT 10/11 的 trtexec 命令行语义不同**（Xavier 最高是 JetPack 5.1.x = TRT 8.5.2）：
   - TRT 8.x：精度靠 `--fp16` / `--int8` 开关，**且引擎 I/O 仍是 float32**
   - TRT 10/11（开发机）：这些开关已删除，精度由**图内张量类型**决定
   `quant_speed.trt_major_version()` 探测版本后自动分支；探测不准可用 `--trt-major 8` 强制。

3. **朴素的 INT8 静态量化会把分数分支打坏**：体积最小、耗时最低，但**检出人数是 0**。
   排除 Pose 头（`model.22`）之后才可用 —— 本工具默认已排除。

4. **TRT 只接受"对称激活 + 不量化 bias"的 QDQ 图** ★ 板上实测踩到，这是最绕的一个：
   ORT 的默认参数会产出 TRT **解析不了**的 QDQ 图，报错分两条、而且**是先后暴露的**
   （修好第一条才会看到第二条）：

   | ORT 默认行为 | TensorRT 的反应 | 修法（本工具已默认） |
   |---|---|---|
   | `activation_type=QUInt8` → 激活是**非对称**（zero_point ≠ 0） | `Assertion failed: shiftIsAllZero(zeroPoint): Non-zero zero point is not supported` | `activation_type=QInt8` + `extra_options={"ActivationSymmetric": True}` |
   | `QuantizeBias` 默认 **True** → Conv 的 bias 被量化成 int32，图里出现 `bias(int32) → DequantizeLinear → Conv.bias` | TRT 8.5：`Invalid Node - model.0.conv.bias_DequantizeLinear: only activation types allowed as input to this layer` | `extra_options={"QuantizeBias": False}`（bias 保持 fp32） |

   这两条也正是 TensorRT 官方 QDQ 指南的硬要求。开发机上用修正后的图实测：
   TRT 11 建 INT8 引擎 18s / 9.58MB ✅。
   > 附带影响：改成对称量化后，INT8 的精度数值与开发机历史记录（用 QUInt8 非对称测的
   > 96.2% 睡岗一致）**不可直接对比**，需要在板上重新测一遍。

5. **引擎的输入 dtype 不能照抄开发机**：TRT 8.x 的 fp16 引擎 I/O 是 float32，开发机 TRT 11 的
   是 float16。喂错直接报 `Unexpected input data type`。见 `jetson_bench.engine_input_dtype()`。
   （TRT ≤9 时脚本直接判定 float32，不再花 ~30 秒去做注定解析失败的 I/O 探测。）

6. **建引擎很慢是正常的**：Xavier NX（6 核 Carmel）上从零开始建 yolov8n 引擎，
   板上实测 **fp32 541s / fp16 1127s**（首次没有 timing cache，且 `--workspace` 小）。
   第二遍会快很多（`quant/` 里已有 `timing.cache`）。内存紧张时用 `--workspace-mib 1024`。

7. **8GB 内存**：`--calib-limit` 降到 32~64（100 张 float32 校准集约 468MB，生成时内存峰值翻倍）；
   `depth` 任务必须关掉（只有 `.pt` 实现，要 torch）。

8. **Xavier 有 2 个 NVDLA**，INT8 在 DLA 上才最省电/最省 GPU。想试可以加
   `--useDLACore=0 --allowGPUFallback`（本脚本暂未默认开启，属于后续优化）。

9. **趋势数据别跨模型比对**：`onnxruntime` 与 `trtexec` 的 P50 差 30 倍是**设备差异**，不是量化收益。
   本工具对跨口径的行自动不给"提速百分比"。

---

## 7. 文件清单：哪些改了、哪些是原样拷贝

| 文件 | 来源 | 状态 |
|---|---|---|
| `jetson_bench.py` | **新增** | 一站式入口（env/export/engine/speed/accuracy/report） |
| `_paths.py` | **新增** | 路径基准的唯一来源：自动识别 `ai-service/` 在哪（兄弟目录 / 扁平 / `AI_SERVICE_DIR` 环境变量） |
| `quant_speed.py` | `ai-service/change/` | **已改**：trtexec 路径可配 + TRT 大版本探测 |
| `quant_export.py` | `ai-service/change/` | **已改**：同上；`export_engine` 兼容 TRT 8.x 与 10/11 两套建引擎方式 |
| `quant_accuracy.py` | `ai-service/change/` | **已改**：`EngineRunner` 自动定位 trtexec + 支持自定义输入张量名 |
| `quant_targets.py` | `ai-service/change/` | **已改**：路径基准改为从 `_paths` 取（其余逻辑原样） |
| `quant_metrics.py` | `ai-service/change/` | **已改**：同上 |
| `requirements-jetson.txt` | **新增** | 板端依赖（含三条硬约束 + pip 升级说明） |
| `experiments/` | 运行产物 | 结果 CSV / 报告 / 体检 JSON / trtexec 缓存 |

**原版更新后怎么同步**（保持两边一致）：

```bash
cp ai-service/change/quant_targets.py ai-service/change/quant_metrics.py jetson-test/
# 另外 3 个文件要先 diff 一下自己改的那几处（trtexec 定位 / TRT 版本分支）再合并：
diff jetson-test/quant_speed.py ai-service/change/quant_speed.py
```

**已知的未验证项**（板上实测后请回填到这里）：TRT 8.5 的 trtexec 是否支持 `--exportTimes` /
`--exportOutput`。若不支持，测速会自动退回解析 stdout 的汇总行（`bench_engine_robust` 里已兜底），
但**引擎的精度评测会失败**（它依赖 `--exportOutput`）—— 那种情况下请用
`ai-service/trt-cpp/build/trt_pose_bench`（C++ 侧，不依赖 trtexec 的文件导出）配合
`ai-service/check_backend.py --compare` 交叉验证。
