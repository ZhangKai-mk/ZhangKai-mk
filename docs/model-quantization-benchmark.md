# 量化模型测试台：体积 / 速度 / 精度 / 参数量 / 算力

> 目的：量化（fp16 / INT8 / TensorRT）之后，**用一套可复现的口径**回答五个问题：
> 体积变了多少、速度提升了多少、精度掉了多少、参数量减了多少、算力花了多少。
> 工具：`ai-service/change/quant_export.py`（生成量化产物）+ `run_quant_experiment.py`（测评）
> 代码：`ai-service/change/quant_targets.py` / `quant_metrics.py` / `quant_speed.py` / `quant_accuracy.py`
> 与既有的结构变体测试台（`run_experiment.py`）**并存互不影响**：那边测"改结构"，这边测"改数值精度"。

---

## 0. 先说三个最容易搞错的口径（结论性）

1. **量化不减少参数量，也不减少 FLOPs。**
   参数量是「有几个数字」，量化改的是「每个数字几 bit」。实测四份模型的参数量完全一样
   （3.357 M），GFLOPs 也完全一样（9.178）；真正变化的是**等效位宽**（32 → 16 → 8 bit）
   和**权重字节数**。所以下面表格里给的是「位宽」这一列，而不是"参数量减少了 X%"。
2. **速度只能在同设备同口径之间比。**
   ONNX-CPU 的 35 ms 与 TensorRT-GPU 的 0.48 ms 之间的差距是**设备+运行时**造成的，
   不是量化的功劳。本测试台的 `lat_backend` 列会标出口径，口径不同的行**不给**提速百分比。
3. **精度必须与 fp32 基线在同一批"冻结"图片上比**，且目标用 IoU 配对（按 x 排序配对会
   错配两个人）。本项目的验收标准是**决策等价**（姿态标签 / 睡岗判定是否一致），
   不是像素级相等 —— 导出本身就带漂移。

---

## 1. 快速开始

```bash
cd ai-service/change
export PATH=/home/eden/miniforge3/envs/yolo_opt/bin:$PATH

# ① 看有哪些待测目标（注册表 + 自动发现）
python run_quant_experiment.py --list

# ② 生成量化产物（fp16 / INT8 静态 / INT8 动态；TensorRT 引擎用 --mode engine）
python quant_export.py --all

# ③ 测五项指标（写入 experiments/quant_results.csv，并生成 Markdown 报告）
python run_quant_experiment.py --all --limit 20 --image-start 300 --rounds 40

# ④ 只看结果
python run_quant_experiment.py --report --markdown experiments/quant_report.md
```

`--image-start 300` 的作用：calib.npz 用的是 `output3` 的前 100 帧，
评测集与之重合会让 INT8 精度**虚高**，所以从第 300 帧开始取。CSV 里记录了 `image_start`。

---

## 2. 实测数据（2026-09-22，本机）

条件：onnxruntime 1.24.4 CPU / 4 线程 / imgsz 640；引擎用 `/usr/bin/trtexec`（TRT 11.2）；
精度评测 = `output3` 第 300~319 帧（20 张，与校准集不重合），与 fp32 ONNX 配对比较。

| 目标 | 精度 | 体积 MB | 体积Δ | 参数M | **位宽(bit/参数)** | GFLOPs | 耗时口径 | P50 ms | P95 ms | P50Δ | OKS@0.5 | 关键点误差 | 姿态一致 | 睡岗一致 | 项目后端可用 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pose_fp32`（基线） | fp32 | 12.889 | +0.0% | 3.357 | 32.0 | 9.178 | onnxruntime | 35.42 | 39.65 | +0.0% | – | – | – | – | 是 |
| `pose_fp16_onnx` | fp16 | 6.541 | **−49.3%** | 3.357 | 16.08 | 9.178 | onnxruntime | 30.97 | 34.44 | −12.6% | 100% | 0.0013 | 100% | 100% | **否** |
| `pose_fp16_onnx_safe` | fp16 | 6.485 | −49.7% | 3.357 | 16.00 | 9.178 | onnxruntime | 31.32 | 32.51 | −11.6% | 100% | 0.0012 | 100% | 100% | 是 |
| `pose_int8_onnx`（朴素） | int8 | 3.567 | **−72.3%** | 3.357 | 8.16 | 9.178 | onnxruntime | **13.62** | 14.85 | **−61.5%** | ❌ | ❌ | ❌ | ❌ | 是（但**检出 0 人**） |
| `pose_int8_exclhead` | mixed | 6.639 | −48.5% | 3.357 | 15.91 | 9.178 | onnxruntime | 24.29 | 25.85 | −31.4% | 97.17% | 0.0236 | 95.28% | 96.23% | 是 |
| `pose_int8_dyn_onnx` | int8 | 3.593 | **−72.1%** | 3.357 | 8.53 | 9.178 | onnxruntime | 29.84 | 31.54 | −15.7% | 99.18% | 0.0327 | 92.62% | 97.54% | 是 |
| `pose_fp32_engine` | fp32 | 13.749 | +6.7% | 3.357 | 32.0 | 9.178 | trtexec(GPU) | 1.164 | 1.899 | – | 100% | 0.0003 | 100% | 100% | 不适用 |
| `pose_fp16_engine` | fp16 | 8.278 | −35.8% | 3.357 | 16.08 | 9.178 | trtexec(GPU) | **0.478** | 1.207 | – | 100% | 0.0020 | 100% | 100% | 不适用 |
| `pose_pt`（原始） | fp32 | 6.516 | −49.4% | 3.295 | 32 | 9.294 | ultralytics | 3.138 | 3.534 | – | 100% | 0.0107 | 98.00% | 98.67% | 不适用 |

> 「关键点误差」= 关键点平均欧氏误差 / 检测框对角线（尺度无关，越小越好）。
> 「姿态一致 / 睡岗一致」= 与基线在同一帧上判定相同的比例（**这是本项目的验收口径**）。
> 引擎那两行的精度是**真的跑了引擎**得到的：`trtexec --loadInputs=blob --exportOutput=out.json`
> 拿到输出张量后，用与 ONNX 完全相同的解码与判定代码计算。

### 读这张表的五条结论

1. **体积**：fp16 减半（−49%），INT8 减到 1/4（−72%）。**TensorRT fp32 引擎反而比 fp32 ONNX 大 6.7%**
   （引擎内含构建期优化后的权重与 kernel 选择信息）。
2. **速度**：CPU 上 fp16 只有约 12% 提升（CPU 基本不原生算 fp16）；INT8 静态快 **2.6 倍**
   （13.6 ms）但它精度崩了；**INT8 动态是最稳的折中**（−15.7%，精度 OKS@0.5 99.2%、睡岗一致 97.5%）。
   GPU 上 fp16 引擎比 fp32 引擎快 **2.4 倍**（1.164 → 0.478 ms）—— 这才是 fp16 的主场。
3. **精度**：fp16 几乎无损（关键点误差 0.0013，比原始 `.pt` 与 ONNX 之间的漂移 0.0107 还小一个量级）；
   INT8 内部被检出的目标仍然很准（OKS@0.5 ≥ 97%），但**漏检明显**（见下条）。
4. **⚠️ INT8 的主要代价是「漏检」，不是「坐标漂移」。**
   基线 20 张图检出 151 人（conf 0.35）；INT8 动态 126 人（配对率 80.8%）、
   INT8 静态(排头) 123 人（70.2%）。被漏掉的多是低置信度/远距离目标。
   已实测把 `--conf` 降到 0.25：基线检出涨到 224 人，INT8 动态配对率升到 84.8%、
   静态(排头) 升到 81.3% —— **有改善但补不齐**，仍漏 15~19%。
   对睡岗这种「漏一个人就漏一次告警」的场景，这个漏检率必须在上线前用真实机位压测确认。
5. **参数量与算力**：九行完全一致 —— 这不是测错，这就是量化的本质（改位宽，不改结构）。

---

## 3. ⚠️ 六个实测踩到的坑（都很容易误判）

### 3.1 朴素 INT8 静态量化会把分数分支打坏，检出直接归零

`quantize_static` 默认参数得到的模型：体积 3.567 MB、CPU 13.6 ms（都很漂亮），
但**分数行全为 0**，20 张图检出 **0 人** —— 模型能加载、能跑、输出形状也对，
只是永远不报警。这类"服务看着正常、功能静默失效"的问题必须靠精度评测才能发现。

已试过但**都无效**的补救：`per_channel=True`、`ActivationSymmetric`、QOperator 格式、
ORT 官方推荐的 `quant_pre_process`。有效的是**把 Pose 头整个排除**（保持 fp32）：
恢复为 123/151 检出、OKS@0.5 97.17%、睡岗一致 96.23%（体积 6.64 MB、P50 24.3 ms）。
`quant_export.py --mode int8-static` 已**默认**排除 Pose 头（`--no-exclude-head` 可复现故障版本）。

> 教训：量化完**必须**跑一遍精度评测。只看体积和耗时，会得到一个"又快又小但没用"的模型。

### 3.2 fp16 ONNX 的 I/O dtype 与项目后端不兼容

现有 `yolov8n-pose_fp16.onnx` 的输入/输出都是 `float16`，而项目 `onnx_backend.py`
固定喂 `float32` → 报 `Unexpected input data type`，**服务起不来**。
本测试台的 `pipeline_ok` 列专门拦这个问题（上表里那一行是「否」）。

另外，`onnxconverter_common.convert_float_to_float16(keep_io_types=True)` 在本模型上会产出
**非法图**（Resize 节点类型不匹配，onnxruntime 直接加载失败）。
正解：`onnxruntime.transformers.float16.convert_float_to_float16(model, keep_io_types=True)`
→ 6.49 MB，I/O 保持 float32，项目后端可直接加载（表中 `pose_fp16_onnx_safe`）。

### 3.3 TensorRT 11 没有 `--fp16` / `--int8` / `--calib` 参数了

`/usr/bin/trtexec --help` 里搜不到这些开关（`--stronglyTyped` 已废弃并成为默认）。
TRT 11 是**强类型**的：精度由 **ONNX 图里的张量类型**决定 ——
fp16 ONNX → fp16 引擎；QDQ INT8 ONNX → INT8 引擎；fp32 ONNX → fp32 引擎（加 `--noTF32` 才是真 fp32）。
所以 `quant_export.py --mode engine` 会先确认源 ONNX 的精度，而不是靠命令行开关。

### 3.4 python 的 `tensorrt` 与 `trtexec` 版本不一致，引擎只能用 trtexec 跑

conda 里的 `tensorrt` 是 11.3（序列化版本 244），而引擎是用 `/usr/bin/trtexec`（TRT 11.2，243）建的
→ python 反序列化直接失败（`Version tag does not match`）。所以引擎测速/精度统一走 trtexec：
`--exportTimes`（逐次 `latencyMs`）、`--loadInputs` + `--exportOutput`（拿输出张量算精度）。

### 3.5 INT8 校准集不能和评测集重合

`calib.npz` 取自 `output3` 的前 100 帧。若评测也用前 20 帧，INT8 的 OKS@0.5 会被测成 88%→更高的虚高值；
换成第 300 帧起（本报告的做法）才是可信数字。

### 3.6 测 CPU 耗时必须确认没有别的进程抢核

实测同一份 ONNX，服务在跑时 128 ms、停掉后 33 ms（差 4 倍）。测试台会在测速前检查
`logs/ai-service.pid` 与系统负载并打印警告；引用绝对值前请先停掉 AI 服务。
（另外 `--rounds` 建议 ≥ 30，并**同一个 `lat_backend` 内部比**。）

---

## 4. 怎么加一种新的量化产物（可扩展点）

**方式 A：丢文件**（零改动）
把量化好的 `.onnx` / `.engine` 放进 `ai-service/models/change/`，
`run_quant_experiment.py --list` 就会看到它（标注「自动发现」），精度从文件名推断（`fp16`/`int8`/`fp32`）。

**方式 B：写清楚**（推荐，能说明来源与对照）
在 `quant_targets.py` 的 `TARGETS` 里加一行：

```python
"pose_int8_engine": QuantTarget(
    name="pose_int8_engine",
    path="models/change/quant/yolov8n-pose_int8.engine",
    kind="engine",            # onnx | engine | pytorch
    precision="int8",         # 仅用于标注与分组
    kpt_shape=(17, 3),
    source_onnx="models/change/quant/yolov8n-pose_int8_static_exclHead.onnx",
    note="INT8 引擎（由 QDQ ONNX 构建）",
),
```

两种方式都**不需要改任何测量代码**。想生成新产物：
`python quant_export.py --list-modes`（fp16 / fp16-fp16io / int8-static / int8-dynamic / engine）。

要新增一种"测量维度"（例如内存峰值、首帧延迟），在对应模块加一个函数并在
`run_quant_experiment.py` 的 `CSV_FIELDS` 与 `HEADLINE_COLUMNS` 里登记即可。

---

## 5. 选型建议（面向本项目）

| 场景 | 建议 | 理由（实测） |
|---|---|---|
| 部署机无 GPU（当前主线：ONNX + onnxruntime CPU） | **INT8 动态** `int8_dynamic` | 体积 −72%、P50 −15.7%，睡岗判定一致 97.5%，且不需要校准数据；但**漏检 19%**，上线前要降 conf 复测 |
| 想榨干 CPU 速度且能接受小幅退化 | **INT8 静态 + 排除 Pose 头** `exclHead` | P50 −31.4%，睡岗一致 96.2%（朴素 INT8 的 −61.5% 不可用） |
| 有 GPU、追求最低延迟 | **fp16 TensorRT 引擎** | 1.164 → 0.478 ms（2.4×），精度几乎无损 |
| 不要用 | 朴素 INT8 静态、fp16 ONNX（CPU） | 前者检出归零；后者 CPU 上只快 12% 且 I/O 与项目后端不兼容 |

⚠️ TensorRT 引擎与 **GPU 型号 + TensorRT 版本**强绑定，换机器必须重建。

---

## 6. 复现与产物位置

```bash
cd ai-service/change
export PATH=/home/eden/miniforge3/envs/yolo_opt/bin:$PATH

python quant_export.py --all                       # 生成 fp16 / INT8 动态 / INT8 静态(排头)
python quant_export.py --mode engine \
       --engine-source ../models/change/quant/yolov8n-pose_fp16_io-fp32.onnx

python run_quant_experiment.py --all --limit 20 --image-start 300 --rounds 40
python run_quant_experiment.py --report --markdown experiments/quant_report.md
```

| 产物 | 位置 |
|---|---|
| 量化后的模型 | `ai-service/models/change/`（既有）+ `ai-service/models/change/quant/`（本工具生成） |
| 原始测量记录 | `ai-service/change/experiments/quant_results.csv` |
| Markdown 报告 | `ai-service/change/experiments/quant_report.md` |
| 引擎测速/IO 缓存 | `ai-service/change/experiments/quant_cache/` |
