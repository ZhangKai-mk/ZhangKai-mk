# 7 点 + ReLU 姿态模型的完整链路（结构改造 → 自标注 → 训练 → ONNX）

> 本文记录"改结构 + 用自标注数据训练 + 用 ONNX 跑睡岗"这条链路的**方案、实测数据和踩过的坑**。
> 标注侧的操作说明见 `docs/annotation-training.md`。

---

## 1. 结论速览（先看这段，能省你几天）

**结构改造**：`ai-service/change/yolov8n-pose7-relu.yaml`
- 关键点从 17 → **7**（鼻 / 双眼 / 双耳 / 双肩），索引保持 COCO 前 7 位
- 激活 SiLU → **ReLU**
- 推理输出从 `[1,56,8400]` 变为 **`[1,26,8400]`**（26 = 4 + 1 + 7×3）

**为什么这 7 个点就够**：`ai-service/detector.py` 的睡岗判定只用鼻、双耳、双肩，
髋/膝只服务于前端的"躺卧/就坐"标签。因为索引与 COCO 完全一致，
**判定规则一行都不用改**（代价：前端不再显示"躺卧/就坐"）。

**ReLU vs SiLU 在 ONNX-CPU 上的实测**（imgsz 640、4 线程、1920×1080 输入、AI 服务已停止）：

| 激活 | P50 | P95 | 5 路 × 4fps 需要的核数 |
| --- | --- | --- | --- |
| **ReLU** | 33.2 ms | **34.6 ms** | **0.69 核** ✔ 可承受 |
| SiLU | 36.9 ms | 39.0 ms | 0.78 核 ⚠️ 超过单核 70% |

→ ReLU 省约 **11%**（P95），刚好跨过 `check_backend.py` 自带的"70% 单核"告警线。**收益是真的，但不大。**

**⚠️ 但 ReLU 会把预训练起点打坏（这是本次最重要的发现）**

把官方 17 点权重的参数原样灌进 7 点结构后，在同一张图上：

| 版本 | 检出人数 | 关键点偏差（对源模型） |
| --- | --- | --- |
| 迁移 + 保留 SiLU | **2 人**（与源一致） | 平均 38.7 px |
| 迁移 + 换成 ReLU | **0 人** | 无法比对 |

说明两件事：
1. **迁移本身是正确的**（SiLU 版能与源模型检出同样的人，关键点偏差属正常热身量级）；
2. ReLU 与预训练权重的特征分布不匹配，**换完等于放弃预训练**。

**所以怎么选：**

| 你的情况 | 建议 |
| --- | --- |
| 完全标注实例 < 200 个 | **用 `--no-relu`**。迁移忠实，几十张就能收敛；11% 的耗时换不来精度 |
| 样本充足（>500）或精度有富余 | 用 ReLU，省下的算力可以换更高 `DETECT_FPS` 或更大 `imgsz` |
| 想自己判断 | 两种都训一遍，用 `check_backend.py --compare` 比"睡/不睡判定是否一致" |

---

## 2. 关键点的定义（唯一来源）

`backend/app/keypoint_schema.py` 是**唯一定义源**，前端画骨架、后端导出、
AI 预标注做 17→7 映射、训练脚本写 `flip_idx`，全部读这一份。
改这里（或设 `ANNOTATION_KPT_MODE=pose17`）就能切换方案。

| 序号 | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 名称 | 鼻 | 左眼 | 右眼 | 左耳 | 右耳 | 左肩 | 右肩 |

`flip_idx = [0,2,1,4,3,6,5]`。**这个字段必须写对**：YOLO 的姿态增强会做随机水平翻转，
`flip_idx` 缺失时默认恒等映射，翻转后"左肩"的标签会落在右肩上，
模型会学出左右不一致的解剖结构 —— 训练不报错，只是效果变差。

---

## 3. 全流程操作

### 3.1 标数据

1. 视频页 →「开始标注（鼠标框选）」→ 切到 **「关键点（7 点）」**
2. 点 **「AI 预标注」** → 模型给出每个人 + 每个点（绿=可见、黄=遮挡、灰=需手放）
3. 拖偏掉的点；`O` 标遮挡、`Delete` 标未标（未标的点**不参与 loss**）
4. 保存 → 自动抓下一帧
5. 也可以在「标注数据集」页 **「从告警截图导入难例」**（告警帧就是模型拿不准的样本，单位成本收益最高）

### 3.2 导出

「标注数据集」页 → 任务类型选 **姿态（带关键点）** → 导出数据集。
会写出 `kpt_shape: [7, 3]` 与 `flip_idx`，标签每行 5 + 7×3 = 26 个字段。

### 3.3 训练

```bash
cd ai-service/change

# 先体检数据集（强烈建议）
python train_pose_annotations.py --list

# 训练（默认：7 点 ReLU + 从官方 17 点权重迁移）
python train_pose_annotations.py --epochs 100

# 样本少就保留 SiLU（迁移忠实，收敛快）
python train_pose_annotations.py --no-relu --epochs 100

# 只看迁移质量，不训练（推荐先跑一次，确认迁移正常）
python train_pose_annotations.py --verify-only

# 顺便导出 ONNX 到 ai-service/models/
python train_pose_annotations.py --epochs 100 --export onnx
```

`--verify-only` 会打印迁移报告（哪些层精确拷贝 / 按关键点行切片 / 只能热身）
并在同一张图上比对源模型与迁移后模型的关键点偏差 —— **这是判断"迁移有没有写错"的最快方式**。

### 3.4 部署到 ONNX

```bash
# ai-service/.env
YOLO_WEIGHTS=models/pose7_relu_exp01.onnx
ONNX_KPT_SHAPE=7,3
ONNX_PROVIDERS=CPUExecutionProvider
ONNX_NUM_THREADS=4

# 自检（会打印关键点数、P50/P95、以及 5 路×DETECT_FPS 的核数估算）
python ai-service/check_backend.py
```

**基准测试必须在 AI 服务停止时做**：实测同一份 ONNX，
AI 服务在跑时测出 128 ms，停掉后只有 33 ms（CPU 争抢导致的虚高）。

---

## 4. 权重迁移是怎么做的（17 点 → 7 点）

`train_pose_annotations.py` 的 `transfer_weights()` 分三类处理，**并如实报告条数**：

| 类别 | 处理 | 实测条数 |
| --- | --- | --- |
| 形状一致 | 整层拷贝 | 361 |
| **关键点输出层** | **按关键点行精确切片**（每 3 行 = 1 个点） | 6 |
| Pose 头中间层（宽度 = max(ch/4, 3K)，随 K 变化） | 块拷贝热身 | 30 |
| 源里没有 | 跳过 | 0 |

- 关键点输出层就是 `model.22.cv4.<尺度>.2.weight/bias`：只有它的输出通道与关键点一一对应，
  所以**只有它能做语义正确的行切片**。（Pose 头中间层的 BN 通道数有时也正好等于 3K，
  但它和关键点没有对应关系，划到"块拷贝"里，报告才不会显得比实际更精确。）
- 迁移后会**逐张量校验所有形状一致的层确实相等**，输出 `✅ 所有形状相同的层都已逐张量校验一致`。
  这是"backbone / neck / 检测头有没有真的迁移过来"的直接证据。

---

## 5. 踩过的坑（全部实测过，别再踩）

| 现象 | 原因与处理 |
| --- | --- |
| `SyntaxError: 'dynamo' is not a valid YOLO argument` | **ultralytics 8.4.x 没有 `dynamo` 参数**。导出时不要写死，用 `try/except (TypeError, SyntaxError)` 兜底 |
| `AttributeError: 'AutoBackend' object has no attribute 'kpt_shape'` | 从 yaml 建的 pose 模型**不会**自动挂 `kpt_shape` 属性（官方 .pt 的 ckpt 里才有），而 `PosePredictor` 后处理要读它。建完模型要手动 `model.model.kpt_shape = [...]` |
| 迁移后精度暴跌、检出归零 | 先别怀疑迁移：用 `--no-relu` 跑一次对照。若 SiLU 正常 → 是换激活导致的，不是迁移写错 |
| 检测模型被当成姿态模型，服务"正常"但睡岗永不触发 | `onnx_backend.py` 以前只判 `通道数 >= 56`，84 通道的检测模型也满足 → 类别分数被读成关键点。现已改为**严格校验 `通道数 == 5 + 3K`**，不匹配直接启动报错 |
| 相对导出目录写到了 `backend/ai-service/...` | 相对路径曾按后端进程 cwd 解析。已改为按项目根解析 |
| CPU 基准数字忽高忽低 | 一定要停掉 AI 服务再测，否则实测差 4 倍 |
| 关键点被点到框外 | 保存时会提示"有 N 个关键点落在框外"。这类样本是纯噪声且训练日志看不出来 |

---

## 6. 验收清单

- [ ] `train_pose_annotations.py --list`：无字段数错误、`完整标注` 实例数够（≥80）
- [ ] `--verify-only`：打印 `✅ 所有形状相同的层都已逐张量校验一致`
- [ ] 训练日志：`metrics/mAP50(P)` 明显高于随机（7 点 OKS 能达到 0.5+ 才算可用）
- [ ] 导出的 ONNX：`onnx_backend` 能加载并报出 `关键点 [7, 3]（输出 26 通道）`
- [ ] `check_backend.py`：核数估算不超载；请求 GPU 却跑 CPU 会告警
- [ ] **决策等价**：同一冻结帧上，新模型与原模型的"睡/不睡"判定一致
      （不要求像素级一致，见 `docs/video-detection.md` 的方法论）
- [ ] `ai-service/.env` 三件套：`YOLO_WEIGHTS` / `ONNX_KPT_SHAPE` / `ONNX_PROVIDERS`
