# 改结构 → 测推理耗时 / 拉流推流耗时（实验台用法）

> 目标：反复改模型结构（换激活、检测头改 DW、两者叠加……），
> 每次都能拿到**可比**的耗时数据，而不是每次都重写一个训练脚本。
> 工具：`ai-service/change/run_experiment.py` + `variants.py`

---

## 1. 最重要的一句话：测耗时不需要训练

同一套结构，随机初始化的权重和训练好的权重**形状完全一样** →
参数量、GFLOPs、ONNX 体积、推理耗时全都一样。

所以对比耗时用默认的 `--epochs 0` 就行：

```bash
cd ai-service/change
python run_experiment.py --list-variants          # 看有哪些变体
python run_experiment.py --variant dw_head        # 构建 + 导出 + 测耗时
python run_experiment.py --report                 # 看对比表
```

**新增一种改法** = 在 `variants.py` 的 `VARIANTS` 里加一条（名称 / yaml / patches / 起点），
全流程代码不用动。要加新的"改法类型"，就再写一个 patch 函数并登记到 `PATCHES`。

---

## 2. 实测数据（AI 服务已停止，imgsz 640 / ONNX-CPU / 4 线程 / 1920×1080 输入）

| 变体 | 参数量 | GFLOPs | ONNX | 纯网络 P50 | 纯网络 P95 | 5路×4fps 核数 | 检出人数 |
|---|---|---|---|---|---|---|---|
| `base`（对照，SiLU） | 3.157 M | 8.86 | 12.26 MB | 39.41 ms | 43.90 ms | 0.88 | **7** |
| `relu`（只换激活） | 3.157 M | 8.86 | 12.24 MB | 35.52 ms | 42.98 ms | 0.86 | 0 |
| `dw_head`（检测头 DW） | 2.878 M | 7.07 | 11.19 MB | 30.83 ms | **34.67 ms** | **0.69** | 0 |
| `dw_head_relu`（DW+ReLU） | 2.878 M | 7.07 | 11.18 MB | **26.33 ms** | **32.11 ms** | **0.64** | 0 |

结论：

- **DW 检测头是收益最大的一项：P95 43.9 → 34.7 ms（−21%），GFLOPs −20%**
  （原本担心 CPU 上深度卷积"省 FLOPs 不省时间"，实测是省的，但**必须以实测为准**）
- **ReLU 单独只有 2~11%**（结构不同差别不同），比 DW 小得多，而且会打坏预训练起点
- 两者叠加 ≈ −27% P95。**如果目标是压 CPU 占用，优先做 DW，ReLU 可以缓一缓**

---

## 3. ⚠️ 三个实测踩到的坑（很重要）

### 3.1 用 8 张图微调会把模型训坏

对照实验（同一份 COCO 预训练权重、同一个检测数据集）：

| 配置 | 检出人数 |
|---|---|
| 不训练（直接用预训练） | **7 人** ✓ |
| 微调 3 轮（8 张图） | **0 人** ✗ |

→ **样本几十张时不要微调**。想"看到框"就直接用迁移后的权重（`--epochs 0`），
要微调请备够几百张并降低 `lr0`。

### 3.2 ultralytics 训练时会**重建模型**，运行时打的结构补丁必然丢失

训练走的是 `get_model(cfg=self.model.yaml)` —— 拿 yaml 重新建一个模型。
实测：DW 变体训练后参数量从 2.878 M 变回 3.011 M，`best.pt` 里 `cv2.0`
又变回原来的 3 层。**而且训练会按数据改 nc，头部通道数跟着变，自动重建必然错位**
（实测报 80 vs 64 的 shape 不匹配）。

所以本工具不假装能做到，而是把两条可靠路径摆出来：

| 需求 | 命令 |
|---|---|
| 只测耗时（推荐） | `--epochs 0`，结构补丁直接生效 |
| 要"训练过的 DW" | `--epochs N --convert-after-train`：先训原结构，再把训练好的模型转成 DW |

对含结构补丁的变体，如果只写了 `--epochs N`，脚本会**拦住并解释**，不会让你测出假数据。

> 想把 DW 真正写进结构并被训练（而不是事后近似转换），需要把 DW 作为
> 自定义模块注册进 ultralytics 的 `parse_model` 名称空间，
> 或者直接改 ultralytics 的 `Detect` 类。那是另一件事，目前没做。

### 3.3 测 CPU 耗时必须停掉 AI 服务

实测同一份 ONNX：AI 服务在跑时 **128 ms**，停掉后 **33 ms**（差约 4 倍）。
工具会检测到并在输出里提醒你。

---

## 4. 一次实验里测了什么

| 项目 | 含义 | 是否所有模型都能测 |
|---|---|---|
| **① 纯网络耗时** | onnxruntime 直接跑张量，不含任何解码 | ✅ 任何结构（结构对比看这个） |
| **② 识别效果** | ultralytics 在同一张图上预测，报人数 | ✅ 任何结构 |
| **③ 项目管线耗时** | 走项目自己的 `create_detector`（含 letterbox/解码/NMS） | ⚠️ 仅姿态模型或单类检测（后端会拒绝检测模型，这是**有意的**，见 `docs/pose7-relu-onnx.md`） |
| **④ 拉流推流耗时** | 临时切换 AI 服务，读它真实上报的 `push.ready_ms` | 需 ONNX + 兼容模型 |

④ 的做法：备份 `.env` → 写入待测模型 → 重启 ai-service → 等它上报指标 →
读回推流耗时 → **恢复原 `.env` 并重启**。加 `--keep-service` 可保留不恢复。

> 推流耗时主要取决于 FFmpeg 启动 + ZLMediaKit 注册（实测 200~2000 ms），
> 与模型关系很小。它在这里的作用是**确认换模型没有把推流链路搞坏**，
> 不要拿它当模型性能指标。

结果会追加到 `ai-service/change/experiments/results.csv`，
`--report` 打印对比表。推理耗时只有"同 imgsz / 同 threads / 同图片"之间才可直接比较。

---

## 5. 你后续要做的两项改造怎么接入

```bash
# 1) 检测头卷积改 DW（已有）
python run_experiment.py --variant dw_head

# 2) 卷积 + 激活一起改（已有）
python run_experiment.py --variant dw_head_relu
```

想加第三种（例如 backbone 也换 DW、或换 Ghost 结构）：
1. 在 `variants.py` 的 `PATCHES` 里登记一个新补丁名与说明
2. 写对应的 patch 函数（建模型前生效的放 `prepare_build`，改结构的放 `apply_patches`）
3. 在 `VARIANTS` 里加一条引用它

再跑 `--report` 就能和已有数据横向对比。
