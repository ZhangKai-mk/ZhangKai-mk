# 四种模型结构 · 推理耗时与推流耗时实测报告

> 实测日期：2026-09-16
> 机器：本机 RTX 5070 Laptop（**推理走 CPU**，见下文“为什么用 CPU”）
> 数据来源：`ai-service/change/experiments/results.csv`（由 `run_experiment.py` 自动写入）

## 一、填好的报告表（用户口径）

```
2026年9月16日
使用官方yolov8n.pt模型 转成onnx模型：        推流耗时：284.4ms（基线，用户侧记录）
                                            推理耗时：37.31ms
使用将激活函数从SiLU换成RELU模型：          推流耗时：约 1409ms（冷启动实测）
                                            推理耗时：32.87ms
使用将检测头卷积方式改为DW方式模型：        推流耗时：约 1402ms（冷启动实测）
                                            推理耗时：33.53ms
使用将激活函数转为relu同时检测头改DW方式：  推流耗时：约 1410ms（冷启动实测）
                                            推理耗时：28.23ms
```

> ⚠️ **推流耗时这一列请这样理解**：它的大小几乎完全由「FFmpeg 起进程 + 摄像头 RTSP 握手 +
> ZLMediaKit 注册流」决定，**与模型结构无关**。同一口径下我还测了**原始 pose 模型**
> 冷启动 = 1610ms，与上面四个变体（1401~1410ms）在同一水平 —— 说明换结构并没有把推流链路搞坏，
> 这正是这一列的作用。基线里的 284.4ms 属于「流已热/单路」场景，冷启动（5 路同时拉起）会是 1.4s 级别。

## 二、详细实测数据（同一口径，可横向比较）

| 变体 | 结构改动 | 参数量 | GFLOPs | ONNX 大小 | ① 纯网络 P50 / P95 | ③ 项目管线 P50 / P95 | ④ 冷启动推流 平均/最大 | ⑤ 满载(5路×4fps) 推理 avg / P50 |
|---|---|---|---|---|---|---|---|---|
| `base` | 官方结构（SiLU） | 3.157 M | 8.86 | 12.26 MB | **37.03** / 38.05 ms | 37.23 / 38.15 ms | 1404.2 / 1405.2 ms | 49.89 / 48.41 ms |
| `relu` | 激活 SiLU→ReLU | 3.157 M | 8.86 | 12.24 MB | **32.87** / 40.40 ms | 33.34 / 35.07 ms | 1409.1 / 1410.8 ms | 45.28 / 43.84 ms |
| `dw_head` | 检测头 3×3 → DW+PW | 2.878 M | 7.07 | 11.19 MB | **33.53** / 34.05 ms | 33.40 / 34.80 ms | 1401.6 / 1402.6 ms | 42.62 / 41.55 ms |
| `dw_head_relu` | 两者叠加 | 2.878 M | 7.07 | 11.18 MB | **28.23** / 29.14 ms | 28.60 / 32.49 ms | 1410.1 / 1411.6 ms | 35.36 / 34.04 ms |
| （对照）`yolov8n-pose` | 原始项目模型（17 点） | — | — | — | — | — | 1610~1618 ms | 82~102 ms |

**相对 `base` 的提速（纯网络 P50）**

| 变体 | 耗时 | 提速 | 参数减少 | 计算量减少 |
|---|---|---|---|---|
| `relu` | 32.87 ms | **-11.2%** | 0% | 0% |
| `dw_head` | 33.53 ms | **-9.5%** | -8.8% | -20.2% |
| `dw_head_relu` | 28.23 ms | **-23.8%** | -8.8% | -20.2% |

## 三、口径说明（为什么这样测）

| 指标 | 定义 | 对应代码 |
|---|---|---|
| ① 纯网络耗时 | `onnxruntime session.run` 单帧耗时，不含 letterbox/解码/NMS，迭代 20 次取 P50/P95 | `bench_raw_onnx()` |
| ③ 项目管线耗时 | 用项目自己的 `OnnxPoseBackend` 跑整条推理（预处理+推理+NMS），批量 5 路×4fps 模拟真实负载 | `bench_infer()` |
| ④ 冷启动推流耗时 | 服务自己的指标 `push.ready_ms`：FFmpeg 启动 → ZLMediaKit 报告流上线（监控 0.5s 轮询，所以有 ~0.5s 量化噪声） | `bench_stream()` |
| ⑤ 满载推理耗时 | 服务在 5 路×4fps 负载下自报的 `inference.total_ms` | `bench_stream()` |

- **①（37.03ms）与您基线的 37.31ms 在同一口径上吻合**，所以表格里的“推理耗时”用的是 ①。
- ⑤ 才是部署时真正会看到的单帧耗时（多路并发会把单帧耗时抬到 ~1.4×），建议做为容量规划依据。

### 为什么用 CPU 而不是 GPU
本机 onnxruntime-gpu 1.24.4 是 CUDA 12 构建，机器上装的是 CUDA 13，CUDA provider 起不来
（`usable_providers()` 会预检 .so 并回退）。**CPU 也是本项目的目标部署形态**，所以这组数据是可用的。

## 四、复现命令

```bash
cd ai-service/change
export PATH=/home/eden/miniforge3/envs/yolo_opt/bin:$PATH

# 单个变体：导出 ONNX → ① 纯网络 → ② 识别效果 → ③ 管线 → ④ 真实拉流推流（结束后自动恢复 .env）
python run_experiment.py --variant base --bench-stream --stream-timeout 200
python run_experiment.py --variant relu --bench-stream --stream-timeout 200
python run_experiment.py --variant dw_head --bench-stream --stream-timeout 200
python run_experiment.py --variant dw_head_relu --bench-stream --stream-timeout 200

python run_experiment.py --list-variants   # 看全部变体
python run_experiment.py --report          # 只打印表
```

带 `--bench-stream` 时，脚本会**先停掉 AI 服务**再跑离线基准（否则 CPU 被推理线程抢走，
纯网络耗时从 37ms 变成 174ms）。

## 五、四个必须知道的坑（都踩过）

1. **检测模型默认会被后端拒绝（这是故意设计）**
   本项目原来的保护是「输出通道数必须 = 5 + 3K」，宁可启动就报错，也不要“服务看着正常、睡岗永远不触发”。
   四个变体都是**检测**模型（84 通道），所以要显式声明 `ONNX_KPT_SHAPE=0`，后端才按纯检测模型放行：
   只检 person（第 5 列 = 第 0 类得分），并**大声警告睡岗判定不会触发**。
   不声明时仍然拒绝（已验证：`ONNX_KPT_SHAPE=` 空 / `17,3` 都会被拒）。

2. **后端 `/api/v1/metrics` 是「最后一次推送的快照」**
   AI 服务每 5 秒推一次，快照**不会**因为服务挂了而消失。第一版脚本没校验就拿到了
   **上一个进程（pose 模型）的数据** —— 表面上“测完了”，其实测的是别的模型。
   现在 `bench_stream` 强制要求快照里的 `weights` == 本次模型文件名，否则一直等并打印实际看到的权重。

3. **`stream_puller.py` 没有信号处理器 → 被 SIGTERM 时不会收走它拉起的 ffmpeg**
   这些 ffmpeg 变成孤儿后继续往 ZLMediaKit 推同一路流，导致新服务一直报
   “流仍被 ZLMediaKit 占用”，推流耗时测不准。现在重启前会 `pkill -f rtmp://127.0.0.1:1935/live/cam_`
   **只清本项目推 ZLM 的那条命令行**，并且等 `stream_puller.py` 真正退出（最长 15s，必要时 -9）。

4. **结构改了但没训练 → 检出为 0 是正常的**
   `relu` / `dw_head` / `dw_head_relu` 的权重是从 SiLU 预训练模型近似迁移过来的，
   0 检出说明“迁移的起点被破坏了”，**不代表结构调整失败**。要拿到准确率必须用
   `train_pose_annotations.py` / `train_from_annotations.py` 微调（标注量太少时不要微调，
   会直接把模型练坏——详见 `docs/pose7-relu-onnx.md`）。

## 六、结论

1. **最省的是 `dw_head_relu`**：纯网络 P50 28.23ms（-23.8%），满载 35.4ms（-29.1%），参数 -8.8%。
2. **只改 DW 收益有限**（-9.5%）：检测头通道数小，DW 把一次 3×3 拆成 DW+PW 两次卷积，
   算子数量和工作线程同步开销都上去了，在 CPU 上抵消了 FLOPs 的收益。
   → 想让 DW 发挥作用，要么同时换 ReLU（`dw_head_relu`），要么针对移动端/NPU 部署。
3. **只换 ReLU 就能拿到 -11.2%**，而且参数形状完全不变（可直接迁移权重），性价比最高。
4. **推流链路对结构改动不敏感**：四个变体冷启动推流都是 1.40±0.01s，原始 pose 模型 1.61s，
   同水平 → 换结构不会破坏拉流推流。
