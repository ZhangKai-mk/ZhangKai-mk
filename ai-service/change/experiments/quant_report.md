# 量化模型测试报告（yolov8n-pose）

> 生成时间：2026-09-22 14:12:10　数据来源：`ai-service/change/experiments/quant_results.csv`
> 由 `run_quant_experiment.py` 自动生成，可重复复现。

## 一、总表（五项指标）

| 目标 | 精度 | 体积MB | 体积Δ | 参数M | 位宽 | GFLOPs | 耗时口径 | P50ms | P95ms | P50Δ | OKS@0.5 | 关键点误差 | 姿态一致 | 睡岗一致 | 后端可用 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pose_fp32 | fp32 | 12.889 | +0.0% | 3.357 | 32 | 9.178 | onnxruntime | 32.463 | 34.478 | +0.0% | - | - | - | - | 是 |
| pose_fp16_onnx | fp16 | 6.541 | -49.3% | 3.357 | 16.08 | 9.178 | onnxruntime | 29.553 | 31.231 | -9.0% | 100.00% | 0.0013 | 100.00% | 100.00% | 否 |
| pose_fp16_onnx_safe | fp16 | 6.485 | -49.7% | 3.357 | 16 | 9.178 | onnxruntime | 29.914 | 31.7 | -7.9% | 100.00% | 0.0012 | 100.00% | 100.00% | 是 |
| pose_int8_onnx | int8 | 3.567 | -72.3% | 3.357 | 8.16 | 9.178 | onnxruntime | 12.856 | 13.248 | -60.4% | - | - | - | - | 是 |
| pose_int8_exclhead | mixed | 6.639 | -48.5% | 3.357 | 15.91 | 9.178 | onnxruntime | 23.054 | 24.064 | -29.0% | 97.17% | 0.0236 | 95.28% | 96.23% | 是 |
| pose_int8_dyn_onnx | int8 | 3.593 | -72.1% | 3.357 | 8.53 | 9.178 | onnxruntime | 28.247 | 29.792 | -13.0% | 99.18% | 0.0327 | 92.62% | 97.54% | 是 |
| pose_fp32_engine | fp32 | 13.749 | +6.7% | 3.357 | 32 | 9.178 | tensorrt/trtexec | 1.161 | 1.883 | - | 100.00% | 0.0003 | 100.00% | 100.00% | - |
| pose_fp16_engine | fp16 | 8.278 | -35.8% | 3.357 | 16.08 | 9.178 | tensorrt/trtexec | 0.48 | 0.529 | - | 100.00% | 0.002 | 100.00% | 100.00% | - |
| pose_pt | fp32 | 6.516 | -49.4% | 3.295 | 32 | 9.294 | ultralytics/pytorch | 2.754 | 3.452 | - | 100.00% | 0.0107 | 98.00% | 98.67% | - |

## 二、逐项口径说明

| 指标 | 口径 | 代码 |
|---|---|---|
| 体积 | 文件字节数；引擎体积含构建期优化后的权重 | `quant_metrics.file_size_mb` |
| 速度（ONNX） | onnxruntime `session.run` 单帧，不含 letterbox/解码/NMS | `quant_speed.bench_ort` |
| 速度（引擎） | trtexec 逐次 `latencyMs`（TRT11 默认开 CUDA graph，纯 kernel） | `quant_speed.bench_engine` |
| 精度 | 与 fp32 基线在**同一批冻结图片**上 IoU 配对后比 OKS/关键点/决策 | `quant_accuracy.evaluate` |
| 参数量 | ONNX 权重元素个数（量化参数不计入） | `quant_metrics.read_onnx_info` |
| 算力 | ONNX 图乘加 ×2（与 ultralytics `get_flops` 同口径） | `quant_metrics.onnx_gflops` |

## 三、复现命令

```bash
cd ai-service/change
export PATH=/home/eden/miniforge3/envs/yolo_opt/bin:$PATH

# 生成量化产物（fp16 / INT8 静态 / INT8 动态）
python quant_export.py --all

# 测五项指标（会写进 experiments/quant_results.csv）
python run_quant_experiment.py --target pose_fp32 --target pose_fp16_onnx --target pose_fp16_onnx_safe --target pose_int8_onnx --target pose_int8_exclhead --target pose_int8_dyn_onnx --target pose_fp32_engine --target pose_fp16_engine --target pose_pt --limit 20

# 只看结果
python run_quant_experiment.py --report
```

## 四、怎么加一种新的量化产物

1. 把量化好的 `.onnx` / `.engine` 放进 `ai-service/models/change/`（会被自动发现），或
2. 在 `ai-service/change/quant_targets.py` 的 `TARGETS` 里加一行（可写说明、指定基线）。

两种方式都不需要改动测量代码。要生成新产物用 `python quant_export.py --list-modes`。
