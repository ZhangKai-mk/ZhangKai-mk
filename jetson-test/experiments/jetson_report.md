# Jetson 上的量化精度与速度测试报告（yolov8n-pose）

> 生成时间：2026-10-07 21:47:53　数据来源：`jetson-test/experiments/jetson_results.csv`
> 由 `jetson-test/jetson_bench.py` 自动生成，可重复复现。

## 一、测试环境（板子实测）

| 项 | 值 |
|---|---|
| platform | Linux-5.10.216-tegra-aarch64-with-glibc2.29 |
| machine | aarch64 |
| os_release | Ubuntu 20.04.6 LTS |
| l4t | # R35 (release), REVISION: 6.5, GCID: 46196569, BOARD: t186ref, EABI: aarch64, DATE: Wed Jul  1 09:42:50 UTC 2026 |
| python | 3.8.10 |
| cpu_count | 6 |
| memory_gb | 6.7 |
| trtexec_path | /usr/src/tensorrt/bin/trtexec |
| trt_major | 8 |
| onnxruntime | 1.16.3 |
| ort_providers | AzureExecutionProvider,CPUExecutionProvider |
| cv2 | 5.0.0 |
| cv2_gstreamer | NO |
| cv2_cuda | ? |
| disk_free_gb | 40.7 |

## 二、总表

| 目标 | 位宽 | 体积MB | 体积Δ | 耗时口径 | P50ms | P95ms | 5路×4fps | OKS@0.5 | 姿态一致 | 睡岗一致 | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base_fp32 | fp32 | 12.889 | - | onnxruntime | 291.472 | 331.482 | 6.63 | - | - | - | ⏳ 未测精度 |
| fp16_onnx | fp16 | 6.485 | -49.7% | onnxruntime | 362.009 | 383.745 | 7.67 | 100.00% | 96.43% | 100.00% | ✅ 可用 |
| int8_dyn_onnx | int8 | 3.593 | -72.1% | - | - | - | - | - | - | - | ❌ 项目后端不能直接加载；NotImplemented: [ONNXRuntimeError] : 9 : NOT_IMPLE |
| int8_static_onnx | mixed | 6.591 | -48.9% | onnxruntime | 312.766 | 323.067 | 6.46 | 98.09% | 87.90% | 97.45% | ✅ 可用 |
| engine_fp32 | fp32 | 18.041 | +40.0% | tensorrt/trtexec | 17.51 | 17.77 | 0.36 | 100.00% | 100.00% | 100.00% | ❌ 项目后端不能直接加载 |
| engine_fp16 | fp16 | 8.11 | -37.1% | tensorrt/trtexec | 8.532 | 8.606 | 0.17 | 100.00% | 99.41% | 100.00% | ❌ 项目后端不能直接加载 |

## 三、口径说明（数字能不能比，全看这一节）

| 指标 | 口径 | 实现 |
|---|---|---|
| 体积 | 文件字节数 | `quant_metrics.file_size_mb` |
| 速度（ONNX） | onnxruntime 单帧 `session.run`，不含 letterbox/解码/NMS | `quant_speed.bench_ort` |
| 速度（引擎） | trtexec GPU Compute Time（纯 kernel） | `jetson_bench.bench_engine_robust` |
| 精度 | 与 fp32 基线在同一批冻结图片上 IoU 配对 | `quant_accuracy.evaluate` |
| 参数量 / 算力 | ONNX 图权重个数 / 乘加×2 | `quant_metrics.collect_static_metrics` |
| 部署容量 | 5 路 × 4fps 按 P95 折算 | `quant_speed.cores_for_deploy` |

## 四、复现命令

```bash
cd jetson-test
python3 jetson_bench.py env
python3 jetson_bench.py all \
    --base-onnx ../ai-service/models/change/yolov8n-pose.onnx \
    --images-dir <你的图片目录> --limit 20 --image-start 100
python3 jetson_bench.py report
```

## 五、板上必须知道的三个前提

1. **引擎必须用板上的 trtexec 重建**：引擎与 GPU 型号 + TensorRT 版本强绑定，开发机的 `.engine` 拿过去必然 `Version tag does not match`。
2. **TRT 8.x（JetPack 5.x）靠 `--fp16`/`--int8` 开关定精度，且引擎 I/O 仍是 float32**；TRT 10/11 已删除这些开关，精度由图内张量类型决定。
3. **朴素 INT8 静态量化会把分数分支打坏（检出归零）**，必须排除 Pose 头（`model.22`）—— 本工具已默认开启。
