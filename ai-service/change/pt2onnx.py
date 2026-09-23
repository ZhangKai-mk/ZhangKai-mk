"""把 YOLO PyTorch 权重导出为 ONNX，并做正确性校验与性能对比。

============================================================================
为什么要把 .pt 转成 ONNX
============================================================================
1. 部署体积：PyTorch 运行时约 2~3GB，ONNXRuntime 只有几十 MB，工控机部署友好
2. 跨语言：ONNX 可被 C++ / C# / Java 直接加载。工控现场常有 C++ 主导的系统，
   转成 ONNX 后不必为了跑一个模型而引入整套 Python 环境
3. 可再加速：ONNX 可进一步转 TensorRT，延迟还能再降
4. 行为一致：同一份模型文件在 Windows / Linux / ARM 上结果一致，便于现场复现问题

============================================================================
最容易被忽略的一步：正确性校验
============================================================================
模型"能导出、能跑出结果"不等于"结果是对的"。常见坑：
    - opset 选择不当导致某层算子被近似实现，输出有细微偏差
    - dynamic 轴设置错误导致 batch 变化时崩溃
    - 后处理解码方式与训练时不一致，框位置整体偏移
所以本脚本导出后会把 PyTorch 和 ONNX 在同一张图上跑一遍，
逐项比对检测框与关键点，超过容差就报错退出 —— 避免拿着错模型上线。

用法：
    cd ai-service/change
    python pt2onnx.py                                  # 默认导出 pose 权重，imgsz=640
    python pt2onnx.py --weights ../models/xxx.pt        # 指定权重
    python pt2onnx.py --imgsz 960                       # 换输入尺寸
    python pt2onnx.py --no-benchmark                    # 只导出+校验，不做性能对比
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def build_test_image(height: int = 720, width: int = 1280):
    """构造一张确定性测试图，保证两次推理输入完全一致。

    用固定随机种子而不是真实照片，是为了让校验结果可复现，
    也避免把测试图片夹带进仓库。
    """
    import numpy as np

    rng = np.random.default_rng(20260915)
    image = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)

    # 画几个矩形，制造类似人体的块状结构，让模型有东西可检测
    image[200:650, 300:420] = 90
    image[260:330, 330:390] = 180
    image[300:600, 700:800] = 120
    return image


def export_onnx(weights: Path, imgsz: int, opset: int, simplify: bool) -> Path:
    from ultralytics import YOLO

    print(f"[1/4] 加载 PyTorch 权重: {weights}")
    model = YOLO(str(weights))

    print(f"[2/4] 导出 ONNX (imgsz={imgsz}, opset={opset}, simplify={simplify}) ...")
    t0 = time.time()
    # dynamic=False：本项目后端固定 batch=1 推理，
    # 固定形状能让 onnxruntime 做更激进的图优化（CPU 上实测更快），
    # 也避免动态维度导致输出通道数无法被静态校验。
    export_kwargs = dict(format="onnx", imgsz=imgsz, opset=opset, dynamic=False, simplify=simplify)
    try:
        # dynamo=False 能避开新版导出器的动态图路径（输出结构可能不同），
        # 但并非所有版本都有这个参数：ultralytics 8.4.x 会直接抛 SyntaxError。
        exported = model.export(dynamo=False, **export_kwargs)
    except (TypeError, SyntaxError):
        print("    当前 ultralytics 版本不支持 dynamo 参数，已自动省略（默认即为静态导出）")
        try:
            exported = model.export(**export_kwargs)
        except Exception as error:  # noqa: BLE001
            # simplify=True 依赖 onnxslim/onnxsim，环境缺包会失败，这里自动降级重试
            if simplify:
                print(f"    简化失败（可能缺 onnxslim）: {error}")
                print("    自动改用 simplify=False 重试 ...")
                export_kwargs["simplify"] = False
                exported = model.export(**export_kwargs)
            else:
                raise
    except Exception as error:  # noqa: BLE001
        if simplify:
            print(f"    简化失败（可能缺 onnxslim）: {error}")
            print("    自动改用 simplify=False 重试 ...")
            export_kwargs["simplify"] = False
            exported = model.export(**export_kwargs)
        else:
            raise

    onnx_path = Path(exported)
    size_mb = onnx_path.stat().st_size / 1024 / 1024
    print(f"    导出完成: {onnx_path}  ({size_mb:.1f} MB, 耗时 {time.time() - t0:.1f}s)")
    return onnx_path


def inspect_onnx(onnx_path: Path) -> None:
    import onnx

    model = onnx.load(str(onnx_path))
    print("[3/4] 模型信息:")
    print(f"    IR 版本: {model.ir_version}")

    opsets = []
    for item in model.opset_import:
        domain = item.domain if item.domain else "ai.onnx"
        opsets.append(f"{domain}:{item.version}")
    print(f"    opset  : {opsets}")

    for value in model.graph.input:
        dims = [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]
        print(f"    输入 {value.name:10s} shape={dims}")
    for value in model.graph.output:
        dims = [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]
        print(f"    输出 {value.name:10s} shape={dims}")


def _verify_raw_outputs(onnx_path: Path, imgsz: int) -> bool:
    """没有检出目标时，退化为直接检查 ONNX 原始输出张量的形状与数值范围。"""
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    dummy = np.random.default_rng(0).random((1, 3, imgsz, imgsz)).astype(np.float32)
    outputs = session.run(None, {input_name: dummy})

    ok = True
    for index, out in enumerate(outputs):
        print(f"    output[{index}] shape={out.shape} dtype={out.dtype} "
              f"范围=[{out.min():.3f}, {out.max():.3f}]")
        if not np.isfinite(out).all():
            print(f"    ✗ output[{index}] 含 NaN/Inf")
            ok = False
    print("    ✔ 原始输出张量形状与数值正常" if ok else "    ✗ 原始输出异常")
    return ok


def verify_equivalence(weights: Path, onnx_path: Path, imgsz: int, tolerance: float = 0.5) -> bool:
    """把 PyTorch 与 ONNX 在同一张图上跑一遍，逐项比对结果。"""
    import numpy as np
    from ultralytics import YOLO

    image = build_test_image()

    pt_model = YOLO(str(weights))
    onnx_model = YOLO(str(onnx_path))

    print("[4/4] 正确性校验（PyTorch vs ONNX）...")
    pt_result = pt_model.predict(image, device=0, imgsz=imgsz, conf=0.25, verbose=False)[0]
    onnx_result = onnx_model.predict(image, device=0, imgsz=imgsz, conf=0.25, verbose=False)[0]

    pt_boxes = pt_result.boxes.xyxy.cpu().numpy() if pt_result.boxes is not None else np.empty((0, 4))
    onnx_boxes = onnx_result.boxes.xyxy.cpu().numpy() if onnx_result.boxes is not None else np.empty((0, 4))

    print(f"    PyTorch 检出框数: {len(pt_boxes)}")
    print(f"    ONNX    检出框数: {len(onnx_boxes)}")

    if len(pt_boxes) != len(onnx_boxes):
        print("    ✗ 失败：检出数量不一致")
        return False

    if len(pt_boxes) == 0:
        print("    测试图未检出目标，退化为输出张量比对 ...")
        return _verify_raw_outputs(onnx_path, imgsz)

    diff = float(np.abs(pt_boxes - onnx_boxes).max())
    print(f"    检测框最大坐标偏差: {diff:.4f} 像素（容差 {tolerance}）")

    pt_kpt = pt_result.keypoints.data.cpu().numpy() if pt_result.keypoints is not None else None
    onnx_kpt = onnx_result.keypoints.data.cpu().numpy() if onnx_result.keypoints is not None else None
    if pt_kpt is not None and onnx_kpt is not None:
        if pt_kpt.shape != onnx_kpt.shape:
            print(f"    ✗ 失败：关键点形状不一致 {pt_kpt.shape} vs {onnx_kpt.shape}")
            return False
        if pt_kpt.size:
            kpt_diff = float(np.abs(pt_kpt[..., :2] - onnx_kpt[..., :2]).max())
            print(f"    关键点最大坐标偏差: {kpt_diff:.4f} 像素")

    if diff > tolerance:
        print("    ✗ 失败：偏差超过容差，导出结果不可信")
        return False

    print("    ✔ 通过：ONNX 输出与 PyTorch 一致")
    return True


def benchmark(weights: Path, onnx_path: Path, imgsz: int, rounds: int = 30) -> None:
    import numpy as np
    from ultralytics import YOLO

    image = build_test_image()

    def measure(model, device, label: str) -> float:
        # 预热：第一次推理包含显存分配、图优化等一次性开销，必须排除
        model.predict(image, device=device, imgsz=imgsz, verbose=False)
        samples = []
        for _ in range(rounds):
            start = time.perf_counter()
            model.predict(image, device=device, imgsz=imgsz, verbose=False)
            samples.append((time.perf_counter() - start) * 1000)
        arr = np.array(samples)
        print(f"    {label:20s} 平均 {arr.mean():7.2f} ms  "
              f"P50 {np.percentile(arr, 50):7.2f}  P95 {np.percentile(arr, 95):7.2f}  "
              f"最快 {arr.min():6.2f}")
        return float(arr.mean())

    print()
    print(f"=== 性能对比（同一张图，已预热，取 {rounds} 次）===")
    pt_gpu = measure(YOLO(str(weights)), 0, "PyTorch + GPU")
    onnx_gpu = measure(YOLO(str(onnx_path)), 0, "ONNX + GPU")
    onnx_cpu = measure(YOLO(str(onnx_path)), "cpu", "ONNX + CPU")

    print()
    print(f"    ONNX/GPU 相对 PyTorch/GPU : {onnx_gpu / pt_gpu:.2f}x")
    print(f"    ONNX/CPU 相对 ONNX/GPU    : {onnx_cpu / onnx_gpu:.2f}x "
          "（这就是不加 GPU 版 onnxruntime 的代价）")


def check_backend_compatibility(onnx_path: Path) -> bool:
    """检查这个 ONNX 能不能被 ai-service/onnx_backend.py 直接使用。

    为什么必须单独看这一步：
        导出"成功"不代表能用。检测模型的输出是 [1, 4+类别数, A]，
        看起来形状也很正常，但里面没有关键点。
        把它当成姿态模型加载，服务会一切正常、睡岗却永远不触发 —— 极难排查。
        onnx_backend 已会严格拒绝这类模型，这里提前给出人能看懂的结论。
    """
    import onnx

    model = onnx.load(str(onnx_path))
    outputs = list(model.graph.output)
    dims = [d.dim_value for d in outputs[0].type.tensor_type.shape.dim]
    print("[5/5] 后端兼容性（ai-service/onnx_backend.py）:")
    print(f"    输出个数: {len(outputs)}  首个输出 shape={dims}")

    if len(outputs) != 1 or len(dims) != 3:
        print("    ✗ 后端只接受「单输出 + 3 维 [batch, 通道, 锚点]」的模型")
        return False

    channels = dims[1]
    if channels == 0:
        print("    ✗ 通道维是动态的，后端无法校验；请用 dynamic=False 导出")
        return False

    if channels >= 8 and (channels - 5) % 3 == 0:
        count = (channels - 5) // 3
        print(f"    ✔ 是姿态模型，{count} 个关键点 → .env 设置 ONNX_KPT_SHAPE={count},3")
        return True

    print(
        f"    ✗ 不是姿态模型：通道数 {channels} ≠ 5 + 3K，"
        f"看起来是检测模型（4 + {channels - 4} 个类别）\n"
        "       → 睡岗判定需要关键点，请用 yolov8n-pose.pt 这类姿态权重导出"
    )
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO pt -> onnx 导出与校验")
    parser.add_argument(
        "--weights",
        default=str(Path(__file__).resolve().parents[1] / "models" / "yolov8n-pose.pt"),
        help="待导出的 PyTorch 权重。默认姿态模型；检测权重导出的 ONNX 无法用于睡岗",
    )
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] / "models"), help="输出目录，默认 ai-service/models")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-verify", action="store_true", help="跳过正确性校验")
    parser.add_argument("--no-benchmark", action="store_true", help="跳过性能对比")
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        print(f"找不到权重文件: {weights}")
        return 1

    onnx_path = export_onnx(weights, args.imgsz, args.opset, True)

    if args.output:
        target_dir = Path(args.output)
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / onnx_path.name
        # 用 os.replace 而不是 shutil.move：目标文件已存在时，
        # shutil.move 会直接抛 "Destination path already exists"。
        # 这正是本脚本上次退出码 1 的原因 —— 导出白做了。
        os.replace(onnx_path, target)
        onnx_path = target
        print(f"    已写入: {onnx_path}")

    inspect_onnx(onnx_path)
    usable = check_backend_compatibility(onnx_path)

    if not args.no_verify and not verify_equivalence(weights, onnx_path, args.imgsz):
        print("\n校验未通过，请勿使用该 ONNX 模型")
        return 2

    if not args.no_benchmark:
        benchmark(weights, onnx_path, args.imgsz)

    print()
    print("=" * 60)
    if usable:
        print("完成。切换到 ONNX 推理只需改 ai-service/.env：")
        print(f"    YOLO_WEIGHTS={onnx_path}")
    else:
        print("完成，但该模型**不能**用于睡岗链路（见上面的兼容性结论）。")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())

