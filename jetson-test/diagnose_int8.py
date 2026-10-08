#!/usr/bin/env python
"""INT8 引擎建不起来时的一键诊断：依次试几种建法，告诉你哪种能成。

============================================================================
为什么需要这个脚本
============================================================================
在 Xavier（Volta, sm_72）上用 **QDQ 图** 建 INT8 引擎，TRT 8.5 常见的结局是：

    [W] Skipping tactic 0x...1b due to exception Assertion t.size() >= s.size() failed.
        Mismatch between node and runner quantizations
    [E] Error[10]: [optimizer.cpp::computeCosts::3728] Could not find any implementation for node
        PWN(PWN(/model.0/act/Sigmoid), PWN(/model.0/act/Mul))

`PWN(Sigmoid, Mul)` = SiLU。QDQ 图是**强类型**的：SiLU 的输入/输出被 Q/DQ 声明为 INT8，
于是 TRT 必须找 **INT8 的 SiLU 内核**；Volta 上 TRT 8.5 恰好没有，强类型下又无法回退到
fp16/fp32 → 直接"找不到实现"。同一张图在 Ada/Ampere（开发机的 RTX）上能建，就是因为
新架构有 INT8 SiLU 内核。

所以这里不去猜，而是**把几种建法都试一遍**，看哪条路在你这块板上真的通：

    gpu-int8            QDQ + --int8                               （就是失败的那条，留作基线）
    gpu-int8-fp16       QDQ + --int8 --fp16                         （给非 INT8 层留 fp16 兜底）
    dla-int8            QDQ + --int8 + DLA0                         （★ Xavier 的 INT8 主场）
    dla-int8-fp16       QDQ + --int8 --fp16 + DLA0
    implicit-int8       fp32 图 + --int8（隐式量化，不用 QDQ）
    implicit-dla-int8   fp32 图 + --int8 + DLA0

**为什么把 DLA 排在最前面**：Xavier 有 2 个 NVDLA，INT8 是它的原生精度；而 GPU 端的 INT8
在 Volta 上本来就是个半残的支持。Jetson 上跑 INT8 的正确姿势基本就是走 DLA。

用法（在板上，jetson-test 目录下）：
    python3 diagnose_int8.py                    # 依次试，遇到第一个成功就停下
    python3 diagnose_int8.py --all              # 全都试一遍（想知道有几条路可走时用）
    python3 diagnose_int8.py --only dla-int8    # 只试某一种
    python3 diagnose_int8.py --timeout 1800     # 单个变体的超时（秒），默认 1800

结果写在 `experiments/int8_probe/`：成功的话有 `.engine` 文件，还有一份 `report.md`。
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _paths import AI_SERVICE_DIR  # noqa: E402
from quant_speed import find_trtexec  # noqa: E402  （与其它脚本共用同一套 trtexec 探测）

PROBE_DIR = HERE / "experiments" / "int8_probe"
TRTEXEC_DEFAULT = find_trtexec()

# (名字, 用哪张 ONNX, 额外参数, 说明)
# 顺序 = 尝试优先级：脚本默认遇到第一个成功就停，所以最可能成功的放前面。
VARIANTS: List[Tuple[str, str, List[str], str]] = [
    ("dla-int8", "qdq", ["--int8", "--useDLACore=0", "--allowGPUFallback"],
     "★ QDQ + --int8 + DLA0：Xavier 的 INT8 主场，最值得期待"),
    ("dla-int8-fp16", "qdq", ["--int8", "--fp16", "--useDLACore=0", "--allowGPUFallback"],
     "QDQ + --int8 --fp16 + DLA0（非 INT8 层用 fp16 兜底）"),
    ("gpu-int8-fp16", "qdq", ["--int8", "--fp16"],
     "QDQ + --int8 --fp16：纯 GPU，让非 INT8 层有 fp16 兜底"),
    ("gpu-int8", "qdq", ["--int8"],
     "QDQ + --int8：就是当前失败的那条，作为基线复现"),
    ("implicit-dla-int8", "fp32", ["--int8", "--useDLACore=0", "--allowGPUFallback"],
     "fp32 图 + --int8 + DLA0（隐式量化，不用 QDQ）"),
    ("implicit-int8", "fp32", ["--int8"],
     "fp32 图 + --int8（隐式量化，TRT 8.x 的老路子；没有校准器时看它怎么报错）"),
]


def find_onnx(kind: str, artifact_dir: Path) -> Optional[Path]:
    """找两种源图：QDQ 量化图（int8 静态）与原始 fp32 图。"""
    if kind == "qdq":
        candidates = [artifact_dir / "yolov8n-pose_int8_static_exclHead.onnx"]
    else:
        candidates = [
            AI_SERVICE_DIR / "models" / "change" / "yolov8n-pose.onnx",
            AI_SERVICE_DIR / "models" / "yolov8n-pose.onnx",
        ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def error_lines(output: str, limit: int = 3) -> List[str]:
    """从 trtexec 的长输出里挑出真正有用的错误行（[E] 优先，其次 assertion/异常）。"""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    hard = [line for line in lines if "[E]" in line or "ERROR:" in line
            or "Error Code" in line]
    if hard:
        return hard[-limit:]
    interesting = [line for line in lines if "Could not find" in line
                   or "Assertion" in line or "not supported" in line]
    return interesting[-limit:] or lines[-limit:]


def probe_toolchain(trtexec: str) -> Dict[str, object]:
    """先摸清工具链：trtexec 支持哪些参数、有没有 python 版 TensorRT。"""
    info: Dict[str, object] = {"trtexec": trtexec, "help_ok": False}
    try:
        process = subprocess.run([trtexec, "--help"], capture_output=True, text=True,
                                 timeout=120, check=False)
        text = process.stdout + process.stderr
        info["help_ok"] = bool(text.strip())
        for flag in ("--int8", "--fp16", "--useDLACore", "--allowGPUFallback", "--calib"):
            info[flag] = flag in text
    except Exception as error:  # noqa: BLE001
        info["help_error"] = f"{type(error).__name__}: {error}"
    try:
        import tensorrt  # noqa: F401

        info["python_tensorrt"] = getattr(tensorrt, "__version__", "已安装")
    except Exception as error:  # noqa: BLE001
        info["python_tensorrt"] = f"未安装（{type(error).__name__}）"
    return info


def run_variant(name: str, onnx: Path, extra: List[str], trtexec: str,
                timeout: int, timing_cache: Path) -> Dict[str, object]:
    """跑一种建法。成功判据用「引擎文件是否真的落盘」：没建成绝不会写出文件。"""
    engine = PROBE_DIR / f"{name}.engine"
    if engine.exists():
        engine.unlink()
    command = [trtexec, f"--onnx={onnx}", f"--saveEngine={engine}",
               f"--timingCacheFile={timing_cache}", *extra]
    print(f"\n{'=' * 78}\n[{name}] {' '.join(extra)}\n  源图：{onnx.name}\n  命令：{' '.join(command)}\n{'=' * 78}")
    started = time.perf_counter()
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                                 check=False)
        output = process.stdout + process.stderr
        code = process.returncode
    except subprocess.TimeoutExpired:
        return {"name": name, "ok": False, "seconds": timeout, "rc": "超时",
                "errors": [f"超过 {timeout}s 仍未结束（用 --timeout 调大，或先试别的变体）"]}
    seconds = round(time.perf_counter() - started, 1)

    if engine.exists():
        size = engine.stat().st_size / 1024 / 1024
        print(f"  ✅ 成功：{engine.name}  {size:.2f} MB  用时 {seconds:.0f}s")
        return {"name": name, "ok": True, "seconds": seconds, "rc": code,
                "size_mb": round(size, 2), "extra": extra, "engine": str(engine),
                "errors": []}

    errors = error_lines(output)
    print(f"  ❌ 失败（退出码 {code}，用时 {seconds:.0f}s）：")
    for line in errors:
        print(f"     {line[:160]}")
    return {"name": name, "ok": False, "seconds": seconds, "rc": code, "errors": errors}


def write_report(toolchain: Dict, results: Sequence[Dict], trtexec: str) -> Path:
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    path = PROBE_DIR / "report.md"
    lines = ["# INT8 引擎建法诊断（Jetson / TensorRT 8.x）", "",
             f"> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}　trtexec：`{trtexec}`", "",
             "## 工具链", "", "| 项 | 值 |", "|---|---|"]
    for key, value in toolchain.items():
        lines.append(f"| {key} | {value} |")
    lines += ["", "## 各变体结果", "", "| 变体 | 参数 | 结果 | 用时s | 引擎MB | 关键报错 |",
              "|---|---|---|---|---|---|"]
    for row in results:
        extra = " ".join(row.get("extra") or [])
        lines.append(f"| {row['name']} | `{extra}` | {'✅ 成功' if row['ok'] else '❌ 失败'} | "
                     f"{row['seconds']} | {row.get('size_mb', '-')} | "
                     f"{(row['errors'][0][:90] if row['errors'] else '-')} |")
    ok = [row for row in results if row["ok"]]
    lines += ["", "## 结论", ""]
    if ok:
        best = ok[0]
        lines.append(f"能建成的是 **{best['name']}**（`{' '.join(best.get('extra') or [])}`）。")
        lines.append("")
        lines.append("复现命令（fp32/fp16 引擎已存在会自动跳过，不会重建）：")
        lines.append("")
        lines.append("```bash")
        lines.append(f"python3 jetson_bench.py engine "
                     f"--int8-extra-flags \"{' '.join(best.get('extra') or [])}\" \\")
        lines.append("    --workspace-mib 1024")
        lines.append("```")
    else:
        lines.append("所有走 GPU/DLA 的 INT8 建法都没成功。")
        lines.append("")
        lines.append("下一步只有两条路：")
        lines.append("")
        lines.append("1. **隐式 INT8 + 校准缓存**（TRT 8.x 的原生 INT8 路线）：")
        lines.append("   需要一个 `IInt8Calibrator` 从 calib.npz 生成校准缓存，然后")
        lines.append("   `trtexec --int8 --calib=calib.cache`。前提是板上装了 python 版 TensorRT")
        lines.append("   （`python3 -c \"import tensorrt\"`）或能编 C++。")
        lines.append("2. **就用 fp16 引擎**（板上已经建好了）：Xavier 上 fp16 通常能拿到 2~3×")
        lines.append("   提升、精度零损失；INT8 在 Volta 上内核覆盖不全、精度还更差（漏检）。")
        lines.append("   把 ORT 的 INT8 ONNX 结果作为对照组，结论一样完整。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="INT8 引擎建法诊断：逐个试，看哪条路在板上能通",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--artifact-dir", default=str(AI_SERVICE_DIR / "models" / "change" / "quant"))
    parser.add_argument("--trtexec", default=TRTEXEC_DEFAULT,
                        help="trtexec 路径（留空就用自动探测的结果；也认环境变量 TRTEXEC）")
    parser.add_argument("--timeout", type=int, default=1800, help="单变体超时（秒）")
    parser.add_argument("--only", default="", help="只试指定变体（逗号分隔，见 --list）")
    parser.add_argument("--all", action="store_true", help="全部试完（默认遇到成功就停）")
    parser.add_argument("--list", action="store_true", help="只列出变体")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.list:
        for name, source, extra, note in VARIANTS:
            print(f"{name:<20} {' '.join(extra):<45} {note}")
        return 0

    trtexec = shlex.split(args.trtexec)[0] if args.trtexec else TRTEXEC_DEFAULT
    if not Path(trtexec).exists():
        print(f"❌ 找不到 trtexec：{trtexec}（用 --trtexec 指定）")
        return 1

    toolchain = probe_toolchain(trtexec)
    print("=" * 78)
    print("工具链体检")
    print("=" * 78)
    for key, value in toolchain.items():
        print(f"  {key:<18} {value}")
    if not toolchain.get("--useDLACore"):
        print("  ⚠️ 这个 trtexec 不认识 --useDLACore，DLA 相关变体会直接失败")
    if not toolchain.get("--int8"):
        print("  ℹ️ 这个 trtexec 不认识 --int8 —— TRT 10+ 已移除这个开关，"
              "精度由图内张量类型决定。\n"
              "     本脚本是给 TRT 8.x（JetPack 5.x）用的；在 TRT 10+ 上用 QDQ 图直接建就行")

    artifact_dir = Path(args.artifact_dir)
    selected = [row for row in VARIANTS
                if not args.only or row[0] in {item.strip() for item in args.only.split(",")}]
    if not selected:
        print("没有匹配的变体，用 --list 看名字")
        return 2

    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    timing_cache = PROBE_DIR / "timing.cache"
    results: List[Dict] = []
    for name, source, extra, _note in selected:
        onnx = find_onnx(source, artifact_dir)
        if onnx is None:
            print(f"\n[{name}] 跳过：找不到 {source} 源 ONNX")
            results.append({"name": name, "ok": False, "seconds": 0, "rc": "缺源图",
                            "extra": extra, "errors": ["找不到源 ONNX"]})
            continue
        row = run_variant(name, onnx, extra, trtexec, args.timeout, timing_cache)
        row["extra"] = extra
        results.append(row)
        if row["ok"] and not args.all:
            print("\n遇到第一个成功的就停下（想全试完加 --all）")
            break

    report = write_report(toolchain, results, trtexec)
    ok = [row for row in results if row["ok"]]
    print(f"\n{'=' * 78}")
    if ok:
        best = ok[0]
        print(f"✅ 可用的建法是 {best['name']}：{' '.join(best.get('extra') or [])}")
        print(f"   接着跑（fp32/fp16 引擎已存在会自动跳过）：")
        print(f"     python3 jetson_bench.py engine \\")
        print(f"         --int8-extra-flags \"{' '.join(best.get('extra') or [])}\" --workspace-mib 1024")
    else:
        print("❌ 试过的建法都没成功 —— 报告里写了剩下两条路（隐式INT8+校准 / 就用 fp16）")
    print(f"   详细结果：{report}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
