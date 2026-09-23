#!/bin/bash
# 构建 trt_pose C++ 推理库 + 基准工具 + 测试
#
# 为什么需要这个脚本而不是让使用者自己敲 cmake：
#   1. 构建后要把 .so 的位置告诉 Python 侧（tensorrt_backend.py 会去
#      trt-cpp/build/ 找），路径写错的表现是"后端加载失败"，
#      用脚本统一一处，避免文档和代码各写一份。
#   2. 顺手把环境自检（TensorRT/CUDA 是否齐、版本是否与引擎配套）跑出来，
#      这些信息出问题时是排查的第一现场。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${HERE}/build"
JOBS="${JOBS:-$(nproc)}"

echo "==> 1/3 环境自检"
missing=0
for header in /usr/include/x86_64-linux-gnu/NvInfer.h; do
    if [ -f "${header}" ]; then
        echo "    ✔ 头文件 ${header}"
    else
        echo "    ✗ 缺少 ${header} → sudo apt install libnvinfer-dev libnvinfer-headers-dev"
        missing=1
    fi
done
if ls /usr/lib/x86_64-linux-gnu/libnvinfer.so.* >/dev/null 2>&1; then
    echo "    ✔ 运行库 $(ls /usr/lib/x86_64-linux-gnu/libnvinfer.so.11.* | head -1)"
else
    echo "    ✗ 找不到 libnvinfer 运行库"
    missing=1
fi
if [ -f /usr/local/cuda/lib64/libcudart.so ] || [ -f /usr/local/cuda-13.3/lib64/libcudart.so ]; then
    echo "    ✔ CUDA 运行时"
else
    echo "    ✗ 找不到 libcudart（装 CUDA Toolkit 或改 CMakeLists 的 CUDA_ROOT）"
    missing=1
fi
[ "${missing}" -eq 0 ] || { echo "环境不完整，已中止"; exit 1; }

echo "==> 2/3 配置 + 编译（${JOBS} 线程）"
cmake -S "${HERE}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"${JOBS}"

echo "==> 3/3 完成"
echo "    推理库   : ${BUILD_DIR}/libtrt_pose.so   （Python 侧 ctypes 会来这里找）"
echo "    基准工具 : ${BUILD_DIR}/trt_pose_bench"
echo
echo "    跑测试（需要已有引擎）："
echo "      ${BUILD_DIR}/test_trt_pose"
echo "    体检一个引擎："
echo "      ${BUILD_DIR}/trt_pose_bench --engine ${HERE}/../../models/change/yolov8n-pose_fp16.engine"
echo "    接到项目里："
echo "      # ai-service/.env"
echo "      INFERENCE_BACKEND=tensorrt"
echo "      YOLO_WEIGHTS=models/change/yolov8n-pose_fp16.engine"
echo "      cd .. && python check_backend.py"
