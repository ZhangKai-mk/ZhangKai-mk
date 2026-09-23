#!/bin/bash
# ============================================================================
# 生成图片校验测试用的夹具（四种格式各一张）
#
# 用法：backend-cpp/tests/make_fixtures.sh [输出目录]   （默认 /tmp/imgfix）
#
# 为什么用 ffmpeg 生成而不是把图片提交进仓库：
#   1. 二进制夹具进仓库会让仓库变大，且 diff 不可读；
#   2. ffmpeg 本来就是本项目的依赖（AI 服务用它转推流），不引入新东西；
#   3. 尺寸是固定的 64x48，测试断言里可以直接写死。
#
# 为什么不用 Python+Pillow 生成：image_probe 的意义就是替代 Pillow，
# 测试夹具不应该反过来依赖被替代的库 —— 否则 Pillow 一升级，夹具就变了。
# ============================================================================

set -euo pipefail

OUT_DIR="${1:-/tmp/imgfix}"
mkdir -p "${OUT_DIR}"

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "!!! 未找到 ffmpeg，无法生成夹具"
    echo "    Debian/Ubuntu: sudo apt-get install -y ffmpeg"
    exit 1
fi

echo "生成夹具到 ${OUT_DIR}"
for ext in png jpg bmp webp; do
    # testsrc 是 ffmpeg 内置的彩条测试图，不需要外部素材
    ffmpeg -hide_banner -loglevel error \
        -f lavfi -i "testsrc=size=64x48:duration=1" \
        -frames:v 1 -y "${OUT_DIR}/t.${ext}"
    printf "  t.%-5s %s 字节\n" "${ext}" "$(stat -c %s "${OUT_DIR}/t.${ext}")"
done

echo
echo "完成。运行测试："
echo "    ./build/image_probe_test ${OUT_DIR}"
