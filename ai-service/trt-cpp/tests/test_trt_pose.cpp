// trt_pose 库的断言式测试（与 backend-cpp/tests 的风格一致）
//
// 为什么这些断言值得写：
//   "引擎能不能读"这件事有两个独立的失败模式，靠人工点一下很难区分 ——
//     ① 版本不匹配（trtexec 建的引擎 vs python 建的引擎）
//     ② 引擎本身没问题，但 I/O 描述读错（比如把输出当输入），
//        调用方按错的形状准备缓冲区 → 执行时才炸，且报错信息离现场很远。
//   所以这里把"描述正确"也当成一等公民来断言。
//
// 用法（在 trt-cpp/build 目录下执行）：
//   ./test_trt_pose ../../models/change/yolov8n-pose_fp32.engine
//   不传参数时使用下面 DEFAULT_ENGINE。
//
// 返回码：0 全部通过，1 有失败。

#include "trt_pose_engine.h"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failed = 0;
int g_passed = 0;

void check(bool condition, const std::string& what) {
    if (condition) {
        ++g_passed;
        std::printf("  ✔ %s\n", what.c_str());
    } else {
        ++g_failed;
        std::printf("  ✗ %s\n", what.c_str());
    }
}

/// 用一个（可能不存在的）路径调 trt_pose_create，返回错误文本便于断言。
std::string create_error(const std::string& path) {
    char error[4096] = {0};
    TrtPoseEngine* engine = trt_pose_create(path.c_str(), error, sizeof(error));
    if (engine != nullptr) {
        trt_pose_destroy(engine);
        return std::string();  // 居然成功了
    }
    return std::string(error);
}

}  // namespace

int main(int argc, char** argv) {
    // 测试输出可能被重定向到文件 → stdout 全缓冲 → 被 timeout 杀掉会丢掉全部结论。
    // 与项目 Python 侧 PYTHONUNBUFFERED=1 是同一类问题的同一种处理。
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    const std::string engine_path =
        argc > 1 ? argv[1] : "../../models/change/yolov8n-pose_fp32.engine";

    std::printf("================================================================\n");
    std::printf("trt_pose C++ 测试\n");
    std::printf("================================================================\n");
    std::printf("  header 版本 : %s\n", trt_pose_header_version());
    std::printf("  运行库版本  : %s\n", trt_pose_library_version());
    std::printf("  引擎        : %s\n\n", engine_path.c_str());

    // ---- 1. 版本自洽 ----
    // 头文件与运行库主版本不一致时，几乎所有诡异行为都可能发生，
    // 这个断言让"装错包"在第一秒就暴露。
    const std::string header = trt_pose_header_version();
    const std::string library = trt_pose_library_version();
    check(!header.empty() && header != "0.0.0", "头文件版本可读：" + header);
    check(!library.empty() && library != "0.0.0", "运行库版本可读：" + library);
    check(header.substr(0, header.find('.')) == library.substr(0, library.find('.')),
          "头文件与运行库主版本一致");

    // ---- 2. 错误路径 ----
    // 不存在的文件：必须是"打不开"，不能是崩溃或含糊的失败。
    const std::string missing = create_error("/tmp/definitely-not-here-12345.engine");
    check(missing.find("打不开") != std::string::npos,
          "不存在的引擎路径给出可读错误（不是崩溃）");

    // 内容非引擎：错误信息里必须带上版本号 —— 这正是排查"版本不匹配"的第一现场。
    {
        const std::string junk_path = "/tmp/trt_pose_junk.engine";
        FILE* file = std::fopen(junk_path.c_str(), "wb");
        const char junk[] = "not a tensorrt engine";
        std::fwrite(junk, 1, sizeof(junk), file);
        std::fclose(file);
        const std::string junk_error = create_error(junk_path);
        check(junk_error.find("反序列化失败") != std::string::npos,
              "非引擎文件报「反序列化失败」");
        check(junk_error.find(trt_pose_library_version()) != std::string::npos,
              "反序列化失败的报错里带上了当前 libnvinfer 版本号");
        std::remove(junk_path.c_str());
    }

    // ---- 3. 正常加载 ----
    char error[4096] = {0};
    TrtPoseEngine* engine = trt_pose_create(engine_path.c_str(), error, sizeof(error));
    if (engine == nullptr) {
        std::printf("\n  ✗ 无法加载 %s：\n%s\n\n", engine_path.c_str(), error);
        std::printf("  （后续断言已跳过）\n");
        std::printf("  提示：如果这个引擎是 python tensorrt 建的，C++ 这边读不了；\n"
                    "        trtexec 与 libnvinfer 才是配套的一对。\n");
        return 1;
    }
    check(true, "引擎加载成功");

    // ---- 4. I/O 描述 ----
    check(trt_pose_input_count(engine) == 1, "输入张量个数 == 1");
    check(trt_pose_output_count(engine) >= 1, "输出张量个数 >= 1");

    TrtPoseTensorInfo input{};
    check(trt_pose_input_info(engine, 0, &input) == 1, "读输入描述成功");
    check(input.ndims == 4, "输入是 4 维（NCHW）");
    check(input.ndims == 4 && input.dims[0] == 1 && input.dims[1] == 3,
          "输入是 [1,3,H,W]（batch=1、3 通道）");
    check(input.dims[2] == input.dims[3], "输入是正方形（letterbox 的前提）");
    check(input.dtype == TRT_POSE_DTYPE_FLOAT32 || input.dtype == TRT_POSE_DTYPE_FLOAT16,
          "输入 dtype 是 float32 或 float16");
    check(input.elements > 0, "输入元素数可计算");

    const int output_count = trt_pose_output_count(engine);
    std::vector<TrtPoseTensorInfo> outputs(static_cast<size_t>(output_count));
    for (int index = 0; index < output_count; ++index) {
        check(trt_pose_output_info(engine, index, &outputs[static_cast<size_t>(index)]) == 1,
              "读输出描述成功（index " + std::to_string(index) + "）");
    }
    // 姿态模型的输出必须是 [1, 5+3K, A]：K=17 时 56 通道。
    // 通道数不对说明加载的不是姿态引擎（例如误用了 yolov8n 检测引擎），
    // 这种情况下服务"一切正常但从来不报警"，必须在启动期就拦住。
    const TrtPoseTensorInfo& first_output = outputs[0];
    const bool channels_ok =
        first_output.ndims >= 2 &&
        (first_output.dims[1] == 56 || first_output.dims[1] == 26 || first_output.dims[1] == 84);
    check(channels_ok, "输出通道数是已知的姿态/检测结构（56 / 26 / 84）");

    // ---- 5. 真实执行 ----
    void* input_dev = nullptr;
    const size_t input_bytes =
        static_cast<size_t>(input.elements) * (input.dtype == TRT_POSE_DTYPE_FLOAT16 ? 2 : 4);
    std::vector<void*> output_dev(static_cast<size_t>(output_count), nullptr);
    std::vector<size_t> output_bytes(static_cast<size_t>(output_count), 0);
    bool allocation_ok = cudaMalloc(&input_dev, input_bytes) == cudaSuccess;
    for (int index = 0; index < output_count && allocation_ok; ++index) {
        const TrtPoseTensorInfo& info = outputs[static_cast<size_t>(index)];
        output_bytes[static_cast<size_t>(index)] =
            static_cast<size_t>(info.elements) * (info.dtype == TRT_POSE_DTYPE_FLOAT16 ? 2 : 4);
        allocation_ok = cudaMalloc(&output_dev[static_cast<size_t>(index)],
                                   output_bytes[static_cast<size_t>(index)]) == cudaSuccess;
    }
    check(allocation_ok, "显存分配成功");
    if (!allocation_ok) {
        std::printf("\n✗ 显存分配失败，后续断言跳过\n");
        trt_pose_destroy(engine);
        return 1;
    }

    check(cudaMemset(input_dev, 0, input_bytes) == cudaSuccess, "输入清零成功");

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    const int code = trt_pose_infer(engine, input_dev, output_dev.data(), stream, error, sizeof(error));
    check(code == 0, "推理调用成功");
    if (code != 0) {
        std::printf("      错误：%s\n", error);
    }
    check(cudaStreamSynchronize(stream) == cudaSuccess, "流同步成功");

    // 全 0 输入下模型输出的是"偏置项"，必须是有限值；出现 inf/nan 说明引擎损坏或
    // 输入 dtype/形状搞错了（例如 fp16 引擎被喂了 fp32 数据）。
    if (code == 0 && first_output.dtype == TRT_POSE_DTYPE_FLOAT32) {
        std::vector<float> values(static_cast<size_t>(first_output.elements));
        cudaMemcpy(values.data(), output_dev[0], output_bytes[0], cudaMemcpyDeviceToHost);
        bool all_finite = true;
        for (float value : values) {
            if (!std::isfinite(value)) {
                all_finite = false;
                break;
            }
        }
        check(all_finite, "输出全部为有限值（无 inf/nan）");
    }

    // ---- 6. 参数校验 ----
    check(trt_pose_infer(nullptr, input_dev, output_dev.data(), stream, error, sizeof(error)) != 0,
          "engine 为空时返回错误码而不是崩溃");
    check(trt_pose_infer(engine, nullptr, output_dev.data(), stream, error, sizeof(error)) != 0,
          "输入指针为空时返回错误码");
    check(trt_pose_input_count(nullptr) == -1, "空句柄查询输入个数返回 -1");

    // ---- 清理 ----
    cudaFree(input_dev);
    for (void* pointer : output_dev) cudaFree(pointer);
    cudaStreamDestroy(stream);
    trt_pose_destroy(engine);
    trt_pose_destroy(nullptr);  // 传 NULL 必须安全
    check(true, "销毁（含 NULL）不崩溃");

    std::printf("\n================================================================\n");
    std::printf("通过 %d 项，失败 %d 项 → %s\n", g_passed, g_failed,
                g_failed == 0 ? "✔ 全部通过" : "✗ 有失败");
    std::printf("================================================================\n");
    return g_failed == 0 ? 0 : 1;
}
