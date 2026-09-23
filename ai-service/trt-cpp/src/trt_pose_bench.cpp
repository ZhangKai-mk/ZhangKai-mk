// trt_pose_bench —— TensorRT 引擎基准/体检工具（纯 C++，不依赖 Python）
//
// ============================================================================
// 它回答什么问题
// ============================================================================
// 1. 这个引擎**能不能被本机的 libnvinfer 读**？（版本是否配套）
// 2. 它的输入/输出到底是什么形状、什么精度？（避免"喂错 dtype/尺寸"这类
//    只在执行时才报错的坑）
// 3. 单次前向的真实耗时是多少？（用 CUDA event 计时，只含**网络前向**，
//    不含 letterbox/解码/NMS —— 与 quant_speed.py 的引擎口径一致）
// 4. 输出是否正常（finite、非全零）？—— 量化坏掉的分支会静默输出 0，
//    这个检查是发现"又快又小但没用"的引擎的最快方式。
//
// 用法：
//   ./trt_pose_bench --engine ../../models/change/yolov8n-pose_fp16.engine --rounds 50
//   ./trt_pose_bench --engine xxx.engine --input-binary in.bin --dump-output out.bin
//
// 输入数据来源：
//   --input-binary 读一个**裸张量**文件（按引擎的 dtype/shape，C 序）。
//   不内置图片解码是有意的：本工具只测网络前向，图像预处理属于 Python 侧
//   （onnx_backend._preprocess），保持"前后处理只有一份实现"这个约定。
//   真实图片的对照请用：
//     python check_backend.py --weights xxx.engine --backend tensorrt --compare

#include "trt_pose_engine.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

void print_tensor(const char* tag, const TrtPoseTensorInfo& info) {
    std::printf("  %-6s %-16s dtype=%-8s shape=[", tag, info.name,
                info.dtype == TRT_POSE_DTYPE_FLOAT32   ? "float32"
                : info.dtype == TRT_POSE_DTYPE_FLOAT16 ? "float16"
                                                       : "其它");
    for (int axis = 0; axis < info.ndims; ++axis) {
        std::printf("%s%d", axis == 0 ? "" : ",", info.dims[axis]);
    }
    std::printf("] 元素数=%lld\n", info.elements);
}

size_t bytes_of(const TrtPoseTensorInfo& info) {
    const size_t element = info.dtype == TRT_POSE_DTYPE_FLOAT16 ? 2 : 4;
    return static_cast<size_t>(info.elements) * element;
}

double percentile(const std::vector<double>& sorted, double ratio) {
    if (sorted.empty()) return 0.0;
    const double position = ratio * static_cast<double>(sorted.size() - 1);
    const size_t low = static_cast<size_t>(position);
    const size_t high = std::min(low + 1, sorted.size() - 1);
    const double weight = position - static_cast<double>(low);
    return sorted[low] * (1.0 - weight) + sorted[high] * weight;
}

struct Args {
    std::string engine;
    std::string input_binary;
    std::string dump_output;
    int rounds = 50;
    int warmup = 10;
};

bool parse_args(int argc, char** argv, Args* args) {
    for (int index = 1; index < argc; ++index) {
        const std::string key = argv[index];
        auto next = [&](std::string* out) {
            if (index + 1 >= argc) return false;
            *out = argv[++index];
            return true;
        };
        if (key == "--engine") {
            if (!next(&args->engine)) return false;
        } else if (key == "--input-binary") {
            if (!next(&args->input_binary)) return false;
        } else if (key == "--dump-output") {
            if (!next(&args->dump_output)) return false;
        } else if (key == "--rounds") {
            std::string value;
            if (!next(&value)) return false;
            args->rounds = std::max(1, std::atoi(value.c_str()));
        } else if (key == "--warmup") {
            std::string value;
            if (!next(&value)) return false;
            args->warmup = std::max(0, std::atoi(value.c_str()));
        } else if (key == "-h" || key == "--help") {
            return false;
        } else {
            std::fprintf(stderr, "未知参数：%s\n", key.c_str());
            return false;
        }
    }
    return !args->engine.empty();
}

void usage() {
    std::printf(
        "用法：trt_pose_bench --engine <引擎文件> [--rounds 50] [--warmup 10]\n"
        "                      [--input-binary <裸张量.bin>] [--dump-output <out.bin>]\n");
}

}  // namespace

int main(int argc, char** argv) {
    // 输出可能被重定向到文件，此时 stdout 是全缓冲的；
    // 进程若被 timeout/异常打断，缓冲里的结论会全部丢失（与项目 C++ 测试同一处理）。
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // 体检工具就是要看 TensorRT 说了什么（例如“引擎是在别的设备上建的”这类警告），
    // 所以这里默认打开全量日志；用户显式设过就尊重用户的值（overwrite=0）。
    setenv("TRT_POSE_VERBOSE", "1", 0);

    Args args;
    if (!parse_args(argc, argv, &args)) {
        usage();
        return 2;
    }

    std::printf("================================================================\n");
    std::printf("TensorRT 引擎体检\n");
    std::printf("================================================================\n");
    std::printf("  header 版本 : %s（编译本工具时用的头文件）\n", trt_pose_header_version());
    std::printf("  运行库版本  : %s（当前进程实际加载的 libnvinfer）\n", trt_pose_library_version());
    std::printf("  引擎文件    : %s\n", args.engine.c_str());

    char error[4096] = {0};
    TrtPoseEngine* engine = trt_pose_create(args.engine.c_str(), error, sizeof(error));
    if (engine == nullptr) {
        std::printf("✗ 引擎加载失败：\n%s\n", error);
        return 1;
    }

    TrtPoseTensorInfo input{};
    if (!trt_pose_input_info(engine, 0, &input)) {
        std::printf("✗ 读输入描述失败\n");
        trt_pose_destroy(engine);
        return 1;
    }
    const int output_count = trt_pose_output_count(engine);
    std::vector<TrtPoseTensorInfo> outputs(static_cast<size_t>(output_count));
    for (int index = 0; index < output_count; ++index) {
        if (!trt_pose_output_info(engine, index, &outputs[static_cast<size_t>(index)])) {
            std::printf("✗ 读输出描述失败（index %d）\n", index);
            trt_pose_destroy(engine);
            return 1;
        }
    }

    std::printf("  动态形状    : %s\n", trt_pose_is_dynamic(engine) ? "是" : "否");
    print_tensor("input", input);
    for (int index = 0; index < output_count; ++index) {
        print_tensor("output", outputs[static_cast<size_t>(index)]);
    }

    // ---- 准备显存 ----
    void* input_dev = nullptr;
    std::vector<void*> output_dev(static_cast<size_t>(output_count), nullptr);
    const size_t input_bytes = bytes_of(input);
    if (cudaMalloc(&input_dev, input_bytes) != cudaSuccess) {
        std::printf("✗ cudaMalloc(输入 %zu 字节) 失败\n", input_bytes);
        trt_pose_destroy(engine);
        return 1;
    }
    for (int index = 0; index < output_count; ++index) {
        const size_t bytes = bytes_of(outputs[static_cast<size_t>(index)]);
        if (cudaMalloc(&output_dev[static_cast<size_t>(index)], bytes) != cudaSuccess) {
            std::printf("✗ cudaMalloc(输出 %d，%zu 字节) 失败\n", index, bytes);
            cudaFree(input_dev);
            trt_pose_destroy(engine);
            return 1;
        }
    }

    // ---- 输入数据 ----
    std::vector<char> host_input(input_bytes, 0);
    if (!args.input_binary.empty()) {
        std::ifstream stream(args.input_binary, std::ios::binary | std::ios::ate);
        if (!stream) {
            std::printf("✗ 打不开输入文件 %s\n", args.input_binary.c_str());
            return 1;
        }
        const std::streamsize size = stream.tellg();
        if (static_cast<size_t>(size) != input_bytes) {
            // 尺寸不符是"喂错 dtype"最典型的表现（fp16 引擎喂了 fp32 数据会差一倍）
            std::printf("✗ 输入文件大小 %lld 字节，引擎需要 %zu 字节（dtype/形状不符？）\n",
                        static_cast<long long>(size), input_bytes);
            return 1;
        }
        stream.seekg(0, std::ios::beg);
        stream.read(host_input.data(), size);
    } else {
        std::printf("  （未指定 --input-binary，用全 0 输入测速；只验证耗时与数值有效性）\n");
    }
    cudaMemcpy(input_dev, host_input.data(), input_bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    auto run_once = [&]() {
        return trt_pose_infer(engine, input_dev, output_dev.data(), stream, error, sizeof(error));
    };

    for (int index = 0; index < args.warmup; ++index) {
        if (run_once() != 0) {
            std::printf("✗ 预热推理失败（第 %d 次）：\n%s\n", index + 1, error);
            return 1;
        }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        std::printf("✗ 预热后同步失败：%s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(args.rounds));
    for (int index = 0; index < args.rounds; ++index) {
        cudaEventRecord(start, stream);
        if (run_once() != 0) {
            std::printf("✗ 推理失败（第 %d 次）：\n%s\n", index + 1, error);
            return 1;
        }
        cudaEventRecord(stop, stream);
        cudaEventSynchronize(stop);
        float milliseconds = 0.0f;
        cudaEventElapsedTime(&milliseconds, start, stop);
        samples.push_back(static_cast<double>(milliseconds));
    }

    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    double total = 0.0;
    for (double value : samples) total += value;
    std::printf("\n  纯网络耗时（%d 次，已预热 %d 次，CUDA event 计时）\n", args.rounds, args.warmup);
    std::printf("    平均 %.3f ms   P50 %.3f   P95 %.3f   最小 %.3f   最大 %.3f\n",
                total / static_cast<double>(samples.size()), percentile(sorted, 0.50),
                percentile(sorted, 0.95), sorted.front(), sorted.back());
    std::printf("    换算 5 路 × 4fps：P95 × 20 = %.1f ms/秒（GPU 上由显卡承担）\n",
                percentile(sorted, 0.95) * 20.0);

    // ---- 输出有效性 ----
    // 量化坏掉的引擎会静默输出全 0（见 docs/model-quantization-benchmark.md 的
    // INT8 朴素静态量化案例），光看形状和耗时是发现不了的。
    bool valid = true;
    for (int index = 0; index < output_count; ++index) {
        const TrtPoseTensorInfo& info = outputs[static_cast<size_t>(index)];
        const size_t elements = static_cast<size_t>(info.elements);
        std::vector<char> raw(bytes_of(info));
        cudaMemcpy(raw.data(), output_dev[static_cast<size_t>(index)], raw.size(),
                   cudaMemcpyDeviceToHost);
        bool all_zero = true;
        bool all_finite = true;
        if (info.dtype == TRT_POSE_DTYPE_FLOAT32) {
            const float* values = reinterpret_cast<const float*>(raw.data());
            for (size_t i = 0; i < elements; ++i) {
                if (values[i] != 0.0f) all_zero = false;
                if (!std::isfinite(values[i])) all_finite = false;
            }
        } else {
            // fp16 不做逐元素判断，只按非零字节粗判（避免引入半精度转换的依赖）
            for (size_t i = 0; i < raw.size(); ++i) {
                if (raw[i] != 0) all_zero = false;
            }
        }
        std::printf("  输出[%d] 全零=%s 全有限=%s\n", index, all_zero ? "是" : "否",
                    all_finite ? "是" : "否");
        if (all_zero && !args.input_binary.empty()) {
            std::printf("    ⚠️ 有输入却输出全零 → 引擎可能已被量化破坏（功能静默失效）\n");
            valid = false;
        }
        if (!all_finite) valid = false;

        if (!args.dump_output.empty() && index == 0) {
            std::ofstream out(args.dump_output, std::ios::binary);
            out.write(raw.data(), static_cast<std::streamsize>(raw.size()));
            std::printf("    原始输出已写入 %s（%zu 字节，可由 Python 侧解码比对）\n",
                        args.dump_output.c_str(), raw.size());
        }
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaStreamDestroy(stream);
    cudaFree(input_dev);
    for (void* pointer : output_dev) cudaFree(pointer);
    trt_pose_destroy(engine);

    std::printf("\n%s\n", valid ? "结论：✔ 引擎可加载、可执行、输出有效"
                                : "结论：✗ 引擎有异常，见上面提示");
    return valid ? 0 : 1;
}
