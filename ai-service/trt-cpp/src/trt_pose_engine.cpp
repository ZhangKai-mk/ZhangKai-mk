// TensorRT 引擎推理库 —— 实现（C ABI，见 include/trt_pose_engine.h）
//
// 这个文件只做三件事：反序列化引擎、读 I/O 描述、执行前向。
// 任何与"图像/坐标/阈值"有关的东西都不在这里 —— 那些属于 Python 侧，
// 且必须与 ONNX 后端共用同一份代码（见头文件里的职责边界说明）。

#include "trt_pose_engine.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// 日志与错误
// ---------------------------------------------------------------------------
// TensorRT 的所有诊断都走 ILogger。默认 Logger 会把 INFO 级也打出来，
// 一个引擎反序列化能刷上百行 —— 部署到工控机后这种噪音会淹没真正的错误。
//
// 所以这里把「收集」与「打印」分开：
//   * 所有日志都收集进 buffer（失败时随错误信息一起交给调用方，上下文最全）；
//   * 只有 ERROR 级以上才直接打到 stderr，保持启动日志干净；
//   * 需要现场排查时设 TRT_POSE_VERBOSE=1 打开全量输出。
class CollectingLogger : public nvinfer1::ILogger {
public:
    explicit CollectingLogger(int print_severity = static_cast<int>(Severity::kERROR))
        : print_severity_(print_severity) {}

    void log(Severity severity, const char* msg) noexcept override {
        {
            std::lock_guard<std::mutex> guard(mutex_);
            recent_ += msg;
            recent_ += '\n';
            // 只留最后 4KB：出错时真正有用的是最后几条
            if (recent_.size() > 4096) {
                recent_.erase(0, recent_.size() - 4096);
            }
        }
        if (static_cast<int>(severity) <= print_severity_) {
            std::fprintf(stderr, "[TRT] %s\n", msg);
        }
    }

    std::string tail() const {
        std::lock_guard<std::mutex> guard(mutex_);
        return recent_;
    }

private:
    int print_severity_;
    mutable std::mutex mutex_;
    std::string recent_;
};

void set_error(char* err, size_t cap, const std::string& message) {
    if (err == nullptr || cap == 0) return;
    // 截断而不是溢出；留一个字节给 '\0'
    const size_t n = message.size() < cap - 1 ? message.size() : cap - 1;
    std::memcpy(err, message.data(), n);
    err[n] = '\0';
}

TrtPoseDtype to_dtype(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return TRT_POSE_DTYPE_FLOAT32;
        case nvinfer1::DataType::kHALF: return TRT_POSE_DTYPE_FLOAT16;
        default: return TRT_POSE_DTYPE_OTHER;
    }
}

std::string version_string(int encoded) {
    // getInferLibVersion() 是 major*10000 + minor*100 + patch
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%d.%d.%d", encoded / 10000,
                  (encoded / 100) % 100, encoded % 100);
    return buffer;
}

}  // namespace

// ---------------------------------------------------------------------------
// 句柄定义
// ---------------------------------------------------------------------------
struct TrtPoseEngine {
    std::unique_ptr<CollectingLogger> logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;

    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    std::vector<TrtPoseTensorInfo> inputs;
    std::vector<TrtPoseTensorInfo> outputs;
    bool dynamic = false;

    // 执行上下文不是线程安全的（与 onnxruntime 的 InferenceSession 不同），
    // 而项目里多个拉流线程共用一个 detector —— 锁必须在最靠近引擎的这一层。
    std::mutex mutex;
};

const char* trt_pose_header_version(void) {
    static const std::string version =
        std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
        std::to_string(NV_TENSORRT_PATCH);
    return version.c_str();
}

const char* trt_pose_library_version(void) {
    // static：返回的指针要活到进程结束，调用方（ctypes）会直接当字符串读
    static const std::string version = version_string(getInferLibVersion());
    return version.c_str();
}

TrtPoseEngine* trt_pose_create(const char* engine_path, char* err, size_t err_cap) {
    if (engine_path == nullptr) {
        set_error(err, err_cap, "engine_path 为空");
        return nullptr;
    }

    auto handle = std::make_unique<TrtPoseEngine>();
    // TRT_POSE_VERBOSE=1 → 全量日志（排查用）；默认只打 ERROR 以上
    const char* verbose_env = std::getenv("TRT_POSE_VERBOSE");
    const bool verbose = verbose_env != nullptr && verbose_env[0] != '0';
    handle->logger = std::make_unique<CollectingLogger>(
        verbose ? static_cast<int>(nvinfer1::ILogger::Severity::kINFO)
                : static_cast<int>(nvinfer1::ILogger::Severity::kERROR));

    // ---- 读文件 ----
    // 一次性读进内存：引擎反序列化接口要的就是一块连续 buffer。
    std::ifstream stream(engine_path, std::ios::binary | std::ios::ate);
    if (!stream) {
        set_error(err, err_cap, std::string("打不开引擎文件：") + engine_path);
        return nullptr;
    }
    const std::streamsize size = stream.tellg();
    stream.seekg(0, std::ios::beg);
    std::vector<char> blob(static_cast<size_t>(size));
    if (!stream.read(blob.data(), size)) {
        set_error(err, err_cap, std::string("读引擎文件失败：") + engine_path);
        return nullptr;
    }

    // ---- 反序列化 ----
    handle->runtime.reset(nvinfer1::createInferRuntime(*handle->logger));
    if (!handle->runtime) {
        set_error(err, err_cap, "createInferRuntime 失败（TensorRT 运行时初始化异常）");
        return nullptr;
    }
    handle->engine.reset(handle->runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!handle->engine) {
        // 这里是"trtexec 建的引擎 vs python 建的引擎"最容易撞上的地方，
        // 所以报错里必须带上**当前运行库版本**，否则用户只会看到一句
        // "deserialize failed" 而完全不知道该往哪个方向查。
        std::string message =
            std::string("引擎反序列化失败：") + engine_path + "\n" +
            "  当前进程加载的 libnvinfer 版本：" + trt_pose_library_version() +
            "（头文件版本 " + trt_pose_header_version() + "）\n" +
            "  最常见原因：引擎是由**别的 TensorRT 版本**构建的"
            "（例如用 conda 的 python tensorrt 11.3 建的引擎，本库是 11.2）。\n"
            "  规则：跑引擎的运行时版本必须与建引擎的版本一致。\n" +
            "  trtexec 建的引擎 → 用本库（libnvinfer）跑；python tensorrt 建的引擎 → 用 python 跑。";
        const std::string trt_log = handle->logger->tail();
        if (!trt_log.empty()) {
            message += "\n  TensorRT 日志尾部：\n" + trt_log;
        }
        set_error(err, err_cap, message);
        return nullptr;
    }

    handle->context.reset(handle->engine->createExecutionContext());
    if (!handle->context) {
        set_error(err, err_cap, "createExecutionContext 失败");
        return nullptr;
    }

    // ---- 枚举 I/O 张量 ----
    // TensorRT 10 起的老 binding API 已废弃，统一走 I/O tensor 命名接口。
    const int io_count = handle->engine->getNbIOTensors();
    for (int index = 0; index < io_count; ++index) {
        const char* name = handle->engine->getIOTensorName(index);
        if (name == nullptr) continue;
        const bool is_input =
            handle->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;

        TrtPoseTensorInfo info{};
        std::snprintf(info.name, sizeof(info.name), "%s", name);
        const nvinfer1::Dims dims = handle->engine->getTensorShape(name);
        info.ndims = dims.nbDims;
        long long elements = 1;
        for (int axis = 0; axis < dims.nbDims && axis < TRT_POSE_MAX_DIMS; ++axis) {
            info.dims[axis] = dims.d[axis];
            if (dims.d[axis] < 0) {
                elements = -1;
            } else if (elements >= 0) {
                elements *= dims.d[axis];
            }
        }
        for (int axis = dims.nbDims; axis < TRT_POSE_MAX_DIMS; ++axis) {
            info.dims[axis] = 0;
        }
        info.elements = elements;
        info.dtype = to_dtype(handle->engine->getTensorDataType(name));

        if (is_input) {
            handle->input_names.emplace_back(name);
            handle->inputs.push_back(info);
            if (elements < 0) handle->dynamic = true;
        } else {
            handle->output_names.emplace_back(name);
            handle->outputs.push_back(info);
        }
    }

    if (handle->inputs.size() != 1) {
        set_error(err, err_cap,
                  "引擎应当只有 1 个输入，实际 " + std::to_string(handle->inputs.size()) +
                      " 个。请确认它是由 yolov8n-pose 这类单输入模型构建的。");
        return nullptr;
    }

    // ---- 动态形状：按 profile 的 opt 形状固定下来 ----
    // 建引擎时若用 trtexec --shapes=images:1x3x640x640，引擎就是固定形状，
    // 走不到这里；而带 profile 的引擎必须先声明本次的输入形状才能执行。
    if (handle->dynamic) {
        const nvinfer1::Dims opt = handle->engine->getProfileShape(
            handle->input_names[0].c_str(), 0, nvinfer1::OptProfileSelector::kOPT);
        if (!handle->context->setInputShape(handle->input_names[0].c_str(), opt)) {
            set_error(err, err_cap, "设置动态输入形状失败（profile 第 0 个的 opt 形状不可用）");
            return nullptr;
        }
        TrtPoseTensorInfo& info = handle->inputs[0];
        long long elements = 1;
        info.ndims = opt.nbDims;
        for (int axis = 0; axis < opt.nbDims && axis < TRT_POSE_MAX_DIMS; ++axis) {
            info.dims[axis] = opt.d[axis];
            elements *= opt.d[axis];
        }
        info.elements = elements;
    }

    return handle.release();
}

void trt_pose_destroy(TrtPoseEngine* engine) {
    delete engine;  // unique_ptr 成员自动释放；顺序由声明顺序的逆序保证
}

int trt_pose_input_count(const TrtPoseEngine* engine) {
    return engine == nullptr ? -1 : static_cast<int>(engine->inputs.size());
}

int trt_pose_output_count(const TrtPoseEngine* engine) {
    return engine == nullptr ? -1 : static_cast<int>(engine->outputs.size());
}

int trt_pose_input_info(const TrtPoseEngine* engine, int index, TrtPoseTensorInfo* out) {
    if (engine == nullptr || out == nullptr) return 0;
    if (index < 0 || index >= static_cast<int>(engine->inputs.size())) return 0;
    *out = engine->inputs[static_cast<size_t>(index)];
    return 1;
}

int trt_pose_output_info(const TrtPoseEngine* engine, int index, TrtPoseTensorInfo* out) {
    if (engine == nullptr || out == nullptr) return 0;
    if (index < 0 || index >= static_cast<int>(engine->outputs.size())) return 0;
    *out = engine->outputs[static_cast<size_t>(index)];
    return 1;
}

int trt_pose_is_dynamic(const TrtPoseEngine* engine) {
    return engine == nullptr ? 0 : (engine->dynamic ? 1 : 0);
}

int trt_pose_infer(TrtPoseEngine* engine,
                   const void* in_dev,
                   void* const* out_dev,
                   void* stream,
                   char* err,
                   size_t err_cap) {
    if (engine == nullptr) {
        set_error(err, err_cap, "engine 句柄为空");
        return 1;
    }
    if (in_dev == nullptr) {
        set_error(err, err_cap, "输入设备指针为空（调用方需要先把数据拷到显存）");
        return 2;
    }
    if (out_dev == nullptr) {
        set_error(err, err_cap, "输出设备指针数组为空");
        return 3;
    }

    std::lock_guard<std::mutex> guard(engine->mutex);

    // 每次调用都重新绑定地址：调用方的显存缓冲可能被重新分配（这是常态，
    // 比如 Python 侧 torch 张量换了实例），缓存地址会静默算错数据。
    if (!engine->context->setTensorAddress(engine->input_names[0].c_str(),
                                           const_cast<void*>(in_dev))) {
        set_error(err, err_cap, "setTensorAddress(输入) 失败");
        return 4;
    }
    for (size_t index = 0; index < engine->output_names.size(); ++index) {
        if (!engine->context->setTensorAddress(engine->output_names[index].c_str(), out_dev[index])) {
            set_error(err, err_cap, "setTensorAddress(输出 " + engine->output_names[index] + ") 失败");
            return 4;
        }
    }

    auto* cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    // enqueueV3 是异步的，真正的错误会以 cudaError 的形式在流上出现；
    // 这里只报"提交失败"，同步与错误检查交给调用方（它才知道何时需要结果）。
    if (!engine->context->enqueueV3(cuda_stream)) {
        const std::string trt_log = engine->logger->tail();
        set_error(err, err_cap,
                  "enqueueV3 提交失败（输入形状与引擎不一致时最常见）" +
                      (trt_log.empty() ? std::string() : "\n" + trt_log));
        return 5;
    }
    return 0;
}
