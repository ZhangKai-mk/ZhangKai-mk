// TensorRT 引擎推理库 —— C ABI 接口
//
// ============================================================================
// 为什么是一层 C ABI，而不是直接暴露 C++ 类
// ============================================================================
// 调用方有两个，而且都不想被 C++ 的名字改编（name mangling）和异常边界绑架：
//   ① ai-service/tensorrt_backend.py —— Python 用 ctypes 加载，只能认 C 函数；
//   ② trt_pose_bench / 测试 —— C++ 直接 include，链接同一个库。
// 用 extern "C" 封一层之后，Python 侧不需要 pybind11（会引入编译依赖），
// 也不需要为了"少写一个 .so"而把推理塞进 C++ 里重写一遍前后处理。
//
// ============================================================================
// 职责边界：**只做前向**
// ============================================================================
// 本库不碰图像：不做 letterbox、不做 RGB 转换、不做解码/NMS。
// 理由：项目的 Python 侧（onnx_backend.py）已经有一套经过实测校准的预处理与
// 解码，ONNX / PyTorch / TensorRT 三个后端必须共用同一份，否则
// "换后端判定结果是否一致"这个验收问题就失去了意义（差异分不清是实现还是精度）。
// 所以这里只负责一件事：把显存里的一块输入张量喂进引擎，把输出张量写回显存。
//
// ============================================================================
// ⚠️ 版本一致性（这是本库存在的前提）
// ============================================================================
// 引擎文件与「建它的 TensorRT 版本 + GPU 型号」强绑定，序列化时带版本号。
// 本机实测：/usr/bin/trtexec 是 TRT 11.2（序列化版本 243），
// conda 里的 python tensorrt 是 11.3（244），
// 于是 **python 读不了 trtexec 建的引擎**：
//     Serialization assertion stdVersionRead == kSERIALIZATION_VERSION failed.
//     Note: Current Version: 244, Serialized Engine Version: 243
// 而系统装的 libnvinfer 是 11.2.1（与 trtexec 同版本）→ **C++ 能读**。
// 这就是"引擎交给 C++ 跑"这条路的由来，不是为了炫技。
//
// 反过来说：如果哪天引擎改由 python tensorrt 构建（244），本库（11.2）也读不了。
// 判断标准只有一个 —— **跑引擎的运行时版本必须等于建引擎的版本**。

#ifndef TRT_POSE_ENGINE_H
#define TRT_POSE_ENGINE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/// 一个张量最多几维。TensorRT 的 Dims 上限是 8，这里对齐。
#define TRT_POSE_MAX_DIMS 8
/// 张量名的最长长度（含结尾 '\0'）
#define TRT_POSE_MAX_NAME 64

/// 张量数据类型。判别只用这三类：项目的姿态模型输入/输出非 fp32 即 fp16。
typedef enum {
    TRT_POSE_DTYPE_OTHER = 0,
    TRT_POSE_DTYPE_FLOAT32 = 1,
    TRT_POSE_DTYPE_FLOAT16 = 2,
} TrtPoseDtype;

/// 张量描述。
typedef struct {
    char name[TRT_POSE_MAX_NAME];
    int dims[TRT_POSE_MAX_DIMS];  ///< 各维长度；动态维为 -1
    int ndims;
    int dtype;                    ///< TrtPoseDtype
    long long elements;           ///< 各维乘积；含动态维时为 -1
} TrtPoseTensorInfo;

/// 不透明句柄。内部持有 IRuntime/ICudaEngine/IExecutionContext 与一把互斥锁。
typedef struct TrtPoseEngine TrtPoseEngine;

/// 编译本库时所用的 TensorRT 头文件版本，例如 "11.2.1"。
/// 与 trt_pose_library_version() 对比即可判断"头文件版本 / 运行库版本"是否一致。
const char* trt_pose_header_version(void);

/// 当前进程**实际加载**的 libnvinfer 版本，例如 "11.2.1"。
/// 引擎反序列化失败时，这个值就是排查的第一现场。
const char* trt_pose_library_version(void);

/// 反序列化引擎并创建执行上下文。
/// 成功返回句柄；失败返回 NULL，并把原因写进 err（err 可以为 NULL）。
/// err 里会带上库版本号，因为 90% 的失败都是版本不匹配。
TrtPoseEngine* trt_pose_create(const char* engine_path, char* err, size_t err_cap);

/// 释放。传 NULL 是安全的。
void trt_pose_destroy(TrtPoseEngine* engine);

/// 输入张量个数（引擎应当恰好有 1 个；多于 1 个时 trt_pose_create 直接失败）。
int trt_pose_input_count(const TrtPoseEngine* engine);

/// 输出张量个数。
int trt_pose_output_count(const TrtPoseEngine* engine);

/// 读第 index 个输入/输出的描述。成功返回 1，失败返回 0。
int trt_pose_input_info(const TrtPoseEngine* engine, int index, TrtPoseTensorInfo* out);
int trt_pose_output_info(const TrtPoseEngine* engine, int index, TrtPoseTensorInfo* out);

/// 输入是否含动态维（-1）。建引擎时固定成 min=opt=max=imgsz 的话这里是 0。
int trt_pose_is_dynamic(const TrtPoseEngine* engine);

/// 执行一次前向。
///   in_dev   —— 输入张量的**设备指针**。调用方负责按 trt_pose_input_info 的
///               shape/dtype 准备好数据（本项目由 Python 侧的 torch 张量提供，
///               传 tensor.data_ptr() 即可，不需要 pycuda）。
///   out_dev  —— 输出设备指针数组，顺序与 trt_pose_output_info 的 index 一致。
///   stream   —— CUDA 流。传 NULL 表示默认流。**调用方负责同步**。
/// 返回 0 成功，非 0 失败（失败原因写进 err）。
/// 内部有互斥锁：TensorRT 的执行上下文不是线程安全的，而项目的 5 路摄像头
/// 是 5 个线程共用一个 detector，锁必须在这里，不能指望调用方记得加。
int trt_pose_infer(TrtPoseEngine* engine,
                   const void* in_dev,
                   void* const* out_dev,
                   void* stream,
                   char* err,
                   size_t err_cap);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // TRT_POSE_ENGINE_H
