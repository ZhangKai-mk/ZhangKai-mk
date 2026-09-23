cmake_minimum_required(VERSION 3.20)
project(trt_pose LANGUAGES CXX)

# ============================================================================
# 为什么 C++ 这边要自己 find_path/find_library，而不用 find_package(TensorRT)
# ============================================================================
# TensorRT 官方没有随包提供 CMake config（只有 pkg-config 的 nvinfer.pc，
# 而且 Ubuntu 的 libnvinfer-dev 把它装在了非标准位置）；
# 头文件还在 /usr/include/x86_64-linux-gnu（多架构前缀）而不是 /usr/include。
# 手工找两三条路径比让使用者去配 TensorRT_DIR 更省事，出错信息也更好写。

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(TENSORRT_ROOT "" CACHE PATH "TensorRT 根目录（留空则用系统路径）")
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS ${TENSORRT_ROOT}/include
        /usr/include/x86_64-linux-gnu
        /usr/include)
find_library(TENSORRT_LIBRARY NAMES nvinfer
  HINTS ${TENSORRT_ROOT}/lib
        /usr/lib/x86_64-linux-gnu
        /usr/lib)
# 不一定被用到（YOLO 导出的引擎通常没有插件层），但一旦需要而没链，
# 症状是反序列化时报"plugin not found"，排查方向容易跑偏。链接它的代价很小。
find_library(TENSORRT_PLUGIN_LIBRARY NAMES nvinfer_plugin
  HINTS ${TENSORRT_ROOT}/lib
        /usr/lib/x86_64-linux-gnu
        /usr/lib)

# CUDA：只需要 runtime（cudart）。这里不做 kernel 编译，所以不需要 nvcc。
set(CUDA_ROOT "/usr/local/cuda" CACHE PATH "CUDA Toolkit 根目录")
find_path(CUDA_INCLUDE_DIR cuda_runtime_api.h HINTS ${CUDA_ROOT}/include)
find_library(CUDART_LIBRARY NAMES cudart HINTS ${CUDA_ROOT}/lib64)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
  message(FATAL_ERROR
    "找不到 TensorRT。Ubuntu 上装开发包即可：\n"
    "    sudo apt install libnvinfer-dev libnvinfer-headers-dev\n"
    "  或指定 -DTENSORRT_ROOT=/path/to/TensorRT")
endif()
if(NOT CUDART_LIBRARY)
  message(FATAL_ERROR
    "找不到 libcudart。装 CUDA Toolkit 或指定 -DCUDA_ROOT=/path/to/cuda")
endif()

message(STATUS "TensorRT 头文件 : ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT 库     : ${TENSORRT_LIBRARY}")
message(STATUS "CUDA 头文件     : ${CUDA_INCLUDE_DIR}")
message(STATUS "cudart          : ${CUDART_LIBRARY}")

# ---------------------------------------------------------------------------
# rpath：把 TensorRT / CUDA 运行库的目录写进二进制的搜索路径
# ---------------------------------------------------------------------------
# ⚠️ 这里必须写死 rpath，而且要用 DT_RPATH（--disable-new-dtags）：
#   本机同时存在两套 libnvinfer，soname 都是 libnvinfer.so.11 ——
#     系统: /usr/lib/x86_64-linux-gnu/libnvinfer.so.11.2.1  ← 与 trtexec 配套，读得了引擎
#     conda: site-packages/tensorrt_libs/libnvinfer.so.11  ← 11.3，读不了 trtexec 引擎
#   默认的 RUNPATH 在 LD_LIBRARY_PATH **之后**才被搜索，
#   而 DT_RPATH 在其**之前**，这样即使用户在 conda 环境里跑，
#   也不会被 11.3 的同名库抢先加载（症状是版本不匹配的反序列化失败）。
get_filename_component(TENSORRT_LIB_DIR "${TENSORRT_LIBRARY}" DIRECTORY)
get_filename_component(CUDART_LIB_DIR "${CUDART_LIBRARY}" DIRECTORY)
set(TRT_RUNTIME_RPATH "${TENSORRT_LIB_DIR};${CUDART_LIB_DIR}")

# ---------------------------------------------------------------------------
# 目标
# ---------------------------------------------------------------------------
# trt_pose：推理库（C ABI），给 Python 用 ctypes 加载，也给下面的可执行文件链接
add_library(trt_pose SHARED src/trt_pose_engine.cpp)
target_include_directories(trt_pose PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${TENSORRT_INCLUDE_DIR}
  ${CUDA_INCLUDE_DIR})
target_link_libraries(trt_pose PRIVATE ${TENSORRT_LIBRARY} ${CUDART_LIBRARY})
if(TENSORRT_PLUGIN_LIBRARY)
  target_link_libraries(trt_pose PRIVATE ${TENSORRT_PLUGIN_LIBRARY})
endif()
target_compile_options(trt_pose PRIVATE -Wall -Wextra)

# trt_pose_bench：纯 C++ 基准/体检工具，不依赖 Python
add_executable(trt_pose_bench src/trt_pose_bench.cpp)
target_link_libraries(trt_pose_bench PRIVATE trt_pose ${CUDART_LIBRARY})
target_compile_options(trt_pose_bench PRIVATE -Wall -Wextra)

# 测试
enable_testing()
add_executable(test_trt_pose tests/test_trt_pose.cpp)
target_link_libraries(test_trt_pose PRIVATE trt_pose ${CUDART_LIBRARY})
target_compile_options(test_trt_pose PRIVATE -Wall -Wextra)
add_test(NAME trt_pose_io COMMAND test_trt_pose "${CMAKE_CURRENT_SOURCE_DIR}/../../models/change/yolov8n-pose_fp32.engine")

foreach(target trt_pose trt_pose_bench test_trt_pose)
  set_target_properties(${target} PROPERTIES
    BUILD_RPATH "${TRT_RUNTIME_RPATH}"
    INSTALL_RPATH "${TRT_RUNTIME_RPATH}")
  target_link_options(${target} PRIVATE "LINKER:--disable-new-dtags" "LINKER:-rpath,${TENSORRT_LIB_DIR}" "LINKER:-rpath,${CUDART_LIB_DIR}")
endforeach()
