cmake_minimum_required(VERSION 3.20)
project(industrial-backend-cpp
        VERSION 0.5.0
        DESCRIPTION "工业安防监控后端 —— Python(FastAPI) 版的 C++ 重写"
        LANGUAGES CXX)

# ============================================================================
# 为什么用 CMake + pkg-config 而不是把第三方库 vendor 进仓库
# ============================================================================
# 最初考虑过 vendored 单头文件库（cpp-httplib / nlohmann-json 都支持），
# 但实测本机 raw.githubusercontent.com 返回 000（超时），下载路径不可靠。
# 而 apt 里六个依赖全都能装到，所以走 pkg-config 系统依赖 —— 更干净，
# 也不用把几万行第三方代码塞进仓库。
#
# 依赖安装（需要 sudo）：
#   sudo apt-get install -y libmysqlclient-dev libmosquitto-dev libhiredis-dev \
#        nlohmann-json3-dev libcpp-httplib-dev libssl-dev
# ============================================================================

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "构建类型" FORCE)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# 依赖探测
# ---------------------------------------------------------------------------
# 每一项都写成 REQUIRED 并让 pkg-config 自己报错，而不是自己拼 -I/-l：
# 装没装 -dev 包是这一步最容易出的问题，交给 pkg-config 报错信息最清楚
# （会直接说 "Package mysqlclient was not found in the pkg-config search path"）。
pkg_check_modules(MYSQLCLIENT REQUIRED IMPORTED_TARGET mysqlclient)
pkg_check_modules(MOSQUITTO   REQUIRED IMPORTED_TARGET libmosquitto)
pkg_check_modules(HIREDIS     REQUIRED IMPORTED_TARGET hiredis)
pkg_check_modules(NLOHMANN    REQUIRED IMPORTED_TARGET nlohmann_json)
pkg_check_modules(HTTPLIB     REQUIRED IMPORTED_TARGET cpp-httplib)

# 图片校验（替代 Python 版的 Pillow）。
# 三个库都提供 CMake config，所以既有现代 target 名也有 pkg-config 可用。
pkg_check_modules(LIBJPEG     REQUIRED IMPORTED_TARGET libjpeg)
pkg_check_modules(LIBPNG      REQUIRED IMPORTED_TARGET libpng)
pkg_check_modules(LIBWEBP     REQUIRED IMPORTED_TARGET libwebp)

# 统一成 JPEG::JPEG / PNG::PNG / WebP::WebP 这种写法，
# 便于以后换掉 pkg-config 而不用改链接声明
add_library(JPEG::JPEG INTERFACE IMPORTED)
target_link_libraries(JPEG::JPEG INTERFACE PkgConfig::LIBJPEG)
add_library(PNG::PNG INTERFACE IMPORTED)
target_link_libraries(PNG::PNG INTERFACE PkgConfig::LIBPNG)
add_library(WebP::WebP INTERFACE IMPORTED)
target_link_libraries(WebP::WebP INTERFACE PkgConfig::LIBWEBP)

# ⚠️ OpenSSL 是**必需的**，虽然本项目只用 HTTP 不用 HTTPS。
# 原因：Ubuntu 的 libcpp-httplib.so 是带着 SSL 支持编译的预编译库
# （不是纯头文件），所以链接它就会传递依赖 libcrypto。
# 不加这一项会报：
#   undefined reference to symbol 'OPENSSL_thread_stop@@OPENSSL_3.0.0'
#   libcrypto.so.3: error adding symbols: DSO missing from command line
# 靠 __linux__ 下的间接依赖碰巧能过是很脆的，显式声明才对。
pkg_check_modules(OPENSSL     REQUIRED IMPORTED_TARGET libssl libcrypto)

# ---------------------------------------------------------------------------
# 把 sql/schema.sql 嵌进二进制
# ---------------------------------------------------------------------------
# 为什么不在运行时读文件：后端的工作目录会变（run.sh / systemd / 手动启动各不相同），
# 靠相对路径找 schema.sql 早晚会在某个场景下找不到，而"启动时建表失败"
# 这类问题排查成本很高。嵌进二进制就彻底没有路径问题。
#
# 为什么用生成而不是手写一个 .cpp：schema.sql 是给人和 DBA 看的单一真源，
# 手写双份必然漂移（改了一边忘了另一边），而漂移的表现是
# "新库能建表、旧库缺列"这种只在特定环境暴露的怪问题。
#
# 注意 CMAKE_CONFIGURE_DEPENDS：不加的话改了 schema.sql 不会自动重跑 cmake，
# 会以为"改了没生效"。
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/sql/schema.sql)

file(READ ${CMAKE_CURRENT_SOURCE_DIR}/sql/schema.sql SCHEMA_SQL_CONTENT)
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/generated/schema_sql.hpp
"#pragma once
// 本文件由 CMake 从 sql/schema.sql 自动生成，请勿手改。
// 修改表结构请改 sql/schema.sql，然后重新执行 cmake。
namespace app::schema {
inline constexpr const char* kSchemaSql = R\"SCHEMA_SQL(
${SCHEMA_SQL_CONTENT}
)SCHEMA_SQL\";
}  // namespace app::schema
")

# ---------------------------------------------------------------------------
# 源文件
# ---------------------------------------------------------------------------
set(APP_SOURCES
    src/main.cpp
    src/config.cpp
    src/log.cpp
    src/db.cpp
    src/schema.cpp
    src/json_models.cpp
    src/http_util.cpp
    src/services/camera_service.cpp
    src/services/alarm_service.cpp
    src/services/mqtt_publisher.cpp
    src/services/alarm_queue_consumer.cpp
    src/services/image_probe.cpp
    src/services/detection_store.cpp
    src/services/metrics_store.cpp
    src/services/analysis_store.cpp
    src/services/snapshot_service.cpp
    src/services/keypoint_schema.cpp
    src/services/prelabel_client.cpp
    src/services/annotation_service.cpp
    src/api/health.cpp
    src/api/devices.cpp
    src/api/alarms.cpp
    src/api/cameras.cpp
    src/api/dashboard.cpp
    src/api/detections.cpp
    src/api/metrics.cpp
    src/api/snapshots.cpp
    src/api/analysis.cpp
    src/api/streams.cpp
    src/api/annotations.cpp
)

add_executable(industrial-backend ${APP_SOURCES})

target_include_directories(industrial-backend PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_BINARY_DIR}/generated
)

target_link_libraries(industrial-backend PRIVATE
    PkgConfig::MYSQLCLIENT
    PkgConfig::MOSQUITTO
    PkgConfig::HIREDIS
    PkgConfig::NLOHMANN
    PkgConfig::HTTPLIB
    PkgConfig::OPENSSL
    Threads::Threads
    # 图片校验（替代 Python 版的 Pillow）。见 src/services/image_probe.cpp。
    # 三个都是 C 库，头文件没自带 extern "C"，所以在源码里手工包了。
    JPEG::JPEG
    PNG::PNG
    WebP::WebP
)

# 安装到 build 目录旁边，方便 run.sh 直接用
install(TARGETS industrial-backend RUNTIME DESTINATION bin)

# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------
# 默认构建。这几个测试是后续阶段的地基：
# 如果预处理语句的二进制绑定是错的，写出来的告警截图全是坏的，
# 而且要到"查看截图打不开"时才会发现。地基必须先用测试钉死。
option(BUILD_TESTS "构建测试程序" ON)

if(BUILD_TESTS)
    add_executable(db_smoke_test
        tests/db_smoke_test.cpp
        src/config.cpp
        src/log.cpp
        src/db.cpp
        src/schema.cpp
    )
    target_include_directories(db_smoke_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_BINARY_DIR}/generated
    )
    target_link_libraries(db_smoke_test PRIVATE
        PkgConfig::MYSQLCLIENT
        Threads::Threads
    )
    # 测试需要能连上 MySQL（与后端同一套配置），所以不放进 ctest 默认集，
    # 避免在没有数据库的环境里"测试失败"掩盖真实问题。
    add_test(NAME db_smoke_test COMMAND db_smoke_test)

    # 实时通道测试：MQTT 报文格式 + Redis 补录处理逻辑。
    # 不依赖 Mosquitto 账号，所以不需要 sudo 就能跑。
    add_executable(realtime_smoke_test
        tests/realtime_smoke_test.cpp
        src/config.cpp
        src/log.cpp
        src/db.cpp
        src/http_util.cpp
        src/json_models.cpp
        src/services/alarm_service.cpp
        src/services/mqtt_publisher.cpp
        src/services/alarm_queue_consumer.cpp
    )
    target_include_directories(realtime_smoke_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_BINARY_DIR}/generated
    )
    target_link_libraries(realtime_smoke_test PRIVATE
        PkgConfig::MYSQLCLIENT
        PkgConfig::MOSQUITTO
        PkgConfig::HIREDIS
        PkgConfig::NLOHMANN
        PkgConfig::HTTPLIB
        PkgConfig::OPENSSL
        Threads::Threads
    )
    add_test(NAME realtime_smoke_test COMMAND realtime_smoke_test)

    # 图片校验测试：base64 严格解码 + 四种格式的校验强度矩阵。
    # 期望值来自真实 Pillow 的实测结果（见测试文件开头的矩阵）。
    add_executable(image_probe_test
        tests/image_probe_test.cpp
        src/config.cpp
        src/log.cpp
        src/db.cpp
        src/services/image_probe.cpp
    )
    target_include_directories(image_probe_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_BINARY_DIR}/generated
    )
    target_link_libraries(image_probe_test PRIVATE
        PkgConfig::MYSQLCLIENT
        Threads::Threads
        # 三个图片 C 库。注意 jpeglib/png/webp 的头文件没有自己包 extern "C"，
        # 所以在源码里手工包了（见 image_probe.cpp）。
        JPEG::JPEG
        PNG::PNG
        WebP::WebP
    )
    add_test(NAME image_probe_test COMMAND image_probe_test)
endif()

message(STATUS "")
message(STATUS "industrial-backend-cpp ${PROJECT_VERSION}")
message(STATUS "  构建类型   : ${CMAKE_BUILD_TYPE}")
message(STATUS "  mysqlclient: ${MYSQLCLIENT_VERSION}")
message(STATUS "  mosquitto  : ${MOSQUITTO_VERSION}")
message(STATUS "  hiredis    : ${HIREDIS_VERSION}")
message(STATUS "  nlohmann   : ${NLOHMANN_VERSION}")
message(STATUS "  httplib    : ${HTTPLIB_VERSION}")
message(STATUS "  openssl    : ${OPENSSL_VERSION}")
message(STATUS "")
