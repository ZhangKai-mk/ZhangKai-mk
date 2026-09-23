# 工业安防监控 —— C++ 后端（**现役实现**）

> 2026-09-23 起本目录的后端已**接替 Python 版成为现役实现**，由项目根目录的 `run.sh` 启动（监听 18000，与原 Python 版同端口）。
> 回退：把 `run.sh` 里的 `BACKEND_IMPL` 改成 `python`。
> 迁移过程与逐接口对照数据：`docs/backend-cpp-migration.md`。

Python 版（`../backend/`，FastAPI）的 C++ 重写。**迁移期间两版并存**：

| 版本 | 端口 | 状态 |
|---|---|---|
| Python | **18000** | 现役，功能完整 |
| C++ | **18001** | 迁移中，逐接口对比通过后再由 `run.sh` 切换 |

切换方案与逐接口验收清单见 `../docs/backend-cpp-migration.md`。

---

## 依赖安装（需要 sudo，一次性）

```bash
sudo apt-get install -y \
    g++ cmake make pkg-config \
    libmysqlclient-dev libmosquitto-dev libhiredis-dev \
    nlohmann-json3-dev libcpp-httplib-dev libssl-dev
```

> ⚠️ `libssl-dev` **不是可选项**。Ubuntu 的 `libcpp-httplib.so` 是带 SSL 支持编译的
> 预编译库（不是纯头文件），链接它会传递依赖 `libcrypto`。缺了会报
> `undefined reference to symbol 'OPENSSL_thread_stop@@OPENSSL_3.0.0'`。

## 构建

```bash
cd backend-cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
```

CMake 配置阶段会打印实际探测到的五个库版本。如果哪个缺失，`pkg_check_modules`
会直接报 `Package xxx was not found`，比手工拼 `-I/-l` 的报错清楚得多。

## 运行

```bash
set -a; . ../ai-service/.env; set +a   # 与 Python 版共用同一份配置
cd backend-cpp && ./build/industrial-backend
```

配置全部来自环境变量，**与 Python 版读的是同一个 `ai-service/.env`**，
所以两版不会出现配置漂移。可覆盖项见 `src/config.hpp`。

> 工作目录需要在项目内（或设置 `PROJECT_ROOT`）：程序通过"向上寻找同时含
> `ai-service` 与 `backend` 的目录"来定位项目根，数据集导出等路径依赖它。

## 测试

```bash
# 数据库层：预处理语句的二进制安全与边界处理（19 项断言）
./build/db_smoke_test

# 实时通道：MQTT 报文格式 + 补录处理逻辑（28 项断言）
# 不需要 Mosquitto 账号 —— 报文构造与失败路径都能单独验
./build/realtime_smoke_test

# 图片校验：base64 严格解码 + 四种格式的校验强度矩阵（32 项断言）
# 期望值来自真实 Pillow 的实测结果，不是"觉得应该怎样"
# 需要测试图：先跑 ./tests/make_fixtures.sh /tmp/imgfix
./build/image_probe_test

# 与 Python 版逐接口对比 —— 需要两个后端同时运行
#   cd backend     && python -m uvicorn app.main:app --port 18000
#   cd backend-cpp && ./build/industrial-backend          # 18001
./tests/compare_with_python.sh   # 28 项断言：设备/告警/摄像头/仪表盘
./tests/compare_phase4.sh        # 50 项断言：检测框/指标/截图
                                 # 跑完会自动清掉它写进库里的测试截图
```

`db_smoke_test` 验证的是**地基**：300KB 含 77,959 个 `0x00` 字节的载荷在文本协议与
预处理语句两条路径上的逐字节往返。这块出错的后果是"告警截图存进去是坏的、但不报错"。

`realtime_smoke_test` 把"构造报文"和"发送报文"拆开来验：前者是纯函数可逐字段断言
（含最易错的补 Z），后者验"未连接时不抛异常、只返回 false"这条核心契约。

`compare_with_python.sh` 验证的是**行为等价**：状态码、JSON 语义、参数边界、
以及写接口的**交叉可见性**（在 Python 侧写入、从 C++ 侧读出来）。

> ⚠️ 启动第二个后端实例前，先确认第一个已经停掉。
> `cpp-httplib` 设置了 `SO_REUSEPORT`，两个实例会**共享端口**而不是报错 ——
> 那会让请求在旧/新二进制之间随机分流。本程序已加了端口预检来防这一点，
> 但手动 `pkill` 时要注意用 `pkill -f 'industrial-backend'`
> （`pkill -x` 因进程名超过 15 字符会匹配不到）。

---

## 目录结构

```
backend-cpp/
├── CMakeLists.txt
├── sql/
│   └── schema.sql            6 张表的 DDL（**唯一真源**，由 CMake 嵌进二进制）
├── src/
│   ├── main.cpp              入口：配置 → 数据库自检 → 建表 → 信号 → 路由 → 端口预检 → 监听
│   ├── config.hpp/.cpp       环境变量配置（与 config.py 对齐）
│   ├── log.hpp/.cpp          线程安全整行日志 + 按键节流
│   ├── db.hpp/.cpp           MySQL 连接池 + 二进制安全的预处理语句封装
│   ├── schema.hpp/.cpp       建表（等价于 Base.metadata.create_all）
│   ├── json_models.hpp/.cpp  记录 → JSON（字段顺序对齐 Pydantic）
│   ├── http_util.hpp/.cpp    CORS / 异常兜底 / 请求体上限 / JSON 取值校验
│   ├── app.hpp               ApiContext + 路由注册声明
│   ├── services/
│   │   ├── camera_service.*  设备 CRUD
│   │   ├── alarm_service.*   告警读写 + 时区归一化 + 补录去重
│   │   ├── mqtt_publisher.*  MQTT 发布器（libmosquitto，后台网络线程 + 自动重连）
│   │   └── alarm_queue_consumer.*  Redis 补录消费者（独立线程，两阶段确认）
│   └── api/
│       ├── health.cpp        GET /health、GET /api/v1/realtime/status
│       ├── devices.cpp       /api/v1/devices（5 个）
│       ├── alarms.cpp        /api/v1/alarms（4 个，含 legacy）
│       ├── cameras.cpp       /api/v1/cameras（硬编码列表）
│       └── dashboard.cpp     /api/v1/dashboard/summary
└── tests/
    ├── db_smoke_test.cpp          数据库层（19 项断言，含 300KB 二进制往返）
    ├── realtime_smoke_test.cpp    实时通道（28 项断言，不需要 Mosquitto 账号）
    ├── compare_with_python.sh     与 Python 版对比：设备/告警/摄像头/仪表盘（28 项）
    ├── compare_phase4.sh          与 Python 版对比：检测框/指标/截图（50 项）
    └── make_fixtures.sh           生成图片测试夹具（ffmpeg，64x48 四种格式）
```

---

## 与 Python 版的实现差异（有意为之）

| 方面 | Python | C++ | 原因 |
|---|---|---|---|
| HTTP 框架 | FastAPI（async） | cpp-httplib（同步阻塞，线程池） | 本后端逻辑以同步数据库读写为主，异步的复杂度换不来收益 |
| ORM | SQLAlchemy | **手写 SQL + 预处理语句** | C++ 没有等价的 ORM；预处理语句同时拿到防注入与二进制安全 |
| 参数校验 | Pydantic 自动 | `http_util.hpp` 里显式写 | 没有等价物，必须逐个写 —— 少写一处就是"字段缺失时用了未初始化值" |
| 错误响应格式 | `{"detail": "..."}` | **完全一致** | 前端已有代码按这个格式读错误信息 |
| 连接池 | SQLAlchemy `pool_pre_ping` | 自建池，取出前 `mysql_ping` | 语义相同；MySQL 8 移除了 `MYSQL_OPT_RECONNECT` |
| `/docs`（OpenAPI） | 自动生成 | **无** | C++ 侧无等价物。迁移文档里列为已知缺失 |
| 语言/工具链 | Python 3.12 | C++20 / g++ 15 | — |

### 已知的构建期警告

```
warning: libcrypto.so.3, needed by libmysqlclient.so, may conflict with libcrypto.so.4
```

Ubuntu 26.04 的系统 OpenSSL 是 4.x，而 `libmysqlclient` 链接的是 3.x，两者会被同时
载入。本项目**不使用 MySQL 的 TLS 连接**（本机 TCP 直连），实测连接与读写均正常
（`db_smoke_test` 全绿），因此暂不处理。若将来启用 MySQL TLS，需要先解决这个版本冲突。

---

## 迁移进度

| 阶段 | 内容 | 状态 |
|---|---|---|
| 1 | 骨架：CMake / 配置 / 日志 / 数据库层 / HTTP 中间件 / `/health` | ✅ 完成 |
| 2 | 数据层：6 张表 schema + 设备 CRUD + 告警 CRUD + 首页汇总 | ✅ 完成（27 项对比全通过） |
| 3 | 实时通道：MQTT 发布（libmosquitto）+ Redis 补录消费者 | ✅ 完成（28 项断言全通过） |
| 4 | 检测框（内存 Store + stale 语义）+ 截图 BLOB + 指标 | ⏳ 待做 |
| 5 | 标注 CRUD + YOLO 数据集导出 + 预标注代理 + ZLMediaKit | ⏳ 待做 |
| 6 | 逐接口对比验收，然后切 `run.sh` | ⏳ 待做 |
