# 后端 C++ 迁移方案与验收记录

> **状态：✅ 迁移已完成**（2026-09-23）。C++ 版是现役实现，Python 版保留为一键回退。
>
> 本文档现在有两个用途：
> 1. **验收记录** —— 每个阶段交付了什么、踩了哪些坑、验收到什么程度；
> 2. **回归工具的使用说明** —— `backend-cpp/tests/` 下那五个对照脚本怎么用、
>    以后改后端时怎么靠它们确认没引入行为差异。

> 开始日期：2026-09-20
> 目标：把 `backend/`（Python + FastAPI，3609 行 / 36 文件 / 32 接口）**原封不动**地
> 重写为 C++，放在 `backend-cpp/`，验证通过后由 `run.sh` 切换。

---

## 一、迁移策略：并存验证，最后一步切换（✅ 已完成）

| 方案 | 风险 |
|---|---|
| 原地替换 18000 | 迁移期间任何回归都会让整个系统不可用，且**没有回头路** |
| **并存 → 验证 → 切换（已采用）** | Python 跑 18000、C++ 跑 18001；逐接口对比通过后再改 `run.sh`；任何时候都能一条命令回退 |

关键在于**把切换动作压缩到最后一步、只动一处**：
`run.sh` 里启动后端的命令从 `uvicorn app.main:app` 换成 `industrial-backend`，
并且让 C++ 版监听 **18000**（用 `BACKEND_PORT` 覆盖它自身的 18001 默认值）。
这样 AI 服务的 `BACKEND_URL`、前端 vite 代理默认值、端口文档全都不用改。

> **当前状态（2026-09-23 起）**：C++ 版是**现役实现**，Python 版目录保留为回退路径。
> 回退方式：把 `run.sh` 顶部的 `BACKEND_IMPL` 从 `cpp` 改成 `python`，再 `./run.sh`。
> 切换与验收的完整记录见第十节。

---

## 二、技术选型

| 层 | 选型 | 版本 |
|---|---|---|
| 语言 | C++20（g++ 15.2） | — |
| 构建 | CMake + pkg-config | 4.4.3 |
| HTTP | **cpp-httplib** | 0.26.0 |
| JSON | **nlohmann/json** | 3.11.3 |
| MySQL | **libmysqlclient**（C API + 预处理语句） | 8.4.11 |
| Redis | **hiredis** | 1.2.0 |
| MQTT | **libmosquitto** | 2.1.2 |
| 图片校验 | libjpeg / libpng（系统已装） | — |

### 为什么把第三方库放进系统依赖，而不是 vendor 进仓库

最初倾向 vendored 单头文件库（cpp-httplib 与 nlohmann-json 都支持），但实测本机：

```
raw.githubusercontent.com  ->  000（超时）
github.com                 ->  200
```

下载路径不可靠，而 apt 里六个依赖全都能装到。所以走系统依赖 —— 也不用把几万行
第三方代码塞进仓库。

---

## 三、逐接口验收清单（40 项，全部完成 ✅）

改成 ✅ 的条件：**同一个请求打到两个后端，响应体逐字段一致**。
差异只允许出现在两处，而且都必须是**有意的**：
- 时间戳格式化（Python 返回 naive，C++ 按需补 `Z`）——但数值必须相同；
- 随请求时刻变化的字段（如 `age_seconds`）——脚本里排除后再严格比对，
  同时**单独断言**它存在、是数值、在合理范围内（不能因为排除就不管了）。

### 阶段 1：健康检查与实时状态（2）

| # | 方法 | 路径 | 状态 |
|---|---|---|---|
| 1 | GET | `/health` | ✅ 额外带 `impl`/`version`（迁移期辅助，对比脚本已排除） |
| 2 | GET | `/api/v1/realtime/status` | ✅ 报告真实状态（MQTT 连接/认证 + 队列计数） |

### 阶段 2：数据层 + 设备 + 告警（10）

| # | 方法 | 路径 | 状态 |
|---|---|---|---|
| 3 | GET | `/devices` | ✅ |
| 4 | POST | `/devices` | ✅ |
| 5 | GET | `/devices/{camera_id}` | ✅ |
| 6 | PATCH | `/devices/{camera_id}` | ✅ |
| 7 | DELETE | `/devices/{camera_id}` | ✅ |
| 8 | GET | `/cameras` | ✅ 复刻了"硬编码 3 条 + 字段名是 `id`"的既有行为 |
| 9 | GET | `/alarms` | ✅ |
| 10 | POST | `/alarms` | ✅ |
| 11 | GET | `/alarms/{alarm_id}` | ✅ |
| 12 | POST | `/api/v1/alarms/legacy` | ✅ 旧版上报口（非 router 注册） |
| 13 | GET | `/dashboard/summary` | ✅ 复刻了 `total_alarms = len(alarms)` 的既有行为 |

### 阶段 3：实时通道（3）

这一阶段没有新增 HTTP 路由，交付的是三条**后台行为**（所以不参与编号）：

| 内容 | 状态 |
|---|---|
| MQTT 发布（`industrial/alarms`） | ✅ libmosquitto，后台网络线程 + 自动重连 |
| Redis 补录消费者 | ✅ 独立线程，两阶段确认 + 启动恢复 + 去重 |
| 告警写入后触发发布 | ✅ 发布在 `db.commit()` **之后**，且不加 try/except（见第六节） |

### 阶段 4：检测框 + 截图 + 指标（10）

| # | 方法 | 路径 | 状态 |
|---|---|---|---|
| 14 | GET | `/detections` | ✅ |
| 15 | GET | `/detections/{camera_id}` | ✅ |
| 16 | POST | `/detections/{camera_id}` | ✅ |
| 17 | GET | `/metrics` | ✅ |
| 18 | POST | `/metrics` | ✅ |
| 19 | GET | `/snapshots` | ✅ 列表不拉 BLOB |
| 20 | POST | `/snapshots` | ✅ 图片校验替代 Pillow |
| 21 | GET | `/snapshots/{snapshot_id}` | ✅ |
| 22 | GET | `/snapshots/{snapshot_id}/image` | ✅ 带 `Cache-Control` |
| 23 | DELETE | `/snapshots/{snapshot_id}` | ✅ |

### 阶段 5：多模型分析 + 标注 + 导出（14）

| # | 方法 | 路径 | 状态 |
|---|---|---|---|
| 24 | POST | `/analysis/{camera_id}` | ✅ |
| 25 | GET | `/analysis/tasks` | ✅ **必须先于 `/{camera_id}` 注册**，否则静默 404 |
| 26 | GET | `/analysis/{camera_id}` | ✅ |
| 27 | GET | `/analysis` | ✅ |
| 28 | GET | `/streams` | ✅ 转发 ZLMediaKit，密钥不出服务端 |
| 29 | GET | `/annotations/classes` | ✅ |
| 30 | GET | `/annotations/schema` | ✅ 前后端与导出共用的关键点定义 |
| 31 | POST | `/annotations/prelabel` | ✅ 转发 AI 服务；不可用时降级而非报错 |
| 32 | POST | `/annotations/import-snapshots` | ✅ |
| 33 | POST | `/annotations/frames` | ✅ |
| 34 | GET | `/annotations/frames` | ✅ 只返回元数据 |
| 35 | GET | `/annotations/frames/{frame_id}` | ✅ |
| 36 | GET | `/annotations/frames/{frame_id}/image` | ✅ |
| 37 | PUT | `/annotations/frames/{frame_id}/boxes` | ✅ 整帧覆盖语义 |
| 38 | DELETE | `/annotations/frames/{frame_id}` | ✅ |
| 39 | GET | `/annotations/stats` | ✅ |
| 40 | POST | `/annotations/export` | ✅ YOLO 导出，含目录穿越防护 |

> **编号说明**：编号 = HTTP 路由，共 **40** 条，与 Python 侧完全一致
> （`grep -c` 双方都是 40）。阶段 3 的 MQTT / Redis 消费者是后台线程而非路由，
> 所以它那一节不参与编号 —— 否则总数会被算成 43。
>
> **`/analysis` 这一组是清点时补上的**：最初的清单漏了整个模块（多模型分析结果通道，
> 由 AI 服务的 `tasks/` 提供）。教训是清点要用
> `grep -rn '@router\.\(get\|post\|put\|patch\|delete\)'` 扫一遍，不能凭印象。

---

## 四、阶段 1 已完成并验证（2026-09-20）

### 交付

| 文件 | 内容 |
|---|---|
| `CMakeLists.txt` | pkg-config 依赖探测 + 双目标（后端 + 测试） |
| `src/config.hpp/.cpp` | 与 `config.py` 逐项对齐；**解析同一个 DATABASE_URL** 而不是新引入 5 个环境变量，避免两端配置漂移 |
| `src/log.hpp/.cpp` | 线程安全整行日志（本项目踩过"多线程 print 粘连"）+ 按键节流（踩过"40 秒 741 行"） |
| `src/db.hpp/.cpp` | 连接池 + **二进制安全的预处理语句**封装 |
| `src/http_util.hpp/.cpp` | CORS / 异常兜底 / 请求体上限 / JSON 取值校验 |
| `src/api/health.cpp` | `GET /health`、`GET /api/v1/realtime/status` |
| `tests/db_smoke_test.cpp` | 数据库层冒烟测试（18 项断言） |

### 验收结果

**构建**：编译零警告（`-Wall -Wextra -Wpedantic`），产物 374KB。

**接口**：

```
GET /health                     → 200  {"app":"industrial-monitoring","impl":"cpp",...}
GET /api/v1/realtime/status     → 501  （如实返回"阶段 3 才接入"，不返回假数据）
OPTIONS 任意路径（带 Origin）    → 204  + CORS 头
GET 不存在的路径                 → 404  {"detail":"Not Found: ..."}（与 FastAPI 同构）
```

> `/health` 里的 `app: industrial-monitoring` 标识**必须保留**：
> `run.sh` 的就绪检查会 `grep industrial`，用于区分本机另一个项目的后端
> （它也有 `/health` 且返回 200，历史上骗过我们的就绪检查）。

**数据库层**（`./build/db_smoke_test`，全部通过）：

- 300KB 载荷含 **77,959 个 `0x00`**，经文本协议与预处理语句两条路径读回**逐字节一致**
- UTF-8 中文栏位往返一致（`charset=utf8mb4` 生效）
- `NULL` 读回为 NULL 而非空串；空串/空 BLOB 与 NULL 可区分
- 参数里带 `'; DROP TABLE ...; --` 只被当作数据，注入无效
- 参数个数不匹配被**拒绝**而不是静默执行
- `last_insert_id()` 正确回填（对应 Python 版 `commit()` 后的 `record.id`）

### 过程中修掉的两个真实问题

**1. 链接缺 OpenSSL**（构建期）

```
undefined reference to symbol 'OPENSSL_thread_stop@@OPENSSL_3.0.0'
libcrypto.so.3: error adding symbols: DSO missing from command line
```

Ubuntu 的 `libcpp-httplib.so` 是带 SSL 支持编译的**预编译库**（不是纯头文件），
链接它会传递依赖 `libcrypto`。已在 CMake 里显式声明 —— 靠间接依赖碰巧能过很脆。

**2. CORS 响应头重复**（运行期）

```
Access-Control-Max-Age: 600
Access-Control-Max-Age: 600      ← 重复
```

原因是 OPTIONS 预检 handler 与 `set_post_routing_handler` 都调用了 `apply_cors`，
而 httplib 的 `set_header` 是**追加**不是替换。这不止是难看：
浏览器对重复的 `Access-Control-Allow-Origin` 会直接判定跨域失败，
症状是"curl 能调通、浏览器报 CORS error"。已改为统一走"先删后设"，让
`apply_cors` 幂等。

### 已知缺失/差异（要主动记住，别当成 bug 去查）

| 项 | 说明 |
|---|---|
| **`/docs`（Swagger UI）** | FastAPI 自动生成，C++ 侧无等价物。**切换后会消失** |
| `/openapi.json` | 同上 |
| 链接期警告 `libcrypto.so.3 vs .so.4` | 系统 OpenSSL 4.x 与 libmysqlclient 依赖的 3.x 同时载入。本项目不用 MySQL TLS，实测正常，暂不处理 |
| 日志格式 | Python 是 uvicorn 的 `INFO: ...`，C++ 是 `[时:分:秒.毫秒] INF ...`。不影响功能，但 `logs/backend.log` 的解析脚本（若有）需要同步 |
| 并发模型 | Python 是单事件循环；C++ 是 8 线程阻塞 + 8 连接池。**内存 Store（检测框/指标）本来就是单进程共享的，两版都一样**，所以都不能多进程扩展 |

### 未验证项

- C++ 版与 Python 版在**同等负载**下的表现对比（阶段 6 再测）
- MQTT / Redis 在 C++ 侧的行为（阶段 3）
- `/api/v1/detections` 的 `stale` 语义（阶段 4，依赖 `STALE_AFTER_SECONDS = 8s`）

---

## 五、阶段 2 已完成并验证（2026-09-20）

### 交付

| 文件 | 内容 |
|---|---|
| `sql/schema.sql` | 6 张表的 DDL（**从线上 MySQL 用 SHOW CREATE TABLE 导出**，不是照着 ORM 猜的） |
| `src/schema.hpp/.cpp` | 建表执行器，等价于 `Base.metadata.create_all`；全部 `IF NOT EXISTS`，幂等 |
| `src/json_models.hpp/.cpp` | 记录 → JSON 序列化，字段顺序严格对齐 Pydantic 的声明顺序 |
| `src/services/camera_service.*` | 设备 CRUD |
| `src/services/alarm_service.*` | 告警读写 + 时区归一化 + 补录去重 |
| `src/api/devices.cpp` | 5 个接口 |
| `src/api/alarms.cpp` | 4 个接口（含 legacy 回声接口） |
| `src/api/cameras.cpp` | 1 个接口（**硬编码列表**，见下文说明） |
| `src/api/dashboard.cpp` | 1 个接口 |
| `src/services/mqtt_publisher.hpp/.cpp` | MQTT 发布器**接口定稿**，实现为占位（阶段 3 填充） |
| `tests/compare_with_python.sh` | 逐接口对比验收脚本（27 项断言） |

### schema 的落地方式（这里有个关键设计）

Python 的 `create_all()` 在 C++ 里没有对应物。采用 **`sql/schema.sql` 作唯一真源 + CMake 在配置阶段嵌进二进制**：

- 不在运行时读文件：后端的工作目录会变（run.sh / systemd / 手动启动各不相同），
  靠相对路径找 `schema.sql` 早晚会在某个场景下找不到；
- 不手写两份：手写双份必然漂移，而漂移的表现是
  "新库能建表、旧库缺列"这种只在特定环境暴露的怪问题；
- 加了 `CMAKE_CONFIGURE_DEPENDS`：否则改了 `schema.sql` 不会自动重跑 cmake，
  会以为"改了没生效"。

### 验收结果

```
backend-cpp/tests/compare_with_python.sh
  → 通过 27   失败 0   跳过 1
```

覆盖范围：只读接口逐字段比对、查询/路径参数边界、写接口的**交叉可见性**
（在 A 写入、从 B 读出来 —— 两版共用同一个 MySQL，比"两边各写一遍再比响应"更有意义）、
时区换算、校验与错误响应的状态码。

另：`db_smoke_test` 19 项仍全通过（改写了结果集获取方式后回归确认）。

### 实测发现并修掉的 4 个问题

**1. FLOAT 列被读成 null** ⭐（最隐蔽）

`confidence` 列在 C++ 侧一律返回 `null`，而 Python 返回 `0.635777`。
其他类型（INTEGER / DATETIME / VARCHAR）全部正常 —— 只有 FLOAT 出问题。

根因是原来"先探长度、再 `mysql_stmt_fetch_column`"的两阶段取法：
绑定 `buffer_length = 0` 时，MySQL 对 **FLOAT 列**回填的 `length` 是 **0**，
于是值被读成空字符串，最终序列化成 `null`。

修复：改用 `STMT_ATTR_UPDATE_MAX_LENGTH` + `mysql_stmt_result_metadata` 的
`max_length`，一次性按每列真实最大长度分配缓冲区。更简单（不再需要两阶段）、
也不会截断。**这个 bug 只有靠与 Python 版逐字段对比才能发现** ——
它不报错、日志无异常，只是数值悄悄变成 null。

**2. `cpp-httplib` 设置了 `SO_REUSEPORT`，两个实例能共享同一端口** ⭐⭐

`/usr/include/httplib.h:2095` 处设置了 `SO_REUSEPORT`（Linux 上生效）。
这意味着**第二个实例不会因 EADDRINUSE 启动失败，而是和第一个共享端口**，
内核把连接轮流分给它们。

后果极恶劣：外部看到的是一台行为诡异的后端 —— 同一个请求这次走新代码、
下次走旧代码。我在验证时就撞上了：两个 C++ 实例同时在 18001 上，
一半请求由旧二进制应答，导致"改好的代码看起来没生效"，白排查一轮。

而 `run.sh` 的整套安全网（端口预检 + pid 存活校验）**正是建立在
"第二个实例会因 EADDRINUSE 失败"这个前提上的**。

修复：在 `listen()` 之前自己做一次 TCP 连接预检，端口已被占用就带明确提示
退出（非 0）。已实测：第二个实例会打印
`端口 18001 已被占用，拒绝启动（避免两个实例共享同一端口）` 并退出。

**3. 路径参数非整数返回了 404 而不是 422**

原路由正则是 `(\d+)`，于是 `/api/v1/alarms/abc` **匹配不到任何路由** → 落到兜底 404。
而 FastAPI 是先匹配路由、再做 int 转换，失败返回 **422**。
状态码不同会让客户端的错误分支走错。已改为 `([^/]+)` + handler 内显式转换。

**4. 畸形 JSON 返回了 400 而不是 422**

FastAPI 把 JSON 解析失败也算作请求体校验失败 → **422**。
已改（附带说明："更像 HTTP 语义的 400"在这里反而是错的，
前端是按 422 写错误提示逻辑的）。

### 顺带确认的两件事

- **`GET /api/v1/cameras` 是硬编码列表**，不读数据库。库里 5 台、它只返回 3 台，
  且字段名是 `id` 而不是 `camera_id`。已**逐字复刻**（含那三个写死的 location）。
  改成读库看起来像"顺手优化"，实际会改变条数和字段名，属于独立的产品决策。
- **`dashboard.total_alarms` 其实是 `len(alarms)`**（受 `LIMIT 20` 限制），
  不是全表告警总数 —— Python 版第 37 行那个 `if False` 造成的。
  已如实复刻：现在库里 93 条，接口返回 20。
  修好它会让首页的"报警总数"在切换瞬间从 20 跳到 93，看起来像 C++ 版引入了回归。

### 阶段 2 的有意差异（必须知道）

| 项 | Python | C++ | 理由 |
|---|---|---|---|
| `/health` 额外字段 | 无 | `impl: "cpp"`、`version` | 迁移期区分 18000/18001 连的是谁。**切换完成后可删** |
| `cameras.location` 等列为 NULL 时 | Pydantic 校验失败 → **500** | 读作空串 | 实测库里这些列**没有一个 NULL**，两版行为完全一致；容错读法只在 Python 会崩的场景下更健壮 |
| 校验失败的错误体 | `{"detail":[{...}]}`（Pydantic 结构化） | `{"detail":"字符串"}` | 状态码 422 一致；结构不同。前端的错误提示不解析这个结构 |

---

## 六、阶段 3 已完成并验证（2026-09-20）

### 交付

| 文件 | 内容 |
|---|---|
| `src/services/mqtt_publisher.*` | libmosquitto 实现：后台网络线程、自动重连、认证失败拉长退避、日志节流 |
| `src/services/alarm_queue_consumer.*` | hiredis 实现：独立线程、LMOVE+LREM 两阶段、启动恢复、去重、畸形报文丢弃 |
| `src/api/health.cpp` | `realtime/status` 改为报告两个通道的真实状态 |
| `tests/realtime_smoke_test.cpp` | 28 项断言（不需要 Mosquitto 账号） |

### 验收结果

```
realtime_smoke_test       →  28 项断言全通过，进程正常退出（退出码 0）
db_smoke_test             →  19 项全通过（无回归）
compare_with_python.sh    →  通过 27   失败 0   跳过 1
```

**补录链路（完整线程路径，不是单元测试直调）**：

```
redis-cli RPUSH industrial:alarm_queue '{...timestamp: 2026-09-20T16:45:00+08:00...}'
  → 第 3 秒被消费完（queue=0 processing=0）
  → MySQL: id=112 cam_05 sleeping 0.93 timestamp=2026-09-20 08:45:00   ← UTC 换算正确
  → realtime/status: restored=1
```

**崩溃恢复（kill -9 不丢告警）**：

```
消息留在 industrial:alarm_queue_processing（模拟处理中被杀）
  → 重启后端
  → 日志：启动恢复：把 1 条残留消息从 industrial:alarm_queue_processing 搬回队列
  → 补录成功 id=113，timestamp 保持 09:00:00
  → realtime/status: requeued_on_start=1 restored=1
```

### 实测踩到的 4 个问题（其中两个是隐蔽的挂死）

**1. `mosquitto_threaded_set()` 与 `mosquitto_loop_start()` 互斥** ⭐⭐

我按"多线程访问 client 就该告知库"的直觉调了 `mosquitto_threaded_set(client, true)`，
结果 `mosquitto_loop_start()` 直接返回 `MOSQ_ERR_INVAL(3)`。

libmosquitto 的文档写得很清楚（我一开始没读到）：

> `mosquitto_threaded_set`: "Used to tell the library that your application is using
> threads, **but not using `mosquitto_loop_start`**...
> **When using `mosquitto_loop_start`, this is set automatically.**"

两者同时用会被库当成非法组合。**而这个失败几乎没有症状** ——
连接看着建立了，但没有任何线程处理网络流量，publish 全部石沉大海。
定位方式是写最小探针逐行打印每个调用的返回码（不调 `threaded_set` 时 `loop_start` 返回 0）。

**2. `loop_start` 失败后再调 `stop()` → 进程挂死** ⭐⭐

`mosquitto_loop_stop()` 会去 join 网络线程；而如果 `loop_start` 当初失败了，
线程根本不存在，join 一个未初始化的句柄就挂死。
已加 `loop_started_` 标志：只有网络线程真的起来了才允许 join。

**3. `std::mutex` 自死锁（只在进程退出时暴露）** ⭐⭐

`AlarmQueueConsumer::stop()` 持着 `mutex_` 调用了 `drop_connection()`，
而后者又要锁同一把**非递归** mutex → 自死锁。

现象极难定位：测试跑完所有断言、“全部通过”都打出来了，进程就是不退出。
`/proc/<pid>/task` 里只剩 1 个线程且 `wchan=futex_do_wait`。
**线上表现就是“服务停不掉”**（`stop.sh` 后要等 kill -9）。

修复：锁内只判断状态，把会再次加锁的动作放到锁外。

**4. 测试输出重定向到文件时 stdout 是块缓冲**

进程被 timeout 杀掉后，缓冲区里的断言结果全部丢失 —— 表现成
“测试挂了但一行输出都没有”。这与本项目在 Python 侧踩过的
“print() 重定向到文件时块缓冲、tail -f 看不到日志”是**同一类问题**
（当时对策是 `PYTHONUNBUFFERED=1`）。对策：测试开头 `setvbuf(stdout, nullptr, _IONBF, 0)`。

### 一个“看起来能过、其实会误导”的细节

`realtime/status` 曾把认证失败报成 `connect rejected: The connection was refused`。
原因：MQTT 协议里 CONNACK 的 `rc=5` 意思是 "not authorised"，
而 libmosquitto 自己的 `MOSQ_ERR_CONN_REFUSED` 也恰好是 `5` ——
于是 `mosquitto_strerror(5)` 给出的是另一件事的描述，排查方向直接跑偏。
已改为认证失败时单独给文案。

### 阶段 3 的设计要点（与 Python 版的差异）

| 方面 | Python | C++ | 说明 |
|---|---|---|---|
| 队列消费者 | asyncio 后台任务 + `to_thread` | **独立 std::thread** | C++ 无事件循环，阻塞读写不影响 HTTP 线程池 |
| MQTT 重连 | paho 的 `reconnect_delay_set` | libmosquitto 的 `reconnect_delay_set` | 行为一致：1~30s，认证失败后 60~300s |
| 清理钩子 | `lifespan` 的 finally | 显式 `consumer.stop()` → `publisher.stop()` | **顺序不能反**：消费者补录后会发布，先关发布器会让最后几条补录发不出去 |

### 注意：两版同时运行会“分食”补录队列

两版共用同一个 Redis 队列，而 `LMOVE` 是原子的 ——
一条消息只会被其中一个进程拿到，**不会重复入库**。
但这也意味着迁移期做 A/B 验证时，队列消息会被随机分配到两版之一。
定位不到补录记录时先看这一点。

---

## 七、切换前的验收门槛（6 条，全部满足 ✅）

这 6 条是**切换动作的前置条件**，用来防止"接口通了就切"这种草率决定。
留在这里是因为它们对将来任何一次后端大改都仍然适用。

| # | 条件 | 达成情况 |
|---|---|---|
| 1 | 清单里所有接口全部 ✅ | ✅ 40/40（见第三节） |
| 2 | `db_smoke_test` 通过 | ✅ 19 项（含 300KB 二进制往返、BINARY 安全） |
| 3 | 前端**所有页面**实机走一遍 | ✅ 6 个页面，零失败请求、零控制台错误 |
| 4 | AI 服务完整链路验证 | ✅ 告警上报 → 入库 → MQTT → 截图入库 → 前端看图 |
| 5 | 明确 `/docs` 消失可接受 | ✅ 已确认接受；契约改以本文档 + 对照脚本为准 |
| 6 | `run.sh` 保留一键回退路径 | ✅ `BACKEND_IMPL` 开关，改一个词即回退 |

> 第 3、4 条我用浏览器工具**实际操作**了一遍（点开摄像头看视频是否真在播放、
> 打开标注编辑器核对框数、点导出按钮看磁盘产物），而不是只看接口返回 200 ——
> 接口契约和"页面看起来对不对"是两回事，两者互补。

---

## 八、阶段 4 已完成并验证（2026-09-23）

### 交付

10 个接口 + 一套替代 Pillow 的图片校验：

| 文件 | 内容 |
|---|---|
| `src/services/image_probe.{hpp,cpp}` | base64 严格解码 + JPEG/PNG/BMP/WEBP 校验与宽高读取 |
| `src/services/detection_store.{hpp,cpp}` | 检测框内存 Store（互斥锁 + 插入顺序） |
| `src/services/metrics_store.{hpp,cpp}` | 指标内存 Store（只留最新一份） |
| `src/services/snapshot_service.{hpp,cpp}` | 截图 CRUD，列表只查元数据列 |
| `src/api/detections.cpp` | `POST/GET /api/v1/detections[/{camera_id}]` |
| `src/api/metrics.cpp` | `GET/POST /api/v1/metrics` |
| `src/api/snapshots.cpp` | `GET/POST/DELETE /api/v1/snapshots` + `/{id}` + `/{id}/image` |
| `src/http_util.{hpp,cpp}` | 新增 FastAPI 形状的 422 校验错误体 |

### 验收结果

| 检查 | 结果 |
|---|---|
| 编译 | 零警告 |
| `image_probe_test` | **32 项通过**（含库里真实的 330KB / 1920x1080 截图） |
| `compare_phase4.sh` | **50 项通过、0 失败**（含自动清理测试数据）|
| `compare_with_python.sh`（回归） | 28 项通过、0 失败 |
| `db_smoke_test` / `realtime_smoke_test`（回归） | 19 / 28 项通过 |
| 并发压测 | 8 写线程 + 8 读线程、2400 次请求，零错乱 |

累计：**23 个接口**（阶段 2 的 10 + 阶段 3 的 0 内 API + 阶段 4 的 10，
其中阶段 3 主要是后台线程）。

### 图片校验：为什么不用 Pillow，以及"等价"到底等价到什么程度

Pillow 是个大依赖（还连带 numpy），为一个"校验上传的是不是合法图片"
引入整个图像处理栈不划算。libjpeg/libpng/libwebp 是三个轻量的 C 库，apt 就有。

但**"换个库"不等于"行为一样"**，所以先用真实 Pillow 跑了一遍对照矩阵
（Pillow 11.3.0，同一组输入：完整 / 截断一半 / 只留前 60 字节）：

| 格式 | 完整 | 截断一半 | 只有前 60 字节 |
|---|---|---|---|
| PNG | 通过 | 拒绝 | 拒绝 |
| JPEG | 通过 | **通过** | 拒绝 |
| BMP | 通过 | **通过** | **通过** |
| WEBP | 通过 | 拒绝 | 拒绝 |

这个矩阵解释了两件看起来"本该一致却不一致"的事：

- **JPEG 截断能被接受**不是 bug：libjpeg 会用灰底补齐缺失部分，图仍可看，
  Pillow 也一样接受。对告警截图来说，"收到一张略有瑕疵的图"远好于
  "因为图不完整而丢掉整条告警证据"，所以 C++ 侧保持同样的宽容。
- **BMP 在 C++ 侧被有意做得比 Pillow 更严**（校验头部声明的文件大小与
  实际字节数是否相符）。这是**唯一一处主动偏离**，理由见下。

### 与 Python 版的有意差异

| 项 | 差异 | 理由 |
|---|---|---|
| BMP 截断 | C++ 拒绝，Pillow 接受 | Pillow 对 BMP 只读头部就放行，连 60 字节的碎片都收。这种数据入库后前端只能显示破图，而且会占着 MEDIUMBLOB 的位置。宁可拒绝。 |
| `age_seconds` 时钟 | 用 `steady_clock`，Python 用 `time.time()` | 算的是"过了多久"，NTP 校时不该产生负值。对外都是秒 + 两位小数，表现一致。 |
| 422 错误体的 `msg` 文案 | 与 pydantic 逐字对齐了常见分支，罕见分支可能不同 | 形状（数组/字符串、字段名、类型）已完全对齐；文案不是契约。 |

### 实测发现并确认的 5 个细节

1. **422 的 `detail` 有两种形状，必须分开处理。** pydantic 的请求体/查询参数
   校验失败返回**数组**（`[{type,loc,msg,input,ctx}]`），而业务层
   `raise HTTPException(422, detail=str(e))` 返回**字符串**。
   若统一成一种，会有一类客户端解析失败。已分别实现：
   `http::validation_error()`（数组）与 `http::unprocessable()`（字符串）。
2. **查询参数校验失败时 `input` 是字符串**（`"0"`、`"abc"`），不是数字——
   因为校验发生在类型转换之前。照抄这个细节才能让错误体逐字一致。
3. **`camera_id` 在 store 里是"追加在末尾"，但在 GET 响应里是"第一个字段"。**
   POST 时 `record["camera_id"] = camera_id` 追加到末尾，但 GET 有
   `response_model=DetectionFrameView`，pydantic 会用 `DetectionFrameView(**record)`
   重建，重排成模型声明顺序。C++ 侧因此在 API 层显式按 view 顺序重建。
4. **`camera_id` 必须写进记录本身，不能只当 map 的 key。**
   `GET /api/v1/detections` 返回的是数组，每个元素要自带归属信息，
   否则前端无法把框分配到对应的视频画面上。第一次实现漏了这步，
   对照测试立刻抓到（返回的 `camera_id` 全是空串）。
5. **指标接口是"透传"而不是"建模"。** `extra="allow"` 意味着 AI 服务加新指标
   不需要动后端；C++ 侧若因为"类型更安全"而加白名单，就变成了静默锁死字段。
   真实消费者是外部代码：`ai-service/change/run_experiment.py` 读
   `metrics["weights"]` 与 `metrics["cameras"][cam]["push"]["ready_ms"]`，
   `frontend/src/views/MultiModelView.vue` 读分段耗时。对照脚本专门验证
   "扩展字段与嵌套结构没被丢掉"。

### 对照脚本的一处设计修正

`age_seconds` 是"距上次写入的秒数"，取决于请求发出的那一刻。
脚本顺序地给两个后端发请求，两者相隔几十毫秒，这个字段必然不同——
**它是两个进程时刻的差异，不是实现的差异**，逐字节比较只会得到假失败。
所以 `compare_phase4.sh` 把它排除后再严格比对，同时**单独断言**
它存在、是数值、在合理范围内（防止"变成了 null 或字符串"这种
被排除后就查不出的问题）。

---

## 九、阶段 5 已完成并验证（2026-09-23）

### 交付

| 文件 | 内容 |
|---|---|
| `src/services/keypoint_schema.{hpp,cpp}` | COCO 17 点定义、骨架、`flip_idx`、方案展开 |
| `src/services/analysis_store.{hpp,cpp}` | 多模型结果缓存（15s 过期 + 每个任务各自滞后时间） |
| `src/services/prelabel_client.{hpp,cpp}` | 预标注转发（不可用时降级） |
| `src/services/annotation_service.{hpp,cpp}` | 标注 CRUD + YOLO 导出 + 目录穿越防护 |
| `src/api/analysis.cpp`、`src/api/streams.cpp`、`src/api/annotations.cpp` | 17 个接口 |

### 验收结果

`tests/compare_phase5.sh` —— **50 项通过、0 失败**。覆盖：

- 只读接口逐字节一致（`classes` / `schema` / `stats`）
- **「422 还是 dropped」的分界**（见下）
- 帧的完整生命周期：建帧 → 读详情 → 取图片（md5）→ 改框 → 删帧
- 列表的四种过滤组合 + 404 + 路径参数非整数
- 导出：计数逐项一致、`data.yaml` 内容、`kpt_shape`/`flip_idx`
- **三种目录穿越写法都被 422 拒绝**（`/etc/cron.d`、`../../../tmp/evil`、`/tmp/outside`）
- 预标注在 AI 服务未启动时优雅降级

### ⚠️ 这个模块最容易写错的一处：校验的两层分界

Python 版里 `BoxIn` 是 pydantic 模型，而"类别白名单"和"框太小"是 service 层才检查的。
于是同一个"非法框"会走向**完全不同**的结果：

| 错误类型 | 结果 |
|---|---|
| `label` 空/超长、坐标越界或缺失、`visible` 越界 | **整个请求 422**，一个框都不落库 |
| 类别不在白名单、框太小、关键点个数不对 | **请求仍 201**，该框被丢弃，原因记在响应体的 `dropped` 里 |

分界写错的后果很重：把白名单检查也提到 API 层做 422，
那么"一次提交里有 1 个框写错类别"就会导致**另外 19 个正确的框全部丢失** ——
而 Python 的行为是保留 19 个、告诉你第 20 个为什么被丢。
`compare_phase5.sh` 专门用 10 个用例把这条分界钉住。

### 实测发现并对齐的 4 个细节

1. **`kpt_count` 在 POST 与详情接口里恒为 0**，只有列表接口回填真实值。
   原因是 Python 用 `FrameMeta.model_validate(orm_object)` 构造响应，
   而 `kpt_count` 不是数据库列 → pydantic 取默认值 0。
   **这是既有 bug，但前端已经绕过它**（`AnnotationView.vue:519` 的注释明确写了
   "详情接口不带 kpt_count，这里直接由框求和"），所以**有意复刻**。
   改"对"会让详情页与列表页显示不一致。
2. **`missing` 错误的 `input` 是父对象**，不是省略 —— 逐字对比时这个差别会暴露。
3. **`flip_idx` 必须先按 COCO 映射再转新索引**（顺序反了结果不同）。
   写错的后果是"训练不报错、只是学出左右不一致的解剖结构"，所以 `schema` 接口
   做成了逐字节对比。
4. **目录穿越要"先规范化再比前缀"**，不能检查字符串里有没有 `..` ——
   后者能绕过的写法太多（`a/../..`、符号链接、编码变体）。

---

## 十、阶段 6 已完成：`run.sh` 已切到 C++（2026-09-23）

### 切换方式：改一个词就能回退

`run.sh` 顶部新增开关，Python 的启动命令**保留在 `else` 分支里**（不是注释掉）：

```bash
BACKEND_IMPL="${BACKEND_IMPL:-cpp}"   # 改成 python 即一键回退
CPP_BACKEND_BIN="${PROJECT_DIR}/backend-cpp/build/industrial-backend"
```

### 端口策略：让 C++ 监听 18000

C++ 版默认监听 18001（迁移期与 Python 并存用），切换时用 `BACKEND_PORT` 覆盖成 **18000**。
理由：AI 服务的 `BACKEND_URL`、前端的 vite 代理默认值、`docs/端口配置说明.md`
的端口表**全都不用动**，切换对其它组件完全透明。

### 切换时修掉的 3 个真实问题

| 问题 | 后果 | 处理 |
|---|---|---|
| 收尾横幅打印 `http://localhost:18000/docs` | Swagger UI 在 C++ 版不存在，这个链接是 404 | 改为 `/health`，并说明接口契约现在看哪里 |
| MySQL 未就绪时会设 `DATABASE_URL=sqlite://...` | **SQLite 回退是 SQLAlchemy 的能力**，C++ 只走 MySQL 协议 → "起不来但报错难懂" | 明确拦住，给出两个选择（先起 MySQL / 或切回 Python） |
| `stop.sh` 没有 C++ 后端的兜底清理 | pid 文件失效时清不掉 | 补 `pkill -f "industrial-backend"`（必须 `-f`：`-x` 匹配不到 18 字符的进程名） |

### 切换后的验收（全部实测，不是"接口返回 200"）

| 验证项 | 结果 |
|---|---|
| `stop.sh` → `run.sh` 完整启停 | 三个服务全部就绪 |
| 18000 监听者 | `industrial-back`（C++ 二进制） |
| MQTT / Redis | `connected`，`auth_failed=false`，`healthy=true` |
| 前端 6 个页面 | **零失败请求、零控制台错误** |
| **视频播放** | `<video>` `readyState=4`、1920×1080、`currentTime` 递增、无 error |
| **检测框** | "画面内人员：15"、"检测更新于 0.27 秒前" |
| **推理指标** | 6.87ms / P95 14.16ms / 累计 268 帧 / GPU:0 |
| 导出数据集 | UI 点击 → 训练集 8 / 验证集 2 / 164 框，`data.yaml` 正确 |

视频那条最有说服力：它是 `AI 服务 → ffmpeg → RTMP → ZLMediaKit → FLV → 浏览器`
加上 `AI 服务 → HTTP → C++ 后端 → 前端轮询 → canvas 画框` 两条链路的**联合**验证。

### 已知的、切换时明确接受的代价

1. **`/docs`（Swagger UI）与 `/openapi.json` 消失** —— C++ 版无等价物。
   接口契约改以本文档的验收清单 + `backend-cpp/tests/compare_*.sh` 的断言为准。
2. **MySQL 不可用时没有 SQLite 回退**（那是 SQLAlchemy 的能力）。
3. **内存 Store（检测框/指标/分析）在重启后为空**，属设计如此。
   运维要知道："重启后首页实时框会短暂为空，AI 服务下个周期就补上了"。

### 运维命令速查

```bash
# 启动 / 停止全部服务
./run.sh
./stop.sh

# 回退到 Python 后端：把 run.sh 的 BACKEND_IMPL 改成 python，再 ./run.sh

# 重新编译 C++ 后端
cd backend-cpp && cmake -S . -B build && cmake --build build -j"$(nproc)"

# 全部测试：一条命令（**切换后就用这个**）
cd backend-cpp && bash tests/run-comparisons.sh
#   → 196 项断言，期望「合计：通过 196   失败 0」

# 后端状态与实时通道自检
curl -s localhost:18000/health
curl -s localhost:18000/api/v1/realtime/status
```

**切换之后怎么跑测试，是个真问题。** 上面那四个 `compare_*.sh` 原本都假设
"两个后端同时在跑"，而切换后 18000 已经被 C++ 占了、Python 不再启动 ——
直接跑会卡在开头的前置检查上。所以补了 `tests/run-comparisons.sh` 做编排：

1. 确认 18000 上是 C++（不是就报错退出，不会误测）；
2. 把 Python 临时起到 **18001**（带 `set -a; . ai-service/.env`，
   否则 MQTT/Redis 会静默 `enabled: false`），健康检查通过才继续；
3. 按 `PY=18001`、`CPP=18000` 跑四个对照脚本；
4. 跑三个 C++ 单元测试（不需要后端）；
5. `trap` 清理临时 Python，不留尾巴。

单独手跑某一个对照脚本时，注意阶段 1/2 那个脚本用的是 **`PY_BASE`/`CPP_BASE`**，
其余三个用 **`PY`/`CPP`** —— 这个不一致是真实存在的坑：只导出后者的话，
`compare_with_python.sh` 会静默退回默认值（`18000` 当 Python、`18001` 当 C++），
于是**把 C++ 当成 Python 去比**，表现为 `/health` 报"有差异"
（其实是 `impl`/`version` 两个字段没被排除掉）。现在两者已互相兼容，
但手跑时两套都显式给上最稳妥。

> 另一个会让人误判的点：**AI 服务只在往现役后端（18000）推检测**。
> 所以两边 `/detections` 的摄像头集合天然不同，比较时**不能取数组第一个元素**
> 来比结构，要挑两边都有的那条（套件里用脚本自己写入的 `cam_cmp`）。
> 这不是缺陷，是环境差异 —— 但写对照测试时必须意识到。

> ⚠️ **因为 `SO_REUSEPORT`，"curl 有响应"不能证明跑的是新二进制**。
> cpp-httplib 默认设置了这个选项，两个实例能同时绑定同一端口而不报错，
> 内核轮流分配连接 —— 症状是"改好的代码看起来没生效"。
> 所以启动前有 TCP 预检，排查时要看**监听者个数**而不是"有没有监听"：
> `ss -lnt | awk 'NR>1{print $4}' | grep -c ':18000$'`
>
> 完整踩坑记录见 `backend-cpp/README.md` 与仓库记忆
> `/memories/repo/backend-cpp-lessons.md`。

### 用这套对照脚本做将来的回归

`backend-cpp/tests/compare_*.sh` 建议**长期保留**。它们不只是迁移期的验收工具：
以后改任何一处后端逻辑（尤其是"看起来无害"的小改动），
都可以再跑一遍确认没有引入行为差异。这比人工点页面可靠得多 ——
它们覆盖的是接口契约，人工点页面覆盖的是"看起来对不对"，两者互补。

---

## 十一、复盘：这次迁移最值得留下的经验

1. **"等价"不能靠感觉，要能重复验证。**
   整个迁移里最有价值的产出不是那几千行 C++，而是那批断言 ——
   它们把"行为一致"从一句承诺变成了每次都能复现的检查。
   > 顺带一个容易被忽略的教训：**别在文档里写一个没有命令能复现的数字**。
   > 这里原写的是"211 项断言"，但按 `tests/run-comparisons.sh` 的口径实际是 196
   > （4 个对照脚本 193 项 + 3 个单元测试程序按 1 项计），两边对不上 ——
   > 根本原因是没有早一点做这个编排脚本，计数口径一直靠人工累。
   > 现在文档只引用命令和它的期望输出，不再手写总数。

2. **框架替你做的事，是重写时最大的风险点。**
   编译器能抓到的错误都不难，难的是 pydantic 悄悄做的那些事：
   缺失字段填默认值、类型宽松强转、一次性返回所有错误、`null` 只对 `Optional` 合法。
   这些规则**必须先实测出真值**，不能靠猜。

3. **原有的 bug 要照抄，不能顺手"修好"。**
   `kpt_count` 恒为 0、`dashboard.total_alarms` 受 LIMIT 影响、
   `/cameras` 硬编码 —— 这些都被消费方（前端、AI 服务、实验脚本）绕过了。
   单方面改"对"就是在制造不兼容，而且很隐蔽。

4. **静默降级比报错更危险。**
   MQTT 少了账号密码不会报错，只是 `enabled: false`；
   内存 Store 少了锁在单线程下也看不出问题。这类问题的共同点是
   **表面上一切正常**，所以要么加断言，要么加自检接口。

5. **测试脚本自己也会骗人。**
   这次踩到三种：夹具被 `/tmp` 清理后静默跳过（仍报"失败 0"）、
   跨进程比较内存 Store 顺序（历史不同必然假失败）、
   把"随时刻变化"的字段拿去逐字节比较。
   共同教训是：**测试失败时先怀疑测试**，但要分清"测试写错了"和"实现真的不一样"。
