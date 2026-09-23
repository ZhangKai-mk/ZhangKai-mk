# 实时告警通道（MQTT + Redis 补录队列）

> 最后更新：2026-09-20
> 相关代码：`backend/app/services/mqtt_publisher.py`、`backend/app/services/alarm_queue_consumer.py`、
> `frontend/src/api/mqtt.ts`、`frontend/src/components/AlarmToast.vue`、`deploy/mqtt/`

---

## 一、这套东西解决什么问题

改造前的告警链路只有一条：**AI 服务 → HTTP POST → 后端 → MySQL**。它有两个缺口：

| 缺口 | 后果 |
| --- | --- |
| **没有实时通道** | 告警列表页只有个「刷新」按钮，不刷新就看不到新告警。值班员正在看视频画面时，恰好是最需要被提醒的时刻，却什么提示都没有。 |
| **后端挂了就丢告警** | `AlarmReporter` 有 `rpush` 到 Redis 的兜底代码，但**全项目没有任何消费者**，而且 `REDIS_URL` 从来没配过 —— 等于兜底路径是死代码。后端一宕机，告警只剩终端里的一行 stdout。 |

所以本次补上两条通道：

- **MQTT**：把"有新告警"这件事实时推给浏览器（**可以有损** —— 丢一条只是少弹一次窗，DB 里还有）；
- **Redis 补录队列**：后端不可用时先把告警存起来，等它恢复再补录进 MySQL（**不能丢**）。

一句话记住分工：**MySQL 负责不丢，MQTT 负责快，Redis 负责后端不在的时候兜住。**

---

## 二、数据流

```
                                ┌──────────────────────────────────────┐
   AI 服务 (stream_puller.py)   │  AlarmReporter.report_alarm()        │
   检测到睡岗/离岗              │   ① POST /api/v1/alarms              │
        │                       │   ② 失败 → RPUSH industrial:alarm_queue
        └──────────────────────▶│   ③ 再失败 → 打 stdout                │
                                └──────────────┬───────────┬───────────┘
                                               │①成功      │②失败
                                               ▼           ▼
                                ┌──────────────────┐  ┌─────────────────────┐
                                │ 后端 C++          │  │ Redis (6380)         │
                                │  写 MySQL         │  │ industrial:          │
                                │  ↓                │  │   alarm_queue        │
                                │  publish MQTT     │  └──────────┬──────────┘
                                └────────┬─────────┘             │
                                         │                       │ 消费者每 2s 轮询
                                         │                       │ (alarm_queue_consumer)
                                         │                       │ 补录进 MySQL + 补发 MQTT
                                         │                       └──────────┐
                                         ▼                                  │
                              ┌─────────────────────┐                       │
                              │ Mosquitto           │◀──────────────────────┘
                              │  1883 (MQTT)        │
                              │  9002 (WebSocket)   │
                              └──────────┬──────────┘
                                         │ topic: industrial/alarms
                                         ▼
                              ┌─────────────────────┐
                              │ 前端 (AlarmToast)    │  全局顶部弹窗，任何页面都能看到
                              └─────────────────────┘
```

---

## 三、一次性配置（必须做，需要 sudo）

因为要写 `/etc/mosquitto/` 并重启 systemd 服务，**这一步不能自动化，需要你手动执行一次**：

```bash
sudo /home/eden/ShiXun/project1-1/deploy/mqtt/setup-mqtt-auth.sh
```

脚本会：

1. 从 `ai-service/.env` 读发布账号、从 `frontend/.env` 读只读账号（**配置文件是唯一来源**，脚本里不另存一份密码）；
2. 用 `mosquitto_passwd` 创建/更新这两个用户；
3. 把 `deploy/mqtt/acl` 安装到 `/etc/mosquitto/acl`，并把 `acl_file` 写进 `/etc/mosquitto/conf.d/default.conf`；
4. 重启 Mosquitto 并打印验证命令。

执行完**重启后端**（认证失败时重连间隔会被拉到 60~300 秒，不重启最长要等 5 分钟才会自己连上）。

### 为什么要分两个账号

浏览器里的一切都是公开的（F12 就能看到 `VITE_MQTT_PASSWORD`）。所以**不能**让前后端共用一个账号 —— 那等于把发布权限公开，任何人都能往 `industrial/alarms` 发伪造告警。

对安防系统来说，伪造的"一切正常"比"看不到告警"更危险。所以：

| 账号 | 位置 | 权限 |
| --- | --- | --- |
| `industrial-backend` | 后端（服务端，凭据不公开） | `topic write industrial/#` |
| `industrial-frontend` | 浏览器（凭据公开） | `topic read industrial/#` |

脚本会在两个账号同名时**直接报错退出**，防止有人图省事合并。

---

## 四、验证

```bash
# 1. 后端自检：一次看清 MQTT 与队列的真实状态
curl -s http://127.0.0.1:18000/api/v1/realtime/status | python -m json.tool

# 期望（账号创建成功且后端已重启）：
#   "mqtt": { "connected": true, "auth_failed": false, "published": N }
#   "alarm_queue": { "connected": true, "restored": N, "deduplicated": N }

# 2. 手动发一条 MQTT 告警，看前端是否弹窗
mosquitto_pub -h 127.0.0.1 -p 1883 \
  -u industrial-backend -P '<ai-service/.env 里的密码>' \
  -t industrial/alarms \
  -m '{"event":"alarm.created","id":9999,"camera_id":"cam_test","type":"sleeping","message":"通道自检","confidence":0.99,"timestamp":"2026-09-20T08:00:00Z"}'

# 3. 只读账号应当发不出去（被拒绝才说明 ACL 生效）
mosquitto_pub -h 127.0.0.1 -p 1883 \
  -u industrial-frontend -P '<frontend/.env 里的密码>' \
  -t industrial/alarms -m test

# 4. 测 Redis 补录：直接往队列塞一条，看是否入库
docker exec industrial-redis redis-cli RPUSH industrial:alarm_queue \
  '{"camera_id":"cam_03","type":"sleeping","message":"补录测试","confidence":0.9,"timestamp":"2026-09-20T06:30:00+00:00"}'
docker exec industrial-mysql mysql --default-character-set=utf8mb4 \
  -uindustrial -pindustrial123 industrial -e "SELECT id,camera_id,type,timestamp FROM alarms ORDER BY id DESC LIMIT 3;"
```

---

## 五、端口与冲突（本机踩过的第三、第四例）

| 服务 | 本项目端口 | 被谁占了原端口 |
| --- | --- | --- |
| Redis | **6380** | 6379 → `visionops-redis` 容器（另一个项目） |
| Mosquitto WebSocket | **9002** | 9001 → `visionops-minio` 容器（另一个项目） |
| MySQL | 3307 | 3306 → 宿主机本地 MySQL（历史遗留） |
| 后端 | 18000 | 8000 → `visionops-backend` 容器 |

> ⚠️ **本机同时跑着两个项目**，端口冲突是这个环境最容易踩的坑。
> 改动任何端口前，先看 `docs/端口配置说明.md` 的检查清单。
> 判断端口归属：`docker ps --format 'table {{.Names}}\t{{.Ports}}'`。

**这次的关键发现**：如果"启用 Redis"时图省事指向 `redis://127.0.0.1:6379`，
它的真实后果不是"连不上"，而是**连上了别人的 Redis 实例** —— 告警队列被写进另一个项目的库，
而且对方容器一停，本项目的补录能力跟着失效。这类"连上了但连错了"比直接报错难查得多。

---

## 六、设计决策与理由

### 6.1 为什么由**后端**发布 MQTT，而不是 AI 服务直接发？

AI 直发能省一次 HTTP 往返，但会出现一个时间窗：**前端已经弹出告警，数据库里却还没有这条记录** ——
值班员点进详情页 404。

由后端在 `db.commit()` **之后**发布，得到一条硬保证：

> 前端看到的每一条告警，都一定已经在 MySQL 里，并且带着真实的告警 id。

代价是多一次服务间跳转（本机 <1ms，可忽略）。

### 6.2 为什么 MQTT 发布失败绝不抛异常？

`mqtt_publisher.py` 的所有失败路径都只返回 `False`。这不是偷懒，是为了切断一个**灾难性耦合**：

```
如果 publish 能抛异常：
  MQTT 挂了 → 告警接口返回 500 → AI 服务以为上报失败
            → 把告警扔进 Redis 补录队列 → 同一条告警被记两次
```

所以"职责边界"是明确的：**MQTT 只负责实时提醒，失败不影响入库。**
接口层因此**故意不写** `try/except` —— 一旦写了就给了这种耦合一个藏身处。

### 6.3 为什么补录用两个 list（LMOVE + LREM）而不是 BLPOP？

`BLPOP` 是**取出即删除**。取出后如果进程崩溃或写库失败，这条告警就凭空消失了 ——
而补录队列存在的唯一意义就是"不丢告警"。

所以采用"搬运 + 确认"两阶段：

1. `LMOVE queue processing LEFT RIGHT` —— 原子地把消息挪到"处理中"列表；
2. 写 MySQL + 补发 MQTT；
3. `LREM processing 1 <原始报文>` —— **成功后才真正删除**。

任一步失败，消息都还在 `processing` 里等下轮重试。后端启动时会先把 `processing` 里的残留搬回
`queue`（`_requeue_orphans`），所以 `kill -9` 也不会丢。

代价是**至少一次投递** → 用 `find_recent_duplicate()` 按
`(camera_id, type, timestamp ±3 秒)` 去重。±3 秒是安全的：同类告警在每路摄像头上都有
`ALARM_COOLDOWN_SEC`（默认 60 秒）冷却，"同一路 + 同一类型 + 3 秒内两条"在正常情况下不可能出现。

### 6.4 补录的告警为什么要用**上报方给的时间**，而不是"补录这一刻"？

`AlarmService.create_alarm()` 原先**忽略**传入的 `timestamp`，一律用 `datetime.utcnow()`。
这对补录场景是错的：后端宕机 10 分钟后再补录，值班员看到的时间会变成"后端恢复的时刻"，
而真实告警时间（人是什么时候趴下的）**永久丢失**。

现在优先采用上报方给出的时间。实测验证：塞进队列时给 `06:30:00Z`，
补录入库后 `alarms.timestamp = 2026-09-20 06:30:00`（而不是补录时刻）。

> 顺带修的一个 bug：Pydantic 会把 `...T06:30:00+00:00` 解析成 **aware** datetime，
> 而数据库列是 naive。直接塞会因为时区导致整体偏移。所以统一走
> `to_naive_utc()` —— HTTP 路径和补录路径**共用同一个换算**，
> 否则会出现"补录进来的告警时间比正常入库的早 8 小时"这种极难解释的现象。

### 6.5 前端为什么走 Vite 代理，而不是直连 `ws://<IP>:9002`？

`vite.config.ts` 里加了 `/mqtt` 代理（`ws: true`）。好处：

1. **不写死 IP** —— 值班室电脑用 `http://<开发机IP>:5173` 打开也能直接用，
   否则换台机器就得改代码重新构建；
2. 不用去 Mosquitto 侧处理 Origin 限制；
3. 上生产换成 Nginx 的 `proxy_pass`（带 `Upgrade` 头）即可，**前端代码零改动**。

> `ws: true` 是必需的。少了它 Vite 只会按普通 HTTP 转发，WebSocket 握手失败，
> 症状是前端一直停在"连接中"。

### 6.6 前端 `clean: true`：不接收离线期间的积压告警

MQTT 可以配成持久会话，重连后把离线期间的 QoS 1 消息补发过来。这里**故意关掉**：
值班员断网重连后被几十条历史告警同时弹窗淹没，反而会漏掉当前真正要看的那一条。
历史记录归 MySQL 和列表页管。

### 6.7 为什么要有一个"通道异常"常驻提示？

`AlarmToast.vue` 在非正常状态会常驻一个状态胶囊。

理由：**一个静默失效的实时通道，比没有实时通道更危险。**
值班员看到"没弹窗"会判断成"一切正常"，而实际上消息根本没到。
所以宁可常驻一个不太好看的提示，也不能让"没有消息"和"通道坏了"看起来一样。

同理，后端启动时会打印实时通道横幅，并提供了 `/api/v1/realtime/status` ——
两端都能看状态，部署验收时对比着查。

---

## 七、排障

| 症状 | 原因与处理 |
| --- | --- |
| 后端日志 `连接被拒绝（reason=Not authorized）` | Mosquitto 里没有该用户或密码不一致 → 跑 `setup-mqtt-auth.sh`，然后**重启后端** |
| 前端胶囊显示 `Not authorized` | 同上。说明代理链路是通的（已经走到 MQTT 协议层），只是账号问题 |
| 前端胶囊显示 `连接中…` 一直不变 | Vite 代理的 `ws: true` 丢了，或 `MQTT_WS_TARGET` 指错端口 |
| `auth_failed: true` 但密码看着对 | 检查 `frontend/.env` 与 `ai-service/.env` 是否被 `set -a` 加载到 —— 后端读的是**环境变量**，不是文件本身 |
| 队列只涨不掉 | 后端没起，或 AI 侧与后端的队列 key 不一致。先看 `/api/v1/realtime/status` 的 `alarm_queue.connected`，再确认 `ALARM_QUEUE_KEY` 两端一致 |
| 补录重复入库 | 检查 `find_recent_duplicate` 的窗口是否被改小；`deduplicated` 计数在自检接口里 |
| `alarm-queue` 日志刷 `Redis 不可用` | Redis 容器没起来。这是**可降级**的：补录失效但告警仍走 HTTP 正常入库 |

---

## 八、已知限制 / 未验证项

诚实列出，避免后来的人误以为都验过了。

| 项 | 状态 |
| --- | --- |
| Redis 补录链路（入队→消费→入库→去重→时间戳） | ✅ **已实测验证** |
| MQTT 发布器的降级行为（连不上时不抛异常、日志节流） | ✅ **已实测验证** |
| 前端 WebSocket 代理链路（浏览器 → Vite → Mosquitto） | ✅ 已验证能走到 MQTT 协议层（拿到 `Not authorized`） |
| **前端收到告警并弹窗** | ⏳ **待验证** —— 需要先创建 Mosquitto 账号（sudo 步骤） |
| Mosquitto ACL 的"只读账号发不出去" | ⏳ 待验证（脚本末尾有验证命令） |
| Nginx 的 `/mqtt` 反向代理 | ❌ **未配置**。compose 里的 `deploy/nginx/default.conf` 还没有 ws 转发，走容器部署时前端订阅不通用 |

### 其他已知问题（既有，非本次引入）

- `GET /api/v1/alarms` 返回的 `timestamp` 是 naive 字符串（无 `Z`），
  前端若直接交给 `new Date()` 会差一个时区。MQTT payload 里已由后端补了 `Z`
  （见 `_iso_utc_z`），所以弹窗的时间是对的；**列表页仍受影响**。
- 队列消费者与 HTTP 接口跑在**同一个事件循环**上。消费者里所有同步数据库调用都
  用 `asyncio.to_thread` 丢到线程池，不会阻塞接口；但补录量大时（一次几十条）
  仍会占用线程池，属可接受范围。
- 后端是**单进程**（内存 Store 决定的），所以消费者不能靠"多开 worker"扩展。
