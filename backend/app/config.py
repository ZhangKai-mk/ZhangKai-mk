import os
from pathlib import Path

# 项目根目录（.../project1-1）。
# backend/app/config.py → parents[0]=app, [1]=backend, [2]=project1-1。
# 导出标注数据集、找训练脚本都要用到它，不能在代码里写死绝对路径。
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings:
    APP_NAME = "Industrial Monitoring Backend"
    APP_VERSION = "0.2.0"
    # 正式环境使用 MySQL；本地无 MySQL 时可临时改成 sqlite:///./alarms.db
    #
    # 端口是 3307 而不是 3306：宿主机上另装了一个本地 MySQL 占用 3306，
    # 见 deploy/docker-compose.yml 中 mysql 服务的说明。
    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        "mysql+pymysql://industrial:industrial123@127.0.0.1:3307/industrial?charset=utf8mb4",
    )
    # ---------------- Redis（告警补录队列） ----------------
    # 端口是 6380 而不是默认的 6379：宿主机 6379 被**另一个项目**的容器
    # （visionops-redis，0.0.0.0:6379）占用。指向它会有两个后果：
    #   1. 本项目的告警队列会被写进别人的 Redis 实例，两边 key 空间混在一起；
    #   2. 那个容器一停，本项目的补录能力跟着失效。
    # 这与 MySQL 从 3306 挪到 3307 是同一类冲突，处理方式也一致：独立实例 + 独立端口。
    # 留空 = 关闭补录功能（AI 服务只在后端不可用时写入该队列）。
    REDIS_URL = os.getenv("REDIS_URL", "")
    # 队列 key。用项目前缀而不是裸 "alarm_queue"：
    # 同一个 Redis 实例上以后可能跑别的应用，裸 key 太容易撞名。
    ALARM_QUEUE_KEY = os.getenv("ALARM_QUEUE_KEY", "industrial:alarm_queue")
    # 消费中的暂存 key（见 alarm_queue_consumer 的可靠性说明）
    ALARM_QUEUE_PROCESSING_KEY = os.getenv(
        "ALARM_QUEUE_PROCESSING_KEY", "industrial:alarm_queue_processing"
    )
    # 队列轮询间隔（秒）。补录是兜底路径，不需要高频。
    ALARM_QUEUE_POLL_SEC = float(os.getenv("ALARM_QUEUE_POLL_SEC", "2"))
    # 单轮最多补录多少条，避免后端刚启动时一次拉爆数据库
    ALARM_QUEUE_BATCH = int(os.getenv("ALARM_QUEUE_BATCH", "50"))
    # ZLMediaKit 管理接口地址与密钥（服务端到服务端调用，不经过浏览器，因此不受跨域限制）
    ZLMEDIAKIT_URL = os.getenv("ZLMEDIAKIT_URL", "http://127.0.0.1:8080").rstrip("/")
    ZLMEDIAKIT_SECRET = os.getenv("ZLMEDIAKIT_SECRET", "industrial-zlm-secret-2026")
    ALLOWED_ORIGINS = [
        origin.strip()
        for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
        if origin.strip()
    ]

    # ---------------- 数据标注 / 自训练数据集 ----------------
    # 允许标注的类别。改这里（或设环境变量 ANNOTATION_CLASSES=person,phone）就能扩类别，
    # 后端会拒绝名单外的标签 —— 关键原因：一个拼错的标签会在 data.yaml 里
    # 悄悄多出一个类别，训练时不会报错，只会让模型学得莫名其妙。
    # 顺序即 YOLO 的 class_id 顺序（person=0）。
    ANNOTATION_CLASSES = [
        item.strip()
        for item in os.getenv("ANNOTATION_CLASSES", "person").split(",")
        if item.strip()
    ]
    # YOLO 数据集的默认导出位置。放在 ai-service/change/data/annotations 下，
    # 与项目既有的"改模型"实验目录保持一致，训练脚本默认从这里读。
    ANNOTATION_EXPORT_DIR = os.getenv(
        "ANNOTATION_EXPORT_DIR",
        str(PROJECT_ROOT / "ai-service" / "change" / "data" / "annotations"),
    )
    # 导出目录白名单：接口允许传自定义目录，但必须落在项目内。
    # 否则一个请求就能把数据集写到 /etc 或 ~/.ssh 下（目录穿越）。
    ANNOTATION_EXPORT_ROOTS = [PROJECT_ROOT]

    # ---------------- 姿态标注方案 ----------------
    # pose7  = 精简 7 点（本项目睡岗判定只用鼻/双耳/双肩）
    # pose17 = COCO 完整 17 点
    ANNOTATION_KPT_MODE = os.getenv("ANNOTATION_KPT_MODE", "pose7")
    # AI 预标注服务地址（由 ai-service 提供）。不可用时前端退化为纯手工标注。
    PRELABEL_URL = os.getenv("PRELABEL_URL", "http://127.0.0.1:8010").rstrip("/")

    # ---------------- MQTT（告警实时推送） ----------------
    # 拓扑：AI 服务 → HTTP → 后端入库 MySQL → 后端 publish → Mosquitto → 前端订阅
    #
    # 为什么由**后端**发而不是 AI 服务直接发：
    #   AI 直发延迟最低，但可能出现「前端已经弹出告警、数据库里却没有这条记录」，
    #   值班员点详情页会 404。由后端在入库成功之后发布，就能保证
    #   「前端看到的每一条告警都一定已在 MySQL 里」，并且带着真实的告警 id。
    #
    # ⚠️ Mosquitto 的 allow_anonymous 是 false（/etc/mosquitto/conf.d/default.conf），
    #    必须配用户名密码，否则连不上。
    MQTT_ENABLED = os.getenv("MQTT_ENABLED", "1") == "1"
    MQTT_HOST = os.getenv("MQTT_HOST", "127.0.0.1")
    MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
    MQTT_USERNAME = os.getenv("MQTT_USERNAME", "")
    MQTT_PASSWORD = os.getenv("MQTT_PASSWORD", "")
    # 主题前缀。加 "industrial/" 前缀是为了和宿主机上其他项目（visionops）的
    # 主题空间隔离 —— 这个 broker 是宿主机装的，不只服务本项目。
    MQTT_TOPIC = os.getenv("MQTT_TOPIC", "industrial/alarms")
    # QoS 1：至少一次。告警允许偶尔重复（前端可去重），但不能丢。
    MQTT_QOS = int(os.getenv("MQTT_QOS", "1"))
    # 保留消息关闭：告警是事件流，不是状态。
    # 若开 retain，前端一连上就会立刻收到最后一条历史告警，造成「刚打开页面就弹旧告警」。
    MQTT_RETAIN = os.getenv("MQTT_RETAIN", "0") == "1"

    @property
    def mqtt_ready(self) -> bool:
        """是否具备连接条件。缺用户名密码时直接判为不可用，
        避免在 allow_anonymous=false 的 broker 上刷一屏连接失败日志。"""
        return bool(self.MQTT_ENABLED and self.MQTT_USERNAME and self.MQTT_PASSWORD)


settings = Settings()
