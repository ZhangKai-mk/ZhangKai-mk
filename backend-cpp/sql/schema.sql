-- ============================================================================
--  C++ 后端的表结构（等价于 Python 版 SQLAlchemy 的 Base.metadata.create_all）
--
--  本文件是**唯一真源**：CMake 在配置阶段把它读进来、嵌进二进制
--  （见 CMakeLists.txt 里生成 schema_sql.hpp 的部分）。
--  所以不需要在运行时找文件路径 —— 工作目录或部署路径一变就找不到
--  schema.sql，那类问题很难查。
--
--  ⚠️ 全部语句必须是 IF NOT EXISTS 形式（幂等）。
--     后端每次启动都会执行一遍，不能因为表已存在就报错退出。
--     这也正是 Python 版 create_all 的语义。
--
--  ⚠️ 本文件的 DDL 是从**线上实际的 MySQL** 用 SHOW CREATE TABLE 导出来的，
--     不是照着 ORM 代码猜的。两版后端共用同一个数据库，列类型/索引/外键
--     必须逐字一致，否则切换后会出"某个查询突然变慢"或"外键约束冲突"这种
--     只在运行期暴露的问题。
--
--  为什么不用 ORM：C++ 没有等价物。这里显式写出 SQL，好处是 DDL 可被 DBA
--  直接审阅、可以单独执行、也可以直接拿去做迁移脚本。
-- ============================================================================

-- ---------------------------------------------------------------------------
-- cameras：摄像头设备注册表
-- ---------------------------------------------------------------------------
-- 对应 Python 版 app/models/camera.py。
-- camera_id 是业务主键（如 cam_01），id 只是自增代理键 —— 所以 camera_id
-- 必须建 UNIQUE 索引，否则同一路摄像头能被注册多次，
-- 表现为设备列表里出现重复项、且状态更新只影响其中一条。
CREATE TABLE IF NOT EXISTS `cameras` (
  `id`         INT NOT NULL AUTO_INCREMENT,
  `camera_id`  VARCHAR(64)  NOT NULL,
  `name`       VARCHAR(128) NOT NULL,
  `location`   VARCHAR(255) DEFAULT NULL,
  `ip`         VARCHAR(64)  DEFAULT NULL,
  `status`     VARCHAR(32)  DEFAULT NULL,
  `created_at` DATETIME     DEFAULT NULL,
  `updated_at` DATETIME     DEFAULT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `ix_cameras_camera_id` (`camera_id`),
  KEY `ix_cameras_id` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------------
-- alarms：告警记录
-- ---------------------------------------------------------------------------
-- 对应 app/models/alarm.py。
-- 注意 `type` 和 `timestamp` 都是 MySQL 保留字或高频列，查询时**必须加反引号**，
-- 否则 SQL 语法错误。AI 服务每 5 秒推一次指标、每条告警都会写这张表，
-- 所以 camera_id / type / timestamp 三个维度都建了索引。
CREATE TABLE IF NOT EXISTS `alarms` (
  `id`         INT NOT NULL AUTO_INCREMENT,
  `camera_id`  VARCHAR(64) NOT NULL,
  `type`       VARCHAR(32) NOT NULL,
  `message`    TEXT,
  `confidence` FLOAT       DEFAULT NULL,
  `timestamp`  DATETIME    DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `ix_alarms_type` (`type`),
  KEY `ix_alarms_timestamp` (`timestamp`),
  KEY `ix_alarms_id` (`id`),
  KEY `ix_alarms_camera_id` (`camera_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------------
-- alarm_snapshots：告警截图（图片本体入库）
-- ---------------------------------------------------------------------------
-- 对应 app/models/snapshot.py。
--
-- ⚠️ image 必须是 MEDIUMBLOB，不能是 BLOB 也不能是 TEXT：
--      BLOB 上限 64KB，而一张 1920x1080 JPEG 约 200~400KB，直接插不进去；
--      TEXT 带字符集转换，会损坏图片字节（而且不报错，只在看图时发现坏）。
--      MEDIUMBLOB 上限 16MB，够用。
--
-- ⚠️ 列表接口绝不能 SELECT image 列：50 条 × 300KB ≈ 15MB JSON，
--      前端会直接卡死。列表只查元数据，图片走 /snapshots/{id}/image 按需加载。
--      所以 width/height/mime_type/image_size 这几个元数据列要独立存在。
--
-- alarm_id 不设外键：告警记录可以单独清理（clear_snapshots.py --with-alarms），
-- 截图也不应该因为告警被清而级联消失。
CREATE TABLE IF NOT EXISTS `alarm_snapshots` (
  `id`         INT NOT NULL AUTO_INCREMENT,
  `alarm_id`   INT          DEFAULT NULL,
  `camera_id`  VARCHAR(64)  NOT NULL,
  `alarm_type` VARCHAR(32)  NOT NULL,
  `confidence` FLOAT        DEFAULT NULL,
  `message`    VARCHAR(512) DEFAULT NULL,
  `width`      INT          DEFAULT NULL,
  `height`     INT          DEFAULT NULL,
  `mime_type`  VARCHAR(32)  DEFAULT NULL,
  `image_size` INT          DEFAULT NULL,
  `image`      MEDIUMBLOB   NOT NULL,
  `created_at` DATETIME     DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `ix_alarm_snapshots_alarm_id` (`alarm_id`),
  KEY `ix_alarm_snapshots_camera_id` (`camera_id`),
  KEY `ix_alarm_snapshots_id` (`id`),
  KEY `ix_alarm_snapshots_alarm_type` (`alarm_type`),
  KEY `ix_alarm_snapshots_created_at` (`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------------
-- annotation_frames：标注帧（一帧存一张图）
-- ---------------------------------------------------------------------------
-- 对应 app/models/annotation.py 的 AnnotationFrame。
--
-- 与 alarm_snapshots 的区别：snapshot 是"系统自动产生的证据"，只写不改；
-- annotation_frame 是"人要反复编辑的训练素材"，需要改框、删帧、
-- 按类别统计、导出数据集。生命周期不同，所以分表。
--
-- box_count 是**冗余字段**：列表页要显示"这张图标了几个框"，
-- 若每行都去 COUNT(*) 关联一遍，翻几十页会明显变慢。
-- 代价是增删框时必须同步维护它 —— 见 annotation service。
CREATE TABLE IF NOT EXISTS `annotation_frames` (
  `id`         INT NOT NULL AUTO_INCREMENT,
  `camera_id`  VARCHAR(64)  NOT NULL,
  `width`      INT          DEFAULT NULL,
  `height`     INT          DEFAULT NULL,
  `mime_type`  VARCHAR(32)  DEFAULT NULL,
  `image_size` INT          DEFAULT NULL,
  `note`       VARCHAR(255) DEFAULT NULL,
  `box_count`  INT NOT NULL,
  `image`      MEDIUMBLOB   NOT NULL,
  `created_at` DATETIME     DEFAULT NULL,
  `updated_at` DATETIME     DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `ix_annotation_frames_created_at` (`created_at`),
  KEY `ix_annotation_frames_id` (`id`),
  KEY `ix_annotation_frames_camera_id` (`camera_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------------
-- annotation_boxes：标注框（一个框 = 一个"人的实例"）
-- ---------------------------------------------------------------------------
-- ⚠️ 坐标必须是**归一化**的 0~1，不能存像素：
--      训练时图片会被 resize 到 imgsz，前端画布尺寸也 ≠ 原图尺寸。
--      存像素坐标就要在每个环节各换算一次，多一个换算就多一处出错的地方。
--
-- ON DELETE CASCADE 让删帧时自动清框。注意 SQLite 默认不启用外键，
-- 所以 Python 版 service 层仍显式删框 —— C++ 版也照做，保证两种数据库行为一致。
--
-- frame_id 必须先于本表建：外键要求被引用表（annotation_frames）已存在。
CREATE TABLE IF NOT EXISTS `annotation_boxes` (
  `id`         INT NOT NULL AUTO_INCREMENT,
  `frame_id`   INT NOT NULL,
  `label`      VARCHAR(64) NOT NULL,
  `x1`         FLOAT NOT NULL,
  `y1`         FLOAT NOT NULL,
  `x2`         FLOAT NOT NULL,
  `y2`         FLOAT NOT NULL,
  `created_at` DATETIME DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `ix_annotation_boxes_frame_id` (`frame_id`),
  KEY `ix_annotation_boxes_id` (`id`),
  -- 联合索引：导出数据集按 frame_id 取框、统计按 label 分组，两者都能覆盖
  KEY `ix_annotation_boxes_frame_label` (`frame_id`,`label`),
  CONSTRAINT `annotation_boxes_ibfk_1` FOREIGN KEY (`frame_id`)
      REFERENCES `annotation_frames` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- ---------------------------------------------------------------------------
-- annotation_keypoints：姿态标注的关键点
-- ---------------------------------------------------------------------------
-- 一个"人"（annotation_boxes 的一行）挂着 K 行关键点，
-- kp_index 从小到大对应 keypoint_schema 里的 names 顺序。
--
-- visible 的三态必须区分开，不能"没标的点就不写"：
--     2 = 已标且可见     → 参与 loss
--     1 = 已标但被遮挡   → 参与 loss，同时教模型"这个位置可以看不到"
--     0 = 未标 / 不确定  → 被忽略，不产生 loss
-- 如果把"没标"和"标了但看不见"都简单省略，模型会被迫把看不清的点也学成可见，
-- 反而降低鲁棒性。
--
-- 注意：本表**没有**对 box_id 建外键（线上表就是这样）。
-- 所以删框时必须在 service 层显式删关键点，不能指望级联。
CREATE TABLE IF NOT EXISTS `annotation_keypoints` (
  `id`         INT NOT NULL AUTO_INCREMENT,
  `frame_id`   INT NOT NULL,
  `box_id`     INT NOT NULL,
  `kp_index`   INT NOT NULL,
  `x`          FLOAT NOT NULL,
  `y`          FLOAT NOT NULL,
  `visible`    INT NOT NULL,
  `created_at` DATETIME DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `ix_annotation_keypoints_box_id` (`box_id`),
  KEY `ix_annotation_keypoints_id` (`id`),
  KEY `ix_annotation_keypoints_frame` (`frame_id`),
  KEY `ix_annotation_keypoints_frame_id` (`frame_id`),
  KEY `ix_annotation_keypoints_box_kp` (`box_id`,`kp_index`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
