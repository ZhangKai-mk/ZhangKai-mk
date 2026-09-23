#pragma once
//   数据标注的业务逻辑 + YOLO 数据集导出
//   （对应 Python 版 app/services/annotation_service.py，744 行）
//
// ============================================================================
// 安全与健壮性要点（照搬 Python 版，每一条都有实际原因）
// ============================================================================
//   1. 上传的字节绝不直接信任：复用 image_probe 的图片校验
//      （base64 解码 → 校验是不是图片 → 读真实宽高）。
//      两处各写一份校验逻辑，必然会漏掉某一处。
//
//   2. **标签必须在白名单内**。一个拼错的标签会在 data.yaml 里静默多出
//      一个类别，训练不报错，只是模型学不出来 —— 这类问题排查成本极高，
//      所以在入口就拦掉。
//
//   3. **关键点个数必须等于当前方案定义的 K**。顺序即语义：
//      第 3 个点就是"左耳"，个数对不上意味着语义整体错位，
//      绝不能"能存就存"。
//
//   4. **导出目录必须落在项目目录内**（目录穿越防护）。
//      接口允许传自定义目录，但一个请求不能把数据集写到 /etc 或 ~/.ssh 下。
//
//   5. 列表查询**绝不把 BLOB 拉进内存**（与 snapshots 同一理由）。
//
//   6. **不改动已存在表的结构**（加列需要数据库迁移），
//      新增的汇总字段（kpt_count）在查询时聚合回填。

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../config.hpp"
#include "../db.hpp"
#include "../http_util.hpp"
#include "keypoint_schema.hpp"

namespace app::services {

// 标注数据不合法。对应 HTTP 422，detail 是**字符串**（不是 pydantic 数组）。
class AnnotationError : public std::runtime_error {
public:
    explicit AnnotationError(const std::string& message) : std::runtime_error(message) {}
};

// 归一化坐标下的最小边长。
// 比这更小的框几乎肯定是误拖出来的（1080p 上约 2px），
// 留着只会在训练集里制造噪声。
constexpr double kMinBoxSide = 0.002;

// 一个规整好的框（含归一化后的关键点）
struct CleanBox {
    std::string label;
    double x1 = 0.0;
    double y1 = 0.0;
    double x2 = 0.0;
    double y2 = 0.0;
    struct Point {
        int kp_index = 0;
        double x = 0.0;
        double y = 0.0;
        int visible = kVisibleLabeled;
    };
    std::vector<Point> keypoints;
};

// 帧的元数据（不含 BLOB）
struct FrameMeta {
    std::int64_t id = 0;
    std::string camera_id;
    std::int64_t width = 0;
    std::int64_t height = 0;
    std::string mime_type = "image/jpeg";
    std::int64_t image_size = 0;
    std::int64_t box_count = 0;
    std::int64_t kpt_count = 0;  // 不是数据库列，查询时聚合回填
    std::string note;
    std::string created_at;
    std::string updated_at;
};

struct FrameSaved {
    FrameMeta meta;
    std::vector<http::Json> boxes;
    std::vector<std::string> dropped;
};

struct ImportResult {
    int imported = 0;
    std::vector<std::int64_t> frame_ids;
    int prelabeled_frames = 0;
    int skipped = 0;
    std::string message;
};

struct ExportResult {
    std::string output_dir;
    std::string data_yaml;
    std::string task;
    std::vector<std::string> classes;
    std::optional<std::vector<int>> kpt_shape;
    std::optional<std::vector<int>> flip_idx;
    std::int64_t train_images = 0;
    std::int64_t val_images = 0;
    std::int64_t total_boxes = 0;
    std::int64_t total_keypoints = 0;
    std::int64_t boxes_without_keypoints = 0;
    std::int64_t skipped_empty = 0;
    bool empty_included = true;
    int effective_val_percent = 20;
    std::int64_t skipped_bad_label = 0;
};

class AnnotationService {
public:
    AnnotationService(db::DbPool& pool, const Config& config)
        : pool_(pool), config_(config), schema_(resolve_kpt_schema(config.annotation_kpt_mode)) {}

    const KptSchema& schema() const { return schema_; }
    const std::vector<std::string>& classes() const { return config_.annotation_classes; }

    // ---------------- 写 ----------------
    // 图片不合法或数据非法时抛 AnnotationError
    FrameSaved create_frame(const std::string& camera_id, const std::string& image_base64,
                            const http::Json& raw_boxes, const std::string& note);
    std::pair<std::optional<FrameMeta>, std::vector<std::string>> replace_boxes(
        std::int64_t frame_id, const http::Json& raw_boxes,
        const std::optional<std::string>& note);
    bool delete_frame(std::int64_t frame_id);

    // ---------------- 读 ----------------
    struct FrameList {
        std::int64_t total = 0;
        std::vector<FrameMeta> items;
    };
    FrameList list_frames(const std::string& camera_id, bool only_empty, bool only_pose,
                          int limit, int offset);
    std::optional<FrameMeta> get_frame(std::int64_t frame_id);
    std::vector<http::Json> get_boxes_with_keypoints(std::int64_t frame_id);
    std::optional<std::pair<std::string, std::string>> get_image(std::int64_t frame_id);
    http::Json stats();

    // ---------------- 难例导入 ----------------
    // prelabel 由调用方注入（预标注需要访问 AI 服务，不属于本类的职责）
    ImportResult import_from_snapshots(int limit, const std::string& camera_id,
                                       const std::string& alarm_type, bool prelabel);

    // ---------------- 导出 ----------------
    ExportResult export_yolo(const std::optional<std::string>& output_dir,
                             const std::string& task, int val_percent, bool include_empty,
                             bool clean);

    // 纯函数，抽出来便于单测
    static bool is_val(std::int64_t frame_id, int val_percent);

private:
    db::DbPool& pool_;
    const Config& config_;
    KptSchema schema_;

    // 规整一个框；失败时抛 AnnotationError（调用方收集成 dropped）
    CleanBox clean_one_box(const http::Json& box) const;

    void insert_boxes(db::DbConn& conn, std::int64_t frame_id,
                      const std::vector<CleanBox>& boxes);
    std::string resolve_output_dir(const std::optional<std::string>& output_dir) const;
    static std::string extension_for_mime(const std::string& mime);
};

// 把帧元数据转成 FrameMeta 接口的 JSON（字段顺序 = pydantic 声明顺序）
http::Json frame_meta_to_json(const FrameMeta& meta, bool with_kpt_count);

}  // namespace app::services
