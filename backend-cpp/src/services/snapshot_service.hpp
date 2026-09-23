#pragma once
//   报警截图的业务逻辑（对应 Python 版 app/services/snapshot_service.py）
//
// ============================================================================
// 这个模块的安全责任比它看起来重
// ============================================================================
// 截图是**唯一一处"把外部字节直接存进数据库"**的入口，所以：
//
//   1. 绝不信任上传的字节。必须先 base64 严格解码，再校验它**确实是图片**
//      （而不是只看扩展名或 Content-Type），并读出真实宽高。
//      否则任何内容都能塞进库 —— 包括可执行文件、畸形数据、探测载荷。
//      校验实现见 services/image_probe.hpp（替代 Python 版的 Pillow）。
//
//   2. 限制单张大小。MEDIUMBLOB 上限 16MB，超了要么插入失败（500），
//      要么在解码阶段就把内存打爆（base64 解码后是原大小的 3/4，
//      但一个 100MB 的请求体会先被 HTTP 层接收）。
//
//   3. 列表查询**绝不能** SELECT image 列。50 条 × 300KB ≈ 15MB JSON，
//      前端会直接卡死；而且这些字节读进来纯粹是浪费内存。
//      所以 width/height/mime_type/image_size 这几个元数据列必须独立存在
//      （见 sql/schema.sql 里 alarm_snapshots 的说明）。
//
// 与 Python 版的行为差异：无。`SnapshotError` 对应 HTTP 422，
// 且 detail 是**字符串**（不是 pydantic 的数组）—— 与 FastAPI 的
// `raise HTTPException(status_code=422, detail=str(error))` 一致，实测确认。

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../db.hpp"
#include "../http_util.hpp"

namespace app::services {

// 截图数据不合法。抛出方无需关心 HTTP，由 API 层转成 422。
class SnapshotError : public std::runtime_error {
public:
    explicit SnapshotError(const std::string& message) : std::runtime_error(message) {}
};

struct SnapshotCreated {
    std::int64_t id = 0;
    std::string camera_id;
    std::string alarm_type;
    std::int64_t image_size = 0;
    std::string created_at;
};

class SnapshotService {
public:
    explicit SnapshotService(db::DbPool& pool) : pool_(pool) {}

    // 创建截图。图片不合法时抛 SnapshotError（调用方转 422）。
    // message 会被截断到 512 字符（与 Python 的 message[:512] 一致）。
    SnapshotCreated create(const std::string& camera_id,
                           const std::string& alarm_type,
                           const std::string& image_base64,
                           const std::string& message,
                           double confidence,
                           const std::optional<std::int64_t>& alarm_id);

    // 列表：只查元数据列，绝不带 image。
    // ⚠️ 注意 camera_id / alarm_type 的过滤条件是 `if camera_id:` ——
    // Python 里空字符串是 falsy，所以**传空串等于不过滤**。
    // 这不是笔误，是实际行为，必须保持一致（前端有可能传空串表示"全部"）。
    std::pair<std::int64_t, std::vector<http::Json>> list(
        const std::string& camera_id, const std::string& alarm_type, int limit,
        int offset);

    // 单条元数据；不存在返回 nullopt
    std::optional<http::Json> get(std::int64_t snapshot_id);

    // 图片本体 + mime；不存在返回 nullopt
    std::optional<std::pair<std::string, std::string>> get_image(std::int64_t snapshot_id);

    // 删除；不存在返回 false
    bool remove(std::int64_t snapshot_id);

private:
    db::DbPool& pool_;

    // 元数据列的 SELECT 清单。抽出来是为了保证"列表"与"单条"用的列完全一致，
    // 避免某处手滑多带了 image。
    static const char* meta_columns();
    static http::Json to_meta(const db::Result& result, std::size_t row);
};

}  // namespace app::services
