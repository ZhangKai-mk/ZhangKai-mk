#pragma once
//   摄像头设备 CRUD（对应 Python 版 app/services/camera_service.py）
//
// 为什么单独一层 service 而不是把 SQL 写在 handler 里：
//   dashboard 与 devices 两个接口都要读 cameras 表，而且字段序列化必须一致。
//   handler 里各写一份 SQL 的话，迟早会出现"同一个摄像头在两个接口里
//   字段不一样"的问题，而这类不一致极难发现。

#include <optional>
#include <string>
#include <vector>

#include "db.hpp"
#include "json_models.hpp"

namespace app::services {

// PATCH 的部分更新。用 optional 区分**"没传这个字段"**和"传了空值"：
//   - 没传（nullopt）→ 不改动该列（对应 Python 的 exclude_unset=True）
//   - 传了 ""（有值但为空）→ 真的把该列改成空串
// 这个区分是必须的：前端"清空备注"和"不提交备注"是两种完全不同的意图。
struct CameraPatch {
    std::optional<std::string> name;
    std::optional<std::string> location;
    std::optional<std::string> ip;
    std::optional<std::string> status;

    bool empty() const {
        return !name.has_value() && !location.has_value() && !ip.has_value() &&
               !status.has_value();
    }
};

class CameraService {
public:
    explicit CameraService(db::DbConn& conn) : db_(conn) {}

    // 对应 list_cameras()：按 id 升序；online_only 时只取 status='online'
    std::vector<models::CameraRow> list(bool online_only, std::string& error);

    std::optional<models::CameraRow> get(const std::string& camera_id, std::string& error);

    std::optional<models::CameraRow> create(const std::string& camera_id,
                                            const std::string& name,
                                            const std::string& location,
                                            const std::string& ip,
                                            const std::string& status,
                                            std::string& error);

    std::optional<models::CameraRow> update(const std::string& camera_id,
                                            const CameraPatch& patch, std::string& error);

    // 返回 true 表示确实删掉了一行；false 且 error 为空 = 记录不存在（对应 404）
    bool remove(const std::string& camera_id, std::string& error);

private:
    db::DbConn& db_;
};

}  // namespace app::services
