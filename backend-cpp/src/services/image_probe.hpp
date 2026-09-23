#pragma once
//   图片校验与解码（对应 Python 版 app/services/snapshot_service.py 的
//   decode_and_validate_image，Pillow 的替代实现）
//
// ============================================================================
// 为什么不能直接信任上传的字节
// ============================================================================
// 截图通过 base64 提交。如果不校验，攻击者可以把任意内容（甚至可执行文件）
// 塞进数据库的 MEDIUMBLOB 列 —— 后台看着"一切正常"，直到有人把它当图片用。
// 所以流程必须是：base64 解码 → 校验确实是受支持的图片 → 读出**真实**宽高。
//
// ============================================================================
// 与 Pillow 的等价性（已用同一组输入逐格实测，见 tests/image_probe_test.cpp）
// ============================================================================
// Pillow 的 verify() 对不同格式的强度**并不一样**，实测矩阵：
//
//   格式   完整文件   截断一半   只有前 60 字节
//   PNG    通过       拒绝       拒绝
//   JPEG   通过       通过       拒绝        ← 对 JPEG 几乎不做数据校验
//   BMP    通过       通过       通过        ← 对 BMP 几乎完全不校验
//   WEBP   通过       拒绝       拒绝
//
// 本实现的选择：
//   PNG  —— 完整解码（校验 CRC + inflate），与 Pillow **一致**
//   JPEG —— libjpeg 完整解码，但容忍"数据提前结束"这类警告，与 Pillow **一致**
//           （理由：libjpeg 会用灰底补齐，图仍可看；而拒绝会让告警截图丢失，
//             这个方向的风险比存一张略有瑕疵的图更大）
//   WEBP —— 先取特征再完整解码，与 Pillow **一致**
//   BMP  —— 头部解析 + **校验声明的文件大小与实际字节数相符**，
//           这一条比 Pillow 更严（Pillow 连 60 字节都放行）。
//           有意为之：一个声明 9270 字节却只有 60 字节的 BMP 是明确损坏的，
//           存进去只会变成一张打不开的图。已记录在迁移文档的"有意差异"里。
//
// ============================================================================
// 内存上限
// ============================================================================
// PNG/WEBP 的完整性校验需要真正解码，内存约等于解码后的像素数据
// （1080p RGBA ≈ 8MB）。给一个 64MB 的硬上限：超过就退化为"只校验头部 + 读尺寸"，
// 避免一个超大图把后端内存打爆。JPEG 是逐行解码，内存只有一行，不受此限。

#include <string>

namespace app::services {

// 与 Python 版 snapshot_service.py 的常量一致
constexpr long long kMaxImageBytes = 16LL * 1024 * 1024 - 1;  // MEDIUMBLOB 上限 - 1
constexpr std::size_t kMaxDecodeBytes = 64u * 1024 * 1024;     // 解码校验的内存上限

struct ImageProbeResult {
    std::string bytes;      // base64 解码后的原始图片字节
    int width = 0;
    int height = 0;
    std::string mime_type;  // image/jpeg / image/png / image/bmp / image/webp
};

// 严格 base64 解码，语义与 Python 的 base64.b64decode(s, validate=True) 对齐：
//   - 只允许 A-Za-z0-9+/ 与末尾的 '='（**不接受**换行/空格/URL-safe 的 -_）
//   - 长度必须是 4 的倍数
//   - '=' 只能出现在末尾且最多 2 个
//   - 空串合法（解码出 0 字节）
// 失败时 error 里是可读原因。
bool base64_decode_strict(const std::string& input, std::string& out, std::string& error);

// 标准 base64 编码（带填充）。
//
// 用它把库里的截图 BLOB 转成 AI 服务能接收的形式
// （见 annotation_service 的"难照导入"：截图直接喂给预标注模型）。
// 与解码严格对称：编码出来的结果一定能被 base64_decode_strict 解回原字节。
std::string base64_encode(const std::string& raw);

// 识别格式 + 读尺寸 + 完整性校验。失败时 error 里是可读原因。
// 成功时填入 mime_type / width / height。
bool probe_image(const std::string& bytes, int& width, int& height,
                 std::string& mime_type, std::string& error);

// 完整流程：剥 data URL 前缀 → base64 解码 → 大小检查 → 图片校验。
// 失败时 error 里是可直接回给客户端的文案（对应 Python 的 SnapshotError）。
bool decode_and_validate_image(const std::string& image_base64,
                               ImageProbeResult& out, std::string& error);

}  // namespace app::services
