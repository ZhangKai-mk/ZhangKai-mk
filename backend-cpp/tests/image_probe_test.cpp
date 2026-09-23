//   图片校验测试：base64 严格解码 + 四种格式的校验强度矩阵
//
// ============================================================================
// 这个测试的期望值不是"我觉得应该怎样"，而是**跑真实 Pillow 得到的结果**
// ============================================================================
// 用同一组输入喂给 Python 版（Pillow）与本实现，把 Pillow 的结果固化成断言，
// 这样"与 Python 等价"就不是嘴上说说，而是每次构建都能复现的检查。
//
// Pillow 实测（2026-09-23，Pillow 11.3.0）：
//   格式   完整   截断一半   只有前 60 字节
//   PNG    通过   拒绝       拒绝
//   JPEG   通过   通过       拒绝
//   BMP    通过   通过       通过
//   WEBP   通过   拒绝       拒绝
//
// 本实现唯一**有意**更严的是 BMP（校验声明的文件大小与实际字节数相符）——
// 见 image_probe.hpp 的说明。测试里对这三处显式标注。
//
// 前置：需要 /tmp/imgfix 下的测试图（由 tests/make_fixtures.sh 生成）
// 运行：./build/image_probe_test [fixtures目录]
// ============================================================================

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/config.hpp"
#include "../src/db.hpp"
#include "../src/services/image_probe.hpp"

namespace {

int g_failures = 0;
int g_skipped = 0;

void check(bool condition, const std::string& what) {
    if (condition) {
        std::printf("  [ OK ] %s\n", what.c_str());
    } else {
        std::printf("  [FAIL] %s\n", what.c_str());
        ++g_failures;
    }
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream input(path, std::ios::binary);
    if (!input) return false;
    out.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    return true;
}

std::string to_base64(const std::string& raw) {
    static const char* table =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((raw.size() + 2) / 3 * 4);
    std::size_t i = 0;
    while (i + 3 <= raw.size()) {
        const auto a = static_cast<unsigned char>(raw[i]);
        const auto b = static_cast<unsigned char>(raw[i + 1]);
        const auto c = static_cast<unsigned char>(raw[i + 2]);
        out.push_back(table[a >> 2]);
        out.push_back(table[((a & 0x03) << 4) | (b >> 4)]);
        out.push_back(table[((b & 0x0F) << 2) | (c >> 6)]);
        out.push_back(table[c & 0x3F]);
        i += 3;
    }
    const std::size_t rest = raw.size() - i;
    if (rest == 1) {
        const auto a = static_cast<unsigned char>(raw[i]);
        out.push_back(table[a >> 2]);
        out.push_back(table[(a & 0x03) << 4]);
        out.push_back('=');
        out.push_back('=');
    } else if (rest == 2) {
        const auto a = static_cast<unsigned char>(raw[i]);
        const auto b = static_cast<unsigned char>(raw[i + 1]);
        out.push_back(table[a >> 2]);
        out.push_back(table[((a & 0x03) << 4) | (b >> 4)]);
        out.push_back(table[(b & 0x0F) << 2]);
        out.push_back('=');
    }
    return out;
}

// 对一段"原始文件字节"跑完整校验流程（内部会 base64 编码再解码）
bool validate_raw(const std::string& raw, app::services::ImageProbeResult& out,
                  std::string& error) {
    return app::services::decode_and_validate_image(to_base64(raw), out, error);
}

// 期望：通过/拒绝
void expect_accept(const std::string& label, const std::string& raw,
                   const std::string& expect_mime, int expect_w, int expect_h) {
    app::services::ImageProbeResult result;
    std::string error;
    const bool ok = validate_raw(raw, result, error);
    if (ok) {
        check(result.mime_type == expect_mime && result.width == expect_w &&
                  result.height == expect_h,
              label + " 通过且尺寸/类型正确（" + result.mime_type + " " +
                  std::to_string(result.width) + "x" + std::to_string(result.height) + "）");
    } else {
        check(false, label + " 应当通过，却被拒绝: " + error);
    }
}

void expect_reject(const std::string& label, const std::string& raw) {
    app::services::ImageProbeResult result;
    std::string error;
    const bool ok = validate_raw(raw, result, error);
    check(!ok, label + " 应当被拒绝" + (ok ? "，但通过了（校验太弱）" : "（" + error + "）"));
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // 见 realtime_smoke_test 的说明

    const std::string fixtures = (argc > 1) ? argv[1] : "/tmp/imgfix";

    // =======================================================================
    std::printf("========== 1) base64 严格解码（与 Python validate=True 对齐）==========\n");
    // =======================================================================
    // 期望值取自实测 Python：
    //   正常/空串 通过；无填充/含换行/含空格/URL-safe/非法字符/长度模4余1/
    //   多余填充/仅填充 全部拒绝
    struct B64Case {
        const char* label;
        const char* input;
        bool accept;
    };
    const B64Case cases[] = {
        {"正常 aGVsbG8=", "aGVsbG8=", true},
        {"空串", "", true},
        {"无填充 aGVsbG8", "aGVsbG8", false},
        {"含换行", "aGVs\nbG8=", false},
        {"含空格", "aGVs bG8=", false},
        {"URL-safe 字符 -", "aGVsbG8-", false},
        {"非法字符 !", "aGVs!bG8=", false},
        {"长度模4余1", "aGVsbG8xa", false},
        {"多余填充 ==", "aGVsbG8==", false},
        {"仅填充 ====", "====", false},
        {"带 data URL 前缀", "data:image/jpeg;base64,aGVsbG8=", true},
    };
    for (const auto& item : cases) {
        std::string decoded;
        std::string error;
        // data URL 前缀由 decode_and_validate_image 处理，这里单独测纯解码
        const bool is_data_url = std::string(item.input).rfind("data:", 0) == 0;
        bool ok;
        if (is_data_url) {
            app::services::ImageProbeResult probe;
            std::string probe_error;
            // 前缀能剥掉即可（内容本身不是图片，所以会走到图片校验那一层）
            app::services::decode_and_validate_image(item.input, probe, probe_error);
            ok = probe.bytes == "hello";
        } else {
            ok = app::services::base64_decode_strict(item.input, decoded, error);
        }
        check(ok == item.accept, std::string("base64 ").append(item.label) +
                                     (item.accept ? " 接受" : " 拒绝"));
        if (item.accept && !is_data_url && !decoded.empty()) {
            check(decoded == "hello", std::string("base64 ").append(item.label) +
                                          " 解码结果正确");
        }
    }
    // 空串解出 0 字节
    {
        std::string decoded = "x";
        std::string error;
        app::services::base64_decode_strict("", decoded, error);
        check(decoded.empty(), "空串解码出 0 字节");
    }

    // =======================================================================
    std::printf("\n========== 2) 图片校验矩阵（对照 Pillow 实测结果）==========\n");
    // =======================================================================
    struct Format {
        const char* name;
        const char* ext;
        const char* mime;
    };
    const Format formats[] = {
        {"JPEG", "jpg", "image/jpeg"},
        {"PNG", "png", "image/png"},
        {"BMP", "bmp", "image/bmp"},
        {"WEBP", "webp", "image/webp"},
    };

    const int kWidth = 64;
    const int kHeight = 48;
    bool have_fixtures = true;
    for (const auto& format : formats) {
        std::string raw;
        if (!read_file(fixtures + "/t." + format.ext, raw)) have_fixtures = false;
    }
    if (!have_fixtures) {
        std::printf("  [跳过] 未找到测试图（%s/t.{jpg,png,bmp,webp}）\n", fixtures.c_str());
        std::printf("         生成：backend-cpp/tests/make_fixtures.sh %s\n", fixtures.c_str());
        ++g_skipped;
    } else {
        for (const auto& format : formats) {
            std::string raw;
            read_file(fixtures + "/t." + format.ext, raw);
            std::printf("  --- %s（%zu 字节）---\n", format.name, raw.size());

            expect_accept(std::string(format.name) + " 完整", raw, format.mime, kWidth, kHeight);

            const std::string half = raw.substr(0, raw.size() / 2);
            const std::string head = raw.substr(0, std::min<std::size_t>(60, raw.size()));

            // 截断一半：只有 JPEG 是与 Pillow 一致地"通过"
            // （libjpeg 用灰底补齐，图仍可看；拒绝反而会让告警截图丢失）
            if (std::string(format.ext) == "jpg") {
                app::services::ImageProbeResult truncated;
                std::string truncated_error;
                const bool accepted = validate_raw(half, truncated, truncated_error);
                // 注意：先把描述串拼接成具名变量再传 printf ——
                // 直接写 printf("%s", ("x" + e).c_str()) 会拿到临时串的悬垂指针
                const std::string description =
                    accepted ? "通过（与 Pillow 一致）"
                             : "拒绝（与 Pillow 不同）: " + truncated_error;
                check(accepted, std::string("JPEG 截断一半 ") + description);
            } else {
                // PNG/WEBP：与 Pillow 一致地拒绝
                // BMP：本实现**有意**比 Pillow 更严（Pillow 通过）
                expect_reject(std::string(format.name) + " 截断一半", half);
            }
            // 前 60 字节：JPEG/PNG/WEBP 与 Pillow 一致；BMP 本实现更严
            expect_reject(std::string(format.name) + " 只有前 60 字节", head);
        }

        // 非图片内容
        std::printf("  --- 非图片内容 ---\n");
        expect_reject("纯文本", std::string("this is definitely not an image, just text"));
        std::string fake = std::string("\x89PNG\r\n\x1a\n", 8);
        for (int i = 0; i < 200; ++i) fake.push_back(static_cast<char>(i * 7));
        expect_reject("伪造的 PNG 签名 + 垃圾数据", fake);
        expect_reject("空字节串", std::string());
    }

    // =======================================================================
    std::printf("\n========== 3) 真实数据库截图（200~400KB 的 JPEG）==========\n");
    // =======================================================================
    {
        app::Config cfg = app::load_config();
        app::db::DbPool pool(cfg.mysql, 2);
        std::string error;
        if (!pool.verify(error)) {
            std::printf("  [跳过] 无法连接数据库\n");
            ++g_skipped;
        } else {
            app::db::DbConn conn = pool.acquire();
            // 只取 image 列，且只取一条 —— 与列表接口"绝不 SELECT image"的原则不冲突，
            // 这里是测试，目的就是验证真实 BLOB 能被正确校验
            const auto rows = conn.query(
                "SELECT id, image, image_size, width, height, mime_type"
                " FROM alarm_snapshots ORDER BY id DESC LIMIT 1");
            if (!rows.ok || rows.size() == 0) {
                std::printf("  [跳过] 库里没有截图记录\n");
                ++g_skipped;
            } else {
                const auto blob = rows.get(0, "image");
                const auto expect_w = rows.get_int(0, "width").value_or(0);
                const auto expect_h = rows.get_int(0, "height").value_or(0);
                const auto expect_mime = app::db::value_or_empty(rows.get(0, "mime_type"));
                std::printf("  取到 id=%lld 的截图，%zu 字节\n",
                            static_cast<long long>(rows.get_int(0, "id").value_or(0)),
                            blob.has_value() ? blob->size() : 0);

                app::services::ImageProbeResult result;
                std::string probe_error;
                const bool ok = blob.has_value() &&
                                validate_raw(*blob, result, probe_error);
                check(ok, "真实截图通过校验" + (ok ? "" : ": " + probe_error));
                if (ok) {
                    check(result.mime_type == expect_mime,
                          "识别出的类型与库里一致（" + result.mime_type + " vs " +
                              expect_mime + "）");
                    check(result.width == static_cast<int>(expect_w) &&
                              result.height == static_cast<int>(expect_h),
                          "读出的尺寸与库里记录一致（" + std::to_string(result.width) +
                              "x" + std::to_string(result.height) + " vs " +
                              std::to_string(expect_w) + "x" + std::to_string(expect_h) + "）");
                    check(static_cast<long long>(result.bytes.size()) ==
                              static_cast<long long>(blob->size()),
                          "解码后的字节数与 BLOB 长度一致");
                }
            }
        }
    }

    // =======================================================================
    // 4) 大小上限
    // =======================================================================
    std::printf("\n========== 4) 大小上限 ==========\n");
    {
        // 构造一个合法的 base64 但解出来超过 MEDIUMBLOB 上限的串
        // 注意：这里不该走图片校验，而是要在解码后就因为大小被拒
        const std::size_t oversize = static_cast<std::size_t>(app::services::kMaxImageBytes) + 4;
        std::string huge(oversize, 'A');
        const std::string encoded = to_base64(huge);
        app::services::ImageProbeResult result;
        std::string error;
        const bool ok = app::services::decode_and_validate_image(encoded, result, error);
        check(!ok && error.find("图片过大") != std::string::npos,
              "超过 MEDIUMBLOB 上限被拒绝（" + error + "）");
    }

    std::printf("\n=====================================\n");
    if (g_failures == 0) {
        std::printf("全部通过%s\n", g_skipped > 0 ? "（有跳过项）" : "");
        return 0;
    }
    std::printf("失败 %d 项\n", g_failures);
    return 1;
}
