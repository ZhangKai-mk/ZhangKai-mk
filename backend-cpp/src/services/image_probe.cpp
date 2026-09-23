#include "image_probe.hpp"

#include <csetjmp>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// 三个 C 库的头文件都没有自己包 extern "C"，所以在 C++ 里必须手工包，
// 否则链接时会因为名字修饰（name mangling）找不到符号。
extern "C" {
#include <jpeglib.h>
#include <png.h>
#include <webp/decode.h>
#include <webp/demux.h>
}

namespace app::services {
namespace {

// ---------------------------------------------------------------------------
// base64
// ---------------------------------------------------------------------------
int b64_value(char ch) {
    if (ch >= 'A' && ch <= 'Z') return ch - 'A';
    if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
    if (ch >= '0' && ch <= '9') return ch - '0' + 52;
    if (ch == '+') return 62;
    if (ch == '/') return 63;
    return -1;
}

// ---------------------------------------------------------------------------
// JPEG：libjpeg 的默认错误处理会直接 exit()，这在一个服务进程里是不可接受的。
// 必须换成 longjmp 版本，把致命错误变成"返回失败"。
// ---------------------------------------------------------------------------
struct JpegErrorManager {
    struct jpeg_error_mgr pub;
    std::jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
    int warning_count;
};

void jpeg_error_exit_cb(j_common_ptr cinfo) {
    auto* manager = reinterpret_cast<JpegErrorManager*>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, manager->message);
    std::longjmp(manager->jump, 1);
}

void jpeg_emit_message_cb(j_common_ptr cinfo, int msg_level) {
    // 覆盖默认实现：它会把警告直接 fprintf 到 stderr，绕过我们的日志系统
    // （没有时间戳、没有节流、还会和别的线程的输出交叉）。
    auto* manager = reinterpret_cast<JpegErrorManager*>(cinfo->err);
    if (msg_level < 0) return;  // 跟踪信息，忽略
    ++manager->warning_count;
}

bool probe_jpeg(const std::string& bytes, int& width, int& height,
                std::string& error) {
    struct jpeg_decompress_struct cinfo{};
    JpegErrorManager jerr{};
    jerr.warning_count = 0;

    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit_cb;
    jerr.pub.emit_message = jpeg_emit_message_cb;

    if (setjmp(jerr.jump) != 0) {
        jpeg_destroy_decompress(&cinfo);
        error = std::string("不是有效的 JPEG: ") + jerr.message;
        return false;
    }

    jpeg_create_decompress(&cinfo);
    // 用内存源而不是 FILE*：我们已经把字节读进来了，不需要临时文件
    jpeg_mem_src(&cinfo, reinterpret_cast<const unsigned char*>(bytes.data()),
                 static_cast<unsigned long>(bytes.size()));

    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        error = "JPEG 文件头无效";
        return false;
    }
    width = static_cast<int>(cinfo.image_width);
    height = static_cast<int>(cinfo.image_height);
    if (width <= 0 || height <= 0) {
        jpeg_destroy_decompress(&cinfo);
        error = "JPEG 尺寸无效";
        return false;
    }

    // 真正走一遍解码。只有一行的缓冲区，所以内存占用与图片大小无关。
    // 注意：容忍"数据提前结束"这类**警告**（warning_count 会 +1 但不判失败）——
    // 与 Pillow 对 JPEG 的宽松行为一致，理由见头文件的说明。
    jpeg_start_decompress(&cinfo);
    const std::size_t row_bytes =
        static_cast<std::size_t>(cinfo.output_width) * cinfo.output_components;
    std::vector<unsigned char> row(row_bytes > 0 ? row_bytes : 1);
    while (cinfo.output_scanline < cinfo.output_height) {
        unsigned char* row_pointer = row.data();
        jpeg_read_scanlines(&cinfo, &row_pointer, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return true;
}

// ---------------------------------------------------------------------------
// PNG：用简化 API 完整解码。
// ⚠️ 实测：buffer 传 NULL 想"只校验不存储"是不行的 —— 会返回
// "png_image_finish_read: invalid argument"。所以必须给一块真实缓冲，
// 好在这正好也是校验 CRC 与 inflate 流所必需的。
// ---------------------------------------------------------------------------
bool probe_png(const std::string& bytes, int& width, int& height,
               std::string& error) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_memory(&image, bytes.data(), bytes.size())) {
        error = std::string("不是有效的 PNG: ") + (image.message[0] ? image.message : "头部无效");
        png_image_free(&image);
        return false;
    }
    width = static_cast<int>(image.width);
    height = static_cast<int>(image.height);

    const std::size_t needed = PNG_IMAGE_SIZE(image);
    if (needed > kMaxDecodeBytes || needed == 0) {
        // 超限退化为"只校验头部 + 读尺寸"。这种情况实际上不会发生
        // （截图是 1080p JPEG），留个注释是为了以后有人加了大图上传时能看懂。
        png_image_free(&image);
        error.clear();
        return width > 0 && height > 0;
    }

    std::vector<png_byte> buffer(needed);
    const int ok = png_image_finish_read(&image, nullptr, buffer.data(), 0, nullptr);
    if (!ok) {
        error = std::string("PNG 数据损坏: ") + image.message;
        png_image_free(&image);
        return false;
    }
    png_image_free(&image);
    return true;
}

// ---------------------------------------------------------------------------
// BMP：手工解析头部。
// 比 Pillow 严的一条：校验"声明的文件大小"与"实际字节数"是否相符 ——
// Pillow 连 60 字节的残缺 BMP 都放行，那种数据存进去只会变成打不开的图。
// ---------------------------------------------------------------------------
std::uint32_t read_u32_le(const std::string& data, std::size_t offset) {
    if (offset + 4 > data.size()) return 0;
    return static_cast<std::uint32_t>(static_cast<unsigned char>(data[offset])) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(data[offset + 1])) << 8) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(data[offset + 2])) << 16) |
           (static_cast<std::uint32_t>(static_cast<unsigned char>(data[offset + 3])) << 24);
}

std::int32_t read_i32_le(const std::string& data, std::size_t offset) {
    return static_cast<std::int32_t>(read_u32_le(data, offset));
}

bool probe_bmp(const std::string& bytes, int& width, int& height,
               std::string& error) {
    if (bytes.size() < 26 || bytes[0] != 'B' || bytes[1] != 'M') {
        error = "BMP 文件签名无效";
        return false;
    }
    const auto declared_size = read_u32_le(bytes, 2);
    const auto bitmap_width = read_i32_le(bytes, 18);
    const auto bitmap_height = read_i32_le(bytes, 22);

    if (bitmap_width <= 0 || bitmap_height == 0) {
        error = "BMP 尺寸无效";
        return false;
    }
    // 高度为负表示自上而下的位图，这是合法的
    height = bitmap_height < 0 ? -bitmap_height : bitmap_height;
    width = bitmap_width;

    if (declared_size > bytes.size()) {
        error = "BMP 数据不完整（头部声明 " + std::to_string(declared_size) +
                " 字节，实际只有 " + std::to_string(bytes.size()) + " 字节）";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// WEBP：先取特征拿到尺寸，再**完整解码**一遍做校验。
// 只调 WebPGetFeatures 是不够的 —— 实测截断到 30 字节仍然返回 64x48（它只解析容器头）。
// ---------------------------------------------------------------------------
bool probe_webp(const std::string& bytes, int& width, int& height,
                std::string& error) {
    WebPBitstreamFeatures features{};
    const VP8StatusCode status = WebPGetFeatures(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size(), &features);
    if (status != VP8_STATUS_OK) {
        error = "不是有效的 WebP（WebPGetFeatures 返回 " + std::to_string(status) + "）";
        return false;
    }
    width = features.width;
    height = features.height;

    const std::size_t needed = static_cast<std::size_t>(width) *
                               static_cast<std::size_t>(height) * 3u;
    if (needed == 0 || needed > kMaxDecodeBytes) {
        return width > 0 && height > 0;
    }
    std::vector<std::uint8_t> buffer(needed);
    if (WebPDecodeRGBInto(reinterpret_cast<const std::uint8_t*>(bytes.data()),
                          bytes.size(), buffer.data(), buffer.size(), width * 3) == nullptr) {
        error = "WebP 数据损坏（解码失败）";
        return false;
    }
    return true;
}

}  // namespace

// ===========================================================================
bool base64_decode_strict(const std::string& input, std::string& out,
                          std::string& error) {
    out.clear();
    if (input.empty()) return true;  // Python: b64decode("") 合法，得到空字节

    // 1) 字符集：Python 的 validate=True 连换行和空格都不接受
    for (char ch : input) {
        if (b64_value(ch) < 0 && ch != '=') {
            error = "Only base64 data is allowed";
            return false;
        }
    }
    // 2) 填充只能出现在末尾
    if (input.front() == '=') {
        error = "Leading padding not allowed";
        return false;
    }
    std::size_t padding = 0;
    while (padding < input.size() && input[input.size() - 1 - padding] == '=') ++padding;
    if (padding > 2) {
        error = "Excess padding not allowed";
        return false;
    }
    const std::size_t data_len = input.size() - padding;
    for (std::size_t i = 0; i < data_len; ++i) {
        if (input[i] == '=') {
            error = "Leading padding not allowed";
            return false;
        }
    }
    // 3) 长度必须是 4 的倍数
    if (input.size() % 4 != 0) {
        error = "Incorrect padding";
        return false;
    }

    // 4) 解码
    out.reserve((data_len / 4) * 3 + 3);
    std::size_t i = 0;
    for (; i + 4 <= data_len; i += 4) {
        const int a = b64_value(input[i]);
        const int b = b64_value(input[i + 1]);
        const int c = b64_value(input[i + 2]);
        const int d = b64_value(input[i + 3]);
        const std::uint32_t triple = (static_cast<std::uint32_t>(a) << 18) |
                                     (static_cast<std::uint32_t>(b) << 12) |
                                     (static_cast<std::uint32_t>(c) << 6) |
                                     static_cast<std::uint32_t>(d);
        out.push_back(static_cast<char>((triple >> 16) & 0xFF));
        out.push_back(static_cast<char>((triple >> 8) & 0xFF));
        out.push_back(static_cast<char>(triple & 0xFF));
    }
    if (i < input.size()) {
        // 最后一组：含 padding，输出字节数 = 3 - padding
        int values[4] = {0, 0, 0, 0};
        const std::size_t remaining = input.size() - i;
        for (std::size_t k = 0; k < remaining && k < 4; ++k) {
            const char ch = input[i + k];
            values[k] = (ch == '=') ? 0 : b64_value(ch);
        }
        const std::uint32_t triple = (static_cast<std::uint32_t>(values[0]) << 18) |
                                     (static_cast<std::uint32_t>(values[1]) << 12) |
                                     (static_cast<std::uint32_t>(values[2]) << 6) |
                                     static_cast<std::uint32_t>(values[3]);
        const std::size_t count = (remaining == 4) ? (3 - padding) : (remaining > 0 ? remaining - 1 : 0);
        if (count >= 1) out.push_back(static_cast<char>((triple >> 16) & 0xFF));
        if (count >= 2) out.push_back(static_cast<char>((triple >> 8) & 0xFF));
        if (count >= 3) out.push_back(static_cast<char>(triple & 0xFF));
    }
    return true;
}

bool probe_image(const std::string& bytes, int& width, int& height,
                 std::string& mime_type, std::string& error) {
    width = 0;
    height = 0;
    mime_type.clear();
    error.clear();

    if (bytes.size() >= 2 && static_cast<unsigned char>(bytes[0]) == 0xFF &&
        static_cast<unsigned char>(bytes[1]) == 0xD8) {
        if (!probe_jpeg(bytes, width, height, error)) return false;
        mime_type = "image/jpeg";
        return true;
    }
    if (bytes.size() >= 8 &&
        static_cast<unsigned char>(bytes[0]) == 0x89 && bytes[1] == 'P' &&
        bytes[2] == 'N' && bytes[3] == 'G') {
        if (!probe_png(bytes, width, height, error)) return false;
        mime_type = "image/png";
        return true;
    }
    if (bytes.size() >= 12 && bytes.compare(0, 4, "RIFF") == 0 &&
        bytes.compare(8, 4, "WEBP") == 0) {
        if (!probe_webp(bytes, width, height, error)) return false;
        mime_type = "image/webp";
        return true;
    }
    if (bytes.size() >= 2 && bytes[0] == 'B' && bytes[1] == 'M') {
        if (!probe_bmp(bytes, width, height, error)) return false;
        mime_type = "image/bmp";
        return true;
    }

    error = "不是有效的图片文件（无法识别的格式）";
    return false;
}

bool decode_and_validate_image(const std::string& image_base64,
                               ImageProbeResult& out, std::string& error) {
    out = ImageProbeResult{};
    error.clear();

    // 兼容前端可能带上 data URL 前缀的情况。
    // 注意 Python 用的是 `strip().startswith("data:")` 判断、却对**原串**做 split，
    // 这里保持一致（虽然看着别扭）。
    std::string payload = image_base64;
    if (payload.find(',') != std::string::npos) {
        std::string trimmed = payload;
        const auto begin = trimmed.find_first_not_of(" \t\r\n");
        if (begin != std::string::npos &&
            trimmed.compare(begin, 5, "data:") == 0) {
            payload = payload.substr(payload.find(',') + 1);
        }
    }

    std::string decode_error;
    if (!base64_decode_strict(payload, out.bytes, decode_error)) {
        error = "图片 base64 解码失败: " + decode_error;
        return false;
    }
    if (out.bytes.empty()) {
        error = "图片内容为空";
        return false;
    }
    if (static_cast<long long>(out.bytes.size()) > kMaxImageBytes) {
        error = "图片过大（" + std::to_string(out.bytes.size()) + " 字节），上限为 " +
                std::to_string(kMaxImageBytes) + " 字节";
        return false;
    }
    return probe_image(out.bytes, out.width, out.height, out.mime_type, error);
}

std::string base64_encode(const std::string& raw) {
    static const char* kTable =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((raw.size() + 2) / 3 * 4);
    std::size_t i = 0;
    while (i + 3 <= raw.size()) {
        const auto a = static_cast<unsigned char>(raw[i]);
        const auto b = static_cast<unsigned char>(raw[i + 1]);
        const auto c = static_cast<unsigned char>(raw[i + 2]);
        out.push_back(kTable[a >> 2]);
        out.push_back(kTable[((a & 0x03) << 4) | (b >> 4)]);
        out.push_back(kTable[((b & 0x0F) << 2) | (c >> 6)]);
        out.push_back(kTable[c & 0x3F]);
        i += 3;
    }
    const std::size_t rest = raw.size() - i;
    if (rest == 1) {
        const auto a = static_cast<unsigned char>(raw[i]);
        out.push_back(kTable[a >> 2]);
        out.push_back(kTable[(a & 0x03) << 4]);
        out.push_back('=');
        out.push_back('=');
    } else if (rest == 2) {
        const auto a = static_cast<unsigned char>(raw[i]);
        const auto b = static_cast<unsigned char>(raw[i + 1]);
        out.push_back(kTable[a >> 2]);
        out.push_back(kTable[((a & 0x03) << 4) | (b >> 4)]);
        out.push_back(kTable[(b & 0x0F) << 2]);
        out.push_back('=');
    }
    return out;
}

}  // namespace app::services
