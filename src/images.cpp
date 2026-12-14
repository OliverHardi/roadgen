#include "images.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb_image.h"
#define TINYEXR_IMPLEMENTATION
#include "tinyexr.h"

namespace rg {

bool loadImage(const std::string& path, Image& out) {
    out = Image{};
    const std::string ext = path.size() > 4 ? path.substr(path.size() - 4) : "";
    if (ext == ".exr" || ext == ".EXR") {
        float* rgba = nullptr;
        const char* err = nullptr;
        if (LoadEXR(&rgba, &out.w, &out.h, path.c_str(), &err) != TINYEXR_SUCCESS) {
            std::fprintf(stderr, "image %s: %s\n", path.c_str(), err ? err : "can't read");
            if (err) FreeEXRErrorMessage(err);
            return false;
        }
        out.channels = 4;
        out.px.assign(rgba, rgba + (size_t)out.w * out.h * 4);
        std::free(rgba);
        return true;
    }
    int n = 0;
    if (stbi_is_16_bit(path.c_str())) {
        stbi_us* d = stbi_load_16(path.c_str(), &out.w, &out.h, &n, 0);
        if (!d) return std::fprintf(stderr, "image %s: %s\n", path.c_str(), stbi_failure_reason()), false;
        out.px.resize((size_t)out.w * out.h * n);
        for (size_t i = 0; i < out.px.size(); ++i) out.px[i] = d[i] / 65535.0f;
        stbi_image_free(d);
    } else {
        stbi_uc* d = stbi_load(path.c_str(), &out.w, &out.h, &n, 0);
        if (!d) return std::fprintf(stderr, "image %s: %s\n", path.c_str(), stbi_failure_reason()), false;
        out.px.resize((size_t)out.w * out.h * n);
        for (size_t i = 0; i < out.px.size(); ++i) out.px[i] = d[i] / 255.0f;
        stbi_image_free(d);
    }
    out.channels = n;
    return true;
}

uint32_t mipLevels(uint32_t n) {
    uint32_t l = 1;
    while (n > 1) n >>= 1, ++l;
    return l;
}

void uploadMipmapped(Gpu& gpu, SDL_GPUTexture* tex, uint32_t w, uint32_t h, uint32_t layer, const Image& img, MapKind kind) {
    // To RGBA floats at w x h (bilinear, wrapping: the maps tile).
    std::vector<float> m((size_t)w * h * 4);
    auto src = [&](int x, int y, int c) {
        x = ((x % img.w) + img.w) % img.w, y = ((y % img.h) + img.h) % img.h;
        const int k = std::min(c, img.channels - 1);
        if (c == 3 && img.channels < 4) return 1.0f;
        if (img.channels < 3 && c < 3) return img.px[((size_t)y * img.w + x) * img.channels];
        return img.px[((size_t)y * img.w + x) * img.channels + k];
    };
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const double sx = (x + 0.5) * img.w / w - 0.5, sy = (y + 0.5) * img.h / h - 0.5;
            const int ix = (int)std::floor(sx), iy = (int)std::floor(sy);
            const float fx = (float)(sx - ix), fy = (float)(sy - iy);
            for (int c = 0; c < 4; ++c)
                m[((size_t)y * w + x) * 4 + c] = (src(ix, iy, c) * (1 - fx) + src(ix + 1, iy, c) * fx) * (1 - fy) +
                                                (src(ix, iy + 1, c) * (1 - fx) + src(ix + 1, iy + 1, c) * fx) * fy;
        }
    auto renormal = [](float* p) {
        float v[3] = {p[0] * 2 - 1, p[1] * 2 - 1, p[2] * 2 - 1};
        const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (int k = 0; k < 3; ++k) p[k] = l > 1e-6f ? (v[k] / l) * 0.5f + 0.5f : (k == 2 ? 1.0f : 0.5f);
    };
    if (kind == MapKind::Normal)
        for (size_t i = 0; i < m.size(); i += 4) renormal(&m[i]);
    std::vector<uint8_t> bytes;
    for (uint32_t level = 0;; ++level) {
        bytes.resize(m.size());
        for (size_t i = 0; i < m.size(); ++i) bytes[i] = (uint8_t)std::lround(std::clamp(m[i], 0.0f, 1.0f) * 255.0f);
        gpu.uploadTexture(tex, bytes.data(), w, h, 4, layer, 0, 0, level);
        if (w == 1 && h == 1) break;
        const uint32_t nw = std::max(1u, w / 2), nh = std::max(1u, h / 2);
        std::vector<float> d((size_t)nw * nh * 4);
        for (uint32_t y = 0; y < nh; ++y)
            for (uint32_t x = 0; x < nw; ++x)
                for (int c = 0; c < 4; ++c) {
                    float s = 0;
                    for (int k = 0; k < 4; ++k)
                        s += m[((size_t)std::min(h - 1, 2 * y + (k >> 1)) * w + std::min(w - 1, 2 * x + (k & 1))) * 4 + c];
                    d[((size_t)y * nw + x) * 4 + c] = s / 4;
                }
        if (kind == MapKind::Normal)
            for (size_t i = 0; i < d.size(); i += 4) renormal(&d[i]);
        m.swap(d);
        w = nw, h = nh;
    }
}

}  // namespace rg
