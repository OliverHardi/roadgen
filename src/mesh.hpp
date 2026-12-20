#pragma once
// Building the 3D view's coloured triangle meshes (packed Vtx: x, y, z
// relative to the mesh origin, then an RGBA colour).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cstddef>

#include "surface.hpp"

namespace rg {

inline uint32_t col(int r, int g, int b, int a = 255) {
    return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
}

// a to b by t, per channel (a's alpha).
inline uint32_t mixCol(uint32_t a, uint32_t b, double t) {
    auto ch = [&](int sh) {
        const double x = (double)((a >> sh) & 255), y = (double)((b >> sh) & 255);
        return (uint32_t)std::lround(x + (y - x) * t) << sh;
    };
    return ch(0) | ch(8) | ch(16) | (a & 0xff000000u);
}

// c scaled by f (lighter > 1, darker < 1).
inline uint32_t shade(uint32_t c, double f) {
    auto ch = [&](int sh) {
        const double x = (double)((c >> sh) & 255) * f;
        return (uint32_t)std::lround(x < 0 ? 0 : x > 255 ? 255 : x) << sh;
    };
    return ch(0) | ch(8) | ch(16) | (c & 0xff000000u);
}

struct Builder {
    std::vector<uint8_t>& out;  // packed Vtx
    double ox, oy;
    size_t bridgeVerts = 0;  // of these, bridges' (abutments)
    std::vector<uint8_t>* lamps = nullptr;  // junctions: their signals' lit lenses (LampVtx, signals.hpp)
    // Collision: solid boxes standing on the line a..b (its bottom's centre
    // line, world coordinates), w across and h up; a == b: w x w (posts).
    // Only what something driving could hit (barriers, rails, walls, posts,
    // poles), as plain boxes; set when the full detail is built.
    struct Solid { P3 a, b; float w, h; };
    std::vector<Solid>* solids = nullptr;
    void solid(const P3& a, const P3& b, double w, double h) {
        if (solids) solids->push_back({a, b, (float)w, (float)h});
    }
    void vert(const P3& p, uint32_t c) {
        const float v[3] = {(float)(p.x - ox), (float)(p.y - oy), (float)p.z};
        const size_t n = out.size();
        out.resize(n + 16);
        std::memcpy(out.data() + n, v, 12);
        std::memcpy(out.data() + n + 12, &c, 4);
    }
    void tri(const P3& a, const P3& b, const P3& c, uint32_t k) { vert(a, k); vert(b, k); vert(c, k); }
    void quad(const P3& a, const P3& b, const P3& c, const P3& d, uint32_t k) { tri(a, b, c, k); tri(a, c, d, k); }
    // ... with a colour per corner.
    void quad4(const P3& a, const P3& b, const P3& c, const P3& d, uint32_t ka, uint32_t kb, uint32_t kc, uint32_t kd) {
        vert(a, ka), vert(b, kb), vert(c, kc), vert(a, ka), vert(c, kc), vert(d, kd);
    }
};

}  // namespace rg
