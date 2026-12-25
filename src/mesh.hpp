#pragma once
// Building the 3D view's coloured triangle meshes (packed Vtx: x, y, z
// relative to the mesh origin, an RGBA colour, then its material: kVtxBytes).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cstddef>

#include "surface.hpp"

namespace rg {

// A vertex's bytes: position (3 floats), colour (RGBA8), material (matOf).
inline constexpr size_t kVtxBytes = 20;

// A surface's material (road.frag, its textures as detail over the colour):
// how much asphalt and how much gravel, 0..1 each (none: as it's coloured).
inline uint32_t matOf(double asphalt, double gravel) {
    auto q = [](double v) { return (uint32_t)std::lround((v < 0 ? 0 : v > 1 ? 1 : v) * 255.0); };
    return q(asphalt) | q(gravel) << 8;
}
inline const uint32_t kMatAsphalt = matOf(1, 0), kMatGravel = matOf(0, 1), kMatPaint = matOf(0.6, 0);  // (paint: its asphalt's grain through it)
// Concrete: its type in the third byte (the last 0: not a blend band; road.frag maps it along the face's main axis):
// board-formed (poured walls: abutments, portals, wing walls, piers), flat (precast and smooth-formed: barriers,
// girders, tunnel linings), brushed (what's walked on: walkways, islands, kerb and wall tops).
inline const uint32_t kMatBoard = 85u << 16, kMatConcreteFlat = 170u << 16, kMatBrushed = 255u << 16;
// ... a corner of a blend band between two surfaces (road.frag: a ragged
// edge across it, not a straight fade): how far across (0: the one side, 1
// the other), the band flagged (its last byte).
inline uint32_t bandMat(uint32_t m, double t) {
    return (m & 0xffffu) | (uint32_t)std::lround((t < 0 ? 0 : t > 1 ? 1 : t) * 255.0) << 16 | 0xff000000u;
}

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
    uint32_t mat = 0;  // the material what's emitted has (matOf): set round a surface, back to 0 after
    void vert(const P3& p, uint32_t c) { vert(p, c, mat); }
    void vert(const P3& p, uint32_t c, uint32_t m) {
        const float v[3] = {(float)(p.x - ox), (float)(p.y - oy), (float)p.z};
        const size_t n = out.size();
        out.resize(n + kVtxBytes);
        std::memcpy(out.data() + n, v, 12);
        std::memcpy(out.data() + n + 12, &c, 4);
        std::memcpy(out.data() + n + 16, &m, 4);
    }
    void tri(const P3& a, const P3& b, const P3& c, uint32_t k) { vert(a, k); vert(b, k); vert(c, k); }
    void quad(const P3& a, const P3& b, const P3& c, const P3& d, uint32_t k) { tri(a, b, c, k); tri(a, c, d, k); }
    // ... with a colour per corner.
    void quad4(const P3& a, const P3& b, const P3& c, const P3& d, uint32_t ka, uint32_t kb, uint32_t kc, uint32_t kd) {
        vert(a, ka), vert(b, kb), vert(c, kc), vert(a, ka), vert(c, kc), vert(d, kd);
    }
    // ... and a material per corner.
    void quad4(const P3& a, const P3& b, const P3& c, const P3& d, uint32_t ka, uint32_t kb, uint32_t kc, uint32_t kd, uint32_t ma, uint32_t mb,
               uint32_t mc, uint32_t md) {
        vert(a, ka, ma), vert(b, kb, mb), vert(c, kc, mc), vert(a, ka, ma), vert(c, kc, mc), vert(d, kd, md);
    }
    // The quad a, b, c, d (a d its one side, b c the other) with a blend band
    // across its a d side, `w` of the way to b c: from the neighbour's colour
    // and material there (kn, mn) to its own (k, m); the rest its own.
    void bandedQuad(const P3& a, const P3& b, const P3& c, const P3& d, double w, uint32_t kn, uint32_t mn, uint32_t k, uint32_t m) {
        auto lerp3 = [](const P3& p, const P3& q, double t) { return P3{p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t, p.z + (q.z - p.z) * t}; };
        const P3 e = lerp3(a, b, w), f = lerp3(d, c, w);
        const uint32_t m0 = bandMat(mn, 0), m1 = bandMat(m, 1);
        quad4(a, e, f, d, kn, k, k, kn, m0, m1, m1, m0);
        quad4(e, b, c, f, k, k, k, k, m, m, m, m);
    }
    // ... with a band on either side or both (wa: a d's, wb: b c's; 0 none).
    void bandedQuad2(const P3& a, const P3& b, const P3& c, const P3& d, double wa, uint32_t ka, uint32_t ma, double wb, uint32_t kb, uint32_t mb,
                     uint32_t k, uint32_t m) {
        auto lerp3 = [](const P3& p, const P3& q, double t) { return P3{p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t, p.z + (q.z - p.z) * t}; };
        if (wb <= 0) return wa > 0 ? bandedQuad(a, b, c, d, wa, ka, ma, k, m) : quad4(a, b, c, d, k, k, k, k, m, m, m, m);
        if (wa <= 0) return bandedQuad(c, d, a, b, wb, kb, mb, k, m);
        const P3 e = lerp3(a, b, 1.0 - wb), f = lerp3(d, c, 1.0 - wb);
        bandedQuad(a, e, f, d, wa / (1.0 - wb), ka, ma, k, m);
        bandedQuad(c, f, e, b, 1.0, kb, mb, k, m);
    }
};

// A Builder's material for what's emitted in a scope (then what it was).
struct MatScope {
    Builder& b;
    uint32_t old;
    MatScope(Builder& b_, uint32_t m) : b(b_), old(b_.mat) { b.mat = m; }
    ~MatScope() { b.mat = old; }
    MatScope(const MatScope&) = delete;
    MatScope& operator=(const MatScope&) = delete;
};

}  // namespace rg
