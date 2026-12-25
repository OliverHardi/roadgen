#include "view3d.hpp"
#include "interior.hpp"
#include "ground.hpp"

#include "images.hpp"
#include <filesystem>
#include <cctype>
#include <cstring>
#include "gores.hpp"
#include "surface.hpp"
#include "mesh.hpp"
#include "bridges.hpp"
#include "signs.hpp"
#include "props.hpp"

#include <algorithm>
#include <map>
#include <tuple>
#include <atomic>
#include <thread>
#include <functional>
#include <chrono>
#include <optional>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <array>
#include <string_view>

namespace rg {
namespace {

constexpr int kGrid = 32;              // height samples per node side (cells)
constexpr int kBorder = 2;             // samples of border round each tile: the morph target's normals at a node's
                                       // edge difference the coarser level's samples, two of ours apart
constexpr int kTileRes = kGrid + 1 + 2 * kBorder;  // heights per tile side: grid points plus the border
constexpr int kWaterMesh = kGrid / 2;  // the water's mesh cells per node side (every other height sample)
constexpr int kLayers = 2048;          // tile slots in the height array
constexpr double kLeafSize = 64.0;     // level-0 node size (m): 2 m grid spacing
constexpr int kTopLevel = 11;          // 131 km root nodes, range 524 km
constexpr double kMorphStart = 0.7;    // fraction of a level's range where morphing begins


struct FrameU {
    float viewProj[16];
    float cam[4];   // 0, 0, camera z, water level
    float detail[4];  // camera xy mod kDetailPeriod, -, -
    float canopy[4];  // the canopy shell: rises from, full by (m), height (m; 0: none), least woods cover
};
struct NodeU {
    float node[4];   // origin - camera (x, y), size, layer
    float morph[4];  // morph start, end, grid offset x, y
    float grid[4];   // mesh cells per node side, its tile has a grass mask (level 0), -, -
};
constexpr int kMaxPortals = 16;
struct FragU {
    float sun[4];
    float fogColor[4];
    float params[4];  // fog density, water level, wireframe, portal count
    float portals[3 * kMaxPortals][4];  // per portal: (face centre - camera xy, crown - camera z, half width), (dir xy, rise, wall), (grade, bank, -, -)
    float ground[4];                    // terrain only: ground textures on (0 / 1), repeat near the camera (m), growing from (m), normal strength
    float groundMore[4];                // the grass texture's mean colour (rgb), the repeat's growth rate
    float wind[4];                      // terrain only: the grass's wind: direction (xy), strength, time x speed
    float windMore[4];                  // ... the ground's bend by it, out to (m)
    float grassMul[4];                  // terrain only: the grass's overall colour multiplier (rgb)
    float camMod[4];                    // camera xy mod 4096 (the ground textures' frame), -, -
    float canopyCol[4];                 // terrain only: the canopy's colour (rgb), -
    float canopyMore[4];                // ... crown size (m), crown contrast, -, -
    float surf[7][4];                   // asphalt, gravel, rock, forest floor, concrete (board, flat, brushed): colour maps' means (rgb), repeat (m; divides 4096; 0: off)
    float surfMore[4];                  // the camera's height (the concrete's frame on walls), -, -, -
};
struct ObjU { float offset[4]; };


SDL_GPUGraphicsPipeline* pipeline(Gpu& gpu, const char* vs, const char* fs, uint32_t stride,
                                  std::initializer_list<SDL_GPUVertexAttribute> attrs, SDL_GPUTextureFormat colorFormat,
                                  SDL_GPUSampleCount samples, bool wire = false, bool blend = false, bool alphaToCoverage = false,
                                  bool offscreen = false, uint32_t instStride = 0) {  // (offscreen: one target, no depth; instStride: a second buffer, a step an instance)
    SDL_GPUShader* v = gpu.shader(vs);
    SDL_GPUShader* f = gpu.shader(fs);
    if (!v || !f) return nullptr;
    SDL_GPUVertexBufferDescription vbs[2] = {};
    vbs[0].pitch = stride;
    vbs[0].input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
    vbs[1].slot = 1, vbs[1].pitch = instStride, vbs[1].input_rate = SDL_GPU_VERTEXINPUTRATE_INSTANCE;
    const SDL_GPUVertexBufferDescription& vb = vbs[0];
    (void)vb;
    std::vector<SDL_GPUVertexAttribute> at(attrs);
    SDL_GPUColorTargetDescription ct{};
    ct.format = colorFormat;
    if (blend) {  // see-through (alpha), and no depth writes: what's under it still shows
        ct.blend_state.enable_blend = true;
        ct.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
        ct.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        ct.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
        ct.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        ct.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        ct.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
    }
    SDL_GPUGraphicsPipelineCreateInfo ci{};
    ci.vertex_shader = v;
    ci.fragment_shader = f;
    ci.vertex_input_state.vertex_buffer_descriptions = vbs;
    ci.vertex_input_state.num_vertex_buffers = instStride ? 2 : 1;
    ci.vertex_input_state.vertex_attributes = at.data();
    ci.vertex_input_state.num_vertex_attributes = (uint32_t)at.size();
    ci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    ci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    ci.rasterizer_state.fill_mode = wire ? SDL_GPU_FILLMODE_LINE : SDL_GPU_FILLMODE_FILL;
    ci.multisample_state.sample_count = samples;
    ci.multisample_state.enable_alpha_to_coverage = alphaToCoverage && samples != SDL_GPU_SAMPLECOUNT_1;
    ci.depth_stencil_state.enable_depth_test = !offscreen;
    ci.depth_stencil_state.enable_depth_write = !blend && !offscreen;
    ci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;  // reversed-Z
    // Opaque: the first pass (colour and distance); see-through ones after it (colour only).
    SDL_GPUColorTargetDescription cts[2] = {ct, {}};
    cts[1].format = kSceneDistFormat;
    ci.target_info.color_target_descriptions = cts;
    ci.target_info.num_color_targets = blend || offscreen ? 1 : 2;
    ci.target_info.has_depth_stencil_target = !offscreen;
    ci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    SDL_GPUGraphicsPipeline* p = SDL_CreateGPUGraphicsPipeline(gpu.device(), &ci);
    if (!p) std::fprintf(stderr, "3D pipeline %s: %s\n", vs, SDL_GetError());
    SDL_ReleaseGPUShader(gpu.device(), v);
    SDL_ReleaseGPUShader(gpu.device(), f);
    return p;
}

// Box (camera-relative) against the frustum planes (a, b, c, d: inside when >= 0).
// Into the shadow maps: depth only (shadows.hpp).
SDL_GPUGraphicsPipeline* depthPipeline(Gpu& gpu, const char* vs, const char* fs, uint32_t stride,
                                       std::initializer_list<SDL_GPUVertexAttribute> attrs, uint32_t instStride = 0) {
    SDL_GPUShader* v = gpu.shader(vs);
    SDL_GPUShader* f = gpu.shader(fs);
    if (!v || !f) return nullptr;
    SDL_GPUVertexBufferDescription vbs[2] = {};
    vbs[0].pitch = stride;
    vbs[0].input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
    vbs[1].slot = 1, vbs[1].pitch = instStride, vbs[1].input_rate = SDL_GPU_VERTEXINPUTRATE_INSTANCE;
    const SDL_GPUVertexBufferDescription& vb = vbs[0];
    (void)vb;
    std::vector<SDL_GPUVertexAttribute> at(attrs);
    SDL_GPUGraphicsPipelineCreateInfo ci{};
    ci.vertex_shader = v;
    ci.fragment_shader = f;
    ci.vertex_input_state.vertex_buffer_descriptions = vbs;
    ci.vertex_input_state.num_vertex_buffers = instStride ? 2 : 1;
    ci.vertex_input_state.vertex_attributes = at.data();
    ci.vertex_input_state.num_vertex_attributes = (uint32_t)at.size();
    Shadows::depthOnly(ci);
    SDL_GPUGraphicsPipeline* p = SDL_CreateGPUGraphicsPipeline(gpu.device(), &ci);
    if (!p) std::fprintf(stderr, "shadow pipeline %s: %s\n", vs, SDL_GetError());
    SDL_ReleaseGPUShader(gpu.device(), v);
    SDL_ReleaseGPUShader(gpu.device(), f);
    return p;
}

bool boxVisible(const double planes[5][4], double x0, double y0, double z0, double x1, double y1, double z1) {
    // (The Earth's curvature: the shaders lower everything by d^2 / 2R; the box's height range takes that in.)
    {
        const double kc = gCurveK;
        const double nx = x0 > 0 ? x0 : x1 < 0 ? -x1 : 0.0, ny = y0 > 0 ? y0 : y1 < 0 ? -y1 : 0.0;
        const double fx = std::max(std::abs(x0), std::abs(x1)), fy = std::max(std::abs(y0), std::abs(y1));
        z0 -= (fx * fx + fy * fy) * kc, z1 -= (nx * nx + ny * ny) * kc;
    }
    for (int k = 0; k < 5; ++k) {
        const double* p = planes[k];
        const double x = p[0] >= 0 ? x1 : x0, y = p[1] >= 0 ? y1 : y0, z = p[2] >= 0 ? z1 : z0;
        if (p[0] * x + p[1] * y + p[2] * z + p[3] < 0) return false;
    }
    return true;
}
double boxDist2(double x0, double y0, double z0, double x1, double y1, double z1) {  // from the origin (the camera)
    auto d = [](double a, double b) { return a > 0 ? a : b < 0 ? -b : 0.0; };
    const double dx = d(x0, x1), dy = d(y0, y1), dz = d(z0, z1);
    return dx * dx + dy * dy + dz * dz;
}

// --- road meshes ---------------------------------------------------------




// Paint: each run a band of its width, flat on the surface, a little above it.
void paintLines(const std::vector<PaintLine>& lines, Builder& B, uint32_t white, uint32_t yellow) {
    const MatScope ms(B, kMatPaint);
    for (const PaintLine& pl : lines)
        for (const std::vector<P3>& run : pl.runs)
            for (size_t k = 0; k + 1 < run.size(); ++k) {
                // Sideways at each end: across the run there (averaged at a joint).
                auto across = [&](size_t q) {
                    const P3 &a = run[q > 0 ? q - 1 : q], &b = run[q + 1 < run.size() ? q + 1 : q];
                    const V2 d = normalize(V2{b.x - a.x, b.y - a.y});
                    return V2{-d.y, d.x} * (0.5 * pl.width);
                };
                const V2 n0 = across(k), n1 = across(k + 1);
                const P3 &p = run[k], &q = run[k + 1];
                // (Left of the run's direction first: counter-clockwise from above.)
                B.quad({p.x - n0.x, p.y - n0.y, p.z + 0.03}, {q.x - n1.x, q.y - n1.y, q.z + 0.03}, {q.x + n1.x, q.y + n1.y, q.z + 0.03},
                       {p.x + n0.x, p.y + n0.y, p.z + 0.03}, pl.yellow ? yellow : white);
            }
}

// --- Metal guardrail (W-beam): steel posts every 2 m with blockouts, the
// rail on the traffic side of them, its W profile's two ridges facing the
// traffic. Ends may turn down into the ground over 4 m (a buried terminal).
struct RailPt {
    P3 p;    // the post line, at the ground
    V2 face; // unit, toward the traffic
};

void boxAt(Builder& B, const P3& c, V2 u, V2 v, double hu, double hv, double z0, double z1, uint32_t k) {
    P3 q[8];
    for (int i = 0; i < 8; ++i) {
        const double su = (i & 1) ? hu : -hu, sv = (i & 2) ? hv : -hv;
        q[i] = {c.x + u.x * su + v.x * sv, c.y + u.y * su + v.y * sv, (i & 4) ? z1 : z0};
    }
    B.quad(q[0], q[1], q[3], q[2], k), B.quad(q[4], q[5], q[7], q[6], k);
    B.quad(q[0], q[1], q[5], q[4], k), B.quad(q[2], q[3], q[7], q[6], k);
    B.quad(q[0], q[2], q[6], q[4], k), B.quad(q[1], q[3], q[7], q[5], k);
}

// lod 1 (far): the rail as one flat band, no posts.
void buildGuardrail(Builder& B, const std::vector<RailPt>& pts, bool downStart, bool downEnd, int lod = 0) {
    if (pts.size() < 2) return;
    const uint32_t steel = col(168, 172, 175), post = col(118, 122, 126), block = col(96, 98, 100);
    // The W profile: (out from the post line toward the traffic, height).
    struct PP { double t, h; };
    static const PP prof[] = {{0.20, 0.76}, {0.24, 0.745}, {0.28, 0.70}, {0.28, 0.665}, {0.245, 0.61},
                              {0.28, 0.555}, {0.28, 0.52}, {0.24, 0.475}, {0.20, 0.46}};
    constexpr int kP = sizeof(prof) / sizeof(prof[0]);
    std::vector<double> len(pts.size(), 0.0);
    for (size_t i = 1; i < pts.size(); ++i) len[i] = len[i - 1] + std::hypot(pts[i].p.x - pts[i - 1].p.x, pts[i].p.y - pts[i - 1].p.y);
    const double L = len.back();
    if (L < 1.0) return;
    constexpr double kTurn = 4.0;
    auto sink = [&](double s) {  // how far the rail is lowered (m)
        double f = 0;
        if (downStart) f = std::max(f, 1.0 - s / kTurn);
        if (downEnd) f = std::max(f, 1.0 - (L - s) / kTurn);
        return 0.72 * std::clamp(f, 0.0, 1.0);
    };
    auto P = [&](size_t i, int j) {
        const RailPt& q = pts[i];
        return P3{q.p.x + q.face.x * prof[j].t, q.p.y + q.face.y * prof[j].t, q.p.z + prof[j].h - sink(len[i])};
    };
    if (lod >= 1) {
        for (size_t i = 0; i + 1 < pts.size(); ++i) B.quad(P(i, 0), P(i, kP - 1), P(i + 1, kP - 1), P(i + 1, 0), steel);
        return;
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i)
        for (int j = 0; j + 1 < kP; ++j) B.quad(P(i, j), P(i, j + 1), P(i + 1, j + 1), P(i + 1, j), steel);
    // (Solid: posts to rail, 0.3 m deep, lowered with the turned-down ends.)
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const double h = 0.76 - std::max(sink(len[i]), sink(len[i + 1]));
        if (h < 0.2) continue;
        const RailPt &a = pts[i], &b = pts[i + 1];
        B.solid({a.p.x + a.face.x * 0.14, a.p.y + a.face.y * 0.14, a.p.z}, {b.p.x + b.face.x * 0.14, b.p.y + b.face.y * 0.14, b.p.z}, 0.3, h);
    }
    // Posts every 2 m (not in the turned-down ends), each with its blockout.
    const int n = std::max(1, (int)std::round(L / 2.0));
    size_t i = 0;
    for (int k = 0; k <= n; ++k) {
        const double s = L * k / n;
        if (sink(s) > 0.2) continue;
        while (i + 2 < pts.size() && len[i + 1] < s) ++i;
        const double f = std::clamp((s - len[i]) / std::max(1e-9, len[i + 1] - len[i]), 0.0, 1.0);
        const RailPt &a = pts[i], &b = pts[i + 1];
        const P3 c{a.p.x + (b.p.x - a.p.x) * f, a.p.y + (b.p.y - a.p.y) * f, a.p.z + (b.p.z - a.p.z) * f};
        V2 face{a.face.x + (b.face.x - a.face.x) * f, a.face.y + (b.face.y - a.face.y) * f};
        face = face * (1.0 / std::max(1e-9, std::hypot(face.x, face.y)));
        const V2 along{-face.y, face.x};
        boxAt(B, c, face, along, 0.05, 0.075, c.z - 0.5, c.z + 0.72, post);
        boxAt(B, {c.x + face.x * 0.125, c.y + face.y * 0.125, 0}, face, along, 0.075, 0.07, c.z + 0.48, c.z + 0.70, block);
    }
}

// A float as a half float (no subnormals: they're flushed to zero).
uint16_t toHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    const int e = (int)((x >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return sign;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    const uint32_t m = (x & 0x7fffffu) + 0x1000u;  // (rounded)
    return (uint16_t)(sign + ((uint32_t)e << 10) + (m >> 13));
}

// lod: 0 full; 1 (past ~500 m) rails as a band without posts, tunnels
// without ribs, lights or fans; 2 (past ~2 km) no rails, lines, verges or
// tunnel tube (the shell by the mouths stays), a dirt track as one band. The
// stations are the same at every detail, so pieces at different details meet.
void buildRoadRange(const Road& r, const Terrain& T, Builder& B, double s0, double s1, const std::vector<GoreSpan>& gores, int lod) {
    uint32_t asphalt = r.roadClass == kCountry ? col(78, 78, 80) : col(58, 60, 64), shoulder = col(112, 112, 108);
    const uint32_t white = col(235, 235, 235), yellow = col(230, 190, 50), concrete = col(176, 176, 170),
                   gravel = col(128, 120, 104);
    if (std::getenv("RG_DEBUG_ROADCOL")) {  // a colour per road: lanes dark, shoulders light
        const uint64_t h = hashCombine((uint64_t)r.key.tier * 977 + (uint64_t)r.key.ax, hashCombine((uint64_t)r.key.ay * 131 + (uint64_t)r.key.bx, (uint64_t)r.key.by)) * 0x9E3779B97F4A7C15ull;
        const int R = 40 + (int)(h % 160), G = 40 + (int)((h >> 8) % 160), Bl = 40 + (int)((h >> 16) % 160);
        asphalt = col(R / 2, G / 2, Bl / 2);
        shoulder = col(R, G, Bl);
    }
    const RoadSurface Sf = roadSurface(r, s0, s1, gores);
    const std::vector<double>& ss = Sf.ss;
    const std::vector<Sta>& S = Sf.st;
    const size_t m = ss.size();
    auto at = [&](size_t k, double l, double dz) { return Sf.at(k, l, dz); };
    auto atS = [&](double s, double l, double dz) -> P3 {
        const Sta q = staAt(r, s);
        const V2 p = q.p + q.n * l;
        return {p.x, p.y, q.z - q.bank * l + dz};
    };
    auto edgeL = [&](size_t k) { return Sf.edge[1][k]; };
    auto edgeR = [&](size_t k) { return Sf.edge[0][k]; };
    auto nearest = [&](double s) {
        size_t k = 0;
        while (k + 1 < m && std::abs(ss[k + 1] - s) < std::abs(ss[k] - s)) ++k;
        return k;
    };

    // Dirt (country roads far from the main roads): the pavement drawn as
    // bands across it instead of lane strips, each blending from its paved
    // colour (lane or shoulder) to the track's (verge, rut, grass between
    // the ruts) with how much dirt there is at each station.
    bool anyDirt = false;
    for (size_t k = 0; k < m && !anyDirt; ++k) anyDirt = r.dirtAt(ss[k]) > 0.001f;
    if (anyDirt) {
        const uint32_t dGrass = col(104, 118, 64), dRut = col(112, 92, 66), dTrack = col(142, 126, 96), dVerge = col(118, 120, 78);
        constexpr int kB = 10;
        auto lats = [&](size_t k, double* out) {
            const double eR = edgeR(k), eL = edgeL(k), tR = -r.xs.travelEdge(0, ss[k]), tL = r.xs.travelEdge(1, ss[k]);
            const double v[kB] = {eR, tR, -1.55, -0.95, -0.35, 0.35, 0.95, 1.55, tL, eL};
            for (int i = 0; i < kB; ++i) out[i] = std::clamp(v[i], eR, eL);
            std::sort(out, out + kB);
        };
        // (Alpha: 255 less the grass in it, which road.frag draws with the
        // ground's grass texture: between the ruts, and some on the verges.)
        auto bandCol = [&](size_t k, double lo, double hi) {
            const double mid = 0.5 * (lo + hi), a = std::abs(mid), d = r.dirtAt(ss[k]);
            const bool lane = mid > -r.xs.travelEdge(0, ss[k]) && mid < r.xs.travelEdge(1, ss[k]);
            const uint32_t paved = lane ? asphalt : shoulder, dirt = a < 0.35 ? dGrass : a < 0.95 ? dRut : a < 1.55 ? dTrack : dVerge;
            const double g = d * (a < 0.35 ? 1.0 : a < 1.55 ? 0.0 : 0.6);
            long al = std::lround(255.0 * (1.0 - g));
            if (al > 252) al = 255;  // (253, 254: a tunnel's lamps and insides, road.frag)
            return (mixCol(paved, dirt, d) & 0x00ffffffu) | ((uint32_t)al << 24);
        };
        double l0[kB], l1[kB];
        if (lod >= 2) {  // (one band: the track's colour, blending from the pavement's)
            auto c = [&](size_t k) { return (mixCol(asphalt, dTrack, r.dirtAt(ss[k])) & 0x00ffffffu) | 0xff000000u; };
            auto mt = [&](size_t k) { const double d = r.dirtAt(ss[k]); return matOf(1.0 - d, d); };
            for (size_t k = 0; k + 1 < m; ++k)
                B.quad4(at(k, edgeR(k), 0), at(k + 1, edgeR(k + 1), 0), at(k + 1, edgeL(k + 1), 0), at(k, edgeL(k), 0), c(k), c(k + 1), c(k + 1), c(k),
                        mt(k), mt(k + 1), mt(k + 1), mt(k));
        }
        for (size_t k = 0; k + 1 < m && lod < 2; ++k) {
            lats(k, l0);
            lats(k + 1, l1);
            for (int i = 0; i + 1 < kB; ++i) {
                if (l0[i + 1] - l0[i] < 1e-4 && l1[i + 1] - l1[i] < 1e-4) continue;
                const uint32_t c0 = bandCol(k, l0[i], l0[i + 1]), c1 = bandCol(k + 1, l1[i], l1[i + 1]);
                // (its material: paved to the track's gravel with the dirt, as its colour)
                const double d0 = r.dirtAt(ss[k]), d1 = r.dirtAt(ss[k + 1]);
                const uint32_t m0 = matOf(1.0 - d0, d0), m1 = matOf(1.0 - d1, d1);
                B.quad4(at(k, l0[i], 0), at(k + 1, l1[i], 0), at(k + 1, l1[i + 1], 0), at(k, l0[i + 1], 0), c0, c1, c1, c0, m0, m1, m1, m0);
            }
        }
    }
    // Surfaces; a grass median isn't drawn (the ground shows through, with
    // its own grass) except in a tunnel (no ground there: a concrete floor,
    // from kTunnelFloorAhead m before the portal on, over where the terrain
    // shader opens the ground in front of it), a paved one carries a
    // concrete barrier.
    // (Not over a divided road's twin bridge decks: the gap between them.)
    std::vector<uint8_t> gapSeg(m, 0);
    if (r.xs.divided())
        for (const BridgeRun& b : bridgeRuns(r)) {
            if (!twinDecks(r, b)) continue;
            for (size_t k = 0; k + 1 < m; ++k) {
                const double sm = 0.5 * (ss[k] + ss[k + 1]);
                if (sm > b.sA && sm < b.sB) gapSeg[k] = 1;
            }
        }
    // (Neighbouring strips of one colour, one edge's on the other's at both
    // ends of a segment, drawn as one quad: the surface is flat across.)
    // Distance from each station to the nearest tunnel, its portal faces
    // where the portals have them (the last ground sample each end).
    std::vector<std::pair<double, double>> tubes;
    for (size_t i = 0; i < r.kind.size(); ++i) {
        if (r.kind[i] != kTunnel) continue;
        size_t j = i;
        while (j + 1 < r.kind.size() && r.kind[j + 1] == kTunnel) ++j;
        tubes.push_back({(double)(i > 0 ? i - 1 : 0) * r.step, (double)std::min(j + 1, r.kind.size() - 1) * r.step});
        i = j;
    }
    std::vector<double> toTunnel(m, 1e30);
    for (size_t k = 0; k < m; ++k)
        for (auto [t0, t1] : tubes) toTunnel[k] = std::min(toTunnel[k], ss[k] < t0 ? t0 - ss[k] : ss[k] > t1 ? ss[k] - t1 : 0.0);
    const size_t deckV0 = B.out.size();  // (from here to the lines: tagged in a tunnel, below)
    {
        std::vector<const RoadSurface::Strip*> qs;
        for (const RoadSurface::Strip& q : Sf.strips) {
            if (anyDirt && (q.paint == Paint::Asphalt || q.paint == Paint::Shoulder)) continue;  // (drawn above)
            qs.push_back(&q);
        }
        auto colOf = [&](const RoadSurface::Strip& q) {
            return q.paint == Paint::Asphalt ? asphalt : q.paint == Paint::GrassMedian ? concrete : shoulder;
        };
        auto same = [](const P3& a, const P3& b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
        std::vector<uint8_t> used(qs.size());
        for (size_t k = 0; k + 1 < m; ++k) {
            std::fill(used.begin(), used.end(), 0);
            const bool tunnel = std::min(toTunnel[k], toTunnel[k + 1]) < kTunnelFloorAhead;
            auto drawn = [&](size_t i) {
                const RoadSurface::Strip& q = *qs[i];
                if (q.paint == Paint::GrassMedian && !tunnel) return false;
                return q.on[k] && !(gapSeg[k] && q.paint == Paint::PavedMedian);
            };
            for (size_t i = 0; i < qs.size(); ++i) {
                if (used[i] || !drawn(i)) continue;
                used[i] = 1;
                const uint32_t c = colOf(*qs[i]);
                P3 a0 = qs[i]->a[k], a1 = qs[i]->a[k + 1], b0 = qs[i]->b[k], b1 = qs[i]->b[k + 1];
                for (bool grew = true; grew;) {  // (either way across)
                    grew = false;
                    for (size_t j = 0; j < qs.size(); ++j) {
                        if (used[j] || !drawn(j) || colOf(*qs[j]) != c) continue;
                        const RoadSurface::Strip& o = *qs[j];
                        if (same(o.a[k], b0) && same(o.a[k + 1], b1)) b0 = o.b[k], b1 = o.b[k + 1], used[j] = 1, grew = true;
                        else if (same(o.b[k], a0) && same(o.b[k + 1], a1)) a0 = o.a[k], a1 = o.a[k + 1], used[j] = 1, grew = true;
                    }
                }
                if (qs[i]->paint == Paint::GrassMedian) {  // (the tunnel's median floor: concrete)
                    const MatScope ms(B, kMatBrushed);
                    B.quad(a0, b0, b1, a1, c);
                } else if (c == asphalt) {
                    const MatScope ms(B, kMatAsphalt);
                    B.quad(a0, b0, b1, a1, c);
                } else {
                    // A shoulder: a blend band (0.4 m in) on a side against the lanes' asphalt (a ragged edge, road.frag).
                    auto lanesBy = [&](const P3& p0, const P3& p1) {
                        for (size_t j = 0; j < qs.size(); ++j) {
                            if (!drawn(j) || colOf(*qs[j]) != asphalt) continue;
                            const RoadSurface::Strip& o = *qs[j];
                            if ((same(o.a[k], p0) && same(o.a[k + 1], p1)) || (same(o.b[k], p0) && same(o.b[k + 1], p1))) return true;
                        }
                        return false;
                    };
                    // ... and (on the ground) one 0.3 m in from the paved edge, from the roadside gravel.
                    auto atEdge = [&](const P3& p0, const P3& p1) {  // (open: no paved strip beside, on the ground, not into a gore)
                        if (S[k].kind != kGround || S[k + 1].kind != kGround) return false;
                        for (size_t j = 0; j < qs.size(); ++j) {
                            if (!drawn(j) || qs[j] == qs[i]) continue;
                            const RoadSurface::Strip& o = *qs[j];
                            if ((same(o.a[k], p0) && same(o.a[k + 1], p1)) || (same(o.b[k], p0) && same(o.b[k + 1], p1))) return false;
                        }
                        for (int e = 0; e < 2; ++e) {
                            if (!Sf.gored[e == 0 ? 1 : 0][k]) continue;
                            const P3 q0 = at(k, e == 0 ? edgeL(k) : edgeR(k), 0);
                            if (std::abs(q0.x - p0.x) + std::abs(q0.y - p0.y) < 0.05) return false;
                        }
                        return true;
                    };
                    const double wd = 0.5 * (std::hypot(b0.x - a0.x, b0.y - a0.y) + std::hypot(b1.x - a1.x, b1.y - a1.y));
                    auto side = [&](const P3& p0, const P3& p1, uint32_t& kn, uint32_t& mn) {  // (the band's width there, of the strip's; 0 none)
                        if (wd <= 1e-3) return 0.0;
                        if (lanesBy(p0, p1)) return kn = asphalt, mn = kMatAsphalt, std::min(0.4 / wd, 0.45);
                        if (atEdge(p0, p1)) return kn = gravel, mn = kMatGravel, std::min(0.3 / wd, 0.3);
                        return 0.0;
                    };
                    uint32_t ka = 0, kb = 0, ma = 0, mb = 0;
                    const double wa = side(a0, a1, ka, ma), wb = side(b0, b1, kb, mb);
                    B.bandedQuad2(a0, b0, b1, a1, wa, ka, ma, wb, kb, mb, c, kMatAsphalt);
                }
                if (qs[i]->paint == Paint::GrassMedian)  // (the tunnel's median floor: its steps up to the shoulders)
                    for (const auto& [p0, p1] : {std::pair{a0, a1}, std::pair{b0, b1}})
                        B.quad(p0, p1, {p1.x, p1.y, p1.z + 0.15}, {p0.x, p0.y, p0.z + 0.15}, c);
            }
        }
    }
    for (size_t k = 0; k + 1 < m; ++k) {
        if (!Sf.barrier[k] || gapSeg[k]) continue;
        const MatScope ms(B, kMatConcreteFlat);  // (precast)
        B.quad(at(k, -0.3, 0), at(k, -0.25, 0.85), at(k + 1, -0.25, 0.85), at(k + 1, -0.3, 0), concrete);
        B.quad(at(k, 0.3, 0), at(k, 0.25, 0.85), at(k + 1, 0.25, 0.85), at(k + 1, 0.3, 0), concrete);
        B.quad(at(k, -0.25, 0.85), at(k, 0.25, 0.85), at(k + 1, 0.25, 0.85), at(k + 1, -0.25, 0.85), concrete);
        B.solid(at(k, 0, 0), at(k + 1, 0, 0), 0.6, 0.85);
    }
    if (lod < 2) paintLines(Sf.lines, B, white, yellow);
    // The deck, its barrier and lines in a tunnel: alpha 254 (road.frag: lit by its lamps, the sky's
    // light fading out past the mouth). Each quad's station: walked to from the last one's.
    if (!tubes.empty()) {
        size_t k = 0;
        for (size_t v = deckV0; v + 6 * kVtxBytes <= B.out.size(); v += 6 * kVtxBytes) {
            float p[3];
            std::memcpy(p, B.out.data() + v, 12);
            const double x = p[0] + B.ox, y = p[1] + B.oy;
            auto d2 = [&](size_t q) { const P3 c = at(q, 0, 0); return (c.x - x) * (c.x - x) + (c.y - y) * (c.y - y); };
            if (d2(k) > 900.0) {  // (a new run: from the start)
                size_t best = 0;
                for (size_t q = 1; q < m; ++q) if (d2(q) < d2(best)) best = q;
                k = best;
            }
            while (k + 1 < m && d2(k + 1) < d2(k)) ++k;
            while (k > 0 && d2(k - 1) < d2(k)) --k;
            if (toTunnel[k] > 0.0) continue;
            for (size_t i = 0; i < 6; ++i) {
                uint8_t& a = B.out[v + kVtxBytes * i + 15];
                if (a == 255) a = 254;
            }
        }
    }

    // Tunnels: the tube over segments touching a tunnel sample (so it starts
    // at the portal's face). Its cross-section is swept along the road: a
    // country road's is a rounded bore (short walls, a semicircular vault),
    // a highway's tall walls with walkways and a low vault. Inside: support
    // ribs, lights, (long highway tunnels) jet fans; near the mouths, where
    // the tube may stand out of the slope, an outer shell.
    {
        const bool country = r.roadClass == kCountry && !r.isRamp;
        const TunnelShape tsh = tunnelShape(country ? kCountry : kHighway);
        // (Inside: alpha 254, its lamps 253: road.frag lights them so. The shell and stone are outside.)
        const uint32_t tile = col(206, 204, 192, 254), wallC = col(160, 158, 150, 254), vaultC = col(92, 92, 94, 254), walk = col(150, 150, 146, 254),
                       ribC = col(132, 130, 124, 254), lamp = col(255, 236, 170, 253), fan = col(70, 72, 76, 254), stone = col(150, 140, 122),
                       shellC = col(140, 136, 128);
        // The section at a station: points from the right wall's foot, up,
        // over the vault and down to the left wall's foot; (lateral, height
        // over the road, colour of the face from it to the next).
        struct SP { double l, dz; uint32_t c; };
        auto section = [&](double eL, double eR) {
            std::vector<SP> v;
            const double L = eL + tsh.side, R = eR - tsh.side, mid = 0.5 * (L + R), w = 0.5 * (L - R);
            const double kerb = country ? 0.15 : 0.25;
            const uint32_t wallCol = country ? wallC : tile;  // (a highway's walls tiled; one plane each, no bands)
            v.push_back({eR, 0.0, walk});
            v.push_back({eR, kerb, walk});
            v.push_back({R, kerb, wallCol});
            const int nArc = country ? 16 : 12;
            for (int i = 0; i <= nArc; ++i) {
                const double th = M_PI * (1.0 - (double)i / nArc);  // right (pi) to left (0)
                v.push_back({mid + w * std::cos(th), tsh.wall + tsh.riseFor(w) * std::sin(th), i < nArc ? vaultC : wallCol});
            }
            v.push_back({L, kerb, walk});
            v.push_back({eL, kerb, walk});
            v.push_back({eL, 0.0, walk});
            // walls (not the vault) keep their own colour going up
            for (size_t i = 0; i + 1 < v.size(); ++i)
                if (std::abs(v[i].l - v[i + 1].l) < 1e-6 && v[i + 1].dz <= tsh.wall + 1e-6 && v[i].dz >= kerb - 1e-6 && v[i].c == vaultC) v[i].c = wallCol;
            return v;
        };
        // Inward offset of each section point (toward the tube's inside).
        auto inset = [&](const std::vector<SP>& v, double d) {
            std::vector<SP> o = v;
            for (size_t i = 0; i < v.size(); ++i) {
                const SP &a = v[i > 0 ? i - 1 : i], &b = v[i + 1 < v.size() ? i + 1 : i];
                double dl = b.l - a.l, dz = b.dz - a.dz;
                const double n = std::max(1e-9, std::hypot(dl, dz));
                o[i].l += dz / n * d;
                o[i].dz += -dl / n * d;
            }
            return o;
        };
        // (From the last ground sample before a tunnel on: the tube starts at the portal's face.)
        auto tunnelSeg = [&](size_t k) {
            const double sm = 0.5 * (ss[k] + ss[k + 1]) / r.step;
            const size_t i = std::min(r.kind.size() - 1, (size_t)std::max(0.0, std::floor(sm))), j = std::min(r.kind.size() - 1, i + 1);
            return r.kind[i] == kTunnel || r.kind[j] == kTunnel;
        };
        std::vector<std::vector<SP>> secs(m);
        for (size_t k = 0; k < m; ++k)
            if ((k + 1 < m && tunnelSeg(k)) || (k > 0 && tunnelSeg(k - 1))) secs[k] = section(edgeL(k), edgeR(k));
        // Distance from each station to the nearest mouth (for the shell).
        std::vector<double> toMouth(m, 1e9);
        for (size_t k = 0; k + 1 < m; ++k)
            if ((S[k].kind == kTunnel) != (S[k + 1].kind == kTunnel))
                for (size_t q = 0; q < m; ++q) toMouth[q] = std::min(toMouth[q], std::abs(ss[q] - ss[k]));
        for (size_t k = 0; k + 1 < m; ++k) {
            if (!tunnelSeg(k)) continue;
            const std::vector<SP>&a = secs[k], &b = secs[k + 1];
            for (size_t i = 0; i + 1 < a.size() && lod < 2; ++i) {  // (concrete but the tiles, lamps and fans)
                const MatScope ms(B, a[i].c == tile || a[i].c == lamp || a[i].c == fan ? 0u : a[i].c == walk ? kMatBrushed : kMatConcreteFlat);
                B.quad(at(k, a[i].l, a[i].dz), at(k + 1, b[i].l, b[i].dz), at(k + 1, b[i + 1].l, b[i + 1].dz), at(k, a[i + 1].l, a[i + 1].dz), a[i].c);
            }
            // (Solid: the walkways' kerbs, the walls up to the crown, half a metre thick.)
            {
                const size_t iR = 2, iL = a.size() - 3;
                const double crown = tsh.wall + tsh.riseFor(0.5 * (a[iL].l - a[iR].l));
                B.solid(at(k, 0.5 * (a[0].l + a[iR].l), 0), at(k + 1, 0.5 * (b[0].l + b[iR].l), 0), std::abs(a[iR].l - a[0].l), a[1].dz);
                B.solid(at(k, 0.5 * (a.back().l + a[iL].l), 0), at(k + 1, 0.5 * (b.back().l + b[iL].l), 0), std::abs(a.back().l - a[iL].l), a[1].dz);
                B.solid(at(k, a[iR].l - 0.25, 0), at(k + 1, b[iR].l - 0.25, 0), 0.5, crown);
                B.solid(at(k, a[iL].l + 0.25, 0), at(k + 1, b[iL].l + 0.25, 0), 0.5, crown);
                // The vault's top, wall to wall: the ground over it has holes for the tube
                // (physics.cpp), so a slab from the crown up to where the cover puts the
                // ground (earthworks.cpp coverTunnels: 0.7 m of shell, then 1 m at the
                // portal to 4 m 60 m in), for a car on the hill above, and a roof inside.
                const double cover = 0.7 + 1.0 + 3.0 * smoothstep(0.0, 60.0, 0.5 * (toMouth[k] + toMouth[k + 1]));
                const double mid = 0.5 * (a[iL].l + a[iR].l), midB = 0.5 * (b[iL].l + b[iR].l);
                B.solid(at(k, mid, crown), at(k + 1, midB, crown), std::abs(a[iL].l - a[iR].l) + 1.0, cover);
            }
            if (toMouth[k] < 45.0) {  // the shell: walls and vault 0.7 m out, from the ground up
                const MatScope ms(B, country ? 0u : kMatBoard);
                const std::vector<SP> oa = inset(a, -0.7), ob = inset(b, -0.7);
                for (size_t i = 2; i + 3 < a.size(); ++i)  // (skip the walkways)
                    B.quad(at(k, oa[i].l, oa[i].dz), at(k + 1, ob[i].l, ob[i].dz), at(k + 1, ob[i + 1].l, ob[i + 1].dz), at(k, oa[i + 1].l, oa[i + 1].dz),
                           country ? stone : shellC);
                for (size_t i : {(size_t)2, a.size() - 3}) {  // down into the ground beside the walls
                    const double lo = -3.0;
                    B.quad(at(k, oa[i].l, oa[i].dz), at(k + 1, ob[i].l, ob[i].dz), at(k + 1, ob[i].l, lo), at(k, oa[i].l, lo), country ? stone : shellC);
                }
            }
        }
        // Support ribs: a band of the section stood 0.3 m in, 0.7 m long.
        auto sectionAt = [&](double s, size_t& k) {
            k = nearest(s);
            return section(edgeL(k), edgeR(k));
        };
        auto P3at = [&](double s, const SP& p) { return atS(s, p.l, p.dz); };
        const double ribEvery = country ? 18.0 : 15.0, ribLen = 0.7, ribIn = country ? 0.25 : 0.3;
        for (double s = std::ceil(s0 / ribEvery) * ribEvery; s + ribLen <= s1 && lod == 0; s += ribEvery) {
            size_t k;
            const std::vector<SP> v = sectionAt(s, k);
            if (k + 1 >= m || S[k].kind != kTunnel || toMouth[k] < 8.0) continue;
            const std::vector<SP> in = inset(v, ribIn);
            for (size_t i = 2; i + 3 < v.size(); ++i) {
                B.quad(P3at(s, in[i]), P3at(s + ribLen, in[i]), P3at(s + ribLen, in[i + 1]), P3at(s, in[i + 1]), ribC);   // face
                B.quad(P3at(s, v[i]), P3at(s, in[i]), P3at(s, in[i + 1]), P3at(s, v[i + 1]), ribC);                         // ends
                B.quad(P3at(s + ribLen, v[i]), P3at(s + ribLen, in[i]), P3at(s + ribLen, in[i + 1]), P3at(s + ribLen, v[i + 1]), ribC);
            }
        }
        // Lights: along the crown (country), two rows at the vault's springing (highway).
        for (double s = std::ceil(s0 / 8.0) * 8.0; s + 3.0 <= s1 && lod == 0; s += 8.0) {
            size_t k;
            const std::vector<SP> v = sectionAt(s, k);
            if (k + 1 >= m || S[k].kind != kTunnel || std::fmod(s, ribEvery) < ribLen + 0.5) continue;
            const std::vector<SP> in = inset(v, 0.06);
            const size_t base = 3, nArc = country ? 16 : 12;
            std::vector<size_t> at_ = country ? std::vector<size_t>{base + nArc / 2} : std::vector<size_t>{base + 2, base + nArc - 3};
            if (country && std::fmod(s, 16.0) > 1.0) continue;
            for (size_t i : at_) B.quad(P3at(s, in[i]), P3at(s + (country ? 1.2 : 3.0), in[i]), P3at(s + (country ? 1.2 : 3.0), in[i + 1]), P3at(s, in[i + 1]), lamp);
        }
        // Jet fans in long highway tunnels: pairs under the vault every 150 m.
        if (!country && lod == 0)
            for (double s = std::ceil(s0 / 150.0) * 150.0; s + 4.0 <= s1; s += 150.0) {
                size_t k;
                const std::vector<SP> v = sectionAt(s, k);
                if (k + 1 >= m || S[k].kind != kTunnel || toMouth[k] < 100.0) continue;
                const double L = edgeL(k) + tsh.side, R = edgeR(k) - tsh.side, mid = 0.5 * (L + R), w = 0.5 * (L - R);
                for (double u : {-0.35 * w, 0.35 * w}) {
                    const double top = tsh.ceiling(u, w) - 0.3, bot = top - 1.1, l0 = mid + u - 0.55, l1 = mid + u + 0.55;
                    const P3 c[8] = {atS(s, l0, bot), atS(s, l1, bot), atS(s, l1, top), atS(s, l0, top),
                                     atS(s + 4.0, l0, bot), atS(s + 4.0, l1, bot), atS(s + 4.0, l1, top), atS(s + 4.0, l0, top)};
                    B.quad(c[0], c[1], c[5], c[4], fan); B.quad(c[3], c[2], c[6], c[7], fan);
                    B.quad(c[0], c[3], c[7], c[4], fan); B.quad(c[1], c[2], c[6], c[5], fan);
                    B.quad(c[0], c[1], c[2], c[3], col(40, 40, 42)); B.quad(c[4], c[5], c[6], c[7], col(40, 40, 42));
                }
            }
    }

    // Bridges: deck edges, underside, parapets, piers (segments touching a bridge sample).
    auto bridgeSeg = [&](size_t k) { return S[k].kind == kBridge || S[k + 1].kind == kBridge; };

    // Gravel verges sloping from the paved edges down into the ground (on
    // ground only; not where a gore takes over the edge).
    // (Its first half a blend band from the paved edge's colour, a ragged edge: road.frag.)
    auto pavedAt = [&](size_t k, const P3& p) {  // (the strip with an edge there: its colour; else the shoulder's)
        for (const RoadSurface::Strip& q : Sf.strips) {
            if (k >= q.on.size() || !q.on[k] || q.paint == Paint::GrassMedian) continue;
            for (const P3& o : {q.a[k], q.b[k]})
                if (std::abs(o.x - p.x) + std::abs(o.y - p.y) < 0.05) return q.paint == Paint::Asphalt ? asphalt : shoulder;
        }
        return shoulder;
    };
    for (size_t k = 0; k + 1 < m && lod < 2; ++k) {
        if (bridgeSeg(k) || S[k].kind == kTunnel || S[k + 1].kind == kTunnel) continue;
        for (int e = 0; e < 2; ++e) {
            if (Sf.gored[e == 0 ? 1 : 0][k]) continue;
            const double sg = e == 0 ? 1.0 : -1.0;
            auto E = [&](size_t q) { return e == 0 ? edgeL(q) : edgeR(q); };
            const P3 top0 = at(k, E(k), 0), top1 = at(k + 1, E(k + 1), 0);
            const bool dirt = r.dirtAt(ss[k]) > 0.5f;  // (a dirt track's verge: already its gravel)
            B.bandedQuad(top0, at(k, E(k) + sg * kVergeWidth, -kVergeDrop), at(k + 1, E(k + 1) + sg * kVergeWidth, -kVergeDrop), top1, 0.5,
                         dirt ? gravel : pavedAt(k, top0), dirt ? kMatGravel : kMatAsphalt, gravel, kMatGravel);
        }
    }

    // Guardrails on paved country roads: on the outside of a curve where
    // the ground beside falls away, and either side above a big drop (the
    // natural ground out past the verge against the pavement's edge); on
    // ground only (bridges have parapets), not along a gore.
    if (r.roadClass == kCountry && !r.isRamp && m >= 3 && lod < 2) {
        std::vector<double> kappa(m, 0.0);  // curvature (+: turning left)
        for (size_t k = 1; k + 1 < m; ++k) {
            const V2 a = S[k].p - S[k - 1].p, b = S[k + 1].p - S[k].p;
            const double la = std::hypot(a.x, a.y), lb = std::hypot(b.x, b.y);
            if (la > 1e-6 && lb > 1e-6) kappa[k] = (a.x * b.y - a.y * b.x) / (la * lb) / (0.5 * (la + lb));
        }
        for (int e = 0; e < 2; ++e) {
            const double sg = e == 0 ? 1.0 : -1.0;  // (left edge: +n)
            auto E = [&](size_t q) { return e == 0 ? edgeL(q) : edgeR(q); };
            std::vector<uint8_t> need(m, 0);
            for (size_t k = 0; k < m; ++k) {
                if (S[k].kind != kGround || r.dirtAt(ss[k]) > 0.5f) continue;
                if ((k + 1 < m && Sf.gored[e == 0 ? 1 : 0][k]) || (k > 0 && Sf.gored[e == 0 ? 1 : 0][k - 1])) continue;
                const P3 edge = at(k, E(k), 0);
                auto drop = [&](double out) {
                    const V2 q = S[k].p + S[k].n * (E(k) + sg * out);
                    return edge.z - T.height(q.x, q.y);
                };
                const double d1 = drop(kVergeWidth + 3.0), d2 = drop(kVergeWidth + 10.0);
                const bool outside = kappa[k] * sg < 0.0 && std::abs(kappa[k]) > 1.0 / 300.0;
                need[k] = d1 > 3.5 || d2 > 8.0 || (outside && (d1 > 1.8 || d2 > 4.0));
            }
            // Runs: gaps under 15 m closed, runs under 15 m dropped, then a station more each end.
            auto runs = [&](uint8_t v, auto&& fn) {
                for (size_t k = 0; k < m;) {
                    if (need[k] != v) { ++k; continue; }
                    size_t j = k;
                    while (j + 1 < m && need[j + 1] == v) ++j;
                    fn(k, j);
                    k = j + 1;
                }
            };
            runs(0, [&](size_t a, size_t b) {
                if (a > 0 && b + 1 < m && ss[b + 1] - ss[a - 1] < 15.0)
                    for (size_t q = a; q <= b; ++q) need[q] = S[q].kind == kGround ? 1 : 0;
            });
            runs(1, [&](size_t a, size_t b) {
                if (ss[b] - ss[a] < 15.0)
                    for (size_t q = a; q <= b; ++q) need[q] = 0;
            });
            runs(1, [&](size_t a, size_t b) {
                const size_t a2 = a > 0 && S[a - 1].kind == kGround ? a - 1 : a, b2 = b + 1 < m && S[b + 1].kind == kGround ? b + 1 : b;
                std::vector<RailPt> pts;
                for (size_t q = a2; q <= b2; ++q) {
                    const double l = E(q) + sg * 0.35;
                    const P3 p = at(q, l, -kVergeDrop * 0.35 / kVergeWidth);
                    pts.push_back({p, S[q].n * -sg});
                }
                // (Against a bridge's parapet: no turned-down end there.)
                const bool bridgeA = a2 > 0 && S[a2 - 1].kind == kBridge, bridgeB = b2 + 1 < m && S[b2 + 1].kind == kBridge;
                buildGuardrail(B, pts, !bridgeA, !bridgeB, lod);
            });
        }
    }
    // (Bridge structures: buildBridges.)
}

// Bridge abutments: a wall under each deck end, and wing walls along both
// edges back from it for as far as the stamp walls the ground in (it drops
// to the natural ground right outside them). Fill: a wall from below ground
// to a 0.9 m parapet; cut: a thick wall up to the natural ground.
void buildAbutments(const Road& r, const Terrain& T, Builder& B, double s0, double s1, const Stamp& st) {
    if (st.pts.size() < 2) return;
    const uint32_t concrete = col(176, 176, 170), concreteDark = col(150, 150, 145);
    const MatScope ms(B, kMatBoard);  // (walls, wings and portals: poured, board-formed; the stone ones take its grain too)
    size_t i0, i1;
    drawRange(r, i0, i1);
    auto wallAt = [&](double s) {
        const double f = s / r.step - (double)i0;
        if (f < 0 || f > (double)st.pts.size() - 1) return 0.0;
        const size_t a = std::min(st.pts.size() - 2, (size_t)f);
        return lerp((double)st.pts[a].wall, (double)st.pts[a + 1].wall, f - a);
    };
    auto edge = [&](double s, int side) {  // signed paved edge
        const double o = r.xs.pavedEdge(side, s);
        return side == 1 ? o : -o;
    };
    auto P = [&](const Sta& q, double l, double z) {
        const V2 p = q.p + q.n * l;
        return P3{p.x, p.y, z};
    };
    for (size_t k = 0; k < st.pts.size(); ++k) {
        const StampPt& ap = st.pts[k];
        if (!ap.abut) continue;
        const double sA = (double)(i0 + k) * r.step;
        if (sA < s0 - 0.01 || sA > s1 + 0.01) continue;
        for (int toward : {1, -1}) {
            if (!(ap.abut & (toward > 0 ? 1 : 2))) continue;
            // Stations: the abutment face, then back along the wing walls.
            // (tallied as a bridge's when this end is done, unless it's a tunnel's: road)
            struct Tally {
                Builder& B;
                size_t v0;
                bool tunnel;
                ~Tally() { if (!tunnel) B.bridgeVerts += (B.out.size() - v0) / kVtxBytes; }
            };
            const long knT = (long)(i0 + k) + toward;
            const Tally tally{B, B.out.size(), knT >= 0 && knT < (long)r.kind.size() && r.kind[knT] == kTunnel};
            std::vector<double> ss{sA + 0.3 * toward};
            for (double u = 0; u < 30.0; u += 1.0) {
                const double s = sA - toward * u;
                if (s < s0 - 0.01 || s > s1 + 0.01) break;
                const double w = wallAt(s);
                ss.push_back(s);
                if (w <= 0.002) break;
            }
            if (ss.size() < 2) continue;
            const Sta qa = staAt(r, ss[0]);
            const long kn0 = (long)(i0 + k) + toward;
            // Stone by a country road's tunnel portal, stone arch or truss.
            bool stoneWings = r.roadClass == kCountry && !r.isRamp && kn0 >= 0 && kn0 < (long)r.kind.size() && r.kind[kn0] == kTunnel;
            if (BridgeRun br; !stoneWings && bridgeAtAbutment(r, i0 + k, br)) {
                const BridgeType bt = bridgeType(r, T, br);
                stoneWings = bt == BridgeType::StoneArch || bt == BridgeType::SteelTruss;
            }
            const uint32_t wingC = stoneWings ? col(150, 140, 122) : concrete, wingDark = stoneWings ? col(124, 116, 100) : concreteDark;
            for (int side = 0; side < 2; ++side) {
                const double sg = side == 1 ? 1.0 : -1.0;
                struct WP { P3 inB, inT, outT, outB, base; double w, h; };
                std::vector<WP> wp;
                for (double s : ss) {
                    const Sta q = staAt(r, s);
                    const double E = edge(s, side), road = q.z - q.bank * E, W = wallAt(std::clamp(s, sA - 30.0, sA + 30.0));
                    const V2 po = q.p + q.n * (E + sg * 0.3);
                    const double nat = T.height(po.x, po.y);
                    const bool cut = nat > road + 0.3 && W > 0.05;
                    const double lo = E + sg * (cut ? kWallOut + 0.3 : 0.3), li = E - sg * 0.4;
                    const double top = cut ? std::max(road + 0.9, road + (nat - road) * W + 0.3) : road + 0.9;
                    const double bot = std::min(nat, road) - 14.0;  // well into the ground (a site may grade it below natural)
                    const double l0 = 0.5 * (li + lo), z0 = q.z - q.bank * l0 - 1.0;
                    wp.push_back({P(q, li, q.z - q.bank * li - 0.05), P(q, li, top), P(q, lo, top), P(q, lo, bot), P(q, l0, z0), std::abs(lo - li), top - z0});
                }
                for (size_t m = 0; m + 1 < wp.size(); ++m) {
                    const WP &a = wp[m], &b = wp[m + 1];
                    B.quad(a.outB, b.outB, b.outT, a.outT, wingDark);  // outer face
                    B.quad(a.outT, b.outT, b.inT, a.inT, wingC);         // top
                    B.quad(a.inT, b.inT, b.inB, a.inB, wingC);           // face toward the road
                    B.solid(a.base, b.base, 0.5 * (a.w + b.w), 0.5 * (a.h + b.h));
                }
                for (const WP* e : {&wp.front(), &wp.back()}) B.quad(e->inB, e->inT, e->outT, e->outB, wingC);  // ends
            }
            const double EL = edge(ss[0], 1), ER = edge(ss[0], 0);
            const long kn = (long)(i0 + k) + toward;
            if (kn >= 0 && kn < (long)r.kind.size() && r.kind[kn] == kTunnel) {
                // Tunnel portal: a headwall across the cutting, from its wing
                // walls' outer faces, up past the hillside, the tube's opening
                // (its vault) in it, a reveal around the opening. A country
                // road's is coursed stone with a voussoir arch and quoins; a
                // highway's concrete with a projecting ring.
                const bool country = r.roadClass == kCountry && !r.isRamp;
                const TunnelShape tsh = tunnelShape(country ? kCountry : kHighway);
                const double oL = EL + kWallOut + 0.3, oR = ER - kWallOut - 0.3, iL = EL + tsh.side, iR = ER - tsh.side;
                const double mid = 0.5 * (iL + iR), w = 0.5 * (iL - iR), roof = tsh.roof(w);
                auto road = [&](double l) { return qa.z - qa.bank * l; };
                auto open = [&](double l) { return road(l) + tsh.ceiling(l - mid, w); };  // opening's top
                auto top = [&](double l) {
                    const V2 p = qa.p + qa.n * l;
                    const V2 back = p + V2{qa.n.y, -qa.n.x} * (toward * 3.0);  // a little into the hill
                    return std::max({road(l) + roof + 2.8, T.height(p.x, p.y) + 0.4, T.height(back.x, back.y) + 0.4});  // (over the tube's cover)
                };
                const V2 t{qa.n.y, -qa.n.x};
                auto Q = [&](double l, double z, double th) {
                    const V2 p = qa.p + qa.n * l + t * (th * toward);
                    return P3{p.x, p.y, z};
                };
                // Solid colours (no texturing yet): the wall's stone, the ring's a shade lighter.
                const uint32_t stone = col(146, 136, 118), ringStone = col(164, 154, 134);
                // The block is kHood deep: the terrain grid's last cell before the
                // face slopes down across the tube's first metres; this hides it.
                constexpr double kHood = 4.0;
                // Face (front, then back kHood in): columns across, each from
                // the ground (or the opening's top) up, in 0.6 m courses.
                const double colW = country ? 0.9 : 1.2;
                for (double th : {0.0, kHood}) {
                    const int nc = std::max(4, (int)std::ceil((oL - oR) / colW));
                    for (int c = 0; c < nc; ++c) {
                        const double l0 = lerp(oR, oL, (double)c / nc), l1 = lerp(oR, oL, (double)(c + 1) / nc);
                        // a column straddling a jamb: split at it
                        std::vector<double> cuts{l0};
                        for (double e : {iR, iL}) if (e > l0 + 1e-6 && e < l1 - 1e-6) cuts.push_back(e);
                        cuts.push_back(l1);
                        for (size_t q = 0; q + 1 < cuts.size(); ++q) {
                            const double a = cuts[q], b = cuts[q + 1], mid2 = 0.5 * (a + b);
                            const bool inOpen = mid2 > iR && mid2 < iL;
                            const double ba = inOpen ? open(a) : road(a) - 0.5, bb = inOpen ? open(b) : road(b) - 0.5;
                            const double ta = top(a), tb = top(b);
                            B.quad(Q(a, ba, th), Q(b, bb, th), Q(b, tb, th), Q(a, ta, th), country ? stone : concrete);
                        }
                    }
                }
                // Top of the face, and the reveal around the opening (front to back).
                {
                    const int nt = 12;
                    for (int q = 0; q < nt; ++q) {
                        const double a = lerp(oR, oL, (double)q / nt), b = lerp(oR, oL, (double)(q + 1) / nt);
                        B.quad(Q(a, top(a), 0), Q(b, top(b), 0), Q(b, top(b), kHood), Q(a, top(a), kHood), country ? stone : concreteDark);
                    }
                    for (double e : {oR, oL}) B.quad(Q(e, road(e) - 0.5, 0), Q(e, top(e), 0), Q(e, top(e), kHood), Q(e, road(e) - 0.5, kHood), country ? stone : concrete);
                    const int na = 24;
                    for (int q = 0; q < na; ++q) {
                        const double a = lerp(iR, iL, (double)q / na), b = lerp(iR, iL, (double)(q + 1) / na);
                        B.quad(Q(a, open(a), 0), Q(b, open(b), 0), Q(b, open(b), 0.8), Q(a, open(a), 0.8), country ? stone : concreteDark);
                    }
                    for (double e : {iR, iL}) B.quad(Q(e, road(e) - 0.5, 0), Q(e, road(e) + tsh.wall, 0), Q(e, road(e) + tsh.wall, 0.8), Q(e, road(e) - 0.5, 0.8),
                                                     country ? stone : concreteDark);
                }
                // The ring around the opening, standing proud of the face:
                // voussoirs (a keystone at the crown) and quoins down the jambs;
                // a plain concrete band on a highway's.
                {
                    const double ring = country ? 0.85 : 0.6, proud = country ? 0.3 : 0.2;
                    const int nv = country ? 13 : 12;  // (13: the keystone the middle one)
                    const double cz = tsh.wall, rr = tsh.riseFor(w);
                    auto arcPt = [&](double ang, double grow) {  // on the vault grown outward by `grow`
                        return std::pair<double, double>{mid + (w + grow) * std::cos(ang), cz + (rr + grow) * std::sin(ang)};
                    };
                    for (int v = 0; v < nv; ++v) {
                        const bool key = country && v == nv / 2;
                        const double a0 = M_PI * (1.0 - (double)v / nv), a1 = M_PI * (1.0 - (double)(v + 1) / nv);
                        const double g = key ? ring + 0.35 : ring, pr = key ? proud + 0.1 : proud;
                        const uint32_t cv = country ? ringStone : concrete;
                        const int sub = 2;  // (enough for the curve: 26 / 24 segments round)
                        for (int q = 0; q < sub; ++q) {
                            const double b0 = lerp(a0, a1, (double)q / sub), b1 = lerp(a0, a1, (double)(q + 1) / sub);
                            auto [l0i, z0i] = arcPt(b0, 0.0); auto [l1i, z1i] = arcPt(b1, 0.0);
                            auto [l0o, z0o] = arcPt(b0, g);   auto [l1o, z1o] = arcPt(b1, g);
                            const double r0 = road(l0i), r1 = road(l1i), o0 = road(l0o), o1 = road(l1o);
                            B.quad(Q(l0i, r0 + z0i, -pr), Q(l1i, r1 + z1i, -pr), Q(l1o, o1 + z1o, -pr), Q(l0o, o0 + z0o, -pr), cv);  // front
                            B.quad(Q(l0o, o0 + z0o, -pr), Q(l1o, o1 + z1o, -pr), Q(l1o, o1 + z1o, 0), Q(l0o, o0 + z0o, 0), cv);      // outer edge
                            B.quad(Q(l0i, r0 + z0i, -pr), Q(l1i, r1 + z1i, -pr), Q(l1i, r1 + z1i, 0), Q(l0i, r0 + z0i, 0), cv);      // soffit
                        }
                        // End faces: the ring's two ends, and the raised keystone's sides
                        // (between plain segments they'd be hidden).
                        const bool prevKey = country && v - 1 == nv / 2;
                        for (double ae : {a0, a1}) {
                            if (!(ae == a0 ? v == 0 || key || prevKey : v == nv - 1)) continue;
                            auto [li, zi] = arcPt(ae, 0.0); auto [lo, zo] = arcPt(ae, ae == a0 && prevKey ? ring + 0.35 : g);
                            B.quad(Q(li, road(li) + zi, -pr), Q(lo, road(lo) + zo, -pr), Q(lo, road(lo) + zo, 0), Q(li, road(li) + zi, 0), cv);
                        }
                    }
                    // jambs: quoins (country) or a band (highway) from the walkway to the springing
                    const int nq = country ? 3 : 1;
                    for (int side = 0; side < 2; ++side) {
                        const double e = side ? iL : iR, sg = side ? 1.0 : -1.0;
                        for (int q = 0; q < nq; ++q) {
                            const double z0 = lerp(-0.2, cz, (double)q / nq), z1 = lerp(-0.2, cz, (double)(q + 1) / nq);
                            const double wq = country ? ((q & 1) ? ring * 0.7 : ring * 1.2) : ring;
                            const uint32_t cq = country ? ringStone : concrete;
                            const double ea = e, eb = e + sg * wq;
                            B.quad(Q(ea, road(ea) + z0, -proud), Q(eb, road(eb) + z0, -proud), Q(eb, road(eb) + z1, -proud), Q(ea, road(ea) + z1, -proud), cq);
                            B.quad(Q(eb, road(eb) + z0, -proud), Q(eb, road(eb) + z1, -proud), Q(eb, road(eb) + z1, 0), Q(eb, road(eb) + z0, 0), cq);
                            B.quad(Q(ea, road(ea) + z1, -proud), Q(eb, road(eb) + z1, -proud), Q(eb, road(eb) + z1, 0), Q(ea, road(ea) + z1, 0), country ? ringStone : concrete);
                        }
                    }
                }
                continue;
            }
            // Front wall under the deck end, across the deck.
            // (One flat quad, its foot well into the ground: under the lowest of it.)
            {
                double zb = 1e300;
                for (double l : {ER, 0.5 * (ER + EL), EL}) {
                    const V2 p = qa.p + qa.n * l;
                    zb = std::min(zb, std::min(T.height(p.x, p.y), qa.z - qa.bank * l) - 14.0);
                }
                B.quad(P(qa, ER, zb), P(qa, EL, zb), P(qa, EL, qa.z - qa.bank * EL - 0.03), P(qa, ER, qa.z - qa.bank * ER - 0.03),
                       stoneWings ? wingDark : concreteDark);
            }
        }
    }
}

// A gore: open pavement between the two lane edges from the tip to its nose,
// the same asphalt as the lanes, with painted markings only.
void buildGore(const Gore& g, const Terrain& T, Builder& B) {
    const Road& host = *g.b;  // the carriageway the ramp branches off
    const uint32_t asphalt = host.roadClass == kCountry ? col(78, 78, 80) : col(58, 60, 64);
    const GoreSurface G = goreSurface(g);
    if (G.a.size() < 2) return;
    // Faces up: counter-clockwise seen from above.
    auto up = [&](P3 a, P3 b, P3 c, P3 d, uint32_t cl) {
        const double ar = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) + (c.x - a.x) * (d.y - a.y) - (c.y - a.y) * (d.x - a.x);
        if (ar < 0) B.quad(d, c, b, a, cl);
        else B.quad(a, b, c, d, cl);
    };
    const uint32_t fill = std::getenv("RG_DEBUG_GORE") ? col(255, 0, 0) : asphalt;
    {
        const MatScope ms(B, kMatAsphalt);
        for (size_t k = 0; k + 1 < G.a.size(); ++k) up(G.a[k], G.a[k + 1], G.b[k + 1], G.b[k], fill);
    }
    paintLines(G.lines, B, col(235, 235, 235), col(230, 190, 50));

    // The nose: between the two shoulders' outer edges where they part, a
    // gravel slope down from the pavement (away from the tip), and a
    // guardrail wrapping round it (facing the split) and running back along
    // both roads' gore-side shoulders: 24 m at least, on while the ground
    // between them falls away (up to 100 m).
    const std::vector<GoreStep> st = goreSteps(g, 1.0);
    if (st.size() < 2) return;
    const GoreStep& z = st.back();
    const Road& A = *g.a;
    auto lN = [](const Road& rd, double s) {
        const Pose p = rd.align.at(s);
        return V2{-std::sin(p.heading), std::cos(p.heading)};
    };
    const double outA = edgeOut(g.aSide, g.aEdge), outB = edgeOut(g.bSide, g.bEdge);
    const double dirA = g.aEnd >= g.aTip ? 1.0 : -1.0, dirB = z.sb >= st.front().sb ? 1.0 : -1.0;
    size_t ia0, ia1, ib0, ib1;
    drawRange(A, ia0, ia1);
    drawRange(host, ib0, ib1);
    // A road's rail point at s: past its gore-side shoulder, on the verge.
    auto railAt = [&](const Road& rd, int side, int edge, double out, double s) {
        const double le = edgeLat(rd, side, edge, s), sh = edgeShoulder(rd, side, edge, s);
        const Pose p = rd.align.at(s);
        const V2 n = lN(rd, s);
        const V2 q = p.p + n * (le + out * (sh + 0.35));
        return RailPt{{q.x, q.y, surfaceZ(rd, s, le + out * sh) - kVergeDrop * 0.35 / kVergeWidth}, n * -out};
    };
    auto run = [&](const Road& rd, int side, int edge, double out, double s, double dir, double lo, double hi) {
        std::vector<RailPt> pts;
        for (double d = 0; d <= 100.0; d += 1.0) {
            const double sv = s + dir * d;
            if (sv < lo || sv > hi) break;
            RailPt q = railAt(rd, side, edge, out, sv);
            pts.push_back(q);
            const V2 o = V2{q.p.x, q.p.y} - q.face * 3.0;  // (3 m further out: the ground between)
            if (d >= 24.0 && q.p.z - T.height(o.x, o.y) < 1.5) break;
        }
        return pts;
    };
    std::vector<RailPt> ra = run(A, g.aSide, g.aEdge, outA, z.sa, dirA, ia0 * A.step, ia1 * A.step);
    std::vector<RailPt> rb = run(host, g.bSide, g.bEdge, outB, z.sb, dirB, ib0 * host.step, ib1 * host.step);
    if (ra.empty() || rb.empty()) return;
    // The slope behind the nose (its edge from shoulder to shoulder).
    const V2 pa{ra[0].p.x, ra[0].p.y}, pb{rb[0].p.x, rb[0].p.y};
    const V2 mid = (pa + pb) * 0.5, tipP{st.front().ax, st.front().ay};
    V2 away = mid - tipP;
    away = away * (1.0 / std::max(1e-9, std::hypot(away.x, away.y)));
    {
        const P3 ea{pa.x - ra[0].face.x * 0.35, pa.y - ra[0].face.y * 0.35, ra[0].p.z + 0.17},
            eb{pb.x - rb[0].face.x * 0.35, pb.y - rb[0].face.y * 0.35, rb[0].p.z + 0.17};
        const MatScope ms(B, kMatGravel);
        up(ea, eb, {eb.x + away.x * 2.0, eb.y + away.y * 2.0, eb.z - 1.6}, {ea.x + away.x * 2.0, ea.y + away.y * 2.0, ea.z - 1.6},
           col(128, 120, 104));
    }
    // One rail: back along a to the nose, round it, out along b.
    std::vector<RailPt> all(ra.rbegin(), ra.rend());
    const double rad = 0.5 * std::hypot(pb.x - pa.x, pb.y - pa.y);
    const V2 ua = (pa - mid) * (1.0 / std::max(1e-9, rad));
    const double za = ra[0].p.z, zb = rb[0].p.z;
    for (int k = 1; k < 8; ++k) {  // (a half circle bulging toward the tip)
        const double t = k / 8.0, ang = 3.14159265358979 * t;
        const V2 d = ua * std::cos(ang) - away * std::sin(ang);
        all.push_back({{mid.x + d.x * rad, mid.y + d.y * rad, za + (zb - za) * t}, d});
    }
    all.insert(all.end(), rb.begin(), rb.end());
    buildGuardrail(B, all, true, true);
}

void buildRoad(const Road& r, const Terrain& T, const Earthworks& ew, Builder& B, const Claims& claims, const Stamp& st,
               const std::vector<Gore>& gores, const std::vector<SignLeg>& legs, const std::vector<ExitSign>& exits, std::vector<uint8_t>& signPanels,
               int lod, std::vector<Prop>* props = nullptr) {
    if (r.pts.size() < 2) return;
    const std::vector<GoreSpan> spans = goreSpans(r, gores);
    const auto ranges = drawnRanges(r, claims);
    for (auto [s0, s1] : ranges) {
        buildRoadRange(r, T, B, s0, s1, spans, lod);
        buildAbutments(r, T, B, s0, s1, st);
    }
    buildRoadSigns(r, T, ew, st, ranges, spans, gores, legs, exits, B, signPanels, lod, props);
    if (props && lod == 0) {
        std::vector<double> mouths;
        for (const SignLeg& l : legs) mouths.push_back(l.g.mouthStation);
        buildCones(r, EdgeKeyHash{}(r.key), ranges, spans, gores, mouths, *props);
    }
    for (const Gore& g : gores)
        if (g.a == &r) buildGore(g, T, B);
}

// A freeway's exits as their guide signs show them (signs.hpp): every ramp
// leaving a freeway, numbered by the mile along the freeway's main axis
// (east or north: up; numbers from the coordinate, so they hold without
// knowing where the freeway begins), "A" / "B" where two share a mile, and
// where it goes: the road at its far end's junction (a highway: a US route,
// a country road: a state route) both ways, or the freeway it joins (an
// Interstate) the way it joins it. Route numbers come from the roads' keys.
std::unordered_map<EdgeKey, std::vector<ExitSign>, EdgeKeyHash> freewayExits(const std::vector<View3D::RoadRef>& roads,
                                                                                const std::vector<Intersection>& intersections) {
    std::unordered_map<EdgeKey, const Road*, EdgeKeyHash> byKey;
    for (const auto& rr : roads)
        if (rr.road->finalized) byKey[rr.road->key] = rr.road;
    auto find = [&](const EdgeKey& k) -> const Road* { auto it = byKey.find(k); return it == byKey.end() ? nullptr : it->second; };
    auto word = [](V2 v) { return std::abs(v.x) > std::abs(v.y) ? (v.x > 0 ? "EAST" : "WEST") : (v.y > 0 ? "NORTH" : "SOUTH"); };
    auto routeOf = [&](const Road& r) {
        RouteMark m;
        const uint64_t h = EdgeKeyHash{}(r.key) * 0x9E3779B97F4A7C15ull >> 20;
        if (r.roadClass == kFreeway) {
            const V2 ax = r.nodeB - r.nodeA;
            m.kind = 0, m.number = std::abs(ax.y) > std::abs(ax.x) ? 5 + 2 * (int)(h % 45) : 10 + 2 * (int)(h % 45);
        } else if (r.roadClass == kHighway) m.kind = 1, m.number = 1 + (int)(h % 99);
        else m.kind = 2, m.number = 1 + (int)(h % 299);
        return m;
    };
    // Each ramp's far end: the junction it ends at (an exit ramp's only inbound leg there).
    std::unordered_map<EdgeKey, const Intersection*, EdgeKeyHash> endsAt;
    for (const Intersection& ix : intersections)
        for (const IxLegGeom& g : ix.legs)
            if (g.oneWay == 1) endsAt[g.key] = &ix;
    std::unordered_map<EdgeKey, std::vector<ExitSign>, EdgeKeyHash> out;
    for (const auto& rr : roads) {
        const Road& ramp = *rr.road;
        if (!ramp.finalized || !ramp.isRamp || !ramp.branch[0].on) continue;
        const Road* fw = find(ramp.branch[0].host);
        if (!fw || fw->roadClass != kFreeway || fw->isRamp) continue;
        ExitSign e;
        e.side = ramp.branch[0].hostSide, e.tip = ramp.branch[0].tip, e.left = ramp.branch[0].hostEdge == 0;
        const V2 at = fw->align.at(std::clamp(e.tip, 0.0, fw->align.length)).p, ax = fw->nodeB - fw->nodeA;
        const double coord = std::abs(ax.x) >= std::abs(ax.y) ? at.x : at.y;
        const long mile = (long)std::floor(coord / 1609.344);
        e.number = std::to_string(((mile % 300) + 300) % 300 + 1);
        if (ramp.branch[1].on) {  // onto another freeway
            if (const Road* f2 = find(ramp.branch[1].host); f2 && f2->roadClass == kFreeway && f2 != fw) {
                e.route = routeOf(*f2);
                const Pose p = ramp.align.at(ramp.align.length);
                e.route.dirs.push_back(word({std::cos(p.heading), std::sin(p.heading)}));
            }
        } else if (auto it = endsAt.find(ramp.key); it != endsAt.end()) {  // to a junction: the best road there
            const Road* best = nullptr;
            for (const IxLegGeom& g : it->second->legs)
                if (const Road* r = find(g.key); r && !r->isRamp && r->roadClass != kFreeway && (!best || r->roadClass > best->roadClass)) best = r;
            if (best) {
                e.route = routeOf(*best);
                std::vector<std::string> ws;
                for (const IxLegGeom& g : it->second->legs)
                    if (g.key == best->key) ws.push_back(word(g.dir));
                std::sort(ws.begin(), ws.end(), [](const std::string& a, const std::string& b) {  // (north / east first)
                    auto rank = [](const std::string& w) { return w == "NORTH" ? 0 : w == "SOUTH" ? 1 : w == "EAST" ? 2 : 3; };
                    return rank(a) < rank(b);
                });
                ws.erase(std::unique(ws.begin(), ws.end()), ws.end());
                e.route.dirs = ws;
            }
        }
        out[fw->key].push_back(e);
    }
    // Two exits of a carriageway in one mile: A and B in the order its traffic meets them.
    for (auto& [k, v] : out) {
        std::sort(v.begin(), v.end(), [](const ExitSign& a, const ExitSign& b) {
            return a.side != b.side ? a.side < b.side : (a.side == 0 ? a.tip < b.tip : a.tip > b.tip);
        });
        for (size_t i = 0; i < v.size();) {
            size_t j = i + 1;
            while (j < v.size() && v[j].side == v[i].side && v[j].number == v[i].number) ++j;
            if (j - i > 1)
                for (size_t q = i; q < j; ++q) v[q].number += (char)('A' + std::min<size_t>(q - i, 25));
            i = j;
        }
    }
    if (std::getenv("RG_SIGNS"))  // (debugging: the exits, where their gores start)
        for (auto& [k, v] : out)
            for (const ExitSign& e : v)
                if (const Road* fw = find(k)) {
                    const Pose p = fw->align.at(std::clamp(e.tip, 0.0, fw->align.length));
                    std::printf("exit %s at %.0f %.0f (side %d, heading %.0f deg): route %d/%d", e.number.c_str(), p.p.x, p.p.y, e.side,
                                (p.heading + (e.side ? M_PI : 0.0)) * 180.0 / M_PI, e.route.kind, e.route.number);
                    for (const std::string& d : e.route.dirs) std::printf(" %s", d.c_str());
                    // (cameras on its carriageway's lanes before its overhead and 1/2 mile signs, looking along it)
                    for (double back : {180.0, 880.0}) {
                        const double sc = std::clamp(e.tip + (e.side ? back : -back), 0.0, fw->align.length);
                        const Pose c = fw->align.at(sc);
                        const double lat = 0.5 * (edgeLat(*fw, e.side, 0, sc) + edgeLat(*fw, e.side, 1, sc));
                        const V2 cp = c.p + V2{-std::sin(c.heading), std::cos(c.heading)} * lat;
                        std::printf("  (%.0f m: --cam %.1f %.1f h %.0f 1)", back, cp.x, cp.y, (c.heading + (e.side ? M_PI : 0.0)) * 180.0 / M_PI);
                    }
                    std::printf("\n");
                }
    return out;
}

// A junction surface: the outline triangulated, every triangle subdivided
// alike (so shared edges match) so the surface can follow the legs' grades
// and banking; then shoulders, edge lines and markings on top.
void buildIntersection(const Intersection& ix, const Stamp& st, const Terrain& T, Builder& B) {
    const std::vector<V2>& ol = ix.outline;
    if (ol.size() < 3) return;
    int top = kCountry;
    for (const IxLegGeom& g : ix.legs) top = std::max(top, g.roadClass);
    static const bool dbg = std::getenv("RG_DEBUG_PADS") != nullptr;  // debugging: pads blue, bands red
    // (A dirt T: the track's colour, no lines.)
    const uint32_t asphalt = dbg ? col(40, 60, 200) : ix.dirt ? col(142, 126, 96) : top == kCountry ? col(78, 78, 80) : col(58, 60, 64),
                   shoulder = dbg ? col(220, 40, 40) : ix.dirt ? col(118, 120, 78) : col(112, 112, 108), white = col(235, 235, 235), yellow = col(230, 190, 50),
                   concrete = col(176, 176, 170);
    auto Z = [&](V2 p) { return padHeight(st, p); };
    auto P = [&](V2 p, double dz) { return P3{p.x, p.y, Z(p) + dz}; };

    // Asphalt inside the lane edges; the shoulder bands fill the rest, so
    // no two surfaces overlap.
    const std::vector<V2> poly = pavement(ix);
    // Pavement colour: the top road's, blending into a different-coloured
    // leg's own over the first 8 m in from its mouth (no hard seam).
    auto roadCol = [&](int cls) { return dbg ? asphalt : cls == kCountry ? col(78, 78, 80) : col(58, 60, 64); };
    auto C = [&](V2 p) {
        if (ix.dirt) return asphalt;
        double best = 0;
        uint32_t lc = asphalt;
        for (const IxLegGeom& g : ix.legs) {
            if (roadCol(g.roadClass) == asphalt) continue;
            const double t = std::clamp(distToSegment(p, g.at(g.edgeL), g.at(g.edgeR)) / 8.0, 0.0, 1.0);
            const double f = 1.0 - t * t * (3 - 2 * t);
            if (f > best) { best = f; lc = roadCol(g.roadClass); }
        }
        if (best <= 0) return asphalt;
        auto ch = [&](int sh) { return (int)std::lround(lerp((double)((asphalt >> sh) & 255), (double)((lc >> sh) & 255), best)); };
        return col(ch(0), ch(8), ch(16));
    };
    const auto tris = earClip(poly);
    double longest = 0;
    for (const auto& t : tris)
        for (int e = 0; e < 3; ++e) longest = std::max(longest, dist(poly[t[e]], poly[t[(e + 1) % 3]]));
    const int N = std::clamp((int)std::ceil(longest / 4.0), 1, 10);
    // A roundabout's island is open ground (its grass), not pavement: the
    // pavement stops under the apron (triangles across its edge split down
    // to 0.6 m, those centred inside rHole dropped: all under the apron).
    const double rIsl = ix.family == kIxRoundabout ? ix.ringRadius - ix.ringWidth : 0.0;
    const bool hole = rIsl > kApron + 1.0;
    const double rHole = rIsl - 1.0;
    const uint32_t padMat = ix.dirt ? kMatGravel : kMatAsphalt;  // (a dirt T: the track's)
    auto vx = [&](V2 p) { B.vert(P(p, 0), C(p), padMat); };
    auto emit = [&](auto&& self, V2 a, V2 b, V2 c) -> void {
        if (!hole) { vx(a), vx(b), vx(c); return; }
        const double da = dist(a, ix.pos), db = dist(b, ix.pos), dc = dist(c, ix.pos);
        const double e = std::max({dist(a, b), dist(b, c), dist(c, a)});
        if (da < rHole && db < rHole && dc < rHole) return;              // (inside: the circle's convex)
        if (std::min({da, db, dc}) > rHole + e) { vx(a), vx(b), vx(c); return; }  // (clear of it)
        if (e <= 0.6) {
            if (dist((a + b + c) * (1.0 / 3.0), ix.pos) >= rHole) vx(a), vx(b), vx(c);
            return;
        }
        const V2 ab = (a + b) * 0.5, bc = (b + c) * 0.5, ca = (c + a) * 0.5;
        self(self, a, ab, ca), self(self, ab, b, bc), self(self, ca, bc, c), self(self, ab, bc, ca);
    };
    for (const auto& t : tris) {
        const V2 a = poly[t[0]], b = poly[t[1]], c = poly[t[2]];
        auto at = [&](int i, int j) { return a + (b - a) * ((double)i / N) + (c - b) * ((double)j / N); };  // 0 <= j <= i <= N
        for (int i = 0; i < N; ++i)
            for (int j = 0; j <= i; ++j) {
                emit(emit, at(i, j), at(i + 1, j), at(i + 1, j + 1));
                if (j < i) emit(emit, at(i, j), at(i + 1, j + 1), at(i, j + 1));
            }
    }
    // A line of width w along a polyline.
    auto polyLine = [&](const std::vector<V2>& p, double w, double dz, uint32_t c) {
        if (ix.dirt) return;  // (no paint on a dirt T)
        const MatScope ms(B, kMatPaint);
        for (size_t k = 0; k + 1 < p.size(); ++k) {
            const V2 d = normalize(p[k + 1] - p[k]), n{-d.y * w * 0.5, d.x * w * 0.5};
            B.quad(P(p[k] - n, dz), P(p[k + 1] - n, dz), P(p[k + 1] + n, dz), P(p[k] + n, dz), c);
        }
    };
    // Broken line along a polyline (kDashOn dashes every kDashPeriod, from its start).
    auto dashedPoly = [&](const std::vector<V2>& p, uint32_t c) {
        double acc = 0;
        for (size_t k = 0; k + 1 < p.size(); ++k) {
            const double L = dist(p[k], p[k + 1]);
            if (L < 1e-9) continue;
            for (double d0 = std::floor(acc / kDashPeriod) * kDashPeriod; d0 < acc + L; d0 += kDashPeriod) {
                const double u0 = std::max(d0, acc) - acc, u1 = std::min(d0 + kDashOn, acc + L) - acc;
                if (u1 > u0 + 1e-6) polyLine({lerp(p[k], p[k + 1], u0 / L), lerp(p[k], p[k + 1], u1 / L)}, kLineNarrow, 0.03, c);
            }
            acc += L;
        }
    };
    for (const IxEdge& e : ix.edges) {
        // (a blend band 0.4 m in from the lane edge: from the pad's asphalt there, a ragged edge)
        for (size_t k = 0; k + 1 < e.outer.size(); ++k) {
            const double wd = 0.5 * (dist(e.outer[k], e.lane[k]) + dist(e.outer[k + 1], e.lane[k + 1]));
            const double f = wd > 1e-3 && !ix.dirt ? std::min(0.4 / wd, 0.45) : 0.0;
            if (f > 0)  // (the same winding as the quad below: lane k, outer k, outer k + 1, lane k + 1)
                B.bandedQuad(P(e.lane[k], 0), P(e.outer[k], 0), P(e.outer[k + 1], 0), P(e.lane[k + 1], 0), f, C((e.lane[k] + e.lane[k + 1]) * 0.5), padMat,
                             shoulder, padMat);
            else
                B.quad4(P(e.outer[k], 0), P(e.outer[k + 1], 0), P(e.lane[k + 1], 0), P(e.lane[k], 0), shoulder, shoulder, shoulder, shoulder, padMat,
                        padMat, padMat, padMat);
        }
        polyLine(e.line, kLineNarrow, 0.03, white);
        // Gravel verge outward from the paved edge (the edge runs with the
        // pavement on its left).
        const size_t n = e.outer.size();
        std::vector<V2> vo(n);
        for (size_t k = 0; k < n; ++k) {
            const V2 a = e.outer[k > 0 ? k - 1 : 0], b = e.outer[std::min(n - 1, k + 1)], d = normalize(b - a);
            vo[k] = e.outer[k] + V2{d.y, -d.x} * kVergeWidth;
        }
        for (size_t k = 0; k + 1 < n; ++k)
            B.bandedQuad(P(e.outer[k], 0), P(vo[k], -kVergeDrop), P(vo[k + 1], -kVergeDrop), P(e.outer[k + 1], 0), 0.5, shoulder, padMat, col(128, 120, 104),
                         kMatGravel);
    }
    if (ix.through.size() >= 2) {
        if (ix.throughDouble) {
            std::vector<V2> l(ix.through.size()), r(ix.through.size());
            for (size_t k = 0; k < ix.through.size(); ++k) {
                const V2 d = normalize(ix.through[std::min(k + 1, ix.through.size() - 1)] - ix.through[k > 0 ? k - 1 : 0]);
                l[k] = ix.through[k] + V2{-d.y, d.x} * (0.5 * (kLineNarrow + kDoubleGap));
                r[k] = ix.through[k] - V2{-d.y, d.x} * (0.5 * (kLineNarrow + kDoubleGap));
            }
            polyLine(l, kLineNarrow, 0.03, yellow);
            polyLine(r, kLineNarrow, 0.03, yellow);
        } else {
            dashedPoly(ix.through, yellow);
        }
    }
    for (const auto& ln : ix.throughLanes) {  // dashed lane lines
        dashedPoly(ln, white);
    }
    for (const IxLegGeom& g : ix.legs) {  // stop lines (give-way at a roundabout) across the inbound lanes
        const bool ring = ix.family == kIxRoundabout;
        if (ring ? g.oneWay == 2 : !g.stop) continue;
        const double l0 = g.oneWay == 1 ? g.laneR + 0.3 : g.inner + 0.2, l1 = g.laneL - 0.3;
        if (l1 <= l0) continue;
        const double back = giveWayBack(ix, g);
        const V2 a = g.at(l0) - g.dir * back, b = g.at(l1) - g.dir * back;
        if (!ring) {
            polyLine({a, b}, 0.45, 0.035, white);
            continue;
        }
        // A yield line (MUTCD 3B.16): a row of triangles pointing at the
        // traffic coming up to it, 18 in across, 27 in long, 6 in apart.
        if (ix.dirt) continue;
        const MatScope ms(B, kMatPaint);
        const double L = dist(a, b), base = 0.457, len = 0.686, gap = 0.152;
        const int n = std::max(1, (int)((L + gap) / (base + gap)));
        const double u0 = 0.5 * (L - (n * base + (n - 1) * gap));
        const V2 d = (b - a) * (1.0 / std::max(L, 1e-9));
        for (int t = 0; t < n; ++t) {
            const V2 p0 = a + d * (u0 + t * (base + gap)), p1 = p0 + d * base, tip = (p0 + p1) * 0.5 + g.dir * len;  // (dir: away from the junction, toward who comes)
            if (cross(p1 - p0, tip - p0) > 0) B.tri(P(p0, 0.035), P(p1, 0.035), P(tip, 0.035), white);
            else B.tri(P(p0, 0.035), P(tip, 0.035), P(p1, 0.035), white);
        }
    }
    // On a deck (st.deck): the slab under the surface, its edge, a barrier
    // along the pavement's edges (not across the mouths), and columns down
    // to the ground, clear of the road carried through it (its own bridge
    // holds that strip up).
    const MatScope concreteMs(B, kMatConcreteFlat);  // (from here: the deck, the walls, kerbs and islands; their tops brushed)
    if (st.deck) {
        const uint32_t cSoffit = col(150, 150, 146), cEdge = col(178, 178, 172), cBarrier = col(198, 198, 192), cPier = col(172, 170, 162);
        constexpr double kSlab = 1.1;
        double area = 0;
        for (size_t k = 0; k < ol.size(); ++k) area += cross(ol[k], ol[(k + 1) % ol.size()]);
        const double og = area > 0 ? 1.0 : -1.0;
        for (const auto& t : earClip(ol)) B.tri(P(ol[t[0]], -kSlab), P(ol[t[2]], -kSlab), P(ol[t[1]], -kSlab), cSoffit);
        const std::array<std::array<double, 2>, 6> bar = {{{0.0, 0.0}, {0.0, 0.85}, {0.2, 0.85}, {0.27, 0.33}, {0.53, 0.075}, {0.55, 0.0}}};
        for (size_t k = 0; k < ol.size(); ++k) {
            const V2 a = ol[k], b = ol[(k + 1) % ol.size()];
            const bool mouth = k < ix.painted.size() && !ix.painted[k];
            B.quad(P(a, -kSlab), P(b, -kSlab), P(b, mouth ? -0.3 : 0.0), P(a, mouth ? -0.3 : 0.0), cEdge);
            if (mouth) continue;
            const V2 d = normalize(b - a), in = V2{-d.y, d.x} * og;  // (inward: left of a CCW outline)
            for (size_t e = 0; e + 1 < bar.size(); ++e)
                B.quad(P(a + in * bar[e][0], bar[e][1]), P(b + in * bar[e][0], bar[e][1]), P(b + in * bar[e + 1][0], bar[e + 1][1]),
                       P(a + in * bar[e + 1][0], bar[e + 1][1]), e == 1 ? shade(cBarrier, 1.05) : cBarrier);
            B.solid(P(a + in * 0.275, 0), P(b + in * 0.275, 0), 0.55, 0.85);
        }
        // Columns on a 14 m grid, 3 m in from the edge.
        Box bx;
        for (V2 p : ol) bx.add(p);
        auto carried = [&](V2 p) {  // over the road that runs on through the junction (on its own bridge)
            for (size_t i = 0; i < ix.legs.size(); ++i)
                for (size_t j = i + 1; j < ix.legs.size(); ++j) {
                    const IxLegGeom &g = ix.legs[i], &h = ix.legs[j];
                    if (!(g.key == h.key)) continue;
                    const double half = std::max({std::abs(g.edgeL), std::abs(g.edgeR), std::abs(h.edgeL), std::abs(h.edgeR)}) + 2.0;
                    if (distToSegment(p, g.mouth, h.mouth) < half) return true;
                }
            return false;
        };
        for (double y = bx.lo.y + 7.0; y < bx.hi.y; y += 14.0)
            for (double x = bx.lo.x + 7.0; x < bx.hi.x; x += 14.0) {
                const V2 p{x, y};
                bool in = false;
                double dE = 1e30;
                for (size_t i = 0, k = ol.size() - 1; i < ol.size(); k = i++) {
                    if ((ol[i].y > p.y) != (ol[k].y > p.y) && p.x < (ol[k].x - ol[i].x) * (p.y - ol[i].y) / (ol[k].y - ol[i].y) + ol[i].x) in = !in;
                    dE = std::min(dE, distToSegment(p, ol[k], ol[i]));
                }
                if (!in || dE < 3.0 || carried(p)) continue;
                const double top = Z(p) - kSlab, g = T.height(p.x, p.y);
                if (top - g < 2.0) continue;
                constexpr int n = 10;
                for (int q = 0; q < n; ++q) {
                    const double a0 = 2 * M_PI * q / n, a1 = 2 * M_PI * (q + 1) / n, r = 0.75;
                    const V2 u0{std::cos(a0) * r, std::sin(a0) * r}, u1{std::cos(a1) * r, std::sin(a1) * r};
                    B.quad({p.x + u0.x, p.y + u0.y, g - 1.0}, {p.x + u1.x, p.y + u1.y, g - 1.0}, {p.x + u1.x, p.y + u1.y, top - 0.5},
                           {p.x + u0.x, p.y + u0.y, top - 0.5}, cPier);
                }
                const double c = 1.3;  // its cap
                const V2 cs[4] = {{-c, -c}, {c, -c}, {c, c}, {-c, c}};
                for (int q = 0; q < 4; ++q) {
                    const V2 a = p + cs[q], b = p + cs[(q + 1) % 4];
                    B.quad({a.x, a.y, top - 0.6}, {b.x, b.y, top - 0.6}, {b.x, b.y, top}, {a.x, a.y, top}, cPier);
                }
                B.quad({p.x - c, p.y - c, top - 0.6}, {p.x + c, p.y - c, top - 0.6}, {p.x + c, p.y + c, top - 0.6}, {p.x - c, p.y + c, top - 0.6}, cPier);
            }
    }
    // Bridge legs: the abutment under the deck's end at the mouth, and wing
    // walls along the pad's edge near it (where the ground is walled off).
    if (!st.deck) {
        const uint32_t cDark = col(150, 150, 145);
        double area = 0;
        for (size_t k = 0; k < ol.size(); ++k) area += cross(ol[k], ol[(k + 1) % ol.size()]);
        const double og = area > 0 ? 1.0 : -1.0;  // outward = right of travel when counter-clockwise
        auto natAt = [&](V2 p) { return T.height(p.x, p.y); };
        for (const PadLeg& L : st.legs) {
            if (!L.bridge) continue;
            const V2 ab = normalize(L.eb - L.ea), off = L.dir * 0.3;
            const V2 a0 = L.ea - ab * 0.3 + off, a1 = L.eb + ab * 0.3 + off;
            const int ns = 6;
            for (int m = 0; m < ns; ++m) {
                const V2 p0 = lerp(a0, a1, (double)m / ns), p1 = lerp(a0, a1, (double)(m + 1) / ns);
                const double t0 = Z(p0 - off) - 0.03, t1 = Z(p1 - off) - 0.03;
                B.quad({p0.x, p0.y, std::min(natAt(p0), t0) - 14.0}, {p1.x, p1.y, std::min(natAt(p1), t1) - 14.0}, {p1.x, p1.y, t1},
                       {p0.x, p0.y, t0}, cDark);
            }
        }
        for (size_t k = 0; k < ol.size(); ++k) {
            const V2 a = ol[k], b = ol[(k + 1) % ol.size()];
            if (k < ix.painted.size() && !ix.painted[k]) continue;  // a mouth
            const double wa = padWall(st, a), wb = padWall(st, b);
            if (std::max(wa, wb) <= 0.002) continue;
            const V2 d = normalize(b - a), no = V2{d.y, -d.x} * og;
            auto face = [&](V2 p, double l) { return p + no * l; };
            const double ta = Z(a) + 0.9, tb = Z(b) + 0.9;
            const double ba = std::min(natAt(face(a, 0.3)), Z(a)) - 14.0, bb = std::min(natAt(face(b, 0.3)), Z(b)) - 14.0;
            const V2 oa = face(a, 0.3), ob = face(b, 0.3), ia = face(a, -0.4), ib = face(b, -0.4);
            const MatScope wallMs(B, kMatBoard);
            B.quad({oa.x, oa.y, ba}, {ob.x, ob.y, bb}, {ob.x, ob.y, tb}, {oa.x, oa.y, ta}, cDark);                       // outer face
            B.mat = kMatBrushed;
            B.quad({oa.x, oa.y, ta}, {ob.x, ob.y, tb}, {ib.x, ib.y, tb}, {ia.x, ia.y, ta}, concrete);                    // top
            B.mat = kMatBoard;
            B.quad({ia.x, ia.y, ta}, {ib.x, ib.y, tb}, {ib.x, ib.y, Z(b) - 0.05}, {ia.x, ia.y, Z(a) - 0.05}, concrete);  // inner face
        }
    }
    auto island = [&](const std::vector<V2>& poly, double h, uint32_t topc) {
        if (poly.size() < 3) return;
        V2 m{0, 0};
        for (V2 p : poly) m += p;
        m = m * (1.0 / poly.size());
        for (size_t k = 0; k < poly.size(); ++k) {
            const V2 a = poly[k], b = poly[(k + 1) % poly.size()];
            B.mat = kMatBrushed;
            B.tri(P(m, h), P(a, h), P(b, h), topc);
            B.mat = kMatConcreteFlat;
            B.quad(P(a, 0.01), P(b, 0.01), P(b, h), P(a, h), concrete);
        }
    };
    for (const auto& sp : ix.splitters) island(sp, 0.15, concrete);
    for (const auto& nz : ix.noses) island(nz, 0.15, concrete);
    if (hole) {  // roundabout island: a kerb, a concrete apron inside it, then the ground's own grass (islandGround)
        const uint32_t apron = col(168, 164, 156);
        const V2 o = ix.pos;
        const double rA = rIsl - kApron;
        for (int k = 0; k < 128; ++k) {
            const double a0 = 2 * M_PI * k / 128, a1 = 2 * M_PI * (k + 1) / 128;
            const V2 u0{std::cos(a0), std::sin(a0)}, u1{std::cos(a1), std::sin(a1)};
            const V2 p0 = o + u0 * rIsl, p1 = o + u1 * rIsl, q0 = o + u0 * rA, q1 = o + u1 * rA;
            B.quad(P(p0, 0.01), P(p1, 0.01), P(p1, kApronTop), P(p0, kApronTop), concrete);            // the kerb's face
            B.mat = kMatBrushed;
            B.quad(P(p0, kApronTop), P(p1, kApronTop), P(q1, kApronTop), P(q0, kApronTop), apron);  // the apron
            B.mat = kMatConcreteFlat;
            B.quad(P(q0, kApronTop), P(q1, kApronTop), P(q1, -0.3), P(q0, -0.3), concrete);        // its inner edge, into the ground
        }
    }
    B.mat = 0;
    if (B.lamps) buildSignals(ix, st, B, *B.lamps);  // (the signals: signals.hpp)
}

const Road* lookupRoad(const EdgeKey& k, const void* ctx) {
    const auto& m = *(const std::unordered_map<EdgeKey, const Road*, EdgeKeyHash>*)ctx;
    auto it = m.find(k);
    return it == m.end() ? nullptr : it->second;
}

uint64_t signature(const Road& r) {
    uint64_t h = hashCombine(r.pts.size(), r.finalized);
    h = hashCombine(h, r.xs.hash());
    uint32_t cs, ce;
    std::memcpy(&cs, &r.cutStart, 4);
    std::memcpy(&ce, &r.cutEnd, 4);
    h = hashCombine(h, ((uint64_t)cs << 32) | ce);
    uint64_t bridges = 0;
    for (uint8_t k : r.kind) bridges += k == kBridge;
    h = hashCombine(h, bridges);
    for (const Road::Under& u : r.under) {  // (what passes under its bridges shapes them)
        int64_t q[3] = {std::llround(u.s0 * 10), std::llround(u.s1 * 10), std::llround(u.z * 10)};
        for (int64_t v : q) h = hashCombine(h, (uint64_t)v);
    }
    if (!r.roadZ.empty()) {
        float z[3] = {r.roadZ.front(), r.roadZ[r.roadZ.size() / 2], r.roadZ.back()};
        uint64_t zz = 0;
        for (float f : z) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            zz = hashCombine(zz, u);
        }
        h = hashCombine(h, zz);
    }
    return h;
}

}  // namespace

size_t View3D::TileKeyHash::operator()(const TileKey& k) const {
    return hashCombine(hashCombine((uint64_t)k.level, (uint64_t)k.x), (uint64_t)k.y);
}

double View3D::nodeSize(int level) const { return kLeafSize * std::ldexp(1.0, level); }

void View3D::markStale(const Box& b) {
    auto touches = [&](const TileKey& k) {
        const double S = nodeSize(k.level);
        const Box tb{{k.x * S, k.y * S}, {(k.x + 1) * S, (k.y + 1) * S}};
        return tb.expanded(kBorder * S / kGrid).overlaps(b);  // (its border samples too)
    };
    for (auto& [k, t] : tiles_)
        if (touches(k)) t.stale = true;
    for (auto& [k, c] : physCells_) {
        const double x = (double)(int32_t)(k >> 32) * kPhysCell, y = (double)(int32_t)(k & 0xffffffffu) * kPhysCell;
        if (Box{{x - 2, y - 2}, {x + kPhysCell + 2, y + kPhysCell + 2}}.overlaps(b)) ++c.ver;
    }
    for (auto& [k, dirty] : requested_)
        if (touches(k)) dirty = true;
    markTreesStale(b);
}

void View3D::markTreesStale(const Box& b) {
    const Box bb = b.expanded(20.0);  // (a cell's clearance border)
    const int64_t x0 = (int64_t)std::floor(bb.lo.x / kTreeCell), x1 = (int64_t)std::floor(bb.hi.x / kTreeCell);
    const int64_t y0 = (int64_t)std::floor(bb.lo.y / kTreeCell), y1 = (int64_t)std::floor(bb.hi.y / kTreeCell);
    if ((x1 - x0 + 1) * (y1 - y0 + 1) > 4096) {  // (huge: check every cell instead)
        for (auto& [k, c] : treeCells_) c.stale = true;
        for (auto& [k, d] : treeRequested_) d = true;
        return;
    }
    for (int64_t y = y0; y <= y1; ++y)
        for (int64_t x = x0; x <= x1; ++x) {
            const uint64_t k = treeKey(x, y);
            if (auto it = treeCells_.find(k); it != treeCells_.end()) it->second.stale = true;
            if (auto it = treeRequested_.find(k); it != treeRequested_.end()) it->second = true;
        }
}

void View3D::setStamp(uint64_t key, std::shared_ptr<Stamp> st) {
    // Tiles under it are redone (they stay on screen until then).
    st->serial = ++stampSerial_;
    if (auto it = stamps_.find(key); it != stamps_.end()) markStale(it->second->box);
    markStale(st->box);
    stamps_[key] = std::move(st);
    stampsDirty_ = true;
}

// Regroup junctions / interchanges into grading sites; solve the new ones.
void View3D::replanSites() {
    stampsDirty_ = false;
    lastPlan_ = frame_;
    std::vector<std::shared_ptr<const Stamp>> all;
    all.reserve(stamps_.size());
    for (auto& [k, sp] : stamps_) all.push_back(sp);
    std::vector<SitePlan> plans = planSites(all, earthworks);
    std::unordered_map<uint64_t, SiteState> next;
    for (SitePlan& p : plans) {
        if (auto it = sites_.find(p.sig); it != sites_.end()) {
            next[p.sig] = it->second;
            continue;
        }
        next[p.sig] = {p.box, nullptr};
        ++sitesInflight_;
        workers_->submit([this, plan = std::move(p), T = *T_, ew = earthworks] {
            auto site = solveSite(plan, T, ew);
            std::lock_guard lk(mx_);
            sitesDone_.push_back({plan.sig, std::move(site)});
        });
    }
    for (auto& [k, st] : sites_)
        if (!next.count(k) && st.site) markStale(st.box);
    sites_ = std::move(next);
}

// The canopy's texture: the woods seen from above, tiling. Spruce crowns on
// a jittered grid (6.4 m: 40 across the tile), some left out in clumps (the
// gaps show the dark floor), each a pointed cone (as high as 1.6 its radius)
// with a star of branch tips round its edge, the highest crown at each texel
// shown; a brightness and tint per crown, lighter toward its tip (the lower
// branches in its neighbours' shade), and needle noise. Its colour's mean is
// 1 (so far off, where a pixel covers many crowns, it is the slices' mean, as
// before), its normals from the crowns' slopes.
bool View3D::makeCanopyTexture() {
    constexpr int N = 2048, G = 160;  // (50 cm a texel: the canopy starts past ~1.5 km, where a pixel is a metre or more)
    constexpr double P = 1024.0, px = P / N, cell = P / G;
    const auto t0 = std::chrono::steady_clock::now();
    auto hsh = [](int x, int y, int k) {
        uint32_t h = (uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u ^ (uint32_t)k * 83492791u;
        h ^= h >> 13, h *= 0x5bd1e995u, h ^= h >> 15;
        return (h & 0xffffff) / 16777216.0;
    };
    auto vn = [&](double x, double y, int cells, int k) {  // value noise, `cells` across the tile, wrapping
        const double q = x / P * cells, r = y / P * cells;
        const int ix = (int)std::floor(q), iy = (int)std::floor(r);
        double fx = q - ix, fy = r - iy;
        fx = fx * fx * (3 - 2 * fx), fy = fy * fy * (3 - 2 * fy);
        auto c = [&](int a, int b) { return hsh(((a % cells) + cells) % cells, ((b % cells) + cells) % cells, k); };
        return (c(ix, iy) * (1 - fx) + c(ix + 1, iy) * fx) * (1 - fy) + (c(ix, iy + 1) * (1 - fx) + c(ix + 1, iy + 1) * fx) * fy;
    };
    std::vector<float> height((size_t)N * N, 0.0f), rel((size_t)N * N, 0.0f), tint((size_t)N * N * 3, 0.0f);
    auto rows = [](int n, const std::function<void(int, int)>& f) {  // (rows split over the cores)
        const int T = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        std::vector<std::thread> th;
        for (int t = 0; t < T; ++t) th.emplace_back(f, n * t / T, n * (t + 1) / T);
        for (std::thread& t : th) t.join();
    };
    struct Crown { double cx, cy, R, H, tips, ph; float tc[3]; };
    std::vector<Crown> crowns;
    for (int gy = 0; gy < G; ++gy)
        for (int gx = 0; gx < G; ++gx) {
            const double cx = (gx + 0.15 + 0.7 * hsh(gx, gy, 1)) * cell, cy = (gy + 0.15 + 0.7 * hsh(gx, gy, 2)) * cell;
            const double clump = vn(cx, cy, 32, 3);  // (~32 m)
            if (hsh(gx, gy, 4) > 0.35 + 0.75 * clump) continue;  // (thinner between the clumps)
            Crown c;
            c.cx = cx, c.cy = cy;
            c.R = cell * (0.38 + 0.3 * hsh(gx, gy, 5)) * (0.85 + 0.35 * vn(cx, cy, 16, 6)), c.H = 1.6 * c.R;
            c.tips = 7 + std::floor(4 * hsh(gx, gy, 7)), c.ph = 6.2832 * hsh(gx, gy, 8);
            const double b = 0.75 + 0.5 * hsh(gx, gy, 9), warm = hsh(gx, gy, 10) - 0.5;
            c.tc[0] = (float)(b * (1 + 0.12 * warm)), c.tc[1] = (float)b, c.tc[2] = (float)(b * (1 - 0.15 * warm));
            crowns.push_back(c);
        }
    rows(N, [&](int ya, int yb) {  // (each band of rows stamps the crowns over it)
        for (const Crown& c : crowns) {
            const int r = (int)std::ceil(c.R / px) + 1, x0 = (int)std::floor(c.cx / px), y0 = (int)std::floor(c.cy / px);
            for (int dy = -r; dy <= r; ++dy) {
                const int Y = ((y0 + dy) % N + N) % N;
                if (Y < ya || Y >= yb) continue;
                for (int dx = -r; dx <= r; ++dx) {
                    const int X = ((x0 + dx) % N + N) % N;
                    const double ox = (x0 + dx + 0.5) * px - c.cx, oy = (y0 + dy + 0.5) * px - c.cy, d2 = ox * ox + oy * oy;
                    if (d2 >= c.R * c.R) continue;
                    const double d = std::sqrt(d2), cs = std::abs(std::cos(0.5 * c.tips * std::atan2(oy, ox) + c.ph));
                    const double Rt = c.R * (0.72 + 0.28 * cs * cs * cs);
                    if (d >= Rt) continue;
                    const double h = c.H * (1.0 - d / Rt);
                    const size_t k = (size_t)Y * N + X;
                    if (h <= height[k]) continue;
                    height[k] = (float)h, rel[k] = (float)(1.0 - d / Rt);
                    for (int q = 0; q < 3; ++q) tint[k * 3 + q] = c.tc[q];
                }
            }
        }
    });
    // Needles: a fine bump and brightness noise over the crowns (1 and 1.5 m).
    rows(N, [&](int ya, int yb) {
    for (int y = ya; y < yb; ++y)
        for (int x = 0; x < N; ++x) {
            const size_t k = (size_t)y * N + x;
            if (height[k] > 0) height[k] += (float)(0.25 * (vn(x * px, y * px, 1024, 11) - 0.5) + 0.35 * (vn(x * px, y * px, 683, 12) - 0.5));
        }
    });
    Image col{N, N, 4, std::vector<float>((size_t)N * N * 4)}, nrm{N, N, 4, std::vector<float>((size_t)N * N * 4)};
    std::vector<double> rowSum(N, 0.0);
    rows(N, [&](int ya, int yb) {
    for (int y = ya; y < yb; ++y)
        for (int x = 0; x < N; ++x) {
            const size_t k = (size_t)y * N + x;
            float m[3];
            if (height[k] > 0) {
                const double lit = (0.45 + 0.55 * rel[k]) * (0.85 + 0.3 * vn(x * px, y * px, 1365, 13));
                for (int c = 0; c < 3; ++c) m[c] = (float)(tint[k * 3 + c] * lit);
            } else
                m[0] = 0.22f, m[1] = 0.2f, m[2] = 0.18f;  // the floor, in the crowns' shade
            for (int c = 0; c < 3; ++c) col.px[k * 4 + c] = m[c];
            col.px[k * 4 + 3] = 1.0f;
            rowSum[y] += 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2];
            auto hAt = [&](int a, int b) { return height[(size_t)((b + N) % N) * N + (a + N) % N]; };
            const double gx = (hAt(x + 1, y) - hAt(x - 1, y)) / (2 * px), gy = (hAt(x, y + 1) - hAt(x, y - 1)) / (2 * px);
            const double l = std::sqrt(gx * gx + gy * gy + 1);
            nrm.px[k * 4 + 0] = (float)(-gx / l * 0.5 + 0.5), nrm.px[k * 4 + 1] = (float)(-gy / l * 0.5 + 0.5);
            nrm.px[k * 4 + 2] = (float)(1 / l * 0.5 + 0.5), nrm.px[k * 4 + 3] = 1.0f;
        }
    });
    double sum = 0;
    for (double r : rowSum) sum += r;
    const float norm = (float)(0.5 * (N * (double)N) / sum);  // (mean 1, stored halved)
    for (size_t i = 0; i < col.px.size(); i += 4)
        for (int c = 0; c < 3; ++c) col.px[i + c] *= norm;
    auto make = [&](const Image& img, MapKind kind) {
        SDL_GPUTexture* t = gpu_->texture(N, N, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, 1, SDL_GPU_SAMPLECOUNT_1, mipLevels(N));
        if (t) uploadMipmapped(*gpu_, t, N, N, 0, img, kind);
        return t;
    };
    canopyCol_ = make(col, MapKind::Color);
    canopyNrm_ = make(nrm, MapKind::Normal);
    std::printf("canopy texture: %d^2, %.0f ms\n", N, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return canopyCol_ && canopyNrm_;
}

// A ground texture's maps in dir by role, whatever the files are called:
// the first file whose name has one of the keys (case ignored), preferring
// earlier keys. A normal map as a PNG before an EXR: EXRs are often DWAA
// compressed, which tinyexr can't read (ffmpeg -i x.exr -pix_fmt rgb48be x.png).
// False (and 1 x 1 stand-ins) if one's missing or unreadable.
static bool loadMaps(const std::string& dir, const char* what, Image& diff, Image& nrm) {
    std::vector<std::string> files;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec))
        if (e.is_regular_file()) files.push_back(e.path().filename().string());
    std::sort(files.begin(), files.end());
    auto lower = [](std::string t) {
        for (char& ch : t) ch = (char)std::tolower((unsigned char)ch);
        return t;
    };
    auto find = [&](std::initializer_list<const char*> keys, std::initializer_list<const char*> exts) {
        for (const char* k : keys)
            for (const char* x : exts)
                for (const std::string& f : files) {
                    const std::string l = lower(f);
                    if (l.find(k) != std::string::npos && l.size() > std::strlen(x) && l.compare(l.size() - std::strlen(x), std::strlen(x), x) == 0 &&
                        l.find("normaldx") == std::string::npos && l.find("_dx") == std::string::npos)
                        return dir + f;
                }
        return std::string();
    };
    // (the normal map first: a colour map's keys can be in its name too, "asphalt_normal")
    const std::string nrmFile = find({"normal", "nor_gl", "nrm", "nor"}, {".png", ".jpg", ".jpeg", ".exr"});
    std::string diffFile = find({"basecolor", "base_color", "albedo", "diff", "color", "col"}, {".jpg", ".jpeg", ".png", ".exr"});
    if (diffFile.empty())  // (else the one image that isn't the normal map: "asphalt.jpg")
        for (const std::string& f : files) {
            const std::string l = lower(f);
            if (dir + f != nrmFile && (l.ends_with(".jpg") || l.ends_with(".jpeg") || l.ends_with(".png"))) { diffFile = dir + f; break; }
        }
    std::printf("%s texture: %s, %s\n", what, diffFile.empty() ? "(no colour map)" : diffFile.c_str() + dir.size(),
                nrmFile.empty() ? "(no normal map)" : nrmFile.c_str() + dir.size());
    const bool ok = !diffFile.empty() && loadImage(diffFile, diff);
    if (!ok) diff = Image{1, 1, 4, {0.5f, 0.5f, 0.5f, 1.0f}};
    if (!ok || nrmFile.empty() || !loadImage(nrmFile, nrm)) {  // (a colour map without its normals: flat)
        if (ok) std::fprintf(stderr, "%s texture: no normal map read, flat\n", what);
        nrm = Image{1, 1, 4, {0.5f, 0.5f, 1.0f, 1.0f}};
    }
    return ok;
}
// Its colour map's mean (rgb, as stored).
static void meanOf(const Image& diff, float out[3]) {
    double sum[3] = {0, 0, 0};
    for (size_t i = 0; i < diff.px.size(); i += diff.channels)
        for (int k = 0; k < 3; ++k) sum[k] += diff.px[i + std::min(k, diff.channels - 1)];
    for (int k = 0; k < 3; ++k) out[k] = (float)(sum[k] / ((double)diff.w * diff.h));
}
static SDL_GPUTexture* mipped(Gpu& gpu, const Image& img, MapKind kind) {
    const uint32_t w = (uint32_t)img.w, h = (uint32_t)img.h;
    SDL_GPUTexture* t = gpu.texture(w, h, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, 1, SDL_GPU_SAMPLECOUNT_1,
                                    mipLevels(std::max(w, h)));
    if (t) uploadMipmapped(gpu, t, w, h, 0, img, kind);
    return t;
}

// The grass ground texture's diffuse and normal maps, mipmapped, and a
// wrapping trilinear sampler for them. False if a file is missing (then
// 1 x 1 stand-ins, so the terrain shader always has its textures bound).
// Then the roads' asphalt and gravel (assets/textures/asphalt, gravel; road.frag, terrain.frag's gravel).
bool View3D::loadGroundTextures() {
    Image diff, nrm;
    const bool ok = loadMaps(std::string(RG_ASSET_DIR) + "/textures/grass/", "ground", diff, nrm);
    meanOf(diff, grassMean_);
    grassDiff_ = mipped(*gpu_, diff, MapKind::Color);
    grassNrm_ = mipped(*gpu_, nrm, MapKind::Normal);
    for (int k = 0; k < kSurfaces; ++k) {
        static const char* kName[kSurfaces] = {"asphalt", "gravel", "rock", "forest", "concrete", "concrete_flat", "concrete_brushed"};
        Image d, n;
        surfaceOk_[k] = loadMaps(std::string(RG_ASSET_DIR) + "/textures/" + kName[k] + "/", kName[k], d, n);
        meanOf(d, surfaceMean_[k]);
        surfaceDiff_[k] = mipped(*gpu_, d, MapKind::Color);
        surfaceNrm_[k] = mipped(*gpu_, n, MapKind::Normal);
    }
    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
    si.max_lod = 16.0f;
    repeatPlain_ = SDL_CreateGPUSampler(gpu_->device(), &si);
    si.enable_anisotropy = true;
    si.max_anisotropy = 4.0f;
    repeat_ = SDL_CreateGPUSampler(gpu_->device(), &si);
    return ok && grassDiff_ && grassNrm_ && repeat_ && repeatPlain_;
}

// The road signs' pictures (signs.hpp), mipmapped down to 8 px a sign:
// each level averages 2 x 2 texels inside one sign's 256 px cell (never
// across two), colour weighted by alpha (no dark fringe round the cut-out).
bool View3D::loadSignAtlas() {
    Image img;
    if (!loadImage(signAtlasPng(), img) || img.channels != 4) {
        std::fprintf(stderr, "signs: can't read %s\n", signAtlasPng().c_str());
        return false;
    }
    uint32_t w = (uint32_t)img.w, h = (uint32_t)img.h;
    constexpr uint32_t kLevels = 6;  // 256 .. 8
    signAtlas_ = gpu_->texture(w, h, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, 1, SDL_GPU_SAMPLECOUNT_1, kLevels);
    if (!signAtlas_) return false;
    std::vector<float> m = img.px;
    std::vector<uint8_t> bytes;
    for (uint32_t level = 0; level < kLevels; ++level) {
        bytes.resize(m.size());
        for (size_t i = 0; i < m.size(); ++i) bytes[i] = (uint8_t)std::lround(std::clamp(m[i], 0.0f, 1.0f) * 255.0f);
        gpu_->uploadTexture(signAtlas_, bytes.data(), w, h, 4, 0, 0, 0, level);
        const uint32_t nw = w / 2, nh = h / 2;
        std::vector<float> d((size_t)nw * nh * 4);
        for (uint32_t y = 0; y < nh; ++y)
            for (uint32_t x = 0; x < nw; ++x) {
                float c[4] = {0, 0, 0, 0};
                for (int k = 0; k < 4; ++k) {
                    const float* p = &m[((size_t)(2 * y + (k >> 1)) * w + 2 * x + (k & 1)) * 4];
                    for (int q = 0; q < 3; ++q) c[q] += p[q] * p[3];
                    c[3] += p[3];
                }
                float* o = &d[((size_t)y * nw + x) * 4];
                for (int q = 0; q < 3; ++q) o[q] = c[3] > 0 ? c[q] / c[3] : 0.0f;
                o[3] = c[3] / 4;
            }
        m.swap(d);
        w = nw, h = nh;
    }
    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    si.max_lod = (float)(kLevels - 1);
    si.enable_anisotropy = true;
    si.max_anisotropy = 4.0f;
    signSampler_ = SDL_CreateGPUSampler(gpu_->device(), &si);
    return signSampler_ != nullptr;
}

bool View3D::init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples) {
    gpu_ = &gpu;
    terrainPipe_ = pipeline(gpu, "terrain.vert", "terrain.frag", 8, {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0}}, colorFormat, samples);
    terrainFastPipe_ = pipeline(gpu, "terrain.vert", "terrain.frag:NO_PORTALS", 8, {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0}},
                                colorFormat, samples);
    terrainWirePipe_ = pipeline(gpu, "terrain.vert", "terrain.frag", 8, {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0}}, colorFormat,
                                samples, true);
    waterPipe_ = pipeline(gpu, "water.vert", "water.frag", 8, {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0}}, colorFormat, samples,
                          false, true);
    waterWirePipe_ = pipeline(gpu, "water.vert", "water.frag", 8, {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0}}, colorFormat,
                              samples, true, true);
    // The water's reflections traced at half the resolution (into ssr_), before the water's own pass reads them.
    waterTracePipe_ = pipeline(gpu, "water.vert", "water.frag:TRACE", 8, {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0}},
                               SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, SDL_GPU_SAMPLECOUNT_1, false, false, false, true);
    motionPipe_ = pipeline(gpu, "motion.vert", "motion.frag", 24,
                           {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 12}},
                           SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, SDL_GPU_SAMPLECOUNT_1, false, false, false, true);
    // (the traffic's models: CarVertex, and their instances)
    const std::initializer_list<SDL_GPUVertexAttribute> trafficAt = {
        {0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0},  {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 12},
        {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, 16},  {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 20},
        {4, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 0},  {5, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 16},
        {6, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 32}, {7, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 48},
        {8, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 64}};
    trafficPipe_ = pipeline(gpu, "trafficmodel.vert", "road.frag:CAR", sizeof(CarVertex), trafficAt, colorFormat, samples, false, false, false,
                            false, sizeof(TrafficInst));
    {  // the driven car's model: lit as the roads (road.frag's CAR: its lights), its motion
        const std::initializer_list<SDL_GPUVertexAttribute> at = {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0},
                                                                  {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 12},
                                                                  {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, 16},
                                                                  {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 20}};
        carModelPipe_ = pipeline(gpu, "carmodel.vert", "road.frag:CAR", sizeof(CarVertex), at, colorFormat, samples);
        carReflPipe_ = pipeline(gpu, "carmodel.vert", "carrefl.frag", sizeof(CarVertex), at, colorFormat, samples, false, true);  // (see-through: over it)
        carModelMotionPipe_ = pipeline(gpu, "carmodel.vert:MOTION", "motion.frag", sizeof(CarVertex), at, SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT,
                                       SDL_GPU_SAMPLECOUNT_1, false, false, false, true);
    }
    trafficMotionPipe_ = pipeline(gpu, "trafficmodel.vert:MOTION", "motion.frag", sizeof(CarVertex), trafficAt,
                                  SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, SDL_GPU_SAMPLECOUNT_1, false, false, false, true, sizeof(TrafficInst));
    // (their shadows on the ground, moving with them)
    roadPipe_ = pipeline(gpu, "road.vert", "road.frag", kVtxBytes,
                         {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 12},
                          {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 16}}, colorFormat,
                         samples);
    roadWirePipe_ = pipeline(gpu, "road.vert", "road.frag", kVtxBytes,
                             {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 12},
                          {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 16}}, colorFormat,
                             samples, true);
    powerWirePipe_ = pipeline(gpu, "wire.vert", "wire.frag", sizeof(WireVtx),
                              {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 12},
                               {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 24}},
                              colorFormat, samples, false, true);  // (without it: no wires)
    signPipe_ = pipeline(gpu, "sign.vert", "sign.frag", sizeof(SignVtx),
                         {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_USHORT2_NORM, 12},
                          {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_BYTE4_NORM, 16}},
                         colorFormat, samples, false, false, true);
    lampPipe_ = pipeline(gpu, "lamp.vert", "lamp.frag", sizeof(LampVtx),
                         {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_BYTE4_NORM, 12},
                          {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 16}},
                         colorFormat, samples);  // (without it: the signals stay dark)
    if (signPipe_ && !loadSignAtlas()) SDL_ReleaseGPUGraphicsPipeline(gpu.device(), signPipe_), signPipe_ = nullptr;  // (without them: no sign panels)
    if (!terrainPipe_ || !roadPipe_ || !waterPipe_) return false;
    if (shadows.init(gpu)) {
        terrainShadowPipe_ = depthPipeline(gpu, "terrain.vert", "shadow.frag", 8, {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0}});
        trafficShadowPipe_ = depthPipeline(gpu, "trafficmodel.vert:SHADOW", "shadow.frag", sizeof(CarVertex),
                                           {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 12},
                                            {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, 16}, {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 20},
                                            {4, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 0}, {5, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 16},
                                            {6, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 32}, {7, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 48},
                                            {8, 1, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 64}},
                                           sizeof(TrafficInst));
        carModelShadowPipe_ = depthPipeline(gpu, "carmodel.vert:SHADOW", "shadow.frag", sizeof(CarVertex),
                                            {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 12},
                                             {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, 16}, {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 20}});
        roadShadowPipe_ = depthPipeline(gpu, "road.vert:SHADOW", "shadow.frag", kVtxBytes,
                                        {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 12},
                                         {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 16}});
        signShadowPipe_ = depthPipeline(gpu, "sign.vert:SHADOW", "shadow.frag", sizeof(SignVtx),
                                        {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_USHORT2_NORM, 12},
                                         {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_BYTE4_NORM, 16}});
    }
    grass.init(gpu, colorFormat, samples, kLayers, grassKind());  // (without it: no grass)
    crush_.init(gpu);
    flowers.init(gpu, colorFormat, samples, kLayers, flowerKind(), &grass);
    trees.init(gpu, colorFormat, samples);  // (without them: no trees)
    if (!sky.init(gpu, colorFormat, samples)) std::fprintf(stderr, "sky: not drawn (the clear colour instead)\n");
    grass.setShadowMap(shadows.binding(), sky.cloudShadow());
    flowers.setShadowMap(shadows.binding(), sky.cloudShadow());
    if (!water.init(gpu)) std::fprintf(stderr, "water: no wave texture\n");
    if (!rays.init(gpu, colorFormat)) std::fprintf(stderr, "light shafts: none\n");
    if (!ssao.init(gpu, colorFormat)) std::fprintf(stderr, "ambient occlusion: none\n");
    if (!windLines.init(gpu, colorFormat, samples)) std::fprintf(stderr, "wind lines: none\n");
    for (int s = trees.slots() - 1; s >= 0; --s) treeFreeSlots_.push_back(s);
    if (!loadGroundTextures()) groundTexture = false;
    makeCanopyTexture();
    grass.setGroundMean(grassMean_);
    SDL_GPUSamplerCreateInfo sc{};
    sc.min_filter = sc.mag_filter = SDL_GPU_FILTER_NEAREST;
    sc.address_mode_u = sc.address_mode_v = sc.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    nearest_ = SDL_CreateGPUSampler(gpu.device(), &sc);
    heights_ = gpu.texture(kTileRes, kTileRes, SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT, SDL_GPU_TEXTUREUSAGE_SAMPLER, kLayers);
    canopy_ = gpu.texture(kTileRes, kTileRes, SDL_GPU_TEXTUREFORMAT_R8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, kLayers);
    cover_ = gpu.texture(kCoverRes, kCoverRes, SDL_GPU_TEXTUREFORMAT_R8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, kLayers);
    slope_ = gpu.texture(kTileRes, kTileRes, SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT, SDL_GPU_TEXTUREUSAGE_SAMPLER, kLayers);
    {
        SDL_GPUSamplerCreateInfo si{};
        si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
        si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
        si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
        clampLinear_ = SDL_CreateGPUSampler(gpu.device(), &si);
    }
    for (int l = kLayers - 1; l >= 0; --l) freeLayers_.push_back(l);

    // Grid meshes: a whole node (32x32 cells) and a quadrant (16x16).
    auto grid = [&](int cells, SDL_GPUBuffer*& vb, SDL_GPUBuffer*& ib, uint32_t& count) {
        std::vector<float> v;
        for (int y = 0; y <= cells; ++y)
            for (int x = 0; x <= cells; ++x) { v.push_back((float)x); v.push_back((float)y); }
        std::vector<uint16_t> idx;
        for (int y = 0; y < cells; ++y)
            for (int x = 0; x < cells; ++x) {
                const uint16_t a = (uint16_t)(y * (cells + 1) + x), b = a + 1, c = a + (cells + 1), d = c + 1;
                idx.insert(idx.end(), {a, b, d, a, d, c});
            }
        vb = gpu.buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)(v.size() * 4));
        ib = gpu.buffer(SDL_GPU_BUFFERUSAGE_INDEX, (uint32_t)(idx.size() * 2));
        gpu.uploadBuffer(vb, v.data(), (uint32_t)(v.size() * 4));
        gpu.uploadBuffer(ib, idx.data(), (uint32_t)(idx.size() * 2));
        count = (uint32_t)idx.size();
    };
    grid(kGrid, halfVB_, halfIB_, halfIndices_);
    grid(kGrid / 2, quarterVB_, quarterIB_, quarterIndices_);
    grid(kWaterMesh, waterVB_, waterIB_, waterIndices_);
    grid(kWaterMesh / 2, waterHalfVB_, waterHalfIB_, waterHalfIndices_);
    return heights_ && nearest_;
}

void View3D::shutdown() {
    if (!gpu_) return;
    SDL_GPUDevice* d = gpu_->device();
    reset();
    flowers.shutdown();
    trees.shutdown();
    sky.shutdown();
    shadows.shutdown();
    water.shutdown();
    rays.shutdown();
    ssao.shutdown();
    windLines.shutdown();
    for (SDL_GPUGraphicsPipeline*& pp : {std::ref(terrainShadowPipe_), std::ref(roadShadowPipe_), std::ref(signShadowPipe_)})
        if (pp) SDL_ReleaseGPUGraphicsPipeline(d, pp), pp = nullptr;
    crush_.shutdown();
    grass.shutdown();
    for (SDL_GPUBuffer* b : {halfVB_, halfIB_, quarterVB_, quarterIB_, waterVB_, waterIB_, waterHalfVB_, waterHalfIB_})
        if (b) SDL_ReleaseGPUBuffer(d, b);
    if (heights_) SDL_ReleaseGPUTexture(d, heights_);
    if (canopy_) SDL_ReleaseGPUTexture(d, canopy_);
    canopy_ = nullptr;
    if (cover_) SDL_ReleaseGPUTexture(d, cover_);
    if (slope_) SDL_ReleaseGPUTexture(d, slope_);
    slope_ = nullptr;
    cover_ = nullptr;
    if (clampLinear_) SDL_ReleaseGPUSampler(d, clampLinear_);
    clampLinear_ = nullptr;
    for (SDL_GPUTexture* t : {grassDiff_, grassNrm_, canopyCol_, canopyNrm_})
        if (t) SDL_ReleaseGPUTexture(d, t);
    for (int k = 0; k < kSurfaces; ++k) {
        if (surfaceDiff_[k]) SDL_ReleaseGPUTexture(d, surfaceDiff_[k]);
        if (surfaceNrm_[k]) SDL_ReleaseGPUTexture(d, surfaceNrm_[k]);
        surfaceDiff_[k] = surfaceNrm_[k] = nullptr;
    }
    if (repeat_) SDL_ReleaseGPUSampler(d, repeat_);
    if (repeatPlain_) SDL_ReleaseGPUSampler(d, repeatPlain_);
    if (nearest_) SDL_ReleaseGPUSampler(d, nearest_);
    if (terrainPipe_) SDL_ReleaseGPUGraphicsPipeline(d, terrainPipe_);
    if (terrainFastPipe_) SDL_ReleaseGPUGraphicsPipeline(d, terrainFastPipe_);
    if (terrainWirePipe_) SDL_ReleaseGPUGraphicsPipeline(d, terrainWirePipe_);
    if (roadPipe_) SDL_ReleaseGPUGraphicsPipeline(d, roadPipe_);
    if (motionPipe_) SDL_ReleaseGPUGraphicsPipeline(d, motionPipe_), motionPipe_ = nullptr;
    if (carModelVb_) gpu_->releaseBuffer(carModelVb_), carModelVb_ = nullptr;
    for (SDL_GPUGraphicsPipeline** p : {&trafficPipe_, &trafficShadowPipe_, &trafficMotionPipe_, &carModelPipe_, &carModelShadowPipe_, &carModelMotionPipe_, &carReflPipe_})
        if (*p) SDL_ReleaseGPUGraphicsPipeline(d, *p), *p = nullptr;
    for (SDL_GPUBuffer** b : {&trafficMeshVb_, &trafficInstVb_})
        if (*b) gpu_->releaseBuffer(*b), *b = nullptr;
    if (motion_) SDL_ReleaseGPUTexture(d, motion_), motion_ = nullptr;
    if (motionVb_) gpu_->releaseBuffer(motionVb_), motionVb_ = nullptr;
    if (lampPipe_) SDL_ReleaseGPUGraphicsPipeline(d, lampPipe_);
    if (lanesMesh_.vb) gpu_->releaseBuffer(lanesMesh_.vb), lanesMesh_.vb = nullptr;
    if (arrowsMesh_.vb) gpu_->releaseBuffer(arrowsMesh_.vb), arrowsMesh_.vb = nullptr;
    if (solidsMesh_.vb) gpu_->releaseBuffer(solidsMesh_.vb), solidsMesh_.vb = nullptr;
    if (carMesh_.vb) gpu_->releaseBuffer(carMesh_.vb), carMesh_.vb = nullptr;
    if (roadWirePipe_) SDL_ReleaseGPUGraphicsPipeline(d, roadWirePipe_);
    if (waterPipe_) SDL_ReleaseGPUGraphicsPipeline(d, waterPipe_);
    if (waterWirePipe_) SDL_ReleaseGPUGraphicsPipeline(d, waterWirePipe_);
    if (waterTracePipe_) SDL_ReleaseGPUGraphicsPipeline(d, waterTracePipe_), waterTracePipe_ = nullptr;
    if (ssr_) SDL_ReleaseGPUTexture(d, ssr_), ssr_ = nullptr;
    if (powerWirePipe_) SDL_ReleaseGPUGraphicsPipeline(d, powerWirePipe_);
    if (signPipe_) SDL_ReleaseGPUGraphicsPipeline(d, signPipe_);
    if (signAtlas_) SDL_ReleaseGPUTexture(d, signAtlas_);
    if (signSampler_) SDL_ReleaseGPUSampler(d, signSampler_);
}

uint64_t View3D::roadSig(const Road& r) {
    // Fingerprint: everything that changes when a road is rerouted,
    // finalized, cut, re-profiled or gets lanes added (counts, not widths).
    uint64_t fp = hashCombine(r.pts.size(), r.finalized);
    if (!r.pts.empty()) {
        for (const V2& p : {r.pts.front(), r.pts.back()}) {
            uint64_t u[2];
            std::memcpy(u, &p, sizeof(u));
            fp = hashCombine(hashCombine(fp, u[0]), u[1]);
        }
    }
    uint32_t c[2];
    std::memcpy(&c[0], &r.cutStart, 4), std::memcpy(&c[1], &r.cutEnd, 4);
    fp = hashCombine(fp, ((uint64_t)c[0] << 32) | c[1]);
    fp = hashCombine(fp, r.under.size());
    if (!r.roadZ.empty())
        for (float z : {r.roadZ.front(), r.roadZ[r.roadZ.size() / 2], r.roadZ.back()}) {
            uint32_t u;
            std::memcpy(&u, &z, 4);
            fp = hashCombine(fp, u);
        }
    for (const auto& L : r.xs.side) {
        fp = hashCombine(fp, L.size());
        for (const Lane& l : L) fp = hashCombine(fp, ((uint64_t)l.kind << 32) | l.keys.size());
    }
    SigCache& c_ = sigs_[&r];
    const bool due = (frame_ + ((uintptr_t)&r >> 4)) % 32 == 0 && c_.checked != frame_;
    if (c_.used == 0 || c_.fp != fp || due) c_.fp = fp, c_.sig = signature(r), c_.checked = frame_;
    c_.used = frame_ ? frame_ : 1;
    return c_.sig;
}

void View3D::reset(bool terrain) {
    if (!gpu_) return;
    if (terrain) {
        ++gen_;
        tiles_.clear();
        requested_.clear();
        freeLayers_.clear();
        for (int l = kLayers - 1; l >= 0; --l) freeLayers_.push_back(l);
        treeCells_.clear();
        treeNat_.clear();
        treeRequested_.clear();
        treeFreeSlots_.clear();
        for (int s = trees.slots() - 1; s >= 0; --s) treeFreeSlots_.push_back(s);
    }
    for (auto& [k, m] : meshes_)
        gpu_->releaseBuffer(m.vb), gpu_->releaseBuffer(m.lampVb);
    meshes_.clear();
    if (!stamps_.empty() || !sites_.empty()) {
        stamps_.clear();
        sites_.clear();
        for (auto& [k, c] : physCells_) ++c.ver;
        for (auto& [k, t] : tiles_) t.stale = true;
        for (auto& [k, c] : treeCells_) c.stale = true;
        for (auto& [k, d] : treeRequested_) d = true;
    }
    stampsDirty_ = false;
    ++stampGen_;
    stampJobs_.clear();
    roadLods_.clear();
    for (auto& [k, rp] : props_) releaseProps(rp);
    props_.clear();
    stampsInflight_ = 0;
    polesInflight_ = 0;
}

const View3D::Tile* View3D::tile(int level, int64_t x, int64_t y) {
    const TileKey k{level, x, y};
    if (auto it = tiles_.find(k); it != tiles_.end()) {
        it->second.lastUsed = frame_;
        if (it->second.stale && !requested_.count(k)) {
            requested_[k] = false;
            want_.push_back(k);
        }
        return &it->second;
    }
    if (!requested_.count(k)) {
        requested_[k] = false;
        want_.push_back(k);
    }
    return nullptr;
}

bool View3D::seenOrCasts(const double planes[6][4], double x0, double y0, double z0, double x1, double y1, double z1) const {
    if (boxVisible((const double(*)[4])planes, x0, y0, z0, x1, y1, z1)) return true;
    if (!shadows.active()) return false;
    const double R = shadows.reach();
    if (boxDist2(x0, y0, z0, x1, y1, z1) > R * R) return false;
    const double* s = shadows.sweep();
    return boxVisible((const double(*)[4])planes, std::min(x0, x0 + s[0]), std::min(y0, y0 + s[1]), std::min(z0, z0 + s[2]),
                      std::max(x1, x1 + s[0]), std::max(y1, y1 + s[1]), std::max(z1, z1 + s[2]));
}

bool View3D::selectNode(int level, int64_t x, int64_t y, const double planes[6][4]) {
    const double S = nodeSize(level);
    const double x0 = x * S - cam.xy.x, y0 = y * S - cam.xy.y;
    const Tile* t = tile(level, x, y);
    const double z0 = (t ? t->zmin : -100.0) - cam.z, z1 = (t ? t->zmax : 3000.0) - cam.z;
    const double R = level == kTopLevel ? std::min(range(level), viewDistance) : range(level);
    if (boxDist2(x0, y0, z0, x0 + S, y0 + S, z1) > R * R) return false;
    if (!t) return true;  // still loading: leave a hole rather than guess
    if (!seenOrCasts(planes, x0, y0, z0, x0 + S, y0 + S, z1)) return true;
    const double Rc = level > 0 ? range(level - 1) : 0;
    if (level == 0 || boxDist2(x0, y0, z0, x0 + S, y0 + S, z1) > Rc * Rc) {
        nodes_.push_back({{level, x, y}, t->layer, x * S, y * S, S, level, -1, t->wet});
        return true;
    }
    // Finer detail only once all four children's heights are here.
    bool ready = true;
    for (int q = 0; q < 4; ++q) ready &= tile(level - 1, 2 * x + (q & 1), 2 * y + (q >> 1)) != nullptr;
    if (!ready) {
        nodes_.push_back({{level, x, y}, t->layer, x * S, y * S, S, level, -1, t->wet});
        return true;
    }
    for (int q = 0; q < 4; ++q)
        if (!selectNode(level - 1, 2 * x + (q & 1), 2 * y + (q >> 1), planes))
            nodes_.push_back({{level, x, y}, t->layer, x * S, y * S, S, level, q, t->wet});
    return true;
}

// The lane graph's mesh within 2.5 km of the camera: a ribbon along each
// lane (a little over the road) with arrows every 12 m in the direction of
// travel, splits and merges joined across, loose ends as posts (red: not
// where a road ends).
void View3D::buildLanesMesh() {
    std::vector<uint8_t> data;
    Builder B{data, cam.xy.x, cam.xy.y};
    constexpr double R = 2500.0;
    auto near = [&](const LP3& p) { return std::abs(p.x - cam.xy.x) < R && std::abs(p.y - cam.xy.y) < R; };
    const uint32_t cols[5] = {col(40, 120, 255), col(255, 210, 40), col(255, 130, 20), col(255, 170, 60), col(255, 170, 60)};
    auto at = [](const LanePath& L, double d) {
        size_t k = (size_t)(std::upper_bound(L.s.begin(), L.s.end(), (float)d) - L.s.begin());
        k = std::clamp<size_t>(k, 1, L.pts.size() - 1);
        const double t = std::clamp((d - L.s[k - 1]) / std::max(1e-6f, L.s[k] - L.s[k - 1]), 0.0, 1.0);
        const LP3 &a = L.pts[k - 1], &b = L.pts[k];
        return LP3{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
    };
    auto ribbon = [&](const LP3& a, const LP3& b, double w, double dz, uint32_t c) {
        const V2 d = normalize(V2{b.x - a.x, b.y - a.y}), n = V2{-d.y, d.x} * (0.5 * w);
        B.quad({a.x - n.x, a.y - n.y, a.z + dz}, {b.x - n.x, b.y - n.y, b.z + dz}, {b.x + n.x, b.y + n.y, b.z + dz}, {a.x + n.x, a.y + n.y, a.z + dz}, c);
    };
    for (const LanePath& L : lanes_.lanes) {
        if (L.pts.size() < 2) continue;
        const double dz = L.type == kLaneRoad ? 0.1 : 0.35;
        const uint32_t c = cols[L.type];
        for (size_t k = 0; k + 1 < L.pts.size(); ++k)
            if (near(L.pts[k])) ribbon(L.pts[k], L.pts[k + 1], 0.3, dz, c);
        for (double d = 6.0; d < L.length(); d += 12.0) {
            const LP3 p = at(L, d), q = at(L, std::min(L.length(), d + 0.5));
            if (!near(p)) continue;
            const V2 h = normalize(V2{q.x - p.x, q.y - p.y}), n{-h.y, h.x};
            B.tri({p.x + h.x * 1.2, p.y + h.y * 1.2, p.z + dz + 0.01}, {p.x - h.x * 0.6 + n.x * 0.6, p.y - h.y * 0.6 + n.y * 0.6, p.z + dz + 0.01},
                  {p.x - h.x * 0.6 - n.x * 0.6, p.y - h.y * 0.6 - n.y * 0.6, p.z + dz + 0.01}, shade(c, 0.7));
        }
        for (const LaneLink& k : L.out) {
            if (k.type == kLinkNext) continue;
            const LP3 a = at(L, k.at), b = at(lanes_.lanes[k.to], k.toAt);
            if (near(a)) ribbon(a, b, 0.25, 0.14, col(230, 60, 230));
        }
    }
    for (const auto& l : lanes_.loose) {
        if (!near(l.p)) continue;
        const double h = l.roadEnd ? 1.0 : 3.0, r = 0.2;
        const uint32_t c = l.roadEnd ? col(120, 30, 30) : col(255, 30, 30);
        const V2 cs[4] = {{-r, -r}, {r, -r}, {r, r}, {-r, r}};
        for (int e = 0; e < 4; ++e) {
            const V2 a = cs[e], b = cs[(e + 1) % 4];
            B.quad({l.p.x + a.x, l.p.y + a.y, l.p.z}, {l.p.x + b.x, l.p.y + b.y, l.p.z}, {l.p.x + b.x, l.p.y + b.y, l.p.z + h},
                   {l.p.x + a.x, l.p.y + a.y, l.p.z + h}, c);
        }
    }
    if (lanesMesh_.vb) gpu_->releaseBuffer(lanesMesh_.vb), lanesMesh_.vb = nullptr;
    lanesMesh_.count = (uint32_t)(data.size() / kVtxBytes);
    if (!lanesMesh_.count) return;
    lanesMesh_.vb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)data.size());
    gpu_->uploadBuffer(lanesMesh_.vb, data.data(), (uint32_t)data.size());
    lanesMesh_.ox = B.ox, lanesMesh_.oy = B.oy;
    lanesMesh_.bounds = Box{{cam.xy.x - R, cam.xy.y - R}, {cam.xy.x + R, cam.xy.y + R}};
    lanesMesh_.zmin = -1000, lanesMesh_.zmax = 9000;
}

// Turn arrows on the lanes coming up to junctions, within 1.5 km of the
// camera: each lane that ends at a junction with turn paths gets one arrow
// (its turns: left, straight on, right, together) ending 5 m short of the
// mouth, drawn stretched 2.5x along the lane (as painted: it's seen at a
// grazing angle). Only where they're painted: turn bays, and the lanes of
// approaches at signals or stop lines with more than one lane (two or more,
// or a bay beside); not single-lane approaches, roundabouts, nor the
// through lanes of a road passing a side road.
void View3D::buildArrowsMesh() {
    std::vector<uint8_t> data;
    Builder B{data, cam.xy.x, cam.xy.y};
    B.mat = kMatPaint;
    constexpr double R = 1500.0, kStretch = 2.5, kShort = 5.0, kLong = 2.4 * kStretch;
    const uint32_t white = col(235, 235, 235);
    // Each road lane's turns (bit 0 left, 1 straight, 2 right), what they wait for, its junction.
    struct Approach { uint8_t turns = 0, wait = kWaitNone; int ix = -1; };
    std::vector<Approach> ap(lanes_.lanes.size());
    for (const LanePath& t : lanes_.lanes)
        if (t.type == kLaneTurn && t.src >= 0 && t.src < (int)ap.size()) {
            Approach& a = ap[t.src];
            a.turns |= t.turn > 0 ? 1 : t.turn == 0 ? 2 : 4;
            a.wait = std::max(a.wait, t.wait), a.ix = t.ix;
        }
    // (how many lanes come up to each junction side by side: per junction, road and side)
    // (and how many of them are turn bays)
    std::map<std::tuple<int, uint64_t, int>, int> width, bays;
    for (size_t i = 0; i < ap.size(); ++i)
        if (ap[i].turns) ++(lanes_.lanes[i].bay ? bays : width)[{ap[i].ix, EdgeKeyHash{}(lanes_.lanes[i].road), lanes_.lanes[i].side}];
    auto at = [](const LanePath& L, double d, V2& h) {
        size_t k = (size_t)(std::upper_bound(L.s.begin(), L.s.end(), (float)d) - L.s.begin());
        k = std::clamp<size_t>(k, 1, L.pts.size() - 1);
        const double t = std::clamp((d - L.s[k - 1]) / std::max(1e-6f, L.s[k] - L.s[k - 1]), 0.0, 1.0);
        const LP3 &a = L.pts[k - 1], &b = L.pts[k];
        h = normalize(V2{b.x - a.x, b.y - a.y});
        return LP3{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
    };
    for (size_t i = 0; i < ap.size(); ++i) {
        const Approach& a = ap[i];
        const LanePath& L = lanes_.lanes[i];
        if (!a.turns || L.type != kLaneRoad || L.pts.size() < 2 || L.length() < kShort + kLong + 2.0) continue;
        const std::tuple<int, uint64_t, int> key{a.ix, EdgeKeyHash{}(L.road), L.side};
        const bool wide = width[key] >= 2 || bays[key] > 0;  // (a single lane doing everything: nothing to show)
        if (!(L.bay || ((a.wait == kWaitSignal || a.wait == kWaitStop) && wide))) continue;
        const LP3& e = L.pts.back();
        if (std::abs(e.x - cam.xy.x) > R || std::abs(e.y - cam.xy.y) > R) continue;
        const double base = L.length() - kShort - kLong;
        // (u along the lane in the arrow's own units, stretched; v across, m, + left)
        auto P = [&](double u, double v) {
            V2 h;
            const LP3 c = at(L, base + u * kStretch, h);
            return P3{c.x - h.y * v, c.y + h.x * v, c.z + 0.03};
        };
        auto quad = [&](V2 p, V2 q, V2 r, V2 s) { B.quad(P(p.x, p.y), P(q.x, q.y), P(r.x, r.y), P(s.x, s.y), white); };
        auto head = [&](V2 o, V2 d) {  // a head at o pointing d (unit)
            const V2 n{-d.y, d.x};
            const P3 t = P(o.x + d.x * 0.6, o.y + d.y * 0.6), l = P(o.x + n.x * 0.5, o.y + n.y * 0.5), r = P(o.x - n.x * 0.5, o.y - n.y * 0.5);
            B.tri(t, l, r, white);
        };
        constexpr double w = 0.15;  // the shaft's half width
        const bool straight = a.turns & 2;
        const double stem = straight ? 1.8 : 1.0;
        quad({0, -w}, {stem, -w}, {stem, w}, {0, w});
        if (straight) head({1.8, 0}, {1, 0});
        for (int sgn : {1, -1}) {  // the turns: a quarter circle off the stem, then the head pointing across
            if (!(a.turns & (sgn > 0 ? 1 : 4))) continue;
            constexpr double r = 0.5, u0 = 0.9;
            constexpr int n = 6;
            for (int k = 0; k < n; ++k) {
                const double t0 = M_PI / 2 * k / n, t1 = M_PI / 2 * (k + 1) / n;
                // (centre at (u0, sgn r); the path from (u0, 0) heading +u to (u0 + r, sgn r) heading sgn v)
                auto pt = [&](double t, double off) {
                    const double rr = r - off * sgn;
                    return V2{u0 + rr * std::sin(t), sgn * (r - rr * std::cos(t))};
                };
                quad(pt(t0, -w), pt(t1, -w), pt(t1, w), pt(t0, w));
            }
            head({u0 + r, sgn * r}, {0, (double)sgn});
        }
    }
    if (arrowsMesh_.vb) gpu_->releaseBuffer(arrowsMesh_.vb), arrowsMesh_.vb = nullptr;
    arrowsMesh_.count = (uint32_t)(data.size() / kVtxBytes);
    if (!arrowsMesh_.count) return;
    arrowsMesh_.vb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)data.size());
    gpu_->uploadBuffer(arrowsMesh_.vb, data.data(), (uint32_t)data.size());
    arrowsMesh_.ox = B.ox, arrowsMesh_.oy = B.oy;
    arrowsMesh_.bounds = Box{{cam.xy.x - R - 100, cam.xy.y - R - 100}, {cam.xy.x + R + 100, cam.xy.y + R + 100}};
    arrowsMesh_.zmin = -1000, arrowsMesh_.zmax = 9000;
}

void View3D::update(const Terrain& T, Workers& workers, uint64_t frame, double aspect, const std::vector<RoadRef>& roads,
                    const std::vector<Intersection>& intersections) {
    T_ = &T;
    workers_ = &workers;
    frame_ = frame;

    // Camera: view (rotation only; everything is camera-relative) and an
    // infinite reversed-Z projection.
    // (In the cockpit: the camera at the driver's eyes, where the car is
    // drawn this frame, turned and rolled with it, the head's motion on top.)
    double roll = 0;
    nearZ_ = 0.5;
    {
        PartPose pp[5];
        if (cockpit && cabin_.ok && carModelOk_ && phys_ && phys_->carPoses(pp)) {
            const PartPose& B = pp[0];
            auto toWorld = [&](const double p[3], double o[3]) {
                for (int r = 0; r < 3; ++r) o[r] = B.r[r * 3] * p[0] + B.r[r * 3 + 1] * p[1] + B.r[r * 3 + 2] * p[2];
            };
            const double e[3] = {cabin_.eye[0] + cockpitHead[0], cabin_.eye[1] + cockpitHead[1], cabin_.eye[2] + cockpitHead[2]};
            const double down = 0.10 + cockpitHead[3];  // (looking a little down the road, over the bonnet)
            const double fm[3] = {0, -std::sin(down), std::cos(down)}, um[3] = {0, std::cos(down), std::sin(down)};
            double ew[3], fw[3], uw[3];
            toWorld(e, ew), toWorld(fm, fw), toWorld(um, uw);
            cam.xy = {ew[0] + B.t[0], ew[1] + B.t[1]}, cam.z = ew[2] + B.t[2];
            cam.yaw = std::atan2(fw[1], fw[0]), cam.pitch = std::asin(std::clamp(fw[2], -1.0, 1.0));
            // (the roll: the car's up against the level camera's, about the view)
            const double cp0 = std::cos(cam.pitch), sp0 = std::sin(cam.pitch), cy0 = std::cos(cam.yaw), sy0 = std::sin(cam.yaw);
            const double r0[3] = {sy0, -cy0, 0}, u0[3] = {-sp0 * cy0, -sp0 * sy0, cp0};
            roll = std::atan2(uw[0] * r0[0] + uw[1] * r0[1] + uw[2] * r0[2], uw[0] * u0[0] + uw[1] * u0[1] + uw[2] * u0[2]) + cockpitHead[4];
            nearZ_ = 0.04;  // (the wheel's ~0.5 m off)
        }
    }
    const double cp = std::cos(cam.pitch), sp = std::sin(cam.pitch), cy = std::cos(cam.yaw), sy = std::sin(cam.yaw);
    const double f[3] = {cp * cy, cp * sy, sp};
    double r[3] = {f[1], -f[0], 0};  // forward x up
    const double rl = std::sqrt(r[0] * r[0] + r[1] * r[1]);
    r[0] /= rl;
    r[1] /= rl;
    double u[3] = {r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]};
    if (roll != 0) {
        const double c = std::cos(roll), s = std::sin(roll);
        for (int k = 0; k < 3; ++k) {
            const double rk = r[k], uk = u[k];
            r[k] = rk * c - uk * s, u[k] = uk * c + rk * s;
        }
    }
    const double near = nearZ_, fy = 1.0 / std::tan(cam.fovY * 0.5), fx = fy / aspect;
    // Row-major view-projection: rows of P * V.
    double M[4][4] = {
        {fx * r[0], fx * r[1], fx * r[2], 0},
        {fy * u[0], fy * u[1], fy * u[2], 0},
        {0, 0, 0, near},
        {f[0], f[1], f[2], 0},  // w = -z_view = forward distance
    };
    for (int c = 0; c < 4; ++c)
        for (int rr = 0; rr < 4; ++rr) viewProjFlat_[c * 4 + rr] = (float)M[rr][c];
    for (int c = 0; c < 4; ++c) M[0][c] += jitter[0] * M[3][c], M[1][c] += jitter[1] * M[3][c];  // (x, y moved by the offset times w)
    for (int c = 0; c < 4; ++c)
        for (int rr = 0; rr < 4; ++rr) viewProj_[c * 4 + rr] = (float)M[rr][c];
    for (int k = 0; k < 3; ++k) skyF_[k] = f[k], skyR_[k] = r[k] / fx, skyU_[k] = u[k] / fy;
    aspect_ = aspect;
    {
        const uint64_t now = SDL_GetTicks();
        const double dt = skyTicks_ ? std::min(0.25, (now - skyTicks_) / 1000.0) : 0.0;
        skyTicks_ = now;
        sky.update(dt, cam.z, grass.p.windDirDeg * 3.14159265358979 / 180.0);
        const double wa = grass.p.windDirDeg * 3.14159265358979 / 180.0;
        const float wdir[2] = {(float)std::cos(wa), (float)std::sin(wa)};
        windLines.update(cam.xy.x, cam.xy.y, cam.z, f, wdir, grass.p.wind, dt);
    }
    shadows.update(f, r, u, cam.fovY, aspect, sky.sun(), cam.xy.x, cam.xy.y, cam.z);
    {  // (on the driven car's front lights, where it is this frame; else the camera's)
        PartPose pp[5];
        if (carModelOk_ && phys_ && phys_->carPoses(pp)) {
            double L[Headlights::kLamps][3], f[3];
            for (int k = 0; k < Headlights::kLamps; ++k) {
                const float* l = carModel_.lamps[k];
                for (int r = 0; r < 3; ++r) L[k][r] = pp[0].r[r * 3] * l[0] + pp[0].r[r * 3 + 1] * l[1] + pp[0].r[r * 3 + 2] * l[2] + pp[0].t[r];
                L[k][0] -= cam.xy.x, L[k][1] -= cam.xy.y, L[k][2] -= cam.z;
            }
            for (int r = 0; r < 3; ++r) f[r] = pp[0].r[r * 3 + 2];  // (its z: forward)
            headlights.carry(L, f);
        } else
            headlights.letGo();
    }
    headlights.update(cam.yaw, shadows.active(), sky.sun()[2], carModelOk_ && phys_ && phys_->hasCar() ? std::clamp(carTunnel_ * 3.0, 0.0, 1.0) : 0.0);  // (their maps only while the sun's aren't: drawn into its texture)
    if (headlights.shadowed()) shadows.invalidate();
    {
        const double none[3] = {0, 0, 0};
        trees.setShadows(shadows.binding(), sky.cloudShadow(), shadows.active() ? shadows.sweep() : none, shadows.active() ? shadows.reach() : 0.0);
        trees.setNearList(headlights.shadowed() ? headlights.p.range + 10.0f : 0.0f);  // (+ a crown's width)
    }
    double planes[6][4];
    for (int k = 0; k < 4; ++k) {
        planes[0][k] = M[3][k] + M[0][k];
        planes[1][k] = M[3][k] - M[0][k];
        planes[2][k] = M[3][k] + M[1][k];
        planes[3][k] = M[3][k] - M[1][k];
        planes[4][k] = M[3][k] - M[2][k];  // in front of the near plane
        planes[5][k] = 0;
    }

    // --- terrain tiles that finished
    {
        std::vector<TileResult> done;
        {
            std::lock_guard lk(mx_);
            done.swap(done_);
        }
        for (TileResult& t : done) {
            --tilesInflight_;
            if (t.gen != gen_) continue;
            bool dirty = false;  // a stamp landed on it while it was being made
            if (auto rq = requested_.find(t.key); rq != requested_.end()) {
                dirty = rq->second;
                requested_.erase(rq);
            }
            int layer = -1;
            if (auto ex = tiles_.find(t.key); ex != tiles_.end()) {
                layer = ex->second.layer;
            } else if (!freeLayers_.empty()) {
                layer = freeLayers_.back();
                freeLayers_.pop_back();
            } else {  // evict the least recently used tile not drawn this frame
                auto lru = tiles_.end();
                for (auto it = tiles_.begin(); it != tiles_.end(); ++it)
                    if (it->second.lastUsed + 1 < frame_ && (lru == tiles_.end() || it->second.lastUsed < lru->second.lastUsed)) lru = it;
                if (lru == tiles_.end()) continue;
                layer = lru->second.layer;
                requested_.erase(lru->first);
                tiles_.erase(lru);
            }
            std::vector<float> texels(t.h.size() * 4);  // (height, forest, detail, -)
            for (size_t q = 0; q < t.h.size(); ++q) {
                texels[4 * q] = t.h[q];
                texels[4 * q + 1] = t.forest[q];
                texels[4 * q + 2] = t.flow.empty() ? 0.0f : t.flow[q];  // a river's flow (packed, see the tile build)
                texels[4 * q + 3] = t.water[q];
            }
            gpu_->uploadTexture(heights_, texels.data(), kTileRes, kTileRes, 16, (uint32_t)layer);
            if (!t.grass.empty()) grass.uploadMask((uint32_t)layer, t.grass);
            if (canopy_ && t.canopy.size() == (size_t)kTileRes * kTileRes) gpu_->uploadTexture(canopy_, t.canopy.data(), kTileRes, kTileRes, 1, (uint32_t)layer);
            if (slope_ && t.slope.size() == (size_t)kTileRes * kTileRes * 2) gpu_->uploadTexture(slope_, t.slope.data(), kTileRes, kTileRes, 4, (uint32_t)layer);
            if (cover_) {  // (none: zeros, over whatever the layer held)
                static const std::vector<uint8_t> none((size_t)kCoverRes * kCoverRes, 0);
                const bool has = t.cover.size() == none.size();
                gpu_->uploadTexture(cover_, has ? t.cover.data() : none.data(), kCoverRes, kCoverRes, 1, (uint32_t)layer);
            }
            tiles_[t.key] = {layer, t.zmin, t.zmax, frame_, dirty, t.wet};
        }
    }

    // --- grading sites that finished
    {
        std::vector<std::pair<uint64_t, std::shared_ptr<const Site>>> done;
        {
            std::lock_guard lk(mx_);
            done.swap(sitesDone_);
        }
        for (auto& [k, site] : done) {
            --sitesInflight_;
            auto it = sites_.find(k);
            if (it == sites_.end()) continue;
            it->second.site = std::move(site);
            markStale(it->second.box);
        }
    }

    // --- road meshes
    drawList_.clear();
    wireList_.clear();
    signList_.clear();
    meshesWanted_ = 0;
    roadsDrawn_ = 0;
    roadTris_ = bridgeTris_ = 0;
    // Meshes are built here, on the frame: at most 16, and none started
    // once 6 ms have gone on them (the rest wait for the next frames).
    int built = 0;
    const auto buildStart = std::chrono::steady_clock::now();
    auto canBuild = [&] {
        return built == 0 || (built < 16 && std::chrono::steady_clock::now() - buildStart < std::chrono::milliseconds(6));
    };
    const double rd2 = roadDistance * roadDistance;
    // Stamps done on the workers.
    {
        std::vector<StampDone> done;
        {
            std::lock_guard lk(mx_);
            done.swap(stampDone_);
        }
        for (StampDone& d : done) {
            if (d.gen != stampGen_) continue;
            --stampsInflight_;
            auto it = stampJobs_.find(d.key);
            if (it != stampJobs_.end() && it->second.sig == d.sig && !it->second.done) it->second.st = std::move(d.st), it->second.done = true;
        }
        for (auto it = stampJobs_.begin(); it != stampJobs_.end();)  // (ones nobody came back for)
            it = it->second.done && frame_ - it->second.frame > 600 ? stampJobs_.erase(it) : std::next(it);
        std::vector<PoleDone> pd;
        {
            std::lock_guard lk(mx_);
            pd.swap(poleDone_);
        }
        for (PoleDone& d : pd) {
            if (d.gen != stampGen_) continue;
            --polesInflight_;
            auto it = roadLods_.find(d.key);
            if (it != roadLods_.end() && it->second.poleJob == d.sig) it->second.poles = std::move(d.poles), it->second.fences = std::move(d.fences), it->second.poleSig = d.sig;
        }
    }
    {  // the set of roads (for each utility line's near roads)
        uint64_t v = roads.size();
        for (const RoadRef& rr : roads) v += rr.road->finalized;
        roadsVer_ = v;
    }
    const int stampCap = (int)workers.size() * 2;
    // stamp: makes the job (copying what it needs) that computes the stamp on a worker.
    auto consider = [&](uint64_t key, auto&& sig, auto&& build, auto&& stamp, const Box& bounds, double zmin, double zmax) {
        const double x0 = bounds.lo.x - cam.xy.x, y0 = bounds.lo.y - cam.xy.y, x1 = bounds.hi.x - cam.xy.x, y1 = bounds.hi.y - cam.xy.y;
        if (boxDist2(x0, y0, 0, x1, y1, 0) > rd2) return;
        Mesh& m = meshes_[key];
        m.lastSeen = frame_;
        const uint64_t s = sig();
        if (m.sig != s || !m.vb) {
            auto jt = stampJobs_.find(key);
            const bool ready = jt != stampJobs_.end() && jt->second.sig == s && jt->second.done;
            if (!ready && (jt == stampJobs_.end() || jt->second.sig != s) && stampsInflight_ < stampCap) {
                StampJob& j = stampJobs_[key];
                j = StampJob{s, nullptr, false, frame_};
                ++stampsInflight_;
                workers.submit([this, key, s, gen = stampGen_, job = stamp()] {
                    StampDone d{key, gen, s, job()};
                    std::lock_guard lk(mx_);
                    stampDone_.push_back(std::move(d));
                });
            }
            if (ready && canBuild()) {
                std::vector<uint8_t> data, lamps;
                m.ox = bounds.lo.x;
                m.oy = bounds.lo.y;
                Builder B{data, m.ox, m.oy};
                B.lamps = &lamps;
                std::vector<Builder::Solid> sol;
                if (physOn) B.solids = &sol;
                std::shared_ptr<Stamp> st = std::move(jt->second.st);
                stampJobs_.erase(jt);
                build(B, *st);
                setSolids(key, std::move(sol));
                gpu_->releaseBuffer(m.vb);
                m.vb = nullptr;
                m.count = (uint32_t)(data.size() / kVtxBytes);
                if (m.count) {
                    m.vb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)data.size());
                    gpu_->uploadBuffer(m.vb, data.data(), (uint32_t)data.size());
                }
                gpu_->releaseBuffer(m.lampVb);
                m.lampVb = nullptr;
                m.lampCount = (uint32_t)(lamps.size() / sizeof(LampVtx));
                if (m.lampCount) {
                    m.lampVb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)lamps.size());
                    gpu_->uploadBuffer(m.lampVb, lamps.data(), (uint32_t)lamps.size());
                }
                setStamp(key, std::move(st));
                m.bridgeTris = (uint32_t)(B.bridgeVerts / 3);
                m.sig = s;
                m.bounds = bounds;
                m.zmin = zmin;
                m.zmax = zmax;
                ++built;
            } else {
                ++meshesWanted_;
            }
        }
        if (m.vb && seenOrCasts(planes, x0, y0, m.zmin - 60 - cam.z, x1, y1, m.zmax + 5 - cam.z)) {
            drawList_.push_back(&m);
            ++roadsDrawn_;
            bridgeTris_ += m.bridgeTris, roadTris_ += m.count / 3 - m.bridgeTris;
        }
    };
    // Stretches of road under junction surfaces (not drawn as road).
    std::unordered_map<EdgeKey, Claims, EdgeKeyHash> claims;
    for (const Intersection& ix : intersections)
        for (const IxLegGeom& g : ix.legs) claims[g.key].push_back({g.claim0, g.claim1});
    static const Claims noClaims;
    // Ramp gores (recomputed when the road set changes).
    {
        uint64_t h = roads.size();
        for (const RoadRef& rr : roads)
            h = hashCombine(h, roadSig(*rr.road) ^ (uint64_t)(uintptr_t)rr.road);
        if (h != goresSig_) {
            std::vector<const Road*> rs;
            for (const RoadRef& rr : roads) rs.push_back(rr.road);
            gores_ = std::getenv("RG_NO_GORES") ? std::vector<Gore>{} : branchGores(rs);
            if (std::getenv("RG_DEBUG_CUTS"))
                for (const Road* r : rs)
                    if (r->finalized && (r->cutStart > 0 || r->cutEnd > 0)) {
                        size_t i0, i1;
                        drawRange(*r, i0, i1);
                        const Pose a = r->align.at(i0 * r->step), b = r->align.at(i1 * r->step);
                        std::printf("cut road ends (%.1f,%.1f) (%.1f,%.1f) lanes %d/%d lw %.2f div %d\n", a.p.x, a.p.y, b.p.x, b.p.y,
                                    r->xs.count(0, LaneKind::Driving), r->xs.count(1, LaneKind::Driving), r->xs.laneWidth(), (int)r->xs.divided());
                    }
            if (const char* ne = std::getenv("RG_DEBUG_NEAR")) {
                double qx = 0, qy = 0;
                std::sscanf(ne, "%lf,%lf", &qx, &qy);
                for (const Road* r : rs) {
                    if (!r->finalized || r->pts.size() < 2) continue;
                    size_t i0, i1;
                    drawRange(*r, i0, i1);
                    const V2 a = r->align.at(i0 * r->step).p, b = r->align.at(i1 * r->step).p;
                    if (dist(a, V2{qx, qy}) < 80 || dist(b, V2{qx, qy}) < 80) {
                        for (const GoreSpan& g : goreSpans(*r, gores_)) std::printf("  span L %.0f [%.1f %.1f] side %d\n", r->align.length, g.s0, g.s1, g.side);
                        for (const Gore& g : gores_)
                            if (g.a == r || g.b == r)
                                std::printf("  gore a %s tip %.1f end %.1f aSide %d aEdge %d | b %s [%.1f %.1f] bEdge %d\n",
                                            g.a == r ? "me" : "other", g.aTip, g.aEnd, g.aSide, g.aEdge, g.b == r ? "me" : "other", g.b0, g.b1, g.bEdge);
                    }
                    if (dist(a, V2{qx, qy}) < 80 || dist(b, V2{qx, qy}) < 80)
                        std::printf("near: %s cls %d ramp %d L %.0f drawn (%.1f,%.1f)-(%.1f,%.1f) lanes at ends %d/%d, %d/%d, paved %.1f+%.1f / %.1f+%.1f\n",
                                    r->xs.oneWay() ? "oneway" : "twoway", (int)r->roadClass, (int)r->isRamp, r->align.length, a.x, a.y, b.x, b.y,
                                    r->xs.lanesAt(0, i0 * r->step), r->xs.lanesAt(1, i0 * r->step), r->xs.lanesAt(0, i1 * r->step),
                                    r->xs.lanesAt(1, i1 * r->step), r->xs.pavedEdge(1, i0 * r->step), r->xs.pavedEdge(0, i0 * r->step),
                                    r->xs.pavedEdge(1, i1 * r->step), r->xs.pavedEdge(0, i1 * r->step));
                }
            }
            if (std::getenv("RG_DEBUG_RAMPENDS"))
                for (const Road* r : rs)
                    if (r->finalized && r->isRamp) {
                        const Pose a = r->align.at(0), b = r->align.at(r->align.length);
                        std::printf("ramp ends (%.1f,%.1f) (%.1f,%.1f) lanes %d/%d lw %.2f\n", a.p.x, a.p.y, b.p.x, b.p.y,
                                    r->xs.lanesAt(0, 0.5), r->xs.lanesAt(0, r->align.length - 0.5), r->xs.laneWidth());
                    }
            if (std::getenv("RG_DEBUG_GORES"))
                for (const Gore& g : gores_)
                    std::printf("gore tip (%.0f,%.0f) len %.0f a:%s side %d edge %d  b:%s side %d edge %d\n",
                                g.a->align.at(g.aTip).p.x, g.a->align.at(g.aTip).p.y, std::abs(g.aEnd - g.aTip),
                                g.a->isRamp ? "ramp" : g.a->roadClass == kFreeway ? "fwy" : "road", g.aSide, g.aEdge,
                                g.b->isRamp ? "ramp" : g.b->roadClass == kFreeway ? "fwy" : "road", g.bSide, g.bEdge);
            goresSig_ = h;
            portals_.clear();
            tunnelSegs_.clear();
            for (const Road* r : rs) {
                if (!r->finalized || r->roadZ.size() != r->pts.size()) continue;
                const size_t n = r->kind.size();
                for (size_t k = 0; k + 1 < n; ++k) {  // (a tunnel's samples, and the step out to each mouth)
                    if (r->kind[k] != kTunnel && r->kind[k + 1] != kTunnel) continue;
                    auto mid = [&](size_t i, double& z, double& hw) {
                        const double s = i * r->step;
                        const Sta q = staAt(*r, s);
                        const double EL = r->xs.pavedEdge(1, s), ER = -r->xs.pavedEdge(0, s), m = 0.5 * (EL + ER);
                        z = q.z - q.bank * m, hw = 0.5 * (EL - ER) + 2.0;
                        return q.p + q.n * m;
                    };
                    TunnelSeg sg;
                    double ha, hb;
                    sg.a = mid(k, sg.za, ha), sg.b = mid(k + 1, sg.zb, hb), sg.hw = std::max(ha, hb);
                    tunnelSegs_.push_back(sg);
                }
                for (size_t k = 0; k + 1 < n; ++k) {
                    const bool in = r->kind[k] == kGround && r->kind[k + 1] == kTunnel, out = r->kind[k] == kTunnel && r->kind[k + 1] == kGround;
                    if (!in && !out) continue;
                    // The face: 0.3 m past the last ground sample (as the headwall).
                    const double s = in ? k * r->step + 0.3 : (k + 1) * r->step - 0.3;
                    const Sta q = staAt(*r, s);
                    const double EL = r->xs.pavedEdge(1, s), ER = -r->xs.pavedEdge(0, s), mid = 0.5 * (EL + ER);
                    const V2 t{q.n.y, -q.n.x};
                    const TunnelShape tsh = tunnelShape(r->roadClass == kCountry && !r->isRamp ? kCountry : kHighway);
                    const double hw = 0.5 * (EL - ER) + tsh.side;
                    // The road's grade into the tunnel and its bank (rise per m to
                    // the left of that direction), so the cut-out follows the tube.
                    const double ds = in ? 6.0 : -6.0, zc = q.z - q.bank * mid;
                    const Sta q2 = staAt(*r, std::clamp(s + ds, 0.0, (double)(n - 1) * r->step));
                    const double grade = (q2.z - q2.bank * mid - zc) / 6.0, bank = in ? -q.bank : q.bank;
                    portals_.push_back({q.p + q.n * mid, in ? t : t * -1.0, zc + tsh.roof(hw) + 0.2, hw + 0.15, tsh.riseFor(hw), tsh.wall + 0.3, grade, bank});
                }
            }
        }
    }
    {
        uint64_t h = intersections.size();
        for (const Intersection& ix : intersections) h = hashCombine(h, ix.legs.size() * 2 + ix.control);
        if (h != signLegsSig_) {
            signLegsSig_ = h;
            signLegs_.clear();
            for (const Intersection& ix : intersections)
                for (const IxLegGeom& g : ix.legs) {
                    SignLeg l{g, ix.control, ix.family, {}};
                    for (const IxLegGeom& o : ix.legs)
                        if (!(o.key == g.key)) l.others.push_back(o.dir);
                    signLegs_[g.key].push_back(std::move(l));
                }
            if (std::getenv("RG_SIGNS"))  // (debugging: the junctions with signs of their own)
                for (const Intersection& ix : intersections)
                    if (ix.control == kCtlSignals || ix.family == kIxRoundabout || std::any_of(ix.legs.begin(), ix.legs.end(), [](auto& g) { return g.oneWay == 1; }))
                        std::printf("junction at %.0f %.0f: %s\n", ix.pos.x, ix.pos.y,
                                    ix.control == kCtlSignals ? "signals" : ix.family == kIxRoundabout ? "roundabout" : "exit ramp end");
        }
    }
    {
        const uint64_t h = hashCombine(goresSig_, signLegsSig_ ^ (uint64_t)roads.size() * 0x9E37);
        if (h != exitsSig_) exitsSig_ = h, exits_ = freewayExits(roads, intersections);
    }
    if (physOn) updatePhysics(T, workers, cam.xy, roads, intersections);
    // The lane graph, for checking (rebuilt when the roads or junctions
    // change, at most every 30 frames), and its mesh round the camera.
    simClock_ += simDt;  // (traffic and the signals' lamps run on it)
    if (showLanes || traffic.on || laneArrows) {
        uint64_t h = hashCombine(goresSig_, roads.size());
        for (const RoadRef& rr : roads) h = hashCombine(h, rr.key * 2 + (rr.road->finalized ? 1 : 0));
        for (const Intersection& ix : intersections)
            h = hashCombine(h, (uint64_t)std::llround(ix.pos.x * 10) ^ ((uint64_t)std::llround(ix.pos.y * 10) << 20) ^ ix.legs.size());
        // (On a worker, from copies of the roads: each copied again only when it changes.)
        // (and the junctions' pads, as their stamps come in: the paths lie on them)
        std::vector<std::shared_ptr<const Stamp>> pads(intersections.size());
        for (size_t k = 0; k < intersections.size(); ++k)
            if (auto it = stamps_.find((1ull << 62) | k); it != stamps_.end()) pads[k] = it->second, h = hashCombine(h, it->second->serial);
        lanesWant_ = h;
        if (h != lanesSig_ && !lanesInflight_ && frame_ >= lanesBuilt_ + 30) {
            std::vector<std::shared_ptr<const Road>> rs;
            for (const RoadRef& rr : roads) {
                if (!rr.road->finalized) continue;
                auto& c = laneRoads_[rr.key];
                const uint64_t sg = roadSig(*rr.road);
                if (!c.second || c.first != sg) c = {sg, std::make_shared<const Road>(*rr.road)};
                rs.push_back(c.second);
            }
            lanesSig_ = h, lanesBuilt_ = frame_, lanesInflight_ = true;
            workers.submit([this, rs = std::move(rs), ixs = intersections, pads = std::move(pads)] {
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<const Road*> ptrs;
                for (const auto& r : rs) ptrs.push_back(r.get());
                auto g = std::make_shared<LaneGraph>(buildLaneGraph(ptrs, ixs));
                const double moved = drapeOnPads(*g, pads);
                if (std::getenv("RG_LANES")) std::printf("lanes: junction paths onto their pads: moved up to %.2f m\n", moved);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::lock_guard lk(mx_);
                lanesDone_ = std::move(g), lanesMs_ = ms;
            });
        }
        {
            std::shared_ptr<LaneGraph> g;
            {
                std::lock_guard lk(mx_);
                g.swap(lanesDone_);
            }
            if (g) {
                lanes_ = std::move(*g), lanesInflight_ = false, lanesAt_ = {1e30, 1e30}, arrowsAt_ = {1e30, 1e30};
                traffic.remap(lanes_);
                if (std::getenv("RG_LANES")) std::printf("lanes: built in %.1f ms (on a worker)\n", lanesMs_), reportLaneGraph(lanes_);
            }
        }
        if (showLanes && dist(cam.xy, lanesAt_) > 800.0) buildLanesMesh(), lanesAt_ = cam.xy;
        if (laneArrows && dist(cam.xy, arrowsAt_) > 600.0) buildArrowsMesh(), arrowsAt_ = cam.xy;
        if (!laneArrows && arrowsMesh_.vb) gpu_->releaseBuffer(arrowsMesh_.vb), arrowsMesh_.vb = nullptr, arrowsAt_ = {1e30, 1e30};
        updateTraffic();
    }
    static const std::vector<SignLeg> noLegs;
    static const std::vector<ExitSign> noExits;
    for (const RoadRef& rr : roads) {
        const Road& rd = *rr.road;
        if (!rd.finalized || rd.pts.size() < 2 || rd.roadZ.size() != rd.pts.size()) continue;
        auto sit = signLegs_.find(rd.key);
        const std::vector<SignLeg>& legs = sit == signLegs_.end() ? noLegs : sit->second;
        auto xit = exits_.find(rd.key);
        const std::vector<ExitSign>& exits = xit == exits_.end() ? noExits : xit->second;
        double zmin = 1e30, zmax = -1e30;
        for (float z : rd.roadZ) { zmin = std::min(zmin, (double)z); zmax = std::max(zmax, (double)z); }
        auto cit = claims.find(rd.key);
        const Claims& cl = cit == claims.end() ? noClaims : cit->second;
        auto sig = [&] {
            uint64_t h = roadSig(rd);
            for (auto [a, b] : cl) h = hashCombine(h, hashCombine((uint64_t)std::llround(a * 100), (uint64_t)std::llround(b * 100)));
            for (const SignLeg& l : legs)
                h = hashCombine(h, (uint64_t)std::llround(l.g.mouthStation * 100) + 0x5709 + l.control * 7 + l.family * 31 + l.others.size() * 131);
            for (const Gore& g : gores_)
                if (g.a == &rd || g.b == &rd)
                    h = hashCombine(h, hashCombine((uint64_t)std::llround(g.b0 * 100 + g.b1), (uint64_t)std::llround(g.aEnd * 100 + g.aTip)));
            for (const ExitSign& e : exits) {
                h = hashCombine(h, (uint64_t)std::llround(e.tip * 100) + e.side * 3 + e.route.kind * 17 + e.route.number * 101);
                for (char c : e.number) h = hashCombine(h, (uint64_t)c);
                for (const std::string& d : e.route.dirs) h = hashCombine(h, (uint64_t)d[0]);
            }
            return h;
        };
        [&] {
            const Box rb = rd.bounds.expanded(40);
            if (boxDist2(rb.lo.x - cam.xy.x, rb.lo.y - cam.xy.y, 0, rb.hi.x - cam.xy.x, rb.hi.y - cam.xy.y, 0) > rd2) return;
            RoadLod& L = roadLods_[rr.key];
            L.lastSeen = frame_;
            const uint64_t s = sig();
            // Its stamp (on the workers).
            if (L.stampSig != s) {
                auto jt = stampJobs_.find(rr.key);
                if (jt != stampJobs_.end() && jt->second.sig == s && jt->second.done) {
                    L.st = std::move(jt->second.st);
                    L.stampSig = s;
                    stampJobs_.erase(jt);
                    setStamp(rr.key, L.st);
                } else if ((jt == stampJobs_.end() || jt->second.sig != s) && stampsInflight_ < stampCap) {
                    stampJobs_[rr.key] = StampJob{s, nullptr, false, frame_};
                    ++stampsInflight_;
                    workers.submit([this, key = rr.key, s, gen = stampGen_, rdc = std::make_shared<const Road>(rd), T = T, ew = earthworks, cl = cl] {
                        StampDone d{key, gen, s, makeStamp(*rdc, T, ew, cl)};
                        std::lock_guard lk(mx_);
                        stampDone_.push_back(std::move(d));
                    });
                }
            }
            // Its utility line (on the workers, once the stamp is in).
            const int pk = std::getenv("RG_NOPOLES") ? kNoPoles : poleKind(rd);  // (RG_NOPOLES: none, for timing)
            const bool fk = !std::getenv("RG_NOPOLES") && fenceRoad(rd);  // fences: planned in the same job
            uint64_t ps = 0;
            if ((pk != kNoPoles || fk) && L.stampSig == s) {
                const Box nb = rd.bounds.expanded(150);
                if (L.nearVer != roadsVer_) {
                    uint64_t h = 0x7E4A;
                    for (const RoadRef& o : roads)
                        if (o.key != rr.key && o.road->finalized && o.road->bounds.overlaps(nb)) h = hashCombine(h, o.key);
                    L.nearSig = h, L.nearVer = roadsVer_;
                }
                ps = hashCombine(s, L.nearSig);
                if (L.poleSig != ps && L.poleJob != ps && polesInflight_ < stampCap) {
                    std::vector<NearRoad> near;
                    for (const RoadRef& o : roads) {
                        const Road& orr = *o.road;
                        if (o.key == rr.key || !orr.finalized || !orr.bounds.overlaps(nb)) continue;
                        near.push_back({orr.pts, 0.5 * orr.nominalWidth + 1.0, orr.bounds, orr.kind});
                    }
                    L.poleJob = ps;
                    ++polesInflight_;
                    workers.submit([this, key = rr.key, ps, gen = stampGen_, rdc = std::make_shared<const Road>(rd), st = std::shared_ptr<const Stamp>(L.st),
                                    T = T, ew = earthworks, cl = cl, near = std::move(near)] {
                        PoleDone d{key, gen, ps, std::make_shared<const std::vector<PoleLine>>(planPoles(*rdc, *st, T, ew, cl, near)),
                                   std::make_shared<const std::vector<FenceRun>>(planFences(*rdc, *st, T, ew, cl, near))};
                        std::lock_guard lk(mx_);
                        poleDone_.push_back(std::move(d));
                    });
                }
            }
            const bool polesReady = (pk == kNoPoles && !fk) || (ps != 0 && L.poleSig == ps && L.poles);
            const uint64_t ms = pk == kNoPoles && !fk ? s : ps;  // what its meshes are built from
            constexpr double C = kRoadCell;
            auto lodAt = [&](double d2) { return d2 < 500.0 * 500.0 ? 0 : d2 < 2000.0 * 2000.0 ? 1 : 2; };
            auto cellD2 = [&](uint64_t ck) {
                const double cx = (int32_t)(uint32_t)(ck >> 32) * C - cam.xy.x, cy = (int32_t)(uint32_t)ck * C - cam.xy.y;
                return boxDist2(cx, cy, zmin - cam.z, cx + C, cy + C, zmax - cam.z);
            };
            std::vector<uint64_t> cells;
            for (int l = 0; l < 3; ++l) {
                cells.insert(cells.end(), L.cells[l].begin(), L.cells[l].end());
                cells.insert(cells.end(), L.wcells[l].begin(), L.wcells[l].end());
                cells.insert(cells.end(), L.scells[l].begin(), L.scells[l].end());
            }
            std::sort(cells.begin(), cells.end());
            cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
            bool want[3] = {false, false, false};
            if (cells.empty()) want[lodAt(boxDist2(rb.lo.x - cam.xy.x, rb.lo.y - cam.xy.y, zmin - cam.z, rb.hi.x - cam.xy.x, rb.hi.y - cam.xy.y, zmax - cam.z))] = true;
            for (uint64_t ck : cells) want[lodAt(cellD2(ck))] = true;
            auto meshKey = [&](int lod, uint64_t ck) { return hashCombine(hashCombine(rr.key, 0xCE110ull + (uint64_t)lod), ck); };
            auto wireKey = [&](int lod, uint64_t ck) { return hashCombine(meshKey(lod, ck), 0x3173ull); };
            auto signKey = [&](int lod, uint64_t ck) { return hashCombine(meshKey(lod, ck), 0x5167ull); };
            // Cut packed vertices into the cells (by each piece's first
            // `unit` bytes' centre: a triangle, or a wire's segment) and make
            // their meshes; the cells it had before and no longer fills go.
            auto cutIntoCells = [&](const std::vector<uint8_t>& data, size_t stride, size_t unit, double ox, double oy, auto&& keyOf,
                                    std::vector<uint64_t>& had, int kind) {  // kind: 0 road, 1 wires, 2 sign panels
                std::unordered_map<uint64_t, std::vector<uint8_t>> parts;
                const size_t per = unit / stride;
                for (size_t t = 0; t + unit <= data.size(); t += unit) {
                    double x = 0, y = 0;
                    for (size_t q = 0; q < per; ++q) {
                        float v[2];
                        std::memcpy(v, data.data() + t + q * stride, 8);
                        x += v[0], y += v[1];
                    }
                    x = ox + x / per, y = oy + y / per;
                    const uint64_t ck = ((uint64_t)(uint32_t)(int32_t)std::floor(x / C) << 32) | (uint32_t)(int32_t)std::floor(y / C);
                    std::vector<uint8_t>& o = parts[ck];
                    o.insert(o.end(), data.begin() + t, data.begin() + t + unit);
                }
                for (uint64_t ck : had)
                    if (!parts.count(ck))
                        if (auto it = meshes_.find(keyOf(ck)); it != meshes_.end()) gpu_->releaseBuffer(it->second.vb), meshes_.erase(it);
                had.clear();
                for (auto& [ck, d] : parts) {
                    Mesh& m = meshes_[keyOf(ck)];
                    gpu_->releaseBuffer(m.vb);
                    m.count = (uint32_t)(d.size() / stride);
                    m.vb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)d.size());
                    gpu_->uploadBuffer(m.vb, d.data(), (uint32_t)d.size());
                    m.ox = ox, m.oy = oy;
                    Box bb;
                    double z0 = 1e30, z1 = -1e30;
                    for (size_t q = 0; q + stride <= d.size(); q += stride) {
                        float v[3];
                        std::memcpy(v, d.data() + q, 12);
                        bb.add(V2{ox + v[0], oy + v[1]});
                        z0 = std::min(z0, (double)v[2]), z1 = std::max(z1, (double)v[2]);
                    }
                    m.bounds = bb, m.zmin = z0, m.zmax = z1, m.sig = ms, m.bridgeTris = 0, m.lastSeen = frame_, m.wire = kind == 1;
                    had.push_back(ck);
                }
            };
            // Build the details wanted (once its stamp is in).
            for (int lod = 0; lod < 3; ++lod) {
                if (!want[lod] || (L.stampSig == s && L.builtSig[lod] == ms)) continue;
                if (L.stampSig != s || !polesReady || !canBuild()) { ++meshesWanted_; continue; }
                std::vector<uint8_t> data, wires, panels;
                Builder B{data, rb.lo.x, rb.lo.y};
                std::vector<Builder::Solid> sol;
                if (physOn && lod == 0) B.solids = &sol;
                std::vector<Prop> props;
                buildRoad(rd, T, earthworks, B, cl, *L.st, gores_, legs, exits, panels, lod, lod == 0 ? &props : nullptr);
                if (lod == 0) setProps(rr.key, std::move(props));
                if (pk != kNoPoles) {
                    buildPoles(*L.poles, B, lod);
                    buildWires(*L.poles, wires, B.ox, B.oy, lod);
                }
                if (fk && L.fences) buildFences(*L.fences, B, lod);
                if (lod == 0) setSolids(hashCombine(rr.key, 0x5011Dull), std::move(sol));
                cutIntoCells(data, kVtxBytes, 3 * kVtxBytes, B.ox, B.oy, [&](uint64_t ck) { return meshKey(lod, ck); }, L.cells[lod], 0);
                cutIntoCells(wires, sizeof(WireVtx), 6 * sizeof(WireVtx), B.ox, B.oy, [&](uint64_t ck) { return wireKey(lod, ck); }, L.wcells[lod], 1);
                cutIntoCells(panels, sizeof(SignVtx), 3 * sizeof(SignVtx), B.ox, B.oy, [&](uint64_t ck) { return signKey(lod, ck); }, L.scells[lod], 2);
                L.builtSig[lod] = ms;
                ++built;
                for (uint64_t ck : L.cells[lod]) cells.push_back(ck);
                for (uint64_t ck : L.wcells[lod]) cells.push_back(ck);
                for (uint64_t ck : L.scells[lod]) cells.push_back(ck);
                std::sort(cells.begin(), cells.end());
                cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
            }
            // Draw each cell at its detail (or, until that's built, the nearest one there is, current ones first).
            bool any = false;
            for (int l = 0; l < 3; ++l) {
                for (uint64_t ck : L.cells[l])
                    if (auto it = meshes_.find(meshKey(l, ck)); it != meshes_.end()) it->second.lastSeen = frame_;
                for (uint64_t ck : L.wcells[l])
                    if (auto it = meshes_.find(wireKey(l, ck)); it != meshes_.end()) it->second.lastSeen = frame_;
                for (uint64_t ck : L.scells[l])
                    if (auto it = meshes_.find(signKey(l, ck)); it != meshes_.end()) it->second.lastSeen = frame_;
            }
            for (uint64_t ck : cells) {
                const int w = lodAt(cellD2(ck));
                if (auto it = meshes_.find(wireKey(w, ck)); it != meshes_.end() && it->second.vb && it->second.sig == ms) {
                    const Mesh& wm = it->second;
                    if (boxVisible((const double(*)[4])planes, wm.bounds.lo.x - cam.xy.x, wm.bounds.lo.y - cam.xy.y, wm.zmin - 1 - cam.z,
                                   wm.bounds.hi.x - cam.xy.x, wm.bounds.hi.y - cam.xy.y, wm.zmax + 1 - cam.z)) {
                        wireList_.push_back(&wm);
                        roadTris_ += wm.count / 3;
                    }
                }
                if (auto it = meshes_.find(signKey(w, ck)); it != meshes_.end() && it->second.vb && it->second.sig == ms) {
                    const Mesh& sm = it->second;
                    if (seenOrCasts(planes, sm.bounds.lo.x - cam.xy.x, sm.bounds.lo.y - cam.xy.y, sm.zmin - 1 - cam.z,
                                   sm.bounds.hi.x - cam.xy.x, sm.bounds.hi.y - cam.xy.y, sm.zmax + 1 - cam.z)) {
                        signList_.push_back(&sm);
                        roadTris_ += sm.count / 3;
                    }
                }
                const Mesh* show = nullptr;
                int best = 1 << 20;
                for (int l = 0; l < 3; ++l) {
                    auto it = meshes_.find(meshKey(l, ck));
                    if (it == meshes_.end() || !it->second.vb) continue;
                    const int score = (it->second.sig == ms ? 0 : 100) + std::abs(l - w);
                    if (score < best) best = score, show = &it->second;
                }
                if (!show) continue;
                const Box& bb = show->bounds;
                if (!seenOrCasts(planes, bb.lo.x - cam.xy.x, bb.lo.y - cam.xy.y, show->zmin - 60 - cam.z, bb.hi.x - cam.xy.x,
                                bb.hi.y - cam.xy.y, show->zmax + 5 - cam.z))
                    continue;
                drawList_.push_back(show);
                roadTris_ += show->count / 3;
                any = true;
            }
            // Its props standing (with the full detail's cells: drawn as its signs were).
            if (auto pit = props_.find(rr.key); pit != props_.end() && L.builtSig[0] != 0)
                for (auto& [ck, pc] : pit->second.cells) {
                    if (lodAt(cellD2(ck)) != 0) continue;
                    const Mesh& pm = pc.post.vb ? pc.post : pc.panel;
                    if (!pm.vb || !seenOrCasts(planes, pm.bounds.lo.x - cam.xy.x, pm.bounds.lo.y - cam.xy.y, pm.zmin - 1 - cam.z,
                                               pm.bounds.hi.x - cam.xy.x, pm.bounds.hi.y - cam.xy.y, pm.zmax + 1 - cam.z))
                        continue;
                    if (pc.post.vb) drawList_.push_back(&pc.post), roadTris_ += pc.post.count / 3;
                    if (pc.panel.vb) signList_.push_back(&pc.panel), roadTris_ += pc.panel.count / 3;
                }
            roadsDrawn_ += any;
        }();
        // Its bridges, each its own mesh at a detail for its distance:
        // full within 350 m, plainer to 1.2 km, the silhouette beyond. A
        // detail not built yet (a few a frame) leaves another one showing.
        const std::vector<BridgeRun> runs = std::find(rd.kind.begin(), rd.kind.end(), kBridge) != rd.kind.end() ? bridgeRuns(rd) : std::vector<BridgeRun>{};
        const uint64_t rdSig = runs.empty() ? 0 : roadSig(rd);
        // (A long viaduct in pieces, each its own mesh and detail.)
        for (const BridgeRun& b : runs)
          for (auto [w0, w1] : bridgePieces(rd, b)) {
            bool shown = false;
            for (auto [d0, d1] : drawnRanges(rd, cl)) shown |= d1 > w0 && d0 < w1;
            if (!shown) continue;
            Box bb;
            double zt = -1e30;
            const size_t i0 = (size_t)std::max(0.0, std::floor(w0 / rd.step) - 1), i1 = std::min(rd.pts.size() - 1, (size_t)std::ceil(w1 / rd.step) + 1);
            for (size_t i = i0; i <= i1; ++i) bb.add(rd.pts[i]), zt = std::max(zt, (double)rd.roadZ[i]);
            bb = bb.expanded(w1 - w0 < b.sB - b.sA ? 70 : 30);  // (a piece's truss may reach past its ends)
            const double x0 = bb.lo.x - cam.xy.x, y0 = bb.lo.y - cam.xy.y, x1 = bb.hi.x - cam.xy.x, y1 = bb.hi.y - cam.xy.y;
            const double d2 = boxDist2(x0, y0, zt - 150 - cam.z, x1, y1, zt + 12 - cam.z);
            if (d2 > rd2) continue;
            static const char* forced = std::getenv("RG_BRIDGELOD");  // (testing: one detail everywhere)
            const int want = forced ? std::atoi(forced) : d2 < 350.0 * 350.0 ? 0 : d2 < 1200.0 * 1200.0 ? 1 : 2;
            uint64_t clSig = b.i1;
            for (auto [ca, cb] : cl) clSig = hashCombine(clSig, (uint64_t)std::llround(ca * 10) * 31 + (uint64_t)std::llround(cb * 10));
            const uint64_t base = hashCombine(hashCombine(rr.key, 0xB21D6Eull + b.i0), (uint64_t)std::llround(w0 * 10)), s = hashCombine(rdSig, clSig);
            auto keyOf = [&](int lod) { return hashCombine(base, (uint64_t)lod + 1); };
            Mesh& m = meshes_[keyOf(want)];
            m.lastSeen = frame_;
            // (built: its signature, even if nothing came of it)
            if (m.sig != s && canBuild()) {
                std::vector<uint8_t> data;
                m.ox = bb.lo.x, m.oy = bb.lo.y;
                Builder B{data, m.ox, m.oy};
                std::vector<Builder::Solid> sol;
                if (physOn && want == 0) B.solids = &sol;
                buildBridge(rd, T, B, b, want, goreSpans(rd, gores_), w0, w1, &cl);
                if (want == 0) setSolids(base, std::move(sol));
                gpu_->releaseBuffer(m.vb);
                m.vb = nullptr;
                m.count = (uint32_t)(data.size() / kVtxBytes);
                if (m.count) {
                    m.vb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)data.size());
                    gpu_->uploadBuffer(m.vb, data.data(), (uint32_t)data.size());
                }
                m.sig = s, m.bounds = bb, m.zmin = zt - 150, m.zmax = zt + 12;
                ++built;
            } else if (m.sig != s) {
                ++meshesWanted_;
            }
            const Mesh* show = m.vb && m.sig == s ? &m : nullptr;
            for (int lod = 0; lod < 3 && !show; ++lod) {  // (meanwhile another detail, if current)
                auto it = meshes_.find(keyOf(lod));
                if (it != meshes_.end() && it->second.vb && it->second.sig == s) it->second.lastSeen = frame_, show = &it->second;
            }
            if (show && seenOrCasts(planes, x0, y0, show->zmin - cam.z, x1, y1, show->zmax - cam.z)) {
                drawList_.push_back(show);
                bridgeTris_ += show->count / 3;
            }
        }
    }
    std::unordered_map<EdgeKey, const Road*, EdgeKeyHash> byKey;
    for (const RoadRef& rr : roads)
        if (rr.road->finalized) byKey[rr.road->key] = rr.road;
    for (size_t k = 0; k < intersections.size(); ++k) {
        const Intersection& ix = intersections[k];
        if (ix.outline.empty()) continue;
        Box b;
        for (V2 p : ix.outline) b.add(p);
        if (ix.control == kCtlSignals) b = b.expanded(15.0);  // (its signals' poles stand round it)
        // The pad follows its legs, so it changes when they do.
        auto sig = [&] {
            uint64_t h = hashCombine(ix.outline.size() + 1, ix.legs.size());
            for (const IxLegGeom& g : ix.legs) {
                auto it = byKey.find(g.key);
                h = hashCombine(h, it == byKey.end() ? 7 : roadSig(*it->second));
            }
            return h;
        };
        consider((1ull << 62) | k, sig, [&](Builder& B, const Stamp& st) { buildIntersection(ix, st, T, B); },
                 [&] {
                     // (its legs' roads copied: the pad's stamp reads them)
                     std::vector<std::shared_ptr<const Road>> legs;
                     for (const IxLegGeom& g : ix.legs)
                         if (auto it = byKey.find(g.key); it != byKey.end()) legs.push_back(std::make_shared<const Road>(*it->second));
                     return [ix = ix, T = T, ew = earthworks, legs = std::move(legs)] {
                         std::unordered_map<EdgeKey, const Road*, EdgeKeyHash> m;
                         for (const auto& r : legs) m[r->key] = r.get();
                         return makeStamp(ix, T, ew, lookupRoad, &m);
                     };
                 },
                 b, ix.z - 3, ix.z + (ix.control == kCtlSignals ? 10 : 3));
    }
    if (stampsDirty_ && (meshesWanted_ == 0 || frame_ - lastPlan_ > 120)) {
        static const bool off = std::getenv("RG_NO_SITES") != nullptr;  // debugging: stamps only
        if (off) stampsDirty_ = false;
        else replanSites();
    }
    if (showLanes && lanesMesh_.vb) drawList_.push_back(&lanesMesh_);
    if (laneArrows && arrowsMesh_.vb) drawList_.push_back(&arrowsMesh_);
    if (solidsMesh_.vb) drawList_.push_back(&solidsMesh_);
    if (looseDirty_) buildLoose();
    if (loosePost_.vb) drawList_.push_back(&loosePost_);
    if (loosePanel_.vb) signList_.push_back(&loosePanel_);
    crushPrints(carBoxes);
    // (the model's parts: this frame's poses, last frame's kept for the motion)
    std::memcpy(lastCarPose_, carPose_, sizeof carPose_);
    lastCarPosed_ = carPosed_;
    lastSteerShown_ = steerNow_, steerNow_ = steerShown;
    carPosed_ = carModelOk_ && phys_ && phys_->carPoses(carPose_);
    std::memcpy(carPoseCam_, lastCam_, sizeof carPoseCam_);  // (the camera last frame: lastCam_ is this frame's by the drawing)
    if (!carPosed_) lastCarPosed_ = false;
    if (carPosed_) {  // (its tunnel's dark, eased: no step as it passes a mouth)
        const float want = (float)tunnelDepth(carPose_[0].t[0], carPose_[0].t[1], carPose_[0].t[2] + 0.5);
        carTunnel_ += (want - carTunnel_) * 0.25f;
    }
    if (carMesh_.vb) gpu_->releaseBuffer(carMesh_.vb), carMesh_.vb = nullptr;
    if (motionVb_) gpu_->releaseBuffer(motionVb_), motionVb_ = nullptr;
    motionCount_ = 0;
    if (!carBoxes.empty()) {  // (motion: the same faces, each corner now and then)
        const bool prev = haveLast_ && lastCarBoxes_.size() == carBoxes.size();
        std::vector<float> mv;
        static const int faces[6][4] = {{4, 5, 7, 6}, {0, 1, 3, 2}, {0, 1, 5, 4}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 3, 7, 5}};
        if (!carPosed_)  // (the model draws its own, after)
            for (size_t i = 0; i < carBoxes.size(); ++i)
                for (const auto& f : faces)
                    for (int t : {0, 1, 2, 0, 2, 3}) {
                        const PhysVec a = carBoxes[i][f[t]];
                        const PhysVec b = prev ? lastCarBoxes_[i][f[t]] : a;
                        const double* lc = prev ? lastCam_ : nullptr;
                        mv.insert(mv.end(), {(float)(a.x - cam.xy.x), (float)(a.y - cam.xy.y), (float)(a.z - cam.z),
                                             (float)(b.x - (lc ? lc[0] : cam.xy.x)), (float)(b.y - (lc ? lc[1] : cam.xy.y)), (float)(b.z - (lc ? lc[2] : cam.z))});
                    }
        motionCount_ = (uint32_t)(mv.size() / 6);
        motionVb_ = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)(mv.size() * 4));
        gpu_->uploadBuffer(motionVb_, mv.data(), (uint32_t)(mv.size() * 4));
    }
    lastCarBoxes_ = carBoxes;
    lastCam_[0] = cam.xy.x, lastCam_[1] = cam.xy.y, lastCam_[2] = cam.z;
    if (!carBoxes.empty() && !carPosed_) {  // (placeholder boxes: a red body (underside, sides), a dark cabin, black wheels)
        std::vector<uint8_t> data;
        Builder B{data, carBoxes[0][0].x, carBoxes[0][0].y};
        for (size_t i = 0; i < carBoxes.size(); ++i) {
            const uint32_t k = i <= 1 ? col(176, 32, 28) : i == 2 ? col(52, 58, 66) : col(24, 24, 26);
            P3 q[8];
            for (int j = 0; j < 8; ++j) q[j] = {carBoxes[i][j].x, carBoxes[i][j].y, carBoxes[i][j].z};
            B.quad(q[4], q[5], q[7], q[6], shade(k, 1.1)), B.quad(q[0], q[1], q[3], q[2], shade(k, 0.6));  // top, bottom
            B.quad(q[0], q[1], q[5], q[4], shade(k, 0.85)), B.quad(q[2], q[3], q[7], q[6], k);          // back, front
            B.quad(q[0], q[2], q[6], q[4], shade(k, 0.95)), B.quad(q[1], q[3], q[7], q[5], shade(k, 0.95));  // sides
        }
        carMesh_.count = (uint32_t)(data.size() / kVtxBytes);
        carMesh_.vb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)data.size());
        gpu_->uploadBuffer(carMesh_.vb, data.data(), (uint32_t)data.size());
        carMesh_.ox = B.ox, carMesh_.oy = B.oy;
        carMesh_.bounds = Box{{B.ox - 8, B.oy - 8}, {B.ox + 8, B.oy + 8}};
        carMesh_.zmin = carBoxes[0][0].z - 8, carMesh_.zmax = carBoxes[0][0].z + 8;
        drawList_.push_back(&carMesh_);
    }
    // --- select terrain nodes (and note the tiles still missing)
    nodes_.clear();
    want_.clear();
    const double St = nodeSize(kTopLevel);
    const int64_t rx0 = (int64_t)std::floor((cam.xy.x - viewDistance) / St), rx1 = (int64_t)std::floor((cam.xy.x + viewDistance) / St);
    const int64_t ry0 = (int64_t)std::floor((cam.xy.y - viewDistance) / St), ry1 = (int64_t)std::floor((cam.xy.y + viewDistance) / St);
    for (int64_t y = ry0; y <= ry1; ++y)
        for (int64_t x = rx0; x <= rx1; ++x) selectNode(kTopLevel, x, y, planes);
    {
        auto pri = [&](const TileKey& k) {
            const double S = nodeSize(k.level);
            return -k.level * 1e12 + dist2(V2{(k.x + 0.5) * S, (k.y + 0.5) * S}, cam.xy);
        };
        std::sort(want_.begin(), want_.end(), [&](auto& a, auto& b) { return pri(a) < pri(b); });
        const int cap = (int)workers.size() * 2;
        size_t issued = 0;
        for (const TileKey& k : want_) {
            if (tilesInflight_ >= cap) break;
            ++tilesInflight_;
            ++issued;
            const double S = nodeSize(k.level), spc = S / kGrid, ox = k.x * S, oy = k.y * S;
            std::vector<std::shared_ptr<const Stamp>> st;
            std::vector<std::shared_ptr<const Site>> sites;
            const Box tb{{ox - kBorder * spc, oy - kBorder * spc}, {ox + S + kBorder * spc, oy + S + kBorder * spc}};
            for (auto& [sk, sp] : stamps_)
                if (sp->box.overlaps(tb)) st.push_back(sp);
            for (auto& [sk, ss] : sites_)
                if (ss.site && ss.box.expanded(16).overlaps(tb)) sites.push_back(ss.site);
            workers.submit([this, k, spc, ox, oy, T = T, gen = gen_, st = std::move(st), sites = std::move(sites), ew = earthworks] {
                TileResult res{gen, k, std::vector<float>((size_t)kTileRes * kTileRes), std::vector<float>((size_t)kTileRes * kTileRes),
                               {}, {}, 1e30f, -1e30f, false, {}, {}, {}, {}};
                GroundGrid gg;
                groundGrid(T, ew, st, sites, kTileRes, kTileRes, ox - kBorder * spc, oy - kBorder * spc, spc, gg);
                res.h = std::move(gg.h);
                res.forest = gg.forest;
                const std::vector<float>& natForest = gg.forest;
                const std::vector<float>& cleared = gg.cleared;
                const std::vector<float>& influence = gg.influence;
                // The slope at each sample (central differences; one-sided at
                // the tile's edge, which no pixel reaches), as half floats:
                // terrain.frag's normals, blended between samples.
                res.slope.resize(res.h.size() * 2);
                for (int j = 0; j < kTileRes; ++j)
                    for (int i = 0; i < kTileRes; ++i) {
                        auto H = [&](int a, int b) { return res.h[(size_t)std::clamp(b, 0, kTileRes - 1) * kTileRes + std::clamp(a, 0, kTileRes - 1)]; };
                        const int i0 = std::max(i - 1, 0), i1 = std::min(i + 1, kTileRes - 1), j0 = std::max(j - 1, 0), j1 = std::min(j + 1, kTileRes - 1);
                        const size_t q = (size_t)j * kTileRes + i;
                        res.slope[2 * q] = toHalf((H(i1, j) - H(i0, j)) / (float)((i1 - i0) * spc));
                        res.slope[2 * q + 1] = toHalf((H(i, j1) - H(i, j0)) / (float)((j1 - j0) * spc));
                    }
                for (int j = kBorder; j <= kGrid + kBorder; ++j)
                    for (int i = kBorder; i <= kGrid + kBorder; ++i) {
                        const float h = res.h[(size_t)j * kTileRes + i];
                        res.zmin = std::min(res.zmin, h);
                        res.zmax = std::max(res.zmax, h);
                    }
                // Water: the surface over each sample (the sea, a lake, a
                // river), reaching a few samples past a river's edge so the
                // water's coarser mesh lies flat across its banks (the ground
                // hides it there; the shader drops it where it's under the
                // ground). Streams narrower than half a sample aren't drawn
                // at this level (they'd be dots).
                res.water.resize(res.h.size());
                std::vector<V2> along(res.h.size());
                const double pad = std::min(3.0 * spc, 60.0);
                for (int j = 0; j < kTileRes; ++j)
                    for (int i = 0; i < kTileRes; ++i) {
                        const size_t q = (size_t)j * kTileRes + i;
                        bool padding;
                        float w = (float)T.water(ox + (i - kBorder) * spc, oy + (j - kBorder) * spc, pad, 0.5 * spc, &along[q], &padding);
                        // The padding floods nothing: where the land past a
                        // river's edge dips under its level, the surface goes
                        // just under the ground (there'd be pools, cut off in
                        // triangles where the padding ends).
                        if (padding && res.h[q] < w) w = std::max((float)T.waterLevel, res.h[q] - 0.05f);
                        res.water[q] = w;
                        if (res.h[q] < w) {
                            res.wet = true;
                            res.forest[q] = 0.0f;
                            res.zmax = std::max(res.zmax, w);
                        }
                        // No river or stream water where a road's earthworks
                        // shape the ground (filled over: it stops at the
                        // embankment's foot, as through a culvert; none in a
                        // cutting); bridges leave the ground alone, so rivers
                        // run on under them. Flagged by a negative forest (the
                        // water shader drops it), not by moving the surface:
                        // the water's vertices stay level. The sea stays.
                        if (influence[q] > 0.3f && w > (float)T.waterLevel) res.forest[q] = -1.0f;
                    }
                // Channel b: under water a river's flow (>= 0, below); on dry
                // ground -(1 + its height over the water nearby), for the
                // bank's grass edge (terrain.frag, scatter.comp: bank()).
                // Past a river's padding the surface drops to the sea's
                // level, so there it's measured from the river's surface
                // nearby, falling away 0.15 m a metre out (no jump where
                // the padding ends).
                // A river's flow: down the slope along the channel of its
                // level before the land caps it (the surface itself rises and
                // falls under the bumpy land: following it the river would
                // turn back every hundred metres), faster the steeper (as the
                // square root, to 2.5 m/s). Packed in one float:
                // the direction in 1024ths of a turn, plus the speed / 4
                // as the fraction (water.frag unpacks it).
                res.flow.assign(res.h.size(), 0.0f);
                for (int j = 1; j < kTileRes - 1; ++j)
                    for (int i = 1; i < kTileRes - 1; ++i) {
                        const size_t q = (size_t)j * kTileRes + i;
                        const V2 a = along[q];
                        if ((a.x == 0.0 && a.y == 0.0) || res.h[q] >= res.water[q]) continue;
                        const double x = ox + (i - kBorder) * spc, y = oy + (j - kBorder) * spc;
                        const double down = (T.riverBase(x - a.x * 40.0, y - a.y * 40.0) - T.riverBase(x + a.x * 40.0, y + a.y * 40.0)) / 80.0;  // m/m
                        const double speed = std::min(2.5, 12.0 * std::sqrt(std::abs(down)));
                        if (speed < 0.02) continue;
                        double ang = std::atan2(down > 0 ? a.y : -a.y, down > 0 ? a.x : -a.x) / (2.0 * M_PI);
                        ang -= std::floor(ang);
                        res.flow[q] = (float)(std::floor(ang * 1024.0) + std::min(speed / 4.0, 0.999));
                    }
                {
                    bool river = false;
                    for (const V2& a : along) river = river || a.x != 0.0 || a.y != 0.0;
                    const int Rr = std::min(6, (int)std::ceil(14.0 / spc));
                    for (int j = 0; j < kTileRes; ++j)
                        for (int i = 0; i < kTileRes; ++i) {
                            const size_t q = (size_t)j * kTileRes + i;
                            if (res.h[q] < res.water[q]) continue;  // (under water: the flow)
                            double top = res.water[q];
                            if (river)
                                for (int v = std::max(0, j - Rr); v <= std::min(kTileRes - 1, j + Rr); ++v)
                                    for (int u = std::max(0, i - Rr); u <= std::min(kTileRes - 1, i + Rr); ++u) {
                                        const size_t o = (size_t)v * kTileRes + u;
                                        if (along[o].x == 0.0 && along[o].y == 0.0) continue;
                                        top = std::max(top, res.water[o] - 0.15 * spc * std::hypot(u - i, v - j));
                                    }
                            res.flow[q] = -(float)(1.0 + std::clamp(res.h[q] - top, 0.0, 50.0));
                        }
                }
                res.zmin = std::min(res.zmin, (float)T.waterLevel);
                res.zmax = std::max(res.zmax, (float)T.waterLevel);
                if (k.level == 0) res.grass = grassMask(res.h, res.water, res.forest, kTileRes, kBorder, spc, ox, oy, st);
                {  // the woods' cover for trees (roads 6 m clear), for the canopy shell
                    const std::vector<float> wc = woodsCover(res.h, cleared, res.water, kTileRes, ox - kBorder * spc, oy - kBorder * spc, spc, st, 6.0, T.seed);
                    res.canopy.resize(wc.size());
                    for (size_t q = 0; q < wc.size(); ++q) res.canopy[q] = (uint8_t)std::lround(std::clamp(wc[q], 0.0f, 1.0f) * 255.0f);
                    // ... and fine, for its colour: only where a node may be drawn past where the canopy starts, and only with woods in it
                    if (k.level >= 2 && *std::max_element(natForest.begin(), natForest.end()) > 0.0f)
                        res.cover = woodsCoverFine(T, res.h, res.water, kTileRes, kBorder, spc, ox, oy, kGrid * spc, st);
                }
                std::lock_guard lk(mx_);
                done_.push_back(std::move(res));
            });
        }
        // The rest get asked for again next frame (they're still missing).
        for (size_t i = issued; i < want_.size(); ++i) requested_.erase(want_[i]);
        tilesWanted_ = want_.size() - issued;
    }
    {  // grass and flowers on the finest nodes drawn
        std::vector<Scatter::Node> g;
        for (const NodeDraw& nd : nodes_)
            if (nd.level == 0)
                if (auto it = tiles_.find(nd.key); it != tiles_.end())
                    g.push_back({nd.ox, nd.oy, nd.layer, it->second.zmin, it->second.zmax});
        float det[4];
        detailParams(det);
        grass.plan(g, cam.xy, cam.z, (const double(*)[4])planes, det);
        // (The flowers sway in the grass's wind.)
        flowers.p.wind = grass.p.wind, flowers.p.windSpeed = grass.p.windSpeed, flowers.p.windDirDeg = grass.p.windDirDeg;
        flowers.plan(g, cam.xy, cam.z, (const double(*)[4])planes, det);
        const ScatterParams& gp = grass.p;
        const float wind[4] = {(float)std::cos(gp.windDirDeg * M_PI / 180), (float)std::sin(gp.windDirDeg * M_PI / 180), gp.wind, gp.windSpeed};
        updateTrees(planes, wind);
    }

    for (auto it = sigs_.begin(); it != sigs_.end();)  // (roads gone, or moved in memory)
        it = it->second.used + 600 < frame_ ? sigs_.erase(it) : std::next(it);
    for (auto it = roadLods_.begin(); it != roadLods_.end();) {  // (its meshes go with it: they're touched together)
        if (it->second.lastSeen + 600 >= frame_) { ++it; continue; }
        if (auto p = props_.find(it->first); p != props_.end()) releaseProps(p->second), props_.erase(p);
        it = roadLods_.erase(it);
    }
    for (auto it = meshes_.begin(); it != meshes_.end();) {
        if (it->second.lastSeen + 600 < frame_) {
            gpu_->releaseBuffer(it->second.vb), gpu_->releaseBuffer(it->second.lampVb);
            it = meshes_.erase(it);
        } else {
            ++it;
        }
    }
}

void View3D::updateTrees(const double planes[6][4], const float wind[4]) {
    if (!trees.ready() || !T_ || !workers_) {
        treeWanted_ = 0;
        return;
    }
    // Finished cells into their slots.
    {
        std::vector<TreeResult> done;
        {
            std::lock_guard lk(mx_);
            done.swap(treeDone_);
        }
        for (TreeResult& r : done) {
            --treeInflight_;
            if (r.gen != gen_) continue;
            const uint64_t k = treeKey(r.x, r.y);
            bool dirty = false;
            if (auto rq = treeRequested_.find(k); rq != treeRequested_.end()) {
                dirty = rq->second;
                treeRequested_.erase(rq);
            }
            if (r.nat) treeNat_[k] = r.nat;
            TreeCell& c = treeCells_[k];
            if (r.trees.empty() && c.slot >= 0) treeFreeSlots_.push_back(c.slot), c.slot = -1;  // (no trees: no slot)
            if (!r.trees.empty() && c.slot < 0 && !treeFreeSlots_.empty()) {
                c.slot = treeFreeSlots_.back();
                treeFreeSlots_.pop_back();
            }
            // (none free: the cell kept without its trees, not asked for again; the farthest are asked last)
            if (c.slot >= 0) trees.upload(c.slot, r.trees);
            c.count = c.slot >= 0 ? (uint32_t)r.trees.size() : 0;
            // (The trunks: a box each, for the car; as thick as the tree's size, 6 m up from under the ground.)
            if (physOn) {
                std::vector<Builder::Solid> sol;
                if (c.slot >= 0) {
                    sol.reserve(r.trees.size());
                    const double ox = (double)r.x * kTreeCell, oy = (double)r.y * kTreeCell;
                    for (const TreeInst& t : r.trees) {
                        const double s = ((t.packed >> 16) & 255u) * (2.0 / 255.0), w = std::clamp(0.35 * s, 0.25, 0.6);
                        const double x = ox + t.x, y = oy + t.y, z = t.z - 0.5;
                        sol.push_back({{x - 0.5 * w, y, z}, {x + 0.5 * w, y, z}, (float)w, 6.0f});
                    }
                }
                setSolids(hashCombine(k, 0x77EEull), std::move(sol));
            }
            c.zmin = r.zmin, c.zmax = r.zmax;
            c.stale = dirty || r.sig != treeSig_;
        }
    }
    const uint64_t sig = trees.placementSig();
    if (sig != treeSig_) {  // placement changed: every cell again (the old ones drawn meanwhile)
        treeSig_ = sig;
        for (auto& [k, c] : treeCells_) c.stale = true;
        for (auto& [k, d] : treeRequested_) d = true;
    }
    // Cells within reach: kept, asked for (nearest first); the rest let go.
    const double reach = trees.p.maxDist * (1 + trees.p.lodJitter) + 60.0;
    const int64_t cx0 = (int64_t)std::floor((cam.xy.x - reach) / kTreeCell), cx1 = (int64_t)std::floor((cam.xy.x + reach) / kTreeCell);
    const int64_t cy0 = (int64_t)std::floor((cam.xy.y - reach) / kTreeCell), cy1 = (int64_t)std::floor((cam.xy.y + reach) / kTreeCell);
    auto cellDist2 = [&](int64_t x, int64_t y) {
        const double x0 = x * kTreeCell - cam.xy.x, y0 = y * kTreeCell - cam.xy.y;
        const double dx = x0 > 0 ? x0 : x0 + kTreeCell < 0 ? -(x0 + kTreeCell) : 0.0, dy = y0 > 0 ? y0 : y0 + kTreeCell < 0 ? -(y0 + kTreeCell) : 0.0;
        return dx * dx + dy * dy;
    };
    for (auto it = treeCells_.begin(); it != treeCells_.end();) {
        const int64_t x = (int32_t)(it->first >> 32), y = (int32_t)(it->first & 0xffffffffu);
        if (cellDist2(x, y) > (reach + 2 * kTreeCell) * (reach + 2 * kTreeCell)) {
            if (it->second.slot >= 0) treeFreeSlots_.push_back(it->second.slot);
            treeNat_.erase(it->first);
            if (physOn) setSolids(hashCombine(it->first, 0x77EEull), {});
            it = treeCells_.erase(it);
        } else {
            ++it;
        }
    }
    std::vector<std::pair<double, std::pair<int64_t, int64_t>>> want;
    for (int64_t y = cy0; y <= cy1; ++y)
        for (int64_t x = cx0; x <= cx1; ++x) {
            const double d2 = cellDist2(x, y);
            if (d2 > reach * reach) continue;
            const uint64_t k = treeKey(x, y);
            if (treeRequested_.count(k)) continue;
            auto it = treeCells_.find(k);
            if (it != treeCells_.end() && !it->second.stale) continue;
            want.push_back({d2, {x, y}});
        }
    std::sort(want.begin(), want.end());
    const int cap = (int)workers_->size() * 2;
    size_t issued = 0;
    const uint64_t seed = T_->seed;
    for (const auto& [d2, xy] : want) {
        if (treeInflight_ + tilesInflight_ >= cap) break;
        const auto [x, y] = xy;
        ++treeInflight_;
        ++issued;
        treeRequested_[treeKey(x, y)] = false;
        // (8 m: heights between samples are bilinear, trees sink a little anyway; the woods' edge is smooth)
        constexpr double spc = 8.0;
        constexpr int border = 3;
        constexpr int res = (int)(kTreeCell / spc) + 1 + 2 * border;
        const double x0 = x * kTreeCell - border * spc, y0 = y * kTreeCell - border * spc;
        const Box cb{{x0, y0}, {x0 + (res - 1) * spc, y0 + (res - 1) * spc}};
        std::vector<std::shared_ptr<const Stamp>> st;
        std::vector<std::shared_ptr<const Site>> sites;
        for (auto& [sk, sp] : stamps_)
            if (sp->box.expanded(10).overlaps(cb)) st.push_back(sp);
        for (auto& [sk, ss] : sites_)
            if (ss.site && ss.box.expanded(16).overlaps(cb)) sites.push_back(ss.site);
        std::shared_ptr<const TreeNat> natIn;
        if (auto it = treeNat_.find(treeKey(x, y)); it != treeNat_.end()) natIn = it->second;
        workers_->submit([this, x, y, x0, y0, seed, T = T_, gen = gen_, sig = treeSig_, st = std::move(st), sites = std::move(sites),
                          ew = earthworks, natIn] {
            const size_t n = (size_t)res * res;
            std::shared_ptr<const TreeNat> nat = natIn;
            if (!nat) {
                auto g = std::make_shared<TreeNat>();
                // No woods anywhere near (the woods field alone, cheap: no rivers, no erosion): nothing more to sample.
                double most = 0;
                for (int j = 0; j <= 8 && most <= 0.0; ++j)
                    for (int i = 0; i <= 8; ++i) {
                        double cs = 0;
                        const double px = x0 + i * (res - 1) * spc / 8, py = y0 + j * (res - 1) * spc / 8;
                        T->shape(px, py, &cs);
                        most = std::max(most, woodsField(px, py, cs, T->seed));  // (groves too)
                    }
                // (a grove, if any, at every sample: one noise each, so none is cut short at the cell's edge)
                for (int j = 0; j < res && most <= 0.0; ++j)
                    for (int i = 0; i < res && most <= 0.0; ++i) most = woodsField(x0 + i * spc, y0 + j * spc, 0.0, T->seed);
                if (most <= 0.0) {
                    g->empty = true;
                } else {
                    g->h.resize(n), g->forest.resize(n), g->water.resize(n);
                    for (int j = 0; j < res; ++j)
                        for (int i = 0; i < res; ++i) {
                            double cs;
                            const size_t q = (size_t)j * res + i;
                            g->h[q] = (float)T->sample(x0 + i * spc, y0 + j * spc, &cs);
                            g->forest[q] = (float)woodsField(x0 + i * spc, y0 + j * spc, cs, T->seed);
                            g->water[q] = (float)T->water(x0 + i * spc, y0 + j * spc);
                        }
                }
                nat = g;
            }
            if (nat->empty) {  // (no woods: only trees out in the open, the ground sampled at just the spots kept)
                const std::vector<float> none;
                TreeResult r{gen, sig, x, y, {}, 1e30f, -1e30f, natIn ? nullptr : nat};
                r.trees = trees.place(x, y, none, none, none, none, 0, x0, y0, spc, seed,
                                      [&](double px, double py, float& z) { return openGround(*T, st, sites, px, py, z); });
                for (const TreeInst& t : r.trees) r.zmin = std::min(r.zmin, t.z), r.zmax = std::max(r.zmax, t.z);
                if (r.trees.empty()) r.zmin = r.zmax = 0;
                std::lock_guard lk(mx_);
                treeDone_.push_back(std::move(r));
                return;
            }
            std::vector<float> h = nat->h, forest = nat->forest;
            const std::vector<float>& water = nat->water;
            // The ground as drawn: the stamps, then the grading sites over them
            // (as the terrain tiles have it); the woods cleared with them.
            const std::vector<float>& natH = nat->h;
            const std::vector<float>& natForest = nat->forest;
            std::vector<float> prio(n, 1e30f);
            for (const auto& sp : st) applyStamp(*sp, ew, h, forest, res, res, x0, y0, spc, &prio, true);
            for (const auto& site : sites)
                for (int j = 0; j < res; ++j)
                    for (int i = 0; i < res; ++i) {
                        float dz, woods;
                        if (!site->sample(x0 + i * spc, y0 + j * spc, dz, woods)) continue;
                        const size_t q = (size_t)j * res + i;
                        h[q] = natH[q] + dz;
                        forest[q] = natForest[q] * woods;
                    }
            // Woods cover (roads 2 m clear; placement keeps its own clearance round each trunk too).
            std::vector<float> open;
            const std::vector<float> cover = woodsCover(h, forest, water, res, x0, y0, spc, st, 2.0, seed, &open);
            for (size_t q = 0; q < n; ++q)
                if (std::fabs(h[q] - natH[q]) > 0.05f) open[q] = 0.0f;  // (off the earthworks)
            TreeResult r{gen, sig, x, y, trees.place(x, y, h, cover, forest, open, res, x0, y0, spc, seed, nullptr), 1e30f, -1e30f,
                         natIn ? nullptr : nat};
            for (const TreeInst& t : r.trees) r.zmin = std::min(r.zmin, t.z), r.zmax = std::max(r.zmax, t.z);
            if (r.trees.empty()) r.zmin = r.zmax = 0;
            std::lock_guard lk(mx_);
            treeDone_.push_back(std::move(r));
        });
    }
    treeWanted_ = (int)(want.size() - issued);
    // This frame's cells.
    std::vector<Trees::Cell> cells;
    for (const auto& [k, c] : treeCells_)
        if (c.slot >= 0 && c.count > 0)
            cells.push_back({(double)(int32_t)(k >> 32) * kTreeCell, (double)(int32_t)(k & 0xffffffffu) * kTreeCell, c.zmin, c.zmax, c.slot, c.count});
    trees.plan(cells, cam.xy, cam.z, (const double(*)[4])planes, wind);
}

void View3D::detailParams(float out[4]) const {
    // The camera's position modulo kDetailPeriod (the ground textures' and
    // noises' repeats divide it), which keeps float precision.
    constexpr double kDetailPeriod = 4096.0;
    out[0] = (float)(cam.xy.x - kDetailPeriod * std::floor(cam.xy.x / kDetailPeriod));
    out[1] = (float)(cam.xy.y - kDetailPeriod * std::floor(cam.xy.y / kDetailPeriod));
    out[2] = out[3] = 0.0f;
}

void View3D::prepare(SDL_GPUCommandBuffer*& cmd) {
    const double t = (double)SDL_GetTicks() / 1000.0;
    auto mark = [&](const char* n) { if (profMark) profMark(cmd, n); };
    crush_.render(cmd);
    {
        float cp[4];
        crush_.params(cam.xy.x, cam.xy.y, cp);
        grass.setCrush(crush_.texture(), crush_.sampler(), cp);
        flowers.setCrush(crush_.texture(), crush_.sampler(), cp);
    }
    grass.generate(cmd, heights_, nearest_, t);
    flowers.generate(cmd, heights_, nearest_, t);
    mark("grass, flowers: compute");
    trees.generate(cmd, t);
    mark("trees: compute");
    renderShadows(cmd);
    renderHeadlightShadows(cmd);
    mark("shadows: the sun's 3 cascades (or the headlights' 2)");
    sky.profMark = profMark;
    sky.jitter[0] = temporal ? jitter[0] : 0.0f, sky.jitter[1] = temporal ? jitter[1] : 0.0f;
    sky.prepare(cmd, skyF_, skyR_, skyU_, cam.xy.x, cam.xy.y, cam.z, viewPixelsH * aspect_, viewPixelsH);
}

void View3D::renderShadows(SDL_GPUCommandBuffer* cmd) {
    if (!shadows.active() || !terrainShadowPipe_ || wireframe) return;
    for (int k = 0; k < Shadows::kCascades; ++k) {
        if (!shadows.due(k)) continue;  // (its map from before, kept)
        SDL_GPURenderPass* pass = shadows.begin(cmd, k);
        if (!pass) continue;
        drawCasters(cmd, pass, shadows.viewProj(k),
                    [&](double x0, double y0, double z0, double x1, double y1, double z1) { return shadows.overlaps(k, x0, y0, z0, x1, y1, z1); },
                    shadows.p.distance > trees.p.slice8Dist, false, 0.0f);
        SDL_EndGPURenderPass(pass);
    }
}

// The headlights' two maps, into the sun's texture's first two layers (only
// while the sun's maps aren't in use: Headlights::update).
void View3D::renderHeadlightShadows(SDL_GPUCommandBuffer* cmd) {
    if (!headlights.shadowed() || !terrainShadowPipe_ || wireframe || !shadows.texture()) return;
    auto in = [&](double x0, double y0, double z0, double x1, double y1, double z1) { return headlights.overlaps(x0, y0, z0, x1, y1, z1); };
    SDL_GPURenderPass* pass = headlights.begin(cmd, shadows.texture());
    if (!pass) return;
    castingHeadlights_ = true;  // (not the car carrying them: they're at its front)
    for (int k = 0; k < Headlights::kLamps; ++k) {
        headlights.viewport(pass, k);
        drawCasters(cmd, pass, headlights.viewProj(k), in, false, true, headlights.p.range + 10.0f);  // (+ a crown's width)
    }
    castingHeadlights_ = false;
    SDL_EndGPURenderPass(pass);
}

// The shadow casters into a depth-only pass: the ground (the nodes the view
// selected), roads, bridges, signs, trees; those whose box `overlaps` the map's view.
void View3D::drawCasters(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16],
                         const std::function<bool(double, double, double, double, double, double)>& overlaps, bool twoPlanes, bool faceCamera,
                         float reach) {
    FrameU fu{};
    fu.cam[0] = (float)gCurveK;
    fu.cam[2] = (float)cam.z;
    fu.cam[3] = T_ ? (float)T_->waterLevel : 0.0f;
    detailParams(fu.detail);
    trees.canopyShape(fu.canopy);
    const SDL_GPUTextureSamplerBinding terrainTex[2] = {{heights_, nearest_}, {canopy_, nearest_}};
    auto meshBox = [&](const Mesh& m) {
        return overlaps(m.bounds.lo.x - cam.xy.x, m.bounds.lo.y - cam.xy.y, m.zmin - 60 - cam.z, m.bounds.hi.x - cam.xy.x, m.bounds.hi.y - cam.xy.y,
                        m.zmax + 5 - cam.z);
    };
    std::memcpy(fu.viewProj, viewProj, sizeof(fu.viewProj));
    SDL_PushGPUVertexUniformData(cmd, 0, &fu, sizeof(fu));
    // The ground (the nodes the view selected, those in this map).
    SDL_BindGPUGraphicsPipeline(pass, terrainShadowPipe_);
    SDL_BindGPUVertexSamplers(pass, 0, terrainTex, 2);
    const SDL_GPUBuffer* bound = nullptr;
    for (const NodeDraw& nd : nodes_) {
        const Tile* t = findTile(nd.key);
        const double z0 = (t ? t->zmin : -100.0) - cam.z, z1 = (t ? t->zmax : 3000.0) - cam.z;
        if (!overlaps(nd.ox - cam.xy.x, nd.oy - cam.xy.y, z0 - 200, nd.ox + nd.size - cam.xy.x, nd.oy + nd.size - cam.xy.y, z1)) continue;
        const bool whole = nd.quadrant < 0;
        SDL_GPUBuffer *VB = whole ? halfVB_ : quarterVB_, *IB = whole ? halfIB_ : quarterIB_;
        if (bound != VB) {
            SDL_GPUBufferBinding vb{VB, 0};
            SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
            SDL_GPUBufferBinding ib{IB, 0};
            SDL_BindGPUIndexBuffer(pass, &ib, SDL_GPU_INDEXELEMENTSIZE_16BIT);
            bound = VB;
        }
        const double R = range(nd.level);
        NodeU nu{};
        nu.node[0] = (float)(nd.ox - cam.xy.x), nu.node[1] = (float)(nd.oy - cam.xy.y), nu.node[2] = (float)nd.size, nu.node[3] = (float)nd.layer;
        nu.morph[0] = (float)(R * kMorphStart), nu.morph[1] = (float)R;
        nu.morph[2] = whole ? 0.0f : (float)((nd.quadrant & 1) * kGrid / 2);
        nu.morph[3] = whole ? 0.0f : (float)((nd.quadrant >> 1) * kGrid / 2);
        nu.grid[0] = (float)kGrid;
        SDL_PushGPUVertexUniformData(cmd, 1, &nu, sizeof(nu));
        SDL_DrawGPUIndexedPrimitives(pass, whole ? halfIndices_ : quarterIndices_, 1, 0, 0, 0);
    }
    // Roads, bridges, then the signs.
    for (int pass2 = 0; pass2 < 2; ++pass2) {
        SDL_GPUGraphicsPipeline* pipe = pass2 ? signShadowPipe_ : roadShadowPipe_;
        if (!pipe) continue;
        SDL_BindGPUGraphicsPipeline(pass, pipe);
        for (const Mesh* m : pass2 ? signList_ : drawList_) {
            if (!meshBox(*m)) continue;
            ObjU ou{{(float)(m->ox - cam.xy.x), (float)(m->oy - cam.xy.y), (float)(-cam.z), 0}};
            SDL_PushGPUVertexUniformData(cmd, 1, &ou, sizeof(ou));
            SDL_GPUBufferBinding vb{m->vb, 0};
            SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
            SDL_DrawGPUPrimitives(pass, m->count, 1, 0, 0);
        }
    }
    if (trafficCount_ && trafficShadowPipe_) SDL_BindGPUGraphicsPipeline(pass, trafficShadowPipe_), drawTraffic(cmd, pass, nullptr);
    if (carPosed_ && carModelShadowPipe_ && !castingHeadlights_) drawCarModel(cmd, pass, carModelShadowPipe_, true);
    trees.drawShadow(cmd, pass, viewProj, twoPlanes, faceCamera, reach);
}

void View3D::fillLit(Shadows::U& u) const {
    shadows.fill(u);
    sky.cloudShadowParams(u.cloud, cam.xy.x, cam.xy.y, cam.z);
    u.jit[0] = temporal ? 1.0f : 0.0f, u.jit[1] = (float)(frame_ % 1024);
}

void View3D::pushLit(SDL_GPUCommandBuffer* cmd) const {
    struct { SkyLight s; Shadows::U sh; Headlights::U hl; } lu;
    lu.s = sky.light();
    fillLit(lu.sh);
    headlights.fill(lu.hl);
    SDL_PushGPUFragmentUniformData(cmd, 1, &lu, sizeof(lu));
}

void View3D::renderRays(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* hdr, uint32_t w, uint32_t h) {
    if (!shadows.active() || wireframe || !sceneDist_) return;
    Shadows::U su;
    fillLit(su);
    Rays::Frame f{};
    f.f = skyF_, f.r = skyR_, f.u = skyU_;
    f.viewProj = viewProj_;
    f.camX = cam.xy.x, f.camY = cam.xy.y, f.camZ = cam.z;
    f.sun = sky.sun();
    for (int k = 0; k < 3; ++k) f.sunLin[k] = std::pow(std::max(0.0f, sky.light().sunCol[k]), 2.2f);  // (display to linear)
    f.shadowU = &su;
    f.shadowUSize = sizeof su;
    f.shadowMap = shadows.binding();
    f.cloudShadow = sky.cloudShadow();
    f.reach = shadows.p.distance;
    rays.render(cmd, hdr, sceneDist_, w, h, f);
}

bool View3D::renderAo(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* target, uint32_t w, uint32_t h, bool taa) {
    if (wireframe || !sceneColor_ || !sceneDist_) return false;
    Ssao::Frame f{};
    f.f = skyF_, f.r = skyR_, f.u = skyU_;
    f.viewProj = viewProj_;
    f.jitter[0] = jitter[0], f.jitter[1] = jitter[1];
    f.camX = cam.xy.x, f.camY = cam.xy.y, f.camZ = cam.z;
    f.taa = taa;
    return ssao.render(cmd, sceneColor_, target, sceneDist_, w, h, f);
}

void View3D::renderMotion(SDL_GPUCommandBuffer* cmd) {
    if (!motion_ || !motionPipe_) return;
    SDL_GPUColorTargetInfo ct{};
    ct.texture = motion_;
    ct.clear_color = {0, 0, 0, 0};
    ct.load_op = SDL_GPU_LOADOP_CLEAR;
    ct.store_op = SDL_GPU_STOREOP_STORE;
    SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
    if (motionCount_ && motionVb_ && sceneDist_) {
        struct { float vp[16], flat[16], prev[16]; } u;
        std::memcpy(u.vp, viewProj_, sizeof u.vp);
        std::memcpy(u.flat, viewProjFlat_, sizeof u.flat);
        std::memcpy(u.prev, haveLast_ ? lastFlat_ : viewProjFlat_, sizeof u.prev);
        SDL_BindGPUGraphicsPipeline(rp, motionPipe_);
        const SDL_GPUBufferBinding vb{motionVb_, 0};
        SDL_BindGPUVertexBuffers(rp, 0, &vb, 1);
        const SDL_GPUTextureSamplerBinding tb{sceneDist_, nearest_};
        SDL_BindGPUFragmentSamplers(rp, 0, &tb, 1);
        SDL_PushGPUVertexUniformData(cmd, 0, &u, sizeof u);
        SDL_DrawGPUPrimitives(rp, motionCount_, 1, 0, 0);
    }
    if (trafficCount_ && trafficMotionPipe_ && sceneDist_) {
        struct { float vp[16], flat[16], prev[16], sun[4]; } u;
        std::memcpy(u.vp, viewProj_, sizeof u.vp);
        std::memcpy(u.flat, viewProjFlat_, sizeof u.flat);
        std::memcpy(u.prev, haveLast_ ? lastFlat_ : viewProjFlat_, sizeof u.prev);
        for (int k = 0; k < 3; ++k) u.sun[k] = sky.sun()[k];
        u.sun[3] = 0;
        const SDL_GPUTextureSamplerBinding tb{sceneDist_, nearest_};
        SDL_BindGPUGraphicsPipeline(rp, trafficMotionPipe_);
        SDL_BindGPUFragmentSamplers(rp, 0, &tb, 1);
        SDL_PushGPUVertexUniformData(cmd, 0, &u, sizeof u);
        drawTraffic(cmd, rp, nullptr);
    }
    if (carPosed_ && carModelMotionPipe_ && sceneDist_) {  // (the driven car's model: its own motion)
        struct { float vp[16], flat[16], prev[16], sun[4]; } u{};
        std::memcpy(u.vp, viewProj_, sizeof u.vp);
        std::memcpy(u.flat, viewProjFlat_, sizeof u.flat);
        std::memcpy(u.prev, haveLast_ ? lastFlat_ : viewProjFlat_, sizeof u.prev);
        SDL_BindGPUGraphicsPipeline(rp, carModelMotionPipe_);
        const SDL_GPUTextureSamplerBinding tb{sceneDist_, nearest_};
        SDL_BindGPUFragmentSamplers(rp, 0, &tb, 1);
        SDL_PushGPUVertexUniformData(cmd, 0, &u, sizeof u);
        drawCarModel(cmd, rp, nullptr, false);
    }
    SDL_EndGPURenderPass(rp);
    std::memcpy(lastFlat_, viewProjFlat_, sizeof lastFlat_);
    haveLast_ = true;
}

void View3D::setScene(Gpu& gpu, SDL_GPUTexture* color, SDL_GPUTexture* dist, uint32_t w, uint32_t h) {
    sceneColor_ = color, sceneDist_ = dist;
    if (motion_) SDL_ReleaseGPUTexture(gpu.device(), motion_);
    motion_ = gpu.texture(w, h, SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
    if (ssr_) SDL_ReleaseGPUTexture(gpu.device(), ssr_);
    ssrW_ = std::max(1u, (w + 1) / 2), ssrH_ = std::max(1u, (h + 1) / 2);
    ssr_ = gpu.texture(ssrW_, ssrH_, SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
}

void View3D::render(SDL_GPUCommandBuffer*& cmd, SDL_GPURenderPass* pass, const std::function<void()>& endOpaque,
                    const std::function<SDL_GPURenderPass*()>& beginSeeThrough) {
    FrameU fu{};
    std::memcpy(fu.viewProj, viewProj_, sizeof(viewProj_));
    fu.cam[0] = (float)gCurveK;  // (the Earth's curvature)
    fu.cam[2] = (float)cam.z;
    fu.cam[3] = T_ ? (float)T_->waterLevel : 0.0f;
    detailParams(fu.detail);
    fu.detail[2] = (float)(2.0 * std::tan(0.5 * cam.fovY) / std::max(1.0, viewPixelsH));  // (the wires: m a pixel covers per m away)
    FragU fr{};
    for (int k = 0; k < 3; ++k) fr.sun[k] = sky.lightDir()[k], fr.fogColor[k] = sky.fog()[k];
    pushLit(cmd);  // (every lit shader's slot 1, for the whole pass)
    const SDL_GPUTextureSamplerBinding shadowMaps[2] = {shadows.binding(), sky.cloudShadow()};  // (the clouds' after the sun's, in every lit shader)
    const SDL_GPUTextureSamplerBinding& shadowMap = shadowMaps[0];
    fr.ground[0] = groundTexture && grassDiff_ ? 1.0f : 0.0f;
    fr.ground[1] = std::max(0.25f, groundTile), fr.ground[2] = std::max(1.0f, groundScaleFrom), fr.ground[3] = groundNormal;
    std::memcpy(fr.groundMore, grassMean_, sizeof(fr.groundMore));
    fr.groundMore[3] = std::max(0.0f, groundScaleRate);
    {
        const ScatterParams& gp = grass.p;
        const double a = gp.windDirDeg * 3.14159265358979 / 180.0;
        fr.wind[0] = (float)std::cos(a), fr.wind[1] = (float)std::sin(a), fr.wind[2] = gp.wind;
        fr.wind[3] = (float)std::fmod((double)SDL_GetTicks() / 1000.0, 3600.0) * gp.windSpeed;  // (as scatter.comp has it)
        fr.windMore[0] = gp.on ? gp.groundWind : 0.0f, fr.windMore[1] = std::max(1.0f, gp.groundWindTo), fr.windMore[2] = fr.windMore[3] = 0;
        for (int k = 0; k < 3; ++k) fr.grassMul[k] = gp.colorMul[k];
        fr.grassMul[3] = 0;
        float det[4];
        detailParams(det);
        fr.camMod[0] = det[0], fr.camMod[1] = det[1], fr.camMod[2] = fr.camMod[3] = 0;
    }
    trees.canopyShape(fu.canopy);
    trees.canopyColor(fr.canopyCol);
    for (int k = 0; k < kSurfaces; ++k) {
        static constexpr float kRepeat[kSurfaces] = {2.048f, 2.56f, 8.192f, 1.0f, 4.096f, 4.096f, 2.048f};  // (the forest floor's: the grass's, terrain.frag)
        for (int c = 0; c < 3; ++c) fr.surf[k][c] = surfaceMean_[k][c];
        fr.surf[k][3] = surfaceOk_[k] ? kRepeat[k] : 0.0f;  // (0: off)
    }
    fr.surfMore[0] = (float)cam.z, fr.surfMore[1] = fr.surfMore[2] = fr.surfMore[3] = 0;
    fr.canopyMore[0] = std::max(1.0f, trees.p.crownSize), fr.canopyMore[1] = std::clamp(trees.p.crownContrast, 0.0f, 1.0f);
    fr.params[0] = (float)(1.0 / (viewDistance * 0.75));  // fog thickens toward the view distance
    fr.params[2] = wireframe ? 1.0f : 0.0f;
    fr.params[1] = fu.cam[3];
    // Where the shader may cut the ground for a tunnel opening (a circle
    // per portal, around the reach it tests: 6 m in front of the face to
    // 25 m in); a node clear of all of them draws without the cut.
    struct Cut { double x, y, r; };
    std::vector<Cut> cuts;
    {  // the portals nearest the camera
        std::vector<std::pair<double, const Portal*>> near;
        for (const Portal& p : portals_)
            if (const double d = dist(p.c, cam.xy); d < 6000.0) near.push_back({d, &p});
        std::sort(near.begin(), near.end(), [](auto& a, auto& b) { return a.first < b.first; });
        const int np = std::min((int)near.size(), kMaxPortals);
        for (int i = 0; i < np; ++i) {
            const Portal& p = *near[i].second;
            float* a = fr.portals[3 * i];
            float* b = fr.portals[3 * i + 1];
            float* c = fr.portals[3 * i + 2];
            c[0] = (float)p.grade, c[1] = (float)p.bank, c[2] = c[3] = 0.0f;
            a[0] = (float)(p.c.x - cam.xy.x), a[1] = (float)(p.c.y - cam.xy.y), a[2] = (float)(p.roof - cam.z), a[3] = (float)p.hw;
            // The vault's shape (the shader reaches from a little in front of
            // the face to well into the hill).
            b[0] = (float)p.dir.x, b[1] = (float)p.dir.y, b[2] = (float)p.rise, b[3] = (float)p.wall;
            cuts.push_back({p.c.x + p.dir.x * 9.5, p.c.y + p.dir.y * 9.5, std::hypot(15.5, p.hw) + 2.0});
        }
        fr.params[3] = (float)np;
    }
    SDL_PushGPUVertexUniformData(cmd, 0, &fu, sizeof(fu));
    SDL_PushGPUFragmentUniformData(cmd, 0, &fr, sizeof(fr));

    SDL_GPUTextureSamplerBinding hb{heights_, nearest_};
    const SDL_GPUTextureSamplerBinding terrainTex[2] = {{heights_, nearest_}, {canopy_, nearest_}};
    // One pass over the selected nodes with a grid mesh (whole node, or a
    // quadrant of it); `cells` is the mesh's cells per node side; level 0
    // may use a finer grid (fineCells, its buffers).
    struct GridSet { int cells; SDL_GPUBuffer *wholeVB, *wholeIB; uint32_t wholeN; SDL_GPUBuffer *halfVB, *halfIB; uint32_t halfN; };
    // cut: -1 every node, 0 those clear of the tunnel openings, 1 those touching one.
    auto touchesCut = [&](const NodeDraw& nd) {
        for (const Cut& c : cuts) {
            const double dx = c.x - std::clamp(c.x, nd.ox, nd.ox + nd.size), dy = c.y - std::clamp(c.y, nd.oy, nd.oy + nd.size);
            if (dx * dx + dy * dy < c.r * c.r) return true;
        }
        return false;
    };
    auto drawNodes = [&](bool waterPass, const GridSet& fine, const GridSet& coarse, int cut = -1) {
        if (waterPass) SDL_BindGPUVertexSamplers(pass, 0, &hb, 1);
        else SDL_BindGPUVertexSamplers(pass, 0, terrainTex, 2);  // (and the canopy's cover)
        if (waterPass) SDL_BindGPUFragmentSamplers(pass, 0, &hb, 1);  // (the ground under each pixel)
        const SDL_GPUBuffer* bound = nullptr;
        int drawn = 0;
        int64_t tris = 0;
        for (const NodeDraw& nd : nodes_) {
            if (waterPass && !nd.wet) continue;
            if (cut >= 0 && touchesCut(nd) != (cut == 1)) continue;
            const bool whole = nd.quadrant < 0;
            const GridSet& G = nd.level == 0 ? fine : coarse;
            const int cells = G.cells;
            SDL_GPUBuffer *VB = whole ? G.wholeVB : G.halfVB, *IB = whole ? G.wholeIB : G.halfIB;
            const uint32_t wholeN = G.wholeN, halfN = G.halfN;
            if (bound != VB) {
                SDL_GPUBufferBinding vb{VB, 0};
                SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
                SDL_GPUBufferBinding ib{IB, 0};
                SDL_BindGPUIndexBuffer(pass, &ib, SDL_GPU_INDEXELEMENTSIZE_16BIT);
                bound = VB;
            }
            const double R = range(nd.level);
            NodeU nu{};
            nu.node[0] = (float)(nd.ox - cam.xy.x);
            nu.node[1] = (float)(nd.oy - cam.xy.y);
            nu.node[2] = (float)nd.size;
            nu.node[3] = (float)nd.layer;
            nu.morph[0] = (float)(R * kMorphStart);
            nu.morph[1] = (float)R;
            nu.morph[2] = whole ? 0.0f : (float)((nd.quadrant & 1) * cells / 2);
            nu.morph[3] = whole ? 0.0f : (float)((nd.quadrant >> 1) * cells / 2);
            nu.grid[0] = (float)cells;
            nu.grid[1] = nd.level == 0 && grass.masks() ? 1.0f : 0.0f;  // (the tile's grass mask: the road clearing, for the gravel)
            SDL_PushGPUVertexUniformData(cmd, 1, &nu, sizeof(nu));
            SDL_DrawGPUIndexedPrimitives(pass, whole ? wholeN : halfN, 1, 0, 0, 0);
            ++drawn;
            tris += (whole ? wholeN : halfN) / 3;
        }
        (waterPass ? waterTris_ : terrainTris_) += tris;
        if (waterPass) waterDrawn_ = drawn;
    };
    // The ground: nodes clear of the tunnel openings with the variant
    // without the discard, then the rest.
    terrainTris_ = 0;
    const GridSet coarseG{kGrid, halfVB_, halfIB_, halfIndices_, quarterVB_, quarterIB_, quarterIndices_}, &fineG = coarseG;
    auto bindGround = [&] {
        if (grassDiff_ && grassNrm_ && repeat_ && repeatPlain_) {
            SDL_GPUTextureSamplerBinding gt[3] = {{grassDiff_, repeat_}, {grassDiff_, repeatPlain_}, {grassNrm_, repeatPlain_}};
            SDL_BindGPUFragmentSamplers(pass, 0, gt, 3);
        }
    };
    const SDL_GPUTextureSamplerBinding coverTex[4] = {{cover_, clampLinear_}, {slope_, clampLinear_}, {canopyCol_, repeat_}, {canopyNrm_, repeat_}};
    const SDL_GPUTextureSamplerBinding maskTex{grass.masks() ? grass.masks() : cover_, clampLinear_};  // (binding 9)
    SDL_GPUTextureSamplerBinding surfaceTex[2 * kSurfaces];  // (each: colour, normals)
    for (int k = 0; k < kSurfaces; ++k) surfaceTex[2 * k] = {surfaceDiff_[k], repeat_}, surfaceTex[2 * k + 1] = {surfaceNrm_[k], repeatPlain_};
    // (--profile: the pass ended and begun again between the things in it; the frame's uniforms pushed again)
    auto split = [&](const char* n) {
        if (!profSplit) return;
        pass = profSplit(cmd, n);
        SDL_PushGPUVertexUniformData(cmd, 0, &fu, sizeof(fu));
        SDL_PushGPUFragmentUniformData(cmd, 0, &fr, sizeof(fr));
        pushLit(cmd);
    };
    split("(opaque: cleared, stored)");
    split("(opaque: an empty split: each opaque line's overhead)");
    if (wireframe || !terrainFastPipe_) {
        SDL_BindGPUGraphicsPipeline(pass, wireframe && terrainWirePipe_ ? terrainWirePipe_ : terrainPipe_);
        bindGround();
        SDL_BindGPUFragmentSamplers(pass, 3, coverTex, 4);
        SDL_BindGPUFragmentSamplers(pass, 7, shadowMaps, 2);
        SDL_BindGPUFragmentSamplers(pass, 9, &maskTex, 1);
        SDL_BindGPUFragmentSamplers(pass, 10, surfaceTex + 2, 6);  // (the gravel by the roads, rock, the forest floor)
        drawNodes(false, fineG, coarseG);
    } else {
        SDL_BindGPUGraphicsPipeline(pass, terrainFastPipe_);
        bindGround();
        SDL_BindGPUFragmentSamplers(pass, 3, coverTex, 4);
        SDL_BindGPUFragmentSamplers(pass, 7, shadowMaps, 2);
        SDL_BindGPUFragmentSamplers(pass, 9, &maskTex, 1);
        SDL_BindGPUFragmentSamplers(pass, 10, surfaceTex + 2, 6);  // (the gravel by the roads, rock, the forest floor)
        drawNodes(false, fineG, coarseG, 0);
        SDL_BindGPUGraphicsPipeline(pass, terrainPipe_);
        bindGround();
        SDL_BindGPUFragmentSamplers(pass, 3, coverTex, 4);
        SDL_BindGPUFragmentSamplers(pass, 7, shadowMaps, 2);
        SDL_BindGPUFragmentSamplers(pass, 9, &maskTex, 1);
        SDL_BindGPUFragmentSamplers(pass, 10, surfaceTex + 2, 6);  // (the gravel by the roads, rock, the forest floor)
        drawNodes(false, fineG, coarseG, 1);
    }

    split("opaque: terrain");
    SDL_BindGPUGraphicsPipeline(pass, wireframe && roadWirePipe_ ? roadWirePipe_ : roadPipe_);
    bindGround();  // (a dirt track's grass)
    SDL_BindGPUFragmentSamplers(pass, 3, shadowMaps, 2);
    SDL_BindGPUFragmentSamplers(pass, 5, surfaceTex, 4);       // (asphalt, gravel)
    SDL_BindGPUFragmentSamplers(pass, 9, surfaceTex + 8, 6);   // (the concretes)
    for (const Mesh* m : drawList_) {
        ObjU ou{{(float)(m->ox - cam.xy.x), (float)(m->oy - cam.xy.y), (float)(-cam.z), 0}};
        SDL_PushGPUVertexUniformData(cmd, 1, &ou, sizeof(ou));
        SDL_GPUBufferBinding vb{m->vb, 0};
        SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
        SDL_DrawGPUPrimitives(pass, m->count, 1, 0, 0);
    }
    if (trafficCount_ && trafficPipe_ && !wireframe) {  // (the same lighting as the roads: road.frag, its bindings as they are)
        SDL_BindGPUGraphicsPipeline(pass, trafficPipe_);
        bindGround();
        SDL_BindGPUFragmentSamplers(pass, 3, shadowMaps, 2);
        drawTraffic(cmd, pass, nullptr);
    }
    if (carPosed_ && carModelPipe_ && !wireframe) {
        SDL_BindGPUGraphicsPipeline(pass, carModelPipe_);
        bindGround();
        SDL_BindGPUFragmentSamplers(pass, 3, shadowMaps, 2);
        drawCarModel(cmd, pass, nullptr, false);
    }
    // The signals' lit lenses (which are lit: lamp.vert, from the time).
    if (lampPipe_ && signals.on && !wireframe) {
        bool bound = false;
        for (const Mesh* m : drawList_) {
            if (!m->lampCount) continue;
            if (!bound) {
                SDL_BindGPUGraphicsPipeline(pass, lampPipe_);
                const double cyc = std::max(1.0, signals.cycle());
                const float lu[8] = {(float)std::fmod(simClock_ + signals.timeShift, cyc), (float)cyc, signals.greenMajor,
                                     signals.greenMinor, signals.amber, signals.allRed, signals.intensity, signals.minPixels};
                SDL_PushGPUVertexUniformData(cmd, 2, lu, sizeof(lu));
                bound = true;
            }
            ObjU ou{{(float)(m->ox - cam.xy.x), (float)(m->oy - cam.xy.y), (float)(-cam.z), 0}};
            SDL_PushGPUVertexUniformData(cmd, 1, &ou, sizeof(ou));
            SDL_GPUBufferBinding vb{m->lampVb, 0};
            SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
            SDL_DrawGPUPrimitives(pass, m->lampCount, 1, 0, 0);
        }
    }
    // Sign panels: cut out of their pictures (alpha to coverage).
    if (signPipe_ && !signList_.empty()) {
        SDL_BindGPUGraphicsPipeline(pass, signPipe_);
        SDL_GPUTextureSamplerBinding tb{signAtlas_, signSampler_};
        SDL_BindGPUFragmentSamplers(pass, 0, &tb, 1);
        SDL_BindGPUFragmentSamplers(pass, 1, shadowMaps, 2);
        for (const Mesh* m : signList_) {
            ObjU ou{{(float)(m->ox - cam.xy.x), (float)(m->oy - cam.xy.y), (float)(-cam.z), 0}};
            SDL_PushGPUVertexUniformData(cmd, 1, &ou, sizeof(ou));
            SDL_GPUBufferBinding vb{m->vb, 0};
            SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
            SDL_DrawGPUPrimitives(pass, m->count, 1, 0, 0);
        }
    }
    // Grass (its own uniforms; the water's pipeline pushes its own again).
    split("opaque: roads, bridges, signs");
    grass.draw(cmd, pass, viewProj_, sky.lightDir(), sky.fog(), fr.params[0], wireframe);
    split("opaque: grass");
    flowers.draw(cmd, pass, viewProj_, sky.lightDir(), sky.fog(), fr.params[0], wireframe);
    split("opaque: flowers");
    trees.draw(cmd, pass, viewProj_, sky.lightDir(), sky.fog(), fr.params[0], wireframe);
    split("opaque: trees");
    // The sky where nothing opaque is (before the see-through water and wires),
    // then the clouds over everything drawn, at their own depth: in front of a
    // far mountain, behind a near one.
    if (!wireframe) {
        sky.draw(cmd, pass, skyF_, skyR_, skyU_, cam.xy.x, cam.xy.y, cam.z, viewPixelsH);
        sky.drawClouds(cmd, pass, skyF_, skyR_, skyU_, cam.xy.x, cam.xy.y, cam.z, viewPixelsH, nearZ_);
    }
    // The opaque pass ends (its colour and distances resolved for the water to read); the see-through one begins.
    endOpaque();
    auto pushFrame = [&] {
        SDL_PushGPUVertexUniformData(cmd, 0, &fu, sizeof(fu));
        SDL_PushGPUFragmentUniformData(cmd, 0, &fr, sizeof(fr));
        pushLit(cmd);
    };
    Water::U wu;
    {
        float det[4];
        detailParams(det);
        water.fill(wu, viewProj_, det, (double)SDL_GetTicks() / 1000.0, sky.cubeReady());
    }
    const GridSet wg{kWaterMesh, waterVB_, waterIB_, waterIndices_, waterHalfVB_, waterHalfIB_, waterHalfIndices_};
    // The reflections, traced at half the resolution in a pass of their own
    // (the water's mesh again: each pixel's waves and reflected ray as the
    // water's pass has them; premultiplied by how sure the hit is).
    const bool trace = drawWater && sceneColor_ && sceneDist_ && ssr_ && waterTracePipe_ && water.p.reflections && !wireframe;
    if (trace) {
        SDL_GPUColorTargetInfo ct{};
        ct.texture = ssr_;
        ct.clear_color = {0, 0, 0, 0};
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        pushFrame();
        SDL_BindGPUGraphicsPipeline(pass, waterTracePipe_);
        const SDL_GPUTextureSamplerBinding wt[7] = {water.waves(), {sceneColor_, clampLinear_}, {sceneDist_, nearest_}, sky.cube(),
                                                    {sceneColor_, clampLinear_}, shadowMap, shadowMaps[1]};  // (slot 5 unread here: ssr_ is the target)
        SDL_BindGPUFragmentSamplers(pass, 1, wt, 7);
        SDL_PushGPUFragmentUniformData(cmd, 2, &wu, sizeof(wu));
        drawNodes(true, wg, wg);
        SDL_EndGPURenderPass(pass);
        if (profMark) profMark(cmd, "water: reflections trace (half)");
    }
    pass = beginSeeThrough();
    if (!pass) return;
    // The driven car's reflections, over it (carrefl.frag: as the water's, traced through the opaque pass).
    if (carPosed_ && carReflPipe_ && carReflections && sceneColor_ && sceneDist_ && !wireframe && !cockpitOn()) {  // (the cockpit: over the cabin, not under it)
        pushFrame();
        struct { float vp[16], fog[4], p[4]; } ru{};
        std::memcpy(ru.vp, viewProj_, sizeof ru.vp);
        for (int k = 0; k < 3; ++k) ru.fog[k] = sky.fog()[k];
        ru.fog[3] = fr.params[0];
        ru.p[0] = sky.cubeReady() ? 1.0f : 0.0f, ru.p[1] = temporal ? 1.0f : 0.0f, ru.p[2] = 1.0f;
        SDL_BindGPUGraphicsPipeline(pass, carReflPipe_);
        const SDL_GPUTextureSamplerBinding rt[3] = {{sceneColor_, clampLinear_}, {sceneDist_, nearest_}, sky.cube()};
        SDL_BindGPUFragmentSamplers(pass, 0, rt, 3);
        SDL_PushGPUFragmentUniformData(cmd, 0, &ru, sizeof ru);
        drawCarModel(cmd, pass, nullptr, false);
    }
    pushFrame();
    // The water last, see-through, over the ground and the roads (piers,
    // abutments) already drawn; where it's under the ground the depth test
    // throws it out before it's shaded.
    waterDrawn_ = 0;
    waterTris_ = 0;
    if (drawWater && sceneColor_ && sceneDist_) {
        SDL_BindGPUGraphicsPipeline(pass, wireframe && waterWirePipe_ ? waterWirePipe_ : waterPipe_);
        // Its textures after the heights (drawNodes binds those): waves, the opaque pass's colour and distances, the sky's cube, the shadows.
        // Its textures after the heights (drawNodes binds those): waves, the opaque pass's colour and distances, the sky's cube,
        // the reflections traced (none: the opaque colour, read with no weight), the shadows.
        wu.more[0] = trace ? 1.0f : 0.0f;
        const SDL_GPUTextureSamplerBinding wt[7] = {water.waves(), {sceneColor_, clampLinear_}, {sceneDist_, nearest_}, sky.cube(),
                                                    {trace ? ssr_ : sceneColor_, clampLinear_}, shadowMap, shadowMaps[1]};
        SDL_BindGPUFragmentSamplers(pass, 1, wt, 7);
        SDL_PushGPUFragmentUniformData(cmd, 2, &wu, sizeof(wu));
        drawNodes(true, wg, wg);
    }
    // Wind lines: see-through, no depth writes, in the air over all of it.
    {
        const SkyLight L = sky.light();
        windLines.draw(cmd, pass, viewProj_, L.sunCol, L.ambCol, fu.detail[2]);
        pushFrame();  // (it pushed its own block into the vertex slot the frame's in: the wires after it read that)
    }
    // Power line wires: see-through (a far one fades), last of all: they write no depth, so whatever
    // is drawn after them (foliage behind them, the water) would paint over them.
    if (powerWirePipe_ && !wireList_.empty()) {
        SDL_BindGPUGraphicsPipeline(pass, powerWirePipe_);
        for (const Mesh* m : wireList_) {
            ObjU ou{{(float)(m->ox - cam.xy.x), (float)(m->oy - cam.xy.y), (float)(-cam.z), 0}};
            SDL_PushGPUVertexUniformData(cmd, 1, &ou, sizeof(ou));
            SDL_GPUBufferBinding vb{m->vb, 0};
            SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
            SDL_DrawGPUPrimitives(pass, m->count, 1, 0, 0);
        }
    }
}

}  // namespace rg

namespace rg {

namespace {
bool insidePoly(const std::vector<V2>& poly, V2 p) {
    bool in = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
        if ((poly[i].y > p.y) != (poly[j].y > p.y) && p.x < (poly[j].x - poly[i].x) * (p.y - poly[i].y) / (poly[j].y - poly[i].y) + poly[i].x) in = !in;
    return in;
}
uint64_t physKey(int64_t x, int64_t y) { return ((uint64_t)(uint32_t)(int32_t)x << 32) | (uint32_t)(int32_t)y; }
}  // namespace

void View3D::releaseProps(RoadProps& rp) {
    for (auto& [ck, pc] : rp.cells) {
        if (pc.post.vb) gpu_->releaseBuffer(pc.post.vb);
        if (pc.panel.vb) gpu_->releaseBuffer(pc.panel.vb);
    }
    rp.cells.clear();
}

void View3D::propCells(RoadProps& rp, uint64_t onlyCell, bool all) {
    constexpr double C = kRoadCell;
    auto cellOf = [&](const Prop& p) { return ((uint64_t)(uint32_t)(int32_t)std::floor(p.x / C) << 32) | (uint32_t)(int32_t)std::floor(p.y / C); };
    struct Data { std::vector<uint8_t> v, pn; double ox, oy; };
    std::unordered_map<uint64_t, Data> data;
    for (const Prop& p : rp.props) {
        const uint64_t ck = cellOf(p);
        if (!all && ck != onlyCell) continue;
        Data& d = data[ck];
        if (d.v.empty() && d.pn.empty()) d.ox = (int32_t)(uint32_t)(ck >> 32) * C, d.oy = (int32_t)(uint32_t)ck * C;
        if (loose_.count(p.id)) continue;
        double R[9];
        standingFrame(p, R);
        placeProp(p, R, p.x, p.y, p.z, d.ox, d.oy, d.v, d.pn);
    }
    if (all) releaseProps(rp);
    auto make = [&](Mesh& m, const std::vector<uint8_t>& b, size_t stride, double ox, double oy) {
        if (m.vb) gpu_->releaseBuffer(m.vb), m.vb = nullptr;
        m.count = (uint32_t)(b.size() / stride);
        if (!m.count) return;
        m.vb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)b.size());
        gpu_->uploadBuffer(m.vb, b.data(), (uint32_t)b.size());
        m.ox = ox, m.oy = oy;
        Box bb;
        double z0 = 1e30, z1 = -1e30;
        for (size_t q = 0; q + stride <= b.size(); q += stride) {
            float v[3];
            std::memcpy(v, b.data() + q, 12);
            bb.add(V2{ox + v[0], oy + v[1]});
            z0 = std::min(z0, (double)v[2]), z1 = std::max(z1, (double)v[2]);
        }
        m.bounds = bb, m.zmin = z0, m.zmax = z1, m.lastSeen = frame_;
    };
    for (auto& [ck, d] : data) {
        PropCell& pc = rp.cells[ck];
        make(pc.post, d.v, kVtxBytes, d.ox, d.oy);
        make(pc.panel, d.pn, sizeof(SignVtx), d.ox, d.oy);
        // (the post's mesh carries the cell's bounds for its culling: both, then)
        if (pc.post.vb && pc.panel.vb) {
            pc.post.bounds.add(pc.panel.bounds.lo), pc.post.bounds.add(pc.panel.bounds.hi);
            pc.post.zmin = std::min(pc.post.zmin, pc.panel.zmin), pc.post.zmax = std::max(pc.post.zmax, pc.panel.zmax);
        }
    }
}

void View3D::setProps(uint64_t road, std::vector<Prop>&& v) {
    // (its standing props' bodies go: made again where they are now)
    for (auto it = propBodies_.begin(); it != propBodies_.end();)
        if (it->second.road == road) phys_->removeBody(it->second.body), it = propBodies_.erase(it);
        else ++it;
    RoadProps& rp = props_[road];
    rp.props = std::move(v);
    rp.bounds = Box{};
    for (Prop& p : rp.props) {
        p.id = hashCombine(road, hashCombine((uint64_t)std::llround(p.x * 10), (uint64_t)std::llround(p.y * 10)));
        rp.bounds.add(V2{p.x, p.y});
    }
    propCells(rp, 0, true);
    static const bool list = std::getenv("RG_PROPS") != nullptr;  // (debugging: where they stand)
    if (list)
        for (const Prop& p : rp.props) std::printf("prop %s at %.1f %.1f %.1f\n", p.panels.empty() ? (p.boxes.size() && p.boxes[0].mass > 5 ? "drum" : "post") : "sign", p.x, p.y, p.z);
}

void View3D::updateProps() {
    if (!phys_) return;
    if (!physOn || !phys_->hasCar()) {
        for (auto& [id, b] : propBodies_) phys_->removeBody(b.body);
        propBodies_.clear();
        for (auto& [id, lp] : loose_)
            if (lp.body >= 0) phys_->removeBody(lp.body), lp.body = -1;
        return;
    }
    const PhysVec car = phys_->carPosition();
    auto d2 = [&](double x, double y) { return (x - car.x) * (x - car.x) + (y - car.y) * (y - car.y); };
    // Bodies for the standing props near the car (asleep, sat on the ground
    // as the physics has it), let go of further off.
    if (frame_ % 8 == 0) {
        constexpr double kNear = 45.0, kFar = 70.0;
        for (auto& [rk, rp] : props_) {
            if (rp.props.empty() || !rp.bounds.expanded(kNear).contains(V2{car.x, car.y})) continue;
            for (size_t i = 0; i < rp.props.size(); ++i) {
                const Prop& p = rp.props[i];
                if (d2(p.x, p.y) > kNear * kNear || propBodies_.count(p.id) || loose_.count(p.id)) continue;
                double g;
                if (!phys_->groundBelow(p.x, p.y, p.z + p.base + 1.5, 4.0, g)) continue;  // (its ground not in yet)
                const double dz = g + 0.004 - (p.z + p.base);
                const int b = phys_->addProp({p.x, p.y, p.z + dz}, p.yaw, p.boxes);
                if (b >= 0) propBodies_[p.id] = {b, rk, i};
            }
        }
        for (auto it = propBodies_.begin(); it != propBodies_.end();) {
            const PhysVec at = phys_->position(it->second.body);
            if (d2(at.x, at.y) > kFar * kFar) phys_->removeBody(it->second.body), it = propBodies_.erase(it);
            else ++it;
        }
    }
    // Hit (awake, and moved off where it stood): loose from now on; its standing mesh without it.
    for (auto it = propBodies_.begin(); it != propBodies_.end();) {
        double R[9];
        PhysVec f;
        auto rp = props_.find(it->second.road);
        if (!phys_->propPose(it->second.body, R, f) || rp == props_.end()) { ++it; continue; }
        const Prop& p = rp->second.props[it->second.index];
        double R0[9];
        standingFrame(p, R0);
        const double moved = std::hypot(f.x - p.x, f.y - p.y), tilt = 1.0 - R[8];
        if (moved < 0.03 && tilt < 0.002) { ++it; continue; }
        // The small ones (no panels: drums, posts) thrown clear of the car, ahead and to the side it was hit on, tumbling.
        if (p.panels.empty()) {
            const double sp = std::abs(phys_->carSpeed()), yw = phys_->carYaw();
            if (sp > 2.0) {
                const double fx = std::cos(yw), fy = std::sin(yw);
                double sx = f.x - car.x, sy = f.y - car.y;
                const double ahead = sx * fx + sy * fy;
                sx -= ahead * fx, sy -= ahead * fy;  // (its side of the car)
                const double sl = std::max(1e-6, std::hypot(sx, sy));
                sx /= sl, sy /= sl;
                const double h = (double)(p.id & 0xffff) / 65535.0 - 0.5;
                phys_->setVelocity(it->second.body, {fx * sp * 1.15 + sx * sp * 0.35, fy * sp * 1.15 + sy * sp * 0.35, std::min(6.0, 0.3 * sp)},
                                   {-fy * sp * 0.6 + h, fx * sp * 0.6 - h, h * 4.0});
            }
        }
        LooseProp& lp = loose_[p.id];
        lp.p = p, lp.body = it->second.body;
        std::memcpy(lp.R, R, sizeof R);
        lp.foot[0] = f.x, lp.foot[1] = f.y, lp.foot[2] = f.z;
        constexpr double C = kRoadCell;
        propCells(rp->second, ((uint64_t)(uint32_t)(int32_t)std::floor(p.x / C) << 32) | (uint32_t)(int32_t)std::floor(p.y / C), false);
        looseDirty_ = true;
        it = propBodies_.erase(it);
    }
    // The loose ones moving: where they are; let go of (left lying) once well behind.
    for (auto& [id, lp] : loose_) {
        if (lp.body < 0) continue;
        PhysVec f;
        if (phys_->propPose(lp.body, lp.R, f)) lp.foot[0] = f.x, lp.foot[1] = f.y, lp.foot[2] = f.z, looseDirty_ = true;
        if (d2(lp.foot[0], lp.foot[1]) > 90.0 * 90.0) phys_->removeBody(lp.body), lp.body = -1;
    }
}

// The loose props as they lie (or fly), one mesh (and one of panels) round the camera.
void View3D::buildLoose() {
    looseDirty_ = false;
    std::vector<uint8_t> v, pn;
    const double ox = std::floor(cam.xy.x), oy = std::floor(cam.xy.y);
    for (const auto& [id, lp] : loose_) {
        if ((lp.foot[0] - cam.xy.x) * (lp.foot[0] - cam.xy.x) + (lp.foot[1] - cam.xy.y) * (lp.foot[1] - cam.xy.y) > 800.0 * 800.0) continue;
        placeProp(lp.p, lp.R, lp.foot[0], lp.foot[1], lp.foot[2], ox, oy, v, pn);
    }
    auto make = [&](Mesh& m, const std::vector<uint8_t>& b) {
        if (m.vb) gpu_->releaseBuffer(m.vb), m.vb = nullptr;
        m.count = (uint32_t)(b.size() / (&m == &loosePost_ ? kVtxBytes : sizeof(SignVtx)));
        if (!m.count) return;
        m.vb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)b.size());
        gpu_->uploadBuffer(m.vb, b.data(), (uint32_t)b.size());
        m.ox = ox, m.oy = oy;
        m.bounds = Box{{ox - 820, oy - 820}, {ox + 820, oy + 820}};
        m.zmin = -1e4, m.zmax = 1e4;
    };
    make(loosePost_, v);
    make(loosePanel_, pn);
}

void View3D::setSolids(uint64_t group, std::vector<Builder::Solid>&& v) {
    if (!physOn) return;
    auto& g = solids_[group];
    for (auto& [c, list] : g) solidsDirty_.insert(c);
    g.clear();
    for (const Builder::Solid& s : v) {
        const double mx = 0.5 * (s.a.x + s.b.x), my = 0.5 * (s.a.y + s.b.y);
        const uint64_t c = physKey((int64_t)std::floor(mx / kPhysCell), (int64_t)std::floor(my / kPhysCell));
        g[c].push_back({{s.a.x, s.a.y, s.a.z}, {s.b.x, s.b.y, s.b.z}, s.w, s.h});
        solidsDirty_.insert(c);
    }
    if (g.empty()) solids_.erase(group);
}

void View3D::updatePhysics(const Terrain& T, Workers& workers, V2 focus, const std::vector<RoadRef>& roads,
                           const std::vector<Intersection>& ixs) {
    if (!phys_) {
        phys_ = std::make_unique<Physics>();
        // (the driven car's model, and its build)
        if (!carName.empty() && carName != "box") {
            carModelOk_ = loadCarModel(carName, carModel_) && !carModel_.verts.empty();
            if (carModelOk_) {
                carBodyVerts_ = (uint32_t)carModel_.verts.size();  // (the cabin after: drawn only in the cockpit view)
                buildInterior(carName, carModel_, cabin_);
                const uint32_t bytes = (uint32_t)(carModel_.verts.size() * sizeof(CarVertex));
                carModelVb_ = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, bytes);
                gpu_->uploadBuffer(carModelVb_, carModel_.verts.data(), bytes);
                phys_->setCarSpec(carModel_.spec);
            } else {
                std::string all;
                for (const std::string& n : carModelNames()) all += " " + n;
                std::fprintf(stderr, "car: no model '%s' (there are:%s); the placeholder boxes instead\n", carName.c_str(), all.c_str());
            }
        }
    }
    std::vector<PhysDone> done;
    {
        std::lock_guard lk(mx_);
        done.swap(physDone_);
    }
    for (PhysDone& d : done) {
        auto it = physCells_.find(d.key);
        if (it == physCells_.end()) continue;
        it->second.inflight = false;
        if (d.ver != it->second.ver) continue;  // (changed since: made again)
        phys_->addCell(d.key, std::move(d.cell));
        if (!it->second.loaded) solidsDirty_.insert(d.key);
        it->second.loaded = d.ver;
        physMs_ += d.ms, ++physBuilt_, physTris_ += d.tris;
    }
    const int64_t fx = (int64_t)std::floor(focus.x / kPhysCell), fy = (int64_t)std::floor(focus.y / kPhysCell);
    // Far cells go (with a cell's slack).
    for (auto it = physCells_.begin(); it != physCells_.end();) {
        const int64_t x = (int32_t)(it->first >> 32), y = (int32_t)(it->first & 0xffffffffu);
        if (!it->second.inflight && std::max(std::abs(x - fx), std::abs(y - fy)) > physRadius + 1)
            phys_->removeCell(it->first), phys_->setSolids(it->first, {}), it = physCells_.erase(it);
        else ++it;
    }
    // The things standing in cells whose solids changed (in cells there are).
    const auto tS = std::chrono::steady_clock::now();
    const bool anyDirty = !solidsDirty_.empty();
    for (auto it = solidsDirty_.begin(); it != solidsDirty_.end();) {
        auto c = physCells_.find(*it);
        if (c == physCells_.end() || !c->second.loaded) {
            it = solidsDirty_.erase(it);  // (when it comes: its solids then)
            continue;
        }
        std::vector<PhysBox> boxes;
        for (auto& [g, cells] : solids_)
            if (auto j = cells.find(*it); j != cells.end()) boxes.insert(boxes.end(), j->second.begin(), j->second.end());
        phys_->setSolids(*it, boxes);
        physSolids_ += boxes.size();
        it = solidsDirty_.erase(it);
        solidsShown_ = false;
    }
    if (anyDirty) physSolidMs_ = std::max(physSolidMs_, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tS).count());
    // Solids far off are let go (their roads are built again on the way back).
    if (frame_ % 300 == 0)
        for (auto it = solids_.begin(); it != solids_.end();) {
            bool near = false;
            for (auto& [ck, list] : it->second) {
                const int64_t x = (int32_t)(ck >> 32), y = (int32_t)(ck & 0xffffffffu);
                near |= std::max(std::abs(x - fx), std::abs(y - fy)) <= 40;
            }
            it = near ? std::next(it) : solids_.erase(it);
        }
    static const bool showSolids = std::getenv("RG_SOLIDS") != nullptr;
    if (showSolids && !solidsShown_) {  // (the boxes as drawn, a little proud, red)
        solidsShown_ = true;
        std::vector<uint8_t> data;
        Builder B{data, focus.x, focus.y};
        const uint32_t red = col(230, 30, 30);
        for (auto& [g, cells] : solids_)
            for (auto& [ck, list] : cells) {
                if (!physCells_.count(ck)) continue;
                for (const PhysBox& b : list) {
                    V2 u{b.b.x - b.a.x, b.b.y - b.a.y};
                    double len = length(u);
                    if (len < 1e-3) u = {1, 0}, len = b.w;
                    else u = u * (1.0 / len);
                    const V2 v{-u.y, u.x};
                    const double hw = 0.5 * b.w + 0.02;
                    const P3 a{b.a.x, b.a.y, b.a.z}, c{b.b.x, b.b.y, b.b.z};
                    const bool post = dist(V2{b.a.x, b.a.y}, V2{b.b.x, b.b.y}) < 1e-3;
                    const P3 e0 = post ? P3{a.x - u.x * 0.5 * b.w, a.y - u.y * 0.5 * b.w, a.z} : a, e1 = post ? P3{a.x + u.x * 0.5 * b.w, a.y + u.y * 0.5 * b.w, a.z} : c;
                    P3 q[8];
                    for (int i = 0; i < 8; ++i) {
                        const P3& e = (i & 1) ? e1 : e0;
                        const double sv = (i & 2) ? hw : -hw;
                        q[i] = {e.x + v.x * sv, e.y + v.y * sv, e.z + ((i & 4) ? b.h + 0.02 : 0.0)};
                    }
                    B.quad(q[0], q[1], q[3], q[2], red), B.quad(q[4], q[5], q[7], q[6], red);
                    B.quad(q[0], q[1], q[5], q[4], red), B.quad(q[2], q[3], q[7], q[6], red);
                    B.quad(q[0], q[2], q[6], q[4], red), B.quad(q[1], q[3], q[7], q[5], red);
                }
            }
        if (solidsMesh_.vb) gpu_->releaseBuffer(solidsMesh_.vb), solidsMesh_.vb = nullptr;
        solidsMesh_.count = (uint32_t)(data.size() / kVtxBytes);
        if (solidsMesh_.count) {
            solidsMesh_.vb = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)data.size());
            gpu_->uploadBuffer(solidsMesh_.vb, data.data(), (uint32_t)data.size());
        }
        solidsMesh_.ox = B.ox, solidsMesh_.oy = B.oy;
        solidsMesh_.bounds = Box{{focus.x - 400, focus.y - 400}, {focus.x + 400, focus.y + 400}};
        solidsMesh_.zmin = -1000, solidsMesh_.zmax = 9000;
    }
    for (int64_t y = fy - physRadius; y <= fy + physRadius; ++y)
        for (int64_t x = fx - physRadius; x <= fx + physRadius; ++x) {
            const uint64_t key = physKey(x, y);
            PhysCellState& c = physCells_[key];
            if (c.inflight || c.loaded == c.ver) continue;
            const Box cb{{x * kPhysCell, y * kPhysCell}, {(x + 1) * kPhysCell, (y + 1) * kPhysCell}};
            std::vector<std::shared_ptr<const Stamp>> st;
            std::vector<std::shared_ptr<const Site>> sites;
            for (auto& [sk, sp] : stamps_)
                if (sp->box.overlaps(cb.expanded(4))) st.push_back(sp);
            for (auto& [sk, ss] : sites_)
                if (ss.site && ss.box.expanded(16).overlaps(cb)) sites.push_back(ss.site);
            c.inflight = true;
            workers.submit([this, key, x, y, ver = c.ver, T = T, ew = earthworks, st = std::move(st), sites = std::move(sites)] {
                const auto t0 = std::chrono::steady_clock::now();
                size_t tris = 0;
                PhysCellPtr cell = makePhysCell(T, ew, st, sites, x, y, &tris);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::lock_guard lk(mx_);
                physDone_.push_back({key, ver, std::move(cell), ms, tris});
            });
        }
    // (Checked once everything round has been quiet a while: the roads come in over many frames.)
    updateProps();
    physQuiet_ = pendingMeshes() == 0 && !stamps_.empty() ? physQuiet_ + 1 : 0;
    if (std::getenv("RG_PHYS") && !physChecked_ && physQuiet_ > 240) physChecked_ = true, checkPhysics(focus, roads, ixs);
}

// Raycasts onto the roads round the focus (lane centres, every 5 m, away
// from junctions) against their surface heights; spheres dropped onto them.
void View3D::checkPhysics(V2 focus, const std::vector<RoadRef>& roads, const std::vector<Intersection>& ixs) {
    std::printf("phys: %zu cells, built in %.1f ms each (%zu tris each)\n", phys_->cells(), physMs_ / std::max<size_t>(physBuilt_, 1),
                physTris_ / std::max<size_t>(physBuilt_, 1));
    // (Inside the cells there are, a few metres in.)
    const int64_t fx = (int64_t)std::floor(focus.x / kPhysCell), fy = (int64_t)std::floor(focus.y / kPhysCell);
    const Box in{{(fx - physRadius) * kPhysCell + 4, (fy - physRadius) * kPhysCell + 4},
                 {(fx + physRadius + 1) * kPhysCell - 4, (fy + physRadius + 1) * kPhysCell - 4}};
    struct Pt { PhysVec p; double z; uint8_t kind; };
    std::vector<Pt> pts;
    for (const RoadRef& rr : roads) {
        const Road& r = *rr.road;
        if (!r.finalized || r.pts.size() < 2) continue;
        const double len = (r.pts.size() - 1) * r.step;
        for (double s = 0; s <= len; s += 5.0) {
            const Sta a = staAt(r, s);
            if (!in.contains(a.p)) continue;
            bool near = false;
            for (const Intersection& ix : ixs) near |= dist(ix.pos, a.p) < 45.0;
            if (near) continue;
            for (int sd = 0; sd < 2; ++sd) {
                if (r.xs.side[sd].empty()) continue;
                const double lat = 0.5 * (edgeLat(r, sd, 0, s) + edgeLat(r, sd, 1, s));
                const V2 q = a.p + a.n * lat;
                pts.push_back({{q.x, q.y, 0}, surfaceZ(r, s, lat), a.kind});
            }
        }
    }
    const size_t roadPts = pts.size();
    // Junction pads: on a 3 m grid inside their outlines (off a roundabout's island).
    for (auto& [k, sp] : stamps_) {
        if (!sp->pad() || !sp->box.overlaps(in)) continue;
        const double rin = sp->ringRadius > 0 ? sp->ringRadius - sp->ringWidth + 0.5 : 0.0;
        for (double y = sp->core.lo.y; y <= sp->core.hi.y; y += 3.0)
            for (double x = sp->core.lo.x; x <= sp->core.hi.x; x += 3.0) {
                const V2 q{x, y};
                if (!in.contains(q) || !insidePoly(sp->outline, q) || (rin > 0 && dist(q, sp->padPos) < rin)) continue;
                bool island = false;  // (a splitter island stands proud of the pad)
                for (const auto& sl : sp->splitters) island |= sl.size() >= 3 && insidePoly(sl, q);
                if (island) continue;
                pts.push_back({{x, y, 0}, padHeight(*sp, q), 9});
            }
    }
    {
        int nb = 0, nt = 0;
        for (const Pt& p : pts) nb += p.kind == kBridge, nt += p.kind == kTunnel;
        std::printf("phys: %zu points on lanes (%d on bridges, %d in tunnels), %zu on junctions\n", roadPts, nb, nt, pts.size() - roadPts);
    }
    int miss = 0, over5 = 0, over15 = 0;
    double sum = 0, worst = 0;
    PhysVec worstAt;
    const auto t0 = std::chrono::steady_clock::now();
    for (const Pt& p : pts) {
        PhysVec hit, nrm;
        if (!phys_->raycast({p.p.x, p.p.y, p.z + 2.5}, {0, 0, -5}, hit, nrm)) {
            if (miss++ < 6) std::printf("phys: missed at (%.1f, %.1f) z %.2f (%s)\n", p.p.x, p.p.y, p.z, p.kind == kBridge ? "bridge" : p.kind == kTunnel ? "tunnel" : p.kind == 9 ? "junction" : "ground");
            continue;
        }
        const double e = std::abs(hit.z - p.z);
        sum += e, over5 += e > 0.05, over15 += e > 0.15;
        if (e > worst) worst = e, worstAt = {p.p.x, p.p.y, hit.z - p.z};
        if (e > 0.15 && over15 <= 6) {
            std::printf("phys: off by %+.2f at (%.1f, %.1f) (%s)\n", hit.z - p.z, p.p.x, p.p.y, p.kind == kBridge ? "bridge" : p.kind == kTunnel ? "tunnel" : p.kind == 9 ? "junction" : "ground");
        }
    }
    const double rayUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / std::max<size_t>(pts.size(), 1);
    std::printf("phys: %zu rays onto lanes (%.2f us each): %d missed, error mean %.3f m, worst %.3f m at (%.0f, %.0f) (%+.2f), over 5 cm %d, over 15 cm %d\n",
                pts.size(), rayUs, miss, sum / std::max<size_t>(pts.size() - miss, 1), worst, worstAt.x, worstAt.y, worstAt.z, over5, over15);
    // The camera's ball (1 m) flown down onto the lanes from 3.5 m up.
    {
        int n = 0, bad = 0;
        double worst = 0;
        for (size_t k = 0; k < pts.size(); k += 3) {
            const Pt& p = pts[k];
            const PhysVec e = phys_->slideSphere({p.p.x, p.p.y, p.z + 3.5}, {0, 0, -10}, 1.0);  // (from under any bridge over it)
            const double err = e.z - (p.z + 1.0);
            ++n, worst = std::max(worst, std::abs(err)), bad += std::abs(err) > 0.1;
            if (std::abs(err) > 0.1 && bad <= 6) std::printf("phys:   ball off by %+.2f at (%.1f, %.1f) kind %d\n", err, p.p.x, p.p.y, p.kind);
        }
        std::printf("phys: camera ball dropped onto %d points: worst %.3f m off resting on them, %d over 10 cm\n", n, worst, bad);
    }
    // Sideways from the lanes on bridges, at half a metre: into the parapets
    // (how far past the paved edge).
    {
        std::printf("phys: %zu solids in the cells; handing a frame's over took at most %.2f ms\n", physSolids_, physSolidMs_);
        int n = 0, hits = 0;
        double past = 0, pastMax = -1e30, pastMin = 1e30;
        for (const RoadRef& rr : roads) {
            const Road& r = *rr.road;
            if (!r.finalized || r.pts.size() < 2) continue;
            for (double s = 0; s <= (r.pts.size() - 1) * r.step; s += 5.0) {
                const Sta a = staAt(r, s);
                if (a.kind != kBridge || !in.contains(a.p)) continue;
                bool near = false;
                for (const Intersection& ix : ixs) near |= dist(ix.pos, a.p) < 60.0;
                if (near) continue;
                for (int sd = 0; sd < 2; ++sd) {
                    const double e = sd == 0 ? -r.xs.pavedEdge(0, s) : r.xs.pavedEdge(1, s);  // signed paved edge
                    const double lat = 0.5 * e;
                    const V2 q = a.p + a.n * lat, dir = a.n * (sd == 0 ? -1.0 : 1.0);
                    PhysVec hit, nrm;
                    ++n;
                    if (phys_->raycast({q.x, q.y, surfaceZ(r, s, lat) + 0.5}, {dir.x * 20, dir.y * 20, 0}, hit, nrm)) {
                        ++hits;
                        const double d = dist(V2{hit.x, hit.y}, q) - std::abs(e - lat);
                        past += d, pastMax = std::max(pastMax, d), pastMin = std::min(pastMin, d);
                        if (d < -0.5) std::printf("phys:   hit %.2f m short at (%.1f, %.1f) z %+.2f over the lane\n", -d, hit.x, hit.y, hit.z - surfaceZ(r, s, lat));
                    }
                }
            }
        }
        std::printf("phys: %d rays off bridges' lanes: %d hit something, past the paved edge by %.2f m (%.2f .. %.2f)\n", n, hits,
                    past / std::max(hits, 1), hits ? pastMin : 0.0, hits ? pastMax : 0.0);
    }
    // Boxes (a metre square) dropped from a metre up, settled for 3 s.
    std::vector<std::pair<int, const Pt*>> balls;
    for (size_t k = 0; k < pts.size() && balls.size() < 64; k += std::max<size_t>(pts.size() / 64, 1))
        balls.push_back({phys_->addBox({pts[k].p.x, pts[k].p.y, pts[k].z + 1.0 + 0.25}, {0.5, 0.5, 0.25}, 10.0), &pts[k]});
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 180; ++i) phys_->step(1.0 / 60.0);
    const double stepUs = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 180;
    int fell = 0;
    double dmax = 0, dsum = 0;
    for (auto& [b, p] : balls) {
        const PhysVec q = phys_->position(b);
        const double d = q.z - 0.25 - p->z;
        if (d < -0.5) ++fell;
        else dsum += std::abs(d), dmax = std::max(dmax, std::abs(d));
        phys_->removeBody(b);
    }
    std::printf("phys: %zu boxes dropped: %d fell through, resting error mean %.3f m, worst %.3f m; a step %.0f us\n", balls.size(), fell,
                dsum / std::max<size_t>(balls.size() - fell, 1), dmax, stepUs);
}

}  // namespace rg

namespace rg {

// The cars: each kind's model (carmodel.hpp), near and far (simplified)
// versions, one mesh; the kinds' sizes measured from them (traffic.hpp:
// what the traffic and their physics go by). A kind without its model
// isn't spawned. Police and armoured cars keep their own colours; the rest
// are painted their car's.
void View3D::buildTrafficMesh() {
    std::vector<CarVertex> data;
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < kCarKindCount; ++k) {
        CarKind& K = kCarKinds[k];
        CarModel m;
        if (!loadCarModel(K.name, m) || m.verts.empty()) {
            std::fprintf(stderr, "traffic: no model for %s: none of them\n", K.name);
            K.share = 0;
            continue;
        }
        const CarSpec& S = m.spec;
        K.len = 2 * S.halfL, K.width = 2 * S.halfW, K.height = S.roof, K.sill = S.sill, K.belt = S.belt;
        K.cabinFront = S.cabinFront, K.cabinRear = S.cabinRear, K.cabinInset = S.halfW - S.cabinHalfW;
        K.frontAxle = S.frontAxle, K.rearAxle = S.rearAxle, K.track = S.trackFront + S.trackRear, K.wheelR = S.wheelR;
        trafficLamp_[k][0] = 0.5f * (m.lamps[0][2] + m.lamps[1][2]), trafficLamp_[k][1] = 0.5f * (m.lamps[0][1] + m.lamps[1][1]);
        for (int w = 0; w < 4; ++w)  // (its x left, y up, z forward: to x forward, y left, z up)
            trafficWheels_[k][w][0] = m.wheelAt[w][2], trafficWheels_[k][w][1] = m.wheelAt[w][0], trafficWheels_[k][w][2] = m.wheelAt[w][1],
            trafficWheels_[k][w][3] = S.wheelR;
        const bool repaint = std::string_view(K.name) != "police" && std::string_view(K.name) != "armor";
        const size_t near = m.verts.size() / 3;
        for (int l = 0; l < 2; ++l) {
            const auto v = trafficMesh(m, l ? std::max<size_t>(300, near / 6) : 0, repaint);
            trafficKindFirst_[k][l] = (uint32_t)data.size(), trafficKindVerts_[k][l] = (uint32_t)v.size();
            data.insert(data.end(), v.begin(), v.end());
        }
        std::printf("traffic: %s: %u triangles near, %u far\n", K.name, trafficKindVerts_[k][0] / 3, trafficKindVerts_[k][1] / 3);
    }
    std::printf("traffic: the cars' models in %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    trafficMeshVerts_ = (uint32_t)data.size();
    if (data.empty()) data.resize(3);  // (a buffer all the same)
    trafficMeshVb_ = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)(data.size() * sizeof(CarVertex)));
    gpu_->uploadBuffer(trafficMeshVb_, data.data(), (uint32_t)(data.size() * sizeof(CarVertex)));
}

// The traffic cars within 120 m of the driven car as boxes it can hit
// (moved to where they'll be next frame); one it comes into at over
// 2 m/s (either moving) is let go to the physics: a wreck, out of the
// traffic. Wrecks posed from theirs; gone with the driven car, or far.
void View3D::syncTrafficBodies() {
    Physics* ph = phys_.get();
    if (!ph || !ph->hasCar()) {
        if (ph) {
            for (auto& [id, b] : trafficBodies_) ph->removeBody(b);
            for (const Wreck& w : wrecks_) ph->removeBody(w.body);
        }
        trafficBodies_.clear(), wrecks_.clear();
        return;
    }
    const PhysVec me = ph->carPosition();
    std::unordered_map<int, uint32_t> byBody;
    for (auto& [id, b] : trafficBodies_) byBody[b] = id;
    // Hit by the driven car: hard (closing at 10 m/s, 36 km/h, or more) a
    // wreck (a free body, out of the traffic); less, it's knocked: from 3
    // m/s it stops a moment (2 to 5 s by how hard), a tap only pauses one
    // that was stopped anyway (1.5 s); otherwise it drives on.
    constexpr double kWreck = 10.0, kKnock = 3.0;
    std::vector<uint32_t> hit;
    std::unordered_map<uint32_t, double> knocks;
    for (const auto& [b, v] : ph->takeCarHits())
        if (auto it = byBody.find(b); it != byBody.end()) {
            if (v >= kWreck) hit.push_back(it->second);
            else knocks[it->second] = std::max(knocks[it->second], v);
        }
    for (const TrafficCar& c : traffic.cars())
        if (auto k = knocks.find(c.id); k != knocks.end()) {
            if (k->second >= kKnock) traffic.bump(c.id, 2.0 + 3.0 * (k->second - kKnock) / (kWreck - kKnock));
            else if (c.v < 1.0) traffic.bump(c.id, 1.5);
        }
    std::unordered_map<uint32_t, int> keep;
    for (const TrafficCar& c : traffic.cars()) {
        auto it = trafficBodies_.find(c.id);
        const bool near = std::hypot(c.x - me.x, c.y - me.y) < 120.0;
        if (!near) continue;
        const CarKind& K = kCarKinds[c.kind];
        if (std::find(hit.begin(), hit.end(), c.id) != hit.end() && it != trafficBodies_.end()) {
            const double dt = std::max(simDt, 1e-3);
            ph->freeCarBox(it->second, {(c.x - c.px) / dt, (c.y - c.py) / dt, (c.z - c.pz) / dt});
            wrecks_.push_back({it->second, c.kind, c.paint, c.x, c.y, c.z, c.yaw, c.pitch, 0, c.px, c.py, c.pz, c.pyaw, c.ppitch, 0});
            trafficBodies_.erase(it);
            continue;
        }
        // (next frame's pose: on as this frame's move)
        const PhysVec at{2 * c.x - c.px, 2 * c.y - c.py, 2 * c.z - c.pz};
        const double yaw = c.yaw + std::remainder(c.yaw - c.pyaw, 2 * M_PI), mass = K.len > 5.5f ? 2400.0 : K.height > 1.6f ? 1700.0 : 1400.0;
        if (it == trafficBodies_.end()) keep[c.id] = ph->addCarBox({c.x, c.y, c.z}, c.yaw, c.pitch, K.len, K.width, K.height, K.sill, mass);
        else keep[c.id] = it->second, ph->moveCarBox(it->second, at, yaw, c.pitch, simDt), trafficBodies_.erase(it);
    }
    for (auto& [id, b] : trafficBodies_) ph->removeBody(b);  // (gone from the traffic, or far)
    trafficBodies_ = std::move(keep);
    for (const uint32_t id : hit) traffic.remove(id);
    for (size_t i = 0; i < wrecks_.size();) {
        Wreck& w = wrecks_[i];
        w.px = w.x, w.py = w.y, w.pz = w.z, w.pyaw = w.yaw, w.ppitch = w.pitch, w.proll = w.roll;
        PhysVec p;
        ph->pose(w.body, p, w.yaw, w.pitch, w.roll);
        w.x = p.x, w.y = p.y, w.z = p.z;
        if (std::hypot(w.x - cam.xy.x, w.y - cam.xy.y) > traffic.radius + 150.0) {
            ph->removeBody(w.body);
            wrecks_.erase(wrecks_.begin() + (long)i);
        } else ++i;
    }
}

// The cars stepped (simDt), their instances (from the camera now, and the
// last frame's from the camera then).
namespace {
// The convex hull of points (x, y pairs), each widened to a square `grow` m
// either way first (a point or a line still presses a patch), in order.
std::vector<double> hullOf(const std::vector<double>& pts, double grow) {
    std::vector<std::pair<double, double>> p;
    p.reserve(pts.size() * 2);
    for (size_t i = 0; i + 1 < pts.size(); i += 2)
        for (int k = 0; k < 4; ++k) p.push_back({pts[i] + ((k & 1) ? grow : -grow), pts[i + 1] + ((k & 2) ? grow : -grow)});
    std::sort(p.begin(), p.end());
    p.erase(std::unique(p.begin(), p.end()), p.end());
    if (p.size() < 3) return {};
    auto cross = [](const std::pair<double, double>& o, const std::pair<double, double>& a, const std::pair<double, double>& b) {
        return (a.first - o.first) * (b.second - o.second) - (a.second - o.second) * (b.first - o.first);
    };
    std::vector<std::pair<double, double>> h(2 * p.size());
    size_t k = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        while (k >= 2 && cross(h[k - 2], h[k - 1], p[i]) <= 0) --k;
        h[k++] = p[i];
    }
    for (size_t i = p.size() - 1, t = k + 1; i > 0; --i) {
        while (k >= t && cross(h[k - 2], h[k - 1], p[i - 1]) <= 0) --k;
        h[k++] = p[i - 1];
    }
    std::vector<double> out;
    for (size_t i = 0; i + 1 < k; ++i) out.push_back(h[i].first), out.push_back(h[i].second);
    return out;
}
// A point of a car's frame (x forward, y left, z up; origin on the ground
// under its middle) in the world: as trafficmodel.vert's frame().
PhysVec carPoint(double lx, double ly, double lz, double x, double y, double z, double yaw, double pitch, double roll) {
    const double cr = std::cos(roll), sr = std::sin(roll);
    const double py = ly * cr - lz * sr, pz = ly * sr + lz * cr;
    const double cp = std::cos(pitch), sp = std::sin(pitch), c = std::cos(yaw), s = std::sin(yaw);
    const double qx = lx * cp - pz * sp, qz = lx * sp + pz * cp;
    return {x + qx * c - py * s, y + qx * s + py * c, z + qz};
}
}  // namespace

void View3D::crushPrints(const std::vector<std::array<PhysVec, 8>>& carBoxes) {
    std::vector<Crush::Print> prints;
    const double cx = cam.xy.x, cy = cam.xy.y, reach = 0.5 * Crush::kExtent + 8;
    auto near = [&](double x, double y) { return std::abs(x - cx) < reach && std::abs(y - cy) < reach; };
    auto add = [&](const std::vector<double>& pts, double grow, double dx, double dy, float a, bool under = false) {
        std::vector<double> h = hullOf(pts, grow);
        const double l = std::hypot(dx, dy);
        if (h.size() >= 6) prints.push_back({std::move(h), l > 1e-6 ? (float)(dx / l) : 1.0f, l > 1e-6 ? (float)(dy / l) : 0.0f, a, under});
    };
    // A body over the grass (its outline on the ground, now and last frame): pressed part way down, under its sills.
    auto over = [&](const std::vector<double>& pts) { add(pts, 0.0, 0, 0, 1.0f, true); };
    // Corners of a body on the ground (within 8 cm of the static world under
    // them), with where they were last frame: what it presses, pushed the way they moved.
    auto bodyOnGround = [&](const std::array<PhysVec, 8>& now, const std::array<PhysVec, 8>* then, double fx, double fy) {
        std::vector<double> pts;
        double mx = 0, my = 0;
        for (int k = 0; k < 8; ++k) {
            const PhysVec& q = now[k];
            double g;
            if (!phys_->groundBelow(q.x, q.y, q.z + 0.6, 1.2, g) || q.z - g > 0.08) continue;
            pts.push_back(q.x), pts.push_back(q.y);
            if (then) pts.push_back((*then)[k].x), pts.push_back((*then)[k].y), mx += q.x - (*then)[k].x, my += q.y - (*then)[k].y;
        }
        if (pts.empty()) return;
        if (std::hypot(mx, my) < 1e-3) mx = fx, my = fy;
        add(pts, 0.1, mx, my, 0.9f);
    };
    if (phys_ && phys_->hasCar() && near(phys_->carPosition().x, phys_->carPosition().y)) {
        const double yaw = phys_->carYaw(), v = phys_->carSpeed(), back = std::abs(v) * simDt + 0.05;
        for (const Physics::WheelContact& w : phys_->carWheelContacts()) {  // (each tyre's patch, swept back over the frame)
            const double fx = w.fwd.x, fy = w.fwd.y, sx = -fy, sy = fx, hw = 0.5 * w.width + 0.03, hl = 0.22;
            const double s = v >= 0 ? 1.0 : -1.0;  // (behind it: the way it came)
            std::vector<double> pts;
            for (double a : {hl, -hl - back})
                for (double b : {hw, -hw}) pts.push_back(w.at.x + fx * a * s + sx * b), pts.push_back(w.at.y + fy * a * s + sy * b);
            add(pts, 0.0, fx * s, fy * s, 0.85f);
        }
        const bool prev = haveLast_ && lastCarBoxes_.size() == carBoxes.size();
        {  // (the body's outline, where it's low enough over the ground to reach the grass)
            const PhysVec c = phys_->carPosition();
            double g, low = 1e30;
            for (size_t i = 0; i < 2 && i < carBoxes.size(); ++i)
                for (const PhysVec& q : carBoxes[i]) low = std::min(low, q.z);
            if (phys_->groundBelow(c.x, c.y, c.z + 1.0, 4.0, g) && low - g < 1.0) {
                std::vector<double> pts;
                for (size_t i = 0; i < 2 && i < carBoxes.size(); ++i)
                    for (int k = 0; k < 8; ++k) {
                        pts.push_back(carBoxes[i][k].x), pts.push_back(carBoxes[i][k].y);
                        if (prev) pts.push_back(lastCarBoxes_[i][k].x), pts.push_back(lastCarBoxes_[i][k].y);
                    }
                over(pts);
            }
        }
        for (size_t i = 0; i < 3 && i < carBoxes.size(); ++i)  // (the body: the underside, sides, cabin; on its side, its roof)
            bodyOnGround(carBoxes[i], prev ? &lastCarBoxes_[i] : nullptr, std::cos(yaw), std::sin(yaw));
    }
    for (const TrafficCar& c : traffic.cars()) {  // (traffic: its wheels, now and last frame)
        if (!near(c.x, c.y)) continue;
        const CarKind& K = kCarKinds[c.kind];
        const double hw = 0.12, hl = 0.2;
        const double dx = c.x - c.px, dy = c.y - c.py;
        {  // (its body over the grass)
            std::vector<double> pts;
            for (double a : {0.5 * K.len, -0.5 * K.len})
                for (double b : {0.5 * K.width, -0.5 * K.width}) {
                    const PhysVec n = carPoint(a, b, 0, c.x, c.y, c.z, c.yaw, c.pitch, c.roll);
                    const PhysVec t = carPoint(a, b, 0, c.px, c.py, c.pz, c.pyaw, c.ppitch, c.proll);
                    pts.push_back(n.x), pts.push_back(n.y), pts.push_back(t.x), pts.push_back(t.y);
                }
            over(pts);
        }
        for (double ax : {(double)K.frontAxle, (double)K.rearAxle})
            for (double side : {0.5 * K.track, -0.5 * K.track}) {
                std::vector<double> pts;
                for (double a : {ax + hl, ax - hl})
                    for (double b : {side + hw, side - hw}) {
                        const PhysVec n = carPoint(a, b, 0, c.x, c.y, c.z, c.yaw, c.pitch, c.roll);
                        const PhysVec t = carPoint(a, b, 0, c.px, c.py, c.pz, c.pyaw, c.ppitch, c.proll);
                        pts.push_back(n.x), pts.push_back(n.y), pts.push_back(t.x), pts.push_back(t.y);
                    }
                add(pts, 0.0, std::hypot(dx, dy) > 1e-3 ? dx : std::cos(c.yaw), std::hypot(dx, dy) > 1e-3 ? dy : std::sin(c.yaw), 0.85f);
            }
    }
    if (phys_)
        for (const Wreck& w : wrecks_) {  // (wrecks: their box, where it's on the ground)
            if (!near(w.x, w.y)) continue;
            const CarKind& K = kCarKinds[w.kind];
            std::array<PhysVec, 8> now, then;
            for (int k = 0; k < 8; ++k) {
                const double lx = (k & 1) ? 0.5 * K.len : -0.5 * K.len, ly = (k & 2) ? 0.5 * K.width : -0.5 * K.width, lz = (k & 4) ? K.height : K.sill;
                now[k] = carPoint(lx, ly, lz, w.x, w.y, w.z, w.yaw, w.pitch, w.roll);
                then[k] = carPoint(lx, ly, lz, w.px, w.py, w.pz, w.pyaw, w.ppitch, w.proll);
            }
            bodyOnGround(now, &then, std::cos(w.yaw), std::sin(w.yaw));
            double g, low = 1e30;
            for (const PhysVec& q : now) low = std::min(low, q.z);
            if (phys_->groundBelow(w.x, w.y, w.z + 2.0, 5.0, g) && low - g < 1.0) {  // (and over the grass: its outline)
                std::vector<double> pts;
                for (int k = 0; k < 8; ++k) pts.push_back(now[k].x), pts.push_back(now[k].y), pts.push_back(then[k].x), pts.push_back(then[k].y);
                over(pts);
            }
        }
    crush_.plan(cx, cy, simDt, prints);
}

void View3D::updateTraffic() {
    trafficCount_ = 0;
    for (uint32_t& n : trafficKindCount_) n = 0;
    if (!traffic.on || !gpu_) return;
    static const bool off = std::getenv("RG_NOTRAFFIC") != nullptr;
    if (off) {
        traffic.on = false;
        return;
    }
    static const char* warm = std::getenv("RG_TRAFFIC");
    const auto tU = std::chrono::steady_clock::now();
    traffic.signals = signals;
    traffic.obstacles.clear();
    if (phys_ && phys_->hasCar()) {
        const PhysVec p = phys_->carPosition();
        traffic.obstacles.push_back({p.x, p.y, p.z, phys_->carYaw(), phys_->carSpeed(), 4.65, 1.82});
    }
    for (const Wreck& w : wrecks_) {
        const CarKind& K = kCarKinds[w.kind];
        traffic.obstacles.push_back({w.x, w.y, w.z, w.yaw, std::hypot(w.x - w.px, w.y - w.py) / std::max(simDt, 1e-3), K.len, K.width});
    }
    if (!trafficMeshVb_) buildTrafficMesh();  // (first: the kinds' sizes, from their models)
    traffic.update(lanes_, cam.xy, simDt, simClock_ + signals.timeShift);
    syncTrafficBodies();
    if (warm && frame_ % 120 == 0)
        std::printf("traffic: a frame's update %.3f ms (%zu cars)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tU).count(), traffic.cars().size());
    const auto& cars = traffic.cars();
    if (cars.empty() && wrecks_.empty()) return;
    std::vector<TrafficInst> inst;
    inst.reserve(cars.size());
    const bool prev = haveLast_;
    // (grouped by kind, near or far (the simplified model past kTrafficFar): a draw each)
    constexpr double kTrafficFar = 80.0;
    auto group = [&](int kind, double x, double y, double z) {
        return 2 * kind + (std::hypot(x - cam.xy.x, y - cam.xy.y, z - cam.z) > kTrafficFar ? 1 : 0);
    };
    uint32_t start[kCarKindCount * 2] = {};
    for (const TrafficCar& c : cars) ++trafficKindCount_[group(c.kind, c.x, c.y, c.z)];
    for (const Wreck& w : wrecks_) ++trafficKindCount_[group(w.kind, w.x, w.y, w.z)];
    for (int g = 0, n = 0; g < kCarKindCount * 2; ++g) start[g] = n, n += trafficKindCount_[g], trafficKindStart_[g] = start[g];
    inst.resize(cars.size() + wrecks_.size());
    // Their lights: on at night (as the driven car's) or in a tunnel; how far into one (tunnelDepth: near the camera only,
    // where there are tunnels). The nearest few light the scene (Headlights::others), fading out by 60 m.
    const bool night = headlights.night();
    bool tunnels = false;
    for (const Portal& p : portals_) tunnels = tunnels || dist(p.c, cam.xy) < 1500.0;
    float oPos[Headlights::kOthers][4], oDir[Headlights::kOthers][4];
    std::pair<double, int> best[Headlights::kOthers];
    int nBest = 0;
    auto lightOf = [&](double x, double y, double z) {
        const double d = std::hypot(x - cam.xy.x, y - cam.xy.y);
        const float tin = tunnels && d < 400.0 ? (float)tunnelDepth(x, y, z + 0.8) : 0.0f;
        return tin + (night || tin > 0.2f ? 2.0f : 0.0f);
    };
    for (const TrafficCar& c : cars) {
        TrafficInst t;
        t.cur[0] = (float)(c.x - cam.xy.x), t.cur[1] = (float)(c.y - cam.xy.y), t.cur[2] = (float)(c.z - cam.z), t.cur[3] = (float)c.yaw;
        const double* lc = prev ? lastCam_ : nullptr;
        t.prev[0] = (float)(c.px - (lc ? lc[0] : cam.xy.x)), t.prev[1] = (float)(c.py - (lc ? lc[1] : cam.xy.y)), t.prev[2] = (float)(c.pz - (lc ? lc[2] : cam.z));
        t.prev[3] = (float)(c.yaw + std::remainder(c.pyaw - c.yaw, 2 * M_PI));
        t.paint[0] = (float)(c.paint & 255) / 255.0f, t.paint[1] = (float)((c.paint >> 8) & 255) / 255.0f, t.paint[2] = (float)((c.paint >> 16) & 255) / 255.0f;
        t.paint[3] = (float)c.pitch;
        t.tilt[0] = (float)c.roll, t.tilt[1] = (float)c.proll, t.tilt[2] = (float)c.ppitch, t.tilt[3] = lightOf(c.x, c.y, c.z);
        t.wheel[0] = (float)c.spin, t.wheel[1] = (float)c.steer, t.wheel[2] = (float)(c.spin - (prev ? c.dSpin : 0.0)), t.wheel[3] = (float)(prev ? c.psteer : c.steer);
        inst[start[group(c.kind, c.x, c.y, c.z)]++] = t;
        if (headlights.lit()) {  // (the nearest: kept sorted; at night, or while the driven car's lights are on in a tunnel)
            const double d = std::hypot(c.x - cam.xy.x, c.y - cam.xy.y, c.z - cam.z);
            if (d < 60.0 && (nBest < Headlights::kOthers || d < best[nBest - 1].first)) {
                int i = std::min(nBest, Headlights::kOthers - 1);
                if (nBest < Headlights::kOthers) ++nBest;
                while (i > 0 && best[i - 1].first > d) best[i] = best[i - 1], --i;
                best[i] = {d, (int)(&c - cars.data())};
            }
        }
    }
    for (int i = 0; i < nBest; ++i) {
        const TrafficCar& c = cars[best[i].second];
        const double cp = std::cos(c.pitch), f[3] = {std::cos(c.yaw) * cp, std::sin(c.yaw) * cp, std::sin(c.pitch)};
        const double front = trafficLamp_[c.kind][0], up = trafficLamp_[c.kind][1];  // (its model's headlights)
        for (int q = 0; q < 3; ++q) oDir[i][q] = (float)f[q];
        oDir[i][3] = 0;
        oPos[i][0] = (float)(c.x + f[0] * front - cam.xy.x), oPos[i][1] = (float)(c.y + f[1] * front - cam.xy.y), oPos[i][2] = (float)(c.z + up - cam.z);
        oPos[i][3] = (float)(1.0 - std::clamp((best[i].first - 40.0) / 20.0, 0.0, 1.0));
    }
    headlights.others(oPos, oDir, nBest);
    for (const Wreck& w : wrecks_) {
        TrafficInst t;
        t.cur[0] = (float)(w.x - cam.xy.x), t.cur[1] = (float)(w.y - cam.xy.y), t.cur[2] = (float)(w.z - cam.z), t.cur[3] = (float)w.yaw;
        const double* lc = prev ? lastCam_ : nullptr;
        t.prev[0] = (float)(w.px - (lc ? lc[0] : cam.xy.x)), t.prev[1] = (float)(w.py - (lc ? lc[1] : cam.xy.y)), t.prev[2] = (float)(w.pz - (lc ? lc[2] : cam.z));
        t.prev[3] = (float)(w.yaw + std::remainder(w.pyaw - w.yaw, 2 * M_PI));
        t.paint[0] = (float)(w.paint & 255) / 255.0f, t.paint[1] = (float)((w.paint >> 8) & 255) / 255.0f, t.paint[2] = (float)((w.paint >> 16) & 255) / 255.0f;
        t.paint[3] = (float)w.pitch;
        t.tilt[0] = (float)w.roll, t.tilt[1] = (float)w.proll, t.tilt[2] = (float)w.ppitch, t.tilt[3] = lightOf(w.x, w.y, w.z);
        inst[start[group(w.kind, w.x, w.y, w.z)]++] = t;
    }
    const uint32_t bytes = (uint32_t)(inst.size() * sizeof(TrafficInst));
    if (bytes > trafficInstCap_) {
        if (trafficInstVb_) gpu_->releaseBuffer(trafficInstVb_);
        trafficInstCap_ = std::max<uint32_t>(bytes * 2, 64 * sizeof(TrafficInst));
        trafficInstVb_ = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, trafficInstCap_);
    }
    gpu_->uploadBuffer(trafficInstVb_, inst.data(), bytes);
    trafficCount_ = (uint32_t)inst.size();
}

double View3D::tunnelDepth(double x, double y, double z) const {
    bool inside = false;
    for (const TunnelSeg& s : tunnelSegs_) {
        if (x < std::min(s.a.x, s.b.x) - s.hw || x > std::max(s.a.x, s.b.x) + s.hw || y < std::min(s.a.y, s.b.y) - s.hw ||
            y > std::max(s.a.y, s.b.y) + s.hw)
            continue;
        const double dx = s.b.x - s.a.x, dy = s.b.y - s.a.y, L2 = std::max(1e-9, dx * dx + dy * dy);
        const double t = std::clamp(((x - s.a.x) * dx + (y - s.a.y) * dy) / L2, 0.0, 1.0);
        const double px = s.a.x + dx * t - x, py = s.a.y + dy * t - y, zr = s.za + (s.zb - s.za) * t;
        if (px * px + py * py <= s.hw * s.hw && z > zr - 3.0 && z < zr + 9.0) { inside = true; break; }
    }
    if (!inside) return 0.0;
    double in = 1.0;
    for (const Portal& p : portals_) {
        const double dx = x - p.c.x, dy = y - p.c.y;
        if (dx * dx + dy * dy > 120.0 * 120.0) continue;
        const double along = dx * p.dir.x + dy * p.dir.y, lat = std::abs(-dx * p.dir.y + dy * p.dir.x);
        if (along < -12.0 || along > 40.0 || lat > p.hw + 3.0) continue;
        if (std::abs(z - (p.roof + p.grade * along - p.rise - p.wall)) > 14.0) continue;
        const double q = std::max(along, 0.0) / 5.0;
        in = std::min(in, 1.0 - 1.0 / (1.0 + q * q));
    }
    return in;
}

// The model's parts' matrices (column major): its frame to camera-relative
// world, now and (from the camera then) last frame; lights on; the curvature; its tunnel.
void View3D::carPartsU(CarPartsU& u, bool shadow) const {
    (void)shadow;
    auto mat = [](const PartPose& p, const double c[3], float m[16]) {
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 3; ++k) m[k * 4 + r] = (float)p.r[r * 3 + k];
            m[12 + r] = (float)(p.t[r] - c[r]);
            m[r * 4 + 3] = 0;
        }
        m[15] = 1;
    };
    const double now[3] = {cam.xy.x, cam.xy.y, cam.z};
    const double then[3] = {carPoseCam_[0], carPoseCam_[1], carPoseCam_[2]};
    const bool prev = lastCarPosed_ && haveLast_;
    for (int i = 0; i < 5; ++i) {
        mat(carPose_[i], now, u.cur[i]);
        mat(prev ? lastCarPose_[i] : carPose_[i], prev ? then : now, u.prev[i]);
    }
    // The steering wheel (part 5): the body's pose, turned about its column by the steering.
    auto wheel = [&](const PartPose& body, double angle) {
        const double c[3] = {cabin_.wheelC[0], cabin_.wheelC[1], cabin_.wheelC[2]};
        const double ax[3] = {cabin_.wheelAxis[0], cabin_.wheelAxis[1], cabin_.wheelAxis[2]};
        const double cs = std::cos(angle), sn = std::sin(angle), t = 1 - cs;
        const double R[9] = {t * ax[0] * ax[0] + cs,         t * ax[0] * ax[1] - sn * ax[2], t * ax[0] * ax[2] + sn * ax[1],
                             t * ax[0] * ax[1] + sn * ax[2], t * ax[1] * ax[1] + cs,         t * ax[1] * ax[2] - sn * ax[0],
                             t * ax[0] * ax[2] - sn * ax[1], t * ax[1] * ax[2] + sn * ax[0], t * ax[2] * ax[2] + cs};
        PartPose p;
        double off[3];  // c - R c (the turn about the wheel's centre), in the model's frame
        for (int r = 0; r < 3; ++r) off[r] = c[r] - (R[r * 3] * c[0] + R[r * 3 + 1] * c[1] + R[r * 3 + 2] * c[2]);
        for (int r = 0; r < 3; ++r) {
            for (int k = 0; k < 3; ++k) p.r[r * 3 + k] = body.r[r * 3] * R[k] + body.r[r * 3 + 1] * R[3 + k] + body.r[r * 3 + 2] * R[6 + k];
            p.t[r] = body.t[r] + body.r[r * 3] * off[0] + body.r[r * 3 + 1] * off[1] + body.r[r * 3 + 2] * off[2];
        }
        return p;
    };
    // (turning right: clockwise to the driver, about the column pointing at them)
    const double k = -cabin_.steerRatio * 32.0 * M_PI / 180.0;
    mat(wheel(carPose_[0], k * steerShown), now, u.cur[5]);
    mat(wheel(prev ? lastCarPose_[0] : carPose_[0], k * (prev ? lastSteerShown_ : steerShown)), prev ? then : now, u.prev[5]);
    u.info[0] = headlights.lit() ? 1.0f : 0.0f, u.info[1] = (float)gCurveK, u.info[2] = carTunnel_, u.info[3] = cockpitOn() ? 1.0f : 0.0f;
}

void View3D::drawCarModel(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, SDL_GPUGraphicsPipeline* pipe, bool shadow) {
    if (!carModelVb_) return;
    if (pipe) SDL_BindGPUGraphicsPipeline(pass, pipe);
    const uint32_t n = cockpitOn() ? (uint32_t)carModel_.verts.size() : carBodyVerts_;
    CarPartsU u;
    carPartsU(u, shadow);
    SDL_PushGPUVertexUniformData(cmd, 1, &u, sizeof u);
    const SDL_GPUBufferBinding vb{carModelVb_, 0};
    SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
    SDL_DrawGPUPrimitives(pass, n, 1, 0, 0);
}

void View3D::drawTraffic(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, SDL_GPUGraphicsPipeline* pipe) {
    if (pipe) SDL_BindGPUGraphicsPipeline(pass, pipe);
    for (int g = 0; g < kCarKindCount * 2; ++g) {
        if (!trafficKindCount_[g] || !trafficKindVerts_[g / 2][g % 2]) continue;
        SDL_PushGPUVertexUniformData(cmd, 1, trafficWheels_[g / 2], sizeof trafficWheels_[g / 2]);
        const SDL_GPUBufferBinding vb[2] = {{trafficMeshVb_, 0}, {trafficInstVb_, (uint32_t)(trafficKindStart_[g] * sizeof(TrafficInst))}};
        SDL_BindGPUVertexBuffers(pass, 0, vb, 2);
        SDL_DrawGPUPrimitives(pass, trafficKindVerts_[g / 2][g % 2], trafficKindCount_[g], trafficKindFirst_[g / 2][g % 2], 0);
    }
}

}  // namespace rg

namespace rg {

// RG_TRAFFIC=seconds (shots, once all's built): so long driven at once (in
// 0.05 s steps), with how it went every 10 s.
void View3D::warmTraffic(double T) {
    trafficWarmed_ = true;
    {  // (the dead ends round here, by their U-turns)
        int n = 0;
        for (const LanePath& L : lanes_.lanes)
            if (L.type == kLaneTurn && L.ix < 0 && !L.pts.empty() && dist(V2{L.pts[0].x, L.pts[0].y}, cam.xy) < 1000.0 && n++ < 6)
                std::printf("traffic: a U-turn at (%.0f %.0f)\n", L.pts[0].x, L.pts[0].y);
        std::printf("traffic: %d U-turns within 1 km\n", n);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (double t = 0; t < T; t += 0.05) {
        simClock_ += 0.05;
        traffic.signals = signals;
        traffic.update(lanes_, cam.xy, 0.05, simClock_ + signals.timeShift);
        if (std::fmod(t + 1e-6, 10.0) < 0.05 || t + 0.05 >= T) {
            const auto& cs = traffic.cars();
            double vs = 0;
            int stopped = 0;
            for (const TrafficCar& c : cs) vs += c.v, stopped += c.v < 0.5;
            const Traffic::Stats& st = traffic.stats();
            std::printf("traffic %3.0f s: %zu cars (mean %.1f km/h, %d stopped), spawned %zu, gone %zu (%zu at dead ends, %zu turned round there); overlaps %zu following (worst %.2f m), %zu at joins; longest stop %.0f s\n",
                        t + 0.05, cs.size(), cs.empty() ? 0.0 : vs / cs.size() * 3.6, stopped, st.spawned, st.despawned, st.deadEnds, st.uturns, st.overlaps,
                        st.worstOverlap, st.joinOverlaps, st.maxStuck);
            std::printf("          junctions: %zu entries (%zu merges), %zu uncommitted (%zu on red), %zu past a stop sign; clashes %zu; stuck over 60 s %zu\n", st.entries, st.merges,
                        st.uncommitted, st.onRed, st.ranStop, st.clashes, st.stuck60);
            std::printf("          lane changes: %zu by choice, %zu needed (%zu let in), %zu given up; overlaps after a change %zu; pose jumps %zu\n", st.lcChoice, st.lcNeed, st.letIn, st.gaveUp, st.lcOverlaps, st.poseJumps);
            std::printf("          obstacles: %zu (driven car, wrecks %zu); %zu changes round one; steps into one %zu\n", traffic.obstacles.size(), wrecks_.size(), st.around, st.obsHits);
        }
    }
    std::printf("traffic: %.0f s driven in %.0f ms\n", T, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace rg
