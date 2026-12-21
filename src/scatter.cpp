#include "scatter.hpp"
#include "sky.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "imgui.h"
#include "router.hpp"

#ifndef RG_ASSET_DIR
#define RG_ASSET_DIR "assets"
#endif

namespace rg {
namespace {

constexpr double kLeaf = 64.0;   // level-0 node side (m)
constexpr double kChunk = 16.0;  // chunk side (m): 4 x 4 per level-0 node
constexpr int kMaxChunks = 1024;
constexpr int kLods = 3;                                              // full, low, lower mesh
constexpr double kDeg = 3.14159265358979323846 / 180.0;

double smooth(double a, double b, double x) {
    const double t = std::clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3 - 2 * t);
}

bool boxIn(const double planes[5][4], double x0, double y0, double z0, double x1, double y1, double z1) {
    for (int k = 0; k < 5; ++k) {
        const double* p = planes[k];
        const double x = p[0] >= 0 ? x1 : x0, y = p[1] >= 0 ? y1 : y0, z = p[2] >= 0 ? z1 : z0;
        if (p[0] * x + p[1] * y + p[2] * z + p[3] < 0) return false;
    }
    return true;
}

}  // namespace

std::vector<uint8_t> grassMask(const std::vector<float>& h, const std::vector<float>& water, const std::vector<float>& forest, int res,
                               int border, double spc, double ox, double oy, const std::vector<std::shared_ptr<const Stamp>>& stamps) {
    // Per height sample: how much the ground there is grass, as the terrain
    // shader's materials have it (grass: lowland, not steep, clear of the
    // water's edge; or a wood's floor up to the tree line); the shaders then
    // break its edge up with noise (scatter.comp, terrain.frag), so the
    // tufts grow exactly where the ground is grass, thinning and shortening
    // across the same transition.
    std::vector<float> nat((size_t)res * res);
    auto H = [&](int i, int j) { return h[(size_t)std::clamp(j, 0, res - 1) * res + std::clamp(i, 0, res - 1)]; };
    for (int j = 0; j < res; ++j)
        for (int i = 0; i < res; ++i) {
            const size_t q = (size_t)j * res + i;
            const double clear = smooth(0.0, 0.15, h[q] - water[q]);  // clear of the water (the bank's edge: the shaders' bank())
            const double gx = (H(i + 1, j) - H(i - 1, j)) / (2 * spc), gy = (H(i, j + 1) - H(i, j - 1)) / (2 * spc);
            const double steep = 1.0 - 1.0 / std::sqrt(1.0 + gx * gx + gy * gy);  // 1 - n.z
            const double flat = 1.0 - smooth(0.30, 0.50, steep);
            const double grass = flat * (1.0 - smooth(300.0, 700.0, h[q])) * clear;
            const double woods = std::max(0.0f, forest[q]) * (1.0 - smooth(1300.0, 1900.0, h[q])) * flat * clear;
            nat[q] = (float)std::max(grass, woods);
        }
    // Up to the mask's texels (bilinear), texel centres at (k + 0.5) / 2 m.
    std::vector<float> m((size_t)kGrassRes * kGrassRes);
    const double tex = kLeaf / kGrassRes;
    for (int v = 0; v < kGrassRes; ++v)
        for (int u = 0; u < kGrassRes; ++u) {
            const double tx = (u + 0.5) * tex / spc + border, ty = (v + 0.5) * tex / spc + border;
            const int i = (int)tx, j = (int)ty;
            const double fx = tx - i, fy = ty - j;
            auto N = [&](int a, int b) { return nat[(size_t)std::clamp(b, 0, res - 1) * res + std::clamp(a, 0, res - 1)]; };
            m[(size_t)v * kGrassRes + u] = (float)((N(i, j) * (1 - fx) + N(i + 1, j) * fx) * (1 - fy) + (N(i, j + 1) * (1 - fx) + N(i + 1, j + 1) * fx) * fy);
        }
    // Off the pavement and its gravel verge (and a little more, easing in),
    // but for a grass median and a dirt track's grass (between its ruts,
    // thinner on its verges). The same clearing on its own, whatever grows
    // there (cl: 1 clear of the roads), for the terrain shader's gravel by
    // the verges (fading to the ground's own material where the tufts start).
    std::vector<float> cl(m.size(), 1.0f);
    const Box tileBox{{ox, oy}, {ox + kLeaf, oy + kLeaf}};
    auto clearAround = [&](const Box& b, auto&& factor) {
        const int u0 = std::max(0, (int)std::floor((b.lo.x - ox) / tex)), u1 = std::min(kGrassRes - 1, (int)std::ceil((b.hi.x - ox) / tex));
        const int v0 = std::max(0, (int)std::floor((b.lo.y - oy) / tex)), v1 = std::min(kGrassRes - 1, (int)std::ceil((b.hi.y - oy) / tex));
        for (int v = v0; v <= v1; ++v)
            for (int u = u0; u <= u1; ++u) {
                const size_t q = (size_t)v * kGrassRes + u;
                const float f = (float)factor(V2{ox + (u + 0.5) * tex, oy + (v + 0.5) * tex});
                m[q] *= f;
                cl[q] *= f;
            }
    };
    constexpr double kEase = 0.6;
    for (const auto& sp : stamps) {
        const Stamp& st = *sp;
        if (!st.box.overlaps(tileBox)) continue;
        if (st.pad()) {
            const std::vector<V2>& o = st.outline;
            Box b;
            for (V2 p : o) b.add(p);
            const double r = kVergeWidth + 0.3;
            if (!b.expanded(r + kEase).overlaps(tileBox)) continue;
            clearAround(b.expanded(r + kEase), [&](V2 p) {
                bool in = false;
                double d2 = 1e18;
                for (size_t i = 0, k = o.size() - 1; i < o.size(); k = i++) {
                    const V2 a = o[k], c = o[i];
                    if ((c.y > p.y) != (a.y > p.y) && p.x < (a.x - c.x) * (p.y - c.y) / (a.y - c.y) + c.x) in = !in;
                    const V2 e = a - c;
                    const double t = std::clamp(dot(p - c, e) / std::max(1e-9, dot(e, e)), 0.0, 1.0);
                    d2 = std::min(d2, dist2(p, c + e * t));
                }
                if (in && islandInner(st) > kIslandGrass + 1.0)  // a roundabout's island: grass inside its apron
                    return 1.0 - smooth(islandInner(st) - kIslandGrass - kEase, islandInner(st) - kIslandGrass, dist(p, st.padPos));
                return in ? 0.0 : smooth(r, r + kEase, std::sqrt(d2));
            });
            continue;
        }
        const std::vector<StampPt>& g = st.ground();
        for (size_t i = 0; i + 1 < g.size(); ++i) {
            const StampPt &a = g[i], &c = g[i + 1];
            if (a.kind != kGround && c.kind != kGround) continue;  // (bridges and tunnels leave the ground alone, but up to their ends)
            const double r0 = a.hw + kVergeWidth + 0.3, r1 = c.hw + kVergeWidth + 0.3, rm = std::max(r0, r1) + kEase;
            const V2 pa{a.x, a.y}, pc{c.x, c.y};
            Box b;
            b.add(pa), b.add(pc);
            b = b.expanded(rm);
            if (!b.overlaps(tileBox)) continue;
            const V2 e = pc - pa;
            const double ee = std::max(1e-9, dot(e, e));
            // (Not by a tunnel: its median is a concrete floor from kTunnelFloorAhead m out.)
            bool byTunnel = false;
            for (size_t j = i > 0 ? i - 1 : 0, ahead = 0; j < g.size() && !byTunnel; ++j) {
                if (j > i + 1) ahead += (size_t)std::lround(std::hypot(g[j].x - g[j - 1].x, g[j].y - g[j - 1].y));
                if (ahead > kTunnelFloorAhead + 2.0) break;
                byTunnel = g[j].kind == kTunnel;
            }
            for (size_t j = i, back = 0; j-- > 0 && !byTunnel;) {
                back += (size_t)std::lround(std::hypot(g[j + 1].x - g[j].x, g[j + 1].y - g[j].y));
                if (back > kTunnelFloorAhead + 2.0) break;
                byTunnel = g[j].kind == kTunnel;
            }
            const bool grassyMedian = a.grassMedian > 0 || c.grassMedian > 0;
            const bool grassy = !byTunnel && (a.grassMedian > 0 || c.grassMedian > 0 || a.dirt > 0 || c.dirt > 0);
            clearAround(b, [&](V2 p) {
                const double tr = dot(p - pa, e) / ee, t = std::clamp(tr, 0.0, 1.0);
                if (byTunnel && grassyMedian && (tr <= 0.0 || tr >= 1.0)) return 1.0;  // (its ends: the neighbours' to say; a wide median's round caps would clear far back)
                const double r = r0 + (r1 - r0) * t;
                const V2 foot = pa + e * t;
                const double off = smooth(r, r + kEase, dist(p, foot));
                if (!grassy || off >= 1.0) return off;
                const auto lerp = [t](float x, float y) { return x + (y - x) * t; };
                const V2 nrm{lerp(a.nx, c.nx), lerp(a.ny, c.ny)};
                const double lr = std::abs(dot(p - foot, nrm) - lerp(a.ref, c.ref));  // from the reference line
                const double gm = lerp(a.grassMedian, c.grassMedian), dt = lerp(a.dirt, c.dirt);
                double keep = gm > 0.5 ? 1.0 - smooth(gm - 0.9, gm - 0.3, lr) : 0.0;
                keep = std::max(keep, dt * std::max(1.0 - smooth(0.2, 0.4, lr), 0.6 * smooth(1.45, 1.75, lr)));
                return std::max(off, keep);
            });
        }
    }
    // A ditch is kept mown: its grass shorter and thinner toward the bottom
    // (so the dip shows), the ground's own material between.
    for (const auto& sp : stamps) {
        const Stamp& st = *sp;
        if (st.pad() || !st.box.overlaps(tileBox)) continue;
        const std::vector<StampPt>& g = st.ground();
        for (size_t i = 0; i + 1 < g.size(); ++i) {
            const StampPt &a = g[i], &c = g[i + 1];
            if (a.ditch <= 0.01f && c.ditch <= 0.01f) continue;
            const double rm = std::max(a.hw + ditchWidth(a.ditch), c.hw + ditchWidth(c.ditch));
            const V2 pa{a.x, a.y}, pc{c.x, c.y}, e = pc - pa;
            Box b;
            b.add(pa), b.add(pc);
            b = b.expanded(rm);
            if (!b.overlaps(tileBox)) continue;
            const double ee = std::max(1e-9, dot(e, e));
            const int u0 = std::max(0, (int)std::floor((b.lo.x - ox) / tex)), u1 = std::min(kGrassRes - 1, (int)std::ceil((b.hi.x - ox) / tex));
            const int v0 = std::max(0, (int)std::floor((b.lo.y - oy) / tex)), v1 = std::min(kGrassRes - 1, (int)std::ceil((b.hi.y - oy) / tex));
            for (int v = v0; v <= v1; ++v)
                for (int u = u0; u <= u1; ++u) {
                    const V2 p{ox + (u + 0.5) * tex, oy + (v + 0.5) * tex};
                    const double t = std::clamp(dot(p - pa, e) / ee, 0.0, 1.0);
                    const double dep = a.ditch + (c.ditch - a.ditch) * t, hw = a.hw + (c.hw - a.hw) * t;
                    const double mow = ditchProfile(dist(p, pa + e * t) - hw, dep) * std::min(1.0, dep / 0.6);
                    if (mow > 0) m[(size_t)v * kGrassRes + u] *= (float)(1.0 - 0.6 * mow);
                }
        }
    }
    std::vector<uint8_t> out(2 * m.size());
    for (size_t q = 0; q < m.size(); ++q) {
        out[2 * q] = (uint8_t)std::lround(std::clamp(m[q], 0.0f, 1.0f) * 255.0f);
        out[2 * q + 1] = (uint8_t)std::lround(std::clamp(cl[q], 0.0f, 1.0f) * 255.0f);
    }
    return out;
}


namespace {

// part: 0 the type's own colour, 1 petal, 2 centre (from the OBJ's materials).
struct TuftVertex { float pos[3], n[3], t, part; };

// A Wavefront OBJ's triangles (polygons fanned), y up as Blender writes it,
// turned z up (x, -z, y); one vertex per position / normal / part; the part
// from the material's name ("petal...", "centre..." / "center...", else 0).
bool loadObj(const std::string& path, std::vector<TuftVertex>& verts, std::vector<uint16_t>& idx) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "grass: can't read %s\n", path.c_str());
        return false;
    }
    std::vector<std::array<float, 3>> P, N;
    std::map<std::array<int, 3>, uint16_t> seen;
    int part = 0;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "usemtl") {
            std::string name;
            ls >> name;
            for (char& ch : name) ch = (char)std::tolower((unsigned char)ch);
            part = name.rfind("petal", 0) == 0 ? 1 : name.rfind("centre", 0) == 0 || name.rfind("center", 0) == 0 ? 2 : 0;
        } else if (tag == "v" || tag == "vn") {
            float x, y, z;
            ls >> x >> y >> z;
            (tag == "v" ? P : N).push_back({x, -z, y});
        } else if (tag == "f") {
            std::vector<uint16_t> poly;
            std::string tok;
            while (ls >> tok) {
                int vi = 0, ni = 0;
                const size_t a = tok.find('/');
                vi = std::stoi(tok.substr(0, a));
                if (a != std::string::npos) {
                    const size_t b = tok.find('/', a + 1);
                    if (b != std::string::npos && b + 1 < tok.size()) ni = std::stoi(tok.substr(b + 1));
                }
                vi = vi < 0 ? (int)P.size() + vi : vi - 1;
                ni = ni < 0 ? (int)N.size() + ni : ni - 1;
                if (vi < 0 || vi >= (int)P.size()) return false;
                auto it = seen.find({vi, ni, part});
                if (it == seen.end()) {
                    TuftVertex v{};
                    v.part = (float)part;
                    for (int k = 0; k < 3; ++k) v.pos[k] = P[vi][k], v.n[k] = ni >= 0 && ni < (int)N.size() ? N[ni][k] : (k == 2 ? 1.0f : 0.0f);
                    it = seen.emplace(std::array<int, 3>{vi, ni, part}, (uint16_t)verts.size()).first;
                    verts.push_back(v);
                }
                poly.push_back(it->second);
            }
            for (size_t k = 1; k + 1 < poly.size(); ++k) idx.insert(idx.end(), {poly[0], poly[k], poly[k + 1]});
        }
    }
    return !idx.empty();
}

}  // namespace

// Both meshes in one vertex and one index buffer, the full one first; set
// round the full mesh's footprint centre, its base at z = 0, t = z / its height.
bool Scatter::loadMeshes() {
    std::vector<TuftVertex> v[kLods];
    std::vector<uint16_t> ix[kLods];
    const std::string names[kLods] = {kind_.mesh + ".obj", kind_.mesh + "_low.obj", kind_.mesh + "_lower.obj"};
    for (int l = 0; l < kLods; ++l)
        if (!loadObj(std::string(RG_ASSET_DIR) + "/foliage/" + names[l], v[l], ix[l])) {
            if (l == 0) return false;
            v[l] = v[l - 1], ix[l] = ix[l - 1];  // (a level missing: the one before it)
        }
    float lo[3] = {1e9f, 1e9f, 1e9f}, hi[3] = {-1e9f, -1e9f, -1e9f};
    for (const TuftVertex& q : v[0])
        for (int k = 0; k < 3; ++k) lo[k] = std::min(lo[k], q.pos[k]), hi[k] = std::max(hi[k], q.pos[k]);
    const float cx = 0.5f * (lo[0] + hi[0]), cy = 0.5f * (lo[1] + hi[1]);
    meshHeight_ = std::max(1e-3f, hi[2] - lo[2]);
    meshRadius_ = 0;
    std::vector<TuftVertex> all;
    std::vector<uint16_t> allIx;
    for (int l = 0; l < kLods; ++l) {
        mesh_[l].baseVertex = (int32_t)all.size();
        mesh_[l].firstIndex = (uint32_t)allIx.size();
        mesh_[l].indices = (uint32_t)ix[l].size();
        for (TuftVertex q : v[l]) {
            q.pos[0] -= cx, q.pos[1] -= cy, q.pos[2] -= lo[2];
            q.t = std::clamp(q.pos[2] / meshHeight_, 0.0f, 1.0f);
            meshRadius_ = std::max(meshRadius_, std::hypot(q.pos[0], q.pos[1]));
            all.push_back(q);
        }
        allIx.insert(allIx.end(), ix[l].begin(), ix[l].end());
    }
    vb_ = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)(all.size() * sizeof(TuftVertex)));
    ib_ = gpu_->buffer(SDL_GPU_BUFFERUSAGE_INDEX, (uint32_t)(allIx.size() * sizeof(uint16_t)));
    if (!vb_ || !ib_) return false;
    gpu_->uploadBuffer(vb_, all.data(), (uint32_t)(all.size() * sizeof(TuftVertex)));
    gpu_->uploadBuffer(ib_, allIx.data(), (uint32_t)(allIx.size() * sizeof(uint16_t)));
    return true;
}

SDL_GPUGraphicsPipeline* Scatter::pipeline(bool wire) {
    SDL_GPUGraphicsPipeline*& slot = pipes_[wire];
    if (slot) return slot;
    SDL_GPUShader* v = gpu_->shader("scatter.vert");
    SDL_GPUShader* f = gpu_->shader("scatter.frag");
    if (!v || !f) return nullptr;
    SDL_GPUVertexBufferDescription vb{};
    vb.slot = 0;
    vb.pitch = sizeof(TuftVertex);
    vb.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
    const SDL_GPUVertexAttribute at[4] = {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(TuftVertex, pos)},
                                          {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(TuftVertex, n)},
                                          {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, offsetof(TuftVertex, t)},
                                          {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, offsetof(TuftVertex, part)}};
    SDL_GPUColorTargetDescription ct{};
    ct.format = colorFormat_;
    SDL_GPUGraphicsPipelineCreateInfo ci{};
    ci.vertex_shader = v;
    ci.fragment_shader = f;
    ci.vertex_input_state.vertex_buffer_descriptions = &vb;
    ci.vertex_input_state.num_vertex_buffers = 1;
    ci.vertex_input_state.vertex_attributes = at;
    ci.vertex_input_state.num_vertex_attributes = 4;
    ci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    ci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;  // (blades are single planes, seen from both sides)
    ci.rasterizer_state.fill_mode = wire ? SDL_GPU_FILLMODE_LINE : SDL_GPU_FILLMODE_FILL;
    ci.multisample_state.sample_count = samples_;
    ci.depth_stencil_state.enable_depth_test = true;
    ci.depth_stencil_state.enable_depth_write = true;
    ci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;  // reversed-Z
    SDL_GPUColorTargetDescription cts[2] = {ct, {}};
    cts[1].format = kSceneDistFormat;  // (the opaque pass: colour and distance)
    ci.target_info.color_target_descriptions = cts;
    ci.target_info.num_color_targets = 2;
    ci.target_info.has_depth_stencil_target = true;
    ci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    slot = SDL_CreateGPUGraphicsPipeline(gpu_->device(), &ci);
    if (!slot) std::fprintf(stderr, "%s pipeline: %s\n", kind_.name.c_str(), SDL_GetError());
    SDL_ReleaseGPUShader(gpu_->device(), v);
    SDL_ReleaseGPUShader(gpu_->device(), f);
    return slot;
}

ScatterKind grassKind() { return {"Grass", "grass", "--grass", {128 * 1024, 256 * 1024, 512 * 1024}, false, ScatterParams{}}; }

// Wildflowers: thin stems with daisy heads, a few per m2 in drifts, over the
// grass (the same mask), poking out of it.
ScatterKind flowerKind() {
    ScatterParams f;
    f.density = 3.0f, f.fullTo = 15.0f, f.goneBy = 120.0f, f.grow = 1.8f, f.lodDist = 5.0f, f.lowDist = 20.0f;
    f.height = 0.95f, f.heightVar = 0.25f, f.width = 1.3f, f.sizeNoise = 0.2f, f.sizeNoiseScale = 6.0f;
    f.patchiness = 0.3f, f.clumpScale = 10.0f, f.clumpCover = 0.35f;
    f.baseColor[0] = 0.25f, f.baseColor[1] = 0.40f, f.baseColor[2] = 0.12f;
    f.terrainMatch = 0.0f, f.dry = 0.3f, f.variation = 0.15f, f.hueVariation = 0.15f, f.saturation = 1.0f, f.brightness = 1.0f;
    for (int k = 0; k < 3; ++k) f.rootColor[k] = 0.85f, f.tipColor[k] = 1.0f, f.colorMul[k] = 1.0f;
    f.skyNormals = 0.35f, f.rootShade = 0.4f, f.translucency = 0.6f;
    return {"Wildflowers", "flower", "--flowers", {16 * 1024, 32 * 1024, 64 * 1024}, true, f};
}

bool Scatter::init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples, uint32_t layers, const ScatterKind& kind,
                   const Scatter* masksFrom) {
    gpu_ = &gpu;
    colorFormat_ = colorFormat;
    samples_ = samples;
    kind_ = kind;
    p = kind.defaults;
    ownMasks_ = masksFrom == nullptr;
    masks_ = ownMasks_ ? gpu.texture(kGrassRes, kGrassRes, SDL_GPU_TEXTUREFORMAT_R8G8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, layers) : masksFrom->masks_;
    gen_ = gpu.computePipeline("scatter.comp");
    noCrush_ = gpu.texture(1, 1, SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, SDL_GPU_TEXTUREUSAGE_SAMPLER);
    if (noCrush_) {
        const uint16_t zero[4] = {0, 0, 0, 0};
        gpu.uploadTexture(noCrush_, zero, 1, 1, 8);
    }
    insts_ = gpu.buffer(SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE | SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ,
                        (kind.caps[0] + kind.caps[1] + kind.caps[2]) * 48);
    args_ = gpu.buffer(SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE | SDL_GPU_BUFFERUSAGE_INDIRECT, kLods * sizeof(SDL_GPUIndexedIndirectDrawCommand));
    chunkBuf_ = gpu.buffer(SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ, kMaxChunks * sizeof(Chunk));
    const bool ok = masks_ && gen_ && insts_ && args_ && chunkBuf_ && loadMeshes() && pipeline(false);
    if (!ok) {
        std::fprintf(stderr, "%s: init failed, none drawn\n", kind.name.c_str());
        p.on = false;
    }
    ready_ = ok;
    return ok;
}

void Scatter::shutdown() {
    if (!gpu_) return;
    SDL_GPUDevice* d = gpu_->device();
    if (masks_ && ownMasks_) SDL_ReleaseGPUTexture(d, masks_);
    masks_ = nullptr;
    if (noCrush_) SDL_ReleaseGPUTexture(d, noCrush_), noCrush_ = nullptr;
    for (SDL_GPUBuffer* b : {insts_, args_, chunkBuf_, vb_, ib_})
        if (b) gpu_->releaseBuffer(b);
    if (gen_) SDL_ReleaseGPUComputePipeline(d, gen_);
    for (SDL_GPUGraphicsPipeline*& q : pipes_)
        if (q) SDL_ReleaseGPUGraphicsPipeline(d, q), q = nullptr;
    gpu_ = nullptr;
}

void Scatter::uploadMask(uint32_t layer, const std::vector<uint8_t>& mask) {
    if (masks_ && ownMasks_ && mask.size() == (size_t)2 * kGrassRes * kGrassRes) gpu_->uploadTexture(masks_, mask.data(), kGrassRes, kGrassRes, 2, layer);
}

void Scatter::ui() {
    if (!ImGui::CollapsingHeader(kind_.name.c_str())) return;
    ImGui::PushID(kind_.name.c_str());
    ImGui::Checkbox("on", &p.on);
    ImGui::SameLine();
    if (ImGui::Button("defaults")) {
        const bool on = p.on;
        p = kind_.defaults;
        p.on = on;
    }
    ImGui::TextDisabled("%d chunks, %llu candidates; mesh %u / %u / %u triangles", chunks(), (unsigned long long)candidates_,
                        meshTriangles(0), meshTriangles(1), meshTriangles(2));
    ImGui::SeparatorText("amount");
    ImGui::SliderFloat("per m2", &p.density, 0.1f, 150.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("full density to (m)", &p.fullTo, 2.0f, 100.0f, "%.0f");
    ImGui::SliderFloat("gone by (m)", &p.goneBy, 10.0f, 300.0f, "%.0f");
    p.goneBy = std::max(p.goneBy, p.fullTo + 5.0f);
    ImGui::SliderFloat("far growth (max)", &p.grow, 1.0f, 6.0f, "%.2f");
    ImGui::SliderFloat("full mesh to (m)", &p.lodDist, 0.0f, 100.0f, "%.0f");
    ImGui::SliderFloat("low mesh to (m)", &p.lowDist, 0.0f, 200.0f, "%.0f");
    p.lowDist = std::max(p.lowDist, p.lodDist);
    ImGui::SliderFloat("patchiness", &p.patchiness, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("clump cover", &p.clumpCover, 0.02f, 1.0f, "%.2f");
    ImGui::SliderFloat("clump size (m)", &p.clumpScale, 1.0f, 100.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    ImGui::SeparatorText("size");
    ImGui::SliderFloat("height (m)", &p.height, 0.05f, 1.5f, "%.2f");
    ImGui::SliderFloat("height variation", &p.heightVar, 0.0f, 0.8f, "%.2f");
    ImGui::SliderFloat("footprint scale", &p.width, 0.3f, 4.0f, "%.2f");
    ImGui::SliderFloat("size noise", &p.sizeNoise, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("size noise scale (m)", &p.sizeNoiseScale, 2.0f, 200.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    if (ownMasks_) {  // (the grass's wind: the other types and the ground texture take it)
        ImGui::SeparatorText("wind");
        ImGui::SliderFloat("strength", &p.wind, 0.0f, 0.8f, "%.2f");
        ImGui::SliderFloat("speed", &p.windSpeed, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("toward (deg)", &p.windDirDeg, 0.0f, 360.0f, "%.0f");
        ImGui::SliderFloat("ground texture bend", &p.groundWind, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("ground bend out to (m)", &p.groundWindTo, 0.0f, 1000.0f, "%.0f");
    }
    if (kind_.petals) {
        ImGui::SeparatorText("flowers");
        for (int i = 0; i < 4; ++i) {
            char nm[32];
            std::snprintf(nm, sizeof nm, "petal colour %d", i + 1);
            ImGui::BeginDisabled(i >= (int)p.petalColors);
            ImGui::ColorEdit3(nm, p.petalColor[i], ImGuiColorEditFlags_Float);
            ImGui::EndDisabled();
        }
        int nc = (int)p.petalColors;
        if (ImGui::SliderInt("colours used", &nc, 1, 4)) p.petalColors = (float)nc;
        ImGui::SliderFloat("colour clumping", &p.colorClumping, 0.0f, 1.0f, "%.2f");
        ImGui::SliderFloat("petal brightness variation", &p.petalVariation, 0.0f, 0.5f, "%.2f");
        ImGui::ColorEdit3("centre colour", p.centreColor, ImGuiColorEditFlags_Float);
    }
    ImGui::SeparatorText("colour");
    ImGui::ColorEdit3("base colour", p.baseColor, ImGuiColorEditFlags_Float);
    ImGui::SliderFloat("terrain palette match", &p.terrainMatch, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("ground texture match", &p.textureMatch, 0.0f, 1.0f, "%.2f");
    ImGui::ColorEdit3("dry colour", p.dryColor, ImGuiColorEditFlags_Float);
    ImGui::SliderFloat("dry patches", &p.dry, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("edge decay", &p.edgeDecay, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("brightness variation", &p.variation, 0.0f, 0.5f, "%.2f");
    ImGui::SliderFloat("hue variation", &p.hueVariation, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("saturation", &p.saturation, 0.0f, 2.0f, "%.2f");
    ImGui::SliderFloat("brightness", &p.brightness, 0.2f, 2.0f, "%.2f");
    ImGui::ColorEdit3("root colour (x)", p.rootColor, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    ImGui::ColorEdit3("tip colour (x)", p.tipColor, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    ImGui::ColorEdit3(ownMasks_ ? "colour multiplier (tufts + ground)" : "colour multiplier", p.colorMul, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    ImGui::SeparatorText("light");
    ImGui::SliderFloat("normals to sky", &p.skyNormals, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("root shade", &p.rootShade, 0.0f, 0.9f, "%.2f");
    ImGui::SliderFloat("translucency", &p.translucency, 0.0f, 1.5f, "%.2f");
    ImGui::Separator();
    if (ImGui::Button("copy settings")) {
        const std::string d = describe();
        ImGui::SetClipboardText(d.c_str());
        std::printf("%s settings: %s %s\n", kind_.name.c_str(), kind_.option.c_str(), d.c_str());
    }
    ImGui::SameLine();
    ImGui::TextDisabled("(as a %s string, to the clipboard and stdout)", kind_.option.c_str());
    ImGui::PopID();
}

bool Scatter::set(const std::string& list) {
    struct F { const char* name; float* f; bool* b; };
    const F fields[] = {{"on", nullptr, &p.on}, {"density", &p.density, nullptr}, {"fullTo", &p.fullTo, nullptr},
                        {"goneBy", &p.goneBy, nullptr}, {"grow", &p.grow, nullptr}, {"lodDist", &p.lodDist, nullptr}, {"lowDist", &p.lowDist, nullptr},
                        {"height", &p.height, nullptr}, {"heightVar", &p.heightVar, nullptr}, {"width", &p.width, nullptr},
                        {"patchiness", &p.patchiness, nullptr}, {"wind", &p.wind, nullptr}, {"windSpeed", &p.windSpeed, nullptr},
                        {"windDirDeg", &p.windDirDeg, nullptr}, {"sizeNoise", &p.sizeNoise, nullptr},
                        {"sizeNoiseScale", &p.sizeNoiseScale, nullptr}, {"groundWind", &p.groundWind, nullptr},
                        {"groundWindTo", &p.groundWindTo, nullptr}, {"terrainMatch", &p.terrainMatch, nullptr},
                        {"variation", &p.variation, nullptr}, {"dry", &p.dry, nullptr}, {"brightness", &p.brightness, nullptr},
                        {"skyNormals", &p.skyNormals, nullptr}, {"rootShade", &p.rootShade, nullptr},
                        {"translucency", &p.translucency, nullptr}, {"textureMatch", &p.textureMatch, nullptr},
                        {"hueVariation", &p.hueVariation, nullptr}, {"saturation", &p.saturation, nullptr},
                        {"baseR", &p.baseColor[0], nullptr}, {"baseG", &p.baseColor[1], nullptr}, {"baseB", &p.baseColor[2], nullptr},
                        {"dryR", &p.dryColor[0], nullptr}, {"dryG", &p.dryColor[1], nullptr}, {"dryB", &p.dryColor[2], nullptr},
                        {"rootR", &p.rootColor[0], nullptr}, {"rootG", &p.rootColor[1], nullptr}, {"rootB", &p.rootColor[2], nullptr},
                        {"tipR", &p.tipColor[0], nullptr}, {"tipG", &p.tipColor[1], nullptr}, {"tipB", &p.tipColor[2], nullptr},
                        {"mulR", &p.colorMul[0], nullptr}, {"mulG", &p.colorMul[1], nullptr}, {"mulB", &p.colorMul[2], nullptr},
                        {"clumpScale", &p.clumpScale, nullptr}, {"edgeDecay", &p.edgeDecay, nullptr}, {"clumpCover", &p.clumpCover, nullptr},
                        {"petalColors", &p.petalColors, nullptr}, {"colorClumping", &p.colorClumping, nullptr},
                        {"petalVariation", &p.petalVariation, nullptr},
                        {"petal1R", &p.petalColor[0][0], nullptr}, {"petal1G", &p.petalColor[0][1], nullptr}, {"petal1B", &p.petalColor[0][2], nullptr},
                        {"petal2R", &p.petalColor[1][0], nullptr}, {"petal2G", &p.petalColor[1][1], nullptr}, {"petal2B", &p.petalColor[1][2], nullptr},
                        {"petal3R", &p.petalColor[2][0], nullptr}, {"petal3G", &p.petalColor[2][1], nullptr}, {"petal3B", &p.petalColor[2][2], nullptr},
                        {"petal4R", &p.petalColor[3][0], nullptr}, {"petal4G", &p.petalColor[3][1], nullptr}, {"petal4B", &p.petalColor[3][2], nullptr},
                        {"centreR", &p.centreColor[0], nullptr}, {"centreG", &p.centreColor[1], nullptr}, {"centreB", &p.centreColor[2], nullptr}};
    bool ok = true;
    for (size_t i = 0; i < list.size();) {
        size_t j = list.find(',', i);
        if (j == std::string::npos) j = list.size();
        const std::string kv = list.substr(i, j - i);
        i = j + 1;
        const size_t q = kv.find('=');
        const std::string k = kv.substr(0, q);
        const float v = q == std::string::npos ? 1.0f : std::strtof(kv.c_str() + q + 1, nullptr);
        bool found = false;
        for (const F& f : fields)
            if (k == f.name) {
                if (f.f) *f.f = v;
                else *f.b = v != 0.0f;
                found = true;
            }
        if (!found) std::fprintf(stderr, "%s: no parameter '%s'\n", kind_.option.c_str(), k.c_str()), ok = false;
    }
    return ok;
}

std::string Scatter::describe() const {
    const ScatterParams& d = kind_.defaults;
    std::string out;
    char buf[64];
    auto add = [&](const char* name, float v, float def) {
        if (v == def) return;
        std::snprintf(buf, sizeof buf, "%s%s=%g", out.empty() ? "" : ",", name, v);
        out += buf;
    };
    const char* rgb = "RGB";
    auto add3 = [&](const char* name, const float* v, const float* def) {
        for (int k = 0; k < 3; ++k) {
            const std::string n = std::string(name) + rgb[k];
            add(n.c_str(), v[k], def[k]);
        }
    };
    add("on", p.on, d.on), add("density", p.density, d.density), add("fullTo", p.fullTo, d.fullTo), add("goneBy", p.goneBy, d.goneBy);
    add("grow", p.grow, d.grow), add("lodDist", p.lodDist, d.lodDist), add("lowDist", p.lowDist, d.lowDist), add("height", p.height, d.height);
    add("heightVar", p.heightVar, d.heightVar), add("width", p.width, d.width), add("patchiness", p.patchiness, d.patchiness);
    add("sizeNoise", p.sizeNoise, d.sizeNoise), add("sizeNoiseScale", p.sizeNoiseScale, d.sizeNoiseScale);
    add("groundWind", p.groundWind, d.groundWind), add("groundWindTo", p.groundWindTo, d.groundWindTo);
    add("wind", p.wind, d.wind), add("windSpeed", p.windSpeed, d.windSpeed), add("windDirDeg", p.windDirDeg, d.windDirDeg);
    add3("base", p.baseColor, d.baseColor), add("terrainMatch", p.terrainMatch, d.terrainMatch);
    add("textureMatch", p.textureMatch, d.textureMatch), add3("dry", p.dryColor, d.dryColor), add("dry", p.dry, d.dry);
    add("variation", p.variation, d.variation), add("hueVariation", p.hueVariation, d.hueVariation);
    add("saturation", p.saturation, d.saturation), add("brightness", p.brightness, d.brightness);
    add3("root", p.rootColor, d.rootColor), add3("tip", p.tipColor, d.tipColor), add3("mul", p.colorMul, d.colorMul), add("skyNormals", p.skyNormals, d.skyNormals);
    add("rootShade", p.rootShade, d.rootShade), add("translucency", p.translucency, d.translucency);
    add("edgeDecay", p.edgeDecay, d.edgeDecay), add("clumpScale", p.clumpScale, d.clumpScale), add("clumpCover", p.clumpCover, d.clumpCover);
    if (kind_.petals) {
        add("petalColors", p.petalColors, d.petalColors), add("colorClumping", p.colorClumping, d.colorClumping);
        add("petalVariation", p.petalVariation, d.petalVariation);
        for (int i = 0; i < 4; ++i) {
            const std::string n = "petal" + std::to_string(i + 1);
            add3(n.c_str(), p.petalColor[i], d.petalColor[i]);
        }
        add3("centre", p.centreColor, d.centreColor);
    }
    return out.empty() ? "on=1" : out;
}

void Scatter::plan(const std::vector<Node>& nodes, V2 cam, double camZ, const double planes[5][4], const float detail[4]) {
    chunks_.clear();
    candidates_ = 0;
    maxGroups_ = 0;
    planned_ = false;
    if (!p.on || !ready_ || p.density <= 0) return;
    const double full = std::max(1.0f, p.fullTo), gone = std::max<double>(p.goneBy, full + 1.0);
    auto keep = [&](double d) {
        const double k = std::min(1.0, (full / std::max(d, 1.0)) * (full / std::max(d, 1.0)));
        return k * (1.0 - smooth(0.7 * gone, gone, d));
    };
    const double scaleH = p.height / meshHeight_;
    const double tall = p.height * (1 + p.heightVar) * std::sqrt(p.grow) * 1.15;
    const double r = meshRadius_ * p.width * 1.15 * p.grow + 0.1;
    const int per = (int)std::lround(kLeaf / kChunk);
    for (const Node& n : nodes)
        for (int cy = 0; cy < per && (int)chunks_.size() < kMaxChunks; ++cy)
            for (int cx = 0; cx < per && (int)chunks_.size() < kMaxChunks; ++cx) {
                const double wx = n.ox + cx * kChunk, wy = n.oy + cy * kChunk;
                const double x0 = wx - cam.x, y0 = wy - cam.y, x1 = x0 + kChunk, y1 = y0 + kChunk;
                const double dx = x0 > 0 ? x0 : x1 < 0 ? -x1 : 0.0, dy = y0 > 0 ? y0 : y1 < 0 ? -y1 : 0.0;
                const double d = std::sqrt(dx * dx + dy * dy);
                if (d >= gone) continue;
                if (!boxIn(planes, x0 - r, y0 - r, n.zmin - camZ - 1.0, x1 + r, y1 + r, n.zmax - camZ + 1.0 + tall)) continue;
                const double k = keep(d);  // (keep only falls with distance: its nearest point keeps the most)
                const int count = (int)std::ceil(p.density * kChunk * kChunk * k);
                if (count <= 0) continue;
                Chunk c{};
                c.a[0] = (float)x0, c.a[1] = (float)y0, c.a[2] = (float)n.layer, c.a[3] = (float)k;
                c.b[0] = (float)(cx * kChunk), c.b[1] = (float)(cy * kChunk);
                c.c[0] = (int32_t)std::llround(wx / kChunk), c.c[1] = (int32_t)std::llround(wy / kChunk), c.c[2] = count;
                chunks_.push_back(c);
                candidates_ += (uint64_t)count;
                maxGroups_ = std::max(maxGroups_, (uint32_t)((count + 63) / 64));
            }
    if (chunks_.empty()) return;
    gpu_->uploadBuffer(chunkBuf_, chunks_.data(), (uint32_t)(chunks_.size() * sizeof(Chunk)));
    SDL_GPUIndexedIndirectDrawCommand args[kLods]{};
    for (int l = 0; l < kLods; ++l) args[l].num_indices = mesh_[l].indices, args[l].first_index = mesh_[l].firstIndex, args[l].vertex_offset = mesh_[l].baseVertex;
    gpu_->uploadBuffer(args_, args, sizeof(args));
    for (int q = 0; q < 5; ++q)
        for (int i = 0; i < 4; ++i) cu_.planes[q][i] = (float)planes[q][i];
    cu_.cam[0] = cu_.cam[1] = 0.0f, cu_.cam[2] = (float)camZ, cu_.cam[3] = 0.0f;
    std::memcpy(cu_.detail, detail, sizeof(cu_.detail));
    cu_.keep[0] = (float)full, cu_.keep[1] = (float)gone, cu_.keep[2] = p.density, cu_.keep[3] = (float)kChunk;
    cu_.shape[0] = (float)scaleH, cu_.shape[1] = p.heightVar, cu_.shape[2] = p.width, cu_.shape[3] = p.patchiness;
    cu_.look[0] = p.dry, cu_.look[1] = p.grow, cu_.look[2] = meshHeight_, cu_.look[3] = meshRadius_;
    cu_.lod[0] = p.lodDist, cu_.lod[1] = std::max(p.lodDist, p.lowDist);
    cu_.lod[2] = p.sizeNoise, cu_.lod[3] = std::max(1.0f, p.sizeNoiseScale);
    cu_.cap[0] = kind_.caps[0], cu_.cap[1] = kind_.caps[1], cu_.cap[2] = kind_.caps[2], cu_.cap[3] = 0;
    cu_.clump[0] = std::max(0.5f, p.clumpScale), cu_.clump[1] = std::clamp(p.clumpCover, 0.0f, 1.0f);
    cu_.clump[2] = std::clamp(p.colorClumping, 0.0f, 1.0f), cu_.clump[3] = std::clamp(std::round(p.petalColors), 1.0f, 4.0f);
    planned_ = true;
}

void Scatter::setCrush(SDL_GPUTexture* tex, SDL_GPUSampler* sampler, const float params[4]) {
    crush_ = tex, crushSampler_ = sampler;
    for (int k = 0; k < 4; ++k) cu_.crush[k] = params[k];
    if (!tex) cu_.crush[3] = 0;
}

void Scatter::generate(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* heights, SDL_GPUSampler* nearest, double time) {
    if (!planned_) return;
    cu_.cam[3] = (float)std::fmod(time, 3600.0);
    cu_.wind[0] = (float)std::cos(p.windDirDeg * kDeg), cu_.wind[1] = (float)std::sin(p.windDirDeg * kDeg), cu_.wind[2] = p.wind, cu_.wind[3] = p.windSpeed;
    cu_.color[0] = p.terrainMatch, cu_.color[1] = p.variation, cu_.color[2] = p.brightness, cu_.color[3] = p.saturation;
    for (int k = 0; k < 3; ++k) cu_.base[k] = p.baseColor[k], cu_.dryCol[k] = p.dryColor[k], cu_.texMean[k] = groundMean_[k];
    for (int k = 0; k < 3; ++k) cu_.mul[k] = p.colorMul[k];
    cu_.mul[3] = 0;
    cu_.base[3] = p.textureMatch, cu_.dryCol[3] = p.hueVariation, cu_.texMean[3] = std::clamp(p.edgeDecay, 0.0f, 1.0f);
    SDL_GPUStorageBufferReadWriteBinding rw[2] = {{insts_, false, 0, 0, 0}, {args_, false, 0, 0, 0}};
    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, rw, 2);
    SDL_BindGPUComputePipeline(cp, gen_);
    if (!crush_) cu_.crush[3] = 0;
    SDL_GPUTextureSamplerBinding tb[3] = {{heights, nearest}, {masks_, nearest}, {crush_ ? crush_ : noCrush_, crush_ ? crushSampler_ : nearest}};
    SDL_BindGPUComputeSamplers(cp, 0, tb, 3);
    SDL_BindGPUComputeStorageBuffers(cp, 0, &chunkBuf_, 1);
    SDL_PushGPUComputeUniformData(cmd, 0, &cu_, sizeof(cu_));
    SDL_DispatchGPUCompute(cp, maxGroups_, (uint32_t)chunks_.size(), 1);
    SDL_EndGPUComputePass(cp);
}

bool Scatter::readCounts(uint32_t out[3]) {
    out[0] = out[1] = out[2] = 0;
    if (!ready_ || !planned_) return false;
    SDL_GPUDevice* d = gpu_->device();
    SDL_GPUTransferBufferCreateInfo tci{};
    tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    tci.size = kLods * sizeof(SDL_GPUIndexedIndirectDrawCommand);
    SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(d, &tci);
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(d);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUBufferRegion src{args_, 0, tci.size};
    SDL_GPUTransferBufferLocation dst{tb, 0};
    SDL_DownloadFromGPUBuffer(cp, &src, &dst);
    SDL_EndGPUCopyPass(cp);
    SDL_GPUFence* f = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
    SDL_WaitForGPUFences(d, true, &f, 1);
    SDL_ReleaseGPUFence(d, f);
    const auto* a = (const SDL_GPUIndexedIndirectDrawCommand*)SDL_MapGPUTransferBuffer(d, tb, false);
    for (int l = 0; l < kLods; ++l) out[l] = a[l].num_instances;
    SDL_UnmapGPUTransferBuffer(d, tb);
    SDL_ReleaseGPUTransferBuffer(d, tb);
    return true;
}

void Scatter::draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16], const float sun[3], const float fog[3],
                 float fogDensity, bool wire) {
    if (!planned_) return;
    SDL_GPUGraphicsPipeline* pipe = pipeline(wire);
    if (!pipe) return;
    SDL_BindGPUGraphicsPipeline(pass, pipe);
    SDL_GPUBufferBinding vbb{vb_, 0};
    SDL_BindGPUVertexBuffers(pass, 0, &vbb, 1);
    SDL_GPUBufferBinding ibb{ib_, 0};
    SDL_BindGPUIndexBuffer(pass, &ibb, SDL_GPU_INDEXELEMENTSIZE_16BIT);
    SDL_BindGPUVertexStorageBuffers(pass, 0, &insts_, 1);
    struct { float sun[4], fog[4], params[4], light[4], root[4], tip[4]; } fu{
        {sun[0], sun[1], sun[2], 0},
        {fog[0], fog[1], fog[2], 1},
        {fogDensity, wire ? 1.0f : 0.0f, 0.0f, p.rootShade},
        {p.translucency, 0, 0, 0},
        {p.rootColor[0], p.rootColor[1], p.rootColor[2], 0},
        {p.tipColor[0], p.tipColor[1], p.tipColor[2], 0}};
    SDL_PushGPUFragmentUniformData(cmd, 0, &fu, sizeof(fu));
    if (shadowMap_[0].texture) SDL_BindGPUFragmentSamplers(pass, 0, shadowMap_, 2);  // (the shadow maps: its only samplers)
    struct { float viewProj[16], draw[4], petal[4][4], centre[4], petalVar[4]; } gu{};
    gu.petalVar[1] = (float)gCurveK;
    for (int i = 0; i < 4; ++i)
        for (int k = 0; k < 3; ++k) gu.petal[i][k] = p.petalColor[i][k];
    for (int k = 0; k < 3; ++k) gu.centre[k] = p.centreColor[k];
    gu.petalVar[0] = p.petalVariation;
    std::memcpy(gu.viewProj, viewProj, sizeof(gu.viewProj));
    uint32_t first = 0;
    for (int l = 0; l < kLods; ++l) {
        gu.draw[0] = (float)first, gu.draw[1] = p.skyNormals, gu.draw[2] = meshHeight_, gu.draw[3] = 0;
        SDL_PushGPUVertexUniformData(cmd, 0, &gu, sizeof(gu));
        SDL_DrawGPUIndexedPrimitivesIndirect(pass, args_, (uint32_t)(l * sizeof(SDL_GPUIndexedIndirectDrawCommand)), 1);
        first += kind_.caps[l];
    }
}

}  // namespace rg
