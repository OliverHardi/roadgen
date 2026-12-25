#define CGLTF_IMPLEMENTATION
#include "carmodel.hpp"

#include <meshoptimizer.h>

#include <cgltf.h>
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <tuple>

namespace rg {

namespace {

// Real lengths (m) by model: what each is drawn after.
double realLength(const std::string& name) {
    static const std::map<std::string, double> len = {
        {"armor", 5.0}, {"coupe", 4.6}, {"fenyr", 4.5},  {"ghini", 4.5}, {"italia", 4.55}, {"jeep", 4.3},
        {"kamaro", 4.8}, {"lamb", 4.6}, {"mobil", 4.7}, {"police", 5.0}, {"rally", 4.1},  {"van", 5.1}};
    auto it = len.find(name);
    return it == len.end() ? 4.6 : it->second;
}

struct Palette {
    int w = 0, h = 0;
    std::vector<uint8_t> px;  // RGBA8
    uint32_t at(float u, float v) const {
        if (px.empty()) return 0xffc8c8c8u;
        const int x = std::clamp((int)std::floor(u * w), 0, w - 1), y = std::clamp((int)std::floor(v * h), 0, h - 1);
        const uint8_t* p = &px[(size_t)(y * w + x) * 4];
        return p[0] | (p[1] << 8) | (p[2] << 16) | 0xff000000u;
    }
};

// An image's pixels (its texture's, decoded once).
const Palette* paletteOf(const cgltf_texture_view& tv, std::map<const cgltf_image*, Palette>& cache) {
    if (!tv.texture || !tv.texture->image) return nullptr;
    const cgltf_image* im = tv.texture->image;
    auto it = cache.find(im);
    if (it != cache.end()) return &it->second;
    Palette& p = cache[im];
    if (im->buffer_view) {
        int n = 0;
        uint8_t* d = stbi_load_from_memory(cgltf_buffer_view_data(im->buffer_view), (int)im->buffer_view->size, &p.w, &p.h, &n, 4);
        if (d) p.px.assign(d, d + (size_t)p.w * p.h * 4), stbi_image_free(d);
    }
    return &p;
}

uint32_t scaleRgb(uint32_t c, const float f[4]) {
    auto ch = [&](int k) { return (uint32_t)std::clamp((int)std::lround(((c >> (8 * k)) & 255) * f[k]), 0, 255); };
    return ch(0) | (ch(1) << 8) | (ch(2) << 16) | 0xff000000u;
}

struct Tri { float p[3][3], n[3][3]; uint32_t col[3]; float rough = 0.5f, metal = 0.0f; };

// A mesh's triangles, its points through `m` (column major), coloured from
// its materials; `light` / `glass`: which they were.
void meshTris(const cgltf_mesh& mesh, const float m[16], std::map<const cgltf_image*, Palette>& cache, std::vector<Tri>& out,
              std::vector<uint8_t>& kind) {  // kind: 0 plain, 1 light, 2 glass
    for (cgltf_size pi = 0; pi < mesh.primitives_count; ++pi) {
        const cgltf_primitive& pr = mesh.primitives[pi];
        if (pr.type != cgltf_primitive_type_triangles) continue;
        const cgltf_accessor *pos = nullptr, *uv = nullptr, *nrm = nullptr;
        for (cgltf_size a = 0; a < pr.attributes_count; ++a) {
            if (pr.attributes[a].type == cgltf_attribute_type_position) pos = pr.attributes[a].data;
            if (pr.attributes[a].type == cgltf_attribute_type_normal) nrm = pr.attributes[a].data;
            if (pr.attributes[a].type == cgltf_attribute_type_texcoord && pr.attributes[a].index == 0) uv = pr.attributes[a].data;
        }
        if (!pos) continue;
        const cgltf_material* mat = pr.material;
        const std::string mname = mat && mat->name ? mat->name : "";
        const uint8_t k = mname == "light" ? 1 : mname == "glass" ? 2 : 0;
        const Palette* pal = nullptr;
        float fac[4] = {1, 1, 1, 1};
        float rough = k == 0 ? 0.5f : 0.05f, metal = 0.0f;  // (lights have none: glass over them)
        if (mat && mat->has_pbr_metallic_roughness && k != 1)
            rough = mat->pbr_metallic_roughness.roughness_factor, metal = mat->pbr_metallic_roughness.metallic_factor;
        if (mat) {
            if (k == 1 && mat->emissive_texture.texture) pal = paletteOf(mat->emissive_texture, cache);
            else if (mat->has_pbr_metallic_roughness) {
                pal = paletteOf(mat->pbr_metallic_roughness.base_color_texture, cache);
                std::memcpy(fac, mat->pbr_metallic_roughness.base_color_factor, sizeof fac);
            }
        }
        // (normals through m's inverse transpose: its cofactors, scale aside)
        float nm[9];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) {
                const int r1 = (r + 1) % 3, r2 = (r + 2) % 3, c1 = (c + 1) % 3, c2 = (c + 2) % 3;
                nm[r * 3 + c] = m[c1 * 4 + r1] * m[c2 * 4 + r2] - m[c2 * 4 + r1] * m[c1 * 4 + r2];
            }
        const cgltf_size n = pr.indices ? pr.indices->count : pos->count;
        for (cgltf_size i = 0; i + 2 < n; i += 3) {
            Tri t;
            t.rough = rough, t.metal = metal;
            float fn[3];  // (the face's own, where the model has none)
            {
                float a[3], b[3], c[3];
                for (int v = 0; v < 3; ++v) {
                    const cgltf_size ix = pr.indices ? cgltf_accessor_read_index(pr.indices, i + v) : i + v;
                    float p[3] = {};
                    cgltf_accessor_read_float(pos, ix, p, 3);
                    std::memcpy(v == 0 ? a : v == 1 ? b : c, p, sizeof p);
                }
                const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
                fn[0] = u[1] * w[2] - u[2] * w[1], fn[1] = u[2] * w[0] - u[0] * w[2], fn[2] = u[0] * w[1] - u[1] * w[0];
            }
            for (int v = 0; v < 3; ++v) {
                const cgltf_size ix = pr.indices ? cgltf_accessor_read_index(pr.indices, i + v) : i + v;
                float p[3] = {}, q[2] = {};
                cgltf_accessor_read_float(pos, ix, p, 3);
                for (int r = 0; r < 3; ++r) t.p[v][r] = m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r];
                if (uv) cgltf_accessor_read_float(uv, ix, q, 2);
                float nn[3] = {fn[0], fn[1], fn[2]};
                if (nrm) cgltf_accessor_read_float(nrm, ix, nn, 3);
                float o[3], l = 0;
                for (int r = 0; r < 3; ++r) o[r] = nm[r * 3] * nn[0] + nm[r * 3 + 1] * nn[1] + nm[r * 3 + 2] * nn[2], l += o[r] * o[r];
                l = l > 0 ? 1.0f / std::sqrt(l) : 0.0f;
                for (int r = 0; r < 3; ++r) t.n[v][r] = o[r] * l;
                const uint32_t c = pal ? pal->at(q[0], q[1]) : 0xffffffffu;
                t.col[v] = k == 1 ? c : scaleRgb(c, fac);
            }
            out.push_back(t);
            kind.push_back(k);
        }
    }
}

}  // namespace

std::vector<std::string> carModelNames() {
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(std::string(RG_ASSET_DIR) + "/cars", ec))
        if (e.path().extension() == ".glb") out.push_back(e.path().stem().string());
    std::sort(out.begin(), out.end());
    return out;
}

bool loadCarModel(const std::string& name, CarModel& out) {
    const std::string path = std::string(RG_ASSET_DIR) + "/cars/" + name + ".glb";
    cgltf_options opt{};
    cgltf_data* data = nullptr;
    if (cgltf_parse_file(&opt, path.c_str(), &data) != cgltf_result_success || cgltf_load_buffers(&opt, data, path.c_str()) != cgltf_result_success) {
        std::fprintf(stderr, "car %s: can't read %s\n", name.c_str(), path.c_str());
        if (data) cgltf_free(data);
        return false;
    }
    std::unique_ptr<cgltf_data, void (*)(cgltf_data*)> hold(data, cgltf_free);
    // The body: the node with a mesh and meshes under it (its wheels).
    const cgltf_node* body = nullptr;
    for (cgltf_size i = 0; i < data->nodes_count && !body; ++i) {
        const cgltf_node& n = data->nodes[i];
        int wheels = 0;
        for (cgltf_size c = 0; c < n.children_count; ++c) wheels += n.children[c]->mesh != nullptr;
        if (n.mesh && wheels == 4) body = &n;
    }
    if (!body) {
        std::fprintf(stderr, "car %s: no body node with four wheel nodes under it\n", name.c_str());
        return false;
    }
    std::map<const cgltf_image*, Palette> cache;
    float bm[16];
    cgltf_node_transform_world(body, bm);
    std::vector<Tri> bodyTris;
    std::vector<uint8_t> bodyKind;
    meshTris(*body->mesh, bm, cache, bodyTris, bodyKind);
    struct Wheel { float c[3]; std::vector<Tri> tris; std::vector<uint8_t> kind; float r = 0, hw = 0; };
    std::vector<Wheel> wheels;
    for (cgltf_size c = 0; c < body->children_count; ++c) {
        const cgltf_node* wn = body->children[c];
        if (!wn->mesh) continue;
        Wheel w;
        float wm[16];
        cgltf_node_transform_world(wn, wm);
        for (int r = 0; r < 3; ++r) w.c[r] = wm[12 + r];
        meshTris(*wn->mesh, wm, cache, w.tris, w.kind);
        for (Tri& t : w.tris)
            for (auto& p : t.p) {
                for (int r = 0; r < 3; ++r) p[r] -= w.c[r];
                w.r = std::max(w.r, std::hypot(p[1], p[2])), w.hw = std::max(w.hw, std::abs(p[0]));
            }
        wheels.push_back(std::move(w));
    }
    // The car's frame: the ground under the wheels, the middle of the body's length and width.
    float lo[3] = {1e9f, 1e9f, 1e9f}, hi[3] = {-1e9f, -1e9f, -1e9f};
    for (const Tri& t : bodyTris)
        for (const auto& p : t.p)
            for (int r = 0; r < 3; ++r) lo[r] = std::min(lo[r], p[r]), hi[r] = std::max(hi[r], p[r]);
    double ground = 0, rad = 0;
    for (const Wheel& w : wheels) ground += w.c[1] - w.r, rad += w.r;
    ground /= 4, rad /= 4;
    const double o[3] = {0.5 * (lo[0] + hi[0]), ground, 0.5 * (lo[2] + hi[2])};
    const double s = realLength(name) / std::max(1e-3f, hi[2] - lo[2]);
    auto put = [&](const float p[3], bool wheel) {
        if (wheel) return std::array<float, 3>{(float)(p[0] * s), (float)(p[1] * s), (float)(p[2] * s)};
        return std::array<float, 3>{(float)((p[0] - o[0]) * s), (float)((p[1] - o[1]) * s), (float)((p[2] - o[2]) * s)};
    };
    // The wheels in the physics' order: front left (+x), front right, rear left, rear right.
    std::sort(wheels.begin(), wheels.end(), [&](const Wheel& a, const Wheel& b) {
        const bool fa = a.c[2] > o[2], fb = b.c[2] > o[2];
        if (fa != fb) return fa;
        return a.c[0] > b.c[0];
    });
    out = CarModel{};
    out.name = name;
    auto emit = [&](const std::vector<Tri>& tris, const std::vector<uint8_t>& kind, bool wheel, float part) {
        for (size_t i = 0; i < tris.size(); ++i)
            for (int v = 0; v < 3; ++v) {
                const auto p = put(tris[i].p[v], wheel);
                const uint32_t c = (tris[i].col[v] & 0x00ffffffu) | (kind[i] == 1 ? 0u : 0xff000000u);
                const float* nn = tris[i].n[v];
                // (the part, its material packed over it: carmodel.vert)
                const int kd = kind[i] == 1 ? 3 : kind[i] == 2 ? 2 : tris[i].metal > 0.05f ? 1 : 0;
                const int rq = (int)std::lround(std::clamp(tris[i].rough, 0.0f, 1.0f) * 31), mq = (int)std::lround(std::clamp(tris[i].metal, 0.0f, 1.0f) * 31);
                out.verts.push_back({p[0], p[1], p[2], c, part + 8.0f * kd + 32.0f * rq + 1024.0f * mq, nn[0], nn[1], nn[2]});
            }
    };
    emit(bodyTris, bodyKind, false, 0);
    for (int i = 0; i < 4; ++i) emit(wheels[i].tris, wheels[i].kind, true, (float)(1 + i));

    // The build, from the model.
    CarSpec& S = out.spec;
    const float L = (float)((hi[2] - lo[2]) * s);
    float glo[3] = {1e9f, 1e9f, 1e9f}, ghi[3] = {-1e9f, -1e9f, -1e9f}, ylo = 1e9f;
    bool glass = false;
    std::set<std::tuple<int, int, int>> seen;
    for (size_t i = 0; i < bodyTris.size(); ++i)
        for (const auto& p0 : bodyTris[i].p) {
            const auto p = put(p0, false);
            ylo = std::min(ylo, p[1]);
            if (bodyKind[i] == 2) {
                glass = true;
                for (int r = 0; r < 3; ++r) glo[r] = std::min(glo[r], p[r]), ghi[r] = std::max(ghi[r], p[r]);
            }
            if (seen.insert({(int)std::lround(p[0] * 50), (int)std::lround(p[1] * 50), (int)std::lround(p[2] * 50)}).second)
                S.hull.insert(S.hull.end(), {p[0], p[1], p[2]});
        }
    {  // the headlights: the front lights (ahead of the front axle), each side's middle, 5 cm ahead of its front
        double sum[2][3] = {}, front[2] = {-1e9, -1e9};
        int cnt[2] = {};
        const auto fa = put(wheels[0].c, false);
        for (size_t i = 0; i < bodyTris.size(); ++i) {
            if (bodyKind[i] != 1) continue;
            for (const auto& p0 : bodyTris[i].p) {
                const auto p = put(p0, false);
                if (p[2] < fa[2]) continue;
                const int k = p[0] > 0 ? 0 : 1;
                for (int r = 0; r < 3; ++r) sum[k][r] += p[r];
                ++cnt[k], front[k] = std::max(front[k], (double)p[2]);
            }
        }
        for (int k = 0; k < 2; ++k)
            if (cnt[k]) out.lamps[k][0] = (float)(sum[k][0] / cnt[k]), out.lamps[k][1] = (float)(sum[k][1] / cnt[k]), out.lamps[k][2] = (float)front[k] + 0.05f;
            else out.lamps[k][0] = (k ? -0.6f : 0.6f) * (float)(0.5 * (hi[0] - lo[0]) * s) / 0.9f, out.lamps[k][1] = 0.65f, out.lamps[k][2] = (float)(0.5 * L);
    }
    for (int i = 0; i < 4; ++i) {
        const auto w = put(wheels[i].c, false);
        for (int r = 0; r < 3; ++r) out.wheelAt[i][r] = w[r];
    }
    S.halfL = 0.5f * L;
    S.halfW = (float)(0.5 * (hi[0] - lo[0]) * s);
    S.sill = std::max(0.05f, ylo);
    S.roof = (float)((hi[1] - o[1]) * s);
    S.belt = glass ? std::max(S.sill + 0.2f, glo[1]) : S.sill + 0.55f * (S.roof - S.sill);
    S.cabinFront = glass ? ghi[2] : 0.2f * L, S.cabinRear = glass ? glo[2] : -0.3f * L;
    S.cabinHalfW = glass ? std::min(S.halfW - 0.05f, 0.5f * (ghi[0] - glo[0])) : S.halfW - 0.12f;
    const auto fl = put(wheels[0].c, false), fr = put(wheels[1].c, false), rl = put(wheels[2].c, false), rr = put(wheels[3].c, false);
    S.frontAxle = 0.5f * (fl[2] + fr[2]), S.rearAxle = 0.5f * (rl[2] + rr[2]);
    S.trackFront = 0.5f * (fl[0] - fr[0]), S.trackRear = 0.5f * (rl[0] - rr[0]);
    S.wheelR = (float)(rad * s);
    S.wheelW = 0;
    for (const Wheel& w : wheels) S.wheelW = std::max(S.wheelW, (float)(2 * w.hw * s));
    S.wheelW = std::min(S.wheelW, 0.4f);
    // Centre of mass: low (27% of the way up), a little ahead of the axles' middle; mass by size.
    S.comY = S.sill + 0.27f * (S.roof - S.sill);
    S.comZ = 0.5f * (S.frontAxle + S.rearAxle) + 0.08f * (S.frontAxle - S.rearAxle);
    const double size = (L * 2 * S.halfW) / (4.65 * 1.82) * std::sqrt(std::max(0.5f, S.roof) / 1.45);
    S.mass = (float)std::clamp(1400.0 * size, 1000.0, 2800.0);
    std::printf("car %s: %.2f x %.2f x %.2f m (x%.3f), wheelbase %.2f, tracks %.2f / %.2f, wheels %.2f m (%.2f wide), sill %.2f, belt %.2f, %.0f kg, %zu triangles, %zu hull points, lamps (%.2f %.2f %.2f)\n",
                name.c_str(), L, 2 * S.halfW, S.roof, s, S.frontAxle - S.rearAxle, 2 * S.trackFront, 2 * S.trackRear, 2 * S.wheelR, S.wheelW,
                S.sill, S.belt, S.mass, out.verts.size() / 3, S.hull.size() / 3, out.lamps[0][0], out.lamps[0][1], out.lamps[0][2]);
    return true;
}

std::vector<CarVertex> trafficMesh(const CarModel& m, size_t tris, bool repaint) {
    // (the paint's mean brightness: its shades about it)
    auto lum = [](uint32_t c) { return 0.2126 * (c & 255) + 0.7152 * ((c >> 8) & 255) + 0.0722 * ((c >> 16) & 255); };
    double sum = 0;
    size_t cnt = 0;
    for (const CarVertex& v : m.verts)
        if (((int)(v.part + 0.5f) >> 3 & 3) == 1) sum += lum(v.rgba), ++cnt;
    const double mean = cnt ? std::max(sum / cnt, 1.0) : 1.0;
    std::vector<CarVertex> out;
    out.reserve(m.verts.size());
    for (const CarVertex& v : m.verts) {
        const int pk = (int)(v.part + 0.5f), part = pk & 7;
        float p[3] = {v.x, v.y, v.z};
        if (part >= 1 && part <= 4)
            for (int r = 0; r < 3; ++r) p[r] += m.wheelAt[part - 1][r];
        CarVertex o = v;
        o.x = p[2], o.y = p[0], o.z = p[1], o.nx = v.nz, o.ny = v.nx, o.nz = v.ny;  // (its x left, y up, z forward: to x forward, y left, z up)
        int q = pk & ~7;
        if (!tris && part >= 1 && part <= 4) q |= part;  // (the near version's wheels: turned and steered by trafficmodel.vert)
        if (repaint && (pk >> 3 & 3) == 1) {
            const uint32_t g = (uint32_t)std::lround(std::clamp(0.5 * lum(v.rgba) / mean, 0.0, 1.0) * 255.0);
            o.rgba = (v.rgba & 0xff000000u) | g | g << 8 | g << 16, q += 32768;
        }
        o.part = (float)q;
        out.push_back(o);
    }
    if (!tris || tris * 3 >= out.size()) return out;
    // Simplified: welded (the same in every way), then clustered.
    std::vector<unsigned> remap(out.size());
    const size_t nv = meshopt_generateVertexRemap(remap.data(), nullptr, out.size(), out.data(), out.size(), sizeof(CarVertex));
    std::vector<CarVertex> verts(nv);
    meshopt_remapVertexBuffer(verts.data(), out.data(), out.size(), sizeof(CarVertex), remap.data());
    std::vector<unsigned> idx(remap.begin(), remap.end()), dst(idx.size());
    float err = 0;
    // Clustered (its vertices merged on a grid; a collapse keeping seams
    // stalls by half): to `tris`, its error at most 8% of the model's size
    // (~5 m), though about 3% (13 cm) is what it comes to.
    const size_t n = meshopt_simplifySloppy(dst.data(), idx.data(), idx.size(), &verts[0].x, nv, sizeof(CarVertex), tris * 3, 0.08f, &err);
    // Each triangle flat (its own normal: the merged vertices' smoothed ones
    // were any of theirs), coloured as the nearest of the model's facing its
    // way (the merged colours were any of theirs too: a window's on a door).
    struct Face { float c[3], n[3]; const CarVertex* v; };
    auto face = [](const CarVertex& a, const CarVertex& b, const CarVertex& c) {
        Face f{{(a.x + b.x + c.x) / 3, (a.y + b.y + c.y) / 3, (a.z + b.z + c.z) / 3}, {}, &a};
        const float u[3] = {b.x - a.x, b.y - a.y, b.z - a.z}, w[3] = {c.x - a.x, c.y - a.y, c.z - a.z};
        f.n[0] = u[1] * w[2] - u[2] * w[1], f.n[1] = u[2] * w[0] - u[0] * w[2], f.n[2] = u[0] * w[1] - u[1] * w[0];
        const float l = std::sqrt(f.n[0] * f.n[0] + f.n[1] * f.n[1] + f.n[2] * f.n[2]);
        for (float& x : f.n) x = l > 0 ? x / l : 0;
        return f;
    };
    std::vector<Face> orig;
    orig.reserve(out.size() / 3);
    for (size_t i = 0; i + 2 < out.size(); i += 3) orig.push_back(face(out[i], out[i + 1], out[i + 2]));
    std::vector<CarVertex> lo;
    lo.reserve(n);
    for (size_t i = 0; i + 2 < n; i += 3) {
        const Face f = face(verts[dst[i]], verts[dst[i + 1]], verts[dst[i + 2]]);
        const Face* best = &orig[0];
        float bd = 1e30f;
        for (const Face& o : orig) {
            const float d = std::hypot(f.c[0] - o.c[0], f.c[1] - o.c[1], f.c[2] - o.c[2]) + 0.4f * (1.0f - (f.n[0] * o.n[0] + f.n[1] * o.n[1] + f.n[2] * o.n[2]));
            if (d < bd) bd = d, best = &o;
        }
        for (int k = 0; k < 3; ++k) {
            CarVertex v = verts[dst[i + k]];
            v.rgba = best->v->rgba, v.part = best->v->part, v.nx = f.n[0], v.ny = f.n[1], v.nz = f.n[2];
            lo.push_back(v);
        }
    }
    return lo;
}

}  // namespace rg
