#include "trees.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include "images.hpp"
#include "imgui.h"
#include "noise.hpp"
#include "shadows.hpp"
#include "sky.hpp"
#include "router.hpp"

#ifndef RG_ASSET_DIR
#define RG_ASSET_DIR "assets"
#endif

namespace rg {
namespace fs = std::filesystem;
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr uint32_t kMeshCap = 4096;     // model instances per variant
constexpr uint32_t kSlice8Cap = 65536;  // four planes
constexpr uint32_t kSlice4Cap = 262144; // two planes
constexpr uint32_t kBillCap = 524288;   // billboards
constexpr uint32_t kArgs = 132;         // words of indirect draws: models (5 each, from 0), four planes (40), two (44), billboards (48), solid models (5 each, from 52), near models (5 each, from 92)
constexpr uint32_t kSolidArgs = 52;
constexpr uint32_t solidBase() { return kMaxTreeVariants * kMeshCap + kSlice8Cap + kSlice4Cap + kBillCap; }  // the solid models' instances
constexpr uint32_t kNearArgs = 92;
constexpr uint32_t kNearCap = 2048;  // near model instances per variant (setNearList: the headlights' maps)
constexpr uint32_t nearBase() { return solidBase() + kMaxTreeVariants * kMeshCap; }
constexpr uint32_t kSlots = 4096;       // cells with trees kept on the GPU (~2.9k within 3 km and its spread)
constexpr uint32_t kMaxCells = 4096;    // drawn per frame
// The directions a slice picture faces, by angle (45 degrees apart).
const char* const kDirs[8] = {"pos_x", "pos_x_pos_y", "pos_y", "neg_x_pos_y", "neg_x", "neg_x_neg_y", "neg_y", "pos_x_neg_y"};
constexpr uint32_t kSliceW = 512, kSliceH = 1024;  // slice pictures in the array (resampled)
constexpr uint32_t kLeafW = 768, kLeafH = 1024;    // leaf textures
constexpr uint32_t kBarkW = 512;                    // bark textures (square)

double smooth(double a, double b, double x) {
    const double t = std::clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3 - 2 * t);
}

bool boxIn(const double planes[5][4], double x0, double y0, double z0, double x1, double y1, double z1) {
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

// A cut-out map (colour or object-space normals, alpha the cover) into a
// layer of an RGBA8 array with every mip level: resampled (bilinear,
// clamped), the colour carried out into the see-through texels (no dark
// fringe as levels average them in), each level averaged weighted by alpha,
// its alpha scaled so as much of it stays opaque as at the top level (thin
// leaves don't fade away in the distance).
void uploadCutout(Gpu& gpu, SDL_GPUTexture* tex, uint32_t w, uint32_t h, uint32_t layer, const Image& img, bool normal,
                  const Image* alphaFrom = nullptr) {
    std::vector<float> m((size_t)w * h * 4);
    auto src = [&](const Image& im, int x, int y, int c) {
        x = std::clamp(x, 0, im.w - 1), y = std::clamp(y, 0, im.h - 1);
        if (c == 3 && im.channels < 4) return 1.0f;
        if (im.channels < 3 && c < 3) return im.px[((size_t)y * im.w + x) * im.channels];
        return im.px[((size_t)y * im.w + x) * im.channels + std::min(c, im.channels - 1)];
    };
    auto sample = [&](const Image& im, uint32_t x, uint32_t y, int c) {
        const double sx = (x + 0.5) * im.w / w - 0.5, sy = (y + 0.5) * im.h / h - 0.5;
        const int ix = (int)std::floor(sx), iy = (int)std::floor(sy);
        const float fx = (float)(sx - ix), fy = (float)(sy - iy);
        return (src(im, ix, iy, c) * (1 - fx) + src(im, ix + 1, iy, c) * fx) * (1 - fy) +
               (src(im, ix, iy + 1, c) * (1 - fx) + src(im, ix + 1, iy + 1, c) * fx) * fy;
    };
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            for (int c = 0; c < 4; ++c)
                m[((size_t)y * w + x) * 4 + c] = c == 3 && alphaFrom ? sample(*alphaFrom, x, y, 3) : sample(img, x, y, c);
    // Colour out into the clear texels, a ring at a time.
    {
        std::vector<uint8_t> have((size_t)w * h);
        for (size_t i = 0; i < have.size(); ++i) have[i] = m[i * 4 + 3] > 0.02f;
        for (int pass = 0; pass < 24; ++pass) {
            std::vector<uint8_t> next = have;
            bool any = false;
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x) {
                    const size_t i = (size_t)y * w + x;
                    if (have[i]) continue;
                    float s[3] = {0, 0, 0};
                    int n = 0;
                    const int nb[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
                    for (auto& d : nb) {
                        const int xx = (int)x + d[0], yy = (int)y + d[1];
                        if (xx < 0 || yy < 0 || xx >= (int)w || yy >= (int)h) continue;
                        const size_t j = (size_t)yy * w + xx;
                        if (!have[j]) continue;
                        for (int c = 0; c < 3; ++c) s[c] += m[j * 4 + c];
                        ++n;
                    }
                    if (!n) continue;
                    for (int c = 0; c < 3; ++c) m[i * 4 + c] = s[c] / n;
                    next[i] = 1;
                    any = true;
                }
            have.swap(next);
            if (!any) break;
        }
        // Past that, the mean colour (far trees may draw their leaf cards whole, clear parts and all).
        double mean[3] = {0, 0, 0}, wsum = 0;
        for (size_t i = 0; i < have.size(); ++i)
            if (m[i * 4 + 3] > 0.5f) {
                for (int c = 0; c < 3; ++c) mean[c] += m[i * 4 + c];
                ++wsum;
            }
        if (wsum > 0)
            for (size_t i = 0; i < have.size(); ++i)
                if (!have[i])
                    for (int c = 0; c < 3; ++c) m[i * 4 + c] = (float)(mean[c] / wsum);
    }
    auto renormal = [](float* p) {
        float v[3] = {p[0] * 2 - 1, p[1] * 2 - 1, p[2] * 2 - 1};
        const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (int k = 0; k < 3; ++k) p[k] = l > 1e-6f ? (v[k] / l) * 0.5f + 0.5f : 0.5f;
    };
    auto coverage = [](const std::vector<float>& a, float k) {
        size_t n = 0;
        for (size_t i = 3; i < a.size(); i += 4) n += a[i] * k > 0.5f;
        return (double)n / (a.size() / 4);
    };
    const double cover0 = coverage(m, 1.0f);
    std::vector<uint8_t> bytes;
    for (uint32_t level = 0;; ++level) {
        bytes.resize(m.size());
        for (size_t i = 0; i < m.size(); ++i) bytes[i] = (uint8_t)std::lround(std::clamp(m[i], 0.0f, 1.0f) * 255.0f);
        gpu.uploadTexture(tex, bytes.data(), w, h, 4, layer, 0, 0, level);
        if (w == 1 && h == 1) break;
        const uint32_t nw = std::max(1u, w / 2), nh = std::max(1u, h / 2);
        std::vector<float> d((size_t)nw * nh * 4);
        for (uint32_t y = 0; y < nh; ++y)
            for (uint32_t x = 0; x < nw; ++x) {
                float s[3] = {0, 0, 0}, plain[3] = {0, 0, 0}, a = 0;
                for (int k = 0; k < 4; ++k) {
                    const float* q = &m[((size_t)std::min(h - 1, 2 * y + (k >> 1)) * w + std::min(w - 1, 2 * x + (k & 1))) * 4];
                    for (int c = 0; c < 3; ++c) s[c] += q[c] * q[3], plain[c] += q[c];
                    a += q[3];
                }
                float* o = &d[((size_t)y * nw + x) * 4];
                for (int c = 0; c < 3; ++c) o[c] = a > 1e-4f ? s[c] / a : plain[c] / 4;
                o[3] = a / 4;
            }
        if (normal)
            for (size_t i = 0; i < d.size(); i += 4) renormal(&d[i]);
        if (cover0 > 0) {  // keep the opaque share
            float lo = 0.5f, hi = 8.0f;
            for (int it = 0; it < 16; ++it) {
                const float mid = 0.5f * (lo + hi);
                (coverage(d, mid) < cover0 ? lo : hi) = mid;
            }
            for (size_t i = 3; i < d.size(); i += 4) d[i] = std::min(1.0f, d[i] * hi);
        }
        m.swap(d);
        w = nw, h = nh;
    }
}

// Vertex: position (z up), normal, uv, part (0 bark, 1 leaves), height up the tree (0..1).
struct TreeVertex { float pos[3], n[3], uv[2], part, t; };

// Leaves: a material with a cut-out (map_d) or named for leaves; anything else is bark, its own textures or not.
struct Material { bool textured = false, cutout = false; std::string map, bump; };

std::map<std::string, Material> loadMtl(const fs::path& path) {
    std::map<std::string, Material> out;
    std::ifstream in(path);
    std::string line, cur;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "newmtl") {
            ls >> cur;
            out[cur] = {};
            std::string lc = cur;
            for (char& ch : lc) ch = (char)std::tolower((unsigned char)ch);
            out[cur].cutout = lc.find("leaf") != std::string::npos || lc.find("leaves") != std::string::npos;
        } else if (tag == "map_d" && !cur.empty()) {
            out[cur].cutout = true;
        } else if ((tag == "map_Kd" || tag == "map_Bump" || tag == "bump" || tag == "norm") && !cur.empty()) {
            std::string rest;
            std::getline(ls, rest);
            // (options such as -bm 1 before the file name: the name is what's after them)
            rest.erase(0, rest.find_first_not_of(" \t"));
            while (!rest.empty() && rest[0] == '-') {
                std::istringstream rs(rest);
                std::string opt, val;
                rs >> opt >> val;
                std::getline(rs, rest);
                rest.erase(0, rest.find_first_not_of(" \t"));
            }
            while (!rest.empty() && std::isspace((unsigned char)rest.back())) rest.pop_back();
            if (tag == "map_Kd") out[cur].textured = true, out[cur].map = rest;
            else out[cur].bump = rest;
        }
    }
    return out;
}

// A texture the material names: as written, else by its file name beside
// the model or in the given folder.
std::string findMap(const std::string& map, const fs::path& dir, const fs::path& imgs) {
    if (map.empty()) return {};
    const fs::path p(map);
    std::error_code ec;
    for (const fs::path& c : {p, dir / p.filename(), imgs / p.filename()})
        if (fs::exists(c, ec)) return c.string();
    return {};
}

bool readObj(const fs::path& path, std::vector<TreeVertex>& verts, std::vector<uint32_t>& idx, std::string& leafMap, std::string& barkMap,
             std::string& barkNrm, std::string& leafNrm) {
    std::ifstream in(path);
    if (!in) return false;
    std::map<std::string, Material> mtl;
    std::vector<std::array<float, 3>> P, N;
    std::vector<std::array<float, 2>> UV;
    std::map<std::array<int, 4>, uint32_t> seen;
    int part = 0;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "mtllib") {
            std::string name;
            std::getline(ls, name);
            name.erase(0, name.find_first_not_of(" \t"));
            mtl = loadMtl(path.parent_path() / name);
        } else if (tag == "usemtl") {
            std::string name;
            ls >> name;
            auto it = mtl.find(name);
            part = it != mtl.end() && it->second.textured && it->second.cutout ? 1 : 0;
            if (part == 1 && leafMap.empty()) leafMap = it->second.map, leafNrm = it->second.bump;
            if (part == 0 && it != mtl.end() && barkMap.empty() && it->second.textured) barkMap = it->second.map, barkNrm = it->second.bump;
        } else if (tag == "v" || tag == "vn") {
            float x, y, z;
            ls >> x >> y >> z;
            (tag == "v" ? P : N).push_back({x, -z, y});  // (Blender's y-up export back to z up)
        } else if (tag == "vt") {
            float u, v;
            ls >> u >> v;
            UV.push_back({u, 1.0f - v});
        } else if (tag == "f") {
            std::vector<uint32_t> poly;
            std::string tok;
            while (ls >> tok) {
                int vi = 0, ti = 0, ni = 0;
                const size_t a = tok.find('/');
                vi = std::stoi(tok.substr(0, a));
                if (a != std::string::npos) {
                    const size_t b = tok.find('/', a + 1);
                    if (b > a + 1) ti = std::stoi(tok.substr(a + 1, b - a - 1));
                    if (b != std::string::npos && b + 1 < tok.size()) ni = std::stoi(tok.substr(b + 1));
                }
                vi = vi < 0 ? (int)P.size() + vi : vi - 1;
                ti = ti < 0 ? (int)UV.size() + ti : ti - 1;
                ni = ni < 0 ? (int)N.size() + ni : ni - 1;
                if (vi < 0 || vi >= (int)P.size()) return false;
                auto it = seen.find({vi, ti, ni, part});
                if (it == seen.end()) {
                    TreeVertex v{};
                    v.part = (float)part;
                    for (int k = 0; k < 3; ++k) v.pos[k] = P[vi][k], v.n[k] = ni >= 0 && ni < (int)N.size() ? N[ni][k] : (k == 2 ? 1.0f : 0.0f);
                    if (ti >= 0 && ti < (int)UV.size()) v.uv[0] = UV[ti][0], v.uv[1] = UV[ti][1];
                    it = seen.emplace(std::array<int, 4>{vi, ti, ni, part}, (uint32_t)verts.size()).first;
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

// ---------------------------------------------------------------- assets

bool Trees::loadVariant(const std::string& objPath, const std::string& imgDir, int type, std::vector<float>& allVerts,
                        std::vector<uint32_t>& allIdx, int index) {
    std::vector<TreeVertex> v;
    std::vector<uint32_t> ix;
    std::string leafMap, barkMap, barkNrmMap, leafNrmMap;
    if (!readObj(objPath, v, ix, leafMap, barkMap, barkNrmMap, leafNrmMap)) {
        std::fprintf(stderr, "trees: can't read %s\n", objPath.c_str());
        return false;
    }
    Image alb[8], nrm[8];
    for (int d = 0; d < 8; ++d) {
        const std::string a = imgDir + "/albedo_" + kDirs[d] + ".png", n = imgDir + "/normal_" + kDirs[d] + ".png";
        if (!loadImage(a, alb[d]) || !loadImage(n, nrm[d]) || alb[d].channels < 4) {
            std::fprintf(stderr, "trees: %s: missing or no alpha: %s / %s\n", objPath.c_str(), a.c_str(), n.c_str());
            return false;
        }
    }
    Variant var;
    var.name = fs::path(objPath).stem().string();
    var.type = type;
    float lo[3] = {1e9f, 1e9f, 1e9f}, hi[3] = {-1e9f, -1e9f, -1e9f};
    double leafC[3] = {0, 0, 0};
    int leafN = 0;
    for (const TreeVertex& q : v) {
        for (int k = 0; k < 3; ++k) lo[k] = std::min(lo[k], q.pos[k]), hi[k] = std::max(hi[k], q.pos[k]);
        if (q.part > 0.5f) {
            for (int k = 0; k < 3; ++k) leafC[k] += q.pos[k];
            ++leafN;
        }
    }
    var.height = hi[2];
    var.radius = 0;
    for (const TreeVertex& q : v) var.radius = std::max(var.radius, std::hypot(q.pos[0], q.pos[1]));
    for (int k = 0; k < 3; ++k) var.crown[k] = leafN ? (float)(leafC[k] / leafN) : 0.5f * (lo[k] + hi[k]);

    // How the pictures frame the tree. Vertically: from the opaque rows'
    // extent against the model's (its base and top), the same in every
    // picture; across: where the trunk's axis falls, from the opaque
    // columns' extent against the model's seen from that side (the side's
    // right: (-dy, dx) for a picture facing (dx, dy)).
    double S = 0, zc = 0, cu = 0;
    int fits = 0;
    double errSame = 0, errMirror = 0, wSum = 0;
    for (int d = 0; d < 8; ++d) {
        const Image& im = alb[d];
        int u0 = im.w, u1 = -1, v0 = im.h, v1 = -1;
        for (int y = 0; y < im.h; ++y)
            for (int x = 0; x < im.w; ++x)
                if (im.px[((size_t)y * im.w + x) * 4 + 3] > 0.5f) u0 = std::min(u0, x), u1 = std::max(u1, x), v0 = std::min(v0, y), v1 = std::max(v1, y);
        if (u1 < 0) continue;
        const double s = (hi[2] - lo[2]) / ((double)(v1 + 1 - v0) / im.h);
        S += s;
        zc += hi[2] - (0.5 - (double)v0 / im.h) * s;
        const double a = d * kPi / 4, dx = std::cos(a), dy = std::sin(a);
        double rmin = 1e9, rmax = -1e9;
        for (const TreeVertex& q : v) {
            const double r = -dy * q.pos[0] + dx * q.pos[1];
            rmin = std::min(rmin, r), rmax = std::max(rmax, r);
        }
        const double W = s * im.w / im.h;
        const double ua = (double)u0 / im.w, ub = (double)(u1 + 1) / im.w;
        // trunk across: as the left edge has it and as the right edge has it (their spread: how well it fits)
        const double c1 = ua - rmin / W, c2 = ub - rmax / W;
        const double m1 = ua + rmax / W, m2 = ub + rmin / W;  // (if the picture were mirrored)
        errSame += std::abs(c1 - c2), errMirror += std::abs(m1 - m2), wSum += 1;
        cu += 0.5 * (c1 + c2);
        ++fits;
    }
    if (!fits) return false;
    S /= fits, zc /= fits, cu /= fits;
    const fs::path over = fs::path(imgDir) / "slices.txt";
    bool overridden = false;
    if (std::ifstream sf(over); sf) {
        std::string w1, w2;
        double s2 = 0, c2 = 0, z2 = 0;
        if (sf >> w1 >> s2 >> w2 >> c2 >> z2 && w1 == "ortho" && w2 == "centre") S = s2, cu = c2, zc = z2, overridden = true;
    }
    var.frame[0] = (float)(S * alb[0].w / alb[0].h), var.frame[1] = (float)S, var.frame[2] = (float)cu, var.frame[3] = (float)zc;
    // Which way round: the bark (opaque, all inside the outline) projected
    // into each picture, as framed and mirrored: the share landing on it.
    double onSame = 0, onMirror = 0, tried = 0;
    for (int d = 0; d < 8; ++d) {
        const Image& im = alb[d];
        const double a = d * kPi / 4, dx = std::cos(a), dy = std::sin(a), W = S * im.w / im.h;
        for (size_t i = 0; i < v.size(); i += 7) {
            const TreeVertex& q = v[i];
            if (q.part > 0.5f) continue;
            const double r = -dy * q.pos[0] + dx * q.pos[1];
            const int y = (int)((0.5 - (q.pos[2] - zc) / S) * im.h);
            const int x1 = (int)((cu + r / W) * im.w), x2 = (int)((cu - r / W) * im.w);
            if (y < 0 || y >= im.h) continue;
            auto on = [&](int x) { return x >= 0 && x < im.w && im.px[((size_t)y * im.w + x) * 4 + 3] > 0.3f; };
            onSame += on(x1), onMirror += on(x2), tried += 1;
        }
    }
    errSame = tried ? 1 - onSame / tried : 1, errMirror = tried ? 1 - onMirror / tried : 1, wSum = 1;
    std::printf("trees: %s: %zu triangles, %.1f m tall, %.1f m across; slices %.2f x %.2f m, trunk at %.3f across, centre %.2f m up%s"
                " (bark off the outline: %.1f%%, mirrored %.1f%%)\n",
                var.name.c_str(), ix.size() / 3, var.height, 2 * var.radius, var.frame[0], var.frame[1], cu, zc,
                overridden ? " (slices.txt)" : "", 100 * errSame, 100 * errMirror);
    if (errMirror < errSame) std::fprintf(stderr, "trees: %s: the slices look mirrored against the model\n", var.name.c_str());

    // Bark colour: the trunk's at the foot of the pictures.
    {
        double s[3] = {0, 0, 0}, n = 0;
        for (int d = 0; d < 8; ++d) {
            const Image& im = alb[d];
            const int yb = (int)std::lround((0.5 - (0.6 - zc) / S) * im.h);  // 0.6 m up the trunk
            const int xc = (int)std::lround(cu * im.w);
            for (int y = yb - 3; y <= yb + 3; ++y)
                for (int x = xc - 6; x <= xc + 6; ++x) {
                    if (x < 0 || y < 0 || x >= im.w || y >= im.h) continue;
                    const float* q = &im.px[((size_t)y * im.w + x) * 4];
                    if (q[3] < 0.9f) continue;
                    for (int k = 0; k < 3; ++k) s[k] += q[k];
                    ++n;
                }
        }
        if (n > 0)
            for (int k = 0; k < 3; ++k) var.bark[k] = (float)(s[k] / n);
    }

    // Textures. The slices' colour is compared with the leaf texture's
    // (opaque texels' means, green): a bake that wrote linear colour into
    // the pictures (much darker, about the texture's to the power 2.2) is
    // turned back to sRGB first.
    const std::string leaf = findMap(leafMap, fs::path(objPath).parent_path(), imgDir);
    Image li;
    const bool haveLeaf = !leaf.empty() && loadImage(leaf, li);
    if (haveLeaf) {
        auto meanG = [](const Image& im) {
            double s = 0, w = 0;
            for (size_t i = 0; i + 3 < im.px.size(); i += 4)
                if (im.px[i + 3] >= 0.5f) s += im.px[i + 1], w += 1;
            return w > 0 ? s / w : 0.0;
        };
        double slice = 0;
        for (int d = 0; d < 8; ++d) slice += meanG(alb[d]) / 8;
        const double tex = meanG(li);
        if (slice > 0 && tex > 0 && std::abs(std::log(slice / std::pow(tex, 2.2))) < std::abs(std::log(slice / tex))) {
            std::printf("trees: %s: slice colour looks linear (green %.3f against the leaves' %.3f): turned to sRGB\n", var.name.c_str(), slice, tex);
            for (int d = 0; d < 8; ++d)
                for (size_t i = 0; i + 3 < alb[d].px.size(); i += 4)
                    for (int k = 0; k < 3; ++k) alb[d].px[i + k] = (float)std::pow(std::max(0.0f, alb[d].px[i + k]), 1.0 / 2.2);
            for (float& c : var.bark) c = (float)std::pow(std::max(0.0f, c), 1.0 / 2.2);
        }
    }
    {
        double m[3] = {0, 0, 0}, w = 0;
        for (int d = 0; d < 8; ++d)
            for (size_t i = 0; i + 3 < alb[d].px.size(); i += 4)
                if (alb[d].px[i + 3] >= 0.5f) {
                    for (int k = 0; k < 3; ++k) m[k] += alb[d].px[i + k];
                    w += 1;
                }
        if (w > 0)
            for (int k = 0; k < 3; ++k) var.mean[k] = (float)(m[k] / w);
    }
    for (int d = 0; d < 8; ++d) {
        uploadCutout(*gpu_, sliceAlb_, kSliceW, kSliceH, (uint32_t)(index * 8 + d), alb[d], false);
        uploadCutout(*gpu_, sliceNrm_, kSliceW, kSliceH, (uint32_t)(index * 8 + d), nrm[d], true, &alb[d]);
    }
    // The bark's own textures, if it names them: tinted so their mean is the
    // slices' trunk colour (the model and its pictures alike from afar).
    {
        const fs::path dir = fs::path(objPath).parent_path();
        Image ba, bn;
        const std::string bp = findMap(barkMap, dir, imgDir), np = findMap(barkNrmMap, dir, imgDir);
        Image white, flat;
        white.w = white.h = 1, white.channels = 4, white.px = {1, 1, 1, 1};
        flat.w = flat.h = 1, flat.channels = 4, flat.px = {0.5f, 0.5f, 1.0f, 1.0f};
        if (!bp.empty() && loadImage(bp, ba)) {
            double m[3] = {0, 0, 0};
            const size_t np4 = ba.px.size() / ba.channels;
            for (size_t i = 0; i < np4; ++i)
                for (int k = 0; k < 3; ++k) m[k] += ba.px[i * ba.channels + std::min(k, ba.channels - 1)];
            for (int k = 0; k < 3; ++k) var.barkTint[k] = (float)(var.bark[k] / std::max(1e-3, m[k] / std::max<size_t>(1, np4)));
            uploadCutout(*gpu_, barkAlb_, kBarkW, kBarkW, (uint32_t)index, ba, false);
        } else {
            if (!barkMap.empty()) std::fprintf(stderr, "trees: %s: bark texture '%s' not found\n", var.name.c_str(), barkMap.c_str());
            for (int k = 0; k < 3; ++k) var.barkTint[k] = var.bark[k];
            uploadCutout(*gpu_, barkAlb_, kBarkW, kBarkW, (uint32_t)index, white, false);
        }
        const bool haveN = !np.empty() && loadImage(np, bn);
        if (!haveN && !barkNrmMap.empty()) std::fprintf(stderr, "trees: %s: bark normal map '%s' not found\n", var.name.c_str(), barkNrmMap.c_str());
        uploadCutout(*gpu_, barkNrm_, kBarkW, kBarkW, (uint32_t)index, haveN ? bn : flat, true);
    }
    {  // the leaves' normal map (tangent space; flat: none)
        Image ln, flat;
        flat.w = flat.h = 1, flat.channels = 4, flat.px = {0.5f, 0.5f, 1.0f, 1.0f};
        const std::string np = findMap(leafNrmMap, fs::path(objPath).parent_path(), imgDir);
        const bool haveN = !np.empty() && loadImage(np, ln);
        if (!haveN && !leafNrmMap.empty()) std::fprintf(stderr, "trees: %s: leaf normal map '%s' not found\n", var.name.c_str(), leafNrmMap.c_str());
        uploadCutout(*gpu_, leafNrm_, kLeafW, kLeafH, (uint32_t)index, haveN ? ln : flat, true, haveN && haveLeaf ? &li : nullptr);
    }
    if (haveLeaf) {
        uploadCutout(*gpu_, leafTex_, kLeafW, kLeafH, (uint32_t)index, li, false);
    } else {
        std::fprintf(stderr, "trees: %s: leaf texture '%s' not found (looked beside the model too)\n", var.name.c_str(), leafMap.c_str());
        Image one;
        one.w = one.h = 1, one.channels = 4, one.px = {0.3f, 0.45f, 0.2f, 1.0f};
        uploadCutout(*gpu_, leafTex_, kLeafW, kLeafH, (uint32_t)index, one, false);
    }

    // Geometry.
    var.baseVertex = (int32_t)(allVerts.size() / 10);
    var.firstIndex = (uint32_t)allIdx.size();
    var.indices = (uint32_t)ix.size();
    for (TreeVertex q : v) {
        q.t = std::clamp(q.pos[2] / std::max(0.01f, var.height), 0.0f, 1.0f);
        const float* f = &q.pos[0];
        allVerts.insert(allVerts.end(), f, f + 10);
    }
    allIdx.insert(allIdx.end(), ix.begin(), ix.end());
    vars_.push_back(var);
    return true;
}

bool Trees::loadAssets() {
    const fs::path root = fs::path(RG_ASSET_DIR) / "trees";
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        std::fprintf(stderr, "trees: no %s\n", root.string().c_str());
        return false;
    }
    // Types: the folders under trees/, by name; variants: the models in each.
    std::vector<fs::path> typeDirs;
    for (const auto& e : fs::directory_iterator(root, ec))
        if (e.is_directory()) typeDirs.push_back(e.path());
    std::sort(typeDirs.begin(), typeDirs.end());
    struct Found { std::string obj, imgs; int type; };
    std::vector<Found> found;
    std::vector<std::string> typeNames;
    for (const fs::path& td : typeDirs) {
        std::vector<fs::path> objs;
        for (const auto& e : fs::recursive_directory_iterator(td, ec))
            if (e.is_regular_file() && e.path().extension() == ".obj") objs.push_back(e.path());
        std::sort(objs.begin(), objs.end());
        bool any = false;
        for (const fs::path& o : objs) {
            const fs::path dir = o.parent_path();
            const std::string stem = o.stem().string();
            std::string imgs;
            size_t nd = stem.size();  // (the model's trailing number: pine2.obj takes imgs2/)
            while (nd > 0 && std::isdigit((unsigned char)stem[nd - 1])) --nd;
            const std::string num = nd < stem.size() ? stem.substr(nd) : std::string("-");
            for (const fs::path& c : {dir / (stem + "_imgs"), dir / ("imgs_" + stem), dir / ("imgs" + num), dir / "imgs"})
                if (fs::is_directory(c, ec)) { imgs = c.string(); break; }
            if (imgs.empty()) {
                std::fprintf(stderr, "trees: %s: no slice pictures beside it (imgs/)\n", o.string().c_str());
                continue;
            }
            if ((int)found.size() >= kMaxTreeVariants) break;
            found.push_back({o.string(), imgs, types_});
            any = true;
        }
        if (any) ++types_, typeNames.push_back(td.filename().string());
    }
    if (found.empty()) return false;
    const uint32_t n = std::max<uint32_t>(2, (uint32_t)found.size());  // (one layer would make a plain 2D texture, not an array)
    leafTex_ = gpu_->texture(kLeafW, kLeafH, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, n, SDL_GPU_SAMPLECOUNT_1,
                             mipLevels(std::max(kLeafW, kLeafH)));
    leafNrm_ = gpu_->texture(kLeafW, kLeafH, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, n, SDL_GPU_SAMPLECOUNT_1,
                             mipLevels(std::max(kLeafW, kLeafH)));
    sliceAlb_ = gpu_->texture(kSliceW, kSliceH, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, n * 8,
                              SDL_GPU_SAMPLECOUNT_1, mipLevels(std::max(kSliceW, kSliceH)));
    sliceNrm_ = gpu_->texture(kSliceW, kSliceH, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, n * 8,
                              SDL_GPU_SAMPLECOUNT_1, mipLevels(std::max(kSliceW, kSliceH)));
    barkAlb_ = gpu_->texture(kBarkW, kBarkW, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, n, SDL_GPU_SAMPLECOUNT_1,
                             mipLevels(kBarkW));
    barkNrm_ = gpu_->texture(kBarkW, kBarkW, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, n, SDL_GPU_SAMPLECOUNT_1,
                             mipLevels(kBarkW));
    if (!leafTex_ || !leafNrm_ || !sliceAlb_ || !sliceNrm_ || !barkAlb_ || !barkNrm_) return false;
    std::vector<float> verts;
    std::vector<uint32_t> idx;
    std::vector<Found> kept;
    for (const Found& f : found)
        if (loadVariant(f.obj, f.imgs, f.type, verts, idx, (int)vars_.size())) kept.push_back(f);
    if (vars_.empty()) return false;
    // Types renumbered over the variants that loaded.
    typeVariants_.clear();
    int t = -1, lastType = -1;
    std::vector<int> origType;
    for (const Variant& v : vars_) origType.push_back(v.type);
    for (size_t i = 0; i < vars_.size(); ++i) {
        if (vars_[i].type != lastType) {
            lastType = vars_[i].type;
            typeVariants_.push_back((int)i << 8);
            ++t;
        }
        vars_[i].type = t;
        ++typeVariants_.back();
    }
    types_ = (int)typeVariants_.size();
    // Out in the open: the broadleaf types (folders named oak or birch), else all.
    allTypes_.clear(), openTypes_.clear();
    for (int k = 0; k < types_; ++k) {
        allTypes_.push_back(k);
        const int orig = origType[(size_t)(typeVariants_[k] >> 8)];
        const std::string nm = orig < (int)typeNames.size() ? typeNames[orig] : std::string();
        if (nm.find("oak") != std::string::npos || nm.find("birch") != std::string::npos) openTypes_.push_back(k);
    }
    vb_ = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, (uint32_t)(verts.size() * sizeof(float)));
    ib_ = gpu_->buffer(SDL_GPU_BUFFERUSAGE_INDEX, (uint32_t)(idx.size() * sizeof(uint32_t)));
    if (!vb_ || !ib_) return false;
    gpu_->uploadBuffer(vb_, verts.data(), (uint32_t)(verts.size() * sizeof(float)));
    gpu_->uploadBuffer(ib_, idx.data(), (uint32_t)(idx.size() * sizeof(uint32_t)));
    std::printf("trees: %zu variant(s) of %d type(s)\n", vars_.size(), types_);
    return true;
}

// ---------------------------------------------------------------- GPU

SDL_GPUGraphicsPipeline* Trees::meshPipe(bool wire, bool opaque) {
    SDL_GPUGraphicsPipeline*& slot = meshPipes_[wire + 2 * opaque];
    if (slot) return slot;
    SDL_GPUShader* v = gpu_->shader("tree_mesh.vert");
    SDL_GPUShader* f = gpu_->shader(opaque ? "tree.frag:SOLID" : "tree.frag");
    if (!v || !f) return nullptr;
    SDL_GPUVertexBufferDescription vb{};
    vb.slot = 0;
    vb.pitch = sizeof(TreeVertex);
    vb.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
    const SDL_GPUVertexAttribute at[5] = {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(TreeVertex, pos)},
                                          {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(TreeVertex, n)},
                                          {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(TreeVertex, uv)},
                                          {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, offsetof(TreeVertex, part)},
                                          {4, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, offsetof(TreeVertex, t)}};
    SDL_GPUColorTargetDescription ct{};
    ct.format = colorFormat_;
    SDL_GPUGraphicsPipelineCreateInfo ci{};
    ci.vertex_shader = v;
    ci.fragment_shader = f;
    ci.vertex_input_state.vertex_buffer_descriptions = &vb;
    ci.vertex_input_state.num_vertex_buffers = 1;
    ci.vertex_input_state.vertex_attributes = at;
    ci.vertex_input_state.num_vertex_attributes = 5;
    ci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    ci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;  // (leaf cards: both sides)
    ci.rasterizer_state.fill_mode = wire ? SDL_GPU_FILLMODE_LINE : SDL_GPU_FILLMODE_FILL;
    ci.multisample_state.sample_count = samples_;
    ci.multisample_state.enable_alpha_to_coverage = samples_ != SDL_GPU_SAMPLECOUNT_1 && !opaque;
    ci.depth_stencil_state.enable_depth_test = true;
    ci.depth_stencil_state.enable_depth_write = true;
    ci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;
    SDL_GPUColorTargetDescription cts[2] = {ct, {}};
    cts[1].format = kSceneDistFormat;  // (the opaque pass: colour and distance)
    ci.target_info.color_target_descriptions = cts;
    ci.target_info.num_color_targets = 2;
    ci.target_info.has_depth_stencil_target = true;
    ci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    slot = SDL_CreateGPUGraphicsPipeline(gpu_->device(), &ci);
    if (!slot) std::fprintf(stderr, "trees pipeline: %s\n", SDL_GetError());
    SDL_ReleaseGPUShader(gpu_->device(), v);
    SDL_ReleaseGPUShader(gpu_->device(), f);
    return slot;
}

SDL_GPUGraphicsPipeline* Trees::slicePipe(bool wire) {
    SDL_GPUGraphicsPipeline*& slot = slicePipes_[wire];
    if (slot) return slot;
    SDL_GPUShader* v = gpu_->shader("tree_slice.vert");
    SDL_GPUShader* f = gpu_->shader("tree.frag:SLICES");
    if (!v || !f) return nullptr;
    SDL_GPUColorTargetDescription ct{};
    ct.format = colorFormat_;
    SDL_GPUGraphicsPipelineCreateInfo ci{};
    ci.vertex_shader = v;
    ci.fragment_shader = f;
    ci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    ci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    ci.rasterizer_state.fill_mode = wire ? SDL_GPU_FILLMODE_LINE : SDL_GPU_FILLMODE_FILL;
    ci.multisample_state.sample_count = samples_;
    ci.multisample_state.enable_alpha_to_coverage = samples_ != SDL_GPU_SAMPLECOUNT_1;
    ci.depth_stencil_state.enable_depth_test = true;
    ci.depth_stencil_state.enable_depth_write = true;
    ci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;
    SDL_GPUColorTargetDescription cts[2] = {ct, {}};
    cts[1].format = kSceneDistFormat;  // (the opaque pass: colour and distance)
    ci.target_info.color_target_descriptions = cts;
    ci.target_info.num_color_targets = 2;
    ci.target_info.has_depth_stencil_target = true;
    ci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    slot = SDL_CreateGPUGraphicsPipeline(gpu_->device(), &ci);
    if (!slot) std::fprintf(stderr, "tree slices pipeline: %s\n", SDL_GetError());
    SDL_ReleaseGPUShader(gpu_->device(), v);
    SDL_ReleaseGPUShader(gpu_->device(), f);
    return slot;
}

SDL_GPUGraphicsPipeline* Trees::shadowPipe(bool slices) {
    SDL_GPUGraphicsPipeline*& slot = shadowPipes_[slices];
    if (slot) return slot;
    SDL_GPUShader* v = gpu_->shader(slices ? "tree_slice.vert" : "tree_mesh.vert");
    SDL_GPUShader* f = gpu_->shader(slices ? "tree_shadow.frag:SLICES" : "tree_shadow.frag");
    if (!v || !f) return nullptr;
    SDL_GPUVertexBufferDescription vb{};
    vb.slot = 0;
    vb.pitch = sizeof(TreeVertex);
    vb.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
    const SDL_GPUVertexAttribute at[5] = {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(TreeVertex, pos)},
                                          {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offsetof(TreeVertex, n)},
                                          {2, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offsetof(TreeVertex, uv)},
                                          {3, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, offsetof(TreeVertex, part)},
                                          {4, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT, offsetof(TreeVertex, t)}};
    SDL_GPUGraphicsPipelineCreateInfo ci{};
    ci.vertex_shader = v;
    ci.fragment_shader = f;
    if (!slices) {
        ci.vertex_input_state.vertex_buffer_descriptions = &vb;
        ci.vertex_input_state.num_vertex_buffers = 1;
        ci.vertex_input_state.vertex_attributes = at;
        ci.vertex_input_state.num_vertex_attributes = 5;
    }
    Shadows::depthOnly(ci);
    slot = SDL_CreateGPUGraphicsPipeline(gpu_->device(), &ci);
    if (!slot) std::fprintf(stderr, "trees shadow pipeline: %s\n", SDL_GetError());
    SDL_ReleaseGPUShader(gpu_->device(), v);
    SDL_ReleaseGPUShader(gpu_->device(), f);
    return slot;
}

void Trees::drawShadow(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16], bool twoPlanes, bool faceCamera, float reach) {
    if (!planned_ || !p.on) return;
    struct VertU { float viewProj[16], draw[4], wind[4], var[kMaxTreeVariants][4], frame[kMaxTreeVariants][4], curve[4]; } gu{};
    gu.curve[0] = (float)gCurveK;
    std::memcpy(gu.viewProj, viewProj, sizeof(gu.viewProj));
    std::memcpy(gu.wind, wind_, sizeof(gu.wind));
    for (size_t v = 0; v < vars_.size(); ++v) {
        for (int k = 0; k < 3; ++k) gu.var[v][k] = vars_[v].crown[k];
        gu.var[v][3] = vars_[v].height;
        std::memcpy(gu.frame[v], vars_[v].frame, sizeof(gu.frame[v]));
    }
    SDL_GPUTextureSamplerBinding leafTex{leafTex_, sampler_}, sliceTex{sliceAlb_, sampler_};
    if (SDL_GPUGraphicsPipeline* pipe = shadowPipe(false)) {
        SDL_BindGPUGraphicsPipeline(pass, pipe);
        SDL_GPUBufferBinding vbb{vb_, 0};
        SDL_BindGPUVertexBuffers(pass, 0, &vbb, 1);
        SDL_GPUBufferBinding ibb{ib_, 0};
        SDL_BindGPUIndexBuffer(pass, &ibb, SDL_GPU_INDEXELEMENTSIZE_32BIT);
        SDL_BindGPUVertexStorageBuffers(pass, 0, &insts_, 1);
        SDL_BindGPUFragmentSamplers(pass, 0, &leafTex, 1);
        for (int solid = 0; solid < 2; ++solid) {
            if (solid && (!(p.opaqueFrom < p.meshDist) || reach > 0.0f)) continue;
            for (size_t v = 0; v < vars_.size(); ++v) {
                // (reach: the near list, models whatever their leaves; else the cut-out ones or the solid ones)
                const uint32_t first = reach > 0.0f ? nearBase() + (uint32_t)v * kNearCap : (solid ? solidBase() : 0) + (uint32_t)v * kMeshCap;
                const uint32_t at = reach > 0.0f ? kNearArgs : solid ? kSolidArgs : 0;
                gu.draw[0] = (float)first, gu.draw[1] = p.leafRound, gu.draw[2] = (float)time_, gu.draw[3] = p.sway;
                SDL_PushGPUVertexUniformData(cmd, 0, &gu, sizeof(gu));
                SDL_DrawGPUIndexedPrimitivesIndirect(pass, args_, (uint32_t)((at + v * 5) * sizeof(uint32_t)), 1);
            }
        }
    }
    if (reach > 0.0f) return;  // (the near list: models only)
    if (SDL_GPUGraphicsPipeline* pipe = shadowPipe(true)) {
        SDL_BindGPUGraphicsPipeline(pass, pipe);
        SDL_BindGPUVertexStorageBuffers(pass, 0, &insts_, 1);
        SDL_BindGPUFragmentSamplers(pass, 0, &sliceTex, 1);
        // One plane each, facing the sun (seen from it, the crossing planes cast about the same; a quarter of the fill).
        const double sx = -sweep_[0], sy = -sweep_[1], sl = std::sqrt(sx * sx + sy * sy);
        gu.curve[1] = sl > 1e-6 ? (float)(sx / sl) : 1.0f, gu.curve[2] = sl > 1e-6 ? (float)(sy / sl) : 0.0f;
        for (int l = 0; l < (twoPlanes ? 2 : 1); ++l) {
            gu.draw[0] = (float)(kMaxTreeVariants * kMeshCap + (l >= 1 ? kSlice8Cap : 0));
            gu.draw[1] = faceCamera ? -2.0f : -1.0f, gu.draw[2] = (float)time_, gu.draw[3] = p.sway;
            SDL_PushGPUVertexUniformData(cmd, 0, &gu, sizeof(gu));
            SDL_DrawGPUPrimitivesIndirect(pass, args_, (uint32_t)((40 + 4 * l) * sizeof(uint32_t)), 1);
        }
    }
}

bool Trees::init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples) {
    gpu_ = &gpu;
    colorFormat_ = colorFormat;
    samples_ = samples;
    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
    si.max_lod = 1000.0f;
    sampler_ = SDL_CreateGPUSampler(gpu.device(), &si);
    slotCount_ = kSlots;
    pool_ = gpu.buffer(SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ, kSlots * kTreesPerCell * sizeof(TreeInst));
    cells_ = gpu.buffer(SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ, kMaxCells * sizeof(CellGpu));
    insts_ = gpu.buffer(SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE | SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ,
                        (2 * kMaxTreeVariants * kMeshCap + kSlice8Cap + kSlice4Cap + kBillCap + kMaxTreeVariants * kNearCap) * sizeof(Out));  // (solid models, then the near ones)
    args_ = gpu.buffer(SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE | SDL_GPU_BUFFERUSAGE_INDIRECT, kArgs * sizeof(uint32_t));
    gen_ = gpu.computePipeline("trees.comp");
    const bool ok = sampler_ && pool_ && cells_ && insts_ && args_ && gen_ && loadAssets() && meshPipe(false) && slicePipe(false);
    if (!ok) {
        std::fprintf(stderr, "trees: init failed, none drawn\n");
        p.on = false;
    }
    ready_ = ok;
    return ok;
}

void Trees::shutdown() {
    if (!gpu_) return;
    SDL_GPUDevice* d = gpu_->device();
    for (SDL_GPUTexture* t : {leafTex_, leafNrm_, sliceAlb_, sliceNrm_, barkAlb_, barkNrm_})
        if (t) SDL_ReleaseGPUTexture(d, t);
    leafTex_ = leafNrm_ = sliceAlb_ = sliceNrm_ = barkAlb_ = barkNrm_ = nullptr;
    if (sampler_) SDL_ReleaseGPUSampler(d, sampler_), sampler_ = nullptr;
    for (SDL_GPUBuffer* b : {vb_, ib_, pool_, cells_, insts_, args_})
        if (b) gpu_->releaseBuffer(b);
    vb_ = ib_ = pool_ = cells_ = insts_ = args_ = nullptr;
    if (gen_) SDL_ReleaseGPUComputePipeline(d, gen_), gen_ = nullptr;
    for (auto& pipe : meshPipes_)
        if (pipe) SDL_ReleaseGPUGraphicsPipeline(d, pipe), pipe = nullptr;
    for (auto& pipe : slicePipes_)
        if (pipe) SDL_ReleaseGPUGraphicsPipeline(d, pipe), pipe = nullptr;
    for (auto& pipe : shadowPipes_)
        if (pipe) SDL_ReleaseGPUGraphicsPipeline(d, pipe), pipe = nullptr;
    gpu_ = nullptr;
    ready_ = false;
}

void Trees::upload(int slot, const std::vector<TreeInst>& trees) {
    if (!ready_ || slot < 0 || slot >= (int)slotCount_ || trees.empty()) return;
    const size_t n = std::min(trees.size(), (size_t)kTreesPerCell);
    gpu_->uploadBuffer(pool_, trees.data(), (uint32_t)(n * sizeof(TreeInst)), (uint32_t)(slot * kTreesPerCell * sizeof(TreeInst)));
}

float Trees::maxHeight() const {
    float h = 0;
    for (const Variant& v : vars_) h = std::max(h, v.height);
    return h * p.size * (1 + p.sizeVar) + 2.0f;
}

void Trees::canopyColor(float out[3]) const {
    for (int k = 0; k < 3; ++k) {
        double m = 0;
        for (const Variant& v : vars_) m += v.mean[k];
        m = vars_.empty() ? 0.25 : m / vars_.size();
        out[k] = (float)(m * p.leafColor[k] * p.sliceBrightness * p.canopyBrightness);
    }
}

void Trees::canopyShape(float out[4]) const {
    const float on = ready_ && p.on && p.canopy ? 1.0f : 0.0f;
    out[0] = p.thinFrom, out[1] = std::max(p.thinFrom + 100.0f, 0.85f * p.maxDist), out[2] = p.canopyHeight * on, out[3] = p.minCover;
}

// ---------------------------------------------------------------- placement

std::vector<uint8_t> woodsCoverFine(const Terrain& T, const std::vector<float>& h, const std::vector<float>& water, int res, int border,
                                    double spc, double ox, double oy, double S, const std::vector<std::shared_ptr<const Stamp>>& stamps) {
    constexpr int R = kCoverRes;
    std::vector<uint8_t> out((size_t)R * R, 0);
    auto H = [&](int i, int j) { return h[(size_t)std::clamp(j, 0, res - 1) * res + std::clamp(i, 0, res - 1)]; };
    std::vector<float> flat((size_t)res * res);
    for (int j = 0; j < res; ++j)
        for (int i = 0; i < res; ++i) {
            const double gx = (H(i + 1, j) - H(i - 1, j)) / (2 * spc), gy = (H(i, j + 1) - H(i, j - 1)) / (2 * spc);
            const double steep = 1.0 - 1.0 / std::sqrt(1.0 + gx * gx + gy * gy);
            flat[(size_t)j * res + i] = (float)(1.0 - smooth(0.30, 0.50, steep));
        }
    const double tex = S / R;
    // The woods (Terrain::shape's countryside, smooth) on every 4th texel, bilinear between.
    constexpr int St = 4, Rc = R / St + 1;
    std::vector<float> wood((size_t)Rc * Rc);
    for (int v = 0; v < Rc; ++v)
        for (int u = 0; u < Rc; ++u) {
            double cs = 0;
            const double wx = ox + (St * u + 0.5) * tex, wy = oy + (St * v + 0.5) * tex;
            T.shape(wx, wy, &cs);
            cs = woodsField(wx, wy, cs, T.seed);
            wood[(size_t)v * Rc + u] = cs > 0 ? (float)(cs * woodsClearing(wx, wy, T.seed)) : 0.0f;
        }
    std::vector<float> c((size_t)R * R);
    for (int v = 0; v < R; ++v)
        for (int u = 0; u < R; ++u) {
            const double x = ox + (u + 0.5) * tex, y = oy + (v + 0.5) * tex;
            const double tx = (x - ox) / spc + border, ty = (y - oy) / spc + border;
            const int i = std::clamp((int)tx, 0, res - 2), j = std::clamp((int)ty, 0, res - 2);
            const double fx = tx - i, fy = ty - j;
            auto bil = [&](const std::vector<float>& g) {
                auto G = [&](int a, int b) { return (double)g[(size_t)b * res + a]; };
                return (G(i, j) * (1 - fx) + G(i + 1, j) * fx) * (1 - fy) + (G(i, j + 1) * (1 - fx) + G(i + 1, j + 1) * fx) * fy;
            };
            const double hh = bil(h), ww = bil(water), fl = bil(flat);
            double k = fl * (1.0 - smooth(1300.0, 1900.0, hh)) * smooth(0.5, 2.5, hh - ww);
            if (k > 0) {
                const int a = u / St, b2 = v / St;
                const double gx = (u % St) / (double)St, gy = (v % St) / (double)St;
                auto W = [&](int p, int q) { return (double)wood[(size_t)std::min(q, Rc - 1) * Rc + std::min(p, Rc - 1)]; };
                k *= (W(a, b2) * (1 - gx) + W(a + 1, b2) * gx) * (1 - gy) + (W(a, b2 + 1) * (1 - gx) + W(a + 1, b2 + 1) * gx) * gy;
            }
            c[(size_t)v * R + u] = (float)k;
        }
    // Off the roads (6 m past the half width), bridges (8 m) and junction pads (6 m), easing over a texel.
    const Box tileBox{{ox, oy}, {ox + S, oy + S}};
    auto clearNear = [&](const Box& b, auto&& dist, double r) {
        if (!b.expanded(r + tex).overlaps(tileBox)) return;
        const int u0 = std::max(0, (int)std::floor((b.lo.x - r - tex - ox) / tex)), u1 = std::min(R - 1, (int)std::ceil((b.hi.x + r + tex - ox) / tex));
        const int v0 = std::max(0, (int)std::floor((b.lo.y - r - tex - oy) / tex)), v1 = std::min(R - 1, (int)std::ceil((b.hi.y + r + tex - oy) / tex));
        for (int v = v0; v <= v1; ++v)
            for (int u = u0; u <= u1; ++u) {
                float& t = c[(size_t)v * R + u];
                if (t <= 0) continue;
                t *= (float)smooth(r, r + tex, dist(V2{ox + (u + 0.5) * tex, oy + (v + 0.5) * tex}));
            }
    };
    for (const auto& sp : stamps) {
        const Stamp& st = *sp;
        if (!st.box.expanded(20).overlaps(tileBox)) continue;
        if (st.pad()) {
            const std::vector<V2>& o = st.outline;
            Box b;
            for (V2 p : o) b.add(p);
            clearNear(b, [&](V2 p) {
                bool in = false;
                double d2 = 1e18;
                for (size_t i = 0, k = o.size() - 1; i < o.size(); k = i++) {
                    const V2 a = o[k], e = o[i] - a;
                    if ((o[i].y > p.y) != (a.y > p.y) && p.x < (a.x - o[i].x) * (p.y - o[i].y) / (a.y - o[i].y) + o[i].x) in = !in;
                    const double t = std::clamp(dot(p - a, e) / std::max(1e-9, dot(e, e)), 0.0, 1.0);
                    d2 = std::min(d2, dist2(p, a + e * t));
                }
                return in ? 0.0 : std::sqrt(d2);
            }, 6.0);
            continue;
        }
        // (In strides about half a texel long: on a coarse tile a texel spans many samples.)
        const std::vector<StampPt>& g = st.ground();
        if (g.size() < 2) continue;
        const double seg = std::max(0.5, dist(V2{g[0].x, g[0].y}, V2{g[1].x, g[1].y}));
        const size_t stride = std::max<size_t>(1, (size_t)(0.5 * tex / seg));
        for (size_t i = 0; i + 1 < g.size(); i += stride) {
            const size_t j = std::min(g.size() - 1, i + stride);
            bool bridge = false, tunnel = true;
            float hw = 0;
            for (size_t q = i; q <= j; ++q) bridge |= g[q].kind == kBridge, tunnel &= g[q].kind == kTunnel, hw = std::max(hw, g[q].hw);
            if (tunnel) continue;
            const V2 a{g[i].x, g[i].y}, e = V2{g[j].x, g[j].y} - a;
            Box b;
            b.add(a), b.add(a + e);
            clearNear(b, [&](V2 p) {
                const double t = std::clamp(dot(p - a, e) / std::max(1e-9, dot(e, e)), 0.0, 1.0);
                return std::sqrt(dist2(p, a + e * t));
            }, hw + (bridge ? 8.0 : 6.0));
        }
    }
    for (size_t q = 0; q < c.size(); ++q) out[q] = (uint8_t)std::lround(std::clamp(c[q], 0.0f, 1.0f) * 255.0f);
    return out;
}

double woodsClearing(double x, double y, uint64_t seed) {
    // (measured: 2-octave fbm is below -0.30 a tenth of the time, -0.16 a quarter; one octave below -0.51 a twentieth)
    const double big = fbm(x / 260.0, y / 260.0, hashCombine(seed, 0xc1ea7), 2);
    if (big < -0.30) return 0.0;
    const double glade = gradientNoise(x / 70.0, y / 70.0, hashCombine(seed, 0x91ade));
    return smooth(-0.30, -0.18, big) * smooth(-0.58, -0.46, glade);
}

double woodsField(double x, double y, double cs, uint64_t seed) {
    if (cs >= 0.99) return cs;
    // (measured: one octave is above 0.60 2 % of the time, 0.66 1.2 %)
    const double g = gradientNoise(x / 90.0, y / 90.0, hashCombine(seed, 0x6407e));
    return g > 0.60 ? std::max(cs, smooth(0.60, 0.68, g)) : cs;
}

std::vector<float> woodsCover(const std::vector<float>& h, const std::vector<float>& cleared, const std::vector<float>& water, int res,
                              double x0, double y0, double spc, const std::vector<std::shared_ptr<const Stamp>>& stamps, double clear,
                              uint64_t seed, std::vector<float>* openOut) {
    const size_t n = (size_t)res * res;
    std::vector<float> cover(n);
    if (openOut) openOut->assign(n, 0.0f);
    auto H = [&](int i, int j) { return h[(size_t)std::clamp(j, 0, res - 1) * res + std::clamp(i, 0, res - 1)]; };
    for (int j = 0; j < res; ++j)
        for (int i = 0; i < res; ++i) {
            const size_t q = (size_t)j * res + i;
            const double gx = (H(i + 1, j) - H(i - 1, j)) / (2 * spc), gy = (H(i, j + 1) - H(i, j - 1)) / (2 * spc);
            const double steep = 1.0 - 1.0 / std::sqrt(1.0 + gx * gx + gy * gy);
            const double flat = 1.0 - smooth(0.30, 0.50, steep);
            const double ground = (1.0 - smooth(1300.0, 1900.0, h[q])) * flat * smooth(0.5, 2.5, (double)(h[q] - water[q]));
            const float w = std::max(0.0f, cleared[q]);
            cover[q] = w > 0 ? (float)(w * ground * woodsClearing(x0 + i * spc, y0 + j * spc, seed)) : 0.0f;
            if (openOut) (*openOut)[q] = (float)ground;
        }
    // Off the bridges (8 m round their decks) and the roads (half a sample more, so a coarse grid still opens up along them).
    for (const auto& sp : stamps) {
        if (sp->pad()) {
            if (!openOut) continue;
            const Box b = sp->core.expanded(clear + 0.5 * spc);
            for (int j = 0; j < res; ++j)
                for (int i = 0; i < res; ++i)
                    if (b.contains({x0 + i * spc, y0 + j * spc})) (*openOut)[(size_t)j * res + i] = 0.0f;
            continue;
        }
        const std::vector<StampPt>& g = sp->ground();
        for (size_t i = 0; i + 1 < g.size(); ++i) {
            const bool bridge = g[i].kind == kBridge || g[i + 1].kind == kBridge;
            if (!bridge && (g[i].kind == kTunnel || g[i + 1].kind == kTunnel)) continue;
            const V2 a{g[i].x, g[i].y}, b{g[i + 1].x, g[i + 1].y};
            const double r = std::max(g[i].hw, g[i + 1].hw) + (bridge ? 8.0 : clear) + 0.5 * spc;
            const int i0 = std::max(0, (int)std::floor((std::min(a.x, b.x) - r - x0) / spc)), i1 = std::min(res - 1, (int)std::ceil((std::max(a.x, b.x) + r - x0) / spc));
            const int j0 = std::max(0, (int)std::floor((std::min(a.y, b.y) - r - y0) / spc)), j1 = std::min(res - 1, (int)std::ceil((std::max(a.y, b.y) + r - y0) / spc));
            for (int j = j0; j <= j1; ++j)
                for (int ii = i0; ii <= i1; ++ii) {
                    const V2 p{x0 + ii * spc, y0 + j * spc}, e = b - a;
                    const double t = std::clamp(dot(p - a, e) / std::max(1e-9, dot(e, e)), 0.0, 1.0);
                    if (dist2(p, a + e * t) < r * r) {
                        cover[(size_t)j * res + ii] = 0.0f;
                        if (openOut) (*openOut)[(size_t)j * res + ii] = 0.0f;
                    }
                }
        }
    }
    return cover;
}

uint64_t Trees::placementSig() const {
    uint64_t s = 0x7ee5;
    for (float f : {p.spacing, p.density, p.minCover, p.clearance, p.size, p.sizeVar, p.standScale, p.clumping, p.edgeWidth, p.fringe, p.singles}) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        s = hashCombine(s, b);
    }
    return hashCombine(s, vars_.size());
}

bool openGround(const Terrain& T, const std::vector<std::shared_ptr<const Stamp>>& stamps,
                const std::vector<std::shared_ptr<const Site>>& sites, double x, double y, float& z) {
    // Clear of the roads (8 m past the half width; bridges 10) and the pads first: no terrain sampled for those.
    const V2 p{x, y};
    for (const auto& sp : stamps) {
        if (!sp->box.expanded(10).contains(p)) continue;
        if (sp->pad()) {
            if (sp->core.expanded(8).contains(p)) return false;
            continue;
        }
        const std::vector<StampPt>& g = sp->ground();
        for (size_t i = 0; i + 1 < g.size(); ++i) {
            const bool bridge = g[i].kind == kBridge || g[i + 1].kind == kBridge;
            if (!bridge && (g[i].kind == kTunnel || g[i + 1].kind == kTunnel)) continue;
            const V2 a{g[i].x, g[i].y}, e = V2{g[i + 1].x, g[i + 1].y} - a;
            const double r = std::max(g[i].hw, g[i + 1].hw) + (bridge ? 10.0 : 8.0);
            const double t = std::clamp(dot(p - a, e) / std::max(1e-9, dot(e, e)), 0.0, 1.0);
            if (dist2(p, a + e * t) < r * r) return false;
        }
    }
    for (const auto& site : sites) {
        float dz, woods;
        if (site->sample(x, y, dz, woods) && (std::fabs(dz) > 0.05f || woods < 0.5f)) return false;
    }
    double cs;
    const double h = T.sample(x, y, &cs);
    if (h > 1500.0 || h - T.water(x, y) < 1.5) return false;
    constexpr double e = 4.0;
    const double gx = (T.sample(x + e, y, &cs) - h) / e, gy = (T.sample(x, y + e, &cs) - h) / e;
    if (1.0 - 1.0 / std::sqrt(1.0 + gx * gx + gy * gy) > 0.34) return false;  // (steep: as woodsCover's slope, mostly gone)
    z = (float)h;
    return true;
}

std::vector<TreeInst> Trees::place(int64_t cx, int64_t cy, const std::vector<float>& h, const std::vector<float>& cover,
                                   const std::vector<float>& forest, const std::vector<float>& open, int res, double x0, double y0,
                                   double spc, uint64_t seed, const std::function<bool(double, double, float&)>& pointAt) const {
    std::vector<TreeInst> out;
    if (vars_.empty()) return out;
    const bool grid = res > 1;
    const double sp = std::max(6.0f, p.spacing);
    const double ox = cx * kTreeCell, oy = cy * kTreeCell;
    auto bil = [&](const std::vector<float>& g, double x, double y) {
        const double tx = std::clamp((x - x0) / spc, 0.0, res - 1.001), ty = std::clamp((y - y0) / spc, 0.0, res - 1.001);
        const int i = (int)tx, j = (int)ty;
        const double fx = tx - i, fy = ty - j;
        auto G = [&](int a, int b) { return (double)g[(size_t)b * res + a]; };
        return (G(i, j) * (1 - fx) + G(i + 1, j) * fx) * (1 - fy) + (G(i, j + 1) * (1 - fx) + G(i + 1, j + 1) * fx) * fy;
    };
    // The least of g at (x, y) and r round it (the crown's room).
    auto least = [&](const std::vector<float>& g, double x, double y, double r) {
        double c = bil(g, x, y);
        for (int k = 0; k < 4 && c > 0; ++k) c = std::min(c, bil(g, x + (k == 0 ? r : k == 1 ? -r : 0), y + (k == 2 ? r : k == 3 ? -r : 0)));
        return c;
    };
    const double mc = p.minCover, edge = std::max(0.05f, p.edgeWidth);
    const uint64_t sStand = hashCombine(seed, 0x57a4d), sClump = hashCombine(seed, 0xc1a3b), sRag = hashCombine(seed, 0x4a66),
                   sSite = hashCombine(seed, 0x517e);
    auto typeAt = [&](double x, double y, const std::vector<int>& among) {
        if (among.size() <= 1) return among.empty() ? 0 : among[0];
        const double n = 0.5 + 0.5 * gradientNoise(x / std::max(10.0f, p.standScale), y / std::max(10.0f, p.standScale), sStand);
        return among[std::clamp((int)(n * among.size()), 0, (int)among.size() - 1)];
    };
    // Candidates: a world grid sp apart, each jittered within its square.
    const int64_t g0x = (int64_t)std::ceil(ox / sp), g1x = (int64_t)std::ceil((ox + kTreeCell) / sp);
    const int64_t g0y = (int64_t)std::ceil(oy / sp), g1y = (int64_t)std::ceil((oy + kTreeCell) / sp);
    const uint64_t salt = hashCombine(seed, 0x7a3e5);
    for (int64_t gy = g0y; gy < g1y; ++gy)
        for (int64_t gx = g0x; gx < g1x; ++gx) {
            uint64_t r = hashCell(gx, gy, salt);
            auto next = [&] { r = mix64(r + 0x9e3779b97f4a7c15ull); return (double)(r >> 11) * (1.0 / 9007199254740992.0); };
            const double x = (gx + 0.1 + 0.8 * next()) * sp, y = (gy + 0.1 + 0.8 * next()) * sp;
            if (x < ox || y < oy || x >= ox + kTreeCell || y >= oy + kTreeCell) continue;
            const double roll = next();
            float z = 0;
            double grow = 1.0;  // (edge trees younger)
            bool woods = false;
            // In the woods: thinning out over a ragged band at the edge, in clumps.
            const double c = grid ? least(cover, x, y, p.clearance) : 0.0;
            const double ce = c + (c > 0.02 ? 0.16 * edge * gradientNoise(x / 22.0, y / 22.0, sRag) : 0.0);
            if (c > 0.02 && ce > mc - 0.3 * edge) {
                double keep = p.density * smooth(mc - 0.3 * edge, mc + edge, ce);
                if (p.clumping > 0) keep *= std::clamp(1.0 + 2.0 * p.clumping * gradientNoise(x / 35.0, y / 35.0, sClump), 0.1, 1.3);
                if (roll >= keep) continue;
                woods = true;
                grow = 0.72 + 0.28 * smooth(mc, mc + edge, ce);
                z = (float)bil(h, x, y);
            } else {
                // Out in the open: lone trees, and a scatter past the woods' edge. Chance first; the ground only for the few kept.
                double chance = p.singles;
                if (grid && p.fringe > 0) {
                    const double f = bil(forest, x, y);
                    chance += p.fringe * smooth(0.02, mc, f) * (1.0 - smooth(mc, mc + 0.15, f));
                }
                if (roll >= chance) continue;
                if (grid) {
                    if (least(open, x, y, 6.0) < 0.6) continue;
                    z = (float)bil(h, x, y);
                } else if (!pointAt || !pointAt(x, y, z)) {
                    continue;
                }
            }
            const int type = typeAt(x, y, woods || openTypes_.empty() ? allTypes_ : openTypes_);
            const int tv = typeVariants_[type];
            const int var = (tv >> 8) + std::min((tv & 255) - 1, (int)(next() * (tv & 255)));
            // Height: mostly the ground's quality (noise, ~400 m), some per tree; smaller toward the tree line.
            const double quality = std::clamp(2.4 * fbm(x / 400.0, y / 400.0, sSite, 2), -1.0, 1.0);
            const double size = p.size * (1 + p.sizeVar * (0.7 * quality + 0.3 * (2 * next() - 1))) * grow * (1.0 - 0.3 * smooth(1000.0, 1600.0, z));
            const uint32_t yaw = (uint32_t)(next() * 256) & 255u;
            const uint32_t sz = (uint32_t)std::clamp(std::lround(size / 2.0 * 255.0), 1l, 255l);
            const uint32_t tint = (uint32_t)(next() * 256) & 255u;
            out.push_back({(float)(x - ox), (float)(y - oy), z, (uint32_t)var | yaw << 8 | sz << 16 | tint << 24});
            if ((int)out.size() >= kTreesPerCell) return out;
        }
    return out;
}

// ---------------------------------------------------------------- per frame

void Trees::plan(const std::vector<Cell>& cells, V2 cam, double camZ, const double planes[5][4], const float wind[4]) {
    planned_ = false;
    cellList_.clear();
    candidates_ = 0;
    if (!ready_ || !p.on) return;
    const double far = p.maxDist * (1 + p.lodJitter);
    const float top = maxHeight();
    double rad = 0;
    for (const Variant& v : vars_) rad = std::max(rad, (double)v.radius);
    rad *= p.size * (1 + p.sizeVar);
    for (const Cell& c : cells) {
        if (c.count == 0 || (int)cellList_.size() >= (int)kMaxCells) continue;
        const double x0 = c.ox - cam.x, y0 = c.oy - cam.y, x1 = x0 + kTreeCell, y1 = y0 + kTreeCell;
        const double dx = x0 > 0 ? x0 : x1 < 0 ? -x1 : 0.0, dy = y0 > 0 ? y0 : y1 < 0 ? -y1 : 0.0;
        if (dx * dx + dy * dy > far * far) continue;
        if (!boxIn(planes, x0 - rad, y0 - rad, c.zmin - camZ - 2.0, x1 + rad, y1 + rad, c.zmax - camZ + top)) continue;
        CellGpu g{};
        g.o[0] = (float)x0, g.o[1] = (float)y0, g.o[2] = (float)-camZ;
        g.c[0] = (uint32_t)c.slot, g.c[1] = std::min<uint32_t>(c.count, kTreesPerCell);
        cellList_.push_back(g);
        candidates_ += g.c[1];
    }
    if (cellList_.empty()) return;
    gpu_->uploadBuffer(cells_, cellList_.data(), (uint32_t)(cellList_.size() * sizeof(CellGpu)));
    uint32_t args[kArgs] = {};
    for (size_t v = 0; v < vars_.size(); ++v) {
        args[v * 5 + 0] = vars_[v].indices, args[v * 5 + 2] = vars_[v].firstIndex, args[v * 5 + 3] = (uint32_t)vars_[v].baseVertex;
        uint32_t* sa = args + kSolidArgs + v * 5;
        sa[0] = vars_[v].indices, sa[2] = vars_[v].firstIndex, sa[3] = (uint32_t)vars_[v].baseVertex;
        uint32_t* na = args + kNearArgs + v * 5;
        na[0] = vars_[v].indices, na[2] = vars_[v].firstIndex, na[3] = (uint32_t)vars_[v].baseVertex;
    }
    args[40] = 4 * 6;  // four planes, two triangles each
    args[44] = 2 * 6;
    args[48] = 6;  // one quad
    gpu_->uploadBuffer(args_, args, sizeof(args));
    for (int q = 0; q < 5; ++q)
        for (int i = 0; i < 4; ++i) cu_.planes[q][i] = (float)planes[q][i];
    cu_.cam[0] = std::min(p.opaqueFrom, p.meshDist), cu_.cam[1] = (float)solidBase(), cu_.cam[2] = (float)gCurveK;
    std::memcpy(cu_.sweep, sweep_, sizeof(cu_.sweep));
    cu_.near[0] = std::max(0.0f, nearReach_), cu_.near[1] = (float)nearBase(), cu_.near[2] = (float)kNearCap, cu_.near[3] = 0;
    cu_.lod[0] = p.meshDist, cu_.lod[1] = std::max(p.meshDist, p.slice8Dist), cu_.lod[2] = std::max(p.slice8Dist, p.maxDist), cu_.lod[3] = p.lodJitter;
    cu_.cap[0] = kMeshCap, cu_.cap[1] = kSlice8Cap, cu_.cap[2] = kSlice4Cap, cu_.cap[3] = (uint32_t)vars_.size();
    for (size_t v = 0; v < vars_.size(); ++v) cu_.bounds[v][0] = vars_[v].height, cu_.bounds[v][1] = vars_[v].radius;
    cu_.thin[0] = std::min(p.thinFrom, cu_.lod[2] - 1.0f), cu_.thin[1] = std::clamp(p.farKeep, 0.0f, 1.0f), cu_.thin[2] = p.size;
    cu_.thin[3] = std::clamp(p.slice4Dist, cu_.lod[1], cu_.lod[2]);
    cu_.cap[3] = (uint32_t)vars_.size() | kBillCap >> 8 << 8;  // (variants in the low byte, the billboards' capacity above)
    std::memcpy(wind_, wind, sizeof(wind_));
    planned_ = true;
}

void Trees::generate(SDL_GPUCommandBuffer* cmd, double time) {
    if (!planned_) return;
    time_ = std::fmod(time, 3600.0);
    cu_.cam[3] = (float)time_;
    std::memcpy(cu_.wind, wind_, sizeof(cu_.wind));
    SDL_GPUStorageBufferReadWriteBinding rw[2] = {{insts_, false, 0, 0, 0}, {args_, false, 0, 0, 0}};
    SDL_GPUComputePass* cp = SDL_BeginGPUComputePass(cmd, nullptr, 0, rw, 2);
    SDL_BindGPUComputePipeline(cp, gen_);
    SDL_GPUBuffer* ro[2] = {pool_, cells_};
    SDL_BindGPUComputeStorageBuffers(cp, 0, ro, 2);
    SDL_PushGPUComputeUniformData(cmd, 0, &cu_, sizeof(cu_));
    SDL_DispatchGPUCompute(cp, (uint32_t)cellList_.size(), 1, 1);
    SDL_EndGPUComputePass(cp);
}

bool Trees::readCounts(uint32_t out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0;
    if (!ready_ || !planned_) return false;
    SDL_GPUDevice* d = gpu_->device();
    SDL_GPUTransferBufferCreateInfo tci{};
    tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    tci.size = kArgs * sizeof(uint32_t);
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
    const auto* a = (const uint32_t*)SDL_MapGPUTransferBuffer(d, tb, false);
    for (size_t v = 0; v < vars_.size(); ++v) out[0] += a[v * 5 + 1] + a[kSolidArgs + v * 5 + 1];
    out[1] = a[41], out[2] = a[45], out[3] = a[49];
    SDL_UnmapGPUTransferBuffer(d, tb);
    SDL_ReleaseGPUTransferBuffer(d, tb);
    return true;
}

void Trees::draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16], const float sun[3], const float fog[3],
                 float fogDensity, bool wire) {
    if (!planned_) return;
    struct FragU { float sun[4], fog[4], params[4], leaf[4], slice[4], bark[kMaxTreeVariants][4]; } fu{};
    for (int k = 0; k < 3; ++k) fu.sun[k] = sun[k], fu.fog[k] = fog[k], fu.leaf[k] = p.leafColor[k];
    fu.params[0] = fogDensity, fu.params[1] = wire ? 1.0f : 0.0f, fu.params[2] = p.translucency, fu.params[3] = p.ambient;
    fu.leaf[3] = p.variation;
    fu.slice[0] = p.sliceBrightness, fu.slice[1] = p.edgeFade, fu.slice[2] = p.leafRound, fu.slice[3] = p.normalStrength;
    for (size_t v = 0; v < vars_.size(); ++v)
        for (int k = 0; k < 3; ++k) fu.bark[v][k] = vars_[v].barkTint[k] * p.barkColor[k];
    struct VertU { float viewProj[16], draw[4], wind[4], var[kMaxTreeVariants][4], frame[kMaxTreeVariants][4], curve[4]; } gu{};
    gu.curve[0] = (float)gCurveK;
    std::memcpy(gu.viewProj, viewProj, sizeof(gu.viewProj));
    std::memcpy(gu.wind, wind_, sizeof(gu.wind));
    for (size_t v = 0; v < vars_.size(); ++v) {
        for (int k = 0; k < 3; ++k) gu.var[v][k] = vars_[v].crown[k];
        gu.var[v][3] = vars_[v].height;
        std::memcpy(gu.frame[v], vars_[v].frame, sizeof(gu.frame[v]));
    }
    SDL_GPUTextureSamplerBinding leafTex[4] = {{leafTex_, sampler_}, {barkAlb_, sampler_}, {barkNrm_, sampler_}, {leafNrm_, sampler_}}, sliceTex[2] = {{sliceAlb_, sampler_}, {sliceNrm_, sampler_}};

    // The models, a draw per variant.
    if (SDL_GPUGraphicsPipeline* pipe = meshPipe(wire)) {
        SDL_BindGPUGraphicsPipeline(pass, pipe);
        SDL_GPUBufferBinding vbb{vb_, 0};
        SDL_BindGPUVertexBuffers(pass, 0, &vbb, 1);
        SDL_GPUBufferBinding ibb{ib_, 0};
        SDL_BindGPUIndexBuffer(pass, &ibb, SDL_GPU_INDEXELEMENTSIZE_32BIT);
        SDL_BindGPUVertexStorageBuffers(pass, 0, &insts_, 1);
        SDL_BindGPUFragmentSamplers(pass, 0, leafTex, 4);
        if (shadowMap_[0].texture) SDL_BindGPUFragmentSamplers(pass, 4, shadowMap_, 2);
        SDL_PushGPUFragmentUniformData(cmd, 0, &fu, sizeof(fu));
        for (size_t v = 0; v < vars_.size(); ++v) {
            gu.draw[0] = (float)(v * kMeshCap), gu.draw[1] = p.leafRound, gu.draw[2] = (float)time_, gu.draw[3] = p.sway;
            SDL_PushGPUVertexUniformData(cmd, 0, &gu, sizeof(gu));
            SDL_DrawGPUIndexedPrimitivesIndirect(pass, args_, (uint32_t)(v * 5 * sizeof(uint32_t)), 1);
        }
    }
    // Far models' leaf cards solid (no cut-out, no alpha to coverage: no discard in the shader).
    if (SDL_GPUGraphicsPipeline* pipe = p.opaqueFrom < p.meshDist ? meshPipe(wire, true) : nullptr) {
        SDL_BindGPUGraphicsPipeline(pass, pipe);
        SDL_GPUBufferBinding vbb{vb_, 0};
        SDL_BindGPUVertexBuffers(pass, 0, &vbb, 1);
        SDL_GPUBufferBinding ibb{ib_, 0};
        SDL_BindGPUIndexBuffer(pass, &ibb, SDL_GPU_INDEXELEMENTSIZE_32BIT);
        SDL_BindGPUVertexStorageBuffers(pass, 0, &insts_, 1);
        SDL_BindGPUFragmentSamplers(pass, 0, leafTex, 4);
        if (shadowMap_[0].texture) SDL_BindGPUFragmentSamplers(pass, 4, shadowMap_, 2);
        SDL_PushGPUFragmentUniformData(cmd, 0, &fu, sizeof(fu));
        for (size_t v = 0; v < vars_.size(); ++v) {
            gu.draw[0] = (float)(solidBase() + v * kMeshCap), gu.draw[1] = p.leafRound, gu.draw[2] = (float)time_, gu.draw[3] = p.sway;
            SDL_PushGPUVertexUniformData(cmd, 0, &gu, sizeof(gu));
            SDL_DrawGPUIndexedPrimitivesIndirect(pass, args_, (uint32_t)((kSolidArgs + v * 5) * sizeof(uint32_t)), 1);
        }
    }
    // The slices: four planes, then two.
    if (SDL_GPUGraphicsPipeline* pipe = slicePipe(wire)) {
        SDL_BindGPUGraphicsPipeline(pass, pipe);
        SDL_BindGPUVertexStorageBuffers(pass, 0, &insts_, 1);
        SDL_BindGPUFragmentSamplers(pass, 0, sliceTex, 2);
        if (shadowMap_[0].texture) SDL_BindGPUFragmentSamplers(pass, 2, shadowMap_, 2);
        SDL_PushGPUFragmentUniformData(cmd, 0, &fu, sizeof(fu));
        for (int l = 0; l < 3; ++l) {  // (four planes, two planes, billboards)
            gu.draw[0] = (float)(kMaxTreeVariants * kMeshCap + (l >= 1 ? kSlice8Cap : 0) + (l >= 2 ? kSlice4Cap : 0));
            gu.draw[1] = l == 0 ? 1.0f : l == 1 ? 2.0f : 0.0f, gu.draw[2] = (float)time_,
            gu.draw[3] = p.sway;
            SDL_PushGPUVertexUniformData(cmd, 0, &gu, sizeof(gu));
            SDL_DrawGPUPrimitivesIndirect(pass, args_, (uint32_t)((40 + 4 * l) * sizeof(uint32_t)), 1);
        }
    }
}

// ---------------------------------------------------------------- tuning

void Trees::ui() {
    if (!ImGui::CollapsingHeader("Trees")) return;
    ImGui::PushID("trees");
    ImGui::Checkbox("on", &p.on);
    ImGui::SameLine();
    if (ImGui::Button("defaults")) {
        const bool on = p.on;
        p = TreeParams{};
        p.on = on;
    }
    ImGui::TextDisabled("%zu variants, %llu trees in the cells drawn", vars_.size(), (unsigned long long)candidates_);
    ImGui::SeparatorText("placement (re-places them all)");
    ImGui::SliderFloat("spacing (m)", &p.spacing, 6.0f, 40.0f, "%.1f");
    ImGui::SliderFloat("density", &p.density, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("least woods cover", &p.minCover, 0.0f, 0.9f, "%.2f");
    ImGui::SliderFloat("clearance (m)", &p.clearance, 0.0f, 15.0f, "%.1f");
    ImGui::SliderFloat("size", &p.size, 0.2f, 2.0f, "%.2f");
    ImGui::SliderFloat("size variation", &p.sizeVar, 0.0f, 0.6f, "%.2f");
    ImGui::SliderFloat("stand size (m)", &p.standScale, 20.0f, 2000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("clumping", &p.clumping, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("edge width", &p.edgeWidth, 0.05f, 1.0f, "%.2f");
    ImGui::SliderFloat("fringe", &p.fringe, 0.0f, 0.5f, "%.2f");
    ImGui::SliderFloat("lone trees", &p.singles, 0.0f, 0.05f, "%.3f");
    ImGui::SeparatorText("detail");
    ImGui::SliderFloat("model out to (m)", &p.meshDist, 0.0f, 500.0f, "%.0f");
    ImGui::SliderFloat("solid leaves from (m)", &p.opaqueFrom, 0.0f, 500.0f, "%.0f");
    ImGui::SliderFloat("four planes out to (m)", &p.slice8Dist, 0.0f, 3000.0f, "%.0f");
    ImGui::SliderFloat("two planes out to (m)", &p.slice4Dist, 0.0f, 3000.0f, "%.0f");
    ImGui::SliderFloat("billboards out to (m)", &p.maxDist, 100.0f, 3000.0f, "%.0f");
    ImGui::SliderFloat("switch spread", &p.lodJitter, 0.0f, 0.4f, "%.2f");
    ImGui::SliderFloat("thin out from (m)", &p.thinFrom, 100.0f, 3000.0f, "%.0f");
    ImGui::SliderFloat("far share kept", &p.farKeep, 0.0f, 1.0f, "%.2f");
    ImGui::SeparatorText("canopy (the woods past the trees)");
    ImGui::Checkbox("canopy", &p.canopy);
    ImGui::SliderFloat("canopy height (m)", &p.canopyHeight, 0.0f, 30.0f, "%.1f");
    ImGui::SliderFloat("canopy brightness", &p.canopyBrightness, 0.3f, 2.0f, "%.2f");
    ImGui::SliderFloat("crown size (m)", &p.crownSize, 2.0f, 30.0f, "%.1f");
    ImGui::SliderFloat("crown contrast", &p.crownContrast, 0.0f, 1.0f, "%.2f");
    ImGui::SeparatorText("look");
    ImGui::ColorEdit3("leaf colour (x)", p.leafColor, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    ImGui::ColorEdit3("bark colour (x)", p.barkColor, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    ImGui::SliderFloat("slice brightness", &p.sliceBrightness, 0.3f, 2.0f, "%.2f");
    ImGui::SliderFloat("brightness variation", &p.variation, 0.0f, 0.5f, "%.2f");
    ImGui::SliderFloat("leaf roundness", &p.leafRound, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("normal strength", &p.normalStrength, 0.0f, 4.0f, "%.2f");
    ImGui::SliderFloat("translucency", &p.translucency, 0.0f, 1.5f, "%.2f");
    ImGui::SliderFloat("ambient", &p.ambient, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("slice edge fade", &p.edgeFade, 0.0f, 0.9f, "%.2f");
    ImGui::SliderFloat("sway", &p.sway, 0.0f, 1.5f, "%.2f");
    ImGui::Separator();
    if (ImGui::Button("copy settings")) {
        const std::string d = describe();
        ImGui::SetClipboardText(d.c_str());
        std::printf("Trees settings: --trees %s\n", d.c_str());
    }
    ImGui::SameLine();
    ImGui::TextDisabled("(as a --trees string, to the clipboard and stdout)");
    ImGui::PopID();
}

namespace {
struct TreeField { const char* name; float* f; bool* b; };
std::vector<TreeField> treeFields(TreeParams& p) {
    return {{"on", nullptr, &p.on}, {"spacing", &p.spacing, nullptr}, {"density", &p.density, nullptr}, {"minCover", &p.minCover, nullptr},
            {"clearance", &p.clearance, nullptr}, {"size", &p.size, nullptr}, {"sizeVar", &p.sizeVar, nullptr},
            {"standScale", &p.standScale, nullptr}, {"clumping", &p.clumping, nullptr}, {"edgeWidth", &p.edgeWidth, nullptr},
            {"fringe", &p.fringe, nullptr}, {"singles", &p.singles, nullptr}, {"meshDist", &p.meshDist, nullptr}, {"opaqueFrom", &p.opaqueFrom, nullptr}, {"slice8Dist", &p.slice8Dist, nullptr},
            {"maxDist", &p.maxDist, nullptr}, {"slice4Dist", &p.slice4Dist, nullptr}, {"lodJitter", &p.lodJitter, nullptr}, {"leafR", &p.leafColor[0], nullptr},
            {"leafG", &p.leafColor[1], nullptr}, {"leafB", &p.leafColor[2], nullptr}, {"barkR", &p.barkColor[0], nullptr},
            {"barkG", &p.barkColor[1], nullptr}, {"barkB", &p.barkColor[2], nullptr}, {"sliceBrightness", &p.sliceBrightness, nullptr},
            {"variation", &p.variation, nullptr}, {"leafRound", &p.leafRound, nullptr}, {"normalStrength", &p.normalStrength, nullptr}, {"translucency", &p.translucency, nullptr},
            {"ambient", &p.ambient, nullptr}, {"edgeFade", &p.edgeFade, nullptr}, {"sway", &p.sway, nullptr},
            {"thinFrom", &p.thinFrom, nullptr}, {"farKeep", &p.farKeep, nullptr}, {"canopy", nullptr, &p.canopy},
            {"canopyHeight", &p.canopyHeight, nullptr}, {"canopyBrightness", &p.canopyBrightness, nullptr},
            {"crownSize", &p.crownSize, nullptr}, {"crownContrast", &p.crownContrast, nullptr}};
}
}  // namespace

bool Trees::set(const std::string& list) {
    auto fields = treeFields(p);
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
        for (const TreeField& f : fields)
            if (k == f.name) {
                if (f.f) *f.f = v;
                else *f.b = v != 0.0f;
                found = true;
            }
        if (!found) std::fprintf(stderr, "--trees: no parameter '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

std::string Trees::describe() const {
    TreeParams cur = p, def{};
    auto a = treeFields(cur), b = treeFields(def);
    std::string out;
    char buf[64];
    for (size_t i = 0; i < a.size(); ++i) {
        const float va = a[i].f ? *a[i].f : (*a[i].b ? 1.0f : 0.0f), vb = b[i].f ? *b[i].f : (*b[i].b ? 1.0f : 0.0f);
        if (va == vb) continue;
        std::snprintf(buf, sizeof buf, "%s%s=%g", out.empty() ? "" : ",", a[i].name, va);
        out += buf;
    }
    return out.empty() ? "on=1" : out;
}

}  // namespace rg
