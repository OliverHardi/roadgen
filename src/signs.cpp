#include "signs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>

#include "surface.hpp"

#ifndef RG_ASSET_DIR
#define RG_ASSET_DIR "assets"
#endif

namespace rg {

std::string signAtlasPng() { return std::string(RG_ASSET_DIR) + "/signs/atlas.png"; }

namespace {

// --- the atlas list (read once)

struct Pic {
    float u0, v0, u1, v1;  // in the atlas (v down)
    double aspect;         // height / width
};
const std::unordered_map<std::string, Pic>& atlas() {
    static const std::unordered_map<std::string, Pic> m = [] {
        std::unordered_map<std::string, Pic> r;
        const std::string path = std::string(RG_ASSET_DIR) + "/signs/atlas.txt";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) {
            std::fprintf(stderr, "signs: no %s (run sign_atlas): no signs\n", path.c_str());
            return r;
        }
        char line[256], name[128];
        int W = 0, H = 0;
        while (std::fgets(line, sizeof line, f)) {
            int x, y, w, h;
            if (line[0] == '#') {
                std::sscanf(line, "# sign x y w h (px in atlas.png, %d x %d", &W, &H);
                continue;
            }
            if (W > 0 && std::sscanf(line, "%127s %d %d %d %d", name, &x, &y, &w, &h) == 5)
                r[name] = Pic{(float)x / W, (float)y / H, (float)(x + w) / W, (float)(y + h) / H, (double)h / w};
        }
        std::fclose(f);
        return r;
    }();
    return m;
}
const Pic* pic(const std::string& name) {
    auto it = atlas().find(name);
    return it == atlas().end() ? nullptr : &it->second;
}

struct V3 {
    double x = 0, y = 0, z = 0;
};
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
P3 P(V3 a) { return {a.x, a.y, a.z}; }

const uint32_t kPost = col(118, 122, 118);

// Sizes (m) by road: conventional, expressway (highways), freeway (and its ramps).
enum Size { kConv, kExpr, kFwy };
struct SignType {
    const char* name;  // in the atlas (a speed's sign: name + "-" + mph)
    double width[3];   // its picture's width (a diamond: corner to corner)
};
constexpr double kD = 1.41421356;  // a diamond's corner to corner a side
const SignType kStop{"R1-1", {0.76, 0.91, 0.91}};
const SignType kStopAhead{"W3-1", {0.91 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kLimit{"R2-1", {0.61, 0.91, 1.22}};
const SignType kChevron{"W1-8", {0.46, 0.61, 0.91}};
const SignType kTurn{"W1-1", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kCurve{"W1-2", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kCurveSpeed{"W13-1P", {0.61, 0.61, 0.76}};
const SignType kExitSpeed{"W13-2", {0.91, 0.91, 0.91}};
const SignType kMerge{"W4-1", {0.91 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kBridgeIces{"W8-13", {0.91 * kD, 0.91 * kD, 1.22 * kD}};

struct Panel {
    const Pic* pic;
    double w;
    std::string name;
};

// Writes sign panels (SignVtx) and posts.
struct Out {
    Builder& B;
    std::vector<uint8_t>& panels;
    int lod;
    void vert(V3 p, float u, float v, V3 n) {
        SignVtx s{(float)(p.x - B.ox), (float)(p.y - B.oy), (float)p.z, (uint16_t)std::lround(u * 65535.0), (uint16_t)std::lround(v * 65535.0),
                  (int8_t)std::lround(n.x * 127), (int8_t)std::lround(n.y * 127), (int8_t)std::lround(n.z * 127), 0};
        const size_t k = panels.size();
        panels.resize(k + sizeof s);
        std::memcpy(panels.data() + k, &s, sizeof s);
    }
    // A panel centred at c, facing n (horizontal, toward its traffic), whose
    // right (as that traffic sees it) is u.
    void panel(V3 c, V3 u, V3 n, const Panel& p) {
        const double hw = 0.5 * p.w, hh = 0.5 * p.w * p.pic->aspect;
        const V3 up{0, 0, 1};
        const V3 tl = c + u * -hw + up * hh, tr = c + u * hw + up * hh, br = c + u * hw + up * -hh, bl = c + u * -hw + up * -hh;
        const Pic& q = *p.pic;
        vert(tl, q.u0, q.v0, n), vert(bl, q.u0, q.v1, n), vert(br, q.u1, q.v1, n);
        vert(tl, q.u0, q.v0, n), vert(br, q.u1, q.v1, n), vert(tr, q.u1, q.v0, n);
    }
    // A post from foot up to top; u, n: the panels' frame.
    void post(V3 foot, double top, V3 u, V3 n) {
        const double s = 0.035;
        const V3 t{foot.x, foot.y, top};
        if (lod > 0) {  // flat, in the panels' plane
            B.quad(P(foot + u * -s), P(foot + u * s), P(t + u * s), P(t + u * -s), kPost);
            return;
        }
        const V3 o[4] = {u * -s + n * -s, u * s + n * -s, u * s + n * s, u * -s + n * s};
        for (int k = 0; k < 4; ++k) B.quad(P(foot + o[k]), P(foot + o[(k + 1) % 4]), P(t + o[(k + 1) % 4]), P(t + o[k]), kPost);
    }
    // An assembly: a post at `at` (ground there: `ground`), its panels
    // stacked down from the top, the lowest one's bottom `bottom` m over
    // `edgeZ`, facing n. back: panels for the other way too, on the post's back (chevrons).
    void assembly(V2 at, double ground, double edgeZ, double bottom, V2 n2, const std::vector<Panel>& ps, const std::vector<Panel>& back = {}) {
        static const bool list = std::getenv("RG_SIGNS") != nullptr;  // (debugging: every sign built near, with where it faces)
        if (list && lod == 0) std::printf("sign %s at %.1f %.1f facing %.2f %.2f\n", ps[0].name.c_str(), at.x, at.y, n2.x, n2.y);
        const V3 n{n2.x, n2.y, 0}, u{-n2.y, n2.x, 0};  // (its traffic travels -n: on its right, u)
        double h = 0;
        for (const Panel& p : ps) h += p.w * p.pic->aspect + 0.05;
        double z = edgeZ + bottom + h - 0.05;  // the top
        const V3 foot{at.x, at.y, std::min(ground, edgeZ) - 0.6};
        post(foot, z - 0.08, u, n);
        const V3 base{at.x, at.y, 0};
        for (const Panel& p : ps) {
            const double ph = p.w * p.pic->aspect;
            panel(base + n * 0.045 + V3{0, 0, z - 0.5 * ph}, u, n, p);
            z -= ph + 0.05;
        }
        double zb = edgeZ + bottom + h - 0.05;
        for (const Panel& p : back) {
            const double ph = p.w * p.pic->aspect;
            panel(base + n * -0.045 + V3{0, 0, zb - 0.5 * ph}, u * -1.0, n * -1.0, p);
            zb -= ph + 0.05;
        }
    }
};

}  // namespace

void buildRoadSigns(const Road& r, const Terrain& T, const Earthworks& ew, const Stamp& st,
                    const std::vector<std::pair<double, double>>& ranges, const std::vector<GoreSpan>& spans, const std::vector<Gore>& gores,
                    const std::vector<IxLegGeom>& stops, Builder& B, std::vector<uint8_t>& panels, int lod) {
    if (lod >= 2 || r.pts.size() < 2 || atlas().empty()) return;
    Out out{B, panels, lod};
    const double sMax = (r.pts.size() - 1) * r.step;
    size_t i0, i1;
    drawRange(r, i0, i1);
    const Size size = r.roadClass == kFreeway || r.isRamp ? kFwy : r.roadClass == kHighway ? kExpr : kConv;
    const double bottom = r.roadClass == kFreeway && !r.isRamp ? 2.13 : 1.52;
    auto panelOf = [&](const SignType& t, const std::string& suffix = "") -> Panel {
        const std::string name = std::string(t.name) + suffix;
        return {pic(name), t.width[size], name};
    };
    auto sample = [&](double s) { return std::min(r.pts.size() - 1, (size_t)std::max(0.0, std::floor(s / r.step + 0.5))); };
    auto ground = [&](V2 p) {
        std::vector<float> hg{(float)T.height(p)}, fo{0.0f};
        applyStamp(st, ew, hg, fo, 1, 1, p.x, p.y, 1.0);
        return (double)hg[0];
    };
    // Side 0: right of +s (traffic travelling +s), 1: left (travelling -s).
    // Where a post stands at station s: lateral (+ left) and the edge's height.
    struct Spot {
        V2 at;
        double edgeZ;
        V2 t;  // +s
    };
    auto spot = [&](double s, int sd) {
        const Sta q = staAt(r, s);
        const double edge = sd == 0 ? -r.xs.pavedEdge(0, s) : r.xs.pavedEdge(1, s);
        const double out = (sd == 0 ? -1.0 : 1.0) * (kVergeWidth + 0.9);
        return Spot{q.p + q.n * (edge + out), q.z - q.bank * edge, V2{q.n.y, -q.n.x}};
    };
    // A station a sign may stand at on side sd.
    auto ok = [&](double s, int sd) {
        if (s < 0 || s > sMax) return false;
        bool in = false;
        for (auto [a, b] : ranges) in = in || (s > a + 5.0 && s < b - 5.0);
        if (!in) return false;
        for (const GoreSpan& g : spans)
            if (g.side == sd && s > g.s0 - 10.0 && s < g.s1 + 10.0) return false;
        const size_t a = sample(std::max(0.0, s - 15.0)), b = sample(std::min(sMax, s + 15.0));
        for (size_t i = a; i <= b; ++i) {
            if (r.kind[i] != kGround) return false;
            if (i >= i0 && i - i0 < st.pts.size() && (st.pts[i - i0].wall > 0 || st.pts[i - i0].abut)) return false;
        }
        return true;
    };
    std::vector<std::pair<double, int>> taken;  // (station, direction)
    // A sign assembly for traffic travelling dirn (0: +s, 1: -s), wanted at
    // station s, moved by `step` up to `tries` times to find room.
    auto place = [&](double s, int dirn, double step, int tries, const std::vector<Panel>& ps) {
        for (const Panel& p : ps)
            if (!p.pic) return false;
        for (int k = 0; k <= tries; ++k, s += step) {
            if (!ok(s, dirn)) continue;
            bool near = false;
            for (auto [s2, d2] : taken) near = near || (d2 == dirn && std::abs(s2 - s) < 30.0);
            if (near) continue;
            const Spot p = spot(s, dirn);
            const V2 n = dirn == 0 ? p.t * -1.0 : p.t;  // toward the traffic
            out.assembly(p.at, ground(p.at), p.edgeZ, bottom, n, ps);
            taken.push_back({s, dirn});
            return true;
        }
        return false;
    };
    const int lim = std::clamp((int)std::lround(r.designSpeed / 1.609344 / 5.0) * 5, 25, 70);
    // Stops, and stop ahead.
    for (const IxLegGeom& g : stops) {
        const Sta q = staAt(r, g.mouthStation);
        if (q.kind == kBridge) continue;
        const V2 left{-g.dir.y, g.dir.x};
        const V2 at = g.mouth + g.dir * 1.2 + left * (g.edgeL + kVergeWidth + 0.6);
        const double edgeZ = q.z - q.bank * dot(left, q.n) * g.edgeL;
        if (const Panel p = panelOf(kStop); p.pic) out.assembly(at, ground(at), edgeZ, 1.52, g.dir, {p});
        if (r.designSpeed >= 90.0f && !r.isRamp) {
            const bool alongS = dot(g.dir, V2{q.n.y, -q.n.x}) > 0;  // the leg leaves the junction toward +s: its traffic in travels -s
            if (alongS) place(g.mouthStation + 160.0, 1, -10.0, 6, {panelOf(kStopAhead)});
            else place(g.mouthStation - 160.0, 0, 10.0, 6, {panelOf(kStopAhead)});
        }
    }
    // Merges ahead (on the road an entrance ramp joins).
    for (const Gore& g : gores) {
        if (g.b != &r || g.yellow || !g.a || !g.a->branch[1].on) continue;
        const double aLen = (g.a->pts.size() - 1) * g.a->step;
        if (g.aTip < 0.5 * aLen) continue;  // (an exit)
        const double tip = g.a->branch[1].tip;
        const Panel p = panelOf(kMerge, g.bEdge == 1 ? "R" : "L");
        if (g.bSide == 0) place(tip - 200.0, 0, 10.0, 8, {p});
        else place(tip + 200.0, 1, -10.0, 8, {p});
    }
    // An exit ramp's speed, past its gore.
    if (r.isRamp) {
        double slow = 1e9;
        for (const Curve& c : r.align.curves) slow = std::min(slow, (double)c.speedKmh);
        const int mph = (int)std::floor(slow / 1.609344 / 5.0) * 5;
        for (const Gore& g : gores)
            if (g.a == &r && !g.yellow && r.branch[0].on && g.aTip < 0.5 * sMax && mph >= 20 && mph <= 55)
                place(std::max(g.aTip, g.aEnd) + 15.0, 0, 10.0, 6, {panelOf(kExitSpeed, "-" + std::to_string(mph))});
    }
    // Curves: their warning ahead, and chevrons round them.
    for (const Curve& c : r.align.curves) {
        const double lose = r.designSpeed - c.speedKmh;
        if (r.designSpeed <= 0 || lose < 16.0) continue;  // (10 mph)
        const int mph = std::max(10, (int)std::floor(c.speedKmh / 1.609344 / 5.0) * 5);
        const double ahead = std::clamp(30.0 + 0.9 * lose, 30.0, 120.0);
        for (int dirn = 0; dirn < 2; ++dirn) {
            if (dirn == 1 && r.isRamp) continue;
            const bool left = (c.sign > 0) == (dirn == 0);  // as its traffic meets it
            std::vector<Panel> ps{panelOf(mph <= 30 ? kTurn : kCurve, left ? "L" : "R")};
            if (mph <= 50) ps.push_back(panelOf(kCurveSpeed, "-" + std::to_string(mph)));
            if (dirn == 0) place(c.sStart - ahead, 0, 5.0, 6, ps);
            else place(c.sEnd + ahead, 1, -5.0, 6, ps);
        }
        // Chevrons on the outside, both ways back to back (one way on a ramp):
        // 40 ft apart at 15 mph and under, 80 to 30, 120 to 45, 160 to 60.
        const double gap = (mph <= 15 ? 40.0 : mph <= 30 ? 80.0 : mph <= 45 ? 120.0 : 160.0) * 0.3048;
        const int sd = c.sign > 0 ? 0 : 1;  // the outside
        const double a = c.sStart + 0.5 * c.spiralLength, b = c.sEnd - 0.5 * c.spiralLength;
        const int n = std::max(2, (int)std::floor((b - a) / gap) + 1);
        const double first = 0.5 * (a + b) - 0.5 * (n - 1) * gap;
        const Panel fwd = panelOf(kChevron, c.sign > 0 ? "L" : "R"), bwd = panelOf(kChevron, c.sign > 0 ? "R" : "L");
        if (!fwd.pic || !bwd.pic) continue;
        for (int k = 0; k < n; ++k) {
            const double s = first + k * gap;
            if (!ok(s, sd)) continue;
            const Spot p = spot(s, sd);
            // Traffic travelling +s sees the side-0 face; on side 1 that's the back.
            const V2 nf = p.t * -1.0;  // toward +s traffic
            if (r.isRamp) out.assembly(p.at, ground(p.at), p.edgeZ, 1.22, nf, {fwd});
            else out.assembly(p.at, ground(p.at), p.edgeZ, 1.22, nf, {fwd}, {bwd});
        }
    }
    // Bridges ahead.
    if (!r.isRamp) {
        double lastEnd = -1e9;
        for (size_t i = 0; i < r.kind.size();) {
            if (r.kind[i] != kBridge) {
                ++i;
                continue;
            }
            size_t j = i;
            while (j + 1 < r.kind.size() && r.kind[j + 1] == kBridge) ++j;
            const double s0 = i * r.step, s1 = j * r.step;
            if (s1 - s0 >= 30.0) {
                if (s0 - lastEnd > 600.0) place(s0 - 150.0, 0, 10.0, 9, {panelOf(kBridgeIces)});
                // (the other way: unless the next bridge is close past it)
                size_t k = j + 1;
                while (k < r.kind.size() && r.kind[k] != kBridge) ++k;
                if (k >= r.kind.size() || k * r.step - s1 > 600.0) place(s1 + 150.0, 1, -10.0, 9, {panelOf(kBridgeIces)});
                lastEnd = s1;
            }
            i = j + 1;
        }
    }
    // Speed limits: past each junction (each drawn range's start, for
    // traffic leaving it) and every 3 km.
    if (!r.isRamp && r.designSpeed > 0) {
        const Panel p = panelOf(kLimit, "-" + std::to_string(lim));
        for (auto [a, b] : ranges) {
            for (double s = a + 60.0; s < b - 60.0; s += 3000.0) place(s, 0, 10.0, 10, {p});
            for (double s = b - 60.0; s > a + 60.0; s -= 3000.0) place(s, 1, -10.0, 10, {p});
        }
    }
}

}  // namespace rg
