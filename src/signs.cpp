#include "signs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>

#include "props.hpp"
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
const SignType kExitGore{"E5-1", {1.22, 1.22, 1.22}};
const SignType kYield{"R1-2", {0.91, 1.22, 1.22}};
const SignType kDoNotEnter{"R5-1", {0.76, 0.91, 0.91}};
const SignType kWrongWay{"R5-1a", {0.91, 0.91, 1.07}};
const SignType kCrossroad{"W2-1", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kSideRoad{"W2-2", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kRoundabout{"W2-6", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kSignalAhead{"W3-3", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kLaneEnds{"W4-2", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kDividedBegins{"W6-1", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kDividedEnds{"W6-2", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kReverseTurn{"W1-3", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kReverseCurve{"W1-4", {0.76 * kD, 0.91 * kD, 1.22 * kD}};
const SignType kDeer{"W11-3", {0.76 * kD, 0.91 * kD, 1.22 * kD}};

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
    std::vector<Prop>* props = nullptr;  // set: each assembly a prop (props.hpp) instead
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
        B.solid({foot.x, foot.y, foot.z}, {foot.x, foot.y, foot.z}, 2 * s, top - foot.z);
    }
    // An assembly: a post at `at` (ground there: `ground`), its panels
    // stacked down from the top, the lowest one's bottom `bottom` m over
    // `edgeZ`, facing n. back: panels for the other way too, on the post's back (chevrons).
    void assembly(V2 at, double ground, double edgeZ, double bottom, V2 n2, const std::vector<Panel>& ps, const std::vector<Panel>& back = {}) {
        static const bool list = std::getenv("RG_SIGNS") != nullptr;  // (debugging: every sign built near, with where it faces)
        if (list && lod == 0) std::printf("sign %s at %.1f %.1f facing %.2f %.2f\n", ps[0].name.c_str(), at.x, at.y, n2.x, n2.y);
        if (props) {  // built in its own frame (facing its y), from its foot; its collision a post and a board
            Prop pr;
            const double F = std::min(ground, edgeZ) - 0.6;
            pr.x = at.x, pr.y = at.y, pr.z = F, pr.yaw = std::atan2(-n2.x, n2.y);
            Builder PB{pr.verts, 0, 0};
            Out o{PB, pr.panels, lod};
            o.assembly(V2{0, 0}, ground - F, edgeZ - F, bottom, V2{0, 1}, ps, back);
            float top = 0, lo[3] = {1e9f, 1e9f, 1e9f}, hi[3] = {-1e9f, -1e9f, -1e9f};
            for (size_t k = 0; k + kVtxBytes <= pr.verts.size(); k += kVtxBytes) {
                float v[3];
                std::memcpy(v, pr.verts.data() + k, 12);
                top = std::max(top, v[2]);
            }
            for (size_t k = 0; k + sizeof(SignVtx) <= pr.panels.size(); k += sizeof(SignVtx)) {
                SignVtx v;
                std::memcpy(&v, pr.panels.data() + k, sizeof v);
                const float q[3] = {v.x, v.y, v.z};
                for (int c = 0; c < 3; ++c) lo[c] = std::min(lo[c], q[c]), hi[c] = std::max(hi[c], q[c]);
            }
            const float g = (float)(ground - F);
            pr.base = g;
            pr.boxes.push_back({{0, 0, 0.5f * (g + top)}, {0.035f, 0.035f, 0.5f * (top - g)}, 12.0f});
            if (lo[0] < hi[0]) {
                const float area = (hi[0] - lo[0]) * (hi[2] - lo[2]);
                pr.boxes.push_back({{0.5f * (lo[0] + hi[0]), 0.5f * (lo[1] + hi[1]), 0.5f * (lo[2] + hi[2])},
                                    {0.5f * (hi[0] - lo[0]), std::max(0.015f, 0.5f * (hi[1] - lo[1])), 0.5f * (hi[2] - lo[2])},
                                    std::max(3.0f, 8.0f * area)});
            }
            props->push_back(std::move(pr));
            return;
        }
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

// --- guide signs (freeway exits): laid out from the atlas's pieces

// The glyphs' boxes (as tools/sign_atlas.cpp makes them): kGlyphBox px tall,
// the baseline kGlyphPad px up, capitals kGlyphCap px tall.
constexpr double kGlyphBox = 128, kGlyphCap = 90, kGlyphPad = 19;
const uint32_t kSteel = col(150, 152, 150);

// What a guide sign shows: a tab with the exit's number on top, the route's
// shield and its directions, then a line (the distance) or the exit arrow.
struct Guide {
    std::string tab;
    RouteMark route;
    std::string line;  // "1 MILE", "\x01 MILE" (half)
    int arrow = 0;     // 1: up right, -1: up left
    bool tabLeft = false;
};
// Sizes (m): MUTCD freeway guide signs, about.
constexpr double kCapMain = 0.34, kCapSmall = 0.30, kShield = 0.95, kMargin = 0.35, kTabH = 0.62, kArrow = 0.8;

const Pic* glyph(char c, bool black) {
    if (c == '\x01') return pic("g:half");
    return pic(std::string(black ? "k:" : "g:") + c);
}
double textWidth(const std::string& t, double cap, bool black = false) {
    double w = 0;
    for (char c : t) {
        if (c == ' ') { w += 0.42 * cap; continue; }
        if (const Pic* g = glyph(c, black)) w += cap * kGlyphBox / kGlyphCap / g->aspect;
    }
    return w;
}
double shieldW(const RouteMark& m) {
    const Pic* p = pic(m.kind == 0 ? "M1-1" : m.kind == 1 ? "M1-4" : "M1-5");
    return p ? kShield / p->aspect : kShield;
}
struct GuideSize { double w, h, tabW; };
GuideSize measure(const Guide& g) {
    double row1 = 0;
    if (g.route.kind >= 0) {
        row1 = shieldW(g.route);
        double dw = 0;
        for (const std::string& d : g.route.dirs) dw = std::max(dw, textWidth(d, kCapSmall));
        if (dw > 0) row1 += 0.3 + dw;
    } else row1 = textWidth("EXIT", kCapMain);
    const double row2 = g.arrow ? kArrow : textWidth(g.line, kCapSmall);
    const double w = std::max(2.6, std::max(row1, row2) + 2 * kMargin);
    const double h = 0.3 + kShield + 0.3 + (g.arrow ? kArrow : kCapSmall) + 0.3;
    return {w, h, textWidth(g.tab, kCapSmall) + 0.55};
}

// Draws it onto the plane at c (u: right, as its traffic sees it; n: toward it).
struct GuideOut {
    std::vector<uint8_t>& panels;
    const Builder& B;
    V3 c, u, n;
    void vert(double x, double y, double d, float s, float t) {
        const V3 p = c + u * x + V3{0, 0, y} + n * d;
        SignVtx v{(float)(p.x - B.ox), (float)(p.y - B.oy), (float)p.z, (uint16_t)std::lround(s * 65535.0), (uint16_t)std::lround(t * 65535.0),
                  (int8_t)std::lround(n.x * 127), (int8_t)std::lround(n.y * 127), (int8_t)std::lround(n.z * 127), 0};
        const size_t k = panels.size();
        panels.resize(k + sizeof v);
        std::memcpy(panels.data() + k, &v, sizeof v);
    }
    void quad(double x0, double y0, double x1, double y1, double d, float s0, float t0, float s1, float t1) {  // (t0: the top)
        vert(x0, y1, d, s0, t0), vert(x0, y0, d, s0, t1), vert(x1, y0, d, s1, t1);
        vert(x0, y1, d, s0, t0), vert(x1, y0, d, s1, t1), vert(x1, y1, d, s1, t0);
    }
    void pic(const Pic& p, double x0, double y0, double x1, double y1, double d) { quad(x0, y0, x1, y1, d, p.u0, p.v0, p.u1, p.v1); }
    // The green panel, 9-slice: its corners 0.3 m.
    void panel(double x0, double y0, double x1, double y1, double d) {
        const Pic* g = rg::pic("guide");
        if (!g) return;
        const double k = 0.3;
        const double xs[4] = {x0, x0 + k, x1 - k, x1}, ys[4] = {y1, y1 - k, y0 + k, y0};
        const float du = 0.25f * (g->u1 - g->u0), dv = 0.25f * (g->v1 - g->v0);
        const float us[4] = {g->u0, g->u0 + du, g->u1 - du, g->u1}, vs[4] = {g->v0, g->v0 + dv, g->v1 - dv, g->v1};
        for (int j = 0; j < 3; ++j)
            for (int i = 0; i < 3; ++i) quad(xs[i], ys[j + 1], xs[i + 1], ys[j], d, us[i], vs[j], us[i + 1], vs[j + 1]);
    }
    double text(const std::string& t, double x, double base, double cap, double d, bool black = false) {
        const double h = cap * kGlyphBox / kGlyphCap, y0 = base - cap * kGlyphPad / kGlyphCap;
        for (char ch : t) {
            if (ch == ' ') { x += 0.42 * cap; continue; }
            const Pic* g = glyph(ch, black);
            if (!g) continue;
            const double w = h / g->aspect;
            pic(*g, x, y0, x + w, y0 + h, d);
            x += w;
        }
        return x;
    }
    // The sign, its panel's middle at c.
    void draw(const Guide& g, const GuideSize& z) {
        const double hw = 0.5 * z.w, hh = 0.5 * z.h;
        panel(-hw, -hh, hw, hh, 0.0);
        // The tab, on top at the exit's side (behind the panel's edge).
        const double tx0 = g.tabLeft ? -hw : hw - z.tabW, tx1 = tx0 + z.tabW, ty0 = hh - 0.1, ty1 = ty0 + kTabH;
        panel(tx0, ty0, tx1, ty1, -0.006);
        text(g.tab, tx0 + 0.275, ty0 + 0.1 + 0.5 * (kTabH - 0.1 - kCapSmall), kCapSmall, 0.006);
        // Row 1: the shield and the directions (or EXIT), centred.
        const double r1 = hh - 0.3 - 0.5 * kShield;  // (its middle)
        if (g.route.kind >= 0) {
            double dw = 0;
            for (const std::string& d : g.route.dirs) dw = std::max(dw, textWidth(d, kCapSmall));
            const double sw = shieldW(g.route), total = sw + (dw > 0 ? 0.3 + dw : 0.0), x0 = -0.5 * total;
            if (const Pic* sp = rg::pic(g.route.kind == 0 ? "M1-1" : g.route.kind == 1 ? "M1-4" : "M1-5")) pic(*sp, x0, r1 - 0.5 * kShield, x0 + sw, r1 + 0.5 * kShield, 0.01);
            const std::string num = std::to_string(g.route.number);
            const bool black = g.route.kind != 0;
            double cap = g.route.kind == 0 ? 0.32 : 0.36;
            cap = std::min(cap, cap * 0.72 * sw / std::max(1e-3, textWidth(num, cap, black)));
            const double nw = textWidth(num, cap, black), ny = g.route.kind == 0 ? r1 - 0.08 - 0.5 * cap : r1 - 0.03 - 0.5 * cap;
            text(num, x0 + 0.5 * sw - 0.5 * nw, ny, cap, 0.016, black);
            const size_t nd = g.route.dirs.size();
            for (size_t k = 0; k < nd; ++k) {
                const double base = r1 + (0.5 * (double)(nd - 1) - (double)k) * 0.48 - 0.5 * kCapSmall;
                text(g.route.dirs[k], x0 + sw + 0.3, base, kCapSmall, 0.01);
            }
        } else {
            text("EXIT", -0.5 * textWidth("EXIT", kCapMain), r1 - 0.5 * kCapMain, kCapMain, 0.01);
        }
        // Row 2: the distance, or the arrow at the exit's side.
        const double r2 = -hh + 0.3;  // (its bottom)
        if (g.arrow) {
            if (const Pic* a = rg::pic(g.arrow > 0 ? "arrow-R" : "arrow-L")) {
                const double x0 = g.arrow > 0 ? hw - kMargin - kArrow : -hw + kMargin;
                pic(*a, x0, r2, x0 + kArrow, r2 + kArrow, 0.01);
            }
        } else {
            text(g.line, -0.5 * textWidth(g.line, kCapSmall), r2, kCapSmall, 0.01);
        }
    }
};

// A square beam from a to b, `half` wide either way of its axis.
void beam(Builder& B, V3 a, V3 b, double half, uint32_t c) {
    const V3 d{b.x - a.x, b.y - a.y, b.z - a.z};
    const double L = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    if (L < 1e-6) return;
    const V3 ax = d * (1.0 / L);
    V3 p = std::abs(ax.z) < 0.9 ? V3{0, 0, 1} : V3{1, 0, 0};
    V3 s{ax.y * p.z - ax.z * p.y, ax.z * p.x - ax.x * p.z, ax.x * p.y - ax.y * p.x};
    const double sl = std::sqrt(s.x * s.x + s.y * s.y + s.z * s.z);
    s = s * (1.0 / sl);
    const V3 t{ax.y * s.z - ax.z * s.y, ax.z * s.x - ax.x * s.z, ax.x * s.y - ax.y * s.x};
    const V3 o[4] = {s * half + t * half, s * -half + t * half, s * -half + t * -half, s * half + t * -half};
    for (int k = 0; k < 4; ++k) B.quad(P(a + o[k]), P(a + o[(k + 1) % 4]), P(b + o[(k + 1) % 4]), P(b + o[k]), c);
    B.quad(P(b + o[0]), P(b + o[1]), P(b + o[2]), P(b + o[3]), c);
}

}  // namespace

void buildRoadSigns(const Road& r, const Terrain& T, const Earthworks& ew, const Stamp& st,
                    const std::vector<std::pair<double, double>>& ranges, const std::vector<GoreSpan>& spans, const std::vector<Gore>& gores,
                    const std::vector<SignLeg>& legs, const std::vector<ExitSign>& exits, Builder& B, std::vector<uint8_t>& panels, int lod,
                    std::vector<Prop>* props) {
    if (lod >= 2 || r.pts.size() < 2 || atlas().empty()) return;
    Out out{B, panels, lod, lod == 0 ? props : nullptr};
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
    // Junction legs. A leg leaving its junction toward +s: traffic coming in travels -s.
    auto alongS = [&](const IxLegGeom& g) { const Sta q = staAt(r, g.mouthStation); return dot(g.dir, V2{q.n.y, -q.n.x}) > 0; };
    // A post `along` m out of a leg's mouth (away from the junction), left or right of the leg's direction, facing n.
    auto legPost = [&](const IxLegGeom& g, double along, bool leftOfDir, V2 n, const std::vector<Panel>& ps) {
        for (const Panel& p : ps)
            if (!p.pic) return;
        const bool up = alongS(g);
        const double s = g.mouthStation + (up ? along : -along);
        if (s < 0 || s > sMax) return;
        const Sta q = staAt(r, s);
        if (q.kind != kGround) return;
        const bool leftOfS = leftOfDir == up;
        const double edge = leftOfS ? r.xs.pavedEdge(1, s) : -r.xs.pavedEdge(0, s);
        const V2 at = q.p + q.n * (edge + (leftOfS ? 1.0 : -1.0) * (kVergeWidth + 0.6));
        out.assembly(at, ground(at), q.z - q.bank * edge, 1.52, n, ps);
    };
    // A sign `d` m before the junction for the traffic coming in on a leg.
    auto before = [&](const IxLegGeom& g, double d, const std::vector<Panel>& ps) {
        if (alongS(g)) place(g.mouthStation + d, 1, -10.0, 6, ps);
        else place(g.mouthStation - d, 0, 10.0, 6, ps);
    };
    for (const SignLeg& l : legs) {
        const IxLegGeom& g = l.g;
        if (r.isRamp && g.oneWay == 1) {  // an exit ramp's end: against going up it from the junction
            const V2 n = g.dir * -1.0;
            for (bool lt : {true, false}) {
                legPost(g, 4.0, lt, n, {panelOf(kDoNotEnter)});
                legPost(g, 50.0, lt, n, {panelOf(kWrongWay)});
            }
        }
        if (g.oneWay == 2) continue;  // (no traffic comes in)
        if (l.control == kCtlStop && g.stop) {
            legPost(g, 1.2, true, g.dir, {panelOf(kStop)});
            if (r.designSpeed >= 90.0f && !r.isRamp) before(g, 160.0, {panelOf(kStopAhead)});
        } else if (l.family == kIxRoundabout) {
            legPost(g, 1.2, true, g.dir, {panelOf(kYield)});
            before(g, 150.0, {panelOf(kRoundabout)});
        } else if (l.control == kCtlSignals) {
            before(g, 150.0, {panelOf(kSignalAhead)});
        } else if (r.designSpeed >= 90.0f && !r.isRamp && !l.others.empty()) {  // carrying on through: the road(s) joining it
            if (l.family == kIxCross || l.others.size() >= 2) before(g, 150.0, {panelOf(kCrossroad)});
            else {
                const V2 h = g.dir * -1.0, m = l.others[0];
                before(g, 150.0, {panelOf(kSideRoad, h.x * m.y - h.y * m.x > 0 ? "L" : "R")});
            }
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
    // An exit ramp's gore sign, where it has parted from the carriageway
    // (in the gore, facing the traffic coming up to it), and its speed past the gore.
    if (r.isRamp && r.branch[0].on)
        for (const Gore& g : gores) {
            if (g.a != &r || g.yellow || g.aTip > 0.5 * sMax) continue;
            const double s = std::max(g.aTip, g.aEnd) + 8.0;
            if (s > sMax || r.kind[sample(s)] != kGround) continue;
            const Sta q = staAt(r, s);
            const double lat = g.aEdge == 0 ? edgeLat(r, 0, 0, s) + 2.5 : edgeLat(r, 0, 1, s) - 2.5;
            const V2 at = q.p + q.n * lat;
            if (const Panel p = panelOf(kExitGore, g.bEdge == 1 ? "R" : "L"); p.pic)
                out.assembly(at, ground(at), q.z - q.bank * lat, 2.13, V2{-q.n.y, q.n.x}, {p});
        }
    if (r.isRamp) {
        double slow = 1e9;
        for (const Curve& c : r.align.curves) slow = std::min(slow, (double)c.speedKmh);
        const int mph = (int)std::floor(slow / 1.609344 / 5.0) * 5;
        for (const Gore& g : gores)
            if (g.a == &r && !g.yellow && r.branch[0].on && g.aTip < 0.5 * sMax && mph >= 20 && mph <= 55)
                place(std::max(g.aTip, g.aEnd) + 15.0, 0, 10.0, 6, {panelOf(kExitSpeed, "-" + std::to_string(mph))});
    }
    // A freeway's exits: guide signs 1 mile and 1/2 mile ahead beside the
    // road (the exit's side: right), and over the exit lane before the gore.
    if (r.roadClass == kFreeway && !r.isRamp)
        for (const ExitSign& e : exits) {
            const int dirn = e.side;
            const double fwd = dirn == 0 ? 1.0 : -1.0;  // (travel along s)
            Guide g;
            g.tab = "EXIT " + e.number, g.route = e.route, g.tabLeft = e.left;
            // Beside the road, on two posts, its near edge 2.5 m out from the paved edge.
            for (const auto& [d, line] : {std::pair<double, const char*>{1609.344, "1 MILE"}, {804.672, "\x01 MILE"}}) {
                g.line = line, g.arrow = 0;
                const GuideSize z = measure(g);
                for (int k = 0; k < 8; ++k) {
                    const double s = e.tip - fwd * (d - 15.0 * k);
                    if (!ok(s, dirn)) continue;
                    bool near = false;
                    for (auto [s2, d2] : taken) near = near || (d2 == dirn && std::abs(s2 - s) < 40.0);
                    if (near) continue;
                    const Sta q = staAt(r, s);
                    const double edge = dirn == 0 ? -r.xs.pavedEdge(0, s) : r.xs.pavedEdge(1, s), out = dirn == 0 ? -1.0 : 1.0;
                    const double lat = edge + out * (kVergeWidth + 1.5 + 0.5 * z.w);
                    const V2 at = q.p + q.n * lat, t{q.n.y, -q.n.x};
                    const V2 n2 = dirn == 0 ? t * -1.0 : t;
                    const V3 n{n2.x, n2.y, 0}, u{-n2.y, n2.x, 0};
                    const double edgeZ = q.z - q.bank * edge, bottom = edgeZ + 2.13, zc = bottom + 0.5 * z.h;
                    for (double side : {-1.0, 1.0}) {
                        const V2 pp = at + V2{u.x, u.y} * (side * 0.3 * z.w) - n2 * 0.12;
                        const double gz = std::min(ground(pp), edgeZ);
                        beam(B, V3{pp.x, pp.y, gz - 0.6}, V3{pp.x, pp.y, zc + 0.35 * z.h}, 0.09, kSteel);
                        if (lod == 0) B.solid({pp.x, pp.y, gz - 0.6}, {pp.x, pp.y, gz - 0.6}, 0.18, zc + 0.35 * z.h - gz + 0.6);
                    }
                    GuideOut go{panels, B, V3{at.x, at.y, zc}, u, n};
                    go.draw(g, z);
                    taken.push_back({s, dirn});
                    break;
                }
            }
            // Overhead, on a gantry spanning the carriageway (a box truss from
            // the median's verge to the outer one, on a latticed frame each
            // end), the sign over the exit lane (the outermost, then the
            // deceleration lane) 120 m before the gore: right-hand exits.
            if (!e.left) {
                g.line.clear(), g.arrow = 1;
                const GuideSize z = measure(g);
                for (int k = 0; k < 6; ++k) {
                    const double s = e.tip - fwd * (120.0 + (k % 2 ? 1 : -1) * 15.0 * ((k + 1) / 2));
                    if (!ok(s, dirn)) continue;
                    const Sta q = staAt(r, s);
                    const double laneEdge = edgeLat(r, dirn, 1, s), in = -edgeOut(dirn, 1), lw = r.xs.laneWidth();
                    const double laneMid = laneEdge + in * 0.5 * lw;
                    const double edge = dirn == 0 ? -r.xs.pavedEdge(0, s) : r.xs.pavedEdge(1, s), out = dirn == 0 ? -1.0 : 1.0;
                    const double outerLat = edge + out * (kVergeWidth + 1.2);
                    const double innerLat = edgeLat(r, dirn, 0, s) + edgeOut(dirn, 0) * (edgeShoulder(r, dirn, 0, s) + 1.2);
                    const V2 t{q.n.y, -q.n.x}, n2 = dirn == 0 ? t * -1.0 : t;
                    const V3 n{n2.x, n2.y, 0}, u{-n2.y, n2.x, 0};
                    const double zLane = surfaceZ(r, s, laneMid), bottom = zLane + 5.5, zc = bottom + 0.5 * z.h;
                    const V2 c2 = q.p + q.n * laneMid;
                    // The truss: 1.6 m tall, 1 m deep, behind the sign; four chords, laced.
                    constexpr double kTH = 0.8, kTD = 0.5, kBay = 1.6;
                    const V2 back = n2 * -(kTD + 0.25);  // (its middle, from the sign's face)
                    auto at = [&](double lat, double d, double h) {
                        const V2 p = q.p + q.n * lat + back + n2 * d;
                        return V3{p.x, p.y, zc + h};
                    };
                    for (double d : {-kTD, kTD})
                        for (double h : {-kTH, kTH}) beam(B, at(outerLat, d, h), at(innerLat, d, h), 0.07, kSteel);
                    const double span = std::abs(outerLat - innerLat), dir = innerLat > outerLat ? 1.0 : -1.0;
                    const int bays = std::max(1, (int)std::lround(span / kBay));
                    for (int b = 0; b < bays; ++b) {
                        const double l0 = outerLat + dir * span * b / bays, l1 = outerLat + dir * span * (b + 1) / bays;
                        for (double d : {-kTD, kTD}) {  // front and back faces: a zigzag
                            beam(B, at(l0, d, b % 2 ? kTH : -kTH), at(l1, d, b % 2 ? -kTH : kTH), 0.035, kSteel);
                            beam(B, at(l1, d, -kTH), at(l1, d, kTH), 0.035, kSteel);
                        }
                        beam(B, at(l0, -kTD, kTH), at(l1, kTD, kTH), 0.035, kSteel);  // (and across the top)
                        beam(B, at(l1, -kTD, kTH), at(l1, kTD, kTH), 0.035, kSteel);
                        beam(B, at(l1, -kTD, -kTH), at(l1, kTD, -kTH), 0.035, kSteel);
                    }
                    // Each end: two posts (front, back) on footings, up to the top chord, laced between.
                    for (double lat : {outerLat, innerLat}) {
                        const V2 base = q.p + q.n * lat + back;
                        const double gz = std::min(ground(base), surfaceZ(r, s, lat)), top = zc + kTH + 0.1;
                        beam(B, V3{base.x, base.y, gz - 0.8}, V3{base.x, base.y, gz + 0.3}, 0.75, col(160, 158, 150));
                        if (lod == 0) B.solid({base.x, base.y, gz - 0.8}, {base.x, base.y, gz - 0.8}, 1.5, top - gz + 0.8);  // (solid: the end, footing to chord)
                        for (double d : {-kTD, kTD}) {
                            const V2 p = base + n2 * d;
                            beam(B, V3{p.x, p.y, gz}, V3{p.x, p.y, top}, 0.12, kSteel);
                        }
                        const V2 pf = base + n2 * -kTD, pb = base + n2 * kTD;
                        const int rungs = std::max(2, (int)std::lround((top - gz) / 1.2));
                        for (int k2 = 0; k2 < rungs; ++k2) {
                            const double z0 = gz + 0.4 + (top - gz - 0.4) * k2 / rungs, z1 = gz + 0.4 + (top - gz - 0.4) * (k2 + 1) / rungs;
                            beam(B, V3{pf.x, pf.y, z1}, V3{pb.x, pb.y, z1}, 0.04, kSteel);
                            beam(B, k2 % 2 ? V3{pf.x, pf.y, z0} : V3{pb.x, pb.y, z0}, k2 % 2 ? V3{pb.x, pb.y, z1} : V3{pf.x, pf.y, z1}, 0.03, kSteel);
                        }
                    }
                    GuideOut go{panels, B, V3{c2.x, c2.y, zc}, u, n};
                    go.draw(g, z);
                    break;
                }
            }
        }
    // Curves: their warning ahead, and chevrons round them. Two tight
    // curves one way then the other, less than 600 ft apart: one reverse
    // turn / curve sign ahead of the pair (the slower one's speed), each way.
    const std::vector<Curve>& cv = r.align.curves;
    auto tight = [&](size_t i) { return r.designSpeed > 0 && r.designSpeed - cv[i].speedKmh >= 16.0; };  // (10 mph)
    auto mphOf = [&](double kmh) { return std::max(10, (int)std::floor(kmh / 1.609344 / 5.0) * 5); };
    std::vector<bool> pairNext(cv.size(), false);  // curve i and i + 1 a reverse pair
    for (size_t i = 0; i + 1 < cv.size(); ++i)
        pairNext[i] = tight(i) && tight(i + 1) && cv[i].sign * cv[i + 1].sign < 0 && cv[i + 1].sStart - cv[i].sEnd < 183.0 && (i == 0 || !pairNext[i - 1]);
    for (size_t ci = 0; ci < cv.size(); ++ci) {
        const Curve& c = cv[ci];
        if (!tight(ci)) continue;
        const double lose = r.designSpeed - c.speedKmh;
        const int mph = mphOf(c.speedKmh);
        const double ahead = std::clamp(30.0 + 0.9 * lose, 30.0, 120.0);
        for (int dirn = 0; dirn < 2; ++dirn) {
            if (dirn == 1 && r.isRamp) continue;
            // Met first of a pair (+s: its first; -s: its second), or second (none).
            const bool first = dirn == 0 ? pairNext[ci] : ci > 0 && pairNext[ci - 1];
            const bool second = dirn == 0 ? ci > 0 && pairNext[ci - 1] : pairNext[ci];
            if (second) continue;
            const int m = first ? mphOf(std::min(c.speedKmh, cv[dirn == 0 ? ci + 1 : ci - 1].speedKmh)) : mph;
            const bool left = (c.sign > 0) == (dirn == 0);  // as its traffic meets it
            std::vector<Panel> ps{panelOf(first ? (m <= 30 ? kReverseTurn : kReverseCurve) : (m <= 30 ? kTurn : kCurve), left ? "L" : "R")};
            if (m <= 50) ps.push_back(panelOf(kCurveSpeed, "-" + std::to_string(m)));
            if (dirn == 0) place(c.sStart - ahead, 0, 5.0, 6, ps);
            else place(c.sEnd + ahead, 1, -5.0, 6, ps);
        }
        // Chevrons on the outside, both ways back to back (one way on a ramp):
        // twice as dense as MUTCD's 40 ft apart at 15 mph and under, 80 to 30, 120 to 45, 160 to 60.
        const double gap = (mph <= 15 ? 40.0 : mph <= 30 ? 80.0 : mph <= 45 ? 120.0 : 160.0) * 0.3048 * 0.5;  // (twice as dense)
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
    // Lanes ending, and medians opening and closing (scanned every 10 m), each way.
    if (!r.isRamp && sMax > 20.0) {
        const double h = 10.0;
        const bool div = r.xs.divided();
        for (double s = 0; s + h <= sMax; s += h) {
            // +s traffic, from s to s + h; -s traffic, from s + h to s.
            if (r.xs.lanesAt(0, s + h) < r.xs.lanesAt(0, s)) place(s - 150.0, 0, 10.0, 6, {panelOf(kLaneEnds, "R")});
            if (r.xs.lanesAt(1, s) < r.xs.lanesAt(1, s + h)) place(s + h + 150.0, 1, -10.0, 6, {panelOf(kLaneEnds, "R")});
            if (div) {
                const bool a = r.xs.median(s) >= 0.5, b = r.xs.median(s + h) >= 0.5;
                if (a != b) {
                    place(s - 120.0, 0, 10.0, 6, {panelOf(b ? kDividedBegins : kDividedEnds)});
                    place(s + h + 120.0, 1, -10.0, 6, {panelOf(a ? kDividedBegins : kDividedEnds)});
                }
            }
        }
    }
    // Deer: now and then (a quarter of every 1.2 km) on a country road in the woods.
    if (r.roadClass == kCountry && !r.isRamp && !r.lane) {
        const uint64_t kh = EdgeKeyHash()(r.key);
        for (int k = 0; (k + 0.5) * 1200.0 < sMax; ++k) {
            const double s = (k + 0.5) * 1200.0;
            if (hashCombine(kh, (uint64_t)k + 0xDEE5) % 4 != 0) continue;
            const V2 p = r.pts[sample(s)];
            if (T.countryside(p.x, p.y) < 0.6) continue;
            place(s, 0, 10.0, 6, {panelOf(kDeer)});
            place(s + 150.0, 1, 10.0, 6, {panelOf(kDeer)});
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
