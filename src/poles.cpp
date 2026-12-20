#include "poles.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "network.hpp"
#include "trees.hpp"
#include "surface.hpp"

namespace rg {

namespace {

struct V3 {
    double x = 0, y = 0, z = 0;
};
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
V3 cross3(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
double len3(V3 a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
V3 norm3(V3 a) {
    const double l = len3(a);
    return l > 1e-12 ? a * (1.0 / l) : V3{0, 0, 1};
}
P3 P(V3 a) { return {a.x, a.y, a.z}; }
V3 flat(V2 a) { return {a.x, a.y, 0}; }
const V3 kUp{0, 0, 1};

uint64_t roadHash(const Road& r) { return mix64(EdgeKeyHash{}(r.key) ^ 0x9013E5A1ull); }
double frac(uint64_t h, int shift) { return (double)((h >> shift) & 0xffff) / 65536.0; }

// The ground at p with the road's earthworks (its stamp) on it.
double groundAt(const Stamp& st, const Earthworks& ew, const Terrain& T, V2 p) {
    std::vector<float> h{(float)T.height(p)}, f{0.0f};
    applyStamp(st, ew, h, f, 1, 1, p.x, p.y, 1.0);
    return h[0];
}

// Least clearance (distance less half width) from p to the roads near it,
// looking no further than `upTo` past any road's half width.
// (A bridge counts kBridgeRoom wider: its piers and abutments.)
constexpr double kBridgeRoom = 6.0;
bool bridgeAt(const NearRoad& n, size_t i) {
    return i < n.kind.size() && (n.kind[i] == kBridge || (i + 1 < n.kind.size() && n.kind[i + 1] == kBridge));
}
double clearance(const std::vector<NearRoad>& near, V2 p, double upTo) {
    double best = 1e30;
    for (const NearRoad& n : near) {
        if (!n.box.expanded(n.hw + kBridgeRoom + upTo).contains(p)) continue;
        for (size_t i = 0; i + 1 < n.pts.size(); ++i) {
            const V2 a = n.pts[i], b = n.pts[i + 1];
            const double hw = n.hw + (bridgeAt(n, i) ? kBridgeRoom : 0.0), lo = hw + upTo;
            if (std::min(a.x, b.x) - lo > p.x || std::max(a.x, b.x) + lo < p.x || std::min(a.y, b.y) - lo > p.y ||
                std::max(a.y, b.y) + lo < p.y)
                continue;
            best = std::min(best, distToSegment(p, a, b) - hw);
        }
    }
    return best;
}

// Does the span p..q pass under (cross) another road where it's a bridge?
bool underBridge(const std::vector<NearRoad>& near, V2 p, V2 q) {
    Box sb;
    sb.add(p), sb.add(q);
    auto side = [](V2 a, V2 b, V2 c) { return cross(b - a, c - a); };
    for (const NearRoad& n : near) {
        if (!n.box.expanded(n.hw + kBridgeRoom).overlaps(sb)) continue;
        for (size_t i = 0; i + 1 < n.pts.size(); ++i) {
            if (!bridgeAt(n, i)) continue;
            const V2 a = n.pts[i], b = n.pts[i + 1];
            Box s2;
            s2.add(a), s2.add(b);
            if (!s2.expanded(n.hw + kBridgeRoom).overlaps(sb)) continue;
            // (Crossing the centreline, or passing within the deck's half width of it.)
            const bool crosses = (side(a, b, p) > 0) != (side(a, b, q) > 0) && (side(p, q, a) > 0) != (side(p, q, b) > 0);
            if (crosses || distToSegment(a, p, q) < n.hw || distToSegment(b, p, q) < n.hw) return true;
        }
    }
    return false;
}

// The road's own centreline elsewhere (more than `skip` m along it from s):
// a hairpin's other leg, a loop coming back.
double ownClearance(const Road& r, V2 p, double s, double skip, double hw) {
    double best = 1e30;
    for (size_t i = 0; i + 1 < r.pts.size(); ++i) {
        const double si = i * r.step;
        if (std::abs(si - s) < skip && std::abs(si + r.step - s) < skip) continue;
        const V2 a = r.pts[i], b = r.pts[i + 1];
        if (std::abs(a.x - p.x) > hw + 80 || std::abs(a.y - p.y) > hw + 80) continue;
        best = std::min(best, distToSegment(p, a, b) - hw);
    }
    return best;
}

// Each pole's direction: along the line, halfway between its two spans.
void setDirs(PoleLine& L) {
    const size_t n = L.poles.size();
    for (size_t i = 0; i < n; ++i) {
        V2 d{0, 0};
        if (i > 0) d += normalize(V2{L.poles[i].x - L.poles[i - 1].x, L.poles[i].y - L.poles[i - 1].y});
        if (i + 1 < n) d += normalize(V2{L.poles[i + 1].x - L.poles[i].x, L.poles[i + 1].y - L.poles[i].y});
        if (length(d) > 1e-6) L.poles[i].dir = normalize(d);
    }
}

// --- geometry

// Quad along a..b, from the line out by w along `across`.
void strip(Builder& B, V3 a, V3 b, V3 across, double w, uint32_t c) {
    B.quad(P(a), P(b), P(b + across * w), P(a + across * w), c);
}
// ... centred on the line.
void stripC(Builder& B, V3 a, V3 b, V3 across, double w, uint32_t c) { strip(B, a - across * (0.5 * w), b - across * (0.5 * w), across, w, c); }
// A prism round a..b (n sides; radius r0 at a, r1 at b), sides only.
void prism(Builder& B, V3 a, V3 b, double r0, double r1, int n, uint32_t c, bool cap = false) {
    const V3 ax = norm3(b - a);
    const V3 u = norm3(std::abs(ax.z) < 0.9 ? cross3(ax, kUp) : cross3(ax, V3{1, 0, 0})), v = cross3(ax, u);
    for (int k = 0; k < n; ++k) {
        const double t0 = 2 * M_PI * k / n, t1 = 2 * M_PI * (k + 1) / n;
        const V3 d0 = u * std::cos(t0) + v * std::sin(t0), d1 = u * std::cos(t1) + v * std::sin(t1);
        B.quad(P(a + d0 * r0), P(a + d1 * r0), P(b + d1 * r1), P(b + d0 * r1), c);
        if (cap) B.tri(P(b), P(b + d0 * r1), P(b + d1 * r1), c);
    }
}
// A box along a..b: `up` and its cross with the axis span the section (w across, h along up).
void boxAlong(Builder& B, V3 a, V3 b, V3 up, double w, double h, uint32_t c, bool ends) {
    const V3 ax = norm3(b - a), s = norm3(cross3(ax, up)), t = norm3(cross3(s, ax));
    const V3 o[4] = {s * (-0.5 * w) + t * (-0.5 * h), s * (0.5 * w) + t * (-0.5 * h), s * (0.5 * w) + t * (0.5 * h), s * (-0.5 * w) + t * (0.5 * h)};
    for (int k = 0; k < 4; ++k) B.quad(P(a + o[k]), P(a + o[(k + 1) % 4]), P(b + o[(k + 1) % 4]), P(b + o[k]), c);
    if (ends) {
        B.quad(P(a + o[0]), P(a + o[1]), P(a + o[2]), P(a + o[3]), c);
        B.quad(P(b + o[0]), P(b + o[1]), P(b + o[2]), P(b + o[3]), c);
    }
}

// --- the wooden pole
constexpr double kArmHalf = 1.25, kArmDown = 0.45, kInsulX = 1.05;

// Where a guyed pole's two guys leave it: just under the arm, and at the phone cable.
V3 guyTop(const PoleSite& p) { return V3{p.x, p.y, p.z + p.h - kArmDown - 0.25}; }
V3 guyLow(const PoleSite& p) { return V3{p.x, p.y, p.z + p.h - 3.1}; }

void woodPole(const PoleSite& p, Builder& B, int lod) {
    const uint32_t wood = col(92, 74, 56), arm = col(80, 64, 48), porcelain = col(176, 180, 176), can = col(128, 132, 130);
    const V3 o{p.x, p.y, p.z}, u = flat(perp(p.dir)), top = o + kUp * p.h, armC = top - kUp * kArmDown;
    if (lod == 0) {
        B.solid({o.x, o.y, o.z - 0.6}, {o.x, o.y, o.z - 0.6}, 0.28, p.h + 0.6);
        prism(B, o - kUp * 0.6, top, 0.15, 0.11, 6, wood, true);
        boxAlong(B, armC - u * kArmHalf, armC + u * kArmHalf, kUp, 0.11, 0.10, arm, true);
        for (double s : {-1.0, 1.0})  // the arm's braces
            stripC(B, top - kUp * 1.35, armC + u * (s * 0.62) - kUp * 0.05, flat(p.dir), 0.05, arm);
        for (double s : {-kInsulX, kInsulX}) prism(B, armC + u * s + kUp * 0.05, armC + u * s + kUp * 0.27, 0.05, 0.035, 4, porcelain, true);
        prism(B, top, top + kUp * 0.25, 0.05, 0.035, 4, porcelain, true);
        if (p.extra) {  // a transformer can on the far side from the phone cable
            const V3 c = o + u * 0.45 + kUp * (p.h - 2.8);
            prism(B, c, c + kUp * 1.0, 0.27, 0.27, 6, can, true);
            boxAlong(B, c + kUp * 0.5 - u * 0.4, c + kUp * 0.5 - u * 0.15, kUp, 0.08, 0.08, can, false);
        }
        if (p.guyed) {  // the guy guard: a yellow sleeve over the guys' lower 2.4 m
            const V3 an{p.ax, p.ay, p.az}, d = norm3(guyTop(p) - an);
            prism(B, an - d * 0.3, an + d * 2.4, 0.05, 0.05, 5, col(232, 196, 36), true);
        }
    } else if (lod == 1) {
        prism(B, o - kUp * 0.6, top, 0.2, 0.16, 3, wood);
        stripC(B, armC - u * kArmHalf, armC + u * kArmHalf, kUp, 0.16, arm);
    }
}

// --- the steel tower (double circuit: three arms a side, an earth wire on top)
struct Tower {
    V3 o, u, v;  // foot, across (the arms), along
    double H;
    double hw(double z) const {  // body half width at height z
        const double a = 0.58 * H, b = 0.93 * H;
        if (z <= a) return 4.0 + (1.15 - 4.0) * (z / a);
        if (z <= b) return 1.15 + (0.85 - 1.15) * ((z - a) / (b - a));
        return 0.85 + (0.25 - 0.85) * ((z - b) / (H - b));
    }
    V3 corner(double z, int c) const {  // c: 0 (-u -v), 1 (+u -v), 2 (+u +v), 3 (-u +v)
        const double su = (c == 1 || c == 2) ? 1 : -1, sv = c >= 2 ? 1 : -1, w = hw(z);
        return o + u * (su * w) + v * (sv * w) + kUp * z;
    }
    double armZ(int i) const { return H * (i == 0 ? 0.62 : i == 1 ? 0.76 : 0.88); }
    double armR(int i) const { return i == 1 ? 6.6 : 5.2; }
};
constexpr double kStringLen = 2.6;  // insulator strings hanging from the arms

Tower towerOf(const PoleSite& p) { return {{p.x, p.y, p.z}, flat(perp(p.dir)), flat(p.dir), p.h}; }

void steelTower(const PoleSite& p, Builder& B, int lod) {
    const uint32_t steel = col(146, 150, 148), glass = col(104, 124, 120);
    const Tower t = towerOf(p);
    const double H = t.H;
    if (lod == 0)  // (solid: the legs' lower parts, the body's bottom)
        for (int c = 0; c < 4; ++c) {
            const V3 a = t.corner(0, c) - kUp * 0.5;
            B.solid({a.x, a.y, a.z}, {a.x, a.y, a.z}, 0.6, 6.5);
        }
    const double Z[9] = {0, 0.13 * H, 0.26 * H, 0.38 * H, 0.5 * H, t.armZ(0), t.armZ(1), t.armZ(2), H};
    // A corner at level j (the bottom level: the leg's own ground).
    auto C = [&](int j, int c) {
        V3 q = t.corner(Z[j], c);
        if (j == 0) q.z += p.legZ[c] - 0.4;
        return q;
    };
    auto su = [](int c) { return (c == 1 || c == 2) ? 1.0 : -1.0; };
    auto sv = [](int c) { return c >= 2 ? 1.0 : -1.0; };
    // Faces: corner pairs and their outward normal.
    const int F[4][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}};
    const V3 FN[4] = {t.v * -1.0, t.u, t.v, t.u * -1.0};
    if (lod == 2) {  // silhouette: legs in two pieces, arms as bars
        const double zs[3] = {0, 0.58 * H, H};
        for (int c = 0; c < 4; ++c)
            for (int j = 0; j < 2; ++j) {
                V3 a = t.corner(zs[j], c), b = t.corner(zs[j + 1], c);
                if (j == 0) a.z += p.legZ[c] - 0.4;
                stripC(B, a, b, norm3(t.u * su(c) - t.v * sv(c)), 0.9, steel);
            }
        for (int i = 0; i < 3; ++i)
            for (double s : {-1.0, 1.0}) stripC(B, t.o + kUp * t.armZ(i), t.o + t.u * (s * t.armR(i)) + kUp * t.armZ(i), kUp, 0.8, steel);
        return;
    }
    const double legW = lod == 0 ? 0.32 : 0.45, braceW = lod == 0 ? 0.13 : 0.2;
    for (int j = 0; j < 8; ++j)
        for (int c = 0; c < 4; ++c) {
            const V3 a = C(j, c), b = C(j + 1, c);
            if (lod == 0) {  // angle iron: a flange in each face
                strip(B, a, b, t.v * -sv(c), legW, steel);
                strip(B, a, b, t.u * -su(c), legW, steel);
            } else {
                stripC(B, a, b, norm3(t.u * su(c) - t.v * sv(c)), legW, steel);
            }
        }
    // Bracing: a cross in every face of every panel (one diagonal, alternating, further out), struts at each level.
    for (int j = 0; j < 8; ++j)
        for (int f = 0; f < 4; ++f) {
            const int a = F[f][0], b = F[f][1];
            const V3 a0 = C(j, a), b0 = C(j, b), a1 = C(j + 1, a), b1 = C(j + 1, b);
            auto diag = [&](V3 p0, V3 p1) { stripC(B, p0, p1, norm3(cross3(p1 - p0, FN[f])), braceW, steel); };
            if (lod == 0) {
                diag(a0, b1);
                diag(b0, a1);
                if (j > 0) diag(a0, b0);
            } else {
                ((j + f) & 1) ? diag(a0, b1) : diag(b0, a1);
            }
        }
    // Arms: two bottom chords from the body's corners and a top chord from
    // higher up, meeting at the tip; insulator strings hang from it.
    for (int i = 0; i < 3; ++i) {
        const double za = t.armZ(i), R = t.armR(i), zt = za + 2.4;
        for (double s : {-1.0, 1.0}) {
            const int c1 = s > 0 ? 1 : 0, c2 = s > 0 ? 2 : 3;
            const V3 tip = t.o + t.u * (s * R) + kUp * za, top = t.o + t.u * (s * t.hw(zt)) + kUp * zt;
            const V3 across = t.v;
            if (lod == 0) {
                stripC(B, t.corner(za, c1), tip, kUp, 0.22, steel);
                stripC(B, t.corner(za, c2), tip, kUp, 0.22, steel);
                stripC(B, top, tip, across, 0.2, steel);
                const V3 mid = t.o + t.u * (s * (t.hw(za) + 0.5 * (R - t.hw(za)))) + kUp * za;
                stripC(B, mid, top + (tip - top) * 0.5, across, 0.1, steel);
                stripC(B, mid, top, across, 0.1, steel);
                const V3 h = tip - kUp * kStringLen;
                stripC(B, tip, h, t.u, 0.22, glass);
                stripC(B, tip, h, t.v, 0.22, glass);
            } else {
                stripC(B, t.o + t.u * (s * t.hw(za)) + kUp * za, tip, kUp, 0.4, steel);
                stripC(B, top, tip, across, 0.3, steel);
            }
        }
    }
    if (lod == 0) stripC(B, t.o + kUp * (H - 0.5), t.o + kUp * (H + 1.2), t.u, 0.18, steel);  // the earth wire's peak
}

// Where the wires hang from a pole: points, their radius and sag (m per m of span).
struct Attach { V3 p; float radius; double sag; };
int attachments(int kind, const PoleSite& p, Attach out[8]) {
    if (kind == kWoodPole) {
        const V3 o{p.x, p.y, p.z}, u = flat(perp(p.dir)), top = o + kUp * p.h, armC = top - kUp * kArmDown;
        out[0] = {armC + u * -kInsulX + kUp * 0.25, 0.012f, 0.012};
        out[1] = {armC + u * kInsulX + kUp * 0.25, 0.012f, 0.012};
        out[2] = {top + kUp * 0.23, 0.012f, 0.012};
        out[3] = {o + u * -0.17 + kUp * (p.h - 3.1), 0.022f, 0.02};  // the phone cable
        return 4;
    }
    const Tower t = towerOf(p);
    int n = 0;
    for (int i = 0; i < 3; ++i)
        for (double s : {-1.0, 1.0}) out[n++] = {t.o + t.u * (s * t.armR(i)) + kUp * (t.armZ(i) - kStringLen), 0.03f, 0.027};
    out[n++] = {t.o + kUp * (t.H + 1.1), 0.014f, 0.022};
    return n;
}

}  // namespace

int poleKind(const Road& r, int* side) {
    if (r.isRamp || r.lane || r.failed || r.length < 300) return kNoPoles;
    const uint64_t h = roadHash(r);
    if (side) *side = (h >> 40) & 1 ? 1 : -1;
    const double f = frac(h, 0);
    if (r.roadClass == kFreeway) return f < 0.5 ? kSteelTower : kNoPoles;
    if (r.roadClass == kHighway) return f < 0.5 ? kWoodPole : kNoPoles;
    if (f >= 0.35) return kNoPoles;
    double dirt = 0;  // (a country road: paved, mostly)
    for (float d : r.dirt) dirt += d;
    return r.dirt.empty() || dirt / r.dirt.size() < 0.3 ? kWoodPole : kNoPoles;
}

std::vector<PoleLine> planPoles(const Road& r, const Stamp& st, const Terrain& T, const Earthworks& ew, const Claims& claims,
                                const std::vector<NearRoad>& near) {
    std::vector<PoleLine> lines;
    int sg = 1;
    const int kind = poleKind(r, &sg);
    if (kind == kNoPoles || r.pts.size() < 2 || st.pts.empty()) return lines;
    const uint64_t h = roadHash(r);
    const bool steel = kind == kSteelTower;
    const double ownHw = 0.5 * r.nominalWidth;
    size_t i0, i1;
    drawRange(r, i0, i1);
    const double sMax = (r.pts.size() - 1) * r.step;
    auto sample = [&](double s) { return std::min(r.pts.size() - 1, (size_t)std::max(0.0, std::floor(s / r.step + 0.5))); };
    // Every sample within `reach` of s on the ground, none walled (abutments, portals).
    auto plainGround = [&](double s, double reach) {
        const size_t a = sample(std::max(0.0, s - reach)), b = sample(std::min(sMax, s + reach));
        for (size_t i = a; i <= b; ++i) {
            if (r.kind[i] != kGround) return false;
            if (i >= i0 && i - i0 < st.pts.size() && (st.pts[i - i0].wall > 0 || st.pts[i - i0].abut)) return false;
        }
        return true;
    };
    auto edgeAt = [&](double s) { return sg > 0 ? r.xs.pavedEdge(1, s) : -r.xs.pavedEdge(0, s); };
    auto dry = [&](V2 p) { return T.water(p, 3.0) <= T.height(p); };
    const double gapMax = steel ? 520.0 : 0.0;

    for (auto [ra, rb] : drawnRanges(r, claims)) {
        const double a = ra + (steel ? 40.0 : 15.0), b = rb - (steel ? 40.0 : 15.0);
        if (b - a < (steel ? 200.0 : 60.0)) continue;
        PoleLine cur;
        cur.kind = kind;
        auto flush = [&] {
            if (cur.poles.size() >= 2) lines.push_back(std::move(cur));
            cur = PoleLine{};
            cur.kind = kind;
        };
        auto lastDist = [&](V2 p) { return cur.poles.empty() ? 0.0 : std::hypot(p.x - cur.poles.back().x, p.y - cur.poles.back().y); };
        if (!steel) {
            const double sp0 = 38.0 + 8.0 * frac(h, 16);
            for (double s = a; s <= b;) {
                const double kap = std::abs(r.curvature[sample(s)]);
                const double sp = std::clamp(kap > 1e-6 ? std::sqrt(8.0 * 0.9 / kap) : sp0, 14.0, sp0);
                bool found = false;
                for (double off : {0.0, -4.0, 4.0, -8.0, 8.0, -12.0}) {
                    const double sc = s + off;
                    if (sc < a || sc > b || (!cur.poles.empty() && off < 0 && sc < s - 0.5 * sp)) continue;
                    if (!plainGround(sc, 12.0) || r.dirtAt(sc) > 0.6f) continue;
                    const Sta q = staAt(r, sc);
                    const V2 pos = q.p + q.n * (edgeAt(sc) + sg * (kVergeWidth + 1.7));
                    if (!dry(pos) || clearance(near, pos, 3.0) < 3.0 || ownClearance(r, pos, sc, 40.0, ownHw) < 3.0) continue;
                    if (!cur.poles.empty() &&
                        (lastDist(pos) > 1.9 * sp0 || underBridge(near, V2{cur.poles.back().x, cur.poles.back().y}, pos)))
                        flush();
                    const uint64_t ph = hashCombine(h, (uint64_t)std::llround(sc * 10));
                    PoleSite ps{pos.x, pos.y, groundAt(st, ew, T, pos), V2{q.n.y, -q.n.x}, (float)(9.4 + 1.2 * frac(ph, 0))};
                    ps.extra = ph % 11 == 3;
                    cur.poles.push_back(ps);
                    s = sc + sp;
                    found = true;
                    break;
                }
                if (!found) {
                    s += 0.5 * sp;
                    if (!cur.poles.empty() && lastDist(staAt(r, std::min(s, b)).p) > 1.9 * sp0 + 20) flush();
                }
            }
        } else {
            const double sp0 = 320.0 + 50.0 * frac(h, 16), phase = 6.283 * frac(h, 32);
            auto offAt = [&](double s) { return 22.0 + 26.0 * (0.5 + 0.5 * std::sin(s / 1400.0 * 6.283 + phase)); };
            for (double s = a + 80.0 * frac(h, 48); s <= b;) {
                bool found = false;
                for (double dsh : {0.0, -30.0, 30.0, -60.0, 60.0, -90.0}) {
                    const double sc = s + dsh;
                    if (sc < a || sc > b) continue;
                    for (double doff : {0.0, 12.0, -10.0, 25.0}) {
                        const double off = offAt(sc) + doff;
                        if (off < 12.0) continue;
                        const Sta q = staAt(r, sc);
                        const V2 pos = q.p + q.n * (edgeAt(sc) + sg * off);
                        if (!dry(pos) || clearance(near, pos, 30.0) < 30.0 || ownClearance(r, pos, sc, 0.0, ownHw) < 12.0) continue;
                        if (!cur.poles.empty() && lastDist(pos) < 0.6 * sp0) continue;
                        if (!cur.poles.empty() && lastDist(pos) > gapMax) flush();
                        cur.poles.push_back({pos.x, pos.y, 0, V2{q.n.y, -q.n.x}, (float)(38.0 + 8.0 * frac(hashCombine(h, (uint64_t)sc), 0))});
                        s = sc + sp0;
                        found = true;
                        break;
                    }
                    if (found) break;
                }
                if (!found) {
                    s += 60.0;
                    if (!cur.poles.empty()) {
                        const Sta q = staAt(r, s);
                        if (lastDist(q.p) > gapMax) flush();
                    }
                }
            }
        }
        flush();
    }
    // Along the line, then each tower's legs on their own ground (a tower
    // whose legs would stand on ground too uneven, or wet, is dropped and
    // the line split there).
    std::vector<PoleLine> out;
    for (PoleLine& L : lines) {
        setDirs(L);
        if (!steel) {
            // Guy each end back: the anchor 6 m on beyond the pole, along
            // the line; if that's on a road, wet or too near one, swung out
            // away from the road (up to straight out to the side).
            for (int e = 0; e < 2; ++e) {
                PoleSite& p = e == 0 ? L.poles.front() : L.poles.back();
                const V2 o{p.x, p.y}, out = p.dir * (e == 0 ? -1.0 : 1.0);
                V2 toPole{0, 0};  // away from the road: from its nearest point toward the pole
                {
                    double bd = 1e30;
                    for (size_t i = 0; i < r.pts.size(); ++i)
                        if (const double d2 = dist2(r.pts[i], o); d2 < bd) bd = d2, toPole = normalize(o - r.pts[i]);
                }
                // (t past 1: leaning back along the line; nowhere to anchor it: an unguyed end)
                for (double t : {0.0, 0.35, 0.7, 1.0, 1.4, 2.0})
                    for (double len : {6.0, 4.5}) {
                        const V2 d = normalize(out * (1.0 - t) + toPole * t), a = o + d * len;
                        if (p.guyed || !dry(a) || clearance(near, a, 2.0) < 2.0 || ownClearance(r, a, 1e9, 0.0, ownHw) < 2.0) continue;
                        p.ax = a.x, p.ay = a.y, p.az = groundAt(st, ew, T, a);
                        p.guyed = true;
                    }
            }
            out.push_back(std::move(L));
            continue;
        }
        PoleLine cur;
        cur.kind = kind;
        for (PoleSite p : L.poles) {
            const Tower t = towerOf(p);
            double g[4], gmax = -1e30, gmin = 1e30;
            bool ok = true;
            for (int c = 0; c < 4; ++c) {
                const V3 q = t.corner(0, c);
                const V2 q2{q.x, q.y};
                ok = ok && dry(q2);
                g[c] = groundAt(st, ew, T, q2);
                gmax = std::max(gmax, g[c]), gmin = std::min(gmin, g[c]);
            }
            if (!ok || gmax - gmin > 7.0) {
                if (cur.poles.size() >= 2) out.push_back(std::move(cur));
                cur = PoleLine{};
                cur.kind = kind;
                continue;
            }
            p.z = gmax;
            for (int c = 0; c < 4; ++c) p.legZ[c] = (float)(g[c] - gmax);
            cur.poles.push_back(p);
        }
        if (cur.poles.size() >= 2) out.push_back(std::move(cur));
    }
    if (std::getenv("RG_POLES"))  // (debugging: where the lines are)
        for (const PoleLine& L : out)
            std::printf("poles: %s, %zu, from (%.0f,%.0f) z %.1f to (%.0f,%.0f), dir %.2f %.2f\n", L.kind == kSteelTower ? "towers" : "wooden",
                        L.poles.size(), L.poles[0].x, L.poles[0].y, L.poles[0].z, L.poles[1].x, L.poles[1].y, L.poles[0].dir.x, L.poles[0].dir.y);
    return out;
}

void buildPoles(const std::vector<PoleLine>& lines, Builder& B, int lod) {
    for (const PoleLine& L : lines)
        for (const PoleSite& p : L.poles) {
            if (L.kind == kWoodPole) woodPole(p, B, lod);
            else steelTower(p, B, lod);
        }
}

void buildWires(const std::vector<PoleLine>& lines, std::vector<uint8_t>& out, double ox, double oy, int lod) {
    for (const PoleLine& L : lines) {
        if (lod >= 2 || (L.kind == kWoodPole && lod >= 1)) continue;
        const int segs = L.kind == kWoodPole ? 6 : lod == 0 ? 14 : 8;
        auto emit = [&](V3 p, V3 tg, float side, float radius) {
            const WireVtx v{(float)(p.x - ox), (float)(p.y - oy), (float)p.z, (float)tg.x, (float)tg.y, (float)tg.z, side, radius};
            const size_t k = out.size();
            out.resize(k + sizeof(WireVtx));
            std::memcpy(out.data() + k, &v, sizeof v);
        };
        if (L.kind == kWoodPole)  // the end poles' guys: straight, taut
            for (const PoleSite* p : {&L.poles.front(), &L.poles.back()}) {
                if (!p->guyed) continue;
                const V3 an{p->ax, p->ay, p->az};
                for (V3 a : {guyTop(*p), guyLow(*p)}) {
                    const V3 tg = norm3(an - a);
                    emit(a, tg, -1, 0.009f), emit(a, tg, 1, 0.009f), emit(an, tg, 1, 0.009f);
                    emit(a, tg, -1, 0.009f), emit(an, tg, 1, 0.009f), emit(an, tg, -1, 0.009f);
                }
            }
        for (size_t i = 0; i + 1 < L.poles.size(); ++i) {
            Attach A[8], Bq[8];
            const int n = attachments(L.kind, L.poles[i], A);
            attachments(L.kind, L.poles[i + 1], Bq);
            for (int w = 0; w < n; ++w) {
                const V3 a = A[w].p, b = Bq[w].p, d = b - a;
                const double span = std::hypot(d.x, d.y), sag = span * A[w].sag;
                auto pt = [&](double t) { return a + d * t - kUp * (4.0 * sag * t * (1 - t)); };
                auto tan = [&](double t) { return norm3(d + kUp * (-4.0 * sag * (1 - 2 * t))); };
                auto vtx = [&](double t, float side) {
                    const V3 p = pt(t), tg = tan(t);
                    const WireVtx v{(float)(p.x - ox), (float)(p.y - oy), (float)p.z, (float)tg.x, (float)tg.y, (float)tg.z, side, A[w].radius};
                    const size_t k = out.size();
                    out.resize(k + sizeof(WireVtx));
                    std::memcpy(out.data() + k, &v, sizeof v);
                };
                for (int k = 0; k < segs; ++k) {
                    const double t0 = (double)k / segs, t1 = (double)(k + 1) / segs;
                    vtx(t0, -1), vtx(t0, 1), vtx(t1, 1);
                    vtx(t0, -1), vtx(t1, 1), vtx(t1, -1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- fences

bool fenceRoad(const Road& r) {
    if (r.isRamp || r.roadClass == kFreeway || r.pts.size() < 2) return false;
    return frac(mix64(EdgeKeyHash{}(r.key) ^ 0xFE7CE5ull), 0) < 0.6;
}

std::vector<FenceRun> planFences(const Road& r, const Stamp& st, const Terrain& T, const Earthworks& ew, const Claims& claims,
                                 const std::vector<NearRoad>& near) {
    std::vector<FenceRun> out;
    if (!fenceRoad(r) || st.pts.empty()) return out;
    const uint64_t h = mix64(EdgeKeyHash{}(r.key) ^ 0x5E7CE5ull);
    size_t i0, i1;
    drawRange(r, i0, i1);
    const double ownHw = 0.5 * r.nominalWidth;
    auto sample = [&](double s) { return std::min(r.pts.size() - 1, (size_t)std::max(0.0, std::floor(s / r.step + 0.5))); };
    auto stPt = [&](size_t i) -> const StampPt* { return i >= i0 && i - i0 < st.pts.size() ? &st.pts[i - i0] : nullptr; };
    constexpr double kSpacing = 2.8;
    uint64_t n = 0;
    auto rnd = [&] { return frac(mix64(h + 0x9E37ull * ++n), 8); };

    // One field on side sg along s0..s1, D deep (false: it doesn't fit).
    auto field = [&](int sg, double s0, double s1, double D) {
        double ditch = 0;
        for (size_t i = sample(s0); i <= sample(s1); ++i) {
            const StampPt* p = stPt(i);
            if (!p || r.kind[i] != kGround || p->wall > 0 || p->abut || p->diff > 2.5f) return false;
            if (std::abs(r.curvature[i]) * (D + 30.0) > 0.3) return false;
            ditch = std::max(ditch, (double)p->ditch);
        }
        const double off = ditch > 0.05 ? ditchWidth(ditch) + 1.2 : kVergeWidth + 3.0;  // past the ditch's backslope
        auto edgeAt = [&](double s) { return sg > 0 ? r.xs.pavedEdge(1, s) : -r.xs.pavedEdge(0, s); };
        // The corners first (which rule most fields out), then the loop.
        const Sta qa = staAt(r, s0), qb = staAt(r, s1);
        const V2 oA = qa.n * (double)sg, oB = qb.n * (double)sg;
        const V2 A = qa.p + qa.n * (edgeAt(s0) + sg * off), B = qb.p + qb.n * (edgeAt(s1) + sg * off), A2 = A + oA * D, B2 = B + oB * D;
        // Every post: dry, open, clear of roads, on gentle ground. (The roads
        // near the field, and this one's other stretches there, are picked
        // out once; the woods, which vary slowly, are looked at every third
        // post, the water every sixth.)
        Box fb;
        for (V2 p : {A, B, A2, B2}) fb.add(p);
        std::vector<NearRoad> nr;  // (each clipped to its stretches near the field)
        for (const NearRoad& o : near) {
            const Box cb = fb.expanded(o.hw + kBridgeRoom + 40.0);
            if (!o.box.overlaps(cb)) continue;
            NearRoad cur{{}, o.hw, {}, {}};
            for (size_t q = 0; q + 1 < o.pts.size(); ++q) {
                Box sb;
                sb.add(o.pts[q]), sb.add(o.pts[q + 1]);
                if (sb.overlaps(cb)) {
                    if (cur.pts.empty()) cur.pts.push_back(o.pts[q]), cur.kind.push_back(q < o.kind.size() ? o.kind[q] : kGround), cur.box.add(o.pts[q]);
                    cur.pts.push_back(o.pts[q + 1]), cur.kind.push_back(q + 1 < o.kind.size() ? o.kind[q + 1] : kGround), cur.box.add(o.pts[q + 1]);
                } else if (!cur.pts.empty()) {
                    nr.push_back(std::move(cur));
                    cur = NearRoad{{}, o.hw, {}, {}};
                }
            }
            if (!cur.pts.empty()) nr.push_back(std::move(cur));
        }
        const double sMid = 0.5 * (s0 + s1), skip = 0.5 * (s1 - s0) + 60.0;
        std::vector<size_t> own;
        {
            const Box ob = fb.expanded(ownHw + 20.0);
            for (size_t q = 0; q + 1 < r.pts.size(); ++q) {
                const double sq = q * r.step;
                if (std::abs(sq - sMid) < skip && std::abs(sq + r.step - sMid) < skip) continue;
                if (ob.contains(r.pts[q]) || ob.contains(r.pts[q + 1])) own.push_back(q);
            }
        }
        auto open = [&](V2 p, bool full, bool wet = true) {
            if (clearance(nr, p, 30.0) < 30.0) return false;
            for (size_t q : own)
                if (distToSegment(p, r.pts[q], r.pts[q + 1]) - ownHw < 15.0) return false;
            if (!full) return true;
            double cs;
            const double ground = T.sample(p.x, p.y, &cs);
            if (woodsField(p.x, p.y, cs, T.seed) > 0.15) return false;
            return !wet || T.water(p, 3.0) <= ground;
        };
        for (V2 p : {A, B, A2, B2, (A + B2) * 0.5})
            if (!open(p, true)) return false;
        std::vector<std::pair<V2, bool>> loop;  // (post, corner)
        auto straight = [&](V2 a, V2 b) {  // a's post .. (not b's)
            const int k = std::max(1, (int)std::ceil(dist(a, b) / kSpacing));
            for (int q = 0; q < k; ++q) loop.push_back({lerp(a, b, (double)q / k), q == 0});
        };
        straight(A2, A);
        const int m = std::max(2, (int)std::ceil((s1 - s0) / kSpacing));
        for (int k = 0; k < m; ++k) {
            const double s = s0 + (s1 - s0) * k / m;
            const Sta q = staAt(r, s);
            loop.push_back({q.p + q.n * (edgeAt(s) + sg * off), k == 0});
        }
        straight(B, B2);
        straight(B2, A2);
        Stamp near1;  // (this road's stamp beside the field)
        near1.reach = st.reach, near1.ramp = st.ramp, near1.box = st.box;
        {
            const size_t a = std::max(sample(std::max(0.0, s0 - 60.0)), i0), b = std::min(sample(s1 + 60.0), i0 + st.pts.size() - 1);
            near1.pts.assign(st.pts.begin() + (a - i0), st.pts.begin() + (b - i0) + 1);
        }
        const double reach = 0.5 * r.nominalWidth + (ew.flat + ew.fadeMin + ew.fadePerM * 2.5) * st.reach + 12.0 + off;
        // The ground at every third post and the corners, in between eased
        // along (flat ground: the posts stand 0.3 m into it).
        FenceRun run;
        std::vector<int> exact;
        for (size_t k = 0; k < loop.size(); ++k) {
            const auto [p, corner] = loop[k];
            const bool full = k % 3 == 0 || corner;
            if (!open(p, full, k % 6 == 0 || corner)) return false;
            double z = 0;
            if (full) z = distToSegment(p, qa.p, qb.p) < reach ? groundAt(near1, ew, T, p) : T.height(p), exact.push_back((int)k);
            run.posts.push_back({p.x, p.y, z, (float)(1.12 + 0.12 * rnd()), corner});
        }
        exact.push_back((int)loop.size());  // (the loop closes on post 0)
        for (size_t e = 0; e + 1 < exact.size(); ++e) {
            const int a = exact[e], b = exact[e + 1];
            const double za = run.posts[a].z, zb = run.posts[b % loop.size()].z;
            for (int k = a + 1; k < b; ++k) run.posts[k].z = za + (zb - za) * (k - a) / (b - a);
        }
        for (size_t k = 0; k < loop.size(); ++k) {
            const FencePost &a = run.posts[k], &b = run.posts[(k + 1) % loop.size()];
            if (std::abs(a.z - b.z) > 0.4 * std::hypot(a.x - b.x, a.y - b.y)) return false;
        }
        run.posts.push_back(run.posts.front());
        out.push_back(std::move(run));
        return true;
    };
    for (auto [ra, rb] : drawnRanges(r, claims))
        for (int sg : {1, -1})
            for (double s = ra + 40.0 + 400.0 * rnd(); s < rb - 40.0;) {
                const double L = 140.0 + 320.0 * rnd(), D = 90.0 + 210.0 * rnd();
                if (s + L > rb - 40.0) break;
                if (field(sg, s, s + L, D) || field(sg, s, s + L, 0.5 * D)) s += L + 250.0 + 900.0 * rnd();
                else s += 80.0;
            }
    return out;
}

void buildFences(const std::vector<FenceRun>& runs, Builder& B, int lod) {
    if (lod >= 2) return;
    const uint32_t cPost = col(108, 94, 78), cRail = col(126, 112, 94);
    const double rails0[3] = {0.38, 0.72, 1.04}, rails1[2] = {0.5, 1.0};
    const double* rails = lod == 0 ? rails0 : rails1;
    const int nRails = lod == 0 ? 3 : 2;
    for (const FenceRun& run : runs) {
        const size_t np = run.posts.size();
        for (size_t k = 0; k + 1 < np; ++k) {  // (the last post is the first again)
            const FencePost &p = run.posts[k], &q = run.posts[k + 1], &o = run.posts[k > 0 ? k - 1 : np - 2];
            V2 d = normalize(V2{q.x - p.x, q.y - p.y}) + normalize(V2{p.x - o.x, p.y - o.y});
            d = length(d) > 1e-6 ? normalize(d) : normalize(V2{q.x - p.x, q.y - p.y});
            const V2 c{p.x, p.y}, a = d * (p.corner ? 0.1 : 0.07), b = V2{-d.y, d.x} * (p.corner ? 0.1 : 0.07);
            const double z0 = p.z - 0.3, z1 = p.z + p.h + (p.corner ? 0.12 : 0.0);
            const uint32_t pc = shade(cPost, 0.9 + 0.2 * frac(mix64((uint64_t)std::llround(p.x * 7) ^ (uint64_t)std::llround(p.y * 13)), 4));
            const V2 cs[4] = {c - a - b, c + a - b, c + a + b, c - a + b};
            for (int e = 0; e < 4; ++e) {
                const V2 u = cs[e], v = cs[(e + 1) % 4];
                B.quad({u.x, u.y, z0}, {v.x, v.y, z0}, {v.x, v.y, z1}, {u.x, u.y, z1}, shade(pc, e % 2 ? 0.92 : 1.0));
            }
            if (lod == 0) B.quad({cs[0].x, cs[0].y, z1}, {cs[1].x, cs[1].y, z1}, {cs[2].x, cs[2].y, z1}, {cs[3].x, cs[3].y, z1}, pc);
            if (lod == 0) B.solid({p.x, p.y, p.z - 0.3}, {q.x, q.y, q.z - 0.3}, 0.2, 1.4);  // (solid: posts and rails as one)
            // The rails to the next post, nailed to the posts' outer face.
            const V2 dq = normalize(V2{q.x - p.x, q.y - p.y}), side = V2{dq.y, -dq.x} * 0.09;
            const V2 pa{p.x + side.x, p.y + side.y}, qa{q.x + side.x, q.y + side.y}, th = side * (0.035 / 0.09);
            for (int e = 0; e < nRails; ++e) {
                const double za = p.z + rails[e], zb = q.z + rails[e], hr = 0.07;
                B.quad({pa.x, pa.y, za - hr}, {qa.x, qa.y, zb - hr}, {qa.x, qa.y, zb + hr}, {pa.x, pa.y, za + hr}, cRail);
                if (lod > 0) continue;
                const V2 pb = pa + th, qb = qa + th;
                B.quad({pb.x, pb.y, za - hr}, {qb.x, qb.y, zb - hr}, {qb.x, qb.y, zb + hr}, {pb.x, pb.y, za + hr}, shade(cRail, 0.9));
                B.quad({pa.x, pa.y, za + hr}, {qa.x, qa.y, zb + hr}, {qb.x, qb.y, zb + hr}, {pb.x, pb.y, za + hr}, shade(cRail, 1.08));
            }
        }
    }
}

}  // namespace rg
