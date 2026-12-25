#include "bridges.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include "surface.hpp"

namespace rg {
namespace {

// ---------------------------------------------------------------- helpers

double rnd(uint64_t a, uint64_t b = 0, uint64_t c = 0) {
    return (double)(mix64(hashCombine(hashCombine(a * 0x9E3779B97F4A7C15ull + 1, b), c)) >> 11) * (1.0 / 9007199254740992.0);
}

P3 operator+(const P3& a, const P3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
P3 operator-(const P3& a, const P3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
P3 operator*(const P3& a, double k) { return {a.x * k, a.y * k, a.z * k}; }
double dot3(const P3& a, const P3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
P3 cross3(const P3& a, const P3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
P3 unit(const P3& a) {
    const double n = std::sqrt(dot3(a, a));
    return n > 1e-12 ? a * (1.0 / n) : P3{0, 0, 1};
}

using Pt = std::array<double, 2>;  // (along, z)

thread_local int gLod = 0;  // the detail being built (members' end caps only up close)


// The road's frame: station s, lateral l (+ left), absolute z.
struct Ctx {
    const Road& r;
    const Terrain& T;
    Builder& B;
    uint64_t seed;
    int lod = 0;  // detail: 0 near (everything), 1 mid (no coursing or small parts), 2 far (the silhouette)
    // The road at a station: its pose (centre, sideways) and its profile
    // there. Parts are built station by station, each station's vertices
    // in turn, so the last two stations asked for are kept.
    struct Frame { double s = -1e300; bool hasPose = false, hasSta = false; V2 c, n; Sta st; };
    mutable Frame fc[2];
    mutable int fcNext = 0;
    Frame& frame(double s) const {
        for (Frame& f : fc)
            if (f.s == s) return f;
        Frame& f = fc[fcNext];
        fcNext ^= 1;
        f.s = s, f.hasPose = f.hasSta = false;
        return f;
    }
    const Frame& pose(double s) const {
        Frame& f = frame(s);
        if (!f.hasPose) {
            const Pose ps = r.align.at(std::clamp(s, 0.0, r.align.length));
            f.c = ps.p, f.n = V2{-std::sin(ps.heading), std::cos(ps.heading)}, f.hasPose = true;
        }
        return f;
    }
    V2 p(double s, double l) const {
        const Frame& f = pose(s);
        return f.c + f.n * l;
    }
    P3 W(double s, double l, double z) const {
        const V2 q = p(s, l);
        return {q.x, q.y, z};
    }
    // Sideways (+ left) at s, as a 3D direction.
    P3 side(double s) const {
        const Frame& f = pose(s);
        return {f.n.x, f.n.y, 0};
    }
    double deck(double s, double l) const {
        Frame& f = frame(s);
        if (!f.hasSta) f.st = staAt(r, s), f.hasSta = true;
        return f.st.z - f.st.bank * l;
    }
    double edge(int sd, double s) const { return r.xs.pavedEdge(sd > 0 ? 1 : 0, s); }  // paved edge on side sd (magnitude)
    double ground(double s, double l) const {
        const V2 q = p(s, l);
        return T.height(q.x, q.y);
    }
    double floorAt(double s, double l) const {  // the ground, or the water over it
        const V2 q = p(s, l);
        return std::max(T.height(q.x, q.y), T.water(q.x, q.y));
    }
    // Stretches a junction surface covers (its deck there: no parapets or barriers of the bridge's own).
    const std::vector<std::pair<double, double>>* claims = nullptr;
    bool claimed(double s) const {
        if (claims)
            for (auto [a, b] : *claims)
                if (s > a && s < b) return true;
        return false;
    }
    // s0..s1 less the claimed stretches.
    std::vector<std::pair<double, double>> open(double s0, double s1) const {
        std::vector<std::pair<double, double>> v{{s0, s1}};
        if (!claims) return v;
        for (auto [a, b] : *claims) {
            std::vector<std::pair<double, double>> n;
            for (auto [x, y] : v) {
                if (b <= x || a >= y) { n.push_back({x, y}); continue; }
                if (a > x + 0.5) n.push_back({x, a});
                if (b < y - 0.5) n.push_back({b, y});
            }
            v.swap(n);
        }
        return v;
    }
};

// A face in (u, z), u0 to u1, from bot(u) up to top(u), placed by at(u, z),
// in one colour (texture comes from image maps). Split only where its shape
// needs it: where its outline (an arch's back) or its placement (along a
// curved road) bends away from a straight line by over 3 cm; a flat face is
// one quad.
template <class At, class Bot, class Top>
void face(Builder& B, const At& at, double u0, double u1, const Bot& bot, const Top& top, uint32_t c) {
    if (u1 <= u0 + 1e-6) return;
    auto bent = [&](double a, double b) {
        const double m = 0.5 * (a + b);
        for (int e = 0; e < 2; ++e) {
            auto f = [&](double u) { return e ? top(u) : bot(u); };
            const P3 pa = at(a, f(a)), pb = at(b, f(b)), pm = at(m, f(m));
            const P3 d = pm - (pa + pb) * 0.5;
            if (dot3(d, d) > 0.03 * 0.03) return true;
        }
        return false;
    };
    std::vector<double> us{u0};
    auto split = [&](auto&& self, double a, double b, int depth) -> void {
        if (depth < 10 && b - a > 0.2 && bent(a, b)) {
            self(self, a, 0.5 * (a + b), depth + 1);
            self(self, 0.5 * (a + b), b, depth + 1);
        } else {
            us.push_back(b);
        }
    };
    // (from pieces at most 40 m long: a bend between test points can't hide)
    const int n0 = std::max(1, (int)std::ceil((u1 - u0) / 40.0));
    for (int i = 0; i < n0; ++i) split(split, u0 + (u1 - u0) * i / n0, u0 + (u1 - u0) * (i + 1) / n0, 0);
    for (size_t i = 0; i + 1 < us.size(); ++i) {
        const double ua = us[i], ub = us[i + 1];
        const double ba = bot(ua), bb = bot(ub);
        double ta = top(ua), tb = top(ub);
        if (ta <= ba + 1e-4 && tb <= bb + 1e-4) continue;
        ta = std::max(ta, ba), tb = std::max(tb, bb);
        B.quad(at(ua, ba), at(ub, bb), at(ub, tb), at(ua, ta), c);
    }
}

// A straight member from a to b: w wide along `side` (made square to it),
// h deep across; closed at the ends.
void member(Builder& B, const P3& a, const P3& b, double w, double h, P3 side, uint32_t c) {
    const P3 d = unit(b - a);
    side = side - d * dot3(side, d);
    if (dot3(side, side) < 1e-8) side = cross3(d, P3{0, 0, 1});
    if (dot3(side, side) < 1e-8) side = P3{1, 0, 0};
    side = unit(side);
    const P3 up = cross3(side, d), sw = side * (0.5 * w), uh = up * (0.5 * h);
    const P3 ca[4] = {a - sw - uh, a + sw - uh, a + sw + uh, a - sw + uh}, cb[4] = {b - sw - uh, b + sw - uh, b + sw + uh, b - sw + uh};
    for (int k = 0; k < 4; ++k) B.quad(ca[k], ca[(k + 1) % 4], cb[(k + 1) % 4], cb[k], c);
    if (gLod > 0) return;
    B.quad(ca[0], ca[1], ca[2], ca[3], c);
    B.quad(cb[0], cb[1], cb[2], cb[3], c);
}

// A block in the road's frame: s0..s1, l0..l1, z0..z1 (all six faces).
void boxS(const Ctx& C, double s0, double s1, double l0, double l1, double z0, double z1, uint32_t c) {
    const P3 v[8] = {C.W(s0, l0, z0), C.W(s1, l0, z0), C.W(s1, l1, z0), C.W(s0, l1, z0),
                     C.W(s0, l0, z1), C.W(s1, l0, z1), C.W(s1, l1, z1), C.W(s0, l1, z1)};
    Builder& B = C.B;
    B.quad(v[0], v[1], v[2], v[3], c), B.quad(v[4], v[5], v[6], v[7], c);
    B.quad(v[0], v[1], v[5], v[4], c), B.quad(v[1], v[2], v[6], v[5], c);
    B.quad(v[2], v[3], v[7], v[6], c), B.quad(v[3], v[0], v[4], v[7], c);
}

// A vertical prism on a plan polygon (world xy), z0 to z1, with a top.
void prism(Builder& B, const std::vector<V2>& pl, double z0, double z1, uint32_t c) {
    const size_t n = pl.size();
    V2 m{0, 0};
    for (const V2& q : pl) m = m + q * (1.0 / n);
    for (size_t k = 0; k < n; ++k) {
        const V2 a = pl[k], b = pl[(k + 1) % n];
        B.quad({a.x, a.y, z0}, {b.x, b.y, z0}, {b.x, b.y, z1}, {a.x, a.y, z1}, c);
        B.tri({m.x, m.y, z1}, {a.x, a.y, z1}, {b.x, b.y, z1}, c);
    }
}

// Stations [s0, s1] in steps of at most `step` (both ends included).
std::vector<double> stations(double s0, double s1, double step) {
    const int n = std::max(1, (int)std::ceil((s1 - s0) / step - 1e-6));
    std::vector<double> v(n + 1);
    for (int i = 0; i <= n; ++i) v[i] = s0 + (s1 - s0) * i / n;
    return v;
}

// Stations s0..s1 for parts running along the deck (edge beams, barriers,
// parapets, girders), `lat` either side of the centre line: only where the
// deck's edges bend (curves, crests, banking) away from straight by over
// 3 cm (10 cm, 30 cm further away); a straight, even stretch is one piece.
std::vector<double> deckStations(const Ctx& C, double s0, double s1, double lat) {
    std::vector<double> v{s0};
    if (s1 <= s0 + 1e-6) return v;
    const double tol = C.lod == 0 ? 0.03 : C.lod == 1 ? 0.1 : 0.3;
    auto P = [&](double s, int sd) { return C.W(s, sd * lat, C.deck(s, sd * lat)); };
    auto bent = [&](double a, double b) {
        for (int sd : {-1, 1}) {
            const P3 d = P(0.5 * (a + b), sd) - (P(a, sd) + P(b, sd)) * 0.5;
            if (dot3(d, d) > tol * tol) return true;
        }
        return false;
    };
    auto split = [&](auto&& self, double a, double b, int depth) -> void {
        if (depth < 10 && b - a > 0.5 && bent(a, b)) {
            self(self, a, 0.5 * (a + b), depth + 1);
            self(self, 0.5 * (a + b), b, depth + 1);
        } else {
            v.push_back(b);
        }
    };
    const int n0 = std::max(1, (int)std::ceil((s1 - s0) / 40.0));
    for (int i = 0; i < n0; ++i) split(split, s0 + (s1 - s0) * i / n0, s0 + (s1 - s0) * (i + 1) / n0, 0);
    return v;
}

// ---------------------------------------------------------------- layout

using Keep = std::vector<Road::Under>;

// What passes under the run (stations clipped to the deck).
Keep keepOuts(const Road& r, const BridgeRun& b) {
    Keep k;
    for (const Road::Under& u : r.under)
        if (u.s1 > b.sA && u.s0 < b.sB) k.push_back(u);
    std::sort(k.begin(), k.end(), [](const Road::Under& a, const Road::Under& c) { return a.s0 < c.s0; });
    return k;
}

// Support stations from sA to sB (the abutments included): first a pier
// either side of each road below (just outside its clearance), then
// whatever lies between spread evenly at about `target`; none closer than
// minSpan, no pier (tp thick) on a road below.
std::vector<double> supports(double sA, double sB, const Keep& keep, double tp, double target, double minSpan) {
    auto clash = [&](double c) {
        for (const Road::Under& k : keep)
            if (c + 0.5 * tp > k.s0 && c - 0.5 * tp < k.s1) return true;
        return false;
    };
    std::vector<double> cand;
    for (const Road::Under& k : keep) cand.push_back(k.s0 - 0.5 * tp), cand.push_back(k.s1 + 0.5 * tp);
    std::sort(cand.begin(), cand.end());
    std::vector<double> fixed{sA};
    for (double c : cand)
        if (c - fixed.back() >= minSpan && sB - c >= minSpan && !clash(c)) fixed.push_back(c);
    fixed.push_back(sB);
    std::vector<double> out{sA};
    for (size_t i = 0; i + 1 < fixed.size(); ++i) {
        const double a = fixed[i], b = fixed[i + 1];
        bool over = false;
        for (const Road::Under& k : keep) over |= k.s1 > a && k.s0 < b;
        const int n = over ? 1 : std::max(1, (int)std::lround((b - a) / target));
        for (int k = 1; k <= n; ++k) out.push_back(a + (b - a) * k / n);
    }
    return out;
}

// The site: deck height over the ground or water, mean and most.
struct Site { double hMean = 0, hMax = 0; };
Site site(const Road& r, const Terrain& T, const BridgeRun& b) {
    Site st;
    int n = 0;
    for (double s : stations(b.sA, b.sB, 5.0)) {
        const Sta q = staAt(r, s);
        const double h = q.z - std::max(T.height(q.p.x, q.p.y), T.water(q.p.x, q.p.y));
        st.hMean += h, st.hMax = std::max(st.hMax, h), ++n;
    }
    st.hMean /= std::max(1, n);
    return st;
}

// A circular arch: from springing (x0, zs) to (x1, zs), rising f; ring d deep.
struct Arch {
    double x0 = 0, x1 = 0, zs = 0, f = 1, d = 1, R = 1, zc = 0, th0 = 0;
    void set(double X0, double X1, double Zs, double F, double D) {
        x0 = X0, x1 = X1, zs = Zs, f = F, d = D;
        const double a = 0.5 * (x1 - x0);
        R = (f * f + a * a) / (2 * f);
        zc = zs + f - R;
        th0 = std::asin(std::min(1.0, a / R));
    }
    double xm() const { return 0.5 * (x0 + x1); }
    Pt at(double phi, double grow) const { return {xm() + (R + grow) * std::sin(phi), zc + (R + grow) * std::cos(phi)}; }
    double intrados(double s) const {
        const double u = s - xm();
        return zc + std::sqrt(std::max(0.0, R * R - u * u));
    }
    double extrados(double s) const {
        const double u = s - xm(), Rd = R + d;
        return zc + std::sqrt(std::max(0.0, Rd * Rd - u * u));
    }
};

struct Span {
    double x0 = 0, x1 = 0;  // the opening, face to face
    bool arch = false, open = false;
    Arch a;
    double gD = 0;           // girder depth (a girder span)
    double zs = 0;           // the level its supports stand to (springing / bearing seat)
};

// Lowest deck over [s0, s1] at the lateral offsets given per side.
template <class Lat>
double deckMin(const Ctx& C, double s0, double s1, const Lat& lat) {
    double z = 1e300;
    for (double s : stations(s0, s1, 2.0))
        for (int sd : {-1, 1}) z = std::min(z, C.deck(s, sd * lat(sd, s)));
    return z;
}

// Girder depth for a span, kept above the headroom over any road below.
double girderDepth(double span, double zDeckMin, double below, const Keep& keep, double x0, double x1) {
    double D = std::clamp(span / 16.0, 1.5, 2.8);
    for (const Road::Under& k : keep)
        if (k.s1 > x0 && k.s0 < x1) D = std::min(D, zDeckMin - below - k.z - 5.1);
    return std::max(D, 0.6);
}

// ---------------------------------------------------------------- plans

constexpr double kGirderSlab = 0.35;  // an arch bridge's girder span: its slab under the deck

// A bridge's layout: supports (abutment faces at the ends), pier
// thickness, spans with what each is (arch, girder or truss).
struct Plan {
    std::vector<double> sup;
    double tp = 2, dA = 0;
    std::vector<Span> spans;
};

Plan archPlan(const Ctx& C, const BridgeRun& br, bool stone) {
    const Keep keep = keepOuts(C.r, br);
    const Site st = site(C.r, C.T, br);
    const double Ts = stone ? std::clamp(1.4 * (st.hMean - 1.5), 6.0, 18.0) : std::clamp(2.0 * (st.hMean - 2.0), 14.0, 70.0);
    const double dT = stone ? 0.45 + 0.03 * Ts : 0.8 + 0.012 * Ts;
    const double tp = stone ? std::max(2 * dT + 0.5, 0.16 * Ts) : std::max(2 * dT + 0.8, 0.08 * Ts + 1.6);
    const double dA = dT + 0.3;  // the first and last rings spring this far out from the abutments
    Plan P;
    P.tp = tp, P.dA = dA;
    P.sup = supports(br.sA, br.sB, keep, tp, Ts, stone ? 4.0 : 10.0);
    const std::vector<double>& sup = P.sup;
    auto lat = [&](int sd, double s) { return C.edge(sd, s) + 0.3; };  // the spandrel faces
    const double crownFill = stone ? 0.45 : 0.55, maxArch = stone ? 26.0 : 90.0;

    // Spans: an arch each, as high as fits (round for stone, segmental
    // for concrete), flattened over a road below until it clears its
    // headroom; else girders.
    std::vector<Span>& spans = P.spans;
    spans.resize(sup.size() - 1);
    for (size_t i = 0; i < spans.size(); ++i) {
        Span& S = spans[i];
        S.x0 = i == 0 ? br.sA + dA : sup[i] + 0.5 * tp;
        S.x1 = i + 1 == spans.size() ? br.sB - dA : sup[i + 1] - 0.5 * tp;
        const double Sp = S.x1 - S.x0, a = 0.5 * Sp;
        const double zMin = deckMin(C, S.x0 - 1.0, S.x1 + 1.0, lat);
        const double d = std::min({stone ? 0.45 + 0.03 * Sp : 0.8 + 0.012 * Sp, 0.5 * tp - 0.15, dA - 0.15});
        const double crown = d + crownFill;
        if (Sp >= 1.5 && Sp <= maxArch)
            for (double f = stone ? a : std::min(a, 0.34 * Sp); f >= std::max(0.12 * Sp, 0.5); f -= 0.04 * Sp) {
                S.a.set(S.x0, S.x1, zMin - crown - f, f, d);
                bool ok = true;
                // (Its middle, past the side clearance; at least its centre.)
                for (const Road::Under& k : keep) {
                    if (k.s1 <= S.x0 || k.s0 >= S.x1) continue;
                    const double in = std::min(2.5, 0.5 * (k.s1 - k.s0));
                    for (double s = std::max(k.s0 + in, S.x0); s <= std::min(k.s1 - in, S.x1) + 1e-9 && ok; s += 0.5) ok = S.a.intrados(s) >= k.z + 5.0;
                }
                if (ok) { S.arch = true; break; }
            }
        if (S.arch) {
            S.zs = S.a.zs;
            S.open = false;  // (filled spandrels throughout: open ones with columns looked wrong)
        } else {
            S.gD = girderDepth(Sp, zMin, kGirderSlab, keep, S.x0, S.x1);
            S.zs = zMin - kGirderSlab - S.gD - 0.2;
        }
    }

    return P;
}

Plan trussPlan(const Ctx& C, const BridgeRun& br) {
    Plan P;
    const double L = br.sB - br.sA;
    const int n = std::max(1, (int)std::ceil(L / 70.0));
    P.tp = 2.8;
    P.sup = supports(br.sA, br.sB, keepOuts(C.r, br), 2.8, L / n, 18.0);
    for (size_t i = 0; i + 1 < P.sup.size(); ++i) {
        Span S;
        S.x0 = P.sup[i] + (i == 0 ? 0.2 : 0.25), S.x1 = P.sup[i + 1] - (i + 2 == P.sup.size() ? 0.2 : 0.25);
        S.gD = 0.9;  // the floor beams' depth under the slab
        P.spans.push_back(S);
    }
    return P;
}

// The median's own width (inner shoulders not included), each side's half.
double medianHalf(const Road& r, double s) {
    for (const Lane& l : r.xs.side[0])
        if (l.kind == LaneKind::Median) return l.at(s);
    return 0.0;
}
constexpr double kDeckGapMin = 0.3;  // half gap: narrower, one deck (a freeway's narrowest median leaves 0.4)
double deckGap(const Road& r, double s) { return medianHalf(r, s) - 0.4; }  // half the gap between twin decks

Plan girderPlan(const Ctx& C, const BridgeRun& br) {
    Plan P;
    const Keep keep = keepOuts(C.r, br);
    P.tp = 3.0;
    P.sup = supports(br.sA, br.sB, keep, 3.0, 36.0, 14.0);
    auto Lb = [&](int sd, double s) { return C.edge(sd, s) + 0.4; };
    for (size_t i = 0; i + 1 < P.sup.size(); ++i) {
        Span S;
        S.x0 = i == 0 ? br.sA : P.sup[i] + 0.06, S.x1 = i + 2 == P.sup.size() ? br.sB : P.sup[i + 1] - 0.06;
        S.gD = girderDepth(S.x1 - S.x0, deckMin(C, S.x0, S.x1, Lb), 0.25, keep, S.x0, S.x1);
        P.spans.push_back(S);
    }
    return P;
}

// ---------------------------------------------------------------- parts

// Precast I-girders under a slab between lo(s) and hi(s) (signed lateral),
// x0 to x1, the slab's underside `below` under the deck; end diaphragms,
// bearings onto seats `seat` below the girders' foot at each end.
template <class Lo, class Hi>
void girders(const Ctx& C, double x0, double x1, const Lo& lo, const Hi& hi, double below, double D, uint32_t cGirder, uint32_t cSoffit,
             uint32_t cBearing, bool end0 = true, bool end1 = true) {
    Builder& B = C.B;
    const double sm = 0.5 * (x0 + x1), W = hi(sm) - lo(sm);
    const int ng = std::max(2, (int)std::lround((W - 1.6) / 2.6) + 1);
    // Profile (lateral, height) round the section, from the slab down.
    const std::array<Pt, 12> profI = {Pt{-0.45, 0.0},      Pt{0.45, 0.0},       Pt{0.45, -0.16},     Pt{0.11, -0.3},
                                     Pt{0.11, -(D - 0.34)}, Pt{0.34, -(D - 0.18)}, Pt{0.34, -D},        Pt{-0.34, -D},
                                     Pt{-0.34, -(D - 0.18)}, Pt{-0.11, -(D - 0.34)}, Pt{-0.11, -0.3},     Pt{-0.45, -0.16}};
    // (Further away a plain box section.)
    const std::array<Pt, 4> profBox = {Pt{-0.35, 0.0}, Pt{0.35, 0.0}, Pt{0.35, -D}, Pt{-0.35, -D}};
    const Pt* prof = C.lod ? profBox.data() : profI.data();
    const size_t np = C.lod ? profBox.size() : profI.size();
    const std::vector<double> ss = deckStations(C, x0, x1, std::max(std::abs(lo(sm)), std::abs(hi(sm))));
    auto gl = [&](int g, double s) { return lo(s) + 0.8 + (hi(s) - lo(s) - 1.6) * g / (ng - 1); };
    for (int g = 0; g < ng; ++g) {
        for (size_t k = 0; k + 1 < ss.size(); ++k)
            for (size_t e = 0; e < np; ++e) {
                if (e == 0) continue;  // (the top is against the slab)
                const Pt &a = prof[e], &b = prof[(e + 1) % np];
                auto P = [&](double s, const Pt& q) {
                    const double l = gl(g, s);
                    return C.W(s, l + q[0], C.deck(s, l) - below + q[1]);
                };
                B.quad(P(ss[k], a), P(ss[k], b), P(ss[k + 1], b), P(ss[k + 1], a), cGirder);
            }
        // Bearings under the ends (the span's: x0 or x1 may be a piece's cut).
        if (C.lod == 0)
        for (double s : {x0 + 0.35, x1 - 0.35}) {
            if (!(s < 0.5 * (x0 + x1) ? end0 : end1)) continue;
            const double l = gl(g, s), z = C.deck(s, l) - below - D;
            boxS(C, s - 0.3, s + 0.3, l - 0.3, l + 0.3, z - 0.18, z, cBearing);
        }
    }
    // End diaphragms (hide the girders' ends) and the slab's underside.
    // (Its top follows the deck's bank, so it stays under the slab.)
    for (double s : {x0, x1 - 0.5}) {
        if (!(s < 0.5 * (x0 + x1) ? end0 : end1)) continue;
        const double la = lo(s) + 0.4, lb = hi(s) - 0.4;
        auto V = [&](double t, double l, bool top) { return C.W(t, l, C.deck(t, l) - below - (top ? 0.0 : D - 0.25)); };
        const P3 v[8] = {V(s, la, false), V(s + 0.5, la, false), V(s + 0.5, lb, false), V(s, lb, false),
                         V(s, la, true),  V(s + 0.5, la, true),  V(s + 0.5, lb, true),  V(s, lb, true)};
        B.quad(v[0], v[1], v[2], v[3], cGirder), B.quad(v[0], v[1], v[5], v[4], cGirder), B.quad(v[1], v[2], v[6], v[5], cGirder);
        B.quad(v[2], v[3], v[7], v[6], cGirder), B.quad(v[3], v[0], v[4], v[7], cGirder);
    }
    for (size_t k = 0; k + 1 < ss.size(); ++k) {
        const double a = ss[k], b = ss[k + 1];
        B.quad(C.W(a, lo(a), C.deck(a, lo(a)) - below), C.W(b, lo(b), C.deck(b, lo(b)) - below), C.W(b, hi(b), C.deck(b, hi(b)) - below),
               C.W(a, hi(a), C.deck(a, hi(a)) - below), cSoffit);
    }
}

// A masonry (or concrete) pier between two openings: its faces toward
// them up to their springing, its sides up to the lower one (the spandrel
// walls go on above), pointed cutwaters both sides capped by sloping
// stones, on a footing. lat(sd, s): the spandrel face's lateral offset.
template <class Lat>
void archPier(const Ctx& C, double sp, double tp, double zsL, double zsR, const Lat& lat, uint32_t cStone, uint32_t cCap) {
    const double a = sp - 0.5 * tp, b = sp + 0.5 * tp, zMin = std::min(zsL, zsR);
    double zg = 1e300;
    for (double s : {a, sp, b})
        for (int sd : {-1, 1}) zg = std::min(zg, C.ground(s, sd * lat(sd, s)));
    const double zf = zg - 1.5;
    if (zMin <= zg - 0.5) return;  // buried
    auto L = [&](double s) { return -lat(-1, s); };
    auto Rr = [&](double s) { return lat(1, s); };
    // Faces toward each opening.
    for (int e = 0; e < 2; ++e) {
        const double s = e ? b : a, zt = e ? zsR : zsL;
        face(C.B, [&](double u, double z) { return C.W(s, u, z); }, L(s), Rr(s), [&](double) { return zf; }, [&](double) { return zt; }, cStone);
    }
    const double cw = 0.55 * tp, zcw = zMin - 0.5;
    const bool cut = zcw > zg + 1.0;
    for (int sd : {-1, 1}) {
        const double lo = sd * lat(sd, sp);
        // The side, up to the lower springing.
        face(C.B, [&](double u, double z) { return C.W(u, sd * lat(sd, u), z); }, a, b, [&](double) { return zf; }, [&](double) { return zMin; },
             cStone);
        if (!cut) continue;
        // Cutwater: two faces meeting in a point, capped by a pyramid.
        const P3 pa = C.W(a, lo, 0), pb = C.W(b, lo, 0), tip = C.W(sp, lo + sd * cw, 0);
        for (int h = 0; h < 2; ++h) {
            const P3 u0 = h ? tip : pa, u1 = h ? pb : tip;
            auto at = [&](double t, double z) { return P3{u0.x + (u1.x - u0.x) * t, u0.y + (u1.y - u0.y) * t, z}; };
            face(C.B, at, 0.0, 1.0, [&](double) { return zf; }, [&](double) { return zcw; }, cStone);
        }
        const P3 apex = C.W(sp, lo, zcw + cw);
        C.B.tri({pa.x, pa.y, zcw}, {tip.x, tip.y, zcw}, apex, cCap);
        C.B.tri({tip.x, tip.y, zcw}, {pb.x, pb.y, zcw}, apex, cCap);
    }
    // Footing.
    const double fw = 0.5 * tp + 0.45, fl = cut ? cw + 0.45 : 0.45;
    boxS(C, sp - fw, sp + fw, -lat(-1, sp) - fl, lat(1, sp) + fl, zg - 1.2, zg + 0.35, shade(cStone, 0.9));
}

// A tall pier (a truss's): straight for kKnee under its top, then battered
// out toward the ground (1 in 10 each side across the road, 1 in 16 along
// it, the latter no further than maxHalf from sp: roads below). Top: along
// sp +- ha0, across lo0..hi0, at zTop. False if it isn't tall enough to
// need it (the plain pier, then).
bool batteredPier(const Ctx& C, double sp, double ha0, double lo0, double hi0, double zTop, double maxHalf, uint32_t cStone) {
    constexpr double kKnee = 15.0, kMinHeight = 30.0, kAcross = 0.1, kAlong = 1.0 / 16.0;
    const double mid = 0.5 * (lo0 + hi0), hb0 = 0.5 * (hi0 - lo0), zK = zTop - kKnee;
    auto groundUnder = [&](double ha, double hb) {
        double g = 1e300;
        for (double s : {sp - ha, sp, sp + ha})
            for (double l : {mid - hb, mid, mid + hb}) g = std::min(g, C.ground(s, l));
        return g;
    };
    double zg = groundUnder(ha0, hb0);
    if (zTop - zg < kMinHeight) return false;
    auto ha = [&](double z) { return std::min(maxHalf, ha0 + kAlong * std::max(0.0, zK - z)); };
    auto hb = [&](double z) { return hb0 + kAcross * std::max(0.0, zK - z); };
    zg = std::min(zg, groundUnder(ha(zg), hb(zg)));  // (the wider base may stand lower)
    const double zf = zg - 1.5;
    // Four faces, each below and above the knee (where the batter starts).
    // u runs across a face at its top's scale; lower down it stretches.
    for (int e = 0; e < 2; ++e) {
        const double sg = e ? 1.0 : -1.0;
        auto acrossRoad = [&](double u, double z) { return C.W(sp + sg * ha(z), mid + u * hb(z) / hb0, z); };  // the faces toward the spans
        auto alongRoad = [&](double u, double z) { return C.W(sp + u * ha(z) / ha0, mid + sg * hb(z), z); };   // the sides
        for (int part = 0; part < 2; ++part) {
            const double z0 = part ? zK : zf, z1 = part ? zTop : zK;
            if (z1 <= z0) continue;
            face(C.B, acrossRoad, -hb0, hb0, [&](double) { return z0; }, [&](double) { return z1; }, cStone);
            face(C.B, alongRoad, -ha0, ha0, [&](double) { return z0; }, [&](double) { return z1; }, cStone);
        }
    }
    // Footing.
    const double fa = ha(zg) + 0.6, fb = hb(zg) + 0.6;
    boxS(C, sp - fa, sp + fa, mid - fb, mid + fb, zg - 1.2, zg + 0.35, shade(cStone, 0.9));
    return true;
}

// ---------------------------------------------------------------- arches

struct ArchLook {
    bool stone;
    uint32_t wall, ring, keystone, soffit, coping, string;
};

void archBridge(const Ctx& C, const BridgeRun& br, bool stone) {
    Builder& B = C.B;
    const MatScope ms(B, stone ? 0u : kMatBoard);  // (board-marked panels)
    const uint64_t sd0 = C.seed;
    // Stone: a warm or a grey sandstone per bridge; concrete: board-marked
    // panels, the rings and quoins in dressed stone.
    const double tone = rnd(sd0, 1);
    const uint32_t sandstone = tone < 0.5 ? col(158, 142, 116) : col(146, 142, 134);
    ArchLook lk;
    lk.stone = stone;
    if (stone) {
        lk.wall = sandstone, lk.ring = shade(sandstone, 1.08), lk.keystone = shade(sandstone, 1.14), lk.soffit = shade(sandstone, 0.86),
        lk.coping = shade(sandstone, 1.1), lk.string = shade(sandstone, 1.06);
    } else {
        lk.wall = col(182, 180, 172), lk.ring = col(170, 160, 140), lk.keystone = col(184, 174, 152), lk.soffit = col(150, 148, 140),
        lk.coping = col(196, 194, 186), lk.string = col(192, 190, 182);
    }
    const Plan P = archPlan(C, br, stone);
    const std::vector<double>& sup = P.sup;
    const std::vector<Span>& spans = P.spans;
    const double tp = P.tp;
    auto lat = [&](int sd, double s) { return C.edge(sd, s) + 0.3; };  // the spandrel faces

    // Rings, soffits; girders where an arch wouldn't do.
    for (size_t i = 0; i < spans.size(); ++i) {
        const Span& S = spans[i];
        if (!S.arch) {
            girders(C, S.x0, S.x1, [&](double s) { return -lat(-1, s); }, [&](double s) { return lat(1, s); }, kGirderSlab, S.gD, col(186, 184, 176),
                    col(150, 150, 146), col(60, 60, 62));
            continue;
        }
        const Arch& A = S.a;
        // Segments enough for the curve (7.5 degrees each near, coarser
        // further), an odd count so the keystone (raised, proud) is the middle one.
        const double segAng = (C.lod == 0 ? 7.5 : C.lod == 1 ? 15.0 : 30.0) * M_PI / 180.0;
        const int nv = std::max(C.lod == 2 ? 3 : 5, (int)std::ceil(2 * A.th0 / segAng) | 1);
        const double pr = stone ? 0.08 : 0.1, prKey = pr + 0.07, keyUp = stone ? 0.25 : 0.4;
        const double soffitOut = pr;  // the soffit reaches under the proud ring
        for (int j = 0; j < nv; ++j) {
            const bool key = j == nv / 2;
            const double pa = -A.th0 + 2 * A.th0 * j / nv, pb = -A.th0 + 2 * A.th0 * (j + 1) / nv;
            const double g = key ? A.d + keyUp : A.d, p = key ? prKey : pr;
            const Pt iA = A.at(pa, 0), iB = A.at(pb, 0), eA = A.at(pa, g), eB = A.at(pb, g);
            const uint32_t cv = key ? lk.keystone : lk.ring;
            for (int sd : {-1, 1}) {
                auto F = [&](const Pt& q, double out) { return C.W(q[0], sd * (lat(sd, q[0]) + out), q[1]); };
                B.quad(F(iA, p), F(iB, p), F(eB, p), F(eA, p), cv);
                B.quad(F(eA, 0), F(eB, 0), F(eB, p), F(eA, p), cv);
                if (key || j == 0) B.quad(F(iA, 0), F(eA, 0), F(eA, p), F(iA, p), cv);
                if (key || j == nv - 1) B.quad(F(iB, 0), F(eB, 0), F(eB, p), F(iB, p), cv);
            }
            // The barrel's underside: one strip across.
            auto Ls = [&](const Pt& q, int sd) { return C.W(q[0], sd * (lat(sd, q[0]) + soffitOut), q[1]); };
            B.quad(Ls(iA, -1), Ls(iB, -1), Ls(iB, 1), Ls(iA, 1), lk.soffit);
            // Open spandrel: the barrel's back shows between the columns.
            if (S.open) {
                auto Le = [&](const Pt& q, int sd) { return C.W(q[0], sd * lat(sd, q[0]), q[1]); };
                B.quad(Le(eA, -1), Le(eB, -1), Le(eB, 1), Le(eA, 1), shade(lk.wall, 0.92));
            }
        }
        if (S.open) {
            // Columns in rows across, a beam over each row, the deck slab's underside.
            const double Sp = S.x1 - S.x0;
            const int m = std::max(2, (int)std::lround(Sp / 5.0));
            for (int k = 1; k < m; ++k) {
                const double s = S.x0 + Sp * k / m, zb = A.extrados(s), zt = C.deck(s, 0) - 0.9;
                if (zt - zb < 1.2) continue;
                const double lo = -lat(-1, s), hi = lat(1, s);
                const int nc = std::max(2, (int)std::lround((hi - lo) / 4.5));
                for (int c = 0; c < nc; ++c) {
                    const double l = lo + 0.55 + (hi - lo - 1.1) * c / (nc - 1);
                    boxS(C, s - 0.35, s + 0.35, l - 0.35, l + 0.35, zb - 0.3, zt - 0.55, lk.wall);
                    boxS(C, s - 0.45, s + 0.45, l - 0.45, l + 0.45, zt - 0.75, zt - 0.55, lk.coping);
                }
                boxS(C, s - 0.4, s + 0.4, lo + 0.05, hi - 0.05, zt - 0.55, zt, shade(lk.wall, 0.96));
            }
            const std::vector<double> ss = stations(S.x0, S.x1, 1.0);
            for (size_t k = 0; k + 1 < ss.size(); ++k) {
                const double a = ss[k], b = ss[k + 1];
                if (C.deck(a, 0) - 0.9 < A.extrados(a) && C.deck(b, 0) - 0.9 < A.extrados(b)) continue;
                B.quad(C.W(a, -lat(-1, a), C.deck(a, 0) - 0.9), C.W(b, -lat(-1, b), C.deck(b, 0) - 0.9), C.W(b, lat(1, b), C.deck(b, 0) - 0.9),
                       C.W(a, lat(1, a), C.deck(a, 0) - 0.9), lk.soffit);
            }
        }
    }

    // Piers (and the abutment ends, whose faces the first and last rings
    // spring from).
    for (size_t i = 1; i + 1 < sup.size(); ++i)
        archPier(C, sup[i], tp, spans[i - 1].zs, spans[i].zs, lat, lk.wall, lk.coping);
    for (int e = 0; e < 2; ++e) {
        const Span& S = e ? spans.back() : spans.front();
        const double sFace = e ? S.x1 : S.x0, sOut = e ? br.sB : br.sA;
        double zg = 1e300;
        for (int sd : {-1, 1}) zg = std::min(zg, C.ground(sFace, sd * lat(sd, sFace)));
        face(B, [&](double u, double z) { return C.W(sFace, u, z); }, -lat(-1, sFace), lat(1, sFace), [&](double) { return zg - 1.5; },
             [&](double) { return S.zs; }, lk.wall);
        for (int sd : {-1, 1})
            face(B, [&](double u, double z) { return C.W(u, sd * lat(sd, u), z); }, std::min(sFace, sOut), std::max(sFace, sOut),
                 [&](double) { return zg - 1.5; }, [&](double) { return S.zs; }, lk.wall);
    }

    // Spandrel walls: down to each ring's back (an open spandrel's slab
    // edge; a girder span's fascia), down to the springing over the piers.
    for (int sd : {-1, 1}) {
        auto at = [&](double u, double z) { return C.W(u, sd * lat(sd, u), z); };
        auto top = [&](double s) { return C.deck(s, sd * lat(sd, s)) - 0.35; };
        double prev = br.sA;
        for (size_t i = 0; i <= spans.size(); ++i) {
            // the support zone before span i
            const double zL = i > 0 ? spans[i - 1].zs : spans[0].zs, zR = i < spans.size() ? spans[i].zs : spans.back().zs;
            const double zone = std::min(zL, zR), end = i < spans.size() ? spans[i].x0 : br.sB;
            face(B, at, prev, end, [&](double) { return zone; }, top, lk.wall);
            if (i == spans.size()) break;
            const Span& S = spans[i];
            auto bot = [&](double s) {
                if (!S.arch) return C.deck(s, sd * lat(sd, s)) - 0.9;  // (a fascia down past the slab)
                const double e = S.a.extrados(s);
                return S.open ? std::max(e, C.deck(s, sd * lat(sd, s)) - 0.9) : e;
            };
            // (in steps fine enough to follow the ring)
            face(B, at, S.x0, S.x1, bot, top, lk.wall);
            prev = S.x1;
        }
    }

    // String course, then the parapet: coursed stone under a coping, or a
    // concrete balustrade; a pier at each end.
    // (Only off a junction's surface: it has its own railings.)
    for (auto [pa, pb] : C.open(br.sA, br.sB)) {
        const std::vector<double> ss = deckStations(C, pa, pb, std::max(lat(-1, 0.5 * (pa + pb)), lat(1, 0.5 * (pa + pb))) + 0.2);
        for (int sd : {-1, 1}) {
            auto D = [&](double s, double l) { return C.deck(s, sd * l); };
            for (size_t k = 0; k + 1 < ss.size(); ++k) {
                const double a = ss[k], b = ss[k + 1], la = lat(sd, a), lb = lat(sd, b);
                const double ta = D(a, la) - 0.35, tb = D(b, lb) - 0.35;
                auto Q = [&](double s, double l, double z) { return C.W(s, sd * l, z); };
                B.quad(Q(a, la, ta), Q(b, lb, tb), Q(b, lb + 0.13, tb), Q(a, la + 0.13, ta), shade(lk.string, 0.9));
                B.quad(Q(a, la + 0.13, ta), Q(b, lb + 0.13, tb), Q(b, lb + 0.13, tb + 0.3), Q(a, la + 0.13, ta + 0.3), lk.string);
                B.quad(Q(a, la + 0.13, ta + 0.3), Q(b, lb + 0.13, tb + 0.3), Q(b, lb, tb + 0.3), Q(a, la, ta + 0.3), lk.string);
            }
            const double in = 0.15;  // the parapet's inner face, in from the paved edge
            auto pin = [&](double s) { return C.edge(sd, s) - in; };
            for (size_t k = 0; k + 1 < ss.size(); ++k) {  // (solid: the parapet, a metre high)
                const double a = ss[k], b = ss[k + 1], ma = 0.5 * (pin(a) + lat(sd, a)), mb = 0.5 * (pin(b) + lat(sd, b));
                B.solid(C.W(a, sd * ma, D(a, ma)), C.W(b, sd * mb, D(b, mb)), std::max(0.3, lat(sd, a) - pin(a)), 1.0);
            }
            if (stone) {
                const double hP = 0.95;
                face(B, [&](double u, double z) { return C.W(u, sd * lat(sd, u), z); }, pa, pb, [&](double s) { return D(s, lat(sd, s)) - 0.05; },
                     [&](double s) { return D(s, lat(sd, s)) + hP; }, lk.wall);
                face(B, [&](double u, double z) { return C.W(u, sd * pin(u), z); }, pa, pb, [&](double s) { return D(s, pin(s)); },
                     [&](double s) { return D(s, pin(s)) + hP; }, lk.wall);
                // Coping, a little proud both sides.
                for (size_t k = 0; k + 1 < ss.size(); ++k) {
                    const double a = ss[k], b = ss[k + 1];
                    const uint32_t c = lk.coping;
                    const double ia = pin(a) - 0.06, ib = pin(b) - 0.06, oa = lat(sd, a) + 0.07, ob = lat(sd, b) + 0.07;
                    const double za = D(a, lat(sd, a)) + hP, zb = D(b, lat(sd, b)) + hP;
                    auto Q = [&](double s, double l, double z) { return C.W(s, sd * l, z); };
                    B.quad(Q(a, ia, za + 0.17), Q(b, ib, zb + 0.17), Q(b, ob, zb + 0.17), Q(a, oa, za + 0.17), c);
                    B.quad(Q(a, oa, za), Q(b, ob, zb), Q(b, ob, zb + 0.17), Q(a, oa, za + 0.17), c);
                    B.quad(Q(a, ia, za), Q(b, ib, zb), Q(b, ib, zb + 0.17), Q(a, ia, za + 0.17), c);
                    B.quad(Q(a, ia, za), Q(b, ib, zb), Q(b, ob, zb), Q(a, oa, za), shade(c, 0.85));
                    if (k == 0) B.quad(Q(a, ia, za), Q(a, oa, za), Q(a, oa, za + 0.17), Q(a, ia, za + 0.17), c);
                    if (k + 2 == ss.size()) B.quad(Q(b, ib, zb), Q(b, ob, zb), Q(b, ob, zb + 0.17), Q(b, ib, zb + 0.17), c);
                }
            } else {
                // Plinth, balusters, rail; posts every few metres.
                auto Q = [&](double s, double l, double z) { return C.W(s, sd * l, z); };
                for (size_t k = 0; k + 1 < ss.size(); ++k) {
                    const double a = ss[k], b = ss[k + 1];
                    const double ia = pin(a), ib = pin(b), oa = lat(sd, a), ob = lat(sd, b), za = D(a, oa), zb = D(b, ob);
                    B.quad(Q(a, oa, za - 0.05), Q(b, ob, zb - 0.05), Q(b, ob, zb + 0.28), Q(a, oa, za + 0.28), lk.coping);
                    B.quad(Q(a, ia, za), Q(b, ib, zb), Q(b, ib, zb + 0.28), Q(a, ia, za + 0.28), lk.coping);
                    B.quad(Q(a, ia, za + 0.28), Q(b, ib, zb + 0.28), Q(b, ob, zb + 0.28), Q(a, oa, za + 0.28), lk.coping);
                    // rail
                    const double ra = 0.5 * (ia + oa), rb = 0.5 * (ib + ob);
                    member(B, Q(a, ra, za + 1.0), Q(b, rb, zb + 1.0), 0.36, 0.2, C.side(a), lk.coping);
                }
                const double L = pb - pa;
                const int nPost = std::max(1, (int)std::lround(L / 3.0));
                if (C.lod)  // a solid panel for the balusters
                    for (size_t k = 0; k + 1 < ss.size(); ++k) {
                        const double a = ss[k], b = ss[k + 1];
                        const double la = 0.5 * (pin(a) + lat(sd, a)), lb = 0.5 * (pin(b) + lat(sd, b)), za = D(a, la), zb = D(b, lb);
                        B.quad(Q(a, la, za + 0.28), Q(b, lb, zb + 0.28), Q(b, lb, zb + 0.9), Q(a, la, za + 0.9), shade(lk.coping, 0.8));
                    }
                for (int pidx = 0; pidx <= nPost && C.lod == 0; ++pidx) {
                    const double s0 = pa + L * pidx / nPost;
                    const double l = 0.5 * (pin(s0) + lat(sd, s0)), z = D(s0, l);
                    boxS(C, s0 - 0.22, s0 + 0.22, sd * l - 0.22, sd * l + 0.22, z, z + 1.12, lk.string);
                    if (pidx == nPost) break;
                    const double s1 = pa + L * (pidx + 1) / nPost;
                    const int nb = std::max(1, (int)std::floor((s1 - s0 - 0.44) / 0.32));
                    for (int q = 0; q < nb; ++q) {
                        const double s = s0 + 0.22 + (s1 - s0 - 0.44) * (q + 0.5) / nb, lq = 0.5 * (pin(s) + lat(sd, s)), zq = D(s, lq);
                        boxS(C, s - 0.065, s + 0.065, sd * lq - 0.065, sd * lq + 0.065, zq + 0.28, zq + 0.9, lk.coping);
                    }
                }
            }
            // End piers of the parapet.
            for (double s : {pa, pb - 0.7}) {
                const double l0 = pin(s) - 0.05, l1 = lat(sd, s) + 0.1, z = D(s, lat(sd, s));
                const double lo = sd > 0 ? l0 : -l1, hi = sd > 0 ? l1 : -l0;
                boxS(C, s, s + 0.7, lo, hi, z - 0.3, z + 1.35, lk.string);
                boxS(C, s - 0.06, s + 0.76, lo - 0.06, hi + 0.06, z + 1.35, z + 1.5, lk.coping);
            }
        }
    }
}

// ---------------------------------------------------------------- truss

// (Only its part between stations w0 and w1: the deck there, the trusses
// whose middles are there, the piers there; a long one is built in pieces.)
void trussBridge(const Ctx& C, const BridgeRun& br, double w0, double w1) {
    Builder& B = C.B;
    // Paint, per bridge: green, grey or oxide red.
    const double pick = rnd(C.seed, 2);
    const uint32_t steel = pick < 0.4 ? col(72, 96, 82) : pick < 0.75 ? col(104, 112, 118) : col(128, 64, 50);
    const uint32_t steelDark = shade(steel, 0.8), concrete = col(170, 168, 160), stone = col(150, 140, 122);
    const Plan P = trussPlan(C, br);
    const std::vector<double>& sup = P.sup;
    const Keep keep = keepOuts(C.r, br);  // (roads below: how far a pier's base may spread)
    auto lt = [&](int sd, double s) { return C.edge(sd, s) + 0.85; };  // truss planes
    auto out = [&](int sd, double s) { return lt(sd, s) + 0.45; };     // slab edge

    // The deck: slab with kerbs, its underside; a railing inside the trusses.
    const std::vector<double> ss = deckStations(C, std::max(br.sA, w0), std::min(br.sB, w1), out(1, 0.5 * (br.sA + br.sB)));
    for (size_t k = 0; k + 1 < ss.size(); ++k) {
        const double a = ss[k], b = ss[k + 1];
        B.quad(C.W(a, -out(-1, a), C.deck(a, 0) - 0.3), C.W(b, -out(-1, b), C.deck(b, 0) - 0.3), C.W(b, out(1, b), C.deck(b, 0) - 0.3),
               C.W(a, out(1, a), C.deck(a, 0) - 0.3), shade(concrete, 0.85));
        for (int sd : {-1, 1}) {
            auto Q = [&](double s, double l, double dz) { return C.W(s, sd * l, C.deck(s, sd * l) + dz); };
            const double ea = C.edge(sd, a), eb = C.edge(sd, b), oa = out(sd, a), ob = out(sd, b);
            B.quad(Q(a, ea, 0), Q(b, eb, 0), Q(b, eb, 0.15), Q(a, ea, 0.15), concrete);
            B.quad(Q(a, ea, 0.15), Q(b, eb, 0.15), Q(b, ob, 0.15), Q(a, oa, 0.15), concrete);
            B.quad(Q(a, oa, -0.3), Q(b, ob, -0.3), Q(b, ob, 0.15), Q(a, oa, 0.15), concrete);
            // railing: two rails
            if (C.lod < 2)
                for (double h : {0.6, 1.05}) member(B, Q(a, ea + 0.25, 0.15 + h), Q(b, eb + 0.25, 0.15 + h), 0.08, 0.1, C.side(a), steelDark);
            if (C.lod == 0) member(B, Q(a, ea + 0.25, 0.15), Q(a, ea + 0.25, 1.25), 0.08, 0.08, C.side(a), steelDark);
        }
    }

    // Trusses, span by span.
    for (size_t i = 0; i + 1 < sup.size(); ++i) {
        const double x0 = P.spans[i].x0, x1 = P.spans[i].x1, Sp = x1 - x0;
        if (0.5 * (x0 + x1) < w0 || 0.5 * (x0 + x1) >= w1) continue;
        const int np = std::max(4, 2 * (int)std::lround(Sp / 12.0));
        const double ht = std::clamp(Sp / 7.0, 6.3, 10.5);
        const bool parker = Sp > 45;
        auto h = [&](int k) { return parker ? ht * (0.8 + 0.2 * std::sin(M_PI * k / np)) : ht; };
        auto sAt = [&](int k) { return x0 + Sp * k / np; };
        auto Bn = [&](int sd, int k) { const double s = sAt(k), l = sd * lt(sd, s); return C.W(s, l, C.deck(s, l) - 0.3); };
        auto Tn = [&](int sd, int k) { P3 p = Bn(sd, k); p.z += h(k); return p; };
        for (int sd : {-1, 1}) {
            for (int k = 0; k < np; ++k) member(B, Bn(sd, k), Bn(sd, k + 1), 0.55, 0.75, C.side(sAt(k)), steel);
            for (int k = 1; k + 1 < np; ++k) member(B, Tn(sd, k), Tn(sd, k + 1), 0.6, 0.55, C.side(sAt(k)), steel);
            member(B, Bn(sd, 0), Tn(sd, 1), 0.6, 0.55, C.side(x0), steel);
            member(B, Bn(sd, np), Tn(sd, np - 1), 0.6, 0.55, C.side(x1), steel);
            for (int k = 1; k < np; ++k) member(B, Bn(sd, k), Tn(sd, k), 0.45, 0.3, C.side(sAt(k)), steel);
            for (int k = 1; k < np / 2; ++k) member(B, Tn(sd, k), Bn(sd, k + 1), 0.4, 0.28, C.side(sAt(k)), steel);
            for (int k = np / 2 + 1; k < np; ++k) member(B, Tn(sd, k), Bn(sd, k - 1), 0.4, 0.28, C.side(sAt(k)), steel);
            if (C.lod) continue;  // (the small parts only up close)
            // counters in the middle panels
            member(B, Tn(sd, np / 2), Bn(sd, np / 2 - 1), 0.3, 0.2, C.side(sAt(np / 2)), steel);
            member(B, Tn(sd, np / 2), Bn(sd, np / 2 + 1), 0.3, 0.2, C.side(sAt(np / 2)), steel);
            // gusset plates at the bottom joints
            for (int k = 0; k <= np; ++k) {
                const double s = sAt(k), l = sd * lt(sd, s), z = C.deck(s, l) - 0.3;
                boxS(C, s - 0.6, s + 0.6, l - 0.32, l + 0.32, z - 0.2, z + 0.75, steelDark);
            }
            // bearings
            for (int k : {0, np}) {
                const double s = sAt(k), l = sd * lt(sd, s), z = C.deck(s, l) - 0.3 - 0.375;
                boxS(C, s - 0.4, s + 0.4, l - 0.4, l + 0.4, z - 0.35, z, col(54, 54, 56));
            }
        }
        // Floor beams under the deck at each panel point; stringers between.
        for (int k = 0; k <= np && C.lod < 2; ++k) {
            const double s = sAt(k);
            member(B, C.W(s, -lt(-1, s), C.deck(s, 0) - 0.75), C.W(s, lt(1, s), C.deck(s, 0) - 0.75), 0.3, 0.9, P3{0, 0, 1}, steelDark);
        }
        for (int k = 0; k < np && C.lod == 0; ++k) {
            const double a = sAt(k), b = sAt(k + 1);
            for (int q = 0; q < 4; ++q) {
                const double ta = -lt(-1, a) + (lt(1, a) + lt(-1, a)) * (q + 0.5) / 4, tb = -lt(-1, b) + (lt(1, b) + lt(-1, b)) * (q + 0.5) / 4;
                member(B, C.W(a, ta, C.deck(a, ta) - 0.55), C.W(b, tb, C.deck(b, tb) - 0.55), 0.25, 0.5, P3{0, 0, 1}, steelDark);
            }
        }
        // (Solid: the trusses' sides along the deck's edges, over head height.)
        for (int k = 0; k < np; ++k) {
            const double a = sAt(k), b = sAt(k + 1);
            for (int sd : {-1, 1}) B.solid(C.W(a, sd * lt(sd, a), C.deck(a, sd * lt(sd, a))), C.W(b, sd * lt(sd, b), C.deck(b, sd * lt(sd, b))), 0.5, 2.5);
        }
        // Over the top: struts at each top joint, cross bracing between;
        // portals at the ends (strut, plate, knee braces).
        for (int k = 1; k < np; ++k) member(B, Tn(-1, k), Tn(1, k), 0.35, 0.45, P3{0, 0, 1}, steel);
        for (int k = 1; k + 1 < np && C.lod == 0; ++k) {
            member(B, Tn(-1, k), Tn(1, k + 1), 0.16, 0.16, P3{0, 0, 1}, steelDark);
            member(B, Tn(1, k), Tn(-1, k + 1), 0.16, 0.16, P3{0, 0, 1}, steelDark);
        }
        for (int e : {1, np - 1}) {
            const int f = e == 1 ? 0 : np;
            auto along = [&](int sd, double t) { const P3 a = Bn(sd, f), b = Tn(sd, e); return a + (b - a) * t; };
            const double tP = 1.0 - 1.3 / h(e);  // the plate hangs 1.3 m below the top
            for (int sd : {-1, 1}) {
                if (C.lod) break;
                const P3 knee = along(sd, tP - 0.18), mid = along(-sd, tP) * 0.15 + along(sd, tP) * 0.85;
                member(B, knee, mid, 0.18, 0.18, P3{0, 0, 1}, steel);
            }
            member(B, along(-1, tP), along(1, tP), 0.25, 0.25, P3{0, 0, 1}, steel);
            const P3 a0 = along(-1, tP), a1 = along(1, tP), b0 = along(-1, 1.0), b1 = along(1, 1.0);
            B.quad(a0, a1, b1, b0, steelDark);
        }
    }

    // Piers: stone, with cutwaters and a cap the bearings stand on; seats
    // under the trusses' ends at the abutments.
    for (size_t i = 1; i + 1 < sup.size(); ++i) {
        const double sp = sup[i];
        if (sp < w0 || sp >= w1) continue;
        double z = 1e300;
        for (int sd : {-1, 1}) z = std::min(z, C.deck(sp, sd * lt(sd, sp)));
        const double zTop = z - 0.3 - 0.375 - 0.35;
        auto plat = [&](int sd, double s) { return lt(sd, s) + 0.9; };
        // Along the road the base may spread only so far: roads below.
        double maxHalf = 12.0;
        for (const Road::Under& k : keep) maxHalf = std::min(maxHalf, std::max(1.4, (sp < k.s0 ? k.s0 - sp : sp - k.s1) - 0.5));
        if (!batteredPier(C, sp, 1.4, -plat(-1, sp), plat(1, sp), zTop - 0.45, maxHalf, stone))
            archPier(C, sp, 2.8, zTop - 0.45, zTop - 0.45, plat, stone, shade(stone, 1.1));
        boxS(C, sp - 1.55, sp + 1.55, -plat(-1, sp) - 0.15, plat(1, sp) + 0.15, zTop - 0.45, zTop, shade(stone, 1.1));
    }
    for (int e = 0; e < 2; ++e) {
        const double s = e ? br.sB : br.sA, dir = e ? 1.0 : -1.0;
        if (s < w0 || s > w1) continue;
        for (int sd : {-1, 1}) {
            const double l = sd * lt(sd, s), zt = C.deck(s, l) - 0.3 - 0.375 - 0.35;
            const double zg = C.ground(s, l);
            boxS(C, std::min(s, s + dir * 2.0), std::max(s, s + dir * 2.0) + (e ? 0.0 : 0.6) - (e ? 0.6 : 0.0), l - 0.8, l + 0.8,
                 std::min(zg, zt) - 2.0, zt, stone);
        }
    }
}

// ---------------------------------------------------------------- girder

// (Only its part between stations w0 and w1: a long viaduct is built in pieces.)
void girderBridge(const Ctx& C, const BridgeRun& br, const std::vector<GoreSpan>& gores, double w0, double w1) {
    Builder& B = C.B;
    const MatScope ms(B, kMatConcreteFlat);  // (the piers: board-formed, below)
    const uint32_t cGirder = col(186, 184, 176), cSoffit = col(150, 150, 146), cEdge = col(178, 178, 172), cBarrier = col(198, 198, 192),
                   cPier = col(172, 170, 162), cCap = col(178, 176, 168), cBearing = col(60, 60, 62);
    const Plan P = girderPlan(C, br);
    const std::vector<double>& sup = P.sup;
    auto Lb = [&](int sd, double s) { return C.edge(sd, s) + 0.4; };  // the slab's outer edge (the barrier's back)
    const bool twin = twinDecks(C.r, br);
    auto gap = [&](double s) { return deckGap(C.r, s); };
    // The decks, each between lo(s) and hi(s): one, or two either side of the gap.
    std::vector<int> decks = twin ? std::vector<int>{-1, 1} : std::vector<int>{0};
    auto lo = [&](int d, double s) { return d > 0 ? gap(s) : -Lb(-1, s); };
    auto hi = [&](int d, double s) { return d < 0 ? -gap(s) : Lb(1, s); };
    const double slab = 0.25;
    std::vector<double> D(sup.size() - 1);
    for (size_t i = 0; i + 1 < sup.size(); ++i) {
        const double x0 = std::max(P.spans[i].x0, w0), x1 = std::min(P.spans[i].x1, w1);
        D[i] = P.spans[i].gD;
        if (x1 - x0 < 1e-3) continue;
        for (int d : decks)
            girders(C, x0, x1, [&](double s) { return lo(d, s); }, [&](double s) { return hi(d, s); }, slab, D[i], cGirder, cSoffit, cBearing,
                    x0 == P.spans[i].x0, x1 == P.spans[i].x1);
    }
    // Slab edges (a deeper edge beam), and the barriers on them: each
    // deck's two edges, lat(s) its back, the barrier toward dir.
    auto gored = [&](int sd, double s) {
        for (const GoreSpan& g : gores)
            if (g.side == (sd > 0 ? 1 : 0) && s > g.s0 && s < g.s1) return true;
        return false;
    };
    const std::vector<double> ss = deckStations(C, std::max(br.sA, w0), std::min(br.sB, w1), Lb(1, 0.5 * (br.sA + br.sB)));
    // F-shape barrier profile from its back (lateral in, height).
    const std::array<Pt, 6> bar = {Pt{0.0, 0.0}, Pt{0.0, 0.85}, Pt{0.2, 0.85}, Pt{0.27, 0.33}, Pt{0.53, 0.075}, Pt{0.55, 0.0}};
    auto edgeRun = [&](auto&& lat, int dir, int goreSide) {
        for (size_t k = 0; k + 1 < ss.size(); ++k) {
            const double a = ss[k], b = ss[k + 1], la = lat(a), lb = lat(b);
            auto Q = [&](double s, double l, double dz) { return C.W(s, l, C.deck(s, l) + dz); };
            auto quad = [&](const P3& p0, const P3& p1, const P3& p2, const P3& p3, uint32_t c) { B.quad(p0, p1, p2, p3, c); };
            quad(Q(a, la, -slab - 0.8), Q(b, lb, -slab - 0.8), Q(b, lb, 0), Q(a, la, 0), cEdge);
            quad(Q(a, la, -slab - 0.8), Q(b, lb, -slab - 0.8), Q(b, lb + dir * 0.35, -slab - 0.8), Q(a, la + dir * 0.35, -slab - 0.8), cEdge);
            if ((goreSide != 0 && gored(goreSide, 0.5 * (a + b))) || C.claimed(0.5 * (a + b))) continue;
            for (size_t e = 0; e + 1 < bar.size(); ++e)
                quad(Q(a, la + dir * bar[e][0], bar[e][1]), Q(b, lb + dir * bar[e][0], bar[e][1]), Q(b, lb + dir * bar[e + 1][0], bar[e + 1][1]),
                     Q(a, la + dir * bar[e + 1][0], bar[e + 1][1]), e == 1 ? shade(cBarrier, 1.05) : cBarrier);
            B.solid(Q(a, la + dir * 0.275, 0), Q(b, lb + dir * 0.275, 0), 0.55, 0.85);
        }
    };
    edgeRun([&](double s) { return Lb(1, s); }, -1, 1);
    edgeRun([&](double s) { return -Lb(-1, s); }, 1, -1);
    if (twin) {
        edgeRun([&](double s) { return gap(s); }, 1, 0);
        edgeRun([&](double s) { return -gap(s); }, -1, 0);
    }
    // Piers: under each carriageway a hammerhead, a cap beam on one wide
    // column, its underside sloping from the column out to the ends; a
    // footing. (A divided road on one deck: still one each side.)
    const std::vector<int> units = C.r.xs.divided() ? std::vector<int>{-1, 1} : std::vector<int>{0};
    auto plo = [&](int d, double s) { return twin || d <= 0 ? lo(d, s) : 0.3; };
    auto phi = [&](int d, double s) { return twin || d >= 0 ? hi(d, s) : -0.3; };
    for (size_t i = 1; i + 1 < sup.size(); ++i)
        for (int d : units) {
            if (sup[i] < w0 || sup[i] >= w1) continue;
            const double sp = sup[i], l0 = plo(d, sp), l1 = phi(d, sp), W = l1 - l0, mid = 0.5 * (l0 + l1);
            // The cap's top follows the deck's bank (under the girders' bearings), zTop its lowest.
            const double below = slab + std::max(D[i - 1], D[i]) + 0.18;
            auto top = [&](double l) { return C.deck(sp, l) - below; };
            const double zTop = std::min(top(l0), top(l1));
            double zg = 1e300;
            for (double l : {l0 + 1.0, mid, l1 - 1.0}) zg = std::min(zg, C.ground(sp, l));
            const double H = zTop - zg;
            if (H < 0.8) continue;
            const double capD = 2.0 + 0.04 * W, ct = 1.4, c0 = l0 + 0.5, c1 = l1 - 0.5;
            const P3 side = C.side(sp), tan{side.y, -side.x, 0};
            auto plan = [&](double t, double l) { const V2 q = C.p(sp, l); return V2{q.x + tan.x * t, q.y + tan.y * t}; };
            const double cw = std::min(2.0 + 0.1 * W, 0.4 * W), th = std::min(2.6, 1.8 + 0.012 * H);
            auto Pz = [&](double t, double l, double z) { const V2 q = plan(t, l); return P3{q.x, q.y, z}; };
            const double ends[4] = {c0, mid - cw, mid + cw, c1};
            double zt[4], zb[4];
            for (int e = 0; e < 4; ++e) zt[e] = top(ends[e]), zb[e] = zt[e] - (e == 0 || e == 3 ? 0.6 : 1.0) * capD;
            const double zc = std::max(zb[1], zb[2]);  // the column's top (into the cap's underside)
            for (int e = 0; e < 3; ++e) {
                for (double t : {-ct, ct})
                    B.quad(Pz(t, ends[e], zb[e]), Pz(t, ends[e + 1], zb[e + 1]), Pz(t, ends[e + 1], zt[e + 1]), Pz(t, ends[e], zt[e]), cCap);
                B.quad(Pz(-ct, ends[e], zb[e]), Pz(-ct, ends[e + 1], zb[e + 1]), Pz(ct, ends[e + 1], zb[e + 1]), Pz(ct, ends[e], zb[e]), cCap);
                B.quad(Pz(-ct, ends[e], zt[e]), Pz(-ct, ends[e + 1], zt[e + 1]), Pz(ct, ends[e + 1], zt[e + 1]), Pz(ct, ends[e], zt[e]), cCap);
            }
            for (int e : {0, 3}) B.quad(Pz(-ct, ends[e], zb[e]), Pz(ct, ends[e], zb[e]), Pz(ct, ends[e], zt[e]), Pz(-ct, ends[e], zt[e]), cCap);
            // The column: a rounded oblong, wide across the road.
            std::vector<V2> pl;
            const int nq = C.lod ? 3 : 8;
            for (int sdd : {1, -1})
                for (int q = 0; q <= nq; ++q) {
                    const double ang = M_PI * q / nq - M_PI / 2;
                    const double l = mid + sdd * (cw - th * 0.5 + 0.5 * th * std::cos(ang)), t = sdd * 0.5 * th * std::sin(ang);
                    pl.push_back(plan(t, l));
                }
            const MatScope pierMs(B, kMatBoard);
            prism(B, pl, zg - 1.5, zc + 0.01, cPier);
            boxS(C, sp - th, sp + th, mid - cw - 0.6, mid + cw + 0.6, zg - 1.2, zg + 0.3, shade(cPier, 0.9));
        }
}

}  // namespace

// ---------------------------------------------------------------- public

bool twinDecks(const Road& r, const BridgeRun& b) {
    if (!r.xs.divided()) return false;
    for (double t = b.sA;; t = std::min(t + 2.0, b.sB)) {
        if (deckGap(r, t) < kDeckGapMin) return false;
        if (t >= b.sB) return true;
    }
}

const char* bridgeTypeName(BridgeType t) {
    switch (t) {
        case BridgeType::StoneArch: return "stone arch";
        case BridgeType::SteelTruss: return "steel truss";
        case BridgeType::ConcreteArch: return "concrete arch";
        case BridgeType::Girder: return "girder";
    }
    return "?";
}

std::vector<BridgeRun> bridgeRuns(const Road& r) {
    std::vector<BridgeRun> out;
    const size_t n = r.kind.size();
    for (size_t i = 0; i < n;) {
        if (r.kind[i] != kBridge) { ++i; continue; }
        size_t j = i;
        while (j + 1 < n && r.kind[j + 1] == kBridge) ++j;
        const double sA = i > 0 ? (i - 1) * r.step + 0.3 : 0.0, sB = j + 1 < n ? (j + 1) * r.step - 0.3 : (n - 1) * r.step;
        out.push_back({i, j, sA, sB});
        i = j + 1;
    }
    return out;
}

bool bridgeAtAbutment(const Road& r, size_t k, BridgeRun& out) {
    for (const BridgeRun& b : bridgeRuns(r))
        if (b.i0 == k + 1 || b.i1 + 1 == k) { out = b; return true; }
    return false;
}

// By the site, then the road: a country road's bridge is stone arches
// unless it's long or tall (or something wide passes under it), then a
// steel truss; a highway's concrete arches unless it's a very long
// viaduct; freeways' and ramps' girders.
BridgeType bridgeType(const Road& r, const Terrain& T, const BridgeRun& b) {
    if (r.isRamp || r.roadClass >= kFreeway) return BridgeType::Girder;
    const double L = b.sB - b.sA;
    const Site st = site(r, T, b);
    double keepMax = 0;
    for (const Road::Under& u : keepOuts(r, b)) keepMax = std::max(keepMax, u.s1 - u.s0);
    if (r.roadClass == kCountry) return L <= 110 && st.hMax <= 32 && keepMax <= 30 ? BridgeType::StoneArch : BridgeType::SteelTruss;
    return L <= 700 ? BridgeType::ConcreteArch : BridgeType::Girder;
}

namespace {
uint64_t runSeed(const Road& r, const BridgeRun& b) {
    return hashCombine(hashCombine((uint64_t)r.key.ax * 31 + (uint64_t)r.key.ay, (uint64_t)r.key.bx * 17 + (uint64_t)r.key.by),
                       (uint64_t)r.key.tier * 1000003 + b.i0);
}
}  // namespace

BridgeShape bridgeShape(const Road& r, const Terrain& T, const BridgeRun& b) {
    std::vector<uint8_t> scratch;
    Builder B{scratch, 0, 0};
    const Ctx C{r, T, B, runSeed(r, b), 0, {}, 0};
    BridgeShape o;
    o.type = bridgeType(r, T, b);
    const Plan P = o.type == BridgeType::Girder ? girderPlan(C, b) : o.type == BridgeType::SteelTruss ? trussPlan(C, b)
                                                                                                       : archPlan(C, b, o.type == BridgeType::StoneArch);
    o.tp = P.tp;
    o.piers.assign(P.sup.begin() + 1, P.sup.end() - 1);
    for (const Span& S : P.spans) {
        BridgeShape::Span q;
        q.x0 = S.x0, q.x1 = S.x1, q.arch = S.arch;
        if (S.arch) q.arch_ = {S.a.x0, S.a.x1, S.a.zc, S.a.R};
        q.below = o.type == BridgeType::Girder ? 0.25 + S.gD : o.type == BridgeType::SteelTruss ? 0.3 + 0.375 + 0.45 : kGirderSlab + S.gD;
        o.spans.push_back(q);
    }
    return o;
}

double BridgeShape::underside(const Road& r, double s) const {
    for (const Span& q : spans) {
        if (s < q.x0 || s > q.x1) continue;
        if (q.arch) {
            const double u = s - 0.5 * (arch_x0(q) + arch_x1(q));
            return q.arch_[2] + std::sqrt(std::max(0.0, q.arch_[3] * q.arch_[3] - u * u));
        }
        return staAt(r, s).z - q.below;
    }
    return -1e300;  // (over a support)
}

std::vector<std::pair<double, double>> bridgePieces(const Road& r, const BridgeRun& b) {
    const double L = b.sB - b.sA;
    // Girders (by the road alone, or a highway's long bridge) and a country
    // road's long truss (see bridgeType); stone and concrete arches are
    // never long, built whole.
    const bool pieces = r.isRamp || r.roadClass >= kFreeway || L > (r.roadClass == kCountry ? 110 : 700);
    const int n = pieces ? std::max(1, (int)std::ceil(L / kBridgePiece)) : 1;
    std::vector<std::pair<double, double>> v(n);
    for (int k = 0; k < n; ++k) v[k] = {b.sA + L * k / n, k + 1 == n ? b.sB : b.sA + L * (k + 1) / n};
    return v;
}

void buildBridge(const Road& r, const Terrain& T, Builder& B, const BridgeRun& b, int lod, const std::vector<GoreSpan>& gores, double w0, double w1,
                 const std::vector<std::pair<double, double>>* claims) {
    if (b.sB - b.sA < 2.0) return;
    Ctx C{r, T, B, runSeed(r, b), 0, {}, 0};
    C.claims = claims;
    C.lod = lod;
    gLod = lod;
    switch (bridgeType(r, T, b)) {
        case BridgeType::StoneArch: archBridge(C, b, true); break;
        case BridgeType::ConcreteArch: archBridge(C, b, false); break;
        case BridgeType::SteelTruss: trussBridge(C, b, w0, w1); break;
        case BridgeType::Girder: girderBridge(C, b, gores, w0, w1); break;
    }
    gLod = 0;
}

}  // namespace rg
