#include "lanegraph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <unordered_map>

#include "earthworks.hpp"
#include "gores.hpp"
#include "signals.hpp"
#include "surface.hpp"

namespace rg {

namespace {

bool inside(const std::vector<V2>& poly, V2 p) {
    bool in = false;
    for (size_t i = 0, k = poly.size() - 1; i < poly.size(); k = i++)
        if ((poly[i].y > p.y) != (poly[k].y > p.y) && p.x < (poly[k].x - poly[i].x) * (p.y - poly[i].y) / (poly[k].y - poly[i].y) + poly[i].x) in = !in;
    return in;
}

V2 xy(const LP3& p) { return {p.x, p.y}; }

void finish(LanePath& L) {
    L.s.assign(L.pts.size(), 0.0f);
    for (size_t k = 1; k < L.pts.size(); ++k)
        L.s[k] = L.s[k - 1] + (float)std::hypot(std::hypot(L.pts[k].x - L.pts[k - 1].x, L.pts[k].y - L.pts[k - 1].y), L.pts[k].z - L.pts[k - 1].z);
}

// Heading at a lane's start or end (unit, in the direction of travel).
V2 headAt(const LanePath& L, bool end) {
    const size_t n = L.pts.size();
    const V2 a = end ? xy(L.pts[n - 2]) : xy(L.pts[0]), b = end ? xy(L.pts[n - 1]) : xy(L.pts[1]);
    return normalize(b - a);
}

// From (p0, heading h0) to (p3, heading h3). Where the two headings' lines
// cross ahead (a turn): straight on to R before the crossing, round an arc
// tangent to both (a cubic), straight out from R past it (R: at most the
// nearer end's distance from the crossing; R < 0: that). Else one cubic,
// its handles a third of the chord.
LanePath curve(LP3 p0, V2 h0, LP3 p3, V2 h3, uint8_t type, double R = -1, double wide0 = 1.0, double wide3 = 1.0) {
    const V2 a = xy(p0), b = xy(p3);
    const double chord = dist(a, b);
    std::vector<V2> pl;
    auto cubic = [&](V2 q0, V2 c0, V2 c1, V2 q1) {
        const int n = std::max(3, (int)std::ceil(dist(q0, q1) / 1.5));
        for (int q = 1; q <= n; ++q) {
            const double t = (double)q / n, u = 1 - t;
            pl.push_back(q0 * (u * u * u) + c0 * (3 * u * u * t) + c1 * (3 * u * t * t) + q1 * (t * t * t));
        }
    };
    pl.push_back(a);
    const double den = cross(h0, h3);
    double t0 = -1, t3 = -1;
    if (std::abs(den) > 0.15) t0 = cross(b - a, h3) / den, t3 = cross(b - a, h0) / den;  // a + h0 t0 = b + h3 t3
    if (t0 > 0 && t3 > 0) {
        const V2 X = a + h0 * t0;
        const double r = R < 0 ? std::min(t0, t3) : std::min(R, std::min(t0, t3));
        const double th = std::acos(std::clamp(dot(h0, h3), -1.0, 1.0));  // the turn
        const double k = 4.0 / 3.0 * std::tan(th / 4) * r / std::max(1e-3, std::tan(th / 2));
        const V2 A = X - h0 * r, C = X + h3 * r;
        if (t0 - r > 0.5) pl.push_back(A);
        cubic(A, A + h0 * (k * wide0), C - h3 * (k * wide3), C);
        if (t3 - r > 0.5) pl.push_back(b);
    } else {
        cubic(a, a + h0 * (chord / 3), b - h3 * (chord / 3), b);
    }
    LanePath L;
    L.type = type;
    // (resampled to 1.5 m or less, the height eased from end to end)
    std::vector<V2> fine{pl[0]};
    for (size_t k = 1; k < pl.size(); ++k) {
        const int n = std::max(1, (int)std::ceil(dist(pl[k - 1], pl[k]) / 1.5));
        for (int q = 1; q <= n; ++q) fine.push_back(lerp(pl[k - 1], pl[k], (double)q / n));
    }
    double tot = 0;
    std::vector<double> acc{0};
    for (size_t k = 1; k < fine.size(); ++k) acc.push_back(tot += dist(fine[k - 1], fine[k]));
    for (size_t k = 0; k < fine.size(); ++k) {
        const double t = tot > 0 ? acc[k] / tot : 0;
        L.pts.push_back({fine[k].x, fine[k].y, p0.z + (p3.z - p0.z) * (t * t * (3 - 2 * t))});
    }
    finish(L);
    return L;
}

// How far a path's inner points leave a polygon (0: inside); a
// roundabout's circulating carriageway (centre o, radii r0..r1) counts as in.
double outside(const LanePath& L, const std::vector<V2>& poly, V2 o = {0, 0}, double r0 = 0, double r1 = 0) {
    double worst = 0;
    for (size_t k = 1; k + 1 < L.pts.size(); ++k)
        if (const double dc = dist(xy(L.pts[k]), o); !inside(poly, xy(L.pts[k])) && !(dc >= r0 && dc <= r1)) {
            double d = 1e30;
            for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) d = std::min(d, distToSegment(xy(L.pts[k]), poly[j], poly[i]));
            worst = std::max(worst, d);
        }
    return worst;
}

// A junction's pavement as a signed distance on a 1 m grid (negative in,
// positive out; bilinear between samples, a few cm off near the edge), for
// testing many candidate paths quickly.
struct PavGrid {
    double x0 = 0, y0 = 0;
    int nx = 0, ny = 0;
    std::vector<float> d;
    explicit PavGrid(const std::vector<V2>& poly) {
        if (poly.size() < 3) return;
        Box b;
        for (V2 p : poly) b.add(p);
        x0 = std::floor(b.lo.x) - 4, y0 = std::floor(b.lo.y) - 4;
        nx = (int)std::ceil(b.hi.x - x0) + 5, ny = (int)std::ceil(b.hi.y - y0) + 5;
        d.resize((size_t)nx * ny);
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const V2 p{x0 + i, y0 + j};
                double m = 1e30;
                for (size_t a = 0, c = poly.size() - 1; a < poly.size(); c = a++) m = std::min(m, distToSegment(p, poly[c], poly[a]));
                d[(size_t)j * nx + i] = (float)(inside(poly, p) ? -m : m);
            }
    }
    double at(V2 p) const {
        const double fx = std::clamp(p.x - x0, 0.0, nx - 1.001), fy = std::clamp(p.y - y0, 0.0, ny - 1.001);
        const int i = (int)fx, j = (int)fy;
        const double tx = fx - i, ty = fy - j;
        auto D = [&](int a, int b) { return (double)d[(size_t)b * nx + a]; };
        return (D(i, j) * (1 - tx) + D(i + 1, j) * tx) * (1 - ty) + (D(i, j + 1) * (1 - tx) + D(i + 1, j + 1) * tx) * ty;
    }
    double outside(const LanePath& L) const {
        double w = 0;
        for (size_t k = 1; k + 1 < L.pts.size(); ++k) w = std::max(w, at(xy(L.pts[k])));
        return w;
    }
};

int add(LaneGraph& G, LanePath&& L) {
    G.lanes.push_back(std::move(L));
    return (int)G.lanes.size() - 1;
}

void link(LaneGraph& G, int from, double at, int to, double toAt, uint8_t type) {
    G.lanes[from].out.push_back({to, (float)at, (float)toAt, type});
    ++G.lanes[to].in;
}

// The lanes of one road: every traffic lane over each drawn stretch where
// it's at least half its full width (its ends found to 10 cm).
void roadLanes(LaneGraph& G, const Road& r, const Claims& claims) {
    const CrossSection& xs = r.xs;
    const double spd = (r.designSpeed > 0 ? r.designSpeed : r.roadClass == kFreeway ? 110.0 : r.roadClass == kHighway ? 90.0 : 70.0) / 3.6;
    std::vector<double> b;
    for (auto [a0, a1] : drawnRanges(r, claims)) {
        if (a1 - a0 < 2.0) continue;
        std::vector<double> st;
        for (double s = a0; s < a1; s += r.step) st.push_back(s);
        st.push_back(a1);
        for (int sd = 0; sd < 2; ++sd)
            for (size_t i = 0; i < xs.side[sd].size(); ++i) {
                const Lane& ln = xs.side[sd][i];
                if (!carriesTraffic(ln.kind)) continue;
                float full = 0;
                for (const WidthKey& k : ln.keys) full = std::max(full, k.w);
                if (full < 1.5f) continue;
                auto there = [&](double s) { return ln.at(s) >= 0.5f * full; };
                auto edge = [&](double lo, double hi) {  // there() changes between lo and hi
                    const bool a = there(lo);
                    for (int it = 0; it < 8 && hi - lo > 0.1; ++it) {
                        const double m = 0.5 * (lo + hi);
                        (there(m) == a ? lo : hi) = m;
                    }
                    return 0.5 * (lo + hi);
                };
                // Present intervals.
                std::vector<std::pair<double, double>> iv;
                double start = -1;
                for (size_t k = 0; k < st.size(); ++k) {
                    const bool t = there(st[k]);
                    if (t && start < 0) start = k == 0 ? st[0] : edge(st[k - 1], st[k]);
                    if (!t && start >= 0) iv.push_back({start, edge(st[k - 1], st[k])}), start = -1;
                }
                if (start >= 0) iv.push_back({start, st.back()});
                for (auto [s0, s1] : iv) {
                    if (s1 - s0 < 4.0) continue;
                    LanePath L;
                    L.type = kLaneRoad, L.road = r.key, L.side = sd, L.index = (int)i, L.speed = (float)spd, L.bay = ln.kind == LaneKind::Bay;
                    std::vector<double> ss{s0};
                    for (double s : st)
                        if (s > s0 + 0.5 && s < s1 - 0.5) ss.push_back(s);
                    ss.push_back(s1);
                    for (double s : ss) {
                        L.rs.push_back((float)s);
                        xs.bounds(sd, s, b);
                        const double mid = 0.5 * (b[i] + b[i + 1]), lat = sd == 0 ? -mid : mid;
                        const Sta q = staAt(r, s);
                        const V2 p = q.p + q.n * lat;
                        L.pts.push_back({p.x, p.y, surfaceZ(r, s, lat)});
                    }
                    if (sd == 1) std::reverse(L.pts.begin(), L.pts.end()), std::reverse(L.rs.begin(), L.rs.end());
                    finish(L);
                    add(G, std::move(L));
                }
            }
    }
}

struct End { int lane; V2 p, h; };

// The junction's paths: each leg's arriving lanes to the other legs'
// leaving lanes. arrive[l] / leave[l]: leg l's lanes, inside out.
void junctionPaths(LaneGraph& G, const Intersection& ix, int ixIndex, const std::vector<std::vector<End>>& arrive,
                   const std::vector<std::vector<End>>& leave) {
    const size_t n = ix.legs.size();
    const std::vector<V2> pav = pavement(ix);
    std::unique_ptr<PavGrid> pgp;  // (made when a path first needs searching)
    auto grid = [&]() -> const PavGrid& {
        if (!pgp) pgp = std::make_unique<PavGrid>(pav);
        return *pgp;
    };
    auto waitOf = [&](size_t l, int8_t& group) -> uint8_t {
        group = -1;
        if (ix.control == kCtlSignals) return group = (int8_t)signalGroup(ix, l), kWaitSignal;
        if (!ix.legs[l].stop) return kWaitNone;
        return ix.control == kCtlStop ? kWaitStop : kWaitYield;
    };
    // A right turn round a corner: along the corner's lane edge (ix.edges,
    // mouth to mouth), half the lane's width in from it, from the arriving
    // lane's end to the leaving lane's start (false: no corner joins them).
    auto roundCorner = [&](const LanePath& la, const LanePath& lb, LanePath& T) {
        const V2 a = xy(la.pts.back()), b = xy(lb.pts.front());
        double best = 8.0;
        const IxEdge* E = nullptr;
        bool rev = false;
        for (const IxEdge& e : ix.edges) {
            if (e.lane.size() < 2) continue;
            const double f = dist(e.lane.front(), a) + dist(e.lane.back(), b), r = dist(e.lane.back(), a) + dist(e.lane.front(), b);
            if (std::min(f, r) < best) best = std::min(f, r), E = &e, rev = r < f;
        }
        if (!E) return false;
        std::vector<V2> e = E->lane;
        if (rev) std::reverse(e.begin(), e.end());
        const double half = 0.5 * (dist(e.front(), a) + dist(e.back(), b));  // (the lane centre from its edge)
        std::vector<V2> pl{a};
        for (size_t k = 1; k + 1 < e.size(); ++k) {
            const V2 d = normalize(e[k + 1] - e[k - 1]);
            pl.push_back(e[k] + V2{-d.y, d.x} * half);  // (the curb on the right: in is to the left)
        }
        pl.push_back(b);
        T = LanePath{};
        T.type = kLaneTurn;
        double tot = 0;
        std::vector<double> acc{0};
        for (size_t k = 1; k < pl.size(); ++k) acc.push_back(tot += dist(pl[k - 1], pl[k]));
        const double z0 = la.pts.back().z, z1 = lb.pts.front().z;
        for (size_t k = 0; k < pl.size(); ++k) {
            const double t = tot > 0 ? acc[k] / tot : 0;
            T.pts.push_back({pl[k].x, pl[k].y, z0 + (z1 - z0) * (t * t * (3 - 2 * t))});
        }
        finish(T);
        return true;
    };
    auto connect = [&](const End& a, const End& b, size_t l, uint8_t type, bool right = false) {
        const LanePath& la = G.lanes[a.lane];
        const LanePath& lb = G.lanes[b.lane];
        LanePath T = curve(la.pts.back(), a.h, lb.pts.front(), b.h, type);
        if (LanePath C; right && roundCorner(la, lb, C) && (pav.size() < 3 || outside(C, pav) < outside(T, pav))) T = std::move(C);
        // Tightened (straighter in, straighter out) or widened until it
        // keeps to the pavement: the best of a few.
        if (pav.size() >= 3) {
            double prev = outside(T, pav);
            const PavGrid* pg = prev > 0.3 ? &grid() : nullptr;
            const double R0 = std::max(dist(xy(la.pts.back()), xy(lb.pts.front())), 1.0);
            for (double R = R0; prev > 0.3 && R >= 3.0; R *= 0.85)
                for (double w0 : {1.0, 1.6})
                    for (double w3 : {1.0, 1.6}) {
                        LanePath U = curve(la.pts.back(), a.h, lb.pts.front(), b.h, type, R, w0, w3);
                        const double o = pg->outside(U);
                        if (o < prev) T = std::move(U), prev = o;
                    }
            // Still off (round an island's nose): through a point on the
            // pavement between the ends, the shortest that keeps to it.
            if (prev > 0.3) {
                const V2 a0 = xy(la.pts.back()), b0 = xy(lb.pts.front()), mid = (a0 + b0) * 0.5;
                const double rad = 0.6 * dist(a0, b0);
                double best = 1e30;  // (its length, and 1000 per m it still leaves the pavement)
                for (double y = -rad; y <= rad; y += 2.0)
                    for (double x = -rad; x <= rad; x += 2.0) {
                        const V2 m = mid + V2{x, y};
                        if (pg->at(m) > -1.0) continue;  // (a metre in, at least)
                        const LP3 mp{m.x, m.y, 0.5 * (la.pts.back().z + lb.pts.front().z)};
                        for (V2 hm : {normalize(a.h + b.h), normalize(b0 - a0)}) {
                            LanePath U = curve(la.pts.back(), a.h, mp, hm, type), V = curve(mp, hm, lb.pts.front(), b.h, type);
                            U.pts.insert(U.pts.end(), V.pts.begin() + 1, V.pts.end());
                            finish(U);
                            const double o = pg->outside(U);
                            if (o >= prev) continue;
                            const double score = U.length() + 1000.0 * std::max(0.0, o - 0.3);
                            if (score < best) best = score, T = std::move(U);
                        }
                    }
            }
        }
        T.ix = ixIndex;
        T.wait = waitOf(l, T.group);
        T.sigOffset = signalOffset(ix);
        T.src = a.lane;
        {
            const double turn = std::atan2(cross(a.h, b.h), dot(a.h, b.h)) * 180.0 / M_PI;
            T.turn = turn > 40.0 ? 1 : turn < -40.0 ? -1 : 0;
        }
        T.speed = std::min(la.speed, lb.speed);
        const int t = add(G, std::move(T));
        link(G, a.lane, G.lanes[a.lane].length(), t, 0, kLinkNext);
        link(G, t, G.lanes[t].length(), b.lane, 0, kLinkNext);
    };
    if (ix.family == kIxRoundabout && ix.ringRadius > 0) {
        // The ring: nodes where each leg's paths join (entry, just CCW of the
        // leg) and part (exit, just CW of it), arcs between them.
        const double R = ix.ringRadius - 0.5 * ix.ringWidth;
        struct Node { double ang; size_t leg; bool entry; int arcIn = -1, arcOut = -1; };
        std::vector<Node> nodes;
        for (size_t l = 0; l < n; ++l) {
            const V2 d = normalize(ix.legs[l].mouth - ix.pos);
            const double a = std::atan2(d.y, d.x), off = std::clamp(6.0 / R, 0.15, 0.6);
            if (!arrive[l].empty()) nodes.push_back({a + off, l, true});
            if (!leave[l].empty()) nodes.push_back({a - off, l, false});
        }
        if (nodes.size() < 2) return;
        for (Node& q : nodes) q.ang = std::remainder(q.ang, 2 * M_PI);
        std::sort(nodes.begin(), nodes.end(), [](const Node& a, const Node& b) { return a.ang < b.ang; });
        auto ringPt = [&](double a) {
            return LP3{ix.pos.x + R * std::cos(a), ix.pos.y + R * std::sin(a), ix.z};
        };
        for (size_t k = 0; k < nodes.size(); ++k) {
            const double a0 = nodes[k].ang, a1 = k + 1 < nodes.size() ? nodes[k + 1].ang : nodes[0].ang + 2 * M_PI;
            LanePath A;
            A.type = kLaneRing, A.ix = ixIndex, A.speed = 8.0f;
            const int m = std::max(2, (int)std::ceil((a1 - a0) * R / 2.0));
            for (int q = 0; q <= m; ++q) A.pts.push_back(ringPt(a0 + (a1 - a0) * q / m));
            finish(A);
            const int id = add(G, std::move(A));
            nodes[k].arcOut = id;
            nodes[(k + 1) % nodes.size()].arcIn = id;
        }
        for (const Node& q : nodes) link(G, q.arcIn, G.lanes[q.arcIn].length(), q.arcOut, 0, kLinkNext);
        for (const Node& q : nodes) {
            const V2 tan{-std::sin(q.ang), std::cos(q.ang)};  // CCW
            const LP3 rp = ringPt(q.ang);
            if (q.entry) {
                for (const End& a : arrive[q.leg]) {
                    LanePath E = curve(G.lanes[a.lane].pts.back(), a.h, rp, tan, kLaneEntry);
                    E.ix = ixIndex, E.wait = kWaitYield, E.speed = 8.0f, E.src = a.lane;
                    const int e = add(G, std::move(E));
                    link(G, a.lane, G.lanes[a.lane].length(), e, 0, kLinkNext);
                    link(G, e, G.lanes[e].length(), q.arcOut, 0, kLinkNext);
                }
            } else {
                for (const End& b : leave[q.leg]) {
                    LanePath X = curve(rp, tan, G.lanes[b.lane].pts.front(), b.h, kLaneExit);
                    X.ix = ixIndex, X.speed = 8.0f, X.src = q.arcIn;
                    const int x = add(G, std::move(X));
                    link(G, q.arcIn, G.lanes[q.arcIn].length(), x, 0, kLinkSplit);
                    link(G, x, G.lanes[x].length(), b.lane, 0, kLinkNext);
                }
            }
        }
        return;
    }
    for (size_t l = 0; l < n; ++l) {
        if (arrive[l].empty()) continue;
        const V2 hin = arrive[l].front().h;
        std::vector<End> thru;  // straight on: not from a turn bay
        for (const End& a : arrive[l])
            if (!G.lanes[a.lane].bay) thru.push_back(a);
        if (thru.empty()) thru = arrive[l];
        for (size_t o = 0; o < n; ++o) {
            if (o == l || leave[o].empty()) continue;
            const V2 hout = leave[o].front().h;
            const double ang = std::atan2(cross(hin, hout), dot(hin, hout)) * 180.0 / M_PI;
            if (std::abs(ang) > 130.0) continue;  // (a U-turn, or as good as one)
            const std::vector<End>& A = arrive[l];
            const std::vector<End>& B = leave[o];
            if (ang > 40.0) connect(A.front(), B.front(), l, kLaneTurn);       // left: inside to inside
            else if (ang < -40.0) connect(A.back(), B.back(), l, kLaneTurn, true);  // right: outside to outside, round the corner
            else
                for (size_t k = 0; k < std::max(thru.size(), B.size()); ++k)  // straight: lane for lane
                    connect(thru[std::min(k, thru.size() - 1)], B[std::min(k, B.size() - 1)], l, kLaneTurn);
        }
    }
}

// Where the junction's paths (from `first` on) meet: each pair's first
// points within 2.2 m of each other (not a pair parting from the same lane,
// nor one going on into the other), and who goes first there.
void junctionConflicts(LaneGraph& G, const Intersection& ix, size_t first) {
    const size_t end = G.lanes.size();
    if (end - first < 2) return;
    std::vector<Box> box(end - first);
    for (size_t i = first; i < end; ++i)
        for (const LP3& p : G.lanes[i].pts) box[i - first].add({p.x - 1.1, p.y - 1.1}), box[i - first].add({p.x + 1.1, p.y + 1.1});
    auto linked = [&](size_t a, size_t b) {
        for (const LaneLink& k : G.lanes[a].out)
            if (k.to == (int)b) return true;
        return false;
    };
    // Each path's lanes before it (paths parting from the same lane don't
    // meet: they follow one another until they part).
    std::vector<std::vector<int>> pred(end - first);
    for (size_t i = first; i < end; ++i) {
        if (G.lanes[i].src >= 0) pred[i - first].push_back(G.lanes[i].src);
        for (const LaneLink& k : G.lanes[i].out)
            if (k.to >= (int)first && k.to < (int)end) pred[k.to - first].push_back((int)i);
    }
    auto parts = [&](size_t a, size_t b) {
        for (int p : pred[a - first])
            for (int q : pred[b - first])
                if (p == q) return true;
        return false;
    };
    const bool allWay = [&] {
        for (const IxLegGeom& g : ix.legs)
            if (!g.stop) return false;
        return ix.control == kCtlStop;
    }();
    // How much way a path has: the ring over its entries; a leg with no
    // line over one that stops or gives way; then straight on over a right
    // turn over a left turn.
    auto rank = [&](const LanePath& L) {
        if (L.type == kLaneRing || L.type == kLaneExit) return 3;
        if (L.type == kLaneEntry) return 1;
        return L.wait == kWaitStop || L.wait == kWaitYield ? 1 : 2;
    };
    constexpr double kNear = 2.2;
    for (size_t a = first; a < end; ++a)
        for (size_t b = a + 1; b < end; ++b) {
            LanePath &A = G.lanes[a], &B = G.lanes[b];
            if (!box[a - first].overlaps(box[b - first])) continue;
            if (parts(a, b) || linked(a, b) || linked(b, a)) continue;
            ++G.conflictPairs;
            double best = 1e30;
            float atA = 0, atB = 0;
            for (size_t i = 0; i < A.pts.size(); ++i) {
                if (A.s[i] > best) break;
                for (size_t j = 0; j < B.pts.size(); ++j) {
                    const double dx = A.pts[i].x - B.pts[j].x, dy = A.pts[i].y - B.pts[j].y;
                    if (dx * dx + dy * dy < kNear * kNear && A.s[i] + B.s[j] < best) best = A.s[i] + B.s[j], atA = A.s[i], atB = B.s[j];
                }
            }
            if (best >= 1e30) continue;
            uint8_t ra = kGo;  // A's rule (B's is the other way round)
            const int ka = rank(A), kb = rank(B);
            // (Signalled paths in different groups aren't let go at once:
            // neither gives way, they only keep out of each other's way.)
            const bool apart = A.wait == kWaitSignal && B.wait == kWaitSignal && A.group != B.group;
            if (apart) ra = kGo;
            else if (ka != kb) ra = ka < kb ? kYield : kGo;
            else if (allWay && A.wait == kWaitStop && B.wait == kWaitStop) ra = kFirstCome;
            else if (A.turn != B.turn) {
                auto order = [](int t) { return t == 0 ? 2 : t == -1 ? 1 : 0; };  // straight on > right > left
                ra = order(A.turn) < order(B.turn) ? kYield : kGo;
            } else {
                // Alike: give way to the one from the right (its heading
                // turned left from ours), else (head on) by lane.
                const V2 ha = normalize(xy(A.pts[std::min<size_t>(1, A.pts.size() - 1)]) - xy(A.pts[0]));
                const V2 hb = normalize(xy(B.pts[std::min<size_t>(1, B.pts.size() - 1)]) - xy(B.pts[0]));
                const double c = cross(ha, hb);
                ra = std::abs(c) > 0.3 ? (c > 0 ? kYield : kGo) : (a < b ? kGo : kYield);
            }
            const uint8_t rb = apart ? kGo : ra == kFirstCome ? kFirstCome : ra == kGo ? kYield : kGo;
            A.conflicts.push_back({(int)b, atA, atB, ra});
            B.conflicts.push_back({(int)a, atB, atA, rb});
            ++G.conflicts;
        }
}

}  // namespace

// Inside a pad's outline (even-odd).
static bool inPad(const Stamp& st, V2 p) {
    bool in = false;
    const auto& o = st.outline;
    for (size_t i = 0, j = o.size() - 1; i < o.size(); j = i++)
        if ((o[i].y > p.y) != (o[j].y > p.y) && p.x < o[j].x + (o[i].x - o[j].x) * (p.y - o[j].y) / (o[i].y - o[j].y)) in = !in;
    return in;
}

double drapeOnPads(LaneGraph& g, const std::vector<std::shared_ptr<const Stamp>>& pads) {
    double worst = 0;
    static const bool dbg = std::getenv("RG_LANES") != nullptr;
    for (LanePath& L : g.lanes) {
        if (L.ix < 0 || (size_t)L.ix >= pads.size() || !pads[L.ix]) continue;
        const Stamp& st = *pads[L.ix];
        for (LP3& p : L.pts) {
            const double z = padHeight(st, {p.x, p.y});
            if (dbg && std::abs(z - p.z) > worst)
                std::printf("  drape: lane type %d ix %d at %.1f %.1f: %.2f -> %.2f (inside the pad: %d)\n", L.type, L.ix, p.x, p.y, p.z, z,
                            (int)inPad(st, {p.x, p.y}));
            worst = std::max(worst, std::abs(z - p.z));
            p.z = z;
        }
    }
    return worst;
}

LaneGraph buildLaneGraph(const std::vector<const Road*>& roads, const std::vector<Intersection>& ixs) {
    LaneGraph G;
    std::unordered_map<EdgeKey, Claims, EdgeKeyHash> claims;
    for (const Intersection& ix : ixs)
        for (const IxLegGeom& g : ix.legs) claims[g.key].push_back({g.claim0, g.claim1});
    static const Claims none;
    std::unordered_map<EdgeKey, std::vector<int>, EdgeKeyHash> byRoad;
    std::unordered_map<EdgeKey, const Road*, EdgeKeyHash> roadOf;
    for (const Road* r : roads) {
        if (!r->finalized || r->pts.size() < 2 || r->roadZ.size() != r->pts.size()) continue;
        roadOf[r->key] = r;
        auto it = claims.find(r->key);
        const size_t first = G.lanes.size();
        roadLanes(G, *r, it == claims.end() ? none : it->second);
        for (size_t k = first; k < G.lanes.size(); ++k) byRoad[r->key].push_back((int)k);
    }
    // Lane changes: on each road side, lane i's neighbours i - 1 (its left:
    // a side's lanes run from the reference line outward, which is to the
    // right of travel on both sides) and i + 1, where both are there.
    for (auto& [key, ids] : byRoad)
        for (int a : ids)
            for (int b : ids) {
                LanePath &A = G.lanes[a], &B = G.lanes[b];
                if (A.side != B.side || std::abs(A.index - B.index) != 1) continue;
                const double lo = std::max(std::min(A.rs.front(), A.rs.back()), std::min(B.rs.front(), B.rs.back()));
                const double hi = std::min(std::max(A.rs.front(), A.rs.back()), std::max(B.rs.front(), B.rs.back()));
                if (hi - lo < 10.0) continue;
                // Road station to distance along a lane.
                auto along = [](const LanePath& L, double s) {
                    for (size_t k = 1; k < L.rs.size(); ++k) {
                        const double r0 = L.rs[k - 1], r1 = L.rs[k];
                        if ((s - r0) * (s - r1) <= 0 && r0 != r1) return L.s[k - 1] + (s - r0) / (r1 - r0) * (L.s[k] - L.s[k - 1]);
                    }
                    return std::abs(s - L.rs.front()) < std::abs(s - L.rs.back()) ? 0.0 : (double)L.s.back();
                };
                const bool fwd = A.side == 0;  // (side 0 runs toward +s)
                const double from = along(A, fwd ? lo : hi), to = along(A, fwd ? hi : lo);
                A.beside.push_back({b, (float)from, (float)to, (float)along(B, fwd ? lo : hi), B.index < A.index});
            }
    // Junctions: each leg's lanes arriving at its mouth and leaving it.
    for (size_t x = 0; x < ixs.size(); ++x) {
        const Intersection& ix = ixs[x];
        std::vector<std::vector<End>> arrive(ix.legs.size()), leave(ix.legs.size());
        for (size_t l = 0; l < ix.legs.size(); ++l) {
            const IxLegGeom& g = ix.legs[l];
            auto it = byRoad.find(g.key);
            if (it == byRoad.end()) continue;
            const double reach = std::max(std::abs(g.edgeL), std::abs(g.edgeR)) + 3.0;
            const V2 left{-g.dir.y, g.dir.x};
            for (int id : it->second) {
                const LanePath& L = G.lanes[id];
                const V2 e = xy(L.pts.back()), s = xy(L.pts.front());
                const V2 he = headAt(L, true), hs = headAt(L, false);
                if (dist(e, g.mouth) < reach && std::abs(dot(e - g.mouth, g.dir)) < 3.0 && dot(he, g.dir) < -0.7)
                    arrive[l].push_back({id, e, he});
                if (dist(s, g.mouth) < reach && std::abs(dot(s - g.mouth, g.dir)) < 3.0 && dot(hs, g.dir) > 0.7)
                    leave[l].push_back({id, s, hs});
            }
            // Inside out: arriving lanes lie left of dir (inside = nearest the
            // reference line), leaving lanes right of it.
            std::sort(arrive[l].begin(), arrive[l].end(), [&](const End& a, const End& b) { return dot(a.p - g.mouth, left) < dot(b.p - g.mouth, left); });
            std::sort(leave[l].begin(), leave[l].end(), [&](const End& a, const End& b) { return dot(a.p - g.mouth, left) > dot(b.p - g.mouth, left); });
        }
        const size_t first = G.lanes.size();
        junctionPaths(G, ix, (int)x, arrive, leave);
        junctionConflicts(G, ix, first);
    }
    // Loose ends along the roads: merge into / split off the nearest lane
    // heading the same way (a grid of lane points, 32 m cells).
    constexpr double kCell = 32.0, kNear = 6.5;
    std::unordered_map<uint64_t, std::vector<std::pair<int, int>>> grid;  // cell -> (lane, point)
    auto cellOf = [&](double x, double y) {
        return ((uint64_t)(uint32_t)(int32_t)std::floor(x / kCell) << 32) | (uint32_t)(int32_t)std::floor(y / kCell);
    };
    const size_t nRoad = G.lanes.size();
    for (size_t id = 0; id < nRoad; ++id)
        if (G.lanes[id].type == kLaneRoad)
            for (size_t k = 0; k < G.lanes[id].pts.size(); ++k) grid[cellOf(G.lanes[id].pts[k].x, G.lanes[id].pts[k].y)].push_back({(int)id, (int)k});
    // Nearest point on another road lane heading along h, within kNear of p:
    // the lane and the distance along it (false: none).
    auto nearest = [&](int self, V2 p, V2 h, int& lane, double& d) {
        double best = kNear;
        lane = -1;
        const int cx = (int)std::floor(p.x / kCell), cy = (int)std::floor(p.y / kCell);
        for (int j = cy - 1; j <= cy + 1; ++j)
            for (int i = cx - 1; i <= cx + 1; ++i) {
                auto it = grid.find(((uint64_t)(uint32_t)i << 32) | (uint32_t)j);
                if (it == grid.end()) continue;
                for (auto [id, k] : it->second) {
                    if (id == self) continue;
                    const LanePath& L = G.lanes[id];
                    if (k + 1 >= (int)L.pts.size()) continue;
                    const V2 a = xy(L.pts[k]), b = xy(L.pts[k + 1]), ab = b - a;
                    const double len = length(ab);
                    if (len < 1e-6 || dot(ab / len, h) < 0.85) continue;
                    const double t = std::clamp(dot(p - a, ab) / (len * len), 0.0, 1.0);
                    const double dd = dist(p, a + ab * t);
                    if (dd < best) best = dd, lane = id, d = L.s[k] + t * (L.s[k + 1] - L.s[k]);
                }
            }
        return lane >= 0;
    };
    for (size_t id = 0; id < nRoad; ++id) {
        LanePath& L = G.lanes[id];
        if (L.type != kLaneRoad || !L.out.empty()) continue;
        int to;
        double d;
        if (nearest((int)id, xy(L.pts.back()), headAt(L, true), to, d)) {
            const bool next = d < 1.0;  // (straight on into its start; else merging, 8 m on)
            link(G, (int)id, L.length(), to, next ? d : std::min(d + 8.0, G.lanes[to].length()), next ? kLinkNext : kLinkMerge);
        }
    }
    for (size_t id = 0; id < nRoad; ++id) {
        LanePath& L = G.lanes[id];
        if (L.type != kLaneRoad || L.in > 0) continue;
        int from;
        double d;
        if (nearest((int)id, xy(L.pts.front()), headAt(L, false), from, d)) {
            const bool next = d > G.lanes[from].length() - 1.0;  // (on from its end; else parting, 8 m back)
            link(G, from, next ? d : std::max(0.0, d - 8.0), (int)id, 0, next ? kLinkNext : kLinkSplit);
        }
    }
    std::unordered_map<EdgeKey, std::vector<V2>, EdgeKeyHash> mouths;
    for (const Intersection& ix : ixs)
        for (const IxLegGeom& g : ix.legs) mouths[g.key].push_back(g.mouth);
    // Dead ends (a road ending at no junction): from each lane ending there
    // a U-turn into the nearest lane of the road starting there the other
    // way (within 12 m): on past the end and round to the left, 4 m at the
    // least across.
    {
        auto atRoadEnd = [&](const LanePath& L, const LP3& p) {
            auto it = roadOf.find(L.road);
            if (it == roadOf.end()) return false;
            if (auto m = mouths.find(L.road); m != mouths.end())
                for (V2 q : m->second)
                    if (dist(q, xy(p)) < 40.0) return false;
            return dist(xy(p), it->second->pts.front()) < 25.0 || dist(xy(p), it->second->pts.back()) < 25.0;
        };
        const size_t n = G.lanes.size();
        for (size_t id = 0; id < n; ++id) {
            if (G.lanes[id].type != kLaneRoad || !G.lanes[id].out.empty() || G.lanes[id].pts.size() < 2 || !atRoadEnd(G.lanes[id], G.lanes[id].pts.back()))
                continue;
            const LanePath& L = G.lanes[id];
            const V2 p0 = xy(L.pts.back()), h0 = headAt(L, true);
            int best = -1;
            double bd = 12.0;
            for (int m : byRoad[L.road]) {
                const LanePath& M = G.lanes[m];
                if (M.side == L.side || M.pts.size() < 2 || dot(headAt(M, false), h0) > -0.7) continue;
                const double d = dist(xy(M.pts.front()), p0);
                if (d < bd) bd = d, best = m;
            }
            if (best < 0) continue;
            const LanePath& M = G.lanes[best];
            const V2 p3 = xy(M.pts.front()), h3 = headAt(M, false);
            const V2 lat = normalize((p3 - p0) - h0 * dot(p3 - p0, h0));
            const double R = std::max(4.0, 0.5 * dist(p0, p3) + 1.0);
            const LP3 A{0.5 * (p0.x + p3.x) + h0.x * R, 0.5 * (p0.y + p3.y) + h0.y * R, L.pts.back().z};
            LanePath U = curve(L.pts.back(), h0, A, lat, kLaneTurn), V = curve(A, lat, M.pts.front(), h3, kLaneTurn);
            U.pts.insert(U.pts.end(), V.pts.begin() + 1, V.pts.end());
            finish(U);
            U.speed = 4.0f, U.turn = 1, U.src = (int)id;
            const int u = add(G, std::move(U));
            link(G, (int)id, G.lanes[id].length(), u, 0, kLinkNext);
            link(G, u, G.lanes[u].length(), best, 0, kLinkNext);
            ++G.uturns;
        }
    }
    // Checks: loose ends (and whether their road ends there, at no
    // junction), junction paths off the pavement or tight.
    std::vector<std::vector<V2>> pavOf(ixs.size());
    for (size_t id = 0; id < G.lanes.size(); ++id) {
        const LanePath& L = G.lanes[id];
        auto roadEnd = [&](const LP3& p) {
            auto it = roadOf.find(L.road);
            if (L.type != kLaneRoad || it == roadOf.end()) return false;
            if (auto m = mouths.find(L.road); m != mouths.end())
                for (V2 q : m->second)
                    if (dist(q, xy(p)) < 40.0) return false;
            const Road& r = *it->second;
            return dist(xy(p), r.pts.front()) < 25.0 || dist(xy(p), r.pts.back()) < 25.0;
        };
        if (L.out.empty()) G.loose.push_back({L.pts.back(), (int)id, false, roadEnd(L.pts.back())});
        if (L.in == 0) G.loose.push_back({L.pts.front(), (int)id, true, roadEnd(L.pts.front())});
        if (L.type == kLaneRoad || L.ix < 0) continue;
        const Intersection& ix = ixs[L.ix];
        if (pavOf[L.ix].empty()) pavOf[L.ix] = pavement(ix);
        const std::vector<V2>& pav = pavOf[L.ix];
        const bool ring = ix.family == kIxRoundabout && ix.ringRadius > 0;
        const double worst = outside(L, pav.size() >= 3 ? pav : ix.outline, ix.pos, ring ? ix.ringRadius - ix.ringWidth : 0, ring ? ix.ringRadius : 0);
        const bool off = worst > 0.5;
        G.offPavement += off;
        if (off) G.offAt.push_back((int)id);
        double rmin = 1e30;
        for (size_t k = 1; k + 1 < L.pts.size(); ++k) {
            const V2 a = xy(L.pts[k - 1]), b = xy(L.pts[k]), c = xy(L.pts[k + 1]);
            const double ar = std::abs(cross(b - a, c - a));
            if (ar > 1e-9) rmin = std::min(rmin, dist(a, b) * dist(b, c) * dist(a, c) / (2 * ar));
        }
        G.sharp += rmin < 4.0;
    }
    // How fast each lane can be driven: its speed, or slower round its
    // tightest bend (the heading's turn between points 3 m either side).
    for (LanePath& L : G.lanes) {
        double kmax = 0;
        const size_t n = L.pts.size();
        if (n >= 3 && L.length() > 6.0) {
            auto head = [&](size_t a, size_t b) { return std::atan2(L.pts[b].y - L.pts[a].y, L.pts[b].x - L.pts[a].x); };
            size_t lo = 0, hi = 0;  // (the points 3 m behind and ahead of point k)
            for (size_t k = 1; k + 1 < n; ++k) {
                while (lo + 1 < k && L.s[k] - L.s[lo + 1] >= 3.0) ++lo;
                while (hi + 1 < n && L.s[hi] - L.s[k] < 3.0) ++hi;
                if (hi <= k || lo >= k || L.s[hi] - L.s[lo] < 4.0) continue;
                const double turn = std::abs(std::remainder(head(k, hi) - head(lo, k), 2 * M_PI));
                kmax = std::max(kmax, turn / (0.5 * (L.s[hi] - L.s[lo])));
            }
        }
        L.drive = (float)std::max(4.0, kmax > 1e-4 ? std::min((double)L.speed, std::sqrt(3.0 / kmax)) : (double)L.speed);
    }
    return G;
}

void reportLaneGraph(const LaneGraph& g) {
    int n[5] = {}, links[3] = {};
    double km[5] = {};
    for (const LanePath& L : g.lanes) {
        ++n[L.type], km[L.type] += L.length() / 1000.0;
        for (const LaneLink& k : L.out) ++links[k.type];
    }
    int besides = 0;  // lane-change neighbours
    for (const LanePath& L : g.lanes) besides += (int)L.beside.size();
    int looseEnd = 0, looseRoad = 0;
    for (const auto& l : g.loose) (l.roadEnd ? looseRoad : looseEnd)++;
    std::printf("lanes: road %d (%.1f km), turns %d, ring %d, entries %d, exits %d; links next %d split %d merge %d\n", n[0], km[0], n[1], n[2],
                n[3], n[4], links[0], links[1], links[2]);
    std::printf("lanes: lane-change neighbours %d; junction conflict points %d (of %d pairs of paths)\n", besides, g.conflicts, g.conflictPairs);
    std::printf("lanes: U-turns at dead ends %d", g.uturns);
    int shownU = 0;
    for (const LanePath& L : g.lanes)
        if (L.type == kLaneTurn && L.ix < 0 && shownU++ < 4) std::printf("%s (%.0f %.0f)", shownU == 1 ? ": at" : ",", L.pts[0].x, L.pts[0].y);
    std::printf("\n");
    std::printf("lanes: loose ends %d unexpected, %d where a road ends; junction paths off the pavement %d, tighter than 4 m %d\n", looseEnd,
                looseRoad, g.offPavement, g.sharp);
    {  // Where each kind of junction control is (the first few): for checking traffic there.
        const char* names[] = {"signals", "all-way stop", "two-way stop", "give way", "roundabout"};
        std::vector<int> seen[5];
        for (const LanePath& L : g.lanes) {
            if (L.ix < 0 || L.pts.empty()) continue;
            bool allStop = L.wait == kWaitStop;
            for (const LanePath::Conflict& q : L.conflicts) allStop &= q.rule == kFirstCome || g.lanes[q.other].wait == kWaitStop;
            const int kind = L.type == kLaneEntry ? 4 : L.wait == kWaitSignal ? 0 : L.wait == kWaitStop ? (allStop ? 1 : 2) : L.wait == kWaitYield ? 3 : -1;
            if (kind < 0 || std::find(seen[kind].begin(), seen[kind].end(), L.ix) != seen[kind].end()) continue;
            seen[kind].push_back(L.ix);
            if (seen[kind].size() <= 4) std::printf("lanes: %s at junction %d (%.0f %.0f)\n", names[kind], L.ix, L.pts[0].x, L.pts[0].y);
        }
    }
    std::vector<int> ixs;
    for (int id : g.offAt) ixs.push_back(g.lanes[id].ix);
    std::sort(ixs.begin(), ixs.end());
    for (size_t k = 0; k < ixs.size();) {
        size_t j = k;
        while (j < ixs.size() && ixs[j] == ixs[k]) ++j;
        const LanePath& L = g.lanes[g.offAt[0]];
        (void)L;
        std::printf("  off the pavement: junction %d, %zu paths\n", ixs[k], j - k);
        k = j;
    }
    int shown = 0;
    for (const auto& l : g.loose)
        if (!l.roadEnd && shown++ < 25)
            std::printf("  loose %s of lane %d (type %d, side %d, idx %d) at %.1f %.1f\n", l.start ? "start" : "end", l.lane, g.lanes[l.lane].type,
                        g.lanes[l.lane].side, g.lanes[l.lane].index, l.p.x, l.p.y);
}

}  // namespace rg
