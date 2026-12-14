#include "router.hpp"

#include <atomic>
#include <chrono>
#include <limits>
#include <mutex>
#include <queue>
#include <tuple>
#include <unordered_map>

namespace rg {
namespace {

struct Step { int dx, dy; double len; };
constexpr double kS2 = 1.4142135623730951, kS5 = 2.23606797749979;
// 16-neighborhood (including knight moves) gives 22.5-degree-ish headings
// instead of the 45-degree staircase of an 8-neighborhood.
constexpr Step kSteps[16] = {
    {1, 0, 1}, {0, 1, 1}, {-1, 0, 1}, {0, -1, 1},
    {1, 1, kS2}, {-1, 1, kS2}, {-1, -1, kS2}, {1, -1, kS2},
    {2, 1, kS5}, {1, 2, kS5}, {-1, 2, kS5}, {-2, 1, kS5},
    {-2, -1, kS5}, {-1, -2, kS5}, {1, -2, kS5}, {2, -1, kS5},
};

void boxBlur(std::vector<float>& v, int radius) {
    const int n = (int)v.size();
    if (radius < 1 || n < 3) return;
    std::vector<double> prefix(n + 1, 0.0);
    for (int i = 0; i < n; ++i) prefix[i + 1] = prefix[i] + v[i];
    for (int i = 0; i < n; ++i) {
        int lo = std::max(0, i - radius), hi = std::min(n - 1, i + radius);
        v[i] = (float)((prefix[hi + 1] - prefix[lo]) / (hi - lo + 1));
    }
}

// Lanes from importance, plus an extra lane near important nodes.
void buildLanes(const Params& P, const Edge& e, Road& road, const NodeEnd ends[2]) {
    if (e.lane) {  // a spur: one narrow lane each way, no lines, a bit of verge
        road.xs = CrossSection::road(1, e.laneWidth, 0.4f, 0.0f, false);
        road.xs.unmarked = true;
        return;
    }
    const SectionStyle& X = P.section[e.roadClass];
    const int base = X.lanes + (e.importance >= X.extraLaneImportance ? 1 : 0);
    CrossSection& xs = road.xs;
    xs = CrossSection::road(base, X.laneWidth, X.outerShoulder, X.innerShoulder, X.divided);
    const double L = road.align.length, taper = 300.0;
    const bool nearA = X.urbanLength > 0 && e.impA >= X.urbanImportance;
    const bool nearB = X.urbanLength > 0 && e.impB >= X.urbanImportance;
    for (int sd = 0; sd < 2; ++sd) {
        if (nearA && nearB && L < 2 * X.urbanLength + 2 * taper) {
            xs.add(sd, Lane::span(LaneKind::Aux, X.laneWidth, 0, L, 0, 0));
        } else {
            if (nearA) xs.add(sd, Lane::span(LaneKind::Aux, X.laneWidth, 0, std::min<double>(L, X.urbanLength), 0, taper));
            if (nearB) xs.add(sd, Lane::span(LaneKind::Aux, X.laneWidth, std::max<double>(0, L - X.urbanLength), L, taper, 0));
        }
    }
    // Left-turn bays: arriving at B travels +s (side 0); arriving at A, -s (side 1).
    const double bay = P.turnBayLength + P.turnBayTaper, stop = 15.0;
    if (ends[1].leftBay && L > bay + stop + 50)
        xs.add(0, Lane::span(LaneKind::Bay, X.laneWidth, L - stop - bay, L, P.turnBayTaper, 0));
    if (ends[0].leftBay && L > bay + stop + 50)
        xs.add(1, Lane::span(LaneKind::Bay, X.laneWidth, 0, stop + bay, 0, P.turnBayTaper));
}

// The section an edge is planned to have at one end.
JointSection plannedEnd(const Params& P, const Edge& e, bool atStart) {
    const SectionStyle& X = P.section[e.roadClass];
    JointSection j;
    j.lanes = X.lanes + (e.importance >= X.extraLaneImportance ? 1 : 0);
    j.added = X.urbanLength > 0 && (atStart ? e.impA : e.impB) >= X.urbanImportance ? 1 : 0;
    j.laneWidth = X.laneWidth;
    j.outerShoulder = X.outerShoulder;
    j.divided = X.divided;
    j.innerShoulder = X.divided ? X.innerShoulder : 0.0f;
    return j;
}

// Ends joined onto the next road: shaped to the section they share.
void meetJoints(Road& road) {
    const double L = road.align.length;
    const double drop = std::min(150.0, 0.3 * L), width = std::min(60.0, 0.2 * L), close = std::min(160.0, 0.3 * L);
    for (int k = 0; k < 2; ++k)
        if (road.link[k].on) road.xs.meet(k == 0, L, road.link[k].section, drop, width, close);
}

}  // namespace

JointSection jointSection(const Params& P, const Edge& a, bool aStart, const Edge& b, bool bStart) {
    const JointSection A = plannedEnd(P, a, aStart), B = plannedEnd(P, b, bStart);
    auto rank = [](const Edge& e) { return std::make_tuple(e.roadClass, e.importance, e.key.ax, e.key.ay, e.key.bx, e.key.by); };
    const JointSection& M = rank(a) > rank(b) ? A : B;
    JointSection j;
    j.lanes = std::min(A.lanes, B.lanes);
    j.added = std::min(A.added, B.added);
    j.laneWidth = M.laneWidth;
    j.outerShoulder = M.outerShoulder;
    j.divided = A.divided && B.divided;
    j.innerShoulder = j.divided ? M.innerShoulder : 0.0f;
    return j;
}

// Median: wide in open flat country, narrow in rough terrain and on structures.
void updateMedian(const Params& P, Road& road) {
    const SectionStyle& X = P.section[road.roadClass];
    CrossSection& xs = road.xs;
    const size_t n = road.pts.size();
    std::vector<float> med(n, 0.0f);
    if (xs.divided()) {
        std::vector<float> rough(n);
        for (size_t i = 0; i < n; ++i) rough[i] = road.kind[i] != kGround ? 1.0f : road.crossSlope[i];
        boxBlur(rough, std::max(1, (int)(400.0 / road.step)));
        for (size_t i = 0; i < n; ++i)
            med[i] = (float)lerp(X.medianMax, X.medianMin, smoothstep(0.02, 0.10, rough[i]));
        // Median width changes no faster than 1:40, like a real taper.
        const float rate = (float)road.step / 40.0f;
        for (size_t i = 1; i < n; ++i) med[i] = std::clamp(med[i], med[i - 1] - rate, med[i - 1] + rate);
        for (size_t i = n - 1; i-- > 0;) med[i] = std::clamp(med[i], med[i + 1] - rate, med[i + 1] + rate);
        // Ends at the class minimum, so a road continuing from this one
        // (worked out independently) meets it with the same median; closed
        // where it joins an undivided road.
        const float endA = road.link[0].on && !road.link[0].section.divided ? 0.0f : (float)X.medianMin;
        const float endB = road.link[1].on && !road.link[1].section.divided ? 0.0f : (float)X.medianMin;
        for (size_t i = 0; i < n; ++i)
            med[i] = std::min({med[i], endA + rate * (float)i, endB + rate * (float)(n - 1 - i)});
        xs.setMedian(med, road.step);
    }
    road.nominalWidth = nominalWidth(road);
}

float nominalWidth(const Road& r) {
    // Through lanes, shoulders and the median, on average (not added lanes or bays).
    const CrossSection& xs = r.xs;
    const size_t n = std::max<size_t>(1, r.pts.size());
    double w = 0;
    for (size_t i = 0; i < n; ++i) {
        const double s = i * r.step;
        for (int sd = 0; sd < 2; ++sd)
            w += xs.pavedEdge(sd, s) - xs.width(sd, LaneKind::Aux, s) - xs.width(sd, LaneKind::Bay, s);
    }
    return (float)(w / n);
}

void applyProfile(const Params& P, const Terrain& T, Road& road, const std::vector<ProfileConstraint>& cons,
                  const std::vector<std::pair<double, double>>& forcedBridges, bool steep) {
    const RouteStyle& S = P.style[road.roadClass];
    const ProfileStyle ps{steep ? std::max(S.maxGrade, S.steepGrade) : S.maxGrade, S.smoothing, S.designSpeed, S.profileTolerance, T.waterLevel, S.bridgeHeight};
    road.profile = fitProfile(road.terrainZ, road.step, ps, cons, road.waterZ.size() == road.terrainZ.size() ? &road.waterZ : nullptr);
    const size_t n = road.pts.size();
    road.roadZ.resize(n);
    for (size_t i = 0; i < n; ++i) road.roadZ[i] = (float)road.profile.z(i * road.step);

    // Ground over a tunnel's tube, above its roof: the least of over the
    // middle and over each wall (on a side-hill one wall may be in the open).
    const TunnelShape tsh = tunnelShape(road.roadClass);
    auto roofAt = [&](size_t i) {
        const double sv = i * road.step;
        return tsh.roof(0.5 * (road.xs.pavedEdge(0, sv) + road.xs.pavedEdge(1, sv)) + tsh.side);
    };
    auto cover = [&](size_t i) {
        const double sv = i * road.step;
        double c = road.terrainZ[i];
        for (int sd = 0; sd < 2; ++sd) {
            const double o = road.xs.pavedEdge(sd, sv) + tsh.side;
            const V2 p = road.pts[i] + road.normals[i] * (sd == 1 ? o : -o);
            c = std::min(c, T.height(p.x, p.y));
        }
        return c - road.roadZ[i] - roofAt(i);
    };
    // The same, with the walls' ground averaged (on a sidehill: the tube
    // half buried, standing out of the slope on the low side).
    auto coverMean = [&](size_t i) {
        const double sv = i * road.step;
        double c = 0;
        for (int sd = 0; sd < 2; ++sd) {
            const double o = road.xs.pavedEdge(sd, sv) + tsh.side;
            const V2 p = road.pts[i] + road.normals[i] * (sd == 1 ? o : -o);
            c += 0.5 * T.height(p.x, p.y);
        }
        return std::min((double)road.terrainZ[i], c) - road.roadZ[i] - roofAt(i);
    };
    // Classify; drop structures too short to be worth building.
    road.kind.assign(n, kGround);
    for (size_t i = 0; i < n; ++i) {
        const float diff = road.roadZ[i] - road.terrainZ[i];
        if (diff > S.bridgeHeight) road.kind[i] = kBridge;
        else if (diff < -S.tunnelDepth && cover(i) > 3.0) road.kind[i] = kTunnel;
    }
    const size_t minRun = std::max<size_t>(2, (size_t)(60.0 / road.step));
    for (size_t i = 0; i < n;) {
        size_t j = i;
        while (j < n && road.kind[j] == road.kind[i]) ++j;
        if (road.kind[i] != kGround && j - i < minRun)
            std::fill(road.kind.begin() + i, road.kind.begin() + j, (uint8_t)kGround);
        i = j;
    }
    // Tunnels run out to their portals: as far as the hillside still comes
    // halfway up the tube at both walls. The approach cutting stays shallow;
    // the tube stands out of the slope there, in its own shell. Two close
    // together become one.
    {
        // (Not into the last stretch before a junction: the junction takes
        // that over, and the portal needs ground in front of it.)
        const size_t endClear = (size_t)std::ceil(35.0 / road.step);
        auto deep = [&](size_t i) { return i >= endClear && i + endClear < n && coverMean(i) > -0.5 * roofAt(i); };
        std::vector<uint8_t> k0 = road.kind;
        for (size_t i = 0; i < n; ++i) {
            if (k0[i] != kTunnel) continue;
            if (i > 0 && k0[i - 1] != kTunnel)
                for (size_t j = i; j-- > 0 && road.kind[j] == kGround && deep(j);) road.kind[j] = kTunnel;
            if (i + 1 < n && k0[i + 1] != kTunnel)
                for (size_t j = i + 1; j < n && road.kind[j] == kGround && deep(j); ++j) road.kind[j] = kTunnel;
        }
        const size_t maxGap = (size_t)(80.0 / road.step);
        for (size_t i = 0; i < n;) {
            size_t j = i;
            while (j < n && road.kind[j] == road.kind[i]) ++j;
            if (road.kind[i] == kGround && i > 0 && j < n && road.kind[i - 1] == kTunnel && road.kind[j] == kTunnel && j - i <= maxGap) {
                bool under = true;
                for (size_t q = i; q < j; ++q) under &= cover(q) > 0.5;
                if (under) std::fill(road.kind.begin() + i, road.kind.begin() + j, (uint8_t)kTunnel);
            }
            i = j;
        }
    }
    // Over a river: a bridge wherever the deck is above the water (a tunnel
    // under it stays), at least a minimum run long, out onto the banks.
    if (road.waterZ.size() == n)
        for (size_t i = 0; i < n;) {
            if (!(road.terrainZ[i] < road.waterZ[i] && road.roadZ[i] > road.waterZ[i])) { ++i; continue; }
            size_t j = i;
            while (j < n && road.terrainZ[j] < road.waterZ[j] && road.roadZ[j] > road.waterZ[j]) ++j;
            const size_t pad = 1 + (minRun > j - i ? (minRun - (j - i) + 1) / 2 : 0);
            for (size_t q = i >= pad ? i - pad : 0; q < std::min(n, j + pad); ++q)
                if (road.kind[q] != kTunnel) road.kind[q] = kBridge;
            i = j;
        }
    // Overpass decks over other roads, whatever the terrain says.
    for (auto [s0, s1] : forcedBridges)
        for (size_t i = (size_t)std::max(0.0, std::floor(s0 / road.step)); i < n && i * road.step <= s1; ++i)
            road.kind[i] = kBridge;

    road.bridgeLength = road.tunnelLength = 0;
    road.maxGrade = 0;
    for (size_t i = 1; i < n; ++i) {
        if (road.kind[i] == kBridge) road.bridgeLength += road.step;
        if (road.kind[i] == kTunnel) road.tunnelLength += road.step;
        road.maxGrade = std::max(road.maxGrade, (float)(std::abs(road.roadZ[i] - road.roadZ[i - 1]) / road.step));
    }
    updateMedian(P, road);
}

namespace {
// Whether a routed spur is worth building: it reached a road, not much
// longer than planned, no tunnel, bridges only over water, no steeper than
// 17 %, and crossing no road on the way (the search's long steps can hop
// over one).
bool spurOk(const RouteRequest& rq, const Road& r) {
    const Edge& e = rq.edge;
    if (r.junctions.empty() || r.align.length > 1.5 * dist(e.a, e.b) + 200.0 || r.maxGrade > 0.17) return false;
    const size_t n = r.pts.size();
    for (size_t i = 0; i < n; ++i) {
        if (r.kind[i] == kTunnel) return false;
        if (r.kind[i] == kBridge) {  // over water somewhere in this run?
            size_t j = i;
            bool wet = false;
            while (j < n && r.kind[j] == kBridge) wet |= r.terrainZ[j] < r.waterZ[j], ++j;
            if (!wet) return false;
            i = j;
        }
    }
    auto crosses = [](V2 a, V2 b, V2 c, V2 d) {
        const double d1 = cross(b - a, c - a), d2 = cross(b - a, d - a), d3 = cross(d - c, a - c), d4 = cross(d - c, b - c);
        return ((d1 > 0) != (d2 > 0)) && ((d3 > 0) != (d4 > 0));
    };
    const size_t last = n > 4 ? n - 4 : 0;  // (not its own T at the end)
    Box rb;
    for (size_t i = 0; i < last; ++i) rb.add(r.pts[i]);
    for (const Obstacle& o : rq.obstacles)
        for (size_t k = 0; k + 1 < o.pts.size(); ++k) {
            if (!rb.expanded(o.step).contains(o.pts[k])) continue;
            for (size_t i = 0; i + 1 < last; ++i)
                if (crosses(r.pts[i], r.pts[i + 1], o.pts[k], o.pts[k + 1])) return false;
        }
    return true;
}
}  // namespace

// The shared cache: 32x32-point chunks of the grid (keyed by the grid step
// and the chunk's indices), each value written once (racing writers write
// the same value); chunks found through 64 locked shards.
class RouteCache {
public:
    static constexpr int kC = 32;
    struct Chunk {
        std::atomic<float> h[kC * kC], cs[kC * kC], rw[kC * kC];
        Chunk() {
            for (int i = 0; i < kC * kC; ++i)
                h[i].store(std::numeric_limits<float>::quiet_NaN(), std::memory_order_relaxed), cs[i] = 0, rw[i] = 0;
        }
    };
    // The chunk holding grid point (gx, gy) at this step, and its index in it.
    Chunk& at(double step, int64_t gx, int64_t gy, int& idx) {
        const int64_t cx = gx >= 0 ? gx / kC : -((-gx - 1) / kC) - 1, cy = gy >= 0 ? gy / kC : -((-gy - 1) / kC) - 1;
        idx = (int)((gy - cy * kC) * kC + (gx - cx * kC));
        uint64_t k = (uint64_t)(uint32_t)(int32_t)cx * 0x9E3779B97F4A7C15ull ^ (uint64_t)(uint32_t)(int32_t)cy * 0xC2B2AE3D27D4EB4Full ^
                     (uint64_t)(step * 16.0) * 0x165667B19E3779F9ull;
        k ^= k >> 29;
        Shard& s = shards_[k & 63];
        std::lock_guard lk(s.mx);
        auto& c = s.map[k];
        if (!c) c = std::make_unique<Chunk>();
        return *c;
    }

private:
    struct Shard { std::mutex mx; std::unordered_map<uint64_t, std::unique_ptr<Chunk>> map; };
    Shard shards_[64];
};
std::shared_ptr<RouteCache> makeRouteCache() { return std::make_shared<RouteCache>(); }

namespace {
// The terrain at the search's grid points (height, countryside, water to
// bridge), filled as the search reaches them; the same grid for every pass
// over one request, so passes after the first reuse it.
struct RouteGrid { std::vector<float> heights, hills, waters; };

// One routing pass; structMul scales the cost of grades past the design
// grade (where the road can't follow the ground: bridges, tunnels).
Road routeOnce(const Params& P, const Terrain& T, const RouteRequest& rq, double structMul, RouteGrid& grid) {
    auto t0 = std::chrono::steady_clock::now();
    const Edge& e = rq.edge;
    const RouteStyle& S = P.style[e.roadClass];
    const double h = e.lane ? 30.0 : P.gridStep;  // (spurs are short: a finer grid)
    const double L = dist(e.a, e.b);
    const double lead = std::clamp(S.preferredRadius * 0.25, 150.0, 600.0);
    const V2 leadA = rq.hasStartDir ? e.a + rq.startDir * lead : e.a;
    const V2 leadB = rq.hasEndDir ? e.b - rq.endDir * lead : e.b;

    // Search region: ellipse with foci at the endpoints (keep in sync with
    // Network::corridorRadius).
    const double focalSum = std::max(L * S.ellipse, L + 2 * lead + 4 * h);
    const double semi = focalSum * 0.5;
    const V2 c = (e.a + e.b) * 0.5;
    const int64_t gx0 = (int64_t)std::floor((c.x - semi) / h), gy0 = (int64_t)std::floor((c.y - semi) / h);
    const int64_t gx1 = (int64_t)std::ceil((c.x + semi) / h), gy1 = (int64_t)std::ceil((c.y + semi) / h);
    const int W = (int)(gx1 - gx0 + 1), H = (int)(gy1 - gy0 + 1);
    const size_t N = (size_t)W * H;

    auto worldOf = [&](int idx) { return V2{(double)(gx0 + idx % W) * h, (double)(gy0 + idx / W) * h}; };
    auto gridOf = [&](V2 p) {
        int ix = std::clamp((int)(std::llround(p.x / h) - gx0), 0, W - 1);
        int iy = std::clamp((int)(std::llround(p.y / h) - gy0), 0, H - 1);
        return iy * W + ix;
    };
    auto inEllipse = [&](V2 p) { return dist(p, e.a) + dist(p, e.b) <= focalSum; };

    // Height, countryside and the water to bridge at each grid point (lakes
    // and rivers too), filled together: one river lookup serves both.
    if (grid.heights.size() != N) {
        grid.heights.assign(N, std::numeric_limits<float>::quiet_NaN());
        grid.hills.assign(N, 0.0f);
        grid.waters.assign(N, 0.0f);
    }
    std::vector<float>&heights = grid.heights, &hills = grid.hills, &waters = grid.waters;
    auto heightAt = [&](int idx) {
        float& v = heights[idx];
        if (std::isnan(v)) {
            if (rq.cache) {  // (shared with the other roads)
                int at;
                RouteCache::Chunk& c = rq.cache->at(h, gx0 + idx % W, gy0 + idx / W, at);
                const float got = c.h[at].load(std::memory_order_acquire);
                if (!std::isnan(got)) {
                    hills[idx] = c.cs[at].load(std::memory_order_relaxed), waters[idx] = c.rw[at].load(std::memory_order_relaxed);
                    return v = got;
                }
                const V2 p = worldOf(idx);
                double cs, rw;
                v = (float)T.sample(p.x, p.y, &cs, &rw);
                hills[idx] = (float)cs, waters[idx] = (float)rw;
                c.cs[at].store((float)cs, std::memory_order_relaxed), c.rw[at].store((float)rw, std::memory_order_relaxed);
                c.h[at].store(v, std::memory_order_release);
                return v;
            }
            const V2 p = worldOf(idx);
            double cs, rw;
            v = (float)T.sample(p.x, p.y, &cs, &rw);
            hills[idx] = (float)cs, waters[idx] = (float)rw;
        }
        return v;
    };

    // Separation buffer around every road routed before this one (except in
    // the towns at our own nodes, where roads have to come together).
    std::vector<uint8_t> nearRoad(N, 0);
    const double town2 = (double)P.townRadius * P.townRadius;
    for (const Obstacle& o : rq.obstacles) {
        const double buf = P.separation + o.halfWidth;
        const int r = (int)std::ceil(buf / h);
        const size_t stride = std::max<size_t>(1, (size_t)(h / 3.0 / o.step));
        for (size_t k = 0; k < o.pts.size(); k += stride) {
            const V2 p = o.pts[k];
            const int64_t ix = std::llround(p.x / h) - gx0, iy = std::llround(p.y / h) - gy0;
            if (ix < -r || iy < -r || ix >= W + r || iy >= H + r) continue;
            for (int64_t y = std::max<int64_t>(0, iy - r); y <= std::min<int64_t>(H - 1, iy + r); ++y)
                for (int64_t x = std::max<int64_t>(0, ix - r); x <= std::min<int64_t>(W - 1, ix + r); ++x) {
                    const int idx = (int)(y * W + x);
                    const V2 q = worldOf(idx);
                    if (dist2(q, p) > buf * buf || dist2(q, e.a) < town2 || dist2(q, e.b) < town2) continue;
                    nearRoad[idx] = 1;
                }
        }
    }

    // Branch candidates: instead of building a second road out of town along
    // the same corridor, start (or end) on a compatible road that passes
    // through our node, after "riding" it for a while.
    struct Branch { int cell; float cost; int obstacle; size_t sample; int ride; };  // ride: +1/-1 along the host, away from our node
    auto branchesAt = [&](V2 node, V2 otherEnd, const RouteRequest::Stagger& st) {
        std::vector<Branch> out;
        const V2 ux = normalize(otherEnd - node);
        const bool fw = e.roadClass == kFreeway;
        if (st.on) {  // staggered: only a T on the host, near the planned offset
            for (size_t oi = 0; oi < rq.obstacles.size(); ++oi) {
                const Obstacle& o = rq.obstacles[oi];
                if (!(o.key == st.host) || o.pts.size() < 3) continue;
                const bool fromStart = dist2(o.pts.front(), node) <= dist2(o.pts.back(), node);
                for (double s = std::max(60.0, st.offset - 60.0); s <= st.offset + 60.0; s += h / 3.0) {
                    const size_t i = (size_t)std::lround(s / o.step);
                    if (i + 2 >= o.pts.size()) break;
                    const size_t k = fromStart ? i : o.pts.size() - 1 - i;
                    if (!o.kind.empty() && o.kind[k] != kGround) continue;
                    if (!o.z.empty() && k > 0 && std::abs(o.z[k + 1] - o.z[k - 1]) / (2 * o.step) > 0.06) continue;
                    out.push_back({gridOf(o.pts[k]), (float)(std::abs(s - st.offset) * 2.0), (int)oi, k, fromStart ? 1 : -1});
                }
            }
            return out;
        }
        const double cosMax = std::cos((fw ? P.freewayBranchAngle : P.branchAngle) * M_PI / 180.0);
        for (size_t oi = 0; oi < rq.obstacles.size(); ++oi) {
            const Obstacle& o = rq.obstacles[oi];
            if ((o.roadClass == kFreeway) != (e.roadClass == kFreeway) || o.pts.empty()) continue;
            size_t cIdx = 0;
            double best = 1e300;
            for (size_t k = 0; k < o.pts.size(); ++k)
                if (double d2 = dist2(o.pts[k], node); d2 < best) { best = d2; cIdx = k; }
            if (best > 300.0 * 300.0) continue;  // doesn't pass through our node
            const size_t span = (size_t)(P.branchRange / o.step), skip = (size_t)((fw ? P.freewayBranchMin : 500.0) / o.step);
            const size_t stride = std::max<size_t>(1, (size_t)(h / 2.0 / o.step));
            const size_t k0 = cIdx > span ? cIdx - span : 0, k1 = std::min(o.pts.size() - 1, cIdx + span);
            for (size_t k = k0; k <= k1; k += stride) {
                const size_t along = k > cIdx ? k - cIdx : cIdx - k;
                if (along < skip || !inEllipse(o.pts[k])) continue;
                // Not off a bridge, out of a tunnel, or on a steep grade.
                if (!o.kind.empty() && o.kind[k] != kGround) continue;
                if (fw && !o.kind.empty()) {  // a freeway split needs open ground for its ramps
                    const size_t r = (size_t)(600.0 / o.step);
                    bool open = true;
                    for (size_t q = k > r ? k - r : 0; q <= std::min(o.kind.size() - 1, k + r) && open; ++q) open = o.kind[q] == kGround;
                    if (!open) continue;
                }
                if (!o.z.empty() && k > 0 && k + 1 < o.z.size() &&
                    std::abs(o.z[k + 1] - o.z[k - 1]) / (2 * o.step) > (fw ? 0.055 : 0.04)) continue;
                if (dot(normalize(o.pts[k] - node), ux) < cosMax) continue;  // rides away from where we're going
                const int ride = k > cIdx ? 1 : -1;
                if (fw) {  // and the host still heads our way there, so we split off it rather than turn back
                    const size_t ka = k > 0 ? k - 1 : 0, kb = std::min(o.pts.size() - 1, k + 1);
                    const V2 hd = normalize(o.pts[kb] - o.pts[ka]) * (double)ride;
                    if (dot(hd, normalize(otherEnd - o.pts[k])) < cosMax) continue;
                }
                out.push_back({gridOf(o.pts[k]), (float)(P.rideFactor * along * o.step + (fw ? P.freewayJunctionCost : P.junctionCost)), (int)oi, k, ride});
            }
        }
        return out;
    };
    // A spur ends on whichever road it reaches first: every point on every
    // obstacle road but a freeway (on the ground, not too steep, clear of
    // its ends, where other junctions are).
    auto anyRoad = [&] {
        std::vector<Branch> out;
        for (size_t oi = 0; oi < rq.obstacles.size(); ++oi) {
            const Obstacle& o = rq.obstacles[oi];
            if (o.roadClass == kFreeway || o.pts.size() < 12) continue;
            const size_t stride = std::max<size_t>(1, (size_t)(h / 3.0 / o.step)), clear = (size_t)(60.0 / o.step);
            for (size_t k = clear; k + clear < o.pts.size(); k += stride) {
                if (!o.kind.empty() && o.kind[k] != kGround) continue;
                if (!o.z.empty() && std::abs(o.z[k + 1] - o.z[k - 1]) / (2 * o.step) > 0.08) continue;
                out.push_back({gridOf(o.pts[k]), 0.0f, (int)oi, k, 1});
            }
        }
        return out;
    };
    const std::vector<Branch> startBr = branchesAt(e.a, e.b, rq.stagger[0]);
    const std::vector<Branch> endBr = rq.toAnyRoad ? anyRoad() : branchesAt(e.b, e.a, rq.stagger[1]);
    // A staggered end with somewhere to go doesn't reach the node at all.
    const bool noNodeA = rq.stagger[0].on && !startBr.empty();
    const bool noNodeB = rq.toAnyRoad || (rq.stagger[1].on && !endBr.empty());
    // Spurs can't cross a freeway.
    std::vector<uint8_t> blocked;
    if (rq.toAnyRoad) {
        blocked.assign(N, 0);
        for (const Obstacle& o : rq.obstacles) {
            if (o.roadClass != kFreeway) continue;
            const double buf = o.halfWidth + 20.0;
            const int r = (int)std::ceil(buf / h);
            for (size_t k = 0; k < o.pts.size(); k += std::max<size_t>(1, (size_t)(h / 3.0 / o.step))) {
                const int64_t ix = std::llround(o.pts[k].x / h) - gx0, iy = std::llround(o.pts[k].y / h) - gy0;
                for (int64_t y = std::max<int64_t>(0, iy - r); y <= std::min<int64_t>(H - 1, iy + r); ++y)
                    for (int64_t x = std::max<int64_t>(0, ix - r); x <= std::min<int64_t>(W - 1, ix + r); ++x)
                        if (dist2(worldOf((int)(y * W + x)), o.pts[k]) <= buf * buf) blocked[y * W + x] = 1;
            }
        }
    }

    // A* with several sources (our node or a branch point) and several goals,
    // joined through a virtual super-goal.
    const int SUPER = (int)N;
    const float INF = std::numeric_limits<float>::infinity();
    std::vector<float> g(N + 1, INF);
    std::vector<int> parent(N + 1, -1), srcOf(N, -1), termOf(N, -1);
    std::vector<uint8_t> closed(N + 1, 0);
    std::vector<float> term(N, INF);
    const double goalSlack = endBr.empty() ? 0.0 : rq.stagger[1].on ? rq.stagger[1].offset + 300.0 + lead : P.branchRange + 300.0 + lead;
    auto heur = [&](V2 p) { return (float)(P.heuristicWeight * std::max(0.0, dist(p, endBr.empty() ? leadB : e.b) - goalSlack)); };

    struct QN { float f; int idx; bool operator>(const QN& o) const { return f > o.f; } };
    std::priority_queue<QN, std::vector<QN>, std::greater<QN>> open;
    auto addSource = [&](int cell, float cost, int tag) {
        if (cost < g[cell]) {
            g[cell] = cost;
            srcOf[cell] = tag;
            parent[cell] = -1;
            open.push({cost + heur(worldOf(cell)), cell});
        }
    };
    if (!noNodeA) addSource(gridOf(leadA), 0.0f, -2);
    for (size_t i = 0; i < startBr.size(); ++i) addSource(startBr[i].cell, startBr[i].cost, (int)i);
    if (!noNodeB) {
        term[gridOf(leadB)] = 0.0f;
        termOf[gridOf(leadB)] = -2;
    }
    for (size_t i = 0; i < endBr.size(); ++i)
        if (endBr[i].cost < term[endBr[i].cell]) { term[endBr[i].cell] = endBr[i].cost; termOf[endBr[i].cell] = (int)i; }

    auto waterAt = [&](int idx) {
        heightAt(idx);
        return waters[idx];
    };
    // A spur winds like a farm lane round fields: soft patches (~170 m
    // across, the world's, so neighbouring spurs agree) cost more to cross.
    std::vector<float> meander(e.lane ? N : 0, std::numeric_limits<float>::quiet_NaN());
    auto meanderAt = [&](int idx) {
        float& m = meander[idx];
        if (std::isnan(m)) {
            const V2 p = worldOf(idx);
            m = (float)smoothstep(0.05, 0.45, gradientNoise(p.x / 170.0, p.y / 170.0, hashCombine(P.seed, 0x3ea9d)));
        }
        return m;
    };
    int expanded = 0;
    bool found = false;
    while (!open.empty()) {
        const int u = open.top().idx;
        open.pop();
        if (closed[u]) continue;
        closed[u] = 1;
        if (u == SUPER) { found = true; break; }
        ++expanded;
        if (term[u] < INF && g[u] + term[u] < g[SUPER]) {
            g[SUPER] = g[u] + term[u];
            parent[SUPER] = u;
            open.push({g[SUPER], SUPER});
        }

        const int ux = u % W, uy = u / W;
        // Over water the road is a level bridge deck: grades see the water surface, not the lake bed.
        const float hu = std::max(heightAt(u), waterAt(u));
        for (const Step& s : kSteps) {
            const int nx = ux + s.dx, ny = uy + s.dy;
            if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
            const int v = ny * W + nx;
            if (closed[v] || (!blocked.empty() && blocked[v])) continue;
            const V2 pv = worldOf(v);
            if (term[v] == INF && !inEllipse(pv)) continue;

            const double d = h * s.len;
            const float hv = std::max(heightAt(v), waterAt(v));
            const double r = std::abs(hv - hu) / d / S.maxGrade;  // grade relative to design grade
            const double rc = std::min(r, 1.0);
            double cost = 1.0 + S.slopeWeight * rc * rc + S.structureWeight * structMul * std::max(0.0, r - 1.0);
            if (heightAt(u) < waterAt(u) || heightAt(v) < waterAt(v)) cost += S.waterPenalty;
            cost += S.hillAvoid * 0.5 * (hills[u] + hills[v]);  // heightAt filled both
            if (nearRoad[v]) cost += P.nearPenalty;
            if (e.lane) cost += P.spurMeander * 0.5 * (meanderAt(u) + meanderAt(v));

            const float ng = (float)(g[u] + d * cost);
            if (ng < g[v]) {
                g[v] = ng;
                parent[v] = u;
                open.push({ng + heur(pv), v});
            }
        }
    }

    Road road;
    road.key = e.key;
    road.roadClass = e.roadClass;
    road.lane = e.lane;
    if (rq.toAnyRoad) {  // a spur: give up rather than build a silly one
        double near = 1e300;
        for (const Obstacle& o : rq.obstacles)
            for (const V2& p : o.pts) near = std::min(near, dist2(p, e.a));
        if (!found || std::sqrt(near) < 80.0) {
            road.failed = true;
            return road;
        }
    }
    road.importance = e.importance;
    road.expanded = expanded;
    road.straightLength = L;
    road.nodeA = e.a;
    road.nodeB = e.b;

    // Reconstruct: [node, lead point] or a branch point, grid cells, then the same at the end.
    // A branch leaves its host between 70 and 110 degrees: a lead point
    // along that heading, toward where the path actually goes.
    auto squareBranch = [&](const Obstacle& o, size_t k, V2 J, V2 toward, int ride) {
        const size_t k0 = k > 0 ? k - 1 : 0, k1 = std::min(o.pts.size() - 1, k + 1);
        const V2 t = normalize(o.pts[k1] - o.pts[k0]);
        V2 d = normalize(toward - J);
        // A freeway splits off in the direction it was riding; other roads
        // just leave on whichever side faces their path.
        const V2 tt = e.roadClass == kFreeway ? t * (double)ride : (dot(d, t) >= 0 ? t : t * -1.0);
        const double a = std::acos(std::clamp(dot(d, tt), -1.0, 1.0));
        const double sg = tt.x * d.y - tt.y * d.x >= 0 ? 1.0 : -1.0;
        auto rot = [&](double ang) {
            return V2{tt.x * std::cos(sg * ang) - tt.y * std::sin(sg * ang), tt.x * std::sin(sg * ang) + tt.y * std::cos(sg * ang)};
        };
        if (e.roadClass == kFreeway) {  // a freeway splits off at a shallow angle
            const double lo = P.freewayDiverge[0] * M_PI / 180.0, hi = P.freewayDiverge[1] * M_PI / 180.0;
            return J + rot(std::clamp(a, lo, hi)) * 400.0;
        }
        const double minA = P.minApproachAngle * M_PI / 180.0;
        if (a < minA) d = rot(minA);
        return J + d * (e.lane ? 20.0 : std::clamp(S.preferredRadius * 0.12, 60.0, 150.0));
    };
    std::vector<int> cells;
    if (found)
        for (int v = parent[SUPER]; v != -1; v = parent[v]) cells.push_back(v);
    std::reverse(cells.begin(), cells.end());
    std::vector<V2> raw;
    bool lockStart = false, lockEnd = false;
    if (cells.empty()) {
        raw = {e.a, e.b};
    } else {
        if (int b = srcOf[cells.front()]; b >= 0) {
            const Obstacle& o = rq.obstacles[startBr[b].obstacle];
            const V2 J = o.pts[startBr[b].sample];
            raw.push_back(J);
            if (cells.size() > 2) { raw.push_back(squareBranch(o, startBr[b].sample, J, worldOf(cells[2]), startBr[b].ride)); lockStart = true; }
            road.junctions.push_back({o.key, J, startBr[b].sample * o.step, true});
        } else {
            raw.push_back(e.a);
            if (rq.hasStartDir) { raw.push_back(leadA); lockStart = road.throughStart = true; }
        }
        for (size_t i = 1; i + 1 < cells.size(); ++i) raw.push_back(worldOf(cells[i]));
        if (int b = termOf[cells.back()]; b >= 0) {
            const Obstacle& o = rq.obstacles[endBr[b].obstacle];
            const V2 J = o.pts[endBr[b].sample];
            if (cells.size() > 2) { raw.push_back(squareBranch(o, endBr[b].sample, J, worldOf(cells[cells.size() - 3]), endBr[b].ride)); lockEnd = true; }
            raw.push_back(J);
            road.junctions.push_back({o.key, J, endBr[b].sample * o.step, false});
        } else {
            if (rq.hasEndDir) { raw.push_back(leadB); lockEnd = road.throughEnd = true; }
            raw.push_back(e.b);
        }
    }

    // Horizontal alignment, then sample it evenly.
    // (A spur: tight curves, so it keeps its bends round the patches.)
    const AlignmentStyle as = e.lane ? AlignmentStyle{40.0, 30.0, 200.0, S.spiralRatio, 40.0, 20.0, S.emax, true}
                                     : AlignmentStyle{S.designSpeed, S.minRadius, S.preferredRadius, S.spiralRatio,
                                                      S.maxSpiral, S.piTolerance, S.emax, e.roadClass == kCountry};  // switchbacks: country roads only
    road.align = fitAlignment(raw, as, lockStart, lockEnd);
    road.designSpeed = (float)as.designSpeed;
    const double alen = road.align.length;
    const size_t n = std::max<size_t>(2, (size_t)std::ceil(alen / P.sampleStep) + 1);
    road.step = alen / (n - 1);
    std::vector<V2>& pts = road.pts;
    pts.resize(n);
    road.normals.resize(n);
    road.curvature.resize(n);
    road.bank.resize(n);
    for (size_t i = 0; i < n; ++i) {
        Pose ps = road.align.at(i * road.step);
        pts[i] = ps.p;
        road.normals[i] = {-std::sin(ps.heading), std::cos(ps.heading)};
        road.curvature[i] = (float)ps.curvature;
        road.bank[i] = (float)superelevation(ps.curvature, S.designSpeed, S.emax);
    }
    for (const Curve& c : road.align.curves) {
        road.minRadius = road.minRadius == 0 ? (float)c.radius : std::min(road.minRadius, (float)c.radius);
        if (c.speedKmh < S.designSpeed - 0.5f) ++road.advisoryCurves;
    }

    std::vector<double> ds(n, road.step);  // spacing to previous sample
    ds[0] = 0;

    // Terrain along the road and across it (for the median).
    road.terrainZ.resize(n);
    road.waterZ.resize(n);
    road.crossSlope.resize(n);
    for (size_t i = 0; i < n; ++i) {
        road.terrainZ[i] = (float)T.height(pts[i]);
        road.waterZ[i] = (float)T.roadWater(pts[i]);
        const V2 off = road.normals[i] * 40.0;
        road.crossSlope[i] = (float)std::abs(T.height(pts[i] + off) - T.height(pts[i] - off)) / 80.0f;
    }
    for (size_t i = 0; i < n; ++i) {
        road.bounds.add(pts[i]);
        if (i > 0) road.length += ds[i];
    }

    // Node constraints: every leg meets the junction's elevation, over a
    // near-flat plateau; a freeway through a town bridges the junction.
    road.ends[0] = rq.ends[0];
    road.ends[1] = rq.ends[1];
    const double Lr = road.align.length;
    for (int k = 0; k < 2; ++k) {
        const NodeEnd& ne = rq.ends[k];
        if (!ne.present) continue;
        const bool startHere = k == 0;
        const bool branched = [&] { for (const Junction& j : road.junctions) if (j.atStart == startHere) return true; return false; }();
        if (branched) { road.ends[k] = NodeEnd{}; continue; }  // this end is on another road instead
        const double s = startHere ? 0.0 : Lr;
        if (ne.freewayOver && ne.overLevel > 0) {
            const double zo = ne.z + ne.overLevel * (P.gradeSeparation + 0.5);
            road.nodeCons.push_back({s, zo, zo + 0.5});
            const double span = ne.deckSpan;
            road.nodeDecks.push_back(startHere ? std::pair{0.0, span} : std::pair{Lr - span, Lr});
        } else {
            road.nodeCons.push_back({s, ne.z - 0.01, ne.z + 0.01});  // (roads meeting here must agree)
            const double sp = std::min((double)P.plateauLength, 0.3 * Lr);
            const double tol = P.plateauGrade * sp;
            road.nodeCons.push_back({startHere ? sp : Lr - sp, ne.z - tol, ne.z + tol});
        }
    }
    // Branch ends meet the host road's (base) level; refined at finalize.
    std::vector<ProfileConstraint> cons = road.nodeCons;
    for (const Junction& j : road.junctions)
        for (const Obstacle& o : rq.obstacles)
            if (o.key == j.other && !o.z.empty()) {
                const double zf = o.z[std::min(o.z.size() - 1, (size_t)std::lround(j.otherStation / o.step))];
                const double s = j.atStart ? 0.0 : Lr;
                const double sp = std::min((double)P.plateauLength, 0.3 * Lr), tol = P.plateauGrade * sp;
                cons.push_back({s, zf - 0.05, zf + 0.05});
                cons.push_back({j.atStart ? sp : Lr - sp, zf - tol, zf + tol});
            }
    // Switchbacks keep to the hillside: along a tight country curve the
    // profile stays near the ground (no bridge or tunnel on the turn), where
    // it can within the steep grade.
    std::vector<ProfileConstraint> plainCons = cons;
    if (e.roadClass == kCountry && road.terrainZ.size() == road.pts.size())
        for (const Curve& c : road.align.curves) {
            if (c.delta < 2.0 || c.radius > 60) continue;
            for (double s = c.sStart; s <= c.sEnd; s += 10.0) {
                if (s < 60 || s > Lr - 60) continue;
                const double tz = road.terrainZ[std::min(road.pts.size() - 1, (size_t)std::lround(s / road.step))];
                cons.push_back({s, tz - 0.5 * S.tunnelDepth, tz + 0.6 * S.bridgeHeight, false});
            }
        }
    std::sort(cons.begin(), cons.end(), [](auto& a, auto& b) { return a.s < b.s; });

    // Base profile, before any crossing constraints.
    buildLanes(P, e, road, road.ends);
    for (int k = 0; k < 2; ++k)
        if (rq.joint[k].on) road.link[k] = {true, rq.joint[k].other.key, rq.joint[k].otherAtStart,
                                            jointSection(P, e, k == 0, rq.joint[k].other, rq.joint[k].otherAtStart)};
    meetJoints(road);
    applyProfile(P, T, road, cons, road.nodeDecks);
    if (cons.size() != plainCons.size() &&
        (road.profile.unmetConstraints || road.maxGrade > std::max(S.maxGrade, S.steepGrade) + 0.005)) {
        std::sort(plainCons.begin(), plainCons.end(), [](auto& a, auto& b) { return a.s < b.s; });
        applyProfile(P, T, road, plainCons, road.nodeDecks);
    }
    road.baseZ = road.roadZ;
    road.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (rq.toAnyRoad) road.failed = !spurOk(rq, road);  // not worth building
    return road;
}

// Bridges over dry land, as an area: the deck's height over the ground,
// summed along them (m2); runs that cross water somewhere are left out.
double dryBridgeArea(const Road& r, double awayFromEnds = 0) {
    const size_t n = r.kind.size();
    if (n != r.pts.size() || r.roadZ.size() != n || r.terrainZ.size() != n) return 0;
    double area = 0;
    for (size_t i = 0; i < n;) {
        size_t j = i;
        bool wet = false;
        double a = 0;
        while (j < n && r.kind[j] == r.kind[i]) {
            if (r.waterZ.size() == n) wet |= r.terrainZ[j] < r.waterZ[j];
            a += std::max(0.0f, r.roadZ[j] - r.terrainZ[j]) * r.step;
            ++j;
        }
        const bool nearEnd = i * r.step < awayFromEnds || (n - j) * r.step < awayFromEnds;
        if (r.kind[i] == kBridge && !wet && !nearEnd) area += a;
        i = j;
    }
    return area;
}
}  // namespace

// The search can't see a bridge coming (it only appears once the profile
// is fitted: the ground falls away faster than the road may follow it, down
// a mountainside or across a valley whose floor costs no more than flat
// ground). So the road is checked once built: past an allowance of dry
// bridge (height x length), routed again with grades past the design grade
// dearer (descending gradually, round a valley's head, a lower crossing),
// and the better kept, its dry bridge counted as so much more road
// (country roads the strictest).
Road routeRoad(const Params& P, const Terrain& T, const RouteRequest& rq) {
    RouteGrid grid;
    Road best = routeOnce(P, T, rq, 1.0, grid);
    if (best.failed) return best;
    const int c = std::clamp(rq.edge.roadClass, 0, 2);
    static constexpr double kAllow[3] = {4000.0, 15000.0, 30000.0};  // m2 of dry bridge free: country, highway, freeway
    static constexpr double kWeight[3] = {0.25, 0.05, 0.02};         // m of road per m2 of dry bridge past that
    auto score = [&](const Road& r) {
        return r.align.length + kWeight[c] * std::max(0.0, dryBridgeArea(r) - kAllow[c]) + 1e5 * r.profile.unmetConstraints;
    };
    // (Only for dry bridge away from the road's ends: one forced up or down
    // to a junction's level is the junction's doing, and routing again can't
    // change it. One more pass; a second only if that one helped.)
    if (dryBridgeArea(best, 400.0) <= kAllow[c]) return best;
    double bestScore = score(best), ms = best.ms;
    for (double mul : {6.0, 20.0}) {
        Road r = routeOnce(P, T, rq, mul, grid);
        ms += r.ms;
        if (r.failed) break;
        const double sc = score(r);
        const bool helped = sc < bestScore - 0.02 * bestScore;
        if (sc < bestScore) bestScore = sc, best = std::move(r);
        if (!helped || dryBridgeArea(best, 400.0) <= kAllow[c]) break;
    }
    best.ms = ms;
    return best;
}

}  // namespace rg
