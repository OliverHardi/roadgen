#include "crossings.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace rg {
namespace {

Edge asEdge(const Road& r) { return Edge{r.key, r.nodeA, r.nodeB, r.importance, 0, 0, r.roadClass}; }

double classWeight(int cls) { return cls == kFreeway ? 6.0 : cls == kHighway ? 2.5 : 1.0; }

struct Hit {
    V2 pos;
    double s[2];
    float angleDeg;
};

// Every proper intersection between the two polylines, ordered along road 0.
std::vector<Hit> intersect(const Road& r0, const Road& r1) {
    std::vector<Hit> hits;
    if (!r0.bounds.expanded(1).overlaps(r1.bounds.expanded(1))) return hits;
    constexpr double cell = 200.0;
    auto key = [](int64_t x, int64_t y) { return ((uint64_t)(uint32_t)x << 32) | (uint32_t)y; };
    std::unordered_map<uint64_t, std::vector<uint32_t>> grid;
    for (uint32_t i = 0; i + 1 < r1.pts.size(); ++i) {
        const V2 p = r1.pts[i], q = r1.pts[i + 1];
        for (int64_t y = (int64_t)std::floor(std::min(p.y, q.y) / cell); y <= (int64_t)std::floor(std::max(p.y, q.y) / cell); ++y)
            for (int64_t x = (int64_t)std::floor(std::min(p.x, q.x) / cell); x <= (int64_t)std::floor(std::max(p.x, q.x) / cell); ++x)
                grid[key(x, y)].push_back(i);
    }
    std::vector<uint32_t> cand;
    for (uint32_t i = 0; i + 1 < r0.pts.size(); ++i) {
        const V2 p = r0.pts[i], q = r0.pts[i + 1];
        cand.clear();
        for (int64_t y = (int64_t)std::floor(std::min(p.y, q.y) / cell); y <= (int64_t)std::floor(std::max(p.y, q.y) / cell); ++y)
            for (int64_t x = (int64_t)std::floor(std::min(p.x, q.x) / cell); x <= (int64_t)std::floor(std::max(p.x, q.x) / cell); ++x)
                if (auto it = grid.find(key(x, y)); it != grid.end()) cand.insert(cand.end(), it->second.begin(), it->second.end());
        std::sort(cand.begin(), cand.end());
        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
        for (uint32_t j : cand) {
            double t, u;
            if (!segIntersect(p, q, r1.pts[j], r1.pts[j + 1], t, u)) continue;
            Hit h;
            h.pos = lerp(p, q, t);
            h.s[0] = i * r0.step + t * dist(p, q);
            h.s[1] = j * r1.step + u * dist(r1.pts[j], r1.pts[j + 1]);
            const double c = std::abs(dot(normalize(q - p), normalize(r1.pts[j + 1] - r1.pts[j])));
            h.angleDeg = (float)(std::acos(std::clamp(c, 0.0, 1.0)) * 180.0 / M_PI);
            hits.push_back(h);
        }
    }
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.s[0] < b.s[0]; });
    // A segment boundary can report the same point twice.
    std::vector<Hit> out;
    for (const Hit& h : hits)
        if (out.empty() || dist(out.back().pos, h.pos) > 1.0) out.push_back(h);
    return out;
}

// Distance along the road to the nearest point it must hold a fixed level
// (a junction at either end, or where it branches off another road).
double toPinned(const Road& r, double s) {
    double d = 1e300;
    for (const ProfileConstraint& c : r.nodeCons) d = std::min(d, std::abs(c.s - s));
    for (const Junction& j : r.junctions) d = std::min(d, std::abs((j.atStart ? 0.0 : r.align.length) - s));
    return d;
}

float sampleAt(const std::vector<float>& v, double step, double s) {
    const double f = std::clamp(s / step, 0.0, (double)v.size() - 1.0);
    const size_t i = std::min(v.size() - 2, (size_t)f);
    return (float)lerp(v[i], v[i + 1], f - i);
}

}  // namespace

std::vector<CrossingPlan> planCrossings(const Params& P, const Terrain& T, const Road& a, const Road& b) {
    const bool aFirst = routesBefore(asEdge(a), asEdge(b));
    const Road* R[2] = {aFirst ? &a : &b, aFirst ? &b : &a};
    std::vector<CrossingPlan> plans;
    if (R[0]->pts.size() < 2 || R[1]->pts.size() < 2) return plans;
    const std::vector<Hit> hits = intersect(*R[0], *R[1]);

    for (const Hit& h : hits) {
        // Roads meeting at a shared node are a junction there, not a crossing.
        bool skip = false;
        for (V2 ea : {R[0]->pts.front(), R[0]->pts.back()})
            for (V2 eb : {R[1]->pts.front(), R[1]->pts.back()})
                if (dist(ea, eb) < 1.0 && dist(h.pos, ea) < 2000.0) skip = true;
        // A road that branches off another starts exactly on it.
        for (const Road* r : R)
            for (V2 q : {r->pts.front(), r->pts.back()})
                if (dist(h.pos, q) < 40.0) skip = true;
        // Repeated or grazing crossings mean the two share a corridor, not a
        // crossing; leave those to the corridor-merging layer.
        for (const Hit& o : hits)
            if (&o != &h && dist(o.pos, h.pos) < 3000.0) skip = true;
        if (skip || h.angleDeg < 20.0f) continue;

        CrossingPlan c;
        c.pos = h.pos;
        c.angleDeg = h.angleDeg;
        for (int k = 0; k < 2; ++k) {
            c.key[k] = R[k]->key;
            c.station[k] = h.s[k];
            c.baseZ[k] = sampleAt(R[k]->baseZ, R[k]->step, h.s[k]);
            c.halfWidth[k] = R[k]->nominalWidth * 0.5f;
        }
        const int c0 = R[0]->roadClass, c1 = R[1]->roadClass;
        const int hi = std::max(c0, c1), lo = std::min(c0, c1);
        const float dz = std::abs(c.baseZ[0] - c.baseZ[1]);
        const double sep = P.gradeSeparation;
        const bool separate = hi == kFreeway || dz >= sep;
        if (hi == kFreeway && lo == kFreeway) c.type = kSystem;
        else if (hi == kFreeway) c.type = lo == kHighway ? kService : kOverpass;
        else c.type = separate ? kNatural : kAtGrade;

        constexpr double pin = 0.5;  // how far the fixed road may drift at the crossing (m)
        if (!separate) {
            // At grade: the minor road comes to the major road's level.
            c.cons[0] = {h.s[0], c.baseZ[0] - 0.25, c.baseZ[0] + 0.25, false};
            c.cons[1] = {h.s[1], c.baseZ[0] - 0.25, c.baseZ[0] + 0.25};
            c.moved = std::abs(c.baseZ[1] - c.baseZ[0]) > 0.25 ? 1 : -1;
            c.shift = std::abs(c.baseZ[1] - c.baseZ[0]);
            plans.push_back(c);
            continue;
        }

        // Grade separation: try each road over / under the other, held fixed.
        double best = 1e300;
        int bestMoved = 1, bestUpper = 1;
        for (int m = 1; m >= 0; --m) {        // minor road first, so ties keep the major road still
            const int f = 1 - m;
            // Moving a road right next to a junction it must meet level is a
            // last resort: there's no room to ramp.
            const double pinned = toPinned(*R[m], h.s[m]);
            const double w = classWeight(R[m]->roadClass) * (m == 0 ? 1.5 : 1.0) * (pinned < 400.0 ? 25.0 : 1.0);
            const double zf = c.baseZ[f], zm = c.baseZ[m];
            const double over = std::max(0.0, zf + sep + pin - zm);
            const double under = std::max(0.0, zm - (zf - sep - pin));
            // An underpass can't be dug below the water table at that spot.
            const double wt = T.roadWater(c.pos);
            const bool canUnder = zf - sep - pin > wt + 1.0 && T.height(c.pos) > wt + 1.0;
            const double costOver = over * w;
            const double costUnder = canUnder ? under * w * P.underPenalty : 1e300;
            if (costOver < best) { best = costOver; bestMoved = m; bestUpper = m; }
            if (costUnder < best) { best = costUnder; bestMoved = m; bestUpper = f; }
        }
        const int m = bestMoved, f = 1 - m;
        const double zf = c.baseZ[f];
        c.upper = bestUpper;
        c.moved = best > 0 ? m : -1;
        c.cons[f] = {h.s[f], zf - pin, zf + pin, false};
        if (c.upper == m) {
            c.cons[m] = {h.s[m], zf + sep + pin, std::numeric_limits<double>::infinity()};
            c.shift = (float)std::max(0.0, zf + sep + pin - c.baseZ[m]);
        } else {
            c.cons[m] = {h.s[m], -std::numeric_limits<double>::infinity(), zf - sep - pin};
            c.shift = (float)std::max(0.0, c.baseZ[m] - (zf - sep - pin));
        }
        // Bridge deck on the upper road wide enough to span the lower road
        // plus clearance on each side, measured along the skew.
        const int u = c.upper, l = 1 - u;
        const double sinA = std::sin(std::max(20.0, (double)c.angleDeg) * M_PI / 180.0);
        const double half = (c.halfWidth[l] + 4.0) / sinA + c.halfWidth[u] / std::tan(std::max(20.0, (double)c.angleDeg) * M_PI / 180.0);
        c.deck0 = h.s[u] - half;
        c.deck1 = h.s[u] + half;
        plans.push_back(c);
    }
    return plans;
}

}  // namespace rg
