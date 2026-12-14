#include "gores.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "earthworks.hpp"

namespace rg {


double edgeLat(const Road& r, int side, int edge, double s) {
    const double l = edge == 0 ? r.xs.travelStart(side, s) : r.xs.travelEdge(side, s);
    return side == 0 ? -l : l;
}

double edgeShoulder(const Road& r, int side, int edge, double s) {
    return edge == 1 ? r.xs.outerShoulder(side, s) : r.xs.innerShoulder(side, s);
}

double surfaceZ(const Road& r, double s, double lat) {
    const double f = std::clamp(s, 0.0, r.align.length) / r.step;
    const size_t i = std::min(r.pts.size() - 2, (size_t)f);
    const double t = std::clamp(f - i, 0.0, 1.0);
    if (r.roadZ.size() != r.pts.size()) return r.profile.z(s);
    const double z = r.roadZ[i] + (r.roadZ[i + 1] - r.roadZ[i]) * t, b = r.bank[i] + (r.bank[i + 1] - r.bank[i]) * t;
    return z - b * lat;
}

namespace {

V2 leftN(const Pose& p) { return {-std::sin(p.heading), std::cos(p.heading)}; }

// Station of p on r, refined from s by projecting on the tangent; false if
// it falls off either end of [lo, hi].
bool project(const Road& r, V2 p, double& s, double lo, double hi) {
    for (int it = 0; it < 5; ++it) {
        const Pose q = r.align.at(s);
        s += dot(p - q.p, V2{std::cos(q.heading), std::sin(q.heading)});
        if (s < lo || s > hi) return false;
    }
    return true;
}

double nearestSample(const Road& r, V2 p, double& d2) {
    size_t best = 0;
    d2 = 1e300;
    for (size_t i = 0; i < r.pts.size(); ++i)
        if (const double d = dist2(r.pts[i], p); d < d2) { d2 = d; best = i; }
    return best * r.step;
}

// Edge point of a carriageway at station s.
V2 edgePt(const Road& r, int side, int edge, double s) {
    const Pose p = r.align.at(s);
    return p.p + leftN(p) * edgeLat(r, side, edge, s);
}

}  // namespace

std::vector<GoreStep> goreSteps(const Gore& g, double step) {
    std::vector<GoreStep> out;
    const Road &A = *g.a, &B = *g.b;
    size_t i0, i1;
    drawRange(B, i0, i1);
    const double lo = i0 * B.step, hi = i1 * B.step;
    const double dir = g.aEnd >= g.aTip ? 1.0 : -1.0, len = std::abs(g.aEnd - g.aTip);
    const int n = std::max(1, (int)std::ceil(len / step));
    double d2;
    double sb = nearestSample(B, edgePt(A, g.aSide, g.aEdge, g.aTip), d2);
    for (int k = 0; k <= n; ++k) {
        const double sa = g.aTip + dir * len * k / n;
        const V2 pa = edgePt(A, g.aSide, g.aEdge, sa);
        // (Both may start at the same tip: a metre past b's end is b's end.)
        if (!project(B, pa, sb, lo - 1.5, hi + 1.5)) break;
        if (sb < lo - 1.0 || sb > hi + 1.0) break;
        sb = std::clamp(sb, lo, hi);
        const Pose pb = B.align.at(sb);
        const double lb = edgeLat(B, g.bSide, g.bEdge, sb);
        const V2 qb = pb.p + leftN(pb) * lb;
        const double gap = dot(pa - qb, leftN(pb) * edgeOut(g.bSide, g.bEdge));
        const V2 na = leftN(A.align.at(sa)) * edgeOut(g.aSide, g.aEdge);
        out.push_back({pa.x, pa.y, surfaceZ(A, sa, edgeLat(A, g.aSide, g.aEdge, sa)), qb.x, qb.y, surfaceZ(B, sb, lb), gap, sa, sb, na.x, na.y});
    }
    return out;
}

bool branchGore(const Road& ra, int end, const Road& rb, Gore& g) {
    const Branch& br = ra.branch[end];
    if (!br.on || !(br.host == rb.key)) return false;
    size_t i0, i1, j0, j1;
    drawRange(ra, i0, i1);
    drawRange(rb, j0, j1);
    if (i1 <= i0 + 1 || j1 <= j0 + 1) return false;
    const double lo = i0 * ra.step, hi = i1 * ra.step, blo = j0 * rb.step, bhi = j1 * rb.step;
    const double tip = end == 0 ? lo : hi, into = end == 0 ? 1.0 : -1.0;
    const int ea = br.edge, eb = br.hostEdge, sb = br.hostSide;
    // Paved on past where both shoulders fit, to a blunt nose.
    constexpr double kNose = 3.0;
    const double clear = edgeShoulder(ra, 0, ea, tip) + edgeShoulder(rb, sb, eb, br.tip) + kNose;
    g = Gore{&ra, 0, ea, tip, tip, &rb, sb, eb, br.tip, br.tip, br.opposing};
    double s = std::clamp(br.tip, blo, bhi);
    // Walk in from the tip until the nose.
    for (double u = 0; u <= 400.0; u += 1.0) {
        const double sa = tip + into * u;
        if (sa < lo || sa > hi) break;
        const V2 pa = edgePt(ra, 0, ea, sa);
        // (The carriageway may end at the same tip: a metre past its end is its end.)
        if (!project(rb, pa, s, blo - 1.5, bhi + 1.5) || s < blo - 1.0 || s > bhi + 1.0) break;
        s = std::clamp(s, blo, bhi);
        const Pose pq = rb.align.at(s);
        const double gp = dot(pa - (pq.p + leftN(pq) * edgeLat(rb, sb, eb, s)), leftN(pq) * edgeOut(sb, eb));
        if (u > 3.0 && gp < -2.0) break;  // crossing over: not a gore
        g.aEnd = sa;
        g.b0 = std::min(g.b0, s);
        g.b1 = std::max(g.b1, s);
        if (gp >= clear) break;
    }
    return std::abs(g.aEnd - g.aTip) >= 3.0;
}

void fanBranches(const std::vector<Road*>& ramps, const Road& stem, double sStem) {
    const Pose ps = stem.align.at(std::clamp(sStem, 0.0, stem.align.length));
    const V2 nS = leftN(ps);
    // Each ramp's lanes across the stem's end: its two edges' laterals.
    struct Fan { Road* r; int end; double lat[2]; double dir; };
    std::vector<Fan> fans;
    for (Road* r : ramps) {
        if (r->pts.size() < 2) continue;
        const int end = dist(r->pts.front(), ps.p) <= dist(r->pts.back(), ps.p) ? 0 : 1;
        const double s = end == 0 ? 0.0 : r->align.length;
        Fan f{r, end, {}, std::cos(r->align.at(s).heading - ps.heading) >= 0 ? 1.0 : -1.0};
        for (int e = 0; e < 2; ++e) f.lat[e] = dot(edgePt(*r, 0, e, s) - ps.p, nS);
        fans.push_back(f);
    }
    auto lo = [](const Fan& f) { return std::min(f.lat[0], f.lat[1]); };
    std::sort(fans.begin(), fans.end(), [&](const Fan& a, const Fan& b) { return lo(a) < lo(b); });
    // Neighbours whose lanes touch: the lower one records the gore between
    // its upper edge and the other's lower edge.
    for (size_t i = 0; i + 1 < fans.size(); ++i) {
        const Fan &A = fans[i], &B = fans[i + 1];
        const int ea = A.lat[1] > A.lat[0] ? 1 : 0, eb = B.lat[1] < B.lat[0] ? 1 : 0;
        if (std::abs(B.lat[eb] - A.lat[ea]) > 1.0) continue;
        A.r->branch[A.end] = {true, B.r->key, 0, B.end == 0 ? 0.0 : B.r->align.length, ea, eb, A.dir != B.dir};
    }
}

std::vector<Gore> branchGores(const std::vector<const Road*>& roads) {
    auto usable = [](const Road* r) { return r->finalized && r->pts.size() >= 3 && r->roadZ.size() == r->pts.size(); };
    std::unordered_map<EdgeKey, const Road*, EdgeKeyHash> byKey;
    for (const Road* r : roads)
        if (usable(r)) byKey[r->key] = r;
    std::vector<Gore> out;
    for (const Road* r : roads) {
        if (!usable(r)) continue;
        for (int end = 0; end < 2; ++end) {
            if (!r->branch[end].on) continue;
            const auto it = byKey.find(r->branch[end].host);
            Gore g;
            if (it != byKey.end() && branchGore(*r, end, *it->second, g)) out.push_back(g);
        }
    }
    return out;
}

void shareSurface(Road& ramp, int end, const Road& host, double ease) {
    Gore g;
    if (!branchGore(ramp, end, host, g) || ramp.roadZ.size() != ramp.pts.size()) return;
    const double sgn = ramp.branch[end].hostSide == 0 ? 1.0 : -1.0;  // the ramp's left is the host's left on side 0
    const double len = std::abs(g.aEnd - g.aTip);
    double sh = ramp.branch[end].tip;
    for (size_t i = 0; i < ramp.pts.size(); ++i) {
        const double s = i * ramp.step, u = std::abs(s - g.aTip);
        if (u > len + ease) continue;
        const double t = u <= len ? 1.0 : 1.0 - (u - len) / ease;
        const double w = t * t * (3.0 - 2.0 * t);
        const V2 p = ramp.pts[i];
        if (!project(host, p, sh, -5.0, host.align.length + 5.0)) { sh = ramp.branch[end].tip; continue; }
        const double sc = std::clamp(sh, 0.0, host.align.length);
        const Pose q = host.align.at(sc);
        const double lat = dot(p - q.p, leftN(q));
        const double f = std::clamp(sc / host.step, 0.0, (double)host.pts.size() - 1.0);
        const size_t k = std::min(host.pts.size() - 2, (size_t)f);
        const double bank = host.bank[k] + (host.bank[k + 1] - host.bank[k]) * (f - k);
        ramp.roadZ[i] = (float)(ramp.roadZ[i] + (surfaceZ(host, sc, lat) - ramp.roadZ[i]) * w);
        ramp.bank[i] = (float)(ramp.bank[i] + (sgn * bank - ramp.bank[i]) * w);
    }
}

std::vector<GoreSpan> goreSpans(const Road& r, const std::vector<Gore>& gores) {
    // The shoulder an edge carries: a right edge, its side's outer shoulder;
    // a left edge, the shoulder across the reference line on a one-way road
    // (else it is the centre or the median: none).
    auto roadSide = [&](int side, int edge) {
        if (edge == 1) return side;
        return r.xs.traffic(1 - side) ? -1 : 1 - side;
    };
    std::vector<GoreSpan> out;
    for (const Gore& g : gores) {
        if (g.a == &r)
            if (const int sd = roadSide(g.aSide, g.aEdge); sd >= 0) out.push_back({std::min(g.aTip, g.aEnd), std::max(g.aTip, g.aEnd), sd});
        if (g.b == &r)
            if (const int sd = roadSide(g.bSide, g.bEdge); sd >= 0) out.push_back({g.b0, g.b1, sd});
    }
    return out;
}

}  // namespace rg
