#include "intersections.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace rg {
namespace {

V2 leftOf(V2 u) { return {-u.y, u.x}; }
double curbRadius(int cls) { return cls == kFreeway ? 25.0 : cls == kHighway ? 18.0 : 12.0; }

// Points along an arc around c from a to b (exclusive), turning the short way.
void arc(std::vector<V2>& out, V2 c, V2 a, V2 b, int segs) {
    const double r = dist(a, c);
    double a0 = std::atan2(a.y - c.y, a.x - c.x), a1 = std::atan2(b.y - c.y, b.x - c.x);
    double d = a1 - a0;
    while (d > M_PI) d -= 2 * M_PI;
    while (d < -M_PI) d += 2 * M_PI;
    for (int k = 1; k < segs; ++k) {
        const double t = a0 + d * k / segs;
        out.push_back(c + V2{std::cos(t), std::sin(t)} * r);
    }
}

// The road seen from the junction: distance `a` along it from the junction
// point, laterals in the leg's frame (+ = left looking away from the junction).
struct LegCurve {
    const Road* r = nullptr;
    double st = 0, sg = 1, maxA = 0;
    int oneWay = 0;
    double station(double a) const { return std::clamp(st + sg * a, 0.0, r->align.length); }
    V2 dir(double a) const {
        const double h = r->align.at(station(a)).heading;
        return V2{std::cos(h), std::sin(h)} * sg;
    }
    V2 at(double a, double lat) const {
        const Pose ps = r->align.at(station(a));
        const V2 d = V2{std::cos(ps.heading), std::sin(ps.heading)} * sg;
        return ps.p + leftOf(d) * lat;
    }
    // Cross-section at distance a: paved edges, lane edges (signed, leg frame) and the half median.
    struct XS { double edgeL, edgeR, laneL, laneR, inner, shoulder; };
    XS xs(double a) const {
        const CrossSection& x = r->xs;
        const double s = station(a);
        const double L = x.pavedEdge(1, s), Rr = -x.pavedEdge(0, s), lL = x.travelEdge(1, s), lR = -x.travelEdge(0, s);
        const double in = x.median(s) * 0.5, sh = x.outerShoulder(0, s);
        if (sg > 0) return {L, Rr, lL, lR, in, sh};
        return {-Rr, -L, -lR, -lL, in, sh};
    }
    V2 edge(double a, bool left) const {
        const XS c = xs(a);
        return at(a, left ? c.edgeL : c.edgeR);
    }
};

// A smooth curve from p0 (heading d0) to p1 (heading d1): cubic Hermite,
// tangents scaled to the chord. n + 1 points, ends included.
std::vector<V2> hermite(V2 p0, V2 d0, V2 p1, V2 d1, int n) {
    const double L = dist(p0, p1);
    std::vector<V2> out;
    for (int k = 0; k <= n; ++k) {
        const double t = (double)k / n, t2 = t * t, t3 = t2 * t;
        const double h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + t, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2;
        out.push_back(p0 * h00 + d0 * (h10 * L) + p1 * h01 + d1 * (h11 * L));
    }
    return out;
}

// Polyline along a leg's edge from distance a0 to a1 (both included), ~2 m apart.
void edgeRun(std::vector<V2>& out, const LegCurve& C, bool left, double a0, double a1) {
    const int n = std::max(1, (int)std::ceil(std::abs(a1 - a0) / 2.0));
    for (int k = 0; k <= n; ++k) out.push_back(C.edge(a0 + (a1 - a0) * k / n, left));
}

// Offset a polyline to its left by d[k] (miter, limited).
std::vector<V2> offsetLeft(const std::vector<V2>& p, const std::vector<float>& d) {
    std::vector<V2> out(p.size());
    for (size_t k = 0; k < p.size(); ++k) {
        const V2 a = k > 0 ? normalize(p[k] - p[k - 1]) : V2{0, 0}, b = k + 1 < p.size() ? normalize(p[k + 1] - p[k]) : V2{0, 0};
        V2 t = normalize(a + b);
        if (length(t) < 0.5) t = length(b) > 0 ? b : a;
        V2 n = leftOf(t);
        const V2 na = length(a) > 0 ? leftOf(a) : leftOf(b);
        const double c = std::max(0.5, dot(n, na));
        out[k] = p[k] + n * (d[k] / c);
    }
    return out;
}

// Edge of the pavement round one corner: offsets inward for the lane edge
// and edge line, with the shoulder width blended from one leg to the next.
// The two ends sit on mouths and are offset along the mouth lines (in0,
// in1: unit vectors across the mouth, inward), so they land exactly on the
// roads' own lane edges and edge lines.
IxEdge makeEdge(std::vector<V2> outer, double sh0, double sh1, V2 in0, V2 in1) {
    // Drop duplicate points (they'd have no direction).
    std::vector<V2> p;
    for (V2 q : outer)
        if (p.empty() || dist(p.back(), q) > 0.05) p.push_back(q);
    IxEdge e;
    if (p.size() < 2) return e;
    std::vector<double> acc(p.size(), 0.0);
    for (size_t k = 1; k < p.size(); ++k) acc[k] = acc[k - 1] + dist(p[k], p[k - 1]);
    std::vector<float> dl(p.size()), dn(p.size());
    for (size_t k = 0; k < p.size(); ++k) {
        const double t = acc.back() > 0 ? acc[k] / acc.back() : 0.0;
        const double sh = lerp(sh0, sh1, t);
        dl[k] = (float)sh;
        dn[k] = (float)(sh + 0.12);
    }
    e.outer = p;
    e.lane = offsetLeft(p, dl);
    e.line = offsetLeft(p, dn);
    const size_t z = p.size() - 1;
    e.lane[0] = p[0] + in0 * dl[0];
    e.line[0] = p[0] + in0 * dn[0];
    e.lane[z] = p[z] + in1 * dl[z];
    e.line[z] = p[z] + in1 * dn[z];
    return e;
}

}  // namespace

Intersection buildIntersection(const Params& P, V2 pos, double z, IxFamily family, IxControl control,
                               float ringRadius, float ringWidth, std::vector<IxLegInput> in) {
    // A big junction (a leg with signalLanes through lanes or more one way,
    // there): signals, not stop signs (an all-way stop there jams).
    if (control == kCtlStop && (family == kIxTee || family == kIxCross)) {
        int most = 0;
        for (const IxLegInput& l : in) {
            if (!l.road) continue;
            const double st = std::clamp(l.station, 0.0, l.road->align.length);
            for (int sd = 0; sd < 2; ++sd) {
                int k = 0;
                for (const Lane& ln : l.road->xs.side[sd]) k += ln.kind == LaneKind::Driving && ln.at(st) > 1.0f;
                most = std::max(most, k);
            }
        }
        if (most >= P.signalLanes) control = kCtlSignals;
    }
    Intersection ix;
    ix.pos = pos;
    ix.z = z;
    ix.family = family;
    ix.control = control;
    ix.ringRadius = ringRadius;
    ix.ringWidth = ringWidth;

    struct Leg { IxLegGeom g; LegCurve C; double ang; };
    std::vector<Leg> legs;
    for (const IxLegInput& l : in) {
        Leg L;
        L.C.r = l.road;
        L.C.st = std::clamp(l.station, 0.0, l.road->align.length);
        L.C.sg = l.outward ? 1.0 : -1.0;
        L.C.maxA = std::max(0.0, l.outward ? l.road->align.length - L.C.st : L.C.st);
        L.C.oneWay = l.oneWay;
        if (L.C.maxA < 1.0) continue;
        const V2 far = L.C.at(std::min(20.0, L.C.maxA), 0);
        L.ang = std::atan2(far.y - pos.y, far.x - pos.x);
        IxLegGeom& g = L.g;
        g.key = l.road->key;
        g.roadClass = l.road->roadClass;
        g.station = L.C.st;
        g.divided = l.road->xs.divided();
        g.major = l.major;
        g.oneWay = l.oneWay;
        g.centerline = l.major && family != kIxRoundabout && l.oneWay == 0 && !g.divided;
        g.stop = l.oneWay != 2 && (control == kCtlSignals || (control == kCtlStop && !l.major));
        legs.push_back(L);
    }
    std::sort(legs.begin(), legs.end(), [](const Leg& a, const Leg& b) { return a.ang < b.ang; });
    const size_t n = legs.size();

    // Mouth at distance a along leg i: fill in its cross-section and claim.
    auto setMouth = [&](Leg& L, double a) {
        a = std::clamp(a, 0.5, std::max(0.5, L.C.maxA - 0.5));
        IxLegGeom& g = L.g;
        const LegCurve::XS x = L.C.xs(a);
        g.setback = (float)a;
        g.mouthStation = L.C.station(a);
        g.claim0 = std::min(g.station, g.mouthStation);
        g.claim1 = std::max(g.station, g.mouthStation);
        g.mouth = L.C.at(a, 0);
        g.dir = L.C.dir(a);
        g.edgeL = (float)x.edgeL;
        g.edgeR = (float)x.edgeR;
        g.laneL = (float)x.laneL;
        g.laneR = (float)x.laneR;
        g.inner = (float)x.inner;
        g.wLeft = (float)x.laneL;
        g.wRight = (float)-x.laneR;
    };
    auto finish = [&] {
        for (Leg& L : legs) {
            // A road ending here: whatever of it lies past the junction point
            // is under the junction too.
            int same = 0;
            for (const Leg& o : legs) same += o.C.r == L.C.r;
            if (same == 1) {
                if (L.C.sg > 0) L.g.claim0 = std::max(0.0, L.g.station - 60.0);
                else L.g.claim1 = std::min(L.C.r->align.length, L.g.station + 60.0);
            }
            ix.legs.push_back(L.g);
        }
        return ix;
    };
    if (n < 2) {
        for (Leg& L : legs) setMouth(L, 4.0);
        return finish();
    }

    if (family == kIxRoundabout) {
        // Each leg as a straight line near the ring (its heading ~15 m outside it).
        const double Ro = ringRadius, flare = 1.5;
        struct Frame { V2 d, n; double off, a0; };
        std::vector<Frame> F(n);
        for (size_t i = 0; i < n; ++i) {
            const double aRef = std::min(Ro + 15.0, legs[i].C.maxA);
            const V2 P0 = legs[i].C.at(aRef, 0), d = legs[i].C.dir(aRef);
            F[i] = {d, leftOf(d), dot(P0 - pos, leftOf(d)), aRef - dot(P0 - pos, d)};
        }
        auto edgePt = [&](size_t i, double along, double lat) { return pos + F[i].d * along + F[i].n * (lat + F[i].off); };
        struct Side { V2 ring, edge, center; double a; };
        std::vector<Side> R(n), L(n);
        std::vector<double> mouthA(n);
        // Entry/exit fillets, radius Rf per side; shrunk where two
        // neighbouring legs' fillets would overlap on the ring.
        std::vector<double> RfR(n, 10.0), RfL(n, 10.0);
        auto solveSide = [&](size_t i, int side) {
            const LegCurve::XS x = legs[i].C.xs(std::min(Ro + 15.0, legs[i].C.maxA));
            const double Rf = side == 0 ? RfR[i] : RfL[i];
            const double w = side == 0 ? x.edgeR : x.edgeL;  // signed
            const double sgn = w < 0 ? -1.0 : 1.0;
            const double latc = w + F[i].off;                // lateral of the edge from the ring's centre
            const double ws = std::abs(latc) + flare;
            const double a = std::sqrt(std::max(1.0, (Ro + Rf) * (Ro + Rf) - (ws + Rf) * (ws + Rf)));
            const V2 c = pos + F[i].d * a + F[i].n * (sgn * (ws + Rf));
            (side == 0 ? R : L)[i] = {pos + normalize(c - pos) * Ro, pos + F[i].d * a + F[i].n * (sgn * ws), c, a};
        };
        auto ang = [&](V2 p) { return std::atan2(p.y - pos.y, p.x - pos.x); };
        auto gapOf = [&](size_t i) {  // ring angle from leg i's left fillet to leg i+1's right one
            double g = ang(R[(i + 1) % n].ring) - ang(L[i].ring);
            while (g <= -M_PI) g += 2 * M_PI;
            while (g > M_PI) g -= 2 * M_PI;
            return g;
        };
        for (size_t i = 0; i < n; ++i) { solveSide(i, 0); solveSide(i, 1); }
        for (int it = 0; it < 8; ++it) {
            bool ok = true;
            for (size_t i = 0; i < n; ++i) {
                const size_t j = (i + 1) % n;
                if (gapOf(i) >= 0.04 || (RfL[i] < 2.0 && RfR[j] < 2.0)) continue;
                ok = false;
                RfL[i] = std::max(1.5, RfL[i] * 0.65);
                RfR[j] = std::max(1.5, RfR[j] * 0.65);
                solveSide(i, 1);
                solveSide(j, 0);
            }
            if (ok) break;
        }
        for (size_t i = 0; i < n; ++i) {
            const double along = std::max({R[i].a, L[i].a, Ro + 26.0}) + 2.0;
            mouthA[i] = along + F[i].a0;
            setMouth(legs[i], mouthA[i]);
            legs[i].g.stop = false;
        }
        auto add = [&](V2 p, uint8_t paint) { ix.outline.push_back(p); ix.painted.push_back(paint); };
        for (size_t i = 0; i < n; ++i) {
            const size_t j = (i + 1) % n;
            const IxLegGeom& g = legs[i].g;
            add(g.at(g.edgeR), 0);  // the mouth
            // Chain: left edge of leg i -> fillet -> ring -> fillet -> right edge of leg j.
            std::vector<V2> ch;
            ch.push_back(g.at(g.edgeL));
            ch.push_back(L[i].edge);
            arc(ch, L[i].center, L[i].edge, L[i].ring, 12);
            ch.push_back(L[i].ring);
            const double a0 = ang(L[i].ring), a1 = a0 + std::max(0.0, gapOf(i));  // never wraps round
            const int segs = std::max(1, (int)std::ceil((a1 - a0) / 0.04));
            for (int k = 1; k < segs; ++k) {
                const double t = a0 + (a1 - a0) * k / segs;
                ch.push_back(pos + V2{std::cos(t), std::sin(t)} * Ro);
            }
            ch.push_back(R[j].ring);
            std::vector<V2> fil;
            arc(fil, R[j].center, R[j].ring, R[j].edge, 12);
            ch.insert(ch.end(), fil.begin(), fil.end());
            ch.push_back(R[j].edge);
            const IxLegGeom& gj = legs[j].g;
            ch.push_back(gj.at(gj.edgeR));
            for (size_t k = 0; k + 1 < ch.size(); ++k) add(ch[k], 1);
            ix.edges.push_back(makeEdge(ch, g.edgeL - g.laneL, gj.laneR - gj.edgeR, leftOf(g.dir) * -1.0, leftOf(gj.dir)));
            // Splitter island on the leg's centerline (two-way legs only).
            if (g.oneWay != 0) continue;
            const double s0 = Ro + 1.5, s1 = Ro + 22.0;
            ix.splitters.push_back({edgePt(i, s0, -1.6), edgePt(i, s1, -0.35), edgePt(i, s1 + 3.0, 0), edgePt(i, s1, 0.35),
                                    edgePt(i, s0, 1.6)});
        }
        return finish();
    }

    // Corners between neighbouring legs: a curb-return fillet tangent to the
    // real edges, found by re-solving against each edge's tangent line at the
    // last guess.
    struct Corner { bool fillet = false; V2 c; double ai = 0, aj = 0, R = 0; };
    std::vector<Corner> corners(n);
    std::vector<double> sb(n, 3.0);
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1) % n;
        Leg &Li = legs[i], &Lj = legs[j];
        double ang = Lj.ang - Li.ang;
        while (ang <= 0) ang += 2 * M_PI;
        if (n == 2 && i == 1) ang = 2 * M_PI - (legs[1].ang - legs[0].ang);
        Corner& K = corners[i];
        if (ang >= 150.0 * M_PI / 180.0) continue;
        // Two one-way ramps side by side (a loop and a ramp): nobody turns
        // between them, just a small island nose.
        const bool pair = Li.g.oneWay != 0 && Lj.g.oneWay != 0 && ang < 70.0 * M_PI / 180.0;
        const double R = pair ? 1.5 : curbRadius(std::max(Li.g.roadClass, Lj.g.roadClass));
        double ai = 8.0, aj = 8.0;
        bool ok = false;
        V2 C;
        for (int it = 0; it < 8; ++it) {
            const V2 Pi = Li.C.edge(ai, true), di = Li.C.dir(ai), ni = leftOf(di);
            const V2 Pj = Lj.C.edge(aj, false), dj = Lj.C.dir(aj), nj = leftOf(dj);
            // C: R left of leg i's edge line, R right of leg j's.
            const double b1 = R + dot(Pi, ni), b2 = -R + dot(Pj, nj);
            const double det = ni.x * nj.y - ni.y * nj.x;
            if (std::abs(det) < 1e-6) { ok = false; break; }
            C = {(b1 * nj.y - b2 * ni.y) / det, (ni.x * b2 - nj.x * b1) / det};
            const V2 Ti = C - ni * R, Tj = C + nj * R;
            ai = std::clamp(ai + dot(Ti - Pi, di), 0.0, Li.C.maxA);
            aj = std::clamp(aj + dot(Tj - Pj, dj), 0.0, Lj.C.maxA);
            ok = true;
        }
        if (!ok) continue;
        K = {true, C, ai, aj, R};
        sb[i] = std::max(sb[i], ai + 1.0);
        sb[j] = std::max(sb[j], aj + 1.0);
    }
    for (size_t i = 0; i < n; ++i) setMouth(legs[i], sb[i]);

    auto add = [&](V2 p, uint8_t paint) { ix.outline.push_back(p); ix.painted.push_back(paint); };
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1) % n;
        Leg &Li = legs[i], &Lj = legs[j];
        const Corner& K = corners[i];
        std::vector<V2> ch;
        if (K.fillet) {
            edgeRun(ch, Li.C, true, Li.g.setback, K.ai);
            std::vector<V2> a;
            arc(a, K.c, Li.C.edge(K.ai, true), Lj.C.edge(K.aj, false), std::clamp((int)(K.R * 0.6), 4, 16));
            ch.insert(ch.end(), a.begin(), a.end());
            edgeRun(ch, Lj.C, false, K.aj, Lj.g.setback);
        } else {
            // No curb return. The same road passing through: its own edge,
            // mouth to mouth. Two different roads: a straight taper between
            // the mouths (their widths needn't match).
            if (Li.C.r == Lj.C.r) {
                // Follow the road's line, its width blended mouth to mouth
                // (a turn bay may end right at the junction).
                const double wi = Li.g.edgeL, wj = -Lj.g.edgeR;  // same side of the road, leg i's frame
                const double ta = Li.g.setback, tb = Lj.g.setback, tot = ta + tb;
                const int m = std::max(1, (int)std::ceil(tot / 2.0));
                for (int k = 0; k <= m; ++k) {
                    const double u = tot * k / m;  // distance from leg i's mouth
                    const double w = lerp(wi, wj, tot > 0 ? u / tot : 0.0);
                    ch.push_back(u <= ta ? Li.C.at(ta - u, w) : Lj.C.at(u - ta, -w));
                }
            } else {  // two roads: a smooth curve tangent to both edges
                const V2 p0 = Li.C.edge(Li.g.setback, true), p1 = Lj.C.edge(Lj.g.setback, false);
                ch = hermite(p0, Li.g.dir * -1.0, p1, Lj.g.dir, std::max(2, (int)std::ceil(dist(p0, p1) / 2.0)));
            }
        }
        add(Li.g.at(Li.g.edgeR), 0);  // mouth of leg i (right to left)
        for (size_t k = 0; k + 1 < ch.size(); ++k) add(ch[k], 1);
        ix.edges.push_back(makeEdge(ch, Li.g.edgeL - Li.g.laneL, Lj.g.laneR - Lj.g.edgeR, leftOf(Li.g.dir) * -1.0, leftOf(Lj.g.dir)));
    }

    // Major road's centerline carried through: along the road itself if both
    // major legs are the same road, else a curve between the mouths.
    std::vector<const Leg*> cl;
    for (const Leg& L : legs)
        if (L.g.centerline) cl.push_back(&L);
    if (cl.size() == 2) {
        const Leg &A = *cl[0], &B = *cl[1];
        if (A.C.r == B.C.r) {
            const double s0 = A.g.mouthStation, s1 = B.g.mouthStation;
            const int m = std::max(1, (int)std::ceil(std::abs(s1 - s0) / 2.0));
            for (int k = 0; k <= m; ++k) ix.through.push_back(A.C.r->align.at(lerp(s0, s1, (double)k / m)).p);
            // Lane lines carried across, lanes counted from the centerline
            // out (their start blended between the two mouths).
            const Road& rd = *A.C.r;
            std::vector<double> bs;
            for (int side = 0; side < 2; ++side)
                for (size_t q = 0; q < rd.xs.side[side].size(); ++q) {
                    if (rd.xs.marking(side, q, s0) != Marking::LaneLine || rd.xs.marking(side, q, s1) != Marking::LaneLine) continue;
                    std::vector<V2> ln;
                    for (int k = 0; k <= m; ++k) {
                        const double t = (double)k / m, s = lerp(s0, s1, t);
                        rd.xs.bounds(side, s, bs);
                        // (The median blended between the two mouths.)
                        const double off = bs[q] - rd.xs.travelStart(side, s) + lerp((double)A.g.inner, (double)B.g.inner, t);
                        const Pose ps = rd.align.at(s);
                        const V2 nrm{-std::sin(ps.heading), std::cos(ps.heading)};  // road's left
                        ln.push_back(ps.p + nrm * ((side == 0 ? -1.0 : 1.0) * off));
                    }
                    ix.throughLanes.push_back(ln);
                }
        } else {  // two roads: a smooth curve tangent to both at the mouths
            ix.through = hermite(A.g.mouth, A.g.dir * -1.0, B.g.mouth, B.g.dir, std::max(2, (int)std::ceil(dist(A.g.mouth, B.g.mouth) / 2.0)));
        }
        const Road& r = *A.C.r;
        ix.throughDouble = r.xs.count(0, LaneKind::Driving) > 1;  // as the road paints it (double yellow, or yellow edges)
    }
    // Median noses: a rounded kerb closing the median at the mouth.
    for (const Leg& L : legs) {
        const IxLegGeom& g = L.g;
        const double r = g.inner - L.C.r->xs.innerShoulder(0, L.C.station(0));
        if (!g.divided || r < 0.6) continue;
        std::vector<V2> nose;
        const V2 left = leftOf(g.dir);
        for (int k = 0; k <= 12; ++k) {
            const double t = M_PI * k / 12;  // from the left side, round the junction end, to the right
            nose.push_back(g.mouth + left * (std::cos(t) * r) - g.dir * (std::sin(t) * r));
        }
        ix.noses.push_back(nose);
    }
    return finish();
}

// Triangulates a simple polygon (ear clipping); returns index triples.
std::vector<std::array<int, 3>> earClip(const std::vector<V2>& poly) {
    std::vector<std::array<int, 3>> tris;
    std::vector<int> idx(poly.size());
    std::iota(idx.begin(), idx.end(), 0);
    double area = 0;
    for (size_t i = 0; i < poly.size(); ++i) area += cross(poly[i], poly[(i + 1) % poly.size()]);
    if (area < 0) std::reverse(idx.begin(), idx.end());
    auto inside = [](V2 p, V2 a, V2 b, V2 c) {
        return cross(b - a, p - a) > 1e-9 && cross(c - b, p - b) > 1e-9 && cross(a - c, p - c) > 1e-9;
    };
    while (idx.size() > 3) {
        const size_t n = idx.size();
        bool cut = false;
        for (size_t i = 0; i < n && !cut; ++i) {
            const int a = idx[(i + n - 1) % n], b = idx[i], c = idx[(i + 1) % n];
            if (cross(poly[b] - poly[a], poly[c] - poly[b]) <= 1e-9) continue;
            bool ear = true;
            for (int q : idx)
                if (q != a && q != b && q != c && inside(poly[q], poly[a], poly[b], poly[c])) { ear = false; break; }
            if (!ear) continue;
            tris.push_back({a, b, c});
            idx.erase(idx.begin() + i);
            cut = true;
        }
        if (!cut) {  // degenerate (collinear / duplicate points): drop the flattest corner
            size_t best = 0;
            double bc = 1e300;
            for (size_t i = 0; i < n; ++i) {
                const int a = idx[(i + n - 1) % n], b = idx[i], c = idx[(i + 1) % n];
                const double cr = std::abs(cross(poly[b] - poly[a], poly[c] - poly[b]));
                if (cr < bc) { bc = cr; best = i; }
            }
            idx.erase(idx.begin() + best);
        }
    }
    if (idx.size() == 3) tris.push_back({idx[0], idx[1], idx[2]});
    return tris;
}

std::vector<V2> pavement(const Intersection& ix) {
    std::vector<V2> poly;
    for (const IxEdge& e : ix.edges)
        for (V2 p : e.lane)
            if (poly.empty() || dist(poly.back(), p) > 0.05) poly.push_back(p);
    if (poly.size() > 2 && dist(poly.front(), poly.back()) < 0.05) poly.pop_back();
    return poly.size() < 3 ? ix.outline : poly;
}

double giveWayBack(const Intersection& ix, const IxLegGeom& g) {
    if (ix.family != kIxRoundabout || ix.ringRadius <= 0) return 0.5;
    return std::max(0.5, dot(g.mouth - ix.pos, g.dir) - (ix.ringRadius + 1.0));
}

}  // namespace rg
