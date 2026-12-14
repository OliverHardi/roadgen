#include "interchanges.hpp"
#include "gores.hpp"

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <cmath>

namespace rg {
namespace {
constexpr double kDecel = 220.0, kAccel = 260.0, kTaper = 90.0;
// Ramp lanes and shoulders as the freeway's, so a ramp carries on its aux
// lane and shoulder with no step at the gore; its left shoulder as a
// freeway's inner one, so it carries on from the median side too.
constexpr double kRampLane = 3.65, kRampShoulder = 3.0, kRampLeftShoulder = 1.2, kLead = 150.0;
}  // namespace

FwView FwView::single(Road& r) {
    FwView v;
    v.parts_.push_back({&r, false, 0.0, r.align.length});
    v.build();
    return v;
}

FwView FwView::chain(Road& a, Road& b, V2 hub) {
    FwView v;
    const bool aRev = dist(a.align.at(0).p, hub) < dist(a.align.at(a.align.length).p, hub);  // a starts at the hub
    const bool bRev = dist(b.align.at(0).p, hub) > dist(b.align.at(b.align.length).p, hub);  // b ends at the hub
    v.parts_.push_back({&a, aRev, 0.0, a.align.length});
    v.parts_.push_back({&b, bRev, a.align.length, a.align.length + b.align.length});
    v.build();
    return v;
}

void FwView::build() {
    length_ = parts_.back().c1;
    for (const Part& p : parts_) {
        const auto& q = p.r->pts;
        if (!p.rev) pts_.insert(pts_.end(), q.begin(), q.end());
        else pts_.insert(pts_.end(), q.rbegin(), q.rend());
    }
}

const FwView::Part& FwView::part(double c, double& s) const {
    c = std::clamp(c, 0.0, length_);
    for (const Part& p : parts_)
        if (c <= p.c1 || &p == &parts_.back()) {
            const double u = std::clamp(c - p.c0, 0.0, p.c1 - p.c0);
            s = p.rev ? (p.c1 - p.c0) - u : u;
            return p;
        }
    s = 0;
    return parts_[0];
}

Pose FwView::at(double c) const {
    double s;
    const Part& p = part(c, s);
    Pose ps = p.r->align.at(s);
    if (p.rev) ps.heading += M_PI;
    return ps;
}

double FwView::z(double c) const {
    double s;
    const Part& p = part(c, s);
    return p.r->profile.z(s);
}

double FwView::halfWidth(double c) const {
    double s;
    const Part& p = part(c, s);
    const CrossSection& xs = p.r->xs;
    return std::max(xs.pavedEdge(0, s), xs.pavedEdge(1, s));
}

bool FwView::ground(double c) const {
    double s;
    const Part& p = part(c, s);
    const Road& F = *p.r;
    return F.kind[std::min(F.kind.size() - 1, (size_t)std::lround(s / F.step))] == kGround;
}

double FwView::gore(int side, double c, V2& out) const {
    double s;
    const Part& p = part(c, s);
    const double lat = gorePoint(*p.r, p.rev ? 1 - side : side, s, out);
    return p.rev ? -lat : lat;
}

double FwView::laneEdge(int side, double c, double& zEdge) const {
    double s;
    const Part& p = part(c, s);
    const Road& F = *p.r;
    const int rs = p.rev ? 1 - side : side;
    const double o = F.xs.travelEdge(rs, s);
    const double lat = rs == 1 ? o : -o;  // in the road's own frame
    zEdge = surfaceZ(F, s, lat);
    return p.rev ? -lat : lat;
}

std::vector<ProfileConstraint> parallelConstraints(const FwView& F, int side, bool on, const Alignment& al) {
    std::vector<ProfileConstraint> out;
    const double L = al.length;
    for (double u = 5.0; u <= std::min(250.0, L - 40.0); u += 5.0) {
        const double s = on ? L - u : u;
        const V2 p = al.at(s).p;
        const double c = F.nearest(p);
        double zE;
        const double lat = F.laneEdge(side, c, zE);
        const Pose P = F.at(c);
        const double l = dot(p - P.p, V2{-std::sin(P.heading), std::cos(P.heading)});
        const double gap = std::abs(l) - std::abs(lat);
        // Clear of the lanes, or heading in over them (a loop crossing
        // the freeway): free from here.
        // Held until the gore is wide enough for both shoulders (past that
        // the ground between them takes up any difference).
        if (gap > kRampShoulder + kRampLeftShoulder || gap < -2.0 || l * lat < 0) break;
        const double tol = 0.06 + 0.08 * std::max(0.0, gap);  // at most ~8% across the paved gore
        out.push_back({s, zE - tol, zE + tol, false});
    }
    return out;
}

std::vector<ProfileConstraint> besideConstraints(const Alignment& al, double lw, const std::vector<const Road*>& nb, bool fromStart) {
    std::vector<ProfileConstraint> out;
    for (double u = 0; u <= al.length; u += 10.0) {
        const double s = fromStart ? u : al.length - u;
        const Pose P = al.at(s);
        const V2 n{-std::sin(P.heading), std::cos(P.heading)};
        const V2 eL = P.p, eR = P.p - n * lw;
        bool done = false;
        for (const Road* r : nb) {
            if (done || !r->bounds.expanded(10).contains(P.p)) continue;
            const double sr = nearestStation(*r, P.p);
            const Pose q = r->align.at(sr);
            if (std::abs(std::cos(q.heading - P.heading)) < 0.97) continue;  // crossing, not alongside
            const V2 nq{-std::sin(q.heading), std::cos(q.heading)};
            for (int side = 0; side < (r->xs.oneWay() ? 1 : 2) && !done; ++side)
                for (int e = 0; e < 2 && !done; ++e) {
                    const double lat = edgeLat(*r, side, e, sr);
                    const V2 pe = q.p + nq * lat;
                    if (dist(pe, eL) < 0.6 || dist(pe, eR) < 0.6) {
                        const double z = surfaceZ(*r, sr, lat);
                        out.push_back({s, z - 0.08, z + 0.08, false});
                        done = true;
                    }
                }
        }
        if (!done) break;  // one stretch from the stem end (not a later crossing)
    }
    return out;
}

const EndLink& FwView::endLink(bool front) const {
    const Part& p = front ? parts_.front() : parts_.back();
    return p.r->link[front != p.rev ? 0 : 1];  // the view's front is the road's start unless reversed
}

void FwView::beyond(Road& r, bool front) {
    const EndLink& l = endLink(front);
    const double L = r.align.length;
    // Past the front, +c runs towards the joint: r runs that way unless it starts there.
    if (front) beyond_.push_back({&r, l.otherAtStart, -L, 0.0});
    else beyond_.push_back({&r, !l.otherAtStart, length_, length_ + L});
}

void FwView::addAux(int side, double c0, double c1, double taper0, double taper1) {
    // Past an end with no road carrying on: close before the joint instead.
    auto hasBeyond = [&](bool front) {
        for (const Part& p : beyond_) if ((p.c1 <= 0.0) == front) return true;
        return false;
    };
    if (c0 < 0.0 && !hasBeyond(true)) c0 = 0.0, taper0 = std::max(taper0, kTaper);
    if (c1 > length_ && !hasBeyond(false)) c1 = length_, taper1 = std::max(taper1, kTaper);
    if (c1 - c0 < taper0 + taper1 + 1.0) return;
    std::vector<Part> all = parts_;
    all.insert(all.end(), beyond_.begin(), beyond_.end());
    for (const Part& p : all) {
        const double a = std::max(c0, p.c0), b = std::min(c1, p.c1);
        if (b - a < 1.0) continue;
        // The lane's width along the whole view (tapers included), and this
        // road's slice of it: cut at the road's own ends, open-ended there
        // (full width, or part way through a taper that carries on into
        // the next road), so the two roads' lanes meet at the same width.
        const double Lp = p.r->align.length;
        const Lane G = Lane::span(LaneKind::Aux, p.r->xs.laneWidth(), c0, c1, taper0, taper1);
        std::vector<WidthKey> kc;  // in view stations
        if (a > c0) kc.push_back({a, G.at(a)});
        for (const WidthKey& k : G.keys)
            if (k.s >= a - 1e-9 && k.s <= b + 1e-9 && !(a > c0 && k.s <= a + 1e-9) && !(b < c1 && k.s >= b - 1e-9)) kc.push_back(k);
        if (b < c1) kc.push_back({b, G.at(b)});
        Lane l{LaneKind::Aux, {}};
        auto toS = [&](double c) { return std::clamp(p.rev ? Lp - (c - p.c0) : c - p.c0, 0.0, Lp); };
        if (p.rev)
            for (size_t q = kc.size(); q-- > 0;) l.keys.push_back({toS(kc[q].s), kc[q].w});
        else
            for (const WidthKey& k : kc) l.keys.push_back({toS(k.s), k.w});
        const int rs = p.rev ? 1 - side : side;
        p.r->xs.add(rs, std::move(l));
        undo_.push_back({p.r, rs});
    }
}

void FwView::seat(Road& ramp, int end, int side, double c) const {
    double s;
    const Part& p = part(c, s);
    ramp.branch[end] = {true, p.r->key, p.rev ? 1 - side : side, s, 0, 1, false};
    shareSurface(ramp, end, *p.r);
}

void FwView::undoTo(size_t m) {
    while (undo_.size() > m) {
        auto [r, side] = undo_.back();
        r->xs.removeNewest(side, LaneKind::Aux);
        undo_.pop_back();
    }
}

double FwView::nearest(V2 q) const {
    double best = 1e300, bc = 0;
    for (const Part& p : parts_) {
        const double s = nearestStation(*p.r, q);
        const double d = dist(p.r->align.at(s).p, q);
        if (d < best) {
            best = d;
            bc = p.c0 + (p.rev ? (p.c1 - p.c0) - s : s);
        }
    }
    return bc;
}

bool FwView::contains(const Road* r) const {
    for (const Part& p : parts_) if (p.r == r) return true;
    return false;
}

void seatOnStem(Road& r, const Road& stem, double sStem, double blend) {
    if (r.roadZ.size() != r.pts.size() || r.bank.size() != r.pts.size() || r.pts.size() < 2) return;
    const Pose ps = stem.align.at(sStem);
    const bool atStart = dist(r.pts.front(), ps.p) < dist(r.pts.back(), ps.p);
    const double sEnd = atStart ? 0.0 : r.align.length;
    const Pose pe = r.align.at(sEnd);
    const V2 nS{-std::sin(ps.heading), std::cos(ps.heading)};
    const double lat = dot(pe.p - ps.p, nS);
    const double zT = surfaceZ(stem, sStem, lat);
    // Stem banking, in the branch's own frame (reversed if it runs the other way).
    const double f = std::clamp(sStem, 0.0, stem.align.length) / stem.step;
    const size_t i = std::min(stem.pts.size() - 2, (size_t)f);
    const double bS = lerp((double)stem.bank[i], (double)stem.bank[i + 1], std::clamp(f - i, 0.0, 1.0));
    const double same = std::cos(pe.heading - ps.heading) >= 0 ? 1.0 : -1.0;
    const double bT = same * bS;
    const size_t n = r.pts.size(), iEnd = atStart ? 0 : n - 1;
    const double dz = zT - r.roadZ[iEnd];
    for (size_t k = 0; k < n; ++k) {
        const double d = std::abs((double)k - (double)iEnd) * r.step;
        if (d >= blend) continue;
        const double t = 1.0 - d / blend, w = t * t * (3 - 2 * t);
        r.roadZ[k] += (float)(w * dz);
        r.bank[k] = (float)lerp((double)r.bank[k], bT, w);
    }
}

V2 leadDir(const FwView& F, int side, double c, bool on, V2 G, double len) {
    const Pose p0 = F.at(c);
    const V2 t{std::cos(p0.heading), std::sin(p0.heading)};
    const double travel = side == 0 ? 1.0 : -1.0, along = travel * (on ? -1.0 : 1.0);  // lead runs this way in c
    const V2 d0 = t * along;
    double z;
    const double lat0 = F.laneEdge(side, c, z);
    const V2 nOut = V2{-t.y, t.x} * (lat0 >= 0 ? 1.0 : -1.0);
    double tanT = 0;
    for (double u = 10.0; u <= len; u += 10.0) {
        const double cu = c + along * u;
        if (cu < 0 || cu > F.length()) break;
        const Pose pu = F.at(cu);
        const double lat = F.laneEdge(side, cu, z);
        const V2 E = pu.p + V2{-std::sin(pu.heading), std::cos(pu.heading)} * lat;
        const double a = dot(E - G, d0), o = dot(E - G, nOut);
        if (a > 1.0) tanT = std::max(tanT, (o + 0.002 * u) / a);  // clear by at least 1:500
    }
    const double th = std::atan(std::min(tanT, 0.12));
    return d0 * std::cos(th) + nOut * std::sin(th);
}

void addAuxFor(FwView& F, const RampRequest& rq) {
    // Traffic on side 0 travels +s, so "upstream" is lower s.
    const double s = rq.station;
    if (!rq.on) {
        if (rq.side == 0) F.addAux(0, s - kDecel - kTaper, s, kTaper, 0);
        else F.addAux(1, s, s + kDecel + kTaper, 0, kTaper);
    } else {
        if (rq.side == 0) F.addAux(0, s, s + kAccel + kTaper, 0, kTaper);
        else F.addAux(1, s - kAccel - kTaper, s, kTaper, 0);
    }
}

double gorePoint(const Road& fw, int side, double s, V2& out) {
    // Boundary between the through lanes and the outermost (aux) lane.
    const double lat = fw.xs.travelEdge(side, s) - fw.xs.laneWidth();
    const Pose p = fw.align.at(s);
    const V2 n{-std::sin(p.heading), std::cos(p.heading)};
    const double signed_ = side == 0 ? -lat : lat;
    out = p.p + n * signed_;
    return signed_;
}

Road finishRamp(const Params& P, const Terrain& T, const Alignment& al, const EdgeKey& key, bool twoWay,
                std::vector<ProfileConstraint> cons, const std::vector<std::pair<double, double>>& bridges, double maxGrade,
                bool& ok) {
    ok = false;
    Road r;
    r.key = key;
    r.roadClass = kHighway;
    r.isRamp = !twoWay;
    r.align = al;
    const double L = al.length;
    if (!(L > 60)) return r;
    const size_t n = std::max<size_t>(2, (size_t)std::ceil(L / P.sampleStep) + 1);
    r.step = L / (n - 1);
    r.pts.resize(n);
    r.normals.resize(n);
    r.curvature.resize(n);
    r.bank.resize(n);
    r.terrainZ.resize(n);
    r.waterZ.resize(n);
    r.crossSlope.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const Pose ps = al.at(i * r.step);
        r.pts[i] = ps.p;
        r.normals[i] = {-std::sin(ps.heading), std::cos(ps.heading)};
        r.curvature[i] = (float)ps.curvature;
        r.bank[i] = (float)superelevation(ps.curvature, 60, 0.08);
        r.terrainZ[i] = (float)T.height(ps.p);
        r.waterZ[i] = (float)T.roadWater(ps.p);
        r.crossSlope[i] = 0;
        r.bounds.add(ps.p);
    }
    r.length = L;
    for (const Curve& c : al.curves) r.minRadius = r.minRadius == 0 ? (float)c.radius : std::min(r.minRadius, (float)c.radius);
    r.xs = CrossSection::ramp((float)kRampLane, (float)kRampShoulder, (float)kRampLeftShoulder, twoWay);
    std::sort(cons.begin(), cons.end(), [](auto& a, auto& b) { return a.s < b.s; });
    applyProfile(P, T, r, cons, bridges, false);
    r.baseZ = r.roadZ;
    r.finalized = true;
    ok = r.profile.unmetConstraints == 0 && r.maxGrade <= maxGrade + 1e-4;
    return r;
}

double firstCrossing(const Road& a, const std::vector<V2>& b) {
    auto cr = [](V2 p, V2 q, V2 c) { return (q.x - p.x) * (c.y - p.y) - (q.y - p.y) * (c.x - p.x); };
    for (size_t i = 0; i + 1 < a.pts.size(); ++i)
        for (size_t j = 0; j + 1 < b.size(); ++j) {
            const V2 p = a.pts[i], q = a.pts[i + 1], u = b[j], v = b[j + 1];
            const double d1 = cr(p, q, u), d2 = cr(p, q, v), d3 = cr(u, v, p), d4 = cr(u, v, q);
            if (((d1 > 0) != (d2 > 0)) && ((d3 > 0) != (d4 > 0))) {
                const double t = d3 / (d3 - d4);
                return (i + t) * a.step;
            }
        }
    return -1;
}

double nearestStation(const Road& r, V2 p) {
    size_t best = 0;
    double bd = 1e300;
    for (size_t i = 0; i < r.pts.size(); ++i) {
        const double d = dist2(r.pts[i], p);
        if (d < bd) { bd = d; best = i; }
    }
    // refine on the neighbouring segments
    double s = best * r.step;
    for (int k : {-1, 1}) {
        const long j = (long)best + k;
        if (j < 0 || j >= (long)r.pts.size()) continue;
        const V2 a = r.pts[best], b = r.pts[j];
        const double t = std::clamp(dot(p - a, b - a) / std::max(1e-9, dist2(a, b)), 0.0, 1.0);
        if (t > 0) s = (best + k * t) * r.step;
    }
    return std::clamp(s, 0.0, r.align.length);
}

std::vector<ProfileConstraint> rampConstraints(const FwView& F, int side, double station, bool on, double L, double terminalZ,
                                               double plateau) {
    // Heights at the lanes' edge (where the ramp's lane meets them), not the
    // centreline: banking and a wide median make those differ.
    // (Just past the tip, where the aux lane has ended: the ramp's edge
    // meets the through lanes' edge.)
    const double past = station + (on ? -1.0 : 1.0) * (side == 0 ? 1.0 : -1.0) * 2.0;
    double zG;
    F.laneEdge(side, std::clamp(past, 0.0, F.length()), zG);
    const double sG = on ? L : 0.0, sT = on ? 0.0 : L;
    const double along = std::min(80.0, 0.2 * L);
    const double sAlong = on ? L - along : along;
    // Freeway level `along` m further on in its own travel direction from the
    // gore, which is where the ramp still runs beside it.
    const double fwAlong = station + (on ? -1.0 : 1.0) * (side == 0 ? 1.0 : -1.0) * along;
    double zAlong;
    F.laneEdge(side, std::clamp(fwAlong, 0.0, F.length()), zAlong);
    const double pl = std::min(plateau, 0.2 * L);
    return {
        {sG, zG - 0.05, zG + 0.05, false},
        {sAlong, std::min(zG, zAlong) - 0.4, std::max(zG, zAlong) + 0.4, false},
        {sT, terminalZ - 0.05, terminalZ + 0.05},
        {on ? pl : L - pl, terminalZ - 0.02 * pl, terminalZ + 0.02 * pl},
    };
}

bool attachRampTo(const Params& P, const Terrain& T, const RampRequest& rq, int id, Road& out) {
    const size_t m = rq.fw->mark();
    addAuxFor(*rq.fw, rq);
    bool ok = false;
    out = buildRamp(P, T, rq, id, ok);
    if (!ok && std::getenv("RG_DEBUG"))
        std::printf("  ramp fail (%s, side %d, s %.0f): L %.0f unmet %d grade %.3f\n", rq.on ? "on" : "off", rq.side, rq.station,
                    out.align.length, out.profile.unmetConstraints, out.maxGrade);
    if (!ok) rq.fw->undoTo(m);
    return ok;
}

Road buildRamp(const Params& P, const Terrain& T, const RampRequest& rq, int id, bool& ok) {
    ok = false;
    const FwView& F = *rq.fw;
    Road r;
    r.key = EdgeKey{7, id, rq.on, (int64_t)rq.side, 0};
    r.roadClass = kHighway;
    r.isRamp = true;
    r.importance = 0;

    if (!F.ground(rq.station)) return r;  // no gore on a bridge or in a tunnel
    V2 G;
    F.gore(rq.side, rq.station, G);
    const Pose fp = F.at(rq.station);
    V2 tau{std::cos(fp.heading), std::sin(fp.heading)};
    if (rq.side == 1) tau = tau * -1.0;  // direction of travel on that carriageway

    std::vector<V2> path;
    const V2 lead = leadDir(F, rq.side, rq.station, rq.on, G, kLead);
    // The terminal's lead point sets the heading there; on a skewed
    // crossroad it can land on (or past) the freeway, swinging the ramp
    // across its lanes. Shorten it to stay clear of the lanes' edge.
    V2 tLead = rq.terminalLead;
    if (rq.via.empty()) {
        auto clearance = [&](V2 q) {  // beyond the lanes' edge, on the ramp's side (m)
            const double c = F.nearest(q);
            const Pose P = F.at(c);
            double z;
            const double edge = F.laneEdge(rq.side, c, z);
            const double l = dot(q - P.p, V2{-std::sin(P.heading), std::cos(P.heading)});
            return (edge >= 0 ? l : -l) - std::abs(edge);
        };
        const double cT = clearance(rq.terminal), cL = clearance(tLead), want = 15.0;
        if (cL < want && cT > want) tLead = rq.terminal + (tLead - rq.terminal) * ((cT - want) / (cT - cL));
    }
    if (!rq.on) {
        path = {G, G + lead * kLead};
        if (rq.via.empty()) path.push_back(tLead);
        else path.insert(path.end(), rq.via.begin(), rq.via.end());
        path.push_back(rq.terminal);
    } else {
        path = {rq.terminal};
        if (rq.via.empty()) path.push_back(tLead);
        else path.insert(path.end(), rq.via.begin(), rq.via.end());
        path.push_back(G + lead * kLead);
        path.push_back(G);
    }
    const AlignmentStyle as{60, 70, 220, 0.5, 90, 5, 0.08};
    r.align = fitAlignment(path, as, true, true);
    const double L = r.align.length;
    if (!(L > 150)) return r;
    auto cons = rampConstraints(F, rq.side, rq.station, rq.on, L, rq.terminalZ, rq.plateau);
    for (const ProfileConstraint& pc : parallelConstraints(F, rq.side, rq.on, r.align)) cons.push_back(pc);
    Road out = finishRamp(P, T, r.align, r.key, false, cons, {}, 0.075, ok);
    if (ok) F.seat(out, rq.on ? 1 : 0, rq.side, rq.station);
    return out;
}

}  // namespace rg
