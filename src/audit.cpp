#include "audit.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "earthworks.hpp"

namespace rg {

namespace {

V2 tangent(const Road& r, double s) {
    const Pose p = r.align.at(s);
    return {std::cos(p.heading), std::sin(p.heading)};
}
V2 leftOf(V2 d) { return {-d.y, d.x}; }

bool insidePoly(const std::vector<V2>& poly, V2 p) {
    bool in = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const V2 a = poly[i], b = poly[j];
        if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = !in;
    }
    return in;
}
double polyDist(const std::vector<V2>& poly, V2 p) {
    double d = 1e300;
    for (size_t i = 0; i < poly.size(); ++i) {
        const V2 a = poly[i], ab = poly[(i + 1) % poly.size()] - a;
        const double l2 = dot(ab, ab), t = l2 > 0 ? std::clamp(dot(p - a, ab) / l2, 0.0, 1.0) : 0.0;
        d = std::min(d, dist(a + ab * t, p));
    }
    return d;
}

// Paved edges (shoulders included), signed laterals, at station s.
void paved(const Road& r, double s, double& left, double& right) {
    left = r.xs.pavedEdge(1, s);
    right = -r.xs.pavedEdge(0, s);
}

std::string name(const Road& r) {
    char b[96];
    if (r.isRamp)
        std::snprintf(b, sizeof b, "ramp k%d.%lld.%lld.%lld.%lld %d+%d L%.0f", r.key.tier, (long long)r.key.ax, (long long)r.key.ay,
                      (long long)r.key.bx, (long long)r.key.by, r.xs.count(0, LaneKind::Driving), r.xs.count(1, LaneKind::Driving), r.align.length);
    else
        std::snprintf(b, sizeof b, "%s %d+%d%s", roadClassName(r.roadClass), r.xs.count(0, LaneKind::Driving), r.xs.count(1, LaneKind::Driving),
                      r.xs.divided() ? " div" : "");
    return b;
}

// A road end as seen from a common frame at P: D points out of the trunk,
// L is left of D.
struct Frame {
    V2 P, D, L;
    double lat(V2 w) const { return dot(w - P, L); }
};

struct Interval { double lo, hi; int dir; const Road* r; double s; };  // dir: +1 travels along D

// Lane intervals of r at station s in frame F.
void lanes(const Road& r, double s, const Frame& F, std::vector<Interval>& out) {
    const Pose p = r.align.at(s);
    const V2 n = leftOf(tangent(r, s));
    const double along = dot(tangent(r, s), F.D) > 0 ? 1.0 : -1.0;
    for (int c = 0; c < (r.xs.oneWay() ? 1 : 2); ++c) {
        if (r.xs.travelEdge(c, s) - r.xs.travelStart(c, s) < 0.1) continue;
        const double a = F.lat(p.p + n * edgeLat(r, c, 0, s)), b = F.lat(p.p + n * edgeLat(r, c, 1, s));
        out.push_back({std::min(a, b), std::max(a, b), (int)(along * (c == 0 ? 1 : -1)), &r, s});
    }
}

// Height of r's surface at common lateral c (r at station s).
double zAt(const Road& r, double s, const Frame& F, double c) {
    const Pose p = r.align.at(s);
    const V2 n = leftOf(tangent(r, s));
    const double k = dot(n, F.L);
    const double l = std::abs(k) > 1e-6 ? (c - F.lat(p.p)) / k : 0.0;
    return surfaceZ(r, s, l);
}

struct End { const Road* r; int e; double s; V2 p, out; double width; };

}  // namespace

AuditStats auditConnections(const std::vector<const Road*>& roads, const std::vector<Intersection>& ixs,
                            const std::vector<Gore>& gores, std::FILE* out, bool verbose) {
    AuditStats st;
    std::vector<End> ends;
    for (const Road* r : roads) {
        if (!r->finalized || r->pts.size() < 3 || r->roadZ.size() != r->pts.size()) continue;
        size_t i0, i1;
        drawRange(*r, i0, i1);
        if (i1 <= i0 + 1) continue;
        for (int e = 0; e < 2; ++e) {
            const double s = e == 0 ? i0 * r->step : i1 * r->step;
            double l, rt;
            paved(*r, s, l, rt);
            const V2 t = tangent(*r, s);
            ends.push_back({r, e, s, r->align.at(s).p, e == 0 ? t * -1.0 : t, l - rt});
        }
    }
    const double tol = 0.05, ztol = 0.05;
    for (const End& E : ends) {
        const Road& r = *E.r;
        ++st.ends;
        if (r.lane && E.e == 0) { ++st.deadEnd; continue; }  // a spur's dead end, by design
        // Junction leg?
        bool jn = false;
        for (const Intersection& ix : ixs) {
            if (dist(ix.pos, E.p) > 400) continue;
            for (const IxLegGeom& g : ix.legs)
                if (g.key == r.key && dist(g.mouth, E.p) < 4.0) jn = true;
            if (!jn && ix.outline.size() >= 3) {
                jn = polyDist(ix.outline, E.p) < 3.0 || insidePoly(ix.outline, E.p);
            }
            if (jn) break;
        }
        if (jn) {
            ++st.junction;
            continue;
        }
        // At a node with a junction plan whose pad isn't built (a leg out of
        // the generated area): not this audit's business. (Checked before
        // abutting: the through road's two halves meet there too.)
        if (r.ends[E.e].present && r.ends[E.e].family >= kIxTee) {
            ++st.unbuilt;
            continue;
        }
        // Abutting ends: across the end line, inside the paved width, parallel, continuing on.
        double pl, pr;
        paved(r, E.s, pl, pr);
        const Frame F{E.p, E.out, leftOf(E.out)};
        std::vector<const End*> grp;
        for (const End& Q : ends) {
            if (Q.r == E.r) continue;
            if (std::abs(dot(Q.p - E.p, F.D)) > 2.0) continue;
            const double c = F.lat(Q.p);
            if (c < -E.width - 8 || c > E.width + 8 || dist(Q.p, E.p) > E.width + 20) continue;
            if (dot(Q.out, F.D) > -0.95) continue;
            grp.push_back(&Q);
        }
        // Kinks: another road's end here, its heading off this one's.
        int here = 0;
        for (const End& Q : ends) here += dist(Q.p, E.p) < 3.0;
        if (const char* kk = std::getenv("RG_AUDIT_KINKS"); kk && here == 2)
            for (const End& Q : ends)
                if (Q.r > E.r && dist(Q.p, E.p) < 3.0) {
                    const double k = std::acos(std::clamp(-dot(Q.out, E.out), -1.0, 1.0)) * 180 / M_PI;
                    if (k > std::atof(kk))
                        std::fprintf(out, "KINK  (%.0f,%.0f) %.1f deg: %s %s (through %d) / %s %s (through %d)\n", E.p.x, E.p.y, k, name(r).c_str(),
                                     E.e ? "end" : "start", E.e ? r.throughEnd : r.throughStart, name(*Q.r).c_str(), Q.e ? "end" : "start",
                                     Q.e ? Q.r->throughEnd : Q.r->throughStart);
                }
        if (!grp.empty()) {
            ++st.abut;
            // The widest end of the group reports (ties: the lower address).
            bool trunk = true;
            for (const End* Q : grp)
                if (Q->width > E.width + 0.5 || (std::abs(Q->width - E.width) <= 0.5 && Q->r < E.r)) trunk = false;
            if (!trunk) continue;
            std::vector<Interval> R, M;
            lanes(r, E.s, F, R);
            for (const End* Q : grp) lanes(*Q->r, Q->s, F, M);
            std::string why;
            char buf[256];
            for (int dir : {1, -1}) {
                std::vector<Interval> a, b;
                for (auto& i : R) if (i.dir == dir) a.push_back(i);
                for (auto& i : M) if (i.dir == dir) b.push_back(i);
                std::sort(a.begin(), a.end(), [](auto& x, auto& y) { return x.lo < y.lo; });
                std::sort(b.begin(), b.end(), [](auto& x, auto& y) { return x.lo < y.lo; });
                if (a.empty() && b.empty()) continue;
                if (a.empty() || b.empty()) {
                    std::snprintf(buf, sizeof buf, " [dir%+d: lanes only on %s side]", dir, a.empty() ? "far" : "this");
                    why += buf;
                    continue;
                }
                double wa = 0, wb = 0;
                for (auto& i : a) wa += i.hi - i.lo;
                for (auto& i : b) wb += i.hi - i.lo;
                const double dlo = b.front().lo - a.front().lo, dhi = b.back().hi - a.back().hi;
                double seams = 0;
                for (size_t k = 1; k < b.size(); ++k) seams = std::max(seams, std::abs(b[k].lo - b[k - 1].hi));
                for (size_t k = 1; k < a.size(); ++k) seams = std::max(seams, std::abs(a[k].lo - a[k - 1].hi));
                // A seam of this side's own (a median) is allowed when the far side has it too.
                if (std::abs(dlo) > tol || std::abs(dhi) > tol || (seams > tol && a.size() == 1 && b.size() == 1)) {
                    std::snprintf(buf, sizeof buf, " [dir%+d: this %.2f..%.2f (%.2f m) far %.2f..%.2f (%.2f m in %zu)]", dir, a.front().lo,
                                  a.back().hi, wa, b.front().lo, b.back().hi, wb, b.size());
                    why += buf;
                } else if (b.size() > 1) {
                    for (size_t k = 1; k < b.size(); ++k)
                        if (std::abs(b[k].lo - b[k - 1].hi) > tol) {
                            std::snprintf(buf, sizeof buf, " [dir%+d: far lanes %s %.2f m]", dir, b[k].lo > b[k - 1].hi ? "gap" : "overlap",
                                          std::abs(b[k].lo - b[k - 1].hi));
                            why += buf;
                        }
                }
                // Heights at every lane edge of this side.
                double dz = 0;
                for (auto& i : a)
                    for (double c : {i.lo, i.hi, 0.5 * (i.lo + i.hi)})
                        for (auto& j : b)
                            if (c >= j.lo - 0.1 && c <= j.hi + 0.1)
                                dz = std::max(dz, std::abs(zAt(r, E.s, F, c) - zAt(*j.r, j.s, F, c)));
                if (dz > ztol) {
                    std::snprintf(buf, sizeof buf, " [dir%+d: height step %.2f m]", dir, dz);
                    why += buf;
                }
            }
            // Opposite-direction lanes overlapping.
            for (auto& i : R)
                for (auto& j : M)
                    if (i.dir != j.dir && std::min(i.hi, j.hi) - std::max(i.lo, j.lo) > 0.1) {
                        std::snprintf(buf, sizeof buf, " [opposing lanes overlap %.2f m]", std::min(i.hi, j.hi) - std::max(i.lo, j.lo));
                        why += buf;
                    }
            // Paved extents.
            double ml = 1e9, mr = -1e9;
            for (const End* Q : grp) {
                double ql, qr;
                paved(*Q->r, Q->s, ql, qr);
                const Pose qp = Q->r->align.at(Q->s);
                const V2 n = leftOf(tangent(*Q->r, Q->s));
                const double a = F.lat(qp.p + n * ql), b = F.lat(qp.p + n * qr);
                ml = std::min({ml, a, b});
                mr = std::max({mr, a, b});
            }
            const double tl = F.lat(r.align.at(E.s).p + leftOf(tangent(r, E.s)) * pl),
                         tr = F.lat(r.align.at(E.s).p + leftOf(tangent(r, E.s)) * pr);
            if (std::abs(std::min(tl, tr) - ml) > 0.1 || std::abs(std::max(tl, tr) - mr) > 0.1) {
                std::snprintf(buf, sizeof buf, " [paved this %.2f..%.2f far %.2f..%.2f]", std::min(tl, tr), std::max(tl, tr), ml, mr);
                why += buf;
            }
            if (const char* at = std::getenv("RG_AUDIT_AT")) {
                double qx = 0, qy = 0;
                std::sscanf(at, "%lf,%lf", &qx, &qy);
                if (dist(E.p, V2{qx, qy}) < 30) {
                    std::fprintf(out, "   trunk s %.1f of %.1f (cut %.0f/%.0f) roadZ %.2f profile %.2f\n", E.s, r.align.length, r.cutStart, r.cutEnd,
                                 surfaceZ(r, E.s, 0), r.profile.z(E.s));
                    for (const End* Q : grp)
                        std::fprintf(out, "   member %s s %.1f roadZ %.2f profile %.2f lat %.2f\n", name(*Q->r).c_str(), Q->s, surfaceZ(*Q->r, Q->s, 0),
                                     Q->r->profile.z(Q->s), F.lat(Q->p));
                }
            }
            if (!why.empty()) ++st.abutBad;
            if (!why.empty() || verbose) {
                std::fprintf(out, "ABUT  (%.0f,%.0f) %s%s meets", E.p.x, E.p.y, name(r).c_str(), r.link[E.e].on ? " (linked)" : "");
                for (const End* Q : grp) std::fprintf(out, " %s;", name(*Q->r).c_str());
                std::fprintf(out, "%s\n", why.empty() ? " ok" : why.c_str());
            }
            continue;
        }
        // Gore tip?
        const Gore* tip = nullptr;
        for (const Gore& g : gores)
            if (g.a == E.r && std::abs(g.aTip - E.s) < 3.0) { tip = &g; break; }
        if (tip) {
            ++st.gore;
            const auto S = goreSteps(*tip, 2.0);
            std::string why;
            char buf[200];
            // (Measured from 2 m past the tip: a lane on the far side may end
            // square right at it.)
            const size_t k0 = std::min<size_t>(1, S.size());
            if (S.size() > k0) {
                if (std::abs(S[k0].gap) > 0.15) { std::snprintf(buf, sizeof buf, " [tip gap %.2f]", S[k0].gap); why += buf; }
                double back = 0, dz = 0, mn = 1e9;
                for (size_t k = k0; k < S.size(); ++k) {
                    mn = std::min(mn, S[k].gap);
                    if (k > k0) back = std::max(back, S[k - 1].gap - S[k].gap);
                    // At most ~8% across the paved gore (as the ramp profile allows).
                    if (S[k].gap <= edgeShoulder(*tip->a, tip->aSide, tip->aEdge, S[k].sa) + edgeShoulder(*tip->b, tip->bSide, tip->bEdge, S[k].sb))
                        dz = std::max(dz, std::abs(S[k].az - S[k].bz) - 0.08 * std::max(0.0, S[k].gap));
                }
                if (back > 0.1) { std::snprintf(buf, sizeof buf, " [gap narrows by %.2f]", back); why += buf; }
                if (mn < -0.15) { std::snprintf(buf, sizeof buf, " [overlap %.2f]", -mn); why += buf; }
                if (dz > 0.15) { std::snprintf(buf, sizeof buf, " [edge height step %.2f beyond 8%%]", dz); why += buf; }
                // The neighbour's lane edge should hold still past the tip.
                const double l0 = edgeLat(*tip->b, tip->bSide, tip->bEdge, S[k0].sb),
                             l1 = edgeLat(*tip->b, tip->bSide, tip->bEdge, S[std::min<size_t>(S.size() - 1, 10)].sb);
                if (std::abs(l1 - l0) > 0.3) { std::snprintf(buf, sizeof buf, " [neighbour edge moves %.2f in 20 m]", l1 - l0); why += buf; }
                // Before the tip (this road not yet there) the neighbour carries
                // the lane on: its outer edge should hold still up to the tip.
                if (S.size() > 5) {
                    const double dir = S[5].sb > S[0].sb ? 1.0 : -1.0, sb0 = S[0].sb;
                    const double u2 = edgeLat(*tip->b, tip->bSide, tip->bEdge, sb0 - dir * 2.0),
                                 u20 = edgeLat(*tip->b, tip->bSide, tip->bEdge, sb0 - dir * 20.0);
                    if (std::abs(u2 - u20) > 0.3) { std::snprintf(buf, sizeof buf, " [neighbour edge moves %.2f in 20 m before tip]", u2 - u20); why += buf; }
                }
            }
            // This road's other edge: a lane ending or starting right at the tip?
            const double sIn = E.s + (E.e == 0 ? 20.0 : -20.0);
            auto added = [&](double q) { return r.xs.width(0, LaneKind::Aux, q) + r.xs.width(1, LaneKind::Aux, q); };
            const double w0 = added(E.s), w1 = added(sIn);
            if (std::abs(w1 - w0) > 0.3) { std::snprintf(buf, sizeof buf, " [own width changes %.2f within 20 m of tip]", w1 - w0); why += buf; }
            if (const char* at = std::getenv("RG_AUDIT_AT")) {
                double qx = 0, qy = 0;
                std::sscanf(at, "%lf,%lf", &qx, &qy);
                if (dist(E.p, V2{qx, qy}) < 30) {
                    for (V2 pi : tip->a->align.pis) {
                        double best = 1e300, lat = 0, sb = 0;
                        for (size_t i = 0; i < tip->b->pts.size(); ++i)
                            if (const double d = dist(tip->b->pts[i], pi); d < best) { best = d; lat = dot(pi - tip->b->pts[i], tip->b->normals[i]); sb = i * tip->b->step; }
                        std::fprintf(out, "   PI (%.0f,%.0f) lateral %.1f at sb %.0f\n", pi.x, pi.y, lat, sb);
                    }
                }
                if (dist(E.p, V2{qx, qy}) < 30)
                    for (const auto& q : S)
                        std::fprintf(out, "   sa %.1f sb %.1f gap %.2f za %.2f zb %.2f bEdgeLat %.2f med %.2f added %.2f bay %.2f\n", q.sa, q.sb, q.gap, q.az,
                                     q.bz, edgeLat(*tip->b, tip->bSide, tip->bEdge, q.sb), tip->b->xs.median(q.sb),
                                     tip->b->xs.width(tip->bSide, LaneKind::Aux, q.sb), tip->b->xs.width(tip->bSide, LaneKind::Bay, q.sb));
            }
            if (!why.empty()) ++st.goreBad;
            if (!why.empty() || verbose)
                std::fprintf(out, "GORE  (%.0f,%.0f) %s beside %s (%s %s edge)%s\n", E.p.x, E.p.y, name(r).c_str(),
                             name(*tip->b).c_str(), tip->aEdge ? "right" : "left", E.e ? "end" : "start", why.empty() ? " ok" : why.c_str());
            continue;
        }
        // Nothing else near: the edge of the generated area.
        {
            bool any = false;
            for (const Road* q : roads)
                if (q != E.r && q->bounds.expanded(100).contains(E.p)) any = true;
            if (!any) {
                ++st.edge;
                continue;
            }
        }
        ++st.loose;
        // Nearest other road, and how far off its edges this end is.
        const Road* nb = nullptr;
        double best = 1e9, lat = 0;
        for (const Road* q : roads) {
            if (q == E.r || !q->finalized || !q->bounds.expanded(60).contains(E.p)) continue;
            for (size_t i = 0; i < q->pts.size(); ++i)
                if (const double d = dist(q->pts[i], E.p); d < best) {
                    best = d;
                    nb = q;
                    lat = dot(E.p - q->pts[i], q->normals[i]);
                }
        }
        // Another road's end right here, at an angle?
        const End* co = nullptr;
        for (const End& Q : ends)
            if (Q.r != E.r && dist(Q.p, E.p) < 2.0) { co = &Q; break; }
        std::fprintf(out, "LOOSE (%.0f,%.0f) %s %s", E.p.x, E.p.y, name(r).c_str(), E.e ? "end" : "start");
        if (co)
            std::fprintf(out, ": meets %s end at %.0f deg (through %d/%d, nodes %d)", name(*co->r).c_str(),
                         std::acos(std::clamp(-dot(co->out, E.out), -1.0, 1.0)) * 180 / M_PI, E.e ? r.throughEnd : r.throughStart,
                         co->e ? co->r->throughEnd : co->r->throughStart, (int)r.ends[E.e].family);
        if (nb) std::fprintf(out, ": nearest %s %.1f m away (lateral %.1f)", name(*nb).c_str(), best, lat);
        std::fprintf(out, "\n");
    }
    std::fprintf(out, "audit: %d road ends: %d junction (+%d unbuilt), %d abut (%d bad), %d gore tips (%d bad), %d loose, %d at area edge, %d spur dead ends\n",
                 st.ends, st.junction, st.unbuilt, st.abut, st.abutBad, st.gore, st.goreBad, st.loose, st.edge, st.deadEnd);
    return st;
}

}  // namespace rg
