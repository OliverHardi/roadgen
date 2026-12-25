#include "surface.hpp"

#include <algorithm>
#include <cmath>

namespace rg {

Sta staAt(const Road& r, double s) {
    const size_t n = r.pts.size();
    const double f = std::clamp(s / r.step, 0.0, (double)(n - 1));
    const size_t a = std::min(n - 2, (size_t)f);
    const double t = f - a;
    Sta o;
    // Position and normal from the alignment itself (the samples lie on it),
    // so a range ending between samples meets a junction mouth exactly.
    const Pose ps = r.align.at(std::clamp(s, 0.0, r.align.length));
    o.p = ps.p;
    o.n = {-std::sin(ps.heading), std::cos(ps.heading)};
    o.z = lerp((double)r.roadZ[a], (double)r.roadZ[a + 1], t);
    o.bank = lerp((double)r.bank[a], (double)r.bank[a + 1], t);
    o.kind = r.kind[t < 0.5 ? a : a + 1];
    return o;
}

RoadSurface roadSurface(const Road& r, double s0, double s1, const std::vector<GoreSpan>& gores) {
    const CrossSection& xs = r.xs;
    RoadSurface S;
    // Stations: the range ends exactly, the samples in between, gore span
    // ends, and wherever a lane's width changes (a step gets a station
    // either side), so widths change exactly where they should.
    std::vector<double>& ss = S.ss;
    ss.push_back(s0);
    for (double s = std::ceil(s0 / r.step) * r.step; s < s1 - 0.05; s += r.step)
        if (s > s0 + 0.05) ss.push_back(s);
    ss.push_back(s1);
    // Tight curves (hairpins): more stations, so no segment turns more than
    // a few degrees.
    {
        constexpr double kMaxTurn = 4.0 * M_PI / 180.0;
        const size_t n = r.pts.size();
        const std::vector<double> base = ss;
        for (size_t k = 0; k + 1 < base.size(); ++k) {
            const double a = base[k], b = base[k + 1];
            if (b - a < 0.5) continue;
            double kmax = 0;
            for (double sv : {a, 0.5 * (a + b), b}) {
                kmax = std::max(kmax, std::abs(r.align.at(std::clamp(sv, 0.0, r.align.length)).curvature));
                const size_t i = std::min(n - 1, (size_t)std::lround(sv / r.step));
                if (i < r.curvature.size()) kmax = std::max(kmax, (double)std::abs(r.curvature[i]));
            }
            const int pieces = (int)std::ceil((b - a) * kmax / kMaxTurn);
            for (int q = 1; q < pieces; ++q) ss.push_back(a + (b - a) * q / pieces);
        }
    }
    for (const GoreSpan& g : gores)
        for (double e : {g.s0, g.s1})
            if (e > s0 + 0.05 && e < s1 - 0.05) ss.push_back(e);
    xs.changes(s0 + 0.05, s1 - 0.05, ss);
    std::sort(ss.begin(), ss.end());
    ss.erase(std::unique(ss.begin(), ss.end(), [](double a, double b) { return b - a < 0.02; }), ss.end());
    const size_t m = ss.size();
    S.st.resize(m);
    for (size_t k = 0; k < m; ++k) S.st[k] = staAt(r, ss[k]);
    const size_t segs = m > 0 ? m - 1 : 0;

    // Lane boundaries per side and station (outward from the reference line).
    std::vector<std::vector<double>> bd[2];
    for (int sd = 0; sd < 2; ++sd) {
        bd[sd].resize(m);
        for (size_t k = 0; k < m; ++k) xs.bounds(sd, ss[k], bd[sd][k]);
    }
    auto signedLat = [](int sd, double o) { return sd == 0 ? -o : o; };
    for (int sd = 0; sd < 2; ++sd) {
        S.edge[sd].resize(m);
        for (size_t k = 0; k < m; ++k) S.edge[sd][k] = signedLat(sd, bd[sd][k].back());
        S.gored[sd].assign(segs, 0);
        for (size_t k = 0; k < segs; ++k) {
            const double s = 0.5 * (ss[k] + ss[k + 1]);
            for (const GoreSpan& g : gores)
                if (g.side == sd && s > g.s0 && s < g.s1) S.gored[sd][k] = 1;
        }
    }
    auto gored = [&](int side, size_t k) { return side >= 0 && S.gored[side][k]; };

    // Surfaces: every lane (the outer shoulder gone along a gore) ...
    for (int sd = 0; sd < 2; ++sd) {
        const auto& L = xs.side[sd];
        for (size_t i = 0; i < L.size(); ++i) {
            if (L[i].kind == LaneKind::Median) continue;
            const bool outer = i + 1 == L.size() && L[i].kind == LaneKind::Shoulder;
            RoadSurface::Strip q{L[i].kind == LaneKind::Shoulder ? Paint::Shoulder : Paint::Asphalt, {}, {}, {}};
            q.a.resize(m);
            q.b.resize(m);
            q.on.assign(segs, 0);
            for (size_t k = 0; k < m; ++k) {
                q.a[k] = S.at(k, signedLat(sd, bd[sd][k][i]));
                q.b[k] = S.at(k, signedLat(sd, bd[sd][k][i + 1]));
            }
            bool any = false;
            for (size_t k = 0; k < segs; ++k) {
                const bool there = bd[sd][k][i + 1] - bd[sd][k][i] >= 0.005 || bd[sd][k + 1][i + 1] - bd[sd][k + 1][i] >= 0.005;
                q.on[k] = there && !(outer && gored(sd, k));
                any |= q.on[k];
            }
            if (any) S.strips.push_back(std::move(q));
        }
    }
    // ... and the median as one piece across the middle: grass (a step
    // down) where wide, paved with a barrier where narrow.
    S.barrier.assign(segs, 0);
    if (xs.divided()) {
        RoadSurface::Strip grass{Paint::GrassMedian, {}, {}, {}}, paved{Paint::PavedMedian, {}, {}, {}};
        for (RoadSurface::Strip* q : {&grass, &paved}) {
            const double dz = q == &grass ? -0.15 : 0.0;
            q->a.resize(m);
            q->b.resize(m);
            q->on.assign(segs, 0);
            for (size_t k = 0; k < m; ++k) {
                q->a[k] = S.at(k, -bd[0][k][1], dz);
                q->b[k] = S.at(k, bd[1][k][1], dz);
            }
        }
        for (size_t k = 0; k < segs; ++k) {
            const bool wide = xs.median(ss[k]) >= 9.0;
            (wide ? grass : paved).on[k] = 1;
            S.barrier[k] = !wide;
        }
        S.strips.push_back(std::move(grass));
        S.strips.push_back(std::move(paved));
    }

    // Paint along each lane boundary, whatever the cross-section paints
    // there (it changes along the road as lanes open and close).
    // Solid: runs of segments where present, not gored, and not across a
    // sudden step in width (e.g. an aux lane ending at a gore).
    auto solid = [&](auto&& lat, double w, bool yellow, int side, auto&& present) {
        PaintLine pl{yellow, w, {}};
        std::vector<P3> run;
        for (size_t k = 0; k < segs; ++k) {
            const bool ok = !gored(side, k) && present(k) && present(k + 1) &&
                            std::abs(lat(k + 1) - lat(k)) <= 2.0 * (ss[k + 1] - ss[k]) + 0.05;
            if (ok) {
                if (run.empty()) run.push_back(S.at(k, lat(k)));
                run.push_back(S.at(k + 1, lat(k + 1)));
            } else if (!run.empty()) {
                pl.runs.push_back(std::move(run));
                run.clear();
            }
        }
        if (!run.empty()) pl.runs.push_back(std::move(run));
        if (!pl.runs.empty()) S.lines.push_back(std::move(pl));
    };
    std::vector<double> tb;
    // Dashes: on a fixed pattern along the road (so pieces line up).
    auto dashes = [&](int sd, size_t i, double period, double on, double w, bool yellow, auto&& present) {
        PaintLine pl{yellow, w, {}};
        auto pt = [&](double s) {
            xs.bounds(sd, s, tb);
            const Sta q = staAt(r, s);
            const double l = signedLat(sd, tb[i]);
            const V2 p = q.p + q.n * l;
            return P3{p.x, p.y, q.z - q.bank * l};
        };
        for (double s = std::ceil(s0 / period) * period; s + on <= s1; s += period)
            if (present(s) && present(s + on)) pl.runs.push_back({pt(s), pt(s + on)});
        if (!pl.runs.empty()) S.lines.push_back(std::move(pl));
    };
    const double lw = lineWidth(r), dbl = 0.5 * (lw + kDoubleGap);  // (a double line's centres either side)
    for (int sd = 0; sd < 2; ++sd) {
        const auto& L = xs.side[sd];
        const double sg = sd == 0 ? -1.0 : 1.0;
        for (size_t i = 0; i < L.size(); ++i) {
            bool seen[7] = {};
            for (size_t k = 0; k < m; ++k) seen[(int)xs.marking(sd, i, ss[k])] = true;
            for (int t = 1; t < 7; ++t) {
                if (!seen[t]) continue;
                const Marking mk = (Marking)t;
                auto is = [&, i](double s) { return xs.marking(sd, i, s) == mk; };
                auto isK = [&](size_t k) { return is(ss[k]); };
                switch (mk) {
                    case Marking::Edge:
                    case Marking::EdgeYellow: {
                        // Just inside the traffic lane (a bay's edge: on it);
                        // gone where the shoulder it borders gives way to a gore.
                        const bool tr = carriesTraffic(L[i].kind);
                        const double into = !tr ? -0.12 : mk == Marking::Edge ? 0.0 : 0.12;
                        const int gs = i == 0 ? 1 - sd : (i + 1 == L.size() && L[i].kind == LaneKind::Shoulder ? sd : -1);
                        solid([&](size_t k) { return sg * (bd[sd][k][i] + into); }, lw, mk == Marking::EdgeYellow, gs, isK);
                        break;
                    }
                    case Marking::LaneLine: dashes(sd, i, kDashPeriod, kDashOn, lw, false, is); break;
                    case Marking::AuxLine: dashes(sd, i, kDotPeriod, kDotOn, 2.0 * lw, false, is); break;
                    case Marking::CentreDashed: dashes(sd, i, kDashPeriod, kDashOn, lw, true, is); break;
                    case Marking::CentreDouble:
                        solid([&](size_t) { return dbl; }, lw, true, -1, isK);
                        solid([&](size_t) { return -dbl; }, lw, true, -1, isK);
                        break;
                    case Marking::None: break;
                }
            }
        }
    }
    return S;
}

GoreSurface goreSurface(const Gore& g) {
    GoreSurface G;
    const std::vector<GoreStep> S = goreSteps(g, 1.0);
    if (S.size() < 2) return G;
    for (const GoreStep& s : S) {
        G.a.push_back({s.ax, s.ay, s.az});
        G.b.push_back({s.bx, s.by, s.bz});
    }
    // Off a's edge along its outward normal (toward b), m metres; height
    // blended from a's surface to b's across the gap.
    auto off = [](const GoreStep& s, double m) {
        const double t = s.gap > 1e-3 ? std::clamp(m / s.gap, 0.0, 1.0) : 0.0;
        return P3{s.ax + s.nx * m, s.ay + s.ny * m, s.az + (s.bz - s.az) * t};
    };
    auto offB = [](const GoreStep& s, double m) { return P3{s.bx - s.nx * m, s.by - s.ny * m, s.bz}; };  // from b's edge toward a
    // A step between samples (t: fractional index from the tip).
    auto at = [&](double t) {
        t = std::clamp(t, 0.0, (double)(S.size() - 1));
        const size_t i = std::min(S.size() - 2, (size_t)t);
        const double f = t - i;
        const GoreStep &p = S[i], &q = S[i + 1];
        auto L = [f](double a, double b) { return a + (b - a) * f; };
        GoreStep o{L(p.ax, q.ax), L(p.ay, q.ay), L(p.az, q.az), L(p.bx, q.bx), L(p.by, q.by), L(p.bz, q.bz), L(p.gap, q.gap),
                   L(p.sa, q.sa), L(p.sb, q.sb), L(p.nx, q.nx), L(p.ny, q.ny)};
        const double nl = std::hypot(o.nx, o.ny);
        if (nl > 1e-9) { o.nx /= nl; o.ny /= nl; }
        return o;
    };
    auto mid = [](P3 a, P3 b) { return P3{0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * (a.z + b.z)}; };
    // Edge lines just inside each lane edge, converging on the tip.
    // (white: wide channelizing lines; yellow: normal edge lines)
    const double ew = (g.yellow ? 1.0 : 2.0) * (g.a ? lineWidth(*g.a) : kLineFreeway);
    PaintLine edges{g.yellow, ew, {{}, {}}};
    for (const GoreStep& s : S) {
        edges.runs[0].push_back(off(s, -(0.05 + 0.5 * ew)));
        edges.runs[1].push_back(offB(s, -(0.05 + 0.5 * ew)));
    }
    G.lines.push_back(std::move(edges));
    // Chevron hatching (not between opposing traffic): a V every 8 m, its
    // point on the middle toward the tip, each arm running at about 45
    // degrees out to an edge line.
    if (g.yellow) return G;
    constexpr double kSpacing = 8.0, kBar = 0.45, kInset = 0.25;
    PaintLine chev{false, kBar, {}};
    const double last = (double)(S.size() - 1);
    double t = 0;
    while (t < last && S[std::min(S.size() - 1, (size_t)t)].gap < 1.2) t += 0.5;
    for (t += 2.0; t < last; t += kSpacing) {
        const GoreStep c0 = at(t), c1 = at(t + kBar * 1.41);
        const double reach = 0.5 * c0.gap - kInset;  // middle to edge line
        if (reach < 0.3 || t + reach + kBar * 1.41 > last) break;
        const GoreStep e0 = at(t + reach), e1 = at(t + reach + kBar * 1.41);
        const P3 c = mid(off(c0, 0.5 * c0.gap), off(c1, 0.5 * c1.gap));
        chev.runs.push_back({c, mid(off(e0, kInset), off(e1, kInset))});
        chev.runs.push_back({c, mid(offB(e0, kInset), offB(e1, kInset))});
    }
    if (!chev.runs.empty()) G.lines.push_back(std::move(chev));
    return G;
}

}  // namespace rg
