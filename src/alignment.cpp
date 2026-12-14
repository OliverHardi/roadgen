#include "alignment.hpp"

#include <cstdint>
#include <unordered_map>

namespace rg {
namespace {

V2 rot(V2 v, double h) {
    double c = std::cos(h), s = std::sin(h);
    return {c * v.x - s * v.y, s * v.x + c * v.y};
}
V2 dirOf(double h) { return {std::cos(h), std::sin(h)}; }
double headingOf(V2 d) { return std::atan2(d.y, d.x); }

struct Shape { double Ls, T; };

// Spiral length and tangent length (PI -> TS) of a symmetric curve.
Shape curveShape(double R, double delta, const AlignmentStyle& st) {
    double Ls = std::min({st.spiralRatio * R, st.maxSpiral, R * delta});
    double th = Ls / (2 * R);
    double xs = 0, ys = 0;
    if (Ls > 1e-9) {
        V2 c = clothoidLocal(Ls, R * Ls);
        xs = c.x;
        ys = c.y;
    }
    double p = ys - R * (1 - std::cos(th));  // shift of the arc away from the tangent
    double k = xs - R * std::sin(th);        // abscissa of the shifted PC
    return {Ls, (R + p) * std::tan(delta / 2) + k};
}

// Largest radius <= rMax whose tangent length fits in tMax.
double radiusForTangent(double tMax, double delta, double rMax, const AlignmentStyle& st) {
    if (curveShape(rMax, delta, st).T <= tMax) return rMax;
    double lo = 0.01, hi = rMax;
    for (int i = 0; i < 50; ++i) {
        double mid = 0.5 * (lo + hi);
        (curveShape(mid, delta, st).T <= tMax ? lo : hi) = mid;
    }
    return lo;
}

}  // namespace

V2 clothoidLocal(double s, double A2) {
    // x = s * sum (-1)^k t^2k / ((4k+1)(2k)!),  y = s * sum (-1)^k t^(2k+1) / ((4k+3)(2k+1)!)
    // with t = s^2 / (2 A2) the heading at s.
    const double t = s * s / (2 * A2);
    double x = 0, y = 0, term = 1;  // term = t^n / n!
    for (int n = 0; n < 40; ++n) {
        double v = term / (2 * n + 1);
        switch (n & 3) {
            case 0: x += v; break;
            case 1: y += v; break;
            case 2: x -= v; break;
            case 3: y -= v; break;
        }
        term *= t / (n + 1);
        if (term < 1e-17) break;
    }
    return {s * x, s * y};
}

double sideFriction(double v) { return std::max(0.08, 0.19 - 0.0008 * v); }
double designRadius(double v, double emax) { return v * v / (127.0 * (emax + sideFriction(v))); }
double curveSpeedKmh(double R, double emax) {
    // v^2 = 127 R (e + 0.19 - 0.0008 v)
    double b = 127.0 * R * 0.0008, c = 127.0 * R * (emax + 0.19);
    return 0.5 * (-b + std::sqrt(b * b + 4 * c));
}
double superelevation(double k, double v, double emax) {
    // Superelevation carries about half the lateral demand at design speed.
    double e = std::min(emax, v * v * std::abs(k) / (127.0 * 2.0));
    return k >= 0 ? e : -e;
}

std::vector<V2> simplifyDP(const std::vector<V2>& in, double eps) {
    const size_t n = in.size();
    if (n < 3) return in;
    std::vector<uint8_t> keep(n, 0);
    keep[0] = keep[n - 1] = 1;
    std::vector<std::pair<size_t, size_t>> stack{{0, n - 1}};
    while (!stack.empty()) {
        auto [i, j] = stack.back();
        stack.pop_back();
        double best = -1;
        size_t bi = 0;
        for (size_t k = i + 1; k < j; ++k) {
            double d = distToSegment(in[k], in[i], in[j]);
            if (d > best) { best = d; bi = k; }
        }
        if (best > eps) {
            keep[bi] = 1;
            stack.push_back({i, bi});
            stack.push_back({bi, j});
        }
    }
    std::vector<V2> out;
    for (size_t k = 0; k < n; ++k)
        if (keep[k]) out.push_back(in[k]);
    return out;
}

Pose Alignment::at(double s) const {
    if (elems.empty()) return {};
    s = std::clamp(s, 0.0, length);
    auto it = std::upper_bound(elems.begin(), elems.end(), s, [](double v, const Element& e) { return v < e.s0; });
    const Element& e = *(it == elems.begin() ? it : it - 1);
    const double u = std::clamp(s - e.s0, 0.0, e.length);
    const double h = e.anchorHeading;
    switch (e.type) {
        case ElemType::Line:
            return {e.anchor + dirOf(h) * u, h, 0.0};
        case ElemType::Arc: {
            const double k = e.curvature;
            V2 loc{std::sin(k * u) / k, (1 - std::cos(k * u)) / k};
            return {e.anchor + rot(loc, h), h + k * u, k};
        }
        case ElemType::Spiral: {
            const double sg = e.curvature >= 0 ? 1.0 : -1.0;
            const double A2 = e.length / std::abs(e.curvature);
            if (!e.reversed) {  // entry: curvature 0 -> k
                V2 loc = clothoidLocal(u, A2);
                return {e.anchor + rot({loc.x, sg * loc.y}, h), h + sg * u * u / (2 * A2), sg * u / A2};
            }
            // exit: walk backwards from the anchor (ST), where curvature is 0
            const double w = e.length - u;
            V2 loc = clothoidLocal(w, A2);
            return {e.anchor + rot({loc.x, -sg * loc.y}, h + M_PI), h - sg * w * w / (2 * A2), sg * w / A2};
        }
    }
    return {};
}

Alignment fitAlignment(const std::vector<V2>& path, const AlignmentStyle& st, bool lockStart, bool lockEnd) {
    // Locked lead points (path[1] / path[n-2]) force the road to leave / arrive
    // along a given tangent; they survive simplification and re-fitting.
    lockStart = lockStart && path.size() >= 3;
    lockEnd = lockEnd && path.size() >= 3 && !(lockStart && path.size() < 4);
    std::vector<V2> pi;
    {
        const size_t i0 = lockStart ? 1 : 0, i1 = lockEnd ? path.size() - 2 : path.size() - 1;
        if (lockStart) pi.push_back(path.front());
        std::vector<V2> mid(path.begin() + i0, path.begin() + i1 + 1);
        for (V2 p : simplifyDP(mid, st.piTolerance)) pi.push_back(p);
        if (lockEnd) pi.push_back(path.back());
    }
    // Hairpins. A sharp corner whose legs leave no room for a curve of a
    // usable radius (a switchback, its two legs nearly parallel) can't be
    // rounded by one curve tangent to both: that curve would sit far back
    // where the legs are 2R apart, cutting the climb off. Instead the tip is
    // widened into two corners of about 90 degrees, a connector about two
    // radii wide between them: a U-turn that keeps both legs.
    // No switchback near either end: the junction there needs a plain
    // approach. A sharp PI within 200 m of an end is dropped (the road takes
    // the chord, a little steeper).
    if (st.hairpins && pi.size() > 3) {
        // A locked lead (a square approach) that turns sharply: push it out
        // along its direction, so the turn comes clear of the junction.
        auto pushOut = [&](size_t end, size_t lead, size_t next) {
            const V2 a = normalize(pi[lead] - pi[end]), b = normalize(pi[next] - pi[lead]);
            const double dl = std::acos(std::clamp(dot(a, b), -1.0, 1.0));
            const double want = 200.0 + 3.0 * st.minRadius * std::tan(0.5 * std::min(dl, 170.0 * M_PI / 180.0));
            if (dl > 100.0 * M_PI / 180.0 && dist(pi[end], pi[lead]) < want) pi[lead] = pi[end] + a * want;
        };
        if (lockStart) pushOut(0, 1, 2);
        if (lockEnd) pushOut(pi.size() - 1, pi.size() - 2, pi.size() - 3);
    }
    if (st.hairpins)
        for (bool again = true; again && pi.size() > 2;) {
            again = false;
            double total = 0;
            for (size_t i = 1; i < pi.size(); ++i) total += dist(pi[i - 1], pi[i]);
            double along = 0;
            for (size_t i = 1; i + 1 < pi.size(); ++i) {
                along += dist(pi[i - 1], pi[i]);
                const bool lk = (lockStart && i == 1) || (lockEnd && i == pi.size() - 2);
                const V2 a = normalize(pi[i] - pi[i - 1]), b = normalize(pi[i + 1] - pi[i]);
                const double dl = std::acos(std::clamp(dot(a, b), -1.0, 1.0));
                // (clear of the curve's tangent too: a sharp turn starts far before its PI)
                const double tl = 3.0 * st.minRadius * std::tan(0.5 * std::min(dl, 170.0 * M_PI / 180.0));
                if (!lk && dl > 100.0 * M_PI / 180.0 && std::min(along, total - along) < 200.0 + tl) {
                    pi.erase(pi.begin() + i);
                    again = true;
                    break;
                }
            }
        }
    if (st.hairpins) {
        const double Rh = 1.3 * st.minRadius, h = 1.2 * Rh;
        std::vector<V2> out{pi.front()};
        for (size_t i = 1; i + 1 < pi.size(); ++i) {
            const bool lk = (lockStart && i == 1) || (lockEnd && i == pi.size() - 2);
            const V2 a = normalize(pi[i] - pi[i - 1]), b = normalize(pi[i + 1] - pi[i]);
            const double dl = std::acos(std::clamp(dot(a, b), -1.0, 1.0));
            const double room = 0.45 * std::min(dist(pi[i - 1], pi[i]), dist(pi[i], pi[i + 1]));
            const bool tight = dl > 120.0 * M_PI / 180.0 && (dl > 175.0 * M_PI / 180.0 || radiusForTangent(room, dl, 2.0 * st.minRadius, st) < 2.0 * st.minRadius - 1e-6);
            if (lk || !tight || room < 2.0 * h) {
                out.push_back(pi[i]);
                continue;
            }
            // Bisector into the wedge between the legs, and across it toward
            // the incoming leg's side.
            V2 bis = b - a;
            bis = length(bis) > 1e-9 ? normalize(bis) : V2{-a.y, a.x};
            V2 u = (a * -1.0) - bis * dot(a * -1.0, bis);
            if (length(u) < 1e-9) u = V2{-bis.y, bis.x} * (cross(a, b) >= 0 ? -1.0 : 1.0);
            u = normalize(u);
            out.push_back(pi[i] + u * h);
            out.push_back(pi[i] - u * h);
        }
        out.push_back(pi.back());
        pi = std::move(out);
    }
    std::vector<uint8_t> locked(pi.size(), 0);
    if (lockStart) locked[1] = 1;
    if (lockEnd) locked[pi.size() - 2] = 1;
    auto erasePI = [&](size_t i) {
        pi.erase(pi.begin() + i);
        locked.erase(locked.begin() + i);
    };

    std::vector<double> delta, R, T;
    std::vector<int> sign;
    auto deflection = [&](size_t i, int* sg) {
        V2 a = normalize(pi[i] - pi[i - 1]), b = normalize(pi[i + 1] - pi[i]);
        if (sg) *sg = cross(a, b) >= 0 ? 1 : -1;
        return std::acos(std::clamp(dot(a, b), -1.0, 1.0));
    };
    // Drop PIs that are duplicates or barely bend the road.
    auto clean = [&] {
        for (size_t i = 1; i + 1 < pi.size();) {
            const bool dup = dist(pi[i], pi[i - 1]) < 1.0;
            if (dup && locked[i] && !locked[i - 1] && i - 1 > 0) erasePI(i - 1);
            else if (dup || (!locked[i] && deflection(i, nullptr) < 0.005)) erasePI(i);
            else ++i;
        }
    };
    // Give every curve the preferred radius, then shrink curves until
    // neighbouring tangent lengths fit on the line between their PIs.
    auto solve = [&] {
        const size_t n = pi.size();
        delta.assign(n, 0); R.assign(n, 0); T.assign(n, 0); sign.assign(n, 1);
        for (size_t i = 1; i + 1 < n; ++i) {
            delta[i] = deflection(i, &sign[i]);
            if (delta[i] > 170.0 * M_PI / 180.0) { R[i] = 0; T[i] = 0; continue; }  // near U-turn: must be re-fitted
            R[i] = st.preferredRadius;
            T[i] = curveShape(R[i], delta[i], st).T;
        }
        if (!st.hairpins) {  // scale both tangents on each leg that's too short
            for (int pass = 0; pass < 12; ++pass) {
                bool changed = false;
                for (size_t j = 0; j + 1 < n; ++j) {
                    const double avail = dist(pi[j], pi[j + 1]) * 0.98, sum = T[j] + T[j + 1];
                    if (sum > avail) {
                        const double f = avail / sum;
                        T[j] *= f;
                        T[j + 1] *= f;
                        changed = true;
                    }
                }
                if (!changed) break;
            }
            for (size_t i = 1; i + 1 < n; ++i) {
                if (R[i] == 0) continue;
                R[i] = radiusForTangent(T[i], delta[i], st.preferredRadius, st);
                T[i] = curveShape(R[i], delta[i], st).T;
            }
            return;
        }
        // Fair shares: on each leg too short for both tangents, the largest
        // radius its two curves can both have; a curve takes the smallest of
        // its two legs' shares. Then each curve takes whatever room its
        // neighbours leave (a curve held small by its other leg frees some).
        // (the end legs keep 150 m straight at the junction where they can)
        auto avail = [&](size_t j) {
            const double a = dist(pi[j], pi[j + 1]) * 0.98;
            return j == 0 || j + 2 == n ? std::max(0.3 * a, a - 150.0) : a;
        };
        auto shared = [&](size_t j) {  // common radius of the curves at j, j+1 that fills leg j
            auto need = [&](double r) {
                double t = 0;
                for (size_t k : {j, j + 1})
                    if (k > 0 && k + 1 < n && R[k] > 0) t += curveShape(r, delta[k], st).T;
                return t;
            };
            if (need(st.preferredRadius) <= avail(j)) return (double)st.preferredRadius;
            double lo = 0.0, hi = st.preferredRadius;
            for (int it = 0; it < 50; ++it) {
                const double mid = 0.5 * (lo + hi);
                (need(mid) <= avail(j) ? lo : hi) = mid;
            }
            return lo;
        };
        std::vector<double> cap(n, st.preferredRadius);
        for (size_t j = 0; j + 1 < n; ++j) {
            const double r = shared(j);
            cap[j] = std::min(cap[j], r);
            cap[j + 1] = std::min(cap[j + 1], r);
        }
        for (size_t i = 1; i + 1 < n; ++i) {
            if (R[i] == 0) continue;
            R[i] = cap[i];
            T[i] = curveShape(R[i], delta[i], st).T;
        }
        for (int pass = 0; pass < 4; ++pass)
            for (size_t i = 1; i + 1 < n; ++i) {
                if (R[i] == 0) continue;
                const double room = std::min(avail(i - 1) - T[i - 1], avail(i) - T[i + 1]);
                R[i] = std::max(R[i], radiusForTangent(std::max(0.0, room), delta[i], st.preferredRadius, st));
                T[i] = curveShape(R[i], delta[i], st).T;
            }
    };

    // Curves tighter than the absolute minimum: merge with a neighbour bending
    // the same way (one bigger curve, as an engineer would), else drop the PI.
    auto fixTight = [&] {
    for (int iter = 0; iter < 500; ++iter) {
        clean();
        solve();
        const size_t n = pi.size();
        size_t worst = 0;
        double worstRatio = 1.0;
        for (size_t i = 1; i + 1 < n; ++i) {
            double ratio = R[i] / st.minRadius;
            if (ratio < worstRatio) { worstRatio = ratio; worst = i; }
        }
        if (worst == 0) break;

        if (locked[worst]) {
            // Can't move a locked lead point: give it room by dropping an
            // unlocked neighbour instead.
            size_t k = 0;
            if (worst + 2 < n && !locked[worst + 1]) k = worst + 1;
            else if (worst >= 2 && !locked[worst - 1]) k = worst - 1;
            if (k == 0) break;  // nothing left to adjust; accept the tight curve
            erasePI(k);
            continue;
        }
        const size_t i = worst;
        size_t j = 0;
        bool hasPrev = i >= 2, hasNext = i + 2 < n;
        if (hasPrev && hasNext) j = dist(pi[i - 1], pi[i]) < dist(pi[i], pi[i + 1]) ? i - 1 : i + 1;
        else if (hasPrev) j = i - 1;
        else if (hasNext) j = i + 1;

        bool merged = false;
        if (j != 0 && sign[j] == sign[i] && !locked[j]) {
            size_t a = std::min(i, j), b = std::max(i, j);
            V2 d1 = normalize(pi[a] - pi[a - 1]), d2 = normalize(pi[b + 1] - pi[b]);
            double den = cross(d1, d2);
            if (std::abs(den) > 1e-9) {
                double t = cross(pi[b] - pi[a], d2) / den;   // X = pi[a] + d1 t
                V2 X = pi[a] + d1 * t;
                double u = dot(pi[b] - X, d2);              // X = pi[b] - d2 u
                double span = dist(pi[a], pi[b]);
                if (t > 0 && u > 0 && t < 4 * span && u < 4 * span) {
                    pi[a] = X;
                    erasePI(b);
                    merged = true;
                }
            }
        }
        if (!merged) erasePI(i);
    }
    };

    // Build elements.
    auto build = [&] {
    Alignment al;
    al.pis = pi;
    double s = 0;
    V2 cur = pi.front();
    auto addLine = [&](V2 from, V2 to) {
        double L = dist(from, to);
        if (L < 1e-6) return;
        al.elems.push_back({ElemType::Line, s, L, from, headingOf(to - from), 0, false});
        s += L;
    };
    for (size_t i = 1; i + 1 < pi.size(); ++i) {
        const V2 dIn = normalize(pi[i] - pi[i - 1]), dOut = normalize(pi[i + 1] - pi[i]);
        const double hIn = headingOf(dIn), hOut = headingOf(dOut);
        const double r = R[i], dl = delta[i];
        const int sg = sign[i];
        if (dl < 1e-9 || r <= 0) continue;  // straight-through (locked) PI
        const Shape sh = curveShape(r, dl, st);
        const V2 TS = pi[i] - dIn * sh.T, ST = pi[i] + dOut * sh.T;
        addLine(cur, TS);

        Curve c;
        c.pi = pi[i];
        c.delta = dl;
        c.sign = sg;
        c.radius = r;
        c.spiralLength = sh.Ls;
        c.tangentLength = sh.T;
        c.sStart = s;
        c.speedKmh = (float)std::min<double>(st.designSpeed, curveSpeedKmh(r, st.emax));

        const double k = sg / r, th = sh.Ls / (2 * r);
        V2 sc = TS;
        if (sh.Ls > 1e-6) {
            al.elems.push_back({ElemType::Spiral, s, sh.Ls, TS, hIn, k, false});
            s += sh.Ls;
            V2 loc = clothoidLocal(sh.Ls, r * sh.Ls);
            sc = TS + rot({loc.x, sg * loc.y}, hIn);
        }
        const double arcLen = r * std::max(0.0, dl - 2 * th);
        if (arcLen > 1e-6) {
            al.elems.push_back({ElemType::Arc, s, arcLen, sc, hIn + sg * th, k, false});
            s += arcLen;
        }
        if (sh.Ls > 1e-6) {
            al.elems.push_back({ElemType::Spiral, s, sh.Ls, ST, hOut, k, true});
            s += sh.Ls;
        }
        c.sEnd = s;
        al.curves.push_back(c);
        cur = ST;
    }
    addLine(cur, pi.back());
    al.length = s;
    if (al.elems.empty()) {  // degenerate: both ends at the same point
        al.elems.push_back({ElemType::Line, 0, 0, pi.front(), 0, 0, false});
    }
    return al;
    };

    // A road mustn't come back over itself: where hairpin legs end up
    // closer than kClear (more than kApart further along), drop the
    // sharpest corner of that loop and refit.
    constexpr double kClear = 20.0, kApart = 150.0, kStep = 5.0;
    Alignment al;
    for (int rep = 0; rep < 60; ++rep) {
        fixTight();
        clean();
        solve();
        al = build();
        if (!st.hairpins) break;
        std::unordered_map<int64_t, std::vector<double>> grid;
        auto key = [&](int64_t x, int64_t y) { return x * 1000003 + y; };
        auto cellOf = [&](V2 p) { return std::pair{(int64_t)std::floor(p.x / kClear), (int64_t)std::floor(p.y / kClear)}; };
        std::vector<V2> q;
        for (double sv = 0; sv <= al.length; sv += kStep) q.push_back(al.at(sv).p);
        for (size_t i = 0; i < q.size(); ++i) {
            const auto [cx, cy] = cellOf(q[i]);
            grid[key(cx, cy)].push_back(i * kStep);
        }
        double s0 = -1, s1 = -1;
        for (size_t i = 0; i < q.size() && s0 < 0; ++i) {
            const auto [cx, cy] = cellOf(q[i]);
            for (int dx = -1; dx <= 1 && s0 < 0; ++dx)
                for (int dy = -1; dy <= 1 && s0 < 0; ++dy) {
                    auto it = grid.find(key(cx + dx, cy + dy));
                    if (it == grid.end()) continue;
                    for (double sj : it->second)
                        if (sj - i * kStep > kApart && dist(q[i], q[(size_t)std::lround(sj / kStep)]) < kClear) {
                            s0 = i * kStep;
                            s1 = sj;
                            break;
                        }
                }
        }
        if (s0 < 0) break;
        // The loop's corners: PIs whose curves lie between the two stations.
        size_t best = 0;
        double bestDelta = -1;
        for (const Curve& c : al.curves) {
            if (c.sEnd < s0 || c.sStart > s1) continue;
            for (size_t i = 1; i + 1 < pi.size(); ++i)
                if (!locked[i] && dist(pi[i], c.pi) < 1e-6 && c.delta > bestDelta) {
                    bestDelta = c.delta;
                    best = i;
                }
        }
        if (best == 0) break;
        erasePI(best);
    }
    return al;
}

namespace {
V2 rotV(V2 v, double h) {
    const double c = std::cos(h), s = std::sin(h);
    return {c * v.x - s * v.y, s * v.x + c * v.y};
}
}  // namespace

PathBuilder::PathBuilder(V2 p0, double h0) : p(p0), h(h0) { al.pis.push_back(p0); }

void PathBuilder::line(double L) {
    if (L <= 1e-6) return;
    al.elems.push_back({ElemType::Line, al.length, L, p, h, 0, false});
    al.length += L;
    p = p + dir() * L;
}

void PathBuilder::turn(double delta, double R, double Ls) {
    const int sg = delta >= 0 ? 1 : -1;
    const double ad = std::abs(delta), k = sg / R;
    Ls = std::clamp(std::min(Ls, R * ad * 0.45), 1.0, 1e9);
    Curve c;
    c.radius = R;
    c.spiralLength = Ls;
    c.delta = ad;
    c.sign = sg;
    c.sStart = al.length;
    al.elems.push_back({ElemType::Spiral, al.length, Ls, p, h, k, false});
    al.length += Ls;
    const Pose ps = al.at(al.length);
    const double arcLen = std::max(0.0, R * ad - Ls);
    al.elems.push_back({ElemType::Arc, al.length, arcLen, ps.p, ps.heading, k, false});
    al.length += arcLen;
    const Pose pc = al.at(al.length);
    const double hOut = pc.heading + sg * Ls / (2 * R);
    const V2 loc = clothoidLocal(Ls, Ls * R);
    const V2 anchor = pc.p - rotV({loc.x, -sg * loc.y}, hOut + M_PI);
    al.elems.push_back({ElemType::Spiral, al.length, Ls, anchor, hOut, k, true});
    al.length += Ls;
    p = anchor;
    h = hOut;
    c.sEnd = al.length;
    c.speedKmh = (float)curveSpeedKmh(R, 0.08);
    al.curves.push_back(c);
    al.pis.push_back(p);
}

void PathBuilder::fitTo(const std::vector<V2>& pts, double lead, const AlignmentStyle& st, bool lockEnd) {
    std::vector<V2> path = {p, p + dir() * lead};
    path.insert(path.end(), pts.begin(), pts.end());
    const Alignment b = fitAlignment(path, st, true, lockEnd);
    appendAlignment(al, b);
    const Pose e = al.at(al.length);
    p = e.p;
    h = e.heading;
}

void appendAlignment(Alignment& a, const Alignment& b) {
    const double off = a.length;
    for (Element e : b.elems) {
        e.s0 += off;
        a.elems.push_back(e);
    }
    for (Curve c : b.curves) {
        c.sStart += off;
        c.sEnd += off;
        a.curves.push_back(c);
    }
    for (size_t i = 1; i < b.pis.size(); ++i) a.pis.push_back(b.pis[i]);
    a.length += b.length;
}

}  // namespace rg
