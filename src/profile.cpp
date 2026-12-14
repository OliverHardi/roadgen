#include "profile.hpp"

#include <algorithm>
#include <cmath>

namespace rg {
namespace {

// AASHTO (metric) design K values, m per % of grade change.
constexpr double kSpeeds[] = {30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130};
constexpr double kCrest[] = {2, 4, 7, 11, 17, 26, 39, 52, 74, 95, 124};
constexpr double kSag[] = {6, 9, 13, 18, 23, 30, 38, 45, 55, 63, 73};

double interp(const double* ys, double v) {
    constexpr int n = sizeof(kSpeeds) / sizeof(kSpeeds[0]);
    if (v <= kSpeeds[0]) return ys[0];
    for (int i = 1; i < n; ++i)
        if (v <= kSpeeds[i]) return ys[i - 1] + (ys[i] - ys[i - 1]) * (v - kSpeeds[i - 1]) / (kSpeeds[i] - kSpeeds[i - 1]);
    return ys[n - 1];
}

void boxBlur(std::vector<double>& v, int radius) {
    const int n = (int)v.size();
    if (radius < 1 || n < 3) return;
    std::vector<double> prefix(n + 1, 0.0);
    for (int i = 0; i < n; ++i) prefix[i + 1] = prefix[i] + v[i];
    for (int i = 0; i < n; ++i) {
        int lo = std::max(0, i - radius), hi = std::min(n - 1, i + radius);
        v[i] = (prefix[hi + 1] - prefix[lo]) / (hi - lo + 1);
    }
}

double slope(const std::vector<VPI>& v, size_t i) { return (v[i + 1].z - v[i].z) / (v[i + 1].s - v[i].s); }

Profile fitOnce(const std::vector<float>& ground, double step, const ProfileStyle& st,
                const std::vector<ProfileConstraint>& cons, const std::vector<float>* wz) {
    const size_t n = ground.size();
    auto waterAt = [&](size_t i) { return wz ? (double)(*wz)[i] : st.waterLevel; };

    // 1. Ground line: terrain, smoothed, kept out of the water.
    std::vector<double> z(n);
    for (size_t i = 0; i < n; ++i) z[i] = std::max((double)ground[i], waterAt(i) + 2.0);
    const int radius = std::max(1, (int)(st.smoothing / step / 2));
    for (int pass = 0; pass < 3; ++pass) boxBlur(z, radius);
    for (size_t i = 0; i < n; ++i)
        if (ground[i] < waterAt(i)) z[i] = std::max(z[i], waterAt(i) + st.bridgeHeight);

    // 2. Constraints, ramped in and out below the max grade.
    // Approaches to a constrained point (overpass, junction) are built
    // gentler than the road's worst grade, but only for the approach itself:
    // further out the road may use its full grade to get where it's going.
    const double gr = std::min(0.8 * st.maxGrade, st.approachGrade);
    const double approach = 300.0;
    auto slack = [&](double d, bool gentle) {
        if (!gentle) return st.maxGrade * d;
        return d <= approach ? gr * d : gr * approach + st.maxGrade * (d - approach);
    };
    for (const ProfileConstraint& c : cons)
        for (size_t i = 0; i < n; ++i) {
            const double d = slack(std::abs(i * step - c.s), c.gentle);
            if (std::isfinite(c.zmin)) z[i] = std::max(z[i], c.zmin - d);
            if (std::isfinite(c.zmax)) z[i] = std::min(z[i], c.zmax + d);
        }

    // 3. Max grade.
    const double gmax = st.maxGrade * step * (1.0 - 1e-9);
    for (size_t i = 1; i < n; ++i) z[i] = std::clamp(z[i], z[i - 1] - gmax, z[i - 1] + gmax);
    for (size_t i = n - 1; i-- > 0;) z[i] = std::clamp(z[i], z[i + 1] - gmax, z[i + 1] + gmax);

    // 4. Grade line: fewest VPIs within tolerance (vertical Douglas-Peucker),
    //    always keeping the constrained stations. Chords of a grade-limited
    //    line are grade-limited too.
    std::vector<uint8_t> keep(n, 0);
    keep[0] = keep[n - 1] = 1;
    for (const ProfileConstraint& c : cons) keep[std::clamp<size_t>((size_t)std::llround(c.s / step), 0, n - 1)] = 1;
    std::vector<std::pair<size_t, size_t>> stack;
    for (size_t i = 0, prev = 0; i < n; ++i)
        if (keep[i] && i > prev) { stack.push_back({prev, i}); prev = i; }
    while (!stack.empty()) {
        auto [a, b] = stack.back();
        stack.pop_back();
        double best = -1;
        size_t bi = 0;
        for (size_t k = a + 1; k < b; ++k) {
            double chord = z[a] + (z[b] - z[a]) * double(k - a) / double(b - a);
            double d = std::abs(z[k] - chord);
            if (d > best) { best = d; bi = k; }
        }
        if (best > st.tolerance) {
            keep[bi] = 1;
            stack.push_back({a, bi});
            stack.push_back({bi, b});
        }
    }
    Profile p;
    std::vector<int> cIdx(n, -1);  // constraint owning a kept sample
    for (size_t k = 0; k < cons.size(); ++k) cIdx[std::clamp<size_t>((size_t)std::llround(cons[k].s / step), 0, n - 1)] = (int)k;
    for (size_t i = 0; i < n; ++i) {
        if (!keep[i]) continue;
        VPI v{i * step, z[i], 0.0};
        // A constrained VPI sits exactly at its station, inside its band
        // (ends of the road stay at the ends).
        if (cIdx[i] >= 0 && i > 0 && i + 1 < n) {
            const ProfileConstraint& c = cons[cIdx[i]];
            const double f = std::clamp(c.s / step, (double)i - 0.49, (double)i + 0.49);
            const size_t i0 = std::min(n - 2, (size_t)std::floor(f));
            v.s = f * step;
            v.z = std::clamp(z[i0] + (z[i0 + 1] - z[i0]) * (f - i0), c.zmin, c.zmax);
        }
        p.vpis.push_back(v);
    }

    // 5. Vertical curves: L = K * A, shrunk where neighbours don't leave room.
    const size_t m = p.vpis.size();
    std::vector<double> want(m, 0.0);
    for (size_t j = 1; j + 1 < m; ++j) {
        const double A = slope(p.vpis, j) - slope(p.vpis, j - 1);
        const double K = A < 0 ? crestK(st.designSpeed) : sagK(st.designSpeed);
        want[j] = p.vpis[j].L = K * std::abs(A) * 100.0;
    }
    for (int pass = 0; pass < 12; ++pass) {
        bool changed = false;
        for (size_t j = 0; j + 1 < m; ++j) {
            const double avail = (p.vpis[j + 1].s - p.vpis[j].s) * 0.98;
            const double sum = 0.5 * (p.vpis[j].L + p.vpis[j + 1].L);
            if (sum > avail) {
                const double f = avail / sum;
                p.vpis[j].L *= f;
                p.vpis[j + 1].L *= f;
                changed = true;
            }
        }
        if (!changed) break;
    }
    for (size_t j = 1; j + 1 < m; ++j)
        if (p.vpis[j].L < want[j] * 0.999 && want[j] > 1.0) ++p.shortCurves;
    return p;
}

}  // namespace

double crestK(double v) { return interp(kCrest, v); }
double sagK(double v) { return interp(kSag, v); }

double Profile::z(double s) const {
    const size_t n = vpis.size();
    if (n == 0) return 0;
    if (n == 1) return vpis[0].z;
    s = std::clamp(s, vpis.front().s, vpis.back().s);
    auto it = std::upper_bound(vpis.begin(), vpis.end(), s, [](double v, const VPI& p) { return v < p.s; });
    size_t i = std::min<size_t>(n - 2, (size_t)std::max<ptrdiff_t>(0, (it - vpis.begin()) - 1));
    for (size_t j : {i, i + 1}) {
        if (j == 0 || j == n - 1) continue;
        const VPI& v = vpis[j];
        if (v.L > 0 && std::abs(s - v.s) < 0.5 * v.L) {
            const double gin = slope(vpis, j - 1), gout = slope(vpis, j);
            const double x = s - (v.s - 0.5 * v.L);
            return v.z - gin * 0.5 * v.L + gin * x + (gout - gin) * x * x / (2 * v.L);
        }
    }
    return vpis[i].z + slope(vpis, i) * (s - vpis[i].s);
}

double Profile::grade(double s) const {
    const size_t n = vpis.size();
    if (n < 2) return 0;
    s = std::clamp(s, vpis.front().s, vpis.back().s);
    auto it = std::upper_bound(vpis.begin(), vpis.end(), s, [](double v, const VPI& p) { return v < p.s; });
    size_t i = std::min<size_t>(n - 2, (size_t)std::max<ptrdiff_t>(0, (it - vpis.begin()) - 1));
    for (size_t j : {i, i + 1}) {
        if (j == 0 || j == n - 1) continue;
        const VPI& v = vpis[j];
        if (v.L > 0 && std::abs(s - v.s) < 0.5 * v.L) {
            const double gin = slope(vpis, j - 1), gout = slope(vpis, j);
            return gin + (gout - gin) * (s - (v.s - 0.5 * v.L)) / v.L;
        }
    }
    return slope(vpis, i);
}

Profile fitConstrained(const std::vector<float>& ground, double step, const ProfileStyle& st,
                       const std::vector<ProfileConstraint>& cons, const std::vector<float>* water);

Profile fitProfile(const std::vector<float>& ground, double step, const ProfileStyle& st,
                   const std::vector<ProfileConstraint>& cons, const std::vector<float>* water) {
    if (ground.size() < 2) {
        Profile p;
        p.vpis = {{0, ground.empty() ? 0.0 : ground[0], 0}, {step, ground.empty() ? 0.0 : ground.back(), 0}};
        return p;
    }
    // Rivers (ground under the water to bridge) are constraints too: the
    // deck clear of the water over every wet stretch (at its ends and every
    // 60 m between), so the grade line and its curves can't sag into them.
    std::vector<ProfileConstraint> withWater;
    if (water && water->size() == ground.size()) {
        withWater = cons;
        const size_t n = ground.size();
        for (size_t i = 0; i < n;) {
            if (!(ground[i] < (*water)[i])) { ++i; continue; }
            size_t j = i;
            float wmax = -1e30f;
            while (j < n && ground[j] < (*water)[j]) wmax = std::max(wmax, (*water)[j]), ++j;
            const double s0 = i * step, s1 = (j - 1) * step;
            const int pieces = std::max(1, (int)std::ceil((s1 - s0) / 60.0));
            for (int q = 0; q <= pieces; ++q) {
                ProfileConstraint c;
                c.s = s0 + (s1 - s0) * q / pieces;
                c.zmin = wmax + st.bridgeHeight;
                c.gentle = false;
                withWater.push_back(c);
            }
            i = j;
        }
        std::sort(withWater.begin(), withWater.end(), [](const ProfileConstraint& a, const ProfileConstraint& b) { return a.s < b.s; });
    }
    return fitConstrained(ground, step, st, withWater.empty() ? cons : withWater, water);
}

Profile fitConstrained(const std::vector<float>& ground, double step, const ProfileStyle& st,
                       const std::vector<ProfileConstraint>& cons, const std::vector<float>* water) {
    // Vertical curves round off the VPI at a constrained station (a crest
    // over a bridge sags below its VPI), so nudge the targets and refit.
    std::vector<ProfileConstraint> eff = cons;
    Profile p;
    for (int it = 0; it < 8; ++it) {
        p = fitOnce(ground, step, st, eff, water);
        bool ok = true;
        for (size_t k = 0; k < cons.size(); ++k) {
            const double zc = p.z(cons[k].s);
            double shift = 0;
            if (zc < cons[k].zmin - 0.01) shift = cons[k].zmin - zc + 0.02;
            else if (zc > cons[k].zmax + 0.01) shift = cons[k].zmax - zc - 0.02;
            if (shift != 0) {
                eff[k].zmin += shift;
                eff[k].zmax += shift;
                ok = false;
            }
        }
        if (ok) break;
    }
    auto unmet = [&](const Profile& q, const ProfileConstraint& c) {
        const double zc = q.z(c.s);
        return zc < c.zmin - 0.05 || zc > c.zmax + 0.05;
    };
    bool anyUnmet = false;
    for (const ProfileConstraint& c : cons) anyUnmet |= unmet(p, c);
    if (anyUnmet) {
        // Fallbacks, in order of preference. Each refits from the original
        // targets (the grade line passes through all of them as kept VPIs)
        // and then shortens just the vertical curves that pull a target off.
        auto solve = [&](const ProfileStyle& sty) {
            Profile q = fitOnce(ground, step, sty, cons, water);
            for (int it = 0; it < 12; ++it) {
                bool changed = false;
                for (const ProfileConstraint& c : cons) {
                    if (!unmet(q, c)) continue;
                    for (size_t j = 1; j + 1 < q.vpis.size(); ++j) {
                        VPI& v = q.vpis[j];
                        if (v.L > 0 && std::abs(c.s - v.s) < 0.5 * v.L + 1e-6) {
                            v.L = v.L < 2.0 ? 0.0 : v.L * 0.5;
                            changed = true;
                        }
                    }
                }
                if (!changed) break;
            }
            q.shortCurves = 0;
            for (size_t j = 1; j + 1 < q.vpis.size(); ++j) {
                const double A = slope(q.vpis, j) - slope(q.vpis, j - 1);
                const double K = A < 0 ? crestK(st.designSpeed) : sagK(st.designSpeed);
                if (q.vpis[j].L < K * std::abs(A) * 100.0 * 0.999 && K * std::abs(A) * 100.0 > 1.0) ++q.shortCurves;
            }
            return q;
        };
        auto count = [&](const Profile& q) { int b = 0; for (const ProfileConstraint& c : cons) b += unmet(q, c); return b; };
        int best = count(p);
        // 1. Approach at the design grade instead of the gentle one.
        ProfileStyle steep = st;
        steep.approachGrade = st.maxGrade;
        if (Profile q = solve(steep); count(q) < best) { best = count(q); p = q; }
        // 2. A grade exception just big enough to connect the fixed points.
        if (best > 0) {
            std::vector<ProfileConstraint> sorted = cons;
            std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.s < b.s; });
            double need = st.maxGrade;
            for (size_t i = 0; i < sorted.size(); ++i)
                for (size_t j = i + 1; j < sorted.size(); ++j) {
                    const double ds = sorted[j].s - sorted[i].s;
                    if (ds < 1.0) continue;
                    const double gap = std::max({0.0, sorted[j].zmin - sorted[i].zmax, sorted[i].zmin - sorted[j].zmax});
                    need = std::max(need, gap / ds);
                }
            ProfileStyle ex = steep;
            ex.maxGrade = std::min(need * 1.03, 0.25);
            ex.approachGrade = ex.maxGrade;
            if (Profile q = solve(ex); count(q) < best) { best = count(q); p = q; }
        }
    }
    p.unmetConstraints = 0;
    for (const ProfileConstraint& c : cons) {
        const double zc = p.z(c.s);
        if (zc < c.zmin - 0.05 || zc > c.zmax + 0.05) ++p.unmetConstraints;
    }
    return p;
}

}  // namespace rg
