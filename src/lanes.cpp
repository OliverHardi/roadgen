#include "lanes.hpp"

#include <algorithm>
#include <cmath>

namespace rg {

float Lane::at(double s) const {
    if (keys.empty()) return 0.0f;
    const auto it = std::lower_bound(keys.begin(), keys.end(), s, [](const WidthKey& k, double v) { return k.s < v; });
    if (it == keys.end()) return keys.back().w;
    if (it->s == s) {  // on a key: the widest of a step
        float w = it->w;
        for (auto j = it + 1; j != keys.end() && j->s == s; ++j) w = std::max(w, j->w);
        return w;
    }
    if (it == keys.begin()) return it->w;
    const WidthKey &a = *(it - 1), &b = *it;
    double t = (s - a.s) / (b.s - a.s);
    // Tapers ease in and out (no corner where one starts or ends); the
    // median follows its per-sample widths as they are.
    if (kind != LaneKind::Median) t = t * t * (3.0 - 2.0 * t);
    return (float)(a.w + (b.w - a.w) * t);
}

Lane Lane::constant(LaneKind k, float w) { return Lane{k, {{0.0, w}}}; }

Lane Lane::span(LaneKind k, float w, double s0, double s1, double taper0, double taper1) {
    Lane l{k, {}};
    taper0 = std::max(0.0, taper0);
    taper1 = std::max(0.0, taper1);
    if (taper0 + taper1 > s1 - s0 && taper0 + taper1 > 0) {  // the tapers meet before full width
        const double sp = (s0 * taper1 + s1 * taper0) / (taper0 + taper1);
        const float wp = taper0 > 0 ? (float)(w * std::min(1.0, (sp - s0) / taper0)) : w;
        l.keys = {{s0, 0.0f}, {s0, taper0 > 0 ? 0.0f : wp}, {sp, wp}, {s1, taper1 > 0 ? 0.0f : wp}, {s1, 0.0f}};
    } else {
        // (A square end is a step: 0 and w at the same station.)
        l.keys = {{s0, 0.0f}, {s0 + taper0, w}, {s1 - taper1, w}, {s1, 0.0f}};
    }
    // Drop repeats (same station and width).
    l.keys.erase(std::unique(l.keys.begin(), l.keys.end(), [](const WidthKey& a, const WidthKey& b) { return a.s == b.s && a.w == b.w; }),
                 l.keys.end());
    return l;
}

CrossSection CrossSection::road(int lanes, float laneWidth, float outerShoulder, float innerShoulder, bool divided) {
    CrossSection x;
    for (auto& sd : x.side) {
        if (divided) {
            sd.push_back(Lane::constant(LaneKind::Median, 0.0f));
            sd.push_back(Lane::constant(LaneKind::Shoulder, innerShoulder));
        }
        for (int i = 0; i < lanes; ++i) sd.push_back(Lane::constant(LaneKind::Driving, laneWidth));
        sd.push_back(Lane::constant(LaneKind::Shoulder, outerShoulder));
    }
    return x;
}

CrossSection CrossSection::ramp(float laneWidth, float shoulder, float leftShoulder, bool twoWay) {
    CrossSection x;
    x.side[0] = {Lane::constant(LaneKind::Driving, laneWidth), Lane::constant(LaneKind::Shoulder, shoulder)};
    if (twoWay) x.side[1] = x.side[0];
    else x.side[1] = {Lane::constant(LaneKind::Shoulder, leftShoulder)};
    return x;
}

void CrossSection::bounds(int sd, double s, std::vector<double>& out) const {
    const auto& L = side[sd];
    out.resize(L.size() + 1);
    out[0] = 0;
    for (size_t i = 0; i < L.size(); ++i) out[i + 1] = out[i] + L[i].at(s);
}

double CrossSection::travelStart(int sd, double s) const {
    double o = 0;
    for (const Lane& l : side[sd]) {
        if (carriesTraffic(l.kind)) return o;
        o += l.at(s);
    }
    return 0;
}

double CrossSection::travelEdge(int sd, double s) const {
    double o = 0, e = 0;
    for (const Lane& l : side[sd]) {
        o += l.at(s);
        if (carriesTraffic(l.kind)) e = o;
    }
    return e;
}

double CrossSection::pavedEdge(int sd, double s) const {
    double o = 0;
    for (const Lane& l : side[sd]) o += l.at(s);
    return o;
}

double CrossSection::width(int sd, LaneKind k, double s) const {
    double w = 0;
    for (const Lane& l : side[sd])
        if (l.kind == k) w += l.at(s);
    return w;
}

double CrossSection::outerShoulder(int sd, double s) const {
    const auto& L = side[sd];
    return !L.empty() && L.back().kind == LaneKind::Shoulder ? L.back().at(s) : 0.0;
}

double CrossSection::innerShoulder(int sd, double s) const {
    const auto& L = side[sd];
    for (size_t i = 0; i < L.size(); ++i) {
        if (!carriesTraffic(L[i].kind)) continue;
        if (i > 0) return L[i - 1].kind == LaneKind::Shoulder ? L[i - 1].at(s) : 0.0;
        const auto& O = side[1 - sd];  // lanes start at the reference line: the other side's, if it has no traffic
        return !traffic(1 - sd) && !O.empty() && O[0].kind == LaneKind::Shoulder ? O[0].at(s) : 0.0;
    }
    return 0.0;
}

double CrossSection::median(double s) const { return divided() ? travelStart(0, s) + travelStart(1, s) : 0.0; }

bool CrossSection::divided() const {
    for (const Lane& l : side[0])
        if (l.kind == LaneKind::Median) return true;
    return false;
}

bool CrossSection::traffic(int sd) const { return count(sd, LaneKind::Driving) > 0; }

int CrossSection::count(int sd, LaneKind k) const {
    int n = 0;
    for (const Lane& l : side[sd]) n += l.kind == k;
    return n;
}

int CrossSection::lanesAt(int sd, double s) const {
    const double half = 0.5 * laneWidth();
    int n = 0;
    for (const Lane& l : side[sd])
        if ((l.kind == LaneKind::Driving || l.kind == LaneKind::Aux) && l.at(s) >= half) ++n;
    return n;
}

float CrossSection::laneWidth() const {
    for (const auto& L : side)
        for (const Lane& l : L)
            if (l.kind == LaneKind::Driving) return l.at(0.0);
    return 0.0f;
}

Marking CrossSection::marking(int sd, size_t i, double s) const {
    constexpr double kGone = 0.01;  // a lane narrower than this isn't there: its edges are one
    if (unmarked) return Marking::None;
    for (const auto& u : unmarkedSpans)
        if (s >= u.first && s <= u.second) return Marking::None;
    const auto& L = side[sd];
    if (i >= L.size() || L[i].at(s) < kGone) return Marking::None;
    const LaneKind b = L[i].kind;
    int j = (int)i - 1;  // the lane inside it, skipping lanes not there
    while (j >= 0 && L[j].at(s) < kGone) --j;
    if (j < 0) {
        const auto& O = side[1 - sd];
        size_t o = 0;
        while (o < O.size() && O[o].at(s) < kGone) ++o;
        const bool here = carriesTraffic(b), there = o < O.size() && carriesTraffic(O[o].kind);
        if (here && there) {  // the centre line of a two-way road
            if (sd == 1) return Marking::None;
            return count(0, LaneKind::Driving) <= 1 ? Marking::CentreDashed : Marking::CentreDouble;
        }
        return here ? Marking::EdgeYellow : Marking::None;  // a one-way road's left edge
    }
    const LaneKind a = L[j].kind;
    const bool ta = carriesTraffic(a), tb = carriesTraffic(b);
    if (!ta && tb) return Marking::EdgeYellow;  // a divided carriageway's inner edge
    if (ta && !tb) return Marking::Edge;
    if (!ta && !tb) return Marking::None;
    // Between two traffic lanes: only where both are at least half there.
    const double half = 0.5 * laneWidth();
    if (L[j].at(s) < half || L[i].at(s) < half) return Marking::None;
    if (a == LaneKind::Bay && b == LaneKind::Bay) return Marking::LaneLine;
    if (a == LaneKind::Bay || b == LaneKind::Bay) return Marking::Edge;
    if (a == LaneKind::Driving && b == LaneKind::Driving) return Marking::LaneLine;
    return oneWay() ? Marking::LaneLine : Marking::AuxLine;  // a ramp's added lanes are just more lanes
}

void CrossSection::add(int sd, const Lane& l) {
    auto& L = side[sd];
    auto it = L.end();
    if (l.kind == LaneKind::Bay) {
        it = std::find_if(L.begin(), L.end(), [](const Lane& q) { return q.kind == LaneKind::Driving; });
    } else if (!L.empty() && L.back().kind == LaneKind::Shoulder && carriesTraffic(l.kind)) {
        it = L.end() - 1;  // inside the outer shoulder
    }
    L.insert(it, l);
}

void CrossSection::removeNewest(int sd, LaneKind k) {
    auto& L = side[sd];
    for (size_t i = L.size(); i-- > 0;)
        if (L[i].kind == k) {
            L.erase(L.begin() + i);
            return;
        }
}

void CrossSection::removeAll(LaneKind k) {
    for (auto& L : side) L.erase(std::remove_if(L.begin(), L.end(), [k](const Lane& l) { return l.kind == k; }), L.end());
}

void CrossSection::setMedian(const std::vector<float>& full, double step) {
    for (auto& L : side)
        for (size_t i = 0; i < L.size(); ++i) {
            if (L[i].kind != LaneKind::Median) continue;
            const Lane* sh = i + 1 < L.size() && L[i + 1].kind == LaneKind::Shoulder ? &L[i + 1] : nullptr;
            L[i].keys.resize(full.size());
            for (size_t k = 0; k < full.size(); ++k)
                L[i].keys[k] = {k * step, std::max(0.0f, 0.5f * full[k] - (sh ? sh->at(k * step) : 0.0f))};
            if (L[i].keys.empty()) L[i].keys = {{0.0, 0.0f}};
        }
}

namespace {
// Blends a lane's width to `target` at station e, from its own width at
// e + dir * len (its keys in between blended alike).
void blendEnd(Lane& l, double e, double dir, double len, float target) {
    if (len <= 0) return;
    const double f = e + dir * len, lo = std::min(e, f), hi = std::max(e, f);
    std::vector<WidthKey> in;  // keys strictly inside, blended
    for (const WidthKey& k : l.keys)
        if (k.s > lo && k.s < hi) {
            const double u = 1.0 - std::abs(k.s - e) / len;  // 1 at the end
            in.push_back({k.s, (float)(k.w + (target - k.w) * u)});
        }
    const float wf = l.at(f);
    std::vector<WidthKey> out;
    for (const WidthKey& k : l.keys)
        if (dir > 0 ? k.s > hi : k.s < lo) out.push_back(k);
    out.push_back({e, target});
    out.push_back({f, wf});
    for (const WidthKey& k : in) out.push_back(k);
    std::stable_sort(out.begin(), out.end(), [](const WidthKey& a, const WidthKey& b) { return a.s < b.s; });
    l.keys = std::move(out);
}
}  // namespace

void CrossSection::meet(bool atStart, double L, const JointSection& j, double dropTaper, double widthTaper, double closeTaper) {
    const double e = atStart ? 0.0 : L, dir = atStart ? 1.0 : -1.0;
    for (auto& Ls : side) {
        int driving = 0, added = 0;
        bool firstTraffic = false;
        for (size_t i = 0; i < Ls.size(); ++i) {
            Lane& l = Ls[i];
            switch (l.kind) {
                case LaneKind::Driving:
                    firstTraffic = true;
                    if (driving++ < j.lanes) blendEnd(l, e, dir, widthTaper, j.laneWidth);
                    else blendEnd(l, e, dir, dropTaper, 0.0f);
                    break;
                case LaneKind::Aux:
                    firstTraffic = true;
                    if (l.at(e) < 0.01f) break;  // not there at this end
                    if (added++ < j.added) blendEnd(l, e, dir, widthTaper, j.laneWidth);
                    else blendEnd(l, e, dir, dropTaper, 0.0f);
                    break;
                case LaneKind::Bay: firstTraffic = true; break;
                case LaneKind::Shoulder:
                    if (i + 1 == Ls.size() && firstTraffic) blendEnd(l, e, dir, widthTaper, j.outerShoulder);
                    else if (!firstTraffic && divided()) blendEnd(l, e, dir, j.divided ? widthTaper : closeTaper, j.divided ? j.innerShoulder : 0.0f);
                    break;
                case LaneKind::Median: break;
            }
        }
    }
}

void CrossSection::changes(double s0, double s1, std::vector<double>& out) const {
    auto put = [&](double s) {
        if (s > s0 && s < s1) out.push_back(s);
    };
    for (const auto& L : side)
        for (const Lane& l : L)
            for (size_t j = 0; j < l.keys.size(); ++j) {
                const double s = l.keys[j].s;
                put(s);
                if (j + 1 < l.keys.size() && l.keys[j + 1].s == s) {
                    put(s - 0.1);
                    put(s + 0.1);
                }
                // Along an eased taper, enough stations to show its curve.
                if (j + 1 < l.keys.size() && l.kind != LaneKind::Median && l.keys[j + 1].s > s && l.keys[j + 1].w != l.keys[j].w)
                    for (int q = 1; q < 8; ++q) put(s + (l.keys[j + 1].s - s) * q / 8.0);
            }
}

uint64_t CrossSection::hash() const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    for (const auto& L : side) {
        mix(L.size());
        for (const Lane& l : L) {
            mix((uint64_t)l.kind);
            for (const WidthKey& k : l.keys) {
                mix((uint64_t)std::llround(k.s * 100));
                mix((uint64_t)std::llround(k.w * 1000));
            }
        }
    }
    return h;
}

}  // namespace rg
