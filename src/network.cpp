#include "network.hpp"

#include <tuple>

namespace rg {
namespace {

uint64_t cellKey(int64_t x, int64_t y) { return ((uint64_t)(uint32_t)x << 32) | (uint32_t)y; }

bool ownerLess(const Attractor& a, const Attractor& b) {
    return a.cx < b.cx || (a.cx == b.cx && a.cy < b.cy);
}

}  // namespace

const Attractor& Network::attractor(int tier, int64_t cx, int64_t cy) {
    auto& m = attractors_[tier];
    uint64_t k = cellKey(cx, cy);
    if (auto it = m.find(k); it != m.end()) return it->second;
    Attractor a = tier == 0 ? computeRegional(cx, cy) : computeInterstate(cx, cy);
    return m.emplace(k, a).first->second;
}

const std::vector<Edge>& Network::ownedEdges(int tier, int64_t cx, int64_t cy) {
    auto& m = edges_[tier];
    uint64_t k = cellKey(cx, cy);
    if (auto it = m.find(k); it != m.end()) return it->second;
    auto edges = computeOwnedEdges(tier, cx, cy);
    return m.emplace(k, std::move(edges)).first->second;
}

Attractor Network::computeRegional(int64_t cx, int64_t cy) const {
    const double C = P.cellSize;
    uint64_t h = hashCell(cx, cy, hashCombine(P.seed, 101));
    double u1 = unitFromHash(h);
    double u2 = unitFromHash(mix64(h ^ 1));
    double u3 = unitFromHash(mix64(h ^ 2));
    double u4 = unitFromHash(mix64(h ^ 3));

    Attractor a;
    a.cx = cx;
    a.cy = cy;
    a.pos = {(cx + 0.1 + 0.8 * u1) * C, (cy + 0.1 + 0.8 * u2) * C};

    double ht = T.height(a.pos);
    if (ht < T.roadWater(a.pos) + 5.0) return a;  // in the sea or a river: no attractor

    // Local relief: settlements prefer flat ground.
    double relief = 0;
    const V2 off[4] = {{400, 0}, {-400, 0}, {0, 400}, {0, -400}};
    for (V2 o : off) relief = std::max(relief, std::abs(T.height(a.pos + o) - ht) / 400.0);
    double rugged = smoothstep(0.04, 0.30, relief);

    // Regional "settlement" density: some areas are busier than others.
    double dens = 0.5 + 0.5 * fbm(a.pos.x / 70000.0, a.pos.y / 70000.0, hashCombine(P.seed, 102), 3);

    double keep = P.nodeDensity * (0.5 + dens) * (1.0 - 0.7 * rugged) * (1.0 - 0.5 * smoothstep(600, 1800, ht));
    if (u3 > keep) return a;

    a.valid = true;
    a.importance = (float)std::clamp((0.1 + 0.9 * u4 * u4) * (0.6 + 0.8 * dens) * (1.0 - 0.5 * rugged), 0.02, 1.0);
    return a;
}

// The most important regional attractor of an interstate block.
Attractor Network::bestTown(int64_t bx, int64_t by) {
    const int r = P.interstateRatio;
    Attractor best;
    for (int dy = 0; dy < r; ++dy)
        for (int dx = 0; dx < r; ++dx) {
            const Attractor a = attractor(0, bx * r + dx, by * r + dy);
            if (a.valid && (!best.valid || a.importance > best.importance)) best = a;
        }
    best.valid = best.valid && best.importance >= P.interstateMinImportance;
    return best;
}

// Interstate node: a freeway hub ~2 km from the block's best town, where
// freeways meet in open country instead of in the town. Placed away from
// the town's own roads, and so that no freeway leaving the hub heads back
// through the town (directions to neighbouring hubs' towns stand in for the
// freeways, which don't exist yet).
Attractor Network::computeInterstate(int64_t cx, int64_t cy) {
    const Attractor best = bestTown(cx, cy);
    Attractor out;
    out.cx = cx;
    out.cy = cy;
    out.pos = best.pos;
    out.town = best.pos;
    out.importance = best.importance;
    out.valid = best.valid;
    if (!out.valid) return out;
    std::vector<V2> legs, fws;
    for (const Edge& e : nodeEdges(0, best.cx, best.cy))
        legs.push_back(normalize((dist(e.a, best.pos) < 1e-6 ? e.b : e.a) - best.pos));
    const double Lmax = maxEdgeLength(1);
    const int R = (int)std::ceil(Lmax / cellSize(1));
    for (int dy = -R; dy <= R; ++dy)
        for (int dx = -R; dx <= R; ++dx) {
            if (!dx && !dy) continue;
            const Attractor n = bestTown(cx + dx, cy + dy);
            if (n.valid && dist(n.pos, best.pos) < Lmax) fws.push_back(normalize(n.pos - best.pos));
        }
    auto minAngle = [](V2 d, const std::vector<V2>& set) {
        double m = M_PI;
        for (V2 v : set) m = std::min(m, std::acos(std::clamp(dot(d, v), -1.0, 1.0)));
        return m;
    };
    V2 fwMean{0, 0};
    for (V2 v : fws) fwMean = fwMean + v;
    if (!fws.empty()) fwMean = fwMean * (1.0 / fws.size());
    constexpr double kHubDist = 2000.0;
    double bestScore = -1e9;
    for (int k = 0; k < 24; ++k) {
        const double a = k * M_PI / 12.0;
        const V2 d{std::cos(a), std::sin(a)};
        const V2 h = best.pos + d * kHubDist;
        // Toward the freeway neighbours (so freeways meet the hub before the
        // town, not loop round it), and not right on one of the town's roads.
        double score = fwMean.x * d.x + fwMean.y * d.y;
        score -= 0.6 * std::max(0.0, 1.0 - minAngle(d, legs) / (30.0 * M_PI / 180.0));
        // open, dry, fairly flat ground
        const double z = T.height(h);
        if (z < T.roadWater(h) + 3.0) score -= 2.0;
        double rough = 0;
        for (V2 o : {V2{300, 0}, V2{-300, 0}, V2{0, 300}, V2{0, -300}}) rough = std::max(rough, std::abs(T.height(h + o) - z));
        score -= rough / 60.0;
        if (score > bestScore) { bestScore = score; out.pos = h; }
    }
    return out;
}

std::vector<Edge> Network::computeOwnedEdges(int tier, int64_t cx, int64_t cy) {
    std::vector<Edge> out;
    const Attractor a = attractor(tier, cx, cy);
    if (!a.valid) return out;

    const double C = cellSize(tier);
    const double Lmax = maxEdgeLength(tier);
    const int R = (int)std::ceil(Lmax / C) + 1;

    // Everything within Lmax: both the candidate partners and the possible
    // witnesses (a witness c must satisfy |ac| < |ab| <= Lmax).
    std::vector<Attractor> nb;
    for (int dy = -R; dy <= R; ++dy)
        for (int dx = -R; dx <= R; ++dx) {
            if (dx == 0 && dy == 0) continue;
            const Attractor& b = attractor(tier, cx + dx, cy + dy);
            if (b.valid && dist(a.pos, b.pos) <= Lmax) nb.push_back(b);
        }

    for (const Attractor& b : nb) {
        if (!ownerLess(a, b)) continue;
        const double d = dist(a.pos, b.pos);
        const V2 mid = (a.pos + b.pos) * 0.5;
        bool blocked = false;
        for (const Attractor& c : nb) {
            if (c.cx == b.cx && c.cy == b.cy) continue;
            if (P.graphType[tier] == 0) {
                // Relative neighborhood graph: no point closer to both ends.
                if (std::max(dist(a.pos, c.pos), dist(b.pos, c.pos)) < d) { blocked = true; break; }
            } else {
                // Gabriel graph: no point inside the circle on ab's diameter.
                if (dist2(c.pos, mid) < 0.25 * d * d) { blocked = true; break; }
            }
        }
        if (blocked) continue;

        Edge e;
        e.key = {tier, a.cx, a.cy, b.cx, b.cy};
        e.a = a.pos;
        e.b = b.pos;
        e.importance = (float)std::sqrt(a.importance * b.importance);
        e.impA = a.importance;
        e.impB = b.importance;
        if (tier == 1) {
            e.roadClass = kFreeway;
        } else {
            e.roadClass = e.importance >= P.highwayImportance ? kHighway : kCountry;
            if (e.roadClass == kCountry &&
                unitFromHash(EdgeKeyHash{}(e.key) ^ P.seed) < P.pruneChance)
                continue;
        }
        out.push_back(e);
    }
    return out;
}

bool routesBefore(const Edge& d, const Edge& x) {
    if (d.roadClass != x.roadClass) return d.roadClass > x.roadClass;
    if (d.importance != x.importance) return d.importance > x.importance;
    const size_t hd = EdgeKeyHash{}(d.key), hx = EdgeKeyHash{}(x.key);
    if (hd != hx) return hd < hx;
    auto t = [](const EdgeKey& k) { return std::tuple(k.tier, k.ax, k.ay, k.bx, k.by); };
    return t(d.key) < t(x.key);
}

const std::vector<Edge>& Network::nodeEdges(int tier, int64_t cx, int64_t cy) {
    auto& m = nodeEdges_[tier];
    const uint64_t k = cellKey(cx, cy);
    if (auto it = m.find(k); it != m.end()) return it->second;
    std::vector<Edge> out;
    if (attractor(tier, cx, cy).valid) {
        const int R = (int)std::ceil(maxEdgeLength(tier) / cellSize(tier)) + 1;
        for (int dy = -R; dy <= R; ++dy)
            for (int dx = -R; dx <= R; ++dx)
                for (const Edge& e : ownedEdges(tier, cx + dx, cy + dy))
                    if ((e.key.ax == cx && e.key.ay == cy) || (e.key.bx == cx && e.key.by == cy)) out.push_back(e);
    }
    return m.emplace(k, std::move(out)).first->second;
}

const std::vector<NodeLink>& Network::throughLinks(int tier, int64_t cx, int64_t cy) {
    auto& m = links_[tier];
    const uint64_t k = cellKey(cx, cy);
    if (auto it = m.find(k); it != m.end()) return it->second;
    const std::vector<Edge> es = nodeEdges(tier, cx, cy);  // copy: the cache may grow below
    const V2 node = attractor(tier, cx, cy).pos;
    auto away = [&](const Edge& e) { return normalize((dist(e.a, node) < 1e-6 ? e.b : e.a) - node); };

    // Greedy pairing by deflection (plus a penalty for changing road class).
    struct Cand { double score; size_t i, j; };
    std::vector<Cand> cands;
    for (size_t i = 0; i < es.size(); ++i)
        for (size_t j = i + 1; j < es.size(); ++j) {
            const double defl = M_PI - std::acos(std::clamp(dot(away(es[i]), away(es[j])), -1.0, 1.0));
            const double score = defl + (es[i].roadClass != es[j].roadClass ? 25.0 * M_PI / 180.0 : 0.0);
            // Freeways at a hub may bend further: a freeway carries on
            // through its hub rather than ending there.
            // Where only two roads meet they always carry on into each other
            // (a bend, not a corner), short of doubling back.
            const double maxDefl = (es.size() == 2 ? 150.0 : tier == 1 ? 110.0 : P.throughAngle) * M_PI / 180.0;
            if (defl <= maxDefl) cands.push_back({score, i, j});
        }
    std::sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score < b.score;
        return std::tie(a.i, a.j) < std::tie(b.i, b.j);
    });
    std::vector<uint8_t> used(es.size(), 0);
    std::vector<NodeLink> out;
    for (const Cand& c : cands) {
        if (used[c.i] || used[c.j]) continue;
        used[c.i] = used[c.j] = 1;
        const V2 ui = away(es[c.i]), uj = away(es[c.j]);
        const V2 t = normalize(ui - uj);  // through tangent, pointing into edge i
        out.push_back({es[c.i].key, t});
        out.push_back({es[c.j].key, t * -1.0});
    }
    return m.emplace(k, std::move(out)).first->second;
}

double Network::nodeElevation(V2 p) const {
    // Mean ground over the junction's footprint, kept out of the water.
    double sum = 0;
    int n = 0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx, ++n) sum += T.height(p + V2{dx * 30.0, dy * 30.0});
    return std::max(sum / n, T.roadWater(p) + 2.0);
}

namespace {
V2 rotate(V2 v, double a) { return {v.x * std::cos(a) - v.y * std::sin(a), v.x * std::sin(a) + v.y * std::cos(a)}; }
double cross2(V2 a, V2 b) { return a.x * b.y - a.y * b.x; }
bool outranks(const Edge& a, const Edge& b) {
    if (a.roadClass != b.roadClass) return a.roadClass > b.roadClass;
    return a.importance > b.importance;
}
// Turn d so it makes at least minA with the axis +-t, keeping its side.
V2 squareUp(V2 d, V2 t, double minA) {
    const V2 tt = dot(d, t) >= 0 ? t : t * -1.0;
    const double ang = std::acos(std::clamp(dot(d, tt), -1.0, 1.0));
    if (ang >= minA) return d;
    const double sgn = cross2(tt, d) >= 0 ? 1.0 : -1.0;
    return rotate(tt, sgn * minA);
}
}  // namespace

const NodePlan& Network::nodePlan(int64_t cx, int64_t cy) {
    const uint64_t key = cellKey(cx, cy);
    if (auto it = plans_.find(key); it != plans_.end()) return it->second;
    NodePlan np;
    const Attractor a = attractor(0, cx, cy);
    if (!a.valid) return plans_.emplace(key, np).first->second;
    np.valid = true;
    np.pos = a.pos;
    np.importance = a.importance;
    np.z = nodeElevation(a.pos);
    const double minA = P.minApproachAngle * M_PI / 180.0;
    auto away = [&](const Edge& e) { return normalize((dist(e.a, a.pos) < 1e-6 ? e.b : e.a) - a.pos); };

    // Legs: regional roads, plus freeways that end here. A freeway that
    // continues through the node bridges over the junction instead.
    struct L { IxLeg leg; int pair = -1; };
    auto mkLeg = [&](const Edge& e) {
        IxLeg l;
        l.edge = e;
        l.atStart = dist(e.a, a.pos) < 1e-6;
        l.dir = away(e);
        return l;
    };
    std::vector<L> legs;
    for (const Edge& e : nodeEdges(0, cx, cy)) legs.push_back({mkLeg(e)});
    const std::vector<NodeLink> links0 = throughLinks(0, cx, cy);
    const int r = P.interstateRatio;
    const int64_t fx = (int64_t)std::floor((double)cx / r), fy = (int64_t)std::floor((double)cy / r);
    const Attractor f = attractor(1, fx, fy);
    if (f.valid && dist(f.pos, a.pos) < 1e-6) {
        const std::vector<NodeLink> links1 = throughLinks(1, fx, fy);
        // Through pairs come consecutively; the best-ranked pair gets the
        // lowest deck, any other stacks above it.
        std::vector<std::pair<Edge, Edge>> over;
        for (size_t i = 0; i + 1 < links1.size(); i += 2) {
            Edge ea, eb;
            for (const Edge& e : nodeEdges(1, fx, fy)) {
                if (e.key == links1[i].key) ea = e;
                if (e.key == links1[i + 1].key) eb = e;
            }
            over.push_back({ea, eb});
        }
        std::sort(over.begin(), over.end(), [](auto& x, auto& y) {
            return std::max(x.first.importance, x.second.importance) > std::max(y.first.importance, y.second.importance);
        });
        for (size_t k = 0; k < over.size(); ++k)
            for (const Edge& e : {over[k].first, over[k].second}) {
                np.freewayOver.push_back(e.key);
                np.freewayLevel.push_back((int)k + 1);
            }
        for (const Edge& e : nodeEdges(1, fx, fy)) {
            bool through = false;
            for (const NodeLink& l : links1) through |= l.key == e.key;
            if (!through) legs.push_back({mkLeg(e)});
        }
    }
    // Through pairs among the regional legs.
    for (size_t i = 0; i < legs.size(); ++i)
        for (const NodeLink& l : links0)
            if (l.key == legs[i].leg.edge.key) legs[i].leg.dir = l.dirIntoEdge;
    for (size_t i = 0; i < legs.size(); ++i)
        for (size_t j = 0; j < legs.size(); ++j)
            if (i != j && legs[i].leg.edge.key.tier == 0 && legs[j].leg.edge.key.tier == 0 &&
                dot(legs[i].leg.dir, legs[j].leg.dir) < -0.999) {
                bool li = false, lj = false;
                for (const NodeLink& l : links0) { li |= l.key == legs[i].leg.edge.key; lj |= l.key == legs[j].leg.edge.key; }
                if (li && lj) legs[i].pair = (int)j;
            }
    std::sort(legs.begin(), legs.end(), [](const L& x, const L& y) {
        return std::atan2(x.leg.dir.y, x.leg.dir.x) < std::atan2(y.leg.dir.y, y.leg.dir.x);
    });
    // (pair indices refer to the unsorted order: rebuild them)
    for (L& x : legs) x.pair = -1;
    for (size_t i = 0; i < legs.size(); ++i)
        for (size_t j = 0; j < legs.size(); ++j) {
            if (i == j) continue;
            bool li = false, lj = false;
            for (const NodeLink& l : links0) { li |= l.key == legs[i].leg.edge.key; lj |= l.key == legs[j].leg.edge.key; }
            if (li && lj && dot(legs[i].leg.dir, legs[j].leg.dir) < -0.999) legs[i].pair = (int)j;
        }

    const size_t n = legs.size();
    auto rankLess = [&](size_t i, size_t j) { return outranks(legs[j].leg.edge, legs[i].leg.edge); };
    int topClass = kCountry;
    bool freewayEnds = false;
    for (const L& x : legs) {
        topClass = std::max(topClass, x.leg.edge.roadClass);
        freewayEnds |= x.leg.edge.roadClass == kFreeway;
    }
    // Major road: the best through pair if it's of the top class; otherwise
    // the two highest-ranked legs, with the major road bending through.
    int major = -1, major2 = -1;
    for (size_t i = 0; i < n; ++i)
        if (legs[i].pair >= 0 && legs[i].leg.edge.roadClass == topClass &&
            (major < 0 || outranks(legs[i].leg.edge, legs[major].leg.edge))) major = (int)i;
    if (major >= 0) {
        major2 = legs[major].pair;
    } else if (n >= 2) {
        std::vector<size_t> idx(n);
        for (size_t i = 0; i < n; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](size_t i, size_t j) { return rankLess(j, i); });
        major = (int)idx[0];
        major2 = (int)idx[1];
        // Too sharp a bend for a priority road.
        if (dot(legs[major].leg.dir, legs[major2].leg.dir) > std::cos(60.0 * M_PI / 180.0)) major = major2 = -1;
    }
    const uint64_t h = hashCombine(hashCell(cx, cy, P.seed), 0x1c5);
    const std::vector<V2> dir0 = [&] { std::vector<V2> d; for (const L& x : legs) d.push_back(x.leg.dir); return d; }();

    // Staggered junctions: rather than bring every minor road to one point,
    // keep at most one per side of the major road at the node (the squarest)
    // and move the others out along the major leg they lean toward, each
    // ending in its own T. A 5-way node becomes a crossroads plus T's instead
    // of a roundabout; a plain crossroads can become two offset T's.
    const bool canStagger = major >= 0 && np.freewayOver.empty() && !freewayEnds && n >= 4;
    auto planStagger = [&](bool classic) {
        for (L& x : legs) x.leg.staggered = false;
        const V2 t = normalize(legs[major].leg.dir - legs[major2].leg.dir);
        struct C { size_t i; int side; double lean; };
        std::vector<C> minors;
        for (size_t i = 0; i < n; ++i)
            if ((int)i != major && (int)i != major2) {
                if (legs[i].leg.edge.key.tier != 0) return false;
                minors.push_back({i, cross2(t, legs[i].leg.dir) >= 0 ? 1 : -1, dot(legs[i].leg.dir, t)});
            }
        std::vector<bool> keep(n, false);
        int perSide[2] = {-1, -1};
        for (const C& c : minors) {
            int& b = perSide[c.side > 0];
            if (b < 0 || std::abs(c.lean) < std::abs(minors[b].lean)) b = (int)(&c - minors.data());
        }
        for (int b : perSide) if (b >= 0) keep[minors[b].i] = true;
        if (classic) {  // one of the two minor legs (the one leaning more) moves out
            if (perSide[0] < 0 || perSide[1] < 0) return false;
            const C& a = minors[perSide[0]], &b = minors[perSide[1]];
            keep[(std::abs(a.lean) > std::abs(b.lean) ? a : b).i] = false;
        }
        std::vector<std::pair<double, size_t>> onHost[2];
        for (const C& c : minors) {
            if (keep[c.i]) continue;
            const int hi = c.lean >= 0 ? major : major2;
            if (!routesBefore(legs[hi].leg.edge, legs[c.i].leg.edge)) return false;  // the host must be routed first
            onHost[c.lean >= 0].push_back({std::abs(c.lean), c.i});
        }
        if (onHost[0].empty() && onHost[1].empty()) return false;
        for (int s = 0; s < 2; ++s) {
            std::sort(onHost[s].begin(), onHost[s].end());
            double off = P.staggerOffset[0] + 60.0 * unitFromHash(hashCombine(h, 0x57a + s));
            for (auto& [lean, i] : onHost[s]) {
                IxLeg& l = legs[i].leg;
                l.staggered = true;
                l.host = legs[s ? major : major2].leg.edge.key;
                l.offset = (float)off;
                off += P.staggerOffset[1];
            }
        }
        return true;
    };
    auto atNode = [&] { size_t m = 0; for (const L& x : legs) m += !x.leg.staggered; return m; };

    if (n <= 1) np.family = kIxNone;
    else if (!np.freewayOver.empty()) np.family = kIxRoundabout;  // the town's interchange
    else if (n == 2) np.family = kIxJoint;
    else if (n >= 5 || freewayEnds || major < 0) np.family = kIxRoundabout;
    else if (n == 3) {
        np.family = kIxTee;
        // Signals: a highway meeting a highway half the time, a busy country road meeting one a third of it.
        int hw = 0;
        float countryImp = 1;
        for (const L& x : legs) {
            if (x.leg.edge.roadClass == kHighway) ++hw;
            else countryImp = std::min(countryImp, x.leg.edge.importance);
        }
        const double roll = unitFromHash(hashCombine(h, 0x5197));
        if ((hw == 3 && roll < P.teeSignalChance) || (hw == 2 && countryImp >= P.countryTeeImportance && roll < P.countryTeeSignalChance))
            np.control = kCtlSignals;
    }
    else {
        np.family = kIxCross;
        float minorImp = 0;
        int minorClass = kCountry;
        for (size_t i = 0; i < n; ++i)
            if ((int)i != major && (int)i != major2) {
                minorImp = std::max(minorImp, legs[i].leg.edge.importance);
                minorClass = std::max(minorClass, legs[i].leg.edge.roadClass);
            }
        const Edge& M = legs[major].leg.edge;
        if (std::min(M.importance, minorImp) >= P.signalImportance) np.control = kCtlSignals;
        else if (M.roadClass == minorClass && unitFromHash(h) < P.roundaboutChance) np.family = kIxRoundabout;
        else if (canStagger && n == 4 && unitFromHash(hashCombine(h, 0x57)) < P.staggerChance && planStagger(true)) np.family = kIxTee;
    }
    // Too many roads for one junction: stagger them rather than build a ring.
    if (np.family == kIxRoundabout && n >= 5 && canStagger && planStagger(false))
        np.family = atNode() >= 4 ? kIxCross : kIxTee;

    auto squareLegs = [&] {  // square the minor legs onto the major axis; false if two collide
        if (np.control == kCtlNone || np.control == kCtlYield) np.control = kCtlStop;
        const V2 t = normalize(legs[major].leg.dir - legs[major2].leg.dir);  // major axis
        std::vector<uint8_t> done(n, 0);
        for (size_t i = 0; i < n; ++i) {
            IxLeg& L0 = legs[i].leg;
            L0.dir = dir0[i];
            L0.locked = !L0.staggered;
            L0.major = false;
        }
        for (size_t i = 0; i < n; ++i) {
            IxLeg& L0 = legs[i].leg;
            if (L0.staggered) continue;
            if ((int)i == major || (int)i == major2) { L0.major = true; continue; }
            if (done[i]) continue;
            if (legs[i].pair >= 0 && legs[i].pair != major && legs[i].pair != major2 && !legs[legs[i].pair].leg.staggered) {
                // minor through pair: square up the shared axis
                const V2 m = squareUp(L0.dir, t, minA);
                L0.dir = m;
                legs[legs[i].pair].leg.dir = m * -1.0;
                done[legs[i].pair] = 1;
            } else {
                L0.dir = squareUp(L0.dir, t, minA);
            }
        }
        // Two legs squared onto nearly the same heading would collide.
        for (size_t i = 0; i < n; ++i)
            for (size_t j = i + 1; j < n; ++j)
                if (!legs[i].leg.staggered && !legs[j].leg.staggered &&
                    dot(legs[i].leg.dir, legs[j].leg.dir) > std::cos(35.0 * M_PI / 180.0)) return false;
        return true;
    };
    if (np.family == kIxTee || np.family == kIxCross) {
        bool ok = squareLegs();
        // Colliding approaches: move one out along the major road instead.
        if (!ok && canStagger && atNode() == n && planStagger(false)) {
            np.family = atNode() >= 4 ? kIxCross : kIxTee;
            ok = squareLegs();
        }
        if (!ok) np.family = kIxRoundabout;
    }
    if (np.family == kIxRoundabout) {
        np.control = kCtlYield;
        for (L& x : legs) {
            x.leg.staggered = false;
            x.leg.locked = true;
            x.leg.major = false;
            x.leg.dir = away(x.leg.edge);  // approach radially
        }
        int top = kCountry;
        bool busy = false;
        for (const L& x : legs) {
            top = std::max(top, x.leg.edge.roadClass);
            busy |= x.leg.edge.importance >= 0.55f;
        }
        np.ringWidth = busy || top == kFreeway ? 9.5f : 6.5f;
        np.ringRadius = top == kFreeway ? 30.0f : top == kHighway ? 23.0f : 16.0f;
        if (!np.freewayOver.empty()) {  // roundabout interchange: the ring straddles the freeway
            np.ringRadius = 58.0f;
            np.ringWidth = 9.5f;
        }
    }
    if (np.family == kIxJoint)
        for (L& x : legs) x.leg.locked = x.pair >= 0;

    // Left-turn lanes: a highway major leg where a minor road leaves to the
    // left of the traffic arriving on it.
    if (np.family == kIxTee || np.family == kIxCross)
        for (L& x : legs) {
            if (!x.leg.major || x.leg.edge.roadClass < kHighway) continue;
            const V2 travel = x.leg.dir * -1.0;
            for (const L& y : legs)
                if (!y.leg.major && !y.leg.staggered && cross2(travel, y.leg.dir) > 0.2) x.leg.leftBay = true;
        }
    for (L& x : legs) np.legs.push_back(x.leg);
    return plans_.emplace(key, std::move(np)).first->second;
}

const NodePlan& Network::hubPlan(int64_t fx, int64_t fy) {
    const uint64_t key = cellKey(fx, fy);
    if (auto it = hubPlans_.find(key); it != hubPlans_.end()) return it->second;
    NodePlan np;
    const Attractor f = attractor(1, fx, fy);
    if (!f.valid) return hubPlans_.emplace(key, np).first->second;
    np.valid = true;
    np.pos = f.pos;
    np.importance = f.importance;
    np.z = nodeElevation(f.pos);
    np.family = kIxNone;
    const std::vector<NodeLink>& links = throughLinks(1, fx, fy);
    std::vector<std::pair<Edge, Edge>> over;
    for (size_t i = 0; i + 1 < links.size(); i += 2) {
        Edge ea, eb;
        for (const Edge& e : nodeEdges(1, fx, fy)) {
            if (e.key == links[i].key) ea = e;
            if (e.key == links[i + 1].key) eb = e;
        }
        over.push_back({ea, eb});
    }
    std::sort(over.begin(), over.end(), [](auto& x, auto& y) {
        return std::max(x.first.importance, x.second.importance) > std::max(y.first.importance, y.second.importance);
    });
    for (size_t k = 0; k < over.size(); ++k)
        for (const Edge& e : {over[k].first, over[k].second}) {
            np.freewayOver.push_back(e.key);
            np.freewayLevel.push_back((int)k);  // the main pair at grade, others on decks
        }
    for (const Edge& e : nodeEdges(1, fx, fy)) {
        bool through = false;
        for (const NodeLink& l : links) through |= l.key == e.key;
        if (!through) {
            IxLeg l;
            l.edge = e;
            l.atStart = dist(e.a, f.pos) < 1e-6;
            l.dir = normalize((l.atStart ? e.b : e.a) - f.pos);
            np.legs.push_back(l);
        }
    }
    return hubPlans_.emplace(key, std::move(np)).first->second;
}

const NodePlan* Network::planAt(const Edge& e, bool atStart) {
    const V2 p = atStart ? e.a : e.b;
    if (e.key.tier == 1) {
        const NodePlan& hp = atStart ? hubPlan(e.key.ax, e.key.ay) : hubPlan(e.key.bx, e.key.by);
        return hp.valid && dist(hp.pos, p) < 1e-6 ? &hp : nullptr;
    }
    const int64_t cx = (int64_t)std::floor(p.x / P.cellSize), cy = (int64_t)std::floor(p.y / P.cellSize);
    const NodePlan& np = nodePlan(cx, cy);
    if (!np.valid || dist(np.pos, p) > 1e-6) return nullptr;
    return &np;
}

bool Network::startTangent(const Edge& e, V2& dirOut) {
    if (const NodePlan* np = planAt(e, true))
        for (const IxLeg& l : np->legs)
            if (l.edge.key == e.key && l.atStart) { if (l.locked) dirOut = l.dir; return l.locked; }
    for (const NodeLink& l : throughLinks(e.key.tier, e.key.ax, e.key.ay))
        if (l.key == e.key) { dirOut = l.dirIntoEdge; return true; }
    return false;
}

bool Network::jointPartner(const Edge& e, bool atStart, Edge& other, bool& otherAtStart) {
    const NodePlan* np = planAt(e, atStart);
    if (!np) return false;
    if (e.key.tier == 1) {  // a freeway hub: through pairs carry straight on
        for (size_t k = 0; k + 1 < np->freewayOver.size(); k += 2)
            for (int i = 0; i < 2; ++i)
                if (np->freewayOver[k + i] == e.key)
                    for (const Edge& o : nodeEdges(1, atStart ? e.key.ax : e.key.bx, atStart ? e.key.ay : e.key.by))
                        if (o.key == np->freewayOver[k + 1 - i]) {
                            other = o;
                            otherAtStart = dist(o.a, np->pos) < 1e-6;
                            return true;
                        }
        return false;
    }
    if (np->family != kIxJoint || np->legs.size() != 2) return false;
    for (const IxLeg& l : np->legs) {
        if (l.edge.key == e.key && l.atStart == atStart) continue;
        if (l.staggered) return false;
        other = l.edge;
        otherAtStart = l.atStart;
        return true;
    }
    return false;
}

bool Network::endTangent(const Edge& e, V2& dirOut) {
    if (const NodePlan* np = planAt(e, false))
        for (const IxLeg& l : np->legs)
            if (l.edge.key == e.key && !l.atStart) { if (l.locked) dirOut = l.dir * -1.0; return l.locked; }
    for (const NodeLink& l : throughLinks(e.key.tier, e.key.bx, e.key.by))
        if (l.key == e.key) { dirOut = l.dirIntoEdge * -1.0; return true; }
    return false;
}

double Network::corridorRadius(const Edge& e) const {
    // The route stays inside the search ellipse, which lies inside a capsule
    // around the chord with radius = the ellipse's semi-minor axis.
    const RouteStyle& S = P.style[e.roadClass];
    const double L = dist(e.a, e.b);
    const double lead = std::clamp(S.preferredRadius * 0.25, 150.0, 600.0);
    const double focal = std::max(L * S.ellipse, L + 2 * lead + 4 * P.gridStep);
    return std::sqrt(std::max(0.0, 0.25 * focal * focal - 0.25 * L * L)) + 600.0;  // + alignment slack
}

namespace {
double segSegDist(V2 a, V2 b, V2 c, V2 d) {
    double t, u;
    if (segIntersect(a, b, c, d, t, u)) return 0;
    return std::min({distToSegment(a, c, d), distToSegment(b, c, d), distToSegment(c, a, b), distToSegment(d, a, b)});
}
}  // namespace

std::vector<Edge> Network::edgesReaching(const Box& box, double margin) {
    std::vector<Edge> out;
    const V2 c[4] = {box.lo, {box.hi.x, box.lo.y}, box.hi, {box.lo.x, box.hi.y}};
    for (int tier = 0; tier < 2; ++tier) {
        Edge widest;
        widest.roadClass = tier == 1 ? kFreeway : kHighway;
        widest.a = {0, 0};
        widest.b = {maxEdgeLength(tier), 0};
        const double C = cellSize(tier), pad = margin + maxEdgeLength(tier) + corridorRadius(widest);
        const Box q = box.expanded(pad);
        for (int64_t cy = (int64_t)std::floor(q.lo.y / C); cy <= (int64_t)std::floor(q.hi.y / C); ++cy)
            for (int64_t cx = (int64_t)std::floor(q.lo.x / C); cx <= (int64_t)std::floor(q.hi.x / C); ++cx)
                for (const Edge& e : ownedEdges(tier, cx, cy)) {
                    // Chord-to-box distance (0 if the chord touches the box).
                    double d = 1e300;
                    if (box.contains(e.a) || box.contains(e.b)) d = 0;
                    for (int k = 0; k < 4 && d > 0; ++k) d = std::min(d, segSegDist(e.a, e.b, c[k], c[(k + 1) % 4]));
                    if (d <= corridorRadius(e) + margin) out.push_back(e);
                }
    }
    return out;
}

const std::vector<Edge>& Network::dependencies(const Edge& x) {
    if (auto it = deps_.find(x.key); it != deps_.end()) return it->second;
    std::vector<Edge> out;
    auto has = [&](const EdgeKey& k) {
        for (const Edge& d : out) if (d.key == k) return true;
        return false;
    };
    const double rx = corridorRadius(x);

    // Higher-class roads whose corridors overlap ours.
    for (int tier = 0; tier < 2; ++tier) {
        bool tierHasHigher = tier == 1 ? x.roadClass < kFreeway : x.roadClass < kHighway;
        if (!tierHasHigher) continue;
        // Pad by the widest corridor any edge of this tier can have.
        Edge widest;
        widest.roadClass = tier == 1 ? kFreeway : kHighway;
        widest.a = {0, 0};
        widest.b = {maxEdgeLength(tier), 0};
        const double C = cellSize(tier), pad = rx + maxEdgeLength(tier) + corridorRadius(widest);
        Box b;
        b.add(x.a);
        b.add(x.b);
        b = b.expanded(pad);
        for (int64_t cy = (int64_t)std::floor(b.lo.y / C); cy <= (int64_t)std::floor(b.hi.y / C); ++cy)
            for (int64_t cx = (int64_t)std::floor(b.lo.x / C); cx <= (int64_t)std::floor(b.hi.x / C); ++cx)
                for (const Edge& d : ownedEdges(tier, cx, cy)) {
                    if (d.roadClass <= x.roadClass) continue;
                    if (segSegDist(x.a, x.b, d.a, d.b) < rx + corridorRadius(d)) out.push_back(d);
                }
    }

    // Same-class roads leaving one of our nodes in a similar direction; in
    // the mountains whatever their direction: valleys push two that leave a
    // town far apart into one (seen 61-152 degrees apart), and then the
    // later one should see the earlier, to branch off and ride it rather
    // than run along it. (Not everywhere: each dependency pulls in its own,
    // and in open country roads don't get funnelled together.) Freeways:
    // every other freeway at the hub, whatever its direction.
    const int64_t nodes[2][2] = {{x.key.ax, x.key.ay}, {x.key.bx, x.key.by}};
    for (int k = 0; k < 2; ++k) {
        const V2 node = k == 0 ? x.a : x.b;
        const double maxAng = x.roadClass == kFreeway || T.mountain(node.x, node.y) > 0.3 ? M_PI : P.corridorAngle * M_PI / 180.0;
        const V2 ux = normalize((k == 0 ? x.b : x.a) - node);
        const std::vector<Edge> es = nodeEdges(x.key.tier, nodes[k][0], nodes[k][1]);
        for (const Edge& d : es) {
            if (d.key == x.key || d.roadClass != x.roadClass || !routesBefore(d, x) || has(d.key)) continue;
            const V2 ud = normalize((dist(d.a, node) < 1e-6 ? d.b : d.a) - node);
            if (std::acos(std::clamp(dot(ux, ud), -1.0, 1.0)) < maxAng) out.push_back(d);
        }
    }
    // A staggered leg ends on its host (a major leg at the same node).
    for (int k = 0; k < 2; ++k)
        if (const NodePlan* np = planAt(x, k == 0))
            for (const IxLeg& l : np->legs)
                if (l.staggered && l.edge.key == x.key && l.atStart == (k == 0))
                    for (const IxLeg& hl : np->legs)
                        if (hl.edge.key == l.host && !has(hl.edge.key)) out.push_back(hl.edge);
    // Same-class roads running alongside ours: nearly parallel, close, and
    // overlapping along their length. This is sparse in a proximity graph, so
    // dependency chains stay short.
    {
        const int tier = x.key.tier;
        const double C = cellSize(tier), Lx = dist(x.a, x.b);
        const V2 ux = normalize(x.b - x.a);
        const double cosMax = std::cos(P.parallelAngle * M_PI / 180.0);
        Box b;
        b.add(x.a);
        b.add(x.b);
        b = b.expanded(P.parallelDistance + maxEdgeLength(tier));
        for (int64_t cy = (int64_t)std::floor(b.lo.y / C); cy <= (int64_t)std::floor(b.hi.y / C); ++cy)
            for (int64_t cx = (int64_t)std::floor(b.lo.x / C); cx <= (int64_t)std::floor(b.hi.x / C); ++cx)
                for (const Edge& d : ownedEdges(tier, cx, cy)) {
                    if (d.key == x.key || d.roadClass != x.roadClass || !routesBefore(d, x) || has(d.key)) continue;
                    if (std::abs(dot(ux, normalize(d.b - d.a))) < cosMax) continue;
                    if (segSegDist(x.a, x.b, d.a, d.b) > P.parallelDistance) continue;
                    // overlap of d's projection onto x's chord
                    double t0 = dot(d.a - x.a, ux), t1 = dot(d.b - x.a, ux);
                    if (t0 > t1) std::swap(t0, t1);
                    const double overlap = std::min(t1, Lx) - std::max(t0, 0.0);
                    if (overlap < 0.3 * std::min(Lx, dist(d.a, d.b))) continue;
                    out.push_back(d);
                }
    }
    return deps_.emplace(x.key, std::move(out)).first->second;
}

}  // namespace rg
