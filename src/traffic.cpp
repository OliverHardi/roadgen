#include "traffic.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "noise.hpp"

namespace rg {

namespace {

constexpr double kLook = 200.0;  // how far ahead a car looks (m)

// The point and heading at d along a lane.
void at(const LanePath& L, double d, double& x, double& y, double& z, double& yaw, double& pitch) {
    const size_t n = L.pts.size();
    d = std::clamp(d, 0.0, (double)L.s.back());
    size_t k = (size_t)(std::upper_bound(L.s.begin(), L.s.end(), (float)d) - L.s.begin());
    k = std::clamp<size_t>(k, 1, n - 1);
    const LP3 &a = L.pts[k - 1], &b = L.pts[k];
    const double seg = std::max(1e-6f, L.s[k] - L.s[k - 1]), t = std::clamp((d - L.s[k - 1]) / seg, 0.0, 1.0);
    x = a.x + (b.x - a.x) * t, y = a.y + (b.y - a.y) * t, z = a.z + (b.z - a.z) * t;
    // (Heading over a few metres round it: smooth through the samples.)
    const double d0 = std::max(0.0, d - 2.0), d1 = std::min((double)L.s.back(), d + 2.0);
    auto P = [&](double q, double& qx, double& qy, double& qz) {
        size_t j = (size_t)(std::upper_bound(L.s.begin(), L.s.end(), (float)q) - L.s.begin());
        j = std::clamp<size_t>(j, 1, n - 1);
        const LP3 &u = L.pts[j - 1], &w = L.pts[j];
        const double f = std::clamp((q - L.s[j - 1]) / std::max(1e-6f, L.s[j] - L.s[j - 1]), 0.0, 1.0);
        qx = u.x + (w.x - u.x) * f, qy = u.y + (w.y - u.y) * f, qz = u.z + (w.z - u.z) * f;
    };
    double ax, ay, az, bx, by, bz;
    P(d0, ax, ay, az), P(d1, bx, by, bz);
    yaw = std::atan2(by - ay, bx - ax);
    pitch = std::atan2(bz - az, std::max(1e-3, std::hypot(bx - ax, by - ay)));
}

// at(), but on past the lane's ends along its end headings.
void atOn(const LanePath& L, double d, double& x, double& y, double& z, double& yaw, double& pitch) {
    const double len = L.s.back(), e = d > len ? d - len : d < 0 ? d : 0.0;
    at(L, d - e, x, y, z, yaw, pitch);
    x += std::cos(yaw) * e, y += std::sin(yaw) * e;
}

// IDM's acceleration at speed v toward v0, a gap `gap` behind something going `vl`.
double idm(const Traffic& t, double v, double v0, double gap, double vl) {
    const double free = 1.0 - std::pow(v / std::max(v0, 0.5), 4.0);
    if (gap >= 1e9) return t.accel * free;
    const double ss = t.s0 + std::max(0.0, v * t.T + v * (v - vl) / (2.0 * std::sqrt(t.accel * t.brake)));
    return t.accel * (free - (ss / std::max(gap, 0.1)) * (ss / std::max(gap, 0.1)));
}

}  // namespace

// Each obstacle on the lanes it overlaps: within 1.1 m of a lane's middle
// (a car there, 0.9 m half wide, would touch it), and its height.
void Traffic::placeObstacles(const LaneGraph& g) {
    for (int l : obsLanes_) obsOn_[l].clear();
    obsLanes_.clear();
    for (const TrafficObstacle& o : obstacles) {
        const double R = 0.5 * std::hypot(o.len, o.width) + 3.0;
        for (size_t li = 0; li < g.lanes.size(); ++li) {
            const Box& b = box_[li];
            if (o.x < b.lo.x - R || o.x > b.hi.x + R || o.y < b.lo.y - R || o.y > b.hi.y + R) continue;
            const LanePath& L = g.lanes[li];
            double best = 1e18, bs = 0, bz = 0, byaw = 0;
            for (size_t k = 1; k < L.pts.size(); ++k) {
                const LP3 &a = L.pts[k - 1], &c = L.pts[k];
                const double dx = c.x - a.x, dy = c.y - a.y, l2 = dx * dx + dy * dy;
                const double t = l2 > 0 ? std::clamp(((o.x - a.x) * dx + (o.y - a.y) * dy) / l2, 0.0, 1.0) : 0.0;
                const double qx = a.x + dx * t - o.x, qy = a.y + dy * t - o.y, d2 = qx * qx + qy * qy;
                if (d2 < best) best = d2, bs = L.s[k - 1] + t * (L.s[k] - L.s[k - 1]), bz = a.z + (c.z - a.z) * t, byaw = std::atan2(dy, dx);
            }
            if (std::abs(bz - o.z) > 3.0) continue;  // (a lane over or under it)
            const double dyaw = o.yaw - byaw, ca = std::abs(std::cos(dyaw)), sa = std::abs(std::sin(dyaw));
            const double across = 0.5 * (o.len * sa + o.width * ca), along = 0.5 * (o.len * ca + o.width * sa);
            if (std::sqrt(best) - across > 1.1) continue;
            if (bs + along < 0 || bs - along > L.length()) continue;
            if (obsOn_[li].empty()) obsLanes_.push_back((int)li);
            obsOn_[li].push_back({bs, along, std::max(0.0, o.v * std::cos(dyaw))});
        }
    }
}

bool Traffic::obstacleNear(int lane, double s0, double s1) const {
    for (const ObsOn& o : obsOn_[lane])
        if (o.s + o.half >= s0 && o.s - o.half <= s1) return true;
    return false;
}

void Traffic::bump(uint32_t id, double pause) {
    for (TrafficCar& c : cars_)
        if (c.id == id) c.pause = std::min(std::max(c.pause, pause), 8.0);
}

void Traffic::remove(uint32_t id) {
    cars_.erase(std::remove_if(cars_.begin(), cars_.end(), [&](const TrafficCar& c) { return c.id == id; }), cars_.end());
}

uint64_t Traffic::laneKey(const LanePath& L) {
    if (L.pts.empty()) return 0;
    auto q = [](double v) { return (uint64_t)(int64_t)std::llround(v * 2.0); };
    uint64_t h = hashCombine(L.type, q(L.pts.front().x));
    h = hashCombine(h, q(L.pts.front().y));
    h = hashCombine(h, q(L.pts.back().x));
    return hashCombine(h, q(L.pts.back().y));
}

void Traffic::prepare(const LaneGraph& g) {
    if (prepared_ == &g && preparedLanes_ == g.lanes.size()) return;
    prepared_ = &g, preparedLanes_ = g.lanes.size();
    v0_.assign(g.lanes.size(), 13.9f);
    box_.assign(g.lanes.size(), Box{});
    for (size_t i = 0; i < g.lanes.size(); ++i) {
        const LanePath& L = g.lanes[i];
        for (const LP3& p : L.pts) box_[i].add({p.x, p.y});
        v0_[i] = L.drive;
    }
    onLane_.assign(g.lanes.size(), {});
    ghosts_.assign(g.lanes.size(), {});
    obsOn_.assign(g.lanes.size(), {}), obsLanes_.clear();
    nearAt_ = {1e30, 1e30};
    predIn_.assign(g.lanes.size(), {});
    ruled_.assign(g.lanes.size(), 0);
    for (size_t i = 0; i < g.lanes.size(); ++i) {
        const LanePath& L = g.lanes[i];
        for (size_t k = 0; k < L.out.size(); ++k)
            if (L.out[k].to >= 0) predIn_[L.out[k].to].push_back({(int)i, (int)k});
        if (L.ix >= 0 && L.wait != kWaitNone) ruled_[i] = 1;
        for (const LanePath::Conflict& q : L.conflicts)
            if (q.rule != kGo) ruled_[i] = 1;
    }
}

// The other path's rule at the same conflict point.
static uint8_t conflictRuleOf(const LaneGraph& g, const LanePath::Conflict& q) {
    for (const LanePath::Conflict& r : g.lanes[q.other].conflicts)
        if (std::abs(r.at - q.otherAt) < 0.01f && std::abs(r.otherAt - q.at) < 0.01f) return r.rule;
    return kYield;
}

SignalAspect Traffic::aspect(const LanePath& P, double now) const {
    return signalState(signals, P.group, now + P.sigOffset / 256.0 * std::max(1.0, signals.cycle()));
}

double Traffic::timeTo(const TrafficCar& c, double d) const {
    if (d <= 0) return 0;
    const double v = c.v, v0 = std::max(1.0, (double)v0_[c.lane]);
    if (v >= v0) return d / v;
    const double t1 = (v0 - v) / accel, d1 = 0.5 * (v + v0) * t1;
    if (d <= d1) return (-v + std::sqrt(v * v + 2.0 * accel * d)) / accel;
    return t1 + (d - d1) / v0;
}

bool Traffic::clearOf(const LaneGraph& g, const TrafficCar& c, int Q, double at, double t0, double t1, bool firstCome, double now) const {
    const LanePath& L = g.lanes[Q];
    // (Impatience: after 10 s waiting the margins shrink, gone by 30 s.)
    const double keen = std::clamp(1.0 - (c.stuck - 10.0) / 20.0, 0.0, 1.0);
    auto check = [&](const TrafficCar& o, double s) {  // (s: its middle along Q)
        if (o.id == c.id) return true;
        const double front = s + 0.5 * o.len, back = s - 0.5 * o.len;
        if (back > at + 2.0) return true;     // past it
        if (front >= at - 2.0) return false;  // in it
        if (o.v < 0.3) return true;           // stopped short of it
        const double tf = (at - 2.0 - front) / o.v, tb = (at + 2.0 - back) / o.v;
        return !(tf < t1 + 1.0 * keen && tb > t0 - 0.5 * keen);
    };
    for (int j : onLane_[Q])
        if (!check(cars_[j], cars_[j].s)) return false;
    // Cars coming onto Q: up the lanes into it (3 deep, to 200 m before
    // it), each whose route takes it there. s on Q = s on its lane + off.
    const bool mustStop = L.wait == kWaitStop || (L.wait == kWaitSignal && aspect(L, now) == kSigRed);
    struct Up { int lane; double off; int depth; int links[3]; };
    Up stack[16];
    int top = 0;
    for (const auto& [p, k] : predIn_[Q])
        if (top < 16) {
            const LaneLink& lk = g.lanes[p].out[k];
            stack[top++] = {p, lk.toAt - lk.at, 1, {k, -1, -1}};
        }
    while (top > 0) {
        const Up u = stack[--top];
        for (int j : onLane_[u.lane]) {
            const TrafficCar& o = cars_[j];
            if (o.id == c.id || (int)o.route.size() < u.depth) continue;
            bool on = true;  // (its route: links[depth-1] first ... links[0] last)
            on &= o.route[0].lane == u.lane;
            for (int d = 0; d < u.depth; ++d) on &= o.route[d].link == u.links[u.depth - 1 - d];
            if (!on) continue;
            if (u.depth == 1) {
                if (firstCome && o.waitLane == Q && o.arrived >= 0 && (o.arrived < c.arrived || (o.arrived == c.arrived && o.id < c.id))) return false;
                if (mustStop && !o.committedTo(Q)) continue;  // (it'll stop first)
            }
            if (!check(o, o.s + u.off)) return false;
        }
        if (u.depth < 3 && u.off > -200.0)
            for (const auto& [p, k] : predIn_[u.lane])
                if (top < 16) {
                    const LaneLink& lk = g.lanes[p].out[k];
                    Up w{p, u.off + lk.toAt - lk.at, u.depth + 1, {u.links[0], u.links[1], u.links[2]}};
                    w.links[u.depth] = k;
                    stack[top++] = w;
                }
    }
    return true;
}

bool Traffic::mayEnter(const LaneGraph& g, TrafficCar& c, int P, double d, double at, double now) const {
    const LanePath& L = g.lanes[P];
    const double gap = d - 0.5 * c.len;  // (its nose to the line)
    if (L.ix < 0) {  // a merge: a gap on the lane where it joins
        const double t0 = timeTo(c, d - 0.5 * c.len - 2.0), t1 = timeTo(c, d + 0.5 * c.len + 2.0);
        return clearOf(g, c, P, at, t0, t1, false, now);
    }
    if (L.wait == kWaitSignal) {
        const SignalAspect as = aspect(L, now);
        if (as == kSigRed) return false;
        if (as == kSigAmber && gap > c.v * c.v / (2.0 * 4.0) + 1.0) return false;  // (it can stop)
    }
    if (L.wait == kWaitStop) {
        if (c.waitLane != P) {
            if (c.v < 0.5 && gap < 3.0) c.waitLane = P, c.arrived = now;
            return false;
        }
        if (now - c.arrived < 1.0) return false;
    }
    for (const LanePath::Conflict& q : L.conflicts) {
        if (q.rule == kGo) continue;
        const double dc = d + q.at;  // (its middle to the point)
        const double t0 = timeTo(c, dc - 0.5 * c.len - 2.0), t1 = timeTo(c, dc + 0.5 * c.len + 2.0);
        if (!clearOf(g, c, q.other, q.otherAt, t0, t1, q.rule == kFirstCome, now)) return false;
    }
    return true;
}

void Traffic::remap(const LaneGraph& g) {
    std::unordered_map<uint64_t, int> byKey;
    for (size_t i = 0; i < g.lanes.size(); ++i) byKey[laneKey(g.lanes[i])] = (int)i;
    std::vector<TrafficCar> kept;
    for (TrafficCar& c : cars_) {
        auto it = byKey.find(c.laneKey);
        if (it == byKey.end()) {
            ++st_.despawned;
            continue;
        }
        c.lane = it->second;
        // Where it is on the lane now: its pose's nearest point (within 60 m of where it was).
        const LanePath& L = g.lanes[c.lane];
        double bestD = 1e30, bestS = std::min(c.s, L.length());
        if (c.posed && c.lcT >= 1.0)
            for (size_t k = 1; k < L.pts.size(); ++k) {
                if (L.s[k] < c.s - 60.0 || L.s[k - 1] > c.s + 60.0) continue;
                const V2 a{L.pts[k - 1].x, L.pts[k - 1].y}, ab = V2{L.pts[k].x, L.pts[k].y} - a;
                const double len2 = dot(ab, ab), t = len2 > 0 ? std::clamp(dot(V2{c.x, c.y} - a, ab) / len2, 0.0, 1.0) : 0.0;
                const double d = dist(V2{c.x, c.y}, a + ab * t);
                if (d < bestD) bestD = d, bestS = L.s[k - 1] + t * (L.s[k] - L.s[k - 1]);
            }
        c.s = bestS;
        c.route.clear();
        c.committed.clear(), c.waitLane = -1, c.arrived = -1, c.yieldTo = -1;
        if (c.lcFrom >= 0) {  // (a change under way: on if the lane it's leaving is still there)
            auto f = byKey.find(c.lcFromKey);
            if (f == byKey.end()) c.lcFrom = -1, c.lcT = 1;
            else c.lcFrom = f->second;
        }
        kept.push_back(std::move(c));
    }
    cars_ = std::move(kept);
    prepared_ = nullptr;
    nearAt_ = {1e30, 1e30};
}

// Which way a link goes: the road (and side) it leads onto, through a
// junction path to the road past it.
static uint64_t dirKey(const LaneGraph& g, int to) {
    const LanePath& D = g.lanes[to];
    const LanePath& E = D.ix >= 0 && !D.out.empty() && D.out[0].to >= 0 ? g.lanes[D.out[0].to] : D;
    return (uint64_t)EdgeKeyHash{}(E.road) * 4 + (uint64_t)E.side * 2 + (D.ix >= 0 ? 1 : 0);
}

int Traffic::besideToward(const LaneGraph& g, int from, int to, double s) const {
    const LanePath& L = g.lanes[from];
    for (size_t i = 0; i < L.beside.size(); ++i)
        if (L.beside[i].lane == to && L.beside[i].to > s) return (int)i;
    for (size_t i = 0; i < L.beside.size(); ++i) {
        if (L.beside[i].to <= s) continue;
        for (const LanePath::Beside& b2 : g.lanes[L.beside[i].lane].beside)
            if (b2.lane == to && b2.lane != from) return (int)i;
    }
    return -1;
}

// Straight on (a Next link) twice as often as each other way; a lane
// ending into the one beside it: a change into that one before its end
// instead; and the turns and exits only lanes beside it have (one or two
// over), where there's room to get over first (30 m, 70 two over).
RouteStep Traffic::nextStep(const LaneGraph& g, int lane, double from, int depth) {
    const LanePath& L = g.lanes[lane];
    struct Cand { int lane, link; double w; };
    std::vector<Cand> cs;
    std::vector<uint64_t> keys;
    bool allMerge = true;
    int mergeTo = -1;
    for (size_t i = 0; i < L.out.size(); ++i) {
        const LaneLink& k = L.out[i];
        if (k.at < from - 0.5 || k.to < 0) continue;
        cs.push_back({lane, (int)i, k.type == kLinkNext ? 2.0 : 1.0});
        keys.push_back(dirKey(g, k.to));
        if (k.type != kLinkMerge) allMerge = false;
        else mergeTo = k.to;
    }
    if (cs.empty()) allMerge = false;
    if (depth == 0 && L.type == kLaneRoad) {
        if (allMerge)
            for (const LanePath::Beside& b : L.beside)
                if (b.lane == mergeTo && b.to - std::max(from, (double)b.from) >= 40.0) {
                    const RouteStep r = nextStep(g, b.lane, b.at + (std::max(from, (double)b.from) - b.from), 1);
                    if (r.lane == b.lane) return r;
                }
        // Lanes beside (n1), and beside those (n2).
        auto offer = [&](int N, double windowFrom, double windowTo, double onN, double need) {
            const LanePath& LN = g.lanes[N];
            if (LN.type != kLaneRoad) return;
            for (size_t i = 0; i < LN.out.size(); ++i) {
                const LaneLink& k = LN.out[i];
                if (k.to < 0 || k.type == kLinkMerge || k.at < onN) continue;
                if (std::min(windowTo, windowFrom + (k.at - onN)) - windowFrom < need) continue;
                const uint64_t key = dirKey(g, k.to);
                if (std::find(keys.begin(), keys.end(), key) != keys.end()) continue;
                keys.push_back(key);
                cs.push_back({N, (int)i, 1.0});
            }
        };
        for (const LanePath::Beside& b : L.beside) {
            const double w0 = std::max(from, (double)b.from);
            if (b.to - w0 < 30.0) continue;
            const double on1 = b.at + (w0 - b.from);
            offer(b.lane, w0, b.to, on1, 30.0);
            for (const LanePath::Beside& b2 : g.lanes[b.lane].beside) {
                if (b2.lane == lane) continue;
                const double v0 = std::max(on1, (double)b2.from);
                if (b2.to - v0 < 30.0) continue;
                offer(b2.lane, v0, b2.to, b2.at + (v0 - b2.from), 70.0);
            }
        }
    }
    double total = 0;
    for (const Cand& c : cs) total += c.w;
    if (total <= 0) return {};
    double r = std::uniform_real_distribution<double>(0.0, total)(rng_);
    for (const Cand& c : cs)
        if ((r -= c.w) <= 0) return {c.lane, c.link};
    return {cs.back().lane, cs.back().link};
}

// The latest point along its lane a car must have changed lanes by for
// the first step of its route (10 m short; two lanes over: 30 m short of
// where the first runs out).
static double changeBy(const LaneGraph& g, const TrafficCar& c, int bi) {
    const LanePath::Beside& b = g.lanes[c.lane].beside[bi];
    const RouteStep& S = c.route[0];
    if (b.lane == S.lane) return std::min((double)b.to, (double)b.from + ((double)g.lanes[S.lane].out[S.link].at - b.at)) - 10.0;
    return b.to - 30.0;
}

bool Traffic::gapOn(const LaneGraph& g, const TrafficCar& c, int T, double sT, double bsafe, double* gain) const {
    (void)g;
    for (const auto& [j, gs] : ghosts_[T])  // (a car leaving it just there)
        if (std::abs(gs - sT) < 0.5 * (cars_[j].len + c.len) + 3.0) return false;
    const TrafficCar *lead = nullptr, *fol = nullptr;
    for (int j : onLane_[T]) {
        const TrafficCar& o = cars_[j];
        if (o.s >= sT) {
            lead = &o;
            break;
        }
        fol = &o;
    }
    const double gF = lead ? lead->s - sT - 0.5 * (lead->len + c.len) : 1e9;
    const double gB = fol ? sT - fol->s - 0.5 * (fol->len + c.len) : 1e9;
    if (gF < 1.5 || gB < 1.5) return false;
    double aNew = idm(*this, c.v, v0_[T], gF, lead ? lead->v : 0.0);
    for (const ObsOn& o : obsOn_[T]) {  // (the driven car, a wreck: not into it, and slower behind it)
        const double gO = o.s - sT - o.half - 0.5 * c.len;
        if (std::abs(o.s - sT) < o.half + 0.5 * c.len + 1.5) return false;
        if (gO > 0) aNew = std::min(aNew, idm(*this, c.v, v0_[T], gO, o.v));
    }
    if (aNew < -bsafe) return false;
    double aF = 0, aFOld = 0;
    if (fol) {
        aF = idm(*this, fol->v, v0_[T], gB, c.v);
        if (aF < -bsafe) return false;
        aFOld = idm(*this, fol->v, v0_[T], lead ? lead->s - fol->s - 0.5 * (lead->len + fol->len) : 1e9, lead ? lead->v : 0.0);
    }
    if (gain) *gain = aNew + 0.2 * (aF - aFOld);  // (politeness 0.2)
    return true;
}

void Traffic::changeLane(const LaneGraph& g, TrafficCar& c, const LanePath::Beside& b) {
    c.lcFrom = c.lane, c.lcFromKey = c.laneKey, c.lcOff = b.from - b.at;
    c.lane = b.lane;
    c.s = std::clamp(b.at + (c.s - b.from), 0.0, g.lanes[b.lane].length());
    // (over 3 s, 2.2 slow, or less to be across before the lane's next link)
    const LanePath& N = g.lanes[b.lane];
    const double room = (!c.route.empty() && c.route[0].lane == b.lane ? (double)N.out[c.route[0].link].at : N.length()) - c.s - 2.0;
    const double base = c.v > 8.0 ? 3.0 : 2.2;
    c.lcT = 0, c.lcDur = std::clamp(room / std::max(c.v, 1.0), 0.6, base), c.lcCool = 6.0, c.lcAgo = 0;
    c.laneKey = laneKey(g.lanes[c.lane]);
    c.committed.clear(), c.waitLane = -1, c.arrived = -1, c.missWait = 0;
}

// Lane changes (MOBIL): one its route needs as soon as there's a gap
// (braking either it or the car it cuts in front of at most 3 m/s^2, 6
// near the latest point), the car behind there letting it in when it's
// near that and slow (zipper), given up after 6 s stopped there (on the way it's in instead); by
// choice (every 0.5 s, not near a turn or exit) where it'd go faster by
// 0.5 m/s^2 to the left, or anything but 0.1 slower to the right (keep right), counting 0.2 of
// what it costs the car it cuts in front of.
void Traffic::laneChanges(const LaneGraph& g, double dt) {
    for (auto& v : ghosts_) v.clear();
    for (size_t i = 0; i < cars_.size(); ++i) {
        const TrafficCar& c = cars_[i];
        if (c.lcFrom >= 0 && c.lcT < 0.6) ghosts_[c.lcFrom].push_back({(int)i, c.s + c.lcOff});
    }
    for (TrafficCar& c : cars_) c.yieldTo = -1;
    for (size_t i = 0; i < cars_.size(); ++i) {
        TrafficCar& c = cars_[i];
        const LanePath& L = g.lanes[c.lane];
        if (L.type != kLaneRoad || c.lcT < 1.0) continue;
        // Round an obstacle stopped (or crawling) ahead: into a lane beside
        // with a gap and clear of it (the left first: overtaking).
        if (c.blockGap < 60.0 && c.blockV < 2.0 && (steps_ + c.id) % 5 == 0) {
            int took = -1;
            for (int pass = 0; pass < 2 && took < 0; ++pass)
                for (size_t bi = 0; bi < L.beside.size() && took < 0; ++bi) {
                    const LanePath::Beside& b = L.beside[bi];
                    if (b.left != (pass == 0) || c.s < b.from || c.s > b.to - 20.0 || g.lanes[b.lane].type != kLaneRoad) continue;
                    const double sT = b.at + (c.s - b.from);
                    if (obstacleNear(b.lane, sT - 10.0, sT + c.blockGap + 20.0)) continue;
                    if (gapOn(g, c, b.lane, sT, 4.0)) took = (int)bi;
                }
            if (took >= 0) {
                changeLane(g, c, L.beside[took]);
                c.route.clear();
                ++st_.around;
                continue;
            }
        }
        if (!c.route.empty() && c.route[0].lane != c.lane) {
            const int bi = besideToward(g, c.lane, c.route[0].lane, c.s);
            if (bi < 0 || c.s > L.beside[bi].to - 3.0) {
                c.route.clear(), ++st_.gaveUp;
                continue;
            }
            const LanePath::Beside& b = L.beside[bi];
            if (c.s < b.from) continue;  // (not alongside yet)
            const double left = changeBy(g, c, bi) - c.s;
            const bool urgent = left < 80.0 || c.v < 2.0;
            if (!urgent && (steps_ + c.id) % 3 != 0) continue;
            const double sT = b.at + (c.s - b.from);
            const LanePath& N = g.lanes[b.lane];
            const double room = (c.route[0].lane == b.lane ? (double)N.out[c.route[0].link].at : (double)b.to) - c.s;  // (to be across in time)
            if (room >= 0.6 * c.v + 4.0 && gapOn(g, c, b.lane, sT, urgent ? 6.0 : 3.0)) {
                if (c.v < 3.0) ++st_.letIn;
                changeLane(g, c, b);
                ++st_.lcNeed;
                continue;
            }
            if (urgent) {  // (the car behind there lets it in)
                int f = -1;
                for (int j : onLane_[b.lane]) {
                    if (cars_[j].s >= sT) break;
                    f = j;
                }
                if (f >= 0 && sT - cars_[f].s < 40.0 && (cars_[f].yieldTo < 0 || cars_[f].yieldS > sT)) cars_[f].yieldTo = (int)i, cars_[f].yieldS = sT;
            }
            if (c.v < 0.5 && left < 25.0 && (c.missWait += dt) > 6.0) c.route.clear(), ++st_.gaveUp, c.missWait = 0;
            continue;
        }
        if (c.lcCool > 0 || c.v < 3.0 || (steps_ + c.id) % 10 != 0) continue;
        if (!c.route.empty()) {
            const LaneLink& k = L.out[c.route[0].link];
            if (k.at - c.s < 150.0 && !(k.type == kLinkNext && g.lanes[k.to].type == kLaneRoad)) continue;
        }
        double aOld = idm(*this, c.v, v0_[c.lane], 1e9, 0.0);
        for (int j : onLane_[c.lane])
            if (cars_[j].s > c.s) {
                aOld = idm(*this, c.v, v0_[c.lane], cars_[j].s - c.s - 0.5 * (cars_[j].len + c.len), cars_[j].v);
                break;
            }
        if (c.blockGap < 1e9) aOld = std::min(aOld, idm(*this, c.v, v0_[c.lane], c.blockGap, c.blockV));
        double best = 0;
        int bestB = -1;
        for (size_t bi = 0; bi < L.beside.size(); ++bi) {
            const LanePath::Beside& b = L.beside[bi];
            if (c.s < b.from || c.s > b.to - 60.0 || g.lanes[b.lane].type != kLaneRoad) continue;
            double gain = 0;
            if (!gapOn(g, c, b.lane, b.at + (c.s - b.from), 3.0, &gain)) continue;
            const double over = gain - aOld + (b.left ? -0.5 : 0.1);
            if (over > best) best = over, bestB = (int)bi;
        }
        if (bestB >= 0) {
            changeLane(g, c, L.beside[bestB]);
            c.route.clear();
            ++st_.lcChoice;
        }
    }
}

void Traffic::pose(const LaneGraph& g, TrafficCar& c) const {
    at(g.lanes[c.lane], c.s, c.x, c.y, c.z, c.yaw, c.pitch);
    if (c.lcFrom < 0 || c.lcT >= 1.0) return;
    // Mid-change: between the two lanes (smoothly), turned toward the new one.
    double x, y, z, yaw, p;
    atOn(g.lanes[c.lcFrom], c.s + c.lcOff, x, y, z, yaw, p);
    const double t = c.lcT, w = t * t * (3 - 2 * t), dw = 6 * t * (1 - t) / c.lcDur;
    const double dx = c.x - x, dy = c.y - y, side = std::cos(c.yaw) * dy - std::sin(c.yaw) * dx;
    c.x = x + (c.x - x) * w, c.y = y + (c.y - y) * w, c.z = z + (c.z - z) * w;
    c.yaw = yaw + std::remainder(c.yaw - yaw, 2 * M_PI) * w + std::atan2(side * dw, std::max(c.v, 1.0));
}

void Traffic::update(const LaneGraph& g, V2 focus, double dt, double now) {
    if (!on || g.lanes.empty()) {
        cars_.clear();
        return;
    }
    prepare(g);
    placeObstacles(g);
    for (TrafficCar& c : cars_) c.px = c.x, c.py = c.y, c.pz = c.z, c.pyaw = c.yaw, c.ppitch = c.pitch, c.proll = c.roll, c.psteer = c.steer;
    const double span = std::min(dt, 0.25);
    const int n = std::max(1, (int)std::ceil(span / 0.05));
    for (int i = 0; i < n; ++i) step(g, focus, span / n, now - span + span * (i + 1) / n);
    spawn(g, focus);
    for (TrafficCar& c : cars_) {
        pose(g, c);
        if (!c.posed) {
            c.px = c.x, c.py = c.y, c.pz = c.z, c.pyaw = c.yaw, c.ppitch = c.pitch, c.proll = c.roll, c.posed = true;
            continue;
        }
        // Drawn turning no faster than 1.5 rad/s, or v/5 m (smooths kinks where lanes join).
        const double lim = std::max(1.5, c.v / 5.0) * span, turn = std::remainder(c.yaw - c.pyaw, 2 * M_PI);
        if (std::abs(turn) > lim) c.yaw = c.pyaw + std::copysign(lim, turn);
        // Wheels: rolled as far as it drove; the fronts steered to the
        // turn it's drawn making (a bicycle's: atan(wheelbase / radius)), eased.
        {
            const CarKind& K = kCarKinds[c.kind];
            const double moved = std::hypot(c.x - c.px, c.y - c.py, c.z - c.pz);
            c.dSpin = moved / std::max(0.1f, K.wheelR);
            c.spin = std::fmod(c.spin + c.dSpin, 2 * M_PI);
            const double rate = std::remainder(c.yaw - c.pyaw, 2 * M_PI) / std::max(span, 1e-3);
            const double want = c.v > 0.5 ? std::clamp(std::atan((K.frontAxle - K.rearAxle) * rate / c.v), -0.6, 0.6) : c.steer;
            c.steer += (want - c.steer) * std::min(1.0, span * 6.0);
        }
        // Check: drawn moves no longer than it drove (and a little).
        if (std::hypot(c.x - c.px, c.y - c.py) > (c.v + 4.0) * span + 0.3) {
            ++st_.poseJumps;
        }
    }
}

void Traffic::step(const LaneGraph& g, V2 focus, double dt, double now) {
    // Who's on each lane, by s.
    for (std::vector<int>& l : onLane_) l.clear();
    for (size_t i = 0; i < cars_.size(); ++i) onLane_[cars_[i].lane].push_back((int)i);
    for (std::vector<int>& l : onLane_)
        if (l.size() > 1) std::sort(l.begin(), l.end(), [&](int a, int b) { return cars_[a].s < cars_[b].s; });
    ++steps_;
    laneChanges(g, dt);
    // (Changes moved cars between lanes: who's on each again.)
    for (std::vector<int>& l : onLane_) l.clear();
    for (size_t i = 0; i < cars_.size(); ++i) onLane_[cars_[i].lane].push_back((int)i);
    for (std::vector<int>& l : onLane_)
        if (l.size() > 1) std::sort(l.begin(), l.end(), [&](int a, int b) { return cars_[a].s < cars_[b].s; });
    // Accelerations (all from the same state), then the moves.
    std::vector<double> acc(cars_.size(), 0.0);
    for (size_t i = 0; i < cars_.size(); ++i) {
        TrafficCar& c = cars_[i];
        // The route a look ahead long.
        {
            int lane = c.lane;
            double from = c.s, ahead = 0;
            size_t r = 0;
            while (ahead < kLook) {
                if (r >= c.route.size()) {
                    const RouteStep st = nextStep(g, lane, from);
                    if (st.lane < 0) break;
                    c.route.push_back(st);
                }
                const RouteStep st = c.route[r];
                if (st.lane != lane) {
                    const int bi = besideToward(g, lane, st.lane, from);
                    if (bi >= 0) {
                        const LanePath::Beside& b = g.lanes[lane].beside[bi];
                        from = std::max(0.0, b.at + (std::max(from, (double)b.from) - b.from));
                    }
                    lane = st.lane;
                }
                const LaneLink& k = g.lanes[lane].out[st.link];
                ahead += std::max(0.0, k.at - from);
                lane = k.to, from = k.toAt, ++r;
            }
        }
        double a = idm(*this, c.v, v0_[c.lane], 1e9, 0);
        c.blockGap = 1e9, c.blockV = 0;
        int lane = c.lane;
        double from = c.s, dist = 0;  // (dist: from the car's middle to `from` on `lane`)
        for (size_t r = 0; dist < kLook; ++r) {
            const bool more = r < c.route.size();
            double stopAt = -1;  // (a lane change not made yet: stop at the latest point for it)
            if (more && c.route[r].lane != lane) {
                const int bi = besideToward(g, lane, c.route[r].lane, from);
                if (r == 0) stopAt = bi >= 0 ? changeBy(g, c, bi) : from;
                else {
                    if (bi >= 0) {
                        const LanePath::Beside& b = g.lanes[lane].beside[bi];
                        from = std::max(0.0, b.at + (from - b.from));
                    }
                    lane = c.route[r].lane;
                }
            }
            const LanePath& L = g.lanes[lane];
            const double exitAt = stopAt > -1 ? std::max(from, stopAt) : more ? (double)L.out[c.route[r].link].at : L.length();
            // A junction path's conflict points: stop short of one another
            // car is in, or will get to first (the nearer in time, by
            // their speeds now, both near it; about as near: the rule's
            // way, else the older car).
            if (L.ix >= 0 && dist < 80.0)
                for (const LanePath::Conflict& q : L.conflicts) {
                    const double myD = dist + (q.at - from) - 0.5 * c.len - 2.0;  // (our nose to 2 m short of it)
                    if (myD < 0) continue;                                      // (in it ourselves, or past)
                    const double horizon = std::max(15.0, c.v * c.v / (2.0 * brake) + 5.0), myT = myD / std::max(c.v, 1.0);
                    for (int j : onLane_[q.other]) {
                        const TrafficCar& o = cars_[j];
                        if (o.s - 0.5 * o.len > q.otherAt + 2.0) continue;  // (past it)
                        const double oD = q.otherAt - 2.0 - (o.s + 0.5 * o.len);
                        bool wait = oD < 0;
                        if (!wait && myD < horizon && oD < 30.0 && (o.v >= 0.3 || c.v < 0.3)) {  // (a car stopped short doesn't hold up a moving one)
                            const double oT = oD / std::max(o.v, 1.0);
                            const bool tieYield = q.rule == kYield || (q.rule != kGo && c.id > o.id) || (q.rule == kGo && conflictRuleOf(g, q) == kGo && c.id > o.id);
                            wait = oT < myT - 0.3 || (std::abs(oT - myT) <= 0.3 && tieYield);
                        }
                        if (wait) {
                            a = std::min(a, idm(*this, c.v, v0_[c.lane], myD, 0.0));
                            break;
                        }
                    }
                }
            // The next car on this lane past `from` (before we leave it),
            // and the lanes' speeds.
            // (each lane's nearest: a car on the lane we turn into may be nearer
            // than one going on along this one; cars leaving it mid-change too)
            auto ahead = [&](const TrafficCar& o, double os) {
                return !(o.id == c.id || os <= from + (r == 0 ? 0.0 : -0.5 * o.len) || os - 0.5 * o.len > exitAt + 0.5 * c.len);  // (its back before our nose leaves)
            };
            for (int j : onLane_[lane]) {
                const TrafficCar& o = cars_[j];
                if (!ahead(o, o.s)) continue;
                a = std::min(a, idm(*this, c.v, v0_[c.lane], dist + (o.s - from) - 0.5 * (o.len + c.len), o.v));
                break;
            }
            for (const auto& [j, gs] : ghosts_[lane])
                if (ahead(cars_[j], gs)) a = std::min(a, idm(*this, c.v, v0_[c.lane], dist + (gs - from) - 0.5 * (cars_[j].len + c.len), cars_[j].v));
            // Obstacles (the driven car, wrecks) on it ahead: as a car there
            // (its middle past ours; on lanes further on, its back past where we come on).
            for (const ObsOn& o : obsOn_[lane]) {
                if (r == 0 ? o.s <= from : o.s + o.half <= from) continue;
                if (o.s - o.half > exitAt + 0.5 * c.len) continue;
                const double gap = dist + (o.s - from) - o.half - 0.5 * c.len;
                a = std::min(a, idm(*this, c.v, v0_[c.lane], gap, o.v));
                if (lane == c.lane && gap < c.blockGap) c.blockGap = gap, c.blockV = o.v;
            }
            // Letting a car beside in (zipper): it, where it is, as if ahead.
            if (r == 0 && c.yieldTo >= 0) {
                const TrafficCar& w = cars_[c.yieldTo];
                const double gap = c.yieldS - c.s - 0.5 * (w.len + c.len);
                if (gap > 0) {
                    const double aC = idm(*this, c.v, v0_[c.lane], gap, w.v);
                    if (aC >= -3.0) a = std::min(a, aC);
                }
            }
            dist += exitAt - from;
            if (stopAt > -1) {
                a = std::min(a, idm(*this, c.v, v0_[c.lane], dist - 0.5 * c.len, 0.0));
                break;
            }
            if (!more) {  // a dead end: stop at it
                a = std::min(a, idm(*this, c.v, v0_[c.lane], dist - 0.5 * c.len + 1.0, 0.0));
                break;
            }
            const LaneLink& k = L.out[c.route[r].link];
            lane = k.to, from = k.toAt;
            // A junction path with rules, or a merge (each ahead): may we go on? If not,
            // stop at the line (or the lane's end). Committed once near.
            if (dist < 150.0 && (ruled_[lane] || k.type == kLinkMerge)) {
                if (!c.committedTo(lane)) {
                    if (!mayEnter(g, c, lane, dist, k.toAt, now)) {
                        a = std::min(a, idm(*this, c.v, v0_[c.lane], dist - 0.5 * c.len - 1.0, 0.0));
                        break;
                    }
                    if (dist - 0.5 * c.len < c.v * c.v / (2.0 * brake) + 3.0) c.committed.push_back(lane);
                }
            }
            // A slower lane from here: down to its speed where it starts, evenly.
            if (v0_[lane] < c.v) a = std::min(a, -(c.v * c.v - (double)v0_[lane] * v0_[lane]) / (2.0 * std::max(dist - 0.5 * c.len, 1.0)));
        }
        if (c.pause > 0) a = std::min(a, -6.0);  // (bumped: stopping, staying stopped a while)
        acc[i] = std::clamp(a, -8.0, 4.0);
    }
    std::vector<TrafficCar> kept;
    kept.reserve(cars_.size());
    for (size_t i = 0; i < cars_.size(); ++i) {
        TrafficCar& c = cars_[i];
        const double v1 = std::max(0.0, c.v + acc[i] * dt);
        c.s += 0.5 * (c.v + v1) * dt, c.v = v1;
        if (c.pause > 0) c.pause = std::max(0.0, c.pause - dt);
        if (c.stuck < 60.0 && c.v < 0.3 && c.stuck + dt >= 60.0) {
            ++st_.stuck60;
        }
        c.stuck = c.v < 0.3 ? c.stuck + dt : 0.0;
        c.onFor += dt;
        c.lcCool -= dt, c.lcAgo += dt;
        if (c.lcT < 1.0) c.lcT = std::min(1.0, c.lcT + dt / c.lcDur);
        st_.maxStuck = std::max(st_.maxStuck, c.stuck);
        bool gone = false;
        while (true) {
            const LanePath& L = g.lanes[c.lane];
            if (c.route.empty()) {
                if (c.s >= L.length() - 0.5 * c.len - 4.0) gone = true, ++st_.deadEnds;  // (stopped at a dead end)
                break;
            }
            if (c.route.front().lane != c.lane) {  // (a lane change to make first)
                if (c.s >= L.length() - 1.0) c.route.clear(), ++st_.gaveUp;
                break;
            }
            const LaneLink& k = L.out[c.route.front().link];
            if (c.s < k.at) break;
            st_.uturns += g.lanes[k.to].type == kLaneTurn && g.lanes[k.to].ix < 0;
            if (ruled_[k.to] || k.type == kLinkMerge) {
                const LanePath& N = g.lanes[k.to];
                ++st_.entries;
                st_.merges += k.type == kLinkMerge;
                if (!c.committedTo(k.to)) {
                    ++st_.uncommitted;
                    if (N.wait == kWaitSignal && aspect(N, now) == kSigRed) ++st_.onRed;
                }
                if (N.wait == kWaitStop && c.waitLane != k.to) ++st_.ranStop;
            }
            c.committed.erase(std::remove(c.committed.begin(), c.committed.end(), k.to), c.committed.end());
            if (c.waitLane == k.to) c.waitLane = -1, c.arrived = -1;
            bool ease = k.type != kLinkNext;  // (a split or merge, or ends apart: eased across, as a lane change)
            if (!ease) {
                double ax, ay, az, ayaw, ap, bx, by, bz, byaw, bp;
                at(L, k.at, ax, ay, az, ayaw, ap), at(g.lanes[k.to], k.toAt, bx, by, bz, byaw, bp);
                ease = std::hypot(ax - bx, ay - by) > 0.3;
            }
            if (ease) c.lcFrom = c.lane, c.lcFromKey = c.laneKey, c.lcOff = k.at - k.toAt, c.lcT = 0, c.lcDur = 2.0, c.lcAgo = 0;
            else if (c.lcT < 1.0) c.lcOff += k.at - k.toAt;  // (easing on across it)
            c.from = c.lane, c.onFor = 0;
            c.s = k.toAt + (c.s - k.at), c.lane = k.to;
            c.route.erase(c.route.begin());
            c.laneKey = laneKey(g.lanes[c.lane]);
        }
        double x, y, z, yaw, p;
        at(g.lanes[c.lane], c.s, x, y, z, yaw, p);
        if (std::abs(x - focus.x) > radius + 150.0 || std::abs(y - focus.y) > radius + 150.0) gone = true;
        if (gone) {
            ++st_.despawned;
            continue;
        }
        kept.push_back(std::move(c));
    }
    cars_ = std::move(kept);
    // Check: cars on a lane overlapping the one ahead.
    for (std::vector<int>& l : onLane_) l.clear();
    for (size_t i = 0; i < cars_.size(); ++i) onLane_[cars_[i].lane].push_back((int)i);
    for (std::vector<int>& l : onLane_) {
        if (l.size() < 2) continue;
        std::sort(l.begin(), l.end(), [&](int a, int b) { return cars_[a].s < cars_[b].s; });
        for (size_t k = 1; k < l.size(); ++k) {
            const TrafficCar &b = cars_[l[k - 1]], &f = cars_[l[k]];
            const double gap = f.s - b.s - 0.5 * (f.len + b.len);
            if (gap >= 0) continue;
            if (b.lcAgo < 3.0 || f.lcAgo < 3.0) ++st_.lcOverlaps;
            else if (b.from != f.from && (b.onFor < 10.0 || f.onFor < 10.0)) ++st_.joinOverlaps;
            else {
                ++st_.overlaps, st_.worstOverlap = std::max(st_.worstOverlap, -gap);
            }
        }
    }
    // Check: a car into an obstacle on its lane (the driven car, a wreck).
    for (int li : obsLanes_)
        for (int j : onLane_[li])
            for (const ObsOn& o : obsOn_[li])
                if (std::abs(cars_[j].s - o.s) < o.half + 0.5 * cars_[j].len - 0.3) ++st_.obsHits;
    // Check: two cars within 1 m of a conflict point they share (each pair once).
    for (size_t li = 0; li < onLane_.size(); ++li) {
        if (onLane_[li].empty() || g.lanes[li].ix < 0) continue;
        for (const LanePath::Conflict& q : g.lanes[li].conflicts) {
            if (q.other < (int)li || onLane_[q.other].empty()) continue;
            auto in = [&](int lane, double at) {
                for (int j : onLane_[lane])
                    if (cars_[j].s + 0.5 * cars_[j].len >= at - 1.0 && cars_[j].s - 0.5 * cars_[j].len <= at + 1.0) return true;
                return false;
            };
            if (in((int)li, q.at) && in(q.other, q.otherAt)) {
                ++st_.clashes;
            }
        }
    }
}

// New cars on the road lanes round the focus, up to perKm a lane-km: a
// few a call, on a lane at a random place clear of the cars there (25 m),
// once the area's full only out past 300 m.
void Traffic::spawn(const LaneGraph& g, V2 focus) {
    const Box area{{focus.x - radius, focus.y - radius}, {focus.x + radius, focus.y + radius}};
    if (dist(focus, nearAt_) > 100.0) {
        if (dist(focus, nearAt_) > radius) filled_ = false, fillTries_ = 0;  // (somewhere else: filled anew, anywhere)
        near_.clear(), nearLen_ = 0;
        for (size_t i = 0; i < g.lanes.size(); ++i) {
            const LanePath& L = g.lanes[i];
            if (L.type != kLaneRoad || L.length() < 30.0 || !box_[i].overlaps(area)) continue;
            double in = 0;
            for (size_t k = 1; k < L.pts.size(); ++k)
                if (area.contains({L.pts[k].x, L.pts[k].y})) in += L.s[k] - L.s[k - 1];
            if (in <= 0) continue;
            near_.push_back((int)i), nearLen_ += in;
        }
        nearAt_ = focus;
    }
    if (near_.empty()) return;
    const size_t want = (size_t)(nearLen_ / 1000.0 * perKm);
    size_t tries = filled_ ? 8 : 4000;
    std::uniform_int_distribution<size_t> pick(0, near_.size() - 1);
    static const uint32_t paints[] = {0xff2020b0u, 0xffb0b0b0u, 0xff303030u, 0xffe8e8e8u, 0xff8a5020u, 0xff2a6a2au,
                                      0xff1a3a8au, 0xff20a0d0u, 0xff606870u, 0xffc8c8d0u};
    while (cars_.size() < want && tries-- > 0) {
        const int li = near_[pick(rng_)];
        const LanePath& L = g.lanes[li];
        const double s = std::uniform_real_distribution<double>(5.0, std::max(5.0, L.length() - 5.0))(rng_);
        double x, y, z, yaw, p;
        at(L, s, x, y, z, yaw, p);
        if (!area.contains({x, y})) continue;
        if (filled_ && dist(V2{x, y}, focus) < 300.0) continue;
        bool clear = true;
        double ahead = 1e9, aheadV = 0;  // (the car ahead on the lane: no faster than can stop behind it)
        for (const TrafficCar& o : cars_) {
            if (o.lane != li) continue;
            if (std::abs(o.s - s) < 25.0) clear = false;
            if (o.s > s && o.s - s < ahead) ahead = o.s - s, aheadV = o.v;
        }
        if (!clear || obstacleNear(li, s - 30.0, s + 30.0)) continue;
        TrafficCar c;
        c.id = nextId_++;
        c.lane = li, c.laneKey = laneKey(L), c.s = s;
        // (and no faster than can slow for the slowest lane it may go on to, or stop at a line)
        double next = L.out.empty() ? 0.0 : 1e9;
        for (const LaneLink& k : L.out)
            if (k.at > s) next = std::min(next, ruled_[k.to] || k.type == kLinkMerge ? 0.0 : (double)v0_[k.to]);  // (it may have to stop there)
        const double toEnd = (L.out.empty() ? L.length() : L.out.back().at) - s;
        c.v = std::min({0.85 * v0_[li], std::sqrt(aheadV * aheadV + 2.0 * brake * std::max(0.0, ahead - 12.0)),
                        std::sqrt(next * next + 2.0 * brake * std::max(0.0, toEnd - 5.0))});
        {
            double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
            int k = 0;
            while (k + 1 < kCarKindCount && (r -= kCarKinds[k].share) > 0) ++k;
            c.kind = (uint8_t)k, c.len = kCarKinds[k].len;
        }
        c.paint = paints[std::uniform_int_distribution<int>(0, 9)(rng_)];
        cars_.push_back(std::move(c));
        ++st_.spawned;
    }
    if (!filled_ && want > 0 && (cars_.size() >= 0.9 * want || ++fillTries_ >= 3)) filled_ = true;
}

}  // namespace rg
