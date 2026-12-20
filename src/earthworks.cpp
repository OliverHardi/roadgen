#include "earthworks.hpp"
#include "router.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <numeric>

namespace rg {

void roadEdges(const Road& r, size_t i, double& left, double& right) {
    const double s = i * r.step;
    left = r.xs.pavedEdge(1, s);
    right = -r.xs.pavedEdge(0, s);
}

void drawRange(const Road& r, size_t& i0, size_t& i1) {
    const size_t n = r.pts.size();
    i0 = std::min(n - 1, (size_t)std::lround(r.cutStart / r.step));
    i1 = n - 1 - std::min(n - 1, (size_t)std::lround(r.cutEnd / r.step));
}

namespace {

double fadeFor(const Earthworks& ew, double diff) {
    return std::min((double)ew.maxReach, (double)ew.fadeMin + (double)ew.fadePerM * diff);
}

// Largest |terrain - road| across a sample, for the blend length.
float cutFill(const Terrain& T, V2 c, V2 n, double hw, double z) {
    float d = 0;
    for (double o : {-hw - 25.0, -hw, 0.0, hw, hw + 25.0}) {
        const V2 p = c + n * o;
        d = std::max(d, (float)std::abs(T.height(p.x, p.y) - z));
    }
    return d;
}

bool insidePoly(const std::vector<V2>& poly, V2 p) {
    bool in = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const V2 a = poly[i], b = poly[j];
        if ((a.y > p.y) != (b.y > p.y) && p.x < (b.x - a.x) * (p.y - a.y) / (b.y - a.y) + a.x) in = !in;
    }
    return in;
}

V2 closestOnPoly(const std::vector<V2>& poly, V2 p, double& d) {
    d = 1e300;
    V2 best = poly[0];
    for (size_t i = 0; i < poly.size(); ++i) {
        const V2 a = poly[i], b = poly[(i + 1) % poly.size()], ab = b - a;
        const double l2 = dot(ab, ab), t = l2 > 0 ? std::clamp(dot(p - a, ab) / l2, 0.0, 1.0) : 0.0;
        const V2 q = a + ab * t;
        const double dq = dist(p, q);
        if (dq < d) { d = dq; best = q; }
    }
    return best;
}

// Calls f(i, j, px, py) for the grid samples within R of segment a-b.
template <class F>
void forNear(int nx, int ny, double x0, double y0, double spc, V2 a, V2 b, double R, F&& f) {
    const double bx0 = std::min(a.x, b.x) - R, bx1 = std::max(a.x, b.x) + R, by0 = std::min(a.y, b.y) - R, by1 = std::max(a.y, b.y) + R;
    const int i0 = std::max(0, (int)std::ceil((bx0 - x0) / spc)), i1 = std::min(nx - 1, (int)std::floor((bx1 - x0) / spc));
    const int j0 = std::max(0, (int)std::ceil((by0 - y0) / spc)), j1 = std::min(ny - 1, (int)std::floor((by1 - y0) / spc));
    for (int j = j0; j <= j1; ++j)
        for (int i = i0; i <= i1; ++i) f(i, j, x0 + i * spc, y0 + j * spc);
}

// Where p falls across segment a-b of a stamp: along (t), off the centre (d),
// signed lateral (s), and the road surface height at that lateral (held level
// past the edges).
struct Across { double t, d, hw, z, zc, tu, len; };  // tu: t unclamped; len: segment length
Across across(const StampPt& a, const StampPt& b, double px, double py) {
    const double dx = b.x - a.x, dy = b.y - a.y, L2 = dx * dx + dy * dy;
    Across r;
    r.len = std::sqrt(L2);
    r.tu = L2 > 0 ? ((px - a.x) * dx + (py - a.y) * dy) / L2 : 0.0;
    r.t = std::clamp(r.tu, 0.0, 1.0);
    const double qx = px - (a.x + dx * r.t), qy = py - (a.y + dy * r.t);
    r.d = std::sqrt(qx * qx + qy * qy);
    r.hw = a.hw + (b.hw - a.hw) * r.t;
    double nx = a.nx + (b.nx - a.nx) * r.t, ny = a.ny + (b.ny - a.ny) * r.t;
    const double nl = std::sqrt(nx * nx + ny * ny);
    nx /= nl;
    ny /= nl;
    const double s = std::clamp(qx * nx + qy * ny, -r.hw, r.hw);
    const double bank = a.bank + (b.bank - a.bank) * r.t;
    r.zc = a.z + (b.z - a.z) * r.t;
    r.z = r.zc - bank * s;
    return r;
}

// Ground from a walled segment (an abutment's wing walls) at a point with
// natural height `nat`. zone 0: the road's level; 1: held at the walled
// level zOut; 2: easing from zOut to the natural ground with weight w (pull
// toward the road, as an ordinary stamp); 3: untouched (past the abutment
// face, or out of reach).
struct WallGround { int zone; double z, w; };
// spc: the grid's spacing; the drop (or rise) at a wall must be complete
// within one cell of it, so on a coarser grid it starts further in.
WallGround wallGround(const StampPt& a, const StampPt& b, const Across& c, double nat, double flat, double fade, double spc) {
    const double in = std::max(kWallIn, spc + 0.25), outw = std::max(kWallOut, spc + 0.3);
    const double along = c.tu * c.len;
    // Under a bridge's deck: left alone. (Before a tunnel's face the road's
    // level runs right up to it: the tube stands out of the slope there.)
    if (((b.abut & 1) && !(b.abut & 4) && along > c.len - in) || ((a.abut & 2) && !(a.abut & 8) && along < in)) return {3, nat, 0};
    const double W = a.wall + (b.wall - a.wall) * c.t;
    const double zr = c.z - kStampDrop, zOut = zr + (nat - zr) * W;
    const bool cut = zOut > zr;
    const double edge = cut ? c.hw + outw : c.hw - in;
    if (c.d <= edge) return {0, zr, 1};
    const double hold = std::max(edge, c.hw + flat * (1 - W)), fw = fade * (1 - W), out = c.d - hold;
    if (out <= 0) return {1, zOut, 1 - W};
    if (out >= fw) return {3, nat, 0};
    return {2, zOut, (1 - W) * (1 - smoothstep(0.0, fw, out))};
}

}  // namespace

// Station ranges of a road to draw: its drawn extent minus junction claims.
std::vector<std::pair<double, double>> drawnRanges(const Road& r, const Claims& claims) {
    const double L = (r.pts.size() - 1) * r.step;
    const double s0 = std::clamp((double)r.cutStart, 0.0, L), s1 = std::clamp(L - r.cutEnd, 0.0, L);
    std::vector<std::pair<double, double>> out;
    Claims c = claims;
    std::sort(c.begin(), c.end());
    double cur = s0;
    for (auto [a, b] : c) {
        if (b <= cur) continue;
        if (a >= s1) break;
        if (a > cur) out.push_back({cur, std::min(a, s1)});
        cur = std::max(cur, b);
    }
    if (cur < s1) out.push_back({cur, s1});
    std::erase_if(out, [](auto& p) { return p.second - p.first < 0.2; });
    return out;
}

double padWall(const Stamp& st, V2 p) {
    if (st.deck) return 0.0;
    double w = 0;
    for (const PadLeg& L : st.legs)
        if (L.bridge) w = std::max(w, 1.0 - smoothstep(0.0, (double)L.wingR, distToSegment(p, L.ea, L.eb)));
    return w;
}

double padHeight(const Stamp& st, V2 p) {
    if (st.legs.empty()) return st.padZ;
    double sw = 0, sz = 0;
    for (const PadLeg& L : st.legs) {
        const V2 q = p - L.mouth;
        const double d = distToSegment(p, L.ea, L.eb);
        const double a = std::clamp(dot(q, L.dir), -60.0, 2.0);
        const double zl = L.z + L.grade * a - L.bank * std::clamp(dot(q, L.n), -(double)L.reach, (double)L.reach);
        if (d < 1e-3) return zl;  // on a mouth: exactly the road there, so road and pad meet without a step
        const double w = 1.0 / (d * d + 1e-4);
        sw += w;
        sz += w * zl;
    }
    return sz / sw;
}

std::shared_ptr<Stamp> makeStamp(const Road& r, const Terrain& T, const Earthworks& ew, const Claims& claims) {
    const double Lr = (r.pts.size() - 1) * r.step;
    auto claimed = [&](double s) {
        for (auto [c0, c1] : claims)
            if (s >= c0 - 0.01 && s <= c1 + 0.01) return true;
        return false;
    };
    auto nearBridge = [&](size_t i) {
        for (size_t j = i > 2 ? i - 2 : 0; j <= std::min(r.pts.size() - 1, i + 2); ++j)
            if (r.kind[j] == kBridge) return true;
        return false;
    };
    auto hidden = [&](size_t i) {  // well inside a junction's surface; or under one, next to a bridge (the junction's abutment)
        const double s = i * r.step;
        if (claimed(s) && r.kind[i] != kBridge && nearBridge(i)) return true;
        for (auto [c0, c1] : claims) {
            const double lo = c0 <= 0.01 ? -1.0 : c0 + r.step, hi = c1 >= Lr - 0.01 ? 1e30 : c1 - r.step;
            if (s > lo && s < hi) return true;
        }
        return false;
    };
    auto st = std::make_shared<Stamp>();
    st->ramp = r.isRamp;
    // Country roads hug the hillside: a narrower level strip and a shorter
    // blend back to the terrain (their stacked hairpin legs stay apart).
    st->reach = r.roadClass == kCountry && !r.isRamp ? 0.5f : 1.0f;
    st->tubeClass = r.roadClass == kCountry && !r.isRamp ? kCountry : kHighway;
    size_t i0, i1;
    drawRange(r, i0, i1);
    // The stamp point at station sv (between samples: on the alignment itself).
    auto ptAt = [&](double sv, uint8_t kind) {
        const double L = (r.pts.size() - 1) * r.step;
        sv = std::clamp(sv, 0.0, L);
        const double f = sv / r.step;
        const size_t a = std::min(r.pts.size() - 2, (size_t)f);
        const double t = f - a;
        const Pose ps = r.align.at(std::clamp(sv, 0.0, r.align.length));
        const V2 n{-std::sin(ps.heading), std::cos(ps.heading)};
        const double l = r.xs.pavedEdge(1, sv), rr = -r.xs.pavedEdge(0, sv), mid = 0.5 * (l + rr);
        const V2 c = ps.p + n * mid;
        const float hw = (float)(0.5 * (l - rr));
        const float bank = (float)(r.bank[a] + (r.bank[a + 1] - r.bank[a]) * t);
        const float zc = (float)(r.roadZ[a] + (r.roadZ[a + 1] - r.roadZ[a]) * t - bank * mid);  // surface at the centre of the paved width
        StampPt sp{c.x, c.y, zc, hw, bank, (float)n.x, (float)n.y, cutFill(T, c, n, hw, zc), kind};
        sp.ref = (float)-mid;
        sp.dirt = r.dirtAt(sv);
        // A wide (grass) median, as surface.cpp draws it: the median less its inner shoulders.
        if (r.xs.divided() && r.xs.median(sv) >= 9.0)
            sp.grassMedian = (float)(0.5 * (r.xs.travelStart(0, sv) - r.xs.innerShoulder(0, sv) + r.xs.travelStart(1, sv) - r.xs.innerShoulder(1, sv)));
        return sp;
    };
    for (size_t i = i0; i <= i1 && i < r.pts.size(); ++i) {
        const StampPt p = ptAt(i * r.step, hidden(i) ? kHidden : r.kind[i]);
        st->pts.push_back(p);
        const double R = p.hw + (ew.flat + fadeFor(ew, p.diff)) * st->reach + 64.0;
        st->box.add({p.x - R, p.y - R});
        st->box.add({p.x + R, p.y + R});
        st->core.add({p.x - p.hw, p.y - p.hw});
        st->core.add({p.x + p.hw, p.y + p.hw});
    }
    // Bridge abutments and tunnel portals, and wing walls easing back from
    // them (the ground past the face is left alone: under the deck, or the
    // hill the tunnel goes into).
    auto& P = st->pts;
    auto structure = [&](size_t k) { return P[k].kind == kBridge || P[k].kind == kTunnel; };
    for (size_t k = 0; k < P.size(); ++k) {
        if (P[k].kind != kGround) continue;
        const bool next = k + 1 < P.size() && structure(k + 1), prev = k > 0 && structure(k - 1);
        if (!next && !prev) continue;
        P[k].abut = (next ? 1 : 0) | (prev ? 2 : 0) | (next && P[k + 1].kind == kTunnel ? 4 : 0) | (prev && P[k - 1].kind == kTunnel ? 8 : 0);
        const double Lw = wingLength(std::abs(P[k].z - T.height(P[k].x, P[k].y)));
        for (int dir : {-1, 1}) {
            if ((dir < 0 && !next) || (dir > 0 && !prev)) continue;
            for (long j = (long)k; j >= 0 && j < (long)P.size() && P[j].kind == kGround; j += dir) {
                const double d = std::abs(j - (long)k) * r.step;
                if (d >= Lw) break;
                P[j].wall = std::max(P[j].wall, (float)(1.0 - smoothstep(0.0, Lw, d)));
            }
        }
    }
    // Ditches: on flat ground (little cut or fill across the road and 25 m
    // either side), clear of water; deepest along highways, shallow by a
    // dirt track; easing in over 25 m from a structure, a wall or an end
    // (a junction, where the ditch would otherwise wrap round it).
    {
        const double depth = r.isRamp ? 1.1 : r.roadClass == kCountry ? 1.2 : 1.6;
        std::vector<float> d(P.size(), 0.0f);
        for (size_t k = 0; k < P.size(); ++k) {
            const StampPt& p = P[k];
            if (p.kind != kGround || p.wall > 0 || p.abut) continue;
            double f = 1.0 - smoothstep(1.0, 3.0, (double)p.diff);
            if (f <= 0) continue;
            for (int sd : {-1, 1}) {
                const double x = p.x + sd * p.nx * (p.hw + 4.0), y = p.y + sd * p.ny * (p.hw + 4.0);
                if (T.water(x, y) > p.z - 1.6) f = 0;
            }
            d[k] = (float)(f * depth * (1.0 - 0.55 * p.dirt));
        }
        // Distance (along) to the nearest point without one, or an end.
        constexpr double kEase = 25.0;
        for (size_t k = 0; k < P.size(); ++k) {
            if (d[k] <= 0) continue;
            double near = std::min((double)k, (double)(P.size() - 1 - k)) * r.step;
            for (size_t j = k > 4 ? k - 4 : 0; j < std::min(P.size(), k + 5); ++j)
                if (d[j] <= 0 || P[j].kind != kGround) near = std::min(near, std::abs((double)j - (double)k) * r.step);
            P[k].ditch = d[k] * (float)smoothstep(8.0, kEase, near);
        }
    }
    // Tight curves (hairpins): points in between, so the graded strip
    // follows the curve rather than its 10 m chords (the pavement's outer
    // edge would overhang them).
    constexpr double kMaxTurn = 4.0 * M_PI / 180.0;
    bool any = false;
    std::vector<StampPt> fine;
    for (size_t k = 0; k < P.size(); ++k) {
        fine.push_back(P[k]);
        if (k + 1 == P.size() || P[k].kind != P[k + 1].kind) continue;
        const double turn = std::acos(std::clamp((double)(P[k].nx * P[k + 1].nx + P[k].ny * P[k + 1].ny), -1.0, 1.0));
        const int pieces = (int)std::ceil(turn / kMaxTurn);
        for (int q = 1; q < pieces; ++q) {
            StampPt m = ptAt((i0 + k + (double)q / pieces) * r.step, P[k].kind);
            m.wall = P[k].wall + (P[k + 1].wall - P[k].wall) * (float)q / pieces;
            m.ditch = P[k].ditch + (P[k + 1].ditch - P[k].ditch) * (float)q / pieces;
            fine.push_back(m);
            any = true;
        }
    }
    if (any) st->fine = std::move(fine);
    return st;
}

std::shared_ptr<Stamp> makeStamp(const Intersection& ix, const Terrain& T, const Earthworks& ew, RoadLookup lookup, const void* ctx) {
    auto st = std::make_shared<Stamp>();
    st->outline = ix.outline;
    st->padPos = ix.pos;
    st->padZ = (float)ix.z;
    st->ringRadius = ix.ringRadius;
    st->ringWidth = ix.ringWidth;
    st->splitters = ix.splitters;
    for (const IxLegGeom& g : ix.legs) {
        const Road* r = lookup(g.key, ctx);
        if (!r || r->pts.size() < 2 || r->roadZ.size() != r->pts.size()) continue;
        const V2 m = g.mouth;
        size_t i0, i1;
        drawRange(*r, i0, i1);
        if (i1 <= i0) continue;
        size_t k = i0;
        double best = 1e300;
        for (size_t i = i0; i < i1; ++i) {
            const double d = distToSegment(m, r->pts[i], r->pts[i + 1]);
            if (d < best) { best = d; k = i; }
        }
        const V2 a = r->pts[k], b = r->pts[k + 1], ab = b - a;
        const double len = length(ab), t = std::clamp(dot(m - a, ab) / (len * len), 0.0, 1.0);
        const V2 p = a + ab * t, tan = ab / len, n = normalize(lerp(r->normals[k], r->normals[k + 1], t));
        const double z = lerp((double)r->roadZ[k], (double)r->roadZ[k + 1], t), bank = lerp((double)r->bank[k], (double)r->bank[k + 1], t);
        const double gradeRoad = (r->roadZ[k + 1] - r->roadZ[k]) / len;
        const double zm = z + gradeRoad * dot(m - p, tan) - bank * dot(m - p, n);
        const double sign = dot(tan, g.dir) >= 0 ? 1.0 : -1.0;
        const float reach = std::max(std::abs(g.edgeL), std::abs(g.edgeR)) + 2.0f;
        PadLeg pl{m, g.dir, n, g.at(g.edgeL), g.at(g.edgeR), (float)zm, (float)(gradeRoad * sign), (float)bank, reach};
        // A deck starting at (or inside) the mouth: the segment holding the
        // mouth touches a bridge sample.
        const size_t k0 = std::min(r->pts.size() - 2, (size_t)std::max(0.0, std::floor(g.mouthStation / r->step)));
        if (r->kind[k0] == kBridge || r->kind[k0 + 1] == kBridge) {
            pl.bridge = true;
            // Longer than a road's wing walls: a junction by a bridge is usually
            // tight against the road below, with no room for slopes.
            pl.wingR = (float)std::clamp(2.5 * std::abs(zm - T.height(m.x, m.y)), 6.0, 30.0);
        }
        st->legs.push_back(pl);
    }
    double rad = 0, below = 0;
    for (V2 p : ix.outline) {
        rad = std::max(rad, dist(p, ix.pos));
        st->core.add(p);
        below += ix.z - std::max(T.height(p.x, p.y), T.water(p.x, p.y));
    }
    {
        int bridges = 0;
        for (const PadLeg& L : st->legs) bridges += L.bridge;
        below /= std::max<size_t>(1, ix.outline.size());
        st->deck = bridges >= 2 || (bridges >= 1 && below > 10.0);
    }
    const float diff = cutFill(T, ix.pos, {1, 0}, rad, ix.z);
    st->pts.push_back({ix.pos.x, ix.pos.y, (float)ix.z, (float)rad, 0.0f, 1.0f, 0.0f, diff, kGround});
    st->box = st->core.expanded(ew.flat + fadeFor(ew, diff) + 64.0);
    return st;
}

// The ground samples over a stamp's tunnel tubes (within its walls, the
// portal's mouth in front of the face too) that stand over the road but
// within the tube's height of it (plus 3 m): what a car going in would hit.
void tunnelHoles(const Stamp& st, const std::vector<float>& h, int nx, int ny, double x0, double y0, double spc, std::vector<uint8_t>& hole) {
    const std::vector<StampPt>& P = st.pts;
    const TunnelShape tsh = tunnelShape(st.tubeClass);
    for (size_t k = 0; k + 1 < P.size(); ++k) {
        const StampPt &a = P[k], &b = P[k + 1];
        if (a.kind != kTunnel && b.kind != kTunnel) continue;
        const double R = std::max(a.hw, b.hw) + tsh.side + 1.0;
        forNear(nx, ny, x0, y0, spc, {a.x, a.y}, {b.x, b.y}, R + spc, [&](int i, int j, double px, double py) {
            const Across c = across(a, b, px, py);
            if (c.d > c.hw + tsh.side + 1.0 + spc) return;  // (a sample's triangles reach a grid step: those over the walls too)
            const size_t q = (size_t)j * nx + i;
            if (h[q] > c.zc + 0.2 && h[q] < c.zc + tsh.roof(c.hw + tsh.side) + 3.0) hole[q] = 1;
        });
    }
}

// Over a tunnel (where it may stand out of the slope): the ground raised
// to bury the tube and its shell, under cover that grows from 1 m at the
// portal to 4 m 60 m in, easing back into the terrain beside it (a
// smooth blend as wide as 2.5 x the rise, at least 10 m). Near a face it
// is held within the headwall's width, widening back from it. Each cell
// takes the most any segment raises it (against its own ground, so
// overlapping segments don't stack).
void coverTunnels(const Stamp& st, std::vector<float>& h, int nx, int ny, double x0, double y0, double spc, const std::vector<uint8_t>* only,
                  std::vector<float>* influence) {
    const std::vector<StampPt>& P = st.pts;
    bool tube = false;
    for (const StampPt& p : P) tube |= p.kind == kTunnel;
    if (!tube) return;
    const TunnelShape tsh = tunnelShape(st.tubeClass);
    std::vector<double> sAt(P.size(), 0.0), mouths;
    for (size_t k = 1; k < P.size(); ++k) sAt[k] = sAt[k - 1] + std::hypot(P[k].x - P[k - 1].x, P[k].y - P[k - 1].y);
    // The tunnels' spans along the road, face to face.
    std::vector<std::pair<double, double>> spans;
    for (size_t k = 0; k < P.size(); ++k) {
        if (P[k].kind != kTunnel || (k > 0 && P[k - 1].kind == kTunnel)) continue;
        size_t e = k;
        while (e + 1 < P.size() && P[e + 1].kind == kTunnel) ++e;
        const double s0 = k > 0 ? sAt[k - 1] + 0.3 : -1e9, s1 = e + 1 < P.size() ? sAt[e + 1] - 0.3 : 1e9;
        // (Raised from one grid cell behind a face on: the cell's slope up
        // then stays inside the portal's block rather than rising in front of it.)
        const double in = std::max(0.3, spc);
        spans.push_back({k > 0 ? s0 + in : s0, e + 1 < P.size() ? s1 - in : s1});
        if (k > 0) mouths.push_back(s0);
        if (e + 1 < P.size()) mouths.push_back(s1);
    }
    std::vector<float> raise((size_t)nx * ny, 0.0f);
    bool anyRaise = false;
    for (size_t k = 0; k + 1 < P.size(); ++k) {
        const StampPt &a = P[k], &b = P[k + 1];
        if (a.kind != kTunnel && b.kind != kTunnel) continue;
        if ((a.kind != kTunnel && a.kind != kGround) || (b.kind != kTunnel && b.kind != kGround)) continue;
        const double T = std::max(a.hw, b.hw) + tsh.side, flatTop = T + 0.7 + 1.0;
        forNear(nx, ny, x0, y0, spc, {a.x, a.y}, {b.x, b.y}, flatTop + 60.0, [&](int i, int j, double, double) {
            const Across c = across(a, b, x0 + i * spc, y0 + j * spc);
            const double along = c.tu * c.len;
            // From the faces in only (where it is along the road, on the
            // segment's line); between tunnel samples the round ends overlap
            // (no gaps on a curve).
            const double sl = sAt[k] + along;
            bool inside = false;
            for (auto [s0, s1] : spans) inside |= sl >= s0 && sl <= s1;
            if (!inside) return;
            // (Measured where the cell is along the road, not where this
            // segment is: a round end reaches back towards the face.)
            double fromFace = 1e9;
            for (double m : mouths) fromFace = std::min(fromFace, std::abs(sl - m));
            const double cover = 1.0 + 3.0 * smoothstep(0.0, 60.0, fromFace);
            const size_t q = (size_t)j * nx + i;
            if (only && !(*only)[q]) return;
            const double top = c.zc + tsh.roof(c.hw + tsh.side) + 0.7 + cover, rise = top - h[q];
            if (rise <= 0) return;
            const double W = std::max(10.0, 2.5 * rise), out = c.d - flatTop;
            double r = rise * (1.0 - smoothstep(0.0, W, out));
            const double g = std::max(0.0, fromFace - std::max(0.3, spc));  // back from where the raise starts
            r *= 1.0 - smoothstep(0.0, 0.3 + g, c.d - (T + 1.2 + g));  // (there within the headwall's width)
            if (r > raise[q]) raise[q] = (float)r, anyRaise = true;
        });
    }
    if (anyRaise)
        for (size_t q = 0; q < raise.size(); ++q) {
            h[q] += raise[q];
            if (influence && raise[q] > 0.0f) (*influence)[q] = 1.0f;
        }
}

void applyStamp(const Stamp& st, const Earthworks& ew, std::vector<float>& h, std::vector<float>& forest, int nx, int ny, double x0,
                double y0, double spc, std::vector<float>* prio, bool cover, std::vector<float>* influence) {
    const Box gb{{x0, y0}, {x0 + (nx - 1) * spc, y0 + (ny - 1) * spc}};
    if (!st.box.overlaps(gb)) return;
    if (st.deck) return;  // (a junction on a deck leaves the ground alone; its site keeps it below)
    const double flat = ew.flat * st.reach;
    std::vector<float> bw((size_t)nx * ny, 0.0f), bz((size_t)nx * ny, 0.0f), bd((size_t)nx * ny, 1e30f), bk((size_t)nx * ny, 1e30f);
    // Every segment's pull on a cell, for a weighted level: where two
    // stretches of the road reach the same ground (stacked hairpin legs),
    // it eases from one's level to the other's instead of stepping where
    // one takes over. A segment holding the cell in its level strip (w = 1)
    // outweighs the rest.
    std::vector<float> sa((size_t)nx * ny, 0.0f), saz((size_t)nx * ny, 0.0f);
    // Nearest segment of all, when it's walled: its ground wins outright (so
    // the neighbouring slopes don't spill round the wing walls).
    std::vector<float> nd((size_t)nx * ny, 1e30f), nw((size_t)nx * ny, -1.0f), nz((size_t)nx * ny, 0.0f), ns((size_t)nx * ny, 0.0f);
    // ... and how deep a ditch it cuts there (eased to nothing at its ends).
    std::vector<float> dch((size_t)nx * ny, 0.0f);
    // ... except over stretches of the road far from that wall along it
    // (another hairpin leg): past the wall's reach they still grade the
    // ground, so it doesn't stop dead along the abutment's line.
    constexpr double kFar = 60.0;
    std::vector<float> fa((size_t)nx * ny, 0.0f), faz((size_t)nx * ny, 0.0f), fw((size_t)nx * ny, 0.0f);
    const std::vector<StampPt>& G = st.ground();
    std::vector<double> along(G.size(), 0.0);  // distance along the road
    for (size_t k = 1; k < G.size(); ++k) along[k] = along[k - 1] + std::hypot(G[k].x - G[k - 1].x, G[k].y - G[k - 1].y);
    bool any = false;
    // Pass 0: the nearest segment of all, and what a walled one makes of the
    // ground. Pass 1: every ordinary segment's pull.
    auto apply = [&](size_t k, int pass) {
        const StampPt &a = G[k], &b = G[k + 1 < G.size() ? k + 1 : k];
        const double fadeA = fadeFor(ew, a.diff) * st.reach, fadeB = fadeFor(ew, b.diff) * st.reach;
        const double R = std::max(a.hw, b.hw) + flat + std::max(fadeA, fadeB);
        const bool walled = a.wall > 0 || b.wall > 0 || a.abut || b.abut;
        if (pass == 1 && walled) return;
        forNear(nx, ny, x0, y0, spc, {a.x, a.y}, {b.x, b.y}, R, [&](int i, int j, double px, double py) {
            const Across c = across(a, b, px, py);
            const double fade = fadeA + (fadeB - fadeA) * c.t;
            const size_t q = (size_t)j * nx + i;
            const double sAt = along[k] + (along[k + 1 < G.size() ? k + 1 : k] - along[k]) * c.t;
            if (pass == 0) {
                if (c.d >= nd[q]) return;
                nd[q] = (float)c.d;
                ns[q] = (float)sAt;
                const double dep = a.ditch + (b.ditch - a.ditch) * c.t;
                dch[q] = dep > 0.01 ? (float)(dep * ditchProfile(c.d - c.hw, dep)) : 0.0f;
                if (!walled) {
                    nw[q] = -1.0f;
                    return;
                }
                const WallGround g = wallGround(a, b, c, h[q], flat, fade, spc);
                nw[q] = (float)(g.zone == 3 ? 0.0 : g.w);
                nz[q] = (float)(g.zone == 0 ? g.z : c.z - kStampDrop);
                any = true;
                return;
            }
            const double out = c.d - c.hw - flat;
            if (out >= fade) return;
            const double w = out <= 0 ? 1.0 : 1.0 - smoothstep(0.0, fade, out);
            const double wa = w >= 1.0 ? 1e6 : w * w / std::max(1e-3, 1.0 - w);
            sa[q] += (float)wa;
            saz[q] += (float)(wa * (c.z - kStampDrop));
            if (std::abs(sAt - ns[q]) > kFar) {
                fa[q] += (float)wa;
                faz[q] += (float)(wa * (c.z - kStampDrop));
                fw[q] = std::max(fw[q], (float)w);
            }
            // Strongest pull (for the priority between stamps); on a tie
            // (inside the level strip) the nearest segment.
            if (w > bw[q] || (w == bw[q] && c.d < bd[q])) {
                bw[q] = (float)w;
                bd[q] = (float)c.d;
                bz[q] = (float)(c.z - kStampDrop);
                bk[q] = (float)(c.d - c.hw);
                any = true;
            }
        });
    };
    for (int pass = 0; pass < 2; ++pass) {
        if (G.size() == 1) apply(0, pass);
        for (size_t k = 0; k + 1 < G.size(); ++k)
            if (G[k].kind == kGround && G[k + 1].kind == kGround) apply(k, pass);
    }
    auto coverTubes = [&] {
        if (cover) coverTunnels(st, h, nx, ny, x0, y0, spc, nullptr, influence);
    };
    if (!any) {
        coverTubes();
        return;
    }
    for (size_t q = 0; q < bw.size(); ++q) {
        float w = bw[q], z = sa[q] > 0 ? saz[q] / sa[q] : bz[q];
        bool walledHere = false;
        if (nw[q] > 0.0f) {  // walled segment nearest, and holding this cell
            w = nw[q];
            z = nz[q];
            walledHere = true;
        } else if (nw[q] == 0.0f) {  // past its wall: only the road's other stretches
            w = fw[q];
            z = fa[q] > 0 ? faz[q] / fa[q] : z;
        }
        if (w <= 0.0f) continue;
        if (influence) (*influence)[q] = std::max((*influence)[q], w);  // (even where another stamp holds the cell)
        if (prio && !walledHere) {
            // Another road's stamp already holds this cell, from nearer its
            // paved surface (a ramp beside a freeway: the ramp's own lane
            // must not get the freeway's level strip): leave it.
            if ((*prio)[q] < bk[q]) continue;
            if (w >= 1.0f) (*prio)[q] = bk[q];
        }
        h[q] += (z - h[q]) * w;
        if (!walledHere) h[q] -= dch[q];
        forest[q] *= 1.0f - std::min(1.0f, w * 1.5f);  // cleared under the road and its slopes
    }
    coverTubes();
}

bool Site::sample(double x, double y, float& dz, float& woods) const {
    const double fx = (x - x0) / spc, fy = (y - y0) / spc;
    if (fx < 1 || fy < 1 || fx > nx - 2 || fy > ny - 2) return false;
    const int i = std::min(nx - 3, (int)fx), j = std::min(ny - 3, (int)fy);
    const float tx = (float)(fx - i), ty = (float)(fy - j);
    auto bil = [&](const std::vector<float>& v) {
        const size_t q = (size_t)j * nx + i;
        const float a = v[q] + (v[q + 1] - v[q]) * tx, b = v[q + nx] + (v[q + nx + 1] - v[q + nx]) * tx;
        return a + (b - a) * ty;
    };
    dz = bil(d);
    woods = bil(keep);
    return true;
}

// --- planning ---------------------------------------------------------------

std::vector<SitePlan> planSites(const std::vector<std::shared_ptr<const Stamp>>& stamps, const Earthworks& ew) {
    struct Seed { Box box; float diff; };
    std::vector<Seed> seeds;
    auto maxDiff = [](const Stamp& s) {
        float d = 0;
        for (const StampPt& p : s.pts) d = std::max(d, p.diff);
        return d;
    };
    for (const auto& sp : stamps) {
        const Stamp& s = *sp;
        if (s.pts.empty()) continue;
        if (s.pad() || s.ramp) seeds.push_back({s.core.expanded(12), std::min(maxDiff(s), 15.0f)});
    }
    // Grade separations: a bridge over another road.
    for (const auto& ap : stamps) {
        const Stamp& A = *ap;
        if (A.pad()) continue;
        for (size_t k = 0; k + 1 < A.pts.size(); ++k) {
            const StampPt &a0 = A.pts[k], &a1 = A.pts[k + 1];
            if (a0.kind != kBridge && a1.kind != kBridge) continue;
            Box sb;
            sb.add({a0.x, a0.y});
            sb.add({a1.x, a1.y});
            for (const auto& bp : stamps) {
                const Stamp& B = *bp;
                if (bp == ap || B.pad() || !B.core.expanded(1).overlaps(sb)) continue;
                for (size_t m = 0; m + 1 < B.pts.size(); ++m) {
                    const StampPt &b0 = B.pts[m], &b1 = B.pts[m + 1];
                    double t, u;
                    if (!segIntersect({a0.x, a0.y}, {a1.x, a1.y}, {b0.x, b0.y}, {b1.x, b1.y}, t, u)) continue;
                    const V2 X = lerp(V2{a0.x, a0.y}, V2{a1.x, a1.y}, t);
                    const double za = lerp(a0.z, a1.z, t), zb = lerp(b0.z, b1.z, u);
                    if (za - zb < 3.0) continue;  // not over it
                    const double r = a0.hw + b0.hw + 60.0;
                    seeds.push_back({Box{{X.x - r, X.y - r}, {X.x + r, X.y + r}}, (float)std::min(15.0, za - zb)});
                }
            }
        }
    }
    // Merge overlapping seeds, then grow each cluster by its blend margin and
    // merge again until nothing overlaps.
    std::vector<Seed> cl = seeds;
    auto mergeAll = [&](std::vector<Seed>& v, double pad) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 0; i < v.size() && !changed; ++i)
                for (size_t j = i + 1; j < v.size(); ++j)
                    if (v[i].box.expanded(pad).overlaps(v[j].box)) {
                        v[i].box.add(v[j].box.lo);
                        v[i].box.add(v[j].box.hi);
                        v[i].diff = std::max(v[i].diff, v[j].diff);
                        v.erase(v.begin() + j);
                        changed = true;
                        break;
                    }
        }
    };
    mergeAll(cl, 20.0);
    for (Seed& s : cl) s.box = s.box.expanded(ew.flat + fadeFor(ew, s.diff) + 10.0);
    mergeAll(cl, 0.0);

    std::vector<SitePlan> out;
    for (const Seed& s : cl) {
        SitePlan p;
        p.box = s.box;
        std::vector<uint64_t> ser;
        for (const auto& sp : stamps)
            if (sp->box.overlaps(s.box)) {
                p.stamps.push_back(sp);
                ser.push_back(sp->serial);
            }
        std::sort(ser.begin(), ser.end());
        uint64_t h = hashCombine((uint64_t)std::llround(s.box.lo.x), (uint64_t)std::llround(s.box.lo.y));
        h = hashCombine(h, hashCombine((uint64_t)std::llround(s.box.hi.x), (uint64_t)std::llround(s.box.hi.y)));
        for (uint64_t x : ser) h = hashCombine(h, x);
        const float e[4] = {ew.flat, ew.fadeMin, ew.fadePerM, ew.maxReach};
        for (float f : e) h = hashCombine(h, (uint64_t)std::llround(f * 1000));
        p.sig = h;
        out.push_back(std::move(p));
    }
    return out;
}

// --- solving ------------------------------------------------------------------

namespace {

enum : uint8_t { kFree = 0, kFixed = 1, kWalled = 2 };  // kWalled: fixed, behind a wall (not a neighbour)

struct Level {
    int nx = 0, ny = 0;
    std::vector<uint8_t> cls;
    std::vector<float> val, ub, d;
};

void relax(Level& L, int iters) {
    const float omega = 1.85f;
    for (int it = 0; it < iters; ++it)
        for (int j = 1; j < L.ny - 1; ++j)
            for (int i = 1; i < L.nx - 1; ++i) {
                const size_t q = (size_t)j * L.nx + i;
                if (L.cls[q] != kFree) continue;
                float sum = 0, cnt = 0;
                for (size_t o : {q - 1, q + 1, q - L.nx, q + L.nx})
                    if (L.cls[o] != kWalled) { sum += L.d[o]; cnt += 1; }
                if (cnt == 0) continue;
                const float avg = sum / cnt;
                L.d[q] = std::min(L.d[q] + omega * (avg - L.d[q]), L.ub[q]);
            }
}

// Coarse-to-fine: solve a half-resolution copy first as the starting guess.
void solve(Level& L) {
    if (L.nx > 16 && L.ny > 16) {
        Level C;
        C.nx = (L.nx + 1) / 2;
        C.ny = (L.ny + 1) / 2;
        const size_t n = (size_t)C.nx * C.ny;
        C.cls.assign(n, kFree);
        C.val.assign(n, 0.0f);
        C.ub.assign(n, std::numeric_limits<float>::infinity());
        C.d.assign(n, 0.0f);
        for (int J = 0; J < C.ny; ++J)
            for (int I = 0; I < C.nx; ++I) {
                const size_t Q = (size_t)J * C.nx + I;
                float sum = 0;
                int cnt = 0;
                for (int dj = 0; dj < 2; ++dj)
                    for (int di = 0; di < 2; ++di) {
                        const int i = 2 * I + di, j = 2 * J + dj;
                        if (i >= L.nx || j >= L.ny) continue;
                        const size_t q = (size_t)j * L.nx + i;
                        C.ub[Q] = std::min(C.ub[Q], L.ub[q]);
                        if (L.cls[q] != kFree) { sum += L.val[q]; ++cnt; }
                    }
                if (cnt) {
                    C.cls[Q] = kFixed;
                    C.val[Q] = C.d[Q] = sum / cnt;
                }
            }
        solve(C);
        for (int j = 0; j < L.ny; ++j)
            for (int i = 0; i < L.nx; ++i) {
                const size_t q = (size_t)j * L.nx + i;
                if (L.cls[q] == kFree) L.d[q] = std::min(C.d[(size_t)std::min(C.ny - 1, j / 2) * C.nx + std::min(C.nx - 1, i / 2)], L.ub[q]);
            }
    }
    relax(L, L.nx * L.ny < 4096 ? 200 : 60);
}

}  // namespace

std::shared_ptr<Site> solveSite(const SitePlan& plan, const Terrain& T, const Earthworks& ew) {
    auto site = std::make_shared<Site>();
    const double ext = std::max(plan.box.hi.x - plan.box.lo.x, plan.box.hi.y - plan.box.lo.y);
    const double spc = ext > 4000 ? 8.0 : ext > 2000 ? 4.0 : 2.0;
    site->spc = spc;
    site->x0 = std::floor(plan.box.lo.x / spc) * spc - 2 * spc;
    site->y0 = std::floor(plan.box.lo.y / spc) * spc - 2 * spc;
    const int nx = site->nx = (int)std::ceil((plan.box.hi.x - site->x0) / spc) + 3;
    const int ny = site->ny = (int)std::ceil((plan.box.hi.y - site->y0) / spc) + 3;
    const size_t n = (size_t)nx * ny;
    const double x0 = site->x0, y0 = site->y0;

    // Natural ground, and the ordinary stamped ground (for the edge).
    std::vector<float> nat(n), stamped, woods(n, 1.0f);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) nat[(size_t)j * nx + i] = (float)T.sample(x0 + i * spc, y0 + j * spc, nullptr);
    stamped = nat;
    std::vector<float> prio(stamped.size(), 1e30f);
    for (const auto& sp : plan.stamps) applyStamp(*sp, ew, stamped, woods, nx, ny, x0, y0, spc, &prio, false);  // (tunnels' cover: on top of the solution)

    // Constraints: pavement (+ level strip) fixed, bridge decks cap the ground.
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> key(n, inf), fixz(n, 0.0f), ub(n, inf);
    std::vector<uint8_t> walled(n, 0), nearC(n, 0);
    const double wallIn = std::max(kWallIn, spc + 0.25);
    std::vector<float> nearD(n, inf);
    std::vector<uint32_t> nearM(n, 0);
    const double flat = ew.flat;
    for (const auto& sp : plan.stamps) {
        const Stamp& st = *sp;
        if (st.pad()) {
            Box pb;
            for (V2 p : st.outline) pb.add(p);
            pb = pb.expanded(st.deck ? 12.0 + spc : flat + spc);
            const int i0 = std::max(0, (int)std::ceil((pb.lo.x - x0) / spc)), i1 = std::min(nx - 1, (int)std::floor((pb.hi.x - x0) / spc));
            const int j0 = std::max(0, (int)std::ceil((pb.lo.y - y0) / spc)), j1 = std::min(ny - 1, (int)std::floor((pb.hi.y - y0) / spc));
            for (int j = j0; j <= j1; ++j)
                for (int i = i0; i <= i1; ++i) {
                    const V2 p{x0 + i * spc, y0 + j * spc};
                    const size_t q = (size_t)j * nx + i;
                    const bool inside = insidePoly(st.outline, p);
                    double dE;
                    const V2 at = closestOnPoly(st.outline, p, dE);
                    if (st.deck) {  // on a deck: the ground under it (and rising 1:1 beside it) kept below its underside
                        constexpr double kUnder = 1.9;
                        ub[q] = std::min(ub[q], (float)(padHeight(st, at) - kUnder + (inside ? 0.0 : dE)));
                        continue;
                    }
                    if (!inside && dE > flat) continue;
                    // Bridge legs: their abutment at the mouth, wing walls along
                    // the pad's edge either side. In front of the mouth (under
                    // the deck) the pad leaves the ground alone; along a walled
                    // edge the ground drops under the pad's own edge (as for a
                    // road's wing walls) and is held outside at the walled level.
                    bool front = false;
                    for (const PadLeg& L : st.legs) {
                        if (!L.bridge) continue;
                        const V2 ab = L.eb - L.ea;
                        const double t = dot(p - L.ea, ab) / std::max(1e-9, dot(ab, ab));
                        if (t > -0.05 && t < 1.05 && dot(p - lerp(L.ea, L.eb, std::clamp(t, 0.0, 1.0)), L.dir) > -wallIn) front = true;
                    }
                    const double W = padWall(st, at);
                    double zp = padHeight(st, at) - kStampDrop, rise;
                    if (inside && islandGround(st, p, rise)) zp = padHeight(st, p) + rise;  // (a roundabout's island)
                    float k, z;
                    uint8_t wl = 0;
                    if (inside) {
                        if (front || (W > 0.05 && dE < wallIn)) {
                            ub[q] = std::min(ub[q], (float)(zp - 0.2));  // free, but kept under the pad
                            continue;
                        }
                        k = -5.0f;
                        z = (float)zp;
                        wl = W > 0.05 && dE < wallIn + 2 * spc;
                    } else {
                        if (front || dE > flat * (1 - W)) continue;
                        k = (float)dE;
                        z = (float)(zp + (nat[q] - zp) * W);
                    }
                    if (k < key[q]) {
                        key[q] = k;
                        fixz[q] = z;
                        walled[q] = wl;
                    }
                }
            continue;
        }
        // Which segment is nearest each cell: where that's a walled stretch or
        // a bridge span, the ordinary segments' level strips (their round
        // ends especially) mustn't fix the ground there.
        auto skip = [&](const StampPt& a, const StampPt& b) {
            return a.kind == kTunnel || b.kind == kTunnel || a.kind == kHidden || b.kind == kHidden;
        };
        auto segCls = [&](const StampPt& a, const StampPt& b) -> uint8_t {
            if (a.kind == kBridge || b.kind == kBridge) return 2;
            return (a.wall > 0 || b.wall > 0 || a.abut || b.abut) ? 1 : 0;
        };
        std::fill(nearD.begin(), nearD.end(), inf);
        for (size_t m = 0; m + 1 < st.ground().size(); ++m) {
            const StampPt &a = st.ground()[m], &b = st.ground()[m + 1];
            if (skip(a, b)) continue;
            const uint8_t cl = segCls(a, b);
            forNear(nx, ny, x0, y0, spc, {a.x, a.y}, {b.x, b.y}, std::max(a.hw, b.hw) + flat + kWallOut, [&](int i, int j, double px, double py) {
                const size_t q = (size_t)j * nx + i;
                const Across c = across(a, b, px, py);
                if (c.d < nearD[q]) {
                    nearD[q] = (float)c.d;
                    nearC[q] = cl;
                    nearM[q] = (uint32_t)m;
                }
            });
        }
        for (size_t m = 0; m + 1 < st.ground().size(); ++m) {
            const StampPt &a = st.ground()[m], &b = st.ground()[m + 1];
            if (skip(a, b)) continue;
            // A span touching a bridge sample holds the ground below its deck
            // (from an abutment on, the wall holds the fill).
            const bool bridge = a.kind == kBridge || b.kind == kBridge;
            const bool wall = !bridge && (a.wall > 0 || b.wall > 0 || a.abut || b.abut);
            constexpr double kUnder = 1.7, kSide = 12.0;  // ground under a deck: below its underside; rising 1:1 beside it
            const double R = std::max(a.hw, b.hw) + (bridge ? 1.5 + kSide : flat + kWallOut);
            forNear(nx, ny, x0, y0, spc, {a.x, a.y}, {b.x, b.y}, R, [&](int i, int j, double px, double py) {
                const Across c = across(a, b, px, py);
                const size_t q = (size_t)j * nx + i;
                if (bridge) {
                    const double out = std::max(0.0, c.d - c.hw - 1.5);
                    if (out < kSide) ub[q] = std::min(ub[q], (float)(c.z - kUnder + out));
                    return;
                }
                // Another kind of segment is nearer; and a walled stretch decides
                // only where it is the nearest itself.
                if (nearD[q] < inf && (nearC[q] != (wall ? 1 : 0) || (wall && nearM[q] != m))) return;
                if (wall) {
                    // The road side of a wall is fixed at the road (and not seen
                    // from outside it); outside, the walled level is held like an
                    // ordinary stamp's, and the solve grades on from there.
                    const WallGround g = wallGround(a, b, c, nat[q], flat, 1.0, spc);
                    if (g.zone >= 2) return;
                    const float k = (float)(c.d - c.hw);
                    if (k < key[q]) {
                        key[q] = k;
                        fixz[q] = (float)g.z;
                        walled[q] = g.zone == 0;  // the road side of a wall
                    }
                    return;
                }
                if (c.d > c.hw + flat) return;
                const float k = (float)(c.d - c.hw);
                if (k < key[q]) {
                    key[q] = k;
                    fixz[q] = (float)(c.z - kStampDrop);
                    walled[q] = 0;
                }
            });
        }
    }

    Level L;
    L.nx = nx;
    L.ny = ny;
    L.cls.assign(n, kFree);
    L.val.assign(n, 0.0f);
    L.ub.assign(n, inf);
    L.d.assign(n, 0.0f);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const size_t q = (size_t)j * nx + i;
            const bool edge = i < 2 || j < 2 || i >= nx - 2 || j >= ny - 2;
            if (edge) {
                L.cls[q] = kFixed;
                L.val[q] = L.d[q] = stamped[q] - nat[q];
            } else if (key[q] < inf) {
                L.cls[q] = walled[q] ? kWalled : kFixed;
                L.val[q] = L.d[q] = fixz[q] - nat[q];
            } else if (ub[q] < inf) {
                L.ub[q] = ub[q] - nat[q];
            }
        }
    solve(L);

    site->d = std::move(L.d);
    site->keep.resize(n);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            const size_t q = (size_t)j * nx + i;
            const bool edge = i < 2 || j < 2 || i >= nx - 2 || j >= ny - 2;
            float k;
            if (edge) k = woods[q];
            else if (key[q] < inf || ub[q] < inf) k = 0.0f;
            else k = std::clamp(1.0f - std::abs(site->d[q]) * 0.6f, 0.0f, 1.0f);
            site->keep[q] = k;
        }
    return site;
}

}  // namespace rg
