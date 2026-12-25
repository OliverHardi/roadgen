#include "props.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "lanes.hpp"
#include "noise.hpp"
#include "router.hpp"
#include "signs.hpp"
#include "surface.hpp"

namespace rg {

namespace {

constexpr double kPi = 3.14159265358979323846;

// A channelizer drum: a wide orange barrel, slightly tapered, ribbed at its
// bands (orange and white, two white), on a black ballast ring; a domed top.
Prop drum(double x, double y, double z, double yaw) {
    Prop p;
    p.x = x, p.y = y, p.z = z, p.yaw = yaw;
    Builder B{p.verts, 0, 0};
    const uint32_t orange = col(232, 92, 22), white = col(236, 236, 230), black = col(28, 28, 30);
    constexpr int N = 16;
    auto ring = [&](double ra, double za, double rb, double zb, uint32_t c) {
        for (int k = 0; k < N; ++k) {
            const double a0 = 2 * kPi * k / N, a1 = 2 * kPi * (k + 1) / N;
            B.quad({ra * std::cos(a0), ra * std::sin(a0), za}, {ra * std::cos(a1), ra * std::sin(a1), za}, {rb * std::cos(a1), rb * std::sin(a1), zb},
                   {rb * std::cos(a0), rb * std::sin(a0), zb}, c);
        }
    };
    // The ballast ring (a tyre round its foot).
    ring(0.37, 0.0, 0.38, 0.04, black);
    ring(0.38, 0.04, 0.35, 0.09, black);
    ring(0.35, 0.09, 0.29, 0.10, black);
    // The barrel: bands from the bottom (orange, white, orange, white, orange), a lip at each change.
    auto rad = [](double z) { return 0.29 - 0.04 * (z - 0.10) / 0.82; };
    const double cuts[] = {0.10, 0.36, 0.50, 0.62, 0.76, 0.92};
    for (int b = 0; b < 5; ++b) {
        const double za = cuts[b], zb = cuts[b + 1], lip = 0.012;
        const uint32_t c = b == 1 || b == 3 ? white : orange;
        ring(rad(za), za, rad(za) + lip, za + 0.015, c);
        ring(rad(za) + lip, za + 0.015, rad(zb) + lip, zb - 0.015, c);
        ring(rad(zb) + lip, zb - 0.015, rad(zb), zb, c);
    }
    // The top: a shallow dome to a flat, a handle across it.
    ring(rad(0.92), 0.92, 0.20, 0.97, orange);
    ring(0.20, 0.97, 0.08, 0.99, orange);
    for (int k = 0; k < N; ++k) {
        const double a0 = 2 * kPi * k / N, a1 = 2 * kPi * (k + 1) / N;
        B.tri({0, 0, 0.99}, {0.08 * std::cos(a0), 0.08 * std::sin(a0), 0.99}, {0.08 * std::cos(a1), 0.08 * std::sin(a1), 0.99}, orange);
    }
    const P3 h[8] = {{-0.12, -0.02, 0.99}, {0.12, -0.02, 0.99}, {0.12, 0.02, 0.99}, {-0.12, 0.02, 0.99},
                     {-0.10, -0.02, 1.05}, {0.10, -0.02, 1.05}, {0.10, 0.02, 1.05}, {-0.10, 0.02, 1.05}};
    B.quad(h[0], h[1], h[5], h[4], orange), B.quad(h[2], h[3], h[7], h[6], orange), B.quad(h[4], h[5], h[6], h[7], orange);
    B.quad(h[1], h[2], h[6], h[5], orange), B.quad(h[3], h[0], h[4], h[7], orange);
    // (the ring heavy: ballast; the barrel light)
    p.boxes.push_back({{0, 0, 0.05f}, {0.35f, 0.35f, 0.05f}, 9.0f});
    p.boxes.push_back({{0, 0, 0.53f}, {0.27f, 0.27f, 0.43f}, 4.0f});
    p.base = 0;
    return p;
}

// A lane separator (a flexible delineator post): white, a slim tube on a
// round domed base, two reflective bands near its top.
Prop separator(double x, double y, double z, double yaw) {
    Prop p;
    p.x = x, p.y = y, p.z = z, p.yaw = yaw;
    Builder B{p.verts, 0, 0};
    const uint32_t white = col(232, 233, 230), band = col(196, 202, 210), base = col(222, 223, 220);
    constexpr int N = 12;
    auto ring = [&](double ra, double za, double rb, double zb, uint32_t c) {
        for (int k = 0; k < N; ++k) {
            const double a0 = 2 * kPi * k / N, a1 = 2 * kPi * (k + 1) / N;
            B.quad({ra * std::cos(a0), ra * std::sin(a0), za}, {ra * std::cos(a1), ra * std::sin(a1), za}, {rb * std::cos(a1), rb * std::sin(a1), zb},
                   {rb * std::cos(a0), rb * std::sin(a0), zb}, c);
        }
    };
    // The base: a low dome, flat on top round the tube.
    ring(0.15, 0.0, 0.14, 0.03, base);
    ring(0.14, 0.03, 0.10, 0.07, base);
    ring(0.10, 0.07, 0.045, 0.085, base);
    // The tube, its bands, a flat cap.
    const double r = 0.04, cuts[] = {0.085, 0.86, 0.95, 0.98, 1.07, 1.12};
    for (int b = 0; b < 5; ++b) ring(r, cuts[b], r, cuts[b + 1], b == 1 || b == 3 ? band : white);
    for (int k = 0; k < N; ++k) {
        const double a0 = 2 * kPi * k / N, a1 = 2 * kPi * (k + 1) / N;
        B.tri({0, 0, 1.12}, {r * std::cos(a0), r * std::sin(a0), 1.12}, {r * std::cos(a1), r * std::sin(a1), 1.12}, white);
    }
    p.boxes.push_back({{0, 0, 0.04f}, {0.13f, 0.13f, 0.04f}, 3.0f});
    p.boxes.push_back({{0, 0, 0.6f}, {0.04f, 0.04f, 0.52f}, 1.0f});
    p.base = 0;
    return p;
}

}  // namespace

void buildCones(const Road& r, uint64_t seed, const std::vector<std::pair<double, double>>& ranges, const std::vector<GoreSpan>& spans,
                const std::vector<Gore>& gores, const std::vector<double>& mouths, std::vector<Prop>& out) {
    if (r.pts.size() < 2) return;
    const double sMax = (r.pts.size() - 1) * r.step;
    auto kindAt = [&](double s) { return r.kind[std::min(r.pts.size() - 1, (size_t)std::max(0.0, std::floor(s / r.step + 0.5)))]; };
    auto drawn = [&](double s) {
        for (auto [a, b] : ranges)
            if (s > a + 2.0 && s < b - 2.0) return true;
        return false;
    };
    // Exit gores (the ramp leaving: its stations rise away from the tip): a
    // row down the painted gore's middle, every 5 m from where it's 0.7 m
    // wide, while its lines are still apart less than 4 m.
    if (r.isRamp)
        for (const Gore& g : gores) {
            if (g.a != &r || g.yellow || g.aEnd <= g.aTip) continue;
            const std::vector<GoreStep> st = goreSteps(g, 1.0);
            int n = 0;
            double last = -1e9;
            for (size_t k = 0; k < st.size() && n < 10; ++k) {
                const GoreStep& q = st[k];
                if (q.gap < 1.2) continue;
                if (q.gap > 4.0) break;
                if (k - last < 5) continue;
                last = (double)k;
                out.push_back(drum(0.5 * (q.ax + q.bx), 0.5 * (q.ay + q.by), 0.5 * (q.az + q.bz), std::atan2(q.ny, q.nx)));
                ++n;
            }
        }
    // Separators (white delineator posts) reinforcing a double yellow centre
    // line (a multi-lane undivided highway's, where passing over it is
    // barred): per 800 m, two in five times, 120-270 m of them 5 m apart.
    if (r.isRamp || r.roadClass == kFreeway || r.xs.unmarked || !r.xs.traffic(1) || r.xs.divided()) return;
    auto doubleYellow = [&](double s) {
        for (size_t i = 0; i < r.xs.side[0].size(); ++i)
            if (r.xs.marking(0, i, s) == Marking::CentreDouble) return true;
        return false;
    };
    for (int64_t blk = 0; blk * 800.0 < sMax; ++blk) {
        const uint64_t h = hashCombine(seed, 0xC0E5ull + (uint64_t)blk);
        if (h % 100 >= 40) continue;
        const double s0 = blk * 800.0 + 100.0 + (double)((h >> 8) % 400), s1 = s0 + 120.0 + (double)((h >> 24) % 150);
        for (double s = s0; s <= std::min(s1, sMax); s += 5.0) {
            if (!drawn(s) || kindAt(s) == kTunnel || r.xs.median(s) > 0.01) continue;
            if (r.xs.lanesAt(0, s) < 1 || r.xs.lanesAt(1, s) < 1 || !doubleYellow(s)) continue;
            bool clear = true;
            for (double m : mouths) clear = clear && std::abs(s - m) > 60.0;
            for (const GoreSpan& g : spans) clear = clear && (s < g.s0 - 20.0 || s > g.s1 + 20.0);
            for (auto [a, b] : r.xs.unmarkedSpans) clear = clear && (s < a - 10.0 || s > b + 10.0);
            if (!clear) continue;
            const Sta q = staAt(r, s);
            out.push_back(separator(q.p.x, q.p.y, q.z, std::atan2(q.n.y, q.n.x)));
        }
    }
}

void standingFrame(const Prop& p, double R[9]) {
    const double c = std::cos(p.yaw), s = std::sin(p.yaw);
    const double M[9] = {c, -s, 0, s, c, 0, 0, 0, 1};
    std::memcpy(R, M, sizeof M);
}

void placeProp(const Prop& p, const double R[9], double fx, double fy, double fz, double ox, double oy, std::vector<uint8_t>& verts,
               std::vector<uint8_t>& panels) {
    auto put = [&](const float l[3], float o[3]) {
        o[0] = (float)(fx - ox + R[0] * l[0] + R[1] * l[1] + R[2] * l[2]);
        o[1] = (float)(fy - oy + R[3] * l[0] + R[4] * l[1] + R[5] * l[2]);
        o[2] = (float)(fz + R[6] * l[0] + R[7] * l[1] + R[8] * l[2]);
    };
    size_t k = verts.size();
    verts.insert(verts.end(), p.verts.begin(), p.verts.end());
    for (; k + kVtxBytes <= verts.size(); k += kVtxBytes) {
        float l[3], o[3];
        std::memcpy(l, verts.data() + k, 12);
        put(l, o);
        std::memcpy(verts.data() + k, o, 12);
    }
    k = panels.size();
    panels.insert(panels.end(), p.panels.begin(), p.panels.end());
    for (; k + sizeof(SignVtx) <= panels.size(); k += sizeof(SignVtx)) {
        SignVtx v;
        std::memcpy(&v, panels.data() + k, sizeof v);
        const float l[3] = {v.x, v.y, v.z};
        float o[3];
        put(l, o);
        v.x = o[0], v.y = o[1], v.z = o[2];
        const double n[3] = {v.nx / 127.0, v.ny / 127.0, v.nz / 127.0};
        v.nx = (int8_t)std::lround(127 * (R[0] * n[0] + R[1] * n[1] + R[2] * n[2]));
        v.ny = (int8_t)std::lround(127 * (R[3] * n[0] + R[4] * n[1] + R[5] * n[2]));
        v.nz = (int8_t)std::lround(127 * (R[6] * n[0] + R[7] * n[1] + R[8] * n[2]));
        std::memcpy(panels.data() + k, &v, sizeof v);
    }
}

}  // namespace rg
