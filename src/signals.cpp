#include "signals.hpp"

#include <algorithm>
#include <cmath>
#include <imgui.h>

#include <cstdio>
#include <cstring>
#include <sstream>

namespace rg {

namespace {

struct V3 {
    double x = 0, y = 0, z = 0;
    V3 operator+(V3 o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(V3 o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(double s) const { return {x * s, y * s, z * s}; }
};
V3 cross3(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 norm3(V3 a) {
    const double l = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    return l > 0 ? a * (1.0 / l) : V3{0, 0, 1};
}
P3 p3(V3 a) { return {a.x, a.y, a.z}; }
V3 v3(V2 p, double z) { return {p.x, p.y, z}; }

// Sizes (m).
constexpr double kArmClear = 6.3;    // the arm over the road
constexpr double kHousingW = 0.2, kHousingH = 0.53, kHousingD = 0.13;  // half sizes
constexpr double kLensR = 0.15, kLensStep = 0.355;
constexpr double kPlateW = 0.33, kPlateH = 0.65, kBorder = 0.05;      // half sizes; the yellow edge

// An n-sided tube from a to b, radius ra to rb (open ends; a cap at b).
void tube(Builder& B, V3 a, V3 b, double ra, double rb, int n, uint32_t c) {
    const V3 ax = norm3(b - a);
    const V3 u = norm3(cross3(ax, std::abs(ax.z) < 0.9 ? V3{0, 0, 1} : V3{1, 0, 0})), v = cross3(ax, u);
    for (int k = 0; k < n; ++k) {
        const double a0 = 6.283185307 * k / n, a1 = 6.283185307 * (k + 1) / n;
        const V3 d0 = u * std::cos(a0) + v * std::sin(a0), d1 = u * std::cos(a1) + v * std::sin(a1);
        B.quad(p3(a + d0 * ra), p3(a + d1 * ra), p3(b + d1 * rb), p3(b + d0 * rb), c);
        B.tri(p3(b), p3(b + d0 * rb), p3(b + d1 * rb), c);
    }
}

// A box about c along f (facing), r (right), z, half sizes hf, hr, hz.
void box(Builder& B, V3 c, V3 f, V3 r, double hf, double hr, double hz, uint32_t col) {
    const V3 z{0, 0, 1};
    auto P = [&](int i, int j, int k) { return p3(c + f * (i * hf) + r * (j * hr) + z * (k * hz)); };
    B.quad(P(1, -1, -1), P(1, 1, -1), P(1, 1, 1), P(1, -1, 1), col);        // front
    B.quad(P(-1, -1, -1), P(-1, -1, 1), P(-1, 1, 1), P(-1, 1, -1), col);    // back
    B.quad(P(-1, -1, 1), P(1, -1, 1), P(1, 1, 1), P(-1, 1, 1), col);        // top
    B.quad(P(-1, -1, -1), P(-1, 1, -1), P(1, 1, -1), P(1, -1, -1), col);    // bottom
    B.quad(P(-1, -1, -1), P(1, -1, -1), P(1, -1, 1), P(-1, -1, 1), col);    // left
    B.quad(P(-1, 1, -1), P(-1, 1, 1), P(1, 1, 1), P(1, 1, -1), col);        // right
}

// A flat rectangle in the r-z plane at c.
void plate(Builder& B, V3 c, V3 r, double hr, double hz, uint32_t col) {
    const V3 z{0, 0, 1};
    B.quad(p3(c - r * hr - z * hz), p3(c + r * hr - z * hz), p3(c + r * hr + z * hz), p3(c - r * hr + z * hz), col);
}

// A disc facing f at c.
void disc(Builder& B, V3 c, V3 r, double rad, int n, uint32_t col) {
    const V3 z{0, 0, 1};
    for (int k = 0; k < n; ++k) {
        const double a0 = 6.283185307 * k / n, a1 = 6.283185307 * (k + 1) / n;
        B.tri(p3(c), p3(c + (r * std::cos(a0) + z * std::sin(a0)) * rad), p3(c + (r * std::cos(a1) + z * std::sin(a1)) * rad), col);
    }
}

// A visor: the top half of a tube over a lens, from its face out along f.
void visor(Builder& B, V3 c, V3 f, V3 r, double rad, double len, uint32_t col) {
    const V3 z{0, 0, 1};
    constexpr int n = 6;
    for (int k = 0; k < n; ++k) {
        const double a0 = 3.14159265 * k / n, a1 = 3.14159265 * (k + 1) / n;  // (from the right round over the top to the left)
        const V3 d0 = (r * std::cos(a0) + z * std::sin(a0)) * rad, d1 = (r * std::cos(a1) + z * std::sin(a1)) * rad;
        B.quad(p3(c + d0), p3(c + d1), p3(c + d1 + f * len), p3(c + d0 + f * len), col);
    }
}

// Where the ray o + t s (s >= 0) last leaves the closed polygon (-1: never meets it).
double farEdge(const std::vector<V2>& poly, V2 o, V2 t) {
    double best = -1;
    for (size_t i = 0; i < poly.size(); ++i) {
        const V2 a = poly[i], b = poly[(i + 1) % poly.size()], e = b - a;
        const double d = cross(t, e);
        if (std::abs(d) < 1e-12) continue;
        const double s = cross(a - o, e) / d, u = cross(a - o, t) / d;
        if (s >= 0 && u >= 0 && u <= 1) best = std::max(best, s);
    }
    return best;
}

bool insidePoly(const std::vector<V2>& poly, V2 p) {
    bool in = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
        if ((poly[i].y > p.y) != (poly[j].y > p.y) &&
            p.x < (poly[j].x - poly[i].x) * (p.y - poly[i].y) / (poly[j].y - poly[i].y) + poly[i].x)
            in = !in;
    return in;
}

// On the junction's pavement or any leg's (its first 40 m, taken as straight), with a margin.
bool onPavement(const Intersection& ix, V2 p) {
    if (insidePoly(ix.outline, p)) return true;
    for (const IxLegGeom& h : ix.legs) {
        const double a = dot(p - h.mouth, h.dir), l = dot(p - h.mouth, perp(h.dir));
        if (a > -1.0 && a < 40.0 && l > h.edgeR - 1.2 && l < h.edgeL + 1.2) return true;
    }
    return false;
}

void lampQuad(std::vector<uint8_t>& out, const Builder& B, V3 c, V3 r, int color, int group, uint8_t offset) {
    LampVtx v{};
    v.x = (float)(c.x - B.ox), v.y = (float)(c.y - B.oy), v.z = (float)c.z;
    v.rx = (int8_t)std::lround(r.x * 127), v.ry = (int8_t)std::lround(r.y * 127), v.rz = 0;
    v.color = (uint8_t)color, v.group = (uint8_t)group, v.offset = offset;
    const int corners[6] = {0, 1, 3, 0, 3, 2};
    for (int k : corners) {
        v.corner = (int8_t)k;
        const size_t n = out.size();
        out.resize(n + sizeof v);
        std::memcpy(out.data() + n, &v, sizeof v);
    }
}

}  // namespace

SignalAspect signalState(const SignalParams& p, int group, double t) {
    const double cyc = std::max(1.0, p.cycle());
    double u = std::fmod(t, cyc);
    if (u < 0) u += cyc;
    if (group) u -= p.greenMajor + p.amber + p.allRed;
    const double g = group ? p.greenMinor : p.greenMajor;
    if (u >= 0 && u < g) return kSigGreen;
    if (u >= g && u < g + p.amber) return kSigAmber;
    return kSigRed;
}

uint8_t signalOffset(const Intersection& ix) {
    uint64_t h = (uint64_t)std::llround(ix.pos.x * 7.0) * 0x9E3779B97F4A7C15ull ^ (uint64_t)std::llround(ix.pos.y * 13.0) * 0xC2B2AE3D27D4EB4Full;
    h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
    return (uint8_t)(h & 255);
}

int signalGroup(const Intersection& ix, size_t leg) {
    size_t majors = 0;
    for (const IxLegGeom& g : ix.legs) majors += g.major;
    if (majors > 0 && majors < ix.legs.size()) return ix.legs[leg].major ? 0 : 1;
    // (None or all major: the first leg and the one across from it, then the rest.)
    if (leg == 0) return 0;
    return dot(ix.legs[leg].dir, ix.legs[0].dir) < -0.7 ? 0 : 1;
}

void buildSignals(const Intersection& ix, const Stamp& st, Builder& B, std::vector<uint8_t>& lamps) {
    if (ix.control != kCtlSignals || ix.family == kIxRoundabout || ix.outline.size() < 3) return;
    const uint32_t steel = col(138, 140, 138), concrete = col(160, 158, 150), black = col(22, 23, 22), yellow = col(220, 180, 30);
    const uint32_t dark[3] = {col(70, 10, 8), col(80, 52, 8), col(8, 56, 40)};
    const uint8_t offset = signalOffset(ix);
    const V3 Z{0, 0, 1};
    for (size_t li = 0; li < ix.legs.size(); ++li) {
        const IxLegGeom& g = ix.legs[li];
        if (!g.stop) continue;
        // The approach's lanes (lateral, in the leg's frame: + is the inbound side).
        const double lo = g.oneWay == 1 ? g.laneR : g.inner, hi = g.laneL;
        if (hi - lo < 1.0) continue;
        const V2 t = g.dir * -1.0, left = perp(g.dir);
        // The far edge, as this approach's traffic sees it: past the crossing
        // roads' far paved edges (else the junction's own far edge).
        const V2 o = g.at(0.5 * (lo + hi));
        double D = -1;
        for (const IxLegGeom& h : ix.legs) {
            if (&h == &g || std::abs(dot(h.dir, t)) > 0.7) continue;
            const double d = cross(t, h.dir);
            for (double e : {(double)h.edgeL, (double)h.edgeR}) D = std::max(D, cross(h.at(e) - o, h.dir) / d);
        }
        const double padFar = farEdge(ix.outline, o, t);
        if (D <= 0 || (padFar > 0 && D > padFar)) D = padFar;
        if (D <= 0) continue;
        auto at = [&](double lat, double along) { return g.at(lat) + t * along; };
        // The pole: past the far edge, right of the lanes, off all pavement
        // (round the corner's curb return), as near the corner as there's room.
        // (On a deck: on it, just inside its barrier at the outline.)
        auto room = [&](V2 p) {
            if (!st.deck) return !onPavement(ix, p);
            if (!insidePoly(ix.outline, p)) return false;
            double dE = 1e30;
            for (size_t i = 0, k = ix.outline.size() - 1; i < ix.outline.size(); k = i++) dE = std::min(dE, distToSegment(p, ix.outline[k], ix.outline[i]));
            return dE > 0.75 && dE < 1.3;
        };
        double pl = 0, pa = 0, best = 1e30;
        const double from = st.deck ? -4.0 : 0.0;
        for (double el = from; el <= 12.0; el += 0.5)
            for (double ea = from; ea <= 12.0; ea += 0.5) {
                const double cost = std::abs(el) + 0.7 * std::abs(ea);
                if (cost < best && room(at(g.edgeL + 1.0 + el, D + 1.0 + ea))) best = cost, pl = g.edgeL + 1.0 + el, pa = D + 1.0 + ea;
            }
        const bool found = best < 1e29;
        if (!found) continue;
        const V2 pole = at(pl, pa);
        // The heads: one over each lane (two at least), facing the traffic.
        const double laneW = g.wLeft > 0.5 ? 2.0 * g.wLeft : 3.6;
        const int lanes = std::max(1, (int)std::lround((hi - lo) / laneW));
        const int n = std::max(2, std::min(lanes, 4));
        double zArm = -1e30;
        for (int k = 0; k < n; ++k) zArm = std::max(zArm, padHeight(st, at(lo + (hi - lo) * (k + 0.5) / n, pa)) + kArmClear);
        const double zBase = padHeight(st, pole);
        if (zArm - zBase < 4.0 || zArm - zBase > 12.0) zArm = zBase + kArmClear;
        const V3 f = v3(g.dir, 0), r = v3(left * -1.0, 0);  // (r: the traffic's right, seen facing the head: its left)
        // Footing, pole, arm.
        box(B, v3(pole, zBase - 0.05), f, v3(left, 0), 0.35, 0.35, 0.3, concrete);
        tube(B, v3(pole, zBase - 0.3), v3(pole, zArm + 0.6), 0.16, 0.12, 8, steel);
        B.solid({pole.x, pole.y, zBase - 0.3}, {pole.x, pole.y, zBase - 0.3}, 0.7, 0.55);           // (solid: the footing,
        B.solid({pole.x, pole.y, zBase - 0.3}, {pole.x, pole.y, zBase - 0.3}, 0.3, zArm + 0.9 - zBase);  //  the pole)
        const double armEnd = lo + (hi - lo) * 0.5 / n - 0.5;
        tube(B, v3(pole, zArm), v3(at(armEnd, pa), zArm + 0.15), 0.1, 0.055, 6, steel);
        for (int k = 0; k < n; ++k) {
            const double lat = lo + (hi - lo) * (k + 0.5) / n;
            const V2 hp = at(lat, pa);
            const double zTop = zArm + 0.15 * (pl - lat) / std::max(1e-6, pl - armEnd);  // (under the rising arm)
            const V3 c = v3(hp, zTop - 0.2 - kHousingH);
            box(B, v3(hp, zTop - 0.1), f, r, 0.04, 0.04, 0.1, black);  // hanger
            box(B, c, f, r, kHousingD, kHousingW, kHousingH, black);
            // Backplate: yellow edge, black inside (both faces).
            plate(B, c - f * 0.01, r, kPlateW, kPlateH, yellow);
            plate(B, c - f * 0.005, r, kPlateW - kBorder, kPlateH - kBorder, black);
            plate(B, c - f * 0.015, r, kPlateW, kPlateH, black);
            for (int L = 0; L < 3; ++L) {  // red on top
                const V3 lc = c + f * (kHousingD + 0.002) + Z * (kLensStep * (1 - L));
                disc(B, lc, r, kLensR, 12, dark[L]);
                visor(B, lc, f, r, kLensR + 0.02, 0.22, black);
                lampQuad(lamps, B, lc + f * 0.004, r, L, signalGroup(ix, li), offset);
            }
        }
    }
}

void signalsUi(SignalParams& p) {
    if (!ImGui::CollapsingHeader("Traffic signals")) return;
    ImGui::PushID("signals");
    ImGui::Checkbox("lit", &p.on);
    ImGui::SliderFloat("intensity", &p.intensity, 0.0f, 200.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("least size (px)", &p.minPixels, 0.0f, 4.0f, "%.2f");
    ImGui::SliderFloat("major road green (s)", &p.greenMajor, 2.0f, 90.0f, "%.0f");
    ImGui::SliderFloat("minor road green (s)", &p.greenMinor, 2.0f, 90.0f, "%.0f");
    ImGui::SliderFloat("amber (s)", &p.amber, 1.0f, 8.0f, "%.1f");
    ImGui::SliderFloat("all red (s)", &p.allRed, 0.0f, 6.0f, "%.1f");
    ImGui::SliderFloat("clock shift (s)", &p.timeShift, 0.0f, (float)p.cycle(), "%.1f");
    ImGui::PopID();
}

bool setSignals(SignalParams& p, const std::string& spec) {
    struct F { const char* n; float* f; bool* b; };
    const F fs[] = {{"on", nullptr, &p.on},          {"intensity", &p.intensity, nullptr}, {"minPixels", &p.minPixels, nullptr},
                    {"greenMajor", &p.greenMajor, nullptr}, {"greenMinor", &p.greenMinor, nullptr}, {"amber", &p.amber, nullptr},
                    {"allRed", &p.allRed, nullptr},  {"time", &p.timeShift, nullptr}};
    std::stringstream ss(spec);
    std::string kv;
    bool ok = true;
    while (std::getline(ss, kv, ',')) {
        const size_t e = kv.find('=');
        if (e == std::string::npos) { ok = false; continue; }
        const std::string k = kv.substr(0, e);
        const double v = std::atof(kv.c_str() + e + 1);
        bool found = false;
        for (const F& f : fs)
            if (k == f.n) {
                if (f.f) *f.f = (float)v;
                else *f.b = v != 0;
                found = true;
            }
        if (!found) std::fprintf(stderr, "--signals: no setting '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

}  // namespace rg
