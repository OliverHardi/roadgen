#include "noise.hpp"

#include <array>

namespace rg {
namespace {

const std::array<V2, 16> kGrad = [] {
    std::array<V2, 16> g{};
    for (int i = 0; i < 16; ++i) {
        double a = (i + 0.5) * (2.0 * M_PI / 16.0);
        g[i] = {std::cos(a), std::sin(a)};
    }
    return g;
}();

inline double fade(double t) { return t * t * t * (t * (t * 6 - 15) + 10); }

// Rotate and scale by 2 between octaves so lattice artifacts don't line up.
inline void nextOctave(double& x, double& y) {
    double nx = 1.6 * x - 1.2 * y + 17.31;
    double ny = 1.2 * x + 1.6 * y - 9.13;
    x = nx;
    y = ny;
}

}  // namespace

double gradientNoise(double x, double y, uint64_t seed) {
    double fx = std::floor(x), fy = std::floor(y);
    int64_t ix = (int64_t)fx, iy = (int64_t)fy;
    double tx = x - fx, ty = y - fy;
    auto g = [&](int64_t cx, int64_t cy, double dx, double dy) {
        const V2& v = kGrad[hashCell(cx, cy, seed) & 15];
        return v.x * dx + v.y * dy;
    };
    double n00 = g(ix, iy, tx, ty);
    double n10 = g(ix + 1, iy, tx - 1, ty);
    double n01 = g(ix, iy + 1, tx, ty - 1);
    double n11 = g(ix + 1, iy + 1, tx - 1, ty - 1);
    double u = fade(tx), v = fade(ty);
    return 1.41 * lerp(lerp(n00, n10, u), lerp(n01, n11, u), v);
}

double fbm(double x, double y, uint64_t seed, int octaves) {
    double sum = 0, amp = 1, norm = 0;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * gradientNoise(x, y, hashCombine(seed, (uint64_t)i));
        norm += amp;
        amp *= 0.5;
        nextOctave(x, y);
    }
    return sum / norm;
}

double ridged(double x, double y, uint64_t seed, int octaves) {
    double sum = 0, amp = 0.5, norm = 0, weight = 1;
    for (int i = 0; i < octaves; ++i) {
        double n = 1.0 - std::abs(gradientNoise(x, y, hashCombine(seed, (uint64_t)i)));
        n *= n;
        n *= weight;
        weight = std::clamp(n * 2.0, 0.0, 1.0);
        sum += n * amp;
        norm += amp;
        amp *= 0.5;
        nextOctave(x, y);
    }
    return sum / norm;
}

double Terrain::mountain(double x, double y) const {
    const uint64_t s = seed;
    const double wx = x + 6000.0 * fbm(x / 30000.0, y / 30000.0, hashCombine(s, 1), 3);
    const double wy = y + 6000.0 * fbm(x / 30000.0 + 7.31, y / 30000.0 - 3.17, hashCombine(s, 2), 3);
    const double cont = fbm(wx / 110000.0, wy / 110000.0, hashCombine(s, 3), 4);
    return smoothstep(-0.05, 0.35, fbm(wx / 50000.0, wy / 50000.0, hashCombine(s, 5), 3) + 0.3 * cont);
}

double Terrain::base(double x, double y) const { return base(x, y, nullptr, nullptr); }
double Terrain::base(double x, double y, Slow* out, const Slow* in) const {
    const uint64_t s = seed;
    const TerrainParams& P = p;
    // Domain warp so features don't look like raw noise blobs.
    const double wx = x + (in ? in->dwx : 6000.0 * fbm(x / 30000.0, y / 30000.0, hashCombine(s, 1), 3));
    const double wy = y + (in ? in->dwy : 6000.0 * fbm(x / 30000.0 + 7.31, y / 30000.0 - 3.17, hashCombine(s, 2), 3));

    // Continental base: broad lowlands, plateaus, the odd lake or sea.
    const double cont = in ? in->cont : fbm(wx / 110000.0, wy / 110000.0, hashCombine(s, 3), 4);
    const double base = 190.0 + 620.0 * cont;

    // Where mountain ranges are allowed.
    const double mountain = in ? in->mountain : smoothstep(-0.05, 0.35, fbm(wx / 50000.0, wy / 50000.0, hashCombine(s, 5), 3) + 0.3 * cont);
    if (out) out->dwx = wx - x, out->dwy = wy - y, out->cont = cont, out->mountain = mountain;

    // Hills everywhere: big rolling ones plus sharper knolls on top.
    const double hills = fbm(wx / 4200.0, wy / 4200.0, hashCombine(s, 4), 5);
    const double knolls = 1.0 - std::abs(fbm(wx / 1500.0, wy / 1500.0, hashCombine(s, 9), 3));  // creased ridgelines
    double relief = hills * (140.0 + 320.0 * mountain) + (knolls - 0.6) * (45.0 + 90.0 * mountain);

    // Mountains: ridged noise, sharpened so peaks are steep and saddles broad.
    if (mountain > 0.0) {
        const double r = ridged(wx / 13000.0, wy / 13000.0, hashCombine(s, 6), 6);
        relief += mountain * (std::pow(r, 1.35) * 3000.0 - 250.0);
    }
    double h = base + P.relief * relief;

    // Winding valleys with flat floors, cut through hills and mountains alike:
    // natural corridors for roads, and gorges in the ranges.
    if (P.valleyDepth > 0.0f) {
        const double v = std::abs(fbm(wx / 24000.0 + 3.7, wy / 24000.0 - 1.9, hashCombine(s, 8), 4));
        const double wall = smoothstep(0.015, 0.13 + 0.05 * mountain, v);  // 0 on the floor, 1 outside
        const double floorH = base - 25.0 + 20.0 * hills;
        const double cut = (1.0 - wall) * P.valleyDepth;
        if (h > floorH) h = lerp(h, floorH, cut);
    }
    h += 6.0 * gradientNoise(x / 700.0, y / 700.0, hashCombine(s, 7));

    // Deeper oceans (and lakes): scale depths, leave the land alone.
    if (h < 0.0) h *= P.oceanDepth;
    return h;
}

namespace {
// The wilds and their channels, without the shore fade (pure noise: cheap).
double wildMask(const TerrainParams& p, uint64_t s, double x, double y) {
    const double w = fbm(x / p.wildScale, y / p.wildScale, hashCombine(s, 40), 3);  // ~[-0.6, 0.6]
    const double t = 0.55 - 1.1 * p.wildCoverage;  // coverage 0 -> nothing is wild, 1 -> everything
    const double wild = smoothstep(t - p.wildFade, t + p.wildFade, w);
    if (wild <= 0.0) return 0.0;
    // Channels: zero lines of a warped noise field, a connected web of winding lines.
    const double cx = x + 0.25 * p.channelScale * gradientNoise(x / p.channelScale * 0.7, y / p.channelScale * 0.7, hashCombine(s, 41));
    const double cy = y + 0.25 * p.channelScale * gradientNoise(x / p.channelScale * 0.7 + 3.3, y / p.channelScale * 0.7 - 7.1, hashCombine(s, 42));
    const double c = std::abs(fbm(cx / p.channelScale, cy / p.channelScale, hashCombine(s, 43), 2));
    return wild * smoothstep(p.channelWidth, p.channelWidth + p.channelFade, c);
}
}  // namespace

double Terrain::riverBase(double x, double y) const {
    const uint64_t ts = seed;
    const double wx = x + 6000.0 * fbm(x / 30000.0, y / 30000.0, hashCombine(ts, 1), 3);
    const double wy = y + 6000.0 * fbm(x / 30000.0 + 7.31, y / 30000.0 - 3.17, hashCombine(ts, 2), 3);
    const double cont = fbm(wx / 110000.0, wy / 110000.0, hashCombine(ts, 3), 4);
    const double mountain = smoothstep(-0.05, 0.35, fbm(wx / 50000.0, wy / 50000.0, hashCombine(ts, 5), 3) + 0.3 * cont);
    const double hills = fbm(wx / 4200.0, wy / 4200.0, hashCombine(ts, 4), 2);
    return 190.0 + 620.0 * cont + p.relief * 0.5 * hills * (140.0 + 320.0 * mountain) - 12.0;
}

Terrain::River Terrain::river(double x, double y, int layer) const {
    River r;
    const double sc = layer ? p.bigRiverScale : p.riverScale, width = layer ? p.bigRiverWidth : p.riverWidth;
    if (!p.rivers || sc <= 0.0 || width <= 0.0) return r;
    const uint64_t s = hashCombine(seed, layer ? 0xB16 : 0);
    // Meanders: the field is read through a warp of two octaves, broad bends
    // and tighter wiggles (3x the size for big rivers). Strong as it goes
    // without folding the field over itself (about 2 % of the land comes
    // near it: tight pinched bends, no knots).
    const double f = layer ? 3.0 : 1.0;
    const double ma = 1100.0 * f, ml = 2800.0 * f, wa = 120.0 * f, wl = 800.0 * f;
    auto warpX = [&](double x, double y) { return x + ma * gradientNoise(x / ml, y / ml, hashCombine(s, 70)) + wa * gradientNoise(x / wl, y / wl, hashCombine(s, 74)); };
    auto warpY = [&](double x, double y) { return y + ma * gradientNoise(x / ml + 4.7, y / ml - 1.3, hashCombine(s, 71)) + wa * gradientNoise(x / wl - 2.9, y / wl + 6.1, hashCombine(s, 75)); };
    const double mx = warpX(x, y), my = warpY(x, y);
    const uint64_t fs = hashCombine(s, 72);
    auto field = [&](double x, double y) { return fbm(warpX(x, y) / sc, warpY(x, y) / sc, fs, 3); };
    const double v = fbm(mx / sc, my / sc, fs, 3);
    const double av = std::abs(v);
    // Influence ends well before |v| = 0.2 (cheap rejection for most points).
    const double kv = smoothstep(0.2, 0.1, av);
    if (kv <= 0.0) return r;
    // Wetness: where the lines carry water, and how much.
    const uint64_t ts = seed;
    const double wx = x + 6000.0 * fbm(x / 30000.0, y / 30000.0, hashCombine(ts, 1), 3);
    const double wy = y + 6000.0 * fbm(x / 30000.0 + 7.31, y / 30000.0 - 3.17, hashCombine(ts, 2), 3);
    const double cont = fbm(wx / 110000.0, wy / 110000.0, hashCombine(ts, 3), 4);
    const double mountain = smoothstep(-0.05, 0.35, fbm(wx / 50000.0, wy / 50000.0, hashCombine(ts, 5), 3) + 0.3 * cont);
    const double wn = fbm(x / 45000.0, y / 45000.0, hashCombine(s, 73), 2);
    const double wet = smoothstep(layer ? -0.35 : -0.2, layer ? 0.1 : 0.25, wn) * (1.0 - smoothstep(0.05, 0.25, mountain));
    const double kw = smoothstep(0.0, 0.2, wet);
    if (kw <= 0.0) return r;
    // Distance from the line: |v| over its slope (one-sided differences).
    constexpr double e = 10.0;
    const double gx = (fbm((mx + e) / sc, my / sc, fs, 3) - v) / e;
    const double gy = (fbm(mx / sc, (my + e) / sc, fs, 3) - v) / e;
    r.d = av / std::max(std::hypot(gx, gy), 0.4 / sc);
    // (Nothing past 700 m from the channel.)
    const double kd = smoothstep(width * 0.5 + 700.0, width * 0.5 + 500.0, r.d);
    if (kd <= 0.0) return River{};
    // Width: at least a third of the widest away from the ends (which narrow
    // to nothing with the fade).
    r.hw = 0.5 * width * (0.35 + 0.65 * wet) * smoothstep(0.0, 0.3, wet);
    // The point on the centre line across from here: two Newton steps on the
    // field as the world has it (through the warp, which stretches it a lot),
    // so all of a cross-section finds the same point and the surface, set by
    // that point alone, lies level across the river.
    double cx = x, cy = y, fv = v, wgx = 0, wgy = 0;
    for (int it = 0; it < 2; ++it) {
        if (it) fv = field(cx, cy);
        wgx = (field(cx + e, cy) - fv) / e;
        wgy = (field(cx, cy + e) - fv) / e;
        const double g2 = std::max(wgx * wgx + wgy * wgy, 1e-12);
        const double gl = std::sqrt(g2);
        const double st = std::clamp(fv / gl, -(r.d + 50.0), r.d + 50.0);  // (no step past the river's reach)
        cx -= st * wgx / gl;
        cy -= st * wgy / gl;
    }
    {
        const double gl = std::max(std::hypot(wgx, wgy), 1e-9);
        r.tx = -wgy / gl;  // (along the line: which way is downstream is the surface's business)
        r.ty = wgx / gl;
    }
    // The surface: the continent's level plus part of the big hills (two
    // octaves), smooth along the river and level across it ...
    r.z = riverBase(cx, cy);
    // ... but never over the land by the river: under the lowest of the land
    // on its centre line there and just past both banks. The river is cut
    // into the land, never banked up above it.
    {
        const double gl = std::max(std::hypot(wgx, wgy), 1e-9);
        const double nx = wgx / gl, ny = wgy / gl, a = r.hw + 15.0;
        double low = shape(cx, cy, nullptr);
        low = std::min(low, shape(cx + nx * a, cy + ny * a, nullptr));
        low = std::min(low, shape(cx - nx * a, cy - ny * a, nullptr));
        r.z = std::min(r.z, low - 1.5);
    }
    // Never under the sea: towards the coast the river comes down to sea
    // level and its mouth opens level with the sea (were it lower, the sea
    // would flood its banks, which are cut down to just over its surface).
    r.z = std::max(r.z, waterLevel);
    r.k = kv * kw * kd;
    return r;
}

void Terrain::rivers(double x, double y, River out[2]) const {
    out[1] = river(x, y, 1);
    out[0] = river(x, y, 0);
    if (out[0].k > 0.0 && out[1].k > 0.0 && out[1].hw > 0.0) {
        const double close = smoothstep(out[1].hw + 600.0, out[1].hw + 100.0, out[1].d) * out[1].k;
        out[0].z = lerp(out[0].z, std::min(out[0].z, out[1].z), close);
    }
}

namespace {
// The water surface given the rivers at a point (see Terrain::water).
double waterOver(const Terrain::River* rs, double sea, double pad, double minWidth, V2* along = nullptr, bool* padding = nullptr) {
    double w = sea;
    if (along) *along = {0, 0};
    if (padding) *padding = false;
    for (int i = 0; i < 2; ++i) {
        const Terrain::River& r = rs[i];
        if (r.k <= 0.0 || r.hw <= 0.0 || 2.0 * r.hw < minWidth || r.d >= r.hw + pad) continue;
        // Flat out to the padding (the banks stand above it: rivers never
        // raise the ground), so the water's mesh stays level at its edges.
        if (r.z > w && along) *along = {r.tx, r.ty};
        if (r.z > w && padding) *padding = r.d > r.hw;
        w = std::max(w, r.z);
    }
    return w;
}
}  // namespace

double Terrain::water(double x, double y, double pad, double minWidth) const {
    if (!p.rivers) return waterLevel;
    River rs[2];
    rivers(x, y, rs);
    return waterOver(rs, waterLevel, pad, minWidth);
}

double Terrain::water(double x, double y, double pad, double minWidth, V2* along, bool* padding) const {
    *along = {0, 0};
    *padding = false;
    if (!p.rivers) return waterLevel;
    River rs[2];
    rivers(x, y, rs);
    return waterOver(rs, waterLevel, pad, minWidth, along, padding);
}

double Terrain::roadWater(double x, double y) const { return water(x, y, 0.0, kBridgeRiverWidth); }

namespace {
// One octave of gullies: stripes running along the slope (their phase varies
// across it), in cells with a randomly placed pivot each, blended between
// the neighbouring cells. Returns the value (~[-1, 1]) and its gradient (per
// cell unit). (px, py): unit vector across the slope.
struct Gully { double v, dx, dy; };
Gully gullies(double qx, double qy, double px, double py, uint64_t seed) {
    // Weights reach zero 1.5 cells from a pivot (so no seams where the block
    // of cells shifts): the 4x4 cells nearest the point hold every pivot that
    // near, and always one (its own cell's, under 1.42 away).
    const double fx = std::floor(qx), fy = std::floor(qy);
    const int i0 = qx - fx < 0.5 ? -2 : -1, j0 = qy - fy < 0.5 ? -2 : -1;
    double sv = 0, sx = 0, sy = 0, sw = 0;
    for (int j = j0; j < j0 + 4; ++j)
        for (int i = i0; i < i0 + 4; ++i) {
            const double cx = fx + i, cy = fy + j;
            const uint64_t h = hashCell((int64_t)cx, (int64_t)cy, seed);
            const double ox = qx - (cx + unitFromHash(h)), oy = qy - (cy + unitFromHash(mix64(h)));
            const double d2 = (ox * ox + oy * oy) / 2.25;
            if (d2 >= 1.0) continue;
            const double w = (1.0 - d2) * (1.0 - d2);
            const double ph = 2.0 * M_PI * (ox * px + oy * py);
            const double s = std::sin(ph);
            sv += std::cos(ph) * w;
            sx -= s * 2.0 * M_PI * px * w;
            sy -= s * 2.0 * M_PI * py * w;
            sw += w;
        }
    return {sv / sw, sx / sw, sy / sw};
}
}  // namespace

double Terrain::riverDepth(double hw, int layer) {
    // (The small rivers a fifth deeper for their width: they read better from
    // a distance.)
    return (2.0 + 0.12 * 2.0 * hw) * (layer == 0 ? 1.2 : 1.0);
}

double Terrain::riverMaxDepth() const {
    return std::max(riverDepth(0.5 * p.riverWidth, 0), riverDepth(0.5 * p.bigRiverWidth, 1));
}

double Terrain::sample(double x, double y, double* cs, double* rw) const {
    double h = eroded(x, y, cs);
    if (!p.rivers) {
        if (rw) *rw = waterLevel;
        return h;
    }
    // The deepest a channel's bed goes under the sea (rivers' surfaces are
    // never below it): deeper sea floor is left alone. Above that, a mouth's
    // channel runs on out across the shelf until the shelf is deeper.
    const double deepest = waterLevel - riverMaxDepth() - 0.5;
    if (!rw && h <= deepest) return h;
    // Big rivers first, then the small ones cut into that. Only ever down.
    River rs[2];
    rivers(x, y, rs);
    if (rw) *rw = waterOver(rs, waterLevel, 0.0, kBridgeRiverWidth);
    if (h <= deepest) return h;
    for (int layer = 1; layer >= 0; --layer) {
        const River& r = rs[layer];
        if (r.k <= 0.0 || r.hw <= 0.0) continue;
        // The bed in the channel (rising to a bank 0.8 m over the water),
        // then the land blended down to that bank, over a wider band the
        // further it has to go.
        const double depth = riverDepth(r.hw, layer), bank = r.z + 0.8;
        double g;
        if (r.d < r.hw) {
            const double u2 = (r.d / r.hw) * (r.d / r.hw);
            g = r.z - depth * (1.0 - u2 * u2) + 0.8 * u2 * u2 * u2;
        } else {
            const double band = std::max(60.0, 2.5 * std::abs(h - bank));
            g = lerp(bank, h, smoothstep(0.0, band, r.d - r.hw));
        }
        h = std::min(h, lerp(h, g, r.k));
    }
    return h;
}

double Terrain::eroded(double x, double y, double* cs) const {
    Slow slow;
    const double h = shape(x, y, cs, &slow, nullptr);
    if (p.erosionStrength <= 0.0f || p.erosionOctaves <= 0 || h <= waterLevel + 2.0) return h;
    // The slope here (over a few m: the gullies are much bigger; the parts
    // that change over km taken from here).
    constexpr double e = 15.0;
    double gx = (shape(x + e, y, nullptr, nullptr, &slow) - h) / e;
    double gy = (shape(x, y + e, nullptr, nullptr, &slow) - h) / e;
    const double slope = std::hypot(gx, gy);
    // Steep faces only (none on hills' moderate slopes, the flat or by the water).
    const double fade = smoothstep(0.2, 0.6, slope) * smoothstep(waterLevel + 2.0, waterLevel + 30.0, h);
    if (fade <= 0.0) return h;
    double cell = p.erosionScale, sum = 0.0;
    // Gully depth grows with the slope and the gully's size.
    double amp = p.erosionStrength * 0.5 * std::min(slope, 0.8) * cell * fade;
    for (int o = 0; o < p.erosionOctaves; ++o) {
        const double len = std::hypot(gx, gy);
        if (len < 1e-6) break;
        const Gully g = gullies(x / cell, y / cell, -gy / len, gx / len, hashCombine(seed, 60 + (uint64_t)o));
        sum += amp * g.v;
        // The next, finer gullies run down this octave's slopes: they branch.
        gx += amp * g.dx / cell;
        gy += amp * g.dy / cell;
        cell *= 0.5;
        amp *= 0.5;
    }
    return h + sum;
}

double Terrain::shape(double x, double y, double* cs) const { return shape(x, y, cs, nullptr, nullptr); }
double Terrain::shape(double x, double y, double* cs, Slow* out, const Slow* in) const {
    const double b = base(x, y, out, in);
    if (cs) *cs = 0.0;
    if (out) out->wild = -1.0;  // (not computed)
    if (b <= waterLevel + 2.0) return b;
    double m = smoothstep(waterLevel + 2.0, waterLevel + p.shoreFade, b);
    if (m > 0.0) {
        const double w = in && in->wild >= 0.0 ? in->wild : wildMask(p, seed, x, y);
        if (out) out->wild = w;
        m *= w;
    }
    if (cs) *cs = m;
    if (m <= 0.0) return b;
    const uint64_t s = seed;
    // Warped like the base so the hills don't line up with the noise lattice.
    const bool warpIn = in && in->wild >= 0.0;
    const double wx = x + (warpIn ? in->sdx : 600.0 * gradientNoise(x / 3000.0, y / 3000.0, hashCombine(s, 30)));
    const double wy = y + (warpIn ? in->sdy : 600.0 * gradientNoise(x / 3000.0 + 5.1, y / 3000.0 - 2.3, hashCombine(s, 31)));
    if (out) out->sdx = wx - x, out->sdy = wy - y;
    double ov = 0.0;
    for (int o = 0; o < 2; ++o) {
        if (p.overlayHeight[o] == 0.0f || p.overlayScale[o] <= 0.0f) continue;
        double n = gradientNoise(wx / p.overlayScale[o], wy / p.overlayScale[o], hashCombine(s, 20 + (uint64_t)o));
        if (p.overlayRidged) n = 1.0 - 2.0 * std::abs(n);  // sharp crests, round hollows
        ov += p.overlayHeight[o] * n;
    }
    ov *= m;
    // Hollows never dig below the water: the hills make no new lakes.
    ov = std::max(ov, -0.7 * (b - waterLevel - 2.0));
    return b + ov;
}

double Terrain::height(double x, double y) const { return sample(x, y, nullptr); }

double Terrain::countryside(double x, double y) const {
    double cs;
    sample(x, y, &cs);
    return cs;
}

}  // namespace rg
