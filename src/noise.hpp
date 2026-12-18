#pragma once
// Layer 0: hashing, gradient noise and the terrain height function.
// Everything here is a pure function of (coordinates, seed), so any point of
// the world can be evaluated on demand from any thread.
#include "math.hpp"
#include "terrain_params.hpp"

namespace rg {

inline uint64_t mix64(uint64_t x) {  // splitmix64 finalizer
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline uint64_t hashCombine(uint64_t a, uint64_t b) {
    return mix64(a ^ (b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2)));
}
inline uint64_t hashCell(int64_t x, int64_t y, uint64_t seed) {
    return hashCombine(hashCombine(seed, (uint64_t)x), (uint64_t)y);
}
// Uniform double in [0, 1).
inline double unitFromHash(uint64_t h) { return (double)(h >> 11) * (1.0 / 9007199254740992.0); }

double gradientNoise(double x, double y, uint64_t seed);       // ~[-1, 1]
double fbm(double x, double y, uint64_t seed, int octaves);     // ~[-1, 1]
double ridged(double x, double y, uint64_t seed, int octaves);  // [0, 1]

// Rivers at least this wide are bridged; narrower streams are filled over
// (a culvert under the embankment).
constexpr double kBridgeRiverWidth = 12.0;

struct Terrain {
    uint64_t seed = 1;
    double waterLevel = 0.0;  // the sea (and lowland lakes)
    TerrainParams p;

    // The large-scale landscape: continents, hills, mountains, valleys, sea.
    double base(double x, double y) const;
    double base(V2 q) const { return base(q.x, q.y); }
    // How mountainous the base is here: 0 = no ranges .. 1 = full.
    double mountain(double x, double y) const;
    // The river at (x, y), if any (a pure function like the rest: no
    // network). d: distance from its centre line (m); hw: half width (0:
    // none); z: its surface; k: how much it shapes the ground (0..1).
    struct River { double d = 1e9, hw = 0, z = 0, k = 0, tx = 0, ty = 0; };  // (tx, ty): along the channel, either way
    // layer 0: rivers and streams, 1: the big rivers.
    River river(double x, double y, int layer) const;
    // Both layers, a small river's level easing down to a big one's where
    // they meet. out[0]: small, out[1]: big.
    void rivers(double x, double y, River out[2]) const;
    // A channel's depth under its surface at the centre, and the most of any.
    static double riverDepth(double hw, int layer);
    double riverMaxDepth() const;
    // The ground: base plus the countryside hills where the mask allows them.
    double height(double x, double y) const;  // meters
    double height(V2 q) const { return height(q.x, q.y); }
    // How much of the countryside hills are here: 0 = none (outside the wilds,
    // in a flat channel, near water) .. 1 = full.
    double countryside(double x, double y) const;
    // Height and countryside together (what the router wants); and, if
    // asked, roadWater there too, from the same river lookup.
    double sample(double x, double y, double* countrysideOut, double* roadWaterOut = nullptr) const;
    // The same before the rivers are carved in ...
    double eroded(double x, double y, double* countrysideOut) const;
    // ... and before the erosion filter.
    double shape(double x, double y, double* countrysideOut) const;
    // The parts of base and shape that change over kilometres (warps, the
    // continent, the mountain mask, the wild mask): taken from a point
    // nearby instead of computed (for the erosion's slope, a few m away).
    struct Slow { double dwx = 0, dwy = 0, cont = 0, mountain = 0, wild = 0, sdx = 0, sdy = 0; };
    double base(double x, double y, Slow* out, const Slow* in) const;
    double shape(double x, double y, double* countrysideOut, Slow* out, const Slow* in) const;
    // The water surface over (x, y): the sea level, or a lake or river
    // there if higher (wet where the ground is under it). pad: reach this far
    // past a river's edge; minWidth: ignore narrower rivers (streams).
    double water(double x, double y, double pad = 0.0, double minWidth = 0.0) const;
    double water(V2 q, double pad = 0.0, double minWidth = 0.0) const { return water(q.x, q.y, pad, minWidth); }
    // ... and the direction along the river whose surface that is (either
    // way; zero on the sea), and whether that's its padding (past its edge).
    double water(double x, double y, double pad, double minWidth, V2* along, bool* padding) const;
    // A river's level before the land caps it (the continent's and the big
    // hills', smooth over kilometres): which way, and how fast, rivers run.
    double riverBase(double x, double y) const;
    // ... what roads must bridge: the sea, lakes and rivers, not streams.
    double roadWater(double x, double y) const;
    double roadWater(V2 q) const { return roadWater(q.x, q.y); }
};

}  // namespace rg
