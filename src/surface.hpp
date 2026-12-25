#pragma once
// What a road's pavement looks like, from its cross-section's lane
// boundaries: the surfaces between them and the paint along them, as world
// points with heights. The 3D mesh and the 2D map both draw from this (and
// gores from goreSurface), so the two show the same thing; each adds only
// what is its own (3D: verges, barriers, bridge decks; 2D: parapet lines).
#include <vector>

#include "gores.hpp"

namespace rg {

struct P3 { double x, y, z; };

// The road at any station (between samples: interpolated).
struct Sta { V2 p, n; double z, bank; uint8_t kind; };
Sta staAt(const Road& r, double s);

enum class Paint : uint8_t { Asphalt, Shoulder, GrassMedian, PavedMedian };

// Broken lines (lane lines, a two-lane road's centre line): the US standard,
// 10 ft dashes 30 ft apart (MUTCD 3A.06), on a fixed pattern along the road.
constexpr double kDashOn = 3.048, kDashPeriod = 12.192;
// Widths (MUTCD 3A.05): a normal line 4 in on conventional roads, 6 in on
// freeways and their ramps; a wide line twice that. A double line: two
// normal lines 4 in apart. Dotted (an added or dropped lane, 3B.04): wide,
// 3 ft dots 9 ft apart.
constexpr double kLineNarrow = 0.1016, kLineFreeway = 0.1524, kDoubleGap = 0.1016;
constexpr double kDotOn = 0.9144, kDotPeriod = 3.6576;
inline double lineWidth(const Road& r) { return r.isRamp || r.roadClass == kFreeway ? kLineFreeway : kLineNarrow; }

// Paint: centre polylines, each a solid stretch or a single dash.
struct PaintLine {
    bool yellow = false;
    double width = 0.15;  // m
    std::vector<std::vector<P3>> runs;
};

struct RoadSurface {
    std::vector<double> ss;  // stations
    std::vector<Sta> st;     // the road at each
    // A surface between two boundaries: its edge points per station, and
    // which segments (station k to k + 1) it covers.
    struct Strip {
        Paint paint;
        std::vector<P3> a, b;
        std::vector<uint8_t> on;
    };
    std::vector<Strip> strips;
    std::vector<PaintLine> lines;
    std::vector<double> edge[2];    // paved edge per station, signed lateral (+ = left)
    std::vector<uint8_t> gored[2];  // per segment: that side's outer shoulder gives way to a gore
    std::vector<uint8_t> barrier;   // per segment: a concrete barrier on the reference line
    P3 at(size_t k, double lat, double dz = 0) const {
        const V2 p = st[k].p + st[k].n * lat;
        return {p.x, p.y, st[k].z - st[k].bank * lat + dz};
    }
};
// Stations [s0, s1] of a road; `gores`: where its outer shoulders give way.
RoadSurface roadSurface(const Road& r, double s0, double s1, const std::vector<GoreSpan>& gores);

// A gore's pavement: the fill between the two lane edges (a strip, a to b
// per step) and its paint (edge lines converging on the tip, chevrons;
// yellow lines only between opposing traffic).
struct GoreSurface {
    std::vector<P3> a, b;
    std::vector<PaintLine> lines;
};
GoreSurface goreSurface(const Gore& g);

}  // namespace rg
