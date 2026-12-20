#pragma once
// Earthworks: how the ground is reshaped around roads, for the 3D view.
//
// Ordinary road: a stamp. The ground is pulled flush to the (banked) road
// surface out to the pavement edge + a level strip, then blends back to the
// terrain over a fade that grows with the cut / fill.
//
// Junctions and interchanges: stamps from different roads fight there (an
// overpass approach's fill buries the road below, ramps climbing beside the
// freeway lift its shoulder, flat pads poke through sloping legs). So each
// such place gets a grading site, solved once for all its roads together:
//   - every paved surface (and its level strip) is fixed at its own height;
//     where two overlap, actual pavement beats a strip, the nearer centreline
//     beats the further
//   - under bridge decks the ground is held below the deck
//   - the site's edge takes the ordinary stamped ground, so it joins up
//   - everything else is the natural terrain plus a smooth offset (Laplace
//     solve), so the infields of loops become even, graded mounds or cuts
//     that keep the terrain's own detail.
// Sites are a pure function of the stamps in them, solved on the workers.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "intersections.hpp"
#include "noise.hpp"
#include "router.hpp"

namespace rg {

struct Earthworks {
    float flat = 4.0f;       // m of level ground beyond the pavement edge
    float fadeMin = 15.0f;   // m: shortest blend back to the terrain
    float fadePerM = 3.0f;   // m of blend per m of cut / fill
    float maxReach = 300.0f; // cap (m)
    bool operator==(const Earthworks&) const = default;
};

// The terrain sits this far under the pavement (and its level strip): the
// road stands a little proud of the ground on a gravel verge (kVergeWidth
// wide, sloping kVergeDrop down), so the two never have to meet exactly.
constexpr float kStampDrop = 0.3f;
constexpr double kVergeWidth = 1.0, kVergeDrop = 0.5;
// A grass median turns to a concrete floor this far before a tunnel (the
// terrain is opened 6 m in front of a portal), and its grass stops there.
constexpr double kTunnelFloorAhead = 8.0;
constexpr uint8_t kHidden = 3;       // StampPt::kind: under a junction surface (the junction stamps it)

// Road stations covered by junction surfaces (the road isn't drawn there).
using Claims = std::vector<std::pair<double, double>>;

// One road sample: centre of the paved width, its surface height there, half
// width, banking and normal (to follow the tilted surface), the largest cut /
// fill around it, and its RoadKind.
// Bridge ends and tunnel portals: `abut` marks the last ground sample before
// a bridge or tunnel (1: it follows, 2: it precedes; +4 / +8: that is a
// tunnel; an abutment or portal
// wall stands there) and `wall` (0..1) how much of the cut / fill beside the road is held by wing walls
// rather than slopes: 1 at the abutment, easing to 0 a few metres back.
struct StampPt {
    double x, y;
    float z, hw, bank, nx, ny, diff;
    uint8_t kind;
    float wall = 0;
    uint8_t abut = 0;
    // Grass inside the paved width (the grass mask keeps it): a grass
    // median's half width round the reference line (0: none), the reference
    // line's lateral offset from (x, y) along (nx, ny), how much of a dirt
    // track the road is here (grass between its ruts and on its verges).
    float grassMedian = 0, ref = 0, dirt = 0;
    // A ditch either side (its depth below the level strip; 0: none): along
    // roads on flat ground, easing out toward structures, walls and ends.
    float ditch = 0;
};

// The ditch's cross-section past the paved edge (e m out), as a fraction
// of its depth: the verge, a 1:3 foreslope, a flat bottom, a 1:2 backslope;
// ditchWidth: where it's back up (from the paved edge).
inline double ditchWidth(double depth) { return 1.2 + 3.0 * depth + 1.5 + 2.0 * depth; }
inline double ditchProfile(double e, double depth) {
    constexpr double e0 = 1.2, bottom = 1.5;
    const double e1 = e0 + 3.0 * depth, e2 = e1 + bottom, e3 = e2 + 2.0 * depth;
    if (e <= e0 || e >= e3) return 0.0;
    if (e < e1) return (e - e0) / (e1 - e0);
    if (e <= e2) return 1.0;
    return (e3 - e) / (e3 - e2);
}

// Walls: the ground drops to its walled level this far inside the paved
// edge (under the pavement, so the drop is complete at the wall's face on
// any terrain grid down to 2 m), or for a cut wall rises this far out.
constexpr double kWallIn = 2.25, kWallOut = 2.3;

// A junction leg where it meets the pad: the road surface there, extended
// into the pad along its grade and banking.
struct PadLeg {
    V2 mouth, dir, n;  // reference point at the mouth; dir: away from the junction; n: the road's left normal
    V2 ea, eb;         // the mouth line, paved edge to paved edge
    float z, grade, bank, reach;  // z at `mouth`; grade: dz per m along dir; reach: furthest lateral
    bool bridge = false;          // the road is a bridge from the mouth on: an abutment stands there
    float wingR = 0;              // its wing walls run this far along the pad's edge
};


struct Stamp {
    uint64_t serial = 0;  // set when stored; identifies this version
    Box box;              // everything it can touch (incl. its fade)
    Box core;             // the paved footprint
    bool ramp = false;
    std::vector<StampPt> pts;   // one per road sample (abutments index these)
    std::vector<StampPt> fine;  // the same, with extra points along tight curves: the ground follows these
    float reach = 1.0f;         // scales the level strip and the blend back to the terrain (country roads: less)
    int tubeClass = 1;          // tunnel shape (tunnelShape): kCountry for a country road's round bore
    const std::vector<StampPt>& ground() const { return fine.empty() ? pts : fine; }
    // junction pads
    std::vector<V2> outline;
    std::vector<PadLeg> legs;
    V2 padPos;
    float padZ = 0;
    float ringRadius = 0, ringWidth = 0;
    std::vector<std::vector<V2>> splitters;
    // A junction on a deck: two or more of its legs are bridges at their
    // mouths (or one, the pad high over the ground): no fill under it, the
    // ground held below it as under a bridge, no abutments or wing walls.
    bool deck = false;
    bool pad() const { return !outline.empty(); }
};

// Pad surface height at p (from its legs; flat at padZ without them).
double padHeight(const Stamp& st, V2 p);
// A roundabout's central island: open ground (the real grass shows) inside
// the kerb and a concrete apron kApron wide. The ground there over the pad
// surface: rising from under the pavement at the kerb to just under the
// apron's top by its inner edge, then a low dome. False outside the island
// (the ordinary pad ground). islandGrass: how far in from the kerb grass grows.
constexpr double kApron = 2.0, kApronTop = 0.18, kIslandGrass = kApron + 0.4;
inline double islandInner(const Stamp& st) { return st.ringRadius > 0 ? st.ringRadius - st.ringWidth : 0.0; }
inline bool islandGround(const Stamp& st, V2 p, double& rise) {
    const double rI = islandInner(st);
    if (rI <= kApron + 1.0) return false;
    const double d = dist(p, st.padPos);
    if (d >= rI - 0.4) return false;
    const double edge = rI - kApron - 0.2;  // (the ground just under the apron's inner edge by here)
    const double t = smoothstep(rI - 0.4, edge, d), dome = d < edge ? 0.45 * (1.0 - (d / edge) * (d / edge)) : 0.0;
    rise = -kStampDrop + (kApronTop - 0.06 + kStampDrop) * t + dome;
    return true;
}
// Wall factor (0..1) of a pad's edge at p: near a bridge leg's mouth its
// edge is walled (1 at the mouth, easing off over the leg's wingR).
double padWall(const Stamp& st, V2 p);

// Lateral extent of the paved surface at sample i (+ = left); drawn samples.
void roadEdges(const Road& r, size_t i, double& left, double& right);
void drawRange(const Road& r, size_t& i0, size_t& i1);
// Wing walls back from an abutment: length (m) for a given retained height.
inline double wingLength(double h) { return std::clamp(1.2 * h, 4.0, 25.0); }
// Station ranges of a road to draw: its drawn extent minus junction claims.
std::vector<std::pair<double, double>> drawnRanges(const Road& r, const Claims& claims);

using RoadLookup = const Road* (*)(const EdgeKey&, const void* ctx);
std::shared_ptr<Stamp> makeStamp(const Road& r, const Terrain& T, const Earthworks& ew, const Claims& claims);
std::shared_ptr<Stamp> makeStamp(const Intersection& ix, const Terrain& T, const Earthworks& ew, RoadLookup lookup, const void* ctx);

// Ordinary stamp into a grid (nx x ny samples at x0 + i * spc, y0 + j * spc).
// The ground over a stamp's tunnels raised to bury the tube (applyStamp does
// this too; again after a grading site's solution has replaced the ground,
// for the cells marked in `only`).
// `influence` (if given): each cell's largest stamp weight (0..1) is kept there.
void coverTunnels(const Stamp& st, std::vector<float>& h, int nx, int ny, double x0, double y0, double spc, const std::vector<uint8_t>* only,
                  std::vector<float>* influence = nullptr);
// The ground samples a car going into a stamp's tunnels would hit (hole[q] = 1): over the tube, a tube's height or less over the road.
void tunnelHoles(const Stamp& st, const std::vector<float>& h, int nx, int ny, double x0, double y0, double spc, std::vector<uint8_t>& hole);
void applyStamp(const Stamp& st, const Earthworks& ew, std::vector<float>& h, std::vector<float>& forest, int nx, int ny, double x0,
                double y0, double spc, std::vector<float>* prio = nullptr, bool cover = true, std::vector<float>* influence = nullptr);

// A solved grading site: the height offset from the natural terrain (and a
// woods factor) on its own grid.
struct Site {
    double x0 = 0, y0 = 0, spc = 2;
    int nx = 0, ny = 0;
    std::vector<float> d, keep;
    Box box() const { return {{x0, y0}, {x0 + (nx - 1) * spc, y0 + (ny - 1) * spc}}; }
    // Inside the site's own area (not its boundary ring): offset and woods factor.
    bool sample(double x, double y, float& dz, float& woods) const;
};

struct SitePlan {
    Box box;
    uint64_t sig = 0;
    std::vector<std::shared_ptr<const Stamp>> stamps;  // everything that touches it
};

// Groups junction pads, ramps and grade separations (bridges over another
// road) into non-overlapping sites.
std::vector<SitePlan> planSites(const std::vector<std::shared_ptr<const Stamp>>& stamps, const Earthworks& ew);
std::shared_ptr<Site> solveSite(const SitePlan& plan, const Terrain& T, const Earthworks& ew);

}  // namespace rg
