#pragma once
// Layer 5: at-grade intersection geometry from the legs as actually routed.
//
// Each leg is a road arriving at (or passing through) the junction. The
// junction claims a stretch of every road it touches: the road's own surface
// stops at the leg's mouth, a cross-section taken from the road itself
// (lanes, shoulders, median), and the junction surface takes over there.
// Between neighbouring legs (counter-clockwise) sits a corner: a curb-return
// fillet tangent to both roads' real paved edges, its radius set by the
// bigger road's class; the corners decide how far back each mouth sits.
// Shoulders and edge lines are carried round the corners so they join the
// roads' own. Roundabouts get a ring instead, with flared entries rounded
// onto it and splitter islands on each leg.
#include <array>
#include <vector>

#include "network.hpp"
#include "router.hpp"

namespace rg {

// One leg as the junction sees it, at its mouth: the cross-section where the
// road's own surface ends and the junction's begins. Laterals are in the
// leg's frame (+ = left of `dir`, which points away from the junction).
struct IxLegGeom {
    EdgeKey key;
    int roadClass = kCountry;
    double station = 0;            // road station at the junction point
    double mouthStation = 0;       // road station of the mouth
    double claim0 = 0, claim1 = 0; // road stations the junction surface covers (the road isn't drawn there)
    V2 mouth;                      // the road's reference line at the mouth
    V2 dir;                        // road heading at the mouth, away from the junction
    float edgeL = 0, edgeR = 0;    // paved edges, shoulders included (signed laterals)
    float laneL = 0, laneR = 0;    // outer edges of the travel lanes (signed laterals)
    float inner = 0;               // two-way roads: where the lanes start each side of the reference line (half median)
    float wLeft = 0, wRight = 0;   // lane half widths, left / right (laneL, -laneR)
    float setback = 0;             // distance along the road from the junction point to the mouth (m)
    bool divided = false;
    bool major = false;
    bool stop = false;      // stop line across the inbound half
    bool centerline = false;// carries its centerline through the junction (major road)
    int oneWay = 0;         // 0 two-way, 1 only toward the junction (off-ramp), 2 only away (on-ramp)
    V2 at(double lat) const { return mouth + V2{-dir.y, dir.x} * lat; }
};

// A painted pavement edge running round the junction from one leg's mouth to
// the next: the paved boundary, the lane edge inside it (the shoulder band is
// between the two) and the edge line just inside the lane edge.
struct IxEdge {
    std::vector<V2> outer, lane, line;
};

struct Intersection {
    V2 pos;
    double z = 0;
    IxFamily family = kIxNone;
    IxControl control = kCtlNone;
    bool branch = false;            // a road branching off another, not a node
    bool dirt = false;              // a dirt T (both roads dirt there): no paving, no lines
    bool freewayOver = false;       // a freeway bridges over this junction
    std::vector<IxLegGeom> legs;    // CCW
    std::vector<V2> outline;        // pad boundary, closed, CCW (mouths included)
    std::vector<uint8_t> painted;   // per outline segment i -> i+1: 1 = pavement edge, 0 = a leg's mouth
    std::vector<IxEdge> edges;      // painted edges round the corners / ring
    std::vector<V2> through;        // the major road's centerline across the junction (if any)
    bool throughDouble = false;     // double yellow (else a dashed single)
    std::vector<std::vector<V2>> throughLanes;  // its lane lines (dashed), when it passes straight through
    float ringRadius = 0, ringWidth = 0;
    std::vector<std::vector<V2>> splitters;  // roundabout splitter islands
    std::vector<std::vector<V2>> noses;      // median noses of divided legs
};

// One road end at a junction: the road, and which end (or, for the road a
// branch leaves from, the station and travel direction).
struct IxLegInput {
    const Road* road = nullptr;
    double station = 0;    // where the junction is along the road
    bool outward = true;   // leg leaves the junction toward +s (else -s)
    bool major = false;
    int oneWay = 0;        // as IxLegGeom::oneWay
};

Intersection buildIntersection(const Params& P, V2 pos, double z, IxFamily family, IxControl control,
                               float ringRadius, float ringWidth, std::vector<IxLegInput> legs);

// The junction's asphalt: the area inside its lane edges (the shoulder
// bands, ix.edges outer..lane, surround it without overlap).
std::vector<V2> pavement(const Intersection& ix);

// Triangulates a simple polygon (ear clipping); returns index triples.
std::vector<std::array<int, 3>> earClip(const std::vector<V2>& poly);

// How far in from a leg's mouth its stop line sits: just inside the mouth,
// or at a roundabout, at the edge of the circulating carriageway.
double giveWayBack(const Intersection& ix, const IxLegGeom& g);

}  // namespace rg
