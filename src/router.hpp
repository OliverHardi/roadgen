#pragma once
// Layer 3: turn a graph edge into a road across the terrain.
//   1. A* over a cost field (grade, earthworks, water) inside an ellipse
//      around the two endpoints, so the search is bounded and deterministic.
//      Roads routed earlier (the request's obstacles) add a separation buffer,
//      and the road may start/end by branching off one of them near its node.
//      Through-routes leave/arrive along the node's shared tangent.
//   2. Fit a real alignment (tangents + clothoid/arc curves) to the path.
//   3. Build a grade-limited vertical profile and classify each sample as
//      ground (cut/fill), bridge or tunnel.
// Pure function of (params, terrain, edge): safe to run on worker threads and
// gives identical output no matter which chunk asked for it.
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "alignment.hpp"
#include "lanes.hpp"
#include "network.hpp"
#include "profile.hpp"

namespace rg {

enum RoadKind : uint8_t { kGround = 0, kBridge = 1, kTunnel = 2 };
// Tunnel tube, by class. Its walls stand `side` outside the paved edges and
// rise `wall` over the road; the ceiling is a vault on them, half an
// ellipse across the tube, `rise` (times the half width) high (a country
// road's is a full semicircle). `roof` is the crown's height.
struct TunnelShape {
    double side, wall, rise;
    // rise < 0: a semicircle; else a fraction of the half width, within bounds
    double riseFor(double halfWidth) const { return rise < 0 ? halfWidth : std::clamp(rise * halfWidth, 1.2, 2.8); }
    double roof(double halfWidth) const { return wall + riseFor(halfWidth); }
    // The vault's height over the road at lateral offset u from the tube's
    // middle (|u| <= halfWidth).
    double ceiling(double u, double halfWidth) const {
        const double x = std::min(1.0, std::abs(u) / halfWidth);
        return wall + riseFor(halfWidth) * std::sqrt(std::max(0.0, 1.0 - x * x));
    }
};
inline TunnelShape tunnelShape(int roadClass) {
    // Country: rounded, with room at the sides. Others: tall walls, a low vault.
    return roadClass == 0 ? TunnelShape{1.2, 2.2, -1.0} : TunnelShape{0.9, 5.0, 0.2};
}

// A road routed earlier that this one has to respect.
struct Obstacle {
    EdgeKey key;
    int roadClass = kCountry;
    double step = 10;      // spacing of pts (m)
    float halfWidth = 0;   // m
    std::vector<V2> pts;
    std::vector<float> z;        // base profile
    std::vector<uint8_t> kind;   // ground / bridge / tunnel
};

// Where this road starts or ends on another road instead of at its node.
struct Junction {
    EdgeKey other;
    V2 pos;
    double otherStation = 0;  // station along the other road
    bool atStart = true;      // at this road's start (else its end)
};

// What the road's ends meet at a node (from the network's node plan).
struct NodeEnd {
    bool present = false;
    double z = 0;            // node elevation to meet
    bool freewayOver = false;// a freeway bridging over the junction here
    int overLevel = 1;       // how many decks above the junction
    float deckSpan = 55;     // deck length either side of the node (m)
    bool leftBay = false;    // left-turn lane on arrival
    uint8_t family = 0;      // IxFamily
    uint8_t control = 0;     // IxControl
    bool major = false;
};

// The terrain at routing grid points (height, countryside, water to bridge),
// shared by every road routed over one terrain: neighbouring roads search
// much of the same ground. Thread safe; make a new one when the terrain
// changes (a job keeps the one it was given alive).
class RouteCache;
std::shared_ptr<RouteCache> makeRouteCache();

struct RouteRequest {
    std::shared_ptr<RouteCache> cache;  // (none: each road samples its own)
    Edge edge;
    NodeEnd ends[2];         // at e.a, at e.b
    bool hasStartDir = false, hasEndDir = false;
    V2 startDir, endDir;  // through tangents: heading leaving e.a / arriving at e.b
    // A staggered end: it must end in a T on `host` (one of the obstacles),
    // about `offset` m out from the node, instead of at the node.
    struct Stagger { bool on = false; EdgeKey host; float offset = 0; } stagger[2];
    // An end carried straight on into another road (a joint): that road's edge.
    struct Joint { bool on = false; Edge other; bool otherAtStart = false; } joint[2];
    std::vector<Obstacle> obstacles;
    // A spur: start at e.a (a dead end) and end in a T on whichever
    // obstacle road (not a freeway) it reaches first; freeways can't be
    // crossed. Fails (Road::failed) if the dead end is by a road already, or
    // the way there is long and roundabout.
    bool toAnyRoad = false;
};

// A road end joined straight onto the next road: the road and which of its
// ends, and the section the two share at the joint (lanes carry on from the
// inside out, as JointSection says).
struct EndLink {
    bool on = false;
    EdgeKey other;
    bool otherAtStart = false;
    JointSection section;
};

// A ramp end beside another carriageway where the two part or meet, with
// the gore between them starting at the tip: an exit or entry (the ramp's
// left edge on a freeway's right one), or two ramps fanning out side by
// side from a stem's end (whichever edges face each other).
struct Branch {
    bool on = false;
    EdgeKey host;          // the road beside it
    int hostSide = 0;      // that road's carriageway (its own side)
    double tip = 0;        // that road's station at the tip
    int edge = 0;          // this ramp's edge on the gore (0 left, 1 right, in its travel direction)
    int hostEdge = 1;      // and that carriageway's
    bool opposing = false; // the two travel opposite ways (a median gore)
};

struct Road {
    EdgeKey key;
    int roadClass = kCountry;
    float importance = 0;
    Alignment align;              // exact reference line (lines, arcs, clothoids)
    double step = 10;             // sample spacing along the alignment (m)
    std::vector<V2> pts;          // reference line sampled every `step` m
    std::vector<V2> normals;      // unit left normal per sample
    std::vector<float> curvature; // 1/m, + = left
    std::vector<float> bank;      // superelevation, + = tilted down to the left
    std::vector<float> terrainZ;  // terrain height under each point
    std::vector<float> waterZ;    // water surface there that must be bridged (Terrain::roadWater)
    std::vector<float> roadZ;     // designed road height (final, after crossings)
    std::vector<float> baseZ;     // road height before crossing constraints
    std::vector<float> crossSlope;// terrain cross-slope per sample
    Profile profile;              // exact vertical alignment
    std::vector<uint8_t> kind;    // RoadKind per point
    V2 nodeA, nodeB;              // the graph nodes this road connects (ends may branch off elsewhere)
    bool throughStart = false, throughEnd = false;  // continues straight through its node
    NodeEnd ends[2];
    EndLink link[2];              // at the start, at the end
    Branch branch[2];             // at a ramp's start / end: the carriageway it parts from / meets
    std::vector<ProfileConstraint> nodeCons;              // node elevations, plateaus
    std::vector<std::pair<double, double>> nodeDecks;     // deck over a junction (freeway through a town)
    // What passes under its bridges (set at finalize): the stations a lower
    // road's footprint plus side clearance covers (no pier or arch foot
    // there), and that road's surface level (headroom is measured from it).
    struct Under { double s0, s1; double z; };
    std::vector<Under> under;
    std::vector<Junction> junctions;
    CrossSection xs;
    float nominalWidth = 0;       // typical paved + shoulder width (m), from nominalWidth()
    float minRadius = 0;          // tightest curve (m), 0 if none
    int advisoryCurves = 0;       // curves below design speed
    float designSpeed = 0;        // km/h its alignment was fitted for (curves' speedKmh below it get warning signs)
    Box bounds;
    double length = 0, straightLength = 0, bridgeLength = 0, tunnelLength = 0;
    float maxGrade = 0;
    bool finalized = false;       // crossing constraints applied
    bool isRamp = false;          // interchange ramp: one lane, one way (side 0)
    bool lane = false;            // a spur: narrow, unmarked, a dead end at its start
    bool failed = false;          // a spur that found no good way to a road (not built)
    // How much of a dirt track it is per sample (0 paved .. 1 dirt; empty:
    // all paved): country roads far from the main roads (App::dirtRoad).
    std::vector<float> dirt;
    float dirtAt(double s) const {
        if (dirt.empty()) return 0.0f;
        const double f = std::clamp(s / step, 0.0, (double)dirt.size() - 1.0);
        const size_t i = std::min(dirt.size() - 2, (size_t)f);
        return dirt.size() < 2 ? dirt[0] : (float)(dirt[i] + (dirt[i + 1] - dirt[i]) * (f - i));
    }
    float cutStart = 0, cutEnd = 0;  // lengths not drawn (a freeway T's stem ends short of its hub)
    int expanded = 0;  // A* nodes expanded
    double ms = 0;     // time to route
};

Road routeRoad(const Params& P, const Terrain& T, const RouteRequest& rq);
// Typical full width: through lanes, shoulders and median, averaged along it.
float nominalWidth(const Road& r);
// The section two edges share where one end carries straight on into the
// other: the more important road's widths, the lanes both have, divided
// only if both are. The same from either side.
JointSection jointSection(const Params& P, const Edge& a, bool aStart, const Edge& b, bool bStart);

// (Re)fit the vertical profile with constraints, then reclassify ground /
// bridge / tunnel (forcedBridges: station ranges that must be bridge deck)
// and update the median.
// steep: the profile may use the class's steepGrade where the ground needs
// it (ordinary roads); interchange roads keep to the design grade.
void applyProfile(const Params& P, const Terrain& T, Road& road, const std::vector<ProfileConstraint>& cons,
                  const std::vector<std::pair<double, double>>& forcedBridges, bool steep = true);

}  // namespace rg
