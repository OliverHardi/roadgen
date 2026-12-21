#pragma once
// Every generation parameter in one place. Anything in here changes the
// world, so the app regenerates when it changes.
#include <cstdint>

#include "terrain_params.hpp"

namespace rg {

enum RoadClass { kCountry = 0, kHighway = 1, kFreeway = 2, kRoadClasses = 3 };
inline const char* roadClassName(int c) {
    static const char* names[] = {"country road", "highway", "freeway"};
    return names[c];
}

// A road's "personality": how it trades distance against grade and
// structures, and how generous its curves are.
struct RouteStyle {
    // A* cost field
    float maxGrade;         // design grade (fraction, 0.05 = 5%)
    float slopeWeight;      // cost multiplier for grades up to maxGrade
    float structureWeight;  // cost for grade beyond maxGrade (cuts, fills, bridges, tunnels)
    float waterPenalty;     // extra cost per meter over water
    float ellipse;          // search ellipse size, as a multiple of the straight distance
    // vertical
    float smoothing;        // vertical profile smoothing window (m)
    float bridgeHeight;     // road this far above terrain -> bridge
    float tunnelDepth;      // road this far below terrain -> tunnel
    float profileTolerance; // how far the grade line may depart from the smoothed ground (m)
    // horizontal alignment
    float designSpeed;      // km/h; sets the design radius and superelevation
    float minRadius;        // absolute minimum radius (m); tighter curves get re-fitted
    float preferredRadius;  // radius used whenever there is room (m)
    float spiralRatio;      // clothoid length as a fraction of the radius
    float maxSpiral;        // clothoid length cap (m)
    float piTolerance;      // how far the tangent polygon may stray from the A* path (m)
    float emax;             // max superelevation (fraction)
    float hillAvoid = 0;    // extra cost per meter through full countryside hills (keeps freeways in the flat channels)
    float steepGrade = 0;   // the vertical profile may go this steep (fraction) where the ground leaves no
                            // other way, rather than bridge or tunnel; routing still plans for maxGrade. 0: maxGrade
    bool operator==(const RouteStyle&) const = default;
};

// Cross-section: lanes, shoulders, median.
struct SectionStyle {
    int lanes;                  // base lanes per direction
    float laneWidth;            // m
    float outerShoulder;        // m
    float innerShoulder;        // m (divided roads)
    bool divided;
    float medianMin, medianMax; // m; wide in open flat country, narrow in rough terrain and on structures
    float extraLaneImportance;  // roads at least this important get one more lane per direction
    float urbanImportance;      // nodes at least this important get an added lane near them
    float urbanLength;          // ... over this distance (m)
    bool operator==(const SectionStyle&) const = default;
};

struct Params {
    uint64_t seed = 1337;
    bool contours = true;
    bool showWilds = true;   // 2D map: woods (darker green) in the hill country (display only)
    TerrainParams terrain;

    // Network layer
    float cellSize = 9000.0f;      // regional attractor cell (m)
    int interstateRatio = 4;       // interstate cell = ratio x regional cell
    float maxEdge[2] = {2.6f, 2.3f};  // longest edge per tier, in cells
    int graphType[2] = {1, 0};     // 0 = relative neighborhood graph, 1 = Gabriel graph
    float nodeDensity = 0.85f;     // chance a regional cell has an attractor (before terrain bias)
    float interstateMinImportance = 0.35f;
    float highwayImportance = 0.32f;  // regional edges above this are highways, else country roads
    float pruneChance = 0.25f;     // chance to drop a low-importance regional edge

    // Interaction between roads
    float throughAngle = 60.0f;    // max deflection (deg) for two edges to continue through a node
    float corridorAngle = 60.0f;   // same-class edges leaving a node closer than this (deg) may share a corridor (any, in the mountains)
    float parallelAngle = 35.0f;   // same-class roads within this angle (deg) ...
    float parallelDistance = 5000.0f;  // ... and this close (m) are routed one after the other
    float separation = 150.0f;     // keep this far (m, plus half widths) from roads routed earlier...
    float nearPenalty = 6.0f;      // ... or pay this cost multiplier inside that buffer
    float townRadius = 1500.0f;    // no separation required this close to a road's own nodes (m)
    float branchRange = 12000.0f;   // a road may branch off a compatible road this far from its node (m)
    float branchAngle = 35.0f;     // ... but only where it heads within this angle (deg) of our own direction
    float rideFactor = 0.5f;       // cost per meter of riding the existing road to the branch point
    // Spurs: short dead-end lanes and driveways off country roads
    // (App::planSpurs). A spot every laneSpacing m along each, taking a spur
    // with chance laneChance; drivewayShare of them are driveways (80-450 m,
    // 3.2 m wide), the rest lanes (350-3150 m, 4.4 m). They wind: routed
    // round soft patches of noise (spurMeander) and fitted with tight curves.
    float laneSpacing = 200.0f;
    float laneChance = 0.06f;
    float spurMeander = 2.0f;  // added cost per m at the patches' middles (the ground's own is 1)
    float drivewayShare = 0.35f;
    // Dirt: country roads (and spurs) turn to a dirt track (two wheel ruts,
    // grass between, ~4 m) where they're further than dirtDistance m from
    // any highway or freeway, blending over dirtBlend m; paved on and by
    // bridges and tunnels, near their ends and at crossings.
    float dirtDistance = 7000.0f;   // (about a quarter of country roads dirt)
    float dirtBlend = 40.0f;
    float junctionCost = 250.0f;   // fixed cost of a branch junction (m equivalent)
    // Freeways share a corridor out of a hub by one riding the other and
    // splitting off where they part (a freeway wye / T there): wider angle,
    // well clear of the hub's own ramps, an expensive junction, leaving at a
    // shallow angle.
    float freewayBranchAngle = 100.0f;  // wide: the A* cost decides whether riding pays
    float freewayBranchMin = 1600.0f;      // m from the hub
    float freewayJunctionCost = 1500.0f;   // m equivalent
    float freewayDiverge[2] = {12.0f, 30.0f};  // departure angle range (deg)

    // Crossings
    float gradeSeparation = 7.0f;  // road surface to road surface at an overpass: 5.3 m clearance + deck (m)
    float underPenalty = 1.25f;    // prefer taking the minor road over (cheaper than an underpass)

    // At-grade intersections
    float minApproachAngle = 70.0f;   // minor roads meet the major road at least this square (deg)
    float signalImportance = 0.45f;   // crossroads of two roads this important get traffic signals
    int signalLanes = 2;              // a stop-controlled junction with a leg this many through lanes a way gets signals instead
    float teeSignalChance = 0.5f;     // T junctions of a highway with a highway (at a node or a branch) given signals
    float countryTeeImportance = 0.24f;    // ... and of a country road with a highway, the country road this important,
    float countryTeeSignalChance = 0.35f;  // ... this often
    float roundaboutChance = 0.07f;   // otherwise-plain crossroads of equal class built as roundabouts
    float staggerChance = 0.2f;       // otherwise-plain (unsignalized) crossroads split into two staggered T's
    float staggerOffset[2] = {160.0f, 150.0f};  // first staggered T's distance from the node, then spacing between them (m)
    float turnBayLength = 80.0f;      // left-turn lane storage (m)
    float turnBayTaper = 60.0f;       // and its taper (m)
    float plateauLength = 45.0f;      // near-flat approach to an intersection (m)
    float plateauGrade = 0.025f;      // max grade on that approach

    // Routing
    float gridStep = 90.0f;        // A* grid resolution (m)
    float sampleStep = 10.0f;      // centerline sample spacing (m)
    float heuristicWeight = 1.15f; // >1 trades optimality for speed

    RouteStyle style[kRoadClasses] = {
        {.maxGrade = 0.12f, .slopeWeight = 1.2f, .structureWeight = 20.0f, .waterPenalty = 30.0f, .ellipse = 1.60f,
         .smoothing = 60.0f, .bridgeHeight = 12.0f, .tunnelDepth = 30.0f, .profileTolerance = 2.0f,
         .designSpeed = 70.0f, .minRadius = 15.0f, .preferredRadius = 700.0f, .spiralRatio = 0.3f,
         .maxSpiral = 80.0f, .piTolerance = 30.0f, .emax = 0.08f, .hillAvoid = 0.0f, .steepGrade = 0.15f},
        {.maxGrade = 0.07f, .slopeWeight = 1.0f, .structureWeight = 6.0f, .waterPenalty = 12.0f, .ellipse = 1.40f,
         .smoothing = 150.0f, .bridgeHeight = 12.0f, .tunnelDepth = 24.0f, .profileTolerance = 3.0f,
         .designSpeed = 90.0f, .minRadius = 120.0f, .preferredRadius = 1400.0f, .spiralRatio = 0.3f,
         .maxSpiral = 150.0f, .piTolerance = 60.0f, .emax = 0.08f, .hillAvoid = 1.0f, .steepGrade = 0.09f},
        {.maxGrade = 0.05f, .slopeWeight = 0.8f, .structureWeight = 5.0f, .waterPenalty = 4.0f, .ellipse = 1.35f,
         .smoothing = 300.0f, .bridgeHeight = 14.0f, .tunnelDepth = 22.0f, .profileTolerance = 3.0f,
         .designSpeed = 110.0f, .minRadius = 350.0f, .preferredRadius = 2500.0f, .spiralRatio = 0.3f,
         .maxSpiral = 250.0f, .piTolerance = 150.0f, .emax = 0.08f, .hillAvoid = 4.0f, .steepGrade = 0.06f},
    };

    SectionStyle section[kRoadClasses] = {
        {.lanes = 1, .laneWidth = 3.0f, .outerShoulder = 0.6f, .innerShoulder = 0.0f, .divided = false,
         .medianMin = 0, .medianMax = 0, .extraLaneImportance = 2, .urbanImportance = 2, .urbanLength = 0},
        {.lanes = 1, .laneWidth = 3.5f, .outerShoulder = 2.0f, .innerShoulder = 0.0f, .divided = false,
         .medianMin = 0, .medianMax = 0, .extraLaneImportance = 0.55f, .urbanImportance = 0.6f, .urbanLength = 1500},
        {.lanes = 2, .laneWidth = 3.65f, .outerShoulder = 3.0f, .innerShoulder = 1.2f, .divided = true,
         .medianMin = 4, .medianMax = 30, .extraLaneImportance = 0.55f, .urbanImportance = 0.45f, .urbanLength = 3000},
    };

    bool operator==(const Params&) const = default;
};

}  // namespace rg
