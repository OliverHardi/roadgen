#pragma once
// Layer 4: where two roads cross, decide how.
//
// A crossing is planned from the two roads' *base* routes only (horizontal
// alignment + unconstrained profile), so the plan is a pure function of the
// pair and doesn't depend on which road loaded first. Each road later refits
// its profile once with the constraints from all its crossings.
//
//   - freeway involved, or the roads are already far apart vertically: grade
//     separation. The cheaper of four moves wins (either road, over or under),
//     weighting class (moving a freeway costs most) and preferring to lift the
//     minor road over (an overpass is cheaper than digging an underpass, and
//     an underpass can't go below the water table).
//   - otherwise: at grade, the minor road meets the major road's level.
// The road passing over gets a forced bridge deck spanning the other road.
#include <vector>

#include "router.hpp"

namespace rg {

enum CrossingType { kSystem, kService, kOverpass, kAtGrade, kNatural, kCrossingTypes };

struct CrossingPlan {
    V2 pos;
    float angleDeg = 90;
    CrossingType type = kAtGrade;
    // [0] = the road routed first (major), [1] = the other.
    EdgeKey key[2];
    double station[2] = {0, 0};
    float baseZ[2] = {0, 0};
    float halfWidth[2] = {0, 0};
    int upper = -1;  // road passing over (0/1), -1 at grade
    int moved = -1;  // road whose profile was shifted to make room (-1 none)
    float shift = 0; // how far it had to move (m)
    ProfileConstraint cons[2];
    double deck0 = 0, deck1 = 0;  // forced bridge stations on the upper road
};

// Pure: all crossings between two routed roads (order of the arguments doesn't matter).
std::vector<CrossingPlan> planCrossings(const Params& P, const Terrain& T, const Road& a, const Road& b);

}  // namespace rg
