#pragma once
// Layers 1-2: attractors (invisible destinations) and the highway graph.
//
// Two tiers:
//   tier 0  regional attractors, one candidate per cell, connected by a
//           proximity graph -> highways and country roads
//   tier 1  interstate nodes: the most important regional attractor in each
//           (ratio x ratio) block of regional cells, connected by a sparser
//           graph -> freeways. Freeways share endpoints with regional roads,
//           but their routes cross the regional network in between.
//
// Each edge has exactly one owner: the endpoint whose cell coordinate sorts
// first. Edge existence only depends on attractors within maxEdgeLength, so
// any cell's edges can be computed in isolation (chunk-safe).
#include <unordered_map>
#include <vector>

#include "noise.hpp"
#include "params.hpp"

namespace rg {

struct Attractor {
    int64_t cx = 0, cy = 0;  // cell coordinate in its tier's grid
    V2 pos;
    V2 town;                 // interstate hubs: the town they serve (pos is the hub, ~2 km out)
    float importance = 0;
    bool valid = false;
};

struct EdgeKey {
    int tier = 0;
    int64_t ax = 0, ay = 0, bx = 0, by = 0;
    bool operator==(const EdgeKey&) const = default;
};
struct EdgeKeyHash {
    size_t operator()(const EdgeKey& k) const {
        uint64_t h = hashCombine((uint64_t)k.tier, (uint64_t)k.ax);
        h = hashCombine(h, (uint64_t)k.ay);
        h = hashCombine(h, (uint64_t)k.bx);
        return hashCombine(h, (uint64_t)k.by);
    }
};

struct Edge {
    EdgeKey key;
    V2 a, b;
    float importance = 0;
    float impA = 0, impB = 0;  // endpoint importances
    int roadClass = kCountry;
    // A spur (main.cpp: App::planSpurs): a short dead-end lane or driveway
    // off another road, from its dead end at `a` to whatever road it
    // reaches first (near `b`, the point it was planned from); tier 2 key.
    bool lane = false;
    float laneWidth = 0;  // its paved width each side of the centre (m)
};

// Routing order: higher class first, then more important, then by hash.
// Roads only ever depend on roads earlier in this order, so dependencies
// can never form a cycle.
bool routesBefore(const Edge& d, const Edge& x);

// At-grade intersection plan at a regional node: a parametric family picked
// from the legs meeting there, decided from the graph alone (before routing),
// so the router can already bring each leg in at the right angle.
enum IxFamily : uint8_t { kIxNone, kIxJoint, kIxTee, kIxCross, kIxRoundabout, kIxFamilies };
enum IxControl : uint8_t { kCtlNone, kCtlStop, kCtlSignals, kCtlYield };

struct IxLeg {
    Edge edge;
    bool atStart = true;   // the node is this edge's start (e.a)
    V2 dir;                // heading from the node into the edge (realigned for minor legs)
    bool locked = false;   // router must leave/arrive along dir
    bool major = false;    // part of the through road with priority
    bool leftBay = false;  // traffic arriving on this leg gets a left-turn lane
    // Staggered: instead of reaching the node, this leg ends in its own T on
    // a major leg (`host`), `offset` m out from the node.
    bool staggered = false;
    EdgeKey host;
    float offset = 0;
};

struct NodePlan {
    bool valid = false;
    V2 pos;
    float importance = 0;
    double z = 0;                       // elevation every leg meets at
    IxFamily family = kIxNone;
    IxControl control = kCtlNone;
    std::vector<IxLeg> legs;            // at-grade legs, CCW by direction
    std::vector<EdgeKey> freewayOver;   // freeway through-routes bridging over the junction
    std::vector<int> freewayLevel;      // 1 = first level above it, 2 = stacked above that, ...
    float ringRadius = 0;               // roundabout: outer radius of the circulatory roadway (m)
    float ringWidth = 0;                // and its width (m)
};

// How one edge continues through a node: the unit direction pointing from
// the node into this edge, shared (mirrored) with its partner.
struct NodeLink {
    EdgeKey key;
    V2 dirIntoEdge;
};

class Network {
public:
    Network(const Params& p, const Terrain& t) : P(p), T(t) {}

    double cellSize(int tier) const { return tier == 0 ? P.cellSize : P.cellSize * P.interstateRatio; }
    double maxEdgeLength(int tier) const { return P.maxEdge[tier] * cellSize(tier); }

    const Attractor& attractor(int tier, int64_t cx, int64_t cy);
    // Edges owned by this cell (cached).
    const std::vector<Edge>& ownedEdges(int tier, int64_t cx, int64_t cy);
    // All edges of this tier ending at this node (cached).
    const std::vector<Edge>& nodeEdges(int tier, int64_t cx, int64_t cy);
    // Through-route pairing at a node: edges that continue straight on (cached).
    const std::vector<NodeLink>& throughLinks(int tier, int64_t cx, int64_t cy);
    // Through tangents for an edge's ends, if it continues through them.
    // The intersection at a regional node (tier-0 cell), cached.
    const NodePlan& nodePlan(int64_t cx, int64_t cy);
    // The freeway hub of an interstate cell: through pairs cross here
    // (freewayOver, level 0 at grade, then decks); freeways ending here are legs.
    const NodePlan& hubPlan(int64_t fx, int64_t fy);
    // The node plan at one end of an edge (either tier); nullptr if none.
    const NodePlan* planAt(const Edge& e, bool atStart);
    double nodeElevation(V2 p) const;
    bool startTangent(const Edge& e, V2& dirOut);
    bool endTangent(const Edge& e, V2& dirOut);  // heading when arriving at e.b
    // The edge an edge's end carries straight on into: where the two are all
    // that meet at a regional node (a joint), or a freeway through pair at a
    // hub. Which edge, and whether the node is its start.
    bool jointPartner(const Edge& e, bool atStart, Edge& other, bool& otherAtStart);
    // Roads that must be routed before this one, because it has to respect
    // them: higher-class roads whose corridors overlap it, and same-class
    // roads leaving one of its nodes in a similar direction (cached).
    const std::vector<Edge>& dependencies(const Edge& e);
    // Upper bound on how far a routed road can stray from its chord.
    double corridorRadius(const Edge& e) const;
    // Every edge (both tiers) whose routed road could come within `margin` of
    // the box: the edges a road there might cross.
    std::vector<Edge> edgesReaching(const Box& box, double margin);

private:
    Attractor computeRegional(int64_t cx, int64_t cy) const;
    Attractor computeInterstate(int64_t cx, int64_t cy);
    Attractor bestTown(int64_t bx, int64_t by);
    std::vector<Edge> computeOwnedEdges(int tier, int64_t cx, int64_t cy);

    Params P;
    Terrain T;
    std::unordered_map<uint64_t, Attractor> attractors_[2];
    std::unordered_map<uint64_t, std::vector<Edge>> edges_[2];
    std::unordered_map<uint64_t, std::vector<Edge>> nodeEdges_[2];
    std::unordered_map<uint64_t, std::vector<NodeLink>> links_[2];
    std::unordered_map<uint64_t, NodePlan> hubPlans_;
    std::unordered_map<EdgeKey, std::vector<Edge>, EdgeKeyHash> deps_;
    std::unordered_map<uint64_t, NodePlan> plans_;
};

}  // namespace rg
