#pragma once
// Bridges in the 3D view: what carries each run of a road's bridge samples.
// The type is chosen by the site, then the road: a country road's short
// bridges are stone arches, its long or tall ones steel through trusses; a
// highway's are concrete arches with masonry rings; freeways and ramps are
// carried on concrete girders.
// Spans are laid out so no pier or arch foot stands on a road below (nor
// in its side clearance), and an arch over one keeps its headroom, else
// that span is carried on girders.
#include <array>
#include <utility>
#include <vector>

#include "gores.hpp"
#include "mesh.hpp"
#include "noise.hpp"
#include "router.hpp"

namespace rg {

enum class BridgeType : uint8_t { StoneArch, SteelTruss, ConcreteArch, Girder };
const char* bridgeTypeName(BridgeType t);

// A run of bridge samples i0..i1; its deck from abutment face to face.
struct BridgeRun { size_t i0, i1; double sA, sB; };
std::vector<BridgeRun> bridgeRuns(const Road& r);
BridgeType bridgeType(const Road& r, const Terrain& T, const BridgeRun& b);
// The run whose abutment is the ground sample `k` (false: none).
bool bridgeAtAbutment(const Road& r, size_t k, BridgeRun& out);

// A divided road's bridge is two decks side by side with a gap where the
// median is, unless the median gets too narrow for one somewhere along it
// (then one deck, the median paved with its barrier). Only girder bridges
// carry divided roads.
bool twinDecks(const Road& r, const BridgeRun& b);

// Its layout, for checking: piers (stations, tp thick along the road) and
// what's under the deck over each opening (an arch's soffit, girders, a
// truss's floor).
struct BridgeShape {
    BridgeType type;
    double tp = 0;
    std::vector<double> piers;
    struct Span { double x0, x1; bool arch; std::array<double, 4> arch_{}; double below = 0; };  // arch_: x0, x1, centre z, radius
    std::vector<Span> spans;
    static double arch_x0(const Span& q) { return q.arch_[0]; }
    static double arch_x1(const Span& q) { return q.arch_[1]; }
    double underside(const Road& r, double s) const;  // lowest structure at s (-inf over a support)
};
BridgeShape bridgeShape(const Road& r, const Terrain& T, const BridgeRun& b);

// Everything below and beside one bridge run's deck (the road surface is
// drawn with the rest of the road), at a detail: 0 near, 1 mid, 2 far;
// only its part between stations w0 and w1 (a girder bridge or truss: the
// arches are built whole).
// claims: stretches junction surfaces cover (the bridge's parapets and
// barriers stop there: the junction's deck has its own).
void buildBridge(const Road& r, const Terrain& T, Builder& B, const BridgeRun& b, int lod, const std::vector<GoreSpan>& gores,
                 double w0 = -1e300, double w1 = 1e300, const std::vector<std::pair<double, double>>* claims = nullptr);
// The pieces a bridge is built in (stations), each its own mesh at its own
// detail: a long girder viaduct or truss in pieces of about kBridgePiece
// (a truss's spans go to the piece their middle is in), an arch whole.
constexpr double kBridgePiece = 250.0;
std::vector<std::pair<double, double>> bridgePieces(const Road& r, const BridgeRun& b);

}  // namespace rg
