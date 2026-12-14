#pragma once
// Splits and merges: where a ramp leaves or joins a carriageway beside its
// lanes, or fans out from a stem beside another ramp, as its Road::branch
// records.
//
// Every road is one carriageway (a one-way ramp) or two (side 0 travels +s,
// side 1 travels -s), each with a left and a right lane edge in its own
// direction of travel. At a branch one of the ramp's lane edges starts (or
// ends) on one of the carriageway's: the gore's tip. From there until the
// two have separated by both their shoulders and some way beyond, those two
// shoulders give way to one paved gore between the lane edges, its edge
// lines converging on the tip; along it the ramp lies on the carriageway's
// surface.
#include <vector>

#include "router.hpp"

namespace rg {

// Lane edges of carriageway `side` of r. edge 0: left, 1: right (in its
// direction of travel).
double edgeLat(const Road& r, int side, int edge, double s);  // signed lateral (+ = left of +s)
double edgeShoulder(const Road& r, int side, int edge, double s);  // shoulder width outside that edge
double surfaceZ(const Road& r, double s, double lat);         // pavement height (with banking)
// +1 / -1: which way (left / right of +s) an edge faces out of its lanes.
inline double edgeOut(int side, int edge) { return side == 0 ? (edge == 1 ? -1.0 : 1.0) : (edge == 1 ? 1.0 : -1.0); }

struct Gore {
    const Road* a = nullptr;  // the ramp, whose end is the tip
    int aSide = 0, aEdge = 0;
    double aTip = 0, aEnd = 0;  // stations on a: tip, and where the two have separated
    const Road* b = nullptr;
    int bSide = 0, bEdge = 0;
    double b0 = 0, b1 = 0;  // station range on b
    bool yellow = false;    // the two travel opposite ways (a median gore: yellow lines, no chevrons)
};
// The gore of a ramp end's branch onto `host` (the road it records); false
// if the two don't run alongside there.
bool branchGore(const Road& ramp, int end, const Road& host, Gore& out);
// The gores of every ramp end among these roads whose branch road is too.
std::vector<Gore> branchGores(const std::vector<const Road*>& roads);
// Ramps fanning out side by side from a stem's end (each seated on it):
// each records its neighbour across the edges that face each other.
void fanBranches(const std::vector<Road*>& ramps, const Road& stem, double sStem);
// Along its branch's gore the ramp lies on the carriageway's surface: its
// height and banking taken from it, easing back to its own over `ease` m.
void shareSurface(Road& ramp, int end, const Road& host, double ease = 40.0);

// A station range of a road where an outer shoulder (side 0: right of +s,
// 1: left) gives way to a gore.
struct GoreSpan { double s0, s1; int side; };
std::vector<GoreSpan> goreSpans(const Road& r, const std::vector<Gore>& gores);

// Walks a gore from its tip: per step the two lane-edge points (x, y, z)
// and the gap between them.
struct GoreStep { double ax, ay, az, bx, by, bz, gap, sa, sb, nx, ny; };  // n: a's edge, outward (toward b)
std::vector<GoreStep> goreSteps(const Gore& g, double step);

}  // namespace rg
