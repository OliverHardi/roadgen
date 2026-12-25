#pragma once
// The lane graph: every lane traffic can drive, as a path along its centre
// in the direction of travel, and how the lanes join.
//
// Road lanes come from each road's cross-section over its drawn stretches
// (off the junction surfaces): every lane with traffic (through, turn bay,
// added lane) is a path wherever it's at least half its width there, so a
// lane that opens or closes along the road is a path of its own. Right-hand
// traffic: side 0 runs toward +s, side 1 toward -s.
//
// Junctions join the lanes arriving at a leg's mouth to the lanes leaving
// the other legs' mouths by turn paths (cubic curves tangent to both):
// straight on lane for lane (from the inside out), left turns from the
// innermost lane into the innermost, right turns from the outermost into
// the outermost; no U-turns (nor turns sharper than 130 degrees).
// Lane changes: a road lane's neighbours on the same side of its road, and
// where along it they run beside it. A turn carries how it is controlled: a signal
// group (signals.hpp), a stop or give-way line on its leg, or nothing.
// Roundabouts: one ring lane, counter-clockwise, in arcs between the legs'
// entries and exits, entry paths (giving way) and exit paths.
//
// Where lanes meet along the road (a ramp parting from or joining a
// carriageway at its gore, a turn bay or added lane opening or closing),
// a lane end with nothing after it merges into the nearest lane heading the
// same way, and a lane start with nothing before it splits off the nearest
// one: links at a point along that lane, not only at its end.
#include <cstdint>
#include <memory>
#include <vector>

#include "intersections.hpp"
#include "router.hpp"

namespace rg {

struct LP3 { double x, y, z; };

enum LaneType : uint8_t { kLaneRoad, kLaneTurn, kLaneRing, kLaneEntry, kLaneExit };
enum LaneWait : uint8_t { kWaitNone, kWaitYield, kWaitStop, kWaitSignal };
enum LinkType : uint8_t { kLinkNext, kLinkSplit, kLinkMerge };
enum ConflictRule : uint8_t { kGo, kYield, kFirstCome };

struct LaneLink {
    int to = -1;
    float at = 0;    // where along this lane (m from its start) it leaves
    float toAt = 0;  // where along `to` it arrives
    uint8_t type = kLinkNext;
};

struct LanePath {
    std::vector<LP3> pts;   // centre line, in the direction of travel
    std::vector<float> s;   // distance along it at each point
    uint8_t type = kLaneRoad;
    EdgeKey road;           // a road lane's road
    int side = 0, index = 0;  // ... its side and lane (CrossSection::side[side][index])
    bool bay = false;       // ... a turn bay (turns only, not straight on)
    int ix = -1;            // a junction path's junction (index into the list given)
    uint8_t wait = kWaitNone;  // a junction path: what it waits for before entering
    int8_t group = -1;      // ... the signal group, for kWaitSignal
    uint8_t sigOffset = 0;  // ... its junction's offset into the signal cycle (/256: signalOffset)
    int8_t turn = 0;        // ... left (1), straight on (0), right (-1)
    int src = -1;           // ... the lane it comes from (-1: a ring arc)
    // ... where it meets the junction's other paths (crossing them or
    // merging into the same lane; not those it parts from or follows on
    // from): at `at` along it, `otherAt` along `other`, where the two are
    // first within 2.2 m. rule: who goes first (kGo: this one, kYield: the
    // other, kFirstCome: whichever got to its line first, an all-way stop).
    struct Conflict { int other; float at, otherAt; uint8_t rule; };
    std::vector<Conflict> conflicts;
    float speed = 13.9f;    // m/s: the road's
    float drive = 13.9f;    // ... or slower round its tightest bend (its heading's turn over 6 m: 3 m/s^2 across), at least 4
    std::vector<LaneLink> out;
    int in = 0;             // links arriving
    // A road lane's road station at each point; and the lanes running
    // alongside it (lane changes): over [from, to] along this one, `lane`
    // is beside it on the left or right, at `at` along it where this one is
    // at `from`.
    std::vector<float> rs;
    struct Beside { int lane; float from, to, at; bool left; };
    std::vector<Beside> beside;
    double length() const { return s.empty() ? 0.0 : s.back(); }
};

struct LaneGraph {
    std::vector<LanePath> lanes;
    // Checks (filled by buildLaneGraph).
    struct Loose { LP3 p; int lane; bool start; bool roadEnd; };  // roadEnd: where its road ends (a dead end on purpose)
    std::vector<Loose> loose;
    int offPavement = 0;  // junction paths leaving their junction's pavement
    std::vector<int> offAt;  // ... which
    int sharp = 0;        // junction paths tighter than 4 m radius
    int uturns = 0;       // at dead ends
    int conflicts = 0, conflictPairs = 0;  // conflict points (each pair counted once), pairs of paths checked
};

LaneGraph buildLaneGraph(const std::vector<const Road*>& roads, const std::vector<Intersection>& ixs);
struct Stamp;
// The junction paths' heights onto their pads' surfaces (padHeight: as the
// pad's drawn and collides), where the junction's stamp is given (by index,
// as the junctions'); they come eased end to end, which on a sloping pad
// (a raised junction, an overpass's terminal) floats or sinks mid-way.
// The largest change (m), for checking.
double drapeOnPads(LaneGraph& g, const std::vector<std::shared_ptr<const Stamp>>& pads);
// Statistics and problems found (RG_LANES).
void reportLaneGraph(const LaneGraph& g);

}  // namespace rg
