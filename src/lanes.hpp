#pragma once
// Cross-section of a road along its length.
//
// Each side is a list of lanes from the road's reference line outward, every
// lane with a kind and a width that varies along the road. Side 0 lies right
// of the reference line and carries traffic in +s, side 1 lies left and
// carries traffic in -s (right-hand traffic).
//
//   divided road:  [median half][inner shoulder][bays][through lanes][added lanes][outer shoulder]
//   two-way road:  [bays][through lanes][added lanes][outer shoulder]
//   one-way ramp:  side 0 [lane][added lanes][shoulder], side 1 [left shoulder]
//
// A one-way road has no traffic on side 1: its reference line is its left
// lane edge. Every lateral question (where a lane edge, the paved edge, a
// shoulder lies) is answered here from the lanes, the same way for all of
// these, and so is which line is painted between two lanes.
#include <cstdint>
#include <vector>

namespace rg {

enum class LaneKind : uint8_t {
    Median,    // the middle of a divided road (grass or paved), half of it each side
    Shoulder,  // paved, no traffic: outer shoulders, a divided road's inner ones, a ramp's left one
    Bay,       // left-turn bay, between the centre and the through lanes
    Driving,   // through lane
    Aux,       // added lane: climbing / urban lanes, accel / decel lanes, a ramp's extra lanes
};
inline bool carriesTraffic(LaneKind k) { return k == LaneKind::Bay || k == LaneKind::Driving || k == LaneKind::Aux; }

// A lane's width at a station: eased between keys (stations ascending),
// so a taper has no corner at either end; a median's is linear. A repeated
// station is a step; at the step itself the wider value counts (a
// square-ended lane is there at both its ends). Before the first key and
// after the last the end widths hold.
struct WidthKey { double s; float w; };

struct Lane {
    LaneKind kind = LaneKind::Driving;
    std::vector<WidthKey> keys;

    float at(double s) const;
    static Lane constant(LaneKind k, float w);
    // Present on [s0, s1] at width w, opening over taper0 and closing over
    // taper1 (0: a square end); absent outside.
    static Lane span(LaneKind k, float w, double s0, double s1, double taper0, double taper1);
};

// The line painted along a lane boundary.
enum class Marking : uint8_t {
    None,
    Edge,          // solid white just inside the traffic lane: outer edge, a turn bay's edge
    EdgeYellow,    // solid yellow just inside the traffic lane: a divided carriageway's or a ramp's left edge
    LaneLine,      // white dashes between lanes in one direction
    AuxLine,       // wide white dots between the through lanes and an added lane
    CentreDashed,  // yellow dashes: two-way road, one lane each way
    CentreDouble,  // double yellow: two-way road, more lanes
};

// The section two roads share where one carries straight on into the other
// (a node only they meet at): the same on both sides of the joint, so the
// lanes line up. Lanes carry on from the inside out: the first `lanes`
// through lanes and the first `added` added lanes of each side; any others
// end before the joint (or start after it).
struct JointSection {
    int lanes = 1, added = 0;  // per direction
    float laneWidth = 3.5f, outerShoulder = 2.0f, innerShoulder = 0.0f;
    bool divided = false;      // else the median closes before the joint
    bool operator==(const JointSection&) const = default;
};

struct CrossSection {
    std::vector<Lane> side[2];
    bool unmarked = false;  // no painted lines at all (a lane or driveway)
    std::vector<std::pair<double, double>> unmarkedSpans;  // ... or none over these stations (dirt)

    // Standard sections. A road: `lanes` through lanes each way, plus a
    // median (widths from setMedian) and inner shoulders if divided. A ramp:
    // one lane one way with its left shoulder on side 1, or one lane each way.
    static CrossSection road(int lanes, float laneWidth, float outerShoulder, float innerShoulder, bool divided);
    static CrossSection ramp(float laneWidth, float shoulder, float leftShoulder, bool twoWay);

    // Lateral distances outward from the reference line on one side (m).
    // bounds: every lane boundary, lane i from out[i] to out[i + 1].
    void bounds(int sd, double s, std::vector<double>& out) const;
    double travelStart(int sd, double s) const;  // inner edge of the first lane with traffic
    double travelEdge(int sd, double s) const;   // outer edge of the last one (0 with none)
    double pavedEdge(int sd, double s) const;    // outer edge of everything
    double width(int sd, LaneKind k, double s) const;  // all lanes of a kind
    double outerShoulder(int sd, double s) const;
    // The shoulder along the inner edge of a side's lanes (a one-way road's
    // lies across the reference line, on the side with no traffic).
    double innerShoulder(int sd, double s) const;
    double median(double s) const;  // full median, inner shoulders included

    bool divided() const;
    bool traffic(int sd) const;  // any through lane
    bool oneWay() const { return !traffic(1); }
    int count(int sd, LaneKind k) const;
    int lanesAt(int sd, double s) const;  // through and added lanes at least half there
    float laneWidth() const;              // a through lane's width

    // Line painted at station s along the inner edge of lane i of side sd:
    // between it and the lane inside it (lanes not there skipped; past the
    // reference line, the other side's first lane). None where lane i isn't
    // there, or between two traffic lanes unless both are at least half
    // there. A centre line is reported once, on side 0.
    Marking marking(int sd, size_t i, double s) const;

    // A lane in its place: a bay outside the bays already there, an added
    // lane outside the added lanes already there.
    void add(int sd, const Lane& l);
    void removeNewest(int sd, LaneKind k);  // the last one add() placed
    void removeAll(LaneKind k);
    // Median from full widths (inner shoulders included) at stations i * step.
    void setMedian(const std::vector<float>& full, double step);
    // Shapes the road's end (station 0, or L) to a joint: lanes that don't
    // carry on close over dropTaper, the others and the outer shoulders
    // blend to the joint's widths over widthTaper, inner shoulders close
    // over closeTaper where the joint is undivided. (The median itself
    // follows from setMedian.)
    void meet(bool atStart, double L, const JointSection& j, double dropTaper, double widthTaper, double closeTaper);

    // Stations in (s0, s1) where any width changes slope or steps; a step
    // also gets stations just either side of it, a taper a few along it.
    void changes(double s0, double s1, std::vector<double>& out) const;
    uint64_t hash() const;
};

}  // namespace rg
