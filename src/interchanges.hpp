#pragma once
// Layer 6: service interchanges, where a freeway exchanges traffic with an
// ordinary road. Built from ramps: one-lane, one-way roads that leave or join
// the freeway on an auxiliary (deceleration / acceleration) lane and meet the
// other road at a terminal junction. Ramps get a real clothoid alignment and
// an engineered profile like any road.
//
// Families (parametric, chosen by context):
//   diamond              - freeway crossing a road: two terminals on the
//                          crossroad, each a stop-controlled crossroads,
//                          a signalized one, or a roundabout ("dogbone")
//   parclo A2            - diamond with loop on-ramps for the busy left turns
//   trumpet              - a road (spur, or a freeway at a hub) ending at a
//                          freeway: loop + semi-direct ramp, one bridge
//   cloverleaf           - two freeways crossing at a hub
#include "router.hpp"

namespace rg {

// A freeway as ramps see it: one road, or two roads meeting at a hub (a
// through route), as one chain with stations c in [0, length]. Side 0 is the
// carriageway travelling +c. Aux lanes are added to the underlying roads,
// mirrored where a road runs against the chain, and can be undone.
class FwView {
public:
    static FwView single(Road& r);
    // a arrives at the hub, b leaves it (either may be oriented either way)
    static FwView chain(Road& a, Road& b, V2 hub);

    double length() const { return length_; }
    Pose at(double c) const;  // heading along +c
    double z(double c) const;
    double halfWidth(double c) const;  // centreline to outer shoulder edge
    bool ground(double c) const;
    float laneWidth() const { return parts_[0].r->xs.laneWidth(); }
    // Point on the boundary between the through lanes and the outermost lane
    // (the aux lane, once added) of a side; returns its signed lateral (+ = left of +c).
    double gore(int side, double c, V2& out) const;
    // Outer edge of a side's lanes (aux lanes included): signed lateral, and
    // the surface's height there (with the freeway's banking).
    double laneEdge(int side, double c, double& zEdge) const;
    // An added lane on [c0, c1], opening and closing over the tapers. Past
    // an end of the view it carries on into the road joined on there (see
    // beyond), or closes before the joint if there is none.
    void addAux(int side, double c0, double c1, double taper0, double taper1);
    // The road at one end of the view (front = at c 0): that end's link.
    const EndLink& endLink(bool front) const;
    // The linked road `r`, carrying on past that end, for added lanes only.
    void beyond(Road& r, bool front);
    // Records a ramp end's branch at the gore at c on a side (the end that
    // leaves: 0, joins: 1), and lays the ramp on the lanes' surface along it.
    void seat(Road& ramp, int end, int side, double c) const;
    size_t mark() const { return undo_.size(); }
    void undoTo(size_t m);
    double nearest(V2 p) const;
    const std::vector<V2>& pts() const { return pts_; }
    bool contains(const Road* r) const;

private:
    struct Part { Road* r; bool rev; double c0, c1; };
    std::vector<Part> parts_;
    std::vector<Part> beyond_;  // linked roads past the ends (c < 0 or > length)
    double length_ = 0;
    std::vector<V2> pts_;
    std::vector<std::pair<Road*, int>> undo_;
    const Part& part(double c, double& s) const;
    void build();
};

struct RampRequest {
    FwView* fw = nullptr;
    int side = 0;               // carriageway: 0 travels +s (right of the reference line), 1 travels -s
    double station = 0;         // where the ramp leaves / joins the freeway (gore)
    bool on = false;            // on-ramp (to the freeway), else off-ramp
    V2 terminal;                // where it ends / starts at the other road
    V2 terminalLead;            // a point before the terminal that sets the approach heading
    double terminalZ = 0;       // the other road's level there
    double plateau = 30;        // near-flat length at the terminal (m)
    std::vector<V2> via;        // if set, replaces terminalLead: path points between the gore's lead and the terminal
};

// Direction of a ramp's straight lead from its gore point G (where it meets
// the through lanes' edge at station c): along the carriageway (downstream
// for an off-ramp, upstream for an on-ramp), turned out just enough that the
// first `len` m stay clear of the lanes' actual edge (curves, median
// changes, other aux lanes) and open slowly from it.
V2 leadDir(const FwView& F, int side, double c, bool on, V2 G, double len);

// A branch starting or ending on a stem's cut end (a freeway T's stem, a
// trumpet's spur): over its last `blend` m it is brought onto the stem's
// actual surface there, its height to the stem's (banked) surface at its
// own lateral position and its banking to the stem's, so the two meet
// without a step however the stem is superelevated.
void seatOnStem(Road& branch, const Road& stem, double sStem, double blend = 80.0);

// Adds the auxiliary lane the freeway needs for this ramp (decel lane
// before an off-ramp gore, accel lane after an on-ramp merge).
void addAuxFor(FwView& F, const RampRequest& rq);
// Lateral offset of the freeway lane edge next to that aux lane (m, + = left).
double gorePoint(const Road& fw, int side, double s, V2& out);

// Builds the ramp; `ok` false if it can't be made to work (too steep, ...).
Road buildRamp(const Params& P, const Terrain& T, const RampRequest& rq, int id, bool& ok);
// Adds the aux lane and builds the ramp, undoing the lane if it fails.
bool attachRampTo(const Params& P, const Terrain& T, const RampRequest& rq, int id, Road& out);


// Profile constraints of a ramp of length L: the freeway's level at the gore
// (and alongside it for a while), the terminal's level over a short plateau.
std::vector<ProfileConstraint> rampConstraints(const FwView& F, int side, double station, bool on, double L, double terminalZ,
                                               double plateau);

// Where a ramp still runs within a few metres of the freeway's lanes (next
// to the gore), its height is held to the freeway's edge: the two pavements
// meet there with no step.
std::vector<ProfileConstraint> parallelConstraints(const FwView& F, int side, bool on, const Alignment& al);
// Where a ramp (lane width lw, reference line its left lane edge) runs with a
// lane edge on one of `nb`'s, it is held to that road's height there.
// Only the stretch from the ramp's start (fromStart) or end, while it lasts.
std::vector<ProfileConstraint> besideConstraints(const Alignment& al, double lw, const std::vector<const Road*>& nb, bool fromStart);

// Samples an alignment into a ramp-like road (one lane one way, or one lane
// each way for a spur) and fits its profile; ok = all constraints met and
// grade <= maxGrade.
Road finishRamp(const Params& P, const Terrain& T, const Alignment& al, const EdgeKey& key, bool twoWay,
                std::vector<ProfileConstraint> cons, const std::vector<std::pair<double, double>>& bridges, double maxGrade,
                bool& ok);
// Where a polyline first crosses another (station on `a`), or -1.
double firstCrossing(const Road& a, const std::vector<V2>& b);
// Station on a road nearest to a point.
double nearestStation(const Road& r, V2 p);

}  // namespace rg
