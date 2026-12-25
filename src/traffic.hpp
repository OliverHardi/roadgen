#pragma once
// Traffic: cars driving the lane graph round a focus (the camera), as
// agents (no physics): each on a lane at a distance along it, a speed, its
// route a few lanes ahead (chosen as it goes: at a split or a junction any
// way on, straight on more often).
//
// Following: the intelligent driver model (IDM) against what's ahead on its
// route (the next car, within 200 m, through the lanes it'll take), slowing
// for slower lanes ahead (turns: their curvature, 3 m/s^2 across) as if a
// car went at that speed where they start, and for a dead end (stopping
// at its end, then gone).
//
// Junctions (the lane graph's conflict points): before a junction path a
// car may enter it or not, and if not stops at its line. A red light
// stops it; amber too, unless it can't stop in time; a stop sign until
// it has stopped (a second), then at an all-way stop until those there
// before it have gone. Then it goes only if no car with the right of
// way would be at a conflict point while it is (by the times each would
// get there and be past, at their speeds now; cars coming up to the
// path counted unless they must stop first): permissive lefts wait for
// oncoming traffic, roundabout entries for the ring, minor legs for the
// major road. Once near its line and let go it's committed (no second
// thoughts). After 10 s waiting it grows impatient: the margins shrink,
// gone by 30 s. And at each conflict point the car that will get there
// first (by their speeds now, both near) goes, the other stops short; a
// car stopped short doesn't hold up a moving one; about even, the rule's
// way.
// Lane ends merging into another lane (a ramp, a lane closing) the same:
// wait at the end for a gap. Lane changes (MOBIL), the zipper and the
// route's steps across: laneChanges().
//
// Cars come in on road lanes within `radius` of the focus (as many as
// `perKm` a lane-km), out of sight range once the area is full (300 m
// out), and go past radius + 150 m. When the lane graph is built again,
// each car keeps its lane where it's still there (the same ends), else
// goes.
#include <algorithm>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

#include "lanegraph.hpp"
#include "math.hpp"
#include "signals.hpp"

namespace rg {

// The kinds of car: the models (assets/cars, carmodel.hpp), at real sizes
// (m): a body from its sill to its beltline the whole length, a cabin over
// it from cabinFront back to cabinRear (x along the car from its middle),
// the wheels on two axles. The sizes here stand in till the models are read
// (View3D::buildTrafficMesh: measured from each).
struct CarKind {
    const char* name;
    float len, width, height;      // overall
    float sill, belt;              // the body's bottom and top (the cabin's sill)
    float cabinFront, cabinRear, cabinInset;  // (inset: each side, in from the body's)
    float frontAxle, rearAxle, track, wheelR;
    float share;                   // of the cars spawned
};
inline CarKind kCarKinds[] = {
    {"armor", 5.00f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.45f, -1.45f, 1.58f, 0.33f, 0.04f},
    {"coupe", 4.60f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.33f, -1.33f, 1.58f, 0.33f, 0.12f},
    {"fenyr", 4.50f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.30f, -1.30f, 1.58f, 0.33f, 0.08f},
    {"ghini", 4.50f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.30f, -1.30f, 1.58f, 0.33f, 0.08f},
    {"italia", 4.55f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.32f, -1.32f, 1.58f, 0.33f, 0.08f},
    {"jeep", 4.30f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.25f, -1.25f, 1.58f, 0.33f, 0.10f},
    {"kamaro", 4.80f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.39f, -1.39f, 1.58f, 0.33f, 0.10f},
    {"lamb", 4.60f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.33f, -1.33f, 1.58f, 0.33f, 0.06f},
    {"mobil", 4.70f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.36f, -1.36f, 1.58f, 0.33f, 0.12f},
    {"police", 5.00f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.45f, -1.45f, 1.58f, 0.33f, 0.04f},
    {"rally", 4.10f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.19f, -1.19f, 1.58f, 0.33f, 0.06f},
    {"van", 5.10f, 1.85f, 1.45f, 0.17f, 0.90f, 0.75f, -1.40f, 0.10f, 1.48f, -1.48f, 1.58f, 0.33f, 0.12f},
};
inline constexpr int kCarKindCount = (int)(sizeof(kCarKinds) / sizeof(kCarKinds[0]));

// A step of a car's route: take link `link` of lane `lane`; `lane` is the
// lane the step before arrives on, or one beside it (a lane change first).
struct RouteStep {
    int lane = -1, link = -1;
    bool operator==(const RouteStep& o) const { return lane == o.lane && link == o.link; }
};

// Something on the road that isn't a lane's car: the driven car, a wreck.
// Its middle (on the ground), heading, speed along it, size.
struct TrafficObstacle { double x, y, z, yaw, v, len, width; };

struct TrafficCar {
    uint32_t id = 0;
    int lane = -1;
    uint64_t laneKey = 0;
    double s = 0, v = 0;      // its middle's distance along the lane (m), speed (m/s)
    float len = 4.6f;         // (its kind's)
    uint8_t kind = 0;         // kCarKinds
    uint32_t paint = 0;       // RGBA8
    std::vector<RouteStep> route;  // the steps it'll take, from its lane on
    // A lane change under way: from lane lcFrom (s there = s + lcOff),
    // lcT of the way across (0..1, over lcDur s); lcCool: s till it'll
    // think of another (by choice); lcAgo: s since the last.
    int lcFrom = -1;
    uint64_t lcFromKey = 0;  // (its laneKey: kept when the graph's built again)
    double lcOff = 0, lcT = 1, lcDur = 3, lcCool = 0, lcAgo = 1e9;
    int yieldTo = -1;         // a car beside, waiting to come into this lane, it's letting in (zipper)
    double yieldS = 0;        // ... where (along this lane)
    double missWait = 0;      // s waiting at the latest point of a lane change it must make
    double stuck = 0;         // seconds stopped
    int from = -1;            // the lane it came onto this one from (-1: born here)
    double onFor = 0;         // seconds on this lane
    std::vector<int> committed;  // the lanes ahead it's been let into (junction paths, merges)
    bool committedTo(int lane) const { return std::find(committed.begin(), committed.end(), lane) != committed.end(); }
    int waitLane = -1;        // ... the stop line it has stopped at (the path past it)
    double arrived = -1;      // ... since when (clock)
    // Its pose now (drawn), and the last frame's (motion vectors).
    double x = 0, y = 0, z = 0, yaw = 0, pitch = 0, roll = 0;
    double px = 0, py = 0, pz = 0, pyaw = 0, ppitch = 0, proll = 0;
    bool posed = false;
    // Its wheels: turned (rad, as rolled; and by how much this frame) and
    // the front ones steered (rad, + left), now and last frame.
    double spin = 0, dSpin = 0, steer = 0, psteer = 0;
    // The nearest obstacle ahead on its lane (last step): the gap to it, its speed.
    double blockGap = 1e9, blockV = 0;
    double pause = 0;         // s it stays stopped (bumped by the driven car), then drives on
};

class Traffic {
public:
    bool on = true;
    double perKm = 9.0;       // cars a lane-km
    double radius = 700.0;    // m round the focus
    // IDM: desired time gap (s), minimum gap (m), acceleration and comfortable braking (m/s^2).
    double T = 1.4, s0 = 2.0, accel = 1.6, brake = 2.2;
    SignalParams signals;     // (the lamps': set before update)
    // The driven car and wrecks (set before update): cars brake for them on
    // the lanes they're on, change lanes round them when they're stopped
    // (if there's a lane beside with a gap), else wait.
    std::vector<TrafficObstacle> obstacles;

    // The graph was built again: lanes by their ends; cars on lanes gone go.
    void remap(const LaneGraph& g);
    // dt: seconds since the last call (stepped in at most 0.05 s); now:
    // the clock then (the signals' cycle time, timeShift included).
    void update(const LaneGraph& g, V2 focus, double dt, double now);
    const std::vector<TrafficCar>& cars() const { return cars_; }
    void remove(uint32_t id);  // (a car gone to the physics: a wreck)
    void bump(uint32_t id, double pause);  // (knocked: it stops, for `pause` s at least, then drives on)
    // How it went (RG_TRAFFIC): checks since the start.
    // overlaps: two cars on a lane overlapping (joins: the two came onto it from different lanes in the last 10 s; those aren't yet sorted out).
    // Junctions: entries uncommitted (a car that couldn't stop at its line), on red, past a stop sign without stopping;
    // clashes: steps with two cars in a conflict point at once (each within 1 m of it); stuck: cars stopped over 60 s.
    struct Stats {
        size_t spawned = 0, despawned = 0, deadEnds = 0; double worstOverlap = 0; size_t overlaps = 0, joinOverlaps = 0; double maxStuck = 0;
        size_t entries = 0, uncommitted = 0, onRed = 0, ranStop = 0, clashes = 0, merges = 0, stuck60 = 0;
        // Lane changes by choice and ones a route needs, cars let in (zipper), changes given up (route changed),
        // overlaps with a car that changed lanes in the last 3 s (on its new lane).
        size_t lcChoice = 0, lcNeed = 0, letIn = 0, gaveUp = 0, lcOverlaps = 0;
        size_t poseJumps = 0;
        size_t uturns = 0;  // turned round at a dead end  // cars drawn moving or turning further in a frame than they could
        size_t around = 0;  // lane changes round a stopped obstacle
        size_t obsHits = 0;  // steps with a car overlapping an obstacle (along a lane it's on)
    };
    const Stats& stats() const { return st_; }
    static uint64_t laneKey(const LanePath& L);

private:
    void prepare(const LaneGraph& g);  // per-lane speeds, boxes (once per graph)
    void step(const LaneGraph& g, V2 focus, double dt, double now);
    // May car c, `d` m (its middle) from where it goes onto lane P (at `at`
    // along it: a junction path's start, or where a merge joins), go?
    bool mayEnter(const LaneGraph& g, TrafficCar& c, int P, double d, double at, double now) const;
    // Is lane Q clear of cars (on it or coming onto it, `from` m on along
    // their way) round `at` along it over [t0, t1] s from now? (FirstCome:
    // those waiting at its line before `arrived` count too.)
    bool clearOf(const LaneGraph& g, const TrafficCar& c, int Q, double at, double t0, double t1, bool firstCome, double now) const;
    double timeTo(const TrafficCar& c, double d) const;  // to cover d m from its speed now (accelerating to its lane's speed)
    SignalAspect aspect(const LanePath& P, double now) const;
    std::vector<std::vector<std::pair<int, int>>> predIn_;  // per lane: (lane, link) arriving
    std::vector<uint8_t> ruled_;  // per lane: a junction path with a line (signal, stop, give way) or giving way at a conflict
    void spawn(const LaneGraph& g, V2 focus);
    void pose(const LaneGraph& g, TrafficCar& c) const;
    // The next step from `lane` at `from`: one of its links, or a link
    // (a turn or exit it hasn't) of a lane beside it with room to change
    // lanes first; {-1, -1}: none (a dead end).
    RouteStep nextStep(const LaneGraph& g, int lane, double from, int depth = 0);
    void laneChanges(const LaneGraph& g, double dt);
    // Lane `to` beside lane `from` (or beside one beside it: then the
    // first of the two), the entry of from's beside list; -1: none.
    int besideToward(const LaneGraph& g, int from, int to, double s) const;
    // A gap on lane T at sT for car c? (bsafe: the most either follower or c may have to brake.)
    bool gapOn(const LaneGraph& g, const TrafficCar& c, int T, double sT, double bsafe, double* gain = nullptr) const;
    void changeLane(const LaneGraph& g, TrafficCar& c, const LanePath::Beside& b);
    // Obstacles on lanes (each update): where along the lane, half its length along it, its speed along it.
    struct ObsOn { double s, half, v; };
    std::vector<std::vector<ObsOn>> obsOn_;
    std::vector<int> obsLanes_;  // (the lanes with any)
    void placeObstacles(const LaneGraph& g);
    bool obstacleNear(int lane, double s0, double s1) const;
    std::vector<std::vector<std::pair<int, double>>> ghosts_;  // per lane: cars leaving it mid-change (index, s along it)
    uint64_t steps_ = 0;
    std::vector<TrafficCar> cars_;
    const LaneGraph* prepared_ = nullptr;
    size_t preparedLanes_ = 0;
    std::vector<float> v0_;   // per lane: the speed to drive it at
    std::vector<Box> box_;    // per lane
    std::vector<int> near_;   // road lanes round the focus (spawning)
    double nearLen_ = 0;      // their length within the radius
    V2 nearAt_{1e30, 1e30};
    std::vector<std::vector<int>> onLane_;  // per lane: cars on it, by s (each step)
    std::mt19937 rng_{12345};
    uint32_t nextId_ = 1;
    bool filled_ = false;
    int fillTries_ = 0;
    Stats st_;
};

}  // namespace rg
