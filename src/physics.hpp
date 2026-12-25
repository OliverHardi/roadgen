#pragma once
// Collisions (Jolt Physics, double precision): the static world in 64 m
// cells around where things move, and the bodies that move in it.
//
// A cell holds the ground as drawn (ground.hpp: the terrain with the
// earthworks on it) as a height field on the terrain's own 2 m grid, and
// the paved surfaces as one mesh: each road's pavement from its stamp
// (centre height, banking, paved width, between its samples; a grass
// median left to the ground), the gravel verges either side, and the
// junction pads (their surface: padHeight; a roundabout's island left to
// the ground). Each triangle belongs to the cell its centre is in. Cells
// are made on the workers (makeCell) and added on the main thread.
//
// Jolt is y-up; the world here is z-up: (x, y, z) here is (x, z, -y) there.
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "earthworks.hpp"
#include "noise.hpp"

namespace rg {

constexpr double kPhysCell = 64.0;

struct PhysVec { double x = 0, y = 0, z = 0; };
// A solid box standing on the line a..b (its bottom's centre line), w
// across and h up (a == b: w x w).
struct PhysBox { PhysVec a, b; float w, h; };
// One box of a prop (props.hpp): its centre and half extents in the prop's
// frame (from its foot: x across, y the way it faces, z up), its mass (kg).
struct PhysPropBox { float c[3], half[3], mass; };

// The cell a point is in (its key: Physics' cells are keyed so).
inline uint64_t physCellKey(double x, double y) {
    const int64_t cx = (int64_t)std::floor(x / kPhysCell), cy = (int64_t)std::floor(y / kPhysCell);
    return ((uint64_t)(uint32_t)(int32_t)cx << 32) | (uint32_t)(int32_t)cy;
}

// A cell's shapes, ready to add (opaque: Jolt's shapes).
struct PhysCell;
struct PhysCellDeleter { void operator()(PhysCell*) const; };
using PhysCellPtr = std::unique_ptr<PhysCell, PhysCellDeleter>;

// The cell at (cx, cy) (its corner at cx * kPhysCell, cy * kPhysCell):
// stamps and sites that may reach it. Triangles in it (for checking).
PhysCellPtr makePhysCell(const Terrain& T, const Earthworks& ew, const std::vector<std::shared_ptr<const Stamp>>& stamps,
                         const std::vector<std::shared_ptr<const Site>>& sites, int64_t cx, int64_t cy, size_t* tris = nullptr);

// The driven car's build. Its frame: x to its left, y up, z forward (as
// Jolt's, and glTF's), from the ground under its middle at rest (m). The
// defaults: a mid-size sedan (1.82 x 4.65, 2.70 wheelbase).
struct CarSpec {
    float halfW = 0.91f, halfL = 2.325f;
    float sill = 0.18f, belt = 0.92f, roof = 1.45f;  // the body's bottom, the cabin's sill, the roof
    float cabinFront = 0.75f, cabinRear = -1.35f, cabinHalfW = 0.78f;  // (z of the windscreen's foot, the rear window's)
    float frontAxle = 1.375f, rearAxle = -1.325f;
    float trackFront = 0.78f, trackRear = 0.78f;  // half tracks
    float wheelR = 0.32f, wheelW = 0.215f;
    float comY = 0.52f, comZ = 0.25f;  // centre of mass
    float mass = 1400.0f;
    // The body's collision: the convex hull of these points (x, y, z
    // triples; a model's body), else the boxes (carBoxes' first three).
    std::vector<float> hull;
};

// A car part's pose in the world: p_world = r (3 x 3, row major) * p + t, p in its frame.
struct PartPose { double r[9], t[3]; };

class Physics {
public:
    Physics();
    ~Physics();
    Physics(const Physics&) = delete;
    Physics& operator=(const Physics&) = delete;

    // Static cells, by key (replacing the one there was).
    void addCell(uint64_t key, PhysCellPtr cell);
    void removeCell(uint64_t key);
    bool hasCell(uint64_t key) const;
    // Things standing in a cell (barriers, rails, walls, posts) as one
    // static body of boxes (replacing what there was; none: removed).
    void setSolids(uint64_t key, const std::vector<PhysBox>& boxes);
    size_t cells() const;

    // Nearest hit along a ray (dir's length: how far), its normal.
    bool raycast(PhysVec from, PhysVec dir, PhysVec& hit, PhysVec& normal) const;
    // The static world's height under (x, y), looking down from z for `depth` m (none: false).
    bool groundBelow(double x, double y, double z, double depth, double& ground) const;

    // A sphere moved from `from` by `delta` against the static world,
    // sliding along what it meets (a few times); pushed out where it starts
    // inside something. Where it ends.
    PhysVec slideSphere(PhysVec from, PhysVec delta, double radius, bool ignoreCar = true) const;

    // The car (one): a mid-size sedan's body on four wheels (Jolt's wheeled vehicle),
    // placed at `at` (its wheels' contact level) heading `yaw` (0 east,
    // counter-clockwise), standing still.
    void placeCar(PhysVec at, double yaw);
    // Its build (from the next placeCar on).
    void setCarSpec(const CarSpec& spec);
    const CarSpec& carSpec() const;
    // Its body (its frame as CarSpec's) and four wheels (front left, front
    // right, rear left, rear right; each its frame turned so: x to the
    // car's left, y up, z forward, about the wheel's centre, spun and
    // steered), as drawn now (between steps). False: no car.
    bool carPoses(PartPose out[5]) const;
    bool hasCar() const;
    void removeCar();
    // Driver input: throttle (-1..1, negative: reverse), steering (-1 left
    // .. 1 right), brake and handbrake (0..1).
    void driveCar(double throttle, double steer, double brake, double handbrake);
    PhysVec carPosition() const;
    double carYaw() const;     // heading of its nose
    double carSpeed() const;   // m/s along its nose (negative: backing)
    double carRpm() const;
    int carGear() const;
    double carTilt() const;
    // The parts to draw: the body's underside and sides, the cabin, the four wheels, as boxes' corners
    // (bit 0: +right, 1: +forward, 2: +up).
    std::vector<std::array<PhysVec, 8>> carBoxes() const;
    // Its wheels on the ground: where each touches, the way it rolls (unit, level), its width (m).
    struct WheelContact { PhysVec at, fwd; double width; };
    std::vector<WheelContact> carWheelContacts() const;

    // Moving bodies: handles (indices), their positions.
    int addSphere(PhysVec at, double radius, double mass = 1.0);
    int addBox(PhysVec at, PhysVec half, double mass = 1.0);
    PhysVec position(int body) const;
    void removeBody(int body);
    // A roadside prop: its boxes, its foot at `foot`, its x axis heading yaw.
    // Made asleep (it stays put until something hits it).
    int addProp(PhysVec foot, double yaw, const std::vector<PhysPropBox>& boxes);
    // Where it is: its frame's rotation (row major: world from its frame)
    // and its foot. False (and nothing set) while it sleeps.
    bool propPose(int body, double R[9], PhysVec& foot) const;
    // A body's velocity set (m/s; and its spin, rad/s about the world axes), woken.
    void setVelocity(int body, PhysVec v, PhysVec spin);
    // Another car: a box (its middle on the ground at `at`, heading yaw,
    // nose up pitch; len, width, height; its underside from `sill` up),
    // moved where it's put (kinematic: it pushes, it isn't pushed) until
    // made a free body (dynamic: from velocity `vel`).
    int addCarBox(PhysVec at, double yaw, double pitch, double len, double width, double height, double sill, double mass);
    void moveCarBox(int body, PhysVec at, double yaw, double pitch, double dt);  // (there dt from now)
    void freeCarBox(int body, PhysVec vel);
    // A body's pose: its frame's origin (a car box's: the ground under its middle), heading, pitch, roll (its left side up).
    void pose(int body, PhysVec& at, double& yaw, double& pitch, double& roll) const;
    // The bodies the driven car has come into contact with since the last
    // call, and how fast (m/s, the two's speeds toward each other).
    std::vector<std::pair<int, double>> takeCarHits();
    void step(double dt);

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

}  // namespace rg
