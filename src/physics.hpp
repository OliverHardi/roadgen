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

    // A sphere moved from `from` by `delta` against the static world,
    // sliding along what it meets (a few times); pushed out where it starts
    // inside something. Where it ends.
    PhysVec slideSphere(PhysVec from, PhysVec delta, double radius, bool ignoreCar = true) const;

    // The car (one): a mid-size sedan's body on four wheels (Jolt's wheeled vehicle),
    // placed at `at` (its wheels' contact level) heading `yaw` (0 east,
    // counter-clockwise), standing still.
    void placeCar(PhysVec at, double yaw);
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

    // Moving bodies: handles (indices), their positions.
    int addSphere(PhysVec at, double radius, double mass = 1.0);
    int addBox(PhysVec at, PhysVec half, double mass = 1.0);
    PhysVec position(int body) const;
    void removeBody(int body);
    void step(double dt);

private:
    struct Impl;
    std::unique_ptr<Impl> m_;
};

}  // namespace rg
