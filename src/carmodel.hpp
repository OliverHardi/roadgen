#pragma once
// The cars' models (assets/cars/<name>.glb): a body node with its four
// wheels as child nodes, +y up, +z forward (+x the car's left), every
// material sampling one colour palette (baked into the vertices here).
// Scaled to the car's real size (its length: a table by name), put on its
// own frame (physics.hpp's CarSpec: from the ground under its middle at
// rest), and measured into the driven car's build: wheels (where, how big),
// the body's size, cabin and hull.
#include <string>
#include <vector>

#include "physics.hpp"

namespace rg {

// A vertex: in its part's frame (the body's: the car's; a wheel's: about its
// centre, the car's axes), its colour (alpha: 0 a light, 1 anything else), the part
// (0 the body, 1..4 the wheels: front left, front right, rear left, rear right;
// over it its material: + 8 kind (0 plain, 1 paint, 2 glass, 3 light), + 32 roughness,
// + 1024 metalness (each 0..31)).
struct CarVertex { float x, y, z; uint32_t rgba; float part; float nx, ny, nz; };  // n: the model's (smoothed) normal, in its part's frame
static_assert(sizeof(CarVertex) == 32);

struct CarModel {
    std::string name;
    std::vector<CarVertex> verts;  // triangles
    CarSpec spec;
    // Its headlights (the front lights' middles, left and right; in its frame, just ahead of their glass).
    float lamps[2][3] = {{0.6f, 0.65f, 2.3f}, {-0.6f, 0.65f, 2.3f}};
    float wheelAt[4][3] = {};  // its wheels' centres at rest (in its frame)
};

// The models there (their names, sorted).
std::vector<std::string> carModelNames();
// False (and why, on stderr) if it can't be read or isn't laid out so.
bool loadCarModel(const std::string& name, CarModel& out);

// A traffic car's mesh from a model (traffic.hpp's kinds; trafficmodel.vert):
// its wheels where they sit at rest, in the traffic's frame (x forward, y
// left, z up, from the ground under its middle); the near version's wheels
// keep their part (1..4, spun and steered round their centres), the far's
// all the body's (part 0). tris > 0: simplified to about that many triangles (its far
// version). repaint: its paint a shade (+ 32768 on the part), for the
// car's own colour over it (that shade times 2).
std::vector<CarVertex> trafficMesh(const CarModel& m, size_t tris, bool repaint);

}  // namespace rg
