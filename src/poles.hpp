#pragma once
// Utility lines along some of the roads, for the 3D view.
//
// Freeways (some of them): steel lattice towers carrying a double circuit
// (three arms a side) and an earth wire, about 340 m apart, 20-50 m out
// from the pavement (wandering with distance along the road). Highways and
// country roads (some of them): wooden poles just past the verge, a
// crossarm with three conductors and a telephone cable below, about 40 m
// apart (closer on tight curves, so the wires keep to the roadside).
//
// Which roads: a hash of the road (half the freeways and highways, a third
// of the paved country roads; no ramps or spurs), on one side, the same
// side all along. A pole or tower stands only on the road's own ground
// (the stamp: its feet on the graded ground, each tower leg on its own),
// not on a bridge, tunnel, wall, water or near another road; where one
// can't stand nearby, the line breaks (a gap too long to string), and a
// wooden line breaks where a span would pass under another road's bridge.
// A wooden line's end poles are guyed back into the ground.
//
// Planned on the workers once the road's stamp is in (planPoles), drawn
// with the road's meshes (buildPoles: in its 512 m cells, at the cell's
// detail) and the wires as thin lines of their own (buildWires: a shader
// keeps them at least a fraction of a pixel wide, fading with how much
// of it the wire would really cover).
#include <cstdint>
#include <vector>

#include "earthworks.hpp"
#include "mesh.hpp"
#include "router.hpp"

namespace rg {

enum PoleKind : int { kNoPoles = -1, kWoodPole = 0, kSteelTower = 1 };

struct PoleSite {
    double x, y, z;      // foot (the ground there; a tower: the highest of its legs' ground)
    V2 dir;              // along the line here (unit; the crossarms across it)
    float h;             // height over z
    float legZ[4] = {};  // a tower: each leg's ground under z (corners -u-v, +u-v, +u+v, -u+v)
    bool extra = false;  // a wooden pole's transformer
    // A wooden line's end pole: guyed back (two guy wires, from under the
    // arm and from the phone cable, down to an anchor in the ground beyond
    // it, a yellow guard over their lower end). The anchor's foot.
    bool guyed = false;
    double ax = 0, ay = 0, az = 0;
};

// Poles strung one to the next.
struct PoleLine {
    int kind = kNoPoles;
    std::vector<PoleSite> poles;
};

// Another road near this one (to keep clear of): its centreline and half width.
struct NearRoad {
    std::vector<V2> pts;
    double hw = 0;
    Box box;
    std::vector<uint8_t> kind;  // RoadKind per point (a wooden line doesn't string under its bridges)
};

// The kind of line along a road (kNoPoles: none) and the side (+1: its left).
int poleKind(const Road& r, int* side = nullptr);
std::vector<PoleLine> planPoles(const Road& r, const Stamp& st, const Terrain& T, const Earthworks& ew, const Claims& claims,
                                const std::vector<NearRoad>& near);
// The poles' geometry at a detail (0 full, 1 plainer, 2 far: towers only, as silhouettes).
void buildPoles(const std::vector<PoleLine>& lines, Builder& B, int lod);
// The wires (packed WireVtx, 6 a segment) at a detail (none at 2; wooden lines' at 0 only).
struct WireVtx { float x, y, z, tx, ty, tz, side, radius; };
void buildWires(const std::vector<PoleLine>& lines, std::vector<uint8_t>& out, double ox, double oy, int lod);

}  // namespace rg
