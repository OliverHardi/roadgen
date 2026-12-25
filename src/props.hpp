#pragma once
// Roadside props: things that stand by (or on) the road and go over when the
// driven car hits them: the signs on posts (signs.hpp: their assemblies,
// near), channelizer drums (wide orange barrels on a ballast ring) in a row
// down each exit ramp's gore, and white delineator posts now and then along
// a double yellow centre line (a multi-lane undivided highway's).
//
// Each is its own small mesh in its own frame (from its foot: x across, y
// the way it faces, z up) with its collision as a few boxes. Standing, it's
// drawn with the road it belongs to (View3D: per road cell, the full
// detail's); near the car it's a sleeping physics body; once hit it's loose:
// drawn where its body is, and left lying where it comes to rest. The small
// ones are thrown clear as they're hit (not run over).
#include <cstdint>
#include <vector>

#include "gores.hpp"
#include "mesh.hpp"
#include "physics.hpp"

namespace rg {

struct Road;

struct Prop {
    uint64_t id = 0;          // (View3D: from its road and where it stands)
    double x = 0, y = 0, z = 0;  // its foot (world): its frame's origin
    double yaw = 0;           // its x axis's heading (its y: the way it faces)
    float base = 0;           // its collision's lowest point over the foot (it sits on the ground there)
    std::vector<uint8_t> verts;   // road vertices (kVtxBytes), in its frame
    std::vector<uint8_t> panels;  // sign panels (SignVtx), in its frame
    std::vector<PhysPropBox> boxes;
};

// The drums and posts a road gets: along its exit gores (gores whose ramp is r) and,
// on a two-way undivided road, stretches of its centre line chosen by seed
// (within `ranges`, the parts of it drawn; clear of junction mouths and gores).
void buildCones(const Road& r, uint64_t seed, const std::vector<std::pair<double, double>>& ranges, const std::vector<GoreSpan>& spans,
                const std::vector<Gore>& gores, const std::vector<double>& mouths, std::vector<Prop>& out);

// A prop's vertices placed: rotation R (row major: world from its frame)
// and its foot at (fx, fy, fz), from the mesh origin (ox, oy); appended.
void placeProp(const Prop& p, const double R[9], double fx, double fy, double fz, double ox, double oy, std::vector<uint8_t>& verts,
               std::vector<uint8_t>& panels);
// Standing: its frame turned by its yaw.
void standingFrame(const Prop& p, double R[9]);

}  // namespace rg
