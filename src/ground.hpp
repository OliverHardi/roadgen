#pragma once
// The ground as drawn: the terrain with the roads' and junctions' earthworks
// on it (their stamps) and, inside a grading site, its solution (tunnels
// still buried), on a grid. The terrain tiles and the physics world's
// ground both come from here, so they agree.
#include <cstdint>
#include <memory>
#include <vector>

#include "earthworks.hpp"
#include "noise.hpp"

namespace rg {

struct GroundGrid {
    std::vector<float> h;          // the ground
    std::vector<float> nat;        // ... before the earthworks
    std::vector<float> forest;     // the woods' floor (natural)
    std::vector<float> cleared;    // ... cleared by the earthworks (for trees)
    std::vector<float> influence;  // how much any stamp shapes each sample (0..1)
};

// nx x ny samples at (x0 + i * spc, y0 + j * spc); woods: also the forest
// channels (else only h and nat).
void groundGrid(const Terrain& T, const Earthworks& ew, const std::vector<std::shared_ptr<const Stamp>>& stamps,
                const std::vector<std::shared_ptr<const Site>>& sites, int nx, int ny, double x0, double y0, double spc, GroundGrid& g,
                bool woods = true);

}  // namespace rg
