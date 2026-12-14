#pragma once
#include <vector>

#include "noise.hpp"

namespace rg {

// Renders a square of terrain (origin = lower-left corner, size in meters)
// into a res x res RGBA image: elevation tint + hillshade + optional contours.
// Row 0 is the lowest y.
std::vector<uint8_t> renderTerrainImage(const Terrain& T, V2 origin, double size, int res, bool contours, bool showWilds = false);

}  // namespace rg
