#pragma once
// Road signs (MUTCD), for the 3D view.
//
// Every sign is a picture from one texture, assets/signs/atlas.png (made by
// tools/sign_atlas.cpp from the MUTCD images in assets/signs; atlas.txt
// says where each is), on a flat panel facing the traffic it's for: the
// picture in front, plain grey metal behind, its outline cut from the
// picture's alpha. Panels hang on a post (an assembly may stack two: a sign
// and its plaque), the bottom 5 ft over the road's edge (7 ft on a
// freeway), on the verge past the paved edge, the post down into the
// road's earthworks. Sizes by road: conventional, expressway, freeway.
//
// What goes where (each for every direction that drives it, on its right):
//  - curves 10 mph or more under the road's design speed: a Turn (W1-1, to
//    30 mph) or Curve (W1-2) sign with the curve's speed (W13-1P) ahead of
//    it, and chevrons (W1-8) round its outside, spaced by that speed;
//  - speed limits (R2-1: the design speed in mph) past each junction and
//    every 3 km;
//  - "bridge ices before road" (W8-13) before each bridge;
//  - merge (W4-1) before an entrance ramp joins; the exit's speed (W13-2)
//    on an exit ramp past its gore;
//  - stop (R1-1) at each junction leg that stops; "stop ahead" (W3-1)
//    before it on highways; yield (R1-2) at a roundabout's entries and
//    "roundabout ahead" (W2-6) before them; "signal ahead" (W3-3) before a
//    signalized junction; on highways, a side road (W2-2) or crossroad
//    (W2-1) ahead where the road carries on through a junction;
//  - an exit ramp's end at its junction: do not enter (R5-1) both sides
//    of its mouth, facing the junction, and wrong way (R5-1a) both sides
//    50 m up it;
//  - two tight curves less than 600 ft apart one way then the other: one
//    reverse turn / curve sign (W1-3 / W1-4) ahead of them for both;
//  - lane ends (W4-2) before a lane drops; divided highway (W6-1) before
//    a median opens and its end (W6-2) before it closes;
//  - deer crossing (W11-3) now and then on country roads in the woods.
// Not on a bridge or in a tunnel, by an abutment, in a junction or along a
// gore (a sign moves along the road to find room, else there's none); a
// direction's signs keep 30 m apart.
//
// Detail: the post a box, and the panels, within 500 m; a flat post and the
// panels to 2 km; none beyond.
#include <cstdint>
#include <vector>

#include "earthworks.hpp"
#include "gores.hpp"
#include "intersections.hpp"
#include "mesh.hpp"
#include "router.hpp"

namespace rg {

// A sign panel's vertex: position (from the mesh origin), atlas uv, the
// panel's normal (toward the traffic it faces).
struct SignVtx {
    float x, y, z;
    uint16_t u, v;
    int8_t nx, ny, nz, pad;
};
static_assert(sizeof(SignVtx) == 20);

// The atlas picture's path (assets/signs/atlas.png).
std::string signAtlasPng();

// A junction leg on a road, and what its junction is.
struct SignLeg {
    IxLegGeom g;
    IxControl control;
    IxFamily family;
    std::vector<V2> others;  // the directions of its junction's legs on other roads (away from it)
};

// A route's marker on a guide sign: its shield and number, and the
// directions (NORTH, ...) the exit leads to on it.
struct RouteMark {
    int kind = -1;  // 0 Interstate (M1-1), 1 US route (M1-4), 2 state route (M1-5); -1 none
    int number = 0;
    std::vector<std::string> dirs;
};
// A freeway exit, as its signs on the freeway show it: the carriageway it
// leaves (its side), the freeway's station at the gore's tip, which edge
// it leaves from, its number ("14", "14A") and where it goes.
struct ExitSign {
    int side = 0;
    double tip = 0;
    bool left = false;
    std::string number;
    RouteMark route;
};

// The road's signs: posts into B (the road mesh), panels as SignVtx
// triangles into `panels` (from B's origin). `legs`: its junction legs;
// `exits`: a freeway's exits (their guide signs: 1 mile and 1/2 mile ahead
// beside the road, an overhead one over the exit lane before the gore).
// props (the full detail): the signs on posts as props (props.hpp) there instead.
struct Prop;
void buildRoadSigns(const Road& r, const Terrain& T, const Earthworks& ew, const Stamp& st,
                    const std::vector<std::pair<double, double>>& ranges, const std::vector<GoreSpan>& spans, const std::vector<Gore>& gores,
                    const std::vector<SignLeg>& legs, const std::vector<ExitSign>& exits, Builder& B, std::vector<uint8_t>& panels, int lod,
                    std::vector<Prop>* props = nullptr);

}  // namespace rg
