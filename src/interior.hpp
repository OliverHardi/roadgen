#pragma once
// The driven car's cabin, for the first-person view: modelled offline with
// signed distance functions (tools/cabin.py: a moulded dashboard, cowl and
// centre stack, round vents, door cards, pillars, headliner, seats, the
// steering wheel), loaded from assets/cars/interiors/<car>.mesh and .txt.
// Left-hand drive. Only the coupe has one so far.
//
// Its triangles are appended to the model's (after the body's: drawn only in
// the cockpit view); the steering wheel is part 5 (its own pose: turned about
// its column by the steering). Model frame: x left, y up, z forward.
//
// Anchors: where the diegetic UI goes later (each a quad, a centre and its
// half extents along the quad's right and up; facing the driver). Each is a
// blank face for now: "cluster" (the dials, in the hollow under the cowl),
// "screen" (the centre stack's: a map), "mirror_rear", "mirror_left",
// "mirror_right" (their glass: views behind, later).
#include "carmodel.hpp"

#include <string>
#include <vector>

namespace rg {

struct CarAnchor {
    std::string name;
    float c[3], right[3], up[3];  // centre; half extents (model frame)
};

struct CarInterior {
    bool ok = false;
    float eye[3] = {0.4f, 1.27f, -0.55f};  // the driver's eyes at rest
    float wheelC[3] = {}, wheelAxis[3] = {0, 0, -1};  // the steering wheel's centre, its column (toward the driver)
    float steerRatio = 13.0f;  // the steering wheel's turn per road wheel's
    std::vector<CarAnchor> anchors;
};

// The cabin for the model `car` (by name) appended to m.verts; false (and
// nothing added) if there's none for it.
bool buildInterior(const std::string& car, CarModel& m, CarInterior& out);

}  // namespace rg
