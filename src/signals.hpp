#pragma once
// Traffic signals at the junctions the network marks kCtlSignals.
//
// Every approach that stops (IxLegGeom::stop) gets a mast arm: a pole on the
// far right-hand corner (past the junction's far edge, as the approach's
// traffic sees it, off every leg's pavement), its arm reaching back over
// the approach's lanes, a head over each inbound lane (at least two), each
// three 12 in lenses (red, amber, green) in a black housing with visors and
// a backplate edged in yellow, its bottom ~5 m over the road.
//
// The poles and heads are part of the junction's mesh (lit like the roads,
// casting shadows), the lenses dark in it. The lit lenses are LampVtx quads
// of their own (lamp.vert / lamp.frag), each knowing its colour, its phase
// group and its junction's offset into the cycle: the vertex shader works out
// from the time which are on (the others collapse), so nothing is rebuilt
// as they change. Far away a lens keeps a least size on screen, dimmed to
// keep the light it gives.
//
// The cycle (signalState, which the shader mirrors): group 0 (the major
// road's legs, or the first leg and the one opposite it) green, amber, all
// red, then group 1 the same; each junction starts at its own offset.
#include <cstdint>
#include <string>
#include <vector>

#include "earthworks.hpp"
#include "intersections.hpp"
#include "mesh.hpp"

namespace rg {

// A lit lens's corner: its centre (from the mesh origin), the lens's right
// axis (horizontal, unit, x127: its face looks along (-right.y, right.x)),
// the corner (bit 0: right, bit 1: up), the lens's colour (0 red, 1 amber,
// 2 green), its phase group, its junction's offset into the cycle (/256).
struct LampVtx {
    float x, y, z;
    int8_t rx, ry, rz, corner;
    uint8_t color, group, offset, pad;
};
static_assert(sizeof(LampVtx) == 20);

struct SignalParams {
    bool on = true;
    float greenMajor = 28.0f;  // s
    float greenMinor = 18.0f;  // s
    float amber = 4.0f;        // s
    float allRed = 2.0f;       // s
    float intensity = 30.0f;   // a lit lens's light (linear)
    float minPixels = 1.5f;    // a lit lens's least size on screen (px across)
    float timeShift = 0.0f;    // s added to the clock (to pick a moment)
    double cycle() const { return greenMajor + greenMinor + 2.0 * (amber + allRed); }
};

enum SignalAspect : uint8_t { kSigRed, kSigAmber, kSigGreen };

// The aspect a group shows `t` seconds into its junction's cycle (offset included).
SignalAspect signalState(const SignalParams& p, int group, double t);
// A junction's offset into the cycle (/256) and an approach's phase group.
uint8_t signalOffset(const Intersection& ix);
int signalGroup(const Intersection& ix, size_t leg);

// The junction's signals: poles, arms and heads into B (heights from the pad
// surface), the lit lenses into `lamps` (from B's origin).
void buildSignals(const Intersection& ix, const Stamp& st, Builder& B, std::vector<uint8_t>& lamps);

// The settings panel, and settings from "key=value,..." (on, intensity, minPixels,
// greenMajor, greenMinor, amber, allRed, time: the clock shift).
void signalsUi(SignalParams& p);
bool setSignals(SignalParams& p, const std::string& spec);

}  // namespace rg
