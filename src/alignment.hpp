#pragma once
// Horizontal alignment the way highway engineers draw it:
//
//   tangent lines through a few "points of intersection" (PIs), and at each
//   PI a symmetric curve  clothoid -> circular arc -> clothoid.
//
// Curvature is continuous everywhere (it ramps linearly along each clothoid),
// which is what makes curves feel engineered when driving and gives a natural
// place to roll superelevation in and out.
//
// Stations (s) are arc length from the start of the road.
#include <vector>

#include "math.hpp"

namespace rg {

struct Pose {
    V2 p;
    double heading = 0;    // radians, CCW from +x
    double curvature = 0;  // 1/m, positive = turning left
};

enum class ElemType : uint8_t { Line, Arc, Spiral };

struct Element {
    ElemType type = ElemType::Line;
    double s0 = 0, length = 0;
    // Line/Arc: pose at the element start.
    // Spiral: pose at its zero-curvature end (the start for an entry spiral,
    //         the end for an exit spiral), so each element is exact on its own.
    V2 anchor;
    double anchorHeading = 0;
    double curvature = 0;   // Arc: signed curvature. Spiral: signed curvature at its curved end.
    bool reversed = false;  // Spiral: true for exit spirals (curvature -> 0)
};

// One horizontal curve: TS -spiral- SC -arc- CS -spiral- ST
struct Curve {
    V2 pi;
    double delta = 0;  // total deflection (rad, unsigned)
    int sign = 1;      // +1 left, -1 right
    double radius = 0, spiralLength = 0, tangentLength = 0;
    double sStart = 0, sEnd = 0;  // TS and ST stations
    float speedKmh = 0;           // comfortable speed through the arc
};

struct AlignmentStyle {
    double designSpeed, minRadius, preferredRadius, spiralRatio, maxSpiral, piTolerance, emax;
    // Mountain roads (country roads, highways): switchback tips become
    // hairpins, tight legs are shared fairly between their curves, and a road
    // that comes back over itself is refitted. Off: the plain fitting.
    bool hairpins = false;
};

class Alignment {
public:
    std::vector<Element> elems;
    std::vector<Curve> curves;
    std::vector<V2> pis;  // tangent polygon, including both endpoints
    double length = 0;

    Pose at(double s) const;
};

// Fits an alignment to a (jagged) path. The ends are kept exactly. With
// lockStart / lockEnd, path[1] / path[n-2] are kept as PIs, so the road leaves
// path[0] heading at path[1] (and arrives at path[n-1] from path[n-2]).
Alignment fitAlignment(const std::vector<V2>& path, const AlignmentStyle& style, bool lockStart = false,
                       bool lockEnd = false);

// Design relationships (AASHTO-style point-mass model: R = V^2 / 127(e + f)).
double sideFriction(double speedKmh);
double designRadius(double speedKmh, double emax);
double curveSpeedKmh(double radius, double emax);
// Signed superelevation for a given curvature (positive = tilted down to the left).
double superelevation(double curvature, double speedKmh, double emax);

// Clothoid starting at the origin heading +x, turning left, with
// curvature = s / A2. Exact to double precision for the angles roads use.
V2 clothoidLocal(double s, double A2);

// Alignment built piece by piece from a start pose: straights and symmetric
// spiral-arc-spiral turns of any angle (loops), finished by a fitted section.
struct PathBuilder {
    Alignment al;
    V2 p;
    double h;
    PathBuilder(V2 p0, double h0);
    void line(double L);
    // delta: signed turn (rad, + = left); R arc radius; Ls spiral length.
    void turn(double delta, double R, double Ls);
    // Fits the rest through `pts` (the last is the end; the first leaves
    // along the current heading for `lead` m).
    void fitTo(const std::vector<V2>& pts, double lead, const AlignmentStyle& st, bool lockEnd);
    V2 dir() const { return {std::cos(h), std::sin(h)}; }
};
void appendAlignment(Alignment& a, const Alignment& b);

std::vector<V2> simplifyDP(const std::vector<V2>& in, double eps);

}  // namespace rg
