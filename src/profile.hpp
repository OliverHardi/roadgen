#pragma once
// Vertical alignment the way highway engineers design it: straight grades
// meeting at vertical points of intersection (VPIs), joined by parabolic
// vertical curves. Curve length is L = K * A, with A the grade change in
// percent and K set by design speed (crest: stopping sight distance over the
// hill; sag: headlight sight distance in the dip).
//
// Elevation and grade are continuous everywhere, and grade never exceeds the
// tangent grades on either side, so the design maximum grade holds exactly.
#include <limits>
#include <vector>

namespace rg {

struct VPI {
    double s = 0, z = 0;  // station, elevation of the tangent intersection
    double L = 0;         // vertical curve length centered on s (0 = sharp break, only at ends)
};

// Keep the profile within [zmin, zmax] at station s (use infinities for one-sided).
struct ProfileConstraint {
    double s = 0;
    double zmin = -std::numeric_limits<double>::infinity();
    double zmax = std::numeric_limits<double>::infinity();
    bool gentle = true;  // approached at the gentle approach grade (else just the design grade)
};

struct ProfileStyle {
    double maxGrade;      // fraction
    double smoothing;     // ground-line smoothing window (m)
    double designSpeed;   // km/h
    double tolerance;     // how far the grade line may depart from the smoothed ground (m)
    double waterLevel;
    double bridgeHeight;  // clearance over water (m)
    double approachGrade = 0.045;  // max grade ramping to/from a constrained point (overpass approaches)
};

class Profile {
public:
    std::vector<VPI> vpis;
    int shortCurves = 0;          // vertical curves shorter than sight distance requires
    int unmetConstraints = 0;     // constraints the solver could not satisfy
    double z(double s) const;
    double grade(double s) const;
};

double crestK(double speedKmh);
double sagK(double speedKmh);

// ground: terrain height at stations 0, step, 2*step, ...
// water: the surface to bridge at each station (else style.waterLevel everywhere).
Profile fitProfile(const std::vector<float>& ground, double step, const ProfileStyle& style,
                   const std::vector<ProfileConstraint>& constraints = {}, const std::vector<float>* water = nullptr);

}  // namespace rg
