// Vertical profile: continuity, max grade, K-values, constraints.
#include <cstdio>
#include <random>

#include "../src/profile.hpp"

using namespace rg;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++failures; std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); } } while (0)

int main() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> U(-1, 1);
    const ProfileStyle styles[] = {{0.09, 120, 70, 2.0, 0, 7}, {0.07, 250, 90, 3.0, 0, 8}, {0.05, 500, 110, 3.0, 0, 10}};
    int tested = 0, shortTotal = 0, curves = 0;
    for (int trial = 0; trial < 300; ++trial) {
        const ProfileStyle& st = styles[trial % 3];
        const double step = 10;
        // Rough terrain: random walk with occasional cliffs and a lake.
        const size_t n = 800 + trial * 7;
        std::vector<float> ground(n);
        double h = 200, slope = 0;
        for (size_t i = 0; i < n; ++i) {
            slope = std::clamp(slope + 0.02 * U(rng), -0.25, 0.25);
            h += slope * step;
            ground[i] = (float)h;
        }
        if (trial % 4 == 0)
            for (size_t i = n / 3; i < n / 3 + 40; ++i) ground[i] = -15;  // lake
        // Constraints, as from crossings: some lower bounds, some bands.
        std::vector<ProfileConstraint> cons;
        if (trial % 2 == 0) {
            double s = (0.3 + 0.4 * (0.5 + 0.5 * U(rng))) * (n - 1) * step;
            size_t i = (size_t)(s / step);
            if (trial % 6 == 0) cons.push_back({s, ground[i] + 9.0, std::numeric_limits<double>::infinity()});
            else cons.push_back({s, ground[i] - 0.3, ground[i] + 0.3});
        }
        Profile p = fitProfile(ground, step, st, cons);
        ++tested;
        shortTotal += p.shortCurves;
        curves += (int)p.vpis.size() - 2;

        const double L = (n - 1) * step;
        double prevZ = p.z(0), prevG = p.grade(0);
        for (double s = 0.5; s <= L; s += 0.5) {
            double z = p.z(s), g = p.grade(s);
            CHECK(std::abs(z - prevZ) < 0.5 * (st.maxGrade + 1e-6) + 1e-6, "trial %d elevation jump at %g", trial, s);
            CHECK(std::abs(g) <= st.maxGrade + 1e-9, "trial %d grade %g > %g at %g", trial, g, st.maxGrade, s);
            // Grade only changes inside vertical curves, and smoothly.
            CHECK(std::abs(g - prevG) < 0.01, "trial %d grade jump %g at %g", trial, g - prevG, s);
            prevZ = z;
            prevG = g;
        }
        // Numeric derivative matches grade().
        for (double s = 5; s < L - 5; s += 97) {
            double d = (p.z(s + 0.01) - p.z(s - 0.01)) / 0.02;
            CHECK(std::abs(d - p.grade(s)) < 1e-4, "trial %d grade mismatch at %g", trial, s);
        }
        for (const ProfileConstraint& c : cons) {
            double zc = p.z(c.s);
            CHECK(zc >= c.zmin - 0.05 && zc <= c.zmax + 0.05, "trial %d constraint [%g,%g] got %g", trial, c.zmin, c.zmax, zc);
        }
        CHECK(p.unmetConstraints == 0, "trial %d reports %d unmet constraints", trial, p.unmetConstraints);
        if (failures > 20) break;
    }
    std::printf("%d profiles tested (%d vertical curves, %d shorter than sight distance), %d failures\n", tested, curves,
                shortTotal, failures);
    return failures ? 1 : 0;
}
