// Checks that fitted alignments are G2-continuous, hit both ends exactly,
// and respect the minimum radius, across many random jagged paths.
#include <cstdio>
#include <random>

#include "../src/alignment.hpp"

using namespace rg;

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++failures; std::printf("FAIL: " __VA_ARGS__); std::printf("\n"); } } while (0)

static double angDiff(double a, double b) { return std::remainder(a - b, 2 * M_PI); }

int main() {
    // Clothoid series vs. brute-force integration.
    for (double A2 : {50.0, 1000.0, 90000.0}) {
        double L = std::sqrt(A2 * 2.5);  // up to 1.25 rad of turning
        double x = 0, y = 0; const int N = 200000;
        for (int i = 0; i < N; ++i) { double s = (i + 0.5) * L / N, h = s * s / (2 * A2); x += std::cos(h) * L / N; y += std::sin(h) * L / N; }
        V2 c = clothoidLocal(L, A2);
        CHECK(std::abs(c.x - x) < 1e-6 * L && std::abs(c.y - y) < 1e-6 * L, "clothoid A2=%g: (%g,%g) vs (%g,%g)", A2, c.x, c.y, x, y);
    }

    std::mt19937 rng(7);
    std::uniform_real_distribution<double> U(-1, 1);
    const AlignmentStyle styles[] = {
        {70, 30, 250, 0.3, 80, 45, 0.08}, {90, 120, 700, 0.3, 150, 110, 0.08}, {110, 350, 1500, 0.3, 250, 180, 0.08}};
    int tested = 0;
    for (int trial = 0; trial < 300; ++trial) {
        const AlignmentStyle& st = styles[trial % 3];
        // Random-walk path like an A* result, 5-30 km long.
        std::vector<V2> path{{0, 0}};
        double h = U(rng) * M_PI, len = 5000 + 25000 * (0.5 + 0.5 * U(rng));
        for (double s = 0; s < len; s += 90) { h += 0.25 * U(rng); path.push_back(path.back() + V2{std::cos(h), std::sin(h)} * 90.0); }
        Alignment al = fitAlignment(path, st);
        ++tested;

        CHECK(dist(al.at(0).p, path.front()) < 1e-6, "trial %d start off by %g", trial, dist(al.at(0).p, path.front()));
        CHECK(dist(al.at(al.length).p, path.back()) < 1e-3, "trial %d end off by %g", trial, dist(al.at(al.length).p, path.back()));
        for (const Curve& c : al.curves) CHECK(c.radius >= st.minRadius - 1e-6, "trial %d radius %g < min %g", trial, c.radius, st.minRadius);
        // Continuity at every element boundary.
        for (size_t i = 1; i < al.elems.size(); ++i) {
            double s = al.elems[i].s0;
            Pose a = al.at(s - 1e-7), b = al.at(s + 1e-7);
            CHECK(dist(a.p, b.p) < 1e-3, "trial %d elem %zu position jump %g m", trial, i, dist(a.p, b.p));
            CHECK(std::abs(angDiff(a.heading, b.heading)) < 1e-6, "trial %d elem %zu heading jump %g", trial, i, angDiff(a.heading, b.heading));
            CHECK(std::abs(a.curvature - b.curvature) < 1e-6, "trial %d elem %zu curvature jump %g", trial, i, a.curvature - b.curvature);
        }
        // Heading agrees with the direction of motion.
        for (double s = 1; s < al.length - 1; s += 37) {
            V2 d = normalize(al.at(s + 0.5).p - al.at(s - 0.5).p);
            CHECK(std::abs(angDiff(std::atan2(d.y, d.x), al.at(s).heading)) < 1e-4, "trial %d heading mismatch at s=%g", trial, s);
        }
        if (failures > 20) break;
    }
    // Locked lead points: the road must leave / arrive along the given tangent.
    for (int trial = 0; trial < 200; ++trial) {
        const AlignmentStyle& st = styles[trial % 3];
        std::vector<V2> path{{0, 0}};
        double h = U(rng) * M_PI;
        for (double s = 0; s < 12000; s += 90) { h += 0.25 * U(rng); path.push_back(path.back() + V2{std::cos(h), std::sin(h)} * 90.0); }
        // Lead tangents within +-60 degrees of the path's own direction, as at a real node.
        auto turn = [&](V2 d) { double a = std::atan2(d.y, d.x) + U(rng) * M_PI / 3; return V2{std::cos(a), std::sin(a)}; };
        V2 dS = turn(normalize(path[6] - path[0])), dE = turn(normalize(path.back() - path[path.size() - 7]));
        std::vector<V2> p2{path.front(), path.front() + dS * 400.0};
        p2.insert(p2.end(), path.begin() + 6, path.end() - 6);
        p2.push_back(path.back() - dE * 400.0);
        p2.push_back(path.back());
        Alignment al = fitAlignment(p2, st, true, true);
        double hs = al.at(0).heading, he = al.at(al.length).heading;
        CHECK(std::abs(angDiff(hs, std::atan2(dS.y, dS.x))) < 1e-6, "locked start heading off by %g", angDiff(hs, std::atan2(dS.y, dS.x)));
        CHECK(std::abs(angDiff(he, std::atan2(dE.y, dE.x))) < 1e-6, "locked end heading off by %g", angDiff(he, std::atan2(dE.y, dE.x)));
        CHECK(dist(al.at(al.length).p, p2.back()) < 1e-3, "locked end position off");
        for (size_t i = 1; i < al.elems.size(); ++i) {
            double s = al.elems[i].s0;
            Pose a = al.at(s - 1e-7), b = al.at(s + 1e-7);
            CHECK(dist(a.p, b.p) < 1e-3 && std::abs(angDiff(a.heading, b.heading)) < 1e-6, "locked trial %d discontinuity", trial);
        }
        ++tested;
        if (failures > 20) break;
    }
    // Path builder: loops and turns of any angle stay continuous, and the
    // turn rotates the heading by exactly delta.
    for (int trial = 0; trial < 200; ++trial) {
        std::mt19937 g(9000 + trial);
        std::uniform_real_distribution<double> U(0, 1);
        const double h0 = U(g) * 6.28;
        PathBuilder pb({U(g) * 100, U(g) * 100}, h0);
        pb.line(20 + U(g) * 50);
        const double delta = (U(g) < 0.5 ? -1 : 1) * (0.3 + U(g) * 4.4);  // up to ~270 deg
        const double R = 40 + U(g) * 100;
        pb.turn(delta, R, 20 + U(g) * 60);
        CHECK(std::abs(angDiff(pb.h, h0 + delta)) < 1e-9, "builder turn heading off by %g", angDiff(pb.h, h0 + delta));
        pb.line(30);
        pb.fitTo({pb.p + V2{std::cos(pb.h + 0.6), std::sin(pb.h + 0.6)} * 400}, 60, styles[0], false);
        Alignment& al = pb.al;
        for (size_t i = 1; i < al.elems.size(); ++i) {
            double s = al.elems[i].s0;
            Pose a = al.at(s - 1e-7), b = al.at(s + 1e-7);
            CHECK(dist(a.p, b.p) < 1e-3 && std::abs(angDiff(a.heading, b.heading)) < 1e-6 && std::abs(a.curvature - b.curvature) < 1e-6,
                  "builder trial %d discontinuity at elem %zu", trial, i);
        }
        ++tested;
    }
    std::printf("%d alignments tested, %d failures\n", tested, failures);
    return failures ? 1 : 0;
}
