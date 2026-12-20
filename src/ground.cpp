#include "ground.hpp"

#include "trees.hpp"

namespace rg {

void groundGrid(const Terrain& T, const Earthworks& ew, const std::vector<std::shared_ptr<const Stamp>>& stamps,
                const std::vector<std::shared_ptr<const Site>>& sites, int nx, int ny, double x0, double y0, double spc, GroundGrid& g,
                bool woods) {
    const size_t n = (size_t)nx * ny;
    g.h.assign(n, 0.0f);
    g.forest.assign(n, 0.0f);
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            double cs;
            const size_t q = (size_t)j * nx + i;
            g.h[q] = (float)T.sample(x0 + i * spc, y0 + j * spc, &cs);
            if (woods) g.forest[q] = (float)woodsField(x0 + i * spc, y0 + j * spc, cs, T.seed);
        }
    g.nat = g.h;
    std::vector<float> prio(n, 1e30f);
    g.influence.assign(n, 0.0f);
    // (The forest channel stays natural: it's the ground's woods floor,
    // whose grass runs up to the road. The stamps' and sites' clearing is
    // for trees.)
    g.cleared = g.forest;
    for (const auto& sp : stamps) applyStamp(*sp, ew, g.h, g.cleared, nx, ny, x0, y0, spc, &prio, true, &g.influence);
    // Inside a grading site its solution replaces the stamps ...
    std::vector<uint8_t> inSite(n, 0);
    bool anySite = false;
    for (const auto& site : sites)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                float dz, w;
                if (!site->sample(x0 + i * spc, y0 + j * spc, dz, w)) continue;
                const size_t q = (size_t)j * nx + i;
                g.h[q] = g.nat[q] + dz;
                g.cleared[q] = g.forest[q] * w;
                inSite[q] = 1, anySite = true;
            }
    // ... but tunnels there are still buried.
    if (anySite)
        for (const auto& sp : stamps) coverTunnels(*sp, g.h, nx, ny, x0, y0, spc, &inSite, &g.influence);
}

}  // namespace rg
