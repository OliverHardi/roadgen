#include "terrain_image.hpp"

namespace rg {
namespace {

struct Stop { float h, r, g, b; };
constexpr Stop kRamp[] = {
    {0, 104, 148, 88},     {150, 128, 164, 94},   {400, 168, 174, 116}, {800, 166, 142, 102},
    {1300, 140, 122, 106}, {1800, 162, 157, 152}, {2300, 240, 240, 240},
};

void landColor(float h, float out[3]) {
    constexpr int n = sizeof(kRamp) / sizeof(kRamp[0]);
    if (h <= kRamp[0].h) { out[0] = kRamp[0].r; out[1] = kRamp[0].g; out[2] = kRamp[0].b; return; }
    for (int i = 1; i < n; ++i) {
        if (h <= kRamp[i].h) {
            float t = (h - kRamp[i - 1].h) / (kRamp[i].h - kRamp[i - 1].h);
            out[0] = kRamp[i - 1].r + t * (kRamp[i].r - kRamp[i - 1].r);
            out[1] = kRamp[i - 1].g + t * (kRamp[i].g - kRamp[i - 1].g);
            out[2] = kRamp[i - 1].b + t * (kRamp[i].b - kRamp[i - 1].b);
            return;
        }
    }
    out[0] = kRamp[n - 1].r; out[1] = kRamp[n - 1].g; out[2] = kRamp[n - 1].b;
}

}  // namespace

std::vector<uint8_t> renderTerrainImage(const Terrain& T, V2 origin, double size, int res, bool contours, bool showWilds) {
    const int N = res + 2;  // one texel border for gradients
    const double texel = size / res;
    std::vector<float> hs((size_t)N * N), cs((size_t)N * N);
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            double c;
            hs[(size_t)j * N + i] = (float)T.sample(origin.x + (i - 0.5) * texel, origin.y + (j - 0.5) * texel, &c);
            cs[(size_t)j * N + i] = (float)c;
        }

    // Light from the northwest, as on paper maps.
    const double lx = -0.55, ly = 0.55, lz = 0.63;
    const bool drawContours = contours && texel <= 40.0;
    const float interval = texel <= 12.0 ? 50.0f : 100.0f;

    std::vector<uint8_t> out((size_t)res * res * 4);
    for (int j = 0; j < res; ++j) {
        for (int i = 0; i < res; ++i) {
            auto H = [&](int di, int dj) { return hs[(size_t)(j + 1 + dj) * N + (i + 1 + di)]; };
            const float h = H(0, 0);
            float col[3];
            const double wl = T.water(origin.x + (i + 0.5) * texel, origin.y + (j + 0.5) * texel, 0.5 * texel);
            if (h < wl) {
                float t = (float)std::clamp((wl - h) / 150.0, 0.0, 1.0);
                col[0] = 92 - 56 * t; col[1] = 146 - 66 * t; col[2] = 196 - 56 * t;
            } else {
                landColor(h, col);
                if (showWilds) {  // woods in the hill country (where trees will go), thinning toward the tree line
                    const float t = 0.75f * cs[(size_t)(j + 1) * N + (i + 1)] * (1.0f - (float)smoothstep(1300.0, 1900.0, h));
                    col[0] += (52 - col[0]) * t; col[1] += (84 - col[1]) * t; col[2] += (44 - col[2]) * t;
                }
                double dzdx = (H(1, 0) - H(-1, 0)) / (2 * texel);
                double dzdy = (H(0, 1) - H(0, -1)) / (2 * texel);
                const double ex = 1.6;
                double nx = -dzdx * ex, ny = -dzdy * ex, nz = 1.0;
                double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
                double s = std::max(0.0, (nx * lx + ny * ly + nz * lz) / nl);
                float f = (float)(0.25 + 0.75 * s / lz);
                for (float& c : col) c *= f;
                if (drawContours) {
                    float k = std::floor(h / interval);
                    if (k != std::floor(H(1, 0) / interval) || k != std::floor(H(0, 1) / interval))
                        for (float& c : col) c *= 0.84f;
                }
            }
            uint8_t* p = &out[((size_t)j * res + i) * 4];
            for (int k = 0; k < 3; ++k) p[k] = (uint8_t)std::clamp(col[k], 0.0f, 255.0f);
            p[3] = 255;
        }
    }
    return out;
}

}  // namespace rg
