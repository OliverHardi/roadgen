#include "headlights.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace rg {

namespace {
constexpr double kDeg = 3.14159265358979 / 180.0;
constexpr double kNear = 0.1;
double dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
}  // namespace

void Headlights::update(double yaw, bool sunMaps, double sunZ, double on) {
    const double t = std::clamp(sunZ / 0.08, 0.0, 1.0);
    nightFade_ = (float)(1.0 - t * t * (3.0 - 2.0 * t));
    fade_ = std::max(nightFade_, (float)std::clamp(on, 0.0, 1.0));
    lit_ = p.on && p.intensity > 0.0f && fade_ > 0.0f;
    shadowed_ = lit_ && p.shadows && !sunMaps;
    // The beam's axes: ahead (level, along the heading; carried: the car's way), right, up.
    if (carried_) {
        for (int q = 0; q < 3; ++q) f_[q] = carFwd_[q];
        const double h = std::hypot(f_[0], f_[1]);
        r_[0] = h > 1e-6 ? f_[1] / h : 0.0, r_[1] = h > 1e-6 ? -f_[0] / h : -1.0, r_[2] = 0;  // (level: f x up)
        u_[0] = r_[1] * f_[2] - r_[2] * f_[1], u_[1] = r_[2] * f_[0] - r_[0] * f_[2], u_[2] = r_[0] * f_[1] - r_[1] * f_[0];
        for (int k = 0; k < kLamps; ++k)
            for (int q = 0; q < 3; ++q) pos_[k][q] = carPos_[k][q];
    } else {
        f_[0] = std::cos(yaw), f_[1] = std::sin(yaw), f_[2] = 0;
        r_[0] = std::sin(yaw), r_[1] = -std::cos(yaw), r_[2] = 0;
        u_[0] = 0, u_[1] = 0, u_[2] = 1;
        for (int k = 0; k < kLamps; ++k) {
            const double side = (k == 0 ? -0.5 : 0.5) * p.spacing;
            for (int q = 0; q < 3; ++q) pos_[k][q] = f_[q] * p.ahead + r_[q] * side;
            pos_[k][2] -= p.below;
        }
    }
    // The maps' view: as wide as the beam has light (2.4 of its half-widths),
    // from well under it (the road near the bonnet) to just over its raised edge.
    far_ = std::max(5.0f, p.range);
    w_ = std::clamp(p.resolution, 64, kRes), h_ = w_ / 2;
    x1_ = std::tan(std::clamp(2.4 * p.spread, 10.0, 70.0) * kDeg), x0_ = -x1_;
    y0_ = std::tan(-25.0 * kDeg), y1_ = std::tan((std::max(0.0f, p.kerbRise - p.cutoff) + 4.0) * kDeg);
    const double cx = 0.5 * (x0_ + x1_), sx = 0.5 * (x1_ - x0_), cy = 0.5 * (y0_ + y1_), sy = 0.5 * (y1_ - y0_);
    const double A = far_ / (far_ - kNear), B = -far_ * kNear / (far_ - kNear);
    for (int k = 0; k < kLamps; ++k) {
        // clip x = (right - cx ahead) / sx, y = (up - cy ahead) / sy, z = A ahead + B, w = ahead
        // (ahead, right, up of the point from the lamp).
        double M[4][4] = {};
        const double* P = pos_[k];
        for (int q = 0; q < 3; ++q) {
            M[0][q] = (r_[q] - cx * f_[q]) / sx;
            M[1][q] = (u_[q] - cy * f_[q]) / sy;
            M[2][q] = A * f_[q];
            M[3][q] = f_[q];
        }
        for (int rr = 0; rr < 4; ++rr) M[rr][3] = -(M[rr][0] * P[0] + M[rr][1] * P[1] + M[rr][2] * P[2]);
        M[2][3] += B;
        for (int cc = 0; cc < 4; ++cc)
            for (int rr = 0; rr < 4; ++rr) m_[k][cc * 4 + rr] = (float)M[rr][cc];
    }
}

void Headlights::carry(const double lamps[kLamps][3], const double fwd[3]) {
    carried_ = true;
    for (int k = 0; k < kLamps; ++k)
        for (int q = 0; q < 3; ++q) carPos_[k][q] = lamps[k][q];
    const double l = std::sqrt(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]);
    for (int q = 0; q < 3; ++q) carFwd_[q] = l > 1e-9 ? fwd[q] / l : (q == 0 ? 1.0 : 0.0);
}

bool Headlights::overlaps(double x0, double y0, double z0, double x1, double y1, double z1) const {
    const double c[3] = {0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)}, h[3] = {0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)};
    // The view's planes, facing in: n . (point - lamp) + d >= 0 inside.
    double N[6][4];
    for (int q = 0; q < 3; ++q) {
        N[0][q] = x1_ * f_[q] - r_[q], N[1][q] = r_[q] - x0_ * f_[q];
        N[2][q] = y1_ * f_[q] - u_[q], N[3][q] = u_[q] - y0_ * f_[q];
        N[4][q] = -f_[q], N[5][q] = f_[q];
    }
    for (int i = 0; i < 6; ++i) N[i][3] = 0;
    N[4][3] = far_;
    for (int k = 0; k < kLamps; ++k) {
        bool in = true;
        for (int i = 0; i < 6 && in; ++i) {
            const double e = h[0] * std::abs(N[i][0]) + h[1] * std::abs(N[i][1]) + h[2] * std::abs(N[i][2]);
            const double rel[3] = {c[0] - pos_[k][0], c[1] - pos_[k][1], c[2] - pos_[k][2]};
            if (dot3(N[i], rel) + N[i][3] + e < 0) in = false;
        }
        if (in) return true;
    }
    return false;
}

SDL_GPURenderPass* Headlights::begin(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* maps) const {
    SDL_GPUDepthStencilTargetInfo dt{};
    dt.texture = maps;
    dt.clear_depth = 1.0f;
    dt.load_op = SDL_GPU_LOADOP_CLEAR;
    dt.store_op = SDL_GPU_STOREOP_STORE;
    dt.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
    dt.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
    dt.layer = 0;
    return SDL_BeginGPURenderPass(cmd, nullptr, 0, &dt);
}

void Headlights::viewport(SDL_GPURenderPass* pass, int k) const {
    const SDL_GPUViewport vp{0.0f, (float)(k * h_), (float)w_, (float)h_, 0.0f, 1.0f};
    SDL_SetGPUViewport(pass, &vp);
}

void Headlights::fill(U& u) const {
    std::memcpy(u.m, m_, sizeof(m_));
    for (int k = 0; k < kLamps; ++k) {
        for (int q = 0; q < 3; ++q) u.pos[k][q] = (float)pos_[k][q];
        u.pos[k][3] = 0;
    }
    for (int q = 0; q < 3; ++q) u.fwd[q] = (float)f_[q], u.right[q] = (float)r_[q], u.col[q] = p.color[q] * p.intensity * fade_;
    u.fwd[3] = (float)far_;
    u.right[3] = lit_ ? 1.0f : 0.0f;
    u.col[3] = shadowed_ ? 1.0f : 0.0f;
    u.beam[0] = (float)std::tan(std::max(1.0f, p.spread) * kDeg);
    u.beam[1] = (float)std::tan(p.cutoff * kDeg);
    u.beam[2] = (float)std::tan(p.kerbRise * kDeg);
    // (1.5 texels along the normal, a texel's size (m per m away) growing with the distance)
    const double texel = std::max((x1_ - x0_) / w_, (y1_ - y0_) / h_);
    u.beam[3] = (float)(1.5 * texel * std::max(0.0f, p.bias));
    u.map[0] = (float)w_ / kRes, u.map[1] = (float)h_ / kRes, u.map[2] = std::max(0.0f, p.softness) / kRes, u.map[3] = 0;
    std::memcpy(u.othPos, othPos_, sizeof othPos_);
    std::memcpy(u.othDir, othDir_, sizeof othDir_);
}

void Headlights::others(const float pos[][4], const float dir[][4], int n) {
    std::memset(othPos_, 0, sizeof othPos_);
    for (int i = 0; i < std::min(n, kOthers); ++i) std::memcpy(othPos_[i], pos[i], 16), std::memcpy(othDir_[i], dir[i], 16);
}

void Headlights::ui() {
    if (!ImGui::CollapsingHeader("Headlights")) return;
    ImGui::PushID("headlights");
    ImGui::Checkbox("on", &p.on);
    ImGui::SliderFloat("intensity", &p.intensity, 0.0f, 40.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("range (m)", &p.range, 10.0f, 1000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("spread (deg)", &p.spread, 5.0f, 45.0f, "%.1f");
    ImGui::SliderFloat("cutoff below level (deg)", &p.cutoff, -3.0f, 6.0f, "%.2f");
    ImGui::SliderFloat("kerb side rise (deg)", &p.kerbRise, 0.0f, 5.0f, "%.2f");
    ImGui::ColorEdit3("colour", p.color, ImGuiColorEditFlags_Float);
    ImGui::SliderFloat("lamp spacing (m)", &p.spacing, 0.0f, 2.5f, "%.2f");
    ImGui::SliderFloat("lamps below the eye (m)", &p.below, 0.0f, 2.0f, "%.2f");
    ImGui::SliderFloat("lamps ahead of the eye (m)", &p.ahead, -1.0f, 4.0f, "%.2f");
    ImGui::Checkbox("shadows (while the sun's are off)", &p.shadows);
    ImGui::SliderFloat("shadow softness", &p.softness, 0.0f, 4.0f, "%.2f");
    ImGui::SliderFloat("shadow bias", &p.bias, 0.0f, 4.0f, "%.2f");
    ImGui::SliderInt("shadow map texels across", &p.resolution, 256, kRes);
    ImGui::Text(shadowed_ ? "shadows: drawn (the sun's are off)" : lit_ ? "shadows: none this frame" : "off");
    ImGui::PopID();
}

bool Headlights::set(const std::string& spec) {
    struct F { const char* n; float* f; bool* b; };
    float res = (float)p.resolution;
    const F fs[] = {{"on", nullptr, &p.on},           {"intensity", &p.intensity, nullptr}, {"range", &p.range, nullptr},
                    {"spread", &p.spread, nullptr},     {"cutoff", &p.cutoff, nullptr},       {"kerbRise", &p.kerbRise, nullptr},
                    {"r", &p.color[0], nullptr},        {"g", &p.color[1], nullptr},          {"b", &p.color[2], nullptr},
                    {"spacing", &p.spacing, nullptr},   {"below", &p.below, nullptr},         {"ahead", &p.ahead, nullptr},
                    {"shadows", nullptr, &p.shadows},   {"softness", &p.softness, nullptr},   {"bias", &p.bias, nullptr},
                    {"resolution", &res, nullptr}};
    std::stringstream ss(spec);
    std::string kv;
    bool ok = true;
    while (std::getline(ss, kv, ',')) {
        const size_t e = kv.find('=');
        if (e == std::string::npos) { ok = false; continue; }
        const std::string k = kv.substr(0, e);
        const double v = std::atof(kv.c_str() + e + 1);
        bool found = false;
        for (const F& f : fs)
            if (k == f.n) {
                if (f.f) *f.f = (float)v;
                else *f.b = v != 0;
                found = true;
            }
        if (!found) std::fprintf(stderr, "--headlights: no setting '%s'\n", k.c_str()), ok = false;
    }
    p.resolution = (int)res;
    return ok;
}

}  // namespace rg
