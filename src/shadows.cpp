#include "shadows.hpp"

#include "gpu.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace rg {

namespace {
double dot3(const double a[3], const double b[3]) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
}  // namespace

bool Shadows::init(Gpu& gpu) {
    gpu_ = &gpu;
    tex_ = gpu.texture(kRes, kRes, SDL_GPU_TEXTUREFORMAT_D32_FLOAT, SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET,
                       kCascades);
    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;  // (with the compare: 2x2 filtered)
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    si.enable_compare = true;
    si.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL;  // lit where the point is no further from the sun than the map has
    sampler_ = SDL_CreateGPUSampler(gpu.device(), &si);
    if (!tex_ || !sampler_) std::fprintf(stderr, "shadows: no shadow map (%s)\n", SDL_GetError());
    // Cleared once, so a receiver reading it before the first shadow pass sees it all lit.
    if (tex_)
        if (SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu.device())) {
            for (int k = 0; k < kCascades; ++k) SDL_EndGPURenderPass(begin(cmd, k));
            SDL_SubmitGPUCommandBuffer(cmd);
        }
    return tex_ && sampler_;
}

void Shadows::shutdown() {
    if (!gpu_) return;
    if (tex_) SDL_ReleaseGPUTexture(gpu_->device(), tex_), tex_ = nullptr;
    if (sampler_) SDL_ReleaseGPUSampler(gpu_->device(), sampler_), sampler_ = nullptr;
}

void Shadows::update(const double f[3], const double r[3], const double u[3], double fovY, double aspect, const float sun[3], double camX,
                     double camY, double camZ) {
    (void)r, (void)u;
    const double s[3] = {sun[0], sun[1], sun[2]};
    active_ = p.on && tex_ && sampler_ && s[2] > 0.01;  // (the sun up)
    if (!active_) { reach_ = 0; return; }  // (the maps kept: anchored in the world, checked when back)
    // The stagger: everything again when the sun has moved (or the first time).
    const bool sunMoved = !valid_ || dot3(s, lastSun_) < std::cos(0.001);
    if (sunMoved) std::memcpy(lastSun_, s, sizeof(lastSun_));
    ++frame_;
    // The light's frame: z toward the sun, x level.
    std::memcpy(lz_, s, sizeof(lz_));
    const double up[3] = {0, 0, 1}, alt[3] = {0, 1, 0};
    const double* a = std::abs(s[2]) < 0.999 ? up : alt;
    lx_[0] = a[1] * s[2] - a[2] * s[1], lx_[1] = a[2] * s[0] - a[0] * s[2], lx_[2] = a[0] * s[1] - a[1] * s[0];
    const double ll = std::sqrt(dot3(lx_, lx_));
    for (double& v : lx_) v /= ll;
    ly_[0] = s[1] * lx_[2] - s[2] * lx_[1], ly_[1] = s[2] * lx_[0] - s[0] * lx_[2], ly_[2] = s[0] * lx_[1] - s[1] * lx_[0];

    // The slices: a mix of even and logarithmic, from 1 m.
    const double D = std::max(20.0f, p.distance), n = 1.0, lam = std::clamp(p.split, 0.0f, 1.0f);
    double z[kCascades + 1];
    z[0] = 0.0;
    for (int i = 1; i <= kCascades; ++i) {
        const double t = (double)i / kCascades;
        z[i] = lam * n * std::pow(D / n, t) + (1 - lam) * (n + (D - n) * t);
    }
    const double ty = std::tan(fovY * 0.5), tx = ty * aspect, k2 = tx * tx + ty * ty;
    const double cam[3] = {camX, camY, camZ};
    for (int i = 0; i < kCascades; ++i) {
        // The smallest sphere round the slice (on the view's axis).
        const double z0 = z[i], z1 = z[i + 1];
        const double c = std::min(z1, 0.5 * (z0 + z1) * (1 + k2));
        const double rad = std::ceil(std::sqrt((z1 - c) * (z1 - c) + k2 * z1 * z1));  // (whole metres: the same size every frame)
        const double T = 2.0 * rad / kRes;
        double C[3] = {f[0] * c, f[1] * c, f[2] * c};
        // In whole texels of the world (its position from the sun).
        const double W[3] = {cam[0] + C[0], cam[1] + C[1], cam[2] + C[2]};
        const double wa = dot3(W, lx_), wb = dot3(W, ly_);
        const double da = std::floor(wa / T) * T - wa, db = std::floor(wb / T) * T - wb;
        for (int q = 0; q < 3; ++q) C[q] += lx_[q] * da + ly_[q] * db;
        // Drawn this frame: the near one always; the others on their frame, or when the one kept has drifted
        // by more than 5 % of its size (or isn't this size). Else the one kept, where it was in the world.
        const double* Wk = world_[i];
        const double drift = std::sqrt((cam[0] + C[0] - Wk[0]) * (cam[0] + C[0] - Wk[0]) + (cam[1] + C[1] - Wk[1]) * (cam[1] + C[1] - Wk[1]) +
                                       (cam[2] + C[2] - Wk[2]) * (cam[2] + C[2] - Wk[2]));
        due_[i] = i == 0 || !p.stagger || sunMoved || drawnRad_[i] != rad || drift > 0.05 * rad || (frame_ & 1u) == (uint32_t)(i - 1);
        if (due_[i]) {
            for (int q = 0; q < 3; ++q) world_[i][q] = cam[q] + C[q];
            drawnRad_[i] = rad;
        } else {
            for (int q = 0; q < 3; ++q) C[q] = world_[i][q] - cam[q];
        }
        std::memcpy(ctr_[i], C, sizeof(C));
        rad_[i] = rad, texel_[i] = T;
        // Toward the sun out to L (further casters are clamped onto the near plane: still cast), away to rad.
        const double L = rad + 2000.0;
        double M[4][4] = {};
        for (int q = 0; q < 3; ++q) M[0][q] = lx_[q] / rad, M[1][q] = ly_[q] / rad, M[2][q] = -lz_[q] / (L + rad);
        M[0][3] = -dot3(C, lx_) / rad, M[1][3] = -dot3(C, ly_) / rad, M[2][3] = (dot3(C, lz_) + L) / (L + rad);
        M[3][3] = 1;
        for (int cc = 0; cc < 4; ++cc)
            for (int rr = 0; rr < 4; ++rr) m_[i][cc * 4 + rr] = (float)M[rr][cc];
    }
    // The culling's sweep: a tall thing's shadow (200 m of rise) at this sun, at most 1.5 km.
    const double horiz = std::sqrt(s[0] * s[0] + s[1] * s[1]);
    const double L = std::min(1500.0, 200.0 * horiz / std::max(s[2], 1e-3));
    const double hl = horiz > 1e-6 ? L / horiz : 0.0;
    sweep_[0] = -s[0] * hl, sweep_[1] = -s[1] * hl, sweep_[2] = -s[2] * hl;
    reach_ = D + L;
    valid_ = true;
}

SDL_GPURenderPass* Shadows::begin(SDL_GPUCommandBuffer* cmd, int k) const {
    SDL_GPUDepthStencilTargetInfo dt{};
    dt.texture = tex_;
    dt.clear_depth = 1.0f;
    dt.load_op = SDL_GPU_LOADOP_CLEAR;
    dt.store_op = SDL_GPU_STOREOP_STORE;
    dt.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
    dt.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
    dt.layer = (Uint8)k;
    return SDL_BeginGPURenderPass(cmd, nullptr, 0, &dt);
}

bool Shadows::overlaps(int k, double x0, double y0, double z0, double x1, double y1, double z1) const {
    // The box's extent across the sun's view, against the cascade's square.
    const double cx = 0.5 * (x0 + x1) - ctr_[k][0], cy = 0.5 * (y0 + y1) - ctr_[k][1], cz = 0.5 * (z0 + z1) - ctr_[k][2];
    const double hx = 0.5 * (x1 - x0), hy = 0.5 * (y1 - y0), hz = 0.5 * (z1 - z0);
    for (const double* ax : {lx_, ly_}) {
        const double d = cx * ax[0] + cy * ax[1] + cz * ax[2];
        const double e = hx * std::abs(ax[0]) + hy * std::abs(ax[1]) + hz * std::abs(ax[2]);
        if (std::abs(d) > e + rad_[k]) return false;
    }
    // Not wholly behind it (further from the sun than its far side).
    const double d = cx * lz_[0] + cy * lz_[1] + cz * lz_[2];
    const double e = hx * std::abs(lz_[0]) + hy * std::abs(lz_[1]) + hz * std::abs(lz_[2]);
    return d + e >= -rad_[k];
}

void Shadows::fill(U& u) const {
    std::memcpy(u.m, m_, sizeof(m_));
    for (int k = 0; k < kCascades; ++k) u.texel[k] = (float)texel_[k];
    const float D = std::max(20.0f, p.distance);
    u.texel[3] = D * 0.8f;
    u.on[0] = active_ ? 1.0f : 0.0f, u.on[1] = D, u.on[2] = std::max(0.0f, p.softness) / kRes, u.on[3] = std::clamp(p.strength, 0.0f, 1.0f);
    // (the bias rides in the texel sizes' scale: the shaders offset by texel * 1.5)
    for (int k = 0; k < kCascades; ++k) u.texel[k] *= std::max(0.0f, p.bias);
}

void Shadows::depthOnly(SDL_GPUGraphicsPipelineCreateInfo& ci) {
    ci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    ci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    ci.rasterizer_state.fill_mode = SDL_GPU_FILLMODE_FILL;
    ci.rasterizer_state.enable_depth_bias = true;
    ci.rasterizer_state.depth_bias_constant_factor = 1.0f;
    ci.rasterizer_state.depth_bias_slope_factor = 1.5f;
    ci.rasterizer_state.enable_depth_clip = false;
    ci.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
    ci.multisample_state.enable_alpha_to_coverage = false;
    ci.depth_stencil_state.enable_depth_test = true;
    ci.depth_stencil_state.enable_depth_write = true;
    ci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL;
    ci.target_info.color_target_descriptions = nullptr;
    ci.target_info.num_color_targets = 0;
    ci.target_info.has_depth_stencil_target = true;
    ci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
}

void Shadows::ui() {
    if (!ImGui::CollapsingHeader("Shadows")) return;
    ImGui::PushID("shadows");
    ImGui::Checkbox("on", &p.on);
    ImGui::SliderFloat("distance (m)", &p.distance, 50.0f, 2000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("cascade split", &p.split, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("softness", &p.softness, 0.0f, 4.0f, "%.2f");
    ImGui::SliderFloat("bias", &p.bias, 0.0f, 4.0f, "%.2f");
    ImGui::SliderFloat("strength", &p.strength, 0.0f, 1.0f, "%.2f");
    ImGui::Checkbox("far cascades on alternate frames", &p.stagger);
    ImGui::PopID();
}

bool Shadows::set(const std::string& spec) {
    struct F { const char* n; float* f; bool* b; };
    const F fs[] = {{"on", nullptr, &p.on},           {"distance", &p.distance, nullptr}, {"split", &p.split, nullptr},
                    {"softness", &p.softness, nullptr}, {"bias", &p.bias, nullptr},         {"strength", &p.strength, nullptr},
                    {"stagger", nullptr, &p.stagger}};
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
        if (!found) std::fprintf(stderr, "--shadows: no setting '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

}  // namespace rg
