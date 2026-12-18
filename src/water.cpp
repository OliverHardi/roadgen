#include "water.hpp"

#include "gpu.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <vector>

namespace rg {

namespace {
constexpr int kRes = 256;    // texels across the tile
constexpr int kLevels = 9;   // 256 .. 1

uint64_t mix64(uint64_t x) {
    x ^= x >> 33, x *= 0xff51afd7ed558ccdULL, x ^= x >> 33, x *= 0xc4ceb9fe1a85ec53ULL, x ^= x >> 33;
    return x;
}
double rnd(uint64_t& s) { return (double)(mix64(++s) >> 11) * (1.0 / 9007199254740992.0); }
}  // namespace

bool Water::init(Gpu& gpu) {
    gpu_ = &gpu;
    // The tile: sine waves with whole wave numbers (k cycles across it), in
    // all directions, amplitude falling as k^-1.3 (short waves smaller);
    // their slopes exact. Foam: another set, folded (|sin|) so it gathers in
    // lines.
    struct Wv { int kx, ky; double a, ph; };
    std::vector<Wv> ws, fs;
    uint64_t s = 0x3a7e5;
    while (ws.size() < 48) {
        const int kx = (int)std::lround((rnd(s) * 2 - 1) * 24), ky = (int)std::lround((rnd(s) * 2 - 1) * 24);
        const double k = std::hypot(kx, ky);
        if (k < 2 || k > 24) continue;
        ws.push_back({kx, ky, std::pow(k, -1.3), rnd(s) * 6.2831853});
    }
    while (fs.size() < 24) {
        const int kx = (int)std::lround((rnd(s) * 2 - 1) * 16), ky = (int)std::lround((rnd(s) * 2 - 1) * 16);
        const double k = std::hypot(kx, ky);
        if (k < 3 || k > 16) continue;
        fs.push_back({kx, ky, 1.0 / k, rnd(s) * 6.2831853});
    }
    std::vector<float> sx(kRes * kRes), sy(kRes * kRes), fo(kRes * kRes), h(kRes * kRes);
    double maxS = 1e-9, fmin = 1e9, fmax = -1e9, hmin = 1e9, hmax = -1e9;
    for (int y = 0; y < kRes; ++y)
        for (int x = 0; x < kRes; ++x) {
            const double u = (double)x / kRes, v = (double)y / kRes;
            double dx = 0, dy = 0, hh = 0, f = 0;
            for (const Wv& w : ws) {
                const double a = 6.2831853 * (w.kx * u + w.ky * v) + w.ph;
                hh += w.a * std::sin(a);
                dx += w.a * 6.2831853 * w.kx * std::cos(a), dy += w.a * 6.2831853 * w.ky * std::cos(a);
            }
            for (const Wv& w : fs) f += w.a * (1.0 - std::abs(std::sin(6.2831853 * (w.kx * u + w.ky * v) + w.ph)));
            const int i = y * kRes + x;
            sx[i] = (float)dx, sy[i] = (float)dy, fo[i] = (float)f, h[i] = (float)hh;
            maxS = std::max({maxS, std::abs(dx), std::abs(dy)});
            fmin = std::min(fmin, f), fmax = std::max(fmax, f), hmin = std::min(hmin, hh), hmax = std::max(hmax, hh);
        }
    // Mips by box filter, each level of RGBA8 (slopes signed about 0.5, over the largest).
    std::vector<float> L[4] = {sx, sy, fo, h};
    const double lo[4] = {-maxS, -maxS, fmin, hmin}, hi[4] = {maxS, maxS, fmax, hmax};
    waves_ = gpu.texture(kRes, kRes, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, 1, SDL_GPU_SAMPLECOUNT_1, kLevels);
    if (!waves_) return false;
    int n = kRes;
    for (int lv = 0; lv < kLevels; ++lv) {
        std::vector<uint8_t> px((size_t)n * n * 4);
        for (int i = 0; i < n * n; ++i)
            for (int c = 0; c < 4; ++c)
                px[i * 4 + c] = (uint8_t)std::clamp((int)std::lround((L[c][i] - lo[c]) / (hi[c] - lo[c]) * 255.0), 0, 255);
        gpu.uploadTexture(waves_, px.data(), n, n, 4, 0, 0, 0, lv);
        if (n == 1) break;
        const int m = n / 2;
        for (auto& ch : L) {
            std::vector<float> d((size_t)m * m);
            for (int y = 0; y < m; ++y)
                for (int x = 0; x < m; ++x)
                    d[y * m + x] = 0.25f * (ch[2 * y * n + 2 * x] + ch[2 * y * n + 2 * x + 1] + ch[(2 * y + 1) * n + 2 * x] + ch[(2 * y + 1) * n + 2 * x + 1]);
            ch.swap(d);
        }
        n = m;
    }
    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
    si.enable_anisotropy = true;
    si.max_anisotropy = 8;
    si.max_lod = 16.0f;
    sampler_ = SDL_CreateGPUSampler(gpu.device(), &si);
    return sampler_ != nullptr;
}

void Water::shutdown() {
    if (!gpu_) return;
    if (waves_) SDL_ReleaseGPUTexture(gpu_->device(), waves_), waves_ = nullptr;
    if (sampler_) SDL_ReleaseGPUSampler(gpu_->device(), sampler_), sampler_ = nullptr;
}

void Water::fill(U& u, const float viewProj[16], const float camMod[2], double time, bool cubeReady) const {
    std::memcpy(u.viewProj, viewProj, sizeof(u.viewProj));
    u.wave[0] = std::max(0.05f, p.waveSize), u.wave[1] = std::max(0.0f, p.waveStrength);
    u.wave[2] = (float)std::fmod(time * p.waveSpeed, 3600.0), u.wave[3] = p.flowSpeed;
    for (int k = 0; k < 3; ++k) u.shallow[k] = p.shallow[k], u.deep[k] = p.deep[k];
    u.shallow[3] = std::max(0.1f, p.clarity), u.deep[3] = std::max(0.0f, p.foam);
    u.more[0] = p.reflections ? 1.0f : 0.0f, u.more[1] = std::max(0.0f, p.refraction), u.more[2] = std::max(0.0f, p.glint);
    u.more[3] = cubeReady ? 1.0f : 0.0f;
    u.cam[0] = camMod[0], u.cam[1] = camMod[1], u.cam[2] = (float)std::fmod(time, 3600.0), u.cam[3] = std::clamp(p.reflectivity, 0.0f, 1.0f);
    u.extra[0] = std::max(0.0f, p.murk), u.extra[1] = u.extra[2] = u.extra[3] = 0;
}

void Water::ui() {
    if (!ImGui::CollapsingHeader("Water")) return;
    ImGui::PushID("water");
    ImGui::Checkbox("screen-space reflections", &p.reflections);
    ImGui::SliderFloat("wave size", &p.waveSize, 0.2f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("wave strength", &p.waveStrength, 0.0f, 2.0f, "%.2f");
    ImGui::SliderFloat("wave speed", &p.waveSpeed, 0.0f, 4.0f, "%.2f");
    ImGui::SliderFloat("river flow", &p.flowSpeed, 0.0f, 4.0f, "%.2f");
    ImGui::SliderFloat("clarity (m)", &p.clarity, 0.2f, 20.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("reflectivity", &p.reflectivity, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("refraction", &p.refraction, 0.0f, 3.0f, "%.2f");
    ImGui::SliderFloat("foam", &p.foam, 0.0f, 3.0f, "%.2f");
    ImGui::SliderFloat("glint", &p.glint, 0.0f, 3.0f, "%.2f");
    ImGui::ColorEdit3("shallow tint", p.shallow);
    ImGui::SliderFloat("murk (scattering, /m)", &p.murk, 0.0f, 0.3f, "%.3f", ImGuiSliderFlags_Logarithmic);
    ImGui::ColorEdit3("scattered light tint", p.deep);
    ImGui::PopID();
}

bool Water::set(const std::string& spec) {
    struct F { const char* n; float* f; bool* b; };
    const F fs[] = {{"reflections", nullptr, &p.reflections}, {"waveSize", &p.waveSize, nullptr},     {"waveStrength", &p.waveStrength, nullptr},
                    {"waveSpeed", &p.waveSpeed, nullptr},     {"flowSpeed", &p.flowSpeed, nullptr},   {"clarity", &p.clarity, nullptr}, {"reflectivity", &p.reflectivity, nullptr}, {"murk", &p.murk, nullptr},
                    {"refraction", &p.refraction, nullptr},   {"foam", &p.foam, nullptr},             {"glint", &p.glint, nullptr}};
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
        if (!found) std::fprintf(stderr, "--water: no setting '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

}  // namespace rg
