#include "taa.hpp"

#include "gpu.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace rg {

namespace {
constexpr SDL_GPUTextureFormat kFormat = SDL_GPU_TEXTUREFORMAT_R11G11B10_UFLOAT;  // (the history: half the bytes of RGBA16F)
constexpr SDL_GPUTextureFormat kDistFormat = SDL_GPU_TEXTUREFORMAT_R16_FLOAT;      // (what it saw: each pixel's distance; the scene's are half floats too)

double halton(uint32_t i, uint32_t b) {
    double f = 1, r = 0;
    for (; i > 0; i /= b) f /= b, r += f * (i % b);
    return r;
}
}  // namespace

bool Taa::init(Gpu& gpu) {
    gpu_ = &gpu;
    SDL_GPUShader* v = gpu.shader("sky.vert");
    SDL_GPUShader* fs = gpu.shader("taa.frag");
    if (v && fs) {
        SDL_GPUColorTargetDescription ct[2]{};
        ct[0].format = kFormat, ct[1].format = kDistFormat;
        SDL_GPUGraphicsPipelineCreateInfo pi{};
        pi.vertex_shader = v;
        pi.fragment_shader = fs;
        pi.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        pi.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        pi.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
        pi.target_info.color_target_descriptions = ct;
        pi.target_info.num_color_targets = 2;
        pipe_ = SDL_CreateGPUGraphicsPipeline(gpu.device(), &pi);
        if (!pipe_) std::fprintf(stderr, "taa: %s\n", SDL_GetError());
    }
    if (v) SDL_ReleaseGPUShader(gpu.device(), v);
    if (fs) SDL_ReleaseGPUShader(gpu.device(), fs);
    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    linear_ = SDL_CreateGPUSampler(gpu.device(), &si);
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_NEAREST;
    nearest_ = SDL_CreateGPUSampler(gpu.device(), &si);
    return pipe_ && linear_ && nearest_;
}

void Taa::shutdown() {
    if (!gpu_) return;
    SDL_GPUDevice* d = gpu_->device();
    if (pipe_) SDL_ReleaseGPUGraphicsPipeline(d, pipe_), pipe_ = nullptr;
    for (SDL_GPUTexture*& t : hist_)
        if (t) SDL_ReleaseGPUTexture(d, t), t = nullptr;
    for (SDL_GPUTexture*& t : dist_)
        if (t) SDL_ReleaseGPUTexture(d, t), t = nullptr;
    for (SDL_GPUSampler** s : {&linear_, &nearest_})
        if (*s) SDL_ReleaseGPUSampler(d, *s), *s = nullptr;
    gpu_ = nullptr;
}

void Taa::jitter(uint32_t w, uint32_t h, float out[2]) {
    out[0] = out[1] = 0.0f;
    if (!p.on || !pipe_ || w == 0 || h == 0) return;
    const uint32_t i = frame_ % 8 + 1;  // (Halton from 1: 0 would be the centre twice)
    out[0] = (float)((halton(i, 2) - 0.5) * 2.0 / w);
    out[1] = (float)((halton(i, 3) - 0.5) * 2.0 / h);
}

bool Taa::prepare(SDL_GPUTexture* scene, SDL_GPUTexture* dist, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, const Frame& f) {
    if (!p.on || !pipe_ || !scene || !dist) {
        primed_ = false;
        return false;
    }
    if (ow != w_ || oh != h_ || !hist_[0]) {
        for (int k = 0; k < 2; ++k) {
            if (hist_[k]) SDL_ReleaseGPUTexture(gpu_->device(), hist_[k]);
            if (dist_[k]) SDL_ReleaseGPUTexture(gpu_->device(), dist_[k]);
            hist_[k] = gpu_->texture(ow, oh, kFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
            dist_[k] = gpu_->texture(ow, oh, kDistFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
        }
        w_ = ow, h_ = oh;
        primed_ = false;
        if (!hist_[0] || !hist_[1] || !dist_[0] || !dist_[1]) return false;
    }
    U& u = u_;
    u = U{};
    for (int k = 0; k < 3; ++k) u.f[k] = (float)f.f[k], u.r[k] = (float)f.r[k], u.u[k] = (float)f.u[k];
    u.f[3] = f.jitter[0], u.r[3] = f.jitter[1];
    std::memcpy(u.prevViewProj, primed_ ? prevViewProj_ : f.viewProj, sizeof u.prevViewProj);
    const double cam[3] = {f.camX, f.camY, f.camZ};
    for (int k = 0; k < 3; ++k) u.delta[k] = primed_ ? (float)(cam[k] - prevCam_[k]) : 0.0f, cam_[k] = cam[k];
    u.params[0] = primed_ ? std::clamp(p.history, 0.0f, 0.98f) : 0.0f, u.params[1] = std::max(0.25f, p.clip);
    u.size[0] = (float)w, u.size[1] = (float)h, u.size[2] = (float)ow, u.size[3] = (float)oh;
    std::memcpy(viewProj_, f.viewProj, sizeof viewProj_);
    return true;
}

void Taa::finish() {
    cur_ = 1 - cur_;
    std::memcpy(prevViewProj_, viewProj_, sizeof prevViewProj_);
    for (int k = 0; k < 3; ++k) prevCam_[k] = cam_[k];
    primed_ = true;
    ++frame_;
}

SDL_GPUTexture* Taa::resolve(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* scene, SDL_GPUTexture* dist, uint32_t w, uint32_t h, uint32_t ow,
                             uint32_t oh, const Frame& f, SDL_GPUTexture* motion) {
    if (!prepare(scene, dist, w, h, ow, oh, f)) return scene;
    u_.params[2] = motion ? 1.0f : 0.0f;
    SDL_GPUColorTargetInfo ct[2]{};
    ct[0].texture = target(), ct[1].texture = dist_[1 - cur_];
    for (SDL_GPUColorTargetInfo& c : ct) c.load_op = SDL_GPU_LOADOP_DONT_CARE, c.store_op = SDL_GPU_STOREOP_STORE;
    SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, ct, 2, nullptr);
    SDL_BindGPUGraphicsPipeline(rp, pipe_);
    const SDL_GPUTextureSamplerBinding tb[5] = {{scene, linear_},
                                                {dist, nearest_},
                                                history(),
                                                {motion ? motion : dist, nearest_},
                                                {dist_[cur_], nearest_}};  // (scene: fetched, or bilinear where there's no history)
    SDL_BindGPUFragmentSamplers(rp, 0, tb, 5);
    SDL_PushGPUFragmentUniformData(cmd, 0, &u_, sizeof u_);
    SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
    SDL_EndGPURenderPass(rp);
    finish();
    return hist_[cur_];
}

void Taa::ui() {
    ImGui::PushID("taa");
    ImGui::Checkbox("TAA", &p.on);
    if (p.on) {
        ImGui::SliderFloat("TAA history", &p.history, 0.5f, 0.98f, "%.2f");
        ImGui::SliderFloat("TAA clip", &p.clip, 0.5f, 3.0f, "%.2f");
        ImGui::SliderFloat("render scale", &p.scale, 0.33f, 1.0f, "%.2f");
    }
    ImGui::PopID();
}

bool Taa::set(const std::string& spec) {
    struct F { const char* n; float* f; bool* b; };
    const F fs[] = {{"on", nullptr, &p.on}, {"history", &p.history, nullptr}, {"clip", &p.clip, nullptr},
                    {"scale", &p.scale, nullptr}};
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
        if (!found) std::fprintf(stderr, "--taa: no setting '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

}  // namespace rg
