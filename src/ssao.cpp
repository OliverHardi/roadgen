#include "ssao.hpp"

#include "gpu.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace rg {

namespace {
SDL_GPUGraphicsPipeline* fullscreen(Gpu& gpu, const char* frag, SDL_GPUTextureFormat fmt) {
    SDL_GPUShader* v = gpu.shader("sky.vert");
    SDL_GPUShader* f = gpu.shader(frag);
    SDL_GPUGraphicsPipeline* p = nullptr;
    if (v && f) {
        SDL_GPUColorTargetDescription ct{};
        ct.format = fmt;
        SDL_GPUGraphicsPipelineCreateInfo pi{};
        pi.vertex_shader = v;
        pi.fragment_shader = f;
        pi.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        pi.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        pi.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
        pi.target_info.color_target_descriptions = &ct;
        pi.target_info.num_color_targets = 1;
        p = SDL_CreateGPUGraphicsPipeline(gpu.device(), &pi);
        if (!p) std::fprintf(stderr, "ssao %s: %s\n", frag, SDL_GetError());
    }
    if (v) SDL_ReleaseGPUShader(gpu.device(), v);
    if (f) SDL_ReleaseGPUShader(gpu.device(), f);
    return p;
}
}  // namespace

bool Ssao::init(Gpu& gpu, SDL_GPUTextureFormat sceneFormat) {
    gpu_ = &gpu;
    aoPipe_ = fullscreen(gpu, "ssao.frag", SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT);
    applyPipe_ = fullscreen(gpu, "ssao_apply.frag", sceneFormat);
    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_NEAREST;
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    nearest_ = SDL_CreateGPUSampler(gpu.device(), &si);
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
    linear_ = SDL_CreateGPUSampler(gpu.device(), &si);
    return aoPipe_ && applyPipe_ && nearest_ && linear_;
}

void Ssao::shutdown() {
    if (!gpu_) return;
    SDL_GPUDevice* d = gpu_->device();
    for (SDL_GPUGraphicsPipeline** pp : {&aoPipe_, &applyPipe_})
        if (*pp) SDL_ReleaseGPUGraphicsPipeline(d, *pp), *pp = nullptr;
    for (SDL_GPUTexture*& t : ao_)
        if (t) SDL_ReleaseGPUTexture(d, t), t = nullptr;
    for (SDL_GPUSampler** s : {&nearest_, &linear_})
        if (*s) SDL_ReleaseGPUSampler(d, *s), *s = nullptr;
    gpu_ = nullptr;
}

bool Ssao::render(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* color, SDL_GPUTexture* target, SDL_GPUTexture* dist, uint32_t w, uint32_t h,
                  const Frame& f) {
    if (!p.on || p.strength <= 0.0f || !aoPipe_ || !applyPipe_ || !color || !target || !dist) {
        primed_ = false;
        return false;
    }
    const uint32_t hw = std::max(1u, (w + 1) / 2), hh = std::max(1u, (h + 1) / 2);
    if (hw != w_ || hh != h_ || !ao_[0]) {
        for (SDL_GPUTexture*& t : ao_) {
            if (t) SDL_ReleaseGPUTexture(gpu_->device(), t);
            t = gpu_->texture(hw, hh, SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
        }
        w_ = hw, h_ = hh;
        primed_ = false;
    }
    // (A jump: a teleport, a new shot. The frames before are of somewhere else.)
    const double cam[3] = {f.camX, f.camY, f.camZ};
    if (primed_ && std::abs(cam[0] - prevCam_[0]) + std::abs(cam[1] - prevCam_[1]) + std::abs(cam[2] - prevCam_[2]) > 50.0) primed_ = false;
    U u{};
    std::memcpy(u.viewProj, f.viewProj, sizeof u.viewProj);
    for (int k = 0; k < 3; ++k) u.f[k] = (float)f.f[k], u.r[k] = (float)f.r[k], u.u[k] = (float)f.u[k];
    u.params[0] = std::max(0.05f, p.radius), u.params[1] = std::clamp(p.strength, 0.0f, 1.0f), u.params[2] = std::max(1.0f, p.distance);
    u.params[3] = f.taa ? (float)(frame_++ % 1024) : 0.0f;
    u.more[0] = f.jitter[0], u.more[1] = f.jitter[1], u.more[2] = (float)std::clamp(p.samples, 1, 16);
    std::memcpy(u.prevViewProj, primed_ ? prevViewProj_ : f.viewProj, sizeof u.prevViewProj);
    for (int k = 0; k < 3; ++k) u.delta[k] = primed_ ? (float)(cam[k] - prevCam_[k]) : 0.0f;
    // (With TAA on, it blends the frames too: kept here as well, what darkened a point lingers after it's
    // gone, a car's trail; so less here, TAA smooths the rest.)
    const float keep = f.taa ? std::min(p.history, p.historyTaa) : p.history;
    u.delta[3] = primed_ ? std::clamp(keep, 0.0f, 0.97f) : 0.0f;
    const int next = 1 - cur_;
    {
        SDL_GPUColorTargetInfo ct{};
        ct.texture = ao_[next];
        ct.load_op = SDL_GPU_LOADOP_DONT_CARE, ct.store_op = SDL_GPU_STOREOP_STORE;
        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        SDL_BindGPUGraphicsPipeline(rp, aoPipe_);
        const SDL_GPUTextureSamplerBinding tb[2] = {{dist, nearest_}, {ao_[cur_], linear_}};
        SDL_BindGPUFragmentSamplers(rp, 0, tb, 2);
        SDL_PushGPUFragmentUniformData(cmd, 0, &u, sizeof u);
        SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
        SDL_EndGPURenderPass(rp);
    }
    {
        SDL_GPUColorTargetInfo ct{};
        ct.texture = target;
        ct.load_op = SDL_GPU_LOADOP_DONT_CARE, ct.store_op = SDL_GPU_STOREOP_STORE;
        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        SDL_BindGPUGraphicsPipeline(rp, applyPipe_);
        const SDL_GPUTextureSamplerBinding tb[3] = {{dist, nearest_}, {ao_[next], nearest_}, {color, nearest_}};
        SDL_BindGPUFragmentSamplers(rp, 0, tb, 3);
        SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
        SDL_EndGPURenderPass(rp);
    }
    cur_ = next;
    std::memcpy(prevViewProj_, f.viewProj, sizeof prevViewProj_);
    for (int k = 0; k < 3; ++k) prevCam_[k] = cam[k];
    primed_ = true;
    return true;
}

void Ssao::ui() {
    if (!ImGui::CollapsingHeader("Ambient occlusion")) return;
    ImGui::PushID("ssao");
    ImGui::Checkbox("on", &p.on);
    ImGui::SliderFloat("radius (m)", &p.radius, 0.2f, 6.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("strength", &p.strength, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("distance (m)", &p.distance, 20.0f, 600.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderInt("samples", &p.samples, 1, 16);
    ImGui::SliderFloat("history", &p.history, 0.0f, 0.97f, "%.2f");
    ImGui::SliderFloat("history with TAA", &p.historyTaa, 0.0f, 0.97f, "%.2f");
    ImGui::PopID();
}

bool Ssao::set(const std::string& spec) {
    struct F { const char* n; float* f; bool* b; int* i; };
    const F fs[] = {{"on", nullptr, &p.on, nullptr},
                    {"radius", &p.radius, nullptr, nullptr},
                    {"strength", &p.strength, nullptr, nullptr},
                    {"distance", &p.distance, nullptr, nullptr},
                    {"samples", nullptr, nullptr, &p.samples},
                    {"history", &p.history, nullptr, nullptr},
                    {"history-taa", &p.historyTaa, nullptr, nullptr}};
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
                else if (f.b) *f.b = v != 0;
                else *f.i = (int)v;
                found = true;
            }
        if (!found) std::fprintf(stderr, "--ssao: no setting '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

}  // namespace rg
