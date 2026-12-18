#include "rays.hpp"

#include "gpu.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace rg {

namespace {
constexpr SDL_GPUTextureFormat kFormat = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;
constexpr float kFarHaze = 0.12f / 1000.0f;  // per m: the air's past the shadows' reach (only for the clouds' shadows in it)
constexpr float kFar = 60000.0f;  // m: how far the clouds' shadows are marched (the edge of their map)

// add: onto the scene (rgb added, the scene times a); second: a second target's format (none: SDL_GPU_TEXTUREFORMAT_INVALID).
SDL_GPUGraphicsPipeline* fullscreen(Gpu& gpu, const char* frag, SDL_GPUTextureFormat fmt, bool add,
                                    SDL_GPUTextureFormat second = SDL_GPU_TEXTUREFORMAT_INVALID) {
    SDL_GPUShader* v = gpu.shader("sky.vert");
    SDL_GPUShader* f = gpu.shader(frag);
    SDL_GPUGraphicsPipeline* p = nullptr;
    if (v && f) {
        SDL_GPUColorTargetDescription cts[2] = {};
        SDL_GPUColorTargetDescription& ct = cts[0];
        ct.format = fmt;
        cts[1].format = second;
        if (add) {
            ct.blend_state.enable_blend = true;
            ct.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            ct.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
            ct.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
            ct.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            ct.blend_state.color_blend_op = ct.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        }
        SDL_GPUGraphicsPipelineCreateInfo pi{};
        pi.vertex_shader = v;
        pi.fragment_shader = f;
        pi.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        pi.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        pi.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
        pi.target_info.color_target_descriptions = cts;
        pi.target_info.num_color_targets = second == SDL_GPU_TEXTUREFORMAT_INVALID ? 1 : 2;
        p = SDL_CreateGPUGraphicsPipeline(gpu.device(), &pi);
        if (!p) std::fprintf(stderr, "rays %s: %s\n", frag, SDL_GetError());
    }
    if (v) SDL_ReleaseGPUShader(gpu.device(), v);
    if (f) SDL_ReleaseGPUShader(gpu.device(), f);
    return p;
}
}  // namespace

bool Rays::init(Gpu& gpu, SDL_GPUTextureFormat sceneFormat) {
    gpu_ = &gpu;
    marchPipe_ = fullscreen(gpu, "rays.frag", kFormat, false, SDL_GPU_TEXTUREFORMAT_R16_FLOAT);
    addPipe_ = fullscreen(gpu, "rays_add.frag", sceneFormat, true);
    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    linear_ = SDL_CreateGPUSampler(gpu.device(), &si);
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_NEAREST;
    nearest_ = SDL_CreateGPUSampler(gpu.device(), &si);
    return marchPipe_ && addPipe_ && linear_ && nearest_;
}

void Rays::shutdown() {
    if (!gpu_) return;
    SDL_GPUDevice* d = gpu_->device();
    for (SDL_GPUGraphicsPipeline** pp : {&marchPipe_, &addPipe_})
        if (*pp) SDL_ReleaseGPUGraphicsPipeline(d, *pp), *pp = nullptr;
    for (SDL_GPUTexture*& t : hist_)
        if (t) SDL_ReleaseGPUTexture(d, t), t = nullptr;
    for (SDL_GPUTexture*& t : shade_)
        if (t) SDL_ReleaseGPUTexture(d, t), t = nullptr;
    for (SDL_GPUSampler** s : {&linear_, &nearest_})
        if (*s) SDL_ReleaseGPUSampler(d, *s), *s = nullptr;
    gpu_ = nullptr;
}

void Rays::render(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* hdr, SDL_GPUTexture* dist, uint32_t w, uint32_t h, const Frame& f) {
    if (!p.on || !marchPipe_ || !addPipe_ || !hdr || !dist || !f.shadowU || f.sun[2] < 0.01f) {
        primed_ = false;
        return;
    }
    const uint32_t hw = std::max(1u, (w + 1) / 2), hh = std::max(1u, (h + 1) / 2);
    if (hw != w_ || hh != h_ || !hist_[0]) {
        for (int k = 0; k < 2; ++k) {
            if (hist_[k]) SDL_ReleaseGPUTexture(gpu_->device(), hist_[k]);
            if (shade_[k]) SDL_ReleaseGPUTexture(gpu_->device(), shade_[k]);
            hist_[k] = gpu_->texture(hw, hh, kFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
            shade_[k] = gpu_->texture(hw, hh, SDL_GPU_TEXTUREFORMAT_R16_FLOAT, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
        }
        w_ = hw, h_ = hh;
        primed_ = false;
    }
    U u{};
    for (int k = 0; k < 3; ++k) u.f[k] = (float)f.f[k], u.r[k] = (float)f.r[k], u.u[k] = (float)f.u[k], u.sun[k] = f.sun[k];
    u.sun[3] = p.haze / 1000.0f;
    for (int k = 0; k < 3; ++k) u.col[k] = f.sunLin[k];
    u.col[3] = p.strength;
    std::memcpy(u.prevViewProj, primed_ ? prevViewProj_ : f.viewProj, sizeof u.prevViewProj);
    const double cam[3] = {f.camX, f.camY, f.camZ};
    for (int k = 0; k < 3; ++k) u.delta[k] = primed_ ? (float)(cam[k] - prevCam_[k]) : 0.0f;
    u.delta[3] = (float)(frame_++ % 1024);
    u.params[0] = (float)std::clamp(p.steps, 1, 64), u.params[1] = f.reach, u.params[2] = std::clamp(p.forward, 0.0f, 0.95f);
    u.params[3] = primed_ ? std::clamp(p.history, 0.0f, 0.98f) : 0.0f;
    u.more[0] = std::max(0.0f, p.clouds), u.more[1] = kFar, u.more[2] = kFarHaze;
    // The march (with the frames before) into the next history.
    const int next = 1 - cur_;
    {
        SDL_GPUColorTargetInfo ct[2] = {};
        ct[0].texture = hist_[next], ct[1].texture = shade_[next];
        for (SDL_GPUColorTargetInfo& c : ct) c.load_op = SDL_GPU_LOADOP_DONT_CARE, c.store_op = SDL_GPU_STOREOP_STORE;
        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, ct, 2, nullptr);
        SDL_BindGPUGraphicsPipeline(rp, marchPipe_);
        const SDL_GPUTextureSamplerBinding tb[5] = {{dist, nearest_}, {hist_[cur_], linear_}, f.shadowMap, f.cloudShadow, {shade_[cur_], linear_}};
        SDL_BindGPUFragmentSamplers(rp, 0, tb, 5);
        SDL_PushGPUFragmentUniformData(cmd, 0, &u, sizeof u);
        SDL_PushGPUFragmentUniformData(cmd, 1, f.shadowU, f.shadowUSize);
        SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
        SDL_EndGPURenderPass(rp);
    }
    cur_ = next;
    // Onto the scene.
    {
        SDL_GPUColorTargetInfo ct{};
        ct.texture = hdr;
        ct.load_op = SDL_GPU_LOADOP_LOAD;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        SDL_BindGPUGraphicsPipeline(rp, addPipe_);
        const SDL_GPUTextureSamplerBinding tb[3] = {{dist, nearest_}, {hist_[cur_], nearest_}, {shade_[cur_], nearest_}};
        SDL_BindGPUFragmentSamplers(rp, 0, tb, 3);
        SDL_PushGPUFragmentUniformData(cmd, 0, &u, sizeof u);
        SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
        SDL_EndGPURenderPass(rp);
    }
    std::memcpy(prevViewProj_, f.viewProj, sizeof prevViewProj_);
    for (int k = 0; k < 3; ++k) prevCam_[k] = cam[k];
    primed_ = true;
}

void Rays::ui() {
    if (!ImGui::CollapsingHeader("Light shafts")) return;
    ImGui::PushID("rays");
    ImGui::Checkbox("on", &p.on);
    ImGui::SliderFloat("strength", &p.strength, 0.0f, 16.0f, "%.2f");
    ImGui::SliderFloat("haze (per km)", &p.haze, 0.02f, 5.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("forward scattering", &p.forward, 0.0f, 0.95f, "%.2f");
    ImGui::SliderFloat("clouds' shadows", &p.clouds, 0.0f, 1.0f, "%.2f");
    ImGui::SliderInt("steps a frame", &p.steps, 2, 48);
    ImGui::SliderFloat("history", &p.history, 0.0f, 0.98f, "%.2f");
    ImGui::PopID();
}

bool Rays::set(const std::string& spec) {
    struct F { const char* n; float* f; bool* b; int* i; };
    const F fs[] = {{"on", nullptr, &p.on, nullptr},           {"strength", &p.strength, nullptr, nullptr}, {"haze", &p.haze, nullptr, nullptr},
                    {"forward", &p.forward, nullptr, nullptr}, {"steps", nullptr, nullptr, &p.steps},      {"history", &p.history, nullptr, nullptr},
                    {"clouds", &p.clouds, nullptr, nullptr}};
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
        if (!found) std::fprintf(stderr, "--rays: no setting '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

}  // namespace rg
