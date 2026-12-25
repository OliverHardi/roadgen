#include "post.hpp"

#include "gpu.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace rg {

namespace {
constexpr int kLumRes = 128, kLumLevels = 8;  // 128 .. 1
constexpr SDL_GPUTextureFormat kBloomFormat = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;

SDL_GPUGraphicsPipeline* fullscreen(Gpu& gpu, const char* frag, SDL_GPUTextureFormat fmt, SDL_GPUSampleCount samples, bool add = false,
                                    SDL_GPUTextureFormat second = SDL_GPU_TEXTUREFORMAT_INVALID) {
    SDL_GPUShader* v = gpu.shader("sky.vert");
    SDL_GPUShader* f = gpu.shader(frag);
    SDL_GPUGraphicsPipeline* p = nullptr;
    if (v && f) {
        SDL_GPUColorTargetDescription cts[2] = {};
        SDL_GPUColorTargetDescription& ct = cts[0];
        ct.format = fmt;
        cts[1].format = second;
        if (add) {  // (added onto what's there)
            ct.blend_state.enable_blend = true;
            ct.blend_state.src_color_blendfactor = ct.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            ct.blend_state.src_alpha_blendfactor = ct.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            ct.blend_state.color_blend_op = ct.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        }
        SDL_GPUGraphicsPipelineCreateInfo pi{};
        pi.vertex_shader = v;
        pi.fragment_shader = f;
        pi.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        pi.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        pi.multisample_state.sample_count = samples;
        pi.target_info.color_target_descriptions = cts;
        pi.target_info.num_color_targets = second == SDL_GPU_TEXTUREFORMAT_INVALID ? 1 : 2;
        p = SDL_CreateGPUGraphicsPipeline(gpu.device(), &pi);
        if (!p) std::fprintf(stderr, "post %s: %s\n", frag, SDL_GetError());
    }
    if (v) SDL_ReleaseGPUShader(gpu.device(), v);
    if (f) SDL_ReleaseGPUShader(gpu.device(), f);
    return p;
}
}  // namespace

bool Post::init(Gpu& gpu, SDL_GPUTextureFormat targetFormat, SDL_GPUSampleCount targetSamples) {
    gpu_ = &gpu;
    meterPipe_ = fullscreen(gpu, "post_meter.frag", SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT, SDL_GPU_SAMPLECOUNT_1);
    adaptPipe_ = fullscreen(gpu, "post_adapt.frag", SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT, SDL_GPU_SAMPLECOUNT_1);
    tonePipe_ = fullscreen(gpu, "post_tone.frag", targetFormat, targetSamples);
    downFirstPipe_ = fullscreen(gpu, "post_bloom.frag:DOWN:KARIS", kBloomFormat, SDL_GPU_SAMPLECOUNT_1);
    downPipe_ = fullscreen(gpu, "post_bloom.frag:DOWN", kBloomFormat, SDL_GPU_SAMPLECOUNT_1);
    upPipe_ = fullscreen(gpu, "post_bloom.frag", kBloomFormat, SDL_GPU_SAMPLECOUNT_1, true);
    flarePipe_ = fullscreen(gpu, "post_flare.frag", kBloomFormat, SDL_GPU_SAMPLECOUNT_1);
    lum_ = gpu.texture(kLumRes, kLumRes, SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER, 1,
                       SDL_GPU_SAMPLECOUNT_1, kLumLevels);
    for (SDL_GPUTexture*& e : exposure_)
        e = gpu.texture(1, 1, SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    si.max_lod = 16;
    linear_ = SDL_CreateGPUSampler(gpu.device(), &si);
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_NEAREST;
    nearest_ = SDL_CreateGPUSampler(gpu.device(), &si);
    return meterPipe_ && adaptPipe_ && tonePipe_ && downFirstPipe_ && downPipe_ && upPipe_ && flarePipe_ && lum_ && exposure_[0] &&
           exposure_[1] && linear_ && nearest_;
}

void Post::shutdown() {
    if (!gpu_) return;
    SDL_GPUDevice* d = gpu_->device();
    for (SDL_GPUGraphicsPipeline** pp : {&meterPipe_, &adaptPipe_, &tonePipe_, &downFirstPipe_, &downPipe_, &upPipe_, &flarePipe_})
        if (*pp) SDL_ReleaseGPUGraphicsPipeline(d, *pp), *pp = nullptr;
    for (SDL_GPUTexture** t : {&lum_, &exposure_[0], &exposure_[1], &flare_})
        if (*t) SDL_ReleaseGPUTexture(d, *t), *t = nullptr;
    for (SDL_GPUTexture*& t : bloom_)
        if (t) SDL_ReleaseGPUTexture(d, t), t = nullptr;
    for (SDL_GPUSampler** s : {&linear_, &nearest_})
        if (*s) SDL_ReleaseGPUSampler(d, *s), *s = nullptr;
    gpu_ = nullptr;
}

void Post::ensureBloom(uint32_t w, uint32_t h) {
    if (w == w_ && h == h_ && bloom_[0]) return;
    SDL_GPUDevice* d = gpu_->device();
    for (SDL_GPUTexture*& t : bloom_)
        if (t) SDL_ReleaseGPUTexture(d, t), t = nullptr;
    if (flare_) SDL_ReleaseGPUTexture(d, flare_), flare_ = nullptr;
    uint32_t bw = w, bh = h;
    for (int i = 0; i < kBloomLevels; ++i) {
        bw = std::max(1u, bw / 2), bh = std::max(1u, bh / 2);
        bloomW_[i] = bw, bloomH_[i] = bh;
        bloom_[i] = gpu_->texture(bw, bh, kBloomFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
    }
    flare_ = gpu_->texture(bloomW_[2], bloomH_[2], kBloomFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
    w_ = w, h_ = h;
}

void Post::setSun(const float viewProj[16], const float sunDir[3], const float disc[3], uint32_t w, uint32_t h) {
    if (gpu_) ensureBloom(w, h);
    // The disc's middle on screen: the direction projected (w = 0: at infinity), and a point a disc's radius off it.
    auto project = [&](const float v[3], float uv[2]) {
        float c[4];
        for (int i = 0; i < 4; ++i) c[i] = viewProj[i] * v[0] + viewProj[4 + i] * v[1] + viewProj[8 + i] * v[2];
        if (c[3] <= 1e-6f) return false;
        uv[0] = 0.5f + 0.5f * c[0] / c[3], uv[1] = 0.5f - 0.5f * c[1] / c[3];
        return true;
    };
    float a[2], b[2];
    const float s[3] = {sunDir[0], sunDir[1], sunDir[2]};
    // (A perpendicular: across the sun, level.)
    float px = -s[1], py = s[0];
    const float pl = std::max(1e-6f, std::sqrt(px * px + py * py));
    px /= pl, py /= pl;
    const float r = 0.0055f;  // rad: the disc as sky.frag draws it
    const float o[3] = {s[0] + px * r, s[1] + py * r, s[2]};
    const bool front = project(s, a) && project(o, b);
    sun_[0] = a[0], sun_[1] = a[1];
    sun_[2] = front ? std::max(1.0f, std::hypot((b[0] - a[0]) * w, (b[1] - a[1]) * h)) : 1.0f;
    sun_[3] = front && sunDir[2] > -0.02f ? 1.0f : 0.0f;
    for (int k = 0; k < 3; ++k) sunCol_[k] = disc[k];
    sunCol_[3] = 0.2126f * disc[0] + 0.7152f * disc[1] + 0.0722f * disc[2];
}

void Post::fill(U& u, bool snap) const {
    u = U{};
    u.a[0] = dt_, u.a[1] = p.adaptation, u.a[2] = p.compensation, u.a[3] = p.autoExposure ? 1.0f : 0.0f;
    u.b[0] = p.minEV, u.b[1] = p.maxEV, u.b[2] = std::max(0.01f, p.brighten), u.b[3] = std::max(0.01f, p.darken);
    u.c[0] = snap ? 1.0f : 0.0f, u.c[1] = p.agx ? (float)std::clamp(p.look, 0, 2) : -1.0f, u.c[2] = p.saturation;
    for (int k = 0; k < 4; ++k) u.d[k] = sun_[k], u.f[k] = sunCol_[k];
    for (int k = 0; k < 4; ++k) u.g[k] = pan_[k];
    u.e[0] = p.effects ? p.bloom : 0.0f, u.e[1] = p.effects && !noFlare ? p.flare : 0.0f, u.e[2] = p.glare, u.e[3] = p.flareThreshold;
}

void Post::pass(SDL_GPUCommandBuffer* cmd, SDL_GPUGraphicsPipeline* pipe, SDL_GPUTexture* dst, bool load, SDL_GPUTexture* src, const U* u) {
    SDL_GPUColorTargetInfo ct{};
    ct.texture = dst;
    ct.load_op = load ? SDL_GPU_LOADOP_LOAD : SDL_GPU_LOADOP_DONT_CARE;
    ct.store_op = SDL_GPU_STOREOP_STORE;
    SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
    SDL_BindGPUGraphicsPipeline(rp, pipe);
    const SDL_GPUTextureSamplerBinding tb[2] = {{src, linear_}, {exposure_[cur_], nearest_}};
    SDL_BindGPUFragmentSamplers(rp, 0, tb, 2);
    if (u) SDL_PushGPUFragmentUniformData(cmd, 0, u, sizeof *u);
    SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
    SDL_EndGPURenderPass(rp);
}

void Post::expose(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* hdr, bool snap) {
    if (!meterPipe_ || !adaptPipe_ || !hdr || !w_) return;
    const uint64_t now = SDL_GetTicksNS();
    dt_ = lastNs_ ? (float)std::min(0.25, (now - lastNs_) * 1e-9) : 0.0f;  // (a stall doesn't jump the eye)
    lastNs_ = now;
    snap = snap || !primed_;
    primed_ = true;
    U u;
    fill(u, snap);
    // The meter: log luminance into the 128² texture, then averaged down its mips.
    {
        SDL_GPUColorTargetInfo ct{};
        ct.texture = lum_;
        ct.load_op = SDL_GPU_LOADOP_DONT_CARE;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        SDL_BindGPUGraphicsPipeline(rp, meterPipe_);
        const SDL_GPUTextureSamplerBinding tb{hdr, linear_};
        SDL_BindGPUFragmentSamplers(rp, 0, &tb, 1);
        SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
        SDL_EndGPURenderPass(rp);
        SDL_GenerateMipmapsForGPUTexture(cmd, lum_);
    }
    // The eye: from last frame's exposure toward this frame's target (and how much of the sun's disc shows).
    {
        const int next = 1 - cur_;
        SDL_GPUColorTargetInfo ct{};
        ct.texture = exposure_[next];
        ct.load_op = SDL_GPU_LOADOP_DONT_CARE;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        SDL_BindGPUGraphicsPipeline(rp, adaptPipe_);
        const SDL_GPUTextureSamplerBinding tb[3] = {{lum_, linear_}, {exposure_[cur_], nearest_}, {hdr, nearest_}};
        SDL_BindGPUFragmentSamplers(rp, 0, tb, 3);
        SDL_PushGPUFragmentUniformData(cmd, 0, &u, sizeof u);
        SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
        SDL_EndGPURenderPass(rp);
        cur_ = next;
    }
    // Bloom down (the flare from its third level before the way back up adds onto it), then up.
    if (!downFirstPipe_ || !bloom_[0] || !p.effects) return;
    pass(cmd, downFirstPipe_, bloom_[0], false, hdr, &u);
    for (int i = 1; i < kBloomLevels; ++i) pass(cmd, downPipe_, bloom_[i], false, bloom_[i - 1], &u);
    pass(cmd, flarePipe_, flare_, false, bloom_[4], &u);
    for (int i = kBloomLevels - 2; i >= 0; --i) pass(cmd, upPipe_, bloom_[i], true, bloom_[i + 1], &u);
}

void Post::tonemap(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* rp, SDL_GPUTexture* hdr) {
    if (!tonePipe_ || !hdr || !bloom_[0]) return;
    U u;
    fill(u, false);
    SDL_BindGPUGraphicsPipeline(rp, tonePipe_);
    const SDL_GPUTextureSamplerBinding tb[4] = {{hdr, linear_}, {exposure_[cur_], nearest_}, {bloom_[0], linear_}, {flare_, linear_}};
    SDL_BindGPUFragmentSamplers(rp, 0, tb, 4);
    SDL_PushGPUFragmentUniformData(cmd, 0, &u, sizeof u);
    SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
}

double Post::setPanini(double d, double fovY, double aspect) {
    d = std::clamp(d, 0.0, 1.0);
    if (d <= 1e-3) {
        for (float& f : pan_) f = 0.0f;
        shownAcross_ = (float)(2.0 * std::atan(std::tan(0.5 * fovY) * aspect) * 180.0 / M_PI);
        return fovY;
    }
    // The crop: how far in the screen's edge must come (as a fraction) for
    // the render's edge, e (tan), to reach it: through the cylinder.
    auto edge = [d](double e) {
        const double cylMinusD = 1.0 / std::sqrt(e * e + 1.0);
        return e * cylMinusD * (1.0 + d) / (cylMinusD + d) / e;
    };
    auto scale = [&](double ty) { return std::min(edge(ty * aspect), edge(ty)); };
    // Straight ahead the projection's 1:1, so the screen shows the render's
    // tan times the scale there: wider until that's fovY's.
    const double t0 = std::tan(0.5 * fovY);
    double t = t0;
    for (int i = 0; i < 40; ++i) t = t0 / scale(t);
    pan_[0] = (float)d, pan_[1] = (float)scale(t), pan_[2] = (float)(t * aspect), pan_[3] = (float)t;
    shownAcross_ = (float)(2.0 * std::atan(t * aspect) * 180.0 / M_PI);
    return 2.0 * std::atan(t);
}

void Post::ui() {
    if (!ImGui::CollapsingHeader("Exposure and tone")) return;
    ImGui::PushID("post");
    ImGui::Checkbox("auto exposure (eye)", &p.autoExposure);
    ImGui::SliderFloat("compensation (EV)", &p.compensation, -4.0f, 4.0f, "%.2f");
    ImGui::SliderFloat("adaptation", &p.adaptation, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("min EV", &p.minEV, -8.0f, 0.0f, "%.1f");
    ImGui::SliderFloat("max EV", &p.maxEV, 0.0f, 8.0f, "%.1f");
    ImGui::SliderFloat("into bright (s)", &p.brighten, 0.05f, 5.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("into dark (s)", &p.darken, 0.05f, 20.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::Checkbox("AgX", &p.agx);
    ImGui::Combo("look", &p.look, "none\0punchy\0golden\0");
    ImGui::SliderFloat("saturation", &p.saturation, 0.0f, 2.0f, "%.2f");
    ImGui::Checkbox("bloom and lens flare", &p.effects);
    ImGui::SliderFloat("bloom", &p.bloom, 0.0f, 0.3f, "%.3f");
    ImGui::SliderFloat("lens flare", &p.flare, 0.0f, 3.0f, "%.2f");
    ImGui::SliderFloat("flare threshold", &p.flareThreshold, 0.2f, 20.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("sun glare", &p.glare, 0.0f, 3.0f, "%.2f");
    ImGui::SeparatorText("driving view");
    ImGui::SliderFloat("fov (deg, up and down)", &p.driveFov, 35.0f, 100.0f, "%.0f");
    ImGui::SliderFloat("Panini", &p.panini, 0.0f, 1.0f, "%.2f");
    ImGui::Text("seen across: %.0f deg", shownAcross_);
    ImGui::PopID();
}

bool Post::set(const std::string& spec) {
    struct F { const char* n; float* f; bool* b; int* i; };
    const F fs[] = {{"auto", nullptr, &p.autoExposure, nullptr},     {"compensation", &p.compensation, nullptr, nullptr},
                    {"adaptation", &p.adaptation, nullptr, nullptr}, {"minEV", &p.minEV, nullptr, nullptr},
                    {"maxEV", &p.maxEV, nullptr, nullptr},           {"brighten", &p.brighten, nullptr, nullptr},
                    {"darken", &p.darken, nullptr, nullptr},         {"agx", nullptr, &p.agx, nullptr},
                    {"look", nullptr, nullptr, &p.look},             {"saturation", &p.saturation, nullptr, nullptr},
                    {"bloom", &p.bloom, nullptr, nullptr},           {"flare", &p.flare, nullptr, nullptr},
                    {"flareThreshold", &p.flareThreshold, nullptr, nullptr}, {"glare", &p.glare, nullptr, nullptr},
                    {"effects", nullptr, &p.effects, nullptr}, {"panini", &p.panini, nullptr, nullptr}, {"driveFov", &p.driveFov, nullptr, nullptr}};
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
        if (!found) std::fprintf(stderr, "--post: no setting '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

}  // namespace rg
