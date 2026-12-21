#include "crush.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace rg {

namespace {
constexpr SDL_GPUTextureFormat kFormat = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;
struct StampVert { float x, y, dx, dy, a, full; };
}  // namespace

bool Crush::init(Gpu& gpu) {
    gpu_ = &gpu;
    SDL_GPUDevice* d = gpu.device();
    for (SDL_GPUTexture*& t : tex_) t = gpu.texture(kRes, kRes, kFormat, SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET);
    SDL_GPUSamplerCreateInfo sc{};
    sc.min_filter = sc.mag_filter = SDL_GPU_FILTER_LINEAR;
    sc.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    sc.address_mode_u = sc.address_mode_v = sc.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    sampler_ = SDL_CreateGPUSampler(d, &sc);

    SDL_GPUColorTargetDescription ct{};
    ct.format = kFormat;
    SDL_GPUGraphicsPipelineCreateInfo ci{};
    ci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    ci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    ci.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
    ci.target_info.color_target_descriptions = &ct;
    ci.target_info.num_color_targets = 1;
    {  // the fade: one triangle over it all
        SDL_GPUShader* v = gpu.shader("sky.vert");
        SDL_GPUShader* f = gpu.shader("crush.frag:FADE");
        if (v && f) {
            ci.vertex_shader = v, ci.fragment_shader = f;
            fade_ = SDL_CreateGPUGraphicsPipeline(d, &ci);
        }
        if (v) SDL_ReleaseGPUShader(d, v);
        if (f) SDL_ReleaseGPUShader(d, f);
    }
    {  // the footprints, blended over it
        SDL_GPUShader* v = gpu.shader("crush.vert");
        SDL_GPUShader* f = gpu.shader("crush.frag");
        if (v && f) {
            SDL_GPUVertexBufferDescription vb{};
            vb.pitch = sizeof(StampVert);
            vb.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
            const SDL_GPUVertexAttribute at[2] = {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0},
                                                  {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT4, 8}};
            ci.vertex_input_state.vertex_buffer_descriptions = &vb;
            ci.vertex_input_state.num_vertex_buffers = 1;
            ci.vertex_input_state.vertex_attributes = at;
            ci.vertex_input_state.num_vertex_attributes = 2;
            ct.blend_state.enable_blend = true;
            ct.blend_state.src_color_blendfactor = ct.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
            ct.blend_state.dst_color_blendfactor = ct.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
            ct.blend_state.color_blend_op = ct.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
            ci.vertex_shader = v, ci.fragment_shader = f;
            stamp_ = SDL_CreateGPUGraphicsPipeline(d, &ci);
            // (bodies over it: the most of the two, the hardness only)
            ct.blend_state.src_color_blendfactor = ct.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            ct.blend_state.src_alpha_blendfactor = ct.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            ct.blend_state.color_blend_op = ct.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_MAX;
            ct.blend_state.enable_color_write_mask = true;
            ct.blend_state.color_write_mask = SDL_GPU_COLORCOMPONENT_R;
            under_ = SDL_CreateGPUGraphicsPipeline(d, &ci);
        }
        if (v) SDL_ReleaseGPUShader(d, v);
        if (f) SDL_ReleaseGPUShader(d, f);
    }
    ready_ = tex_[0] && tex_[1] && sampler_ && fade_ && stamp_ && under_;
    if (!ready_) std::fprintf(stderr, "crush: init failed (%s), the grass isn't pressed\n", SDL_GetError());
    return ready_;
}

void Crush::shutdown() {
    if (!gpu_) return;
    SDL_GPUDevice* d = gpu_->device();
    for (SDL_GPUTexture*& t : tex_)
        if (t) SDL_ReleaseGPUTexture(d, t), t = nullptr;
    if (fade_) SDL_ReleaseGPUGraphicsPipeline(d, fade_);
    if (stamp_) SDL_ReleaseGPUGraphicsPipeline(d, stamp_);
    if (under_) SDL_ReleaseGPUGraphicsPipeline(d, under_);
    if (sampler_) SDL_ReleaseGPUSampler(d, sampler_);
    if (vb_) gpu_->releaseBuffer(vb_);
    fade_ = stamp_ = under_ = nullptr, sampler_ = nullptr, vb_ = nullptr;
    gpu_ = nullptr;
    ready_ = false;
}

void Crush::plan(double cx, double cy, double dt, const std::vector<Print>& prints) {
    planned_ = false;
    if (!ready_) return;
    const int64_t ox = (int64_t)std::floor(cx / kTexel) - kRes / 2, oy = (int64_t)std::floor(cy / kTexel) - kRes / 2;
    shift_[0] = (int)std::clamp<int64_t>(ox - ox_, -2 * kRes, 2 * kRes), shift_[1] = (int)std::clamp<int64_t>(oy - oy_, -2 * kRes, 2 * kRes);
    ox_ = ox, oy_ = oy;
    dt_ = (float)std::clamp(dt, 0.0, 0.25);
    const float full = 1.0f + hold / std::max(recover, 0.1f);
    std::vector<StampVert> v;
    underVerts_ = 0;
    for (int pass = 0; pass < 2; ++pass)  // (the bodies over it first, then what's on it)
    for (const Print& p : prints) {
        const size_t n = p.xy.size() / 2;
        if (n < 3 || p.a <= 0 || p.under != (pass == 0)) continue;
        auto at = [&](size_t i) {
            return StampVert{(float)(p.xy[2 * i] / kTexel - (double)ox), (float)(p.xy[2 * i + 1] / kTexel - (double)oy), p.dx, p.dy,
                             std::min(p.a, 1.0f), p.under ? std::min(under, full) : full};
        };
        bool in = false;  // (any of it on the texture?)
        for (size_t i = 0; i < n && !in; ++i) {
            const StampVert q = at(i);
            in = q.x > -64 && q.x < kRes + 64 && q.y > -64 && q.y < kRes + 64;
        }
        if (!in) continue;
        for (size_t i = 1; i + 1 < n; ++i) v.push_back(at(0)), v.push_back(at(i)), v.push_back(at(i + 1));
        if (pass == 0) underVerts_ = (uint32_t)v.size();
    }
    verts_ = (uint32_t)v.size();
    if (verts_) {
        const uint32_t bytes = verts_ * (uint32_t)sizeof(StampVert);
        if (bytes > vbCap_) {
            if (vb_) gpu_->releaseBuffer(vb_);
            vbCap_ = std::max<uint32_t>(bytes * 2, 4096);
            vb_ = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, vbCap_);
        }
        gpu_->uploadBuffer(vb_, v.data(), bytes);
    }
    planned_ = true;
}

void Crush::render(SDL_GPUCommandBuffer* cmd) {
    if (!planned_) return;
    const int next = 1 - cur_;
    SDL_GPUColorTargetInfo ct{};
    ct.texture = tex_[next];
    ct.load_op = SDL_GPU_LOADOP_DONT_CARE;
    ct.store_op = SDL_GPU_STOREOP_STORE;
    SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
    // (the last frame's, moved under the camera, faded)
    const float u[4] = {(float)shift_[0], (float)shift_[1], dt_ / std::max(recover, 0.1f), have_ ? 0.0f : 1.0f};
    SDL_BindGPUGraphicsPipeline(rp, fade_);
    const SDL_GPUTextureSamplerBinding tb{tex_[cur_], sampler_};
    SDL_BindGPUFragmentSamplers(rp, 0, &tb, 1);
    SDL_PushGPUFragmentUniformData(cmd, 0, u, sizeof u);
    SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
    if (verts_) {
        const SDL_GPUBufferBinding b{vb_, 0};
        if (underVerts_) {
            SDL_BindGPUGraphicsPipeline(rp, under_);
            SDL_BindGPUVertexBuffers(rp, 0, &b, 1);
            SDL_DrawGPUPrimitives(rp, underVerts_, 1, 0, 0);
        }
        if (verts_ > underVerts_) {
            SDL_BindGPUGraphicsPipeline(rp, stamp_);
            SDL_BindGPUVertexBuffers(rp, 0, &b, 1);
            SDL_DrawGPUPrimitives(rp, verts_ - underVerts_, 1, underVerts_, 0);
        }
    }
    SDL_EndGPURenderPass(rp);
    cur_ = next;
    have_ = true;
    planned_ = false;
}

void Crush::params(double camX, double camY, float out[4]) const {
    out[0] = (float)((double)ox_ * kTexel - camX), out[1] = (float)((double)oy_ * kTexel - camY);
    out[2] = (float)(1.0 / kExtent);
    out[3] = ready_ && have_ ? 1.0f : 0.0f;
}

}  // namespace rg
