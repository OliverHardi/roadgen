#include "gfx.hpp"

#include <algorithm>
#include <cstdio>
#include <iterator>

namespace rg {
namespace {

SDL_GPUGraphicsPipeline* makePipeline(Gpu& gpu, const char* vs, const char* fs, uint32_t stride,
                                      std::initializer_list<SDL_GPUVertexAttribute> attrs, SDL_GPUTextureFormat colorFormat,
                                      SDL_GPUSampleCount samples) {
    SDL_GPUShader* v = gpu.shader(vs);
    SDL_GPUShader* f = gpu.shader(fs);
    if (!v || !f) return nullptr;
    SDL_GPUVertexBufferDescription vb{};
    vb.slot = 0;
    vb.pitch = stride;
    vb.input_rate = SDL_GPU_VERTEXINPUTRATE_VERTEX;
    std::vector<SDL_GPUVertexAttribute> at(attrs);
    SDL_GPUColorTargetDescription ct{};
    ct.format = colorFormat;
    ct.blend_state.enable_blend = true;
    ct.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
    ct.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
    ct.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
    ct.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    ct.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
    SDL_GPUGraphicsPipelineCreateInfo ci{};
    ci.vertex_shader = v;
    ci.fragment_shader = f;
    ci.vertex_input_state.vertex_buffer_descriptions = &vb;
    ci.vertex_input_state.num_vertex_buffers = 1;
    ci.vertex_input_state.vertex_attributes = at.data();
    ci.vertex_input_state.num_vertex_attributes = (uint32_t)at.size();
    ci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    ci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    ci.multisample_state.sample_count = samples;
    ci.target_info.color_target_descriptions = &ct;
    ci.target_info.num_color_targets = 1;
    SDL_GPUGraphicsPipeline* p = SDL_CreateGPUGraphicsPipeline(gpu.device(), &ci);
    if (!p) std::fprintf(stderr, "painter pipeline: %s\n", SDL_GetError());
    SDL_ReleaseGPUShader(gpu.device(), v);
    SDL_ReleaseGPUShader(gpu.device(), f);
    return p;
}

}  // namespace

bool Painter::init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples) {
    gpu_ = &gpu;
    pipeColor_ = makePipeline(gpu, "painter.vert", "painter.frag", sizeof(Vert),
                              {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_UBYTE4_NORM, 8}},
                              colorFormat, samples);
    pipeTex_ = makePipeline(gpu, "painter_tex.vert", "painter_tex.frag", sizeof(TexVert),
                            {{0, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 0}, {1, 0, SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, 8}},
                            colorFormat, samples);
    SDL_GPUSamplerCreateInfo sc{};
    sc.min_filter = SDL_GPU_FILTER_LINEAR;
    sc.mag_filter = SDL_GPU_FILTER_LINEAR;
    sc.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST;
    sc.address_mode_u = sc.address_mode_v = sc.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    sampler_ = SDL_CreateGPUSampler(gpu.device(), &sc);
    return pipeColor_ && pipeTex_ && sampler_;
}

void Painter::shutdown() {
    SDL_GPUDevice* d = gpu_ ? gpu_->device() : nullptr;
    if (!d) return;
    if (pipeColor_) SDL_ReleaseGPUGraphicsPipeline(d, pipeColor_);
    if (pipeTex_) SDL_ReleaseGPUGraphicsPipeline(d, pipeTex_);
    if (sampler_) SDL_ReleaseGPUSampler(d, sampler_);
    if (vbColor_) SDL_ReleaseGPUBuffer(d, vbColor_);
    if (vbTex_) SDL_ReleaseGPUBuffer(d, vbTex_);
}

void Painter::begin(V2 camera, double mpp, double viewW, double viewH) {
    cam_ = camera;
    mpp_ = mpp;
    scale_[0] = (float)(2.0 / (viewW * mpp));
    scale_[1] = (float)(2.0 / (viewH * mpp));
    verts_.clear();
    texVerts_.clear();
    items_.clear();
    batchStart_ = 0;
}

void Painter::tri(V2 a, V2 b, V2 c, uint32_t col) {
    verts_.push_back({(float)a.x, (float)a.y, col});
    verts_.push_back({(float)b.x, (float)b.y, col});
    verts_.push_back({(float)c.x, (float)c.y, col});
}

void Painter::polyline(const V2* p, size_t n, float widthPt, uint32_t color) {
    if (n < 2) return;
    // Camera-relative, dropping points closer than ~1 screen point.
    tmp_.clear();
    const double minStep2 = (mpp_ * 0.8) * (mpp_ * 0.8);
    for (size_t i = 0; i < n; ++i) {
        V2 q = p[i] - cam_;
        if (tmp_.empty() || dist2(q, tmp_.back()) >= minStep2 || i == n - 1) {
            if (!tmp_.empty() && i == n - 1 && dist2(q, tmp_.back()) < 1e-12) continue;
            tmp_.push_back(q);
        }
    }
    const size_t m = tmp_.size();
    if (m < 2) return;

    const double hw = 0.5 * widthPt * mpp_;
    left_.resize(m);
    right_.resize(m);
    for (size_t i = 0; i < m; ++i) {
        V2 off;
        if (i == 0) {
            off = perp(normalize(tmp_[1] - tmp_[0])) * hw;
        } else if (i == m - 1) {
            off = perp(normalize(tmp_[i] - tmp_[i - 1])) * hw;
        } else {
            V2 n0 = perp(normalize(tmp_[i] - tmp_[i - 1]));
            V2 n1 = perp(normalize(tmp_[i + 1] - tmp_[i]));
            V2 mt = normalize(n0 + n1);
            double denom = std::max(dot(mt, n0), 0.35);  // miter limit
            off = mt * (hw / denom);
        }
        left_[i] = tmp_[i] + off;
        right_[i] = tmp_[i] - off;
    }
    for (size_t i = 0; i + 1 < m; ++i) {
        tri(left_[i], right_[i], right_[i + 1], color);
        tri(left_[i], right_[i + 1], left_[i + 1], color);
    }
}

void Painter::segment(V2 a, V2 b, float widthPt, uint32_t color) {
    V2 p[2] = {a, b};
    polyline(p, 2, widthPt, color);
}

void Painter::dashed(V2 a, V2 b, float widthPt, float dashPt, uint32_t color) {
    double len = dist(a, b), dash = dashPt * mpp_;
    if (len <= 0) return;
    for (double s = 0; s < len; s += 2 * dash)
        segment(lerp(a, b, s / len), lerp(a, b, std::min(s + dash, len) / len), widthPt, color);
}

void Painter::circle(V2 c, float radiusPt, uint32_t color, int segments) {
    V2 o = c - cam_;
    double r = radiusPt * mpp_;
    for (int i = 0; i < segments; ++i) {
        double a0 = 2 * M_PI * i / segments, a1 = 2 * M_PI * (i + 1) / segments;
        tri(o, o + V2{std::cos(a0), std::sin(a0)} * r, o + V2{std::cos(a1), std::sin(a1)} * r, color);
    }
}

void Painter::ribbon(const V2* a, const V2* b, size_t n, uint32_t color) {
    for (size_t i = 0; i + 1 < n; ++i) {
        V2 a0 = a[i] - cam_, a1 = a[i + 1] - cam_, b0 = b[i] - cam_, b1 = b[i + 1] - cam_;
        tri(a0, b0, b1, color);
        tri(a0, b1, a1, color);
    }
}

void Painter::dashedPolyline(const V2* p, size_t n, float widthPt, double dash, double gap, double phase, uint32_t color) {
    const double period = dash + gap;
    double pos = std::fmod(phase, period);
    if (pos < 0) pos += period;
    for (size_t i = 0; i + 1 < n; ++i) {
        const double len = dist(p[i], p[i + 1]);
        double t = 0;
        while (t < len) {
            const bool on = pos < dash;
            const double step = std::min(len - t, on ? dash - pos : period - pos);
            if (on && step > 1e-6) segment(lerp(p[i], p[i + 1], t / len), lerp(p[i], p[i + 1], (t + step) / len), widthPt, color);
            t += step;
            pos += step;
            if (pos >= period - 1e-9) pos = 0;
        }
    }
}

void Painter::image(SDL_GPUTexture* tex, const Box& world) {
    flush();  // keep draw order
    V2 lo = world.lo - cam_, hi = world.hi - cam_;
    const TexVert v[] = {
        {(float)lo.x, (float)lo.y, 0, 0}, {(float)hi.x, (float)lo.y, 1, 0}, {(float)hi.x, (float)hi.y, 1, 1},
        {(float)lo.x, (float)lo.y, 0, 0}, {(float)hi.x, (float)hi.y, 1, 1}, {(float)lo.x, (float)hi.y, 0, 1},
    };
    items_.push_back({tex, (uint32_t)texVerts_.size(), 6});
    texVerts_.insert(texVerts_.end(), std::begin(v), std::end(v));
}

void Painter::flush() {
    if (verts_.size() > batchStart_) items_.push_back({nullptr, (uint32_t)batchStart_, (uint32_t)(verts_.size() - batchStart_)});
    batchStart_ = verts_.size();
}

void Painter::upload() {
    flush();
    auto ensure = [&](SDL_GPUBuffer*& b, uint32_t& cap, uint32_t need) {
        if (need <= cap) return;
        gpu_->releaseBuffer(b);
        cap = std::max(need, cap * 2);
        b = gpu_->buffer(SDL_GPU_BUFFERUSAGE_VERTEX, cap);
    };
    ensure(vbColor_, capColor_, (uint32_t)(verts_.size() * sizeof(Vert)));
    ensure(vbTex_, capTex_, (uint32_t)(texVerts_.size() * sizeof(TexVert)));
    gpu_->uploadBuffer(vbColor_, verts_.data(), (uint32_t)(verts_.size() * sizeof(Vert)));
    gpu_->uploadBuffer(vbTex_, texVerts_.data(), (uint32_t)(texVerts_.size() * sizeof(TexVert)));
}

void Painter::draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass) {
    const float u[4] = {scale_[0], scale_[1], 0, 0};
    SDL_PushGPUVertexUniformData(cmd, 0, u, sizeof(u));
    SDL_GPUGraphicsPipeline* bound = nullptr;
    for (const Item& it : items_) {
        SDL_GPUGraphicsPipeline* want = it.tex ? pipeTex_ : pipeColor_;
        if (want != bound) {
            SDL_BindGPUGraphicsPipeline(pass, want);
            SDL_GPUBufferBinding vb{it.tex ? vbTex_ : vbColor_, 0};
            SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
            bound = want;
        }
        if (it.tex) {
            SDL_GPUTextureSamplerBinding tb{it.tex, sampler_};
            SDL_BindGPUFragmentSamplers(pass, 0, &tb, 1);
        }
        SDL_DrawGPUPrimitives(pass, it.count, 1, it.first, 0);
    }
}

}  // namespace rg
