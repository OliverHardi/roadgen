#include "windlines.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

#include "imgui.h"

namespace rg {

namespace {
constexpr int kSegments = 24;  // a ribbon's (its vertices: kSegments * 6)
struct U { float viewProj[16], sun[4], amb[4], misc[4]; };  // misc: time (s), radians a pixel, segments, farthest (m)
}  // namespace

bool WindLines::init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples) {
    gpu_ = &gpu;
    SDL_GPUShader* v = gpu.shader("windlines.vert");
    SDL_GPUShader* f = gpu.shader("windlines.frag");
    if (v && f) {
        SDL_GPUColorTargetDescription ct{};
        ct.format = colorFormat;
        ct.blend_state.enable_blend = true;  // (see-through: over what's there; no depth writes)
        ct.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
        ct.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        ct.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
        ct.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        ct.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        ct.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        SDL_GPUGraphicsPipelineCreateInfo ci{};
        ci.vertex_shader = v;
        ci.fragment_shader = f;
        ci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        ci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        ci.multisample_state.sample_count = samples;
        ci.depth_stencil_state.enable_depth_test = true;
        ci.depth_stencil_state.enable_depth_write = false;
        ci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;  // reversed-Z
        ci.target_info.color_target_descriptions = &ct;
        ci.target_info.num_color_targets = 1;
        ci.target_info.has_depth_stencil_target = true;
        ci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
        pipe_ = SDL_CreateGPUGraphicsPipeline(gpu.device(), &ci);
        if (!pipe_) std::fprintf(stderr, "wind lines pipeline: %s\n", SDL_GetError());
    }
    if (v) SDL_ReleaseGPUShader(gpu.device(), v);
    if (f) SDL_ReleaseGPUShader(gpu.device(), f);
    buf_ = gpu.buffer(SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ, kMax * sizeof(Inst));
    lines_.reserve(kMax), inst_.reserve(kMax);
    return pipe_ && buf_;
}

void WindLines::shutdown() {
    if (!gpu_) return;
    if (pipe_) SDL_ReleaseGPUGraphicsPipeline(gpu_->device(), pipe_);
    if (buf_) gpu_->releaseBuffer(buf_);
    pipe_ = nullptr, buf_ = nullptr;
}

// A new curve: in front of the camera (within its view's width), about eye
// height, along the wind (tilted a little); a fresh set (the first frame)
// anywhere in their lives, so they don't all start together.
void WindLines::spawn(Line& l, bool fresh) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    const double fa = std::atan2(fwd_[1], fwd_[0]), a = fa + 0.9 * (2.0 * u(rng_) - 1.0);
    const double r = p.nearDist + (p.farDist - p.nearDist) * std::sqrt(u(rng_));
    const double tilt = 0.15 * (2.0 * u(rng_) - 1.0);
    // Along the wind, leaning toward the air's motion past a moving camera (against its velocity).
    const double sp = std::sqrt(vel_[0] * vel_[0] + vel_[1] * vel_[1]);
    const double lean = sp > 0.5 ? p.motion * std::min(1.0, sp / std::max(1.0f, p.motionFull)) : 0.0;
    double dx = wind_[0], dy = wind_[1];
    if (lean > 0) dx += -vel_[0] / sp * lean / (1.0 - std::min(lean, 0.95)), dy += -vel_[1] / sp * lean / (1.0 - std::min(lean, 0.95));
    {  // (turned across the view: less of it along the camera's forward)
        const double fl = std::sqrt(fwd_[0] * fwd_[0] + fwd_[1] * fwd_[1]);
        if (fl > 1e-6) {
            const double fx = fwd_[0] / fl, fy = fwd_[1] / fl, c = (dx * fx + dy * fy) / std::max(1e-6, std::sqrt(dx * dx + dy * dy));
            const double k = p.acrossView * std::sqrt(dx * dx + dy * dy);
            dx -= k * c * fx, dy -= k * c * fy;
        }
    }
    const double dh = std::max(1e-6, std::sqrt(dx * dx + dy * dy));
    l.dir[0] = (float)(dx / dh), l.dir[1] = (float)(dy / dh), l.dir[2] = (float)tilt;
    const float dl = std::sqrt(l.dir[0] * l.dir[0] + l.dir[1] * l.dir[1] + l.dir[2] * l.dir[2]);
    for (float& d : l.dir) d /= dl;
    // (centred on the spot: the curve starts half its length upwind)
    l.x = cam_[0] + r * std::cos(a) - 0.5 * p.length * l.dir[0];
    l.y = cam_[1] + r * std::sin(a) - 0.5 * p.length * l.dir[1];
    l.z = cam_[2] - 1.0 + 4.0 * u(rng_);
    l.life = p.life * (0.7f + 0.6f * u(rng_));
    l.age = fresh ? l.life * u(rng_) : 0.0f;
    l.seed = u(rng_), l.curl = u(rng_) < p.curl ? 1.0f : 0.0f;
}

void WindLines::update(double camX, double camY, double camZ, const double fwd[3], const float windDir[2], float windStrength, double dt) {
    cam_[0] = camX, cam_[1] = camY, cam_[2] = camZ;
    for (int k = 0; k < 3; ++k) fwd_[k] = fwd[k];
    wind_[0] = windDir[0], wind_[1] = windDir[1];
    time_ += dt;
    if (havePrev_ && dt > 1e-4) {  // (the camera's velocity, smoothed; a jump is a teleport, not motion)
        double v[2] = {(cam_[0] - prevCam_[0]) / dt, (cam_[1] - prevCam_[1]) / dt};
        if (v[0] * v[0] + v[1] * v[1] > 300.0 * 300.0) v[0] = v[1] = 0;
        const double a = 1.0 - std::exp(-dt / 0.3);
        for (int k = 0; k < 2; ++k) vel_[k] += (v[k] - vel_[k]) * a;
    }
    for (int k = 0; k < 3; ++k) prevCam_[k] = cam_[k];
    havePrev_ = true;
    const int want = std::clamp((int)std::lround(p.count * std::clamp(windStrength / 0.8f, 0.0f, 2.0f)), 0, kMax);
    if (!p.on || want == 0) {
        lines_.clear();
        drawn_ = 0;
        return;
    }
    const bool first = lines_.empty();
    for (size_t i = 0; i < lines_.size();) {  // (done: gone; one too far behind a moving camera: gone early)
        Line& l = lines_[i];
        l.age += (float)dt;
        const double dx = l.x - cam_[0], dy = l.y - cam_[1];
        if (l.age >= l.life || dx * dx + dy * dy > 4.0 * p.farDist * p.farDist || (int)lines_.size() > want) {
            lines_[i] = lines_.back(), lines_.pop_back();
            continue;
        }
        ++i;
    }
    while ((int)lines_.size() < want) {
        Line l;
        spawn(l, first);
        lines_.push_back(l);
    }
    inst_.clear();
    for (const Line& l : lines_) {
        Inst in;
        in.start[0] = (float)(l.x - cam_[0]), in.start[1] = (float)(l.y - cam_[1]), in.start[2] = (float)(l.z - cam_[2]);
        in.start[3] = l.age / l.life;
        for (int k = 0; k < 3; ++k) in.along[k] = l.dir[k] * p.length;
        in.along[3] = l.seed;
        in.more[0] = p.width, in.more[1] = p.opacity, in.more[2] = l.curl, in.more[3] = p.stroke;
        inst_.push_back(in);
    }
    drawn_ = (int)inst_.size();
    if (drawn_ > 0) gpu_->uploadBuffer(buf_, inst_.data(), (uint32_t)(drawn_ * sizeof(Inst)));
}

void WindLines::draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16], const float sunCol[3], const float ambCol[3],
                     float pixelAngle) {
    if (!p.on || !pipe_ || drawn_ <= 0) return;
    U u{};
    std::memcpy(u.viewProj, viewProj, sizeof u.viewProj);
    for (int k = 0; k < 3; ++k) u.sun[k] = sunCol[k], u.amb[k] = ambCol[k];
    u.misc[0] = (float)std::fmod(time_, 3600.0), u.misc[1] = pixelAngle, u.misc[2] = (float)kSegments, u.misc[3] = p.farDist;
    SDL_BindGPUGraphicsPipeline(pass, pipe_);
    SDL_BindGPUVertexStorageBuffers(pass, 0, &buf_, 1);
    SDL_PushGPUVertexUniformData(cmd, 0, &u, sizeof u);
    SDL_DrawGPUPrimitives(pass, kSegments * 6, (uint32_t)drawn_, 0, 0);
}

void WindLines::ui() {
    if (!ImGui::CollapsingHeader("Wind lines")) return;
    ImGui::PushID("windlines");
    ImGui::Checkbox("on", &p.on);
    ImGui::SliderInt("at a time", &p.count, 0, kMax);
    ImGui::SliderFloat("length (m)", &p.length, 1.0f, 15.0f, "%.1f");
    ImGui::SliderFloat("stroke (share)", &p.stroke, 0.1f, 1.0f, "%.2f");
    ImGui::SliderFloat("life (s)", &p.life, 0.3f, 5.0f, "%.2f");
    ImGui::SliderFloat("width (m)", &p.width, 0.005f, 0.1f, "%.3f");
    ImGui::SliderFloat("opacity", &p.opacity, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("from (m)", &p.nearDist, 1.0f, 30.0f, "%.0f");
    ImGui::SliderFloat("to (m)", &p.farDist, 5.0f, 100.0f, "%.0f");
    ImGui::SliderFloat("loops", &p.curl, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("lean with motion", &p.motion, 0.0f, 0.9f, "%.2f");
    ImGui::SliderFloat("full lean at (m/s)", &p.motionFull, 1.0f, 60.0f, "%.0f");
    ImGui::SliderFloat("across the view", &p.acrossView, 0.0f, 0.95f, "%.2f");
    ImGui::Text("%d lines, camera %.1f m/s", drawn_, std::sqrt(vel_[0] * vel_[0] + vel_[1] * vel_[1]));
    ImGui::PopID();
}

bool WindLines::set(const std::string& spec) {
    struct F { const char* n; float* f; bool* b; int* i; };
    const F fs[] = {{"on", nullptr, &p.on, nullptr},         {"count", nullptr, nullptr, &p.count},   {"length", &p.length, nullptr, nullptr},
                    {"stroke", &p.stroke, nullptr, nullptr}, {"life", &p.life, nullptr, nullptr},     {"width", &p.width, nullptr, nullptr},
                    {"opacity", &p.opacity, nullptr, nullptr}, {"near", &p.nearDist, nullptr, nullptr}, {"far", &p.farDist, nullptr, nullptr},
                    {"curl", &p.curl, nullptr, nullptr},     {"motion", &p.motion, nullptr, nullptr}, {"motionFull", &p.motionFull, nullptr, nullptr},
                    {"acrossView", &p.acrossView, nullptr, nullptr}};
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
        if (!found) std::fprintf(stderr, "--wind-lines: no setting '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

}  // namespace rg
