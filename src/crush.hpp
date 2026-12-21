#pragma once
// Crushed grass: a top-down texture round the camera (128 m, 12.5 cm texels)
// of where things have pressed the ground: how hard (r: over 1 stays
// flat a while, then it springs back), the way it was pushed (gb: unit).
// Each frame the last frame's (shifted by whole texels as the camera moves,
// what leaves it gone) is faded, and this frame's footprints (convex
// polygons on the ground: wheels, a car's body where it lies on the ground)
// are drawn into it. The grass (scatter.comp) reads it: tufts lie down along
// the push, standing back up as it fades.
#include <cstdint>
#include <vector>

#include "gpu.hpp"

namespace rg {

class Crush {
public:
    static constexpr int kRes = 1024;
    static constexpr double kTexel = 0.125;                  // m
    static constexpr double kExtent = kRes * kTexel;         // 128 m
    float hold = 10.0f, recover = 20.0f;  // s: flat for, then standing back up over

    bool init(Gpu& gpu);
    void shutdown();

    // A footprint: a convex polygon (world xy, in order), the way it
    // pushes (unit), how much of the way to fully crushed it goes this frame (0..1).
    // under: a car's body over the grass (not on it): pressed only part
    // way (to `under`, where it's not pressed harder already), no push of its own.
    struct Print { std::vector<double> xy; float dx, dy, a; bool under = false; };
    float under = 0.8f;  // how hard a body over it presses (smoothed in the grass: 0.9 of the way down, its top ~0.2 m up)
    // Per frame, main thread, before Gpu::flushUploads: centred on (cx, cy).
    void plan(double cx, double cy, double dt, const std::vector<Print>& prints);
    // After the uploads, before the grass's compute pass.
    void render(SDL_GPUCommandBuffer* cmd);

    // This frame's texture, and for the shader: its corner - (camX, camY) (m), 1 / its extent, on.
    SDL_GPUTexture* texture() const { return ready_ ? tex_[cur_] : nullptr; }
    SDL_GPUSampler* sampler() const { return sampler_; }
    void params(double camX, double camY, float out[4]) const;

private:
    Gpu* gpu_ = nullptr;
    SDL_GPUTexture* tex_[2] = {};
    SDL_GPUGraphicsPipeline *fade_ = nullptr, *stamp_ = nullptr, *under_ = nullptr;
    SDL_GPUSampler* sampler_ = nullptr;
    SDL_GPUBuffer* vb_ = nullptr;
    uint32_t vbCap_ = 0, verts_ = 0, underVerts_ = 0;  // (the bodies' first)
    int cur_ = 0;
    int64_t ox_ = 0, oy_ = 0;        // the texture's corner (texels, world)
    int shift_[2] = {0, 0};          // this frame's shift from the last's (texels)
    float dt_ = 0;
    bool ready_ = false, have_ = false, planned_ = false;
};

}  // namespace rg
