#pragma once
// The sun's shadows: cascaded shadow maps near the camera (three depth
// maps seen from the sun, each a slice of the view further out, in one
// texture array). Each cascade is a sphere round its slice of the view
// (the same size however the camera turns) and moves in whole texels of
// the world, so shadow edges don't crawl as the camera drives or turns.
// The far two are drawn on alternate frames (stagger): between, each keeps
// its map and its place in the world (its matrix follows the camera), and
// is drawn at once when it would have moved by more than a little of its
// size (a turn, a jump) or the sun has moved.
// Everything is camera-relative (and bent by the Earth's curvature) as the
// main pass has it. The receivers (terrain, roads, signs, trees, grass)
// read it through the lit shaders' SkyU block (slot 1) and their last
// sampler (binding 7).
#include <SDL3/SDL_gpu.h>

#include <string>

namespace rg {

class Gpu;

struct ShadowParams {
    bool on = true;
    float distance = 1000.0f;  // m: shadows out to (faded over the last fifth)
    float split = 0.85f;      // how the cascades divide it: 0 even, 1 logarithmic
    float softness = 1.0f;    // the filter's width (texels)
    float bias = 1.0f;        // the receivers' offset along their normal (texels)
    float strength = 1.0f;    // how much of the sun a shadow takes away
    bool stagger = true;      // the far two cascades on alternate frames
};

class Shadows {
public:
    static constexpr int kCascades = 3;
    static constexpr int kRes = 2048;

    ShadowParams p;

    bool init(Gpu& gpu);
    void shutdown();
    // The cascades for this view: the camera's forward, right, up (unit), its
    // vertical field of view and aspect, toward the sun (unit), and the
    // camera's world position (for the texel snapping).
    void update(const double f[3], const double r[3], const double u[3], double fovY, double aspect, const float sun[3],
                double camX, double camY, double camZ);
    bool active() const { return active_; }
    // The maps were drawn over by something else (headlights.hpp): all drawn again when next active.
    void invalidate() { valid_ = false; }
    SDL_GPUTexture* texture() const { return tex_; }
    // Whether cascade k is drawn this frame (else its map from before is kept).
    bool due(int k) const { return due_[k]; }
    // One render pass per cascade into its layer (depth only, cleared).
    SDL_GPURenderPass* begin(SDL_GPUCommandBuffer* cmd, int k) const;
    const float* viewProj(int k) const { return m_[k]; }
    // A box (camera-relative) overlapping cascade k's square seen from the sun.
    bool overlaps(int k, double x0, double y0, double z0, double x1, double y1, double z1) const;
    // The receivers' share of the uniform block (after SkyLight): the matrices, texel sizes, settings.
    struct U { float m[kCascades][16]; float texel[4]; float on[4]; float cloud[4] = {}; float jit[4] = {}; };  // (cloud: Sky::cloudShadowParams; jit: TAA on, the frame)
    void fill(U& u) const;
    SDL_GPUTextureSamplerBinding binding() const { return {tex_, sampler_}; }
    // How far a caster's shadow reaches (m, along `sweep`, away from the sun),
    // for the culling: something just out of view still casts into it.
    const double* sweep() const { return sweep_; }
    double reach() const { return reach_; }

    void ui();
    bool set(const std::string& spec);

    // A depth-only pipeline into the shadow maps (no colour, one sample, a
    // slope-scaled bias, casters past the near plane clamped onto it).
    static void depthOnly(SDL_GPUGraphicsPipelineCreateInfo& ci);

private:
    Gpu* gpu_ = nullptr;
    SDL_GPUTexture* tex_ = nullptr;
    SDL_GPUSampler* sampler_ = nullptr;
    bool active_ = false;
    float m_[kCascades][16] = {};
    double ctr_[kCascades][3] = {}, rad_[kCascades] = {}, texel_[kCascades] = {};
    double lx_[3] = {}, ly_[3] = {}, lz_[3] = {};
    double sweep_[3] = {}, reach_ = 0;
    // The stagger: each cascade's centre in the world (m) and size when last drawn, the sun then.
    double world_[kCascades][3] = {}, drawnRad_[kCascades] = {};
    double lastSun_[3] = {};
    bool due_[kCascades] = {}, valid_ = false;
    uint32_t frame_ = 0;
};

}  // namespace rg
