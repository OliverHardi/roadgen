#pragma once
// Ambient occlusion from the screen (SSAO): how much of the sky's light
// reaches each point, from what the opaque pass drew around it.
//
// At half the resolution, from the opaque pass's distances: each pixel's
// point and normal (from its neighbours' points), a few points in the
// hemisphere over it (`radius` m), each projected and checked against what
// the screen has there (in front of it: blocked; much nearer: not counted, a
// tree far in front of a field doesn't darken it), turned a different way
// each pixel and frame, and blended with the frames before (the last result
// reprojected to where this frame sees it, dropped where its distance no
// longer matches: something moved in front, or it came into view; TAA alone
// keeps little of the past on swaying grass and leaves). Then the opaque colour copied into
// the scene's target with it (in place of the plain copy: one full-size pass,
// not two), darkening only the share of each pixel the sky's light makes (the
// opaque pass writes it beside the distance, times how much AO that surface
// takes: the leaves half; none for the sky and clouds), upsampled by depth.
// Faded out by `distance`. (The copy the water reads, for the bed and its
// reflections, is left without it.) Only without MSAA (TAA, the default):
// with it, the opaque pass draws straight into the scene's target.
#include <SDL3/SDL_gpu.h>

#include <cstdint>
#include <string>

namespace rg {

class Gpu;

struct SsaoParams {
    bool on = true;
    float radius = 1.25f;    // m: how far round a point it looks
    float strength = 0.8f;   // how dark full occlusion goes (1: no sky light)
    float distance = 100.0f; // m: faded out by here
    int samples = 8;         // a pixel a frame (the frames before fill in)
    float history = 0.85f;   // how much of the frames before stays in each
    float historyTaa = 0.5f; // ... at most, with TAA on (it blends them too)
};

class Ssao {
public:
    SsaoParams p;

    bool init(Gpu& gpu, SDL_GPUTextureFormat sceneFormat);
    void shutdown();
    // color (the opaque colour, w x h) into target, darkened; from dist (its distances and sky
    // shares). False: nothing drawn (off), the copy is the caller's.
    // The camera as the sky has it (forward, right / fx, up / fy), its view matrix (with the
    // sub-pixel offset), the offset (in NDC), and whether TAA blends the frames.
    struct Frame {
        const double *f, *r, *u;
        const float* viewProj;
        double camX, camY, camZ;
        float jitter[2];
        bool taa;
    };
    bool render(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* color, SDL_GPUTexture* target, SDL_GPUTexture* dist, uint32_t w, uint32_t h,
                const Frame& f);

    void ui();
    bool set(const std::string& spec);

private:
    struct U { float viewProj[16], f[4], r[4], u[4], params[4], more[4], prevViewProj[16], delta[4]; };
    Gpu* gpu_ = nullptr;
    SDL_GPUGraphicsPipeline *aoPipe_ = nullptr, *applyPipe_ = nullptr;
    SDL_GPUTexture* ao_[2] = {};  // RG16F, half size: AO, the distance it was found at (this frame's, the last)
    uint32_t w_ = 0, h_ = 0;
    int cur_ = 0;
    bool primed_ = false;
    float prevViewProj_[16] = {};
    double prevCam_[3] = {};
    uint32_t frame_ = 0;
    SDL_GPUSampler *nearest_ = nullptr, *linear_ = nullptr;
};

}  // namespace rg
