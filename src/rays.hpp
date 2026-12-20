#pragma once
// Light shafts (god rays, crepuscular rays): sunlight scattered toward the
// eye by a thin haze, as much as the sun reaches it, so the air in the
// shadow of a tree, a hill or a bridge stays dark between bright shafts.
//
// At half the resolution: each pixel marches its view ray to what it sees
// (the opaque pass's distances; out to the shadows' reach), a few steps
// started at a different place every frame, a shadow map lookup each; the
// light scattered there by the haze's phase function (mostly forward, so
// the shafts show most toward the sun) at the sunlight's colour, dimmed by
// the haze on the way. Then blended with the frames before (the last
// result reprojected to where this frame sees it, dropped where something
// moved in front: its stored distance no longer matches), so a few steps
// a frame add up to many. Added to the scene (linear, before the exposure
// and tone mapping), upsampled by depth (no halo round a tree against the
// sky).
#include <SDL3/SDL_gpu.h>

#include <cstdint>
#include <string>

namespace rg {

class Gpu;

struct RaysParams {
    bool on = true;
    float strength = 7.0f;
    float haze = 1.0f;        // the haze's density, per km
    float clouds = 1.0f;      // how much the clouds' shadows darken the haze past the shadow map (crepuscular rays; 0: none)
    float forward = 0.8f;     // how much it scatters forward (0: every way alike, toward 1: only toward the sun)
    int steps = 6;            // a frame, near and again past the shadows' reach (the frames before fill in)
    float history = 0.5f;     // how much of the frames before stays in each
};

class Rays {
public:
    RaysParams p;

    bool init(Gpu& gpu, SDL_GPUTextureFormat sceneFormat);
    void shutdown();
    // Into hdr (the scene, w x h: added), from dist (its distances). The
    // camera's basis as the sky has it (forward, right / fx, up / fy), its
    // camera-relative view matrix, its position; the sun; the sunlight's
    // linear colour; the shadows' block (Shadows::U) and map.
    struct Frame {
        const double *f, *r, *u;
        const float* viewProj;
        double camX, camY, camZ;
        const float* sun;
        float sunLin[3];
        const void* shadowU;
        uint32_t shadowUSize;
        SDL_GPUTextureSamplerBinding shadowMap, cloudShadow;  // (cloudShadow: Sky::cloudShadow; its parameters in the block's cloud)
        float reach;  // m: how far the shadows go
    };
    void render(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* hdr, SDL_GPUTexture* dist, uint32_t w, uint32_t h, const Frame& f);

    void ui();
    bool set(const std::string& spec);

private:
    struct U { float f[4], r[4], u[4], sun[4], col[4], prevViewProj[16], delta[4], params[4], more[4]; };  // more: the clouds' darkening
    Gpu* gpu_ = nullptr;
    SDL_GPUGraphicsPipeline *marchPipe_ = nullptr, *addPipe_ = nullptr;
    SDL_GPUTexture* hist_[2] = {};  // RGBA16F, half size: the light (rgb), how far the march went (a)
    SDL_GPUTexture* shade_[2] = {}; // R16F, half size: the share of the haze past the shadow map in the clouds' shadow
    uint32_t w_ = 0, h_ = 0;
    int cur_ = 0;
    uint32_t frame_ = 0;
    bool primed_ = false;
    float prevViewProj_[16] = {};
    double prevCam_[3] = {};
    SDL_GPUSampler *linear_ = nullptr, *nearest_ = nullptr;
};

}  // namespace rg
