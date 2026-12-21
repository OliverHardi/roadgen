#pragma once
// Temporal anti-aliasing: the 3D scene's projection moved by a different
// sub-pixel offset every frame (Halton 2, 3 over 8 frames), and each frame
// blended with the ones before (last result reprojected to where this
// frame sees it: the camera's motion, the opaque pass's distances), so an
// edge or a thin thing (wires, grass, leaf cards cut out of their
// textures) is sampled at 8 places over 8 frames instead of 4 at once.
//
// The frames before are kept in check by this frame's: clipped to the
// colours round this pixel (their mean and spread, in YCoCg), so what moved
// on its own (the water's waves, leaves in the wind) or was uncovered
// doesn't leave a trail. The history is read with a Catmull-Rom filter (it
// stays sharp over many frames), blended weighted by brightness (a bright
// sparkle can't smear), with the motion taken from the nearest of the cross
// round the pixel (edges carry their own motion).
//
// It also upscales: the scene drawn at `scale` of the window's size (fewer
// pixels to shade), each window pixel taking this frame's nearest sample
// as much as it lands near its middle, the frames before filling in.
//
// After the light shafts, before the exposure: the result (the window's
// size) is what the post passes read. With it on, MSAA is best off (--aa
// taa: one sample).
#include <SDL3/SDL_gpu.h>

#include <cstdint>
#include <string>

namespace rg {

class Gpu;

struct TaaParams {
    bool on = true;
    float history = 0.9f;   // how much of the frames before stays in each
    float clip = 1.25f;     // the history's leeway round this frame's colours (spreads)
    float scale = 0.67f;    // the scene's size, of the window's (each way)
};

class Taa {
public:
    TaaParams p;

    bool init(Gpu& gpu);
    void shutdown();
    // This frame's sub-pixel offset of the projection (NDC; none when off), for a w x h view.
    void jitter(uint32_t w, uint32_t h, float out[2]);
    // The camera (as the sky has it: forward, right / fx, up / fy), its
    // unjittered camera-relative view matrix, its position; this frame's
    // offset (from jitter()).
    struct Frame {
        const double *f, *r, *u;
        const float* viewProj;
        double camX, camY, camZ;
        float jitter[2];
    };
    // scene and dist are w x h (the render size); the result ow x oh.
    // Returns the texture to read from now on (scene itself when off).
    // motion: things that moved on their own (motion.frag; null: none).
    SDL_GPUTexture* resolve(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* scene, SDL_GPUTexture* dist, uint32_t w, uint32_t h, uint32_t ow,
                            uint32_t oh, const Frame& f, SDL_GPUTexture* motion = nullptr);

    void ui();
    bool set(const std::string& spec);

private:
    bool prepare(SDL_GPUTexture* scene, SDL_GPUTexture* dist, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, const Frame& f);
    SDL_GPUTexture* target() const { return hist_[1 - cur_]; }
    SDL_GPUTextureSamplerBinding history() const { return {hist_[cur_], linear_}; }
    void finish();
    struct U { float f[4], r[4], u[4], prevViewProj[16], delta[4], params[4], size[4]; };
    U u_{};
    double cam_[3] = {};
    float viewProj_[16] = {};
    Gpu* gpu_ = nullptr;
    SDL_GPUGraphicsPipeline* pipe_ = nullptr;
    SDL_GPUTexture* hist_[2] = {};
    SDL_GPUTexture* dist_[2] = {};  // (what each history saw: its distances; dist_[cur_] with hist_[cur_])
    uint32_t w_ = 0, h_ = 0, frame_ = 0;
    int cur_ = 0;
    bool primed_ = false;
    float prevViewProj_[16] = {};
    double prevCam_[3] = {};
    SDL_GPUSampler *linear_ = nullptr, *nearest_ = nullptr;
};

}  // namespace rg
