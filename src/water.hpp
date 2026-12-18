#pragma once
// The water's look (shaders/water.frag): its settings, its wave texture and
// the uniforms it takes. Waves: a tiling texture of slopes made once (a sum
// of sine waves, each a whole number of times across the tile, so it tiles
// and its slopes are exact), three layers of it drifting with the wind on
// still water, carried downhill along the surface's slope on rivers.
// Reflections: traced through the opaque pass's colour and distances (the
// screen), the sky's cube where they leave it. Seen through: the opaque
// pass's colour behind (the bed, shifted by the waves), fading with the
// depth of water the light crosses into the water's own colour.
#include <SDL3/SDL_gpu.h>

#include <string>

namespace rg {

class Gpu;

struct WaterParams {
    bool reflections = true;  // through the screen (off: the sky's cube only)
    float waveSize = 1.0f;    // the waves' scale
    float waveStrength = 0.42f;
    float waveSpeed = 1.33f;
    float flowSpeed = 1.88f;  // rivers: how fast the ripples run downhill
    float clarity = 1.5f;     // m: the distance `shallow` is the colour at (more: clearer, every colour alike)
    float reflectivity = 0.48f;  // the reflection's share against Fresnel's (1: physical; less: more of the water and the bed show)
    float refraction = 1.58f;  // how far the waves shift the bed
    float foam = 1.52f;       // at the shore and on fast water
    float glint = 0.08f;      // the sun on it
    float shallow[3] = {0.918f, 0.941f, 0.929f};  // the colour white light has after `clarity` m of water (each colour on its own)
    float deep[3] = {0.435f, 0.373f, 0.333f};        // a tint on the light the water scatters back (its colour itself comes from `shallow`)
    float murk = 0.005f;      // how much the water scatters (per m): its own colour in deep water, how bright; more: cloudier
};

class Water {
public:
    WaterParams p;

    bool init(Gpu& gpu);
    void shutdown();
    SDL_GPUTextureSamplerBinding waves() const { return {waves_, sampler_}; }
    // The fragment shader's own block (slot 2): the view's matrix (for the
    // reflections' trace), settings, the camera's position (mod 4096 m), time.
    struct U { float viewProj[16], wave[4], shallow[4], deep[4], more[4], cam[4], extra[4]; };
    void fill(U& u, const float viewProj[16], const float camMod[2], double time, bool cubeReady) const;

    void ui();
    bool set(const std::string& spec);

private:
    Gpu* gpu_ = nullptr;
    SDL_GPUTexture* waves_ = nullptr;
    SDL_GPUSampler* sampler_ = nullptr;
};

}  // namespace rg
