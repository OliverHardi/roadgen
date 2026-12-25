#pragma once
// After the 3D scene (drawn in linear light, HDR): the eye's exposure and
// the tone mapping to the display.
//
// Exposure, as an eye adapts: the scene's brightness metered each frame
// (the log-average of its luminance, weighted toward the middle of the
// view: a 128² texture of log luminance, averaged down its mips), the
// exposure that would bring it to mid-grey, only part of the way (the eye
// never fully lifts a dim scene or flattens a bright one), and eased toward
// it: quickly into brightness (the pupil closing, ~0.5 s), slowly into the
// dark (~3 s). The exposure itself never leaves the GPU (a 1x1 texture, two
// in turn).
//
// Bloom: the scene halved down a chain of 7 textures (13 taps a texel; the
// first step Karis-averaged, so the sun's disc doesn't sparkle), then back
// up (a tent each step, added to the level above), mixed into the scene
// before the exposure: bright things glow, as light scatters in the eye.
//
// Lens flare: ghosts (what's brighter than a threshold once exposed,
// mirrored through the middle of the view at several scales, tinted,
// fringed; from a 32nd of the scene, soft) and a halo ring, at an eighth
// of the resolution; and the sun's
// glare and starburst drawn round its disc, as much as the disc shows
// (metered with the exposure: the scene's brightness over the disc against
// the disc's own, so trees, hills and clouds hide it).
//
// Tone mapping: AgX (Troy Sobotka's; the polynomial fit of its base
// curve), its looks (none, punchy, golden) and a saturation; then dithered
// into the 8-bit target.
#include <SDL3/SDL_gpu.h>

#include <cstdint>
#include <string>

namespace rg {

class Gpu;

struct PostParams {
    bool autoExposure = true;
    float compensation = 0.0f;  // EV, over the auto exposure (or alone, without it)
    float adaptation = 0.75f;   // how much of the way to mid-grey the eye goes (0: fixed, 1: all)
    float minEV = -3.0f, maxEV = 3.0f;  // how far it goes
    float brighten = 0.5f;      // s: into a bright scene (the eye's quick adaptation)
    float darken = 3.0f;        // s: into a dark one (slower)
    bool agx = true;            // off: just clipped (to compare)
    int look = 0;               // AgX look: 0 none, 1 punchy, 2 golden
    float saturation = 1.0f;
    bool effects = true;        // bloom and lens flare (off: their passes skipped)
    float bloom = 0.04f;        // how much of the glow is mixed in
    float flare = 1.0f;         // ghosts and the halo
    float flareThreshold = 10.0f;  // exposed: what's brighter makes them (the sun, its glint; not the clouds)
    float glare = 1.0f;         // the sun's glare and starburst
    float panini = 0.5f;        // driving: the Panini projection's d (0: off; 1: a full cylinder seen from its edge)
    float driveFov = 60.0f;     // driving: the view's height (deg; straight ahead as big as a plain view this tall)
};

class Post {
public:
    PostParams p;
    bool noFlare = false;  // this frame: no lens flare (the cockpit's view: the windscreen's frame would wash in it)

    bool init(Gpu& gpu, SDL_GPUTextureFormat targetFormat, SDL_GPUSampleCount targetSamples);
    void shutdown();
    // The sun this frame: the camera-relative view matrix, toward the sun,
    // its disc's radiance (Sky::sunDisc), the target's size.
    void setSun(const float viewProj[16], const float sunDir[3], const float disc[3], uint32_t w, uint32_t h);
    // Meters the scene (hdr) and eases the exposure (snap: straight to it,
    // for shots and the first frame), then the bloom and the flare, as
    // passes of their own.
    void expose(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* hdr, bool snap);
    // Draws the scene exposed and tone-mapped into the pass (the target's).
    void tonemap(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, SDL_GPUTexture* hdr);

    // The Panini projection this frame (d 0: off), for a view of fovY
    // (rad) at the aspect: the fov to render with (wider), solved so that
    // straight ahead looks as big as fovY would show it, the crop
    // filling the screen.
    double setPanini(double d, double fovY, double aspect);

    void ui();
    bool set(const std::string& spec);

private:
    struct U { float a[4], b[4], c[4], d[4], e[4], f[4], g[4]; };
    float pan_[4] = {};  // Panini: d, the crop's scale, tan half fov across, up
    float shownAcross_ = 0;  // what's seen across (deg), for the ui
    void fill(U& u, bool snap) const;

    Gpu* gpu_ = nullptr;
    SDL_GPUGraphicsPipeline *meterPipe_ = nullptr, *adaptPipe_ = nullptr, *tonePipe_ = nullptr;
    SDL_GPUGraphicsPipeline *downFirstPipe_ = nullptr, *downPipe_ = nullptr, *upPipe_ = nullptr, *flarePipe_ = nullptr;
    static constexpr int kBloomLevels = 7;
    SDL_GPUTexture* bloom_[kBloomLevels] = {};  // RGBA16F, half the target's size and down by halves
    uint32_t bloomW_[kBloomLevels] = {}, bloomH_[kBloomLevels] = {};
    SDL_GPUTexture* flare_ = nullptr;           // RGBA16F, bloom_[2]'s size: the ghosts and halo (exposed)
    uint32_t w_ = 0, h_ = 0;
    float sun_[4] = {}, sunCol_[4] = {};  // the sun on screen (uv, disc radius in px, in front), its disc's radiance (rgb, luminance)
    void ensureBloom(uint32_t w, uint32_t h);
    void pass(SDL_GPUCommandBuffer* cmd, SDL_GPUGraphicsPipeline* pipe, SDL_GPUTexture* dst, bool load, SDL_GPUTexture* src, const U* u);
    SDL_GPUTexture* lum_ = nullptr;         // RG16F 128², mipped: weighted log2 luminance, weight
    SDL_GPUTexture* exposure_[2] = {};      // RGBA32F 1x1: the exposure (EV), its target, the metered mean, how much of the sun shows
    SDL_GPUSampler *linear_ = nullptr, *nearest_ = nullptr;
    int cur_ = 0;
    bool primed_ = false;
    uint64_t lastNs_ = 0;
    float dt_ = 0.0f;
};

}  // namespace rg
