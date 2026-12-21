#pragma once
// The sky: the sun's place from the time of day, a single-scattering
// atmosphere (Rayleigh, Mie haze, ozone) into a small table of the sky's
// radiance (64 x 64: azimuth from the sun, elevation), redone only when the
// sun or the camera's height moves; and from the same atmosphere the light
// the scene is lit with (the sun's colour through the air, the sky's
// ambient) and its fog colours (toward the sun, away from it), all as
// multipliers that are 1 at the reference sun (50 degrees up), so a midday
// scene looks as it did with the fixed sun. Drawn as one full-screen
// triangle where nothing else is (the depth still clear), with clouds: a
// slab a few km up marched in a few steps through a tiling noise texture
// (flat bases, rounded tops, lit toward the sun, hazed with distance), 3D
// enough from the ground without a volume.
#include <SDL3/SDL_gpu.h>

#include <functional>

#include <cstdint>
#include <string>
#include <vector>

#include "gpu.hpp"

namespace rg {

// The Earth's curvature the shaders and the culling use: 1 / 2R times
// SkyParams::curvature (set each frame by Sky::update).
inline double gCurveK = 1.0 / (2.0 * 6360000.0);

struct SkyParams {
    float hour = 14.0f;        // local solar time (h)
    float day = 172.0f;        // day of the year (the sun's height)
    float latitude = 40.0f;    // degrees
    float timeSpeed = 0.0f;    // hours of the day a real minute (0: stopped)
    float exposure = 1.0f;     // the sky's brightness
    float haze = 1.0f;         // Mie (the glow round the sun, the horizon's whiteness)
    bool clouds = true;
    float coverage = 0.42f;    // share of the sky
    float cloudBase = 2600.0f; // m above the sea ...
    float cloudTop = 3700.0f;  // ... to
    float cloudSize = 1.0f;    // their scale
    float cloudDensity = 1.0f;
    float cloudWind = 10.0f;   // m/s (the grass's wind direction)
    float cloudShadows = 0.6f;   // how dark the cumulus' shadows are on the ground and in the air (0: none)
    bool cirrusOn = true;      // high clouds: one flat sheet (cheap), for detail in the sky
    float cirrus = 0.85f;      // how much
    float cirrusHeight = 9000.0f;  // m above the sea
    float cirrusSize = 1.0f;
    float curvature = 1.0f;    // the Earth's curvature: 1 real, 0 flat, more to exaggerate it
    bool operator==(const SkyParams&) const = default;
};

// For every lit shader (fragment uniform slot 1): the sun's light and the
// sky's ambient (multipliers, 1 at the reference sun), and the fog colour
// toward the sun (rgb) with how tightly it gathers round it (w).
struct SkyLight { float sunCol[4], ambCol[4], fogSun[4]; };

class Sky {
public:
    SkyParams p;

    bool init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples);
    void shutdown();
    // Per frame, before drawing: the time moves on (dt: real seconds); the
    // sun, the light and, if they moved, the table.
    void update(double dt, double camZ, double windDirRad);
    const float* sun() const { return sun_; }       // toward the sun (unit)
    // Toward what lights the scene (unit): the sun, and once it's set the moon
    // (opposite it, well up; light().sunCol then the moon's: dim and cool, no shadows: the sun's maps are off).
    const float* lightDir() const { return lightDir_; }
    // The sun's disc as drawn (linear, the scene's units: sky.frag): its lens flare (post.cpp).
    void sunDisc(float rgb[3]) const;
    const float* fog() const { return fogAway_; }   // the fog colour away from the sun
    const SkyLight& light() const { return light_; }
    // Before the main pass: the clouds into their texture (half the view's
    // resolution). f, r, u: the camera's forward, right / fx and up / fy.
    // (profMark: main.cpp's --profile, between its passes; cmd a new one after)
    std::function<void(SDL_GPUCommandBuffer*&, const char*)> profMark;
    // TAA (view3d.cpp, before prepare): this frame's sub-pixel offset (NDC),
    // which the clouds' rays take, as the scene's do.
    float jitter[2] = {0, 0};
    void prepare(SDL_GPUCommandBuffer*& cmd, const double f[3], const double r[3], const double u[3], double camX, double camY, double camZ,
                 double viewPixelsW, double viewPixelsH);
    // In the main pass, where nothing is drawn yet.
    // After the scene and the water: the clouds over everything, at their own depth.
    void drawClouds(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const double f[3], const double r[3], const double u[3], double camX,
                    double camY, double camZ, double viewPixelsH, double nearPlane);
    void draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const double f[3], const double r[3], const double u[3],
              double camX, double camY, double camZ, double viewPixelsH);
    // The sky's cube (the sky and clouds round the camera, a face redrawn a
    // frame), for the water's reflections where the screen has nothing; null
    // until every face is drawn.
    SDL_GPUTextureSamplerBinding cube() const { return {cube_, cubeSampler_}; }
    // The cumulus' shadow: a map of the sunlight let through, laid on the
    // clouds' base round a point near the camera (on a 4 km grid: the map
    // stays put while the camera moves; redrawn an eighth a frame, all of it
    // when that point moves on or the sky's settings change), and its
    // parameters for the lit shaders (the base over the camera (m), strength
    // (0: none), the camera from the map's middle in its sizes: Shadows::U's cloud).
    SDL_GPUTextureSamplerBinding cloudShadow() const { return {cloudShadow_, cubeSampler_}; }
    void cloudShadowParams(float out[4], double camX, double camY, double camZ) const;
    bool cubeReady() const { return cubeReady_ && cube_; }
    void ui();
    bool set(const std::string& spec);  // "hour=18.5,coverage=0.6"

private:
    void fill(void* skyU, const double f[3], const double r[3], const double u[3], double camX, double camY, double camZ, double viewPixelsH) const;
    void transmittanceTable();
    void skyTable(std::vector<float>& out, const double sunDir[3], double camH) const;  // radiance, 64 x 64 x rgb
    void transmittance(double r, double mu, double out[3]) const;

    Gpu* gpu_ = nullptr;
    SDL_GPUGraphicsPipeline *pipe_ = nullptr, *cloudPipe_ = nullptr, *overPipe_ = nullptr, *cubePipe_ = nullptr;
    static constexpr uint32_t kCube = 128;
    SDL_GPUTexture* cube_ = nullptr;
    SDL_GPUTexture* cloudShadow_ = nullptr;  // R16F, kCloudShadowRes²
    SDL_GPUGraphicsPipeline* cloudShadowPipe_ = nullptr;
    bool cloudShadowOn_ = false;
    bool cloudShadowValid_ = false;     // (all of it drawn for this anchor and these settings)
    double cloudAnchor_[2] = {};
    int cloudBand_ = 0;
    SkyParams cloudShadowP_{};
    SDL_GPUSampler* cubeSampler_ = nullptr;
    int cubeFace_ = 0;
    bool cubeReady_ = false;
    SDL_GPUTexture *cloudTex_ = nullptr, *cloudDist_ = nullptr;
    uint32_t cloudW_ = 0, cloudH_ = 0;
    bool cloudsReady_ = false;
    SDL_GPUTexture *lut_ = nullptr, *noise_ = nullptr, *detail_ = nullptr;
    SDL_GPUSampler *lutSampler_ = nullptr, *noiseSampler_ = nullptr;
    std::vector<float> trans_;  // transmittance to the top: height x cos zenith x rgb
    std::vector<float> table_;  // the sky's radiance (as uploaded)
    float lightDir_[3] = {0.45f, 0.35f, 0.82f};
    float sun_[3] = {0.45f, 0.35f, 0.82f}, fogAway_[3] = {0.40f, 0.56f, 0.75f};  // (linear)
    SkyLight light_{};
    double sunRad_[3] = {0, 0, 0}, ambRad_[3] = {0, 0, 0};  // for the clouds: the sun's and the sky's radiance
    double refTrans_[3] = {1, 1, 1}, refIrr_[3] = {1, 1, 1};
    double wb_[3] = {1, 1, 1};  // white balance (the table and the sun's radiance)
    double lastSun_[3] = {0, 0, 0}, lastH_ = -1e9;
    float lastHaze_ = -1;
    double wind_[2] = {0, 0}, cirrusWind_[2] = {0, 0};  // the clouds' drift (m)
    bool ready_ = false;
};

}  // namespace rg
