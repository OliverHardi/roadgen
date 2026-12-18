#pragma once
// Wind lines: small, faint brush strokes in the air that show the wind.
//
// Each is a short curve laid along the wind somewhere in front of the
// camera (6 to 30 m out, about eye height), fixed where it formed; a stroke
// sweeps along it and is gone in about a second and a half: it draws in from
// one end, slides, and lets go of the other. A gentle wave across it, now and
// then a small loop. Only a dozen or so at a time, more in a stronger wind;
// moving, a new one's direction leans toward the air's motion past the
// camera (fixed for its life: nothing follows the camera). Built in the vertex shader from one
// small instance buffer; see-through, no depth writes, after the water.
#include <random>
#include <string>
#include <vector>

#include "gpu.hpp"

namespace rg {

struct WindLineParams {
    bool on = true;
    int count = 10;         // at a time, at wind strength 0.8 (more in a stronger wind)
    float length = 12.0f;   // each curve (m)
    float stroke = 0.45f;   // the share of it the stroke covers at once
    float life = 1.6f;      // s (each its own, +- 30 %)
    float width = 0.08f;    // m (at least about a pixel: thinner, fainter)
    float opacity = 0.3f;
    float nearDist = 15.0f; // in front of the camera, from (m) ...
    float farDist = 55.0f;  // ... to (far out: they shift little on screen as the camera moves)
    float curl = 0.2f;      // share with a loop
    float motion = 0.35f;   // a new line's direction leans toward the air's motion past the camera by up to this (at `motionFull`)
    float motionFull = 20.0f;  // m/s
    float acrossView = 0.6f;   // and turned across the view by this (into the wind or with it, a line along it is seen end on: a dot)
};

class WindLines {
public:
    WindLineParams p;

    bool init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples);
    void shutdown();
    // Each frame: the camera, its forward, the wind (toward, xy; strength), dt (s).
    void update(double camX, double camY, double camZ, const double fwd[3], const float windDir[2], float windStrength, double dt);
    // Into the see-through pass: the view (camera-relative), the scene's light
    // (sun, sky; lit shaders' scale), radians a pixel covers.
    void draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16], const float sunCol[3], const float ambCol[3],
              float pixelAngle);

    void ui();
    bool set(const std::string& spec);

private:
    struct Line {
        double x, y, z;    // the curve's start (world, m)
        float dir[3];      // along it (unit: the wind's, tilted a little)
        float age, life;   // s
        float seed, curl;  // 0..1, loop (0 / 1)
    };
    struct Inst { float start[4], along[4], more[4]; };  // camera-relative start, age share; along (m), seed; width, alpha, loop, stroke
    void spawn(Line& l, bool fresh);

    Gpu* gpu_ = nullptr;
    SDL_GPUGraphicsPipeline* pipe_ = nullptr;
    SDL_GPUBuffer* buf_ = nullptr;
    static constexpr int kMax = 64;
    std::vector<Line> lines_;
    std::vector<Inst> inst_;
    std::mt19937 rng_{7};
    double cam_[3] = {}, prevCam_[3] = {}, fwd_[3] = {1, 0, 0};
    bool havePrev_ = false;
    double vel_[2] = {};  // the camera's, level (m/s, smoothed)
    float wind_[2] = {1, 0};
    double time_ = 0;
    int drawn_ = 0;
};

}  // namespace rg
