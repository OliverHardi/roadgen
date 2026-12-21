#pragma once
// The car's headlights: two low-beam lamps, carried by the driven car (at
// its model's front lights, aimed the way it points), else by the camera
// (below and either side of the eye, aimed along its heading, level). Every lit shader adds their light
// (shaders/headlights.glsl): a low beam's pattern (a sharp top edge just
// under level, raised on the kerb side, falling off to the sides and
// toward the bonnet), as the inverse square of the distance, out to a range.
//
// Shadows: each lamp has its own map (a perspective view along its beam),
// drawn only while the sun's shadow maps aren't (the sun down, or its
// shadows off), into the sun's own texture (one pass into its first layer,
// the lamps' maps one over the other, `resolution` x half that each): the two
// never exist at once, and the lamps take no memory of their own. The sun's
// maps are drawn again in full when it's back (Shadows::invalidate).
#include <SDL3/SDL_gpu.h>

#include <string>

namespace rg {

struct HeadlightParams {
    bool on = true;
    float intensity = 45.0f;  // linear light on a surface facing a lamp 1 m straight ahead
    float range = 400.0f;     // m: fading out over the last third
    float spread = 22.0f;     // deg: the beam's half-width (its falloff to the sides)
    float cutoff = 1.0f;      // deg: the low beam's top edge, below level ...
    float kerbRise = 1.5f;    // deg: ... raised on the kerb side (right)
    float color[3] = {1.0f, 0.94f, 0.84f};
    float spacing = 1.4f;     // m between the lamps
    float below = 0.6f;       // m below the eye
    float ahead = 0.0f;       // m ahead of it
    bool shadows = false;     // (only while the sun's aren't drawn; off for now)
    float softness = 0.8f;    // the filter's width (texels)
    int resolution = 512;     // each lamp's map: texels across (and half that up)
    float bias = 1.0f;        // the receivers' offset along their normal (texels)
};

class Headlights {
public:
    static constexpr int kLamps = 2;
    static constexpr int kOthers = 6;  // the nearest traffic's lamps that light the scene (the rest only glow)
    static constexpr int kRes = 2048;  // (the sun's maps' size: the most a lamp's can be across)
    HeadlightParams p;

    // The receivers' share of the lit block (after Shadows::U): the maps' matrices,
    // the lamps (camera-relative), the beam's axes, colour and shape.
    struct U {
        float m[kLamps][16];
        float pos[kLamps][4];
        float fwd[4];    // w: range
        float right[4];  // w: on
        float col[4];    // linear, times the intensity; w: shadowed
        float beam[4];   // tan spread, tan cutoff, tan kerb rise, normal offset (m per m away)
        float map[4];    // a lamp's map in the texture (its size, uv: lamp i's from i times its height up), the filter's width (uv)
        float othPos[kOthers][4];  // the other cars' lamps (one each, its front's middle; camera-relative), w: how much (0: none)
        float othDir[kOthers][4];  // ... the way they point (unit)
    };

    // This frame's lamps, from the camera's heading (yaw: 0 east). sunMaps: the
    // sun's shadow maps in use this frame (then no lamp shadows); sunZ: the
    // sun's height (unit vector's z): the lamps fade in as it sets (gone by
    // ~5 degrees up: they're set to read at night, against the sun's light
    // they'd be floodlights).
    // on: how much they're on whatever the sun (the driven car in a tunnel: 0..1).
    void update(double yaw, bool sunMaps, double sunZ, double on = 0.0);
    bool night() const { return p.on && nightFade_ > 0.0f; }  // (the sun's set: the traffic's lights on)
    // The car carrying them (from the next update on, until let go): its two
    // lamps (left, right; camera-relative), the way it points (unit).
    void carry(const double lamps[kLamps][3], const double fwd[3]);
    void letGo() { carried_ = false; }
    // This frame's other cars' lamps (n up to kOthers; camera-relative: pos w how much, dir unit).
    void others(const float pos[][4], const float dir[][4], int n);
    bool lit() const { return lit_; }
    bool shadowed() const { return shadowed_; }
    const float* viewProj(int k) const { return m_[k]; }
    // A box (camera-relative) in either lamp's view.
    bool overlaps(double x0, double y0, double z0, double x1, double y1, double z1) const;
    // The one render pass for both maps, into the sun's map texture's first layer (depth only, cleared);
    // then viewport(k) before drawing lamp k's.
    SDL_GPURenderPass* begin(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* maps) const;
    void viewport(SDL_GPURenderPass* pass, int k) const;
    void fill(U& u) const;

    void ui();
    bool set(const std::string& spec);

private:
    bool lit_ = false, shadowed_ = false;
    bool carried_ = false;
    double carPos_[kLamps][3] = {}, carFwd_[3] = {1, 0, 0};
    float othPos_[kOthers][4] = {}, othDir_[kOthers][4] = {};
    float fade_ = 1.0f;  // the sun's fade (or on in a tunnel)
    float nightFade_ = 1.0f;  // ... the sun's alone
    int w_ = 1024, h_ = 512;  // each map (texels)
    float m_[kLamps][16] = {};
    double pos_[kLamps][3] = {}, f_[3] = {}, r_[3] = {}, u_[3] = {};
    double x0_ = -1, x1_ = 1, y0_ = -0.4, y1_ = 0.1, far_ = 90;  // the maps' view: tangents across, up; how far
};

}  // namespace rg
