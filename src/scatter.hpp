#pragma once
// Scatter: small meshes strewn over the ground, made on the GPU every frame.
// Each Scatter is one type (grass tufts, wildflowers, ...): its parameters
// (ScatterParams, its kind's defaults), its mesh at three levels of detail
// (assets/foliage/<mesh>.obj, <mesh>_low.obj, <mesh>_lower.obj; their materials
// name the parts coloured apart: "petal", "centre", anything else the
// type's own colour), its instance lists and draws. The compute shader, the
// draw pipeline and the grass mask are the same for all (the first type
// owns the mask; the others read it).
//
// Where it may grow is decided once per finest-level (64 m) terrain tile, on
// the workers with the tile's heights: a 0.5 m mask (grassMask), zero on
// water and bare rock, thinning on steep ground, toward the tree line and in
// the woods, and cleared off the pavement and its gravel verges (from the
// earthworks stamps). It goes into a texture array beside the heights, in
// the tile's own layer.
//
// Each frame the drawn level-0 nodes near the camera are cut into 16 m
// chunks (culled against the view; candidates per chunk by the most density
// it keeps), one compute pass places, thins and culls the tufts into three
// lists by distance, and three indexed indirect instanced draws (the full,
// low and lower mesh) draw them. Nothing per tuft on the CPU, nothing kept between
// frames but the masks.
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "earthworks.hpp"
#include "gpu.hpp"

namespace rg {

constexpr int kGrassRes = 128;  // mask texels per level-0 tile side (0.5 m)

// The mask for a level-0 tile from its samples (res x res, `border` of them
// round the node, `spc` apart; node origin ox, oy): kGrassRes^2, two bytes
// each: the grass (as above), and how clear of the roads (the same clearing
// on its own, 1 clear: the terrain shader's gravel by the verges).
// stamps: those that may reach the tile.
std::vector<uint8_t> grassMask(const std::vector<float>& h, const std::vector<float>& water, const std::vector<float>& forest, int res,
                               int border, double spc, double ox, double oy, const std::vector<std::shared_ptr<const Stamp>>& stamps);

// Everything that tunes a scatter type (its section in the 3D panel, or its
// command line option: --grass, --flowers).
struct ScatterParams {
    bool on = true;
    float density = 16.0f;  // tufts per m2 at full density
    float fullTo = 21.0f;   // full density out to (m) ...
    float goneBy = 181.0f;   // ... thinning out to none by (m)
    float grow = 2.8f;      // most a thinned-out tuft grows by (keeps the cover)
    float lodDist = 4.0f;   // the full mesh out to (m), then the low one ...
    float lowDist = 13.0f;  // ... out to (m), then the lower one
    float height = 0.82f;   // m
    float heightVar = 0.12f; // +- fraction
    float width = 1.99f;    // footprint scale
    float sizeNoise = 0.61f;      // tuft size varied by noise: how much (0..1) ...
    float sizeNoiseScale = 3.1f;  // ... over patches this big (m)
    float patchiness = 0.22f;  // 0: even; 1: thin, short patches between lush meadows
    float clumpScale = 12.0f;  // clumps (drifts) this big (m) ...
    float clumpCover = 1.0f;   // ... covering this much of the ground (1: everywhere, no clumps)
    float wind = 0.8f;        // strength
    float windSpeed = 1.39f;
    float groundWind = 0.46f;     // the ground texture's normal bent by the same gusts: how much ...
    float groundWindTo = 1000.0f;  // ... out to (m)
    float windDirDeg = 30.0f;  // blowing toward (0: east, 90: north)
    // Colour: the base colour, pulled toward the terrain palette's colour
    // there and toward the ground texture's mean colour; dry patches toward
    // the dry colour; varied per tuft; then saturation and brightness; a
    // gradient from the root's colour to the tip's (multipliers).
    float baseColor[3] = {0.667f, 0.706f, 0.516f};
    float terrainMatch = 0.0f;   // toward the terrain palette's colour (0..1)
    float textureMatch = 0.0f;   // toward the grass ground texture's mean colour (0..1)
    float dryColor[3] = {0.60f, 0.56f, 0.33f};
    float dry = 0.57f;           // dry patches: how dry (0..1)
    float edgeDecay = 0.75f;     // toward the grass's edge: decayed, toward the dry and the bare ground's colour (0..1)
    float variation = 0.28f;     // brightness variation per tuft
    float hueVariation = 0.25f;   // hue variation per tuft (yellower / bluer)
    float saturation = 0.9f;
    float brightness = 0.88f;
    float rootColor[3] = {0.983f, 1.0f, 0.431f};  // colour multiplier at the root ...
    float tipColor[3] = {1.0f, 1.0f, 1.0f};                  // ... and at the tip
    float colorMul[3] = {0.434f, 0.475f, 0.317f};      // overall colour multiplier (last), tufts and ground texture alike
    float skyNormals = 0.7f;       // normals toward the sky (a soft surface) vs the mesh's own
    float rootShade = 0.34f;     // darker toward the root (shade, on top of the root colour)
    float translucency = 1.04f;   // light through the blades against the sun
    // Parts coloured apart (meshes with "petal" / "centre" materials):
    // a petal colour per plant from the first petalColors of the palette
    // (a clump tends to one: colourClumping), varied in brightness.
    float petalColor[4][3] = {{0.92f, 0.50f, 0.60f}, {0.95f, 0.93f, 0.88f}, {0.96f, 0.76f, 0.80f}, {0.78f, 0.28f, 0.40f}};
    float petalColors = 4.0f;     // how many of the palette are used (1..4)
    float colorClumping = 0.6f;   // how much a clump keeps to one colour (0..1)
    float petalVariation = 0.2f;  // brightness variation per plant
    float centreColor[3] = {0.88f, 0.70f, 0.22f};

    bool operator==(const ScatterParams&) const = default;
};

// A scatter type: its name (the panel's section), mesh files, command line
// option, list capacities (full, low, lower mesh), whether it has petals
// (their controls), its defaults.
struct ScatterKind {
    std::string name, mesh, option;
    uint32_t caps[3];
    bool petals;
    ScatterParams defaults;
};
ScatterKind grassKind();
ScatterKind flowerKind();

class Scatter {
public:
    ScatterParams p;

    // masksFrom: the type that owns the grass mask (null: this one owns it).
    bool init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples, uint32_t layers, const ScatterKind& kind,
              const Scatter* masksFrom = nullptr);
    void shutdown();
    // A level-0 tile's mask into its layer.
    void uploadMask(uint32_t layer, const std::vector<uint8_t>& mask);
    // The masks (RG8, a layer per terrain tile: level 0 only), for the terrain shader.
    SDL_GPUTexture* masks() const { return masks_; }
    // The tuning sliders (inside an ImGui window).
    void ui();
    // Sets parameters from "name=value,..." (its option; names as
    // ScatterParams' fields; booleans 0 / 1). False on an unknown name.
    bool set(const std::string& list);

    // Per frame, main thread, before Gpu::flushUploads: the chunks to fill
    // from the level-0 nodes drawn (camera-relative origin, layer, heights' range).
    struct Node { double ox, oy; int layer; float zmin, zmax; };
    void plan(const std::vector<Node>& nodes, V2 cam, double camZ, const double planes[5][4], const float detail[4]);
    // The crushed grass (crush.hpp) for this frame's compute pass (null: none), its params.
    void setCrush(SDL_GPUTexture* tex, SDL_GPUSampler* sampler, const float params[4]);
    // After the uploads, before the render pass: the compute pass.
    void generate(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* heights, SDL_GPUSampler* nearest, double time);
    // In the scene's render pass.
    void setShadowMap(SDL_GPUTextureSamplerBinding map, SDL_GPUTextureSamplerBinding clouds) { shadowMap_[0] = map, shadowMap_[1] = clouds; }  // (the lit shader's only sampler)
    void draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16], const float sun[3], const float fog[3],
              float fogDensity, bool wire);

    // The ground texture's mean colour (for textureMatch).
    void setGroundMean(const float rgb[3]) { for (int k = 0; k < 3; ++k) groundMean_[k] = rgb[k]; }
    // The parameters as a --grass string.
    std::string describe() const;

    int chunks() const { return (int)chunks_.size(); }
    uint64_t candidates() const { return candidates_; }
    // The last frame's tufts drawn (near, far lists), read back from the GPU
    // (waits for it: for measuring only).
    bool readCounts(uint32_t out[3]);
    // Triangles in the full and the low mesh.
    uint32_t meshTriangles(int lod) const { return mesh_[lod].indices / 3; }

private:
    SDL_GPUTextureSamplerBinding shadowMap_[2]{};  // (and the clouds' shadow)
    struct Chunk { float a[4], b[4]; int32_t c[4]; };
    struct CompU { float planes[5][4], cam[4], detail[4], keep[4], shape[4], look[4], lod[4]; uint32_t cap[4]; float wind[4], color[4], base[4], dryCol[4], texMean[4], mul[4], clump[4], crush[4]; };
    struct Mesh { uint32_t firstIndex = 0, indices = 0; int32_t baseVertex = 0; };
    bool loadMeshes();
    SDL_GPUGraphicsPipeline* pipeline(bool wire);

    Gpu* gpu_ = nullptr;
    SDL_GPUTextureFormat colorFormat_{};
    SDL_GPUSampleCount samples_{};
    ScatterKind kind_;
    SDL_GPUTexture* masks_ = nullptr;
    bool ownMasks_ = false;
    SDL_GPUTexture *crush_ = nullptr, *noCrush_ = nullptr;  // (noCrush_: 1 x 1, bound when there's none)
    SDL_GPUSampler* crushSampler_ = nullptr;
    SDL_GPUComputePipeline* gen_ = nullptr;
    SDL_GPUGraphicsPipeline* pipes_[2] = {};  // [wire]
    SDL_GPUBuffer *insts_ = nullptr, *args_ = nullptr, *chunkBuf_ = nullptr, *vb_ = nullptr, *ib_ = nullptr;
    Mesh mesh_[3];                   // full, low, lower
    float meshHeight_ = 0.0f, meshRadius_ = 0.0f;
    float groundMean_[3] = {0.45f, 0.45f, 0.30f};
    std::vector<Chunk> chunks_;
    uint32_t maxGroups_ = 0;
    uint64_t candidates_ = 0;
    CompU cu_{};
    bool planned_ = false, ready_ = false;
};

}  // namespace rg
