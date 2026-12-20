#pragma once
// Trees: the woods' trees, from models made in Blender.
//
// Assets: every .obj under assets/trees/<type>/ is a variant of that type,
// with its slice images beside it (an "imgs" folder, or "<name>_imgs" /
// "imgs_<name>" when a folder holds several): albedo_<dir>.png and
// normal_<dir>.png for the eight directions a slice faces (pos_x,
// pos_x_pos_y, pos_y, neg_x_pos_y, neg_x, neg_x_neg_y, neg_y, pos_x_neg_y;
// Blender's axes, z up), each an orthographic picture of the whole tree from
// that side, normals in object space. The model's materials: one with a
// texture (map_Kd, its alpha the cut-out) is the leaves; the rest are bark.
// How the pictures frame the tree (the bake camera's scale and centre) is
// worked out from the model: the pictures' opaque extent against the
// model's, every picture alike; a slices.txt beside them ("ortho S centre
// CU ZC": metres the picture's height covers, where the trunk's axis is
// across it (0..1), the height at its centre) overrides that.
//
// Near: the model. Further: the slices as crossing planes through the
// trunk, each side showing its own picture: four planes (eight pictures),
// then two (the four along the axes); far out, one billboard facing the
// camera with the picture nearest the view (cross-faded to the next). Each
// plane fades out as it turns edge on (by the horizontal angle: seen from
// above they stay).
//
// Placement: on a fixed 128 m grid of cells, made on the workers (the
// ground as drawn: earthworks and grading sites, the woods cleared off the
// roads), one tree per jittered grid point where the woods' cover keeps it,
// species in stands (noise), variants, turn and size at random. The cells
// near the camera are kept on the GPU, each in its own slot of one buffer;
// every frame a compute pass picks each tree's level of detail and culls
// it against the view, into indirect draws.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "earthworks.hpp"
#include "gpu.hpp"
#include "math.hpp"

namespace rg {

constexpr double kTreeCell = 128.0;  // placement cell side (m)
constexpr int kTreesPerCell = 512;   // the most trees a cell holds (its slot)
constexpr int kMaxTreeVariants = 8;

struct Terrain;
// How much a grid of ground samples (res x res, spc apart from (x0, y0)) is
// woods trees stand in (0..1): the woods (cleared: the stamps' clearing
// applied) below the tree line, not steep, off the water's edge, and clear of
// every bridge (its deck over the crowns) and every road on the ground (its
// half width plus `clear`, plus half a sample so a coarse grid still opens
// a gap along it), with the clearings (woodsClearing) opened in it. The
// trees' placement and the terrain's canopy both use it. openOut, if given:
// how much the ground would take a tree out in the open (the same without
// the woods and the clearings; junction pads cleared too).
std::vector<float> woodsCover(const std::vector<float>& h, const std::vector<float>& cleared, const std::vector<float>& water, int res,
                              double x0, double y0, double spc, const std::vector<std::shared_ptr<const Stamp>>& stamps, double clear,
                              uint64_t seed, std::vector<float>* openOut = nullptr);
// The woods' clearings: 1 = woods, 0 = a clearing (big ones ~250 m apart,
// small glades ~70 m; about an eighth of the woods in all, edges eased).
double woodsClearing(double x, double y, uint64_t seed);
// The woods where the ground is sampled (the terrain's countryside, cs),
// with groves out in the open: real woods (so their far trees go to the
// canopy like any other), noise ~90 m, about 1.5 % of the open land.
double woodsField(double x, double y, double cs, uint64_t seed);
// Whether a tree out in the open can stand at (x, y) where no grid of the
// ground was sampled (a cell without woods): the terrain there (not steep,
// below the tree line, off the water), clear of the roads and pads and off
// the earthworks; z: the ground's height.
bool openGround(const Terrain& T, const std::vector<std::shared_ptr<const Stamp>>& stamps,
                const std::vector<std::shared_ptr<const Site>>& sites, double x, double y, float& z);

// The same at a finer resolution for a terrain tile (side S from (ox, oy)):
// kCoverRes^2 texels, the woods evaluated at each (Terrain::shape's
// countryside), the heights, water and slope bilinear from the tile's
// samples (res x res, `border` round the tile, spc apart), roads and bridges
// cleared at the texels' own resolution, junction pads too. For the
// canopy's colour, sampled per pixel (the tile's mesh is far coarser).
constexpr int kCoverRes = 128;
struct Terrain;
std::vector<uint8_t> woodsCoverFine(const Terrain& T, const std::vector<float>& h, const std::vector<float>& water, int res, int border,
                                    double spc, double ox, double oy, double S, const std::vector<std::shared_ptr<const Stamp>>& stamps);

// A placed tree, relative to its cell's corner; packed: variant (8 bits),
// turn (8), size (8, 0..255 = 0..2x), tint (8, 0..255 = -1..1).
struct TreeInst { float x, y, z; uint32_t packed; };

struct TreeParams {
    bool on = true;
    // Placement (a change re-places every cell).
    float spacing = 10.5f;     // grid of candidate spots (m) ...
    float density = 0.75f;    // ... the share of them taken in full woods
    float minCover = 0.2f;    // no trees where the woods' cover is below this
    float clearance = 5.0f;   // the cover must hold this far round the trunk too (m): crowns off the roads
    float size = 0.77f;       // scale of the models
    float sizeVar = 0.6f;     // +- fraction: mostly by noise (~400 m: better and worse ground), some per tree
    float standScale = 250.0f;  // species in stands this big (m)
    float clumping = 0.47f;    // the woods in clumps (~35 m) and thinner patches between (0: even)
    float edgeWidth = 0.5f;   // how far into the woods (in cover) they thin out at the edge, raggedly; edge trees younger (smaller)
    float fringe = 0.12f;     // scattered trees just past the woods' edge (share of spots)
    float singles = 0.0f;     // lone trees out in the open (share of spots; groves are woods: woodsField)
    // Levels of detail.
    float meshDist = 229.0f;   // the model out to (m) ...
    float opaqueFrom = 141.0f;  // ... its leaf cards drawn solid (no cut-out: cheaper) from here (m; past meshDist: never)
    float slice8Dist = 612.0f; // ... four planes out to ...
    float slice4Dist = 1500.0f; // ... two planes out to ...
    float maxDist = 3000.0f;   // ... a billboard (facing the camera) out to ...
    float lodJitter = 0.26f;   // each tree switches at its own distance (+- fraction): no line where they change
    float thinFrom = 2204.0f;   // far trees thin out from (m) ...
    float farKeep = 0.36f;     // ... to this share by the two planes' end (bigger trees kept first; the rest sink into the canopy)
    // The canopy: past the trees, the woods drawn by the terrain, raised
    // into a shell over the ground (from where the trees thin, full by 85 %
    // of the trees' reach) and coloured with crowns.
    bool canopy = true;
    float canopyHeight = 13.0f;     // m
    float canopyBrightness = 0.62f;  // against the slices' mean colour (its texture lit from above: brighter than the slices)
    float crownSize = 8.0f;         // m
    float crownContrast = 1.0f;
    // Look.
    float leafColor[3] = {1.0f, 1.0f, 1.0f};   // leaves' colour multiplier (model and slices)
    float barkColor[3] = {1.0f, 1.0f, 1.0f};   // the bark's (times the colour read off the slices' trunk)
    float sliceBrightness = 1.08f;  // slices against the model
    float variation = 0.27f;       // brightness per tree
    float normalStrength = 2.0f;   // the leaves' and bark's normal maps exaggerated (1: as made)
    float leafRound = 0.55f;       // the model's leaf normals toward the crown's (round, soft)
    float translucency = 0.7f;     // light through the leaves against the sun
    float ambient = 0.31f;
    float edgeFade = 0.32f;        // a slice fades out as it turns edge on (|cos| below this)
    float sway = 1.17f;            // in the grass's wind: how far the top moves (m, per 10 m of tree)

    bool operator==(const TreeParams&) const = default;
};

class Trees {
public:
    TreeParams p;

    bool init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples);
    void shutdown();
    bool ready() const { return ready_; }
    int variants() const { return (int)vars_.size(); }

    // What placement depends on (a new signature: every cell again).
    uint64_t placementSig() const;
    // A cell's trees (on a worker): the ground over a grid of res x res
    // samples spc apart from (x0, y0) (h: heights; cover: how much it's
    // woods, 0..1), the cell's corner (cx, cy) * kTreeCell.
    // forest: the woods before the clearings (for the fringe); open: as
    // woodsCover's openOut, also off the earthworks. With no grid (res 0),
    // trees only out in the open, the ground asked of pointAt per spot.
    std::vector<TreeInst> place(int64_t cx, int64_t cy, const std::vector<float>& h, const std::vector<float>& cover,
                                const std::vector<float>& forest, const std::vector<float>& open, int res, double x0, double y0, double spc,
                                uint64_t seed, const std::function<bool(double, double, float&)>& pointAt) const;

    // The cells' slots on the GPU.
    int slots() const { return (int)slotCount_; }
    void upload(int slot, const std::vector<TreeInst>& trees);

    // Per frame, main thread, before Gpu::flushUploads: the cells to draw.
    struct Cell { double ox, oy; float zmin, zmax; int slot; uint32_t count; };
    void plan(const std::vector<Cell>& cells, V2 cam, double camZ, const double planes[5][4], const float wind[4]);
    // After the uploads, before the render pass.
    void generate(SDL_GPUCommandBuffer* cmd, double time);
    // In the scene's render pass.
    // The shadow map the lit shaders read (their last sampler), and the culling's
    // sweep away from the sun (m; xyz) within w of the camera (0: no shadows).
    void setShadows(SDL_GPUTextureSamplerBinding map, SDL_GPUTextureSamplerBinding clouds, const double sweep[3], double reach) {
        shadowMap_[0] = map, shadowMap_[1] = clouds;
        for (int k = 0; k < 3; ++k) sweep_[k] = (float)sweep[k];
        sweep_[3] = (float)reach;
    }
    // The models within this of the camera (m; 0: none) also into a list of their own, for the
    // headlights' shadow maps (drawShadow with a reach: those alone); before plan.
    void setNearList(float reach) { nearReach_ = reach; }
    // Into a shadow map (the models and the four-plane slices: the far ones are past any shadow).
    // (faceCamera: the far trees' one plane each turned to the camera, not the sun: for the headlights, which are by it;
    // reach > 0: only the near list (setNearList), nothing else)
    void drawShadow(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16], bool twoPlanes, bool faceCamera = false,
                    float reach = 0.0f);
    void draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16], const float sun[3], const float fog[3],
              float fogDensity, bool wire);

    void ui();
    bool set(const std::string& list);  // "name=value,..." (--trees)
    std::string describe() const;

    // The tallest tree (m) at the most size: for culling cells.
    float maxHeight() const;
    // The canopy's colour (the slices' mean, with the leaf colour, slice
    // brightness and canopy brightness), and its shader parameters: rise from,
    // full by (m), height (m), least woods cover.
    void canopyColor(float out[3]) const;
    void canopyShape(float out[4]) const;
    uint64_t candidates() const { return candidates_; }
    bool readCounts(uint32_t out[4]);  // last frame's trees: model, four planes, two planes, billboards (waits for the GPU)

private:
    struct Variant {
        std::string name;
        int type = 0;
        uint32_t firstIndex = 0, indices = 0;
        int32_t baseVertex = 0;
        float height = 1, radius = 1;  // the model's (m)
        float crown[3] = {0, 0, 0};    // its leaves' centre
        float frame[4] = {1, 1, 0.5f, 0.5f};  // slices: width, height (m), trunk across (0..1), height at the centre (m)
        float bark[3] = {0.3f, 0.25f, 0.2f};  // read off the slices' trunk
        float barkTint[3] = {0.3f, 0.25f, 0.2f};  // the bark texture times this: its mean the trunk's (no texture: the colour itself)
        float mean[3] = {0.2f, 0.3f, 0.15f};  // the slices' mean colour (opaque)
    };
    struct Out { float p[4], q[4]; };
    struct CellGpu { float o[4]; uint32_t c[4]; };
    struct CompU { float planes[5][4], cam[4], lod[4]; uint32_t cap[4]; float wind[4], bounds[kMaxTreeVariants][4], thin[4], sweep[4], near[4]; };
    bool loadAssets();
    bool loadVariant(const std::string& obj, const std::string& imgs, int type, std::vector<float>& verts, std::vector<uint32_t>& idx,
                     int index);
    SDL_GPUGraphicsPipeline* meshPipe(bool wire, bool opaque = false);
    SDL_GPUGraphicsPipeline* slicePipe(bool wire);
    SDL_GPUGraphicsPipeline* shadowPipe(bool slices);

    Gpu* gpu_ = nullptr;
    SDL_GPUTextureFormat colorFormat_{};
    SDL_GPUSampleCount samples_{};
    std::vector<Variant> vars_;
    int types_ = 0;
    std::vector<int> allTypes_, openTypes_;  // the types; those out in the open (oak, birch; empty: any)
    std::vector<int> typeVariants_;  // first variant and count per type, packed (first << 8 | count)
    SDL_GPUTexture *leafTex_ = nullptr, *leafNrm_ = nullptr, *sliceAlb_ = nullptr, *sliceNrm_ = nullptr, *barkAlb_ = nullptr, *barkNrm_ = nullptr;
    SDL_GPUSampler* sampler_ = nullptr;
    SDL_GPUBuffer *vb_ = nullptr, *ib_ = nullptr, *pool_ = nullptr, *cells_ = nullptr, *insts_ = nullptr, *args_ = nullptr;
    SDL_GPUComputePipeline* gen_ = nullptr;
    SDL_GPUGraphicsPipeline *meshPipes_[4] = {}, *slicePipes_[2] = {};  // models: [wire + 2 * opaque]
    SDL_GPUGraphicsPipeline* shadowPipes_[2] = {};  // into the shadow maps: models, slices
    SDL_GPUTextureSamplerBinding shadowMap_[2]{};  // (and the clouds' shadow after it)
    float sweep_[4] = {};
    uint32_t slotCount_ = 0;
    std::vector<CellGpu> cellList_;
    CompU cu_{};
    float nearReach_ = 0.0f;
    uint64_t candidates_ = 0;
    double time_ = 0;
    float wind_[4] = {};
    bool planned_ = false, ready_ = false;
};

}  // namespace rg
