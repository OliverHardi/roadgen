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
#include <string>
#include <vector>

#include "earthworks.hpp"
#include "gpu.hpp"
#include "math.hpp"

namespace rg {

constexpr double kTreeCell = 128.0;  // placement cell side (m)
constexpr int kTreesPerCell = 512;   // the most trees a cell holds (its slot)
constexpr int kMaxTreeVariants = 8;

// How much a grid of ground samples (res x res, spc apart from (x0, y0)) is
// woods trees stand in (0..1): the woods (cleared: the stamps' clearing
// applied) below the tree line, not steep, off the water's edge, and clear of
// every bridge (its deck over the crowns) and every road on the ground (its
// half width plus `clear`, plus half a sample so a coarse grid still opens
// a gap along it). The trees' placement and the terrain's canopy both use it.
std::vector<float> woodsCover(const std::vector<float>& h, const std::vector<float>& cleared, const std::vector<float>& water, int res,
                              double x0, double y0, double spc, const std::vector<std::shared_ptr<const Stamp>>& stamps, double clear);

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
    float spacing = 9.0f;     // grid of candidate spots (m) ...
    float density = 0.75f;    // ... the share of them taken in full woods
    float minCover = 0.2f;    // no trees where the woods' cover is below this
    float clearance = 5.0f;   // the cover must hold this far round the trunk too (m): crowns off the roads
    float size = 0.65f;       // scale of the models
    float sizeVar = 0.25f;    // +- fraction
    float standScale = 250.0f;  // species in stands this big (m)
    // Levels of detail.
    float meshDist = 250.0f;   // the model out to (m) ...
    float opaqueFrom = 60.0f;  // ... its leaf cards drawn solid (no cut-out: cheaper) from here (m; past meshDist: never)
    float slice8Dist = 650.0f; // ... four planes out to ...
    float slice4Dist = 1500.0f; // ... two planes out to ...
    float maxDist = 2800.0f;   // ... a billboard (facing the camera) out to ...
    float lodJitter = 0.15f;   // each tree switches at its own distance (+- fraction): no line where they change
    float thinFrom = 900.0f;   // far trees thin out from (m) ...
    float farKeep = 0.25f;     // ... to this share by the two planes' end (bigger trees kept first; the rest sink into the canopy)
    // The canopy: past the trees, the woods drawn by the terrain, raised
    // into a shell over the ground (from where the trees thin, full by 85 %
    // of the trees' reach) and coloured with crowns.
    bool canopy = true;
    float canopyHeight = 13.0f;     // m
    float canopyBrightness = 0.8f;  // against the slices' mean colour
    float crownSize = 8.0f;         // m
    float crownContrast = 0.55f;
    // Look.
    float leafColor[3] = {1.0f, 1.0f, 1.0f};   // leaves' colour multiplier (model and slices)
    float barkColor[3] = {1.0f, 1.0f, 1.0f};   // the bark's (times the colour read off the slices' trunk)
    float sliceBrightness = 1.0f;  // slices against the model
    float variation = 0.15f;       // brightness per tree
    float leafRound = 0.55f;       // the model's leaf normals toward the crown's (round, soft)
    float translucency = 0.7f;     // light through the leaves against the sun
    float ambient = 0.42f;
    float edgeFade = 0.35f;        // a slice fades out as it turns edge on (|cos| below this)
    float sway = 0.25f;            // in the grass's wind: how far the top moves (m, per 10 m of tree)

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
    std::vector<TreeInst> place(int64_t cx, int64_t cy, const std::vector<float>& h, const std::vector<float>& cover, int res,
                                double x0, double y0, double spc, uint64_t seed) const;

    // The cells' slots on the GPU.
    int slots() const { return (int)slotCount_; }
    void upload(int slot, const std::vector<TreeInst>& trees);

    // Per frame, main thread, before Gpu::flushUploads: the cells to draw.
    struct Cell { double ox, oy; float zmin, zmax; int slot; uint32_t count; };
    void plan(const std::vector<Cell>& cells, V2 cam, double camZ, const double planes[5][4], const float wind[4]);
    // After the uploads, before the render pass.
    void generate(SDL_GPUCommandBuffer* cmd, double time);
    // In the scene's render pass.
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
        float mean[3] = {0.2f, 0.3f, 0.15f};  // the slices' mean colour (opaque)
    };
    struct Out { float p[4], q[4]; };
    struct CellGpu { float o[4]; uint32_t c[4]; };
    struct CompU { float planes[5][4], cam[4], lod[4]; uint32_t cap[4]; float wind[4], bounds[kMaxTreeVariants][4], thin[4]; };
    bool loadAssets();
    bool loadVariant(const std::string& obj, const std::string& imgs, int type, std::vector<float>& verts, std::vector<uint32_t>& idx,
                     int index);
    SDL_GPUGraphicsPipeline* meshPipe(bool wire, bool opaque = false);
    SDL_GPUGraphicsPipeline* slicePipe(bool wire);

    Gpu* gpu_ = nullptr;
    SDL_GPUTextureFormat colorFormat_{};
    SDL_GPUSampleCount samples_{};
    std::vector<Variant> vars_;
    int types_ = 0;
    std::vector<int> typeVariants_;  // first variant and count per type, packed (first << 8 | count)
    SDL_GPUTexture *leafTex_ = nullptr, *sliceAlb_ = nullptr, *sliceNrm_ = nullptr;
    SDL_GPUSampler* sampler_ = nullptr;
    SDL_GPUBuffer *vb_ = nullptr, *ib_ = nullptr, *pool_ = nullptr, *cells_ = nullptr, *insts_ = nullptr, *args_ = nullptr;
    SDL_GPUComputePipeline* gen_ = nullptr;
    SDL_GPUGraphicsPipeline *meshPipes_[4] = {}, *slicePipes_[2] = {};  // models: [wire + 2 * opaque]
    uint32_t slotCount_ = 0;
    std::vector<CellGpu> cellList_;
    CompU cu_{};
    uint64_t candidates_ = 0;
    double time_ = 0;
    float wind_[4] = {};
    bool planned_ = false, ready_ = false;
};

}  // namespace rg
