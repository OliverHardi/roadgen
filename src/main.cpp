#include <chrono>
// roadgen: 2D top-down prototype of a chunked, layered road generator.
//
// Layers (coarse -> fine), each a pure function of the ones below:
//   terrain (noise) -> attractors -> proximity graph -> routed roads -> crossings
//
// The app only decides *what is visible* and asks workers to compute what's
// missing. Nothing depends on the order things were requested in.
#include <cstdio>
#include <cstdlib>
#include <array>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <atomic>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#include "gfx.hpp"
#include "post.hpp"
#include "taa.hpp"
#include "view3d.hpp"
#include <SDL3/SDL.h>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_sdlgpu3.h>

#include "audit.hpp"
#include "surface.hpp"
#include "bridges.hpp"
#include "crossings.hpp"
#include "interchanges.hpp"
#include "intersections.hpp"
#include "network.hpp"
#include "router.hpp"
#include "terrain_image.hpp"
#include "workers.hpp"

namespace rg {
namespace {

constexpr double kChunkBase = 4096.0;  // terrain chunk size at LOD 0 (m)
constexpr int kChunkRes = 256;         // texels per chunk side -> 16 m/texel at LOD 0
constexpr double kSegCell = 250.0;     // spatial hash cell for crossing tests (m)

struct ChunkKey {
    int level;
    int64_t x, y;
    bool operator==(const ChunkKey&) const = default;
};
struct ChunkKeyHash {
    size_t operator()(const ChunkKey& k) const {
        return hashCombine(hashCombine((uint64_t)k.level, (uint64_t)k.x), (uint64_t)k.y);
    }
};
struct Chunk { SDL_GPUTexture* tex = nullptr; uint64_t lastUsed = 0; };

struct Run { uint32_t begin, end; uint8_t kind; };
struct RoadEntry {
    Road road;
    std::vector<Run> runs;
    std::vector<Edge> reach;   // edges whose roads could cross this one
    std::vector<int> plans;    // indices into App::plans_
};

const char* kCrossingNames[kCrossingTypes] = {"system interchange", "service interchange", "overpass",
                                              "at-grade intersection", "natural grade separation"};
const uint32_t kCrossingColors[kCrossingTypes] = {rgba(225, 60, 205), rgba(60, 160, 245), rgba(245, 245, 245),
                                                  rgba(90, 225, 90), rgba(150, 150, 150)};


struct TerrainResult { uint64_t gen; ChunkKey key; std::vector<uint8_t> rgba; };
struct RoadResult { uint64_t gen; Road road; };

// Interchange sites a freeway takes: crossing plans and town stations.
struct TrumpetSite { V2 town; float importance; double s; };
// Trumpet proportions: stem end distance from the freeway, near ramps' gore
// distance, length the ramps share along the stem, loop radius.
struct TrumpetShape { double stem, nearGore, share, loopR; };
struct FwDecision { std::vector<int> plans; std::vector<TrumpetSite> trumpets; };

const char* kIxNames[kIxFamilies] = {"none", "joint", "T", "crossroads", "roundabout"};
const char* kCtlNames[4] = {"-", "stop", "signals", "yield"};

struct Style { uint32_t fill, casing; float width; };
const Style kRoadStyle[kRoadClasses] = {
    {rgba(252, 248, 232), rgba(70, 70, 70), 2.0f},   // country
    {rgba(250, 214, 96), rgba(92, 70, 20), 3.4f},    // highway
    {rgba(236, 120, 52), rgba(70, 30, 10), 5.0f},    // freeway
};

struct Options {
    std::string shot;  // if set: render once everything visible is generated, save BMP, exit
    V2 center{0, 0};
    double mpp = 40.0;
    uint64_t seed = 0;
    bool hasSeed = false;
    int width = 1400, height = 900;
    bool select = false;      // select the road nearest the center before the shot
    bool focusCurve = false;  // ... and center on its tightest curve
    bool ui = false;          // keep the UI in the shot
    bool probe = false;       // print the roads near probeAt before saving
    V2 probeAt;
    bool view3d = false;      // start in the 3D view
    bool wire = false;        // 3D as wireframe (filled is the default; --solid still accepted)
    bool wilds = false;       // 2D: tint the hill country
    double relief = -1, valleys = -1, ocean = -1;  // terrain overrides (< 0: default)
    double overlay[4] = {-1, -1, -1, -1};          // height, scale per octave
    bool hasCam = false;
    double cam[5] = {0, 0, 0, 0, -15};  // x, y, z (above terrain), yaw, pitch (degrees)
    int pan = 0;              // test: pan the 2D view for this many frames (hidden window), watching for hangs
    double panSpeed = 400;    // m per frame
    int bench = 0;            // with --shot: once ready, time this many frames with grass, as many without
    int profile = 0;          // with --shot: once ready, time each pass of this many frames (each waited for), then the shot
    std::string grass;        // grass parameters, "name=value,..." (ScatterParams' fields)
    std::string flowers;      // wildflower parameters, the same way
    std::string trees;        // tree parameters (--trees), the same way
    std::string sky;          // sky parameters (--sky hour=18.5,coverage=0.6)
    std::string shadows;      // shadow parameters (--shadows distance=600,softness=1.5)
    std::string water;        // water parameters (--water clarity=6,foam=0.5)
    std::string post;         // exposure and tone (--post compensation=0.5,look=0)
    std::string rays;         // light shafts (--rays strength=2,haze=1)
    std::string ssao;         // ambient occlusion (--ssao radius=1.5,strength=1)
    std::string headlights;   // the headlights (--headlights intensity=45,range=400)
    std::string signals;      // the traffic signals (--signals intensity=30,time=12)
    bool lanes = false;       // draw the lane graph (--lanes)
    std::string car;          // the driven car's model (--car <name>: assets/cars/<name>.glb; "box": the placeholder)
    std::string windLines;    // wind lines (--wind-lines count=40,testSpeed=30)
    int msaa = 1;             // samples a pixel (1, 2 or 4; TAA by default)
    std::string taa;          // temporal anti-aliasing (--taa on=1,history=0.9; --aa taa: on, one sample)
    std::string benchWhat = "grass";  // what --bench toggles: grass, ground (textures), trees or clouds
};

bool saveBMP(const std::string& path, int w, int h, const std::vector<uint8_t>& rgb) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const int row = (w * 3 + 3) & ~3;
    const uint32_t dataSize = (uint32_t)row * h, fileSize = 54 + dataSize;
    uint8_t hdr[54] = {'B', 'M'};
    auto put32 = [&](int off, uint32_t v) { std::memcpy(hdr + off, &v, 4); };
    put32(2, fileSize); put32(10, 54); put32(14, 40); put32(18, (uint32_t)w); put32(22, (uint32_t)h);
    hdr[26] = 1; hdr[28] = 24; put32(34, dataSize);
    std::fwrite(hdr, 1, 54, f);
    std::vector<uint8_t> line(row, 0);
    for (int y = 0; y < h; ++y) {  // glReadPixels is bottom-up, same as BMP
        for (int x = 0; x < w; ++x) {
            const uint8_t* p = &rgb[((size_t)y * w + x) * 3];
            line[x * 3 + 0] = p[2]; line[x * 3 + 1] = p[1]; line[x * 3 + 2] = p[0];
        }
        std::fwrite(line.data(), 1, row, f);
    }
    std::fclose(f);
    return true;
}

class App {
public:
    bool init(const Options& opt);
    void run();
    void shutdown();

private:
    // world state
    void applyParams(const Params& np);
    void drainResults();
    void insertRoad(Road&& road);
    int updateWorld();
    // view
    V2 screenToWorld(double sx, double sy) const {
        return center_ + V2{(sx - viewW_ * 0.5) * mpp_, -(sy - viewH_ * 0.5) * mpp_};
    }
    Box viewBox() const {
        if (view3d_) {  // roads are generated (and drawn) out to the 3D road distance
            const V2 half{v3_.roadDistance, v3_.roadDistance};
            return {v3_.cam.xy - half, v3_.cam.xy + half};
        }
        V2 half{viewW_ * 0.5 * mpp_, viewH_ * 0.5 * mpp_};
        return {center_ - half, center_ + half};
    }
    void handleInput();
    void render();
    void drawRoadRuns(const RoadEntry& r, uint8_t kind, bool casing);
    void finalizeRoads();
    void buildIntersections();
    void planSpurs();
    void dirtRoad(RoadEntry& e);
    void underRoads(RoadEntry& e) { underOf(e.road, &e.plans); }
    // Road::under for any road or ramp (plans: its crossing plans, if a road).
    void underOf(Road& R, const std::vector<int>* plans);
    // Bridges (of roads, ramps, links) that pass over R: their records again.
    void refreshUnderOver(const Road& R);
    const FwDecision& decideInterchanges(const RoadEntry& F);
    void buildDiamond(int pid);
    // 0 = built, 1 = not ready yet, 2 = can't be built
    int buildTrumpet(Road& F, const TrumpetSite& t);
    int buildTrumpet(FwView& F, const TrumpetSite& t);
    bool findSpur(V2 town, V2 end, V2 u, double zEnd, const EdgeKey& key, Road& spur, const Road*& host, double& hostS,
                  int& tries);
    bool readyAround(const Box& area);
    struct DeckExt { const Road* road; double s0, s1; };
    bool passesOver(const Road& r, const Road& o, std::vector<DeckExt>* decks) const;
    // A ramp carrying a whole freeway carriageway gets its second lane
    // (outside the first) at the freeway end of the ramp: it opens after an
    // off-ramp's gore, or drops before an on-ramp's merge.
    void widenRamp(const Road* r, bool on, int lanes = 1);
    bool buildCornerLink(Road& A, bool aStart, Road& B, bool bStart, double& sA);
    void seatRamps(const std::vector<const Road*>& made, const Road& stem, double sStem);
    const Road* bridgeRamp(FwView& F, const Alignment& al, int side, bool on, double sGore, double zTerm,
                           const std::vector<ProfileConstraint>& extra, const std::vector<const Road*>& over = {});
    bool buildFreewayWye(FwView& F, V2 pos, Road& S, bool atStart);
    void applyDecks(const std::vector<DeckExt>& decks);
    // The interchange site check (see the definition); nullptr: none.
    const char* rampProblem(const std::vector<const Road*>& made, const std::vector<V2>& forks, double forkR,
                            std::vector<DeckExt>& decks, V2* at = nullptr);
    bool buildTrumpetRamps(FwView& F, double sF, V2 Fp, V2 u, double zF, std::array<double, 2> inOff,
                           std::array<double, 2> outOff, const TrumpetShape& sh, const Road* spur, std::vector<const Road*>& made,
                           const std::vector<V2>& approach = {}, double zEnd = 0, bool nearOnly = false);
    int buildHub(const Attractor& hub);
    bool buildFreewayT(FwView& F, V2 pos, Road& S, bool atStart);
    // The roads joined on past a view's ends, for added lanes to carry on into.
    void linkBeyond(FwView& F);
    int buildFreewayBranch(Road& S, const Junction& j);
    bool buildCloverleaf(const NodePlan& hp);
    bool linkDeadEnd(const Attractor& hub, const NodePlan& hp);
    bool attachRamp(FwView& F, const RampRequest& rq, const Road*& out);
    const Road* attachLoopOn(FwView& F, int side, const Road& X, double sx, double sinA, V2 lat, double& sT);
    void drawRamps(const Box& view);
    void drawIntersections(const Box& view, bool detail);
    void drawOverpasses(const Box& view);
    void drawRoadDetailed(const Road& r, const Box& view, const rg::Claims& claims);
    void drawRoadPiece(const Road& r, double s0, double s1, uint8_t kind, const std::vector<GoreSpan>& gores);
    void drawPaint(const std::vector<PaintLine>& lines, uint8_t alpha);
    void drawGore(const Gore& g);
    const std::vector<Gore>& gores();
    std::vector<Gore> gores_;  // 2D: ramp gores, for the detailed roads
    uint64_t goresSig_ = 0;
    size_t goresCount_ = 0;
    void drawAlignmentOverlay(const Road& r, const Box& view);
    bool detailed(const Road& r) const { return r.nominalWidth / mpp_ >= 8.0; }
    V2 worldToScreen(V2 w) const { return {(w.x - center_.x) / mpp_ + viewW_ * 0.5, viewH_ * 0.5 - (w.y - center_.y) / mpp_}; }
    std::vector<V2> bufA_, bufB_, bufC_, bufD_;
    void drawUi();
    void drawProfile(const RoadEntry& e);
    int profileCrossing_ = 0;
    int pickRoad(V2 world) const;

    Options opt_;
    SDL_Window* win_ = nullptr;
    bool vsync_ = true;  // off: frames as fast as they render (for timing)
    void applyPresentMode() {
        const SDL_GPUPresentMode mode =
            vsync_ ? SDL_GPU_PRESENTMODE_VSYNC
                   : (SDL_WindowSupportsGPUPresentMode(gpu_.device(), win_, SDL_GPU_PRESENTMODE_IMMEDIATE) ? SDL_GPU_PRESENTMODE_IMMEDIATE
                                                                                                            : SDL_GPU_PRESENTMODE_MAILBOX);
        if (!SDL_WindowSupportsGPUPresentMode(gpu_.device(), win_, mode) ||
            !SDL_SetGPUSwapchainParameters(gpu_.device(), win_, SDL_GPU_SWAPCHAINCOMPOSITION_SDR, mode)) {
            std::fprintf(stderr, "present mode: %s\n", SDL_GetError());
            vsync_ = true;
        }
    }
    Gpu gpu_;
    Painter painter_;
    View3D v3_;
    Post post_;  // the eye's exposure and the tone mapping (3D)
    Taa taa_;    // temporal anti-aliasing (3D)
    bool view3d_ = false;
    void toggle3D();
    void input3D();
    bool running_ = true;
    // render targets: multisampled color (resolved into the swapchain or the
    // screenshot texture), depth for the 3D view
    SDL_GPUTextureFormat colorFormat_ = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
    SDL_GPUSampleCount samples_ = SDL_GPU_SAMPLECOUNT_4;
    SDL_GPUTexture *msaa_ = nullptr, *depth_ = nullptr, *offscreen_ = nullptr;
    // The opaque 3D pass's distances (multisampled with the colour), and both
    // resolved for the water (its reflections and what's seen through it).
    SDL_GPUTexture *distMsaa_ = nullptr, *sceneColor_ = nullptr, *sceneDist_ = nullptr;
    // The 3D scene in linear light (HDR): drawn multisampled (hdrMsaa_), the
    // whole of it resolved into hdr_ for the exposure and tone mapping.
    SDL_GPUTexture *hdrMsaa_ = nullptr, *hdr_ = nullptr;
    uint32_t targetW_ = 0, targetH_ = 0, offW_ = 0, offH_ = 0;
    uint32_t renderW_ = 0, renderH_ = 0;  // the 3D scene's (TAA's render scale; else the target's)
    void ensureTargets(uint32_t w, uint32_t h);

    Params P_, edit_;
    Terrain T_;
    std::unique_ptr<Network> net_;
    uint64_t gen_ = 1, terrGen_ = 1, frame_ = 0;
    bool autoApply_ = true;

    // camera
    V2 center_;
    double mpp_ = 40;  // meters per screen point
    double viewW_ = 1, viewH_ = 1;
    bool dragging_ = false;
    double flySpeed_ = 120;  // m/s in the 3D view
    // Driving (C in the 3D view): the car, the chase camera's own heading.
    bool driving_ = false;
    double chaseYaw_ = 0, chaseOrbit_ = 0, steer_ = 0;
    void enterCar();
    void driveInput(double dt);
    void driveChase(double dt);
    // First person (V while driving): the head's motion, springs on the
    // car's acceleration (main.cpp: driveHead; View3D::cockpitHead).
    void driveHead(double dt);
    double headOff_[3] = {}, headVel_[3] = {}, carV_[3] = {}, carA_[3] = {};
    PhysVec lastCarP_{};
    bool haveCarP_ = false;
    double driveT_ = 0;  // (RG_DRIVE: driven so far; -1: done)
    uint64_t shotStatusMs_ = 0;
    std::atomic<uint64_t> panBeat_{0};
    double dragDist_ = 0;

    // layers
    bool showTerrain_ = true, showAttractors_ = true, showGraph_ = false, showRoads_ = true,
         showCrossings_ = true, showPending_ = true, showUi_ = true;

    // terrain chunks
    std::unordered_map<ChunkKey, Chunk, ChunkKeyHash> chunks_;
    std::unordered_set<ChunkKey, ChunkKeyHash> chunkPending_;
    int terrLevel_ = 0;

    // roads
    std::vector<RoadEntry> roads_;
    std::unordered_map<EdgeKey, int, EdgeKeyHash> roadIndex_;
    std::unordered_set<EdgeKey, EdgeKeyHash> roadPending_;
    std::unordered_map<uint64_t, std::vector<std::pair<int, int>>> segHash_;
    std::vector<CrossingPlan> plans_;
    std::vector<Intersection> intersections_;
    // interchanges
    std::unordered_map<EdgeKey, FwDecision, EdgeKeyHash> fwDecision_;
    std::unordered_set<int> diamondDone_;
    std::unordered_set<uint64_t> trumpetDone_;
    std::vector<Edge> trumpetWaits_;  // roads pending trumpets are waiting for
    // Spurs (short dead-end lanes and driveways), planned from each settled
    // country road; each waits for every road around it.
    struct PendingSpur { Edge e; std::vector<Edge> deps; };
    std::vector<PendingSpur> spurs_;
    std::unordered_set<EdgeKey, EdgeKeyHash> spurHostsDone_, spurFailed_;
    int trumpets_ = 0;
    int benchK_ = 0;
    // --profile: each pass's time (submitted and waited for at its end), summed over the frames.
    struct Prof {
        bool active = false, started = false;
        int k = 0;
        uint64_t t = 0;
        std::vector<std::string> names;
        std::vector<double> ms;
        std::vector<int> n;
        void add(const char* name, double v) {
            size_t i = 0;
            while (i < names.size() && names[i] != name) ++i;
            if (i == names.size()) names.push_back(name), ms.push_back(0), n.push_back(0);
            ms[i] += v, n[i] += 1;
        }
    } prof_;
    void profMark(SDL_GPUCommandBuffer*& cmd, const char* name, bool again = true) {
        SDL_GPUFence* f = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
        SDL_WaitForGPUFences(gpu_.device(), true, &f, 1);
        SDL_ReleaseGPUFence(gpu_.device(), f);
        const uint64_t now = SDL_GetTicksNS();
        prof_.add(name, (now - prof_.t) / 1e6);
        prof_.t = now;
        cmd = again ? SDL_AcquireGPUCommandBuffer(gpu_.device()) : nullptr;
    }
    uint64_t benchT0_ = 0;
    double benchMs_[2] = {0, 0};
    int benchChunks_ = 0;
    uint64_t benchCand_ = 0;
    std::deque<Road> ramps_;   // stable addresses: intersections point at them
    std::deque<RoadEntry> links_;  // connectors rounding a corner where two freeways meet at a hub
    size_t rampsSeen_ = 0, linksSeen_ = 0;  // ramps / links whose under records are done
    int parclos_ = 0;
    int diamonds_ = 0, dogbones_ = 0, diamondFailed_ = 0, cloverleafs_ = 0, freewayTs_ = 0;
    std::unordered_set<uint64_t> hubDone_;
    std::vector<std::pair<V2, std::string>> sites_;  // interchanges, for --probe
    std::unordered_map<uint64_t, int> ixIndex_;
    int ixCount_[kIxFamilies] = {};
    int unfinalized_ = 0, visibleUnfinal_ = 0, unmetConstraints_ = 0;
    int crossingCount_[kCrossingTypes] = {};
    std::vector<Edge> visibleEdges_;
    std::vector<Attractor> visibleAttractors_[2];
    int selected_ = -1;
    int missing_ = 0, waitingOnDeps_ = 0, junctionCount_ = 0;

    // jobs
    std::unique_ptr<Workers> workers_;
    std::mutex doneMx_;
    std::vector<TerrainResult> terrDone_;
    std::vector<RoadResult> roadDone_;
    int terrInflight_ = 0, roadInflight_ = 0;
    double routeMsTotal_ = 0;
    std::shared_ptr<RouteCache> routeCache_;  // terrain at routing grid points, per terrain
};

bool App::init(const Options& opt) {
    opt_ = opt;
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return false;
    }
    const bool shot = !opt.shot.empty();
    // Screenshots render offscreen from a hidden window (no swapchain).
    win_ = SDL_CreateWindow("roadgen", opt.width, opt.height,
                            SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | (shot ? SDL_WINDOW_HIDDEN : 0));
    if (!win_) return false;
    if (!gpu_.init(win_, !shot)) return false;
    if (!shot) colorFormat_ = SDL_GetGPUSwapchainTextureFormat(gpu_.device(), win_);
    samples_ = opt_.msaa <= 1 ? SDL_GPU_SAMPLECOUNT_1 : opt_.msaa == 2 ? SDL_GPU_SAMPLECOUNT_2 : SDL_GPU_SAMPLECOUNT_4;
    if (!SDL_GPUTextureSupportsSampleCount(gpu_.device(), colorFormat_, samples_)) samples_ = SDL_GPU_SAMPLECOUNT_1;

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui::StyleColorsDark();
    ImGui_ImplSDL3_InitForSDLGPU(win_);
    ImGui_ImplSDLGPU3_InitInfo ii;
    ii.Device = gpu_.device();
    ii.ColorTargetFormat = colorFormat_;
    ii.MSAASamples = samples_;
    ImGui_ImplSDLGPU3_Init(&ii);

    if (!painter_.init(gpu_, colorFormat_, samples_)) return false;
    if (!SDL_GPUTextureSupportsSampleCount(gpu_.device(), kHdrFormat, samples_)) samples_ = SDL_GPU_SAMPLECOUNT_1;
    if (!v3_.init(gpu_, kHdrFormat, samples_)) return false;
    if (!post_.init(gpu_, colorFormat_, samples_)) std::fprintf(stderr, "post: no exposure or tone mapping\n");
    if (!taa_.init(gpu_)) std::fprintf(stderr, "taa: none\n");
    if (!opt_.taa.empty()) taa_.set(opt_.taa);
    if (!opt_.post.empty()) post_.set(opt_.post);
    if (!opt_.rays.empty()) v3_.rays.set(opt_.rays);
    if (!opt_.ssao.empty()) v3_.ssao.set(opt_.ssao);
    if (!opt_.headlights.empty()) v3_.headlights.set(opt_.headlights);
    if (!opt_.signals.empty()) setSignals(v3_.signals, opt_.signals);
    if (opt_.lanes) v3_.showLanes = true;
    if (!opt_.car.empty()) v3_.carName = opt_.car;
    if (!opt_.windLines.empty()) v3_.windLines.set(opt_.windLines);
    if (!opt_.grass.empty()) v3_.grass.set(opt_.grass);
    if (!opt_.flowers.empty()) v3_.flowers.set(opt_.flowers);
    if (!opt_.trees.empty()) v3_.trees.set(opt_.trees);
    if (!opt_.sky.empty()) v3_.sky.set(opt_.sky);
    if (!opt_.shadows.empty()) v3_.shadows.set(opt_.shadows);
    if (!opt_.water.empty()) v3_.water.set(opt_.water);

    unsigned n = std::max(2u, std::thread::hardware_concurrency() - 1);
    workers_ = std::make_unique<Workers>(n);

    center_ = opt.center;
    mpp_ = opt.mpp;
    Params p;
    if (opt.hasSeed) p.seed = opt.seed;
    if (opt.relief >= 0) p.terrain.relief = (float)opt.relief;
    if (opt.valleys >= 0) p.terrain.valleyDepth = (float)opt.valleys;
    if (opt.ocean >= 0) p.terrain.oceanDepth = (float)opt.ocean;
    if (opt.wilds) p.showWilds = true;
    if (opt.overlay[0] >= 0)
        for (int o = 0; o < 2; ++o) {
            p.terrain.overlayHeight[o] = (float)opt.overlay[2 * o];
            p.terrain.overlayScale[o] = (float)opt.overlay[2 * o + 1];
        }
    edit_ = p;
    applyParams(p);
    if (!opt.shot.empty()) showUi_ = opt.ui;
    v3_.wireframe = opt.wire;
    if (opt.view3d) {
        toggle3D();
        if (opt.hasCam) {
            v3_.cam.xy = {opt.cam[0], opt.cam[1]};
            v3_.cam.z = std::max(T_.height(opt.cam[0], opt.cam[1]), T_.water(opt.cam[0], opt.cam[1])) + opt.cam[2];
            v3_.cam.yaw = opt.cam[3] * M_PI / 180;
            v3_.cam.pitch = opt.cam[4] * M_PI / 180;
        }
    }
    return true;
}

void App::shutdown() {
    if (workers_) workers_->shutdown();
    SDL_WaitForGPUIdle(gpu_.device());
    for (auto& [k, c] : chunks_) SDL_ReleaseGPUTexture(gpu_.device(), c.tex);
    post_.shutdown();
    taa_.shutdown();
    for (SDL_GPUTexture* t : {msaa_, depth_, offscreen_, distMsaa_, sceneColor_, sceneDist_, hdrMsaa_, hdr_})
        if (t) SDL_ReleaseGPUTexture(gpu_.device(), t);
    painter_.shutdown();
    v3_.shutdown();
    ImGui_ImplSDLGPU3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    if (opt_.shot.empty()) SDL_ReleaseWindowFromGPUDevice(gpu_.device(), win_);
    gpu_.shutdown();
    if (win_) SDL_DestroyWindow(win_);
    SDL_Quit();
}

void App::ensureTargets(uint32_t w, uint32_t h) {
    // The 3D scene at TAA's render scale (it brings it up to the target's size), else the target's.
    const float sc = taa_.p.on ? std::clamp(taa_.p.scale, 0.33f, 1.0f) : 1.0f;
    const uint32_t rw = std::max(1u, (uint32_t)std::lround(w * sc)), rh = std::max(1u, (uint32_t)std::lround(h * sc));
    if (w == targetW_ && h == targetH_ && rw == renderW_ && rh == renderH_ && depth_) return;
    for (SDL_GPUTexture* t : {msaa_, depth_, distMsaa_, sceneColor_, sceneDist_, hdrMsaa_, hdr_})
        if (t) SDL_ReleaseGPUTexture(gpu_.device(), t);
    hdrMsaa_ = samples_ != SDL_GPU_SAMPLECOUNT_1 ? gpu_.texture(rw, rh, kHdrFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET, 1, samples_) : nullptr;
    hdr_ = gpu_.texture(rw, rh, kHdrFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
    msaa_ = samples_ != SDL_GPU_SAMPLECOUNT_1 ? gpu_.texture(w, h, colorFormat_, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET, 1, samples_) : nullptr;
    distMsaa_ = samples_ != SDL_GPU_SAMPLECOUNT_1 ? gpu_.texture(rw, rh, kSceneDistFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET, 1, samples_) : nullptr;
    sceneColor_ = gpu_.texture(rw, rh, kHdrFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
    sceneDist_ = gpu_.texture(rw, rh, kSceneDistFormat, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
    v3_.setScene(gpu_, sceneColor_, sceneDist_, rw, rh);
    depth_ = gpu_.texture(rw, rh, SDL_GPU_TEXTUREFORMAT_D32_FLOAT, SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET, 1, samples_);
    targetW_ = w;
    targetH_ = h;
    renderW_ = rw;
    renderH_ = rh;
}

void App::applyParams(const Params& np) {
    const bool terrainChanged = !net_ || np.seed != P_.seed || np.contours != P_.contours || np.showWilds != P_.showWilds ||
                                !(np.terrain == P_.terrain);
    P_ = np;
    T_.seed = P_.seed;
    T_.p = P_.terrain;
    if (std::getenv("RG_NOEROSION")) T_.p.erosionStrength = 0.0f;  // (for timing)
    if (std::getenv("RG_NORIVERS")) T_.p.rivers = false;  // (for timing)
    net_ = std::make_unique<Network>(P_, T_);
    ++gen_;
    v3_.reset(terrainChanged);
    roads_.clear();
    roadIndex_.clear();
    roadPending_.clear();
    spurs_.clear();
    spurHostsDone_.clear();
    spurFailed_.clear();
    segHash_.clear();
    plans_.clear();
    intersections_.clear();
    ixIndex_.clear();
    fwDecision_.clear();
    diamondDone_.clear();
    trumpetDone_.clear();
    trumpets_ = 0;
    ramps_.clear();
    links_.clear();
    rampsSeen_ = linksSeen_ = 0;
    diamonds_ = dogbones_ = diamondFailed_ = parclos_ = cloverleafs_ = freewayTs_ = 0;
    hubDone_.clear();
    sites_.clear();
    std::fill(std::begin(ixCount_), std::end(ixCount_), 0);
    unmetConstraints_ = 0;
    junctionCount_ = 0;
    std::fill(std::begin(crossingCount_), std::end(crossingCount_), 0);
    selected_ = -1;
    routeMsTotal_ = 0;
    if (terrainChanged || !routeCache_) routeCache_ = makeRouteCache();
    if (terrainChanged) {
        ++terrGen_;
        for (auto& [k, c] : chunks_) SDL_ReleaseGPUTexture(gpu_.device(), c.tex);
        chunks_.clear();
        chunkPending_.clear();
    }
}

void App::drainResults() {
    std::vector<TerrainResult> tr;
    std::vector<RoadResult> rr;
    {
        std::lock_guard lk(doneMx_);
        tr.swap(terrDone_);
        rr.swap(roadDone_);
    }
    for (auto& t : tr) {
        --terrInflight_;
        if (t.gen != terrGen_) continue;  // stale: world changed while it was computing
        chunkPending_.erase(t.key);
        SDL_GPUTexture* tex = gpu_.texture(kChunkRes, kChunkRes, SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER);
        gpu_.uploadTexture(tex, t.rgba.data(), kChunkRes, kChunkRes, 4);
        chunks_[t.key] = {tex, frame_};
    }
    for (auto& r : rr) {
        --roadInflight_;
        if (r.gen != gen_) continue;
        roadPending_.erase(r.road.key);
        routeMsTotal_ += r.road.ms;
        if (r.road.failed) { spurFailed_.insert(r.road.key); continue; }  // a spur not worth building
        insertRoad(std::move(r.road));
    }
    finalizeRoads();
}

void buildRuns(RoadEntry& entry) {
    const Road& R = entry.road;
    entry.runs.clear();
    // Runs of equal kind; neighbors share their boundary point so lines join.
    // A cut-back end (a freeway T's stem) isn't drawn.
    const uint32_t i0 = (uint32_t)std::lround(R.cutStart / R.step);
    const uint32_t n = (uint32_t)R.pts.size() - (uint32_t)std::lround(R.cutEnd / R.step);
    for (uint32_t i = i0; i + 1 < n;) {
        uint32_t j = i + 1;
        while (j + 1 < n && R.kind[j] == R.kind[i]) ++j;
        entry.runs.push_back({i, j, R.kind[i]});
        i = j;
    }
}

void App::insertRoad(Road&& road) {
    const int id = (int)roads_.size();
    RoadEntry entry;
    entry.road = std::move(road);
    buildRuns(entry);
    for (const Edge& e : net_->edgesReaching(entry.road.bounds, 50.0))
        if (!(e.key == entry.road.key)) entry.reach.push_back(e);
    // A country road's dirt stretches depend on how far the main roads are:
    // it settles once every highway and freeway that could come that near is in.
    if (entry.road.roadClass == kCountry && !entry.road.isRamp)
        for (const Edge& e : net_->edgesReaching(entry.road.bounds, P_.dirtDistance))
            if (e.roadClass >= kHighway && std::none_of(entry.reach.begin(), entry.reach.end(), [&](const Edge& x) { return x.key == e.key; }))
                entry.reach.push_back(e);
    roadIndex_[entry.road.key] = id;
    junctionCount_ += (int)entry.road.junctions.size();
    roads_.push_back(std::move(entry));
    const Road& A = roads_[id].road;

    // Plan crossings with every loaded road whose segments share a hash cell.
    auto cellKey = [](int64_t x, int64_t y) { return ((uint64_t)(uint32_t)x << 32) | (uint32_t)y; };
    std::vector<int> others;
    std::vector<uint64_t> cells;
    for (int i = 0; i + 1 < (int)A.pts.size(); ++i) {
        const V2 p0 = A.pts[i], p1 = A.pts[i + 1];
        const int64_t x0 = (int64_t)std::floor(std::min(p0.x, p1.x) / kSegCell), x1 = (int64_t)std::floor(std::max(p0.x, p1.x) / kSegCell);
        const int64_t y0 = (int64_t)std::floor(std::min(p0.y, p1.y) / kSegCell), y1 = (int64_t)std::floor(std::max(p0.y, p1.y) / kSegCell);
        for (int64_t cy = y0; cy <= y1; ++cy)
            for (int64_t cx = x0; cx <= x1; ++cx) cells.push_back(cellKey(cx, cy));
    }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    for (uint64_t c : cells)
        if (auto it = segHash_.find(c); it != segHash_.end())
            for (auto [rid, si] : it->second) others.push_back(rid);
    std::sort(others.begin(), others.end());
    others.erase(std::unique(others.begin(), others.end()), others.end());
    for (int rid : others)
        for (CrossingPlan& c : planCrossings(P_, T_, A, roads_[rid].road)) {
            const int pid = (int)plans_.size();
            plans_.push_back(c);
            ++crossingCount_[c.type];
            roads_[id].plans.push_back(pid);
            roads_[rid].plans.push_back(pid);
        }
    for (uint64_t c : cells) segHash_[c].push_back({id, 0});
}

// A road's profile is final once every road that could cross it is routed:
// then all its crossing plans are known, whatever order things loaded in.
void App::finalizeRoads() {
    // Repeat: a branch road waits for its host's final profile.
    for (bool progress = true; progress;) {
        progress = false;
        unfinalized_ = 0;
        for (RoadEntry& e : roads_) {
            if (e.road.finalized) continue;
            bool ready = true;
            for (const Edge& x : e.reach)
                if (!roadIndex_.count(x.key)) { ready = false; break; }
            for (const Junction& j : e.road.junctions) {
                auto it = roadIndex_.find(j.other);
                if (it == roadIndex_.end() || !roads_[it->second].road.finalized) ready = false;
            }
            if (!ready) { ++unfinalized_; continue; }
            Road& R = e.road;
            std::vector<ProfileConstraint> cons = R.nodeCons;
            std::vector<std::pair<double, double>> decks = R.nodeDecks;
            for (int pid : e.plans) {
                const CrossingPlan& c = plans_[pid];
                const int k = c.key[0] == R.key ? 0 : 1;
                cons.push_back(c.cons[k]);
                if (c.upper == k) decks.push_back({c.deck0, c.deck1});
            }
            // Branch ends meet the host's final level, over a plateau.
            const double L = R.align.length;
            const double sp = std::min((double)P_.plateauLength, 0.3 * L), tol = P_.plateauGrade * sp;
            for (const Junction& j : R.junctions) {
                const double zf = roads_[roadIndex_.at(j.other)].road.profile.z(j.otherStation);
                cons.push_back({j.atStart ? 0.0 : L, zf - 0.05, zf + 0.05});
                cons.push_back({j.atStart ? sp : L - sp, zf - tol, zf + tol});
            }
            // Roads branching off this one: a left-turn bay for the traffic
            // that turns across, if this is a highway.
            if (R.roadClass >= kHighway)
                for (const Edge& x : e.reach) {
                    const Road& B = roads_[roadIndex_.at(x.key)].road;
                    for (const Junction& j : B.junctions) {
                        if (!(j.other == R.key)) continue;
                        const V2 t = R.align.at(j.otherStation).p - R.align.at(std::max(0.0, j.otherStation - 5.0)).p;
                        const V2 out = j.atStart ? B.pts[std::min<size_t>(B.pts.size() - 1, 3)] - j.pos
                                                 : B.pts[B.pts.size() - 1 - std::min<size_t>(B.pts.size() - 1, 3)] - j.pos;
                        const bool leftOfPlus = t.x * out.y - t.y * out.x > 0;
                        const double bay = P_.turnBayLength + P_.turnBayTaper, st = 12.0;
                        if (leftOfPlus && j.otherStation > bay + st)
                            R.xs.add(0, Lane::span(LaneKind::Bay, R.xs.laneWidth(), j.otherStation - st - bay, j.otherStation, P_.turnBayTaper, 0));
                        if (!leftOfPlus && j.otherStation + bay + st < L)
                            R.xs.add(1, Lane::span(LaneKind::Bay, R.xs.laneWidth(), j.otherStation, j.otherStation + st + bay, 0, P_.turnBayTaper));
                    }
                }
            std::sort(cons.begin(), cons.end(), [](const ProfileConstraint& a, const ProfileConstraint& b) { return a.s < b.s; });
            applyProfile(P_, T_, R, cons, decks);
            underRoads(e);
            dirtRoad(e);
            R.finalized = true;
            // Settled bridges this one may pass under: their records again,
            // now with its own level.
            refreshUnderOver(R);
            unmetConstraints_ += R.profile.unmetConstraints;
            if (R.profile.unmetConstraints && std::getenv("RG_DEBUG")) {
                if (FILE* f = std::fopen(std::getenv("RG_DEBUG"), "w")) {
                    const RouteStyle& S = P_.style[R.roadClass];
                    std::fprintf(f, "%zu %.6f %.6f %.3f %.3f %.3f %.3f %.3f\n", R.terrainZ.size(), R.step, S.maxGrade, S.smoothing,
                                 S.designSpeed, S.profileTolerance, T_.waterLevel, S.bridgeHeight);
                    for (float z : R.terrainZ) std::fprintf(f, "%.4f\n", z);
                    std::fprintf(f, "%zu\n", cons.size());
                    for (const ProfileConstraint& c : cons) std::fprintf(f, "%.4f %.4f %.4f\n", c.s, c.zmin, c.zmax);
                    std::fclose(f);
                }
                std::printf("unmet on t%d (%lld,%lld)-(%lld,%lld) %s L=%.0f\n", R.key.tier, (long long)R.key.ax, (long long)R.key.ay,
                            (long long)R.key.bx, (long long)R.key.by, roadClassName(R.roadClass), L);
                for (const ProfileConstraint& c : cons) {
                    const double zc = R.profile.z(c.s);
                    std::printf("   s=%7.1f [%8.2f, %8.2f] got %8.2f %s\n", c.s, c.zmin, c.zmax, zc,
                                (zc < c.zmin - 0.05 || zc > c.zmax + 0.05) ? "<-- UNMET" : "");
                }
            }
            buildRuns(e);
            progress = true;
        }
    }
    buildIntersections();
}

// Intersections, once every leg's road is final (geometry uses final lanes).
void App::buildIntersections() {
    auto finalRoad = [&](const EdgeKey& k) -> const Road* {
        auto it = roadIndex_.find(k);
        return it != roadIndex_.end() && roads_[it->second].road.finalized ? &roads_[it->second].road : nullptr;
    };
    trumpetWaits_.clear();
    // Freeways decide their interchanges once final; diamonds get built as
    // soon as the crossroad is final too.
    for (const RoadEntry& e : roads_)
        if (e.road.roadClass == kFreeway && e.road.finalized && e.road.bounds.expanded(3000).overlaps(viewBox()))
        {
            for (int pid : decideInterchanges(e).plans)
                if (!diamondDone_.count(pid)) {
                    const CrossingPlan& c = plans_[pid];
                    if (finalRoad(c.key[0]) && finalRoad(c.key[1])) buildDiamond(pid);
                }
            for (const TrumpetSite& t : decideInterchanges(e).trumpets) {
                const uint64_t tk = hashCombine(EdgeKeyHash{}(e.road.key), hashCell(std::llround(t.town.x), std::llround(t.town.y), 0x7e));
                if (trumpetDone_.count(tk)) continue;
                const int r = buildTrumpet(roads_[roadIndex_.at(e.road.key)].road, t);
                if (r != 1) trumpetDone_.insert(tk);
            }
        }
    // Freeways splitting off freeways (shared corridors out of a hub).
    for (RoadEntry& e : roads_) {
        if (e.road.roadClass != kFreeway || !e.road.finalized || !e.road.bounds.expanded(3000).overlaps(viewBox())) continue;
        for (const Junction& j : e.road.junctions) {
            const uint64_t key = hashCombine(EdgeKeyHash{}(e.road.key), j.atStart ? 0xb1 : 0xb2);
            if (hubDone_.count(key)) continue;
            if (buildFreewayBranch(e.road, j) != 1) hubDone_.insert(key);
        }
    }
    // Freeway hubs: system interchanges.
    for (const Attractor& a : visibleAttractors_[1]) {
        const uint64_t hk = ((uint64_t)(uint32_t)a.cx << 32) | (uint32_t)a.cy;
        if (hubDone_.count(hk)) continue;
        if (buildHub(a) != 1) hubDone_.insert(hk);
    }
    // Ramps and links built just now: what passes under their bridges, and
    // the bridges they pass under (once per new ramp).
    for (size_t i = rampsSeen_; i < ramps_.size(); ++i) underOf(ramps_[i], nullptr), refreshUnderOver(ramps_[i]);
    for (size_t i = linksSeen_; i < links_.size(); ++i) underRoads(links_[i]), refreshUnderOver(links_[i].road);
    rampsSeen_ = ramps_.size(), linksSeen_ = links_.size();
    // Nodes: whatever regional attractors have roads loaded.
    for (const Attractor& a : visibleAttractors_[0]) {
        const uint64_t key = ((uint64_t)(uint32_t)a.cx << 32) | (uint32_t)a.cy;
        if (ixIndex_.count(key)) continue;
        const NodePlan& np = net_->nodePlan(a.cx, a.cy);
        if (!np.valid || np.family < kIxTee) continue;
        std::vector<IxLegInput> in;
        bool ok = true;
        for (const IxLeg& l : np.legs) {
            const Road* r = finalRoad(l.edge.key);
            if (!r) { ok = false; break; }
            const bool branched = [&] { for (const Junction& j : r->junctions) if (j.atStart == l.atStart) return true; return false; }();
            if (branched) continue;  // that leg left town on another road
            if (l.staggered && std::getenv("RG_DEBUG")) std::printf("stagger fallback at (%.0f,%.0f)\n", np.pos.x, np.pos.y);
            in.push_back({r, l.atStart ? 0.0 : r->align.length, l.atStart, l.major});
        }
        if (!ok) continue;
        for (const EdgeKey& k : np.freewayOver) if (!finalRoad(k)) ok = false;
        if (!ok) continue;
        IxFamily fam = np.family;
        IxControl ctl = np.control;
        // Legs that left on another road (or a staggered one that couldn't)
        // change the count: the family follows what actually arrives.
        if (fam == kIxTee || fam == kIxCross) fam = in.size() >= 4 ? kIxCross : kIxTee;
        if (in.size() < 3 && fam != kIxRoundabout) { fam = kIxJoint; }
        if (in.size() < 2) fam = kIxJoint;
        ixIndex_[key] = (int)intersections_.size();
        intersections_.push_back(buildIntersection(P_, np.pos, np.z, fam, ctl, np.ringRadius, np.ringWidth, in));
        intersections_.back().freewayOver = !np.freewayOver.empty();
        ++ixCount_[fam];
    }
    // Branch junctions: a T on the host road.
    for (const RoadEntry& e : roads_) {
        if (!e.road.finalized) continue;
        if (e.road.roadClass == kFreeway) continue;  // a freeway T / wye instead
        for (const Junction& j : e.road.junctions) {
            const uint64_t key = hashCombine(EdgeKeyHash{}(e.road.key), j.atStart ? 1 : 2) | (1ull << 63);
            if (ixIndex_.count(key)) continue;
            const Road* host = finalRoad(j.other);
            if (!host) continue;
            std::vector<IxLegInput> in = {{host, j.otherStation, true, true}, {host, j.otherStation, false, true},
                                          {&e.road, j.atStart ? 0.0 : e.road.align.length, j.atStart, false}};
            ixIndex_[key] = (int)intersections_.size();
            // (Signals: a highway branching off a highway half the time, a busy country road off one a third of it.)
            const double roll = unitFromHash(hashCombine(key, 0x5197));
            const bool sig = host->roadClass == kHighway && host->dirtAt(j.otherStation) < 0.5f &&
                             e.road.dirtAt(j.atStart ? 0.0 : e.road.align.length) < 0.5f &&
                             (e.road.roadClass == kHighway ? roll < P_.teeSignalChance
                                                           : e.road.roadClass == kCountry && e.road.importance >= P_.countryTeeImportance &&
                                                                 roll < P_.countryTeeSignalChance);
            Intersection ix = buildIntersection(P_, j.pos, host->profile.z(j.otherStation), kIxTee, sig ? kCtlSignals : kCtlStop, 0, 0, in);
            ix.branch = true;
            ix.dirt = host->dirtAt(j.otherStation) > 0.5f && e.road.dirtAt(j.atStart ? 0.0 : e.road.align.length) > 0.5f;
            intersections_.push_back(std::move(ix));
            ++ixCount_[kIxTee];
        }
    }
}

namespace {
constexpr double kInterchangeSpacing = 3000.0;
// Service interchanges keep this far from a freeway's ends (its hubs, whose
// system interchange ramps reach ~800 m out).
constexpr double kEndMargin = 1800.0;
constexpr double kDiamondGore = 420.0;
// Does polyline a come within d of polyline b (other than crossing over it)?
bool runsAlongside(const std::vector<V2>& a, const std::vector<V2>& b, double d) {
    Box bb;
    for (V2 q : b) bb.add(q);
    for (V2 p : a) {
        if (!bb.expanded(d).contains(p)) continue;
        for (size_t j = 0; j + 1 < b.size(); ++j) {
            const V2 u = b[j + 1] - b[j];
            const double t = std::clamp(dot(p - b[j], u) / std::max(1e-9, dot(u, u)), 0.0, 1.0);
            if (dist(p, b[j] + u * t) < d) return true;
        }
    }
    return false;
}
// Do two polylines cross anywhere outside a disc (the junction itself)?
bool crossesOutside(const std::vector<V2>& a, const std::vector<V2>& b, V2 c, double r) {
    auto seg = [](V2 p, V2 q, V2 u, V2 v) {
        auto cr = [](V2 a, V2 b, V2 c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); };
        const double d1 = cr(p, q, u), d2 = cr(p, q, v), d3 = cr(u, v, p), d4 = cr(u, v, q);
        return ((d1 > 0) != (d2 > 0)) && ((d3 > 0) != (d4 > 0));
    };
    Box bb;
    for (V2 q : b) bb.add(q);
    for (size_t i = 0; i + 1 < a.size(); ++i) {
        if (dist(a[i], c) < r && dist(a[i + 1], c) < r) continue;
        if (!bb.expanded(5).contains(a[i])) continue;
        for (size_t j = 0; j + 1 < b.size(); ++j) {
            if (dist(b[j], c) < r && dist(b[j + 1], c) < r) continue;
            if (seg(a[i], a[i + 1], b[j], b[j + 1])) return true;
        }
    }
    return false;
}
// Every crossing of a's samples with b's drawn part: (station on a, station on b).
std::vector<std::pair<double, double>> crossingsOf(const Road& a, const Road& b) {
    auto cr = [](V2 p, V2 q, V2 c) { return (q.x - p.x) * (c.y - p.y) - (q.y - p.y) * (c.x - p.x); };
    std::vector<std::pair<double, double>> out;
    if (!a.bounds.expanded(5).overlaps(b.bounds)) return out;
    const size_t j0 = (size_t)std::lround(b.cutStart / b.step);
    const size_t j1 = b.pts.size() - std::min(b.pts.size(), (size_t)std::lround(b.cutEnd / b.step));
    for (size_t i = 0; i + 1 < a.pts.size(); ++i)
        for (size_t j = j0; j + 1 < j1; ++j) {
            const V2 p = a.pts[i], q = a.pts[i + 1], u = b.pts[j], v = b.pts[j + 1];
            const double d1 = cr(p, q, u), d2 = cr(p, q, v), d3 = cr(u, v, p), d4 = cr(u, v, q);
            if (((d1 > 0) != (d2 > 0)) && ((d3 > 0) != (d4 > 0))) {
                const double t = d3 / (d3 - d4), w = d1 / (d1 - d2);
                out.push_back({(i + t) * a.step, (j + w) * b.step});
            }
        }
    return out;
}
V2 perpToward(V2 t, V2 want) {
    V2 h{-t.y, t.x};
    return dot(h, want) >= 0 ? h : h * -1.0;
}
}  // namespace

// Which service interchange sites this freeway gets: highway crossings
// first, then busier country roads, then nearby towns (trumpets), >= 3 km apart.
const FwDecision& App::decideInterchanges(const RoadEntry& FE) {
    const Road& F = FE.road;
    if (auto it = fwDecision_.find(F.key); it != fwDecision_.end()) return it->second;
    struct Cand { int rank; float imp; double s; int pid; V2 town{}; };
    std::vector<Cand> cands;
    const double L = F.align.length;
    auto ground = [&](double s) {
        const size_t i = std::min(F.kind.size() - 1, (size_t)std::lround(std::clamp(s, 0.0, L) / F.step));
        return F.kind[i] == kGround;
    };
    // Freeways branching off this one (a system interchange there): keep
    // clear of those points as of its ends.
    std::vector<double> branchAt;
    for (const RoadEntry& e : roads_)
        if (e.road.roadClass == kFreeway)
            for (const Junction& j : e.road.junctions)
                if (j.other == F.key) branchAt.push_back(j.otherStation);
    auto nearBranch = [&](double s) {
        for (double b : branchAt)
            if (std::abs(s - b) < kEndMargin) return true;
        return false;
    };
    for (int pid : FE.plans) {
        const CrossingPlan& c = plans_[pid];
        const int k = c.key[0] == F.key ? 0 : 1;
        const Road& X = roads_[roadIndex_.at(c.key[1 - k])].road;
        if (X.roadClass == kFreeway || c.angleDeg < 45.0f) continue;
        if (X.roadClass == kCountry && X.importance < 0.25f) continue;
        const double s = c.station[k];
        if (s < kEndMargin || s > L - kEndMargin || nearBranch(s)) continue;
        // The ramp terminals need crossroad either side (not just its end at a town).
        if (c.station[1 - k] < 350 || c.station[1 - k] > X.align.length - 350) {
            if (std::getenv("RG_DEBUG")) std::printf("crossing at (%.0f,%.0f): too near the crossroad's end (%.0f of %.0f)\n", c.pos.x, c.pos.y, c.station[1 - k], X.align.length);
            continue;
        }
        bool ok = true;
        for (double d : {-kDiamondGore - 320, -kDiamondGore, kDiamondGore, kDiamondGore + 320}) ok &= ground(s + d);
        if (!ok) continue;
        cands.push_back({X.roadClass == kHighway ? 1 : 2, X.importance, s, pid});
    }
    // Towns near the freeway without a road to it: a spur ending in a trumpet.
    {
        const Box nb = F.bounds.expanded(5000);
        const double cs = P_.cellSize;
        for (int64_t cx = (int64_t)std::floor(nb.lo.x / cs); cx <= (int64_t)std::floor(nb.hi.x / cs); ++cx)
            for (int64_t cy = (int64_t)std::floor(nb.lo.y / cs); cy <= (int64_t)std::floor(nb.hi.y / cs); ++cy) {
                const Attractor& a = net_->attractor(0, cx, cy);
                if (!a.valid || dist(a.pos, F.nodeA) < 1 || dist(a.pos, F.nodeB) < 1) continue;
                const NodePlan& np = net_->nodePlan(cx, cy);
                if (!np.valid || np.legs.empty() || !np.freewayOver.empty()) continue;
                bool fwLeg = false;
                for (const IxLeg& l : np.legs) fwLeg |= l.edge.roadClass == kFreeway;
                if (fwLeg) continue;
                const double s = nearestStation(F, a.pos);
                const double d = dist(F.align.at(s).p, a.pos);
                if (d < 1500 || d > 4500 || s < kEndMargin || s > L - kEndMargin || nearBranch(s)) continue;
                bool ok = true;
                for (double dd : {-900.0, -450.0, 0.0, 450.0, 900.0}) ok &= ground(s + dd);
                if (ok) cands.push_back({3, a.importance, s, -2, a.pos});
            }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.rank != b.rank) return a.rank < b.rank;
        if (a.imp != b.imp) return a.imp > b.imp;
        return a.s < b.s;
    });
    FwDecision d;
    std::vector<double> taken;
    for (const Cand& c : cands) {
        bool clear = true;
        for (double t : taken) clear &= std::abs(t - c.s) >= kInterchangeSpacing;
        if (!clear) continue;
        taken.push_back(c.s);
        if (c.pid >= 0) d.plans.push_back(c.pid);
        else d.trumpets.push_back({c.town, c.imp, c.s});
    }
    return fwDecision_.emplace(F.key, std::move(d)).first->second;
}

// Adds the aux lane to the freeway and builds the ramp; undoes the lane if
// the ramp doesn't work out.
bool App::attachRamp(FwView& /*F (rq.fw)*/, const RampRequest& rq, const Road*& out) {
    Road r;
    if (!attachRampTo(P_, T_, rq, (int)ramps_.size(), r)) return false;
    ramps_.push_back(std::move(r));
    out = &ramps_.back();
    return true;
}

// Loop on-ramp for a parclo side: leaves the crossroad heading back
// upstream, turns ~180 deg toward the freeway and merges ahead of the
// crossroad. The terminal's distance along the crossroad (sT, in/out) is
// solved so the loop lands on the acceleration lane.
const Road* App::attachLoopOn(FwView& F, int side, const Road& X, double sx, double sinA, V2 lat, double& sT) {
    const bool dbg = std::getenv("RG_DEBUG") != nullptr;
    auto fail = [&](const char* why) -> const Road* {
        if (dbg) std::printf("loop fail: %s\n", why);
        return nullptr;
    };
    constexpr double kR = 52.0, kLs = 35.0, kL0 = 75.0;
    const double sgX = sT > sx ? 1.0 : -1.0;  // which way along X is our side
    double dT = std::abs(sT - sx);
    // Where the loop comes out along the freeway (refined each pass): it
    // must come out heading along the lanes' edge there.
    double sAim = -1;
    auto edgeDir = [&](double c) {
        double z;
        const double c0 = std::clamp(c - 15.0, 0.0, F.length()), c1 = std::clamp(c + 15.0, 0.0, F.length());
        const Pose p0 = F.at(c0), p1 = F.at(c1);
        const V2 e0 = p0.p + V2{-std::sin(p0.heading), std::cos(p0.heading)} * F.laneEdge(side, c0, z);
        const V2 e1 = p1.p + V2{-std::sin(p1.heading), std::cos(p1.heading)} * F.laneEdge(side, c1, z);
        return normalize(e1 - e0) * (side == 1 ? -1.0 : 1.0);
    };
    auto build = [&](double d, PathBuilder& pb, double& sEnd) -> bool {
        const double s = sx + sgX * d;
        if (s < 80 || s > X.align.length - 80) return false;
        const Pose xp = X.align.at(s);
        const V2 tau = edgeDir(sAim >= 0 ? sAim : F.nearest(xp.p));
        const V2 tx{std::cos(xp.heading), std::sin(xp.heading)};
        const V2 up = perpToward(tx, tau) * -1.0;  // leave heading back upstream
        pb = PathBuilder(xp.p, std::atan2(up.y, up.x));
        pb.line(kL0);
        // turn toward the freeway until heading along tau
        double delta = std::atan2(tau.y, tau.x) - pb.h;
        const double sgn = (up.x * (-lat.y) - up.y * (-lat.x)) > 0 ? 1.0 : -1.0;  // toward -lat
        while (sgn * delta <= 0) delta += sgn * 2 * M_PI;
        while (sgn * delta > 2 * M_PI) delta -= sgn * 2 * M_PI;
        if (std::abs(delta) < 2.4 || std::abs(delta) > 3.9) return false;
        pb.turn(delta, kR, kLs);
        sEnd = F.nearest(pb.p);
        return true;
    };
    PathBuilder pb({0, 0}, 0);
    double sEnd = 0;
    bool ok = false;
    for (int it = 0; it < 10; ++it) {
        if (!build(dT, pb, sEnd)) return fail("build");
        V2 g;
        F.gore(side, sEnd, g);
        // The lanes' edge (once the aux lane is there), plus a little: the
        // loop comes out just clear of it and eases in to the merge.
        const double target = std::abs(dot(g - F.at(sEnd).p, lat)) + F.laneWidth() + 0.6;
        const double err = dot(pb.p - F.at(sEnd).p, lat) - target;
        const bool aimed = sAim >= 0 && std::abs(sAim - sEnd) < 5.0;
        sAim = sEnd;
        if (std::abs(err) < 0.25 && aimed) { ok = true; break; }
        dT -= err / sinA;
        if (dT < 40) return fail("dT<40");
    }
    if (!ok) return fail("no converge");
    sT = sx + sgX * dT;
    // Merge 30 m on, then the acceleration lane runs on past the crossroad.
    const double dirS = side == 0 ? 1.0 : -1.0;
    const double sG = sEnd + dirS * 30.0;
    // The merge must come before the crossroad passes over the freeway.
    if (dirS * (F.nearest(X.align.at(sx).p) - sG) < 25.0) return fail("merge past crossroad");
    RampRequest rq{&F, side, sG, true, {}, {}, 0, 25, {}};
    const size_t m = F.mark();
    addAuxFor(F, rq);
    V2 G;
    F.gore(side, sG, G);
    const AlignmentStyle st{40, 45, 120, 0.5, 60, 2, 0.08};
    pb.fitTo({G}, 10.0, st, false);
    const Pose xp = X.align.at(sT);
    const double zT = X.profile.z(sT);
    bool good = false;
    auto lcons = rampConstraints(F, side, sG, true, pb.al.length, zT, 25);
    for (const ProfileConstraint& pc : parallelConstraints(F, side, true, pb.al)) lcons.push_back(pc);
    Road r = finishRamp(P_, T_, pb.al, EdgeKey{7, (int64_t)ramps_.size(), 1, (int64_t)side, 1}, false, lcons, {}, 0.07, good);
    if (good && crossesOutside(r.pts, X.pts, xp.p, 30.0)) good = false;
    if (good) {  // stays on solid ground (no loop over a lake)
        for (uint8_t k : r.kind) good &= k == kGround;
    }
    if (!good) {
        F.undoTo(m);
        return fail("ramp");
    }
    F.seat(r, 1, side, sG);
    ramps_.push_back(std::move(r));
    return &ramps_.back();
}

// Every crossing of `r` with `o` clears it by a grade separation.
// Separated by enough to bridge, the upper one's deck (if it isn't already
// one there) is queued in `decks` to be lengthened across: an overpass
// spanning a ramp beside the freeway as well, or a ramp on a short bridge.
bool App::passesOver(const Road& r, const Road& o, std::vector<DeckExt>* decks) const {
    const auto xs = crossingsOf(r, o);
    if (xs.empty()) return false;
    for (auto [sa, sb] : xs) {
        const double dz = r.profile.z(sa) - o.profile.z(sb);
        if (std::abs(dz) < P_.gradeSeparation - 1.5) return false;
        const bool rUp = dz > 0;
        const Road& up = rUp ? r : o;
        const Road& lo = rUp ? o : r;
        const double s = rUp ? sa : sb;
        const double half = std::max(6.0, (double)lo.nominalWidth * 0.5) + 4.0;
        if (decks) decks->push_back({&up, s - half, s + half});
    }
    return true;
}

// The check every interchange's ramps pass before they're kept: `made`
// (just built) against each other and against every road, ramp and link.
// Wherever two cross in plan, one must pass at least gradeSeparation - 1.5 m
// over the other (that stretch of the upper becomes a deck, added to
// `decks`), except where ramps fork from one another (within forkR of a
// point in `forks`, or glancing, under 12 deg, within 250 m of both ramps'
// ends) and within 30 m of a ramp's ends (where it meets its roads). And no pier of a ramp's bridges may stand on whatever passes
// under it. Returns what's wrong (and where), or nullptr.
const char* App::rampProblem(const std::vector<const Road*>& made, const std::vector<V2>& forks, double forkR,
                             std::vector<DeckExt>& decks, V2* at) {
    const double need = P_.gradeSeparation - 1.5;
    const size_t d0 = decks.size();
    auto crosses = [&](const Road& a, const Road& o, bool oRamp) -> bool {
        if (!a.bounds.expanded(5).overlaps(o.bounds)) return false;
        for (auto [sa, sb] : crossingsOf(a, o)) {
            if (sa < 30 || sa > a.align.length - 30 || (oRamp && (sb < 30 || sb > o.align.length - 30))) continue;
            const Pose pa = a.align.at(sa);
            const V2 p = pa.p;
            bool fork = false;
            for (V2 f : forks) fork |= dist(p, f) < forkR;
            if (fork) continue;
            // Two ramps leaving the same stem end side by side (their lane
            // edges, which the lines are, start together and may touch at a
            // glancing angle): part of the fork.
            if (oRamp && (sa < 250 || sa > a.align.length - 250) && (sb < 250 || sb > o.align.length - 250) &&
                std::abs(std::sin(pa.heading - o.align.at(sb).heading)) < std::sin(12 * M_PI / 180))
                continue;
            // The gap between the surfaces, least over the lower one's paving
            // (its banking and grade; the upper's stretch across it).
            const double dz0 = a.profile.z(sa) - o.profile.z(sb);
            const Road& Up = dz0 > 0 ? a : o;
            const Road& Lo = dz0 > 0 ? o : a;
            const double sUp = dz0 > 0 ? sa : sb, sLo = dz0 > 0 ? sb : sa;
            const Pose pu = Up.align.at(sUp), pl = Lo.align.at(sLo);
            const V2 tU{std::cos(pu.heading), std::sin(pu.heading)}, tL{std::cos(pl.heading), std::sin(pl.heading)};
            const double halfLo = std::max(Lo.xs.pavedEdge(0, sLo), Lo.xs.pavedEdge(1, sLo));
            const double reach = std::min(400.0, (halfLo + 1.0) / std::max(0.05, std::abs(tU.x * tL.y - tU.y * tL.x)));
            double dz = std::abs(dz0);
            for (double ds = -reach; ds <= reach + 1e-6; ds += 4.0) {
                const double su = std::clamp(sUp + ds, 0.0, Up.align.length);
                const V2 q = Up.align.at(su).p;
                const double sl = std::clamp(sLo + dot(q - pl.p, tL), 0.0, Lo.align.length);
                const Sta ql = staAt(Lo, sl);
                const double lat = dot(q - ql.p, ql.n);
                if (std::abs(lat) > halfLo) continue;
                dz = std::min(dz, Up.profile.z(su) - (ql.z - ql.bank * lat));
            }
            if (dz < need) {
                if (at) *at = p;
                return true;
            }
            const double half = std::max(std::max(6.0, (double)Lo.nominalWidth * 0.5) + 4.0, reach + 4.0);  // (skewed: longer)
            decks.push_back({&Up, sUp - half, sUp + half});
        }
        return false;
    };
    for (size_t i = 0; i < made.size(); ++i) {
        const Road& a = *made[i];
        for (size_t j = i + 1; j < made.size(); ++j)
            if (crosses(a, *made[j], true)) return "two of its ramps cross at grade";
        for (const Road& o : ramps_) {
            bool mine = false;
            for (const Road* m : made) mine |= m == &o;
            if (!mine && crosses(a, o, true)) return "a ramp crosses another ramp at grade";
        }
        for (const RoadEntry& e : roads_)
            if (e.road.finalized && crosses(a, e.road, false)) return "a ramp crosses a road at grade";
        for (const RoadEntry& e : links_)
            if (crosses(a, e.road, true)) return "a ramp crosses a link at grade";
    }
    // Piers: each ramp with a bridge, its decks as they'll be, what passes under.
    for (const Road* a : made) {
        Road c = *a;
        for (size_t k = d0; k < decks.size(); ++k)
            if (decks[k].road == a)
                for (size_t i = 0; i < c.kind.size(); ++i)
                    if (const double s = i * c.step; s >= decks[k].s0 && s <= decks[k].s1) c.kind[i] = kBridge;
        const std::vector<BridgeRun> runs = bridgeRuns(c);
        if (runs.empty()) continue;
        underOf(c, nullptr);
        for (const BridgeRun& b : runs) {
            const BridgeShape sh = bridgeShape(c, T_, b);
            for (double sp : sh.piers)
                for (const Road::Under& u : c.under)
                    if (sp + 0.5 * sh.tp > u.s0 && sp - 0.5 * sh.tp < u.s1) {
                        if (at) *at = c.align.at(sp).p;
                        return "a ramp's pier stands on a road below";
                    }
        }
    }
    return nullptr;
}

void App::applyDecks(const std::vector<DeckExt>& decks) {
    for (const DeckExt& d : decks) {
        Road& r = const_cast<Road&>(*d.road);
        bool changed = false;
        for (size_t i = 0; i < r.kind.size(); ++i) {
            const double s = i * r.step;
            if (s >= d.s0 && s <= d.s1 && r.kind[i] != kBridge) {
                r.kind[i] = kBridge;
                changed = true;
            }
        }
        if (changed)
            for (RoadEntry& e : roads_)
                if (&e.road == &r) buildRuns(e);
    }
}

// A ramp that crosses the freeway it leaves or joins on a bridge (and over
// any lesser road in its way).
const Road* App::bridgeRamp(FwView& F, const Alignment& al, int side, bool on, double sGore, double zTerm,
                            const std::vector<ProfileConstraint>& extra, const std::vector<const Road*>& over) {
    const bool dbg = std::getenv("RG_DEBUG") != nullptr;
    if (!F.ground(sGore)) return nullptr;  // no gore on a bridge or in a tunnel
    bool good = false;
    const int id = (int)ramps_.size();
    auto cons = rampConstraints(F, side, sGore, on, al.length, zTerm, 40);
    cons.insert(cons.end(), extra.begin(), extra.end());
    for (const ProfileConstraint& pc : parallelConstraints(F, side, on, al)) cons.push_back(pc);
    Road probe = finishRamp(P_, T_, al, EdgeKey{7, id, on, side, 2}, false, cons, {}, 0.07, good);
    const double sc = firstCrossing(probe, F.pts());
    if (sc < 0) return nullptr;
    const double sf = F.nearest(al.at(sc).p);
    const double zOver = F.z(sf) + P_.gradeSeparation;
    // Span along the ramp: wider the more skewed the crossing.
    const double sinX = std::abs(std::sin(al.at(sc).heading - F.at(sf).heading));
    const double span = std::min(400.0, (F.halfWidth(sf) + 8.0) / std::max(0.2, sinX));
    // Clearance is a minimum only: a ramp well above the freeway just
    // bridges higher.
    cons.push_back({sc, zOver, zOver + 40.0, false});
    cons.push_back({std::max(0.0, sc - span), zOver - 0.4, zOver + 40.0, false});
    cons.push_back({std::min(al.length, sc + span), zOver - 0.4, zOver + 40.0, false});
    // ... and wherever it's over the freeway's paving, clear of its surface
    // there (its banking and grade, not just the centre line's level).
    for (double s = std::max(0.0, sc - span); s <= std::min(al.length, sc + span); s += 5.0) {
        const V2 p = al.at(s).p;
        const double cf = F.nearest(p);
        if (dist(p, F.at(cf).p) > F.halfWidth(cf) + 1.0) continue;
        double z0, z1;
        F.laneEdge(0, cf, z0), F.laneEdge(1, cf, z1);
        const double top = std::max({F.z(cf), z0, z1}) + P_.gradeSeparation;
        cons.push_back({s, top - 0.4, top + 40.0, false});
    }
    // Other roads in the way: bridge over them (not freeways: those would
    // need a proper system ramp).
    std::vector<std::pair<double, double>> decks = {{sc - span, sc + span}};
    std::vector<const Road*> obstacles = over;
    for (const RoadEntry& e : roads_)
        if (!F.contains(&e.road) && e.road.roadClass != kFreeway) obstacles.push_back(&e.road);
    for (const Road* ob : obstacles) {
        for (auto [sa, sb] : crossingsOf(probe, *ob)) {
            const double zo = ob->profile.z(sb) + P_.gradeSeparation;
            const double sp2 = std::max(6.0, (double)ob->nominalWidth * 0.5) + 8.0;
            cons.push_back({sa, zo, zo + 40.0, false});
            cons.push_back({std::max(0.0, sa - sp2), zo - 0.4, zo + 40.0, false});
            cons.push_back({std::min(al.length, sa + sp2), zo - 0.4, zo + 40.0, false});
            decks.push_back({sa - sp2, sa + sp2});
        }
    }
    Road r = finishRamp(P_, T_, al, EdgeKey{7, id, on, side, 2}, false, cons, decks, 0.07, good);
    if (!good) {
        if (dbg) std::printf("  bridge ramp unmet=%d grade=%.3f (L=%.0f crossing at %.0f)\n", r.profile.unmetConstraints, r.maxGrade, al.length, sc);
        return nullptr;
    }
    F.seat(r, on ? 1 : 0, side, sGore);
    ramps_.push_back(std::move(r));
    return &ramps_.back();
}

// A road's drawn geometry (without a cut-back end).
static std::vector<V2> visiblePts(const Road& r) {
    const size_t i0 = (size_t)std::lround(r.cutStart / r.step);
    const size_t n = r.pts.size() - std::min(r.pts.size(), (size_t)std::lround(r.cutEnd / r.step));
    if (i0 + 1 >= n) return {};
    return std::vector<V2>(r.pts.begin() + i0, r.pts.begin() + n);
}

// Spur search: a two-lane road T-ing off one of a town's roads and ending at
// `end`, arriving heading -u. Tries each town road, a few branch points along
// it; the first that crosses nothing and fits a profile wins.
bool App::findSpur(V2 town, V2 end, V2 u, double zEnd, const EdgeKey& key, Road& spur, const Road*& host, double& hostS,
                   int& tries) {
    struct HostEnd { const Road* r; int end; };
    std::vector<HostEnd> hosts;
    for (const RoadEntry& e : roads_) {
        const Road& r = e.road;
        if (r.roadClass == kFreeway || r.pts.empty()) continue;
        for (int k = 0; k < 2; ++k)
            if (dist(r.align.at(k == 0 ? 0.0 : r.align.length).p, town) < 5) hosts.push_back({&r, k});
    }
    const AlignmentStyle spurSt{80, 230, 420, 0.5, 110, 8, 0.08};
    for (const HostEnd& he : hosts) {
        const Road& r = *he.r;
        for (double d : {350.0, 700.0, 1100.0, 1500.0}) {
            if (d > 0.45 * r.align.length) continue;
            const double hs = he.end == 0 ? d : r.align.length - d;
            const size_t i = std::min(r.kind.size() - 1, (size_t)std::lround(hs / r.step));
            if (r.kind[i] != kGround || std::abs(r.profile.grade(hs)) > 0.04) continue;
            const Pose hpc = r.align.at(hs);
            const V2 ht{std::cos(hpc.heading), std::sin(hpc.heading)};
            const V2 perp = perpToward(ht, end - hpc.p);
            if (dot(perp, u) > 0.2) continue;  // must head toward the end, not away
            Alignment al = fitAlignment({hpc.p, hpc.p + perp * 120.0, end + u * 220.0, end}, spurSt, true, true);
            if (al.length > 6500) continue;
            std::vector<V2> pts;
            for (double t = 0; t < al.length; t += 10) pts.push_back(al.at(t).p);
            pts.push_back(al.at(al.length).p);
            Box bb;
            for (V2 q : pts) bb.add(q);
            bool clash = false;
            for (const RoadEntry& e : roads_)
                if (!clash && e.road.bounds.overlaps(bb))
                    clash = crossesOutside(pts, e.road.pts, hpc.p, 30.0);
            // (Not checked against other interchanges' ramps: which of those
            // exist yet depends on load order, and sites are >= 3 km apart.)
            if (clash) continue;
            if (++tries > 12) return false;
            const double zQ = r.profile.z(hs);
            const double Ls = al.length;
            bool ok = false;
            Road sp = finishRamp(P_, T_, al, key, true,
                                 {{0, zQ - 0.05, zQ + 0.05, false}, {30, zQ - 0.6, zQ + 0.6},
                                  {Ls - 40, zEnd - 0.4, zEnd + 0.4}, {Ls, zEnd - 0.05, zEnd + 0.05, false}},
                                 {}, 0.065, ok);
            if (!ok) continue;
            spur = std::move(sp);
            host = &r;
            hostS = hs;
            return true;
        }
    }
    return false;
}

bool App::readyAround(const Box& area) {
    bool ready = true;
    for (const Edge& e : net_->edgesReaching(area, 50.0)) {
        auto it = roadIndex_.find(e.key);
        if (it == roadIndex_.end() || !roads_[it->second].road.finalized) {
            trumpetWaits_.push_back(e);
            ready = false;
        }
    }
    return ready;
}

// A town near a freeway gets a spur: a T off one of its roads, running to a
// trumpet 330 m from the freeway.
int App::buildTrumpet(Road& Froad, const TrumpetSite& site) {
    FwView F = FwView::single(Froad);
    linkBeyond(F);
    return buildTrumpet(F, site);
}

int App::buildTrumpet(FwView& F, const TrumpetSite& site) {
    const bool dbg = std::getenv("RG_DEBUG") != nullptr;
    auto fail = [&](const char* why) {
        if (dbg) std::printf("trumpet fail at (%.0f,%.0f): %s\n", site.town.x, site.town.y, why);
        return 2;
    };
    {
        Box area;
        area.add(site.town);
        area.add(F.at(site.s).p);
        if (!readyAround(area.expanded(1800))) return 1;
    }
    const TrumpetShape shape{330.0, 470.0, 130.0, 55.0};
    int tries = 0;
    for (double dS : {0.0, 600.0, -600.0, 1200.0, -1200.0}) {
        const double s = site.s + dS;
        if (s < kEndMargin || s > F.length() - kEndMargin) continue;
        bool gnd = true;
        for (double dd : {-900.0, -450.0, 0.0, 450.0, 900.0}) gnd &= F.ground(s + dd);
        if (!gnd) continue;
        const Pose fp = F.at(s);
        const V2 tc{std::cos(fp.heading), std::sin(fp.heading)}, nc{-tc.y, tc.x};
        const V2 u = dot(site.town - fp.p, nc) > 0 ? nc : nc * -1.0;
        const V2 Fp = fp.p + u * shape.stem;
        const double fz = F.z(s);
        const double zF = std::clamp(T_.height(Fp), fz + 1.0, fz + 6.0);
        Road spur;
        const Road* host = nullptr;
        double hostS = 0;
        if (!findSpur(site.town, Fp, u, zF, EdgeKey{8, std::llround(site.town.x), std::llround(site.town.y), 0, 0}, spur, host,
                      hostS, tries)) {
            if (tries > 12) break;
            continue;
        }
        spur.importance = site.importance * 0.6f;
        const size_t rampsBefore = ramps_.size();
        std::vector<const Road*> made;
        // The stem has two lanes each way at its end, one per ramp (the
        // near ramps on the outer lanes).
        const double slw = spur.xs.laneWidth();
        if (!buildTrumpetRamps(F, s, Fp, u, zF, {slw, 0}, {slw, 0}, shape, &spur, made)) {
            while (ramps_.size() > rampsBefore) ramps_.pop_back();
            continue;
        }
        {
            // Its second lane each way: opening before the split (outbound),
            // dropping after the merge (inbound).
            const double L = spur.align.length, taper = std::min(90.0, 0.2 * L), run = std::min(150.0, 0.25 * L);
            for (int side = 0; side < 2; ++side) spur.xs.add(side, Lane::span(LaneKind::Aux, (float)slw, L - run - taper, L, taper, 0));
        }
        ramps_.push_back(std::move(spur));
        const Road* sp = &ramps_.back();
        seatRamps(made, *sp, sp->align.length);
        const double zQ = host->profile.z(hostS);
        std::vector<IxLegInput> in = {{host, hostS, true, true, 0}, {host, hostS, false, true, 0}, {sp, 0.0, true, false, 0}};
        intersections_.push_back(buildIntersection(P_, host->align.at(hostS).p, zQ, kIxTee, kCtlStop, 0, 0, in));
        ++ixCount_[kIxTee];
        ++trumpets_;
        sites_.push_back({Fp, "trumpet"});
        return 0;
    }
    return fail(tries ? "no spur fits" : "every spur crosses a road");
}

// The four trumpet ramps, for a stem ending at Fp and leaving it heading u
// (away from the freeway). The two near movements are direct ramps; the far
// carriageway's exit is a 270 deg loop and the entry a semi-direct ramp
// wrapped round it, the pair crossing the freeway side by side on one
// bridge. inOff / outOff: lateral offsets of the {near, far} ramps' lanes
// from the stem centreline (a divided stem puts them on its carriageways).
// approach: when the real stem doesn't come in square, centreline points
// from just beyond Fp out to the stem's (cut) end, where the ramps then end
// at level zEnd; Fp is then a virtual, square stem end.
bool App::buildTrumpetRamps(FwView& F, double sF, V2 Fp, V2 u, double zF, std::array<double, 2> inOff,
                            std::array<double, 2> outOff, const TrumpetShape& sh, const Road* spur,
                            std::vector<const Road*>& made, const std::vector<V2>& approach, double zEnd, bool nearOnly) {
    const bool dbg = std::getenv("RG_DEBUG") != nullptr;
    const size_t m0 = F.mark();
    const size_t rampsBefore = ramps_.size();
    auto undo = [&](const char* why) {
        if (dbg) std::printf("  trumpet ramps fail: %s\n", why);
        F.undoTo(m0);
        while (ramps_.size() > rampsBefore) ramps_.pop_back();
        made.clear();
        return false;
    };
    const Pose fp = F.at(sF);
    const V2 tauFw{std::cos(fp.heading), std::sin(fp.heading)}, nFw{-tauFw.y, tauFw.x};
    const V2 uN = dot(Fp - fp.p, nFw) > 0 ? nFw : nFw * -1.0;  // freeway normal, stem side
    const int nearSide = dot(uN, nFw) > 0 ? 1 : 0, farSide = 1 - nearSide;
    const double dirN = nearSide == 0 ? 1.0 : -1.0, dirF = -dirN;
    const V2 tauF = tauFw * dirF;
    const V2 rU{u.y, -u.x};  // right of u
    const V2 inNear = Fp + rU * inOff[0], inFar = Fp + rU * inOff[1];
    const V2 outNear = Fp - rU * outOff[0], outFar = Fp - rU * outOff[1];
    const double hw = F.halfWidth(sF);
    // A lane's line along the approach, outward from Fp (+off: lanes leaving
    // the freeway, on the right of the outward direction).
    auto laneLine = [&](double off) {
        std::vector<V2> out;
        for (size_t i = 0; i < approach.size(); ++i) {
            const V2 a = i == 0 ? Fp : approach[i - 1];
            const V2 b = i + 1 < approach.size() ? approach[i + 1] : approach[i];
            V2 d = b - a;
            if (i + 1 == approach.size()) d = approach[i] - a;
            const double l = std::max(1e-6, std::sqrt(dot(d, d)));
            d = d * (1.0 / l);
            out.push_back(approach[i] + V2{d.y, -d.x} * off);
        }
        return out;
    };
    auto reversed = [](std::vector<V2> v) { std::reverse(v.begin(), v.end()); return v; };
    const bool appr = !approach.empty();
    const double zTerm = appr ? zEnd : zF;

    // Near carriageway: two direct ramps, sharing the stem's last stretch.
    const Road *nOff = nullptr, *nOn = nullptr;
    {
        RampRequest a{&F, nearSide, sF - dirN * sh.nearGore, false, inNear, inNear - u * sh.share, zTerm, 40, {}};
        RampRequest b{&F, nearSide, sF + dirN * sh.nearGore, true, outNear, outNear - u * sh.share, zTerm, 40, {}};
        if (appr) {
            std::vector<V2> la = laneLine(inOff[0]), lb = laneLine(-outOff[0]);
            a.terminal = la.back();
            la.pop_back();
            a.via = {inNear - u * sh.share, inNear};
            a.via.insert(a.via.end(), la.begin(), la.end());
            b.terminal = lb.back();
            lb.pop_back();
            b.via = reversed(lb);
            b.via.push_back(outNear);
            b.via.push_back(outNear - u * sh.share);
        }
        if (!attachRamp(F, a, nOff)) return undo("near off");
        if (!attachRamp(F, b, nOn)) return undo("near on");
    }
    if (nearOnly) {  // half an interchange: only the movements on the stem's side
        std::vector<DeckExt> decks;
        for (const Road* rr : {nOff, nOn})
            for (const RoadEntry& e : roads_)
                if (!F.contains(&e.road) && e.road.bounds.overlaps(rr->bounds) &&
                    crossesOutside(rr->pts, visiblePts(e.road), Fp, appr ? 1.0 : sh.share) && !passesOver(*rr, e.road, &decks))
                    return undo("near ramp crosses a road");
        for (const Road* rr : {nOff, nOn})
            for (size_t q = 0; q < rampsBefore; ++q)
                if (ramps_[q].bounds.overlaps(rr->bounds) &&
                    ((crossesOutside(rr->pts, ramps_[q].pts, Fp, 1.0) && !passesOver(*rr, ramps_[q], &decks)) || runsAlongside(rr->pts, ramps_[q].pts, 6.0)))
                    return undo("near ramp crosses another interchange's ramp");
        {
            std::vector<V2> forks{Fp};
            if (appr) forks.push_back(approach.back());
            if (const char* why = rampProblem({nOff, nOn}, forks, 30.0, decks)) return undo(why);
        }
        applyDecks(decks);
        made = {nOff, nOn};
        return true;
    }

    // Far exit: a 270 deg loop, its gore placed so the loop comes out on the
    // line of its stem lane.
    double s3 = sF + dirF * sh.loopR;
    PathBuilder loop({0, 0}, 0);
    const double turnSg = (tauF.x * (-uN.y) - tauF.y * (-uN.x)) > 0 ? 1.0 : -1.0;  // turning toward -uN
    auto buildLoop = [&](double s, bool withAux) {
        V2 G;
        const double lat = F.gore(farSide, s, G);
        if (!withAux) G = G + nFw * (lat >= 0 ? F.laneWidth() : -F.laneWidth());
        // Out along the lanes' edge (clear of it however the median runs).
        const V2 ld = leadDir(F, farSide, s, false, G, 40.0 + 40.0);
        PathBuilder pb(G, std::atan2(ld.y, ld.x));
        pb.line(40);
        // turn through 270 deg give or take the stem's skew
        double delta = std::atan2(u.y, u.x) - pb.h;
        while (turnSg * delta <= 0) delta += turnSg * 2 * M_PI;
        while (turnSg * delta > 2 * M_PI) delta -= turnSg * 2 * M_PI;
        pb.turn(delta, sh.loopR, 40);
        return pb;
    };
    for (int it = 0; it < 5; ++it) {
        loop = buildLoop(s3, false);
        const double off = dot(loop.p - inFar, rU);  // sideways from the stem lane line
        if (std::abs(off) < 0.3) break;
        s3 -= dirF * off / std::max(0.3, std::abs(dot(tauF, rU))) * (dot(tauF, rU) >= 0 ? 1.0 : -1.0);
    }
    const RampRequest loopRq{&F, farSide, s3, false, {}, {}, 0, 40, {}};
    addAuxFor(F, loopRq);
    loop = buildLoop(s3, true);
    const AlignmentStyle rampSt{50, 60, 160, 0.5, 70, 2, 0.08};
    {
        std::vector<V2> tail = {inFar - u * sh.share, inFar};
        if (appr) {
            const auto l = laneLine(inOff[1]);
            tail.insert(tail.end(), l.begin(), l.end());
        }
        loop.fitTo(tail, 30.0, rampSt, true);
    }

    // Far entry: down the stem beside the loop, round the outside of it, and
    // onto the far carriageway downstream.
    const double sG3 = s3 + dirF * (2 * sh.loopR + 380);
    if (sG3 < 200 || sG3 > F.length() - 200) return undo("far entry off the end");
    const RampRequest fonRq{&F, farSide, sG3, true, {}, {}, 0, 40, {}};
    addAuxFor(F, fonRq);
    V2 G3;
    F.gore(farSide, sG3, G3);
    const V2 B1 = fp.p - uN * (hw + 2 * sh.loopR + 110) - tauF * 25.0;
    const V2 B2 = B1 + tauF * (2 * sh.loopR + 170);
    std::vector<V2> fonPts = {outFar, outFar - u * sh.share, B1, B2, G3 + leadDir(F, farSide, sG3, true, G3, 150.0) * 150.0, G3};
    if (appr) {
        const auto l = reversed(laneLine(-outOff[1]));
        fonPts.insert(fonPts.begin(), l.begin(), l.end());
    }
    const Alignment fonAl = fitAlignment(fonPts, rampSt, true, true);

    // Profiles: shared stretch at the stem's level, over the freeway at the
    // crossing, the freeway's level at the gores.
    const Road *fOff = nullptr, *fOn = nullptr;
    auto rampWithBridge = [&](const Alignment& al, bool on, double sGore, const Road*& out,
                              const std::vector<ProfileConstraint>& level = {}) -> bool {
        std::vector<ProfileConstraint> extra = level;
        if (!appr) extra.push_back({on ? sh.share : al.length - sh.share, zF - 0.3, zF + 0.3});
        // Level with the ramps it runs beside (across the gore between them).
        std::vector<const Road*> nb;
        for (const Road* q : {nOff, nOn, fOff}) if (q) nb.push_back(q);
        for (const ProfileConstraint& pc : besideConstraints(al, F.laneWidth(), nb, on)) extra.push_back(pc);
        out = bridgeRamp(F, al, farSide, on, sGore, zTerm, extra);
        return out != nullptr;
    };
    if (!rampWithBridge(loop.al, false, s3, fOff)) return undo("far loop");
    if (!rampWithBridge(fonAl, true, sG3, fOn)) return undo("far entry");
    // The two middle ramps leave the stem side by side (opposite ways), their
    // left edges facing across the gore between them: kept level, at the
    // higher of the two, until they're clear of it (their edges kClose
    // apart), so it doesn't tilt. Refitted; if that won't grade, over a
    // shorter stretch, else left as they were.
    {
        constexpr double kClose = 8.0;
        auto level = [&](const Road& A, bool stemAtEnd, const Road& B, double frac, double maxLen) {
            std::vector<ProfileConstraint> out;
            const size_t n = A.pts.size();
            for (size_t i = 0; i < n; ++i) {
                const size_t k = stemAtEnd ? n - 1 - i : i;
                const double sb = nearestStation(B, A.pts[k]);
                if (dist(B.align.at(sb).p, A.pts[k]) > kClose) break;
                const double sa = k * A.step, z = std::max(A.profile.z(sa), B.profile.z(sb));
                out.push_back({sa, z - 0.05, z + 0.05, false});
            }
            out.resize(std::min((size_t)std::ceil(out.size() * frac), (size_t)(maxLen / A.step) + 1));
            return out;
        };
        const Road keepOff = *fOff, keepOn = *fOn;
        bool ok = false;
        // (Shorter tries: part of the stretch, then just the gore's length.)
        for (auto [frac, maxLen] : {std::pair{1.0, 1e9}, {0.7, 1e9}, {0.4, 1e9}, {1.0, 120.0}, {1.0, 60.0}}) {
            const auto lOff = level(keepOff, true, keepOn, frac, maxLen), lOn = level(keepOn, false, keepOff, frac, maxLen);
            if (lOff.empty() && lOn.empty()) { ok = true; break; }
            while (ramps_.size() > rampsBefore + 2) ramps_.pop_back();
            const Road *a = nullptr, *b = nullptr;
            fOff = nullptr;  // (not a neighbour of the refitted loop)
            if (rampWithBridge(loop.al, false, s3, a, lOff)) {
                fOff = a;
                if (rampWithBridge(fonAl, true, sG3, b, lOn)) {
                    fOn = b;
                    ok = true;
                    if (dbg) std::printf("  trumpet: middle ramps level over %zu / %zu samples\n", lOff.size(), lOn.size());
                    break;
                }
            }
        }
        if (!ok) {
            if (dbg) std::printf("  trumpet: middle ramps can't be kept level\n");
            while (ramps_.size() > rampsBefore + 2) ramps_.pop_back();
            ramps_.push_back(keepOff);
            fOff = &ramps_.back();
            ramps_.push_back(keepOn);
            fOn = &ramps_.back();
        }
    }
    // Trumpet ramps mustn't cross other roads (the freeway they bridge aside)
    // unless one passes well over the other.
    std::vector<DeckExt> decks;
    for (const Road* rr : {nOff, nOn, fOff, fOn})
        for (const RoadEntry& e : roads_)
            if (!F.contains(&e.road) && e.road.bounds.overlaps(rr->bounds) &&
                crossesOutside(rr->pts, visiblePts(e.road), Fp, appr ? 1.0 : sh.share) && !passesOver(*rr, e.road, &decks)) {
                if (dbg) {
                    const char* nm[] = {"near off", "near on", "far loop", "far entry"};
                    int idx = 0;
                    for (int q = 0; q < 4; ++q) if ((const Road*[]){nOff, nOn, fOff, fOn}[q] == rr) idx = q;
                    std::printf("  %s crosses a %s:", nm[idx], roadClassName(e.road.roadClass));
                    for (auto [sa, sb] : crossingsOf(*rr, e.road)) std::printf(" [%.0f: %.1f over %.1f]", sa, rr->profile.z(sa), e.road.profile.z(sb));
                    std::printf("\n");
                }
                return undo("ramp crosses a road");
            }
    // ... nor other interchanges' ramps.
    for (const Road* rr : {nOff, nOn, fOff, fOn})
        for (size_t q = 0; q < rampsBefore; ++q)
            if (ramps_[q].bounds.overlaps(rr->bounds) &&
                ((crossesOutside(rr->pts, ramps_[q].pts, Fp, 1.0) && !passesOver(*rr, ramps_[q], &decks)) || runsAlongside(rr->pts, ramps_[q].pts, 6.0)))
                return undo("ramp crosses another interchange's ramp");
    if (crossesOutside(fOn->pts, fOff->pts, Fp, sh.stem + 40.0)) return undo("entry crosses the loop");
    if (spur && (crossesOutside(fOn->pts, spur->pts, Fp, 20.0) || crossesOutside(fOff->pts, spur->pts, Fp, 20.0)))
        return undo("ramp crosses spur");
    {
        std::vector<V2> forks{Fp};
        if (appr) forks.push_back(approach.back());
        V2 at{};
        if (const char* why = rampProblem({nOff, nOn, fOff, fOn}, forks, 30.0, decks, &at)) {
            if (dbg) std::printf("  trumpet site check at (%.0f,%.0f): ", at.x, at.y);
            return undo(why);
        }
    }
    applyDecks(decks);
    made = {nOff, nOn, fOff, fOn};
    return true;
}

void App::buildDiamond(int pid) {
    diamondDone_.insert(pid);
    const CrossingPlan& c = plans_[pid];
    const int k = roads_[roadIndex_.at(c.key[0])].road.roadClass == kFreeway ? 0 : 1;
    Road& Froad = roads_[roadIndex_.at(c.key[k])].road;
    FwView F = FwView::single(Froad);
    linkBeyond(F);
    const Road& X = roads_[roadIndex_.at(c.key[1 - k])].road;
    const double sc = c.station[k], sx = c.station[1 - k];
    const Pose fp = F.at(sc);
    const V2 t{std::cos(fp.heading), std::sin(fp.heading)}, n{-t.y, t.x};
    const double sinA = std::sin(std::max(45.0, (double)c.angleDeg) * M_PI / 180.0);
    const CrossSection savedX = X.xs;
    const size_t rampsBefore = ramps_.size();

    // Terminal family: signals on a busy crossroad, else stop control or a
    // pair of roundabouts.
    const uint64_t h = hashCell(std::llround(c.pos.x), std::llround(c.pos.y), hashCombine(P_.seed, 0xd1a));
    IxFamily fam = kIxCross;
    IxControl ctl = kCtlStop;
    const double roll = unitFromHash(h);
    if (X.importance >= P_.signalImportance) ctl = kCtlSignals;
    else if (roll < 0.25) { fam = kIxRoundabout; ctl = kCtlYield; }
    // Terminal distance from the freeway's edge: a roundabout's flared
    // approaches reach ~45 m from its centre, and must stay clear of the
    // bridge (room for its abutment and the slopes down to the freeway).
    const double dT = (F.halfWidth(sc) + (fam == kIxRoundabout ? 75.0 : 40.0)) / sinA;
    // Partial cloverleaf (A2): busy left turns onto the freeway become loops.
    const bool parclo = fam != kIxRoundabout && (X.importance >= 0.38f || roll > 0.6);
    int loops = 0;

    std::vector<std::pair<V2, std::vector<IxLegInput>>> terms;
    for (int side = 0; side < 2; ++side) {
        const V2 lat = side == 0 ? n * -1.0 : n;
        double sT = -1;
        for (double sg : {1.0, -1.0}) {
            const double s = sx + sg * dT;
            if (s > 80 && s < X.align.length - 80 && dot(X.align.at(s).p - c.pos, lat) > 0) sT = s;
        }
        if (sT < 0) {
            if (std::getenv("RG_DEBUG")) std::printf("diamond at (%.0f,%.0f): no terminal on side %d\n", c.pos.x, c.pos.y, side);
            break;
        }
        const V2 tau = side == 0 ? t : t * -1.0;
        const double dir = side == 0 ? 1.0 : -1.0;
        auto rotToward = [](V2 v, V2 to, double ang) {  // rotate v by ang toward `to`
            const double sg = v.x * to.y - v.y * to.x > 0 ? 1.0 : -1.0;
            const double c = std::cos(sg * ang), s = std::sin(sg * ang);
            return V2{c * v.x - s * v.y, s * v.x + c * v.y};
        };
        if (parclo) {
            // The loop sets the terminal's distance; the off-ramp then comes
            // in beside it, angled away from the freeway.
            const size_t m = F.mark();
            const size_t rb = ramps_.size();
            double sLoop = sT;  // the diamond's terminal as a first guess
            if (const Road* rl = attachLoopOn(F, side, X, sx, sinA, lat, sLoop)) {
                const Pose xq = X.align.at(sLoop);
                RampRequest off{&F, side, sc - dir * (kDiamondGore + 80), false, xq.p, {}, X.profile.z(sLoop), 30, {}};
                off.terminalLead = xq.p + rotToward(perpToward({std::cos(xq.heading), std::sin(xq.heading)}, tau) * -1.0, lat,
                                                    32.0 * M_PI / 180.0) * 110.0;
                const Road* ro = nullptr;
                bool clash = !attachRamp(F, off, ro);
                if (!clash) clash = crossesOutside(rl->pts, ro->pts, xq.p, 35.0) || crossesOutside(ro->pts, X.pts, xq.p, 25.0);
                if (clash) {  // undo both, fall back to a diamond side
                    F.undoTo(m);
                    while (ramps_.size() > rb) ramps_.pop_back();
                } else {
                    const V2 tx{std::cos(xq.heading), std::sin(xq.heading)};
                    std::vector<IxLegInput> in = {{&X, sLoop, true, true, 0}, {&X, sLoop, false, true, 0},
                                                  {ro, ro->align.length, false, false, 1}, {rl, 0.0, true, false, 2}};
                    terms.push_back({xq.p, in});
                    // Left-turn bay toward the loop (it leaves upstream, -hd).
                    Road& Xm = roads_[roadIndex_.at(X.key)].road;
                    const V2 hq = perpToward(tx, tau) * -1.0;
                    if (tx.x * hq.y - tx.y * hq.x > 0) Xm.xs.add(0, Lane::span(LaneKind::Bay, Xm.xs.laneWidth(), sLoop - 15 - 100, sLoop, 40, 0));
                    else Xm.xs.add(1, Lane::span(LaneKind::Bay, Xm.xs.laneWidth(), sLoop, sLoop + 15 + 100, 0, 40));
                    ++loops;
                    continue;
                }
            }
        }
        const Pose xp = X.align.at(sT);
        const V2 tx{std::cos(xp.heading), std::sin(xp.heading)};
        const V2 hd = perpToward(tx, tau);
        const double zT = X.profile.z(sT);
        const Road *ro = nullptr, *rn = nullptr;
        bool built = false;
        for (double gore : {kDiamondGore, kDiamondGore + 180.0}) {  // longer ramps climb gentler
            const size_t m = F.mark();
            const size_t rb = ramps_.size();
            RampRequest off{&F, side, sc - dir * gore, false, xp.p, xp.p - hd * 90.0, zT, 30, {}};
            RampRequest on{&F, side, sc + dir * gore, true, xp.p, xp.p + hd * 90.0, zT, 30, {}};
            if (attachRamp(F, off, ro) && attachRamp(F, on, rn)) {
                built = true;
                break;
            }
            F.undoTo(m);
            while (ramps_.size() > rb) ramps_.pop_back();
        }
        if (!built) {
            if (std::getenv("RG_DEBUG"))
                std::printf("diamond at (%.0f,%.0f): ramp failed on side %d (sc %.0f of %.0f)\n", c.pos.x, c.pos.y, side, sc, F.length());
            break;
        }
        std::vector<IxLegInput> in = {{&X, sT, true, true, 0}, {&X, sT, false, true, 0},
                                      {ro, ro->align.length, false, false, 1}, {rn, 0.0, true, false, 2}};
        terms.push_back({xp.p, in});
        // Left-turn bay on the crossroad for traffic turning onto the on-ramp.
        if (fam != kIxRoundabout) {
            Road& Xm = roads_[roadIndex_.at(X.key)].road;
            if (tx.x * hd.y - tx.y * hd.x > 0) Xm.xs.add(0, Lane::span(LaneKind::Bay, Xm.xs.laneWidth(), sT - 15 - 100, sT, 40, 0));
            else Xm.xs.add(1, Lane::span(LaneKind::Bay, Xm.xs.laneWidth(), sT, sT + 15 + 100, 0, 40));
        }
    }
    if (terms.size() < 2) {  // couldn't fit: leave it a plain overpass
        ++diamondFailed_;
        sites_.push_back({c.pos, "diamond FAILED"});
        F.undoTo(0);
        roads_[roadIndex_.at(X.key)].road.xs = savedX;
        while (ramps_.size() > rampsBefore) ramps_.pop_back();
        return;
    }
    for (auto& [pos, in] : terms) {
        // (a ring only for a roundabout: on any other junction the pad would
        // still raise a roundabout's island in its middle)
        const bool ring = fam == kIxRoundabout;
        intersections_.push_back(buildIntersection(P_, pos, X.profile.z(0), fam, ctl, ring ? 18.0f : 0.0f, ring ? 6.5f : 0.0f, in));
        intersections_.back().z = in[0].road->profile.z(in[0].station);
        ++ixCount_[fam];
    }
    if (loops > 0) {
        ++parclos_;
        sites_.push_back({c.pos, std::string(loops == 2 ? "parclo A2" : "parclo (one loop)") + (ctl == kCtlSignals ? ", signals" : ", stop")});
        return;
    }
    ++diamonds_;
    if (fam == kIxRoundabout) ++dogbones_;
    sites_.push_back({c.pos, fam == kIxRoundabout ? "diamond, roundabout terminals" : ctl == kCtlSignals ? "diamond, signals" : "diamond, stop"});
}

// ---------------------------------------------------------------------------
// System interchanges, at freeway hubs.

// Through route of a hub (a pair of roads) as one chain.
static FwView hubChain(std::vector<RoadEntry>& roads, const std::unordered_map<EdgeKey, int, EdgeKeyHash>& index,
                       const NodePlan& hp, int level) {
    Road* r[2] = {nullptr, nullptr};
    int k = 0;
    for (size_t i = 0; i < hp.freewayOver.size(); ++i)
        if (hp.freewayLevel[i] == level && k < 2) r[k++] = &roads[index.at(hp.freewayOver[i])].road;
    return FwView::chain(*r[0], *r[1], hp.pos);
}

void App::linkBeyond(FwView& F) {
    for (bool front : {true, false}) {
        const EndLink& l = F.endLink(front);
        if (!l.on) continue;
        auto it = roadIndex_.find(l.other);
        if (it == roadIndex_.end() || !roads_[it->second].road.finalized) continue;
        Road& r = roads_[it->second].road;
        if (!F.contains(&r)) F.beyond(r, front);
    }
}

// 0 = built (or nothing to build), 1 = not ready, 2 = gave up
int App::buildHub(const Attractor& hub) {
    const NodePlan& hp = net_->hubPlan(hub.cx, hub.cy);
    if (!hp.valid) {
        if (std::getenv("RG_DEBUG")) std::printf("hub (%.0f,%.0f): no valid plan\n", hub.pos.x, hub.pos.y);
        return 2;
    }
    auto finalRoad = [&](const EdgeKey& k) -> Road* {
        auto it = roadIndex_.find(k);
        return it != roadIndex_.end() && roads_[it->second].road.finalized ? &roads_[it->second].road : nullptr;
    };
    bool ready = true;
    for (const EdgeKey& k : hp.freewayOver) ready &= finalRoad(k) != nullptr;
    for (const IxLeg& l : hp.legs) ready &= finalRoad(l.edge.key) != nullptr;
    Box area;
    area.add(hp.pos);
    ready &= readyAround(area.expanded(2200));
    if (!ready) {
        if (std::getenv("RG_DEBUG")) std::printf("hub (%.0f,%.0f): not ready\n", hub.pos.x, hub.pos.y);
        return 1;
    }
    // What actually reaches the hub: a freeway that shared a corridor out
    // of it may have branched off another one on the way instead.
    auto endHere = [&](const Road& r) { return dist(r.nodeA, hp.pos) < 1.0; };  // atStart
    auto reaches = [&](const Road& r) {
        for (const Junction& j : r.junctions)
            if (j.atStart == endHere(r)) return false;
        return true;
    };
    NodePlan eff = hp;  // the plan, minus roads that don't reach it
    eff.freewayOver.clear();
    eff.freewayLevel.clear();
    eff.legs.clear();
    std::vector<std::pair<Road*, bool>> ending;  // road, atStart
    for (const IxLeg& l : hp.legs)
        if (Road* r = finalRoad(l.edge.key); reaches(*r)) ending.push_back({r, l.atStart});
    int maxLevel = -1;
    for (int lv : hp.freewayLevel) maxLevel = std::max(maxLevel, lv);
    int levels = 0;
    for (int lv = 0; lv <= maxLevel; ++lv) {
        std::vector<size_t> pair;
        for (size_t i = 0; i < hp.freewayOver.size(); ++i)
            if (hp.freewayLevel[i] == lv) pair.push_back(i);
        int present = 0;
        for (size_t i : pair) present += reaches(*finalRoad(hp.freewayOver[i]));
        if (present == (int)pair.size() && pair.size() == 2) {
            for (size_t i : pair) {
                eff.freewayOver.push_back(hp.freewayOver[i]);
                eff.freewayLevel.push_back(levels);
            }
            ++levels;
        } else {  // its partner left: what's left ends here
            for (size_t i : pair)
                if (Road* r = finalRoad(hp.freewayOver[i]); reaches(*r)) ending.push_back({r, endHere(*r)});
        }
    }
    std::sort(ending.begin(), ending.end(), [](auto& a, auto& b) { return a.first->importance > b.first->importance; });
    if (std::getenv("RG_DEBUG"))
        std::printf("hub (%.0f,%.0f): %d levels, %zu ending, plan: %zu over, %zu legs\n", hp.pos.x, hp.pos.y, levels, ending.size(),
                    hp.freewayOver.size(), hp.legs.size());
    if (levels >= 2) return buildCloverleaf(eff) ? 0 : 2;
    if (levels == 1 && !ending.empty()) {
        // One freeway T per freeway ending here (most important first); a
        // later one whose ramps would cross an earlier one's is left out.
        // Each built T cuts its stem back, so while building, the stems
        // expected to get one count as cut; if one fails after all, start
        // over without it until the set is stable.
        FwView F = hubChain(roads_, roadIndex_, eff, 0);
        linkBeyond(F);
        const size_t hubRamps = ramps_.size(), m0 = F.mark();
        const int sitesBefore = (int)sites_.size(), tsBefore = freewayTs_;
        std::vector<bool> want(ending.size(), true);
        auto resetStems = [&] {
            for (auto& [S, atStart] : ending) {
                (atStart ? S->cutStart : S->cutEnd) = 0;  // (only this end: the other may be cut at its own hub)
                for (RoadEntry& e : roads_)
                    if (&e.road == S) buildRuns(e);
            }
        };
        for (int round = 0; round < (int)ending.size() + 1; ++round) {
            F.undoTo(m0);
            while (ramps_.size() > hubRamps) ramps_.pop_back();
            sites_.resize(sitesBefore);
            freewayTs_ = tsBefore;
            resetStems();
            for (size_t i = 0; i < ending.size(); ++i)
                if (want[i]) (ending[i].second ? ending[i].first->cutStart : ending[i].first->cutEnd) = 460.0f;
            std::vector<bool> got(ending.size(), false);
            for (size_t i = 0; i < ending.size(); ++i) {
                if (!want[i]) continue;
                auto [S, atStart] = ending[i];
                const size_t before = ramps_.size(), m = F.mark();
                const float keep = atStart ? S->cutStart : S->cutEnd;
                if (!buildFreewayT(F, hp.pos, *S, atStart)) {
                    (atStart ? S->cutStart : S->cutEnd) = keep;  // (it reset it) still counts as cut this round
                    continue;
                }
                bool clash = false;
                for (size_t r = before; r < ramps_.size() && !clash; ++r)
                    for (size_t q = hubRamps; q < before && !clash; ++q)
                        clash = crossesOutside(ramps_[r].pts, ramps_[q].pts, hp.pos, 0.0) && !passesOver(ramps_[r], ramps_[q], nullptr);
                if (clash) {
                    F.undoTo(m);
                    while (ramps_.size() > before) ramps_.pop_back();
                    --freewayTs_;
                    sites_.pop_back();
                    continue;
                }
                got[i] = true;
            }
            if (got == want) break;
            want = got;
        }
        int built = 0;
        for (bool w : want) built += w;
        if (built == 0) {
            F.undoTo(m0);
            while (ramps_.size() > hubRamps) ramps_.pop_back();
            sites_.resize(sitesBefore);
            freewayTs_ = tsBefore;
            resetStems();
        }
        return built > 0 ? 0 : 2;
    }
    // A freeway just passing the hub (its other freeways branched off
    // elsewhere, or there never were any): the hub still serves its town,
    // by a trumpet and a spur to one of the town's roads.
    auto townTrumpet = [&](FwView& F) {
        const int r = buildTrumpet(F, TrumpetSite{hub.town, hub.importance, F.nearest(hp.pos)});
        if (r == 0) sites_.back().second = "trumpet (hub serving its town)";
        return r;
    };
    if (levels == 1 && ending.empty()) {
        FwView F = hubChain(roads_, roadIndex_, eff, 0);
        linkBeyond(F);
        return townTrumpet(F);
    }
    if (levels == 0 && ending.size() == 2) {  // two freeways that only meet each other: one runs on into the other
        // Meeting at an angle (each one's through partner went elsewhere):
        // both are cut back and a connector rounds the corner.
        Road &A = *ending[0].first, &B = *ending[1].first;
        double sA = 0;
        if (buildCornerLink(A, ending[0].second, B, ending[1].second, sA)) {
            // The town's trumpet goes on the first freeway, clear of the curve.
            FwView F = FwView::single(A);
            linkBeyond(F);
            const double s = ending[0].second ? sA + 900.0 : sA - 900.0;
            if (s < 300 || s > A.align.length - 300) return 0;
            const int r = buildTrumpet(F, TrumpetSite{hub.town, hub.importance, s});
            if (r == 0) sites_.back().second = "trumpet (hub serving its town)";
            return r == 1 ? 1 : 0;
        }
        FwView F = FwView::chain(A, B, hp.pos);
        linkBeyond(F);
        return townTrumpet(F);
    }
    if (levels == 0 && ending.size() == 1) {
        eff.legs.clear();
        for (const IxLeg& l : hp.legs)
            if (l.edge.key == ending[0].first->key) eff.legs.push_back(l);
        if (eff.legs.empty()) {  // a through freeway whose partner branched away
            IxLeg l;
            l.edge.key = ending[0].first->key;
            l.atStart = ending[0].second;
            eff.legs.push_back(l);
        }
        return linkDeadEnd(hub, eff) ? 0 : 2;
    }
    return 0;
}

// A freeway that rode another out of a hub and splits off where their
// corridors part: a freeway T (or wye) on the host, at the split.
int App::buildFreewayBranch(Road& S, const Junction& j) {
    const bool dbg = std::getenv("RG_DEBUG") != nullptr;
    auto it = roadIndex_.find(j.other);
    if (it == roadIndex_.end() || !roads_[it->second].road.finalized || !S.finalized) {
        if (dbg) std::printf("freeway branch at (%.0f,%.0f): host %s\n", j.pos.x, j.pos.y, it == roadIndex_.end() ? "missing" : "not final");
        return 1;
    }
    Box area;
    area.add(j.pos);
    if (!readyAround(area.expanded(2600))) {
        if (dbg) std::printf("freeway branch at (%.0f,%.0f): not ready around\n", j.pos.x, j.pos.y);
        return 1;
    }
    FwView F = FwView::single(roads_[it->second].road);
    linkBeyond(F);
    return buildFreewayT(F, j.pos, S, j.atStart) ? 0 : 2;
}

// A freeway ending at another: a trumpet whose stem is the ending freeway,
// cut back from the hub.
bool App::buildFreewayT(FwView& F, V2 pos, Road& S, bool atStart) {
    const bool dbg = std::getenv("RG_DEBUG") != nullptr;
    const TrumpetShape shape0{460.0, 600.0, 160.0, 66.0};
    const double sHub = F.nearest(pos);
    const size_t rampsBefore = ramps_.size();
    // The trumpet wants its stem square to the freeway. A stem that comes in
    // skewed is cut further back, and the ramps curve in from it to a square
    // (virtual) stem end beside the freeway.
    // Where the stem is far enough out for the ramps to swing in square.
    const TrumpetShape& shape = shape0;
    double cutOut = shape.stem + 300;
    while (cutOut < 2600) {
        const V2 q = S.align.at(atStart ? cutOut : S.align.length - cutOut).p;
        if (dist(q, F.at(F.nearest(q)).p) > shape.stem + 420) break;
        cutOut += 50;
    }
    // A stem that runs alongside the freeway into the hub (still within
    // ~900 m of it 1.4 km back: it rode it, or came down the same valley) is
    // a fork, not a T: the trumpet's ramps would have to squeeze into the
    // strip between the two, so it's a directional wye there instead (a
    // square stem end still gets its trumpet).
    const bool alongside = cutOut > 1400;
    if (dbg) std::printf("  freeway T at (%.0f,%.0f): cutOut %.0f%s\n", pos.x, pos.y, cutOut, alongside ? " (alongside: wye)" : "");
    for (int pass = 0; pass < 2; ++pass)  // full trumpet, else just the near-side ramps
    for (double cut : {shape.stem, cutOut, cutOut + 400.0}) {
        if (S.align.length < cut + 900 || cut >= 2600) break;
        const double sCut = atStart ? cut : S.align.length - cut;
        const Pose sp = S.align.at(sCut);
        V2 uC{std::cos(sp.heading), std::sin(sp.heading)};
        if (!atStart) uC = uC * -1.0;  // away from the hub
        const Pose hpz = F.at(sHub);
        const V2 nH{-std::sin(hpz.heading), std::cos(hpz.heading)};
        const V2 uN = dot(sp.p - hpz.p, nH) > 0 ? nH : nH * -1.0;
        const double skew = std::acos(std::clamp(dot(uC, uN), -1.0, 1.0));
        if (dbg) std::printf("  freeway T at (%.0f,%.0f): cut %.0f of %.0f, skew %.0f deg\n", pos.x, pos.y, cut, S.align.length, skew * 180 / M_PI);
        const double med = S.xs.median(sCut) * 0.5;
        const double lw = S.xs.laneWidth();
        const double zC = S.profile.z(sCut);
        std::vector<std::pair<double, V2>> starts;  // (station, square stem end)
        std::vector<std::vector<V2>> approaches;
        if (cut == shape.stem) {
            if (skew > 35 * M_PI / 180) continue;
            starts.push_back({sHub, sp.p});
            approaches.push_back({});
        } else {
            if (skew < 20 * M_PI / 180 || alongside) break;
            const double sC = F.nearest(sp.p);
            for (double f : {0.5, 0.3, 0.7}) {
                const double sF = sC + f * (sHub - sC);
                const Pose fq = F.at(sF);
                const V2 nq{-std::sin(fq.heading), std::cos(fq.heading)};
                const V2 Fp = fq.p + (dot(uN, nq) > 0 ? nq : nq * -1.0) * shape.stem;
                const V2 q1 = Fp + uN * 150.0, q2 = sp.p - uC * 150.0;
                if (dot(q2 - q1, uN) < 40 || dist(q1, q2) < 80) {
                    if (dbg) std::printf("  freeway T: cut %.0f, f %.1f: approach doesn't fit (%.0f)\n", cut, f, dot(q2 - q1, uN));
                    continue;
                }
                starts.push_back({sF, Fp});
                approaches.push_back({q1, q2, sp.p});
            }
        }
        (atStart ? S.cutStart : S.cutEnd) = (float)cut;  // hidden from here to the hub
        for (size_t k = 0; k < starts.size(); ++k) {
            const auto [sF, Fp] = starts[k];
            if (dbg) std::printf("    trying sF %.0f (hub %.0f)\n", sF, sHub);
            const Pose fq = F.at(sF);
            const V2 nq{-std::sin(fq.heading), std::cos(fq.heading)};
            const V2 u = approaches[k].empty() ? uC : (dot(uN, nq) > 0 ? nq : nq * -1.0);
            const double zF = approaches[k].empty() ? zC : std::clamp(T_.height(Fp), F.z(sF) + 1.0, F.z(sF) + 8.0);
            std::vector<const Road*> made;
            bool ok = false;
            for (double ng : {600.0, 800.0, 460.0}) {  // near gores clear of whatever else is there
                TrumpetShape sh = shape0;
                sh.nearGore = ng;
                // Half a trumpet: each near ramp takes a whole stem carriageway
                // (two lanes, from the inner lane line); a full one splits each
                // carriageway lane by lane between its two ramps.
                const std::array<double, 2> off = pass == 1 ? std::array<double, 2>{med, med + lw} : std::array<double, 2>{med + lw, med};
                ok = buildTrumpetRamps(F, sF, Fp, u, zF, off, off, sh, nullptr, made, approaches[k], zC, pass == 1);
                if (ok) break;
            }
            if (ok) {
                for (RoadEntry& e : roads_)
                    if (&e.road == &S) buildRuns(e);
                // Every stem lane goes on to a ramp: the near ramps carry all
                // but the far ramp's lane (the whole carriageway on half a T).
                // Lanes at the cut (aux lanes included): nIn leaving the hub
                // along the stem (fed by the off-ramps), nOut toward it.
                const int nIn = S.xs.lanesAt(atStart ? 0 : 1, sCut), nOut = S.xs.lanesAt(atStart ? 1 : 0, sCut);
                if (made.size() >= 2) {
                    widenRamp(made[0], false, nIn - (pass == 1 ? 1 : 2));
                    widenRamp(made[1], true, nOut - (pass == 1 ? 1 : 2));
                }
                seatRamps(made, S, sCut);
                ++freewayTs_;
                sites_.push_back({pos, pass == 0 ? "freeway T (trumpet)" : "freeway T (partial: near-side ramps only)"});
                return true;
            }
            while (ramps_.size() > rampsBefore) ramps_.pop_back();
        }
        (atStart ? S.cutStart : S.cutEnd) = 0;  // (only this end: the other may be cut at its own hub)
    }
    if (dbg) std::printf("freeway T fail at (%.0f,%.0f)\n", pos.x, pos.y);
    return buildFreewayWye(F, pos, S, atStart);
}

// Ramps meeting a stem's end: laid on its surface there, and the gores
// between neighbours recorded.
void App::seatRamps(const std::vector<const Road*>& made, const Road& stem, double sStem) {
    std::vector<Road*> seated;
    for (Road& r : ramps_)
        for (const Road* m : made)
            if (&r == m) {
                seatOnStem(r, stem, sStem);
                seated.push_back(&r);
            }
    fanBranches(seated, stem, sStem);
}

bool App::buildCornerLink(Road& A, bool aStart, Road& B, bool bStart, double& sAOut) {
    const bool dbg = std::getenv("RG_DEBUG") != nullptr;
    auto toHub = [](const Road& r, bool atStart, double s) {  // travel direction toward the shared end
        const Pose p = r.align.at(s);
        const V2 t{std::cos(p.heading), std::sin(p.heading)};
        return atStart ? t * -1.0 : t;
    };
    const V2 uA = toHub(A, aStart, aStart ? 0.0 : A.align.length), uB = toHub(B, bStart, bStart ? 0.0 : B.align.length);
    const double defl = std::acos(std::clamp(-dot(uA, uB), -1.0, 1.0));
    if (defl < 2.0 * M_PI / 180.0) return false;
    const RouteStyle& S = P_.style[kFreeway];
    const AlignmentStyle as{S.designSpeed, S.minRadius, S.preferredRadius, S.spiralRatio, S.maxSpiral, S.piTolerance, S.emax};
    for (double R : {(double)S.preferredRadius, 0.5 * (S.preferredRadius + S.minRadius), (double)S.minRadius}) {
        const double want = R * std::tan(0.5 * defl) + S.maxSpiral + 40.0;
        // Cut at a sample (drawn ends are whole samples), as far back on both.
        const int iA = (int)std::lround(want / A.step), iB = (int)std::lround(want / B.step);
        const double dA = iA * A.step, dB = iB * B.step;
        if (dA > 0.4 * A.align.length || dB > 0.4 * B.align.length || dA > 2500) {
            if (dbg) std::printf("corner link R %.0f: cut %.0f too long\n", R, dA);
            continue;
        }
        const double sA = aStart ? dA : A.align.length - dA, sB = bStart ? dB : B.align.length - dB;
        const Pose pa = A.align.at(sA), pb = B.align.at(sB);
        const V2 ta = toHub(A, aStart, sA), tb = toHub(B, bStart, sB) * -1.0;  // along the link: out of A, into B
        // The tangents' intersection is the link's one PI.
        const double den = ta.x * tb.y - ta.y * tb.x;
        if (std::abs(den) < 1e-6) continue;
        const V2 d = pb.p - pa.p;
        // d = ta*u + tb*v: the tangents' crossing, the link's one PI. Where
        // they cross behind either end (a freeway curving into the hub), two
        // PIs on the tangents instead, a third of the way across each.
        const double u = (d.x * tb.y - d.y * tb.x) / den, v = -(d.x * ta.y - d.y * ta.x) / den;
        const double span = dist(pa.p, pb.p);
        V2 X = pa.p + ta * u;
        std::vector<V2> pis{pa.p, X, pb.p};
        if (u < 50 || v < 50 || u > 5 * span || v > 5 * span) {
            if (dbg) std::printf("corner link R %.0f: tangents %.0f / %.0f, two PIs\n", R, u, v);
            X = (pa.p + pb.p) * 0.5;
            pis = {pa.p, pa.p + ta * (span / 3), pb.p - tb * (span / 3), pb.p};
        }
        const Alignment al = fitAlignment(pis, as, true, false);
        // Must leave A and reach B along their own headings.
        const Pose e0 = al.at(0), e1 = al.at(al.length);
        if (dot(V2{std::cos(e0.heading), std::sin(e0.heading)}, ta) < 0.9995 || dot(V2{std::cos(e1.heading), std::sin(e1.heading)}, tb) < 0.9995 ||
            dist(e1.p, pb.p) > 0.5) {
            if (dbg) std::printf("corner link R %.0f: alignment off its ends\n", R);
            continue;
        }
        // Clear of every other road.
        std::vector<V2> pts;
        for (double s = 0; s <= al.length; s += 10) pts.push_back(al.at(s).p);
        // Lesser roads in the way are bridged over; a freeway (or a ramp)
        // would need a system interchange.
        bool clash = false;
        Box lb;
        for (V2 q : pts) lb.add(q);
        std::vector<const Road*> over;
        for (const RoadEntry& e : roads_)
            if (&e.road != &A && &e.road != &B && e.road.bounds.expanded(50).overlaps(lb) && crossesOutside(pts, e.road.pts, pa.p, -1.0)) {
                if (e.road.roadClass == kFreeway) clash = true;
                else over.push_back(&e.road);
            }
        for (const Road& q : ramps_)
            if (q.bounds.expanded(50).overlaps(lb)) clash |= crossesOutside(pts, q.pts, pa.p, -1.0);
        // ... nor the kept parts of the two freeways themselves.
        auto kept = [](const Road& r, bool atStart, int i) {
            return atStart ? std::vector<V2>(r.pts.begin() + std::min<size_t>(i, r.pts.size()), r.pts.end())
                           : std::vector<V2>(r.pts.begin(), r.pts.end() - std::min<size_t>(i, r.pts.size()));
        };
        clash |= crossesOutside(pts, kept(A, aStart, iA + 1), pa.p, 20.0) || crossesOutside(pts, kept(B, bStart, iB + 1), pb.p, 20.0);
        if (clash) { if (dbg) std::printf("corner link R %.0f: crosses a freeway or ramp\n", R); continue; }
        // Build it: the freeway's own section, the median blending between theirs.
        Road C;
        C.key = EdgeKey{8, (int64_t)links_.size(), A.key.ax, A.key.ay, B.key.ax};
        C.roadClass = kFreeway;
        C.importance = std::max(A.importance, B.importance);
        C.align = al;
        const double L = al.length;
        const size_t n = std::max<size_t>(2, (size_t)std::ceil(L / P_.sampleStep) + 1);
        C.step = L / (n - 1);
        C.pts.resize(n); C.normals.resize(n); C.curvature.resize(n); C.bank.resize(n); C.terrainZ.resize(n); C.waterZ.resize(n); C.crossSlope.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const Pose ps = al.at(i * C.step);
            C.pts[i] = ps.p;
            C.normals[i] = {-std::sin(ps.heading), std::cos(ps.heading)};
            C.curvature[i] = (float)ps.curvature;
            C.bank[i] = (float)superelevation(ps.curvature, S.designSpeed, S.emax);
            C.terrainZ[i] = (float)T_.height(ps.p);
            C.waterZ[i] = (float)T_.roadWater(ps.p);
            C.crossSlope[i] = 0;
            C.bounds.add(ps.p);
        }
        C.length = L;
        C.xs = A.xs;
        C.xs.removeAll(LaneKind::Aux);
        C.xs.removeAll(LaneKind::Bay);
        // Heights: meet both ends and carry on each one's grade.
        const double zA = A.profile.z(sA), zB = B.profile.z(sB);
        const double gA = A.profile.z(aStart ? std::max(0.0, sA - 40) : std::min(A.align.length, sA + 40));  // 40 m on toward the hub
        const double gB = B.profile.z(bStart ? std::max(0.0, sB - 40) : std::min(B.align.length, sB + 40));
        // (within 0.4 m: seatOnStem lays both ends on their freeways)
        std::vector<ProfileConstraint> cons = {{0.0, zA - 0.4, zA + 0.4}, {std::min(40.0, L / 3), gA - 0.4, gA + 0.4},
                                               {std::max(L - 40.0, 2 * L / 3), gB - 0.4, gB + 0.4}, {L, zB - 0.4, zB + 0.4}};
        std::vector<std::pair<double, double>> decks;
        for (const Road* ob : over)
            for (auto [sa, sb] : crossingsOf(C, *ob)) {
                const double zo = ob->profile.z(sb) + P_.gradeSeparation;
                const double sp2 = std::max(6.0, (double)ob->nominalWidth * 0.5) + 8.0;
                cons.push_back({sa, zo, zo + 40.0, false});
                cons.push_back({std::max(0.0, sa - sp2), zo - 0.4, zo + 40.0, false});
                cons.push_back({std::min(L, sa + sp2), zo - 0.4, zo + 40.0, false});
                decks.push_back({sa - sp2, sa + sp2});
            }
        applyProfile(P_, T_, C, cons, decks);
        if (C.profile.unmetConstraints) {
            if (dbg) std::printf("corner link R %.0f: profile (L %.0f, z %.1f %.1f .. %.1f %.1f, got %.1f %.1f .. %.1f %.1f)\n", R, L, zA, gA, gB, zB,
                                 C.profile.z(0), C.profile.z(std::min(40.0, L / 3)), C.profile.z(std::max(L - 40.0, 2 * L / 3)), C.profile.z(L));
            continue;
        }
        if (C.xs.divided()) {  // the median blended from A's to B's
            std::vector<float> med(n);
            for (size_t i = 0; i < n; ++i) med[i] = (float)lerp(A.xs.median(sA), B.xs.median(sB), (double)i / (n - 1));
            C.xs.setMedian(med, C.step);
        }
        C.nominalWidth = nominalWidth(C);
        C.baseZ = C.roadZ;
        C.finalized = true;
        seatOnStem(C, A, sA);
        seatOnStem(C, B, sB);
        (aStart ? A.cutStart : A.cutEnd) = (float)dA;
        (bStart ? B.cutStart : B.cutEnd) = (float)dB;
        for (RoadEntry& e : roads_)
            if (&e.road == &A || &e.road == &B) buildRuns(e);
        RoadEntry E;
        E.road = std::move(C);
        buildRuns(E);
        links_.push_back(std::move(E));
        sAOut = sA;
        sites_.push_back({X, "freeway corner (connector)"});
        if (dbg) std::printf("corner link at (%.0f,%.0f): %.0f deg, R %.0f, cut %.0f / %.0f (A %s, B %s)\n", X.x, X.y, defl * 180 / M_PI, R, dA, dB,
                             aStart ? "start" : "end", bStart ? "start" : "end");
        return true;
    }
    if (dbg) std::printf("corner link failed (%.0f deg)\n", defl * 180 / M_PI);
    return false;
}

void App::widenRamp(const Road* rc, bool on, int lanes) {
    for (Road& r : ramps_) {
        if (&r != rc) continue;
        const double L = r.align.length, clear = std::min(60.0, 0.1 * L);
        // Staggered, one lane at a time; closer together (and shorter
        // tapers) on a short ramp, so every lane the stem needs fits.
        double taper = std::min(180.0, 0.25 * L), gap = 40.0;
        if (lanes > 1) {
            const double room = 0.8 * L - clear;
            if (room < lanes * taper + (lanes - 1) * gap) {
                taper = std::max(50.0, (room - (lanes - 1) * 10.0) / lanes);
                gap = std::max(10.0, (room - lanes * taper) / (lanes - 1));
            }
        }
        for (int k = 0; k < lanes; ++k) {
            const double c = clear + k * (taper + gap);
            if (c + taper > 0.8 * L + 1.0) break;
            r.xs.add(0, on ? Lane::span(LaneKind::Aux, r.xs.laneWidth(), 0, L - c, 0, taper)
                           : Lane::span(LaneKind::Aux, r.xs.laneWidth(), c, L, taper, 0));
        }
        return;
    }
}

// A freeway ending at another at a sharp angle: a directional wye. The two
// gentle movements get ramps (a direct diverge on the stem's side, a
// flyover across the freeway for the other); the near-reversals are left out.
bool App::buildFreewayWye(FwView& F, V2 pos, Road& S, bool atStart) {
    const bool dbg = std::getenv("RG_DEBUG") != nullptr;
    const double sH = F.nearest(pos);
    const size_t rampsBefore = ramps_.size();
    const size_t m0 = F.mark();
    // Freeways that share a valley into the hub split where they part.
    for (double cut : {900.0, 1300.0, 1700.0, 2200.0, 2800.0}) {
        if (S.align.length < cut + 900) break;
        const double sCut = atStart ? cut : S.align.length - cut;
        const Pose cp = S.align.at(sCut);
        V2 uC{std::cos(cp.heading), std::sin(cp.heading)};
        if (!atStart) uC = uC * -1.0;  // away from the hub
        const V2 C = cp.p;
        const double sC = F.nearest(C);
        const Pose fc = F.at(sC);
        const V2 tau{std::cos(fc.heading), std::sin(fc.heading)}, nFw{-tau.y, tau.x};
        const double lat = std::abs(dot(C - fc.p, nFw));
        if (dbg) std::printf("  wye cut %.0f: lateral %.0f, span %.0f\n", cut, lat, sC - sH);
        if (lat < F.halfWidth(sC) + 120) continue;  // not clear of the freeway yet
        const int nearSide = dot(C - fc.p, nFw) > 0 ? 1 : 0, farSide = 1 - nearSide;
        const double dirN = nearSide == 0 ? 1.0 : -1.0;
        const V2 tauN = tau * dirN;
        const double med = S.xs.median(sCut) * 0.5;
        const V2 rU{uC.y, -uC.x};
        const V2 outL = C + rU * med, inL = C - rU * med;  // lanes leaving / arriving at the hub end
        const double zC = S.profile.z(sCut);
        const bool caseA = dot(tauN, uC) > 0;  // near traffic runs the stem's way
        // The near ramp's lane at the stem (caseA: the one leaving the hub).
        // When that lane is on the stem's side away from the freeway, the near
        // ramp would have to cross the flyover's start nearly parallel: its
        // gore goes beyond where the flyover crosses the freeway instead, so
        // the flyover is clear of it before it reaches the freeway.
        const V2 nearL = caseA ? outL : inL, farL = caseA ? inL : outL;
        const bool swap = dot(fc.p - C, nearL - farL) < 0;
        if (dbg) std::printf("  wye cut %.0f: %s, near ramp lane %s\n", cut, caseA ? "case A" : "case B", swap ? "away from the freeway" : "on the freeway's side");
        const double sgn = sC >= sH ? 1.0 : -1.0;  // along the freeway, hub toward the cut
        (atStart ? S.cutStart : S.cutEnd) = (float)cut;
        // The flyover crosses the freeway square-ish: it swings in, crosses
        // at theta between points off either side (station sX), and swings
        // back along the far carriageway. Its points in the flyover's travel
        // order from the stem's side (reversed for the other case).
        const V2 nNear = dot(C - fc.p, nFw) > 0 ? nFw : nFw * -1.0;
        auto crossing = [&](double sX, double theta, double sGore, double sNear, std::vector<V2>& out) {
            const double dir = -sgn;  // along the freeway from the cut toward the gore
            const double off = F.halfWidth(sX) + 120.0;
            const double along = 2.0 * off / std::tan(theta);
            const double sX2 = sX + dir * along;
            if (sX2 < 100 || sX2 > F.length() - 100) return false;
            if (dir * (sGore - sX2) < 450) return false;   // room to swing back before the gore
            if (dir * (sX - sC) < 250) return false;       // and after leaving the stem
            // clear of the near ramp's gore and its taper
            if (std::min(std::abs(sX - sNear), std::abs(sX2 - sNear)) < 250 || (sX - sNear) * (sX2 - sNear) < 0) return false;
            if (swap && dir * (sNear - sX2) < 250) return false;  // (the near gore past the crossing)
            const Pose a = F.at(sX), b = F.at(sX2);
            const V2 na{-std::sin(a.heading), std::cos(a.heading)}, nb{-std::sin(b.heading), std::cos(b.heading)};
            const V2 sa = dot(na, nNear) > 0 ? na : na * -1.0, sb = dot(nb, nNear) > 0 ? nb : nb * -1.0;
            out = {a.p + sa * off, b.p - sb * off};
            return true;
        };
        (atStart ? S.cutStart : S.cutEnd) = (float)cut;
        // (When they would swap, the near gore needs to be past the flyover's crossing.)
        const std::vector<double> fs = swap ? std::vector<double>{700.0, 950.0, 1200.0} : std::vector<double>{450.0, 700.0};
        for (double f : fs) {          // near gore, back from the cut's foot
            for (double g : {700.0, 1000.0, 1400.0}) {  // flyover gore, beyond the hub
                F.undoTo(m0);
                while (ramps_.size() > rampsBefore) ramps_.pop_back();
                const Road *rNear = nullptr, *rFar = nullptr;
                if (caseA) {
                    // near carriageway -> stem (diverge before the cut), stem -> far carriageway (flyover)
                    RampRequest rq{&F, nearSide, sC - sgn * f, false, outL, {}, zC, 40, {outL - uC * 220.0}};
                    if (!attachRamp(F, rq, rNear)) { if (dbg) std::printf("    f %.0f: near ramp\n", f); continue; }
                    const double sG = sH - sgn * g;
                    if (sG < 200 || sG > F.length() - 200) continue;
                    const RampRequest fq{&F, farSide, sG, true, {}, {}, 0, 40, {}};
                    addAuxFor(F, fq);
                    V2 G;
                    F.gore(farSide, sG, G);
                    for (double k : {650.0, 900.0, 1150.0, 250.0, 400.0})
                        for (double th : {60.0, 45.0}) {
                            if (rFar) break;
                            std::vector<V2> X;
                            if (!crossing(sC - sgn * k, th * M_PI / 180, sG, sC - sgn * f, X)) continue;
                            rFar = bridgeRamp(F, fitAlignment({inL, inL - uC * 220.0, X[0], X[1], G + leadDir(F, farSide, sG, true, G, 260.0) * 260.0, G},
                                                              AlignmentStyle{70, 120, 260, 0.5, 90, 2, 0.08}, true, true),
                                              farSide, true, sG, zC, {}, {rNear});
                        }
                } else {
                    // stem -> near carriageway (merge past the hub), far carriageway -> stem (flyover)
                    RampRequest rq{&F, nearSide, sC - sgn * f, true, inL, {}, zC, 40, {inL - uC * 220.0}};
                    if (!attachRamp(F, rq, rNear)) continue;
                    const double sG = sH - sgn * g;
                    if (sG < 200 || sG > F.length() - 200) continue;
                    const RampRequest fq{&F, farSide, sG, false, {}, {}, 0, 40, {}};
                    addAuxFor(F, fq);
                    V2 G;
                    F.gore(farSide, sG, G);
                    for (double k : {650.0, 900.0, 1150.0, 250.0, 400.0})
                        for (double th : {60.0, 45.0}) {
                            if (rFar) break;
                            std::vector<V2> X;
                            if (!crossing(sC - sgn * k, th * M_PI / 180, sG, sC - sgn * f, X)) continue;
                            rFar = bridgeRamp(F, fitAlignment({G, G + leadDir(F, farSide, sG, false, G, 260.0) * 260.0, X[1], X[0], outL - uC * 220.0, outL},
                                                              AlignmentStyle{70, 120, 260, 0.5, 90, 2, 0.08}, true, true),
                                              farSide, false, sG, zC, {}, {rNear});
                        }
                }
                if (!rFar) { if (dbg) std::printf("    f %.0f g %.0f: flyover\n", f, g); continue; }
                if (crossesOutside(rNear->pts, rFar->pts, C, 30.0) && !passesOver(*rFar, *rNear, nullptr)) {
                    if (dbg) std::printf("    f %.0f g %.0f: ramps cross\n", f, g);
                    continue;
                }
                {  // where the two ramps cross (they swap sides when the near ramp is on the far stem lane), not at a shallow angle
                    const double sc = firstCrossing(*rFar, rNear->pts);
                    if (sc >= 0) {
                        const Pose pf = rFar->align.at(sc);
                        const Pose pn = rNear->align.at(nearestStation(*rNear, pf.p));
                        const double ang = std::asin(std::min(1.0, std::abs(std::sin(pf.heading - pn.heading)))) * 180 / M_PI;
                        if (dbg) std::printf("    f %.0f g %.0f: ramps cross at (%.0f,%.0f), %.0f deg\n", f, g, pf.p.x, pf.p.y, ang);
                        if (ang < 30.0) continue;
                    }
                }
                std::vector<DeckExt> decks;
                bool clash = false;
                for (const Road* rr : {rNear, rFar})
                    for (const RoadEntry& e : roads_)
                        if (!clash && !F.contains(&e.road) && e.road.bounds.overlaps(rr->bounds) &&
                            crossesOutside(rr->pts, visiblePts(e.road), C, 1.0) && !passesOver(*rr, e.road, &decks))
                            clash = true;
                if (clash) { if (dbg) std::printf("    f %.0f g %.0f: crosses a road\n", f, g); continue; }
                if (crossesOutside(rNear->pts, rFar->pts, C, 30.0)) {  // the flyover crosses the near ramp too
                    std::vector<DeckExt> d2;
                    passesOver(*rFar, *rNear, &d2);
                    decks.insert(decks.end(), d2.begin(), d2.end());
                }
                if (const char* why = rampProblem({rNear, rFar}, {C}, 30.0, decks)) {
                    if (dbg) std::printf("    f %.0f g %.0f: %s\n", f, g, why);
                    continue;
                }
                applyDecks(decks);
                for (RoadEntry& e : roads_)
                    if (&e.road == &S) buildRuns(e);
                // Each ramp carries a whole carriageway of the stem: two lanes.
                {
                    const int nIn = S.xs.lanesAt(atStart ? 0 : 1, sCut), nOut = S.xs.lanesAt(atStart ? 1 : 0, sCut);
                    widenRamp(rNear, !caseA, (caseA ? nIn : nOut) - 1);
                    widenRamp(rFar, caseA, (caseA ? nOut : nIn) - 1);
                }
                seatRamps({rNear, rFar}, S, sCut);
                ++freewayTs_;
                sites_.push_back({pos, "freeway wye (directional, 2 ramps)"});
                if (dbg) {
                    const double sc = firstCrossing(*rFar, F.pts());
                    const V2 xp = rFar->align.at(std::max(0.0, sc)).p;
                    const double sf = F.nearest(xp);
                    const double ang = std::abs(std::sin(rFar->align.at(std::max(0.0, sc)).heading - F.at(sf).heading));
                    std::printf("freeway wye at (%.0f,%.0f): near ramp (%.0f,%.0f)-(%.0f,%.0f); flyover crosses at (%.0f,%.0f), %.0f deg; ends (%.0f,%.0f) (%.0f,%.0f)\n", pos.x, pos.y, rNear->pts.front().x, rNear->pts.front().y, rNear->pts.back().x, rNear->pts.back().y, xp.x, xp.y,
                                std::asin(std::min(1.0, ang)) * 180 / M_PI, rFar->pts.front().x, rFar->pts.front().y, rFar->pts.back().x, rFar->pts.back().y);
                }
                return true;
            }
        }
        F.undoTo(m0);
        while (ramps_.size() > rampsBefore) ramps_.pop_back();
        (atStart ? S.cutStart : S.cutEnd) = 0;
    }
    if (dbg) std::printf("freeway wye fail at (%.0f,%.0f)\n", pos.x, pos.y);
    return false;
}

// Full cloverleaf: per quadrant a loop for the left turn and an outer
// ramp for the right turn; an auxiliary (weaving) lane between each
// carriageway's loop entry and loop exit.
bool App::buildCloverleaf(const NodePlan& hp) {
    const bool dbg = std::getenv("RG_DEBUG") != nullptr;
    FwView V[2] = {hubChain(roads_, roadIndex_, hp, 0), hubChain(roads_, roadIndex_, hp, 1)};
    for (FwView& v : V) linkBeyond(v);
    const double cHub[2] = {V[0].nearest(hp.pos), V[1].nearest(hp.pos)};
    constexpr double kR = 70.0, kLs = 45.0;
    struct Cw { int v, side; double d; V2 t; };  // carriageway: chain, side, travel sign, heading at the hub
    std::vector<Cw> cws;
    for (int v = 0; v < 2; ++v)
        for (int side = 0; side < 2; ++side) {
            const Pose p = V[v].at(cHub[v]);
            const double d = side == 0 ? 1.0 : -1.0;
            cws.push_back({v, side, d, V2{std::cos(p.heading), std::sin(p.heading)} * d});
        }
    auto latOf = [&](const Cw& c, double cc) {  // outward normal of that carriageway
        const Pose p = V[c.v].at(cc);
        const V2 n{-std::sin(p.heading), std::cos(p.heading)};
        return c.side == 0 ? n * -1.0 : n;
    };
    auto boundaryPt = [&](const Cw& c, double cc) {  // where a ramp meets it, once its aux lane is there
        V2 g;
        V[c.v].gore(c.side, cc, g);
        return g + latOf(c, cc) * V[c.v].laneWidth();
    };
    struct Ramp { int from, to; double cFrom, cTo; Alignment al; bool loop; };
    std::vector<Ramp> plan;
    // Loops: from each carriageway to the one on its left, leaving after the
    // hub, turning ~270 deg to the right, joining before the hub.
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            if (cws[a].v == cws[b].v) continue;
            const double cr = cws[a].t.x * cws[b].t.y - cws[a].t.y * cws[b].t.x;
            if (cr <= 0) continue;  // b is to the left of a
            const Cw &A = cws[a], &B = cws[b];
            const double leftAng = std::acos(std::clamp(dot(A.t, B.t), -1.0, 1.0));
            const double turn = -(2 * M_PI - leftAng);
            double dA = V[B.v].halfWidth(cHub[B.v]) + 25.0;  // exit this far past the hub
            PathBuilder pb({0, 0}, 0);
            bool ok = false;
            for (int it = 0; it < 6; ++it) {
                const double cs = cHub[A.v] + A.d * dA;
                const V2 G = boundaryPt(A, cs);
                pb = PathBuilder(G, std::atan2(A.t.y, A.t.x));
                const Pose pa = V[A.v].at(cs);
                pb.h = pa.heading + (A.side == 1 ? M_PI : 0.0);
                pb.turn(turn, kR, kLs);
                const double cb = V[B.v].nearest(pb.p);
                const double err = dot(pb.p - boundaryPt(B, cb), latOf(B, cb));  // + = too far out
                if (std::abs(err) < 0.4) { ok = true; break; }
                const double k = dot(A.t, latOf(B, cb));
                if (std::abs(k) < 0.2) break;
                dA -= err / k;
            }
            if (!ok) { if (dbg) std::printf("clover loop no converge\n"); continue; }
            const double cb = V[B.v].nearest(pb.p);
            const double cTo = cb + B.d * 30.0;
            // must exit after the hub and join before it
            if (dbg) std::printf("clover loop %d->%d: exits %.0f m past the hub, joins %.0f m before it\n", a, b, dA, B.d * (cHub[B.v] - cTo));
            if (dA < V[B.v].halfWidth(cHub[B.v]) + 5) continue;
            if (B.d * (cHub[B.v] - cTo) < V[A.v].halfWidth(cHub[A.v]) + 5) continue;
            pb.fitTo({boundaryPt(B, cTo)}, 5.0, AlignmentStyle{50, 50, 140, 0.5, 60, 2, 0.08}, false);
            plan.push_back({a, b, cHub[A.v] + A.d * dA, cTo, pb.al, true});
        }
    // Outer ramps: right turns, leaving before the hub and joining after it,
    // round the outside of that quadrant's loop.
    const AlignmentStyle outerSt{70, 120, 260, 0.5, 90, 2, 0.08};
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            if (cws[a].v == cws[b].v) continue;
            const double cr = cws[a].t.x * cws[b].t.y - cws[a].t.y * cws[b].t.x;
            if (cr >= 0) continue;  // b is to the right of a
            const Cw &A = cws[a], &B = cws[b];
            // This quadrant's loop runs B -> A: the outer ramp starts beyond
            // its merge on A and ends beyond its exit on B.
            double mA = V[A.v].halfWidth(cHub[A.v]) + 2 * kR, eB = V[B.v].halfWidth(cHub[B.v]) + 2 * kR;
            for (const Ramp& r : plan)
                if (r.loop && r.from == b && r.to == a) {
                    mA = std::abs(r.cTo - cHub[A.v]) + 30;
                    eB = std::abs(r.cFrom - cHub[B.v]) + 30;
                }
            bool placed = false;
            for (double extra : {360.0, 520.0, 700.0}) {
                const double c1 = cHub[A.v] - A.d * (mA + extra), c2 = cHub[B.v] + B.d * (eB + extra);
                if (c1 < 100 || c1 > V[A.v].length() - 100 || c2 < 100 || c2 > V[B.v].length() - 100) break;
                const V2 G1 = boundaryPt(A, c1), G2 = boundaryPt(B, c2);
                Alignment al = fitAlignment({G1, G1 + leadDir(V[A.v], A.side, c1, false, G1, 160.0) * 160.0,
                                             G2 + leadDir(V[B.v], B.side, c2, true, G2, 160.0) * 160.0, G2}, outerSt, true, true);
                std::vector<V2> pts;
                for (double s = 0; s < al.length; s += 10) pts.push_back(al.at(s).p);
                bool clash = false;
                for (const Ramp& r : plan)
                    if (r.loop) {
                        std::vector<V2> lp;
                        for (double s = 0; s < r.al.length; s += 10) lp.push_back(r.al.at(s).p);
                        clash |= crossesOutside(pts, lp, hp.pos, 0);
                    }
                if (clash) continue;
                plan.push_back({a, b, c1, c2, al, false});
                placed = true;
                break;
            }
            if (!placed && dbg) std::printf("clover outer ramp didn't fit\n");
        }
    // Build and profile; drop any ramp that crosses another road or won't grade.
    const size_t rampsBefore = ramps_.size();
    std::vector<int> built;
    for (size_t k = 0; k < plan.size(); ++k) {
        const Ramp& r = plan[k];
        const Cw &A = cws[r.from], &B = cws[r.to];
        auto c1 = rampConstraints(V[A.v], A.side, r.cFrom, false, r.al.length, 0, 0);
        auto c2 = rampConstraints(V[B.v], B.side, r.cTo, true, r.al.length, 0, 0);
        std::vector<ProfileConstraint> cons = {c1[0], c1[1], c2[0], c2[1]};
        for (const ProfileConstraint& pc : parallelConstraints(V[A.v], A.side, false, r.al)) cons.push_back(pc);
        for (const ProfileConstraint& pc : parallelConstraints(V[B.v], B.side, true, r.al)) cons.push_back(pc);
        bool ok = false;
        Road road = finishRamp(P_, T_, r.al, EdgeKey{9, (int64_t)ramps_.size(), r.from, r.to, r.loop}, false, cons, {}, 0.07, ok);
        for (uint8_t kd : road.kind) ok &= kd != kTunnel;
        for (const RoadEntry& e : roads_)
            if (ok && e.road.bounds.overlaps(road.bounds) && !V[0].contains(&e.road) && !V[1].contains(&e.road))
                ok = !crossesOutside(road.pts, visiblePts(e.road), hp.pos, 1.0);
        for (int v = 0; v < 2 && ok; ++v)
            ok = !crossesOutside(road.pts, V[v].pts(), hp.pos, 0.0);
        if (!ok) {
            if (dbg) std::printf("clover ramp %zu dropped (unmet %d, grade %.3f)\n", k, road.profile.unmetConstraints, road.maxGrade);
            continue;
        }
        ramps_.push_back(std::move(road));
        built.push_back((int)k);
    }
    if (built.size() < 4) {
        if (dbg) std::printf("cloverleaf at (%.0f,%.0f): only %zu ramps\n", hp.pos.x, hp.pos.y, built.size());
        while (ramps_.size() > rampsBefore) ramps_.pop_back();
        return false;
    }
    // Aux lanes: per carriageway, a weaving lane from the loop joining to the
    // loop leaving, or plain accel / decel lanes.
    auto auxAt = [](FwView& F, int side, double c, bool on) {
        RampRequest rq;
        rq.side = side;
        rq.station = c;
        rq.on = on;
        addAuxFor(F, rq);
    };
    for (int c = 0; c < 4; ++c) {
        const Cw& Z = cws[c];
        double loopIn = NAN, loopOut = NAN;
        for (int k : built) {
            const Ramp& r = plan[k];
            if (r.to == c) {
                if (r.loop) loopIn = r.cTo;
                else auxAt(V[Z.v], Z.side, r.cTo, true);
            }
            if (r.from == c) {
                if (r.loop) loopOut = r.cFrom;
                else auxAt(V[Z.v], Z.side, r.cFrom, false);
            }
        }
        if (!std::isnan(loopIn) && !std::isnan(loopOut))
            V[Z.v].addAux(Z.side, std::min(loopIn, loopOut), std::max(loopIn, loopOut), 0, 0);
        else if (!std::isnan(loopIn))
            auxAt(V[Z.v], Z.side, loopIn, true);
        else if (!std::isnan(loopOut))
            auxAt(V[Z.v], Z.side, loopOut, false);
    }
    // (Seated once the aux lanes are there: the gores run along them.)
    for (size_t j = 0; j < built.size(); ++j) {
        const Ramp& r = plan[built[j]];
        Road& road = ramps_[rampsBefore + j];
        V[cws[r.from].v].seat(road, 0, cws[r.from].side, r.cFrom);
        V[cws[r.to].v].seat(road, 1, cws[r.to].side, r.cTo);
    }
    ++cloverleafs_;
    sites_.push_back({hp.pos, built.size() == 8 ? "cloverleaf" : "partial cloverleaf"});
    return true;
}

// A freeway that ends at a hub with nothing else there carries on into the
// town as a highway link.
bool App::linkDeadEnd(const Attractor& hub, const NodePlan& hp) {
    const IxLeg& l = hp.legs[0];
    Road& S = roads_[roadIndex_.at(l.edge.key)].road;
    const double s = l.atStart ? 0.0 : S.align.length;
    const Pose p = S.align.at(s);
    // The link arrives heading into the freeway, i.e. -u: at a start end the
    // freeway's own heading, at an end end its reverse.
    V2 u{std::cos(p.heading), std::sin(p.heading)};
    if (l.atStart) u = u * -1.0;
    Road link;
    const Road* host = nullptr;
    double hostS = 0;
    int tries = 0;
    if (!findSpur(hub.town, p.p, u, S.profile.z(s), EdgeKey{8, std::llround(hub.pos.x), std::llround(hub.pos.y), 1, 0}, link,
                  host, hostS, tries))
        return false;
    link.importance = S.importance;
    ramps_.push_back(std::move(link));
    const Road* sp = &ramps_.back();
    std::vector<IxLegInput> in = {{host, hostS, true, true, 0}, {host, hostS, false, true, 0}, {sp, 0.0, true, false, 0}};
    intersections_.push_back(buildIntersection(P_, host->align.at(hostS).p, host->profile.z(hostS), kIxTee, kCtlStop, 0, 0, in));
    ++ixCount_[kIxTee];
    sites_.push_back({hp.pos, "freeway end, link to town"});
    return true;
}

// Figures out what is visible, requests what's missing. Returns jobs issued.
int App::updateWorld() {
    int issued = 0;
    missing_ = 0;
    const Box view = viewBox();
    const unsigned threads = workers_->size();

    // --- terrain chunks at the LOD matching the zoom
    terrLevel_ = std::max(0, (int)std::floor(std::log2(mpp_ / (kChunkBase / kChunkRes))));
    if (!view3d_) {
        const double S = kChunkBase * std::ldexp(1.0, terrLevel_);
        std::vector<ChunkKey> want;
        for (int64_t y = (int64_t)std::floor(view.lo.y / S); y <= (int64_t)std::floor(view.hi.y / S); ++y)
            for (int64_t x = (int64_t)std::floor(view.lo.x / S); x <= (int64_t)std::floor(view.hi.x / S); ++x) {
                ChunkKey k{terrLevel_, x, y};
                if (auto it = chunks_.find(k); it != chunks_.end()) it->second.lastUsed = frame_;
                else if (!chunkPending_.count(k)) want.push_back(k);
            }
        auto d = [&](const ChunkKey& k) { return dist2(V2{(k.x + 0.5) * S, (k.y + 0.5) * S}, center_); };
        std::sort(want.begin(), want.end(), [&](auto& a, auto& b) { return d(a) < d(b); });
        for (const ChunkKey& k : want) {
            if (terrInflight_ >= (int)threads) { ++missing_; continue; }
            chunkPending_.insert(k);
            ++terrInflight_;
            ++issued;
            workers_->submit([this, k, S, T = T_, contours = P_.contours, wilds = P_.showWilds, gen = terrGen_] {
                auto img = renderTerrainImage(T, {k.x * S, k.y * S}, S, kChunkRes, contours, wilds);
                std::lock_guard lk(doneMx_);
                terrDone_.push_back({gen, k, std::move(img)});
            });
        }
        missing_ += (int)chunkPending_.size();
        // Evict chunks that haven't been on screen for a while.
        if (chunks_.size() > 300) {
            for (auto it = chunks_.begin(); it != chunks_.end();) {
                if (frame_ - it->second.lastUsed > 120) { SDL_ReleaseGPUTexture(gpu_.device(), it->second.tex); it = chunks_.erase(it); }
                else ++it;
            }
        }
    }

    // --- network: attractors and owned edges around the view
    visibleEdges_.clear();
    for (int tier = 0; tier < 2; ++tier) {
        visibleAttractors_[tier].clear();
        const double C = net_->cellSize(tier), Lmax = net_->maxEdgeLength(tier);
        const Box q = view.expanded(Lmax);
        int64_t x0 = (int64_t)std::floor(q.lo.x / C), x1 = (int64_t)std::floor(q.hi.x / C);
        int64_t y0 = (int64_t)std::floor(q.lo.y / C), y1 = (int64_t)std::floor(q.hi.y / C);
        // Cap the work when zoomed far out.
        const V2 focus = view3d_ ? v3_.cam.xy : center_;
        const int64_t cap = 40, ccx = (int64_t)std::floor(focus.x / C), ccy = (int64_t)std::floor(focus.y / C);
        x0 = std::max(x0, ccx - cap); x1 = std::min(x1, ccx + cap);
        y0 = std::max(y0, ccy - cap); y1 = std::min(y1, ccy + cap);
        for (int64_t cy = y0; cy <= y1; ++cy)
            for (int64_t cx = x0; cx <= x1; ++cx) {
                const Attractor& a = net_->attractor(tier, cx, cy);
                if (a.valid && view.expanded(500).contains(a.pos)) visibleAttractors_[tier].push_back(a);
                for (const Edge& e : net_->ownedEdges(tier, cx, cy)) {
                    Box b;
                    b.add(e.a);
                    b.add(e.b);
                    if (b.expanded(0.35 * dist(e.a, e.b)).overlaps(view)) visibleEdges_.push_back(e);
                }
            }
    }

    // --- routing requests, nearest first. A road can only be routed once
    // every road it depends on is done, so walk the dependency closure and
    // submit whatever is ready.
    std::vector<Edge> queue;
    for (const Edge& e : visibleEdges_)
        if (!roadIndex_.count(e.key)) queue.push_back(e);
    auto d = [&](const Edge& e) { return distToSegment(center_, e.a, e.b); };
    std::sort(queue.begin(), queue.end(), [&](const Edge& a, const Edge& b) { return d(a) < d(b); });
    // Visible roads can't settle their profiles until every road that might
    // cross them exists, so those come next.
    visibleUnfinal_ = 0;
    // A road that branches off another also waits for that host's profile,
    // so follow hosts too (hosts route earlier, so this chain is finite).
    std::unordered_set<EdgeKey, EdgeKeyHash> blockSeen;
    std::function<void(int)> addBlockers = [&](int id) {
        const RoadEntry& r = roads_[id];
        if (r.road.finalized || !blockSeen.insert(r.road.key).second) return;
        for (const Edge& x : r.reach)
            if (!roadIndex_.count(x.key)) queue.push_back(x);
        for (const Junction& j : r.road.junctions)
            if (auto h = roadIndex_.find(j.other); h != roadIndex_.end()) addBlockers(h->second);
    };
    for (const Edge& e : visibleEdges_)
        if (auto it = roadIndex_.find(e.key); it != roadIndex_.end() && !roads_[it->second].road.finalized) {
            ++missing_;
            ++visibleUnfinal_;
            addBlockers(it->second);
        }
    // Pending trumpets wait for every road around their spur.
    for (const Edge& e : trumpetWaits_) {
        ++missing_;
        if (auto it = roadIndex_.find(e.key); it == roadIndex_.end()) queue.push_back(e);
        else addBlockers(it->second);
    }
    // Spurs: plan them off settled roads, then route each once every road
    // around it is in (asking for those), and settle it like any road.
    planSpurs();
    for (size_t k = 0; k < spurs_.size();) {
        PendingSpur& ps = spurs_[k];
        const EdgeKey key = ps.e.key;
        if (spurFailed_.count(key)) { spurs_.erase(spurs_.begin() + k); continue; }
        if (auto it = roadIndex_.find(key); it != roadIndex_.end()) {
            if (roads_[it->second].road.finalized) { spurs_.erase(spurs_.begin() + k); continue; }
            ++missing_;
            addBlockers(it->second);
            ++k;
            continue;
        }
        ++k;
        ++missing_;
        if (roadPending_.count(key)) continue;
        bool depsDone = true;
        for (const Edge& dep : ps.deps)
            if (!roadIndex_.count(dep.key)) { depsDone = false; queue.push_back(dep); }
        if (!depsDone || roadInflight_ >= (int)threads * 2) continue;
        RouteRequest rq;
        rq.cache = routeCache_;
        rq.edge = ps.e;
        rq.toAnyRoad = true;
        for (const Edge& dep : ps.deps) {
            const Road& r = roads_[roadIndex_.at(dep.key)].road;
            rq.obstacles.push_back({r.key, r.roadClass, r.step, r.nominalWidth * 0.5f, r.pts, r.baseZ, r.kind});
        }
        roadPending_.insert(key);
        ++roadInflight_;
        ++issued;
        workers_->submit([this, rq = std::move(rq), P = P_, T = T_, gen = gen_] {
            Road r = routeRoad(P, T, rq);
            std::lock_guard lk(doneMx_);
            roadDone_.push_back({gen, std::move(r)});
        });
    }
    std::unordered_set<EdgeKey, EdgeKeyHash> seen;
    std::vector<Edge> ready;
    waitingOnDeps_ = 0;
    for (size_t qi = 0; qi < queue.size() && qi < 20000; ++qi) {
        const Edge x = queue[qi];
        if (roadIndex_.count(x.key) || !seen.insert(x.key).second) continue;
        bool depsDone = true;
        for (const Edge& dep : net_->dependencies(x))
            if (!roadIndex_.count(dep.key)) { depsDone = false; queue.push_back(dep); }
        if (!depsDone) { ++waitingOnDeps_; ++missing_; }
        else if (!roadPending_.count(x.key)) ready.push_back(x);
    }
    for (const Edge& x : ready) {
        if (roadInflight_ >= (int)threads * 2) { ++missing_; continue; }
        RouteRequest rq;
        rq.cache = routeCache_;
        rq.edge = x;
        rq.hasStartDir = net_->startTangent(x, rq.startDir);
        rq.hasEndDir = net_->endTangent(x, rq.endDir);
        for (int k = 0; k < 2; ++k)
            rq.joint[k].on = net_->jointPartner(x, k == 0, rq.joint[k].other, rq.joint[k].otherAtStart);
        for (int k = 0; k < 2; ++k)
            if (const NodePlan* np = net_->planAt(x, k == 0)) {
                NodeEnd& ne = rq.ends[k];
                ne.present = true;
                ne.z = np->z;
                ne.family = np->family;
                ne.control = np->control;
                for (size_t k = 0; k < np->freewayOver.size(); ++k)
                    if (np->freewayOver[k] == x.key) {
                        ne.freewayOver = true;
                        ne.overLevel = np->freewayLevel[k];
                        ne.deckSpan = std::max(55.0f, np->ringRadius + 18.0f);
                    }
                for (const IxLeg& l : np->legs)
                    if (l.edge.key == x.key && l.atStart == (k == 0)) {
                        ne.leftBay = l.leftBay;
                        ne.major = l.major;
                        if (l.staggered) rq.stagger[k] = {true, l.host, l.offset};
                    }
            }
        for (const Edge& dep : net_->dependencies(x)) {
            const Road& r = roads_[roadIndex_.at(dep.key)].road;
            rq.obstacles.push_back({r.key, r.roadClass, r.step, r.nominalWidth * 0.5f, r.pts, r.baseZ, r.kind});
        }
        roadPending_.insert(x.key);
        ++roadInflight_;
        ++issued;
        workers_->submit([this, rq = std::move(rq), P = P_, T = T_, gen = gen_] {
            Road r = routeRoad(P, T, rq);
            std::lock_guard lk(doneMx_);
            roadDone_.push_back({gen, std::move(r)});
        });
    }
    missing_ += (int)roadPending_.size();
    return issued;
}

// What passes under each of a road's (or ramp's) bridges (Road::under),
// from the roads themselves: every routed road, ramp and link whose surface,
// widened by 4 m of side clearance, runs under the deck (within its width
// plus room for piers) more than 3 m below it. Its level: its profile if
// settled, the crossing plan's if there is one, else the ground. Plus the
// junctions a freeway bridges through a town.
void App::underOf(Road& R, const std::vector<int>* plans) {
    R.under.clear();
    if (std::getenv("RG_NOUNDER")) return;
    for (auto [d0, d1] : R.nodeDecks) R.under.push_back({d0, d1, R.profile.z(0.5 * (d0 + d1)) - P_.gradeSeparation});
    for (const BridgeRun& b : bridgeRuns(R)) {
        struct Smp { double s; V2 p, n; double z, half; };
        std::vector<Smp> cl;
        Box bb;
        for (double s = b.sA; s <= b.sB + 1e-6; s += 2.0) {
            const Sta q = staAt(R, s);
            cl.push_back({s, q.p, q.n, q.z, std::max(R.xs.pavedEdge(0, s), R.xs.pavedEdge(1, s)) + 2.5});
            bb.add(q.p);
        }
        auto one = [&](const Road& O) {
            if (&O == &R || O.pts.size() < 2 || !O.bounds.expanded(40).overlaps(bb.expanded(40))) return;
            // Its level where no profile is settled yet: the plan's, else the ground.
            double planZ = std::numeric_limits<double>::quiet_NaN();
            if (plans) for (int pid : *plans) {
                const CrossingPlan& c = plans_[pid];
                const int k = c.key[0] == R.key ? 0 : 1;
                if (c.upper == k && c.key[1 - k] == O.key) planZ = c.cons[1 - k].zmax;
            }
            const bool fin = O.finalized && O.roadZ.size() == O.pts.size();
            std::vector<std::pair<double, double>> hits;  // (station on R, level)
            size_t kb0 = SIZE_MAX;
            // Only its stretches near the deck (by its samples), metre by metre.
            const Box near = bb.expanded(40);
            std::vector<std::pair<double, double>> walk;
            for (size_t i = 0; i < O.pts.size(); ++i) {
                if (!near.contains(O.pts[i])) continue;
                const double a = std::max(0.0, (i - 1.0) * O.step), b = std::min(O.align.length, (i + 1.0) * O.step);
                if (!walk.empty() && a <= walk.back().second + 1e-6) walk.back().second = b;
                else walk.push_back({a, b});
            }
            for (auto [wa, wb] : walk)
            for (double so = std::max(wa, (double)O.cutStart); so <= std::min(wb, O.align.length - O.cutEnd); so += 1.0) {  // (its drawn part)
                const Pose ps = O.align.at(so);
                if (!bb.expanded(30).contains(ps.p)) continue;
                const V2 no{-std::sin(ps.heading), std::cos(ps.heading)};
                const Sta qo = fin ? staAt(O, so) : Sta{};
                const double hw = std::max(O.xs.pavedEdge(0, so), O.xs.pavedEdge(1, so)) + 4.0;
                // Across its width (and clearance) every metre; each point to
                // the nearest deck sample (walking from the last one's).
                const int nl = (int)std::ceil(2 * hw);
                for (int il = 0; il <= nl; ++il) {
                    const double lo = -hw + 2 * hw * il / nl;
                    const V2 p = ps.p + no * lo;
                    if (kb0 == SIZE_MAX) {
                        double db = 1e18;
                        for (size_t k = 0; k < cl.size(); ++k)
                            if (const double d2 = dist2(cl[k].p, p); d2 < db) db = d2, kb0 = k;
                    }
                    size_t kb = kb0;
                    while (kb + 1 < cl.size() && dist2(cl[kb + 1].p, p) < dist2(cl[kb].p, p)) ++kb;
                    while (kb > 0 && dist2(cl[kb - 1].p, p) < dist2(cl[kb].p, p)) --kb;
                    kb0 = kb;
                    const Smp& c = cl[kb];
                    if (std::abs(dot(p - c.p, c.n)) > c.half || dist(p, c.p) > c.half + 2.0) continue;
                    const double tl = std::clamp(lo, -std::max(O.xs.pavedEdge(0, so), 0.0), std::max(O.xs.pavedEdge(1, so), 0.0));
                    const double zo = fin ? qo.z - qo.bank * tl : !std::isnan(planZ) ? planZ : T_.height(p.x, p.y);
                    if (zo > c.z - 3.0) continue;  // at the deck's level: a junction, not under it
                    hits.push_back({c.s, zo});
                }
            }
            std::sort(hits.begin(), hits.end());
            for (size_t i = 0; i < hits.size();) {
                size_t j = i;
                double z = hits[i].second;
                while (j + 1 < hits.size() && hits[j + 1].first - hits[j].first < 10.0) z = std::max(z, hits[++j].second);
                R.under.push_back({hits[i].first - 1.5, hits[j].first + 1.5, z});
                i = j + 1;
            }
        };
        for (const RoadEntry& f : roads_) one(f.road);
        for (const Road& o : ramps_) one(o);
        for (const RoadEntry& f : links_) one(f.road);
    }
}

void App::refreshUnderOver(const Road& R) {
    auto over = [&](const Road& g) {
        if (&g == &R || !g.finalized || !g.bounds.expanded(40).overlaps(R.bounds)) return false;
        for (const BridgeRun& b : bridgeRuns(g)) {
            Box bb;
            for (size_t i = b.i0 > 0 ? b.i0 - 1 : 0; i <= std::min(b.i1 + 1, g.pts.size() - 1); ++i) bb.add(g.pts[i]);
            bb = bb.expanded(40);
            if (!bb.overlaps(R.bounds)) continue;
            for (V2 p : R.pts) if (bb.contains(p)) return true;
        }
        return false;
    };
    for (RoadEntry& g : roads_) if (over(g.road)) underRoads(g);
    for (Road& g : ramps_) if (over(g)) underOf(g, nullptr);
    for (RoadEntry& g : links_) if (over(g.road)) underRoads(g);
}

// Dirt stretches of a country road: further than dirtDistance from every
// highway and freeway (their routed lines), on the ground and clear of
// bridges and tunnels (by a blend), of its ends into towns (80 m; a T end
// follows its host road there) and of at-grade crossings; at least 200 m long. Over each the section
// eases to a ~4 m track (lanes to at most 2 m, no shoulders) and the lines
// stop; the 3D mesh draws ruts. Spur T's stay dirt (see buildIntersections).
void App::dirtRoad(RoadEntry& e) {
    Road& R = e.road;
    R.dirt.clear();
    if (R.roadClass != kCountry || R.isRamp || R.pts.size() < 3) return;
    const size_t n = R.pts.size();
    const double D = P_.dirtDistance, blend = P_.dirtBlend;
    std::vector<const Road*> mains;
    for (const Edge& x : e.reach)
        if (x.roadClass >= kHighway)
            if (auto it = roadIndex_.find(x.key); it != roadIndex_.end()) mains.push_back(&roads_[it->second].road);
    std::vector<uint8_t> want(n, 1);
    const size_t stride = std::max<size_t>(1, (size_t)(25.0 / R.step));
    for (size_t i = 0; i < n; i += stride) {
        bool far = true;
        for (const Road* M : mains) {
            if (!M->bounds.expanded(D).contains(R.pts[i])) continue;
            for (size_t k = 0; k < M->pts.size() && far; k += 2) far = dist2(M->pts[k], R.pts[i]) > D * D;
            if (!far) break;
        }
        for (size_t q = i; q < std::min(n, i + stride); ++q) want[q] = far;
    }
    const size_t keep = (size_t)std::ceil((blend + 10.0) / R.step), endKeep = (size_t)std::ceil(80.0 / R.step);
    for (size_t i = 0; i < n; ++i)
        if (R.kind[i] != kGround)
            for (size_t q = i > keep ? i - keep : 0; q < std::min(n, i + keep + 1); ++q) want[q] = 0;
    // Ends: paved into a town (a node); a spur's dead end may be dirt; an end
    // in a T on another road follows that road there.
    for (int k = 0; k < 2; ++k) {
        bool paved = !(R.lane && k == 0);
        for (const Junction& j : R.junctions)
            if (j.atStart == (k == 0))
                if (auto it = roadIndex_.find(j.other); it != roadIndex_.end()) paved = roads_[it->second].road.dirtAt(j.otherStation) < 0.5f;
        if (paved)
            for (size_t q = 0; q < std::min(n, endKeep); ++q) want[k == 0 ? q : n - 1 - q] = 0;
    }
    for (int pid : e.plans) {
        const CrossingPlan& c = plans_[pid];
        if (c.type != kAtGrade) continue;
        const double s = c.key[0] == R.key ? c.station[0] : c.station[1];
        const size_t i = std::min(n - 1, (size_t)std::lround(s / R.step));
        for (size_t q = i > endKeep ? i - endKeep : 0; q < std::min(n, i + endKeep + 1); ++q) want[q] = 0;
    }
    // Runs of dirt at least 200 m (blends inside them).
    std::vector<std::pair<double, double>> spans;
    for (size_t i = 0; i < n;) {
        if (!want[i]) { ++i; continue; }
        size_t j = i;
        while (j < n && want[j]) ++j;
        const double a = i * R.step, b = (j - 1) * R.step;
        if (b - a >= std::max(200.0, 2.5 * blend)) spans.push_back({a, b});
        i = j;
    }
    if (spans.empty()) return;
    // (A stretch running out to an end stays dirt to it: no blend there.)
    const double sEnd = (n - 1) * R.step;
    auto openA = [&](double a) { return a <= 0.0; };
    auto openB = [&](double b) { return b >= sEnd - 1e-6; };
    R.dirt.assign(n, 0.0f);
    for (auto [a, b] : spans)
        for (size_t i = 0; i < n; ++i) {
            const double s = i * R.step;
            if (s < a || s > b) continue;
            R.dirt[i] = (float)((openA(a) ? 1.0 : smoothstep(a, a + blend, s)) * (openB(b) ? 1.0 : smoothstep(b, b - blend, s)));
        }
    // The section: lanes ease to at most 2 m, shoulders to nothing.
    for (auto& side : R.xs.side)
        for (Lane& ln : side) {
            if (ln.keys.size() != 1 || (ln.kind != LaneKind::Driving && ln.kind != LaneKind::Shoulder)) continue;
            const float w0 = ln.keys[0].w, wd = ln.kind == LaneKind::Driving ? std::min(w0, 2.0f) : 0.0f;
            if (wd == w0) continue;
            ln.keys.clear();
            for (auto [a, b] : spans) {
                if (!openA(a)) ln.keys.push_back({a, w0});
                ln.keys.push_back({openA(a) ? a : a + blend, wd});
                ln.keys.push_back({openB(b) ? b : b - blend, wd});
                if (!openB(b)) ln.keys.push_back({b, w0});
            }
        }
    for (auto [a, b] : spans) R.xs.unmarkedSpans.push_back({openA(a) ? a - 1.0 : a + 0.5 * blend, openB(b) ? b + 1.0 : b - 0.5 * blend});
    R.nominalWidth = nominalWidth(R);
}

// Spurs off each settled country road near the view: a spot
// every laneSpacing m (clear of its ends, on the ground), taking one with
// chance laneChance, by hash of the road and the spot (so the same roads get
// the same spurs whatever loads first). Each heads off to one side at up to
// 35 degrees off square; driveways 80-450 m, lanes 350-3150 m (mostly
// shorter); not into water or the mountains. Where it actually meets a road
// is the router's (whichever it reaches first).
void App::planSpurs() {
    if (std::getenv("RG_NOSPURS")) return;  // (for comparison)
    const Box near = viewBox().expanded(3000);
    for (const RoadEntry& en : roads_) {
        const Road& R = en.road;
        if (!R.finalized || R.lane || R.isRamp || R.roadClass != kCountry || R.key.tier != 0) continue;
        if (!R.bounds.overlaps(near) || !spurHostsDone_.insert(R.key).second) continue;
        const double L = R.align.length;
        const uint64_t hk = hashCombine(EdgeKeyHash{}(R.key), P_.seed ^ 0x5b0257);
        for (int idx = 1; idx * (double)P_.laneSpacing < L - 150.0; ++idx) {
            const double s = idx * (double)P_.laneSpacing;
            if (s < 150.0) continue;
            const uint64_t h = hashCombine(hk, (uint64_t)idx);
            if (unitFromHash(h) >= P_.laneChance) continue;
            const size_t i = std::min(R.pts.size() - 1, (size_t)std::lround(s / R.step));
            bool ground = true;
            for (size_t q = i > 3 ? i - 3 : 0; q <= std::min(R.kind.size() - 1, i + 3); ++q) ground &= R.kind[q] == kGround;
            if (!ground) continue;
            const double u1 = unitFromHash(mix64(h)), u2 = unitFromHash(mix64(h ^ 0xa1)), u3 = unitFromHash(mix64(h ^ 0xb2));
            const bool driveway = u1 < P_.drivewayShare;
            const double len = driveway ? 80.0 + 370.0 * u2 : 350.0 + 2800.0 * u2 * u2;
            const double side = (h >> 9) & 1 ? 1.0 : -1.0, ang = (u3 - 0.5) * 70.0 * M_PI / 180.0;
            const V2 n = R.normals[i] * side;
            const V2 dir{n.x * std::cos(ang) - n.y * std::sin(ang), n.x * std::sin(ang) + n.y * std::cos(ang)};
            const V2 a = R.pts[i] + dir * len;
            if (T_.height(a) < T_.roadWater(a) + 1.0 || T_.mountain(a.x, a.y) > 0.3) continue;
            PendingSpur ps;
            ps.e.key = {2, (int64_t)hk, (int64_t)idx, std::llround(a.x), std::llround(a.y)};
            ps.e.a = a;
            ps.e.b = R.pts[i];
            ps.e.roadClass = kCountry;
            ps.e.lane = true;
            ps.e.laneWidth = driveway ? 1.6f : 2.2f;
            Box b;
            b.add(a);
            b.add(R.pts[i]);
            for (const Edge& x : net_->edgesReaching(b.expanded(0.6 * len + 300.0), 50.0)) ps.deps.push_back(x);
            spurs_.push_back(std::move(ps));
        }
    }
}

int App::pickRoad(V2 w) const {
    const double maxD = 8.0 * mpp_ + 20.0;
    int best = -1;
    double bestD = maxD;
    for (int i = 0; i < (int)roads_.size(); ++i) {
        const Road& r = roads_[i].road;
        if (!r.bounds.expanded(maxD).contains(w)) continue;
        for (size_t k = 0; k + 1 < r.pts.size(); ++k) {
            double dd = distToSegment(w, r.pts[k], r.pts[k + 1]);
            if (dd < bestD) { bestD = dd; best = i; }
        }
    }
    return best;
}

void App::toggle3D() {
    view3d_ = !view3d_;
    if (view3d_) {  // stand above the 2D view's center, looking north
        v3_.cam.xy = center_;
        v3_.cam.z = T_.height(center_.x, center_.y) + 300;
        v3_.cam.yaw = M_PI / 2;
        v3_.cam.pitch = -20 * M_PI / 180;
    } else {
        center_ = v3_.cam.xy;
        if (driving_)
            if (Physics* ph = v3_.physics()) ph->removeCar();
        driving_ = false;
    }
}

void App::input3D() {
    ImGuiIO& io = ImGui::GetIO();
    Camera3D& c = v3_.cam;
    if (!io.WantCaptureMouse) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            c.yaw -= io.MouseDelta.x * 0.004;
            c.pitch = std::clamp(c.pitch - io.MouseDelta.y * 0.004, -1.55, 1.55);
        }
        if (io.MouseWheel != 0) flySpeed_ = std::clamp(flySpeed_ * std::pow(1.25, io.MouseWheel), 5.0, 20000.0);
    }
    if (io.WantCaptureKeyboard) return;
    const double dt = std::min(0.1, (double)io.DeltaTime), v = flySpeed_ * (ImGui::IsKeyDown(ImGuiKey_LeftShift) ? 5.0 : 1.0) * dt;
    const V2 fwd{std::cos(c.yaw), std::sin(c.yaw)}, right{fwd.y, -fwd.x};
    const struct { double x, y, z; } from{c.xy.x, c.xy.y, c.z};
    const double cp = std::cos(c.pitch), sp = std::sin(c.pitch);
    if (ImGui::IsKeyDown(ImGuiKey_W)) { c.xy += fwd * (v * cp); c.z += v * sp; }
    if (ImGui::IsKeyDown(ImGuiKey_S)) { c.xy -= fwd * (v * cp); c.z -= v * sp; }
    if (ImGui::IsKeyDown(ImGuiKey_D)) c.xy += right * v;
    if (ImGui::IsKeyDown(ImGuiKey_A)) c.xy -= right * v;
    if (ImGui::IsKeyDown(ImGuiKey_E)) c.z += v;
    if (ImGui::IsKeyDown(ImGuiKey_Q)) c.z -= v;
    // Against the world as it's built (the collision cells round the
    // camera): a 1 m ball slides along what it meets. Where those aren't in
    // yet (flying fast, or high), over the bare terrain and the water.
    Physics* ph = v3_.physics();
    const bool cellHere = ph && ph->hasCell(physCellKey(c.xy.x, c.xy.y)) && ph->hasCell(physCellKey(from.x, from.y));
    if (cellHere && from.z < c.z + 400.0) {
        const PhysVec p = ph->slideSphere({from.x, from.y, from.z}, {c.xy.x - from.x, c.xy.y - from.y, c.z - from.z}, 1.0);
        c.xy = {p.x, p.y}, c.z = p.z;
    } else {
        c.z = std::max(c.z, std::max(T_.height(c.xy.x, c.xy.y), T_.water(c.xy.x, c.xy.y)) + 1.5);
    }
    c.z = std::max(c.z, T_.water(c.xy.x, c.xy.y) + 1.0);
}

// Into the car: on the nearest road's first lane (within 300 m), heading
// along it the way the camera looks; else where the camera looks down to.
void App::enterCar() {
    Physics* ph = v3_.physics();
    if (!ph) return;
    Camera3D& c = v3_.cam;
    const V2 look{std::cos(c.yaw), std::sin(c.yaw)};
    double best = 300.0;
    PhysVec at{c.xy.x, c.xy.y, c.z};
    double yaw = c.yaw;
    bool onRoad = false;
    for (const RoadEntry& e : roads_) {
        const Road& r = e.road;
        if (!r.finalized || r.pts.size() < 2 || !r.bounds.expanded(best).contains(c.xy)) continue;
        for (size_t k = 0; k + 1 < r.pts.size(); ++k) {
            const double d = distToSegment(c.xy, r.pts[k], r.pts[k + 1]);
            if (d >= best) continue;
            const double s = k * r.step;
            const Sta q = staAt(r, s);
            const V2 t{q.n.y, -q.n.x};  // (along +s)
            const int sd = dot(t, look) >= 0 ? 0 : 1;
            if (r.xs.side[sd].empty()) continue;
            const double lat = edgeLat(r, sd, 1, s) + (sd == 0 ? 1.0 : -1.0) * 1.8;  // a lane's middle, in from its right edge
            const V2 p = q.p + q.n * lat;
            best = d, onRoad = true;
            at = {p.x, p.y, surfaceZ(r, s, lat)};
            yaw = std::atan2(sd == 0 ? t.y : -t.y, sd == 0 ? t.x : -t.x);
        }
    }
    if (!onRoad) {
        PhysVec hit, n;
        if (!ph->raycast({c.xy.x, c.xy.y, c.z}, {0, 0, -2000}, hit, n)) return;
        at = hit;
    }
    ph->placeCar(at, yaw);
    driving_ = true, chaseYaw_ = yaw, chaseOrbit_ = 0, steer_ = 0, haveCarP_ = false;
    for (int k = 0; k < 3; ++k) headOff_[k] = headVel_[k] = carV_[k] = carA_[k] = 0;
}

// W / S: throttle / brake (and reverse, once stopped); A / D: steering
// (eased, less of it at speed); space: handbrake; R: back on its wheels
// where it is; mouse: look round the car. The camera follows behind.
void App::driveInput(double dt) {
    Physics* ph = v3_.physics();
    if (!ph || !ph->hasCar()) {
        driving_ = false;
        return;
    }
    ImGuiIO& io = ImGui::GetIO();
    Camera3D& c = v3_.cam;
    if (!io.WantCaptureMouse && (ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseDown(ImGuiMouseButton_Left)))
        chaseOrbit_ -= io.MouseDelta.x * 0.004, c.pitch = std::clamp(c.pitch - io.MouseDelta.y * 0.004, -1.2, 0.6);
    else
        chaseOrbit_ *= std::exp(-dt * 1.5);
    const bool keys = !io.WantCaptureKeyboard;
    const double speed = ph->carSpeed();
    double throttle = 0, brake = 0, hand = 0, want = 0;
    if (keys) {
        const bool w = ImGui::IsKeyDown(ImGuiKey_W) || ImGui::IsKeyDown(ImGuiKey_UpArrow), s = ImGui::IsKeyDown(ImGuiKey_S) || ImGui::IsKeyDown(ImGuiKey_DownArrow);
        if (w) speed < -1.0 ? brake = 1 : throttle = 1;
        if (s) speed > 1.0 ? brake = 1 : throttle = -1;
        if (ImGui::IsKeyDown(ImGuiKey_A) || ImGui::IsKeyDown(ImGuiKey_LeftArrow)) want -= 1;
        if (ImGui::IsKeyDown(ImGuiKey_D) || ImGui::IsKeyDown(ImGuiKey_RightArrow)) want += 1;
        if (ImGui::IsKeyDown(ImGuiKey_Space)) hand = 1, throttle = 0;
        if (ImGui::IsKeyPressed(ImGuiKey_R)) {
            const PhysVec p = ph->carPosition();
            PhysVec hit, n;
            const bool ground = ph->raycast({p.x, p.y, p.z + 3.0}, {0, 0, -30}, hit, n);
            ph->placeCar(ground ? hit : p, ph->carYaw());
        }
    }
    // Off the pedals: a little braking below ~20 km/h (more the slower),
    // held on hard once all but stopped (it doesn't roll away on a slope).
    if (throttle == 0 && brake == 0) {
        const double v = std::abs(speed);
        brake = v < 0.5 ? 1.0 : std::max(0.0, 0.3 * (1.0 - v / 5.5));
    }
    // Steering: the key eases the wheel over (steer_: -1..1); what it turns
    // the wheels is gentle near the middle (a tap: a small correction),
    // full at the ends. Less lock at speed: up to 3x what the tyres can
    // hold there, ~1.2 g round a 2.8 m wheelbase: angle ~ L a / v^2; full
    // lock, 32 deg, below ~11 m/s.
    const double rate = (std::abs(want) > std::abs(steer_) ? 2.0 : 4.0) * dt;
    steer_ += std::clamp(want - steer_, -rate, rate);
    const double steer = steer_ * (0.25 + 0.75 * std::abs(steer_)) *
                         std::min(1.0, 3.0 * 2.8 * 12.0 / std::max(speed * speed, 1.0) / (32.0 * M_PI / 180.0));
    ph->driveCar(throttle, steer, brake, hand);
    ph->step(dt);
    v3_.steerShown = steer;
    driveChase(dt);
    driveHead(dt);
}

// The head in the cockpit: pushed back by the car speeding up, forward by
// braking, out of a turn, jolted by bumps (each a damped spring on the
// car's acceleration in its own frame, ~3 cm a g), the view pitching and
// rolling a little with it.
void App::driveHead(double dt) {
    Physics* ph = v3_.physics();
    if (!ph || !ph->hasCar() || dt <= 0) return;
    const PhysVec p = ph->carPosition();
    if (!haveCarP_) lastCarP_ = p, haveCarP_ = true;
    const double v[3] = {(p.x - lastCarP_.x) / dt, (p.y - lastCarP_.y) / dt, (p.z - lastCarP_.z) / dt};
    lastCarP_ = p;
    const double ease = 1.0 - std::exp(-dt / 0.06);  // (the acceleration smoothed: the steps' jitter out)
    for (int k = 0; k < 3; ++k) {
        const double a = std::clamp((v[k] - carV_[k]) / dt, -40.0, 40.0);
        carA_[k] += (a - carA_[k]) * ease, carV_[k] = v[k];
    }
    const double yaw = ph->carYaw(), cy = std::cos(yaw), sy = std::sin(yaw);
    // (the car's frame: x left, y up, z forward)
    const double aCar[3] = {-sy * carA_[0] + cy * carA_[1], carA_[2], cy * carA_[0] + sy * carA_[1]};
    const double k = 60.0, c = 2.0 * 0.6 * std::sqrt(k), gain[3] = {0.18, 0.12, 0.18};
    for (int i = 0; i < 3; ++i) {
        headVel_[i] += (-k * headOff_[i] - c * headVel_[i] - gain[i] * aCar[i]) * dt;
        headOff_[i] = std::clamp(headOff_[i] + headVel_[i] * dt, -0.07, 0.07);
    }
    v3_.cockpitHead[0] = headOff_[0], v3_.cockpitHead[1] = headOff_[1], v3_.cockpitHead[2] = headOff_[2];
    v3_.cockpitHead[3] = headOff_[2] * 0.6;   // (lunging forward: looking a little down)
    v3_.cockpitHead[4] = -headOff_[0] * 0.8;  // (thrown to a side: the view tilting with the head)
}

// The chase camera: behind and over the car, swinging round after it.
void App::driveChase(double dt) {
    Physics* ph = v3_.physics();
    Camera3D& c = v3_.cam;
    const PhysVec p = ph->carPosition();
    const double yaw = ph->carYaw();
    double d = std::remainder(yaw - chaseYaw_, 2 * M_PI);
    chaseYaw_ += d * (1.0 - std::exp(-dt * 3.0));
    const double cy = chaseYaw_ + chaseOrbit_, back = 7.5, up = 3.5;
    const PhysVec eye{p.x - std::cos(cy) * back, p.y - std::sin(cy) * back, p.z + up};
    const PhysVec pivot{p.x, p.y, p.z + 2.1};  // (p: the ground under the car's middle)
    const PhysVec q = ph->slideSphere(pivot, {eye.x - pivot.x, eye.y - pivot.y, eye.z - pivot.z}, 0.3);
    c.xy = {q.x, q.y}, c.z = q.z, c.yaw = cy;
}

void App::handleInput() {
    ImGuiIO& io = ImGui::GetIO();
    if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_V)) {
        if (view3d_ && driving_) v3_.cockpit = !v3_.cockpit;  // (driving: first person / chase)
        else toggle3D();
    }
    if (view3d_) {
        if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_C)) {
            if (driving_) {
                driving_ = false, v3_.cockpit = false, haveCarP_ = false;
                if (Physics* ph = v3_.physics()) ph->removeCar();
            } else {
                enterCar();
            }
        }
        if (driving_) driveInput(std::min(0.1, (double)io.DeltaTime));
        else input3D();
        if (!io.WantCaptureKeyboard) {
            if (ImGui::IsKeyPressed(ImGuiKey_H)) showUi_ = !showUi_;
            if (ImGui::IsKeyPressed(ImGuiKey_F)) v3_.wireframe = !v3_.wireframe;
            if (ImGui::IsKeyPressed(ImGuiKey_Escape)) running_ = false;
        }
        return;
    }
    if (!io.WantCaptureMouse) {
        if (io.MouseWheel != 0) {
            V2 before = screenToWorld(io.MousePos.x, io.MousePos.y);
            mpp_ = std::clamp(mpp_ * std::pow(1.15, -io.MouseWheel), 0.5, 250.0);
            V2 after = screenToWorld(io.MousePos.x, io.MousePos.y);
            center_ += before - after;
        }
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) { dragging_ = true; dragDist_ = 0; }
    }
    if (dragging_) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            center_ += V2{-io.MouseDelta.x * mpp_, io.MouseDelta.y * mpp_};
            dragDist_ += std::abs(io.MouseDelta.x) + std::abs(io.MouseDelta.y);
        } else {
            dragging_ = false;
            if (dragDist_ < 4) selected_ = pickRoad(screenToWorld(io.MousePos.x, io.MousePos.y));
        }
    }
    if (!io.WantCaptureKeyboard) {
        if (ImGui::IsKeyPressed(ImGuiKey_R)) {
            edit_.seed = std::random_device{}() | ((uint64_t)std::random_device{}() << 32);
            applyParams(edit_);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_G)) showGraph_ = !showGraph_;
        if (ImGui::IsKeyPressed(ImGuiKey_T)) showTerrain_ = !showTerrain_;
        if (ImGui::IsKeyPressed(ImGuiKey_H)) showUi_ = !showUi_;
        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) running_ = false;
    }
}

void App::drawRoadRuns(const RoadEntry& e, uint8_t kind, bool casing) {
    const Road& r = e.road;
    const Style& st0 = kRoadStyle[r.roadClass];
    Style st = st0;
    st.width = std::max(st0.width, (float)(r.nominalWidth / mpp_));  // never thinner than the real road
    for (const Run& run : e.runs) {
        if (run.kind != kind) continue;
        const V2* p = r.pts.data() + run.begin;
        const size_t n = run.end - run.begin + 1;
        if (kind == kTunnel) {
            uint32_t c = (st.fill & 0x00ffffff) | (110u << 24);
            painter_.polyline(p, n, st.width * 0.7f, c);
        } else if (kind == kBridge) {
            if (casing) painter_.polyline(p, n, st.width + 4.0f, rgba(20, 20, 24));
            else painter_.polyline(p, n, st.width, rgba(235, 235, 240));
        } else {
            if (casing) painter_.polyline(p, n, st.width + 2.0f, st.casing);
            else painter_.polyline(p, n, st.width, st.fill);
        }
    }
}

void App::drawRoadDetailed(const Road& r, const Box& view, const rg::Claims& claims) {
    const Box vb = view.expanded(80);
    const size_t n = r.pts.size();
    if (n < 2) return;
    const std::vector<GoreSpan> spans = goreSpans(r, gores());
    // Visible runs of samples, minus the stretches under junction surfaces.
    for (size_t i = 0; i < n;) {
        while (i < n && !vb.contains(r.pts[i])) ++i;
        if (i >= n) break;
        size_t j = i;
        while (j < n && vb.contains(r.pts[j])) ++j;
        const double v0 = (i > 0 ? i - 1 : 0) * r.step, v1 = std::min(n - 1, j) * r.step;
        for (auto [d0, d1] : drawnRanges(r, claims)) {
            const double lo = std::max(v0, d0), hi = std::min(v1, d1);
            if (hi - lo < 0.2) continue;
            // split by ground / bridge / tunnel (a sample's kind runs to the next sample)
            for (double s = lo; s < hi - 0.01;) {
                // s sits on a sample after the first piece: s / step may round
                // just below it, and that piece would be empty (no progress).
                size_t p = std::min(n - 2, (size_t)(s / r.step));
                while (p + 2 < n && (p + 1) * r.step <= s + 1e-6) ++p;
                size_t q = p + 1;
                while (q < n - 1 && r.kind[q] == r.kind[p]) ++q;
                const double e = std::min(hi, q * r.step);
                if (e - s > 0.05) drawRoadPiece(r, s, e, r.kind[p], spans);
                s = e;
            }
        }
        i = j;
    }
}

// Stations [s0, s1] of one road at lane level, as the 3D mesh draws it
// (roadSurface): lanes, shoulders, a paved median's barrier, paint; a
// bridge adds parapet lines.
void App::drawRoadPiece(const Road& r, double s0, double s1, uint8_t kind, const std::vector<GoreSpan>& gores) {
    const RoadSurface Sf = roadSurface(r, s0, s1, gores);
    const size_t m = Sf.ss.size();
    const uint8_t alpha = kind == kTunnel ? 60 : 255;
    const uint32_t asphalt = r.roadClass == kCountry ? rgba(84, 84, 86, alpha) : rgba(62, 64, 68, alpha);
    const uint32_t shoulder = rgba(128, 128, 124, alpha), concrete = rgba(205, 205, 198, alpha);
    auto flat = [](const P3& q) { return V2{q.x, q.y}; };
    // Runs of segments that are on, each drawn by f(first station, count).
    auto runs = [&](const std::vector<uint8_t>& on, auto&& f) {
        for (size_t k = 0; k + 1 < m;) {
            while (k + 1 < m && !on[k]) ++k;
            size_t k2 = k;
            while (k2 + 1 < m && on[k2]) ++k2;
            if (k2 > k) f(k, k2 - k + 1);
            k = std::max(k2, k + 1);
        }
    };
    for (const RoadSurface::Strip& q : Sf.strips) {
        if (q.paint == Paint::GrassMedian) continue;  // the ground shows through
        const uint32_t c = q.paint == Paint::Asphalt ? asphalt : shoulder;
        runs(q.on, [&](size_t k, size_t c2) {
            bufA_.resize(c2);
            bufB_.resize(c2);
            for (size_t t = 0; t < c2; ++t) { bufA_[t] = flat(q.a[k + t]); bufB_[t] = flat(q.b[k + t]); }
            painter_.ribbon(bufA_.data(), bufB_.data(), c2, c);
        });
    }
    runs(Sf.barrier, [&](size_t k, size_t c2) {
        bufA_.resize(c2);
        for (size_t t = 0; t < c2; ++t) bufA_[t] = Sf.st[k + t].p;
        painter_.polyline(bufA_.data(), c2, (float)std::max(0.6 / mpp_, 1.0), concrete);
    });
    drawPaint(Sf.lines, alpha);
    if (kind == kBridge)  // parapets (none where a gore takes over the edge)
        for (int sd = 0; sd < 2; ++sd) {
            std::vector<uint8_t> open(Sf.gored[sd].size());
            for (size_t k = 0; k < open.size(); ++k) open[k] = !Sf.gored[sd][k];
            const double out = sd == 0 ? -0.3 : 0.3;
            runs(open, [&](size_t k, size_t c2) {
                bufA_.resize(c2);
                for (size_t t = 0; t < c2; ++t) bufA_[t] = Sf.st[k + t].p + Sf.st[k + t].n * (Sf.edge[sd][k + t] + out);
                painter_.polyline(bufA_.data(), c2, (float)std::max(0.6 / mpp_, 1.5), rgba(225, 225, 230));
            });
        }
}

void App::drawPaint(const std::vector<PaintLine>& lines, uint8_t alpha) {
    const uint32_t white = rgba(240, 240, 240, alpha), yellow = rgba(236, 196, 48, alpha);
    for (const PaintLine& pl : lines)
        for (const std::vector<P3>& run : pl.runs) {
            bufC_.resize(run.size());
            for (size_t t = 0; t < run.size(); ++t) bufC_[t] = {run[t].x, run[t].y};
            painter_.polyline(bufC_.data(), run.size(), (float)std::max(pl.width / mpp_, 0.7), pl.yellow ? yellow : white);
        }
}

// A gore, as the 3D mesh draws it: open pavement to the nose, painted.
void App::drawGore(const Gore& g) {
    const GoreSurface G = goreSurface(g);
    if (G.a.size() < 2) return;
    bufA_.resize(G.a.size());
    bufB_.resize(G.b.size());
    for (size_t k = 0; k < G.a.size(); ++k) { bufA_[k] = {G.a[k].x, G.a[k].y}; bufB_[k] = {G.b[k].x, G.b[k].y}; }
    painter_.ribbon(bufA_.data(), bufB_.data(), G.a.size(), g.b->roadClass == kCountry ? rgba(84, 84, 86) : rgba(62, 64, 68));
    drawPaint(G.lines, 255);
}

// The gores of every loaded road (recomputed when the road set changes).
const std::vector<Gore>& App::gores() {
    uint64_t h = 0;
    std::vector<const Road*> all;
    auto add = [&](const Road& r) {
        all.push_back(&r);
        h = hashCombine(h, (uint64_t)(uintptr_t)&r ^ r.xs.hash() ^ ((uint64_t)r.finalized << 1) ^ (r.roadZ.size() << 2));
    };
    for (const RoadEntry& e : roads_) add(e.road);
    for (const Road& r : ramps_) add(r);
    for (const RoadEntry& e : links_) add(e.road);
    if (h != goresSig_ || all.size() != goresCount_) {
        gores_ = branchGores(all);
        goresSig_ = h;
        goresCount_ = all.size();
    }
    return gores_;
}

// Engineer's plan view of the selected road: tangent polygon, PIs, and the
// alignment colored by element (white line, cyan clothoid, magenta arc).
void App::drawAlignmentOverlay(const Road& r, const Box& view) {
    const Alignment& al = r.align;
    for (size_t i = 0; i + 1 < al.pis.size(); ++i) painter_.dashed(al.pis[i], al.pis[i + 1], 1.2f, 5.0f, rgba(255, 255, 255, 160));
    for (size_t i = 1; i + 1 < al.pis.size(); ++i) painter_.circle(al.pis[i], 3.0f, rgba(255, 255, 255, 200));
    const double step = std::max(1.0, 3.0 * mpp_);
    for (const Element& e : al.elems) {
        const int k = std::max(2, (int)std::ceil(e.length / step) + 1);
        bufA_.resize(k);
        for (int i = 0; i < k; ++i) bufA_[i] = al.at(e.s0 + e.length * i / (k - 1)).p;
        const uint32_t col = e.type == ElemType::Line ? rgba(255, 255, 255, 150) : e.type == ElemType::Spiral ? rgba(40, 220, 245, 190) : rgba(245, 60, 205, 190);
        painter_.polyline(bufA_.data(), k, 2.5f, col);
    }
    if (!showUi_ || mpp_ > 30) return;
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    for (const Curve& c : al.curves) {
        const V2 mid = al.at(0.5 * (c.sStart + c.sEnd)).p;
        if (!view.contains(mid)) continue;
        const V2 sp = worldToScreen(mid + (c.pi - mid) * 0.0);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "R %.0f  Ls %.0f\n%.0f km/h", c.radius, c.spiralLength, c.speedKmh);
        ImVec2 ts = ImGui::CalcTextSize(buf);
        ImVec2 p0((float)sp.x + 10, (float)sp.y - ts.y * 0.5f);
        dl->AddRectFilled(ImVec2(p0.x - 3, p0.y - 2), ImVec2(p0.x + ts.x + 3, p0.y + ts.y + 2), IM_COL32(20, 20, 25, 200), 3);
        dl->AddText(p0, IM_COL32(255, 255, 255, 255), buf);
    }
}

void App::render() {
    const Box view = viewBox();
    painter_.begin(center_, mpp_, viewW_, viewH_);
    if (view3d_) {
        std::vector<View3D::RoadRef> refs;
        refs.reserve(roads_.size() + ramps_.size());
        for (size_t i = 0; i < roads_.size(); ++i) refs.push_back({i, &roads_[i].road});
        for (size_t i = 0; i < ramps_.size(); ++i) refs.push_back({(1ull << 61) | i, &ramps_[i]});
        for (size_t i = 0; i < links_.size(); ++i) refs.push_back({(1ull << 60) | i, &links_[i].road});
        v3_.viewPixelsH = viewH_;
        taa_.jitter(renderW_, renderH_, v3_.jitter);
        v3_.temporal = taa_.p.on;
        v3_.simDt = opt_.shot.empty() ? std::min(0.1, (double)ImGui::GetIO().DeltaTime) : 1.0 / 60.0;
        v3_.carBoxes.clear();
        if (Physics* ph = v3_.physics(); ph && driving_) v3_.carBoxes = ph->carBoxes();
        v3_.update(T_, *workers_, frame_, viewW_ / viewH_, refs, intersections_);
        return;
    }

    if (showTerrain_) {
        // Coarser LODs first as a fallback while finer chunks stream in.
        for (int level = std::min(terrLevel_ + 3, 16); level >= terrLevel_; --level) {
            const double S = kChunkBase * std::ldexp(1.0, level);
            for (int64_t y = (int64_t)std::floor(view.lo.y / S); y <= (int64_t)std::floor(view.hi.y / S); ++y)
                for (int64_t x = (int64_t)std::floor(view.lo.x / S); x <= (int64_t)std::floor(view.hi.x / S); ++x) {
                    auto it = chunks_.find({level, x, y});
                    if (it == chunks_.end()) continue;
                    it->second.lastUsed = frame_;
                    painter_.image(it->second.tex, {{x * S, y * S}, {(x + 1) * S, (y + 1) * S}});
                }
        }
    }

    if (showGraph_)
        for (const Edge& e : visibleEdges_)
            painter_.segment(e.a, e.b, e.key.tier ? 2.0f : 1.2f, e.key.tier ? rgba(255, 90, 60, 170) : rgba(255, 255, 255, 120));
    if (showPending_)
        for (const Edge& e : visibleEdges_)
            if (!roadIndex_.count(e.key)) painter_.dashed(e.a, e.b, 1.5f, 6.0f, rgba(30, 30, 30, 140));

    if (showRoads_) {
        std::vector<const RoadEntry*> vis;
        for (const RoadEntry& e : roads_)
            if (e.road.bounds.expanded(20 * mpp_ + e.road.nominalWidth).overlaps(view)) vis.push_back(&e);
        for (const RoadEntry& e : links_)
            if (e.road.bounds.expanded(20 * mpp_ + e.road.nominalWidth).overlaps(view)) vis.push_back(&e);
        if (selected_ >= 0) {
            const Road& r = roads_[selected_].road;
            painter_.polyline(r.pts.data(), r.pts.size(), std::max(kRoadStyle[r.roadClass].width, (float)(r.nominalWidth / mpp_)) + 12.0f, rgba(80, 220, 255, 110));
        }
        // Zoomed out: symbolic map lines. Zoomed in: real lanes and markings.
        std::vector<const RoadEntry*> simple, detail;
        for (auto* e : vis) (detailed(e->road) ? detail : simple).push_back(e);
        for (auto* e : simple) drawRoadRuns(*e, kTunnel, false);
        for (int cls = 0; cls < kRoadClasses; ++cls) {
            for (auto* e : simple) if (e->road.roadClass == cls) drawRoadRuns(*e, kGround, true);
            for (auto* e : simple) if (e->road.roadClass == cls) drawRoadRuns(*e, kGround, false);
        }
        for (int cls = 0; cls < kRoadClasses; ++cls)
            for (auto* e : simple)
                if (e->road.roadClass == cls) { drawRoadRuns(*e, kBridge, true); drawRoadRuns(*e, kBridge, false); }
        std::unordered_map<EdgeKey, rg::Claims, EdgeKeyHash> claims;  // road stretches under junction surfaces
        for (const Intersection& ix : intersections_)
            if (ix.legs.size() >= 2)
                for (const IxLegGeom& g : ix.legs) claims[g.key].push_back({g.claim0, g.claim1});
        static const rg::Claims noClaims;
        for (int cls = 0; cls < kRoadClasses; ++cls)
            for (auto* e : detail)
                if (e->road.roadClass == cls) {
                    auto it = claims.find(e->road.key);
                    drawRoadDetailed(e->road, view, it == claims.end() ? noClaims : it->second);
                }
        drawRamps(view);
        // Gores off the detailed roads (their shoulders give way to them),
        // over the ramps: their edge lines run just inside the ramp's lane.
        for (const Gore& g : gores())
            if (detailed(*g.b) && g.a->bounds.expanded(50).overlaps(view)) drawGore(g);
        // Tunnel portals: the headwall across the road at each mouth.
        for (auto* e : detail) {
            const Road& r = e->road;
            for (size_t k = 0; k + 1 < r.kind.size() && k + 1 < r.pts.size(); ++k) {
                const bool in = r.kind[k] == kGround && r.kind[k + 1] == kTunnel, out = r.kind[k] == kTunnel && r.kind[k + 1] == kGround;
                if (!in && !out) continue;
                const double sv = in ? k * r.step + 0.3 : (k + 1) * r.step - 0.3;
                const Sta q = staAt(r, sv);
                const V2 t{q.n.y, -q.n.x}, c = q.p + t * (in ? 0.4 : -0.4);
                const double side = tunnelShape(r.roadClass).side, L = r.xs.pavedEdge(1, sv) + side + 3.0, R = r.xs.pavedEdge(0, sv) + side + 3.0;
                if (!view.expanded(L + R).contains(c)) continue;
                const V2 ab[2] = {c + q.n * L, c - q.n * R};
                painter_.polyline(ab, 2, std::max(2.0f, (float)(0.8 / mpp_)), rgba(150, 150, 145));
            }
        }
        drawIntersections(view, true);
        drawOverpasses(view);
        if (selected_ >= 0) drawAlignmentOverlay(roads_[selected_].road, view);
    }

    if (showAttractors_) {
        for (const Attractor& a : visibleAttractors_[0]) {
            float r = 2.5f + 5.0f * a.importance;
            painter_.circle(a.pos, r + 1.5f, rgba(20, 20, 20, 220));
            painter_.circle(a.pos, r, rgba(255, 255, 255, 230));
        }
        for (const Attractor& a : visibleAttractors_[1]) {
            painter_.circle(a.pos, 11.0f, rgba(200, 30, 30, 230), 24);
            painter_.circle(a.pos, 8.0f, rgba(255, 255, 255, 0), 24);
        }
    }

    if (showCrossings_ && showRoads_)
        for (const RoadEntry& e : roads_)
            for (const Junction& j : e.road.junctions) {
                if (!view.expanded(20 * mpp_).contains(j.pos) || mpp_ < 1.5) continue;  // drawn as a real T when close
                painter_.circle(j.pos, 5.5f, rgba(15, 15, 15, 230));
                painter_.circle(j.pos, 3.8f, rgba(255, 205, 40));
            }
    if (showCrossings_)
        for (const CrossingPlan& c : plans_) {
            if (!view.expanded(20 * mpp_).contains(c.pos)) continue;
            painter_.circle(c.pos, 7.0f, rgba(15, 15, 15, 230));
            painter_.circle(c.pos, 5.0f, kCrossingColors[c.type]);
        }
    painter_.flush();
}

// Draw the upper road's deck again over each grade separation, so whatever
// order the classes were painted in, the bridge reads as on top.
void App::drawOverpasses(const Box& view) {
    std::vector<std::pair<const Road*, std::pair<double, double>>> decks;
    for (const CrossingPlan& c : plans_) {
        if (c.upper < 0 || !view.expanded(400).contains(c.pos)) continue;
        auto it = roadIndex_.find(c.key[c.upper]);
        if (it == roadIndex_.end() || !roads_[it->second].road.finalized) continue;
        decks.push_back({&roads_[it->second].road, {c.deck0, c.deck1}});
    }
    // Freeways bridging a town junction.
    for (const RoadEntry& e : roads_)
        if (e.road.finalized && e.road.bounds.expanded(200).overlaps(view))
            for (auto d : e.road.nodeDecks) decks.push_back({&e.road, d});
    // Lowest deck first, so stacked structures overlap the right way.
    std::sort(decks.begin(), decks.end(), [](auto& a, auto& b) {
        const double sa = 0.5 * (a.second.first + a.second.second), sb = 0.5 * (b.second.first + b.second.second);
        return a.first->profile.z(sa) < b.first->profile.z(sb);
    });
    for (auto [rp, dk] : decks) {
        const Road& r = *rp;
        const size_t n = r.pts.size();
        const size_t a = (size_t)std::clamp(std::floor(dk.first / r.step) - 1, 0.0, (double)n - 2);
        const size_t b = (size_t)std::clamp(std::ceil(dk.second / r.step) + 1, (double)a + 1, (double)n - 1);
        if (detailed(r)) {
            drawRoadPiece(r, a * r.step, b * r.step, kBridge, goreSpans(r, gores()));
        } else {
            const float w = std::max(kRoadStyle[r.roadClass].width, (float)(r.nominalWidth / mpp_));
            painter_.polyline(r.pts.data() + a, b - a + 1, w + 4.0f, rgba(20, 20, 24));
            painter_.polyline(r.pts.data() + a, b - a + 1, w, rgba(235, 235, 240));
        }
    }
}

void App::drawRamps(const Box& view) {
    const Style& fs = kRoadStyle[kFreeway];
    for (const Road& r : ramps_) {
        if (!r.bounds.expanded(50).overlaps(view)) continue;
        const size_t n = r.pts.size();
        const bool two = r.xs.traffic(1);  // a spur: one lane each way
        const double lw = r.xs.laneWidth();
        if (lw / mpp_ >= 3.0) {  // zoomed in: real lanes and markings, as any road
            const std::vector<GoreSpan> spans = goreSpans(r, gores());
            for (size_t a = 0; a + 1 < n;) {  // split by ground / bridge / tunnel
                size_t b = a + 1;
                while (b + 1 < n && r.kind[b] == r.kind[a]) ++b;
                drawRoadPiece(r, a * r.step, b * r.step, r.kind[a], spans);
                a = b;
            }
            continue;
        }
        // Map style: a thin line in the freeway's (spur: highway's) color,
        // drawn wider where a one-way ramp has two lanes.
        const Style& ms = two ? kRoadStyle[kHighway] : fs;
        const float w = two ? std::max(ms.width, (float)(2 * lw / mpp_)) : std::max(1.6f, (float)(lw / mpp_));
        std::vector<std::pair<size_t, size_t>> runs;
        for (size_t i = 0; !two && i < n; ++i) {
            if (r.xs.lanesAt(0, i * r.step) < 2) continue;
            size_t j = i;
            while (j + 1 < n && r.xs.lanesAt(0, (j + 1) * r.step) >= 2) ++j;
            if (j > i) runs.push_back({i, j});
            i = j;
        }
        const float w2 = std::max(2.8f, (float)(2 * lw / mpp_));
        painter_.polyline(r.pts.data(), n, w + 1.5f, ms.casing);
        for (auto [i, j] : runs) painter_.polyline(r.pts.data() + i, j - i + 1, w2 + 1.5f, ms.casing);
        painter_.polyline(r.pts.data(), n, w, ms.fill);
        for (auto [i, j] : runs) painter_.polyline(r.pts.data() + i, j - i + 1, w2, ms.fill);
    }
}

void App::drawIntersections(const Box& view, bool showDetail) {
    auto fan = [&](V2 c, const std::vector<V2>& loop, uint32_t col) {
        if (loop.size() < 3) return;
        bufA_.assign(loop.size() + 1, c);
        bufB_ = loop;
        bufB_.push_back(loop.front());
        painter_.ribbon(bufA_.data(), bufB_.data(), bufB_.size(), col);
    };
    auto disc = [&](V2 c, double r, uint32_t col) {
        std::vector<V2> loop;
        const int segs = std::clamp((int)(r / mpp_), 16, 72);
        for (int k = 0; k < segs; ++k) loop.push_back(c + V2{std::cos(2 * M_PI * k / segs), std::sin(2 * M_PI * k / segs)} * r);
        fan(c, loop, col);
        return loop;
    };
    const uint32_t white = rgba(240, 240, 240), yellow = rgba(236, 196, 48), concrete = rgba(205, 205, 198);
    const float lineW = (float)std::max(0.15 / mpp_, 0.7);
    for (const Intersection& ix : intersections_) {
        if (!view.expanded(150).contains(ix.pos) || ix.legs.size() < 2) continue;
        float wmax = 0;
        int top = kCountry;
        for (const IxLegGeom& g : ix.legs) { wmax = std::max(wmax, (float)(g.edgeL - g.edgeR)); top = std::max(top, g.roadClass); }
        const bool detail = showDetail && wmax / mpp_ >= 7.0;  // below any leg road going detailed (8)
        if (!detail) {
            if (ix.family == kIxRoundabout) {
                const float r = std::max(4.0f, (float)(ix.ringRadius / mpp_));
                painter_.circle(ix.pos, r + 2.0f, rgba(20, 20, 24), 24);
                painter_.circle(ix.pos, r, rgba(250, 250, 250), 24);
                painter_.circle(ix.pos, std::max(1.5f, r - 2.5f), rgba(90, 160, 80), 24);
            } else if (ix.control == kCtlSignals) {
                painter_.circle(ix.pos, 5.0f, rgba(20, 20, 24));
                painter_.circle(ix.pos, 3.5f, rgba(230, 60, 50));
            }
            continue;
        }
        const uint32_t asphalt = top == kCountry ? rgba(84, 84, 86) : rgba(62, 64, 68), shoulder = rgba(128, 128, 124);
        auto tri = [&](V2 a, V2 b, V2 c, uint32_t col) {
            const V2 A[2] = {a, a}, Bv[2] = {b, c};
            painter_.ribbon(A, Bv, 2, col);
        };
        // The same pieces as the 3D mesh: asphalt inside the lane edges,
        // shoulder bands around it, edge lines on the bands' inner side.
        const std::vector<V2> pv = pavement(ix);
        for (const auto& t : earClip(pv)) tri(pv[t[0]], pv[t[1]], pv[t[2]], asphalt);
        for (const IxEdge& e : ix.edges) {
            if (e.outer.size() < 2) continue;
            painter_.ribbon(e.outer.data(), e.lane.data(), e.outer.size(), shoulder);
            painter_.polyline(e.line.data(), e.line.size(), lineW, white);
        }
        if (ix.family == kIxRoundabout) {
            const double ri = ix.ringRadius - ix.ringWidth;
            disc(ix.pos, ri, concrete);                                    // truck apron
            disc(ix.pos, std::max(1.0, ri - 2.5), rgba(96, 140, 72));
            std::vector<V2> edge;
            for (int k = 0; k <= 48; ++k) edge.push_back(ix.pos + V2{std::cos(2 * M_PI * k / 48), std::sin(2 * M_PI * k / 48)} * ri);
            painter_.polyline(edge.data(), edge.size(), lineW, white);
        }
        for (const auto& sp : ix.splitters) {  // splitter islands and median noses
            V2 c{0, 0};
            for (V2 p : sp) c += p * (1.0 / sp.size());
            fan(c, sp, concrete);
            std::vector<V2> o = sp;
            o.push_back(sp.front());
            painter_.polyline(o.data(), o.size(), lineW, white);
        }
        for (const auto& sp : ix.noses) {
            if (sp.size() < 3) continue;
            V2 c{0, 0};
            for (V2 p : sp) c += p * (1.0 / sp.size());
            fan(c, sp, concrete);
        }
        // Inbound lanes at each mouth: a give-way line at a roundabout, a
        // stop line (and signal head) otherwise.
        for (const IxLegGeom& g : ix.legs) {
            if (ix.family == kIxRoundabout ? g.oneWay == 2 : !g.stop) continue;
            const double l0 = g.oneWay == 1 ? g.laneR + 0.3 : g.inner + 0.2, l1 = g.laneL - 0.3;
            if (l1 <= l0) continue;
            const double back = giveWayBack(ix, g);
            const V2 p[2] = {g.at(l0) - g.dir * back, g.at(l1) - g.dir * back};
            if (ix.family == kIxRoundabout) {
                painter_.dashedPolyline(p, 2, (float)std::max(0.3 / mpp_, 1.0), 0.6, 0.4, 0, white);
                continue;
            }
            painter_.segment(p[0], p[1], (float)std::max(0.45 / mpp_, 1.5), white);
            if (ix.control == kCtlSignals) {  // signal head beyond the right edge of the approach
                const V2 pole = g.at(g.edgeL + 1.0) - g.dir * 1.5;
                painter_.circle(pole, (float)std::max(0.9 / mpp_, 2.5), rgba(25, 25, 28));
                painter_.circle(pole, (float)std::max(0.45 / mpp_, 1.2), rgba(60, 220, 90));
            }
        }
        // The major road's markings carried across.
        if (ix.through.size() >= 2) {
            if (ix.throughDouble) {
                for (double o : {-0.12, 0.12}) {
                    std::vector<V2> l;
                    for (size_t k = 0; k < ix.through.size(); ++k) {
                        const V2 d = ix.through[std::min(k + 1, ix.through.size() - 1)] - ix.through[k ? k - 1 : 0];
                        l.push_back(ix.through[k] + normalize(V2{-d.y, d.x}) * o);
                    }
                    painter_.polyline(l.data(), l.size(), lineW, yellow);
                }
            } else {
                painter_.dashedPolyline(ix.through.data(), ix.through.size(), lineW, kDashOn, kDashPeriod - kDashOn, 0, yellow);
            }
        }
        for (const auto& ln : ix.throughLanes) painter_.dashedPolyline(ln.data(), ln.size(), lineW, kDashOn, kDashPeriod - kDashOn, 0, white);
    }
}

void App::drawProfile(const RoadEntry& entry) {
    const Road& r = entry.road;
    const size_t n = r.pts.size();
    float zmin = 1e9f, zmax = -1e9f;
    for (size_t i = 0; i < n; ++i) {
        zmin = std::min({zmin, r.terrainZ[i], r.roadZ[i]});
        zmax = std::max({zmax, r.terrainZ[i], r.roadZ[i]});
    }
    zmin = std::min(zmin, 0.0f) - 10;
    zmax += 10;
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImVec2 size(std::max(200.0f, ImGui::GetContentRegionAvail().x), 170);
    ImGui::InvisibleButton("profile", size);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, ImVec2(p0.x + size.x, p0.y + size.y), IM_COL32(25, 25, 30, 255));
    std::vector<float> s(n, 0.0f);
    for (size_t i = 1; i < n; ++i) s[i] = s[i - 1] + (float)dist(r.pts[i - 1], r.pts[i]);
    const float len = std::max(1.0f, s.back());
    auto P = [&](size_t i, float z) {
        return ImVec2(p0.x + s[i] / len * size.x, p0.y + size.y - (z - zmin) / (zmax - zmin) * size.y);
    };
    if (zmin < 0) {
        float y = p0.y + size.y - (0 - zmin) / (zmax - zmin) * size.y;
        dl->AddRectFilled(ImVec2(p0.x, y), ImVec2(p0.x + size.x, p0.y + size.y), IM_COL32(50, 90, 150, 255));
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        ImVec2 a = P(i, r.terrainZ[i]), b = P(i + 1, r.terrainZ[i + 1]);
        dl->AddQuadFilled(a, b, ImVec2(b.x, p0.y + size.y), ImVec2(a.x, p0.y + size.y), IM_COL32(110, 120, 90, 255));
    }
    // Crossings: a tick at the station, colored by type.
    for (int pid : entry.plans) {
        const CrossingPlan& c = plans_[pid];
        const int k = c.key[0] == r.key ? 0 : 1;
        const float x = p0.x + (float)(c.station[k] / len) * size.x;
        const uint32_t col = kCrossingColors[c.type];
        dl->AddLine(ImVec2(x, p0.y), ImVec2(x, p0.y + size.y), IM_COL32(col & 255, (col >> 8) & 255, (col >> 16) & 255, 120), 1.0f);
    }
    // Base profile (before crossing constraints), faint, under the final one.
    if (r.baseZ.size() == n)
        for (size_t i = 0; i + 1 < n; ++i)
            dl->AddLine(P(i, r.baseZ[i]), P(i + 1, r.baseZ[i + 1]), IM_COL32(150, 150, 160, 160), 1.0f);
    for (size_t i = 0; i + 1 < n; ++i) {
        ImU32 col = r.kind[i] == kBridge ? IM_COL32(240, 240, 255, 255)
                  : r.kind[i] == kTunnel ? IM_COL32(230, 80, 80, 255)
                                         : IM_COL32(250, 200, 80, 255);
        dl->AddLine(P(i, r.roadZ[i]), P(i + 1, r.roadZ[i + 1]), col, 2.0f);
    }
    ImGui::TextDisabled("elevation %.0f .. %.0f m   yellow = on grade, white = bridge, red = tunnel, grey = before crossings", zmin + 10, zmax - 10);

    // Crossings list and a close-up of one of them.
    if (!entry.plans.empty()) {
        profileCrossing_ = std::clamp(profileCrossing_, 0, (int)entry.plans.size() - 1);
        auto label = [&](int i) {
            const CrossingPlan& c = plans_[entry.plans[i]];
            const int k = c.key[0] == r.key ? 0 : 1;
            const char* role = c.upper < 0 ? "meets" : c.upper == k ? "over" : "under";
            char buf[160];
            std::snprintf(buf, sizeof(buf), "km %.2f  %s, %s the other road, %.0f deg%s", c.station[k] / 1000.0,
                          kCrossingNames[c.type], role, c.angleDeg,
                          c.moved == k ? (std::string(", moved ") + std::to_string((int)std::lround(c.shift)) + " m").c_str() : "");
            return std::string(buf);
        };
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##crossing", label(profileCrossing_).c_str())) {
            for (int i = 0; i < (int)entry.plans.size(); ++i)
                if (ImGui::Selectable((label(i) + "##x" + std::to_string(i)).c_str(), profileCrossing_ == i)) profileCrossing_ = i;
            ImGui::EndCombo();
        }
        const CrossingPlan& c = plans_[entry.plans[profileCrossing_]];
        const int k = c.key[0] == r.key ? 0 : 1;
        const double sc = c.station[k], half = 800;
        const double sa = std::max(0.0, sc - half), sb = std::min(r.align.length, sc + half);
        float lo = 1e9f, hi = -1e9f;
        for (double t = sa; t <= sb; t += r.step) {
            const size_t i = std::min(n - 1, (size_t)std::lround(t / r.step));
            lo = std::min({lo, r.terrainZ[i], r.roadZ[i], r.baseZ[i]});
            hi = std::max({hi, r.terrainZ[i], r.roadZ[i], r.baseZ[i]});
        }
        float otherZ = c.baseZ[1 - k];
        if (auto it = roadIndex_.find(c.key[1 - k]); it != roadIndex_.end())
            otherZ = (float)roads_[it->second].road.profile.z(c.station[1 - k]);
        lo = std::min(lo, otherZ) - 6;
        hi = std::max(hi, otherZ) + 6;
        ImVec2 q0 = ImGui::GetCursorScreenPos();
        ImVec2 qs(size.x, 150);
        ImGui::InvisibleButton("closeup", qs);
        dl->AddRectFilled(q0, ImVec2(q0.x + qs.x, q0.y + qs.y), IM_COL32(25, 25, 30, 255));
        auto Q = [&](double t, double z) {
            return ImVec2(q0.x + (float)((t - sa) / (sb - sa)) * qs.x, q0.y + qs.y - (float)((z - lo) / (hi - lo)) * qs.y);
        };
        for (double t = sa; t + r.step <= sb; t += r.step) {
            const size_t i = std::min(n - 2, (size_t)std::lround(t / r.step));
            ImVec2 a = Q(t, r.terrainZ[i]), b = Q(t + r.step, r.terrainZ[i + 1]);
            dl->AddQuadFilled(a, b, ImVec2(b.x, q0.y + qs.y), ImVec2(a.x, q0.y + qs.y), IM_COL32(110, 120, 90, 255));
        }
        for (double t = sa; t + r.step <= sb; t += r.step) {
            const size_t i = std::min(n - 2, (size_t)std::lround(t / r.step));
            dl->AddLine(Q(t, r.baseZ[i]), Q(t + r.step, r.baseZ[i + 1]), IM_COL32(150, 150, 160, 160), 1.0f);
        }
        for (double t = sa; t + 1 <= sb; t += 1.0) {
            const size_t i = std::min(n - 1, (size_t)std::lround(t / r.step));
            ImU32 col = r.kind[i] == kBridge ? IM_COL32(240, 240, 255, 255)
                      : r.kind[i] == kTunnel ? IM_COL32(230, 80, 80, 255)
                                             : IM_COL32(250, 200, 80, 255);
            dl->AddLine(Q(t, r.profile.z(t)), Q(t + 1, r.profile.z(t + 1)), col, 2.0f);
        }
        // VPIs and their vertical curves.
        for (const VPI& v : r.profile.vpis) {
            if (v.s < sa || v.s > sb) continue;
            ImVec2 p = Q(v.s, v.z);
            dl->AddCircleFilled(p, 3.0f, IM_COL32(255, 120, 220, 255));
            if (v.L > 0) {
                dl->AddLine(Q(v.s - v.L / 2, r.profile.z(v.s - v.L / 2)), ImVec2(Q(v.s - v.L / 2, 0).x, q0.y + qs.y), IM_COL32(255, 120, 220, 70));
                dl->AddLine(Q(v.s + v.L / 2, r.profile.z(v.s + v.L / 2)), ImVec2(Q(v.s + v.L / 2, 0).x, q0.y + qs.y), IM_COL32(255, 120, 220, 70));
            }
        }
        // The other road, in section: a slab as wide as it is along this road.
        const double w = c.halfWidth[1 - k] / std::sin(std::max(20.0, (double)c.angleDeg) * M_PI / 180.0);
        dl->AddRectFilled(Q(sc - w, otherZ + 1.2), Q(sc + w, otherZ), IM_COL32(120, 200, 255, 230));
        ImGui::TextDisabled("close-up +-%.0f m: other road (blue) at %.1f m, this road at %.1f m (%.1f m apart); pink = VPIs, vertical curves",
                            half, otherZ, r.profile.z(sc), r.profile.z(sc) - otherZ);
    }

    // Curvature diagram: trapezoids = clothoid / arc / clothoid.
    float kmax = 1e-6f;
    for (float k : r.curvature) kmax = std::max(kmax, std::abs(k));
    ImVec2 c0 = ImGui::GetCursorScreenPos();
    ImVec2 csz(size.x, 80);
    ImGui::InvisibleButton("curvature", csz);
    dl->AddRectFilled(c0, ImVec2(c0.x + csz.x, c0.y + csz.y), IM_COL32(25, 25, 30, 255));
    const float mid = c0.y + csz.y * 0.5f;
    dl->AddLine(ImVec2(c0.x, mid), ImVec2(c0.x + csz.x, mid), IM_COL32(90, 90, 100, 255));
    for (size_t i = 0; i + 1 < n; ++i)
        dl->AddLine(ImVec2(c0.x + s[i] / len * csz.x, mid - r.curvature[i] / kmax * csz.y * 0.45f),
                    ImVec2(c0.x + s[i + 1] / len * csz.x, mid - r.curvature[i + 1] / kmax * csz.y * 0.45f),
                    IM_COL32(40, 220, 245, 255), 1.5f);
    ImGui::TextDisabled("curvature (up = left), peak 1/%.0f m;  superelevation follows it, max %.1f%%", 1.0f / kmax,
                        100.0f * *std::max_element(r.bank.begin(), r.bank.end(), [](float x, float y) { return std::abs(x) < std::abs(y); }));
}

void App::drawUi() {
    ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("roadgen");
    if (view3d_) {
        const Camera3D& c = v3_.cam;
        ImGui::Text("%.0f fps   3D   speed %.0f m/s   (C: drive)", io.Framerate, flySpeed_);
        if (Physics* ph = v3_.physics(); ph && driving_)
            ImGui::Text("driving: %.0f km/h   gear %d   %.0f rpm   (W/S, A/D, space: handbrake, R: right it, C: out)", ph->carSpeed() * 3.6,
                        ph->carGear(), ph->carRpm());
        ImGui::Text("camera %.2f, %.2f km   %.0f m (%.0f above ground)", c.xy.x / 1000, c.xy.y / 1000, c.z,
                    c.z - std::max(T_.height(c.xy.x, c.xy.y), T_.water(c.xy.x, c.xy.y)));
        ImGui::Text("frame %.2f ms (60-frame mean)", io.Framerate > 0 ? 1000.0f / io.Framerate : 0.0f);
        ImGui::SameLine();
        if (ImGui::Checkbox("vsync", &vsync_)) applyPresentMode();
        ImGui::Text("terrain nodes %d   tiles pending %d", v3_.drawnNodes(), v3_.pendingTiles());
        ImGui::Text("triangles: terrain %.2fM  water %.2fM (%d nodes)", v3_.terrainTriangles() / 1e6, v3_.waterTriangles() / 1e6,
                    v3_.drawnWaterNodes());
        ImGui::SameLine();
        ImGui::Checkbox("water", &v3_.drawWater);
        ImGui::Text("road meshes %d (+%d to build)   routing %d", v3_.drawnRoads(), v3_.pendingMeshes(), roadInflight_);
        ImGui::Text("triangles: terrain %lld, roads %lld, bridges %lld", (long long)v3_.terrainTriangles(), (long long)v3_.roadTriangles(),
                    (long long)v3_.bridgeTriangles());
        ImGui::TextDisabled("drag: look  WASD: move  Q/E: down/up  shift: fast  wheel: speed  F: wireframe  V: 2D  H: hide UI");
        float vd = (float)(v3_.viewDistance / 1000), rd = (float)(v3_.roadDistance / 1000);
        if (ImGui::SliderFloat("view distance (km)", &vd, 5, 200, "%.0f")) v3_.viewDistance = vd * 1000;
        ImGui::Checkbox("wireframe (F)", &v3_.wireframe);
        if (ImGui::SliderFloat("road distance (km)", &rd, 2, 20, "%.0f")) v3_.roadDistance = rd * 1000;
        if (ImGui::CollapsingHeader("Ground texture")) {
            ImGui::Checkbox("ground textures (grass)", &v3_.groundTexture);
            int rep = (int)std::lround(std::log2(std::max(0.25f, v3_.groundTile)));
            if (ImGui::SliderInt("repeat (m, power of 2)", &rep, -2, 5, "")) v3_.groundTile = std::ldexp(1.0f, rep);
            ImGui::SameLine();
            ImGui::Text("%.2f m", v3_.groundTile);
            ImGui::SliderFloat("repeat grows from (m)", &v3_.groundScaleFrom, 1.0f, 500.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("repeat growth rate", &v3_.groundScaleRate, 0.0f, 1.0f, "%.2f");
            ImGui::SliderFloat("normal map strength", &v3_.groundNormal, 0.0f, 8.0f, "%.2f");
        }
        v3_.grass.ui();
        v3_.flowers.ui();
        v3_.trees.ui();
        v3_.sky.ui();
        v3_.shadows.ui();
        v3_.water.ui();
        v3_.rays.ui();
        v3_.ssao.ui();
        v3_.headlights.ui();
        signalsUi(v3_.signals);
        v3_.windLines.ui();
        post_.ui();
        if (ImGui::CollapsingHeader("Anti-aliasing")) {
            ImGui::Text("MSAA: %dx (--msaa or --aa at launch)", (int)(samples_ == SDL_GPU_SAMPLECOUNT_4 ? 4 : samples_ == SDL_GPU_SAMPLECOUNT_2 ? 2 : 1));
            taa_.ui();
        }
        ImGui::End();
        return;
    }
    V2 cw = screenToWorld(io.MousePos.x, io.MousePos.y);
    ImGui::Text("%.0f fps   %.1f m/pt   terrain LOD %d", io.Framerate, mpp_, terrLevel_);
    ImGui::Text("cursor %.1f, %.1f km   h = %.0f m", cw.x / 1000, cw.y / 1000, T_.height(cw));
    ImGui::Text("roads %zu (%.0f ms avg)  routing %d (+%d waiting)  terrain %d", roads_.size(),
                roads_.empty() ? 0.0 : routeMsTotal_ / roads_.size(), roadInflight_, waitingOnDeps_, terrInflight_);
    ImGui::TextDisabled("drag: pan  wheel: zoom  click road: profile  R: new seed  G: graph  V: 3D  H: hide UI");

    if (ImGui::CollapsingHeader("Layers", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Checkbox("terrain", &showTerrain_); ImGui::SameLine();
        ImGui::Checkbox("attractors", &showAttractors_); ImGui::SameLine();
        ImGui::Checkbox("graph", &showGraph_);
        ImGui::Checkbox("roads", &showRoads_); ImGui::SameLine();
        ImGui::Checkbox("crossings", &showCrossings_); ImGui::SameLine();
        ImGui::Checkbox("unrouted", &showPending_); ImGui::SameLine();
        ImGui::Checkbox("woods", &edit_.showWilds);
    }
    if (ImGui::CollapsingHeader("Crossings", ImGuiTreeNodeFlags_DefaultOpen)) {
        for (int t = 0; t < kCrossingTypes; ++t) {
            uint32_t c = kCrossingColors[t];
            ImGui::ColorButton(kCrossingNames[t], ImVec4((c & 255) / 255.f, ((c >> 8) & 255) / 255.f, ((c >> 16) & 255) / 255.f, 1),
                               ImGuiColorEditFlags_NoTooltip, ImVec2(12, 12));
            ImGui::SameLine();
            ImGui::Text("%-26s %d", kCrossingNames[t], crossingCount_[t]);
        }
    }
    ImGui::ColorButton("junction", ImVec4(1.0f, 0.8f, 0.16f, 1), ImGuiColorEditFlags_NoTooltip, ImVec2(12, 12));
    ImGui::SameLine();
    ImGui::Text("%-26s %d", "branch junction", junctionCount_);
    {
        int sig = 0;
        for (const Intersection& ix : intersections_) sig += ix.control == kCtlSignals;
        ImGui::Text("intersections: %d T, %d crossroads (%d signals), %d roundabouts", ixCount_[kIxTee], ixCount_[kIxCross], sig,
                    ixCount_[kIxRoundabout]);
        ImGui::Text("interchanges: %d diamond (%d dogbone), %d parclo, %d trumpet", diamonds_, dogbones_, parclos_, trumpets_);
        ImGui::Text("system interchanges: %d cloverleaf, %d freeway T", cloverleafs_, freewayTs_);
    }
    if (visibleUnfinal_ > 0) ImGui::TextDisabled("%d profiles waiting for roads that may cross them", visibleUnfinal_);
    if (unmetConstraints_ > 0) ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "%d crossing constraints not met", unmetConstraints_);
    if (ImGui::CollapsingHeader("World", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::InputScalar("seed", ImGuiDataType_U64, &edit_.seed);
        ImGui::SameLine();
        if (ImGui::Button("random")) edit_.seed = std::random_device{}() | ((uint64_t)std::random_device{}() << 32);
        ImGui::Checkbox("contour lines", &edit_.contours);
    }
    ImGui::End();

    if (selected_ >= 0) {
        const Road& r = roads_[selected_].road;
        bool open = true;
        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 540, std::max(10.0f, io.DisplaySize.y - 720)), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(530, 710), ImGuiCond_FirstUseEver);
        ImGui::Begin("selected road", &open);
        ImGui::Text("%s  (tier %d)  importance %.2f", roadClassName(r.roadClass), r.key.tier, r.importance);
        ImGui::Text("length %.1f km  (straight %.1f km, x%.2f)", r.length / 1000, r.straightLength / 1000, r.length / r.straightLength);
        ImGui::Text("bridges %.2f km   tunnels %.2f km   max grade %.1f%%", r.bridgeLength / 1000, r.tunnelLength / 1000, r.maxGrade * 100);
        {
            const CrossSection& xs = r.xs;
            double mmin = 1e9, mmax = 0;
            for (size_t i = 0; i < r.pts.size(); ++i) {
                const double m = xs.median(i * r.step);
                mmin = std::min(mmin, m);
                mmax = std::max(mmax, m);
            }
            const int added = std::max(xs.count(0, LaneKind::Aux), xs.count(1, LaneKind::Aux));
            ImGui::Text("%d+%d lanes x %.2f m%s%s", xs.count(0, LaneKind::Driving), xs.count(1, LaneKind::Driving), xs.laneWidth(),
                        added ? " (+ added lanes)" : "", xs.divided() ? "" : ", undivided");
            if (xs.divided()) ImGui::SameLine(), ImGui::Text(", median %.0f-%.0f m", mmin, mmax);
            ImGui::Text("%zu curves, tightest R %.0f m, %d below design speed (%.0f km/h)", r.align.curves.size(), r.minRadius,
                        r.advisoryCurves, P_.style[r.roadClass].designSpeed);
        }
        {
            std::string ends;
            auto endText = [&](bool atStart) {
                for (const Junction& j : r.junctions)
                    if (j.atStart == atStart) return std::string("T off ") + roadClassName(roads_[roadIndex_.at(j.other)].road.roadClass) + " (stop)";
                const NodeEnd& ne = r.ends[atStart ? 0 : 1];
                if (!ne.present) return std::string("dead end");
                if (ne.freewayOver) return std::string("over the town junction (level ") + std::to_string(ne.overLevel) + ")";
                std::string t = ne.family == kIxJoint ? "joins the next road" : kIxNames[ne.family];
                if (ne.family == kIxTee || ne.family == kIxCross)
                    t += ne.control == kCtlSignals ? ", signals" : ne.major ? ", priority" : ", stop";
                if (ne.leftBay) t += ", left-turn lane";
                return t;
            };
            ImGui::Text("start: %s", endText(true).c_str());
            ImGui::Text("end:   %s", endText(false).c_str());
            ImGui::Text("respects %zu earlier roads", net_->dependencies(Edge{r.key, r.nodeA, r.nodeB, r.importance, 0, 0, r.roadClass}).size());
        }
        ImGui::TextDisabled("A* expanded %d nodes in %.0f ms", r.expanded, r.ms);
        drawProfile(roads_[selected_]);
        ImGui::End();
        if (!open) selected_ = -1;
    }
}

void App::run() {
    // Pan test watchdog: a frame stuck for 8 s is a hang; sample every
    // thread's stack (macOS `sample`) and quit.
    std::thread dog;
    std::atomic<bool> dogStop{false};
    if (opt_.pan > 0)
        dog = std::thread([&] {
            while (!dogStop) {
                SDL_Delay(500);
                const uint64_t b = panBeat_.load();
                if (b && SDL_GetTicks() - b > 8000) {
                    std::printf("HANG at frame %llu, center (%.0f,%.0f) mpp %.0f; sampling\n", (unsigned long long)frame_, center_.x, center_.y, mpp_);
                    std::fflush(stdout);
                    char cmd[256];
                    std::snprintf(cmd, sizeof cmd, "sample %d 3 -file /private/tmp/claude-501/s/985425415218/scratchpad/hang.txt >/dev/null 2>&1", (int)getpid());
                    std::system(cmd);
                    std::_Exit(3);
                }
            }
        });
    struct DogJoin { std::thread& t; std::atomic<bool>& s; ~DogJoin() { s = true; if (t.joinable()) t.join(); } } dogJoin{dog, dogStop};
    while (running_) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL3_ProcessEvent(&ev);
            if (ev.type == SDL_EVENT_QUIT || ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) running_ = false;
        }
        ++frame_;
        // Screenshots render unthrottled: don't let the main loop starve the workers.
        if (!opt_.shot.empty()) SDL_Delay(1);
        const uint64_t nowMs = SDL_GetTicks();
        if (!opt_.shot.empty() && nowMs - shotStatusMs_ >= 10000) {
            shotStatusMs_ = nowMs;
            // A screenshot that never settles: say what it's waiting for.
            std::printf("frame %llu: missing %d, waiting on deps %d, unfinal visible %d, routing %d (+%zu pending), terrain %d\n",
                        (unsigned long long)frame_, missing_, waitingOnDeps_, visibleUnfinal_, roadInflight_, roadPending_.size(), terrInflight_);
            for (const Edge& v : visibleEdges_) {
                auto it = roadIndex_.find(v.key);
                if (it == roadIndex_.end() || roads_[it->second].road.finalized) continue;
                const RoadEntry& e = roads_[it->second];
                int unrouted = 0, hosts = 0;
                for (const Edge& x : e.reach) unrouted += !roadIndex_.count(x.key);
                for (const Junction& j : e.road.junctions) {
                    auto h = roadIndex_.find(j.other);
                    hosts += h == roadIndex_.end() || !roads_[h->second].road.finalized;
                }
                std::printf("   t%d (%lld,%lld)-(%lld,%lld): %d of %zu reach unrouted, %d hosts not final\n", v.key.tier,
                            (long long)v.key.ax, (long long)v.key.ay, (long long)v.key.bx, (long long)v.key.by, unrouted, e.reach.size(), hosts);
            }
            if (nowMs >= 180000 && opt_.pan == 0) { std::printf("giving up\n"); break; }
        }
        drainResults();
        if (opt_.pan > 0) {
            static uint64_t lastMs = 0;
            if (lastMs && nowMs - lastMs > 500)
                std::printf("SLOW frame %llu: %llu ms at (%.0f,%.0f) mpp %.0f\n", (unsigned long long)frame_, (unsigned long long)(nowMs - lastMs),
                            center_.x, center_.y, mpp_);
            lastMs = nowMs;
            // Drag about like a user: a wandering path, now and then a jump.
            panBeat_.store(nowMs);
            // Drag for 40 frames, then let things load for a while.
            const bool moving = frame_ % 400 < 40;
            const double t = frame_ * 0.013;
            if (moving) {
                center_.x += opt_.panSpeed * std::cos(t + std::sin(t * 0.37) * 2.0);
                center_.y += opt_.panSpeed * std::sin(t * 1.3 + std::cos(t * 0.21));
            }
            SDL_Delay(moving ? 0 : 5);
            if (frame_ % 400 == 0) mpp_ = (frame_ / 400) % 3 == 0 ? 8.0 : (frame_ / 400) % 3 == 1 ? 40.0 : 120.0;
            if (frame_ % 400 == 0) std::printf("pan frame %llu at (%.0f,%.0f) mpp %.0f roads %zu ramps %zu\n", (unsigned long long)frame_, center_.x,
                                              center_.y, mpp_, roads_.size(), ramps_.size());
        }

        int ww, wh, fw, fh;
        SDL_GetWindowSize(win_, &ww, &wh);
        SDL_GetWindowSizeInPixels(win_, &fw, &fh);
        if (!opt_.shot.empty()) {  // a hidden window may not report its pixel density
            const float d = std::max(SDL_GetWindowPixelDensity(win_), SDL_GetWindowDisplayScale(win_));
            fw = (int)std::lround(ww * d);
            fh = (int)std::lround(wh * d);
        }
        viewW_ = std::max(1, ww);
        viewH_ = std::max(1, wh);

        ImGui_ImplSDLGPU3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();
        if (opt_.shot.empty()) handleInput();
        if (showUi_) drawUi();
        if (autoApply_ && !(edit_ == P_) && !ImGui::IsAnyItemActive()) applyParams(edit_);

        prof_.active = !opt_.shot.empty() && opt_.profile > 0 && prof_.started && prof_.k < opt_.profile;
        const uint64_t cpu0 = SDL_GetTicksNS();
        const int issued = updateWorld();
        const uint64_t cpu1 = SDL_GetTicksNS();

        render();
        if (prof_.active) prof_.add("cpu: world update (roads, tiles)", (cpu1 - cpu0) / 1e6), prof_.add("cpu: 3D update (culling, planning)", (SDL_GetTicksNS() - cpu1) / 1e6);
        ImGui::Render();
        ImDrawData* dd = ImGui::GetDrawData();

        SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(gpu_.device());
        SDL_GPUTexture* target = nullptr;
        uint32_t tw = (uint32_t)fw, th = (uint32_t)fh;
        // Driving: the Panini projection (a wider view, its sides squeezed;
        // straight ahead as big as ever), else the plain 60 degrees.
        {
            const bool drive = driving_ && view3d_;
            const double fov = std::clamp(drive ? (double)post_.p.driveFov : 60.0, 20.0, 120.0) * M_PI / 180.0;
            v3_.cam.fovY = post_.setPanini(drive ? post_.p.panini : 0.0, fov, (double)std::max(1, fw) / std::max(1, fh));
        }
        if (!opt_.shot.empty()) {
            if (!offscreen_ || offW_ != tw || offH_ != th) {
                if (offscreen_) SDL_ReleaseGPUTexture(gpu_.device(), offscreen_);
                offscreen_ = gpu_.texture(tw, th, colorFormat_, SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER);
                offW_ = tw;
                offH_ = th;
            }
            target = offscreen_;
        } else if (!SDL_WaitAndAcquireGPUSwapchainTexture(cmd, win_, &target, &tw, &th) || !target) {
            SDL_SubmitGPUCommandBuffer(cmd);  // minimized: nothing to draw into
            continue;
        }
        ensureTargets(tw, th);
        if (prof_.active) {
            prof_.t = SDL_GetTicksNS();
            profMark(cmd, "(the GPU's work queued before the frame: none, or the line below is off)");
            profMark(cmd, "(an empty submit and wait: each line's overhead)");
            v3_.profMark = [this](SDL_GPUCommandBuffer*& c, const char* n) { profMark(c, n); };
        } else
            v3_.profMark = nullptr, v3_.profSplit = nullptr;
        painter_.upload();
        gpu_.flushUploads(cmd);
        if (prof_.active) profMark(cmd, "uploads");
        if (view3d_) v3_.prepare(cmd);
        if (showUi_) Imgui_ImplSDLGPU3_PrepareDrawData(dd, cmd);
        {
            SDL_GPUColorTargetInfo ct{};
            ct.texture = msaa_ ? msaa_ : target;
            ct.clear_color = {0.16f, 0.17f, 0.19f, 1.0f};
            ct.load_op = SDL_GPU_LOADOP_CLEAR;
            ct.store_op = msaa_ ? SDL_GPU_STOREOP_RESOLVE : SDL_GPU_STOREOP_STORE;
            ct.resolve_texture = msaa_ ? target : nullptr;
            SDL_GPUTexture* scene3d = hdr_;  // (what the post passes read: TAA's result when on)
            if (view3d_) {  // 3D scene with depth (linear light), exposed and tone-mapped into the target with the UI on top
                SDL_GPUColorTargetInfo ct{};
                ct.texture = hdrMsaa_ ? hdrMsaa_ : hdr_;
                ct.clear_color = {0.40f, 0.56f, 0.75f, 1.0f};
                ct.load_op = SDL_GPU_LOADOP_CLEAR;
                ct.store_op = SDL_GPU_STOREOP_STORE;
                SDL_GPUDepthStencilTargetInfo dt{};
                dt.texture = depth_;
                dt.clear_depth = 0.0f;  // reversed-Z
                dt.load_op = SDL_GPU_LOADOP_CLEAR;
                dt.store_op = SDL_GPU_STOREOP_STORE;  // (the see-through pass tests against it)
                dt.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
                dt.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
                // The opaque pass: colour and distance, both resolved at its end
                // (without MSAA drawn straight into the copies; the colour then
                // copied into the target).
                SDL_GPUColorTargetInfo cts[2] = {ct, {}};
                cts[1].texture = distMsaa_ ? distMsaa_ : sceneDist_;
                cts[1].clear_color = {65000.0f, 0, 0, 0};
                cts[1].load_op = SDL_GPU_LOADOP_CLEAR;
                if (hdrMsaa_) {
                    cts[0].store_op = SDL_GPU_STOREOP_RESOLVE_AND_STORE, cts[0].resolve_texture = sceneColor_;
                    cts[1].store_op = prof_.active ? SDL_GPU_STOREOP_RESOLVE_AND_STORE : SDL_GPU_STOREOP_RESOLVE, cts[1].resolve_texture = sceneDist_;
                } else {
                    cts[0].texture = sceneColor_;
                    cts[1].store_op = SDL_GPU_STOREOP_STORE;
                }
                SDL_GPURenderPass* p3 = SDL_BeginGPURenderPass(cmd, cts, 2, &dt);
                if (prof_.active)  // (the opaque pass ended there and begun again: what it holds kept)
                    v3_.profSplit = [&](SDL_GPUCommandBuffer*& c, const char* n) {
                        SDL_EndGPURenderPass(p3);
                        profMark(c, n);
                        SDL_GPUColorTargetInfo again[2] = {cts[0], cts[1]};
                        again[0].load_op = again[1].load_op = SDL_GPU_LOADOP_LOAD;
                        SDL_GPUDepthStencilTargetInfo d2 = dt;
                        d2.load_op = SDL_GPU_LOADOP_LOAD;
                        p3 = SDL_BeginGPURenderPass(c, again, 2, &d2);
                        return p3;
                    };
                v3_.render(cmd, p3, [&] {
                    SDL_EndGPURenderPass(p3);
                    if (prof_.active) profMark(cmd, "opaque: sky, clouds over (and the resolve)");
                    // (The opaque colour into the scene's target, to draw on: with the ambient occlusion, or plainly.)
                    const bool ao = !hdrMsaa_ && v3_.renderAo(cmd, hdr_, renderW_, renderH_, taa_.p.on);
                    if (ao && prof_.active) profMark(cmd, "ambient occlusion (and the copy)");
                    if (!hdrMsaa_ && !ao) {
                        SDL_GPUBlitInfo bi{};
                        bi.source.texture = sceneColor_, bi.source.w = renderW_, bi.source.h = renderH_;
                        bi.destination.texture = hdr_, bi.destination.w = renderW_, bi.destination.h = renderH_;
                        bi.load_op = SDL_GPU_LOADOP_DONT_CARE;
                        bi.filter = SDL_GPU_FILTER_NEAREST;
                        SDL_BlitGPUTexture(cmd, &bi);
                    }
                }, [&]() -> SDL_GPURenderPass* {
                    SDL_GPUColorTargetInfo c2 = ct;
                    c2.load_op = SDL_GPU_LOADOP_LOAD;
                    if (hdrMsaa_) c2.store_op = SDL_GPU_STOREOP_RESOLVE, c2.resolve_texture = hdr_;
                    SDL_GPUDepthStencilTargetInfo d2 = dt;
                    d2.load_op = SDL_GPU_LOADOP_LOAD, d2.store_op = SDL_GPU_STOREOP_DONT_CARE;
                    p3 = SDL_BeginGPURenderPass(cmd, &c2, 1, &d2);
                    return p3;
                });
                SDL_EndGPURenderPass(p3);
                v3_.profSplit = nullptr;
                if (prof_.active) profMark(cmd, "water: surface, wires (see-through)");
                {
                    float disc[3];
                    v3_.sky.sunDisc(disc);
                    post_.setSun(v3_.viewProj(), v3_.sky.sun(), disc, tw, th);
                }
                v3_.renderRays(cmd, hdr_, renderW_, renderH_);
                if (prof_.active) profMark(cmd, "light shafts");
                {
                    Taa::Frame tf{v3_.camF(), v3_.camR(), v3_.camU(), v3_.viewProjFlat(), v3_.cam.xy.x, v3_.cam.xy.y, v3_.cam.z, {v3_.jitter[0], v3_.jitter[1]}};
                    if (taa_.p.on) v3_.renderMotion(cmd);
                    static const bool noMotion = std::getenv("RG_NOMOTION") != nullptr;  // (testing: the camera's motion only)
                    scene3d = taa_.resolve(cmd, hdr_, sceneDist_, renderW_, renderH_, tw, th, tf, noMotion ? nullptr : v3_.motion());
                }
                if (prof_.active && taa_.p.on) profMark(cmd, "taa");
                post_.noFlare = v3_.inCockpit();
                post_.expose(cmd, hdr_, !opt_.shot.empty());  // (the exposure, bloom and flare from the render-size scene: soft anyway)
                if (prof_.active) profMark(cmd, "post: exposure, bloom, flare");
            }
            SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
            if (view3d_) post_.tonemap(cmd, pass, scene3d);  // (covers the target: what it held doesn't matter)
            painter_.draw(cmd, pass);
            if (showUi_) ImGui_ImplSDLGPU3_RenderDrawData(dd, cmd, pass);
            SDL_EndGPURenderPass(pass);
        }

        const bool idle = frame_ > 5 && issued == 0 && missing_ == 0 && terrInflight_ == 0 && roadInflight_ == 0 &&
                          (!view3d_ || (v3_.pendingTiles() == 0 && v3_.pending() == 0));
        if (!opt_.shot.empty() && idle && opt_.select && selected_ < 0 && !roads_.empty()) {
            double best = 1e300;
            const V2 focus = view3d_ ? v3_.cam.xy : center_;
            size_t bestSample = 0;
            for (int i = 0; i < (int)roads_.size(); ++i)
                for (size_t k = 0; k < roads_[i].road.pts.size(); ++k)
                    if (dist(roads_[i].road.pts[k], focus) < best) { best = dist(roads_[i].road.pts[k], focus); selected_ = i; bestSample = k; }
            if (view3d_) {  // stand back from that point of the road, looking at it (yaw relative to the road)
                const Road& r = roads_[selected_].road;
                const size_t n = r.pts.size(), a = bestSample > 0 ? bestSample - 1 : 0, b = std::min(n - 1, bestSample + 1);
                const V2 t = normalize(r.pts[b] - r.pts[a]);
                Camera3D& c = v3_.cam;
                c.yaw = std::atan2(t.y, t.x) + opt_.cam[3] * M_PI / 180;
                c.pitch = opt_.cam[4] * M_PI / 180;
                const V2 look{std::cos(c.yaw), std::sin(c.yaw)};
                const double back = std::max(30.0, opt_.cam[2] * 2.5);
                c.xy = r.pts[bestSample] - look * back;
                c.z = r.roadZ[bestSample] + opt_.cam[2];
                std::printf("camera on %s at (%.0f,%.0f)\n", roadClassName(r.roadClass), r.pts[bestSample].x, r.pts[bestSample].y);
            }
            if (opt_.focusCurve) {
                const Alignment& al = roads_[selected_].road.align;
                const Curve* tight = nullptr;
                for (const Curve& c : al.curves) if (!tight || c.radius < tight->radius) tight = &c;
                if (tight) center_ = al.at(0.5 * (tight->sStart + tight->sEnd)).p;
            }
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        // RG_DRIVE=seconds[,steer[,after]]: (shots) into the car where the
        // camera is, full throttle (and that steering) for so long in 1/60 s
        // steps, the camera following; then the shot (meanwhile: full
        // throttle on, or after=0: braking to a stop and staying).
        if (static const char* drv = std::getenv("RG_DRIVE"); drv && !opt_.shot.empty() && view3d_ && (idle || driving_) && driveT_ >= 0) {
            const double T = std::atof(drv), st = std::strchr(drv, ',') ? std::atof(std::strchr(drv, ',') + 1) : 0.0;
            if (!driving_) enterCar(), driveT_ = 0, v3_.cockpit = std::getenv("RG_COCKPIT") != nullptr;  // (RG_COCKPIT: the shot from the driver's seat)
            if (Physics* ph = v3_.physics(); ph && ph->hasCar() && driveT_ < T) {
                // (waits while the cells under the car aren't in)
                const PhysVec p = ph->carPosition();
                if (ph->hasCell(physCellKey(p.x, p.y))) {
                    ph->driveCar(1.0, st, 0, 0);
                    ph->step(1.0 / 60.0);
                    driveT_ += 1.0 / 60.0;
                    driveChase(1.0 / 60.0);
                    driveHead(1.0 / 60.0);
                    if (std::fmod(driveT_ + 1e-6, 1.0) < 1.0 / 60.0)
                        std::printf("drive %.0f s: (%.1f, %.1f, %.2f) %.1f km/h gear %d tilt %.1f deg\n", driveT_, p.x, p.y, p.z, ph->carSpeed() * 3.6, ph->carGear(), ph->carTilt());
                }
                SDL_SubmitGPUCommandBuffer(cmd);
                continue;
            }
            if (driveT_ >= T) driveT_ = -1;  // (done: the shot, once all's built round it)
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (std::getenv("RG_DRIVE") && driveT_ < 0 && driving_)  // (and it keeps going while the shot waits: the frames in it moving)
            if (Physics* ph = v3_.physics(); ph && ph->hasCar()) {
                const char* drv = std::getenv("RG_DRIVE");
                const char* c2 = std::strchr(drv, ',') ? std::strchr(std::strchr(drv, ',') + 1, ',') : nullptr;
                const bool stay = c2 && std::atof(c2 + 1) == 0.0;
                ph->driveCar(stay ? 0.0 : 1.0, 0, stay ? 1.0 : 0.0, 0), ph->step(1.0 / 60.0), driveChase(1.0 / 60.0);
            }
        if (static const char* tw = std::getenv("RG_TRAFFIC"); tw && !opt_.shot.empty() && view3d_ && idle && !v3_.trafficWarmed()) {
            v3_.warmTraffic(std::atof(tw));
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (opt_.pan > 0) {  // pan test: keep moving, never save
            if ((int)frame_ >= opt_.pan) {
                std::printf("pan test: %d frames, no hang\n", opt_.pan);
                SDL_SubmitGPUCommandBuffer(cmd);
                break;
            }
            SDL_SubmitGPUCommandBuffer(cmd);
            continue;
        }
        if (!opt_.shot.empty() && idle && opt_.bench > 0 && benchK_ <= 2 * opt_.bench) {
            // Frame time (CPU and GPU: each frame waited for) with the thing
            // under test (--bench-what: grass, or ground textures) on and off
            // on alternate frames (so drift in the background work cancels
            // out), N frames each. A frame drawn takes the state set after
            // the one before.
            const bool ground = opt_.benchWhat == "ground", treesB = opt_.benchWhat == "trees", cloudsB = opt_.benchWhat == "clouds";
            const bool shadowsB = opt_.benchWhat == "shadows", reflB = opt_.benchWhat == "reflections", bloomB = opt_.benchWhat == "bloom",
                       raysB = opt_.benchWhat == "rays";
            bool& on = ground ? v3_.groundTexture : treesB ? v3_.trees.p.on : cloudsB ? v3_.sky.p.clouds : shadowsB ? v3_.shadows.p.on
                     : reflB ? v3_.water.p.reflections : bloomB ? post_.p.effects : raysB ? v3_.rays.p.on : v3_.grass.p.on;
            SDL_SubmitGPUCommandBuffer(cmd);
            SDL_WaitForGPUIdle(gpu_.device());
            const uint64_t now = SDL_GetTicksNS();
            const int N = opt_.bench, k = benchK_++;
            if (k >= 1) {
                benchMs_[on ? 0 : 1] += (now - benchT0_) / 1e6;
                if (on) benchChunks_ = v3_.grass.chunks(), benchCand_ = v3_.grass.candidates();
            }
            if (treesB && k == 2 * N - 2 && on) {
                uint32_t n[4];
                v3_.trees.readCounts(n);
                std::printf("bench: trees drawn %u models, %u four-plane, %u two-plane, %u billboards (%llu in the cells drawn)\n", n[0], n[1], n[2],
                            n[3], (unsigned long long)v3_.trees.candidates());
            }
            if (!ground && !treesB && !cloudsB && !shadowsB && !reflB && !bloomB && !raysB && k == 2 * N - 2 && on) {  // (the last frame with grass: what it drew)
                uint32_t n[3];
                v3_.grass.readCounts(n);
                double tris = 0;
                for (int l = 0; l < 3; ++l) tris += (double)n[l] * v3_.grass.meshTriangles(l);
                std::printf("bench: tufts drawn %u / %u / %u (full, low, lower mesh: %u / %u / %u triangles): %.2fM triangles\n", n[0], n[1], n[2],
                            v3_.grass.meshTriangles(0), v3_.grass.meshTriangles(1), v3_.grass.meshTriangles(2), tris / 1e6);
            }
            benchT0_ = now;
            on = k % 2 == 1;
            if (k == 2 * N) {
                if (ground || treesB || cloudsB || shadowsB || reflB || bloomB || raysB)
                    std::printf("bench: %.2f ms a frame with %s, %.2f ms without\n", benchMs_[0] / N,
                                ground ? "ground textures" : treesB ? "trees" : cloudsB ? "clouds" : shadowsB ? "shadows" : reflB ? "screen-space reflections" : bloomB ? "bloom and lens flare" : "light shafts",
                                benchMs_[1] / N);
                else
                    std::printf("bench: %.2f ms a frame with grass (%d chunks, %llu candidates), %.2f ms without\n", benchMs_[0] / N, benchChunks_,
                                (unsigned long long)benchCand_, benchMs_[1] / N);
                on = true;
            }
            continue;
        }
        if (!opt_.shot.empty() && idle && opt_.profile > 0 && prof_.k < opt_.profile) {
            if (prof_.active) {
                profMark(cmd, "post: tone map, UI", false);
                ++prof_.k;
            } else
                SDL_SubmitGPUCommandBuffer(cmd);
            prof_.started = true;
            if (prof_.k == opt_.profile) {
                std::printf("profile: %d frames at %ux%u, each pass waited for (ms a frame)\n", opt_.profile, tw, th);
                // (each line less the overhead of its submit and wait; the opaque pass's lines less that of ending and beginning it again)
                auto avg = [&](const char* n) {
                    for (size_t i = 0; i < prof_.names.size(); ++i)
                        if (prof_.names[i] == n) return prof_.ms[i] / std::max(1, prof_.n[i]);
                    return 0.0;
                };
                const double over = avg("(an empty submit and wait: each line's overhead)");
                const double split = avg("(opaque: an empty split: each opaque line's overhead)") - over;
                double gpu = 0, cpu = 0;
                for (size_t i = 0; i < prof_.names.size(); ++i) {
                    const std::string& n = prof_.names[i];
                    const double m = prof_.ms[i] / std::max(1, prof_.n[i]);
                    const bool isCpu = n.rfind("cpu:", 0) == 0, meta = n[0] == '(', opaque = n.rfind("opaque:", 0) == 0;
                    const double net = isCpu || meta ? m : std::max(0.0, m - over - (opaque ? split : 0.0));
                    std::printf("profile: %7.2f  %s%s  [%d]\n", net, n.c_str(), meta ? " (raw)" : "", prof_.n[i]);
                    if (isCpu) cpu += net;
                    else if (!meta) gpu += net;
                }
                std::printf("profile: %7.2f  GPU, all passes\nprofile: %7.2f  CPU (what's measured)\n", gpu, cpu);
            }
            continue;
        }
        if (!opt_.shot.empty() && idle) {
            // Read the frame back (top row first; BMP wants the bottom row first).
            SDL_GPUTransferBufferCreateInfo tci{};
            tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
            tci.size = tw * th * 4;
            SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(gpu_.device(), &tci);
            SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
            SDL_GPUTextureRegion src{};
            src.texture = target;
            src.w = tw;
            src.h = th;
            src.d = 1;
            SDL_GPUTextureTransferInfo dst{};
            dst.transfer_buffer = tb;
            dst.pixels_per_row = tw;
            dst.rows_per_layer = th;
            SDL_DownloadFromGPUTexture(cp, &src, &dst);
            SDL_EndGPUCopyPass(cp);
            SDL_GPUFence* fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
            SDL_WaitForGPUFences(gpu_.device(), true, &fence, 1);
            SDL_ReleaseGPUFence(gpu_.device(), fence);
            fw = (int)tw;
            fh = (int)th;
            std::vector<uint8_t> px((size_t)fw * fh * 3);
            {
                const uint8_t* m = (const uint8_t*)SDL_MapGPUTransferBuffer(gpu_.device(), tb, false);
                const bool bgra = colorFormat_ == SDL_GPU_TEXTUREFORMAT_B8G8R8A8_UNORM;
                for (int y = 0; y < fh; ++y)
                    for (int x = 0; x < fw; ++x) {
                        const uint8_t* q = m + ((size_t)(fh - 1 - y) * fw + x) * 4;
                        uint8_t* o = &px[((size_t)y * fw + x) * 3];
                        o[0] = q[bgra ? 2 : 0];
                        o[1] = q[1];
                        o[2] = q[bgra ? 0 : 2];
                    }
                SDL_UnmapGPUTransferBuffer(gpu_.device(), tb);
                SDL_ReleaseGPUTransferBuffer(gpu_.device(), tb);
            }
            if (opt_.probe) {
                for (const Intersection& ix : intersections_) {
                    if (dist(ix.pos, opt_.probeAt) > 30000 || ix.family < kIxTee) continue;
                    std::printf("intersection %-10s %-8s at (%.0f,%.0f) z %.1f, %zu legs%s%s\n", kIxNames[ix.family],
                                kCtlNames[ix.control], ix.pos.x, ix.pos.y, ix.z, ix.legs.size(), ix.branch ? " (branch)" : "",
                                ix.freewayOver ? " (freeway over)" : "");
                }
                for (const CrossingPlan& c : plans_) {
                    if (dist(c.pos, opt_.probeAt) > 60000) continue;
                    auto z = [&](int k) {
                        auto it = roadIndex_.find(c.key[k]);
                        if (it == roadIndex_.end()) return std::nanf("");
                        const Road& r = roads_[it->second].road;
                        if (!r.finalized) return std::nanf("");
                        return (float)r.profile.z(c.station[k]);
                    };
                    std::printf("crossing %-24s at (%.0f,%.0f) %2.0f deg  base %.1f/%.1f  final %.1f/%.1f  upper %d moved %d by %.1f m\n",
                                kCrossingNames[c.type], c.pos.x, c.pos.y, c.angleDeg, c.baseZ[0], c.baseZ[1], z(0), z(1), c.upper,
                                c.moved, c.shift);
                }
                if (std::getenv("RG_PROBE_SAMPLES"))  // debugging: road samples near the probe point
                    for (const RoadEntry& e : roads_)
                        for (size_t i = 0; i < e.road.pts.size(); i += 3)
                            if (dist(e.road.pts[i], opt_.probeAt) < (std::getenv("RG_PROBE_R") ? std::atof(std::getenv("RG_PROBE_R")) : 250.0) && e.road.roadZ.size() == e.road.pts.size())
                                std::printf("  %s i%zu (%.0f,%.0f) kind %d road %.1f terrainZ %.1f now %.1f\n", roadClassName(e.road.roadClass), i,
                                            e.road.pts[i].x, e.road.pts[i].y, e.road.kind[i], e.road.roadZ[i], e.road.terrainZ[i],
                                            T_.height(e.road.pts[i].x, e.road.pts[i].y));
                for (const RoadEntry& e : roads_) {
                    const Road& r = e.road;
                    double best = 1e300;
                    for (V2 p : r.pts) best = std::min(best, dist(p, opt_.probeAt));
                    if (best > 800) continue;
                    Edge self{r.key, r.nodeA, r.nodeB, r.importance, 0, 0, r.roadClass};
                    std::printf("road t%d (%lld,%lld)-(%lld,%lld) %s imp %.2f  %.0f m away  nodes (%.0f,%.0f)-(%.0f,%.0f)  through %d/%d  junctions %zu\n",
                                r.key.tier, (long long)r.key.ax, (long long)r.key.ay, (long long)r.key.bx, (long long)r.key.by,
                                roadClassName(r.roadClass), r.importance, best, r.nodeA.x, r.nodeA.y, r.nodeB.x, r.nodeB.y,
                                r.throughStart, r.throughEnd, r.junctions.size());
                    uint64_t sum = 0;
                    for (V2 p : r.pts) sum = hashCombine(sum, (uint64_t)std::llround(p.x * 1000) ^ ((uint64_t)std::llround(p.y * 1000) << 1));
                    for (float z : r.roadZ) sum = hashCombine(sum, (uint64_t)std::llround(z * 1000));
                    std::printf("    %zu crossings, %d unmet constraints, %s\n", e.plans.size(), r.profile.unmetConstraints, r.finalized ? "final" : "NOT FINAL");
                    std::printf("    geometry checksum %016llx (%zu pts)\n", (unsigned long long)sum, r.pts.size());
                    for (const Edge& d : net_->dependencies(self))
                        std::printf("    depends on t%d (%lld,%lld)-(%lld,%lld) %s\n", d.key.tier, (long long)d.key.ax, (long long)d.key.ay,
                                    (long long)d.key.bx, (long long)d.key.by, roadClassName(d.roadClass));
                }
            }
            bool ok = saveBMP(opt_.shot, fw, fh, px);
            // (Debugging: the frame right after it too, into RG_SHOT_NEXT: what changes from one frame to the next.)
            if (const char* nx = std::getenv("RG_SHOT_NEXT"); nx && opt_.shot != nx) {
                std::printf("saved %s; the next frame into %s\n", opt_.shot.c_str(), nx);
                opt_.shot = nx;
                continue;
            }
            if (opt_.view3d)
                std::printf("3d triangles: terrain %lld, roads %lld, bridges %lld\n", (long long)v3_.terrainTriangles(),
                            (long long)v3_.roadTriangles(), (long long)v3_.bridgeTriangles());
            std::printf("%s %s  (%zu roads, %zu crossings:", ok ? "saved" : "FAILED to save", opt_.shot.c_str(),
                        roads_.size(), plans_.size());
            for (int t = 0; t < kCrossingTypes; ++t) std::printf(" %d %s%s", crossingCount_[t], kCrossingNames[t], t + 1 < kCrossingTypes ? "," : "");
            std::printf("; %d unmet constraints)\n", unmetConstraints_);
            std::printf("intersections:");
            for (int f = kIxTee; f < kIxFamilies; ++f) std::printf(" %d %s", ixCount_[f], kIxNames[f]);
            int sig = 0, br = 0;
            for (const Intersection& ix : intersections_) { sig += ix.control == kCtlSignals; br += ix.branch; }
            std::printf(" (%d signalized, %d branch T's)\n", sig, br);
            if (std::getenv("RG_RINGS"))  // where the roundabouts are
                for (const Intersection& ix : intersections_)
                    if (ix.family == kIxRoundabout)
                        std::printf("roundabout at (%.0f,%.0f) z %.1f, radius %.1f, ring %.1f\n", ix.pos.x, ix.pos.y, ix.z, ix.ringRadius, ix.ringWidth);
            std::printf("interchanges: %d diamond (%d with roundabout terminals), %d parclo, %d trumpet, %d cloverleaf, %d freeway T, %zu ramps, %d diamonds failed\n",
                        diamonds_, dogbones_, parclos_, trumpets_, cloverleafs_, freewayTs_, ramps_.size(), diamondFailed_);
            if (std::getenv("RG_STRUCT")) {  // bridges and tunnels per road class
                struct C { double km = 0, bkm = 0, tkm = 0, bmax = 0, tmax = 0, wet = 0, grade = 0; int b = 0, t = 0, n = 0; };
                C c[kRoadClasses];
                for (const RoadEntry& e : roads_) {
                    const Road& r = e.road;
                    if (r.kind.size() != r.pts.size() || r.pts.size() < 2) continue;
                    C& k = c[r.roadClass];
                    k.km += (r.pts.size() - 1) * r.step / 1000;
                    k.grade += r.maxGrade;
                    ++k.n;
                    for (size_t i = 0; i < r.kind.size();) {
                        size_t j = i;
                        bool water = false;
                        while (j < r.kind.size() && r.kind[j] == r.kind[i]) { water |= r.terrainZ[j] < r.waterZ[j]; ++j; }
                        const double len = (j - i) * r.step;
                        if (r.kind[i] == kBridge) { ++k.b; k.bkm += len / 1000; k.bmax = std::max(k.bmax, len); if (water) k.wet += len / 1000; }
                        if (r.kind[i] == kBridge && !water && std::getenv("RG_STRUCT")[0] == 'd') {  // over dry land: how long, how high
                            double hmax = 0;
                            for (size_t q = i; q < j; ++q) hmax = std::max(hmax, (double)(r.roadZ[q] - r.terrainZ[q]));
                            // (Not an overpass: those are forced over another road, and low.)
                            if (len >= 150 && hmax > 15) {
                                const size_t mq = (i + j) / 2;
                                std::printf("dry %s%s bridge %.0f m, %.0f m high, %.0f m from an end, at (%.0f,%.0f); road %.1f km, ends at %.0f / %.0f m (ground %.0f / %.0f), unmet %d\n",
                                            roadClassName(r.roadClass), r.isRamp ? " ramp" : "", len, hmax,
                                            std::min((double)i, (double)(r.pts.size() - j)) * r.step, r.pts[mq].x, r.pts[mq].y,
                                            (r.pts.size() - 1) * r.step / 1000, r.roadZ[i], r.roadZ[j - 1], r.terrainZ[i], r.terrainZ[j - 1],
                                            r.profile.unmetConstraints);
                            }
                        }
                        if (r.kind[i] != kGround && len > 3000 && std::getenv("RG_STRUCT")[0] == 'v')
                            std::printf("long %s %s %.0f m at (%.0f,%.0f) road %.1f km straight %.1f km, max grade %.1f%%\n", roadClassName(r.roadClass),
                                        r.kind[i] == kBridge ? "bridge" : "tunnel", len, r.pts[i].x, r.pts[i].y, (r.pts.size() - 1) * r.step / 1000,
                                        r.straightLength / 1000, r.maxGrade * 100);
                        if (r.kind[i] == kTunnel) { ++k.t; k.tkm += len / 1000; k.tmax = std::max(k.tmax, len); }
                        i = j;
                    }
                }
                if (std::getenv("RG_STRUCT")[0] == 'o') {  // overlaps: two roads along the same line
                    // Every road's points in a 10 m grid; for each road, runs
                    // of its samples within 8 m of another road's line (not
                    // where it joins it: 150 m from its ends), over 60 m long.
                    std::unordered_map<uint64_t, std::vector<std::pair<int, int>>> grid;
                    auto cell = [](V2 p) { return ((uint64_t)(uint32_t)(int32_t)std::floor(p.x / 10) << 32) | (uint32_t)(int32_t)std::floor(p.y / 10); };
                    for (int i = 0; i < (int)roads_.size(); ++i)
                        if (roads_[i].road.finalized)
                            for (int k = 0; k < (int)roads_[i].road.pts.size(); ++k) grid[cell(roads_[i].road.pts[k])].push_back({i, k});
                    int runs = 0;
                    double km = 0;
                    for (int i = 0; i < (int)roads_.size(); ++i) {
                        const Road& r = roads_[i].road;
                        if (!r.finalized) continue;
                        int other = -1;
                        double runStart = -1;
                        auto close = [&](size_t k) {
                            const V2 p = r.pts[k];
                            for (int dx = -1; dx <= 1; ++dx)
                                for (int dy = -1; dy <= 1; ++dy) {
                                    auto it = grid.find(cell(p + V2{dx * 10.0, dy * 10.0}));
                                    if (it == grid.end()) continue;
                                    for (auto [j, q] : it->second) {
                                        if (j == i) continue;
                                        const Road& o = roads_[j].road;
                                        const V2 a = o.pts[q], b = o.pts[std::min(o.pts.size() - 1, (size_t)q + 1)];
                                        if (distToSegment(p, a, b) < 8.0) return j;
                                    }
                                }
                            return -1;
                        };
                        for (size_t k = 0; k <= r.pts.size(); ++k) {
                            const double s = k * r.step;
                            const int j = k < r.pts.size() && s > 150 && s < r.align.length - 150 ? close(k) : -1;
                            if (j >= 0 && runStart < 0) runStart = s, other = j;
                            if (j < 0 && runStart >= 0) {
                                const double len = s - runStart;
                                if (len > 60) {
                                    ++runs, km += len / 1000;
                                    const Road& o = roads_[other].road;
                                    const V2 p = r.align.at(runStart + 0.5 * len).p;
                                    // Which was routed first, and did the later one see it?
                                    auto edgeOf = [](const Road& x) { Edge e; e.key = x.key, e.a = x.nodeA, e.b = x.nodeB, e.roadClass = x.roadClass, e.importance = x.importance; return e; };
                                    const Edge er = edgeOf(r), eo = edgeOf(o);
                                    const bool rFirst = routesBefore(er, eo);
                                    const Edge& later = rFirst ? eo : er;
                                    const EdgeKey earlierKey = rFirst ? r.key : o.key;
                                    bool seen = false;
                                    for (const Edge& d : net_->dependencies(later)) seen |= d.key == earlierKey;
                                    if (runs <= 60 && !rFirst)
                                        std::printf("overlap %4.0f m at (%.0f,%.0f): %s %.0f-%.0f of %.0f m (dist to nodes %.0f / %.0f), earlier road %.0f m; seen %d\n", len, p.x, p.y,
                                                    roadClassName(r.roadClass), runStart, s, r.align.length, dist(r.align.at(runStart).p, r.nodeA),
                                                    dist(r.align.at(s).p, r.nodeB), o.align.length, (int)seen);
                                    if (runs <= 60 && !rFirst) {
                                        int shared = -1;
                                        V2 node{}, far1{}, far2{};
                                        for (int a2 = 0; a2 < 2; ++a2)
                                            for (int b2 = 0; b2 < 2; ++b2) {
                                                const V2 na = a2 ? r.nodeB : r.nodeA, nb = b2 ? o.nodeB : o.nodeA;
                                                if (dist(na, nb) < 1.0) shared = a2, node = na, far1 = a2 ? r.nodeA : r.nodeB, far2 = b2 ? o.nodeA : o.nodeB;
                                            }
                                        if (shared >= 0)
                                            std::printf("    shared node %s, chord angle %.0f deg, mountain %.2f countryside %.2f\n", shared ? "B" : "A",
                                                        std::acos(std::clamp(dot(normalize(far1 - node), normalize(far2 - node)), -1.0, 1.0)) * 180 / M_PI,
                                                        T_.mountain(node.x, node.y), T_.countryside(node.x, node.y));
                                        else
                                            std::printf("    no shared node: nodes %.1f / %.1f km from the earlier road's nearest node\n",
                                                        std::min(dist(r.nodeA, o.nodeA), dist(r.nodeA, o.nodeB)) / 1000, std::min(dist(r.nodeB, o.nodeA), dist(r.nodeB, o.nodeB)) / 1000);
                                    }
                                }
                                runStart = -1;
                            }
                        }
                    }
                    std::printf("overlaps: %d runs, %.2f km (each counted from both roads)\n", runs, km);
                }
                if (std::getenv("RG_STRUCT")[0] == 'i') {  // interchange ramps: the site check, on every ramp as built
                    int bad = 0;
                    std::vector<std::pair<std::string, V2>> seen;
                    for (const Road& r : ramps_) {
                        std::vector<DeckExt> decks;
                        V2 at{};
                        const char* why = rampProblem({&r}, {}, 0.0, decks, &at);
                        if (!why) continue;
                        bool dup = false;  // (each crossing is found from both ramps)
                        for (auto& [w, p] : seen) dup |= w == why && dist(p, at) < 40;
                        if (dup) continue;
                        seen.push_back({why, at});
                        ++bad;
                        std::printf("  ramp problem at (%.0f,%.0f): %s\n", at.x, at.y, why);
                    }
                    std::printf("interchange ramps: %zu, %d problems\n", ramps_.size(), bad);
                }
                if (std::getenv("RG_STRUCT")[0] == 'l') {  // spurs: where, how long
                    int n = 0, drive = 0;
                    double km = 0, stretch = 0, turn = 0;  // windiness: length over straight distance; turning (deg per km)
                    for (const RoadEntry& e : roads_) {
                        const Road& r = e.road;
                        if (!r.lane || !r.finalized) continue;
                        ++n;
                        km += r.align.length / 1000;
                        stretch += r.align.length / std::max(1.0, dist(r.pts.front(), r.pts.back()));
                        double tk = 0;
                        for (float k : r.curvature) tk += std::abs(k) * r.step;
                        turn += tk * 180 / M_PI / std::max(0.05, r.align.length / 1000);
                        drive += r.xs.laneWidth() < 2.0f;
                        if (n <= 12) std::printf("spur (%.0f,%.0f) -> (%.0f,%.0f) %.0f m %s\n", r.pts.front().x, r.pts.front().y, r.pts.back().x,
                                                 r.pts.back().y, r.align.length, r.xs.laneWidth() < 2.0f ? "driveway" : "lane");
                    }
                    std::printf("spurs %d (%d driveways), %.1f km, mean %.0f m; mean stretch %.3f, turning %.0f deg/km\n", n, drive, km,
                                n ? km * 1000 / n : 0.0, n ? stretch / n : 0.0, n ? turn / n : 0.0);
                    double dirtKm = 0, countryKm = 0;
                    int dirtRoads = 0, dirtTs = 0;
                    V2 firstDirt{};
                    for (const RoadEntry& e : roads_) {
                        const Road& r = e.road;
                        if (r.roadClass != kCountry || r.isRamp || !r.finalized) continue;
                        countryKm += r.align.length / 1000;
                        double d = 0;
                        for (size_t i = 0; i < r.dirt.size(); ++i) d += r.dirt[i] > 0.5f ? r.step / 1000 : 0.0;
                        for (size_t i = 1; i + 1 < r.dirt.size() && std::getenv("RG_STRUCT")[1] == 't'; ++i)
                            if (r.dirt[i - 1] < 0.5f && r.dirt[i] >= 0.5f && r.kind[i] == kGround) {
                                const V2 t = normalize(r.pts[i + 1] - r.pts[i - 1]);
                                std::printf("transition (%.0f,%.0f) heading %.0f deg (%s)\n", r.pts[i].x, r.pts[i].y, std::atan2(t.y, t.x) * 180 / M_PI,
                                            r.lane ? "spur" : "country road");
                                break;
                            }
                        if (d > 0 && dirtRoads == 0)
                            for (size_t i = 0; i < r.dirt.size(); ++i) if (r.dirt[i] > 0.99f) { firstDirt = r.pts[i]; break; }
                        dirtKm += d, dirtRoads += d > 0;
                    }
                    for (const Intersection& ix : intersections_) dirtTs += ix.dirt;
                    std::printf("dirt %.1f of %.1f km country road (%d roads with some, %d dirt T's), e.g. at (%.0f,%.0f)\n", dirtKm, countryKm,
                                dirtRoads, dirtTs, firstDirt.x, firstDirt.y);
                }
                if (std::getenv("RG_STRUCT")[0] == 'b') {  // bridges by type; roads under them
                    // Each road under a bridge, sampled along its centre and
                    // paved edges every metre: under the deck (within its
                    // width + 1.5 m) no support may stand on it and the
                    // structure must clear it by 4.9 m.
                    int nType[4] = {0, 0, 0, 0}, overRoad[4] = {0, 0, 0, 0}, clash = 0, low = 0, lowProfile = 0, girderFall = 0, endZone = 0, nTwin = 0, oneDeck = 0;
                    double kmType[4] = {0, 0, 0, 0}, worst = 1e9;
                    const bool list = std::getenv("RG_STRUCT")[1] == 'l';
                    std::vector<const Road*> every;  // roads, ramps and links
                    for (const RoadEntry& e : roads_) every.push_back(&e.road);
                    for (const Road& r : ramps_) every.push_back(&r);
                    for (const RoadEntry& e : links_) every.push_back(&e.road);
                    for (const Road* rp : every) {
                        const Road& r = *rp;
                        if (!r.finalized) continue;
                        for (const BridgeRun& b : bridgeRuns(r)) {
                            const BridgeShape sh = bridgeShape(r, T_, b);
                            const int t = (int)sh.type;
                            ++nType[t], kmType[t] += (b.sB - b.sA) / 1000;
                            if (r.xs.divided()) {
                                const bool tw = twinDecks(r, b);
                                ++(tw ? nTwin : oneDeck);
                                if (!tw) {
                                    double mn = 1e9;
                                    for (double q = b.sA; q <= b.sB; q += 2) mn = std::min(mn, r.xs.median(q));
                                    const V2 c = r.align.at(0.5 * (b.sA + b.sB)).p;
                                    std::printf("  one deck (%.0f,%.0f), %.0f m, least median %.1f m\n", c.x, c.y, b.sB - b.sA, mn);
                                }
                            }
                            for (const auto& q : sh.spans) girderFall += t != (int)BridgeType::Girder && t != (int)BridgeType::SteelTruss && !q.arch;
                            // the deck's centreline every metre
                            std::vector<std::pair<double, V2>> cl;
                            Box bb;
                            for (double s = b.sA; s <= b.sB; s += 1.0) { const V2 p = staAt(r, s).p; cl.push_back({s, p}); bb.add(p); }
                            int bPier = 0, bLow = 0, bCls = 0;
                            bool bRamp = false;
                            double bWorst = 1e9, bSep = 0, bKeepZ = 0;
                            V2 bAt{};
                            bool any = false;
                            const double half = std::max(r.xs.pavedEdge(0, 0.5 * (b.sA + b.sB)), r.xs.pavedEdge(1, 0.5 * (b.sA + b.sB))) + 1.5;
                            for (const Road* op : every) {
                                const Road& o = *op;
                                if (&o == &r || !o.finalized || !o.bounds.expanded(30).overlaps(bb.expanded(30))) continue;
                                for (double so = o.cutStart; so <= o.align.length - o.cutEnd; so += 1.0) {  // (its drawn part)
                                    const Sta qo = staAt(o, so);
                                    if (!bb.expanded(20).contains(qo.p)) continue;
                                    for (double lo : {-o.xs.pavedEdge(0, so), 0.0, o.xs.pavedEdge(1, so)}) {
                                        const V2 p = qo.p + qo.n * lo;
                                        size_t kb = 0;
                                        double db = 1e18;
                                        for (size_t k = 0; k < cl.size(); ++k) if (double d2 = dist2(cl[k].second, p); d2 < db) db = d2, kb = k;
                                        const double s = cl[kb].first;
                                        if (std::sqrt(db) > half || s <= b.sA + 0.5 || s >= b.sB - 0.5) continue;
                                        const double zo = qo.z - qo.bank * lo, zd = staAt(r, s).z;
                                        if (zo > zd - 3.0) continue;  // (not under: a junction, the same level)
                                        any = true;
                                        const double u = sh.underside(r, s), room = u - zo;
                                        if (u < -1e200) {  // over an abutment end zone
                                            bool pier0 = false;
                                            for (double sp : sh.piers) pier0 |= std::abs(s - sp) < 0.5 * sh.tp + 0.3;
                                            if (!pier0) { ++endZone; continue; }
                                        }
                                        bool pier = false;
                                        for (double sp : sh.piers) pier |= std::abs(s - sp) < 0.5 * sh.tp + 0.3;
                                        if (pier) ++clash;
                                        else if (room < 4.9) (zd - zo < 4.9 + 0.85 ? lowProfile : low)++;
                                        if (!pier) worst = std::min(worst, room);
                                        if (pier || room < 4.9) {
                                            bPier += pier, bLow += !pier, bWorst = std::min(bWorst, pier ? 99.0 : room), bAt = p;
                                            if (!pier && room <= bWorst + 1e-9) bSep = zd - zo, bKeepZ = -1;
                                            if (!pier && room <= bWorst + 1e-9)
                                                for (const Road::Under& u : r.under) if (s >= u.s0 && s <= u.s1) bKeepZ = zo - u.z;
                                            bRamp = o.isRamp, bCls = o.roadClass;
                                        }
                                    }
                                }
                            }
                            overRoad[t] += any;
                            if (list && (bPier || bLow)) {
                                int nu = 0;
                                for (const Road::Under& u : r.under) nu += u.s1 > b.sA && u.s0 < b.sB;
                                std::printf("  BAD %s (class %d ramp %d, %zu under records) over class %d ramp %d at (%.0f,%.0f): %d pier, %d low samples, least room %.1f (surfaces %.1f apart, %.1f over its record)\n",
                                            bridgeTypeName(sh.type), r.roadClass, (int)r.isRamp, (size_t)nu, bCls, (int)bRamp, bAt.x, bAt.y, bPier, bLow, bWorst, bSep, bKeepZ);
                            }
                            if (list) {
                                const Sta m = staAt(r, 0.5 * (b.sA + b.sB));
                                std::printf("  bridge %-13s %4.0f m, %zu piers%s at (%.0f,%.0f) heading %.0f, deck %.0f, ground %.0f\n", bridgeTypeName(sh.type),
                                            b.sB - b.sA, sh.piers.size(), any ? ", over a road" : "", m.p.x, m.p.y, std::atan2(m.n.x, -m.n.y) * 180 / M_PI, m.z,
                                            T_.height(m.p.x, m.p.y));
                            }
                        }
                    }
                    for (int t = 0; t < 4; ++t)
                        std::printf("bridges %-13s %3d (%.1f km, %d over roads)\n", bridgeTypeName((BridgeType)t), nType[t], kmType[t], overRoad[t]);
                    std::printf("divided-road bridges: %d twin decks, %d one deck\n", nTwin, oneDeck);
                    {  // build time and size: every bridge at each detail; the slowest
                        struct BT { double ms[3]; size_t tris[3]; V2 at; double L; int type; };
                        std::vector<BT> bt;
                        double total = 0;
                        for (const RoadEntry& e : roads_) {
                            if (!e.road.finalized) continue;
                            for (const BridgeRun& b : bridgeRuns(e.road)) {
                                BT x{{}, {}, e.road.align.at(0.5 * (b.sA + b.sB)).p, b.sB - b.sA, (int)bridgeType(e.road, T_, b)};
                                for (int lod = 0; lod < 3; ++lod)  // (its slowest piece: what one frame builds)
                                    for (auto [w0, w1] : bridgePieces(e.road, b)) {
                                        std::vector<uint8_t> buf;
                                        Builder Bd{buf, 0, 0};
                                        const auto t0 = std::chrono::steady_clock::now();
                                        buildBridge(e.road, T_, Bd, b, lod, {}, w0, w1);
                                        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                        if (ms > x.ms[lod]) x.ms[lod] = ms, x.tris[lod] = buf.size() / (3 * kVtxBytes);
                                    }
                                total += x.ms[0];
                                bt.push_back(x);
                            }
                        }
                        std::sort(bt.begin(), bt.end(), [](const BT& a, const BT& b) { return a.ms[0] > b.ms[0]; });
                        std::printf("bridge builds (full detail): %.0f ms in all; slowest pieces:\n", total);
                        for (size_t k = 0; k < std::min<size_t>(8, bt.size()); ++k)
                            std::printf("  %-13s %5.0f m at (%.0f,%.0f): %4.0f / %4.0f / %4.0f ms, %zu / %zu / %zu tris\n", bridgeTypeName((BridgeType)bt[k].type), bt[k].L,
                                        bt[k].at.x, bt[k].at.y, bt[k].ms[0], bt[k].ms[1], bt[k].ms[2], bt[k].tris[0], bt[k].tris[1], bt[k].tris[2]);
                    }
                    std::printf("bridges: %d arch spans on girders; under-road samples: %d on a pier, %d short of 4.9 m headroom (+%d where the surfaces are under 5.75 m apart), %d by an abutment, least room %.1f m\n",
                                girderFall, clash, low, lowProfile, endZone, worst);
                }
                if (std::getenv("RG_STRUCT")[0] == 'w') {  // roads over rivers and streams
                    // Each crossing (a run of points over water): wide rivers
                    // (roadWater) must be bridged with the deck clear of the
                    // water; streams are filled over (the deck above them).
                    int tunnelsUnder = 0, rivers = 0, riverNotBridged = 0, riverLow = 0, streams = 0, streamBridged = 0, streamLow = 0;
                    double worst = 1e9;
                    V2 worstAt{};
                    for (const RoadEntry& e : roads_) {
                        const Road& r = e.road;
                        if (r.kind.size() != r.pts.size() || r.pts.size() < 2) continue;
                        for (size_t i = 0; i < r.pts.size();) {
                            const double w = T_.water(r.pts[i]);
                            if (!(r.terrainZ[i] < w) || w <= T_.waterLevel) { ++i; continue; }
                            const bool wide = r.terrainZ[i] < r.waterZ[i];
                            bool bridged = true, low = false, under = true;
                            size_t j = i;
                            for (; j < r.pts.size() && r.terrainZ[j] < T_.water(r.pts[j]); ++j) {
                                const double deck = r.profile.z(j * r.step), wz = T_.water(r.pts[j]);
                                bridged &= r.kind[j] == kBridge;
                                under &= r.kind[j] == kTunnel && deck < r.terrainZ[j] - 5.0;  // a tunnel under it
                                const double need = wide ? 3.0 : 0.5;  // clear of a river / over a stream's water
                                if (deck - wz < need) low = true;
                                if (deck - wz - need < worst) worst = deck - wz - need, worstAt = r.pts[j];
                            }
                            if (under) { ++tunnelsUnder; i = j; continue; }
                            if (wide && (!bridged || low) && std::getenv("RG_STRUCT")[1] == 'v') {
                                std::string ks;
                                for (size_t q = i; q < j && ks.size() < 40; ++q) ks += "gbt?"[std::min<int>(r.kind[q], 3)];
                                const size_t m = (i + j) / 2;
                                std::printf("  %s %zu pts at (%.0f,%.0f) kinds %s deck-water %.1f ground-water %.1f step %.0f\n", roadClassName(r.roadClass), j - i,
                                            r.pts[m].x, r.pts[m].y, ks.c_str(), r.profile.z(m * r.step) - T_.water(r.pts[m]), r.terrainZ[m] - T_.water(r.pts[m]), r.step);
                            }
                            if (wide) { ++rivers; riverNotBridged += !bridged; riverLow += low; }
                            else { ++streams; streamBridged += bridged; streamLow += low; }
                            i = j;
                        }
                    }
                    std::printf("water crossings: tunnels under %d; rivers %d (not bridged %d, deck under 3 m clear %d); streams %d (bridged %d, deck under 0.5 m over %d); worst margin %.2f m at (%.0f, %.0f)\n",
                                tunnelsUnder, rivers, riverNotBridged, riverLow, streams, streamBridged, streamLow, worst, worstAt.x, worstAt.y);
                }
                if (std::getenv("RG_STRUCT")[0] == 'h') {  // hairpins (sharp tight curves): what they stand on, how near a road end
                    int n[kRoadClasses] = {}, nb[kRoadClasses] = {}, ne[kRoadClasses] = {};
                    for (const RoadEntry& e : roads_) {
                        const Road& r = e.road;
                        if (r.roadClass == kFreeway || r.kind.size() != r.pts.size()) continue;
                        for (const Curve& c : r.align.curves) {
                            if (c.delta < 2.0 || c.radius > 60) continue;
                            const double sm = 0.5 * (c.sStart + c.sEnd);
                            const size_t i = std::min(r.pts.size() - 1, (size_t)std::lround(sm / r.step));
                            bool bridge = false;
                            for (size_t k = (size_t)std::max(0.0, c.sStart / r.step); k < r.kind.size() && k * r.step <= c.sEnd; ++k) bridge |= r.kind[k] == kBridge;
                            const double toEnd = std::min(c.sStart, r.align.length - c.sEnd);
                            ++n[r.roadClass];
                            nb[r.roadClass] += bridge;
                            ne[r.roadClass] += toEnd < 150;
                            std::printf("hairpin %s (%.0f,%.0f) z %.0f R %.0f delta %.0f %s, %.0f m from an end\n", roadClassName(r.roadClass), r.pts[i].x, r.pts[i].y,
                                        r.roadZ[i], c.radius, c.delta * 180 / M_PI, bridge ? "bridge" : r.kind[i] == kTunnel ? "tunnel" : "ground", toEnd);
                        }
                    }
                    for (int q : {kCountry, kHighway})
                        std::printf("hairpins %s: %d, %d on a bridge, %d within 150 m of an end\n", roadClassName(q), n[q], nb[q], ne[q]);
                }
                // Roads that come back within 12 m of themselves (a hairpin's
                // legs overlapping), more than 150 m further along.
                int selfNear[kRoadClasses] = {}, selfRoads[kRoadClasses] = {};
                for (const RoadEntry& e : roads_) {
                    const Road& r = e.road;
                    std::unordered_map<int64_t, std::vector<size_t>> cell;
                    auto key = [](V2 p) { return (int64_t)std::floor(p.x / 12.0) * 1000003 + (int64_t)std::floor(p.y / 12.0); };
                    for (size_t i = 0; i < r.pts.size(); ++i) cell[key(r.pts[i])].push_back(i);
                    int hits = 0;
                    for (size_t i = 0; i < r.pts.size(); ++i)
                        for (int dx = -1; dx <= 1; ++dx)
                            for (int dy = -1; dy <= 1; ++dy) {
                                auto it = cell.find(key(r.pts[i] + V2{dx * 12.0, dy * 12.0}));
                                if (it == cell.end()) continue;
                                for (size_t j : it->second)
                                    if (j > i && (j - i) * r.step > 150 && dist(r.pts[i], r.pts[j]) < 12.0) ++hits;
                            }
                    if (hits) {
                        selfNear[r.roadClass] += hits;
                        ++selfRoads[r.roadClass];
                        if (std::getenv("RG_STRUCT")[0] == 'v') std::printf("selfnear %s at (%.0f,%.0f): %d\n", roadClassName(r.roadClass), r.pts[0].x, r.pts[0].y, hits);
                    }
                }
                for (int q = 0; q < kRoadClasses; ++q) std::printf("self-overlap %-12s %d roads, %d sample pairs\n", roadClassName(q), selfRoads[q], selfNear[q]);
                for (int q = 0; q < kRoadClasses; ++q)
                    std::printf("struct %-12s %4d roads %7.1f km | bridges %4d, %6.2f km (%4.1f%%, over water %5.2f km), longest %5.0f m | tunnels %3d, %6.2f km (%4.1f%%), longest %5.0f m | mean max grade %.1f%%\n",
                                roadClassName(q), c[q].n, c[q].km, c[q].b, c[q].bkm, 100 * c[q].bkm / std::max(1e-9, c[q].km), c[q].wet, c[q].bmax, c[q].t,
                                c[q].tkm, 100 * c[q].tkm / std::max(1e-9, c[q].km), c[q].tmax, 100 * c[q].grade / std::max(1, c[q].n));
            }
            if (std::getenv("RG_TUNNELS"))  // where the tunnels are
                for (const RoadEntry& e : roads_)
                    for (size_t i = 0; i + 1 < e.road.kind.size(); ++i)
                        if (e.road.kind[i] != kTunnel && e.road.kind[i + 1] == kTunnel) {
                            size_t j = i + 1;
                            while (j < e.road.kind.size() && e.road.kind[j] == kTunnel) ++j;
                            const V2 b = e.road.pts[std::min(j, e.road.pts.size() - 1)];
                            const V2 h0 = e.road.normals[i + 1], h1 = e.road.normals[std::min(j, e.road.pts.size() - 1)];
                            std::printf("tunnel %s at (%.0f,%.0f) to (%.0f,%.0f), %.0f m, heading in %.0f, out %.0f deg, median %.1f m\n", roadClassName(e.road.roadClass), e.road.pts[i + 1].x,
                                        e.road.pts[i + 1].y, b.x, b.y, (j - i - 1) * e.road.step, std::atan2(-h0.x, h0.y) * 180 / M_PI,
                                        std::atan2(-h1.x, h1.y) * 180 / M_PI, e.road.xs.divided() ? e.road.xs.median((i + 1) * e.road.step) : 0.0);
                        }
            if (std::getenv("RG_TUNNELS")) {  // how deep the approach cuttings are: at the portal, and the most over 60 m before it
                double sum[3] = {0, 0, 0}, sumMax[3] = {0, 0, 0}, worst[3] = {0, 0, 0};
                int cnt[3] = {0, 0, 0}, deep8[3] = {0, 0, 0};
                for (const RoadEntry& e : roads_) {
                    const Road& r = e.road;
                    const size_t n = r.kind.size();
                    if (r.terrainZ.size() != n || r.roadZ.size() != n) continue;
                    for (size_t i = 0; i + 1 < n; ++i)
                        for (int dir : {1, -1}) {
                            const size_t g = dir > 0 ? i : i + 1, t = dir > 0 ? i + 1 : i;
                            if (r.kind[g] != kGround || r.kind[t] != kTunnel) continue;
                            const double at = r.terrainZ[g] - r.roadZ[g];
                            double mx = at;
                            for (long q = (long)g, c = 0; q >= 0 && q < (long)n && c < 7 && r.kind[q] == kGround; q -= dir, ++c) mx = std::max(mx, (double)r.terrainZ[q] - r.roadZ[q]);
                            const int c = r.roadClass;
                            sum[c] += at, sumMax[c] += mx, worst[c] = std::max(worst[c], mx), cnt[c]++, deep8[c] += mx > 8.0;
                            if (std::string(std::getenv("RG_TUNNELS")) == "s") {  // sidehill portals: the low wall's ground against the road
                                const double sv = g * r.step;
                                double lo = 1e9, hi = -1e9;
                                for (int sd = 0; sd < 2; ++sd) {
                                    const double o = r.xs.pavedEdge(sd, sv) + 1.5;
                                    const V2 p = r.pts[g] + r.normals[g] * (sd == 1 ? o : -o);
                                    const double h = T_.height(p.x, p.y) - r.roadZ[g];
                                    lo = std::min(lo, h), hi = std::max(hi, h);
                                }
                                if (hi - lo > 6.0) std::printf("  sidehill portal %s at (%.0f,%.0f) heading %.0f: walls' ground %.1f / %.1f m\n", roadClassName(c), r.pts[g].x, r.pts[g].y,
                                                               std::atan2(-r.normals[g].x, r.normals[g].y) * 180 / M_PI + (dir < 0 ? 180 : 0), lo, hi);
                            }
                            if (std::string(std::getenv("RG_TUNNELS")) == "v" && mx > 8.0)
                                std::printf("  deep portal %s at (%.0f,%.0f): %.1f m, %.0f m from the road's end\n", roadClassName(c), r.pts[g].x, r.pts[g].y, mx,
                                            std::min((double)g, (double)(n - 1 - g)) * r.step);
                        }
                }
                for (int c = 0; c < 3; ++c)
                    if (cnt[c])
                        std::printf("portal cuttings %s: %d portals, mean %.1f m at the face, mean max %.1f m over 60 m, worst %.1f m, %d over 8 m\n", roadClassName(c), cnt[c],
                                    sum[c] / cnt[c], sumMax[c] / cnt[c], worst[c], deep8[c]);
            }
            if (std::getenv("RG_JOINTS")) {  // freeway roads meeting end to end: does each side's travelled width match across the joint?
                int joints = 0, bad = 0;
                for (size_t i = 0; i < roads_.size(); ++i)
                    for (size_t j = i + 1; j < roads_.size(); ++j) {
                        const Road &A = roads_[i].road, &B = roads_[j].road;
                        if (A.roadClass != kFreeway || B.roadClass != kFreeway || A.pts.size() < 2 || B.pts.size() < 2) continue;
                        const double LA = (A.pts.size() - 1) * A.step, LB = (B.pts.size() - 1) * B.step;
                        for (int ea = 0; ea < 2; ++ea)
                            for (int eb = 0; eb < 2; ++eb) {
                                const double sa = ea ? LA - A.cutEnd : A.cutStart, sb = eb ? LB - B.cutEnd : B.cutStart;
                                const Sta qa = staAt(A, sa), qb = staAt(B, sb);
                                if (dist(qa.p, qb.p) > 1.0) continue;
                                // Travel directions out of the joint: A goes back along itself at its end, B on.
                                const V2 ta{qa.n.y, -qa.n.x}, tb{qb.n.y, -qb.n.x};
                                const double da = ea ? 1.0 : -1.0, db = eb ? -1.0 : 1.0;  // direction each road leaves... into the joint (A) and out of it (B)
                                if ((ta.x * tb.x + ta.y * tb.y) * da * db < 0.9) continue;  // not carrying straight on
                                ++joints;
                                const bool same = da * db > 0;  // both run the same way through the joint
                                for (int sd = 0; sd < 2; ++sd) {
                                    const int sb2 = same ? sd : 1 - sd;
                                    const double wa = A.xs.travelEdge(sd, sa), wb = B.xs.travelEdge(sb2, sb);
                                    const double pa = A.xs.pavedEdge(sd, sa), pb = B.xs.pavedEdge(sb2, sb);
                                    if (std::abs(wa - wb) > 0.3 || std::abs(pa - pb) > 0.3) {
                                        ++bad;
                                        std::printf("joint (%.0f,%.0f) side %d: travelled %.2f vs %.2f, paved %.2f vs %.2f\n", qa.p.x, qa.p.y, sd, wa, wb, pa, pb);
                                        if (std::string(std::getenv("RG_JOINTS")) == "v")
                                            for (double d : {-200.0, -100.0, -50.0, -20.0, -5.0, 0.0, 5.0, 20.0, 50.0, 100.0, 200.0}) {
                                                // d < 0: back along A from the joint; d > 0: on along B
                                                const double sA = sa + (ea ? d : -d), sB = sb + (eb ? -d : d);
                                                if (d <= 0) std::printf("    A %5.0f: travelled %.2f paved %.2f\n", d, A.xs.travelEdge(sd, std::clamp(sA, 0.0, LA)), A.xs.pavedEdge(sd, std::clamp(sA, 0.0, LA)));
                                                if (d >= 0) std::printf("    B %5.0f: travelled %.2f paved %.2f\n", d, B.xs.travelEdge(sb2, std::clamp(sB, 0.0, LB)), B.xs.pavedEdge(sb2, std::clamp(sB, 0.0, LB)));
                                            }
                                    }
                                }
                            }
                    }
                std::printf("joints: %d freeway joints, %d mismatched sides\n", joints, bad);
            }
            if (std::getenv("RG_FWNODES"))  // every freeway road's end nodes (for checking each one with the view on it)
                for (const RoadEntry& e : roads_)
                    if (e.road.roadClass == kFreeway)
                        std::printf("fwnode (%.0f,%.0f) (%.0f,%.0f) cut %.0f/%.0f junctions %zu\n", e.road.nodeA.x, e.road.nodeA.y, e.road.nodeB.x, e.road.nodeB.y,
                                    e.road.cutStart, e.road.cutEnd, e.road.junctions.size());
            if (const char* au = std::getenv("RG_AUDIT")) {
                std::vector<const Road*> all;
                for (const RoadEntry& e : roads_) all.push_back(&e.road);
                for (const Road& r : ramps_) all.push_back(&r);
                for (const RoadEntry& e : links_) all.push_back(&e.road);
                auditConnections(all, intersections_, branchGores(all), stdout, au[0] == 'v');
            }
            if (opt_.probe) {
                for (const RoadEntry& e : roads_)
                    if (e.road.roadClass == kFreeway)
                        for (const Junction& j : e.road.junctions)
                            std::printf("freeway branch at (%.0f,%.0f) off a %s, final %d\n", j.pos.x, j.pos.y,
                                        roadClassName(roads_[roadIndex_.at(j.other)].road.roadClass), (int)e.road.finalized);
                for (auto& [p, what] : sites_) std::printf("site %-32s at (%.0f,%.0f)\n", what.c_str(), p.x, p.y);
                for (const Road& r : ramps_)
                    if (!r.pts.empty() && dist(r.pts[0], opt_.probeAt) < 2500)
                        std::printf("ramp near (%.1f,%.1f)->(%.1f,%.1f) L %.1f z %.2f..%.2f\n", r.pts[0].x, r.pts[0].y, r.pts.back().x,
                                    r.pts.back().y, r.align.length, r.profile.z(0), r.profile.z(r.align.length));
                for (const Attractor& a : visibleAttractors_[1]) {
                    const NodePlan& hp = net_->hubPlan(a.cx, a.cy);
                    std::printf("hub at (%.0f,%.0f) for town (%.0f,%.0f): %zu through freeways, %zu ending\n", a.pos.x, a.pos.y, a.town.x,
                                a.town.y, hp.freewayOver.size(), hp.legs.size());
                }
            }
            break;
        }
        SDL_SubmitGPUCommandBuffer(cmd);
    }
}

}  // namespace
}  // namespace rg

int main(int argc, char** argv) {
    rg::Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--shot") opt.shot = next();
        else if (a == "--seed") { opt.seed = std::strtoull(next(), nullptr, 10); opt.hasSeed = true; }
        else if (a == "--mpp") opt.mpp = std::atof(next());
        else if (a == "--x") opt.center.x = std::atof(next());
        else if (a == "--y") opt.center.y = std::atof(next());
        else if (a == "--select") opt.select = true;
        else if (a == "--focus-curve") opt.focusCurve = opt.select = true;
        else if (a == "--ui") opt.ui = true;
        else if (a == "--3d") opt.view3d = true;
        else if (a == "--solid") opt.wire = false;
        else if (a == "--wire") opt.wire = true;
        else if (a == "--wilds") opt.wilds = true;
        else if (a == "--relief") opt.relief = std::atof(next());
        else if (a == "--valleys") opt.valleys = std::atof(next());
        else if (a == "--ocean") opt.ocean = std::atof(next());
        else if (a == "--overlay") { for (double& v : opt.overlay) v = std::atof(next()); }
        else if (a == "--cam") { opt.view3d = opt.hasCam = true; for (double& v : opt.cam) v = std::atof(next()); }
        else if (a == "--bench") opt.bench = std::atoi(next());
        else if (a == "--profile") opt.profile = std::atoi(next());
        else if (a == "--bench-what") opt.benchWhat = next();
        else if (a == "--grass") opt.grass = next();
        else if (a == "--flowers") opt.flowers = next();
        else if (a == "--trees") opt.trees = next();
        else if (a == "--sky") opt.sky = next();
        else if (a == "--shadows") opt.shadows = next();
        else if (a == "--water") opt.water = next();
        else if (a == "--post") opt.post = next();
        else if (a == "--rays") opt.rays = next();
        else if (a == "--ssao") opt.ssao = next();
        else if (a == "--headlights") opt.headlights = next();
        else if (a == "--signals") opt.signals = next();
        else if (a == "--lanes") opt.lanes = true;
        else if (a == "--car") opt.car = next();
        else if (a == "--wind-lines") opt.windLines = next();
        else if (a == "--msaa") opt.msaa = std::atoi(next());
        else if (a == "--taa") opt.taa = next();
        else if (a == "--aa") {
            const std::string m = next();
            if (m == "taa") opt.msaa = 1, opt.taa = "on=1";
            else if (m == "msaa") opt.msaa = 4, opt.taa = "on=0";
            else std::fprintf(stderr, "--aa: taa or msaa\n");
        }
        else if (a == "--pan") { opt.pan = std::atoi(next()); opt.panSpeed = std::atof(next()); if (opt.shot.empty()) opt.shot = "-"; }
        else if (a == "--probe") { opt.probe = true; opt.probeAt.x = std::atof(next()); opt.probeAt.y = std::atof(next()); }
        else {
            std::printf("usage: roadgen [--seed N] [--x m] [--y m] [--mpp meters-per-point] [--3d] [--cam x y height yaw pitch] [--shot out.bmp [--select] [--focus-curve] [--ui]]\n");
            return a == "--help" ? 0 : 1;
        }
    }
    rg::App app;
    if (!app.init(opt)) {
        std::fprintf(stderr, "failed to initialize window / GPU\n");
        return 1;
    }
    app.run();
    app.shutdown();
    return 0;
}
