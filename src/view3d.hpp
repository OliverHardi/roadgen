#pragma once
// 3D view: CDLOD terrain plus road meshes built from the generated roads.
//
// Terrain (CDLOD, Strugar 2010): a quadtree over the world. Every selected
// node is drawn with the same 32x32 grid mesh, its heights read in the vertex
// shader from a small per-node height tile (computed on the workers, stored
// in one texture array). Detail level i is used out to range R_i = 4 * size_i
// from the camera; over the last 30% of a range vertices morph onto the next
// coarser grid, so levels meet without cracks or popping.
//
// Roads: one mesh per road (lanes, shoulders, medians, markings, bridge decks,
// parapets and piers) built from its cross-section and profile, plus paved
// intersection pads. Meshes are rebuilt when a road changes (aux lanes added,
// stem cut back, decks extended).
//
// Everything is drawn camera-relative (positions as offsets from the camera,
// computed in double), with reversed-Z and an infinite far plane.
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "earthworks.hpp"
#include "gores.hpp"
#include "gpu.hpp"
#include "scatter.hpp"
#include "shadows.hpp"
#include "headlights.hpp"
#include "water.hpp"
#include "rays.hpp"
#include "ssao.hpp"
#include "windlines.hpp"
#include "sky.hpp"
#include "crush.hpp"
#include "carmodel.hpp"
#include "interior.hpp"
#include "trees.hpp"
#include "intersections.hpp"
#include "physics.hpp"
#include "traffic.hpp"
#include "noise.hpp"
#include "poles.hpp"
#include "signs.hpp"
#include "props.hpp"
#include "signals.hpp"
#include "lanegraph.hpp"
#include "router.hpp"
#include "workers.hpp"

namespace rg {

struct Camera3D {
    V2 xy;
    double z = 300;
    double yaw = 0, pitch = 0;  // radians; yaw 0 = east, pitch + = up
    double fovY = 60.0 * M_PI / 180.0;
};

class View3D {
public:
    bool inCockpit() const { return cockpitOn(); }  // (the driver's view this frame)
    bool init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples);
    void shutdown();
    void reset(bool terrain = true);  // world changed: drop road meshes (and terrain tiles)

    struct RoadRef { uint64_t key; const Road* road; };
    // Main thread, once per frame, before Gpu::flushUploads.
    void update(const Terrain& T, Workers& workers, uint64_t frame, double aspect, const std::vector<RoadRef>& roads,
                const std::vector<Intersection>& intersections);
    // After Gpu::flushUploads, before the render pass: compute work (grass).
    void prepare(SDL_GPUCommandBuffer*& cmd);
    // The lit shaders' shadow block: the sun's, the clouds', TAA's jitter.
    void fillLit(Shadows::U& u) const;
    // Every lit shader's slot 1 (the sky's light, the shadows, the headlights).
    void pushLit(SDL_GPUCommandBuffer* cmd) const;
    // Profiling (main.cpp --profile): between passes, profMark submits what's
    // recorded, waits for it and times it (cmd a new one after); in the
    // opaque pass, profSplit also ends the pass and begins it again (returned).
    std::function<void(SDL_GPUCommandBuffer*&, const char*)> profMark;
    std::function<SDL_GPURenderPass*(SDL_GPUCommandBuffer*&, const char*)> profSplit;
    // Inside a render pass with a depth target (cleared to 0: reversed-Z).
    // The 3D scene: the opaque pass (colour and distance targets), then `next`
    // ends it and begins the see-through one (water, wires), which it returns.
    // endOpaque: ends the opaque pass (its colour and distances resolved);
    // beginSeeThrough: begins the see-through one (the water's reflections
    // are traced in a pass of their own between).
    void render(SDL_GPUCommandBuffer*& cmd, SDL_GPURenderPass* pass, const std::function<void()>& endOpaque,
                const std::function<SDL_GPURenderPass*()>& beginSeeThrough);
    // The opaque pass's colour and distances, resolved (main.cpp), for the water.
    void setScene(Gpu& gpu, SDL_GPUTexture* color, SDL_GPUTexture* dist, uint32_t w, uint32_t h);

    Scatter grass;    // grass tufts (scatter.hpp); its tuning in grass.p
    Scatter flowers;  // wildflowers, the same system; on the grass mask
    Trees trees;      // the woods' trees (trees.hpp); placed per 128 m cell on the workers
    Sky sky;          // the sky, the time of day, the clouds (sky.hpp); its light and fog for every shader
    Shadows shadows;  // the sun's shadows near the camera (shadows.hpp)
    Water water;      // the water's look (water.hpp)
    Rays rays;        // light shafts (rays.hpp)
    Ssao ssao;        // ambient occlusion (ssao.hpp)
    SignalParams signals;   // the junctions' traffic signals: their timing and lit lenses (signals.hpp)
    // The lane graph (lanegraph.hpp), drawn for checking: lanes blue, junction
    // paths yellow, roundabouts orange, splits and merges magenta, loose ends
    // red posts (--lanes, RG_LANES; RG_LANES also prints its checks).
    bool showLanes = std::getenv("RG_LANES") != nullptr;
    std::string carName = "coupe";
    // First person (V while driving): the camera at the driver's eyes, the
    // cabin drawn, the glass hidden; the head's motion over that (main.cpp:
    // offset in the car's frame (m: x left, y up, z forward), pitch, roll (rad)).
    bool cockpit = false;
    double cockpitHead[5] = {};
    double steerShown = 0;  // the steering (-1..1, + right), for the steering wheel
    bool carReflections = true;  // (its materials' reflections: carrefl.frag)  // the driven car's model (assets/cars/<name>.glb; --car); none or "box": the placeholder boxes
    bool laneArrows = true;  // turn arrows on the lanes coming up to junctions (needs the lane graph)
    // The collision world (static: the ground and paved surfaces, things by
    // the roads) in cells round the camera, made on the workers. RG_PHYS:
    // checked once it's in (raycasts and dropped boxes against the roads'
    // surfaces). RG_NOPHYS: off.
    bool physOn = std::getenv("RG_NOPHYS") == nullptr;
    // Traffic on the lane graph round the camera (traffic.hpp; RG_NOTRAFFIC:
    // off), stepped by simDt each frame (set before update).
    Traffic traffic;
    double simDt = 1.0 / 60.0;
    void warmTraffic(double seconds);
    double simClock_ = 0;  // s: traffic's and the signals' clock (advanced by simDt)
    bool trafficWarmed() const { return trafficWarmed_; }
    // The car's boxes (Physics::carBoxes), drawn this frame.
    std::vector<std::array<PhysVec, 8>> carBoxes;
    int physRadius = 2;  // cells either side of the focus
    Physics* physics() { return phys_.get(); }
    const LaneGraph& laneGraph() const { return lanes_; }
    Headlights headlights;  // the car's (for now the camera's) headlights, shadowed while the sun's aren't (headlights.hpp)
    WindLines windLines;  // streaks in the air: the wind, and speed (windlines.hpp)
    // The light shafts onto the scene (after the see-through pass; hdr is w x h).
    void renderRays(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* hdr, uint32_t w, uint32_t h);
    // The opaque colour (setScene's), w x h, copied into target with ambient occlusion, after the
    // opaque pass (only without MSAA: ssao.hpp); taa: TAA blends the frames. False: not drawn
    // (off), the copy is the caller's.
    bool renderAo(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* target, uint32_t w, uint32_t h, bool taa);

    using Earthworks = rg::Earthworks;
    Earthworks earthworks;

    Camera3D cam;
    double viewDistance = 40000;   // terrain (m): about as far as haze lets you see on a clear day
    // The grass ground texture (assets/textures/grass) on grassy ground.
    bool groundTexture = true;
    float groundTile = 4.0f;        // m a repeat (kept a divisor of 4096: no seam where the camera's offset wraps)
    float groundScaleFrom = 10.0f;  // the repeat grows from this distance (m) ...
    float groundScaleRate = 1.0f;   // ... doubling per this many doublings of distance (1: the same texels a pixel at any distance)
    float groundNormal = 2.5f;      // normal map strength
    bool wireframe = false;        // everything (terrain, water, roads, bridges) as wireframe (F)
    bool drawWater = true;         // the water pass (off: the lake and sea beds show; for timing it)
    double roadDistance = 12000;  // road meshes (m)
    double viewPixelsH = 1080;     // the view's height in pixels (the wires' least width)
    int pendingTiles() const { return tilesInflight_ + (int)tilesWanted_ + sitesInflight_ + stampsInflight_ + polesInflight_ + (stampsDirty_ ? 1 : 0) + treeInflight_ + treeWanted_; }
    int gradingSites() const { return (int)sites_.size(); }
    int pendingMeshes() const {
        int n = meshesWanted_ + (lanesInflight_ ? 1 : 0);
        for (const auto& [k, c] : physCells_) n += c.inflight || c.loaded != c.ver;
        return n;
    }
    int pending() const {  // (and the physics check, when asked for: a shot waits for it)
        return pendingMeshes() + (physOn && std::getenv("RG_PHYS") && !physChecked_ ? 1 : 0);
    }
    int drawnNodes() const { return (int)nodes_.size(); }
    int drawnWaterNodes() const { return waterDrawn_; }
    // Triangles drawn last frame: terrain (ground) and water.
    int64_t terrainTriangles() const { return terrainTris_; }
    int64_t waterTriangles() const { return waterTris_; }
    int drawnRoads() const { return roadsDrawn_; }
    // Drawn this frame: roads (surfaces, earthworks, junctions, tunnels) and
    // bridges (with their abutments).
    int64_t roadTriangles() const { return roadTris_; }
    int64_t bridgeTriangles() const { return bridgeTris_; }

private:
    // --- terrain
    struct TileKey {
        int level;
        int64_t x, y;
        bool operator==(const TileKey&) const = default;
    };
    struct TileKeyHash { size_t operator()(const TileKey& k) const; };
    struct Tile { int layer = -1; float zmin = 0, zmax = 0; uint64_t lastUsed = 0; bool stale = false; bool wet = false; };
    // Earthworks (earthworks.hpp): one stamp per road / junction pad, and
    // grading sites solved over junctions and interchanges. Immutable once
    // made, so worker jobs can hold on to them.
    std::unordered_map<uint64_t, std::shared_ptr<const Stamp>> stamps_;
    void setStamp(uint64_t key, std::shared_ptr<Stamp> st);
    void markStale(const Box& b);
    void updatePhysics(const Terrain& T, Workers& workers, V2 focus, const std::vector<RoadRef>& roads, const std::vector<Intersection>& ixs);
    void checkPhysics(V2 focus, const std::vector<RoadRef>& roads, const std::vector<Intersection>& ixs);
    std::unique_ptr<Physics> phys_;
    void setSolids(uint64_t group, std::vector<Builder::Solid>&& v);
    // Roadside props (props.hpp): a road's, from its full detail's build.
    // Standing: drawn per road cell with that detail; near the car, sleeping
    // bodies; hit: loose (drawn where their bodies are, then where they lie).
    void setProps(uint64_t road, std::vector<Prop>&& v);
    void updateProps();
    void buildLoose();
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, std::vector<PhysBox>>> solids_;  // group -> phys cell -> boxes
    std::unordered_set<uint64_t> solidsDirty_;                                                 // phys cells
    size_t physSolids_ = 0;
    bool solidsShown_ = false;
    double physSolidMs_ = 0;
    struct PhysCellState { int ver = 1, loaded = 0; bool inflight = false; };
    std::unordered_map<uint64_t, PhysCellState> physCells_;
    struct PhysDone { uint64_t key; int ver; PhysCellPtr cell; double ms; size_t tris; };
    std::vector<PhysDone> physDone_;  // (under mx_)
    double physMs_ = 0;
    size_t physBuilt_ = 0, physTris_ = 0;
    bool physChecked_ = false;
    int physQuiet_ = 0;
    void replanSites();
    struct SiteState { Box box; std::shared_ptr<const Site> site; };
    std::unordered_map<uint64_t, SiteState> sites_;  // by plan signature
    std::vector<std::pair<uint64_t, std::shared_ptr<const Site>>> sitesDone_;  // from the workers (under mx_)
    int sitesInflight_ = 0;
    bool stampsDirty_ = false;
    // Stamps computed on the workers (a road's or a pad's, from copies), its
    // mesh built on the frame once its stamp is in. Per key: the signature
    // it's for, and the stamp once done. stampGen_ changes on every reset.
    struct StampJob { uint64_t sig = 0; std::shared_ptr<Stamp> st; bool done = false; uint64_t frame = 0; };
    struct StampDone { uint64_t key, gen, sig; std::shared_ptr<Stamp> st; };
    std::unordered_map<uint64_t, StampJob> stampJobs_;
    // A road's meshes: built whole at a detail (0 full, 1, 2 far), then cut
    // into 512 m world cells (by each triangle's centre), each cell drawn at
    // the detail for its distance. Per road: the stamp its meshes are built
    // on, and per detail the signature built and the cells it filled.
    static constexpr double kRoadCell = 512.0;
    // Its utility line (poles.hpp), planned on the workers from its stamp
    // and the roads near it (nearSig: their keys, redone when the set of
    // roads changes): the signature planned for, and in flight. Its wires
    // are meshes of their own, in the same cells (wcells).
    struct RoadLod {
        uint64_t stampSig = 0, builtSig[3] = {0, 0, 0}, lastSeen = 0;
        std::shared_ptr<Stamp> st;
        std::vector<uint64_t> cells[3], wcells[3], scells[3];  // road, wires, sign panels
        uint64_t poleSig = 0, poleJob = 0, nearVer = 0, nearSig = 0;
        std::shared_ptr<const std::vector<PoleLine>> poles;
        std::shared_ptr<const std::vector<FenceRun>> fences;  // (planned with the poles)
    };
    struct PoleDone { uint64_t key, gen, sig; std::shared_ptr<const std::vector<PoleLine>> poles; std::shared_ptr<const std::vector<FenceRun>> fences; };
    std::vector<PoleDone> poleDone_;  // (under mx_)
    int polesInflight_ = 0;
    uint64_t roadsVer_ = 0;  // the set of roads (count, finalized): near roads are looked up again when it changes
    std::unordered_map<uint64_t, RoadLod> roadLods_;
    std::vector<StampDone> stampDone_;  // (under mx_)
    int stampsInflight_ = 0;
    uint64_t stampGen_ = 1;
    std::vector<Gore> gores_;  // ramp gores, for the road meshes
    uint64_t goresSig_ = 0;
    // Tunnel portals: the terrain isn't drawn in front of and just inside
    // each, below the tube's roof (the opening). Face centre, direction into
    // the tunnel, roof height, half width.
    struct Portal { V2 c, dir; double roof, hw, rise, wall, grade, bank; };  // roof: the crown; grade into the tunnel, bank: rise per m to its left
    std::vector<Portal> portals_;
    // The tunnels' roads, piece by piece (between samples): its middle, half width, road height at each end.
    struct TunnelSeg { V2 a, b; double za, zb, hw; };
    std::vector<TunnelSeg> tunnelSegs_;
    // How far into a tunnel a point is (0 outside, at a mouth; 1 well in): within a tunnel's
    // tube (tunnelSegs_), past the nearest mouth as road.frag's tunnelIn has it.
    double tunnelDepth(double x, double y, double z) const;
    float carTunnel_ = 0.0f;  // (the driven car's, eased)
    uint64_t stampSerial_ = 0, lastPlan_ = 0;
    struct TileResult { uint64_t gen; TileKey key; std::vector<float> h, forest, water, flow; float zmin, zmax; bool wet; std::vector<uint8_t> grass, canopy, cover; std::vector<uint16_t> slope; };
    struct NodeDraw { TileKey key; int layer; double ox, oy, size; int level; int quadrant; bool wet; };  // quadrant -1 = whole

    bool selectNode(int level, int64_t x, int64_t y, const double planes[6][4]);
    const Tile* tile(int level, int64_t x, int64_t y);  // resident tile, or null (and requests it)
    // ... without asking for it: for passes after the frame's requests are
    // out (a request made then would be dropped with want_, but stay in
    // requested_, so the tile would never be made again).
    const Tile* findTile(const TileKey& k) const {
        auto it = tiles_.find(k);
        return it == tiles_.end() ? nullptr : &it->second;
    }
    double nodeSize(int level) const;
    double range(int level) const { return 4.0 * nodeSize(level); }

    // --- roads
    struct Mesh {
        SDL_GPUBuffer* vb = nullptr;
        uint32_t count = 0;
        double ox = 0, oy = 0;
        Box bounds;
        double zmin = 0, zmax = 0;
        uint64_t sig = 0, lastSeen = 0;
        uint32_t bridgeTris = 0;  // of count / 3: bridges' (abutments; the rest is road)
        bool wire = false;        // power line wires (WireVtx; the wire pipeline)
        SDL_GPUBuffer* lampVb = nullptr;  // junctions: their signals' lit lenses (LampVtx; the lamp pipeline)
        uint32_t lampCount = 0;
    };
    struct Vtx { float x, y, z; uint32_t c; };

    Gpu* gpu_ = nullptr;
    SDL_GPUGraphicsPipeline* terrainFastPipe_ = nullptr;  // (nodes with no tunnel opening: no discard)
    SDL_GPUTexture *sceneColor_ = nullptr, *sceneDist_ = nullptr;
    SDL_GPUGraphicsPipeline *terrainShadowPipe_ = nullptr, *roadShadowPipe_ = nullptr, *signShadowPipe_ = nullptr;  // into the shadow maps
    // In view, or (with shadows) its shadow may be: the box swept away from the sun.
    bool seenOrCasts(const double planes[6][4], double x0, double y0, double z0, double x1, double y1, double z1) const;
    void renderShadows(SDL_GPUCommandBuffer* cmd);
    void renderHeadlightShadows(SDL_GPUCommandBuffer* cmd);
    void drawCasters(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const float viewProj[16],
                     const std::function<bool(double, double, double, double, double, double)>& overlaps, bool twoPlanes, bool faceCamera,
                     float reach);
    SDL_GPUGraphicsPipeline *terrainPipe_ = nullptr, *terrainWirePipe_ = nullptr, *roadPipe_ = nullptr, *roadWirePipe_ = nullptr;
    SDL_GPUGraphicsPipeline *waterPipe_ = nullptr, *waterWirePipe_ = nullptr, *powerWirePipe_ = nullptr, *signPipe_ = nullptr;
    SDL_GPUGraphicsPipeline* lampPipe_ = nullptr;  // signals' lit lenses (lamp.vert)
    SDL_GPUGraphicsPipeline* waterTracePipe_ = nullptr;  // the reflections, at half the resolution (water.frag:TRACE)
    SDL_GPUTexture* ssr_ = nullptr;                      // ... traced: RGBA16F, half the target's size (premultiplied, weight)
    uint32_t ssrW_ = 0, ssrH_ = 0;
    SDL_GPUTexture* signAtlas_ = nullptr;  // assets/signs/atlas.png
    SDL_GPUSampler* signSampler_ = nullptr;
    bool loadSignAtlas();
    SDL_GPUSampler* nearest_ = nullptr;
    SDL_GPUTexture *grassDiff_ = nullptr, *grassNrm_ = nullptr;  // the ground textures (mipmapped)
    // The canopy's texture (made at start, makeCanopyTexture): the woods from
    // above, 1024 m across tiling (crownSize 8 m), mipmapped: colour (a
    // multiplier on the canopy's colour, halved) and normals (world: x, y up).
    SDL_GPUTexture *canopyCol_ = nullptr, *canopyNrm_ = nullptr;
    bool makeCanopyTexture();
    SDL_GPUSampler* repeat_ = nullptr;                             // trilinear, anisotropic (4x), wrapping: the ground's colour
    SDL_GPUSampler* repeatPlain_ = nullptr;                        // trilinear, wrapping: its variation, normals
    float grassMean_[4] = {0.5f, 0.5f, 0.5f, 1};                   // the diffuse texture's mean colour
    // The roads' surfaces (assets/textures/asphalt, gravel): their maps (mipmapped), colour maps' means; read or stand-ins.
    // asphalt, gravel, rock, forest floor (terrain.frag binds gravel to forest in one run), the concretes:
    // board-formed, flat, brushed (assets/textures/<name>/)
    static constexpr int kSurfaces = 7;
    SDL_GPUTexture *surfaceDiff_[kSurfaces] = {}, *surfaceNrm_[kSurfaces] = {};
    float surfaceMean_[kSurfaces][3] = {};
    bool surfaceOk_[kSurfaces] = {};
    bool loadGroundTextures();
    SDL_GPUTexture* heights_ = nullptr;  // RGBA32F array (height, forest, detail mask, water surface), one layer per tile
    SDL_GPUTexture* canopy_ = nullptr;   // R8 array beside it: the woods' cover for trees (woodsCover), for the canopy shell
    SDL_GPUTexture* slope_ = nullptr;    // RG16F array, kTileRes^2 a tile: the ground's slope per height sample (terrain.frag's normals)
    SDL_GPUTexture* cover_ = nullptr;    // R8 array, kCoverRes^2 a tile: the same, fine (woodsCoverFine), for the canopy's colour
    SDL_GPUSampler* clampLinear_ = nullptr;
    // Terrain grids: 64 cells per node side on the finest level (its detail
    // relief needs 1 m), 32 on the rest (one cell per height sample), and
    // their quadrants (32, 16).
    SDL_GPUBuffer *halfVB_ = nullptr, *halfIB_ = nullptr, *quarterVB_ = nullptr, *quarterIB_ = nullptr;
    uint32_t halfIndices_ = 0, quarterIndices_ = 0;
    // The water's grid: coarser (flat water needs few triangles; the depth
    // test against the ground draws the shoreline).
    SDL_GPUBuffer *waterVB_ = nullptr, *waterIB_ = nullptr, *waterHalfVB_ = nullptr, *waterHalfIB_ = nullptr;
    uint32_t waterIndices_ = 0, waterHalfIndices_ = 0;
    int waterDrawn_ = 0;
    int64_t terrainTris_ = 0, waterTris_ = 0;

    const Terrain* T_ = nullptr;
    Workers* workers_ = nullptr;
    uint64_t frame_ = 0, gen_ = 1;
    std::unordered_map<TileKey, Tile, TileKeyHash> tiles_;
    std::vector<int> freeLayers_;
    std::vector<TileKey> want_;
    size_t tilesWanted_ = 0;
    int tilesInflight_ = 0;
    std::unordered_map<TileKey, bool, TileKeyHash> requested_;
    std::mutex mx_;
    std::vector<TileResult> done_;
    std::vector<NodeDraw> nodes_;

    std::unordered_map<uint64_t, Mesh> meshes_;
    // Each road's signature (what its meshes are built from), kept while a
    // cheap fingerprint of it holds: hashing a whole cross-section for every
    // road every frame cost most of the frame. Fully redone every 32 frames
    // anyway, in case something changed that the fingerprint misses.
    struct SigCache { uint64_t fp = 0, sig = 0, checked = 0, used = 0; };
    std::unordered_map<const Road*, SigCache> sigs_;
    uint64_t roadSig(const Road& r);
    std::vector<const Mesh*> drawList_, wireList_, signList_;
    LaneGraph lanes_;
    std::shared_ptr<LaneGraph> lanesDone_;  // (under mx_)
    double lanesMs_ = 0;                    // (under mx_)
    bool lanesInflight_ = false;
    std::unordered_map<uint64_t, std::pair<uint64_t, std::shared_ptr<const Road>>> laneRoads_;  // road key -> (its sig, a copy)
    uint64_t lanesSig_ = 0, lanesBuilt_ = 0;
    V2 lanesAt_{1e30, 1e30};
    Mesh lanesMesh_, solidsMesh_, carMesh_;
    struct PropCell { Mesh post, panel; };
    struct RoadProps {
        std::vector<Prop> props;
        std::unordered_map<uint64_t, PropCell> cells;  // by road cell (kRoadCell): the ones standing there
        Box bounds;
    };
    std::unordered_map<uint64_t, RoadProps> props_;  // by road key (kept with its RoadLod)
    void propCells(RoadProps& rp, uint64_t onlyCell, bool all);  // its standing meshes (one cell, or all)
    void releaseProps(RoadProps& rp);
    struct PropBody { int body; uint64_t road; size_t index; };
    std::unordered_map<uint64_t, PropBody> propBodies_;  // standing props near the car: their (sleeping) bodies, by id
    struct LooseProp { Prop p; int body = -1; double R[9], foot[3]; };
    std::unordered_map<uint64_t, LooseProp> loose_;  // knocked over, by id (for good)
    Mesh loosePost_, loosePanel_;
    bool looseDirty_ = false;
    // Turn arrows painted on the lanes coming up to junctions (from the lane
    // graph's turns), round the camera; rebuilt as the lanes or it move.
    Mesh arrowsMesh_;
    V2 arrowsAt_{1e30, 1e30};
    void buildArrowsMesh();
    // Motion vectors of what moves on its own (the car), for TAA: each
    // vertex now (from the camera now) and last frame (from the camera
    // then), drawn into motion_ (renderMotion).
    SDL_GPUGraphicsPipeline* motionPipe_ = nullptr;
    // Traffic: its kinds' models in one mesh (near and far versions), an instance a car (TrafficInst), drawn by trafficmodel.vert.
    struct TrafficInst { float cur[4], prev[4], paint[4], tilt[4], wheel[4] = {}; };  // tilt: roll, last frame's roll, pitch; wheel: spin, steer, last frame's
    float trafficWheels_[kCarKindCount][4][4] = {};  // each kind's wheels' centres (its frame: x forward, y left, z up), radius
    // The traffic cars near the driven car as physics bodies (by car id),
    // and the wrecks (cars it hit: free bodies, obstacles to the traffic).
    std::unordered_map<uint32_t, int> trafficBodies_;
    struct Wreck { int body; uint8_t kind; uint32_t paint; double x, y, z, yaw, pitch, roll, px, py, pz, pyaw, ppitch, proll; };
    std::vector<Wreck> wrecks_;
    // Crushed grass (crush.hpp): this frame's footprints (the driven car's
    // wheels and body where it's on the ground, traffic's wheels, wrecks).
    Crush crush_;
    void crushPrints(const std::vector<std::array<PhysVec, 8>>& carBoxes);
    void syncTrafficBodies();
    SDL_GPUGraphicsPipeline *trafficPipe_ = nullptr, *trafficShadowPipe_ = nullptr, *trafficMotionPipe_ = nullptr;
    SDL_GPUBuffer *trafficMeshVb_ = nullptr, *trafficInstVb_ = nullptr;
    uint32_t trafficMeshVerts_ = 0, trafficInstCap_ = 0, trafficCount_ = 0;
    uint32_t trafficKindFirst_[kCarKindCount][2] = {}, trafficKindVerts_[kCarKindCount][2] = {};  // (each kind's vertices in the mesh: near, far)
    uint32_t trafficKindStart_[kCarKindCount * 2] = {}, trafficKindCount_[kCarKindCount * 2] = {};  // (its instances, by kind and near / far)
    float trafficLamp_[kCarKindCount][2] = {};  // (each kind's headlights: how far ahead of its middle, how high)
    void buildTrafficMesh();
    bool trafficWarmed_ = false;
    uint64_t lanesWant_ = 0;  // (the roads' signature now: lanesSig_ is the built graph's)
    void updateTraffic();
    void drawTraffic(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, SDL_GPUGraphicsPipeline* pipe);
    SDL_GPUTexture* motion_ = nullptr;
    SDL_GPUBuffer* motionVb_ = nullptr;
    uint32_t motionCount_ = 0;
    std::vector<std::array<PhysVec, 8>> lastCarBoxes_;
    // The driven car's model (carmodel.hpp): loaded with the physics (its
    // build theirs), its parts' poses this frame and last (motion).
    CarModel carModel_;
    CarInterior cabin_;            // its cabin (interior.hpp), the cockpit view's
    uint32_t carBodyVerts_ = 0;    // the model's vertices before the cabin's
    double lastSteerShown_ = 0, steerNow_ = 0;
    double nearZ_ = 0.5;           // the projection's near plane (m)
    bool cockpitOn() const { return cockpit && cabin_.ok && carPosed_; }
    bool carModelOk_ = false;
    SDL_GPUBuffer* carModelVb_ = nullptr;
    SDL_GPUGraphicsPipeline *carModelPipe_ = nullptr, *carModelShadowPipe_ = nullptr, *carModelMotionPipe_ = nullptr, *carReflPipe_ = nullptr;
    PartPose carPose_[5]{}, lastCarPose_[5]{};
    bool carPosed_ = false, lastCarPosed_ = false, castingHeadlights_ = false;
    double carPoseCam_[3]{};
    struct CarPartsU { float cur[6][16], prev[6][16], info[4]; };  // (the body, four wheels, the steering wheel)
    void carPartsU(CarPartsU& u, bool shadow) const;
    void drawCarModel(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, SDL_GPUGraphicsPipeline* pipe, bool shadow);
    double lastCam_[3] = {0, 0, 0};
    float lastFlat_[16] = {};
    bool haveLast_ = false;  // (solidsMesh_: RG_SOLIDS, the collision boxes, red)
    void buildLanesMesh();
    // The junction legs by road (for its signs); rebuilt when the junctions change.
    std::unordered_map<EdgeKey, std::vector<SignLeg>, EdgeKeyHash> signLegs_;
    uint64_t signLegsSig_ = 0;
    std::unordered_map<EdgeKey, std::vector<ExitSign>, EdgeKeyHash> exits_;  // per freeway: its exits' guide signs (signs.hpp)
    uint64_t exitsSig_ = 0;
    int meshesWanted_ = 0, roadsDrawn_ = 0;
    int64_t roadTris_ = 0, bridgeTris_ = 0;  // drawn this frame

    // --- trees: placement cells (kTreeCell) round the camera, each in a slot
    // of the trees' GPU buffer; redone when the ground under them changes
    // (stamps, sites) or the placement parameters do.
    struct TreeCell { int slot = -1; uint32_t count = 0; float zmin = 0, zmax = 0; bool stale = false; };
    // A cell's natural ground (before earthworks), kept so a redo (a stamp
    // landing near it) only applies the earthworks again; empty: no woods
    // anywhere near it (from the cheap woods field), nothing sampled.
    struct TreeNat { std::vector<float> h, forest, water; bool empty = false; };
    struct TreeResult { uint64_t gen, sig; int64_t x, y; std::vector<TreeInst> trees; float zmin, zmax; std::shared_ptr<const TreeNat> nat; };
    static uint64_t treeKey(int64_t x, int64_t y) { return (uint64_t)(uint32_t)x << 32 | (uint32_t)y; }
    std::unordered_map<uint64_t, TreeCell> treeCells_;
    std::unordered_map<uint64_t, std::shared_ptr<const TreeNat>> treeNat_;
    std::unordered_map<uint64_t, bool> treeRequested_;  // in flight (true: something changed under it meanwhile)
    std::vector<int> treeFreeSlots_;
    std::vector<TreeResult> treeDone_;  // from the workers (under mx_)
    int treeInflight_ = 0, treeWanted_ = 0;
    uint64_t treeSig_ = 0;
    void markTreesStale(const Box& b);
    void updateTrees(const double planes[6][4], const float wind[4]);

    float viewProj_[16] = {};
    float viewProjFlat_[16] = {};
public:
    const float* viewProj() const { return viewProj_; }  // (camera-relative; with the jitter)
    const float* viewProjFlat() const { return viewProjFlat_; }  // (... without it)
    // The motion vectors (after the opaque pass, before TAA's resolve); the texture (null: none).
    void renderMotion(SDL_GPUCommandBuffer* cmd);
    SDL_GPUTexture* motion() const { return motion_; }
    const double* camF() const { return skyF_; }  // the camera's forward, right / fx, up / fy (the sky's)
    const double* camR() const { return skyR_; }
    const double* camU() const { return skyU_; }
    float jitter[2] = {0, 0};  // the projection's sub-pixel offset this frame (NDC; TAA, taa.hpp), set before update
    bool temporal = false;     // TAA on: the shadows' filter, the reflections take fewer looks, jittered (it blends them)
private:
    double skyF_[3] = {1, 0, 0}, skyR_[3] = {0, 1, 0}, skyU_[3] = {0, 0, 1};  // camera basis for the sky (right / fx, up / fy)
    uint64_t skyTicks_ = 0;
    double aspect_ = 1.6;
    // The detail relief's parameters this frame (camera xy mod its period, amplitude, range).
    void detailParams(float out[4]) const;
};

}  // namespace rg
