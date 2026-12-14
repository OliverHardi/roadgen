#pragma once
// Minimal 2D renderer: a batched colored-triangle painter for lines and dots
// (sized in screen points) plus textured quads for terrain chunks.
// All geometry is built camera-relative, so float precision never degrades
// no matter how far from the origin the camera is.
//
// Draw calls are recorded during the frame; upload() queues the vertex data
// for the frame's copy pass and draw() replays them inside a render pass.
#include <vector>

#include "gpu.hpp"
#include "math.hpp"

namespace rg {

inline uint32_t rgba(int r, int g, int b, int a = 255) {
    return (uint32_t)r | ((uint32_t)g << 8) | ((uint32_t)b << 16) | ((uint32_t)a << 24);
}

class Painter {
public:
    bool init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples);
    void shutdown();
    // mpp = meters per screen point; viewW/H in points.
    void begin(V2 camera, double mpp, double viewW, double viewH);
    void polyline(const V2* p, size_t n, float widthPt, uint32_t color);
    void segment(V2 a, V2 b, float widthPt, uint32_t color);
    void dashed(V2 a, V2 b, float widthPt, float dashPt, uint32_t color);
    void circle(V2 c, float radiusPt, uint32_t color, int segments = 18);
    // Filled strip between two matching polylines (world coordinates).
    void ribbon(const V2* a, const V2* b, size_t n, uint32_t color);
    // Dashes measured in meters along the line, starting at pattern phase `phase`.
    void dashedPolyline(const V2* p, size_t n, float widthPt, double dash, double gap, double phase, uint32_t color);
    double mpp() const { return mpp_; }
    void image(SDL_GPUTexture* tex, const Box& world);
    void flush();  // ends the current batch (keeps draw order)
    void upload();
    void draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass);

private:
    struct Vert { float x, y; uint32_t c; };
    struct TexVert { float x, y, u, v; };
    struct Item { SDL_GPUTexture* tex; uint32_t first, count; };  // tex null: colored triangles
    void tri(V2 a, V2 b, V2 c, uint32_t col);

    Gpu* gpu_ = nullptr;
    SDL_GPUGraphicsPipeline *pipeColor_ = nullptr, *pipeTex_ = nullptr;
    SDL_GPUSampler* sampler_ = nullptr;
    SDL_GPUBuffer *vbColor_ = nullptr, *vbTex_ = nullptr;
    uint32_t capColor_ = 0, capTex_ = 0;
    std::vector<Vert> verts_;
    std::vector<TexVert> texVerts_;
    std::vector<Item> items_;
    size_t batchStart_ = 0;
    std::vector<V2> tmp_, left_, right_;
    V2 cam_;
    double mpp_ = 1;
    float scale_[2] = {1, 1};
};

}  // namespace rg
