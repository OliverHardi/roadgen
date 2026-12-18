#pragma once
// Thin layer over SDL_gpu: the device, GLSL shaders compiled at startup, and
// uploads batched into one copy pass per frame.
//
// Shaders are plain GLSL (#version 450) following SDL_gpu's SPIR-V binding
// convention:
//   vertex:   set 0 = sampled textures, then storage textures, then storage buffers; set 1 = uniform buffers
//   fragment: set 2 = sampled textures, then storage textures, then storage buffers; set 3 = uniform buffers
//   compute:  set 0 = sampled textures, read-only storage textures, read-only storage buffers;
//             set 1 = read-write storage textures, read-write storage buffers; set 2 = uniform buffers
// They're compiled with glslang to SPIR-V; on Metal, SPIRV-Cross turns that
// into MSL with SDL's index layout. Resource counts come from reflection.
#include <SDL3/SDL.h>

#include <string>
#include <vector>

namespace rg {

// The opaque 3D pass's second target: each pixel's distance from the camera
// (m), resolved with the colour for the water's reflections and refraction.
inline constexpr SDL_GPUTextureFormat kSceneDistFormat = SDL_GPU_TEXTUREFORMAT_R16G16_FLOAT;  // distance (m), the sky light's share times how much AO it takes
// The 3D scene's colour: linear light, past 1 (exposed and tone-mapped after: post.hpp).
inline constexpr SDL_GPUTextureFormat kHdrFormat = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;

class Gpu {
public:
    bool init(SDL_Window* window, bool claimWindow);
    void shutdown();
    SDL_GPUDevice* device() const { return dev_; }

    // Loads shaders/<name> (stage from the extension: .vert / .frag / .comp).
    SDL_GPUShader* shader(const std::string& name);
    SDL_GPUComputePipeline* computePipeline(const std::string& name);

    SDL_GPUTexture* texture(uint32_t w, uint32_t h, SDL_GPUTextureFormat fmt, SDL_GPUTextureUsageFlags usage,
                            uint32_t layers = 1, SDL_GPUSampleCount samples = SDL_GPU_SAMPLECOUNT_1, uint32_t levels = 1);
    SDL_GPUBuffer* buffer(SDL_GPUBufferUsageFlags usage, uint32_t size);
    // Queued until flushUploads (the data is copied now).
    void uploadTexture(SDL_GPUTexture* tex, const void* data, uint32_t w, uint32_t h, uint32_t bytesPerPixel,
                       uint32_t layer = 0, uint32_t x = 0, uint32_t y = 0, uint32_t mip = 0);
    void uploadBuffer(SDL_GPUBuffer* buf, const void* data, uint32_t size, uint32_t offset = 0);
    // Releases a buffer, dropping any upload to it still queued (it may be
    // released the frame it was filled: a queued upload must not outlive it).
    void releaseBuffer(SDL_GPUBuffer* buf);
    // Records every queued upload as one copy pass (before any render pass).
    void flushUploads(SDL_GPUCommandBuffer* cmd);

private:
    struct Shader { std::vector<uint8_t> code; const char* format = ""; std::string entry; uint32_t samplers = 0,
                    storageTextures = 0, storageBuffers = 0, uniformBuffers = 0, rwTextures = 0, rwBuffers = 0,
                    threads[3] = {1, 1, 1}; };
    bool compile(const std::string& name, int stage, Shader& out);

    SDL_GPUDevice* dev_ = nullptr;
    bool msl_ = false;
    struct TexUp { SDL_GPUTexture* tex; uint32_t off, w, h, layer, x, y, mip; };
    struct BufUp { SDL_GPUBuffer* buf; uint32_t off, size, dst; };
    std::vector<uint8_t> staging_;
    std::vector<TexUp> texUps_;
    std::vector<BufUp> bufUps_;
};

}  // namespace rg
