#include "gpu.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <SPIRV/GlslangToSpv.h>
#include <spirv_msl.hpp>

namespace rg {
namespace {

enum Stage { kVertex, kFragment, kCompute };

// A shader name may carry defines: "terrain.frag:NO_PORTALS" is terrain.frag
// compiled with #define NO_PORTALS.
std::string fileOf(const std::string& name) { return name.substr(0, name.find(':')); }

Stage stageOf(const std::string& full) {
    const std::string name = fileOf(full);
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".vert") == 0) return kVertex;
    if (name.size() > 5 && name.compare(name.size() - 5, 5, ".frag") == 0) return kFragment;
    return kCompute;
}

}  // namespace

bool Gpu::init(SDL_Window* window, bool claimWindow) {
    dev_ = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV | SDL_GPU_SHADERFORMAT_MSL, false, nullptr);
    if (!dev_) {
        std::fprintf(stderr, "SDL_CreateGPUDevice: %s\n", SDL_GetError());
        return false;
    }
    msl_ = (SDL_GetGPUShaderFormats(dev_) & SDL_GPU_SHADERFORMAT_MSL) != 0;
    if (claimWindow && !SDL_ClaimWindowForGPUDevice(dev_, window)) {
        std::fprintf(stderr, "SDL_ClaimWindowForGPUDevice: %s\n", SDL_GetError());
        return false;
    }
    static const bool glslangReady = glslang::InitializeProcess();
    (void)glslangReady;
    return true;
}

void Gpu::shutdown() {
    if (dev_) SDL_DestroyGPUDevice(dev_);
    dev_ = nullptr;
}

bool Gpu::compile(const std::string& name, int stage, Shader& out) {
    const std::string path = std::string(RG_SHADER_DIR) + "/" + fileOf(name);
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "shader %s: can't open %s\n", name.c_str(), path.c_str());
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();
    // #include "file" (a line of its own, from the shader directory, once each, not nested).
    for (size_t at = text.find("#include \""); at != std::string::npos; at = text.find("#include \"", at)) {
        const size_t q0 = at + 10, q1 = text.find('"', q0), eol = text.find('\n', at);
        std::ifstream inc(std::string(RG_SHADER_DIR) + "/" + text.substr(q0, q1 - q0));
        if (!inc || q1 == std::string::npos) {
            std::fprintf(stderr, "shader %s: can't include %s\n", name.c_str(), text.substr(q0, q1 - q0).c_str());
            return false;
        }
        std::stringstream is;
        is << inc.rdbuf();
        text.replace(at, (eol == std::string::npos ? text.size() : eol) - at, is.str());
    }
    if (const size_t c = name.find(':'); c != std::string::npos) {  // the defines, after the #version line
        std::string defs;
        for (size_t a = c + 1; a <= name.size();) {
            const size_t b = std::min(name.find(':', a), name.size());
            defs += "#define " + name.substr(a, b - a) + "\n";
            a = b + 1;
        }
        const size_t eol = text.find('\n') + 1;
        text.insert(eol, defs + "#line 2\n");
    }

    const EShLanguage lang = stage == kVertex ? EShLangVertex : stage == kFragment ? EShLangFragment : EShLangCompute;
    glslang::TShader sh(lang);
    const char* src = text.c_str();
    const char* nm = name.c_str();
    sh.setStringsWithLengthsAndNames(&src, nullptr, &nm, 1);
    sh.setEnvInput(glslang::EShSourceGlsl, lang, glslang::EShClientVulkan, 100);
    sh.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_0);
    sh.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_0);
    if (!sh.parse(GetDefaultResources(), 450, false, EShMsgDefault)) {
        std::fprintf(stderr, "shader %s:\n%s\n", name.c_str(), sh.getInfoLog());
        return false;
    }
    glslang::TProgram prog;
    prog.addShader(&sh);
    if (!prog.link(EShMsgDefault)) {
        std::fprintf(stderr, "shader %s (link):\n%s\n", name.c_str(), prog.getInfoLog());
        return false;
    }
    std::vector<uint32_t> spv;
    glslang::SpvOptions so;
    glslang::GlslangToSpv(*prog.getIntermediate(lang), spv, &so);

    // Reflection: resource counts (and, for Metal, SDL's index layout).
    spirv_cross::CompilerMSL comp(spv);
    const spirv_cross::ShaderResources res = comp.get_shader_resources();
    auto binding = [&](const spirv_cross::Resource& r) { return comp.get_decoration(r.id, spv::DecorationBinding); };
    auto byBinding = [&](const auto& in) {
        std::vector<spirv_cross::Resource> v(in.begin(), in.end());
        std::sort(v.begin(), v.end(), [&](auto& a, auto& b) { return binding(a) < binding(b); });
        return v;
    };
    auto readOnlyImage = [&](const spirv_cross::Resource& r) { return comp.get_decoration(r.id, spv::DecorationNonWritable) != 0; };
    auto readOnlyBuffer = [&](const spirv_cross::Resource& r) { return comp.get_buffer_block_flags(r.id).get(spv::DecorationNonWritable); };

    std::vector<spirv_cross::Resource> sampled = byBinding(res.sampled_images), images = byBinding(res.storage_images),
                                       buffers = byBinding(res.storage_buffers), uniforms = byBinding(res.uniform_buffers);
    std::vector<spirv_cross::Resource> roImages, rwImages, roBuffers, rwBuffers;
    for (auto& r : images) (stage != kCompute || readOnlyImage(r) ? roImages : rwImages).push_back(r);
    for (auto& r : buffers) (stage != kCompute || readOnlyBuffer(r) ? roBuffers : rwBuffers).push_back(r);
    out.samplers = (uint32_t)sampled.size();
    out.storageTextures = (uint32_t)roImages.size();
    out.storageBuffers = (uint32_t)roBuffers.size();
    out.rwTextures = (uint32_t)rwImages.size();
    out.rwBuffers = (uint32_t)rwBuffers.size();
    out.uniformBuffers = (uint32_t)uniforms.size();
    if (stage == kCompute)
        for (int k = 0; k < 3; ++k) out.threads[k] = std::max(1u, comp.get_execution_mode_argument(spv::ExecutionModeLocalSize, k));

    if (!msl_) {
        out.code.resize(spv.size() * 4);
        std::memcpy(out.code.data(), spv.data(), out.code.size());
        out.format = "spirv";
        out.entry = "main";
        return true;
    }
    const spv::ExecutionModel model = stage == kVertex ? spv::ExecutionModelVertex
                                      : stage == kFragment ? spv::ExecutionModelFragment
                                                           : spv::ExecutionModelGLCompute;
    auto bind = [&](const spirv_cross::Resource& r, uint32_t buffer, uint32_t texture, uint32_t sampler) {
        spirv_cross::MSLResourceBinding b;
        b.stage = model;
        b.desc_set = comp.get_decoration(r.id, spv::DecorationDescriptorSet);
        b.binding = binding(r);
        b.msl_buffer = buffer;
        b.msl_texture = texture;
        b.msl_sampler = sampler;
        comp.add_msl_resource_binding(b);
    };
    // [[texture]]: sampled, then (read-only) storage, then read-write storage.
    // [[sampler]]: matching the sampled textures.
    // [[buffer]]: uniform buffers, then (read-only) storage, then read-write storage.
    uint32_t t = 0, b = 0;
    for (auto& r : sampled) { bind(r, 0, t, t); ++t; }
    for (auto& r : roImages) bind(r, 0, t++, 0);
    for (auto& r : rwImages) bind(r, 0, t++, 0);
    for (auto& r : uniforms) bind(r, b++, 0, 0);
    for (auto& r : roBuffers) bind(r, b++, 0, 0);
    for (auto& r : rwBuffers) bind(r, b++, 0, 0);
    spirv_cross::CompilerMSL::Options mo = comp.get_msl_options();
    mo.platform = spirv_cross::CompilerMSL::Options::macOS;
    mo.set_msl_version(2, 1);
    comp.set_msl_options(mo);
    std::string msl;
    try {
        msl = comp.compile();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "shader %s (MSL): %s\n", name.c_str(), e.what());
        return false;
    }
    out.code.assign(msl.begin(), msl.end());
    out.format = "msl";
    out.entry = comp.get_cleansed_entry_point_name("main", model);
    return true;
}

SDL_GPUShader* Gpu::shader(const std::string& name) {
    const Stage st = stageOf(name);
    Shader s;
    if (st == kCompute || !compile(name, st, s)) return nullptr;
    SDL_GPUShaderCreateInfo ci{};
    ci.code = s.code.data();
    ci.code_size = s.code.size();
    ci.entrypoint = s.entry.c_str();
    ci.format = msl_ ? SDL_GPU_SHADERFORMAT_MSL : SDL_GPU_SHADERFORMAT_SPIRV;
    ci.stage = st == kVertex ? SDL_GPU_SHADERSTAGE_VERTEX : SDL_GPU_SHADERSTAGE_FRAGMENT;
    ci.num_samplers = s.samplers;
    ci.num_storage_textures = s.storageTextures;
    ci.num_storage_buffers = s.storageBuffers;
    ci.num_uniform_buffers = s.uniformBuffers;
    SDL_GPUShader* sh = SDL_CreateGPUShader(dev_, &ci);
    if (!sh) std::fprintf(stderr, "SDL_CreateGPUShader %s: %s\n", name.c_str(), SDL_GetError());
    return sh;
}

SDL_GPUComputePipeline* Gpu::computePipeline(const std::string& name) {
    Shader s;
    if (!compile(name, kCompute, s)) return nullptr;
    SDL_GPUComputePipelineCreateInfo ci{};
    ci.code = s.code.data();
    ci.code_size = s.code.size();
    ci.entrypoint = s.entry.c_str();
    ci.format = msl_ ? SDL_GPU_SHADERFORMAT_MSL : SDL_GPU_SHADERFORMAT_SPIRV;
    ci.num_samplers = s.samplers;
    ci.num_readonly_storage_textures = s.storageTextures;
    ci.num_readonly_storage_buffers = s.storageBuffers;
    ci.num_readwrite_storage_textures = s.rwTextures;
    ci.num_readwrite_storage_buffers = s.rwBuffers;
    ci.num_uniform_buffers = s.uniformBuffers;
    ci.threadcount_x = s.threads[0];
    ci.threadcount_y = s.threads[1];
    ci.threadcount_z = s.threads[2];
    SDL_GPUComputePipeline* p = SDL_CreateGPUComputePipeline(dev_, &ci);
    if (!p) std::fprintf(stderr, "SDL_CreateGPUComputePipeline %s: %s\n", name.c_str(), SDL_GetError());
    return p;
}

SDL_GPUTexture* Gpu::texture(uint32_t w, uint32_t h, SDL_GPUTextureFormat fmt, SDL_GPUTextureUsageFlags usage,
                             uint32_t layers, SDL_GPUSampleCount samples, uint32_t levels) {
    SDL_GPUTextureCreateInfo ci{};
    ci.type = layers > 1 ? SDL_GPU_TEXTURETYPE_2D_ARRAY : SDL_GPU_TEXTURETYPE_2D;
    ci.format = fmt;
    ci.usage = usage;
    ci.width = w;
    ci.height = h;
    ci.layer_count_or_depth = layers;
    ci.num_levels = levels;
    ci.sample_count = samples;
    SDL_GPUTexture* t = SDL_CreateGPUTexture(dev_, &ci);
    if (!t) std::fprintf(stderr, "SDL_CreateGPUTexture: %s\n", SDL_GetError());
    return t;
}

SDL_GPUBuffer* Gpu::buffer(SDL_GPUBufferUsageFlags usage, uint32_t size) {
    SDL_GPUBufferCreateInfo ci{};
    ci.usage = usage;
    ci.size = size;
    SDL_GPUBuffer* b = SDL_CreateGPUBuffer(dev_, &ci);
    if (!b) std::fprintf(stderr, "SDL_CreateGPUBuffer: %s\n", SDL_GetError());
    return b;
}

void Gpu::uploadTexture(SDL_GPUTexture* tex, const void* data, uint32_t w, uint32_t h, uint32_t bpp, uint32_t layer, uint32_t x,
                        uint32_t y, uint32_t mip) {
    const uint32_t off = (uint32_t)((staging_.size() + 255) & ~size_t(255));
    staging_.resize(off + (size_t)w * h * bpp);
    std::memcpy(staging_.data() + off, data, (size_t)w * h * bpp);
    texUps_.push_back({tex, off, w, h, layer, x, y, mip});
}

void Gpu::uploadBuffer(SDL_GPUBuffer* buf, const void* data, uint32_t size, uint32_t dst) {
    if (size == 0) return;
    const uint32_t off = (uint32_t)((staging_.size() + 15) & ~size_t(15));
    staging_.resize(off + size);
    std::memcpy(staging_.data() + off, data, size);
    bufUps_.push_back({buf, off, size, dst});
}

void Gpu::releaseBuffer(SDL_GPUBuffer* buf) {
    if (!buf) return;
    bufUps_.erase(std::remove_if(bufUps_.begin(), bufUps_.end(), [buf](const BufUp& u) { return u.buf == buf; }), bufUps_.end());
    SDL_ReleaseGPUBuffer(dev_, buf);
}

void Gpu::flushUploads(SDL_GPUCommandBuffer* cmd) {
    if (texUps_.empty() && bufUps_.empty()) return;
    SDL_GPUTransferBufferCreateInfo tci{};
    tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    tci.size = (uint32_t)staging_.size();
    SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(dev_, &tci);
    void* p = SDL_MapGPUTransferBuffer(dev_, tb, false);
    std::memcpy(p, staging_.data(), staging_.size());
    SDL_UnmapGPUTransferBuffer(dev_, tb);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    for (const TexUp& u : texUps_) {
        SDL_GPUTextureTransferInfo src{};
        src.transfer_buffer = tb;
        src.offset = u.off;
        src.pixels_per_row = u.w;
        src.rows_per_layer = u.h;
        SDL_GPUTextureRegion dst{};
        dst.texture = u.tex;
        dst.layer = u.layer;
        dst.mip_level = u.mip;
        dst.x = u.x;
        dst.y = u.y;
        dst.w = u.w;
        dst.h = u.h;
        dst.d = 1;
        SDL_UploadToGPUTexture(cp, &src, &dst, false);
    }
    for (const BufUp& u : bufUps_) {
        SDL_GPUTransferBufferLocation src{tb, u.off};
        SDL_GPUBufferRegion dst{u.buf, u.dst, u.size};
        SDL_UploadToGPUBuffer(cp, &src, &dst, false);
    }
    SDL_EndGPUCopyPass(cp);
    SDL_ReleaseGPUTransferBuffer(dev_, tb);
    staging_.clear();
    texUps_.clear();
    bufUps_.clear();
}

}  // namespace rg
