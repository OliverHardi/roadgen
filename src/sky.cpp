#include "sky.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

#include "imgui.h"
#include "noise.hpp"

namespace rg {
namespace {

constexpr double kPi = 3.14159265358979323846;
// The atmosphere (m): the ground's and the top's radius; scattering and
// extinction per m at sea level, and the heights they thin over.
constexpr double kRg = 6360e3, kRt = 6460e3;
constexpr double kBetaR[3] = {5.802e-6, 13.558e-6, 33.1e-6}, kHR = 8000.0;
constexpr double kBetaMs = 3.996e-6, kBetaMe = 4.40e-6, kHM = 1200.0, kMieG = 0.8;
constexpr double kOzone[3] = {0.650e-6, 1.881e-6, 0.085e-6};  // absorption, a layer 25 km up (+-15)
constexpr double kSunE = 20.0;  // the sun's irradiance (the table's units)
constexpr int kCloudShadowRes = 2048;           // the cumulus' shadow map: texels across ...
constexpr double kCloudShadowSize = 120000.0;   // ... and m (clouds.frag:SHADOW has it too): reaching a low sun's far clouds
constexpr double kExposure = 2.5;  // radiance to the scene's linear light (times p.exposure; post.cpp exposes it after)
constexpr double kSolar[3] = {1.474, 1.8504, 1.91198};  // the sun's spectrum at the top (680, 550, 440 nm)
constexpr int kTH = 64, kTM = 256;  // transmittance table: heights (sqrt spaced) x cos zenith
constexpr int kLut = 64;            // the sky's table: azimuth from the sun (0..pi) x elevation (squared toward the horizon)
constexpr int kNoise = 256;         // the clouds' noise (tiles)
constexpr int kDetail = 64;         // their 3D detail (tiles)
constexpr double kRefElev = 50.0;   // the reference sun (degrees up): light multipliers 1

struct SkyU {
    float sun[4];        // toward the sun; w: -
    float f[4], r[4], u[4];
    float fog[4];        // away from the sun (linear); w: exposure
    float fogSun[4];     // toward it; w: how tightly
    float sunRad[4];     // the sun's radiance here (rgb); w: night (the stars)
    float ambRad[4];     // the sky's (for the clouds); w: radians a pixel
    float cloud[4];      // coverage, base and top over the camera (m), density
    float cloudMore[4];  // the noise's frame under the camera (m, wrapped), its period (m), on
    float cirrus[4];     // amount, height over the camera (m), scale, the camera's height (m)
    float cirrusMore[4]; // its noise's frame under the camera (m, wrapped), its period (m), -
};

uint16_t half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | (uint32_t)e << 10 | m >> 13);
}

// Ray from radius r (cos zenith mu) to the sphere of radius R: the distance (or -1).
double toSphere(double r, double mu, double R) {
    const double b = r * mu, c = r * r - R * R, disc = b * b - c;
    if (disc < 0) return -1;
    const double s = std::sqrt(disc);
    const double t1 = -b - s, t2 = -b + s;
    return t1 > 0 ? t1 : t2 > 0 ? t2 : -1;
}

void extinction(double h, double out[3]) {
    const double rr = std::exp(-h / kHR), rm = std::exp(-h / kHM), ro = std::max(0.0, 1.0 - std::abs(h - 25000.0) / 15000.0);
    for (int k = 0; k < 3; ++k) out[k] = kBetaR[k] * rr + kBetaMe * rm + kOzone[k] * ro;
}

// Tiling gradient noise (period p cells) for the clouds' texture.
double tileNoise(double x, double y, int p, uint64_t seed) {
    const int xi = (int)std::floor(x), yi = (int)std::floor(y);
    const double fx = x - xi, fy = y - yi;
    auto grad = [&](int i, int j, double dx, double dy) {
        const uint64_t h = hashCell(((i % p) + p) % p, ((j % p) + p) % p, seed);
        const double a = (double)(h >> 11) * (1.0 / 9007199254740992.0) * 2 * kPi;
        return std::cos(a) * dx + std::sin(a) * dy;
    };
    auto fade = [](double t) { return t * t * t * (t * (t * 6 - 15) + 10); };
    const double u = fade(fx), v = fade(fy);
    const double a = grad(xi, yi, fx, fy), b = grad(xi + 1, yi, fx - 1, fy);
    const double c = grad(xi, yi + 1, fx, fy - 1), d = grad(xi + 1, yi + 1, fx - 1, fy - 1);
    return (a + (b - a) * u) + ((c + (d - c) * u) - (a + (b - a) * u)) * v;
}

// Tiling 3D gradient noise (period p cells) for the clouds' detail.
double tileNoise3(double x, double y, double z, int p, uint64_t seed) {
    const int xi = (int)std::floor(x), yi = (int)std::floor(y), zi = (int)std::floor(z);
    const double fx = x - xi, fy = y - yi, fz = z - zi;
    auto grad = [&](int i, int j, int k, double dx, double dy, double dz) {
        const int a = ((i % p) + p) % p, b = ((j % p) + p) % p, c = ((k % p) + p) % p;
        const uint64_t h = hashCell(a + 4096 * c, b, seed);
        const double u = (double)(h >> 11) * (1.0 / 9007199254740992.0) * 2 - 1, phi = (double)(h & 0x7ff) / 2048.0 * 2 * kPi;
        const double sr = std::sqrt(std::max(0.0, 1 - u * u));
        return sr * std::cos(phi) * dx + sr * std::sin(phi) * dy + u * dz;
    };
    auto fade = [](double t) { return t * t * t * (t * (t * 6 - 15) + 10); };
    const double u = fade(fx), v = fade(fy), w = fade(fz);
    double c[2][2][2];
    for (int k = 0; k < 2; ++k)
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 2; ++i) c[k][j][i] = grad(xi + i, yi + j, zi + k, fx - i, fy - j, fz - k);
    auto L = [](double a, double b, double t) { return a + (b - a) * t; };
    return L(L(L(c[0][0][0], c[0][0][1], u), L(c[0][1][0], c[0][1][1], u), v), L(L(c[1][0][0], c[1][0][1], u), L(c[1][1][0], c[1][1][1], u), v), w);
}

// Values to their rank (0..1): an even spread, so a threshold is a share of the sky.
void equalize(std::vector<float>& v) {
    std::vector<std::pair<float, uint32_t>> s(v.size());
    for (size_t i = 0; i < v.size(); ++i) s[i] = {v[i], (uint32_t)i};
    std::sort(s.begin(), s.end());
    for (size_t i = 0; i < s.size(); ++i) v[s[i].second] = (float)i / (float)(s.size() - 1);
}

}  // namespace

void Sky::transmittance(double r, double mu, double out[3]) const {
    const double h = std::clamp(r - kRg, 0.0, kRt - kRg - 1.0);
    const double th = std::sqrt(h / (kRt - kRg)) * (kTH - 1), tm = (std::clamp(mu, -1.0, 1.0) * 0.5 + 0.5) * (kTM - 1);
    const int i = std::min((int)th, kTH - 2), j = std::min((int)tm, kTM - 2);
    const double fi = th - i, fj = tm - j;
    for (int k = 0; k < 3; ++k) {
        auto T = [&](int a, int b) { return (double)trans_[((size_t)a * kTM + b) * 3 + k]; };
        out[k] = (T(i, j) * (1 - fj) + T(i, j + 1) * fj) * (1 - fi) + (T(i + 1, j) * (1 - fj) + T(i + 1, j + 1) * fj) * fi;
    }
}

void Sky::transmittanceTable() {
    trans_.assign((size_t)kTH * kTM * 3, 0.0f);
    for (int i = 0; i < kTH; ++i) {
        const double s = (double)i / (kTH - 1), r = kRg + s * s * (kRt - kRg) + 0.5;
        for (int j = 0; j < kTM; ++j) {
            const double mu = (double)j / (kTM - 1) * 2 - 1;
            float* o = &trans_[((size_t)i * kTM + j) * 3];
            if (toSphere(r, mu, kRg) > 0) continue;  // into the ground: none
            const double len = toSphere(r, mu, kRt);
            if (len <= 0) { o[0] = o[1] = o[2] = 1; continue; }
            constexpr int N = 40;
            double tau[3] = {0, 0, 0}, e[3];
            for (int n = 0; n < N; ++n) {
                const double t = (n + 0.5) / N * len;
                const double rr = std::sqrt(r * r + t * t + 2 * r * t * mu);
                extinction(rr - kRg, e);
                for (int k = 0; k < 3; ++k) tau[k] += e[k] * len / N;
            }
            for (int k = 0; k < 3; ++k) o[k] = (float)std::exp(-tau[k]);
        }
    }
}

void Sky::skyTable(std::vector<float>& out, const double sunDir[3], double camH) const {
    out.assign((size_t)kLut * kLut * 3, 0.0f);
    const double r0 = kRg + std::clamp(camH, 1.0, 30000.0);
    const double se = std::clamp(sunDir[2], -1.0, 1.0), ce = std::sqrt(std::max(0.0, 1 - se * se));
    const double s[3] = {ce, 0, se};  // the sun in the table's frame (azimuth 0)
    const double g = kMieG * std::min(1.0, 0.85 + 0.15 * p.haze), g2 = g * g;
    const double mieS = kBetaMs * p.haze;
    for (int j = 0; j < kLut; ++j) {
        const double l = (double)j / (kLut - 1) * 2 - 1, th = (l < 0 ? -1 : 1) * l * l * kPi / 2;
        for (int i = 0; i < kLut; ++i) {
            const double ph = (double)i / (kLut - 1) * kPi;
            const double d[3] = {std::cos(th) * std::cos(ph), std::cos(th) * std::sin(ph), std::sin(th)};
            const double mu = d[2];
            double len = toSphere(r0, mu, kRt);
            const double gr = toSphere(r0, mu, kRg);
            if (gr > 0) len = gr;
            if (len <= 0) continue;
            const double c = d[0] * s[0] + d[1] * s[1] + d[2] * s[2];
            const double phR = 3.0 / (16 * kPi) * (1 + c * c);
            const double phM = 3.0 / (8 * kPi) * (1 - g2) * (1 + c * c) / ((2 + g2) * std::pow(1 + g2 - 2 * g * c, 1.5));
            constexpr int N = 16;
            const double dt = len / N;
            double tau[3] = {0, 0, 0}, L[3] = {0, 0, 0}, e[3], ts[3];
            for (int n = 0; n < N; ++n) {
                const double t = (n + 0.5) * dt;
                const double P[3] = {d[0] * t, d[1] * t, r0 + d[2] * t};
                const double rr = std::sqrt(P[0] * P[0] + P[1] * P[1] + P[2] * P[2]), h = rr - kRg;
                extinction(h, e);
                const double ms = (P[0] * s[0] + P[1] * s[1] + P[2] * s[2]) / rr;
                transmittance(rr, ms, ts);
                const double rhoR = std::exp(-h / kHR), rhoM = std::exp(-h / kHM);
                for (int k = 0; k < 3; ++k) {
                    const double mid = tau[k] + 0.5 * e[k] * dt;
                    L[k] += (kBetaR[k] * rhoR * phR + mieS * rhoM * phM) * ts[k] * std::exp(-mid) * dt;
                    tau[k] += e[k] * dt;
                }
            }
            float* o = &out[((size_t)j * kLut + i) * 3];
            for (int k = 0; k < 3; ++k) o[k] = (float)(L[k] * kSunE * wb_[k]);
        }
    }
}

bool Sky::init(Gpu& gpu, SDL_GPUTextureFormat colorFormat, SDL_GPUSampleCount samples) {
    gpu_ = &gpu;
    SDL_GPUShader* v = gpu.shader("sky.vert");
    SDL_GPUShader* f = gpu.shader("sky.frag");
    if (!v || !f) {
        if (v) SDL_ReleaseGPUShader(gpu.device(), v);
        if (f) SDL_ReleaseGPUShader(gpu.device(), f);
        return false;
    }
    SDL_GPUColorTargetDescription ct{};
    ct.format = colorFormat;
    SDL_GPUGraphicsPipelineCreateInfo ci{};
    ci.vertex_shader = v;
    ci.fragment_shader = f;
    ci.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
    ci.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
    ci.multisample_state.sample_count = samples;
    ci.depth_stencil_state.enable_depth_test = true;  // (at the far plane: only where the depth is still clear)
    ci.depth_stencil_state.enable_depth_write = false;
    ci.depth_stencil_state.compare_op = SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;
    SDL_GPUColorTargetDescription cts[2] = {ct, {}};
    cts[1].format = kSceneDistFormat;  // (the opaque pass: colour and distance)
    ci.target_info.color_target_descriptions = cts;
    ci.target_info.num_color_targets = 2;
    ci.target_info.has_depth_stencil_target = true;
    ci.target_info.depth_stencil_format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT;
    pipe_ = SDL_CreateGPUGraphicsPipeline(gpu.device(), &ci);
    SDL_ReleaseGPUShader(gpu.device(), f);
    if (!pipe_) { SDL_ReleaseGPUShader(gpu.device(), v); std::fprintf(stderr, "sky pipeline: %s\n", SDL_GetError()); return false; }
    // The clouds' pass: into their own texture (no depth, no MSAA).
    if (SDL_GPUShader* cf = gpu.shader("clouds.frag")) {
        SDL_GPUColorTargetDescription cct{};
        cct.format = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;
        SDL_GPUColorTargetDescription cts[2] = {cct, {}};
        cts[1].format = SDL_GPU_TEXTUREFORMAT_R32_FLOAT;  // (the distance to the cumulus)
        SDL_GPUGraphicsPipelineCreateInfo cc{};
        cc.vertex_shader = v;
        cc.fragment_shader = cf;
        cc.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        cc.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        cc.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
        cc.target_info.color_target_descriptions = cts;
        cc.target_info.num_color_targets = 2;
        cloudPipe_ = SDL_CreateGPUGraphicsPipeline(gpu.device(), &cc);
        SDL_ReleaseGPUShader(gpu.device(), cf);
        if (!cloudPipe_) std::fprintf(stderr, "clouds pipeline: %s\n", SDL_GetError());
    }
    // The sky's cube (the water's reflections off the screen): a face a frame, no depth.
    if (SDL_GPUShader* kf = gpu.shader("clouds.frag:CUBE")) {
        SDL_GPUColorTargetDescription kct{};
        kct.format = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;
        SDL_GPUGraphicsPipelineCreateInfo kc{};
        kc.vertex_shader = v;
        kc.fragment_shader = kf;
        kc.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        kc.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        kc.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
        kc.target_info.color_target_descriptions = &kct;
        kc.target_info.num_color_targets = 1;
        cubePipe_ = SDL_CreateGPUGraphicsPipeline(gpu.device(), &kc);
        SDL_ReleaseGPUShader(gpu.device(), kf);
        if (!cubePipe_) std::fprintf(stderr, "sky cube pipeline: %s\n", SDL_GetError());
    }
    // The cumulus' shadow map (clouds.frag:SHADOW): no depth.
    if (SDL_GPUShader* sf = gpu.shader("clouds.frag:SHADOW")) {
        SDL_GPUColorTargetDescription sct{};
        sct.format = SDL_GPU_TEXTUREFORMAT_R16_FLOAT;
        SDL_GPUGraphicsPipelineCreateInfo sc{};
        sc.vertex_shader = v;
        sc.fragment_shader = sf;
        sc.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST;
        sc.rasterizer_state.cull_mode = SDL_GPU_CULLMODE_NONE;
        sc.multisample_state.sample_count = SDL_GPU_SAMPLECOUNT_1;
        sc.target_info.color_target_descriptions = &sct;
        sc.target_info.num_color_targets = 1;
        cloudShadowPipe_ = SDL_CreateGPUGraphicsPipeline(gpu.device(), &sc);
        SDL_ReleaseGPUShader(gpu.device(), sf);
        if (!cloudShadowPipe_) std::fprintf(stderr, "cloud shadow pipeline: %s\n", SDL_GetError());
    }
    cloudShadow_ = gpu.texture(kCloudShadowRes, kCloudShadowRes, SDL_GPU_TEXTUREFORMAT_R16_FLOAT,
                               SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET);
    // The clouds over the scene: blended, at their own depth (tested, not written).
    if (SDL_GPUShader* of = gpu.shader("cloudover.frag")) {
        SDL_GPUColorTargetDescription oct{};
        oct.format = colorFormat;
        oct.blend_state.enable_blend = true;
        oct.blend_state.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
        oct.blend_state.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        oct.blend_state.color_blend_op = SDL_GPU_BLENDOP_ADD;
        oct.blend_state.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        oct.blend_state.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        oct.blend_state.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        SDL_GPUColorTargetDescription octs[2] = {oct, {}};
        octs[1].format = kSceneDistFormat;
        octs[1].blend_state.enable_color_write_mask = true;  // (the distance stays the ground's or the sky's)
        octs[1].blend_state.color_write_mask = 0;
        SDL_GPUGraphicsPipelineCreateInfo oc = ci;
        oc.fragment_shader = of;
        oc.target_info.color_target_descriptions = octs;
        oc.target_info.num_color_targets = 2;
        overPipe_ = SDL_CreateGPUGraphicsPipeline(gpu.device(), &oc);
        SDL_ReleaseGPUShader(gpu.device(), of);
        if (!overPipe_) std::fprintf(stderr, "cloud overlay pipeline: %s\n", SDL_GetError());
    }
    SDL_ReleaseGPUShader(gpu.device(), v);

    SDL_GPUSamplerCreateInfo si{};
    si.min_filter = si.mag_filter = SDL_GPU_FILTER_LINEAR;
    si.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
    lutSampler_ = SDL_CreateGPUSampler(gpu.device(), &si);
    si.address_mode_u = si.address_mode_v = si.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_REPEAT;
    si.max_lod = 16;
    noiseSampler_ = SDL_CreateGPUSampler(gpu.device(), &si);
    lut_ = gpu.texture(kLut, kLut, SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, SDL_GPU_TEXTUREUSAGE_SAMPLER);
    int levels = 0;
    for (int s = kNoise; s >= 1; s >>= 1) ++levels;
    noise_ = gpu.texture(kNoise, kNoise, SDL_GPU_TEXTUREFORMAT_R8G8_UNORM, SDL_GPU_TEXTUREUSAGE_SAMPLER, 1, SDL_GPU_SAMPLECOUNT_1, levels);
    {
        SDL_GPUTextureCreateInfo ti{};
        ti.type = SDL_GPU_TEXTURETYPE_3D;
        ti.format = SDL_GPU_TEXTUREFORMAT_R8_UNORM;
        ti.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        ti.width = ti.height = ti.layer_count_or_depth = kDetail;
        ti.num_levels = 1;
        ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
        detail_ = SDL_CreateGPUTexture(gpu.device(), &ti);
    }
    if (!lutSampler_ || !noiseSampler_ || !lut_ || !noise_ || !detail_) return false;
    {  // the cube (with its mips, for rough water) and its sampler
        SDL_GPUTextureCreateInfo tc{};
        tc.type = SDL_GPU_TEXTURETYPE_CUBE;
        tc.format = SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT;
        tc.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
        tc.width = tc.height = kCube;
        tc.layer_count_or_depth = 6;
        tc.num_levels = 8;  // 128 .. 1
        tc.sample_count = SDL_GPU_SAMPLECOUNT_1;
        cube_ = SDL_CreateGPUTexture(gpu.device(), &tc);
        SDL_GPUSamplerCreateInfo cs{};
        cs.min_filter = cs.mag_filter = SDL_GPU_FILTER_LINEAR;
        cs.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_LINEAR;
        cs.address_mode_u = cs.address_mode_v = cs.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE;
        cs.max_lod = 16.0f;
        cubeSampler_ = SDL_CreateGPUSampler(gpu.device(), &cs);
        if (!cube_ || !cubeSampler_) std::fprintf(stderr, "sky: no cube (%s)\n", SDL_GetError());
    }
    // The clouds' 3D detail: billowed noise (1 - |n|, three octaves), spread evenly; uploaded now, once.
    {
        const size_t n = (size_t)kDetail * kDetail * kDetail;
        std::vector<float> v(n);
        for (int z = 0; z < kDetail; ++z)
            for (int y = 0; y < kDetail; ++y)
                for (int x = 0; x < kDetail; ++x) {
                    double sum = 0, amp = 1;
                    for (int o = 0; o < 3; ++o) {
                        const int per = 4 << o;
                        const double k = (double)per / kDetail;
                        sum += amp * (1.0 - std::abs(tileNoise3(x * k, y * k, z * k, per, 0xd3a1 + o)));
                        amp *= 0.5;
                    }
                    v[((size_t)z * kDetail + y) * kDetail + x] = (float)sum;
                }
        equalize(v);
        SDL_GPUTransferBufferCreateInfo tci{};
        tci.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
        tci.size = (uint32_t)n;
        SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(gpu.device(), &tci);
        auto* dst = (uint8_t*)SDL_MapGPUTransferBuffer(gpu.device(), tb, false);
        for (size_t i = 0; i < n; ++i) dst[i] = (uint8_t)std::lround(v[i] * 255);
        SDL_UnmapGPUTransferBuffer(gpu.device(), tb);
        SDL_GPUCommandBuffer* cb = SDL_AcquireGPUCommandBuffer(gpu.device());
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cb);
        SDL_GPUTextureTransferInfo src{tb, 0, kDetail, kDetail};
        SDL_GPUTextureRegion reg{};
        reg.texture = detail_;
        reg.w = reg.h = reg.d = kDetail;
        SDL_UploadToGPUTexture(cp, &src, &reg, false);
        SDL_EndGPUCopyPass(cp);
        SDL_SubmitGPUCommandBuffer(cb);
        SDL_ReleaseGPUTransferBuffer(gpu.device(), tb);
    }

    // The clouds' noise: r smooth (their shapes), g billowed (the cauliflower detail); each spread evenly.
    {
        const size_t n = (size_t)kNoise * kNoise;
        std::vector<float> a(n), b(n);
        for (int y = 0; y < kNoise; ++y)
            for (int x = 0; x < kNoise; ++x) {
                double sa = 0, sb = 0, amp = 1;
                for (int o = 0; o < 5; ++o) {
                    const int per = 4 << o;
                    const double fx = (double)x / kNoise * per, fy = (double)y / kNoise * per;
                    sa += amp * tileNoise(fx, fy, per, 0x5c1d + o);
                    sb += amp * (1.0 - std::abs(tileNoise(fx * 2, fy * 2, per * 2, 0xb111 + o)));
                    amp *= 0.5;
                }
                a[(size_t)y * kNoise + x] = (float)sa, b[(size_t)y * kNoise + x] = (float)sb;
            }
        equalize(a), equalize(b);
        std::vector<float> fa = a, fb = b;
        int w = kNoise;
        for (int lv = 0; lv < levels; ++lv) {
            std::vector<uint8_t> px((size_t)w * w * 2);
            for (size_t i = 0; i < (size_t)w * w; ++i)
                px[i * 2] = (uint8_t)std::lround(fa[i] * 255), px[i * 2 + 1] = (uint8_t)std::lround(fb[i] * 255);
            gpu.uploadTexture(noise_, px.data(), w, w, 2, 0, 0, 0, lv);
            if (w == 1) break;
            const int h = w / 2;
            std::vector<float> na((size_t)h * h), nb((size_t)h * h);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < h; ++x) {
                    auto at = [&](const std::vector<float>& s, int i, int j) { return s[(size_t)j * w + i]; };
                    na[(size_t)y * h + x] = 0.25f * (at(fa, 2 * x, 2 * y) + at(fa, 2 * x + 1, 2 * y) + at(fa, 2 * x, 2 * y + 1) + at(fa, 2 * x + 1, 2 * y + 1));
                    nb[(size_t)y * h + x] = 0.25f * (at(fb, 2 * x, 2 * y) + at(fb, 2 * x + 1, 2 * y) + at(fb, 2 * x, 2 * y + 1) + at(fb, 2 * x + 1, 2 * y + 1));
                }
            fa.swap(na), fb.swap(nb);
            w = h;
        }
    }

    transmittanceTable();
    lastHaze_ = p.haze;
    // The reference: the light at kRefElev (the multipliers' 1).
    {
        const double e = kRefElev * kPi / 180;
        const double sd[3] = {std::cos(e), 0, std::sin(e)};
        transmittance(kRg + 500, sd[2], refTrans_);
        // White balance: the sun's spectrum, the reference sun white (as a camera set for daylight).
        for (int k = 0; k < 3; ++k) wb_[k] = kSolar[k] / refTrans_[k] / (kSolar[1] / refTrans_[1]);
        std::vector<float> t;
        skyTable(t, sd, 500);
        for (int k = 0; k < 3; ++k) refIrr_[k] = 0;
        for (int j = kLut / 2; j < kLut; ++j) {
            const double l0 = (double)j / (kLut - 1) * 2 - 1, l1 = std::min(1.0, l0 + 2.0 / (kLut - 1));
            const double th = l0 * l0 * kPi / 2, dth = (l1 * l1 - l0 * l0) * kPi / 2;
            for (int i = 0; i < kLut; ++i)
                for (int k = 0; k < 3; ++k) refIrr_[k] += t[((size_t)j * kLut + i) * 3 + k] * std::sin(th) * std::cos(th) * dth * (kPi / kLut) * 2;
        }
    }
    ready_ = true;
    update(0, 500, 0);
    return true;
}

void Sky::shutdown() {
    if (!gpu_) return;
    SDL_GPUDevice* d = gpu_->device();
    if (pipe_) SDL_ReleaseGPUGraphicsPipeline(d, pipe_), pipe_ = nullptr;
    if (cloudPipe_) SDL_ReleaseGPUGraphicsPipeline(d, cloudPipe_), cloudPipe_ = nullptr;
    if (overPipe_) SDL_ReleaseGPUGraphicsPipeline(d, overPipe_), overPipe_ = nullptr;
    if (cubePipe_) SDL_ReleaseGPUGraphicsPipeline(d, cubePipe_), cubePipe_ = nullptr;
    if (cloudShadowPipe_) SDL_ReleaseGPUGraphicsPipeline(d, cloudShadowPipe_), cloudShadowPipe_ = nullptr;
    if (cloudShadow_) SDL_ReleaseGPUTexture(d, cloudShadow_), cloudShadow_ = nullptr;
    if (cubeSampler_) SDL_ReleaseGPUSampler(d, cubeSampler_), cubeSampler_ = nullptr;
    for (SDL_GPUTexture* t : {lut_, noise_, detail_, cloudTex_, cloudDist_, cube_})
        if (t) SDL_ReleaseGPUTexture(d, t);
    lut_ = noise_ = detail_ = cloudTex_ = cloudDist_ = cube_ = nullptr;
    for (SDL_GPUSampler* s : {lutSampler_, noiseSampler_})
        if (s) SDL_ReleaseGPUSampler(d, s);
    lutSampler_ = noiseSampler_ = nullptr;
    gpu_ = nullptr;
    ready_ = false;
}

void Sky::cloudShadowParams(float out[4], double camX, double camY, double camZ) const {
    out[0] = (float)(p.cloudBase - camZ);
    out[1] = cloudShadowOn_ ? std::clamp(p.cloudShadows, 0.0f, 1.0f) * (float)std::clamp((sun_[2] - 0.03) / 0.04, 0.0, 1.0) : 0.0f;  // (gone as the sun sets: out past the map)
    out[2] = (float)((camX - cloudAnchor_[0]) / kCloudShadowSize), out[3] = (float)((camY - cloudAnchor_[1]) / kCloudShadowSize);
}

void Sky::sunDisc(float rgb[3]) const {
    for (int k = 0; k < 3; ++k) rgb[k] = (float)(sunRad_[k] * 60.0 * kExposure * p.exposure);
}

void Sky::update(double dt, double camZ, double windDirRad) {
    if (!ready_) return;
    gCurveK = std::max(0.0f, p.curvature) / (2.0 * 6360000.0);
    if (p.timeSpeed != 0) p.hour = (float)std::fmod(p.hour + p.timeSpeed * dt / 60.0 + 24.0, 24.0);
    wind_[0] += std::cos(windDirRad) * p.cloudWind * dt, wind_[1] += std::sin(windDirRad) * p.cloudWind * dt;
    cirrusWind_[0] += std::cos(windDirRad) * p.cloudWind * 3 * dt, cirrusWind_[1] += std::sin(windDirRad) * p.cloudWind * 3 * dt;  // (faster up there)
    // The sun (x east, y north, z up).
    const double lat = p.latitude * kPi / 180, decl = 23.44 * kPi / 180 * std::sin(2 * kPi * (284 + p.day) / 365.0);
    const double H = (p.hour - 12.0) * 15.0 * kPi / 180;
    double sd[3] = {-std::cos(decl) * std::sin(H), std::sin(decl) * std::cos(lat) - std::cos(decl) * std::sin(lat) * std::cos(H),
                    std::sin(decl) * std::sin(lat) + std::cos(decl) * std::cos(lat) * std::cos(H)};
    const double sl = std::sqrt(sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2]);
    for (double& c : sd) c /= sl;
    for (int k = 0; k < 3; ++k) sun_[k] = (float)sd[k];
    {  // the moon: across the sky from the sun, 40 degrees up (the light's way once the sun's under: its own light ~0 by then)
        const double h = std::hypot(sd[0], sd[1]), ax = h > 1e-6 ? -sd[0] / h : 0.0, ay = h > 1e-6 ? -sd[1] / h : 1.0;
        const double c = std::cos(40 * kPi / 180), s = std::sin(40 * kPi / 180);
        const bool moon = sd[2] < -0.01;
        lightDir_[0] = moon ? (float)(ax * c) : sun_[0], lightDir_[1] = moon ? (float)(ay * c) : sun_[1], lightDir_[2] = moon ? (float)s : sun_[2];
    }
    if (p.haze != lastHaze_) transmittanceTable(), lastHaze_ = p.haze, lastH_ = -1e9;
    const double moved = sd[0] * lastSun_[0] + sd[1] * lastSun_[1] + sd[2] * lastSun_[2];
    const double camH = std::max(0.0, camZ);
    if (moved < std::cos(0.08 * kPi / 180) || std::abs(camH - lastH_) > 200) {
        skyTable(table_, sd, camH);
        std::vector<uint16_t> px((size_t)kLut * kLut * 4);
        for (size_t i = 0; i < (size_t)kLut * kLut; ++i) {
            for (int k = 0; k < 3; ++k) px[i * 4 + k] = half(table_[i * 3 + k]);
            px[i * 4 + 3] = half(1.0f);
        }
        gpu_->uploadTexture(lut_, px.data(), kLut, kLut, 8);
        std::memcpy(lastSun_, sd, sizeof(sd));
        lastH_ = camH;
        // The sky's light on the ground (cosine-weighted over the upper half).
        double irr[3] = {0, 0, 0}, mean[3] = {0, 0, 0}, w = 0;
        for (int j = kLut / 2; j < kLut; ++j) {
            const double l0 = (double)j / (kLut - 1) * 2 - 1, l1 = std::min(1.0, l0 + 2.0 / (kLut - 1));
            const double th = l0 * l0 * kPi / 2, dth = (l1 * l1 - l0 * l0) * kPi / 2;
            for (int i = 0; i < kLut; ++i)
                for (int k = 0; k < 3; ++k) {
                    const double L = table_[((size_t)j * kLut + i) * 3 + k];
                    irr[k] += L * std::sin(th) * std::cos(th) * dth * (kPi / kLut) * 2;
                    mean[k] += L * std::cos(th) * dth;
                }
            w += std::cos(th) * dth * kLut;
        }
        double ts[3];
        transmittance(kRg + camH, sd[2], ts);
        const double up = std::clamp((sd[2] + 0.01) / 0.03, 0.0, 1.0);  // (the disc sinking under the horizon)
        for (int k = 0; k < 3; ++k) {
            sunRad_[k] = kSunE * ts[k] * up * wb_[k];
            ambRad_[k] = mean[k] / std::max(1e-9, w);
            light_.sunCol[k] = (float)std::pow(std::max(0.0, ts[k] * up / refTrans_[k]), 1 / 2.2);
            light_.ambCol[k] = (float)std::max(std::pow(std::max(0.0, irr[k] / refIrr_[k]), 1 / 2.2), k == 2 ? 0.11 : 0.07);
        }
        // Moonlight, as the sun goes (display values, as the sun's): a little from the moon's way, a little all round, cool.
        const double night = std::clamp((-0.01 - sd[2]) / 0.12, 0.0, 1.0);
        const double moonSun[3] = {0.105, 0.13, 0.19}, moonAmb[3] = {0.085, 0.105, 0.16};
        for (int k = 0; k < 3; ++k) {
            if (sd[2] < -0.01) light_.sunCol[k] = (float)(moonSun[k] * night);
            light_.ambCol[k] = std::max(light_.ambCol[k], (float)(moonAmb[k] * night));
        }
    }
    // Fog colours: the sky 2 degrees up, away from the sun, toward it and
    // across, in linear light as the sky is drawn (out), and as display
    // values (disp: how tightly the colour toward the sun gathers is fitted
    // on those, as it always was).
    auto at = [&](double az, double el, double out[3], double disp[3]) {
        const double l = std::sqrt(el / (kPi / 2)), v = (0.5 + 0.5 * l) * (kLut - 1), u = az / kPi * (kLut - 1);
        const int i = std::min((int)u, kLut - 2), j = std::min((int)v, kLut - 2);
        const double fi = u - i, fj = v - j;
        for (int k = 0; k < 3; ++k) {
            auto T = [&](int a, int b) { return (double)table_[((size_t)b * kLut + a) * 3 + k]; };
            const double L = (T(i, j) * (1 - fi) + T(i + 1, j) * fi) * (1 - fj) + (T(i, j + 1) * (1 - fi) + T(i + 1, j + 1) * fi) * fj;
            out[k] = L * kExposure * p.exposure;
            disp[k] = std::pow(1.0 - std::exp(-out[k]), 1 / 2.2);
        }
    };
    double away[3], toward[3], side[3], dAway[3], dToward[3], dSide[3];
    const double el = 2.0 * kPi / 180;
    at(kPi, el, away, dAway), at(0, el, toward, dToward), at(kPi / 2, el, side, dSide);
    double ya = 0, yt = 0, ys = 0;
    for (int k = 0; k < 3; ++k) {
        fogAway_[k] = (float)std::max(away[k], k == 2 ? 0.0014 : 0.0005);  // (display 0.05, 0.03)
        light_.fogSun[k] = (float)std::max(toward[k], k == 2 ? 0.0014 : 0.0005);
        ya += dAway[k], yt += dToward[k], ys += dSide[k];
    }
    const double t = (ys - ya) / std::max(1e-4, yt - ya);
    light_.fogSun[3] = (float)(yt - ya > 0.01 && t > 1e-3 && t < 0.99 ? std::clamp(std::log(t) / std::log(0.5), 1.0, 48.0) : 8.0);
}

void Sky::fill(void* out, const double f[3], const double r[3], const double u[3], double camX, double camY, double camZ, double viewPixelsH) const {
    SkyU& su = *(SkyU*)out;
    su = SkyU{};
    for (int k = 0; k < 3; ++k) {
        su.sun[k] = sun_[k], su.f[k] = (float)f[k], su.r[k] = (float)r[k], su.u[k] = (float)u[k];
        su.fog[k] = fogAway_[k], su.fogSun[k] = light_.fogSun[k];
        su.sunRad[k] = (float)sunRad_[k], su.ambRad[k] = (float)ambRad_[k];
    }
    su.fog[3] = (float)(kExposure * p.exposure), su.fogSun[3] = light_.fogSun[3];
    su.sunRad[3] = (float)std::clamp((-0.04 - sun_[2]) / 0.12, 0.0, 1.0);  // night
    su.ambRad[3] = (float)(2.0 * std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) / std::max(1.0, viewPixelsH));
    const double period = 16000.0 * std::max(0.1f, p.cloudSize);
    su.cloud[0] = std::clamp(p.coverage, 0.0f, 1.0f), su.cloud[1] = (float)(p.cloudBase - camZ);
    su.cloud[2] = (float)(std::max(p.cloudTop, p.cloudBase + 50) - camZ);
    su.cloud[3] = p.cloudDensity;
    su.cloudMore[0] = (float)std::fmod(camX + wind_[0], period), su.cloudMore[1] = (float)std::fmod(camY + wind_[1], period);
    if (su.cloudMore[0] < 0) su.cloudMore[0] += (float)period;
    if (su.cloudMore[1] < 0) su.cloudMore[1] += (float)period;
    su.cloudMore[2] = (float)period;
    su.cloudMore[3] = p.clouds && p.coverage > 0 && cloudPipe_ ? 1.0f : 0.0f;
    const double cp = 28000.0 * std::max(0.1f, p.cirrusSize);
    su.cirrus[0] = p.cirrusOn ? std::clamp(p.cirrus, 0.0f, 1.0f) : 0.0f, su.cirrus[1] = (float)(p.cirrusHeight - camZ);
    su.cirrus[2] = p.cirrusSize, su.cirrus[3] = (float)camZ;
    double cx = std::fmod(camX + cirrusWind_[0], cp), cy = std::fmod(camY + cirrusWind_[1], cp);
    su.cirrusMore[0] = (float)(cx < 0 ? cx + cp : cx), su.cirrusMore[1] = (float)(cy < 0 ? cy + cp : cy), su.cirrusMore[2] = (float)cp;
    su.cirrusMore[3] = (float)gCurveK;
}

void Sky::prepare(SDL_GPUCommandBuffer*& cmd, const double f[3], const double r[3], const double u[3], double camX, double camY, double camZ,
                  double viewPixelsW, double viewPixelsH) {
    cloudsReady_ = false;
    // A face of the cube a frame (the camera's place; mips made after the last face).
    if (ready_ && cubePipe_ && cube_) {
        // The faces' frames (cube coordinates: +x, -x, +y, -y, +z, -z; right, up as the cube's layout has them).
        static const double F[6][3][3] = {{{1, 0, 0}, {0, 0, -1}, {0, 1, 0}},  {{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
                                          {{0, 1, 0}, {1, 0, 0}, {0, 0, -1}},  {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}},
                                          {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}},   {{0, 0, -1}, {-1, 0, 0}, {0, 1, 0}}};
        const int k = cubeFace_;
        cubeFace_ = (cubeFace_ + 1) % 6;
        SkyU su;
        fill(&su, F[k][0], F[k][1], F[k][2], camX, camY, camZ, kCube);
        SDL_GPUColorTargetInfo ct{};
        ct.texture = cube_;
        ct.layer_or_depth_plane = (Uint32)k;
        ct.load_op = SDL_GPU_LOADOP_DONT_CARE;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        SDL_BindGPUGraphicsPipeline(rp, cubePipe_);
        SDL_GPUTextureSamplerBinding tb[3] = {{noise_, noiseSampler_}, {detail_, noiseSampler_}, {lut_, lutSampler_}};
        SDL_BindGPUFragmentSamplers(rp, 0, tb, 3);
        SDL_PushGPUFragmentUniformData(cmd, 0, &su, sizeof(su));
        SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
        SDL_EndGPURenderPass(rp);
        if (k == 5) SDL_GenerateMipmapsForGPUTexture(cmd, cube_), cubeReady_ = true;
        if (profMark) profMark(cmd, "sky: cube face (1 of 6)");
    }
    // The cumulus' shadow, for the ground and the light shafts (while the sun is up).
    cloudShadowOn_ = false;
    if (ready_ && cloudShadowPipe_ && cloudShadow_ && cloudPipe_ && p.clouds && p.coverage > 0 && p.cloudShadows > 0 && sun_[2] > 0.03f) {
        // Round a point on a 4 km grid (the map stays put); an eighth of it a frame, all of it when that's new.
        constexpr double kGrid = 4000.0;
        const double ax = std::round(camX / kGrid) * kGrid, ay = std::round(camY / kGrid) * kGrid;
        const bool all = !cloudShadowValid_ || ax != cloudAnchor_[0] || ay != cloudAnchor_[1] || !(p == cloudShadowP_);
        cloudAnchor_[0] = ax, cloudAnchor_[1] = ay, cloudShadowP_ = p, cloudShadowValid_ = true;
        SkyU su;
        fill(&su, f, r, u, ax, ay, camZ, viewPixelsH);  // (the noise's frame under the map's middle)
        SDL_GPUColorTargetInfo ct{};
        ct.texture = cloudShadow_;
        ct.load_op = all ? SDL_GPU_LOADOP_DONT_CARE : SDL_GPU_LOADOP_LOAD;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
        if (!all) {
            constexpr int kBands = 8;
            const SDL_Rect band{0, cloudBand_ * (kCloudShadowRes / kBands), kCloudShadowRes, kCloudShadowRes / kBands};
            SDL_SetGPUScissor(rp, &band);
            cloudBand_ = (cloudBand_ + 1) % kBands;
        }
        SDL_BindGPUGraphicsPipeline(rp, cloudShadowPipe_);
        SDL_GPUTextureSamplerBinding tb[2] = {{noise_, noiseSampler_}, {detail_, noiseSampler_}};
        SDL_BindGPUFragmentSamplers(rp, 0, tb, 2);
        SDL_PushGPUFragmentUniformData(cmd, 0, &su, sizeof(su));
        SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
        SDL_EndGPURenderPass(rp);
        cloudShadowOn_ = true;
        if (profMark) profMark(cmd, "clouds: shadow map");
    }
    if (!ready_ || !cloudPipe_ || !overPipe_ || !((p.clouds && p.coverage > 0) || (p.cirrusOn && p.cirrus > 0))) return;
    // Half the view's resolution (made again when the view's size changes).
    const uint32_t w = std::max(1u, (uint32_t)(viewPixelsW / 2)), h = std::max(1u, (uint32_t)(viewPixelsH / 2));
    if (!cloudTex_ || !cloudDist_ || w != cloudW_ || h != cloudH_) {
        if (cloudTex_) SDL_ReleaseGPUTexture(gpu_->device(), cloudTex_);
        if (cloudDist_) SDL_ReleaseGPUTexture(gpu_->device(), cloudDist_);
        cloudTex_ = gpu_->texture(w, h, SDL_GPU_TEXTUREFORMAT_R16G16B16A16_FLOAT, SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET);
        cloudDist_ = gpu_->texture(w, h, SDL_GPU_TEXTUREFORMAT_R32_FLOAT, SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COLOR_TARGET);
        cloudW_ = w, cloudH_ = h;
        if (!cloudTex_ || !cloudDist_) return;
    }
    SkyU su;
    fill(&su, f, r, u, camX, camY, camZ, viewPixelsH / 2);
    for (int k = 0; k < 3; ++k) su.f[k] -= jitter[0] * su.r[k] + jitter[1] * su.u[k];  // (the rays as the jittered scene has them)
    SDL_GPUColorTargetInfo ct[2] = {};
    ct[0].texture = cloudTex_, ct[1].texture = cloudDist_;
    for (auto& c : ct) c.load_op = SDL_GPU_LOADOP_DONT_CARE, c.store_op = SDL_GPU_STOREOP_STORE;
    SDL_GPURenderPass* rp = SDL_BeginGPURenderPass(cmd, ct, 2, nullptr);
    SDL_BindGPUGraphicsPipeline(rp, cloudPipe_);
    SDL_GPUTextureSamplerBinding tb[2] = {{noise_, noiseSampler_}, {detail_, noiseSampler_}};
    SDL_BindGPUFragmentSamplers(rp, 0, tb, 2);
    SDL_PushGPUFragmentUniformData(cmd, 0, &su, sizeof(su));
    SDL_DrawGPUPrimitives(rp, 3, 1, 0, 0);
    SDL_EndGPURenderPass(rp);
    if (profMark) profMark(cmd, "clouds: half resolution");
    cloudsReady_ = true;
}

void Sky::draw(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const double f[3], const double r[3], const double u[3], double camX,
               double camY, double camZ, double viewPixelsH) {
    if (!ready_) return;
    SkyU su;
    fill(&su, f, r, u, camX, camY, camZ, viewPixelsH);
    SDL_BindGPUGraphicsPipeline(pass, pipe_);
    SDL_GPUTextureSamplerBinding tb{lut_, lutSampler_};
    SDL_BindGPUFragmentSamplers(pass, 0, &tb, 1);
    SDL_PushGPUFragmentUniformData(cmd, 0, &su, sizeof(su));
    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}

void Sky::drawClouds(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const double f[3], const double r[3], const double u[3], double camX,
                     double camY, double camZ, double viewPixelsH, double nearPlane) {
    if (!ready_ || !cloudsReady_ || !overPipe_) return;
    SkyU su;
    fill(&su, f, r, u, camX, camY, camZ, viewPixelsH);
    su.sun[3] = (float)nearPlane;  // (for the depth)
    SDL_BindGPUGraphicsPipeline(pass, overPipe_);
    SDL_GPUTextureSamplerBinding tb[2] = {{cloudTex_, lutSampler_}, {cloudDist_, lutSampler_}};
    SDL_BindGPUFragmentSamplers(pass, 0, tb, 2);
    SDL_PushGPUFragmentUniformData(cmd, 0, &su, sizeof(su));
    SDL_DrawGPUPrimitives(pass, 3, 1, 0, 0);
}

void Sky::ui() {
    if (!ImGui::CollapsingHeader("Sky")) return;
    ImGui::PushID("sky");
    ImGui::SliderFloat("time of day (h)", &p.hour, 0.0f, 24.0f, "%.2f");
    ImGui::SliderFloat("time speed (h a minute)", &p.timeSpeed, -2.0f, 2.0f, "%.2f");
    ImGui::SliderFloat("day of the year", &p.day, 1.0f, 365.0f, "%.0f");
    ImGui::SliderFloat("latitude", &p.latitude, -70.0f, 70.0f, "%.0f");
    ImGui::SliderFloat("exposure", &p.exposure, 0.2f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("haze", &p.haze, 0.0f, 8.0f, "%.2f");
    ImGui::Text("sun %.1f degrees up", std::asin(std::clamp(sun_[2], -1.0f, 1.0f)) * 180.0 / kPi);
    ImGui::SeparatorText("clouds");
    ImGui::Checkbox("clouds", &p.clouds);
    ImGui::SliderFloat("coverage", &p.coverage, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("base (m)", &p.cloudBase, 500.0f, 8000.0f, "%.0f");
    ImGui::SliderFloat("top (m)", &p.cloudTop, 600.0f, 12000.0f, "%.0f");
    ImGui::SliderFloat("size", &p.cloudSize, 0.2f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("density", &p.cloudDensity, 0.1f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("wind (m/s)", &p.cloudWind, 0.0f, 60.0f, "%.0f");
    ImGui::SliderFloat("cloud shadows", &p.cloudShadows, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("earth's curvature", &p.curvature, 0.0f, 20.0f, "%.1f x", ImGuiSliderFlags_Logarithmic);
    ImGui::SeparatorText("high clouds (cirrus)");
    ImGui::Checkbox("cirrus", &p.cirrusOn);
    ImGui::SliderFloat("amount", &p.cirrus, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("height (m)", &p.cirrusHeight, 5000.0f, 14000.0f, "%.0f");
    ImGui::SliderFloat("cirrus size", &p.cirrusSize, 0.2f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    if (ImGui::Button("defaults")) p = SkyParams{};
    ImGui::PopID();
}

bool Sky::set(const std::string& spec) {
    struct F { const char* n; float* f; bool* b; };
    const F fs[] = {{"hour", &p.hour, nullptr}, {"day", &p.day, nullptr}, {"latitude", &p.latitude, nullptr}, {"timeSpeed", &p.timeSpeed, nullptr},
                    {"exposure", &p.exposure, nullptr}, {"haze", &p.haze, nullptr}, {"clouds", nullptr, &p.clouds},
                    {"coverage", &p.coverage, nullptr}, {"cloudBase", &p.cloudBase, nullptr}, {"cloudTop", &p.cloudTop, nullptr},
                    {"cloudSize", &p.cloudSize, nullptr}, {"cloudDensity", &p.cloudDensity, nullptr}, {"cloudWind", &p.cloudWind, nullptr}, {"cloudShadows", &p.cloudShadows, nullptr},
                    {"cirrusOn", nullptr, &p.cirrusOn}, {"cirrus", &p.cirrus, nullptr}, {"cirrusHeight", &p.cirrusHeight, nullptr},
                    {"cirrusSize", &p.cirrusSize, nullptr}, {"curvature", &p.curvature, nullptr}};
    std::stringstream ss(spec);
    std::string kv;
    bool ok = true;
    while (std::getline(ss, kv, ',')) {
        const size_t e = kv.find('=');
        if (e == std::string::npos) { ok = false; continue; }
        const std::string k = kv.substr(0, e);
        const double v = std::atof(kv.c_str() + e + 1);
        bool found = false;
        for (const F& f : fs)
            if (k == f.n) {
                if (f.f) *f.f = (float)v;
                else *f.b = v != 0;
                found = true;
            }
        if (!found) std::fprintf(stderr, "--sky: no setting '%s'\n", k.c_str()), ok = false;
    }
    return ok;
}

}  // namespace rg
