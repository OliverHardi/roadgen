#pragma once
// Images from disk (JPG and PNG through stb_image, 8 or 16 bit; EXR through
// tinyexr) and their upload as mipmapped layers of a texture array.
#include <string>
#include <vector>

#include "gpu.hpp"

namespace rg {

// Pixels as floats (0..1 for 8 / 16 bit files; as stored for EXR), `channels`
// per pixel, row 0 at the top.
struct Image {
    int w = 0, h = 0, channels = 0;
    std::vector<float> px;
};
bool loadImage(const std::string& path, Image& out);

// Mip levels for a side of n texels (down to 1).
uint32_t mipLevels(uint32_t n);
// Uploads `img` (resampled to the texture's size w x h if it differs) with
// every mip level into `layer` of an RGBA8 texture array. A colour map
// averages down; a normal map (tangent space, 0..1 encoded) is renormalised
// at each level.
enum class MapKind { Color, Normal };
void uploadMipmapped(Gpu& gpu, SDL_GPUTexture* tex, uint32_t w, uint32_t h, uint32_t layer, const Image& img, MapKind kind);

}  // namespace rg
