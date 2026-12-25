#include "interior.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace rg {

// The cabin's files (tools/cabin.py makes them): <car>.txt (materials, the
// eye, the steering wheel, the anchors) and <car>.mesh (its parts: vertices
// with smooth normals and baked ambient occlusion, triangles each one
// material), in assets/cars/interiors/.
bool buildInterior(const std::string& car, CarModel& m, CarInterior& out) {
    out = CarInterior{};
    const std::string base = std::string(RG_ASSET_DIR) + "/cars/interiors/" + car;
    std::ifstream txt(base + ".txt");
    if (!txt) return false;
    struct Mat { float rgb[3], rough, metal; };
    std::vector<Mat> mats;
    std::string line;
    while (std::getline(txt, line)) {
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        if (key == "mat") {
            size_t i;
            Mat t{};
            ss >> i >> t.rgb[0] >> t.rgb[1] >> t.rgb[2] >> t.rough >> t.metal;
            if (mats.size() <= i) mats.resize(i + 1);
            mats[i] = t;
        } else if (key == "eye") {
            ss >> out.eye[0] >> out.eye[1] >> out.eye[2];
        } else if (key == "wheel") {
            ss >> out.wheelC[0] >> out.wheelC[1] >> out.wheelC[2] >> out.wheelAxis[0] >> out.wheelAxis[1] >> out.wheelAxis[2];
        } else if (key == "ratio") {
            ss >> out.steerRatio;
        } else if (key == "anchor") {
            CarAnchor a;
            ss >> a.name;
            for (float* f : {a.c, a.right, a.up}) ss >> f[0] >> f[1] >> f[2];
            out.anchors.push_back(a);
        }
    }
    FILE* fm = std::fopen((base + ".mesh").c_str(), "rb");
    if (!fm) return std::fprintf(stderr, "cabin %s: no %s.mesh\n", car.c_str(), base.c_str()), false;
    char magic[4];
    uint32_t hdr[2];
    bool ok = std::fread(magic, 1, 4, fm) == 4 && std::memcmp(magic, "RGCI", 4) == 0 && std::fread(hdr, 4, 2, fm) == 2 && hdr[0] == 2;
    std::vector<CarVertex> add;
    // (+ 32768 on the part: the cabin's, carmodel.vert: lit softly by road.frag, through the windows)
    auto pack = [&](uint32_t part, const Mat& mt) {
        return (float)(32768 + part + 32 * std::lround(std::clamp(mt.rough, 0.0f, 1.0f) * 31) + 1024 * std::lround(std::clamp(mt.metal, 0.0f, 1.0f) * 31));
    };
    const Mat grey{{128, 128, 128}, 0.7f, 0};
    auto matOf = [&](float f) { const size_t i = (size_t)std::max(0.0f, f + 0.5f); return i < mats.size() ? mats[i] : grey; };
    for (uint32_t p = 0; ok && p < hdr[1]; ++p) {
        uint32_t ph[3];
        ok = std::fread(ph, 4, 3, fm) == 3;
        if (!ok) break;
        std::vector<float> v((size_t)ph[1] * 8);  // pos, normal, occlusion, material
        std::vector<uint32_t> t((size_t)ph[2] * 3);
        ok = std::fread(v.data(), 4, v.size(), fm) == v.size() && std::fread(t.data(), 4, t.size(), fm) == t.size();
        for (size_t k = 0; ok && k < ph[2]; ++k) {
            for (int c = 0; c < 3; ++c) ok = ok && t[k * 3 + c] < ph[1];
            if (!ok) break;
            // (each corner its own material's colour, times its occlusion; the
            // triangle's roughness and metalness its first corner's)
            const float pk = pack(ph[0], matOf(v[(size_t)t[k * 3] * 8 + 7]));
            for (int c = 0; c < 3; ++c) {
                const float* q = &v[(size_t)t[k * 3 + c] * 8];
                const Mat mt = matOf(q[7]);
                uint32_t rgba = 0xff000000u;
                for (int ch = 0; ch < 3; ++ch) rgba |= (uint32_t)std::lround(std::clamp(mt.rgb[ch] * q[6], 0.0f, 255.0f)) << (8 * ch);
                add.push_back({q[0], q[1], q[2], rgba, pk, q[3], q[4], q[5]});
            }
        }
    }
    std::fclose(fm);
    if (!ok || add.empty()) return std::fprintf(stderr, "cabin %s: can't read %s.mesh\n", car.c_str(), base.c_str()), false;
    m.verts.insert(m.verts.end(), add.begin(), add.end());
    out.ok = true;
    std::printf("cabin %s: %zu triangles, %zu anchors\n", car.c_str(), add.size() / 3, out.anchors.size());
    return true;
}

}  // namespace rg
