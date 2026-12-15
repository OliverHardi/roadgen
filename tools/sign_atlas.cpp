// Packs the road signs used in the 3D view into one texture:
// assets/signs/atlas.png (256 x 256 px cells, 8 a row) and
// assets/signs/atlas.txt (per sign: its name and the box its pixels fill in
// the atlas, x y w h).
//
// From the MUTCD sign images in assets/signs (2048 x 2048, transparent
// round the sign), each scaled down 8x (alpha weighted, so no dark fringe).
// Speed limits (R2-1) are made: the white sign is cut from the work zone
// assembly, its "50" painted out, and the speed's digits put in from the
// advisory speed plaque with that number (the same lettering).
//
//   cmake --build build --target sign_atlas && ./build/sign_atlas
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace {

const std::string kDir = RG_ASSET_DIR "/signs/";
constexpr int kCell = 256, kCols = 8, kSrc = 2048;

struct Img {
    int w = 0, h = 0;
    std::vector<float> px;  // RGBA, 0..1, straight alpha
    float* at(int x, int y) { return &px[((size_t)y * w + x) * 4]; }
    const float* at(int x, int y) const { return &px[((size_t)y * w + x) * 4]; }
};

Img load(const std::string& rel) {
    Img m;
    int n;
    unsigned char* d = stbi_load((kDir + rel).c_str(), &m.w, &m.h, &n, 4);
    if (!d) {
        std::fprintf(stderr, "sign_atlas: can't read %s\n", rel.c_str());
        std::exit(1);
    }
    m.px.resize((size_t)m.w * m.h * 4);
    for (size_t i = 0; i < m.px.size(); ++i) m.px[i] = d[i] / 255.0f;
    stbi_image_free(d);
    return m;
}

float lum(const float* p) { return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]; }

struct Box {
    int x0, y0, x1, y1;  // inclusive
};

// Runs of rows in [y0, y1] where at least `least` pixels in [x0, x1] pass `f`.
template <class F>
std::vector<std::pair<int, int>> rowRuns(const Img& m, int x0, int x1, int y0, int y1, F f, int least = 1) {
    std::vector<std::pair<int, int>> r;
    int start = -1;
    for (int y = y0; y <= y1 + 1; ++y) {
        int n = 0;
        if (y <= y1)
            for (int x = x0; x <= x1; ++x) n += f(m.at(x, y));
        const bool any = n >= least;
        if (any && start < 0) start = y;
        if (!any && start >= 0) r.push_back({start, y - 1}), start = -1;
    }
    return r;
}
template <class F>
Box bbox(const Img& m, Box in, F f) {
    Box b{in.x1, in.y1, in.x0, in.y0};
    for (int y = in.y0; y <= in.y1; ++y)
        for (int x = in.x0; x <= in.x1; ++x)
            if (f(m.at(x, y))) b.x0 = std::min(b.x0, x), b.x1 = std::max(b.x1, x), b.y0 = std::min(b.y0, y), b.y1 = std::max(b.y1, y);
    return b;
}
Img crop(const Img& m, Box b) {
    Img o;
    o.w = b.x1 - b.x0 + 1, o.h = b.y1 - b.y0 + 1;
    o.px.resize((size_t)o.w * o.h * 4);
    for (int y = 0; y < o.h; ++y)
        for (int x = 0; x < o.w; ++x) std::copy_n(m.at(b.x0 + x, b.y0 + y), 4, o.at(x, y));
    return o;
}
// Bilinear sample of channel c (clamped).
float sample(const Img& m, double x, double y, int c) {
    x = std::clamp(x - 0.5, 0.0, m.w - 1.0), y = std::clamp(y - 0.5, 0.0, m.h - 1.0);
    const int ix = std::min((int)x, m.w - 2), iy = std::min((int)y, m.h - 2);
    const double fx = x - ix, fy = y - iy;
    return (float)((m.at(ix, iy)[c] * (1 - fx) + m.at(ix + 1, iy)[c] * fx) * (1 - fy) + (m.at(ix, iy + 1)[c] * (1 - fx) + m.at(ix + 1, iy + 1)[c] * fx) * fy);
}

// The tallest run (a sign's number: taller than its words and border lines).
std::pair<int, int> tallest(const std::vector<std::pair<int, int>>& r) {
    return *std::max_element(r.begin(), r.end(), [](auto& a, auto& b) { return a.second - a.first < b.second - b.first; });
}

const auto kOpaque = [](const float* p) { return p[3] > 0.5f; };
const auto kDark = [](const float* p) { return p[3] > 0.5f && lum(p) < 0.35f; };

// Some images leave a sign's white parts transparent (the field of R2-1):
// in each row, between the outline's first and last opaque pixels, over
// white. (Every sign used is convex.)
Img whiteField(Img m) {
    for (int y = 0; y < m.h; ++y) {
        int x0 = -1, x1 = -1;
        for (int x = 0; x < m.w; ++x)
            if (m.at(x, y)[3] > 0.5f) x1 = x, x0 = x0 < 0 ? x : x0;
        for (int x = x0 + 1; x < x1; ++x) {
            float* p = m.at(x, y);
            for (int c = 0; c < 3; ++c) p[c] = p[c] * p[3] + (1 - p[3]);
            p[3] = 1;
        }
    }
    return m;
}

// R2-1 SPEED LIMIT `mph`.
Img speedLimit(int mph) {
    const Img a = load("Speed/Sign_Assembly_-_R2-1_with_G20-5aP.png");
    // The lower of the two signs (they touch): below the last orange row.
    const auto orange = rowRuns(a, 0, a.w - 1, 0, a.h - 1, [](const float* p) { return p[3] > 0.5f && p[0] > 0.8f && p[1] > 0.35f && p[1] < 0.75f && p[2] < 0.35f; });
    const int below = orange.back().second + a.h / 100;
    Img s = whiteField(crop(a, bbox(a, {0, below, a.w - 1, a.h - 1}, kOpaque)));
    // Its lines of lettering inside the border: SPEED, LIMIT, the number.
    const int ix0 = (int)(s.w * 0.1), ix1 = (int)(s.w * 0.9);
    const auto lines = rowRuns(s, ix0, ix1, (int)(s.h * 0.06), (int)(s.h * 0.94), kDark, 12);
    const auto [ny0, ny1] = tallest(lines);
    const Box num = bbox(s, {ix0, ny0, ix1, ny1}, kDark);
    const int pad = s.w / 50;
    for (int y = num.y0 - pad; y <= num.y1 + pad; ++y)
        for (int x = num.x0 - pad; x <= num.x1 + pad; ++x) std::fill_n(s.at(x, y), 3, 1.0f);
    // The digits from the advisory plaque with that speed (dark on yellow).
    const Img p = load("Speed/Advisory_Curve_Speed_English_" + std::to_string(mph) + ".png");
    const Box pb = bbox(p, {0, 0, p.w - 1, p.h - 1}, kOpaque);
    const int px0 = pb.x0 + (pb.x1 - pb.x0) / 10, px1 = pb.x1 - (pb.x1 - pb.x0) / 10;
    const auto plines = rowRuns(p, px0, px1, pb.y0 + (pb.y1 - pb.y0) / 12, pb.y1 - (pb.y1 - pb.y0) / 12, kDark, 12);
    const Box db = bbox(p, {px0, tallest(plines).first, px1, tallest(plines).second}, kDark);
    const double k = (double)(num.y1 - num.y0 + 1) / (db.y1 - db.y0 + 1);  // to the old number's height
    const double dw = (db.x1 - db.x0 + 1) * k, cx = 0.5 * s.w, cy = 0.5 * (num.y0 + num.y1 + 1);
    for (int y = num.y0 - pad; y <= num.y1 + pad; ++y)
        for (int x = (int)(cx - 0.5 * dw) - pad; x <= (int)(cx + 0.5 * dw) + pad; ++x) {
            const double sx = db.x0 + (x + 0.5 - (cx - 0.5 * dw)) / k, sy = db.y0 + (y + 0.5 - (cy - 0.5 * (num.y1 - num.y0 + 1))) / k;
            if (sx < db.x0 - 2 || sx > db.x1 + 2 || sy < db.y0 - 2 || sy > db.y1 + 2) continue;
            float q[4] = {sample(p, sx, sy, 0), sample(p, sx, sy, 1), sample(p, sx, sy, 2), 1};
            const float dark = std::clamp((0.62f - lum(q)) / 0.5f, 0.0f, 1.0f);
            for (int c = 0; c < 3; ++c) s.at(x, y)[c] *= 1.0f - dark;
        }
    return s;
}

// Into a kSrc square, fitted and centred (aspect kept), then down to one cell.
Img toCell(const Img& m) {
    const Box b = bbox(m, {0, 0, m.w - 1, m.h - 1}, [](const float* p) { return p[3] > 0.02f; });
    const Img c = crop(m, b);
    const double k = std::min((double)kSrc / c.w, (double)kSrc / c.h) * 0.98;  // (a texel of margin a cell)
    const double ox = 0.5 * (kSrc - c.w * k), oy = 0.5 * (kSrc - c.h * k);
    Img o;
    o.w = o.h = kCell;
    o.px.assign((size_t)kCell * kCell * 4, 0.0f);
    constexpr int f = kSrc / kCell, ss = 2;  // source texels a cell texel, and sub-samples of each
    for (int y = 0; y < kCell; ++y)
        for (int x = 0; x < kCell; ++x) {
            double r = 0, g = 0, bl = 0, a = 0;
            for (int j = 0; j < f * ss; ++j)
                for (int i = 0; i < f * ss; ++i) {
                    const double X = x * f + (i + 0.5) / ss, Y = y * f + (j + 0.5) / ss;
                    const double sx = (X - ox) / k, sy = (Y - oy) / k;
                    if (sx < 0 || sy < 0 || sx >= c.w || sy >= c.h) continue;
                    const float* p = c.at((int)sx, (int)sy);
                    r += p[0] * p[3], g += p[1] * p[3], bl += p[2] * p[3], a += p[3];
                }
            float* q = o.at(x, y);
            const double n = (double)(f * ss) * (f * ss);
            if (a > 0) q[0] = (float)(r / a), q[1] = (float)(g / a), q[2] = (float)(bl / a);
            q[3] = (float)(a / n);
        }
    return o;
}

Img mirror(const Img& m) {
    Img o = m;
    for (int y = 0; y < m.h; ++y)
        for (int x = 0; x < m.w; ++x) std::copy_n(m.at(m.w - 1 - x, y), 4, o.at(x, y));
    return toCell(o);
}

// E5-1 exit gore sign (48 x 36 in): white EXIT over an arrow up and to the
// right (or left), on green inside a white border. The lettering is
// E5-2's EXIT (black on orange there).
Img exitGore(bool left) {
    const Img e = load("warning caution danger/E5-2.png");
    const Box eb = bbox(e, {0, 0, e.w - 1, e.h - 1}, kOpaque);
    const int ex0 = eb.x0 + (eb.x1 - eb.x0) / 12, ex1 = eb.x1 - (eb.x1 - eb.x0) / 12;
    const auto lines = rowRuns(e, ex0, ex1, eb.y0 + (eb.y1 - eb.y0) / 12, eb.y1 - (eb.y1 - eb.y0) / 12, kDark, 12);
    const Box tb = bbox(e, {ex0, lines.front().first, ex1, lines.front().second}, kDark);  // EXIT
    Img o;
    o.w = kSrc, o.h = kSrc * 3 / 4;
    o.px.assign((size_t)o.w * o.h * 4, 0.0f);
    const double H = o.h, W = o.w, r = 0.06 * H, bw = 0.025 * H, bi = 0.045 * H;  // corner radius, border width, its inset
    const float green[3] = {0.0f, 0.42f, 0.25f};
    // EXIT: its height 0.3 H, centred, its top at 0.12 H.
    const double th = 0.30 * H, k = th / (tb.y1 - tb.y0 + 1), tw = (tb.x1 - tb.x0 + 1) * k, tx = 0.5 * (W - tw), ty = 0.12 * H;
    // Rounded rectangle: distance inside its edge (> 0 inside).
    auto inside = [&](double x, double y, double inset) {
        const double R = std::max(0.0, r - inset), x0 = inset + R, x1 = W - inset - R, y0 = inset + R, y1 = H - inset - R;
        const double dx = std::max({x0 - x, 0.0, x - x1}), dy = std::max({y0 - y, 0.0, y - y1});
        return R - std::sqrt(dx * dx + dy * dy);
    };
    // The arrow: along d (up right), centred at (0.5 W, 0.7 H).
    const double ax = 0.5 * W, ay = 0.69 * H, s = 0.36 * H;
    for (int y = 0; y < o.h; ++y)
        for (int x = 0; x < o.w; ++x) {
            const double X = x + 0.5, Y = y + 0.5;
            if (inside(X, Y, 0) < 0) continue;
            float* p = o.at(x, y);
            p[3] = 1;
            const bool border = inside(X, Y, bi - bw) >= 0 && inside(X, Y, bi) < 0;
            double white = border ? 1 : 0;
            if (X >= tx && X < tx + tw && Y >= ty && Y < ty + th) {
                const double sx = tb.x0 + (X - tx) / k, sy = tb.y0 + (Y - ty) / k;
                float q[4] = {sample(e, sx, sy, 0), sample(e, sx, sy, 1), sample(e, sx, sy, 2), 1};
                white = std::max(white, (double)std::clamp((0.45f - lum(q)) / 0.35f, 0.0f, 1.0f));  // (the orange isn't)
            }
            const double Xa = left ? W - X : X;  // (the arrow mirrored, not the lettering)
            const double a = ((Xa - ax) - (Y - ay)) / std::sqrt(2.0) / s, b = ((Xa - ax) + (Y - ay)) / std::sqrt(2.0) / s;  // along, across (units of s)
            if ((a > -0.55 && a < 0.1 && std::abs(b) < 0.11) || (a >= 0.1 && a < 0.55 && std::abs(b) < (0.55 - a) * 0.75)) white = 1;
            for (int c = 0; c < 3; ++c) p[c] = (float)(green[c] * (1 - white) + white);
        }
    return o;
}

}  // namespace

int main() {
    // name (as the code asks for it), source
    std::vector<std::pair<std::string, std::string>> list = {
        {"R1-1", "warning caution danger/Stop_sign_dark_red.png"},
        {"W1-8R", "turns curves intersections lanes/W1-8R.png"},
        {"W1-1L", "turns curves intersections lanes/W1-1L.png"},
        {"W1-1R", "turns curves intersections lanes/W1-1R.png"},
        {"W1-2L", "turns curves intersections lanes/W1-2L.png"},
        {"W1-2R", "turns curves intersections lanes/W1-2R.png"},
        {"W4-1L", "turns curves intersections lanes/W4-1L.png"},
        {"W4-1R", "turns curves intersections lanes/W4-1R.png"},
        {"W8-13", "warning caution danger/W8-13.png"},
        {"W3-1", "warning caution danger/W3-1.png"},
        {"R1-2", "warning caution danger/R1-2.png"},
        {"R5-1", "warning caution danger/R5-1.png"},
        {"R5-1a", "warning caution danger/R5-1a.png"},
        {"W2-1", "turns curves intersections lanes/W2-1.png"},
        {"W2-2L", "turns curves intersections lanes/W2-2L.png"},
        {"W2-2R", "turns curves intersections lanes/W2-2R.png"},
        {"W2-6", "turns curves intersections lanes/W2-6.png"},
        {"W3-3", "warning caution danger/W3-3.png"},
        {"W4-2L", "turns curves intersections lanes/W4-2L.png"},
        {"W4-2R", "turns curves intersections lanes/W4-2R.png"},
        {"W6-1", "warning caution danger/W6-1.png"},
        {"W6-2", "turns curves intersections lanes/W6-2.png"},
        {"W1-3L", "turns curves intersections lanes/W1-3L.png"},
        {"W1-3R", "turns curves intersections lanes/W1-3R.png"},
        {"W1-4L", "turns curves intersections lanes/W1-4L.png"},
        {"W1-4R", "turns curves intersections lanes/W1-4R.png"},
        {"W11-3", "Animal crossing/W11-3.png"},
    };
    for (int v = 10; v <= 50; v += 5) list.push_back({"W13-1P-" + std::to_string(v), "Speed/Advisory_Curve_Speed_English_" + std::to_string(v) + ".png"});
    for (int v = 20; v <= 55; v += 5) list.push_back({"W13-2-" + std::to_string(v), "Speed/Advisory_Exit_Speed_English_" + std::to_string(v) + ".png"});
    std::vector<std::pair<std::string, Img>> cells;
    for (auto& [name, src] : list) cells.push_back({name, toCell(whiteField(load(src)))});
    // (No W1-8L among them: the right one mirrored. CW1-8L/R are the orange work zone ones.)
    cells.insert(cells.begin() + 1, {"W1-8L", mirror(whiteField(load("turns curves intersections lanes/W1-8R.png")))});
    // (Made here: none among them.)
    cells.push_back({"E5-1R", toCell(exitGore(false))});
    cells.push_back({"E5-1L", toCell(exitGore(true))});
    for (int v = 25; v <= 70; v += 5) cells.push_back({"R2-1-" + std::to_string(v), toCell(speedLimit(v))});

    const int rows = ((int)cells.size() + kCols - 1) / kCols, W = kCols * kCell, H = rows * kCell;
    std::vector<unsigned char> out((size_t)W * H * 4, 0);
    FILE* txt = std::fopen((kDir + "atlas.txt").c_str(), "w");
    std::fprintf(txt, "# sign x y w h (px in atlas.png, %d x %d; the box its pixels fill)\n", W, H);
    for (size_t k = 0; k < cells.size(); ++k) {
        const int cx = (int)(k % kCols) * kCell, cy = (int)(k / kCols) * kCell;
        const Img& m = cells[k].second;
        for (int y = 0; y < kCell; ++y)
            for (int x = 0; x < kCell; ++x)
                for (int c = 0; c < 4; ++c) out[(((size_t)(cy + y) * W) + cx + x) * 4 + c] = (unsigned char)std::lround(std::clamp(m.at(x, y)[c], 0.0f, 1.0f) * 255);
        const Box b = bbox(m, {0, 0, kCell - 1, kCell - 1}, [](const float* p) { return p[3] > 0.5f; });
        std::fprintf(txt, "%s %d %d %d %d\n", cells[k].first.c_str(), cx + b.x0, cy + b.y0, b.x1 - b.x0 + 1, b.y1 - b.y0 + 1);
    }
    std::fclose(txt);
    stbi_write_png((kDir + "atlas.png").c_str(), W, H, 4, out.data(), W * 4);
    std::printf("sign_atlas: %zu signs, %d x %d\n", cells.size(), W, H);
}
