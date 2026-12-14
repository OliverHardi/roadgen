#pragma once
// Small double-precision 2D math. World units are meters; doubles keep
// precision far from the origin, and we convert to camera-relative floats
// only when building GPU vertices.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace rg {

struct V2 {
    double x = 0, y = 0;
    constexpr V2() = default;
    constexpr V2(double x_, double y_) : x(x_), y(y_) {}
    V2 operator+(V2 o) const { return {x + o.x, y + o.y}; }
    V2 operator-(V2 o) const { return {x - o.x, y - o.y}; }
    V2 operator*(double s) const { return {x * s, y * s}; }
    V2 operator/(double s) const { return {x / s, y / s}; }
    V2& operator+=(V2 o) { x += o.x; y += o.y; return *this; }
    V2& operator-=(V2 o) { x -= o.x; y -= o.y; return *this; }
};

inline double dot(V2 a, V2 b) { return a.x * b.x + a.y * b.y; }
inline double cross(V2 a, V2 b) { return a.x * b.y - a.y * b.x; }
inline double length(V2 a) { return std::sqrt(dot(a, a)); }
inline double dist(V2 a, V2 b) { return length(a - b); }
inline double dist2(V2 a, V2 b) { V2 d = a - b; return dot(d, d); }
inline V2 normalize(V2 a) { double l = length(a); return l > 0 ? a / l : V2{0, 0}; }
inline V2 perp(V2 a) { return {-a.y, a.x}; }
inline V2 lerp(V2 a, V2 b, double t) { return a + (b - a) * t; }
inline double lerp(double a, double b, double t) { return a + (b - a) * t; }
inline double smoothstep(double e0, double e1, double x) {
    double t = std::clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3 - 2 * t);
}

struct Box {
    V2 lo{1e300, 1e300}, hi{-1e300, -1e300};
    void add(V2 p) {
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y);
    }
    bool overlaps(const Box& o) const {
        return lo.x <= o.hi.x && hi.x >= o.lo.x && lo.y <= o.hi.y && hi.y >= o.lo.y;
    }
    bool contains(V2 p) const { return p.x >= lo.x && p.x <= hi.x && p.y >= lo.y && p.y <= hi.y; }
    Box expanded(double r) const { return {{lo.x - r, lo.y - r}, {hi.x + r, hi.y + r}}; }
};

inline double distToSegment(V2 p, V2 a, V2 b) {
    V2 ab = b - a;
    double l2 = dot(ab, ab);
    double t = l2 > 0 ? std::clamp(dot(p - a, ab) / l2, 0.0, 1.0) : 0.0;
    return dist(p, a + ab * t);
}

// Proper segment intersection; t is the parameter on p0-p1, u on q0-q1.
inline bool segIntersect(V2 p0, V2 p1, V2 q0, V2 q1, double& t, double& u) {
    V2 r = p1 - p0, s = q1 - q0;
    double d = cross(r, s);
    if (std::abs(d) < 1e-12) return false;
    V2 qp = q0 - p0;
    t = cross(qp, s) / d;
    u = cross(qp, r) / d;
    return t >= 0 && t <= 1 && u >= 0 && u <= 1;
}

}  // namespace rg
