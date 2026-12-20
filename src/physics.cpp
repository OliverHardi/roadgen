#include "physics.hpp"

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/RegisterTypes.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "ground.hpp"
#include "router.hpp"

namespace rg {

using namespace JPH;

namespace {

// (x, y, z) here <-> (x, z, -y) in Jolt.
RVec3 toJ(PhysVec p) { return RVec3(p.x, p.z, -p.y); }
Vec3 toJf(double x, double y, double z) { return Vec3((float)x, (float)z, (float)-y); }
PhysVec fromJ(RVec3Arg p) { return {(double)p.GetX(), -(double)p.GetZ(), (double)p.GetY()}; }

namespace Layers {
constexpr ObjectLayer kStatic = 0, kMoving = 1;
}
namespace BPLayers {
constexpr BroadPhaseLayer kStatic(0), kMoving(1);
constexpr uint kCount = 2;
}

class BPLayers_ final : public BroadPhaseLayerInterface {
public:
    uint GetNumBroadPhaseLayers() const override { return BPLayers::kCount; }
    BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override { return l == Layers::kStatic ? BPLayers::kStatic : BPLayers::kMoving; }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(BroadPhaseLayer l) const override { return l == BPLayers::kStatic ? "static" : "moving"; }
#endif
};
class ObjVsBP final : public ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(ObjectLayer a, BroadPhaseLayer b) const override { return a == Layers::kMoving || b == BPLayers::kMoving; }
};
class ObjPair final : public ObjectLayerPairFilter {
public:
    bool ShouldCollide(ObjectLayer a, ObjectLayer b) const override { return a == Layers::kMoving || b == Layers::kMoving; }
};

std::once_flag joltOnce;
void initJolt() {
    std::call_once(joltOnce, [] {
        RegisterDefaultAllocator();
        Factory::sInstance = new Factory();
        RegisterTypes();
    });
}

// Paved surfaces into one triangle list (world coordinates), each triangle
// kept by the cell its centre is in.
struct Tris {
    Box cell;
    std::vector<double> v;  // x, y, z per corner, 9 per triangle
    void add(const double a[3], const double b[3], const double c[3]) {
        const double cx = (a[0] + b[0] + c[0]) / 3, cy = (a[1] + b[1] + c[1]) / 3;
        if (cx < cell.lo.x || cx >= cell.hi.x || cy < cell.lo.y || cy >= cell.hi.y) return;
        const double ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - a[0], vy = c[1] - a[1];
        if (std::abs(ux * vy - uy * vx) < 1e-6) return;  // (degenerate)
        // Upward facing (counter-clockwise from above).
        if (ux * vy - uy * vx > 0) v.insert(v.end(), {a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]});
        else v.insert(v.end(), {a[0], a[1], a[2], c[0], c[1], c[2], b[0], b[1], b[2]});
    }
    void quad(const double a[3], const double b[3], const double c[3], const double d[3]) { add(a, b, c), add(a, c, d); }
};

bool insidePoly(const std::vector<V2>& poly, V2 p) {
    bool in = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++)
        if ((poly[i].y > p.y) != (poly[j].y > p.y) && p.x < (poly[j].x - poly[i].x) * (p.y - poly[i].y) / (poly[j].y - poly[i].y) + poly[i].x) in = !in;
    return in;
}

StampPt lerpPt(const StampPt& a, const StampPt& b, float t) {
    StampPt p = a;
    auto L = [&](float u, float v) { return u + (v - u) * t; };
    p.x = a.x + (b.x - a.x) * t, p.y = a.y + (b.y - a.y) * t;
    p.z = L(a.z, b.z), p.hw = L(a.hw, b.hw), p.bank = L(a.bank, b.bank), p.ref = L(a.ref, b.ref), p.grassMedian = L(a.grassMedian, b.grassMedian);
    const float nx = L(a.nx, b.nx), ny = L(a.ny, b.ny), nl = std::sqrt(nx * nx + ny * ny);
    p.nx = nx / nl, p.ny = ny / nl;
    return p;
}

// A road's pavement (and its verges on the ground) between its stamp
// points, up to the junction pads' outlines (where it's drawn to: the
// stamp reaches a sample further in).
void roadTris(const Stamp& st, const std::vector<const Stamp*>& pads, Tris& T) {
    const std::vector<StampPt>& P = st.ground();
    auto inPad = [&](const StampPt& p) {
        for (const Stamp* pd : pads)
            if (pd->core.expanded(1).contains({p.x, p.y}) && insidePoly(pd->outline, {p.x, p.y})) return true;
        return false;
    };
    for (size_t k = 0; k + 1 < P.size(); ++k) {
        StampPt a = P[k], b = P[k + 1];
        if (a.kind == kHidden || b.kind == kHidden) continue;
        const double reach = std::max(a.hw, b.hw) + kVergeWidth + 1.0;
        if (std::max(a.x, b.x) + reach < T.cell.lo.x || std::min(a.x, b.x) - reach > T.cell.hi.x ||
            std::max(a.y, b.y) + reach < T.cell.lo.y || std::min(a.y, b.y) - reach > T.cell.hi.y)
            continue;
        if (!pads.empty()) {
            const bool ia = inPad(a), ib = inPad(b);
            if (ia && ib) continue;
            if (ia || ib) {  // (cut at the outline)
                float lo = 0, hi = 1;
                for (int it = 0; it < 12; ++it) {
                    const float m = 0.5f * (lo + hi);
                    (inPad(lerpPt(P[k], P[k + 1], m)) == ia ? lo : hi) = m;
                }
                if (ia) a = lerpPt(P[k], P[k + 1], hi);
                else b = lerpPt(P[k], P[k + 1], lo);
            }
        }
        // Lateral stations (along n, from the paved centre): the verge's
        // foot, the paved edges, a grass median's edges.
        auto at = [](const StampPt& p, double l, double dz, double out[3]) {
            out[0] = p.x + p.nx * l, out[1] = p.y + p.ny * l, out[2] = p.z - p.bank * l + dz;
        };
        const bool verge = a.kind == kGround && b.kind == kGround;
        struct Ls { double l[2]; double dz; };
        std::vector<std::pair<Ls, Ls>> strips;  // (inner, outer) lateral edges of each strip
        auto lat = [&](double fa, double fb, double ea, double eb, double dz0, double dz1) {
            strips.push_back({Ls{{fa, fb}, dz0}, Ls{{ea, eb}, dz1}});
        };
        if (a.grassMedian > 0 && b.grassMedian > 0) {
            lat(-a.hw, -b.hw, a.ref - a.grassMedian, b.ref - b.grassMedian, 0, 0);
            lat(a.ref + a.grassMedian, b.ref + b.grassMedian, a.hw, b.hw, 0, 0);
        } else
            lat(-a.hw, -b.hw, a.hw, b.hw, 0, 0);
        if (verge) {
            lat(-a.hw - kVergeWidth, -b.hw - kVergeWidth, -a.hw, -b.hw, -kVergeDrop, 0);
            lat(a.hw, b.hw, a.hw + kVergeWidth, b.hw + kVergeWidth, 0, -kVergeDrop);
        }
        for (const auto& [i, o] : strips) {
            double p0[3], p1[3], p2[3], p3[3];
            at(a, i.l[0], i.dz, p0), at(b, i.l[1], i.dz, p1), at(b, o.l[1], o.dz, p2), at(a, o.l[0], o.dz, p3);
            T.quad(p0, p1, p2, p3);
        }
    }
}

// A junction pad: strips from its centre (or a roundabout's kerb) out to
// each outline edge, a few metres a step, at the pad's surface.
void padTris(const Stamp& st, Tris& T) {
    if (!st.box.overlaps(T.cell)) return;
    const std::vector<V2>& O = st.outline;
    const V2 c = st.padPos;
    const double rin = st.ringRadius > 0 ? std::max(0.0, (double)st.ringRadius - st.ringWidth) : 0.0;
    auto inner = [&](V2 p) {
        if (rin <= 0) return c;
        const double d = dist(p, c);
        return d > rin ? c + (p - c) * (rin / d) : p;
    };
    double far = 0;
    for (V2 p : O) far = std::max(far, dist(p, c) - rin);
    const int m = std::max(1, (int)std::ceil(far / 3.0));
    for (size_t i = 0; i < O.size(); ++i) {
        const V2 p = O[i], q = O[(i + 1) % O.size()];
        const V2 pi = inner(p), qi = inner(q);
        // Along the edge too, where it's long (each ring a few metres a step).
        const int e = std::max(1, (int)std::ceil(dist(p, q) / 4.0));
        for (int u = 0; u < e; ++u) {
            const double t0 = (double)u / e, t1 = (double)(u + 1) / e;
            const V2 o0 = p + (q - p) * t0, o1 = p + (q - p) * t1, n0 = pi + (qi - pi) * t0, n1 = pi + (qi - pi) * t1;
            for (int r = 0; r < m; ++r) {
                const double s0 = (double)r / m, s1 = (double)(r + 1) / m;
                V2 g[4] = {n0 + (o0 - n0) * s0, n1 + (o1 - n1) * s0, n1 + (o1 - n1) * s1, n0 + (o0 - n0) * s1};
                double w[4][3];
                for (int k = 0; k < 4; ++k) w[k][0] = g[k].x, w[k][1] = g[k].y, w[k][2] = padHeight(st, g[k]);
                T.quad(w[0], w[1], w[2], w[3]);
            }
        }
    }
}

}  // namespace

struct PhysCell {
    RVec3 origin;
    RefConst<Shape> ground, paved;
};
void PhysCellDeleter::operator()(PhysCell* c) const { delete c; }

PhysCellPtr makePhysCell(const Terrain& T, const Earthworks& ew, const std::vector<std::shared_ptr<const Stamp>>& stamps,
                         const std::vector<std::shared_ptr<const Site>>& sites, int64_t cx, int64_t cy, size_t* tris) {
    initJolt();
    const double x0 = cx * kPhysCell, y0 = cy * kPhysCell, spc = 2.0;
    constexpr int n = (int)(kPhysCell / 2.0) + 1;  // 33 samples a side
    // The ground (as the tiles have it), the cell's top row first: Jolt's
    // height field runs along +x and +z, which is -y here.
    GroundGrid g;
    groundGrid(T, ew, stamps, sites, n, n, x0, y0, spc, g, false);
    // Under a junction pad (not its islands) the ground stays under the
    // pavement (in places it's a little over it, hidden by the pad's mesh).
    for (const auto& sp : stamps) {
        if (!sp->pad() || !sp->core.expanded(2).overlaps(Box{{x0, y0}, {x0 + kPhysCell, y0 + kPhysCell}})) continue;
        const double rin = sp->ringRadius > 0 ? sp->ringRadius - sp->ringWidth : 0.0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const V2 q{x0 + i * spc, y0 + j * spc};
                if (!sp->core.expanded(1).contains(q) || !insidePoly(sp->outline, q) || (rin > 0 && dist(q, sp->padPos) < rin)) continue;
                bool island = false;
                for (const auto& sl : sp->splitters) island |= sl.size() >= 3 && insidePoly(sl, q);
                if (!island) g.h[(size_t)j * n + i] = std::min(g.h[(size_t)j * n + i], (float)padHeight(*sp, q) - 0.1f);
            }
    }
    std::vector<float> s((size_t)n * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) s[(size_t)j * n + i] = g.h[(size_t)(n - 1 - j) * n + i];
    PhysCellPtr c(new PhysCell);
    c->origin = RVec3(x0, 0.0, -(y0 + kPhysCell));
    HeightFieldShapeSettings hs(s.data(), Vec3::sZero(), Vec3((float)spc, 1.0f, (float)spc), n);
    hs.mBlockSize = 4;  // (n rounds up to a multiple: 36; the extra samples are cut off below)
    hs.mBitsPerSample = 8;
    // Jolt keeps whole blocks: pad to 36 with holes past the cell's edge.
    {
        const int m = 36;
        std::vector<float> p((size_t)m * m, HeightFieldShapeConstants::cNoCollisionValue);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) p[(size_t)j * m + i] = s[(size_t)j * n + i];
        hs.mHeightSamples.assign(p.begin(), p.end());
        hs.mSampleCount = m;
    }
    if (auto r = hs.Create(); r.IsValid()) c->ground = r.Get();
    // The paved surfaces.
    Tris P{{{x0, y0}, {x0 + kPhysCell, y0 + kPhysCell}}, {}};
    std::vector<const Stamp*> pads;
    for (const auto& sp : stamps)
        if (sp->pad() && sp->core.expanded(30).overlaps(P.cell)) pads.push_back(sp.get());
    for (const Stamp* sp : pads) padTris(*sp, P);
    for (const auto& sp : stamps)
        if (!sp->pad() && sp->box.overlaps(P.cell)) roadTris(*sp, pads, P);
    if (tris) *tris = P.v.size() / 9;
    if (!P.v.empty()) {
        TriangleList tl;
        tl.reserve(P.v.size() / 9);
        const double ox = x0, oy = y0 + kPhysCell;  // the origin, here
        auto V = [&](size_t k) { return Float3((float)(P.v[k] - ox), (float)P.v[k + 2], (float)-(P.v[k + 1] - oy)); };
        for (size_t k = 0; k < P.v.size(); k += 9) tl.push_back(Triangle(V(k), V(k + 3), V(k + 6)));
        MeshShapeSettings ms(tl);
        if (auto r = ms.Create(); r.IsValid()) c->paved = r.Get();
    }
    return c;
}

struct Physics::Impl {
    BPLayers_ bp;
    ObjVsBP ovb;
    ObjPair op;
    PhysicsSystem sys;
    std::unique_ptr<TempAllocatorImpl> temp;
    std::unique_ptr<JobSystemThreadPool> jobs;
    struct Cell { BodyID ground, paved; };
    std::unordered_map<uint64_t, Cell> cells;
    std::unordered_map<uint64_t, BodyID> solids;
    std::vector<BodyID> bodies;  // by handle (invalid: free)
};

Physics::Physics() : m_(std::make_unique<Impl>()) {
    initJolt();
    m_->temp = std::make_unique<TempAllocatorImpl>(16 * 1024 * 1024);
    m_->jobs = std::make_unique<JobSystemThreadPool>(cMaxPhysicsJobs, cMaxPhysicsBarriers, 2);
    m_->sys.Init(65536, 0, 65536, 16384, m_->bp, m_->ovb, m_->op);
    m_->sys.SetGravity(Vec3(0, -9.81f, 0));
}

Physics::~Physics() {
    BodyInterface& bi = m_->sys.GetBodyInterface();
    for (auto& [k, c] : m_->cells)
        for (BodyID id : {c.ground, c.paved})
            if (!id.IsInvalid()) bi.RemoveBody(id), bi.DestroyBody(id);
    for (BodyID id : m_->bodies)
        if (!id.IsInvalid()) bi.RemoveBody(id), bi.DestroyBody(id);
    for (auto& [k, id] : m_->solids) bi.RemoveBody(id), bi.DestroyBody(id);
}

void Physics::setSolids(uint64_t key, const std::vector<PhysBox>& boxes) {
    BodyInterface& bi = m_->sys.GetBodyInterface();
    if (auto it = m_->solids.find(key); it != m_->solids.end()) bi.RemoveBody(it->second), bi.DestroyBody(it->second), m_->solids.erase(it);
    if (boxes.empty()) return;
    // (Relative to the first box's foot: floats stay small.)
    const RVec3 o = toJ(boxes[0].a);
    StaticCompoundShapeSettings cs;
    for (const PhysBox& b : boxes) {
        double ax = b.b.x - b.a.x, ay = b.b.y - b.a.y, az = b.b.z - b.a.z;
        double len = std::sqrt(ax * ax + ay * ay + az * az);
        if (len < 1e-3) ax = 1, ay = 0, az = 0, len = b.w;
        else ax /= len, ay /= len, az /= len;
        // Up: world up, square to the line.
        double ux = -az * ax, uy = -az * ay, uz = 1.0 - az * az;
        const double ul = std::sqrt(ux * ux + uy * uy + uz * uz);
        if (ul < 1e-6) continue;  // (a vertical line)
        ux /= ul, uy /= ul, uz /= ul;
        const Vec3 jx = toJf(ax, ay, az), jy = toJf(ux, uy, uz), jz = jx.Cross(jy);
        const Quat q = Mat44(Vec4(jx, 0), Vec4(jy, 0), Vec4(jz, 0), Vec4(0, 0, 0, 1)).GetQuaternion().Normalized();
        const Vec3 he(0.5f * (float)len, 0.5f * b.h, 0.5f * b.w);
        const float cr = std::min(0.05f, 0.5f * he.ReduceMin());
        const PhysVec mid{0.5 * (b.a.x + b.b.x) + ux * 0.5 * b.h, 0.5 * (b.a.y + b.b.y) + uy * 0.5 * b.h, 0.5 * (b.a.z + b.b.z) + uz * 0.5 * b.h};
        cs.AddShape(Vec3(toJ(mid) - o), q, new BoxShape(he, cr));
    }
    auto r = cs.Create();
    if (!r.IsValid()) return;
    BodyCreationSettings bs(r.Get(), o, Quat::sIdentity(), EMotionType::Static, Layers::kStatic);
    m_->solids[key] = bi.CreateAndAddBody(bs, EActivation::DontActivate);
}

void Physics::addCell(uint64_t key, PhysCellPtr cell) {
    removeCell(key);
    BodyInterface& bi = m_->sys.GetBodyInterface();
    Impl::Cell c;
    auto add = [&](const RefConst<Shape>& s) {
        if (!s) return BodyID();
        BodyCreationSettings bs(s, cell->origin, Quat::sIdentity(), EMotionType::Static, Layers::kStatic);
        return bi.CreateAndAddBody(bs, EActivation::DontActivate);
    };
    c.ground = add(cell->ground), c.paved = add(cell->paved);
    m_->cells[key] = c;
}

void Physics::removeCell(uint64_t key) {
    auto it = m_->cells.find(key);
    if (it == m_->cells.end()) return;
    BodyInterface& bi = m_->sys.GetBodyInterface();
    for (BodyID id : {it->second.ground, it->second.paved})
        if (!id.IsInvalid()) bi.RemoveBody(id), bi.DestroyBody(id);
    m_->cells.erase(it);
}

bool Physics::hasCell(uint64_t key) const { return m_->cells.count(key) != 0; }
size_t Physics::cells() const { return m_->cells.size(); }

bool Physics::raycast(PhysVec from, PhysVec dir, PhysVec& hit, PhysVec& normal) const {
    const RRayCast ray(toJ(from), toJf(dir.x, dir.y, dir.z));
    RayCastResult r;
    if (!m_->sys.GetNarrowPhaseQuery().CastRay(ray, r)) return false;
    hit = fromJ(ray.GetPointOnRay(r.mFraction));
    BodyLockRead lock(m_->sys.GetBodyLockInterface(), r.mBodyID);
    if (lock.Succeeded()) {
        const Vec3 nj = lock.GetBody().GetWorldSpaceSurfaceNormal(r.mSubShapeID2, ray.GetPointOnRay(r.mFraction));
        normal = {nj.GetX(), -nj.GetZ(), nj.GetY()};
    }
    return true;
}

namespace {
int store(std::vector<BodyID>& v, BodyID id) {
    for (size_t k = 0; k < v.size(); ++k)
        if (v[k].IsInvalid()) return v[k] = id, (int)k;
    v.push_back(id);
    return (int)v.size() - 1;
}
}  // namespace

int Physics::addSphere(PhysVec at, double radius, double mass) {
    BodyCreationSettings bs(new SphereShape((float)radius), toJ(at), Quat::sIdentity(), EMotionType::Dynamic, Layers::kMoving);
    bs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
    bs.mMassPropertiesOverride.mMass = (float)mass;
    return store(m_->bodies, m_->sys.GetBodyInterface().CreateAndAddBody(bs, EActivation::Activate));
}

int Physics::addBox(PhysVec at, PhysVec half, double mass) {
    BodyCreationSettings bs(new BoxShape(Vec3((float)half.x, (float)half.z, (float)half.y)), toJ(at), Quat::sIdentity(), EMotionType::Dynamic,
                            Layers::kMoving);
    bs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
    bs.mMassPropertiesOverride.mMass = (float)mass;
    return store(m_->bodies, m_->sys.GetBodyInterface().CreateAndAddBody(bs, EActivation::Activate));
}

PhysVec Physics::position(int body) const { return fromJ(m_->sys.GetBodyInterface().GetCenterOfMassPosition(m_->bodies[body])); }

void Physics::removeBody(int body) {
    BodyInterface& bi = m_->sys.GetBodyInterface();
    bi.RemoveBody(m_->bodies[body]), bi.DestroyBody(m_->bodies[body]);
    m_->bodies[body] = BodyID();
}

void Physics::step(double dt) { m_->sys.Update((float)dt, std::max(1, (int)std::ceil(dt / (1.0 / 60.0))), m_->temp.get(), m_->jobs.get()); }

}  // namespace rg
