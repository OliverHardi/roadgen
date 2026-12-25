#include "physics.hpp"

#include <Jolt/Jolt.h>

#include <Jolt/Core/Factory.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayer.h>
#include <Jolt/Physics/Collision/ObjectLayer.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/Shape/OffsetCenterOfMassShape.h>
#include <Jolt/Physics/Vehicle/VehicleConstraint.h>
#include <Jolt/Physics/Vehicle/WheeledVehicleController.h>
#include <Jolt/Physics/Vehicle/VehicleCollisionTester.h>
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
    // Over a tunnel, where the ground's low enough to meet a car going in
    // (the hill at the portal's mouth, shallow cover): none (holes).
    std::vector<uint8_t> hole((size_t)n * n, 0);
    for (const auto& sp : stamps)
        if (sp->box.expanded(10).overlaps(Box{{x0, y0}, {x0 + kPhysCell, y0 + kPhysCell}})) tunnelHoles(*sp, g.h, n, n, x0, y0, spc, hole);
    std::vector<float> s((size_t)n * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const size_t q = (size_t)(n - 1 - j) * n + i;
            s[(size_t)j * n + i] = hole[q] ? HeightFieldShapeConstants::cNoCollisionValue : g.h[q];
        }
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

// The driven car's contacts (from the physics jobs' threads).
class CarContacts final : public ContactListener {
public:
    std::mutex mx;
    BodyID car;
    std::vector<std::pair<BodyID, float>> hits;
    void OnContactAdded(const Body& a, const Body& b, const ContactManifold& m, ContactSettings&) override {
        const bool ac = a.GetID() == car, bc = b.GetID() == car;
        if (!ac && !bc) return;
        const Body& o = ac ? b : a;
        if (o.IsStatic()) return;
        // (m's normal: from a to b; closing speed along it)
        const float closing = (a.GetLinearVelocity() - b.GetLinearVelocity()).Dot(m.mWorldSpaceNormal);
        std::lock_guard lk(mx);
        hits.push_back({o.GetID(), std::abs(closing)});
    }
};

struct Physics::Impl {
    BPLayers_ bp;
    ObjVsBP ovb;
    ObjPair op;
    PhysicsSystem sys;
    CarContacts contacts;
    std::unique_ptr<TempAllocatorImpl> temp;
    std::unique_ptr<JobSystemThreadPool> jobs;
    struct Cell { BodyID ground, paved; };
    std::unordered_map<uint64_t, Cell> cells;
    std::unordered_map<uint64_t, BodyID> solids;
    std::vector<BodyID> bodies;  // by handle (invalid: free)
    // The car.
    Body* car = nullptr;
    Ref<VehicleConstraint> vehicle;
    Ref<VehicleCollisionTester> tester;
    double acc = 0;  // time not yet stepped
    float brakeIn = 0;  // the driver's brake (0..1), for the assist (step)
    // Where the car was before the last step (what's drawn is between that and now: the frames needn't fall on the steps).
    std::vector<std::array<PhysVec, 8>> prevBoxes;
    CarSpec spec;
    // The body's and wheels' transforms (Jolt's) at the last step, and the one before (drawn between).
    RMat44 parts[5], prevParts[5];
    void partsNow(RMat44 out[5]) const;
    PhysVec prevPos;
    double prevYaw = 0;
    bool havePrev = false;
    std::vector<std::array<PhysVec, 8>> boxesNow() const;
    PhysVec posNow() const;
    double yawNow() const;
    double alpha() const { return havePrev ? acc * 60.0 : 1.0; }
};

// The car: a mid-size sedan (m). Its body's frame: Jolt's (x left, y up,
// z forward), from the ground under its middle at rest.
namespace {
constexpr float kSuspMin = 0.07f, kSuspMax = 0.36f, kSuspRest = 0.24f;  // (from the mount to the wheel's centre)
constexpr float kBumper = 0.36f;  // the underside's chamfers' top: in from the sill's edges up to here (it slides over a bump, not trips)

// The body's parts (Jolt's frame), each 8 corners (bit 0: +right, i.e. -x;
// 1: +forward; 2: +up): its underside chamfered in at the sill, its sides
// up to the belt, and the cabin, narrower at the roof and its glass raked.
struct CarPart { Vec3 c[8]; };
CarPart carPart(float y0, float hw0, float zb0, float zf0, float y1, float hw1, float zb1, float zf1) {
    CarPart p;
    for (int i = 0; i < 8; ++i) {
        const bool up = i & 4;
        p.c[i] = Vec3(((i & 1) ? -1.0f : 1.0f) * (up ? hw1 : hw0), up ? y1 : y0, (i & 2) ? (up ? zf1 : zf0) : (up ? zb1 : zb0));
    }
    return p;
}
std::array<CarPart, 3> carParts(const CarSpec& S) {
    const float W = S.halfW, L = S.halfL, bump = std::min(kBumper, S.sill + 0.5f * (S.belt - S.sill));
    return {carPart(S.sill, W - 0.14f, -L + 0.40f, L - 0.45f, bump, W, -L, L),    // underside
            carPart(bump, W, -L, L, S.belt, W - 0.02f, -L + 0.08f, L - 0.12f),   // sides
            carPart(S.belt, S.cabinHalfW, S.cabinRear, S.cabinFront, S.roof, S.cabinHalfW - 0.12f, S.cabinRear + 0.38f, S.cabinFront - 0.62f)};  // cabin
}
}  // namespace

Physics::Physics() : m_(std::make_unique<Impl>()) {
    initJolt();
    m_->temp = std::make_unique<TempAllocatorImpl>(16 * 1024 * 1024);
    m_->jobs = std::make_unique<JobSystemThreadPool>(cMaxPhysicsJobs, cMaxPhysicsBarriers, 2);
    m_->sys.Init(65536, 0, 65536, 16384, m_->bp, m_->ovb, m_->op);
    m_->sys.SetGravity(Vec3(0, -9.81f, 0));
    m_->sys.SetContactListener(&m_->contacts);
}

Physics::~Physics() {
    BodyInterface& bi = m_->sys.GetBodyInterface();
    for (auto& [k, c] : m_->cells)
        for (BodyID id : {c.ground, c.paved})
            if (!id.IsInvalid()) bi.RemoveBody(id), bi.DestroyBody(id);
    for (BodyID id : m_->bodies)
        if (!id.IsInvalid()) bi.RemoveBody(id), bi.DestroyBody(id);
    for (auto& [k, id] : m_->solids) bi.RemoveBody(id), bi.DestroyBody(id);
    removeCar();
}

PhysVec Physics::slideSphere(PhysVec from, PhysVec delta, double radius, bool ignoreCar) const {
    RefConst<Shape> ball = new SphereShape((float)radius);
    ShapeCastSettings ss;
    ss.mBackFaceModeTriangles = EBackFaceMode::IgnoreBackFaces;
    ss.mBackFaceModeConvex = EBackFaceMode::IgnoreBackFaces;
    ss.mReturnDeepestPoint = true;
    IgnoreSingleBodyFilter carFilter(m_->car && ignoreCar ? m_->car->GetID() : BodyID());
    BodyFilter none;
    const BodyFilter& bf = m_->car && ignoreCar ? (const BodyFilter&)carFilter : none;
    PhysVec p = from, rem = delta;
    for (int it = 0; it < 4; ++it) {
        const double len = std::sqrt(rem.x * rem.x + rem.y * rem.y + rem.z * rem.z);
        if (len < 1e-6) break;
        const RShapeCast cast = RShapeCast::sFromWorldTransform(ball, Vec3::sOne(), RMat44::sTranslation(toJ(p)), toJf(rem.x, rem.y, rem.z));
        ClosestHitCollisionCollector<CastShapeCollector> hit;
        m_->sys.GetNarrowPhaseQuery().CastShape(cast, ss, RVec3::sZero(), hit, {}, {}, bf);
        if (!hit.HadHit()) {
            p = {p.x + rem.x, p.y + rem.y, p.z + rem.z};
            break;
        }
        const Vec3 ax = -hit.mHit.mPenetrationAxis.NormalizedOr(Vec3::sAxisY());
        const PhysVec n{ax.GetX(), -ax.GetZ(), ax.GetY()};
        if (hit.mHit.mFraction <= 0.0f && hit.mHit.mPenetrationDepth > 0.0f) {  // (inside: out along the normal)
            const double d = hit.mHit.mPenetrationDepth + 0.01;
            p = {p.x + n.x * d, p.y + n.y * d, p.z + n.z * d};
            continue;
        }
        const double f = std::max(0.0, (double)hit.mHit.mFraction - 0.01 / len);
        p = {p.x + rem.x * f, p.y + rem.y * f, p.z + rem.z * f};
        rem = {rem.x * (1 - f), rem.y * (1 - f), rem.z * (1 - f)};
        const double into = rem.x * n.x + rem.y * n.y + rem.z * n.z;
        if (into < 0) rem = {rem.x - n.x * into, rem.y - n.y * into, rem.z - n.z * into};
    }
    return p;
}

void Physics::placeCar(PhysVec at, double yaw) {
    removeCar();
    m_->havePrev = false;
    BodyInterface& bi = m_->sys.GetBodyInterface();
    // The body (sill to belt, the whole length) and the cabin over it; the
    // centre of mass where a car's is (the engine's low at the front).
    const CarSpec& S = m_->spec;
    std::array<CarPart, 3> cp = carParts(S);
    RefConst<Shape> body;
    if (S.hull.size() >= 12) {  // (a model's body: its hull)
        Array<Vec3> pts;
        for (size_t i = 0; i + 2 < S.hull.size(); i += 3) pts.push_back(Vec3(S.hull[i], S.hull[i + 1], S.hull[i + 2]));
        auto r = ConvexHullShapeSettings(pts, 0.03f).Create();
        if (r.IsValid()) body = r.Get();
    }
    if (!body) {
        Array<Vec3> lower(cp[0].c, cp[0].c + 8), cabin(cp[2].c, cp[2].c + 8);
        lower.insert(lower.end(), cp[1].c, cp[1].c + 8);
        StaticCompoundShapeSettings parts;
        parts.AddShape(Vec3::sZero(), Quat::sIdentity(), new ConvexHullShapeSettings(lower, 0.03f));
        parts.AddShape(Vec3::sZero(), Quat::sIdentity(), new ConvexHullShapeSettings(cabin, 0.03f));
        body = parts.Create().Get();
    }
    RefConst<Shape> shape = OffsetCenterOfMassShapeSettings(Vec3(0, S.comY, S.comZ) - body->GetCenterOfMass(), body).Create().Get();
    const Quat q = Quat::sRotation(Vec3::sAxisY(), (float)(yaw + M_PI / 2));
    BodyCreationSettings bs(shape, toJ({at.x, at.y, at.z + 0.15}), q,  /* (dropped in: its wheels just clear) */ EMotionType::Dynamic, Layers::kMoving);
    bs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
    bs.mMassPropertiesOverride.mMass = S.mass;
    bs.mFriction = 0.25f;  // (the body's: paint on grass slides; the tyres' grip is the ground's)
    bs.mLinearDamping = 0.0f;  // (Jolt's 0.05 /s held it to 125 km/h; the drag's added each step instead: Physics::step)
    m_->car = bi.CreateBody(bs);
    bi.AddBody(m_->car->GetID(), EActivation::Activate);
    m_->contacts.car = m_->car->GetID();

    VehicleConstraintSettings vs;
    vs.mMaxPitchRollAngle = JPH_PI;  // (no limit: it can roll over in a crash; R puts it back on its wheels)
    auto wheel = [&](float x, float z, bool front) {
        WheelSettingsWV* w = new WheelSettingsWV;
        w->mPosition = Vec3(x, S.wheelR + kSuspRest, z);  // (the wheel's centre at its radius up when the springs carry the car)
        w->mSuspensionDirection = Vec3(0, -1, 0);
        w->mSteeringAxis = Vec3(0, 1, 0);
        w->mWheelUp = Vec3(0, 1, 0);
        w->mWheelForward = Vec3(0, 0, 1);
        w->mSuspensionMinLength = kSuspMin;
        w->mSuspensionMaxLength = kSuspMax;
        // (sag g / w^2 = 0.12 m at 1.45 Hz: kSuspMax - kSuspRest)
        w->mSuspensionSpring.mFrequency = front ? 1.45f : 1.55f;
        w->mSuspensionSpring.mDamping = 0.5f;
        w->mRadius = S.wheelR;
        w->mWidth = S.wheelW;
        w->mMaxSteerAngle = front ? DegreesToRadians(32.0f) : 0.0f;
        w->mMaxHandBrakeTorque = front ? 0.0f : 4000.0f;
        w->mMaxBrakeTorque = 2500.0f;
        // Grippy road tyres (friction by slip, times the ground's: asphalt
        // 1, grass 0.8): sideways a peak of 1.5 at 5 deg, 1.25 sliding;
        // along it 1.5 at 8% slip, 1.2 spinning.
        w->mLateralFriction.Clear();
        w->mLateralFriction.AddPoint(0.0f, 0.0f), w->mLateralFriction.AddPoint(5.0f, 1.5f), w->mLateralFriction.AddPoint(20.0f, 1.25f);
        w->mLongitudinalFriction.Clear();
        w->mLongitudinalFriction.AddPoint(0.0f, 0.0f), w->mLongitudinalFriction.AddPoint(0.08f, 1.5f), w->mLongitudinalFriction.AddPoint(1.0f, 1.2f);
        return w;
    };
    // (Jolt's +x is the car's left.)
    vs.mWheels = {wheel(S.trackFront, S.frontAxle, true), wheel(-S.trackFront, S.frontAxle, true),
                  wheel(S.trackRear, S.rearAxle, false), wheel(-S.trackRear, S.rearAxle, false)};
    // Anti-roll bars: soft (Jolt's 1000 N/m). Stiff ones (a road car's
    // 20 kN/m) barely change the roll in a turn here but lock the sides
    // together: a wheel dropping off the pavement's edge tips the car.
    vs.mAntiRollBars.resize(2);
    vs.mAntiRollBars[0].mLeftWheel = 0, vs.mAntiRollBars[0].mRightWheel = 1, vs.mAntiRollBars[0].mStiffness = 1000.0f;
    vs.mAntiRollBars[1].mLeftWheel = 2, vs.mAntiRollBars[1].mRightWheel = 3, vs.mAntiRollBars[1].mStiffness = 1000.0f;
    WheeledVehicleControllerSettings* cs = new WheeledVehicleControllerSettings;
    cs->mEngine.mMaxTorque = 850.0f;  // (~360 kW: quick off the line, past 250 km/h against the drag)
    cs->mEngine.mMaxRPM = 6800.0f;
    cs->mDifferentials.resize(1);
    cs->mDifferentials[0].mLeftWheel = 0, cs->mDifferentials[0].mRightWheel = 1;  // front-wheel drive
    vs.mController = cs;
    m_->vehicle = new VehicleConstraint(*m_->car, vs);
    m_->tester = new VehicleCollisionTesterCastCylinder(Layers::kMoving);
    m_->vehicle->SetVehicleCollisionTester(m_->tester);
    m_->sys.AddConstraint(m_->vehicle);
    m_->sys.AddStepListener(m_->vehicle);
}

bool Physics::hasCar() const { return m_->car != nullptr; }

void Physics::removeCar() {
    if (!m_->car) return;
    m_->sys.RemoveStepListener(m_->vehicle);
    m_->sys.RemoveConstraint(m_->vehicle);
    m_->vehicle = nullptr;
    BodyInterface& bi = m_->sys.GetBodyInterface();
    bi.RemoveBody(m_->car->GetID()), bi.DestroyBody(m_->car->GetID());
    m_->car = nullptr;
}

void Physics::driveCar(double throttle, double steer, double brake, double handbrake) {
    if (!m_->car) return;
    auto* c = static_cast<WheeledVehicleController*>(m_->vehicle->GetController());
    c->SetDriverInput((float)throttle, (float)steer, (float)brake, (float)handbrake);
    m_->brakeIn = (float)brake;
    if (throttle != 0 || steer != 0 || brake != 0 || handbrake != 0) m_->sys.GetBodyInterface().ActivateBody(m_->car->GetID());
}

PhysVec Physics::Impl::posNow() const { return car ? fromJ(car->GetPosition()) : PhysVec{}; }

double Physics::Impl::yawNow() const {
    if (!car) return 0;
    const Vec3 f = car->GetRotation() * Vec3::sAxisZ();
    return std::atan2(-(double)f.GetZ(), (double)f.GetX());
}

namespace {
PhysVec lerpV(PhysVec a, PhysVec b, double t) { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}; }
}  // namespace

PhysVec Physics::carPosition() const { return m_->havePrev ? lerpV(m_->prevPos, m_->posNow(), m_->alpha()) : m_->posNow(); }

double Physics::carYaw() const {
    const double y = m_->yawNow();
    return m_->havePrev ? m_->prevYaw + std::remainder(y - m_->prevYaw, 2 * M_PI) * m_->alpha() : y;
}

double Physics::carSpeed() const {
    if (!m_->car) return 0;
    return (m_->car->GetRotation().Conjugated() * m_->car->GetLinearVelocity()).GetZ();
}

double Physics::carRpm() const { return m_->car ? static_cast<const WheeledVehicleController*>(m_->vehicle->GetController())->GetEngine().GetCurrentRPM() : 0; }
double Physics::carTilt() const {
    if (!m_->car) return 0;
    return std::acos(std::clamp((double)(m_->car->GetRotation() * Vec3::sAxisY()).GetY(), -1.0, 1.0)) * 180.0 / M_PI;
}

int Physics::carGear() const { return m_->car ? static_cast<const WheeledVehicleController*>(m_->vehicle->GetController())->GetTransmission().GetCurrentGear() : 0; }

std::vector<std::array<PhysVec, 8>> Physics::carBoxes() const {
    std::vector<std::array<PhysVec, 8>> out = m_->boxesNow();
    if (m_->havePrev && m_->prevBoxes.size() == out.size())  // (corner by corner: small turns in a step)
        for (size_t i = 0; i < out.size(); ++i)
            for (int k = 0; k < 8; ++k) out[i][k] = lerpV(m_->prevBoxes[i][k], out[i][k], m_->alpha());
    return out;
}

std::vector<Physics::WheelContact> Physics::carWheelContacts() const {
    std::vector<WheelContact> out;
    if (!m_->car) return out;
    for (uint w = 0; w < 4; ++w) {
        const Wheel* wh = m_->vehicle->GetWheel(w);
        if (!wh->HasContact()) continue;
        const Vec3 f = wh->GetContactLongitudinal();
        double fx = f.GetX(), fy = -f.GetZ();
        const double l = std::hypot(fx, fy);
        if (l < 1e-6) fx = 1, fy = 0;
        else fx /= l, fy /= l;
        out.push_back({fromJ(wh->GetContactPosition()), {fx, fy, 0}, m_->spec.wheelW});
    }
    return out;
}

void Physics::setCarSpec(const CarSpec& spec) { m_->spec = spec; }
const CarSpec& Physics::carSpec() const { return m_->spec; }

void Physics::Impl::partsNow(RMat44 out[5]) const {
    out[0] = car->GetWorldTransform();
    // (a wheel's: its model's right is -x (x: the car's left), up y)
    for (uint w = 0; w < 4; ++w) out[1 + w] = vehicle->GetWheelWorldTransform(w, -Vec3::sAxisX(), Vec3::sAxisY());
}

bool Physics::carPoses(PartPose out[5]) const {
    if (!m_->car) return false;
    RMat44 now[5];
    m_->partsNow(now);
    const double a = m_->alpha();
    for (int i = 0; i < 5; ++i) {
        const RMat44& B = now[i];
        const RMat44& A = m_->havePrev ? m_->prevParts[i] : now[i];
        const Quat q = A.GetQuaternion().SLERP(B.GetQuaternion(), (float)a).Normalized();
        const RVec3 t = A.GetTranslation() + (B.GetTranslation() - A.GetTranslation()) * a;
        const Mat44 R = Mat44::sRotation(q);
        // (Jolt's (x, y, z) is the world's (x, -z, y) the other way: world = C Jolt, C: (x, y, z) -> (x, -z, y))
        for (int c = 0; c < 3; ++c) {
            const Vec3 col = R.GetColumn3(c);  // (where the part's axis c points, Jolt)
            out[i].r[0 * 3 + c] = col.GetX(), out[i].r[1 * 3 + c] = -col.GetZ(), out[i].r[2 * 3 + c] = col.GetY();
        }
        out[i].t[0] = t.GetX(), out[i].t[1] = -t.GetZ(), out[i].t[2] = t.GetY();
    }
    return true;
}

std::vector<std::array<PhysVec, 8>> Physics::Impl::boxesNow() const {
    std::vector<std::array<PhysVec, 8>> out;
    if (!car) return out;
    // A box in a frame (Jolt: x left, y up, z forward): centre, half extents.
    auto box = [&](RMat44Arg T, Vec3 c, Vec3 h) {
        std::array<PhysVec, 8> b;
        for (int i = 0; i < 8; ++i) {
            const Vec3 l(c.GetX() + ((i & 1) ? -h.GetX() : h.GetX()), c.GetY() + ((i & 4) ? h.GetY() : -h.GetY()), c.GetZ() + ((i & 2) ? h.GetZ() : -h.GetZ()));
            b[i] = fromJ(T * l);
        }
        out.push_back(b);
    };
    const RMat44 T = car->GetWorldTransform();
    for (const CarPart& p : carParts(spec)) {  // (underside, sides: the body; the cabin)
        std::array<PhysVec, 8> b;
        for (int i = 0; i < 8; ++i) b[i] = fromJ(T * p.c[i]);
        out.push_back(b);
    }
    for (uint w = 0; w < 4; ++w) {
        const RMat44 W = vehicle->GetWheelWorldTransform(w, Vec3::sAxisX(), Vec3::sAxisY());
        box(W, Vec3::sZero(), Vec3(0.5f * spec.wheelW, spec.wheelR, spec.wheelR));
    }
    return out;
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
    bs.mFriction = 0.4f;
    m_->solids[key] = bi.CreateAndAddBody(bs, EActivation::DontActivate);
}

void Physics::addCell(uint64_t key, PhysCellPtr cell) {
    removeCell(key);
    BodyInterface& bi = m_->sys.GetBodyInterface();
    Impl::Cell c;
    auto add = [&](const RefConst<Shape>& s) {
        if (!s) return BodyID();
        BodyCreationSettings bs(s, cell->origin, Quat::sIdentity(), EMotionType::Static, Layers::kStatic);
        bs.mFriction = s == cell->paved ? 1.0f : 0.8f;  // (asphalt, grass)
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

bool Physics::groundBelow(double x, double y, double z, double depth, double& ground) const {
    const RRayCast ray(toJ({x, y, z}), toJf(0, 0, -depth));
    RayCastResult r;
    const SpecifiedBroadPhaseLayerFilter bp(BPLayers::kStatic);
    const SpecifiedObjectLayerFilter ol(Layers::kStatic);
    if (!m_->sys.GetNarrowPhaseQuery().CastRay(ray, r, bp, ol)) return false;
    ground = z - depth * r.mFraction;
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

namespace {
// A car box's rotation (Jolt: x left, y up, z forward): heading, then nose up.
Quat carRot(double yaw, double pitch) {
    return Quat::sRotation(Vec3::sAxisY(), (float)(yaw + M_PI / 2)) * Quat::sRotation(Vec3::sAxisX(), (float)-pitch);
}
}  // namespace

int Physics::addCarBox(PhysVec at, double yaw, double pitch, double len, double width, double height, double sill, double mass) {
    const float h = 0.5f * (float)(height - sill);
    RefConst<Shape> box = RotatedTranslatedShapeSettings(Vec3(0, (float)sill + h, 0), Quat::sIdentity(),
                                                         new BoxShape(Vec3(0.5f * (float)width, h, 0.5f * (float)len), 0.05f)).Create().Get();
    // (centre of mass low, as a car's: 0.55 m up, or a third of its height)
    const float com = (float)std::min(0.55, height / 3.0);
    RefConst<Shape> shape = OffsetCenterOfMassShapeSettings(Vec3(0, com, 0) - box->GetCenterOfMass(), box).Create().Get();
    BodyCreationSettings bs(shape, toJ(at), carRot(yaw, pitch), EMotionType::Kinematic, Layers::kMoving);
    bs.mAllowDynamicOrKinematic = true;
    bs.mOverrideMassProperties = EOverrideMassProperties::CalculateInertia;
    bs.mMassPropertiesOverride.mMass = (float)mass;
    bs.mFriction = 0.4f;
    return store(m_->bodies, m_->sys.GetBodyInterface().CreateAndAddBody(bs, EActivation::Activate));
}

void Physics::moveCarBox(int body, PhysVec at, double yaw, double pitch, double dt) {
    m_->sys.GetBodyInterface().MoveKinematic(m_->bodies[body], toJ(at), carRot(yaw, pitch), (float)std::max(dt, 1e-3));
}

void Physics::freeCarBox(int body, PhysVec vel) {
    BodyInterface& bi = m_->sys.GetBodyInterface();
    bi.SetMotionType(m_->bodies[body], EMotionType::Dynamic, EActivation::Activate);
    bi.SetLinearVelocity(m_->bodies[body], toJf(vel.x, vel.y, vel.z));
}

void Physics::pose(int body, PhysVec& at, double& yaw, double& pitch, double& roll) const {
    RVec3 p;
    Quat q;
    m_->sys.GetBodyInterface().GetPositionAndRotation(m_->bodies[body], p, q);
    at = fromJ(p);
    // (world z-up: Jolt's (x, y, z) is (x, -z, y) here)
    const Vec3 f = q * Vec3::sAxisZ(), l = q * Vec3::sAxisX(), u = q * Vec3::sAxisY();
    yaw = std::atan2(-(double)f.GetZ(), (double)f.GetX());
    pitch = std::asin(std::clamp((double)f.GetY(), -1.0, 1.0));
    roll = std::atan2((double)l.GetY(), (double)u.GetY());
}

std::vector<std::pair<int, double>> Physics::takeCarHits() {
    std::vector<std::pair<BodyID, float>> h;
    {
        std::lock_guard lk(m_->contacts.mx);
        h.swap(m_->contacts.hits);
    }
    std::vector<std::pair<int, double>> out;
    for (const auto& [id, v] : h)
        for (size_t i = 0; i < m_->bodies.size(); ++i)
            if (m_->bodies[i] == id) out.push_back({(int)i, v});
    return out;
}

int Physics::addProp(PhysVec foot, double yaw, const std::vector<PhysPropBox>& boxes) {
    // (Jolt's frame: x, z up, -y; a box's density from its mass)
    StaticCompoundShapeSettings cs;
    for (const PhysPropBox& b : boxes) {
        const Vec3 h(b.half[0], b.half[2], b.half[1]);
        auto* box = new BoxShape(h, std::min(0.01f, 0.9f * h.ReduceMin()));
        box->SetDensity(b.mass / std::max(1e-6f, 8.0f * h.GetX() * h.GetY() * h.GetZ()));
        cs.AddShape(Vec3(b.c[0], b.c[2], -b.c[1]), Quat::sIdentity(), box);
    }
    auto r = cs.Create();
    if (!r.IsValid()) return -1;
    BodyCreationSettings bs(r.Get(), toJ(foot), Quat::sRotation(Vec3::sAxisY(), (float)yaw), EMotionType::Dynamic, Layers::kMoving);
    bs.mFriction = 0.7f;
    bs.mAngularDamping = 0.3f;
    return store(m_->bodies, m_->sys.GetBodyInterface().CreateAndAddBody(bs, EActivation::DontActivate));
}

bool Physics::propPose(int body, double R[9], PhysVec& foot) const {
    const BodyInterface& bi = m_->sys.GetBodyInterface();
    const BodyID id = m_->bodies[body];
    if (!bi.IsActive(id)) return false;
    RVec3 p;
    Quat q;
    bi.GetPositionAndRotation(id, p, q);
    foot = fromJ(p);
    // (its x: Jolt's x; its y: Jolt's -z; its z: Jolt's y; each back to the world's)
    const Vec3 ax[3] = {q * Vec3::sAxisX(), q * -Vec3::sAxisZ(), q * Vec3::sAxisY()};
    for (int c = 0; c < 3; ++c) {
        R[0 + c] = ax[c].GetX(), R[3 + c] = -ax[c].GetZ(), R[6 + c] = ax[c].GetY();
    }
    return true;
}

void Physics::setVelocity(int body, PhysVec v, PhysVec spin) {
    BodyInterface& bi = m_->sys.GetBodyInterface();
    bi.SetLinearAndAngularVelocity(m_->bodies[body], toJf(v.x, v.y, v.z), toJf(spin.x, spin.y, spin.z));
    bi.ActivateBody(m_->bodies[body]);
}

void Physics::removeBody(int body) {
    BodyInterface& bi = m_->sys.GetBodyInterface();
    bi.RemoveBody(m_->bodies[body]), bi.DestroyBody(m_->bodies[body]);
    m_->bodies[body] = BodyID();
}

// (In fixed 1/60 s steps, the rest carried to the next call; at most 6 a call.)
void Physics::step(double dt) {
    constexpr double h = 1.0 / 60.0;
    m_->acc = std::min(m_->acc + dt, 6 * h);
    while (m_->acc >= h) {
        if (m_->car) {
            m_->prevBoxes = m_->boxesNow(), m_->prevPos = m_->posNow(), m_->prevYaw = m_->yawNow(), m_->havePrev = true;
            m_->partsNow(m_->prevParts);
            // Air and rolling drag (CdA 0.7 m2, 1.5% of its weight), and a
            // little downforce (a third of the drag, on the tyres: steadier at speed).
            BodyInterface& bi = m_->sys.GetBodyInterface();
            const Vec3 v = m_->car->GetLinearVelocity();
            const float sp = v.Length();
            if (sp > 0.1f) {
                const Vec3 dir = v / sp;
                bi.AddForce(m_->car->GetID(), -dir * (0.42f * sp * sp + 0.015f * m_->spec.mass * 9.81f * std::min(1.0f, sp)));
                const Vec3 down = -(m_->car->GetRotation() * Vec3::sAxisY());
                bi.AddForce(m_->car->GetID(), down * (0.14f * sp * sp));
            }
            // Brake assist: the tyres alone stop it at ~1 g (41 m from 100
            // km/h); a sports car's brakes on good tyres, ~1.35 g (31 m).
            // Along its way over the ground, by the wheels touching it.
            if (m_->brakeIn > 0.0f && sp > 0.3f) {
                int touching = 0;
                for (const Wheel* w : m_->vehicle->GetWheels()) touching += w->HasContact();
                const Vec3 dir = v / sp;
                bi.AddForce(m_->car->GetID(), -dir * (m_->brakeIn * 0.4f * m_->spec.mass * 9.81f * (float)touching / 4.0f * std::min(1.0f, sp)));
            }
        }
        m_->sys.Update((float)h, 1, m_->temp.get(), m_->jobs.get()), m_->acc -= h;
    }
}

}  // namespace rg
