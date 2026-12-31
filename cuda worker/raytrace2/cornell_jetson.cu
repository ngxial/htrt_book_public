// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

#include <iostream>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <sys/wait.h>   // D-2 (2026-12-09): WIFSIGNALED / WEXITSTATUS / WTERMSIG
// P1 (2026-12-08): getaddrinfo / addrinfo / freeaddrinfo are used below to
// resolve the local IP, and they are declared in <netdb.h>. Nothing else here
// pulls that header in on Linux, so the build fails with "addrinfo was not
// declared". It is listed here rather than next to the call so the include
// block stays in one place.
#include <netdb.h>
#include <cstring>
#include <vector>
#include <fstream>
#include <jsoncpp/json/json.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cmath>
#include <chrono>
#include <iomanip>

// ---------------------------------------------------------
// SCENE_MODE: Keep in sync across all 6 platform files.
// See scene_mode_switching.md for details.
// 1 = Ch.3: Empty Cornell Box (5 walls + area light)
// 2 = Ch.4: + Glass Ball (Earth Map) + Metal Ball
// 3 = Ch.5: + Short Box + Tall Box
// 4 = Ch.6: + Horse.obj / BVH (full scene)
// ---------------------------------------------------------
#ifndef SCENE_MODE
#define SCENE_MODE 4
#endif

// ---------------------------------------------------------
// Base64 decode helper (for Mode 1-3 scene_binary)
// ---------------------------------------------------------
static std::vector<uint8_t> base64_decode(const std::string &in) {
    static const std::string chars =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<uint8_t> out;
    std::vector<int> T(256, -1);
    for (int i = 0; i < 64; i++) T[(uint8_t)chars[i]] = i;
    int val = 0, valb = -8;
    for (uint8_t c : in) {
        if (T[c] == -1) break;
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back((val >> valb) & 0xFF);
            valb -= 8;
        }
    }
    return out;
}

#define SERVER_IP "192.168.1.108"
// #define SERVER_PORT 8080
#define SERVER_PORT 8081
#define WIDTH 800
#define HEIGHT 600
// A-6 (2026-12-08, same change as cornell_win.cu): RENDER_SIZE was already
// defined here and never used -- every site wrote 116 instead. TILE_SIZE and
// PADDING are new, and exist so the relation below is written down somewhere:
// 116 is not a round number, it is a 100-pixel tile plus an 8-pixel overlap on
// each side. The static_assert further down makes that relation a build error
// to break.
#define TILE_SIZE 100
#define PADDING 8
#define RENDER_SIZE 116
#define PI_VAL 3.14159265358979323846f

// ---------------------------------------------------------
// B-1 (2026-12-08): the NEE double-counting switch. Same four points and the
// same default (0) as aabb.metal and cornell_win.cu.
//
//   0 = ship behaviour. An EMISSIVE hit is always accumulated, so light that
//       was already gathered by next-event estimation on the previous diffuse
//       bounce gets counted a second time.
//   1 = the textbook fix: only accumulate the emitter when the previous bounce
//       was specular (METAL / DIELECTRIC), because those branches do no NEE.
//
// ALL THREE KERNELS MUST BE FLIPPED TOGETHER. If they disagree, tiles from
// different machines come back at different brightness and the composited
// frame shows the seam.
// ---------------------------------------------------------
#ifndef NEE_DOUBLE_COUNT_FIX
#define NEE_DOUBLE_COUNT_FIX 0
#endif

// Area light constants -- must match aabb.metal
// 2026-12-08: these are read from device code, so they carry __device__ here
// exactly as they do in cornell_win.cu. A plain namespace-scope const of a
// non-integral type is a host object; whether nvcc lets device code read one
// depends on the version and on --expt-relaxed-constexpr, which is the kind of
// difference that shows up only when the toolchain changes.
__device__ const float3 area_light_corner = {213.0f, 554.0f, 227.0f};
__device__ const float3 area_light_edge1 = {130.0f, 0.0f, 0.0f};
__device__ const float3 area_light_edge2 = {0.0f, 0.0f, 105.0f};
__device__ const float3 area_light_normal = {0.0f, -1.0f, 0.0f};
__device__ const float area_light_area = 130.0f * 105.0f;

// ---------------------------------------------------------
// 1. Data Structures (mirrors aabb.metal definitions)
// ---------------------------------------------------------
enum MaterialType {
    LAMBERTIAN = 0,
    METAL = 1,
    DIELECTRIC = 2,
    EMISSIVE = 3
};

struct __attribute__((packed)) BinaryHeader {
    uint32_t magic;
    uint32_t msgType;
    uint32_t payloadLen;
};

struct __attribute__((packed)) SceneHeader {
    uint32_t wall_count;
    uint32_t sphere_count;
    uint32_t triangle_count;
    uint32_t bvh_node_count;
    uint32_t bvh_primitive_count;
    uint32_t padding[3];
};

struct __attribute__((packed)) SceneTriangle {
    float3 v0;
    float3 v1;
    float3 v2;
    float3 n0;
    float3 n1;
    float3 n2;
};

struct __attribute__((packed)) DynamicWall {
    float3 min_p;
    float padding1;
    float3 max_p;
    float padding2;
    float3 color;
    uint32_t mat_type;
};

struct __attribute__((packed)) DynamicSphere {
    float3 center;
    float radius;
    float3 albedo;
    uint32_t mat_type;
};

struct BVHNode {
    float4 min_and_left;
    float4 max_and_right;
};

struct BVHPrimitive {
    uint32_t type;
    uint32_t index;
    float2 padding;
};

struct RenderUniforms {
    float3 eye;
    float3 llc;
    float3 hor;
    float3 ver;
};

// =========================================================
// A-10 (2026-12-08): the wire format, asserted at compile time
//
// Same set as cornell_win.cu, and the expected values were MEASURED on this
// file's own declarations rather than copied across: this worker writes
// __attribute__((packed)) where the Windows one writes #pragma pack(1).
// Measured result: identical size and identical member offsets for all seven
// structs. The two spellings differ only in the struct's own alignment, which
// is not part of the wire format.
//
// WHY THIS FILE NEEDS IT. The server and the Metal worker read these structs
// through typed pointers. This file does POINTER ARITHMETIC with the sizes
// written out as literals -- scene_buffer + 32, wall_count * 48 and so on.
// Those literals are now sizeof expressions (A-6), and these asserts are what
// makes that safe: change a struct and the build stops here, instead of
// shipping a scene buffer whose sections start at the wrong offsets. That
// failure mode raises no error anywhere -- it renders a wrong picture.
//
// sizeof alone is not enough. Every member of SceneTriangle is a float3, so
// any permutation of v0..n2 still measures 72 bytes while putting normals
// where vertices should be. Hence offsetof on every member.
//
// BVHNode and BVHPrimitive are deliberately NOT packed, here and on the
// Windows worker. float4 is __align__(16) and float2 is __align__(8); packing
// them would lower the struct alignment below what the members require, which
// MSVC reports as C4359 and gcc as -Wpacked-not-aligned. Measured both ways:
// same size, same offsets, so the bytes on the wire do not change either way.
//
// These values must match Uniforms.h on the server (SceneHeaderBinary 32,
// SceneTriangleBinary 72, SceneSphereBinary 32, SceneWallBinary 48,
// BVHNodeBinary 32, BVHPrimitiveBinary 16) and aabb.metal. BinaryHeader is
// this protocol's own framing and has no counterpart there.
// =========================================================

// --- tile geometry: 116 is 100 + 2*8, not an arbitrary constant ---
static_assert(RENDER_SIZE == TILE_SIZE + 2 * PADDING,
              "RENDER_SIZE must be TILE_SIZE plus PADDING on both sides");

// --- framing ---
static_assert(sizeof(BinaryHeader) == 12, "BinaryHeader must be 12 bytes");
static_assert(offsetof(BinaryHeader, magic)      == 0, "BinaryHeader.magic");
static_assert(offsetof(BinaryHeader, msgType)    == 4, "BinaryHeader.msgType");
static_assert(offsetof(BinaryHeader, payloadLen) == 8, "BinaryHeader.payloadLen");

// --- scene header ---
static_assert(sizeof(SceneHeader) == 32, "SceneHeader must be 32 bytes");
static_assert(offsetof(SceneHeader, wall_count)          ==  0, "SceneHeader.wall_count");
static_assert(offsetof(SceneHeader, sphere_count)        ==  4, "SceneHeader.sphere_count");
static_assert(offsetof(SceneHeader, triangle_count)      ==  8, "SceneHeader.triangle_count");
static_assert(offsetof(SceneHeader, bvh_node_count)      == 12, "SceneHeader.bvh_node_count");
static_assert(offsetof(SceneHeader, bvh_primitive_count) == 16, "SceneHeader.bvh_primitive_count");
static_assert(offsetof(SceneHeader, padding)             == 20, "SceneHeader.padding");

// --- triangle: all six members are float3, so offsets are the only guard ---
static_assert(sizeof(SceneTriangle) == 72, "SceneTriangle must be 72 bytes");
static_assert(offsetof(SceneTriangle, v0) ==  0, "SceneTriangle.v0");
static_assert(offsetof(SceneTriangle, v1) == 12, "SceneTriangle.v1");
static_assert(offsetof(SceneTriangle, v2) == 24, "SceneTriangle.v2");
static_assert(offsetof(SceneTriangle, n0) == 36, "SceneTriangle.n0");
static_assert(offsetof(SceneTriangle, n1) == 48, "SceneTriangle.n1");
static_assert(offsetof(SceneTriangle, n2) == 60, "SceneTriangle.n2");

// --- wall ---
static_assert(sizeof(DynamicWall) == 48, "DynamicWall must be 48 bytes");
static_assert(offsetof(DynamicWall, min_p)    ==  0, "DynamicWall.min_p");
static_assert(offsetof(DynamicWall, padding1) == 12, "DynamicWall.padding1");
static_assert(offsetof(DynamicWall, max_p)    == 16, "DynamicWall.max_p");
static_assert(offsetof(DynamicWall, padding2) == 28, "DynamicWall.padding2");
static_assert(offsetof(DynamicWall, color)    == 32, "DynamicWall.color");
static_assert(offsetof(DynamicWall, mat_type) == 44, "DynamicWall.mat_type");

// --- sphere ---
static_assert(sizeof(DynamicSphere) == 32, "DynamicSphere must be 32 bytes");
static_assert(offsetof(DynamicSphere, center)   ==  0, "DynamicSphere.center");
static_assert(offsetof(DynamicSphere, radius)   == 12, "DynamicSphere.radius");
static_assert(offsetof(DynamicSphere, albedo)   == 16, "DynamicSphere.albedo");
static_assert(offsetof(DynamicSphere, mat_type) == 28, "DynamicSphere.mat_type");

// --- BVH: not packed, see the note above ---
static_assert(sizeof(BVHNode) == 32, "BVHNode must be 32 bytes");
static_assert(offsetof(BVHNode, min_and_left)  ==  0, "BVHNode.min_and_left");
static_assert(offsetof(BVHNode, max_and_right) == 16, "BVHNode.max_and_right");

static_assert(sizeof(BVHPrimitive) == 16, "BVHPrimitive must be 16 bytes");
static_assert(offsetof(BVHPrimitive, type)    == 0, "BVHPrimitive.type");
static_assert(offsetof(BVHPrimitive, index)   == 4, "BVHPrimitive.index");
static_assert(offsetof(BVHPrimitive, padding) == 8, "BVHPrimitive.padding");

struct Material {
    float3 albedo;
    float fuzz;
    float ref_idx;
    MaterialType type;
};

struct HitRecord {
    float t;
    float3 p;
    float3 normal;
    float2 uv;
    bool front_face;
    Material mat;
};

// ---------------------------------------------------------
// 2. Math / Physics Utilities (__device__ helpers)
// ---------------------------------------------------------
__device__ inline float3 operator+(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ inline float3 operator-(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ inline float3 operator-(float3 a) {
    return make_float3(-a.x, -a.y, -a.z);
}
__device__ inline float3 operator*(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}
__device__ inline float3 operator*(float3 a, float b) {
    return make_float3(a.x * b, a.y * b, a.z * b);
}
__device__ inline float3 operator*(float b, float3 a) {
    return make_float3(a.x * b, a.y * b, a.z * b);
}
__device__ inline float3 operator/(float3 a, float b) {
    float inv = 1.0f / b;
    return make_float3(a.x * inv, a.y * inv, a.z * inv);
}
__device__ inline void operator*=(float3 &a, float3 b) {
    a.x *= b.x;
    a.y *= b.y;
    a.z *= b.z;
}
__device__ inline void operator*=(float3 &a, float b) {
    a.x *= b;
    a.y *= b;
    a.z *= b;
}
__device__ inline void operator+=(float3 &a, float3 b) {
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
}
__device__ inline float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ inline float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ inline float3 normalize(float3 v) {
    float inv = 1.0f / sqrtf(dot(v, v));
    return v * inv;
}
__device__ inline float3 reflect_vec(float3 v, float3 n) {
    return v - 2.0f * dot(v, n) * n;
}

// Snell's law refraction (matches aabb.metal refract_vec)
__device__ inline float3 refract_vec(float3 uv, float3 n, float et) {
    float cos_t = fminf(dot(-uv, n), 1.0f);
    float3 r_out_p = et * (uv + cos_t * n);
    float3 r_out_pl = -sqrtf(fabsf(1.0f - dot(r_out_p, r_out_p))) * n;
    return r_out_p + r_out_pl;
}

__device__ float pcg32_random(uint64_t& state) {
    uint64_t oldstate = state;
    state = oldstate * 6364136223846793005ULL + 1ULL;
    uint32_t x = uint32_t(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t r = uint32_t(oldstate >> 59u);
    return float((x >> r) | (x << ((-r) & 31))) * (1.0f / 4294967296.0f);
}

__device__ float3 random_in_unit_sphere(uint64_t& state) {
    for (int i = 0; i < 10; i++) {
        float3 p = make_float3(pcg32_random(state) * 2.f - 1.f, pcg32_random(state) * 2.f - 1.f, pcg32_random(state) * 2.f - 1.f);
        if (dot(p, p) < 1.0f) return p;
    }
    return make_float3(0, 1, 0);
}

__device__ float3 cosine_sample_hemisphere_stable(uint64_t& state) {
    float r1 = pcg32_random(state);
    float r2 = pcg32_random(state);
    float r = sqrtf(r1);
    float phi = 2.0f * PI_VAL * r2;
    return make_float3(r * cosf(phi), r * sinf(phi), sqrtf(fmaxf(0.0f, 1.0f - r1)));
}

__device__ float schlick_reflectance(float cos, float ri) {
    float r0 = (1.0f - ri) / (1.0f + ri);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf((1.0f - cos), 5.0f);
}

// ---------------------------------------------------------
// 3. Intersection Functions
// ---------------------------------------------------------
__device__ inline bool hit_aabb_check(float3 ro, float3 rd, float3 bmin, float3 bmax, float t_min, float t_max) {
    float3 expanded_min = bmin - make_float3(1e-4f, 1e-4f, 1e-4f);
    float3 expanded_max = bmax + make_float3(1e-4f, 1e-4f, 1e-4f);
    float3 invD = make_float3(1.0f / (rd.x + 1e-9f), 1.0f / (rd.y + 1e-9f), 1.0f / (rd.z + 1e-9f));
    float3 t0 = (expanded_min - ro) * invD;
    float3 t1 = (expanded_max - ro) * invD;
    float ta = fmaxf(t_min, fmaxf(fminf(t0.x, t1.x), fmaxf(fminf(t0.y, t1.y), fminf(t0.z, t1.z))));
    float tb = fminf(t_max, fminf(fmaxf(t0.x, t1.x), fminf(fmaxf(t0.y, t1.y), fmaxf(t0.z, t1.z))));
    return ta <= tb && tb > t_min;
}

__device__ bool hit_triangle_mt_interpolated(float3 ro, float3 rd, SceneTriangle tri, float t_min, float t_max, float &t, float3 &normal) {
    float3 e1 = tri.v1 - tri.v0;
    float3 e2 = tri.v2 - tri.v0;
    float3 h = cross(rd, e2);
    float a = dot(e1, h);
    if (fabsf(a) < 1e-9f) return false;
    float f = 1.0f / a;
    float3 s = ro - tri.v0;
    float u = f * dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;
    float3 q = cross(s, e1);
    float v = f * dot(rd, q);
    if (v < 0.0f || u + v > 1.0f) return false;
    float temp = f * dot(e2, q);
    if (temp < t_min || temp > t_max) return false;
    t = temp;
    float w = 1.0f - u - v;
    float3 interpolated_n = normalize(w * tri.n0 + u * tri.n1 + v * tri.n2);
    normal = (dot(interpolated_n, rd) < 0.0f) ? interpolated_n : -interpolated_n;
    return true;
}

__device__ bool hit_wall_logic_cuda(float3 ro, float3 rd, float3 bmin, float3 bmax, float &t, float3 &n) {
    float3 invD = make_float3(1.0f / (rd.x + 1e-9f), 1.0f / (rd.y + 1e-9f), 1.0f / (rd.z + 1e-9f));
    float3 t0 = (bmin - ro) * invD;
    float3 t1 = (bmax - ro) * invD;
    float ta = fmaxf(fminf(t0.x, t1.x), fmaxf(fminf(t0.y, t1.y), fminf(t0.z, t1.z)));
    float tb = fminf(fmaxf(t0.x, t1.x), fminf(fmaxf(t0.y, t1.y), fmaxf(t0.z, t1.z)));
    if (ta > tb || tb < 0.0f) return false;
    t = (ta < 0.0f) ? tb : ta;
    float3 p = ro + rd * t;
    const float eps = 1e-2f;
    if (fabsf(p.x - bmin.x) < eps) n = make_float3(-1, 0, 0);
    else if (fabsf(p.x - bmax.x) < eps) n = make_float3(1, 0, 0);
    else if (fabsf(p.y - bmin.y) < eps) n = make_float3(0, -1, 0);
    else if (fabsf(p.y - bmax.y) < eps) n = make_float3(0, 1, 0);
    else if (fabsf(p.z - bmin.z) < eps) n = make_float3(0, 0, -1);
    else n = make_float3(0, 0, 1);
    // Face-forward: flip normal so it always points toward the ray origin
    bool front_face = dot(rd, n) < 0.0f;
    n = front_face ? n : make_float3(-n.x, -n.y, -n.z);
    return true;
}

__device__ bool hit_sphere_logic_cuda(float3 center, float radius, float3 ro, float3 rd, float t_min, float t_max, HitRecord &rec, Material m) {
    float3 oc = ro - center;
    float a = dot(rd, rd);
    float b = dot(oc, rd);
    float c = dot(oc, oc) - radius * radius;
    float disc = b * b - a * c;
    if (disc > 0.0f) {
        float temp = (-b - sqrtf(fmaxf(0.0f, disc))) / a;
        if (temp < t_max && temp > t_min) {
            rec.t = temp;
            rec.p = ro + rd * rec.t;
            float3 out_n = (rec.p - center) / radius;
            rec.front_face = dot(rd, out_n) < 0;
            rec.normal = rec.front_face ? out_n : -out_n;
            rec.mat = m;
            rec.uv.y = acosf(fmaxf(-0.999999f, fminf(0.999999f, out_n.y))) / PI_VAL;
            rec.uv.x = (atan2f(out_n.z, out_n.x) + PI_VAL) / (2.f * PI_VAL);
            return true;
        }
    }
    return false;
}

// P2 (2026-12-08): a second, byte-for-byte identical definition of
// base64_decode used to sit here. Two definitions of the same function with
// the same signature at namespace scope is a redefinition error -- this file
// did not compile as committed. The copy near the top of the file is kept.
//
// ---------------------------------------------------------
// Linear intersection (Mode 1-3, no BVH needed)
// ---------------------------------------------------------
#if SCENE_MODE <= 3
__device__ bool hit_scene_linear(float3 ro, float3 rd,
    const DynamicWall* walls, uint32_t wall_count,
    const DynamicSphere* spheres, uint32_t sphere_count,
    float t_min, float t_max,
    HitRecord &rec, int &hit_id, bool &is_s)
{
    bool hit_any = false; float closest = t_max;
    for (uint32_t i = 0; i < wall_count; i++) {
        float tt; float3 nt;
        if (hit_wall_logic_cuda(ro, rd, walls[i].min_p, walls[i].max_p, tt, nt)) {
            if (tt < closest && tt > t_min) {
                closest = tt; rec.t = tt; rec.normal = nt; rec.p = ro + rd * tt;
                rec.mat.albedo = walls[i].color; rec.mat.type = (MaterialType)walls[i].mat_type;
                hit_id = (int)i; is_s = false; hit_any = true;
            }
        }
    }
#if SCENE_MODE >= 2
    for (uint32_t i = 0; i < sphere_count; i++) {
        Material ms = {spheres[i].albedo, 0.05f, 1.5f, (MaterialType)spheres[i].mat_type};
        HitRecord tmp;
        if (hit_sphere_logic_cuda(spheres[i].center, spheres[i].radius, ro, rd, t_min, closest, tmp, ms)) {
            closest = tmp.t; rec = tmp; hit_id = (int)i; is_s = true; hit_any = true;
        }
    }
#endif
    return hit_any;
}
#endif

__device__ bool hit_scene_bvh(float3 ro, float3 rd, const BVHNode* nodes, const BVHPrimitive* prims, 
                             const DynamicWall* walls, const DynamicSphere* spheres, const SceneTriangle* tris,
                             float t_min, float t_max, HitRecord &rec, int &hit_id, bool &is_s, bool &is_t) {
    int stack[256];
    int ptr = 0;
    stack[ptr++] = 0;
    bool hit_anything = false;
    float closest = t_max;
    int iterations = 0;
    while (ptr > 0 && iterations < 40000) {
        iterations++;
        int curr = stack[--ptr];
        const BVHNode &node = nodes[curr];
        if (!hit_aabb_check(ro, rd, make_float3(node.min_and_left.x, node.min_and_left.y, node.min_and_left.z), 
                                    make_float3(node.max_and_right.x, node.max_and_right.y, node.max_and_right.z), t_min, closest)) continue;
        int left_val = __float_as_int(node.min_and_left.w);
        if (left_val < 0) {
            int start = abs(left_val) - 1;
            int count = __float_as_int(node.max_and_right.w);
            for (int i = 0; i < count; i++) {
                const BVHPrimitive &p = prims[start + i];
                if (p.type == 0) { // Wall (all modes)
                    float tt; float3 nt; const DynamicWall &w = walls[p.index];
                    if (hit_wall_logic_cuda(ro, rd, w.min_p, w.max_p, tt, nt)) {
                        if (tt < closest && tt > t_min) {
                            closest = tt; rec.t = tt; rec.normal = nt; rec.p = ro + rd * tt;
                            rec.mat.albedo = w.color; rec.mat.type = (MaterialType)w.mat_type;
                            hit_id = (int)p.index; is_s = false; is_t = false; hit_anything = true;
                        }
                    }
                }
#if SCENE_MODE >= 2
                else if (p.type == 1) { // Sphere (Mode 2+)
                    const DynamicSphere &s = spheres[p.index];
                    Material ms = {s.albedo, 0.05f, 1.5f, (MaterialType)s.mat_type};
                    if (hit_sphere_logic_cuda(s.center, s.radius, ro, rd, t_min, closest, rec, ms)) {
                        closest = rec.t; hit_id = (int)p.index; is_s = true; is_t = false; hit_anything = true;
                    }
                }
#endif
#if SCENE_MODE >= 4
                else if (p.type == 2) { // Horse triangle (Mode 4)
                    float tt; float3 nt;
                    if (hit_triangle_mt_interpolated(ro, rd, tris[p.index], t_min, closest, tt, nt)) {
                        closest = tt; rec.t = tt; rec.normal = nt; rec.p = ro + rd * tt;
                        rec.mat.type = METAL; rec.mat.albedo = make_float3(1.0f, 0.7f, 0.3f);
                        rec.uv = make_float2(0.2f, 0.15f); hit_id = (int)p.index; is_s = false; is_t = true; hit_anything = true;
                    }
                }
#endif
            }
        } else {
            stack[ptr++] = __float_as_int(node.max_and_right.w);
            stack[ptr++] = left_val;
        }
    }
    return hit_anything;
}

// ---------------------------------------------------------
// 4. Render Kernel (Monte Carlo path tracing with NEE)
// ---------------------------------------------------------
__global__ void render_kernel_horse(float3* output, int tx, int ty, uint64_t seed, float3* d_earth, char* scene_buffer,
                                  BVHNode* d_nodes, BVHPrimitive* d_prims, SceneTriangle* d_tris, RenderUniforms u_uni) {
    int lx = threadIdx.x + blockIdx.x * blockDim.x;
    int ly = threadIdx.y + blockIdx.y * blockDim.y;
    if (lx >= RENDER_SIZE || ly >= RENDER_SIZE) return;
    int gx = tx + lx - PADDING;
    int gy = ty + ly - PADDING;
    if (gx < 0 || gy < 0 || gx >= WIDTH || gy >= HEIGHT) return;

    uint64_t state = seed + (uint64_t)(gy * WIDTH + gx);
    // A-6: the three sections of the scene buffer used to be located with the
    // struct sizes written out as literals. These are the dangerous ones -- a
    // wrong value here raises no error, it just builds a buffer whose sections
    // start at the wrong offsets and renders a wrong picture. The asserts above
    // are what keep the sizeof values honest.
    SceneHeader* h = (SceneHeader*)scene_buffer;
    const DynamicWall* walls = (DynamicWall*)(scene_buffer + sizeof(SceneHeader));
    const DynamicSphere* spheres = (DynamicSphere*)(scene_buffer + sizeof(SceneHeader)
                                                    + h->wall_count * sizeof(DynamicWall));

    float3 pixel_col = make_float3(0, 0, 0);
    // 2026-12-08: was 10240, lowered to 2048 to match aabb.metal and
    // cornell_win.cu so the three ends are doing the same amount of work per
    // tile. THIS CHANGES THE OUTPUT IMAGE -- sample count sets the noise.
    //
    // 2026-12-09: raised to 10240 for a three-worker run
    // (Metal + GTX 1060 + Jetson Orin Nano). THREE FILES HOLD THIS NUMBER --
    // aabb.metal, cornell_win.cu and cornell_jetson.cu -- and all three must
    // carry the same value. A mismatch does NOT look like an error: SPP
    // changes the variance, not the mean, so one worker's tiles simply come
    // out noisier than the others'. That is a patchwork of noise LEVELS, and
    // it lands in the same image ch8 spends its length explaining the
    // seamlessness of.
    //
    // Cost is linear: 5x the samples is 5x the per-tile render time. At 2048
    // this kernel is one launch of a few seconds; at 10240 it is one launch of
    // tens of seconds. On Windows that single launch must stay under the WDDM
    // TDR limit (default 2 s, so this box already has it raised).
    //
    // So this is back to the value this port shipped with, the difference
    // being that the other two ends now follow it instead of diverging.
    const int SPP = 2048;

    for (int s = 0; s < SPP; s++) {
        float u_coord = (float(gx) + pcg32_random(state)) / float(WIDTH);
        float v_coord = (float(gy) + pcg32_random(state)) / float(HEIGHT);
        float3 ray_orig = u_uni.eye;
        float3 ray_dir = normalize(u_uni.llc + u_coord * u_uni.hor + v_coord * u_uni.ver - u_uni.eye);
        float3 throughput = make_float3(1, 1, 1);
        float3 accumulated = make_float3(0, 0, 0);

        // B-1 Declared and updated unconditionally; only the test in the
        // EMISSIVE branch is behind NEE_DOUBLE_COUNT_FIX. That keeps the
        // material branches free of preprocessor directives, and with the
        // switch at 0 the compiler drops the variable entirely. Seeded true
        // because at b = 0 the camera ray has done no NEE, so looking straight
        // at the light must still count.
        bool prev_was_specular = true;

        // 2026-12-08: was 10. Matches Metal's bounce limit. Russian roulette
        // kills most paths well before either limit, so the visible difference
        // is small -- but it is not zero, and it changes the output image.
        for (int b = 0; b < 6; b++) {
            HitRecord rec; int hit_id; bool is_s, is_t;
#if SCENE_MODE < 4
            (void)is_t;   // only the BVH path (Mode 4) ever writes this
#endif
#if SCENE_MODE >= 4
            if (!hit_scene_bvh(ray_orig, ray_dir, d_nodes, d_prims, walls, spheres, d_tris, 0.001f, 1e20f, rec, hit_id, is_s, is_t)) break;
#else
            if (!hit_scene_linear(ray_orig, ray_dir, walls, h->wall_count, spheres, h->sphere_count, 0.001f, 1e20f, rec, hit_id, is_s)) break;
#endif

#if SCENE_MODE >= 2
            // 2026-12-08: the && d_earth guard is what cornell_win.cu already
            // has. /tmp/earth_map.raw is loaded best-effort in main(); if it is
            // missing, d_ea stays null and this lookup dereferences it. Mode 1
            // never reaches here, so the crash only appears in Mode 2 and 3.
            if (is_s && hit_id == 0 && d_earth) {
                float su = rec.uv.x + 0.5f;
                su -= floorf(su);
                int um = fminf(fmaxf(int(su * 1024.0f), 0), 1023);
                int vm = fminf(fmaxf(int(rec.uv.y * 512.0f), 0), 511);
                float3 ec = d_earth[vm * 1024 + um];
                float lum = dot(ec, make_float3(0.299f, 0.587f, 0.114f));
                if (lum <= 0.12f && ec.y <= ec.z) {
                    ec.z = powf(ec.z, 0.5f); ec.x *= 0.4f; ec.y *= 0.6f;
                } else {
                    ec.x = powf(ec.x, 0.85f); ec.y = powf(ec.y, 0.85f);
                }
                rec.mat.albedo = ec; accumulated += throughput * rec.mat.albedo * 0.4f;
            }
#endif
#if SCENE_MODE >= 4
            if (is_t) accumulated += throughput * make_float3(rec.uv.x, rec.uv.y, 0.05f);
#endif

            if (rec.mat.type == EMISSIVE) {
#if NEE_DOUBLE_COUNT_FIX
                // B-1: skip it if the previous bounce was diffuse -- that bounce
                // already collected this emitter through NEE.
                if (prev_was_specular) {
                    accumulated += throughput * rec.mat.albedo;
                }
#else
                accumulated += throughput * rec.mat.albedo;
#endif
                break;
            }
            
            if (rec.mat.type == METAL) {
                float3 unit_d = normalize(ray_dir);
                float ct = fminf(dot(-unit_d, rec.normal), 1.0f);
                float3 fresnel = rec.mat.albedo + (make_float3(1, 1, 1) - rec.mat.albedo) * powf(1.f - ct, 5.f);
                ray_dir = normalize(reflect_vec(unit_d, rec.normal) + 0.01f * random_in_unit_sphere(state));
                ray_orig = rec.p + rec.normal * 0.001f; throughput *= fresnel;
            } else if (rec.mat.type == DIELECTRIC) {
                float rr = rec.front_face ? (1.f/rec.mat.ref_idx) : rec.mat.ref_idx;
                float3 ud = normalize(ray_dir); float ct = fminf(dot(-ud, rec.normal), 1.0f);
                if (rr * sqrtf(fmaxf(0.f, 1.f - ct*ct)) > 1.f || schlick_reflectance(ct, rr) > pcg32_random(state)) ray_dir = reflect_vec(ud, rec.normal);
                else {
                    ray_dir = refract_vec(ud, rec.normal, rr);
                    if (!rec.front_face) {
                        float3 ab = {0.4f, 0.15f, 0.0f};
                        throughput.x *= expf(-ab.x*0.02f*rec.t); throughput.y *= expf(-ab.y*0.02f*rec.t);
                    }
                }
                ray_orig = rec.p + (rec.front_face ? -rec.normal : rec.normal) * 0.001f;
                if (rec.front_face) throughput *= (make_float3(0.5,0.5,0.5) + rec.mat.albedo * 0.5f);
            } else {
                float r1 = pcg32_random(state); float r2 = pcg32_random(state);
                float3 lp = area_light_corner + area_light_edge1 * r1 + area_light_edge2 * r2;
                float3 to_l = lp - rec.p; float d2 = dot(to_l, to_l); float dist = sqrtf(d2); float3 ld = normalize(to_l);
                HitRecord sr; int sid; bool ss, st;
#if SCENE_MODE < 4
                (void)st;   // only the BVH path (Mode 4) ever writes this
#endif
#if SCENE_MODE >= 4
                bool shadow_clear = !hit_scene_bvh(rec.p + rec.normal*0.001f, ld, d_nodes, d_prims, walls, spheres, d_tris, 0.001f, dist-0.001f, sr, sid, ss, st);
#else
                bool shadow_clear = !hit_scene_linear(rec.p + rec.normal*0.001f, ld, walls, h->wall_count, spheres, h->sphere_count, 0.001f, dist-0.001f, sr, sid, ss);
#endif
                if (shadow_clear) {
                    float ndl = fmaxf(0.0f, dot(rec.normal, ld)); float lndl = fmaxf(0.0f, dot(area_light_normal, -ld));
                    if (ndl > 0 && lndl > 0) accumulated += throughput * make_float3(20,20,20) * (rec.mat.albedo / PI_VAL) * (ndl * lndl * area_light_area / d2);
                }
                float3 local = cosine_sample_hemisphere_stable(state); float3 w = rec.normal;
                float3 uv_v = normalize(cross(fabsf(w.x)>0.1f?make_float3(0,1,0):make_float3(1,0,0), w)); float3 vv_v = cross(w, uv_v);
                ray_dir = normalize(uv_v*local.x + vv_v*local.y + w*local.z);
                ray_orig = rec.p + rec.normal * 0.001f; throughput *= rec.mat.albedo;
                float p_rr = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
                if (p_rr < 0.0001f || pcg32_random(state) > p_rr) break;
                throughput *= (1.f / fmaxf(0.0001f, p_rr));
            }

            // B-1 One line for all three materials, placed after the if/else
            // chain. NEE lives only in the Lambertian branch, so "was the
            // previous bounce specular" is exactly "was it not Lambertian".
            // EMISSIVE never reaches here (it breaks above), and a path killed
            // by Russian roulette does not need the flag.
            prev_was_specular = (rec.mat.type == METAL || rec.mat.type == DIELECTRIC);
        }
#if !NEE_DOUBLE_COUNT_FIX
        // F2 (2026-12-08): with the switch off, the only READ of this flag is
        // compiled out, so the variable is assigned and never used and the
        // build warns. One directive here, away from the material branches,
        // keeps the default build warning-clean without making those branches
        // conditional.
        (void)prev_was_specular;
#endif
        pixel_col += accumulated;
    }
    output[ly * RENDER_SIZE + lx] = pixel_col / float(SPP);
}

// ---------------------------------------------------------
// 5. Scene Download and GPU Upload (Mode 4)
// ---------------------------------------------------------
// A-9 (2026-12-08, the Jetson counterpart of the Windows change)
//
// The Windows worker's version of this function had a comment that said curl
// while the code ran wget, and the failure message named the wrong program.
// Here the program is right, but three other things were missing.
//
// 1. The download target is an ABSOLUTE path (/tmp/cuda_scene.bin), unlike the
//    Windows worker which writes into the current working directory. That is
//    the better choice and it is deliberate: it does not matter whether the
//    binary was started from the project directory, from a systemd unit or
//    over ssh. Keep it absolute.
// 2. wget is not guaranteed on a minimal L4T image. If it is missing, system()
//    returns 127 (sh: command not found) and the old message said only
//    "Scene download failed".
// 3. wget can exit 0 and still leave nothing useful behind -- a 0-byte file,
//    or an HTML error page from a proxy. The reader below would then parse a
//    truncated header and upload a garbage scene to the GPU, which shows up
//    much later as a wrong picture rather than as a download error.
void downloadAndLoadScene(const std::string& url, void** d_sc, void** d_no, void** d_pr, void** d_tr) {
    const char* kScenePath = "/tmp/cuda_scene.bin";
    // D-6 (2026-12-09). wget used to run with no bounds at all. Its defaults
    // are --tries=20 and no explicit timeout, so each connect attempt waits for
    // the kernel's SYN retransmissions to run out (~130 s on Linux) before the
    // next try. Against a DROPped port that is roughly 43 minutes, during which
    // this worker is single-threaded and stuck inside system(): it never gets
    // back to recv(), never sees the task the server pushed, and never reaches
    // the refuse-and-disconnect path further down. The server sees a healthy
    // socket that answers nothing -- the third failure mode -- and recovers
    // only via speculative re-dispatch. Measured 2026-12-09: the whole render
    // finished while wget was still waiting.
    //
    // So these three flags are not tidiness. Without them D-1 below cannot
    // fire at all, because the worker never gets back to the task loop to
    // refuse anything. They cap the worst case at about 45 s. A 12.6 MB scene
    // over LAN normally takes about a second, so there is a lot of headroom.
    std::string cmd = std::string("wget -q --connect-timeout=10 --read-timeout=30 "
                                  "--tries=3 -O ") + kScenePath + " " + url;

    // TEST HOOK -- deliberately kept, not dead code. Swapping the line above
    // for this one points the download at a local server instead of the real
    // one, which is how the T6 and T7 cases were run on 2026-12-09:
    //
    //   mkdir -p /tmp/badassets && cd /tmp/badassets
    //   head -c 16 /dev/urandom > horse_scene.bin          # T6: truncated
    //   python3 -c "open('horse_scene.bin','w').write('<html>...')"   # T7: error page
    //   python3 -m http.server 8091 --directory /tmp/badassets &
    //
    // It has to be done this way: corrupting /tmp/rt_assets/horse_scene.bin on
    // the server does not work, because workerDidConnect: rebuilds that file
    // every time a worker connects, immediately before telling it to download.
    //
    // std::string cmd = std::string("wget -q --connect-timeout=10 --read-timeout=30 "
    //                               "--tries=3 -O ") + kScenePath
    //                 + " http://127.0.0.1:8091/horse_scene.bin";
    std::cout << "[Jetson] Downloading scene: " << url << std::endl;
    std::cout << "[Jetson] Command: " << cmd << std::endl;

    int ret = system(cmd.c_str());
    if (ret != 0) {
        // D-2 (2026-12-09). This used to print the raw value of system(). On
        // Windows that IS the child's exit code, which is why cornell_win.cu
        // prints it directly and compares it against 9009. On POSIX system()
        // returns a wait status and the exit code sits in the high 8 bits.
        // A blocked HTTP port made wget exit 4 and this line printed
        // "exit code=1024" -- a number wget can never return. The answer was
        // inside the value; the code simply did not decode it.
        if (ret == -1) {
            std::cerr << "[Jetson] Download FAILED: could not start a shell at all."
                      << std::endl;
        } else if (WIFSIGNALED(ret)) {
            std::cerr << "[Jetson] Download FAILED: wget was killed by signal "
                      << WTERMSIG(ret) << "." << std::endl;
            std::cerr << "[Jetson] Signal 2 is Ctrl+C. It goes to the whole"
                      << " foreground process group, so wget gets it too."
                      << std::endl;
        } else {
            int code = WEXITSTATUS(ret);
            std::cerr << "[Jetson] Download FAILED: wget exit code " << code
                      << " (raw system() status " << ret << ")." << std::endl;
            if (code == 1) {
                std::cerr << "[Jetson] 1 = generic error." << std::endl;
            } else if (code == 3) {
                std::cerr << "[Jetson] 3 = file I/O error writing " << kScenePath
                          << "." << std::endl;
            } else if (code == 4) {
                std::cerr << "[Jetson] 4 = network failure: host unreachable,"
                          << " port 8090 blocked, or the address is wrong."
                          << std::endl;
            } else if (code == 8) {
                std::cerr << "[Jetson] 8 = the server replied with an error"
                          << " status. 404 means the file is not in the asset"
                          << " directory." << std::endl;
            } else if (code == 127) {
                std::cerr << "[Jetson] 127 means wget was not found. It is not"
                          << " part of a minimal L4T image -- install it"
                          << " (apt install wget) or switch this command to"
                          << " curl -L -o." << std::endl;
            }
        }
        std::cerr << "[Jetson] The URL that actually failed is the one on the"
                  << " Command line above: " << url << std::endl;
        return;
    }

    std::streamoff got = -1;   // D-5: needed again below, so hoist it out
    {
        std::ifstream probe(kScenePath, std::ios::binary | std::ios::ate);
        // F1 (2026-12-08): both arms must have the SAME type. tellg() returns
        // std::streampos (fpos<mbstate_t>); that and int each convert to the
        // other, so the conditional operator has no unique common type and gcc
        // rejects it. MSVC accepts it, which is why cornell_win.cu carries the
        // same line and still builds on Windows -- the Jetson toolchain is gcc.
        got = probe ? (std::streamoff)probe.tellg()
                    : (std::streamoff)-1;
        if (got < (std::streamoff)sizeof(SceneHeader)) {
            std::cerr << "[Jetson] Download reported success but " << kScenePath
                      << " is " << got << " bytes (need at least "
                      << sizeof(SceneHeader) << ")." << std::endl;
            return;
        }
        std::cout << "[Jetson] " << kScenePath << " is " << got << " bytes." << std::endl;
    }

    std::ifstream f(kScenePath, std::ios::binary);
    if (!f) {
        std::cerr << "[Jetson] Cannot open " << kScenePath << std::endl;
        return;
    }

    SceneHeader h;
    f.read((char*)&h, sizeof(SceneHeader));

    // A-6: these were 32 / 48 / 32 / 32 / 16 / 72 written out as literals.
    size_t b = sizeof(SceneHeader) + h.wall_count   * sizeof(DynamicWall)
                                   + h.sphere_count * sizeof(DynamicSphere);
    size_t n = h.bvh_node_count      * sizeof(BVHNode);
    size_t p = h.bvh_primitive_count * sizeof(BVHPrimitive);
    size_t t = h.triangle_count      * sizeof(SceneTriangle);

    // D-5 (2026-12-09). The header's own counts must account for the whole
    // file, byte for byte. Nothing checked them until now: the size test above
    // only rejects a file SMALLER than the header, so a proxy error page or a
    // truncated transfer that clears that bar would have its first bytes
    // reinterpreted as counts. Those are ASCII text read as uint32, so they
    // come out in the billions and the allocation below either throws or reads
    // past the data. This is exactly the hole the comment at the top of this
    // function warned about and did not close.
    if (b + n + p + t != (size_t)got) {
        std::cerr << "[Jetson] Scene header does not match the file: the"
                  << " header describes " << (b + n + p + t) << " bytes but "
                  << kScenePath << " is " << got << " bytes." << std::endl;
        std::cerr << "[Jetson] The download returned something that is not a"
                  << " scene -- a proxy or server error page, or a truncated"
                  << " transfer." << std::endl;
        return;
    }

    std::vector<char> dat(b + n + p + t);
    f.seekg(0);
    f.read(dat.data(), dat.size());

    // F3 (2026-12-08): these were one-liners of the form
    //     if (*d_sc) cudaFree(*d_sc); cudaMalloc(...); cudaMemcpy(...);
    // Only the cudaFree is guarded; the two calls after the semicolon always
    // run. That is the intent, but it reads as if all three were conditional,
    // and gcc says so (-Wmisleading-indentation). Braces, same behaviour.
    if (*d_sc) { cudaFree(*d_sc); }
    cudaMalloc(d_sc, b);
    cudaMemcpy(*d_sc, dat.data(), b, cudaMemcpyHostToDevice);

    if (*d_no) { cudaFree(*d_no); }
    cudaMalloc(d_no, n);
    cudaMemcpy(*d_no, dat.data() + b, n, cudaMemcpyHostToDevice);

    if (*d_pr) { cudaFree(*d_pr); }
    cudaMalloc(d_pr, p);
    cudaMemcpy(*d_pr, dat.data() + b + n, p, cudaMemcpyHostToDevice);

    if (*d_tr) { cudaFree(*d_tr); }
    cudaMalloc(d_tr, t);
    cudaMemcpy(*d_tr, dat.data() + b + n + p, t, cudaMemcpyHostToDevice);
    std::cout << "[Jetson] Triangle count: " << h.triangle_count << std::endl;
    // D-4 (2026-12-09): one line that is easy to grep for. Until 2026-12-09 the
    // only signal that the scene had loaded was the ABSENCE of an error, and an
    // absence is not something anyone notices.
    std::cout << "[Jetson] SCENE READY" << std::endl;
}

int main() {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    addr.sin_family = AF_INET;
    addr.sin_port = htons(SERVER_PORT);
    inet_pton(AF_INET, SERVER_IP, &addr.sin_addr);
    std::cout << "[Jetson] Connecting to master..." << std::endl;
    while (connect(sock, (struct sockaddr *)&addr, sizeof(addr)) < 0) { sleep(2); }

    void *d_sc = nullptr, *d_no = nullptr, *d_pr = nullptr, *d_tr = nullptr;
    float3 *d_out = nullptr, *d_ea = nullptr;
    cudaMalloc(&d_out, RENDER_SIZE * RENDER_SIZE * sizeof(float3));

#if SCENE_MODE >= 2
    // Mode 2+: load earth texture
    std::ifstream f_tex("/tmp/earth_map.raw", std::ios::binary);
    if (f_tex) {
        std::vector<float3> h_e(1024 * 512);
        f_tex.read((char*)h_e.data(), 1024 * 512 * sizeof(float3));
        cudaMalloc(&d_ea, 1024 * 512 * sizeof(float3));
        cudaMemcpy(d_ea, h_e.data(), 1024 * 512 * sizeof(float3), cudaMemcpyHostToDevice);
        std::cout << "[Jetson] Earth texture loaded." << std::endl;
    }
#endif

    // Get local IP for stats
    char localIP[64] = "Unknown";
    {
        char hostname[256];
        if (gethostname(hostname, sizeof(hostname)) == 0) {
            struct addrinfo hints = {}, *res;
            hints.ai_family = AF_INET;
            if (getaddrinfo(hostname, nullptr, &hints, &res) == 0) {
                sockaddr_in* addr = (sockaddr_in*)res->ai_addr;
                inet_ntop(AF_INET, &addr->sin_addr, localIP, sizeof(localIP));
                freeaddrinfo(res);
            }
        }
    }
    std::cout << "[Jetson] Worker IP: " << localIP << std::endl;

    int total_tasks = 0; float total_time = 0.0f; std::vector<char> buf; char tmp[65536];

    // D-1 (2026-12-09). Set when a task arrives that this worker cannot do
    // because the scene was never loaded. See the !ready branch below for why
    // that is fatal rather than something to paper over.
    bool scene_fatal = false;

    while (true) {
        int n = recv(sock, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        buf.insert(buf.end(), tmp, tmp + n);
        while (buf.size() >= sizeof(BinaryHeader)) {
            BinaryHeader h_raw; memcpy(&h_raw, buf.data(), sizeof(BinaryHeader));
            uint32_t magic = ntohl(h_raw.magic), typ = ntohl(h_raw.msgType), len = ntohl(h_raw.payloadLen);
            if (magic != 0x52544353) { buf.erase(buf.begin()); continue; }
            if (buf.size() < sizeof(BinaryHeader) + len) break;
            std::string payload(buf.data() + sizeof(BinaryHeader), len);
            if (typ == 1) {
                Json::Value root; Json::Reader().parse(payload, root);
                Json::Value body = root["body"];
                std::string cmd = body.get("command", "").asString();
                std::cout << "[DEBUG] typ=1 cmd=" << cmd << std::endl;
#if SCENE_MODE >= 4
                if (cmd == "SYNC_SCENE_HTTP")
                    downloadAndLoadScene(body["url"].asString(), &d_sc, &d_no, &d_pr, &d_tr);
#else
                // Mode 1-3: receive SYNC_SCENE, decode scene_data to GPU
                if (cmd == "SYNC_SCENE") {
                    std::string b64 = body["scene_data"].asString();
                    std::cout << "[DEBUG] SYNC_SCENE: b64 length=" << b64.size() << std::endl;
                    std::vector<uint8_t> raw = base64_decode(b64);
                    std::cout << "[DEBUG] SYNC_SCENE: raw size=" << raw.size() << std::endl;
                    if (!raw.empty()) {
                        const char* ptr = (const char*)raw.data();
                        // A-6: an anonymous struct used to be declared here that
                        // duplicated SceneHeader field for field under different
                        // names (tri_count, node_count, prim_count, pad). Two
                        // declarations of one wire format is one too many, and
                        // the duplicate was not covered by the asserts above --
                        // so it could have drifted silently. Use the real one.
                        SceneHeader hdr;
                        memcpy(&hdr, ptr, sizeof(SceneHeader));
                        std::cout << "[Jetson] SYNC_SCENE hdr: walls=" << hdr.wall_count
                                  << " spheres=" << hdr.sphere_count
                                  << " nodes=" << hdr.bvh_node_count
                                  << " prims=" << hdr.bvh_primitive_count << std::endl;

                        size_t base_size  = sizeof(SceneHeader)
                                          + hdr.wall_count   * sizeof(DynamicWall)
                                          + hdr.sphere_count * sizeof(DynamicSphere);
                        size_t nodes_size = hdr.bvh_node_count      * sizeof(BVHNode);
                        size_t prims_size = hdr.bvh_primitive_count * sizeof(BVHPrimitive);

                        if (d_sc) cudaFree(d_sc);
                        cudaMalloc(&d_sc, base_size);
                        cudaMemcpy(d_sc, ptr, base_size, cudaMemcpyHostToDevice);

                        if (d_no) cudaFree(d_no);
                        cudaMalloc(&d_no, nodes_size > 0 ? nodes_size : 1);
                        if (nodes_size > 0)
                            cudaMemcpy(d_no, ptr + base_size, nodes_size, cudaMemcpyHostToDevice);

                        if (d_pr) cudaFree(d_pr);
                        cudaMalloc(&d_pr, prims_size > 0 ? prims_size : 1);
                        if (prims_size > 0)
                            cudaMemcpy(d_pr, ptr + base_size + nodes_size, prims_size, cudaMemcpyHostToDevice);

                        std::cout << "[Jetson] SYNC_SCENE OK: walls=" << hdr.wall_count
                                  << " total=" << raw.size() << " bytes" << std::endl;
                    }
                }
#endif
            } else if (typ == 2) {
                Json::Value root; Json::Reader().parse(payload, root);
                Json::Value body = root["body"];
                int tid = body["task_id"].asInt();
                std::cout << "[DEBUG] typ=2 task_id=" << tid << std::endl;

#if SCENE_MODE >= 4
                bool ready = (d_tr != nullptr);
#else
                bool ready = (d_sc != nullptr && d_no != nullptr && d_pr != nullptr);
                std::cout << "[DEBUG] ready=" << ready << " d_sc=" << d_sc
                          << " d_no=" << d_no << " d_pr=" << d_pr << std::endl;
#endif
                if (!ready) {
                    // D-1 (2026-12-09). The old code sent a full-size buffer of
                    // zeros here. That buffer cannot be told apart from a tile
                    // that is legitimately black: same length, same contents,
                    // and -- measured on 2026-12-09 -- even the same wall time
                    // as a real blank tile (0.008-0.213 s either way). So the
                    // server marked the tile complete, dropped it from the
                    // pending pool, and speculative re-dispatch could never fire
                    // for it because it was already "done".
                    //
                    // One reproduction reported 48/48 complete in 10.07 s with
                    // 46 of the 48 tiles black. Every self-check passed: tile
                    // count, per-worker totals, the summary table, the denoise
                    // pass, the saved PNG. Only the picture was wrong.
                    //
                    // The result channel has no way to say "I cannot do this",
                    // so do not answer at all -- disconnect. The server already
                    // handles a worker that drops while holding a task: it logs
                    // "Worker disconnected holding task N -- returned to pending"
                    // and another worker picks the tile up. That path was
                    // exercised four times in a single render on 2026-12-09 and
                    // recovered every time.
                    std::cerr << "\n[Jetson] FATAL: task " << tid << " arrived but"
                              << " the scene was never loaded." << std::endl;
                    std::cerr << "[Jetson] Refusing to return an all-zero tile:"
                              << " the server would record it as success."
                              << std::endl;
                    std::cerr << "[Jetson] Disconnecting so the server can give"
                              << " this task to another worker." << std::endl;
                    std::cerr << "[Jetson] Fix the scene download first (see the"
                              << " download messages above), then restart."
                              << std::endl;
                    scene_fatal = true;
                    break;
                } else {
                    RenderUniforms u; Json::Value un = body["uniforms"];
                    u.eye = {un["eye"][0].asFloat(), un["eye"][1].asFloat(), un["eye"][2].asFloat()};
                    u.llc = {un["llc"][0].asFloat(), un["llc"][1].asFloat(), un["llc"][2].asFloat()};
                    u.hor = {un["horiz"][0].asFloat(), un["horiz"][1].asFloat(), un["horiz"][2].asFloat()};
                    u.ver = {un["vert"][0].asFloat(), un["vert"][1].asFloat(), un["vert"][2].asFloat()};
                    std::cout << "Tile " << tid << " start:" << std::endl;
                    auto t1 = std::chrono::high_resolution_clock::now();
                    render_kernel_horse<<<dim3(8,8), dim3(16,16)>>>(d_out, body["tile"]["x"].asInt(), body["tile"]["y"].asInt(), body["random_seed"].asUInt64(), d_ea, (char*)d_sc, (BVHNode*)d_no, (BVHPrimitive*)d_pr, (SceneTriangle*)d_tr, u);
                    cudaDeviceSynchronize();
                    auto t2 = std::chrono::high_resolution_clock::now();
                    float dur = std::chrono::duration<float>(t2 - t1).count(); total_time += dur; total_tasks++;
                    std::cout << "[Stats] Tile " << std::setw(2) << tid
                              << " | Worker [" << localIP << "]"
                              << " | " << std::fixed << std::setprecision(3) << dur << " s" << std::endl;
                    std::vector<float3> h_out(RENDER_SIZE * RENDER_SIZE);
                    cudaMemcpy(h_out.data(), d_out,
                               RENDER_SIZE * RENDER_SIZE * sizeof(float3),
                               cudaMemcpyDeviceToHost);
                    send(sock, h_out.data(),
                         RENDER_SIZE * RENDER_SIZE * sizeof(float3), 0);
                }
            }
            buf.erase(buf.begin(), buf.begin() + sizeof(BinaryHeader) + len);
        }
        if (scene_fatal) break;   // D-1: leave the recv loop, then close below
    }

    std::cout << "\n================ WORKER REPORT ================" << std::endl;
    std::cout << " Worker IP    : " << localIP << std::endl;
    std::cout << " Total tiles  : " << total_tasks << std::endl;
    std::cout << " Total time   : " << std::fixed << std::setprecision(2) << total_time << " s" << std::endl;
    if (total_tasks > 0)
        std::cout << " Avg per tile : " << std::fixed << std::setprecision(3)
                  << (total_time / total_tasks) << " s" << std::endl;
    std::cout << "================================================" << std::endl;

    // D-3 (2026-12-09): cornell_win.cu has always freed its device buffers and
    // closed the socket here; this port did neither. Process exit would release
    // both anyway, but closing the socket explicitly is what makes the server
    // see the disconnect promptly on the scene_fatal path above.
    if (d_out) cudaFree(d_out);
    if (d_ea)  cudaFree(d_ea);
    if (d_sc)  cudaFree(d_sc);
    if (d_no)  cudaFree(d_no);
    if (d_pr)  cudaFree(d_pr);
    if (d_tr)  cudaFree(d_tr);
    close(sock);

    if (scene_fatal) {
        std::cerr << "[Jetson] Exiting 1: refused to render without a scene."
                  << std::endl;
        return 1;
    }
    return 0;
}
