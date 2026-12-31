// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

#ifndef _WINSOCK_DEPRECATED_NO_WARNINGS
#define _WINSOCK_DEPRECATED_NO_WARNINGS
#endif

#define NOMINMAX 

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <cstring>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <cstddef>   // A-10 (2026-12-03): offsetof

#include <cuda_runtime.h>
#include <curand_kernel.h>

// Windows nlohmann/json
#include "json.hpp" 
using json = nlohmann::json;

#pragma comment(lib, "ws2_32.lib")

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
// B-1 / D16 (2026-12-03) NEE + BSDF double counting -- compile switch.
// This is the CUDA side of the switch added to aabb.metal on 2026-12-01.
// Same four points, same default. See that file for the full rationale.
//
// 0 = ship behaviour (DEFAULT, do not change without re-rendering the book).
//     An EMISSIVE hit is always accumulated, even on a bounce that already
//     sampled the light directly through NEE. The same direct light is
//     therefore counted twice and the estimate is about 2x the true value.
// 1 = the textbook fix: only accumulate the emitter when the previous bounce
//     was specular. Specular materials do not do NEE, so their emitter hits
//     SHOULD count; a diffuse bounce already did NEE, so its hit should not.
//
// Switching to 1 makes the image DARKER, and only in the directly lit areas --
// colour bleeding (indirect) is unchanged. Le = (20,20,20) was hand-tuned and
// very likely already absorbs the doubling, so matching the old brightness
// would mean raising Le. That is a separate decision; do not do both at once
// or the two effects cannot be told apart.
//
// ★ aabb.metal, cornell_win.cu and cornell_jetson.cu MUST BE FLIPPED
// TOGETHER. A mixed render would have one end counting the light twice and
// the other not -- visible as a brightness step along the tile boundaries
// between the two workers, which is exactly the artifact ch8 spends its
// length explaining the ABSENCE of.
//
// Unlike SCENE_MODE, this switch is deliberately NOT mirrored in the host
// files. It only affects the accumulation in the kernel.
// ---------------------------------------------------------
#define NEE_DOUBLE_COUNT_FIX 0

// ---------------------------------------------------------
// TEST-ONLY (2026-12-03): fault injection for the server's A-14 path.
//
// Build with -DFAULT_INJECT_HOLD_MS=30000 to make this worker render a tile
// normally and then sit on the result instead of sending it.
//
// WHY A SLEEP AND NOT A DISCONNECT. The 2026-12-03 disconnect tests covered
// the two failures a server CAN detect:
//   kill this process   -> Windows sends RST -> server's A-12 sees an event
//   switch off Wi-Fi    -> nothing is sent   -> server's A-13 keepalive times
//                                               out in about 11 s
// Neither of those exercises A-14 (speculative re-dispatch), because both put
// the tile back in the pending pool long before the pool can empty.
//
// A sleep is different. While this thread sleeps the Windows KERNEL keeps
// answering the server's keepalive probes, so the connection looks perfectly
// healthy from the other end: no stream event, no timeout. The tile is simply
// never returned. That is the one failure neither A-12 nor A-13 can see, and
// the only thing that recovers it is A-14 handing the tile to another worker
// once the pending pool runs dry.
//
// Keep the value an INTEGER: the guard at the use site is a preprocessor #if,
// and the C preprocessor cannot evaluate a floating-point constant.
//
// Leave undefined for normal builds; it compiles to nothing when off.
// ---------------------------------------------------------
#ifndef FAULT_INJECT_HOLD_MS
#define FAULT_INJECT_HOLD_MS 0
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
#define SERVER_PORT 8081
#define WIDTH 800
#define HEIGHT 600
// A-6 (2026-12-03): RENDER_SIZE was already defined here and never used --
// every site wrote 116 instead. TILE_SIZE and PADDING are new, and exist so
// the relation below is written down somewhere: 116 is not a round number,
// it is a 100-pixel tile plus an 8-pixel overlap on each side. The
// static_assert makes that relation a build error to break.
#define TILE_SIZE 100
#define PADDING 8
#define RENDER_SIZE 116
#define PI_VAL 3.14159265358979323846f

// GPU device constants
__device__ const float3 area_light_corner = {213.0f, 554.0f, 227.0f};
__device__ const float3 area_light_edge1 = {130.0f, 0.0f, 0.0f};
__device__ const float3 area_light_edge2 = {0.0f, 0.0f, 105.0f};
__device__ const float3 area_light_normal = {0.0f, -1.0f, 0.0f};
__device__ const float area_light_area = 130.0f * 105.0f;

// ---------------------------------------------------------
// 1. Data Structures
// ---------------------------------------------------------
enum MaterialType { LAMBERTIAN = 0, METAL = 1, DIELECTRIC = 2, EMISSIVE = 3 };

// #pragma pack(push,1): suppress C4359 padding warning on Windows
#pragma pack(push, 1)
struct BinaryHeader {
    uint32_t magic;
    uint32_t msgType;
    uint32_t payloadLen;
};

struct SceneHeader {
    uint32_t wall_count;
    uint32_t sphere_count;
    uint32_t triangle_count;
    uint32_t bvh_node_count;
    uint32_t bvh_primitive_count;
    uint32_t padding[3];
};

struct SceneTriangle {
    float3 v0; float3 v1; float3 v2;
    float3 n0; float3 n1; float3 n2;
};

struct DynamicWall {
    float3 min_p; float pad1;
    float3 max_p; float pad2;
    float3 color; uint32_t mat_type;
};

struct DynamicSphere {
    float3 center; float radius;
    float3 albedo; uint32_t mat_type;
};
#pragma pack(pop)

struct BVHNode { float4 min_and_left, max_and_right; };
struct BVHPrimitive { uint32_t type, index; float2 padding; };
struct RenderUniforms { float3 eye, llc, hor, ver; };
struct Material { float3 albedo; float fuzz, ref_idx; MaterialType type; };
struct HitRecord { float t; float3 p, normal; float2 uv; bool front_face; Material mat; };

// =========================================================
// A-10 (2026-12-03): the wire format, asserted at compile time
//
// WHY THIS FILE NEEDS IT MORE THAN THE OTHERS. The server and the Metal
// worker read these structs through typed pointers. This file does POINTER
// ARITHMETIC WITH THE SIZES WRITTEN OUT AS LITERALS -- scene_buffer + 32,
// wall_count * 48, bvh_node_count * 32 and so on. Those literals are now
// sizeof expressions (A-6), and these asserts are what makes that safe:
// change a struct and the build stops here, instead of shipping a scene
// buffer whose sections start at the wrong offsets. That failure mode does
// not raise an error anywhere -- it renders a wrong picture.
//
// sizeof alone is not enough. Every member of SceneTriangle is a float3, so
// any permutation of v0..n2 still measures 72 bytes while putting normals
// where vertices should be. Hence offsetof on every member.
//
// ---------------------------------------------------------
// WHY BVHNode AND BVHPrimitive SIT OUTSIDE #pragma pack
//
// Not an oversight, and not a layout difference. Measured both ways:
//
//                      inside pack(1)      outside (current)
//   BVHNode            32 bytes, align 1   32 bytes, align 16
//   BVHPrimitive       16 bytes, align 1   16 bytes, align  8
//
// Identical size, identical member offsets, so THE WIRE FORMAT IS THE SAME
// either way. What changes is the struct's alignment, and lowering it below
// what a member requires is what the pragma was added to avoid: float4 is
// __align__(16) and float2 is __align__(8), so putting these inside pack(1)
// makes MSVC emit C4359 (gcc: -Wpacked-not-aligned, verified).
//
// So the pragma boundary is about a compiler warning, not about layout. Do
// not move it expecting the bytes on the wire to change -- they will not --
// and do not move these two inside expecting silence -- you get C4359.
// ---------------------------------------------------------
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
static_assert(offsetof(DynamicWall, pad1)     == 12, "DynamicWall.pad1");
static_assert(offsetof(DynamicWall, max_p)    == 16, "DynamicWall.max_p");
static_assert(offsetof(DynamicWall, pad2)     == 28, "DynamicWall.pad2");
static_assert(offsetof(DynamicWall, color)    == 32, "DynamicWall.color");
static_assert(offsetof(DynamicWall, mat_type) == 44, "DynamicWall.mat_type");

// --- sphere ---
static_assert(sizeof(DynamicSphere) == 32, "DynamicSphere must be 32 bytes");
static_assert(offsetof(DynamicSphere, center)   ==  0, "DynamicSphere.center");
static_assert(offsetof(DynamicSphere, radius)   == 12, "DynamicSphere.radius");
static_assert(offsetof(DynamicSphere, albedo)   == 16, "DynamicSphere.albedo");
static_assert(offsetof(DynamicSphere, mat_type) == 28, "DynamicSphere.mat_type");

// --- BVH: outside the pragma, see the note above ---
static_assert(sizeof(BVHNode) == 32, "BVHNode must be 32 bytes");
static_assert(offsetof(BVHNode, min_and_left)  ==  0, "BVHNode.min_and_left");
static_assert(offsetof(BVHNode, max_and_right) == 16, "BVHNode.max_and_right");

static_assert(sizeof(BVHPrimitive) == 16, "BVHPrimitive must be 16 bytes");
static_assert(offsetof(BVHPrimitive, type)    == 0, "BVHPrimitive.type");
static_assert(offsetof(BVHPrimitive, index)   == 4, "BVHPrimitive.index");
static_assert(offsetof(BVHPrimitive, padding) == 8, "BVHPrimitive.padding");

// ---------------------------------------------------------
// 2. Math / Physics Utilities (__device__ helpers)
// ---------------------------------------------------------
__device__ inline float3 operator+(float3 a, float3 b) { return make_float3(a.x+b.x, a.y+b.y, a.z+b.z); }
__device__ inline float3 operator+(float3 a, float b) { return make_float3(a.x+b, a.y+b, a.z+b); }
__device__ inline float3 operator-(float3 a, float3 b) { return make_float3(a.x-b.x, a.y-b.y, a.z-b.z); }
__device__ inline float3 operator-(float3 a, float b) { return make_float3(a.x-b, a.y-b, a.z-b); }
__device__ inline float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__device__ inline float3 operator*(float3 a, float3 b) { return make_float3(a.x*b.x, a.y*b.y, a.z*b.z); }
__device__ inline float3 operator*(float3 a, float b) { return make_float3(a.x*b, a.y*b, a.z*b); }
__device__ inline float3 operator*(float b, float3 a) { return make_float3(a.x*b, a.y*b, a.z*b); }
__device__ inline float3 operator/(float3 a, float b) { float inv = 1.0f/b; return make_float3(a.x*inv, a.y*inv, a.z*inv); }
__device__ inline void operator*=(float3 &a, float3 b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; }
__device__ inline void operator*=(float3 &a, float b) { a.x *= b; a.y *= b; a.z *= b; }
__device__ inline void operator+=(float3 &a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; }
__device__ inline float dot(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ inline float3 cross(float3 a, float3 b) { return make_float3(a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x); }
__device__ inline float3 normalize(float3 v) { float inv = 1.0f/sqrtf(dot(v,v)); return v*inv; }
__device__ inline float3 reflect_vec(float3 v, float3 n) { return v - 2.0f * dot(v, n) * n; }

// Snell's law refraction vector
__device__ inline float3 refract_vec(float3 uv, float3 n, float etai_over_etat) {
    float cos_theta = fminf(dot(-uv, n), 1.0f);
    float3 r_out_perp = etai_over_etat * (uv + cos_theta * n);
    float3 r_out_parallel = -sqrtf(fabsf(1.0f - dot(r_out_perp, r_out_perp))) * n;
    return r_out_perp + r_out_parallel;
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
        float3 p = make_float3(pcg32_random(state), pcg32_random(state), pcg32_random(state)) * 2.f - 1.f;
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
    float3 p = ro + rd * t; const float eps = 1e-2f;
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
            rec.t = temp; rec.p = ro + rd * rec.t;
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

__device__ bool hit_scene_bvh(float3 ro, float3 rd, const BVHNode* nodes, const BVHPrimitive* prims, 
                             const DynamicWall* walls, const DynamicSphere* spheres, const SceneTriangle* tris,
                             float t_min, float t_max, HitRecord &rec, int &hit_id, bool &is_s, bool &is_t) {
    int stack[256]; int ptr = 0; stack[ptr++] = 0;
    bool hit_any = false; float closest = t_max; int iters = 0;
    while (ptr > 0 && iters < 40000) {
        iters++;
        int curr = stack[--ptr];
        const BVHNode &node = nodes[curr];
        if (!hit_aabb_check(ro, rd, make_float3(node.min_and_left.x, node.min_and_left.y, node.min_and_left.z), 
                                    make_float3(node.max_and_right.x, node.max_and_right.y, node.max_and_right.z), t_min, closest)) continue;
        int lv = __float_as_int(node.min_and_left.w);
        if (lv < 0) {
            int start = abs(lv) - 1; int cnt = __float_as_int(node.max_and_right.w);
            for (int i = 0; i < cnt; i++) {
                const BVHPrimitive &p = prims[start + i];
                if (p.type == 0) {
                    float tt; float3 nt; const DynamicWall &w = walls[p.index];
                    if (hit_wall_logic_cuda(ro, rd, w.min_p, w.max_p, tt, nt)) {
                        if (tt < closest && tt > t_min) {
                            closest = tt; rec.t = tt; rec.normal = nt; rec.p = ro + rd * tt;
                            rec.mat.albedo = w.color; rec.mat.type = (MaterialType)w.mat_type;
                            hit_id = (int)p.index; is_s = false; is_t = false; hit_any = true;
                        }
                    }
                }
#if SCENE_MODE >= 2
                else if (p.type == 1) {
                    const DynamicSphere &s = spheres[p.index]; Material ms = {s.albedo, 0.05f, 1.5f, (MaterialType)s.mat_type};
                    if (hit_sphere_logic_cuda(s.center, s.radius, ro, rd, t_min, closest, rec, ms)) {
                        closest = rec.t; hit_id = (int)p.index; is_s = true; is_t = false; hit_any = true;
                    }
                }
#endif
#if SCENE_MODE >= 4
                else if (p.type == 2) {
                    float tt; float3 nt;
                    if (hit_triangle_mt_interpolated(ro, rd, tris[p.index], t_min, closest, tt, nt)) {
                        closest = tt; rec.t = tt; rec.normal = nt; rec.p = ro + rd * tt;
                        rec.mat.type = METAL; rec.mat.albedo = make_float3(1.0f, 0.7f, 0.3f);
                        rec.uv = make_float2(0.2f, 0.15f); hit_id = (int)p.index; is_s = false; is_t = true; hit_any = true;
                    }
                }
#endif
            }
        } else { stack[ptr++] = __float_as_int(node.max_and_right.w); stack[ptr++] = lv; }
    }
    return hit_any;
}

// ---------------------------------------------------------
// 4a. Linear intersection (Mode 1-3, no BVH)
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

// ---------------------------------------------------------
// 4b. Render Kernel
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
    SceneHeader* h = (SceneHeader*)scene_buffer;
    // A-6 (2026-12-03) was + 32 and * 48. These literals are the struct
    // sizes; the static_asserts above are what keeps the sizeof values and
    // the wire format in step.
    const DynamicWall* walls = (DynamicWall*)(scene_buffer + sizeof(SceneHeader));
    const DynamicSphere* spheres = (DynamicSphere*)(scene_buffer + sizeof(SceneHeader)
                                                    + h->wall_count * sizeof(DynamicWall));

    float3 pixel_col = make_float3(0, 0, 0);
    // 2026-12-03: SPP and the bounce limit below must match the Metal side
    // (aabb.metal), or the two ends are not rendering the same workload and
    // their per-tile times cannot be compared. They were 256 / 10 against
    // Metal's 2048 / 6 until today -- a factor of 8 in sample count. See
    // claude/htrt_perf_crossplatform_20261203.md section 7 (D17).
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
    const int SPP =2048;
    
    for (int s = 0; s < SPP; s++) {
        // A-6 (2026-12-03) was /800.0f and /600.0f. This is the highest
        // severity of the nine sites: a stale literal here does not show up
        // as a wrong label, it silently renders the wrong camera ray.
        float u_c = (float(gx) + pcg32_random(state)) / float(WIDTH);
        float v_c = (float(gy) + pcg32_random(state)) / float(HEIGHT);
        float3 r_o = u_uni.eye;
        float3 r_d = normalize(u_uni.llc + u_c * u_uni.hor + v_c * u_uni.ver - u_uni.eye);
        float3 throughput = make_float3(1, 1, 1);
        float3 accumulated = make_float3(0, 0, 0);

        // B-1 (2026-12-03) Declared and updated unconditionally; only the test
        // in the EMISSIVE branch is behind NEE_DOUBLE_COUNT_FIX. That keeps the
        // material branches free of preprocessor directives, and with the switch
        // at 0 the compiler drops the variable entirely. Seeded true because at
        // b = 0 the camera ray has done no NEE, so looking straight at the light
        // must still count.
        bool prev_was_specular = true;

        for (int b = 0; b < 6; b++) {   // matches Metal's bounce limit
            HitRecord rec; int hit_id; bool is_s = false, is_t = false;
#if SCENE_MODE >= 4
            if (!hit_scene_bvh(r_o, r_d, d_nodes, d_prims, walls, spheres, d_tris, 0.001f, 1e20f, rec, hit_id, is_s, is_t)) break;
#else
            // Mode 1-3: linear scan
            if (!hit_scene_linear(r_o, r_d, walls, h->wall_count, spheres, h->sphere_count, 0.001f, 1e20f, rec, hit_id, is_s)) break;
#endif

#if SCENE_MODE >= 2
            if (is_s && hit_id == 0 && d_earth) {
                float su = rec.uv.x + 0.5f;
                su -= floorf(su);
                int um = fminf(fmaxf(int(su * 1024.0f), 0), 1023);
                int vm = fminf(fmaxf(int(rec.uv.y * 512.0f), 0), 511);
                float3 ec = d_earth[vm * 1024 + um];
                float lum = ec.x * 0.299f + ec.y * 0.587f + ec.z * 0.114f;
                if (lum <= 0.12f && ec.y <= ec.z) {
                    ec.z = powf(ec.z, 0.5f); ec.x *= 0.4f; ec.y *= 0.6f;
                } else {
                    ec.x = powf(ec.x, 0.85f); ec.y = powf(ec.y, 0.85f);
                }
                rec.mat.albedo = ec;
                accumulated += throughput * rec.mat.albedo * 0.4f;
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
                float3 ud = normalize(r_d); float ct = fminf(dot(-ud, rec.normal), 1.0f);
                float3 fr = rec.mat.albedo + (make_float3(1,1,1) - rec.mat.albedo) * powf(1.f - ct, 5.f);
                r_d = normalize(reflect_vec(ud, rec.normal) + 0.01f * random_in_unit_sphere(state));
                r_o = rec.p + rec.normal * 0.001f; throughput *= fr;
            } else if (rec.mat.type == DIELECTRIC) {
                float rr = rec.front_face ? (1.f/rec.mat.ref_idx) : rec.mat.ref_idx;
                float3 ud = normalize(r_d); float ct = fminf(dot(-ud, rec.normal), 1.0f);
                if (rr * sqrtf(fmaxf(0.f, 1.f - ct*ct)) > 1.f || schlick_reflectance(ct, rr) > pcg32_random(state)) r_d = reflect_vec(ud, rec.normal);
                else {
                    r_d = refract_vec(ud, rec.normal, rr);
                    if (!rec.front_face) {
                        float3 ab = {0.4f, 0.15f, 0.0f};
                        throughput.x *= expf(-ab.x*0.02f*rec.t); throughput.y *= expf(-ab.y*0.02f*rec.t);
                    }
                }
                r_o = rec.p + (rec.front_face ? -rec.normal : rec.normal) * 0.001f;
                if (rec.front_face) throughput *= (make_float3(0.5,0.5,0.5) + rec.mat.albedo * 0.5f);
            } else {
                float r1 = pcg32_random(state); float r2 = pcg32_random(state);
                float3 lp = area_light_corner + area_light_edge1 * r1 + area_light_edge2 * r2;
                float3 to_l = lp - rec.p; float d2 = dot(to_l, to_l); float dist = sqrtf(d2); float3 ld = normalize(to_l);
                HitRecord sr; int sid; bool ss, st;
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
                r_d = normalize(uv_v*local.x + vv_v*local.y + w*local.z);
                r_o = rec.p + rec.normal * 0.001f; throughput *= rec.mat.albedo;
                float p_rr = fmaxf(throughput.x, fmaxf(throughput.y, throughput.z));
                if (p_rr < 0.0001f || pcg32_random(state) > p_rr) break;
                throughput *= (1.f / fmaxf(0.0001f, p_rr));
            }

            // B-1 (2026-12-03) One line for all three materials, placed after the
            // if/else chain. NEE lives only in the Lambertian branch, so "was the
            // previous bounce specular" is exactly "was it not Lambertian".
            // EMISSIVE never reaches here (it breaks above), and a path killed by
            // Russian roulette does not need the flag.
            prev_was_specular = (rec.mat.type == METAL || rec.mat.type == DIELECTRIC);
        }
        pixel_col += accumulated;
    }
    output[ly * RENDER_SIZE + lx] = pixel_col / float(SPP);
}

// ---------------------------------------------------------
// 5. Scene Download and GPU Upload (Mode 4)
// ---------------------------------------------------------
void downloadAndLoadScene(const std::string& url, void** d_sc, void** d_no, void** d_pr, void** d_tr) {
    // A-9 (2026-12-02) This used to say "Use curl.exe (built-in on Win10 1803+)"
    // while actually running wget, and the failure message below told the reader
    // to check for curl.exe. That is backwards and it cost real debugging time:
    // curl IS built in from Windows 10 1803, wget is NOT -- it has to be
    // installed separately. So the one message that fires when the download
    // breaks was pointing at the program that was present, not the one missing.
    //
    // History, recovered from the pre-English-ization source
    // (BVHHorse: cornell_path_tracing_tcp_tileoverlap_bvh_horse_wincu.cu:358-377):
    //     1st  curl.exe -L -o scene_cache.bin
    //     2nd  curl.exe -N --tcp-nodelay -L -o scene_cache.bin   (tuned for stalls)
    //     3rd  wget -q -O scene_cache.bin
    //     4th  wget -q --connect-timeout=10 --read-timeout=30 --tries=3
    //              -O scene_cache.bin                         (current, D-6)
    // Note the flag change: curl takes a lowercase -o for the output file, wget
    // takes an uppercase -O. Swapping the program name alone would silently
    // break this.
    //
    // Both the command and the file are relative to the CURRENT WORKING
    // DIRECTORY, and on Windows cmd.exe also searches the working directory for
    // the executable. So a wget.exe that sits next to the project file is found
    // when the IDE runs the binary from $(ProjectDir) and NOT found when the
    // binary is run from x64\Release. Exit code 9009 means exactly that: the
    // command was not recognised.
    // D-6 (2026-12-09). wget used to run with no bounds at all. Its defaults
    // are --tries=20 and no explicit timeout, so each connect attempt waits for
    // the kernel's SYN retransmissions to run out (~130 s on Linux, similar on
    // Windows) before the next try. Against a DROPped port that is roughly 43
    // minutes, during which this worker is single-threaded and stuck inside
    // system(): it never gets back to recv(), never sees the task the server
    // pushed, and never reaches the refuse-and-disconnect path below. The
    // server sees a healthy socket that answers nothing -- the third failure
    // mode -- and recovers only via speculative re-dispatch. Measured on the
    // Jetson 2026-12-09: the whole render finished while wget was still
    // waiting. This file had the identical unbounded call.
    //
    // These bounds cap the worst case at about 45 s. A 12.6 MB scene over LAN
    // normally takes about a second, so there is a lot of headroom.
    std::string cmd = "wget -q --connect-timeout=10 --read-timeout=30 "
                      "--tries=3 -O scene_cache.bin " + url;
    std::cout << "[Win] Downloading: " << url << std::endl;
    std::cout << "[Win] Command: " << cmd << std::endl;

    int ret = system(cmd.c_str());
    if (ret != 0) {
        // D-2 (2026-12-09). Printing ret directly is correct HERE and only here.
        // The MSVCRT system() returns the child's exit code as-is, so 9009 below
        // really is "command not found". The POSIX system() returns a wait
        // status instead, with the exit code in the high 8 bits -- the Jetson
        // port copied this line verbatim and ended up printing "exit code=1024"
        // for a wget that had exited 4. cornell_jetson.cu now decodes it with
        // WIFSIGNALED / WEXITSTATUS. Do not "fix" this file to match: the two
        // platforms genuinely differ.
        std::cerr << "[Win] Download FAILED (wget exit code=" << ret << ")" << std::endl;
        if (ret == 9009) {
            std::cerr << "[Win] 9009 means the command was not found. wget is NOT a built-in"
                      << " Windows program; put wget.exe on PATH, or run from the directory"
                      << " that contains it." << std::endl;
        }
        std::cerr << "[Win] Also check that the server's HTTP port 8090 is reachable: "
                  << url << std::endl;
        return;
    }

    // A-9 (2026-12-02) wget can exit 0 and still leave nothing useful behind, in
    // which case the reader below would parse a truncated or empty header and
    // upload a garbage scene to the GPU -- which shows up much later as a wrong
    // picture rather than as a download error. Check the file before trusting it.
    std::streamoff got = -1;   // D-5: needed again below, so hoist it out
    {
        std::ifstream probe("scene_cache.bin", std::ios::binary | std::ios::ate);
        // F1 (ported from cornell_jetson.cu 2026-12-09): both arms must have
        // the SAME type. tellg() returns std::streampos (fpos<mbstate_t>);
        // that and int each convert to the other, so the conditional has no
        // unique common type. MSVC accepts the old form, gcc rejects it.
        got = probe ? (std::streamoff)probe.tellg()
                    : (std::streamoff)-1;
        if (got < (std::streamoff)sizeof(SceneHeader)) {
            std::cerr << "[Win] Download reported success but scene_cache.bin is "
                      << got << " bytes (need at least " << sizeof(SceneHeader)
                      << "). Working directory is where it would have been written."
                      << std::endl;
            return;
        }
        std::cout << "[Win] scene_cache.bin is " << got << " bytes." << std::endl;
    }

    std::cout << "[Win] Download OK, loading scene_cache.bin..." << std::endl;

    std::ifstream f("scene_cache.bin", std::ios::binary);
    if (!f) {
        std::cerr << "[Win] Cannot open scene_cache.bin" << std::endl;
        return;
    }
    
    SceneHeader h;
    f.read((char*)&h, sizeof(SceneHeader));
    
    // Compute buffer sizes from scene header
    size_t b_s = sizeof(SceneHeader) + h.wall_count   * sizeof(DynamicWall)
                                     + h.sphere_count * sizeof(DynamicSphere);
    size_t n_s = h.bvh_node_count      * sizeof(BVHNode);
    size_t p_s = h.bvh_primitive_count * sizeof(BVHPrimitive);
    size_t t_s = h.triangle_count      * sizeof(SceneTriangle);

    // D-5 (2026-12-09). The header's own counts must account for the whole
    // file, byte for byte. Nothing checked them until now: the size test above
    // only rejects a file SMALLER than the header, so a proxy error page or a
    // truncated transfer that clears that bar would have its first bytes
    // reinterpreted as counts. Those are ASCII text read as uint32, so they
    // come out in the billions and the allocation below either throws or reads
    // past the data. This is exactly the hole the comment at the top of this
    // function warned about and did not close.
    if (b_s + n_s + p_s + t_s != (size_t)got) {
        std::cerr << "[Win] Scene header does not match the file: the header"
                  << " describes " << (b_s + n_s + p_s + t_s) << " bytes but"
                  << " scene_cache.bin is " << got << " bytes." << std::endl;
        std::cerr << "[Win] The download returned something that is not a"
                  << " scene -- a proxy or server error page, or a truncated"
                  << " transfer." << std::endl;
        return;
    }
    
    std::vector<char> dat(b_s + n_s + p_s + t_s);
    f.seekg(0);
    f.read(dat.data(), dat.size());
    
    // Upload scene data to GPU
    if (*d_sc) { cudaFree(*d_sc); }
    cudaMalloc(d_sc, b_s);
    cudaMemcpy(*d_sc, dat.data(), b_s, cudaMemcpyHostToDevice);
    
    if (*d_no) { cudaFree(*d_no); }
    cudaMalloc(d_no, n_s);
    cudaMemcpy(*d_no, dat.data() + b_s, n_s, cudaMemcpyHostToDevice);
    
    if (*d_pr) { cudaFree(*d_pr); }
    cudaMalloc(d_pr, p_s);
    cudaMemcpy(*d_pr, dat.data() + b_s + n_s, p_s, cudaMemcpyHostToDevice);
    
    if (*d_tr) { cudaFree(*d_tr); }
    cudaMalloc(d_tr, t_s);
    cudaMemcpy(*d_tr, dat.data() + b_s + n_s + p_s, t_s, cudaMemcpyHostToDevice);
    
    std::cout << "[CUDA] Triangle count: " << h.triangle_count << std::endl;
    // D-4 (2026-12-09): one line that is easy to grep for. Until 2026-12-09 the
    // only signal that the scene had loaded was the ABSENCE of an error, and an
    // absence is not something anyone notices.
    std::cout << "[Win] SCENE READY" << std::endl;
}

// ---------------------------------------------------------
// 6. Windows Main Entry Point
// ---------------------------------------------------------
int main() {
    WSADATA wsaData;
    WSAStartup(MAKEWORD(2, 2), &wsaData);

    // Get local IP for stats identification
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
    std::cout << "[Win] Worker IP: " << localIP << std::endl;

    SOCKET sock = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    addr.sin_family = AF_INET;
    addr.sin_port = htons(SERVER_PORT);
    inet_pton(AF_INET, SERVER_IP, &addr.sin_addr);
    
    std::cout << "Connecting to Server: " << SERVER_IP << std::endl;
    while (connect(sock, (struct sockaddr *)&addr, sizeof(addr)) == SOCKET_ERROR) {
        Sleep(2000);
    }
    std::cout << "Server Connected Successfully!" << std::endl;

    // Allocate GPU output buffer and scene buffers
    void *d_sc = nullptr;
    void *d_no = nullptr;
    void *d_pr = nullptr;
    void *d_tr = nullptr;
    float3 *d_out = nullptr;
    float3 *d_ea = nullptr;
    cudaMalloc(&d_out, RENDER_SIZE * RENDER_SIZE * sizeof(float3));

#if SCENE_MODE >= 2
    // Mode 2+: load earth texture
    std::cout << "Earth map loading..!" << std::endl;
    std::ifstream f_tex("earth_map.raw", std::ios::binary);
    if (f_tex) {
        std::vector<float3> h_e(1024 * 512);
        f_tex.read((char*)h_e.data(), 1024 * 512 * sizeof(float3));
        cudaMalloc(&d_ea, 1024 * 512 * sizeof(float3));
        cudaMemcpy(d_ea, h_e.data(), 1024 * 512 * sizeof(float3), cudaMemcpyHostToDevice);
        std::cout << "Earth texture loaded." << std::endl;
    }
    std::cout << "Earth map loaded Successfully!" << std::endl;
#endif


    int total_tasks = 0;
    float total_time = 0.0f;
    std::vector<char> buf;
    char tmp[65536];

    // D-1 (2026-12-09). Set when a task arrives that this worker cannot do
    // because the scene was never loaded. See the !ready branch below for why
    // that is fatal rather than something to paper over.
    bool scene_fatal = false;

    while (true) {
        int n = recv(sock, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        buf.insert(buf.end(), tmp, tmp + n);
        
        while (buf.size() >= sizeof(BinaryHeader)) {
            BinaryHeader h_r;
            memcpy(&h_r, buf.data(), sizeof(BinaryHeader));
            uint32_t magic = ntohl(h_r.magic);
            uint32_t typ = ntohl(h_r.msgType);
            uint32_t len = ntohl(h_r.payloadLen);
            
            if (magic != 0x52544353) {
                buf.erase(buf.begin());
                continue;
            }
            
            if (buf.size() < sizeof(BinaryHeader) + len) break;
            
            std::string payload_str(buf.data() + sizeof(BinaryHeader), len);
            
            if (typ == 1) {
                std::cout << "[DEBUG] typ=1 len=" << len
                          << " head=" << payload_str.substr(0, std::min((size_t)60, payload_str.size())) << std::endl;
                try {
                    auto root = json::parse(payload_str);
                    std::cout << "[DEBUG] typ=1 JSON parse OK" << std::endl;
                    auto body = root["body"];
                    std::string cmd = body.value("command", "");
                    std::cout << "[DEBUG] typ=1 cmd=" << cmd << std::endl;

#if SCENE_MODE >= 4
                    if (cmd == "SYNC_SCENE_HTTP") {
                        std::string url_str = body["url"].get<std::string>();
                        std::cout << "[Win] SYNC_SCENE_HTTP url=" << url_str << std::endl;
                        downloadAndLoadScene(url_str, &d_sc, &d_no, &d_pr, &d_tr);
                    }
#else
                    if (cmd == "SYNC_SCENE") {
                        std::cout << "[DEBUG] SYNC_SCENE: reading scene_data..." << std::endl;
                        std::string b64 = body["scene_data"].get<std::string>();
                        std::cout << "[DEBUG] b64 length=" << b64.size() << std::endl;
                        std::vector<uint8_t> raw = base64_decode(b64);
                        std::cout << "[DEBUG] raw size=" << raw.size() << std::endl;
                        if (!raw.empty()) {
                            const char* ptr = (const char*)raw.data();
                            // A-6 (2026-12-03) was an anonymous struct declared
                            // here that duplicated SceneHeader field for field
                            // under different names. Two declarations of one
                            // wire format is one too many -- and the duplicate
                            // was not covered by the static_asserts above.
                            SceneHeader hdr;
                            memcpy(&hdr, ptr, sizeof(SceneHeader));
                            std::cout << "[DEBUG] hdr: walls=" << hdr.wall_count
                                      << " spheres=" << hdr.sphere_count
                                      << " nodes=" << hdr.bvh_node_count
                                      << " prims=" << hdr.bvh_primitive_count << std::endl;

                            size_t base_size  = sizeof(SceneHeader)
                                              + hdr.wall_count   * sizeof(DynamicWall)
                                              + hdr.sphere_count * sizeof(DynamicSphere);
                            size_t nodes_size = hdr.bvh_node_count      * sizeof(BVHNode);
                            size_t prims_size = hdr.bvh_primitive_count * sizeof(BVHPrimitive);

                            if (d_sc) cudaFree(d_sc);
                            cudaError_t e1 = cudaMalloc(&d_sc, base_size);
                            std::cout << "[DEBUG] d_sc=" << d_sc << " err=" << cudaGetErrorString(e1) << std::endl;
                            cudaMemcpy(d_sc, ptr, base_size, cudaMemcpyHostToDevice);

                            if (d_no) cudaFree(d_no);
                            cudaError_t e2 = cudaMalloc(&d_no, nodes_size > 0 ? nodes_size : 1);
                            std::cout << "[DEBUG] d_no=" << d_no << " err=" << cudaGetErrorString(e2) << std::endl;
                            if (nodes_size > 0)
                                cudaMemcpy(d_no, ptr + base_size, nodes_size, cudaMemcpyHostToDevice);

                            if (d_pr) cudaFree(d_pr);
                            cudaError_t e3 = cudaMalloc(&d_pr, prims_size > 0 ? prims_size : 1);
                            std::cout << "[DEBUG] d_pr=" << d_pr << " err=" << cudaGetErrorString(e3) << std::endl;
                            if (prims_size > 0)
                                cudaMemcpy(d_pr, ptr + base_size + nodes_size, prims_size, cudaMemcpyHostToDevice);

                            std::cout << "[Win] SYNC_SCENE OK: walls=" << hdr.wall_count
                                      << " total=" << raw.size() << " bytes" << std::endl;
                        }
                    }
#endif
                } catch (const std::exception& e) {
                    std::cerr << "[Win] typ==1 JSON Error: " << e.what() << std::endl;
                }
            } else if (typ == 2) {
                std::cout << "[DEBUG] typ=2 len=" << len
                          << " head=" << payload_str.substr(0, std::min((size_t)60, payload_str.size())) << std::endl;
                try {
                    auto root = json::parse(payload_str);
                    std::cout << "[DEBUG] typ=2 JSON parse OK" << std::endl;
                    auto body = root["body"];
                    std::cout << "[DEBUG] typ=2 task_id=" << body.value("task_id", -1) << std::endl;

#if SCENE_MODE >= 4
                    bool ready = (d_tr != nullptr);
#else
                    bool ready = (d_sc != nullptr && d_no != nullptr && d_pr != nullptr);
                    std::cout << "[DEBUG] ready=" << ready
                              << " d_sc=" << d_sc
                              << " d_no=" << d_no
                              << " d_pr=" << d_pr << std::endl;
#endif
                    if (!ready) {
                        // D-1 (2026-12-09). The old code sent a full-size buffer
                        // of zeros here. That buffer cannot be told apart from a
                        // tile that is legitimately black: same length, same
                        // contents, and -- measured on 2026-12-09 -- even the
                        // same wall time as a real blank tile. So the server
                        // marked the tile complete, dropped it from the pending
                        // pool, and speculative re-dispatch could never fire for
                        // it because it was already "done".
                        //
                        // The failure was reproduced on the Jetson, not here,
                        // only because that is the board whose scene download
                        // was broken. This file had the identical branch, so it
                        // had the identical hole. One reproduction reported
                        // 48/48 complete in 10.07 s with 46 of the 48 tiles
                        // black and every self-check passing.
                        //
                        // The result channel has no way to say "I cannot do
                        // this", so do not answer at all -- disconnect. The
                        // server already handles a worker that drops while
                        // holding a task: it logs "Worker disconnected holding
                        // task N -- returned to pending" and another worker
                        // picks the tile up.
                        std::cerr << "\n[Win] FATAL: task " << body.value("task_id", -1)
                                  << " arrived but the scene was never loaded."
                                  << std::endl;
                        std::cerr << "[Win] Refusing to return an all-zero tile:"
                                  << " the server would record it as success."
                                  << std::endl;
                        std::cerr << "[Win] Disconnecting so the server can give"
                                  << " this task to another worker." << std::endl;
                        std::cerr << "[Win] Fix the scene download first (see the"
                                  << " download messages above), then restart."
                                  << std::endl;
                        scene_fatal = true;
                        break;
                    } else {
                        RenderUniforms u;
                        auto un = body["uniforms"];
                        u.eye = make_float3(un["eye"][0], un["eye"][1], un["eye"][2]);
                        u.llc = make_float3(un["llc"][0], un["llc"][1], un["llc"][2]);
                        u.hor = make_float3(un["horiz"][0], un["horiz"][1], un["horiz"][2]);
                        u.ver = make_float3(un["vert"][0], un["vert"][1], un["vert"][2]);

                        std::cout << "Tile " << body["task_id"] << " start:" << std::endl;
                        auto t1 = std::chrono::high_resolution_clock::now();

                        render_kernel_horse<<<dim3(8,8), dim3(16,16)>>>(
                            d_out, body["tile"]["x"], body["tile"]["y"],
                            body["random_seed"], d_ea,
                            (char*)d_sc, (BVHNode*)d_no,
                            (BVHPrimitive*)d_pr, (SceneTriangle*)d_tr, u);
                        cudaDeviceSynchronize();

                        auto t2 = std::chrono::high_resolution_clock::now();
                        float dur = std::chrono::duration<float>(t2 - t1).count();
                        total_time += dur;
                        total_tasks++;
                        int t_id = body["task_id"].get<int>();
                        std::cout << "[Stats] Tile " << std::setw(2) << t_id
                                  << " | Worker [" << localIP << "]"
                                  << " | " << std::fixed << std::setprecision(3) << dur << " s"
                                  << std::endl;

                        std::vector<float3> h_out(RENDER_SIZE * RENDER_SIZE);
                        cudaMemcpy(h_out.data(), d_out,
                                   RENDER_SIZE * RENDER_SIZE * sizeof(float3), cudaMemcpyDeviceToHost);

#if FAULT_INJECT_HOLD_MS > 0
                        // Hold the finished tile without reporting it. See the
                        // FAULT_INJECT_HOLD_MS block at the top of this file.
                        std::cout << "[FaultInject] holding tile " << t_id
                                  << " for " << (FAULT_INJECT_HOLD_MS / 1000)
                                  << " s without reporting" << std::endl;
                        Sleep(FAULT_INJECT_HOLD_MS);
                        std::cout << "[FaultInject] tile " << t_id
                                  << " reporting now (the server may already have"
                                  << " had it rendered by somebody else)" << std::endl;
#endif
                        send(sock, (const char*)h_out.data(),
                             RENDER_SIZE * RENDER_SIZE * sizeof(float3), 0);
                    }
                } catch (const std::exception& e) {
                    std::cerr << "[Win] typ==2 JSON Error: " << e.what() << std::endl;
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
    if (d_out) cudaFree(d_out);
    if (d_ea) cudaFree(d_ea);
    if (d_sc) cudaFree(d_sc);
    if (d_no) cudaFree(d_no);
    if (d_pr) cudaFree(d_pr);
    if (d_tr) cudaFree(d_tr);
    closesocket(sock);
    WSACleanup();

    if (scene_fatal) {
        std::cerr << "[Win] Exiting 1: refused to render without a scene."
                  << std::endl;
        return 1;
    }
    return 0;
}
