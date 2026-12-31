// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

#include <metal_stdlib>
#include <metal_math>
#include "ray_intersection.metal"

using namespace metal;

// ---------------------------------------------------------
// SCENE_MODE: controls which scene elements are compiled in.
// Change this value to match the chapter you are reading:
//   1 = Ch.3: Empty Cornell Box (5 walls + area light)
//   2 = Ch.4: + Glass Ball (Earth Map) + Metal Ball
//   3 = Ch.5: + Short Box + Tall Box (included in BVH wall primitives)
//   4 = Ch.6: + Horse.obj / BVH (full scene)
//
// NOTE: Must be kept in sync across all 6 platform files.
// See scene_mode_switching.md for details.
// ---------------------------------------------------------
// A build setting overrides this. In Xcode, define a User-Defined setting
// named SCENE_MODE, then add SCENE_MODE=$(SCENE_MODE) to BOTH "Preprocessor
// Macros" entries: the one under "Apple Clang - Preprocessing" (for the .m
// files) and the one under "Metal Compiler - Preprocessing" (for aabb.metal).
// Editing that one field then switches all four files at once.
//
// The line below is only the fallback for when the build setting is absent.
// It is NOT the place to change the mode once the setting exists -- changing
// it here while the setting says otherwise gets you a silent mismatch.
// Matches the pattern already used in cornell_win.cu:40 and
// cornell_jetson.cu:29.
#ifndef SCENE_MODE
#define SCENE_MODE 1
#endif

// ---------------------------------------------------------
// B-1 / D16 (2026-12-01) NEE + BSDF double counting -- compile switch.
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
// Unlike SCENE_MODE, this switch is deliberately NOT mirrored in the host
// files. It only affects the accumulation in this kernel; the ObjC side has no
// business knowing about it. Do not copy it into MetalViewController.m,
// JsonMessage.m or Uniforms.m.
//
// The CUDA workers carry the same switch at the same four points
// (cornell_win.cu, cornell_jetson.cu) -- all three must be flipped together,
// or the tiles they contribute will not match.
// ---------------------------------------------------------
#define NEE_DOUBLE_COUNT_FIX 0

// ---------------------------------------------------------
// 1. Data Structures
// ---------------------------------------------------------
enum MaterialType {
    LAMBERTIAN = 0,
    METAL      = 1,
    DIELECTRIC = 2,
    EMISSIVE   = 3
};

struct SceneHeader {
    uint32_t wall_count;
    uint32_t sphere_count;
    uint32_t triangle_count;
    uint32_t bvh_node_count;
    uint32_t bvh_primitive_count;
    uint32_t padding[3]; // required for 32-byte alignment with Uniforms.h
};

// packed_float3 ensures correct alignment with SceneTriangleBinary (72 bytes total)
struct SceneTriangle {
    packed_float3 v0; // 12 bytes
    packed_float3 v1; // 12 bytes
    packed_float3 v2; // 12 bytes
    packed_float3 n0; // 12 bytes
    packed_float3 n1; // 12 bytes
    packed_float3 n2; // 12 bytes
};

struct DynamicWall {
    packed_float3 min_p;
    float padding1;
    packed_float3 max_p;
    float padding2;
    packed_float3 color;
    uint32_t mat_type;
};

struct DynamicSphere {
    packed_float3 center;
    float radius;
    packed_float3 albedo;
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

// ================================================================
// A-10 (2026-12-01) Compile-time guards for the binary scene contract.
//
// Same six structs as Uniforms.h on the ObjC side and the two .cu files on
// the CUDA side; this end is the most fragile of the three, because it is the
// only one with no packing attribute at all -- the layout here holds purely
// because of the hand-placed padding fields and the packed_float3 choices.
//
// MSL has no offsetof, so these can only check sizeof. That is still enough
// to catch the mistake this end actually invites: writing float3 instead of
// packed_float3. A float3 is 16 bytes, not 12, so SceneTriangle would jump
// from 72 to 96 and DynamicWall from 48 to 64, and these asserts would fire.
// Field transpositions are NOT caught here -- the ObjC side carries the
// offsetof asserts for that, and the two layouts must stay in step.
// ================================================================
static_assert(sizeof(SceneTriangle) == 72, "SceneTriangle must be 72 bytes (check packed_float3)");
static_assert(sizeof(DynamicWall)   == 48, "DynamicWall must be 48 bytes (check packed_float3)");
static_assert(sizeof(DynamicSphere) == 32, "DynamicSphere must be 32 bytes (check packed_float3)");
static_assert(sizeof(SceneHeader)   == 32, "SceneHeader must be 32 bytes");
static_assert(sizeof(BVHNode)       == 32, "BVHNode must be 32 bytes");
static_assert(sizeof(BVHPrimitive)  == 16, "BVHPrimitive must be 16 bytes");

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

struct RenderUniforms {
    float3 eye;
    float3 llc;
    float3 hor;
    float3 ver;
};

constant float PI_VAL          = 3.14159265358979323846f;
constant float3 area_light_corner = float3(213, 554, 227);
constant float3 area_light_edge1  = float3(130, 0, 0);
constant float3 area_light_edge2  = float3(0, 0, 105);
constant float3 area_light_normal = float3(0, -1, 0);
constant float  area_light_area   = 130.0f * 105.0f;

// ---------------------------------------------------------
// 2. Physics / Math Utilities
// ---------------------------------------------------------
inline float3 reflect_vec(float3 v, float3 n) {
    return v - 2.0f * dot(v, n) * n;
}

inline float3 refract_vec(float3 uv, float3 n, float et) {
    float cos_t    = fmin(dot(-uv, n), 1.0f);
    float3 r_out_p = et * (uv + cos_t * n);
    float3 r_out_pl = -sqrt(fabs(1.0f - dot(r_out_p, r_out_p))) * n;
    return r_out_p + r_out_pl;
}

inline float schlick_reflectance(float cos, float ri) {
    float r0 = (1.0f - ri) / (1.0f + ri);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * pow((1.0f - cos), 5.0f);
}

// PCG32 pseudo-random number generator.
// The multiplier 6364136223846793005ULL produces the correct sequence.
// (A slightly different constant was used to simulate the Patchwork issue
//  in Ch.8 — see book for details.)
float pcg32_random(thread uint64_t &state) {
    uint64_t oldstate = state;
    state = oldstate * 6364136223846793005ULL + 1ULL;
    uint32_t x = uint32_t(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t r = uint32_t(oldstate >> 59u);
    return float((x >> r) | (x << ((-r) & 31))) * (1.0f / 4294967296.0f);
}

float3 random_in_unit_sphere(thread uint64_t &state) {
    for (int i = 0; i < 10; i++) {
        float3 p = float3(pcg32_random(state), pcg32_random(state), pcg32_random(state)) * 2.0f - 1.0f;
        if (dot(p, p) < 1.0f) return p;
    }
    return float3(0, 1, 0);
}

float3 cosine_sample_hemisphere_stable(thread uint64_t &state) {
    float r1  = pcg32_random(state);
    float r2  = pcg32_random(state);
    float r   = sqrt(r1);
    float phi = 2.0f * PI_VAL * r2;
    return float3(r * cos(phi), r * sin(phi), sqrt(max(0.0f, 1.0f - r1)));
}

// ---------------------------------------------------------
// 3. AABB Intersection (NaN-safe + range clamped)
// ---------------------------------------------------------
inline bool hit_aabb_check(float3 ro, float3 rd, float3 bmin, float3 bmax,
                            float t_min, float t_max) {
    // Small expansion prevents false misses when ray is nearly parallel to a slab
    float3 expanded_min = bmin - float3(1e-4f);
    float3 expanded_max = bmax + float3(1e-4f);

    float3 invD   = 1.0f / rd;
    float3 t0     = (expanded_min - ro) * invD;
    float3 t1     = (expanded_max - ro) * invD;
    float3 tmin_v = fmin(t0, t1);
    float3 tmax_v = fmax(t0, t1);

    float ta = max(t_min, max(tmin_v.x, max(tmin_v.y, tmin_v.z)));
    float tb = min(t_max, min(tmax_v.x, min(tmax_v.y, tmax_v.z)));

    return ta <= tb && tb > t_min;
}

// Precise wall intersection for BVH leaf nodes (also computes outward normal)
bool hit_wall_logic(float3 ro, float3 rd, float3 bmin, float3 bmax,
                    thread float &t, thread float3 &n) {
    float3 invD = 1.0f / (rd + 1e-9f);
    float3 t0   = (bmin - ro) * invD;
    float3 t1   = (bmax - ro) * invD;
    float3 tmin = fmin(t0, t1);
    float3 tmax = fmax(t0, t1);
    float ta    = max(tmin.x, max(tmin.y, tmin.z));
    float tb    = min(tmax.x, min(tmax.y, tmax.z));
    if (ta > tb || tb < 0.0f) return false;

    t = (ta < 0.0f) ? tb : ta;
    float3 p     = ro + rd * t;
    const float eps = 1e-2f;
    if      (abs(p.x - bmin.x) < eps) { n = float3(-1, 0, 0); }
    else if (abs(p.x - bmax.x) < eps) { n = float3( 1, 0, 0); }
    else if (abs(p.y - bmin.y) < eps) { n = float3( 0,-1, 0); }
    else if (abs(p.y - bmax.y) < eps) { n = float3( 0, 1, 0); }
    else if (abs(p.z - bmin.z) < eps) { n = float3( 0, 0,-1); }
    else if (abs(p.z - bmax.z) < eps) { n = float3( 0, 0, 1); }

    // Face-forward: flip normal so it always points toward the ray origin
    bool front_face = dot(rd, n) < 0.0f;
    n = front_face ? n : -n;
    return true;
}

bool hit_sphere(float3 center, float radius, float3 ray_orig, float3 ray_dir,
                float t_min, float t_max, thread HitRecord &rec, Material m) {
    float3 oc   = ray_orig - center;
    float a     = dot(ray_dir, ray_dir);
    float b     = dot(oc, ray_dir);
    float c     = dot(oc, oc) - radius * radius;
    float disc  = b * b - a * c;
    if (disc > 0.0f) {
        float temp = (-b - sqrt(max(0.0f, disc))) / a;
        if (temp < t_max && temp > t_min) {
            rec.t  = temp;
            rec.p  = ray_orig + ray_dir * rec.t;
            float3 out_n = (rec.p - center) / radius;
            rec.front_face = dot(ray_dir, out_n) < 0;
            rec.normal = rec.front_face ? out_n : -out_n;
            rec.mat = m;
            // Compute spherical UV coordinates
            rec.uv.y = acos(clamp(out_n.y, -0.999999f, 0.999999f)) / PI_VAL;
            rec.uv.x = (atan2(out_n.z, out_n.x) + PI_VAL) / (2.0f * PI_VAL);
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------
// Möller-Trumbore ray-triangle intersection with Phong normal interpolation
// ---------------------------------------------------------
inline bool hit_triangle_mt(float3 ro, float3 rd, SceneTriangle tri,
                             float t_min, float t_max,
                             thread float &t, thread float3 &normal) {
    float3 v0    = tri.v0, v1 = tri.v1, v2 = tri.v2;
    float3 edge1 = v1 - v0;
    float3 edge2 = v2 - v0;
    float3 h     = cross(rd, edge2);
    float a      = dot(edge1, h);

    if (abs(a) < 1e-9f) return false;

    float f      = 1.0f / a;
    float3 tvec  = ro - v0;
    float u      = f * dot(tvec, h);
    if (u < 0.0f || u > 1.0f) return false;

    float3 qvec  = cross(tvec, edge1);
    float v      = f * dot(rd, qvec);
    if (v < 0.0f || u + v > 1.0f) return false;

    float temp   = f * dot(edge2, qvec);
    if (temp < t_min || temp > t_max) return false;

    t = temp;

    // Interpolate vertex normals using barycentric coordinates (Phong shading)
    float w = 1.0f - u - v;
    float3 interpolated_n = normalize(w * float3(tri.n0)
                                    + u * float3(tri.n1)
                                    + v * float3(tri.n2));

    // Face-forward: ensure normal points toward ray origin
    normal = (dot(interpolated_n, rd) < 0.0f) ? interpolated_n : -interpolated_n;
    return true;
}

// ---------------------------------------------------------
// 4a. Linear scene intersection (Mode 1-3, no BVH)
// ---------------------------------------------------------
#if SCENE_MODE <= 3
bool hit_scene_linear(float3 ro, float3 rd,
                      device const DynamicWall*   walls,   uint32_t wall_count,
                      device const DynamicSphere* spheres, uint32_t sphere_count,
                      float t_min, float t_max,
                      thread HitRecord &rec,
                      thread int  &hit_id,
                      thread bool &is_sphere)
{
    bool  hit_anything = false;
    float closest      = t_max;

    // Linear scan: walls
    for (uint32_t i = 0; i < wall_count; i++) {
        float tt; float3 nt;
        if (hit_wall_logic(ro, rd, walls[i].min_p, walls[i].max_p, tt, nt)) {
            if (tt < closest && tt > t_min) {
                closest = tt;
                rec.t = tt; rec.normal = nt; rec.p = ro + rd * tt;
                rec.mat.albedo = float3(walls[i].color);
                rec.mat.type   = (MaterialType)walls[i].mat_type;
                hit_id = (int)i; is_sphere = false; hit_anything = true;
            }
        }
    }

#if SCENE_MODE >= 2
    // Linear scan: spheres (Mode 2+)
    for (uint32_t i = 0; i < sphere_count; i++) {
        Material m = {float3(spheres[i].albedo), 0.05f, 1.5f, (MaterialType)spheres[i].mat_type};
        HitRecord tmp;
        if (hit_sphere(spheres[i].center, spheres[i].radius, ro, rd, t_min, closest, tmp, m)) {
            closest = tmp.t; rec = tmp;
            hit_id = (int)i; is_sphere = true; hit_anything = true;
        }
    }
#endif

    return hit_anything;
}
#endif

// ---------------------------------------------------------
// 4b. BVH traversal (Mode 4, includes Horse triangles)
// ---------------------------------------------------------
bool hit_scene_bvh(float3 ro, float3 rd,
                   device const BVHNode*      nodes,
                   device const BVHPrimitive* bvh_prims,
                   device const DynamicWall*  walls,
                   device const DynamicSphere* spheres,
                   device const SceneTriangle* triangles,
                   float t_min, float t_max,
                   thread HitRecord &rec,
                   thread int  &hit_id,
                   thread bool &is_sphere,
                   thread bool &is_triangle,
                   thread int  &iterations_out,
                   thread int  &max_stack_out)
{
    // Stack depth 256: handles up to ~17-level BVH without overflow
    int stack[256];
    int ptr = 0;
    stack[ptr++] = 0; // start from root node

    bool  hit_anything = false;
    float closest      = t_max;
    HitRecord temp_rec;
    int iterations = 0;
    int max_ptr    = 0;

    // Iteration cap 40,000: ensures dense regions (e.g. horse legs) are fully evaluated
    while (ptr > 0 && iterations < 40000) {
        iterations++;
        max_ptr = max(max_ptr, ptr);
        int curr = stack[--ptr];

        device const BVHNode &node = nodes[curr];

        // Fast AABB rejection test
        if (!hit_aabb_check(ro, rd, node.min_and_left.xyz, node.max_and_right.xyz, t_min, closest))
            continue;

        int left_val = as_type<int>(node.min_and_left.w);

        // Leaf node (left_val < 0)
        if (left_val < 0) {
            int start = abs(left_val) - 1;
            int count = as_type<int>(node.max_and_right.w);

            for (int i = 0; i < count; i++) {
                device const BVHPrimitive &p = bvh_prims[start + i];

                if (p.type == 0) { // Wall (all modes)
                    float tt; float3 nt;
                    device const DynamicWall &w = walls[p.index];
                    if (hit_wall_logic(ro, rd, w.min_p, w.max_p, tt, nt)) {
                        if (tt < closest && tt > t_min) {
                            closest = tt; rec.t = tt; rec.normal = nt; rec.p = ro + rd * tt;
                            rec.mat.albedo = float3(w.color);
                            rec.mat.type   = (MaterialType)w.mat_type;
                            hit_id = (int)p.index;
                            is_sphere = false; is_triangle = false;
                            hit_anything = true;
                        }
                    }
                }
#if SCENE_MODE >= 2
                else if (p.type == 1) { // Sphere (Mode 2+)
                    Material m_sph = {float3(spheres[p.index].albedo), 0.05f, 1.5f,
                                      (MaterialType)spheres[p.index].mat_type};
                    if (hit_sphere(spheres[p.index].center, spheres[p.index].radius,
                                   ro, rd, t_min, closest, temp_rec, m_sph)) {
                        closest = temp_rec.t; rec = temp_rec;
                        hit_id = (int)p.index;
                        is_sphere = true; is_triangle = false;
                        hit_anything = true;
                    }
                }
#endif
#if SCENE_MODE >= 4
                else if (p.type == 2) { // Horse triangle (Mode 4)
                    float tt; float3 nt;
                    if (hit_triangle_mt(ro, rd, triangles[p.index], t_min, closest, tt, nt)) {
                        closest    = tt;
                        rec.t      = tt;
                        rec.normal = nt;
                        rec.p      = ro + rd * tt;
                        rec.mat.type   = METAL;
                        rec.mat.albedo = float3(1.0f, 0.7f, 0.3f); // rose-gold base color
                        rec.mat.fuzz   = 0.01f;
                        rec.uv = float2(0.2f, 0.15f); // uv reused to pass extra brightness
                        hit_id = (int)p.index;
                        is_sphere = false; is_triangle = true;
                        hit_anything = true;
                    }
                }
#endif
            }
        } else {
            // Internal node: push right child first (left child evaluated first)
            if (ptr < 254) {
                stack[ptr++] = as_type<int>(node.max_and_right.w); // right child
                stack[ptr++] = left_val;                           // left child
            }
        }
    }

    iterations_out = iterations;
    max_stack_out  = max_ptr;
    return hit_anything;
}

// ---------------------------------------------------------
// 5. Main GPU Kernel
// ---------------------------------------------------------
kernel void cornell_aabb_tile(
    device uchar*            output      [[buffer(0)]],
    constant int&            tileX       [[buffer(1)]],
    constant int&            tileY       [[buffer(2)]],
    constant uint2&          imageSize   [[buffer(3)]],
    constant uint64_t&       random_seed [[buffer(4)]],
#if SCENE_MODE >= 2
    device const packed_float3* earth_map [[buffer(5)]],
#endif
    device const char*       scene_buffer [[buffer(6)]],
#if SCENE_MODE >= 4
    device const BVHNode*      bvh_nodes  [[buffer(7)]],
    device const BVHPrimitive* bvh_prims  [[buffer(8)]],
    device const SceneTriangle* triangles [[buffer(9)]],
#endif
    constant RenderUniforms& uni         [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    // Parse scene buffer header
    device const SceneHeader* header = (device const SceneHeader*)scene_buffer;

    // Discard threads outside the 116x116 tile (includes 8-pixel overlap border)
    if (gid.x >= 116 || gid.y >= 116) return;

    int gx = (int)tileX + (int)gid.x - 8;
    int gy = (int)tileY + (int)gid.y - 8;

    // Clamp overlap pixels that fall outside the canvas to black
    if (gx < 0 || gy < 0 || gx >= (int)imageSize.x || gy >= (int)imageSize.y) {
        int idx = ((int)gid.y * 116 + (int)gid.x) * 3;
        device float* f_out = (device float*)output;
        f_out[idx + 0] = 0.0f; f_out[idx + 1] = 0.0f; f_out[idx + 2] = 0.0f;
        return;
    }

    // Seed PCG32 with a unique offset per pixel (global pixel index)
    uint64_t state = (uint64_t)random_seed
                   + (uint64_t)((int64_t)gy * (int64_t)imageSize.x + (int64_t)gx);

    // Scene buffer layout:
    //   [0..31]           SceneHeader (32 bytes)
    //   [32..]            DynamicWall array  (48 bytes each)
    //   [32 + walls*48..] DynamicSphere array (32 bytes each)
    device const DynamicWall*   walls   = (device const DynamicWall*)(scene_buffer + 32);
    device const DynamicSphere* spheres = (device const DynamicSphere*)
                                           (scene_buffer + 32 + header->wall_count * 48);

    float3 pixel_col(0);
    const int SPP = 2048;

    for (int s = 0; s < SPP; s++) {
        float u = (float(gx) + pcg32_random(state)) / (float)imageSize.x;
        float v = (float(gy) + pcg32_random(state)) / (float)imageSize.y;

        float3 ray_orig = uni.eye;
        float3 ray_dir  = normalize(uni.llc + u * uni.hor + v * uni.ver - uni.eye);
        float3 throughput(1.0);
        float3 accumulated_radiance(0.0);

        // B-1 (2026-12-01) Declared and updated unconditionally; only the test
        // in the EMISSIVE branch is behind NEE_DOUBLE_COUNT_FIX. That keeps the
        // material branches free of preprocessor directives, and with the switch
        // at 0 the compiler drops the variable entirely. Seeded true because at
        // b = 0 the camera ray has done no NEE, so looking straight at the light
        // must still count.
        bool prev_was_specular = true;

        for (int b = 0; b < 6; b++) {
            HitRecord rec;
            int  hit_id      = -1;
            bool is_sphere   = false;
            bool is_triangle = false;
            int  current_iters = 0;
            int  current_stack = 0;

            // Primary ray intersection
#if SCENE_MODE >= 4
            if (!hit_scene_bvh(ray_orig, ray_dir, bvh_nodes, bvh_prims,
                                walls, spheres, triangles,
                                0.001f, 1e20f, rec, hit_id, is_sphere, is_triangle,
                                current_iters, current_stack))
                break;
#else
            // Mode 1-3: linear scan, no BVH
            if (!hit_scene_linear(ray_orig, ray_dir,
                                  walls,   header->wall_count,
                                  spheres, header->sphere_count,
                                  0.001f, 1e20f, rec, hit_id, is_sphere))
                break;
#endif

#if SCENE_MODE >= 2
            // Earth globe texture lookup (sphere 0 = globe)
            if (is_sphere && hit_id == 0) {
                float rotation_offset = 0.5f;
                float shifted_u = fract(rec.uv.x + rotation_offset);
                int u_map = clamp(int(shifted_u    * 1024.0f), 0, 1023);
                int v_map = clamp(int(rec.uv.y     *  512.0f), 0,  511);
                float3 ec = float3(earth_map[v_map * 1024 + u_map]);

                // Color correction: darken ocean, preserve land
                float lum = dot(ec, float3(0.299f, 0.587f, 0.114f));
                if (lum <= 0.12f && ec.y <= ec.z) {
                    ec.z  = pow(max(0.0f, ec.z), 0.5f);
                    ec.x *= 0.4f;
                    ec.y *= 0.6f;
                } else {
                    ec.x = pow(max(0.0f, ec.x), 0.85f);
                    ec.y = pow(max(0.0f, ec.y), 0.85f);
                }
                rec.mat.albedo = ec;
                accumulated_radiance += throughput * rec.mat.albedo * 0.4f;
            }
#endif

#if SCENE_MODE >= 4
            // Horse self-emission (metallic sheen via uv-encoded brightness)
            if (is_triangle) {
                float3 self_emissive = float3(rec.uv.x, rec.uv.y, 0.05f);
                accumulated_radiance += throughput * self_emissive;
            }
#endif

            // Emissive surface: accumulate and terminate path
            if (rec.mat.type == EMISSIVE) {
#if NEE_DOUBLE_COUNT_FIX
                // B-1: skip it if the previous bounce was diffuse -- that bounce
                // already collected this emitter through NEE.
                if (prev_was_specular) {
                    accumulated_radiance += throughput * rec.mat.albedo;
                }
#else
                accumulated_radiance += throughput * rec.mat.albedo;
#endif
                break;
            }

            if (rec.mat.type == METAL) {
                float3 unit_dir = normalize(ray_dir);

                // Compute reflected direction with fuzz perturbation
                float3 reflected = reflect_vec(unit_dir, rec.normal);
                ray_dir  = normalize(reflected + rec.mat.fuzz * random_in_unit_sphere(state));
                ray_orig = rec.p + rec.normal * 0.001f;

                // Schlick Fresnel: edges reflect more (grazing angle → reflectance → 1)
                float cos_theta = fmin(dot(-unit_dir, rec.normal), 1.0f);
                float3 F0      = rec.mat.albedo; // base reflectance ≈ albedo for metals
                float3 fresnel = F0 + (1.0f - F0)
                               * pow(clamp(1.0f - cos_theta, 0.0f, 1.0f), 5.0f);
                throughput *= fresnel;

            } else if (rec.mat.type == DIELECTRIC) {
                float rr  = rec.front_face ? (1.0 / rec.mat.ref_idx) : rec.mat.ref_idx;
                float3 ud = normalize(ray_dir);
                float ct  = fmin(dot(-ud, rec.normal), 1.0f);

                if (rr * sqrt(1.0 - ct * ct) > 1.0 || schlick_reflectance(ct, rr) > pcg32_random(state)) {
                    ray_dir = reflect_vec(ud, rec.normal);
                } else {
                    ray_dir = refract_vec(ud, rec.normal, rr);
                    if (!rec.front_face) {
                        // Beer-Lambert absorption (tinted glass interior)
                        float3 ab = float3(0.4f, 0.15f, 0.0f);
                        throughput *= exp(-ab * 0.02f * rec.t);
                    }
                }
                ray_orig = rec.p + (rec.front_face ? -rec.normal : rec.normal) * 0.001f;
                if (rec.front_face) {
                    throughput *= mix(float3(1.0), rec.mat.albedo, 0.5f);
                }

            } else {
                // Lambertian: next event estimation (NEE) + cosine-weighted indirect sample

                // Sample a random point on the area light
                float r1   = pcg32_random(state);
                float r2   = pcg32_random(state);
                float3 lp  = area_light_corner + area_light_edge1 * r1 + area_light_edge2 * r2;
                float3 to_l = lp - rec.p;
                float d2   = dot(to_l, to_l);
                float3 ld  = normalize(to_l);

                // Shadow ray
                bool ish = false;
                HitRecord s_rec;
                int  s_id;
                bool s_is_s, s_is_t;
                int  dummy_iters = 0, dummy_stack = 0;

#if SCENE_MODE >= 4
                if (hit_scene_bvh(rec.p + rec.normal * 0.001f, ld,
                                  bvh_nodes, bvh_prims, walls, spheres, triangles,
                                  0.001f, sqrt(d2) - 0.001f,
                                  s_rec, s_id, s_is_s, s_is_t,
                                  dummy_iters, dummy_stack))
                    if (s_rec.mat.type != EMISSIVE) ish = true;
#else
                // Mode 1-3: shadow ray uses linear scan
                if (hit_scene_linear(rec.p + rec.normal * 0.001f, ld,
                                     walls,   header->wall_count,
                                     spheres, header->sphere_count,
                                     0.001f, sqrt(d2) - 0.001f,
                                     s_rec, s_id, s_is_s))
                    if (s_rec.mat.type != EMISSIVE) ish = true;
#endif

                // Direct lighting contribution (NEE)
                if (!ish) {
                    float l_ndl = max(0.0f, dot(area_light_normal, -ld));
                    float ndl   = max(0.0f, dot(rec.normal, ld));
                    if (l_ndl > 0.0f && ndl > 0.0f) {
                        float G = (ndl * l_ndl * area_light_area) / d2;
                        accumulated_radiance += throughput * float3(20, 20, 20)
                                             * (rec.mat.albedo / PI_VAL) * G;
                    }
                }

                // Cosine-weighted indirect sample (ONB construction)
                float3 local = cosine_sample_hemisphere_stable(state);
                float3 w     = rec.normal;
                float3 u_v   = normalize(cross(abs(w.x) > 0.1 ? float3(0, 1, 0) : float3(1, 0, 0), w));
                float3 v_v   = cross(w, u_v);
                ray_dir  = normalize(u_v * local.x + v_v * local.y + w * local.z);
                ray_orig = rec.p + rec.normal * 0.001f;
                throughput *= rec.mat.albedo;

                // Russian roulette path termination
                float p_rr = max(throughput.x, max(throughput.y, throughput.z));
                if (p_rr < 0.0001f || pcg32_random(state) > p_rr) break;
                throughput *= (1.0f / max(0.0001f, p_rr));
            }

            // B-1 (2026-12-01) One line for all three materials, placed after the
            // if/else chain. NEE lives only in the Lambertian branch, so "was the
            // previous bounce specular" is exactly "was it not Lambertian".
            // EMISSIVE never reaches here (it breaks above), and a path killed by
            // Russian roulette does not need the flag.
            prev_was_specular = (rec.mat.type == METAL || rec.mat.type == DIELECTRIC);
        }
        pixel_col += accumulated_radiance;
    }

    // Write final pixel color (averaged over SPP samples)
    device float* f_out = (device float*)output;
    int idx = ((int)gid.y * 116 + (int)gid.x) * 3;
    f_out[idx + 0] = pixel_col.x / float(SPP);
    f_out[idx + 1] = pixel_col.y / float(SPP);
    f_out[idx + 2] = pixel_col.z / float(SPP);
}
