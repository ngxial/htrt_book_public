// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

// ================================================================
// ray_intersection.metal
// Ray intersection function library — hit functions for all geometry types
//
// Usage: include this file in aabb.metal:
//   #include "ray_intersection.metal"
//
// Note: aabb.metal must include <metal_stdlib> first.
//       This file only opens the namespace; it does not re-include the stdlib.
//
// Unified parameter convention (consistent with hit_sphere / hit_triangle_mt):
//   ro     : float3        — ray origin
//   rd     : float3        — ray direction (should be normalized)
//   t_min  : float         — minimum valid t (avoids self-intersection)
//   t_max  : float         — current closest hit distance
//   t      : thread float& — output: hit t value
//   normal : thread float3& — output: face-forward normal
//   returns: bool          — true if hit
//
// All functions include:
//   1. Early exit (reduces unnecessary floating-point operations)
//   2. Face-forward (normal always points toward ray origin)
//   3. Metal inline keyword (avoids function-call overhead)
// ================================================================

// Do not re-include <metal_stdlib> (handled by aabb.metal)
// Only open the namespace so dot/cross/length etc. are visible
using namespace metal;

// ---------------------------------------------------------------
// 1. Ray-Plane
//    Plane defined by anchor point p0 and normal plane_n
//    Use case: infinite plane (base type for Cornell Box walls)
// ---------------------------------------------------------------
inline bool hit_plane(float3 ro, float3 rd,
                      float3 p0, float3 plane_n,
                      float t_min, float t_max,
                      thread float  &t,
                      thread float3 &normal)
{
    float denom = dot(rd, plane_n);
    if (abs(denom) < 1e-8f) return false; // ray parallel to plane

    float temp = dot(p0 - ro, plane_n) / denom;
    if (temp < t_min || temp > t_max) return false;

    t = temp;
    // Face-forward: normal always points toward ray origin
    normal = (denom < 0.0f) ? plane_n : -plane_n;
    return true;
}

// ---------------------------------------------------------------
// 2. Ray-Disk
//    Disk defined by center, normal disk_n, and radius r
//    Use case: cylinder end caps, circular light sources
// ---------------------------------------------------------------
inline bool hit_disk(float3 ro, float3 rd,
                     float3 center, float3 disk_n, float r,
                     float t_min, float t_max,
                     thread float  &t,
                     thread float3 &normal)
{
    float denom = dot(rd, disk_n);
    if (abs(denom) < 1e-8f) return false;

    float temp = dot(center - ro, disk_n) / denom;
    if (temp < t_min || temp > t_max) return false;

    float3 p = ro + rd * temp;
    if (length(p - center) > r) return false; // outside disk radius

    t = temp;
    normal = (denom < 0.0f) ? disk_n : -disk_n;
    return true;
}

// ---------------------------------------------------------------
// 3. Ray-AABB (exact version, computes normal)
//    Equivalent to hit_wall_logic in aabb.metal, unified naming
//    Use case: walls, boxes (Cornell Box)
// ---------------------------------------------------------------
inline bool hit_aabb(float3 ro, float3 rd,
                     float3 bmin, float3 bmax,
                     float t_min, float t_max,
                     thread float  &t,
                     thread float3 &normal)
{
    float3 inv_rd = 1.0f / (rd + 1e-9f); // guard against division by zero
    float3 t0     = (bmin - ro) * inv_rd;
    float3 t1     = (bmax - ro) * inv_rd;
    float3 tsmall = min(t0, t1);
    float3 tbig   = max(t0, t1);

    float ta = max(max(tsmall.x, tsmall.y), max(tsmall.z, t_min));
    float tb = min(min(tbig.x,   tbig.y),   min(tbig.z,   t_max));

    if (ta > tb || tb < 0.0f) return false;

    t = (ta > t_min) ? ta : tb;
    if (t < t_min || t > t_max) return false;

    // Determine which face was hit and assign outward normal
    float3 p   = ro + rd * t;
    const float eps = 1e-3f;
    if      (abs(p.x - bmin.x) < eps) normal = float3(-1, 0, 0);
    else if (abs(p.x - bmax.x) < eps) normal = float3( 1, 0, 0);
    else if (abs(p.y - bmin.y) < eps) normal = float3( 0,-1, 0);
    else if (abs(p.y - bmax.y) < eps) normal = float3( 0, 1, 0);
    else if (abs(p.z - bmin.z) < eps) normal = float3( 0, 0,-1);
    else                              normal = float3( 0, 0, 1);

    // Face-forward
    if (dot(rd, normal) > 0.0f) normal = -normal;
    return true;
}

// ---------------------------------------------------------------
// 4. Ray-Sphere (same logic as hit_sphere in aabb.metal, compact form)
//    Use case: glass ball, metal ball
// ---------------------------------------------------------------
inline bool hit_sphere_ri(float3 center, float radius,
                           float3 ro, float3 rd,
                           float t_min, float t_max,
                           thread float  &t,
                           thread float3 &normal)
{
    float3 oc   = ro - center;
    float  a    = dot(rd, rd);
    float  b    = dot(oc, rd);
    float  c    = dot(oc, oc) - radius * radius;
    float  disc = b * b - a * c;
    if (disc < 0.0f) return false;

    float sqrtd = sqrt(disc);
    float temp  = (-b - sqrtd) / a;
    if (temp < t_min || temp > t_max) {
        temp = (-b + sqrtd) / a;
        if (temp < t_min || temp > t_max) return false;
    }

    t = temp;
    float3 out_n = (ro + rd * t - center) / radius;
    // Face-forward
    normal = (dot(rd, out_n) < 0.0f) ? out_n : -out_n;
    return true;
}

// ---------------------------------------------------------------
// 5. Ray-Cylinder (closed, Y-axis aligned, base at y=0, top at y=h)
//    Use case: cylindrical geometry (not currently used in Cornell Box)
// ---------------------------------------------------------------
inline bool hit_cylinder(float3 center, // center of base disk
                          float radius,
                          float height,
                          float3 ro, float3 rd,
                          float t_min, float t_max,
                          thread float  &t,
                          thread float3 &normal)
{
    // Translate ray into cylinder-local coordinates
    float3 oc = ro - center;

    // Sub-problem 1: lateral surface (xz components only)
    float a    = rd.x * rd.x + rd.z * rd.z;
    float b    = 2.0f * (oc.x * rd.x + oc.z * rd.z);
    float c    = oc.x * oc.x + oc.z * oc.z - radius * radius;
    float disc = b * b - 4.0f * a * c;

    float  best_t = t_max;
    float3 best_n = float3(0, 1, 0);
    bool   hit    = false;

    if (disc >= 0.0f && abs(a) > 1e-8f) {
        float sqrtd = sqrt(disc);
        float t1 = (-b - sqrtd) / (2.0f * a);
        float t2 = (-b + sqrtd) / (2.0f * a);
        // Take the smallest positive root where P.y is within [0, height]
        for (int k = 0; k < 2; k++) {
            float tk = (k == 0) ? t1 : t2;
            if (tk < t_min || tk >= best_t) continue;
            float py = oc.y + rd.y * tk;
            if (py < 0.0f || py > height) continue;
            best_t = tk;
            float3 p = oc + rd * tk;
            best_n = normalize(float3(p.x, 0.0f, p.z));
            hit = true;
        }
    }

    // Sub-problem 2: end caps (Ray-Disk)
    if (abs(rd.y) > 1e-8f) {
        // Bottom cap at y = 0
        float tc = -oc.y / rd.y;
        if (tc > t_min && tc < best_t) {
            float3 p = oc + rd * tc;
            if (p.x*p.x + p.z*p.z <= radius*radius) {
                best_t = tc;
                best_n = float3(0, -1, 0);
                hit    = true;
            }
        }
        // Top cap at y = height
        float tc2 = (height - oc.y) / rd.y;
        if (tc2 > t_min && tc2 < best_t) {
            float3 p = oc + rd * tc2;
            if (p.x*p.x + p.z*p.z <= radius*radius) {
                best_t = tc2;
                best_n = float3(0, 1, 0);
                hit    = true;
            }
        }
    }

    if (!hit) return false;
    t = best_t;
    // Face-forward
    normal = (dot(rd, best_n) < 0.0f) ? best_n : -best_n;
    return true;
}

// ---------------------------------------------------------------
// 6. Ray-Triangle (Möller-Trumbore + Phong Normal Interpolation)
//    Same logic as hit_triangle_mt in aabb.metal; kept for compatibility
//    Use case: triangle meshes (96,966 triangles in Horse.obj)
// ---------------------------------------------------------------
inline bool hit_triangle_ri(float3 v0, float3 v1, float3 v2,
                              float3 n0, float3 n1, float3 n2, // vertex normals (pass (0,1,0) if none)
                              float3 ro, float3 rd,
                              float t_min, float t_max,
                              thread float  &t,
                              thread float3 &normal)
{
    float3 edge1 = v1 - v0;
    float3 edge2 = v2 - v0;
    float3 h = cross(rd, edge2);
    float  a = dot(edge1, h);

    if (abs(a) < 1e-9f) return false; // ray parallel to triangle

    float  f    = 1.0f / a;
    float3 tvec = ro - v0;
    float  u    = f * dot(tvec, h);
    if (u < 0.0f || u > 1.0f) return false;

    float3 qvec = cross(tvec, edge1);
    float  v    = f * dot(rd, qvec);
    if (v < 0.0f || u + v > 1.0f) return false;

    float temp = f * dot(edge2, qvec);
    if (temp < t_min || temp > t_max) return false;

    t = temp;
    // Phong normal interpolation + face-forward
    float  w        = 1.0f - u - v;
    float3 interp_n = normalize(w * n0 + u * n1 + v * n2);
    normal = (dot(interp_n, rd) < 0.0f) ? interp_n : -interp_n;
    return true;
}

// ---------------------------------------------------------------
// 7. Ray-AABB fast test (for BVH node traversal, no normal)
//    Same as hit_aabb_check in aabb.metal
// ---------------------------------------------------------------
inline bool hit_aabb_fast(float3 ro, float3 rd,
                           float3 bmin, float3 bmax,
                           float t_min, float t_max)
{
    float3 expanded_min = bmin - float3(1e-4f);
    float3 expanded_max = bmax + float3(1e-4f);
    float3 inv_rd = 1.0f / (rd + 1e-9f);
    float3 t0 = (expanded_min - ro) * inv_rd;
    float3 t1 = (expanded_max - ro) * inv_rd;
    float ta = max(max(min(t0.x, t1.x), min(t0.y, t1.y)),
                   max(min(t0.z, t1.z), t_min));
    float tb = min(min(max(t0.x, t1.x), max(t0.y, t1.y)),
                   min(max(t0.z, t1.z), t_max));
    return ta <= tb && tb > t_min;
}

// ================================================================
// How to add a new geometry type
// ================================================================
//
// 1. Add a hit_XXX function in this file, following the unified parameter convention.
// 2. Add a corresponding integer type constant in Uniforms.h:
//    ex. #define PRIM_TYPE_CYLINDER 3
// 3. Add a dispatch branch in the BVH leaf node section of aabb.metal:
//    else if (p.type == PRIM_TYPE_CYLINDER) {
//        hit_cylinder(cyl_center, cyl_r, cyl_h, ro, rd, ...);
//    }
// 4. Serialize the new geometry data in Uniforms.m (scene builder).
//
// No changes to the BVH construction logic are needed —
// just provide a valid AABB (min_p / max_p) for the new primitive.
// ================================================================
