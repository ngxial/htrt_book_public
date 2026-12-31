// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

#ifndef Uniforms_h
#define Uniforms_h

#import <Foundation/Foundation.h>
#import <simd/simd.h>
#include <stddef.h>   // A-10: offsetof

// --- ( 16-byte ) ---

// Header: 32 bytes (16 * 2)
typedef struct __attribute__((packed)) {
    uint32_t wall_count;
    uint32_t sphere_count;
    uint32_t triangle_count;    
    uint32_t bvh_node_count;
    uint32_t bvh_primitive_count;
    uint32_t padding[3];        // 32 bytes
} SceneHeaderBinary;



typedef struct __attribute__((packed)) {
    float v0[3], v1[3], v2[3];  // 36 bytes
    float n0[3], n1[3], n2[3];  // 36 bytes
} SceneTriangleBinary;



// ...
typedef struct __attribute__((packed)) {
    float center[3];
    float radius;
    float albedo[3];
    uint32_t material_type;
} SceneSphereBinary;

typedef struct __attribute__((packed)) {
    float min_p[3];
    float padding1;
    float max_p[3];
    float padding2;
    float color[3];
    uint32_t material_type;
} SceneWallBinary;

typedef struct __attribute__((packed)) {
    float min_and_left[4];
    float max_and_right[4];
} BVHNodeBinary;

typedef struct __attribute__((packed)) {
    uint32_t primitive_type;
    uint32_t primitive_index;
    float padding[2];
} BVHPrimitiveBinary;

// ================================================================
// A-10 (2026-12-01) Compile-time guards for the binary scene contract.
//
// These six structs are the wire format shared by three independent
// codebases: this one (ObjC), cornell_win.cu and cornell_jetson.cu (CUDA),
// and aabb.metal (MSL). Nothing used to check that the four agree. The CUDA
// side is the consumer and it computes section offsets from the header counts
// times hard-coded 48 / 32 / 16 / 72, so a layout change here would surface
// over there, as a corrupt scene rather than as an error.
//
// Why offsetof and not just sizeof: every one of these structs can have two
// same-sized fields transposed without sizeof changing at all.
// SceneTriangleBinary is the extreme case -- all six members are float[3], so
// any permutation still measures 72, and swapping v0 with n0 would feed
// normals in as positions. sizeof alone would pass that.
//
// If a field is added or reordered, these asserts fail at compile time. That
// is the intent: they are a reminder that the other three ends must change too.
// ================================================================

// --- SceneHeaderBinary: 32 bytes ---
_Static_assert(sizeof(SceneHeaderBinary) == 32, "SceneHeaderBinary must be 32 bytes");
_Static_assert(offsetof(SceneHeaderBinary, wall_count)          ==  0, "header.wall_count offset");
_Static_assert(offsetof(SceneHeaderBinary, sphere_count)        ==  4, "header.sphere_count offset");
_Static_assert(offsetof(SceneHeaderBinary, triangle_count)      ==  8, "header.triangle_count offset");
_Static_assert(offsetof(SceneHeaderBinary, bvh_node_count)      == 12, "header.bvh_node_count offset");
_Static_assert(offsetof(SceneHeaderBinary, bvh_primitive_count) == 16, "header.bvh_primitive_count offset");

// --- SceneTriangleBinary: 72 bytes ---
_Static_assert(sizeof(SceneTriangleBinary) == 72, "SceneTriangleBinary must be 72 bytes");
_Static_assert(offsetof(SceneTriangleBinary, v0) ==  0, "triangle.v0 offset");
_Static_assert(offsetof(SceneTriangleBinary, v1) == 12, "triangle.v1 offset");
_Static_assert(offsetof(SceneTriangleBinary, v2) == 24, "triangle.v2 offset");
_Static_assert(offsetof(SceneTriangleBinary, n0) == 36, "triangle.n0 offset");
_Static_assert(offsetof(SceneTriangleBinary, n1) == 48, "triangle.n1 offset");
_Static_assert(offsetof(SceneTriangleBinary, n2) == 60, "triangle.n2 offset");

// --- SceneSphereBinary: 32 bytes ---
_Static_assert(sizeof(SceneSphereBinary) == 32, "SceneSphereBinary must be 32 bytes");
_Static_assert(offsetof(SceneSphereBinary, center)        ==  0, "sphere.center offset");
_Static_assert(offsetof(SceneSphereBinary, radius)        == 12, "sphere.radius offset");
_Static_assert(offsetof(SceneSphereBinary, albedo)        == 16, "sphere.albedo offset");
_Static_assert(offsetof(SceneSphereBinary, material_type) == 28, "sphere.material_type offset");

// --- SceneWallBinary: 48 bytes ---
_Static_assert(sizeof(SceneWallBinary) == 48, "SceneWallBinary must be 48 bytes");
_Static_assert(offsetof(SceneWallBinary, min_p)         ==  0, "wall.min_p offset");
_Static_assert(offsetof(SceneWallBinary, padding1)      == 12, "wall.padding1 offset");
_Static_assert(offsetof(SceneWallBinary, max_p)         == 16, "wall.max_p offset");
_Static_assert(offsetof(SceneWallBinary, padding2)      == 28, "wall.padding2 offset");
_Static_assert(offsetof(SceneWallBinary, color)         == 32, "wall.color offset");
_Static_assert(offsetof(SceneWallBinary, material_type) == 44, "wall.material_type offset");

// --- BVHNodeBinary: 32 bytes ---
_Static_assert(sizeof(BVHNodeBinary) == 32, "BVHNodeBinary must be 32 bytes");
_Static_assert(offsetof(BVHNodeBinary, min_and_left)  ==  0, "bvhnode.min_and_left offset");
_Static_assert(offsetof(BVHNodeBinary, max_and_right) == 16, "bvhnode.max_and_right offset");

// --- BVHPrimitiveBinary: 16 bytes ---
_Static_assert(sizeof(BVHPrimitiveBinary) == 16, "BVHPrimitiveBinary must be 16 bytes");
_Static_assert(offsetof(BVHPrimitiveBinary, primitive_type)  == 0, "bvhprim.primitive_type offset");
_Static_assert(offsetof(BVHPrimitiveBinary, primitive_index) == 4, "bvhprim.primitive_index offset");
_Static_assert(offsetof(BVHPrimitiveBinary, padding)         == 8, "bvhprim.padding offset");

@interface Uniforms : NSObject
// @property (nonatomic, assign) vector_float3 cameraOrigin, lowerLeftCorner, horizontal, vertical, lightPos;
@property (nonatomic, assign) NSUInteger width, height;
@property (nonatomic, strong) NSArray *walls, *spheres;
@property (nonatomic, strong) NSData *triangleData; 



@property (nonatomic, assign) simd_float3 cameraOrigin;
@property (nonatomic, assign) simd_float3 lowerLeftCorner;
@property (nonatomic, assign) simd_float3 horizontal;
@property (nonatomic, assign) simd_float3 vertical;
@property (nonatomic, assign) simd_float3 lightPos;




- (void)updateCameraWithEye:(simd_float3)eye lookAt:(simd_float3)lookAt vup:(simd_float3)vup vfov:(float)vfov aspect:(float)aspect;
- (NSData *)serializeSceneToBinaryWithTriangles:(NSData **)outNodes primitives:(NSData **)outPrims triangles:(NSData **)outTriangles;

@end
#endif

