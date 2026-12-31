// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public


// Uniforms.m
//DEFAULT VERSION
#import "Uniforms.h"

#define ASSET_PATH @"/tmp/rt_assets/horse_scene.bin"

// ---------------------------------------------------------
// SCENE_MODE aabb.metal / MetalViewController.m
// 1 = Ch 3: Empty Cornell Box 5 walls + area light
//   2 = Ch 4: + Glass Ball + Metal Ball
//   3 = Ch 5: + Short Box + Tall Box
// 4 = Ch 6: + Horse.obj / BVH
// rawWalls
// [0] ( ) [1] ( ) [2]
// [3] [4] [5]
//   [6] Tall Box  [7] Short Box
// Mode 1,2 6
// Mode 3,4 8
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
#define WALL_COUNT_FOR_MODE ((SCENE_MODE >= 3) ? 8 : 6)


typedef struct __attribute__((packed)) {
    float x, y, z;
} Vertex3; // 12 bytes padding

// int float
typedef union {
    float f;
    int i;
} BitCast;

// int float
static float intToFloatBitcast(int val) {
    BitCast u;
    u.i = val;
    return u.f;
}

// simd_float3
typedef struct {
    float min_p[3];
    float max_p[3];
    float center[3];
    int type; // 0:Wall, 1:Sphere, 2:Triangle
    int originalIdx;
} BuildPrim;

//typedef struct { float x, y, z; } Vertex3;
void verifyBVH(BVHNodeBinary *nodes, int nodeCount, SceneTriangleBinary *tris, int triCount) {
    printf("\n--- BVH Integrity Check Start ---\n");
    int leafNodes = 0, totalTrisIndexed = 0, errorCount = 0;

    for (int i = 0; i < nodeCount; i++) {
        BVHNodeBinary node = nodes[i];

        // 1.
        int leftVal = *(int *)&node.min_and_left[3];
        int rightVal = *(int *)&node.max_and_right[3];

        if (leftVal < 0) { 
            leafNodes++;
            int triOffset = -leftVal - 1; // -(leafStart + 1)
            int count = rightVal;
            totalTrisIndexed += count;

            for (int t = 0; t < count; t++) {
                if (triOffset + t >= triCount) { errorCount++; continue; }
                SceneTriangleBinary tri = tris[triOffset + t];

                // (v0, v1, v2)
                float pts[3][3] = {
                    {tri.v0[0], tri.v0[1], tri.v0[2]},
                    {tri.v1[0], tri.v1[1], tri.v1[2]},
                    {tri.v2[0], tri.v2[1], tri.v2[2]}
                };

                // change 0.1f to 2.0f
                for (int p = 0; p < 3; p++) {
                    for (int axis = 0; axis < 3; axis++) {
                        if (pts[p][axis] < node.min_and_left[axis] - 2.0f ||
                            pts[p][axis] > node.max_and_right[axis] + 2.0f) {
                            if (errorCount < 5) {
                                printf("[WARN] Node %d: Tri %d (v%d) out of bounds! Axis %d: %f not in [%f, %f]\n",
                                       i, triOffset+t, p, axis, pts[p][axis],
                                       node.min_and_left[axis], node.max_and_right[axis]);
                            }
                            errorCount++;
                        }
                    }
                }
            }
        }
    }
    printf("--- BVH Report: nodes:%d leaves:%d indexed_tris:%d/%d errors:%d ---\n",
           nodeCount, leafNodes, totalTrisIndexed, triCount, errorCount);
}

@implementation Uniforms

- (instancetype)init {
    self = [super init];
    if (self) {
        _cameraOrigin = (vector_float3){278, 278, -800};
        _lightPos = (vector_float3){278, 548, 279};

        [self updateCameraWithEye:(simd_float3){278, 278, -800}
                           lookAt:(simd_float3){278, 278, 200}
                              vup:(simd_float3){0, 1, 0}
                             vfov:40.0f
                           aspect:800.0f/600.0f];

        // SCENE_MODE
        // Mode 1: empty Cornell Box
        // Mode 2, 3: Glass Ball + Metal Ball
        // Mode 4: Glass Ball Metal Ball Horse
#if SCENE_MODE == 2 || SCENE_MODE == 3
        _spheres = @[
            // 0 material_type=2 (DIELECTRIC)
            @{ @"center": @[@150, @100, @100],
               @"radius": @100,
               @"albedo": @[@1.0, @1.0, @1.0],
               @"material_type": @2 },
            // 1 material_type=1 (METAL)
            @{ @"center": @[@400, @100, @200],
               @"radius": @100,
               @"albedo": @[@0.8, @0.8, @0.8],
               @"material_type": @1 }
        ];
#elif SCENE_MODE >= 4
        // Mode 4 Metal Ball Horse.obj
        _spheres = @[
            @{ @"center": @[@150, @100, @100],
               @"radius": @100,
               @"albedo": @[@1.0, @1.0, @1.0],
               @"material_type": @2 }
        ];
#else
        // Mode 1
        _spheres = @[];
#endif
    }
    return self;
}


- (NSData *)serializeSceneToBinaryWithTriangles:(NSData **)outNodes
                                     primitives:(NSData **)outPrims
                                      triangles:(NSData **)outTriangles {

    // Mode 4 horse_scene.bin HTTP server URL
    // Mode 1–3 per-mode mode
    NSString *cachePath = (SCENE_MODE >= 4)
        ? @"/tmp/rt_assets/horse_scene.bin"
        : [NSString stringWithFormat:@"/tmp/rt_assets/horse_scene_m%d.bin", SCENE_MODE];
    const uint32_t expectedTriCount = (SCENE_MODE >= 4) ? 96966 : 0;

    // 2.
    NSData *cachedData = [NSData dataWithContentsOfFile:cachePath];
    if (cachedData && cachedData.length > sizeof(SceneHeaderBinary)) {
        SceneHeaderBinary *h = (SceneHeaderBinary *)cachedData.bytes;
        // Mode 4
        // Mode 1–3 wall_count bvh_node_count == 0 horse
        BOOL cacheValid = (SCENE_MODE >= 4)
            ? (h->triangle_count == expectedTriCount)
            : (h->wall_count == WALL_COUNT_FOR_MODE && h->bvh_node_count == 0);
        if (cacheValid) {
            NSLog(NSLocalizedString(@"CACHE_HIT", nil), cachePath);

            NSUInteger offset = sizeof(SceneHeaderBinary);
            NSUInteger baseSceneSize = offset + (h->wall_count * 48) + (h->sphere_count * 32);
            NSData *sceneData = [cachedData subdataWithRange:NSMakeRange(0, baseSceneSize)];
            offset = baseSceneSize;

#if SCENE_MODE >= 4
            NSUInteger nodesSize = h->bvh_node_count * sizeof(BVHNodeBinary);
            if (outNodes) *outNodes = [cachedData subdataWithRange:NSMakeRange(offset, nodesSize)];
            offset += nodesSize;

            NSUInteger primsSize = h->bvh_primitive_count * sizeof(BVHPrimitiveBinary);
            if (outPrims) *outPrims = [cachedData subdataWithRange:NSMakeRange(offset, primsSize)];
            offset += primsSize;

            NSUInteger triSize = h->triangle_count * sizeof(SceneTriangleBinary);
            if (outTriangles) *outTriangles = [cachedData subdataWithRange:NSMakeRange(offset, triSize)];
#endif
            return sceneData;
        }
    }

    // 3.
    NSLog(NSLocalizedString(@"CACHE_MISS_BUILDING", nil));
    NSMutableArray *buildPrims = [NSMutableArray array];

    // --- ---
    float rawWalls[8][10] = {
        {0,0,0, 1,556,559.2, 0.6,0.1,0.1, 0}, {555,0,0, 556,556,559.2, 0.1,0.6,0.1, 0},
        {0,0,558.2, 556,556,559.2, 0.73,0.73,0.73, 0}, {0,0,0, 556,1,559.2, 0.73,0.73,0.73, 0},
        {0,555,0, 556,556,559.2, 0.73,0.73,0.73, 0}, {213,554.1,227, 343,555,332, 20,20,20, 3},
        {265,0,330, 430,330,495, 0.65,0.45,0.30, 0}, {80,0,250, 245,165,415, 0.65,0.45,0.30, 0}
    };
    for (int i=0; i < WALL_COUNT_FOR_MODE; i++) {
        BuildPrim *p = malloc(sizeof(BuildPrim));
        for(int j=0; j<3; j++) {
            p->min_p[j] = rawWalls[i][j]; p->max_p[j] = rawWalls[i][j+3];
            p->center[j] = (p->min_p[j] + p->max_p[j])*0.5f;
        }
        p->type = 0; p->originalIdx = i;
        [buildPrims addObject:[NSValue valueWithPointer:p]];
    }

    // --- ---
    for (int i=0; i<self.spheres.count; i++) {
        NSDictionary *sDict = self.spheres[i];
        BuildPrim *p = malloc(sizeof(BuildPrim));
        NSArray *c = sDict[@"center"]; float r = [sDict[@"radius"] floatValue];
        for(int j=0; j<3; j++) {
            float val = [c[j] floatValue];
            p->center[j] = val; p->min_p[j] = val - r; p->max_p[j] = val + r;
        }
        p->type = 1; p->originalIdx = i;
        [buildPrims addObject:[NSValue valueWithPointer:p]];
    }

    // --- Horse.obj ( ) ---
    NSString *objPath = [[NSBundle mainBundle] pathForResource:@"horse" ofType:@"obj"];
    if (!objPath) objPath = [[NSBundle mainBundle].bundlePath stringByAppendingPathComponent:@"horse.obj"];
    NSString *content = [NSString stringWithContentsOfFile:objPath encoding:NSUTF8StringEncoding error:nil];
    NSArray *lines = [content componentsSeparatedByString:@"\n"];

    NSMutableArray<NSValue *> *tempV = [NSMutableArray array];
    NSMutableArray<NSValue *> *tempVN = [NSMutableArray array]; 
    struct Face { int v[3]; int vn[3]; }; 
    NSMutableArray<NSValue *> *tempF = [NSMutableArray array];

    for (NSString *line in lines) {
        if ([line hasPrefix:@"v "]) {
            float x, y, z, scale = 1500.0f;
            sscanf([line UTF8String], "v %f %f %f", &x, &y, &z);
            // 90 (x' = -y, y' = x)
            float rotatedX = -y;
            float rotatedY = x;
            Vertex3 v = {
                rotatedX * scale + 400.0f,  // X
                z * scale + 120.0f,         
                -rotatedY * scale + 100.0f  
            };
            [tempV addObject:[NSValue valueWithBytes:&v objCType:@encode(Vertex3)]];
        } else if ([line hasPrefix:@"vn "]) {
            float nx, ny, nz;
            sscanf([line UTF8String], "vn %f %f %f", &nx, &ny, &nz);
            // 90
            float rotatedNX = -ny;
            float rotatedNY = nx;
            Vertex3 fn = { rotatedNX, nz, -rotatedNY }; 
            [tempVN addObject:[NSValue valueWithBytes:&fn objCType:@encode(Vertex3)]];
        } else if ([line hasPrefix:@"f "]) {
            struct Face f = {0};
            const char* cLine = [line UTF8String];
            // v/vt/vn v//vn
            if (sscanf(cLine, "f %d/%*d/%d %d/%*d/%d %d/%*d/%d", &f.v[0], &f.vn[0], &f.v[1], &f.vn[1], &f.v[2], &f.vn[2]) == 6 ||
                sscanf(cLine, "f %d//%d %d//%d %d//%d", &f.v[0], &f.vn[0], &f.v[1], &f.vn[1], &f.v[2], &f.vn[2]) == 6) {

            } else if (sscanf(cLine, "f %d %d %d", &f.v[0], &f.v[1], &f.v[2]) == 3) {
                f.vn[0] = f.vn[1] = f.vn[2] = 0; 
            }
            for(int j=0; j<3; j++) {
                f.v[j]--;
                f.vn[j] = (f.vn[j] > 0) ? f.vn[j] - 1 : 0; // OBJ 1-based to 0-based
            }
            [tempF addObject:[NSValue valueWithBytes:&f objCType:@encode(struct Face)]];
        }
    }

    // --- AABB ---
    NSMutableData *triData = [NSMutableData data];
    for (int i=0; i < tempF.count; i++) {
        struct Face f; [tempF[i] getValue:&f];
        SceneTriangleBinary stb = {0};
        Vertex3 v[3], n[3];

        BuildPrim *p = malloc(sizeof(BuildPrim));
        p->min_p[0] = p->min_p[1] = p->min_p[2] = 1e10f;
        p->max_p[0] = p->max_p[1] = p->max_p[2] = -1e10f;

        for(int j=0; j<3; j++) {
            [tempV[f.v[j]] getValue:&v[j]];
            // AABB
            p->min_p[0] = fminf(p->min_p[0], v[j].x); p->max_p[0] = fmaxf(p->max_p[0], v[j].x);
            p->min_p[1] = fminf(p->min_p[1], v[j].y); p->max_p[1] = fmaxf(p->max_p[1], v[j].y);
            p->min_p[2] = fminf(p->min_p[2], v[j].z); p->max_p[2] = fmaxf(p->max_p[2], v[j].z);

            // tempVN
            if (tempVN.count > f.vn[j]) {
                [tempVN[f.vn[j]] getValue:&n[j]];
            } else {
                n[j] = (Vertex3){0, 1, 0};
            }
        }

        for(int k=0; k<3; k++) p->center[k] = (p->min_p[k] + p->max_p[k]) * 0.5f;


        stb.v0[0] = v[0].x; stb.v0[1] = v[0].y; stb.v0[2] = v[0].z;
        stb.v1[0] = v[1].x; stb.v1[1] = v[1].y; stb.v1[2] = v[1].z;
        stb.v2[0] = v[2].x; stb.v2[1] = v[2].y; stb.v2[2] = v[2].z;
        stb.n0[0] = n[0].x; stb.n0[1] = n[0].y; stb.n0[2] = n[0].z;
        stb.n1[0] = n[1].x; stb.n1[1] = n[1].y; stb.n1[2] = n[1].z;
        stb.n2[0] = n[2].x; stb.n2[1] = n[2].y; stb.n2[2] = n[2].z;

        [triData appendBytes:&stb length:sizeof(SceneTriangleBinary)];
        p->type = 2;
        p->originalIdx = i;
        [buildPrims addObject:[NSValue valueWithPointer:p]];
    }

    // --- BVH Mode 4 ---
    NSMutableArray *nodes = [NSMutableArray array], *leafPrims = [NSMutableArray array];
#if SCENE_MODE >= 4
    [self buildBVHWithPrims:buildPrims range:NSMakeRange(0, buildPrims.count) nodes:nodes leafPrims:leafPrims depth:0];


    int nodeCount = (int)nodes.count;
    BVHNodeBinary *checkNodes = malloc(sizeof(BVHNodeBinary) * nodeCount);
    for(int i = 0; i < nodeCount; i++) [nodes[i] getValue:&checkNodes[i]];
    verifyBVH(checkNodes, nodeCount, (SceneTriangleBinary *)triData.bytes, (int)(triData.length / sizeof(SceneTriangleBinary)));
    free(checkNodes);
#endif

    // --- ---
    NSMutableData *sceneData = [NSMutableData data];
    SceneHeaderBinary header = {
        (uint32_t)WALL_COUNT_FOR_MODE,
        (uint32_t)self.spheres.count,
#if SCENE_MODE >= 4
        // Mode 4: BVH + triangles
        (uint32_t)tempF.count,
        (uint32_t)nodes.count,
        (uint32_t)leafPrims.count,
#else
        // Mode 1–3: SYNC_SCENE BVH counts 0 Worker
        0, 0, 0,
#endif
        {0,0,0}
    };
    [sceneData appendBytes:&header length:sizeof(SceneHeaderBinary)];

    for(int i=0; i < WALL_COUNT_FOR_MODE; i++){
        SceneWallBinary w = { {rawWalls[i][0],rawWalls[i][1],rawWalls[i][2]}, 0, {rawWalls[i][3],rawWalls[i][4],rawWalls[i][5]}, 0, {rawWalls[i][6],rawWalls[i][7],rawWalls[i][8]}, (uint32_t)rawWalls[i][9] };
        [sceneData appendBytes:&w length:sizeof(SceneWallBinary)];
    }
    for (NSDictionary *sDict in self.spheres) {
        SceneSphereBinary s = {0};
        NSArray *c = sDict[@"center"], *a = sDict[@"albedo"];
        for(int j=0; j<3; j++) { s.center[j] = [c[j] floatValue]; s.albedo[j] = [a[j] floatValue]; }
        s.radius = [sDict[@"radius"] floatValue]; s.material_type = (uint32_t)[sDict[@"material_type"] unsignedIntValue];
        [sceneData appendBytes:&s length:sizeof(SceneSphereBinary)];
    }

    NSMutableData *nodesData = [NSMutableData data];
    for (NSValue *v in nodes) { BVHNodeBinary n; [v getValue:&n]; [nodesData appendBytes:&n length:sizeof(BVHNodeBinary)]; }

    NSMutableData *primsData = [NSMutableData data];
    for (NSValue *v in leafPrims) { BVHPrimitiveBinary p; [v getValue:&p]; [primsData appendBytes:&p length:sizeof(BVHPrimitiveBinary)]; }

    if (outNodes) *outNodes = nodesData;
    if (outPrims) *outPrims = primsData;
    if (outTriangles) *outTriangles = triData;

    // --- ( logic ) ---
    NSMutableData *allData = [NSMutableData data];
    [allData appendData:sceneData]; // Header, Walls, Spheres
    [allData appendData:nodesData];
    [allData appendData:primsData];
    [allData appendData:triData];

    // 4. HTTP
    // (NetworkServer )
    [[NSFileManager defaultManager] createDirectoryAtPath:[cachePath stringByDeletingLastPathComponent]
                              withIntermediateDirectories:YES attributes:nil error:nil];

    [allData writeToFile:cachePath atomically:YES];
    NSLog(NSLocalizedString(@"CACHE_SAVED", nil),
          cachePath, (float)allData.length / 1024.0f / 1024.0f);


    if (outNodes) *outNodes = nodesData;
    if (outPrims) *outPrims = primsData;
    if (outTriangles) *outTriangles = triData;

    return sceneData;
}

- (int)buildBVHWithPrims:(NSMutableArray *)prims range:(NSRange)range nodes:(NSMutableArray *)nodes leafPrims:(NSMutableArray *)leafPrims depth:(int)depth {
    BVHNodeBinary node = {0};
    float min_b[3] = {1e10f, 1e10f, 1e10f}, max_b[3] = {-1e10f, -1e10f, -1e10f};

    for (NSUInteger i = range.location; i < NSMaxRange(range); i++) {
        BuildPrim *p = [prims[i] pointerValue];
        for(int j=0; j<3; j++) {
            min_b[j] = fminf(min_b[j], p->min_p[j]);
            max_b[j] = fmaxf(max_b[j], p->max_p[j]);
        }
    }

    int nodeIdx = (int)nodes.count;
    [nodes addObject:[NSValue valueWithBytes:&node objCType:@encode(BVHNodeBinary)]];

    if (range.length <= 2 || depth >= 30) {
        int leafStart = (int)leafPrims.count;
        for (NSUInteger i = range.location; i < NSMaxRange(range); i++) {
            BuildPrim *p = [prims[i] pointerValue];
            BVHPrimitiveBinary bp = { (uint32_t)p->type, (uint32_t)p->originalIdx, {0,0} };
            [leafPrims addObject:[NSValue valueWithBytes:&bp objCType:@encode(BVHPrimitiveBinary)]];
        }
        node.min_and_left[3] = intToFloatBitcast(-(int)(leafStart + 1));
        node.max_and_right[3] = intToFloatBitcast((int)range.length);
    } else {
        int axis = depth % 3;

        // --- range ---
        NSArray *subArray = [prims subarrayWithRange:range];
        NSArray *sortedSub = [subArray sortedArrayUsingComparator:^NSComparisonResult(NSValue *a, NSValue *b) {
            BuildPrim *pa = [a pointerValue], *pb = [b pointerValue];
            if (pa->center[axis] < pb->center[axis]) return NSOrderedAscending;
            if (pa->center[axis] > pb->center[axis]) return NSOrderedDescending;
            return NSOrderedSame;
        }];
        [prims replaceObjectsInRange:range withObjectsFromArray:sortedSub];

        NSUInteger mid = range.location + range.length / 2;
        int left = [self buildBVHWithPrims:prims range:NSMakeRange(range.location, mid - range.location) nodes:nodes leafPrims:leafPrims depth:depth+1];
        int right = [self buildBVHWithPrims:prims range:NSMakeRange(mid, NSMaxRange(range) - mid) nodes:nodes leafPrims:leafPrims depth:depth+1];
        node.min_and_left[3] = intToFloatBitcast(left);
        node.max_and_right[3] = intToFloatBitcast(right);
    }

    for(int j=0; j<3; j++) {
        node.min_and_left[j] = min_b[j];
        node.max_and_right[j] = max_b[j];
    }
    [nodes replaceObjectAtIndex:nodeIdx withObject:[NSValue valueWithBytes:&node objCType:@encode(BVHNodeBinary)]];
    return nodeIdx;
}

// SIMD

- (void)updateCameraWithEye:(simd_float3)eye lookAt:(simd_float3)lookAt vup:(simd_float3)vup vfov:(float)vfov aspect:(float)aspect {
    // 1. (h)
    // 40.0 * PI / 360 (vfov/2) * PI / 180
    float theta = vfov * M_PI / 180.0f;
    float h = tan(theta / 2.0f);

    // 2. ( fwd, rgt, up)
    simd_float3 fwd = simd_normalize(lookAt - eye);      // (+Z)
    simd_float3 rgt = simd_normalize(simd_cross(vup, fwd)); // (+X)
    simd_float3 up  = simd_cross(fwd, rgt);              // (+Y)

    // 3. ( hor, ver)
    // hor = rgt * (2 * h * aspect), ver = up * (2 * h)
    self.horizontal = rgt * (2.0f * h * aspect);
    self.vertical   = up * (2.0f * h);

    // 4. (llc)
    // llc = eye + fwd - hor*0.5 - ver*0.5
    _cameraOrigin = eye;
    self.lowerLeftCorner = _cameraOrigin + fwd - (self.horizontal * 0.5f) - (self.vertical * 0.5f);

    // Log LLC (x:50~100, y:100~150, z:-799)
    #ifdef DEBUG
    NSLog(@"[DEBUG] LLC: %.2f, %.2f, %.2f", self.lowerLeftCorner.x, self.lowerLeftCorner.y, self.lowerLeftCorner.z);
    #endif;
}



@end


