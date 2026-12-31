
// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public


//
//  MetalViewController.m
//  RayTracingCS660
// macOS + SwiftUI + NSViewRepresentable
//

#import "MetalViewController.h"
#import "Uniforms.h"
#import "TileInfo.h"
#include <sys/socket.h>
#include <netinet/in.h>
#include <ifaddrs.h>
#include <arpa/inet.h>
#include <unistd.h>
#import <simd/simd.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h> // kUTTypePNG
#import "TaskManager.h"
#include <stdatomic.h>

// ---------------------------------------------------------
// SCENE_MODE aabb.metal
// 1 = Ch 3: Empty Cornell Box 5 walls + area light
//   2 = Ch 4: + Glass Ball (Earth Map) + Metal Ball
//   3 = Ch 5: + Short Box + Tall Box
// 4 = Ch 6: + Horse.obj / BVH
// aabb.metal #define SCENE_MODE
// ---------------------------------------------------------
// A build setting overrides this. In Xcode: a User-Defined setting named
// SCENE_MODE, then SCENE_MODE=$(SCENE_MODE) in GCC_PREPROCESSOR_DEFINITIONS
// (for the .m files) and in MTL_COMPILER_FLAGS as -DSCENE_MODE=$(SCENE_MODE)
// (for aabb.metal). Watch for conditional variants such as [sdk=*] at the
// TARGET level: they override the unconditional entry and silently drop the -D.
//
// The line below is only the fallback for when the build setting is absent.
// Matches cornell_win.cu:40 and cornell_jetson.cu:29.
#ifndef SCENE_MODE
#define SCENE_MODE 1
#endif

// ── Load Balancing Controls ──────────────────────────────────
// REMOTE_WORKER_ONLY: TRUE  = disable Metal Local Worker
//                     FALSE = Metal Local Worker participates
#define REMOTE_WORKER_ONLY FALSE


// SCENE_MODE_SLEEP: WHOLE SECONDS the Metal Local Worker sleeps after each
// tile, so remote CUDA Workers receive a comparable number of tiles.
//   0 = no sleep. This is the fast default and the correct one for real runs.
//   Otherwise: (remote avg tile time) - (Metal avg tile time). See below --
//   do NOT use the remote average alone, which is what this comment used to say.
//
// ---------------------------------------------------------------------------
// Recalibrated 2026-12-03 against measured data. The old table (1/2/3/4 -> 10
// /20/30/45 s) was off by more than an order of magnitude for Mode 4, because
// the Windows worker it had been tuned against was far slower than the one in
// use now. Two things changed: that build was a CUDA Debug build, which
// compiles device code with -G and runs 100x slower or worse, and the per-tile
// timings the tuning was read from were themselves garbage (the localized
// format strings did not match their arguments, so the report printed stack
// residue -- see the 2026-12-01 fix).
//
// MEASURED, Mode 4, 800x600, 48 tiles, spp=2048, bounce=6, 116x116 tiles:
//              with content    blank (screen edges)   all 48 avg
//   Metal M4      1.698 s          0.0047 s             1.274 s
//   GTX 1060      4.850 s          0.090  s             3.743 s   (Release)
//   -> the GTX 1060 is 2.86x slower per tile than the M4.
//
// WHAT THIS KNOB IS AND IS NOT.
// A pull model already balances load: the faster worker simply asks for more
// tiles, and that is correct behaviour, not a problem to fix. Sleeping here
// does not improve throughput -- it only lowers it. Its one legitimate use is
// to STAGE a particular split, which the book needs for the ch8 patchwork
// figure (metal24_wincuda24): the tile seam between two different workers is
// only visible when both contribute a comparable number of tiles.
//
// For an even split, the Metal worker's cycle (render + sleep) has to match the
// remote worker's render time:
//
//     SCENE_MODE_SLEEP = (remote avg tile time) - (Metal avg tile time)
//
// The old comment said to set it to the remote worker's average alone. That is
// the same formula with the second term dropped, which was fair when the remote
// end was 100x slower and is not fair now.
//
// Mode 4: 3.743 - 1.274 = 2.47 using the all-tile averages, or
// 4.850 - 1.698 = 3.15 using only the tiles that have content. 3 sits between
// the two and leans towards giving the remote end more tiles, which is what
// this knob is for. It must stay an INTEGER: the guard at the use site is a
// preprocessor #if, and the C preprocessor cannot evaluate a floating-point
// constant -- #if 2.5 > 0 is a compile error. The precision is not needed
// anyway; 2 gives a 53/47 split and 3 gives 47/53, both within one tile of
// even.
//
//   sleep    total for 48 tiles    split
//     0            ~46 s           Metal 75% / Win 25%   <- fastest
//     3           ~100 s           47 / 53               <- for the ch8 figure
//     45           190 s (measured) Metal 10% / Win 90%  <- the old value
//
// Modes 1 to 3 are set to 0 because there is nothing to balance: the Metal end
// renders a tile in 0.061 to 0.097 s and the whole 48-tile run takes 5 to 7
// seconds. Any sleep large enough to matter would dominate the render itself.
// Those modes also have NO measured Windows numbers yet -- only Mode 4 has been
// run on both ends. If a split is ever wanted there, measure first and apply
// the formula; do not extrapolate from the Mode 4 ratio, because modes 1 to 3
// do no BVH traversal and the two ends need not scale the same way.
//
// Measure a remote worker's average with REMOTE_WORKER_ONLY=TRUE.
// ---------------------------------------------------------------------------
#if   SCENE_MODE == 1
  #define SCENE_MODE_SLEEP 0
#elif SCENE_MODE == 2
  #define SCENE_MODE_SLEEP 0
#elif SCENE_MODE == 3
  #define SCENE_MODE_SLEEP 0
#elif SCENE_MODE == 4
  #define SCENE_MODE_SLEEP 3
#else
  #define SCENE_MODE_SLEEP 0
#endif
// ─────────────────────────────────────────────────────────────

/*
#define TILE_SIZE 100
#define PACKET_SIZE (TILE_SIZE * TILE_SIZE * 4)
#define WIDTH 800
#define HEIGHT 600
*/

// --- ---
#define TILE_SIZE 100
#define PADDING 8
#define RENDER_SIZE (TILE_SIZE + 2 * PADDING) // 116
#define RENDER_PACKET_SIZE (RENDER_SIZE * RENDER_SIZE * 3 * 4) // 161472 bytes
#define WIDTH 800
#define HEIGHT 600

// --- ---
typedef union {
    float f;
    int i;
} CPU_BitCast;

// CPU HitRecord
typedef struct {
    float t;
    simd_float3 normal;
} CPU_HitRecord;




// Server
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t msgType;
    uint32_t payloadLen;
} BinaryHeader;



// uint2 Metal
typedef struct {
    unsigned int x, y;
} uint2;

//uint2 imageSize = {WIDTH, HEIGHT};
// 800x600x3 float
float *fullResPhysicalCanvas;


// --- CPU ( Metal ) ---
typedef struct { float x,y,z; } CPU_Vec3;
typedef struct __attribute__((packed)) { // 👈 packed 72 bytes
    CPU_Vec3 v0, v1, v2;
    CPU_Vec3 n0, n1, n2;
} CPU_Triangle;




static CPU_Vec3 c_add(CPU_Vec3 a, CPU_Vec3 b) { return (CPU_Vec3){a.x+b.x, a.y+b.y, a.z+b.z}; }
static CPU_Vec3 c_sub(CPU_Vec3 a, CPU_Vec3 b) { return (CPU_Vec3){a.x-b.x, a.y-b.y, a.z-b.z}; }
static float c_dot(CPU_Vec3 a, CPU_Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static CPU_Vec3 c_cross(CPU_Vec3 a, CPU_Vec3 b) {
    return (CPU_Vec3){a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
static CPU_Vec3 c_normalize(CPU_Vec3 v) {
    float d = sqrtf(c_dot(v,v));
    return (d > 0) ? (CPU_Vec3){v.x/d, v.y/d, v.z/d} : v;
}


static BOOL cpu_hit_triangle_mt(CPU_Vec3 ro, CPU_Vec3 rd, const CPU_Triangle *tri, float t_min, float t_max, float *t, CPU_Vec3 *normal) {
    CPU_Vec3 edge1 = c_sub(tri->v1, tri->v0);
    CPU_Vec3 edge2 = c_sub(tri->v2, tri->v0);
    CPU_Vec3 h = c_cross(rd, edge2);
    float a = c_dot(edge1, h);

    // 🔍 epsilon
    if (a > -1e-10f && a < 1e-10f) return NO;

    float f = 1.0f / a;
    CPU_Vec3 s = c_sub(ro, tri->v0);
    float u = f * c_dot(s, h);
    if (u < -0.001f || u > 1.001f) return NO; // 👈 0.1%

    CPU_Vec3 q = c_cross(s, edge1);
    float v = f * c_dot(rd, q);
    if (v < -0.001f || u + v > 1.001f) return NO;

    float temp = f * c_dot(edge2, q);
    if (temp < t_min || temp > t_max) return NO;

    *t = temp;
    CPU_Vec3 geo_n = c_normalize(c_cross(edge1, edge2));
    *normal = (c_dot(geo_n, rd) < 0.0f) ? geo_n : (CPU_Vec3){-geo_n.x, -geo_n.y, -geo_n.z};
    return YES;
}

static BOOL cpu_hit_triangle_mt_DisableBackfaceCulling(CPU_Vec3 ro, CPU_Vec3 rd, const CPU_Triangle *tri, float t_min, float t_max, float *t, CPU_Vec3 *normal) {
    CPU_Vec3 v0 = tri->v0;
    CPU_Vec3 edge1 = c_sub(tri->v1, v0);
    CPU_Vec3 edge2 = c_sub(tri->v2, v0);
    CPU_Vec3 h = c_cross(rd, edge2);
    float a = c_dot(edge1, h);

    // 🔍 1
    // fabsf(a)
    if (fabsf(a) < 1e-10f) return NO;

    float f = 1.0f / a;
    CPU_Vec3 s = c_sub(ro, v0);
    float u = f * c_dot(s, h);

    // 2 0.1%
    if (u < -0.001f || u > 1.001f) return NO;

    CPU_Vec3 q = c_cross(s, edge1);
    float v = f * c_dot(rd, q);
    if (v < -0.001f || u + v > 1.001f) return NO;

    float temp = f * c_dot(edge2, q);
    if (temp < t_min || temp > t_max) return NO;

    *t = temp;

    // 🔍 3

    CPU_Vec3 geo_n = c_normalize(c_cross(edge1, edge2));
    if (c_dot(geo_n, rd) > 0.0f) {
        *normal = (CPU_Vec3){-geo_n.x, -geo_n.y, -geo_n.z};
    } else {
        *normal = geo_n;
    }
    return YES;
}


// A-15 (2026-12-10) Class extension added here only to hold renderFinished.
// It is the latch for the all-done path; see -networkServer:didReceiveBinaryResult:.
// A class extension is used rather than a header change so this fix lives in
// one file.
@interface MetalViewController ()
@property (nonatomic, assign) BOOL renderFinished;
@end

@implementation MetalViewController

// Get remote IP of a connected worker socket
- (NSString *)getRemoteIPForSocket:(CFSocketNativeHandle)sockfd {
    struct sockaddr_storage addr;
    socklen_t len = sizeof(addr);
    if (getpeername((int)sockfd, (struct sockaddr *)&addr, &len) == 0) {
        char ipstr[INET6_ADDRSTRLEN];
        if (addr.ss_family == AF_INET) {
            struct sockaddr_in *s = (struct sockaddr_in *)&addr;
            inet_ntop(AF_INET, &s->sin_addr, ipstr, sizeof(ipstr));
            return [NSString stringWithUTF8String:ipstr];
        } else if (addr.ss_family == AF_INET6) {
            struct sockaddr_in6 *s6 = (struct sockaddr_in6 *)&addr;
            inet_ntop(AF_INET6, &s6->sin6_addr, ipstr, sizeof(ipstr));
            return [NSString stringWithUTF8String:ipstr];
        }
    }
    return @"Unknown";
}

// Get server's own LAN IP
- (NSString *)getIPAddress {
    NSString *address = @"127.0.0.1";
    struct ifaddrs *interfaces = NULL;
    struct ifaddrs *temp_addr = NULL;
    int success = getifaddrs(&interfaces);

    if (success == 0) {
        temp_addr = interfaces;
        while(temp_addr != NULL) {
            if(temp_addr->ifa_addr->sa_family == AF_INET) {
                NSString *name = [NSString stringWithUTF8String:temp_addr->ifa_name];
                NSString *addr = [NSString stringWithUTF8String:inet_ntoa(((struct sockaddr_in *)temp_addr->ifa_addr)->sin_addr)];

                // 🚀 192.168 10.x IP
                if (![addr isEqualToString:@"127.0.0.1"] && ([addr hasPrefix:@"192.168"] || [addr hasPrefix:@"10."])) {
                    address = addr;
                    break; // IP
                }
            }
            temp_addr = temp_addr->ifa_next;
        }
    }
    freeifaddrs(interfaces);
    return address;
}

- (void)loadView {
    // A-6 (2026-12-01) was a literal 800 x 600
    self.view = [[NSView alloc] initWithFrame:CGRectMake(0, 0, WIDTH, HEIGHT)];
    self.view.wantsLayer = YES;
    self.view.layer.backgroundColor = NSColor.blackColor.CGColor;
}

- (void)viewDidLoad {
    [super viewDidLoad];

    self.mtlDevice = MTLCreateSystemDefaultDevice();
    self.mtlQueue = [self.mtlDevice newCommandQueue];

    // default library .metal
    id<MTLLibrary> library = [self.mtlDevice newDefaultLibrary];
    if (!library) {
        NSLog(NSLocalizedString(@"METAL_LIB_LOAD_FAILED", nil));
        return;
    }

    id<MTLFunction> function = [library newFunctionWithName:@"cornell_aabb_tile"];
    if (!function) {
        NSLog(NSLocalizedString(@"METAL_KERNEL_NOT_FOUND", nil));
        return;
    }

    NSError *error = nil;
    self.aabbPipeline = [self.mtlDevice newComputePipelineStateWithFunction:function error:&error];
    if (error) {
        NSLog(NSLocalizedString(@"METAL_PIPELINE_FAILED", nil), error);
        return;
    }

    NSLog(NSLocalizedString(@"METAL_KERNEL_READY", nil));
}

- (void)setupMetal {
    self.device = MTLCreateSystemDefaultDevice();
    self.metalView = [[MTKView alloc] initWithFrame:self.view.bounds device:self.device];
    self.metalView.delegate = self;
    self.metalView.preferredFramesPerSecond = 60;
    self.metalView.framebufferOnly = NO;
    self.metalView.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
    self.metalView.clearColor = MTLClearColorMake(0, 0, 0, 1);
    self.metalView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    [self.view addSubview:self.metalView];

    self.commandQueue = [self.device newCommandQueue];

    
    //added for saving file
    // finalTexture Shared
    // A-6 (2026-12-01) was a literal 800 x 600
    MTLTextureDescriptor *textureDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                              width:WIDTH
                                                                                             height:HEIGHT
                                                                                          mipmapped:NO];
    textureDesc.storageMode = MTLStorageModeShared;
    textureDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;

    self.finalTexture = [self.device newTextureWithDescriptor:textureDesc];

    
    // A-6 (2026-12-01) was 800 / 600 / 800*600*4 / 4*800 as literals.
    // NOTE (not fixed here, reported instead): this calloc is never freed --
    // replaceRegion: copies the bytes and does not take ownership, so the buffer
    // leaks. It is a one-shot WIDTH*HEIGHT*4 = 1.92 MB at startup, not a growing
    // leak, and fixing it is a lifetime change rather than a constant change, so
    // it is kept out of A-6 to keep this diff to constants only.
    [self.finalTexture replaceRegion:MTLRegionMake2D(0, 0, WIDTH, HEIGHT)
                            mipmapLevel:0
                              withBytes:calloc(WIDTH * HEIGHT * 4, 1)
                            bytesPerRow:4 * WIDTH];

    
    // pipeline
    id<MTLLibrary> library = [self.device newDefaultLibrary];
    MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [library newFunctionWithName:@"vertexShader"];
    desc.fragmentFunction = [library newFunctionWithName:@"fragmentShader"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    self.displayPipelineState = [self.device newRenderPipelineStateWithDescriptor:desc error:nil];

    self.samplerState = [self.device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];

    

    // 1.
    NSString *earthPath = [[NSBundle mainBundle] pathForResource:@"earth_map" ofType:@"raw"];
    NSData *earthData = [NSData dataWithContentsOfFile:earthPath];

    if (earthData) {
        // (1024 * 512 * 3 * 4 bytes = 6,291,456 bytes)
        NSUInteger expectedLength = 1024 * 512 * 3 * sizeof(float);
        if (earthData.length != expectedLength) {
            NSLog(NSLocalizedString(@"EARTH_TEX_SIZE_MISMATCH", nil), (unsigned long)earthData.length, (unsigned long)expectedLength);
        }

        // self.earthTextureBuffer
        // options MTLResourceStorageModeShared M4
        self.earthTextureBuffer = [self.mtlDevice newBufferWithBytes:earthData.bytes
                                                             length:earthData.length
                                                            options:MTLResourceStorageModeShared];
        NSLog(NSLocalizedString(@"EARTH_TEX_LOADED", nil), (unsigned long)earthData.length);
    } else {
        NSLog(NSLocalizedString(@"EARTH_TEX_LOAD_FAILED", nil));
    }


}

// SwiftUI
- (void)setupWithDevice:(id<MTLDevice>)device view:(MTKView *)view {
    #ifdef DEBUG
    NSLog(@"[DEBUG] setupWithDevice:view: called");
    #endif

    
    if (self.device != nil) {
        #ifdef DEBUG
            NSLog(@"[DEBUG] Already setup, skipping");
            #endif
        return;
    }

    self.device = device;
    self.metalView = view;
    self.metalView.delegate = self;

    self.commandQueue = [self.device newCommandQueue];

    // pipeline
    id<MTLLibrary> library = [self.device newDefaultLibrary];
    MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [library newFunctionWithName:@"vertexShader"];
    desc.fragmentFunction = [library newFunctionWithName:@"fragmentShader"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    self.displayPipelineState = [self.device newRenderPipelineStateWithDescriptor:desc error:nil];
    self.samplerState = [self.device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];

    // UI
    [self setupUI];
    [self setupDistributedSystem];

 //-- [self startLocalMetalWorker]; // Worker

    

}

- (void)setupUI {
    // Start Button
    self.startButton = [NSButton buttonWithTitle:@"Start Distributed Rendering"
                                          target:self
                                          action:@selector(startDistributedRendering)];
    self.startButton.frame = CGRectMake(50, 50, 400, 60);
    self.startButton.font = [NSFont systemFontOfSize:20 weight:NSFontWeightSemibold];
    self.startButton.bezelStyle = NSBezelStyleRounded;
    [self.view addSubview:self.startButton];

    // Progress
    self.progressIndicator = [[NSProgressIndicator alloc] initWithFrame:CGRectMake(50, 130, 400, 20)];
    self.progressIndicator.style = NSProgressIndicatorStyleBar;
    self.progressIndicator.indeterminate = NO;
    self.progressIndicator.doubleValue = 0;
    [self.view addSubview:self.progressIndicator];

    // Status Label
    self.statusLabel = [[NSTextField alloc] initWithFrame:CGRectMake(50, 170, 500, 40)];
    self.statusLabel.editable = NO;
    self.statusLabel.bezeled = NO;
    self.statusLabel.drawsBackground = NO;
    self.statusLabel.stringValue = @"Ready";
    self.statusLabel.textColor = [NSColor whiteColor];
    self.statusLabel.font = [NSFont systemFontOfSize:18];
    [self.view addSubview:self.statusLabel];

    // macOS layer zPosition
    self.startButton.layer.zPosition = 1000;
    self.progressIndicator.layer.zPosition = 1000;
    self.statusLabel.layer.zPosition = 1000;

    // MTKView
    self.metalView.layer.zPosition = -1000;
}

- (void)setupDistributedSystem {

    // MetalViewController.m uniforms

    self.renderStartTime = [NSDate date]; // 👈


    Uniforms *uniforms = [[Uniforms alloc] init];
        // 🔥 update
        [uniforms updateCameraWithEye:(simd_float3){278, 278, -800}
                               lookAt:(simd_float3){278, 278, 200}
                                  vup:(simd_float3){0, 1, 0}
                                 vfov:40.0f
                               aspect:800.0f/600.0f]; //

    

   

    // setupDistributedSystem
    fullResPhysicalCanvas = (float *)calloc(WIDTH * HEIGHT * 3, sizeof(float));

    // Start button
    self.renderStartTime  = [NSDate date];
    self.renderFinished   = NO;   // A-15 (2026-12-10) arm the all-done latch
    self.workerTaskCounts = [NSMutableDictionary dictionary];
    self.workerTaskTimes  = [NSMutableDictionary dictionary];
    self.workerIPMap      = [NSMutableDictionary dictionary];
    self.tileLogRecords   = [NSMutableArray array];

    

    // A-6 (2026-12-01) was 800 / 600 / (100,100). This call is the source of the
    // tile count: (WIDTH/TILE_SIZE) * (HEIGHT/TILE_SIZE) == 48 today. Changing the
    // resolution or the tile size anywhere else without changing it here is what
    // the hard-coded "48" elsewhere used to hide.
    self.taskManager = [[TaskManager alloc] initWithImageWidth:WIDTH
                                                        height:HEIGHT
                                                      tileSize:CGSizeMake(TILE_SIZE, TILE_SIZE)
                                                      uniforms:uniforms];
    self.taskManager.delegate = self;

    
    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
        self.networkServer = [[NetworkServer alloc] initWithPort:8081 taskManager:self.taskManager];
        self.networkServer.delegate = self;
        if ([self.networkServer start]) {
            NSLog(NSLocalizedString(@"NET_SERVER_STARTED", nil), self.networkServer.port);
        } else {
            NSLog(NSLocalizedString(@"NET_SERVER_START_FAILED", nil));
        }

        // Local Worker Server
#if !REMOTE_WORKER_ONLY
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.5 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
            [self startLocalMetalWorker];
        });
#endif // !REMOTE_WORKER_ONLY

        
        [[NSRunLoop currentRunLoop] run];
    });

    
    self.statusLabel.stringValue = @"Server running on this machine port:8081";
}



- (void)startDistributedRendering {
    self.statusLabel.stringValue = @"Rendering...";
    self.progressIndicator.doubleValue = 0;

    // --- [ ] Start button ---
    self.renderStartTime  = [NSDate date];
    self.renderFinished   = NO;   // A-15 (2026-12-10) arm the all-done latch
    self.workerTaskCounts = [NSMutableDictionary dictionary];
    self.workerTaskTimes  = [NSMutableDictionary dictionary];
    // workerIPMap worker IP
    self.tileLogRecords   = [NSMutableArray array];

    NSLog(NSLocalizedString(@"RENDER_STARTED", nil));

    // A-2 (2026-12-01) the call to -retryFailedOrTimeoutTasks was removed here;
    // the method was an empty stub and is gone (see TaskManager.m). Reclaim on
    // worker disconnect is handled by A-1 in -networkServer:workerDidDisconnect:.
    //
    // NOTE, reported separately and NOT changed: with that call gone this method
    // is visibly what it already was -- it starts nothing. Rendering begins when
    // a worker connects and asks for work (the pull model in
    // -networkServer:workerDidConnect:), so the "Start Distributed Rendering"
    // button only relabels the status, zeroes the progress bar and RESETS the
    // three stats dictionaries. Pressing it mid-render would therefore discard
    // the tile log collected so far and corrupt the final report. Whether Start
    // should dispatch work, or be disabled while rendering, is a design call.
}

#pragma mark - TaskManagerDelegate

- (void)taskManager:(TaskManager *)manager didCompleteTask:(Task *)task withPixelData:(NSData *)pixelData {
    [self updateFinalTextureWithPixelData:pixelData atTile:task.tile];

    float progress = (float)manager.completedCount / manager.allTasks.count;
    dispatch_async(dispatch_get_main_queue(), ^{
        self.progressIndicator.doubleValue = progress * 100;
        // A-6 (2026-12-01) the denominator was a literal 48
        self.statusLabel.stringValue = [NSString stringWithFormat:@"Completed %ld/%lu",
                                        (long)manager.completedCount,
                                        (unsigned long)manager.allTasks.count];
    });
}

- (void)taskManagerDidCompleteAllTasks:(TaskManager *)manager {
    dispatch_async(dispatch_get_main_queue(), ^{
        self.statusLabel.stringValue = @"All tasks completed! Saving...";
        // [self saveFinalImage];
    });
}

#pragma mark - Display Final Image

- (void)updateFinalTextureWithPixelData:(NSData *)data atTile:(TileInfo *)tile {
    if (!self.finalTexture) {
        // A-6 (2026-12-01) was a literal 800 x 600. This is the lazy fallback that
        // fires only if finalTexture was never created above; the two must agree.
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                       width:WIDTH
                                                                                      height:HEIGHT
                                                                                   mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;
        self.finalTexture = [self.device newTextureWithDescriptor:desc];
    }

    MTLRegion region = MTLRegionMake2D(tile.x, tile.y, tile.width, tile.height);
    [self.finalTexture replaceRegion:region
                         mipmapLevel:0
                           withBytes:data.bytes
                         bytesPerRow:tile.width * 4];

    // macOS setNeedsDisplay
    self.metalView.needsDisplay = YES;
}



- (void)drawInMTKView:(MTKView *)view {
    if (!self.finalTexture) return;

    id<MTLCommandBuffer> commandBuffer = [self.commandQueue commandBuffer];
    id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:view.currentRenderPassDescriptor];

    [encoder setRenderPipelineState:self.displayPipelineState];
    [encoder setFragmentTexture:self.finalTexture atIndex:0];
    [encoder setFragmentSamplerState:self.samplerState atIndex:0];
    [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];

    [encoder endEncoding];
    [commandBuffer presentDrawable:view.currentDrawable];
    [commandBuffer commit];
}



- (void)mtkView:(MTKView *)view drawableSizeWillChange:(CGSize)size {

    // SwiftUI MTKView crash
}

#pragma mark - NetworkServerDelegate


- (void)networkServer:(NetworkServer *)server workerDidConnect:(WorkerConnection *)worker {
    // 1. UI
    dispatch_async(dispatch_get_main_queue(), ^{
        self.statusLabel.stringValue = [NSString stringWithFormat:@"Workers: %lu",
                                        (unsigned long)server.workers.count];
    });

    // 2. Server IP
    NSString *serverIP = [self getIPAddress];
    NSLog(NSLocalizedString(@"WORKER_CONNECTED_IP", nil),
          worker.nativeSocket, serverIP);

    // Worker IP stats log
    // localMetalWorkerLoop connect workerIPMap
    // getRemoteIPForSocket fallback
    NSNumber *wid = @(worker.nativeSocket);
    if (!self.workerIPMap[wid]) {
        NSString *workerIP = [self getRemoteIPForSocket:worker.nativeSocket];
        if ([workerIP isEqualToString:@"127.0.0.1"]) {
            self.workerIPMap[wid] = @"127.0.0.1 (Metal)";
        } else {
            self.workerIPMap[wid] = workerIP ?: @"Unknown";
        }
    }

#if SCENE_MODE >= 4
    // Mode 4 HTTP L2 Sync Worker horse_scene.bin BVH + triangles
    [self.taskManager.uniforms serializeSceneToBinaryWithTriangles:nil
                                                        primitives:nil
                                                         triangles:nil];
    NSString *httpUrl = [NSString stringWithFormat:@"http://%@:8090/horse_scene.bin", serverIP];
    NSDictionary *body = @{
        @"command": @"SYNC_SCENE_HTTP",
        @"url": httpUrl
    };
    JsonMessage *syncMsg = [[JsonMessage alloc] initWithType:JsonMessageTypeCommand
                                                      header:@{@"msg_id": [[NSUUID UUID] UUIDString]}
                                                        body:body];
    [server sendMessage:syncMsg toWorker:worker];
    NSLog(NSLocalizedString(@"WORKER_SYNC_HTTP", nil), worker.nativeSocket);

    // Worker 3
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3.0 * NSEC_PER_SEC)),
                   dispatch_get_main_queue(), ^{
        NSLog(NSLocalizedString(@"WORKER_TILE_DISPATCH", nil), worker.nativeSocket);
        [self.taskManager assignTaskToWorker:worker];
    });

#else
    // Mode 1–3 TCP SYNC_SCENE scene binary JSON
    // HTTP TLV
    JsonMessage *syncMsg = [JsonMessage syncSceneMessageWithUniforms:self.taskManager.uniforms
                                                               jobId:self.taskManager.currentJobId];
    [server sendMessage:syncMsg toWorker:worker];
    NSLog(NSLocalizedString(@"WORKER_SYNC_SCENE_SENT", nil),
          SCENE_MODE, worker.nativeSocket);

    // 1 Worker tile
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.0 * NSEC_PER_SEC)),
                   dispatch_get_main_queue(), ^{
        NSLog(NSLocalizedString(@"WORKER_TILE_DISPATCH", nil), worker.nativeSocket);
        [self.taskManager assignTaskToWorker:worker];
    });
#endif
}

- (void)networkServer:(NetworkServer *)server workerDidDisconnect:(WorkerConnection *)worker {
    // A-1 (2026-12-01) Reclaim the task this worker was holding.
    //
    // Without this the task stays in _assignedTaskIds forever and no worker can
    // ever get it again, because assignTaskToWorker: only draws from
    // _pendingTaskIds. completedCount then never reaches the tile count, the
    // canvas keeps a permanent hole, and nothing is reported as an error.
    //
    // releaseTask:fromWorker: does everything required: status back to Pending,
    // task.worker cleared, id moved assigned -> pending, and the fd<->task maps
    // purged. This is a pull model, so the next worker to send REQUEST_TASK
    // picks the tile up; no re-dispatch logic is needed here.
    //
    // A-14 (2026-12-03) renamed from markTaskAsTimeout: and now takes the
    // worker, because a tile may have a second holder. The task returns to the
    // pending pool only when the last live holder is gone -- otherwise this
    // would hand out a tile somebody is still rendering.
    //
    // This handler only fires when the peer ANNOUNCES it is going (FIN, or RST
    // via A-12). A worker whose network simply disappears announces nothing and
    // never reaches here; that case is A-14's, not this one's.
    //
    // Purging those maps also closes a latent mis-attribution bug: taskForWorker:
    // keys on the socket fd and the OS recycles fds, so a stale entry meant a new
    // worker inheriting the same fd could have an incoming packet credited to the
    // old task before it had been assigned one of its own.
    //
    // THREADING (corrected 2026-12-02 after Main Thread Checker fired on the
    // first real disconnect test). This delegate arrives on the BACKGROUND queue
    // that runs the server's run loop: -setupDistributedSystem dispatches to a
    // global queue and calls -[NSRunLoop run] there, so every NetworkServer
    // stream callback lands off the main thread.
    //
    // TaskManager has no locks, and the rest of the code already copes with this
    // by hopping to the main queue before touching it: -assignTaskToWorker: via
    // dispatch_after in the two connect handlers, -markTaskAsCompleted: via
    // dispatch_async in -didReceiveBinaryResult. The first version of this method
    // called TaskManager directly from here, which raced them on _pendingTaskIds,
    // _assignedTaskIds and the two fd<->task maps. The statusLabel line needs the
    // same hop for a different reason: AppKit is main-thread only.
    //
    // Deferring the taskForWorker: lookup is safe despite the fd-reuse note
    // above: a newly connected worker is not given a task until the
    // dispatch_after of 1 to 3 seconds in the connect handlers fires, so within
    // the one main-queue turn this block waits for, a recycled fd cannot yet own
    // a task. server.workers.count is read here rather than inside the block
    // because that collection is maintained on this background thread.
    NSUInteger remainingWorkers = server.workers.count;

    dispatch_async(dispatch_get_main_queue(), ^{
        Task *orphan = [self.taskManager taskForWorker:worker];
        if (orphan) {
            [self.taskManager releaseTask:orphan.taskId fromWorker:worker];
            NSLog(@"[Server] Worker disconnected holding task %ld -- returned to pending",
                  (long)orphan.taskId);
        }

        NSLog(NSLocalizedString(@"WORKER_DISCONNECTED", nil));
        self.statusLabel.stringValue = [NSString stringWithFormat:@"Workers: %lu",
                                        (unsigned long)remainingWorkers];
    });
}





- (void)taskManager:(TaskManager *)manager didAssignTask:(JsonMessage *)taskMessage toWorker:(WorkerConnection *)worker {
    [self.networkServer sendMessage:taskMessage toWorker:worker];
}







- (void)networkServer:(NetworkServer *)server didReceiveBinaryResult:(NSData *)binary fromWorker:(WorkerConnection *)worker {
    Task *task = [self.taskManager taskForWorker:worker];

    // 1.
    if (!task || binary.length != RENDER_PACKET_SIZE) {
        NSLog(NSLocalizedString(@"WORKER_PACKET_SIZE_ERROR", nil), RENDER_PACKET_SIZE, (unsigned long)binary.length);
        return;
    }

    // ─── A-14 (2026-12-03): discard a duplicate result before anything else ───
    //
    // Speculative re-dispatch means two workers can render the same tile, so a
    // second result for a finished tile is now ROUTINE rather than a rarity.
    //
    // A-3's guard inside markTaskAsCompleted: protects the pixels and the
    // all-done test, but it protects nothing below: the per-worker tile count,
    // the cumulative time, the RENDER_TILE_PROGRESS line and the tileLogRecords
    // entry all run unconditionally after it. Without this early return a
    // 48-tile render would print a 49-row summary and worker tile counts that
    // sum past 48 -- the same kind of quietly wrong report that made a year of
    // timings useless (A-11). Returning here, above the canvas write, also
    // avoids re-blitting pixels that are already final.
    //
    // ─── A-15 (2026-12-10): this check is now ONLY a fast path ───
    //
    // The 49-row summary the comment above describes HAPPENED, on 2026-12-10,
    // in a Mode 4 / SPP 64 run (whole run 5.47 s). Tile 35 was re-dispatched,
    // the remote GTX 1060 won in 0.129 s, and the local Metal result arrived
    // 0.046 s later -- and was accepted as tile number 49.
    //
    // The guard was on the wrong side of a queue boundary. This method runs on
    // the BACKGROUND queue (see the threading note in -workerDidDisconnect:),
    // while -markTaskAsCompleted: is called from the main queue below. So the
    // read here and the write there are not ordered: when both copies arrive
    // within the same main-queue turn, BOTH read TaskStatusAssigned and both
    // fall through. Classic check-then-act.
    //
    // The authoritative check now sits next to the write, inside the
    // dispatch_async block, where the main queue serialises the two. This one
    // stays because it still catches the common case (the two copies are
    // usually seconds apart) and it does so before the canvas write and the
    // RGBA conversion, saving that work. It is an optimisation, not a guard.
    //
    // The TaskManager calls also moved onto the main queue: TaskManager has no
    // locks and every other caller hops first, so doing it from here raced
    // -assignTaskToWorker: and the fd<->task maps. That was wrong from the day
    // A-14 was written; it just never showed up in a log.
    if ([self.taskManager statusOfTaskId:task.taskId] == TaskStatusCompleted) {
        NSLog(@"[Server] Tile %ld: duplicate result discarded, already completed "
              @"by the worker that reported first", (long)task.taskId);
        // ★ Must not simply return without re-feeding this worker.
        // -assignTaskToWorker: at the END of this method is the only place that
        // keeps a worker fed once rendering is under way, so an early return
        // starves whoever sent the duplicate: it would sit idle for the rest of
        // the render while every remaining tile piled onto the other worker.
        // Release the finished tile from this worker and give it something new.
        dispatch_async(dispatch_get_main_queue(), ^{
            [self.taskManager releaseTask:task.taskId fromWorker:worker];
            [self.taskManager assignTaskToWorker:worker];
        });
        return;
    }

    // --- [ ] ---
    NSDate *tileEndTime = [NSDate date];
    // A-14 (2026-12-03) was task.assignedTime, which is one timestamp per TASK.
    // When a tile is dispatched twice that single field cannot say when THIS
    // worker started, so the per-worker instant is used and task.assignedTime
    // is only the fallback.
    NSDate *tileStartTime = [self.taskManager assignTimeForWorker:worker] ?: task.assignedTime;
    NSTimeInterval tileDuration = [tileEndTime timeIntervalSinceDate:tileStartTime];

    // 2. ( )
    float *tileData = (float *)binary.bytes;
    int tx = (int)task.tile.x;
    int ty = (int)task.tile.y;

    for (int y = 0; y < TILE_SIZE; y++) {
        for (int x = 0; x < TILE_SIZE; x++) {
            int srcIdx = ((y + PADDING) * RENDER_SIZE + (x + PADDING)) * 3;
            int globalX = tx + x;
            int globalY = ty + y;
            if (globalX < WIDTH && globalY < HEIGHT) {
                int canvasIdx = (globalY * WIDTH + globalX) * 3;
                fullResPhysicalCanvas[canvasIdx]     = tileData[srcIdx];
                fullResPhysicalCanvas[canvasIdx + 1] = tileData[srcIdx + 1];
                fullResPhysicalCanvas[canvasIdx + 2] = tileData[srcIdx + 2];
            }
        }
    }

    // 3. RGBA8 (Gamma )
    uint8_t *processedRGBA = malloc(TILE_SIZE * TILE_SIZE * 4);
    // A-6 (2026-12-01) the bound was a literal 10000, i.e. TILE_SIZE squared
    for (int i = 0; i < TILE_SIZE * TILE_SIZE; i++) {
        int lx = i % TILE_SIZE;
        int ly = i / TILE_SIZE;
        int canvasIdx = ((ty + ly) * WIDTH + (tx + lx)) * 3;

        float r = fullResPhysicalCanvas[canvasIdx];
        float g = fullResPhysicalCanvas[canvasIdx+1];
        float b = fullResPhysicalCanvas[canvasIdx+2];

        r = powf(fmaxf(0.0f, r), 0.4545f);
        g = powf(fmaxf(0.0f, g), 0.4545f);
        b = powf(fmaxf(0.0f, b), 0.4545f);

        processedRGBA[i*4 + 0] = (uint8_t)(fminf(r, 1.0f) * 255.0f);
        processedRGBA[i*4 + 1] = (uint8_t)(fminf(g, 1.0f) * 255.0f);
        processedRGBA[i*4 + 2] = (uint8_t)(fminf(b, 1.0f) * 255.0f);
        processedRGBA[i*4 + 3] = 255;
    }

    // A-6 (2026-12-01) the length was a literal 40000. It has to equal the malloc
    // above exactly, so it uses the same expression rather than a second constant.
    NSData *pixelData = [NSData dataWithBytesNoCopy:processedRGBA
                                             length:TILE_SIZE * TILE_SIZE * 4
                                       freeWhenDone:YES];

    // 4. UI
    dispatch_async(dispatch_get_main_queue(), ^{
        // A-4 (2026-12-01) A canvas blit used to sit here. It called
        // updateFinalTextureWithPixelData: with the same data for the same
        // region that taskManager:didCompleteTask:withPixelData: already
        // handles (reached through markTaskAsCompleted: immediately below), so
        // every tile was uploaded to the texture twice and setNeedsDisplay was
        // raised twice. The delegate path is the one kept: "the canvas updates
        // because the task completed" is the correct meaning.
        //
        // Side effect worth knowing: combined with A-3, a duplicate late packet
        // now draws nothing at all, because markTaskAsCompleted: returns early
        // for an already-completed task and the delegate never fires. That is
        // what we want -- the tile is already on the canvas.

        // ─── A-15 (2026-12-10): the authoritative duplicate check ───
        //
        // Same test as the fast path near the top of this method, but here it
        // is on the main queue -- the same queue that performs the write in
        // -markTaskAsCompleted: one line below. The main queue is serial, so
        // check and mark cannot interleave and two copies of one tile can no
        // longer both get past.
        //
        // The message is deliberately different from the fast path's. Reaching
        // THIS line means the race actually occurred: both copies were in
        // flight before either was marked. That is worth being able to grep
        // for -- the fast path firing is routine, this firing is not.
        if ([self.taskManager statusOfTaskId:task.taskId] == TaskStatusCompleted) {
            NSLog(@"[Server] Tile %ld: duplicate result discarded on the main queue "
                  @"-- both copies arrived before either was marked complete",
                  (long)task.taskId);
            [self.taskManager releaseTask:task.taskId fromWorker:worker];
            [self.taskManager assignTaskToWorker:worker];
            return;
        }

        // B. ( )
        [self.taskManager markTaskAsCompleted:task.taskId fromWorker:worker pixelData:pixelData];

        // C. Worker
        NSNumber *workerID = @(worker.nativeSocket);
        int count = [self.workerTaskCounts[workerID] intValue] + 1;
        double cumTime = [self.workerTaskTimes[workerID] doubleValue] + tileDuration;
        self.workerTaskCounts[workerID] = @(count);
        self.workerTaskTimes[workerID]  = @(cumTime);

        // D. tile log +
        NSString *wip = self.workerIPMap[workerID] ?: @"Unknown";
        NSLog(NSLocalizedString(@"RENDER_TILE_PROGRESS", nil),
              (long)task.taskId, wip, tileDuration, count, cumTime);

        // tileLogRecords Summary
        NSDictionary *record = @{
            @"tile_id":  @(task.taskId),
            @"worker":   wip,
            @"duration": @(tileDuration),
            @"socket":   workerID
        };
        [self.tileLogRecords addObject:record];

        // E. → Summary
        // A-15 (2026-12-10) renderFinished added. The test below is an equality,
        // not a latch: once completedCount reaches allTasks.count it stays true,
        // so ANY later pass through this block reprinted the whole report and
        // called -saveFinalTextureAsPNG again. On 2026-12-10 that is exactly
        // what happened -- the duplicate tile 35 produced a second summary
        // (reading 49 tiles, because the count printed is tileLogRecords.count,
        // not completedCount) and a second OIDN pass that OVERWROTE the PNG and
        // PFM the first pass had just written to the desktop.
        //
        // This is a SECOND defect, independent of the race above: the race let
        // the duplicate through, but it is this missing latch that turned one
        // stray packet into a second denoise and a clobbered output file. Fixing
        // only the race would leave this armed for any future path that reaches
        // this block twice.
        if (!self.renderFinished &&
            self.taskManager.completedCount == (NSInteger)self.taskManager.allTasks.count) {
            self.renderFinished = YES;

            NSDate *baseDate = self.renderStartTime ?: [NSDate date];
            NSTimeInterval totalTime = [[NSDate date] timeIntervalSinceDate:baseDate];

            // A-15 (2026-12-10) Cheap sanity check, and the cheapest of the three
            // fixes. The tile count is a fact of construction --
            // (WIDTH/TILE_SIZE) * (HEIGHT/TILE_SIZE) -- so a summary claiming any
            // other number cannot be true, and needs no outside information to be
            // recognised as wrong. Nothing in this program had ever compared the
            // two. The 2026-12-10 run printed "all 49 tiles" and carried on.
            if ((NSInteger)self.tileLogRecords.count != (NSInteger)self.taskManager.allTasks.count) {
                NSLog(@"[Server] REPORT SANITY: %ld tile rows for %ld tasks -- "
                      @"these must be equal; the summary below is not trustworthy",
                      (long)self.tileLogRecords.count,
                      (long)self.taskManager.allTasks.count);
            }

            NSLog(NSLocalizedString(@"REPORT_HEADER", nil));
            NSLog(NSLocalizedString(@"REPORT_ALL_DONE", nil),
                  (long)self.tileLogRecords.count, totalTime);
            NSLog(NSLocalizedString(@"REPORT_DIVIDER", nil));

            // Per-tile detail
            for (NSDictionary *rec in self.tileLogRecords) {
                NSLog(NSLocalizedString(@"REPORT_TILE_ROW", nil),
                      [rec[@"tile_id"] longValue],
                      [rec[@"worker"] UTF8String],
                      [rec[@"duration"] doubleValue]);
            }
            NSLog(NSLocalizedString(@"REPORT_DIVIDER", nil));

            // Per-worker subtotal, folded together BY MACHINE.
            //
            // D-8 (2026-12-13). workerTaskCounts is keyed by worker id, and a
            // worker id is a CONNECTION, not a machine. T5w interrupted the same
            // Windows box three times and restarted it each time, so one machine
            // arrived as four connections and this table printed FOUR rows that
            // all said 192.168.1.125 -- 2, 3, 3 and 13 tiles. Every number in
            // them was correct, the tile counts added up to 48, and the reader
            // still could not tell that the run had two machines in it, not five.
            //
            // Two separate things made it unreadable, and both are fixed here:
            //   1. one row per connection, with nothing on the row saying so;
            //   2. enumerateKeysAndObjectsUsingBlock has no defined enumeration
            //      order, so the four rows did not even come out in connection
            //      order -- there was no way to pair them back up by eye.
            // Sorting the worker ids first makes the order deterministic.
            //
            // Note what this does NOT do: it loses nothing. The per-tile detail
            // printed above still names every tile and who rendered it, and the
            // suffix below says how many connections a machine arrived on. The
            // machine count was available all along -- the server knows every
            // worker's IP -- and the report threw it away by keying the subtotal
            // on the connection id.
            NSArray *sortedWids =
                [self.workerTaskCounts.allKeys sortedArrayUsingSelector:@selector(compare:)];
            NSMutableArray      *ipOrder   = [NSMutableArray array];
            NSMutableDictionary *tilesByIP = [NSMutableDictionary dictionary];
            NSMutableDictionary *timeByIP  = [NSMutableDictionary dictionary];
            NSMutableDictionary *connsByIP = [NSMutableDictionary dictionary];
            for (NSNumber *wid in sortedWids) {
                NSString *ip = self.workerIPMap[wid] ?: @"Unknown";
                if (tilesByIP[ip] == nil) { [ipOrder addObject:ip]; }
                tilesByIP[ip] = @([tilesByIP[ip] integerValue]
                                  + [self.workerTaskCounts[wid] integerValue]);
                timeByIP[ip]  = @([timeByIP[ip] doubleValue]
                                  + [self.workerTaskTimes[wid] doubleValue]);
                connsByIP[ip] = @([connsByIP[ip] integerValue] + 1);
            }
            for (NSString *ip in ipOrder) {
                NSInteger tiles = [tilesByIP[ip] integerValue];
                double    wTime = [timeByIP[ip] doubleValue];
                NSInteger conns = [connsByIP[ip] integerValue];
                NSString *label = (conns > 1)
                    ? [NSString stringWithFormat:@"%@ (%ld conn)", ip, (long)conns]
                    : ip;
                NSLog(NSLocalizedString(@"REPORT_WORKER_ROW", nil),
                      [label UTF8String],
                      (long)tiles,
                      wTime,
                      wTime / MAX(1, tiles));
            }

            // Grand total
            NSLog(NSLocalizedString(@"REPORT_DIVIDER", nil));
            NSLog(NSLocalizedString(@"REPORT_TOTAL_TILES", nil), (long)self.tileLogRecords.count);
            NSLog(NSLocalizedString(@"REPORT_TOTAL_TIME", nil), totalTime);
            NSLog(NSLocalizedString(@"REPORT_AVG_TILE", nil),
                  totalTime / MAX(1.0, (double)self.tileLogRecords.count));
            NSLog(NSLocalizedString(@"REPORT_FOOTER", nil));

            self.statusLabel.stringValue = [NSString stringWithFormat:@"Done! %.2fs", totalTime];
            [self saveFinalTextureAsPNG];
        } else {
            // 🔥 F. Worker ( )
            [self.taskManager assignTaskToWorker:worker];
        }
    });
}


#pragma mark - Legacy (protocol compatibility)
- (void)networkServer:(NetworkServer *)server didReceiveResult:(JsonMessage *)result fromWorker:(WorkerConnection *)worker {
    // binary JSON result
    #ifdef DEBUG
    NSLog(@"[DEBUG] Received JSON result (ignored)");
    #endif
}



// cuda client , client
/* see book for details */

// Server (Energy Normalization)

- (void)applyEnergyNormalizationToTile:(float *)tileData x:(int)tx y:(int)ty w:(int)tw h:(int)th {
    // 1. Tile
    double tileSum = 0;
    for (int i = 0; i < tw * th; i++) {
        // (Luminance)
        tileSum += (tileData[i*3] + tileData[i*3+1] + tileData[i*3+2]) / 3.0f;
    }
    float currentTileAvg = (float)(tileSum / (tw * th));

    // 2.
    // self.taskManager.completedCount Tile
    static float globalRef = 0.0f;

    if (self.taskManager.completedCount == 0 || globalRef == 0.0f) {
        // Tile ( Mac Tile )
        globalRef = currentTileAvg;
    } else {

        float ratio = globalRef / currentTileAvg;

        // 5%
        // Tile
        if (ratio > 0.92f && ratio < 1.08f) {
            for (int i = 0; i < tw * th * 3; i++) {
                tileData[i] *= ratio;
            }

            globalRef = globalRef * 0.9f + currentTileAvg * 0.1f;
        }
    }
}



// --- 1. PFM input.pfm ---
- (void)exportCanvasToPFM:(NSString *)path {
    FILE *f = fopen([path UTF8String], "wb");
    if (!f) return;

    // Header: -1.0
    fprintf(f, "PF\n%d %d\n-1.0\n", WIDTH, HEIGHT);

    // PFM (0,0) Metal
    // HEIGHT-1 oidn
    /*
    for (int y = HEIGHT - 1; y >= 0; y--) {
        float *row = &fullResPhysicalCanvas[y * WIDTH * 3];
        fwrite(row, sizeof(float), WIDTH * 3, f);
    }
     */

    

    // Shader y=0 PFM
    fwrite(fullResPhysicalCanvas, sizeof(float), WIDTH * HEIGHT * 3, f);

    fclose(f);
    NSLog(NSLocalizedString(@"OIDN_PFM_EXPORTED", nil));
}





- (void)applyGlobalSmoothingToCanvas {
    float *tempCanvas = (float *)malloc(WIDTH * HEIGHT * 3 * sizeof(float));
    memcpy(tempCanvas, fullResPhysicalCanvas, WIDTH * HEIGHT * 3 * sizeof(float));

    int radius = 2; // 5x5
    for (int y = radius; y < HEIGHT - radius; y++) {
        for (int x = radius; x < WIDTH - radius; x++) {
            // 100x100 Tile
            bool isNearEdge = (x % 100 <= radius || x % 100 >= 100 - radius ||
                               y % 100 <= radius || y % 100 >= 100 - radius);

            if (isNearEdge) {
                simd_float3 sum = simd_make_float3(0, 0, 0);
                for (int ky = -radius; ky <= radius; ky++) {
                    for (int kx = -radius; kx <= radius; kx++) {
                        int idx = ((y + ky) * WIDTH + (x + kx)) * 3;
                        sum.x += tempCanvas[idx + 0];
                        sum.y += tempCanvas[idx + 1];
                        sum.z += tempCanvas[idx + 2];
                    }
                }
                int centerIdx = (y * WIDTH + x) * 3;
                fullResPhysicalCanvas[centerIdx + 0] = sum.x / 25.0f;
                fullResPhysicalCanvas[centerIdx + 1] = sum.y / 25.0f;
                fullResPhysicalCanvas[centerIdx + 2] = sum.z / 25.0f;
            }
        }
    }
    free(tempCanvas);
}


- (void)saveFinalTextureAsPNG {
    if (!self.finalTexture) return;

    NSUInteger width = self.finalTexture.width;
    NSUInteger height = self.finalTexture.height;
    NSUInteger rowBytes = width * 4;

    uint8_t *rawBytes = malloc(rowBytes * height);
    [self.finalTexture getBytes:rawBytes bytesPerRow:rowBytes fromRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0];

    uint8_t *flippedBytes = malloc(rowBytes * height);
    for (int y = 0; y < height; y++) {
        memcpy(flippedBytes + (height - 1 - y) * rowBytes, rawBytes + y * rowBytes, rowBytes);
    }

    CGColorSpaceRef colorSpace = CGColorSpaceCreateDeviceRGB();
    // CGBitmapInfo
    CGBitmapInfo bitmapInfo = (CGBitmapInfo)kCGImageAlphaPremultipliedLast;
    CGContextRef context = CGBitmapContextCreate(flippedBytes, width, height, 8, rowBytes, colorSpace, bitmapInfo);
    CGImageRef imageRef = CGBitmapContextCreateImage(context);

    NSURL *url = [NSURL fileURLWithPath:[NSHomeDirectory() stringByAppendingPathComponent:@"Desktop/render_output.png"]];
    // UTType
    CGImageDestinationRef destination = CGImageDestinationCreateWithURL((__bridge CFURLRef)url, (CFStringRef)@"public.png", 1, NULL);
    CGImageDestinationAddImage(destination, imageRef, NULL);
    CGImageDestinationFinalize(destination);

    CGImageRelease(imageRef);
    CGContextRelease(context);
    CGColorSpaceRelease(colorSpace);
    free(rawBytes);
    free(flippedBytes);
    CFRelease(destination);

    NSLog(NSLocalizedString(@"OIDN_PNG_SAVED", nil));

#define OIDN_ENABLE

#ifdef OIDN_ENABLE
    // do AI Denoise processing.....
    NSLog(NSLocalizedString(@"OIDN_PROCESSING", nil));
    NSString *desktopPath = [NSHomeDirectory() stringByAppendingPathComponent:@"Desktop"];
        NSString *inputPfm = [desktopPath stringByAppendingPathComponent:@"input.pfm"];
        NSString *outputPfm = [desktopPath stringByAppendingPathComponent:@"output.pfm"];
        NSString *finalPng = [desktopPath stringByAppendingPathComponent:@"render_output_denoised.png"];

        // 1. PFM
        [self exportCanvasToPFM:inputPfm];

        // 2. OIDN
        NSString *oidnPath = @"/opt/homebrew/bin/oidnDenoise";
        if (![[NSFileManager defaultManager] fileExistsAtPath:oidnPath]) {
            oidnPath = @"/usr/local/bin/oidnDenoise";
        }

        if (![[NSFileManager defaultManager] fileExistsAtPath:oidnPath]) {
            NSLog(NSLocalizedString(@"OIDN_NOT_FOUND", nil));
            return;
        }

        // 3. Task ( ARC )
        @try {
            NSTask *oidnTask = [[NSTask alloc] init];
            [oidnTask setExecutableURL:[NSURL fileURLWithPath:oidnPath]];

            // nil NSString
            NSArray *args = @[@"--hdr", inputPfm, @"-o", outputPfm];
            [oidnTask setArguments:args];

            NSLog(NSLocalizedString(@"OIDN_CMD", nil), oidnPath, [args componentsJoinedByString:@" "]);

            NSError *error = nil;
            if ([oidnTask launchAndReturnError:&error]) {
                [oidnTask waitUntilExit];

                // 4. PNG ( magick)
                NSString *magickPath = @"/opt/homebrew/bin/magick";
                if (![[NSFileManager defaultManager] fileExistsAtPath:magickPath]) {
                    magickPath = @"/usr/local/bin/magick";
                }

                if ([[NSFileManager defaultManager] fileExistsAtPath:magickPath]) {
                    NSTask *convTask = [[NSTask alloc] init];
                    [convTask setExecutableURL:[NSURL fileURLWithPath:magickPath]];
                //--    [convTask setArguments:@[outputPfm, @"-flip", finalPng]];
                //--    [convTask setArguments:@[outputPfm, finalPng]];
                    [convTask setArguments:@[outputPfm, @"-gamma", @"2.2", finalPng]];
                    [convTask launch];
                    [convTask waitUntilExit];
                    NSLog(NSLocalizedString(@"OIDN_DONE", nil));
                }
            } else {
                NSLog(NSLocalizedString(@"OIDN_LAUNCH_FAILED", nil), error.localizedDescription);
            }
        } @catch (NSException *exception) {
            NSLog(@"[ERROR] NSTask exception: %@", exception.reason);
        }
#endif

 

}


- (void)startLocalMetalWorker {

    // SCENE_MODE
#if SCENE_MODE >= 4
    // Mode 4: BVH + Horse triangles
    NSData *n=nil, *p=nil, *t=nil;
    NSData *s = [self.taskManager.uniforms serializeSceneToBinaryWithTriangles:&n primitives:&p triangles:&t];
    [self updateLocalMetalBuffersWithScene:s nodes:n prims:p triangles:t];
#elif SCENE_MODE >= 2
    // Mode 2–3: BVH / triangles
    NSData *s = [self.taskManager.uniforms serializeSceneToBinaryWithTriangles:nil primitives:nil triangles:nil];
    [self updateLocalMetalBuffersWithScene:s nodes:nil prims:nil triangles:nil];
#else
    // Mode 1:
    NSData *s = [self.taskManager.uniforms serializeSceneToBinaryWithTriangles:nil primitives:nil triangles:nil];
    [self updateLocalMetalBuffersWithScene:s nodes:nil prims:nil triangles:nil];
#endif

    

    if (self.localWorkerRunning) return;
    self.localWorkerRunning = YES;
    self.localMetalWorkerThread = [[NSThread alloc] initWithTarget:self
                                                          selector:@selector(localMetalWorkerLoop)
                                                            object:nil];
    [self.localMetalWorkerThread start];
    NSLog(NSLocalizedString(@"LOCAL_WORKER_STARTED", nil));
}


- (void)stopLocalMetalWorker {
    self.localWorkerRunning = NO;
    [self.localMetalWorkerThread cancel];
    self.localMetalWorkerThread = nil;
    NSLog(NSLocalizedString(@"LOCAL_WORKER_STOPPED", nil));
}





- (void)updateLocalMetalBuffersWithScene:(NSData *)sceneData nodes:(NSData *)nodesData prims:(NSData *)primsData triangles:(NSData *)triData {
    if (sceneData) {
        self.dynamicSceneBuffer = [self.mtlDevice newBufferWithBytes:sceneData.bytes length:sceneData.length options:MTLResourceStorageModeShared];
    }
    if (nodesData) {
        self.bvhNodesBuffer = [self.mtlDevice newBufferWithBytes:nodesData.bytes length:nodesData.length options:MTLResourceStorageModeShared];
    }
    if (primsData) {
        self.primitivesBuffer = [self.mtlDevice newBufferWithBytes:primsData.bytes length:primsData.length options:MTLResourceStorageModeShared];
    }

    if (triData) {
        self.triangleBuffer = [self.mtlDevice newBufferWithBytes:triData.bytes
                                                          length:triData.length
                                                         options:MTLResourceStorageModeShared];
    }

    

    
}





- (void)processTaskFromDictionary:(NSDictionary *)dict socket:(int)sock {
    // 1. body
    NSDictionary *body = dict[@"body"];
    if (!body) {
        #ifdef DEBUG
        NSLog(@"[DEBUG][LocalWorker] Task format error: body not found");
        #endif;
        return;
    }

    int taskId = [body[@"task_id"] intValue];
    int tileX  = [body[@"tile"][@"x"] intValue];
    int tileY  = [body[@"tile"][@"y"] intValue];

    // body
    uint64_t random_seed = body[@"random_seed"] ? [body[@"random_seed"] unsignedLongLongValue] : (uint64_t)taskId;
    uint2 imageSize = {WIDTH, HEIGHT};

// #define useCPURenderer

#ifdef useCPURenderer

  

    // Buffer 0
        const CPU_Triangle *testTris = (const CPU_Triangle *)self.triangleBuffer.contents;
        int waitLimit = 0;
        while (!self.triangleBuffer || (testTris && testTris[0].v0.x == 0.0f)) {
            [NSThread sleepForTimeInterval:0.5];
            if (waitLimit++ > 10) break;
            testTris = (const CPU_Triangle *)self.triangleBuffer.contents;
        }

    

        // CPU
        const CPU_Triangle *tris = (const CPU_Triangle *)self.triangleBuffer.contents;
        #ifdef DEBUG
        NSLog(@"[DEBUG][LocalWorker] Task %d, tri[0] V0: (%.2f, %.2f, %.2f)",
              taskId, tris[0].v0.x, tris[0].v0.y, tris[0].v0.z);
        NSLog(@"[DEBUG][LocalWorker] Using CPU fallback render path");
        #endif
        NSData *cpuResult = [self renderTileOnCPUWithTask:body];
        send(sock, cpuResult.bytes, cpuResult.length, 0);
        #ifdef DEBUG
        NSLog(@"[DEBUG][LocalWorker] Task %d CPU render done", taskId);
        #endif

#else

    // 2. Buffer SCENE_MODE
    int retryCount = 0;
#if SCENE_MODE >= 4
    while (!(self.dynamicSceneBuffer && self.bvhNodesBuffer && self.primitivesBuffer && self.triangleBuffer)) {
#else
    while (!self.dynamicSceneBuffer) {
#endif
        [NSThread sleepForTimeInterval:0.5];
        retryCount++;

        if (retryCount % 4 == 0) {
            #ifdef DEBUG
            NSLog(@"[DEBUG][LocalWorker] Task %d waiting for scene sync (%d sec)", taskId, retryCount/2);
            #endif
        }

        if (retryCount > 120) {
            #ifdef DEBUG
            NSLog(@"[DEBUG][LocalWorker] Task %d wait timeout, aborting", taskId);
            #endif
            return;
        }
    }

  // NSLog(@ [Local Worker] 🚀 M4 GPU );
  //  NSData *cpuResult = [self renderTileOnCPUWithTask:dict[@"body"]];
   // send(sock, cpuResult.bytes, cpuResult.length, 0);
 // NSLog(@ [Local Worker] ✅ %d GPU , taskId);

    // 3. Buffer
    id<MTLBuffer> outputBuffer = [self.mtlDevice newBufferWithLength:RENDER_PACKET_SIZE options:MTLResourceStorageModeShared];

    id<MTLCommandBuffer> cmd = [self.mtlQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
    [encoder setComputePipelineState:self.aabbPipeline];

    // 4.
    [encoder setBuffer:outputBuffer offset:0 atIndex:0];
    [encoder setBytes:&tileX length:sizeof(int) atIndex:1];
    [encoder setBytes:&tileY length:sizeof(int) atIndex:2];
    [encoder setBytes:&imageSize length:sizeof(uint2) atIndex:3];
    [encoder setBytes:&random_seed length:sizeof(uint64_t) atIndex:4];

    // Index 5: Mode 2+
#if SCENE_MODE >= 2
    if (self.earthTextureBuffer) {
        [encoder setBuffer:self.earthTextureBuffer offset:0 atIndex:5];
    } else {
        id<MTLBuffer> dummy = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
        [encoder setBuffer:dummy offset:0 atIndex:5];
        #ifdef DEBUG
        NSLog(@"[DEBUG][LocalWorker] earthTextureBuffer missing, using fallback");
        #endif
    }
#else
    // Mode 1: shader buffer(5) dummy Metal validation
    id<MTLBuffer> dummy5 = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
    [encoder setBuffer:dummy5 offset:0 atIndex:5];
#endif

    // Index 6-9: BVH / Horse
    [encoder setBuffer:self.dynamicSceneBuffer offset:0 atIndex:6];
#if SCENE_MODE >= 4
    [encoder setBuffer:self.bvhNodesBuffer   offset:0 atIndex:7];
    [encoder setBuffer:self.primitivesBuffer offset:0 atIndex:8];
    [encoder setBuffer:self.triangleBuffer   offset:0 atIndex:9];
#else
    // Mode 1–3: shader buffer(7,8,9) dummy
    id<MTLBuffer> dummy7 = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dummy8 = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> dummy9 = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
    [encoder setBuffer:dummy7 offset:0 atIndex:7];
    [encoder setBuffer:dummy8 offset:0 atIndex:8];
    [encoder setBuffer:dummy9 offset:0 atIndex:9];
#endif

    struct RenderUniforms {
        simd_float3 eye;
        simd_float3 llc;
        simd_float3 hor;
        simd_float3 ver;
    } renderUni;




    // 2. body[@ uniforms ]

    NSDictionary *u = body[@"uniforms"];
    if (!u || !u[@"eye"]) {
        #ifdef DEBUG
        NSLog(@"[DEBUG] Task missing uniforms data");
        #endif
        return;
    }

    renderUni.eye = (simd_float3){[u[@"eye"][0] floatValue], [u[@"eye"][1] floatValue], [u[@"eye"][2] floatValue]};
    renderUni.llc = (simd_float3){[u[@"llc"][0] floatValue], [u[@"llc"][1] floatValue], [u[@"llc"][2] floatValue]};
    renderUni.hor = (simd_float3){[u[@"horiz"][0] floatValue], [u[@"horiz"][1] floatValue], [u[@"horiz"][2] floatValue]};
    renderUni.ver = (simd_float3){[u[@"vert"][0] floatValue], [u[@"vert"][1] floatValue], [u[@"vert"][2] floatValue]};

    // Eye Y 278.00
    #ifdef DEBUG
    NSLog(@"[DEBUG] Eye: %.2f, %.2f, %.2f", renderUni.eye.x, renderUni.eye.y, renderUni.eye.z);
    #endif

    [encoder setBytes:&renderUni length:sizeof(renderUni) atIndex:10];

    // MetalViewController.m processTaskFromDictionary
    id<MTLBuffer> debugBuf = [self.mtlDevice newBufferWithLength:1024 options:MTLResourceStorageModeShared];
    [encoder setBuffer:debugBuf offset:0 atIndex:11];

    

    // 5. Metal
    [encoder dispatchThreadgroups:MTLSizeMake(RENDER_SIZE, RENDER_SIZE, 1)
            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [encoder endEncoding];

    [cmd commit];
    [cmd waitUntilCompleted];

   
    float *res = (float *)debugBuf.contents;

    // 1. Tile (0,0)
    if (tileX == 0 && tileY == 0) {
        #ifdef DEBUG
        NSLog(@"[DEBUG] GPU shader sanity check (0,0)");
        NSLog(@"[DEBUG] Triangle count: %.0f (expected 96966)", res[0]);
        NSLog(@"[DEBUG] SceneTriangle size: %.0f (expected 72)", res[3]);
        NSLog(@"[DEBUG] Horse V0: (X:%.2f, Y:%.2f, Z:%.2f)", res[4], res[5], res[6]);
        #endif
        if (isnan(res[4]) || isnan(res[5]) || isnan(res[6])) {
            NSLog(@"[WARN] Vertex coordinate contains NaN!");
        }
        NSLog(@"---------------------------------");
    }

    // 2. (300, 0) BVH
    if (tileX == 300 && tileY == 0) {
        #ifdef DEBUG
        NSLog(@"[DEBUG] GPU horse leg debug (300,0)");
        // res[9] shader global_max_iters
        // res[10] shader global_max_stack
        NSLog(@"[DEBUG] Max iterations: %.0f", res[9]);
        NSLog(@"[DEBUG] Max stack depth: %.0f", res[10]);
        #endif

        if (res[9] >= 20480.0f) {
            #ifdef DEBUG
        NSLog(@"[WARN] BVH traversal cap (20480) reached — horse legs may vanish");
        #endif
        }
        if (res[10] >= 512.0f) {
            #ifdef DEBUG
        NSLog(@"[WARN] BVH stack full (512) — check BVH tree structure");
        #endif
        }
        NSLog(@"---------------------------------");
    }

    
    // 6. ( Socket )
    send(sock, outputBuffer.contents, RENDER_PACKET_SIZE, 0);
    NSLog(NSLocalizedString(@"LOCAL_WORKER_TASK_DONE", nil), taskId);
#endif
}


- (void)handleBinarySceneSync:(NSData *)payload {
    const uint8_t *raw = (const uint8_t *)payload.bytes;
    SceneHeaderBinary *h = (SceneHeaderBinary *)raw;

    // 1. Uniforms.m
    NSUInteger baseSize = 32 + (h->wall_count * 48) + (h->sphere_count * 32);
    NSUInteger nodesSize = h->bvh_node_count * 32;
    NSUInteger primsSize = h->bvh_primitive_count * 16;
    NSUInteger triSize   = h->triangle_count * 72; // SceneTriangleBinary = 72 bytes

    // 2. 🔍 ( 0 )
    float *firstTri = (float *)(raw + baseSize + nodesSize + primsSize);
    if (firstTri[0] == 0.0f && firstTri[1] == 0.0f && firstTri[2] == 0.0f) {
        NSLog(@"[ERROR] Sync source corrupted: triangle V0 is zero, skipping update.");
        return;
    }

    // 3. 🚨 dispatch_async
    NSData *sceneData = [NSData dataWithBytes:raw length:baseSize];
    NSData *nodesData = [NSData dataWithBytes:raw + baseSize length:nodesSize];
    NSData *primsData = [NSData dataWithBytes:raw + baseSize + nodesSize length:primsSize];
    NSData *triData   = [NSData dataWithBytes:raw + baseSize + nodesSize + primsSize length:triSize];

    [self updateLocalMetalBuffersWithScene:sceneData nodes:nodesData prims:primsData triangles:triData];

    #ifdef DEBUG
    NSLog(@"[DEBUG] Horse vertex data loaded: %lu bytes", (unsigned long)triData.length);
    #endif
}

- (void)localMetalWorkerLoop {

    while (self.localWorkerRunning) {
        @autoreleasepool {
            int sock = socket(AF_INET, SOCK_STREAM, 0);
            struct sockaddr_in serv_addr = {};
            serv_addr.sin_family = AF_INET;
           serv_addr.sin_port = htons(8081);
    //        serv_addr.sin_port = 8081;
            inet_pton(AF_INET, "127.0.0.1", &serv_addr.sin_addr);

            NSLog(NSLocalizedString(@"LOCAL_WORKER_CONNECTING", nil));
            if (connect(sock, (struct sockaddr *)&serv_addr, sizeof(serv_addr)) < 0) {
                close(sock);
                [NSThread sleepForTimeInterval:1.0];
                continue;
            }
            NSLog(NSLocalizedString(@"LOCAL_WORKER_CONNECTED", nil));

            // socket → IP workerIPMap
            // dispatch_sync workerDidConnect callback
            dispatch_sync(dispatch_get_main_queue(), ^{
                self.workerIPMap[@(sock)] = @"127.0.0.1 (Metal)";
            });

            // 🚀 1. ( )
            if (self.earthTextureBuffer == nil) {
                NSString *earthPath = [[NSBundle mainBundle] pathForResource:@"earth_map" ofType:@"raw"];
                NSData *earthData = [NSData dataWithContentsOfFile:earthPath];
                if (earthData) {
                    self.earthTextureBuffer = [self.mtlDevice newBufferWithBytes:earthData.bytes length:earthData.length options:MTLResourceStorageModeShared];
                    NSLog(NSLocalizedString(@"EARTH_TEX_LOADED", nil), (unsigned long)earthData.length);
                }
            }

            NSMutableData *recvBuffer = [NSMutableData data];
            uint8_t tempBuf[65536];
            uint2 imageSize = {WIDTH, HEIGHT};

            // 🚀 2. ( 116x116 * 3 channels * 4 bytes)
            id<MTLBuffer> outputBuffer = [self.mtlDevice newBufferWithLength:RENDER_PACKET_SIZE options:MTLResourceStorageModeShared];
            // GPU Shader
            id<MTLBuffer> debugBuf = [self.mtlDevice newBufferWithLength:1024 options:MTLResourceStorageModeShared];

            while (self.localWorkerRunning) {
                ssize_t n = recv(sock, tempBuf, sizeof(tempBuf), 0);
                if (n <= 0) break;
                [recvBuffer appendBytes:tempBuf length:n];

                while (recvBuffer.length >= sizeof(BinaryHeader)) {
                    BinaryHeader header;
                    [recvBuffer getBytes:&header length:sizeof(BinaryHeader)];

                    uint32_t magic = ntohl(header.magic);
                    uint32_t msgType = ntohl(header.msgType);
                    uint32_t payloadLen = ntohl(header.payloadLen);

                    // 🔍
                    if (magic != 0x52544353) {
                        [recvBuffer replaceBytesInRange:NSMakeRange(0, 1) withBytes:NULL length:0];
                        continue;
                    }
                    if (recvBuffer.length < sizeof(BinaryHeader) + payloadLen) break;

                    NSData *payload = [recvBuffer subdataWithRange:NSMakeRange(sizeof(BinaryHeader), payloadLen)];

                    // --- 🚀 1: (HTTP ) ---
                    if (msgType == 1) {
                        NSError *error = nil;
                        NSDictionary *dict = [NSJSONSerialization JSONObjectWithData:payload options:0 error:&error];
                        if (dict && [dict[@"command"] isEqualToString:@"SYNC_SCENE_HTTP"]) {
                            NSString *urlStr = dict[@"url"];
                            NSLog(NSLocalizedString(@"WORKER_SYNC_HTTP", nil), urlStr);
                            [self downloadAndLoadSceneFromURL:[NSURL URLWithString:urlStr]];
                        }
                    }
                    // --- 🚀 2: (JSON) ---
                    else if (msgType == 2) {
                        NSError *error = nil;
                        NSDictionary *root = [NSJSONSerialization JSONObjectWithData:payload options:0 error:&error];
                        NSDictionary *body = root[@"body"];

                        if (body && !error) {
                            int taskId = [body[@"task_id"] intValue];
                            int tileX = [body[@"tile"][@"x"] intValue];
                            int tileY = [body[@"tile"][@"y"] intValue];
                            uint64_t seed = [body[@"random_seed"] unsignedLongLongValue];

                            // B. SCENE_MODE buffer
#if SCENE_MODE >= 4
                            if (self.triangleBuffer == nil || self.dynamicSceneBuffer == nil) {
                                #ifdef DEBUG
        NSLog(@"[DEBUG] Task %d skipped: horse model HTTP sync not complete", taskId);
        #endif
#else
                            if (self.dynamicSceneBuffer == nil) {
                                #ifdef DEBUG
        NSLog(@"[DEBUG] Task %d skipped: scene data not ready", taskId);
        #endif
#endif
                            } else {
                                // C. RenderUniforms
                                struct {
                                    simd_float3 eye;
                                    simd_float3 llc;
                                    simd_float3 hor;
                                    simd_float3 ver;
                                } renderUni;
                                NSDictionary *u = body[@"uniforms"];
                                renderUni.eye = (simd_float3){[u[@"eye"][0] floatValue], [u[@"eye"][1] floatValue], [u[@"eye"][2] floatValue]};
                                renderUni.llc = (simd_float3){[u[@"llc"][0] floatValue], [u[@"llc"][1] floatValue], [u[@"llc"][2] floatValue]};
                                renderUni.hor = (simd_float3){[u[@"horiz"][0] floatValue], [u[@"horiz"][1] floatValue], [u[@"horiz"][2] floatValue]};
                                renderUni.ver = (simd_float3){[u[@"vert"][0] floatValue], [u[@"vert"][1] floatValue], [u[@"vert"][2] floatValue]};

                                NSLog(NSLocalizedString(@"WORKER_TILE_START", nil), tileX, tileY);

                                // D. Metal Command
                                id<MTLCommandBuffer> cmd = [self.mtlQueue commandBuffer];
                                id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
                                [encoder setComputePipelineState:self.aabbPipeline];

                                // Index 0-4:
                                [encoder setBuffer:outputBuffer offset:0 atIndex:0];
                                [encoder setBytes:&tileX length:sizeof(int) atIndex:1];
                                [encoder setBytes:&tileY length:sizeof(int) atIndex:2];
                                [encoder setBytes:&imageSize length:sizeof(uint2) atIndex:3];
                                [encoder setBytes:&seed length:sizeof(uint64_t) atIndex:4];

                                // Index 5: Mode 2+
#if SCENE_MODE >= 2
                                if (self.earthTextureBuffer) {
                                    [encoder setBuffer:self.earthTextureBuffer offset:0 atIndex:5];
                                } else {
                                    id<MTLBuffer> d5 = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
                                    [encoder setBuffer:d5 offset:0 atIndex:5];
                                }
#else
                                id<MTLBuffer> d5 = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
                                [encoder setBuffer:d5 offset:0 atIndex:5];
#endif

                                // Index 6-9: BVH / Horse
                                [encoder setBuffer:self.dynamicSceneBuffer offset:0 atIndex:6];
#if SCENE_MODE >= 4
                                [encoder setBuffer:self.bvhNodesBuffer   offset:0 atIndex:7];
                                [encoder setBuffer:self.primitivesBuffer offset:0 atIndex:8];
                                [encoder setBuffer:self.triangleBuffer   offset:0 atIndex:9];
#else
                                id<MTLBuffer> d7 = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
                                id<MTLBuffer> d8 = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
                                id<MTLBuffer> d9 = [self.mtlDevice newBufferWithLength:16 options:MTLResourceStorageModeShared];
                                [encoder setBuffer:d7 offset:0 atIndex:7];
                                [encoder setBuffer:d8 offset:0 atIndex:8];
                                [encoder setBuffer:d9 offset:0 atIndex:9];
#endif

                                // Index 10-11: Uniforms Debug
                                [encoder setBytes:&renderUni length:sizeof(renderUni) atIndex:10];
                                [encoder setBuffer:debugBuf offset:0 atIndex:11];

                                // Dispatch Grid (8x8 groups 116x116)
                                [encoder dispatchThreadgroups:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                                [encoder endEncoding];
                                [cmd commit];
                                [cmd waitUntilCompleted];

                                // E. ( )
                                float *debugRes = (float *)debugBuf.contents;
                                if (tileX == 300 && tileY == 0) {
                                    NSLog(@"[GPU Debug 300,0] Max Iters: %.0f, Max Stack: %.0f", debugRes[9], debugRes[10]);
                                }

                                // F.
                                send(sock, outputBuffer.contents, RENDER_PACKET_SIZE, 0);
                                NSLog(NSLocalizedString(@"LOCAL_WORKER_TASK_DONE", nil), taskId);
#if SCENE_MODE_SLEEP > 0
                                // Throttle Metal Local Worker to allow remote CUDA Workers
                                // to receive enough tiles. Tune SCENE_MODE_SLEEP above.
                                [NSThread sleepForTimeInterval:SCENE_MODE_SLEEP];
#endif
                            }
                        }
                    }
                    // 🔍
                    [recvBuffer replaceBytesInRange:NSMakeRange(0, sizeof(BinaryHeader) + payloadLen) withBytes:NULL length:0];
                }
            }
            close(sock);
        }
    }
}

// 🚀 HTTP
- (void)downloadAndLoadSceneFromURL:(NSURL *)url {

    NSData *sceneFullData = [NSData dataWithContentsOfURL:url];
    if (sceneFullData && sceneFullData.length > sizeof(SceneHeaderBinary)) {
        // Metal Buffer
        [self handleBinarySceneSync:sceneFullData];
        NSLog(NSLocalizedString(@"WORKER_HTTP_SYNC_OK", nil), (unsigned long)sceneFullData.length);
    } else {
        NSLog(@"[ERROR] HTTP model sync failed");
    }
}

- (NSData *)renderTileOnCPUWithTask_quick:(NSDictionary *)body {
    int tx = [body[@"tile"][@"x"] intValue];
    int ty = [body[@"tile"][@"y"] intValue];

    // 1.
    const SceneHeaderBinary *h = (const SceneHeaderBinary *)self.dynamicSceneBuffer.contents;
    const CPU_Triangle *triangles = (const CPU_Triangle *)self.triangleBuffer.contents;

    // 2.
    float *output = (float *)calloc(RENDER_SIZE * RENDER_SIZE * 3, sizeof(float));

    // 3.
    NSDictionary *u = body[@"uniforms"];
    CPU_Vec3 eye = { [u[@"eye"][0] floatValue], [u[@"eye"][1] floatValue], [u[@"eye"][2] floatValue] };
    CPU_Vec3 llc = { [u[@"llc"][0] floatValue], [u[@"llc"][1] floatValue], [u[@"llc"][2] floatValue] };
    CPU_Vec3 hor = { [u[@"horiz"][0] floatValue], [u[@"horiz"][1] floatValue], [u[@"horiz"][2] floatValue] };
    CPU_Vec3 ver = { [u[@"vert"][0] floatValue], [u[@"vert"][1] floatValue], [u[@"vert"][2] floatValue] };

    // atomic_int
    __block atomic_int horseHitCount = 0;

    dispatch_apply(RENDER_SIZE, dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), ^(size_t gy) {
        bool tileHasHorse = false;
        for (int gx = 0; gx < RENDER_SIZE; gx++) {

            // --- rd ---
            // A-6 (2026-12-01) was (tx + gx - 8) / 800.0f and (... - 8) / 600.0f.
            // This is the CPU worker's camera ray, so a stale literal here does not
            // show up as a wrong label -- it silently renders the wrong image.
            float u_coord = (float)(tx + gx - PADDING) / (float)WIDTH;
            float v_coord = (float)(ty + (int)gy - PADDING) / (float)HEIGHT;

            CPU_Vec3 target = c_add(llc, c_add((CPU_Vec3){hor.x*u_coord, hor.y*u_coord, hor.z*u_coord},
                                              (CPU_Vec3){ver.x*v_coord, ver.y*v_coord, ver.z*v_coord}));
            CPU_Vec3 rd = c_normalize(c_sub(target, eye));

            float closest = 1e20f;
            BOOL hit = NO;
            for (uint32_t i = 0; i < h->triangle_count; i++) {
                float t; CPU_Vec3 n;
                if (cpu_hit_triangle_mt_DisableBackfaceCulling(eye, rd, &triangles[i], 0.001f, closest, &t, &n)) {
                    closest = t;
                    hit = YES;
                }
            }

            size_t pixelIdx = (gy * RENDER_SIZE + (size_t)gx) * 3;
            if (hit) {
                output[pixelIdx] = 1.0f;
                tileHasHorse = true;
            } else {
                output[pixelIdx+2] = 0.2f;
            }
        }
        if (tileHasHorse) {
            atomic_fetch_add(&horseHitCount, 1);
        }
    });

    if (horseHitCount > 0) {
        #ifdef DEBUG
    NSLog(@"[DEBUG] Tile (%d,%d) hit horse — scanlines: %d", tx, ty, horseHitCount);
    #endif
    }

    NSData *result = [NSData dataWithBytes:output length:RENDER_PACKET_SIZE];
    free(output);
    return result;
}


- (NSData *)renderTileOnCPUWithTask:(NSDictionary *)body {
    int tx = [body[@"tile"][@"x"] intValue];
    int ty = [body[@"tile"][@"y"] intValue];

    const SceneHeaderBinary *h = (const SceneHeaderBinary *)self.dynamicSceneBuffer.contents;
    const BVHNodeBinary *nodes = (const BVHNodeBinary *)self.bvhNodesBuffer.contents;
    const BVHPrimitiveBinary *prims = (const BVHPrimitiveBinary *)self.primitivesBuffer.contents;
    const CPU_Triangle *triangles = (const CPU_Triangle *)self.triangleBuffer.contents;

    float *output = (float *)calloc(RENDER_SIZE * RENDER_SIZE * 3, sizeof(float));

    NSDictionary *u = body[@"uniforms"];
    CPU_Vec3 eye = { [u[@"eye"][0] floatValue], [u[@"eye"][1] floatValue], [u[@"eye"][2] floatValue] };
    CPU_Vec3 llc = { [u[@"llc"][0] floatValue], [u[@"llc"][1] floatValue], [u[@"llc"][2] floatValue] };
    CPU_Vec3 hor = { [u[@"horiz"][0] floatValue], [u[@"horiz"][1] floatValue], [u[@"horiz"][2] floatValue] };
    CPU_Vec3 ver = { [u[@"vert"][0] floatValue], [u[@"vert"][1] floatValue], [u[@"vert"][2] floatValue] };

    __block atomic_int horseHitCount = 0;

    dispatch_apply(RENDER_SIZE, dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_HIGH, 0), ^(size_t gy) {
        bool tileHasHorse = false;
        for (int gx = 0; gx < RENDER_SIZE; gx++) {
            // A-6 (2026-12-01) was (tx + gx - 8) / 800.0f and (... - 8) / 600.0f.
            // This is the CPU worker's camera ray, so a stale literal here does not
            // show up as a wrong label -- it silently renders the wrong image.
            float u_coord = (float)(tx + gx - PADDING) / (float)WIDTH;
            float v_coord = (float)(ty + (int)gy - PADDING) / (float)HEIGHT;

            CPU_Vec3 target = c_add(llc, c_add((CPU_Vec3){hor.x*u_coord, hor.y*u_coord, hor.z*u_coord},
                                              (CPU_Vec3){ver.x*v_coord, ver.y*v_coord, ver.z*v_coord}));
            CPU_Vec3 rd = c_normalize(c_sub(target, eye));

            CPU_HitRecord rec;

            // --- 🚀 AABB Debug ---
            int aabb_hit_count = 0; // AABB
            int stack[128];
            int ptr = 0;
            stack[ptr++] = 0;

            while (ptr > 0) {
                int curr = stack[--ptr];
                const BVHNodeBinary *node = &nodes[curr];

                // AABB
                float ta = 0.001f, tb = 1e20f;
                for (int i = 0; i < 3; i++) {
                    float v_ro = (i==0 ? eye.x : (i==1 ? eye.y : eye.z));
                    float v_rd = (i==0 ? rd.x : (i==1 ? rd.y : rd.z));
                    float invD = 1.0f / (v_rd + 1e-9f);
                    float t0 = (node->min_and_left[i] - v_ro) * invD;
                    float t1 = (node->max_and_right[i] - v_ro) * invD;
                    ta = fmaxf(ta, fminf(t0, t1));
                    tb = fminf(tb, fmaxf(t0, t1));
                }

                if (ta <= tb) {
                    aabb_hit_count++;

                    CPU_BitCast left_cast; left_cast.f = node->min_and_left[3];
                    int left_val = left_cast.i;
                    if (left_val >= 0) {
                        CPU_BitCast right_cast; right_cast.f = node->max_and_right[3];
                        stack[ptr++] = right_cast.i;
                        stack[ptr++] = left_val;
                    }
                }
            }

            size_t pixelIdx = (gy * RENDER_SIZE + (size_t)gx) * 3;

            
            if ([self cpu_hit_scene_bvh:eye rd:rd nodes:nodes prims:prims triangles:triangles header:h t_min:0.001f t_max:1e20f rec:&rec]) {
                output[pixelIdx] = 1.0f;
                tileHasHorse = true;
            } else {
                // AABB
                // count 50.0
                float heat = fminf(1.0f, (float)aabb_hit_count / 50.0f);
                output[pixelIdx+1] = heat; // AABB
                output[pixelIdx+2] = 0.2f;
            }
        }
        if (tileHasHorse) atomic_fetch_add(&horseHitCount, 1);
    });

    if (horseHitCount > 0) {
        #ifdef DEBUG
    NSLog(@"[DEBUG][CPU BVH] Tile (%d,%d) hit horse — scanlines: %d", tx, ty, horseHitCount);
    #endif
    }

    NSData *result = [NSData dataWithBytes:output length:RENDER_PACKET_SIZE];
    free(output);
    return result;
}

- (BOOL)cpu_hit_scene_bvh:(CPU_Vec3)ro rd:(CPU_Vec3)rd
                    nodes:(const BVHNodeBinary*)nodes
                    prims:(const BVHPrimitiveBinary*)prims
                triangles:(const CPU_Triangle*)tris
                   header:(const SceneHeaderBinary*)h
                    t_min:(float)t_min t_max:(float)t_max
                      rec:(CPU_HitRecord*)rec {
    int stack[256];
    int ptr = 0;
    stack[ptr++] = 0;
    float closest = t_max;
    BOOL hit_anything = NO;

    while (ptr > 0) {
        int curr = stack[--ptr];
        if (curr < 0 || curr >= (int)h->bvh_node_count) continue;

        const BVHNodeBinary *node = &nodes[curr];

        // 1. AABB
        float ta = t_min, tb = closest;
        for (int i = 0; i < 3; i++) {
            float invD = 1.0f / ((i==0?rd.x:(i==1?rd.y:rd.z)) + 1e-9f);
            float t0 = (node->min_and_left[i] - (i==0?ro.x:(i==1?ro.y:ro.z))) * invD;
            float t1 = (node->max_and_right[i] - (i==0?ro.x:(i==1?ro.y:ro.z))) * invD;
            ta = fmaxf(ta, fminf(t0, t1));
            tb = fminf(tb, fmaxf(t0, t1));
        }
        if (ta > tb) continue;

        // 2. ( )
        uint32_t *left_raw = (uint32_t *)&node->min_and_left[3];
        int left_val = (int)*left_raw;

        if (left_val < 0) {
            int start = abs(left_val) - 1;
            uint32_t *count_raw = (uint32_t *)&node->max_and_right[3];
            int count = (int)*count_raw;

            for (int i = 0; i < count; i++) {
                const BVHPrimitiveBinary *p = &prims[start + i];
                if (p->primitive_type == 2) { // Horse Triangle
                    // 🔥
                    if (p->primitive_index < h->triangle_count) {
                        float tt; CPU_Vec3 nt;
                        // MT
                        if (cpu_hit_triangle_mt_DisableBackfaceCulling(ro, rd, &tris[p->primitive_index], t_min, closest, &tt, &nt)) {
                            closest = tt;
                            hit_anything = YES;
                            rec->t = tt;
                        }
                    }
                }
            }
        } else {
            uint32_t *right_raw = (uint32_t *)&node->max_and_right[3];
            stack[ptr++] = (int)*right_raw;
            stack[ptr++] = left_val;
        }
    }
    return hit_anything;
}

@end

