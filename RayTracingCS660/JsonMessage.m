// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

#import "JsonMessage.h"

// ---------------------------------------------------------
// SCENE_MODE aabb.metal / MetalViewController.m / Uniforms.m
//   1 = Ch 3: Empty Cornell Box
//   2 = Ch 4: + Glass Ball + Metal Ball
//   3 = Ch 5: + Short Box + Tall Box
//   4 = Ch 6: + Horse.obj / BVH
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

@implementation JsonMessage

#pragma mark - Lightweight Task Factory (no scene data)

+ (instancetype)lightTaskMessageWithJobId:(NSString *)jobId
                                   taskId:(NSInteger)taskId
                                     tile:(TileInfo *)tile
                                 uniforms:(Uniforms *)uniforms
                                 sceneVer:(NSString *)sceneVer {

    NSMutableDictionary *header = [NSMutableDictionary dictionary];
    header[@"msg_id"]    = [[NSUUID UUID] UUIDString];
    header[@"msg_type"]  = @(JsonMessageTypeTask);
    header[@"timestamp"] = [self currentTimestamp];

    NSMutableDictionary *body = [NSMutableDictionary dictionary];
    body[@"task_id"]     = @(taskId);
    body[@"job_id"]      = jobId;
    body[@"random_seed"] = @(arc4random_uniform(1000000) + 1);
    body[@"scene_ver"]   = sceneVer;

    body[@"tile"] = @{
        @"x": @(tile.x), @"y": @(tile.y),
        @"w": @(tile.width), @"h": @(tile.height)
    };

    body[@"uniforms"] = @{
        @"eye":   @[@(uniforms.cameraOrigin.x),    @(uniforms.cameraOrigin.y),    @(uniforms.cameraOrigin.z)],
        @"llc":   @[@(uniforms.lowerLeftCorner.x), @(uniforms.lowerLeftCorner.y), @(uniforms.lowerLeftCorner.z)],
        @"horiz": @[@(uniforms.horizontal.x),      @(uniforms.horizontal.y),      @(uniforms.horizontal.z)],
        @"vert":  @[@(uniforms.vertical.x),        @(uniforms.vertical.y),        @(uniforms.vertical.z)],
        @"light": @[@(uniforms.lightPos.x),        @(uniforms.lightPos.y),        @(uniforms.lightPos.z)]
    };

    // scene_binary scene data SYNC_SCENE
    // tile task TLV

    return [[self alloc] initWithType:JsonMessageTypeTask header:header body:body];
}

#pragma mark - Scene Sync Factory (Mode 1-3, sent once on connection)

+ (instancetype)syncSceneMessageWithUniforms:(Uniforms *)uniforms
                                       jobId:(NSString *)jobId {

    static NSData *cachedSceneData = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        cachedSceneData = [uniforms serializeSceneToBinaryWithTriangles:nil
                                                            primitives:nil
                                                             triangles:nil];
        NSLog(NSLocalizedString(@"SCENE_BINARY_BUILT", nil),
              (unsigned long)cachedSceneData.length);
    });

    SceneHeaderBinary *h = (SceneHeaderBinary *)cachedSceneData.bytes;
    NSLog(NSLocalizedString(@"JSON_HEADER_INFO", nil), h->wall_count, h->sphere_count, h->triangle_count, h->bvh_node_count, h->bvh_primitive_count);

    

    


    NSMutableDictionary *header = [NSMutableDictionary dictionary];
    header[@"msg_id"]    = [[NSUUID UUID] UUIDString];
    header[@"msg_type"]  = @(JsonMessageTypeCommand);
    header[@"timestamp"] = [self currentTimestamp];

    NSMutableDictionary *body = [NSMutableDictionary dictionary];
    body[@"command"]        = @"SYNC_SCENE";
    body[@"job_id"]         = jobId;
    body[@"scene_data"]     = [cachedSceneData base64EncodedStringWithOptions:0];
    body[@"scene_data_len"] = @(cachedSceneData.length);

    return [[self alloc] initWithType:JsonMessageTypeCommand header:header body:body];
}

#pragma mark - Other Factory Methods

+ (instancetype)resultMessageWithTaskId:(NSInteger)taskId
                                  jobId:(NSString *)jobId
                                 status:(BOOL)success
                              pixelData:(NSData *)pixelData
                          computeTimeMs:(NSInteger)computeTimeMs
                                  error:(NSString *)error {
    NSMutableDictionary *header = [NSMutableDictionary dictionary];
    header[@"msg_id"]    = [[NSUUID UUID] UUIDString];
    header[@"msg_type"]  = @(JsonMessageTypeResult);

    NSMutableDictionary *body = [NSMutableDictionary dictionary];
    body[@"task_id"] = @(taskId);
    body[@"job_id"]  = jobId;
    body[@"status"]  = success ? @"success" : @"error";
    if (error) body[@"error"] = error;

    return [[self alloc] initWithType:JsonMessageTypeResult header:header body:body];
}

+ (instancetype)messageFromJsonString:(NSString *)jsonString error:(NSError **)error {
    NSData *data = [jsonString dataUsingEncoding:NSUTF8StringEncoding];
    if (!data) return nil;
    NSDictionary *dict = [NSJSONSerialization JSONObjectWithData:data options:0 error:error];
    if (!dict) return nil;
    NSDictionary *header = dict[@"header"];
    NSDictionary *body   = dict[@"body"];
    JsonMessageType type = [header[@"msg_type"] integerValue];
    return [[self alloc] initWithType:type header:header body:body];
}

#pragma mark - Instance methods

- (instancetype)initWithType:(JsonMessageType)type
                      header:(NSDictionary *)header
                        body:(NSDictionary *)body {
    self = [super init];
    if (self) {
        _type   = type;
        _header = [header copy];
        _body   = [body copy];
        _msgId  = header[@"msg_id"];
    }
    return self;
}

- (NSString *)toJsonString {
    NSMutableDictionary *fullHeader = [self.header mutableCopy];
    NSDictionary *tempRoot = @{@"header": fullHeader, @"body": self.body};
    NSData *tempData = [NSJSONSerialization dataWithJSONObject:tempRoot options:0 error:nil];
    fullHeader[@"msg_len"] = @(tempData.length);
    NSDictionary *finalRoot = @{@"header": fullHeader, @"body": self.body};
    NSData *finalData = [NSJSONSerialization dataWithJSONObject:finalRoot options:0 error:nil];
    return [[NSString alloc] initWithData:finalData encoding:NSUTF8StringEncoding];
}

- (NSDictionary *)toDictionary {
    return @{ @"header": self.header ?: @{}, @"body": self.body ?: @{} };
}

+ (NSString *)currentTimestamp {
    NSDateFormatter *formatter = [[NSDateFormatter alloc] init];
    formatter.timeZone  = [NSTimeZone timeZoneWithAbbreviation:@"UTC"];
    formatter.dateFormat = @"yyyy-MM-dd'T'HH:mm:ss.SSS'Z'";
    return [formatter stringFromDate:[NSDate date]];
}

@end

