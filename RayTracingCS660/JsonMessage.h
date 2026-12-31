// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

//
//  JsonMessage.h
// RayTracingCS660 -
//

#ifndef JsonMessage_h
#define JsonMessage_h

#import <Foundation/Foundation.h>
#import <simd/simd.h>
#import "TileInfo.h"
#import "Uniforms.h"

typedef NS_ENUM(NSInteger, JsonMessageType) {
    JsonMessageTypeTask,
    JsonMessageTypeResult,
    JsonMessageTypeCommand,   // (L2 Sync)
    JsonMessageTypeStatus,
    JsonMessageTypeHeartbeat
};

@interface JsonMessage : NSObject

@property (nonatomic, strong, readonly) NSString *msgId;
@property (nonatomic, assign, readonly) JsonMessageType type;
@property (nonatomic, strong, readonly) NSDictionary *header;
@property (nonatomic, strong, readonly) NSDictionary *body;
@property (nonatomic, assign, readonly) NSUInteger messageLength;

// --- [ ] ---
+ (instancetype)lightTaskMessageWithJobId:(NSString *)jobId
                                  taskId:(NSInteger)taskId
                                    tile:(TileInfo *)tile
                                 uniforms:(Uniforms *)uniforms
                                 sceneVer:(NSString *)sceneVer;


+ (instancetype)resultMessageWithTaskId:(NSInteger)taskId
                                 jobId:(NSString *)jobId
                                status:(BOOL)success
                            pixelData:(NSData *)pixelData
                        computeTimeMs:(NSInteger)computeTimeMs
                                error:(NSString *)error;

- (instancetype)initWithType:(JsonMessageType)type
                      header:(NSDictionary *)header
                        body:(NSDictionary *)body;

+ (instancetype)messageFromJsonString:(NSString *)jsonString error:(NSError **)error;
+ (instancetype)syncSceneMessageWithUniforms:(Uniforms *)uniforms
                                       jobId:(NSString *)jobId;
- (NSString *)toJsonString;
- (NSDictionary *)toDictionary;

@end
#endif /* JsonMessage_h */
