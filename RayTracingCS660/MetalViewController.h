// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

//
//  MetalViewController.h
//  RayTracingCS660
//
//  Created by ngxial on 2025/7/17.
//
#ifndef MetalViewController_h
#define MetalViewController_h
//
//  MetalViewController.h
//  RayTracingCS660
// macOS + SwiftUI
//

#import <Cocoa/Cocoa.h>
#import <MetalKit/MetalKit.h>
#import "TaskManager.h"
#import "NetworkServer.h"





@interface MetalViewController : NSViewController <MTKViewDelegate, TaskManagerDelegate, NetworkServerDelegate>

// SwiftUI
- (void)setupWithDevice:(id<MTLDevice>)device view:(MTKView *)view;
- (void)mtkView:(MTKView *)view drawableSizeWillChange:(CGSize)size;


@property (nonatomic, strong) MTKView *metalView;
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> commandQueue;
@property (nonatomic, strong) id<MTLRenderPipelineState> displayPipelineState;
@property (nonatomic, strong) id<MTLSamplerState> samplerState;
@property (nonatomic, strong) id<MTLTexture> finalTexture;

@property (nonatomic, strong) TaskManager *taskManager;
@property (nonatomic, strong) NetworkServer *networkServer;

@property (nonatomic, strong) NSButton *startButton;
@property (nonatomic, strong) NSProgressIndicator *progressIndicator;
@property (nonatomic, strong) NSTextField *statusLabel;

@property (nonatomic, strong) NSThread *localMetalWorkerThread;
@property (nonatomic, assign) BOOL localWorkerRunning;


// Metal
@property (nonatomic, strong) id<MTLDevice> mtlDevice;
@property (nonatomic, strong) id<MTLCommandQueue> mtlQueue;
@property (nonatomic, strong) id<MTLComputePipelineState> aabbPipeline;
// 1. @interface
@property (nonatomic, strong) id<MTLBuffer> earthTextureBuffer;

@property (nonatomic, strong) id<MTLBuffer> dynamicSceneBuffer;

@property (nonatomic, strong) id<MTLBuffer> bvhNodesBuffer;
@property (nonatomic, strong) id<MTLBuffer> primitivesBuffer;
@property (nonatomic, strong) id<MTLBuffer> triangleBuffer; // 👈

@property (nonatomic, strong) NSDate *renderStartTime;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, NSNumber *> *workerTaskCounts;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, NSNumber *> *workerTaskTimes;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, NSString *>  *workerIPMap;
@property (nonatomic, strong) NSMutableArray<NSDictionary *>               *tileLogRecords;



- (void)startDistributedRendering;
- (void)startLocalMetalWorker;
- (void)stopLocalMetalWorker;
- (void)localMetalWorkerLoop;  

@end
#endif /* MetalViewController_h */

