// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

//
//  TaskManager.h
//  RayTracingCS660
//

#import <Foundation/Foundation.h>
#import "JsonMessage.h"
#import "TileInfo.h"
#import "Uniforms.h"
#import "WorkerConnection.h"

@class TaskManager;

typedef NS_ENUM(NSInteger, TaskStatus) {
    TaskStatusPending,
    TaskStatusAssigned,
    TaskStatusCompleted,
    TaskStatusFailed
};

@interface Task : NSObject
@property (nonatomic, assign) NSInteger taskId;
@property (nonatomic, strong) TileInfo *tile;
@property (nonatomic, strong) JsonMessage *assignedMessage;
@property (nonatomic, assign) TaskStatus status;
@property (nonatomic, assign) NSInteger retryCount;
@property (nonatomic, strong) NSDate *assignedTime;
@property (nonatomic, weak) WorkerConnection *worker;
@end

@protocol TaskManagerDelegate <NSObject>
- (void)taskManager:(TaskManager *)manager didCompleteTask:(Task *)task withPixelData:(NSData *)pixelData;
- (void)taskManagerDidCompleteAllTasks:(TaskManager *)manager;
// NetworkServer
- (void)taskManager:(TaskManager *)manager didAssignTask:(JsonMessage *)taskMessage toWorker:(WorkerConnection *)worker;
@end

@interface TaskManager : NSObject

@property (nonatomic, weak) id<TaskManagerDelegate> delegate;
@property (nonatomic, strong, readonly) NSArray<Task *> *allTasks;
@property (nonatomic, assign, readonly) NSInteger completedCount;
@property (nonatomic, strong, readonly) NSString *currentJobId;
@property (nonatomic, strong, readonly) Uniforms *uniforms;

- (instancetype)initWithImageWidth:(NSUInteger)width
                             height:(NSUInteger)height
                           tileSize:(CGSize)tileSize
                           uniforms:(Uniforms *)uniforms;


- (BOOL)assignTaskToWorker:(WorkerConnection *)worker;


- (void)markTaskAsCompleted:(NSInteger)taskId fromWorker:(WorkerConnection *)worker pixelData:(NSData *)data;

// A-14 (2026-12-03) replaces -markTaskAsTimeout:, which took only a taskId.
// With speculative re-dispatch a tile can be held by more than one worker, so
// releasing it has to say WHICH worker let go: the task goes back to the
// pending pool only when no live holder is left. See TaskManager.m.
// Caller: -networkServer:workerDidDisconnect: in MetalViewController.m (A-1).
- (void)releaseTask:(NSInteger)taskId fromWorker:(WorkerConnection *)worker;

// A-2 (2026-12-01) -retryFailedOrTimeoutTasks removed. See TaskManager.m.

- (TaskStatus)statusOfTaskId:(NSInteger)taskId;

- (Task *)taskForWorker:(WorkerConnection *)worker;

// A-14 (2026-12-03) When a tile is dispatched twice, Task.assignedTime can no
// longer serve as the clock for "how long did this worker take" -- it belongs
// to whichever dispatch was last. This returns the moment THIS worker was
// given its current task, so per-tile timings stay per-worker.
// Returns nil if the worker holds nothing.
- (NSDate *)assignTimeForWorker:(WorkerConnection *)worker;

@end
