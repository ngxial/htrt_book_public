// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public


//
//  TaskManager.m
//  RayTracingCS660
//

#import "TaskManager.h"

@interface TaskManager ()
@property (nonatomic, strong) NSMutableArray<Task *> *mutableTasks;
@property (nonatomic, strong) Uniforms *uniforms;
@property (nonatomic, assign) CGSize tileSize;

@property (nonatomic, strong) NSMutableSet<NSNumber *> *pendingTaskIds;
@property (nonatomic, strong) NSMutableSet<NSNumber *> *assignedTaskIds;
@property (nonatomic, strong) NSMutableSet<NSNumber *> *completedTaskIds;
@property (nonatomic, strong) NSMutableSet<NSNumber *> *failedTaskIds;


@property (nonatomic, strong) NSMutableDictionary<NSNumber *, Task *> *connectionToTask;

// A-14 (2026-12-03) was taskIdToConnection, a taskId -> socketKey map. That is
// 1:1, and speculative re-dispatch makes the relation 1:many, so it is now a
// set of holders per task. This is the structure that lets -releaseTask:
// fromWorker: tell "the last holder let go" from "one of several let go".
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, NSMutableSet<NSNumber *> *> *taskIdToHolders;

// A-14 (2026-12-03) per-worker dispatch instant; see -assignTimeForWorker:.
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, NSDate *> *connectionToAssignTime;
@end

// A-14 (2026-12-03) Cap on how many LIVE workers may hold the same tile at
// once. Dead holders are removed by -releaseTask:fromWorker:, so they do not
// count against this -- which is what makes 2 enough: one original plus one
// volunteer. Raising it only buys more duplicated work.
static const NSUInteger kMaxLiveHoldersPerTask = 2;

@implementation TaskManager

- (instancetype)initWithImageWidth:(NSUInteger)width height:(NSUInteger)height tileSize:(CGSize)tileSize uniforms:(Uniforms *)uniforms {
    self = [super init];
    if (self) {
        _currentJobId = [NSString stringWithFormat:@"job_%@", [[NSUUID UUID] UUIDString]];
        _tileSize = tileSize;
        _uniforms = uniforms;
        _mutableTasks = [NSMutableArray array];

        _pendingTaskIds = [NSMutableSet set];
        _assignedTaskIds = [NSMutableSet set];
        _completedTaskIds = [NSMutableSet set];
        _failedTaskIds = [NSMutableSet set];

        _connectionToTask = [NSMutableDictionary dictionary];
        _taskIdToHolders = [NSMutableDictionary dictionary];
        _connectionToAssignTime = [NSMutableDictionary dictionary];

        [self generateTasksWithWidth:width height:height];
    }
    return self;
}

- (void)generateTasksWithWidth:(NSUInteger)width height:(NSUInteger)height {
    NSInteger taskId = 0;
    for (NSInteger y = 0; y < height; y += _tileSize.height) {
        for (NSInteger x = 0; x < width; x += _tileSize.width) {
            Task *task = [[Task alloc] init];
            task.taskId = taskId;

            TileInfo *tile = [[TileInfo alloc] init];
            tile.x = x;
            tile.y = y;
            tile.width = MIN(_tileSize.width, width - x);
            tile.height = MIN(_tileSize.height, height - y);

            task.tile = tile;
            task.status = TaskStatusPending;

            [_mutableTasks addObject:task];
            [_pendingTaskIds addObject:@(taskId)];
            taskId++;
        }
    }
}

// A-14 (2026-12-03) Pick a tile to hand out a second time.
//
// Called only when the pending pool is empty and the render is unfinished,
// which means every remaining tile is held by somebody. That somebody is
// either dead or merely slow, and THIS CODE DOES NOT TRY TO FIND OUT: in an
// asynchronous system the two are not distinguishable, and a system that does
// not need to distinguish them is strictly simpler than one that guesses.
//
// Oldest dispatch first, because a holder that has been quiet longest is both
// the likeliest casualty and the likeliest straggler -- the same tile either
// way.
- (NSNumber *)speculativeTaskIdForWorker:(WorkerConnection *)worker {
    if (_completedTaskIds.count >= _mutableTasks.count) return nil;

    NSNumber *socketKey = @(worker.nativeSocket);
    NSNumber *bestId = nil;
    NSDate *bestTime = nil;

    for (NSNumber *tid in _assignedTaskIds) {
        if (tid.integerValue < 0 || tid.integerValue >= (NSInteger)_mutableTasks.count) continue;
        Task *t = _mutableTasks[tid.integerValue];
        if (t.status != TaskStatusAssigned) continue;

        NSMutableSet<NSNumber *> *holders = _taskIdToHolders[tid];
        if ([holders containsObject:socketKey]) continue;      // pointless
        if (holders.count >= kMaxLiveHoldersPerTask) continue; // bounded

        if (!t.assignedTime) continue;
        if (!bestTime || [t.assignedTime compare:bestTime] == NSOrderedAscending) {
            bestTime = t.assignedTime;
            bestId = tid;
        }
    }
    return bestId;
}

- (BOOL)assignTaskToWorker:(WorkerConnection *)worker {
    if (!worker) return NO;

    // A-14 (2026-12-03) Duplicate dispatch as the fault-tolerance mechanism.
    // This was in the original design for this renderer and is being restored,
    // not invented: the 2026-12-03 Wi-Fi test showed that waiting for a
    // disconnect event (A-1 + A-12) cannot cover a peer that goes silent
    // without sending anything.
    //
    // THE TRIGGER IS AN OBSERVED EVENT, NOT A TIMEOUT. The condition is "a
    // worker asked for work and there was none to give, yet the render is not
    // finished". The worker's own request is the event; nothing is polled and
    // no threshold is guessed. That matters, because the reason
    // -retryFailedOrTimeoutTasks was deleted in A-2 still stands: in a
    // heterogeneous cluster there is no single answer to "how long is too
    // long" -- one Mode 4 tile is seconds on the Mac and hours on the Jetson.
    //
    // CORRECTNESS comes from A-3's idempotency guard in -markTaskAsCompleted:,
    // which already existed for A-1's late packets and covers this unchanged:
    // the first result for a tile wins and later ones are discarded.
    BOOL speculative = NO;
    NSNumber *taskIdNum = [_pendingTaskIds anyObject];
    if (!taskIdNum) {
        taskIdNum = [self speculativeTaskIdForWorker:worker];
        if (!taskIdNum) return NO;
        speculative = YES;
    }

    Task *task = _mutableTasks[taskIdNum.integerValue];

    // P0 spheres
    JsonMessage *msg = [JsonMessage lightTaskMessageWithJobId:self.currentJobId
                                                       taskId:task.taskId
                                                         tile:task.tile
                                                     uniforms:self.uniforms
                                                     sceneVer:@"2026_P0_STABLE"];

    task.assignedMessage = msg;
    task.status = TaskStatusAssigned;

    NSDate *now = [NSDate date];
    if (speculative) {
        // Leave task.worker and task.assignedTime pointing at the FIRST
        // dispatch. Overwriting them would silently redefine what the per-tile
        // duration at MetalViewController.m measures -- exactly the class of
        // bug that made a year of tile timings worthless (A-11), so the
        // per-worker clock lives in connectionToAssignTime instead.
        task.retryCount += 1;
    } else {
        task.worker = worker;
        task.assignedTime = now;
    }

    [_pendingTaskIds removeObject:taskIdNum];
    [_assignedTaskIds addObject:taskIdNum];

    NSNumber *socketKey = @(worker.nativeSocket);
    _connectionToTask[socketKey] = task;
    _connectionToAssignTime[socketKey] = now;

    NSMutableSet<NSNumber *> *holders = _taskIdToHolders[taskIdNum];
    if (!holders) {
        holders = [NSMutableSet set];
        _taskIdToHolders[taskIdNum] = holders;
    }
    [holders addObject:socketKey];

    if (speculative) {
        NSLog(@"[Server] Tile %ld dispatched again (pool empty, now %lu live "
              @"holders, attempt %ld) -- first result wins",
              (long)task.taskId, (unsigned long)holders.count,
              (long)(task.retryCount + 1));
    }

    if ([self.delegate respondsToSelector:@selector(taskManager:didAssignTask:toWorker:)]) {
        [self.delegate taskManager:self didAssignTask:msg toWorker:worker];
    }

    return YES;
}

- (void)markTaskAsCompleted:(NSInteger)taskId fromWorker:(WorkerConnection *)worker pixelData:(NSData *)data {
    if (taskId >= _mutableTasks.count) return;

    Task *task = _mutableTasks[taskId];

    // A-3 (2026-12-01) Idempotency guard. Once A-1 returns an orphaned task to
    // the pending pool the same tile can be rendered twice: worker A drops out,
    // B re-renders and reports, then A's late packet still arrives.
    // _completedTaskIds is a set, so the count itself stays correct -- but
    // without this guard the "count == total" test below fires a second time
    // and taskManagerDidCompleteAllTasks: runs twice.
    if (task.status == TaskStatusCompleted) return;

    task.status = TaskStatusCompleted;

    NSNumber *taskIdNum = @(taskId);
    [_assignedTaskIds removeObject:taskIdNum];
    [_completedTaskIds addObject:taskIdNum];

    // A-14 (2026-12-03, revised 10:20 after the first live firing) Release only
    // the worker that just reported. It owes nothing now.
    //
    // The first version of this cleared EVERY holder's mapping, on the reasoning
    // that the tile was done so nobody owed it any more. That reasoning was
    // fine; the consequence was not. A second worker's late result then found
    // no task at all, so -didReceiveBinaryResult: took its "!task" branch and
    // logged a PACKET SIZE ERROR for a perfectly well-formed packet -- and the
    // duplicate-result guard written for exactly this case became unreachable.
    // The 10:11 log shows it: tile 47 went to the local worker, was re-dispatched
    // to the remote one by -assignTaskToWorker: below, came back from the remote
    // worker first, and the local worker's later result produced no diagnostic
    // anyone could read.
    //
    // Keeping the other holders' mappings lets a late result still resolve to
    // its task, so the caller can recognise it as a duplicate and say so. Those
    // holders are cleaned up when they report (here) or disconnect
    // (-releaseTask:fromWorker:), and a Completed task is never handed out
    // again because -speculativeTaskIdForWorker: only considers Assigned ones.
    NSNumber *reporterKey = worker ? @(worker.nativeSocket) : nil;
    if (reporterKey) {
        [_connectionToTask removeObjectForKey:reporterKey];
        [_connectionToAssignTime removeObjectForKey:reporterKey];
        [_taskIdToHolders[taskIdNum] removeObject:reporterKey];
    }

    if ([self.delegate respondsToSelector:@selector(taskManager:didCompleteTask:withPixelData:)]) {
        [self.delegate taskManager:self didCompleteTask:task withPixelData:data];
    }

    if (_completedTaskIds.count == _mutableTasks.count) {
        if ([self.delegate respondsToSelector:@selector(taskManagerDidCompleteAllTasks:)]) {
            [self.delegate taskManagerDidCompleteAllTasks:self];
        }
    }
}

// A-14 (2026-12-03) replaces -markTaskAsTimeout:(NSInteger)taskId.
//
// The old version returned the task to the pending pool unconditionally, which
// was right while a tile could only ever have one holder. Under speculative
// re-dispatch it is not: if the second worker drops out, the first may still
// be rendering, and resetting the task would hand it out a third time for no
// reason. So the release is now per-worker, and the task goes back to pending
// only when the last live holder is gone.
//
// The name changed with the signature on purpose. "Timeout" was always the
// wrong word -- nothing here times anything out; a worker disconnected.
- (void)releaseTask:(NSInteger)taskId fromWorker:(WorkerConnection *)worker {
    if (taskId < 0 || taskId >= (NSInteger)_mutableTasks.count) return;
    Task *task = _mutableTasks[taskId];
    if (!task) return;

    NSNumber *taskIdNum = @(taskId);

    if (worker) {
        NSNumber *socketKey = @(worker.nativeSocket);
        [_connectionToTask removeObjectForKey:socketKey];
        [_connectionToAssignTime removeObjectForKey:socketKey];
        [_taskIdToHolders[taskIdNum] removeObject:socketKey];
    }

    // Already finished by somebody: only the bookkeeping above was needed.
    if (task.status == TaskStatusCompleted) return;

    NSUInteger live = _taskIdToHolders[taskIdNum].count;
    if (live > 0) {
        NSLog(@"[Server] Tile %ld still held by %lu other worker(s) -- "
              @"not returned to pending", (long)taskId, (unsigned long)live);
        return;
    }

    task.status = TaskStatusPending;
    task.worker = nil;
    [_assignedTaskIds removeObject:taskIdNum];
    [_pendingTaskIds addObject:taskIdNum];
    [_taskIdToHolders removeObjectForKey:taskIdNum];
}

// A-14 (2026-12-03) see TaskManager.h for why this exists.
- (NSDate *)assignTimeForWorker:(WorkerConnection *)worker {
    if (!worker) return nil;
    return _connectionToAssignTime[@(worker.nativeSocket)];
}

// A-2 (2026-12-01) -retryFailedOrTimeoutTasks was removed from here.
//
// Its body was a single comment, so calling it did nothing -- and it WAS being
// called, from -startDistributedRendering, which reads as if reclaim were
// handled. An empty method with a caller is worse than no method at all.
//
// It is not reimplemented, for the reason the book already gives: a retry
// sweep needs a timeout threshold, and in a heterogeneous cluster there is no
// single answer to "how long is too long". One Mode 4 tile takes hours on the
// Jetson and a fraction of a second on the Mac -- and even inside one Mac the
// measured spread across 48 tiles is 0.007 to 0.088 sec, a factor of 12.
// A threshold that misfires is worse than no threshold.
//
// A-1 reclaims the task on worker disconnect instead. Disconnect is an
// observed event, not an inference from elapsed time, so no threshold is
// needed. That covers the failure this stub was meant to cover.
//
// A-14 (2026-12-03) AMENDS THE LAST SENTENCE. It covers the failures that are
// announced. The 2026-12-03 tests separated two of them:
//   worker process killed  -> RST -> errno 54 -> A-12 -> A-1 reclaims   48/48
//   worker Wi-Fi switched off -> nothing sent -> no event at all        47/48
// A silent peer announces nothing, so there is no disconnect to observe and
// A-1 never runs. The answer is still not a timeout: A-14 hands the tile to a
// second worker when one asks for work and there is none, which is also an
// observed event. See -assignTaskToWorker:.

- (NSInteger)completedCount {
    return _completedTaskIds.count;
}

- (NSArray<Task *> *)allTasks {
    return [_mutableTasks copy];
}

- (TaskStatus)statusOfTaskId:(NSInteger)taskId {
    if (taskId < _mutableTasks.count) {
        return _mutableTasks[taskId].status;
    }
    return TaskStatusFailed;
}


- (Task *)taskForWorker:(WorkerConnection *)worker {
    if (!worker) return nil;

    // nativeSocket Key Task
    NSNumber *socketKey = @(worker.nativeSocket);
    return self.connectionToTask[socketKey];
}

@end
