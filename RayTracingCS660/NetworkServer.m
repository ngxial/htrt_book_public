// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

//
//  NetworkServer.m
//  RayTracingCS660
//
//  Created by ngxial on 2025/11/24.
//

#import <Foundation/Foundation.h>
#import "NetworkServer.h"
#import "WorkerConnection.h"
#import <CFNetwork/CFNetwork.h>
// POSIX header socket
#import <sys/socket.h>
#import <netinet/in.h>
#import <arpa/inet.h>
#import <netinet/tcp.h>   // A-13 (2026-12-03): TCP_KEEPALIVE / KEEPINTVL / KEEPCNT
#import <unistd.h>
#import "Uniforms.h"


// --- 1. 116x116 ---
#define TILE_SIZE 100
#define PADDING 8
#define RENDER_SIZE (TILE_SIZE + 2 * PADDING) // 116
#define RAW_FLOAT_SIZE (RENDER_SIZE * RENDER_SIZE * 3 * sizeof(float)) // 161,472 bytes

#define HTTP_PORT @"8090"
#define ASSET_DIR @"/tmp/rt_assets"


// (TLV )
typedef struct __attribute__((packed)) {
    uint32_t magic;      // 0x52544353 (RTCS)
    uint32_t msgType;    // 1: Scene Data, 2: Task JSON
    uint32_t payloadLen; 
} BinaryHeader;


@interface NetworkServer () <NSStreamDelegate>

@property (nonatomic, strong) NSMutableArray *workers;
@property (nonatomic, assign) CFSocketRef listeningSocket;
@end

@implementation NetworkServer

// ---------------------------------------------------------
// HTTP Server
// ---------------------------------------------------------
- (void)setupAndStartHTTPServer {
    // 1.
    NSFileManager *fileManager = [NSFileManager defaultManager];
    if (![fileManager fileExistsAtPath:ASSET_DIR]) {
        [fileManager createDirectoryAtPath:ASSET_DIR withIntermediateDirectories:YES attributes:nil error:nil];
    }

    // 2.
    if (self.httpServerTask && [self.httpServerTask isRunning]) {
        [self.httpServerTask terminate];
    }

    // 3. NSTask Python HTTP Server
    // python3 -m http.server 8090 --directory /tmp/rt_assets
    self.httpServerTask = [[NSTask alloc] init];
    [self.httpServerTask setLaunchPath:@"/usr/bin/python3"];
    [self.httpServerTask setArguments:@[@"-m", @"http.server", HTTP_PORT, @"--directory", ASSET_DIR]];

    // Xcode Console
    [self.httpServerTask setStandardOutput:[NSFileHandle fileHandleWithNullDevice]];
    [self.httpServerTask setStandardError:[NSFileHandle fileHandleWithNullDevice]];

    NSError *error;
    if (![self.httpServerTask launchAndReturnError:&error]) {
        NSLog(NSLocalizedString(@"HTTP_START_FAILED", nil), error.localizedDescription);
    } else {
        NSLog(NSLocalizedString(@"HTTP_SERVER_STARTED", nil), HTTP_PORT, ASSET_DIR);
    }
}

// init
- (instancetype)initWithPort:(uint16_t)port taskManager:(TaskManager *)taskManager {
    self = [super init];
    if (self) {
        _port = port;
        _taskManager = taskManager;
        _workers = [NSMutableArray array];  // NSMutableArray
        _isRunning = NO;
    }
    return self;
}

// getter
- (NSArray<WorkerConnection *> *)workers {
    return [_workers copy];  
}

- (BOOL)start {

    // A. HTTP Server
    [self setupAndStartHTTPServer];

    if (_isRunning) return YES;

    // --- BSD socket CFSocket ---
    // CFSocketCreate SO_REUSEADDR
    // Xcode port TIME_WAIT bind

    // 1. BSD socket() fd
    int nativeFd = socket(PF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (nativeFd < 0) {
        #ifdef DEBUG
    NSLog(@"[DEBUG] socket() failed: %s", strerror(errno));
    #endif
        return NO;
    }

    // 2. bind SO_REUSEADDR + SO_REUSEPORT macOS
    int yes = 1;
    setsockopt(nativeFd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    setsockopt(nativeFd, SOL_SOCKET, SO_REUSEPORT, &yes, sizeof(yes));

    // 3. bind htons port byte order
    struct sockaddr_in addr = {0};
    addr.sin_len         = sizeof(addr);
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons(self.port);   // ✅ htons()
    addr.sin_addr.s_addr = htonl(INADDR_ANY);

    if (bind(nativeFd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        #ifdef DEBUG
    NSLog(@"[DEBUG] bind() failed: %s", strerror(errno));
    #endif
        close(nativeFd);
        return NO;
    }

    // 4. listen
    if (listen(nativeFd, 10) < 0) {
        #ifdef DEBUG
    NSLog(@"[DEBUG] listen() failed: %s", strerror(errno));
    #endif
        close(nativeFd);
        return NO;
    }

    // 5. fd CFSocket CFSocket bind
    CFSocketContext context = {0, (__bridge void *)self, NULL, NULL, NULL};
    _listeningSocket = CFSocketCreateWithNative(
        kCFAllocatorDefault,
        nativeFd,
        kCFSocketAcceptCallBack,
        AcceptCallback,
        &context
    );

    if (!_listeningSocket) {
        #ifdef DEBUG
    NSLog(@"[DEBUG] CFSocketCreateWithNative failed");
    #endif
        close(nativeFd);
        return NO;
    }

    CFRunLoopSourceRef source = CFSocketCreateRunLoopSource(
        kCFAllocatorDefault, _listeningSocket, 0);
    CFRunLoopAddSource(CFRunLoopGetCurrent(), source, kCFRunLoopCommonModes);
    CFRelease(source);

    _isRunning = YES;
    NSLog(NSLocalizedString(@"NET_SERVER_STARTED", nil), self.port);
    return YES;
}

static void AcceptCallback(CFSocketRef s, CFSocketCallBackType type, CFDataRef address, const void *data, void *info) {
    if (type != kCFSocketAcceptCallBack) return;

    NetworkServer *server = (__bridge NetworkServer *)info;
    CFSocketNativeHandle nativeSocket = *(CFSocketNativeHandle *)data;
    [server handleNewConnection:nativeSocket];
}

- (void)handleNewConnection:(CFSocketNativeHandle)nativeSocketHandle {
    // ─── A-13 (2026-12-03): TCP keepalive on every accepted worker socket ───
    //
    // WHY. The 2026-12-03 disconnect tests produced two different outcomes
    // from what looked like "the worker went away":
    //
    //   Case 1, cornell_win.exe terminated:  the Windows network stack sends
    //     RST for the closed socket. macOS surfaces errno 54 (ECONNRESET) and
    //     the stream fires NSStreamEventErrorOccurred, which A-12 handles. The
    //     render finished 48/48.
    //
    //   Case 2, Wi-Fi switched off on the worker machine:  NOTHING is sent. No
    //     RST, no FIN. The connection stays ESTABLISHED on this side and the
    //     peer is simply silent. A-12 has no event to catch, so the task was
    //     never reclaimed and the render stopped at 47/48, waiting forever on
    //     tile 10.
    //
    // A-12 detects a peer that SAYS it is going. Only the TCP layer can detect
    // a peer that stops answering, because only it knows an ACK never came.
    //
    // WHAT THIS FIXES. Measured on the 09:35 re-test: Case 2 came back 48/48,
    // with errno 60 (ETIMEDOUT) raised within 12.54 s of the worker's last
    // report -- the keepalive settings below predict 5 + 3*2 = 11 s. Without
    // them macOS waits 7200 s on an idle connection. So this IS what fixes
    // Case 2.
    //
    // That corrects what this comment said when it was written at 09:11, which
    // was that keepalive "is NOT the primary fix" and covered only half of
    // Case 2. The mechanism described was right: the idle timer only runs while
    // the connection is idle, and unacknowledged outbound data puts the
    // retransmission timer in charge instead (net.inet.tcp.maxrxtshift,
    // default 12, i.e. minutes). The WEIGHTING was wrong. A worker ACKs its
    // tile in milliseconds and then renders for seconds, so the connection is
    // idle for all but a sliver of each cycle, and the sub-case keepalive
    // cannot help with is that sliver -- not half.
    //
    // A-14 (speculative re-dispatch in TaskManager) therefore did not fire in
    // either disconnect test: this detected the dead peer before the pending
    // pool could empty. A-14 is the backstop for the failure neither A-12 nor
    // this can see at all -- a worker process that is wedged but whose kernel
    // still answers these probes. As of 09:36 that path is UNTESTED; suspending
    // (not killing) the worker process is what exercises it.
    //
    // NOTE ON NAMES. On macOS the idle-time option is TCP_KEEPALIVE. On Linux
    // the same thing is TCP_KEEPIDLE and TCP_KEEPALIVE does not exist. Both
    // live at IPPROTO_TCP. The #if keeps this file portable if the worker side
    // is ever built from it.
    //
    // 5 s idle + 3 probes 2 s apart => a silent-but-idle peer is detected in
    // about 11 s, versus the macOS default of 2 hours.
    {
        int on = 1;
        if (setsockopt(nativeSocketHandle, SOL_SOCKET, SO_KEEPALIVE,
                       &on, sizeof(on)) < 0) {
            NSLog(@"[Net] SO_KEEPALIVE failed: %s", strerror(errno));
        }
        int idle = 5, intvl = 2, cnt = 3;
#if defined(TCP_KEEPALIVE)
        setsockopt(nativeSocketHandle, IPPROTO_TCP, TCP_KEEPALIVE,
                   &idle, sizeof(idle));
#elif defined(TCP_KEEPIDLE)
        setsockopt(nativeSocketHandle, IPPROTO_TCP, TCP_KEEPIDLE,
                   &idle, sizeof(idle));
#endif
#if defined(TCP_KEEPINTVL)
        setsockopt(nativeSocketHandle, IPPROTO_TCP, TCP_KEEPINTVL,
                   &intvl, sizeof(intvl));
#endif
#if defined(TCP_KEEPCNT)
        setsockopt(nativeSocketHandle, IPPROTO_TCP, TCP_KEEPCNT,
                   &cnt, sizeof(cnt));
#endif
        // Nagle off: tile dispatch messages are small and latency-sensitive.
        // Harmless if it fails; noted rather than enforced.
        int nodelay = 1;
        setsockopt(nativeSocketHandle, IPPROTO_TCP, TCP_NODELAY,
                   &nodelay, sizeof(nodelay));
    }

    CFReadStreamRef readStream = NULL;
    CFWriteStreamRef writeStream = NULL;
    CFStreamCreatePairWithSocket(kCFAllocatorDefault, nativeSocketHandle, &readStream, &writeStream);

    if (!readStream || !writeStream) {
        close(nativeSocketHandle);
        return;
    }

    // initWithNativeSocket:
    WorkerConnection *worker = [[WorkerConnection alloc] initWithNativeSocket:nativeSocketHandle];
    worker.inputStream = (__bridge_transfer NSInputStream *)readStream;
    worker.outputStream = (__bridge_transfer NSOutputStream *)writeStream;

    // delegate run loop
    [worker.inputStream setDelegate:self];
    [worker.outputStream setDelegate:self];
    [worker.inputStream scheduleInRunLoop:[NSRunLoop currentRunLoop] forMode:NSDefaultRunLoopMode];
    [worker.outputStream scheduleInRunLoop:[NSRunLoop currentRunLoop] forMode:NSDefaultRunLoopMode];
    [worker.inputStream open];
    [worker.outputStream open];

    

    [_workers addObject:worker];


    

    
    NSLog(NSLocalizedString(@"NET_WORKER_CONNECTED", nil), (unsigned long)self.workers.count);

    // delegate
    if ([self.delegate respondsToSelector:@selector(networkServer:workerDidConnect:)]) {
        [self.delegate networkServer:self workerDidConnect:worker];
    }

    
   //-- [self.taskManager dispatchNextAvailableTaskToWorker:worker];
 //--   [self.taskManager assignTaskToWorker:worker];
}




- (void)stream:(NSStream *)stream handleEvent:(NSStreamEvent)eventCode {
    if (eventCode & NSStreamEventHasBytesAvailable) {
            NSInputStream *input = (NSInputStream *)stream;
            uint8_t buffer[65536];
            NSInteger len = [input read:buffer maxLength:sizeof(buffer)];

            // A-12 (2026-12-02) read: returns 0 for EOF and a negative value for
            // a read error. Both mean the peer is gone, and neither used to be
            // handled -- the method simply fell through and did nothing. A worker
            // that died while the server was reading from it therefore stayed in
            // _workers forever and its tile was never reclaimed.
            if (len <= 0) {
                WorkerConnection *dead = [self workerForStream:input];
                if (dead) {
                    [self disconnectWorker:dead];
                }
                return;
            }

            if (len > 0) {
                WorkerConnection *worker = [self workerForStream:input];
                if (worker) {
                    [worker.incomingBuffer appendBytes:buffer length:len];

                    // --- 116x116 ---
                    while (worker.incomingBuffer.length >= RAW_FLOAT_SIZE) {
                        NSData *rawPixelData = [worker.incomingBuffer subdataWithRange:NSMakeRange(0, RAW_FLOAT_SIZE)];
                        [worker.incomingBuffer replaceBytesInRange:NSMakeRange(0, RAW_FLOAT_SIZE) withBytes:NULL length:0];

                        #ifdef DEBUG
    NSLog(@"[DEBUG] Received OVERLAPPED Float packet (%lu bytes)", (unsigned long)rawPixelData.length);
    #endif

                        if ([self.delegate respondsToSelector:@selector(networkServer:didReceiveBinaryResult:fromWorker:)]) {
                            // 161,472 bytes ViewController
                            [self.delegate networkServer:self didReceiveBinaryResult:rawPixelData fromWorker:worker];
                        }

                        // Worker
                     //--   [self.taskManager assignTaskToWorker:worker];
                    }
                }
            }
        }

    // A-12 (2026-12-02) NSStreamEventErrorOccurred used to be ignored entirely.
    // Which of the two events a lost worker produces depends on how the
    // connection ended: a process that closes down sends FIN and the stream
    // reports EndEncountered, while one that is killed with data still in flight
    // sends RST and the stream reports ErrorOccurred. Only the first was caught,
    // so a worker that died the second way was never removed from _workers and
    // -workerDidDisconnect: never fired, which meant A-1 never got the chance to
    // return its tile to the pending pool.
    //
    // Observed 2026-12-02 in the two-worker disconnect test: the first kill sent
    // FIN and task 12 was reclaimed correctly; the second sent RST and the run
    // stopped at 47/48 with task 21 still assigned to a worker that no longer
    // existed. Both streams of a connection carry this delegate, and
    // -workerForStream: matches either, so this catches it on whichever fails.
    if (eventCode & (NSStreamEventEndEncountered | NSStreamEventErrorOccurred)) {
        WorkerConnection *worker = [self workerForStream:stream];
        if (worker) {
            [self disconnectWorker:worker];
        }
    }
}






- (WorkerConnection *)workerForStream:(NSStream *)stream {
    for (WorkerConnection *w in self.workers) {
        if (w.inputStream == stream || w.outputStream == stream) {
            return w;
        }
    }
    return nil;
}


// no more used
- (void)processIncomingDataForWorker:(WorkerConnection *)worker {
    // Jetson 40000 bytes binary JSON
    if (worker.incomingBuffer.length >= 40000) {
        NSData *pixelData = [worker.incomingBuffer subdataWithRange:NSMakeRange(0, 40000)];
        [worker.incomingBuffer replaceBytesInRange:NSMakeRange(0, 40000) withBytes:NULL length:0];

        // result message JsonMessage
        JsonMessage *fakeResult = [JsonMessage resultMessageWithTaskId:0
                                                                 jobId:self.taskManager.currentJobId
                                                                status:YES
                                                             pixelData:pixelData
                                                         computeTimeMs:100
                                                                 error:nil];

        if ([self.delegate respondsToSelector:@selector(networkServer:didReceiveResult:fromWorker:)]) {
            [self.delegate networkServer:self didReceiveResult:fakeResult fromWorker:worker];
        }

        
        //--    [self.taskManager dispatchNextAvailableTaskToWorker:worker];
        usleep(1000);  // 1ms
        [self.taskManager assignTaskToWorker:worker];
    }
}

#pragma mark - Message Sending



// NetworkServer.m
- (void)sendMessage:(JsonMessage *)message toWorker:(WorkerConnection *)worker {
    NSString *jsonString = [message toJsonString];
    NSData *jsonData = [jsonString dataUsingEncoding:NSUTF8StringEncoding];

    // 1. 🚀 (12 bytes)
    BinaryHeader header;
    header.magic = htonl(0x52544353); // "RTCS"

    // 2. 🚀
    // JsonMessageTypeCommand (2) -> msgType 1 (Command)
    // JsonMessageTypeTask (0) -> msgType 2 (Task)
    uint32_t protocolType = 2; // Task
    if (message.type == JsonMessageTypeCommand) {
        protocolType = 1; // HTTP
    }

    header.msgType = htonl(protocolType);
    header.payloadLen = htonl((uint32_t)jsonData.length);

    NSMutableData *packetData = [NSMutableData dataWithBytes:&header length:sizeof(BinaryHeader)];
    [packetData appendData:jsonData];

    // 3. sendRawData
    [self sendRawData:packetData toWorker:worker];

    NSLog(NSLocalizedString(@"NET_PACKET_SENT", nil),
          protocolType, (unsigned long)jsonData.length);
}



- (void)broadcastMessage:(JsonMessage *)message {
    NSLog(NSLocalizedString(@"NET_BROADCAST", nil), (unsigned long)self.workers.count);
    for (WorkerConnection *worker in self.workers) {
        [self sendMessage:message toWorker:worker];
    }
}

- (void)disconnectWorker:(WorkerConnection *)worker {

    // A-12 (2026-12-02) Idempotent. One lost connection can now report itself
    // through more than one path: the failed read above, an ErrorOccurred on the
    // input stream, and an ErrorOccurred on the output stream. Without this
    // guard the delegate fires once per path, the streams are closed repeatedly,
    // and the "remaining workers" count is logged more than once per departure.
    if (![_workers containsObject:worker]) {
        return;
    }

    [_workers removeObject:worker];

    [worker.inputStream close];
    [worker.outputStream close];
    [worker.inputStream removeFromRunLoop:[NSRunLoop currentRunLoop] forMode:NSDefaultRunLoopMode];
    [worker.outputStream removeFromRunLoop:[NSRunLoop currentRunLoop] forMode:NSDefaultRunLoopMode];
    NSLog(NSLocalizedString(@"NET_WORKER_DISCONNECTED", nil), (int)self.workers.count);

    if ([self.delegate respondsToSelector:@selector(networkServer:workerDidDisconnect:)]) {
        [self.delegate networkServer:self workerDidDisconnect:worker];
    }
}

- (void)stop {
    // 1. HTTP Server
    if (self.httpServerTask) {
        if ([self.httpServerTask isRunning]) {
            [self.httpServerTask terminate];
            NSLog(NSLocalizedString(@"HTTP_SERVER_STOPPED", nil));
        }
        self.httpServerTask = nil;
    }

    if (_listeningSocket) {
        close(CFSocketGetNative(_listeningSocket)); // ✅ port TIME_WAIT
        CFSocketInvalidate(_listeningSocket);
        CFRelease(_listeningSocket);
        _listeningSocket = NULL;
    }
    // A-12 (2026-12-02) Iterate a copy. -disconnectWorker: removes from _workers,
    // and mutating a collection during fast enumeration raises
    // NSGenericException -- this would have thrown on quit with any worker still
    // connected.
    for (WorkerConnection *w in [self.workers copy]) {
        [self disconnectWorker:w];
    }

    [_workers removeAllObjects];
    _isRunning = NO;
}

- (void)dealloc {
    [self stop];
}





// Data Socket
// NetworkServer.m sendRawData
- (void)sendRawData:(NSData *)data toWorker:(WorkerConnection *)worker {
    if (!data || data.length == 0) return;
    const uint8_t *bytes = data.bytes;
    NSUInteger remaining = data.length;
    NSOutputStream *os = worker.outputStream;

    NSUInteger chunkSize = 65536; // 64KB

    while (remaining > 0) {
        if (![os hasSpaceAvailable]) {
            [NSThread sleepForTimeInterval:0.005]; 
            continue;
        }

        NSUInteger toWrite = MIN(remaining, chunkSize);
        NSInteger written = [os write:bytes maxLength:toWrite];

        if (written > 0) {
            bytes += written;
            remaining -= written;
        } else if (written < 0) {
            NSError *error = [os streamError];
            if (error.code == 55) { // ENOBUFS
                [NSThread sleepForTimeInterval:0.02];
                continue;
            }
            NSLog(NSLocalizedString(@"NET_SOCKET_WRITE_ERROR", nil), error.localizedDescription);
            break;
        } else {
            // A-5 (2026-12-01) written == 0 used to fall through both branches,
            // so the loop spun again immediately with nothing yielded: a 100% CPU
            // busy-wait. It is reachable because -hasSpaceAvailable returns YES
            // both when space is known to exist AND when the only way to find out
            // is to attempt the write, so a YES does not promise written > 0.
            // Same back-off as the ENOBUFS path above.
            [NSThread sleepForTimeInterval:0.005];
        }
    }
}


@end

