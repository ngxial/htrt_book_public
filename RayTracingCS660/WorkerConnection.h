// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

//
//  WorkerConnection.h
//  RayTracingCS660
//
//  Created by ngxial on 2025/11/25.
//

#ifndef WorkerConnection_h
#define WorkerConnection_h
#import <Foundation/Foundation.h>

@interface WorkerConnection : NSObject

@property (nonatomic, assign) CFSocketNativeHandle nativeSocket;
@property (nonatomic, strong) NSInputStream *inputStream;
@property (nonatomic, strong) NSOutputStream *outputStream;
@property (nonatomic, strong) NSMutableData *incomingBuffer;

- (instancetype)initWithNativeSocket:(CFSocketNativeHandle)socket;

@end

#endif /* WorkerConnection_h */
