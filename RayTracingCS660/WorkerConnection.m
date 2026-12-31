// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

//
//  WorkerConnection.m
//  RayTracingCS660
//
//  Created by ngxial on 2025/11/25.
//

#import <Foundation/Foundation.h>
#import "WorkerConnection.h"

@implementation WorkerConnection

- (instancetype)initWithNativeSocket:(CFSocketNativeHandle)socket {
    self = [super init];
    if (self) {
        _nativeSocket = socket;
        _incomingBuffer = [NSMutableData data];
    }
    return self;
}

@end
