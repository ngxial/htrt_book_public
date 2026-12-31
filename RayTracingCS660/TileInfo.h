// Copyright (c) 2026 Ray Chang. Licensed under the MIT License.
// Companion code for "Heterogeneous Distributed Ray Tracing"
// https://github.com/ngxial/htrt_book_public

//
//  TileInfo.h
//  RayTracingCS660
//
//  Created by ngxial on 2025/11/24.
//

#ifndef TileInfo_h
#define TileInfo_h
// TileInfo.h
#import <Foundation/Foundation.h>

@interface TileInfo : NSObject
@property (nonatomic, assign) NSInteger x;
@property (nonatomic, assign) NSInteger y;
@property (nonatomic, assign) NSInteger width;
@property (nonatomic, assign) NSInteger height;
@end

#endif /* TileInfo_h */
