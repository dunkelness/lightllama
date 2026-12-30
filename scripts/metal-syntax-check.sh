#!/bin/sh
# Syntax-check the Metal ObjC host shim on Linux (no macOS SDK here).
#
# Compiles the separate Objective-C translation unit against mock
# Metal/Foundation headers that
# declare exactly the API surface the shim uses. This catches ObjC
# syntax/type slips in the shim before the first M1 build; it does
# NOT prove compilation against the real macOS SDK, MSL compilation,
# or GPU execution. Those gates are docs/metal-m1.md.
#
# Usage: sh scripts/metal-syntax-check.sh
set -eu
cd "$(dirname "$0")/.."
command -v clang >/dev/null 2>&1 || { echo "clang not found; skipping syntax check" >&2; exit 1; }
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/Foundation" "$TMP/Metal"

cat > "$TMP/Foundation/Foundation.h" <<'EOF'
#pragma once
#include <stddef.h>
#include <stdio.h>
#ifndef nil
#define nil ((id)0)
#endif
typedef unsigned long NSUInteger;
typedef long NSInteger;
typedef struct {
    unsigned long state;
    id *itemsPtr;
    unsigned long *mutationsPtr;
    unsigned long extra[5];
} NSFastEnumerationState;
@protocol NSFastEnumeration
- (NSUInteger)countByEnumeratingWithState:(NSFastEnumerationState *)state
                                  objects:(id *)buffer
                                    count:(NSUInteger)len;
@end
@protocol NSObject
- (id)retain;
- (void)release;
@end
@interface NSObject <NSObject>
+ (id)alloc;
- (id)init;
@end
@class NSArray;
@interface NSString : NSObject
+ (NSString *)stringWithUTF8String:(const char *)s;
+ (NSString *)stringWithFormat:(NSString *)fmt, ...;
- (const char *)UTF8String;
- (NSArray *)componentsSeparatedByString:(NSString *)sep;
@end
@interface NSArray : NSObject <NSFastEnumeration>
@end
@interface NSError : NSObject
- (NSString *)localizedDescription;
@end
@interface NSNumber : NSObject
+ (NSNumber *)numberWithUnsignedLongLong:(unsigned long long)v;
@end
@interface NSMutableDictionary : NSObject
- (void)setObject:(id)obj forKey:(id)key;
- (id)objectForKey:(id)key;
- (void)removeObjectForKey:(id)key;
@end
EOF

cat > "$TMP/Metal/Metal.h" <<'EOF'
#pragma once
#import <Foundation/Foundation.h>
typedef struct { NSUInteger width, height, depth; } MTLSize;
static inline MTLSize MTLSizeMake(NSUInteger w, NSUInteger h, NSUInteger d) {
    MTLSize s; s.width = w; s.height = h; s.depth = d; return s;
}
typedef NSUInteger MTLResourceOptions;
typedef NSUInteger MTLDispatchType;
typedef NSUInteger MTLBarrierScope;
enum { MTLDispatchTypeConcurrent = 1, MTLBarrierScopeBuffers = 1 };
enum { MTLResourceStorageModeShared = 0 };
@protocol MTLBuffer <NSObject>
- (void *)contents;
@end
@protocol MTLFunction <NSObject>
@end
@protocol MTLLibrary <NSObject>
- (id<MTLFunction>)newFunctionWithName:(NSString *)name;
@end
@protocol MTLComputePipelineState <NSObject>
- (NSUInteger)maxTotalThreadsPerThreadgroup;
- (NSUInteger)threadExecutionWidth;
@end
@protocol MTLComputeCommandEncoder <NSObject>
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipe;
- (void)setBuffer:(id<MTLBuffer>)buf offset:(NSUInteger)off atIndex:(NSUInteger)i;
- (void)setBytes:(const void *)bytes length:(NSUInteger)len atIndex:(NSUInteger)i;
- (void)dispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)tg;
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope;
- (void)endEncoding;
@end
@protocol MTLCommandBuffer <NSObject>
- (id<MTLComputeCommandEncoder>)computeCommandEncoder;
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)type;
- (void)commit;
- (void)waitUntilCompleted;
- (double)GPUStartTime;
- (double)GPUEndTime;
- (NSError *)error;
@end
@protocol MTLCommandQueue <NSObject>
- (id<MTLCommandBuffer>)commandBuffer;
@end
@protocol MTLDevice <NSObject>
- (NSString *)name;
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)src options:(id)opts error:(NSError **)err;
- (id<MTLCommandQueue>)newCommandQueue;
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)fn error:(NSError **)err;
- (id<MTLBuffer>)newBufferWithBytes:(const void *)bytes length:(NSUInteger)len options:(MTLResourceOptions)opts;
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)bytes length:(NSUInteger)len options:(MTLResourceOptions)opts deallocator:(id)deallocator;
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)len options:(MTLResourceOptions)opts;
@end
id<MTLDevice> MTLCreateSystemDefaultDevice(void);
EOF

# Cgo's declarations must compile as C. The Objective-C implementation
# is compiled separately; both checks share the actual project header.
clang -x c -fsyntax-only -Wall -include internal/gpu/metal_host.h /dev/null
clang -x objective-c -fsyntax-only -Wall -Wno-objc-root-class -Wno-unused-function \
    -I"$TMP" -Iinternal/gpu internal/gpu/metal_host_darwin.m
echo "metal-syntax-check: OK (mock headers only; not SDK compilation, not execution)"
