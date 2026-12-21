#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "avfoundation_shim.h"

static void write_test_err(char *buf, size_t len, NSString *msg) {
    if (buf == NULL || len == 0) {
        return;
    }
    const char *utf8 = (msg != nil) ? [msg UTF8String] : "unknown AVAssetWriter error";
    if (utf8 == NULL) {
        utf8 = "unknown AVAssetWriter error";
    }
    snprintf(buf, len, "%s", utf8);
}

int32_t genie_video_test_write_clip(
    const char *path,
    uint32_t is_quicktime_mov,
    uint32_t width,
    uint32_t height,
    uint32_t frame_count,
    double fps,
    char *err_buf,
    size_t err_buf_len
) {
    if (path == NULL || width == 0 || height == 0 || frame_count == 0 ||
        !isfinite(fps) || fps <= 0.0) {
        write_test_err(err_buf, err_buf_len, @"invalid arguments to genie_video_test_write_clip");
        return GENIE_VIDEO_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        @try {
            NSString *ns_path = [NSString stringWithUTF8String:path];
            if (ns_path == nil) {
                write_test_err(err_buf, err_buf_len, @"invalid UTF-8 path");
                return GENIE_VIDEO_ERR_INVALID_ARG;
            }
            NSURL *url = [NSURL fileURLWithPath:ns_path];
            [[NSFileManager defaultManager] removeItemAtURL:url error:nil];

            AVFileType file_type = is_quicktime_mov ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4;
            NSError *err = nil;
            AVAssetWriter *writer = [[AVAssetWriter alloc] initWithURL:url
                                                              fileType:file_type
                                                                 error:&err];
            if (writer == nil || err != nil) {
                write_test_err(err_buf, err_buf_len, err != nil ? [err localizedDescription] : @"failed to create AVAssetWriter");
                return GENIE_VIDEO_ERR_DECODE_FAILED;
            }

            NSDictionary *video_settings = @{
                AVVideoCodecKey: AVVideoCodecTypeH264,
                AVVideoWidthKey: @(width),
                AVVideoHeightKey: @(height),
            };
            AVAssetWriterInput *input =
                [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                   outputSettings:video_settings];
            input.expectsMediaDataInRealTime = NO;

            NSDictionary *pb_attrs = @{
                (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
                (id)kCVPixelBufferWidthKey: @(width),
                (id)kCVPixelBufferHeightKey: @(height),
            };
            AVAssetWriterInputPixelBufferAdaptor *adaptor =
                [AVAssetWriterInputPixelBufferAdaptor
                    assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                               sourcePixelBufferAttributes:pb_attrs];

            if (![writer canAddInput:input]) {
                write_test_err(err_buf, err_buf_len, @"AVAssetWriter rejected video input");
                return GENIE_VIDEO_ERR_DECODE_FAILED;
            }
            [writer addInput:input];

            if (![writer startWriting]) {
                write_test_err(err_buf, err_buf_len, [writer.error localizedDescription]);
                return GENIE_VIDEO_ERR_DECODE_FAILED;
            }

            const int32_t timescale = 600;
            const int64_t frame_ticks = (int64_t)llround((double)timescale / fps);
            [writer startSessionAtSourceTime:kCMTimeZero];

            for (uint32_t i = 0; i < frame_count; i++) {
                while (!input.readyForMoreMediaData) {
                    [NSThread sleepForTimeInterval:0.002];
                }
                CVPixelBufferRef pb = NULL;
                CVReturn pool_rc = CVPixelBufferPoolCreatePixelBuffer(
                    kCFAllocatorDefault,
                    adaptor.pixelBufferPool,
                    &pb
                );
                if (pool_rc != kCVReturnSuccess || pb == NULL) {
                    [writer cancelWriting];
                    write_test_err(err_buf, err_buf_len, @"failed to allocate CVPixelBuffer");
                    return GENIE_VIDEO_ERR_DECODE_FAILED;
                }

                CVPixelBufferLockBaseAddress(pb, 0);
                uint8_t *base = (uint8_t *)CVPixelBufferGetBaseAddress(pb);
                size_t stride = CVPixelBufferGetBytesPerRow(pb);
                uint8_t r = (uint8_t)((40 + i * 31) % 256);
                uint8_t g = (uint8_t)((90 + i * 17) % 256);
                uint8_t b = (uint8_t)((180 + i * 13) % 256);
                for (uint32_t y = 0; y < height; y++) {
                    uint8_t *row = base + (size_t)y * stride;
                    for (uint32_t x = 0; x < width; x++) {
                        row[x * 4 + 0] = b;
                        row[x * 4 + 1] = g;
                        row[x * 4 + 2] = r;
                        row[x * 4 + 3] = 255;
                    }
                }
                CVPixelBufferUnlockBaseAddress(pb, 0);

                CMTime pts = CMTimeMake((int64_t)i * frame_ticks, timescale);
                BOOL ok = [adaptor appendPixelBuffer:pb withPresentationTime:pts];
                CVPixelBufferRelease(pb);
                if (!ok) {
                    [writer cancelWriting];
                    write_test_err(err_buf, err_buf_len, [writer.error localizedDescription]);
                    return GENIE_VIDEO_ERR_DECODE_FAILED;
                }
            }

            [input markAsFinished];
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [writer finishWritingWithCompletionHandler:^{
                dispatch_semaphore_signal(sem);
            }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

            if (writer.status != AVAssetWriterStatusCompleted) {
                write_test_err(
                    err_buf,
                    err_buf_len,
                    writer.error != nil ? [writer.error localizedDescription] : @"AVAssetWriter did not complete"
                );
                return GENIE_VIDEO_ERR_DECODE_FAILED;
            }
            return GENIE_VIDEO_OK;
        } @catch (NSException *ex) {
            write_test_err(err_buf, err_buf_len, [NSString stringWithFormat:@"AVAssetWriter exception: %@", ex.reason]);
            return GENIE_VIDEO_ERR_EXCEPTION;
        }
    }
}
