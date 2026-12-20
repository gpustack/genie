#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "avfoundation_shim.h"

static void write_err(char *buf, size_t len, NSString *msg) {
    if (buf == NULL || len == 0) {
        return;
    }
    const char *utf8 = (msg != nil) ? [msg UTF8String] : "unknown AVFoundation error";
    if (utf8 == NULL) {
        utf8 = "unknown AVFoundation error";
    }
    snprintf(buf, len, "%s", utf8);
}

static uint32_t transform_rotation_degrees(CGAffineTransform t) {
    /* Quantize orthogonal rotation angle from track preferredTransform. */
    double radians = atan2((double)t.b, (double)t.a);
    double degrees = radians * (180.0 / M_PI);
    long rounded = lround(degrees / 90.0) * 90;
    long normalized = ((rounded % 360) + 360) % 360;
    return (uint32_t)normalized;
}

static int32_t load_first_video_track(
    AVURLAsset *asset,
    AVAssetTrack **out_track,
    char *err_buf,
    size_t err_buf_len
) {
    __block NSArray<AVAssetTrack *> *tracks = nil;
    __block NSError *load_err = nil;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);

    [asset loadTracksWithMediaType:AVMediaTypeVideo
                 completionHandler:^(NSArray<AVAssetTrack *> *loaded, NSError *err) {
                     tracks = loaded;
                     load_err = err;
                     dispatch_semaphore_signal(sem);
                 }];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

    if (load_err != nil) {
        write_err(err_buf, err_buf_len, [load_err localizedDescription]);
        return GENIE_VIDEO_ERR_MALFORMED_CONTAINER;
    }
    if (tracks == nil || tracks.count == 0) {
        write_err(err_buf, err_buf_len, @"container has no video track");
        return GENIE_VIDEO_ERR_NO_VIDEO_TRACK;
    }

    *out_track = tracks[0];
    return GENIE_VIDEO_OK;
}

int32_t genie_video_probe_file(
    const char *path,
    GenieVideoProbe *out_probe,
    char *err_buf,
    size_t err_buf_len
) {
    if (path == NULL || out_probe == NULL) {
        write_err(err_buf, err_buf_len, @"null argument to genie_video_probe_file");
        return GENIE_VIDEO_ERR_INVALID_ARG;
    }
    memset(out_probe, 0, sizeof(*out_probe));

    @autoreleasepool {
        @try {
            NSString *ns_path = [NSString stringWithUTF8String:path];
            if (ns_path == nil) {
                write_err(err_buf, err_buf_len, @"invalid UTF-8 file path");
                return GENIE_VIDEO_ERR_INVALID_ARG;
            }
            NSURL *url = [NSURL fileURLWithPath:ns_path];
            AVURLAsset *asset = [[AVURLAsset alloc]
                initWithURL:url
                    options:@{AVURLAssetPreferPreciseDurationAndTimingKey: @YES}];
            if (asset == nil) {
                write_err(err_buf, err_buf_len, @"failed to create AVURLAsset");
                return GENIE_VIDEO_ERR_MALFORMED_CONTAINER;
            }

            AVAssetTrack *track = nil;
            int32_t rc = load_first_video_track(asset, &track, err_buf, err_buf_len);
            if (rc != GENIE_VIDEO_OK) {
                return rc;
            }

            CMTime asset_duration = asset.duration;
            if (!CMTIME_IS_NUMERIC(asset_duration)) {
                write_err(err_buf, err_buf_len, @"video duration is invalid or indefinite");
                return GENIE_VIDEO_ERR_ZERO_DURATION;
            }
            double duration_secs = CMTimeGetSeconds(asset_duration);
            if (!isfinite(duration_secs) || duration_secs <= 0.0) {
                write_err(err_buf, err_buf_len, @"video duration must be positive");
                return GENIE_VIDEO_ERR_ZERO_DURATION;
            }

            CGSize natural = track.naturalSize;
            CGAffineTransform transform = track.preferredTransform;
            uint32_t rotation = transform_rotation_degrees(transform);
            CGSize oriented = CGSizeApplyAffineTransform(natural, transform);
            double oriented_w = fabs((double)oriented.width);
            double oriented_h = fabs((double)oriented.height);
            if (!isfinite(oriented_w) || !isfinite(oriented_h) || oriented_w < 1.0 || oriented_h < 1.0) {
                write_err(err_buf, err_buf_len, @"video track reports zero or invalid dimensions");
                return GENIE_VIDEO_ERR_MALFORMED_CONTAINER;
            }
            if (oriented_w > (double)UINT32_MAX || oriented_h > (double)UINT32_MAX) {
                write_err(err_buf, err_buf_len, @"video track dimensions exceed u32 range");
                return GENIE_VIDEO_ERR_MALFORMED_CONTAINER;
            }

            double nominal_fps = (double)track.nominalFrameRate;
            if (!isfinite(nominal_fps) || nominal_fps < 0.0) {
                nominal_fps = 0.0;
            }

            out_probe->width = (uint32_t)llround(oriented_w);
            out_probe->height = (uint32_t)llround(oriented_h);
            out_probe->rotation_degrees = rotation;
            out_probe->duration_secs = duration_secs;
            out_probe->nominal_fps = nominal_fps;
            return GENIE_VIDEO_OK;
        } @catch (NSException *ex) {
            write_err(err_buf, err_buf_len, [NSString stringWithFormat:@"AVFoundation exception: %@", ex.reason]);
            return GENIE_VIDEO_ERR_EXCEPTION;
        }
    }
}

int32_t genie_video_decode_file(
    const char *path,
    const GenieVideoDecodeParams *params,
    GenieVideoFrameCallback on_frame,
    void *user_ctx,
    char *err_buf,
    size_t err_buf_len
) {
    if (path == NULL || params == NULL || on_frame == NULL) {
        write_err(err_buf, err_buf_len, @"null argument to genie_video_decode_file");
        return GENIE_VIDEO_ERR_INVALID_ARG;
    }
    if (!isfinite(params->target_fps) || params->target_fps <= 0.0 || params->max_frames == 0) {
        write_err(err_buf, err_buf_len, @"invalid target_fps or max_frames");
        return GENIE_VIDEO_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        @try {
            NSString *ns_path = [NSString stringWithUTF8String:path];
            if (ns_path == nil) {
                write_err(err_buf, err_buf_len, @"invalid UTF-8 file path");
                return GENIE_VIDEO_ERR_INVALID_ARG;
            }
            NSURL *url = [NSURL fileURLWithPath:ns_path];
            AVURLAsset *asset = [[AVURLAsset alloc]
                initWithURL:url
                    options:@{AVURLAssetPreferPreciseDurationAndTimingKey: @YES}];
            if (asset == nil) {
                write_err(err_buf, err_buf_len, @"failed to create AVURLAsset");
                return GENIE_VIDEO_ERR_MALFORMED_CONTAINER;
            }

            AVAssetTrack *track = nil;
            int32_t rc = load_first_video_track(asset, &track, err_buf, err_buf_len);
            if (rc != GENIE_VIDEO_OK) {
                return rc;
            }

            NSError *reader_err = nil;
            AVAssetReader *reader = [[AVAssetReader alloc] initWithAsset:asset error:&reader_err];
            if (reader == nil || reader_err != nil) {
                write_err(
                    err_buf,
                    err_buf_len,
                    reader_err != nil ? [reader_err localizedDescription] : @"failed to create AVAssetReader"
                );
                return GENIE_VIDEO_ERR_MALFORMED_CONTAINER;
            }

            NSDictionary *output_settings = @{
                (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            };
            AVAssetReaderTrackOutput *output =
                [[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:output_settings];
            output.alwaysCopiesSampleData = NO;

            if (![reader canAddOutput:output]) {
                write_err(err_buf, err_buf_len, @"AVAssetReader rejected track output");
                return GENIE_VIDEO_ERR_DECODE_FAILED;
            }
            [reader addOutput:output];

            if (![reader startReading]) {
                write_err(
                    err_buf,
                    err_buf_len,
                    reader.error != nil ? [reader.error localizedDescription] : @"AVAssetReader failed to start"
                );
                return GENIE_VIDEO_ERR_DECODE_FAILED;
            }

            const double frame_step = 1.0 / params->target_fps;
            const double pts_epsilon = 1e-6;
            BOOL has_first = NO;
            double next_target_pts = 0.0;
            uint32_t emitted_frames = 0;

            while (reader.status == AVAssetReaderStatusReading) {
                @autoreleasepool {
                    CMSampleBufferRef sample = [output copyNextSampleBuffer];
                    if (sample == NULL) {
                        break;
                    }

                    CMTime cm_pts = CMSampleBufferGetPresentationTimeStamp(sample);
                    double pts = CMTIME_IS_NUMERIC(cm_pts) ? CMTimeGetSeconds(cm_pts) : 0.0;
                    if (!isfinite(pts)) {
                        pts = 0.0;
                    }

                    /* Sampling-at-decode: drop frames before the next target
                     * timestamp without locking or copying pixel buffers. */
                    if (has_first && pts + pts_epsilon < next_target_pts) {
                        CFRelease(sample);
                        continue;
                    }

                    CVImageBufferRef image_buf = CMSampleBufferGetImageBuffer(sample);
                    if (image_buf == NULL) {
                        CFRelease(sample);
                        continue;
                    }

                    CVReturn lock_rc = CVPixelBufferLockBaseAddress(image_buf, kCVPixelBufferLock_ReadOnly);
                    if (lock_rc != kCVReturnSuccess) {
                        CFRelease(sample);
                        [reader cancelReading];
                        write_err(err_buf, err_buf_len, @"failed to lock decoded CVPixelBuffer");
                        return GENIE_VIDEO_ERR_DECODE_FAILED;
                    }

                    size_t width = CVPixelBufferGetWidth(image_buf);
                    size_t height = CVPixelBufferGetHeight(image_buf);
                    size_t bytes_per_row = CVPixelBufferGetBytesPerRow(image_buf);
                    const uint8_t *base = (const uint8_t *)CVPixelBufferGetBaseAddress(image_buf);

                    if (base == NULL || width == 0 || height == 0 || width > UINT32_MAX ||
                        height > UINT32_MAX || bytes_per_row > UINT32_MAX ||
                        bytes_per_row < width * 4 || height > SIZE_MAX / bytes_per_row) {
                        CVPixelBufferUnlockBaseAddress(image_buf, kCVPixelBufferLock_ReadOnly);
                        CFRelease(sample);
                        [reader cancelReading];
                        write_err(err_buf, err_buf_len, @"invalid CVPixelBuffer layout");
                        return GENIE_VIDEO_ERR_DECODE_FAILED;
                    }

                    size_t buf_len = height * bytes_per_row;
                    int32_t cb_rc = on_frame(
                        user_ctx,
                        pts,
                        (uint32_t)width,
                        (uint32_t)height,
                        (uint32_t)bytes_per_row,
                        base,
                        buf_len
                    );

                    CVPixelBufferUnlockBaseAddress(image_buf, kCVPixelBufferLock_ReadOnly);
                    CFRelease(sample);

                    if (cb_rc != 0) {
                        [reader cancelReading];
                        return GENIE_VIDEO_ERR_CALLBACK_ABORT;
                    }

                    emitted_frames += 1;
                    if (!has_first) {
                        has_first = YES;
                        next_target_pts = pts + frame_step;
                    } else {
                        while (next_target_pts <= pts + pts_epsilon) {
                            next_target_pts += frame_step;
                        }
                    }
                }
            }

            if (reader.status == AVAssetReaderStatusFailed) {
                write_err(
                    err_buf,
                    err_buf_len,
                    reader.error != nil ? [reader.error localizedDescription] : @"AVAssetReader failed mid-stream"
                );
                return GENIE_VIDEO_ERR_DECODE_FAILED;
            }
            if (emitted_frames == 0) {
                write_err(err_buf, err_buf_len, @"video stream yielded zero decodable frames");
                return GENIE_VIDEO_ERR_NO_FRAMES;
            }
            return GENIE_VIDEO_OK;
        } @catch (NSException *ex) {
            write_err(err_buf, err_buf_len, [NSString stringWithFormat:@"AVFoundation exception: %@", ex.reason]);
            return GENIE_VIDEO_ERR_EXCEPTION;
        }
    }
}
