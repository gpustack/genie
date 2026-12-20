#ifndef GENIE_VIDEO_AVFOUNDATION_SHIM_H
#define GENIE_VIDEO_AVFOUNDATION_SHIM_H

#include <stddef.h>
#include <stdint.h>

enum {
    GENIE_VIDEO_OK = 0,
    GENIE_VIDEO_ERR_INVALID_ARG = 1,
    GENIE_VIDEO_ERR_MALFORMED_CONTAINER = 2,
    GENIE_VIDEO_ERR_NO_VIDEO_TRACK = 3,
    GENIE_VIDEO_ERR_ZERO_DURATION = 4,
    GENIE_VIDEO_ERR_DECODE_FAILED = 5,
    GENIE_VIDEO_ERR_CALLBACK_ABORT = 6,
    GENIE_VIDEO_ERR_NO_FRAMES = 7,
    GENIE_VIDEO_ERR_EXCEPTION = 8,
};

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t rotation_degrees;
    uint32_t _reserved;
    double duration_secs;
    double nominal_fps;
} GenieVideoProbe;

typedef struct {
    double target_fps;
    uint32_t max_frames;
    uint32_t _reserved;
} GenieVideoDecodeParams;

/*
 * Callback invoked for each sampled frame (32BGRA pixel buffer locked read-only
 * for the duration of the call). Returning 0 continues decoding; any non-zero
 * value aborts decoding immediately with GENIE_VIDEO_ERR_CALLBACK_ABORT.
 */
typedef int32_t (*GenieVideoFrameCallback)(
    void *user_ctx,
    double timestamp_secs,
    uint32_t width,
    uint32_t height,
    uint32_t bytes_per_row,
    const uint8_t *bgra_ptr,
    size_t bgra_len
);

int32_t genie_video_probe_file(
    const char *path,
    GenieVideoProbe *out_probe,
    char *err_buf,
    size_t err_buf_len
);

int32_t genie_video_decode_file(
    const char *path,
    const GenieVideoDecodeParams *params,
    GenieVideoFrameCallback on_frame,
    void *user_ctx,
    char *err_buf,
    size_t err_buf_len
);

/* Test-only helper implemented in avfoundation_test_writer.m (unreferenced in
 * non-test builds so the static archive member is dead-stripped). */
int32_t genie_video_test_write_clip(
    const char *path,
    uint32_t is_quicktime_mov,
    uint32_t width,
    uint32_t height,
    uint32_t frame_count,
    double fps,
    char *err_buf,
    size_t err_buf_len
);

#endif
