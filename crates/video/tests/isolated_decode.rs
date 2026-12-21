//! End-to-end out-of-process isolation tests for `crates/video`.
//!
//! Built with `harness = false` so the test executable itself handles the
//! `__decode-video` subcommand when spawned by `video::decode_video_isolated`
//! (`std::env::current_exe() __decode-video`), exercising the exact IPC,
//! `AVAssetReader` decode, bomb pre-check, crash containment, and timeout-kill
//! paths that `genie __decode-video` will run in production.

use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

use video::{
    decode_video_isolated, decode_video_with_command, run_helper_stdio, VideoDecodeError,
    VideoDecodeLimits, DEFAULT_MAX_INPUT_BYTES, HELPER_SUBCOMMAND,
};

fn make_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let size = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(size as usize);
    out.extend_from_slice(&size.to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

fn make_full_box(kind: &[u8; 4], version: u8, flags: [u8; 3], body: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(4 + body.len());
    payload.push(version);
    payload.extend_from_slice(&flags);
    payload.extend_from_slice(body);
    make_box(kind, &payload)
}

/// Builds a valid QuickTime `.mov` carrying `frame_count` uncompressed 24-bit
/// RGB (`raw `) frames at `fps`, purely in safe Rust without external tools.
fn build_raw_rgb_quicktime_mov(
    width: u16,
    height: u16,
    frame_count: u32,
    fps: u32,
    duration_override: Option<u32>,
) -> Vec<u8> {
    let timescale: u32 = 600;
    let frame_dur: u32 = timescale / fps;
    let total_dur: u32 = duration_override.unwrap_or(frame_dur * frame_count);

    let frame_bytes = usize::from(width) * usize::from(height) * 3;
    let mut mdat_payload = Vec::with_capacity(frame_bytes * frame_count as usize);
    for f in 0..frame_count {
        let r = ((50 + f * 40) % 256) as u8;
        let g = ((100 + f * 25) % 256) as u8;
        let b = ((200 + f * 15) % 256) as u8;
        for _ in 0..(usize::from(width) * usize::from(height)) {
            mdat_payload.push(r);
            mdat_payload.push(g);
            mdat_payload.push(b);
        }
    }

    // ftyp: QuickTime `qt  ` brand
    let mut ftyp_body = Vec::new();
    ftyp_body.extend_from_slice(b"qt  ");
    ftyp_body.extend_from_slice(&0x2005_0300u32.to_be_bytes());
    ftyp_body.extend_from_slice(b"qt  ");
    let ftyp = make_box(b"ftyp", &ftyp_body);

    // mdat precedes moov so chunk offsets inside stco are exact on the first pass.
    let mdat_payload_offset = (ftyp.len() + 8) as u32;
    let mdat = make_box(b"mdat", &mdat_payload);

    // Identity 3x3 fixed-point matrix
    let identity_matrix: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];

    // mvhd (version 0)
    let mut mvhd_body = Vec::new();
    mvhd_body.extend_from_slice(&0u32.to_be_bytes()); // creation
    mvhd_body.extend_from_slice(&0u32.to_be_bytes()); // modification
    mvhd_body.extend_from_slice(&timescale.to_be_bytes());
    mvhd_body.extend_from_slice(&total_dur.to_be_bytes());
    mvhd_body.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
    mvhd_body.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
    mvhd_body.extend_from_slice(&[0u8; 10]); // reserved
    for v in identity_matrix {
        mvhd_body.extend_from_slice(&v.to_be_bytes());
    }
    mvhd_body.extend_from_slice(&[0u8; 24]); // pre_defined
    mvhd_body.extend_from_slice(&2u32.to_be_bytes()); // next_track_ID
    let mvhd = make_full_box(b"mvhd", 0, [0, 0, 0], &mvhd_body);

    // tkhd (version 0, flags = track enabled | in movie | in preview = 0x000007)
    let mut tkhd_body = Vec::new();
    tkhd_body.extend_from_slice(&0u32.to_be_bytes()); // creation
    tkhd_body.extend_from_slice(&0u32.to_be_bytes()); // modification
    tkhd_body.extend_from_slice(&1u32.to_be_bytes()); // track_ID
    tkhd_body.extend_from_slice(&0u32.to_be_bytes()); // reserved
    tkhd_body.extend_from_slice(&total_dur.to_be_bytes());
    tkhd_body.extend_from_slice(&[0u8; 8]); // reserved
    tkhd_body.extend_from_slice(&0i16.to_be_bytes()); // layer
    tkhd_body.extend_from_slice(&0i16.to_be_bytes()); // alternate_group
    tkhd_body.extend_from_slice(&0i16.to_be_bytes()); // volume (0 for video)
    tkhd_body.extend_from_slice(&0u16.to_be_bytes()); // reserved
    for v in identity_matrix {
        tkhd_body.extend_from_slice(&v.to_be_bytes());
    }
    tkhd_body.extend_from_slice(&((u32::from(width)) << 16).to_be_bytes());
    tkhd_body.extend_from_slice(&((u32::from(height)) << 16).to_be_bytes());
    let tkhd = make_full_box(b"tkhd", 0, [0, 0, 7], &tkhd_body);

    // mdhd (version 0)
    let mut mdhd_body = Vec::new();
    mdhd_body.extend_from_slice(&0u32.to_be_bytes()); // creation
    mdhd_body.extend_from_slice(&0u32.to_be_bytes()); // modification
    mdhd_body.extend_from_slice(&timescale.to_be_bytes());
    mdhd_body.extend_from_slice(&total_dur.to_be_bytes());
    mdhd_body.extend_from_slice(&0x55C4u16.to_be_bytes()); // language 'und'
    mdhd_body.extend_from_slice(&0u16.to_be_bytes()); // quality
    let mdhd = make_full_box(b"mdhd", 0, [0, 0, 0], &mdhd_body);

    // hdlr (QuickTime component type `mhlr` + subtype `vide`)
    let mut hdlr_body = Vec::new();
    hdlr_body.extend_from_slice(b"mhlr");
    hdlr_body.extend_from_slice(b"vide");
    hdlr_body.extend_from_slice(&[0u8; 12]);
    hdlr_body.extend_from_slice(b"\x05Video");
    let hdlr = make_full_box(b"hdlr", 0, [0, 0, 0], &hdlr_body);

    // vmhd
    let vmhd = make_full_box(b"vmhd", 0, [0, 0, 1], &[0u8; 8]);

    // dinf -> dref -> url (self-contained flag = 1)
    let url_box = make_full_box(b"url ", 0, [0, 0, 1], &[]);
    let mut dref_body = Vec::new();
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url_box);
    let dref = make_full_box(b"dref", 0, [0, 0, 0], &dref_body);
    let dinf = make_box(b"dinf", &dref);

    // stsd -> QuickTime `raw ` 24-bit RGB video sample entry (86 bytes total)
    let mut raw_entry_payload = Vec::new();
    raw_entry_payload.extend_from_slice(&[0u8; 6]); // reserved
    raw_entry_payload.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    raw_entry_payload.extend_from_slice(&0u16.to_be_bytes()); // version
    raw_entry_payload.extend_from_slice(&0u16.to_be_bytes()); // revision
    raw_entry_payload.extend_from_slice(b"appl"); // vendor
    raw_entry_payload.extend_from_slice(&0u32.to_be_bytes()); // temporal quality
    raw_entry_payload.extend_from_slice(&0x0000_0200u32.to_be_bytes()); // spatial quality
    raw_entry_payload.extend_from_slice(&width.to_be_bytes());
    raw_entry_payload.extend_from_slice(&height.to_be_bytes());
    raw_entry_payload.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi horiz
    raw_entry_payload.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi vert
    raw_entry_payload.extend_from_slice(&0u32.to_be_bytes()); // data size
    raw_entry_payload.extend_from_slice(&1u16.to_be_bytes()); // frame count
    let mut compressor = [0u8; 32];
    compressor[0] = 4;
    compressor[1..5].copy_from_slice(b"None");
    raw_entry_payload.extend_from_slice(&compressor);
    raw_entry_payload.extend_from_slice(&24u16.to_be_bytes()); // 24-bit RGB depth
    raw_entry_payload.extend_from_slice(&(-1i16).to_be_bytes()); // color_table_id (-1 = none)
    let raw_entry = make_box(b"raw ", &raw_entry_payload);

    let mut stsd_body = Vec::new();
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&raw_entry);
    let stsd = make_full_box(b"stsd", 0, [0, 0, 0], &stsd_body);

    // stts: `frame_count` samples each of `frame_dur` ticks
    let mut stts_body = Vec::new();
    stts_body.extend_from_slice(&1u32.to_be_bytes());
    stts_body.extend_from_slice(&frame_count.to_be_bytes());
    stts_body.extend_from_slice(&frame_dur.to_be_bytes());
    let stts = make_full_box(b"stts", 0, [0, 0, 0], &stts_body);

    // stsc: 1 chunk holding all `frame_count` samples
    let mut stsc_body = Vec::new();
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&frame_count.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    let stsc = make_full_box(b"stsc", 0, [0, 0, 0], &stsc_body);

    // stsz: constant sample size `frame_bytes`
    let mut stsz_body = Vec::new();
    stsz_body.extend_from_slice(&(frame_bytes as u32).to_be_bytes());
    stsz_body.extend_from_slice(&frame_count.to_be_bytes());
    let stsz = make_full_box(b"stsz", 0, [0, 0, 0], &stsz_body);

    // stco: 1 chunk starting right at `mdat_payload_offset`
    let mut stco_body = Vec::new();
    stco_body.extend_from_slice(&1u32.to_be_bytes());
    stco_body.extend_from_slice(&mdat_payload_offset.to_be_bytes());
    let stco = make_full_box(b"stco", 0, [0, 0, 0], &stco_body);

    let mut stbl_payload = Vec::new();
    stbl_payload.extend_from_slice(&stsd);
    stbl_payload.extend_from_slice(&stts);
    stbl_payload.extend_from_slice(&stsc);
    stbl_payload.extend_from_slice(&stsz);
    stbl_payload.extend_from_slice(&stco);
    let stbl = make_box(b"stbl", &stbl_payload);

    let mut minf_payload = Vec::new();
    minf_payload.extend_from_slice(&vmhd);
    minf_payload.extend_from_slice(&dinf);
    minf_payload.extend_from_slice(&stbl);
    let minf = make_box(b"minf", &minf_payload);

    let mut mdia_payload = Vec::new();
    mdia_payload.extend_from_slice(&mdhd);
    mdia_payload.extend_from_slice(&hdlr);
    mdia_payload.extend_from_slice(&minf);
    let mdia = make_box(b"mdia", &mdia_payload);

    let mut trak_payload = Vec::new();
    trak_payload.extend_from_slice(&tkhd);
    trak_payload.extend_from_slice(&mdia);
    let trak = make_box(b"trak", &trak_payload);

    let mut moov_payload = Vec::new();
    moov_payload.extend_from_slice(&mvhd);
    moov_payload.extend_from_slice(&trak);
    let moov = make_box(b"moov", &moov_payload);

    let mut out = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&mdat);
    out.extend_from_slice(&moov);
    out
}

fn test_isolated_valid_mov_roundtrip() {
    if !cfg!(target_os = "macos") {
        return;
    }
    // 2 seconds at 6 fps = 12 frames; sampled at 2.0 fps => 4 frames.
    let mov = build_raw_rgb_quicktime_mov(64, 48, 12, 6, None);
    let decoded =
        decode_video_isolated(&mov, &VideoDecodeLimits::default().with_timeout_ms(60_000))
            .expect("isolated decode of valid QuickTime MOV must succeed");
    assert_eq!((decoded.width, decoded.height), (64, 48));
    assert!(
        (4..=5).contains(&decoded.frames.len()),
        "expected 4..=5 sampled frames at 2.0 fps, got {}",
        decoded.frames.len()
    );
    assert_eq!(decoded.frames[0].rgb_bytes.len(), 64 * 48 * 3);
    // Frame 0 was filled with RGB (50, 100, 200).
    let px = &decoded.frames[0].rgb_bytes[0..3];
    assert!(
        px[0].abs_diff(50) <= 2 && px[1].abs_diff(100) <= 2 && px[2].abs_diff(200) <= 2,
        "expected RGB ~(50, 100, 200), got {px:?}"
    );
}

fn test_isolated_malformed_and_bomb_rejection() {
    if !cfg!(target_os = "macos") {
        return;
    }
    let mov = build_raw_rgb_quicktime_mov(64, 48, 4, 4, None);

    // Truncated moov rejected cleanly across IPC without crashing parent.
    let truncated = &mov[..mov.len() - 40];
    let err = decode_video_isolated(truncated, &VideoDecodeLimits::default())
        .expect_err("truncated moov must fail out-of-process");
    assert!(
        err.is_client_error(),
        "expected client error for truncated moov, got {err:?}"
    );

    // Zero-duration container rejected across IPC.
    let zero_dur = build_raw_rgb_quicktime_mov(64, 48, 2, 2, Some(0));
    let err = decode_video_isolated(&zero_dur, &VideoDecodeLimits::default())
        .expect_err("zero-duration clip must fail out-of-process");
    assert!(
        matches!(
            err,
            VideoDecodeError::ZeroDuration | VideoDecodeError::MalformedContainer { .. }
        ),
        "expected ZeroDuration/MalformedContainer, got {err:?}"
    );

    // Tiny-byte huge-duration decompression bomb refused before decode.
    let bomb = build_raw_rgb_quicktime_mov(64, 48, 1, 2, Some(u32::MAX / 2));
    let err = decode_video_isolated(&bomb, &VideoDecodeLimits::default())
        .expect_err("decompression bomb must be refused out-of-process");
    assert!(
        matches!(
            err,
            VideoDecodeError::DecompressionBomb { .. }
                | VideoDecodeError::FrameLimitExceeded { .. }
                | VideoDecodeError::DecodedBytesExceeded { .. }
        ),
        "expected bomb/frame/byte pre-check refusal, got {err:?}"
    );
}

fn test_isolated_64_mib_cap_and_crash_and_timeout() {
    // 1. 64 MiB cap refused in parent before spawning.
    let oversized = vec![0u8; DEFAULT_MAX_INPUT_BYTES + 1];
    let err = decode_video_isolated(&oversized, &VideoDecodeLimits::default())
        .expect_err("64 MiB + 1 must fail before spawn");
    assert!(err.is_payload_too_large());

    // 2. Crashing/failing helper returns HelperCrashed cleanly.
    let mov = build_raw_rgb_quicktime_mov(32, 32, 1, 2, None);
    let mut crash_cmd = Command::new("/usr/bin/false");
    let err = decode_video_with_command(&mut crash_cmd, &mov, &VideoDecodeLimits::default())
        .expect_err("failing helper must return HelperCrashed");
    assert!(
        matches!(err, VideoDecodeError::HelperCrashed { .. }),
        "expected HelperCrashed, got {err:?}"
    );

    // 3. Stalled helper killed cleanly at wall-clock timeout.
    let limits = VideoDecodeLimits::default().with_timeout_ms(120);
    let mut slow_cmd = Command::new("/bin/sleep");
    slow_cmd.arg("60");
    let start = Instant::now();
    let err = decode_video_with_command(&mut slow_cmd, &mov, &limits)
        .expect_err("stalled helper must time out");
    let elapsed = start.elapsed();
    assert_eq!(err, VideoDecodeError::TimedOut { timeout_ms: 120 });
    assert!(
        elapsed < Duration::from_secs(3),
        "timeout kill took too long: {elapsed:?}"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some(HELPER_SUBCOMMAND) {
        let code = run_helper_stdio();
        return ExitCode::from(u8::try_from(code).unwrap_or(1));
    }

    let tests: &[(&str, fn())] = &[
        (
            "isolated_valid_mov_roundtrip",
            test_isolated_valid_mov_roundtrip,
        ),
        (
            "isolated_malformed_and_bomb_rejection",
            test_isolated_malformed_and_bomb_rejection,
        ),
        (
            "isolated_64_mib_cap_and_crash_and_timeout",
            test_isolated_64_mib_cap_and_crash_and_timeout,
        ),
    ];

    let mut passed = 0usize;
    let mut ignored = 0usize;
    for (name, func) in tests {
        if !cfg!(target_os = "macos") && !name.starts_with("isolated_64") {
            ignored += 1;
            println!("test {name} ... IGNORED (non-macOS)");
            continue;
        }
        func();
        passed += 1;
        println!("test {name} ... ok");
    }
    println!("test result: ok. {passed} passed; 0 failed; {ignored} ignored");
    ExitCode::SUCCESS
}
