//! Lightweight ISO-BMFF / QuickTime container sniffer.
//!
//! Runs before any temporary file is written or AVFoundation is invoked so
//! empty payloads and non-MP4/QuickTime formats fail fast with structured
//! `UnsupportedFormat` / `MalformedContainer` errors, and valid containers get
//! the matching `.mp4` or `.mov` file suffix that `AVURLAsset` expects.

use crate::limits::VideoDecodeError;

/// Recognized container wrapper formats supported by `AVAssetReader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoContainerFormat {
    /// ISO Base Media File Format (`.mp4`, `.m4v`, ISO/MPEG-4 brands).
    Mp4,
    /// Apple QuickTime Movie (`.mov`, `qt  ` brand or legacy QuickTime atoms).
    QuickTime,
}

impl VideoContainerFormat {
    /// File extension passed to `AVURLAsset` for UTI selection.
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::QuickTime => "mov",
        }
    }
}

/// Sniffs whether `bytes` starts with an MP4 or QuickTime top-level ISO-BMFF
/// atom (`ftyp`, `styp`, or legacy QuickTime `moov`/`mdat`/`wide`/`free`/`skip`/`pnot`).
///
/// Walks past up to 8 leading padding boxes (`free`/`skip`/`wide`) so muxers
/// that prepend padding before `ftyp`/`styp` still get exact brand inspection
/// (including HEIC/AVIF still-image rejection).
pub fn sniff_container_format(bytes: &[u8]) -> Result<VideoContainerFormat, VideoDecodeError> {
    if bytes.len() < 8 {
        return Err(VideoDecodeError::MalformedContainer {
            reason: "input is shorter than an 8-byte ISO-BMFF box header".to_owned(),
        });
    }

    const MAX_LEADING_PADDING_BOXES: usize = 8;
    let mut offset = 0usize;
    let mut saw_legacy_padding = false;

    for _ in 0..=MAX_LEADING_PADDING_BOXES {
        if bytes.len().saturating_sub(offset) < 8 {
            break;
        }
        let header = &bytes[offset..];
        let raw_size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let box_type = &header[4..8];

        let box_len: Option<usize> = match raw_size {
            0 => Some(bytes.len() - offset),
            1 => {
                if header.len() < 16 {
                    return Err(VideoDecodeError::MalformedContainer {
                        reason: "truncated 64-bit ISO-BMFF extended box header".to_owned(),
                    });
                }
                let ext = u64::from_be_bytes([
                    header[8], header[9], header[10], header[11], header[12], header[13],
                    header[14], header[15],
                ]);
                if ext < 16 {
                    return Err(VideoDecodeError::MalformedContainer {
                        reason: format!("invalid 64-bit ISO-BMFF box size {ext}"),
                    });
                }
                usize::try_from(ext).ok()
            }
            2..8 => {
                return Err(VideoDecodeError::MalformedContainer {
                    reason: format!("invalid top-level ISO-BMFF box size {raw_size}"),
                });
            }
            n => Some(n as usize),
        };

        if box_type == b"ftyp" || box_type == b"styp" {
            if header.len() < 12 {
                return Err(VideoDecodeError::MalformedContainer {
                    reason: "truncated ftyp/styp box header".to_owned(),
                });
            }
            let major_brand = &header[8..12];
            if major_brand == b"qt  " {
                return Ok(VideoContainerFormat::QuickTime);
            }
            // Reject known ISO-BMFF still-image brands (HEIC/AVIF) rather than
            // feeding them to AVAssetReader.
            if matches!(
                major_brand,
                b"heic" | b"heix" | b"hevc" | b"hevx" | b"mif1" | b"msf1" | b"avif" | b"avis"
            ) {
                return Err(VideoDecodeError::UnsupportedFormat {
                    reason: format!(
                        "ISO-BMFF brand '{}' is not an MP4 or QuickTime video container",
                        String::from_utf8_lossy(major_brand)
                    ),
                });
            }
            return Ok(VideoContainerFormat::Mp4);
        }

        if matches!(box_type, b"free" | b"skip" | b"wide") {
            if raw_size == 0 {
                return Err(VideoDecodeError::MalformedContainer {
                    reason: "leading ISO-BMFF padding box cannot extend to end of file".to_owned(),
                });
            }
            let Some(len) = box_len else {
                return Err(VideoDecodeError::MalformedContainer {
                    reason: "64-bit ISO-BMFF padding box size exceeds platform address space"
                        .to_owned(),
                });
            };
            let Some(next) = offset.checked_add(len) else {
                return Err(VideoDecodeError::MalformedContainer {
                    reason: "ISO-BMFF padding box offset overflow".to_owned(),
                });
            };
            if next > bytes.len() {
                return Err(VideoDecodeError::MalformedContainer {
                    reason: "truncated leading ISO-BMFF padding box".to_owned(),
                });
            }
            saw_legacy_padding = true;
            offset = next;
            if offset == bytes.len() {
                return Ok(VideoContainerFormat::QuickTime);
            }
            continue;
        }

        // Legacy QuickTime `.mov` files may begin directly with `moov`, `mdat`,
        // or `pnot` without an `ftyp` atom.
        if matches!(box_type, b"moov" | b"mdat" | b"pnot") {
            return Ok(VideoContainerFormat::QuickTime);
        }

        if saw_legacy_padding {
            return Ok(VideoContainerFormat::QuickTime);
        }

        return Err(VideoDecodeError::UnsupportedFormat {
            reason: "expected MP4 or QuickTime container header".to_owned(),
        });
    }

    if saw_legacy_padding {
        if offset < bytes.len() && offset + 8 > bytes.len() {
            return Err(VideoDecodeError::MalformedContainer {
                reason: "truncated trailing ISO-BMFF box header".to_owned(),
            });
        }
        return Ok(VideoContainerFormat::QuickTime);
    }

    Err(VideoDecodeError::UnsupportedFormat {
        reason: "expected MP4 or QuickTime container header".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffs_mp4_and_quicktime_brands() {
        let mut mp4 = vec![0, 0, 0, 20];
        mp4.extend_from_slice(b"ftypisom\0\0\0\0isom");
        assert_eq!(sniff_container_format(&mp4), Ok(VideoContainerFormat::Mp4));

        let mut mov = vec![0, 0, 0, 20];
        mov.extend_from_slice(b"ftypqt  \0\0\0\0qt  ");
        assert_eq!(
            sniff_container_format(&mov),
            Ok(VideoContainerFormat::QuickTime)
        );

        let mut legacy_mov = vec![0, 0, 0, 16];
        legacy_mov.extend_from_slice(b"wide\0\0\0\0\0\0\0\0");
        assert_eq!(
            sniff_container_format(&legacy_mov),
            Ok(VideoContainerFormat::QuickTime)
        );

        // Leading `free` padding box before `ftyp` still resolves MP4 and rejects HEIC.
        let mut padded_mp4 = vec![0, 0, 0, 8];
        padded_mp4.extend_from_slice(b"free");
        padded_mp4.extend_from_slice(&[0, 0, 0, 20]);
        padded_mp4.extend_from_slice(b"ftypisom\0\0\0\0isom");
        assert_eq!(
            sniff_container_format(&padded_mp4),
            Ok(VideoContainerFormat::Mp4)
        );

        let mut padded_heic = vec![0, 0, 0, 8];
        padded_heic.extend_from_slice(b"free");
        padded_heic.extend_from_slice(&[0, 0, 0, 16]);
        padded_heic.extend_from_slice(b"ftypheic\0\0\0\0");
        assert!(matches!(
            sniff_container_format(&padded_heic),
            Err(VideoDecodeError::UnsupportedFormat { .. })
        ));

        // Fragmented MP4 beginning with `styp` is accepted as MP4.
        let mut fmp4 = vec![0, 0, 0, 20];
        fmp4.extend_from_slice(b"stypmsdh\0\0\0\0msdh");
        assert_eq!(sniff_container_format(&fmp4), Ok(VideoContainerFormat::Mp4));
    }

    #[test]
    fn rejects_non_video_and_truncated_headers() {
        assert!(matches!(
            sniff_container_format(&[]),
            Err(VideoDecodeError::MalformedContainer { .. })
        ));
        assert!(matches!(
            sniff_container_format(b"not a video payload at all"),
            Err(VideoDecodeError::UnsupportedFormat { .. })
        ));
        let mut heic = vec![0, 0, 0, 16];
        heic.extend_from_slice(b"ftypheic\0\0\0\0");
        assert!(matches!(
            sniff_container_format(&heic),
            Err(VideoDecodeError::UnsupportedFormat { .. })
        ));

        // Truncated leading padding box (declares 64 bytes, only 12 present).
        let mut trunc_free = vec![0, 0, 0, 64];
        trunc_free.extend_from_slice(b"free\0\0\0\0");
        assert!(matches!(
            sniff_container_format(&trunc_free),
            Err(VideoDecodeError::MalformedContainer { .. })
        ));

        // Extend-to-EOF leading padding box (size == 0) must not bypass brand check.
        let mut eof_free = vec![0, 0, 0, 0];
        eof_free.extend_from_slice(b"freeftypheic");
        assert!(matches!(
            sniff_container_format(&eof_free),
            Err(VideoDecodeError::MalformedContainer { .. })
        ));

        // Overflowing 64-bit extended padding box must be rejected as malformed.
        let mut huge_free = vec![0, 0, 0, 1];
        huge_free.extend_from_slice(b"free");
        huge_free.extend_from_slice(&u64::MAX.to_be_bytes());
        assert!(matches!(
            sniff_container_format(&huge_free),
            Err(VideoDecodeError::MalformedContainer { .. })
        ));

        // Valid leading padding box followed by a truncated (< 8 byte) trailing header.
        let mut trunc_tail = vec![0, 0, 0, 8];
        trunc_tail.extend_from_slice(b"free");
        trunc_tail.extend_from_slice(&[0, 0, 0, 20]);
        assert!(matches!(
            sniff_container_format(&trunc_tail),
            Err(VideoDecodeError::MalformedContainer { .. })
        ));
    }
}
