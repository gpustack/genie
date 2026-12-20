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
/// atom (`ftyp`, or legacy QuickTime `moov`/`mdat`/`wide`/`free`/`skip`/`pnot`).
pub fn sniff_container_format(bytes: &[u8]) -> Result<VideoContainerFormat, VideoDecodeError> {
    if bytes.len() < 8 {
        return Err(VideoDecodeError::MalformedContainer {
            reason: "input is shorter than an 8-byte ISO-BMFF box header".to_owned(),
        });
    }

    let box_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let box_type = &bytes[4..8];

    // Top-level box size must be 0 (extends to EOF), 1 (64-bit extended size,
    // requires >= 16 bytes), or >= 8.
    if (2..8).contains(&box_size) || (box_size == 1 && bytes.len() < 16) {
        return Err(VideoDecodeError::MalformedContainer {
            reason: format!("invalid top-level ISO-BMFF box size {box_size}"),
        });
    }

    if box_type == b"ftyp" {
        if bytes.len() < 12 {
            return Err(VideoDecodeError::MalformedContainer {
                reason: "truncated ftyp box header".to_owned(),
            });
        }
        let major_brand = &bytes[8..12];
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

    // Legacy QuickTime `.mov` files may begin directly with `moov`, `mdat`,
    // `wide`, `free`, `skip`, or `pnot` without an `ftyp` atom.
    if matches!(
        box_type,
        b"moov" | b"mdat" | b"wide" | b"free" | b"skip" | b"pnot"
    ) {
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
    }
}
