//! Bounded source probing, the three independent source caps, and decoding.
//!
//! Nothing here trusts a caller's idea of how large an image is, and nothing
//! trusts a header's. The header is read through a bounded window, the decoder
//! is asked for its own dimensions **and its own colour type**, and all three
//! caps are checked with checked arithmetic from those two facts **before any
//! pixel buffer exists**. Only then are pixels asked for.
//!
//! The byte cap in particular is derived from what the decoder will actually
//! produce: an 8-bit RGBA source costs four bytes per pixel and a 16-bit one
//! eight, so an assumed RGB triple under-counts exactly the inputs that are
//! largest. A small planned area is never evidence that a source decode fits:
//! the planner's resized area and this crate's source cost are different
//! quantities and both are enforced.

use std::fmt;
use std::io::Cursor;
use std::path::Path;

use image::{ImageDecoder, Limits};

/// The window a header is read through.
///
/// Every supported format states its dimensions in its first bytes — PNG in the
/// IHDR chunk, WebP in the VP8/VP8L/VP8X chunk, JPEG in its first SOF marker.
/// A file that has not produced dimensions within this window is refused rather
/// than read further, so a malformed or hostile header cannot make the probe
/// stream an unbounded prefix of the file.
pub const HEADER_WINDOW_BYTES: usize = 64 * 1024;

/// Longest source edge admitted, on either axis.
pub const MAX_SOURCE_EXTENT_PIXELS: u64 = 32_768;

/// Source pixel product admitted for one image or one frame.
pub const MAX_SOURCE_PIXELS: u64 = 16_777_216;

/// Decoded buffer admitted for one image or one frame.
pub const MAX_DECODED_BYTES: u64 = 67_108_864;

/// Channel bytes for an 8-bit RGB decode.
pub const RGB_BYTES_PER_PIXEL: u64 = 3;

/// Channel bytes for an 8-bit RGBA decode.
pub const RGBA_BYTES_PER_PIXEL: u64 = 4;

/// Source dimensions read from a header, with no pixel buffer allocated.
///
/// The byte footprint is the decoder's own answer from its colour type, not an
/// assumption about what the processor will eventually want.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceDimensions {
    pub width: u32,
    pub height: u32,
    /// Bytes this source decodes to per pixel, from the decoder's colour type.
    pub bytes_per_pixel: u8,
}

/// What a permitted source costs to decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedCost {
    /// `width * height`, already checked against the pixel cap.
    pub pixels: u64,
    /// `pixels * bytes_per_pixel`, already checked against the byte cap.
    pub bytes: u64,
}

/// Why a source was refused.
///
/// The three caps are distinct variants, each carrying its own limit and its own
/// demand, because a caller acts differently on each: a too-tall image is a
/// different input from a too-wide one, and both differ from a buffer the
/// machine should not be asked to hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// No supported format was recognised in the header window.
    Unsupported,
    /// A supported format's header was malformed or truncated.
    MalformedHeader,
    /// The header slice handed to the probe is longer than the bounded window.
    ///
    /// The probe is bounded by design, so a caller with a larger buffer must
    /// slice it first. Ignoring the tail silently would make the bound depend
    /// on what the caller happened to pass, which is the thing the bound exists
    /// to prevent.
    HeaderWindow { limit: usize, demand: usize },
    /// An edge is past the source-extent cap.
    SourceExtent {
        axis: &'static str,
        limit: u64,
        demand: u64,
    },
    /// The pixel product is past the source-pixel cap.
    SourcePixels { limit: u64, demand: u64 },
    /// The decoded buffer is past the decoded-byte cap.
    DecodedBytes { limit: u64, demand: u64 },
    /// A checked product did not fit.
    Overflow { quantity: &'static str },
    /// The decoder refused the bytes.
    Decode(String),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => write!(f, "no supported image format was recognised"),
            Self::MalformedHeader => write!(f, "the image header is malformed or truncated"),
            Self::HeaderWindow { limit, demand } => write!(
                f,
                "the header slice is {demand} bytes, past the bounded probe window of {limit}"
            ),
            Self::SourceExtent {
                axis,
                limit,
                demand,
            } => write!(
                f,
                "source {axis} extent limit {limit} exceeded by demand {demand}"
            ),
            Self::SourcePixels { limit, demand } => {
                write!(f, "source pixels limit {limit} exceeded by demand {demand}")
            }
            Self::DecodedBytes { limit, demand } => {
                write!(f, "decoded bytes limit {limit} exceeded by demand {demand}")
            }
            Self::Overflow { quantity } => {
                write!(f, "{quantity} overflowed the checked arithmetic")
            }
            Self::Decode(reason) => write!(f, "the image could not be decoded: {reason}"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Reads the dimensions and the byte footprint out of a bounded header window.
///
/// This allocates a decoder and reads its header. It never allocates a pixel
/// buffer: the decoder is asked for `dimensions()` and `color_type()` and is
/// then dropped.
///
/// The slice must be within [`HEADER_WINDOW_BYTES`]. The probe is bounded so a
/// malformed or hostile header cannot make it read an unbounded prefix, and a
/// longer slice is refused rather than silently truncated — otherwise the cost
/// of probing would depend on how much the caller passed in.
pub fn probe_dimensions(header: &[u8]) -> Result<SourceDimensions, DecodeError> {
    if header.is_empty() {
        return Err(DecodeError::Unsupported);
    }
    if header.len() > HEADER_WINDOW_BYTES {
        return Err(DecodeError::HeaderWindow {
            limit: HEADER_WINDOW_BYTES,
            demand: header.len(),
        });
    }
    decoder_facts(header)
}

/// Names why a header could not be read, given how much input there was.
///
/// A prefix that ends before the format states its dimensions is not a broken
/// file, it is a header the window did not reach — so when the input continues
/// past the window that is what is reported. When the whole input fits inside
/// the window and still yields nothing, it really is malformed or unsupported,
/// and every supported format states its dimensions in its first bytes, so
/// there is nothing a larger window would find.
fn diagnose_header(total: usize, error: DecodeError) -> DecodeError {
    match error {
        DecodeError::Unsupported | DecodeError::MalformedHeader => error,
        _ if total > HEADER_WINDOW_BYTES => DecodeError::HeaderWindow {
            limit: HEADER_WINDOW_BYTES,
            demand: total,
        },
        other => other,
    }
}

/// A decoder's own dimensions and colour type, with no pixel buffer.
fn decoder_facts(bytes: &[u8]) -> Result<SourceDimensions, DecodeError> {
    let reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| DecodeError::Decode(error.to_string()))?;
    let decoder = reader.into_decoder().map_err(classify)?;
    let (width, height) = decoder.dimensions();
    let bytes_per_pixel = decoder.color_type().bytes_per_pixel();
    Ok(SourceDimensions {
        width,
        height,
        bytes_per_pixel,
    })
}

/// Turns a decoder error into a named refusal where the library is specific
/// enough to be worth naming.
fn classify(error: image::ImageError) -> DecodeError {
    match error {
        image::ImageError::Unsupported(_) => DecodeError::Unsupported,
        other => DecodeError::Decode(other.to_string()),
    }
}

/// Reads a bounded header window from a path and answers the dimensions.
///
/// Exactly [`HEADER_WINDOW_BYTES`] bytes are read regardless of file size, so the cost
/// of probing a file does not depend on how large the file claims to be.
pub fn probe_file(path: &Path) -> Result<SourceDimensions, DecodeError> {
    use std::io::Read;

    let file = std::fs::File::open(path).map_err(|error| DecodeError::Decode(error.to_string()))?;
    // `read_to_end` on a taken reader, rather than one `read` call: a single
    // `read` is permitted to return short, which would silently shrink the
    // window on a perfectly ordinary file.
    let mut header = Vec::new();
    file.take(HEADER_WINDOW_BYTES as u64)
        .read_to_end(&mut header)
        .map_err(|error| DecodeError::Decode(error.to_string()))?;
    let total = file_size(path)?;
    probe_dimensions(&header).map_err(|error| diagnose_header(total, error))
}

fn file_size(path: &Path) -> Result<usize, DecodeError> {
    std::fs::metadata(path)
        .map(|meta| meta.len() as usize)
        .map_err(|error| DecodeError::Decode(error.to_string()))
}

/// The cost of decoding a source of these dimensions, checked against all three
/// caps before any buffer is allocated.
///
/// The byte cap is taken from `dimensions.bytes_per_pixel`, which the decoder
/// supplies from its own colour type. There is deliberately no separate
/// parameter: a caller-supplied footprint could disagree with the source, and it
/// would disagree in the direction that under-counts.
pub fn decoded_cost(dimensions: SourceDimensions) -> Result<DecodedCost, DecodeError> {
    for (axis, value) in [
        ("width", u64::from(dimensions.width)),
        ("height", u64::from(dimensions.height)),
    ] {
        if value > MAX_SOURCE_EXTENT_PIXELS {
            return Err(DecodeError::SourceExtent {
                axis,
                limit: MAX_SOURCE_EXTENT_PIXELS,
                demand: value,
            });
        }
    }

    // Both products below are checked. Neither can currently overflow — the
    // extent gate above bounds each axis, and the byte footprint is a `u8` —
    // so `Overflow` is unreachable today. The guards are kept because this
    // function is the only thing standing between a header and an allocation,
    // and a cap raised later must not turn into a wrap.
    let pixels = u64::from(dimensions.width)
        .checked_mul(u64::from(dimensions.height))
        .ok_or(DecodeError::Overflow {
            quantity: "source pixels",
        })?;
    if pixels > MAX_SOURCE_PIXELS {
        return Err(DecodeError::SourcePixels {
            limit: MAX_SOURCE_PIXELS,
            demand: pixels,
        });
    }

    let bytes = pixels
        .checked_mul(u64::from(dimensions.bytes_per_pixel))
        .ok_or(DecodeError::Overflow {
            quantity: "decoded bytes",
        })?;
    if bytes > MAX_DECODED_BYTES {
        return Err(DecodeError::DecodedBytes {
            limit: MAX_DECODED_BYTES,
            demand: bytes,
        });
    }

    Ok(DecodedCost { pixels, bytes })
}

/// Decodes a source to interleaved 8-bit RGB, once its cost is permitted.
///
/// There is no caller-supplied size. The decoder is asked for its own
/// dimensions and colour type, the caps are applied to **those** before a pixel
/// buffer exists, and only then are pixels decoded. An earlier version took the
/// expected dimensions and the expected footprint from the caller and applied
/// the caps to those, which meant a header that lied about its extent reached
/// the decoder before anything was refused.
pub fn decode_to_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), DecodeError> {
    if bytes.is_empty() {
        return Err(DecodeError::Unsupported);
    }

    // One. Read the metadata out of a bounded window, so nothing about this
    // step depends on how large the compressed payload is. A file whose frame
    // header sits past the window is reported as such rather than decoded.
    let window = &bytes[..bytes.len().min(HEADER_WINDOW_BYTES)];
    let probed = probe_dimensions(window).map_err(|error| diagnose_header(bytes.len(), error))?;

    // Two. This crate's own named gates, on the source's **native** colour type,
    // before any pixel is decoded or any colour converted. These come first so
    // the refusal names this crate's cap rather than a library limit.
    decoded_cost(probed)?;

    // Three. The library's own limits, tightened to the same caps. Defence in
    // depth only: the default allows a 512 MiB allocation, which is nearly
    // eight times this crate's decoded-byte cap.
    let reader = image::ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| DecodeError::Decode(error.to_string()))?;
    let mut decoder = reader.into_decoder().map_err(classify)?;
    // `Limits` is `#[non_exhaustive]`, so it is built from its default rather
    // than a literal. The default's 512 MiB allocation ceiling is roughly eight
    // times this crate's cap and is replaced here.
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SOURCE_EXTENT_PIXELS as u32);
    limits.max_image_height = Some(MAX_SOURCE_EXTENT_PIXELS as u32);
    limits.max_alloc = Some(MAX_DECODED_BYTES);
    decoder.set_limits(limits).map_err(classify)?;

    // Four. The decoder's own facts rechecked against the same gates, in case
    // the full payload told a different story from its prefix, and before
    // anything is sized from them.
    let facts = {
        let (width, height) = decoder.dimensions();
        SourceDimensions {
            width,
            height,
            bytes_per_pixel: decoder.color_type().bytes_per_pixel(),
        }
    };
    decoded_cost(facts)?;

    let image = image::DynamicImage::from_decoder(decoder)
        .map_err(|error| DecodeError::Decode(error.to_string()))?;
    Ok((facts.width, facts.height, image.into_rgb8().into_raw()))
}

/// Fixtures shared by the guard tests.
///
/// The PNG is hand-built rather than encoded because no encoder will emit a
/// header that disagrees with its pixels or with its own colour type, and that
/// disagreement is precisely what the source caps exist for. The CRC-32 is the
/// one PNG specifies.
#[cfg(test)]
mod tests_fixtures {
    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    }

    /// A PNG whose IHDR declares `width` by `height` at `depth`-bit, color
    /// type `color`, carrying an IDAT far too small for either.
    ///
    /// `color` is the PNG color-type number: 0 gray, 2 truecolor, 4
    /// gray+alpha, 6 truecolor+alpha.
    pub fn png_claiming(width: u32, height: u32, depth: u8, color: u8) -> Vec<u8> {
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[depth, color, 0, 0, 0]);

        let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        chunk(&mut out, b"IHDR", &ihdr);
        chunk(
            &mut out,
            b"IDAT",
            &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
        );
        chunk(&mut out, b"IEND", &[]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};

    fn encode(format: ImageFormat, width: u32, height: u32) -> Vec<u8> {
        let image = RgbImage::from_fn(width, height, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        });
        let mut out = Vec::new();
        DynamicImage::ImageRgb8(image)
            .write_to(&mut Cursor::new(&mut out), format)
            .expect("the fixture encodes");
        out
    }

    fn png(width: u32, height: u32) -> Vec<u8> {
        encode(ImageFormat::Png, width, height)
    }

    /// A truecolour-with-alpha PNG, whose decoder footprint is four bytes per
    /// pixel rather than three.
    fn rgba_png(width: u32, height: u32) -> Vec<u8> {
        let image = image::RgbaImage::from_fn(width, height, |x, y| {
            image::Rgba([(x % 256) as u8, (y % 256) as u8, 7, 255])
        });
        let mut out = Vec::new();
        DynamicImage::ImageRgba8(image)
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .expect("the fixture encodes");
        out
    }

    // ---- the bounded header probe ----

    #[test]
    fn a_png_header_answers_dimensions_without_pixels() {
        let bytes = png(7, 5);
        assert!(
            bytes.len() < HEADER_WINDOW_BYTES,
            "the fixture is small enough that the probe reads a prefix"
        );
        assert_eq!(
            probe_dimensions(&bytes).expect("png header"),
            SourceDimensions {
                width: 7,
                height: 5,
                bytes_per_pixel: 3,
            }
        );
    }

    #[test]
    fn every_supported_format_is_probed() {
        for (format, name) in [
            (ImageFormat::Png, "png"),
            (ImageFormat::Jpeg, "jpeg"),
            (ImageFormat::WebP, "webp"),
        ] {
            let bytes = encode(format, 9, 4);
            assert_eq!(
                probe_dimensions(&bytes).unwrap_or_else(|e| panic!("{name}: {e}")),
                SourceDimensions {
                    width: 9,
                    height: 4,
                    bytes_per_pixel: 3,
                },
                "{name} header probe"
            );
        }
    }

    #[test]
    fn bytes_that_are_not_an_image_are_refused_not_guessed() {
        assert_eq!(
            probe_dimensions(&[]).expect_err("empty"),
            DecodeError::Unsupported
        );
        assert!(matches!(
            probe_dimensions(b"not an image at all, just text").expect_err("text"),
            DecodeError::Decode(_) | DecodeError::Unsupported
        ));
    }

    #[test]
    fn a_truncated_header_is_refused() {
        let bytes = png(7, 5);
        assert!(
            probe_dimensions(&bytes[..8]).is_err(),
            "eight bytes cannot carry an IHDR"
        );
    }

    #[test]
    fn the_probe_window_is_bounded_and_documented() {
        assert_eq!(HEADER_WINDOW_BYTES, 64 * 1024);
        assert!(
            HEADER_WINDOW_BYTES < MAX_DECODED_BYTES as usize,
            "the probe window is far below any permitted decode"
        );
    }

    // ---- cap one: source extent ----

    #[test]
    fn source_extent_is_exact_on_each_axis() {
        let at = SourceDimensions {
            width: MAX_SOURCE_EXTENT_PIXELS as u32,
            height: 1,
            bytes_per_pixel: 3,
        };
        assert_eq!(decoded_cost(at).expect("at cap").pixels, 32_768);

        let past = SourceDimensions {
            width: MAX_SOURCE_EXTENT_PIXELS as u32 + 1,
            height: 1,
            bytes_per_pixel: 3,
        };
        assert_eq!(
            decoded_cost(past).expect_err("one past"),
            DecodeError::SourceExtent {
                axis: "width",
                limit: MAX_SOURCE_EXTENT_PIXELS,
                demand: 32_769
            }
        );
    }

    #[test]
    fn the_two_axes_are_named_separately() {
        let tall = SourceDimensions {
            width: 1,
            height: MAX_SOURCE_EXTENT_PIXELS as u32 + 1,
            bytes_per_pixel: 3,
        };
        let error = decoded_cost(tall).expect_err("too tall");
        assert_eq!(
            error,
            DecodeError::SourceExtent {
                axis: "height",
                limit: MAX_SOURCE_EXTENT_PIXELS,
                demand: 32_769
            }
        );
        assert!(
            error.to_string().contains("height"),
            "the refusal names the axis: {error}"
        );
    }

    // ---- cap two: source pixels ----

    #[test]
    fn source_pixels_is_exact() {
        // 4096 x 4096 is exactly the pixel cap on both axes well inside the
        // extent cap, so this case can only be the pixel bound.
        let at = SourceDimensions {
            width: 4096,
            height: 4096,
            bytes_per_pixel: 3,
        };
        assert_eq!(at.width as u64 * at.height as u64, MAX_SOURCE_PIXELS);
        let cost = decoded_cost(at).expect("at cap");
        assert_eq!(cost.pixels, MAX_SOURCE_PIXELS);

        let past = SourceDimensions {
            width: 4096,
            height: 4097,
            bytes_per_pixel: 3,
        };
        assert_eq!(
            decoded_cost(past).expect_err("one past"),
            DecodeError::SourcePixels {
                limit: MAX_SOURCE_PIXELS,
                demand: 4096 * 4097
            }
        );
    }

    #[test]
    fn the_pixel_cap_fires_without_the_extent_cap_also_firing() {
        // 32768 x 513 keeps both edges inside the extent cap and breaks only the
        // product, so the refusal cannot be an extent refusal in disguise.
        let dimensions = SourceDimensions {
            width: MAX_SOURCE_EXTENT_PIXELS as u32,
            height: 513,
            bytes_per_pixel: 3,
        };
        assert!(dimensions.width as u64 <= MAX_SOURCE_EXTENT_PIXELS);
        assert!(dimensions.height as u64 <= MAX_SOURCE_EXTENT_PIXELS);
        let error = decoded_cost(dimensions).expect_err("too many pixels");
        assert!(
            matches!(error, DecodeError::SourcePixels { .. }),
            "got {error:?}"
        );
    }

    // ---- cap three: decoded bytes ----

    #[test]
    fn decoded_bytes_is_exact() {
        // The byte cap is exactly the pixel cap at four bytes per pixel, so a
        // 4096 x 4096 8-bit RGBA source sits on it precisely. This is the
        // configuration the bound was chosen for, so it is asserted directly.
        let at = SourceDimensions {
            width: 4096,
            height: 4096,
            bytes_per_pixel: 4,
        };
        let cost = decoded_cost(at).expect("exactly at the byte cap");
        assert_eq!(cost.pixels, MAX_SOURCE_PIXELS);
        assert_eq!(cost.bytes, MAX_DECODED_BYTES);
        assert_eq!(MAX_DECODED_BYTES, MAX_SOURCE_PIXELS * RGBA_BYTES_PER_PIXEL);

        // The same pixel count at the reference's RGB footprint is well under.
        let rgb = decoded_cost(SourceDimensions {
            bytes_per_pixel: 3,
            ..at
        })
        .expect("rgb fits");
        assert_eq!(rgb.bytes, MAX_SOURCE_PIXELS * 3);
        assert!(rgb.bytes < MAX_DECODED_BYTES);
    }

    #[test]
    fn the_byte_cap_fires_while_the_pixel_cap_still_holds() {
        // A 16-bit RGBA source costs eight bytes per pixel. Over the exact pixel
        // cap that is 134217728 bytes, twice the byte cap, while the pixel cap
        // itself still holds — so this refusal cannot be a pixel refusal.
        let dimensions = SourceDimensions {
            width: 4096,
            height: 4096,
            bytes_per_pixel: 8,
        };
        assert_eq!(
            dimensions.width as u64 * dimensions.height as u64,
            MAX_SOURCE_PIXELS
        );
        let error = decoded_cost(dimensions).expect_err("too many bytes");
        assert_eq!(
            error,
            DecodeError::DecodedBytes {
                limit: MAX_DECODED_BYTES,
                demand: MAX_SOURCE_PIXELS * 8
            }
        );
    }

    #[test]
    fn each_cap_names_its_own_limit_and_demand() {
        let extent = decoded_cost(SourceDimensions {
            width: 40_000,
            height: 1,
            bytes_per_pixel: 3,
        })
        .expect_err("extent");
        let pixels = decoded_cost(SourceDimensions {
            width: 4096,
            height: 5000,
            bytes_per_pixel: 3,
        })
        .expect_err("pixels");
        let bytes = decoded_cost(SourceDimensions {
            width: 4096,
            height: 4096,
            bytes_per_pixel: 8,
        })
        .expect_err("bytes");

        for (error, limit, demand) in [
            (extent.clone(), "32768", "40000"),
            (pixels.clone(), "16777216", "20480000"),
            (bytes.clone(), "67108864", "134217728"),
        ] {
            let text = error.to_string();
            assert!(text.contains(limit), "{text} must name the limit");
            assert!(text.contains(demand), "{text} must name the demand");
        }
        // Three different refusals, not one reused.
        assert_ne!(extent, pixels);
        assert_ne!(pixels, bytes);
    }

    #[test]
    fn a_small_planned_area_is_not_evidence_that_a_source_decode_fits() {
        // The planner resizes to at most 1048576 pixels, but this source is far
        // larger and is refused on its own terms, before any buffer exists.
        const { assert!(MAX_SOURCE_PIXELS > 1_048_576) };
        let error = decoded_cost(SourceDimensions {
            width: 8192,
            height: 4096,
            bytes_per_pixel: 3,
        })
        .expect_err("far larger than any plan");
        assert!(
            matches!(error, DecodeError::SourcePixels { .. }),
            "{error:?}"
        );
    }

    #[test]
    fn checked_arithmetic_refuses_rather_than_wrapping() {
        // The extent gate fires first, so this is an extent refusal and not an
        // arithmetic one. Both `checked_mul` calls in `decoded_cost` are
        // unreachable today: the extent cap bounds each axis at 32768, so the
        // pixel product is at most 2^30, and the byte product at most 2^30 * 255.
        // They are kept because they are what makes the function total if a cap
        // is ever raised, not because anything exercises them.
        let dimensions = SourceDimensions {
            width: 4_294_967_295,
            height: 4_294_967_295,
            bytes_per_pixel: 3,
        };
        assert!(matches!(
            decoded_cost(dimensions).expect_err("enormous"),
            DecodeError::SourceExtent { .. }
        ));
    }

    // ---- decoding, only after the caps ----

    #[test]
    fn a_permitted_source_decodes_to_rgb() {
        let bytes = png(6, 3);
        let (width, height, rgb) = decode_to_rgb(&bytes).expect("decoded");
        assert_eq!((width, height), (6, 3));
        assert_eq!(rgb.len(), 6 * 3 * 3);
    }

    #[test]
    fn there_is_no_caller_supplied_size_left_to_lie_with() {
        // This used to pass a deliberately oversized "expected" size and check
        // that it was refused. That argument no longer exists: the caps are
        // applied to the decoder's own dimensions and colour type, so a caller
        // has nothing to supply and nothing to get wrong. The property that
        // survives is that an honest small source still decodes to its real
        // size, which is what the header and the decoder then agree on.
        let bytes = png(6, 3);
        let (width, height, _) = decode_to_rgb(&bytes).expect("decoded");
        assert_eq!((width, height), (6, 3));
        assert_eq!(
            probe_dimensions(&bytes).expect("probed"),
            SourceDimensions {
                width: 6,
                height: 3,
                bytes_per_pixel: 3,
            }
        );
    }

    #[test]
    fn malformed_bytes_that_claim_to_be_an_image_are_refused() {
        let mut bytes = png(4, 4);
        let length = bytes.len();
        bytes.truncate(length / 2);
        if probe_dimensions(&bytes).is_ok() {
            assert!(decode_to_rgb(&bytes).is_err());
        }
    }

    // ---- Correction round, phase one -------------------------------------
    //
    // Written against the interface this file already has, so they compile
    // before the corrections land.

    fn png_claiming(width: u32, height: u32) -> Vec<u8> {
        tests_fixtures::png_claiming(width, height, 8, 2)
    }

    #[test]
    fn an_oversized_header_is_refused_before_any_pixel_buffer_exists() {
        // The header claims an edge past the extent cap. The caller passes a
        // small `expected` on purpose: the decoder's own dimensions are the only
        // trustworthy ones, and the caps must be applied to those before a
        // pixel buffer is ever sized.
        let bytes = png_claiming(32_769, 1);
        assert_eq!(
            probe_dimensions(&bytes).expect("the header is readable"),
            SourceDimensions {
                width: 32_769,
                height: 1,
                bytes_per_pixel: 3,
            },
            "the fixture must really claim an oversized edge"
        );

        // The header claims an edge past the extent cap and the caller passes
        // no size at all: the decoder's own dimensions are the only ones there
        // are, and the caps must be applied to those before a pixel buffer is
        // ever sized.
        let error = decode_to_rgb(&bytes).expect_err("an oversized source is refused");

        assert_eq!(
            error,
            DecodeError::SourceExtent {
                axis: "width",
                limit: MAX_SOURCE_EXTENT_PIXELS,
                demand: 32_769,
            },
            "the cap must be applied to the decoder's dimensions, before decoding"
        );
    }

    #[test]
    fn a_header_slice_longer_than_the_probe_window_is_refused_by_name() {
        // The probe is bounded, so a caller that hands it an unbounded slice has
        // to be told rather than silently having the tail ignored.
        let oversized = vec![0u8; HEADER_WINDOW_BYTES + 1];

        let error = probe_dimensions(&oversized).expect_err("beyond the window");
        let text = error.to_string();
        assert!(
            text.contains("window") || text.contains("bounded"),
            "the refusal must name the bound, got {text}"
        );
    }

    #[test]
    fn a_header_slice_exactly_at_the_window_is_still_probed() {
        // The boundary is inclusive, so the correction cannot be satisfied by
        // simply shrinking the window.
        let mut bytes = png(4, 4);
        bytes.resize(HEADER_WINDOW_BYTES, 0);
        assert_eq!(
            probe_dimensions(&bytes).expect("inside the window").width,
            4
        );
    }

    // Positive controls: these hold before the corrections and must hold after.
    #[test]
    fn an_ordinary_source_still_round_trips_through_both_entry_points() {
        let bytes = png(8, 6);
        assert_eq!(
            probe_dimensions(&bytes).expect("probed"),
            SourceDimensions {
                width: 8,
                height: 6,
                bytes_per_pixel: 3,
            }
        );
        let (width, height, rgb) = decode_to_rgb(&bytes).expect("decoded");
        assert_eq!((width, height), (8, 6));
        assert_eq!(rgb.len(), 8 * 6 * 3);
    }

    #[test]
    fn an_rgba_source_still_decodes_to_three_channels() {
        let bytes = rgba_png(8, 6);
        let (width, height, rgb) = decode_to_rgb(&bytes).expect("decoded");

        assert_eq!((width, height), (8, 6));
        assert_eq!(
            rgb.len(),
            8 * 6 * 3,
            "the output is RGB whatever the source is"
        );
    }
}

#[cfg(test)]
mod guard_tests {
    use super::tests_fixtures::*;
    use super::*;
    use image::{ImageFormat, Rgb, RgbImage};

    /// A JPEG whose start-of-frame marker sits past the probe window.
    ///
    /// The bytes are a real, decodable JPEG: a large `APP15` segment is spliced
    /// in directly after the start-of-image marker, which pushes the frame
    /// header out past 64 KiB while leaving every other segment intact. This is
    /// the legal case the probe window is not supposed to reject outright — a
    /// reader that only ever looked at a bounded prefix would call it window
    /// exhaustion, and a reader that decodes the whole payload would succeed
    /// without ever having said so.
    fn jpeg_with_late_frame_header() -> Vec<u8> {
        let image = RgbImage::from_fn(4, 3, |x, y| {
            Rgb([(x * 60) as u8, (y * 80) as u8, ((x + y) * 40) as u8])
        });
        let mut original = Vec::new();
        image::DynamicImage::ImageRgb8(image)
            .write_to(&mut Cursor::new(&mut original), ImageFormat::Jpeg)
            .expect("the fixture encodes");

        let mut out = Vec::with_capacity(HEADER_WINDOW_BYTES * 2);
        out.extend_from_slice(&original[..2]); // SOI
                                               // APP15 carries arbitrary bytes; the payload is filler that decoders skip.
        let payload = vec![0x5au8; HEADER_WINDOW_BYTES + 1024];
        out.extend_from_slice(&[0xff, 0xef]);
        out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&payload);
        out.extend_from_slice(&original[2..]);
        out
    }

    #[test]
    fn a_frame_header_past_the_window_is_named_window_exhaustion() {
        let bytes = jpeg_with_late_frame_header();
        assert!(
            bytes.len() > HEADER_WINDOW_BYTES,
            "the fixture must place the frame header past the window"
        );

        let error = decode_to_rgb(&bytes).expect_err("the window ran out before the header");
        assert_eq!(
            error,
            DecodeError::HeaderWindow {
                limit: HEADER_WINDOW_BYTES,
                demand: bytes.len(),
            },
            "a truncated header must be named, not reported as a decoder error"
        );
    }

    #[test]
    fn probing_a_file_whose_header_is_past_the_window_is_named_too() {
        let bytes = jpeg_with_late_frame_header();
        let path = std::env::temp_dir().join("genie-vision-late-sof.jpg");
        std::fs::write(&path, &bytes).expect("the fixture writes");

        let error = probe_file(&path).expect_err("the window ran out");
        assert_eq!(
            error,
            DecodeError::HeaderWindow {
                limit: HEADER_WINDOW_BYTES,
                demand: bytes.len(),
            }
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_short_broken_header_is_malformed_not_window_exhaustion() {
        // Every supported format states its dimensions in its first bytes, so a
        // payload that fits inside the window and still fails to yield any is
        // broken, not truncated. Claiming window exhaustion here would excuse
        // every malformed file.
        let bytes = vec![0xffu8, 0xd8, 0xff, 0xe0, 0x00, 0x02];

        match probe_dimensions(&bytes) {
            Err(DecodeError::HeaderWindow { .. }) => {
                panic!("a broken header inside the window must not be called window exhaustion")
            }
            Err(_) => {}
            Ok(_) => panic!("a truncated header yielded dimensions"),
        }
    }

    #[test]
    fn a_sixteen_bit_rgba_source_is_refused_on_its_native_footprint_before_its_payload() {
        // 4096x4096 is exactly the source-pixel cap. At the 8 bytes per pixel of
        // a 16-bit RGBA image that is 134 217 728 bytes, twice the decoded-byte
        // cap, so this must be refused on the byte cap — from the header, with
        // no payload present at all.
        let bytes = png_claiming(4096, 4096, 16, 6);
        assert!(
            bytes.len() < 4096,
            "the fixture carries no payload, so the refusal cannot come from one"
        );

        assert_eq!(
            decode_to_rgb(&bytes),
            Err(DecodeError::DecodedBytes {
                limit: MAX_DECODED_BYTES,
                demand: 4096 * 4096 * 8,
            })
        );
    }

    #[test]
    fn the_native_footprint_covers_every_colour_type_the_caps_admit() {
        // One case per admitted colour type, all admitted, all tiny. These are
        // the positive controls for the native-footprint admission: the gate
        // must pass them, not merely reject the 16-bit one above.
        for (name, depth, color, expected_bpp) in [
            ("gray", 8u8, 0u8, 1u8),
            ("gray-alpha", 8, 4, 2),
            ("rgb", 8, 2, 3),
            ("rgba", 8, 6, 4),
            ("rgb16", 16, 2, 6),
            ("rgba16", 16, 6, 8),
        ] {
            let bytes = png_claiming(4, 4, depth, color);
            let facts = probe_dimensions(&bytes).expect("the fixture has a header");
            assert_eq!(
                facts.bytes_per_pixel, expected_bpp,
                "{name}: native footprint"
            );
            assert!(
                decoded_cost(facts).is_ok(),
                "{name}: a four-by-four source is always admitted"
            );
        }
    }
}
