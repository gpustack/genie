use std::io::Cursor;
use std::time::Instant;

use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use vision::decode::decode_to_rgb;
use vision::geometry::PatchGeometry;
use vision::patches;
use vision::resample::{
    normalize_in_place, resample_bicubic, rescale_to_unit, PROCESSOR_MEAN, PROCESSOR_STD,
    RGB_CHANNELS,
};
use vision::{compose, VisualPlan};

fn make_synthetic_rgb(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(width as usize * height as usize * 3);
    for y in 0..height {
        for x in 0..width {
            out.push(((x * 7 + y * 3) % 256) as u8);
            out.push(((x * 5 + y * 11) % 256) as u8);
            out.push(((x * 13 + y * 17) % 256) as u8);
        }
    }
    out
}

fn encode_image(rgb: &[u8], width: u32, height: u32, format: ImageFormat) -> Vec<u8> {
    let img = RgbImage::from_fn(width, height, |x, y| {
        let idx = (y as usize * width as usize + x as usize) * 3;
        Rgb([rgb[idx], rgb[idx + 1], rgb[idx + 2]])
    });
    let mut buf = Vec::new();
    DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut buf), format)
        .expect("encode fixture");
    buf
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

#[test]
#[ignore]
fn bench_vision_pipeline_stages() {
    let cases = [
        ("512x512 -> 512x512", 512u32, 512u32, 512u32, 512u32, 16u32),
        ("1024x768 -> 896x672", 1024, 768, 896, 672, 14),
        ("1920x1080 -> 1400x784", 1920, 1080, 1400, 784, 14),
        ("3840x2160 -> 1960x1120", 3840, 2160, 1960, 1120, 14),
    ];

    let iters = 5usize;
    println!();
    println!(
        "{:<24} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>9} | {:>8} | {:>8}",
        "Case",
        "dec_jpeg",
        "dec_png",
        "resamp_h",
        "resamp_v",
        "resample",
        "resc+norm",
        "assemble",
        "compose"
    );
    println!("{}", "-".repeat(120));

    for (label, w, h, tw, th, patch) in cases {
        let rgb = make_synthetic_rgb(w, h);
        let jpeg_bytes = encode_image(&rgb, w, h, ImageFormat::Jpeg);
        let png_bytes = encode_image(&rgb, w, h, ImageFormat::Png);
        let geometry = PatchGeometry::new(patch, 2, 2).expect("geometry");

        // Warmup + measure decode JPEG
        let mut dec_jpeg = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let decoded = decode_to_rgb(&jpeg_bytes).expect("decode jpeg");
            std::hint::black_box(&decoded);
            dec_jpeg.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        // Measure decode PNG
        let mut dec_png = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let decoded = decode_to_rgb(&png_bytes).expect("decode png");
            std::hint::black_box(&decoded);
            dec_png.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        // Measure horizontal-only and vertical-only passes
        let mut resamp_h = Vec::with_capacity(iters);
        let mut mid = Vec::new();
        for _ in 0..iters {
            let t0 = Instant::now();
            mid = resample_bicubic(&rgb, w, h, RGB_CHANNELS, tw, h).expect("resample h");
            std::hint::black_box(&mid);
            resamp_h.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        let mut resamp_v = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let v_out = resample_bicubic(&mid, tw, h, RGB_CHANNELS, tw, th).expect("resample v");
            std::hint::black_box(&v_out);
            resamp_v.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        // Measure full resample_bicubic
        let mut resamp = Vec::with_capacity(iters);
        let mut resized = Vec::new();
        for _ in 0..iters {
            let t0 = Instant::now();
            resized = resample_bicubic(&rgb, w, h, RGB_CHANNELS, tw, th).expect("resample");
            std::hint::black_box(&resized);
            resamp.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        // Measure rescale + normalize_in_place
        let mut resc_norm = Vec::with_capacity(iters);
        let mut norm_buf = Vec::new();
        for _ in 0..iters {
            let t0 = Instant::now();
            norm_buf = rescale_to_unit(&resized);
            normalize_in_place(&mut norm_buf, RGB_CHANNELS, &PROCESSOR_MEAN, &PROCESSOR_STD)
                .expect("normalize");
            std::hint::black_box(&norm_buf);
            resc_norm.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        // Build CHW for patches::assemble measurement
        let pixels = tw as usize * th as usize;
        let mut chw = vec![0.0f32; pixels * 3];
        for px in 0..pixels {
            chw[px] = norm_buf[px * 3];
            chw[pixels + px] = norm_buf[px * 3 + 1];
            chw[2 * pixels + px] = norm_buf[px * 3 + 2];
        }

        let mut asm = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let tensor =
                patches::assemble(&chw, 1, tw, th, RGB_CHANNELS, geometry).expect("assemble");
            std::hint::black_box(&tensor);
            asm.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        // Measure full compose (using VisualPlan::image with patch=16 geometry)
        let plan_geo = PatchGeometry::new(16, 2, 2).expect("plan geo");
        let plan = VisualPlan::image(plan_geo, w, h).expect("plan");
        let mut comp = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            let tensor = compose(
                &rgb,
                w,
                h,
                RGB_CHANNELS,
                &plan,
                &PROCESSOR_MEAN,
                &PROCESSOR_STD,
            )
            .expect("compose");
            std::hint::black_box(&tensor);
            comp.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        println!(
            "{:<24} | {:>6.2}ms | {:>6.2}ms | {:>6.2}ms | {:>6.2}ms | {:>6.2}ms | {:>7.2}ms | {:>6.2}ms | {:>6.2}ms (plan {}x{})",
            label,
            median_ms(dec_jpeg),
            median_ms(dec_png),
            median_ms(resamp_h),
            median_ms(resamp_v),
            median_ms(resamp),
            median_ms(resc_norm),
            median_ms(asm),
            median_ms(comp),
            plan.resized().width,
            plan.resized().height,
        );
    }
}
