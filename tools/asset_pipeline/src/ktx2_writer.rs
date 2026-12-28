//! Pure-Rust KTX2 writer with gamma-correct and normal-preserving mip pyramids.
//!
//! Emits KTX2 containers (`VK_FORMAT_R8G8B8A8_SRGB` or `VK_FORMAT_R8G8B8A8_UNORM`)
//! readable natively by Bevy 0.13's `ktx2` loader without requiring external
//! native Basis/Compressonator binaries.

use crate::format::{PipelineError, Result};
use std::fs;
use std::path::Path;

const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];
const VK_FORMAT_R8G8B8A8_UNORM: u32 = 37;
const VK_FORMAT_R8G8B8A8_SRGB: u32 = 43;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MipFilter {
    /// Converts RGB sRGB <-> linear light during downsampling to prevent darkening.
    ColorSrgb,
    /// Linear RGBA averaging (ORM, masks).
    LinearData,
    /// Unpacks tangent-space normals, averages, and re-normalizes to unit length.
    NormalMap,
}

fn srgb_to_linear(c: u8) -> f32 {
    let x = c as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(x: f32) -> u8 {
    let clamped = x.clamp(0.0, 1.0);
    let s = if clamped <= 0.0031308 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Number of mip levels in a full chain down to 1x1 using integer math
/// (`floor(log2(max(width, height))) + 1`).
pub fn mip_level_count(width: u32, height: u32) -> Result<u32> {
    if width == 0 || height == 0 {
        return Err(PipelineError::ImageData(
            "texture dimensions must be non-zero".into(),
        ));
    }
    Ok(32 - width.max(height).leading_zeros())
}

/// Generates a full mipmap chain starting at level 0 (`width x height` RGBA8) down to `1x1`.
pub fn generate_mip_chain(
    width: u32,
    height: u32,
    rgba: &[u8],
    filter: MipFilter,
) -> Result<Vec<(u32, u32, Vec<u8>)>> {
    if width == 0 || height == 0 {
        return Err(PipelineError::ImageData(
            "texture dimensions must be non-zero".into(),
        ));
    }
    let expected = width as usize * height as usize * 4;
    if rgba.len() != expected {
        return Err(PipelineError::ImageData(format!(
            "expected {} RGBA bytes for {}x{}, got {}",
            expected,
            width,
            height,
            rgba.len()
        )));
    }

    let mut mips = Vec::new();
    mips.push((width, height, rgba.to_vec()));

    let mut prev_w = width;
    let mut prev_h = height;
    while prev_w > 1 || prev_h > 1 {
        let next_w = (prev_w / 2).max(1);
        let next_h = (prev_h / 2).max(1);
        let prev = &mips.last().expect("at least level 0").2;
        let mut next = vec![0u8; next_w as usize * next_h as usize * 4];

        for y in 0..next_h {
            for x in 0..next_w {
                let sx0 = (x * 2).min(prev_w - 1);
                let sx1 = (x * 2 + 1).min(prev_w - 1);
                let sy0 = (y * 2).min(prev_h - 1);
                let sy1 = (y * 2 + 1).min(prev_h - 1);

                let sample = |sx: u32, sy: u32| -> [u8; 4] {
                    let idx = ((sy * prev_w + sx) * 4) as usize;
                    [prev[idx], prev[idx + 1], prev[idx + 2], prev[idx + 3]]
                };
                let p00 = sample(sx0, sy0);
                let p10 = sample(sx1, sy0);
                let p01 = sample(sx0, sy1);
                let p11 = sample(sx1, sy1);

                let out = match filter {
                    MipFilter::ColorSrgb => {
                        let r = 0.25
                            * (srgb_to_linear(p00[0])
                                + srgb_to_linear(p10[0])
                                + srgb_to_linear(p01[0])
                                + srgb_to_linear(p11[0]));
                        let g = 0.25
                            * (srgb_to_linear(p00[1])
                                + srgb_to_linear(p10[1])
                                + srgb_to_linear(p01[1])
                                + srgb_to_linear(p11[1]));
                        let b = 0.25
                            * (srgb_to_linear(p00[2])
                                + srgb_to_linear(p10[2])
                                + srgb_to_linear(p01[2])
                                + srgb_to_linear(p11[2]));
                        let a = ((p00[3] as u32 + p10[3] as u32 + p01[3] as u32 + p11[3] as u32 + 2)
                            / 4) as u8;
                        [
                            linear_to_srgb(r),
                            linear_to_srgb(g),
                            linear_to_srgb(b),
                            a,
                        ]
                    }
                    MipFilter::LinearData => [
                        ((p00[0] as u32 + p10[0] as u32 + p01[0] as u32 + p11[0] as u32 + 2) / 4)
                            as u8,
                        ((p00[1] as u32 + p10[1] as u32 + p01[1] as u32 + p11[1] as u32 + 2) / 4)
                            as u8,
                        ((p00[2] as u32 + p10[2] as u32 + p01[2] as u32 + p11[2] as u32 + 2) / 4)
                            as u8,
                        ((p00[3] as u32 + p10[3] as u32 + p01[3] as u32 + p11[3] as u32 + 2) / 4)
                            as u8,
                    ],
                    MipFilter::NormalMap => {
                        let decode = |v: u8| -> f32 { (v as f32 / 255.0) * 2.0 - 1.0 };
                        let nx = decode(p00[0]) + decode(p10[0]) + decode(p01[0]) + decode(p11[0]);
                        let ny = decode(p00[1]) + decode(p10[1]) + decode(p01[1]) + decode(p11[1]);
                        let nz = decode(p00[2]) + decode(p10[2]) + decode(p01[2]) + decode(p11[2]);
                        let len = (nx * nx + ny * ny + nz * nz).sqrt();
                        let (rx, ry, rz) = if len > 1e-6 {
                            (nx / len, ny / len, nz / len)
                        } else {
                            (0.0, 0.0, 1.0)
                        };
                        [
                            ((rx * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                            ((ry * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                            ((rz * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                            255,
                        ]
                    }
                };

                let dst = ((y * next_w + x) * 4) as usize;
                next[dst..dst + 4].copy_from_slice(&out);
            }
        }
        mips.push((next_w, next_h, next));
        prev_w = next_w;
        prev_h = next_h;
    }

    Ok(mips)
}

/// Encodes an RGBA8 image with full mip pyramid into a KTX2 byte buffer.
pub fn encode_rgba8_ktx2(
    width: u32,
    height: u32,
    rgba: &[u8],
    filter: MipFilter,
) -> Result<Vec<u8>> {
    let mips = generate_mip_chain(width, height, rgba, filter)?;
    let level_count = mip_level_count(width, height)?;
    debug_assert_eq!(mips.len() as u32, level_count);
    let is_srgb = filter == MipFilter::ColorSrgb;
    let vk_format = if is_srgb {
        VK_FORMAT_R8G8B8A8_SRGB
    } else {
        VK_FORMAT_R8G8B8A8_UNORM
    };

    const HEADER_LEN: usize = 80;
    const LEVEL_INDEX_LEN: usize = 24;
    let level_index_end = HEADER_LEN + (level_count as usize) * LEVEL_INDEX_LEN;

    // Minimal valid 44-byte Basic Data Format Descriptor for RGBA8.
    let dfd = build_rgba8_dfd(is_srgb);
    let dfd_offset = level_index_end as u32;
    let dfd_length = dfd.len() as u32;

    // KTX2 level index entries are written from level 0 (largest) to the last
    // mip (smallest), with offsets pointing at each level's payload. Bevy's
    // ktx2 loader reads `levels()` in this same level-0..N order.
    // Put level 0..N sequentially after DFD (aligned to 4 bytes).
    let data_start = (dfd_offset as usize + dfd.len() + 3) & !3;
    let mut offsets = Vec::with_capacity(mips.len());
    let mut cursor = data_start;
    for (_, _, bytes) in &mips {
        offsets.push((cursor as u64, bytes.len() as u64));
        cursor += bytes.len();
    }

    let mut out = Vec::with_capacity(cursor);
    // Header (80 bytes)
    out.extend_from_slice(&KTX2_MAGIC);
    out.extend_from_slice(&vk_format.to_le_bytes()); // format
    out.extend_from_slice(&1u32.to_le_bytes()); // typeSize
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // pixelDepth
    out.extend_from_slice(&0u32.to_le_bytes()); // layerCount
    out.extend_from_slice(&1u32.to_le_bytes()); // faceCount
    out.extend_from_slice(&level_count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // supercompressionScheme = None
    out.extend_from_slice(&dfd_offset.to_le_bytes());
    out.extend_from_slice(&dfd_length.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // kvdByteOffset
    out.extend_from_slice(&0u32.to_le_bytes()); // kvdByteLength
    out.extend_from_slice(&0u64.to_le_bytes()); // sgdByteOffset
    out.extend_from_slice(&0u64.to_le_bytes()); // sgdByteLength

    // Level index entries (24 bytes each)
    for &(offset, len) in &offsets {
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes()); // uncompressedByteLength
    }

    // DFD
    out.extend_from_slice(&dfd);
    while out.len() < data_start {
        out.push(0);
    }

    // Mip payload
    for (_, _, bytes) in &mips {
        out.extend_from_slice(bytes);
    }

    Ok(out)
}

pub fn write_rgba8_ktx2(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
    filter: MipFilter,
) -> Result<u32> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let bytes = encode_rgba8_ktx2(width, height, rgba, filter)?;
    let mip_count = mip_level_count(width, height)?;
    fs::write(path, bytes)?;
    Ok(mip_count)
}

/// Builds a 92-byte KTX2 DFD (`totalSize` + 1 basic DFD block with 4 RGBA8 samples).
fn build_rgba8_dfd(is_srgb: bool) -> Vec<u8> {
    // Basic DFD header = 24 bytes + 4 * 16 bytes sample info = 88 bytes; + 4 totalSize = 92 bytes.
    let total_size: u32 = 92;
    let desc_size: u16 = 88;
    let transfer_function: u8 = if is_srgb { 2 } else { 1 }; // 2=sRGB, 1=Linear
    let mut buf = Vec::with_capacity(92);

    buf.extend_from_slice(&total_size.to_le_bytes());
    // vendorId(17 bits=0) | descriptorType(15 bits=0) -> u32 = 0
    buf.extend_from_slice(&0u32.to_le_bytes());
    // versionNumber(16 bits=2) | descriptorBlockSize(16 bits=88)
    buf.extend_from_slice(&((2u32) | ((desc_size as u32) << 16)).to_le_bytes());
    // colorModel(1=RGBSDA), colorPrimaries(1=BT709), transferFunction, flags(0)
    buf.extend_from_slice(&[1u8, 1u8, transfer_function, 0u8]);
    // texelBlockDimension0..3 (0 means 1x1x1x1)
    buf.extend_from_slice(&[0u8, 0u8, 0u8, 0u8]);
    // bytesPlane0..7 (4 bytes per texel in plane 0)
    buf.extend_from_slice(&[4u8, 0, 0, 0, 0, 0, 0, 0]);

    // 4 sample descriptions (R=0, G=1, B=2, A=15), 16 bytes each.
    for (idx, channel_type) in [0u8, 1u8, 2u8, 15u8].into_iter().enumerate() {
        let bit_offset = (idx as u16) * 8;
        let bit_length: u8 = 7; // value is bit_length - 1
        let qualifiers: u8 = if channel_type == 15 { 1 << 0 } else { 0 }; // A is linear
        let chan_and_qual = channel_type | (qualifiers << 4);
        buf.extend_from_slice(&bit_offset.to_le_bytes());
        buf.push(bit_length);
        buf.push(chan_and_qual);
        buf.extend_from_slice(&[0u8, 0u8, 0u8, 0u8]); // sample positions
        buf.extend_from_slice(&0u32.to_le_bytes()); // lower
        buf.extend_from_slice(&255u32.to_le_bytes()); // upper
    }

    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_mipmapped_ktx2_for_srgb_and_linear() {
        let rgba = vec![128u8; 8 * 8 * 4];
        let srgb_bytes = encode_rgba8_ktx2(8, 8, &rgba, MipFilter::ColorSrgb).unwrap();
        let reader = ktx2::Reader::new(&srgb_bytes).expect("valid srgb ktx2");
        let h = reader.header();
        assert_eq!(h.pixel_width, 8);
        assert_eq!(h.pixel_height, 8);
        assert_eq!(h.level_count, 4); // 8, 4, 2, 1
        assert_eq!(h.format, Some(ktx2::Format::R8G8B8A8_SRGB));
        let levels: Vec<&[u8]> = reader.levels().collect();
        assert_eq!(levels.len(), 4);
        assert_eq!(levels[0].len(), 8 * 8 * 4);
        assert_eq!(levels[1].len(), 4 * 4 * 4);
        assert_eq!(levels[2].len(), 2 * 2 * 4);
        assert_eq!(levels[3].len(), 1 * 1 * 4);

        let normal_rgba = vec![128, 128, 255, 255].repeat(4 * 4);
        let norm_bytes = encode_rgba8_ktx2(4, 4, &normal_rgba, MipFilter::NormalMap).unwrap();
        let norm_reader = ktx2::Reader::new(&norm_bytes).expect("valid normal ktx2");
        assert_eq!(norm_reader.header().format, Some(ktx2::Format::R8G8B8A8_UNORM));
        assert_eq!(norm_reader.header().level_count, 3);
    }

    #[test]
    fn level_index_and_payload_are_level0_to_smallest() {
        let mut rgba = vec![0u8; 4 * 4 * 4];
        for (index, pixel) in rgba.chunks_exact_mut(4).enumerate() {
            let value = (index * 17) as u8;
            pixel.copy_from_slice(&[value, 255 - value, value / 2, 255]);
        }
        let bytes = encode_rgba8_ktx2(4, 4, &rgba, MipFilter::LinearData).unwrap();
        let reader = ktx2::Reader::new(&bytes).expect("valid ktx2");
        assert_eq!(reader.header().level_count, 3);
        let levels: Vec<&[u8]> = reader.levels().collect();
        assert_eq!(levels[0], &rgba[..], "level 0 payload must be the original image");
        assert_eq!(levels[1].len(), 2 * 2 * 4);
        assert_eq!(levels[2].len(), 4);
        // 2x2 top-left mip averages the four corner pixels of level 0.
        let expected0 = ((rgba[0] as u32 + rgba[4] as u32 + rgba[16] as u32 + rgba[20] as u32 + 2) / 4) as u8;
        assert_eq!(levels[1][0], expected0);
    }

    #[test]
    fn integer_mip_count_matches_chain_for_non_power_of_two_sizes() {
        assert_eq!(mip_level_count(8, 8).unwrap(), 4);
        assert_eq!(mip_level_count(8, 5).unwrap(), 4);
        assert_eq!(mip_level_count(5, 5).unwrap(), 3);
        assert_eq!(mip_level_count(4, 1).unwrap(), 3);
        assert_eq!(mip_level_count(1, 2).unwrap(), 2);
        assert_eq!(mip_level_count(1, 1).unwrap(), 1);
        assert!(mip_level_count(0, 4).is_err());
        let rgba = vec![200u8; 5 * 3 * 4];
        let mips = generate_mip_chain(5, 3, &rgba, MipFilter::ColorSrgb).unwrap();
        assert_eq!(mips.len() as u32, mip_level_count(5, 3).unwrap());
        assert_eq!(
            (mips.last().unwrap().0, mips.last().unwrap().1),
            (1, 1)
        );
    }
}
