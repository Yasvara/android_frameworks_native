//! Pure `#![no_std]` O(1) const-LUT implementations matching AOSP:
//! - `frameworks/native/libs/ui/PixelFormat.cpp`
//! - `frameworks/native/libs/ui/PublicFormat.cpp`

#[cfg(test)]
const PIXEL_FORMAT_UNKNOWN: i32 = 0;
#[cfg(test)]
const PIXEL_FORMAT_CUSTOM: i32 = -4;
#[cfg(test)]
const PIXEL_FORMAT_TRANSLUCENT: i32 = -3;
#[cfg(test)]
const PIXEL_FORMAT_TRANSPARENT: i32 = -2;
#[cfg(test)]
const PIXEL_FORMAT_OPAQUE: i32 = -1;
const PIXEL_FORMAT_RGBA_8888: i32 = 1;
const PIXEL_FORMAT_RGBX_8888: i32 = 2;
const PIXEL_FORMAT_RGB_888: i32 = 3;
const PIXEL_FORMAT_RGB_565: i32 = 4;
const PIXEL_FORMAT_BGRA_8888: i32 = 5;
const PIXEL_FORMAT_RGBA_5551: i32 = 6;
const PIXEL_FORMAT_RGBA_4444: i32 = 7;
const PIXEL_FORMAT_RGBA_FP16: i32 = 22;
const PIXEL_FORMAT_RGBA_1010102: i32 = 43;
const PIXEL_FORMAT_R_8: i32 = 0x38;
#[cfg(test)]
const PIXEL_FORMAT_R_16_UINT: i32 = 0x39;
#[cfg(test)]
const PIXEL_FORMAT_RG_1616_UINT: i32 = 0x3a;
#[cfg(test)]
const PIXEL_FORMAT_RGBA_10101010: i32 = 0x3b;
const PIXEL_FORMAT_BGRA_1010102: i32 = 0x43;
const PIXEL_FORMAT_BGRX_1010102: i32 = 0x44;

const HAL_PIXEL_FORMAT_RGBA_8888: i32 = 1;
const HAL_PIXEL_FORMAT_RGBX_8888: i32 = 2;
const HAL_PIXEL_FORMAT_RGB_888: i32 = 3;
const HAL_PIXEL_FORMAT_RGB_565: i32 = 4;
#[cfg(test)]
const HAL_PIXEL_FORMAT_BGRA_8888: i32 = 5;
const HAL_PIXEL_FORMAT_YCBCR_422_SP: i32 = 16;
const HAL_PIXEL_FORMAT_YCRCB_420_SP: i32 = 17;
const HAL_PIXEL_FORMAT_YCBCR_422_I: i32 = 20;
const HAL_PIXEL_FORMAT_RGBA_FP16: i32 = 22;
const HAL_PIXEL_FORMAT_RAW16: i32 = 32;
const HAL_PIXEL_FORMAT_BLOB: i32 = 33;
const HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED: i32 = 34;
const HAL_PIXEL_FORMAT_YCBCR_420_888: i32 = 35;
const HAL_PIXEL_FORMAT_RAW_OPAQUE: i32 = 36;
const HAL_PIXEL_FORMAT_RAW10: i32 = 37;
const HAL_PIXEL_FORMAT_RAW12: i32 = 38;
const HAL_PIXEL_FORMAT_RGBA_1010102: i32 = 43;
const AIDL_PIXEL_FORMAT_RAW14: i32 = 0x2C;
const HAL_PIXEL_FORMAT_YCBCR_P010: i32 = 54;
const HAL_PIXEL_FORMAT_Y8: i32 = 538_982_489;
const HAL_PIXEL_FORMAT_Y16: i32 = 540_422_489;
const HAL_PIXEL_FORMAT_YV12: i32 = 842_094_169;

const PUBLIC_FORMAT_UNKNOWN: i32 = 0x0;
#[cfg(test)]
const PUBLIC_FORMAT_RGBA_8888: i32 = 0x1;
#[cfg(test)]
const PUBLIC_FORMAT_RGBX_8888: i32 = 0x2;
#[cfg(test)]
const PUBLIC_FORMAT_RGB_888: i32 = 0x3;
#[cfg(test)]
const PUBLIC_FORMAT_RGB_565: i32 = 0x4;
const PUBLIC_FORMAT_NV16: i32 = 0x10;
const PUBLIC_FORMAT_NV21: i32 = 0x11;
const PUBLIC_FORMAT_YUY2: i32 = 0x14;
#[cfg(test)]
const PUBLIC_FORMAT_RGBA_FP16: i32 = 0x16;
const PUBLIC_FORMAT_RAW_SENSOR: i32 = 0x20;
const PUBLIC_FORMAT_PRIVATE: i32 = 0x22;
const PUBLIC_FORMAT_YUV_420_888: i32 = 0x23;
const PUBLIC_FORMAT_RAW_PRIVATE: i32 = 0x24;
const PUBLIC_FORMAT_RAW10: i32 = 0x25;
const PUBLIC_FORMAT_RAW12: i32 = 0x26;
#[cfg(test)]
const PUBLIC_FORMAT_RGBA_1010102: i32 = 0x2b;
#[cfg(test)]
const PUBLIC_FORMAT_RAW14: i32 = 0x2C;
#[cfg(test)]
const PUBLIC_FORMAT_YCBCR_P010: i32 = 0x36;
#[cfg(test)]
const PUBLIC_FORMAT_YCBCR_P210: i32 = 0x3c;
const PUBLIC_FORMAT_JPEG: i32 = 0x100;
const PUBLIC_FORMAT_DEPTH_POINT_CLOUD: i32 = 0x101;
const PUBLIC_FORMAT_RAW_DEPTH: i32 = 0x1002;
const PUBLIC_FORMAT_RAW_DEPTH10: i32 = 0x1003;
const PUBLIC_FORMAT_JPEG_R: i32 = 0x1005;
const PUBLIC_FORMAT_HEIC_ULTRAHDR: i32 = 0x1006;
const PUBLIC_FORMAT_YV12: i32 = 0x3231_5659;
#[cfg(test)]
const PUBLIC_FORMAT_Y8: i32 = 0x2020_3859;
const PUBLIC_FORMAT_Y16: i32 = 0x2036_3159;
const PUBLIC_FORMAT_DEPTH16: i32 = 0x4436_3159;
const PUBLIC_FORMAT_HEIC: i32 = 0x4845_4946;
const PUBLIC_FORMAT_DEPTH_JPEG: i32 = 0x6965_6963;

const DATASPACE_UNKNOWN: i32 = 0x0;
const DATASPACE_ARBITRARY: i32 = 0x1;
const DATASPACE_JFIF: i32 = (2 << 16) | (3 << 22) | (1 << 27);
const DATASPACE_DEPTH: i32 = 0x1000;
const DATASPACE_DYNAMIC_DEPTH: i32 = 0x1002;
const DATASPACE_HEIF: i32 = 0x1004;
const DATASPACE_JPEG_R: i32 = 0x1005;
const DATASPACE_HEIF_ULTRAHDR: i32 = 0x1006;

const BYTES_PER_PIXEL_LUT: [u8; (PIXEL_FORMAT_BGRX_1010102 as usize) + 1] = {
    let mut lut = [0u8; (PIXEL_FORMAT_BGRX_1010102 as usize) + 1];
    lut[PIXEL_FORMAT_RGBA_FP16 as usize] = 8;
    lut[PIXEL_FORMAT_RGBA_8888 as usize] = 4;
    lut[PIXEL_FORMAT_RGBX_8888 as usize] = 4;
    lut[PIXEL_FORMAT_BGRA_8888 as usize] = 4;
    lut[PIXEL_FORMAT_RGBA_1010102 as usize] = 4;
    lut[PIXEL_FORMAT_BGRA_1010102 as usize] = 4;
    lut[PIXEL_FORMAT_BGRX_1010102 as usize] = 4;
    lut[PIXEL_FORMAT_RGB_888 as usize] = 3;
    lut[PIXEL_FORMAT_RGB_565 as usize] = 2;
    lut[PIXEL_FORMAT_RGBA_5551 as usize] = 2;
    lut[PIXEL_FORMAT_RGBA_4444 as usize] = 2;
    lut[PIXEL_FORMAT_R_8 as usize] = 1;
    lut
};

const HAL_LOW_TO_PUBLIC_LUT: [i32; (HAL_PIXEL_FORMAT_YCBCR_P010 as usize) + 1] = {
    let mut lut = [PUBLIC_FORMAT_UNKNOWN; (HAL_PIXEL_FORMAT_YCBCR_P010 as usize) + 1];
    lut[HAL_PIXEL_FORMAT_RGBA_8888 as usize] = HAL_PIXEL_FORMAT_RGBA_8888;
    lut[HAL_PIXEL_FORMAT_RGBX_8888 as usize] = HAL_PIXEL_FORMAT_RGBX_8888;
    lut[HAL_PIXEL_FORMAT_RGB_888 as usize] = HAL_PIXEL_FORMAT_RGB_888;
    lut[HAL_PIXEL_FORMAT_RGB_565 as usize] = HAL_PIXEL_FORMAT_RGB_565;
    lut[HAL_PIXEL_FORMAT_YCBCR_422_SP as usize] = PUBLIC_FORMAT_NV16;
    lut[HAL_PIXEL_FORMAT_YCRCB_420_SP as usize] = PUBLIC_FORMAT_NV21;
    lut[HAL_PIXEL_FORMAT_YCBCR_422_I as usize] = PUBLIC_FORMAT_YUY2;
    lut[HAL_PIXEL_FORMAT_RGBA_FP16 as usize] = HAL_PIXEL_FORMAT_RGBA_FP16;
    lut[HAL_PIXEL_FORMAT_IMPLEMENTATION_DEFINED as usize] = PUBLIC_FORMAT_PRIVATE;
    lut[HAL_PIXEL_FORMAT_YCBCR_420_888 as usize] = HAL_PIXEL_FORMAT_YCBCR_420_888;
    lut[HAL_PIXEL_FORMAT_RAW_OPAQUE as usize] = PUBLIC_FORMAT_RAW_PRIVATE;
    lut[HAL_PIXEL_FORMAT_RAW12 as usize] = HAL_PIXEL_FORMAT_RAW12;
    lut[HAL_PIXEL_FORMAT_RGBA_1010102 as usize] = HAL_PIXEL_FORMAT_RGBA_1010102;
    lut[AIDL_PIXEL_FORMAT_RAW14 as usize] = AIDL_PIXEL_FORMAT_RAW14;
    lut[HAL_PIXEL_FORMAT_YCBCR_P010 as usize] = HAL_PIXEL_FORMAT_YCBCR_P010;
    lut
};

const BLOB_DATASPACE_LUT: [i32; ((DATASPACE_HEIF_ULTRAHDR - DATASPACE_DEPTH) as usize) + 1] = {
    let mut lut = [PUBLIC_FORMAT_JPEG; ((DATASPACE_HEIF_ULTRAHDR - DATASPACE_DEPTH) as usize) + 1];
    lut[(DATASPACE_DEPTH - DATASPACE_DEPTH) as usize] = PUBLIC_FORMAT_DEPTH_POINT_CLOUD;
    lut[(DATASPACE_DYNAMIC_DEPTH - DATASPACE_DEPTH) as usize] = PUBLIC_FORMAT_DEPTH_JPEG;
    lut[(DATASPACE_HEIF - DATASPACE_DEPTH) as usize] = PUBLIC_FORMAT_HEIC;
    lut[(DATASPACE_JPEG_R - DATASPACE_DEPTH) as usize] = PUBLIC_FORMAT_JPEG_R;
    lut[(DATASPACE_HEIF_ULTRAHDR - DATASPACE_DEPTH) as usize] = PUBLIC_FORMAT_HEIC_ULTRAHDR;
    lut
};

#[unsafe(no_mangle)]
pub extern "C" fn yasvara_ui_bytes_per_pixel(format: i32) -> isize {
    let idx = format as u32;
    if idx < BYTES_PER_PIXEL_LUT.len() as u32 {
        BYTES_PER_PIXEL_LUT[idx as usize] as isize
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn yasvara_ui_bits_per_pixel(format: i32) -> isize {
    yasvara_ui_bytes_per_pixel(format) << 3
}

#[unsafe(no_mangle)]
pub extern "C" fn yasvara_ui_public_to_hal_format(public_format: i32) -> i32 {
    match public_format {
        PUBLIC_FORMAT_JPEG
        | PUBLIC_FORMAT_DEPTH_POINT_CLOUD
        | PUBLIC_FORMAT_DEPTH_JPEG
        | PUBLIC_FORMAT_HEIC
        | PUBLIC_FORMAT_HEIC_ULTRAHDR
        | PUBLIC_FORMAT_JPEG_R => HAL_PIXEL_FORMAT_BLOB,
        PUBLIC_FORMAT_DEPTH16 => HAL_PIXEL_FORMAT_Y16,
        PUBLIC_FORMAT_RAW_SENSOR | PUBLIC_FORMAT_RAW_DEPTH => HAL_PIXEL_FORMAT_RAW16,
        PUBLIC_FORMAT_RAW_DEPTH10 => HAL_PIXEL_FORMAT_RAW10,
        _ => public_format,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn yasvara_ui_public_to_hal_dataspace(public_format: i32) -> i32 {
    match public_format {
        PUBLIC_FORMAT_JPEG
        | PUBLIC_FORMAT_YUV_420_888
        | PUBLIC_FORMAT_NV21
        | PUBLIC_FORMAT_YV12 => DATASPACE_JFIF,
        PUBLIC_FORMAT_DEPTH_POINT_CLOUD
        | PUBLIC_FORMAT_DEPTH16
        | PUBLIC_FORMAT_RAW_DEPTH
        | PUBLIC_FORMAT_RAW_DEPTH10 => DATASPACE_DEPTH,
        PUBLIC_FORMAT_RAW_SENSOR
        | PUBLIC_FORMAT_RAW_PRIVATE
        | PUBLIC_FORMAT_RAW10
        | PUBLIC_FORMAT_RAW12 => DATASPACE_ARBITRARY,
        PUBLIC_FORMAT_DEPTH_JPEG => DATASPACE_DYNAMIC_DEPTH,
        PUBLIC_FORMAT_HEIC => DATASPACE_HEIF,
        PUBLIC_FORMAT_HEIC_ULTRAHDR => DATASPACE_HEIF_ULTRAHDR,
        PUBLIC_FORMAT_JPEG_R => DATASPACE_JPEG_R,
        _ => DATASPACE_UNKNOWN,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn yasvara_ui_hal_to_public_format(hal_format: i32, hal_dataspace: i32) -> i32 {
    match hal_format {
        HAL_PIXEL_FORMAT_RAW10 => {
            if hal_dataspace == DATASPACE_DEPTH {
                PUBLIC_FORMAT_RAW_DEPTH10
            } else {
                PUBLIC_FORMAT_RAW10
            }
        }
        HAL_PIXEL_FORMAT_RAW16 => {
            if hal_dataspace == DATASPACE_DEPTH {
                PUBLIC_FORMAT_RAW_DEPTH
            } else {
                PUBLIC_FORMAT_RAW_SENSOR
            }
        }
        HAL_PIXEL_FORMAT_BLOB => {
            let offset = (hal_dataspace.wrapping_sub(DATASPACE_DEPTH)) as u32;
            if offset < BLOB_DATASPACE_LUT.len() as u32 {
                BLOB_DATASPACE_LUT[offset as usize]
            } else {
                PUBLIC_FORMAT_JPEG
            }
        }
        HAL_PIXEL_FORMAT_Y16 => {
            if hal_dataspace == DATASPACE_DEPTH {
                PUBLIC_FORMAT_DEPTH16
            } else {
                PUBLIC_FORMAT_Y16
            }
        }
        HAL_PIXEL_FORMAT_Y8 | HAL_PIXEL_FORMAT_YV12 => hal_format,
        _ => {
            let idx = hal_format as u32;
            if idx < HAL_LOW_TO_PUBLIC_LUT.len() as u32 {
                HAL_LOW_TO_PUBLIC_LUT[idx as usize]
            } else {
                PUBLIC_FORMAT_UNKNOWN
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bytes_and_bits_per_pixel_all_constants() {
        let cases: &[(i32, isize)] = &[
            (PIXEL_FORMAT_UNKNOWN, 0),
            (PIXEL_FORMAT_CUSTOM, 0),
            (PIXEL_FORMAT_TRANSLUCENT, 0),
            (PIXEL_FORMAT_TRANSPARENT, 0),
            (PIXEL_FORMAT_OPAQUE, 0),
            (PIXEL_FORMAT_RGBA_8888, 4),
            (PIXEL_FORMAT_RGBX_8888, 4),
            (PIXEL_FORMAT_RGB_888, 3),
            (PIXEL_FORMAT_RGB_565, 2),
            (PIXEL_FORMAT_BGRA_8888, 4),
            (PIXEL_FORMAT_RGBA_5551, 2),
            (PIXEL_FORMAT_RGBA_4444, 2),
            (PIXEL_FORMAT_RGBA_FP16, 8),
            (PIXEL_FORMAT_RGBA_1010102, 4),
            (PIXEL_FORMAT_R_8, 1),
            (PIXEL_FORMAT_R_16_UINT, 0),
            (PIXEL_FORMAT_RG_1616_UINT, 0),
            (PIXEL_FORMAT_RGBA_10101010, 0),
            (PIXEL_FORMAT_BGRA_1010102, 4),
            (PIXEL_FORMAT_BGRX_1010102, 4),
            (0x45, 0),
        ];
        for &(fmt, expected_bytes) in cases {
            assert_eq!(yasvara_ui_bytes_per_pixel(fmt), expected_bytes);
            assert_eq!(yasvara_ui_bits_per_pixel(fmt), expected_bytes * 8);
        }
    }

    #[test]
    fn test_public_and_hal_mappings() {
        assert_eq!(yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_JPEG), HAL_PIXEL_FORMAT_BLOB);
        assert_eq!(yasvara_ui_public_to_hal_dataspace(PUBLIC_FORMAT_JPEG), DATASPACE_JFIF);
        assert_eq!(
            yasvara_ui_hal_to_public_format(HAL_PIXEL_FORMAT_BLOB, DATASPACE_HEIF_ULTRAHDR),
            PUBLIC_FORMAT_HEIC_ULTRAHDR
        );
        assert_eq!(
            yasvara_ui_hal_to_public_format(HAL_PIXEL_FORMAT_BGRA_8888, DATASPACE_UNKNOWN),
            PUBLIC_FORMAT_UNKNOWN
        );
        assert_eq!(
            yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_YCBCR_P210),
            PUBLIC_FORMAT_YCBCR_P210
        );
        assert_eq!(
            yasvara_ui_hal_to_public_format(HAL_PIXEL_FORMAT_Y8, DATASPACE_UNKNOWN),
            PUBLIC_FORMAT_Y8
        );
        assert_eq!(
            yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_RGBA_8888),
            HAL_PIXEL_FORMAT_RGBA_8888
        );
        assert_eq!(
            yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_RGBX_8888),
            HAL_PIXEL_FORMAT_RGBX_8888
        );
        assert_eq!(
            yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_RGB_888),
            HAL_PIXEL_FORMAT_RGB_888
        );
        assert_eq!(
            yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_RGB_565),
            HAL_PIXEL_FORMAT_RGB_565
        );
        assert_eq!(
            yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_RGBA_FP16),
            HAL_PIXEL_FORMAT_RGBA_FP16
        );
        assert_eq!(
            yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_RGBA_1010102),
            HAL_PIXEL_FORMAT_RGBA_1010102
        );
        assert_eq!(
            yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_RAW14),
            AIDL_PIXEL_FORMAT_RAW14
        );
        assert_eq!(
            yasvara_ui_public_to_hal_format(PUBLIC_FORMAT_YCBCR_P010),
            HAL_PIXEL_FORMAT_YCBCR_P010
        );
    }
}
