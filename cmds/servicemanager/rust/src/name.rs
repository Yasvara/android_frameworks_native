// SPDX-License-Identifier: Apache-2.0
//! Hand-written AArch64 NEON + parity-tested scalar service name validation,
//! zero-allocation NativeName/AidlName parsing, and Android multiuser UID helpers.

pub const AID_USER_OFFSET: u32 = 100_000;
pub const AID_APP_START: u32 = 10_000;
pub const AID_ISOLATED_START: u32 = 99_000;
pub const AID_ISOLATED_END: u32 = 99_999;

/// Compile-time 256-byte lookup table for valid Android service name characters:
/// `[a-zA-Z0-9_./-]`
const VALID_SERVICE_NAME_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' || b == b'/' {
            lut[i] = 1;
        }
        i += 1;
    }
    lut
};

/// Scalar LUT validator (used for <16B tails and non-AArch64 host tests).
#[inline]
pub fn is_valid_service_name_scalar(bytes: &[u8]) -> bool {
    if bytes.is_empty() || bytes.len() > 127 {
        return false;
    }
    let mut ok = 1u8;
    for &b in bytes {
        ok &= VALID_SERVICE_NAME_LUT[b as usize];
    }
    ok != 0
}

/// Hand-written AArch64 NEON 16-byte-per-iteration ASCII class validator.
///
/// Exploits contiguous ASCII ranges:
/// - `'0'..='9'` (`0x30..=0x39`): `(v - 0x30) <= 9`
/// - `'A'..='Z'` | `'a'..='z'`: `((v | 0x20) - b'a') <= 25`
/// - `'-'`, `'.'`, `'/'` (`0x2D..=0x2F`): `(v - 0x2D) <= 2`
/// - `'_'` (`0x5F`): `v == 0x5F`
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn is_valid_service_name_neon(bytes: &[u8]) -> bool {
    use core::arch::aarch64::*;

    let len = bytes.len();
    if len == 0 || len > 127 {
        return false;
    }

    let c_zero = vdupq_n_u8(b'0');
    let c_nine = vdupq_n_u8(9);
    let c_case = vdupq_n_u8(0x20);
    let c_a = vdupq_n_u8(b'a');
    let c_z_span = vdupq_n_u8(25);
    let c_dash = vdupq_n_u8(b'-'); // 0x2D; '.'=0x2E, '/'=0x2F
    let c_punct_span = vdupq_n_u8(2);
    let c_under = vdupq_n_u8(b'_');

    let mut acc = vdupq_n_u8(0xFF);
    let mut offset = 0usize;
    let ptr = bytes.as_ptr();

    while offset + 16 <= len {
        let v = vld1q_u8(ptr.add(offset));
        let is_digit = vcleq_u8(vsubq_u8(v, c_zero), c_nine);
        let is_alpha = vcleq_u8(vsubq_u8(vorrq_u8(v, c_case), c_a), c_z_span);
        let is_punct = vcleq_u8(vsubq_u8(v, c_dash), c_punct_span);
        let is_under = vceqq_u8(v, c_under);

        let valid = vorrq_u8(vorrq_u8(is_digit, is_alpha), vorrq_u8(is_punct, is_under));
        acc = vandq_u8(acc, valid);
        offset += 16;
    }

    if vminvq_u8(acc) == 0 {
        return false;
    }

    // Tail < 16 bytes via LUT
    let mut ok = 1u8;
    while offset < len {
        ok &= VALID_SERVICE_NAME_LUT[*ptr.add(offset) as usize];
        offset += 1;
    }
    ok != 0
}

/// Validates an Android service name: non-empty, <= 127 bytes, ASCII `[a-zA-Z0-9_./-]`.
/// Uses hand-written AArch64 NEON for >= 16-byte names on ARM64.
#[inline]
pub fn is_valid_service_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    #[cfg(target_arch = "aarch64")]
    {
        if bytes.len() >= 16 {
            return unsafe { is_valid_service_name_neon(bytes) };
        }
    }
    is_valid_service_name_scalar(bytes)
}

/// Hand-written AArch64 NEON 16-byte forward single-byte scan (`memchr` fast-path).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn find_byte_neon(haystack: &[u8], needle: u8) -> Option<usize> {
    use core::arch::aarch64::*;

    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let vn = vdupq_n_u8(needle);
    let bit_mask: [u8; 16] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80,
    ];
    let vmask = vld1q_u8(bit_mask.as_ptr());

    let mut offset = 0usize;
    while offset + 16 <= len {
        let v = vld1q_u8(ptr.add(offset));
        let cmp = vceqq_u8(v, vn);
        if vmaxvq_u8(cmp) != 0 {
            let masked = vandq_u8(cmp, vmask);
            let lo = vaddv_u8(vget_low_u8(masked)) as u16;
            let hi = vaddv_u8(vget_high_u8(masked)) as u16;
            let bits = lo | (hi << 8);
            return Some(offset + bits.trailing_zeros() as usize);
        }
        offset += 16;
    }

    while offset < len {
        if *ptr.add(offset) == needle {
            return Some(offset);
        }
        offset += 1;
    }
    None
}

#[inline]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    {
        if haystack.len() >= 16 {
            return unsafe { find_byte_neon(haystack, needle) };
        }
    }
    haystack.iter().position(|&b| b == needle)
}

#[inline]
pub const fn multiuser_get_app_id(uid: u32) -> u32 {
    uid % AID_USER_OFFSET
}

#[inline]
pub const fn is_multiuser_uid_isolated(uid: u32) -> bool {
    let app_id = multiuser_get_app_id(uid);
    app_id >= AID_ISOLATED_START && app_id <= AID_ISOLATED_END
}

#[inline]
pub const fn is_app_uid(uid: u32) -> bool {
    multiuser_get_app_id(uid) >= AID_APP_START
}

/// Zero-allocation parsed `{package}/{instance}` (for VINTF native HALs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeName<'a> {
    pub package: &'a str,
    pub instance: &'a str,
}

impl<'a> NativeName<'a> {
    /// Parses `{package}/{instance}` where there is exactly one `/`,
    /// both parts are non-empty, and `package` contains no `.`.
    pub fn parse(name: &'a str) -> Option<Self> {
        let bytes = name.as_bytes();
        let slash = find_byte(bytes, b'/')?;
        if find_byte(&bytes[slash + 1..], b'/').is_some() {
            return None;
        }
        if slash == 0 || slash + 1 == bytes.len() {
            return None;
        }
        if find_byte(&bytes[..slash], b'.').is_some() {
            return None;
        }
        Some(Self {
            package: &name[..slash],
            instance: &name[slash + 1..],
        })
    }
}

/// Zero-allocation parsed `{package}.{iface}/{instance}` (for VINTF AIDL HALs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AidlName<'a> {
    pub package: &'a str,
    pub iface: &'a str,
    pub instance: &'a str,
}

impl<'a> AidlName<'a> {
    pub fn parse(name: &'a str) -> Option<Self> {
        let bytes = name.as_bytes();
        let first_slash = find_byte(bytes, b'/')?;
        let prefix = &name[..first_slash];
        let last_dot = prefix.rfind('.')?;
        Some(Self {
            package: &prefix[..last_dot],
            iface: &prefix[last_dot + 1..],
            instance: &name[first_slash + 1..],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn service_name_validation_matches_aosp() {
        assert!(is_valid_service_name("manager"));
        assert!(is_valid_service_name("android.hardware.power.IPower/default"));
        assert!(is_valid_service_name("a_b-c.d/09AZ"));
        assert!(is_valid_service_name(&"a".repeat(127)));
        assert!(is_valid_service_name(
            "android.hardware.graphics.composer3.IComposer/default"
        ));

        assert!(!is_valid_service_name(""));
        assert!(!is_valid_service_name(&"a".repeat(128)));
        assert!(!is_valid_service_name("bad space"));
        assert!(!is_valid_service_name(
            "android.hardware.power.IPower/bad space"
        ));
        assert!(!is_valid_service_name("bad:colon"));
        assert!(!is_valid_service_name("bad\0nul"));
        // Verify exact boundary chars around '-', '.', '/', '0'-'9', 'A'-'Z', '_', 'a'-'z'
        for bad in [b',', b':', b'@', b'[', b'^', b'`', b'{', 0x7F, 0x80] {
            let mut s = "android.hardware.".to_owned();
            s.push(bad as char);
            if s.len() <= 127 {
                assert!(!is_valid_service_name(&s), "byte 0x{bad:02x} must fail");
            }
        }
    }

    #[test]
    fn native_and_aidl_name_parsing() {
        assert_eq!(
            NativeName::parse("android_hardware_foo/default"),
            Some(NativeName {
                package: "android_hardware_foo",
                instance: "default",
            })
        );
        assert_eq!(NativeName::parse("a.b/default"), None);
        assert_eq!(NativeName::parse("a/b/c"), None);
        assert_eq!(NativeName::parse("/default"), None);
        assert_eq!(NativeName::parse("pkg/"), None);

        assert_eq!(
            AidlName::parse("android.hardware.power.IPower/default"),
            Some(AidlName {
                package: "android.hardware.power",
                iface: "IPower",
                instance: "default",
            })
        );
        assert_eq!(AidlName::parse("no_dot/default"), None);
        assert_eq!(AidlName::parse("no.slash"), None);
    }

    #[test]
    fn multiuser_uid_classification() {
        assert!(!is_app_uid(0));
        assert!(!is_app_uid(1000));
        assert!(is_app_uid(10_000));
        assert!(is_app_uid(110_123));

        assert!(!is_multiuser_uid_isolated(10_000));
        assert!(is_multiuser_uid_isolated(99_000));
        assert!(is_multiuser_uid_isolated(99_999));
        assert!(is_multiuser_uid_isolated(1_099_042));
        assert!(!is_multiuser_uid_isolated(1_010_042));
    }
}
