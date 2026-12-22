// SPDX-License-Identifier: Apache-2.0
//! Fast hardware-CRC32C (ARMv9.2 via `yasvara_hw`) / FxHash map hasher for
//! O(1) service registry and SELinux label cache lookups.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Clone, Copy, Default)]
pub struct FastBuildHasher;

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher { state: 0 }
    }
}

pub struct FastHasher {
    state: u64,
}

impl FastHasher {
    #[inline]
    fn mix_u64(&mut self, v: u64) {
        self.state = (self.state.rotate_left(5) ^ v).wrapping_mul(FX_K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state ^ (self.state >> 32)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        #[cfg(feature = "yasvara_hw")]
        {
            let lo = yasvara_hw::simd::crc32c_hw(self.state as u32, bytes) as u64;
            let hi = yasvara_hw::simd::crc32c_hw((self.state >> 32) as u32 ^ 0x9e37_79b9, bytes)
                as u64;
            self.mix_u64(lo | (hi << 32));
            return;
        }

        #[cfg(not(feature = "yasvara_hw"))]
        {
            let mut chunks = bytes.chunks_exact(8);
            for chunk in &mut chunks {
                let v = u64::from_ne_bytes(chunk.try_into().unwrap());
                self.mix_u64(v);
            }
            let rem = chunks.remainder();
            if !rem.is_empty() {
                let mut tail = 0u64;
                for (i, &b) in rem.iter().enumerate() {
                    tail |= (b as u64) << (i * 8);
                }
                self.mix_u64(tail ^ ((rem.len() as u64) << 56));
            }
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix_u64(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix_u64(i);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix_u64(i as u64);
    }
}

pub type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;

#[inline]
pub fn fast_map_with_capacity<K, V>(cap: usize) -> FastMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, FastBuildHasher)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_map_basic_insert_lookup() {
        let mut m: FastMap<String, u32> = fast_map_with_capacity(16);
        for i in 0..64u32 {
            m.insert(format!("android.hardware.power.IPower/default_{i}"), i);
        }
        for i in 0..64u32 {
            assert_eq!(
                m.get(&format!("android.hardware.power.IPower/default_{i}")),
                Some(&i)
            );
        }
        assert_eq!(m.get("nonexistent"), None);
    }
}
