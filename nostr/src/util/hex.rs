// Distributed under the MIT software license

//! Lowercase hex encoding and strict hex decoding: NEON, AVX2 and SSE2, with a scalar fallback.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::error::{Error, ErrorKind};

const DIGITS: &[u8; 16] = b"0123456789abcdef";

/// The value of each ASCII hex digit, `0xff` for every other byte.
const NIBBLES: [u8; 256] = {
    let mut table = [0xff; 256];
    let mut value: u8 = 0;
    while value < 16 {
        let digit: u8 = DIGITS[value as usize];
        table[digit as usize] = value;
        table[digit.to_ascii_uppercase() as usize] = value;
        value += 1;
    }
    table
};

/// Encode `src` as lowercase hex into `dst`.
///
/// # Panics
///
/// If `dst` isn't exactly twice as long as `src`.
#[inline]
pub fn encode_into(src: &[u8], dst: &mut [u8]) {
    assert_eq!(dst.len(), src.len() * 2, "hex output length");
    let done: usize = simd::encode(src, dst);
    encode_scalar(&src[done..], &mut dst[done * 2..]);
}

/// Encode `src` as a lowercase hex string.
#[inline]
pub fn encode(src: &[u8]) -> String {
    let mut dst: Vec<u8> = vec![0; src.len() * 2];
    encode_into(src, &mut dst);
    // SAFETY: every byte written is an ASCII hex digit
    unsafe { String::from_utf8_unchecked(dst) }
}

/// Decode `src` into `dst`. Either case is accepted.
///
/// Fails unless `src` is all hex digits and exactly twice as long as `dst`. The contents of `dst`
/// are unspecified after an error.
#[inline]
pub fn decode_into(src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    if src.len() != dst.len() * 2 {
        return Err(Error::with_static_message(
            ErrorKind::Malformed,
            "invalid hex length",
        ));
    }

    simd::decode(src, dst)
        .and_then(|done| decode_scalar(&src[done * 2..], &mut dst[done..]))
        .ok_or_else(|| Error::with_static_message(ErrorKind::Malformed, "invalid hex character"))
}

/// Decode a hex string of any even length.
#[inline]
pub fn decode(src: &[u8]) -> Result<Vec<u8>, Error> {
    let mut dst: Vec<u8> = vec![0; src.len() / 2];
    decode_into(src, &mut dst)?;
    Ok(dst)
}

#[inline]
fn encode_scalar(src: &[u8], dst: &mut [u8]) {
    for (byte, pair) in src.iter().zip(dst.chunks_exact_mut(2)) {
        pair[0] = DIGITS[usize::from(byte >> 4)];
        pair[1] = DIGITS[usize::from(byte & 0x0f)];
    }
}

#[inline]
fn decode_scalar(src: &[u8], dst: &mut [u8]) -> Option<()> {
    let mut seen: u8 = 0;
    for (pair, byte) in src.chunks_exact(2).zip(dst.iter_mut()) {
        let high: u8 = NIBBLES[usize::from(pair[0])];
        let low: u8 = NIBBLES[usize::from(pair[1])];
        seen |= high | low;
        *byte = (high << 4) | low;
    }
    (seen < 16).then_some(())
}

// Each `simd` backend handles the whole chunks it can and returns how many bytes of the binary
// side it covered. The scalar code finishes the rest.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod simd {
    use core::arch::aarch64::*;

    use super::DIGITS;

    #[inline]
    pub(super) fn encode(src: &[u8], dst: &mut [u8]) -> usize {
        // SAFETY: NEON is enabled for this target, and each load and store stays in its chunk
        unsafe {
            let digits: uint8x16_t = vld1q_u8(DIGITS.as_ptr());
            for (bytes, hex) in src.chunks_exact(16).zip(dst.chunks_exact_mut(32)) {
                let input: uint8x16_t = vld1q_u8(bytes.as_ptr());
                let high: uint8x16_t = vqtbl1q_u8(digits, vshrq_n_u8::<4>(input));
                let low: uint8x16_t = vqtbl1q_u8(digits, vandq_u8(input, vdupq_n_u8(0x0f)));
                vst1q_u8(hex.as_mut_ptr(), vzip1q_u8(high, low));
                vst1q_u8(hex.as_mut_ptr().add(16), vzip2q_u8(high, low));
            }
        }
        src.len() / 16 * 16
    }

    #[inline]
    pub(super) fn decode(src: &[u8], dst: &mut [u8]) -> Option<usize> {
        let done: usize = dst.len() / 16 * 16;
        // SAFETY: NEON is enabled for this target, and each load and store stays in its chunk
        unsafe {
            let mut valid: uint8x16_t = vdupq_n_u8(0xff);
            for (hex, bytes) in src.chunks_exact(32).zip(dst.chunks_exact_mut(16)) {
                let first: uint8x16_t = vld1q_u8(hex.as_ptr());
                let second: uint8x16_t = vld1q_u8(hex.as_ptr().add(16));
                valid = vandq_u8(valid, vandq_u8(is_hex(first), is_hex(second)));

                let (first, second) = (nibbles(first), nibbles(second));
                let high: uint8x16_t = vuzp1q_u8(first, second);
                let low: uint8x16_t = vuzp2q_u8(first, second);
                vst1q_u8(bytes.as_mut_ptr(), vsliq_n_u8::<4>(low, high));
            }
            (vminvq_u8(valid) == 0xff).then_some(done)
        }
    }

    /// `0xff` in each lane holding an ASCII hex digit.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn is_hex(chars: uint8x16_t) -> uint8x16_t {
        // SAFETY: the caller enables the feature, and nothing here touches memory
        unsafe {
            let digit: uint8x16_t = vsubq_u8(chars, vdupq_n_u8(b'0'));
            let letter: uint8x16_t = vsubq_u8(vorrq_u8(chars, vdupq_n_u8(0x20)), vdupq_n_u8(b'a'));
            vorrq_u8(
                vcleq_u8(digit, vdupq_n_u8(9)),
                vcleq_u8(letter, vdupq_n_u8(5)),
            )
        }
    }

    /// Low four bits, plus 9 for letters (the only hex digits with bit 6 set).
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn nibbles(chars: uint8x16_t) -> uint8x16_t {
        // SAFETY: the caller enables the feature, and nothing here touches memory
        unsafe {
            let letter: uint8x16_t = vtstq_u8(chars, vdupq_n_u8(0x40));
            vaddq_u8(
                vandq_u8(chars, vdupq_n_u8(0x0f)),
                vandq_u8(letter, vdupq_n_u8(9)),
            )
        }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
mod simd {
    use super::DIGITS;

    /// Both digits of every byte, so the leftovers take one load and one store each.
    const PAIRS: [[u8; 2]; 256] = {
        let mut table = [[0; 2]; 256];
        let mut byte: usize = 0;
        while byte < 256 {
            table[byte] = [DIGITS[byte >> 4], DIGITS[byte & 0x0f]];
            byte += 1;
        }
        table
    };

    #[inline]
    pub(super) fn encode(src: &[u8], dst: &mut [u8]) -> usize {
        if src.len() >= 16 && has_avx2() {
            // SAFETY: AVX2 was just detected, and the lengths are as it requires
            unsafe { avx2::encode(src, dst) };
        } else {
            let done: usize = sse2::encode(src, dst);
            for (byte, pair) in src[done..].iter().zip(dst[done * 2..].chunks_exact_mut(2)) {
                pair.copy_from_slice(&PAIRS[usize::from(*byte)]);
            }
        }
        src.len()
    }

    #[inline]
    pub(super) fn decode(src: &[u8], dst: &mut [u8]) -> Option<usize> {
        let mut done: usize = 0;
        if dst.len() >= 32 && has_avx2() {
            // SAFETY: AVX2 was just detected
            done = unsafe { avx2::decode(src, dst) }?;
        }
        Some(done + sse2::decode(&src[done * 2..], &mut dst[done..])?)
    }

    #[cfg(feature = "std")]
    #[inline]
    fn has_avx2() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    #[cfg(not(feature = "std"))]
    #[inline]
    fn has_avx2() -> bool {
        cfg!(target_feature = "avx2")
    }

    pub(super) mod sse2 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;

        #[inline]
        pub(crate) fn encode(src: &[u8], dst: &mut [u8]) -> usize {
            // SAFETY: SSE2 is enabled for this target, and each load and store stays in its chunk
            unsafe {
                for (bytes, hex) in src.chunks_exact(16).zip(dst.chunks_exact_mut(32)) {
                    let input: __m128i = _mm_loadu_si128(bytes.as_ptr().cast());
                    let mask: __m128i = _mm_set1_epi8(0x0f);
                    let high: __m128i = ascii(_mm_and_si128(_mm_srli_epi16::<4>(input), mask));
                    let low: __m128i = ascii(_mm_and_si128(input, mask));
                    let out: *mut __m128i = hex.as_mut_ptr().cast();
                    _mm_storeu_si128(out, _mm_unpacklo_epi8(high, low));
                    _mm_storeu_si128(out.add(1), _mm_unpackhi_epi8(high, low));
                }
            }
            src.len() / 16 * 16
        }

        #[inline]
        pub(crate) fn decode(src: &[u8], dst: &mut [u8]) -> Option<usize> {
            let done: usize = dst.len() / 16 * 16;
            // SAFETY: SSE2 is enabled for this target, and each load and store stays in its chunk
            unsafe {
                let mut valid: __m128i = _mm_set1_epi8(-1);
                for (hex, bytes) in src.chunks_exact(32).zip(dst.chunks_exact_mut(16)) {
                    let first: __m128i = _mm_loadu_si128(hex.as_ptr().cast());
                    let second: __m128i = _mm_loadu_si128(hex.as_ptr().add(16).cast());
                    valid = _mm_and_si128(valid, _mm_and_si128(is_hex(first), is_hex(second)));
                    let packed: __m128i = _mm_packus_epi16(pairs(first), pairs(second));
                    _mm_storeu_si128(bytes.as_mut_ptr().cast(), packed);
                }
                (_mm_movemask_epi8(valid) == 0xffff).then_some(done)
            }
        }

        /// Nibbles to their ASCII digits.
        #[inline]
        #[target_feature(enable = "sse2")]
        unsafe fn ascii(nibbles: __m128i) -> __m128i {
            // SAFETY: the caller enables the feature, and nothing here touches memory
            unsafe {
                let letter: __m128i = _mm_cmpgt_epi8(nibbles, _mm_set1_epi8(9));
                let digit: __m128i = _mm_add_epi8(nibbles, _mm_set1_epi8(b'0' as i8));
                _mm_add_epi8(
                    digit,
                    _mm_and_si128(letter, _mm_set1_epi8((b'a' - b'0' - 10) as i8)),
                )
            }
        }

        /// `0xff` in each lane holding an ASCII hex digit.
        #[inline]
        #[target_feature(enable = "sse2")]
        unsafe fn is_hex(chars: __m128i) -> __m128i {
            // SAFETY: the caller enables the feature, and nothing here touches memory
            unsafe {
                let digit: __m128i = _mm_sub_epi8(chars, _mm_set1_epi8(b'0' as i8));
                let letter: __m128i = _mm_sub_epi8(
                    _mm_or_si128(chars, _mm_set1_epi8(0x20)),
                    _mm_set1_epi8(b'a' as i8),
                );
                _mm_or_si128(
                    _mm_cmpeq_epi8(_mm_min_epu8(digit, _mm_set1_epi8(9)), digit),
                    _mm_cmpeq_epi8(_mm_min_epu8(letter, _mm_set1_epi8(5)), letter),
                )
            }
        }

        /// Sixteen digits to eight bytes, one in the low half of each 16-bit lane.
        #[inline]
        #[target_feature(enable = "sse2")]
        unsafe fn pairs(chars: __m128i) -> __m128i {
            // SAFETY: the caller enables the feature, and nothing here touches memory
            unsafe {
                // Low four bits, plus 9 for letters (the only hex digits with bit 6 set)
                let bit6: __m128i = _mm_set1_epi8(0x40);
                let letter: __m128i = _mm_cmpeq_epi8(_mm_and_si128(chars, bit6), bit6);
                let nibbles: __m128i = _mm_add_epi8(
                    _mm_and_si128(chars, _mm_set1_epi8(0x0f)),
                    _mm_and_si128(letter, _mm_set1_epi8(9)),
                );
                let high: __m128i =
                    _mm_and_si128(_mm_slli_epi16::<4>(nibbles), _mm_set1_epi16(0x00f0));
                _mm_or_si128(high, _mm_srli_epi16::<8>(nibbles))
            }
        }
    }

    pub(super) mod avx2 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;

        use super::super::DIGITS;

        /// Encode all of `src`. Where it isn't a whole number of blocks, the last block overlaps
        /// the one before it, so there is no scalar tail.
        ///
        /// # Safety
        ///
        /// AVX2 is available, `src` holds at least 16 bytes and `dst` twice as many as `src`.
        #[target_feature(enable = "avx2")]
        pub(crate) unsafe fn encode(src: &[u8], dst: &mut [u8]) {
            let len: usize = src.len();
            let input: *const u8 = src.as_ptr();
            let output: *mut u8 = dst.as_mut_ptr();
            // SAFETY: every block starts at least its own length before the end
            unsafe {
                let digits: __m256i =
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(DIGITS.as_ptr().cast()));
                if len < 32 {
                    encode_16(digits, input, output);
                    if len > 16 {
                        encode_16(digits, input.add(len - 16), output.add((len - 16) * 2));
                    }
                    return;
                }

                let last: usize = len - 32;
                let mut from: usize = 0;
                // On long inputs, stores that don't straddle cache lines repay an extra block
                if len >= 4096 {
                    encode_32(digits, input, output);
                    from = (32 - (output as usize & 31)) / 2;
                }
                loop {
                    encode_32(digits, input.add(from), output.add(from * 2));
                    if from == last {
                        break;
                    }
                    from = (from + 32).min(last);
                }
            }
        }

        /// Sixteen bytes to thirty-two digits, with a single shuffle.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn encode_16(digits: __m256i, input: *const u8, output: *mut u8) {
            // SAFETY: the caller has 16 bytes at `input` and room for 32 at `output`
            unsafe {
                // Each byte in its own 16-bit lane, split into its two nibbles
                let bytes: __m256i = _mm256_cvtepu8_epi16(_mm_loadu_si128(input.cast()));
                let split: __m256i =
                    _mm256_or_si256(_mm256_srli_epi16::<4>(bytes), _mm256_slli_epi16::<8>(bytes));
                let nibbles: __m256i = _mm256_and_si256(split, _mm256_set1_epi8(0x0f));
                _mm256_storeu_si256(output.cast(), _mm256_shuffle_epi8(digits, nibbles));
            }
        }

        /// Thirty-two bytes to sixty-four digits.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn encode_32(digits: __m256i, input: *const u8, output: *mut u8) {
            // SAFETY: the caller has 32 bytes at `input` and room for 64 at `output`
            unsafe {
                let mask: __m256i = _mm256_set1_epi8(0x0f);
                // Unpacking works within 128-bit lanes, so the middle quarters swap first
                let bytes: __m256i =
                    _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_loadu_si256(input.cast()));
                let high: __m256i = _mm256_shuffle_epi8(
                    digits,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(bytes), mask),
                );
                let low: __m256i = _mm256_shuffle_epi8(digits, _mm256_and_si256(bytes, mask));
                let out: *mut __m256i = output.cast();
                _mm256_storeu_si256(out, _mm256_unpacklo_epi8(high, low));
                _mm256_storeu_si256(out.add(1), _mm256_unpackhi_epi8(high, low));
            }
        }

        #[target_feature(enable = "avx2")]
        pub(crate) unsafe fn decode(src: &[u8], dst: &mut [u8]) -> Option<usize> {
            let done: usize = dst.len() / 32 * 32;
            // SAFETY: each load and store stays in its chunk
            unsafe {
                let mut valid: __m256i = _mm256_set1_epi8(-1);
                for (hex, bytes) in src.chunks_exact(64).zip(dst.chunks_exact_mut(32)) {
                    let first: __m256i = _mm256_loadu_si256(hex.as_ptr().cast());
                    let second: __m256i = _mm256_loadu_si256(hex.as_ptr().add(32).cast());
                    valid =
                        _mm256_and_si256(valid, _mm256_and_si256(is_hex(first), is_hex(second)));
                    let packed: __m256i = _mm256_packus_epi16(pairs(first), pairs(second));
                    _mm256_storeu_si256(
                        bytes.as_mut_ptr().cast(),
                        _mm256_permute4x64_epi64::<0b11_01_10_00>(packed),
                    );
                }
                (_mm256_movemask_epi8(valid) == -1).then_some(done)
            }
        }

        /// `0xff` in each lane holding an ASCII hex digit.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn is_hex(chars: __m256i) -> __m256i {
            // SAFETY: the caller enables the feature, and nothing here touches memory
            unsafe {
                let digit: __m256i = _mm256_sub_epi8(chars, _mm256_set1_epi8(b'0' as i8));
                let letter: __m256i = _mm256_sub_epi8(
                    _mm256_or_si256(chars, _mm256_set1_epi8(0x20)),
                    _mm256_set1_epi8(b'a' as i8),
                );
                _mm256_or_si256(
                    _mm256_cmpeq_epi8(_mm256_min_epu8(digit, _mm256_set1_epi8(9)), digit),
                    _mm256_cmpeq_epi8(_mm256_min_epu8(letter, _mm256_set1_epi8(5)), letter),
                )
            }
        }

        /// Thirty-two digits to sixteen bytes, one in the low half of each 16-bit lane.
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn pairs(chars: __m256i) -> __m256i {
            // SAFETY: the caller enables the feature, and nothing here touches memory
            unsafe {
                // Low four bits, plus 9 for letters (the only hex digits with bit 6 set)
                let bit6: __m256i = _mm256_set1_epi8(0x40);
                let letter: __m256i = _mm256_cmpeq_epi8(_mm256_and_si256(chars, bit6), bit6);
                let nibbles: __m256i = _mm256_add_epi8(
                    _mm256_and_si256(chars, _mm256_set1_epi8(0x0f)),
                    _mm256_and_si256(letter, _mm256_set1_epi8(9)),
                );
                // Each digit pair becomes `first * 16 + second`
                _mm256_maddubs_epi16(nibbles, _mm256_set1_epi16(0x0110))
            }
        }
    }
}

#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    )
)))]
mod simd {
    #[inline]
    pub(super) fn encode(_src: &[u8], _dst: &mut [u8]) -> usize {
        0
    }

    #[inline]
    pub(super) fn decode(_src: &[u8], _dst: &mut [u8]) -> Option<usize> {
        Some(0)
    }
}

#[cfg(test)]
mod tests {
    use core::fmt::Write;

    use super::*;

    fn sample(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 151 + 7) as u8).collect()
    }

    fn reference(bytes: &[u8]) -> String {
        let mut hex: String = String::new();
        for byte in bytes {
            write!(hex, "{byte:02x}").unwrap();
        }
        hex
    }

    #[test]
    fn roundtrips_every_length() {
        // Covers every mix of 32-byte, 16-byte and scalar chunks
        for len in 0..200 {
            let bytes = sample(len);
            let hex = reference(&bytes);
            assert_eq!(encode(&bytes), hex, "encode {len}");
            assert_eq!(decode(hex.as_bytes()).unwrap(), bytes, "decode {len}");
            assert_eq!(
                decode(hex.to_uppercase().as_bytes()).unwrap(),
                bytes,
                "uppercase {len}"
            );
        }
    }

    #[test]
    fn encodes_at_any_alignment() {
        // Short inputs end in an overlapping block, long ones also realign after the first
        for len in [15, 16, 17, 31, 32, 33, 63, 65, 4095, 4096, 4097, 5000] {
            let bytes = sample(len);
            let hex = reference(&bytes);
            for offset in 0..33 {
                let mut buf = vec![b'.'; offset + len * 2 + 1];
                encode_into(&bytes, &mut buf[offset..offset + len * 2]);
                assert_eq!(
                    &buf[offset..offset + len * 2],
                    hex.as_bytes(),
                    "{len} at {offset}"
                );
                assert!(buf[..offset].iter().all(|&b| b == b'.'));
                assert_eq!(buf[offset + len * 2], b'.');
            }
        }
    }

    #[test]
    fn classifies_every_byte_value_in_every_position() {
        // 96 bytes and a tail: AVX2, SSE2 or NEON, and scalar all take part
        let valid: Vec<u8> = encode(&sample(117)).into_bytes();
        for position in 0..valid.len() {
            for byte in 0..=u8::MAX {
                let mut hex = valid.clone();
                hex[position] = byte;
                assert_eq!(
                    decode(&hex).is_ok(),
                    byte.is_ascii_hexdigit(),
                    "byte {byte:#04x} at {position}"
                );
            }
        }
    }

    #[test]
    fn rejects_wrong_lengths() {
        let mut dst = [0u8; 4];
        for src in ["", "0011", "001122", "0011223", "001122334", "0011223344"] {
            assert!(decode_into(src.as_bytes(), &mut dst).is_err(), "{src:?}");
        }
        assert!(decode_into(b"00112233", &mut dst).is_ok());
        assert_eq!(dst, [0x00, 0x11, 0x22, 0x33]);
        assert!(decode(b"abc").is_err());
    }

    #[test]
    #[should_panic(expected = "hex output length")]
    fn encode_into_requires_the_exact_length() {
        encode_into(&[1, 2], &mut [0u8; 5]);
    }

    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        target_feature = "sse2"
    ))]
    #[test]
    fn sse2_matches_without_avx2() {
        let bytes = sample(96);
        let hex = reference(&bytes);

        let mut encoded = vec![0u8; 192];
        assert_eq!(simd::sse2::encode(&bytes, &mut encoded), 96);
        assert_eq!(encoded, hex.as_bytes());

        let mut decoded = vec![0u8; 96];
        assert_eq!(simd::sse2::decode(hex.as_bytes(), &mut decoded), Some(96));
        assert_eq!(decoded, bytes);

        let mut bad = hex.into_bytes();
        bad[150] = b'g';
        assert_eq!(simd::sse2::decode(&bad, &mut decoded), None);
    }
}
