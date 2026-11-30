// SPDX-License-Identifier: MIT

//! OCP FP8 `E4M3` (E4M3FN) scalar encoding and `f32` conversions.

const E4M3_BIAS: i32 = 7;
const F32_BIAS: u32 = 127;
const E4M3_BIAS_U32: u32 = 7;
const BIAS_DIFF: u32 = F32_BIAS - E4M3_BIAS_U32;

const E4M3_MAX_FINITE: f32 = 448.0;
const E4M3_MIN_NORMAL: f32 = 0.015_625;
const E4M3_SUBNORMAL_INV_STEP: f32 = 512.0;

const F32_MANTISSA_BITS: u32 = 23;
const E4M3_MANTISSA_BITS: u32 = 3;
const DROPPED_MANTISSA_BITS: u32 = F32_MANTISSA_BITS - E4M3_MANTISSA_BITS;
const DROPPED_MANTISSA_MASK: u32 = (1 << DROPPED_MANTISSA_BITS) - 1;
const HALFWAY_BIT: u32 = 1 << (DROPPED_MANTISSA_BITS - 1);

/// OCP FP8 E4M3 (1 sign bit, 4 exponent bits with bias 7, 3 mantissa bits).
///
/// E4M3 has no infinity encoding; `0x7F` and `0xFF` represent `NaN`, and the
/// maximum finite magnitude is `448.0` (`0x7E` / `0xFE`).
///
/// Equality (`PartialEq` / `Eq`) compares raw bit patterns (`+0.0 != -0.0` and
/// `0x7F != 0xFF`). Use [`Self::is_nan`] to check for either `NaN` encoding.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fp8E4M3(pub u8);

impl Fp8E4M3 {
    pub const ZERO: Self = Self(0x00);
    pub const NEG_ZERO: Self = Self(0x80);
    pub const MAX: Self = Self(0x7E);
    pub const MIN: Self = Self(0xFE);
    pub const NAN: Self = Self(0x7F);

    /// Returns `true` if this value is either E4M3 `NaN` encoding (`0x7F` or `0xFF`).
    #[must_use]
    pub const fn is_nan(self) -> bool {
        (self.0 & 0x7F) == 0x7F
    }

    /// Decodes this E4M3 value to `f32` (lossless for all 254 finite encodings).
    #[must_use]
    pub fn to_f32(self) -> f32 {
        let s = (self.0 >> 7) & 0x1;
        let e = (self.0 >> 3) & 0xF;
        let m = self.0 & 0x7;

        if self.is_nan() {
            return f32::NAN;
        }

        let sign = if s == 1 { -1.0 } else { 1.0 };

        if e == 0 {
            sign * f32::from(m) / E4M3_SUBNORMAL_INV_STEP
        } else {
            let exp = i32::from(e) - E4M3_BIAS;
            let mant = 1.0 + f32::from(m) / 8.0;
            sign * mant * 2.0f32.powi(exp)
        }
    }

    /// Encodes an `f32` to E4M3 using round-to-nearest-even and finite
    /// saturation (`|val| >= 448.0` and `±Inf` clamp to `±448.0`, matching
    /// NVIDIA `__NV_SATFINITE` / PTX `cvt.rn.satfinite.e4m3x2.f32`).
    #[must_use]
    pub fn from_f32(val: f32) -> Self {
        if val.is_nan() {
            return Self::NAN;
        }
        let abs = val.abs();
        let bits = val.to_bits();
        let s = u8::try_from(bits >> 31).unwrap_or(0);

        // Overflow (saturate finite values and infinities to ±MAX).
        if abs >= E4M3_MAX_FINITE {
            return Self((s << 7) | 0x7E);
        }

        // Subnormals and underflow to signed zero.
        if abs < E4M3_MIN_NORMAL {
            // `abs` is in [0.0, 2^-6), so `abs * 512.0` is in [0.0, 8.0) and
            // its rounded integer fits in 0..=8 without sign loss or truncation.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let m = (abs * E4M3_SUBNORMAL_INV_STEP).round_ties_even() as u8;
            return if m >= 8 {
                Self((s << 7) | (1 << 3))
            } else {
                Self((s << 7) | m)
            };
        }

        // Here `abs` is in [2^-6, 448.0), so `exp_f32` is in 121..=135 and
        // `exp_f32 - BIAS_DIFF` is in 1..=15.
        let exp_f32 = (bits >> 23) & 0xFF;
        let mant_f32 = bits & 0x7F_FFFF;

        let mut e = u8::try_from(exp_f32 - BIAS_DIFF).unwrap_or(0);
        let mut m = u8::try_from(mant_f32 >> DROPPED_MANTISSA_BITS).unwrap_or(0);

        let rem = mant_f32 & DROPPED_MANTISSA_MASK;

        if rem > HALFWAY_BIT || (rem == HALFWAY_BIT && (m & 1) == 1) {
            m += 1;
            if m == 8 {
                m = 0;
                e += 1;
            }
        }

        Self((s << 7) | (e << 3) | m)
    }
}

impl From<Fp8E4M3> for f32 {
    fn from(val: Fp8E4M3) -> Self {
        val.to_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_and_special_values() {
        assert_eq!(Fp8E4M3::ZERO.to_f32().to_bits(), 0.0f32.to_bits());
        assert_eq!(Fp8E4M3::from_f32(0.0), Fp8E4M3::ZERO);

        assert_eq!(Fp8E4M3::NEG_ZERO.to_f32().to_bits(), (-0.0f32).to_bits());
        assert_eq!(Fp8E4M3::from_f32(-0.0), Fp8E4M3::NEG_ZERO);

        assert_eq!(Fp8E4M3::MAX.to_f32().to_bits(), 448.0f32.to_bits());
        assert_eq!(Fp8E4M3::from_f32(448.0), Fp8E4M3::MAX);

        assert_eq!(Fp8E4M3::MIN.to_f32().to_bits(), (-448.0f32).to_bits());
        assert_eq!(Fp8E4M3::from_f32(-448.0), Fp8E4M3::MIN);

        assert!(Fp8E4M3::NAN.is_nan());
        assert!(Fp8E4M3(0xFF).is_nan());
        assert!(!Fp8E4M3::MAX.is_nan());
        assert!(Fp8E4M3::NAN.to_f32().is_nan());
        assert!(Fp8E4M3(0xFF).to_f32().is_nan());
        assert_eq!(Fp8E4M3::from_f32(f32::NAN), Fp8E4M3::NAN);
    }

    #[test]
    fn overflow_saturates() {
        assert_eq!(Fp8E4M3::from_f32(500.0), Fp8E4M3::MAX);
        assert_eq!(Fp8E4M3::from_f32(-500.0), Fp8E4M3::MIN);
        assert_eq!(Fp8E4M3::from_f32(f32::INFINITY), Fp8E4M3::MAX);
        assert_eq!(Fp8E4M3::from_f32(f32::NEG_INFINITY), Fp8E4M3::MIN);
        // Values just below 448.0 round to MAX, never spilling into 0x7F NaN.
        assert_eq!(Fp8E4M3::from_f32(447.9), Fp8E4M3::MAX);
        assert_eq!(Fp8E4M3::from_f32(-447.9), Fp8E4M3::MIN);
    }

    #[test]
    fn subnormals_and_underflow() {
        let step = 1.0 / E4M3_SUBNORMAL_INV_STEP; // 2^-9
        assert_eq!(Fp8E4M3(0x01).to_f32().to_bits(), step.to_bits());
        assert_eq!(Fp8E4M3::from_f32(step), Fp8E4M3(0x01));
        assert_eq!(Fp8E4M3::from_f32(-step), Fp8E4M3(0x81));

        assert_eq!(Fp8E4M3::from_f32(step * 0.25), Fp8E4M3::ZERO);
        assert_eq!(Fp8E4M3::from_f32(-step * 0.25), Fp8E4M3::NEG_ZERO);

        // Subnormal round-to-nearest-even ties, including carry to smallest normal (0x08).
        assert_eq!(Fp8E4M3::from_f32(0.5 * step), Fp8E4M3::ZERO);
        assert_eq!(Fp8E4M3::from_f32(1.5 * step), Fp8E4M3(0x02));
        assert_eq!(Fp8E4M3::from_f32(7.5 * step), Fp8E4M3(0x08));
        assert_eq!(Fp8E4M3::from_f32(-7.5 * step), Fp8E4M3(0x88));
    }

    #[test]
    fn round_to_nearest_even_ties() {
        // 1.5 -> sign=0, exp=7 (0b0111), mant=4 (0b100, even) -> 0x3C.
        assert_eq!(Fp8E4M3::from_f32(1.5), Fp8E4M3(0x3C));
        // Exact tie at 1.5625 (1.5 + 0.0625) stays at even mantissa 4 -> 0x3C.
        assert_eq!(Fp8E4M3::from_f32(1.5625), Fp8E4M3(0x3C));
        // Just above the tie rounds up to 1.625 (mant=5 -> 0x3D).
        assert_eq!(Fp8E4M3::from_f32(1.5625 + f32::EPSILON), Fp8E4M3(0x3D));

        // Exact tie at 1.6875 (between 1.625 [odd mant=5] and 1.75 [even mant=6]) rounds up.
        assert_eq!(Fp8E4M3::from_f32(1.6875), Fp8E4M3(0x3E));
        assert_eq!(Fp8E4M3::from_f32(-1.6875), Fp8E4M3(0xBE));

        // Exact tie at 1.9375 (between 1.875 [mant=7] and 2.0 [mant=0, exp+1]) carries exponent.
        assert_eq!(Fp8E4M3::from_f32(1.9375), Fp8E4M3(0x40));

        // Exact tie at 432.0 (between 416.0 [0x7D, odd] and 448.0 [0x7E, even]) rounds to MAX.
        assert_eq!(Fp8E4M3::from_f32(432.0), Fp8E4M3::MAX);
    }

    #[test]
    fn all_256_bytes_roundtrip_monotonic_and_symmetric() {
        let mut prev = -1.0f32;
        for raw in 0u8..=0x7Eu8 {
            let pos = Fp8E4M3(raw);
            let neg = Fp8E4M3(raw | 0x80);
            let f_pos = pos.to_f32();
            let f_neg = neg.to_f32();

            assert!(f_pos.is_finite(), "expected finite f32 for {raw:#04x}");
            assert!(f_pos > prev, "expected strict increase at {raw:#04x}");
            assert_eq!(f_neg.to_bits(), (-f_pos).to_bits());

            // Exact bit-for-bit round-trip for every finite E4M3 value (including ±0.0).
            assert_eq!(
                Fp8E4M3::from_f32(f_pos),
                pos,
                "roundtrip failed for {raw:#04x}"
            );
            assert_eq!(
                Fp8E4M3::from_f32(f_neg),
                neg,
                "roundtrip failed for {:#04x}",
                raw | 0x80
            );
            prev = f_pos;
        }

        assert!(Fp8E4M3(0x7F).to_f32().is_nan());
        assert!(Fp8E4M3(0xFF).to_f32().is_nan());
    }
}
