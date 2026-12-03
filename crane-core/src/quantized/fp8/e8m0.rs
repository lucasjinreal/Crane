// SPDX-License-Identifier: MIT

//! OCP MX `E8M0` shared block exponent (8 unsigned exponent bits, bias 127).

/// Unsigned 8-bit exponent-only scale factor used by OCP MX formats.
///
/// Values `0x00..=0xFE` encode exact powers of two `2^(raw - 127)` (spanning
/// `2^-127` through `2^127`, with no representation of zero). `0xFF` is `NaN`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct E8M0(pub u8);

impl E8M0 {
    pub const NAN: Self = Self(0xFF);
    pub const ONE: Self = Self(0x7F);

    /// Returns `true` if this scale is `E8M0::NAN` (`0xFF`).
    #[must_use]
    pub const fn is_nan(self) -> bool {
        self.0 == 0xFF
    }

    /// Decodes this E8M0 shared exponent to `f32`.
    #[must_use]
    pub fn to_f32(self) -> f32 {
        match self.0 {
            0xFF => f32::NAN,
            0x00 => f32::from_bits(0x0040_0000),
            bits => f32::from_bits(u32::from(bits) << 23),
        }
    }

    /// Encodes an unbiased power-of-two exponent `exp` into E8M0, saturating
    /// outside `-127..=127` to `0x00..=0xFE` (never returning `NaN`).
    #[must_use]
    pub fn from_unbiased_exp(exp: i32) -> Self {
        let pow = u8::try_from(exp.saturating_add(127).clamp(0, 254)).unwrap_or(0);
        Self(pow)
    }
}

impl From<E8M0> for f32 {
    fn from(val: E8M0) -> Self {
        val.to_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_and_boundary_values() {
        assert_eq!(E8M0::ONE.to_f32().to_bits(), 1.0f32.to_bits());
        assert_eq!(E8M0(0x7E).to_f32().to_bits(), 0.5f32.to_bits());
        assert_eq!(E8M0(0x80).to_f32().to_bits(), 2.0f32.to_bits());

        // 0x00 represents 2^-127 (an f32 subnormal, NOT zero).
        let min_scale = E8M0(0x00).to_f32();
        assert!(min_scale.is_subnormal());
        assert_eq!(min_scale.to_bits(), 2.0f32.powi(-127).to_bits());

        // 0x01 is the smallest normal f32 power of two (2^-126).
        let min_normal = E8M0(0x01).to_f32();
        assert!(min_normal.is_normal());
        assert_eq!(min_normal.to_bits(), 2.0f32.powi(-126).to_bits());

        // 0xFE is the largest finite E8M0 value (2^127).
        assert_eq!(E8M0(0xFE).to_f32().to_bits(), 2.0f32.powi(127).to_bits());

        // 0xFF is NaN, NOT +Inf.
        assert!(E8M0::NAN.to_f32().is_nan());
    }

    #[test]
    fn all_256_encodings_match_spec() {
        let mut prev = 0.0f32;
        for raw in 0u8..=254u8 {
            let val = E8M0(raw).to_f32();
            let expected = 2.0f32.powi(i32::from(raw) - 127);
            assert_eq!(
                val.to_bits(),
                expected.to_bits(),
                "mismatch for E8M0({raw:#04x})"
            );
            assert!(val > prev, "expected strict increase at {raw:#04x}");
            prev = val;
        }
        assert!(E8M0(0xFF).to_f32().is_nan());
    }

    #[test]
    fn from_unbiased_exp_roundtrip_and_clamping() {
        for exp in -127..=127 {
            let scale = E8M0::from_unbiased_exp(exp);
            assert_ne!(scale, E8M0::NAN);
            assert_eq!(
                scale.to_f32().to_bits(),
                2.0f32.powi(exp).to_bits(),
                "mismatch for exp={exp}"
            );
        }

        // Underflow clamps to 0x00 (2^-127).
        assert_eq!(E8M0::from_unbiased_exp(-128), E8M0(0x00));
        assert_eq!(E8M0::from_unbiased_exp(-200), E8M0(0x00));
        assert_eq!(E8M0::from_unbiased_exp(i32::MIN), E8M0(0x00));

        // Overflow clamps to 0xFE (2^127), never NaN (0xFF).
        assert_eq!(E8M0::from_unbiased_exp(128), E8M0(0xFE));
        assert_eq!(E8M0::from_unbiased_exp(200), E8M0(0xFE));
        assert_eq!(E8M0::from_unbiased_exp(i32::MAX), E8M0(0xFE));
    }
}
