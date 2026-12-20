//! Shared zero-dependency deterministic PRNG (`SplitMix64`, Knuth MMIX `DeterministicLcg64`),
//! strictly transitive NaN-safe IEEE-754 total-order comparators, 5-entity XML/SVG text
//! escaping, and clade-separation permutation Z-score engine.

use std::cmp::Ordering;

/// Strictly transitive ascending `f64` comparator that places `NaN` strictly last.
///
/// Safe for `slice::sort_by` / `slice::sort_unstable_by` under Rust 1.81+ strict-weak-ordering
/// checks and for `Iterator::min_by` so finite values always beat `NaN`.
#[inline]
pub fn cmp_f64_asc_nan_last(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.total_cmp(&b),
    }
}

/// Strictly transitive ascending `f64` comparator that places `NaN` strictly first.
///
/// Safe for `Iterator::max_by` so finite values always beat `NaN` without panicking.
#[inline]
pub fn cmp_f64_asc_nan_first(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.total_cmp(&b),
    }
}

/// Strictly transitive descending `f64` comparator that places `NaN` strictly last.
///
/// Safe for descending `slice::sort_by` so `NaN` values never panic and always demote to the end.
#[inline]
pub fn cmp_f64_desc_nan_last(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

/// Strictly transitive ascending `f32` comparator that places `NaN` strictly last.
#[inline]
pub fn cmp_f32_asc_nan_last(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.total_cmp(&b),
    }
}

/// Strictly transitive ascending `f32` comparator that places `NaN` strictly first.
#[inline]
pub fn cmp_f32_asc_nan_first(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.total_cmp(&b),
    }
}

/// Strictly transitive descending `f32` comparator that places `NaN` strictly last.
#[inline]
pub fn cmp_f32_desc_nan_last(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

/// Deterministic SplitMix64 mixing function for index-addressable Monte Carlo seeds.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Maps a seed through `splitmix64` to a uniform floating-point variate in `[0.0, 1.0)`.
#[inline]
pub fn rand_u01(seed: u64) -> f64 {
    (splitmix64(seed) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
}

/// Zero-dependency Knuth MMIX 64-bit linear congruential generator (`LCG64`).
#[derive(Debug, Clone, Copy)]
pub struct DeterministicLcg64 {
    state: u64,
}

impl DeterministicLcg64 {
    /// Creates a new `DeterministicLcg64` seeded with `seed`.
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the internal state using MMIX LCG constants and returns the new 64-bit value.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.state
    }

    /// Draws a uniform floating-point variate in `[0.0, 1.0)` from the upper 53 bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }

    /// Samples an unsigned integer in `[0, upper_exclusive)` using the upper 31 bits.
    #[inline]
    pub fn gen_range_usize(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive <= 1 {
            return 0;
        }
        ((self.next_u64() >> 33) as usize) % upper_exclusive
    }

    /// In-place deterministic Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for k in (1..slice.len()).rev() {
            let r = self.gen_range_usize(k + 1);
            slice.swap(k, r);
        }
    }
}

/// Escapes the 5 standard XML/SVG text entities (`&`, `<`, `>`, `"`, `'`).
pub fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Extracts a fixed-column byte range from a PDB/PQR/PDBQT record without panicking on
/// short lines or multi-byte UTF-8 characters spanning column boundaries.
#[inline]
pub fn pdb_col_str(bytes: &[u8], start: usize, end: usize) -> &str {
    bytes
        .get(start..end)
        .and_then(|s| std::str::from_utf8(s).ok())
        .unwrap_or("")
}

/// Returns the longest valid UTF-8 prefix of `s` whose byte length is `<= max_bytes`
/// without panicking when `max_bytes` falls inside a multi-byte UTF-8 codepoint.
#[inline]
pub fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Panic-free bounded `f64` clamp that never panics on inverted bounds (`lo > hi`) or `NaN`
/// bounds/inputs (unlike `f64::clamp`, which panics when `min > max || min.is_nan() || max.is_nan()`).
///
/// - When `lo <= hi` (standard case): returns `x.clamp(lo, hi)` for non-NaN `x`, or `lo` if `x.is_nan()`.
/// - When `lo > hi` (collapsed/inverted bounds): returns the midpoint `0.5 * (lo + hi)` when both
///   bounds are finite, or the finite bound otherwise.
/// - When either bound is `NaN`: degrades gracefully to the finite bound (or `x` / `0.0`).
#[inline]
pub fn clamp_f64_safe(x: f64, lo: f64, hi: f64) -> f64 {
    match (lo.is_nan(), hi.is_nan()) {
        (false, false) => {
            if lo <= hi {
                if x.is_nan() {
                    lo
                } else {
                    x.clamp(lo, hi)
                }
            } else if lo.is_finite() && hi.is_finite() {
                0.5 * (lo + hi)
            } else if lo.is_finite() {
                lo
            } else if hi.is_finite() {
                hi
            } else if x.is_finite() {
                x
            } else {
                0.0
            }
        }
        (true, false) => {
            if x.is_nan() {
                hi
            } else {
                x.min(hi)
            }
        }
        (false, true) => {
            if x.is_nan() {
                lo
            } else {
                x.max(lo)
            }
        }
        (true, true) => {
            if x.is_nan() {
                0.0
            } else {
                x
            }
        }
    }
}

/// Panic-free bounded `usize` clamp that never panics when `lo > hi` (returns `hi` when inverted).
#[inline]
pub fn clamp_usize_safe(x: usize, lo: usize, hi: usize) -> usize {
    if lo <= hi {
        x.clamp(lo, hi)
    } else {
        hi
    }
}

/// Computes the two-sample between-vs-within clade distance separation permutation Z-score
/// (`delta = mean_between - mean_within`) using `DeterministicLcg64` Fisher-Yates shuffles.
pub fn permutation_between_within_z<T: Clone + PartialEq>(
    labels: &[T],
    pair_dists: &[(usize, usize, f64)],
    obs_delta: f64,
    b_perms: usize,
    seed: u64,
) -> f64 {
    if labels.is_empty() || pair_dists.is_empty() || !obs_delta.is_finite() {
        return 0.0;
    }
    let n_labels = labels.len();
    let perms = b_perms.max(1);
    let mut perm_deltas = Vec::with_capacity(perms);
    let mut rng = DeterministicLcg64::new(seed);
    for _ in 0..perms {
        let mut perm_sec = labels.to_vec();
        rng.shuffle(&mut perm_sec);
        let mut w_sum = 0.0;
        let mut w_cnt = 0usize;
        let mut b_sum = 0.0;
        let mut b_cnt = 0usize;
        for &(i, j, d) in pair_dists {
            if i >= n_labels || j >= n_labels || !d.is_finite() {
                continue;
            }
            if perm_sec[i] == perm_sec[j] {
                w_sum += d;
                w_cnt += 1;
            } else {
                b_sum += d;
                b_cnt += 1;
            }
        }
        let pd = (b_sum / (b_cnt.max(1) as f64)) - (w_sum / (w_cnt.max(1) as f64));
        perm_deltas.push(pd);
    }
    let perm_mean = perm_deltas.iter().sum::<f64>() / (perms as f64);
    let perm_var = perm_deltas
        .iter()
        .map(|&x| (x - perm_mean).powi(2))
        .sum::<f64>()
        / (perms as f64);
    let perm_sd = perm_var.sqrt().max(1e-6);
    let z = (obs_delta - perm_mean) / perm_sd;
    if z.is_finite() { z } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_and_rand_u01_are_deterministic() {
        let a = splitmix64(42);
        let b = splitmix64(42);
        assert_eq!(a, b);
        let u = rand_u01(42);
        assert!((0.0..1.0).contains(&u));
        assert_eq!(u, rand_u01(42));
    }

    #[test]
    fn deterministic_lcg64_matches_mmix_recurrence() {
        let mut rng = DeterministicLcg64::new(0x5DEE_CE66_Du64);
        let first = rng.next_u64();
        let expected = 0x5DEE_CE66_Du64
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        assert_eq!(first, expected);
    }

    #[test]
    fn xml_escape_handles_five_entities() {
        assert_eq!(
            xml_escape("<tag attr=\"x\" alt='y'>a & b</tag>"),
            "&lt;tag attr=&quot;x&quot; alt=&apos;y&apos;&gt;a &amp; b&lt;/tag&gt;"
        );
    }

    #[test]
    fn permutation_z_detects_strong_clade_separation() {
        let labels = vec![
            "A".to_string(),
            "A".to_string(),
            "B".to_string(),
            "B".to_string(),
        ];
        let pairs = vec![
            (0, 1, 0.02),
            (2, 3, 0.03),
            (0, 2, 0.45),
            (0, 3, 0.48),
            (1, 2, 0.44),
            (1, 3, 0.47),
        ];
        let obs_delta = ((0.45 + 0.48 + 0.44 + 0.47) / 4.0) - ((0.02 + 0.03) / 2.0);
        let z = permutation_between_within_z(&labels, &pairs, obs_delta, 100, 0x5DEE_CE66_Du64);
        assert!(z > 1.5, "expected positive clade separation Z, got {z}");
    }

    #[test]
    fn f64_and_f32_comparators_satisfy_strict_total_order_and_nan_placement() {
        let samples_f64 = [
            f64::NAN,
            -f64::NAN,
            f64::NEG_INFINITY,
            -42.5,
            -0.0,
            0.0,
            1.25,
            f64::INFINITY,
        ];
        for cmp in [
            cmp_f64_asc_nan_last as fn(f64, f64) -> Ordering,
            cmp_f64_asc_nan_first,
            cmp_f64_desc_nan_last,
        ] {
            for &a in &samples_f64 {
                assert_eq!(cmp(a, a), Ordering::Equal, "reflexivity failed for {a}");
                for &b in &samples_f64 {
                    assert_eq!(
                        cmp(a, b),
                        cmp(b, a).reverse(),
                        "antisymmetry failed for ({a}, {b})"
                    );
                    for &c in &samples_f64 {
                        let ab = cmp(a, b);
                        let bc = cmp(b, c);
                        let ac = cmp(a, c);
                        if ab == Ordering::Less && bc == Ordering::Less {
                            assert_eq!(ac, Ordering::Less, "transitivity < failed for ({a}, {b}, {c})");
                        }
                        if ab == Ordering::Equal && bc == Ordering::Equal {
                            assert_eq!(ac, Ordering::Equal, "transitivity == failed for ({a}, {b}, {c})");
                        }
                    }
                }
            }
        }

        // Verify sort_by never panics on mixed NaN/finite arrays and puts NaN in the intended slot.
        let mut asc = vec![f64::NAN, 3.0, f64::NEG_INFINITY, -1.0, f64::NAN, 0.5, f64::INFINITY];
        asc.sort_by(|a, b| cmp_f64_asc_nan_last(*a, *b));
        assert_eq!(asc[0], f64::NEG_INFINITY);
        assert_eq!(asc[1], -1.0);
        assert_eq!(asc[2], 0.5);
        assert_eq!(asc[3], 3.0);
        assert_eq!(asc[4], f64::INFINITY);
        assert!(asc[5].is_nan() && asc[6].is_nan());

        let mut desc = asc.clone();
        desc.sort_by(|a, b| cmp_f64_desc_nan_last(*a, *b));
        assert_eq!(desc[0], f64::INFINITY);
        assert_eq!(desc[1], 3.0);
        assert_eq!(desc[4], f64::NEG_INFINITY);
        assert!(desc[5].is_nan() && desc[6].is_nan());

        // Verify min_by / max_by never let a leading NaN outrank finite values.
        assert_eq!(
            [f64::NAN, 5.0, -2.0, f64::NAN]
                .into_iter()
                .min_by(|a, b| cmp_f64_asc_nan_last(*a, *b)),
            Some(-2.0)
        );
        assert_eq!(
            [f64::NAN, -5.0, 2.0, f64::NAN]
                .into_iter()
                .max_by(|a, b| cmp_f64_asc_nan_first(*a, *b)),
            Some(2.0)
        );

        // Verify f32 variants as well.
        let mut asc32 = vec![f32::NAN, 2.0, -4.0, f32::NAN, 0.0];
        asc32.sort_by(|a, b| cmp_f32_asc_nan_last(*a, *b));
        assert_eq!(asc32[0], -4.0);
        assert_eq!(asc32[1], 0.0);
        assert_eq!(asc32[2], 2.0);
        assert!(asc32[3].is_nan() && asc32[4].is_nan());

        let mut desc32 = asc32.clone();
        desc32.sort_by(|a, b| cmp_f32_desc_nan_last(*a, *b));
        assert_eq!(desc32[0], 2.0);
        assert_eq!(desc32[2], -4.0);
        assert!(desc32[3].is_nan() && desc32[4].is_nan());

        assert_eq!(
            [f32::NAN, -9.0, 1.5, f32::NAN]
                .into_iter()
                .max_by(|a, b| cmp_f32_asc_nan_first(*a, *b)),
            Some(1.5)
        );
    }

    #[test]
    fn permutation_z_handles_empty_oob_and_nan_safely() {
        assert_eq!(permutation_between_within_z::<&str>(&[], &[], 0.5, 16, 1), 0.0);
        assert_eq!(
            permutation_between_within_z(&["A", "B"], &[(0, 1, 0.2)], f64::NAN, 16, 1),
            0.0
        );
        let z = permutation_between_within_z(
            &["A", "B"],
            &[(0, 99, 0.4), (42, 1, 0.3), (0, 1, f64::NAN)],
            0.25,
            16,
            1,
        );
        assert!(z.is_finite());
    }

    #[test]
    fn pdb_col_str_and_truncate_utf8_prefix_are_multibyte_safe() {
        let utf8_line = "REMARK α-helix 1.85 Å — ±0.1 Å";
        let bytes = utf8_line.as_bytes();
        // Slicing across multi-byte UTF-8 boundaries returns "" instead of panicking.
        assert_eq!(pdb_col_str(bytes, 0, 6), "REMARK");
        assert_eq!(pdb_col_str(bytes, 7, 8), "");
        assert_eq!(pdb_col_str(bytes, 100, 120), "");
        assert_eq!(pdb_col_str(bytes, 10, 4), "");

        // Truncating at every byte offset in a multi-byte UTF-8 string never panics
        // and preserves valid UTF-8 prefixes <= max_bytes.
        let label = "Ursus × α-helix — 1.85 Å (±0.1)";
        for max_b in 0..=(label.len() + 4) {
            let pref = truncate_utf8_prefix(label, max_b);
            assert!(pref.len() <= max_b);
            assert!(label.starts_with(pref));
        }
        assert_eq!(truncate_utf8_prefix(label, 0), "");
        assert_eq!(truncate_utf8_prefix(label, label.len() + 10), label);
    }

    #[test]
    fn clamp_safe_primitives_handle_inverted_bounds_and_nan_without_panicking() {
        assert_eq!(clamp_f64_safe(5.0, 0.0, 10.0), 5.0);
        assert_eq!(clamp_f64_safe(-2.0, 0.0, 10.0), 0.0);
        assert_eq!(clamp_f64_safe(12.0, 0.0, 10.0), 10.0);
        assert_eq!(clamp_f64_safe(f64::NAN, 2.0, 8.0), 2.0);
        // Inverted finite bounds return midpoint rather than panicking
        assert_eq!(clamp_f64_safe(5.0, 10.0, 2.0), 6.0);
        assert_eq!(clamp_f64_safe(f64::NAN, 10.0, 2.0), 6.0);
        // NaN bounds degrade gracefully without panicking
        assert_eq!(clamp_f64_safe(5.0, f64::NAN, 3.0), 3.0);
        assert_eq!(clamp_f64_safe(1.0, 4.0, f64::NAN), 4.0);
        assert_eq!(clamp_f64_safe(f64::NAN, f64::NAN, f64::NAN), 0.0);
        assert_eq!(clamp_f64_safe(f64::INFINITY, 0.0, 10.0), 10.0);
        assert_eq!(clamp_f64_safe(f64::NEG_INFINITY, 0.0, 10.0), 0.0);

        assert_eq!(clamp_usize_safe(5, 1, 10), 5);
        assert_eq!(clamp_usize_safe(0, 1, 10), 1);
        assert_eq!(clamp_usize_safe(20, 1, 10), 10);
        // Inverted bounds return `hi` without panicking
        assert_eq!(clamp_usize_safe(5, 10, 3), 3);
        assert_eq!(clamp_usize_safe(0, 1, 0), 0);
    }
}
