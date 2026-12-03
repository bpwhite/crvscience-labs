//! `bio-suite-seqnet`: Pure-Rust 3-Stage Hybrid Sequence Analysis Neural Network
//! for multi-locus phylogenetics, multi-database SQLite caching with soft-quarantine
//! priors, species-per-genus chimeric OTU construction, and clean partitioned NEXUS export.

pub mod align_nexus;
pub mod coding_ortholog;
pub mod config;
pub mod db;
pub mod entrez;
pub mod gui;
pub mod neural_tensor;
pub mod neurons;
pub mod otu;
pub mod region;

use std::cmp::Ordering;

/// Strictly transitive ascending `f64` comparator that places `NaN` strictly last.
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
/// Safe for `Iterator::max_by` so finite values always beat `NaN`.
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
#[inline]
pub fn cmp_f64_desc_nan_last(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

/// Strictly transitive ascending `f32` comparator that places `NaN` strictly first.
/// Safe for `Iterator::max_by` so finite values always beat `NaN`.
#[inline]
pub fn cmp_f32_asc_nan_first(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.total_cmp(&b),
    }
}

#[cfg(test)]
mod float_cmp_tests {
    use super::*;

    #[test]
    fn seqnet_float_comparators_are_strict_total_orders() {
        let vals = [
            f64::NAN,
            -f64::NAN,
            f64::NEG_INFINITY,
            -1.5,
            -0.0,
            0.0,
            2.25,
            f64::INFINITY,
        ];
        for &cmp in &[
            cmp_f64_asc_nan_last as fn(f64, f64) -> Ordering,
            cmp_f64_asc_nan_first as fn(f64, f64) -> Ordering,
            cmp_f64_desc_nan_last as fn(f64, f64) -> Ordering,
        ] {
            for &a in &vals {
                assert_eq!(cmp(a, a), Ordering::Equal);
                for &b in &vals {
                    assert_eq!(cmp(a, b), cmp(b, a).reverse());
                    for &c in &vals {
                        if cmp(a, b) != Ordering::Greater && cmp(b, c) != Ordering::Greater {
                            assert_ne!(cmp(a, c), Ordering::Greater);
                        }
                    }
                }
            }
        }
        assert_eq!(
            [f64::NAN, -2.0, 5.0]
                .into_iter()
                .max_by(|a, b| cmp_f64_asc_nan_first(*a, *b)),
            Some(5.0)
        );
        assert_eq!(
            [f32::NAN, -1.0_f32, 3.0_f32]
                .into_iter()
                .max_by(|a, b| cmp_f32_asc_nan_first(*a, *b)),
            Some(3.0_f32)
        );
    }
}
