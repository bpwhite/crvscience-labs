//! Per-Locus Substitution `ModelTest` & Edge-Linked Proportional Partitioned ML/UFBoot2 Engine
//! (`Chernomor et al. 2016` proportional partition rate scalars with $\frac{1}{L}\sum_p L_p r_p = 1.0$).
//!
//! Task: Perform purely in-silico maximum-likelihood model selection per locus partition across a
//! multi-locus phylogenomic supermatrix, optimize an edge-linked proportional partitioned topology
//! and branch lengths, and evaluate stratified within-locus `UFBoot2` support.

use crate::complexity::round4;
use crate::prng_util::{splitmix64, DeterministicLcg64};
use crate::tree_builder::{
    apply_stochastic_nni_perturbation, build_rate_cats_from_params,
    build_rate_matrix_q_for_run_model, build_transition_prob_mats, build_weighted_bionj_pool,
    canonical_split_concordance_and_rf, compact_weighted_alignment,
    compress_alignment_and_estimate_rates, detect_binary_ry_columns,
    evaluate_pattern_range_weighted_lnl, evaluate_site_pattern_lnls, evaluate_tree_log_likelihood,
    evaluate_tree_log_likelihood_seq, extract_canonical_splits_from_ml_nodes,
    finalize_tree_metrics, format_ml_newick, infer_native_ml_tree_with_bootstrap_returning_fit,
    map_columns_to_patterns, optimize_substitution_model_on_tree_parallel,
    optimize_substitution_model_on_tree_seq, parse_newick_to_ml_nodes,
    run_inside_outside_pulley_pass, run_partitioned_inside_outside_pulley_pass,
    solve_native_ml_tree_with_fit, yang_exact_discrete_gamma4_rates, CompressedAlignment,
    MlBootstrapReport, MlTreeNode, PartitionPulleyMode, PartitionPulleySlice, PhyloRunModel,
    SingleTreeRunMetrics, SITE_PATTERN_CHUNK_SIZE,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashSet};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartitionLocusInput {
    pub locus_name: String,
    pub locus_class: String,
    pub protein_coding: bool,
    pub is_nuclear: bool,
    pub start_col_1based: usize,
    pub end_col_1based: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocusCandidateModelScore {
    pub model_code: String,
    pub k_subst_params: usize,
    pub rate_multiplier: f64,
    pub ln_l: f64,
    pub aic: f64,
    pub bic: f64,
    pub delta_bic: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerLocusModelTestSummary {
    pub locus_name: String,
    pub locus_class: String,
    pub alphabet_mode: String,
    pub start_col_1based: usize,
    pub end_col_1based: usize,
    pub length_bp: usize,
    pub taxa_with_data: usize,
    pub distinct_patterns: usize,
    pub invariant_fraction: f64,
    pub gc_or_purine_pct: f64,
    pub rcfv_locus: f64,
    pub winning_model_code: String,
    pub runner_up_model_code: String,
    pub delta_bic_vs_runner_up: f64,
    pub proportional_rate_r: f64,
    pub kappa_ti_tv: f64,
    pub pinv: f64,
    pub gamma_or_freerate_summary: String,
    pub locus_ln_l: f64,
    pub locus_aic: f64,
    pub locus_bic: f64,
    pub duration_ms: f64,
    pub all_models: Vec<LocusCandidateModelScore>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartitionedSupermatrixMlResult {
    pub per_locus_models: Vec<PerLocusModelTestSummary>,
    pub n_taxa: usize,
    pub n_partitions: usize,
    pub total_sites: usize,
    pub partitioned_free_params_k: usize,
    pub partitioned_ln_l: f64,
    pub partitioned_aic: f64,
    pub partitioned_bic: f64,
    pub unpartitioned_best_model: String,
    pub unpartitioned_free_params_k: usize,
    pub unpartitioned_ln_l: f64,
    pub unpartitioned_aic: f64,
    pub unpartitioned_bic: f64,
    pub delta_ln_l_partitioned_minus_unpartitioned: f64,
    pub delta_bic_partitioned_minus_unpartitioned: f64,
    pub partitioned_metrics: SingleTreeRunMetrics,
    pub partitioned_bootstrap: MlBootstrapReport,
    pub unpartitioned_metrics: SingleTreeRunMetrics,
    pub unpartitioned_bootstrap: MlBootstrapReport,
    pub total_duration_ms: f64,
}

#[derive(Clone)]
struct FittedPartition {
    input: PartitionLocusInput,
    _seqs: Vec<String>,
    aln: CompressedAlignment,
    col_to_pat: Vec<usize>,
    _winning_code: String,
    winning_k_subst: usize,
    _winning_rm: PhyloRunModel,
    _winning_force_no_inv: bool,
    q: [[f64; 4]; 4],
    pi: [f64; 4],
    pinv: f64,
    rate_cats: Vec<(f64, f64)>,
    rate_r: f64,
    locus_ln_l: f64,
    summary: PerLocusModelTestSummary,
}

const CANDIDATE_MODELS: [(&str, usize, PhyloRunModel, bool); 8] = [
    ("JC", 0, PhyloRunModel::JcUniform, true),
    ("K80+G4", 2, PhyloRunModel::K80Gamma4, true),
    ("HKY+F+I+G4", 6, PhyloRunModel::HkyInvGamma4, false),
    ("TN+F+I+G4", 7, PhyloRunModel::Tn93InvGamma4, false),
    ("TIM2+F+I+G4", 8, PhyloRunModel::Tim2InvGamma4, false),
    ("GTR+F+G4", 9, PhyloRunModel::GtrInvGamma4Full, true),
    ("GTR+F+I+G4", 10, PhyloRunModel::GtrInvGamma4Full, false),
    ("GTR+F+R2", 10, PhyloRunModel::GtrFreeRate2, true),
];

fn golden_optimize_1d<F>(mut lo: f64, mut hi: f64, grid: &[f64], iters: usize, mut eval: F) -> (f64, f64)
where
    F: FnMut(f64) -> f64,
{
    let is_better = |cand: f64, best: f64| -> bool {
        cand.is_finite() && (!best.is_finite() || cand > best)
    };
    let mut best_x = crate::prng_util::clamp_f64_safe(
        grid.first().copied().unwrap_or(0.5 * (lo + hi)),
        lo,
        hi,
    );
    let mut best_y = eval(best_x);
    for &x in grid.iter().skip(1) {
        let xc = crate::prng_util::clamp_f64_safe(x, lo, hi);
        if (xc - best_x).abs() <= 1e-12 {
            continue;
        }
        let y = eval(xc);
        if is_better(y, best_y) {
            best_y = y;
            best_x = xc;
        }
    }
    if grid.len() >= 2 {
        let mut left_bound = lo;
        let mut right_bound = hi;
        for &x in grid {
            let xc = crate::prng_util::clamp_f64_safe(x, lo, hi);
            if xc < best_x - 1e-9 && xc > left_bound {
                left_bound = xc;
            }
            if xc > best_x + 1e-9 && xc < right_bound {
                right_bound = xc;
            }
        }
        lo = left_bound;
        hi = right_bound;
    }
    if hi <= lo + 1e-6 {
        return (best_x, best_y);
    }
    let phi = 0.618_033_988_749_894_9_f64;
    let mut x1 = hi - phi * (hi - lo);
    let mut x2 = lo + phi * (hi - lo);
    let mut f1 = eval(x1);
    let mut f2 = eval(x2);
    if is_better(f1, best_y) {
        best_y = f1;
        best_x = x1;
    }
    if is_better(f2, best_y) {
        best_y = f2;
        best_x = x2;
    }
    for _ in 0..iters {
        if !f1.is_finite() || (f2.is_finite() && f1 < f2) {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi * (hi - lo);
            f2 = eval(x2);
            if is_better(f2, best_y) {
                best_y = f2;
                best_x = x2;
            }
        } else {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi * (hi - lo);
            f1 = eval(x1);
            if is_better(f1, best_y) {
                best_y = f1;
                best_x = x1;
            }
        }
    }
    let mid = 0.5 * (lo + hi);
    let f_mid = eval(mid);
    if is_better(f_mid, best_y) {
        best_y = f_mid;
        best_x = mid;
    }
    (best_x, best_y)
}

fn eval_partitioned_lnl(nodes: &[MlTreeNode], parts: &[FittedPartition]) -> f64 {
    if nodes.is_empty() || parts.is_empty() {
        return 0.0;
    }
    let p_mats_by_part: Vec<Vec<Vec<[[f64; 4]; 4]>>> = parts
        .par_iter()
        .map(|p| build_transition_prob_mats(nodes, &p.q, &p.rate_cats, p.rate_r))
        .collect();
    if crate::gpu_phylo::gpu_backend_info().is_some() {
        let gpu_slices: Vec<crate::gpu_phylo::GpuPartitionSlice<'_>> = parts
            .iter()
            .zip(p_mats_by_part.iter())
            .map(|(p, pm)| crate::gpu_phylo::GpuPartitionSlice {
                aln: &p.aln,
                p_mats: pm,
                pi: &p.pi,
                pinv: p.pinv,
                rate_cats: &p.rate_cats,
            })
            .collect();
        if let Some(gpu_lnl) = crate::gpu_phylo::try_eval_partitioned_lnl_gpu(nodes, &gpu_slices) {
            return gpu_lnl;
        }
    }
    let total_chunks_est: usize = parts
        .iter()
        .map(|p| p.aln.patterns.len().div_ceil(SITE_PATTERN_CHUNK_SIZE))
        .sum();
    let mut chunks: Vec<(usize, usize, usize)> = Vec::with_capacity(total_chunks_est);
    for (pi, p) in parts.iter().enumerate() {
        let n_pats = p.aln.patterns.len();
        let mut start = 0usize;
        while start < n_pats {
            let end = (start + SITE_PATTERN_CHUNK_SIZE).min(n_pats);
            chunks.push((pi, start, end));
            start = end;
        }
    }
    let chunk_sums: Vec<f64> = chunks
        .par_iter()
        .map(|&(pi, start, end)| {
            let p = &parts[pi];
            evaluate_pattern_range_weighted_lnl(
                nodes,
                &p.aln,
                &p_mats_by_part[pi],
                &p.pi,
                p.pinv,
                &p.rate_cats,
                start,
                end,
            )
        })
        .collect();
    chunk_sums.into_iter().sum()
}

#[cfg(test)]
fn eval_partitioned_lnl_coarse_reference(nodes: &[MlTreeNode], parts: &[FittedPartition]) -> f64 {
    let per_part: Vec<f64> = parts
        .par_iter()
        .map(|p| {
            crate::tree_builder::evaluate_tree_log_likelihood_seq(
                nodes,
                &p.aln,
                &p.q,
                &p.pi,
                p.pinv,
                &p.rate_cats,
                p.rate_r,
            )
        })
        .collect();
    per_part.into_iter().sum()
}

/// Invert the strictly monotone discrete 4-category Yang (1994) Gamma variance back to the
/// exact shape parameter $\alpha$ (avoiding the >2x upward bias of continuous `1 / Var` on 4 bins).
fn invert_yang_discrete_gamma4_alpha(cats: &[(f64, f64)], pinv: f64) -> f64 {
    let scale = (1.0 - pinv).max(0.05);
    let v_obs: f64 = cats
        .iter()
        .map(|&(r, _)| {
            let s = r * scale;
            (s - 1.0).powi(2)
        })
        .sum::<f64>()
        / (cats.len().max(1) as f64);
    if !v_obs.is_finite() || v_obs <= 1e-9 {
        return 9.99;
    }
    let discrete_var = |alpha: f64| -> f64 {
        let g = yang_exact_discrete_gamma4_rates(alpha);
        0.25 * g.iter().map(|&r| (r - 1.0).powi(2)).sum::<f64>()
    };
    let mut lo = 0.05_f64;
    let mut hi = 50.0_f64;
    let v_lo = discrete_var(lo);
    let v_hi = discrete_var(hi);
    if v_obs >= v_lo {
        return lo;
    }
    if v_obs <= v_hi {
        return 9.99;
    }
    for _ in 0..48 {
        let mid = (lo * hi).sqrt();
        if discrete_var(mid) > v_obs {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo * hi).sqrt().clamp(0.05, 9.99)
}

/// Parse `(w1, r1)` from a serialized `GTR+F+R2` summary string (`"R2 (r1=..., w1=...; r2=...)"`).
fn parse_freerate_r2_summary(s: &str) -> Option<(f64, f64)> {
    let parse_key = |key: &str| -> Option<f64> {
        let pos = s.find(key)?;
        let val = s[pos + key.len()..]
            .split([',', ')', ';', ' '])
            .next()?
            .parse::<f64>()
            .ok()?;
        if val.is_finite() { Some(val) } else { None }
    };
    let r1 = parse_key("r1=")?;
    let w1 = parse_key("w1=")?;
    Some((w1.clamp(0.10, 0.90), r1.clamp(0.005, 0.85)))
}

fn summarize_rate_cats_and_kappa(
    model_code: &str,
    q: &[[f64; 4]; 4],
    pi: &[f64; 4],
    pinv: f64,
    cats: &[(f64, f64)],
    fallback_kappa: f64,
) -> (f64, String) {
    let ag = q[0][2] / pi[2].max(1e-6);
    let ct = q[1][3] / pi[3].max(1e-6);
    let tv_sum = (q[0][1] / pi[1].max(1e-6))
        + (q[0][3] / pi[3].max(1e-6))
        + (q[1][2] / pi[2].max(1e-6))
        + (q[2][3] / pi[3].max(1e-6));
    let kappa = if tv_sum > 1e-8 {
        round4((((ag + ct) * 0.5) / (tv_sum * 0.25)).clamp(0.5, 45.0))
    } else {
        round4(fallback_kappa)
    };
    let summary = if model_code == "JC" || cats.len() == 1 {
        "Uniform".to_string()
    } else if model_code == "GTR+F+R2" && cats.len() == 2 {
        format!(
            "R2 (r1={:.3}, w1={:.3}; r2={:.3})",
            cats[0].0, cats[0].1, cats[1].0
        )
    } else {
        let alpha_est = invert_yang_discrete_gamma4_alpha(cats, pinv);
        if pinv > 0.001 {
            format!("I+G4 (pinv={:.2}, a={:.2})", pinv, alpha_est)
        } else {
            format!("G4 (a={:.2})", alpha_est)
        }
    };
    (kappa, summary)
}

fn compute_locus_composition_stats(seqs_p: &[String]) -> (usize, f64, f64) {
    let mut taxa_present = 0usize;
    let mut total_valid = 0usize;
    let mut gc_or_purine = 0usize;
    let mut freqs: Vec<[f64; 4]> = Vec::with_capacity(seqs_p.len());
    for s in seqs_p {
        let mut c = [0usize; 4];
        for b in s.bytes() {
            match b.to_ascii_uppercase() {
                b'A' => c[0] += 1,
                b'C' => c[1] += 1,
                b'G' => c[2] += 1,
                b'T' | b'U' => c[3] += 1,
                _ => {}
            }
        }
        let n_b = c[0] + c[1] + c[2] + c[3];
        if n_b >= 10 {
            taxa_present += 1;
            total_valid += n_b;
            gc_or_purine += c[1] + c[2];
            let nf = n_b as f64;
            freqs.push([c[0] as f64 / nf, c[1] as f64 / nf, c[2] as f64 / nf, c[3] as f64 / nf]);
        }
    }
    let gc_pct = if total_valid > 0 {
        round4((gc_or_purine as f64 / total_valid as f64) * 100.0)
    } else {
        50.0
    };
    let rcfv = if freqs.len() >= 2 {
        let mut mean_f = [0.0f64; 4];
        for f in &freqs {
            for k in 0..4 {
                mean_f[k] += f[k];
            }
        }
        let m = freqs.len() as f64;
        for k in 0..4 {
            mean_f[k] /= m;
        }
        let sum_dev: f64 = freqs
            .iter()
            .map(|f| (0..4).map(|k| (f[k] - mean_f[k]).abs()).sum::<f64>())
            .sum();
        round4(sum_dev / m)
    } else {
        0.0
    };
    (taxa_present, gc_pct, rcfv)
}

/// Exact water-filling projection of positive raw partition rates onto `[r_min, r_max]`
/// satisfying $\frac{1}{L}\sum_p L_p \tilde{r}_p = 1.0$. Returns `(projected_rates, scale_lambda)`
/// where every interior (unclamped) partition satisfies $\tilde{r}_p = r_p / \lambda$, so multiplying
/// tree branch lengths by $\lambda$ preserves $r_p b_e$ identically on all unclamped loci.
fn project_bounded_proportional_rates(
    raw_rates: &[f64],
    lengths: &[usize],
    r_min: f64,
    r_max: f64,
) -> (Vec<f64>, f64) {
    let n = raw_rates.len().min(lengths.len());
    if n == 0 {
        return (Vec::new(), 1.0);
    }
    let total_len: usize = lengths[..n].iter().sum();
    if total_len == 0 || r_min >= 1.0 || r_max <= 1.0 {
        return (vec![1.0; n], 1.0);
    }
    let clean_rates: Vec<f64> = raw_rates[..n]
        .iter()
        .map(|&r| if r.is_finite() && r > 1e-12 { r } else { 1.0 })
        .collect();
    let total_len_f = total_len as f64;
    let r_bar: f64 = clean_rates
        .iter()
        .zip(lengths[..n].iter())
        .map(|(&r, &l)| (l as f64) * r)
        .sum::<f64>()
        / total_len_f;
    if !r_bar.is_finite() || r_bar <= 1e-12 {
        return (vec![1.0; n], 1.0);
    }

    // Exact unconstrained fast path when no partition hits [r_min, r_max]
    let mut all_interior = true;
    let mut fast_out = Vec::with_capacity(n);
    for &r in &clean_rates {
        let scaled = r / r_bar;
        if scaled < r_min || scaled > r_max {
            all_interior = false;
            break;
        }
        fast_out.push(scaled);
    }
    if all_interior {
        return (fast_out, r_bar);
    }

    // Exact active-set piecewise-hyperbolic water-filling solver:
    // On any fixed active partition of {C_lo, C_hi, I}, f(lambda) = (A + B / lambda) / L = 1
    // yields closed-form lambda = B / (L - A) in 1..n+2 O(n) steps; falls back to log-bisection
    // only on exact zero-interior breakpoint ties.
    let mut lam_cur = r_bar;
    for _ in 0..(n + 2) {
        let mut clamped_mass = 0.0f64;
        let mut free_mass = 0.0f64;
        let mut n_free = 0usize;
        for (&r, &l) in clean_rates.iter().zip(lengths[..n].iter()) {
            let lf = l as f64;
            let s = r / lam_cur;
            if s <= r_min {
                clamped_mass += lf * r_min;
            } else if s >= r_max {
                clamped_mass += lf * r_max;
            } else {
                free_mass += lf * r;
                n_free += 1;
            }
        }
        let rem = total_len_f - clamped_mass;
        if n_free == 0 || !rem.is_finite() || rem <= 1e-12 || free_mass <= 0.0 {
            break;
        }
        let lam_next = free_mass / rem;
        let mut same_active_set = true;
        for &r in &clean_rates {
            let old_state: u8 = if r / lam_cur <= r_min {
                0
            } else if r / lam_cur >= r_max {
                2
            } else {
                1
            };
            let new_state: u8 = if r / lam_next <= r_min {
                0
            } else if r / lam_next >= r_max {
                2
            } else {
                1
            };
            if old_state != new_state {
                same_active_set = false;
                break;
            }
        }
        lam_cur = lam_next;
        if same_active_set {
            let projected: Vec<f64> = clean_rates
                .iter()
                .map(|&r| (r / lam_cur).clamp(r_min, r_max))
                .collect();
            return (projected, lam_cur);
        }
    }

    // Strictly decreasing f(lambda) = (1/L) * sum_p L_p * clamp(r_p / lambda, r_min, r_max)
    let mut min_r = f64::INFINITY;
    let mut max_r = 0.0_f64;
    for &r in &clean_rates {
        if r < min_r {
            min_r = r;
        }
        if r > max_r {
            max_r = r;
        }
    }
    let mut lam_lo = (min_r / r_max).max(f64::MIN_POSITIVE);
    let mut lam_hi = (max_r / r_min).max(lam_lo * 1.0001);
    let eval_mean = |lam: f64| -> f64 {
        clean_rates
            .iter()
            .zip(lengths[..n].iter())
            .map(|(&r, &l)| (l as f64) * (r / lam).clamp(r_min, r_max))
            .sum::<f64>()
            / total_len_f
    };
    for _ in 0..64 {
        let mid = (lam_lo * lam_hi).sqrt();
        if eval_mean(mid) > 1.0 {
            lam_lo = mid;
        } else {
            lam_hi = mid;
        }
    }
    let lam = (lam_lo * lam_hi).sqrt();
    let projected: Vec<f64> = clean_rates
        .iter()
        .map(|&r| (r / lam).clamp(r_min, r_max))
        .collect();
    (projected, lam)
}

/// Normalize proportional partition rates so length-weighted mean equals 1.0 even when
/// individual loci hit `[0.05, 8.0]`, scaling non-root tree branch lengths by the exact
/// projection scale $\lambda$ to preserve `r_p * b_e` on all interior loci.
fn normalize_partition_rates_and_branches(nodes: &mut [MlTreeNode], parts: &mut [FittedPartition]) {
    let root_id = nodes.len().saturating_sub(1);
    if parts.is_empty() {
        return;
    }
    let raw_rates: Vec<f64> = parts.iter().map(|p| p.rate_r).collect();
    let lengths: Vec<usize> = parts.iter().map(|p| p.aln.n_sites).collect();
    let total_len: usize = lengths.iter().sum();
    if total_len == 0 {
        return;
    }
    let (projected, lam) = project_bounded_proportional_rates(&raw_rates, &lengths, 0.05, 8.0);
    for (p, r_new) in parts.iter_mut().zip(projected.into_iter()) {
        p.rate_r = r_new;
        p.summary.proportional_rate_r = round4(p.rate_r);
    }
    for (ni, nd) in nodes.iter_mut().enumerate() {
        if ni != root_id {
            nd.branch_len = (nd.branch_len * lam).clamp(1e-5, 5.0);
        }
    }
}

/// Recompute exact per-locus log-likelihoods, AIC, BIC, and proportional rate summaries on the
/// final solved tree so $\sum_p \text{locus\_ln\_l}_p = \text{partitioned\_ln\_l}$ exactly.
fn sync_fitted_partition_summaries(nodes: &[MlTreeNode], parts: &mut [FittedPartition]) -> f64 {
    if nodes.is_empty() || parts.is_empty() {
        return 0.0;
    }
    let locus_lnls: Vec<f64> = parts
        .par_iter()
        .map(|p| {
            evaluate_tree_log_likelihood_seq(
                nodes,
                &p.aln,
                &p.q,
                &p.pi,
                p.pinv,
                &p.rate_cats,
                p.rate_r,
            )
        })
        .collect();
    let mut total_lnl = 0.0_f64;
    for (p, lnl) in parts.iter_mut().zip(locus_lnls.into_iter()) {
        total_lnl += lnl;
        p.locus_ln_l = round4(lnl);
        p.summary.proportional_rate_r = round4(p.rate_r);
        p.summary.locus_ln_l = round4(lnl);
        let len_bp = p.aln.n_sites.max(1);
        let k_eff = (p.winning_k_subst + 1) as f64;
        p.summary.locus_aic = round4(-2.0 * lnl + 2.0 * k_eff);
        p.summary.locus_bic = round4(-2.0 * lnl + k_eff * (len_bp as f64).ln());
    }
    total_lnl
}

fn is_valid_binary_tree(root: usize, nodes: &[MlTreeNode], n_taxa: usize) -> bool {
    if root >= nodes.len() || n_taxa == 0 || nodes.len() < n_taxa {
        return false;
    }
    let mut visited = vec![false; nodes.len()];
    let mut stack = Vec::with_capacity(nodes.len());
    stack.push(root);
    let mut leaf_count = 0usize;
    while let Some(u) = stack.pop() {
        if u >= nodes.len() || visited[u] {
            return false;
        }
        visited[u] = true;
        match (nodes[u].left, nodes[u].right) {
            (None, None) => {
                if u >= n_taxa {
                    return false;
                }
                leaf_count += 1;
            }
            (Some(l), Some(r)) => {
                if u < n_taxa || l == r {
                    return false;
                }
                stack.push(l);
                stack.push(r);
            }
            _ => return false,
        }
    }
    leaf_count == n_taxa
}

fn make_pulley_slices(parts: &[FittedPartition]) -> Vec<PartitionPulleySlice<'_>> {
    parts
        .iter()
        .map(|p| PartitionPulleySlice {
            aln: &p.aln,
            q: &p.q,
            pi: &p.pi,
            pinv: p.pinv,
            rate_cats: &p.rate_cats,
            rate_r: p.rate_r,
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn try_partitioned_nni_edge(
    u: usize,
    side: u8,
    child_id: usize,
    sib_id: usize,
    n_taxa: usize,
    nodes: &mut [MlTreeNode],
    parts: &[FittedPartition],
    cur_lnl: &mut f64,
    eval_cnt: &mut usize,
) -> bool {
    use crate::tree_builder::{optimize_branch_length_log_brent, ML_BRANCH_MAX, ML_BRANCH_MIN};
    let expected_u_children = if side == 0 {
        (Some(child_id), Some(sib_id))
    } else {
        (Some(sib_id), Some(child_id))
    };
    if u >= nodes.len()
        || child_id >= nodes.len()
        || sib_id >= nodes.len()
        || child_id < n_taxa
        || (nodes[u].left, nodes[u].right) != expected_u_children
    {
        return false;
    }
    let (Some(a_id), Some(b_id)) = (nodes[child_id].left, nodes[child_id].right) else {
        return false;
    };
    *eval_cnt += 2;
    let orig_bl = nodes[child_id].branch_len;
    let orig_u_l = nodes[u].left;
    let orig_u_r = nodes[u].right;
    let orig_c_l = nodes[child_id].left;
    let orig_c_r = nodes[child_id].right;

    let mut best_lnl = *cur_lnl;
    let mut best_choice: Option<(u8, f64)> = None;

    for swap_mode in 0..2u8 {
        nodes[u].left = orig_u_l;
        nodes[u].right = orig_u_r;
        nodes[child_id].left = orig_c_l;
        nodes[child_id].right = orig_c_r;
        nodes[child_id].branch_len = orig_bl;

        if swap_mode == 0 {
            nodes[child_id].right = Some(sib_id);
            if side == 0 {
                nodes[u].right = Some(b_id);
            } else {
                nodes[u].left = Some(b_id);
            }
        } else {
            nodes[child_id].left = Some(sib_id);
            if side == 0 {
                nodes[u].right = Some(a_id);
            } else {
                nodes[u].left = Some(a_id);
            }
        }
        if !is_valid_binary_tree(nodes.len().saturating_sub(1), nodes, n_taxa) {
            continue;
        }
        let clamped_orig = if orig_bl.is_finite() {
            orig_bl.clamp(ML_BRANCH_MIN, ML_BRANCH_MAX)
        } else {
            0.05
        };
        let mut probe_bls = [0.0f64; 3];
        let mut n_probe_bls = 0usize;
        probe_bls[n_probe_bls] = clamped_orig;
        n_probe_bls += 1;
        if clamped_orig < 0.015 {
            // Escape collapsed internal-edge trap on alternative NNI topology
            probe_bls[n_probe_bls] = 0.025;
            n_probe_bls += 1;
            probe_bls[n_probe_bls] = 0.12;
            n_probe_bls += 1;
        } else if clamped_orig > 0.15 {
            // Escape overly long wrong-topology split on alternative NNI topology
            probe_bls[n_probe_bls] = 0.005;
            n_probe_bls += 1;
            probe_bls[n_probe_bls] = 0.04;
            n_probe_bls += 1;
        }

        let mut local_best_lnl = f64::NEG_INFINITY;
        let mut local_best_bl = clamped_orig;
        for &cand_bl in &probe_bls[..n_probe_bls] {
            nodes[child_id].branch_len = cand_bl;
            let lnl_p = eval_partitioned_lnl(nodes, parts);
            if lnl_p.is_finite() && (!local_best_lnl.is_finite() || lnl_p > local_best_lnl) {
                local_best_lnl = lnl_p;
                local_best_bl = cand_bl;
            }
        }
        if local_best_lnl.is_finite() && local_best_lnl > best_lnl - 8.0 {
            let (opt_bl, opt_lnl) =
                optimize_branch_length_log_brent(local_best_bl, ML_BRANCH_MIN, ML_BRANCH_MAX, 8, |b| {
                    nodes[child_id].branch_len = b;
                    eval_partitioned_lnl(nodes, parts)
                });
            if opt_lnl.is_finite() && opt_lnl > local_best_lnl {
                local_best_lnl = opt_lnl;
                local_best_bl = opt_bl;
            }
        }
        if local_best_lnl.is_finite() && local_best_lnl > best_lnl + 1e-4 {
            best_lnl = local_best_lnl;
            best_choice = Some((swap_mode, local_best_bl));
        }
    }

    nodes[u].left = orig_u_l;
    nodes[u].right = orig_u_r;
    nodes[child_id].left = orig_c_l;
    nodes[child_id].right = orig_c_r;
    nodes[child_id].branch_len = orig_bl;

    if let Some((swap_mode, new_bl)) = best_choice {
        if swap_mode == 0 {
            nodes[child_id].right = Some(sib_id);
            if side == 0 {
                nodes[u].right = Some(b_id);
            } else {
                nodes[u].left = Some(b_id);
            }
        } else {
            nodes[child_id].left = Some(sib_id);
            if side == 0 {
                nodes[u].right = Some(a_id);
            } else {
                nodes[u].left = Some(a_id);
            }
        }
        if !is_valid_binary_tree(nodes.len().saturating_sub(1), nodes, n_taxa) {
            nodes[u].left = orig_u_l;
            nodes[u].right = orig_u_r;
            nodes[child_id].left = orig_c_l;
            nodes[child_id].right = orig_c_r;
            nodes[child_id].branch_len = orig_bl;
            return false;
        }
        nodes[child_id].branch_len = new_bl;
        *cur_lnl = best_lnl;
        true
    } else {
        nodes[u].left = orig_u_l;
        nodes[u].right = orig_u_r;
        nodes[child_id].left = orig_c_l;
        nodes[child_id].right = orig_c_r;
        nodes[child_id].branch_len = orig_bl;
        false
    }
}

fn collect_partitioned_internal_edges(
    u: usize,
    nodes: &[MlTreeNode],
    n_taxa: usize,
    out: &mut Vec<(usize, u8, usize, usize)>,
) {
    if let (Some(l), Some(r)) = (nodes[u].left, nodes[u].right) {
        if l >= n_taxa && nodes[l].left.is_some() && nodes[l].right.is_some() {
            out.push((u, 0, l, r));
            collect_partitioned_internal_edges(l, nodes, n_taxa, out);
        }
        if r >= n_taxa && nodes[r].left.is_some() && nodes[r].right.is_some() {
            out.push((u, 1, r, l));
            collect_partitioned_internal_edges(r, nodes, n_taxa, out);
        }
    }
}

fn optimize_partitioned_topology_and_branches(
    nodes: &mut [MlTreeNode],
    parts: &mut [FittedPartition],
    n_taxa: usize,
) -> (f64, usize, usize) {
    let mut eval_cnt = 0usize;
    let mut acc_cnt = 0usize;
    let root_id = nodes.len().saturating_sub(1);

    // Phase 1: Joint quartet-polished NNI + full-domain `[1e-6, 3.0]` log-Brent branch optimization
    // across all partitions in O(N·L) via the Edge-Linked Partitioned Inside-Outside Pulley engine.
    let mut cur_lnl = f64::NEG_INFINITY;
    {
        let slices = make_pulley_slices(parts);
        for pass in 0..3 {
            let prev_lnl = cur_lnl;
            let acc_before = acc_cnt;
            cur_lnl = run_partitioned_inside_outside_pulley_pass(
                nodes,
                n_taxa,
                &slices,
                PartitionPulleyMode::JointNniAndBranches,
                &mut eval_cnt,
                &mut acc_cnt,
            );
            let pass_acc = acc_cnt - acc_before;
            if pass_acc == 0 {
                if pass == 0 {
                    // Run one fast O(N·L) branch-only polish sweep to converge coupled edge lengths
                    run_partitioned_inside_outside_pulley_pass(
                        nodes,
                        n_taxa,
                        &slices,
                        PartitionPulleyMode::BranchesOnly,
                        &mut eval_cnt,
                        &mut acc_cnt,
                    );
                    break;
                }
                if !prev_lnl.is_finite() || (cur_lnl - prev_lnl) < 0.05 {
                    break;
                }
            }
        }
        debug_assert!(is_valid_binary_tree(root_id, nodes, n_taxa));
    }

    // Phase 2: Re-optimize each partition's proportional rate multiplier `r_p` over [0.05, 8.0],
    // then normalize length-weighted mean rate = 1.0
    let old_rates: Vec<f64> = parts.iter().map(|p| p.rate_r).collect();
    let nodes_ro = nodes.to_vec();
    let new_rates: Vec<(f64, f64)> = parts
        .par_iter()
        .map(|p| {
            golden_optimize_1d(
                0.05,
                8.0,
                &[0.06, 0.15, 0.35, 0.65, 1.0, 1.5, 2.4, 4.0, 6.5],
                14,
                |r| evaluate_tree_log_likelihood(&nodes_ro, &p.aln, &p.q, &p.pi, p.pinv, &p.rate_cats, r),
            )
        })
        .collect();
    for (p, (r_new, _)) in parts.iter_mut().zip(new_rates.into_iter()) {
        p.rate_r = r_new;
    }
    normalize_partition_rates_and_branches(nodes, parts);
    let max_log_rate_shift = old_rates
        .iter()
        .zip(parts.iter())
        .map(|(&r_old, p)| (p.rate_r.max(1e-6) / r_old.max(1e-6)).ln().abs())
        .fold(0.0_f64, f64::max);

    // Phase 3: If proportional partition rates shifted substantially, run an O(N·L) verification
    // Pulley NNI + branch sweep so heterotachous topology improvements are captured.
    if max_log_rate_shift > 0.15 {
        let post_acc = {
            let slices = make_pulley_slices(parts);
            let acc_before = acc_cnt;
            run_partitioned_inside_outside_pulley_pass(
                nodes,
                n_taxa,
                &slices,
                PartitionPulleyMode::JointNniAndBranches,
                &mut eval_cnt,
                &mut acc_cnt,
            );
            let delta_acc = acc_cnt - acc_before;
            if delta_acc > 0 {
                run_partitioned_inside_outside_pulley_pass(
                    nodes,
                    n_taxa,
                    &slices,
                    PartitionPulleyMode::BranchesOnly,
                    &mut eval_cnt,
                    &mut acc_cnt,
                );
            }
            delta_acc
        };
        debug_assert!(is_valid_binary_tree(root_id, nodes, n_taxa));
        if post_acc > 0 {
            normalize_partition_rates_and_branches(nodes, parts);
        }
    }

    cur_lnl = sync_fitted_partition_summaries(nodes, parts);
    (cur_lnl, eval_cnt, acc_cnt)
}

/// Evaluate individual per-locus `ModelTest` across all supermatrix partitions, optimize an edge-linked
/// proportional partitioned ML topology with $\frac{1}{L}\sum_p L_p r_p = 1.0$, and execute stratified
/// within-locus `UFBoot2` replicates alongside an unpartitioned single-model supermatrix reference.
pub fn infer_partitioned_supermatrix_ml_with_bootstrap(
    raw_aligned_strings: &[String],
    labels: &[String],
    partitions: &[PartitionLocusInput],
    b_replicates: usize,
    seed: u64,
) -> Result<PartitionedSupermatrixMlResult, String> {
    let t0 = Instant::now();
    let n_taxa = labels.len();
    if n_taxa < 4 || raw_aligned_strings.len() != n_taxa {
        return Err(format!(
            "Partitioned ML requires >= 4 taxa with matching sequence count (labels={}, seqs={})",
            n_taxa,
            raw_aligned_strings.len()
        ));
    }
    if partitions.is_empty() {
        return Err("Partitioned ML requires at least 1 locus partition".to_string());
    }
    let total_sites = raw_aligned_strings.first().map(|s| s.len()).unwrap_or(0);
    if total_sites < 12 {
        return Err(format!("Alignment too short ({total_sites} cols) for partitioned ML"));
    }

    // Step A: Unpartitioned reference model selection & ML + UFBoot2
    let full_aln = compress_alignment_and_estimate_rates(raw_aligned_strings);
    let is_binary_col = detect_binary_ry_columns(raw_aligned_strings);
    let full_col_to_pat = map_columns_to_patterns(raw_aligned_strings, &full_aln);

    let guide_fast = solve_native_ml_tree_with_fit(
        raw_aligned_strings,
        labels,
        &full_aln,
        PhyloRunModel::GtrInvGamma4Fast,
    );
    let branch_k = 2 * n_taxa.saturating_sub(3) + 1;
    let ln_sites = (total_sites as f64).ln();
    let mut best_unpart_code = "GTR+F+I+G4".to_string();
    let mut best_unpart_rm = PhyloRunModel::GtrInvGamma4Full;
    let mut best_unpart_bic = f64::INFINITY;
    let unpart_candidates: Vec<(&str, PhyloRunModel, f64)> = CANDIDATE_MODELS
        .par_iter()
        .map(|&(code, k_m, rm, no_inv)| {
            let (q, pi, pinv, cats, _lnl) = optimize_substitution_model_on_tree_parallel(
                &guide_fast.nodes,
                &full_aln,
                rm,
                no_inv,
            );
            let exact_l = evaluate_tree_log_likelihood(&guide_fast.nodes, &full_aln, &q, &pi, pinv, &cats, 1.0);
            let k_tot = branch_k + k_m;
            let bic = -2.0 * exact_l + (k_tot as f64) * ln_sites;
            let resolved_rm = if code == "GTR+F+G4" {
                PhyloRunModel::GtrInvGamma4Full
            } else {
                rm
            };
            (code, resolved_rm, bic)
        })
        .collect();
    for (code, resolved_rm, bic) in unpart_candidates {
        if bic < best_unpart_bic {
            best_unpart_bic = bic;
            best_unpart_code = code.to_string();
            best_unpart_rm = resolved_rm;
        }
    }

    let (unpart_metrics, unpart_boot, guide_fit) =
        infer_native_ml_tree_with_bootstrap_returning_fit(
            raw_aligned_strings,
            labels,
            best_unpart_rm,
            b_replicates,
            seed ^ 0x1111,
            Some((&full_aln, &is_binary_col, &full_col_to_pat)),
        )?;
    let guide_nodes = guide_fit.nodes.clone();

    // Step B: Parallel per-locus individual ModelTest on each partition
    let mt_bar = crate::progress_util::AtomicProgressBar::new(
        "Stage 3 Partitioned ModelTest",
        partitions.len(),
    );
    mt_bar.start(&format!("{} loci x 8 candidate models", partitions.len()));
    let mut fitted_parts: Vec<FittedPartition> = partitions
        .par_iter()
        .enumerate()
        .map(|(_pi, part_in)| {
            let tp = Instant::now();
            let s0 = part_in.start_col_1based.saturating_sub(1).min(total_sites);
            let e0 = part_in.end_col_1based.min(total_sites).max(s0);
            let len_bp = e0.saturating_sub(s0).max(1);
            let seqs_p: Vec<String> = raw_aligned_strings
                .iter()
                .map(|row| {
                    let bytes = row.as_bytes();
                    if e0 <= bytes.len() {
                        String::from_utf8_lossy(&bytes[s0..e0]).into_owned()
                    } else {
                        "-".repeat(len_bp)
                    }
                })
                .collect();
            let aln_p = compress_alignment_and_estimate_rates(&seqs_p);
            let col_to_pat = map_columns_to_patterns(&seqs_p, &aln_p);
            let (taxa_with_data, gc_or_purine_pct, rcfv_locus) = compute_locus_composition_stats(&seqs_p);

            let is_ry_slice = detect_binary_ry_columns(&seqs_p).into_iter().any(|b| b);
            let alphabet_mode = if part_in.protein_coding && is_ry_slice {
                "RY3 (Codon Pos3 Binary + Pos1/2 4-State)".to_string()
            } else {
                "4-State Nucleotide".to_string()
            };

            struct EvalModel {
                score: LocusCandidateModelScore,
                rm: PhyloRunModel,
                no_inv: bool,
                q: [[f64; 4]; 4],
                pi: [f64; 4],
                pinv: f64,
                cats: Vec<(f64, f64)>,
            }
            let ln_lp = (len_bp as f64).ln();
            let rate_grid = [0.14_f64, 0.30, 0.55, 0.80, 1.0, 1.35, 1.9, 2.8, 4.1];

            let mut evals: Vec<EvalModel> = CANDIDATE_MODELS
                .par_iter()
                .map(|&(mcode, k_sub, rm, force_no_inv)| {
                    let (q0, pi0) = build_rate_matrix_q_for_run_model(rm, &aln_p);
                    let rate_rm0 = if force_no_inv && matches!(rm, PhyloRunModel::GtrInvGamma4Full) {
                        PhyloRunModel::K80Gamma4
                    } else {
                        rm
                    };
                    let (pinv0, cats0) = build_rate_cats_from_params(
                        rate_rm0,
                        0.50,
                        if force_no_inv { 0.0 } else { 0.24 },
                        0.68,
                        0.08,
                    );
                    let (r0, _) = golden_optimize_1d(0.08, 4.50, &rate_grid, 10, |r| {
                        evaluate_tree_log_likelihood(&guide_nodes, &aln_p, &q0, &pi0, pinv0, &cats0, r)
                    });
                    let mut scaled_nodes = guide_nodes.clone();
                    let g_root = scaled_nodes.len().saturating_sub(1);
                    for (ni, nd) in scaled_nodes.iter_mut().enumerate() {
                        if ni != g_root {
                            nd.branch_len = (nd.branch_len * r0).clamp(1e-5, 4.0);
                        }
                    }
                    let (q_opt, pi_opt, pinv_opt, cats_opt, _) =
                        optimize_substitution_model_on_tree_parallel(&scaled_nodes, &aln_p, rm, force_no_inv);
                    let (r_opt, lnl_opt) = golden_optimize_1d(0.08, 4.50, &rate_grid, 14, |r| {
                        evaluate_tree_log_likelihood(
                            &guide_nodes,
                            &aln_p,
                            &q_opt,
                            &pi_opt,
                            pinv_opt,
                            &cats_opt,
                            r,
                        )
                    });
                    let k_eff = (k_sub + 1) as f64;
                    let aic = round4(-2.0 * lnl_opt + 2.0 * k_eff);
                    let bic = round4(-2.0 * lnl_opt + k_eff * ln_lp);
                    EvalModel {
                        score: LocusCandidateModelScore {
                            model_code: mcode.to_string(),
                            k_subst_params: k_sub,
                            rate_multiplier: round4(r_opt),
                            ln_l: round4(lnl_opt),
                            aic,
                            bic,
                            delta_bic: 0.0,
                        },
                        rm,
                        no_inv: force_no_inv,
                        q: q_opt,
                        pi: pi_opt,
                        pinv: pinv_opt,
                        cats: cats_opt,
                    }
                })
                .collect();

            evals.sort_by(|a, b| {
                crate::prng_util::cmp_f64_asc_nan_last(a.score.bic, b.score.bic)
                    .then_with(|| crate::prng_util::cmp_f64_desc_nan_last(a.score.ln_l, b.score.ln_l))
                    .then_with(|| a.score.k_subst_params.cmp(&b.score.k_subst_params))
            });
            let min_bic = evals.first().map(|e| e.score.bic).unwrap_or(0.0);
            for ev in &mut evals {
                ev.score.delta_bic = round4((ev.score.bic - min_bic).max(0.0));
            }
            let win = &evals[0];
            let runner_up = evals.get(1).unwrap_or(win);
            let (kappa_ti_tv, gamma_or_freerate_summary) = summarize_rate_cats_and_kappa(
                &win.score.model_code,
                &win.q,
                &win.pi,
                win.pinv,
                &win.cats,
                aln_p.kappa_overall,
            );
            let dur_ms = round4(tp.elapsed().as_secs_f64() * 1000.0);
            let all_models: Vec<LocusCandidateModelScore> = evals.iter().map(|e| e.score.clone()).collect();
            let summary = PerLocusModelTestSummary {
                locus_name: part_in.locus_name.clone(),
                locus_class: part_in.locus_class.clone(),
                alphabet_mode,
                start_col_1based: part_in.start_col_1based,
                end_col_1based: part_in.end_col_1based,
                length_bp: len_bp,
                taxa_with_data,
                distinct_patterns: aln_p.patterns.len(),
                invariant_fraction: round4(aln_p.invariant_fraction),
                gc_or_purine_pct,
                rcfv_locus,
                winning_model_code: win.score.model_code.clone(),
                runner_up_model_code: runner_up.score.model_code.clone(),
                delta_bic_vs_runner_up: runner_up.score.delta_bic,
                proportional_rate_r: win.score.rate_multiplier,
                kappa_ti_tv,
                pinv: round4(win.pinv),
                gamma_or_freerate_summary,
                locus_ln_l: win.score.ln_l,
                locus_aic: win.score.aic,
                locus_bic: win.score.bic,
                duration_ms: dur_ms,
                all_models,
            };

            mt_bar.inc(&format!(
                "{} -> {} (r={:.2})",
                part_in.locus_name, win.score.model_code, win.score.rate_multiplier
            ));
            FittedPartition {
                input: part_in.clone(),
                _seqs: seqs_p,
                aln: aln_p,
                col_to_pat,
                _winning_code: win.score.model_code.clone(),
                winning_k_subst: win.score.k_subst_params,
                _winning_rm: win.rm,
                _winning_force_no_inv: win.no_inv,
                q: win.q,
                pi: win.pi,
                pinv: win.pinv,
                rate_cats: win.cats.clone(),
                rate_r: win.score.rate_multiplier,
                locus_ln_l: win.score.ln_l,
                summary,
            }
        })
        .collect();
    mt_bar.finish(&format!("{} partitions fitted", fitted_parts.len()));

    // Normalize initial rates so length-weighted mean == 1.0 before edge-linked topology polish
    let mut part_nodes = guide_nodes.clone();
    normalize_partition_rates_and_branches(&mut part_nodes, &mut fitted_parts);

    // Step C: Edge-Linked Partitioned Topology NNI + Coordinate Branch-Length & Rate-Multiplier Polish
    let (mut part_exact_lnl, mut nni_eval, mut nni_acc) =
        optimize_partitioned_topology_and_branches(&mut part_nodes, &mut fitted_parts, n_taxa);

    // Step D: Seo (2008) Two-Stage Multilocus (GENESITE) Partitioned UFBoot2 + Self-Consistency Gate
    let partitioned_bootstrap = run_partitioned_genesite_ufboot_stage(
        &mut part_nodes,
        &mut fitted_parts,
        &mut part_exact_lnl,
        &mut nni_eval,
        &mut nni_acc,
        raw_aligned_strings,
        labels,
        &full_aln,
        &is_binary_col,
        &full_col_to_pat,
        best_unpart_rm,
        &guide_fit.q,
        &guide_fit.pi,
        guide_fit.pinv,
        &guide_fit.rate_cats,
        true,
        b_replicates,
        seed,
        t0,
    )?;

    // Final exact parameter counts and information criteria (syncing per-locus summaries to the final tree)
    part_exact_lnl = sync_fitted_partition_summaries(&part_nodes, &mut fitted_parts);
    let n_partitions = fitted_parts.len();
    let sum_k_subst: usize = fitted_parts.iter().map(|p| p.winning_k_subst).sum();
    let unrooted_branches = 2 * n_taxa.saturating_sub(3);
    let partitioned_free_params_k = unrooted_branches + n_partitions.saturating_sub(1) + sum_k_subst;
    let partitioned_ln_l = round4(part_exact_lnl);
    let partitioned_aic = round4(-2.0 * partitioned_ln_l + 2.0 * (partitioned_free_params_k as f64));
    let partitioned_bic = round4(-2.0 * partitioned_ln_l + (partitioned_free_params_k as f64) * ln_sites);

    let total_dur_ms = round4(t0.elapsed().as_secs_f64() * 1000.0);
    let mut part_metrics = finalize_tree_metrics(
        "Native Rust Edge-Linked Partitioned ML",
        best_unpart_rm,
        n_taxa,
        total_sites,
        total_dur_ms,
        &part_nodes,
        partitioned_ln_l,
        nni_eval,
        nni_acc,
    );
    let root_id = part_nodes.len().saturating_sub(1);
    part_metrics.run_model_code = format!("Partitioned ({}-Locus BIC)", n_partitions);
    part_metrics.free_parameters_k = partitioned_free_params_k;
    part_metrics.aic = partitioned_aic;
    part_metrics.bic = partitioned_bic;
    part_metrics.mean_branch_support_pct = partitioned_bootstrap.mean_split_support_pct;
    part_metrics.newick_tree = format!("{};", format_ml_newick(&part_nodes, root_id));

    let unpartitioned_free_params_k = unpart_metrics.free_parameters_k;
    let unpartitioned_ln_l = unpart_metrics.ln_l;
    let unpartitioned_aic = unpart_metrics.aic;
    let unpartitioned_bic = unpart_metrics.bic;
    let per_locus_models: Vec<PerLocusModelTestSummary> =
        fitted_parts.into_iter().map(|p| p.summary).collect();

    Ok(PartitionedSupermatrixMlResult {
        per_locus_models,
        n_taxa,
        n_partitions,
        total_sites,
        partitioned_free_params_k,
        partitioned_ln_l,
        partitioned_aic,
        partitioned_bic,
        unpartitioned_best_model: best_unpart_code,
        unpartitioned_free_params_k,
        unpartitioned_ln_l,
        unpartitioned_aic,
        unpartitioned_bic,
        delta_ln_l_partitioned_minus_unpartitioned: round4(partitioned_ln_l - unpartitioned_ln_l),
        delta_bic_partitioned_minus_unpartitioned: round4(partitioned_bic - unpartitioned_bic),
        partitioned_metrics: part_metrics,
        partitioned_bootstrap,
        unpartitioned_metrics: unpart_metrics,
        unpartitioned_bootstrap: unpart_boot,
        total_duration_ms: total_dur_ms,
    })
}

fn eval_partitioned_lnl_seq(nodes: &[MlTreeNode], parts: &[FittedPartition]) -> f64 {
    parts
        .iter()
        .map(|p| {
            evaluate_tree_log_likelihood_seq(
                nodes,
                &p.aln,
                &p.q,
                &p.pi,
                p.pinv,
                &p.rate_cats,
                p.rate_r,
            )
        })
        .sum()
}

#[allow(clippy::too_many_arguments)]
fn run_partitioned_genesite_ufboot_stage(
    part_nodes: &mut Vec<MlTreeNode>,
    fitted_parts: &mut [FittedPartition],
    part_exact_lnl: &mut f64,
    nni_eval: &mut usize,
    nni_acc: &mut usize,
    raw_aligned_strings: &[String],
    labels: &[String],
    full_aln: &CompressedAlignment,
    is_binary_col: &[bool],
    full_col_to_pat: &[usize],
    best_unpart_rm: PhyloRunModel,
    guide_q: &[[f64; 4]; 4],
    guide_pi: &[f64; 4],
    guide_pinv: f64,
    guide_cats: &[(f64, f64)],
    allow_topology_promotion: bool,
    b_replicates: usize,
    seed: u64,
    t0: Instant,
) -> Result<MlBootstrapReport, String> {
    let n_taxa = labels.len();
    let total_sites = raw_aligned_strings.first().map(|s| s.len()).unwrap_or(0);
    let n_pats_full = full_aln.patterns.len();
    let (init_q_full, init_pi_full) = build_rate_matrix_q_for_run_model(best_unpart_rm, full_aln);
    let (init_pinv_full, init_cats_full) =
        build_rate_cats_from_params(best_unpart_rm, 0.30, 0.0, 0.68, 0.06);

    let binary_ry_columns_detected = is_binary_col.iter().filter(|&&b| b).count();
    let four_state_columns_detected = is_binary_col.len().saturating_sub(binary_ry_columns_detected);

    let root_init = part_nodes.len().saturating_sub(1);
    let mut ref_int_edges = Vec::with_capacity(n_taxa);
    collect_partitioned_internal_edges(root_init, part_nodes, n_taxa, &mut ref_int_edges);
    let (_, orig_ref_split_set) = extract_canonical_splits_from_ml_nodes(part_nodes, n_taxa);

    let use_genesite = fitted_parts.len() >= 3;
    let m_explore = if b_replicates == 0 {
        0usize
    } else {
        (2 * ref_int_edges.len() + 24).clamp(36, 156)
    };

    // Explore candidate topologies strictly on out-of-sample GENESITE bootstrap alignments (zero w^0 pre-seeding)
    let explored_trees: Vec<(Vec<MlTreeNode>, bool)> = (0..m_explore)
        .into_par_iter()
        .map(|m| {
            if m < 2 * ref_int_edges.len() {
                let (u, side, child_id, sib_id) = ref_int_edges[m / 2];
                let swap_mode = (m % 2) as u8;
                let mut cand = part_nodes.clone();
                if let (Some(a_id), Some(b_id)) = (cand[child_id].left, cand[child_id].right) {
                    if swap_mode == 0 {
                        cand[child_id].right = Some(sib_id);
                        if side == 0 {
                            cand[u].right = Some(b_id);
                        } else {
                            cand[u].left = Some(b_id);
                        }
                    } else {
                        cand[child_id].left = Some(sib_id);
                        if side == 0 {
                            cand[u].right = Some(a_id);
                        } else {
                            cand[u].left = Some(a_id);
                        }
                    }
                    if is_valid_binary_tree(cand.len().saturating_sub(1), &cand, n_taxa) {
                        return (cand, false);
                    }
                }
                return (part_nodes.clone(), false);
            }

            let mut rng = DeterministicLcg64::new(splitmix64(seed ^ 0x5041_5254_u64 ^ (m as u64 + 1)));
            let n_p = fitted_parts.len();
            let mut locus_mult = vec![1usize; n_p];
            if use_genesite {
                locus_mult.fill(0);
                for _ in 0..n_p {
                    let pick = rng.gen_range_usize(n_p);
                    locus_mult[pick] += 1;
                }
            }
            let mut col_w = vec![0u16; total_sites];
            let mut pat_w = vec![0.0f64; n_pats_full];
            for (pi, p) in fitted_parts.iter().enumerate() {
                let mult = locus_mult[pi];
                if mult == 0 {
                    continue;
                }
                let s0 = p.input.start_col_1based.saturating_sub(1).min(total_sites);
                let l_p = p.aln.n_sites.max(1);
                let n_draws = mult * l_p;
                for _ in 0..n_draws {
                    let off = rng.gen_range_usize(l_p);
                    let c = (s0 + off).min(total_sites.saturating_sub(1));
                    col_w[c] = col_w[c].saturating_add(1);
                    pat_w[full_col_to_pat[c]] += 1.0;
                }
            }

            let g = m - 2 * ref_int_edges.len();
            if g < 8 {
                let aln_rep = compact_weighted_alignment(full_aln, &pat_w);
                let mut cand = if g == 0 {
                    part_nodes.clone()
                } else {
                    apply_stochastic_nni_perturbation(part_nodes, n_taxa, g % 4 + 1, &mut rng)
                };
                let mut ev = 0usize;
                let mut acc = 0usize;
                run_inside_outside_pulley_pass(
                    &mut cand,
                    n_taxa,
                    &aln_rep,
                    guide_q,
                    guide_pi,
                    guide_pinv,
                    guide_cats,
                    true,
                    &mut ev,
                    &mut acc,
                );
                (cand, g > 0)
            } else if g < 16 {
                let aln_rep = compact_weighted_alignment(full_aln, &pat_w);
                let cands = build_weighted_bionj_pool(
                    raw_aligned_strings,
                    labels,
                    best_unpart_rm,
                    None,
                    Some(&col_w),
                    is_binary_col,
                    &[0, 1, 2],
                );
                let mut best_n = part_nodes.clone();
                let mut best_l = f64::NEG_INFINITY;
                for (_, mut cn) in cands {
                    let mut ev = 0usize;
                    let mut acc = 0usize;
                    let lnl = run_inside_outside_pulley_pass(
                        &mut cn,
                        n_taxa,
                        &aln_rep,
                        &init_q_full,
                        &init_pi_full,
                        init_pinv_full,
                        &init_cats_full,
                        true,
                        &mut ev,
                        &mut acc,
                    );
                    if lnl > best_l || best_l.is_infinite() {
                        best_l = lnl;
                        best_n = cn;
                    }
                }
                (best_n, true)
            } else {
                let aln_rep = compact_weighted_alignment(full_aln, &pat_w);
                let n_swaps = 2 + (g % 5) * 2;
                let mut cand = apply_stochastic_nni_perturbation(part_nodes, n_taxa, n_swaps, &mut rng);
                let mut ev = 0usize;
                for _ in 0..2 {
                    let mut acc = 0usize;
                    run_inside_outside_pulley_pass(
                        &mut cand,
                        n_taxa,
                        &aln_rep,
                        guide_q,
                        guide_pi,
                        guide_pinv,
                        guide_cats,
                        true,
                        &mut ev,
                        &mut acc,
                    );
                    if acc == 0 {
                        break;
                    }
                }
                (cand, true)
            }
        })
        .collect();

    struct PartBootCand {
        nodes: Vec<MlTreeNode>,
        splits: BTreeSet<Vec<u64>>,
        ell_by_part: Vec<Vec<f64>>,
        exact_lnl: f64,
    }

    let mut seen_topologies: HashSet<BTreeSet<Vec<u64>>> = HashSet::with_capacity(m_explore);
    let mut unique_trees: Vec<(Vec<MlTreeNode>, BTreeSet<Vec<u64>>, bool)> = Vec::with_capacity(m_explore);
    for (cand, from_guide) in explored_trees {
        let (_, sp) = extract_canonical_splits_from_ml_nodes(&cand, n_taxa);
        if seen_topologies.insert(sp.clone()) {
            unique_trees.push((cand, sp, from_guide));
        }
    }

    let inner_par = unique_trees.len() < rayon::current_num_threads();
    let mut bank: Vec<PartBootCand> = unique_trees
        .into_par_iter()
        .map(|(mut nodes, splits, from_guide)| {
            if from_guide {
                let mut ev_b = 0usize;
                let mut acc_b = 0usize;
                run_inside_outside_pulley_pass(
                    &mut nodes,
                    n_taxa,
                    full_aln,
                    guide_q,
                    guide_pi,
                    guide_pinv,
                    guide_cats,
                    false,
                    &mut ev_b,
                    &mut acc_b,
                );
            }
            // Optimize any rearranged internal edges directly under partitioned likelihood so candidate
            // topologies compete on equal footing with part_nodes without unpartitioned branch-length bias
            let (cand_split_entries, _) = extract_canonical_splits_from_ml_nodes(&nodes, n_taxa);
            let novel_edges: Vec<usize> = cand_split_entries
                .into_iter()
                .filter(|(sp, _)| !orig_ref_split_set.contains(sp))
                .flat_map(|(_, nids)| nids)
                .collect();
            if !novel_edges.is_empty() && novel_edges.len() <= 3 {
                let mut cur_l = eval_partitioned_lnl_seq(&nodes, fitted_parts);
                for ei in novel_edges {
                    if ei < nodes.len().saturating_sub(1) {
                        let b0 = nodes[ei].branch_len.clamp(1e-5, 2.5);
                        let mut best_b = b0;
                        let mut best_l = cur_l;
                        for &mult in &[0.38_f64, 1.65_f64] {
                            nodes[ei].branch_len = (b0 * mult).clamp(1e-5, 3.5);
                            let l = eval_partitioned_lnl_seq(&nodes, fitted_parts);
                            if l > best_l {
                                best_l = l;
                                best_b = nodes[ei].branch_len;
                            }
                        }
                        nodes[ei].branch_len = best_b;
                        cur_l = best_l;
                    }
                }
            }
            let ell_by_part: Vec<Vec<f64>> = {
                let maybe_gpu = if crate::gpu_phylo::gpu_backend_info().is_some() {
                    let p_mats_by_part: Vec<Vec<Vec<[[f64; 4]; 4]>>> = fitted_parts
                        .iter()
                        .map(|p| build_transition_prob_mats(&nodes, &p.q, &p.rate_cats, p.rate_r))
                        .collect();
                    let gpu_slices: Vec<crate::gpu_phylo::GpuPartitionSlice<'_>> = fitted_parts
                        .iter()
                        .zip(p_mats_by_part.iter())
                        .map(|(p, pm)| crate::gpu_phylo::GpuPartitionSlice {
                            aln: &p.aln,
                            p_mats: pm,
                            pi: &p.pi,
                            pinv: p.pinv,
                            rate_cats: &p.rate_cats,
                        })
                        .collect();
                    crate::gpu_phylo::try_eval_partitioned_site_lnls_gpu(&nodes, &gpu_slices)
                } else {
                    None
                };
                if let Some(gpu_ell) = maybe_gpu {
                    gpu_ell
                } else {
                    let score_part = |p: &FittedPartition| {
                        evaluate_site_pattern_lnls(
                            &nodes,
                            &p.aln,
                            &p.q,
                            &p.pi,
                            p.pinv,
                            &p.rate_cats,
                            p.rate_r,
                            inner_par,
                        )
                    };
                    if inner_par {
                        fitted_parts.par_iter().map(score_part).collect()
                    } else {
                        fitted_parts.iter().map(score_part).collect()
                    }
                }
            };
            let exact_lnl: f64 = ell_by_part
                .iter()
                .zip(fitted_parts.iter())
                .map(|(ell, p)| {
                    ell.iter()
                        .zip(p.aln.weights.iter())
                        .map(|(&lp, &w)| if w > 0.0 { w * lp } else { 0.0 })
                        .sum::<f64>()
                })
                .sum();
            PartBootCand {
                nodes,
                splits,
                ell_by_part,
                exact_lnl,
            }
        })
        .collect();

    if allow_topology_promotion {
        if let Some(best_c) = bank
            .iter()
            .max_by(|a, b| crate::prng_util::cmp_f64_asc_nan_first(a.exact_lnl, b.exact_lnl))
        {
            if best_c.exact_lnl.is_finite() && best_c.exact_lnl > *part_exact_lnl + 1e-4 {
                *part_nodes = best_c.nodes.clone();
                normalize_partition_rates_and_branches(part_nodes, fitted_parts);
                *part_exact_lnl = eval_partitioned_lnl(part_nodes, fitted_parts);
            }
        }
    }

    // Identity-replicate & partitioned NNI stationarity self-consistency gate (O(N·L) Pulley)
    let mut id_nodes = part_nodes.clone();
    let id_acc_before = *nni_acc;
    let id_pulley_lnl = {
        let slices = make_pulley_slices(fitted_parts);
        run_partitioned_inside_outside_pulley_pass(
            &mut id_nodes,
            n_taxa,
            &slices,
            PartitionPulleyMode::NniStationarityOnly,
            nni_eval,
            nni_acc,
        )
    };
    let id_lnl = if *nni_acc == id_acc_before {
        *part_exact_lnl
    } else if id_pulley_lnl.is_finite() {
        id_pulley_lnl
    } else {
        eval_partitioned_lnl(&id_nodes, fitted_parts)
    };
    let (mut ref_split_entries, ref_split_set) =
        extract_canonical_splits_from_ml_nodes(part_nodes, n_taxa);
    let (_, id_split_set) = extract_canonical_splits_from_ml_nodes(&id_nodes, n_taxa);
    let (identity_replicate_rf_distance, identity_replicate_concordance_pct) =
        canonical_split_concordance_and_rf(&ref_split_set, &id_split_set);
    let st_gain = (id_lnl - *part_exact_lnl).max(0.0);
    let lnl_deficit_nats = (id_lnl - *part_exact_lnl).max(0.0);
    let max_allowed_deficit = ((total_sites as f64) * 0.03).max(8.0);
    let estimator_self_consistent = lnl_deficit_nats <= max_allowed_deficit
        && (identity_replicate_concordance_pct >= 85.0 || st_gain <= 2.0);
    if allow_topology_promotion && id_lnl.is_finite() && id_lnl > *part_exact_lnl + 1e-4 {
        *part_nodes = id_nodes;
        *part_exact_lnl = id_lnl;
        let (promoted_entries, promoted_splits) =
            extract_canonical_splits_from_ml_nodes(part_nodes, n_taxa);
        ref_split_entries = promoted_entries;
        // Ensure the strictly higher-likelihood promoted topology is scored in the RELL bank
        // (updating an inferior-lnL duplicate or appending if discovered via multi-step NNI).
        let promoted_ell: Vec<Vec<f64>> = fitted_parts
            .par_iter()
            .map(|p| {
                evaluate_site_pattern_lnls(
                    part_nodes,
                    &p.aln,
                    &p.q,
                    &p.pi,
                    p.pinv,
                    &p.rate_cats,
                    p.rate_r,
                    false,
                )
            })
            .collect();
        if let Some(existing) = bank.iter_mut().find(|c| c.splits == promoted_splits) {
            if id_lnl > existing.exact_lnl {
                existing.nodes = part_nodes.clone();
                existing.ell_by_part = promoted_ell;
                existing.exact_lnl = id_lnl;
            }
        } else {
            bank.push(PartBootCand {
                nodes: part_nodes.clone(),
                splits: promoted_splits,
                ell_by_part: promoted_ell,
                exact_lnl: id_lnl,
            });
        }
    }
    if ref_split_entries.len() >= 3 && !estimator_self_consistent {
        return Err(format!(
            "Partitioned ML bootstrap estimator mismatch: concordance {:.2}% (RF={}, gain={:.2} nats)",
            identity_replicate_concordance_pct, identity_replicate_rf_distance, st_gain
        ));
    }

    // Enforce internal-node unlabeled invariant (`MlTreeNode.label == None` on all non-leaf nodes)
    for nd in part_nodes.iter_mut().skip(n_taxa) {
        nd.label = None;
    }

    // Seo (2008) Two-Stage GENESITE RELL UFBoot2 scoring across 0..b_replicates
    // using contiguous flat pattern-likelihood & column-offset buffers and zero-allocation
    // thread-local worker scratch workspaces.
    let n_splits = ref_split_entries.len();
    let (mean_split_support_pct, min_split_support_pct, max_split_support_pct, split_support_pct_by_mask) =
        if b_replicates == 0 || n_splits == 0 {
            (
                100.0,
                100.0,
                100.0,
                ref_split_entries.iter().map(|(m, _)| (m.clone(), 100.0)).collect(),
            )
        } else {
            let part_site_lens: Vec<usize> =
                fitted_parts.iter().map(|p| p.aln.n_sites.max(1)).collect();
            let part_pat_lens: Vec<usize> =
                fitted_parts.iter().map(|p| p.aln.patterns.len()).collect();
            let part_col_maps: Vec<&[usize]> =
                fitted_parts.iter().map(|p| p.col_to_pat.as_slice()).collect();
            let cand_ell_slices: Vec<&[Vec<f64>]> =
                bank.iter().map(|c| c.ell_by_part.as_slice()).collect();
            let cand_split_sets: Vec<&BTreeSet<Vec<u64>>> =
                bank.iter().map(|c| &c.splits).collect();
            let ref_masks: Vec<&Vec<u64>> =
                ref_split_entries.iter().map(|(m, _)| m).collect();

            let counts = score_genesite_rell_replicates_flat(
                &part_site_lens,
                &part_pat_lens,
                &part_col_maps,
                &cand_ell_slices,
                &cand_split_sets,
                &ref_masks,
                use_genesite,
                b_replicates,
                seed,
            );

            let mut out_pairs = Vec::with_capacity(n_splits);
            let mut sum_pct = 0.0f64;
            let mut min_pct = 100.0f64;
            let mut max_pct = 0.0f64;
            for (i, (mask, node_indices)) in ref_split_entries.into_iter().enumerate() {
                let pct = round4((counts[i] as f64 / b_replicates as f64) * 100.0);
                sum_pct += pct;
                min_pct = min_pct.min(pct);
                max_pct = max_pct.max(pct);
                for &ni in &node_indices {
                    if ni < part_nodes.len() {
                        part_nodes[ni].support_pct = pct;
                    }
                }
                out_pairs.push((mask, pct));
            }
            (
                round4(sum_pct / (n_splits as f64)),
                round4(min_pct),
                round4(max_pct),
                out_pairs,
            )
        };

    let n_partitions = fitted_parts.len();
    let dur_ms = round4(t0.elapsed().as_secs_f64() * 1000.0);
    Ok(MlBootstrapReport {
        b_replicates,
        estimator_model_code: if use_genesite {
            format!("Edge-Linked Partitioned GENESITE ({} Loci)", n_partitions)
        } else {
            format!("Edge-Linked Partitioned ({} Loci)", n_partitions)
        },
        binary_ry_columns_detected,
        four_state_columns_detected,
        nontrivial_reference_splits: n_splits,
        mean_split_support_pct,
        min_split_support_pct,
        max_split_support_pct,
        identity_replicate_concordance_pct,
        identity_replicate_rf_distance,
        estimator_self_consistent,
        duration_ms: dur_ms,
        split_support_pct_by_mask,
    })
}

/// Flattened, cache-friendly Seo (2008) two-stage multilocus (`GENESITE`) RELL bootstrap scorer.
///
/// Packs all candidate × partition site-pattern log-likelihood vectors into a single contiguous
/// row-major `[f64]` matrix (`n_cands × total_pats`), pre-offsets per-locus column-to-pattern
/// lookup tables into a flat `[u32]` array, precomputes the `n_cands × n_splits` split-membership
/// bitmatrix once outside the `0..b_replicates` loop, and reuses thread-local Rayon worker
/// scratch buffers (`fold`/`reduce`) so zero heap allocations occur per bootstrap replicate.
#[allow(clippy::too_many_arguments)]
fn score_genesite_rell_replicates_flat(
    part_site_lens: &[usize],
    part_pat_lens: &[usize],
    part_col_maps: &[&[usize]],
    cand_ell_by_part: &[&[Vec<f64>]],
    cand_split_sets: &[&BTreeSet<Vec<u64>>],
    ref_split_masks: &[&Vec<u64>],
    use_genesite: bool,
    b_replicates: usize,
    seed: u64,
) -> Vec<usize> {
    let n_parts = part_site_lens.len();
    let n_cands = cand_ell_by_part.len();
    let n_splits = ref_split_masks.len();
    if b_replicates == 0 || n_cands == 0 || n_splits == 0 || n_parts == 0 {
        return vec![0usize; n_splits];
    }

    let mut part_pat_offsets = Vec::with_capacity(n_parts + 1);
    let mut part_col_offsets = Vec::with_capacity(n_parts + 1);
    part_pat_offsets.push(0usize);
    part_col_offsets.push(0usize);
    for pi in 0..n_parts {
        let next_pat = part_pat_offsets[pi] + part_pat_lens[pi];
        let next_col = part_col_offsets[pi] + part_site_lens[pi].max(1);
        part_pat_offsets.push(next_pat);
        part_col_offsets.push(next_col);
    }
    let total_pats = part_pat_offsets[n_parts];
    let total_cols = part_col_offsets[n_parts];

    // Precompute flat column -> global pattern index (`u32::MAX` sentinel if out of bounds)
    let mut flat_col_to_global_pat = vec![u32::MAX; total_cols];
    for pi in 0..n_parts {
        let pat_off = part_pat_offsets[pi];
        let pat_len = part_pat_lens[pi];
        let col_off = part_col_offsets[pi];
        let l_p = part_site_lens[pi].max(1);
        let col_map = part_col_maps[pi];
        for col in 0..l_p {
            let pat_i = col_map.get(col).copied().unwrap_or(0);
            if pat_i < pat_len {
                flat_col_to_global_pat[col_off + col] = (pat_off + pat_i) as u32;
            }
        }
    }

    // Flatten `cand_ell_by_part[k][pi][pat_i]` into contiguous row-major `n_cands × total_pats`
    let mut flat_cand_ell = vec![-690.7755278982137_f64; n_cands * total_pats];
    for (k, ell_parts) in cand_ell_by_part.iter().enumerate() {
        let row_base = k * total_pats;
        for pi in 0..n_parts.min(ell_parts.len()) {
            let pat_off = part_pat_offsets[pi];
            let pat_len = part_pat_lens[pi];
            let src = &ell_parts[pi];
            let copy_len = pat_len.min(src.len());
            let dst = &mut flat_cand_ell[(row_base + pat_off)..(row_base + pat_off + copy_len)];
            for j in 0..copy_len {
                let v = src[j];
                dst[j] = if v.is_finite() {
                    v
                } else {
                    -690.7755278982137
                };
            }
        }
    }

    // Precompute `n_cands × n_splits` split-membership table (eliminates BTreeSet lookups per replicate)
    let mut cand_ref_split_hits = vec![0u8; n_cands * n_splits];
    for (k, c_splits) in cand_split_sets.iter().enumerate() {
        let row = &mut cand_ref_split_hits[(k * n_splits)..((k + 1) * n_splits)];
        for (s, &mask) in ref_split_masks.iter().enumerate() {
            row[s] = u8::from(c_splits.contains(mask));
        }
    }

    struct GenesiteRellWorkerScratch {
        locus_draws: Vec<usize>,
        flat_w: Vec<f64>,
        active_ranges: Vec<(usize, usize)>,
        scores: Vec<f64>,
        tied: Vec<usize>,
        split_counts: Vec<usize>,
    }

    impl GenesiteRellWorkerScratch {
        fn new(n_parts: usize, total_pats: usize, n_cands: usize, n_splits: usize) -> Self {
            Self {
                locus_draws: vec![0usize; n_parts],
                flat_w: vec![0.0f64; total_pats],
                active_ranges: Vec::with_capacity(n_parts),
                scores: vec![0.0f64; n_cands],
                tied: Vec::with_capacity(8),
                split_counts: vec![0usize; n_splits],
            }
        }
    }

    (0..b_replicates)
        .into_par_iter()
        .fold(
            || GenesiteRellWorkerScratch::new(n_parts, total_pats, n_cands, n_splits),
            |mut sc, rep| {
                let mut rng = DeterministicLcg64::new(splitmix64(
                    seed ^ 0x5245_4C4C_u64 ^ (rep as u64 + 1),
                ));
                if use_genesite {
                    sc.locus_draws.fill(0);
                    for _ in 0..n_parts {
                        sc.locus_draws[rng.gen_range_usize(n_parts)] += 1;
                    }
                } else {
                    sc.locus_draws.fill(1);
                }

                sc.active_ranges.clear();
                for pi in 0..n_parts {
                    let mult = sc.locus_draws[pi];
                    if mult == 0 {
                        continue;
                    }
                    let p_start = part_pat_offsets[pi];
                    let p_end = part_pat_offsets[pi + 1];
                    sc.flat_w[p_start..p_end].fill(0.0);

                    let l_p = part_site_lens[pi].max(1);
                    let c_start = part_col_offsets[pi];
                    let col_map = &flat_col_to_global_pat[c_start..(c_start + l_p)];
                    let n_draws = mult * l_p;
                    for _ in 0..n_draws {
                        let col = rng.gen_range_usize(l_p);
                        let g_pat = col_map[col];
                        if g_pat != u32::MAX {
                            sc.flat_w[g_pat as usize] += 1.0;
                        }
                    }
                    if p_end > p_start {
                        sc.active_ranges.push((p_start, p_end));
                    }
                }

                // Stream active resampled weight slices once across 4 candidate rows at a time
                let mut k = 0usize;
                while k + 4 <= n_cands {
                    let r0_all = &flat_cand_ell[(k * total_pats)..((k + 1) * total_pats)];
                    let r1_all = &flat_cand_ell[((k + 1) * total_pats)..((k + 2) * total_pats)];
                    let r2_all = &flat_cand_ell[((k + 2) * total_pats)..((k + 3) * total_pats)];
                    let r3_all = &flat_cand_ell[((k + 3) * total_pats)..((k + 4) * total_pats)];
                    let mut s0 = 0.0f64;
                    let mut s1 = 0.0f64;
                    let mut s2 = 0.0f64;
                    let mut s3 = 0.0f64;
                    for &(p_start, p_end) in &sc.active_ranges {
                        let ws = &sc.flat_w[p_start..p_end];
                        let e0 = &r0_all[p_start..p_end];
                        let e1 = &r1_all[p_start..p_end];
                        let e2 = &r2_all[p_start..p_end];
                        let e3 = &r3_all[p_start..p_end];
                        for j in 0..ws.len() {
                            let w = ws[j];
                            s0 += w * e0[j];
                            s1 += w * e1[j];
                            s2 += w * e2[j];
                            s3 += w * e3[j];
                        }
                    }
                    sc.scores[k] = s0;
                    sc.scores[k + 1] = s1;
                    sc.scores[k + 2] = s2;
                    sc.scores[k + 3] = s3;
                    k += 4;
                }
                while k < n_cands {
                    let rk_all = &flat_cand_ell[(k * total_pats)..((k + 1) * total_pats)];
                    let mut sk = 0.0f64;
                    for &(p_start, p_end) in &sc.active_ranges {
                        let ws = &sc.flat_w[p_start..p_end];
                        let ek = &rk_all[p_start..p_end];
                        for j in 0..ws.len() {
                            sk += ws[j] * ek[j];
                        }
                    }
                    sc.scores[k] = sk;
                    k += 1;
                }

                let mut best_score = f64::NEG_INFINITY;
                sc.tied.clear();
                for (cand_idx, &score) in sc.scores.iter().enumerate() {
                    if score > best_score + 1e-7 {
                        best_score = score;
                        sc.tied.clear();
                        sc.tied.push(cand_idx);
                    } else if score >= best_score - 1e-7 {
                        sc.tied.push(cand_idx);
                    }
                }
                let winner_k = if sc.tied.len() <= 1 {
                    sc.tied.first().copied().unwrap_or(0)
                } else {
                    sc.tied[rng.gen_range_usize(sc.tied.len())]
                };
                let hit_row =
                    &cand_ref_split_hits[(winner_k * n_splits)..((winner_k + 1) * n_splits)];
                for s in 0..n_splits {
                    sc.split_counts[s] += hit_row[s] as usize;
                }
                sc
            },
        )
        .map(|sc| sc.split_counts)
        .reduce(
            || vec![0usize; n_splits],
            |mut acc, part| {
                for (a, &p) in acc.iter_mut().zip(part.iter()) {
                    *a += p;
                }
                acc
            },
        )
}

fn build_fitted_partitions_from_summary(
    nodes: &[MlTreeNode],
    part_res: &PartitionedSupermatrixMlResult,
    raw_aligned_strings: &[String],
    nuclear_only: bool,
) -> Vec<FittedPartition> {
    let total_sites = raw_aligned_strings.first().map(|s| s.len()).unwrap_or(0);
    let parse_alpha = |s: &str| -> f64 {
        if let Some(pos) = s.find("a=") {
            s[pos + 2..]
                .trim_end_matches(')')
                .split([',', ')', ';', ' '])
                .next()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.85)
                .clamp(0.08, 9.99)
        } else {
            0.85
        }
    };

    let filtered: Vec<&_> = part_res
        .per_locus_models
        .iter()
        .filter(|lm| !nuclear_only || is_nuclear_partition_summary(lm))
        .collect();

    let mut fitted: Vec<FittedPartition> = filtered
        .into_par_iter()
        .map(|lm| {
            let s0 = lm.start_col_1based.saturating_sub(1).min(total_sites);
            let e0 = lm.end_col_1based.min(total_sites).max(s0);
            let len_bp = e0.saturating_sub(s0).max(1);
            let seqs_p: Vec<String> = raw_aligned_strings
                .iter()
                .map(|row| {
                    let bytes = row.as_bytes();
                    if e0 <= bytes.len() {
                        String::from_utf8_lossy(&bytes[s0..e0]).into_owned()
                    } else {
                        "-".repeat(len_bp)
                    }
                })
                .collect();
            let aln_p = compress_alignment_and_estimate_rates(&seqs_p);
            let col_to_pat = map_columns_to_patterns(&seqs_p, &aln_p);
            let (mcode, k_sub, rm, force_no_inv) = CANDIDATE_MODELS
                .iter()
                .copied()
                .find(|(c, _, _, _)| *c == lm.winning_model_code)
                .unwrap_or(("GTR+F+I+G4", 10, PhyloRunModel::GtrInvGamma4Full, false));
            let r_p = lm.proportional_rate_r.clamp(0.05, 8.0);
            let (q_sum, pi_sum) = build_rate_matrix_q_for_run_model(rm, &aln_p);
            let rate_rm = if force_no_inv && matches!(rm, PhyloRunModel::GtrInvGamma4Full) {
                PhyloRunModel::K80Gamma4
            } else {
                rm
            };
            let alpha_p = parse_alpha(&lm.gamma_or_freerate_summary);
            let (fr_w1_p, fr_r1_p) =
                parse_freerate_r2_summary(&lm.gamma_or_freerate_summary).unwrap_or((0.68, 0.08));
            let pinv_in = if force_no_inv { 0.0 } else { lm.pinv.clamp(0.0, 0.75) };
            let (pinv_sum, cats_sum) =
                build_rate_cats_from_params(rate_rm, alpha_p, pinv_in, fr_w1_p, fr_r1_p);
            let lnl_sum = evaluate_tree_log_likelihood_seq(
                nodes,
                &aln_p,
                &q_sum,
                &pi_sum,
                pinv_sum,
                &cats_sum,
                r_p,
            );
            // Refit the 1 winning substitution model on scaled tree branches and retain whichever
            // parameterization yields strictly higher exact locus log-likelihood.
            let mut scaled_nodes = nodes.to_vec();
            let s_root = scaled_nodes.len().saturating_sub(1);
            for (ni, nd) in scaled_nodes.iter_mut().enumerate() {
                if ni != s_root {
                    nd.branch_len = (nd.branch_len * r_p).clamp(1e-5, 5.0);
                }
            }
            let (q_refit, pi_refit, pinv_refit, cats_refit, _) =
                optimize_substitution_model_on_tree_seq(&scaled_nodes, &aln_p, rm, force_no_inv);
            let lnl_refit = evaluate_tree_log_likelihood_seq(
                nodes,
                &aln_p,
                &q_refit,
                &pi_refit,
                pinv_refit,
                &cats_refit,
                r_p,
            );
            let (q_opt, pi_opt, pinv_opt, cats_opt, lnl_p) =
                if lnl_refit.is_finite() && (!lnl_sum.is_finite() || lnl_refit > lnl_sum) {
                    (q_refit, pi_refit, pinv_refit, cats_refit, lnl_refit)
                } else {
                    (q_sum, pi_sum, pinv_sum, cats_sum, lnl_sum)
                };
            FittedPartition {
                input: PartitionLocusInput {
                    locus_name: lm.locus_name.clone(),
                    locus_class: lm.locus_class.clone(),
                    protein_coding: lm.alphabet_mode.contains("RY3"),
                    is_nuclear: is_nuclear_partition_summary(lm),
                    start_col_1based: lm.start_col_1based,
                    end_col_1based: lm.end_col_1based,
                },
                _seqs: seqs_p,
                aln: aln_p,
                col_to_pat,
                _winning_code: mcode.to_string(),
                winning_k_subst: k_sub,
                _winning_rm: rm,
                _winning_force_no_inv: force_no_inv,
                q: q_opt,
                pi: pi_opt,
                pinv: pinv_opt,
                rate_cats: cats_opt,
                rate_r: r_p,
                locus_ln_l: round4(lnl_p),
                summary: lm.clone(),
            }
        })
        .collect();

    if nuclear_only && !fitted.is_empty() {
        let raw_rates: Vec<f64> = fitted.iter().map(|p| p.rate_r).collect();
        let lengths: Vec<usize> = fitted.iter().map(|p| p.aln.n_sites.max(1)).collect();
        let (projected, _) = project_bounded_proportional_rates(&raw_rates, &lengths, 0.05, 8.0);
        for (p, r_new) in fitted.iter_mut().zip(projected.into_iter()) {
            p.rate_r = r_new;
            p.summary.proportional_rate_r = round4(r_new);
        }
    }
    fitted
}

/// Re-optimize branch lengths on a fixed partitioned ML topology using only a selected subset of
/// partitions (e.g., slow-evolving nuclear exons for `--nuclear-clock` relaxed-clock calibration).
/// Returns `true` if a partition summary belongs to a nuclear locus rather than mitochondrial DNA.
pub fn is_nuclear_partition_summary(lm: &PerLocusModelTestSummary) -> bool {
    let lc = lm.locus_class.to_ascii_lowercase();
    if lc.contains("mito") {
        return false;
    }
    if lc.contains("nuc") {
        return true;
    }
    let ln = lm.locus_name.trim().to_ascii_uppercase();
    if ln.starts_with("MT-") || ln.contains("MT-RRNA") || ln.contains("MITO") {
        return false;
    }
    !matches!(
        ln.as_str(),
        "COX1"
            | "COI"
            | "COX2"
            | "COII"
            | "COX3"
            | "COIII"
            | "CYTB"
            | "ND1"
            | "ND2"
            | "ND3"
            | "ND4"
            | "ND4L"
            | "ND5"
            | "ND6"
            | "ATP6"
            | "ATP8"
            | "12S"
            | "16S"
            | "12S RRNA"
            | "16S RRNA"
    )
}

pub fn reoptimize_branch_lengths_on_subset_partitions(
    ml_newick: &str,
    ry3_strings: &[String],
    labels: &[String],
    part_res: &PartitionedSupermatrixMlResult,
    nuclear_only: bool,
) -> Result<String, String> {
    let t0 = Instant::now();
    let n_taxa = labels.len();
    if n_taxa < 4 || ry3_strings.len() != n_taxa {
        return Err(format!(
            "reoptimize_branch_lengths_on_subset_partitions: taxon mismatch (labels={}, seqs={})",
            n_taxa,
            ry3_strings.len()
        ));
    }
    let mut nodes = parse_newick_to_ml_nodes(ml_newick, labels)
        .ok_or_else(|| "Failed to parse solved ML Newick into MlTreeNode vector".to_string())?;
    let mut fitted_parts =
        build_fitted_partitions_from_summary(&nodes, part_res, ry3_strings, nuclear_only);
    if fitted_parts.is_empty() {
        return Err("No matching partitions available for subset branch-length optimization".to_string());
    }

    let root_id = nodes.len().saturating_sub(1);
    let mut cur_lnl = eval_partitioned_lnl(&nodes, &fitted_parts);
    {
        let slices = make_pulley_slices(&fitted_parts);
        let mut nni_eval = 0usize;
        let mut nni_acc = 0usize;
        for pass in 0..2 {
            let pass_start_lnl = cur_lnl;
            let pass_lnl = run_partitioned_inside_outside_pulley_pass(
                &mut nodes,
                n_taxa,
                &slices,
                PartitionPulleyMode::BranchesOnly,
                &mut nni_eval,
                &mut nni_acc,
            );
            if pass_lnl.is_finite() {
                cur_lnl = pass_lnl;
            }
            if pass == 0 && (cur_lnl - pass_start_lnl) < 0.02 {
                break;
            }
        }
    }
    normalize_partition_rates_and_branches(&mut nodes, &mut fitted_parts);
    let total_bl: f64 = nodes[..root_id].iter().map(|n| n.branch_len).sum();
    eprintln!(
        "[bio-suite-supervisor --nuclear-clock] Re-optimized {} branch lengths across {} {} partitions (total_len={:.4}, lnL={:.2}) in {} ms",
        root_id,
        fitted_parts.len(),
        if nuclear_only { "nuclear" } else { "all" },
        total_bl,
        cur_lnl,
        t0.elapsed().as_millis().max(1)
    );
    Ok(format!("{};", format_ml_newick(&nodes, root_id)))
}

/// Fast Stage-D-only `GENESITE` partitioned `UFBoot2` refresh on an already-solved
/// `PartitionedSupermatrixMlResult`. Reconstructs the exact solved `part_nodes` topology and branch
/// lengths from `part_res.partitioned_metrics.newick_tree`, refits only the 1 winning substitution
/// model per locus in parallel, and executes Seo (2008) two-stage multilocus `GENESITE` `UFBoot2`
/// without re-running the 144-model Step B `ModelTest` sweep.
pub fn refresh_partitioned_genesite_bootstrap_in_place(
    part_res: &mut PartitionedSupermatrixMlResult,
    raw_aligned_strings: &[String],
    labels: &[String],
    b_replicates: usize,
    seed: u64,
) -> Result<(), String> {
    let t0 = Instant::now();
    let n_taxa = labels.len();
    if n_taxa < 4 || raw_aligned_strings.len() != n_taxa {
        return Err(format!(
            "refresh_partitioned_genesite_bootstrap_in_place: taxon mismatch (labels={}, seqs={})",
            n_taxa,
            raw_aligned_strings.len()
        ));
    }
    let full_aln = compress_alignment_and_estimate_rates(raw_aligned_strings);
    let is_binary_col = detect_binary_ry_columns(raw_aligned_strings);
    let full_col_to_pat = map_columns_to_patterns(raw_aligned_strings, &full_aln);

    let mut part_nodes = parse_newick_to_ml_nodes(&part_res.partitioned_metrics.newick_tree, labels)
        .ok_or_else(|| {
            "Failed to parse solved partitioned_metrics.newick_tree into MlTreeNode vector".to_string()
        })?;

    let best_unpart_rm = CANDIDATE_MODELS
        .iter()
        .find(|(code, _, _, _)| *code == part_res.unpartitioned_best_model)
        .map(|&(_, _, rm, _)| {
            if part_res.unpartitioned_best_model == "GTR+F+G4" {
                PhyloRunModel::GtrInvGamma4Full
            } else {
                rm
            }
        })
        .unwrap_or(PhyloRunModel::GtrInvGamma4Full);
    let unpart_no_inv = part_res.unpartitioned_best_model == "GTR+F+G4"
        || part_res.unpartitioned_best_model == "K80+G4"
        || part_res.unpartitioned_best_model == "JC"
        || part_res.unpartitioned_best_model == "GTR+F+R2";
    let (guide_q, guide_pi) = build_rate_matrix_q_for_run_model(best_unpart_rm, &full_aln);
    let guide_rate_rm = if unpart_no_inv && matches!(best_unpart_rm, PhyloRunModel::GtrInvGamma4Full) {
        PhyloRunModel::K80Gamma4
    } else {
        best_unpart_rm
    };
    let (guide_pinv, guide_cats) = build_rate_cats_from_params(
        guide_rate_rm,
        0.75,
        if unpart_no_inv { 0.0 } else { 0.15 },
        0.68,
        0.08,
    );

    let mut fitted_parts =
        build_fitted_partitions_from_summary(&part_nodes, part_res, raw_aligned_strings, false);

    let mut part_exact_lnl = eval_partitioned_lnl(&part_nodes, &fitted_parts);
    let mut nni_eval = part_res.partitioned_metrics.nni_moves_evaluated;
    let mut nni_acc = part_res.partitioned_metrics.nni_moves_accepted;

    let partitioned_bootstrap = run_partitioned_genesite_ufboot_stage(
        &mut part_nodes,
        &mut fitted_parts,
        &mut part_exact_lnl,
        &mut nni_eval,
        &mut nni_acc,
        raw_aligned_strings,
        labels,
        &full_aln,
        &is_binary_col,
        &full_col_to_pat,
        best_unpart_rm,
        &guide_q,
        &guide_pi,
        guide_pinv,
        &guide_cats,
        false,
        b_replicates,
        seed,
        t0,
    )?;

    let root_id = part_nodes.len().saturating_sub(1);
    part_res.partitioned_metrics.mean_branch_support_pct =
        partitioned_bootstrap.mean_split_support_pct;
    part_res.partitioned_metrics.newick_tree = format!("{};", format_ml_newick(&part_nodes, root_id));
    part_res.partitioned_bootstrap = partitioned_bootstrap;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fetch::parse_single_fasta;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn test_partitioned_modeltest_heterotachous_two_locus_recovery() {
        let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("carnivora_coi_mini.fasta");
        let raw = fs::read_to_string(&fixture_path).expect("Carnivora fixture exists");
        let mut base_seqs = Vec::new();
        for chunk in raw.split('>') {
            let t = chunk.trim();
            if t.is_empty() {
                continue;
            }
            if let Some((_, seq)) = parse_single_fasta(&format!(">{}\n", t)) {
                base_seqs.push(seq);
            }
        }
        assert_eq!(base_seqs.len(), 4);

        // Expand 4 taxa -> 8 taxa, Locus 1 slow balanced/JC-like (600 bp) vs. Locus 2 fast 3x Ti/Tv skewed (600 bp)
        let mut rng = DeterministicLcg64::new(0x2026_1130);
        let mut labels = Vec::with_capacity(8);
        let mut full_seqs = Vec::with_capacity(8);

        // Generate shared ancestral templates (`600 bp` each)
        let l1_root: Vec<u8> = (0..600)
            .map(|_| match rng.gen_range_usize(4) {
                0 => b'A',
                1 => b'C',
                2 => b'G',
                _ => b'T',
            })
            .collect();
        // Skewed AT/CT template for fast Locus 2
        let mut l2_root = Vec::with_capacity(600);
        for _ in 0..600 {
            let p = rng.gen_range_usize(100);
            l2_root.push(if p < 42 {
                b'A'
            } else if p < 82 {
                b'T'
            } else if p < 91 {
                b'C'
            } else {
                b'G'
            });
        }

        let mutate_l1 = |src: &[u8], n_muts: usize, r: &mut DeterministicLcg64| -> Vec<u8> {
            let mut out = src.to_vec();
            for _ in 0..n_muts {
                let pos = r.gen_range_usize(out.len());
                out[pos] = match r.gen_range_usize(4) {
                    0 => b'A',
                    1 => b'C',
                    2 => b'G',
                    _ => b'T',
                };
            }
            out
        };
        let mutate_l2_fast_ti = |src: &[u8], n_muts: usize, r: &mut DeterministicLcg64| -> Vec<u8> {
            let mut out = src.to_vec();
            for _ in 0..n_muts {
                let pos = r.gen_range_usize(out.len());
                // Gamma rate heterogeneity proxy: concentrate hits in variable 3rd positions
                if pos % 3 == 0 && r.gen_range_usize(4) != 0 {
                    continue;
                }
                if r.gen_range_usize(10) < 9 {
                    out[pos] = match out[pos] {
                        b'A' => b'G',
                        b'G' => b'A',
                        b'C' => b'T',
                        _ => b'C',
                    };
                } else {
                    out[pos] = match r.gen_range_usize(2) {
                        0 => b'A',
                        _ => b'T',
                    };
                }
            }
            out
        };

        for clade_i in 0..4 {
            let l1_clade = mutate_l1(&l1_root, 10, &mut rng);
            let l2_clade = mutate_l2_fast_ti(&l2_root, 190, &mut rng);
            for sub_j in 0..2 {
                labels.push(format!("T{}_{}", clade_i + 1, sub_j + 1));
                let l1_tip = mutate_l1(&l1_clade, 5, &mut rng);
                let l2_tip = mutate_l2_fast_ti(&l2_clade, 90, &mut rng);
                let mut combined = String::with_capacity(1200);
                combined.push_str(&String::from_utf8(l1_tip).unwrap());
                combined.push_str(&String::from_utf8(l2_tip).unwrap());
                full_seqs.push(combined);
            }
        }

        let parts = vec![
            PartitionLocusInput {
                locus_name: "LOC1_SLOW_BALANCED".to_string(),
                locus_class: "Nuclear CDS".to_string(),
                protein_coding: false,
                is_nuclear: true,
                start_col_1based: 1,
                end_col_1based: 600,
            },
            PartitionLocusInput {
                locus_name: "LOC2_FAST_BIASED".to_string(),
                locus_class: "Mito PCG".to_string(),
                protein_coding: false,
                is_nuclear: false,
                start_col_1based: 601,
                end_col_1based: 1200,
            },
        ];

        let res = infer_partitioned_supermatrix_ml_with_bootstrap(&full_seqs, &labels, &parts, 50, 2026)
            .expect("Partitioned ModelTest unit test must succeed");
        assert_eq!(res.per_locus_models.len(), 2);
        let m1 = &res.per_locus_models[0];
        let m2 = &res.per_locus_models[1];
        assert!(
            m1.proportional_rate_r < 1.0 && m2.proportional_rate_r > 1.0,
            "Expected r1 < 1.0 < r2 on slow vs fast loci (got r1={}, r2={})",
            m1.proportional_rate_r,
            m2.proportional_rate_r
        );
        let weighted_mean_r = (600.0 * m1.proportional_rate_r + 600.0 * m2.proportional_rate_r) / 1200.0;
        assert!(
            (weighted_mean_r - 1.0).abs() < 1e-3,
            "Length-weighted mean rate must equal 1.0 (got {})",
            weighted_mean_r
        );
        assert_ne!(
            m1.winning_model_code, m2.winning_model_code,
            "Expected distinct BIC winning models across slow JC-like ({}) vs fast skewed ({})",
            m1.winning_model_code, m2.winning_model_code
        );
        assert!(
            res.partitioned_ln_l > res.unpartitioned_ln_l + 15.0,
            "Partitioned ln L ({}) must exceed unpartitioned ln L ({}) by > 15.0 nats",
            res.partitioned_ln_l,
            res.unpartitioned_ln_l
        );
        assert!(
            res.partitioned_bic < res.unpartitioned_bic,
            "Partitioned BIC ({}) must improve over unpartitioned BIC ({})",
            res.partitioned_bic,
            res.unpartitioned_bic
        );
        assert!(res.partitioned_bootstrap.estimator_self_consistent);
    }

    #[test]
    fn test_internal_partition_parallel_matches_sequential_and_speeds_up_skewed_loci() {
        use crate::tree_builder::optimize_substitution_model_on_tree_seq;

        let n_taxa = 24usize;
        let lengths = [1800usize, 240, 240, 240, 240, 240];
        let total_sites: usize = lengths.iter().sum();
        assert_eq!(total_sites, 3000);

        let mut rng = DeterministicLcg64::new(0x2026_1124_u64);
        let root_seq: Vec<u8> = (0..total_sites)
            .map(|_| [b'A', b'C', b'G', b'T'][rng.gen_range_usize(4)])
            .collect();

        let mutate_sites = |src: &[u8], n_muts: usize, r: &mut DeterministicLcg64| -> Vec<u8> {
            let mut out = src.to_vec();
            for _ in 0..n_muts {
                let pos = r.gen_range_usize(out.len());
                out[pos] = [b'A', b'C', b'G', b'T'][r.gen_range_usize(4)];
            }
            out
        };

        let mut labels = Vec::with_capacity(n_taxa);
        let mut full_seqs = Vec::with_capacity(n_taxa);
        for c_i in 0..6 {
            let clade_seq = mutate_sites(&root_seq, 450, &mut rng);
            for t_j in 0..4 {
                labels.push(format!("Tax_{}_{}", c_i + 1, t_j + 1));
                let tip = mutate_sites(&clade_seq, 320, &mut rng);
                full_seqs.push(String::from_utf8(tip).expect("ASCII DNA"));
            }
        }

        let full_aln = compress_alignment_and_estimate_rates(&full_seqs);
        let guide = solve_native_ml_tree_with_fit(
            &full_seqs,
            &labels,
            &full_aln,
            PhyloRunModel::GtrInvGamma4Fast,
        );

        let mut parts: Vec<FittedPartition> = Vec::with_capacity(lengths.len());
        let mut cur_start = 1usize;
        for (pi_idx, &len_bp) in lengths.iter().enumerate() {
            let s0 = cur_start - 1;
            let e0 = s0 + len_bp;
            let seqs_p: Vec<String> = full_seqs
                .iter()
                .map(|row| row[s0..e0].to_string())
                .collect();
            let aln_p = compress_alignment_and_estimate_rates(&seqs_p);
            let col_to_pat = map_columns_to_patterns(&seqs_p, &aln_p);
            let rm = if pi_idx % 2 == 0 {
                PhyloRunModel::GtrInvGamma4Full
            } else {
                PhyloRunModel::HkyInvGamma4
            };
            let mcode = if pi_idx % 2 == 0 {
                "GTR+F+I+G4"
            } else {
                "HKY+F+I+G4"
            };
            let (q, pi, pinv, rate_cats, lnl) =
                optimize_substitution_model_on_tree_seq(&guide.nodes, &aln_p, rm, false);
            let rate_r = 0.8 + 0.1 * (pi_idx as f64);
            let summary = PerLocusModelTestSummary {
                locus_name: format!("LOC_{}", pi_idx + 1),
                locus_class: "Universal CDS".to_string(),
                alphabet_mode: "4-State Nucleotide".to_string(),
                start_col_1based: cur_start,
                end_col_1based: e0,
                length_bp: len_bp,
                taxa_with_data: n_taxa,
                distinct_patterns: aln_p.patterns.len(),
                invariant_fraction: round4(aln_p.invariant_fraction),
                gc_or_purine_pct: 50.0,
                rcfv_locus: 0.05,
                winning_model_code: mcode.to_string(),
                runner_up_model_code: "K80+G4".to_string(),
                delta_bic_vs_runner_up: 10.0,
                proportional_rate_r: rate_r,
                kappa_ti_tv: 2.0,
                pinv: round4(pinv),
                gamma_or_freerate_summary: "I+G4".to_string(),
                locus_ln_l: round4(lnl),
                locus_aic: round4(-2.0 * lnl + 20.0),
                locus_bic: round4(-2.0 * lnl + 10.0 * (len_bp as f64).ln()),
                duration_ms: 0.0,
                all_models: Vec::new(),
            };
            parts.push(FittedPartition {
                input: PartitionLocusInput {
                    locus_name: summary.locus_name.clone(),
                    locus_class: summary.locus_class.clone(),
                    protein_coding: false,
                    is_nuclear: true,
                    start_col_1based: cur_start,
                    end_col_1based: e0,
                },
                _seqs: seqs_p,
                aln: aln_p,
                col_to_pat,
                _winning_code: mcode.to_string(),
                winning_k_subst: if pi_idx % 2 == 0 { 10 } else { 6 },
                _winning_rm: rm,
                _winning_force_no_inv: false,
                q,
                pi,
                pinv,
                rate_cats,
                rate_r,
                locus_ln_l: lnl,
                summary,
            });
            cur_start = e0 + 1;
        }

        // 1. Verify exact numerical parity and bit-for-bit determinism
        let lnl_flat_a = eval_partitioned_lnl(&guide.nodes, &parts);
        let lnl_flat_b = eval_partitioned_lnl(&guide.nodes, &parts);
        assert_eq!(
            lnl_flat_a.to_bits(),
            lnl_flat_b.to_bits(),
            "Flattened chunked partitioned likelihood must be bit-for-bit deterministic"
        );
        let lnl_coarse = eval_partitioned_lnl_coarse_reference(&guide.nodes, &parts);
        let lnl_seq: f64 = parts
            .iter()
            .map(|p| {
                evaluate_tree_log_likelihood_seq(
                    &guide.nodes,
                    &p.aln,
                    &p.q,
                    &p.pi,
                    p.pinv,
                    &p.rate_cats,
                    p.rate_r,
                )
            })
            .sum();
        let flat_tol = if crate::gpu_phylo::gpu_backend_info().is_some() {
            2e-2
        } else {
            1e-8
        };
        assert!(
            (lnl_flat_a - lnl_seq).abs() < flat_tol,
            "Flat chunked lnL ({}) diverged from sequential ({})",
            lnl_flat_a,
            lnl_seq
        );
        assert!(
            (lnl_coarse - lnl_seq).abs() < 1e-8,
            "Coarse parallel lnL ({}) diverged from sequential ({})",
            lnl_coarse,
            lnl_seq
        );

        // 2. Verify pattern-level and single-partition parallel parity on Partition 0 (1,800 bp)
        let p0 = &parts[0];
        let ell_par = evaluate_site_pattern_lnls(
            &guide.nodes,
            &p0.aln,
            &p0.q,
            &p0.pi,
            p0.pinv,
            &p0.rate_cats,
            p0.rate_r,
            true,
        );
        let ell_seq = evaluate_site_pattern_lnls(
            &guide.nodes,
            &p0.aln,
            &p0.q,
            &p0.pi,
            p0.pinv,
            &p0.rate_cats,
            p0.rate_r,
            false,
        );
        assert_eq!(ell_par.len(), ell_seq.len());
        for (i, (&a, &b)) in ell_par.iter().zip(ell_seq.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "Site pattern {} mismatch: parallel={} vs sequential={}",
                i,
                a,
                b
            );
        }
        let p0_par_lnl = evaluate_tree_log_likelihood(
            &guide.nodes,
            &p0.aln,
            &p0.q,
            &p0.pi,
            p0.pinv,
            &p0.rate_cats,
            p0.rate_r,
        );
        let p0_seq_lnl = evaluate_tree_log_likelihood_seq(
            &guide.nodes,
            &p0.aln,
            &p0.q,
            &p0.pi,
            p0.pinv,
            &p0.rate_cats,
            p0.rate_r,
        );
        assert!(
            (p0_par_lnl - p0_seq_lnl).abs() < 1e-8,
            "Single-partition chunked lnL ({}) diverged from sequential ({})",
            p0_par_lnl,
            p0_seq_lnl
        );

        // 3. Benchmark 30 iterations across skewed 1,800 + 5x240 bp partitions
        // Warm up Rayon worker pool once before timing
        let _ = eval_partitioned_lnl(&guide.nodes, &parts);

        let iters = 30usize;
        let t_seq0 = Instant::now();
        let mut acc_seq = 0.0f64;
        for _ in 0..iters {
            let s: f64 = parts
                .iter()
                .map(|p| {
                    evaluate_tree_log_likelihood_seq(
                        &guide.nodes,
                        &p.aln,
                        &p.q,
                        &p.pi,
                        p.pinv,
                        &p.rate_cats,
                        p.rate_r,
                    )
                })
                .sum();
            acc_seq += std::hint::black_box(s);
        }
        let seq_ms = t_seq0.elapsed().as_secs_f64() * 1000.0;

        let t_coarse0 = Instant::now();
        let mut acc_coarse = 0.0f64;
        for _ in 0..iters {
            acc_coarse += std::hint::black_box(eval_partitioned_lnl_coarse_reference(&guide.nodes, &parts));
        }
        let coarse_ms = t_coarse0.elapsed().as_secs_f64() * 1000.0;

        let t_flat0 = Instant::now();
        let mut acc_flat = 0.0f64;
        for _ in 0..iters {
            acc_flat += std::hint::black_box(eval_partitioned_lnl(&guide.nodes, &parts));
        }
        let flat_ms = t_flat0.elapsed().as_secs_f64() * 1000.0;

        assert!(acc_seq.is_finite() && acc_coarse.is_finite() && acc_flat.is_finite());
        eprintln!(
            "[partitioned_modeltest bench | 24 taxa | skewed 6 partitions (1800 + 5x240 bp) | {} patterns on L0 | {} threads | {} iters] seq={:.2} ms, coarse_par={:.2} ms ({:.2}x vs seq), flat_chunk_par={:.2} ms ({:.2}x vs seq, {:.2}x vs coarse)",
            parts[0].aln.patterns.len(),
            rayon::current_num_threads(),
            iters,
            seq_ms,
            coarse_ms,
            seq_ms / coarse_ms.max(1e-6),
            flat_ms,
            seq_ms / flat_ms.max(1e-6),
            coarse_ms / flat_ms.max(1e-6),
        );
    }

    #[test]
    fn test_project_bounded_proportional_rates_preserves_weighted_mean_and_products() {
        // Case 1: Interior unconstrained fast path
        let (p1, lam1) = project_bounded_proportional_rates(&[0.5, 1.5, 2.5], &[400, 300, 300], 0.05, 8.0);
        let mean1 = (400.0 * p1[0] + 300.0 * p1[1] + 300.0 * p1[2]) / 1000.0;
        assert!((mean1 - 1.0).abs() < 1e-12, "mean1={mean1}");
        assert!((p1[0] * lam1 - 0.5).abs() < 1e-12);
        assert!((p1[2] * lam1 - 2.5).abs() < 1e-12);

        // Case 2: Extreme upper clamp (previously drifted weighted mean below 1.0)
        let raw2 = [0.10, 0.15, 4.50];
        let len2 = [1000usize, 500, 100];
        let (p2, lam2) = project_bounded_proportional_rates(&raw2, &len2, 0.05, 8.0);
        let tot2 = len2.iter().sum::<usize>() as f64;
        let mean2: f64 = p2.iter().zip(len2.iter()).map(|(&r, &l)| r * (l as f64)).sum::<f64>() / tot2;
        assert!((mean2 - 1.0).abs() < 1e-10, "Upper-clamped mean2={mean2}, p2={p2:?}");
        assert!(p2.iter().all(|&r| (0.05..=8.0).contains(&r)));
        assert!((p2[2] - 8.0).abs() < 1e-9, "Fastest locus should saturate at 8.0, got {}", p2[2]);
        assert!((p2[0] * lam2 - raw2[0]).abs() < 1e-10, "Unclamped product must stay exact");
        assert!((p2[1] * lam2 - raw2[1]).abs() < 1e-10, "Unclamped product must stay exact");

        // Case 3: Simultaneous lower + upper clamping + non-finite sanitization
        let raw3 = [0.001, 0.80, 30.0, f64::NAN];
        let len3 = [600usize, 800, 100, 100];
        let (p3, lam3) = project_bounded_proportional_rates(&raw3, &len3, 0.05, 8.0);
        let tot3 = len3.iter().sum::<usize>() as f64;
        let mean3: f64 = p3.iter().zip(len3.iter()).map(|(&r, &l)| r * (l as f64)).sum::<f64>() / tot3;
        assert!((mean3 - 1.0).abs() < 1e-10, "Two-sided clamped mean3={mean3}, p3={p3:?}");
        assert!(p3.iter().all(|&r| r.is_finite() && (0.05..=8.0).contains(&r)));
        assert!((p3[0] - 0.05).abs() < 1e-9);
        assert!((p3[2] - 8.0).abs() < 1e-9);
        assert!((p3[1] * lam3 - raw3[1]).abs() < 1e-10);
    }

    #[test]
    fn test_invert_yang_discrete_gamma4_alpha_and_freerate_r2_roundtrip() {
        for &true_alpha in &[0.10_f64, 0.20, 0.50, 1.00, 2.50, 5.00] {
            for &pinv in &[0.0_f64, 0.45] {
                let model = if pinv > 0.0 {
                    PhyloRunModel::GtrInvGamma4Full
                } else {
                    PhyloRunModel::K80Gamma4
                };
                let (p_i, cats) = build_rate_cats_from_params(model, true_alpha, pinv, 0.68, 0.08);
                let recovered = invert_yang_discrete_gamma4_alpha(&cats, p_i);
                assert!(
                    (recovered - true_alpha).abs() < 1e-3,
                    "Exact discrete Gamma4 inversion failed for alpha={true_alpha}, pinv={pinv}: got {recovered}"
                );
            }
        }

        // Lossless FreeRate R2 summary -> parse -> build_rate_cats_from_params round-trip
        let (_, r2_cats) = build_rate_cats_from_params(PhyloRunModel::GtrFreeRate2, 1.0, 0.0, 0.58, 0.045);
        let q_id = [[0.0; 4]; 4];
        let pi_eq = [0.25; 4];
        let (_, summary) = summarize_rate_cats_and_kappa("GTR+F+R2", &q_id, &pi_eq, 0.0, &r2_cats, 2.0);
        let (parsed_w1, parsed_r1) =
            parse_freerate_r2_summary(&summary).expect("R2 summary must parse cleanly");
        assert!((parsed_w1 - 0.58).abs() < 2e-3, "w1 mismatch: {summary}");
        assert!((parsed_r1 - 0.045).abs() < 2e-3, "r1 mismatch: {summary}");
        let (_, rebuilt) = build_rate_cats_from_params(PhyloRunModel::GtrFreeRate2, 1.0, 0.0, parsed_w1, parsed_r1);
        assert!((rebuilt[1].0 - r2_cats[1].0).abs() < 2e-2, "r2 mismatch: {rebuilt:?} vs {r2_cats:?}");
    }

    #[test]
    fn test_partitioned_modeltest_additive_locus_lnl_and_rebootstrap_consistency() {
        let mut rng = DeterministicLcg64::new(0x2026_1202);
        let bases = [b'A', b'C', b'G', b'T'];
        let l1: Vec<u8> = (0..300).map(|_| bases[rng.gen_range_usize(4)]).collect();
        let l2: Vec<u8> = (0..300).map(|_| bases[rng.gen_range_usize(4)]).collect();
        let l3: Vec<u8> = (0..300).map(|_| bases[rng.gen_range_usize(4)]).collect();

        let mutate = |src: &[u8], n_muts: usize, r: &mut DeterministicLcg64| -> Vec<u8> {
            let mut out = src.to_vec();
            for _ in 0..n_muts {
                let pos = r.gen_range_usize(out.len());
                out[pos] = bases[r.gen_range_usize(4)];
            }
            out
        };

        let mut labels = Vec::with_capacity(6);
        let mut full_seqs = Vec::with_capacity(6);
        for clade in 0..3 {
            let c1 = mutate(&l1, 6, &mut rng);
            let c2 = mutate(&l2, 14, &mut rng);
            let c3 = mutate(&l3, 70, &mut rng);
            for tip in 0..2 {
                labels.push(format!("S{}_{}", clade + 1, tip + 1));
                let mut row = String::with_capacity(900);
                row.push_str(&String::from_utf8(mutate(&c1, 2, &mut rng)).unwrap());
                row.push_str(&String::from_utf8(mutate(&c2, 6, &mut rng)).unwrap());
                row.push_str(&String::from_utf8(mutate(&c3, 35, &mut rng)).unwrap());
                full_seqs.push(row);
            }
        }

        let parts = vec![
            PartitionLocusInput {
                locus_name: "EF1A".to_string(),
                locus_class: "Nuclear CDS".to_string(),
                protein_coding: false,
                is_nuclear: true,
                start_col_1based: 1,
                end_col_1based: 300,
            },
            PartitionLocusInput {
                locus_name: "18S".to_string(),
                locus_class: "Nuclear rRNA".to_string(),
                protein_coding: false,
                is_nuclear: true,
                start_col_1based: 301,
                end_col_1based: 600,
            },
            PartitionLocusInput {
                locus_name: "COX1".to_string(),
                locus_class: "Mito PCG".to_string(),
                protein_coding: false,
                is_nuclear: false,
                start_col_1based: 601,
                end_col_1based: 900,
            },
        ];

        let mut res = infer_partitioned_supermatrix_ml_with_bootstrap(&full_seqs, &labels, &parts, 25, 42)
            .expect("3-locus partitioned ML must succeed");
        let sum_locus_lnl: f64 = res.per_locus_models.iter().map(|m| m.locus_ln_l).sum();
        assert!(
            (sum_locus_lnl - res.partitioned_ln_l).abs() < 0.01,
            "Sum of per-locus lnL ({sum_locus_lnl}) must match partitioned_ln_l ({})",
            res.partitioned_ln_l
        );
        let mean_r: f64 = res
            .per_locus_models
            .iter()
            .map(|m| (m.length_bp as f64) * m.proportional_rate_r)
            .sum::<f64>()
            / (res.total_sites as f64);
        assert!((mean_r - 1.0).abs() < 1e-3, "Weighted mean rate must equal 1.0, got {mean_r}");

        refresh_partitioned_genesite_bootstrap_in_place(&mut res, &full_seqs, &labels, 25, 99)
            .expect("In-place GENESITE refresh must succeed");
        assert!(res.partitioned_bootstrap.estimator_self_consistent);

        let nuc_nwk = reoptimize_branch_lengths_on_subset_partitions(
            &res.partitioned_metrics.newick_tree,
            &full_seqs,
            &labels,
            &res,
            true,
        )
        .expect("Nuclear-only subset branch re-optimization must succeed");
        assert!(nuc_nwk.ends_with(';'));
    }

    #[test]
    fn test_genesite_rell_flat_buffer_exact_equivalence_across_stratified_and_genesite_regimes() {
        // Exact unflattened nested-Vec reference scorer from pre-optimization implementation
        #[allow(clippy::too_many_arguments)]
        fn reference_nested_rell_counts(
            part_site_lens: &[usize],
            part_pat_lens: &[usize],
            part_col_maps: &[&[usize]],
            cand_ell_by_part: &[&[Vec<f64>]],
            cand_split_sets: &[&BTreeSet<Vec<u64>>],
            ref_split_masks: &[&Vec<u64>],
            use_genesite: bool,
            b_replicates: usize,
            seed: u64,
        ) -> Vec<usize> {
            let n_p = part_site_lens.len();
            let n_splits = ref_split_masks.len();
            let mut counts = vec![0usize; n_splits];
            for rep in 0..b_replicates {
                let mut rng = DeterministicLcg64::new(splitmix64(
                    seed ^ 0x5245_4C4C_u64 ^ (rep as u64 + 1),
                ));
                let mut locus_draws = vec![1usize; n_p];
                if use_genesite {
                    locus_draws.fill(0);
                    for _ in 0..n_p {
                        locus_draws[rng.gen_range_usize(n_p)] += 1;
                    }
                }
                let pat_w_by_p: Vec<Vec<f64>> = (0..n_p)
                    .map(|pi| {
                        let mult = locus_draws[pi];
                        let l_p = part_site_lens[pi].max(1);
                        let mut pw = vec![0.0f64; part_pat_lens[pi]];
                        if mult == 0 {
                            return pw;
                        }
                        for _ in 0..(mult * l_p) {
                            let col = rng.gen_range_usize(l_p);
                            let pat_i = part_col_maps[pi].get(col).copied().unwrap_or(0);
                            if pat_i < pw.len() {
                                pw[pat_i] += 1.0;
                            }
                        }
                        pw
                    })
                    .collect();

                let mut best_score = f64::NEG_INFINITY;
                let mut tied = Vec::new();
                for (k, cand_ell) in cand_ell_by_part.iter().enumerate() {
                    let mut score = 0.0f64;
                    for (pi, pw) in pat_w_by_p.iter().enumerate() {
                        for (&w, &lp) in pw.iter().zip(cand_ell[pi].iter()) {
                            if w > 0.0 {
                                score += w * lp;
                            }
                        }
                    }
                    if score > best_score + 1e-7 {
                        best_score = score;
                        tied.clear();
                        tied.push(k);
                    } else if score >= best_score - 1e-7 {
                        tied.push(k);
                    }
                }
                let winner_k = if tied.len() <= 1 {
                    tied.first().copied().unwrap_or(0)
                } else {
                    tied[rng.gen_range_usize(tied.len())]
                };
                for (s, &mask) in ref_split_masks.iter().enumerate() {
                    if cand_split_sets[winner_k].contains(mask) {
                        counts[s] += 1;
                    }
                }
            }
            counts
        }

        let mut rng = DeterministicLcg64::new(0x2026_1219_u64);
        let n_parts = 7usize;
        let part_site_lens = [180usize, 95, 240, 60, 310, 125, 150];
        let part_pat_lens = [45usize, 28, 62, 19, 74, 33, 41];
        let col_maps_owned: Vec<Vec<usize>> = part_site_lens
            .iter()
            .zip(part_pat_lens.iter())
            .map(|(&l_p, &m_p)| (0..l_p).map(|_| rng.gen_range_usize(m_p)).collect())
            .collect();
        let col_maps: Vec<&[usize]> = col_maps_owned.iter().map(|v| v.as_slice()).collect();

        // Build 19 candidates (4*4 + 3 remainder to exercise both 4-unrolled and tail loops,
        // plus an exact tie pair between candidates 5 and 11 to test deterministic RNG tie-breaking!)
        let n_cands = 19usize;
        let n_splits = 9usize;
        let ref_masks_owned: Vec<Vec<u64>> = (0..n_splits)
            .map(|s| vec![(1u64 << (s + 2)) | 1u64])
            .collect();
        let ref_masks: Vec<&Vec<u64>> = ref_masks_owned.iter().collect();

        let mut cand_ells_owned: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_cands);
        let mut cand_splits_owned: Vec<BTreeSet<Vec<u64>>> = Vec::with_capacity(n_cands);
        for k in 0..n_cands {
            let mut by_p = Vec::with_capacity(n_parts);
            for &m_p in &part_pat_lens {
                let v: Vec<f64> = (0..m_p)
                    .map(|_| -0.4 - 4.2 * rng.next_f64())
                    .collect();
                by_p.push(v);
            }
            cand_ells_owned.push(by_p);

            let mut sp = BTreeSet::new();
            for (s, m) in ref_masks_owned.iter().enumerate() {
                if (k + s) % 3 != 0 {
                    sp.insert(m.clone());
                }
            }
            cand_splits_owned.push(sp);
        }
        // Make candidate 11 tie candidate 5 in likelihood while differing in splits
        cand_ells_owned[11] = cand_ells_owned[5].clone();

        let cand_ell_refs: Vec<&[Vec<f64>]> =
            cand_ells_owned.iter().map(|v| v.as_slice()).collect();
        let cand_split_refs: Vec<&BTreeSet<Vec<u64>>> = cand_splits_owned.iter().collect();

        for use_genesite in [false, true] {
            for seed in [17u64, 20261219u64, 0xCAFE_BABE_u64] {
                let flat_counts = score_genesite_rell_replicates_flat(
                    &part_site_lens,
                    &part_pat_lens,
                    &col_maps,
                    &cand_ell_refs,
                    &cand_split_refs,
                    &ref_masks,
                    use_genesite,
                    500,
                    seed,
                );
                let ref_counts = reference_nested_rell_counts(
                    &part_site_lens,
                    &part_pat_lens,
                    &col_maps,
                    &cand_ell_refs,
                    &cand_split_refs,
                    &ref_masks,
                    use_genesite,
                    500,
                    seed,
                );
                assert_eq!(
                    flat_counts, ref_counts,
                    "Flat GENESITE RELL counts diverged from nested reference (use_genesite={use_genesite}, seed={seed})"
                );
            }
        }
    }

    #[test]
    fn test_partitioned_gate2_invariants_genesite_threshold_and_unlabeled_internals() {
        let mut rng = DeterministicLcg64::new(0x5E0_2008_u64);
        let bases = [b'A', b'C', b'G', b'T'];
        let root: Vec<u8> = (0..600).map(|_| bases[rng.gen_range_usize(4)]).collect();
        let mutate = |src: &[u8], n_muts: usize, r: &mut DeterministicLcg64| -> Vec<u8> {
            let mut out = src.to_vec();
            for _ in 0..n_muts {
                let pos = r.gen_range_usize(out.len());
                out[pos] = bases[r.gen_range_usize(4)];
            }
            out
        };

        let mut labels = Vec::with_capacity(6);
        let mut seqs = Vec::with_capacity(6);
        for c in 0..3 {
            let clade = mutate(&root, 35, &mut rng);
            for t in 0..2 {
                labels.push(format!("G{}_{}", c + 1, t + 1));
                seqs.push(String::from_utf8(mutate(&clade, 15, &mut rng)).unwrap());
            }
        }

        // Case A: P = 2 loci -> use_genesite = false ("Edge-Linked Partitioned (2 Loci)")
        let parts_2 = vec![
            PartitionLocusInput {
                locus_name: "L1".into(),
                locus_class: "Nuclear CDS".into(),
                protein_coding: false,
                is_nuclear: true,
                start_col_1based: 1,
                end_col_1based: 300,
            },
            PartitionLocusInput {
                locus_name: "L2".into(),
                locus_class: "Nuclear CDS".into(),
                protein_coding: false,
                is_nuclear: true,
                start_col_1based: 301,
                end_col_1based: 600,
            },
        ];
        let res_2 = infer_partitioned_supermatrix_ml_with_bootstrap(&seqs, &labels, &parts_2, 40, 77)
            .expect("2-locus partitioned run must succeed");
        assert!(
            !res_2.partitioned_bootstrap.estimator_model_code.contains("GENESITE"),
            "P = 2 must not activate GENESITE: got {}",
            res_2.partitioned_bootstrap.estimator_model_code
        );
        assert!(res_2.partitioned_bootstrap.estimator_self_consistent);

        // Case B: P = 3 loci -> use_genesite = true ("Edge-Linked Partitioned GENESITE (3 Loci)")
        let parts_3 = vec![
            PartitionLocusInput {
                locus_name: "L1".into(),
                locus_class: "Nuclear CDS".into(),
                protein_coding: false,
                is_nuclear: true,
                start_col_1based: 1,
                end_col_1based: 200,
            },
            PartitionLocusInput {
                locus_name: "L2".into(),
                locus_class: "Nuclear CDS".into(),
                protein_coding: false,
                is_nuclear: true,
                start_col_1based: 201,
                end_col_1based: 400,
            },
            PartitionLocusInput {
                locus_name: "L3".into(),
                locus_class: "Mito PCG".into(),
                protein_coding: false,
                is_nuclear: false,
                start_col_1based: 401,
                end_col_1based: 600,
            },
        ];
        let res_3 = infer_partitioned_supermatrix_ml_with_bootstrap(&seqs, &labels, &parts_3, 40, 77)
            .expect("3-locus GENESITE partitioned run must succeed");
        assert!(
            res_3.partitioned_bootstrap.estimator_model_code.contains("GENESITE"),
            "P >= 3 must activate GENESITE: got {}",
            res_3.partitioned_bootstrap.estimator_model_code
        );
        assert!(res_3.partitioned_bootstrap.estimator_self_consistent);

        // Verify parsed MlTreeNode internal nodes strictly satisfy `label == None`
        let parsed = parse_newick_to_ml_nodes(&res_3.partitioned_metrics.newick_tree, &labels)
            .expect("Solved Newick must parse cleanly");
        for (idx, nd) in parsed.iter().enumerate() {
            if idx < labels.len() {
                assert!(nd.label.is_some(), "Leaf {idx} must carry tip label");
            } else {
                assert!(
                    nd.label.is_none(),
                    "Internal node {idx} must keep label == None, got {:?}",
                    nd.label
                );
            }
        }
    }

    #[test]
    fn test_partitioned_nni_escapes_collapsed_and_overlong_wrong_internal_edges() {
        let mut rng = DeterministicLcg64::new(splitmix64(2026121939));
        let bases = [b'A', b'C', b'G', b'T'];
        let mut evolve = |seq: &[u8], branch_t: f64| -> Vec<u8> {
            let p_diff = 0.75 * (1.0 - (-4.0 * branch_t / 3.0).exp());
            seq.iter()
                .map(|&b| {
                    if rng.next_f64() < p_diff {
                        let mut nb = bases[rng.gen_range_usize(4)];
                        while nb == b {
                            nb = bases[rng.gen_range_usize(4)];
                        }
                        nb
                    } else {
                        b
                    }
                })
                .collect()
        };

        // Two-locus alignment (slow locus 1 + fast locus 2) supporting (A, C) | (B, D)
        let build_locus = |len: usize, scale: f64, evolve: &mut dyn FnMut(&[u8], f64) -> Vec<u8>, rng_seed: u64| -> Vec<String> {
            let mut r0 = DeterministicLcg64::new(splitmix64(rng_seed));
            let root: Vec<u8> = (0..len).map(|_| bases[r0.gen_range_usize(4)]).collect();
            let ac = evolve(&root, 0.22 * scale);
            let bd = evolve(&root, 0.22 * scale);
            let a = evolve(&ac, 0.04 * scale);
            let c = evolve(&ac, 0.04 * scale);
            let b = evolve(&bd, 0.04 * scale);
            let d = evolve(&bd, 0.04 * scale);
            [a, b, c, d]
                .into_iter()
                .map(|v| String::from_utf8(v).expect("ASCII DNA"))
                .collect()
        };
        let loc1 = build_locus(220, 0.6, &mut evolve, 1001);
        let loc2 = build_locus(220, 1.4, &mut evolve, 2002);

        let mk_part = |name: &str, seqs: &[String], rate_r: f64| -> FittedPartition {
            let aln = compress_alignment_and_estimate_rates(seqs);
            let col_to_pat = map_columns_to_patterns(seqs, &aln);
            let (q, pi) = build_rate_matrix_q_for_run_model(PhyloRunModel::JcUniform, &aln);
            let distinct_patterns = aln.patterns.len();
            FittedPartition {
                input: PartitionLocusInput {
                    locus_name: name.to_string(),
                    locus_class: "Nuclear CDS".to_string(),
                    protein_coding: false,
                    is_nuclear: true,
                    start_col_1based: 1,
                    end_col_1based: 220,
                },
                _seqs: seqs.to_vec(),
                aln,
                col_to_pat,
                _winning_code: "JC".to_string(),
                winning_k_subst: 0,
                _winning_rm: PhyloRunModel::JcUniform,
                _winning_force_no_inv: true,
                q,
                pi,
                pinv: 0.0,
                rate_cats: vec![(1.0, 1.0)],
                rate_r,
                locus_ln_l: 0.0,
                summary: PerLocusModelTestSummary {
                    locus_name: name.to_string(),
                    locus_class: "Nuclear CDS".to_string(),
                    alphabet_mode: "4-State DNA".to_string(),
                    start_col_1based: 1,
                    end_col_1based: 220,
                    length_bp: 220,
                    taxa_with_data: 4,
                    distinct_patterns,
                    invariant_fraction: 0.0,
                    gc_or_purine_pct: 50.0,
                    rcfv_locus: 0.0,
                    winning_model_code: "JC".to_string(),
                    runner_up_model_code: "K80+G4".to_string(),
                    delta_bic_vs_runner_up: 0.0,
                    proportional_rate_r: rate_r,
                    kappa_ti_tv: 1.0,
                    pinv: 0.0,
                    gamma_or_freerate_summary: "Uniform".to_string(),
                    locus_ln_l: 0.0,
                    locus_aic: 0.0,
                    locus_bic: 0.0,
                    duration_ms: 0.0,
                    all_models: Vec::new(),
                },
            }
        };
        let parts = vec![mk_part("L_slow", &loc1, 0.6), mk_part("L_fast", &loc2, 1.4)];

        // Test both pathological wrong-topology initial branch lengths on the genuine internal edge
        // `(B, (A, (C, D)))` separating `{A, B} | {C, D}` (wrong) so `try_partitioned_nni_edge`
        // directly competes against `{A, C} | {B, D}` (true) and `{A, D} | {B, C}`:
        // (a) collapsed internal edge `1e-5`, and (b) overly long wrong internal edge `0.85`
        for &wrong_bl in &[1e-5_f64, 0.85_f64] {
            let mut nodes = vec![
                MlTreeNode { _id: 0, label: Some("A".into()), left: None, right: None, branch_len: 0.05, support_pct: 100.0 },
                MlTreeNode { _id: 1, label: Some("B".into()), left: None, right: None, branch_len: 0.05, support_pct: 100.0 },
                MlTreeNode { _id: 2, label: Some("C".into()), left: None, right: None, branch_len: 0.05, support_pct: 100.0 },
                MlTreeNode { _id: 3, label: Some("D".into()), left: None, right: None, branch_len: 0.05, support_pct: 100.0 },
                MlTreeNode { _id: 4, label: None, left: Some(2), right: Some(3), branch_len: wrong_bl, support_pct: 50.0 },
                MlTreeNode { _id: 5, label: None, left: Some(0), right: Some(4), branch_len: 0.05, support_pct: 50.0 },
                MlTreeNode { _id: 6, label: None, left: Some(1), right: Some(5), branch_len: 0.0, support_pct: 100.0 },
            ];
            let lnl_start = eval_partitioned_lnl(&nodes, &parts);
            let mut cur_lnl = lnl_start;
            let mut eval_cnt = 0usize;
            let accepted = try_partitioned_nni_edge(
                5,
                1,
                4,
                0,
                4,
                &mut nodes,
                &parts,
                &mut cur_lnl,
                &mut eval_cnt,
            );
            let (_, splits) = extract_canonical_splits_from_ml_nodes(&nodes, 4);
            // Canonical split for (A=0, C=2) | (B=1, D=3) zeroes bit 0 -> {B=1, D=3} = 0b1010
            assert!(
                accepted && splits.contains(&vec![0b1010u64]),
                "try_partitioned_nni_edge must escape wrong_bl={wrong_bl} to (A,C)|(B,D); accepted={accepted}, splits={splits:?}"
            );
            assert!(
                cur_lnl > lnl_start + 15.0,
                "Expected strong partitioned lnL gain for wrong_bl={wrong_bl}: {lnl_start:.3} -> {cur_lnl:.3}"
            );
            assert!(
                nodes[4].branch_len > 0.05 && nodes[4].branch_len < 1.5,
                "Recovered internal branch should be well-conditioned, got {:.4}",
                nodes[4].branch_len
            );

            // Also verify the O(N·L) Pulley NniStationarityOnly path escapes the same traps
            let mut pulley_nodes = vec![
                MlTreeNode { _id: 0, label: Some("A".into()), left: None, right: None, branch_len: 0.05, support_pct: 100.0 },
                MlTreeNode { _id: 1, label: Some("B".into()), left: None, right: None, branch_len: 0.05, support_pct: 100.0 },
                MlTreeNode { _id: 2, label: Some("C".into()), left: None, right: None, branch_len: 0.05, support_pct: 100.0 },
                MlTreeNode { _id: 3, label: Some("D".into()), left: None, right: None, branch_len: 0.05, support_pct: 100.0 },
                MlTreeNode { _id: 4, label: None, left: Some(2), right: Some(3), branch_len: wrong_bl, support_pct: 50.0 },
                MlTreeNode { _id: 5, label: None, left: Some(0), right: Some(4), branch_len: 0.05, support_pct: 50.0 },
                MlTreeNode { _id: 6, label: None, left: Some(1), right: Some(5), branch_len: 0.0, support_pct: 100.0 },
            ];
            let slices = make_pulley_slices(&parts);
            let (mut p_ev, mut p_acc) = (0usize, 0usize);
            let p_lnl = run_partitioned_inside_outside_pulley_pass(
                &mut pulley_nodes,
                4,
                &slices,
                PartitionPulleyMode::NniStationarityOnly,
                &mut p_ev,
                &mut p_acc,
            );
            let (_, p_splits) = extract_canonical_splits_from_ml_nodes(&pulley_nodes, 4);
            assert!(
                p_acc >= 1 && p_splits.contains(&vec![0b1010u64]),
                "Pulley NniStationarityOnly must escape wrong_bl={wrong_bl} to (A,C)|(B,D); p_acc={p_acc}"
            );
            let p_exact = eval_partitioned_lnl(&pulley_nodes, &parts);
            assert!((p_lnl - p_exact).abs() < 1e-8);
            assert!((p_exact - cur_lnl).abs() < 1e-3);
        }
    }

    #[test]
    fn test_partitioned_pulley_branch_reopt_parity_and_subset_clock_consistency() {
        let mut rng = DeterministicLcg64::new(splitmix64(0x2026_1220_39));
        let bases = [b'A', b'C', b'G', b'T'];
        let root: Vec<u8> = (0..900).map(|_| bases[rng.gen_range_usize(4)]).collect();
        let mutate = |src: &[u8], n_muts: usize, r: &mut DeterministicLcg64| -> Vec<u8> {
            let mut out = src.to_vec();
            for _ in 0..n_muts {
                let pos = r.gen_range_usize(out.len());
                out[pos] = bases[r.gen_range_usize(4)];
            }
            out
        };

        let mut labels = Vec::with_capacity(12);
        let mut seqs = Vec::with_capacity(12);
        for c in 0..4 {
            let clade = mutate(&root, 65, &mut rng);
            for t in 0..3 {
                labels.push(format!("Sp{}_{}", c + 1, t + 1));
                seqs.push(String::from_utf8(mutate(&clade, 28, &mut rng)).unwrap());
            }
        }
        let parts_in = vec![
            PartitionLocusInput {
                locus_name: "NUC_1".into(),
                locus_class: "Nuclear CDS".into(),
                protein_coding: false,
                is_nuclear: true,
                start_col_1based: 1,
                end_col_1based: 300,
            },
            PartitionLocusInput {
                locus_name: "NUC_2".into(),
                locus_class: "Nuclear CDS".into(),
                protein_coding: false,
                is_nuclear: true,
                start_col_1based: 301,
                end_col_1based: 600,
            },
            PartitionLocusInput {
                locus_name: "COX1".into(),
                locus_class: "Mito PCG".into(),
                protein_coding: false,
                is_nuclear: false,
                start_col_1based: 601,
                end_col_1based: 900,
            },
        ];

        let res = infer_partitioned_supermatrix_ml_with_bootstrap(&seqs, &labels, &parts_in, 24, 39)
            .expect("12-taxon 3-locus partitioned ML run must succeed");
        assert!(res.partitioned_bootstrap.estimator_self_consistent);

        // Verify reoptimize_branch_lengths_on_subset_partitions works cleanly for both nuclear-only
        // and all-partitions via the O(N·L) Partitioned Pulley BranchesOnly engine
        let nuc_nwk = reoptimize_branch_lengths_on_subset_partitions(
            &res.partitioned_metrics.newick_tree,
            &seqs,
            &labels,
            &res,
            true,
        )
        .expect("Nuclear subset branch re-optimization must succeed");
        let all_nwk = reoptimize_branch_lengths_on_subset_partitions(
            &res.partitioned_metrics.newick_tree,
            &seqs,
            &labels,
            &res,
            false,
        )
        .expect("All-partition subset branch re-optimization must succeed");

        let nuc_nodes = parse_newick_to_ml_nodes(&nuc_nwk, &labels).expect("Parse nuclear Newick");
        let all_nodes = parse_newick_to_ml_nodes(&all_nwk, &labels).expect("Parse all-part Newick");
        let (_, orig_splits) = extract_canonical_splits_from_ml_nodes(
            &parse_newick_to_ml_nodes(&res.partitioned_metrics.newick_tree, &labels).unwrap(),
            labels.len(),
        );
        let (_, nuc_splits) = extract_canonical_splits_from_ml_nodes(&nuc_nodes, labels.len());
        let (_, all_splits) = extract_canonical_splits_from_ml_nodes(&all_nodes, labels.len());
        assert_eq!(orig_splits, nuc_splits, "BranchesOnly nuclear re-opt must preserve topology");
        assert_eq!(orig_splits, all_splits, "BranchesOnly all-part re-opt must preserve topology");

        // Compare Pulley BranchesOnly vs reference full-tree coordinate branch optimization from perturbed branches
        let fitted_all = build_fitted_partitions_from_summary(&all_nodes, &res, &seqs, false);
        let mut perturbed_pulley = all_nodes.clone();
        let root_id = perturbed_pulley.len() - 1;
        for nd in perturbed_pulley.iter_mut().take(root_id) {
            nd.branch_len = 0.25;
        }
        let mut perturbed_ref = perturbed_pulley.clone();
        let lnl_start = eval_partitioned_lnl(&perturbed_pulley, &fitted_all);

        let slices = make_pulley_slices(&fitted_all);
        let (mut ev, mut acc) = (0usize, 0usize);
        let mut pulley_lnl = f64::NEG_INFINITY;
        for _ in 0..2 {
            pulley_lnl = run_partitioned_inside_outside_pulley_pass(
                &mut perturbed_pulley,
                labels.len(),
                &slices,
                PartitionPulleyMode::BranchesOnly,
                &mut ev,
                &mut acc,
            );
        }
        let exact_pulley_lnl = eval_partitioned_lnl(&perturbed_pulley, &fitted_all);
        assert!(
            (pulley_lnl - exact_pulley_lnl).abs() < 1e-8,
            "Pulley BranchesOnly lnL ({pulley_lnl:.10}) must match full-tree lnL ({exact_pulley_lnl:.10})"
        );
        assert!(exact_pulley_lnl > lnl_start + 50.0);

        // Single-pass reference full-tree coordinate ascent for accuracy comparison
        let mut ref_lnl = lnl_start;
        for ei in 0..root_id {
            let prev = perturbed_ref[ei].branch_len;
            let (best_b, best_l) = crate::tree_builder::optimize_branch_length_log_brent(
                prev,
                crate::tree_builder::ML_BRANCH_MIN,
                crate::tree_builder::ML_BRANCH_MAX,
                9,
                |b| {
                    perturbed_ref[ei].branch_len = b;
                    eval_partitioned_lnl(&perturbed_ref, &fitted_all)
                },
            );
            if best_l.is_finite() && best_l > ref_lnl {
                perturbed_ref[ei].branch_len = best_b;
                ref_lnl = best_l;
            } else {
                perturbed_ref[ei].branch_len = prev;
            }
        }
        assert!(
            exact_pulley_lnl >= ref_lnl - 0.05,
            "O(N·L) Pulley BranchesOnly ({exact_pulley_lnl:.4}) must match/exceed full-tree coordinate ascent ({ref_lnl:.4})"
        );
    }
}
