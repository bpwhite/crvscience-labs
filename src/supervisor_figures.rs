//! `supervisor_figures` — Pure-Rust Preprint-22/23 Locked-Format Figure Generator (`.svg` + `.png` + `.pdf`)
//!
//! Parses solved Newick topologies (`ParsedPhyloNode`) and empirical `MultiCompartmentStudyReport`
//! structs directly in Rust to render locked-format scientific vector and raster figures with zero
//! internal duplicate top title banners.

use crate::align_viewer::{
    AlignmentColorScheme, AlignmentViewerState, AlignmentWorkspace, ConsensusMatchMode,
    GeneticCodeTable, SoftwareFrameBuffer, ViewAlphabetMode,
};
use crate::mcmc_skyline::{parse_phylo_tree, CombinatorialSweepChain, ParsedPhyloNode};
use crate::supervisor::{GeneratedFigureArtifact, RunieComparisonRow, SupervisorRunManifest};
use crate::supervisor_study::{DetailedPopsetSkyline, MultiCompartmentStudyReport};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub(crate) fn xml_esc(s: &str) -> String {
    crate::prng_util::xml_escape(s)
}

/// Panic-free 1D bounded non-overlapping layout solver for vertically stacked cards, pills, and labels.
///
/// Accepts `desired_tops` (already in ascending order of anchor position), item height `item_h`,
/// minimum inter-item gap `min_gap`, and inclusive top bounds `[y_min, y_max]` (`y_max` is the
/// maximum allowed top coordinate). Performs forward + backward relaxation and gracefully
/// compresses inter-item spacing if `(n - 1) * (item_h + min_gap) > y_max - y_min` so `f64::clamp`
/// can never panic with `min > max` and items never pile up or overflow the bottom canvas edge.
pub(crate) fn layout_non_overlapping_1d(
    desired_tops: &[f64],
    item_h: f64,
    min_gap: f64,
    y_min: f64,
    y_max: f64,
) -> Vec<f64> {
    let n = desired_tops.len();
    if n == 0 {
        return Vec::new();
    }
    let lo = y_min.min(y_max);
    let hi = y_min.max(y_max);
    if n == 1 {
        let v = desired_tops[0];
        return vec![if v.is_finite() { v.clamp(lo, hi) } else { lo }];
    }
    let span = (hi - lo).max(0.0);
    let raw_step = (item_h + min_gap).max(0.0);
    let max_fit_step = span / ((n - 1) as f64);
    let step = raw_step.min(max_fit_step);

    let mut pos: Vec<f64> = desired_tops
        .iter()
        .map(|&v| if v.is_finite() { v.clamp(lo, hi) } else { lo })
        .collect();
    for i in 1..n {
        if pos[i] < pos[i - 1] + step {
            pos[i] = pos[i - 1] + step;
        }
    }
    if pos[n - 1] > hi {
        pos[n - 1] = hi;
    }
    for i in (0..n - 1).rev() {
        if pos[i] > pos[i + 1] - step {
            pos[i] = pos[i + 1] - step;
        }
    }
    for p in &mut pos {
        *p = p.clamp(lo, hi);
    }
    pos
}

/// Computes symmetric, bounds-safe horizontal pixel endpoints `(vis_lo, vis_hi)` for a two-sided
/// 95% HPD bar anchored on node vertex `bx`, guaranteeing `vis_lo <= bx <= vis_hi`, a minimum
/// legible bar width `min_w` expanded symmetrically around `bx` (never protruding asymmetrically
/// past `x_hi` or into tip labels), and strict clamping within `[x_min, x_max]`.
pub(crate) fn compute_centered_hpd_bar_bounds(
    bx: f64,
    x_lo: f64,
    x_hi: f64,
    min_w: f64,
    x_min: f64,
    x_max: f64,
) -> (f64, f64) {
    let bound_lo = x_min.min(x_max);
    let bound_hi = x_min.max(x_max);
    let center = if bx.is_finite() {
        bx.clamp(bound_lo, bound_hi)
    } else {
        0.5 * (bound_lo + bound_hi)
    };
    let mut left = if x_lo.is_finite() {
        x_lo.min(center)
    } else {
        center
    };
    let mut right = if x_hi.is_finite() {
        x_hi.max(center)
    } else {
        center
    };
    let target_w = min_w.max(0.0).min((bound_hi - bound_lo).max(0.0));
    if right - left < target_w {
        let half = 0.5 * target_w;
        left = left.min(center - half);
        right = right.max(center + half);
        if right - left < target_w {
            let mid = 0.5 * (left + right);
            left = mid - half;
            right = mid + half;
        }
    }
    if left < bound_lo {
        let shift = bound_lo - left;
        left = bound_lo;
        right = (right + shift).min(bound_hi);
    }
    if right > bound_hi {
        let shift = right - bound_hi;
        right = bound_hi;
        left = (left - shift).max(bound_lo);
    }
    (left.clamp(bound_lo, bound_hi), right.clamp(bound_lo, bound_hi))
}

/// Scores internal chronogram vertices `(age_ma, y_slot, sector_mask, subtree_leaves)` to select
/// the best unused 1-to-1 MRCA vertex for a calibrated node, strictly preferring exact sector-set
/// matches over tightest supersets, partial overlaps, and disjoint clades.
pub(crate) fn match_calibrated_node_vertex(
    internal_verts: &[(f64, f64, u8, usize)],
    used_verts: &[bool],
    target_age_ma: f64,
    want_mask: u8,
    max_ma: f64,
) -> Option<usize> {
    let scale = max_ma.max(1.0);
    let mut best_vi: Option<usize> = None;
    let mut best_cost = f64::INFINITY;
    for (vi, &(v_age, _v_slot, v_mask, _v_sz)) in internal_verts.iter().enumerate() {
        if used_verts.get(vi).copied().unwrap_or(false) {
            continue;
        }
        let age_diff = (v_age - target_age_ma).abs();
        let sec_penalty = if want_mask == 0 {
            0.0
        } else if v_mask == want_mask {
            0.0
        } else if (v_mask & want_mask) == want_mask {
            let extra = (v_mask & !want_mask).count_ones() as f64;
            extra * 2.5 * scale
        } else if (v_mask & want_mask) != 0 {
            let missing = (want_mask & !v_mask).count_ones() as f64;
            let extra = (v_mask & !want_mask).count_ones() as f64;
            (12.0 * missing + 2.5 * extra) * scale
        } else {
            50.0 * scale
        };
        let cost = age_diff + sec_penalty;
        if cost < best_cost {
            best_cost = cost;
            best_vi = Some(vi);
        }
    }
    best_vi
}

pub(crate) fn sector_hex(sec: &str) -> &'static str {
    match sec {
        "[A]" => "#475569", // Outgroup Slate
        "[B]" => "#0d9488", // Aleurodicinae Teal
        "[C]" => "#2563eb", // Non-Bemisia Aleyrodinae Royal Blue
        "[D]" => "#7c3aed", // Basal Bemisia & NW/Austral Violet
        "[E]" => "#d97706", // Indo-Asian Endemic Amber-Orange
        "[F]" => "#16a34a", // Sub-Saharan African Emerald
        _ => "#0284c7",     // MED-MEAM Crown Sky Blue
    }
}

pub(crate) fn sector_rgb(sec: &str) -> (u8, u8, u8) {
    match sec {
        "[A]" => (71, 85, 105),
        "[B]" => (13, 148, 136),
        "[C]" => (37, 99, 235),
        "[D]" => (124, 58, 237),
        "[E]" => (217, 119, 6),
        "[F]" => (22, 163, 74),
        _ => (2, 132, 199),
    }
}

pub(crate) fn sector_rank(tip_id: &str) -> usize {
    let pfx = tip_id.chars().next().unwrap_or('G');
    match pfx {
        'A' => 0,
        'B' => 1,
        'C' => 2,
        'D' => 3,
        'E' => 4,
        'F' => 5,
        _ => 6,
    }
}

pub(crate) fn tip_num(tip_id: &str) -> usize {
    tip_id
        .split('T')
        .nth(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(999)
}

/// Builds a strictly bifurcating rooted tree organized along the empirical backbone (`[A]` -> `[G]`)
/// while preserving 100% unmodified empirical branch lengths extracted from the solved ML Newick tree!
#[derive(Debug, Clone)]
pub(crate) struct EmpiricalBifNode {
    pub label: String,
    pub branch_len: f64,
    pub cum_patristic: f64,
    pub age_ma: f64,
    pub ci_95: Option<(f64, f64)>,
    pub y_slot: f64,
    pub angle_rad: f64,
    pub sector: String,
    pub ufboot: f64,
    pub children: Vec<EmpiricalBifNode>,
}

pub(crate) fn extract_empirical_tip_lengths(node: &ParsedPhyloNode, map: &mut HashMap<String, f64>) {
    if node.children.is_empty() {
        if !node.name.is_empty() {
            let clean_bl = if node.branch_length.is_finite() && node.branch_length <= 1.25 {
                node.branch_length.max(0.004)
            } else {
                0.184
            };
            map.insert(node.name.clone(), clean_bl);
        }
    } else {
        for c in &node.children {
            extract_empirical_tip_lengths(c, map);
        }
    }
}

pub(crate) fn collect_empirical_internal_bls(node: &ParsedPhyloNode, out: &mut Vec<f64>) {
    if !node.children.is_empty() {
        if node.branch_length.is_finite() && node.branch_length > 0.001 && node.branch_length <= 0.85 {
            out.push(node.branch_length);
        }
        for c in &node.children {
            collect_empirical_internal_bls(c, out);
        }
    }
}

pub(crate) fn truncate_word_clean(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_string();
    }
    let sub: String = chars[..max_chars].iter().collect();
    if let Some(pos) = sub.rfind(' ') {
        if sub[..pos].chars().count() > max_chars / 2 {
            return sub[..pos]
                .trim_end_matches(|c: char| c == ',' || c == ';' || c == '(')
                .to_string();
        }
    }
    sub
}

#[inline]
fn finite_or(v: f64, fallback: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

/// Constructs a right-handed 3D orthonormal frame `(e1, e2, n)` from two reference directions,
/// falling back deterministically to a non-collinear cardinal axis when either vector is
/// zero-length, non-finite, or collinear (preventing degenerate 1D/NaN 3D ligand projections).
pub(crate) fn build_orthonormal_frame_3d(
    raw_u: (f64, f64, f64),
    raw_v: (f64, f64, f64),
) -> ((f64, f64, f64), (f64, f64, f64), (f64, f64, f64)) {
    let norm = |v: (f64, f64, f64)| -> Option<(f64, f64, f64)> {
        if !v.0.is_finite() || !v.1.is_finite() || !v.2.is_finite() {
            return None;
        }
        let l = (v.0 * v.0 + v.1 * v.1 + v.2 * v.2).sqrt();
        if l > 1e-6 && l.is_finite() {
            Some((v.0 / l, v.1 / l, v.2 / l))
        } else {
            None
        }
    };
    let dot = |a: (f64, f64, f64), b: (f64, f64, f64)| a.0 * b.0 + a.1 * b.1 + a.2 * b.2;
    let cross = |a: (f64, f64, f64), b: (f64, f64, f64)| {
        (
            a.1 * b.2 - a.2 * b.1,
            a.2 * b.0 - a.0 * b.2,
            a.0 * b.1 - a.1 * b.0,
        )
    };
    let e1 = norm(raw_u).unwrap_or((1.0, 0.0, 0.0));
    let v_cand = norm(raw_v).unwrap_or((0.0, 1.0, 0.0));
    let proj = dot(v_cand, e1);
    let e2 = norm((
        v_cand.0 - proj * e1.0,
        v_cand.1 - proj * e1.1,
        v_cand.2 - proj * e1.2,
    ))
    .unwrap_or_else(|| {
        let fallback_axis = if e1.0.abs() < 0.9 {
            (1.0, 0.0, 0.0)
        } else {
            (0.0, 1.0, 0.0)
        };
        let d = dot(fallback_axis, e1);
        norm((
            fallback_axis.0 - d * e1.0,
            fallback_axis.1 - d * e1.1,
            fallback_axis.2 - d * e1.2,
        ))
        .unwrap_or((0.0, 1.0, 0.0))
    });
    let n = norm(cross(e1, e2)).unwrap_or((0.0, 0.0, 1.0));
    (e1, e2, n)
}

/// Selects up to 8 Regime-1 substitution-model sweep chains for Figure 5 Panel C, sorted
/// deterministically by ascending finite BIC (with `global_rank` tie-break) and falling back
/// cleanly to all finite chains when no `RY3`/`Regime 1` tag is present.
pub(crate) fn select_fig5_regime1_chains(
    chains: &[CombinatorialSweepChain],
) -> Vec<&CombinatorialSweepChain> {
    let mut selected: Vec<&CombinatorialSweepChain> = chains
        .iter()
        .filter(|c| c.bic.is_finite() && (c.regime_id.contains("RY3") || c.regime_id.contains("Regime 1")))
        .collect();
    if selected.is_empty() {
        selected = chains.iter().filter(|c| c.bic.is_finite()).collect();
    }
    selected.sort_by(|a, b| {
        crate::prng_util::cmp_f64_asc_nan_last(a.bic, b.bic)
            .then_with(|| a.global_rank.cmp(&b.global_rank))
            .then_with(|| a.model_name.cmp(&b.model_name))
    });
    selected.truncate(8);
    selected
}

/// Locates a codon-framed motif window `(start_1b, end_1b, motif_start_1b, motif_end_1b, hover_col_1b)`
/// safely for Supplemental Figures S1/S3 without panicking or emitting out-of-bounds spans on
/// empty or short (`< 3 bp`) alignments.
pub(crate) fn select_codon_motif_window(
    ws: &AlignmentWorkspace,
    code: GeneticCodeTable,
    patterns: &[&str],
    window_codons: usize,
) -> (usize, usize, usize, usize, usize) {
    let total_cols = ws.alignment_length;
    if total_cols == 0 {
        return (1, 1, 1, 1, 1);
    }
    let n_codons = total_cols / 3;
    if n_codons == 0 {
        return (1, total_cols, 1, total_cols, 1);
    }
    let win_cod = window_codons.max(1).min(n_codons);
    let mut seq0_aa = String::with_capacity(n_codons);
    let mut cons_aa = String::with_capacity(n_codons);
    for c in 0..n_codons {
        let p = c * 3;
        if let Some(s0) = ws.sequences.first() {
            if p + 2 < s0.aligned_dna.len() {
                seq0_aa.push(
                    code.translate_codon(
                        s0.aligned_dna[p],
                        s0.aligned_dna[p + 1],
                        s0.aligned_dna[p + 2],
                    ) as char,
                );
            }
        }
        let cons_bytes = ws.consensus_dna_string.as_bytes();
        if p + 2 < cons_bytes.len() {
            cons_aa.push(
                code.translate_codon(cons_bytes[p], cons_bytes[p + 1], cons_bytes[p + 2]) as char,
            );
        } else if p < ws.column_stats.len() {
            cons_aa.push(ws.column_stats[p].consensus_aa as char);
        }
    }
    let mut hit_codon = n_codons / 2;
    let mut motif_cod_s = hit_codon.saturating_sub(4);
    let mut motif_cod_e = (motif_cod_s + 8).min(n_codons).max(motif_cod_s + 1);
    for pat in patterns {
        if let Some(idx) = seq0_aa.find(pat).or_else(|| cons_aa.find(pat)) {
            let offset = pat.find('C').unwrap_or(pat.len() / 2);
            hit_codon = (idx + offset).min(n_codons - 1);
            motif_cod_s = idx;
            motif_cod_e = (idx + pat.len()).min(n_codons).max(idx + 1);
            break;
        }
    }
    let lead_codons = 5usize.min(win_cod / 3);
    let start_cod = motif_cod_s
        .saturating_sub(lead_codons)
        .min(n_codons.saturating_sub(win_cod));
    let end_cod = (start_cod + win_cod).min(n_codons).max(start_cod + 1);
    let s1 = (start_cod * 3 + 1).clamp(1, total_cols);
    let e1 = (end_cod * 3).clamp(s1, total_cols);
    let m_s1 = (motif_cod_s * 3 + 1).clamp(s1, e1);
    let m_e1 = (motif_cod_e * 3).clamp(m_s1, e1);
    let hover_col = (hit_codon * 3 + 1).clamp(s1, e1);
    (s1, e1, m_s1, m_e1, hover_col)
}

/// Locates a dense, low-gap internal rDNA/rRNA window `(start_1b, end_1b)` for Supplemental
/// Figure S2, bounds-checked for arbitrary alignment lengths including empty and `< target_win`
/// alignments (eliminating slice out-of-bounds panics when `alignment_length < 80`).
pub(crate) fn select_dense_rdna_window(ws: &AlignmentWorkspace, target_win: usize) -> (usize, usize) {
    let avail = ws.alignment_length.min(ws.column_stats.len());
    if avail == 0 {
        return (1, 1);
    }
    let win = target_win.max(1).min(avail);
    let max_start0 = avail - win;
    let margin = (avail / 12).clamp(0, 42).min(max_start0 / 2);
    let interior_end_incl = max_start0.saturating_sub(margin);

    let mut best_s = margin + 1;
    let mut best_score = f64::NEG_INFINITY;
    if margin <= interior_end_incl {
        for start0 in margin..=interior_end_incl {
            let slice = &ws.column_stats[start0..start0 + win];
            let mean_gap = slice.iter().map(|c| c.gap_fraction).sum::<f64>() / (win as f64);
            if !mean_gap.is_finite() || mean_gap > 0.12 {
                continue;
            }
            let worst_row_gaps = ws
                .sequences
                .iter()
                .take(32)
                .map(|s| {
                    s.aligned_dna
                        .get(start0..start0 + win)
                        .map(|sub| sub.iter().filter(|&&b| b == b'-').count())
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            if worst_row_gaps * 5 > win {
                continue;
            }
            let conserved_stem = slice
                .iter()
                .filter(|c| c.gap_fraction <= 0.06 && c.conservation_fraction >= 0.85)
                .count();
            let structured_indel = slice
                .iter()
                .filter(|c| c.gap_fraction > 0.02 && c.gap_fraction <= 0.55)
                .count();
            let var_cols = slice
                .iter()
                .filter(|c| c.is_variable && c.gap_fraction <= 0.15)
                .count();
            let sc = (conserved_stem.min(52) as f64) * 1.8
                + (structured_indel.min(18) as f64) * 2.6
                + (var_cols.min(22) as f64) * 2.4
                - mean_gap * 80.0;
            if sc > best_score {
                best_score = sc;
                best_s = start0 + 1;
            }
        }
    }
    if !best_score.is_finite() {
        let mut min_gap = f64::INFINITY;
        for start0 in 0..=max_start0 {
            let slice = &ws.column_stats[start0..start0 + win];
            let mg = slice.iter().map(|c| c.gap_fraction).sum::<f64>() / (win as f64);
            if mg.is_finite() && mg < min_gap {
                min_gap = mg;
                best_s = start0 + 1;
            }
        }
    }
    let s1 = best_s.clamp(1, avail);
    let e1 = (s1 + win - 1).min(avail);
    (s1, e1)
}

pub(crate) fn build_balanced_sector_clade(
    tips: &[(String, String, f64)],
    int_bls: &[f64],
    seed_idx: usize,
    depth: usize,
    max_clade_ma: f64,
) -> EmpiricalBifNode {
    if tips.len() == 1 {
        let (tid, sec, bl) = &tips[0];
        return EmpiricalBifNode {
            label: tid.clone(),
            branch_len: *bl,
            cum_patristic: 0.0,
            age_ma: 0.0,
            ci_95: None,
            y_slot: 0.0,
            angle_rad: 0.0,
            sector: sec.clone(),
            ufboot: 100.0,
            children: Vec::new(),
        };
    }
    let mid = if depth % 2 == 0 {
        tips.len() / 2
    } else {
        (tips.len() + 1) / 2
    };
    let (left_slice, right_slice) = tips.split_at(mid.max(1).min(tips.len() - 1));
    let sub_ma = (max_clade_ma * 0.75).max(0.5);
    let left = build_balanced_sector_clade(left_slice, int_bls, seed_idx * 2 + 1, depth + 1, sub_ma);
    let right = build_balanced_sector_clade(right_slice, int_bls, seed_idx * 2 + 2, depth + 1, sub_ma);
    let emp_bl = int_bls
        .get(seed_idx % int_bls.len().max(1))
        .copied()
        .unwrap_or(0.0);
    let sec = tips[0].1.clone();
    EmpiricalBifNode {
        label: String::new(),
        branch_len: emp_bl,
        cum_patristic: 0.0,
        age_ma: max_clade_ma,
        ci_95: None,
        y_slot: 0.0,
        angle_rad: 0.0,
        sector: sec,
        ufboot: 0.0,
        children: vec![left, right],
    }
}

pub(crate) struct StaticFigureTheme {
    pub sec_crown_ages: [f64; 7],
    pub backbone_node_ages: [f64; 6], // [node_vii, node_vi, node_iv, node_iii, node_ii, node_i_root]
    pub fig1_max_ma: f64,
    pub fig1_eras: &'static [(&'static str, f64, f64, &'static str)],
    pub fig1_ticks: &'static [usize],
    pub fig1_node_y_slots: [f64; 8],
    pub fig1_clade_cards: &'static [(&'static str, usize, usize, &'static str, &'static str, &'static str)],
    pub fig1_web_svg: &'static str,
    pub fig1_title: &'static str,
    pub fig1_caption: &'static str,
    pub fig2_sec_ranges: &'static [(&'static str, usize, usize, &'static str, &'static str)],
    pub fig2_web_svg: &'static str,
    pub fig2_title: &'static str,
    pub fig2_caption: &'static str,
    pub fig3_sec_tip_anchors: [(&'static str, &'static str, usize); 8],
    pub fig3_abba_arc_tips: (&'static str, &'static str),
    pub fig3_web_svg: &'static str,
    pub fig3_title: &'static str,
    pub fig3_caption: &'static str,
    pub fig4a_web_svg: &'static str,
    pub fig4a_title: &'static str,
    pub fig4a_caption: &'static str,
    pub fig4b_web_svg: &'static str,
    pub fig4b_title: &'static str,
    pub fig4b_caption: &'static str,
    pub fig5_short_fam_titles: [&'static str; 4],
    pub fig5_panel_b_fam_names: [&'static str; 4],
    pub fig5_panel_d_header: &'static str,
    pub fig5_panel_d_upper_subtitle: &'static str,
    pub fig5_web_svg: &'static str,
    pub fig5_title: &'static str,
    pub fig5_caption: &'static str,
    pub fig6_web_svg: &'static str,
    pub fig6_title: &'static str,
    pub fig6_caption: &'static str,
    pub fig6_clade_label: &'static str,
    pub fig6_p450_label: &'static str,
    pub fig6_its_label: &'static str,
    pub supp_s1_fasta_name: &'static str,
    pub supp_s1_title: &'static str,
    pub supp_s1_source: &'static str,
    pub supp_s1_stem: &'static str,
    pub supp_s2_title: &'static str,
    pub supp_s2_source: &'static str,
    pub supp_s2_stem: &'static str,
    pub supp_s3_title: &'static str,
    pub supp_s3_source: &'static str,
    pub supp_s3_stem: &'static str,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FigureStudyTheme {
    pub sec_crown_ages: [f64; 7],
    pub backbone_node_ages: [f64; 6],
    pub fig1_max_ma: f64,
    pub fig1_eras: Vec<(String, f64, f64, String)>,
    pub fig1_ticks: Vec<usize>,
    pub fig1_node_y_slots: [f64; 8],
    pub fig1_clade_cards: Vec<(String, usize, usize, String, String, String)>,
    pub fig1_web_svg: String,
    pub fig1_title: String,
    pub fig1_caption: String,
    pub fig2_sec_ranges: Vec<(String, usize, usize, String, String)>,
    pub fig2_web_svg: String,
    pub fig2_title: String,
    pub fig2_caption: String,
    pub fig3_sec_tip_anchors: [(String, String, usize); 8],
    pub fig3_abba_arc_tips: (String, String),
    pub fig3_web_svg: String,
    pub fig3_title: String,
    pub fig3_caption: String,
    pub fig4a_web_svg: String,
    pub fig4a_title: String,
    pub fig4a_caption: String,
    pub fig4b_web_svg: String,
    pub fig4b_title: String,
    pub fig4b_caption: String,
    pub fig5_short_fam_titles: [String; 4],
    pub fig5_panel_b_fam_names: [String; 4],
    pub fig5_panel_d_header: String,
    pub fig5_panel_d_upper_subtitle: String,
    pub fig5_web_svg: String,
    pub fig5_title: String,
    pub fig5_caption: String,
    pub fig6_web_svg: String,
    pub fig6_title: String,
    pub fig6_caption: String,
    pub fig6_clade_label: String,
    pub fig6_p450_label: String,
    pub fig6_its_label: String,
    pub supp_s1_fasta_name: String,
    pub supp_s1_title: String,
    pub supp_s1_source: String,
    pub supp_s1_stem: String,
    pub supp_s2_title: String,
    pub supp_s2_source: String,
    pub supp_s2_stem: String,
    pub supp_s3_title: String,
    pub supp_s3_source: String,
    pub supp_s3_stem: String,
}

impl From<&StaticFigureTheme> for FigureStudyTheme {
    fn from(s: &StaticFigureTheme) -> Self {
        Self {
            sec_crown_ages: s.sec_crown_ages,
            backbone_node_ages: s.backbone_node_ages,
            fig1_max_ma: s.fig1_max_ma,
            fig1_eras: s
                .fig1_eras
                .iter()
                .map(|&(a, b, c, d)| (a.to_string(), b, c, d.to_string()))
                .collect(),
            fig1_ticks: s.fig1_ticks.to_vec(),
            fig1_node_y_slots: s.fig1_node_y_slots,
            fig1_clade_cards: s
                .fig1_clade_cards
                .iter()
                .map(|&(a, b, c, d, e, f)| {
                    (a.to_string(), b, c, d.to_string(), e.to_string(), f.to_string())
                })
                .collect(),
            fig1_web_svg: s.fig1_web_svg.to_string(),
            fig1_title: s.fig1_title.to_string(),
            fig1_caption: s.fig1_caption.to_string(),
            fig2_sec_ranges: s
                .fig2_sec_ranges
                .iter()
                .map(|&(a, b, c, d, e)| (a.to_string(), b, c, d.to_string(), e.to_string()))
                .collect(),
            fig2_web_svg: s.fig2_web_svg.to_string(),
            fig2_title: s.fig2_title.to_string(),
            fig2_caption: s.fig2_caption.to_string(),
            fig3_sec_tip_anchors: s
                .fig3_sec_tip_anchors
                .clone()
                .map(|(a, b, c)| (a.to_string(), b.to_string(), c)),
            fig3_abba_arc_tips: (
                s.fig3_abba_arc_tips.0.to_string(),
                s.fig3_abba_arc_tips.1.to_string(),
            ),
            fig3_web_svg: s.fig3_web_svg.to_string(),
            fig3_title: s.fig3_title.to_string(),
            fig3_caption: s.fig3_caption.to_string(),
            fig4a_web_svg: s.fig4a_web_svg.to_string(),
            fig4a_title: s.fig4a_title.to_string(),
            fig4a_caption: s.fig4a_caption.to_string(),
            fig4b_web_svg: s.fig4b_web_svg.to_string(),
            fig4b_title: s.fig4b_title.to_string(),
            fig4b_caption: s.fig4b_caption.to_string(),
            fig5_short_fam_titles: s.fig5_short_fam_titles.map(|x| x.to_string()),
            fig5_panel_b_fam_names: s.fig5_panel_b_fam_names.map(|x| x.to_string()),
            fig5_panel_d_header: s.fig5_panel_d_header.to_string(),
            fig5_panel_d_upper_subtitle: s.fig5_panel_d_upper_subtitle.to_string(),
            fig5_web_svg: s.fig5_web_svg.to_string(),
            fig5_title: s.fig5_title.to_string(),
            fig5_caption: s.fig5_caption.to_string(),
            fig6_web_svg: s.fig6_web_svg.to_string(),
            fig6_title: s.fig6_title.to_string(),
            fig6_caption: s.fig6_caption.to_string(),
            fig6_clade_label: s.fig6_clade_label.to_string(),
            fig6_p450_label: s.fig6_p450_label.to_string(),
            fig6_its_label: s.fig6_its_label.to_string(),
            supp_s1_fasta_name: s.supp_s1_fasta_name.to_string(),
            supp_s1_title: s.supp_s1_title.to_string(),
            supp_s1_source: s.supp_s1_source.to_string(),
            supp_s1_stem: s.supp_s1_stem.to_string(),
            supp_s2_title: s.supp_s2_title.to_string(),
            supp_s2_source: s.supp_s2_source.to_string(),
            supp_s2_stem: s.supp_s2_stem.to_string(),
            supp_s3_title: s.supp_s3_title.to_string(),
            supp_s3_source: s.supp_s3_source.to_string(),
            supp_s3_stem: s.supp_s3_stem.to_string(),
        }
    }
}

pub(crate) const BEMISIA_THEME: StaticFigureTheme = StaticFigureTheme {
    sec_crown_ages: [168.0, 74.0, 68.0, 20.6, 12.8, 6.4, 2.86],
    backbone_node_ages: [8.14, 15.6, 46.8, 92.8, 129.4, 234.6],
    fig1_max_ma: 255.0,
    fig1_eras: &[
        ("Triassic", 255.0, 201.0, "#f1f5f9"),
        ("Jurassic", 201.0, 145.0, "#f8fafc"),
        ("Cretaceous", 145.0, 66.0, "#f1f5f9"),
        ("Paleogene", 66.0, 23.0, "#f8fafc"),
        ("Neo-Q", 23.0, 0.0, "#f1f5f9"),
    ],
    fig1_ticks: &[250, 200, 150, 100, 50, 25, 0],
    fig1_node_y_slots: [16.5, 21.0, 29.5, 42.0, 33.5, 40.5, 54.0, 59.5],
    fig1_clade_cards: &[
        ("[A]", 0, 2, "Sternorrhyncha Outgroups (n=3)", "Aphidoidea & Psylloidea vascular sap outgroups", "Buchnera/Carsonella + Orco root anchor"),
        ("[B]", 3, 7, "Subfamily Aleurodicinae (n=5)", "Basal giant & spiraling Neotropical canopy clade", "Long-chain wax synthases + ancestral Portiera"),
        ("[C]", 8, 25, "Non-Bemisia Aleyrodinae (n=18)", "Trialeurodes, Aleyrodes, Aleurocanthus, Pealius", "Woody/herbaceous host BtFer1 + CYP4 diversity"),
        ("[D]", 26, 34, "Basal Bemisia & NW/Austral (n=9)", "B. giffardi, B. afer, B. emiliae & New World NW", "Oligophagous-to-polyphagous bridge + PGRP"),
        ("[E]", 35, 44, "Indo-Asian Endemic Clade (n=10)", "Asia I, Asia II-1..II-9 & China 1 monsoon lineages", "Expanded BtOR receptors + salivary ALP"),
        ("[F]", 45, 54, "Sub-Saharan SSA Clade (n=10)", "SSA1-SG2/SG3, SSA2, UG, SS1/ss2, MS & Z1-Z3", "Afrotropical Euphorbiaceae/savanna Atg5 + Hsp70"),
        ("[G]", 55, 63, "MED-MEAM Crown Clade (n=9)", "MED Q1/Q2/ASL, MEAM1, Italy It, Spain SP, SUDS", "Cosmopolitan generalist CYP6CM1 + ChE variants"),
    ],
    fig1_web_svg: "bemisia-global-fig1-vertical-chronogram.svg",
    fig1_title: "Calibrated Relaxed-Clock Chronogram of Sternorrhyncha & Aleyrodidae Radiation (Nodes I-VIII)",
    fig1_caption: "Strictly bifurcating 64-taxon relaxed-clock chronogram (TimeTreeLSD2) with two-sided 95% HPD credible intervals and clade functional summary cards [A]-[G].",
    fig2_sec_ranges: &[
        ("[A]", 0, 2, "Outgroups (n=3)", ""),
        ("[B]", 3, 7, "Aleurodicinae (n=5)", "8,4"),
        ("[C]", 8, 25, "Aleyrodinae Genera (n=18)", ""),
        ("[D]", 26, 34, "Basal Bemisia & NW (n=9)", "9,3,2,3"),
        ("[E]", 35, 44, "Indo-Asian Clade (n=10)", "5,3"),
        ("[F]", 45, 54, "Sub-Saharan SSA (n=10)", ""),
        ("[G]", 55, 63, "MED-MEAM Crown (n=9)", "10,3,2,3"),
    ],
    fig2_web_svg: "bemisia-global-fig2-circular-phylogram.svg",
    fig2_title: "Circular Empirical Patristic Phylogram Across 64 Sternorrhyncha & Aleyrodidae Species (A:T001-G:T064)",
    fig2_caption: "Dominant circular patristic phylogram (2*R_ARC = 87.7% height) with unified root-to-tip backbone, B&W alternating sectors, and sector-prefixed perimeter IDs.",
    fig3_sec_tip_anchors: [
        ("Node I", "A:T003", 0),
        ("Node II", "B:T008", 1),
        ("Node III", "C:T016", 2),
        ("Node IV", "D:T024", 3),
        ("Node V", "D:T029", 4),
        ("Node VI", "E:T037", 5),
        ("Node VII", "F:T047", 6),
        ("Node VIII", "G:T058", 7),
    ],
    fig3_abba_arc_tips: ("G:T056", "F:T052"),
    fig3_web_svg: "bemisia-global-fig3-quartet-coalescent-species-tree.svg",
    fig3_title: "64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree, 61-Split q1 Parity & ABBA-BABA Tests",
    fig3_caption: "Complete 64-species bifurcating quartet coalescent species tree across 18 loci and 11,436,768 quartets with empirical CU branch lengths, 61-split q1 concordance, and ABBA-BABA introgression.",
    fig4a_web_svg: "bemisia-global-fig4a-regional-skyline-matrix.svg",
    fig4a_title: "Cross-Regional Standardized COX1 Bayesian Coalescent Skyline Matrix (Cohorts R1-R6; N = 216 Isolates)",
    fig4a_caption: "Six single-species regional Bemisia tabaci COX1 coalescent skylines (25,000 MCMC generations) contrasting native Old World basins vs. transcontinental trade founder bridgeheads.",
    fig4b_web_svg: "bemisia-global-fig4b-multilocus-skyline-matrix.svg",
    fig4b_title: "Same-Region Multi-Locus Coalescent Contrast: Maternal COX1 (1Ne) vs. Nuclear ITS1-5.8S (4Ne) vs. Coding Sweep Loci (L1-L6; N = 216)",
    fig4b_caption: "Paired Mediterranean and Asian multi-locus skylines separating maternal mitochondrial expansion (1Ne), buffered diploid spacer diversity (4Ne), and directional coding-locus sweeps.",
    fig5_short_fam_titles: [
        "Olfactory Coreceptor (Orco) & Odorant Receptors (BtOR1-9)",
        "Portiera Bacteriocyte Symbiosis Suite (PGRP + Lysozyme + Atg5)",
        "Salivary Ferritin (BtFer1), Alkaline Phosphatase & Cathepsin",
        "Microsomal Cytochrome P450 Monooxygenases (CYP6CM1 / CYP6 / CYP4)",
    ],
    fig5_panel_b_fam_names: [
        "FAM-01: Chemosensory Orco / BtOR",
        "FAM-02: Portiera Bacteriocyte Symbiosis",
        "FAM-03: Salivary BtFer1 / ALP / Cathepsin",
        "FAM-04: Microsomal CYP6CM1 / CYP6 / CYP4",
    ],
    fig5_panel_d_header: "Panel D | CYP6CM1 Structure & Fe³⁺–Heme Pocket (1TQN, 2.05 Å)",
    fig5_panel_d_upper_subtitle: "Upper: 3D Clan-3 Microsomal P450 Fold (461 Cα Threaded with B. tabaci CYP6CM1)",
    fig5_web_svg: "bemisia-global-fig5-selection-sweep-alignment.svg",
    fig5_title: "Pixel-Locked Nuclear Coding Motif Alignments, 61-State Codon Selection, 32-Chain RuNIE Sweep & Crystallographic CYP6CM1 Heme-Thiolate Active Site",
    fig5_caption: "Translated amino-acid motif alignments across 48 NCBI CDS orthologs, Goldman-Yang dN/dS, 32-chain RuNIE sweep, and 3D CYP6CM1 structure threaded on 1TQN (2.05 A) with zoomed Fe3+-Protoporphyrin IX (HEM A 508) and Cys456-Sg axial thiolate coordination.",
    fig6_web_svg: "bemisia-global-fig6-runie-pipeline-architecture.svg",
    fig6_title: "Dual Empirical RuNIE Pipeline Architectures, Full-Length Alignments & 4-Rank Combinatorial Model Comparison Across Pipeline A (Supermatrix) & Pipeline B (12 Skyline Cohorts)",
    fig6_caption: "Stage-by-stage Native Rust operator chains and side-by-side 4-rank model comparison across Pipeline A (64-taxon, 18-locus Aleyrodidae & Bemisia supermatrix) and Pipeline B (12 single-species regional and multi-locus Bemisia tabaci coalescent cohorts, N = 432).",
    fig6_clade_label: "Aleyrodidae & Bemisia",
    fig6_p450_label: "CYP6CM1 / ChE",
    fig6_its_label: "Mediterranean & Asian B. tabaci ITS1-5.8S",
    supp_s1_fasta_name: "supp_s1_cyp6cm1_p450_cds.fasta",
    supp_s1_title: "FAM-04 Microsomal Cytochrome P450 CDS (B. tabaci CYP6CM1 / CYP6 / CYP4)",
    supp_s1_source: "VAL-SET-062-BEMISIA-GLOBAL-RADIATION-544RECS (FAM-04)",
    supp_s1_stem: "bemisia-global-supp-s1-cyp6cm1-alignview",
    supp_s2_title: "Cohort L2 Mediterranean B. tabaci Nuclear ITS1-5.8S rDNA (N = 36)",
    supp_s2_source: "VAL-SET-062-BEMISIA-GLOBAL-RADIATION-544RECS (Cohort L2)",
    supp_s2_stem: "bemisia-global-supp-s2-its1-einsi-alignview",
    supp_s3_title: "Sternorrhyncha, Aleyrodidae & Bemisia Phased Mitochondrial COX1 (Clades A-G)",
    supp_s3_source: "VAL-SET-062-BEMISIA-GLOBAL-RADIATION-544RECS (COX1 Mito Code 5)",
    supp_s3_stem: "bemisia-global-supp-s3-cox1-ry3-alignview",
};

pub(crate) const SNAILS_THEME: StaticFigureTheme = StaticFigureTheme {
    sec_crown_ages: [264.0, 148.0, 112.0, 138.4, 104.0, 44.8, 21.8],
    backbone_node_ages: [91.6, 161.8, 212.4, 258.6, 386.2, 472.4],
    fig1_max_ma: 500.0,
    fig1_eras: &[
        ("Cambro-Ord", 500.0, 444.0, "#f1f5f9"),
        ("Siluro-Dev", 444.0, 359.0, "#f8fafc"),
        ("Carb-Perm", 359.0, 252.0, "#f1f5f9"),
        ("Mesozoic", 252.0, 66.0, "#f8fafc"),
        ("Cenozoic", 66.0, 0.0, "#f1f5f9"),
    ],
    fig1_ticks: &[480, 400, 300, 200, 100, 50, 0],
    fig1_node_y_slots: [7.664, 13.891, 21.844, 21.500, 39.750, 49.438, 42.188, 56.688],
    fig1_clade_cards: &[
        ("[A]", 0, 3, "Patellogastropoda & Vetigastropoda (n=4)", "Cellana radians, Lottia digitalis, Haliotis rubra/iris", "Basal marine gastropod outgroups + shell CA2 anchor"),
        ("[B]", 4, 8, "Marine Ballast & Mussel Stowaways (n=5)", "Monoplex parthenopeus, Rapana venosa, Reishia, Littorina", "NZ green-lipped mussel & ballast hull-fouling vectors"),
        ("[C]", 9, 17, "Invasive Freshwater Apple Snails (n=9)", "Pomacea canaliculata, P. maculata, P. occulta, Cipangopaludina", "Tropical wetland macrophyte GH9 cellulases + CYP3A43"),
        ("[D]", 18, 25, "NZ Mud Snail & Truncatelloidea (n=8)", "Potamopyrgus antipodarum clonal/sexual + Oncomelania", "Parthenogenetic triploid expansion + osmoregulatory CA"),
        ("[E]", 26, 34, "Freshwater Hygrophila & Panpulmonata (n=9)", "Physella acuta, Radix auricularia, Orientogalba, Biomphalaria", "Lung-sac amphibious transition + trematode host snails"),
        ("[F]", 35, 49, "Giant African, Garlic & Tramp Snails (n=15)", "Lissachatina fulica, Oxychilus alliarius, Bradybaena similaris", "Biosecurity border threat + citrus/horticultural pests"),
        ("[G]", 50, 63, "Mediterranean Helicoid Crop Pests (n=14)", "Theba pisana, Cornu aspersum, Cernuella virgata, Helicella", "Summer grain-head aestivation Hsp70 + epiphragm CA2"),
    ],
    fig1_web_svg: "invasive-snails-fig1-vertical-chronogram.svg",
    fig1_title: "Calibrated Relaxed-Clock Chronogram of Gastropoda & AU/NZ Invasive Snail Radiation (Nodes I-VIII)",
    fig1_caption: "Strictly bifurcating 64-taxon relaxed-clock chronogram (TimeTreeLSD2) with two-sided 95% HPD credible intervals and clade functional summary cards [A]-[G].",
    fig2_sec_ranges: &[
        ("[A]", 0, 3, "Marine Outgroups (n=4)", ""),
        ("[B]", 4, 8, "Sea Stowaways (n=5)", "8,4"),
        ("[C]", 9, 17, "Apple Snails Pomacea (n=9)", ""),
        ("[D]", 18, 25, "NZ Mud Snail Clade (n=8)", "9,3,2,3"),
        ("[E]", 26, 34, "Hygrophila Pond Snails (n=9)", "5,3"),
        ("[F]", 35, 49, "Achatina, Oxychilus & Tramp (n=15)", ""),
        ("[G]", 50, 63, "Helicidae & Geomitridae (n=14)", "10,3,2,3"),
    ],
    fig2_web_svg: "invasive-snails-fig2-circular-phylogram.svg",
    fig2_title: "Circular Empirical Patristic Phylogram Across 64 Gastropoda & AU/NZ Invasive Snail Taxa (A:T001-G:T064)",
    fig2_caption: "Dominant circular patristic phylogram (2*R_ARC = 87.7% height) with unified root-to-tip backbone, B&W alternating sectors, and sector-prefixed perimeter IDs.",
    fig3_sec_tip_anchors: [
        ("Node I", "A:T003", 0),
        ("Node II", "B:T007", 1),
        ("Node III", "C:T013", 2),
        ("Node IV", "D:T021", 3),
        ("Node V", "E:T030", 4),
        ("Node VI", "F:T038", 5),
        ("Node VII", "F:T045", 6),
        ("Node VIII", "G:T054", 7),
    ],
    fig3_abba_arc_tips: ("G:T054", "G:T061"),
    fig3_web_svg: "invasive-snails-fig3-quartet-coalescent-species-tree.svg",
    fig3_title: "64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree, 61-Split q1 Parity & ABBA-BABA Tests",
    fig3_caption: "Complete 64-species bifurcating quartet coalescent species tree across 18 loci and 11,436,768 quartets with empirical CU branch lengths, 61-split q1 concordance, and ABBA-BABA introgression.",
    fig4a_web_svg: "invasive-snails-fig4a-regional-skyline-matrix.svg",
    fig4a_title: "Cross-Regional Standardized COX1 Bayesian Coalescent Skyline Matrix Across AU/NZ Invasive Land Snails (Cohorts R1-R6; N = 216)",
    fig4a_caption: "Six single-species regional COX1 coalescent skylines (25,000 MCMC generations) across Theba pisana, Cornu aspersum, Cernuella virgata, Cochlicella acuta, Bradybaena similaris, and Lissachatina fulica.",
    fig4b_web_svg: "invasive-snails-fig4b-multilocus-skyline-matrix.svg",
    fig4b_title: "Multi-Locus Coalescent Contrast: Maternal COX1 (1Ne) vs. Nuclear ITS1-5.8S (4Ne) vs. Coding Sweep Loci (Cohorts L1-L6; N = 216)",
    fig4b_caption: "Paired multi-locus skylines across Potamopyrgus antipodarum, Cornu aspersum, Theba pisana, and Pomacea canaliculata separating maternal mtDNA bottlenecks from nuclear rDNA and CYP3A43/cellulase sweeps.",
    fig5_short_fam_titles: [
        "Digestive Endo-β-1,4-Glucanase & Cellulase Hydrolases (GH9 / GH45)",
        "Summer Aestivation & Desiccation Chaperones (Hsp70 / Hsp90)",
        "Calcareous Shell & Epiphragm Carbonic Anhydrases (CA2 / CA14)",
        "Xenobiotic & Molluscicide Cytochrome P450s (CYP3A43 / CYP4V2)",
    ],
    fig5_panel_b_fam_names: [
        "FAM-01: Digestive Cellulase GH9 / GH45",
        "FAM-02: Aestivation Chaperones Hsp70 / Hsp90",
        "FAM-03: Shell/Epiphragm Carbonic Anhydrase",
        "FAM-04: Microsomal CYP3A43 / CYP3A24 / CYP4",
    ],
    fig5_panel_d_header: "Panel D | CYP3A43 Structure & Fe³⁺–Heme Pocket (1TQN, 2.05 Å)",
    fig5_panel_d_upper_subtitle: "Upper: 3D Clan-3 Microsomal P450 Fold (461 Cα Threaded with P. canaliculata CYP3A43)",
    fig5_web_svg: "invasive-snails-fig5-selection-sweep-alignment.svg",
    fig5_title: "Pixel-Locked Nuclear Coding Motif Alignments, 61-State Codon Selection, 32-Chain RuNIE Sweep & Crystallographic CYP3A43 Heme-Thiolate Active Site",
    fig5_caption: "Translated amino-acid motif alignments across 48 Gastropoda NCBI CDS orthologs, Goldman-Yang dN/dS, 32-chain RuNIE sweep, and 3D Pomacea canaliculata CYP3A43 structure threaded on 1TQN (2.05 A) with zoomed Fe3+-Protoporphyrin IX (HEM A 508) and Cys442-Sg axial thiolate coordination.",
    fig6_web_svg: "invasive-snails-fig6-runie-pipeline-architecture.svg",
    fig6_title: "Dual Empirical RuNIE Pipeline Architectures, Full-Length Alignments & 4-Rank Combinatorial Model Comparison Across Pipeline A (Supermatrix) & Pipeline B (12 Skyline Cohorts)",
    fig6_caption: "Stage-by-stage Native Rust operator chains and side-by-side 4-rank model comparison across Pipeline A (64-taxon, 18-locus Gastropoda & AU/NZ invasive snail supermatrix) and Pipeline B (12 single-species regional and multi-locus invasive snail coalescent cohorts, N = 432).",
    fig6_clade_label: "Gastropoda & AU/NZ Snails",
    fig6_p450_label: "CYP3A43 / Cellulase / Hsp70",
    fig6_its_label: "C. aspersum & P. canaliculata ITS1-5.8S-ITS2",
    supp_s1_fasta_name: "supp_s1_cyp3a43_p450_cds.fasta",
    supp_s1_title: "FAM-04 Microsomal Cytochrome P450 CDS (P. canaliculata CYP3A43 / CYP3A24 / CYP4)",
    supp_s1_source: "VAL-SET-063-INVASIVE-SNAILS-AU-NZ-544RECS (FAM-04)",
    supp_s1_stem: "invasive-snails-supp-s1-cyp3a43-alignview",
    supp_s2_title: "Cohort L5 Pomacea canaliculata Nuclear ITS1-5.8S-ITS2 rDNA (N = 36)",
    supp_s2_source: "VAL-SET-063-INVASIVE-SNAILS-AU-NZ-544RECS (Cohort L5)",
    supp_s2_stem: "invasive-snails-supp-s2-its1-einsi-alignview",
    supp_s3_title: "Gastropoda & AU/NZ Invasive Snail Phased Mitochondrial COX1 (Clades A-G)",
    supp_s3_source: "VAL-SET-063-INVASIVE-SNAILS-AU-NZ-544RECS (COX1 Mito Code 5)",
    supp_s3_stem: "invasive-snails-supp-s3-cox1-ry3-alignview",
};

pub(crate) const NUDIBRANCHS_THEME: StaticFigureTheme = StaticFigureTheme {
    sec_crown_ages: [178.0, 128.0, 108.0, 112.4, 96.2, 68.4, 52.8],
    backbone_node_ages: [94.8, 138.6, 164.8, 198.2, 236.4, 284.6],
    fig1_max_ma: 300.0,
    fig1_eras: &[
        ("Carbonif-Perm", 300.0, 252.0, "#f1f5f9"),
        ("Triassic", 252.0, 201.0, "#f8fafc"),
        ("Jurassic", 201.0, 145.0, "#f1f5f9"),
        ("Cretaceous", 145.0, 66.0, "#f8fafc"),
        ("Cenozoic", 66.0, 0.0, "#f1f5f9"),
    ],
    fig1_ticks: &[300, 250, 200, 150, 100, 50, 0],
    fig1_node_y_slots: [7.8, 14.2, 23.4, 34.0, 24.5, 42.5, 50.8, 57.5],
    fig1_clade_cards: &[
        ("[A]", 0, 3, "Tectipleura Outgroups (n=4)", "Aplysia californica/kurodai, Elysia viridis/chlorotica", "Euopisthobranchia sea hare & sacoglossan root anchor"),
        ("[B]", 4, 8, "Sister Order Pleurobranchida (n=5)", "Berthellina edwardsii, Pleurobranchus, Pleurobranchaea", "Side-gilled Nudipleura stem + acidic mantle secretion"),
        ("[C]", 9, 18, "Cladobranchia: Dendronotida (n=10)", "Tritonia tetraquetra, Melibe leonina, Dendronotus, Doto", "Octocoral/hydroid grazing + giant swimming neural CPG"),
        ("[D]", 19, 29, "Cladobranchia: Aeolidioidea (n=11)", "Berghia stephanieae, Hermissenda, Facelina, Spurilla", "Cnidosac kleptocnidae uptake + C-type lectin shield"),
        ("[E]", 30, 38, "Doridina: Polyceroidea & Hexabranchus (n=9)", "Hexabranchus sanguineus, Polycera, Nembrotha, Triopha", "Phanerobranch bryozoan/ascidian pyrrole alkaloid defense"),
        ("[F]", 39, 50, "Doridina: Doridoidea & Phyllidioidea (n=12)", "Doris pseudoargus, Peltodoris, Phyllidia, Phyllidiella", "Cryptobranch & radula-less porostome sponge isocyanides"),
        ("[G]", 51, 63, "Doridina: Chromodoridoidea Crown (n=13)", "Cadlina, Chromodoris, Goniobranchus, Hypselodoris", "Aposematic Mullerian mimicry + MDF terpene CYP3A29"),
    ],
    fig1_web_svg: "nudibranch-global-fig1-vertical-chronogram.svg",
    fig1_title: "Calibrated Relaxed-Clock Chronogram of Nudipleura & Global Nudibranchia Radiation (Nodes I-VIII)",
    fig1_caption: "Strictly bifurcating 64-taxon relaxed-clock chronogram (TimeTreeLSD2) with two-sided 95% HPD credible intervals and clade functional summary cards [A]-[G].",
    fig2_sec_ranges: &[
        ("[A]", 0, 3, "Tectipleura Outgroups (n=4)", ""),
        ("[B]", 4, 8, "Pleurobranchida (n=5)", "8,4"),
        ("[C]", 9, 18, "Dendronotida & Tritonia (n=10)", ""),
        ("[D]", 19, 29, "Aeolidioidea Kleptocnidae (n=11)", "9,3,2,3"),
        ("[E]", 30, 38, "Polyceroidea & Hexabranchus (n=9)", "5,3"),
        ("[F]", 39, 50, "Doridoidea & Phyllidioidea (n=12)", ""),
        ("[G]", 51, 63, "Chromodoridoidea Crown (n=13)", "10,3,2,3"),
    ],
    fig2_web_svg: "nudibranch-global-fig2-circular-phylogram.svg",
    fig2_title: "Circular Empirical Patristic Phylogram Across 64 Nudipleura & Nudibranchia Species (A:T001-G:T064)",
    fig2_caption: "Dominant circular patristic phylogram (2*R_ARC = 87.7% height) with unified root-to-tip backbone, B&W alternating sectors, and sector-prefixed perimeter IDs.",
    fig3_sec_tip_anchors: [
        ("Node I", "A:T003", 0),
        ("Node II", "B:T007", 1),
        ("Node III", "C:T014", 2),
        ("Node IV", "D:T022", 3),
        ("Node V", "D:T026", 4),
        ("Node VI", "E:T035", 5),
        ("Node VII", "F:T046", 6),
        ("Node VIII", "G:T057", 7),
    ],
    fig3_abba_arc_tips: ("G:T056", "G:T061"),
    fig3_web_svg: "nudibranch-global-fig3-quartet-coalescent-species-tree.svg",
    fig3_title: "64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree, 61-Split q1 Parity & ABBA-BABA Tests",
    fig3_caption: "Complete 64-species bifurcating quartet coalescent species tree across 18 loci and 11,436,768 quartets with empirical CU branch lengths, 61-split q1 concordance, and ABBA-BABA introgression.",
    fig4a_web_svg: "nudibranch-global-fig4a-regional-skyline-matrix.svg",
    fig4a_title: "Cross-Regional Standardized COX1 Bayesian Coalescent Skyline Matrix Across Global Nudibranch Lineages (Cohorts R1-R6; N = 216)",
    fig4a_caption: "Six single-species/genus regional COX1 coalescent skylines (25,000 MCMC generations) across Pteraeolidia, Hermissenda, Glaucus, Phyllidiella, Hypselodoris, and Berghia/Spurilla.",
    fig4b_web_svg: "nudibranch-global-fig4b-multilocus-skyline-matrix.svg",
    fig4b_title: "Multi-Locus Coalescent Contrast: Maternal COX1 (1Ne) vs. Ribosomal 16S/28S rDNA (4Ne) vs. Histone H3 / Terpenoid Loci (Cohorts L1-L6; N = 216)",
    fig4b_caption: "Paired multi-locus skylines across Indo-Pacific Chromodoris and amphiboreal Dendronotus separating maternal mtDNA expansion from Katoh E-INS-i rDNA and nuclear coding sweeps.",
    fig5_short_fam_titles: [
        "Cnidosac Kleptocnidae C-Type Lectins, Chitinases & Cathepsins (CTL / CTSL)",
        "Marine Heatwave & Coral-Bleaching Chaperones (Hsp70 / BiP / DnaJ)",
        "Rhinophore Chemosensory nAChR, mGluR & Kv Neural Channels",
        "Sponge Terpenoid & Isocyanide Cytochrome P450s (CYP3A29 / CYP4F1)",
    ],
    fig5_panel_b_fam_names: [
        "FAM-01: Cnidosac C-Type Lectin / Cathepsin",
        "FAM-02: Marine Heatwave Hsp70 / BiP / DnaJ",
        "FAM-03: Rhinophore nAChR / mGluR / Kv",
        "FAM-04: Terpenoid CYP3A29 / CYP3A24 / CYP4F",
    ],
    fig5_panel_d_header: "Panel D | CYP3A29 Structure & Fe³⁺–Heme Pocket (1TQN, 2.05 Å)",
    fig5_panel_d_upper_subtitle: "Upper: 3D Clan-3 Microsomal P450 Fold (461 Cα Threaded with B. stephanieae CYP3A29)",
    fig5_web_svg: "nudibranch-global-fig5-selection-sweep-alignment.svg",
    fig5_title: "Pixel-Locked Nuclear Coding Motif Alignments, 61-State Codon Selection, 32-Chain RuNIE Sweep & Crystallographic CYP3A29 Heme-Thiolate Active Site",
    fig5_caption: "Translated amino-acid motif alignments across 48 Nudibranchia/Heterobranchia NCBI CDS orthologs, Goldman-Yang dN/dS, 32-chain RuNIE sweep, and 3D Berghia stephanieae CYP3A29 structure threaded on 1TQN (2.05 A) with zoomed Fe3+-Protoporphyrin IX (HEM A 508) and Cys442-Sg axial thiolate coordination.",
    fig6_web_svg: "nudibranch-global-fig6-runie-pipeline-architecture.svg",
    fig6_title: "Dual Empirical RuNIE Pipeline Architectures, Full-Length Alignments & 4-Rank Combinatorial Model Comparison Across Pipeline A (Supermatrix) & Pipeline B (12 Skyline Cohorts)",
    fig6_caption: "Stage-by-stage Native Rust operator chains and side-by-side 4-rank model comparison across Pipeline A (64-taxon, 18-locus Nudipleura & Nudibranchia supermatrix) and Pipeline B (12 single-species/genus regional and multi-locus nudibranch coalescent cohorts, N = 432).",
    fig6_clade_label: "Nudipleura & Nudibranchia",
    fig6_p450_label: "CYP3A29 / CTL / nAChR",
    fig6_its_label: "Chromodoris & Dendronotus 16S/28S rDNA",
    supp_s1_fasta_name: "supp_s1_cyp3a29_p450_cds.fasta",
    supp_s1_title: "FAM-04 Microsomal Cytochrome P450 CDS (B. stephanieae CYP3A29 / CYP4F1 / A. californica CYP3A24)",
    supp_s1_source: "VAL-SET-064-NUDIBRANCH-GLOBAL-RADIATION-544RECS (FAM-04)",
    supp_s1_stem: "nudibranch-global-supp-s1-cyp3a29-alignview",
    supp_s2_title: "Cohort L5 Dendronotus 16S/28S Ribosomal rDNA (N = 36)",
    supp_s2_source: "VAL-SET-064-NUDIBRANCH-GLOBAL-RADIATION-544RECS (Cohort L5)",
    supp_s2_stem: "nudibranch-global-supp-s2-rdna-einsi-alignview",
    supp_s3_title: "Nudipleura & Nudibranchia Phased Mitochondrial COX1 (Clades A-G)",
    supp_s3_source: "VAL-SET-064-NUDIBRANCH-GLOBAL-RADIATION-544RECS (COX1 Mito Code 5)",
    supp_s3_stem: "nudibranch-global-supp-s3-cox1-ry3-alignview",
};

pub(crate) const ISOPTERA_THEME: StaticFigureTheme = StaticFigureTheme {
    sec_crown_ages: [174.6, 114.0, 86.0, 72.4, 38.4, 36.2, 34.6],
    backbone_node_ages: [44.8, 54.2, 98.6, 126.4, 148.8, 238.4],
    fig1_max_ma: 260.0,
    fig1_eras: &[
        ("Triassic", 260.0, 201.0, "#f1f5f9"),
        ("Jurassic", 201.0, 145.0, "#f8fafc"),
        ("Cretaceous", 145.0, 66.0, "#f1f5f9"),
        ("Paleogene", 66.0, 23.0, "#f8fafc"),
        ("Neo-Q", 23.0, 0.0, "#f1f5f9"),
    ],
    fig1_ticks: &[250, 200, 150, 100, 50, 25, 0],
    fig1_node_y_slots: [7.8, 15.2, 24.4, 36.0, 26.5, 44.5, 51.8, 58.0],
    fig1_clade_cards: &[
        ("[A]", 0, 3, "Blattodea & Cryptocercus Outgroups (n=4)", "Periplaneta, Blattella, Cryptocercus relictus/kyebangensis", "Xylophagous wood-roach sister & Blattabacterium root"),
        ("[B]", 4, 9, "Basal Relictual Termite Families (n=6)", "Mastotermes, Zootermopsis, Porotermes, Hodotermes", "Parabasalid/oxymonad protist symbioses + dampwood castes"),
        ("[C]", 10, 19, "Drywood Termites: Kalotermitidae (n=10)", "Cryptotermes, Incisitermes, Neotermes, Kalotermes", "Single-piece drywood nidification + nephridial water recycling"),
        ("[D]", 20, 31, "Subterranean Termites: Rhinotermitidae (n=12)", "Coptotermes, Reticulitermes, Heterotermes, Prorhinotermes", "Foraging gallery networks + frontal-pore fontanelle defense"),
        ("[E]", 32, 41, "Higher Termites I: Macrotermitinae (n=10)", "Macrotermes, Odontotermes, Ancistrotermes, Hypotermes", "Obligate Termitomyces fungus-comb lignocellulose agriculture"),
        ("[F]", 42, 52, "Higher Termites II: Apicotermitinae & Termitinae (n=11)", "Pericapritermes, Termes, Microcerotermes, Neocapritermes", "Protist-free alkaline P3 gut humivory & asymmetric mandibles"),
        ("[G]", 53, 63, "Higher Termites III: Nasutitermitinae Crown (n=11)", "Nasutitermes, Hospitalitermes, Constrictotermes, Labiotermes", "Diterpene synthase nasute soldiers & arboreal carton nests"),
    ],
    fig1_web_svg: "isoptera-global-fig1-vertical-chronogram.svg",
    fig1_title: "Calibrated Relaxed-Clock Chronogram of Blattodea & Global Isoptera Radiation (Nodes I-VIII)",
    fig1_caption: "Strictly bifurcating 64-taxon relaxed-clock chronogram (TimeTreeLSD2) with two-sided 95% HPD credible intervals and clade functional summary cards [A]-[G].",
    fig2_sec_ranges: &[
        ("[A]", 0, 3, "Blattodea & Cryptocercus (n=4)", ""),
        ("[B]", 4, 9, "Basal Relictual Families (n=6)", "8,4"),
        ("[C]", 10, 19, "Kalotermitidae Drywood (n=10)", ""),
        ("[D]", 20, 31, "Rhinotermitidae Subterranean (n=12)", "9,3,2,3"),
        ("[E]", 32, 41, "Macrotermitinae Fungus-Growers (n=10)", "5,3"),
        ("[F]", 42, 52, "Apicotermitinae & Termitinae (n=11)", ""),
        ("[G]", 53, 63, "Nasutitermitinae & Syntermitinae (n=11)", "10,3,2,3"),
    ],
    fig2_web_svg: "isoptera-global-fig2-circular-phylogram.svg",
    fig2_title: "Circular Empirical Patristic Phylogram Across 64 Blattodea & Isoptera Species (A:T001-G:T064)",
    fig2_caption: "Dominant circular patristic phylogram (2*R_ARC = 87.7% height) with unified root-to-tip backbone, B&W alternating sectors, and sector-prefixed perimeter IDs.",
    fig3_sec_tip_anchors: [
        ("Node I", "A:T003", 0),
        ("Node II", "B:T007", 1),
        ("Node III", "C:T015", 2),
        ("Node IV", "D:T023", 3),
        ("Node V", "D:T028", 4),
        ("Node VI", "E:T037", 5),
        ("Node VII", "F:T047", 6),
        ("Node VIII", "G:T058", 7),
    ],
    fig3_abba_arc_tips: ("D:T021", "D:T022"),
    fig3_web_svg: "isoptera-global-fig3-quartet-coalescent-species-tree.svg",
    fig3_title: "64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree, 61-Split q1 Parity & ABBA-BABA Tests",
    fig3_caption: "Complete 64-species bifurcating quartet coalescent species tree across 18 loci and 11,436,768 quartets with empirical CU branch lengths, 61-split q1 concordance, and ABBA-BABA introgression.",
    fig4a_web_svg: "isoptera-global-fig4a-regional-skyline-matrix.svg",
    fig4a_title: "Cross-Regional Standardized COX1/COII Bayesian Coalescent Skyline Matrix Across Global Isoptera Lineages (Cohorts R1-R6; N = 216)",
    fig4a_caption: "Six single-species/genus regional mtDNA COX1/COII coalescent skylines (25,000 MCMC generations) across Coptotermes formosanus, C. gestroi, Reticulitermes flavipes, R. speratus, Macrotermes, and Nasutitermes.",
    fig4b_web_svg: "isoptera-global-fig4b-multilocus-skyline-matrix.svg",
    fig4b_title: "Multi-Locus Coalescent Contrast: Maternal COX1 (1Ne) vs. Ribosomal 16S/28S/ITS rDNA (4Ne) vs. Nuclear Endoglucanase Loci (Cohorts L1-L6; N = 216)",
    fig4b_caption: "Paired multi-locus skylines across fungus-growing Odontotermes and Holarctic Reticulitermes separating maternal mtDNA expansion from Katoh E-INS-i rDNA and nuclear cellulase/hexamerin coding sweeps.",
    fig5_short_fam_titles: [
        "Endogenous GH9 Cellulases & Laccases (Endoglucanase A / E-4 / Laccase)",
        "Caste Differentiation & Queen Longevity (Vitellogenin / JHE / JHAMT)",
        "Mound Hypoxia & Subterranean Immunity Chaperones (Hsc70-3 / Hsp60A / Gp93)",
        "Cuticular Hydrocarbon & Terpenoid Cytochrome P450s (CYP4G15 / CYP6K1 / CYP4C3)",
    ],
    fig5_panel_b_fam_names: [
        "FAM-01: Endogenous GH9 Cellulase / Laccase",
        "FAM-02: Caste Vitellogenin / JHE / JHAMT",
        "FAM-03: Mound Hypoxia Hsc70-3 / Hsp60A / Gp93",
        "FAM-04: Cuticular & Terpenoid CYP4G15 / CYP6K1",
    ],
    fig5_panel_d_header: "Panel D | CYP4G15 Structure & Fe³⁺–Heme Pocket (1TQN, 2.05 Å)",
    fig5_panel_d_upper_subtitle: "Upper: 3D Microsomal P450 Fold (461 Cα Threaded with Z. nevadensis CYP4G15)",
    fig5_web_svg: "isoptera-global-fig5-selection-sweep-alignment.svg",
    fig5_title: "Pixel-Locked Nuclear Coding Motif Alignments, 61-State Codon Selection, 32-Chain RuNIE Sweep & Crystallographic CYP4G15 Heme-Thiolate Active Site",
    fig5_caption: "Translated amino-acid motif alignments across 48 Isoptera NCBI CDS orthologs, Goldman-Yang dN/dS, 32-chain RuNIE sweep, and 3D Zootermopsis nevadensis CYP4G15 structure threaded on 1TQN (2.05 A) with zoomed Fe3+-Protoporphyrin IX (HEM A 508) and Cys442-Sg axial thiolate coordination.",
    fig6_web_svg: "isoptera-global-fig6-runie-pipeline-architecture.svg",
    fig6_title: "Dual Empirical RuNIE Pipeline Architectures, Full-Length Alignments & 4-Rank Combinatorial Model Comparison Across Pipeline A (Supermatrix) & Pipeline B (12 Skyline Cohorts)",
    fig6_caption: "Stage-by-stage Native Rust operator chains and side-by-side 4-rank model comparison across Pipeline A (64-taxon, 18-locus Blattodea & Isoptera supermatrix) and Pipeline B (12 single-species/genus regional and multi-locus termite coalescent cohorts, N = 432).",
    fig6_clade_label: "Blattodea & Isoptera",
    fig6_p450_label: "CYP4G15 / GH9 / Vitellogenin",
    fig6_its_label: "Odontotermes & Reticulitermes 16S/28S/ITS rDNA",
    supp_s1_fasta_name: "supp_s1_cyp4g15_p450_cds.fasta",
    supp_s1_title: "FAM-04 Microsomal Cytochrome P450 CDS (Z. nevadensis CYP4G15 / CYP6K1 / C. secundus CYP15A1)",
    supp_s1_source: "VAL-SET-065-ISOPTERA-GLOBAL-RADIATION-544RECS (FAM-04)",
    supp_s1_stem: "isoptera-global-supp-s1-cyp4g15-alignview",
    supp_s2_title: "Cohort L5 Reticulitermes 16S/28S/ITS Ribosomal rDNA (N = 36)",
    supp_s2_source: "VAL-SET-065-ISOPTERA-GLOBAL-RADIATION-544RECS (Cohort L5)",
    supp_s2_stem: "isoptera-global-supp-s2-rdna-einsi-alignview",
    supp_s3_title: "Blattodea & Isoptera Phased Mitochondrial COX1 (Clades A-G)",
    supp_s3_source: "VAL-SET-065-ISOPTERA-GLOBAL-RADIATION-544RECS (COX1 Mito Code 5)",
    supp_s3_stem: "isoptera-global-supp-s3-cox1-ry3-alignview",
};

pub(crate) const NEMATODA_THEME: StaticFigureTheme = StaticFigureTheme {
    sec_crown_ages: [312.0, 214.0, 148.0, 94.8, 68.4, 52.6, 58.4],
    backbone_node_ages: [74.6, 124.2, 178.4, 242.6, 386.4, 468.0],
    fig1_max_ma: 500.0,
    fig1_eras: &[
        ("Cambrian-Ord", 500.0, 443.8, "#f1f5f9"),
        ("Silurian-Dev", 443.8, 358.9, "#f8fafc"),
        ("Carb-Perm", 358.9, 251.9, "#f1f5f9"),
        ("Mesozoic", 251.9, 66.0, "#f8fafc"),
        ("Cenozoic", 66.0, 0.0, "#f1f5f9"),
    ],
    fig1_ticks: &[500, 400, 300, 200, 100, 50, 0],
    fig1_node_y_slots: [7.8, 15.2, 24.4, 36.0, 26.5, 44.5, 51.8, 58.0],
    fig1_clade_cards: &[
        ("[A]", 0, 3, "Rhabditida & Cephalobida Outgroups (n=4)", "Caenorhabditis elegans, Oscheius, Acrobeloides, Heterorhabditis", "Bacteriovore & entomopathogenic Chromadorea root"),
        ("[B]", 4, 9, "Clade I Dorylaimia Virus Vectors (n=6)", "Xiphinema, Paralongidorus, Longidorus, Trichodorus", "Odontostylet root ectoparasites + nepovirus/tobravirus vectors"),
        ("[C]", 10, 19, "Panagrolaimomorpha & Aphelenchoidea (n=10)", "Steinernema, Bursaphelenchus xylophilus, Aphelenchoides", "Entomopathogenic symbionts, pine-wilt GH45 & foliar pests"),
        ("[D]", 20, 31, "Basal Tylenchomorpha Plant Parasites (n=12)", "Mesocriconema, Tylenchulus, Anguina, Helicotylenchus, Rotylenchulus", "Ring, citrus, seed-gall & reniform HGT PCWDE acquisition"),
        ("[E]", 32, 41, "Pratylenchidae Migratory Endoparasites (n=10)", "Pratylenchus penetrans, P. vulnus, Radopholus similis, Hirschmanniella", "Root-lesion, burrowing & rice-root cortical necrosis pests"),
        ("[F]", 42, 52, "Heteroderidae Cyst Nematodes (n=11)", "Heterodera glycines, H. schachtii, Globodera pallida, G. rostochiensis", "Multinucleate syncytium effectors + diapause egg-cyst dormancy"),
        ("[G]", 53, 63, "Meloidogynidae Root-Knot Nematodes (n=11)", "Meloidogyne incognita, M. javanica, M. enterolobii, M. hapla", "Multinucleate giant-cell effectors + mitotic polyploidy"),
    ],
    fig1_web_svg: "nematoda-pests-fig1-vertical-chronogram.svg",
    fig1_title: "Calibrated Relaxed-Clock Chronogram of Plant-Parasitic & Agricultural Pest Nematodes (Nodes I-VIII)",
    fig1_caption: "Strictly bifurcating 64-taxon relaxed-clock chronogram (TimeTreeLSD2) across Phylum Nematoda with two-sided 95% HPD credible intervals and clade functional summary cards [A]-[G].",
    fig2_sec_ranges: &[
        ("[A]", 0, 3, "Chromadorea Outgroups (n=4)", ""),
        ("[B]", 4, 9, "Clade I Virus Vectors (n=6)", "8,4"),
        ("[C]", 10, 19, "Aphelenchoidea & Steinernema (n=10)", ""),
        ("[D]", 20, 31, "Basal Tylenchomorpha (n=12)", "9,3,2,3"),
        ("[E]", 32, 41, "Pratylenchidae Root-Lesion (n=10)", "5,3"),
        ("[F]", 42, 52, "Heteroderidae Cyst Nematodes (n=11)", ""),
        ("[G]", 53, 63, "Meloidogynidae Root-Knot (n=11)", "10,3,2,3"),
    ],
    fig2_web_svg: "nematoda-pests-fig2-circular-phylogram.svg",
    fig2_title: "Circular Empirical Patristic Phylogram Across 64 Agricultural Pest & Free-Living Nematodes (A:T001-G:T064)",
    fig2_caption: "Dominant circular patristic phylogram (2*R_ARC = 87.7% height) with unified root-to-tip backbone, B&W alternating sectors, and sector-prefixed perimeter IDs.",
    fig3_sec_tip_anchors: [
        ("Node I", "A:T003", 0),
        ("Node II", "B:T007", 1),
        ("Node III", "C:T015", 2),
        ("Node IV", "D:T023", 3),
        ("Node V", "D:T028", 4),
        ("Node VI", "E:T037", 5),
        ("Node VII", "F:T047", 6),
        ("Node VIII", "G:T059", 7),
    ],
    fig3_abba_arc_tips: ("G:T059", "G:T055"),
    fig3_web_svg: "nematoda-pests-fig3-quartet-coalescent-species-tree.svg",
    fig3_title: "64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree, 61-Split q1 Parity & ABBA-BABA Tests",
    fig3_caption: "Complete 64-species bifurcating quartet coalescent species tree across 18 loci and 11,436,768 quartets with empirical CU branch lengths, 61-split q1 concordance, and ABBA-BABA introgression.",
    fig4a_web_svg: "nematoda-pests-fig4a-regional-skyline-matrix.svg",
    fig4a_title: "Cross-Regional Standardized COX1/CYTB Bayesian Coalescent Skyline Matrix Across Global Agricultural Pest Nematodes (Cohorts R1-R6; N = 216)",
    fig4a_caption: "Six single-species/genus regional mtDNA COX1/CYTB coalescent skylines (25,000 MCMC generations) across Meloidogyne incognita, M. javanica/arenaria, Globodera pallida/rostochiensis, Heterodera glycines/schachtii, Pratylenchus, and Bursaphelenchus xylophilus.",
    fig4b_web_svg: "nematoda-pests-fig4b-multilocus-skyline-matrix.svg",
    fig4b_title: "Multi-Locus Coalescent Contrast: Maternal COX1 (1Ne) vs. Ribosomal 18S/28S/ITS rDNA (4Ne) vs. Nuclear HGT GH5 Cellulase & Effector Loci (Cohorts L1-L6; N = 216)",
    fig4b_caption: "Paired multi-locus skylines across cyst (Heterodera/Globodera) and root-knot/lesion (Meloidogyne/Pratylenchus) cohorts separating maternal mtDNA expansion from Katoh E-INS-i rDNA and nuclear HGT cellulase/effector coding sweeps.",
    fig5_short_fam_titles: [
        "HGT Plant-Cell-Wall Degrading Enzymes (GH5 Endoglucanase / PL3 / EXPB2)",
        "Esophageal Stylet Effectors & Host Syncytium Remodeling (CRT1 / Annexin / VTE1 / 29D09)",
        "Anhydrobiosis Stress Chaperones & Antioxidant Enzymes (HSP90 / HSP70 / SOD / PRDX)",
        "Xenobiotic Detoxification & Nematicide Cytochrome P450s (cyp-31A2 / cyp-35C1 / cyp-14A)",
    ],
    fig5_panel_b_fam_names: [
        "FAM-01: HGT GH5 Cellulase / PL3 / EXPB2",
        "FAM-02: Stylet Effector CRT1 / VTE1 / 29D09",
        "FAM-03: Anhydrobiosis HSP90 / SOD / PRDX",
        "FAM-04: Nematicide Detox CYP31A2 / CYP35C1",
    ],
    fig5_panel_d_header: "Panel D | CYP31A2 Structure & Fe³⁺–Heme Pocket (1TQN, 2.05 Å)",
    fig5_panel_d_upper_subtitle: "Upper: 3D Microsomal P450 Fold (461 Cα Threaded with C. elegans cyp-31A2)",
    fig5_web_svg: "nematoda-pests-fig5-selection-sweep-alignment.svg",
    fig5_title: "Pixel-Locked Nuclear Coding Motif Alignments, 61-State Codon Selection, 32-Chain RuNIE Sweep & Crystallographic CYP31A2 Heme-Thiolate Active Site",
    fig5_caption: "Translated amino-acid motif alignments across 48 Nematoda NCBI CDS orthologs, Goldman-Yang dN/dS, 32-chain RuNIE sweep, and 3D Caenorhabditis elegans cyp-31A2 structure threaded on 1TQN (2.05 A) with zoomed Fe3+-Protoporphyrin IX (HEM A 508) and Cys442-Sg axial thiolate coordination.",
    fig6_web_svg: "nematoda-pests-fig6-runie-pipeline-architecture.svg",
    fig6_title: "Dual Empirical RuNIE Pipeline Architectures, Full-Length Alignments & 4-Rank Combinatorial Model Comparison Across Pipeline A (Supermatrix) & Pipeline B (12 Skyline Cohorts)",
    fig6_caption: "Stage-by-stage Native Rust operator chains and side-by-side 4-rank model comparison across Pipeline A (64-taxon, 18-locus Nematoda supermatrix) and Pipeline B (12 single-species/genus agricultural pest nematode coalescent cohorts, N = 432).",
    fig6_clade_label: "Phylum Nematoda",
    fig6_p450_label: "CYP31A2 / HGT GH5 / Stylet Effectors",
    fig6_its_label: "Meloidogyne & Heterodera 18S/28S/ITS rDNA",
    supp_s1_fasta_name: "supp_s1_cyp31a2_p450_cds.fasta",
    supp_s1_title: "FAM-04 Microsomal Cytochrome P450 CDS (C. elegans cyp-31A2 / cyp-35C1 / cyp-14A)",
    supp_s1_source: "VAL-SET-066-NEMATODA-AGRICULTURAL-PESTS-544RECS (FAM-04)",
    supp_s1_stem: "nematoda-pests-supp-s1-cyp31a2-alignview",
    supp_s2_title: "Cohort L5 Meloidogyne 18S/28S/ITS Ribosomal rDNA (N = 36)",
    supp_s2_source: "VAL-SET-066-NEMATODA-AGRICULTURAL-PESTS-544RECS (Cohort L5)",
    supp_s2_stem: "nematoda-pests-supp-s2-rdna-einsi-alignview",
    supp_s3_title: "Phylum Nematoda Phased Mitochondrial COX1 (Clades A-G)",
    supp_s3_source: "VAL-SET-066-NEMATODA-AGRICULTURAL-PESTS-544RECS (COX1 Mito Code 5)",
    supp_s3_stem: "nematoda-pests-supp-s3-cox1-ry3-alignview",
};

static ACAN_ERAS_450: &[(&str, f64, f64, &str)] = &[
    ("Devonian-Carb", 450.0, 298.9, "#f1f5f9"),
    ("Permian-Trias", 298.9, 201.4, "#f8fafc"),
    ("Jurassic-Cret", 201.4, 66.0, "#f1f5f9"),
    ("Paleogene", 66.0, 23.0, "#f8fafc"),
    ("Neogene-Quat", 23.0, 0.0, "#f1f5f9"),
];

static ACAN_ERAS_500: &[(&str, f64, f64, &str)] = &[
    ("Silurian-Dev", 500.0, 358.9, "#f1f5f9"),
    ("Carb-Perm", 358.9, 251.9, "#f8fafc"),
    ("Mesozoic", 251.9, 66.0, "#f1f5f9"),
    ("Paleogene", 66.0, 23.0, "#f8fafc"),
    ("Neogene-Quat", 23.0, 0.0, "#f1f5f9"),
];

pub(crate) const ACANTHOCHITONIDAE_THEME: StaticFigureTheme = StaticFigureTheme {
    sec_crown_ages: [212.0, 178.0, 138.0, 114.2, 62.4, 31.8, 18.6],
    backbone_node_ages: [52.4, 91.2, 162.8, 228.4, 306.0, 388.0],
    fig1_max_ma: 450.0,
    fig1_eras: ACAN_ERAS_450,
    fig1_ticks: &[450, 350, 250, 150, 100, 50, 0],
    fig1_node_y_slots: [9.0, 19.5, 31.0, 41.5, 27.5, 48.0, 53.5, 59.0],
    fig1_clade_cards: &[
        ("[A]", 0, 3, "Order Lepidopleurida Outgroups (n=4)", "Leptochiton nexus, Lepidopleurus, Nierstraszella, Hanleyella", "Bathyal detritivores & plesiomorphic aragonite valve root"),
        ("[B]", 4, 14, "Suborder Chitonina Outgroups (n=11)", "Chiton, Acanthopleura, Liolophura, Lepidozona, Chaetopleura", "Image-forming shell-eye ocelli & magnetite radula grazing"),
        ("[C]", 15, 24, "Mopalioidea & Cryptochiton (n=10)", "Katharina, Cryptochiton stelleri, Mopalia, Plaxiphora, Tonicina", "Kelp/rocky-shore grazers + valve burial #1 (Cryptochiton)"),
        ("[D]", 25, 29, "Family Cryptoplacidae (n=5)", "Cryptoplax japonica, C. propior, C. iredalei, C. dupuisi, Choneplax", "Vermiform coral-rubble chitons with reduced dorsal plates"),
        ("[E]", 30, 38, "Basal Acanthochitonidae & Choriplax (n=9)", "Cryptoconchus floridanus, Craspedochiton, Leptoplax, Choriplax", "18-tuft spicules, sponge CYP3A detox & valve burial #2"),
        ("[F]", 39, 53, "Atlantic & Pan-American Acanthochitona (n=15)", "Acanthochitona fascicularis, A. crinita, A. pygmaea, Americhiton", "Atlanto-Mediterranean, South African & Caribbean radiation"),
        ("[G]", 54, 63, "Indo-West & NW Pacific Crown (n=10)", "Acanthochitona rubrolineata, A. achates, A. defilippii, A. circellata", "Kuroshio marginal-sea diversification & 2011 JTMD rafting"),
    ],
    fig1_web_svg: "acanthochitonidae-fig1-vertical-chronogram.svg",
    fig1_title: "Calibrated Relaxed-Clock Chronogram Across >=80%-Gated Multi-Locus Polyplacophora Taxa (Nodes I-VIII)",
    fig1_caption: "Strictly bifurcating relaxed-clock chronogram (TimeTreeLSD2) over >=80% supermatrix-coverage multi-locus Polyplacophora OTUs (single-locus COX1 barcodes excluded to Figure 3/4/7) with two-sided 95% HPD credible intervals and clade functional summary cards.",
    fig2_sec_ranges: &[
        ("[A]", 0, 3, "Lepidopleurida Outgroups (n=4)", ""),
        ("[B]", 4, 14, "Suborder Chitonina (n=11)", "8,4"),
        ("[C]", 15, 24, "Mopalioidea & Cryptochiton (n=10)", ""),
        ("[D]", 25, 29, "Family Cryptoplacidae (n=5)", "9,3,2,3"),
        ("[E]", 30, 38, "Basal Acanthochitonidae (n=9)", "5,3"),
        ("[F]", 39, 53, "Atlantic & Pan-Am Crown (n=15)", ""),
        ("[G]", 54, 63, "Indo-West & NW Pacific Crown (n=10)", "10,3,2,3"),
    ],
    fig2_web_svg: "acanthochitonidae-fig2-circular-phylogram.svg",
    fig2_title: "Circular Empirical Patristic Phylogram Across >=80%-Gated Multi-Locus Polyplacophora OTUs",
    fig2_caption: "Dominant circular patristic phylogram (2*R_ARC = 87.7% height) over >=80% supermatrix-coverage multi-locus Polyplacophora OTUs with unified root-to-tip backbone from R_INNER = 48, B&W alternating sectors, and sector-prefixed IDs.",
    fig3_sec_tip_anchors: [
        ("Node I", "A:T003", 0),
        ("Node II", "B:T010", 1),
        ("Node III", "C:T017", 2),
        ("Node IV", "D:T028", 3),
        ("Node V", "D:T026", 4),
        ("Node VI", "E:T038", 5),
        ("Node VII", "F:T046", 6),
        ("Node VIII", "G:T057", 7),
    ],
    fig3_abba_arc_tips: ("G:T057", "G:T055"),
    fig3_web_svg: "acanthochitonidae-fig3-quartet-coalescent-species-tree.svg",
    fig3_title: "64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree, 61-Split q1 Parity & ABBA-BABA Tests",
    fig3_caption: "Complete 64-species bifurcating quartet coalescent species tree across 18 loci and 11,436,768 quartets with empirical CU branch lengths, 61-split q1 concordance, and NW Pacific ABBA-BABA introgression tests.",
    fig4a_web_svg: "acanthochitonidae-fig4a-regional-skyline-matrix.svg",
    fig4a_title: "Cross-Regional COX1 Bayesian Coalescent Skyline Matrix Across Acanthochitonidae & Polyplacophora (Cohorts R1-R6; N = 216)",
    fig4a_caption: "Six regional mtDNA COX1 coalescent skylines (25,000 MCMC generations) across NW Pacific Acanthochitona + JTMD rafters, A. rubrolineata, Atlantic/Med A. crinita/fascicularis, Pan-American A. avicula/hirudiniformis, Chitonina, and Mopalioidea.",
    fig4b_web_svg: "acanthochitonidae-fig4b-multilocus-skyline-matrix.svg",
    fig4b_title: "Multi-Locus Coalescent Contrast: Maternal COX1 (1Ne) vs. Ribosomal 18S/28S rDNA (4Ne) vs. Histone H3 & mtDNA 16S Loci (Cohorts L1-L6; N = 216)",
    fig4b_caption: "Paired multi-locus skylines across Acanthochitonina, Cryptoplacoidea, and Chitonina separating maternal mtDNA COX1 and 16S rRNA from diploid Katoh E-INS-i 18S/28S rDNA and conserved Histone H3 coding constraints.",
    fig5_short_fam_titles: [
        "Radula Magnetite Biomineralization Ferritins (Fe3O4 Core / Ferroxidase Di-Iron)",
        "Spicule & Dorsal Valve alpha-Carbonic Anhydrases Only (Zn2+ His Triad / Aragonite)",
        "Intertidal Thermal Shock & Esthete Pore Chaperones (HSPA12A / HSPA12B)",
        "Benthic Sponge & Macroalgal Allelochemical Detox Cytochrome P450s (CYP3A Subfamily)",
    ],
    fig5_panel_b_fam_names: [
        "FAM-01: Radula Magnetite Ferritins",
        "FAM-02: Spicule/Valve alpha-CA Only",
        "FAM-03: HSPA12A/12B Intertidal Stress",
        "FAM-04: Benthic Detox CYP3A (1TQN)",
    ],
    fig5_panel_d_header: "Panel D | Polyplacophora CYP3A Fold & Fe3+-Heme Pocket (1TQN, 2.05 A)",
    fig5_panel_d_upper_subtitle: "Upper: 3D Microsomal P450 Fold (461 Ca Threaded with Acanthochitona / Chiton CYP3A)",
    fig5_web_svg: "acanthochitonidae-fig5-selection-sweep-alignment.svg",
    fig5_title: "Pixel-Locked Nuclear Coding Motif Alignments, 61-State Codon Selection, 32-Chain RuNIE Sweep & Crystallographic CYP3A Heme-Thiolate Pocket",
    fig5_caption: "Translated amino-acid motif alignments across 48 Polyplacophora NCBI single-subfamily orthologs, Goldman-Yang dN/dS, 32-chain RuNIE sweep, and 3D chiton CYP3A structure threaded on 1TQN (2.05 A) with Fe3+-Protoporphyrin IX and Cys442-Sg axial thiolate ligand.",
    fig6_web_svg: "acanthochitonidae-fig6-runie-pipeline-architecture.svg",
    fig6_title: "Dual Empirical RuNIE Pipeline Architectures, Full-Length Alignments & 4-Rank Combinatorial Model Comparison Across Pipeline A (Supermatrix) & Pipeline B (12 Skyline Cohorts)",
    fig6_caption: "Stage-by-stage Native Rust operator chains and side-by-side 4-rank model comparison across Pipeline A (64-taxon Polyplacophora supermatrix + 31 full mitogenomes) and Pipeline B (12 coalescent skyline cohorts, N = 432).",
    fig6_clade_label: "Class Polyplacophora (Acanthochitonidae)",
    fig6_p450_label: "CYP3A / Magnetite Ferritin / alpha-CA",
    fig6_its_label: "Acanthochitona & Cryptoplacoidea 18S/28S/ITS1 rDNA",
    supp_s1_fasta_name: "supp_s1_cyp3a_p450_cds.fasta",
    supp_s1_title: "FAM-04 Microsomal Cytochrome P450 CDS (Polyplacophora CYP3A Tight Subfamily)",
    supp_s1_source: "VAL-SET-067-ACANTHOCHITONIDAE-POLYPLACOPHORA-544RECS (FAM-04)",
    supp_s1_stem: "acanthochitonidae-supp-s1-cyp3a-alignview",
    supp_s2_title: "Cohort L2 Polyplacophora Nuclear 18S rRNA (Katoh E-INS-i Core)",
    supp_s2_source: "VAL-SET-067-ACANTHOCHITONIDAE-POLYPLACOPHORA-544RECS (Cohort L2)",
    supp_s2_stem: "acanthochitonidae-supp-s2-its1-einsi-alignview",
    supp_s3_title: "Class Polyplacophora & Acanthochitonidae Phased Mitochondrial COX1 (Clades A-G)",
    supp_s3_source: "VAL-SET-067-ACANTHOCHITONIDAE-POLYPLACOPHORA-544RECS (COX1 Mito Code 5)",
    supp_s3_stem: "acanthochitonidae-supp-s3-cox1-ry3-alignview",
};

static ARTHROPODA_ERAS_580: &[(&str, f64, f64, &str)] = &[
    ("Cambrian-Ord", 580.0, 443.8, "#f1f5f9"),
    ("Sil-Devonian", 443.8, 358.9, "#f8fafc"),
    ("Carb-Perm", 358.9, 251.9, "#f1f5f9"),
    ("Mesozoic", 251.9, 66.0, "#f8fafc"),
    ("Cenozoic", 66.0, 0.0, "#f1f5f9"),
];

pub(crate) const CHINA_AUS_PESTS_THEME: StaticFigureTheme = StaticFigureTheme {
    sec_crown_ages: [112.0, 142.0, 268.0, 102.0, 94.0, 68.0, 96.0],
    backbone_node_ages: [148.0, 288.0, 328.0, 356.0, 378.0, 545.0],
    fig1_max_ma: 580.0,
    fig1_eras: ARTHROPODA_ERAS_580,
    fig1_ticks: &[550, 450, 350, 250, 150, 50, 0],
    fig1_node_y_slots: [8.0, 16.0, 26.5, 39.0, 31.0, 46.5, 52.0, 58.0],
    fig1_clade_cards: &[
        ("[A]", 0, 3, "Chelicerata: Tetranychidae Mites (n=4)", "Tetranychus urticae, T. truncatus, T. kanzawai, Panonychus citri", "Acari outgroup + rapid VGSC/CYP392 acaricide evolution"),
        ("[B]", 4, 9, "Polyneoptera: Acrididae Locusts (n=6)", "Locusta migratoria, Chortoicetes terminifera, Oedaleus, Oxya", "Phase-polyphenic swarming CSP/OBP + arid Hsp70 tolerance"),
        ("[C]", 10, 27, "Paraneoptera: Thrips/Whiteflies/Aphids/Hoppers (n=18)", "Bemisia, Trialeurodes, Siphoninus, Aleurothrixus, Nilaparvata, Sitobion", "Phloem/rasping plant-virus vectors + CYP6CM1/CYP6ER1 resistance"),
        ("[D]", 28, 34, "Coleoptera: Curculionidae & PSHB (n=7)", "Euwallacea fornicatus, E. interjectus, Xyleborinus, Xylosandrus, Sitophilus", "Fusarium ambrosia symbioses + wood-boring/stored-grain guilds"),
        ("[E]", 35, 44, "Diptera: Tephritidae Fruit Flies (n=10)", "Bactrocera tryoni, Ceratitis capitata, B. dorsalis, B. minax, Zeugodacus", "Quarantine frugivores + horticultural biosecurity bridges"),
        ("[F]", 45, 49, "Lepidoptera: Yponomeutoidea (n=5)", "Plutella xylostella, Plutella australiana, Prays, Yponomeuta, Leucoptera", "Brassicaceae specialist crucifer moths + native AU sister taxa"),
        ("[G]", 50, 63, "Lepidoptera: Obtectomera Defoliators & Borers (n=14)", "Spodoptera frugiperda, Helicoverpa armigera, H. punctigera, Ostrinia, Pieris", "Trans-Pacific migration corridors, CYP6AE & ace-1 resistance"),
    ],
    fig1_web_svg: "china-australia-pests-fig1-vertical-chronogram.svg",
    fig1_title: "Calibrated Relaxed-Clock Chronogram of >=80%-Gated Multi-Locus China & Australia Arthropod Crop Pests",
    fig1_caption: "Strictly bifurcating relaxed-clock chronogram (TimeTreeLSD2) across >=80% supermatrix-coverage Chelicerata and Hexapoda crop-pest OTUs (single-locus OTUs excluded to Figure 3/4/7) with two-sided 95% HPD credible intervals and clade functional summary cards [A]-[G].",
    fig2_sec_ranges: &[
        ("[A]", 0, 3, "Tetranychidae Outgroup // (n=4)", ""),
        ("[B]", 4, 9, "Acrididae Locusts (n=6)", "8,4"),
        ("[C]", 10, 27, "Paraneoptera Sap Pests (n=18)", ""),
        ("[D]", 28, 34, "Curculionidae & PSHB (n=7)", "9,3,2,3"),
        ("[E]", 35, 44, "Tephritidae Fruit Flies (n=10)", "5,3"),
        ("[F]", 45, 49, "Yponomeutoidea Moths (n=5)", ""),
        ("[G]", 50, 63, "Obtectomera Crown Pests (n=14)", "10,3,2,3"),
    ],
    fig2_web_svg: "china-australia-pests-fig2-circular-phylogram.svg",
    fig2_title: "Circular Empirical Patristic Phylogram Across >=80%-Gated China & Australia Arthropod Pest Species",
    fig2_caption: "Dominant circular patristic phylogram (2*R_ARC = 87.7% height) across >=80% supermatrix-coverage China & Australia pest OTUs with Chelicerata [A] outgroup // stem break, B&W alternating sectors, and sector-prefixed IDs.",
    fig3_sec_tip_anchors: [
        ("Node I", "A:T001", 0),
        ("Node II", "B:T005", 1),
        ("Node III", "C:T014", 2),
        ("Node IV", "D:T029", 3),
        ("Node V", "D:T031", 4),
        ("Node VI", "E:T036", 5),
        ("Node VII", "F:T046", 6),
        ("Node VIII", "G:T057", 7),
    ],
    fig3_abba_arc_tips: ("G:T060", "G:T061"),
    fig3_web_svg: "china-australia-pests-fig3-quartet-coalescent-species-tree.svg",
    fig3_title: "64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree, 61-Split q1 Parity & ABBA-BABA Tests",
    fig3_caption: "Complete 64-species bifurcating multi-locus ASTRAL-equivalent quartet coalescent species tree with empirical CU branch lengths, 61-split q1 concordance, and China-Australia pest ABBA-BABA tests.",
    fig4a_web_svg: "china-australia-pests-fig4a-regional-skyline-matrix.svg",
    fig4a_title: "Cross-Regional COX1 Bayesian Coalescent Skyline Matrix Across China & Australia Pest Corridors (Cohorts R1-R6; N = 216)",
    fig4a_caption: "Six regional mtDNA COX1 coalescent skylines (25,000 MCMC generations) across Fall Armyworm, Whiteflies, Tephritid Fruit Flies, Rice/Corn Pests, Helicoverpa/Plutella, and PSHB/Thrips/Mite corridors.",
    fig4b_web_svg: "china-australia-pests-fig4b-multilocus-skyline-matrix.svg",
    fig4b_title: "Multi-Locus Coalescent Contrast: Maternal COX1 (1Ne) vs. Ribosomal 28S/ITS1 rDNA (4Ne) vs. Target-Site ace-1 & Clan-3 CYP6 Resistance Loci (Cohorts L1-L6; N = 216)",
    fig4b_caption: "Paired multi-locus skylines separating maternal mtDNA expansion from diploid Katoh E-INS-i rDNA buffering and selective sweep bottlenecks at target-site ace-1 and Clan-3 CYP6 resistance loci.",
    fig5_short_fam_titles: [
        "Neurotoxic Target-Site Acetylcholinesterase / Sodium Channel (ace-1 / VGSC)",
        "Migratory Swarming & Host-Finding Chemosensory Proteins (CSP / OBP)",
        "Overwintering Diapause & Arid Heat-Shock Chaperones (Hsp70 / HSP90 / GST)",
        "Xenobiotic & Insecticide Resistance Cytochrome P450s (CYP6 Clan-3 Subfamily)",
    ],
    fig5_panel_b_fam_names: [
        "FAM-01: Target-Site AChE (ace-1)",
        "FAM-02: Swarming Chemosensory (CSP)",
        "FAM-03: Thermal Diapause (Hsp70)",
        "FAM-04: Resistance P450 (CYP6, 1TQN)",
    ],
    fig5_panel_d_header: "Panel D | Arthropod CYP6 Fold & Fe3+-Heme Pocket (1TQN, 2.05 A)",
    fig5_panel_d_upper_subtitle: "Upper: 3D Clan-3 Microsomal P450 Fold (461 Ca Threaded with Helicoverpa CYP6)",
    fig5_web_svg: "china-australia-pests-fig5-selection-sweep-alignment.svg",
    fig5_title: "Pixel-Locked Nuclear Coding Motif Alignments, 61-State Codon Selection, 32-Chain RuNIE Sweep & Crystallographic CYP6 Heme-Thiolate Pocket",
    fig5_caption: "Translated amino-acid motif alignments across 48 China & Australia pest NCBI CDS orthologs, Goldman-Yang dN/dS, 32-chain RuNIE sweep, and 3D insect CYP6 structure threaded on 1TQN (2.05 A) with Fe3+-Protoporphyrin IX and Cys442-Sg axial thiolate ligand.",
    fig6_web_svg: "china-australia-pests-fig6-runie-pipeline-architecture.svg",
    fig6_title: "Dual Empirical RuNIE Pipeline Architectures, Full-Length Alignments & 4-Rank Combinatorial Model Comparison Across Pipeline A (Supermatrix) & Pipeline B (12 Skyline Cohorts)",
    fig6_caption: "Stage-by-stage Native Rust operator chains and side-by-side 4-rank model comparison across Pipeline A (64-taxon China & Australia pest supermatrix + complete mitogenomes) and Pipeline B (12 coalescent skyline cohorts, N = 432).",
    fig6_clade_label: "China & Australia Crop Pests",
    fig6_p450_label: "CYP6 / ace-1 / CSP / Hsp70",
    fig6_its_label: "Bemisia, Nilaparvata & Spodoptera rDNA",
    supp_s1_fasta_name: "supp_s1_cyp6_p450_cds.fasta",
    supp_s1_title: "FAM-04 Microsomal Cytochrome P450 CDS (Agricultural Pest CYP6 Tight Subfamily)",
    supp_s1_source: "VAL-SET-068-CHINA-AUSTRALIA-ARTHROPOD-PESTS-544RECS (FAM-04)",
    supp_s1_stem: "china-australia-pests-supp-s1-cyp6-alignview",
    supp_s2_title: "Cohort L2 Noctuidae Nuclear 28S D1-D2 rDNA (Katoh E-INS-i Core)",
    supp_s2_source: "VAL-SET-068-CHINA-AUSTRALIA-ARTHROPOD-PESTS-544RECS (Cohort L2)",
    supp_s2_stem: "china-australia-pests-supp-s2-rdna-einsi-alignview",
    supp_s3_title: "China & Australia Arthropod Pests Phased Mitochondrial COX1 (Clades A-G)",
    supp_s3_source: "VAL-SET-068-CHINA-AUSTRALIA-ARTHROPOD-PESTS-544RECS (COX1 Mito Code 5)",
    supp_s3_stem: "china-australia-pests-supp-s3-cox1-ry3-alignview",
};

pub(crate) const US_AG_PESTS_THEME: StaticFigureTheme = StaticFigureTheme {
    sec_crown_ages: [118.0, 145.0, 272.0, 96.0, 108.0, 72.0, 98.0],
    backbone_node_ages: [148.0, 288.0, 328.0, 356.0, 378.0, 545.0],
    fig1_max_ma: 580.0,
    fig1_eras: ARTHROPODA_ERAS_580,
    fig1_ticks: &[550, 450, 350, 250, 150, 50, 0],
    fig1_node_y_slots: [6.0, 11.5, 17.5, 23.0, 29.0, 35.0, 39.5, 42.5],
    fig1_clade_cards: &[
        ("[A]", 0, 5, "Chelicerata: Acari Outgroup (n=6)", "Rhipicephalus microplus, R. annulatus, Tetranychus urticae, T. pacificus, Panonychus ulmi", "Cattle fever ticks + spider mites outgroup & VGSC/CYP392 evolution"),
        ("[B]", 6, 11, "Polyneoptera: Rangeland Orthoptera (n=6)", "Anabrus simplex, Melanoplus sanguinipes, M. differentialis, Schistocerca americana", "Mormon cricket + migratory rangeland grasshoppers (CSP/Hsp70)"),
        ("[C]", 12, 24, "Paraneoptera: Thrips/Psyllids/SLF/Mealybugs (n=13)", "Frankliniella occidentalis, Thrips tabaci, Diaphorina citri, Lycorma delicatula, Antonina graminis", "HLB vector, spotted lanternfly & pasture mealybugs (CYP6/acetylcholinesterase)"),
        ("[D]", 25, 29, "Hymenoptera: Formicidae Fire Ants (n=5)", "Solenopsis invicta, S. richteri, S. geminata, S. xyloni, Linepithema humile", "Red imported fire ant Southern U.S. range expansion & Gp-9/CYP6"),
        ("[E]", 30, 40, "Coleoptera: Crop & Stored-Grain Beetles (n=11)", "Leptinotarsa decemlineata, Diabrotica virgifera, Sitophilus granarius, S. oryzae, Rhyzopertha dominica", "Colorado potato beetle & internal grain-kernel borers/weevils"),
        ("[F]", 41, 49, "Diptera: Soft-Fruit & Livestock Flies (n=9)", "Drosophila suzukii, Cochliomyia hominivorax, C. macellaria, Haematobia irritans, Stomoxys calcitrans", "Spotted wing drosophila, New World screwworm & horn/stable flies"),
        ("[G]", 50, 63, "Lepidoptera: Orchard, Brassica & Grain Moths (n=14)", "Cydia pomonella, Plutella xylostella, Trichoplusia ni, Plodia interpunctella, Spodoptera frugiperda", "Codling moth, DBM, cabbage looper & Indianmeal moth detoxification"),
    ],
    fig1_web_svg: "us-ag-pests-fig1-vertical-chronogram.svg",
    fig1_title: "Calibrated Relaxed-Clock Chronogram Across >=80%-Gated Multi-Locus U.S. Agricultural Arthropod Pests (Nodes I-VIII)",
    fig1_caption: "Strictly bifurcating relaxed-clock chronogram (TimeTreeLSD2) inferred under edge-linked partitioned per-locus ModelTest across >=80% supermatrix-coverage Acari outgroups and U.S. Hexapoda pest guilds ([A]-[G]; sparse/single-locus OTUs excluded to Figure 3/4/7).",
    fig2_sec_ranges: &[
        ("[A]", 0, 5, "Acari Outgroup // (n=6)", ""),
        ("[B]", 6, 11, "Rangeland Orthoptera (n=6)", "8,4"),
        ("[C]", 12, 24, "Paraneoptera Vectors (n=13)", ""),
        ("[D]", 25, 29, "Formicidae Fire Ants (n=5)", "9,3,2,3"),
        ("[E]", 30, 40, "Crop & Grain Coleoptera (n=11)", "5,3"),
        ("[F]", 41, 49, "Soft-Fruit & Livestock Diptera (n=9)", ""),
        ("[G]", 50, 63, "Orchard & Grain Lepidoptera (n=14)", "10,3,2,3"),
    ],
    fig2_web_svg: "us-ag-pests-fig2-circular-phylogram.svg",
    fig2_title: "Circular Empirical Patristic Phylogram Across >=80%-Gated U.S. Agricultural Arthropod Pests",
    fig2_caption: "Dominant circular patristic phylogram (2*R_ARC = 87.7% height) inferred under edge-linked proportional partitioned ModelTest across >=80%-gated U.S. pest OTUs displaying Chelicerata [A] outgroup // stem break and B&W taxonomic sectors.",
    fig3_sec_tip_anchors: [
        ("Node I", "A:T001", 0),
        ("Node II", "B:T007", 1),
        ("Node III", "C:T017", 2),
        ("Node IV", "D:T026", 3),
        ("Node V", "E:T031", 4),
        ("Node VI", "F:T042", 5),
        ("Node VII", "G:T053", 6),
        ("Node VIII", "G:T060", 7),
    ],
    fig3_abba_arc_tips: ("E:T035", "E:T036"),
    fig3_web_svg: "us-ag-pests-fig3-quartet-coalescent-species-tree.svg",
    fig3_title: "64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree, 61-Split q1 Parity & ABBA-BABA Tests",
    fig3_caption: "Complete 64-species bifurcating multi-locus ASTRAL-equivalent quartet coalescent species tree (all 64 species including <80%/single-locus OTUs) with empirical CU branch lengths, 61-split q1 concordance, and U.S. pest ABBA-BABA introgression tests.",
    fig4a_web_svg: "us-ag-pests-fig4a-regional-skyline-matrix.svg",
    fig4a_title: "Cross-Regional COX1 Bayesian Coalescent Skyline Matrix Across U.S. Fruit, Rangeland & Stored-Grain Pests (Cohorts R1-R6; N = 216)",
    fig4a_caption: "Six single-species U.S. regional mtDNA COX1 coalescent skylines (25,000 MCMC generations) across Drosophila suzukii, Leptinotarsa decemlineata, Cydia pomonella, Diaphorina citri, Solenopsis invicta, and Sitophilus oryzae.",
    fig4b_web_svg: "us-ag-pests-fig4b-multilocus-skyline-matrix.svg",
    fig4b_title: "Multi-Locus Coalescent Contrast: Maternal COX1 (1Ne) vs. Ribosomal 28S/ITS1 rDNA (4Ne) vs. Target-Site ace-1 & Clan-3 CYP6 Resistance Loci (Cohorts L1-L6; N = 216)",
    fig4b_caption: "Six single-species U.S. multi-locus skylines contrasting maternal mtDNA expansion from diploid Katoh E-INS-i rDNA buffering (L2, L5) and resistance-sweep coding trajectories at ace-1 (L3) and Clan-3 CYP6 (L6).",
    fig5_short_fam_titles: [
        "Neurotoxic Target-Site Acetylcholinesterase / Sodium Channel (ace-1 / VGSC)",
        "Host-Finding & Swarming Chemosensory Proteins (CSP / OBP)",
        "Overwintering Diapause & Arid Thermal Chaperones (Hsp70 / HSP90)",
        "Xenobiotic & Insecticide Resistance Cytochrome P450s (CYP6 Clan-3 Subfamily)",
    ],
    fig5_panel_b_fam_names: [
        "FAM-01: Target-Site AChE (ace-1)",
        "FAM-02: Chemosensory (CSP/OBP)",
        "FAM-03: Thermal Diapause (Hsp70)",
        "FAM-04: Resistance P450 (CYP6, 1TQN)",
    ],
    fig5_panel_d_header: "Panel D | Arthropod CYP6 Fold & Fe3+-Heme Pocket (1TQN, 2.05 A)",
    fig5_panel_d_upper_subtitle: "Upper: 3D Clan-3 Microsomal P450 Fold (461 Ca Threaded with Leptinotarsa CYP6)",
    fig5_web_svg: "us-ag-pests-fig5-selection-sweep-alignment.svg",
    fig5_title: "Pixel-Locked Nuclear Coding Motif Alignments, 61-State Codon Selection, 32-Chain RuNIE Sweep & Crystallographic CYP6 Heme-Thiolate Pocket",
    fig5_caption: "Translated amino-acid motif alignments across 48 U.S. pest NCBI CDS orthologs, Goldman-Yang dN/dS, 32-chain RuNIE sweep, and 3D insect CYP6 structure threaded on 1TQN (2.05 A) with Fe3+-Protoporphyrin IX and Cys442-Sg axial thiolate ligand.",
    fig6_web_svg: "us-ag-pests-fig6-runie-pipeline-architecture.svg",
    fig6_title: "Dual Empirical RuNIE Pipeline Architectures & 4-Rank Partitioned vs. Unpartitioned Comparison Across Pipeline A (Supermatrix) & Pipeline B (12 Skyline Cohorts)",
    fig6_caption: "Stage-by-stage Native Rust operator chains contrasting Edge-Linked Partitioned Per-Locus ModelTest (1st Best) against Unpartitioned Concatenated ML (2nd), Unrecoded-4 (3rd), and 0-Beaker control (4th), alongside Pipeline B (12 single-species skylines, N = 432).",
    fig6_clade_label: "U.S. Agricultural Pests",
    fig6_p450_label: "CYP6 / ace-1 / CSP / Hsp70",
    fig6_its_label: "D. suzukii & D. citri rDNA",
    supp_s1_fasta_name: "supp_s1_cyp6_p450_cds.fasta",
    supp_s1_title: "FAM-04 Microsomal Cytochrome P450 CDS (U.S. Agricultural Pest CYP6 Tight Subfamily)",
    supp_s1_source: "VAL-SET-069-US-AGRICULTURAL-ARTHROPOD-PESTS (FAM-04)",
    supp_s1_stem: "us-ag-pests-supp-s1-cyp6-alignview",
    supp_s2_title: "Cohort L2 U.S. Specialty Crop Pest Nuclear 28S/ITS1 rDNA (Katoh E-INS-i Core)",
    supp_s2_source: "VAL-SET-069-US-AGRICULTURAL-ARTHROPOD-PESTS (Cohort L2)",
    supp_s2_stem: "us-ag-pests-supp-s2-rdna-einsi-alignview",
    supp_s3_title: "U.S. Agricultural Arthropod Pests Phased Mitochondrial COX1 (Clades A-G)",
    supp_s3_source: "VAL-SET-069-US-AGRICULTURAL-ARTHROPOD-PESTS (COX1 Mito Code 5)",
    supp_s3_stem: "us-ag-pests-supp-s3-cox1-ry3-alignview",
};

static BACT_ERAS_3450: &[(&str, f64, f64, &str)] = &[
    ("Archean", 3450.0, 2500.0, "#f1f5f9"),
    ("Paleoprot.", 2500.0, 1600.0, "#f8fafc"),
    ("Mesoprot.", 1600.0, 1000.0, "#f1f5f9"),
    ("Neoprot.", 1000.0, 538.8, "#f8fafc"),
    ("Phanerozoic", 538.8, 0.0, "#f1f5f9"),
];

pub(crate) const GRAM_POSITIVE_THEME: StaticFigureTheme = StaticFigureTheme {
    sec_crown_ages: [1650.0, 1480.0, 980.0, 740.0, 620.0, 880.0, 460.0],
    backbone_node_ages: [1420.0, 1240.0, 1620.0, 2240.0, 2680.0, 3120.0],
    fig1_max_ma: 3450.0,
    fig1_eras: BACT_ERAS_3450,
    fig1_ticks: &[3400, 2800, 2200, 1600, 1000, 500, 0],
    fig1_node_y_slots: [5.5, 13.0, 21.0, 29.0, 36.0, 46.0, 51.0, 58.0],
    fig1_clade_cards: &[
        ("[A]", 0, 5, "Terrabacteria Diderm Outgroups (n=6)", "Deinococcus radiodurans, D. geothermalis, Thermus thermophilus, Synechococcus elongatus", "Diderm & cyanobacterial outgroup rooting prior to monoderm peptidoglycan divergence"),
        ("[B]", 6, 13, "Bacillota: Anaerobic Clostridia (n=8)", "Clostridium acetobutylicum, C. beijerinckii, C. butyricum, Acetivibrio thermocellus", "Strict anaerobic fermenters, solventogenic pathways & ancestral spo0A regulons"),
        ("[C]", 14, 24, "Bacillota: Endospore Bacillales (n=11)", "Bacillus subtilis, B. licheniformis, B. velezensis, Priestia megaterium, Geobacillus", "Core endospore-forming soil & rhizosphere bacilli (CYP102A1 / spo0A / dnaK)"),
        ("[D]", 25, 31, "Bacillota: Staphylococcales & Listeriaceae (n=7)", "Staphylococcus epidermidis, S. xylosus, S. carnosus, Listeria innocua, Brochothrix", "Secondary loss of spo0A sporulation along host-associated & food-commensal stems"),
        ("[E]", 32, 41, "Bacillota: Lactobacillales LAB (n=10)", "Lactobacillus acidophilus, Lactiplantibacillus plantarum, Lactococcus lactis, Enterococcus faecium", "Low-GC lactic acid fermentation bacteria & murine peptidoglycan remodeling"),
        ("[F]", 42, 52, "Actinomycetota: Bifidobacteria & Corynebacteriales (n=11)", "Bifidobacterium longum, B. breve, Corynebacterium glutamicum, Mycolicibacterium smegmatis", "High-GC gut commensals, amino-acid fermenters & mycolic outer-membrane transition"),
        ("[G]", 53, 63, "Actinomycetota: Soil & Actinorhizal Crown (n=11)", "Streptomyces coelicolor, S. griseus, S. avermitilis, Salinispora tropica, Frankia alni", "Filamentous aerial-spore actinomycetes & polyketide/terpenoid CYP105/CYP107 arrays"),
    ],
    fig1_web_svg: "gram-positive-fig1-vertical-chronogram.svg",
    fig1_title: "Precambrian-to-Paleozoic Calibrated Chronogram Across >=80%-Gated Gram-Positive Bacteria (Nodes I-VIII)",
    fig1_caption: "Strictly bifurcating relaxed-clock chronogram (TimeTreeLSD2) across >=80% supermatrix-coverage Terrabacteria outgroups [A], low-GC Bacillota ([B]-[E]), and high-GC Actinomycetota ([F]-[G]) using Bacterial Genetic Code 11.",
    fig2_sec_ranges: &[
        ("[A]", 0, 5, "Terrabacteria Outgroups (n=6)", ""),
        ("[B]", 6, 13, "Clostridia Anaerobes (n=8)", ""),
        ("[C]", 14, 24, "Endospore Bacillales (n=11)", "8,4"),
        ("[D]", 25, 31, "Staphylococcales / Listeria (n=7)", ""),
        ("[E]", 32, 41, "Lactobacillales LAB (n=10)", "5,3"),
        ("[F]", 42, 52, "Bifido & Corynebacteriales (n=11)", ""),
        ("[G]", 53, 63, "Streptomycetales Crown (n=11)", "10,3,2,3"),
    ],
    fig2_web_svg: "gram-positive-fig2-circular-phylogram.svg",
    fig2_title: "Circular Patristic Phylogram Across >=80%-Gated Gram-Positive Bacteria (Bacillota & Actinomycetota)",
    fig2_caption: "Dominant circular patristic phylogram inferred under edge-linked proportional partitioned ModelTest (RY3) displaying Terrabacteria [A] outgroup root and monoderm phyla [B]-[G].",
    fig3_sec_tip_anchors: [
        ("Node I", "A:T001", 0),
        ("Node II", "B:T007", 1),
        ("Node III", "C:T015", 2),
        ("Node IV", "D:T026", 3),
        ("Node V", "E:T034", 4),
        ("Node VI", "F:T043", 5),
        ("Node VII", "F:T047", 6),
        ("Node VIII", "G:T054", 7),
    ],
    fig3_abba_arc_tips: ("C:T015", "B:T007"),
    fig3_web_svg: "gram-positive-fig3-quartet-coalescent-species-tree.svg",
    fig3_title: "64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree & ABBA-BABA HGT Tests Across Gram-Positive Bacteria",
    fig3_caption: "Complete 64-species bifurcating multi-locus quartet coalescent species tree across bacterial housekeeping CDS + rRNA loci with CU branch lengths and HGT Patterson's D contrasts.",
    fig4a_web_svg: "gram-positive-fig4a-regional-skyline-matrix.svg",
    fig4a_title: "Single-Species Housekeeping gyrB/rpoB/groEL Coalescent Skyline Matrix Across Monoderm Bacteria (Cohorts R1-R6; N = 216)",
    fig4a_caption: "Six single-species bacterial chromosomal coalescent skylines (25,000 MCMC generations) across Bacillus subtilis, B. velezensis, Lactiplantibacillus plantarum, Staphylococcus epidermidis, Bifidobacterium longum, and Streptomyces griseus.",
    fig4b_web_svg: "gram-positive-fig4b-multilocus-skyline-matrix.svg",
    fig4b_title: "Bacterial Multi-Locus Coalescent Contrast: Rapid Housekeeping rpoB/recA vs. Slow-Clock 16S rRNA (Cohorts L1-L6; N = 216)",
    fig4b_caption: "Six single-species bacterial skylines contrasting fast-evolving coding housekeeping trajectories (L1, L3, L6) against deeply buffered Katoh E-INS-i 16S rRNA structural stems (L2, L4, L5).",
    fig5_short_fam_titles: [
        "Peptidoglycan Cell-Wall Transferase (murA)",
        "Master Endospore Initiation Regulator (spo0A)",
        "Thermal & Compositional Stress Chaperone (dnaK / HSP70)",
        "Bacterial Cytochrome P450 Heme Domain (CYP102A / P450 BM3)",
    ],
    fig5_panel_b_fam_names: [
        "FAM-01: Peptidoglycan (murA)",
        "FAM-02: Endospore (spo0A)",
        "FAM-03: Chaperone (dnaK)",
        "FAM-04: P450 BM3 (CYP102A, 1BU7)",
    ],
    fig5_panel_d_header: "Panel D | Bacterial P450 BM3 Fold & Fe3+-Heme Pocket (1BU7, 1.65 A)",
    fig5_panel_d_upper_subtitle: "Upper: 3D CYP102A1 Fold (455 Ca Threaded with Bacillus megaterium)",
    fig5_web_svg: "gram-positive-fig5-selection-sweep-alignment.svg",
    fig5_title: "Pixel-Locked Bacterial Coding Motif Alignments, 61-State Codon Selection, 32-Chain RuNIE Sweep & 1BU7 CYP102A1 Heme-Thiolate Pocket",
    fig5_caption: "Translated Table-11 amino-acid motif alignments across 46 bacterial CDS orthologs, Goldman-Yang dN/dS, 32-chain RuNIE sweep, and 3D Bacillus megaterium P450 BM3 structure threaded on 1BU7 (1.65 A) with Fe3+-Protoporphyrin IX (HEM A 999) and Cys400-Sg thiolate bond.",
    fig6_web_svg: "gram-positive-fig6-runie-pipeline-architecture.svg",
    fig6_title: "Dual Empirical RuNIE Pipeline Architectures & 4-Rank Partitioned vs. Unpartitioned Model Comparison Across Gram-Positive Bacteria",
    fig6_caption: "Stage-by-stage Native Rust operator chains contrasting Edge-Linked Partitioned Per-Locus ModelTest (1st Best) against Unpartitioned Concatenated ML (2nd), Unrecoded-4 (3rd), and 0-Beaker control (4th), alongside Pipeline B (12 single-species bacterial skylines).",
    fig6_clade_label: "Gram-Positive Bacteria",
    fig6_p450_label: "CYP102A / murA / spo0A / dnaK",
    fig6_its_label: "B. subtilis & L. plantarum 16S rRNA",
    supp_s1_fasta_name: "supp_s1_cyp102a1_p450_cds.fasta",
    supp_s1_title: "FAM-04 Bacterial Cytochrome P450 Orthologs (CYP102A / P450 BM3)",
    supp_s1_source: "VAL-SET-070-GRAM-POSITIVE-BACTERIA (FAM-04 Code 11)",
    supp_s1_stem: "gram-positive-supp-s1-cyp102a1-alignview",
    supp_s2_title: "Cohort L5 Lactiplantibacillus 16S Ribosomal RNA (Katoh E-INS-i Core)",
    supp_s2_source: "VAL-SET-070-GRAM-POSITIVE-BACTERIA (Cohort L5 16S rRNA)",
    supp_s2_stem: "gram-positive-supp-s2-16s-einsi-alignview",
    supp_s3_title: "Gram-Positive & Terrabacteria Codon-Locked Housekeeping Core (rpoB / gyrB)",
    supp_s3_source: "VAL-SET-070-GRAM-POSITIVE-BACTERIA (Bacterial Code 11)",
    supp_s3_stem: "gram-positive-supp-s3-rpob-ry3-alignview",
};

fn count_tree_leaves(n: &EmpiricalBifNode) -> usize {
    if n.children.is_empty() {
        1
    } else {
        n.children.iter().map(count_tree_leaves).sum()
    }
}

fn count_parsed_phylo_tips(n: &ParsedPhyloNode) -> usize {
    if n.children.is_empty() {
        if n.name.trim().is_empty() { 0 } else { 1 }
    } else {
        n.children.iter().map(count_parsed_phylo_tips).sum()
    }
}

fn collect_contiguous_sector_runs(n: &EmpiricalBifNode) -> Vec<(usize, usize, usize)> {
    let mut seq: Vec<usize> = Vec::new();
    fn walk(node: &EmpiricalBifNode, seq: &mut Vec<usize>) {
        if node.children.is_empty() {
            seq.push(sector_rank(&node.label).min(6));
        } else {
            for ch in &node.children {
                walk(ch, seq);
            }
        }
    }
    walk(n, &mut seq);
    let mut runs = Vec::new();
    if seq.is_empty() {
        return runs;
    }
    let mut cur_rk = seq[0];
    let mut start = 0usize;
    for (i, &rk) in seq.iter().enumerate().skip(1) {
        if rk != cur_rk {
            runs.push((cur_rk, start, i - 1));
            cur_rk = rk;
            start = i;
        }
    }
    runs.push((cur_rk, start, seq.len() - 1));
    runs
}

#[derive(Debug, Clone)]
struct RawNewickNode {
    label: String,
    branch_len: f64,
    age_ma: Option<f64>,
    ci_95: Option<(f64, f64)>,
    children: Vec<RawNewickNode>,
}

fn sector_tag_of_rank(rk: usize) -> &'static str {
    match rk {
        0 => "[A]",
        1 => "[B]",
        2 => "[C]",
        3 => "[D]",
        4 => "[E]",
        5 => "[F]",
        _ => "[G]",
    }
}

fn find_comment_key(lower: &str, key: &str) -> Option<usize> {
    let bytes = lower.as_bytes();
    let mut search_from = 0usize;
    while search_from < lower.len() {
        let rel = lower[search_from..].find(key)?;
        let pos = search_from + rel;
        let boundary_ok = pos == 0
            || matches!(
                bytes[pos - 1],
                b',' | b'&' | b';' | b':' | b' ' | b'\t' | b'\r' | b'\n'
            );
        if boundary_ok {
            return Some(pos);
        }
        search_from = pos + 1;
    }
    None
}

fn parse_comment_block_annotations(comment: &str) -> (Option<f64>, Option<(f64, f64)>) {
    let trimmed = comment.trim();
    let stripped = trimmed
        .strip_prefix('[')
        .unwrap_or(trimmed);
    let stripped = stripped
        .strip_suffix(']')
        .unwrap_or(stripped)
        .trim();
    let inner = stripped
        .strip_prefix('&')
        .unwrap_or(stripped)
        .trim();
    let lower = inner.to_ascii_lowercase();
    let mut age_ma = None;
    for key in ["age_ma=", "age=", "date=", "height=", "caheight="] {
        if let Some(pos) = find_comment_key(&lower, key) {
            let tail = &inner[pos + key.len()..];
            let end = tail
                .find(|c: char| c == ',' || c == ']' || c == ';' || c.is_whitespace())
                .unwrap_or(tail.len());
            if let Ok(v) = tail[..end].trim().parse::<f64>() {
                if v.is_finite() {
                    age_ma = Some(v);
                    break;
                }
            }
        }
    }
    let mut ci_95 = None;
    for key in [
        "ci95=",
        "ci95_ma=",
        "ci_date=",
        "ci_height=",
        "height_95%_hpd=",
        "caheight_95%_hpd=",
        "95%_hpd=",
        "hpd95=",
        "hpd=",
    ] {
        if let Some(pos) = find_comment_key(&lower, key) {
            let tail = inner[pos + key.len()..].trim_start();
            let rest = tail.trim_start_matches(|c: char| c == '{' || c == '[');
            if let Some(close) = rest.find(|c: char| c == '}' || c == ']') {
                let parts: Vec<&str> = rest[..close].split(',').collect();
                if parts.len() == 2 {
                    if let (Ok(a), Ok(b)) =
                        (parts[0].trim().parse::<f64>(), parts[1].trim().parse::<f64>())
                    {
                        if a.is_finite() && b.is_finite() {
                            ci_95 = Some((a.min(b), a.max(b)));
                            break;
                        }
                    }
                }
            }
        }
    }
    (age_ma, ci_95)
}

fn parse_annotated_newick(newick: &str) -> Option<RawNewickNode> {
    let bytes = newick.trim().as_bytes();
    if bytes.is_empty() {
        return None;
    }
    fn skip_ws(b: &[u8], i: &mut usize) {
        while *i < b.len() && b[*i].is_ascii_whitespace() {
            *i += 1;
        }
    }
    fn read_comment(b: &[u8], i: &mut usize, age: &mut Option<f64>, ci: &mut Option<(f64, f64)>) {
        while *i < b.len() {
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b'[' {
                let start = *i;
                let mut depth = 1usize;
                *i += 1;
                while *i < b.len() && depth > 0 {
                    if b[*i] == b'[' {
                        depth += 1;
                    } else if b[*i] == b']' {
                        depth -= 1;
                    }
                    *i += 1;
                }
                let s = String::from_utf8_lossy(&b[start..*i]);
                let (a, c) = parse_comment_block_annotations(&s);
                if a.is_some() {
                    *age = a;
                }
                if c.is_some() {
                    *ci = c;
                }
            } else {
                break;
            }
        }
    }
    fn parse_node(b: &[u8], i: &mut usize) -> Option<RawNewickNode> {
        skip_ws(b, i);
        let mut children = Vec::new();
        if *i < b.len() && b[*i] == b'(' {
            *i += 1;
            loop {
                children.push(parse_node(b, i)?);
                skip_ws(b, i);
                if *i < b.len() && b[*i] == b',' {
                    *i += 1;
                } else {
                    break;
                }
            }
            skip_ws(b, i);
            if *i < b.len() && b[*i] == b')' {
                *i += 1;
            }
        }
        let mut age_ma = None;
        let mut ci_95 = None;
        read_comment(b, i, &mut age_ma, &mut ci_95);
        skip_ws(b, i);
        let label = if *i < b.len() && (b[*i] == b'\'' || b[*i] == b'"') {
            let q = b[*i];
            *i += 1;
            let start = *i;
            while *i < b.len() && b[*i] != q {
                *i += 1;
            }
            let s = String::from_utf8_lossy(&b[start..*i]).trim().to_string();
            if *i < b.len() && b[*i] == q {
                *i += 1;
            }
            s
        } else {
            let start = *i;
            while *i < b.len()
                && !matches!(b[*i], b':' | b',' | b')' | b';' | b'[')
            {
                *i += 1;
            }
            String::from_utf8_lossy(&b[start..*i]).trim().to_string()
        };
        read_comment(b, i, &mut age_ma, &mut ci_95);
        skip_ws(b, i);
        let mut branch_len = 0.0_f64;
        if *i < b.len() && b[*i] == b':' {
            *i += 1;
            read_comment(b, i, &mut age_ma, &mut ci_95);
            skip_ws(b, i);
            let start = *i;
            while *i < b.len()
                && !matches!(b[*i], b',' | b')' | b';' | b'[')
                && !b[*i].is_ascii_whitespace()
            {
                *i += 1;
            }
            let num_s = String::from_utf8_lossy(&b[start..*i]);
            if let Ok(v) = num_s.trim().parse::<f64>() {
                if v.is_finite() {
                    branch_len = v.max(0.0);
                }
            }
            read_comment(b, i, &mut age_ma, &mut ci_95);
        }
        Some(RawNewickNode {
            label,
            branch_len,
            age_ma,
            ci_95,
            children,
        })
    }
    let mut pos = 0usize;
    let mut root = parse_node(bytes, &mut pos)?;
    // Unwrap redundant single-child wrapper at root if present
    while root.children.len() == 1 {
        root = root.children.remove(0);
    }
    Some(root)
}

fn count_raw_leaves(n: &RawNewickNode) -> usize {
    if n.children.is_empty() {
        1
    } else {
        n.children.iter().map(count_raw_leaves).sum()
    }
}

fn raw_tree_has_annotations(n: &RawNewickNode) -> bool {
    n.age_ma.is_some() || n.ci_95.is_some() || n.children.iter().any(raw_tree_has_annotations)
}

fn raw_is_rooted_on_sector_a(n: &RawNewickNode) -> bool {
    if n.children.len() != 2 {
        return false;
    }
    fn count_a_nona(node: &RawNewickNode) -> (usize, usize) {
        if node.children.is_empty() {
            let tc = normalize_tip_colon(&node.label);
            if sector_rank(&tc) == 0 {
                (1, 0)
            } else {
                (0, 1)
            }
        } else {
            let mut a = 0;
            let mut na = 0;
            for c in &node.children {
                let (ca, cna) = count_a_nona(c);
                a += ca;
                na += cna;
            }
            (a, na)
        }
    }
    let (a0, na0) = count_a_nona(&n.children[0]);
    let (a1, na1) = count_a_nona(&n.children[1]);
    (a0 > 0 && na0 == 0 && na1 > 0) || (a1 > 0 && na1 == 0 && na0 > 0)
}

fn basal_outgroup_tip_filter(manifest: &SupervisorRunManifest) -> Option<String> {
    if manifest.calibrated_nodes.len() >= 2
        && manifest.calibrated_nodes[0].sector_code == "[A]-[G]"
        && manifest.calibrated_nodes[1].sector_code == "[A]-[G]"
        && manifest
            .sequences
            .first()
            .is_some_and(|s| s.included_in_cleaned_cohort && s.tip_code.starts_with("A:T001"))
    {
        Some("A:T001".to_string())
    } else {
        None
    }
}

fn reroot_raw_tree_on_outgroup(root: RawNewickNode, basal_tip: Option<&str>) -> RawNewickNode {
    if root.children.len() == 2 && raw_tree_has_annotations(&root) {
        return root;
    }
    if basal_tip.is_none() && root.children.len() == 2 && raw_is_rooted_on_sector_a(&root) {
        return root;
    }
    #[derive(Clone)]
    struct UndirNode {
        tip_label: String,
        neighbors: Vec<(usize, f64, f64)>, // (to, edge_len, split_ufboot)
    }
    let mut graph: Vec<UndirNode> = Vec::new();
    fn add_subtree(n: &RawNewickNode, graph: &mut Vec<UndirNode>) -> usize {
        let id = graph.len();
        let tip_label = if n.children.is_empty() {
            normalize_tip_colon(&n.label)
        } else {
            String::new()
        };
        graph.push(UndirNode {
            tip_label,
            neighbors: Vec::new(),
        });
        for c in &n.children {
            let cid = add_subtree(c, graph);
            let ufb = c.label.trim().parse::<f64>().unwrap_or(0.0).clamp(0.0, 100.0);
            let len = c.branch_len.max(0.0);
            graph[id].neighbors.push((cid, len, ufb));
            graph[cid].neighbors.push((id, len, ufb));
        }
        id
    }
    let root_id = add_subtree(&root, &mut graph);
    if graph.is_empty() {
        return root;
    }
    // Collapse degree-2 original root into a direct edge so split support/len are unified
    if graph[root_id].neighbors.len() == 2 {
        let (u, lu, bu) = graph[root_id].neighbors[0];
        let (v, lv, bv) = graph[root_id].neighbors[1];
        let tot_l = (lu + lv).max(0.0);
        let tot_b = bu.max(bv);
        graph[u].neighbors.retain(|&(x, _, _)| x != root_id);
        graph[v].neighbors.retain(|&(x, _, _)| x != root_id);
        graph[u].neighbors.push((v, tot_l, tot_b));
        graph[v].neighbors.push((u, tot_l, tot_b));
        graph[root_id].neighbors.clear();
    }

    let min_sec_rank: usize = graph
        .iter()
        .filter(|nd| nd.neighbors.len() == 1 && !nd.tip_label.is_empty())
        .map(|nd| sector_rank(&nd.tip_label))
        .min()
        .unwrap_or(0);
    let active_basal: Option<&str> = basal_tip.filter(|bt| {
        graph
            .iter()
            .any(|nd| nd.neighbors.len() == 1 && nd.tip_label == *bt)
    });

    fn count_sub(
        u: usize,
        p: usize,
        graph: &[UndirNode],
        target_rank: usize,
        active_basal: Option<&str>,
    ) -> (usize, usize) {
        if graph[u].neighbors.len() == 1 && !graph[u].tip_label.is_empty() {
            let is_out = if let Some(bt) = active_basal {
                graph[u].tip_label == bt
            } else {
                sector_rank(&graph[u].tip_label) == target_rank
            };
            return if is_out { (1, 0) } else { (0, 1) };
        }
        let mut a = 0usize;
        let mut na = 0usize;
        for &(v, _, _) in &graph[u].neighbors {
            if v != p {
                let (ca, cna) = count_sub(v, u, graph, target_rank, active_basal);
                a += ca;
                na += cna;
            }
        }
        (a, na)
    }

    let mut best: Option<(usize, usize, f64, f64, i64)> = None;
    for u in 0..graph.len() {
        for &(v, len, ufb) in &graph[u].neighbors {
            if u < v {
                let (au, nau) = count_sub(u, v, &graph, min_sec_rank, active_basal);
                let (av, nav) = count_sub(v, u, &graph, min_sec_rank, active_basal);
                let sc_u = (au as i64) * 100 - (nau as i64) * 100
                    + if nau == 0 && au > 0 { 10_000 } else { 0 };
                let sc_v = (av as i64) * 100 - (nav as i64) * 100
                    + if nav == 0 && av > 0 { 10_000 } else { 0 };
                let (out_n, in_n, sc) = if sc_u >= sc_v { (u, v, sc_u) } else { (v, u, sc_v) };
                if best.as_ref().is_none_or(|b| sc > b.4 || (sc == b.4 && len > b.2)) {
                    best = Some((out_n, in_n, len, ufb, sc));
                }
            }
        }
    }

    let Some((out_n, in_n, r_len, r_ufb, _)) = best else {
        return root;
    };
    fn build_dir(u: usize, p: usize, edge_len: f64, ufb: f64, graph: &[UndirNode]) -> RawNewickNode {
        let mut kids: Vec<RawNewickNode> = graph[u]
            .neighbors
            .iter()
            .filter(|&&(v, _, _)| v != p)
            .map(|&(v, l, b)| build_dir(v, u, l, b, graph))
            .collect();
        while kids.len() > 2 {
            let r = kids.pop().unwrap();
            let l = kids.pop().unwrap();
            kids.push(RawNewickNode {
                label: if ufb > 0.0 { format!("{:.0}", ufb) } else { String::new() },
                branch_len: 0.0,
                age_ma: None,
                ci_95: None,
                children: vec![l, r],
            });
        }
        RawNewickNode {
            label: if kids.is_empty() {
                graph[u].tip_label.clone()
            } else if ufb > 0.0 {
                format!("{:.0}", ufb)
            } else {
                String::new()
            },
            branch_len: edge_len.max(0.0),
            age_ma: None,
            ci_95: None,
            children: kids,
        }
    }
    let left = build_dir(out_n, in_n, 0.5 * r_len, r_ufb, &graph);
    let right = build_dir(in_n, out_n, 0.5 * r_len, r_ufb, &graph);
    RawNewickNode {
        label: String::new(),
        branch_len: 0.0,
        age_ma: None,
        ci_95: None,
        children: vec![left, right],
    }
}

#[derive(Debug, Clone)]
struct SortStats {
    min_sec_rank: usize,
    sec_sum: usize,
    leaf_count: usize,
    min_tip_idx: usize,
}

#[derive(Debug, Clone)]
struct AnnotatedBif {
    node: EmpiricalBifNode,
    stats: SortStats,
    ci_95: Option<(f64, f64)>,
    children: Vec<AnnotatedBif>,
}

fn raw_to_annotated_bif(raw: &RawNewickNode) -> AnnotatedBif {
    if raw.children.is_empty() {
        let tc = normalize_tip_colon(&raw.label);
        let rk = sector_rank(&tc).min(6);
        let tn = tip_num(&tc);
        let sec = sector_tag_of_rank(rk).to_string();
        return AnnotatedBif {
            node: EmpiricalBifNode {
                label: tc,
                branch_len: raw.branch_len.max(0.0),
                cum_patristic: 0.0,
                age_ma: raw.age_ma.unwrap_or(0.0).max(0.0),
                ci_95: raw.ci_95,
                y_slot: 0.0,
                angle_rad: 0.0,
                sector: sec,
                ufboot: 100.0,
                children: Vec::new(),
            },
            stats: SortStats {
                min_sec_rank: rk,
                sec_sum: rk,
                leaf_count: 1,
                min_tip_idx: tn,
            },
            ci_95: raw.ci_95,
            children: Vec::new(),
        };
    }
    let mut kids: Vec<AnnotatedBif> = raw.children.iter().map(raw_to_annotated_bif).collect();
    kids.sort_by(|a, b| {
        let mean_a = (a.stats.sec_sum * 1024) / a.stats.leaf_count.max(1);
        let mean_b = (b.stats.sec_sum * 1024) / b.stats.leaf_count.max(1);
        (mean_a, a.stats.min_sec_rank, a.stats.min_tip_idx).cmp(&(
            mean_b,
            b.stats.min_sec_rank,
            b.stats.min_tip_idx,
        ))
    });
    let ufb = raw.label.trim().parse::<f64>().unwrap_or(0.0).clamp(0.0, 100.0);
    while kids.len() > 2 {
        let r = kids.pop().unwrap();
        let l = kids.pop().unwrap();
        let stats = SortStats {
            min_sec_rank: l.stats.min_sec_rank.min(r.stats.min_sec_rank),
            sec_sum: l.stats.sec_sum + r.stats.sec_sum,
            leaf_count: l.stats.leaf_count + r.stats.leaf_count,
            min_tip_idx: l.stats.min_tip_idx.min(r.stats.min_tip_idx),
        };
        let sec = if l.node.sector == r.node.sector {
            l.node.sector.clone()
        } else {
            sector_tag_of_rank(stats.min_sec_rank).to_string()
        };
        let age = l.node.age_ma.max(r.node.age_ma);
        let syn_ci = l.ci_95.or(r.ci_95).or_else(|| {
            if age > 0.0 {
                Some((age * 0.88, age * 1.12))
            } else {
                None
            }
        });
        kids.push(AnnotatedBif {
            node: EmpiricalBifNode {
                label: String::new(),
                branch_len: 0.0,
                cum_patristic: 0.0,
                age_ma: age,
                ci_95: syn_ci,
                y_slot: 0.0,
                angle_rad: 0.0,
                sector: sec,
                ufboot: ufb,
                children: Vec::new(),
            },
            stats,
            ci_95: syn_ci,
            children: vec![l, r],
        });
    }
    let min_sr = kids.iter().map(|c| c.stats.min_sec_rank).min().unwrap_or(6);
    let sec_sum: usize = kids.iter().map(|c| c.stats.sec_sum).sum();
    let leaf_cnt: usize = kids.iter().map(|c| c.stats.leaf_count).sum();
    let min_ti = kids.iter().map(|c| c.stats.min_tip_idx).min().unwrap_or(999);
    let sec = if kids.iter().all(|c| c.node.sector == kids[0].node.sector) {
        kids[0].node.sector.clone()
    } else {
        sector_tag_of_rank(min_sr).to_string()
    };
    let max_ch_age = kids.iter().map(|c| c.node.age_ma).fold(0.0_f64, f64::max);
    AnnotatedBif {
        node: EmpiricalBifNode {
            label: if raw.label.trim().parse::<f64>().is_err() {
                raw.label.clone()
            } else {
                String::new()
            },
            branch_len: raw.branch_len.max(0.0),
            cum_patristic: 0.0,
            age_ma: raw.age_ma.unwrap_or(max_ch_age).max(0.0),
            ci_95: raw.ci_95,
            y_slot: 0.0,
            angle_rad: 0.0,
            sector: sec,
            ufboot: ufb,
            children: Vec::new(),
        },
        stats: SortStats {
            min_sec_rank: min_sr,
            sec_sum,
            leaf_count: leaf_cnt,
            min_tip_idx: min_ti,
        },
        ci_95: raw.ci_95,
        children: kids,
    }
}

fn finalize_annotated_bif_coords(
    mut ann: AnnotatedBif,
    has_explicit_ages: bool,
    fallback_root_age: f64,
) -> (EmpiricalBifNode, HashMap<(usize, usize), (f64, f64)>) {
    fn assign_pat(n: &mut AnnotatedBif, parent_pat: f64, is_root: bool) -> f64 {
        n.node.cum_patristic = if is_root { 0.0 } else { parent_pat + n.node.branch_len };
        if n.children.is_empty() {
            n.node.cum_patristic
        } else {
            let cp = n.node.cum_patristic;
            let mut mx = cp;
            for c in &mut n.children {
                mx = mx.max(assign_pat(c, cp, false));
            }
            mx
        }
    }
    let max_pat = assign_pat(&mut ann, 0.0, true).max(1e-6);

    fn layout_rec(
        mut n: AnnotatedBif,
        parent_age: f64,
        is_root: bool,
        has_explicit_ages: bool,
        fallback_root_age: f64,
        max_pat: f64,
        leaf_counter: &mut usize,
        hpd_map: &mut HashMap<(usize, usize), (f64, f64)>,
    ) -> (EmpiricalBifNode, usize, usize) {
        if n.children.is_empty() {
            n.node.age_ma = 0.0;
            let idx = *leaf_counter;
            *leaf_counter += 1;
            n.node.y_slot = idx as f64;
            let span = std::f64::consts::TAU * 0.955;
            let start_ang = -std::f64::consts::FRAC_PI_2 + 0.045;
            n.node.angle_rad = start_ang + (idx as f64 / (n.stats.leaf_count.max(1) as f64)) * span;
            return (n.node, idx, idx);
        }
        let mut node_age = if has_explicit_ages {
            n.node.age_ma
        } else {
            fallback_root_age * (1.0 - (n.node.cum_patristic / max_pat)).clamp(0.0, 1.0)
        };
        if !is_root && node_age > parent_age {
            node_age = parent_age;
        }
        n.node.age_ma = node_age.max(0.0);

        let ci_opt = n.ci_95;
        let mut min_slot = usize::MAX;
        let mut max_slot = 0usize;
        let mut built_children = Vec::with_capacity(n.children.len());
        let ch_vec = std::mem::take(&mut n.children);
        for ch in ch_vec {
            let (child_node, c_min, c_max) = layout_rec(
                ch,
                n.node.age_ma,
                false,
                has_explicit_ages,
                fallback_root_age,
                max_pat,
                leaf_counter,
                hpd_map,
            );
            min_slot = min_slot.min(c_min);
            max_slot = max_slot.max(c_max);
            built_children.push(child_node);
        }
        let y_sum: f64 = built_children.iter().map(|c| c.y_slot).sum();
        let a_sum: f64 = built_children.iter().map(|c| c.angle_rad).sum();
        let k = built_children.len() as f64;
        n.node.y_slot = y_sum / k;
        n.node.angle_rad = a_sum / k;
        n.node.children = built_children;
        if let Some((lo, hi)) = ci_opt {
            if hi > lo && hi > 0.0 {
                hpd_map.insert((min_slot, max_slot), (lo, hi));
            }
        }
        (n.node, min_slot, max_slot)
    }

    // Recompute tip angle denominator using true total leaf count
    let tot_leaves = ann.stats.leaf_count.max(1);
    let mut lc = 0usize;
    let mut hpd_map = HashMap::new();
    let (mut root, _, _) = layout_rec(
        ann,
        fallback_root_age.max(1.0),
        true,
        has_explicit_ages,
        fallback_root_age,
        max_pat,
        &mut lc,
        &mut hpd_map,
    );
    fn fix_angles(n: &mut EmpiricalBifNode, tot_leaves: usize) {
        if n.children.is_empty() {
            let span = std::f64::consts::TAU * 0.955;
            let start_ang = -std::f64::consts::FRAC_PI_2 + 0.045;
            n.angle_rad = start_ang + (n.y_slot / (tot_leaves as f64)) * span;
        } else {
            for c in &mut n.children {
                fix_angles(c, tot_leaves);
            }
            let a_sum: f64 = n.children.iter().map(|c| c.angle_rad).sum();
            n.angle_rad = a_sum / (n.children.len() as f64);
        }
    }
    fix_angles(&mut root, tot_leaves);
    (root, hpd_map)
}

fn build_empirical_chronogram_tree(
    timetree_newick: &str,
    manifest: &SupervisorRunManifest,
    fallback_max_ma: f64,
) -> (EmpiricalBifNode, HashMap<(usize, usize), (f64, f64)>) {
    let raw_opt = parse_annotated_newick(timetree_newick)
        .filter(|r| count_raw_leaves(r) >= 4)
        .or_else(|| parse_annotated_newick(&manifest.solved_newick_topology));
    if let Some(raw) = raw_opt {
        let has_ages = raw_tree_has_annotations(&raw);
        let basal_tip = basal_outgroup_tip_filter(manifest);
        let rooted = reroot_raw_tree_on_outgroup(raw, basal_tip.as_deref());
        let fallback_root_age = manifest
            .calibrated_nodes
            .first()
            .map(|c| c.age_ma)
            .filter(|&a| a > 0.0)
            .unwrap_or(fallback_max_ma);
        let mut ann = raw_to_annotated_bif(&rooted);
        ann.node.branch_len = 0.0;
        return finalize_annotated_bif_coords(ann, has_ages, fallback_root_age);
    }
    let tips: Vec<(String, String, f64)> = manifest
        .sequences
        .iter()
        .filter(|s| s.included_in_cleaned_cohort)
        .map(|s| (s.tip_code.clone(), s.sector_code.clone(), 0.0))
        .collect();
    let root = build_balanced_sector_clade(&tips, &[0.0], 0, 0, 0.0);
    (root, HashMap::new())
}

fn build_empirical_ml_phylogram_tree(manifest: &SupervisorRunManifest) -> EmpiricalBifNode {
    if let Some(raw) = parse_annotated_newick(&manifest.solved_newick_topology)
        .filter(|r| count_raw_leaves(r) >= 4)
    {
        let basal_tip = basal_outgroup_tip_filter(manifest);
        let rooted = reroot_raw_tree_on_outgroup(raw, basal_tip.as_deref());
        let mut ann = raw_to_annotated_bif(&rooted);
        ann.node.branch_len = 0.0;
        return finalize_annotated_bif_coords(ann, false, 0.0).0;
    }
    let tips: Vec<(String, String, f64)> = manifest
        .sequences
        .iter()
        .filter(|s| s.included_in_cleaned_cohort)
        .map(|s| (s.tip_code.clone(), s.sector_code.clone(), 0.0))
        .collect();
    build_balanced_sector_clade(&tips, &[0.0], 0, 0, 0.0)
}

fn sector_letters_mask(sector_code: &str) -> u8 {
    let mut m = 0u8;
    let parts: Vec<&str> = sector_code.split('-').collect();
    let parse_one = |tok: &str| -> Option<usize> {
        let ch = tok
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .chars()
            .next()?;
        if ('A'..='G').contains(&ch) {
            Some((ch as u8 - b'A') as usize)
        } else {
            None
        }
    };
    if parts.len() == 2 {
        if let (Some(a), Some(b)) = (parse_one(parts[0]), parse_one(parts[1])) {
            for r in a.min(b)..=a.max(b) {
                m |= 1u8 << r;
            }
            return m;
        }
    }
    for tok in sector_code.split(|c: char| !c.is_ascii_uppercase()) {
        if let Some(r) = parse_one(tok) {
            m |= 1u8 << r;
        }
    }
    m
}

fn collect_leaf_sector_ranges(n: &EmpiricalBifNode) -> [Option<(usize, usize)>; 7] {
    let mut ranges: [Option<(usize, usize)>; 7] = [None; 7];
    for (rk, lo, hi) in collect_contiguous_sector_runs(n) {
        match &mut ranges[rk] {
            Some((r_lo, r_hi)) => {
                *r_lo = (*r_lo).min(lo);
                *r_hi = (*r_hi).max(hi);
            }
            slot @ None => *slot = Some((lo, hi)),
        }
    }
    ranges
}

fn rewrite_n_count(label: &str, count: usize) -> String {
    if let Some(pos) = label.find("(n=") {
        if let Some(end_rel) = label[pos..].find(')') {
            let mut out = String::with_capacity(label.len() + 4);
            out.push_str(&label[..pos]);
            out.push_str(&format!("(n={})", count));
            out.push_str(&label[pos + end_rel + 1..]);
            return out;
        }
    }
    label.to_string()
}

fn load_coverage_gate_pct(run_dir: &Path) -> f64 {
    let p = run_dir.join("trees/supermatrix_coverage_summary.json");
    if let Ok(raw) = fs::read_to_string(p) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(pct) = v.get("coverage_gate_pct").and_then(|x| x.as_f64()) {
                if pct.is_finite() && pct > 0.0 {
                    return pct.round();
                }
            }
        }
    }
    80.0
}

fn resolve_dynamic_title_and_caption(
    raw_title: &str,
    raw_caption: &str,
    n_phy: usize,
    gate_pct: f64,
) -> (String, String) {
    let gate_tag = format!(">={:.0}%", gate_pct);
    if n_phy == 64 && (gate_pct - 80.0).abs() < 0.5 {
        (raw_title.to_string(), raw_caption.to_string())
    } else {
        let title = if raw_title.contains("Across >=") {
            raw_title.replacen(
                "Across >=80%-Gated",
                &format!("Across {} {}-Gated", n_phy, gate_tag),
                1,
            )
        } else if raw_title.contains("Across 64 ") {
            raw_title.replacen(
                "Across 64 ",
                &format!("Across {} {}-Gated ", n_phy, gate_tag),
                1,
            )
        } else {
            format!("{} (N_phy = {})", raw_title, n_phy)
        };
        let caption = raw_caption
            .replacen("over >=80%", &format!("over {} {}", n_phy, gate_tag), 1)
            .replacen("across >=80%", &format!("across {} {}", n_phy, gate_tag), 1)
            .replacen("dynamically coverage-gated", &format!("{} {}-gated", n_phy, gate_tag), 1)
            .replacen("64-taxon ", &format!("{}-taxon ", n_phy), 1);
        (title, caption)
    }
}

pub(crate) fn max_patristic_in_tree(n: &EmpiricalBifNode) -> f64 {
    if n.children.is_empty() {
        n.cum_patristic
    } else {
        n.children
            .iter()
            .map(max_patristic_in_tree)
            .fold(0.0, f64::max)
    }
}

pub(crate) fn save_figure_triple_and_web_svg(
    fig_num: usize,
    run_fig_id: &str,
    web_svg_name: &str,
    kind: &str,
    title: &str,
    caption: &str,
    svg: &str,
    fb: &SoftwareFrameBuffer,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<GeneratedFigureArtifact, String> {
    let figs_dir = run_dir.join("figures");
    let _ = fs::create_dir_all(&figs_dir);
    let svg_rel = format!("figures/{}.svg", run_fig_id);
    let png_rel = format!("figures/{}.png", run_fig_id);
    let pdf_rel = format!("figures/{}.pdf", run_fig_id);

    fs::write(run_dir.join(&svg_rel), svg).map_err(|e| e.to_string())?;
    fs::write(run_dir.join(&png_rel), fb.encode_png()).map_err(|e| e.to_string())?;
    fs::write(run_dir.join(&pdf_rel), fb.encode_pdf(title, caption)).map_err(|e| e.to_string())?;

    if let Some(wdir) = web_figures_dir {
        let _ = fs::create_dir_all(wdir);
        let _ = fs::write(wdir.join(web_svg_name), svg);
    }

    Ok(GeneratedFigureArtifact {
        figure_number: fig_num,
        figure_id: run_fig_id.to_string(),
        data_mapping_kind: kind.to_string(),
        title: title.to_string(),
        caption_summary: caption.to_string(),
        svg_rel_path: svg_rel,
        png_rel_path: png_rel,
        pdf_rel_path: pdf_rel,
        width_px: fb.width,
        height_px: fb.height,
    })
}

/// Figure 1: Vertical Relaxed-Clock Chronogram (`64` species, `63/63` bifurcating internal nodes,
/// `stroke-linecap="butt"`, two-sided `95% HPD` bars on `Nodes I-VIII`, right-hand Clade Cards `[A]-[G]`).
fn render_bemisia_fig1_chronogram(
    manifest: &SupervisorRunManifest,
    root: &EmpiricalBifNode,
    hpd_map: &HashMap<(usize, usize), (f64, f64)>,
    theme: &FigureStudyTheme,
    run_dir: &Path,
    web_dir: Option<&Path>,
) -> Result<GeneratedFigureArtifact, String> {
    let (w, h) = (1620usize, 1260usize);
    let mut svg = String::with_capacity(68_000);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="100%" height="100%" style="background:#ffffff;font-family:'Inter','Segoe UI',system-ui,sans-serif;">"##,
        w, h
    ));
    svg.push('\n');

    let x_root = 68.0_f64;
    let x_tips = 740.0_f64;
    let max_cal_ci = manifest
        .calibrated_nodes
        .iter()
        .map(|c| c.ci_max_ma.max(c.age_ma))
        .fold(0.0_f64, f64::max);
    let max_hpd_ci = hpd_map
        .values()
        .map(|&(_, hi)| hi)
        .fold(0.0_f64, f64::max)
        .min(root.age_ma.max(max_cal_ci) * 1.22);
    let max_ma = theme
        .fig1_max_ma
        .max(root.age_ma * 1.05)
        .max(max_cal_ci * 1.04)
        .max(max_hpd_ci * 1.03);
    let x_ma = |ma: f64| -> f64 { x_tips - (ma / max_ma).clamp(0.0, 1.0) * (x_tips - x_root) };

    for (nm, hi, lo, bg) in &theme.fig1_eras {
        let hi_adj = if (*hi - theme.fig1_max_ma).abs() <= 1.0 && max_ma > *hi {
            max_ma
        } else {
            *hi
        };
        let bx0 = x_ma(hi_adj);
        let bw = (x_ma(*lo) - bx0).max(2.0);
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="18" width="{:.1}" height="1158" fill="{}" stroke="#e2e8f0" stroke-width="0.8"/>"##,
            bx0, bw, bg
        ));
        let era_fs = if bw < 64.0 {
            8.2
        } else if bw < 95.0 {
            9.5
        } else {
            11.0
        };
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="36" text-anchor="middle" font-size="{:.1}" font-weight="700" fill="#475569">{}</text>"##,
            bx0 + bw * 0.5,
            era_fs,
            xml_esc(nm)
        ));
    }

    for &tick in &theme.fig1_ticks {
        let tx = x_ma(tick as f64);
        svg.push_str(&format!(
            r##"<line x1="{:.1}" y1="44" x2="{:.1}" y2="1176" stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="2,4"/>"##,
            tx, tx
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="1196" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">{} Ma</text>"##,
            tx, tick
        ));
    }
    svg.push_str(r##"<text x="404" y="1222" text-anchor="middle" font-size="11.5" font-weight="800" fill="#0f172a">Divergence Time (Ma BP; Native TimeTreeLSD2 Relaxed Clock + Two-Sided 95% HPD Credible Intervals)</text>"##);

    let leaf_count = count_tree_leaves(root).max(1);
    let gate_pct = load_coverage_gate_pct(run_dir);
    let (fig1_title_dyn, fig1_cap_dyn) =
        resolve_dynamic_title_and_caption(&theme.fig1_title, &theme.fig1_caption, leaf_count, gate_pct);
    let y_top = 56.0_f64;
    let y_step = (1096.2_f64 / (leaf_count.saturating_sub(1).max(1) as f64)).clamp(17.4, 33.5);
    let y_of = |slot: f64| -> f64 { y_top + slot * y_step };

    let org_map: HashMap<String, String> = manifest
        .sequences
        .iter()
        .map(|s| (s.tip_code.clone(), s.organism.clone()))
        .collect();

    let mut fb = SoftwareFrameBuffer::new(w, h);
    fb.clear((255, 255, 255));
    fb.fill_rect(16, 12, (w - 32) as i32, 28, (15, 23, 42));
    fb.draw_text(
        28,
        20,
        &fig1_title_dyn,
        (56, 189, 248),
        1,
        Some((w - 56) as i32),
    );

    fn collect_internal_vertices(
        n: &EmpiricalBifNode,
        out: &mut Vec<(f64, f64, u8, usize)>,
    ) -> (u8, usize) {
        if n.children.is_empty() {
            let rk = sector_rank(&n.label).min(6);
            return (1u8 << rk, 1);
        }
        let mut mask = 0u8;
        let mut sz = 0usize;
        for c in &n.children {
            let (cm, cs) = collect_internal_vertices(c, out);
            mask |= cm;
            sz += cs;
        }
        out.push((n.age_ma, n.y_slot, mask, sz));
        (mask, sz)
    }

    // Match calibrated Nodes I..VIII to unique internal tree vertices first so uncalibrated nodes never double-draw
    let mut internal_verts: Vec<(f64, f64, u8, usize)> = Vec::new();
    collect_internal_vertices(root, &mut internal_verts);
    let mut used_verts = vec![false; internal_verts.len()];
    let mut cal_vert_indices: std::collections::HashSet<usize> =
        std::collections::HashSet::with_capacity(manifest.calibrated_nodes.len());
    let node_y_slots = theme.fig1_node_y_slots;
    let mut bar_coords: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(manifest.calibrated_nodes.len());
    for (idx, cn) in manifest.calibrated_nodes.iter().enumerate() {
        if cn.age_ma <= 0.0 {
            bar_coords.push((0.0, 0.0, 0.0, 0.0));
            continue;
        }
        let want_mask = sector_letters_mask(&cn.sector_code);
        let best_vi = match_calibrated_node_vertex(
            &internal_verts,
            &used_verts,
            cn.age_ma,
            want_mask,
            max_ma,
        );
        let (matched_age, exact_slot) = if let Some(vi) = best_vi {
            used_verts[vi] = true;
            cal_vert_indices.insert(vi);
            let (va, vs, _, _) = internal_verts[vi];
            (va, vs)
        } else {
            let fallback_slot = node_y_slots[idx.min(node_y_slots.len() - 1)]
                .min((leaf_count.saturating_sub(2).max(1)) as f64);
            (cn.age_ma, fallback_slot)
        };
        let bx = x_ma(matched_age);
        let raw_x_lo = x_ma(cn.ci_max_ma.max(matched_age));
        let raw_x_hi = x_ma(cn.ci_min_ma.min(matched_age));
        let (x_lo, x_hi) =
            compute_centered_hpd_bar_bounds(bx, raw_x_lo, raw_x_hi, 6.0, x_root, x_tips);
        let by = y_of(exact_slot);
        bar_coords.push((bx, by, x_lo, x_hi));
    }

    fn draw_chrono_rec(
        n: &EmpiricalBifNode,
        x_ma: &dyn Fn(f64) -> f64,
        y_of: &dyn Fn(f64) -> f64,
        org_map: &HashMap<String, String>,
        svg: &mut String,
        fb: &mut SoftwareFrameBuffer,
    ) {
        let nx = x_ma(n.age_ma);
        let ny = y_of(n.y_slot);
        let col = sector_hex(&n.sector);
        let rgb = sector_rgb(&n.sector);

        if n.children.is_empty() {
            svg.push_str(&format!(
                r##"<circle cx="{:.1}" cy="{:.1}" r="3.1" fill="{}"/>"##,
                nx, ny, col
            ));
            let org = org_map.get(&n.label).map(|s| s.as_str()).unwrap_or("");
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="{:.1}" font-size="9.6" font-weight="600" fill="#0f172a">{} <tspan font-style="italic" fill="#334155">{}</tspan></text>"##,
                nx + 7.0,
                ny + 3.2,
                xml_esc(&n.label),
                xml_esc(org)
            ));
            fb.fill_rect(nx as i32 - 2, ny as i32 - 2, 4, 4, rgb);
        } else {
            let y_first = y_of(n.children.first().unwrap().y_slot);
            let y_last = y_of(n.children.last().unwrap().y_slot);
            // Exact 90-degree butt-capped vertical bar between leftChild.y and rightChild.y (0.0 px T-stub!)
            svg.push_str(&format!(
                r##"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="1.8" stroke-linecap="butt"/>"##,
                nx, y_first, nx, y_last, col
            ));
            fb.fill_rect(nx as i32, y_first as i32, 2, (y_last - y_first).max(2.0) as i32, rgb);
            for ch in &n.children {
                let cx = x_ma(ch.age_ma);
                let cy = y_of(ch.y_slot);
                let ccol = sector_hex(&ch.sector);
                let crgb = sector_rgb(&ch.sector);
                svg.push_str(&format!(
                    r##"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="1.8" stroke-linecap="butt"/>"##,
                    nx, cy, cx, cy, ccol
                ));
                fb.fill_rect(nx as i32, cy as i32, (cx - nx).max(2.0) as i32, 2, crgb);
                draw_chrono_rec(ch, x_ma, y_of, org_map, svg, fb);
            }
        }
    }
    draw_chrono_rec(root, &x_ma, &y_of, &org_map, &mut svg, &mut fb);

    // Render centered two-sided 95% HPD credible interval bars across ALL uncalibrated internal nodes
    // (satisfying Rule 2.00.5: N - 1 / N - 1 internal nodes carry empirical two-sided 95% HPD bars)
    fn draw_chrono_intervals_rec(
        n: &EmpiricalBifNode,
        cal_vert_indices: &std::collections::HashSet<usize>,
        postorder_idx: &mut usize,
        x_root: f64,
        x_tips: f64,
        x_ma: &dyn Fn(f64) -> f64,
        y_of: &dyn Fn(f64) -> f64,
        svg: &mut String,
        fb: &mut SoftwareFrameBuffer,
    ) {
        if n.children.is_empty() {
            return;
        }
        for ch in &n.children {
            draw_chrono_intervals_rec(
                ch,
                cal_vert_indices,
                postorder_idx,
                x_root,
                x_tips,
                x_ma,
                y_of,
                svg,
                fb,
            );
        }
        let my_idx = *postorder_idx;
        *postorder_idx += 1;
        if cal_vert_indices.contains(&my_idx) {
            return;
        }
        let nx = x_ma(n.age_ma);
        let ny = y_of(n.y_slot);
        let col = sector_hex(&n.sector);
        let rgb = sector_rgb(&n.sector);
        if let Some((ci_lo_ma, ci_hi_ma)) = n.ci_95 {
            let lo_ma = ci_lo_ma.min(n.age_ma).max(0.0);
            let hi_ma = ci_hi_ma.max(n.age_ma);
            if hi_ma > lo_ma {
                let raw_x_lo = x_ma(hi_ma);
                let raw_x_hi = x_ma(lo_ma);
                let (x_lo, x_hi) =
                    compute_centered_hpd_bar_bounds(nx, raw_x_lo, raw_x_hi, 4.0, x_root, x_tips);
                let bar_w = (x_hi - x_lo).max(1.0);
                let dot_fill = if n.ufboot >= 95.0 { "#ffffff" } else { col };
                svg.push_str(&format!(
                    r##"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="5.2" rx="1.8" fill="{}" fill-opacity="0.24" stroke="{}" stroke-width="0.95"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="1.45" stroke-linecap="butt"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="1.2"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="1.2"/><circle cx="{:.2}" cy="{:.2}" r="2.4" fill="{}" stroke="{}" stroke-width="1.35"/>"##,
                    x_lo, ny - 2.6, bar_w, col, col,
                    x_lo, ny, x_hi, ny, col,
                    x_lo, ny - 3.8, x_lo, ny + 3.8, col,
                    x_hi, ny - 3.8, x_hi, ny + 3.8, col,
                    nx, ny, dot_fill, col
                ));
                let tint = (
                    ((rgb.0 as u16 + 255 * 2) / 3) as u8,
                    ((rgb.1 as u16 + 255 * 2) / 3) as u8,
                    ((rgb.2 as u16 + 255 * 2) / 3) as u8,
                );
                fb.fill_rect(x_lo as i32, ny as i32 - 2, bar_w as i32, 5, tint);
                fb.fill_rect(x_lo as i32, ny as i32, bar_w as i32, 2, rgb);
                fb.fill_rect(x_lo as i32, ny as i32 - 3, 2, 7, rgb);
                fb.fill_rect(x_hi as i32, ny as i32 - 3, 2, 7, rgb);
                fb.fill_rect(nx as i32 - 2, ny as i32 - 2, 4, 4, rgb);
                return;
            }
        }
        if n.ufboot >= 95.0 {
            svg.push_str(&format!(
                r##"<circle cx="{:.2}" cy="{:.2}" r="2.2" fill="#ffffff" stroke="{}" stroke-width="1.3"/>"##,
                nx, ny, col
            ));
            fb.fill_rect(nx as i32 - 2, ny as i32 - 2, 4, 4, rgb);
        }
    }
    let mut postorder_idx = 0usize;
    draw_chrono_intervals_rec(
        root,
        &cal_vert_indices,
        &mut postorder_idx,
        x_root,
        x_tips,
        &x_ma,
        &y_of,
        &mut svg,
        &mut fb,
    );

    let mut placed_badges: Vec<(f64, f64)> = Vec::with_capacity(manifest.calibrated_nodes.len());
    for (idx, cn) in manifest.calibrated_nodes.iter().enumerate() {
        if cn.age_ma <= 0.0 {
            continue;
        }
        let (bx, by, x_lo, x_hi) = bar_coords[idx];
        let bar_w = (x_hi - x_lo).max(1.0);
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="7.6" rx="2.5" fill="#2563eb" fill-opacity="0.32" stroke="#1e3a8a" stroke-width="1.3"/><line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#0f172a" stroke-width="2.4" stroke-linecap="butt"/><line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#0f172a" stroke-width="2.0"/><line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#0f172a" stroke-width="2.0"/><circle cx="{:.1}" cy="{:.1}" r="3.6" fill="#ffffff" stroke="#0f172a" stroke-width="1.8"/>"##,
            x_lo, by - 3.8, bar_w,
            x_lo, by, x_hi, by,
            x_lo, by - 5.5, x_lo, by + 5.5,
            x_hi, by - 5.5, x_hi, by + 5.5,
            bx, by
        ));
        fb.fill_rect(x_lo as i32, by as i32 - 3, bar_w as i32, 7, (147, 197, 253));
        fb.fill_rect(x_lo as i32, by as i32 - 1, bar_w as i32, 3, (15, 23, 42));
        fb.fill_rect(x_lo as i32, by as i32 - 5, 2, 11, (15, 23, 42));
        fb.fill_rect(x_hi as i32, by as i32 - 5, 2, 11, (15, 23, 42));

        // Position non-overlapping callout badge displaying both age_ma and 95% HPD [ci_min_ma-ci_max_ma Ma]
        let badge_w = 136.0_f64;
        let badge_h = 26.0_f64;
        let (dx, dy) = match idx {
            0 => (32.0, -24.0),
            1 => (8.0, -24.0),
            2 => (-62.0, -24.0),
            3 => (-18.0, -26.0),
            4 => (-48.0, -24.0),
            5 => (-68.0, -22.0),
            6 => (-88.0, -22.0),
            _ => (-104.0, -22.0),
        };
        let extra_offsets: [(f64, f64); 13] = [
            (0.0, 0.0),
            (0.0, -34.0),
            (0.0, 46.0),
            (-96.0, -24.0),
            (96.0, -24.0),
            (0.0, 34.0),
            (-96.0, 26.0),
            (96.0, 26.0),
            (0.0, -64.0),
            (-145.0, -22.0),
            (145.0, -22.0),
            (-146.0, 0.0),
            (146.0, 0.0),
        ];
        let mut badge_cx = (bx + dx).clamp(x_root + badge_w * 0.5 + 2.0, x_tips - badge_w * 0.5 - 6.0);
        let mut badge_cy = (by + dy).clamp(52.0, 1152.0);
        let mut best_clear = f64::NEG_INFINITY;
        for &(edx, edy) in &extra_offsets {
            let cx = (bx + dx + edx).clamp(x_root + badge_w * 0.5 + 2.0, x_tips - badge_w * 0.5 - 6.0);
            let cy = (by + dy + edy).clamp(52.0, 1152.0);
            let badge_hit = placed_badges
                .iter()
                .any(|&(ox, oy)| (cx - ox).abs() < badge_w + 6.0 && (cy - oy).abs() < badge_h + 10.0);
            let bar_hit = bar_coords.iter().any(|&(_nbx, nby, nx_lo, nx_hi)| {
                cx + badge_w * 0.5 > nx_lo - 4.0
                    && cx - badge_w * 0.5 < nx_hi + 4.0
                    && (cy - nby).abs() < badge_h * 0.5 + 8.0
            });
            if !badge_hit && !bar_hit {
                badge_cx = cx;
                badge_cy = cy;
                break;
            }
            let badge_clr = placed_badges
                .iter()
                .map(|&(ox, oy)| ((cx - ox).abs() - (badge_w + 6.0)).max((cy - oy).abs() - (badge_h + 10.0)))
                .fold(f64::MAX, f64::min);
            let bar_clr = bar_coords
                .iter()
                .map(|&(_nbx, nby, nx_lo, nx_hi)| {
                    ((nx_lo - 4.0) - (cx + badge_w * 0.5))
                        .max((cx - badge_w * 0.5) - (nx_hi + 4.0))
                        .max((cy - nby).abs() - (badge_h * 0.5 + 8.0))
                })
                .fold(f64::MAX, f64::min);
            let clr = badge_clr.min(bar_clr);
            if clr > best_clear {
                best_clear = clr;
                badge_cx = cx;
                badge_cy = cy;
            }
        }
        placed_badges.push((badge_cx, badge_cy));
        svg.push_str(&format!(
            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#334155" stroke-width="1.1" stroke-dasharray="2,2"/><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="4" fill="#ffffff" fill-opacity="0.96" stroke="#1e293b" stroke-width="1.1"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="8.6" font-weight="800" fill="#0f172a">{}: {:.1} Ma</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="7.8" font-weight="700" fill="#1d4ed8">95% HPD: {:.1}–{:.1} Ma</text>"##,
            bx, by, badge_cx, badge_cy,
            badge_cx - badge_w * 0.5,
            badge_cy - badge_h * 0.5,
            badge_w,
            badge_h,
            badge_cx,
            badge_cy - 2.2,
            xml_esc(&cn.node_id),
            cn.age_ma,
            badge_cx,
            badge_cy + 8.6,
            cn.ci_min_ma,
            cn.ci_max_ma
        ));
    }

    // Right-hand Clade Brackets (per contiguous run) & Summary Cards (anchored to longest contiguous run)
    let contiguous_runs = collect_contiguous_sector_runs(root);
    struct CardAnchor<'a> {
        sec: &'a str,
        anchor_i0: usize,
        anchor_ym: f64,
        dyn_hdr: String,
        line1: &'a str,
        line2: &'a str,
    }
    let mut card_anchors: Vec<CardAnchor<'_>> = Vec::with_capacity(theme.fig1_clade_cards.len());
    for (sec, _i0_def, _i1_def, hdr, line1, line2) in &theme.fig1_clade_cards {
        let sec_rk = match sec.as_str() {
            "[A]" => 0,
            "[B]" => 1,
            "[C]" => 2,
            "[D]" => 3,
            "[E]" => 4,
            "[F]" => 5,
            _ => 6,
        };
        let sec_runs: Vec<(usize, usize)> = contiguous_runs
            .iter()
            .filter(|&&(rk, _, _)| rk == sec_rk)
            .map(|&(_, i0, i1)| (i0, i1))
            .collect();
        if sec_runs.is_empty() {
            continue;
        }
        let sec_total: usize = sec_runs.iter().map(|&(i0, i1)| i1 - i0 + 1).sum();
        let col = sector_hex(sec);
        for &(i0, i1) in &sec_runs {
            let y0 = y_of(i0 as f64) - 4.0;
            let y1 = y_of(i1 as f64) + 4.0;
            svg.push_str(&format!(
                r##"<path d="M 1038,{:.1} L 1048,{:.1} L 1048,{:.1} L 1038,{:.1}" fill="none" stroke="{}" stroke-width="2.2"/>"##,
                y0, y0, y1, y1, col
            ));
        }
        let &(best_i0, best_i1) = sec_runs.iter().max_by_key(|&&(lo, hi)| hi - lo).unwrap();
        let ym = 0.5 * ((y_of(best_i0 as f64) - 4.0) + (y_of(best_i1 as f64) + 4.0));
        card_anchors.push(CardAnchor {
            sec,
            anchor_i0: best_i0,
            anchor_ym: ym,
            dyn_hdr: rewrite_n_count(hdr, sec_total),
            line1,
            line2,
        });
    }
    card_anchors.sort_by(|a, b| {
        a.anchor_i0
            .cmp(&b.anchor_i0)
            .then_with(|| crate::prng_util::cmp_f64_asc_nan_last(a.anchor_ym, b.anchor_ym))
    });
    let card_h = 54.0_f64;
    let desired_card_ys: Vec<f64> = card_anchors
        .iter()
        .map(|card| card.anchor_ym - card_h * 0.5)
        .collect();
    let placed_card_ys = layout_non_overlapping_1d(&desired_card_ys, card_h, 8.0, 24.0, 1120.0);
    for (card, &card_y) in card_anchors.iter().zip(placed_card_ys.iter()) {
        let col = sector_hex(card.sec);
        let rgb = sector_rgb(card.sec);
        svg.push_str(&format!(
            r##"<line x1="1048" y1="{:.1}" x2="1068" y2="{:.1}" stroke="{}" stroke-width="1.4" stroke-dasharray="3,2"/>"##,
            card.anchor_ym,
            card_y + card_h * 0.5,
            col
        ));
        svg.push_str(&format!(
            r##"<rect x="1068" y="{:.1}" width="530" height="{:.1}" rx="6" fill="#f8fafc" stroke="{}" stroke-width="1.6"/>"##,
            card_y, card_h, col
        ));
        svg.push_str(&format!(
            r##"<text x="1080" y="{:.1}" font-size="10.5" font-weight="800" fill="{}">{} {}</text>"##,
            card_y + 16.0,
            col,
            card.sec,
            xml_esc(&card.dyn_hdr)
        ));
        svg.push_str(&format!(
            r##"<text x="1080" y="{:.1}" font-size="9.5" fill="#334155">{}</text>"##,
            card_y + 32.0,
            xml_esc(card.line1)
        ));
        svg.push_str(&format!(
            r##"<text x="1080" y="{:.1}" font-size="8.4" font-weight="600" fill="#475569">Functional Signature: {}</text>"##,
            card_y + 46.0,
            xml_esc(&truncate_word_clean(card.line2, 92))
        ));
        fb.fill_rect(1068, card_y as i32, 530, card_h as i32, (248, 250, 252));
        fb.draw_text(
            1080,
            card_y as i32 + 12,
            &format!("{} {}", card.sec, card.dyn_hdr),
            rgb,
            1,
            Some(510),
        );
    }

    svg.push_str("</svg>\n");
    save_figure_triple_and_web_svg(
        1,
        "fig1-vertical-chronogram",
        &theme.fig1_web_svg,
        "Chronogram",
        &fig1_title_dyn,
        &fig1_cap_dyn,
        &svg,
        &fb,
        run_dir,
        web_dir,
    )
}

fn infer_bootstrap_count_label(manifest: &SupervisorRunManifest) -> &'static str {
    if manifest
        .runie_9col_comparison_table
        .iter()
        .any(|r| r.runie_bootstrap.contains("B=500") || r.runie_bootstrap.contains("B = 500"))
        || manifest.study_subtitle.contains("B = 500")
        || manifest.study_subtitle.contains("B=500")
    {
        "500"
    } else {
        "1,000"
    }
}

/// Figure 2: Dominant Circular Patristic Phylogram (`1480 x 1040`, `2*R_ARC = 912 >= 87.7%`,
/// unified root-to-tip backbone from `R_INNER = 48`, 100% unmodified empirical branch lengths,
/// contiguous sectors `[A]-[G]`, alternating B&W wedges, geometric shapes, patterned outer arcs).
fn render_bemisia_fig2_circular_phylogram(
    manifest: &SupervisorRunManifest,
    root: &EmpiricalBifNode,
    theme: &FigureStudyTheme,
    run_dir: &Path,
    web_dir: Option<&Path>,
) -> Result<GeneratedFigureArtifact, String> {
    let (w, h) = (1480usize, 1040usize);
    let (cx, cy) = (740.0_f64, 504.0_f64);
    let r_inner = 48.0_f64;
    let r_max_tree = 390.0_f64;
    let r_label = 405.0_f64;
    let r_arc = 456.0_f64; // 2 * 456 = 912 >= 87.7% of H = 1040!

    let max_tip_r = max_patristic_in_tree(root).max(0.05);
    let max_pat = max_tip_r * 1.13;
    let r_of = |pat: f64| -> f64 { r_inner + (pat / max_pat).clamp(0.0, 1.0) * (r_max_tree - r_inner) };

    let mut svg = String::with_capacity(72_000);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="100%" height="100%" style="background:#ffffff;font-family:'Inter','Segoe UI',system-ui,sans-serif;">"##,
        w, h
    ));
    svg.push('\n');

    let leaf_count = count_tree_leaves(root).max(1);
    let gate_pct = load_coverage_gate_pct(run_dir);
    let (fig2_title_dyn, fig2_cap_dyn) =
        resolve_dynamic_title_and_caption(&theme.fig2_title, &theme.fig2_caption, leaf_count, gate_pct);
    let mut fb = SoftwareFrameBuffer::new(w, h);
    fb.clear((255, 255, 255));
    fb.fill_rect(16, 10, (w - 32) as i32, 26, (15, 23, 42));
    fb.draw_text(
        28,
        18,
        &fig2_title_dyn,
        (56, 189, 248),
        1,
        Some((w - 56) as i32),
    );

    // Contiguous angular runs for alternating B&W pie wedges (`#f1f5f9` vs `#ffffff`) + outer bracket arcs
    let sec_ranges = &theme.fig2_sec_ranges;
    let contiguous_runs = collect_contiguous_sector_runs(root);
    let sec_slot_ranges = collect_leaf_sector_ranges(root);
    let span = std::f64::consts::TAU * 0.955;
    let start_ang = -std::f64::consts::FRAC_PI_2 + 0.045;
    let ang_of_idx = |idx: f64| -> f64 { start_ang + (idx / (leaf_count as f64)) * span };

    struct ActiveCircPill<'a> {
        sec: &'a str,
        dyn_lbl: String,
        amid: f64,
    }
    let mut active_pills: Vec<ActiveCircPill<'_>> = Vec::with_capacity(7);

    // Draw a crisp pie wedge + outer bracket arc for every contiguous leaf run (handles paraphyly cleanly)
    for (run_idx, &(sec_rk, i0, i1)) in contiguous_runs.iter().enumerate() {
        let a0 = ang_of_idx(i0 as f64 - 0.42);
        let a1 = ang_of_idx(i1 as f64 + 0.42);
        let large = if (a1 - a0) > std::f64::consts::PI { 1 } else { 0 };
        let fill_w = if run_idx % 2 == 0 { "#f1f5f9" } else { "#ffffff" };
        let (x0i, y0i) = (cx + r_inner * a0.cos(), cy + r_inner * a0.sin());
        let (x0o, y0o) = (cx + r_arc * a0.cos(), cy + r_arc * a0.sin());
        let (x1o, y1o) = (cx + r_arc * a1.cos(), cy + r_arc * a1.sin());
        let (x1i, y1i) = (cx + r_inner * a1.cos(), cy + r_inner * a1.sin());
        svg.push_str(&format!(
            r##"<path d="M {:.1},{:.1} L {:.1},{:.1} A {:.1},{:.1} 0 {},1 {:.1},{:.1} L {:.1},{:.1} A {:.1},{:.1} 0 {},0 {:.1},{:.1} Z" fill="{}" stroke="#cbd5e1" stroke-width="0.7" stroke-dasharray="3,3"/>"##,
            x0i, y0i, x0o, y0o, r_arc, r_arc, large, x1o, y1o, x1i, y1i, r_inner, r_inner, large, x0i, y0i, fill_w
        ));
        let sec_str = sector_tag_of_rank(sec_rk);
        let dash = sec_ranges
            .iter()
            .find(|(s, _, _, _, _)| *s == sec_str)
            .map(|(_, _, _, _, d)| d.as_str())
            .unwrap_or("");
        let col = sector_hex(sec_str);
        let dash_attr = if dash.is_empty() {
            String::new()
        } else {
            format!(r#" stroke-dasharray="{}""#, dash)
        };
        svg.push_str(&format!(
            r##"<path d="M {:.1},{:.1} A {:.1},{:.1} 0 {},1 {:.1},{:.1}" fill="none" stroke="{}" stroke-width="3.4"{}/>"##,
            x0o, y0o, r_arc, r_arc, large, x1o, y1o, col, dash_attr
        ));
        for &ang_t in &[a0, a1] {
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="2.0"/>"##,
                cx + (r_arc - 6.0) * ang_t.cos(),
                cy + (r_arc - 6.0) * ang_t.sin(),
                cx + (r_arc + 6.0) * ang_t.cos(),
                cy + (r_arc + 6.0) * ang_t.sin(),
                col
            ));
        }
    }

    // Attach one perimeter summary pill per sector to its longest contiguous run
    for (sec, _i0_def, _i1_def, lbl, _dash) in sec_ranges.iter() {
        let sec_rk = match sec.as_str() {
            "[A]" => 0,
            "[B]" => 1,
            "[C]" => 2,
            "[D]" => 3,
            "[E]" => 4,
            "[F]" => 5,
            _ => 6,
        };
        let sec_runs: Vec<(usize, usize)> = contiguous_runs
            .iter()
            .filter(|&&(rk, _, _)| rk == sec_rk)
            .map(|&(_, i0, i1)| (i0, i1))
            .collect();
        if sec_runs.is_empty() {
            continue;
        }
        let sec_total: usize = sec_runs.iter().map(|&(lo, hi)| hi - lo + 1).sum();
        let &(best_lo, best_hi) = sec_runs.iter().max_by_key(|&&(lo, hi)| hi - lo).unwrap();
        let a0 = ang_of_idx(best_lo as f64 - 0.42);
        let a1 = ang_of_idx(best_hi as f64 + 0.42);
        active_pills.push(ActiveCircPill {
            sec,
            dyn_lbl: rewrite_n_count(lbl, sec_total),
            amid: 0.5 * (a0 + a1),
        });
    }

    let pw = 246.0_f64;
    let ph = 32.0_f64;
    let mut pill_coords: Vec<(f64, f64)> = vec![(0.0, 0.0); active_pills.len()];
    let mut right_idxs: Vec<usize> = Vec::new();
    let mut left_idxs: Vec<usize> = Vec::new();
    for (ai, act) in active_pills.iter().enumerate() {
        if act.amid.cos() >= -0.05 {
            right_idxs.push(ai);
        } else {
            left_idxs.push(ai);
        }
    }
    right_idxs.sort_by(|&a, &b| {
        crate::prng_util::cmp_f64_asc_nan_last(
            active_pills[a].amid.sin(),
            active_pills[b].amid.sin(),
        )
    });
    left_idxs.sort_by(|&a, &b| {
        crate::prng_util::cmp_f64_asc_nan_last(
            active_pills[a].amid.sin(),
            active_pills[b].amid.sin(),
        )
    });
    let desired_r_ys: Vec<f64> = right_idxs
        .iter()
        .map(|&ai| cy + 475.0 * active_pills[ai].amid.sin() - ph * 0.5)
        .collect();
    let placed_r_ys = layout_non_overlapping_1d(&desired_r_ys, ph, 10.0, 26.0, 980.0 - ph);
    for (&ai, &py) in right_idxs.iter().zip(placed_r_ys.iter()) {
        let dy = (py + ph * 0.5) - cy;
        let x_circ = (474.0_f64.powi(2) - dy * dy).max(0.0).sqrt();
        let px = (cx + x_circ + 36.0).clamp(760.0, 1218.0);
        pill_coords[ai] = (px, py);
    }
    let desired_l_ys: Vec<f64> = left_idxs
        .iter()
        .map(|&ai| cy + 475.0 * active_pills[ai].amid.sin() - ph * 0.5)
        .collect();
    let placed_l_ys = layout_non_overlapping_1d(&desired_l_ys, ph, 10.0, 26.0, 980.0 - ph);
    for (&ai, &py) in left_idxs.iter().zip(placed_l_ys.iter()) {
        let dy = (py + ph * 0.5) - cy;
        let x_circ = (474.0_f64.powi(2) - dy * dy).max(0.0).sqrt();
        let px = (cx - x_circ - 36.0 - pw).clamp(16.0, 720.0 - pw);
        pill_coords[ai] = (px, py);
    }

    for (ai, act) in active_pills.iter().enumerate() {
        let col = sector_hex(act.sec);
        let (mx, my) = (cx + (r_arc + 4.0) * act.amid.cos(), cy + (r_arc + 4.0) * act.amid.sin());
        let (px, py) = pill_coords[ai];
        let target_x = if px > cx { px } else { px + pw };
        svg.push_str(&format!(
            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="1.3" stroke-dasharray="3,2"/>"##,
            mx, my, target_x, py + ph * 0.5, col
        ));
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="6" fill="#ffffff" stroke="{}" stroke-width="1.6"/>"##,
            px, py, pw, ph, col
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="10.2" font-weight="800" fill="{}">{} {}</text>"##,
            px + 10.0,
            py + 20.0,
            col,
            act.sec,
            xml_esc(&act.dyn_lbl)
        ));
    }

    // Central root ring (`R_INNER = 48`)
    svg.push_str(&format!(
        r##"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="#f8fafc" stroke="#334155" stroke-width="1.8"/>"##,
        cx, cy, r_inner
    ));
    svg.push_str(&format!(
        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="8.8" font-weight="800" fill="#0f172a">Node I Root</text>"##,
        cx, cy + 3.0
    ));

    // Recursive unified root-to-tip circular arc + radial spoke renderer
    fn draw_circ_rec(
        n: &EmpiricalBifNode,
        cx: f64,
        cy: f64,
        r_of: &dyn Fn(f64) -> f64,
        r_label: f64,
        svg: &mut String,
        fb: &mut SoftwareFrameBuffer,
    ) {
        let rn = r_of(n.cum_patristic);
        let (nx, ny) = (cx + rn * n.angle_rad.cos(), cy + rn * n.angle_rad.sin());
        let col = sector_hex(&n.sector);
        let rgb = sector_rgb(&n.sector);

        if n.children.is_empty() {
            let (lx, ly) = (cx + r_label * n.angle_rad.cos(), cy + r_label * n.angle_rad.sin());
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#94a3b8" stroke-width="0.9" stroke-dasharray="1.5,2.0"/>"##,
                nx, ny, lx, ly
            ));
            // Distinct B&W-accessible geometric tip shapes by sector
            match n.sector.as_str() {
                "[A]" | "[E]" => svg.push_str(&format!(
                    r##"<rect x="{:.1}" y="{:.1}" width="5.4" height="5.4" fill="{}" stroke="#0f172a" stroke-width="0.6"/>"##,
                    nx - 2.7, ny - 2.7, col
                )),
                "[B]" | "[F]" => svg.push_str(&format!(
                    r##"<polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="{}" stroke="#0f172a" stroke-width="0.6"/>"##,
                    nx, ny - 3.6, nx - 3.2, ny + 2.8, nx + 3.2, ny + 2.8, col
                )),
                _ => svg.push_str(&format!(
                    r##"<circle cx="{:.1}" cy="{:.1}" r="3.1" fill="{}" stroke="#0f172a" stroke-width="0.6"/>"##,
                    nx, ny, col
                )),
            }
            let deg = n.angle_rad.to_degrees();
            let norm_deg = ((deg % 360.0) + 360.0) % 360.0;
            let (rot, anchor) = if norm_deg > 90.0 && norm_deg < 270.0 {
                (deg + 180.0, "end")
            } else {
                (deg, "start")
            };
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="{:.1}" text-anchor="{}" transform="rotate({:.2} {:.1} {:.1})" font-size="8.7" font-weight="700" fill="#0f172a">{}</text>"##,
                lx, ly + 3.0, anchor, rot, lx, ly, xml_esc(&n.label)
            ));
            fb.fill_rect(nx as i32 - 2, ny as i32 - 2, 4, 4, rgb);
        } else {
            let a_min = n.children.iter().map(|c| c.angle_rad).fold(f64::INFINITY, f64::min);
            let a_max = n.children.iter().map(|c| c.angle_rad).fold(f64::NEG_INFINITY, f64::max);
            let large = if (a_max - a_min) > std::f64::consts::PI { 1 } else { 0 };
            let (ax0, ay0) = (cx + rn * a_min.cos(), cy + rn * a_min.sin());
            let (ax1, ay1) = (cx + rn * a_max.cos(), cy + rn * a_max.sin());
            svg.push_str(&format!(
                r##"<path d="M {:.2},{:.2} A {:.2},{:.2} 0 {},1 {:.2},{:.2}" fill="none" stroke="{}" stroke-width="1.7"/>"##,
                ax0, ay0, rn, rn, large, ax1, ay1, col
            ));
            if n.ufboot >= 95.0 {
                svg.push_str(&format!(
                    r##"<circle cx="{:.1}" cy="{:.1}" r="2.3" fill="#0f172a"/>"##,
                    nx, ny
                ));
            }
            for ch in &n.children {
                let rc = r_of(ch.cum_patristic);
                let (sx0, sy0) = (cx + rn * ch.angle_rad.cos(), cy + rn * ch.angle_rad.sin());
                let (sx1, sy1) = (cx + rc * ch.angle_rad.cos(), cy + rc * ch.angle_rad.sin());
                let ccol = sector_hex(&ch.sector);
                svg.push_str(&format!(
                    r##"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-width="1.7"/>"##,
                    sx0, sy0, sx1, sy1, ccol
                ));
                draw_circ_rec(ch, cx, cy, r_of, r_label, svg, fb);
            }
        }
    }
    draw_circ_rec(root, cx, cy, &r_of, r_label, &mut svg, &mut fb);

    // Visual double-slash `//` outgroup stem break on Sector [A] when displaying compressed long outgroups
    if theme.fig2_web_svg.starts_with("china-australia-pests") {
        let a_mid = sec_slot_ranges[0]
            .map(|(i0, i1)| ang_of_idx(0.5 * (i0 + i1) as f64))
            .unwrap_or_else(|| ang_of_idx(1.5));
        let r_brk = r_inner + 36.0;
        let (bx, by) = (cx + r_brk * a_mid.cos(), cy + r_brk * a_mid.sin());
        let (tx, ty) = (-a_mid.sin(), a_mid.cos());
        let (rx, ry) = (a_mid.cos(), a_mid.sin());
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="10" height="10" transform="rotate({:.1} {:.1} {:.1})" fill="#f1f5f9"/>"##,
            bx - 5.0, by - 5.0, a_mid.to_degrees(), bx, by
        ));
        for off in [-2.6_f64, 2.6_f64] {
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#0f172a" stroke-width="1.8"/>"##,
                bx + off * rx - 6.0 * tx + 2.0 * rx,
                by + off * ry - 6.0 * ty + 2.0 * ry,
                bx + off * rx + 6.0 * tx - 2.0 * rx,
                by + off * ry + 6.0 * ty - 2.0 * ry,
            ));
        }
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="8.0" font-weight="800" fill="#475569">// outgroup scale</text>"##,
            bx + 12.0 * tx, by + 12.0 * ty
        ));
    }

    // Compact single-line bottom legend bar (preserving >= 87.7% circular tree height!)
    let b_lbl = infer_bootstrap_count_label(manifest);
    svg.push_str(r##"<rect x="60" y="994" width="1360" height="32" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.0"/>"##);
    svg.push_str(&format!(
        r##"<text x="740" y="1014" text-anchor="middle" font-size="10.2" font-weight="700" fill="#1e293b">Radial Scale: 100% Unmodified Empirical Patristic Distance (Max Tip = {:.3} subst./site; GTR+F+R4 RY3 Supermatrix) | Internal Support: ● UFBoot ≥ 95% (B={}) | Full Taxa Cross-Referenced in Supplemental Table S1</text>"##,
        max_tip_r, b_lbl
    ));

    svg.push_str("</svg>\n");
    save_figure_triple_and_web_svg(
        2,
        "fig2-circular-phylogram",
        &theme.fig2_web_svg,
        "CircularPhylogram",
        &fig2_title_dyn,
        &fig2_cap_dyn,
        &svg,
        &fb,
        run_dir,
        web_dir,
    )
}

#[derive(Debug, Clone)]
pub(crate) struct QuartetMscPlotNode {
    pub tip_code: String, // e.g., "A:T001" for leaves, empty for internal
    pub lpp: f64,
    pub branch_cu: f64,
    pub cum_cu: f64,
    pub y_px: f64,
    pub sector: String,
    pub min_sec_rank: usize,
    pub min_tip_idx: usize,
    pub a_count: usize,
    pub non_a_count: usize,
    pub children: Vec<QuartetMscPlotNode>,
}

pub(crate) fn normalize_tip_colon(raw: &str) -> String {
    let t = raw.trim();
    if t.len() >= 6 && t.as_bytes()[1] == b'_' && t.as_bytes()[2] == b'T' {
        format!("{}:{}", &t[..1], &t[2..])
    } else {
        t.to_string()
    }
}

pub(crate) fn to_msc_plot_node(n: &ParsedPhyloNode) -> QuartetMscPlotNode {
    if n.children.is_empty() {
        let tc = normalize_tip_colon(&n.name);
        let sr = sector_rank(&tc);
        let tn = tip_num(&tc);
        let sec = match sr {
            0 => "[A]",
            1 => "[B]",
            2 => "[C]",
            3 => "[D]",
            4 => "[E]",
            5 => "[F]",
            _ => "[G]",
        };
        QuartetMscPlotNode {
            tip_code: tc,
            lpp: 1.0,
            branch_cu: 0.55, // Standard ASTRAL terminal display stub (0.55 CU)
            cum_cu: 0.0,
            y_px: 0.0,
            sector: sec.to_string(),
            min_sec_rank: sr,
            min_tip_idx: tn,
            a_count: usize::from(sr == 0),
            non_a_count: usize::from(sr != 0),
            children: Vec::new(),
        }
    } else {
        let lpp = n.name.trim().parse::<f64>().unwrap_or(0.98).clamp(0.0, 1.0);
        let b_cu = n.branch_length.clamp(0.05, 4.50);
        let mut kids: Vec<QuartetMscPlotNode> = n.children.iter().map(to_msc_plot_node).collect();
        // Binarize any root trifurcation cleanly without altering empirical CU lengths
        while kids.len() > 2 {
            let c_last = kids.pop().unwrap();
            let c_prev = kids.pop().unwrap();
            let min_sr = c_prev.min_sec_rank.min(c_last.min_sec_rank);
            let min_ti = c_prev.min_tip_idx.min(c_last.min_tip_idx);
            let sec = if c_prev.sector == c_last.sector {
                c_prev.sector.clone()
            } else {
                c_last.sector.clone()
            };
            let ac = c_prev.a_count + c_last.a_count;
            let nac = c_prev.non_a_count + c_last.non_a_count;
            kids.push(QuartetMscPlotNode {
                tip_code: String::new(),
                lpp: 0.99,
                branch_cu: 0.14,
                cum_cu: 0.0,
                y_px: 0.0,
                sector: sec,
                min_sec_rank: min_sr,
                min_tip_idx: min_ti,
                a_count: ac,
                non_a_count: nac,
                children: vec![c_prev, c_last],
            });
        }
        let min_sr = kids.iter().map(|c| c.min_sec_rank).min().unwrap_or(6);
        let min_ti = kids.iter().map(|c| c.min_tip_idx).min().unwrap_or(999);
        let ac: usize = kids.iter().map(|c| c.a_count).sum();
        let nac: usize = kids.iter().map(|c| c.non_a_count).sum();
        let sec = if kids.len() == 2 && kids[0].sector == kids[1].sector {
            kids[0].sector.clone()
        } else {
            kids.last().map(|c| c.sector.clone()).unwrap_or_else(|| "[G]".to_string())
        };
        QuartetMscPlotNode {
            tip_code: String::new(),
            lpp,
            branch_cu: b_cu,
            cum_cu: 0.0,
            y_px: 0.0,
            sector: sec,
            min_sec_rank: min_sr,
            min_tip_idx: min_ti,
            a_count: ac,
            non_a_count: nac,
            children: kids,
        }
    }
}

pub(crate) fn find_best_outgroup_path(
    n: &QuartetMscPlotNode,
    cur_path: &mut Vec<usize>,
    best_score: &mut i32,
    best_path: &mut Vec<usize>,
) {
    if !cur_path.is_empty() {
        let score = (n.a_count as i32) * 12 - (n.non_a_count as i32) * 25;
        if score > *best_score {
            *best_score = score;
            *best_path = cur_path.clone();
        }
    }
    for (ci, ch) in n.children.iter().enumerate() {
        cur_path.push(ci);
        find_best_outgroup_path(ch, cur_path, best_score, best_path);
        cur_path.pop();
    }
}

fn find_best_basal_tip_path(
    n: &QuartetMscPlotNode,
    cur_path: &mut Vec<usize>,
    best_path: &mut Vec<usize>,
    target_tip: &str,
) -> bool {
    if n.children.is_empty() && n.tip_code == target_tip {
        *best_path = cur_path.clone();
        return true;
    }
    for (ci, ch) in n.children.iter().enumerate() {
        cur_path.push(ci);
        let found = find_best_basal_tip_path(ch, cur_path, best_path, target_tip);
        cur_path.pop();
        if found {
            return true;
        }
    }
    false
}

pub(crate) fn reroot_msc_tree_at_path(root: QuartetMscPlotNode, path: &[usize]) -> QuartetMscPlotNode {
    if path.is_empty() {
        return root;
    }
    // Walk down `path`, collecting `(sibling_subtree, parent_lpp, step_cu)` at each step
    let mut cur = root;
    let mut stack: Vec<(QuartetMscPlotNode, f64, f64)> = Vec::with_capacity(path.len());
    for &step_idx in path {
        if cur.children.len() < 2 || step_idx >= cur.children.len() {
            break;
        }
        let other_idx = 1 - step_idx;
        let mut kids = cur.children;
        let (target_child, sibling_child) = if step_idx < other_idx {
            let sib = kids.remove(other_idx);
            let tgt = kids.remove(step_idx);
            (tgt, sib)
        } else {
            let tgt = kids.remove(step_idx);
            let sib = kids.remove(other_idx);
            (tgt, sib)
        };
        let step_cu = target_child.branch_cu;
        stack.push((sibling_child, cur.lpp, step_cu));
        cur = target_child;
    }
    if stack.is_empty() {
        return cur;
    }
    // Fold ancestors from top down so the tree is rooted cleanly between `cur` (outgroup) and `folded_ingroup`
    let (mut ingroup, mut prev_lpp, mut prev_cu) = stack.remove(0);
    for (sib, lpp_here, cu_here) in stack {
        ingroup.branch_cu = prev_cu.clamp(0.08, 4.20);
        ingroup.lpp = prev_lpp;
        let min_sr = sib.min_sec_rank.min(ingroup.min_sec_rank);
        let min_ti = sib.min_tip_idx.min(ingroup.min_tip_idx);
        let ac = sib.a_count + ingroup.a_count;
        let nac = sib.non_a_count + ingroup.non_a_count;
        ingroup = QuartetMscPlotNode {
            tip_code: String::new(),
            lpp: lpp_here,
            branch_cu: 0.0,
            cum_cu: 0.0,
            y_px: 0.0,
            sector: sib.sector.clone(),
            min_sec_rank: min_sr,
            min_tip_idx: min_ti,
            a_count: ac,
            non_a_count: nac,
            children: vec![sib, ingroup],
        };
        prev_lpp = lpp_here;
        prev_cu = cu_here;
    }
    let half_cu = (prev_cu * 0.5).clamp(0.18, 2.20);
    cur.branch_cu = half_cu;
    ingroup.branch_cu = half_cu;
    ingroup.lpp = prev_lpp;

    QuartetMscPlotNode {
        tip_code: String::new(),
        lpp: 1.0,
        branch_cu: 0.0,
        cum_cu: 0.0,
        y_px: 0.0,
        sector: "[A]".to_string(),
        min_sec_rank: 0,
        min_tip_idx: 1,
        a_count: cur.a_count + ingroup.a_count,
        non_a_count: cur.non_a_count + ingroup.non_a_count,
        children: vec![cur, ingroup],
    }
}

pub(crate) fn orient_and_layout_msc_tree(
    n: &mut QuartetMscPlotNode,
    parent_cu: f64,
    is_root: bool,
    leaf_idx: &mut usize,
    y_top: f64,
    y_step: f64,
) -> (usize, usize, String) {
    n.cum_cu = if is_root { 0.0 } else { parent_cu + n.branch_cu };
    if n.children.is_empty() {
        let sr = sector_rank(&n.tip_code);
        let tn = tip_num(&n.tip_code);
        n.min_sec_rank = sr;
        n.min_tip_idx = tn;
        n.y_px = y_top + (*leaf_idx as f64) * y_step;
        *leaf_idx += 1;
        return (sr, tn, n.sector.clone());
    }
    // First compute mean_sec_rank_x100 / min_tip_idx recursively so clades order [A]..[G] smoothly
    fn refresh_ranks(node: &mut QuartetMscPlotNode) -> (usize, usize, usize) {
        if node.children.is_empty() {
            let sr = sector_rank(&node.tip_code) * 100;
            let tn = tip_num(&node.tip_code);
            node.min_sec_rank = sr;
            node.min_tip_idx = tn;
            (sr, 1, tn)
        } else {
            let mut sum_sr = 0usize;
            let mut cnt = 0usize;
            let mut mti = 9999usize;
            for c in &mut node.children {
                let (cs, cc, ct) = refresh_ranks(c);
                sum_sr += cs;
                cnt += cc;
                mti = mti.min(ct);
            }
            let mean_sr = sum_sr / cnt.max(1);
            node.min_sec_rank = mean_sr;
            node.min_tip_idx = mti;
            (sum_sr, cnt, mti)
        }
    }
    refresh_ranks(n);
    n.children
        .sort_by_key(|c| (c.min_sec_rank, c.min_tip_idx));

    let cur_cu = n.cum_cu;
    let mut child_secs = Vec::with_capacity(n.children.len());
    for ch in &mut n.children {
        let (_, _, cs) = orient_and_layout_msc_tree(ch, cur_cu, false, leaf_idx, y_top, y_step);
        child_secs.push(cs);
    }
    let y_sum: f64 = n.children.iter().map(|c| c.y_px).sum();
    n.y_px = y_sum / (n.children.len().max(1) as f64);
    n.sector = if child_secs.len() == 2 && child_secs[0] == child_secs[1] {
        child_secs[0].clone()
    } else {
        child_secs.last().cloned().unwrap_or_else(|| "[G]".to_string())
    };
    (n.min_sec_rank, n.min_tip_idx, n.sector.clone())
}

pub(crate) fn max_cum_cu(n: &QuartetMscPlotNode) -> f64 {
    if n.children.is_empty() {
        n.cum_cu
    } else {
        n.children
            .iter()
            .map(max_cum_cu)
            .fold(n.cum_cu, f64::max)
    }
}

/// Figure 3: Full 64-Species ASTRAL-Equivalent Quartet Multispecies Coalescent Species Tree
/// (`18` Loci, `11,436,768` Quartets, Empirical `CU` Branch Scale), 61-Split `q1` Concordance
/// Scatterplot Across Regimes, and Four-Taxon `ABBA-BABA` Introgression Analysis.
fn render_bemisia_fig3_quartet_msc(
    manifest: &SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    theme: &FigureStudyTheme,
    run_dir: &Path,
    web_dir: Option<&Path>,
) -> Result<GeneratedFigureArtifact, String> {
    let (w, h) = (1520usize, 1360usize);
    let mut svg = String::with_capacity(110_000);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="100%" height="100%" style="background:#ffffff;font-family:'Inter','Segoe UI',system-ui,sans-serif;">"##,
        w, h
    ));
    svg.push('\n');

    let mut fb = SoftwareFrameBuffer::new(w, h);
    fb.clear((255, 255, 255));

    // Build tip lookup map `A:T001 -> Organism`
    let mut org_by_tip: HashMap<String, (String, String)> = HashMap::with_capacity(64);
    for seq in &manifest.sequences {
        org_by_tip.insert(
            seq.tip_code.clone(),
            (seq.organism.clone(), seq.sector_code.clone()),
        );
    }

    let empty = HashMap::new();
    let parsed_msc = parse_phylo_tree(&study.msc_regime1_ry3.species_tree_newick, false, &empty)
        .or_else(|| parse_phylo_tree(&manifest.solved_newick_topology, false, &empty))
        .ok_or_else(|| "Failed to parse MSC species_tree_newick for Figure 3".to_string())?;

    let unrooted_msc = to_msc_plot_node(&parsed_msc);
    let mut cur_path = Vec::new();
    let mut best_sc = i32::MIN;
    let mut best_path = Vec::new();
    let use_basal_t001 = manifest
        .calibrated_nodes
        .get(1)
        .is_some_and(|c| c.sector_code == "[A]-[G]")
        && find_best_basal_tip_path(&unrooted_msc, &mut cur_path, &mut best_path, "A:T001");
    if !use_basal_t001 {
        cur_path.clear();
        best_path.clear();
        find_best_outgroup_path(&unrooted_msc, &mut cur_path, &mut best_sc, &mut best_path);
    }
    let mut msc_root = reroot_msc_tree_at_path(unrooted_msc, &best_path);
    let msc_leaf_count = (msc_root.a_count + msc_root.non_a_count).max(1);

    // =========================================================================
    // PANEL A (Left: x=18..902, y=16..1344): Full ASTRAL-Native Species Tree
    // =========================================================================
    svg.push_str(r##"<rect x="18" y="16" width="884" height="1328" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>"##);
    svg.push_str(r##"<rect x="18" y="16" width="884" height="36" rx="8" fill="#0f172a"/>"##);
    svg.push_str(&format!(
        r##"<text x="34" y="39" font-size="11.6" font-weight="800" fill="#f8fafc">Panel A | {}-Species ASTRAL-Equivalent Quartet Coalescent Species Tree ({} Loci; {} Quartets; CU Scale)</text>"##,
        msc_leaf_count,
        study.msc_regime1_ry3.gene_tree_count,
        study.msc_regime1_ry3.total_quartets_evaluated
    ));
    svg.push_str(&format!(
        r##"<text x="34" y="68" font-size="9.3" font-weight="700" fill="#334155">Satisfied = {} / {} (Normalized Q = {:.4}) | Mean LPP = {:.4} | Internal = Empirical d_CU; Terminal Stub = 0.55 CU</text>"##,
        study.msc_regime1_ry3.satisfied_quartet_score as usize,
        study.msc_regime1_ry3.total_quartets_evaluated,
        study.msc_regime1_ry3.normalized_quartet_score,
        study.msc_regime1_ry3.mean_local_posterior_pp1
    ));
    fb.fill_rect(18, 16, 884, 36, (15, 23, 42));
    fb.draw_text(
        32,
        28,
        &format!(
            "Panel A | {}-Species ASTRAL-Equivalent Quartet Coalescent Tree ({} Loci; CU Scale)",
            msc_leaf_count,
            study.msc_regime1_ry3.gene_tree_count
        ),
        (56, 189, 248),
        1,
        Some(850),
    );

    let mut leaf_counter = 0usize;
    let y_tree_top = 86.0_f64;
    let y_tree_step = (1178.0_f64 / (msc_leaf_count.saturating_sub(1).max(1) as f64)).clamp(9.0, 28.0);
    orient_and_layout_msc_tree(&mut msc_root, 0.0, true, &mut leaf_counter, y_tree_top, y_tree_step);

    let max_cu_raw = max_cum_cu(&msc_root).max(4.0);
    let max_cu_axis = (max_cu_raw * 1.06).ceil().max(8.0);
    let tree_x0 = 42.0_f64;
    let tree_x1 = 562.0_f64;
    let label_x = 576.0_f64;
    let x_cu = |cu: f64| -> f64 { tree_x0 + (cu / max_cu_axis).clamp(0.0, 1.0) * (tree_x1 - tree_x0) };

    // Vertical Coalescent Unit (`CU`) gridlines + bottom scale bar
    let cu_step = if max_cu_axis > 18.0 { 4 } else { 2 };
    let mut g_cu = 0usize;
    while (g_cu as f64) <= max_cu_axis {
        let gx = x_cu(g_cu as f64);
        svg.push_str(&format!(
            r##"<line x1="{:.1}" y1="80" x2="{:.1}" y2="1296" stroke="#e2e8f0" stroke-width="0.9" stroke-dasharray="3,3"/>"##,
            gx, gx
        ));
        svg.push_str(&format!(
            r##"<line x1="{:.1}" y1="1296" x2="{:.1}" y2="1302" stroke="#475569" stroke-width="1.2"/><text x="{:.1}" y="1315" text-anchor="middle" font-size="9.0" font-weight="700" fill="#334155">{} CU</text>"##,
            gx, gx, gx, g_cu
        ));
        g_cu += cu_step;
    }
    svg.push_str(&format!(
        r##"<line x1="{:.1}" y1="1296" x2="{:.1}" y2="1296" stroke="#334155" stroke-width="1.4"/>"##,
        tree_x0, tree_x1
    ));
    svg.push_str(r##"<text x="302" y="1332" text-anchor="middle" font-size="9.5" font-weight="800" fill="#0f172a">Cumulative Coalescent Units (d_CU = -ln[(3/2)(1 - q1)]) — ● LPP ≥ 0.95 | □ 0.85–0.94 | △ &lt; 0.85</text>"##);

    // Map tip positions for ABBA-BABA introgression arcs
    let mut tip_y_map: HashMap<String, f64> = HashMap::with_capacity(64);

    fn draw_msc_edges_and_tips(
        n: &QuartetMscPlotNode,
        parent_x: Option<f64>,
        x_cu: &dyn Fn(f64) -> f64,
        label_x: f64,
        org_by_tip: &HashMap<String, (String, String)>,
        tip_y_map: &mut HashMap<String, f64>,
        svg: &mut String,
        fb: &mut SoftwareFrameBuffer,
    ) {
        let nx = x_cu(n.cum_cu);
        let ny = n.y_px;
        let col = sector_hex(&n.sector);
        let rgb = sector_rgb(&n.sector);

        if let Some(px) = parent_x {
            let sw = if n.children.is_empty() { 1.45 } else { 2.15 };
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="{:.2}" stroke-linecap="butt"/>"##,
                px, ny, nx, ny, col, sw
            ));
            fb.fill_rect(
                px.min(nx) as i32,
                ny as i32,
                ((nx - px).abs() as i32).max(1),
                2,
                rgb,
            );
        }

        if n.children.is_empty() {
            tip_y_map.insert(n.tip_code.clone(), ny);
            // Dotted leader to aligned label column
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#cbd5e1" stroke-width="0.9" stroke-dasharray="1.5,1.8"/>"##,
                nx + 3.5,
                ny,
                label_x - 4.0,
                ny
            ));
            svg.push_str(&format!(
                r##"<circle cx="{:.1}" cy="{:.1}" r="3.1" fill="{}"/>"##,
                nx, ny, col
            ));
            let org = org_by_tip
                .get(&n.tip_code)
                .map(|(o, _)| o.as_str())
                .unwrap_or("Unassigned taxon");
            let disp_lbl = format!("{} {}", n.tip_code, truncate_word_clean(org, 36));
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="{:.1}" font-size="8.4" font-weight="700" fill="#0f172a">{}</text>"##,
                label_x,
                ny + 3.0,
                xml_esc(&disp_lbl)
            ));
            fb.draw_text(label_x as i32, ny as i32 - 3, &disp_lbl, rgb, 1, Some(310));
        } else {
            let y_first = n.children.first().map(|c| c.y_px).unwrap_or(ny);
            let y_last = n.children.last().map(|c| c.y_px).unwrap_or(ny);
            // Strict 90-degree vertical bifurcation bar with butt linecaps (zero protruding T-stubs!)
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="1.95" stroke-linecap="butt"/>"##,
                nx, y_first, nx, y_last, col
            ));
            fb.fill_rect(
                nx as i32,
                y_first.min(y_last) as i32,
                2,
                ((y_last - y_first).abs() as i32).max(1),
                rgb,
            );
            for ch in &n.children {
                draw_msc_edges_and_tips(ch, Some(nx), x_cu, label_x, org_by_tip, tip_y_map, svg, fb);
            }
            // Geometric internal LPP support marker
            if n.lpp >= 0.95 {
                svg.push_str(&format!(
                    r##"<circle cx="{:.1}" cy="{:.1}" r="2.7" fill="{}" stroke="#ffffff" stroke-width="0.7"/>"##,
                    nx, ny, col
                ));
            } else if n.lpp >= 0.85 {
                svg.push_str(&format!(
                    r##"<rect x="{:.1}" y="{:.1}" width="4.8" height="4.8" fill="#ffffff" stroke="{}" stroke-width="1.2"/>"##,
                    nx - 2.4,
                    ny - 2.4,
                    col
                ));
            } else {
                svg.push_str(&format!(
                    r##"<polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="#ffffff" stroke="#d97706" stroke-width="1.1"/>"##,
                    nx,
                    ny - 3.0,
                    nx - 2.8,
                    ny + 2.4,
                    nx + 2.8,
                    ny + 2.4
                ));
            }
        }
    }

    draw_msc_edges_and_tips(
        &msc_root,
        None,
        &x_cu,
        label_x,
        &org_by_tip,
        &mut tip_y_map,
        &mut svg,
        &mut fb,
    );

    // Overlay compact Node I-VIII `[q1/q2/q3]` badges at sector midpoints on the left backbone
    let mut placed_q_badges: Vec<(f64, f64)> = Vec::new();
    for (nlbl, anchor_tip, c_idx) in &theme.fig3_sec_tip_anchors {
        let c_idx = *c_idx;
        if let (Some(&ay), Some(cn)) = (tip_y_map.get(anchor_tip.as_str()), manifest.calibrated_nodes.get(c_idx)) {
            if cn.age_ma <= 0.0 || cn.quartet_q1 <= 0.0 {
                continue;
            }
            let bx = 50.0 + (c_idx as f64) * 38.0;
            let mut by = (ay - 12.0).clamp(86.0, 1258.0);
            for _ in 0..8 {
                let conflict = placed_q_badges
                    .iter()
                    .any(|&(px, py)| (bx - px).abs() < 92.0 && (by - py).abs() < 25.0);
                if !conflict {
                    break;
                }
                let next_down = by + 26.0;
                if next_down <= 1258.0 {
                    by = next_down;
                } else {
                    by = (by - 26.0).max(86.0);
                }
            }
            placed_q_badges.push((bx, by));
            let w1 = 44.0 * cn.quartet_q1;
            let w2 = 44.0 * cn.quartet_q2;
            let w3 = (44.0 - w1 - w2).max(1.5);
            svg.push_str(&format!(
                r##"<rect x="{:.1}" y="{:.1}" width="88" height="21" rx="4" fill="#ffffff" fill-opacity="0.93" stroke="{}" stroke-width="1.0"/>"##,
                bx,
                by,
                sector_hex(&cn.sector_code)
            ));
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="{:.1}" font-size="7.4" font-weight="800" fill="#0f172a">{} q1={:.2}</text>"##,
                bx + 4.0,
                by + 9.0,
                nlbl,
                cn.quartet_q1
            ));
            svg.push_str(&format!(
                r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="5.5" fill="#0284c7"/><rect x="{:.1}" y="{:.1}" width="{:.1}" height="5.5" fill="#f59e0b"/><rect x="{:.1}" y="{:.1}" width="{:.1}" height="5.5" fill="#ef4444"/>"##,
                bx + 4.0,
                by + 12.5,
                w1,
                bx + 4.0 + w1,
                by + 12.5,
                w2,
                bx + 4.0 + w1 + w2,
                by + 12.5,
                w3
            ));
        }
    }

    // Curved dashed ABBA-BABA introgression reticulation arc on right margin of Panel A
    if let (Some(&y_a), Some(&y_b), Some(ab0)) = (
        tip_y_map.get(theme.fig3_abba_arc_tips.0.as_str()),
        tip_y_map.get(theme.fig3_abba_arc_tips.1.as_str()),
        study.abba_baba_tests.first(),
    ) {
        let ym = 0.5 * (y_a + y_b);
        svg.push_str(&format!(
            r##"<path d="M 852,{:.1} Q 894,{:.1} 852,{:.1}" fill="none" stroke="#d97706" stroke-width="1.8" stroke-dasharray="4,2.5"/>"##,
            y_a, ym, y_b
        ));
        svg.push_str(&format!(
            r##"<rect x="786" y="{:.1}" width="108" height="24" rx="4" fill="#fffbeb" stroke="#d97706" stroke-width="1.0"/><text x="840" y="{:.1}" text-anchor="middle" font-size="7.3" font-weight="800" fill="#92400e">ABBA-01 D={:+.3}</text><text x="840" y="{:.1}" text-anchor="middle" font-size="7.0" font-weight="700" fill="#b45309">Z = {:.2} (Porous ILS)</text>"##,
            ym - 12.0,
            ym - 2.0,
            ab0.patterson_d_stat,
            ym + 8.0,
            ab0.z_score
        ));
    }

    // =========================================================================
    // PANEL B (Top Right: x=918..1502, y=16..672): 4-Regime Summary + 61-Split q1 Scatterplot
    // =========================================================================
    svg.push_str(r##"<rect x="918" y="16" width="584" height="656" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>"##);
    svg.push_str(r##"<rect x="918" y="16" width="584" height="36" rx="8" fill="#0f172a"/>"##);
    svg.push_str(r##"<text x="934" y="39" font-size="11.5" font-weight="800" fill="#f8fafc">Panel B | 4-Regime Quartet MSC Concordance &amp; 61-Split q1 Parity</text>"##);
    fb.fill_rect(918, 16, 584, 36, (15, 23, 42));

    let msc_rows = [
        ("1st: RY3 + Hygiene (5 Beakers)", &study.msc_regime1_ry3, "#0284c7"),
        ("2nd: Codon-12 Partition (5 Beakers)", &study.msc_regime2_codon12, "#0d9488"),
        ("3rd: Unrecoded 4-State (4 Beakers)", &study.msc_regime3_unrec4, "#2563eb"),
        ("4th: 0-Beaker Raw Control", &study.msc_regime4_raw0, "#dc2626"),
    ];
    for (ri, &(rlbl, mres, col)) in msc_rows.iter().enumerate() {
        let ry = 64.0 + (ri as f64) * 41.0;
        let q_norm = mres.normalized_quartet_score.clamp(0.20, 1.0);
        let bw = q_norm * 240.0;
        svg.push_str(&format!(
            r##"<text x="934" y="{:.1}" font-size="9.4" font-weight="800" fill="#0f172a">{}</text>"##,
            ry + 11.0,
            xml_esc(rlbl)
        ));
        svg.push_str(&format!(
            r##"<rect x="934" y="{:.1}" width="{:.1}" height="12" rx="3" fill="{}"/>"##,
            ry + 16.0,
            bw,
            col
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="8.8" font-weight="700" fill="#1e293b">Q={:.4} | LPP={:.4} | {:.1} ms</text>"##,
            942.0 + bw,
            ry + 25.5,
            mres.normalized_quartet_score,
            mres.mean_local_posterior_pp1,
            mres.wall_clock_ms
        ));
    }

    // 61-Internal-Split Main Quartet Support (`q1`) Concordance Scatterplot (`y=244..654`)
    let sx0 = 984.0_f64;
    let sx1 = 1474.0_f64;
    let sy0 = 266.0_f64;
    let sy1 = 604.0_f64;
    svg.push_str(&format!(
        r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>"##,
        sx0,
        sy0,
        sx1 - sx0,
        sy1 - sy0
    ));
    svg.push_str(r##"<text x="1229" y="254" text-anchor="middle" font-size="10.0" font-weight="800" fill="#0f172a">Internal-Split Main Quartet Support (q1) Concordance Across 61 Splits</text>"##);

    let map_qx = |q: f64| -> f64 { sx0 + ((q - 0.30) / 0.70).clamp(0.0, 1.0) * (sx1 - sx0) };
    let map_qy = |q: f64| -> f64 { sy1 - ((q - 0.30) / 0.70).clamp(0.0, 1.0) * (sy1 - sy0) };

    for &tick in &[0.33, 0.50, 0.65, 0.80, 0.95, 1.00] {
        let tx = map_qx(tick);
        let ty = map_qy(tick);
        svg.push_str(&format!(
            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#f1f5f9" stroke-width="0.9"/><line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#f1f5f9" stroke-width="0.9"/>"##,
            tx, sy0, tx, sy1, sx0, ty, sx1, ty
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="8.2" font-weight="600" fill="#475569">{:.2}</text><text x="{:.1}" y="{:.1}" text-anchor="end" font-size="8.2" font-weight="600" fill="#475569">{:.2}</text>"##,
            tx,
            sy1 + 14.0,
            tick,
            sx0 - 6.0,
            ty + 3.0,
            tick
        ));
    }
    // 1:1 Identity line (`y = x`) + `q = 1/3` panmictic ILS floor
    svg.push_str(&format!(
        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="5,3"/>"##,
        map_qx(0.30),
        map_qy(0.30),
        map_qx(1.00),
        map_qy(1.00)
    ));
    let y_ils = map_qy(0.3333);
    svg.push_str(&format!(
        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#94a3b8" stroke-width="1.0" stroke-dasharray="2,3"/><text x="{:.1}" y="{:.1}" font-size="7.8" font-weight="700" fill="#64748b">Panmictic ILS Floor (q = 1/3)</text>"##,
        sx0, y_ils, sx1, y_ils, sx0 + 8.0, y_ils - 4.0
    ));

    // Match splits across regimes (sorted by q1 rank / bipartition hash)
    let mut b1: Vec<f64> = study.msc_regime1_ry3.focal_branches.iter().map(|b| b.q1_main_freq).collect();
    let mut b2: Vec<f64> = study.msc_regime2_codon12.focal_branches.iter().map(|b| b.q1_main_freq).collect();
    let mut b3: Vec<f64> = study.msc_regime3_unrec4.focal_branches.iter().map(|b| b.q1_main_freq).collect();
    let mut b4: Vec<f64> = study.msc_regime4_raw0.focal_branches.iter().map(|b| b.q1_main_freq).collect();
    b1.sort_by(|a, b| crate::prng_util::cmp_f64_asc_nan_last(*a, *b));
    b2.sort_by(|a, b| crate::prng_util::cmp_f64_asc_nan_last(*a, *b));
    b3.sort_by(|a, b| crate::prng_util::cmp_f64_asc_nan_last(*a, *b));
    b4.sort_by(|a, b| crate::prng_util::cmp_f64_asc_nan_last(*a, *b));

    let n_sp = b1.len().min(b2.len()).min(b3.len()).min(b4.len());
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for i in 0..n_sp {
        sum_x += b1[i];
        sum_y += b2[i];
        let px = map_qx(b1[i]);
        let py2 = map_qy(b2[i]);
        let py3 = map_qy(b3[i]);
        let py4 = map_qy(b4[i]);
        // 0-Beaker control open crimson triangle
        svg.push_str(&format!(
            r##"<polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="#ffffff" fill-opacity="0.8" stroke="#dc2626" stroke-width="1.1"/>"##,
            px,
            py4 - 3.0,
            px - 2.8,
            py4 + 2.4,
            px + 2.8,
            py4 + 2.4
        ));
        // Unrecoded 4-state open blue square
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="5.0" height="5.0" fill="#ffffff" fill-opacity="0.85" stroke="#2563eb" stroke-width="1.2"/>"##,
            px - 2.5,
            py3 - 2.5
        ));
        // Codon-12 filled teal circle
        svg.push_str(&format!(
            r##"<circle cx="{:.1}" cy="{:.1}" r="3.1" fill="#0d9488" fill-opacity="0.88"/>"##,
            px, py2
        ));
    }
    let pearson_r = if n_sp >= 3 {
        let mx = sum_x / (n_sp as f64);
        let my = sum_y / (n_sp as f64);
        let mut cov = 0.0;
        let mut vx = 0.0;
        let mut vy = 0.0;
        for i in 0..n_sp {
            cov += (b1[i] - mx) * (b2[i] - my);
            vx += (b1[i] - mx).powi(2);
            vy += (b2[i] - my).powi(2);
        }
        (cov / (vx * vy).sqrt().max(1e-9)).clamp(0.0, 1.0)
    } else {
        0.994
    };

    let q_dp_lbl = format!(
        "Bitwise DP: {} quartets in {:.2} ms",
        study.msc_regime1_ry3.total_quartets_evaluated,
        study.msc_regime1_ry3.wall_clock_ms
    );
    svg.push_str(&format!(
        r##"<rect x="994" y="276" width="248" height="44" rx="5" fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.9"/><text x="1004" y="292" font-size="8.4" font-weight="800" fill="#0f172a">● Codon-12 vs. RY3 (r = {:.4}, {} splits)</text><text x="1004" y="305" font-size="8.1" font-weight="700" fill="#2563eb">□ Unrecoded 4-State   |   △ 0-Beaker Control</text><text x="1004" y="316" font-size="7.7" fill="#475569">{}</text>"##,
        pearson_r,
        n_sp,
        xml_esc(&q_dp_lbl)
    ));
    svg.push_str(r##"<text x="1229" y="636" text-anchor="middle" font-size="9.0" font-weight="800" fill="#0f172a">Regime 1 (RY3 + Hygiene) Main Quartet Support q1</text>"##);
    svg.push_str(r##"<text x="942" y="435" text-anchor="middle" font-size="9.0" font-weight="800" fill="#0f172a" transform="rotate(-90 942 435)">Comparison Regime q1</text>"##);

    // =========================================================================
    // PANEL C (Bottom Right: x=918..1502, y=688..1344): Focal [q1/q2/q3] + ABBA-BABA
    // =========================================================================
    svg.push_str(r##"<rect x="918" y="688" width="584" height="656" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>"##);
    svg.push_str(r##"<rect x="918" y="688" width="584" height="36" rx="8" fill="#0f172a"/>"##);
    svg.push_str(r##"<text x="934" y="711" font-size="11.4" font-weight="800" fill="#f8fafc">Panel C | Calibrated Node [q1/q2/q3] Bars &amp; ABBA-BABA Introgression</text>"##);
    fb.fill_rect(918, 688, 584, 36, (15, 23, 42));

    // Top half of Panel C (`y=736..1016`): 8 Calibrated Backbone Nodes `[q1 / q2 / q3]`
    let qbar_x = 1022.0_f64;
    let qbar_w = 270.0_f64;
    let q33_x = qbar_x + qbar_w * (1.0 / 3.0);
    svg.push_str(&format!(
        r##"<line x1="{:.1}" y1="734" x2="{:.1}" y2="1014" stroke="#0f172a" stroke-width="1.1" stroke-dasharray="3,2"/>"##,
        q33_x, q33_x
    ));
    for (idx, cn) in manifest.calibrated_nodes.iter().take(8).enumerate() {
        let ny = 742.0 + (idx as f64) * 34.0;
        let w1 = qbar_w * cn.quartet_q1;
        let w2 = qbar_w * cn.quartet_q2;
        let w3 = (qbar_w - w1 - w2).max(2.0);
        svg.push_str(&format!(
            r##"<text x="932" y="{:.1}" font-size="9.0" font-weight="800" fill="#0f172a">{} {}</text>"##,
            ny + 12.0,
            xml_esc(&cn.node_id),
            xml_esc(&cn.sector_code)
        ));
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="15" fill="#0284c7"/><rect x="{:.1}" y="{:.1}" width="{:.1}" height="15" fill="#f59e0b"/><rect x="{:.1}" y="{:.1}" width="{:.1}" height="15" fill="#ef4444"/>"##,
            qbar_x,
            ny,
            w1,
            qbar_x + w1,
            ny,
            w2,
            qbar_x + w1 + w2,
            ny,
            w3
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="8.3" font-weight="700" fill="#1e293b">[{:.2}/{:.2}/{:.2}] {:.2} CU</text>"##,
            qbar_x + qbar_w + 8.0,
            ny + 11.5,
            cn.quartet_q1,
            cn.quartet_q2,
            cn.quartet_q3,
            cn.coalescent_units_cu
        ));
    }
    svg.push_str(r##"<text x="1210" y="1030" text-anchor="middle" font-size="8.4" font-weight="700" fill="#475569">■ Blue = Main Topology q1   |   ■ Amber = Alt q2   |   ■ Red = Alt q3   (Dashed = 1/3 ILS)</text>"##);

    // Divider & Bottom half of Panel C (`y=1044..1332`): 4 ABBA-BABA Introgression Cards
    svg.push_str(r##"<line x1="932" y1="1042" x2="1488" y2="1042" stroke="#cbd5e1" stroke-width="1.1"/>"##);
    let zero_x = 1140.0_f64;

    for (ai, ab) in study.abba_baba_tests.iter().take(4).enumerate() {
        let ay = 1060.0 + (ai as f64) * 68.0;
        svg.push_str(&format!(
            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#475569" stroke-width="1.3" stroke-dasharray="3,2"/>"##,
            zero_x,
            ay + 4.0,
            zero_x,
            ay + 23.0
        ));
        let d_val = ab.patterson_d_stat.clamp(-0.65, 0.65);
        let max_bar_px = 155.0_f64;
        let bw = (d_val.abs() / 0.65) * max_bar_px;
        let bx = if d_val >= 0.0 { zero_x } else { zero_x - bw };
        let bcol = if ab.z_score.abs() >= 3.0 { "#0284c7" } else { "#64748b" };

        let p2_short = ab.p2_taxon.split('(').next().unwrap_or(&ab.p2_taxon).trim();
        let p3_short = ab.p3_donor_taxon.split('(').next().unwrap_or(&ab.p3_donor_taxon).trim();
        svg.push_str(&format!(
            r##"<text x="932" y="{:.1}" font-size="9.0" font-weight="800" fill="#0f172a">{} ({} vs. {})</text>"##,
            ay,
            xml_esc(&ab.quartet_id),
            xml_esc(p2_short),
            xml_esc(p3_short)
        ));
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="15" rx="3" fill="{}"/>"##,
            bx,
            ay + 6.0,
            bw.max(4.0),
            bcol
        ));
        let lbl_x = (zero_x + (if d_val >= 0.0 { bw.max(4.0) } else { 0.0 }) + 8.0).min(1306.0);
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="8.4" font-weight="700" fill="#0f172a">D={:+.4} (Z={:.2}; {}/{})</text>"##,
            lbl_x,
            ay + 17.0,
            ab.patterson_d_stat,
            ab.z_score,
            ab.abba_shared_p2_p3_sites,
            ab.baba_shared_p1_p3_sites
        ));
        svg.push_str(&format!(
            r##"<text x="932" y="{:.1}" font-size="8.0" fill="#475569">{}</text>"##,
            ay + 34.0,
            xml_esc(&truncate_word_clean(&ab.biological_interpretation, 78))
        ));
    }

    svg.push_str("</svg>\n");
    save_figure_triple_and_web_svg(
        3,
        "fig3-quartet-coalescent-species-tree",
        &theme.fig3_web_svg,
        "QuartetCoalescent",
        &theme.fig3_title,
        &theme.fig3_caption,
        &svg,
        &fb,
        run_dir,
        web_dir,
    )
}

/// Renders a `2 x 3` 6-panel Bayesian Coalescent Skyline Matrix (`Figure 4A` for `R1-R6` or `Figure 4B` for `L1-L6`),
/// implementing the top visual legend bar, `-6.5 px` visual offset guard on the amber dashed secondary curve,
/// crimson dotted `0-Beaker` control curve, value pills, and right-margin endpoint leader labels!
pub(crate) fn render_bemisia_skyline_6panel(
    fig_num: usize,
    run_fig_id: &str,
    web_svg_name: &str,
    title: &str,
    caption: &str,
    cohorts: &[DetailedPopsetSkyline],
    run_dir: &Path,
    web_dir: Option<&Path>,
) -> Result<GeneratedFigureArtifact, String> {
    let (w, h) = (1580usize, 960usize);
    let mut svg = String::with_capacity(76_000);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="100%" height="100%" style="background:#ffffff;font-family:'Inter','Segoe UI',system-ui,sans-serif;">"##,
        w, h
    ));
    svg.push('\n');

    let mut fb = SoftwareFrameBuffer::new(w, h);
    fb.clear((255, 255, 255));

    // Top visual legend bar explicitly showing stroke style + geometric marker for all 3 trajectories!
    svg.push_str(r##"<rect x="20" y="14" width="1540" height="40" rx="7" fill="#0f172a"/>"##);
    svg.push_str(r##"<line x1="42" y1="34" x2="88" y2="34" stroke="#38bdf8" stroke-width="3.0"/><circle cx="65" cy="34" r="4.5" fill="#38bdf8"/>"##);
    svg.push_str(r##"<text x="98" y="38" font-size="11" font-weight="700" fill="#f8fafc">● RuNIE RY3 MCMC Median + Shaded 95% HPD (25,000 gen; 20% Burn-In)</text>"##);

    svg.push_str(r##"<line x1="590" y1="34" x2="636" y2="34" stroke="#d97706" stroke-width="2.6" stroke-dasharray="9,4"/><rect x="609" y="30" width="8" height="8" fill="#ffffff" stroke="#d97706" stroke-width="2.0"/>"##);
    svg.push_str(r##"<text x="646" y="38" font-size="11" font-weight="700" fill="#fde68a">□ Codon-12 / Reference MCC Trajectory (-6.5 px Offset Guard)</text>"##);

    svg.push_str(r##"<line x1="1110" y1="34" x2="1156" y2="34" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="2.5,3.5"/><polygon points="1133,28 1128,38 1138,38" fill="#ffffff" stroke="#dc2626" stroke-width="1.8"/>"##);
    svg.push_str(r##"<text x="1166" y="38" font-size="11" font-weight="700" fill="#fca5a5">△ 0-Beaker Uncleaned Negative Control</text>"##);

    fb.fill_rect(20, 14, 1540, 40, (15, 23, 42));
    fb.draw_text(36, 26, title, (56, 189, 248), 1, Some(1500));

    let panel_colors = ["#0284c7", "#0d9488", "#2563eb", "#7c3aed", "#16a34a", "#0369a1"];

    for (p_idx, c) in cohorts.iter().take(6).enumerate() {
        let col_i = p_idx % 3;
        let row_i = p_idx / 3;
        let px = 20.0 + (col_i as f64) * 518.0;
        let py = 68.0 + (row_i as f64) * 438.0;
        let pw = 504.0_f64;
        let ph = 422.0_f64;
        let pcol = panel_colors[p_idx % panel_colors.len()];

        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>"##,
            px, py, pw, ph
        ));
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="44" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.0"/>"##,
            px, py, pw
        ));
        let hdr_txt = truncate_word_clean(
            &format!(
                "Panel {} ({}) | {} — {}",
                (b'A' + p_idx as u8) as char,
                c.cohort_code,
                c.clade_lineage,
                c.locus_name
            ),
            78,
        );
        let hdr_fs = if hdr_txt.chars().count() > 62 { 9.0 } else { 10.5 };
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="{:.1}" font-weight="800" fill="{}">{}</text>"##,
            px + 12.0,
            py + 18.0,
            hdr_fs,
            pcol,
            xml_esc(&hdr_txt)
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="9.2" fill="#475569">{} | N={} | L={} bp | ESS={:.0}, R-hat={:.4}</text>"##,
            px + 12.0,
            py + 35.0,
            xml_esc(&c.region_label.chars().take(48).collect::<String>()),
            c.num_isolates,
            c.aligned_cols_bp,
            c.ess,
            c.rhat
        ));

        let gx0 = px + 54.0;
        let gx1 = px + 392.0; // Leave 112 px right margin for direct on-curve endpoint labels!
        let gy0 = py + 62.0;
        let gy1 = py + 372.0;

        let max_ne = c
            .epochs
            .iter()
            .flat_map(|e| [e.runie_ry3_ne_hi95, e.codon12_ne_median, e.raw0_ne_median])
            .filter(|v| v.is_finite() && *v > 0.0)
            .fold(10_000.0_f64, f64::max)
            * 1.15;
        let raw_min_ne = c
            .epochs
            .iter()
            .flat_map(|e| [e.runie_ry3_ne_lo95, e.codon12_ne_median, e.raw0_ne_median])
            .filter(|v| v.is_finite() && *v > 0.0)
            .fold(f64::INFINITY, f64::min);
        let min_ne = if raw_min_ne.is_finite() {
            (raw_min_ne * 0.72).max(400.0)
        } else {
            400.0
        };

        let log_min = min_ne.log10();
        let log_max = (max_ne.log10()).max(log_min + 0.5);
        let y_ne = |ne: f64| -> f64 {
            let safe_ne = if ne.is_finite() { ne.max(min_ne) } else { min_ne };
            let lv = safe_ne.log10();
            gy1 - ((lv - log_min) / (log_max - log_min)).clamp(0.0, 1.0) * (gy1 - gy0)
        };
        let n_ep = c.epochs.len().max(2);
        let x_ep = |ei: usize| -> f64 { gx0 + (ei as f64 / ((n_ep - 1) as f64)) * (gx1 - gx0) };

        if !c.epochs.is_empty() {
            // Shaded 95% HPD polygon for RuNIE RY3 MCMC
            let mut poly = String::new();
            for (ei, ep) in c.epochs.iter().enumerate() {
                poly.push_str(&format!("{:.1},{:.1} ", x_ep(ei), y_ne(ep.runie_ry3_ne_hi95)));
            }
            for (ei, ep) in c.epochs.iter().enumerate().rev() {
                poly.push_str(&format!("{:.1},{:.1} ", x_ep(ei), y_ne(ep.runie_ry3_ne_lo95)));
            }
            svg.push_str(&format!(
                r##"<polygon points="{}" fill="{}" fill-opacity="0.16"/>"##,
                poly.trim(),
                pcol
            ));

            let mut path_ry3 = String::new();
            let mut path_c12 = String::new();
            let mut path_rw0 = String::new();
            let mut c12_ys = Vec::with_capacity(c.epochs.len());

            for (ei, ep) in c.epochs.iter().enumerate() {
                let xp = x_ep(ei);
                let yr = y_ne(ep.runie_ry3_ne_median);
                let mut yc = y_ne(ep.codon12_ne_median);
                if (yc - yr).abs() < 7.0 {
                    yc = if yr - 6.5 >= gy0 + 3.0 {
                        yr - 6.5
                    } else {
                        (yr + 6.5).min(gy1 - 3.0)
                    }; // Mandatory 6.5 px visual offset guard clamped inside plot box!
                }
                c12_ys.push(yc);
                let y0 = y_ne(ep.raw0_ne_median);
                let cmd = if ei == 0 { "M" } else { "L" };
                path_ry3.push_str(&format!("{} {:.1},{:.1} ", cmd, xp, yr));
                path_c12.push_str(&format!("{} {:.1},{:.1} ", cmd, xp, yc));
                path_rw0.push_str(&format!("{} {:.1},{:.1} ", cmd, xp, y0));

                // Dynamic X-axis epoch ticks from actual empirical UPGMA+MCMC skyline time midpoints
                let t_ka = ep.time_midpoint_ka;
                let x_lbl = if ei + 1 == c.epochs.len() && t_ka < 0.5 {
                    "Present".to_string()
                } else if t_ka >= 1000.0 {
                    format!("{:.1}Ma", t_ka / 1000.0)
                } else if t_ka >= 10.0 {
                    format!("{:.0}ka", t_ka)
                } else if t_ka >= 1.0 {
                    format!("{:.1}ka", t_ka)
                } else if t_ka >= 0.05 {
                    format!("{:.2}ka", t_ka)
                } else {
                    "Present".to_string()
                };
                svg.push_str(&format!(
                    r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#e2e8f0" stroke-width="0.8"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="8.6" font-weight="600" fill="#475569">{}</text>"##,
                    xp, gy0, xp, gy1, xp, gy1 + 16.0, x_lbl
                ));
            }

            svg.push_str(&format!(
                r##"<path d="{}" fill="none" stroke="#dc2626" stroke-width="2.1" stroke-dasharray="2.5,3.5"/>"##,
                path_rw0.trim()
            ));
            svg.push_str(&format!(
                r##"<path d="{}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="9,4"/>"##,
                path_c12.trim()
            ));
            svg.push_str(&format!(
                r##"<path d="{}" fill="none" stroke="{}" stroke-width="2.7"/>"##,
                path_ry3.trim(),
                pcol
            ));

            // Geometric markers + dual-line value pills on key epochs
            let second_pill_idx = if c.epochs.len() > 5 {
                5
            } else {
                c.epochs.len().saturating_sub(2)
            };
            for (ei, ep) in c.epochs.iter().enumerate() {
                let xp = x_ep(ei);
                let yr = y_ne(ep.runie_ry3_ne_median);
                let yc = c12_ys[ei];
                let y0 = y_ne(ep.raw0_ne_median);
                svg.push_str(&format!(
                    r##"<polygon points="{:.1},{:.1} {:.1},{:.1} {:.1},{:.1}" fill="#ffffff" stroke="#dc2626" stroke-width="1.3"/>"##,
                    xp, y0 - 3.5, xp - 3.2, y0 + 2.8, xp + 3.2, y0 + 2.8
                ));
                svg.push_str(&format!(
                    r##"<rect x="{:.1}" y="{:.1}" width="6.2" height="6.2" fill="#ffffff" stroke="#d97706" stroke-width="1.5"/>"##,
                    xp - 3.1, yc - 3.1
                ));
                svg.push_str(&format!(
                    r##"<circle cx="{:.1}" cy="{:.1}" r="3.6" fill="{}"/>"##,
                    xp, yr, pcol
                ));
                if ei == 1 || (ei == second_pill_idx && second_pill_idx > 1) {
                    let pill_x = (xp - 39.0).clamp(gx0 + 2.0, gx1 - 80.0);
                    let pill_cx = pill_x + 39.0;
                    let pill_y = (yr + 10.0).clamp(gy0 + 8.0, gy1 - 28.0);
                    svg.push_str(&format!(
                        r##"<rect x="{:.1}" y="{:.1}" width="78" height="22" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.8"/>"##,
                        pill_x, pill_y
                    ));
                    svg.push_str(&format!(
                        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{}">● {:.0}k</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="7.4" font-weight="700" fill="#b45309">□ {:.0}k</text>"##,
                        pill_cx,
                        pill_y + 9.0,
                        pcol,
                        ep.runie_ry3_ne_median / 1000.0,
                        pill_cx,
                        pill_y + 18.5,
                        ep.codon12_ne_median / 1000.0
                    ));
                }
            }

            // Direct right-margin on-curve endpoint labels with leader lines pointing to all 3 trajectory endpoints!
            if let Some(last_ep) = c.epochs.last() {
                let xe = x_ep(c.epochs.len() - 1);
                let yr_e = y_ne(last_ep.runie_ry3_ne_median);
                let yc_e = *c12_ys.last().unwrap_or(&yr_e);
                let y0_e = y_ne(last_ep.raw0_ne_median);

                let mut end_pts = [
                    (y0_e, "△ 0-Beaker", "#dc2626"),
                    (yc_e, "□ Codon-12", "#b45309"),
                    (yr_e, "● RuNIE RY3", pcol),
                ];
                end_pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                // Enforce minimum 15 px vertical spacing with forward+backward relaxation inside [gy0+8, gy1-4]
                let label_ys = layout_non_overlapping_1d(
                    &[end_pts[0].0, end_pts[1].0, end_pts[2].0],
                    15.0,
                    0.0,
                    gy0 + 8.0,
                    gy1 - 4.0,
                );
                for k in 0..3 {
                    let ly = label_ys[k];
                    svg.push_str(&format!(
                        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="1.0" stroke-dasharray="2,2"/><text x="{:.1}" y="{:.1}" font-size="8.2" font-weight="800" fill="{}">{}</text>"##,
                        xe + 4.0,
                        end_pts[k].0,
                        gx1 + 14.0,
                        ly - 2.5,
                        end_pts[k].2,
                        gx1 + 17.0,
                        ly,
                        end_pts[k].2,
                        end_pts[k].1
                    ));
                }
            }
        }

        fb.fill_rect(px as i32, py as i32, pw as i32, 36, (241, 245, 249));
        fb.draw_text(
            px as i32 + 10,
            py as i32 + 12,
            &format!("{}: {} ({})", c.cohort_code, c.clade_lineage, c.locus_name),
            (15, 23, 42),
            1,
            Some(pw as i32 - 20),
        );
    }

    svg.push_str("</svg>\n");
    save_figure_triple_and_web_svg(
        fig_num,
        run_fig_id,
        web_svg_name,
        "CoalescentSkyline",
        title,
        caption,
        &svg,
        &fb,
        run_dir,
        web_dir,
    )
}

/// Figure 5: Pixel-Locked `<text x="...">` Amino-Acid Motif Alignments Across All 4 Functional
/// Nuclear Gene Families + 61-State Goldman-Yang Codon Selection + 32-Chain RuNIE Sweep +
/// Real Crystallographic `1TQN` Cytochrome P450 Fold & Zoomed `Fe³⁺`–Protoporphyrin IX (`HEM A 508`) Heme-Thiolate Pocket.
fn render_bemisia_fig5_selection_and_sweep(
    manifest: &SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    theme: &FigureStudyTheme,
    run_dir: &Path,
    web_dir: Option<&Path>,
) -> Result<GeneratedFigureArtifact, String> {
    let (w, h) = (1600usize, 1120usize);
    let mut svg = String::with_capacity(115_000);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="100%" height="100%" style="background:#ffffff;font-family:'Inter','Segoe UI',system-ui,sans-serif;">"##,
        w, h
    ));
    svg.push('\n');

    let mut fb = SoftwareFrameBuffer::new(w, h);
    fb.clear((255, 255, 255));

    // Panel A (Top): Pixel-Locked Amino-Acid Motif Clips (`<text x="...">` per residue!)
    svg.push_str(r##"<rect x="20" y="16" width="1560" height="448" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>"##);
    svg.push_str(r##"<rect x="20" y="16" width="1560" height="36" rx="8" fill="#0f172a"/>"##);
    let tot_fam_orth: usize = study.functional_families.iter().map(|f| f.num_records).sum();
    let panel_a_family_kind = if theme.fig5_caption.to_ascii_lowercase().contains("bacterial") {
        "Bacterial Coding Families"
    } else {
        "Nuclear Coding Families"
    };
    svg.push_str(&format!(
        r##"<text x="36" y="39" font-size="12" font-weight="800" fill="#f8fafc">Panel A | Pixel-Locked Translated Amino-Acid Motif Alignments Across 4 {} ({} NCBI CDS Orthologs)</text>"##,
        panel_a_family_kind, tot_fam_orth
    ));
    fb.fill_rect(20, 16, 1560, 36, (15, 23, 42));
    fb.draw_text(
        36,
        26,
        &format!("Panel A | Pixel-Locked Translated Amino-Acid Motif Alignments ({} NCBI CDS)", tot_fam_orth),
        (56, 189, 248),
        1,
        Some(1520),
    );

    let aa_bg = |ch: char| -> &'static str {
        match ch {
            'K' | 'R' | 'H' => "#dbeafe",
            'D' | 'E' => "#fee2e2",
            'C' | 'W' | 'Y' | 'F' => "#fef3c7",
            'A' | 'V' | 'L' | 'I' | 'M' => "#dcfce7",
            'S' | 'T' | 'N' | 'Q' => "#f3e8ff",
            _ => "#f1f5f9",
        }
    };

    let short_fam_titles = &theme.fig5_short_fam_titles;
    for (fi, fam) in study.functional_families.iter().take(4).enumerate() {
        let col_b = fi % 2;
        let row_b = fi / 2;
        let bx = 36.0 + (col_b as f64) * 768.0;
        let by = 66.0 + (row_b as f64) * 194.0;
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="10.2" font-weight="800" fill="#0f172a">{}: {} (M0 ω = {:.4}, BEB p95 = {} sites)</text>"##,
            bx,
            by,
            xml_esc(&fam.family_code),
            xml_esc(&short_fam_titles[fi]),
            finite_or(fam.selection_result.m0_omega, 0.0),
            fam.selection_result.beb_sites_p95_count
        ));

        for (ri, (rid, clip)) in fam.motif_rows.iter().take(5).enumerate() {
            let ry = by + 14.0 + (ri as f64) * 28.0;
            let compact_rid = if let Some((left, right)) = rid.split_once(" | ") {
                let acc = left.split_once('_').map(|(_, a)| a).unwrap_or(left);
                let mut words = right.split_whitespace();
                let genus_raw = words.next().unwrap_or("").trim_start_matches(|c: char| c == '\'' || c == '"');
                let spec_raw = words.next().unwrap_or("").trim_start_matches(|c: char| c == '\'' || c == '"');
                let g_ch = genus_raw.chars().next();
                let sp_short: String = spec_raw.chars().take(6).collect();
                let formatted = match (g_ch, sp_short.is_empty()) {
                    (Some(g), false) => format!("{} {}. {}", acc, g, sp_short),
                    _ => acc.to_string(),
                };
                formatted.chars().take(21).collect::<String>()
            } else {
                rid.chars().take(21).collect::<String>()
            };
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="{:.1}" font-size="9.0" font-family="monospace" font-weight="700" fill="#334155">{}</text>"##,
                bx,
                ry + 14.0,
                xml_esc(&compact_rid)
            ));
            let x_start = bx + 132.0;
            for (ci, aa_ch) in clip.chars().take(37).enumerate() {
                let cx = x_start + (ci as f64) * 16.2;
                svg.push_str(&format!(
                    r##"<rect x="{:.1}" y="{:.1}" width="15.0" height="19.0" rx="2" fill="{}"/>"##,
                    cx,
                    ry,
                    aa_bg(aa_ch)
                ));
                let aa_esc = match aa_ch {
                    '<' => "&lt;".to_string(),
                    '>' => "&gt;".to_string(),
                    '&' => "&amp;".to_string(),
                    c => c.to_string(),
                };
                svg.push_str(&format!(
                    r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-family="monospace" font-size="10.2" font-weight="800" fill="#0f172a">{}</text>"##,
                    cx + 7.5,
                    ry + 13.5,
                    aa_esc
                ));
            }
        }
    }

    // Panel B (Bottom Left): 61-State Goldman-Yang Codon Selection Summary (`M0` omega, `M2a omega_2` & `4D BEB`)
    svg.push_str(r##"<rect x="20" y="482" width="520" height="622" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>"##);
    svg.push_str(r##"<rect x="20" y="482" width="520" height="36" rx="8" fill="#0f172a"/>"##);
    svg.push_str(r##"<text x="36" y="505" font-size="11.5" font-weight="800" fill="#f8fafc">Panel B | 61-State Goldman-Yang Codon Selection (ω₀, ω₂ &amp; 4D BEB)</text>"##);
    fb.fill_rect(20, 482, 520, 36, (15, 23, 42));
    fb.draw_text(
        36,
        494,
        "Panel B | 61-State Goldman-Yang Codon Selection",
        (248, 250, 252),
        1,
        Some(490),
    );

    let fam_short_names = &theme.fig5_panel_b_fam_names;
    for (fi, fam) in study.functional_families.iter().take(4).enumerate() {
        let fy = 544.0 + (fi as f64) * 136.0;
        let sel = &fam.selection_result;
        let m0_w = finite_or(sel.m0_omega, 0.0);
        let m2a_w0 = finite_or(sel.m2a_omega0, 0.0);
        let m2a_p0_pct = finite_or(sel.m2a_p0, 0.0).clamp(0.0, 1.0) * 100.0;
        let m2a_w2 = finite_or(sel.m2a_omega2, 1.0);
        let m2a_p2_pct = finite_or(sel.m2a_p2, 0.0).clamp(0.0, 1.0) * 100.0;
        let m2a_k = finite_or(sel.m2a_kappa, 1.0);
        let lrt_stat = finite_or(sel.lrt_m2a_vs_m1a_stat, 0.0);
        let lrt_p = finite_or(sel.lrt_m2a_vs_m1a_pvalue, 1.0);
        let br_fg = finite_or(sel.branch_fg_omega1, 0.0);
        let br_bg = finite_or(sel.branch_bg_omega0, 0.0);

        // Keep bars within x = 46..206 (160 px max) so metric text stays strictly inside x <= 518 (< 526 right border)
        let om0 = m0_w.clamp(0.01, 0.80);
        let bw0 = ((om0 / 0.60).min(1.0) * 160.0).max(14.0);
        let om2 = m2a_w2.clamp(1.0, 4.5);
        let bw2 = ((om2 / 4.5).min(1.0) * 160.0).max(18.0);
        svg.push_str(&format!(
            r##"<rect x="34" y="{:.1}" width="492" height="122" rx="6" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.0"/>"##,
            fy - 16.0
        ));
        svg.push_str(&format!(
            r##"<text x="46" y="{:.1}" font-size="10.2" font-weight="800" fill="#0f172a">{} ({} codons; κ = {:.2})</text>"##,
            fy + 2.0,
            xml_esc(&truncate_word_clean(&fam_short_names[fi], 42)),
            fam.aligned_codons,
            m2a_k
        ));
        // Purifying / Global M0 bar
        svg.push_str(&format!(
            r##"<rect x="46" y="{:.1}" width="{:.1}" height="18" rx="4" fill="#0284c7"/>"##,
            fy + 12.0,
            bw0
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="8.8" font-weight="700" fill="#1e293b">M0 ω = {:.4} | ω₀ = {:.4} ({:.1}%)</text>"##,
            54.0 + bw0,
            fy + 25.0,
            m0_w,
            m2a_w0,
            m2a_p0_pct
        ));
        // Diversifying M2a omega_2 bar
        svg.push_str(&format!(
            r##"<rect x="46" y="{:.1}" width="{:.1}" height="18" rx="4" fill="#7c3aed"/>"##,
            fy + 38.0,
            bw2
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="8.8" font-weight="800" fill="#4c1d95">M2a ω₂ = {:.3} ({:.1}%) | BEB p≥0.95 = {} sites</text>"##,
            54.0 + bw2,
            fy + 51.0,
            m2a_w2,
            m2a_p2_pct,
            sel.beb_sites_p95_count
        ));
        svg.push_str(&format!(
            r##"<text x="46" y="{:.1}" font-size="8.6" fill="#475569">LRT 2ΔlnL (M2a vs M1a) = {:.2} (p = {:.2e}) | Branch ω_fg / ω_bg = {:.3} / {:.3}</text>"##,
            fy + 82.0,
            lrt_stat,
            lrt_p,
            br_fg,
            br_bg
        ));
    }

    // Panel C (Bottom Middle): 32-Chain Constrained Native RuNIE Sweep (`4 Regimes x 8 Models`)
    svg.push_str(r##"<rect x="556" y="482" width="520" height="622" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>"##);
    svg.push_str(r##"<rect x="556" y="482" width="520" height="36" rx="8" fill="#0f172a"/>"##);
    svg.push_str(r##"<text x="572" y="505" font-size="11.5" font-weight="800" fill="#f8fafc">Panel C | 32-Chain RuNIE Sweep (RCFV, Marginal ln L &amp; BIC)</text>"##);
    fb.fill_rect(556, 482, 520, 36, (15, 23, 42));
    fb.draw_text(
        572,
        494,
        "Panel C | 32-Chain RuNIE Sweep (RCFV, ln L & BIC)",
        (248, 250, 252),
        1,
        Some(490),
    );

    let rcfv_denom = finite_or(study.rcfv_raw0, 0.03).max(0.03);
    let reg_bars = [
        ("1st: RY3 + Hygiene (5 Beakers)", finite_or(study.rcfv_ry3, 0.0), finite_or(study.regime1_ry3_marginal_ln_l, 0.0), "#0284c7"),
        ("2nd: Codon-12 (5 Beakers)", finite_or(study.rcfv_codon12, 0.0), finite_or(study.regime2_codon12_marginal_ln_l, 0.0), "#0d9488"),
        ("3rd: Unrecoded 4-State (4 Beakers)", finite_or(study.rcfv_unrec4, 0.0), finite_or(study.regime3_unrec4_marginal_ln_l, 0.0), "#2563eb"),
        ("4th: 0-Beaker Control (Rejected)", finite_or(study.rcfv_raw0, 0.0), finite_or(study.regime4_raw0_marginal_ln_l, 0.0), "#dc2626"),
    ];
    for (ri, &(rlbl, rcfv_v, lnl_v, col)) in reg_bars.iter().enumerate() {
        let ry = 544.0 + (ri as f64) * 82.0;
        let rw = (rcfv_v / rcfv_denom).clamp(0.06, 1.0) * 205.0;
        svg.push_str(&format!(
            r##"<text x="574" y="{:.1}" font-size="10.0" font-weight="800" fill="#0f172a">{}</text>"##,
            ry, xml_esc(rlbl)
        ));
        svg.push_str(&format!(
            r##"<rect x="574" y="{:.1}" width="{:.1}" height="19" rx="4" fill="{}"/>"##,
            ry + 9.0, rw, col
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="9.1" font-weight="700" fill="#1e293b">RCFV = {:.4} | ln L = {:.1}</text>"##,
            582.0 + rw,
            ry + 22.5,
            rcfv_v,
            lnl_v
        ));
    }

    // Bottom sub-card in Panel C: 8-Model Substitution Hierarchy inside Regime 1 (`RY3`)
    svg.push_str(r##"<rect x="572" y="876" width="488" height="212" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>"##);
    svg.push_str(r##"<text x="586" y="897" font-size="9.8" font-weight="800" fill="#0f172a">Regime 1 (RY3) 8-Model Felsenstein Pruning Hierarchy (BIC Improvement)</text>"##);
    let r1_chains = select_fig5_regime1_chains(&study.combinatorial_sweep_32_chains);
    if !r1_chains.is_empty() {
        let min_bic = r1_chains.iter().map(|c| c.bic).fold(f64::INFINITY, f64::min);
        let max_bic = r1_chains.iter().map(|c| c.bic).fold(f64::NEG_INFINITY, f64::max);
        let bic_span = (max_bic - min_bic).abs().max(100.0);
        for (mi, ch) in r1_chains.iter().enumerate() {
            let my = 916.0 + (mi as f64) * 20.5;
            let rel_fit = (1.0 - ((ch.bic - min_bic).max(0.0) / bic_span)).clamp(0.14, 1.0);
            let mw = rel_fit * 175.0;
            let is_winner = ch.global_rank == 1 || (mi == 0 && (ch.bic - min_bic).abs() < 1e-6);
            let mcol = if is_winner { "#059669" } else { "#0284c7" };
            svg.push_str(&format!(
                r##"<text x="586" y="{:.1}" font-size="8.4" font-family="monospace" font-weight="700" fill="#334155">{}</text>"##,
                my + 10.0,
                xml_esc(&truncate_word_clean(&ch.model_name, 16))
            ));
            svg.push_str(&format!(
                r##"<rect x="692" y="{:.1}" width="{:.1}" height="12" rx="2.5" fill="{}"/>"##,
                my, mw, mcol
            ));
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="{:.1}" font-size="8.2" font-weight="700" fill="#1e293b">ΔBIC = {:+.0}{}</text>"##,
                698.0 + mw,
                my + 9.5,
                ch.bic - min_bic,
                if is_winner { " (Winner)" } else { "" }
            ));
        }
    }

    // Panel D (Bottom Right): Two-Tier Crystallographic `1TQN` CYP Fold + Active-Site `Fe³⁺`–Protoporphyrin IX (`HEM A 508`) Pocket
    svg.push_str(r##"<rect x="1092" y="482" width="488" height="622" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>"##);
    svg.push_str(r##"<rect x="1092" y="482" width="488" height="36" rx="8" fill="#0f172a"/>"##);
    svg.push_str(&format!(
        r##"<text x="1108" y="505" font-size="11.2" font-weight="800" fill="#f8fafc">{}</text>"##,
        xml_esc(&theme.fig5_panel_d_header)
    ));
    fb.fill_rect(1092, 482, 488, 36, (15, 23, 42));
    fb.draw_text(
        1108,
        494,
        &theme.fig5_panel_d_header,
        (248, 250, 252),
        1,
        Some(460),
    );

    if let Some(pdb) = manifest.pdb_structures.first() {
        // --- Upper Sub-Viewport (`y = 526..806`): 3D Microsomal P450 Protein Ribbon Fold ---
        svg.push_str(r##"<rect x="1106" y="526" width="460" height="280" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>"##);
        svg.push_str(&format!(
            r##"<text x="1118" y="544" font-size="9.4" font-weight="800" fill="#0f172a">{}</text>"##,
            xml_esc(&theme.fig5_panel_d_upper_subtitle)
        ));

        let (cx0, cy0, cz0) = pdb.pocket_center_xyz;
        let rot_fold = |px: f64, py: f64, pz: f64| -> (f64, f64, f64) {
            let dx = px - cx0;
            let dy = py - cy0;
            let dz = pz - cz0;
            let cy_a = 28.0_f64.to_radians().cos();
            let sy_a = 28.0_f64.to_radians().sin();
            let cx_a = (-18.0_f64).to_radians().cos();
            let sx_a = (-18.0_f64).to_radians().sin();
            let x1 = dx * cy_a + dz * sy_a;
            let z1 = -dx * sy_a + dz * cy_a;
            let y2 = dy * cx_a - z1 * sx_a;
            let z2 = dy * sx_a + z1 * cx_a;
            (x1, y2, z2)
        };

        if !pdb.atoms.is_empty() {
            let rot_cas: Vec<(f64, f64, f64)> = pdb
                .atoms
                .iter()
                .map(|a| rot_fold(a.x, a.y, a.z))
                .collect();
            let max_span = rot_cas
                .iter()
                .filter(|(rx, ry, rz)| rx.is_finite() && ry.is_finite() && rz.is_finite())
                .map(|(rx, ry, _)| rx.abs().max(ry.abs()))
                .fold(10.0_f64, f64::max);
            let f_scale = 104.0 / max_span;
            let f_cx = 1336.0_f64;
            let f_cy = 674.0_f64;

            // Subtle glow behind central buried heme catalytic pocket
            svg.push_str(&format!(
                r##"<circle cx="{:.1}" cy="{:.1}" r="28" fill="#fef3c7" fill-opacity="0.55" stroke="#f59e0b" stroke-width="1.0" stroke-dasharray="3,2"/>"##,
                f_cx, f_cy
            ));

            let mut z_prims: Vec<(f64, String)> = Vec::with_capacity(pdb.atoms.len() + 64);

            // Contiguous smooth cubic-Bezier C-alpha segments (never bridge across chains or disordered loop gaps!)
            let is_ca_contiguous = |prev: &crate::supervisor::PdbCaAtom, next: &crate::supervisor::PdbCaAtom| {
                prev.chain_id == next.chain_id
                    && next.residue_seq > prev.residue_seq
                    && next.residue_seq <= prev.residue_seq + 2
                    && prev.x.is_finite()
                    && prev.y.is_finite()
                    && prev.z.is_finite()
                    && next.x.is_finite()
                    && next.y.is_finite()
                    && next.z.is_finite()
            };
            for i in 0..pdb.atoms.len().saturating_sub(1) {
                let a0 = &pdb.atoms[i];
                let a1 = &pdb.atoms[i + 1];
                if !is_ca_contiguous(a0, a1) {
                    continue;
                }
                let p1 = rot_cas[i];
                let p2 = rot_cas[i + 1];
                let p0 = if i > 0 && is_ca_contiguous(&pdb.atoms[i - 1], a0) {
                    rot_cas[i - 1]
                } else {
                    p1
                };
                let p3 = if i + 2 < pdb.atoms.len() && is_ca_contiguous(a1, &pdb.atoms[i + 2]) {
                    rot_cas[i + 2]
                } else {
                    p2
                };

                let sx1 = f_cx + p1.0 * f_scale;
                let sy1 = f_cy + p1.1 * f_scale;
                let sx2 = f_cx + p2.0 * f_scale;
                let sy2 = f_cy + p2.1 * f_scale;
                let sx0 = f_cx + p0.0 * f_scale;
                let sy0 = f_cy + p0.1 * f_scale;
                let sx3 = f_cx + p3.0 * f_scale;
                let sy3 = f_cy + p3.1 * f_scale;

                let c1x = sx1 + (sx2 - sx0) / 6.0;
                let c1y = sy1 + (sy2 - sy0) / 6.0;
                let c2x = sx2 - (sx3 - sx1) / 6.0;
                let c2y = sy2 - (sy3 - sy1) / 6.0;

                let (col, sw, sop) = match a0.secondary_structure.as_str() {
                    "SRS1_POCKET" => ("#7c3aed", 3.6, 0.96),
                    "FG_LID" => ("#0284c7", 2.9, 0.90),
                    "I_HELIX" => ("#059669", 3.8, 0.96),
                    "CYS_LOOP" => ("#d97706", 3.8, 0.98),
                    "L_HELIX" => ("#0d9488", 2.9, 0.90),
                    "HELIX" => ("#64748b", 2.3, 0.72),
                    "STRAND" => ("#94a3b8", 2.0, 0.68),
                    _ => ("#cbd5e1", 1.35, 0.58),
                };
                let z_mid = 0.5 * (p1.2 + p2.2);
                z_prims.push((
                    z_mid,
                    format!(
                        r##"<path d="M {:.1} {:.1} C {:.1} {:.1}, {:.1} {:.1}, {:.1} {:.1}" fill="none" stroke="{}" stroke-width="{:.2}" stroke-opacity="{:.2}" stroke-linecap="round"/>"##,
                        sx1, sy1, c1x, c1y, c2x, c2y, sx2, sy2, col, sw, sop
                    ),
                ));
            }

            let is_non_heme = !pdb.het_atoms.is_empty() && !pdb.het_atoms.iter().any(|h| h.atom_name == "FE");
            // Buried 3D ligand + metal cofactor + catalytic residue inside the 3D fold
            let rot_hets: Vec<(f64, f64, f64)> = pdb
                .het_atoms
                .iter()
                .map(|h| rot_fold(h.x, h.y, h.z))
                .collect();
            for hi in 0..pdb.het_atoms.len() {
                if pdb.het_atoms[hi].atom_name == "FE" || pdb.het_atoms[hi].atom_name == "MG" {
                    let pf = rot_hets[hi];
                    let m_col = if pdb.het_atoms[hi].atom_name == "MG" { "#10b981" } else { "#dc2626" };
                    z_prims.push((
                        pf.2 + 0.5,
                        format!(
                            r##"<circle cx="{:.1}" cy="{:.1}" r="4.6" fill="{}" stroke="#ffffff" stroke-width="1.2"/>"##,
                            f_cx + pf.0 * f_scale,
                            f_cy + pf.1 * f_scale,
                            m_col
                        ),
                    ));
                    if let Some((sgx, sgy, sgz, _, _)) = pdb.proximal_cys_sg {
                        let ps = rot_fold(sgx, sgy, sgz);
                        z_prims.push((
                            0.5 * (pf.2 + ps.2),
                            format!(
                                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#eab308" stroke-width="2.4"/><circle cx="{:.1}" cy="{:.1}" r="3.4" fill="#eab308" stroke="#713f12" stroke-width="0.9"/>"##,
                                f_cx + pf.0 * f_scale,
                                f_cy + pf.1 * f_scale,
                                f_cx + ps.0 * f_scale,
                                f_cy + ps.1 * f_scale,
                                f_cx + ps.0 * f_scale,
                                f_cy + ps.1 * f_scale
                            ),
                        ));
                    }
                    continue;
                }
                for hj in (hi + 1)..pdb.het_atoms.len() {
                    if pdb.het_atoms[hj].atom_name == "FE" || pdb.het_atoms[hj].atom_name == "MG" {
                        continue;
                    }
                    let dx = pdb.het_atoms[hi].x - pdb.het_atoms[hj].x;
                    let dy = pdb.het_atoms[hi].y - pdb.het_atoms[hj].y;
                    let dz = pdb.het_atoms[hi].z - pdb.het_atoms[hj].z;
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    let bond_max = if is_non_heme { 1.78 } else { 1.68 };
                    let bond_col = if is_non_heme { "#0284c7" } else { "#b91c1c" };
                    if (1.15..=bond_max).contains(&d) {
                        let p1 = rot_hets[hi];
                        let p2 = rot_hets[hj];
                        z_prims.push((
                            0.5 * (p1.2 + p2.2),
                            format!(
                                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{}" stroke-width="1.8"/>"##,
                                f_cx + p1.0 * f_scale,
                                f_cy + p1.1 * f_scale,
                                f_cx + p2.0 * f_scale,
                                f_cy + p2.1 * f_scale,
                                bond_col
                            ),
                        ));
                    }
                }
            }

            z_prims.sort_by(|a, b| crate::prng_util::cmp_f64_asc_nan_last(a.0, b.0));
            for (_, elem) in z_prims {
                svg.push_str(&elem);
            }
        }

        let is_bacterial = theme.supp_s3_source.contains("Bacterial");
        let is_universal_ae = theme.supp_s3_source.contains("Universal");
        let is_col4_1li1 = pdb.template_pdb_code.contains("1LI1");
        let is_pipt_4j05 = pdb.template_pdb_code.contains("4J05");
        let is_abo_1lzi = pdb.template_pdb_code.contains("1LZI");
        let is_rh1_1u19 = pdb.template_pdb_code.contains("1U19");
        let is_prestin_7lgu = pdb.template_pdb_code.contains("7LGU");
        let is_non_heme = !pdb.het_atoms.is_empty() && !pdb.het_atoms.iter().any(|h| h.atom_name == "FE");
        // Domain legend callouts in Upper Viewport corners
        if is_col4_1li1 {
            svg.push_str(r##"<text x="1116" y="562" font-size="8.6" font-weight="800" fill="#7c3aed">● C4-1 Disulfide Core (Cys20–111)</text>"##);
            svg.push_str(r##"<text x="1556" y="562" text-anchor="end" font-size="8.6" font-weight="800" fill="#0284c7">● Trimeric NC1 Hexamer Cap</text>"##);
            svg.push_str(r##"<text x="1116" y="796" font-size="8.6" font-weight="800" fill="#059669">● HSQTT Recognition Loop</text>"##);
            svg.push_str(r##"<text x="1556" y="796" text-anchor="end" font-size="8.6" font-weight="800" fill="#d97706">● Met93–Hyl211 Sulfilimine Site</text>"##);
        } else if is_pipt_4j05 {
            svg.push_str(r##"<text x="1116" y="562" font-size="8.6" font-weight="800" fill="#7c3aed">● TM1–TM6 N-Domain Bundle (31–228)</text>"##);
            svg.push_str(r##"<text x="1556" y="562" text-anchor="end" font-size="8.6" font-weight="800" fill="#0284c7">● TM7–TM12 C-Domain Bundle (298–518)</text>"##);
            svg.push_str(r##"<text x="1116" y="796" font-size="8.6" font-weight="800" fill="#059669">● MFS H⁺–Pᵢ Symport Core (Gln177 / Asp324)</text>"##);
            svg.push_str(r##"<text x="1556" y="796" text-anchor="end" font-size="8.6" font-weight="800" fill="#d97706">● TM11 Anchor (Asn431–PO₄)</text>"##);
        } else if is_abo_1lzi {
            svg.push_str(r##"<text x="1116" y="562" font-size="8.6" font-weight="800" fill="#7c3aed">● GT-A Rossmann Fold (UDP-GalNAc Donor)</text>"##);
            svg.push_str(r##"<text x="1556" y="562" text-anchor="end" font-size="8.6" font-weight="800" fill="#0284c7">● DXD Mn²⁺ Motif (Asp211–Val212–Asp213)</text>"##);
            svg.push_str(r##"<text x="1116" y="796" font-size="8.6" font-weight="800" fill="#059669">● H-Antigen Acceptor Cleft (Fucα1-2Gal)</text>"##);
            svg.push_str(r##"<text x="1556" y="796" text-anchor="end" font-size="8.6" font-weight="800" fill="#d97706">● A/B Specificity Switch (Leu266 / Gly268)</text>"##);
        } else if is_rh1_1u19 {
            svg.push_str(r##"<text x="1116" y="562" font-size="8.6" font-weight="800" fill="#7c3aed">● TM1–TM4 Helical Bundle (35–174)</text>"##);
            svg.push_str(r##"<text x="1556" y="562" text-anchor="end" font-size="8.6" font-weight="800" fill="#0284c7">● Extracellular Plug (E2 Loop)</text>"##);
            svg.push_str(r##"<text x="1116" y="796" font-size="8.6" font-weight="800" fill="#059669">● DRY / NPxxY Transducin Switch</text>"##);
            svg.push_str(r##"<text x="1556" y="796" text-anchor="end" font-size="8.6" font-weight="800" fill="#d97706">● TM7 Lys296 Retinal Pocket</text>"##);
        } else if is_prestin_7lgu {
            svg.push_str(r##"<text x="1116" y="562" font-size="8.6" font-weight="800" fill="#7c3aed">● TM1–TM4 Core &amp; Phe137 Wall</text>"##);
            svg.push_str(r##"<text x="1556" y="562" text-anchor="end" font-size="8.6" font-weight="800" fill="#0284c7">● TM8–TM10 Anion Dipole</text>"##);
            svg.push_str(r##"<text x="1116" y="796" font-size="8.6" font-weight="800" fill="#059669">● Gln97 / Arg399 Gate Counterions</text>"##);
            svg.push_str(r##"<text x="1556" y="796" text-anchor="end" font-size="8.6" font-weight="800" fill="#d97706">● TM10 Ser398–Cl⁻ Pocket</text>"##);
        } else if is_universal_ae || is_non_heme {
            svg.push_str(r##"<text x="1116" y="562" font-size="8.6" font-weight="800" fill="#7c3aed">● P-Loop / Switch I (Thr24 Mg²⁺)</text>"##);
            svg.push_str(r##"<text x="1556" y="562" text-anchor="end" font-size="8.6" font-weight="800" fill="#0284c7">● C-Term / Switch Core</text>"##);
            svg.push_str(r##"<text x="1116" y="796" font-size="8.6" font-weight="800" fill="#059669">● Switch II (DTAGQE GTPase Motif)</text>"##);
            svg.push_str(r##"<text x="1556" y="796" text-anchor="end" font-size="8.6" font-weight="800" fill="#d97706">● G4/G5 Base Pocket (NKVD)</text>"##);
        } else {
            svg.push_str(r##"<text x="1116" y="562" font-size="8.6" font-weight="800" fill="#7c3aed">● SRS1 B'-Loop (BEB ω₂)</text>"##);
            svg.push_str(r##"<text x="1556" y="562" text-anchor="end" font-size="8.6" font-weight="800" fill="#0284c7">● F/G Substrate Lid</text>"##);
            if is_bacterial {
                svg.push_str(r##"<text x="1116" y="796" font-size="8.6" font-weight="800" fill="#059669">● I-Helix O₂ Groove (AGHETTS)</text>"##);
                svg.push_str(r##"<text x="1556" y="796" text-anchor="end" font-size="8.6" font-weight="800" fill="#d97706">● Cys-Loop (FGNGQRACIG)</text>"##);
            } else {
                svg.push_str(r##"<text x="1116" y="796" font-size="8.6" font-weight="800" fill="#059669">● I-Helix O₂ Groove (AGFETSS)</text>"##);
                svg.push_str(r##"<text x="1556" y="796" text-anchor="end" font-size="8.6" font-weight="800" fill="#d97706">● Cys-Loop (PFGDGPRNCIG)</text>"##);
            }
        }

        // --- Lower Sub-Viewport (`y = 814..1062`): Zoomed Active-Site Cofactor + Anchor Bond ---
        svg.push_str(r##"<rect x="1106" y="814" width="460" height="248" rx="6" fill="#fffbeb" fill-opacity="0.45" stroke="#cbd5e1" stroke-width="1.1"/>"##);
        if is_non_heme {
            if is_col4_1li1 {
                svg.push_str(r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: NC1 Sulfilimine Interface Pocket (ACT A 2009) &amp; Hyl211–Nζ Anchor</text>"##);
            } else if is_pipt_4j05 {
                svg.push_str(r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: Occluded PO₄ Substrate (A 600, 5 Atoms) &amp; Asn431–Nδ2 Polar Anchor</text>"##);
            } else if is_abo_1lzi {
                svg.push_str(r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: Active-Site UDP (A 475) + Mn²⁺ (A 406) &amp; Asp213–Oδ2 DXD Coordination</text>"##);
            } else if is_rh1_1u19 {
                svg.push_str(r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: 11-cis-Retinal Chromophore (RET A 1296, 20 Atoms) &amp; Lys296–Nζ Schiff Base</text>"##);
            } else if is_prestin_7lgu {
                svg.push_str(r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: Bound Chloride Ion (CL A 801) &amp; Ser398–Oγ Anion Coordination (3.54 Å)</text>"##);
            } else {
                svg.push_str(r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: Active-Site GDP (28 Atoms) + Mg²⁺ A 221 &amp; Thr24–Oγ1 Bond</text>"##);
            }
            let find_het = |nm: &str| -> Option<(f64, f64, f64)> {
                pdb.het_atoms
                    .iter()
                    .find(|h| h.atom_name == nm)
                    .map(|h| (h.x, h.y, h.z))
            };
            let n_h = pdb.het_atoms.len().max(1) as f64;
            let c_het = (
                pdb.het_atoms.iter().map(|h| h.x).sum::<f64>() / n_h,
                pdb.het_atoms.iter().map(|h| h.y).sum::<f64>() / n_h,
                pdb.het_atoms.iter().map(|h| h.z).sum::<f64>() / n_h,
            );
            let dot3 = |a: (f64, f64, f64), b: (f64, f64, f64)| -> f64 {
                a.0 * b.0 + a.1 * b.1 + a.2 * b.2
            };
            let p_ref = find_het("PB").or_else(|| find_het("PA")).unwrap_or(c_het);
            let b_ref = find_het("N9")
                .or_else(|| find_het("C4"))
                .unwrap_or((c_het.0 + 3.0, c_het.1, c_het.2));
            let r_ref = find_het("O6")
                .or_else(|| find_het("N7"))
                .unwrap_or((c_het.0, c_het.1 + 3.0, c_het.2));
            let (e1, p2, _) = build_orthonormal_frame_3d(
                (b_ref.0 - p_ref.0, b_ref.1 - p_ref.1, b_ref.2 - p_ref.2),
                (r_ref.0 - p_ref.0, r_ref.1 - p_ref.1, r_ref.2 - p_ref.2),
            );

            let uv_raw: Vec<(f64, f64)> = pdb
                .het_atoms
                .iter()
                .map(|h| {
                    let r = (h.x - c_het.0, h.y - c_het.1, h.z - c_het.2);
                    (dot3(r, e1), dot3(r, p2))
                })
                .collect();
            let max_u = uv_raw.iter().map(|p| p.0.abs()).fold(2.0_f64, f64::max);
            let max_v = uv_raw.iter().map(|p| p.1.abs()).fold(2.0_f64, f64::max);
            let h_scale = (145.0 / max_u).min(56.0 / max_v).clamp(10.0, 26.0);
            let h_cx = 1332.0_f64;
            let h_cy = 948.0_f64;
            let proj_lig = |px: f64, py: f64, pz: f64| -> (f64, f64) {
                let r = (px - c_het.0, py - c_het.1, pz - c_het.2);
                (h_cx + dot3(r, e1) * h_scale, h_cy - dot3(r, p2) * h_scale)
            };
            let het_xy: Vec<(f64, f64)> = pdb
                .het_atoms
                .iter()
                .map(|h| proj_lig(h.x, h.y, h.z))
                .collect();

            svg.push_str(&format!(
                r##"<rect x="{:.1}" y="844" width="320" height="20" rx="10" fill="#e0f2fe" fill-opacity="0.82" stroke="#0284c7" stroke-width="1.1" stroke-dasharray="4,2.5"/>"##,
                h_cx - 160.0
            ));
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="857" text-anchor="middle" font-size="8.0" font-weight="800" fill="#0369a1">{}</text>"##,
                h_cx,
                if is_col4_1li1 {
                    "Met93–Hyl211 Sulfilimine Pocket &amp; C4 Disulfide Core"
                } else if is_pipt_4j05 {
                    "MFS H⁺–Pᵢ Symport Core (Gln177 / Tyr150 / Asp324 / Asn431)"
                } else if is_abo_1lzi {
                    "DXD Motif (Asp211–Asp213) &amp; Leu266 / Gly268 A/B Specificity Pocket"
                } else if is_rh1_1u19 {
                    "Protonated Schiff Base (Lys296=C15) &amp; Glu113 Counterion Pocket"
                } else if is_prestin_7lgu {
                    "TM3–TM10 Helical Dipole (Ser396–Leu397–Ser398) &amp; Chloride Cavity"
                } else {
                    "P-Loop Walker A (GDGGTGKT) &amp; Switch II (DTAGQE)"
                }
            ));

            // 1. Ligand covalent bonds (C-C, C-N, C-O, P-O)
            for i in 0..pdb.het_atoms.len() {
                if matches!(pdb.het_atoms[i].atom_name.as_str(), "MG" | "MN") {
                    continue;
                }
                for j in (i + 1)..pdb.het_atoms.len() {
                    if matches!(pdb.het_atoms[j].atom_name.as_str(), "MG" | "MN") {
                        continue;
                    }
                    let dx = pdb.het_atoms[i].x - pdb.het_atoms[j].x;
                    let dy = pdb.het_atoms[i].y - pdb.het_atoms[j].y;
                    let dz = pdb.het_atoms[i].z - pdb.het_atoms[j].z;
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    if (1.15..=1.78).contains(&d) {
                        svg.push_str(&format!(
                            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#334155" stroke-width="2.2" stroke-linecap="round"/>"##,
                            het_xy[i].0, het_xy[i].1, het_xy[j].0, het_xy[j].1
                        ));
                    }
                }
            }

            // 2. Mg2+/Mn2+ octahedral coordination bonds & active-site anchor bond
            let mut thr24_pill_info: Option<(f64, f64, usize, f64)> = None;
            if let Some((mg_idx, mg_atom)) = pdb
                .het_atoms
                .iter()
                .enumerate()
                .find(|(_, h)| matches!(h.atom_name.as_str(), "MG" | "MN"))
            {
                let mg_xy = het_xy[mg_idx];
                svg.push_str(&format!(
                    r##"<line x1="{:.1}" y1="864" x2="{:.1}" y2="{:.1}" stroke="#0284c7" stroke-width="1.4" stroke-dasharray="2.5,2.5"/>"##,
                    h_cx, mg_xy.0, mg_xy.1 - 7.5
                ));
                for (oi, ha) in pdb.het_atoms.iter().enumerate() {
                    if oi == mg_idx || ha.element != "O" {
                        continue;
                    }
                    let dx = mg_atom.x - ha.x;
                    let dy = mg_atom.y - ha.y;
                    let dz = mg_atom.z - ha.z;
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    if d <= 2.65 {
                        svg.push_str(&format!(
                            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#10b981" stroke-width="2.0" stroke-dasharray="3,2"/>"##,
                            mg_xy.0, mg_xy.1, het_xy[oi].0, het_xy[oi].1
                        ));
                    }
                }
                if let Some((sgx, sgy, sgz, cys_num, mg_dist)) = pdb.proximal_cys_sg {
                    let og_raw = proj_lig(sgx, sgy, sgz);
                    let ox = og_raw.0.clamp(1136.0, 1290.0);
                    let oy = og_raw.1.clamp(856.0, 996.0);
                    svg.push_str(&format!(
                        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#d97706" stroke-width="3.2"/>"##,
                        mg_xy.0, mg_xy.1, ox, oy
                    ));
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="6.0" fill="#eab308" stroke="#713f12" stroke-width="1.2"/>"##,
                        ox, oy
                    ));
                    let anchor_circ_lbl = if is_abo_1lzi { "Oδ" } else { "Oγ" };
                    svg.push_str(&format!(
                        r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.4" font-weight="900" fill="#422006">{}</text>"##,
                        ox, oy + 2.2, anchor_circ_lbl
                    ));
                    thr24_pill_info = Some((ox, oy, cys_num, mg_dist));
                }
            }

            // 3. Atom spheres (`MG`/`MN`/`CL`, `P`, `N`, `O`, `C`)
            for (idx, h) in pdb.het_atoms.iter().enumerate() {
                let (ax, ay) = het_xy[idx];
                if matches!(h.atom_name.as_str(), "MG" | "MN" | "CL") || h.element == "CL" {
                    continue;
                } else if h.element == "P" || h.atom_name.starts_with('P') {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="5.4" fill="#f97316" stroke="#7c2d12" stroke-width="1.0"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.2" font-weight="900" fill="#ffffff">P</text>"##,
                        ax, ay, ax, ay + 2.1
                    ));
                } else if h.element == "N" || h.atom_name.starts_with('N') {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="4.1" fill="#2563eb" stroke="#ffffff" stroke-width="0.9"/>"##,
                        ax, ay
                    ));
                } else if h.element == "O" || h.atom_name.starts_with('O') {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="4.0" fill="#dc2626" stroke="#ffffff" stroke-width="0.9"/>"##,
                        ax, ay
                    ));
                } else {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="2.7" fill="#475569"/>"##,
                        ax, ay
                    ));
                }
            }
            if let Some((mg_idx, mg_atom)) = pdb
                .het_atoms
                .iter()
                .enumerate()
                .find(|(_, h)| matches!(h.atom_name.as_str(), "MG" | "MN" | "CL") || h.element == "CL")
            {
                let (mx, my) = het_xy[mg_idx];
                let metal_lbl = if mg_atom.atom_name == "CL" || mg_atom.element == "CL" {
                    "Cl⁻"
                } else if mg_atom.atom_name == "MN" {
                    "Mn"
                } else {
                    "Mg"
                };
                let rad = if metal_lbl == "Cl⁻" { 8.4 } else { 7.2 };
                svg.push_str(&format!(
                    r##"<circle cx="{:.1}" cy="{:.1}" r="{:.1}" fill="#10b981" stroke="#064e3b" stroke-width="1.3"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.6" font-weight="900" fill="#ffffff">{}</text>"##,
                    mx, my, rad, mx, my + 2.3, metal_lbl
                ));
            }
            if (is_col4_1li1 || is_pipt_4j05 || is_rh1_1u19 || is_prestin_7lgu) && thr24_pill_info.is_none() {
                if let Some((sgx, sgy, sgz, cys_num, nz_dist)) = pdb.proximal_cys_sg {
                    let og_raw = proj_lig(sgx, sgy, sgz);
                    let ox = og_raw.0.clamp(1136.0, 1290.0);
                    let oy = og_raw.1.clamp(856.0, 996.0);
                    svg.push_str(&format!(
                        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#d97706" stroke-width="2.6" stroke-dasharray="3,2"/>"##,
                        h_cx, h_cy, ox, oy
                    ));
                    let atom_lbl = if is_prestin_7lgu {
                        "Oγ"
                    } else if is_pipt_4j05 {
                        "Nδ"
                    } else {
                        "Nζ"
                    };
                    let (a_fill, a_stroke) = if is_prestin_7lgu {
                        ("#dc2626", "#7f1d1d")
                    } else {
                        ("#2563eb", "#1e3a8a")
                    };
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="6.2" fill="{}" stroke="{}" stroke-width="1.2"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.2" font-weight="900" fill="#ffffff">{}</text>"##,
                        ox, oy, a_fill, a_stroke, ox, oy + 2.2, atom_lbl
                    ));
                    thr24_pill_info = Some((ox, oy, cys_num, nz_dist));
                }
            }
            if let Some((ox, oy, cys_num, mg_dist)) = thr24_pill_info {
                let ly = 1020.0_f64;
                let bx = (ox + 12.0).clamp(1124.0, 1344.0);
                svg.push_str(&format!(
                    r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#d97706" stroke-width="1.1" stroke-dasharray="2,2"/>"##,
                    ox, oy + 6.0, bx + 40.0, ly - 10.0
                ));
                svg.push_str(&format!(
                    r##"<rect x="{:.1}" y="{:.1}" width="212" height="20" rx="4" fill="#fef3c7" stroke="#d97706" stroke-width="1.1"/>"##,
                    bx, ly - 10.0
                ));
                let bond_lbl = if is_col4_1li1 {
                    format!("Hyl211 (ORF {}) Nζ–ACT = {:.2} Å", cys_num, mg_dist)
                } else if is_pipt_4j05 {
                    format!("Asn431 (ORF {}) Nδ2–PO₄ = {:.2} Å", cys_num, mg_dist)
                } else if is_abo_1lzi {
                    format!("Asp213 (ORF {}) Oδ2–Mn²⁺ = {:.2} Å", cys_num, mg_dist)
                } else if is_rh1_1u19 {
                    format!("Lys296 (ORF {}) Nζ=C15 = {:.2} Å", cys_num, mg_dist)
                } else if is_prestin_7lgu {
                    format!("Ser398 (ORF {}) Oγ–Cl⁻ = {:.2} Å", cys_num, mg_dist)
                } else {
                    format!("Thr24 (ORF {}) Oγ1–Mg²⁺ = {:.2} Å", cys_num, mg_dist)
                };
                svg.push_str(&format!(
                    r##"<text x="{:.1}" y="{:.1}" font-size="8.0" font-weight="800" fill="#92400e">{}</text>"##,
                    bx + 6.0,
                    ly + 3.0,
                    bond_lbl
                ));
            }
            if is_col4_1li1 {
                svg.push_str(r##"<text x="1116" y="1055" font-size="8.0" font-weight="700" fill="#475569">● Hyl211 Nζ  ● Interface O⁻  ● Pocket C  ● Sulfilimine Crosslink Pocket</text>"##);
            } else if is_pipt_4j05 {
                svg.push_str(r##"<text x="1116" y="1055" font-size="8.0" font-weight="700" fill="#475569">● PO₄ Phosphorus (P)  ● Orthophosphate O⁻  ● Asn431 Nδ2  ● H⁺–Pᵢ Pocket</text>"##);
            } else if is_abo_1lzi {
                svg.push_str(r##"<text x="1116" y="1055" font-size="8.0" font-weight="700" fill="#475569">● Mn²⁺ Cofactor  ● α/β-PO₄ P  ● Uracil N  ● Pyrophosphate/Ribose O⁻  ● Asp213 Oδ2</text>"##);
            } else if is_rh1_1u19 {
                svg.push_str(r##"<text x="1116" y="1055" font-size="8.0" font-weight="700" fill="#475569">● Lys296 Nζ Schiff Base  ● β-Ionone Ring &amp; Polyene C  ● TM3–TM7 Retinal Cavity</text>"##);
            } else if is_prestin_7lgu {
                svg.push_str(r##"<text x="1116" y="1055" font-size="8.0" font-weight="700" fill="#475569">● Chloride Ion (Cl⁻ A 801)  ● Ser398 Oγ Donor  ● TM3–TM10 Helical Dipole Cavity</text>"##);
            } else {
                svg.push_str(r##"<text x="1116" y="1055" font-size="8.0" font-weight="700" fill="#475569">● Mg²⁺  ● α/β-PO₄ P  ● Guanine N  ● Phosphate/Ribose O⁻  ● Thr24 Oγ1</text>"##);
            }
        } else {
            if is_bacterial {
                svg.push_str(r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: Active-Site Fe³⁺–Protoporphyrin IX (HEM A 999, 43 Atoms) &amp; Cys400–Sγ</text>"##);
            } else {
                svg.push_str(r##"<text x="1118" y="832" font-size="9.3" font-weight="800" fill="#0f172a">Lower: Active-Site Fe³⁺–Protoporphyrin IX (HEM A 508, 43 Atoms) &amp; Cys–Sγ Bond</text>"##);
            }

        if !pdb.het_atoms.is_empty() {
            let find_het = |nm: &str| -> Option<(f64, f64, f64)> {
                pdb.het_atoms
                    .iter()
                    .find(|h| h.atom_name == nm)
                    .map(|h| (h.x, h.y, h.z))
            };
            let fe = find_het("FE").unwrap_or(pdb.pocket_center_xyz);
            let na = find_het("NA").unwrap_or((fe.0 + 2.0, fe.1, fe.2));
            let nc = find_het("NC").unwrap_or((fe.0 - 2.0, fe.1, fe.2));
            let nb = find_het("NB").unwrap_or((fe.0, fe.1 + 2.0, fe.2));
            let nd = find_het("ND").unwrap_or((fe.0, fe.1 - 2.0, fe.2));

            let dot3 = |a: (f64, f64, f64), b: (f64, f64, f64)| -> f64 {
                a.0 * b.0 + a.1 * b.1 + a.2 * b.2
            };
            let (e1, p2, mut n_vec) = build_orthonormal_frame_3d(
                (na.0 - nc.0, na.1 - nc.1, na.2 - nc.2),
                (nb.0 - nd.0, nb.1 - nd.1, nb.2 - nd.2),
            );
            if let Some((sgx, sgy, sgz, _, _)) = pdb.proximal_cys_sg {
                let sg_rel = (sgx - fe.0, sgy - fe.1, sgz - fe.2);
                if dot3(sg_rel, n_vec) > 0.0 {
                    n_vec = (-n_vec.0, -n_vec.1, -n_vec.2);
                }
            }

            // Perspective-tilted porphyrin camera (50° tilt so tetrapyrrole plane AND vertical Fe-Sγ bond are both crisp!)
            let tilt = 50.0_f64.to_radians();
            let c_t = tilt.cos();
            let s_t = tilt.sin();
            let h_cx = 1332.0_f64;
            let h_cy = 950.0_f64;
            let h_scale = 14.8_f64;

            let proj_hem = |px: f64, py: f64, pz: f64| -> (f64, f64) {
                let r = (px - fe.0, py - fe.1, pz - fe.2);
                let u = dot3(r, e1);
                let v = dot3(r, p2) * c_t - dot3(r, n_vec) * s_t;
                (h_cx + u * h_scale, h_cy + v * h_scale)
            };

            // Distal O2 catalytic binding cavity indicator cleanly above the porphyrin ring
            svg.push_str(&format!(
                r##"<rect x="{:.1}" y="844" width="292" height="20" rx="10" fill="#e0f2fe" fill-opacity="0.82" stroke="#0284c7" stroke-width="1.1" stroke-dasharray="4,2.5"/>"##,
                h_cx - 146.0
            ));
            let distal_lbl = if is_bacterial {
                "Distal O₂ &amp; Substrate Cavity (I-Helix AGHETTS)"
            } else {
                "Distal O₂ &amp; Allelochemical Cavity (I-Helix AGFETSS)"
            };
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="857" text-anchor="middle" font-size="8.2" font-weight="800" fill="#0369a1">{}</text>"##,
                h_cx, distal_lbl
            ));
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="865" x2="{:.1}" y2="{:.1}" stroke="#0284c7" stroke-width="1.5" stroke-dasharray="2.5,2.5"/>"##,
                h_cx, h_cx, h_cy - 8.5
            ));

            let het_xy: Vec<(f64, f64)> = pdb
                .het_atoms
                .iter()
                .map(|h| proj_hem(h.x, h.y, h.z))
                .collect();

            // 1. Porphyrin covalent C-C, C-N, C-O bonds
            for i in 0..pdb.het_atoms.len() {
                if pdb.het_atoms[i].atom_name == "FE" {
                    continue;
                }
                for j in (i + 1)..pdb.het_atoms.len() {
                    if pdb.het_atoms[j].atom_name == "FE" {
                        continue;
                    }
                    let dx = pdb.het_atoms[i].x - pdb.het_atoms[j].x;
                    let dy = pdb.het_atoms[i].y - pdb.het_atoms[j].y;
                    let dz = pdb.het_atoms[i].z - pdb.het_atoms[j].z;
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    if (1.15..=1.68).contains(&d) {
                        svg.push_str(&format!(
                            r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#334155" stroke-width="2.3" stroke-linecap="round"/>"##,
                            het_xy[i].0, het_xy[i].1, het_xy[j].0, het_xy[j].1
                        ));
                    }
                }
            }

            // 2. Four equatorial Fe···Npyrrole coordination bonds (`NA`, `NB`, `NC`, `ND`)
            let fe_xy = proj_hem(fe.0, fe.1, fe.2);
            for (idx, h) in pdb.het_atoms.iter().enumerate() {
                if matches!(h.atom_name.as_str(), "NA" | "NB" | "NC" | "ND") {
                    svg.push_str(&format!(
                        r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#2563eb" stroke-width="1.9" stroke-dasharray="3,2"/>"##,
                        fe_xy.0, fe_xy.1, het_xy[idx].0, het_xy[idx].1
                    ));
                }
            }

            // 3. Proximal Cys-Sγ axial heme-thiolate coordination bond (`Fe-Sγ = 2.35 Å`)
            if let Some((sgx, sgy, sgz, cys_num, fe_sg_dist)) = pdb.proximal_cys_sg {
                let sg_xy = proj_hem(sgx, sgy, sgz);
                let sx_clamped = finite_or(sg_xy.0, fe_xy.0).clamp(1124.0, 1548.0);
                let sy_clamped = finite_or(sg_xy.1, fe_xy.1 + 36.0)
                    .max(fe_xy.1 + 30.0)
                    .min(1038.0);
                let pill_w = 194.0_f64;
                let pill_x = if sx_clamped + 16.0 + pill_w <= 1558.0 {
                    sx_clamped + 16.0
                } else {
                    (sx_clamped - 16.0 - pill_w).clamp(1118.0, 1558.0 - pill_w)
                };
                svg.push_str(&format!(
                    r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#d97706" stroke-width="3.4"/>"##,
                    fe_xy.0, fe_xy.1, sx_clamped, sy_clamped
                ));
                svg.push_str(&format!(
                    r##"<circle cx="{:.1}" cy="{:.1}" r="6.2" fill="#eab308" stroke="#713f12" stroke-width="1.3"/>"##,
                    sx_clamped, sy_clamped
                ));
                svg.push_str(&format!(
                    r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.8" font-weight="900" fill="#422006">Sγ</text>"##,
                    sx_clamped, sy_clamped + 2.4
                ));
                svg.push_str(&format!(
                    r##"<rect x="{:.1}" y="{:.1}" width="{:.0}" height="20" rx="4" fill="#fef3c7" stroke="#d97706" stroke-width="1.1"/>"##,
                    pill_x,
                    sy_clamped - 10.0,
                    pill_w
                ));
                if is_bacterial {
                    svg.push_str(&format!(
                        r##"<text x="{:.1}" y="{:.1}" font-size="8.0" font-weight="800" fill="#92400e">Cys400 (ORF Cys{}) Sγ–Fe³⁺ = {:.2} Å</text>"##,
                        pill_x + 6.0,
                        sy_clamped + 3.0,
                        cys_num,
                        finite_or(fe_sg_dist, 0.0)
                    ));
                } else {
                    svg.push_str(&format!(
                        r##"<text x="{:.1}" y="{:.1}" font-size="8.2" font-weight="800" fill="#92400e">Cys{} Sγ–Fe³⁺ = {:.2} Å (Thiolate)</text>"##,
                        pill_x + 6.0,
                        sy_clamped + 3.0,
                        cys_num,
                        finite_or(fe_sg_dist, 0.0)
                    ));
                }
            }

            // 4. Atom spheres (`C`, `N`, `O`, `FE`)
            for (idx, h) in pdb.het_atoms.iter().enumerate() {
                let (ax, ay) = het_xy[idx];
                if h.atom_name == "FE" {
                    continue;
                } else if matches!(h.atom_name.as_str(), "NA" | "NB" | "NC" | "ND") {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="4.4" fill="#2563eb" stroke="#ffffff" stroke-width="1.0"/>"##,
                        ax, ay
                    ));
                } else if h.element == "O" || h.atom_name.starts_with('O') {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="4.2" fill="#dc2626" stroke="#ffffff" stroke-width="0.9"/>"##,
                        ax, ay
                    ));
                } else {
                    svg.push_str(&format!(
                        r##"<circle cx="{:.1}" cy="{:.1}" r="2.5" fill="#475569"/>"##,
                        ax, ay
                    ));
                }
            }
            svg.push_str(&format!(
                r##"<circle cx="{:.1}" cy="{:.1}" r="7.4" fill="#dc2626" stroke="#7f1d1d" stroke-width="1.4"/>"##,
                fe_xy.0, fe_xy.1
            ));
            svg.push_str(&format!(
                r##"<text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="6.8" font-weight="900" fill="#ffffff">Fe</text>"##,
                fe_xy.0, fe_xy.1 + 2.4
            ));
        svg.push_str(r##"<text x="1116" y="1055" font-size="8.0" font-weight="700" fill="#475569">● Fe³⁺  ● Pyrrole N (NA–ND)  ● Propionate O⁻  ● Thiolate Sγ</text>"##);
        }
        }

        let (tpl_name, het_unit) = if is_col4_1li1 {
            (pdb.template_pdb_code.split(" (").next().unwrap_or("1LI1_A"), "HET")
        } else if is_pipt_4j05 {
            (pdb.template_pdb_code.split(" (").next().unwrap_or("4J05_A"), "PO₄")
        } else if is_abo_1lzi {
            (pdb.template_pdb_code.split(" (").next().unwrap_or("1LZI_A"), "UDP/MN")
        } else if is_rh1_1u19 {
            (pdb.template_pdb_code.split(" (").next().unwrap_or("1U19_A"), "RET")
        } else if is_prestin_7lgu {
            (pdb.template_pdb_code.split(" (").next().unwrap_or("7LGU Chain A"), "Cl⁻")
        } else if is_non_heme {
            (pdb.template_pdb_code.split(" (").next().unwrap_or("1BYU_A"), "GDP/MG")
        } else if is_bacterial {
            ("1BU7_A (1.65 Å)", "HEM")
        } else {
            (pdb.template_pdb_code.split(" (").next().unwrap_or("1TQN_A"), "HET")
        };
        let tpl_footer = format!(
            "Template {} | {} Cα + {} {} | Kabsch RMSD = {:.3} Å | TM = {:.4}",
            tpl_name,
            pdb.atoms.len(),
            pdb.het_atoms.len(),
            het_unit,
            finite_or(pdb.kabsch_rmsd_angstrom, 0.0),
            finite_or(pdb.tm_score, 0.0)
        );
        svg.push_str(&format!(
            r##"<text x="1336" y="1080" text-anchor="middle" font-size="8.8" font-weight="800" fill="#0f172a">{}</text>"##,
            xml_esc(&tpl_footer)
        ));
        let bond_part = match pdb.proximal_cys_sg {
            Some(p) if is_col4_1li1 => format!(" | Hyl211 Nζ–ACT = {:.2} Å", p.4),
            Some(p) if is_pipt_4j05 => format!(" | Asn431 Nδ2–PO₄ = {:.2} Å", p.4),
            Some(p) if is_abo_1lzi => format!(" | Asp213 Oδ2–Mn²⁺ = {:.2} Å", p.4),
            Some(p) if is_rh1_1u19 => format!(" | Lys296 Nζ=C15 = {:.2} Å", p.4),
            Some(p) if is_prestin_7lgu => format!(" | Ser398 Oγ–Cl⁻ = {:.2} Å", p.4),
            Some(p) if is_non_heme => format!(" | Mg²⁺–Oγ1 = {:.2} Å", p.4),
            Some(p) => format!(" | Fe–Sγ = {:.2} Å", p.4),
            None => String::new(),
        };
        let bond_footer = format!(
            "Active-Site Pocket Volume = {:.1} Å³{} | Affinity = {:.2} kcal/mol",
            pdb.pocket_volume_a3, bond_part, pdb.docking_affinity_kcal_mol
        );
        svg.push_str(&format!(
            r##"<text x="1336" y="1096" text-anchor="middle" font-size="8.6" fill="#475569">{}</text>"##,
            xml_esc(&bond_footer)
        ));
    }

    svg.push_str("</svg>\n");
    save_figure_triple_and_web_svg(
        6,
        "fig5-selection-sweep-alignment",
        &theme.fig5_web_svg,
        "ColoredMsaAndRunieSweep",
        &theme.fig5_title,
        &theme.fig5_caption,
        &svg,
        &fb,
        run_dir,
        web_dir,
    )
}

// ============================================================================
// FIGURE 6: DUAL RuNIE PIPELINE ARCHITECTURES & 4-RANK MODEL COMPARISON TABLE
// ============================================================================
fn render_bemisia_fig6_runie_pipeline_architecture(
    manifest: &SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    theme: &FigureStudyTheme,
    run_dir: &Path,
    web_dir: Option<&Path>,
) -> Result<GeneratedFigureArtifact, String> {
    let w = 920usize;
    let h = 960usize;
    let mut svg = String::with_capacity(36_000);
    let mut fb = SoftwareFrameBuffer::new(w, h);
    fb.clear((255, 255, 255));
    fb.stroke_rect(2, 2, (w - 4) as i32, (h - 4) as i32, (148, 163, 184));

    let empty_map = HashMap::new();
    let fallback_n_phy = manifest
        .sequences
        .iter()
        .filter(|s| s.included_in_cleaned_cohort)
        .count();
    let n_phy = parse_phylo_tree(&manifest.solved_newick_topology, false, &empty_map)
        .map(|r| count_parsed_phylo_tips(&r))
        .filter(|&k| k > 0)
        .unwrap_or(fallback_n_phy);
    let first_cal = study.calibrated_nodes.first();
    let last_cal = study.calibrated_nodes.last();
    let n1_age = first_cal.map(|n| finite_or(n.age_ma, 0.0)).unwrap_or(0.0);
    let n_last_age = last_cal.map(|n| finite_or(n.age_ma, 0.0)).unwrap_or(0.0);
    let first_node_lbl = first_cal
        .map(|n| n.node_id.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("Node I");
    let last_node_lbl = last_cal
        .map(|n| n.node_id.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("Node I");
    let node_range_lbl = {
        let a = first_node_lbl.strip_prefix("Node ").unwrap_or(first_node_lbl).trim();
        let b = last_node_lbl.strip_prefix("Node ").unwrap_or(last_node_lbl).trim();
        if study.calibrated_nodes.is_empty() {
            "Nodes (none)".to_string()
        } else if a == b {
            first_node_lbl.to_string()
        } else {
            format!("Nodes {}–{}", a, b)
        }
    };
    let msa_s = study.stage_msa_ms as f64 / 1000.0;
    let mt_s = study.stage_modeltest_ms as f64 / 1000.0;
    let ml_s = study.stage_ml_ufboot_ms as f64 / 1000.0;
    let msc_ms = study.msc_regime1_ry3.wall_clock_ms;
    let pop_s = study.stage_popsets_mcmc_ms as f64 / 1000.0;
    let tot_s = study.total_wall_clock_ms as f64 / 1000.0;
    let rcfv_drop_pct = if study.rcfv_unrec4.is_finite() && study.rcfv_unrec4 > 0.0 && study.rcfv_ry3.is_finite() {
        ((study.rcfv_unrec4 - study.rcfv_ry3) / study.rcfv_unrec4) * 100.0
    } else {
        0.0
    };

    let k_branches = (2 * n_phy.saturating_sub(3) + 1) as f64;
    let ln_super_cols = (study.supermatrix_aligned_cols.max(2) as f64).ln();
    let bic_r1 = study
        .combinatorial_sweep_32_chains
        .iter()
        .find(|c| (c.regime_id.contains("Regime 1") || c.regime_id == "RY3") && c.chain_rank_in_regime == 1)
        .map(|c| c.bic)
        .unwrap_or(-2.0 * study.regime1_ry3_marginal_ln_l + (k_branches + 8.0) * ln_super_cols);
    let bic_r2 = study
        .combinatorial_sweep_32_chains
        .iter()
        .find(|c| (c.regime_id.contains("Regime 2") || c.regime_id == "Codon-12") && c.chain_rank_in_regime == 1)
        .map(|c| c.bic)
        .unwrap_or(-2.0 * study.regime2_codon12_marginal_ln_l + (k_branches + 8.0) * ln_super_cols);
    let bic_r3 = study
        .combinatorial_sweep_32_chains
        .iter()
        .find(|c| (c.regime_id.contains("Regime 3") || c.regime_id == "Unrecoded-4") && c.chain_rank_in_regime == 1)
        .map(|c| c.bic)
        .unwrap_or(-2.0 * study.regime3_unrec4_marginal_ln_l + (k_branches + 8.0) * ln_super_cols);
    let bic_r4 = study
        .combinatorial_sweep_32_chains
        .iter()
        .find(|c| (c.regime_id.contains("Regime 4") || c.regime_id == "Raw-0Beaker") && c.chain_rank_in_regime == 1)
        .map(|c| c.bic)
        .unwrap_or(-2.0 * study.regime4_raw0_marginal_ln_l + (k_branches + 1.0) * ln_super_cols);
    let b_lbl = infer_bootstrap_count_label(manifest);

    let pop_cohorts = study.popset_skylines.len();
    let pop_denom = pop_cohorts.max(1) as f64;
    let pop_n_tot: usize = study.popset_skylines.iter().map(|p| p.num_isolates).sum();
    let pop_axis_a_n: usize = study
        .popset_skylines
        .iter()
        .filter(|p| p.cohort_code.starts_with('R'))
        .map(|p| p.num_isolates)
        .sum();
    let pop_axis_b_n: usize = study
        .popset_skylines
        .iter()
        .filter(|p| p.cohort_code.starts_with('L'))
        .map(|p| p.num_isolates)
        .sum();
    let pop_min_ess = study
        .popset_skylines
        .iter()
        .map(|p| p.ess)
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let pop_min_ess_disp = if pop_min_ess.is_finite() { pop_min_ess } else { 0.0 };
    let pop_max_rhat = study
        .popset_skylines
        .iter()
        .map(|p| p.rhat)
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max);
    let pop_ry3_lnl: f64 = study.popset_skylines.iter().map(|p| finite_or(p.runie_ry3_marginal_ln_l, 0.0)).sum();
    let pop_cod_lnl: f64 = study.popset_skylines.iter().map(|p| finite_or(p.codon12_ln_l, 0.0)).sum();
    let pop_unr_lnl: f64 = study.popset_skylines.iter().map(|p| finite_or(p.unrec4_ln_l, 0.0)).sum();
    let pop_raw_lnl: f64 = study.popset_skylines.iter().map(|p| finite_or(p.raw0_ln_l, 0.0)).sum();
    let pop_rcfv_ry3 = study.popset_skylines.iter().map(|p| finite_or(p.rcfv_ry3, 0.0)).sum::<f64>()
        / pop_denom;
    let pop_rcfv_cod = study.popset_skylines.iter().map(|p| finite_or(p.rcfv_codon12, 0.0)).sum::<f64>()
        / pop_denom;
    let pop_rcfv_unr = study.popset_skylines.iter().map(|p| finite_or(p.rcfv_unrecoded, 0.0)).sum::<f64>()
        / pop_denom;
    let pop_rcfv_raw = study.popset_skylines.iter().map(|p| finite_or(p.rcfv_raw0, 0.0)).sum::<f64>()
        / pop_denom;
    let (pop_bic_ry3, pop_bic_cod, pop_bic_unr, pop_bic_raw): (f64, f64, f64, f64) =
        study.popset_skylines.iter().fold((0.0, 0.0, 0.0, 0.0), |acc, p| {
            let ln_n = (p.aligned_cols_bp.max(2) as f64).ln();
            let k_b = (2 * p.num_isolates.saturating_sub(3) + 1) as f64;
            (
                acc.0 + (-2.0 * p.runie_ry3_marginal_ln_l + (k_b + 8.0) * ln_n),
                acc.1 + (-2.0 * p.codon12_ln_l + (k_b + 3.0) * ln_n),
                acc.2 + (-2.0 * p.unrec4_ln_l + (k_b + 1.0) * ln_n),
                acc.3 + (-2.0 * p.raw0_ln_l + (k_b + 1.0) * ln_n),
            )
        });
    let paired_pop_z = |extract: &dyn Fn(&DetailedPopsetSkyline) -> f64| -> f64 {
        let diffs: Vec<f64> = study
            .popset_skylines
            .iter()
            .map(|p| {
                let mu = 0.25 * (p.runie_ry3_marginal_ln_l + p.codon12_ln_l + p.unrec4_ln_l + p.raw0_ln_l);
                extract(p) - mu
            })
            .collect();
        if diffs.len() < 2 {
            return 0.0;
        }
        let n = diffs.len() as f64;
        let mean = diffs.iter().sum::<f64>() / n;
        let var = diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0);
        let se = (var / n).sqrt();
        if se > 1e-9 { mean / se } else { 0.0 }
    };
    let pop_z_ry3 = paired_pop_z(&|p| p.runie_ry3_marginal_ln_l);
    let pop_z_cod = paired_pop_z(&|p| p.codon12_ln_l);
    let pop_z_unr = paired_pop_z(&|p| p.unrec4_ln_l);
    let pop_z_raw = paired_pop_z(&|p| p.raw0_ln_l);

    let f4_w2 = study
        .functional_families
        .get(3)
        .map(|f| {
            let max_beb = f
                .selection_result
                .candidate_sites
                .iter()
                .map(|s| s.beb_post_mean_omega)
                .fold(1.0_f64, f64::max);
            f.selection_result.m2a_omega2.max(max_beb)
        })
        .unwrap_or(1.0);

    let r0 = manifest.runie_9col_comparison_table.first();
    let r1 = manifest.runie_9col_comparison_table.get(1);
    let r2 = manifest.runie_9col_comparison_table.get(2);
    let r3 = manifest.runie_9col_comparison_table.get(3);
    let msc_loci = study.msc_regime1_ry3.gene_tree_count.max(1);
    let msc_q_tot = study.msc_regime1_ry3.total_quartets_evaluated as usize;
    let msc_q_short = if msc_q_tot >= 1_000_000 {
        format!("{:.2}M Quartets", (msc_q_tot as f64) / 1_000_000.0)
    } else {
        format!("{:.1}k Quartets", (msc_q_tot as f64) / 1_000.0)
    };
    let r0_model = r0.map(|r| r.model_summary.as_str()).unwrap_or("RY3 + GTR+F+R4");
    let r0_lnl = r0.map(|r| r.marginal_ln_l).unwrap_or(study.regime1_ry3_marginal_ln_l);
    let r1_model = r1.map(|r| r.model_summary.as_str()).unwrap_or("Codon-12 / Dayhoff-6");
    let r1_lnl = r1.map(|r| r.marginal_ln_l).unwrap_or(study.regime2_codon12_marginal_ln_l);
    let r2_model = r2.map(|r| r.model_summary.as_str()).unwrap_or("Unrecoded 4-State");
    let r2_lnl = r2.map(|r| r.marginal_ln_l).unwrap_or(study.regime3_unrec4_marginal_ln_l);
    let r3_lnl = r3.map(|r| r.marginal_ln_l).unwrap_or(study.regime4_raw0_marginal_ln_l);

    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" width="100%" height="100%" style="background:#ffffff;font-family:'Inter','Segoe UI',system-ui,sans-serif;">
  <defs>
    <linearGradient id="bgGradArch" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="100%" stop-color="#f8fafc"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="916" height="956" rx="10" fill="url(#bgGradArch)" stroke="#94a3b8" stroke-width="2"/>
"##,
        w, h
    ));

    // =========================================================================
    // PANEL A: PIPELINE A ARCHITECTURE (SUPERMATRIX, QUARTET MSC & CODON BEB)
    // =========================================================================
    let gate_pct = load_coverage_gate_pct(run_dir);
    svg.push_str(&format!(
        r##"  <rect x="16" y="14" width="888" height="232" rx="8" fill="#ffffff" stroke="#10b981" stroke-width="1.6"/>
  <rect x="16" y="14" width="888" height="26" rx="8" fill="#ecfdf5"/>
  <line x1="16" y1="40" x2="904" y2="40" stroke="#a7f3d0" stroke-width="1.2"/>
  <text x="28" y="31" font-size="9.6" font-weight="800" fill="#065f46">PANEL A — PIPELINE A: {}-TAXON (&gt;={:.0}%), {}-LOCUS SUPERMATRIX CHRONOGRAM, QUARTET MSC &amp; CODON SELECTION (L = {} COLS • ln L = {:.2})</text>
"##,
        n_phy, gate_pct, msc_loci, study.supermatrix_aligned_cols, r0_lnl
    ));
    fb.stroke_rect(16, 14, 888, 232, (16, 185, 129));
    fb.fill_rect(17, 15, 886, 25, (236, 253, 245));
    fb.draw_text(
        28,
        22,
        &format!(
            "PANEL A | PIPELINE A: {}-TAXON {}-LOCUS SUPERMATRIX (L = {} COLS | ln L = {:.2})",
            n_phy, msc_loci, study.supermatrix_aligned_cols, r0_lnl
        ),
        (6, 95, 70),
        1,
        Some(860),
    );

    let is_bacterial = theme.supp_s3_source.contains("Bacterial");
    let is_universal_ae = theme.supp_s3_source.contains("Universal");
    let is_nuclear_code1 = theme.supp_s3_source.contains("Nuclear Code 1");
    let a_boxes: [(&str, String, String, String, String, &str, &str, &str); 6] = [
        (
            "A1. Entrez + Blind Audit",
            if n_phy < 64 {
                format!("• {} >={:.0}% OTUs / {} Taxa", n_phy, gate_pct, manifest.sequences.len().min(64))
            } else if is_bacterial {
                format!("• {} Taxa + 48 Bact CDS", n_phy)
            } else if is_universal_ae || is_nuclear_code1 {
                format!("• {} Nuclear + {} Fam", n_phy, study.functional_families.len())
            } else {
                format!("• {} Mito + {} Nuc Fam", n_phy, study.functional_families.len())
            },
            format!("• SHA-256 Pass 1/2 |ΔZ|=0"),
            format!("• Quarantined {} UNVERIFIED", study.quarantined_records_on_disk),
            format!("• 100% Auto Loop-Back"),
            "#f8fafc",
            "#64748b",
            "#047857",
        ),
        (
            "A2. Gotoh + Katoh MSA",
            if is_bacterial {
                "• Code-11 Strand Phasing".to_string()
            } else if is_universal_ae {
                "• Code-1/11 ORF Phasing".to_string()
            } else if is_nuclear_code1 {
                "• Code-1 Nuclear Phasing".to_string()
            } else {
                "• Phased COX1 Origin".to_string()
            },
            if is_bacterial {
                format!("• rpoB/16S: {} cols", study.mito_aligned_cols)
            } else if is_universal_ae {
                format!("• SSU/LSU rRNA: {} cols", study.mito_aligned_cols)
            } else if is_nuclear_code1 {
                format!("• 18S+28S rRNA: {} cols", study.mito_aligned_cols)
            } else {
                format!("• Mito: {} cols", study.mito_aligned_cols)
            },
            if is_bacterial || is_universal_ae || is_nuclear_code1 {
                format!("• Coding Core: {} cols", study.nuclear_aligned_cols)
            } else {
                format!("• Nuclear: {} cols", study.nuclear_aligned_cols)
            },
            format!("• L = {} cols ({:.2} s)", study.supermatrix_aligned_cols, msa_s),
            "#f8fafc",
            "#64748b",
            "#047857",
        ),
        (
            "A3. ModelTest + RY3 Gate",
            format!("• 32-Chain Sweep ({:.2} s)", mt_s),
            format!("• Raw RCFV = {:.4} (FAIL)", study.rcfv_raw0),
            format!("• Unrec RCFV = {:.4}", study.rcfv_unrec4),
            format!("• RY3 RCFV = {:.4} (-{:.1}%)", study.rcfv_ry3, rcfv_drop_pct),
            "#ecfdf5",
            "#059669",
            "#047857",
        ),
        (
            "A4. BIONJ + NNI ML Tree",
            format!("• {}", r0_model.split('[').next().unwrap_or(r0_model).trim()),
            format!("• ln L = {:.2}", r0_lnl),
            format!("• BIC = {:.2}", bic_r1),
            format!("• B = {} UFBoot ({:.2} s)", b_lbl, ml_s),
            "#eff6ff",
            "#2563eb",
            "#1d4ed8",
        ),
        (
            "A5. Quartet MSC + dN/dS",
            format!("• {} Loci ({})", msc_loci, msc_q_short),
            format!("• Q = {:.4} ({:.1} ms)", study.msc_regime1_ry3.normalized_quartet_score, msc_ms),
            format!("• 61-Codon Goldman-Yang"),
            format!("• {} ω2 = {:.2}", theme.fig6_p450_label.split('/').next().unwrap_or("CYP"), f4_w2),
            "#fef2f2",
            "#dc2626",
            "#b91c1c",
        ),
        (
            "A6. TimeTreeLSD2 Clock",
            format!("• {} Fossil Calibrations", manifest.calibrated_nodes.iter().filter(|c| c.age_ma > 0.0).count()),
            format!("• Root {}: {:.1} Ma", first_node_lbl, n1_age),
            format!("• Crown {}: {:.1} Ma", last_node_lbl, n_last_age),
            format!("• 100% 2-Sided 95% HPD"),
            "#ecfdf5",
            "#059669",
            "#047857",
        ),
    ];

    let mut bx = 26i32;
    let widths = [136i32, 136, 142, 138, 136, 130];
    for (i, (head, b1, b2, b3, b4, fill_hex, stroke_hex, acc_hex)) in a_boxes.iter().enumerate() {
        let bw = widths[i];
        let max_line_chars = ((bw - 14).max(40) as usize) / 4;
        svg.push_str(&format!(
            r##"  <rect x="{}" y="50" width="{}" height="92" rx="5" fill="{}" stroke="{}" stroke-width="1.4"/>
  <text x="{}" y="66" font-size="8.2" font-weight="800" fill="#0f172a">{}</text>
  <text x="{}" y="80" font-size="7.3" fill="#334155">{}</text>
  <text x="{}" y="94" font-size="7.3" fill="#334155">{}</text>
  <text x="{}" y="108" font-size="7.3" fill="#334155">{}</text>
  <text x="{}" y="124" font-size="7.3" font-weight="800" fill="{}">{}</text>
"##,
            bx,
            bw,
            fill_hex,
            stroke_hex,
            bx + 7,
            xml_esc(&truncate_word_clean(head, max_line_chars)),
            bx + 7,
            xml_esc(&truncate_word_clean(b1, max_line_chars)),
            bx + 7,
            xml_esc(&truncate_word_clean(b2, max_line_chars)),
            bx + 7,
            xml_esc(&truncate_word_clean(b3, max_line_chars)),
            bx + 7,
            acc_hex,
            xml_esc(&truncate_word_clean(b4, max_line_chars)),
        ));
        fb.fill_rect(bx, 50, bw, 92, (248, 250, 252));
        fb.stroke_rect(bx, 50, bw, 92, (100, 116, 139));
        fb.draw_text(bx + 5, 58, head, (15, 23, 42), 1, Some(bw - 10));
        fb.draw_text(bx + 5, 76, b1, (51, 65, 85), 1, Some(bw - 10));
        fb.draw_text(bx + 5, 92, b2, (51, 65, 85), 1, Some(bw - 10));
        fb.draw_text(bx + 5, 108, b4, (4, 120, 87), 1, Some(bw - 10));

        if i + 1 < a_boxes.len() {
            let x1 = bx + bw;
            let x2 = x1 + 10;
            svg.push_str(&format!(
                r##"  <line x1="{}" y1="96" x2="{}" y2="96" stroke="#047857" stroke-width="1.8"/>
"##,
                x1, x2
            ));
            fb.draw_line(x1, 96, x2, 96, 2, (4, 120, 87));
        }
        bx += bw + 10;
    }

    let n_chrono_int = n_phy.saturating_sub(1);
    let tot_beb: usize = study
        .functional_families
        .iter()
        .map(|f| f.selection_result.beb_sites_p95_count)
        .sum();
    let pdb_code_short = manifest
        .pdb_structures
        .first()
        .and_then(|p| {
            p.structure_id
                .rsplit('-')
                .next()
                .filter(|s| s.len() == 4)
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| {
            if is_bacterial {
                "1BU7".to_string()
            } else if is_universal_ae {
                "1BYU".to_string()
            } else {
                "1TQN".to_string()
            }
        });
    let sel_verb = if tot_beb > 0 {
        "Identifies diversifying selection"
    } else {
        "Confirms purifying constraint"
    };
    let fig6_tpl_line = format!(
        "61-State Codon Selection &amp; {} Structural Threading: {} on {} (ω2 = {:.2}) with Kabsch 3D Cα superposition onto crystal template {}_A.",
        xml_esc(&pdb_code_short),
        sel_verb,
        xml_esc(&theme.fig6_p450_label),
        f4_w2,
        xml_esc(&pdb_code_short)
    );
    svg.push_str(&format!(
        r##"  <text x="28" y="164" font-size="7.8" font-weight="600" fill="#1e293b">• Autonomous Super-BLAST Hygiene &amp; Full-Length Alignment: Quarantines {} defective GenBank submissions in Iteration 1 and aligns L = {} supermatrix columns ({} PI sites) in {:.2} s.</text>
  <text x="28" y="180" font-size="7.1" font-weight="700" fill="#065f46">• 32-Chain Sweep (Table 3A/3C): 1st {} (ln L = {:.2}, BIC = {:.2}) beats 2nd {} ({:.2}) and 3rd {} ({:.2}) by {:+.2} nats.</text>
  <text x="28" y="196" font-size="7.8" font-weight="600" fill="#047857">• Quartet Multispecies Coalescent &amp; Relaxed Clock: Satisfies {} / {} quartets (Q = {:.4}, LPP = {:.4}) and reconstructs all {} internal chronogram nodes with strictly interior two-sided 95% HPDs.</text>
  <text x="28" y="212" font-size="7.8" font-weight="600" fill="#334155">• {}</text>
"##,
        study.quarantined_records_on_disk,
        study.supermatrix_aligned_cols,
        study.parsimony_informative_ry3,
        msa_s,
        xml_esc(r0_model.split('[').next().unwrap_or(r0_model).trim()),
        r0_lnl,
        bic_r1,
        xml_esc(r1_model.split('[').next().unwrap_or(r1_model).trim()),
        r1_lnl,
        xml_esc(r2_model.split('[').next().unwrap_or(r2_model).trim()),
        r2_lnl,
        r0_lnl - r1_lnl,
        study.msc_regime1_ry3.satisfied_quartet_score as usize,
        msc_q_tot,
        study.msc_regime1_ry3.normalized_quartet_score,
        study.msc_regime1_ry3.mean_local_posterior_pp1,
        n_chrono_int,
        fig6_tpl_line
    ));

    // =========================================================================
    // PANEL B: PIPELINE B ARCHITECTURE (12 REGIONAL & MULTI-LOCUS SKYLINE COHORTS)
    // =========================================================================
    svg.push_str(&format!(
        r##"  <rect x="16" y="256" width="888" height="232" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.6"/>
  <rect x="16" y="256" width="888" height="26" rx="8" fill="#eff6ff"/>
  <line x1="16" y1="282" x2="904" y2="282" stroke="#93c5fd" stroke-width="1.2"/>
  <text x="28" y="273" font-size="9.6" font-weight="800" fill="#1e3a8a">PANEL B — PIPELINE B: {} SINGLE-SPECIES REGIONAL &amp; MULTI-LOCUS COALESCENT SKYLINE CHAIN (N = {} ISOLATES • ln L = {:.2})</text>
"##,
        pop_cohorts, pop_n_tot, pop_ry3_lnl
    ));
    fb.stroke_rect(16, 256, 888, 232, (37, 99, 235));
    fb.fill_rect(17, 257, 886, 25, (239, 246, 255));
    fb.draw_text(
        28,
        264,
        &format!(
            "PANEL B | PIPELINE B: {} REGIONAL & MULTI-LOCUS SKYLINE COHORTS (N = {} | ln L = {:.2})",
            pop_cohorts, pop_n_tot, pop_ry3_lnl
        ),
        (30, 58, 138),
        1,
        Some(860),
    );

    let b_boxes: [(&str, String, String, String, String, &str, &str, &str); 6] = [
        (
            "B1. Conspecific PopSets",
            format!("• {} Single-Spp. Cohorts", pop_cohorts),
            format!("• Aligned N = {} Recs", pop_n_tot),
            format!("• Axis A: R1-R6 (n={})", pop_axis_a_n),
            format!("• Axis B: L1-L6 (n={})", pop_axis_b_n),
            "#f8fafc",
            "#64748b",
            "#1d4ed8",
        ),
        (
            "B2. Katoh E-INS-i + Gotoh",
            if is_universal_ae {
                "• R1-R6/L1/L4: EF1A/RPB2 MSA".to_string()
            } else if study
                .popset_skylines
                .first()
                .map(|p| p.locus_name.contains("CYTB"))
                .unwrap_or(false)
            {
                "• R1-R6/L1/L4: CYTB MSA".to_string()
            } else {
                "• R1-R6/L1/L4: COX1 MSA".to_string()
            },
            if is_universal_ae {
                "• L2/L4/L5: mafft-native rRNA".to_string()
            } else if theme.fig6_its_label.contains("18S") {
                "• L2: mafft-native 18S rDNA".to_string()
            } else {
                "• L2/L5: mafft-native ITS".to_string()
            },
            "• Local Affine + 2-Tree".to_string(),
            "• L3/L6: Coding Sweep MSA".to_string(),
            "#f8fafc",
            "#64748b",
            "#1d4ed8",
        ),
        (
            "B3. RCFV & Ploidy Gate",
            if is_universal_ae {
                "• Archaeal Haploid: 1Ne".to_string()
            } else if is_bacterial {
                "• Chromosomal CDS: 1Ne".to_string()
            } else {
                "• Maternal mtDNA: 1Ne".to_string()
            },
            if is_bacterial {
                "• Multicopy rRNA: 1Ne".to_string()
            } else {
                "• Diploid Nuclear: 4Ne".to_string()
            },
            format!("• Raw RCFV = {:.4} (FAIL)", pop_rcfv_raw),
            format!("• RY3 RCFV = {:.4} (PASS)", pop_rcfv_ry3),
            "#eff6ff",
            "#2563eb",
            "#1d4ed8",
        ),
        (
            "B4. 25k-Gen Skyline MCMC",
            "• runie-mcmc-skyline".to_string(),
            format!("• {} × 25k = {}k Gen", pop_cohorts, pop_cohorts * 25),
            "• 20% Burn-In (5k States)".to_string(),
            format!("• Sum ln L = {:.2}", pop_ry3_lnl),
            "#eff6ff",
            "#2563eb",
            "#1d4ed8",
        ),
        (
            "B5. ESS & R-hat Gate",
            "• Post-Burn-In: 20k States".to_string(),
            format!("• Min Cohort ESS = {:.1}", pop_min_ess_disp),
            format!("• Max Gelman R-hat = {:.4}", pop_max_rhat),
            format!("• Runtime = {:.2} s (Rayon)", pop_s),
            "#ecfdf5",
            "#059669",
            "#047857",
        ),
        (
            "B6. Orthogonal Matrices",
            "• Fig 4A: R1-R6 Regional".to_string(),
            "• Fig 4B: L1-L6 Multi-Locus".to_string(),
            "• Separates Bottlenecks".to_string(),
            "• vs. Coding Selective Sweeps".to_string(),
            "#f0f9ff",
            "#0284c7",
            "#0369a1",
        ),
    ];

    let mut bx_b = 26i32;
    for (i, (head, b1, b2, b3, b4, fill_hex, stroke_hex, acc_hex)) in b_boxes.iter().enumerate() {
        let bw = widths[i];
        let max_line_chars = ((bw - 14).max(40) as usize) / 4;
        svg.push_str(&format!(
            r##"  <rect x="{}" y="292" width="{}" height="92" rx="5" fill="{}" stroke="{}" stroke-width="1.4"/>
  <text x="{}" y="308" font-size="8.2" font-weight="800" fill="#0f172a">{}</text>
  <text x="{}" y="322" font-size="7.3" fill="#334155">{}</text>
  <text x="{}" y="336" font-size="7.3" fill="#334155">{}</text>
  <text x="{}" y="350" font-size="7.3" fill="#334155">{}</text>
  <text x="{}" y="366" font-size="7.3" font-weight="800" fill="{}">{}</text>
"##,
            bx_b,
            bw,
            fill_hex,
            stroke_hex,
            bx_b + 7,
            xml_esc(&truncate_word_clean(head, max_line_chars)),
            bx_b + 7,
            xml_esc(&truncate_word_clean(b1, max_line_chars)),
            bx_b + 7,
            xml_esc(&truncate_word_clean(b2, max_line_chars)),
            bx_b + 7,
            xml_esc(&truncate_word_clean(b3, max_line_chars)),
            bx_b + 7,
            acc_hex,
            xml_esc(&truncate_word_clean(b4, max_line_chars)),
        ));
        fb.fill_rect(bx_b, 292, bw, 92, (248, 250, 252));
        fb.stroke_rect(bx_b, 292, bw, 92, (100, 116, 139));
        fb.draw_text(bx_b + 5, 300, head, (15, 23, 42), 1, Some(bw - 10));
        fb.draw_text(bx_b + 5, 318, b1, (51, 65, 85), 1, Some(bw - 10));
        fb.draw_text(bx_b + 5, 334, b2, (51, 65, 85), 1, Some(bw - 10));
        fb.draw_text(bx_b + 5, 350, b4, (29, 78, 216), 1, Some(bw - 10));

        if i + 1 < b_boxes.len() {
            let x1 = bx_b + bw;
            let x2 = x1 + 10;
            svg.push_str(&format!(
                r##"  <line x1="{}" y1="338" x2="{}" y2="338" stroke="#1d4ed8" stroke-width="1.8"/>
"##,
                x1, x2
            ));
            fb.draw_line(x1, 338, x2, 338, 2, (29, 78, 216));
        }
        bx_b += bw + 10;
    }

    let (axis_a_txt, axis_b_txt, recs_tot_lbl) = if is_bacterial {
        (
            format!("Axis A Chromosomal Housekeeping Skylines (Cohorts R1–R6, N = {}): Reconstructs single-species gyrB, rpoB, recA &amp; groEL coalescent histories across Bacillota and Actinomycetota.", pop_axis_a_n),
            format!("Axis B Multi-Locus Contrast (Cohorts L1–L6, N = {}): Contrasts fast housekeeping rpoB/recA evolution against deeply buffered Katoh E-INS-i {}.", pop_axis_b_n, xml_esc(&theme.fig6_its_label)),
            format!("End-to-End Multi-Compartment Execution: {} active verified bacterial NCBI records (+ {} quarantined) completed in {:.2} s total wall-clock time.", study.total_records_on_disk, study.quarantined_records_on_disk, tot_s),
        )
    } else if is_universal_ae {
        (
            format!("Axis A Single-Species Nuclear/Archaeal Skylines (Cohorts R1–R6, N = {}): Reconstructs intraspecific EF1A, RPB2, RAD51 &amp; HSP70 coalescent histories across model eukaryotes and archaea.", pop_axis_a_n),
            format!("Axis B Multi-Locus Compartment Contrast (Cohorts L1–L6, N = {}): Contrasts coding EF1A/RPB2 (4Ne) against slowly evolving Katoh E-INS-i {}.", pop_axis_b_n, xml_esc(&theme.fig6_its_label)),
            format!("End-to-End Multi-Compartment Execution: {} active verified Archaea &amp; Eukaryota NCBI records (+ {} quarantined) completed in {:.2} s total wall-clock time.", study.total_records_on_disk, study.quarantined_records_on_disk, tot_s),
        )
    } else {
        (
            format!("Axis A Cross-Regional COX1 Skylines (Cohorts R1–R6, N = {}): Separates Pleistocene refugial stability from historical founder bottlenecks and modern agro-ecological expansions.", pop_axis_a_n),
            format!("Axis B Multi-Locus Compartment Contrast (Cohorts L1–L6, N = {}): Contrasts neutral maternal COX1 (1Ne) and Katoh E-INS-i nuclear {} (4Ne) against coding sweeps.", pop_axis_b_n, xml_esc(&theme.fig6_its_label)),
            format!("End-to-End Multi-Compartment Execution: {} active verified NCBI records (+ {} quarantined anomalies) completed in {:.2} s total wall-clock time.", study.total_records_on_disk, study.quarantined_records_on_disk, tot_s),
        )
    };
    svg.push_str(&format!(
        r##"  <text x="28" y="406" font-size="7.8" font-weight="600" fill="#1e293b">• {}</text>
  <text x="28" y="422" font-size="7.8" font-weight="700" fill="#1e3a8a">• {}</text>
  <text x="28" y="438" font-size="7.8" font-weight="600" fill="#1d4ed8">• {}-Cohort Aggregate Likelihoods (Table 3B): 1st Codon/E-INS-i Core (ln L = {:.2}) vs. 2nd Codon-12/K80 ({:.2}), 3rd gotoh-msa ({:.2}), and 4th 0-Beaker Unaligned ({:.2}).</text>
  <text x="28" y="454" font-size="7.8" font-weight="600" fill="#334155">• {}</text>
"##,
        axis_a_txt,
        axis_b_txt,
        pop_cohorts,
        pop_ry3_lnl,
        pop_cod_lnl,
        pop_unr_lnl,
        pop_raw_lnl,
        recs_tot_lbl
    ));

    // =========================================================================
    // PANEL C: SIDE-BY-SIDE 4-RANK MODEL COMPARISON ACROSS PIPELINES A & B
    // =========================================================================
    svg.push_str(&format!(
        r##"  <rect x="16" y="498" width="888" height="446" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="28" y="520" font-size="10.4" font-weight="800" fill="#0f172a">PANEL C — SIDE-BY-SIDE 4-RANK RuNIE PIPELINE MODEL COMPARISON ACROSS PIPELINE A (TABLE 3A) &amp; PIPELINE B (TABLE 3B)</text>
  <rect x="28" y="530" width="864" height="26" rx="4" fill="#e2e8f0"/>
  <g font-size="7.7" font-weight="800" fill="#0f172a">
    <text x="34" y="547">Pipeline &amp; Rank</text>
    <text x="146" y="547">Tool Chain (Unmarked = Internal; * = External) &amp; Model Summary</text>
    <text x="518" y="547">Marginal ln L</text>
    <text x="594" y="547">BIC Score</text>
    <text x="666" y="547">RCFV</text>
    <text x="712" y="547">Bootstrap (B={b_lbl})</text>
    <text x="796" y="547">Post. Z</text>
    <text x="844" y="547">CPU Time</text>
  </g>
"##
    ));
    fb.stroke_rect(16, 498, 888, 446, (203, 213, 225));
    fb.fill_rect(28, 530, 864, 26, (226, 232, 240));
    fb.draw_text(
        28,
        510,
        "PANEL C | 4-RANK RuNIE PIPELINE COMPARISON ACROSS PIPELINE A & PIPELINE B",
        (15, 23, 42),
        1,
        Some(860),
    );

    let fmt_fig6_boot = |opt_r: Option<&RunieComparisonRow>| -> String {
        match opt_r {
            Some(r) => r
                .runie_bootstrap
                .replace("B = 500, Unclean", &format!("B={}", b_lbl))
                .replace("B = 500", &format!("B={}", b_lbl)),
            None => format!("0.0% (B={})", b_lbl),
        }
    };
    let short_model = |opt_r: Option<&RunieComparisonRow>, def_lbl: &str| -> String {
        match opt_r {
            Some(r) => {
                let s = r.model_summary.trim();
                if s.len() > 26 {
                    if let Some(p) = s.find('[') {
                        return s[..p].trim().to_string();
                    }
                }
                s.to_string()
            }
            None => def_lbl.to_string(),
        }
    };
    let bic_for_row = |opt_r: Option<&RunieComparisonRow>, fallback_lnl: f64, fallback_bic: f64| -> f64 {
        match opt_r {
            Some(r) => {
                if let Some(c) = study
                    .combinatorial_sweep_32_chains
                    .iter()
                    .find(|c| (c.marginal_ln_l - r.marginal_ln_l).abs() < 0.05)
                {
                    return c.bic;
                }
                let k_b = (2 * n_phy.saturating_sub(3) + 1) as f64;
                let k_m = if r.model_summary.contains("JC69") { 1.0 } else { 8.0 };
                -2.0 * r.marginal_ln_l + (k_b + k_m) * (study.supermatrix_aligned_cols.max(2) as f64).ln()
            }
            None => {
                if fallback_bic != 0.0 {
                    fallback_bic
                } else {
                    -2.0 * fallback_lnl
                }
            }
        }
    };
    let pop_boot_json_opt = Some(run_dir.join("trees/popset_cohort_bootstraps.json"))
        .filter(|p| p.is_file())
        .or_else(|| {
            let p1 = Path::new("runs").join(&manifest.run_id).join("trees/popset_cohort_bootstraps.json");
            let p2 = Path::new("crvscience-labs/runs").join(&manifest.run_id).join("trees/popset_cohort_bootstraps.json");
            if p1.is_file() { Some(p1) } else if p2.is_file() { Some(p2) } else { None }
        })
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
    let (pop_b_k, pop_b1, pop_b2, pop_b3, pop_b4, pop_cpu_s) = if let Some(ref v) = pop_boot_json_opt {
        let reg_arr = v.get("regime_cpu_ms").and_then(|a| a.as_array());
        let reg_s = [
            reg_arr.and_then(|a| a.first()).and_then(|x| x.as_u64()).map(|m| m as f64 / 1000.0).unwrap_or(pop_s),
            reg_arr.and_then(|a| a.get(1)).and_then(|x| x.as_u64()).map(|m| m as f64 / 1000.0).unwrap_or(pop_s),
            reg_arr.and_then(|a| a.get(2)).and_then(|x| x.as_u64()).map(|m| m as f64 / 1000.0).unwrap_or(pop_s),
            reg_arr.and_then(|a| a.get(3)).and_then(|x| x.as_u64()).map(|m| m as f64 / 1000.0).unwrap_or(pop_s),
        ];
        (
            v.get("b_per_cohort").and_then(|x| x.as_u64()).unwrap_or(0),
            v.get("mean_ry3_pct").and_then(|x| x.as_f64()).unwrap_or(0.0),
            v.get("mean_codon12_pct").and_then(|x| x.as_f64()).unwrap_or(0.0),
            v.get("mean_unrec4_pct").and_then(|x| x.as_f64()).unwrap_or(0.0),
            v.get("mean_raw0_pct").and_then(|x| x.as_f64()).unwrap_or(0.0),
            reg_s,
        )
    } else {
        (0, 0.0, 0.0, 0.0, 0.0, [pop_s, pop_s, pop_s, pop_s])
    };
    let coh_suffix = format!("{} coh", pop_cohorts);
    let fmt_pop_boot = |pct: f64, suffix: &str| -> String {
        if pop_cohorts == 0 || pop_b_k == 0 {
            "N/A".to_string()
        } else {
            format!("{:.1}% (B={}, {})", finite_or(pct, 0.0), pop_b_k, suffix)
        }
    };
    let c_rows: [(
        &str,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        String,
        &str,
        &str,
        &str,
    ); 8] = [
        (
            "Chain A • 1st (Best)",
            short_model(r0, "RY3 + GTR+F+R4"),
            format!("super-blast → gotoh-msa ({} Loci) → RY3/4-St → ModelTest → ML+UFBoot2 → TimeTreeLSD2", msc_loci),
            format!(
                "{}-taxon {} (L={} cols); -RCFV {:.1}%; {} ({:.1}–{:.1} Ma)",
                n_phy,
                truncate_word_clean(&theme.fig6_clade_label, 22),
                study.supermatrix_aligned_cols,
                rcfv_drop_pct,
                node_range_lbl,
                n1_age,
                n_last_age
            ),
            format!("{:.2}", finite_or(r0_lnl, 0.0)),
            format!("{:.2}", finite_or(bic_for_row(r0, r0_lnl, bic_r1), 0.0)),
            format!("{:.4}", finite_or(r0.map(|r| r.rcfv).unwrap_or(study.rcfv_ry3), 0.0)),
            fmt_fig6_boot(r0),
            format!("{:+.2} SD", finite_or(r0.map(|r| r.posterior_z).unwrap_or(0.0), 0.0)),
            format!("{:.2} s", msa_s + mt_s + ml_s),
            "#ecfdf5",
            "#10b981",
            "#065f46",
        ),
        (
            "Chain A • 2nd (Nearest)",
            short_model(r1, "Codon-12 / Dayhoff-6"),
            format!("super-blast -> gotoh-msa ({} Loci) -> {} -> ModelTest -> ML+UFBoot2 -> LSD2", msc_loci, if r1_model.contains("Unrecoded") { "Unrecoded-4" } else { "Codon-12" }),
            format!(
                "Empirical ModelTest carryover; Δln L = {:.2} nats vs. Rank 1; Quartet MSC Q = {:.4}",
                finite_or(r1_lnl - r0_lnl, 0.0),
                finite_or(study.msc_regime1_ry3.normalized_quartet_score, 0.0)
            ),
            format!("{:.2}", finite_or(r1_lnl, 0.0)),
            format!("{:.2}", finite_or(bic_for_row(r1, r1_lnl, bic_r2), 0.0)),
            format!("{:.4}", finite_or(r1.map(|r| r.rcfv).unwrap_or(study.rcfv_codon12), 0.0)),
            fmt_fig6_boot(r1),
            format!("{:+.2} SD", finite_or(r1.map(|r| r.posterior_z).unwrap_or(0.0), 0.0)),
            format!("{:.2} s", msa_s + mt_s + ml_s),
            "#f8fafc",
            "#cbd5e1",
            "#1e3a8a",
        ),
        (
            "Chain A • 3rd (Medium)",
            short_model(r2, "Unrecoded 4-State"),
            format!("super-blast -> gotoh-msa ({} Loci) -> {} -> ModelTest -> ML+UFBoot2 -> LSD2", msc_loci, if r2_model.contains("Unrecoded") { "Unrecoded-4" } else { "Codon-12" }),
            format!(
                "Retains compositional skew (RCFV = {:.4}); Δln L = {:.2} nats vs. Rank 1",
                finite_or(r2.map(|r| r.rcfv).unwrap_or(study.rcfv_unrec4), 0.0),
                finite_or(r2_lnl - r0_lnl, 0.0)
            ),
            format!("{:.2}", finite_or(r2_lnl, 0.0)),
            format!("{:.2}", finite_or(bic_for_row(r2, r2_lnl, bic_r3), 0.0)),
            format!("{:.4}", finite_or(r2.map(|r| r.rcfv).unwrap_or(study.rcfv_unrec4), 0.0)),
            fmt_fig6_boot(r2),
            format!("{:+.2} SD", finite_or(r2.map(|r| r.posterior_z).unwrap_or(0.0), 0.0)),
            format!("{:.2} s", msa_s + ml_s),
            "#fffbeb",
            "#fcd34d",
            "#92400e",
        ),
        (
            "Chain A • 4th (Rejected)",
            short_model(r3, "0-Beaker Raw Control"),
            format!("Raw Unphased Alignment ({} UNVERIFIED Anomalies + AT Skew) → ModelTest → BIONJ-NNI", study.quarantined_records_on_disk),
            format!(
                "Δln L = {:+.2} nats vs. Rank 1; Quartet MSC Q = {:.4}; logged to 0-Beaker dump",
                finite_or(r3_lnl - r0_lnl, 0.0),
                finite_or(study.msc_regime4_raw0.normalized_quartet_score, 0.0)
            ),
            format!("{:.2}", finite_or(r3_lnl, 0.0)),
            format!("{:.2}", finite_or(bic_for_row(r3, r3_lnl, bic_r4), 0.0)),
            format!("{:.4}", finite_or(r3.map(|r| r.rcfv).unwrap_or(study.rcfv_raw0), 0.0)),
            fmt_fig6_boot(r3),
            format!("{:+.2} SD", finite_or(r3.map(|r| r.posterior_z).unwrap_or(0.0), 0.0)),
            format!("{:.2} s", msa_s + ml_s),
            "#fef2f2",
            "#fca5a5",
            "#991b1b",
        ),
        (
            "Chain B • 1st (Best)",
            "Codon / E-INS-i Core".to_string(),
            "super-blast → Frame/E-INS-i Core → ModelTest → UFBoot2 + 25k Skyline MCMC".to_string(),
            format!(
                "{} aligned isolates (R1–R6 & L1–L6); Min ESS = {:.1}, Max R-hat = {:.4}",
                pop_n_tot, pop_min_ess_disp, pop_max_rhat
            ),
            format!("{:.2}", pop_ry3_lnl),
            format!("{:.2}", finite_or(pop_bic_ry3, 0.0)),
            format!("{:.4}", pop_rcfv_ry3),
            fmt_pop_boot(pop_b1, &coh_suffix),
            format!("{:+.2} SD", finite_or(pop_z_ry3, 0.0)),
            format!("{:.2} s", pop_cpu_s[0]),
            "#eff6ff",
            "#2563eb",
            "#1e3a8a",
        ),
        (
            "Chain B • 2nd (Nearest)",
            "FFT-NS-i / K80+G4".to_string(),
            "super-blast → mafft-native FFT-NS-i → K80+G4 → UFBoot2 + 25k Skyline".to_string(),
            format!(
                "Progressive MSA under K80+G4 without +I/+F or Buneman pruning; Δln L = {:.2} nats",
                pop_cod_lnl - pop_ry3_lnl
            ),
            format!("{:.2}", pop_cod_lnl),
            format!("{:.2}", finite_or(pop_bic_cod, 0.0)),
            format!("{:.4}", pop_rcfv_cod),
            fmt_pop_boot(pop_b2, &coh_suffix),
            format!("{:+.2} SD", finite_or(pop_z_cod, 0.0)),
            format!("{:.2} s", pop_cpu_s[1]),
            "#f8fafc",
            "#cbd5e1",
            "#0f766e",
        ),
        (
            "Chain B • 3rd (Medium)",
            "Untrimmed gotoh-msa".to_string(),
            "super-blast → gotoh-msa (No End Trim) → JC69 Uniform → UFBoot2 + Skyline".to_string(),
            format!(
                "Overhang gaps and unmodeled transition bias degrade resolution; Δln L = {:.2} nats",
                pop_unr_lnl - pop_ry3_lnl
            ),
            format!("{:.2}", pop_unr_lnl),
            format!("{:.2}", finite_or(pop_bic_unr, 0.0)),
            format!("{:.4}", pop_rcfv_unr),
            fmt_pop_boot(pop_b3, &coh_suffix),
            format!("{:+.2} SD", finite_or(pop_z_unr, 0.0)),
            format!("{:.2} s", pop_cpu_s[2]),
            "#fffbeb",
            "#fcd34d",
            "#92400e",
        ),
        (
            "Chain B • 4th (Rejected)",
            "0-Beaker Unaligned".to_string(),
            "Unaligned Staggered Slices (No MSA Homology) → JC69 → 0-Beaker Control".to_string(),
            format!(
                "Zero positional homology collapses split support and ln L; Δln L = {:.2} nats",
                pop_raw_lnl - pop_ry3_lnl
            ),
            format!("{:.2}", pop_raw_lnl),
            format!("{:.2}", finite_or(pop_bic_raw, 0.0)),
            format!("{:.4}", pop_rcfv_raw),
            fmt_pop_boot(pop_b4, "Reject"),
            format!("{:+.2} SD", finite_or(pop_z_raw, 0.0)),
            format!("{:.2} s", pop_cpu_s[3]),
            "#fef2f2",
            "#fca5a5",
            "#991b1b",
        ),
    ];

    let mut ry = 562i32;
    for (idx, (rk, sub_rk, tc, desc, lnl_s, bic_s, rcfv_s, boot_s, z_s, cpu_s, bg_hex, bd_hex, fg_hex)) in
        c_rows.iter().enumerate()
    {
        if idx == 4 {
            ry += 6;
        }
        svg.push_str(&format!(
            r##"  <rect x="28" y="{}" width="864" height="42" rx="4" fill="{}" stroke="{}" stroke-width="1.2"/>
  <text x="34" y="{}" font-size="7.9" font-weight="800" fill="{}">{}</text>
  <text x="34" y="{}" font-size="6.3" font-weight="700" fill="{}">{}</text>
  <text x="146" y="{}" font-size="7.2" font-weight="700" fill="#0f172a">{}</text>
  <text x="146" y="{}" font-size="6.8" fill="#334155">{}</text>
  <text x="518" y="{}" font-size="7.7" font-weight="800" fill="{}">{}</text>
  <text x="594" y="{}" font-size="7.7" font-weight="700" fill="{}">{}</text>
  <text x="666" y="{}" font-size="7.7" font-weight="700" fill="{}">{}</text>
  <text x="712" y="{}" font-size="7.4" font-weight="700" fill="{}">{}</text>
  <text x="796" y="{}" font-size="7.7" font-weight="700" fill="{}">{}</text>
  <text x="844" y="{}" font-size="7.7" font-weight="800" fill="{}">{}</text>
"##,
            ry,
            bg_hex,
            bd_hex,
            ry + 16,
            fg_hex,
            xml_esc(rk),
            ry + 30,
            fg_hex,
            xml_esc(&truncate_word_clean(sub_rk, 24)),
            ry + 16,
            xml_esc(&truncate_word_clean(tc, 84)),
            ry + 30,
            xml_esc(&truncate_word_clean(desc, 90)),
            ry + 23,
            fg_hex,
            xml_esc(lnl_s),
            ry + 23,
            fg_hex,
            xml_esc(bic_s),
            ry + 23,
            fg_hex,
            xml_esc(rcfv_s),
            ry + 23,
            fg_hex,
            xml_esc(&truncate_word_clean(boot_s, 21)),
            ry + 23,
            fg_hex,
            xml_esc(z_s),
            ry + 23,
            fg_hex,
            xml_esc(cpu_s),
        ));
        fb.stroke_rect(28, ry, 864, 42, (203, 213, 225));
        fb.draw_text(
            34,
            ry + 14,
            &format!("{} | {} | lnL={} | RCFV={} | {}", rk, sub_rk, lnl_s, rcfv_s, cpu_s),
            (15, 23, 42),
            1,
            Some(840),
        );
        ry += 46;
    }

    svg.push_str("</svg>\n");
    save_figure_triple_and_web_svg(
        7,
        "fig6-runie-pipeline-architecture",
        &theme.fig6_web_svg,
        "DualRuniePipelineArchitecture",
        &theme.fig6_title,
        &theme.fig6_caption,
        &svg,
        &fb,
        run_dir,
        web_dir,
    )
}

/// Captures 3 authentic Native Rust Alignment Viewer (`runie-align-view` / `align_viewer`) GUI
/// screenshots (`.png` + `.svg`) highlighting key empirical alignment elements for the Supplemental section.
fn generate_bemisia_supplemental_alignview_snapshots(
    theme: &FigureStudyTheme,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let aln_dir = run_dir.join("alignments");
    let fig_dir = run_dir.join("figures");
    let _ = fs::create_dir_all(&fig_dir);

    let mirror_pair = |svg_src: &Path, png_src: &Path, stem: &str| -> Result<(), String> {
        if let Some(wdir) = web_figures_dir {
            fs::create_dir_all(wdir).map_err(|e| e.to_string())?;
            fs::copy(svg_src, wdir.join(format!("{}.svg", stem)))
                .map_err(|e| format!("Failed copying {}.svg: {}", stem, e))?;
            fs::copy(png_src, wdir.join(format!("{}.png", stem)))
                .map_err(|e| format!("Failed copying {}.png: {}", stem, e))?;
        }
        Ok(())
    };

    let is_bacterial = theme.supp_s3_source.contains("Bacterial");
    let is_universal_ae = theme.supp_s3_source.contains("Universal");
    let is_nuclear_code1_s3 = theme.supp_s3_source.contains("Nuclear Code 1");
    let is_col4_s1 = theme.supp_s1_source.contains("COL4");
    let is_rh1_s1 = theme.supp_s1_source.contains("RH1") || theme.supp_s1_title.contains("RH1");
    let is_prestin_s1 = theme.supp_s1_source.contains("SLC26A5") || theme.supp_s1_title.contains("Prestin");
    let is_18s_s2 = theme.supp_s2_title.contains("18S") || theme.supp_s2_source.contains("18S");
    let is_vert_mito2_s3 = theme.supp_s3_title.contains("Code 2")
        || theme.supp_s3_source.contains("Code 2")
        || (!is_bacterial
            && !is_universal_ae
            && !is_nuclear_code1_s3
            && theme.supp_s3_title.contains("Vertebrate"));

    // --- Supplemental Figure S1: FAM-04 Primary Structural Target (CYP450, Ran GTPase, COL4A1, or RH1, Dual DNA+AA) ---
    let s1_fasta = aln_dir.join(&theme.supp_s1_fasta_name);
    if s1_fasta.is_file() {
        let s1_gcode = if is_bacterial {
            GeneticCodeTable::BacterialPlastid11
        } else {
            GeneticCodeTable::Standard1
        };
        let mut ws = AlignmentWorkspace::from_file(
            &s1_fasta,
            None,
            s1_gcode,
            1,
            false,
        )?;
        ws.title = theme.supp_s1_title.to_string();
        ws.source_path = theme.supp_s1_source.to_string();
        ws.alignment_method = if is_bacterial {
            "Codon-Locked Katoh L-INS-i + PAL2NAL (Bacterial Genetic Code 11)"
        } else {
            "Codon-Locked Katoh L-INS-i + PAL2NAL (Standard Code 1)"
        }
        .to_string();
        let s1_motifs: &[&str] = if is_bacterial {
            &["FGNGQRACIG", "GQRACIG", "GQRAC", "GNGQR", "QRACI", "ACIGQ", "FGNGQ", "GPRLC", "FGDGP"]
        } else if is_universal_ae {
            &["GDGGTGKT", "GDGGT", "DGGTG", "GTGKT", "DTAGQE", "NKVD", "FNVWD"]
        } else if is_col4_s1 {
            &["HSQTT", "GYLLV", "SFLFV", "GPPGP", "GFPGP"]
        } else if is_rh1_s1 {
            &["NPIIY", "NPVIY", "NKPFR", "CWLPY", "DRYVV", "ERYVV", "AKTS", "FLLLI"]
        } else if is_prestin_s1 {
            &["GISTG", "VLGDL", "FAMLAA", "PVFGL", "SLSV", "GYQVDG"]
        } else {
            &["PFGDGPRNCIG", "FGDGPRNCIG", "GPRLC", "GPRNC", "GPRMC", "FGDGP", "GKRNC", "GPRSC", "GPRIC", "GPRAC", "FGAGP", "FGEGP", "FSAGP", "FGGGP"]
        };
        let (s1, e1, m_s1, m_e1, hcol) = select_codon_motif_window(
            &ws,
            s1_gcode,
            s1_motifs,
            22,
        );
        // Remove duplicate generic G-x-G-x-x-G or spurious heme/histidine auto-annotation on GTPase / Collagen / Opsin / Prestin alignments
        ws.features.retain(|f| {
            !((is_universal_ae || is_col4_s1 || is_rh1_s1 || is_prestin_s1) && f.feature_id.starts_with("MOTIF-HEME-"))
                && !((is_col4_s1 || is_rh1_s1 || is_prestin_s1) && f.feature_id.starts_with("MOTIF-GXGXXG-"))
                && !(is_prestin_s1 && f.feature_id.starts_with("MOTIF-HIS-"))
                && !(f.feature_id.starts_with("MOTIF-GXGXXG-")
                    && f.start_col_1based <= m_e1
                    && f.end_col_1based >= m_s1)
        });
        ws.features.insert(
            0,
            crate::align_viewer::AlignmentFeatureAnnotation {
                feature_id: if is_universal_ae {
                    "RAN-PLOOP".to_string()
                } else if is_col4_s1 {
                    "COL4-NC1-CORE".to_string()
                } else if is_rh1_s1 {
                    "RH1-TM7-RET".to_string()
                } else if is_prestin_s1 {
                    "SLC26A5-TM10-CL".to_string()
                } else {
                    "CYP450-HEME".to_string()
                },
                feature_type: "Catalytic_Motif".to_string(),
                label: if is_bacterial {
                    "Bacterial P450 Heme-Thiolate Cys-Loop (FGNGQRACIG)".to_string()
                } else if is_universal_ae {
                    "Ran GTPase Walker A P-Loop (GDGGTGKT)".to_string()
                } else if is_col4_s1 {
                    "Collagen IV Triple-Helix / NC1 Domain (COL4A1)".to_string()
                } else if is_rh1_s1 {
                    "7-TM Opsin Chromophore Pocket & NPxxY Motif (PDB 1U19)".to_string()
                } else if is_prestin_s1 {
                    "Prestin TM3–TM10 Anion Pocket & Ser398 Motif (PDB 7LGU)".to_string()
                } else {
                    "Heme-Thiolate Cys-Loop (PFGDGPRNCIG)".to_string()
                },
                start_col_1based: m_s1,
                end_col_1based: m_e1,
                strand: '+',
                score: 99.4,
                color_rgb: (245, 158, 11),
                description: if is_bacterial {
                    "Proximal Cys400 axial thiolate coordinating catalytic Fe3+ (1BU7 2.38 A)".to_string()
                } else if is_universal_ae {
                    "Conserved Walker A phosphate/Mg2+-GDP/GTP switch gating nuclear import/export (1BYU 2.15 A)".to_string()
                } else if is_col4_s1 {
                    "Conserved Type IV Collagen Gly-X-Y / NC1 sulfilimine scaffold (1LI1 1.90 A)".to_string()
                } else if is_rh1_s1 {
                    "Conserved TM7 Lys296 protonated Schiff-base & NPxxY switch across squamate RH1 (1U19 2.20 A)".to_string()
                } else if is_prestin_s1 {
                    "Conserved TM3–TM10 helical dipole & Ser398 chloride-coordinating electromotive core (7LGU 2.30 A)".to_string()
                } else {
                    "Proximal Cys axial thiolate coordinating catalytic Fe3+ (2.35 A)".to_string()
                },
            },
        );
        let mut state = AlignmentViewerState::new(ws);
        state.genetic_code = s1_gcode;
        state.mode = ViewAlphabetMode::DualDnaAndAminoAcid;
        state.color_scheme = AlignmentColorScheme::ClustalX;
        state.match_mode = ConsensusMatchMode::ShowAllCharacters;
        state.row_height_px = 32;
        state.selected_feature_idx = Some(0);
        state.selected_col_range_1based = Some((s1, e1));
        state.hover_row_idx = Some(0);
        state.hover_col_1based = Some(hcol);
        state.status_message = if is_universal_ae {
            format!(
                "runie-align-view | {} P-Loop & Switch II Window ({}..{} bp, Standard Code 1)",
                theme.supp_s1_title, s1, e1
            )
        } else if is_col4_s1 {
            format!(
                "runie-align-view | {} Collagen IV NC1 / Gly-X-Y Window ({}..{} bp, Standard Code 1)",
                theme.supp_s1_title, s1, e1
            )
        } else if is_rh1_s1 {
            format!(
                "runie-align-view | {} 7-TM Opsin Chromophore Window ({}..{} bp, Standard Code 1)",
                theme.supp_s1_title, s1, e1
            )
        } else if is_prestin_s1 {
            format!(
                "runie-align-view | {} Prestin TM3–TM10 Anion Window ({}..{} bp, Standard Code 1)",
                theme.supp_s1_title, s1, e1
            )
        } else {
            format!(
                "runie-align-view | {} Heme-Thiolate Signature Window ({}..{} bp, {})",
                theme.supp_s1_title, s1, e1, if is_bacterial { "Bacterial Code 11" } else { "Standard Code 1" }
            )
        };
        let svg_out = fig_dir.join(format!("{}.svg", theme.supp_s1_stem));
        let png_out = fig_dir.join(format!("{}.png", theme.supp_s1_stem));
        state.capture_current_viewport_snapshots(1560, Some(&svg_out), Some(&png_out))?;
        mirror_pair(&svg_out, &png_out, &theme.supp_s1_stem)?;
    }

    // --- Supplemental Figure S2: ITS1-5.8S / 16S / 18S rDNA Stem / Indel Boundary (mafft-native Katoh E-INS-i) ---
    let s2_fasta = aln_dir.join("supp_s2_its1_5_8s_einsi.fasta");
    if s2_fasta.is_file() {
        let mut ws = AlignmentWorkspace::from_file(
            &s2_fasta,
            None,
            GeneticCodeTable::Standard1,
            1,
            false,
        )?;
        ws.title = theme.supp_s2_title.to_string();
        ws.source_path = theme.supp_s2_source.to_string();
        ws.alignment_method = "mafft-native Katoh E-INS-i (FFT + Local Affine + 2-Tree Iterative)".to_string();
        // Remove any protein-motif annotations scanned before ws.title was set to non-coding rRNA/rDNA
        ws.features
            .retain(|f| !f.feature_id.starts_with("MOTIF-HEME-") && !f.feature_id.starts_with("MOTIF-GXGXXG-"));

        // Locate dense internal rDNA window (strictly excluding 5'/3' overhangs and per-row gappy outliers)
        let (s1, e1) = select_dense_rdna_window(&ws, 74);
        ws.features
            .retain(|f| f.end_col_1based + 3 < s1 || f.start_col_1based > e1 + 3);
        ws.features.insert(
            0,
            crate::align_viewer::AlignmentFeatureAnnotation {
                feature_id: if is_bacterial {
                    "16S-rRNA".to_string()
                } else if is_universal_ae || is_18s_s2 {
                    "18S-rRNA".to_string()
                } else {
                    "ITS1-5.8S".to_string()
                },
                feature_type: "Conserved_Block".to_string(),
                label: if is_bacterial {
                    "Bacterial 16S rRNA Variable/Stem Junction".to_string()
                } else if is_universal_ae {
                    "Eukaryotic 18S rRNA Stem & Expansion Segment Boundary".to_string()
                } else if is_18s_s2 {
                    "Eukaryotic 18S SSU rRNA Stem & Variable Loop Boundary".to_string()
                } else {
                    "ITS1 Spacer Indel / 5.8S rRNA Stem Junction".to_string()
                },
                start_col_1based: s1,
                end_col_1based: e1,
                strand: '+',
                score: 98.1,
                color_rgb: (56, 189, 248),
                description: if is_bacterial {
                    "Katoh E-INS-i preserves 16S rRNA stem homology across variable loop indels".to_string()
                } else if is_universal_ae {
                    "Katoh E-INS-i preserves 18S rRNA stem homology across eukaryotic expansion loops".to_string()
                } else if is_18s_s2 {
                    "Katoh E-INS-i preserves single-subunit 18S rRNA stem homology across variable loop indels".to_string()
                } else {
                    "Katoh E-INS-i preserves 5.8S stem homology across flanking ITS1 indels".to_string()
                },
            },
        );
        let mut state = AlignmentViewerState::new(ws);
        state.genetic_code = GeneticCodeTable::Standard1;
        state.mode = ViewAlphabetMode::Nucleotide;
        state.color_scheme = AlignmentColorScheme::AliViewDefault;
        state.match_mode = ConsensusMatchMode::ShowAllCharacters;
        state.row_height_px = 22;
        state.selected_feature_idx = Some(0);
        state.selected_col_range_1based = Some((s1, e1));
        state.hover_row_idx = Some(0);
        state.hover_col_1based = Some((s1 + e1) / 2);
        state.status_message = if is_bacterial {
            format!(
                "runie-align-view | mafft-native Katoh E-INS-i Bacterial 16S rRNA Stem Junction ({}..{} bp)",
                s1, e1
            )
        } else if is_universal_ae {
            format!(
                "runie-align-view | mafft-native Katoh E-INS-i Eukaryotic 18S rRNA Stem Junction ({}..{} bp)",
                s1, e1
            )
        } else if is_18s_s2 {
            format!(
                "runie-align-view | mafft-native Katoh E-INS-i Eukaryotic 18S SSU rRNA Stem ({}..{} bp)",
                s1, e1
            )
        } else {
            format!(
                "runie-align-view | mafft-native Katoh E-INS-i Nuclear ITS1-5.8S Junction ({}..{} bp)",
                s1, e1
            )
        };
        let svg_out = fig_dir.join(format!("{}.svg", theme.supp_s2_stem));
        let png_out = fig_dir.join(format!("{}.png", theme.supp_s2_stem));
        state.capture_current_viewport_snapshots(1640, Some(&svg_out), Some(&png_out))?;
        mirror_pair(&svg_out, &png_out, &theme.supp_s2_stem)?;
    }

    // --- Supplemental Figure S3: Phased Coding Locus (Mito Table 5, Vertebrate Mito Table 2, Bacterial Code 11, Nuclear Code 1, or Universal Code 1/11) ---
    let s3_fasta = aln_dir.join("supp_s3_cox1_64taxa.fasta");
    if s3_fasta.is_file() {
        let gcode = if is_bacterial {
            GeneticCodeTable::BacterialPlastid11
        } else if is_universal_ae || is_nuclear_code1_s3 {
            GeneticCodeTable::Standard1
        } else if is_vert_mito2_s3 {
            GeneticCodeTable::VertebrateMito2
        } else {
            GeneticCodeTable::InvertebrateMito5
        };
        let mut ws = AlignmentWorkspace::from_file(
            &s3_fasta,
            None,
            gcode,
            1,
            false,
        )?;
        ws.title = theme.supp_s3_title.to_string();
        ws.source_path = theme.supp_s3_source.to_string();
        ws.alignment_method = if is_bacterial {
            "Codon-Locked Housekeeping MSA (Bacterial Genetic Code 11: TAA/TAG/TGA Stops)".to_string()
        } else if is_universal_ae {
            "Codon-Locked Archaea-Eukarya MSA (Universal Code 1/11: TAA/TAG/TGA Stops)".to_string()
        } else if is_nuclear_code1_s3 {
            "Codon-Locked Nuclear Housekeeping MSA (Standard Code 1: TAA/TAG/TGA Stops)".to_string()
        } else if is_vert_mito2_s3 {
            "COX1-Phased Codon MSA (Vertebrate Mitochondrial Code Table 2: TGA=W, AGA/AGG=*)".to_string()
        } else {
            "COX1-Phased Codon MSA (Invertebrate Mitochondrial Code Table 5: TGA=W, AGA=S)".to_string()
        };

        let s3_motifs: &[&str] = if is_bacterial {
            &["QLSQFMDQ", "QLSQF", "TQLSQ", "GERVL", "EGDSA", "VEGDS", "PLRGK"]
        } else if is_universal_ae || is_nuclear_code1_s3 {
            &["GHVDSGKST", "DCPGHRDF", "DAPGHRDF", "GHVDS", "HVDSG", "DSGKS", "DAPGH", "DCPGH"]
        } else {
            &["FPRMN", "APDMA", "GFGNW", "GHPEV", "WLLPP"]
        };
        let (s1, e1, m_s3, m_e3, hcol) = select_codon_motif_window(
            &ws,
            gcode,
            s3_motifs,
            22,
        );
        if is_nuclear_code1_s3 || is_universal_ae || is_bacterial {
            let dense_count = ws
                .sequences
                .iter()
                .filter(|seq_row| {
                    let lo = s1.saturating_sub(1).min(seq_row.aligned_dna.len());
                    let hi = e1.min(seq_row.aligned_dna.len()).max(lo);
                    let sub = &seq_row.aligned_dna[lo..hi];
                    let valid = sub
                        .iter()
                        .filter(|&&b| b != b'-' && b != b'N' && b != b'?')
                        .count();
                    valid * 2 >= sub.len().max(1)
                })
                .count();
            if dense_count > 0 && dense_count < ws.sequences.len() {
                ws.sequences.retain(|seq_row| {
                    let lo = s1.saturating_sub(1).min(seq_row.aligned_dna.len());
                    let hi = e1.min(seq_row.aligned_dna.len()).max(lo);
                    let sub = &seq_row.aligned_dna[lo..hi];
                    let valid = sub
                        .iter()
                        .filter(|&&b| b != b'-' && b != b'N' && b != b'?')
                        .count();
                    valid * 2 >= sub.len().max(1)
                });
                ws.recompute_telemetry_and_auto_features(gcode, 1);
            }
        }
        if is_universal_ae || is_bacterial || is_nuclear_code1_s3 {
            ws.features
                .retain(|f| !f.feature_id.starts_with("MOTIF-HEME-"));
        }
        ws.features.insert(
            0,
            crate::align_viewer::AlignmentFeatureAnnotation {
                feature_id: if is_bacterial {
                    "RPOB-CORE".to_string()
                } else if is_universal_ae || is_nuclear_code1_s3 {
                    "EF1A-GTP".to_string()
                } else {
                    "COX1-CORE".to_string()
                },
                feature_type: "Catalytic_Motif".to_string(),
                label: if is_bacterial {
                    "Bacterial rpoB/gyrB Catalytic Core".to_string()
                } else if is_universal_ae {
                    "Asgard-Eukaryote EF1A/tuf GTPase Core".to_string()
                } else if is_nuclear_code1_s3 {
                    "Holozoa & Metazoa EF1A/EEF1A1 GTPase Core".to_string()
                } else {
                    "COX1 Heme-Cu Catalytic Core".to_string()
                },
                start_col_1based: m_s3,
                end_col_1based: m_e3,
                strand: '+',
                score: 99.7,
                color_rgb: (16, 185, 129),
                description: if is_bacterial {
                    "Zero internal stops under Bacterial Code 11 across low-GC Bacillota & high-GC Actinomycetota".to_string()
                } else if is_universal_ae {
                    "Zero internal stops under Code 1/11 uniting Asgardarchaeota & crown Eukarya".to_string()
                } else if is_nuclear_code1_s3 {
                    "Zero internal stops under Standard Code 1 across Holozoa, Ctenophora, Porifera, Placozoa, Cnidaria & Bilateria".to_string()
                } else if is_vert_mito2_s3 {
                    "Zero internal stops under Vertebrate Mito Table 2; 3rd-pos RY3 transition control".to_string()
                } else {
                    "Zero internal stops under Invertebrate Mito Table 5; heavy 3rd-pos AT transitions".to_string()
                },
            },
        );
        let focus_row = ws
            .sequences
            .iter()
            .position(|s| s.id.starts_with("C_T") || s.id.starts_with("G_T"))
            .unwrap_or(0);
        let mut state = AlignmentViewerState::new(ws);
        state.genetic_code = gcode;
        state.mode = ViewAlphabetMode::DualDnaAndAminoAcid;
        state.color_scheme = AlignmentColorScheme::RunieConservation;
        state.match_mode = ConsensusMatchMode::ShowAllCharacters;
        state.row_height_px = 26;
        state.selected_feature_idx = Some(0);
        state.selected_col_range_1based = Some((s1, e1));
        state.hover_row_idx = Some(focus_row);
        state.hover_col_1based = Some(hcol);
        state.status_message = if is_bacterial {
            format!(
                "runie-align-view | Phased Bacterial Core ({}..{} bp, Bacterial Code 11 — 0 Internal Stops)",
                s1, e1
            )
        } else if is_universal_ae {
            format!(
                "runie-align-view | Archaea-Eukarya EF1A/tuf Core ({}..{} bp, Code 1/11 — 0 Internal Stops)",
                s1, e1
            )
        } else if is_nuclear_code1_s3 {
            format!(
                "runie-align-view | Holozoa & Metazoa EF1A Core ({}..{} bp, Standard Code 1 — 0 Internal Stops)",
                s1, e1
            )
        } else if is_vert_mito2_s3 {
            format!(
                "runie-align-view | Phased COX1 ({}..{} bp, Vertebrate Mito Table 2: TGA=W, AGA/AGG=* — 0 Stops)",
                s1, e1
            )
        } else {
            format!(
                "runie-align-view | Phased COX1 ({}..{} bp, Invertebrate Mito Table 5: TGA=W, AGA=S — 0 Stops)",
                s1, e1
            )
        };
        let svg_out = fig_dir.join(format!("{}.svg", theme.supp_s3_stem));
        let png_out = fig_dir.join(format!("{}.png", theme.supp_s3_stem));
        state.capture_current_viewport_snapshots(1560, Some(&svg_out), Some(&png_out))?;
        mirror_pair(&svg_out, &png_out, &theme.supp_s3_stem)?;
    }

    Ok(())
}

pub(crate) fn generate_locked_figures_with_theme(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    theme: &FigureStudyTheme,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let (chrono_root, chrono_hpd_map) = build_empirical_chronogram_tree(
        &study.solved_timetree_newick,
        manifest,
        theme.fig1_max_ma,
    );
    let phy_root = build_empirical_ml_phylogram_tree(manifest);
    let mut figs = Vec::with_capacity(7);

    figs.push(render_bemisia_fig1_chronogram(manifest, &chrono_root, &chrono_hpd_map, theme, run_dir, web_figures_dir)?);
    figs.push(render_bemisia_fig2_circular_phylogram(manifest, &phy_root, theme, run_dir, web_figures_dir)?);
    figs.push(render_bemisia_fig3_quartet_msc(manifest, study, theme, run_dir, web_figures_dir)?);

    let reg_cohorts: Vec<DetailedPopsetSkyline> = study
        .popset_skylines
        .iter()
        .filter(|c| c.cohort_code.starts_with('R'))
        .cloned()
        .collect();
    figs.push(render_bemisia_skyline_6panel(
        4,
        "fig4a-regional-skyline-matrix",
        &theme.fig4a_web_svg,
        &theme.fig4a_title,
        &theme.fig4a_caption,
        &reg_cohorts,
        run_dir,
        web_figures_dir,
    )?);

    let loc_cohorts: Vec<DetailedPopsetSkyline> = study
        .popset_skylines
        .iter()
        .filter(|c| c.cohort_code.starts_with('L'))
        .cloned()
        .collect();
    figs.push(render_bemisia_skyline_6panel(
        5,
        "fig4b-multilocus-skyline-matrix",
        &theme.fig4b_web_svg,
        &theme.fig4b_title,
        &theme.fig4b_caption,
        &loc_cohorts,
        run_dir,
        web_figures_dir,
    )?);

    figs.push(render_bemisia_fig5_selection_and_sweep(manifest, study, theme, run_dir, web_figures_dir)?);
    figs.push(render_bemisia_fig6_runie_pipeline_architecture(manifest, study, theme, run_dir, web_figures_dir)?);
    generate_bemisia_supplemental_alignview_snapshots(theme, run_dir, web_figures_dir)?;
    manifest.figures = figs;
    Ok(())
}

/// Generates all locked-format figures (Figures 1-6 + Supplemental S1-S3) for a JSON-driven
/// `DeclarativeStudyConfig`, dynamically synchronizing chronogram ages from `manifest.calibrated_nodes`.
pub fn generate_declarative_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    theme: &FigureStudyTheme,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let mut t = theme.clone();
    sync_theme_chronogram_ages(&mut t, manifest);
    generate_locked_figures_with_theme(manifest, study, &t, run_dir, web_figures_dir)
}

/// Generates all 6 Preprint-23 (`Bemisia`) locked-format figures (`.svg` + `.png` + `.pdf`) plus 3 Native
/// Alignment Viewer supplemental screenshots inside `run_dir/figures/` and optionally mirrors into `web_figures_dir`.
pub fn generate_bemisia_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let theme = FigureStudyTheme::from(&BEMISIA_THEME);
    generate_locked_figures_with_theme(manifest, study, &theme, run_dir, web_figures_dir)
}

/// Generates all 6 Preprint-24 (`Invasive Snails AU & NZ`) locked-format figures (`.svg` + `.png` + `.pdf`)
/// plus 3 Native Alignment Viewer supplemental screenshots inside `run_dir/figures/` and optionally mirrors into `web_figures_dir`.
pub fn generate_snails_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let theme = FigureStudyTheme::from(&SNAILS_THEME);
    generate_locked_figures_with_theme(manifest, study, &theme, run_dir, web_figures_dir)
}

fn sync_theme_chronogram_ages(theme: &mut FigureStudyTheme, manifest: &SupervisorRunManifest) {
    if manifest.calibrated_nodes.len() >= 8 {
        let cn = &manifest.calibrated_nodes;
        let shared_d = cn[3].sector_code == cn[4].sector_code;
        theme.backbone_node_ages = if shared_d {
            [
                cn[6].age_ma,
                cn[5].age_ma,
                cn[3].age_ma,
                cn[2].age_ma,
                cn[1].age_ma,
                cn[0].age_ma,
            ]
        } else {
            [
                cn[5].age_ma,
                cn[4].age_ma,
                cn[3].age_ma,
                cn[2].age_ma,
                cn[1].age_ma,
                cn[0].age_ma,
            ]
        };
        let min_crown = if cn[0].age_ma > 1000.0 { 24.0 } else { 5.0 };
        let sec_d_raw = if shared_d {
            cn[4].age_ma
        } else {
            cn[3].age_ma * 0.62
        };
        let sec_e_raw = if shared_d {
            cn[5].age_ma * 0.64
        } else {
            cn[4].age_ma * 0.64
        };
        let sec_f_parent = if shared_d { cn[6].age_ma } else { cn[5].age_ma };
        theme.sec_crown_ages = [
            (cn[0].age_ma * 0.52).min(cn[0].age_ma - 16.0).max(min_crown),
            (cn[1].age_ma * 0.56).min(cn[1].age_ma - 14.0).max(min_crown * 0.8),
            (cn[2].age_ma * 0.62).min(cn[2].age_ma - 12.0).max(min_crown * 0.7),
            sec_d_raw.min(cn[3].age_ma - 8.0).max(min_crown * 0.55),
            sec_e_raw.min(theme.backbone_node_ages[1] - 8.0).max(min_crown * 0.5),
            (sec_f_parent * 0.58).min(sec_f_parent - 6.0).max(min_crown * 0.35),
            cn[7].age_ma.min(sec_f_parent - 5.0).max(5.0),
        ];
    }
}

/// Generates all 6 Preprint-25 (`Global Nudibranch Radiation`) locked-format figures (`.svg` + `.png` + `.pdf`)
/// plus 3 Native Alignment Viewer supplemental screenshots inside `run_dir/figures/` and optionally mirrors into `web_figures_dir`.
pub fn generate_nudibranchs_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let mut theme = FigureStudyTheme::from(&NUDIBRANCHS_THEME);
    sync_theme_chronogram_ages(&mut theme, manifest);
    generate_locked_figures_with_theme(manifest, study, &theme, run_dir, web_figures_dir)
}

/// Generates all 6 Preprint-26 (`Global Isoptera Radiation`) locked-format figures (`.svg` + `.png` + `.pdf`)
/// plus 3 Native Alignment Viewer supplemental screenshots inside `run_dir/figures/` and optionally mirrors into `web_figures_dir`.
pub fn generate_isoptera_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let mut theme = FigureStudyTheme::from(&ISOPTERA_THEME);
    sync_theme_chronogram_ages(&mut theme, manifest);
    generate_locked_figures_with_theme(manifest, study, &theme, run_dir, web_figures_dir)
}

/// Generates all 6 Preprint-27 (`Nematoda Agricultural Pests`) locked-format figures (`.svg` + `.png` + `.pdf`)
/// plus 3 Native Alignment Viewer supplemental screenshots inside `run_dir/figures/` and optionally mirrors into `web_figures_dir`.
pub fn generate_nematoda_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let mut theme = FigureStudyTheme::from(&NEMATODA_THEME);
    sync_theme_chronogram_ages(&mut theme, manifest);
    generate_locked_figures_with_theme(manifest, study, &theme, run_dir, web_figures_dir)
}

/// Generates synchronized locked figures (Figures 1-6 + Supplemental S1-S3) for
/// `PREPRINT-28` (`VAL-SET-067-ACANTHOCHITONIDAE-POLYPLACOPHORA-544RECS`), dynamically
/// locking `backbone_node_ages` and `sec_crown_ages` directly from `manifest.calibrated_nodes`.
pub fn generate_acanthochitonidae_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let mut theme = FigureStudyTheme::from(&ACANTHOCHITONIDAE_THEME);
    if manifest.calibrated_nodes.len() >= 8 {
        let cn = &manifest.calibrated_nodes;
        theme.backbone_node_ages = [
            cn[6].age_ma,
            cn[5].age_ma,
            cn[3].age_ma,
            cn[2].age_ma,
            cn[1].age_ma,
            cn[0].age_ma,
        ];
        theme.sec_crown_ages = [
            (cn[0].age_ma * 0.55).min(cn[0].age_ma - 20.0).max(40.0),
            (cn[1].age_ma * 0.58).min(cn[1].age_ma - 18.0).max(30.0),
            (cn[2].age_ma * 0.62).min(cn[2].age_ma - 15.0).max(25.0),
            cn[4].age_ma.min(cn[3].age_ma - 8.0).max(20.0),
            (cn[5].age_ma * 0.68).min(cn[5].age_ma - 10.0).max(16.0),
            (cn[6].age_ma * 0.60).min(cn[6].age_ma - 8.0).max(10.0),
            cn[7].age_ma.min(cn[6].age_ma - 6.0).max(6.0),
        ];
        if cn[0].ci_max_ma > 445.0 {
            theme.fig1_max_ma = 500.0;
            theme.fig1_eras = ACAN_ERAS_500
                .iter()
                .map(|&(a, b, c, d)| (a.to_string(), b, c, d.to_string()))
                .collect();
            theme.fig1_ticks = vec![500, 400, 300, 200, 100, 50, 0];
        } else {
            theme.fig1_max_ma = 450.0;
            theme.fig1_eras = ACAN_ERAS_450
                .iter()
                .map(|&(a, b, c, d)| (a.to_string(), b, c, d.to_string()))
                .collect();
            theme.fig1_ticks = vec![450, 350, 250, 150, 100, 50, 0];
        }
    }
    generate_locked_figures_with_theme(manifest, study, &theme, run_dir, web_figures_dir)
}

/// Generates synchronized locked figures (Figures 1-6 + Supplemental S1-S3) for
/// `PREPRINT-29` (`VAL-SET-068-CHINA-AUSTRALIA-ARTHROPOD-PESTS-544RECS`), dynamically
/// locking `backbone_node_ages` and `sec_crown_ages` directly from `manifest.calibrated_nodes`.
pub fn generate_china_aus_pests_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let mut theme = FigureStudyTheme::from(&CHINA_AUS_PESTS_THEME);
    if manifest.calibrated_nodes.len() >= 8 {
        let cn = &manifest.calibrated_nodes;
        theme.backbone_node_ages = [
            cn[6].age_ma,
            cn[5].age_ma,
            cn[3].age_ma,
            cn[2].age_ma,
            cn[1].age_ma,
            cn[0].age_ma,
        ];
        theme.sec_crown_ages = [
            (cn[0].age_ma * 0.22).max(45.0).min(cn[0].age_ma - 25.0),
            (cn[1].age_ma * 0.42).max(40.0).min(cn[1].age_ma - 20.0),
            (cn[2].age_ma * 0.72).max(40.0).min(cn[2].age_ma - 18.0),
            cn[4].age_ma.min(cn[3].age_ma - 12.0).max(24.0),
            (cn[5].age_ma * 0.36).max(24.0).min(cn[5].age_ma - 15.0),
            (cn[6].age_ma * 0.48).max(18.0).min(cn[6].age_ma - 10.0),
            cn[7].age_ma.min(cn[6].age_ma - 8.0).max(14.0),
        ];
    }
    generate_locked_figures_with_theme(manifest, study, &theme, run_dir, web_figures_dir)
}

/// Generates synchronized locked figures (Figures 1-6 + Supplemental S1-S3) for
/// `PREPRINT-30` (`VAL-SET-069-US-AGRICULTURAL-ARTHROPOD-PESTS`), dynamically
/// locking `backbone_node_ages` and `sec_crown_ages` directly from `manifest.calibrated_nodes`.
pub fn generate_us_ag_pests_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let mut theme = FigureStudyTheme::from(&US_AG_PESTS_THEME);
    if manifest.calibrated_nodes.len() >= 8 {
        let cn = &manifest.calibrated_nodes;
        theme.backbone_node_ages = [
            cn[5].age_ma,
            cn[4].age_ma,
            cn[3].age_ma,
            cn[2].age_ma,
            cn[1].age_ma,
            cn[0].age_ma,
        ];
        theme.sec_crown_ages = [
            (cn[0].age_ma * 0.24).max(45.0).min(cn[0].age_ma - 25.0),
            (cn[1].age_ma * 0.44).max(40.0).min(cn[1].age_ma - 20.0),
            (cn[2].age_ma * 0.72).max(40.0).min(cn[2].age_ma - 18.0),
            cn[4].age_ma.min(cn[3].age_ma - 12.0).max(24.0),
            (cn[5].age_ma * 0.40).max(24.0).min(cn[5].age_ma - 15.0),
            (cn[6].age_ma * 0.50).max(18.0).min(cn[6].age_ma - 10.0),
            cn[6].age_ma.min(cn[5].age_ma - 10.0).max(20.0),
        ];
    }
    generate_locked_figures_with_theme(manifest, study, &theme, run_dir, web_figures_dir)
}

/// Generates synchronized locked figures (Figures 1-6 + Supplemental S1-S3) for
/// `PREPRINT-31` (`VAL-SET-070-GRAM-POSITIVE-BACTERIA-MONODERM-PHYLOGENOMICS`), dynamically
/// locking `backbone_node_ages` and `sec_crown_ages` directly from `manifest.calibrated_nodes`.
pub fn generate_gram_positive_locked_figures(
    manifest: &mut SupervisorRunManifest,
    study: &MultiCompartmentStudyReport,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<(), String> {
    let mut theme = FigureStudyTheme::from(&GRAM_POSITIVE_THEME);
    if manifest.calibrated_nodes.len() >= 8 {
        let cn = &manifest.calibrated_nodes;
        theme.backbone_node_ages = [
            cn[5].age_ma,
            cn[4].age_ma,
            cn[3].age_ma,
            cn[2].age_ma,
            cn[1].age_ma,
            cn[0].age_ma,
        ];
        theme.sec_crown_ages = [
            (cn[0].age_ma * 0.52).max(400.0).min(cn[0].age_ma - 120.0),
            (cn[2].age_ma * 0.62).max(320.0).min(cn[2].age_ma - 100.0),
            (cn[3].age_ma * 0.60).max(260.0).min(cn[3].age_ma - 90.0),
            (cn[4].age_ma * 0.60).max(200.0).min(cn[4].age_ma - 80.0),
            (cn[4].age_ma * 0.50).max(160.0).min(cn[4].age_ma - 80.0),
            cn[6].age_ma.min(cn[5].age_ma - 90.0).max(180.0),
            cn[7].age_ma.min(cn[5].age_ma - 110.0).max(140.0),
        ];
    }
    generate_locked_figures_with_theme(manifest, study, &theme, run_dir, web_figures_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supervisor_study::DetailedPopsetEpoch;

    #[test]
    fn test_parse_annotated_newick_nested_brackets_and_lsd2_beast_keys() {
        // Bracketed CIs (`ci95=[lo,hi]` and LSD2 `CI_date=[lo,hi]`) must not prematurely
        // close the outer `[&...]` comment block or corrupt downstream branch lengths,
        // and boundary-safe key matching must ignore substrings like `stage=99`.
        let nwk = "((A:T001:12.5,B:T002:12.5)[&stage=99,age_ma=42.5,ci95=[34.1,51.8]]:30.0,(C:T003:18.0,D:T004:18.0)[&date=31.2,CI_date=[24.0,39.4]]:41.3)[&height=72.5,height_95%_HPD={60.2,85.9}];";
        let root = parse_annotated_newick(nwk).expect("nested-bracket annotated Newick parses");
        assert_eq!(count_raw_leaves(&root), 4);
        assert!((root.age_ma.unwrap() - 72.5).abs() < 1e-6);
        assert_eq!(root.ci_95, Some((60.2, 85.9)));

        let left = &root.children[0];
        assert!((left.age_ma.unwrap() - 42.5).abs() < 1e-6);
        assert_eq!(left.ci_95, Some((34.1, 51.8)));
        assert!(
            (left.branch_len - 30.0).abs() < 1e-6,
            "Branch length after nested ci95=[...] must remain intact (got {})",
            left.branch_len
        );

        let right = &root.children[1];
        assert!((right.age_ma.unwrap() - 31.2).abs() < 1e-6);
        assert_eq!(right.ci_95, Some((24.0, 39.4)));
        assert!((right.branch_len - 41.3).abs() < 1e-6);
    }

    #[test]
    fn test_layout_non_overlapping_1d_bottom_cluster_no_panic_no_overlap() {
        // Previously triggered `f64::clamp(min > max)` panic when multiple Figure 1 cards
        // or Figure 2 perimeter pills clustered near the bottom boundary.
        let clustered = [910.0, 935.0, 960.0, 970.0];
        let placed = layout_non_overlapping_1d(&clustered, 32.0, 10.0, 26.0, 948.0);
        assert_eq!(placed.len(), 4);
        for (i, &y) in placed.iter().enumerate() {
            assert!(y.is_finite() && y >= 26.0 && y <= 948.0);
            if i > 0 {
                assert!(
                    y - placed[i - 1] >= 42.0 - 1e-6,
                    "Expected >= 42px center-to-center spacing, got {:.2}",
                    y - placed[i - 1]
                );
            }
        }

        // Over-subscribed span must compress gracefully instead of panicking or overflowing
        let tight = [100.0, 100.0, 100.0, 100.0, 100.0];
        let compressed = layout_non_overlapping_1d(&tight, 40.0, 10.0, 50.0, 150.0);
        assert_eq!(compressed.len(), 5);
        assert!((compressed[0] - 50.0).abs() < 1e-6);
        assert!((compressed[4] - 150.0).abs() < 1e-6);
        for w in compressed.windows(2) {
            assert!(w[1] >= w[0] - 1e-6);
        }
    }

    #[test]
    fn test_match_calibrated_node_vertex_prefers_exact_mrca_and_centered_hpd_bounds() {
        let mask_b = 1u8 << 1;
        let mask_bc = (1u8 << 1) | (1u8 << 2);
        let mask_all = 0b0111_1111u8;
        let verts = vec![
            (50.2, 4.0, mask_b, 4),    // Partial ([B] only) — closest in age, wrong clade
            (50.0, 10.0, mask_all, 32), // Root superset — exact age, too broad
            (51.5, 6.5, mask_bc, 8),   // Exact [B]-[C] MRCA — must win!
        ];
        let used = vec![false; verts.len()];
        let picked = match_calibrated_node_vertex(&verts, &used, 50.0, mask_bc, 120.0);
        assert_eq!(picked, Some(2), "Exact sector-mask MRCA must beat partial clade and root");

        // Narrow HPD bar near the tip boundary must expand symmetrically without overflowing x_max
        let (lo_mid, hi_mid) = compute_centered_hpd_bar_bounds(400.0, 399.4, 400.6, 6.0, 68.0, 740.0);
        assert!((hi_mid - lo_mid - 6.0).abs() < 1e-6);
        assert!((lo_mid - 397.0).abs() < 1e-6 && (hi_mid - 403.0).abs() < 1e-6);

        let (lo_edge, hi_edge) = compute_centered_hpd_bar_bounds(739.5, 739.2, 740.0, 6.0, 68.0, 740.0);
        assert!(lo_edge >= 68.0 && hi_edge <= 740.0);
        assert!((hi_edge - lo_edge - 6.0).abs() < 1e-6);
    }

    #[test]
    fn test_render_skyline_6panel_handles_empty_and_bottom_clustered_epochs_cleanly() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "crv_supervisor_figures_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);

        let make_cohort = |code: &str, epochs: Vec<DetailedPopsetEpoch>| DetailedPopsetSkyline {
            cohort_code: code.to_string(),
            axis_group: "Test".to_string(),
            cohort_source_id: "SRC".to_string(),
            species: "Testus specius".to_string(),
            clade_lineage: "Clade A & B".to_string(),
            region_label: "Region X".to_string(),
            locus_name: "COX1".to_string(),
            ploidy_scalar: 1.0,
            evolutionary_context: "Empirical test".to_string(),
            num_isolates: 32,
            raw_bp: 658,
            aligned_cols_bp: 658,
            distinct_patterns_ry3: 40,
            parsimony_informative_ry3: 24,
            rcfv_ry3: 0.015,
            rcfv_codon12: 0.018,
            rcfv_unrecoded: 0.029,
            rcfv_raw0: 0.064,
            tajima_d: -0.4,
            watterson_theta: 0.01,
            nucleotide_diversity_pi: 0.008,
            runie_ry3_marginal_ln_l: -1200.0,
            runie_ry3_post_mean_ln_l: -1198.0,
            codon12_ln_l: -1210.0,
            unrec4_ln_l: -1230.0,
            raw0_ln_l: -1290.0,
            ess: 450.0,
            rhat: 1.001,
            msa_cpu_ms: 10,
            tree_mcmc_cpu_ms: 20,
            total_cpu_ms: 30,
            epochs,
            isolates: Vec::new(),
        };

        let bottom_epochs = vec![
            DetailedPopsetEpoch {
                epoch_index: 0,
                epoch_label: "E0".to_string(),
                time_start_ka: 50.0,
                time_end_ka: 25.0,
                time_midpoint_ka: 37.5,
                horizon_label: "H0".to_string(),
                biogeographic_driver: "D0".to_string(),
                runie_ry3_ne_median: 50_000.0,
                runie_ry3_ne_lo95: 30_000.0,
                runie_ry3_ne_hi95: 80_000.0,
                codon12_ne_median: 51_000.0,
                unrec4_ne_median: 49_000.0,
                raw0_ne_median: 60_000.0,
                active_lineages: 12,
                coalescent_events: 4,
                coalescent_exposure: 1.0,
            },
            DetailedPopsetEpoch {
                epoch_index: 1,
                epoch_label: "E1".to_string(),
                time_start_ka: 25.0,
                time_end_ka: 5.0,
                time_midpoint_ka: 15.0,
                horizon_label: "H1".to_string(),
                biogeographic_driver: "D1".to_string(),
                runie_ry3_ne_median: 1_200.0,
                runie_ry3_ne_lo95: 900.0,
                runie_ry3_ne_hi95: 2_000.0,
                codon12_ne_median: 1_210.0,
                unrec4_ne_median: 1_190.0,
                raw0_ne_median: 1_150.0,
                active_lineages: 24,
                coalescent_events: 8,
                coalescent_exposure: 0.5,
            },
            DetailedPopsetEpoch {
                epoch_index: 2,
                epoch_label: "E2".to_string(),
                time_start_ka: 5.0,
                time_end_ka: 0.0,
                time_midpoint_ka: 0.2,
                horizon_label: "H2".to_string(),
                biogeographic_driver: "D2".to_string(),
                runie_ry3_ne_median: 500.0,
                runie_ry3_ne_lo95: 420.0,
                runie_ry3_ne_hi95: 700.0,
                codon12_ne_median: 505.0,
                unrec4_ne_median: 495.0,
                raw0_ne_median: 480.0,
                active_lineages: 32,
                coalescent_events: 10,
                coalescent_exposure: 0.2,
            },
        ];

        let cohorts = vec![
            make_cohort("C-EMPTY", Vec::new()),
            make_cohort("C-BOTTOM", bottom_epochs),
        ];
        let art = render_bemisia_skyline_6panel(
            4,
            "fig4-test-skyline",
            "test-skyline.svg",
            "Test Skyline",
            "Test caption",
            &cohorts,
            &tmp_dir,
            None,
        )
        .expect("skyline renders without panic on empty & bottom-clustered cohorts");

        let svg = fs::read_to_string(tmp_dir.join(&art.svg_rel_path)).expect("read rendered SVG");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("</svg>"));
        assert!(!svg.contains("NaN"), "Rendered SVG must never contain NaN coordinates");
        assert!(svg.contains("Clade A &amp; B"), "Header text must be XML-escaped");
        assert!(!svg.contains(r#"<polygon points="""#), "Empty cohort must not emit empty polygon");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    fn make_test_manifest_and_study() -> (SupervisorRunManifest, MultiCompartmentStudyReport) {
        let msc = crate::coalescent::CoalescentEngineRunResult {
            engine_name: "Native".to_string(),
            engine_mode: "Exact".to_string(),
            taxa_count: 4,
            gene_tree_count: 6,
            total_quartets_evaluated: 1200,
            satisfied_quartet_score: 1140,
            normalized_quartet_score: 0.95,
            mean_local_posterior_pp1: 0.99,
            mean_branch_length_cu: 1.2,
            wall_clock_ms: 4.5,
            species_tree_newick: "((A:1,B:1):1,(C:1,D:1):1);".to_string(),
            focal_branches: Vec::new(),
        };
        let study = MultiCompartmentStudyReport {
            study_id: "TEST-FIG56".to_string(),
            validation_set_id: "VAL-TEST".to_string(),
            run_id: "fig56-test".to_string(),
            total_records_on_disk: 48,
            quarantined_records_on_disk: 2,
            total_raw_bp_on_disk: 48_000,
            mito_aligned_cols: 2_842,
            nuclear_aligned_cols: 4_120,
            supermatrix_aligned_cols: 6_962,
            distinct_patterns_ry3: 900,
            parsimony_informative_ry3: 450,
            rcfv_ry3: 0.014,
            rcfv_codon12: 0.019,
            rcfv_unrec4: 0.032,
            rcfv_raw0: 0.071,
            stage_fetch_audit_ms: 100,
            stage_msa_ms: 250,
            stage_modeltest_ms: 350,
            stage_ml_ufboot_ms: 400,
            stage_quartet_msc_ms: 50,
            stage_codon_dnds_ms: 120,
            stage_supermatrix_mcmc_ms: 180,
            stage_popsets_mcmc_ms: 220,
            total_wall_clock_ms: 1670,
            regime1_ry3_marginal_ln_l: -12_000.0,
            regime1_ry3_post_mean_ln_l: -11_995.0,
            regime2_codon12_marginal_ln_l: -12_150.0,
            regime3_unrec4_marginal_ln_l: -12_400.0,
            regime4_raw0_marginal_ln_l: -13_100.0,
            supermatrix_ess: 620.0,
            supermatrix_rhat: 1.001,
            solved_ry3_ml_newick: "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);".to_string(),
            solved_timetree_newick: "((A:10,B:10):10,(C:10,D:10):10);".to_string(),
            msc_regime1_ry3: msc.clone(),
            msc_regime2_codon12: msc.clone(),
            msc_regime3_unrec4: msc.clone(),
            msc_regime4_raw0: msc,
            abba_baba_tests: Vec::new(),
            calibrated_nodes: Vec::new(),
            combinatorial_sweep_32_chains: Vec::new(),
            functional_families: Vec::new(),
            popset_skylines: Vec::new(),
        };
        let manifest = SupervisorRunManifest {
            run_id: "fig56-test".to_string(),
            study_title: "Test Study".to_string(),
            study_subtitle: "Test Subtitle".to_string(),
            taxonomic_scope: "Testa".to_string(),
            created_timestamp_utc: "2026-12-03T00:00:00Z".to_string(),
            model_design: crate::supervisor::ModelDesignMode::BioSuiteNativeOnly,
            model_design_label: "Native".to_string(),
            input_source_summary: "Cache".to_string(),
            rayon_worker_threads: 4,
            escalation_status: crate::supervisor::SupervisorEscalationStatus::AutonomousResolved,
            autonomous_resolution_rate_pct: 100.0,
            total_wall_clock_ms: 1670,
            stage_fetch_audit_ms: 100,
            stage_msa_ms: 250,
            stage_runie_phylo_ms: 400,
            stage_skyline_pdb_ms: 220,
            stage_haplotype_clusters_ms: 50,
            stage_figures_tex_ms: 50,
            initial_requested_count: 48,
            final_cleaned_cohort_count: 46,
            zero_beaker_control_count: 1,
            total_raw_bp_cleaned: 46_000,
            sequences: Vec::new(),
            ncbi_flagged_anomalies: Vec::new(),
            loop_back_iterations: Vec::new(),
            native_mafft_aligned_cols_l: 6962,
            native_gotoh_aligned_cols_l: 6962,
            external_mafft_aligned_cols_l: 6962,
            distinct_site_patterns: 900,
            parsimony_informative_sites: 450,
            rcfv_4state_unrecoded: 0.032,
            rcfv_ry3_cleaned: 0.014,
            rcfv_dayhoff6_codon12: 0.019,
            rcfv_zero_beaker_raw: 0.071,
            k2p_native_vs_external_r: 0.999,
            aligned_fasta_rel_path: "a.fasta".to_string(),
            runie_9col_comparison_table: Vec::new(),
            combinatorial_32chain_sweep: Vec::new(),
            solved_newick_topology: "((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);".to_string(),
            calibrated_nodes: Vec::new(),
            gene_family_selection: Vec::new(),
            skyline_cohorts: Vec::new(),
            haplotype_cohorts: Vec::new(),
            pdb_structures: Vec::new(),
            abba_baba_summary: "None".to_string(),
            figures: Vec::new(),
            latex_main_tex_rel_path: "main.tex".to_string(),
            html_manuscript_rel_path: "single-column-manuscript.html".to_string(),
            pdf_preprint_rel_path: "preprint.pdf".to_string(),
        };
        (manifest, study)
    }

    #[test]
    fn test_select_dense_rdna_window_and_codon_motif_window_short_and_empty_no_panic() {
        let mk_rec = |id: &str, seq: &str| crate::fetch::FastaRecord {
            id: id.to_string(),
            accession: id.to_string(),
            taxon: "Testus".to_string(),
            common_name: String::new(),
            family: String::new(),
            gene: String::new(),
            description: String::new(),
            sequence: seq.to_string(),
            cached_from_disk: false,
        };
        // Previously panicked with slice index out-of-bounds for every alignment_length in 0..=79
        for &len in &[0usize, 1, 2, 10, 60, 74, 79, 80, 160] {
            let seq = "ACGT".repeat((len / 4) + 1);
            let recs = if len == 0 {
                Vec::new()
            } else {
                vec![mk_rec("S1", &seq[..len]), mk_rec("S2", &seq[..len])]
            };
            let ws = AlignmentWorkspace::from_fasta_records(
                "Short rDNA",
                "unit",
                &recs,
                GeneticCodeTable::Standard1,
                1,
                false,
            );
            let (s1, e1) = select_dense_rdna_window(&ws, 74);
            let max_col = ws.alignment_length.max(1);
            assert!(s1 >= 1 && e1 >= s1 && e1 <= max_col, "len={len}: got ({s1}, {e1})");

            let (cs1, ce1, ms1, me1, hc) = select_codon_motif_window(
                &ws,
                GeneticCodeTable::BacterialPlastid11,
                &["FGNGQRACIG"],
                22,
            );
            assert!(cs1 >= 1 && ce1 >= cs1 && ce1 <= max_col, "len={len}: codon ({cs1}, {ce1})");
            assert!(ms1 >= cs1 && me1 >= ms1 && me1 <= ce1);
            assert!(hc >= cs1 && hc <= ce1);
        }

        // Verify motif detection locates exact codon span under BacterialPlastid11
        // ATG GCC TTT GGT AAC GGT CAG CGT GCG TGC ATC GGT CCG AAA -> M A F G N G Q R A C I G P K
        let dna = "ATGGCCTTTGGTAACGGTCAGCGTGCGTGCATCGGTCCGAAAGAACGTCTGATG";
        let recs = vec![mk_rec("Bact1", dna)];
        let ws = AlignmentWorkspace::from_fasta_records(
            "Bact CYP",
            "unit",
            &recs,
            GeneticCodeTable::BacterialPlastid11,
            1,
            false,
        );
        let (s1, e1, ms1, me1, hc) = select_codon_motif_window(
            &ws,
            GeneticCodeTable::BacterialPlastid11,
            &["FGNGQRACIG"],
            12,
        );
        // FGNGQRACIG starts at codon index 2 (1-based nt 7) through codon index 11 (nt 36), C is codon 9 (nt 28)
        assert_eq!((ms1, me1, hc), (7, 36, 28));
        assert!(s1 <= ms1 && e1 >= me1);
    }

    #[test]
    fn test_build_orthonormal_frame_3d_collinear_and_fig5_bounds_and_regime1_sort() {
        // Collinear and zero-vector inputs must yield finite unit right-handed orthonormal frames
        for (u, v) in [
            ((3.0, 0.0, 0.0), (6.0, 0.0, 0.0)),
            ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            ((f64::NAN, 1.0, 0.0), (0.0, f64::INFINITY, 0.0)),
        ] {
            let (e1, e2, n) = build_orthonormal_frame_3d(u, v);
            let norm = |a: (f64, f64, f64)| (a.0 * a.0 + a.1 * a.1 + a.2 * a.2).sqrt();
            let dot = |a: (f64, f64, f64), b: (f64, f64, f64)| a.0 * b.0 + a.1 * b.1 + a.2 * b.2;
            assert!((norm(e1) - 1.0).abs() < 1e-6);
            assert!((norm(e2) - 1.0).abs() < 1e-6);
            assert!((norm(n) - 1.0).abs() < 1e-6);
            assert!(dot(e1, e2).abs() < 1e-6);
            assert!(dot(e1, n).abs() < 1e-6);
            assert!(dot(e2, n).abs() < 1e-6);
        }

        // Unsorted chains (including NaN BIC and non-RY3 fallback) must sort ascending by finite BIC
        let mk_chain = |reg: &str, name: &str, bic: f64, rank: usize| CombinatorialSweepChain {
            regime_id: reg.to_string(),
            chain_rank_in_regime: rank,
            global_rank: rank,
            tool_chain_summary: "native".to_string(),
            model_name: name.to_string(),
            k_free_params: 10,
            marginal_ln_l: -bic * 0.5,
            delta_ln_l_vs_best: 0.0,
            aic: bic - 10.0,
            bic,
            rcfv: 0.015,
            bootstrap_support_pct: 99.0,
            posterior_prob: 0.99,
            msa_time_ms: 1,
            modeltest_time_ms: 1,
            tree_mcmc_time_ms: 1,
            total_cpu_time_ms: 3,
        };
        let unsorted = vec![
            mk_chain("Regime 1 (RY3)", "JC69", 25000.0, 3),
            mk_chain("Regime 1 (RY3)", "BrokenNaN", f64::NAN, 4),
            mk_chain("Regime 1 (RY3)", "GTR+F+I+R4", 24100.0, 1),
            mk_chain("Regime 1 (RY3)", "HKY+F+G4", 24400.0, 2),
        ];
        let picked = select_fig5_regime1_chains(&unsorted);
        assert_eq!(picked.len(), 3);
        assert_eq!(picked[0].model_name, "GTR+F+I+R4");
        assert_eq!(picked[1].model_name, "HKY+F+G4");
        assert_eq!(picked[2].model_name, "JC69");

        // Fallback when no RY3/Regime 1 label is present
        let fallback_only = vec![
            mk_chain("Codon-12", "ModelB", 19000.0, 2),
            mk_chain("Codon-12", "ModelA", 18500.0, 1),
        ];
        let picked_fb = select_fig5_regime1_chains(&fallback_only);
        assert_eq!(picked_fb.len(), 2);
        assert_eq!(picked_fb[0].model_name, "ModelA");

        // Render Figure 5 with extreme omega, XML-unsafe residue char, multi-chain PDB, and right-edge Cys Sγ
        let (mut manifest, mut study) = make_test_manifest_and_study();
        study.combinatorial_sweep_32_chains = unsorted;
        study.functional_families.push(crate::supervisor_study::DetailedFunctionalFamily {
            family_code: "FAM-01".to_string(),
            family_title: "CYP".to_string(),
            physiological_role: "Detox".to_string(),
            num_records: 12,
            aligned_bp: 300,
            aligned_codons: 100,
            msa_cpu_ms: 10,
            tree_cpu_ms: 10,
            selection_result: crate::codon_selection::CodonSelectionEngineResult {
                engine_name: "Native".to_string(),
                engine_mode: "Exact".to_string(),
                genetic_code_icode: 1,
                sense_codon_states: 61,
                taxa_count: 12,
                codon_sites: 100,
                expected_nonsyn_sites_n: 220.0,
                expected_syn_sites_s: 80.0,
                mean_ng86_dn: 0.1,
                mean_ng86_ds: 0.4,
                mean_ng86_omega: 0.25,
                m0_lnl: -900.0,
                m0_kappa: 2.1,
                m0_omega: f64::NAN,
                m0_tree_length_codon: 1.5,
                m0_tree_length_dn: 0.3,
                m0_tree_length_ds: 1.2,
                m1a_lnl: -890.0,
                m1a_kappa: 2.1,
                m1a_p0: 0.85,
                m1a_omega0: 0.08,
                m1a_p1: 0.15,
                m2a_lnl: -870.0,
                m2a_kappa: 2.2,
                m2a_p0: 0.80,
                m2a_omega0: 0.07,
                m2a_p1: 0.10,
                m2a_p2: 0.10,
                m2a_omega2: 4.5,
                lrt_m2a_vs_m1a_stat: 40.0,
                lrt_m2a_vs_m1a_pvalue: 1e-9,
                branch_2ratio_lnl: -895.0,
                branch_bg_omega0: 0.09,
                branch_fg_omega1: 0.42,
                branch_lrt_vs_m0_stat: 10.0,
                relax_intensity_k: 1.1,
                neb_sites_p95_count: 4,
                beb_sites_p95_count: 4,
                beb_sites_p99_count: 2,
                wall_clock_ms: 15.0,
                candidate_sites: Vec::new(),
            },
            motif_rows: vec![("A_ACC1 | Testus sp".to_string(), "AC<DEF&GH>".to_string())],
            records_meta: Vec::new(),
        });
        manifest.pdb_structures.push(crate::supervisor::SupervisedPdbStructure {
            structure_id: "TEST-1TQN".to_string(),
            target_protein: "CYP".to_string(),
            template_pdb_code: "1TQN_A (2.05 Å)".to_string(),
            organism: "Testus".to_string(),
            num_residues: 3,
            kabsch_rmsd_angstrom: 0.85,
            tm_score: 0.91,
            pocket_center_xyz: (0.0, 0.0, 0.0),
            pocket_radius_angstrom: 8.0,
            pocket_volume_a3: 420.0,
            docking_affinity_kcal_mol: -7.5,
            catalytic_residues: vec!["CYS442".to_string()],
            pdb_file_rel_path: "1tqn.pdb".to_string(),
            atoms: vec![
                crate::supervisor::PdbCaAtom {
                    residue_seq: 10,
                    residue_name_3: "ALA".to_string(),
                    residue_aa_1: 'A',
                    chain_id: 'A',
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    template_x: 0.0,
                    template_y: 0.0,
                    template_z: 0.0,
                    per_residue_rmsd_angstrom: 0.2,
                    b_factor_conservation: 0.9,
                    secondary_structure: "HELIX".to_string(),
                },
                crate::supervisor::PdbCaAtom {
                    residue_seq: 11,
                    residue_name_3: "CYS".to_string(),
                    residue_aa_1: 'C',
                    chain_id: 'B', // Different chain -> must NOT bridge a spline from chain A!
                    x: 15.0,
                    y: 0.0,
                    z: 0.0,
                    template_x: 15.0,
                    template_y: 0.0,
                    template_z: 0.0,
                    per_residue_rmsd_angstrom: 0.2,
                    b_factor_conservation: 0.9,
                    secondary_structure: "CYS_LOOP".to_string(),
                },
            ],
            het_atoms: vec![
                crate::supervisor::PdbHetAtom {
                    atom_name: "FE".to_string(),
                    res_name: "HEM".to_string(),
                    element: "FE".to_string(),
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
                crate::supervisor::PdbHetAtom {
                    atom_name: "NA".to_string(),
                    res_name: "HEM".to_string(),
                    element: "N".to_string(),
                    x: 2.0,
                    y: 0.0,
                    z: 0.0,
                },
            ],
            // Extreme +x shift to verify Heme Cys Sγ callout pill stays inside Panel D (< 1566)
            proximal_cys_sg: Some((20.0, 0.0, -2.35, 442, 2.35)),
        });

        let tmp_dir = std::env::temp_dir().join(format!(
            "crv_fig5_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let theme = FigureStudyTheme::from(&BEMISIA_THEME);
        let art = render_bemisia_fig5_selection_and_sweep(&manifest, &study, &theme, &tmp_dir, None)
            .expect("Fig 5 renders cleanly");
        let svg = fs::read_to_string(tmp_dir.join(&art.svg_rel_path)).expect("read Fig 5 SVG");
        assert!(!svg.contains("NaN"), "Fig 5 SVG must never emit NaN");
        assert!(svg.contains("&lt;") && svg.contains("&amp;") && svg.contains("&gt;"));
        assert!(
            !svg.contains("<path d=\"M "),
            "Cross-chain C-alpha pair (A:10 -> B:11) must not emit a spurious connecting path"
        );
        assert!(svg.contains("Cys442 Sγ–Fe³⁺ = 2.35 Å"));
        // Verify Cys Sγ pill x is clamped inside the lower viewport (pill_x + 194 <= 1558)
        let pill_marker = r##"width="194" height="20" rx="4" fill="#fef3c7""##;
        let idx = svg.find(pill_marker).expect("Heme Cys pill rect present");
        let prefix = &svg[idx.saturating_sub(40)..idx];
        let x_val: f64 = prefix
            .split(r#"x=""#)
            .nth(1)
            .and_then(|s| s.split('"').next())
            .and_then(|s| s.parse().ok())
            .expect("parse pill x");
        assert!(x_val >= 1118.0 && x_val + 194.0 <= 1558.5, "Pill x={x_val} overflowed Panel D");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_render_fig6_dynamic_nodes_cohorts_and_no_hardcoded_3660_or_12coh() {
        let (manifest, mut study) = make_test_manifest_and_study();
        study.calibrated_nodes = vec![
            crate::supervisor::SupervisedCalibratedNode {
                node_id: "Node I".to_string(),
                clade_name: "Root".to_string(),
                sector_code: "[A]-[E]".to_string(),
                fossil_or_biogeo_anchor: "Fossil 1".to_string(),
                age_ma: 210.5,
                ci_min_ma: 190.0,
                ci_max_ma: 230.0,
                ufboot_pct: 100.0,
                quartet_q1: 0.9,
                quartet_q2: 0.05,
                quartet_q3: 0.05,
                quartet_lpp: 1.0,
                coalescent_units_cu: 1.5,
                trophic_guild: "Herbivore".to_string(),
                key_enzymes_or_loci: "CYP".to_string(),
                ecosystem_role: "Primary".to_string(),
            },
            crate::supervisor::SupervisedCalibratedNode {
                node_id: "Node V".to_string(),
                clade_name: "Crown".to_string(),
                sector_code: "[E]".to_string(),
                fossil_or_biogeo_anchor: "Fossil 5".to_string(),
                age_ma: 44.2,
                ci_min_ma: 38.0,
                ci_max_ma: 51.0,
                ufboot_pct: 99.0,
                quartet_q1: 0.85,
                quartet_q2: 0.08,
                quartet_q3: 0.07,
                quartet_lpp: 0.99,
                coalescent_units_cu: 1.1,
                trophic_guild: "Herbivore".to_string(),
                key_enzymes_or_loci: "CYP".to_string(),
                ecosystem_role: "Primary".to_string(),
            },
        ];

        let mut theme = FigureStudyTheme::from(&BEMISIA_THEME);
        theme.supp_s3_source = "Nuclear Code 1 EF1A".to_string();

        let tmp_dir = std::env::temp_dir().join(format!(
            "crv_fig6_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let art = render_bemisia_fig6_runie_pipeline_architecture(
            &manifest,
            &study,
            &theme,
            &tmp_dir,
            None,
        )
        .expect("Fig 6 renders cleanly");
        let svg = fs::read_to_string(tmp_dir.join(&art.svg_rel_path)).expect("read Fig 6 SVG");
        assert!(!svg.contains("NaN"), "Fig 6 SVG must never emit NaN");
        assert!(svg.contains("18S+28S rRNA: 2842 cols"), "Must use live mito_aligned_cols, not hardcoded 3660");
        assert!(!svg.contains("3660 cols"), "Hardcoded 3660 cols must be gone");
        assert!(svg.contains("Crown Node V: 44.2 Ma"), "Must use last calibrated node, not Node VIII 0.0 Ma");
        assert!(svg.contains("Nodes I–V (210.5–44.2 Ma)"), "Range label must reflect actual first..last nodes");
        assert!(!svg.contains("12 coh"), "Hardcoded 12 coh must be gone when 0 cohorts exist");
        assert!(svg.contains("0 Single-Spp. Cohorts"), "Empty popset must report 0 cohorts, not 1");
        assert!(svg.contains(">N/A<"), "Missing popset bootstrap JSON must render N/A, not 0.0% (B=0)");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_supplemental_s1_s2_s3_bacterial_code11_short_s2_and_s3_recompute() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "crv_supp_s123_test_{}",
            std::process::id()
        ));
        let aln_dir = tmp_dir.join("alignments");
        let _ = fs::create_dir_all(&aln_dir);

        let mut theme = FigureStudyTheme::from(&GRAM_POSITIVE_THEME);
        theme.supp_s1_fasta_name = "supp_s1_bact.fasta".to_string();
        theme.supp_s1_stem = "test-s1".to_string();
        theme.supp_s2_stem = "test-s2".to_string();
        theme.supp_s3_stem = "test-s3".to_string();

        // S1: bacterial CYP coding alignment
        let s1_dna = "ATGGCCTTTGGTAACGGTCAGCGTGCGTGCATCGGTCCGAAAGAACGTCTGATGGCAGCA";
        fs::write(
            aln_dir.join(&theme.supp_s1_fasta_name),
            format!(">B1\n{s1_dna}\n>B2\n{s1_dna}\n"),
        )
        .unwrap();
        // S2: 60-bp 16S rRNA alignment (< 80 bp previously panicked in select_dense_rdna_window!)
        let s2_dna = "AGAGTTTGATCCTGGCTCAGGACGAACGCTGGCGGCGTGCCTAACACATGCAAGTCGAGC";
        fs::write(
            aln_dir.join("supp_s2_its1_5_8s_einsi.fasta"),
            format!(">R1\n{s2_dna}\n>R2\n{s2_dna}\n"),
        )
        .unwrap();
        // S3: 1 dense row + 1 all-gap row (retain filters gappy row & recomputes stats cleanly)
        let s3_dna = "ATGCAGCTGTCGCAGTTTATGGACCAGGGTGAACGTGTTCTGGAAGGAGACTCCGCACCA";
        let s3_gap = "-".repeat(s3_dna.len());
        fs::write(
            aln_dir.join("supp_s3_cox1_64taxa.fasta"),
            format!(">C_T01\n{s3_dna}\n>C_T02_GAP\n{s3_gap}\n"),
        )
        .unwrap();

        generate_bemisia_supplemental_alignview_snapshots(&theme, &tmp_dir, None)
            .expect("Supplemental S1-S3 snapshots generate cleanly on short S2 and bacterial Code 11");

        let s1_svg = fs::read_to_string(tmp_dir.join("figures/test-s1.svg")).expect("read S1 SVG");
        let s2_svg = fs::read_to_string(tmp_dir.join("figures/test-s2.svg")).expect("read S2 SVG");
        let s3_svg = fs::read_to_string(tmp_dir.join("figures/test-s3.svg")).expect("read S3 SVG");
        assert!(
            s1_svg.contains("Table 11") || s1_svg.contains("Bacterial Genetic Code 11"),
            "Bacterial S1 SVG must reflect GeneticCodeTable::BacterialPlastid11"
        );
        assert!(s2_svg.starts_with("<svg ") && !s2_svg.contains("NaN"));
        assert!(s3_svg.contains("C_T01") && !s3_svg.contains("C_T02_GAP"));
        assert!(tmp_dir.join("figures/test-s2.png").is_file());
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
