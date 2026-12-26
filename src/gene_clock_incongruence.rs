//! Native Rust Per-Gene Relaxed-Clock & Topological/Rate Incongruence Engine.
//!
//! For any declarative phylogenomic study with a completed partitioned supermatrix run,
//! extracts a focal subset of loci (`>= 1,000 bp` recommended for molecular-clock dating),
//! infers each gene's unconstrained maximum-likelihood tree (`infer_native_ml_tree_with_bootstrap`),
//! solves each gene's individual autocorrelated relaxed-clock chronogram
//! (`solve_empirical_lsd2_from_ml_tree`) under the study's fossil priors, and quantifies:
//!   1. **Topological incongruence** (canonical Robinson-Foulds `RF` / `nRF` vs. the species tree
//!      and pairwise across genes, plus clade monophyly checks per gene).
//!   2. **Clock-rate & node-age incongruence** (substitution rate per Myr, root-to-tip rate CV,
//!      clade-pair rate ratios, `Nodes I-VIII` age residuals `ΔMa`, and `RMSD`).
//!
//! Outputs `trees/per_gene_clock_incongruence.json`, `figures/<fig_prefix>-fig8-per-gene-clocks.svg`,
//! and HTML / LaTeX blocks (`Figure 8` + `Table 3E`).

use crate::coalescent::CoalescentEngineRunResult;
use crate::empirical_inference_util::{
    solve_empirical_lsd2_from_ml_tree, EmpiricalCalibrationSpec,
};
use crate::fetch::read_multi_fasta_lossy_upper;
use crate::partitioned_modeltest::PartitionedSupermatrixMlResult;
use crate::prng_util::xml_escape;
use crate::supermatrix_audit_util::DeclarativeStudyConfig;
use crate::supervisor::SupervisorRunManifest;
use crate::supervisor_study::MultiCompartmentStudyReport;
use crate::tree_builder::{
    extract_canonical_splits_from_newick, infer_native_ml_tree_with_bootstrap, PhyloRunModel,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneNodeClockSummary {
    pub node_id: String,
    pub age_ma: f64,
    pub ci_min_ma: f64,
    pub ci_max_ma: f64,
    pub supermatrix_age_ma: f64,
    pub residual_ma: f64,
    pub ufboot_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerGeneClockRecord {
    pub locus_name: String,
    pub display_label: String,
    pub functional_class: String,
    pub length_bp: usize,
    pub n_taxa: usize,
    pub winning_model: String,
    pub partition_rate_r: f64,
    pub rcfv: f64,
    pub mean_ufboot_pct: f64,
    pub total_tree_length: f64,
    pub rf_distance: usize,
    pub max_rf: usize,
    pub normalized_rf: f64,
    pub shared_splits: usize,
    pub monophyly_passed_count: usize,
    pub monophyly_total_count: usize,
    pub broken_clades: Vec<String>,
    pub clock_rate_subs_per_myr: f64,
    pub rate_fold_vs_slowest: f64,
    pub lsd2_objective_q: f64,
    pub r2t_mean_subst: f64,
    pub r2t_cv: f64,
    pub cet_to_out_rate_ratio: f64,
    pub odont_to_myst_rate_ratio: f64,
    pub ziph_to_delph_rate_ratio: f64,
    #[serde(default)]
    pub sector_r2t_means: BTreeMap<String, f64>,
    #[serde(default)]
    pub max_sector_rate_ratio: f64,
    #[serde(default)]
    pub clade_contrast_ratios: Vec<(String, f64)>,
    #[serde(default)]
    pub splice_isoform_alerts: Vec<String>,
    pub node_summaries: Vec<GeneNodeClockSummary>,
    pub age_rmsd_ma: f64,
    pub max_abs_age_residual_ma: f64,
    pub ml_newick: String,
    pub timetree_newick: String,
    pub tip_labels: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerGeneClockIncongruenceReport {
    pub study_slug: String,
    pub fig_prefix: String,
    pub species_tree_n_taxa: usize,
    pub species_tree_n_loci: usize,
    pub bootstrap_replicates: usize,
    pub genes: Vec<PerGeneClockRecord>,
    pub pairwise_nrf_matrix: Vec<Vec<f64>>,
    pub max_rate_fold_spread: f64,
    pub mean_nrf_vs_species_tree: f64,
    #[serde(default)]
    pub sector_labels: Vec<(String, String)>,
    #[serde(default)]
    pub tip_display_names: BTreeMap<String, String>,
}

fn abbreviate_binomial_gc(species: &str) -> String {
    let parts: Vec<&str> = species.split_whitespace().collect();
    if parts.len() >= 2 {
        if let Some(ch) = parts[0].chars().next() {
            let sp = parts[1];
            let sp_short: String = if sp.chars().count() > 12 {
                sp.chars().take(11).collect::<String>() + "."
            } else {
                sp.to_string()
            };
            return format!("{}. {}", ch, sp_short);
        }
    }
    species.chars().take(14).collect()
}

fn format_sector_legend_label(code: &str, raw_name: &str) -> String {
    let base = raw_name.split(" (n=").next().unwrap_or(raw_name).trim();
    let short: String = if base.chars().count() > 22 {
        if let Some(before_paren) = base
            .split(" (")
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != base && s.chars().count() <= 24)
        {
            before_paren.to_string()
        } else {
            let mut s: String = base.chars().take(21).collect();
            s.push('…');
            s
        }
    } else {
        base.to_string()
    };
    if short.is_empty() {
        code.to_string()
    } else {
        format!("{} {}", code, short)
    }
}

fn compute_custom_clade_contrasts(
    sector_r2t_means: &BTreeMap<String, f64>,
    contrasts: &[crate::supermatrix_audit_util::CladeRateContrastSpec],
) -> Vec<(String, f64)> {
    let mean_sectors = |secs: &[String]| -> f64 {
        let mut vals = Vec::new();
        for s in secs {
            let trimmed = s.trim();
            let key = if trimmed.starts_with('[') && trimmed.ends_with(']') {
                trimmed.to_string()
            } else {
                format!("[{}]", trimmed)
            };
            if let Some(&v) = sector_r2t_means.get(&key) {
                if v.is_finite() && v > 0.0 {
                    vals.push(v);
                }
            }
        }
        if vals.is_empty() {
            0.0
        } else {
            vals.iter().sum::<f64>() / vals.len() as f64
        }
    };
    let mut out = Vec::new();
    for c in contrasts {
        let num = mean_sectors(&c.num_sectors);
        let den = mean_sectors(&c.den_sectors);
        let r = if num > 0.0 && den > 1e-9 {
            ((num / den) * 1000.0).round() / 1000.0
        } else {
            1.0
        };
        out.push((c.label.clone(), r));
    }
    out
}

fn compute_sector_r2t_means_and_spread(ml_nwk: &str) -> (BTreeMap<String, f64>, f64) {
    let (nodes, root) = parse_annotated_rooted_newick(ml_nwk);
    if nodes.is_empty() {
        return (BTreeMap::new(), 1.0);
    }
    let mut by_sec: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    fn dfs(nid: usize, dist: f64, nodes: &[SimpleTreeNode], out: &mut BTreeMap<String, Vec<f64>>) {
        if nodes[nid].children.is_empty() && !nodes[nid].label.trim().is_empty() {
            let ch = nodes[nid].label.trim_start().chars().next().unwrap_or('A');
            out.entry(format!("[{}]", ch)).or_default().push(dist);
        } else {
            for &c in &nodes[nid].children {
                dfs(c, dist + nodes[c].branch_len.max(0.0), nodes, out);
            }
        }
    }
    dfs(root, 0.0, &nodes, &mut by_sec);
    let mut means = BTreeMap::new();
    let mut min_v = f64::INFINITY;
    let mut max_v = 0.0f64;
    for (k, vs) in by_sec {
        if vs.is_empty() {
            continue;
        }
        let m = vs.iter().sum::<f64>() / vs.len() as f64;
        if m > 0.0 {
            if k != "[A]" {
                min_v = min_v.min(m);
                max_v = max_v.max(m);
            }
            means.insert(k, (m * 10000.0).round() / 10000.0);
        }
    }
    let spread = if min_v.is_finite() && min_v > 1e-9 && max_v > 0.0 {
        ((max_v / min_v) * 100.0).round() / 100.0
    } else {
        1.0
    };
    (means, spread)
}

fn map_model_code(code: &str) -> PhyloRunModel {
    let up = code.trim().to_ascii_uppercase();
    if up.starts_with("JC") {
        PhyloRunModel::JcUniform
    } else if up.starts_with("K80") {
        PhyloRunModel::K80Gamma4
    } else if up.starts_with("HKY") {
        PhyloRunModel::HkyInvGamma4
    } else if up.starts_with("TN") {
        PhyloRunModel::Tn93InvGamma4
    } else if up.starts_with("TIM2") {
        PhyloRunModel::Tim2InvGamma4
    } else if up.contains("+R2") {
        PhyloRunModel::GtrFreeRate2
    } else {
        PhyloRunModel::GtrInvGamma4Full
    }
}

fn normalize_tip_key(lbl: &str) -> String {
    let head = lbl.split('|').next().unwrap_or(lbl).trim();
    head.replace(':', "_")
}

fn canonical_mask_for_indices(indices: &[usize], n_taxa: usize) -> Vec<u64> {
    let n_words = (n_taxa + 63) / 64;
    let last_bits = n_taxa % 64;
    let last_mask = if last_bits == 0 {
        u64::MAX
    } else {
        (1u64 << last_bits) - 1
    };
    let mut mask = vec![0u64; n_words];
    for &idx in indices {
        if idx < n_taxa {
            mask[idx / 64] |= 1u64 << (idx % 64);
        }
    }
    if (mask[0] & 1) != 0 {
        for (wi, w) in mask.iter_mut().enumerate() {
            *w = !*w;
            if wi + 1 == n_words {
                *w &= last_mask;
            }
        }
    }
    mask
}

/// Projects a full-tree split set onto the ordered subset of shared tip indices, keeping only
/// nontrivial bipartitions (`2 <= side <= n_shared - 2`).
fn project_splits_to_subset(
    splits: &BTreeSet<Vec<u64>>,
    shared_old_indices: &[usize],
) -> BTreeSet<Vec<u64>> {
    let n_sub = shared_old_indices.len();
    if n_sub < 4 {
        return BTreeSet::new();
    }
    let mut out = BTreeSet::new();
    for sp in splits {
        let mut sub_idx = Vec::new();
        for (new_i, &old_i) in shared_old_indices.iter().enumerate() {
            if (sp[old_i / 64] & (1u64 << (old_i % 64))) != 0 {
                sub_idx.push(new_i);
            }
        }
        let c = sub_idx.len();
        if c >= 2 && c <= n_sub - 2 {
            out.insert(canonical_mask_for_indices(&sub_idx, n_sub));
        }
    }
    out
}

/// Computes exact Robinson-Foulds distance, max RF, normalized RF, and shared splits
/// between two trees expressed over the same ordered tip-label list.
pub fn compute_rf_between_newicks(
    nwk_a: &str,
    tips_a: &[String],
    nwk_b: &str,
    tips_b: &[String],
) -> (usize, usize, f64, usize) {
    let keys_a: Vec<String> = tips_a.iter().map(|s| normalize_tip_key(s)).collect();
    let idx_b: BTreeMap<String, usize> = tips_b
        .iter()
        .enumerate()
        .map(|(i, s)| (normalize_tip_key(s), i))
        .collect();
    let mut shared_labels = Vec::new();
    let mut map_a = Vec::new();
    let mut map_b = Vec::new();
    for (ia, k) in keys_a.iter().enumerate() {
        if let Some(&ib) = idx_b.get(k) {
            shared_labels.push(k.clone());
            map_a.push(ia);
            map_b.push(ib);
        }
    }
    let n_shared = shared_labels.len();
    if n_shared < 4 {
        return (0, 0, 0.0, 0);
    }
    let sa_raw = extract_canonical_splits_from_newick(nwk_a, tips_a);
    let sb_raw = extract_canonical_splits_from_newick(nwk_b, tips_b);
    let sa = project_splits_to_subset(&sa_raw, &map_a);
    let sb = project_splits_to_subset(&sb_raw, &map_b);
    let shared = sa.intersection(&sb).count();
    let rf = sa.len() + sb.len() - 2 * shared;
    let max_rf = sa.len() + sb.len();
    let nrf = if max_rf > 0 {
        rf as f64 / max_rf as f64
    } else {
        0.0
    };
    (rf, max_rf, nrf, shared)
}

#[derive(Clone, Debug)]
struct SimpleTreeNode {
    label: String,
    branch_len: f64,
    children: Vec<usize>,
    age_ma: f64,
    ci_min_ma: f64,
    ci_max_ma: f64,
}

/// Parses a rooted Newick string (optionally annotated with `[&age_ma=...,ci95={...,...}]`).
fn parse_annotated_rooted_newick(nwk: &str) -> (Vec<SimpleTreeNode>, usize) {
    let s = nwk.trim().trim_end_matches(';').trim();
    let b = s.as_bytes();
    let mut pos = 0usize;
    let mut nodes: Vec<SimpleTreeNode> = Vec::new();

    fn skip_ws(b: &[u8], pos: &mut usize) {
        while *pos < b.len() && b[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
    }

    fn parse_comment(b: &[u8], pos: &mut usize) -> String {
        skip_ws(b, pos);
        if *pos < b.len() && b[*pos] == b'[' {
            let start = *pos + 1;
            let mut depth = 1usize;
            *pos += 1;
            while *pos < b.len() && depth > 0 {
                if b[*pos] == b'[' {
                    depth += 1;
                } else if b[*pos] == b']' {
                    depth -= 1;
                }
                *pos += 1;
            }
            let end = pos.saturating_sub(1);
            return String::from_utf8_lossy(&b[start..end]).to_string();
        }
        String::new()
    }

    fn extract_key_f64(comment: &str, key: &str) -> Option<f64> {
        let needle = format!("{}=", key);
        let idx = comment.find(&needle)?;
        let rest = &comment[idx + needle.len()..];
        let mut end = 0usize;
        for ch in rest.chars() {
            if ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+' | 'e' | 'E') {
                end += ch.len_utf8();
            } else {
                break;
            }
        }
        rest[..end].parse::<f64>().ok()
    }

    fn extract_ci95(comment: &str) -> Option<(f64, f64)> {
        let idx = comment.find("ci95={")?;
        let rest = &comment[idx + 6..];
        let end = rest.find('}')?;
        let inner = &rest[..end];
        let mut parts = inner.split(',');
        let lo = parts.next()?.trim().parse::<f64>().ok()?;
        let hi = parts.next()?.trim().parse::<f64>().ok()?;
        Some((lo, hi))
    }

    fn parse_sub(b: &[u8], pos: &mut usize, nodes: &mut Vec<SimpleTreeNode>) -> usize {
        skip_ws(b, pos);
        let mut children = Vec::new();
        if *pos < b.len() && b[*pos] == b'(' {
            *pos += 1;
            loop {
                children.push(parse_sub(b, pos, nodes));
                skip_ws(b, pos);
                if *pos < b.len() && b[*pos] == b',' {
                    *pos += 1;
                } else if *pos < b.len() && b[*pos] == b')' {
                    *pos += 1;
                    break;
                } else {
                    break;
                }
            }
        }
        skip_ws(b, pos);
        let lstart = *pos;
        while *pos < b.len() && !matches!(b[*pos], b':' | b',' | b')' | b'[' | b';') {
            *pos += 1;
        }
        let label = String::from_utf8_lossy(&b[lstart..*pos]).trim().to_string();
        let comment = parse_comment(b, pos);
        skip_ws(b, pos);
        let mut branch_len = 0.0f64;
        if *pos < b.len() && b[*pos] == b':' {
            *pos += 1;
            skip_ws(b, pos);
            let nstart = *pos;
            while *pos < b.len() && !matches!(b[*pos], b',' | b')' | b'[' | b';' | b' ') {
                *pos += 1;
            }
            branch_len = String::from_utf8_lossy(&b[nstart..*pos])
                .trim()
                .parse::<f64>()
                .unwrap_or(0.0)
                .max(0.0);
        }
        let comment2 = if comment.is_empty() {
            parse_comment(b, pos)
        } else {
            comment
        };
        let age_ma = extract_key_f64(&comment2, "age_ma").unwrap_or(0.0);
        let (ci_min_ma, ci_max_ma) = extract_ci95(&comment2).unwrap_or((age_ma, age_ma));
        let id = nodes.len();
        nodes.push(SimpleTreeNode {
            label,
            branch_len,
            children,
            age_ma,
            ci_min_ma,
            ci_max_ma,
        });
        id
    }

    if b.is_empty() {
        return (nodes, 0);
    }
    let root = parse_sub(b, &mut pos, &mut nodes);
    // Compute ages from branch lengths whenever `[&age_ma=...]` is absent on internal nodes.
    let has_age_attr = nodes.iter().any(|n| n.age_ma > 0.01);
    if !has_age_attr && !nodes.is_empty() {
        fn calc_height(nid: usize, nodes: &mut [SimpleTreeNode]) -> f64 {
            let kids = nodes[nid].children.clone();
            if kids.is_empty() {
                nodes[nid].age_ma = 0.0;
                return 0.0;
            }
            let mut mx = 0.0f64;
            for k in kids {
                let h = calc_height(k, nodes) + nodes[k].branch_len;
                if h > mx {
                    mx = h;
                }
            }
            nodes[nid].age_ma = mx;
            nodes[nid].ci_min_ma = mx;
            nodes[nid].ci_max_ma = mx;
            mx
        }
        let _ = calc_height(root, &mut nodes);
    }
    (nodes, root)
}

fn sector_color(lbl: &str) -> &'static str {
    let ch = lbl.trim_start().chars().next().unwrap_or('A');
    match ch {
        'A' => "#475569",
        'B' => "#0d9488",
        'C' => "#2563eb",
        'D' => "#7c3aed",
        'E' => "#d97706",
        'F' => "#16a34a",
        'G' => "#0284c7",
        _ => "#64748b",
    }
}

fn collect_leaves_recursive(nid: usize, nodes: &[SimpleTreeNode], out: &mut Vec<usize>) {
    if nodes[nid].children.is_empty() {
        out.push(nid);
    } else {
        for &c in &nodes[nid].children {
            collect_leaves_recursive(c, nodes, out);
        }
    }
}

fn dominant_sector_color(nid: usize, nodes: &[SimpleTreeNode]) -> &'static str {
    let mut leaves = Vec::new();
    collect_leaves_recursive(nid, nodes, &mut leaves);
    if leaves.is_empty() {
        return "#64748b";
    }
    let mut counts: BTreeMap<char, usize> = BTreeMap::new();
    for &lf in &leaves {
        let ch = nodes[lf].label.trim_start().chars().next().unwrap_or('A');
        *counts.entry(ch).or_insert(0) += 1;
    }
    let best = counts
        .into_iter()
        .max_by_key(|(_, v)| *v)
        .map(|(k, _)| k)
        .unwrap_or('A');
    match best {
        'A' => "#475569",
        'B' => "#0d9488",
        'C' => "#2563eb",
        'D' => "#7c3aed",
        'E' => "#d97706",
        'F' => "#16a34a",
        'G' => "#0284c7",
        _ => "#64748b",
    }
}

/// Checks monophyly of each sector `[A]`-`[G]` present with `>= 2` tips in an unrooted tree's
/// canonical split set.
fn check_sector_monophyly(
    splits: &BTreeSet<Vec<u64>>,
    tip_labels: &[String],
) -> (usize, usize, Vec<String>) {
    let n = tip_labels.len();
    let mut by_sec: BTreeMap<char, Vec<usize>> = BTreeMap::new();
    for (i, lbl) in tip_labels.iter().enumerate() {
        if let Some(ch) = lbl.trim_start().chars().next() {
            if ('A'..='G').contains(&ch) {
                by_sec.entry(ch).or_default().push(i);
            }
        }
    }
    let mut passed = 0usize;
    let mut total = 0usize;
    let mut broken = Vec::new();
    for (sec, idxs) in by_sec {
        if idxs.len() < 2 || idxs.len() >= n - 1 {
            continue;
        }
        total += 1;
        let target_mask = canonical_mask_for_indices(&idxs, n);
        if splits.contains(&target_mask) {
            passed += 1;
        } else {
            broken.push(format!("[{}]", sec));
        }
    }
    (passed, total, broken)
}

/// Computes outgroup-rooted (`[A]` vs. `[B]-[G]`) root-to-tip distances from an unrooted or
/// arbitrarily rooted ML Newick tree. Returns `(cet_mean, cet_cv, cet/out, odont/myst, ziph/delph)`
/// where `cet_mean` and `cet_cv` summarize ingroup Cetacean (`[B]-[G]`) tips only.
/// Falls back to DFS from the parsed root when `[A]` is not monophyletic.
fn compute_r2t_stats(ml_nwk: &str) -> (f64, f64, f64, f64, f64) {
    let (nodes, root) = parse_annotated_rooted_newick(ml_nwk);
    if nodes.is_empty() {
        return (0.0, 0.0, 1.0, 1.0, 1.0);
    }

    let n = nodes.len();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut is_leaf = vec![false; n];
    let mut leaf_sec: Vec<Option<char>> = vec![None; n];
    let mut all_leaves: Vec<usize> = Vec::new();
    let mut out_leaves: BTreeSet<usize> = BTreeSet::new();

    for (u, nd) in nodes.iter().enumerate() {
        if nd.children.is_empty() {
            is_leaf[u] = true;
            let ch = nd.label.trim_start().chars().next();
            leaf_sec[u] = ch;
            all_leaves.push(u);
            if ch == Some('A') {
                out_leaves.insert(u);
            }
        } else if u == root && nd.children.len() == 2 {
            // Suppress arbitrary degree-2 bifurcating Newick root so edge weights match unrooted topology.
            let c0 = nd.children[0];
            let c1 = nd.children[1];
            let w_sum = nodes[c0].branch_len.max(0.0) + nodes[c1].branch_len.max(0.0);
            adj[c0].push((c1, w_sum));
            adj[c1].push((c0, w_sum));
        } else {
            for &c in &nd.children {
                let w = nodes[c].branch_len.max(0.0);
                adj[u].push((c, w));
                adj[c].push((u, w));
            }
        }
    }

    // Locate the undirected edge separating all [A] outgroup leaves from all ingroup leaves.
    let mut split_edge: Option<(usize, usize, f64)> = None;
    if !out_leaves.is_empty() && out_leaves.len() < all_leaves.len() {
        'outer: for u in 0..n {
            for &(v, w) in &adj[u] {
                if u > v {
                    continue;
                }
                // Traverse component containing `u` without crossing edge `(u, v)`.
                let mut seen = vec![false; n];
                let mut stack = vec![u];
                seen[u] = true;
                let mut comp_leaves = 0usize;
                let mut comp_out = 0usize;
                while let Some(x) = stack.pop() {
                    if is_leaf[x] {
                        comp_leaves += 1;
                        if out_leaves.contains(&x) {
                            comp_out += 1;
                        }
                    }
                    for &(nx, _) in &adj[x] {
                        if nx == v && x == u {
                            continue;
                        }
                        if nx == u && x == v {
                            continue;
                        }
                        if !seen[nx] {
                            seen[nx] = true;
                            stack.push(nx);
                        }
                    }
                }
                if comp_out == out_leaves.len() && comp_leaves == out_leaves.len() {
                    split_edge = Some((u, v, w));
                    break 'outer;
                } else if comp_out == 0 && comp_leaves == all_leaves.len() - out_leaves.len() {
                    split_edge = Some((v, u, w));
                    break 'outer;
                }
            }
        }
    }

    let mut r2t: Vec<(char, f64)> = Vec::new();
    if let Some((ou, cet, w)) = split_edge {
        // BFS on ingroup side starting at `cet` (blocking `ou`).
        let mut dist = vec![f64::NAN; n];
        let mut q = std::collections::VecDeque::new();
        dist[cet] = 0.5 * w;
        q.push_back(cet);
        while let Some(x) = q.pop_front() {
            for &(nx, ew) in &adj[x] {
                if nx == ou || !dist[nx].is_nan() {
                    continue;
                }
                dist[nx] = dist[x] + ew;
                q.push_back(nx);
            }
        }
        // BFS on outgroup side starting at `ou` (blocking `cet`).
        let mut odist = vec![f64::NAN; n];
        let mut oq = std::collections::VecDeque::new();
        odist[ou] = 0.5 * w;
        oq.push_back(ou);
        while let Some(x) = oq.pop_front() {
            for &(nx, ew) in &adj[x] {
                if nx == cet || !odist[nx].is_nan() {
                    continue;
                }
                odist[nx] = odist[x] + ew;
                oq.push_back(nx);
            }
        }
        for &lf in &all_leaves {
            let ch = leaf_sec[lf].unwrap_or('A');
            let d = if !dist[lf].is_nan() {
                dist[lf]
            } else {
                odist[lf]
            };
            if d.is_finite() {
                r2t.push((ch, d));
            }
        }
    } else {
        // Fallback: DFS from parsed root when [A] is not monophyletic.
        fn dfs(nid: usize, dist: f64, nodes: &[SimpleTreeNode], out: &mut Vec<(char, f64)>) {
            if nodes[nid].children.is_empty() {
                let ch = nodes[nid].label.trim_start().chars().next().unwrap_or('A');
                out.push((ch, dist));
            } else {
                for &c in &nodes[nid].children {
                    dfs(c, dist + nodes[c].branch_len.max(0.0), nodes, out);
                }
            }
        }
        dfs(root, 0.0, &nodes, &mut r2t);
    }

    if r2t.is_empty() {
        return (0.0, 0.0, 1.0, 1.0, 1.0);
    }
    let mean_for = |chs: &[char]| -> f64 {
        let sub: Vec<f64> = r2t
            .iter()
            .filter(|(c, _)| chs.contains(c))
            .map(|(_, d)| *d)
            .collect();
        if sub.is_empty() {
            0.0
        } else {
            sub.iter().sum::<f64>() / sub.len() as f64
        }
    };
    let cet_vals: Vec<f64> = r2t
        .iter()
        .filter(|(c, _)| matches!(c, 'B' | 'C' | 'D' | 'E' | 'F' | 'G'))
        .map(|(_, d)| *d)
        .collect();
    let stats_vals: &[f64] = if cet_vals.is_empty() {
        return (0.0, 0.0, 1.0, 1.0, 1.0);
    } else {
        &cet_vals
    };
    let mean = stats_vals.iter().sum::<f64>() / stats_vals.len() as f64;
    let var = stats_vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / stats_vals.len() as f64;
    let cv = if mean > 1e-9 {
        var.sqrt() / mean
    } else {
        0.0
    };
    let m_out = mean_for(&['A']);
    let m_cet = mean;
    let m_myst = mean_for(&['B', 'C']);
    let m_odont = mean_for(&['D', 'E', 'F', 'G']);
    let m_ziph = mean_for(&['E']);
    let m_delph = mean_for(&['G']);
    let ratio = |num: f64, den: f64| if den > 1e-9 && num > 0.0 { num / den } else { 1.0 };
    (
        mean,
        cv,
        ratio(m_cet, m_out),
        ratio(m_odont, m_myst),
        ratio(m_ziph, m_delph),
    )
}

fn functional_class_for_locus(name: &str) -> &'static str {
    let up = name.to_ascii_uppercase();
    if up.contains("SLC26A5") || up.contains("PRESTIN") {
        "Acoustic Motor"
    } else if up.contains("TMC1") {
        "Mechanotransduction"
    } else if up.contains("EPAS1") || up.contains("HIF") {
        "Hypoxia TF"
    } else if up.contains("FOXP2") {
        "Vocal/Neural Control"
    } else if up.contains("COX1") || up.contains("COI") || up.contains("CYTB") {
        "Mitochondrial OXPHOS"
    } else if up.contains("MB") || up.contains("MYOGLOBIN") {
        "O2 Storage"
    } else {
        "Nuclear Exon"
    }
}

fn extract_gated_locus_sequences(
    supermatrix_recs: &[(String, String)],
    allowed: &BTreeSet<String>,
    s0: usize,
    e0: usize,
) -> (Vec<String>, Vec<String>) {
    let locus_width = e0.saturating_sub(s0);
    if locus_width == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut labels = Vec::new();
    let mut seqs = Vec::new();
    for (hdr, seq) in supermatrix_recs {
        let key = normalize_tip_key(hdr);
        if !allowed.contains(&key) || seq.len() <= s0 {
            continue;
        }
        let end = e0.min(seq.len());
        let slice = &seq[s0..end];
        let valid = slice
            .bytes()
            .filter(|b| matches!(b, b'A' | b'C' | b'G' | b'T' | b'R' | b'Y'))
            .count();
        if (valid as f64 / locus_width as f64) < 0.50 {
            continue;
        }
        let mut uniform = String::with_capacity(locus_width);
        uniform.push_str(slice);
        for _ in slice.len()..locus_width {
            uniform.push('-');
        }
        labels.push(key);
        seqs.push(uniform);
    }
    (labels, seqs)
}

fn run_single_gene_analysis(
    locus_summary: &crate::partitioned_modeltest::PerLocusModelTestSummary,
    supermatrix_recs: &[(String, String)],
    species_nwk: &str,
    species_tips: &[String],
    species_node_ages: &BTreeMap<String, f64>,
    cal_specs: &[EmpiricalCalibrationSpec],
    b_replicates: usize,
    seed: u64,
    custom_functional_class: Option<&str>,
    custom_contrasts: &[crate::supermatrix_audit_util::CladeRateContrastSpec],
) -> Result<PerGeneClockRecord, String> {
    let s0 = locus_summary.start_col_1based.saturating_sub(1);
    let e0 = locus_summary.end_col_1based;
    let allowed: BTreeSet<String> = species_tips.iter().map(|s| normalize_tip_key(s)).collect();

    let (labels, seqs) = extract_gated_locus_sequences(supermatrix_recs, &allowed, s0, e0);
    if labels.len() < 8 {
        let sample_nwk: Vec<String> = species_tips.iter().take(4).cloned().collect();
        let sample_fa: Vec<String> = supermatrix_recs
            .iter()
            .take(4)
            .map(|(h, _)| normalize_tip_key(h))
            .collect();
        return Err(format!(
            "Locus '{}' has only {} usable gated taxa (< 8). Hint: check that Newick leaf labels match FASTA header prefixes before '|'. Sample Newick tips: [{}]; sample FASTA IDs: [{}].",
            locus_summary.locus_name,
            labels.len(),
            sample_nwk.join(", "),
            sample_fa.join(", ")
        ));
    }

    let rm = map_model_code(&locus_summary.winning_model_code);
    let (metrics, boot) = infer_native_ml_tree_with_bootstrap(
        &seqs,
        &labels,
        rm,
        b_replicates.max(50),
        seed,
    )?;

    // Build canonical split set & RF vs. pruned species tree
    let (rf, max_rf, nrf, shared) =
        compute_rf_between_newicks(&metrics.newick_tree, &labels, species_nwk, species_tips);
    let gene_splits = extract_canonical_splits_from_newick(&metrics.newick_tree, &labels);
    let (mono_pass, mono_tot, broken_clades) = check_sector_monophyly(&gene_splits, &labels);

    // Filter calibration specs to vertices still having >= 1 tip in this gene
    let gene_tip_set: BTreeSet<String> = labels.iter().cloned().collect();
    let filtered_cals: Vec<EmpiricalCalibrationSpec> = cal_specs
        .iter()
        .map(|cs| {
            let mut c = cs.clone();
            c.tip_prefixes = cs
                .tip_prefixes
                .iter()
                .map(|p| normalize_tip_key(p))
                .filter(|p| gene_tip_set.contains(p))
                .collect();
            c
        })
        .collect();

    let n_taxa = labels.len();
    let full_mask: u64 = if n_taxa >= 64 {
        u64::MAX
    } else {
        (1u64 << n_taxa) - 1
    };
    let dummy_msc = CoalescentEngineRunResult {
        engine_name: "per-gene".to_string(),
        engine_mode: "Native".to_string(),
        taxa_count: n_taxa,
        gene_tree_count: 1,
        total_quartets_evaluated: 0,
        satisfied_quartet_score: 0,
        normalized_quartet_score: 0.0,
        mean_local_posterior_pp1: 0.0,
        mean_branch_length_cu: 0.0,
        wall_clock_ms: 0.0,
        species_tree_newick: String::new(),
        focal_branches: Vec::new(),
    };

    let lsd = solve_empirical_lsd2_from_ml_tree(
        &metrics.newick_tree,
        &labels,
        full_mask,
        &boot.split_support_pct_by_mask,
        &dummy_msc,
        &filtered_cals,
        locus_summary.length_bp,
        seed.wrapping_add(97),
    )?;

    // Rooted substitution-rate stats from the ML tree topology
    let (r2t_mean, r2t_cv, cet_out, odont_myst, ziph_delph) =
        compute_r2t_stats(&metrics.newick_tree);
    let (sector_r2t_means, max_sector_rate_ratio) =
        compute_sector_r2t_means_and_spread(&metrics.newick_tree);
    let clade_contrast_ratios =
        compute_custom_clade_contrasts(&sector_r2t_means, custom_contrasts);

    // Terminal 5'/3' splice-isoform QC screen across aligned coding sequences
    let aligned_pairs: Vec<(String, String)> = labels
        .iter()
        .cloned()
        .zip(seqs.iter().cloned())
        .collect();
    let isoform_rep = crate::splice_isoform_util::detect_terminal_splice_isoforms(
        &aligned_pairs,
        &crate::splice_isoform_util::SpliceIsoformQcConfig::default(),
    );
    let splice_isoform_alerts = isoform_rep.summary_strings();

    let mut node_summaries = Vec::new();
    let mut sq_err = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut n_cmp = 0usize;
    for cn in &lsd.calibrated_nodes {
        let sup_age = species_node_ages
            .get(&cn.node_id)
            .copied()
            .unwrap_or(cn.age_ma);
        let res = cn.age_ma - sup_age;
        if cn.age_ma > 0.0 && sup_age > 0.0 {
            sq_err += res * res;
            max_abs = max_abs.max(res.abs());
            n_cmp += 1;
        }
        node_summaries.push(GeneNodeClockSummary {
            node_id: cn.node_id.clone(),
            age_ma: (cn.age_ma * 100.0).round() / 100.0,
            ci_min_ma: (cn.ci_min_ma * 100.0).round() / 100.0,
            ci_max_ma: (cn.ci_max_ma * 100.0).round() / 100.0,
            supermatrix_age_ma: (sup_age * 100.0).round() / 100.0,
            residual_ma: (res * 100.0).round() / 100.0,
            ufboot_pct: (cn.ufboot_pct * 10.0).round() / 10.0,
        });
    }
    let age_rmsd = if n_cmp > 0 {
        (sq_err / n_cmp as f64).sqrt()
    } else {
        0.0
    };

    let display_label = locus_summary
        .locus_name
        .split('/')
        .next()
        .unwrap_or(&locus_summary.locus_name)
        .trim()
        .to_string();

    Ok(PerGeneClockRecord {
        locus_name: locus_summary.locus_name.clone(),
        functional_class: custom_functional_class
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| functional_class_for_locus(&locus_summary.locus_name).to_string()),
        display_label,
        length_bp: locus_summary.length_bp,
        n_taxa,
        winning_model: locus_summary.winning_model_code.clone(),
        partition_rate_r: locus_summary.proportional_rate_r,
        rcfv: locus_summary.rcfv_locus,
        mean_ufboot_pct: (boot.mean_split_support_pct * 10.0).round() / 10.0,
        total_tree_length: (metrics.total_tree_length * 10000.0).round() / 10000.0,
        rf_distance: rf,
        max_rf,
        normalized_rf: (nrf * 10000.0).round() / 10000.0,
        shared_splits: shared,
        monophyly_passed_count: mono_pass,
        monophyly_total_count: mono_tot,
        broken_clades,
        clock_rate_subs_per_myr: lsd.clock_rate_subs_per_myr,
        rate_fold_vs_slowest: 1.0,
        lsd2_objective_q: lsd.lsd2_objective_q,
        r2t_mean_subst: (r2t_mean * 10000.0).round() / 10000.0,
        r2t_cv: (r2t_cv * 1000.0).round() / 1000.0,
        cet_to_out_rate_ratio: (cet_out * 1000.0).round() / 1000.0,
        odont_to_myst_rate_ratio: (odont_myst * 1000.0).round() / 1000.0,
        ziph_to_delph_rate_ratio: (ziph_delph * 1000.0).round() / 1000.0,
        sector_r2t_means,
        max_sector_rate_ratio,
        clade_contrast_ratios,
        splice_isoform_alerts,
        node_summaries,
        age_rmsd_ma: (age_rmsd * 100.0).round() / 100.0,
        max_abs_age_residual_ma: (max_abs * 100.0).round() / 100.0,
        ml_newick: metrics.newick_tree,
        timetree_newick: lsd.timetree_newick,
        tip_labels: labels,
    })
}

/// Runs individual ML tree + relaxed-clock inference across the requested loci (default: top 5
/// `>= 1,000 bp` nuclear/mitochondrial markers), saves `trees/per_gene_clock_incongruence.json`,
/// and writes `figures/<fig_prefix>-fig8-per-gene-clocks.svg`.
pub fn run_per_gene_clock_incongruence(
    cfg: &DeclarativeStudyConfig,
    manifest: &SupervisorRunManifest,
    _report: &MultiCompartmentStudyReport,
    run_dir: &Path,
    labs_fig_dir: Option<&Path>,
    requested_loci: &[String],
    b_replicates: usize,
) -> Result<PerGeneClockIncongruenceReport, String> {
    let pm_path = run_dir.join("trees").join("partitioned_modeltest_summary.json");
    let pm_txt = fs::read_to_string(&pm_path)
        .map_err(|e| format!("Failed to read {}: {}", pm_path.display(), e))?;
    let pm: PartitionedSupermatrixMlResult =
        serde_json::from_str(&pm_txt).map_err(|e| format!("Bad {}: {}", pm_path.display(), e))?;

    let sp_nwk_path = run_dir
        .join("trees")
        .join(format!("{}_partitioned_ry3_ml.nwk", cfg.study_slug));
    let species_nwk = fs::read_to_string(&sp_nwk_path)
        .map_err(|e| format!("Failed to read {}: {}", sp_nwk_path.display(), e))?;
    let (sp_nodes, _sp_root) = parse_annotated_rooted_newick(&species_nwk);
    let species_tips: Vec<String> = sp_nodes
        .iter()
        .filter(|n| n.children.is_empty() && !n.label.is_empty())
        .map(|n| normalize_tip_key(&n.label))
        .collect();

    let fasta_path = run_dir.join("alignments").join(&cfg.supermatrix_fasta_name);
    let recs = read_multi_fasta_lossy_upper(&fasta_path);
    if recs.is_empty() {
        return Err(format!("Empty supermatrix FASTA: {}", fasta_path.display()));
    }

    let species_node_ages: BTreeMap<String, f64> = manifest
        .calibrated_nodes
        .iter()
        .map(|cn| (cn.node_id.clone(), cn.age_ma))
        .collect();
    let cal_specs: Vec<EmpiricalCalibrationSpec> = cfg
        .calibrated_nodes
        .iter()
        .map(|cn| EmpiricalCalibrationSpec {
            node_id: cn.node_id.clone(),
            clade_name: cn.clade_name.clone(),
            sector_code: cn.sector_code.clone(),
            tip_prefixes: cn.tip_prefixes.clone(),
            fossil_or_biogeo_anchor: cn.fossil_or_biogeo_anchor.clone(),
            ci_min_ma: cn.ci_min_ma,
            ci_max_ma: cn.ci_max_ma,
            trophic_guild: cn.trophic_guild.clone(),
            key_enzymes_or_loci: cn.key_enzymes_or_loci.clone(),
            ecosystem_role: cn.ecosystem_role.clone(),
        })
        .collect();

    // Resolve requested loci (or auto-pick top 5 >= 1,000 bp)
    let mut selected = Vec::new();
    if !requested_loci.is_empty() {
        let available: Vec<String> = pm
            .per_locus_models
            .iter()
            .map(|l| l.locus_name.clone())
            .collect();
        for req in requested_loci {
            let r_up = req.trim().to_ascii_uppercase();
            if let Some(found) = pm.per_locus_models.iter().find(|l| {
                let lu = l.locus_name.to_ascii_uppercase();
                let short = lu.split('/').next().unwrap_or(&lu);
                short == r_up || lu.contains(&r_up)
            }) {
                if found.length_bp < 1000 {
                    eprintln!(
                        "[gene-clocks] Skipping '{}' ({} bp < 1,000 bp clock floor).",
                        found.locus_name, found.length_bp
                    );
                } else {
                    selected.push(found.clone());
                }
            } else {
                return Err(format!(
                    "Requested locus '{}' in per_gene_clocks did not match any locus in this study. Available loci: [{}]",
                    req,
                    available.join(", ")
                ));
            }
        }
    } else {
        for l in pm.per_locus_models.iter().filter(|l| l.length_bp >= 1000) {
            selected.push(l.clone());
            if selected.len() >= 5 {
                break;
            }
        }
    }
    if selected.is_empty() {
        return Err("No valid loci >= 1,000 bp matched for per-gene clock analysis.".to_string());
    }

    let mut genes = Vec::new();
    for (gi, loc) in selected.iter().enumerate() {
        eprintln!(
            "[gene-clocks] ({}/{}) Inferring ML tree + relaxed clock for '{}' ({} bp, {})...",
            gi + 1,
            selected.len(),
            loc.locus_name,
            loc.length_bp,
            loc.winning_model_code
        );
        let custom_fc = cfg
            .locus_defs
            .iter()
            .find(|ld| {
                let lu = loc.locus_name.to_ascii_uppercase();
                let short = lu.split('/').next().unwrap_or(&lu);
                ld.canonical.eq_ignore_ascii_case(short)
                    || ld.display_name.eq_ignore_ascii_case(&loc.locus_name)
            })
            .and_then(|ld| ld.functional_class.as_deref());
        let rec = run_single_gene_analysis(
            loc,
            &recs,
            &species_nwk,
            &species_tips,
            &species_node_ages,
            &cal_specs,
            b_replicates,
            cfg.manuscript_prose.seed_base.wrapping_add(800 + gi as u64 * 131),
            custom_fc,
            &cfg.clade_rate_contrasts,
        )?;
        eprintln!(
            "  -> {} | rate={:.4e} /Myr (r={:.3}) | nRF={:.3} (RF={}/{}) | mono={}/{} | RMSD={:.2} Ma",
            rec.display_label,
            rec.clock_rate_subs_per_myr,
            rec.partition_rate_r,
            rec.normalized_rf,
            rec.rf_distance,
            rec.max_rf,
            rec.monophyly_passed_count,
            rec.monophyly_total_count,
            rec.age_rmsd_ma
        );
        genes.push(rec);
    }

    let min_rate = genes
        .iter()
        .map(|g| g.clock_rate_subs_per_myr)
        .filter(|r| *r > 0.0)
        .fold(f64::INFINITY, f64::min);
    let max_rate = genes
        .iter()
        .map(|g| g.clock_rate_subs_per_myr)
        .fold(0.0f64, f64::max);
    let denom = if min_rate.is_finite() && min_rate > 0.0 {
        min_rate
    } else {
        1.0
    };
    for g in &mut genes {
        g.rate_fold_vs_slowest = ((g.clock_rate_subs_per_myr / denom) * 100.0).round() / 100.0;
    }

    // Pairwise nRF matrix across the genes
    let ng = genes.len();
    let mut pairwise = vec![vec![0.0f64; ng]; ng];
    for i in 0..ng {
        for j in (i + 1)..ng {
            let (_rf, _mrf, nrf, _sh) = compute_rf_between_newicks(
                &genes[i].ml_newick,
                &genes[i].tip_labels,
                &genes[j].ml_newick,
                &genes[j].tip_labels,
            );
            let r = (nrf * 10000.0).round() / 10000.0;
            pairwise[i][j] = r;
            pairwise[j][i] = r;
        }
    }

    let mean_nrf = if ng > 0 {
        genes.iter().map(|g| g.normalized_rf).sum::<f64>() / ng as f64
    } else {
        0.0
    };
    let sector_labels: Vec<(String, String)> = if cfg.figure_theme.fig2_sec_ranges.is_empty() {
        vec![
            ("[A]".to_string(), "Outgroups".to_string()),
            ("[B]".to_string(), "Sector B".to_string()),
            ("[C]".to_string(), "Sector C".to_string()),
            ("[D]".to_string(), "Sector D".to_string()),
            ("[E]".to_string(), "Sector E".to_string()),
            ("[F]".to_string(), "Sector F".to_string()),
            ("[G]".to_string(), "Sector G".to_string()),
        ]
    } else {
        cfg.figure_theme
            .fig2_sec_ranges
            .iter()
            .map(|r| (r.0.clone(), r.3.clone()))
            .collect()
    };

    let mut tip_display_names = BTreeMap::new();
    for sl in &cfg.species_slots {
        let k = normalize_tip_key(&sl.tip_code);
        if !sl.species.trim().is_empty() {
            tip_display_names.insert(k, abbreviate_binomial_gc(sl.species.trim()));
        }
    }
    for (hdr, _) in &recs {
        let k = normalize_tip_key(hdr);
        if let Some(sp) = hdr.split('|').nth(1).map(str::trim).filter(|s| !s.is_empty()) {
            tip_display_names.entry(k).or_insert_with(|| abbreviate_binomial_gc(sp));
        }
    }

    let report_out = PerGeneClockIncongruenceReport {
        study_slug: cfg.study_slug.clone(),
        fig_prefix: cfg.fig_prefix.clone(),
        species_tree_n_taxa: species_tips.len(),
        species_tree_n_loci: pm.n_partitions,
        bootstrap_replicates: b_replicates.max(50),
        genes,
        pairwise_nrf_matrix: pairwise,
        max_rate_fold_spread: if min_rate.is_finite() && min_rate > 0.0 {
            ((max_rate / min_rate) * 100.0).round() / 100.0
        } else {
            1.0
        },
        mean_nrf_vs_species_tree: (mean_nrf * 10000.0).round() / 10000.0,
        sector_labels,
        tip_display_names,
    };

    let json_path = run_dir.join("trees").join("per_gene_clock_incongruence.json");
    let json_txt = serde_json::to_string_pretty(&report_out)
        .map_err(|e| format!("Failed serializing gene-clock report: {}", e))?;
    fs::write(&json_path, json_txt)
        .map_err(|e| format!("Failed writing {}: {}", json_path.display(), e))?;

    let svg = render_per_gene_clocks_svg(&report_out, cfg.figure_theme.fig1_max_ma.max(90.0));
    let svg_name = format!("{}-fig8-per-gene-clocks.svg", cfg.fig_prefix);
    let fig_dir = run_dir.join("figures");
    fs::create_dir_all(&fig_dir).map_err(|e| e.to_string())?;
    fs::write(fig_dir.join(&svg_name), &svg).map_err(|e| e.to_string())?;
    if let Some(ld) = labs_fig_dir {
        let _ = fs::create_dir_all(ld);
        let _ = fs::write(ld.join(&svg_name), &svg);
    }
    eprintln!(
        "[gene-clocks] Saved {} & {}",
        json_path.display(),
        fig_dir.join(&svg_name).display()
    );
    Ok(report_out)
}

/// Renders the 2x3 publication-light `Figure 8` SVG: Panels A-E individual gene relaxed-clock
/// chronograms (`max_ma -> 0 Ma` with two-sided 95% HPD bars) + Panel F synthesis dashboard.
pub fn render_per_gene_clocks_svg(report: &PerGeneClockIncongruenceReport, max_ma: f64) -> String {
    let w = 1600.0f64;
    let h = 1180.0f64;
    let mut svg = String::with_capacity(64 * 1024);
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {:.0} {:.0}\" width=\"100%\" height=\"100%\" style=\"background:#ffffff;font-family:'Inter','Segoe UI',system-ui,sans-serif;\">\n",
        w, h
    ));

    let pad_x = 20.0;
    let pad_y = 20.0;
    let gap_x = 18.0;
    let gap_y = 20.0;
    let cell_w = (w - 2.0 * pad_x - 2.0 * gap_x) / 3.0;
    let cell_h = (h - 2.0 * pad_y - gap_y - 46.0) / 2.0;
    let safe_max_ma = if max_ma.is_finite() && max_ma > 10.0 {
        max_ma
    } else {
        95.0
    };

    // Panels A-E: 5 individual relaxed-clock gene trees
    for (idx, g) in report.genes.iter().take(5).enumerate() {
        let col = (idx % 3) as f64;
        let row = (idx / 3) as f64;
        let px = pad_x + col * (cell_w + gap_x);
        let py = pad_y + row * (cell_h + gap_y);
        let panel_ltr = (b'A' + idx as u8) as char;

        svg.push_str(&format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"8\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1.2\"/>\n",
            px, py, cell_w, cell_h
        ));
        svg.push_str(&format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"42\" rx=\"8\" fill=\"#0f172a\"/>\n",
            px, py, cell_w
        ));
        svg.push_str(&format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"10\" fill=\"#0f172a\"/>\n",
            px, py + 32.0, cell_w
        ));
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12.5\" font-weight=\"800\" fill=\"#ffffff\">Panel {} | {} ({} bp, {})</text>\n",
            px + 12.0,
            py + 18.0,
            panel_ltr,
            xml_escape(&g.display_label),
            g.length_bp,
            xml_escape(&g.winning_model)
        ));
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"9.5\" font-weight=\"600\" fill=\"#cbd5e1\">Rate: {:.2}×10⁻³ /Myr ({:.1}×)  •  nRF={:.2}  •  Mono {}/{}  •  RMSD={:.1} Ma</text>\n",
            px + 12.0,
            py + 34.0,
            g.clock_rate_subs_per_myr * 1000.0,
            g.rate_fold_vs_slowest,
            g.normalized_rf,
            g.monophyly_passed_count,
            g.monophyly_total_count,
            g.age_rmsd_ma
        ));

        // Tree plotting viewport
        let tx0 = px + 18.0;
        let tx1 = px + cell_w - 108.0;
        let ty0 = py + 58.0;
        let ty1 = py + cell_h - 32.0;

        // Vertical time ticks (90, 66, 36, 15, 0 Ma)
        let (nodes, root) = parse_annotated_rooted_newick(&g.timetree_newick);
        let root_age = if !nodes.is_empty() {
            nodes[root].age_ma.max(safe_max_ma * 0.65)
        } else {
            safe_max_ma
        };
        let panel_max_ma = safe_max_ma.max(root_age * 1.06);
        let map_x = |age: f64| -> f64 {
            let clamped = age.clamp(0.0, panel_max_ma);
            tx1 - (clamped / panel_max_ma) * (tx1 - tx0)
        };

        let mut placed_tick_xs: Vec<f64> = Vec::new();
        for &tk in &[90.0f64, 66.0, 36.0, 15.0, 0.0] {
            if tk > panel_max_ma {
                continue;
            }
            let xk = map_x(tk);
            svg.push_str(&format!(
                "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#e2e8f0\" stroke-width=\"0.9\" stroke-dasharray=\"2,3\"/>\n",
                xk, ty0, xk, ty1
            ));
            if placed_tick_xs.iter().all(|&px_t| (xk - px_t).abs() >= 28.0) {
                placed_tick_xs.push(xk);
                svg.push_str(&format!(
                    "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"8.5\" font-weight=\"700\" fill=\"#475569\">{:.0} Ma</text>\n",
                    xk, ty1 + 13.0, tk
                ));
            }
        }
        // Highlight K-Pg (66 Ma) & Eocene-Oligocene (33.9 Ma) subtle label
        let x_eo = map_x(33.9);
        svg.push_str(&format!(
            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"#94a3b8\" stroke-width=\"0.8\" stroke-dasharray=\"4,4\"/>\n",
            x_eo, ty0, x_eo, ty1
        ));

        if !nodes.is_empty() {
            let mut leaves = Vec::new();
            collect_leaves_recursive(root, &nodes, &mut leaves);
            let n_lf = leaves.len().max(1);
            let mut y_coord = vec![0.0f64; nodes.len()];
            for (i, &lf) in leaves.iter().enumerate() {
                y_coord[lf] = ty0 + (i as f64 + 0.5) * (ty1 - ty0) / n_lf as f64;
            }
            fn assign_y(nid: usize, nodes: &[SimpleTreeNode], y_coord: &mut [f64]) -> f64 {
                if nodes[nid].children.is_empty() {
                    return y_coord[nid];
                }
                let mut sum = 0.0;
                for &c in &nodes[nid].children {
                    sum += assign_y(c, nodes, y_coord);
                }
                let ym = sum / nodes[nid].children.len() as f64;
                y_coord[nid] = ym;
                ym
            }
            let _ = assign_y(root, &nodes, &mut y_coord);

            // Draw branches recursively
            fn draw_rec(
                nid: usize,
                nodes: &[SimpleTreeNode],
                y_coord: &[f64],
                map_x: &dyn Fn(f64) -> f64,
                tip_names: &BTreeMap<String, String>,
                svg: &mut String,
            ) {
                let x_p = map_x(nodes[nid].age_ma);
                let col = dominant_sector_color(nid, nodes);
                if !nodes[nid].children.is_empty() {
                    let mut ys = Vec::new();
                    for &c in &nodes[nid].children {
                        ys.push(y_coord[c]);
                    }
                    let y_lo = ys.iter().copied().fold(f64::INFINITY, f64::min);
                    let y_hi = ys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    svg.push_str(&format!(
                        "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"{}\" stroke-width=\"1.45\" stroke-linecap=\"butt\"/>\n",
                        x_p, y_lo, x_p, y_hi, col
                    ));
                    for &c in &nodes[nid].children {
                        let x_c = map_x(nodes[c].age_ma);
                        let c_col = dominant_sector_color(c, nodes);
                        svg.push_str(&format!(
                            "<line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" stroke=\"{}\" stroke-width=\"1.45\" stroke-linecap=\"butt\"/>\n",
                            x_p, y_coord[c], x_c, y_coord[c], c_col
                        ));
                        draw_rec(c, nodes, y_coord, map_x, tip_names, svg);
                    }
                    // Two-sided 95% HPD bar on internal node
                    let x_lo = map_x(nodes[nid].ci_max_ma);
                    let x_hi = map_x(nodes[nid].ci_min_ma);
                    if (x_hi - x_lo).abs() >= 1.5 {
                        svg.push_str(&format!(
                            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"3.4\" rx=\"1\" fill=\"{}\" fill-opacity=\"0.28\" stroke=\"{}\" stroke-width=\"0.6\"/>\n",
                            x_lo.min(x_hi), y_coord[nid] - 1.7, (x_hi - x_lo).abs(), col, col
                        ));
                    }
                } else {
                    let tip_col = sector_color(&nodes[nid].label);
                    svg.push_str(&format!(
                        "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2.3\" fill=\"{}\"/>\n",
                        x_p, y_coord[nid], tip_col
                    ));
                    let norm_k = normalize_tip_key(&nodes[nid].label);
                    let short = nodes[nid]
                        .label
                        .replace('_', ":")
                        .chars()
                        .take(6)
                        .collect::<String>();
                    if let Some(binom) = tip_names.get(&norm_k) {
                        svg.push_str(&format!(
                            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"6.6\" font-weight=\"700\" fill=\"#0f172a\">{} <tspan font-style=\"italic\" font-weight=\"500\" fill=\"#334155\">{}</tspan></text>\n",
                            x_p + 4.5,
                            y_coord[nid] + 2.3,
                            xml_escape(&short),
                            xml_escape(binom)
                        ));
                    } else {
                        svg.push_str(&format!(
                            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"7.2\" font-weight=\"600\" fill=\"#334155\">{}</text>\n",
                            x_p + 4.5,
                            y_coord[nid] + 2.4,
                            xml_escape(&short)
                        ));
                    }
                }
            }
            draw_rec(root, &nodes, &y_coord, &map_x, &report.tip_display_names, &mut svg);
        }

        // Bottom caption strip inside panel
        let broken_txt = if g.broken_clades.is_empty() {
            "All sectors monophyletic".to_string()
        } else {
            format!("Non-mono: {}", g.broken_clades.join(" "))
        };
        let isoform_tag = if g.splice_isoform_alerts.is_empty() {
            String::new()
        } else {
            format!(" • [ISOFORM:{}]", g.splice_isoform_alerts.len())
        };
        let footer_fill = if g.splice_isoform_alerts.is_empty() {
            "#475569"
        } else {
            "#b45309"
        };
        let contrast_prefix = if !g.clade_contrast_ratios.is_empty() {
            g.clade_contrast_ratios
                .iter()
                .take(2)
                .map(|(lbl, val)| format!("{}={:.2}×", lbl, val))
                .collect::<Vec<_>>()
                .join(" • ")
        } else {
            format!(
                "Odon/Myst={:.2}× • Ziph/Delph={:.2}×",
                g.odont_to_myst_rate_ratio, g.ziph_to_delph_rate_ratio
            )
        };
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"8.1\" font-weight=\"600\" fill=\"{}\">{} • r2t CV={:.2} • {}{}</text>\n",
            px + 12.0,
            py + cell_h - 6.0,
            footer_fill,
            xml_escape(&contrast_prefix),
            g.r2t_cv,
            xml_escape(&broken_txt),
            xml_escape(&isoform_tag)
        ));
    }

    // Panel F: Clock-Rate vs Topological Incongruence & Node-Age Residual (ΔMa) Heatmap
    let fx = pad_x + 2.0 * (cell_w + gap_x);
    let fy = pad_y + (cell_h + gap_y);
    svg.push_str(&format!(
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"8\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1.2\"/>\n",
        fx, fy, cell_w, cell_h
    ));
    svg.push_str(&format!(
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"42\" rx=\"8\" fill=\"#1e3a8a\"/>\n",
        fx, fy, cell_w
    ));
    svg.push_str(&format!(
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"10\" fill=\"#1e3a8a\"/>\n",
        fx, fy + 32.0, cell_w
    ));
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12.5\" font-weight=\"800\" fill=\"#ffffff\">Panel F | Rate Heterogeneity &amp; Age Residuals</text>\n",
        fx + 12.0,
        fy + 18.0
    ));
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"9.5\" font-weight=\"600\" fill=\"#dbeafe\">Max Rate Spread: {:.1}×  •  Mean nRF vs. {}-Locus Tree: {:.3}</text>\n",
        fx + 12.0,
        fy + 34.0,
        report.max_rate_fold_spread,
        report.species_tree_n_loci,
        report.mean_nrf_vs_species_tree
    ));

    // Top sub-chart: Clock Rate (bars, teal/blue) & nRF (bars, amber/crimson)
    let bx = fx + 82.0;
    let bar_max_w = cell_w - 165.0;
    let max_rate = report
        .genes
        .iter()
        .map(|g| g.clock_rate_subs_per_myr)
        .fold(1e-6f64, f64::max);
    let mut cy = fy + 64.0;
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"9.5\" font-weight=\"800\" fill=\"#0f172a\">Clock Rate (×10⁻³ subs/site/Myr) &amp; Topological nRF</text>\n",
        fx + 12.0, cy - 8.0
    ));
    for g in report.genes.iter().take(5) {
        let rw = ((g.clock_rate_subs_per_myr / max_rate) * bar_max_w).max(2.0);
        let nw = (g.normalized_rf.clamp(0.0, 1.0) * bar_max_w).max(2.0);
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"9.4\" font-weight=\"800\" fill=\"#0f172a\">{}</text>\n",
            bx - 8.0, cy + 12.0, xml_escape(&g.display_label)
        ));
        svg.push_str(&format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"10\" rx=\"2\" fill=\"#0284c7\"/>\n",
            bx, cy + 1.0, rw
        ));
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"8.2\" font-weight=\"700\" fill=\"#0369a1\">{:.2} ({:.1}×)</text>\n",
            bx + rw + 5.0, cy + 9.5, g.clock_rate_subs_per_myr * 1000.0, g.rate_fold_vs_slowest
        ));
        let nrf_col = if g.normalized_rf >= 0.35 {
            "#dc2626"
        } else if g.normalized_rf >= 0.20 {
            "#d97706"
        } else {
            "#16a34a"
        };
        svg.push_str(&format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"9\" rx=\"2\" fill=\"{}\"/>\n",
            bx, cy + 13.0, nw, nrf_col
        ));
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"8.0\" font-weight=\"700\" fill=\"{}\">nRF={:.2}</text>\n",
            bx + nw + 5.0, cy + 20.5, nrf_col, g.normalized_rf
        ));
        cy += 31.0;
    }

    // Bottom sub-chart: Node-Age Residual Heatmap (ΔMa = t_gene - t_supermatrix)
    let hy = cy + 24.0;
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"9.5\" font-weight=\"800\" fill=\"#0f172a\">Node-Age Residual ΔMa (Gene − {}-Locus Chronogram)</text>\n",
        fx + 12.0, hy - 8.0, report.species_tree_n_loci
    ));
    let hm_x = fx + 72.0;
    let hm_w = cell_w - 86.0;
    let n_genes = report.genes.len().max(1).min(5);
    let cell_mw = hm_w / n_genes as f64;
    let cell_mh = 26.0;

    // Column headers
    for (gi, g) in report.genes.iter().take(5).enumerate() {
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"8.4\" font-weight=\"800\" fill=\"#0f172a\">{}</text>\n",
            hm_x + (gi as f64 + 0.5) * cell_mw,
            hy + 8.0,
            xml_escape(&g.display_label)
        ));
    }

    let node_ids = [
        "Node I", "Node II", "Node III", "Node IV", "Node V", "Node VI", "Node VII", "Node VIII",
    ];
    for (ni, nid) in node_ids.iter().enumerate() {
        let ry = hy + 14.0 + ni as f64 * cell_mh;
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"8.4\" font-weight=\"700\" fill=\"#334155\">{}</text>\n",
            hm_x - 6.0, ry + 16.5, nid
        ));
        for (gi, g) in report.genes.iter().take(5).enumerate() {
            let cx = hm_x + gi as f64 * cell_mw;
            let res = g
                .node_summaries
                .iter()
                .find(|s| s.node_id == *nid)
                .map(|s| s.residual_ma)
                .unwrap_or(0.0);
            let mag = (res.abs() / 12.0).clamp(0.0, 1.0);
            let (bg, fg) = if res > 0.25 {
                let g_ch = (235.0 - mag * 145.0) as u8;
                let b_ch = (235.0 - mag * 175.0) as u8;
                (
                    format!("rgb(254,{},{})", g_ch, b_ch),
                    if mag > 0.55 { "#ffffff" } else { "#7f1d1d" },
                )
            } else if res < -0.25 {
                let r_ch = (235.0 - mag * 195.0) as u8;
                let g_ch = (242.0 - mag * 120.0) as u8;
                (
                    format!("rgb({},{},254)", r_ch, g_ch),
                    if mag > 0.55 { "#ffffff" } else { "#1e3a8a" },
                )
            } else {
                ("#f1f5f9".to_string(), "#334155")
            };
            svg.push_str(&format!(
                "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"{}\" stroke=\"#ffffff\" stroke-width=\"1.2\"/>\n",
                cx, ry, cell_mw, cell_mh, bg
            ));
            svg.push_str(&format!(
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"8.2\" font-weight=\"700\" fill=\"{}\">{:+.1}</text>\n",
                cx + cell_mw * 0.5,
                ry + 16.5,
                fg,
                res
            ));
        }
    }
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"7.9\" font-weight=\"600\" fill=\"#475569\">Red = older than {}-locus tree (+Ma)  •  Blue = younger (−Ma)  •  Loci &lt;1,000 bp omitted</text>\n",
        fx + 12.0,
        fy + cell_h - 6.0,
        report.species_tree_n_loci
    ));

    // Bottom sector color legend bar across full canvas
    let ly = h - 26.0;
    svg.push_str(&format!(
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"28\" rx=\"6\" fill=\"#f1f5f9\" stroke=\"#cbd5e1\" stroke-width=\"0.9\"/>\n",
        pad_x, ly - 14.0, w - 2.0 * pad_x
    ));
    let palette = [
        ("[A]", "#475569"),
        ("[B]", "#0d9488"),
        ("[C]", "#2563eb"),
        ("[D]", "#7c3aed"),
        ("[E]", "#d97706"),
        ("[F]", "#16a34a"),
        ("[G]", "#0284c7"),
    ];
    let color_for = |code: &str| -> &'static str {
        palette
            .iter()
            .find(|(k, _)| *k == code)
            .map(|(_, c)| *c)
            .unwrap_or("#64748b")
    };
    let legend_items: Vec<(String, &'static str)> = if report.sector_labels.is_empty() {
        palette
            .iter()
            .map(|(k, c)| {
                let lbl = if *k == "[A]" {
                    "[A] Outgroups".to_string()
                } else {
                    format!("{} Sector {}", k, &k[1..2])
                };
                (lbl, *c)
            })
            .collect()
    } else {
        report
            .sector_labels
            .iter()
            .take(7)
            .map(|(k, name)| (format_sector_legend_label(k, name), color_for(k)))
            .collect()
    };
    let legend_taxon_lex = crate::taxon_italic_util::TaxonItalicLexicon::from_species_and_families(
        report.tip_display_names.values().map(String::as_str),
        std::iter::empty::<&str>(),
    );
    let step = (w - 2.0 * pad_x - 36.0) / legend_items.len().max(1) as f64;
    for (li, (txt, col)) in legend_items.iter().enumerate() {
        let lx = pad_x + 22.0 + li as f64 * step;
        svg.push_str(&format!(
            "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"4.5\" fill=\"{}\"/>\n",
            lx, ly, col
        ));
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"10.0\" font-weight=\"700\" fill=\"#0f172a\">{}</text>\n",
            lx + 9.0, ly + 3.5, legend_taxon_lex.italicize_svg_xml(txt)
        ));
    }

    svg.push_str("</svg>\n");
    svg
}

/// Renders HTML `Figure 8` card + `Table 3E` copy-box summarizing per-gene clock and topological incongruence.
pub fn render_per_gene_clocks_html_block(
    report: &PerGeneClockIncongruenceReport,
    svg_content: &str,
) -> (String, String) {
    let fig_html = format!(
        "<figure id=\"fig-8\" class=\"labs-figure-card labs-figure-card--print-full\"><div class=\"labs-copy-box-header\"><span class=\"labs-copy-title\">Figure 8. Individual Gene Relaxed-Clock Chronograms (Panels A-E) &amp; Rate/Topology Incongruence Dashboard (Panel F)</span></div><div class=\"labs-inline-svg-figure\">{}</div><figcaption>Individual ML trees dated under identical autocorrelated relaxed-clock fossil priors (Nodes I-VIII; two-sided 95% HPD bands) across {} focal genes (&ge; 1,000 bp), revealing {:.1}&times; clock-rate variation and mean normalized Robinson-Foulds distance nRF = {:.3} against the {}-locus partitioned species tree.</figcaption></figure>",
        svg_content, report.genes.len(), report.max_rate_fold_spread, report.mean_nrf_vs_species_tree, report.species_tree_n_loci
    );

    let mut rows = String::new();
    for g in &report.genes {
        let broken = if g.broken_clades.is_empty() {
            "None".to_string()
        } else {
            g.broken_clades.join(", ")
        };
        let qc_badge = if g.splice_isoform_alerts.is_empty() {
            String::new()
        } else {
            format!(" <span style=\"color:#b45309;font-weight:700;\">[ISOFORM:{}]</span>", g.splice_isoform_alerts.len())
        };
        rows.push_str(&format!(
            "<tr><td><strong>{}</strong>{}</td><td>{}</td><td>{} bp</td><td>{}</td><td>{}</td><td>{:.3}</td><td>{:.2}&times;10<sup>&minus;3</sup> ({:.1}&times;)</td><td>{:.2}</td><td>{:.2}&times; / {:.2}&times;</td><td>{}/{} ({})</td><td>{:.3} ({}/{})</td><td>{:.2} / {:+.2}</td></tr>",
            xml_escape(&g.display_label),
            qc_badge,
            xml_escape(&g.functional_class),
            g.length_bp,
            g.n_taxa,
            xml_escape(&g.winning_model),
            g.partition_rate_r,
            g.clock_rate_subs_per_myr * 1000.0,
            g.rate_fold_vs_slowest,
            g.r2t_cv,
            g.odont_to_myst_rate_ratio,
            g.ziph_to_delph_rate_ratio,
            g.monophyly_passed_count,
            g.monophyly_total_count,
            xml_escape(&broken),
            g.normalized_rf,
            g.rf_distance,
            g.max_rf,
            g.age_rmsd_ma,
            g.max_abs_age_residual_ma
        ));
    }
    let table_html = format!(
        "<div class=\"labs-copy-box\" data-copy-mode=\"table\"><div class=\"labs-copy-box-header\"><span class=\"labs-copy-title\">Table 3E. Individual Gene Clock-Rate, Root-to-Tip Heterogeneity &amp; Topological Incongruence vs. {}-Locus Species Tree</span></div><div class=\"labs-table-scroll\"><table class=\"labs-data-table labs-compact-table\"><thead><tr><th>Gene</th><th>Functional Class</th><th>Len</th><th>N</th><th>Model</th><th>Part. r</th><th>Clock Rate (/Myr)</th><th>r2t CV</th><th>Od/My &bull; Zi/De</th><th>Monophyly (Broken)</th><th>nRF (RF/Max)</th><th>RMSD / Max |&Delta;Ma|</th></tr></thead><tbody>{}</tbody></table></div><div class=\"labs-box-tool-footer\">Per-Gene ML (B={} RELL) + Native TimeTreeLSD2 Relaxed Clock &bull; Loci &lt;1,000 bp omitted</div></div>",
        report.species_tree_n_loci, rows, report.bootstrap_replicates
    );
    (fig_html, table_html)
}

/// Renders LaTeX `Figure 8` and `Table 3E` blocks for `main.tex`.
pub fn render_per_gene_clocks_latex_block(
    report: &PerGeneClockIncongruenceReport,
    pdf_filename: &str,
) -> (String, String) {
    let fig_tex = format!(
        "\\begin{{figure}}[htbp]\\centering\\includegraphics[width=0.95\\textwidth]{{figures/{}}}\\caption{{Individual gene relaxed-clock chronograms (Panels A--E) and rate/topology incongruence dashboard (Panel F) across {} focal loci (max rate spread {:.1}$\\times$, mean nRF = {:.3} vs. the {}-locus partitioned species tree).}}\\end{{figure}}",
        pdf_filename, report.genes.len(), report.max_rate_fold_spread, report.mean_nrf_vs_species_tree, report.species_tree_n_loci
    );
    let mut rows = String::new();
    for g in &report.genes {
        rows.push_str(&format!(
            "{} & {} bp & {} & {} & {:.2} ({:.1}$\\times$) & {:.2} & {}/{} & {:.3} & {:.2} \\\\\n",
            g.display_label.replace('_', "\\_"),
            g.length_bp,
            g.n_taxa,
            g.winning_model.replace('_', "\\_"),
            g.clock_rate_subs_per_myr * 1000.0,
            g.rate_fold_vs_slowest,
            g.r2t_cv,
            g.monophyly_passed_count,
            g.monophyly_total_count,
            g.normalized_rf,
            g.age_rmsd_ma
        ));
    }
    let tbl_tex = format!(
        "\\begin{{table}}[htbp]\\centering\\small\\caption{{Table 3E. Individual Gene Clock-Rate and Topological Incongruence vs. {}-Locus Species Tree.}}\n\\begin{{tabular}}{{lrllrrrrr}}\\hline\nGene & Len & N & Model & Rate ($\\times 10^{{-3}}$/Myr) & CV & Mono & nRF & RMSD (Ma) \\\\\\hline\n{}\\hline\\end{{tabular}}\\end{{table}}",
        report.species_tree_n_loci, rows
    );
    (fig_tex, tbl_tex)
}

/// Helper to load `trees/per_gene_clock_incongruence.json` if present on disk.
pub fn load_per_gene_clock_report(run_dir: &Path) -> Option<PerGeneClockIncongruenceReport> {
    let p = run_dir.join("trees").join("per_gene_clock_incongruence.json");
    let txt = fs::read_to_string(p).ok()?;
    serde_json::from_str(&txt).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rf_distance_identical_vs_swapped_trees() {
        let tips = vec![
            "A_T001".to_string(),
            "B_T002".to_string(),
            "C_T003".to_string(),
            "D_T004".to_string(),
            "E_T005".to_string(),
        ];
        let t1 = "((A_T001:0.1,B_T002:0.1):0.1,(C_T003:0.1,(D_T004:0.1,E_T005:0.1):0.1):0.1);";
        let t2 = "((A_T001:0.1,C_T003:0.1):0.1,(B_T002:0.1,(D_T004:0.1,E_T005:0.1):0.1):0.1);";
        let (rf0, max0, nrf0, _sh0) = compute_rf_between_newicks(t1, &tips, t1, &tips);
        assert_eq!(rf0, 0);
        assert_eq!(max0, 4);
        assert!((nrf0 - 0.0).abs() < 1e-9);
        let (rf1, max1, nrf1, _sh1) = compute_rf_between_newicks(t1, &tips, t2, &tips);
        assert!(rf1 > 0 && max1 == 4 && nrf1 > 0.0);
    }

    #[test]
    fn test_render_per_gene_clocks_svg_well_formed() {
        let rep = PerGeneClockIncongruenceReport {
            study_slug: "test".to_string(),
            fig_prefix: "test".to_string(),
            species_tree_n_taxa: 4,
            species_tree_n_loci: 5,
            bootstrap_replicates: 100,
            genes: vec![PerGeneClockRecord {
                locus_name: "SLC26A5".to_string(),
                display_label: "SLC26A5".to_string(),
                functional_class: "Acoustic Motor".to_string(),
                length_bp: 2223,
                n_taxa: 4,
                winning_model: "GTR+F+G4".to_string(),
                partition_rate_r: 0.20,
                rcfv: 0.0044,
                mean_ufboot_pct: 90.0,
                total_tree_length: 0.25,
                rf_distance: 0,
                max_rf: 2,
                normalized_rf: 0.0,
                shared_splits: 1,
                monophyly_passed_count: 1,
                monophyly_total_count: 1,
                broken_clades: Vec::new(),
                clock_rate_subs_per_myr: 0.001,
                rate_fold_vs_slowest: 1.0,
                lsd2_objective_q: 0.01,
                r2t_mean_subst: 0.08,
                r2t_cv: 0.12,
                cet_to_out_rate_ratio: 1.1,
                odont_to_myst_rate_ratio: 1.3,
                ziph_to_delph_rate_ratio: 0.9,
                sector_r2t_means: BTreeMap::new(),
                max_sector_rate_ratio: 1.3,
                clade_contrast_ratios: vec![("Octo/Deca".to_string(), 1.45)],
                splice_isoform_alerts: vec!["T1 3'-terminal [100-130]: core 99.0% vs term 30.0% (20 diffs)".to_string()],
                node_summaries: vec![GeneNodeClockSummary {
                    node_id: "Node I".to_string(),
                    age_ma: 70.0,
                    ci_min_ma: 65.0,
                    ci_max_ma: 75.0,
                    supermatrix_age_ma: 70.1,
                    residual_ma: -0.1,
                    ufboot_pct: 95.0,
                }],
                age_rmsd_ma: 0.1,
                max_abs_age_residual_ma: 0.1,
                ml_newick: "((A_T001:0.1,B_T002:0.1):0.1,(C_T003:0.1,D_T004:0.1):0.1);".to_string(),
                timetree_newick: "((A_T001:70.0,B_T002:70.0)[&age_ma=70.0,ci95={65.0,75.0}]:0.0,(C_T003:30.0,D_T004:30.0)[&age_ma=30.0,ci95={25.0,35.0}]:40.0)[&age_ma=70.0,ci95={65.0,75.0}];".to_string(),
                tip_labels: vec!["A_T001".into(), "B_T002".into(), "C_T003".into(), "D_T004".into()],
            }],
            pairwise_nrf_matrix: vec![vec![0.0]],
            max_rate_fold_spread: 1.0,
            mean_nrf_vs_species_tree: 0.0,
            sector_labels: vec![
                ("[A]".to_string(), "Mollusca Outgroups (n=6)".to_string()),
                ("[B]".to_string(), "Nautiloidea (n=3)".to_string()),
            ],
            tip_display_names: BTreeMap::new(),
        };
        let svg = render_per_gene_clocks_svg(&rep, 95.0);
        assert!(svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>"));
        assert!(!svg.contains("NaN"));
        assert!(svg.contains("Panel A | SLC26A5"));
        assert!(svg.contains("Panel F | Rate Heterogeneity"));
        assert!(svg.contains("5-Locus Tree"), "Expected dynamic locus count in Panel F");
        assert!(svg.contains("[A] Mollusca Outgroups"), "Expected dynamic sector label");
        assert!(svg.contains("[B] Nautiloidea"), "Expected dynamic non-cetacean sector label");
        assert!(!svg.contains("Balaenidae"), "Should not contain hardcoded Cetacea legend");
        assert!(svg.contains("[ISOFORM:1]"), "Expected isoform warning tag in panel footer");
        assert!(svg.contains("Octo/Deca=1.45×"), "Expected JSON-configured clade contrast in panel footer");
    }

    #[test]
    fn test_r2t_stats_invariant_to_arbitrary_rooting() {
        // Same unrooted tree: ((A1:0.05,A2:0.05):0.10, (B1:0.01,B2:0.01):0.02, ((E1:0.02,E2:0.02):0.01,(G1:0.04,G2:0.04):0.01):0.03)
        // Rooted between A clade and ingroup:
        let r_out = "((A_T001:0.05,A_T002:0.05):0.05,((B_T012:0.01,B_T013:0.01):0.02,((E_T028:0.02,E_T029:0.02):0.01,(G_T047:0.04,G_T049:0.04):0.01):0.03):0.05);";
        // Arbitrarily re-rooted inside Delphinidae G (split edge G1 vs rest):
        let r_delph = "(G_T047:0.02,(G_T049:0.04,((E_T028:0.02,E_T029:0.02):0.01,((B_T012:0.01,B_T013:0.01):0.02,(A_T001:0.05,A_T002:0.05):0.10):0.03):0.01):0.02);";
        let s1 = compute_r2t_stats(r_out);
        let s2 = compute_r2t_stats(r_delph);
        assert!((s1.0 - s2.0).abs() < 1e-9, "cet_mean mismatch: {} vs {}", s1.0, s2.0);
        assert!((s1.1 - s2.1).abs() < 1e-9, "cet_cv mismatch: {} vs {}", s1.1, s2.1);
        assert!((s1.2 - s2.2).abs() < 1e-9, "cet/out mismatch: {} vs {}", s1.2, s2.2);
        assert!((s1.3 - s2.3).abs() < 1e-9, "odont/myst mismatch: {} vs {}", s1.3, s2.3);
        assert!((s1.4 - s2.4).abs() < 1e-9, "ziph/delph mismatch: {} vs {}", s1.4, s2.4);
        // Verify exact analytical Odontoceti > Mysticeti and Ziph < Delph:
        // dist(B) = 0.05 + 0.02 + 0.01 = 0.08; dist(E) = 0.05 + 0.03 + 0.01 + 0.02 = 0.11; dist(G) = 0.05 + 0.03 + 0.01 + 0.04 = 0.13
        assert!((s1.3 - (0.12 / 0.08)).abs() < 1e-9);
        assert!((s1.4 - (0.11 / 0.13)).abs() < 1e-9);
    }

    #[test]
    fn test_extract_gated_locus_sequences_drops_truncated_and_pads_ragged() {
        let allowed: BTreeSet<String> = ["A_T001", "B_T002", "C_T003"]
            .into_iter()
            .map(String::from)
            .collect();
        let recs = vec![
            ("A_T001|Full".to_string(), "A".repeat(2223)),
            ("B_T002|Truncated120".to_string(), "C".repeat(120)),
            ("C_T003|Ragged1800".to_string(), "G".repeat(1800)),
        ];
        let (labels, seqs) = extract_gated_locus_sequences(&recs, &allowed, 0, 2223);
        assert_eq!(labels, vec!["A_T001".to_string(), "C_T003".to_string()]);
        assert_eq!(seqs.len(), 2);
        assert_eq!(seqs[0].len(), 2223);
        assert_eq!(seqs[1].len(), 2223);
        assert!(seqs[1][..1800].bytes().all(|b| b == b'G'));
        assert!(seqs[1][1800..].bytes().all(|b| b == b'-'));
    }
}
