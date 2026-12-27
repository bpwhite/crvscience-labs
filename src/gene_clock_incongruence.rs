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
pub struct StandaloneSectorQuerySpec {
    pub cache_key: String,
    pub sector_prefix: String,
    #[serde(default = "default_sector_target_n")]
    pub target_n: usize,
    pub min_bp: usize,
    pub max_bp: usize,
    pub query: String,
}

fn default_sector_target_n() -> usize {
    10
}

fn default_min_gene_clock_bp() -> usize {
    1000
}

fn default_true_gc() -> bool {
    true
}

fn default_gen_code_1() -> u8 {
    1
}

/// Declarative specification for one independent, non-chimeric single-gene dataset
/// (1 NCBI accession = 1 tip; zero concatenation across specimens).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StandaloneGenePanelSpec {
    pub locus_name: String,
    pub display_label: String,
    pub functional_class: String,
    #[serde(default = "default_true_gc")]
    pub is_protein_coding: bool,
    #[serde(default)]
    pub is_nuclear: bool,
    #[serde(default = "default_gen_code_1")]
    pub genetic_code_table: u8,
    pub min_bp: usize,
    pub max_bp: usize,
    #[serde(default = "default_target_otus_64")]
    pub target_otus: usize,
    /// Optional explicit `(sector_letter, species_binomial, accession)` single-specimen records.
    #[serde(default)]
    pub pinned_sector_accessions: Vec<(String, String, String)>,
    #[serde(default)]
    pub queries: Vec<StandaloneSectorQuerySpec>,
}

fn default_target_otus_64() -> usize {
    64
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerGeneClockIncongruenceReport {
    pub study_slug: String,
    pub fig_prefix: String,
    pub species_tree_n_taxa: usize,
    pub species_tree_n_loci: usize,
    pub bootstrap_replicates: usize,
    #[serde(default = "default_min_gene_clock_bp")]
    pub min_gene_clock_bp: usize,
    #[serde(default)]
    pub standalone_single_gene_mode: bool,
    #[serde(default)]
    pub composite_otus_count: usize,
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
/// `>= min_gene_clock_bp` nuclear/mitochondrial markers, or all independent non-chimeric
/// `standalone_gene_panels` when configured), saves `trees/per_gene_clock_incongruence.json`,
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
    let min_clock_bp: usize = std::env::var("CRV_MIN_GENE_CLOCK_BP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .or(cfg.min_gene_clock_bp)
        .unwrap_or(1000);

    if !cfg.standalone_gene_panels.is_empty() {
        return run_standalone_single_gene_suite(
            cfg,
            manifest,
            run_dir,
            labs_fig_dir,
            b_replicates,
            min_clock_bp,
        );
    }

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

    // Resolve requested loci (or auto-pick top 5 >= min_clock_bp)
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
                if found.length_bp < min_clock_bp {
                    eprintln!(
                        "[gene-clocks] Skipping '{}' ({} bp < {} bp clock floor).",
                        found.locus_name, found.length_bp, min_clock_bp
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
        for l in pm.per_locus_models.iter().filter(|l| l.length_bp >= min_clock_bp) {
            selected.push(l.clone());
            if selected.len() >= 5 {
                break;
            }
        }
    }
    if selected.is_empty() {
        return Err(format!(
            "No valid loci >= {} bp matched for per-gene clock analysis.",
            min_clock_bp
        ));
    }

    let mut genes = Vec::new();
    let mut clock_bar = crate::progress_util::ProgressBar::new("Per-Gene Clocks", selected.len());
    clock_bar.start(&format!(
        "{} loci (B={})",
        selected.len(),
        b_replicates
    ));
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
        clock_bar.inc(&format!(
            "{} (nRF={:.3}, RMSD={:.1} Ma)",
            rec.display_label, rec.normalized_rf, rec.age_rmsd_ma
        ));
        genes.push(rec);
    }
    clock_bar.finish(&format!("{} gene clocks solved", genes.len()));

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
        min_gene_clock_bp: min_clock_bp,
        standalone_single_gene_mode: false,
        composite_otus_count: 0,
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

#[derive(Clone)]
struct PruneNode {
    label: String,
    branch_len: Option<f64>,
    children: Vec<PruneNode>,
}

fn parse_prune_node(s: &[u8], pos: &mut usize) -> Option<PruneNode> {
    while *pos < s.len() && s[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    if *pos >= s.len() {
        return None;
    }
    let mut children = Vec::new();
    if s[*pos] == b'(' {
        *pos += 1;
        loop {
            if let Some(ch) = parse_prune_node(s, pos) {
                children.push(ch);
            }
            while *pos < s.len() && s[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            if *pos < s.len() && s[*pos] == b',' {
                *pos += 1;
                continue;
            }
            if *pos < s.len() && s[*pos] == b')' {
                *pos += 1;
            }
            break;
        }
    }
    let mut lbl = String::new();
    let mut bl_str = String::new();
    let mut in_bl = false;
    while *pos < s.len() && !matches!(s[*pos], b',' | b')' | b';') {
        if s[*pos] == b'[' {
            while *pos < s.len() && s[*pos] != b']' {
                *pos += 1;
            }
            if *pos < s.len() {
                *pos += 1;
            }
            continue;
        }
        if s[*pos] == b':' {
            in_bl = true;
            *pos += 1;
            continue;
        }
        let ch = s[*pos] as char;
        if in_bl {
            if !ch.is_ascii_whitespace() {
                bl_str.push(ch);
            }
        } else {
            lbl.push(ch);
        }
        *pos += 1;
    }
    let branch_len = if bl_str.is_empty() {
        None
    } else {
        bl_str.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0)
    };
    Some(PruneNode {
        label: lbl.trim().to_string(),
        branch_len,
        children,
    })
}

fn prune_ast_node(
    node: PruneNode,
    keep_and_relabel: &BTreeMap<String, String>,
    used: &mut BTreeSet<String>,
) -> Option<PruneNode> {
    if node.children.is_empty() {
        let key = normalize_tip_key(&node.label);
        let mapped = keep_and_relabel.get(&key)?;
        if !used.insert(mapped.clone()) {
            return None;
        }
        return Some(PruneNode {
            label: mapped.clone(),
            branch_len: node.branch_len,
            children: Vec::new(),
        });
    }
    let mut kept = Vec::with_capacity(node.children.len());
    for ch in node.children {
        if let Some(pk) = prune_ast_node(ch, keep_and_relabel, used) {
            kept.push(pk);
        }
    }
    if kept.is_empty() {
        None
    } else if kept.len() == 1 {
        let mut only = kept.remove(0);
        let sum_bl = match (only.branch_len, node.branch_len) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        only.branch_len = sum_bl;
        Some(only)
    } else {
        Some(PruneNode {
            label: String::new(),
            branch_len: node.branch_len,
            children: kept,
        })
    }
}

fn fmt_prune_node(node: &PruneNode, out: &mut String, include_bl: bool) {
    if node.children.is_empty() {
        out.push_str(&node.label);
    } else {
        out.push('(');
        for (i, ch) in node.children.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            fmt_prune_node(ch, out, true);
        }
        out.push(')');
    }
    if include_bl {
        if let Some(bl) = node.branch_len {
            out.push_str(&format!(":{:.6}", bl));
        }
    }
}

/// Prunes a Newick tree to leaves present in `keep_and_relabel`, relabels surviving leaves to
/// canonical species slots (deduplicated so each slot appears at most once), collapses unary
/// internal nodes by summing branch lengths, and returns `Some(newick)` iff `>= 4` leaves survive.
pub fn prune_and_relabel_newick_for_msc(
    nwk: &str,
    keep_and_relabel: &BTreeMap<String, String>,
) -> Option<String> {
    let mut pos = 0usize;
    let root = parse_prune_node(nwk.trim().as_bytes(), &mut pos)?;
    let mut used: BTreeSet<String> = BTreeSet::new();
    let pruned = prune_ast_node(root, keep_and_relabel, &mut used)?;
    if used.len() < 4 {
        return None;
    }
    let mut out = String::with_capacity(nwk.len());
    fmt_prune_node(&pruned, &mut out, false);
    out.push(';');
    Some(out)
}

/// Replaces Newick leaf labels using `tip_to_key` (e.g. specimen ID -> canonical species slot)
/// so independent non-chimeric gene trees can be compared or fed into Quartet MSC by species.
#[allow(dead_code)]
fn relabel_newick_leaves(nwk: &str, tip_to_key: &BTreeMap<String, String>) -> String {
    let mut out = String::with_capacity(nwk.len() + 64);
    let b = nwk.as_bytes();
    let mut i = 0usize;
    let mut after_colon = false;
    while i < b.len() {
        let ch = b[i];
        if ch == b'[' {
            while i < b.len() && b[i] != b']' {
                out.push(b[i] as char);
                i += 1;
            }
            if i < b.len() {
                out.push(']');
                i += 1;
            }
            continue;
        }
        if ch == b':' {
            after_colon = true;
            out.push(':');
            i += 1;
            continue;
        }
        if matches!(ch, b'(' | b')' | b',' | b';') {
            after_colon = false;
            out.push(ch as char);
            i += 1;
            continue;
        }
        if !after_colon && !ch.is_ascii_whitespace() {
            let start = i;
            while i < b.len() && !matches!(b[i], b'(' | b')' | b',' | b':' | b';' | b'[') {
                i += 1;
            }
            let tok = std::str::from_utf8(&b[start..i]).unwrap_or("").trim();
            if let Some(mapped) = tip_to_key.get(&normalize_tip_key(tok)) {
                out.push_str(mapped);
            } else {
                out.push_str(tok);
            }
        } else {
            out.push(ch as char);
            i += 1;
        }
    }
    out
}

/// Computes species-collapsed normalized Robinson-Foulds distance between two trees whose leaf
/// labels represent independent specimens (`tip_a -> species`, `tip_b -> species`).
/// Picks one deterministic representative tip per shared canonical species binomial on each tree.
pub fn compute_species_collapsed_rf(
    nwk_a: &str,
    tips_a: &[String],
    species_a: &BTreeMap<String, String>,
    nwk_b: &str,
    tips_b: &[String],
    species_b: &BTreeMap<String, String>,
) -> (usize, usize, f64, usize) {
    let mut rep_a: BTreeMap<String, usize> = BTreeMap::new();
    for (i, t) in tips_a.iter().enumerate() {
        if let Some(sp) = species_a.get(&normalize_tip_key(t)) {
            let sp_k = sp.trim().to_ascii_lowercase();
            rep_a.entry(sp_k).or_insert(i);
        }
    }
    let mut rep_b: BTreeMap<String, usize> = BTreeMap::new();
    for (i, t) in tips_b.iter().enumerate() {
        if let Some(sp) = species_b.get(&normalize_tip_key(t)) {
            let sp_k = sp.trim().to_ascii_lowercase();
            rep_b.entry(sp_k).or_insert(i);
        }
    }
    let mut map_a = Vec::new();
    let mut map_b = Vec::new();
    for (sp, &ia) in &rep_a {
        if let Some(&ib) = rep_b.get(sp) {
            map_a.push(ia);
            map_b.push(ib);
        }
    }
    let n_shared = map_a.len();
    if n_shared < 4 {
        return (0, 0, 0.0, 0);
    }
    let sa_raw = extract_canonical_splits_from_newick(nwk_a, tips_a);
    let sb_raw = extract_canonical_splits_from_newick(nwk_b, tips_b);
    let sa = project_splits_to_subset(&sa_raw, &map_a);
    let sb = project_splits_to_subset(&sb_raw, &map_b);
    let shared = sa.intersection(&sb).count();
    let max_rf = 2 * (n_shared - 3);
    let rf = sa.len() + sb.len() - 2 * shared;
    let nrf = if max_rf > 0 { rf as f64 / max_rf as f64 } else { 0.0 };
    (rf, max_rf, nrf, shared)
}

fn canonical_binomial_prefix(org: &str) -> String {
    let toks: Vec<&str> = org
        .split('(')
        .next()
        .unwrap_or(org)
        .split_whitespace()
        .collect();
    if toks.len() >= 2 {
        format!("{} {}", toks[0], toks[1])
    } else {
        org.trim().to_string()
    }
}

fn parse_org_from_header(hdr: &str) -> String {
    let body = hdr.trim_start_matches('>').split_once(' ').map(|x| x.1).unwrap_or(hdr);
    let clean = body
        .replace("PREDICTED:", "")
        .replace("UNVERIFIED:", "");
    let toks: Vec<&str> = clean.split_whitespace().collect();
    if toks.len() >= 2 {
        let g = toks[0].trim_matches(|c: char| !c.is_ascii_alphabetic());
        let s = toks[1].trim_matches(|c: char| !c.is_ascii_alphabetic());
        if g.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && s.chars().next().is_some_and(|c| c.is_ascii_lowercase())
        {
            return format!("{} {}", g, s);
        }
    }
    "Unknown taxon".to_string()
}

/// Executes an independent, non-chimeric single-gene phylogenomic & relaxed-clock suite across
/// `cfg.standalone_gene_panels` (1 NCBI accession = 1 tip; zero sequence concatenation across
/// specimens). Updates `Table 3D` (`trees/partitioned_modeltest_summary.json`), `Figure 8`
/// (`Panels A–F` + `Panel G` Dashboard), and species-level Quartet MSC (`multi-compartment-report.json`).
fn run_standalone_single_gene_suite(
    cfg: &DeclarativeStudyConfig,
    manifest: &SupervisorRunManifest,
    run_dir: &Path,
    labs_fig_dir: Option<&Path>,
    b_replicates: usize,
    min_clock_bp: usize,
) -> Result<PerGeneClockIncongruenceReport, String> {
    use crate::fetch::FastaRecord;
    use crate::mafft_native::{align_sequences_mafft_native_with_config, MafftNativeConfig, MafftNativeStrategy};
    use crate::partitioned_modeltest::{infer_partitioned_supermatrix_ml_with_bootstrap, PartitionLocusInput};
    use crate::supermatrix_audit_util::{clean_acgt_only, discover_entrez_with_retry_shared};
    use crate::supervisor_study::batch_fetch_ncbi_accessions;

    let ws_root = crate::supervisor::resolve_crv_workspace_root();
    let cache_dir = ws_root.join("crvscience-labs").join("cache").join(&cfg.cache_subdir);
    let _ = fs::create_dir_all(&cache_dir);
    let aln_dir = run_dir.join("alignments");
    let _ = fs::create_dir_all(&aln_dir);

    let ref_nwk_path = run_dir
        .join("trees")
        .join(format!("{}_partitioned_ry3_ml.nwk", cfg.study_slug));
    let ref_nwk = fs::read_to_string(&ref_nwk_path)
        .map_err(|e| format!("Failed reading reference tree {}: {}", ref_nwk_path.display(), e))?;
    let (ref_nodes, _) = parse_annotated_rooted_newick(&ref_nwk);
    let ref_tips: Vec<String> = ref_nodes
        .iter()
        .filter(|n| n.children.is_empty() && !n.label.is_empty())
        .map(|n| normalize_tip_key(&n.label))
        .collect();
    let mut ref_tip_species: BTreeMap<String, String> = BTreeMap::new();
    let mut species_to_canon_slot: BTreeMap<String, String> = BTreeMap::new();
    for sl in &cfg.species_slots {
        let tk = normalize_tip_key(&sl.tip_code);
        let sp = canonical_binomial_prefix(&sl.species);
        ref_tip_species.insert(tk.clone(), sp.clone());
        species_to_canon_slot.entry(sp.to_ascii_lowercase()).or_insert(tk);
    }

    let species_node_ages: BTreeMap<String, f64> = manifest
        .calibrated_nodes
        .iter()
        .map(|cn| (cn.node_id.clone(), cn.age_ma))
        .collect();

    let mut genes: Vec<PerGeneClockRecord> = Vec::new();
    let mut gene_species_maps: Vec<BTreeMap<String, String>> = Vec::new();
    let mut table3d_models: Vec<crate::partitioned_modeltest::PerLocusModelTestSummary> = Vec::new();
    let mut tip_display_names: BTreeMap<String, String> = BTreeMap::new();
    for sl in &cfg.species_slots {
        tip_display_names.insert(normalize_tip_key(&sl.tip_code), abbreviate_binomial_gc(&sl.species));
    }
    let mut msc_species_gene_trees: Vec<String> = Vec::new();
    let b_reps = b_replicates.max(100);

    for (pi, panel) in cfg.standalone_gene_panels.iter().enumerate() {
        eprintln!(
            "[standalone-gene] ({}/{}) Fetching & auditing non-chimeric '{}' ({}..{} bp, code {})...",
            pi + 1,
            cfg.standalone_gene_panels.len(),
            panel.locus_name,
            panel.min_bp,
            panel.max_bp,
            panel.genetic_code_table
        );
        let mut seen_base_acc: BTreeSet<String> = BTreeSet::new();
        // (sector_char, species, acc, cleaned_seq)
        let mut raw_rows: Vec<(char, String, String, String)> = Vec::new();

        if !panel.pinned_sector_accessions.is_empty() {
            let accs: Vec<String> = panel.pinned_sector_accessions.iter().map(|t| t.2.clone()).collect();
            let fetched = batch_fetch_ncbi_accessions(&accs, &cache_dir).unwrap_or_default();
            for (sec_s, sp_lbl, acc) in &panel.pinned_sector_accessions {
                let base = acc.split('.').next().unwrap_or(acc).to_ascii_uppercase();
                if !seen_base_acc.insert(base) {
                    continue;
                }
                if let Some((_hdr, seq_raw)) = fetched.get(acc) {
                    let c = clean_acgt_only(seq_raw);
                    if c.len() >= panel.min_bp.min(250) {
                        let clipped = if c.len() > panel.max_bp {
                            c[..panel.max_bp].to_string()
                        } else {
                            c
                        };
                        let sec_ch = sec_s.trim().chars().next().unwrap_or('A').to_ascii_uppercase();
                        raw_rows.push((sec_ch, canonical_binomial_prefix(sp_lbl), acc.clone(), clipped));
                    }
                }
            }
        }

        for sq in &panel.queries {
            if raw_rows.len() >= panel.target_otus {
                break;
            }
            let items = discover_entrez_with_retry_shared(
                &sq.cache_key,
                &sq.query,
                sq.target_n.saturating_mul(2).max(8),
                sq.min_bp,
                sq.max_bp,
                &cache_dir,
            )
            .unwrap_or_default();
            let sec_ch = sq.sector_prefix.trim().chars().next().unwrap_or('A').to_ascii_uppercase();
            let mut added = 0usize;
            for (sm, seq_raw) in items {
                if added >= sq.target_n || raw_rows.len() >= panel.target_otus {
                    break;
                }
                let base = sm.accession.split('.').next().unwrap_or(&sm.accession).to_ascii_uppercase();
                if base.is_empty() || !seen_base_acc.insert(base) {
                    continue;
                }
                let c = clean_acgt_only(&seq_raw);
                if c.len() < panel.min_bp.min(250) {
                    continue;
                }
                let clipped = if c.len() > panel.max_bp {
                    c[..panel.max_bp].to_string()
                } else {
                    c
                };
                let sp = if !sm.organism.trim().is_empty() && sm.organism != "Organism" {
                    canonical_binomial_prefix(&sm.organism)
                } else {
                    parse_org_from_header(&sm.title)
                };
                if sp.contains(" sp.") || sp.contains(" spp.") {
                    continue;
                }
                raw_rows.push((sec_ch, sp, sm.accession.clone(), clipped));
                added += 1;
            }
        }

        if raw_rows.len() < 8 {
            return Err(format!(
                "Standalone single-gene panel '{}' collected only {} verified non-chimeric records (< 8).",
                panel.locus_name,
                raw_rows.len()
            ));
        }

        // Sort deterministically by sector then species then accession
        raw_rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));

        // Native Super-BLAST homology check + revcomp rescue on raw records
        let centroid_seq = raw_rows
            .iter()
            .max_by_key(|r| r.3.len())
            .map(|r| r.3.clone())
            .unwrap_or_default();
        let blast_in: Vec<(String, String)> = raw_rows
            .iter()
            .enumerate()
            .map(|(idx, (sc, _, _, seq))| (format!("{}_S{:03}", sc, idx + 1), seq.clone()))
            .collect();
        let val_res = crate::super_blast::validate_sequences_for_msa(
            "CENTROID",
            &centroid_seq,
            &blast_in,
            58.0,
            40.0,
        );
        let mut kept_records: Vec<FastaRecord> = Vec::new();
        let mut sp_map_this: BTreeMap<String, String> = BTreeMap::new();
        let mut seen_seq_hash: BTreeSet<String> = BTreeSet::new();
        let mut collapsed_clones = 0usize;
        for (idx, ((sc, sp, acc, seq), vr)) in raw_rows.into_iter().zip(val_res.into_iter()).enumerate() {
            let final_seq = if vr.reverse_complement_rescued {
                crate::supermatrix_audit_util::reverse_complement_acgt(&seq)
            } else {
                seq
            };
            if !vr.incorporate_into_msa && kept_records.len() >= 10 {
                continue;
            }
            if !seen_seq_hash.insert(final_seq.clone()) {
                collapsed_clones += 1;
                continue;
            }
            let tip_id = format!("{}_S{:03}", sc, idx + 1);
            sp_map_this.insert(tip_id.clone(), sp.clone());
            tip_display_names.insert(tip_id.clone(), abbreviate_binomial_gc(&sp));
            kept_records.push(FastaRecord {
                id: tip_id,
                accession: acc.clone(),
                taxon: sp.clone(),
                common_name: String::new(),
                family: format!("Sector_{}", sc),
                gene: panel.display_label.clone(),
                description: format!("{}|{}|specimen_acc={}", sp, panel.display_label, acc),
                sequence: final_seq,
                cached_from_disk: true,
            });
        }
        if kept_records.len() < 8 {
            return Err(format!(
                "Standalone single-gene panel '{}' dropped to {} unique OTUs after BLAST* QC (< 8).",
                panel.locus_name,
                kept_records.len()
            ));
        }
        eprintln!(
            "  [BLAST* OTU] '{}': {} unique non-chimeric OTUs kept ({} exact duplicates collapsed)",
            panel.display_label,
            kept_records.len(),
            collapsed_clones
        );

        // Align full-length single-gene panel via native MAFFT-mimetic engine
        let mcfg = MafftNativeConfig {
            strategy: if panel.is_protein_coding {
                MafftNativeStrategy::FftNsI
            } else {
                MafftNativeStrategy::EInsI
            },
            ..Default::default()
        };
        let (_strat, aligned_vec, _tel) = align_sequences_mafft_native_with_config(&kept_records, &mcfg);
        let raw_width = aligned_vec.first().map(|a| a.aligned_seq.len()).unwrap_or(0);
        if raw_width < 200 {
            return Err(format!("Alignment for '{}' too short ({} cols).", panel.locus_name, raw_width));
        }
        // Trim only severe edge/gap columns (< 45% occupancy) so alignment stays homologous
        let n_k = aligned_vec.len();
        let keep_cols: Vec<usize> = (0..raw_width)
            .filter(|&c| {
                let valid = aligned_vec
                    .iter()
                    .filter(|r| matches!(r.aligned_seq.as_bytes().get(c).copied(), Some(b'A' | b'C' | b'G' | b'T')))
                    .count();
                (valid as f64 / n_k as f64) >= 0.45
            })
            .collect();
        let aln_len = keep_cols.len().max(1);
        let mut labels: Vec<String> = Vec::with_capacity(n_k);
        let mut seqs: Vec<String> = Vec::with_capacity(n_k);
        let safe_slug = panel
            .locus_name
            .to_ascii_lowercase()
            .replace(|c: char| !c.is_ascii_alphanumeric(), "_");
        let mut fa_out = String::with_capacity(n_k * (aln_len + 64));
        for (rec, aln) in kept_records.iter().zip(aligned_vec.iter()) {
            let bytes = aln.aligned_seq.as_bytes();
            let mut s = String::with_capacity(aln_len);
            for &c in &keep_cols {
                s.push(bytes.get(c).copied().unwrap_or(b'-') as char);
            }
            fa_out.push_str(&format!(">{}|{}|{}\n{}\n", rec.id, rec.taxon, rec.accession, s));
            labels.push(rec.id.clone());
            seqs.push(s);
        }
        let _ = fs::write(aln_dir.join(format!("single_gene_{}.fasta", safe_slug)), fa_out);

        // ModelTest + UFBoot2 ML via shared partitioned_modeltest helper (1 independent locus)
        let part_in = vec![PartitionLocusInput {
            locus_name: panel.locus_name.clone(),
            locus_class: if panel.is_nuclear {
                if panel.is_protein_coding { "Nuclear CDS (Single-Gene)" } else { "Nuclear rRNA (Single-Gene)" }
            } else if panel.is_protein_coding {
                "Mito PCG (Single-Gene)"
            } else {
                "Mito rRNA (Single-Gene)"
            }
            .to_string(),
            protein_coding: panel.is_protein_coding,
            is_nuclear: panel.is_nuclear,
            start_col_1based: 1,
            end_col_1based: aln_len,
        }];
        let pm_res = infer_partitioned_supermatrix_ml_with_bootstrap(
            &seqs,
            &labels,
            &part_in,
            b_reps,
            cfg.manuscript_prose.seed_base.wrapping_add(1200 + pi as u64 * 173),
        )?;
        let loc_sum = pm_res
            .per_locus_models
            .first()
            .cloned()
            .ok_or_else(|| format!("ModelTest returned empty summary for '{}'", panel.locus_name))?;
        table3d_models.push(loc_sum.clone());

        // Map sector calibrations onto this gene's unique single-specimen tip IDs
        let mut tips_by_sec: BTreeMap<char, Vec<String>> = BTreeMap::new();
        for lbl in &labels {
            let sc = lbl.chars().next().unwrap_or('A');
            tips_by_sec.entry(sc).or_default().push(lbl.clone());
        }
        let filtered_cals: Vec<EmpiricalCalibrationSpec> = cfg
            .calibrated_nodes
            .iter()
            .map(|cn| {
                let mut wanted_secs: BTreeSet<char> = BTreeSet::new();
                for tp in &cn.tip_prefixes {
                    if let Some(ch) = tp.trim().chars().next() {
                        wanted_secs.insert(ch.to_ascii_uppercase());
                    }
                }
                let mut matched_tips: Vec<String> = Vec::new();
                for sc in wanted_secs {
                    if let Some(ts) = tips_by_sec.get(&sc) {
                        matched_tips.extend(ts.iter().cloned());
                    }
                }
                EmpiricalCalibrationSpec {
                    node_id: cn.node_id.clone(),
                    clade_name: cn.clade_name.clone(),
                    sector_code: cn.sector_code.clone(),
                    tip_prefixes: matched_tips,
                    fossil_or_biogeo_anchor: cn.fossil_or_biogeo_anchor.clone(),
                    ci_min_ma: cn.ci_min_ma,
                    ci_max_ma: cn.ci_max_ma,
                    trophic_guild: cn.trophic_guild.clone(),
                    key_enzymes_or_loci: cn.key_enzymes_or_loci.clone(),
                    ecosystem_role: cn.ecosystem_role.clone(),
                }
            })
            .collect();

        let n_taxa = labels.len();
        let full_mask: u64 = if n_taxa >= 64 { u64::MAX } else { (1u64 << n_taxa) - 1 };
        let dummy_msc = CoalescentEngineRunResult {
            engine_name: "standalone-single-gene".to_string(),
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
            &pm_res.partitioned_metrics.newick_tree,
            &labels,
            full_mask,
            &pm_res.partitioned_bootstrap.split_support_pct_by_mask,
            &dummy_msc,
            &filtered_cals,
            aln_len,
            cfg.manuscript_prose.seed_base.wrapping_add(1500 + pi as u64 * 97),
        )?;

        let (r2t_mean, r2t_cv, cet_out, odont_myst, ziph_delph) =
            compute_r2t_stats(&pm_res.partitioned_metrics.newick_tree);
        let (sector_r2t_means, max_sector_rate_ratio) =
            compute_sector_r2t_means_and_spread(&pm_res.partitioned_metrics.newick_tree);
        let clade_contrast_ratios =
            compute_custom_clade_contrasts(&sector_r2t_means, &cfg.clade_rate_contrasts);

        let aligned_pairs: Vec<(String, String)> = labels.iter().cloned().zip(seqs.iter().cloned()).collect();
        let splice_isoform_alerts = if panel.is_protein_coding {
            crate::splice_isoform_util::detect_terminal_splice_isoforms(
                &aligned_pairs,
                &crate::splice_isoform_util::SpliceIsoformQcConfig::default(),
            )
            .summary_strings()
        } else {
            Vec::new()
        };

        let (rf, max_rf, nrf, shared) = compute_species_collapsed_rf(
            &pm_res.partitioned_metrics.newick_tree,
            &labels,
            &sp_map_this,
            &ref_nwk,
            &ref_tips,
            &ref_tip_species,
        );
        let gene_splits = extract_canonical_splits_from_newick(&pm_res.partitioned_metrics.newick_tree, &labels);
        let (mono_pass, mono_tot, broken_clades) = check_sector_monophyly(&gene_splits, &labels);

        let mut node_summaries = Vec::new();
        let mut sq_err = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut n_cmp = 0usize;
        for cn in &lsd.calibrated_nodes {
            let sup_age = species_node_ages.get(&cn.node_id).copied().unwrap_or(cn.age_ma);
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
        let age_rmsd = if n_cmp > 0 { (sq_err / n_cmp as f64).sqrt() } else { 0.0 };

        // Map one representative per canonical species slot and PRUNE unmapped leaves so the
        // union across all 6 standalone gene trees stays strictly within the 64-slot MSC bitset.
        let mut sp_to_rep_map: BTreeMap<String, String> = BTreeMap::new();
        let mut used_canon: BTreeSet<String> = BTreeSet::new();
        for (lbl, sp) in &sp_map_this {
            if let Some(canon) = species_to_canon_slot.get(&sp.to_ascii_lowercase()) {
                if used_canon.insert(canon.clone()) {
                    sp_to_rep_map.insert(normalize_tip_key(lbl), canon.clone());
                }
            }
        }
        if let Some(pruned_nwk) = prune_and_relabel_newick_for_msc(
            &pm_res.partitioned_metrics.newick_tree,
            &sp_to_rep_map,
        ) {
            msc_species_gene_trees.push(pruned_nwk);
        } else {
            eprintln!(
                "  [standalone-gene][WARN] '{}' had <4 species overlapping canonical reference slots for Quartet MSC.",
                panel.display_label
            );
        }

        eprintln!(
            "  -> {} | N={} L={}bp {} | rate={:.4e} /Myr | sp-nRF={:.3} ({}/{}) | mono={}/{} | UFBoot={:.1}% | RMSD={:.2} Ma",
            panel.display_label,
            n_taxa,
            aln_len,
            loc_sum.winning_model_code,
            lsd.clock_rate_subs_per_myr,
            nrf,
            rf,
            max_rf,
            mono_pass,
            mono_tot,
            pm_res.partitioned_bootstrap.mean_split_support_pct,
            age_rmsd
        );

        genes.push(PerGeneClockRecord {
            locus_name: panel.locus_name.clone(),
            display_label: panel.display_label.clone(),
            functional_class: panel.functional_class.clone(),
            length_bp: aln_len,
            n_taxa,
            winning_model: loc_sum.winning_model_code,
            partition_rate_r: 1.0,
            rcfv: loc_sum.rcfv_locus,
            mean_ufboot_pct: (pm_res.partitioned_bootstrap.mean_split_support_pct * 10.0).round() / 10.0,
            total_tree_length: (pm_res.partitioned_metrics.total_tree_length * 10000.0).round() / 10000.0,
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
            ml_newick: pm_res.partitioned_metrics.newick_tree,
            timetree_newick: lsd.timetree_newick,
            tip_labels: labels,
        });
        gene_species_maps.push(sp_map_this);
    }

    let min_rate = genes
        .iter()
        .map(|g| g.clock_rate_subs_per_myr)
        .filter(|r| *r > 0.0)
        .fold(f64::INFINITY, f64::min);
    let max_rate = genes.iter().map(|g| g.clock_rate_subs_per_myr).fold(0.0f64, f64::max);
    let denom = if min_rate.is_finite() && min_rate > 0.0 { min_rate } else { 1.0 };
    for g in &mut genes {
        g.rate_fold_vs_slowest = ((g.clock_rate_subs_per_myr / denom) * 100.0).round() / 100.0;
    }

    let ng = genes.len();
    let mut pairwise = vec![vec![0.0f64; ng]; ng];
    for i in 0..ng {
        for j in (i + 1)..ng {
            let (_rf, _mrf, nrf, _sh) = compute_species_collapsed_rf(
                &genes[i].ml_newick,
                &genes[i].tip_labels,
                &gene_species_maps[i],
                &genes[j].ml_newick,
                &genes[j].tip_labels,
                &gene_species_maps[j],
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
    let sector_labels: Vec<(String, String)> = cfg
        .figure_theme
        .fig2_sec_ranges
        .iter()
        .map(|r| (r.0.clone(), r.3.clone()))
        .collect();

    // Write standalone-mode marker & update Table 3D JSON with all 6 independent single-gene BIC results.
    // Preserve primary COX1 `partitioned_ln_l`/`partitioned_bic` so Table 3A & 3C stay apples-to-apples.
    let _ = fs::write(run_dir.join("trees/standalone_gene_mode.flag"), "standalone_single_gene_non_chimeric=true\n");
    let pm_path = run_dir.join("trees/partitioned_modeltest_summary.json");
    if let Ok(pm_raw) = fs::read_to_string(&pm_path) {
        if let Ok(mut pm_obj) = serde_json::from_str::<PartitionedSupermatrixMlResult>(&pm_raw) {
            let tot_cols: usize = table3d_models.iter().map(|m| m.length_bp).sum();
            pm_obj.per_locus_models = table3d_models;
            pm_obj.n_partitions = pm_obj.per_locus_models.len();
            pm_obj.total_sites = tot_cols;
            pm_obj.unpartitioned_best_model = "Standalone Single-Gene Suite".to_string();
            let _ = fs::write(&pm_path, serde_json::to_string_pretty(&pm_obj).unwrap_or_default());
        }
    }

    // Re-solve Quartet MSC across the 6 independent species-mapped single-gene ML trees (zero concatenation!)
    if msc_species_gene_trees.len() >= 3 {
        match crate::coalescent::run_native_quartet_coalescent(
            &format!("{}_standalone6", cfg.study_slug),
            &msc_species_gene_trees,
        ) {
            Ok((msc_res, _, _)) => {
                let rep_path = run_dir.join("multi-compartment-report.json");
                if let Ok(rep_raw) = fs::read_to_string(&rep_path) {
                    if let Ok(mut rep_obj) = serde_json::from_str::<MultiCompartmentStudyReport>(&rep_raw) {
                        eprintln!(
                            "[standalone-gene] Species-level Quartet MSC across {} independent single-gene trees: {} taxa, Q={:.4}, mean LPP={:.4}",
                            msc_res.gene_tree_count,
                            msc_res.taxa_count,
                            msc_res.normalized_quartet_score,
                            msc_res.mean_local_posterior_pp1
                        );
                        rep_obj.msc_regime1_ry3 = msc_res;
                        let _ = fs::write(&rep_path, serde_json::to_string_pretty(&rep_obj).unwrap_or_default());
                    }
                }
            }
            Err(e) => {
                eprintln!(
                    "[standalone-gene][WARN] Species-level Quartet MSC failed across {} trees: {}",
                    msc_species_gene_trees.len(),
                    e
                );
            }
        }
    }

    let report_out = PerGeneClockIncongruenceReport {
        study_slug: cfg.study_slug.clone(),
        fig_prefix: cfg.fig_prefix.clone(),
        species_tree_n_taxa: ref_tips.len(),
        species_tree_n_loci: ng,
        bootstrap_replicates: b_reps,
        min_gene_clock_bp: min_clock_bp,
        standalone_single_gene_mode: true,
        composite_otus_count: 0,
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
    fs::write(&json_path, serde_json::to_string_pretty(&report_out).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let svg = render_per_gene_clocks_svg(&report_out, cfg.figure_theme.fig1_max_ma.max(55.0));
    let svg_name = format!("{}-fig8-per-gene-clocks.svg", cfg.fig_prefix);
    let fig_dir = run_dir.join("figures");
    fs::create_dir_all(&fig_dir).map_err(|e| e.to_string())?;
    fs::write(fig_dir.join(&svg_name), &svg).map_err(|e| e.to_string())?;
    if let Some(ld) = labs_fig_dir {
        let _ = fs::create_dir_all(ld);
        let _ = fs::write(ld.join(&svg_name), &svg);
    }
    Ok(report_out)
}

/// Renders the 2x3 publication-light `Figure 8` SVG: Panels A-E individual gene relaxed-clock
/// chronograms (`max_ma -> 0 Ma` with two-sided 95% HPD bars) + Panel F synthesis dashboard.
pub fn render_per_gene_clocks_svg(report: &PerGeneClockIncongruenceReport, max_ma: f64) -> String {
    let is_six = report.genes.len() >= 6;
    let w = 1600.0f64;
    let h = if is_six { 1680.0f64 } else { 1180.0f64 };
    let mut svg = String::with_capacity(80 * 1024);
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {:.0} {:.0}\" width=\"100%\" height=\"100%\" style=\"background:#ffffff;font-family:'Inter','Segoe UI',system-ui,sans-serif;\">\n",
        w, h
    ));

    let pad_x = 20.0;
    let pad_y = 20.0;
    let gap_x = 18.0;
    let gap_y = 20.0;
    let cell_w = (w - 2.0 * pad_x - 2.0 * gap_x) / 3.0;
    let cell_h = if is_six {
        535.0
    } else {
        (h - 2.0 * pad_y - gap_y - 46.0) / 2.0
    };
    let safe_max_ma = if max_ma.is_finite() && max_ma > 10.0 {
        max_ma
    } else {
        95.0
    };

    // Panels A-E (5-gene mode) or Panels A-F (6-gene mode: 3 Mito + 3 Nuclear)
    let tree_panel_cap = if is_six { 6 } else { 5 };
    for (idx, g) in report.genes.iter().take(tree_panel_cap).enumerate() {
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

    // Synthesis Dashboard Panel: Panel F (5-gene right cell) or full-width Panel G (6-gene bottom row)
    let (fx, fy, fw, fh, dash_ltr) = if is_six {
        let top_y = pad_y + 2.0 * (cell_h + gap_y);
        (pad_x, top_y, w - 2.0 * pad_x, h - top_y - 54.0, 'G')
    } else {
        (pad_x + 2.0 * (cell_w + gap_x), pad_y + (cell_h + gap_y), cell_w, cell_h, 'F')
    };
    let cmp_lbl = if report.standalone_single_gene_mode {
        format!("Primary {} Tree", report.genes.first().map(|g| g.display_label.as_str()).unwrap_or("Ref"))
    } else {
        format!("{}-Locus Tree", report.species_tree_n_loci)
    };
    svg.push_str(&format!(
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"8\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1.2\"/>\n",
        fx, fy, fw, fh
    ));
    svg.push_str(&format!(
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"42\" rx=\"8\" fill=\"#1e3a8a\"/>\n",
        fx, fy, fw
    ));
    svg.push_str(&format!(
        "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"10\" fill=\"#1e3a8a\"/>\n",
        fx, fy + 32.0, fw
    ));
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"12.5\" font-weight=\"800\" fill=\"#ffffff\">Panel {} | Rate Heterogeneity, Topological nRF &amp; Node-Age Residuals</text>\n",
        fx + 12.0,
        fy + 18.0,
        dash_ltr
    ));
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"9.5\" font-weight=\"600\" fill=\"#dbeafe\">Max Rate Spread: {:.1}×  •  Mean nRF vs. {}: {:.3}{}</text>\n",
        fx + 12.0,
        fy + 34.0,
        report.max_rate_fold_spread,
        xml_escape(&cmp_lbl),
        report.mean_nrf_vs_species_tree,
        if report.standalone_single_gene_mode { "  •  Standalone Single-Gene Suite" } else { "" }
    ));

    // Top / Left sub-chart: Clock Rate (bars, blue) & nRF (bars, amber/crimson)
    let bx = fx + 88.0;
    let bar_max_w = if is_six { fw * 0.45 - 175.0 } else { fw - 165.0 };
    let max_rate = report
        .genes
        .iter()
        .map(|g| g.clock_rate_subs_per_myr)
        .fold(1e-6f64, f64::max);
    let mut cy = fy + 74.0;
    let bar_step = if is_six { 52.0 } else { 31.0 };
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"9.8\" font-weight=\"800\" fill=\"#0f172a\">Clock Rate (×10⁻³ subs/site/Myr) &amp; Topological nRF</text>\n",
        fx + 14.0, cy - 10.0
    ));
    for g in report.genes.iter().take(tree_panel_cap) {
        let rw = ((g.clock_rate_subs_per_myr / max_rate) * bar_max_w).max(2.0);
        let nw = (g.normalized_rf.clamp(0.0, 1.0) * bar_max_w).max(2.0);
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"9.4\" font-weight=\"800\" fill=\"#0f172a\">{}</text>\n",
            bx - 8.0, cy + 12.0, xml_escape(&g.display_label)
        ));
        svg.push_str(&format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"11\" rx=\"2\" fill=\"#0284c7\"/>\n",
            bx, cy + 1.0, rw
        ));
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"8.4\" font-weight=\"700\" fill=\"#0369a1\">{:.2} ({:.1}×) | N={}, L={} bp</text>\n",
            bx + rw + 6.0, cy + 10.0, g.clock_rate_subs_per_myr * 1000.0, g.rate_fold_vs_slowest, g.n_taxa, g.length_bp
        ));
        let nrf_col = if g.normalized_rf >= 0.35 {
            "#dc2626"
        } else if g.normalized_rf >= 0.20 {
            "#d97706"
        } else {
            "#16a34a"
        };
        svg.push_str(&format!(
            "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"10\" rx=\"2\" fill=\"{}\"/>\n",
            bx, cy + 15.0, nw, nrf_col
        ));
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"8.2\" font-weight=\"700\" fill=\"{}\">nRF={:.2} | Mono {}/{} | UFBoot {:.1}%</text>\n",
            bx + nw + 6.0, cy + 23.0, nrf_col, g.normalized_rf, g.monophyly_passed_count, g.monophyly_total_count, g.mean_ufboot_pct
        ));
        cy += bar_step;
    }

    // Bottom / Right sub-chart: Node-Age Residual Heatmap (ΔMa = t_gene - t_ref)
    let (hm_title_x, hy, hm_x, hm_w, cell_mh) = if is_six {
        let rx = fx + fw * 0.50;
        (rx, fy + 74.0, rx + 72.0, fw * 0.48 - 76.0, 42.0)
    } else {
        (fx + 12.0, cy + 24.0, fx + 72.0, fw - 86.0, 26.0)
    };
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"9.8\" font-weight=\"800\" fill=\"#0f172a\">Node-Age Residual ΔMa (Gene − {})</text>\n",
        hm_title_x, hy - 10.0, xml_escape(&cmp_lbl)
    ));
    let n_genes = report.genes.len().max(1).min(tree_panel_cap);
    let cell_mw = hm_w / n_genes as f64;

    // Column headers
    for (gi, g) in report.genes.iter().take(tree_panel_cap).enumerate() {
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"8.8\" font-weight=\"800\" fill=\"#0f172a\">{}</text>\n",
            hm_x + (gi as f64 + 0.5) * cell_mw,
            hy + 10.0,
            xml_escape(&g.display_label)
        ));
    }

    let node_ids = [
        "Node I", "Node II", "Node III", "Node IV", "Node V", "Node VI", "Node VII", "Node VIII",
    ];
    for (ni, nid) in node_ids.iter().enumerate() {
        let ry = hy + 16.0 + ni as f64 * cell_mh;
        svg.push_str(&format!(
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-size=\"8.6\" font-weight=\"700\" fill=\"#334155\">{}</text>\n",
            hm_x - 6.0, ry + cell_mh * 0.62, nid
        ));
        for (gi, g) in report.genes.iter().take(tree_panel_cap).enumerate() {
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
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"8.6\" font-weight=\"700\" fill=\"{}\">{:+.1}</text>\n",
                cx + cell_mw * 0.5,
                ry + cell_mh * 0.62,
                fg,
                res
            ));
        }
    }
    let foot_note = if report.standalone_single_gene_mode {
        format!(
            "Red = older than {} (+Ma)  •  Blue = younger (−Ma)  •  Standalone single-locus clock mode (≥{} bp)",
            xml_escape(&cmp_lbl),
            report.min_gene_clock_bp
        )
    } else {
        format!(
            "Red = older than {} (+Ma)  •  Blue = younger (−Ma)  •  Loci &lt;{} bp omitted",
            xml_escape(&cmp_lbl),
            report.min_gene_clock_bp
        )
    };
    svg.push_str(&format!(
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"8.2\" font-weight=\"600\" fill=\"#475569\">{}</text>\n",
        fx + 14.0,
        fy + fh - 10.0,
        foot_note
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
    let is_six = report.genes.len() >= 6;
    let panel_span = if is_six { "Panels A-F" } else { "Panels A-E" };
    let dash_ltr = if is_six { "Panel G" } else { "Panel F" };
    let mode_note = if report.standalone_single_gene_mode {
        format!(
            "standalone single-locus mode (&ge; {} bp)",
            report.min_gene_clock_bp
        )
    } else {
        format!("&ge; {} bp", report.min_gene_clock_bp)
    };
    let footer_note = if report.standalone_single_gene_mode {
        format!(
            "Per-Gene ML (B={} RELL) + Native TimeTreeLSD2 Relaxed Clock &bull; Standalone single-locus clock mode (&ge;{} bp)",
            report.bootstrap_replicates, report.min_gene_clock_bp
        )
    } else {
        format!(
            "Per-Gene ML (B={} RELL) + Native TimeTreeLSD2 Relaxed Clock &bull; Loci &lt;{} bp omitted",
            report.bootstrap_replicates, report.min_gene_clock_bp
        )
    };
    let fig_html = format!(
        "<figure id=\"fig-8\" class=\"labs-figure-card labs-figure-card--print-full\"><div class=\"labs-copy-box-header\"><span class=\"labs-copy-title\">Figure 8. Individual Gene Relaxed-Clock Chronograms ({}) &amp; Rate/Topology Incongruence Dashboard ({})</span></div><div class=\"labs-inline-svg-figure\">{}</div><figcaption>Individual ML trees dated under identical autocorrelated relaxed-clock fossil priors (Nodes I-VIII; two-sided 95% HPD bands) across {} focal genes ({}), revealing {:.1}&times; clock-rate variation and mean normalized Robinson-Foulds distance nRF = {:.3}.</figcaption></figure>",
        panel_span, dash_ltr, svg_content, report.genes.len(), mode_note, report.max_rate_fold_spread, report.mean_nrf_vs_species_tree
    );

    let contrast_header = if let Some(first) = report.genes.first() {
        if !first.clade_contrast_ratios.is_empty() {
            first
                .clade_contrast_ratios
                .iter()
                .map(|(lbl, _)| xml_escape(lbl))
                .collect::<Vec<_>>()
                .join(" &bull; ")
        } else {
            "Od/My &bull; Zi/De".to_string()
        }
    } else {
        "Od/My &bull; Zi/De".to_string()
    };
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
        let contrast_cell = if !g.clade_contrast_ratios.is_empty() {
            g.clade_contrast_ratios
                .iter()
                .map(|(_, val)| format!("{:.2}&times;", val))
                .collect::<Vec<_>>()
                .join(" / ")
        } else {
            format!("{:.2}&times; / {:.2}&times;", g.odont_to_myst_rate_ratio, g.ziph_to_delph_rate_ratio)
        };
        rows.push_str(&format!(
            "<tr><td><strong>{}</strong>{}</td><td>{}</td><td>{} bp</td><td>{}</td><td>{}</td><td>{:.3}</td><td>{:.2}&times;10<sup>&minus;3</sup> ({:.1}&times;)</td><td>{:.2}</td><td>{}</td><td>{}/{} ({})</td><td>{:.3} ({}/{})</td><td>{:.2} / {:+.2}</td></tr>",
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
            contrast_cell,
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
    let table_title = if report.standalone_single_gene_mode {
        "Table 3E. Standalone Single-Gene Clock-Rate, Root-to-Tip Heterogeneity &amp; Species-Level Topological Incongruence".to_string()
    } else {
        format!(
            "Table 3E. Individual Gene Clock-Rate, Root-to-Tip Heterogeneity &amp; Topological Incongruence vs. {}-Locus Species Tree",
            report.species_tree_n_loci
        )
    };
    let table_html = format!(
        "<div class=\"labs-copy-box\" data-copy-mode=\"table\"><div class=\"labs-copy-box-header\"><span class=\"labs-copy-title\">{}</span></div><div class=\"labs-table-scroll\"><table class=\"labs-data-table labs-compact-table\"><thead><tr><th>Gene</th><th>Functional Class</th><th>Len</th><th>N</th><th>Model</th><th>Part. r</th><th>Clock Rate (/Myr)</th><th>r2t CV</th><th>{}</th><th>Monophyly (Broken)</th><th>nRF (RF/Max)</th><th>RMSD / Max |&Delta;Ma|</th></tr></thead><tbody>{}</tbody></table></div><div class=\"labs-box-tool-footer\">{}</div></div>",
        table_title, contrast_header, rows, footer_note
    );
    (fig_html, table_html)
}

/// Renders LaTeX `Figure 8` and `Table 3E` blocks for `main.tex`.
pub fn render_per_gene_clocks_latex_block(
    report: &PerGeneClockIncongruenceReport,
    pdf_filename: &str,
) -> (String, String) {
    let is_six = report.genes.len() >= 6;
    let fig_tex = format!(
        "\\begin{{figure}}[htbp]\\centering\\includegraphics[width=0.95\\textwidth]{{figures/{}}}\\caption{{Individual gene relaxed-clock chronograms ({}) and rate/topology incongruence dashboard ({}) across {} focal loci (max rate spread {:.1}$\\times$, mean nRF = {:.3}{}).}}\\end{{figure}}",
        pdf_filename,
        if is_six { "Panels A--F" } else { "Panels A--E" },
        if is_six { "Panel G" } else { "Panel F" },
        report.genes.len(),
        report.max_rate_fold_spread,
        report.mean_nrf_vs_species_tree,
        if report.standalone_single_gene_mode { "" } else { "" }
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
            min_gene_clock_bp: 1000,
            standalone_single_gene_mode: false,
            composite_otus_count: 0,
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

    #[test]
    fn test_six_gene_per_gene_clocks_svg_and_species_collapsed_rf() {
        let base_g = |lbl: &str, nwk: &str| PerGeneClockRecord {
            locus_name: lbl.to_string(),
            display_label: lbl.to_string(),
            functional_class: "Test".to_string(),
            length_bp: 640,
            n_taxa: 4,
            winning_model: "GTR+F+G4".to_string(),
            partition_rate_r: 1.0,
            rcfv: 0.01,
            mean_ufboot_pct: 88.0,
            total_tree_length: 0.4,
            rf_distance: 0,
            max_rf: 2,
            normalized_rf: 0.0,
            shared_splits: 1,
            monophyly_passed_count: 2,
            monophyly_total_count: 2,
            broken_clades: Vec::new(),
            clock_rate_subs_per_myr: 0.002,
            rate_fold_vs_slowest: 1.0,
            lsd2_objective_q: 0.1,
            r2t_mean_subst: 0.1,
            r2t_cv: 0.1,
            cet_to_out_rate_ratio: 1.0,
            odont_to_myst_rate_ratio: 1.0,
            ziph_to_delph_rate_ratio: 1.0,
            sector_r2t_means: BTreeMap::new(),
            max_sector_rate_ratio: 1.0,
            clade_contrast_ratios: Vec::new(),
            splice_isoform_alerts: Vec::new(),
            node_summaries: Vec::new(),
            age_rmsd_ma: 0.5,
            max_abs_age_residual_ma: 1.0,
            ml_newick: nwk.to_string(),
            timetree_newick: "((A_S001:50.0,B_S002:50.0)[&age_ma=50.0,ci95={45.0,55.0}]:0.0,(C_S003:20.0,D_S004:20.0)[&age_ma=20.0,ci95={15.0,25.0}]:30.0)[&age_ma=50.0,ci95={45.0,55.0}];".to_string(),
            tip_labels: vec!["A_S001".into(), "B_S002".into(), "C_S003".into(), "D_S004".into()],
        };
        let n1 = "((A_S001:0.1,B_S002:0.1):0.1,(C_S003:0.1,D_S004:0.1):0.1);";
        let rep = PerGeneClockIncongruenceReport {
            study_slug: "six-gene-test".to_string(),
            fig_prefix: "six-test".to_string(),
            species_tree_n_taxa: 4,
            species_tree_n_loci: 6,
            bootstrap_replicates: 100,
            min_gene_clock_bp: 350,
            standalone_single_gene_mode: true,
            composite_otus_count: 0,
            genes: ["COX1", "ND2", "16S", "RHO", "MYH6", "18S"].iter().map(|l| base_g(l, n1)).collect(),
            pairwise_nrf_matrix: vec![vec![0.0; 6]; 6],
            max_rate_fold_spread: 1.0,
            mean_nrf_vs_species_tree: 0.0,
            sector_labels: vec![("[A]".into(), "Outgroups".into())],
            tip_display_names: BTreeMap::new(),
        };
        let svg = render_per_gene_clocks_svg(&rep, 60.0);
        assert!(svg.contains("viewBox=\"0 0 1600 1680\""), "6-gene SVG must use 3-row 1600x1680 canvas");
        assert!(svg.contains("Panel F | 18S"));
        assert!(svg.contains("Panel G | Rate Heterogeneity"));
        assert!(svg.contains("Standalone Single-Gene Suite"));
        assert!(svg.contains("≥350 bp"));

        // Species-collapsed RF must match across distinct specimen tip IDs!
        let ta = vec!["A_S001".into(), "B_S002".into(), "C_S003".into(), "D_S004".into()];
        let tb = vec!["X_T010".into(), "Y_T020".into(), "Z_T030".into(), "W_T040".into()];
        let nb_same = "((X_T010:0.1,Y_T020:0.1):0.1,(Z_T030:0.1,W_T040:0.1):0.1);";
        let nb_swap = "((X_T010:0.1,Z_T030:0.1):0.1,(Y_T020:0.1,W_T040:0.1):0.1);";
        let sa: BTreeMap<String, String> = [
            ("A_S001", "Sp alpha"), ("B_S002", "Sp beta"), ("C_S003", "Sp gamma"), ("D_S004", "Sp delta"),
        ].into_iter().map(|(k, v)| (k.into(), v.into())).collect();
        let sb: BTreeMap<String, String> = [
            ("X_T010", "Sp alpha"), ("Y_T020", "Sp beta"), ("Z_T030", "Sp gamma"), ("W_T040", "Sp delta"),
        ].into_iter().map(|(k, v)| (k.into(), v.into())).collect();
        let (rf0, max0, nrf0, _) = compute_species_collapsed_rf(n1, &ta, &sa, nb_same, &tb, &sb);
        assert_eq!((rf0, max0), (0, 2));
        assert!(nrf0.abs() < 1e-9);
        let (rf1, _, nrf1, _) = compute_species_collapsed_rf(n1, &ta, &sa, nb_swap, &tb, &sb);
        assert!(rf1 == 2 && (nrf1 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_prune_and_relabel_newick_for_64_slot_quartet_msc() {
        // Tree has 2 unmapped extras (EXTRA1, EXTRA2) that must be pruned with unary branch sum
        let raw = "(((A_S1:0.10,EXTRA1:0.90)99:0.05,B_S2:0.20)95:0.08,((C_S3:0.15,EXTRA2:0.80)90:0.04,D_S4:0.25)88:0.06);";
        let map: BTreeMap<String, String> = [
            ("A_S1", "A_T001"),
            ("B_S2", "B_T002"),
            ("C_S3", "C_T003"),
            ("D_S4", "D_T004"),
        ]
        .into_iter()
        .map(|(k, v)| (normalize_tip_key(k), v.to_string()))
        .collect();
        let pruned = prune_and_relabel_newick_for_msc(raw, &map).expect("pruned >= 4 taxa");
        assert!(!pruned.contains("EXTRA1") && !pruned.contains("EXTRA2"));
        assert!(pruned.contains("A_T001:0.150000"), "unary collapse should sum 0.10 + 0.05: {}", pruned);
        assert!(pruned.contains("C_T003:0.190000"), "unary collapse should sum 0.15 + 0.04: {}", pruned);

        // 6 independent trees carrying distinct unmapped extras (raw union > 64) must prune to <= 64
        // and pass run_native_quartet_coalescent cleanly.
        let mut gtrees = Vec::new();
        for g in 0..6 {
            let extra = format!("X_EXTRA_{}", g);
            let t = format!(
                "(((A_S1:0.10,{}:0.50):0.05,B_S2:0.20):0.08,(C_S3:0.15,D_S4:0.25):0.06);",
                extra
            );
            gtrees.push(prune_and_relabel_newick_for_msc(&t, &map).expect("pruned ok"));
        }
        let (msc, _, _) = crate::coalescent::run_native_quartet_coalescent("test_pruned_6", &gtrees)
            .expect("MSC should succeed across 6 pruned trees");
        assert_eq!(msc.gene_tree_count, 6);
        assert_eq!(msc.taxa_count, 4);
    }
}
