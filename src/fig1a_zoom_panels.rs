//! `fig1a_zoom_panels` — 6-Panel Zoomed Chronogram Highlights (`Figure 1A`) rendered
//! directly from the exact solved `EmpiricalBifNode` chronogram (`solved_timetree_newick`)
//! used for the full chronogram (`Figure 1B`).
//!
//! Each panel extracts the exact MRCA subtree for a key clade or transition, scales its local
//! horizontal time axis independently (`0 Ma` on right to `panel_max_ma` on left), renders a
//! spacious full-width grouping header banner with readable italic species labels and functional
//! signature, draws two-sided 95% HPD bars on every internal node, and highlights calibrated
//! `Nodes I–VIII` with non-overlapping callout pills clamped cleanly inside each panel.

use super::{
    compute_centered_hpd_bar_bounds, count_tree_leaves, finite_or, match_calibrated_node_vertex,
    sector_hex, sector_letters_mask, sector_rank, truncate_word_clean, xml_esc, EmpiricalBifNode,
    FigureStudyTheme,
};
use crate::supervisor::{GeneratedFigureArtifact, SupervisorRunManifest};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

/// Declarative JSON specification for one zoomed subtree panel inside `Figure 1A`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonFig1aZoomPanelSpec {
    pub panel_label: String,
    pub title: String,
    pub subtitle: String,
    pub functional_signature: String,
    pub sector_code: String,
    pub tip_prefixes: Vec<String>,
    #[serde(default)]
    pub highlight_nodes: Vec<String>,
    #[serde(default)]
    pub root_stem_node: Option<String>,
}

fn norm_tip_key(s: &str) -> String {
    s.trim().replace(':', "_").to_ascii_uppercase()
}

fn tip_matches_prefix(tip_label: &str, prefix: &str) -> bool {
    let tl = norm_tip_key(tip_label);
    let pf = norm_tip_key(prefix);
    if pf.is_empty() {
        return false;
    }
    if pf.len() == 1 {
        tl.starts_with(&format!("{}_", pf))
    } else if pf.ends_with('_') {
        tl.starts_with(&pf)
    } else {
        tl == pf || tl.starts_with(&format!("{}_", pf)) || tl.starts_with(&pf)
    }
}

fn collect_all_tips(n: &EmpiricalBifNode, out: &mut Vec<String>) {
    if n.children.is_empty() {
        out.push(n.label.clone());
    } else {
        for ch in &n.children {
            collect_all_tips(ch, out);
        }
    }
}

fn collect_matching_tips(n: &EmpiricalBifNode, prefixes: &[String], out: &mut HashSet<String>) {
    if n.children.is_empty() {
        if prefixes.iter().any(|p| tip_matches_prefix(&n.label, p)) {
            out.insert(n.label.clone());
        }
    } else {
        for ch in &n.children {
            collect_matching_tips(ch, prefixes, out);
        }
    }
}

/// Returns `(mrca_node, match_count_inside)` for the smallest subtree containing all `targets`.
fn find_mrca_subtree<'a>(
    n: &'a EmpiricalBifNode,
    targets: &HashSet<String>,
) -> (Option<&'a EmpiricalBifNode>, usize) {
    if targets.is_empty() {
        return (None, 0);
    }
    if n.children.is_empty() {
        let hit = usize::from(targets.contains(&n.label));
        return (if hit == targets.len() { Some(n) } else { None }, hit);
    }
    let mut sum = 0usize;
    for ch in &n.children {
        let (found, c_hits) = find_mrca_subtree(ch, targets);
        if found.is_some() {
            return (found, c_hits);
        }
        sum += c_hits;
    }
    if sum == targets.len() {
        (Some(n), sum)
    } else {
        (None, sum)
    }
}

fn assign_local_y_slots(n: &EmpiricalBifNode, next_slot: &mut usize, map: &mut HashMap<usize, f64>) {
    let ptr = n as *const EmpiricalBifNode as usize;
    if n.children.is_empty() {
        map.insert(ptr, *next_slot as f64);
        *next_slot += 1;
        return;
    }
    for ch in &n.children {
        assign_local_y_slots(ch, next_slot, map);
    }
    if let (Some(first), Some(last)) = (n.children.first(), n.children.last()) {
        let yf = map.get(&(first as *const EmpiricalBifNode as usize)).copied().unwrap_or(0.0);
        let yl = map.get(&(last as *const EmpiricalBifNode as usize)).copied().unwrap_or(yf);
        map.insert(ptr, 0.5 * (yf + yl));
    }
}

fn collect_subtree_internal_ptrs(n: &EmpiricalBifNode, out: &mut HashSet<usize>) {
    if !n.children.is_empty() {
        out.insert(n as *const EmpiricalBifNode as usize);
        for ch in &n.children {
            collect_subtree_internal_ptrs(ch, out);
        }
    }
}

fn collect_global_internal_vertices_with_ptrs(
    n: &EmpiricalBifNode,
    out: &mut Vec<(f64, f64, u8, usize, usize)>,
) -> (u8, usize) {
    if n.children.is_empty() {
        let rk = sector_rank(&n.label).min(6);
        return (1u8 << rk, 1);
    }
    let mut mask = 0u8;
    let mut sz = 0usize;
    for ch in &n.children {
        let (cm, cs) = collect_global_internal_vertices_with_ptrs(ch, out);
        mask |= cm;
        sz += cs;
    }
    out.push((n.age_ma, n.y_slot, mask, sz, n as *const EmpiricalBifNode as usize));
    (mask, sz)
}

fn max_hpd_hi_in_subtree(n: &EmpiricalBifNode, cal_hi_by_ptr: &HashMap<usize, f64>) -> f64 {
    let mut mx = finite_or(n.age_ma, 0.0).max(0.0);
    if let Some((_, hi)) = n.ci_95 {
        mx = mx.max(finite_or(hi, mx));
    }
    if let Some(&chi) = cal_hi_by_ptr.get(&(n as *const EmpiricalBifNode as usize)) {
        mx = mx.max(chi);
    }
    for ch in &n.children {
        mx = mx.max(max_hpd_hi_in_subtree(ch, cal_hi_by_ptr));
    }
    mx
}

fn collect_local_sector_runs(n: &EmpiricalBifNode) -> Vec<(String, usize, usize)> {
    let mut seq: Vec<String> = Vec::new();
    fn walk(node: &EmpiricalBifNode, seq: &mut Vec<String>) {
        if node.children.is_empty() {
            seq.push(node.sector.clone());
        } else {
            for ch in &node.children {
                walk(ch, seq);
            }
        }
    }
    walk(n, &mut seq);
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < seq.len() {
        let sec = seq[i].clone();
        let mut j = i;
        while j + 1 < seq.len() && seq[j + 1] == sec {
            j += 1;
        }
        runs.push((sec, i, j));
        i = j + 1;
    }
    runs
}

fn choose_nice_ma_ticks(max_ma: f64) -> Vec<f64> {
    let m = finite_or(max_ma, 10.0).max(2.0);
    let step = if m <= 12.0 {
        3.0
    } else if m <= 25.0 {
        5.0
    } else if m <= 55.0 {
        10.0
    } else if m <= 110.0 {
        20.0
    } else if m <= 180.0 {
        40.0
    } else if m <= 260.0 {
        50.0
    } else {
        75.0
    };
    let mut ticks = vec![0.0];
    let mut v = step;
    while v <= m * 0.99 {
        ticks.push(v);
        v += step;
    }
    ticks
}

/// Derives up to 6 distinct, high-value zoomed subtree panels automatically whenever a study
/// omits `figure_theme.fig1a_zoom_panels` in JSON.
pub(crate) fn auto_select_six_zoom_panels(
    chrono_root: &EmpiricalBifNode,
    manifest: &SupervisorRunManifest,
    theme: &FigureStudyTheme,
) -> Vec<JsonFig1aZoomPanelSpec> {
    let card_by_sec: HashMap<&str, (&str, &str, &str)> = theme
        .fig1_clade_cards
        .iter()
        .map(|c| (c.0.as_str(), (c.3.as_str(), c.4.as_str(), c.5.as_str())))
        .collect();

    let mut chosen: Vec<(String, &EmpiricalBifNode, Vec<String>)> = Vec::new();
    let mut seen_ptrs: HashSet<usize> = HashSet::new();

    // 1. Prefer sector MRCA subtrees in [A]..[G] order with 2..=18 leaves.
    for sec in ["[A]", "[B]", "[C]", "[D]", "[E]", "[F]", "[G]"] {
        if chosen.len() >= 6 {
            break;
        }
        let letter = sec.trim_matches(|c| c == '[' || c == ']').to_string();
        let mut targets = HashSet::new();
        collect_matching_tips(chrono_root, &[format!("{}:", letter)], &mut targets);
        if targets.len() < 2 {
            continue;
        }
        if let (Some(sub), _) = find_mrca_subtree(chrono_root, &targets) {
            let ptr = sub as *const EmpiricalBifNode as usize;
            let n_l = count_tree_leaves(sub);
            if n_l >= 2 && n_l <= 18 && seen_ptrs.insert(ptr) {
                let mut tip_list = Vec::new();
                collect_all_tips(sub, &mut tip_list);
                chosen.push((sec.to_string(), sub, tip_list));
            }
        }
    }

    // 2. Backfill from balanced internal clades (3..=16 leaves) if fewer than 6 sectors qualified.
    if chosen.len() < 6 {
        let mut candidates: Vec<&EmpiricalBifNode> = Vec::new();
        fn collect_cands<'a>(n: &'a EmpiricalBifNode, out: &mut Vec<&'a EmpiricalBifNode>) {
            let nl = count_tree_leaves(n);
            if (3..=16).contains(&nl) {
                out.push(n);
            }
            for ch in &n.children {
                collect_cands(ch, out);
            }
        }
        collect_cands(chrono_root, &mut candidates);
        candidates.sort_by_key(|n| {
            let nl = count_tree_leaves(n);
            nl.abs_diff(9)
        });
        for cand in candidates {
            if chosen.len() >= 6 {
                break;
            }
            let ptr = cand as *const EmpiricalBifNode as usize;
            if seen_ptrs.insert(ptr) {
                let mut tip_list = Vec::new();
                collect_all_tips(cand, &mut tip_list);
                chosen.push((cand.sector.clone(), cand, tip_list));
            }
        }
    }

    let org_map: HashMap<&str, &str> = manifest
        .sequences
        .iter()
        .map(|s| (s.tip_code.as_str(), s.organism.as_str()))
        .collect();
    let labels = ["Panel A", "Panel B", "Panel C", "Panel D", "Panel E", "Panel F"];

    chosen
        .into_iter()
        .take(6)
        .enumerate()
        .map(|(idx, (sec, sub, tips))| {
            let (hdr, line1, sig) = card_by_sec.get(sec.as_str()).copied().unwrap_or((
                "Focal Clade Subtree",
                "",
                "Relaxed-clock focal radiation",
            ));
            let title_clean = hdr
                .split(" (n=")
                .next()
                .unwrap_or(hdr)
                .trim()
                .to_string();
            let subtitle = if !line1.is_empty() {
                line1.to_string()
            } else {
                tips.iter()
                    .take(4)
                    .filter_map(|t| org_map.get(t.as_str()).copied())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let clean_sig = sig
                .trim()
                .strip_prefix("Functional Signature:")
                .map(str::trim)
                .unwrap_or(sig.trim())
                .to_string();
            let root_stem_node = if idx == 0 {
                manifest.calibrated_nodes.first().map(|c| c.node_id.clone())
            } else {
                None
            };
            let _ = sub;
            JsonFig1aZoomPanelSpec {
                panel_label: labels[idx].to_string(),
                title: format!("{} {}", sec, title_clean),
                subtitle,
                functional_signature: clean_sig,
                sector_code: sec,
                tip_prefixes: tips,
                highlight_nodes: Vec::new(),
                root_stem_node,
            }
        })
        .collect()
}

pub(crate) fn fig1a_web_svg_name(theme: &FigureStudyTheme) -> String {
    if theme.fig1_web_svg.contains("fig1-vertical-chronogram") {
        theme
            .fig1_web_svg
            .replace("fig1-vertical-chronogram", "fig1a-chronogram-zoom-panels")
    } else {
        "fig1a-chronogram-zoom-panels.svg".to_string()
    }
}

/// Renders the 6-panel zoomed chronogram highlights (`Figure 1A`) from the exact same
/// `EmpiricalBifNode` tree (`chrono_root`) used by `Figure 1B`.
///
/// Returns `Ok(None)` for tiny trees (`< 12` leaves). Writes SVG to both the canonical filename
/// `figures/fig1a-chronogram-zoom-panels.svg` and the study-prefixed filename
/// `figures/<prefix>-fig1a-chronogram-zoom-panels.svg` (and mirrors to `web_figures_dir`).
/// PNG/PDF raster companions are rendered by headless Chrome during `stage-preprint.js`.
pub(crate) fn render_fig1a_chronogram_zoom_panels(
    manifest: &SupervisorRunManifest,
    chrono_root: &EmpiricalBifNode,
    theme: &FigureStudyTheme,
    run_dir: &Path,
    web_figures_dir: Option<&Path>,
) -> Result<Option<GeneratedFigureArtifact>, String> {
    let total_leaves = count_tree_leaves(chrono_root);
    if total_leaves < 12 {
        return Ok(None);
    }

    let specs = if theme.fig1a_zoom_panels.is_empty() {
        auto_select_six_zoom_panels(chrono_root, manifest, theme)
    } else {
        theme.fig1a_zoom_panels.iter().take(6).cloned().collect()
    };
    if specs.is_empty() {
        return Ok(None);
    }

    let org_map: HashMap<String, String> = manifest
        .sequences
        .iter()
        .map(|s| (s.tip_code.clone(), s.organism.clone()))
        .collect();
    let taxon_lex = crate::taxon_italic_util::TaxonItalicLexicon::from_species_and_families(
        manifest
            .sequences
            .iter()
            .map(|s| s.organism.as_str())
            .chain(specs.iter().map(|p| p.subtitle.as_str()))
            .chain(specs.iter().map(|p| p.title.as_str())),
        manifest.sequences.iter().map(|s| s.clade_group.as_str()),
    );

    // Build global calibrated-node -> EmpiricalBifNode pointer map (identical matching to Figure 1B!)
    let mut global_verts: Vec<(f64, f64, u8, usize, usize)> = Vec::new();
    collect_global_internal_vertices_with_ptrs(chrono_root, &mut global_verts);
    let global_verts_4: Vec<(f64, f64, u8, usize)> = global_verts
        .iter()
        .map(|&(a, y, m, sz, _)| (a, y, m, sz))
        .collect();
    let root_max_ma = finite_or(theme.fig1_max_ma, chrono_root.age_ma).max(chrono_root.age_ma).max(1.0);
    let mut used = vec![false; global_verts.len()];
    let mut cal_by_ptr: HashMap<usize, (&crate::supervisor::SupervisedCalibratedNode, f64, f64, f64)> =
        HashMap::new();
    let mut cal_by_id: HashMap<String, (&crate::supervisor::SupervisedCalibratedNode, f64, f64, f64)> =
        HashMap::new();
    let mut cal_hi_by_ptr: HashMap<usize, f64> = HashMap::new();

    for cn in &manifest.calibrated_nodes {
        if !cn.age_ma.is_finite() || cn.age_ma <= 0.0 {
            continue;
        }
        let want_mask = sector_letters_mask(&cn.sector_code);
        let best_vi = match_calibrated_node_vertex(
            &global_verts_4,
            &used,
            cn.age_ma,
            want_mask,
            root_max_ma,
        );
        let (age_v, ptr_opt) = if let Some(vi) = best_vi {
            used[vi] = true;
            (finite_or(global_verts[vi].0, cn.age_ma), Some(global_verts[vi].4))
        } else {
            (cn.age_ma, None)
        };
        let lo = finite_or(cn.ci_min_ma, age_v).min(age_v).max(0.0);
        let hi = finite_or(cn.ci_max_ma, age_v).max(age_v);
        cal_by_id.insert(cn.node_id.clone(), (cn, age_v, lo, hi));
        if let Some(ptr) = ptr_opt {
            cal_by_ptr.insert(ptr, (cn, age_v, lo, hi));
            cal_hi_by_ptr.insert(ptr, hi);
        }
    }

    let w = 1600_usize;
    let h = 1740_usize;
    let margin_x = 24.0_f64;
    let gap_x = 24.0_f64;
    let gap_y = 20.0_f64;
    let top_hdr_h = 44.0_f64;
    let panel_w = (w as f64 - 2.0 * margin_x - gap_x) * 0.5; // 764.0
    let panel_h = (h as f64 - top_hdr_h - 14.0 - 2.0 * gap_y - 18.0) / 3.0; // ~541.3 -> exact 534

    let title_dyn = theme
        .fig1a_title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            format!(
                "Figure 1A | Zoomed Clade Chronogram Highlights Across Key Branches & Nodes (Exact Subtrees of N = {} Chronogram)",
                total_leaves
            )
        });
    let cap_dyn = theme
        .fig1a_caption
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            "Six zoomed clades extracted directly from the solved relaxed-clock chronogram (Figure 1B) with independent local time scales, two-sided 95% HPD bars on every internal node, UFBoot2 support, and readable clade headers."
                .to_string()
        });

    let mut svg = String::with_capacity(220_000);
    svg.push_str(&format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="background:#ffffff;font-family:'Inter','Segoe UI',system-ui,sans-serif;">"##
    ));
    svg.push_str("<defs><clipPath id=\"fig1a_all\"><rect x=\"0\" y=\"0\" width=\"1600\" height=\"1740\"/></clipPath></defs>\n");
    svg.push_str(&format!(
        r##"<rect x="0" y="0" width="{w}" height="{h}" fill="#f8fafc"/>"##
    ));
    // Crisp top title strip
    svg.push_str(&format!(
        r##"<rect x="24" y="10" width="{}" height="28" rx="5" fill="#0f172a"/><text x="38" y="29" font-size="11.5" font-weight="800" fill="#f8fafc">{}</text><text x="{}" y="28" text-anchor="end" font-size="9.5" font-weight="600" fill="#94a3b8">Exact Newick subtrees · local Ma zoom · 95% HPD bars on all internal nodes</text>"##,
        w as f64 - 48.0,
        xml_esc(&truncate_word_clean(&title_dyn, 96)),
        w as f64 - 38.0
    ));

    let banner_h = 74.0_f64;
    let axis_footer_h = 30.0_f64;

    for (pidx, spec) in specs.iter().enumerate() {
        let col_idx = pidx % 2;
        let row_idx = pidx / 2;
        let px = margin_x + (col_idx as f64) * (panel_w + gap_x);
        let py = top_hdr_h + 10.0 + (row_idx as f64) * (panel_h + gap_y);
        let col = sector_hex(&spec.sector_code);

        // Locate exact MRCA subtree inside chrono_root
        let mut targets = HashSet::new();
        collect_matching_tips(chrono_root, &spec.tip_prefixes, &mut targets);
        let subtree = find_mrca_subtree(chrono_root, &targets).0.unwrap_or(chrono_root);
        let n_leaves = count_tree_leaves(subtree);

        // Optional parent calibrated stem (e.g. Node I on Panel A)
        let stem_cal = spec
            .root_stem_node
            .as_deref()
            .and_then(|nid| cal_by_id.get(nid).copied())
            .filter(|&(_, s_age, _, _)| s_age > subtree.age_ma + 1.0);

        let mut raw_max_ma = max_hpd_hi_in_subtree(subtree, &cal_hi_by_ptr);
        if let Some((_, s_age, _, s_hi)) = stem_cal {
            raw_max_ma = raw_max_ma.max(s_hi).max(s_age);
        }
        let panel_max_ma = (raw_max_ma * 1.10).max(subtree.age_ma * 1.16).max(5.0);

        let clip_id = format!("fig1a_p{}", pidx);
        svg.push_str(&format!(
            r##"<defs><clipPath id="{clip_id}"><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="8"/></clipPath></defs>"##,
            px, py, panel_w, panel_h
        ));
        // Card frame
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="8" fill="#ffffff" stroke="{col}" stroke-width="1.7"/>"##,
            px, py, panel_w, panel_h
        ));
        svg.push_str(&format!(r##"<g clip-path="url(#{clip_id})">"##));

        // Full-width tinted grouping header banner (highly readable!)
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="{col}" fill-opacity="0.10"/><rect x="{:.1}" y="{:.1}" width="5.5" height="{:.1}" fill="{col}"/><line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="{col}" stroke-opacity="0.45" stroke-width="1.1"/>"##,
            px, py, panel_w, banner_h,
            px, py, banner_h,
            px, py + banner_h, px + panel_w, py + banner_h
        ));
        // Panel badge pill + Title
        let badge_w = 64.0_f64;
        svg.push_str(&format!(
            r##"<rect x="{:.1}" y="{:.1}" width="{:.1}" height="21" rx="4" fill="{col}"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="10.2" font-weight="800" fill="#ffffff">{}</text>"##,
            px + 14.0, py + 11.0, badge_w,
            px + 14.0 + badge_w * 0.5, py + 25.0,
            xml_esc(&spec.panel_label)
        ));
        let title_line = format!("{} (n={})", spec.title.trim(), n_leaves);
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="13.0" font-weight="800" fill="#0f172a">{}</text>"##,
            px + 88.0, py + 26.0,
            taxon_lex.italicize_svg_xml(&truncate_word_clean(&title_line, 66))
        ));
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="10.6" fill="#334155">{}</text>"##,
            px + 14.0, py + 45.0,
            taxon_lex.italicize_svg_xml(&truncate_word_clean(&spec.subtitle, 108))
        ));
        let sig_clean = spec
            .functional_signature
            .trim()
            .strip_prefix("Functional Signature:")
            .map(str::trim)
            .unwrap_or(spec.functional_signature.trim());
        svg.push_str(&format!(
            r##"<text x="{:.1}" y="{:.1}" font-size="10.1" font-weight="700" fill="#334155">Signature: <tspan font-weight="500" fill="#475569">{}</tspan></text>"##,
            px + 14.0, py + 62.5,
            taxon_lex.italicize_svg_xml(&truncate_word_clean(sig_clean, 102))
        ));

        // Plot geometry inside panel
        let x_left = px + 26.0;
        let x_tips = px + 422.0;
        let x_tree_w = x_tips - x_left; // 396 px
        let x_ma = |ma: f64| -> f64 {
            let clamped = finite_or(ma, 0.0).clamp(0.0, panel_max_ma);
            x_left + (1.0 - clamped / panel_max_ma) * x_tree_w
        };
        let plot_top = py + banner_h + 22.0;
        let plot_bot = py + panel_h - axis_footer_h - 14.0;
        let plot_h = (plot_bot - plot_top).max(120.0);

        let mut local_y_slots: HashMap<usize, f64> = HashMap::new();
        let mut next_slot = 0usize;
        assign_local_y_slots(subtree, &mut next_slot, &mut local_y_slots);
        let y_step = if n_leaves > 1 {
            (plot_h / ((n_leaves - 1) as f64)).clamp(16.0, 46.0)
        } else {
            plot_h
        };
        let used_h = y_step * (n_leaves.saturating_sub(1) as f64);
        let y_start = plot_top + 0.5 * (plot_h - used_h).max(0.0);
        let y_of = |n: &EmpiricalBifNode| -> f64 {
            let sl = local_y_slots
                .get(&(n as *const EmpiricalBifNode as usize))
                .copied()
                .unwrap_or(0.0);
            y_start + sl * y_step
        };

        let tip_font_size = if n_leaves >= 14 {
            10.8
        } else if n_leaves >= 10 {
            11.5
        } else {
            12.2
        };

        // Time gridlines & bottom Ma axis
        let ticks = choose_nice_ma_ticks(panel_max_ma);
        let axis_y = py + panel_h - axis_footer_h;
        for &tv in &ticks {
            let tx = x_ma(tv);
            svg.push_str(&format!(
                r##"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#e2e8f0" stroke-width="1.0" stroke-dasharray="3,3"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#64748b" stroke-width="1.1"/><text x="{:.2}" y="{:.2}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#475569">{:.0} Ma</text>"##,
                tx, plot_top - 10.0, tx, axis_y,
                tx, axis_y, tx, axis_y + 4.5,
                tx, axis_y + 16.5, tv
            ));
        }
        svg.push_str(&format!(
            r##"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#475569" stroke-width="1.2"/>"##,
            x_left, axis_y, x_tips, axis_y
        ));

        // Optional parent calibrated stem line leading into subtree root
        let sub_root_y = y_of(subtree);
        let sub_root_x = x_ma(subtree.age_ma);
        if let Some((_, s_age, _, _)) = stem_cal {
            let sx = x_ma(s_age);
            svg.push_str(&format!(
                r##"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#475569" stroke-width="2.0" stroke-dasharray="4,2"/>"##,
                sx, sub_root_y, sub_root_x, sub_root_y
            ));
        }

        // Draw rectangular 90-deg branches + tips
        fn draw_branches(
            n: &EmpiricalBifNode,
            x_ma: &dyn Fn(f64) -> f64,
            y_of: &dyn Fn(&EmpiricalBifNode) -> f64,
            tip_font_size: f64,
            org_map: &HashMap<String, String>,
            svg: &mut String,
        ) {
            let nx = x_ma(n.age_ma);
            let ny = y_of(n);
            let ncol = sector_hex(&n.sector);
            if n.children.is_empty() {
                let org = org_map.get(&n.label).map(|s| s.as_str()).unwrap_or("");
                let org_disp = truncate_word_clean(org, 31);
                svg.push_str(&format!(
                    r##"<circle cx="{:.2}" cy="{:.2}" r="3.4" fill="{ncol}"/><text x="{:.2}" y="{:.2}" font-size="{:.1}" font-weight="800" fill="#0f172a">{} <tspan font-style="italic" font-weight="500" fill="#334155">{}</tspan></text>"##,
                    nx, ny,
                    nx + 7.5, ny + tip_font_size * 0.34,
                    tip_font_size,
                    xml_esc(&n.label),
                    xml_esc(&org_disp)
                ));
            } else if let (Some(first), Some(last)) = (n.children.first(), n.children.last()) {
                let yf = y_of(first);
                let yl = y_of(last);
                svg.push_str(&format!(
                    r##"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{ncol}" stroke-width="2.2" stroke-linecap="butt"/>"##,
                    nx, yf, nx, yl
                ));
                for ch in &n.children {
                    let cx = x_ma(ch.age_ma);
                    let cy = y_of(ch);
                    let ccol = sector_hex(&ch.sector);
                    svg.push_str(&format!(
                        r##"<line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{ccol}" stroke-width="2.2" stroke-linecap="butt"/>"##,
                        nx, cy, cx, cy
                    ));
                    draw_branches(ch, x_ma, y_of, tip_font_size, org_map, svg);
                }
            }
        }
        draw_branches(subtree, &x_ma, &y_of, tip_font_size, &org_map, &mut svg);

        // Draw right-hand contiguous sector color brackets inside each panel
        let runs = collect_local_sector_runs(subtree);
        for (rsec, i0, i1) in &runs {
            let rcol = sector_hex(rsec);
            let y0 = y_start + (*i0 as f64) * y_step - 5.0;
            let y1 = y_start + (*i1 as f64) * y_step + 5.0;
            let ym = 0.5 * (y0 + y1);
            let tag = rsec.trim_matches(|c| c == '[' || c == ']');
            svg.push_str(&format!(
                r##"<path d="M {:.1},{:.1} L {:.1},{:.1} L {:.1},{:.1} L {:.1},{:.1}" fill="none" stroke="{rcol}" stroke-width="2.2"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="8.6" font-weight="800" fill="{rcol}">[{tag}]</text>"##,
                px + 728.0, y0, px + 736.0, y0, px + 736.0, y1, px + 728.0, y1,
                px + 748.5, ym + 3.0
            ));
        }

        // Draw HPD bars & UFBoot2 on all internal nodes inside subtree (collecting calibrated highlight targets)
        let mut sub_ptrs = HashSet::new();
        collect_subtree_internal_ptrs(subtree, &mut sub_ptrs);
        let hl_set: HashSet<&str> = spec.highlight_nodes.iter().map(String::as_str).collect();
        let mut cal_bars_to_badge: Vec<(f64, f64, f64, f64, &crate::supervisor::SupervisedCalibratedNode, f64, f64)> =
            Vec::new();

        fn draw_hpds<'a>(
            n: &EmpiricalBifNode,
            x_left: f64,
            x_tips: f64,
            x_ma: &dyn Fn(f64) -> f64,
            y_of: &dyn Fn(&EmpiricalBifNode) -> f64,
            cal_by_ptr: &HashMap<usize, (&'a crate::supervisor::SupervisedCalibratedNode, f64, f64, f64)>,
            hl_set: &HashSet<&str>,
            svg: &mut String,
            cal_bars_to_badge: &mut Vec<(f64, f64, f64, f64, &'a crate::supervisor::SupervisedCalibratedNode, f64, f64)>,
        ) {
            if n.children.is_empty() {
                return;
            }
            for ch in &n.children {
                draw_hpds(ch, x_left, x_tips, x_ma, y_of, cal_by_ptr, hl_set, svg, cal_bars_to_badge);
            }
            let ptr = n as *const EmpiricalBifNode as usize;
            let nx = x_ma(n.age_ma);
            let ny = y_of(n);
            let ncol = sector_hex(&n.sector);
            if let Some(&(cn, age_v, lo, hi)) = cal_by_ptr.get(&ptr) {
                let raw_lo = x_ma(hi);
                let raw_hi = x_ma(lo);
                let (x_lo, x_hi) = compute_centered_hpd_bar_bounds(nx, raw_lo, raw_hi, 8.0, x_left, x_tips);
                let bw = (x_hi - x_lo).max(2.0);
                svg.push_str(&format!(
                    r##"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="8.4" rx="2.5" fill="#2563eb" fill-opacity="0.34" stroke="#1e3a8a" stroke-width="1.3"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#0f172a" stroke-width="2.4"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#0f172a" stroke-width="2.0"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#0f172a" stroke-width="2.0"/><circle cx="{:.2}" cy="{:.2}" r="3.8" fill="#ffffff" stroke="#0f172a" stroke-width="1.8"/>"##,
                    x_lo, ny - 4.2, bw,
                    x_lo, ny, x_hi, ny,
                    x_lo, ny - 6.0, x_lo, ny + 6.0,
                    x_hi, ny - 6.0, x_hi, ny + 6.0,
                    nx, ny
                ));
                if hl_set.is_empty() || hl_set.contains(cn.node_id.as_str()) {
                    cal_bars_to_badge.push((nx, ny, x_lo, x_hi, cn, age_v, lo));
                }
            } else {
                if let Some((ci_lo, ci_hi)) = n.ci_95 {
                    let safe_age = finite_or(n.age_ma, 0.0).max(0.0);
                    let lo_m = finite_or(ci_lo, safe_age).min(safe_age).max(0.0);
                    let hi_m = finite_or(ci_hi, safe_age).max(safe_age);
                    if hi_m > lo_m {
                        let (x_lo, x_hi) =
                            compute_centered_hpd_bar_bounds(nx, x_ma(hi_m), x_ma(lo_m), 5.0, x_left, x_tips);
                        let bw = (x_hi - x_lo).max(1.5);
                        let dot_fill = if n.ufboot >= 95.0 { "#ffffff" } else { ncol };
                        svg.push_str(&format!(
                            r##"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="5.8" rx="1.8" fill="{ncol}" fill-opacity="0.22" stroke="{ncol}" stroke-width="1.0"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{ncol}" stroke-width="1.5"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{ncol}" stroke-width="1.25"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{ncol}" stroke-width="1.25"/><circle cx="{:.2}" cy="{:.2}" r="2.6" fill="{dot_fill}" stroke="{ncol}" stroke-width="1.4"/>"##,
                            x_lo, ny - 2.9, bw,
                            x_lo, ny, x_hi, ny,
                            x_lo, ny - 4.2, x_lo, ny + 4.2,
                            x_hi, ny - 4.2, x_hi, ny + 4.2,
                            nx, ny
                        ));
                    }
                }
            }
            if n.ufboot >= 50.0 {
                let lx = (nx - 4.5).max(x_left + 16.0);
                svg.push_str(&format!(
                    r##"<text x="{:.2}" y="{:.2}" text-anchor="end" font-size="8.6" font-weight="700" fill="#475569">{:.0}</text>"##,
                    lx, ny - 5.2, n.ufboot
                ));
            }
        }
        draw_hpds(
            subtree,
            x_left,
            x_tips,
            &x_ma,
            &y_of,
            &cal_by_ptr,
            &hl_set,
            &mut svg,
            &mut cal_bars_to_badge,
        );

        // Also draw root_stem_node bar + pill if present
        if let Some((cn, s_age, s_lo, s_hi)) = stem_cal {
            let sx = x_ma(s_age);
            let (x_lo, x_hi) = compute_centered_hpd_bar_bounds(sx, x_ma(s_hi), x_ma(s_lo), 8.0, x_left, x_tips);
            let bw = (x_hi - x_lo).max(2.0);
            svg.push_str(&format!(
                r##"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="8.4" rx="2.5" fill="#2563eb" fill-opacity="0.34" stroke="#1e3a8a" stroke-width="1.3"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#0f172a" stroke-width="2.4"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#0f172a" stroke-width="2.0"/><line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="#0f172a" stroke-width="2.0"/><circle cx="{:.2}" cy="{:.2}" r="3.8" fill="#ffffff" stroke="#0f172a" stroke-width="1.8"/>"##,
                x_lo, sub_root_y - 4.2, bw,
                x_lo, sub_root_y, x_hi, sub_root_y,
                x_lo, sub_root_y - 6.0, x_lo, sub_root_y + 6.0,
                x_hi, sub_root_y - 6.0, x_hi, sub_root_y + 6.0,
                sx, sub_root_y
            ));
            cal_bars_to_badge.push((sx, sub_root_y, x_lo, x_hi, cn, s_age, s_lo));
        }

        // Place non-overlapping calibrated node callout pills cleanly inside [x_left, x_tips] x [plot_top, axis_y - 6]
        let badge_w = 144.0_f64;
        let badge_h = 28.0_f64;
        let mut placed_badges: Vec<(f64, f64)> = Vec::new();
        let cand_offsets: [(f64, f64); 12] = [
            (0.0, 28.0),
            (0.0, -28.0),
            (-64.0, 32.0),
            (64.0, 32.0),
            (-64.0, -32.0),
            (64.0, -32.0),
            (0.0, 56.0),
            (0.0, -56.0),
            (-110.0, 20.0),
            (110.0, 20.0),
            (-110.0, -20.0),
            (110.0, -20.0),
        ];
        for &(bx, by, _x_lo, _x_hi, cn, age_v, _lo_v) in cal_bars_to_badge.iter().take(4) {
            let min_cx = x_left + badge_w * 0.5 + 2.0;
            let max_cx = x_tips - badge_w * 0.5 - 6.0;
            let min_cy = py + banner_h + badge_h * 0.5 + 6.0;
            let max_cy = axis_y - badge_h * 0.5 - 6.0;
            let mut best_cx = bx.clamp(min_cx, max_cx);
            let mut best_cy = (by + 28.0).clamp(min_cy, max_cy);
            let mut best_score = f64::NEG_INFINITY;
            for &(dx, dy) in &cand_offsets {
                let cx = (bx + dx).clamp(min_cx, max_cx);
                let cy = (by + dy).clamp(min_cy, max_cy);
                let badge_clr = placed_badges
                    .iter()
                    .map(|&(ox, oy)| ((cx - ox).abs() - (badge_w + 6.0)).max((cy - oy).abs() - (badge_h + 6.0)))
                    .fold(f64::MAX, f64::min);
                let bar_clr = cal_bars_to_badge
                    .iter()
                    .map(|&(_obx, oby, ox_lo, ox_hi, _, _, _)| {
                        ((ox_lo - 4.0) - (cx + badge_w * 0.5))
                            .max((cx - badge_w * 0.5) - (ox_hi + 4.0))
                            .max((cy - oby).abs() - (badge_h * 0.5 + 7.0))
                    })
                    .fold(f64::MAX, f64::min);
                let clr = badge_clr.min(bar_clr);
                if clr > best_score {
                    best_score = clr;
                    best_cx = cx;
                    best_cy = cy;
                    if clr > 0.0 {
                        break;
                    }
                }
            }
            placed_badges.push((best_cx, best_cy));
            let ci_lo_disp = finite_or(cn.ci_min_ma, age_v).min(age_v).max(0.0);
            let ci_hi_disp = finite_or(cn.ci_max_ma, age_v).max(age_v);
            svg.push_str(&format!(
                r##"<line x1="{:.1}" y1="{:.1}" x2="{:.1}" y2="{:.1}" stroke="#334155" stroke-width="1.1" stroke-dasharray="2.5,2"/><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" rx="4.5" fill="#ffffff" fill-opacity="0.97" stroke="#1e293b" stroke-width="1.25"/><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="9.2" font-weight="800" fill="#0f172a">{}: {:.1} Ma</text><text x="{:.1}" y="{:.1}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#1d4ed8">95% HPD: {:.1}–{:.1} Ma</text>"##,
                bx, by, best_cx, best_cy,
                best_cx - badge_w * 0.5, best_cy - badge_h * 0.5, badge_w, badge_h,
                best_cx, best_cy - 2.0, xml_esc(&cn.node_id), age_v,
                best_cx, best_cy + 9.2, ci_lo_disp, ci_hi_disp
            ));
        }

        svg.push_str("</g>\n");
    }

    svg.push_str("</svg>\n");

    let web_name = fig1a_web_svg_name(theme);
    let fig_stem = web_name.strip_suffix(".svg").unwrap_or("fig1a-chronogram-zoom-panels");
    let figs_dir = run_dir.join("figures");
    let _ = fs::create_dir_all(&figs_dir);
    let svg_rel = format!("figures/{}.svg", fig_stem);
    let png_rel = format!("figures/{}.png", fig_stem);
    let pdf_rel = format!("figures/{}.pdf", fig_stem);
    fs::write(run_dir.join(&svg_rel), &svg).map_err(|e| e.to_string())?;
    fs::write(figs_dir.join("fig1a-chronogram-zoom-panels.svg"), &svg).map_err(|e| e.to_string())?;
    if let Some(wdir) = web_figures_dir {
        let _ = fs::create_dir_all(wdir);
        let _ = fs::write(wdir.join(&web_name), &svg);
    }

    Ok(Some(GeneratedFigureArtifact {
        figure_number: 1,
        figure_id: "fig-1a".to_string(),
        data_mapping_kind: "ChronogramZoomPanels".to_string(),
        title: title_dyn,
        caption_summary: cap_dyn,
        svg_rel_path: svg_rel,
        png_rel_path: png_rel,
        pdf_rel_path: pdf_rel,
        width_px: w,
        height_px: h,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supervisor::SupervisedCalibratedNode;
    use crate::supervisor_figures::figure_themes::BEMISIA_THEME;

    fn leaf(label: &str, age: f64, sec: &str) -> EmpiricalBifNode {
        EmpiricalBifNode {
            label: label.to_string(),
            branch_len: 1.0,
            cum_patristic: 0.0,
            age_ma: age,
            ci_95: None,
            y_slot: 0.0,
            angle_rad: 0.0,
            sector: sec.to_string(),
            ufboot: 100.0,
            children: Vec::new(),
        }
    }

    fn internal(age: f64, lo: f64, hi: f64, sec: &str, children: Vec<EmpiricalBifNode>) -> EmpiricalBifNode {
        EmpiricalBifNode {
            label: String::new(),
            branch_len: 1.0,
            cum_patristic: 0.0,
            age_ma: age,
            ci_95: Some((lo, hi)),
            y_slot: 0.0,
            angle_rad: 0.0,
            sector: sec.to_string(),
            ufboot: 99.0,
            children,
        }
    }

    fn cal_node(node_id: &str, sector_code: &str, age: f64, lo: f64, hi: f64) -> SupervisedCalibratedNode {
        SupervisedCalibratedNode {
            node_id: node_id.to_string(),
            clade_name: format!("Clade {node_id}"),
            sector_code: sector_code.to_string(),
            fossil_or_biogeo_anchor: String::new(),
            age_ma: age,
            ci_min_ma: lo,
            ci_max_ma: hi,
            ufboot_pct: 100.0,
            quartet_q1: 0.9,
            quartet_q2: 0.05,
            quartet_q3: 0.05,
            quartet_lpp: 1.0,
            coalescent_units_cu: 2.0,
            trophic_guild: String::new(),
            key_enzymes_or_loci: String::new(),
            ecosystem_role: String::new(),
        }
    }

    #[test]
    fn test_fig1a_six_panel_zoom_extracts_exact_subtrees_and_renders_valid_svg() {
        let a = internal(
            180.0,
            165.0,
            195.0,
            "[A]",
            vec![
                internal(80.0, 70.0, 90.0, "[A]", vec![leaf("A:T001", 0.0, "[A]"), leaf("A:T002", 0.0, "[A]")]),
                internal(60.0, 50.0, 70.0, "[A]", vec![leaf("A:T003", 0.0, "[A]"), leaf("A:T004", 0.0, "[A]")]),
            ],
        );
        let b = internal(
            125.0,
            112.0,
            135.0,
            "[B]",
            vec![
                leaf("B:T005", 0.0, "[B]"),
                internal(40.0, 32.0, 48.0, "[B]", vec![leaf("B:T006", 0.0, "[B]"), leaf("B:T007", 0.0, "[B]")]),
            ],
        );
        let e = internal(
            87.0,
            80.0,
            94.0,
            "[E]",
            vec![
                internal(30.0, 24.0, 36.0, "[E]", vec![leaf("E:T008", 0.0, "[E]"), leaf("E:T009", 0.0, "[E]")]),
                leaf("E:T010", 0.0, "[E]"),
            ],
        );
        let f = internal(
            36.0,
            30.0,
            42.0,
            "[F]",
            vec![
                internal(14.0, 10.0, 18.0, "[F]", vec![leaf("F:T011", 0.0, "[F]"), leaf("F:T012", 0.0, "[F]")]),
                leaf("F:T013", 0.0, "[F]"),
            ],
        );
        let g = internal(
            78.0,
            70.0,
            84.0,
            "[G]",
            vec![
                internal(42.0, 35.0, 49.0, "[G]", vec![leaf("G:T014", 0.0, "[G]"), leaf("G:T015", 0.0, "[G]")]),
                leaf("G:T016", 0.0, "[G]"),
            ],
        );
        let root = internal(
            282.0,
            265.0,
            300.0,
            "[A]",
            vec![
                a,
                internal(
                    175.0,
                    165.0,
                    186.0,
                    "[B]",
                    vec![
                        b,
                        internal(110.0, 99.0, 118.0, "[E]", vec![internal(92.0, 84.0, 100.0, "[E]", vec![e, f]), g]),
                    ],
                ),
            ],
        );

        let mut manifest_val = serde_json::json!({
            "run_id": "test-fig1a",
            "study_title": "Test",
            "study_subtitle": "",
            "taxonomic_scope": "Amphibia",
            "created_timestamp_utc": "2026-12-28T00:00:00Z",
            "model_design": "BioSuiteNativeOnly",
            "model_design_label": "Native",
            "input_source_summary": "test",
            "rayon_worker_threads": 1,
            "escalation_status": "AutonomousResolved",
            "autonomous_resolution_rate_pct": 100.0,
            "total_wall_clock_ms": 1,
            "stage_fetch_audit_ms": 0,
            "stage_msa_ms": 0,
            "stage_runie_phylo_ms": 0,
            "stage_skyline_pdb_ms": 0,
            "stage_figures_tex_ms": 0,
            "initial_requested_count": 16,
            "final_cleaned_cohort_count": 16,
            "zero_beaker_control_count": 0,
            "total_raw_bp_cleaned": 0,
            "sequences": [],
            "ncbi_flagged_anomalies": [],
            "loop_back_iterations": [],
            "native_mafft_aligned_cols_l": 0,
            "native_gotoh_aligned_cols_l": 0,
            "external_mafft_aligned_cols_l": 0,
            "distinct_site_patterns": 0,
            "parsimony_informative_sites": 0,
            "rcfv_4state_unrecoded": 0.0,
            "rcfv_ry3_cleaned": 0.0,
            "rcfv_dayhoff6_codon12": 0.0,
            "rcfv_zero_beaker_raw": 0.0,
            "k2p_native_vs_external_r": 1.0,
            "aligned_fasta_rel_path": "",
            "runie_9col_comparison_table": [],
            "combinatorial_32chain_sweep": [],
            "solved_newick_topology": "",
            "calibrated_nodes": [],
            "gene_family_selection": [],
            "skyline_cohorts": [],
            "haplotype_cohorts": [],
            "pdb_structures": [],
            "abba_baba_summary": "",
            "figures": [],
            "latex_main_tex_rel_path": "",
            "html_manuscript_rel_path": "",
            "pdf_preprint_rel_path": ""
        });
        let seqs: Vec<serde_json::Value> = (1..=16)
            .map(|i| {
                let (sec, org) = match i {
                    1..=4 => ("[A]", "Xenopus tropicalis"),
                    5..=7 => ("[B]", "Andrias davidianus"),
                    8..=10 => ("[E]", "Triturus cristatus"),
                    11..=13 => ("[F]", "Taricha granulosa"),
                    _ => ("[G]", "Plethodon cinereus"),
                };
                let tip = format!("{}:T{:03}", sec.trim_matches(|c| c == '[' || c == ']'), i);
                serde_json::json!({
                    "tip_code": tip,
                    "sector_code": sec,
                    "accession": format!("TEST{i:04}.1"),
                    "organism": org,
                    "clade_group": "Test",
                    "locus": "CYTB",
                    "source_origin": "LocalCache",
                    "raw_length_bp": 1000,
                    "gc_percent": 45.0,
                    "sha256_prefix": "0000",
                    "detected_biotype": "CDS",
                    "strand_orientation": "+",
                    "pct_identity_vs_centroid": 95.0,
                    "query_coverage_pct": 100.0,
                    "super_blast_bit_score": 500.0,
                    "super_blast_e_value": 0.0,
                    "nearest_neighbor_accession": "TEST0001.1",
                    "nearest_neighbor_taxon": org,
                    "nearest_neighbor_identity_pct": 95.0,
                    "internal_stop_codons": 0,
                    "chimera_5p_3p_delta_pct": 0.0,
                    "adna_terminal_masked_sites": 0,
                    "audit_verdict": "PASS_DIRECT",
                    "included_in_cleaned_cohort": true,
                    "included_in_zero_beaker_control": false,
                    "replacement_for_accession": null,
                    "cleaned_sequence": "ACGT"
                })
            })
            .collect();
        manifest_val["sequences"] = serde_json::Value::Array(seqs);
        let mut manifest: SupervisorRunManifest =
            serde_json::from_value(manifest_val).expect("deserialize test manifest");
        manifest.calibrated_nodes = vec![
            cal_node("Node I", "[A]-[G]", 282.0, 265.0, 300.0),
            cal_node("Node VII", "[F]", 36.0, 30.0, 42.0),
        ];

        let mut theme = FigureStudyTheme::from(&BEMISIA_THEME);
        theme.fig1_max_ma = 300.0;
        theme.fig1_web_svg = "test-fig1-vertical-chronogram.svg".to_string();
        theme.fig1a_zoom_panels = vec![
            JsonFig1aZoomPanelSpec {
                panel_label: "Panel A".to_string(),
                title: "[A] Outgroups".to_string(),
                subtitle: "Xenopus tropicalis".to_string(),
                functional_signature: "Root anchor".to_string(),
                sector_code: "[A]".to_string(),
                tip_prefixes: vec!["A:".to_string()],
                highlight_nodes: vec!["Node I".to_string()],
                root_stem_node: Some("Node I".to_string()),
            },
            JsonFig1aZoomPanelSpec {
                panel_label: "Panel B".to_string(),
                title: "[B] Cryptobranchoidea".to_string(),
                subtitle: "Andrias davidianus".to_string(),
                functional_signature: "Giant genomes".to_string(),
                sector_code: "[B]".to_string(),
                tip_prefixes: vec!["B:".to_string()],
                highlight_nodes: Vec::new(),
                root_stem_node: None,
            },
            JsonFig1aZoomPanelSpec {
                panel_label: "Panel C".to_string(),
                title: "[E]+[F] Salamandridae".to_string(),
                subtitle: "Triturus cristatus, Taricha granulosa".to_string(),
                functional_signature: "TTX gradient".to_string(),
                sector_code: "[E]".to_string(),
                tip_prefixes: vec!["E:".to_string(), "F:".to_string()],
                highlight_nodes: vec!["Node VII".to_string()],
                root_stem_node: None,
            },
            JsonFig1aZoomPanelSpec {
                panel_label: "Panel D".to_string(),
                title: "[F] High-TTX Newts".to_string(),
                subtitle: "Taricha granulosa".to_string(),
                functional_signature: "SCN4A M1240T + WDG->WSD".to_string(),
                sector_code: "[F]".to_string(),
                tip_prefixes: vec!["F:".to_string()],
                highlight_nodes: vec!["Node VII".to_string()],
                root_stem_node: None,
            },
            JsonFig1aZoomPanelSpec {
                panel_label: "Panel E".to_string(),
                title: "[G] Plethodontidae".to_string(),
                subtitle: "Plethodon cinereus".to_string(),
                functional_signature: "Lungless clade".to_string(),
                sector_code: "[G]".to_string(),
                tip_prefixes: vec!["G:".to_string()],
                highlight_nodes: Vec::new(),
                root_stem_node: None,
            },
            JsonFig1aZoomPanelSpec {
                panel_label: "Panel F".to_string(),
                title: "[E] Basal Newts".to_string(),
                subtitle: "Triturus cristatus".to_string(),
                functional_signature: "Moderate TTX".to_string(),
                sector_code: "[E]".to_string(),
                tip_prefixes: vec!["E:".to_string()],
                highlight_nodes: Vec::new(),
                root_stem_node: None,
            },
        ];

        let tmp = std::env::temp_dir().join(format!("crv_fig1a_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let art = render_fig1a_chronogram_zoom_panels(&manifest, &root, &theme, &tmp, None)
            .expect("render ok")
            .expect("artifact present");
        let svg = fs::read_to_string(tmp.join(&art.svg_rel_path)).expect("svg written");
        for lbl in ["Panel A", "Panel B", "Panel C", "Panel D", "Panel E", "Panel F"] {
            assert!(svg.contains(lbl), "missing {lbl}");
        }
        assert!(svg.contains("Node VII: 36.0 Ma"));
        assert!(svg.contains("Node I: 282.0 Ma"));
        assert!(svg.contains("font-style=\"italic\""));
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
