//! `manuscript_audit_util` — Pre-Export Table, Run-Artifact & Declarative Study-Config Audit Engine
//!
//! Validates empirical outputs (`MultiCompartmentStudyReport`, `SupervisorRunManifest`,
//! `PartitionedSupermatrixMlResult`, `supermatrix_coverage_summary.json`,
//! `clade_recovery_summary.json`, and staged figure artifacts) as well as pre-flight
//! `DeclarativeStudyConfig` JSON files (`benchmarks/studies/*.json`) and their referenced
//! `CladeBenchmark` JSON designs.
//! Context: Purely dry-lab computational evolutionary systematics and comparative genomics.

use crate::supervisor::SupervisorRunManifest;
use crate::supervisor_study::MultiCompartmentStudyReport;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

/// Severity level for pre-export manuscript table & calibration audit findings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AuditSeverity {
    Error,
    Warning,
}

/// Single structured finding emitted by `audit_manuscript_tables_and_gates`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManuscriptTableAuditIssue {
    pub code: String,
    pub severity: AuditSeverity,
    pub table_or_gate: String,
    pub message: String,
}

/// Structured pre-export audit report covering Table 2A, Table 2B (ABBA-BABA), Table 3A, Table 3C,
/// Table 3D, supermatrix coverage & crown-clade monophyly artifacts, Figure 7 haplotype cluster
/// gates, Stage 4 functional codon selection, `ANCH_*` placeholder hygiene, Stage 5 conspecific
/// skyline gates, and pre-flight `DeclarativeStudyConfig` validation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManuscriptTableAuditReport {
    pub passed: bool,
    pub error_count: usize,
    pub warning_count: usize,
    pub calibrated_nodes_checked: usize,
    pub anch_placeholders_found: usize,
    #[serde(default)]
    pub partitioned_loci_checked: usize,
    #[serde(default)]
    pub monophyly_clades_checked: usize,
    #[serde(default)]
    pub haplotype_figures_checked: usize,
    pub issues: Vec<ManuscriptTableAuditIssue>,
}

fn has_mid_word_ellipsis(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut idx = 0usize;
    while let Some(pos) = s[idx..].find("...") {
        let abs = idx + pos;
        if abs > 0 && bytes[abs - 1].is_ascii_alphanumeric() {
            return true;
        }
        idx = abs + 3;
    }
    false
}

fn parse_caption_cluster_count(caption: &str) -> Option<usize> {
    let lower = caption.to_ascii_lowercase();
    let idx = lower.find("cluster")?;
    let prefix = lower[..idx].trim_end();
    let token = prefix
        .rsplit(|c: char| !c.is_ascii_digit())
        .next()
        .filter(|s| !s.is_empty())?;
    token.parse::<usize>().ok()
}

fn is_valid_url_slug(slug: &str) -> bool {
    let s = slug.trim();
    if s.is_empty() || s.starts_with('-') || s.ends_with('-') || s.contains("--") {
        return false;
    }
    s.bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Resolves a declarative study's `benchmark_design_path` against `ws_root`, handling absolute
/// paths, `crvscience-labs/` prefix deduplication (when invoked from inside `crvscience-labs/`),
/// and parent workspace lookup.
pub fn resolve_benchmark_design_path(raw_rel: &str, ws_root: &Path) -> Option<std::path::PathBuf> {
    let trimmed = raw_rel.trim();
    if trimmed.is_empty() {
        return None;
    }
    let rel_path = Path::new(trimmed);
    let stripped_rel = trimmed
        .strip_prefix("crvscience-labs/")
        .or_else(|| trimmed.strip_prefix("crvscience-labs\\"));
    let mut candidates: Vec<std::path::PathBuf> = Vec::with_capacity(5);
    if rel_path.is_absolute() {
        candidates.push(rel_path.to_path_buf());
    } else {
        candidates.push(ws_root.join(rel_path));
        if let Some(sub) = stripped_rel {
            candidates.push(ws_root.join(sub));
            candidates.push(ws_root.join("crvscience-labs").join(sub));
        }
        if let Some(parent) = ws_root.parent() {
            candidates.push(parent.join(rel_path));
        }
        if rel_path.is_file() {
            candidates.push(rel_path.to_path_buf());
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Validates basic syntactic integrity of a Newick tree string (non-empty, `;`-terminated,
/// containing at least one taxon/clade pair with balanced parentheses outside `'...'` quoted
/// labels and nested `[...]` comments).
pub fn is_well_formed_newick(newick: &str) -> bool {
    let s = newick.trim();
    if s.len() < 4 || !s.ends_with(';') {
        return false;
    }
    let body = &s[..s.len() - 1];
    let bytes = body.as_bytes();
    let mut i = 0usize;
    let mut paren_depth: i32 = 0;
    let mut seen_open = false;
    let mut comment_depth: usize = 0;
    let mut in_quote = false;
    let mut has_label_char = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quote {
            if b == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_quote = false;
            }
            i += 1;
            continue;
        }
        if comment_depth > 0 {
            if b == b'[' {
                comment_depth += 1;
            } else if b == b']' {
                comment_depth -= 1;
            }
            i += 1;
            continue;
        }
        match b {
            b'\'' => {
                in_quote = true;
                has_label_char = true;
            }
            b'[' => {
                comment_depth += 1;
            }
            b'(' => {
                paren_depth += 1;
                seen_open = true;
            }
            b')' => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    return false;
                }
            }
            b',' | b':' | b' ' | b'\t' | b'\r' | b'\n' => {}
            _ => {
                has_label_char = true;
            }
        }
        i += 1;
    }
    seen_open && has_label_char && paren_depth == 0 && comment_depth == 0 && !in_quote
}

/// Audits `MultiCompartmentStudyReport` and `SupervisorRunManifest` against mandatory
/// pre-export Table 2A, Table 2B, Table 3A, Table 3C, Stage 4 codon selection, `ANCH_*`
/// placeholder, Figure 7 cluster, and conspecific skyline gates.
pub fn audit_manuscript_tables_and_gates(
    report: &MultiCompartmentStudyReport,
    manifest: &SupervisorRunManifest,
) -> ManuscriptTableAuditReport {
    audit_manuscript_tables_and_gates_with_run_artifacts(report, manifest, None, None, None)
}

/// Extended pre-export audit that also verifies Table 3D (`PartitionedSupermatrixMlResult`),
/// including edge-linked proportional rate normalization (`weighted mean r_p == 1.0`),
/// per-locus BIC/likelihood finiteness, and `UFBoot2` estimator self-consistency.
pub fn audit_manuscript_tables_and_gates_with_partitioned(
    report: &MultiCompartmentStudyReport,
    manifest: &SupervisorRunManifest,
    partitioned_opt: Option<&crate::partitioned_modeltest::PartitionedSupermatrixMlResult>,
) -> ManuscriptTableAuditReport {
    audit_manuscript_tables_and_gates_with_run_artifacts(
        report,
        manifest,
        partitioned_opt,
        None,
        None,
    )
}

fn load_optional_artifact_json<T: serde::de::DeserializeOwned>(
    run_dir: &Path,
    rel_path: &str,
    disk_issues: &mut Vec<ManuscriptTableAuditIssue>,
) -> Option<T> {
    let p = run_dir.join(rel_path);
    if !p.is_file() {
        return None;
    }
    match fs::read_to_string(&p) {
        Ok(raw) => match serde_json::from_str::<T>(&raw) {
            Ok(parsed) => Some(parsed),
            Err(e) => {
                disk_issues.push(ManuscriptTableAuditIssue {
                    code: "ART_CORRUPT_ARTIFACT_JSON".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "Run Artifacts / Disk".to_string(),
                    message: format!(
                        "Artifact '{}' exists on disk but failed JSON deserialization: {}",
                        rel_path,
                        crate::privacy::redact_telemetry_line(&e.to_string())
                    ),
                });
                None
            }
        },
        Err(e) => {
            disk_issues.push(ManuscriptTableAuditIssue {
                code: "ART_CORRUPT_ARTIFACT_JSON".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Run Artifacts / Disk".to_string(),
                message: format!(
                    "Artifact '{}' exists on disk but could not be read: {}",
                    rel_path,
                    crate::privacy::redact_telemetry_line(&e.to_string())
                ),
            });
            None
        }
    }
}

/// Loads optional run-directory tree/coverage artifacts (`trees/partitioned_modeltest_summary.json`,
/// `trees/supermatrix_coverage_summary.json`, `trees/clade_recovery_summary.json`) — reporting
/// `ART_CORRUPT_ARTIFACT_JSON` if any present file fails to read or parse — and executes
/// the complete pre-export audit suite against `report` and `manifest`.
pub fn audit_run_dir_tables_and_gates(
    report: &MultiCompartmentStudyReport,
    manifest: &SupervisorRunManifest,
    run_dir: &Path,
) -> ManuscriptTableAuditReport {
    let mut disk_issues: Vec<ManuscriptTableAuditIssue> = Vec::new();
    let part_opt: Option<crate::partitioned_modeltest::PartitionedSupermatrixMlResult> =
        load_optional_artifact_json(
            run_dir,
            "trees/partitioned_modeltest_summary.json",
            &mut disk_issues,
        );
    let cov_opt: Option<serde_json::Value> = load_optional_artifact_json(
        run_dir,
        "trees/supermatrix_coverage_summary.json",
        &mut disk_issues,
    );
    let clade_opt: Option<serde_json::Value> = load_optional_artifact_json(
        run_dir,
        "trees/clade_recovery_summary.json",
        &mut disk_issues,
    );
    let mut audit = audit_manuscript_tables_and_gates_with_run_artifacts(
        report,
        manifest,
        part_opt.as_ref(),
        cov_opt.as_ref(),
        clade_opt.as_ref(),
    );
    audit.issues.extend(disk_issues);
    if run_dir.join("figures").is_dir() {
        for fig in &manifest.figures {
            for (kind, rel_raw) in [
                ("SVG", fig.svg_rel_path.as_str()),
                ("PNG", fig.png_rel_path.as_str()),
                ("PDF", fig.pdf_rel_path.as_str()),
            ] {
                let rel = rel_raw.trim();
                if rel.is_empty() {
                    continue;
                }
                let p = run_dir.join(rel);
                let ok = fs::metadata(&p)
                    .map(|m| m.is_file() && m.len() > 0)
                    .unwrap_or(false);
                if !ok {
                    audit.issues.push(ManuscriptTableAuditIssue {
                        code: "ART_MISSING_FIGURE_FILE".to_string(),
                        severity: AuditSeverity::Error,
                        table_or_gate: "Staged Figures / Disk".to_string(),
                        message: format!(
                            "Registered figure '{}' {} '{}' is missing or empty under run directory.",
                            fig.figure_id, kind, rel
                        ),
                    });
                }
            }
        }
    }
    audit_per_gene_clock_report(run_dir, &mut audit.issues);
    audit.error_count = audit
        .issues
        .iter()
        .filter(|i| i.severity == AuditSeverity::Error)
        .count();
    audit.warning_count = audit
        .issues
        .iter()
        .filter(|i| i.severity == AuditSeverity::Warning)
        .count();
    audit.passed = audit.error_count == 0;
    audit
}

/// Complete pre-export audit covering Table 2A, Table 2B (ABBA-BABA), Table 3A, Table 3C,
/// Table 3D (`PartitionedSupermatrixMlResult`), supermatrix coverage gate (`>= 2` loci),
/// crown-clade monophyly (`clade_recovery_summary.json`), Figure 7 `>= 3` haplotype clusters,
/// Stage 4 codon selection, `ANCH_*` placeholder hygiene, and Stage 5 conspecific skylines.
pub fn audit_manuscript_tables_and_gates_with_run_artifacts(
    report: &MultiCompartmentStudyReport,
    manifest: &SupervisorRunManifest,
    partitioned_opt: Option<&crate::partitioned_modeltest::PartitionedSupermatrixMlResult>,
    coverage_summary_opt: Option<&serde_json::Value>,
    clade_recovery_opt: Option<&serde_json::Value>,
) -> ManuscriptTableAuditReport {
    let mut issues: Vec<ManuscriptTableAuditIssue> = Vec::new();
    let mut seen_node_ids = std::collections::HashSet::new();
    let mut calibrated_nodes_checked = 0usize;

    // 1. Table 2A calibrated node invariants (UFBoot, Quartet MSC, two-sided 95% HPD, distinct IDs)
    for cn in &report.calibrated_nodes {
        if !cn.age_ma.is_finite() {
            calibrated_nodes_checked += 1;
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_NON_FINITE_AGE".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2A / Figure 1".to_string(),
                message: format!(
                    "{} ({}) has non-finite calibrated age.",
                    cn.node_id, cn.clade_name
                ),
            });
            continue;
        }
        if cn.age_ma < 0.0 {
            calibrated_nodes_checked += 1;
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_NEGATIVE_AGE".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2A / Figure 1".to_string(),
                message: format!(
                    "{} ({}) has negative calibrated age ({:.2} Ma).",
                    cn.node_id, cn.clade_name, cn.age_ma
                ),
            });
            continue;
        }
        if cn.age_ma == 0.0 {
            continue;
        }
        calibrated_nodes_checked += 1;
        let nid = cn.node_id.trim();
        if nid.is_empty() || !seen_node_ids.insert(nid.to_string()) {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_DUPLICATE_OR_EMPTY_NODE_ID".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2A".to_string(),
                message: format!(
                    "Calibrated node has empty or duplicate node_id '{}'.",
                    cn.node_id
                ),
            });
        }
        if !cn.ufboot_pct.is_finite() || cn.ufboot_pct <= 0.0 || cn.ufboot_pct > 100.0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_INVALID_UFBOOT".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2A".to_string(),
                message: format!(
                    "{} ({}) has invalid UFBoot {:.2}% (must be in (0.0, 100.0]).",
                    cn.node_id, cn.clade_name, cn.ufboot_pct
                ),
            });
        }
        let q_sum = cn.quartet_q1 + cn.quartet_q2 + cn.quartet_q3;
        if !cn.quartet_q1.is_finite()
            || !cn.quartet_q2.is_finite()
            || !cn.quartet_q3.is_finite()
            || q_sum <= 1e-6
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_ZERO_QUARTET_MSC".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2A".to_string(),
                message: format!(
                    "{} ({}) has degenerate quartet MSC {:.3} / {:.3} / {:.3}.",
                    cn.node_id, cn.clade_name, cn.quartet_q1, cn.quartet_q2, cn.quartet_q3
                ),
            });
        } else if (q_sum - 1.0).abs() > 0.05 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_QUARTET_SUM_DRIFT".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "Table 2A".to_string(),
                message: format!(
                    "{} ({}) quartet frequencies sum to {:.4} (expected 1.000 +/- 0.05).",
                    cn.node_id, cn.clade_name, q_sum
                ),
            });
        }
        if !cn.quartet_lpp.is_finite() || !(0.0..=1.0).contains(&cn.quartet_lpp) {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_INVALID_LPP".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2A".to_string(),
                message: format!(
                    "{} ({}) has out-of-range quartet LPP {:.4}.",
                    cn.node_id, cn.clade_name, cn.quartet_lpp
                ),
            });
        }
        if !cn.coalescent_units_cu.is_finite() || cn.coalescent_units_cu < 0.0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_INVALID_CU".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2A".to_string(),
                message: format!(
                    "{} ({}) has non-finite or negative coalescent branch length ({:.4} CU).",
                    cn.node_id, cn.clade_name, cn.coalescent_units_cu
                ),
            });
        }
        if !cn.ci_min_ma.is_finite()
            || !cn.ci_max_ma.is_finite()
            || !(cn.ci_min_ma < cn.age_ma && cn.age_ma < cn.ci_max_ma)
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_ONE_SIDED_OR_COLLAPSED_HPD".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2A / Figure 1".to_string(),
                message: format!(
                    "{} ({}) violates two-sided 95% HPD: age={:.2} Ma, HPD=[{:.2}, {:.2}].",
                    cn.node_id, cn.clade_name, cn.age_ma, cn.ci_min_ma, cn.ci_max_ma
                ),
            });
        }
        if has_mid_word_ellipsis(&cn.clade_name) || has_mid_word_ellipsis(&cn.key_enzymes_or_loci) {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_MID_WORD_ELLIPSIS".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "Table 2A".to_string(),
                message: format!(
                    "{} contains letter-adjacent '...' truncation in clade or loci label.",
                    cn.node_id
                ),
            });
        }
    }
    if calibrated_nodes_checked > 0 && report.supermatrix_aligned_cols < 1_000 {
        issues.push(ManuscriptTableAuditIssue {
            code: "T2A_CLOCK_BELOW_1000_BP".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "Table 2A / Relaxed Clock".to_string(),
            message: format!(
                "Molecular clock evaluated on only {} aligned columns (< 1,000 bp minimum floor).",
                report.supermatrix_aligned_cols
            ),
        });
    }
    if !manifest.calibrated_nodes.is_empty() {
        let mut man_active: std::collections::HashMap<
            &str,
            &crate::supervisor::SupervisedCalibratedNode,
        > = std::collections::HashMap::new();
        for mn in &manifest.calibrated_nodes {
            if mn.age_ma.is_finite() && mn.age_ma > 0.0 {
                man_active.insert(mn.node_id.trim(), mn);
            }
        }
        let rep_active_count = report
            .calibrated_nodes
            .iter()
            .filter(|cn| cn.age_ma.is_finite() && cn.age_ma > 0.0)
            .count();
        let mut drift_nodes: Vec<String> = Vec::new();
        for cn in &report.calibrated_nodes {
            if !(cn.age_ma.is_finite() && cn.age_ma > 0.0) {
                continue;
            }
            let nid = cn.node_id.trim();
            match man_active.get(nid) {
                None => drift_nodes.push(format!("{}(missing in manifest)", nid)),
                Some(mn) => {
                    let age_diff = (cn.age_ma - mn.age_ma).abs();
                    let min_diff = (cn.ci_min_ma - mn.ci_min_ma).abs();
                    let max_diff = (cn.ci_max_ma - mn.ci_max_ma).abs();
                    if age_diff > 0.05 || min_diff > 0.05 || max_diff > 0.05 {
                        drift_nodes.push(format!(
                            "{}(report={:.2} Ma vs manifest={:.2} Ma)",
                            nid, cn.age_ma, mn.age_ma
                        ));
                    }
                }
            }
        }
        if man_active.len() != rep_active_count || !drift_nodes.is_empty() {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2A_MANIFEST_REPORT_DRIFT".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2A / Figure 1 Sync".to_string(),
                message: format!(
                    "manifest.calibrated_nodes ({} active) diverges from report.calibrated_nodes ({} active): {}.",
                    man_active.len(),
                    rep_active_count,
                    if drift_nodes.is_empty() {
                        "extra active node(s) in manifest".to_string()
                    } else {
                        drift_nodes.join(", ")
                    }
                ),
            });
        }
    }

    // 2. Zero ANCH_* synthetic placeholder accessions across manifest and study records
    let mut anch_placeholders_found = 0usize;
    for seq in &manifest.sequences {
        if seq.accession.starts_with("ANCH_") {
            anch_placeholders_found += 1;
        }
    }
    for fam in &report.functional_families {
        for rec in &fam.records_meta {
            if rec.accession.starts_with("ANCH_") {
                anch_placeholders_found += 1;
            }
        }
    }
    for sky in &report.popset_skylines {
        for iso in &sky.isolates {
            if iso.accession.starts_with("ANCH_") {
                anch_placeholders_found += 1;
            }
        }
    }
    if anch_placeholders_found > 0 {
        issues.push(ManuscriptTableAuditIssue {
            code: "ANCH_PLACEHOLDER_ACCESSION".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "Supermatrix / Supplemental Tables".to_string(),
            message: format!(
                "Detected {} unresolved ANCH_* placeholder accession(s) in staged records.",
                anch_placeholders_found
            ),
        });
    }

    // 3. Table 3A: Canonical 9-column RuNIE pipeline comparison table
    if manifest.runie_9col_comparison_table.is_empty() {
        issues.push(ManuscriptTableAuditIssue {
            code: "T3A_EMPTY_COMPARISON_TABLE".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "Table 3A".to_string(),
            message: "manifest.runie_9col_comparison_table is empty.".to_string(),
        });
    } else {
        let best = &manifest.runie_9col_comparison_table[0];
        if !best.marginal_ln_l.is_finite() || !best.delta_ln_l_vs_best.is_finite() {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3A_NON_FINITE_METRIC".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 3A".to_string(),
                message: "Top-ranked Table 3A row contains non-finite ln L or delta ln L."
                    .to_string(),
            });
        } else if best.delta_ln_l_vs_best.abs() > 1e-2 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3A_RANK1_DELTA_NONZERO".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "Table 3A".to_string(),
                message: format!(
                    "Rank-1 Table 3A row has delta_ln_l_vs_best = {:.4} (expected 0.0).",
                    best.delta_ln_l_vs_best
                ),
            });
        }
        if best.marginal_ln_l.is_finite()
            && report.regime1_ry3_marginal_ln_l.is_finite()
            && (best.marginal_ln_l - report.regime1_ry3_marginal_ln_l).abs() > 0.5
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3A_REPORT_REGIME1_DRIFT".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "Table 3A / Report Sync".to_string(),
                message: format!(
                    "Table 3A rank-1 ln L ({:.2}) diverges from report.regime1_ry3_marginal_ln_l ({:.2}).",
                    best.marginal_ln_l, report.regime1_ry3_marginal_ln_l
                ),
            });
        }
        for (idx, row) in manifest.runie_9col_comparison_table.iter().enumerate() {
            if !row.marginal_ln_l.is_finite()
                || !row.delta_ln_l_vs_best.is_finite()
                || !row.rcfv.is_finite()
                || row.rcfv < 0.0
            {
                issues.push(ManuscriptTableAuditIssue {
                    code: "T3A_NON_FINITE_METRIC".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "Table 3A".to_string(),
                    message: format!(
                        "Table 3A row {} has non-finite ln L/delta or negative RCFV.",
                        idx + 1
                    ),
                });
            } else if idx > 0 && best.marginal_ln_l.is_finite() {
                let expected_delta = row.marginal_ln_l - best.marginal_ln_l;
                if (expected_delta - row.delta_ln_l_vs_best).abs() > 0.05 {
                    issues.push(ManuscriptTableAuditIssue {
                        code: "T3A_DELTA_LNL_MISMATCH".to_string(),
                        severity: AuditSeverity::Warning,
                        table_or_gate: "Table 3A".to_string(),
                        message: format!(
                            "Table 3A row {} delta_ln_l_vs_best ({:.2}) diverges from row - best ({:.2}).",
                            idx + 1,
                            row.delta_ln_l_vs_best,
                            expected_delta
                        ),
                    });
                }
            }
        }
    }

    // 4. Table 3C: 32-chain combinatorial sweep posterior normalization, rank uniqueness & winner check
    if !report.combinatorial_sweep_32_chains.is_empty() {
        let mut prob_sum = 0.0_f64;
        let mut has_rank_1 = false;
        let mut non_finite_chains = 0usize;
        let mut seen_ranks =
            std::collections::HashSet::with_capacity(report.combinatorial_sweep_32_chains.len());
        let mut duplicate_or_zero_ranks = 0usize;
        let mut max_finite_lnl = f64::NEG_INFINITY;
        let mut rank1_lnl: Option<f64> = None;
        for ch in &report.combinatorial_sweep_32_chains {
            if !ch.marginal_ln_l.is_finite()
                || !ch.bic.is_finite()
                || !ch.posterior_prob.is_finite()
            {
                non_finite_chains += 1;
            } else {
                prob_sum += ch.posterior_prob;
                if ch.marginal_ln_l > max_finite_lnl {
                    max_finite_lnl = ch.marginal_ln_l;
                }
            }
            if ch.global_rank == 0 || !seen_ranks.insert(ch.global_rank) {
                duplicate_or_zero_ranks += 1;
            }
            if ch.global_rank == 1 {
                has_rank_1 = true;
                if ch.marginal_ln_l.is_finite() {
                    rank1_lnl = Some(match rank1_lnl {
                        Some(prev) => prev.min(ch.marginal_ln_l),
                        None => ch.marginal_ln_l,
                    });
                }
            }
        }
        if non_finite_chains > 0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3C_NON_FINITE_CHAIN".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 3C".to_string(),
                message: format!(
                    "{} chain(s) in combinatorial_sweep_32_chains have non-finite ln L, BIC, or posterior_prob.",
                    non_finite_chains
                ),
            });
        }
        if !has_rank_1 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3C_MISSING_GLOBAL_RANK_1".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 3C".to_string(),
                message: "combinatorial_sweep_32_chains has no global_rank == 1 winner.".to_string(),
            });
        }
        if duplicate_or_zero_ranks > 0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3C_DUPLICATE_GLOBAL_RANK".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 3C".to_string(),
                message: format!(
                    "{} chain(s) in combinatorial_sweep_32_chains have zero or duplicate global_rank.",
                    duplicate_or_zero_ranks
                ),
            });
        }
        if let Some(r1_lnl) = rank1_lnl {
            if max_finite_lnl.is_finite() && (max_finite_lnl - r1_lnl) > 0.05 {
                issues.push(ManuscriptTableAuditIssue {
                    code: "T3C_RANK1_NOT_BEST_LNL".to_string(),
                    severity: AuditSeverity::Warning,
                    table_or_gate: "Table 3C".to_string(),
                    message: format!(
                        "Table 3C global_rank == 1 chain has ln L = {:.2}, below max sweep ln L = {:.2}.",
                        r1_lnl, max_finite_lnl
                    ),
                });
            }
            if let Some(best_t3a) = manifest.runie_9col_comparison_table.first() {
                if best_t3a.marginal_ln_l.is_finite()
                    && (r1_lnl - best_t3a.marginal_ln_l).abs() > 0.5
                {
                    issues.push(ManuscriptTableAuditIssue {
                        code: "T3C_T3A_LNL_MISMATCH".to_string(),
                        severity: AuditSeverity::Warning,
                        table_or_gate: "Table 3C / Table 3A Sync".to_string(),
                        message: format!(
                            "Table 3C rank-1 ln L ({:.2}) diverges from Table 3A rank-1 ln L ({:.2}).",
                            r1_lnl, best_t3a.marginal_ln_l
                        ),
                    });
                }
            }
        }
        if max_finite_lnl.is_finite() {
            let mut delta_mismatch_chains = 0usize;
            for ch in &report.combinatorial_sweep_32_chains {
                if ch.marginal_ln_l.is_finite() {
                    let expected_delta = ch.marginal_ln_l - max_finite_lnl;
                    if !ch.delta_ln_l_vs_best.is_finite()
                        || (ch.delta_ln_l_vs_best - expected_delta).abs() > 0.05
                    {
                        delta_mismatch_chains += 1;
                    }
                }
            }
            if delta_mismatch_chains > 0 {
                issues.push(ManuscriptTableAuditIssue {
                    code: "T3C_DELTA_LNL_MISMATCH".to_string(),
                    severity: AuditSeverity::Warning,
                    table_or_gate: "Table 3C".to_string(),
                    message: format!(
                        "{} chain(s) in combinatorial_sweep_32_chains have delta_ln_l_vs_best inconsistent with marginal_ln_l - max_ln_l ({:.2}).",
                        delta_mismatch_chains, max_finite_lnl
                    ),
                });
            }
        }
        if (prob_sum - 1.0).abs() > 0.02 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3C_POSTERIOR_SUM_DRIFT".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "Table 3C".to_string(),
                message: format!(
                    "32-chain BIC posterior weights sum to {:.4} (expected 1.0000 +/- 0.02).",
                    prob_sum
                ),
            });
        }
    }

    // 5. Table 3D: Per-locus partitioned ModelTest, span geometry, additivity, rate normalization & UFBoot2 self-consistency
    let mut partitioned_loci_checked = 0usize;
    let standalone_gene_mode = partitioned_opt
        .map(|p| p.unpartitioned_best_model.contains("Standalone"))
        .unwrap_or(false);
    if let Some(pr) = partitioned_opt {
        partitioned_loci_checked = pr.per_locus_models.len();
        let min_parts = if standalone_gene_mode { 1 } else { 2 };
        if pr.n_partitions < min_parts || pr.per_locus_models.len() != pr.n_partitions {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3D_PARTITION_COUNT_MISMATCH".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 3D".to_string(),
                message: format!(
                    "Partitioned ModelTest reports n_partitions={} with {} per-locus summaries (expected >= {} and exact match).",
                    pr.n_partitions,
                    pr.per_locus_models.len(),
                    min_parts
                ),
            });
        }
        if !pr.partitioned_ln_l.is_finite()
            || !pr.unpartitioned_ln_l.is_finite()
            || !pr.partitioned_bic.is_finite()
            || !pr.unpartitioned_bic.is_finite()
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3D_NON_FINITE_SUMMARY".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 3D".to_string(),
                message: "Partitioned or unpartitioned summary ln L / BIC is non-finite."
                    .to_string(),
            });
        }
        let mut weighted_rate_num = 0.0_f64;
        let mut weighted_rate_den = 0usize;
        let mut invalid_loci = 0usize;
        let mut invalid_spans = 0usize;
        let mut locus_lnl_sum = 0.0_f64;
        let mut all_loci_finite = true;
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(pr.per_locus_models.len());
        for lm in &pr.per_locus_models {
            if lm.length_bp == 0
                || lm.winning_model_code.trim().is_empty()
                || !lm.locus_ln_l.is_finite()
                || !lm.locus_bic.is_finite()
                || !lm.rcfv_locus.is_finite()
                || lm.rcfv_locus < 0.0
                || !lm.proportional_rate_r.is_finite()
                || lm.proportional_rate_r <= 0.0
            {
                invalid_loci += 1;
                all_loci_finite = false;
            } else {
                weighted_rate_num += (lm.length_bp as f64) * lm.proportional_rate_r;
                weighted_rate_den += lm.length_bp;
                locus_lnl_sum += lm.locus_ln_l;
            }
            if !standalone_gene_mode {
                let span_ok = lm.start_col_1based >= 1
                    && lm.end_col_1based >= lm.start_col_1based
                    && (lm.end_col_1based - lm.start_col_1based + 1) == lm.length_bp
                    && (report.supermatrix_aligned_cols == 0
                        || lm.end_col_1based <= report.supermatrix_aligned_cols);
                if !span_ok {
                    invalid_spans += 1;
                } else {
                    spans.push((lm.start_col_1based, lm.end_col_1based));
                }
            }
        }
        if !standalone_gene_mode {
            spans.sort_unstable();
            for w in spans.windows(2) {
                if w[1].0 <= w[0].1 {
                    invalid_spans += 1;
                }
            }
        }
        if invalid_loci > 0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3D_INVALID_LOCUS_MODEL".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 3D".to_string(),
                message: format!(
                    "{} locus partition(s) have empty model code, zero length, non-positive rate, or non-finite ln L/BIC/RCFV.",
                    invalid_loci
                ),
            });
        }
        if invalid_spans > 0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3D_PARTITION_SPAN_INVALID".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 3D".to_string(),
                message: format!(
                    "{} locus partition span violation(s) detected (out-of-bounds, length mismatch, or overlapping 1-based columns).",
                    invalid_spans
                ),
            });
        }
        if !standalone_gene_mode && all_loci_finite && !pr.per_locus_models.is_empty() && pr.partitioned_ln_l.is_finite() {
            let tol = (1e-4 * pr.partitioned_ln_l.abs()).max(0.5);
            if (locus_lnl_sum - pr.partitioned_ln_l).abs() > tol {
                issues.push(ManuscriptTableAuditIssue {
                    code: "T3D_LOCUS_LNL_SUM_DRIFT".to_string(),
                    severity: AuditSeverity::Warning,
                    table_or_gate: "Table 3D".to_string(),
                    message: format!(
                        "Sum of per-locus ln L ({:.2}) diverges from partitioned_ln_l ({:.2}; tol +/-{:.2}).",
                        locus_lnl_sum, pr.partitioned_ln_l, tol
                    ),
                });
            }
        }
        if !standalone_gene_mode {
            if let Some(best_t3a) = manifest.runie_9col_comparison_table.first() {
                if best_t3a.marginal_ln_l.is_finite()
                    && pr.partitioned_ln_l.is_finite()
                    && (best_t3a.marginal_ln_l - pr.partitioned_ln_l).abs() > 0.5
                {
                    issues.push(ManuscriptTableAuditIssue {
                        code: "T3A_T3D_LNL_MISMATCH".to_string(),
                        severity: AuditSeverity::Warning,
                        table_or_gate: "Table 3A / Table 3D Sync".to_string(),
                        message: format!(
                            "Table 3A rank-1 ln L ({:.2}) diverges from Table 3D partitioned_ln_l ({:.2}).",
                            best_t3a.marginal_ln_l, pr.partitioned_ln_l
                        ),
                    });
                }
            }
        }
        if !standalone_gene_mode && weighted_rate_den > 0 {
            let mean_rate = weighted_rate_num / (weighted_rate_den as f64);
            if (mean_rate - 1.0).abs() > 0.02 {
                issues.push(ManuscriptTableAuditIssue {
                    code: "T3D_RATE_MULTIPLIER_DRIFT".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "Table 3D".to_string(),
                    message: format!(
                        "Edge-linked proportional rate mean (sum L_p * r_p / L) is {:.4} (expected 1.0000 +/- 0.02).",
                        mean_rate
                    ),
                });
            }
        }
        if !pr.partitioned_bootstrap.estimator_self_consistent {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3D_ESTIMATOR_INCONSISTENT".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 3D / UFBoot2".to_string(),
                message: "Partitioned UFBoot2 reports estimator_self_consistent == false."
                    .to_string(),
            });
        }
        if !standalone_gene_mode
            && pr.partitioned_ln_l.is_finite()
            && pr.unpartitioned_ln_l.is_finite()
            && pr.partitioned_bic.is_finite()
            && pr.unpartitioned_bic.is_finite()
        {
            let expected_d_lnl = pr.partitioned_ln_l - pr.unpartitioned_ln_l;
            let expected_d_bic = pr.partitioned_bic - pr.unpartitioned_bic;
            if !pr.delta_ln_l_partitioned_minus_unpartitioned.is_finite()
                || (pr.delta_ln_l_partitioned_minus_unpartitioned - expected_d_lnl).abs() > 0.5
                || !pr.delta_bic_partitioned_minus_unpartitioned.is_finite()
                || (pr.delta_bic_partitioned_minus_unpartitioned - expected_d_bic).abs() > 0.5
            {
                issues.push(ManuscriptTableAuditIssue {
                    code: "T3D_DELTA_MISMATCH".to_string(),
                    severity: AuditSeverity::Warning,
                    table_or_gate: "Table 3D".to_string(),
                    message: format!(
                        "Table 3D reported deltas (dlnL={:.2}, dBIC={:.2}) diverge from partitioned - unpartitioned (dlnL={:.2}, dBIC={:.2}).",
                        pr.delta_ln_l_partitioned_minus_unpartitioned,
                        pr.delta_bic_partitioned_minus_unpartitioned,
                        expected_d_lnl,
                        expected_d_bic
                    ),
                });
            }
        }
        if pr.partitioned_bootstrap.b_replicates < 500 {
            issues.push(ManuscriptTableAuditIssue {
                code: "T3D_LOW_BOOTSTRAP_REPLICATES".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "Table 3D / UFBoot2".to_string(),
                message: format!(
                    "Partitioned UFBoot2 used B = {} replicates (< 500 recommended floor).",
                    pr.partitioned_bootstrap.b_replicates
                ),
            });
        }
        for loc in &pr.per_locus_models {
            if loc.winning_model_code.contains("+R2") {
                if let Some((r1, r2, w2)) =
                    parse_freerate_r2_summary(&loc.gamma_or_freerate_summary)
                {
                    if crate::splice_isoform_util::has_bimodal_freerate_isoform_signature(
                        r1, r2, w2,
                    ) {
                        issues.push(ManuscriptTableAuditIssue {
                            code: "T3D_BIMODAL_FREERATE_ISOFORM_ALERT".to_string(),
                            severity: AuditSeverity::Warning,
                            table_or_gate: "Table 3D / Splice-Isoform QC".to_string(),
                            message: format!(
                                "Locus '{}' ({}) shows extreme bimodal +R2 spike (r1={:.3}, r2={:.3}, w2={:.3}, r2/r1={:.1}x); inspect for mixed terminal splice isoforms.",
                                loc.locus_name,
                                loc.winning_model_code,
                                r1,
                                r2,
                                w2,
                                r2 / r1
                            ),
                        });
                    }
                }
            }
        }
    }

    // 6. Stage 4 Functional Gene Family Codon Selection Numerical Hygiene
    for fam in &report.functional_families {
        let sel = &fam.selection_result;
        let bad_sel = fam.aligned_codons == 0
            || !sel.m0_omega.is_finite()
            || sel.m0_omega < 0.0
            || !sel.m2a_omega0.is_finite()
            || sel.m2a_omega0 < 0.0
            || !sel.m2a_omega2.is_finite()
            || sel.m2a_omega2 < 0.0
            || !sel.lrt_m2a_vs_m1a_stat.is_finite()
            || sel.lrt_m2a_vs_m1a_stat < 0.0
            || !sel.lrt_m2a_vs_m1a_pvalue.is_finite()
            || !(0.0..=1.0).contains(&sel.lrt_m2a_vs_m1a_pvalue);
        if bad_sel {
            issues.push(ManuscriptTableAuditIssue {
                code: "S4_INVALID_CODON_SELECTION".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Stage 4 / Table 5".to_string(),
                message: format!(
                    "Functional family {} ({}) has zero codons or non-finite/out-of-range Goldman-Yang M0/M2a parameters.",
                    fam.family_code, fam.family_title
                ),
            });
        }
    }
    for pdb in &manifest.pdb_structures {
        let bad_pdb = pdb.num_residues == 0
            || !pdb.kabsch_rmsd_angstrom.is_finite()
            || pdb.kabsch_rmsd_angstrom < 0.0
            || !pdb.tm_score.is_finite()
            || pdb.tm_score <= 0.0
            || pdb.tm_score > 1.0 + 1e-6;
        if bad_pdb {
            issues.push(ManuscriptTableAuditIssue {
                code: "S4_INVALID_PDB_METRICS".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Stage 4 / Figure 5D PDB".to_string(),
                message: format!(
                    "PDB homology structure '{}' ({}) has zero residues, invalid Kabsch RMSD ({:.3} A), or out-of-range TM-score ({:.4}).",
                    pdb.structure_id,
                    pdb.template_pdb_code,
                    pdb.kabsch_rmsd_angstrom,
                    pdb.tm_score
                ),
            });
        }
    }

    // 7. Stage 5 Conspecific PopSet Skyline Hygiene, Convergence & Epoch HPD Integrity
    //    (no multi-species genus/order `spp.` pooling; preserve valid fungal `f. sp.` designations)
    for sky in &report.popset_skylines {
        let sp_lc = sky.species.to_ascii_lowercase();
        let sp_no_fsp = sp_lc.replace(" f. sp.", "");
        if sp_no_fsp.contains(" spp.") || sp_no_fsp.ends_with(" spp") || sp_no_fsp.contains(" sp.")
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "S5_NON_CONSPECIFIC_SKYLINE".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Stage 5 / Table 4B".to_string(),
                message: format!(
                    "Skyline cohort {} ('{}') pools non-conspecific taxa (contains 'spp.'/'sp.').",
                    sky.cohort_code, sky.species
                ),
            });
        }
        if sky.num_isolates < 30 {
            issues.push(ManuscriptTableAuditIssue {
                code: "S5_LOW_ISOLATE_COUNT".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "Stage 5 / Table 4B".to_string(),
                message: format!(
                    "Skyline cohort {} ('{}') has N = {} isolates (< 30 recommended conspecific floor).",
                    sky.cohort_code, sky.species, sky.num_isolates
                ),
            });
        }
        let bad_sky_metrics = sky.aligned_cols_bp == 0
            || !sky.tajima_d.is_finite()
            || !sky.watterson_theta.is_finite()
            || sky.watterson_theta < 0.0
            || !sky.nucleotide_diversity_pi.is_finite()
            || sky.nucleotide_diversity_pi < 0.0
            || !sky.rcfv_ry3.is_finite()
            || sky.rcfv_ry3 < 0.0
            || !sky.ess.is_finite()
            || sky.ess <= 0.0
            || !sky.rhat.is_finite()
            || sky.rhat <= 0.0;
        if bad_sky_metrics {
            issues.push(ManuscriptTableAuditIssue {
                code: "S5_INVALID_SKYLINE_METRICS".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Stage 5 / Table 4B".to_string(),
                message: format!(
                    "Skyline cohort {} ('{}') has zero alignment length or non-finite/out-of-range Tajima D / theta / pi / RCFV / ESS / R-hat.",
                    sky.cohort_code, sky.species
                ),
            });
        } else if sky.ess < 200.0 || sky.rhat > 1.05 {
            issues.push(ManuscriptTableAuditIssue {
                code: "S5_LOW_ESS_OR_HIGH_RHAT".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "Stage 5 / MCMC Convergence".to_string(),
                message: format!(
                    "Skyline cohort {} ('{}') has weak MCMC convergence (ESS = {:.1}, R-hat = {:.4}; expected ESS >= 200 and R-hat <= 1.05).",
                    sky.cohort_code, sky.species, sky.ess, sky.rhat
                ),
            });
        }
        let bad_epochs = sky
            .epochs
            .iter()
            .filter(|ep| {
                !ep.runie_ry3_ne_lo95.is_finite()
                    || !ep.runie_ry3_ne_median.is_finite()
                    || !ep.runie_ry3_ne_hi95.is_finite()
                    || ep.runie_ry3_ne_lo95 < 0.0
                    || ep.runie_ry3_ne_lo95 > ep.runie_ry3_ne_median + 1e-6
                    || ep.runie_ry3_ne_median > ep.runie_ry3_ne_hi95 + 1e-6
                    || !ep.time_start_ka.is_finite()
                    || !ep.time_end_ka.is_finite()
                    || ep.time_start_ka < 0.0
                    || ep.time_end_ka < 0.0
            })
            .count();
        if bad_epochs > 0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "S5_INVALID_EPOCH_HPD".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Stage 5 / Figure 4".to_string(),
                message: format!(
                    "Skyline cohort {} ('{}') has {} epoch(s) with non-finite/negative ages or non-monotonic Ne 95% HPD (lo95 <= median <= hi95).",
                    sky.cohort_code, sky.species, bad_epochs
                ),
            });
        }
    }

    // 7b. Stage 3 Supermatrix MCMC Diagnostics, Quartet MSC Summary & Newick Tree Integrity
    if !report.supermatrix_ess.is_finite()
        || report.supermatrix_ess <= 0.0
        || !report.supermatrix_rhat.is_finite()
        || report.supermatrix_rhat <= 0.0
    {
        issues.push(ManuscriptTableAuditIssue {
            code: "S3_INVALID_MCMC_DIAGNOSTICS".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "Stage 3 / Supermatrix MCMC".to_string(),
            message: format!(
                "Supermatrix MCMC diagnostics are non-finite or non-positive (ESS = {}, R-hat = {}).",
                report.supermatrix_ess, report.supermatrix_rhat
            ),
        });
    } else if report.supermatrix_ess < 200.0 || report.supermatrix_rhat > 1.05 {
        issues.push(ManuscriptTableAuditIssue {
            code: "S3_MCMC_LOW_CONVERGENCE".to_string(),
            severity: AuditSeverity::Warning,
            table_or_gate: "Stage 3 / Supermatrix MCMC".to_string(),
            message: format!(
                "Supermatrix MCMC convergence below recommended threshold (ESS = {:.1}, R-hat = {:.4}; expected ESS >= 200 and R-hat <= 1.05).",
                report.supermatrix_ess, report.supermatrix_rhat
            ),
        });
    }
    let msc1 = &report.msc_regime1_ry3;
    if msc1.gene_tree_count == 0
        || !msc1.normalized_quartet_score.is_finite()
        || !(0.0..=1.0).contains(&msc1.normalized_quartet_score)
        || !msc1.mean_local_posterior_pp1.is_finite()
        || !(0.0..=1.0).contains(&msc1.mean_local_posterior_pp1)
        || !is_well_formed_newick(&msc1.species_tree_newick)
    {
        issues.push(ManuscriptTableAuditIssue {
            code: "MSC_INVALID_METRICS".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "Stage 3 / Quartet MSC".to_string(),
            message: format!(
                "Regime 1 Quartet MSC summary has invalid gene_tree_count ({}), out-of-range Q ({:.4}) / LPP ({:.4}), or malformed species-tree Newick.",
                msc1.gene_tree_count,
                msc1.normalized_quartet_score,
                msc1.mean_local_posterior_pp1
            ),
        });
    }
    if !is_well_formed_newick(&report.solved_ry3_ml_newick) {
        issues.push(ManuscriptTableAuditIssue {
            code: "TREE_MALFORMED_NEWICK".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "Stage 3 / ML Phylogeny".to_string(),
            message: "report.solved_ry3_ml_newick is empty, unbalanced, or missing trailing ';'."
                .to_string(),
        });
    }
    if (!report.solved_timetree_newick.trim().is_empty() || calibrated_nodes_checked > 0)
        && !is_well_formed_newick(&report.solved_timetree_newick)
    {
        issues.push(ManuscriptTableAuditIssue {
            code: "TREE_MALFORMED_NEWICK".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "Stage 3 / Chronogram".to_string(),
            message: "report.solved_timetree_newick is empty, unbalanced, or missing trailing ';'."
                .to_string(),
        });
    }

    // 8. Table 2B ABBA-BABA Patterson's D & Z-score finiteness/range check
    for ab in &report.abba_baba_tests {
        if !ab.patterson_d_stat.is_finite()
            || ab.patterson_d_stat.abs() > 1.0 + 1e-6
            || !ab.z_score.is_finite()
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "T2B_INVALID_ABBA_BABA".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Table 2B / ABBA-BABA".to_string(),
                message: format!(
                    "ABBA-BABA quartet '{}' has out-of-range Patterson's D ({:.4}) or non-finite Z ({:.4}).",
                    ab.quartet_id, ab.patterson_d_stat, ab.z_score
                ),
            });
        }
    }

    // 9. Supermatrix coverage gate (`trees/supermatrix_coverage_summary.json`)
    if let Some(cov) = coverage_summary_opt {
        let min_req_loci: u64 = if standalone_gene_mode { 1 } else { 2 };
        if let Some(min_loci) = cov.get("coverage_gate_min_loci").and_then(|v| v.as_u64()) {
            if min_loci < min_req_loci {
                issues.push(ManuscriptTableAuditIssue {
                    code: "COV_GATE_MIN_LOCI".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "Supermatrix Gate / Supp S4".to_string(),
                    message: format!(
                        "supermatrix_coverage_summary.json reports coverage_gate_min_loci = {} (< {} mandatory distinct loci).",
                        min_loci, min_req_loci
                    ),
                });
            }
        }
        if let Some(retained) = cov.get("loci_retained").and_then(|v| v.as_u64()) {
            if retained < min_req_loci {
                issues.push(ManuscriptTableAuditIssue {
                    code: "COV_GATE_MIN_LOCI".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "Supermatrix Gate / Supp S4".to_string(),
                    message: format!(
                        "supermatrix_coverage_summary.json reports loci_retained = {} (< {} mandatory distinct loci).",
                        retained, min_req_loci
                    ),
                });
            }
        }
        if let Some(gate_pct) = cov.get("coverage_gate_pct").and_then(|v| v.as_f64()) {
            if !gate_pct.is_finite() || gate_pct <= 0.0 || gate_pct > 100.0 {
                issues.push(ManuscriptTableAuditIssue {
                    code: "COV_GATE_INVALID_PCT".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "Supermatrix Gate / Supp S4".to_string(),
                    message: format!(
                        "supermatrix_coverage_summary.json has invalid coverage_gate_pct = {:.2} (expected (0, 100]).",
                        gate_pct
                    ),
                });
            }
        }
        if let Some(n_phy) = cov.get("phylogram_gated_otus_n").and_then(|v| v.as_u64()) {
            if n_phy < 4 {
                issues.push(ManuscriptTableAuditIssue {
                    code: "COV_GATE_LOW_GATED_TAXA".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "Supermatrix Gate / Supp S4".to_string(),
                    message: format!(
                        "supermatrix_coverage_summary.json has only {} gated OTUs (< 4 minimum for phylogenetic inference).",
                        n_phy
                    ),
                });
            }
        }
    }

    // 10. Crown-clade monophyly benchmark gate (`trees/clade_recovery_summary.json`)
    let mut monophyly_clades_checked = 0usize;
    if let Some(cr) = clade_recovery_opt {
        for (tree_key, tree_label) in [("ml_ry3", "ML RY3"), ("quartet_msc", "Quartet MSC")] {
            if let Some(clades) = cr
                .get(tree_key)
                .and_then(|t| t.get("clades"))
                .and_then(|v| v.as_array())
            {
                for cl in clades {
                    let scored = cl.get("scored").and_then(|v| v.as_bool()).unwrap_or(true);
                    if !scored {
                        continue;
                    }
                    monophyly_clades_checked += 1;
                    if cl.get("recovered").and_then(|v| v.as_bool()) == Some(false) {
                        let cid = cl.get("id").and_then(|v| v.as_str()).unwrap_or("Clade");
                        let cname = cl.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        issues.push(ManuscriptTableAuditIssue {
                            code: "CLADE_MONOPHYLY_FAILED".to_string(),
                            severity: AuditSeverity::Error,
                            table_or_gate: format!("Monophyly / {}", tree_label),
                            message: format!(
                                "Benchmark clade {} ('{}') failed monophyly recovery on {} tree.",
                                cid, cname, tree_label
                            ),
                        });
                    }
                }
            }
        }
    }

    // 11. Registered Figure Uniqueness & Stage 3C Figure 7 >= 3 distinguishable haplotype cluster gate
    let mut haplotype_figures_checked = 0usize;
    let mut seen_figure_ids = std::collections::HashSet::with_capacity(manifest.figures.len());
    for fig in &manifest.figures {
        let fid = fig.figure_id.trim();
        if fid.is_empty() || !seen_figure_ids.insert(fid.to_string()) {
            issues.push(ManuscriptTableAuditIssue {
                code: "ART_DUPLICATE_FIGURE_ID".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Staged Figures".to_string(),
                message: format!(
                    "manifest.figures contains empty or duplicate figure_id '{}'.",
                    fig.figure_id
                ),
            });
        }
        let is_fig7 = fig.data_mapping_kind == "TcsMsnHaplotypeCluster"
            || fig.figure_id == "fig-7a"
            || fig.figure_id == "fig-7b";
        if !is_fig7 {
            continue;
        }
        haplotype_figures_checked += 1;
        if let Some(k) = parse_caption_cluster_count(&fig.caption_summary) {
            if k < 3 {
                issues.push(ManuscriptTableAuditIssue {
                    code: "FIG7_BELOW_THREE_CLUSTERS".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "Stage 3C / Figure 7".to_string(),
                    message: format!(
                        "Haplotype network figure '{}' reports only {} cluster(s) (< 3 required for Figure 7 rendering).",
                        fig.figure_id, k
                    ),
                });
            }
        }
    }

    let error_count = issues
        .iter()
        .filter(|i| i.severity == AuditSeverity::Error)
        .count();
    let warning_count = issues
        .iter()
        .filter(|i| i.severity == AuditSeverity::Warning)
        .count();

    ManuscriptTableAuditReport {
        passed: error_count == 0,
        error_count,
        warning_count,
        calibrated_nodes_checked,
        anch_placeholders_found,
        partitioned_loci_checked,
        monophyly_clades_checked,
        haplotype_figures_checked,
        issues,
    }
}

/// Parses a `+R2` FreeRate summary string such as `"R2 (r1=0.131, w1=0.890; r2=8.035)"`
/// into `(r1, r2, w2)` where `w2 = 1.0 - w1`.
fn parse_freerate_r2_summary(s: &str) -> Option<(f64, f64, f64)> {
    let extract = |key: &str| -> Option<f64> {
        let idx = s.find(key)?;
        let rest = &s[idx + key.len()..];
        let end = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' || c == 'E' || c == '+'))
            .unwrap_or(rest.len());
        rest[..end].parse::<f64>().ok()
    };
    let r1 = extract("r1=")?;
    let w1 = extract("w1=")?;
    let r2 = extract("r2=")?;
    let w2 = extract("w2=").unwrap_or_else(|| (1.0 - w1).clamp(0.0, 1.0));
    Some((r1, r2, w2))
}

fn audit_per_gene_clock_report(run_dir: &Path, issues: &mut Vec<ManuscriptTableAuditIssue>) {
    let path = run_dir.join("trees").join("per_gene_clock_incongruence.json");
    if !path.is_file() {
        return;
    }
    let Some(gc) = crate::gene_clock_incongruence::load_per_gene_clock_report(run_dir) else {
        issues.push(ManuscriptTableAuditIssue {
            code: "FIG8_CORRUPT_REPORT".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "Figure 8 / Table 3E".to_string(),
            message: "trees/per_gene_clock_incongruence.json exists on disk but failed to parse."
                .to_string(),
        });
        return;
    };
    for g in &gc.genes {
        let bad = !g.clock_rate_subs_per_myr.is_finite()
            || g.clock_rate_subs_per_myr <= 0.0
            || !g.normalized_rf.is_finite()
            || !(0.0..=1.0).contains(&g.normalized_rf)
            || !g.r2t_cv.is_finite()
            || g.r2t_cv < 0.0;
        if bad {
            issues.push(ManuscriptTableAuditIssue {
                code: "FIG8_INVALID_CLOCK_METRIC".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "Figure 8 / Table 3E".to_string(),
                message: format!(
                    "Per-gene clock record '{}' has invalid clock_rate ({:.4e}), nRF ({:.4}), or r2t_cv ({:.4}).",
                    g.display_label, g.clock_rate_subs_per_myr, g.normalized_rf, g.r2t_cv
                ),
            });
        }
        if !g.splice_isoform_alerts.is_empty() {
            issues.push(ManuscriptTableAuditIssue {
                code: "FIG8_SPLICE_ISOFORM_ALERT".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "Figure 8 / Table 3E Splice-Isoform QC".to_string(),
                message: format!(
                    "Per-gene clock locus '{}' carries {} terminal splice-isoform alert(s) (e.g., {}).",
                    g.display_label,
                    g.splice_isoform_alerts.len(),
                    g.splice_isoform_alerts[0]
                ),
            });
        }
    }
}

/// Pre-flight structural & biological hygiene validator for declarative study configs
/// (`crvscience-labs/benchmarks/studies/*.json`) used by `bio-suite-supervisor audit`.
pub fn audit_declarative_study_config(
    cfg: &crate::supermatrix_audit_util::DeclarativeStudyConfig,
) -> ManuscriptTableAuditReport {
    audit_declarative_study_config_with_workspace(cfg, None)
}

/// Extended declarative study-config validator that optionally resolves `benchmark_design_path`
/// against `workspace_root_opt`, verifies `CladeBenchmark` JSON parsing, and confirms that
/// `scored_clades` families match declared `species_slots` families.
pub fn audit_declarative_study_config_with_workspace(
    cfg: &crate::supermatrix_audit_util::DeclarativeStudyConfig,
    workspace_root_opt: Option<&Path>,
) -> ManuscriptTableAuditReport {
    let mut issues: Vec<ManuscriptTableAuditIssue> = Vec::new();

    for (field, val) in [
        ("study_slug", cfg.study_slug.as_str()),
        ("run_id", cfg.run_id.as_str()),
        ("preprint_slug", cfg.preprint_slug.as_str()),
        ("discovery_slug", cfg.discovery_slug.as_str()),
    ] {
        if val.trim().is_empty() {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_EMPTY_IDENTIFIER".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig".to_string(),
                message: format!("Required identifier '{}' is empty.", field),
            });
        }
    }
    for (field, val) in [
        ("preprint_slug", cfg.preprint_slug.as_str()),
        ("discovery_slug", cfg.discovery_slug.as_str()),
    ] {
        if !val.trim().is_empty() && !is_valid_url_slug(val) {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_SLUG_FORMAT".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig".to_string(),
                message: format!(
                    "Slug '{}' value '{}' must use lowercase ASCII [a-z0-9-] without leading/trailing/double hyphens.",
                    field, val
                ),
            });
        }
    }

    if !matches!(cfg.genetic_code_table, 1 | 2 | 5 | 11) {
        issues.push(ManuscriptTableAuditIssue {
            code: "CFG_INVALID_GENETIC_CODE".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "StudyConfig".to_string(),
            message: format!(
                "Unsupported genetic_code_table {} (expected one of 1, 2, 5, 11).",
                cfg.genetic_code_table
            ),
        });
    }

    if let Some(floor) = cfg.coverage_gate_floor_ratio {
        if !floor.is_finite() || floor <= 0.0 || floor > 1.0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_COVERAGE_GATE".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig".to_string(),
                message: format!(
                    "coverage_gate_floor_ratio = {} must be finite in (0.0, 1.0].",
                    floor
                ),
            });
        }
    }

    if cfg.pdb_template.pdb_id.trim().is_empty() || cfg.pdb_template.gene_symbol.trim().is_empty() {
        issues.push(ManuscriptTableAuditIssue {
            code: "CFG_INVALID_PDB_TEMPLATE".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "StudyConfig / Stage 4 PDB".to_string(),
            message: format!(
                "pdb_template must declare non-empty pdb_id ('{}') and gene_symbol ('{}').",
                cfg.pdb_template.pdb_id, cfg.pdb_template.gene_symbol
            ),
        });
    }

    let mut slot_tips = std::collections::HashSet::with_capacity(cfg.species_slots.len() * 2);
    let mut slot_families = std::collections::HashSet::with_capacity(cfg.species_slots.len());
    let mut genome_accession_slots = 0usize;
    if cfg.species_slots.is_empty() {
        issues.push(ManuscriptTableAuditIssue {
            code: "CFG_EMPTY_OR_DUPLICATE_SLOTS".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "StudyConfig".to_string(),
            message: "species_slots is empty.".to_string(),
        });
    } else {
        if cfg.species_slots.len() < 14 {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_LOW_TAXON_COUNT".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "StudyConfig".to_string(),
                message: format!(
                    "species_slots has only {} taxa (< 14 recommended phylogenomic minimum).",
                    cfg.species_slots.len()
                ),
            });
        }
        let mut seen_norm_tips = std::collections::HashSet::with_capacity(cfg.species_slots.len());
        for sl in &cfg.species_slots {
            let norm = sl.tip_code.trim().replace(':', "_");
            if norm.is_empty() || !seen_norm_tips.insert(norm.clone()) {
                issues.push(ManuscriptTableAuditIssue {
                    code: "CFG_EMPTY_OR_DUPLICATE_SLOTS".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "StudyConfig".to_string(),
                    message: format!(
                        "species_slots has empty or duplicate tip_code '{}'.",
                        sl.tip_code
                    ),
                });
            } else {
                slot_tips.insert(sl.tip_code.trim().to_string());
                slot_tips.insert(norm);
            }
            let fam = sl.family.trim();
            if !fam.is_empty() {
                slot_families.insert(fam.to_string());
            }
            if sl
                .genome_accession
                .as_deref()
                .is_some_and(|g| !g.trim().is_empty())
            {
                genome_accession_slots += 1;
            }
        }
    }

    if cfg.enable_genome_cds_extraction {
        let has_ref_sp = cfg
            .reference_protein_species
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        if !has_ref_sp {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_GENOME_CDS_CONFIG_INCOMPLETE".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Genome CDS".to_string(),
                message: format!(
                    "enable_genome_cds_extraction=true requires non-empty reference_protein_species (present={}, pinned_genome_slots={}).",
                    has_ref_sp, genome_accession_slots
                ),
            });
        } else if genome_accession_slots == 0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_GENOME_CDS_DYNAMIC_DISCOVERY".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "StudyConfig / Genome CDS".to_string(),
                message: "enable_genome_cds_extraction=true with 0 pinned species_slots genome_accession; assemblies will be resolved dynamically via NCBI Entrez db=assembly.".to_string(),
            });
        }
    }

    let mut seen_loci = std::collections::HashSet::with_capacity(cfg.locus_defs.len());
    let min_cfg_loci = if cfg.forbid_composite_otus || cfg.standalone_gene_panels.len() >= 2 {
        1
    } else {
        2
    };
    if cfg.locus_defs.len() < min_cfg_loci {
        issues.push(ManuscriptTableAuditIssue {
            code: "CFG_INSUFFICIENT_LOCI".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "StudyConfig".to_string(),
            message: format!(
                "locus_defs declares {} locus/loci (minimum {} required for study mode).",
                cfg.locus_defs.len(),
                min_cfg_loci
            ),
        });
    }
    for ld in &cfg.locus_defs {
        let key = ld.canonical.trim().to_ascii_lowercase();
        if key.is_empty() || !seen_loci.insert(key) {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_DUPLICATE_OR_EMPTY_LOCUS".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig".to_string(),
                message: format!(
                    "locus_defs has empty or duplicate canonical locus '{}'.",
                    ld.canonical
                ),
            });
        }
        if ld.min_bp == 0 || ld.min_bp > ld.max_bp {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_LOCUS_BOUNDS".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Loci".to_string(),
                message: format!(
                    "Locus '{}' has invalid length bounds [min_bp={}, max_bp={}] (expected 0 < min_bp <= max_bp).",
                    ld.canonical, ld.min_bp, ld.max_bp
                ),
            });
        }
    }

    let mut seen_cal_ids = std::collections::HashSet::with_capacity(cfg.calibrated_nodes.len());
    for cn in &cfg.calibrated_nodes {
        let nid = cn.node_id.trim();
        if nid.is_empty() || !seen_cal_ids.insert(nid.to_string()) {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_DUPLICATE_OR_EMPTY_NODE_ID".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Calibrations".to_string(),
                message: format!(
                    "calibrated_nodes has empty or duplicate node_id '{}'.",
                    cn.node_id
                ),
            });
        }
        if !cn.ci_min_ma.is_finite()
            || !cn.ci_max_ma.is_finite()
            || cn.ci_min_ma < 0.0
            || !(cn.ci_min_ma < cn.ci_max_ma)
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_CALIBRATION_BOUNDS".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Calibrations".to_string(),
                message: format!(
                    "{} has invalid calibration bounds [{}, {}] Ma (expected 0 <= ci_min < ci_max).",
                    cn.node_id, cn.ci_min_ma, cn.ci_max_ma
                ),
            });
        } else if !cn.target_age_ma.is_finite()
            || !(cn.ci_min_ma < cn.target_age_ma && cn.target_age_ma < cn.ci_max_ma)
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_TARGET_OUTSIDE_BOUNDS".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "StudyConfig / Calibrations".to_string(),
                message: format!(
                    "{} target_age_ma ({:.2} Ma) falls outside strict interior of [{:.2}, {:.2}] Ma.",
                    cn.node_id, cn.target_age_ma, cn.ci_min_ma, cn.ci_max_ma
                ),
            });
        }
    }

    let mut seen_abba_ids = std::collections::HashSet::with_capacity(cfg.abba_baba_contrasts.len());
    for ab in &cfg.abba_baba_contrasts {
        let qid = ab.quartet_id.trim();
        if qid.is_empty() || !seen_abba_ids.insert(qid.to_string()) {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_ABBA_QUARTET".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / ABBA-BABA".to_string(),
                message: format!(
                    "abba_baba_contrasts has empty or duplicate quartet_id '{}'.",
                    ab.quartet_id
                ),
            });
        }
        let norm_tips = [
            ab.p1_tip.trim().replace(':', "_"),
            ab.p2_tip.trim().replace(':', "_"),
            ab.p3_tip.trim().replace(':', "_"),
            ab.outgroup_tip.trim().replace(':', "_"),
        ];
        let distinct_tips: std::collections::HashSet<&str> =
            norm_tips.iter().map(|s| s.as_str()).collect();
        if distinct_tips.len() < 4 {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_DUPLICATE_ABBA_TIPS".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "StudyConfig / ABBA-BABA".to_string(),
                message: format!(
                    "{} reuses a tip across (P1={}, P2={}, P3={}, O={}); degenerate quartet yields D=0.",
                    ab.quartet_id, ab.p1_tip, ab.p2_tip, ab.p3_tip, ab.outgroup_tip
                ),
            });
        }
        if !slot_tips.is_empty() {
            for (role, tip) in [
                ("p1_tip", ab.p1_tip.as_str()),
                ("p2_tip", ab.p2_tip.as_str()),
                ("p3_tip", ab.p3_tip.as_str()),
                ("outgroup_tip", ab.outgroup_tip.as_str()),
            ] {
                let norm = tip.trim().replace(':', "_");
                if !slot_tips.contains(tip.trim()) && !slot_tips.contains(&norm) {
                    issues.push(ManuscriptTableAuditIssue {
                        code: "CFG_UNKNOWN_ABBA_TIP".to_string(),
                        severity: AuditSeverity::Error,
                        table_or_gate: "StudyConfig / ABBA-BABA".to_string(),
                        message: format!(
                            "{} {} '{}' does not match any declared species_slots tip_code.",
                            ab.quartet_id, role, tip
                        ),
                    });
                }
            }
        }
    }

    let mut monophyly_clades_checked = 0usize;
    if cfg.benchmark_design_path.trim().is_empty() {
        issues.push(ManuscriptTableAuditIssue {
            code: "CFG_EMPTY_BENCHMARK_PATH".to_string(),
            severity: AuditSeverity::Error,
            table_or_gate: "StudyConfig".to_string(),
            message: "benchmark_design_path is empty.".to_string(),
        });
    } else if let Some(ws_root) = workspace_root_opt {
        if let Some(resolved_bench) =
            resolve_benchmark_design_path(&cfg.benchmark_design_path, ws_root)
        {
            match crate::seqnet_runie::CladeBenchmark::load(&resolved_bench) {
                Ok(bench) => {
                    monophyly_clades_checked = bench.scored_clades.len();
                    if !slot_families.is_empty() && !bench.scored_clades.is_empty() {
                        let mut missing_fams: Vec<String> = Vec::new();
                        for cl in &bench.scored_clades {
                            for fam in &cl.families {
                                if !slot_families.contains(fam.trim())
                                    && !missing_fams.iter().any(|m| m == fam)
                                {
                                    missing_fams.push(fam.clone());
                                }
                            }
                        }
                        if !missing_fams.is_empty() {
                            issues.push(ManuscriptTableAuditIssue {
                                code: "CFG_UNMATCHED_BENCHMARK_FAMILIES".to_string(),
                                severity: AuditSeverity::Error,
                                table_or_gate: "StudyConfig / Benchmark".to_string(),
                                message: format!(
                                    "Benchmark '{}' references {} scored_clades family/families absent from species_slots: {}.",
                                    bench.benchmark_id,
                                    missing_fams.len(),
                                    missing_fams.join(", ")
                                ),
                            });
                        }
                    }
                }
                Err(e) => {
                    issues.push(ManuscriptTableAuditIssue {
                        code: "CFG_INVALID_BENCHMARK_JSON".to_string(),
                        severity: AuditSeverity::Error,
                        table_or_gate: "StudyConfig / Benchmark".to_string(),
                        message: format!(
                            "Failed to parse benchmark_design_path '{}': {}",
                            cfg.benchmark_design_path,
                            crate::privacy::redact_telemetry_line(&e)
                        ),
                    });
                }
            }
        } else {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_MISSING_BENCHMARK_FILE".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Benchmark".to_string(),
                message: format!(
                    "benchmark_design_path '{}' could not be resolved under workspace root.",
                    cfg.benchmark_design_path
                ),
            });
        }
    }

    if !slot_tips.is_empty() {
        for cn in &cfg.calibrated_nodes {
            if !cn.tip_prefixes.is_empty() {
                let any_match = slot_tips.iter().any(|t| {
                    cn.tip_prefixes.iter().any(|p| {
                        let pn = p.trim().replace(':', "_");
                        !pn.is_empty() && (t.starts_with(p.trim()) || t.starts_with(&pn))
                    })
                });
                if !any_match {
                    issues.push(ManuscriptTableAuditIssue {
                        code: "CFG_UNMATCHED_CALIBRATION_PREFIX".to_string(),
                        severity: AuditSeverity::Error,
                        table_or_gate: "StudyConfig / Calibrations".to_string(),
                        message: format!(
                            "{} tip_prefixes {:?} do not match any declared species_slots tip_code.",
                            cn.node_id, cn.tip_prefixes
                        ),
                    });
                }
            }
        }
    }

    let mut seen_hap_panels = std::collections::HashSet::with_capacity(cfg.haplotype_panels.len());
    for hp in &cfg.haplotype_panels {
        let pid = hp.panel_id.trim();
        if pid.is_empty() || !seen_hap_panels.insert(pid.to_string()) {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_DUPLICATE_OR_EMPTY_HAP_PANEL".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Figure 7".to_string(),
                message: format!(
                    "haplotype_panels has empty or duplicate panel_id '{}'.",
                    hp.panel_id
                ),
            });
        }
        if !hp.min_occ.is_finite() || hp.min_occ <= 0.0 || hp.min_occ > 1.0 {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_HAP_MIN_OCC".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Figure 7".to_string(),
                message: format!(
                    "Haplotype panel '{}' has invalid min_occ = {} (expected finite in (0.0, 1.0]).",
                    hp.panel_id, hp.min_occ
                ),
            });
        }
        let bad_hap_queries = hp
            .queries
            .iter()
            .filter(|q| {
                q.cache_key.trim().is_empty()
                    || q.query.trim().is_empty()
                    || q.min_bp == 0
                    || q.min_bp > q.max_bp
            })
            .count();
        if hp.fasta_filename.trim().is_empty()
            || hp.max_records == Some(0)
            || hp.max_step_threshold == Some(0)
            || bad_hap_queries > 0
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_HAP_PANEL_SPEC".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Figure 7".to_string(),
                message: format!(
                    "Haplotype panel '{}' has empty fasta_filename, zero max_records/max_step_threshold, or {} invalid Entrez query bound(s).",
                    hp.panel_id, bad_hap_queries
                ),
            });
        }
        for &cidx in &hp.cohort_indices {
            if cidx >= cfg.skyline_cohorts.len() {
                issues.push(ManuscriptTableAuditIssue {
                    code: "CFG_HAP_COHORT_OUT_OF_BOUNDS".to_string(),
                    severity: AuditSeverity::Error,
                    table_or_gate: "StudyConfig / Figure 7".to_string(),
                    message: format!(
                        "Haplotype panel '{}' references skyline cohort index {} (skyline_cohorts.len() = {}).",
                        hp.panel_id,
                        cidx,
                        cfg.skyline_cohorts.len()
                    ),
                });
            }
        }
    }

    for ep in &cfg.skyline_epochs {
        if !ep.age_min_ka.is_finite()
            || !ep.age_max_ka.is_finite()
            || ep.age_min_ka < 0.0
            || !(ep.age_max_ka > ep.age_min_ka)
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_SKYLINE_EPOCH".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Skylines".to_string(),
                message: format!(
                    "Skyline epoch '{}' has invalid interval [{}, {}] ka (expected 0 <= age_min_ka < age_max_ka).",
                    ep.label, ep.age_min_ka, ep.age_max_ka
                ),
            });
        }
    }

    let mut seen_sky_codes = std::collections::HashSet::with_capacity(cfg.skyline_cohorts.len());
    for sc in &cfg.skyline_cohorts {
        let cid = sc.cohort_code.trim();
        if cid.is_empty() || !seen_sky_codes.insert(cid.to_string()) || sc.query.trim().is_empty() {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_DUPLICATE_OR_EMPTY_SKYLINE_COHORT".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Skylines".to_string(),
                message: format!(
                    "Skyline cohort '{}' has empty/duplicate cohort_code or empty Entrez query.",
                    sc.cohort_code
                ),
            });
        }
        let q_lc = sc.query.to_ascii_lowercase();
        if q_lc.contains(" spp.") || q_lc.contains(" spp[") {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_NON_CONSPECIFIC_QUERY".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "StudyConfig / Skylines".to_string(),
                message: format!(
                    "Skyline cohort {} query may pool non-conspecific taxa ('spp.').",
                    sc.cohort_code
                ),
            });
        }
        if !sc.ploidy_scalar.is_finite()
            || sc.ploidy_scalar <= 0.0
            || !sc.mu_rate.is_finite()
            || sc.mu_rate <= 0.0
            || sc.min_bp == 0
            || sc.min_bp > sc.max_bp
        {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_SKYLINE_PARAMS".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Skylines".to_string(),
                message: format!(
                    "Skyline cohort {} has invalid ploidy ({}), mu_rate ({}), or length bounds [{}, {}].",
                    sc.cohort_code, sc.ploidy_scalar, sc.mu_rate, sc.min_bp, sc.max_bp
                ),
            });
        }
    }

    for (r_idx, rf) in cfg.references.iter().enumerate() {
        let url_t = rf.url.trim();
        let valid_url = url_t.starts_with("https://") || url_t.starts_with("http://");
        if rf.text.trim().is_empty() || !valid_url {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_INVALID_REFERENCE_URL".to_string(),
                severity: AuditSeverity::Warning,
                table_or_gate: "StudyConfig / References".to_string(),
                message: format!(
                    "Reference #{} has empty citation text or non-HTTP(S) outbound URL '{}'.",
                    r_idx + 1,
                    rf.url
                ),
            });
        }
    }

    let mut seen_fam_codes =
        std::collections::HashSet::with_capacity(cfg.functional_families.len());
    for ff in &cfg.functional_families {
        let fc = ff.family_code.trim();
        if fc.is_empty() || !seen_fam_codes.insert(fc.to_string()) {
            issues.push(ManuscriptTableAuditIssue {
                code: "CFG_DUPLICATE_OR_EMPTY_FAMILY".to_string(),
                severity: AuditSeverity::Error,
                table_or_gate: "StudyConfig / Stage 4".to_string(),
                message: format!(
                    "functional_families has empty or duplicate family_code '{}'.",
                    ff.family_code
                ),
            });
        }
    }

    let error_count = issues
        .iter()
        .filter(|i| i.severity == AuditSeverity::Error)
        .count();
    let warning_count = issues
        .iter()
        .filter(|i| i.severity == AuditSeverity::Warning)
        .count();

    ManuscriptTableAuditReport {
        passed: error_count == 0,
        error_count,
        warning_count,
        calibrated_nodes_checked: cfg.calibrated_nodes.len(),
        anch_placeholders_found: 0,
        partitioned_loci_checked: cfg.locus_defs.len(),
        monophyly_clades_checked,
        haplotype_figures_checked: cfg.haplotype_panels.len(),
        issues,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coalescent::CoalescentEngineRunResult;
    use crate::mcmc_skyline::CombinatorialSweepChain;
    use crate::supervisor::{
        ModelDesignMode, RunieComparisonRow, SupervisedCalibratedNode, SupervisedSequenceRecord,
        SupervisorEscalationStatus, SupervisorRunManifest,
    };
    use crate::supervisor_study::{DetailedPopsetSkyline, MultiCompartmentStudyReport};

    fn make_minimal_msc() -> CoalescentEngineRunResult {
        CoalescentEngineRunResult {
            engine_name: "Native".to_string(),
            engine_mode: "Exact".to_string(),
            taxa_count: 4,
            gene_tree_count: 10,
            total_quartets_evaluated: 10,
            satisfied_quartet_score: 9,
            normalized_quartet_score: 0.9,
            mean_local_posterior_pp1: 0.99,
            mean_branch_length_cu: 1.2,
            wall_clock_ms: 1.0,
            species_tree_newick: "((A:1,B:1):1,(C:1,D:1):1);".to_string(),
            focal_branches: Vec::new(),
        }
    }

    fn make_clean_fixtures() -> (MultiCompartmentStudyReport, SupervisorRunManifest) {
        let report = MultiCompartmentStudyReport {
            study_id: "TEST-STUDY".to_string(),
            validation_set_id: "VAL-TEST".to_string(),
            run_id: "run-test".to_string(),
            total_records_on_disk: 64,
            quarantined_records_on_disk: 0,
            total_raw_bp_on_disk: 100_000,
            mito_aligned_cols: 15_000,
            nuclear_aligned_cols: 5_000,
            supermatrix_aligned_cols: 20_000,
            distinct_patterns_ry3: 4_000,
            parsimony_informative_ry3: 2_500,
            rcfv_ry3: 0.015,
            rcfv_codon12: 0.025,
            rcfv_unrec4: 0.045,
            rcfv_raw0: 0.085,
            stage_fetch_audit_ms: 10,
            stage_msa_ms: 20,
            stage_modeltest_ms: 30,
            stage_ml_ufboot_ms: 40,
            stage_quartet_msc_ms: 50,
            stage_codon_dnds_ms: 60,
            stage_supermatrix_mcmc_ms: 70,
            stage_popsets_mcmc_ms: 80,
            total_wall_clock_ms: 360,
            regime1_ry3_marginal_ln_l: -10_000.0,
            regime1_ry3_post_mean_ln_l: -9_995.0,
            regime2_codon12_marginal_ln_l: -10_200.0,
            regime3_unrec4_marginal_ln_l: -10_500.0,
            regime4_raw0_marginal_ln_l: -11_000.0,
            supermatrix_ess: 800.0,
            supermatrix_rhat: 1.001,
            solved_ry3_ml_newick: "((A:0.1,B:0.1):0.2,(C:0.1,D:0.1):0.2);".to_string(),
            solved_timetree_newick: "((A:10.0,B:10.0):20.0,(C:10.0,D:10.0):20.0);".to_string(),
            msc_regime1_ry3: make_minimal_msc(),
            msc_regime2_codon12: make_minimal_msc(),
            msc_regime3_unrec4: make_minimal_msc(),
            msc_regime4_raw0: make_minimal_msc(),
            abba_baba_tests: Vec::new(),
            calibrated_nodes: vec![
                SupervisedCalibratedNode {
                    node_id: "Node I".to_string(),
                    clade_name: "Crown Clade Alpha".to_string(),
                    sector_code: "[A]".to_string(),
                    fossil_or_biogeo_anchor: "Fossil Anchor A".to_string(),
                    age_ma: 120.5,
                    ci_min_ma: 105.2,
                    ci_max_ma: 136.8,
                    ufboot_pct: 99.4,
                    quartet_q1: 0.842,
                    quartet_q2: 0.081,
                    quartet_q3: 0.077,
                    quartet_lpp: 0.9985,
                    coalescent_units_cu: 2.15,
                    trophic_guild: "Autotroph".to_string(),
                    key_enzymes_or_loci: "COX1, RPB1, RPB2".to_string(),
                    ecosystem_role: "Primary producer".to_string(),
                },
                SupervisedCalibratedNode {
                    node_id: "Node II".to_string(),
                    clade_name: "Crown Clade Beta".to_string(),
                    sector_code: "[B]".to_string(),
                    fossil_or_biogeo_anchor: "Fossil Anchor B".to_string(),
                    age_ma: 65.0,
                    ci_min_ma: 58.1,
                    ci_max_ma: 72.4,
                    ufboot_pct: 96.2,
                    quartet_q1: 0.710,
                    quartet_q2: 0.145,
                    quartet_q3: 0.145,
                    quartet_lpp: 0.9840,
                    coalescent_units_cu: 1.42,
                    trophic_guild: "Heterotroph".to_string(),
                    key_enzymes_or_loci: "EF1A, HSP90".to_string(),
                    ecosystem_role: "Consumer".to_string(),
                },
            ],
            combinatorial_sweep_32_chains: vec![
                CombinatorialSweepChain {
                    regime_id: "R1-Partitioned".to_string(),
                    chain_rank_in_regime: 1,
                    global_rank: 1,
                    tool_chain_summary: "MAFFT -> Partitioned-GTR+G4".to_string(),
                    model_name: "GTR+G4".to_string(),
                    k_free_params: 140,
                    marginal_ln_l: -10_000.0,
                    delta_ln_l_vs_best: 0.0,
                    aic: 20_280.0,
                    bic: 21_386.0,
                    rcfv: 0.015,
                    bootstrap_support_pct: 99.4,
                    posterior_prob: 0.85,
                    msa_time_ms: 10,
                    modeltest_time_ms: 10,
                    tree_mcmc_time_ms: 10,
                    total_cpu_time_ms: 30,
                },
                CombinatorialSweepChain {
                    regime_id: "R2-Unpartitioned".to_string(),
                    chain_rank_in_regime: 1,
                    global_rank: 2,
                    tool_chain_summary: "MAFFT -> GTR+G4".to_string(),
                    model_name: "GTR+G4".to_string(),
                    k_free_params: 120,
                    marginal_ln_l: -10_050.0,
                    delta_ln_l_vs_best: -50.0,
                    aic: 20_340.0,
                    bic: 21_288.0,
                    rcfv: 0.032,
                    bootstrap_support_pct: 94.0,
                    posterior_prob: 0.15,
                    msa_time_ms: 10,
                    modeltest_time_ms: 10,
                    tree_mcmc_time_ms: 10,
                    total_cpu_time_ms: 30,
                },
            ],
            functional_families: Vec::new(),
            popset_skylines: vec![DetailedPopsetSkyline {
                cohort_code: "COH-01".to_string(),
                axis_group: "Axis A".to_string(),
                cohort_source_id: "POPSET-1".to_string(),
                species: "Apis mellifera".to_string(),
                clade_lineage: "Apidae".to_string(),
                region_label: "Global".to_string(),
                locus_name: "COX1".to_string(),
                ploidy_scalar: 0.25,
                evolutionary_context: "Pollinator".to_string(),
                num_isolates: 48,
                raw_bp: 31_000,
                aligned_cols_bp: 658,
                distinct_patterns_ry3: 90,
                parsimony_informative_ry3: 45,
                rcfv_ry3: 0.012,
                rcfv_codon12: 0.015,
                rcfv_unrecoded: 0.022,
                rcfv_raw0: 0.031,
                tajima_d: -1.12,
                watterson_theta: 0.014,
                nucleotide_diversity_pi: 0.009,
                runie_ry3_marginal_ln_l: -1_500.0,
                runie_ry3_post_mean_ln_l: -1_495.0,
                codon12_ln_l: -1_520.0,
                unrec4_ln_l: -1_540.0,
                raw0_ln_l: -1_600.0,
                ess: 600.0,
                rhat: 1.002,
                msa_cpu_ms: 5,
                tree_mcmc_cpu_ms: 15,
                total_cpu_ms: 20,
                epochs: Vec::new(),
                isolates: Vec::new(),
            }],
        };

        let manifest = SupervisorRunManifest {
            run_id: "run-test".to_string(),
            study_title: "Test Study".to_string(),
            study_subtitle: "Test Subtitle".to_string(),
            taxonomic_scope: "Metazoa".to_string(),
            created_timestamp_utc: "2026-12-02T00:00:00Z".to_string(),
            model_design: ModelDesignMode::BioSuiteNativeOnly,
            model_design_label: "100% Native Rust".to_string(),
            input_source_summary: "NCBI RefSeq".to_string(),
            rayon_worker_threads: 4,
            escalation_status: SupervisorEscalationStatus::AutonomousResolved,
            autonomous_resolution_rate_pct: 100.0,
            total_wall_clock_ms: 360,
            stage_fetch_audit_ms: 10,
            stage_msa_ms: 20,
            stage_runie_phylo_ms: 90,
            stage_skyline_pdb_ms: 140,
            stage_haplotype_clusters_ms: 10,
            stage_figures_tex_ms: 90,
            initial_requested_count: 64,
            final_cleaned_cohort_count: 64,
            zero_beaker_control_count: 1,
            total_raw_bp_cleaned: 100_000,
            sequences: vec![SupervisedSequenceRecord {
                tip_code: "TIP01".to_string(),
                sector_code: "[A]".to_string(),
                accession: "NC_001566.1".to_string(),
                organism: "Apis mellifera".to_string(),
                clade_group: "Apidae".to_string(),
                locus: "COX1".to_string(),
                source_origin: "LocalCache".to_string(),
                raw_length_bp: 1545,
                gc_percent: 32.1,
                sha256_prefix: "abcdef012345".to_string(),
                detected_biotype: "CDS".to_string(),
                strand_orientation: '+',
                pct_identity_vs_centroid: 96.5,
                query_coverage_pct: 100.0,
                super_blast_bit_score: 1200.0,
                super_blast_e_value: 0.0,
                nearest_neighbor_accession: "NC_001566.1".to_string(),
                nearest_neighbor_taxon: "Apis mellifera".to_string(),
                nearest_neighbor_identity_pct: 100.0,
                internal_stop_codons: 0,
                chimera_5p_3p_delta_pct: 0.2,
                adna_terminal_masked_sites: 0,
                audit_verdict: "PASS_DIRECT".to_string(),
                included_in_cleaned_cohort: true,
                included_in_zero_beaker_control: false,
                replacement_for_accession: None,
                cleaned_sequence: "ATG".to_string(),
            }],
            ncbi_flagged_anomalies: Vec::new(),
            loop_back_iterations: Vec::new(),
            native_mafft_aligned_cols_l: 20_000,
            native_gotoh_aligned_cols_l: 20_000,
            external_mafft_aligned_cols_l: 20_000,
            distinct_site_patterns: 4_000,
            parsimony_informative_sites: 2_500,
            rcfv_4state_unrecoded: 0.045,
            rcfv_ry3_cleaned: 0.015,
            rcfv_dayhoff6_codon12: 0.025,
            rcfv_zero_beaker_raw: 0.085,
            k2p_native_vs_external_r: 0.999,
            aligned_fasta_rel_path: "aligned.fasta".to_string(),
            runie_9col_comparison_table: vec![RunieComparisonRow {
                rank_label: "1st (Best)".to_string(),
                tool_chain: "partitioned_modeltest -> ufboot2".to_string(),
                model_summary: "Partitioned GTR+G4".to_string(),
                marginal_ln_l: -10_000.0,
                delta_ln_l_vs_best: 0.0,
                rcfv: 0.015,
                runie_bootstrap: "99.4%".to_string(),
                posterior_z: 8.5,
                cpu_time_summary: "1.2 s".to_string(),
            }],
            combinatorial_32chain_sweep: Vec::new(),
            solved_newick_topology: "((A:0.1,B:0.1):0.2,(C:0.1,D:0.1):0.2);".to_string(),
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

        (report, manifest)
    }

    fn make_clean_partitioned_result(
    ) -> crate::partitioned_modeltest::PartitionedSupermatrixMlResult {
        use crate::partitioned_modeltest::{PartitionedSupermatrixMlResult, PerLocusModelTestSummary};
        use crate::tree_builder::{MlBootstrapReport, SingleTreeRunMetrics};

        let metrics = SingleTreeRunMetrics {
            engine_name: "Native".to_string(),
            run_model_code: "GTR+F+I+G4".to_string(),
            duration_ms: 12.0,
            leaf_nodes: 16,
            internal_nodes: 14,
            total_nodes: 30,
            nontrivial_splits: 13,
            ln_l: -10_000.0,
            neg_ln_l: 10_000.0,
            free_parameters_k: 40,
            aic: 20_080.0,
            bic: 20_390.0,
            total_tree_length: 2.4,
            mean_internal_branch_length: 0.12,
            nni_moves_evaluated: 30,
            nni_moves_accepted: 5,
            mean_branch_support_pct: 98.5,
            newick_tree: "((A:0.1,B:0.1):0.2,(C:0.1,D:0.1):0.2);".to_string(),
        };
        let boot = MlBootstrapReport {
            b_replicates: 500,
            estimator_model_code: "Partitioned-GENESITE".to_string(),
            binary_ry_columns_detected: 1200,
            four_state_columns_detected: 800,
            nontrivial_reference_splits: 13,
            mean_split_support_pct: 98.5,
            min_split_support_pct: 82.0,
            max_split_support_pct: 100.0,
            identity_replicate_concordance_pct: 100.0,
            identity_replicate_rf_distance: 0,
            estimator_self_consistent: true,
            duration_ms: 40.0,
            split_support_pct_by_mask: Vec::new(),
        };
        PartitionedSupermatrixMlResult {
            per_locus_models: vec![
                PerLocusModelTestSummary {
                    locus_name: "COX1".to_string(),
                    locus_class: "Mito PCG".to_string(),
                    alphabet_mode: "RY3".to_string(),
                    start_col_1based: 1,
                    end_col_1based: 1000,
                    length_bp: 1000,
                    taxa_with_data: 16,
                    distinct_patterns: 250,
                    invariant_fraction: 0.45,
                    gc_or_purine_pct: 48.0,
                    rcfv_locus: 0.014,
                    winning_model_code: "TN+F+I+G4".to_string(),
                    runner_up_model_code: "GTR+F+I+G4".to_string(),
                    delta_bic_vs_runner_up: 14.2,
                    proportional_rate_r: 1.25,
                    kappa_ti_tv: 4.1,
                    pinv: 0.35,
                    gamma_or_freerate_summary: "+G4(a=0.52)".to_string(),
                    locus_ln_l: -5200.0,
                    locus_aic: 10460.0,
                    locus_bic: 10610.0,
                    duration_ms: 4.0,
                    all_models: Vec::new(),
                },
                PerLocusModelTestSummary {
                    locus_name: "RPB1".to_string(),
                    locus_class: "Nuclear CDS".to_string(),
                    alphabet_mode: "RY3".to_string(),
                    start_col_1based: 1001,
                    end_col_1based: 2000,
                    length_bp: 1000,
                    taxa_with_data: 16,
                    distinct_patterns: 210,
                    invariant_fraction: 0.55,
                    gc_or_purine_pct: 51.0,
                    rcfv_locus: 0.011,
                    winning_model_code: "HKY+F+I+G4".to_string(),
                    runner_up_model_code: "TN+F+I+G4".to_string(),
                    delta_bic_vs_runner_up: 9.8,
                    proportional_rate_r: 0.75,
                    kappa_ti_tv: 3.4,
                    pinv: 0.42,
                    gamma_or_freerate_summary: "+G4(a=0.61)".to_string(),
                    locus_ln_l: -4800.0,
                    locus_aic: 9650.0,
                    locus_bic: 9790.0,
                    duration_ms: 4.0,
                    all_models: Vec::new(),
                },
            ],
            n_taxa: 16,
            n_partitions: 2,
            total_sites: 2000,
            partitioned_free_params_k: 48,
            partitioned_ln_l: -10_000.0,
            partitioned_aic: 20_096.0,
            partitioned_bic: 20_460.0,
            unpartitioned_best_model: "GTR+F+I+G4".to_string(),
            unpartitioned_free_params_k: 40,
            unpartitioned_ln_l: -10_180.0,
            unpartitioned_aic: 20_440.0,
            unpartitioned_bic: 20_744.0,
            delta_ln_l_partitioned_minus_unpartitioned: 180.0,
            delta_bic_partitioned_minus_unpartitioned: -284.0,
            partitioned_metrics: metrics.clone(),
            partitioned_bootstrap: boot.clone(),
            unpartitioned_metrics: metrics,
            unpartitioned_bootstrap: boot,
            total_duration_ms: 52.0,
        }
    }

    #[test]
    fn audit_manuscript_tables_and_gates_passes_clean_fixture() {
        let (mut report, manifest) = make_clean_fixtures();
        // Fungal infraspecific forma specialis (`f. sp.`) is conspecific and must not trigger S5_NON_CONSPECIFIC_SKYLINE
        report.popset_skylines[0].species = "Fusarium oxysporum f. sp. conglutinans".to_string();
        let audit = audit_manuscript_tables_and_gates(&report, &manifest);
        assert!(audit.passed, "expected clean fixture to pass: {:?}", audit.issues);
        assert_eq!(audit.error_count, 0);
        assert_eq!(audit.warning_count, 0);
        assert_eq!(audit.calibrated_nodes_checked, 2);
        assert_eq!(audit.anch_placeholders_found, 0);
    }

    #[test]
    fn audit_manuscript_tables_and_gates_catches_all_table_and_hygiene_violations() {
        let (mut report, mut manifest) = make_clean_fixtures();
        report.calibrated_nodes[0].ufboot_pct = 0.0;
        report.calibrated_nodes[0].quartet_q1 = 0.0;
        report.calibrated_nodes[0].quartet_q2 = 0.0;
        report.calibrated_nodes[0].quartet_q3 = 0.0;
        report.calibrated_nodes[1].ci_min_ma = report.calibrated_nodes[1].age_ma;
        report.calibrated_nodes[1].clade_name = "Crown Clade Bet...".to_string();
        manifest.sequences[0].accession = "ANCH_FAKE01".to_string();
        report.combinatorial_sweep_32_chains[0].posterior_prob = 0.40;
        report.combinatorial_sweep_32_chains[1].posterior_prob = 0.10;
        report.popset_skylines[0].species = "Scleractinia spp.".to_string();
        report.popset_skylines[0].num_isolates = 18;

        let audit = audit_manuscript_tables_and_gates(&report, &manifest);
        assert!(!audit.passed);
        assert_eq!(audit.anch_placeholders_found, 1);

        let codes: std::collections::HashSet<&str> =
            audit.issues.iter().map(|i| i.code.as_str()).collect();
        for expected in [
            "T2A_INVALID_UFBOOT",
            "T2A_ZERO_QUARTET_MSC",
            "T2A_ONE_SIDED_OR_COLLAPSED_HPD",
            "T2A_MID_WORD_ELLIPSIS",
            "ANCH_PLACEHOLDER_ACCESSION",
            "T3C_POSTERIOR_SUM_DRIFT",
            "S5_NON_CONSPECIFIC_SKYLINE",
            "S5_LOW_ISOLATE_COUNT",
        ] {
            assert!(
                codes.contains(expected),
                "expected audit code '{}' in {:?}",
                expected,
                codes
            );
        }
    }

    #[test]
    fn audit_manuscript_tables_with_partitioned_catches_t3d_clock_t3a_and_stage4_defects() {
        let (mut report, mut manifest) = make_clean_fixtures();
        let mut part = make_clean_partitioned_result();

        let ok_audit =
            audit_manuscript_tables_and_gates_with_partitioned(&report, &manifest, Some(&part));
        assert!(ok_audit.passed, "expected clean Table 3D audit to pass: {:?}", ok_audit.issues);
        assert_eq!(ok_audit.partitioned_loci_checked, 2);
        assert_eq!(ok_audit.warning_count, 0);

        part.per_locus_models[0].proportional_rate_r = 2.40;
        part.per_locus_models[1].winning_model_code = String::new();
        part.partitioned_bootstrap.estimator_self_consistent = false;
        part.partitioned_bootstrap.b_replicates = 120;
        report.supermatrix_aligned_cols = 750;
        manifest.runie_9col_comparison_table.push(RunieComparisonRow {
            rank_label: "2nd".to_string(),
            tool_chain: "unpartitioned".to_string(),
            model_summary: "GTR+G4".to_string(),
            marginal_ln_l: -10_180.0,
            delta_ln_l_vs_best: -50.0,
            rcfv: 0.02,
            runie_bootstrap: "95.0%".to_string(),
            posterior_z: 4.0,
            cpu_time_summary: "1.0 s".to_string(),
        });
        report
            .functional_families
            .push(crate::supervisor_study::DetailedFunctionalFamily {
                family_code: "FAM-1".to_string(),
                family_title: "Test Ortholog".to_string(),
                physiological_role: "Catalysis".to_string(),
                num_records: 8,
                aligned_bp: 300,
                aligned_codons: 0,
                msa_cpu_ms: 5,
                tree_cpu_ms: 5,
                selection_result: crate::codon_selection::CodonSelectionEngineResult {
                    engine_name: "Native".to_string(),
                    engine_mode: "Exact".to_string(),
                    genetic_code_icode: 0,
                    sense_codon_states: 61,
                    taxa_count: 8,
                    codon_sites: 0,
                    expected_nonsyn_sites_n: 0.0,
                    expected_syn_sites_s: 0.0,
                    mean_ng86_dn: 0.0,
                    mean_ng86_ds: 0.0,
                    mean_ng86_omega: 0.0,
                    m0_lnl: -100.0,
                    m0_kappa: 2.0,
                    m0_omega: f64::NAN,
                    m0_tree_length_codon: 1.0,
                    m0_tree_length_dn: 0.2,
                    m0_tree_length_ds: 0.8,
                    m1a_lnl: -95.0,
                    m1a_kappa: 2.0,
                    m1a_p0: 0.8,
                    m1a_omega0: 0.1,
                    m1a_p1: 0.2,
                    m2a_lnl: -90.0,
                    m2a_kappa: 2.0,
                    m2a_p0: 0.7,
                    m2a_omega0: 0.1,
                    m2a_p1: 0.2,
                    m2a_p2: 0.1,
                    m2a_omega2: 2.5,
                    lrt_m2a_vs_m1a_stat: 10.0,
                    lrt_m2a_vs_m1a_pvalue: 1.5,
                    branch_2ratio_lnl: -92.0,
                    branch_bg_omega0: 0.1,
                    branch_fg_omega1: 1.2,
                    branch_lrt_vs_m0_stat: 4.0,
                    relax_intensity_k: 1.0,
                    neb_sites_p95_count: 1,
                    beb_sites_p95_count: 1,
                    beb_sites_p99_count: 0,
                    wall_clock_ms: 2.0,
                    candidate_sites: Vec::new(),
                },
                motif_rows: Vec::new(),
                records_meta: Vec::new(),
            });

        let bad =
            audit_manuscript_tables_and_gates_with_partitioned(&report, &manifest, Some(&part));
        assert!(!bad.passed);
        let codes: std::collections::HashSet<&str> =
            bad.issues.iter().map(|i| i.code.as_str()).collect();
        for expected in [
            "T2A_CLOCK_BELOW_1000_BP",
            "T3A_DELTA_LNL_MISMATCH",
            "T3D_INVALID_LOCUS_MODEL",
            "T3D_RATE_MULTIPLIER_DRIFT",
            "T3D_ESTIMATOR_INCONSISTENT",
            "T3D_LOW_BOOTSTRAP_REPLICATES",
            "S4_INVALID_CODON_SELECTION",
        ] {
            assert!(codes.contains(expected), "expected '{}' in {:?}", expected, codes);
        }
    }

    #[test]
    fn audit_declarative_study_config_validates_all_repo_studies_and_flags_errors() {
        let studies_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/studies");
        let mut checked = 0usize;
        for entry in fs::read_dir(&studies_dir).expect("read benchmarks/studies").flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let cfg = crate::supermatrix_audit_util::DeclarativeStudyConfig::load(&p)
                .unwrap_or_else(|e| panic!("failed loading {}: {}", p.display(), e));
            let rep = audit_declarative_study_config(&cfg);
            assert!(
                rep.passed,
                "study config {} failed pre-flight audit with {} error(s): {:?}",
                p.display(),
                rep.error_count,
                rep.issues
            );
            checked += 1;
        }
        assert!(checked >= 20, "expected >= 20 declarative study JSON configs, checked {}", checked);

        let mut cfg = crate::supermatrix_audit_util::DeclarativeStudyConfig::load(
            &studies_dir.join("eukaryotic_nucleus_preprint32.json"),
        )
        .expect("load preprint32 config");
        cfg.genetic_code_table = 99;
        cfg.coverage_gate_floor_ratio = Some(1.5);
        cfg.benchmark_design_path = "   ".to_string();
        cfg.species_slots[1].tip_code = cfg.species_slots[0].tip_code.clone();
        cfg.calibrated_nodes[0].ci_min_ma = cfg.calibrated_nodes[0].ci_max_ma + 10.0;
        cfg.calibrated_nodes[0].tip_prefixes = vec!["NO_SUCH_CLADE_PREFIX".to_string()];
        cfg.abba_baba_contrasts[0].p1_tip = "NONEXISTENT_TIP_999".to_string();
        if let Some(hp) = cfg.haplotype_panels.first_mut() {
            hp.min_occ = 0.0;
            hp.cohort_indices.push(cfg.skyline_cohorts.len() + 4);
        }
        if let Some(ep) = cfg.skyline_epochs.first_mut() {
            ep.age_max_ka = ep.age_min_ka;
        }

        let bad = audit_declarative_study_config(&cfg);
        assert!(!bad.passed);
        let codes: std::collections::HashSet<&str> =
            bad.issues.iter().map(|i| i.code.as_str()).collect();
        for expected in [
            "CFG_INVALID_GENETIC_CODE",
            "CFG_INVALID_COVERAGE_GATE",
            "CFG_EMPTY_BENCHMARK_PATH",
            "CFG_EMPTY_OR_DUPLICATE_SLOTS",
            "CFG_INVALID_CALIBRATION_BOUNDS",
            "CFG_UNMATCHED_CALIBRATION_PREFIX",
            "CFG_UNKNOWN_ABBA_TIP",
            "CFG_INVALID_HAP_MIN_OCC",
            "CFG_HAP_COHORT_OUT_OF_BOUNDS",
            "CFG_INVALID_SKYLINE_EPOCH",
        ] {
            assert!(codes.contains(expected), "expected '{}' in {:?}", expected, codes);
        }
    }

    #[test]
    fn audit_run_dir_tables_and_gates_checks_coverage_monophyly_abba_and_fig7_clusters() {
        let (mut report, mut manifest) = make_clean_fixtures();
        let part = make_clean_partitioned_result();
        let tmp_dir = std::env::temp_dir().join(format!(
            "crv_run_dir_audit_test_{}",
            std::process::id()
        ));
        let trees_dir = tmp_dir.join("trees");
        fs::create_dir_all(&trees_dir).expect("create temp trees dir");

        let clean_cov = serde_json::json!({
            "loci_retained": 12,
            "coverage_gate_min_loci": 2,
            "coverage_gate_pct": 80.0,
            "phylogram_gated_otus_n": 32
        });
        let clean_clades = serde_json::json!({
            "ml_ry3": {
                "clades": [
                    { "id": "C1", "name": "Crown Clade Alpha", "scored": true, "recovered": true },
                    { "id": "C2", "name": "Unscored Single", "scored": false, "recovered": false }
                ]
            },
            "quartet_msc": {
                "clades": [
                    { "id": "C1", "name": "Crown Clade Alpha", "scored": true, "recovered": true }
                ]
            }
        });
        fs::write(
            trees_dir.join("partitioned_modeltest_summary.json"),
            serde_json::to_string_pretty(&part).unwrap(),
        )
        .unwrap();
        fs::write(
            trees_dir.join("supermatrix_coverage_summary.json"),
            serde_json::to_string_pretty(&clean_cov).unwrap(),
        )
        .unwrap();
        fs::write(
            trees_dir.join("clade_recovery_summary.json"),
            serde_json::to_string_pretty(&clean_clades).unwrap(),
        )
        .unwrap();
        manifest.figures.push(crate::supervisor::GeneratedFigureArtifact {
            figure_number: 8,
            figure_id: "fig-7a".to_string(),
            data_mapping_kind: "TcsMsnHaplotypeCluster".to_string(),
            title: "Figure 7A".to_string(),
            caption_summary: "N=48, H=19, 4 clusters, k_max=3".to_string(),
            svg_rel_path: "figures/fig7a.svg".to_string(),
            png_rel_path: "figures/fig7a.png".to_string(),
            pdf_rel_path: "figures/fig7a.pdf".to_string(),
            width_px: 1080,
            height_px: 680,
        });

        let ok = audit_run_dir_tables_and_gates(&report, &manifest, &tmp_dir);
        assert!(ok.passed, "expected clean run-dir audit to pass: {:?}", ok.issues);
        assert_eq!(ok.monophyly_clades_checked, 2);
        assert_eq!(ok.haplotype_figures_checked, 1);

        report.calibrated_nodes[0].quartet_q1 = 0.60;
        report.calibrated_nodes[0].quartet_q2 = 0.10;
        report.calibrated_nodes[0].quartet_q3 = 0.05;
        report.calibrated_nodes[0].coalescent_units_cu = -0.25;
        report.abba_baba_tests.push(crate::coalescent::AbbaBabaTestRecord {
            quartet_id: "Q1".to_string(),
            p1_taxon: "A".to_string(),
            p2_taxon: "B".to_string(),
            p3_donor_taxon: "C".to_string(),
            outgroup_taxon: "O".to_string(),
            bbaa_concordant_sites: 50,
            abba_shared_p2_p3_sites: 10,
            baba_shared_p1_p3_sites: 2,
            patterson_d_stat: 1.42,
            z_score: f64::NAN,
            biological_interpretation: "test".to_string(),
        });
        manifest.figures[0].caption_summary = "N=12, H=4, 2 clusters, k_max=3".to_string();
        let bad_cov = serde_json::json!({
            "loci_retained": 1,
            "coverage_gate_min_loci": 1,
            "coverage_gate_pct": 120.0,
            "phylogram_gated_otus_n": 3
        });
        let bad_clades = serde_json::json!({
            "ml_ry3": {
                "clades": [
                    { "id": "C1", "name": "Crown Clade Alpha", "scored": true, "recovered": false }
                ]
            },
            "quartet_msc": {
                "clades": [
                    { "id": "C1", "name": "Crown Clade Alpha", "scored": true, "recovered": true }
                ]
            }
        });
        fs::write(
            trees_dir.join("supermatrix_coverage_summary.json"),
            serde_json::to_string_pretty(&bad_cov).unwrap(),
        )
        .unwrap();
        fs::write(
            trees_dir.join("clade_recovery_summary.json"),
            serde_json::to_string_pretty(&bad_clades).unwrap(),
        )
        .unwrap();

        let bad = audit_run_dir_tables_and_gates(&report, &manifest, &tmp_dir);
        let _ = fs::remove_dir_all(&tmp_dir);
        assert!(!bad.passed);
        let codes: std::collections::HashSet<&str> =
            bad.issues.iter().map(|i| i.code.as_str()).collect();
        for expected in [
            "T2A_QUARTET_SUM_DRIFT",
            "T2A_INVALID_CU",
            "T2B_INVALID_ABBA_BABA",
            "COV_GATE_MIN_LOCI",
            "COV_GATE_INVALID_PCT",
            "COV_GATE_LOW_GATED_TAXA",
            "CLADE_MONOPHYLY_FAILED",
            "FIG7_BELOW_THREE_CLUSTERS",
        ] {
            assert!(codes.contains(expected), "expected '{}' in {:?}", expected, codes);
        }
    }

    #[test]
    fn audit_cross_table_sync_and_span_additivity_catches_drift() {
        let (mut report, mut manifest) = make_clean_fixtures();
        manifest.calibrated_nodes = report.calibrated_nodes.clone();
        let mut part = make_clean_partitioned_result();

        let clean = audit_manuscript_tables_and_gates_with_partitioned(
            &report,
            &manifest,
            Some(&part),
        );
        assert!(clean.passed, "expected synced cross-table fixture to pass: {:?}", clean.issues);
        assert_eq!(clean.warning_count, 0, "expected zero warnings on synced fixture: {:?}", clean.issues);

        manifest.calibrated_nodes[0].age_ma += 3.5;
        report.combinatorial_sweep_32_chains[1].marginal_ln_l = -9_900.0;
        let dup_rank_chain = report.combinatorial_sweep_32_chains[1].clone();
        report.combinatorial_sweep_32_chains.push(dup_rank_chain);
        part.per_locus_models[1].start_col_1based = 950;
        part.per_locus_models[1].locus_ln_l = -4_100.0;
        manifest.runie_9col_comparison_table[0].marginal_ln_l = -10_420.0;

        let bad = audit_manuscript_tables_and_gates_with_partitioned(
            &report,
            &manifest,
            Some(&part),
        );
        assert!(!bad.passed);
        let codes: std::collections::HashSet<&str> =
            bad.issues.iter().map(|i| i.code.as_str()).collect();
        for expected in [
            "T2A_MANIFEST_REPORT_DRIFT",
            "T3C_DUPLICATE_GLOBAL_RANK",
            "T3C_RANK1_NOT_BEST_LNL",
            "T3D_PARTITION_SPAN_INVALID",
            "T3D_LOCUS_LNL_SUM_DRIFT",
            "T3A_T3D_LNL_MISMATCH",
        ] {
            assert!(codes.contains(expected), "expected '{}' in {:?}", expected, codes);
        }
    }

    #[test]
    fn audit_declarative_study_config_with_workspace_verifies_benchmarks_and_new_rules() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let studies_dir = manifest_dir.join("benchmarks/studies");
        let mut checked = 0usize;
        for entry in fs::read_dir(&studies_dir).expect("read benchmarks/studies").flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let cfg = crate::supermatrix_audit_util::DeclarativeStudyConfig::load(&p)
                .unwrap_or_else(|e| panic!("failed loading {}: {}", p.display(), e));
            let rep = audit_declarative_study_config_with_workspace(&cfg, Some(manifest_dir));
            assert!(
                rep.passed,
                "study config {} failed workspace audit: {:?}",
                p.display(),
                rep.issues
            );
            assert!(
                rep.monophyly_clades_checked > 0,
                "expected scored benchmark clades > 0 for {}",
                p.display()
            );
            checked += 1;
        }
        assert!(checked >= 20, "expected >= 20 repo study configs, checked {}", checked);

        let mut cfg = crate::supermatrix_audit_util::DeclarativeStudyConfig::load(
            &studies_dir.join("chiroptera_origins_preprint36.json"),
        )
        .expect("load preprint36 config");
        cfg.locus_defs[0].min_bp = cfg.locus_defs[0].max_bp + 50;
        if cfg.abba_baba_contrasts.len() >= 2 {
            cfg.abba_baba_contrasts[1].quartet_id = cfg.abba_baba_contrasts[0].quartet_id.clone();
            cfg.abba_baba_contrasts[0].p2_tip = cfg.abba_baba_contrasts[0].p1_tip.clone();
        }
        if cfg.skyline_cohorts.len() >= 2 {
            cfg.skyline_cohorts[1].cohort_code = cfg.skyline_cohorts[0].cohort_code.clone();
        }
        if cfg.functional_families.len() >= 2 {
            cfg.functional_families[1].family_code = cfg.functional_families[0].family_code.clone();
        }
        cfg.benchmark_design_path = "crvscience-labs/benchmarks/does_not_exist_999.json".to_string();

        let bad_missing = audit_declarative_study_config_with_workspace(&cfg, Some(manifest_dir));
        assert!(!bad_missing.passed);
        let codes: std::collections::HashSet<&str> =
            bad_missing.issues.iter().map(|i| i.code.as_str()).collect();
        for expected in [
            "CFG_INVALID_LOCUS_BOUNDS",
            "CFG_INVALID_ABBA_QUARTET",
            "CFG_DUPLICATE_ABBA_TIPS",
            "CFG_DUPLICATE_OR_EMPTY_SKYLINE_COHORT",
            "CFG_DUPLICATE_OR_EMPTY_FAMILY",
            "CFG_MISSING_BENCHMARK_FILE",
        ] {
            assert!(codes.contains(expected), "expected '{}' in {:?}", expected, codes);
        }

        cfg.benchmark_design_path =
            "crvscience-labs/benchmarks/chiroptera_origins_preprint36_design.json".to_string();
        for sl in &mut cfg.species_slots {
            sl.family = "SyntheticUnmatchedFamily".to_string();
        }
        let bad_fam = audit_declarative_study_config_with_workspace(&cfg, Some(manifest_dir));
        assert!(
            bad_fam
                .issues
                .iter()
                .any(|i| i.code == "CFG_UNMATCHED_BENCHMARK_FAMILIES"),
            "expected CFG_UNMATCHED_BENCHMARK_FAMILIES in {:?}",
            bad_fam.issues
        );
    }

    #[test]
    fn audit_stage3_stage5_newick_disk_figures_and_config_skyline_params() {
        assert!(is_well_formed_newick(
            "((A:0.1,'B''(x)':0.2)[&rate=1.0[inner]]:0.3,C:0.4);"
        ));
        assert!(!is_well_formed_newick("((A:0.1,B:0.2);"));
        assert!(!is_well_formed_newick("((A:0.1,B:0.2))"));
        assert!(!is_well_formed_newick("();"));
        assert!(!is_well_formed_newick(""));

        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let resolved = resolve_benchmark_design_path(
            "crvscience-labs/benchmarks/chiroptera_origins_preprint36_design.json",
            manifest_dir,
        );
        assert!(resolved.is_some());
        assert!(resolve_benchmark_design_path(
            "crvscience-labs/benchmarks/no_such_file.json",
            manifest_dir
        )
        .is_none());

        let (mut report, mut manifest) = make_clean_fixtures();
        report.supermatrix_ess = 85.0;
        report.supermatrix_rhat = 1.12;
        report.msc_regime1_ry3.normalized_quartet_score = 1.25;
        report.solved_ry3_ml_newick = "((A:0.1,B:0.1);".to_string();
        report.regime1_ry3_marginal_ln_l = -10_250.0;
        report.popset_skylines[0].ess = 120.0;
        report.popset_skylines[0]
            .epochs
            .push(crate::supervisor_study::DetailedPopsetEpoch {
                epoch_index: 0,
                epoch_label: "E1".to_string(),
                time_start_ka: 0.0,
                time_end_ka: 10.0,
                time_midpoint_ka: 5.0,
                horizon_label: "Holocene".to_string(),
                biogeographic_driver: "Test".to_string(),
                runie_ry3_ne_median: 500.0,
                runie_ry3_ne_lo95: 800.0,
                runie_ry3_ne_hi95: 900.0,
                codon12_ne_median: 500.0,
                unrec4_ne_median: 500.0,
                raw0_ne_median: 500.0,
                active_lineages: 10,
                coalescent_events: 4,
                coalescent_exposure: 1.0,
            });

        let tmp_dir = std::env::temp_dir().join(format!(
            "crv_s3_s5_art_audit_test_{}",
            std::process::id()
        ));
        fs::create_dir_all(tmp_dir.join("figures")).unwrap();
        manifest.figures.push(crate::supervisor::GeneratedFigureArtifact {
            figure_number: 1,
            figure_id: "fig-1".to_string(),
            data_mapping_kind: "Chronogram".to_string(),
            title: "Fig 1".to_string(),
            caption_summary: "Chronogram".to_string(),
            svg_rel_path: "figures/missing_fig1.svg".to_string(),
            png_rel_path: String::new(),
            pdf_rel_path: String::new(),
            width_px: 1000,
            height_px: 800,
        });

        let res = audit_run_dir_tables_and_gates(&report, &manifest, &tmp_dir);
        let _ = fs::remove_dir_all(&tmp_dir);
        assert!(!res.passed);
        let codes: std::collections::HashSet<&str> =
            res.issues.iter().map(|i| i.code.as_str()).collect();
        for expected in [
            "T3A_REPORT_REGIME1_DRIFT",
            "S3_MCMC_LOW_CONVERGENCE",
            "MSC_INVALID_METRICS",
            "TREE_MALFORMED_NEWICK",
            "S5_LOW_ESS_OR_HIGH_RHAT",
            "S5_INVALID_EPOCH_HPD",
            "ART_MISSING_FIGURE_FILE",
        ] {
            assert!(codes.contains(expected), "expected '{}' in {:?}", expected, codes);
        }

        report.supermatrix_ess = f64::NAN;
        report.popset_skylines[0].nucleotide_diversity_pi = -0.05;
        let res_err = audit_manuscript_tables_and_gates(&report, &manifest);
        let codes_err: std::collections::HashSet<&str> =
            res_err.issues.iter().map(|i| i.code.as_str()).collect();
        assert!(codes_err.contains("S3_INVALID_MCMC_DIAGNOSTICS"));
        assert!(codes_err.contains("S5_INVALID_SKYLINE_METRICS"));

        let mut cfg = crate::supermatrix_audit_util::DeclarativeStudyConfig::load(
            &manifest_dir.join("benchmarks/studies/eukaryotic_nucleus_preprint32.json"),
        )
        .unwrap();
        if let Some(sc) = cfg.skyline_cohorts.first_mut() {
            sc.mu_rate = -1e-8;
        }
        if let Some(rf) = cfg.references.first_mut() {
            rf.url = "ftp://invalid-scheme.example/ref".to_string();
        }
        let cfg_bad = audit_declarative_study_config_with_workspace(&cfg, Some(manifest_dir));
        let cfg_codes: std::collections::HashSet<&str> =
            cfg_bad.issues.iter().map(|i| i.code.as_str()).collect();
        assert!(cfg_codes.contains("CFG_INVALID_SKYLINE_PARAMS"));
        assert!(cfg_codes.contains("CFG_INVALID_REFERENCE_URL"));
    }

    #[test]
    fn audit_catches_negative_age_t3c_t3d_deltas_pdb_metrics_and_formats_utc_iso8601() {
        let ts = crate::supervisor_manuscript::format_utc_iso8601_now();
        assert_eq!(ts.len(), 20, "ISO-8601 UTC timestamp must be 20 chars: {}", ts);
        assert!(ts.ends_with('Z') && ts.as_bytes()[4] == b'-' && ts.as_bytes()[10] == b'T');

        let (mut report, mut manifest) = make_clean_fixtures();
        let mut part = make_clean_partitioned_result();

        report.calibrated_nodes[0].age_ma = -5.2;
        report.combinatorial_sweep_32_chains[1].delta_ln_l_vs_best = -12.0;
        manifest.runie_9col_comparison_table[0].marginal_ln_l = -9_920.0;
        part.delta_ln_l_partitioned_minus_unpartitioned = 12.0;
        manifest
            .pdb_structures
            .push(crate::supervisor::SupervisedPdbStructure {
                structure_id: "PDB-BAD".to_string(),
                target_protein: "TestEnzyme".to_string(),
                template_pdb_code: "1ABC".to_string(),
                organism: "Test species".to_string(),
                num_residues: 120,
                kabsch_rmsd_angstrom: -0.4,
                tm_score: 1.35,
                pocket_center_xyz: (0.0, 0.0, 0.0),
                pocket_radius_angstrom: 8.0,
                pocket_volume_a3: 400.0,
                docking_affinity_kcal_mol: -7.5,
                catalytic_residues: Vec::new(),
                pdb_file_rel_path: "pdb/test.pdb".to_string(),
                atoms: Vec::new(),
                het_atoms: Vec::new(),
                proximal_cys_sg: None,
            });

        let bad = audit_manuscript_tables_and_gates_with_partitioned(
            &report,
            &manifest,
            Some(&part),
        );
        assert!(!bad.passed);
        let codes: std::collections::HashSet<&str> =
            bad.issues.iter().map(|i| i.code.as_str()).collect();
        for expected in [
            "T2A_NEGATIVE_AGE",
            "T3C_DELTA_LNL_MISMATCH",
            "T3C_T3A_LNL_MISMATCH",
            "T3D_DELTA_MISMATCH",
            "S4_INVALID_PDB_METRICS",
        ] {
            assert!(codes.contains(expected), "expected '{}' in {:?}", expected, codes);
        }
    }

    #[test]
    fn audit_catches_corrupt_run_artifacts_duplicate_figures_and_extended_config_defects() {
        let (report, mut manifest) = make_clean_fixtures();
        let tmp_dir = std::env::temp_dir().join(format!(
            "crv_corrupt_artifact_audit_test_{}",
            std::process::id()
        ));
        let trees_dir = tmp_dir.join("trees");
        let figs_dir = tmp_dir.join("figures");
        fs::create_dir_all(&trees_dir).unwrap();
        fs::create_dir_all(&figs_dir).unwrap();

        // Corrupt on-disk JSON artifacts must fail with ART_CORRUPT_ARTIFACT_JSON (never silently pass)
        fs::write(trees_dir.join("partitioned_modeltest_summary.json"), "{corrupt!").unwrap();
        fs::write(trees_dir.join("supermatrix_coverage_summary.json"), "{corrupt!").unwrap();
        fs::write(trees_dir.join("clade_recovery_summary.json"), "{corrupt!").unwrap();

        // Valid SVG, missing PNG/PDF, plus duplicate figure_id
        fs::write(figs_dir.join("fig1.svg"), "<svg/>").unwrap();
        let f1 = crate::supervisor::GeneratedFigureArtifact {
            figure_number: 1,
            figure_id: "fig-1".to_string(),
            data_mapping_kind: "Chronogram".to_string(),
            title: "Fig 1".to_string(),
            caption_summary: "Chronogram".to_string(),
            svg_rel_path: "figures/fig1.svg".to_string(),
            png_rel_path: "figures/fig1_missing.png".to_string(),
            pdf_rel_path: "figures/fig1_missing.pdf".to_string(),
            width_px: 1000,
            height_px: 800,
        };
        manifest.figures.push(f1.clone());
        manifest.figures.push(f1);

        let res = audit_run_dir_tables_and_gates(&report, &manifest, &tmp_dir);
        let _ = fs::remove_dir_all(&tmp_dir);
        assert!(!res.passed);
        let corrupt_cnt = res
            .issues
            .iter()
            .filter(|i| i.code == "ART_CORRUPT_ARTIFACT_JSON")
            .count();
        assert_eq!(corrupt_cnt, 3, "expected 3 ART_CORRUPT_ARTIFACT_JSON errors: {:?}", res.issues);
        let missing_fig_cnt = res
            .issues
            .iter()
            .filter(|i| i.code == "ART_MISSING_FIGURE_FILE")
            .count();
        assert!(missing_fig_cnt >= 2, "expected PNG/PDF missing figure errors: {:?}", res.issues);
        assert!(
            res.issues.iter().any(|i| i.code == "ART_DUPLICATE_FIGURE_ID"),
            "expected ART_DUPLICATE_FIGURE_ID in {:?}",
            res.issues
        );

        // Extended declarative study-config schema checks
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut cfg = crate::supermatrix_audit_util::DeclarativeStudyConfig::load(
            &manifest_dir.join("benchmarks/studies/primate_blood_types_preprint34.json"),
        )
        .unwrap();
        cfg.preprint_slug = "Bad_Slug With Spaces".to_string();
        cfg.pdb_template.pdb_id = "  ".to_string();
        cfg.enable_genome_cds_extraction = true;
        cfg.reference_protein_species = None;
        for sl in &mut cfg.species_slots {
            sl.genome_accession = None;
        }
        if let Some(hp) = cfg.haplotype_panels.first_mut() {
            hp.max_step_threshold = Some(0);
            if let Some(q) = hp.queries.first_mut() {
                q.min_bp = q.max_bp + 100;
            }
        }
        let cfg_res = audit_declarative_study_config_with_workspace(&cfg, Some(manifest_dir));
        assert!(!cfg_res.passed);
        let cfg_codes: std::collections::HashSet<&str> =
            cfg_res.issues.iter().map(|i| i.code.as_str()).collect();
        for expected in [
            "CFG_INVALID_SLUG_FORMAT",
            "CFG_INVALID_PDB_TEMPLATE",
            "CFG_INVALID_HAP_PANEL_SPEC",
            "CFG_GENOME_CDS_CONFIG_INCOMPLETE",
        ] {
            assert!(cfg_codes.contains(expected), "expected '{}' in {:?}", expected, cfg_codes);
        }
    }

    #[test]
    fn test_parse_freerate_r2_and_bimodal_isoform_alert() {
        let (r1, r2, w2) =
            parse_freerate_r2_summary("R2 (r1=0.131, w1=0.890; r2=8.035)").expect("parse R2");
        assert!((r1 - 0.131).abs() < 1e-6);
        assert!((r2 - 8.035).abs() < 1e-6);
        assert!((w2 - 0.110).abs() < 1e-6);
        assert!(crate::splice_isoform_util::has_bimodal_freerate_isoform_signature(r1, r2, w2));

        let (er1, er2, ew2) =
            parse_freerate_r2_summary("R2 (r1=0.362, w1=0.890; r2=6.158)").expect("parse EPAS1");
        assert!(!crate::splice_isoform_util::has_bimodal_freerate_isoform_signature(er1, er2, ew2));
        assert!(parse_freerate_r2_summary("G4 (alpha=0.50)").is_none());
    }

    #[test]
    fn test_audit_per_gene_clock_report_flags_bad_metrics_and_isoforms() {
        let tmp = std::env::temp_dir().join(format!(
            "crv_fig8_audit_test_{}",
            std::process::id()
        ));
        let trees_dir = tmp.join("trees");
        std::fs::create_dir_all(&trees_dir).unwrap();
        let rep = crate::gene_clock_incongruence::PerGeneClockIncongruenceReport {
            study_slug: "s".to_string(),
            fig_prefix: "p".to_string(),
            species_tree_n_taxa: 4,
            species_tree_n_loci: 5,
            bootstrap_replicates: 100,
            min_gene_clock_bp: 1000,
            standalone_single_gene_mode: false,
            composite_otus_count: 0,
            genes: vec![crate::gene_clock_incongruence::PerGeneClockRecord {
                locus_name: "TMC1".to_string(),
                display_label: "TMC1".to_string(),
                functional_class: "Mechanotransduction".to_string(),
                length_bp: 2283,
                n_taxa: 4,
                winning_model: "GTR+F+R2".to_string(),
                partition_rate_r: 0.55,
                rcfv: 0.01,
                mean_ufboot_pct: 80.0,
                total_tree_length: 0.4,
                rf_distance: 2,
                max_rf: 2,
                normalized_rf: 1.5, // invalid > 1.0
                shared_splits: 0,
                monophyly_passed_count: 1,
                monophyly_total_count: 2,
                broken_clades: vec!["[C]".to_string()],
                clock_rate_subs_per_myr: 0.0003,
                rate_fold_vs_slowest: 1.0,
                lsd2_objective_q: 1.0,
                r2t_mean_subst: 0.05,
                r2t_cv: 0.7,
                cet_to_out_rate_ratio: 0.7,
                odont_to_myst_rate_ratio: 0.6,
                ziph_to_delph_rate_ratio: 0.5,
                sector_r2t_means: std::collections::BTreeMap::new(),
                max_sector_rate_ratio: 1.2,
                clade_contrast_ratios: Vec::new(),
                splice_isoform_alerts: vec!["C_T016 3'-terminal [2131-2268]".to_string()],
                node_summaries: Vec::new(),
                age_rmsd_ma: 1.5,
                max_abs_age_residual_ma: 3.0,
                ml_newick: "(A:0.1,B:0.1);".to_string(),
                timetree_newick: "(A:1.0,B:1.0);".to_string(),
                tip_labels: vec!["A".into(), "B".into()],
            }],
            pairwise_nrf_matrix: vec![vec![0.0]],
            max_rate_fold_spread: 1.0,
            mean_nrf_vs_species_tree: 1.5,
            sector_labels: Vec::new(),
            tip_display_names: std::collections::BTreeMap::new(),
        };
        std::fs::write(
            trees_dir.join("per_gene_clock_incongruence.json"),
            serde_json::to_string(&rep).unwrap(),
        )
        .unwrap();

        let mut issues = Vec::new();
        audit_per_gene_clock_report(&tmp, &mut issues);
        let _ = std::fs::remove_dir_all(&tmp);

        let codes: std::collections::HashSet<&str> =
            issues.iter().map(|i| i.code.as_str()).collect();
        assert!(codes.contains("FIG8_INVALID_CLOCK_METRIC"), "got {:?}", codes);
        assert!(codes.contains("FIG8_SPLICE_ISOFORM_ALERT"), "got {:?}", codes);
    }
}
