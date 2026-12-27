//! Declarative JSON Run-Script Orchestrator (`bio-suite-supervisor run-script <recipe.json>`).
//!
//! Enables zero-recompile execution of multi-stage `bio-suite` & `RuNIE` phylogenomic pipelines:
//! lock one compiled binary (`cargo build --profile fast-release --bin bio-suite-supervisor`),
//! then author or tweak any study, stage sequence, locus subset, or QC threshold purely in JSON.

use crate::fetch::{read_multi_fasta_lossy_upper, PoliteCacheManager};
use crate::manuscript_audit_util::{
    audit_declarative_study_config_with_workspace, audit_run_dir_tables_and_gates,
};
use crate::partitioned_modeltest::PartitionedSupermatrixMlResult;
use crate::progress_util::ProgressBar;
use crate::splice_isoform_util::{
    detect_terminal_splice_isoforms, mask_terminal_splice_isoforms, SpliceIsoformQcConfig,
    SpliceIsoformReport,
};
use crate::supermatrix_audit_util::DeclarativeStudyConfig;
use crate::supervisor::{
    resolve_crv_workspace_root, run_supervisor_cli, SupervisorRunManifest,
};
use crate::supervisor_study::MultiCompartmentStudyReport;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn default_true() -> bool {
    true
}

/// A single declarative stage inside a [`PipelineRunScript`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunScriptStage {
    /// Operation name: `"audit_config"`, `"full_study"`, `"splice_isoform_qc"`, `"redate"`,
    /// `"refam"`, `"reskyline"`, `"per_gene_clocks"`, `"render_figures_and_manuscript"`,
    /// or `"audit_run"`.
    pub op: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Optional subset of loci for `"per_gene_clocks"` or `"splice_isoform_qc"`.
    #[serde(default)]
    pub loci: Vec<String>,
    #[serde(default)]
    pub bootstrap_replicates: Option<usize>,
    #[serde(default)]
    pub mcmc_generations: Option<usize>,
    /// Mode string (e.g., `"report"` or `"report_and_mask"` for `splice_isoform_qc`).
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub min_divergent_sites: Option<usize>,
    /// Optional override for the per-gene molecular-clock length floor (default: 1000 bp).
    #[serde(default)]
    pub min_gene_clock_bp: Option<usize>,
    #[serde(default)]
    pub rebootstrap_genesite: bool,
    #[serde(default)]
    pub nuclear_clock_branches: bool,
    #[serde(default)]
    pub strict_audit: bool,
}

/// Top-level JSON Run-Script specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineRunScript {
    pub study_config: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub runs_dir: Option<String>,
    pub stages: Vec<RunScriptStage>,
}

/// Per-stage execution telemetry returned by [`execute_run_script`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageExecutionOutcome {
    pub op: String,
    pub status: String,
    pub elapsed_ms: u128,
    pub detail: String,
}

/// Aggregate execution report for a completed [`PipelineRunScript`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunScriptExecutionSummary {
    pub script_path: String,
    pub study_config: String,
    pub run_id: String,
    pub stages_executed: usize,
    pub stages_skipped: usize,
    pub outcomes: Vec<StageExecutionOutcome>,
}

/// Per-locus splice-isoform QC report persisted to `trees/splice_isoform_qc_report.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSpliceIsoformQcSummary {
    pub run_id: String,
    pub mode: String,
    pub min_divergent_sites: usize,
    pub loci_scanned: usize,
    pub loci_with_alerts: usize,
    pub total_alerts: usize,
    pub masked_fasta_rel_path: Option<String>,
    pub per_locus: BTreeMap<String, SpliceIsoformReport>,
}

fn resolve_study_path(raw: &str, script_dir: &Path, ws_root: &Path) -> PathBuf {
    let direct = PathBuf::from(raw);
    if direct.is_file() {
        return direct;
    }
    let rel_script = script_dir.join(raw);
    if rel_script.is_file() {
        return rel_script;
    }
    let rel_labs = ws_root.join("crvscience-labs").join(raw);
    if rel_labs.is_file() {
        return rel_labs;
    }
    let rel_ws = ws_root.join(raw);
    if rel_ws.is_file() {
        return rel_ws;
    }
    direct
}

fn run_splice_isoform_qc_stage(
    cfg: &DeclarativeStudyConfig,
    run_dir: &Path,
    stage: &RunScriptStage,
) -> Result<String, String> {
    let pm_path = run_dir.join("trees").join("partitioned_modeltest_summary.json");
    let pm_txt = fs::read_to_string(&pm_path)
        .map_err(|e| format!("splice_isoform_qc requires {}: {}", pm_path.display(), e))?;
    let pm: PartitionedSupermatrixMlResult =
        serde_json::from_str(&pm_txt).map_err(|e| format!("Bad {}: {}", pm_path.display(), e))?;

    let fasta_path = run_dir.join("alignments").join(&cfg.supermatrix_fasta_name);
    let recs = read_multi_fasta_lossy_upper(&fasta_path);
    if recs.is_empty() {
        return Err(format!("Empty supermatrix FASTA: {}", fasta_path.display()));
    }

    let mut qc_cfg = SpliceIsoformQcConfig::default();
    if let Some(m) = stage.min_divergent_sites {
        qc_cfg.min_divergent_sites = m.max(1);
    }
    let mode = stage
        .mode
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("report")
        .to_string();
    let do_mask = mode.eq_ignore_ascii_case("report_and_mask")
        || mode.eq_ignore_ascii_case("mask");

    let mut per_locus = BTreeMap::new();
    let mut masked_bytes: Vec<Vec<u8>> = if do_mask {
        recs.iter().map(|(_, s)| s.as_bytes().to_vec()).collect()
    } else {
        Vec::new()
    };
    let mut loci_scanned = 0usize;
    let mut loci_with_alerts = 0usize;
    let mut total_alerts = 0usize;

    if !stage.loci.is_empty() {
        let available: Vec<String> = pm
            .per_locus_models
            .iter()
            .map(|l| l.locus_name.clone())
            .collect();
        for req in &stage.loci {
            let r = req.trim().to_ascii_uppercase();
            let exists = pm.per_locus_models.iter().any(|l| {
                let lu = l.locus_name.to_ascii_uppercase();
                let short = lu.split('/').next().unwrap_or(&lu);
                short == r || lu.contains(&r)
            });
            if !exists {
                return Err(format!(
                    "Requested locus '{}' in splice_isoform_qc did not match any locus in this study. Available loci: [{}]",
                    req,
                    available.join(", ")
                ));
            }
        }
    }

    for loc in &pm.per_locus_models {
        if !stage.loci.is_empty() {
            let lu = loc.locus_name.to_ascii_uppercase();
            let short = lu.split('/').next().unwrap_or(&lu);
            let matched = stage.loci.iter().any(|req| {
                let r = req.trim().to_ascii_uppercase();
                short == r || lu.contains(&r)
            });
            if !matched {
                continue;
            }
        }
        let s0 = loc.start_col_1based.saturating_sub(1);
        let e0 = loc.end_col_1based;
        if e0 <= s0 {
            continue;
        }
        let mut aligned: Vec<(String, String)> = Vec::new();
        let mut rec_indices: Vec<usize> = Vec::new();
        for (ri, (hdr, seq)) in recs.iter().enumerate() {
            if seq.len() < e0 {
                continue;
            }
            let slice = &seq[s0..e0];
            let valid = slice
                .bytes()
                .filter(|b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                .count();
            if valid * 2 < (e0 - s0) {
                continue;
            }
            let tid = hdr.split('|').next().unwrap_or(hdr).trim().to_string();
            aligned.push((tid, slice.to_string()));
            rec_indices.push(ri);
        }
        if aligned.len() < 3 {
            continue;
        }
        loci_scanned += 1;
        let rep = detect_terminal_splice_isoforms(&aligned, &qc_cfg);
        if rep.has_alerts() {
            loci_with_alerts += 1;
            total_alerts += rep.alerts.len();
            if do_mask {
                let masked_slice = mask_terminal_splice_isoforms(&aligned, &rep.alerts, true);
                for (local_i, &ri) in rec_indices.iter().enumerate() {
                    let mb = masked_slice[local_i].1.as_bytes();
                    if mb.len() == e0 - s0 && masked_bytes[ri].len() >= e0 {
                        masked_bytes[ri][s0..e0].copy_from_slice(mb);
                    }
                }
            }
        }
        per_locus.insert(loc.locus_name.clone(), rep);
    }

    let masked_fasta_rel_path = if do_mask {
        let stem = cfg
            .supermatrix_fasta_name
            .trim_end_matches(".fasta")
            .trim_end_matches(".fa");
        let out_name = format!("{}_isoform_masked.fasta", stem);
        let out_path = run_dir.join("alignments").join(&out_name);
        let mut fa_out = String::new();
        for (ri, (hdr, _)) in recs.iter().enumerate() {
            fa_out.push('>');
            fa_out.push_str(hdr);
            fa_out.push('\n');
            fa_out.push_str(&String::from_utf8_lossy(&masked_bytes[ri]));
            fa_out.push('\n');
        }
        fs::write(&out_path, fa_out)
            .map_err(|e| format!("Failed writing {}: {}", out_path.display(), e))?;
        Some(format!("alignments/{}", out_name))
    } else {
        None
    };

    let summary = RunSpliceIsoformQcSummary {
        run_id: cfg.run_id.clone(),
        mode: mode.clone(),
        min_divergent_sites: qc_cfg.min_divergent_sites,
        loci_scanned,
        loci_with_alerts,
        total_alerts,
        masked_fasta_rel_path: masked_fasta_rel_path.clone(),
        per_locus,
    };
    let out_json = run_dir.join("trees").join("splice_isoform_qc_report.json");
    let txt = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
    fs::write(&out_json, txt).map_err(|e| format!("Failed writing {}: {}", out_json.display(), e))?;

    Ok(format!(
        "scanned {} loci; {} loci with alerts ({} total alerts); mode={}; saved trees/splice_isoform_qc_report.json{}",
        loci_scanned,
        loci_with_alerts,
        total_alerts,
        mode,
        masked_fasta_rel_path
            .as_ref()
            .map(|p| format!(" & {}", p))
            .unwrap_or_default()
    ))
}

/// Parses and executes a declarative JSON [`PipelineRunScript`] sequentially.
pub fn execute_run_script(
    script_path: &Path,
    default_runs_root: &Path,
    cache: &PoliteCacheManager,
) -> Result<RunScriptExecutionSummary, String> {
    let raw = fs::read_to_string(script_path)
        .map_err(|e| format!("Failed reading run script {}: {}", script_path.display(), e))?;
    let trimmed = raw.trim_start_matches('\u{feff}');
    crate::specimen_provenance_util::lint_raw_recipe_json_keys(trimmed)?;
    let script: PipelineRunScript = serde_json::from_str(trimmed).map_err(|e| {
        crate::specimen_provenance_util::format_friendly_json_parse_error(
            script_path,
            trimmed,
            &e.to_string(),
        )
    })?;

    let ws_root = resolve_crv_workspace_root();
    let script_dir = script_path.parent().unwrap_or_else(|| Path::new("."));
    let study_path = resolve_study_path(&script.study_config, script_dir, &ws_root);
    let cfg = DeclarativeStudyConfig::load(&study_path)?;

    let runs_root = script
        .runs_dir
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| default_runs_root.to_path_buf());
    let run_dir = runs_root.join(&cfg.run_id);

    eprintln!(
        "[run-script] Executing {} ({} stage(s)) for study '{}' (run_id='{}')",
        script_path.display(),
        script.stages.len(),
        cfg.study_slug,
        cfg.run_id
    );

    let mut outcomes = Vec::new();
    let mut executed = 0usize;
    let mut skipped = 0usize;
    let mut stage_bar = ProgressBar::new(
        format!("Run-Script ({})", cfg.run_id),
        script.stages.len().max(1),
    );
    stage_bar.start(&format!("{} stage(s) queued", script.stages.len()));

    for (idx, st) in script.stages.iter().enumerate() {
        let op = st.op.trim().to_ascii_lowercase();
        if !st.enabled {
            skipped += 1;
            eprintln!("[run-script] ({}/{}) SKIPPED op='{}'", idx + 1, script.stages.len(), op);
            stage_bar.inc(&format!("SKIPPED {}", op));
            outcomes.push(StageExecutionOutcome {
                op,
                status: "skipped".to_string(),
                elapsed_ms: 0,
                detail: "enabled=false".to_string(),
            });
            continue;
        }
        let t0 = Instant::now();
        eprintln!("[run-script] ({}/{}) RUNNING op='{}'...", idx + 1, script.stages.len(), op);

        let detail = match op.as_str() {
            "audit_config" => {
                let study_dir = study_path.parent().unwrap_or_else(|| Path::new("."));
                let audit_ws = if study_dir.join(&cfg.benchmark_design_path).is_file()
                    || study_dir.join("benchmarks").is_dir()
                {
                    study_dir.to_path_buf()
                } else if let Some(grand) = study_dir
                    .parent()
                    .and_then(|p| p.parent())
                    .filter(|p| p.join("benchmarks").is_dir())
                {
                    grand.to_path_buf()
                } else {
                    ws_root.join("crvscience-labs")
                };
                let res = audit_declarative_study_config_with_workspace(&cfg, Some(&audit_ws));
                for iss in &res.issues {
                    eprintln!("  [{:?}][{}][{}] {}", iss.severity, iss.table_or_gate, iss.code, iss.message);
                }
                let msg = format!(
                    "passed={} errors={} warnings={}",
                    res.passed, res.error_count, res.warning_count
                );
                if st.strict_audit && !res.passed {
                    return Err(format!("run-script stage 'audit_config' failed: {}", msg));
                }
                msg
            }
            "splice_isoform_qc" => run_splice_isoform_qc_stage(&cfg, &run_dir, st)?,
            "specimen_provenance" => {
                crate::specimen_provenance_util::run_specimen_provenance_stage(&cfg, &run_dir)?
            }
            "audit_run" => {
                let man_path = run_dir.join("run-manifest.json");
                let rep_path = run_dir.join("multi-compartment-report.json");
                let man: SupervisorRunManifest = serde_json::from_str(
                    &fs::read_to_string(&man_path)
                        .map_err(|e| format!("Failed reading {}: {}", man_path.display(), e))?,
                )
                .map_err(|e| format!("Failed parsing {}: {}", man_path.display(), e))?;
                let rep: MultiCompartmentStudyReport = serde_json::from_str(
                    &fs::read_to_string(&rep_path)
                        .map_err(|e| format!("Failed reading {}: {}", rep_path.display(), e))?,
                )
                .map_err(|e| format!("Failed parsing {}: {}", rep_path.display(), e))?;
                let res = audit_run_dir_tables_and_gates(&rep, &man, &run_dir);
                let msg = format!(
                    "passed={} errors={} warnings={} nodes={} loci_3d={} monophyly={} fig7={} ANCH_={}",
                    res.passed,
                    res.error_count,
                    res.warning_count,
                    res.calibrated_nodes_checked,
                    res.partitioned_loci_checked,
                    res.monophyly_clades_checked,
                    res.haplotype_figures_checked,
                    res.anch_placeholders_found
                );
                if st.strict_audit && !res.passed {
                    return Err(format!("run-script stage 'audit_run' failed: {}", msg));
                }
                msg
            }
            "full_study" => {
                let mut cli_args = vec![
                    "bio-suite-supervisor".to_string(),
                    "run".to_string(),
                    "--study".to_string(),
                    study_path.to_string_lossy().to_string(),
                    "--runs-dir".to_string(),
                    runs_root.to_string_lossy().to_string(),
                ];
                if let Some(b) = st.bootstrap_replicates {
                    cli_args.push("--bootstrap".to_string());
                    cli_args.push(b.to_string());
                }
                if let Some(g) = st.mcmc_generations {
                    cli_args.push("--generations".to_string());
                    cli_args.push(g.to_string());
                }
                run_supervisor_cli(&cli_args, cache)?;
                "completed full declarative study run".to_string()
            }
            "redate" | "refam" | "reskyline" | "per_gene_clocks" | "render_figures_and_manuscript" => {
                let mut cli_args = vec![
                    "bio-suite-supervisor".to_string(),
                    "figures".to_string(),
                    "--study".to_string(),
                    study_path.to_string_lossy().to_string(),
                    "--runs-dir".to_string(),
                    runs_root.to_string_lossy().to_string(),
                ];
                match op.as_str() {
                    "redate" => {
                        cli_args.push("--redate".to_string());
                        if st.rebootstrap_genesite {
                            cli_args.push("--rebootstrap".to_string());
                        }
                        if st.nuclear_clock_branches {
                            cli_args.push("--nuclear-clock".to_string());
                        }
                    }
                    "refam" => cli_args.push("--refam".to_string()),
                    "reskyline" => cli_args.push("--reskyline".to_string()),
                    "per_gene_clocks" => {
                        cli_args.push("--gene-clocks".to_string());
                        if !st.loci.is_empty() {
                            cli_args.push("--loci".to_string());
                            cli_args.push(st.loci.join(","));
                        }
                        if let Some(b) = st.bootstrap_replicates {
                            cli_args.push("--bootstrap".to_string());
                            cli_args.push(b.to_string());
                        }
                        if let Some(mbp) = st.min_gene_clock_bp {
                            std::env::set_var("CRV_MIN_GENE_CLOCK_BP", mbp.to_string());
                        } else if let Some(mbp) = cfg.min_gene_clock_bp {
                            std::env::set_var("CRV_MIN_GENE_CLOCK_BP", mbp.to_string());
                        } else {
                            std::env::remove_var("CRV_MIN_GENE_CLOCK_BP");
                        }
                    }
                    _ => {}
                }
                run_supervisor_cli(&cli_args, cache)?;
                format!("completed '{}' stage via bio-suite-supervisor", op)
            }
            other => {
                return Err(format!(
                    "Unknown run-script stage op '{}'. Valid ops: audit_config, full_study, splice_isoform_qc, specimen_provenance, redate, refam, reskyline, per_gene_clocks, render_figures_and_manuscript, audit_run.",
                    other
                ));
            }
        };

        let elapsed_ms = t0.elapsed().as_millis();
        executed += 1;
        eprintln!(
            "[run-script] ({}/{}) DONE op='{}' ({} ms): {}",
            idx + 1,
            script.stages.len(),
            op,
            elapsed_ms,
            detail
        );
        stage_bar.inc(&format!("DONE {} ({:.1}s)", op, elapsed_ms as f64 / 1000.0));
        outcomes.push(StageExecutionOutcome {
            op,
            status: "ok".to_string(),
            elapsed_ms,
            detail,
        });
    }

    Ok(RunScriptExecutionSummary {
        script_path: script_path.to_string_lossy().to_string(),
        study_config: study_path.to_string_lossy().to_string(),
        run_id: cfg.run_id,
        stages_executed: executed,
        stages_skipped: skipped,
        outcomes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_run_script_defaults_and_skip() {
        let json = r#"{
            "study_config": "benchmarks/studies/cetacea_prestin_preprint44.json",
            "description": "Zero-recompile test recipe",
            "stages": [
                { "op": "audit_config", "strict_audit": true },
                { "op": "per_gene_clocks", "enabled": false, "loci": ["SLC26A5", "COX1"] }
            ]
        }"#;
        let parsed: PipelineRunScript = serde_json::from_str(json).expect("parse script");
        assert_eq!(parsed.stages.len(), 2);
        assert!(parsed.stages[0].enabled);
        assert!(parsed.stages[0].strict_audit);
        assert!(!parsed.stages[1].enabled);
        assert_eq!(parsed.stages[1].loci, vec!["SLC26A5", "COX1"]);
    }

    #[test]
    fn test_execute_run_script_audit_config_and_skip_stage() {
        let study = Path::new("benchmarks/studies/cetacea_prestin_preprint44.json");
        if !study.is_file() {
            return;
        }
        let tmp = std::env::temp_dir().join(format!("crv_run_script_test_{}.json", std::process::id()));
        let recipe = r#"{
            "study_config": "benchmarks/studies/cetacea_prestin_preprint44.json",
            "stages": [
                { "op": "audit_config", "strict_audit": true },
                { "op": "redate", "enabled": false }
            ]
        }"#;
        fs::write(&tmp, recipe).unwrap();
        let cache = PoliteCacheManager::new("cache");
        let summary =
            execute_run_script(&tmp, Path::new("runs"), &cache).expect("execute run script");
        let _ = fs::remove_file(&tmp);
        assert_eq!(summary.stages_executed, 1);
        assert_eq!(summary.stages_skipped, 1);
        assert_eq!(summary.outcomes[0].status, "ok");
        assert_eq!(summary.outcomes[1].status, "skipped");
    }
}
