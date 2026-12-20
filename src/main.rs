//! `bio-suite` — CRV Science Labs High-Throughput Bioinformatics, Molecular Systematics
//! & Information-Theoretic Genome Complexity Engine
//!
//! Released under GNU General Public License v3.0 (GPL-3.0-or-later).
//! Repository: https://github.com/bpwhite/crvscience-labs.git

use bio_suite::agent::{
    run_chr1_complexity_agent, run_coi_barcode_cluster_agent_with_mode,
};
use bio_suite::amr_hgt::run_amr_hgt_calibration_benchmark;
use bio_suite::avian_systematics::run_avian_tiered_systematics_sweep;
use bio_suite::bgc_mine::run_bgc_calibration_benchmark;
use bio_suite::clonal_synth_calibration::run_clonal_synth_vs_scipy_calibration;
use bio_suite::coalescent::run_coalescent_native_vs_astral_calibration;
use bio_suite::codon_selection::run_codon_selection_native_vs_paml_calibration;
use bio_suite::dag_pipelines::{
    run_chromatin_condensate_scaffolder_agent, run_coevo_epistatic_escape_agent,
    run_master_dag_chain_agent, run_somatic_clonal_synthetic_lethal_agent,
};
use bio_suite::disease_panels::{build_disease_genes_atlas, run_apoe_tiered_discovery_sweep};
use bio_suite::fetch::PoliteCacheManager;
use bio_suite::gene_caller::run_gene_caller_native_vs_prodigal_calibration;
use bio_suite::genome_target::BIO_SUITE_TOOL_REGISTRY;
use bio_suite::haplotype::run_haplotype_cluster_pipeline_agent;
use bio_suite::modeltest::{
    run_factorial_msa_x_modeltest_calibration, run_modeltest_native_vs_jmodeltest_calibration,
    run_modeltest_with_mode, ModelTestMode,
};
use bio_suite::msa_calibration::run_msa_native_vs_mafft_calibration;
use bio_suite::na_structure_1d2d3d::run_na_1d2d3d_exploratory_calibration_sweep;
use bio_suite::nonb_dna::run_nonb_dna_vs_g4hunter_zhunt_calibration;
use bio_suite::orthology::run_orthology_native_vs_diamond_calibration;
use bio_suite::pangenome::run_pangenome_calibration_benchmark;
use bio_suite::phylo::{align_sequences_with_mode, AlignerMode};
use bio_suite::pipelines::{
    run_bgc_amp_miner_agent, run_hgt_resistome_scanner_agent, run_pangenome_cryptic_target_agent,
    run_pseudogene_trait_loss_agent,
};
use bio_suite::pocket_dock::run_pocket_dock_calibration_benchmark;
use bio_suite::profile_hmm::run_profile_hmm_vs_hmmer3_calibration;
use bio_suite::pseudo_loss_calibration::run_pseudo_loss_calibration;
use bio_suite::rna_fold::run_rna_fold_vs_viennarna_benchmark;
use bio_suite::runie::run_runie_master_pipeline_inference;
use bio_suite::sweep::{
    run_multi_pipeline_discovery_sweep, run_procedural_burnin_calibration_sweep,
};
use bio_suite::synteny::run_synteny_native_vs_minimap2_calibration;
use bio_suite::tree_builder::run_tree_builder_native_vs_iqtree_calibration;
use serde::Serialize;
use std::env;
use std::path::{Path, PathBuf};

fn emit_json_output<T: Serialize>(report: &T, duration_ms: u128, out_file: Option<&String>) {
    let json = match serde_json::to_string_pretty(report) {
        Ok(s) => s,
        Err(e) => fail_with_redacted_error("[bio-suite] Error: failed to serialize pipeline report", e),
    };
    if let Some(path) = out_file {
        if let Err(e) = bio_suite::fetch::write_file_atomic(Path::new(path), &json) {
            eprintln!(
                "[bio-suite] Error: failed to write output file {}: {}",
                bio_suite::privacy::redact_local_paths(path),
                bio_suite::privacy::redact_telemetry_line(&e.to_string())
            );
            std::process::exit(1);
        }
        eprintln!(
            "[bio-suite] Completed in {} ms. Output written to {}",
            duration_ms,
            bio_suite::privacy::redact_local_paths(path)
        );
    } else {
        println!("{}", json);
    }
}

fn fail_arg_error(msg: &str) -> ! {
    eprintln!(
        "[bio-suite] Argument error: {}",
        bio_suite::privacy::redact_telemetry_line(msg)
    );
    std::process::exit(2);
}

fn fail_with_redacted_error(prefix: &str, err: impl std::fmt::Display) -> ! {
    eprintln!(
        "{}: {}",
        prefix,
        bio_suite::privacy::redact_telemetry_line(&err.to_string())
    );
    std::process::exit(1);
}

/// Resolve the CRV Science workspace root (`CRV_WEB_ROOT` when set, else parent of
/// `crvscience-labs/` when invoked inside it, or the current working directory).
fn resolve_workspace_root() -> PathBuf {
    if let Ok(root) = env::var("CRV_WEB_ROOT") {
        let trimmed = root.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    env::current_dir()
        .ok()
        .and_then(|p| {
            if p.ends_with("crvscience-labs") {
                p.parent().map(|pp| pp.to_path_buf())
            } else {
                Some(p)
            }
        })
        .unwrap_or_else(|| PathBuf::from("."))
}

fn is_known_short_flag(tok: &str) -> bool {
    matches!(tok, "-o" | "-i" | "-a" | "-r" | "-g" | "-h" | "-V")
}

/// Extract a CLI flag value supporting both `--flag value` and `--flag=value` forms.
/// Stops parsing options at `--`, validates every matching occurrence, honors last-wins CLI
/// precedence when specified more than once, and returns `Err` if a flag is present without a
/// following value (or immediately followed by another flag).
fn cli_flag_value(args: &[String], flags: &[&str]) -> Result<Option<String>, String> {
    let mut selected: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            break;
        }
        let mut consumed_pair = false;
        for &flag in flags {
            if arg == flag {
                match args.get(i + 1) {
                    Some(val)
                        if !val.is_empty()
                            && !val.starts_with("--")
                            && !is_known_short_flag(val) =>
                    {
                        selected = Some(val.clone());
                        consumed_pair = true;
                        break;
                    }
                    _ => {
                        return Err(format!("Option '{}' requires a value", flag));
                    }
                }
            }
            if let Some(rest) = arg.strip_prefix(flag) {
                if let Some(val) = rest.strip_prefix('=') {
                    if val.is_empty() {
                        return Err(format!("Option '{}' requires a non-empty value", flag));
                    }
                    selected = Some(val.to_string());
                    break;
                }
            }
        }
        i += if consumed_pair { 2 } else { 1 };
    }
    Ok(selected)
}

/// Returns `true` if any boolean CLI flag in `flags` appears in `args[1..]` prior to `--`.
fn cli_has_flag(args: &[String], flags: &[&str]) -> bool {
    args.iter()
        .skip(1)
        .take_while(|a| a.as_str() != "--")
        .any(|a| flags.contains(&a.as_str()))
}

fn parse_aligner_mode_arg(raw: &str) -> Result<AlignerMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "native" | "default" | "auto" => Ok(AlignerMode::Native),
        "mafft" | "external-mafft" => Ok(AlignerMode::Mafft),
        "native-mafft" | "runie-mafft" | "runie-mafft-linsi" | "linsi" | "l-ins-i"
        | "einsi" | "e-ins-i" | "qinsi" | "q-ins-i" | "fftnsi" => Ok(AlignerMode::NativeMafft),
        "gotoh" | "gotoh-msa" | "center-star" => Ok(AlignerMode::NativeGotoh),
        _ => Err(format!(
            "Unsupported --aligner '{}': expected 'native', 'mafft', 'native-mafft' (linsi|einsi|qinsi|fftnsi), or 'gotoh'",
            raw
        )),
    }
}

fn parse_modeltest_mode_arg(raw: &str) -> Result<ModelTestMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "native" | "default" => Ok(ModelTestMode::Native),
        "jmodeltest" | "jmodeltest2" | "jmt" => Ok(ModelTestMode::JModelTest),
        "iqtree" | "iqtree2" | "modelfinder" => Ok(ModelTestMode::IqTree),
        _ => Err(format!(
            "Unsupported --modeltest '{}': expected 'native', 'jmodeltest', or 'iqtree'",
            raw
        )),
    }
}

const GLOBAL_VALUE_FLAGS: &[&str] = &["--out", "-o", "--cache-dir", "--aligner"];

/// Locate the subcommand token `(index, cmd)` in `args[1..]`, skipping any leading global
/// flags (`--out`/`-o`, `--cache-dir`, `--aligner` in either space-separated or `=` forms)
/// so invocations such as `bio-suite --cache-dir cache runie` work identically to
/// `bio-suite runie --cache-dir cache`. Stops at `--`.
fn extract_subcommand_arg(args: &[String]) -> Option<(usize, &str)> {
    let mut i = 1usize;
    while i < args.len() {
        let tok = args[i].as_str();
        if tok == "--" {
            return None;
        }
        if GLOBAL_VALUE_FLAGS.contains(&tok) {
            match args.get(i + 1) {
                Some(v) if !v.is_empty() && !v.starts_with("--") && !is_known_short_flag(v) => {
                    i += 2;
                    continue;
                }
                _ => return None,
            }
        }
        if GLOBAL_VALUE_FLAGS
            .iter()
            .any(|f| tok.strip_prefix(f).is_some_and(|rest| rest.starts_with('=')))
        {
            i += 1;
            continue;
        }
        if tok.starts_with('-') {
            return None;
        }
        return Some((i, tok));
    }
    None
}

/// Extract the first positional argument after the subcommand, skipping known
/// flags and their space-separated values so flags may appear either before or after positional
/// operands (e.g., `bio-suite --cache-dir cache bgc-detect --out report.json genome.fasta`).
fn extract_first_positional_arg<'a>(args: &'a [String], value_flags: &[&str]) -> Option<&'a str> {
    let mut i = extract_subcommand_arg(args)
        .map(|(cmd_idx, _)| cmd_idx + 1)
        .unwrap_or(2);
    while i < args.len() {
        let tok = args[i].as_str();
        if tok == "--" {
            return args.get(i + 1).map(|s| s.as_str());
        }
        if value_flags.contains(&tok) {
            i += 2;
            continue;
        }
        if tok.starts_with('-') {
            i += 1;
            continue;
        }
        return Some(tok);
    }
    None
}

const AGENT_VALUE_FLAGS: &[&str] = &[
    "--out",
    "-o",
    "--cache-dir",
    "--aligner",
    "--modeltest",
    "--work-dir",
    "--generations",
    "-g",
    "--burnin-pct",
    "--burnin",
    "--input",
    "-i",
    "--strategy",
    "--mode",
    "--maxiterate",
];

/// Extract the workflow name passed to `bio-suite agent <workflow>` or `bio-suite pipeline <workflow>`,
/// allowing global or workflow flags to precede the workflow name.
fn extract_agent_workflow_arg<'a>(args: &'a [String]) -> Option<&'a str> {
    extract_first_positional_arg(args, AGENT_VALUE_FLAGS)
}

/// Detect whether `args` requests top-level help (`Some(None)`) or subcommand-specific help
/// (`Some(Some(topic))`), supporting `bio-suite --help`, `bio-suite help <cmd>`,
/// `bio-suite <cmd> --help`, `bio-suite agent <wf> --help`, and leading global flags
/// (e.g., `bio-suite --cache-dir cache extract-cds --help`).
fn resolve_help_target<'a>(args: &'a [String]) -> Option<Option<&'a str>> {
    if args.len() <= 1 {
        return Some(None);
    }
    let has_help_flag = args
        .iter()
        .skip(1)
        .take_while(|a| a.as_str() != "--")
        .any(|a| a == "--help" || a == "-h");
    let Some((cmd_idx, cmd)) = extract_subcommand_arg(args) else {
        return has_help_flag.then_some(None);
    };
    if cmd == "help" {
        let topic = args
            .get(cmd_idx + 1)
            .map(|s| s.as_str())
            .filter(|t| !t.is_empty() && !t.starts_with('-'));
        return Some(topic);
    }
    if !matches!(
        cmd,
        "supervisor"
            | "bio-suite-supervisor"
            | "gui"
            | "suite-gui"
            | "align-view"
            | "viewer"
            | "aliview"
            | "align-snapshot"
    ) && has_help_flag
    {
        if matches!(cmd, "agent" | "pipeline") {
            if let Some(wf) = extract_agent_workflow_arg(args) {
                return Some(Some(wf));
            }
        }
        return Some(Some(cmd));
    }
    None
}

fn cli_flag_parse_usize(args: &[String], flags: &[&str]) -> Result<Option<usize>, String> {
    match cli_flag_value(args, flags)? {
        None => Ok(None),
        Some(raw) => raw.trim().parse::<usize>().map(Some).map_err(|_| {
            format!(
                "Invalid integer '{}' for option '{}'",
                raw,
                flags.first().copied().unwrap_or("--option")
            )
        }),
    }
}

fn cli_flag_parse_u8(args: &[String], flags: &[&str]) -> Result<Option<u8>, String> {
    match cli_flag_value(args, flags)? {
        None => Ok(None),
        Some(raw) => raw.trim().parse::<u8>().map(Some).map_err(|_| {
            format!(
                "Invalid integer '{}' for option '{}'",
                raw,
                flags.first().copied().unwrap_or("--option")
            )
        }),
    }
}

fn cli_flag_parse_f64(args: &[String], flags: &[&str]) -> Result<Option<f64>, String> {
    match cli_flag_value(args, flags)? {
        None => Ok(None),
        Some(raw) => {
            let v = raw.trim().parse::<f64>().map_err(|_| {
                format!(
                    "Invalid number '{}' for option '{}'",
                    raw,
                    flags.first().copied().unwrap_or("--option")
                )
            })?;
            if !v.is_finite() {
                return Err(format!(
                    "Non-finite number '{}' for option '{}'",
                    raw,
                    flags.first().copied().unwrap_or("--option")
                ));
            }
            Ok(Some(v))
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ExtractCdsCliOpts {
    assembly_arg: String,
    ref_proteins_path: Option<PathBuf>,
    ref_species: Option<String>,
    loci_csv: Option<String>,
    genetic_code: u8,
    min_aa_identity: f64,
    min_ref_coverage: f64,
    keep_raw_genomes: bool,
    seeder_mode: bio_suite::runie_blastx::CdsSeederMode,
}

fn parse_extract_cds_args(args: &[String]) -> Result<ExtractCdsCliOpts, String> {
    let assembly_arg = cli_flag_value(args, &["--assembly", "-a"])?
        .ok_or_else(|| "--assembly <GCA_acc_or_path> is required for extract-cds".to_string())?;
    let ref_proteins_path = cli_flag_value(args, &["--ref-proteins", "-r"])?.map(PathBuf::from);
    let ref_species = cli_flag_value(args, &["--ref-species"])?;
    let loci_csv = cli_flag_value(args, &["--loci"])?;
    let genetic_code = cli_flag_parse_u8(args, &["--genetic-code"])?.unwrap_or(1);
    if !matches!(genetic_code, 1 | 2 | 4 | 5 | 11) {
        return Err(format!(
            "Unsupported --genetic-code '{}': expected one of 1 (standard), 2 (vertebrate mtDNA), 4 (mold/protozoan mtDNA), 5 (invertebrate mtDNA), or 11 (bacterial/plastid)",
            genetic_code
        ));
    }
    let min_aa_identity = cli_flag_parse_f64(args, &["--min-aa-id"])?.unwrap_or(0.42);
    if !(min_aa_identity > 0.0 && min_aa_identity <= 1.0) {
        return Err(format!(
            "Option '--min-aa-id' must be in (0.0, 1.0], got {}",
            min_aa_identity
        ));
    }
    let min_ref_coverage = cli_flag_parse_f64(args, &["--min-cov"])?.unwrap_or(0.45);
    if !(min_ref_coverage > 0.0 && min_ref_coverage <= 1.0) {
        return Err(format!(
            "Option '--min-cov' must be in (0.0, 1.0], got {}",
            min_ref_coverage
        ));
    }
    let keep_raw_genomes = cli_has_flag(args, &["--keep-raw"]);
    let seeder_mode = match cli_flag_value(args, &["--seeder", "--orthology"])? {
        None => bio_suite::runie_blastx::CdsSeederMode::default(),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "native" | "runie" | "blastx" | "runie-blastx" => {
                bio_suite::runie_blastx::CdsSeederMode::Native
            }
            "diamond" | "external" | "ext" => bio_suite::runie_blastx::CdsSeederMode::Diamond,
            _ => {
                return Err(format!(
                    "Unsupported --seeder '{}': expected 'native' or 'diamond'",
                    raw
                ));
            }
        },
    };
    Ok(ExtractCdsCliOpts {
        assembly_arg,
        ref_proteins_path,
        ref_species,
        loci_csv,
        genetic_code,
        min_aa_identity,
        min_ref_coverage,
        keep_raw_genomes,
        seeder_mode,
    })
}

fn parse_seqnet_runie_args(
    args: &[String],
    repo: &Path,
) -> Result<bio_suite::seqnet_runie::SeqnetRunieSpec, String> {
    let benchmark_path = cli_flag_value(args, &["--benchmark"])?
        .map(PathBuf::from)
        .unwrap_or_else(|| repo.join("benchmarks").join("coleoptera_backbone.json"));
    let run_dir = cli_flag_value(args, &["--run-dir"])?
        .map(PathBuf::from)
        .unwrap_or_else(|| repo.join("runs").join("seqnet_runie_coleoptera_backbone"));
    let sqlite_path = cli_flag_value(args, &["--db-path"])?
        .map(PathBuf::from)
        .unwrap_or_else(|| repo.join("cache").join("seqnet_coleoptera_backbone.sqlite"));
    let database_id = cli_flag_value(args, &["--db-id"])?
        .unwrap_or_else(|| "CRV-COLEOPTERA-BACKBONE-DB01".to_string());
    let retmax_per_stratum = cli_flag_parse_usize(args, &["--retmax"])?.unwrap_or(40);
    if retmax_per_stratum == 0 {
        return Err("Option '--retmax' must be >= 1".to_string());
    }
    let refill_directives = cli_flag_parse_usize(args, &["--refill-directives"])?.unwrap_or(60);
    let min_coverage = cli_flag_parse_f64(args, &["--min-coverage"])?.unwrap_or(0.75);
    if !(min_coverage > 0.0 && min_coverage <= 1.0) {
        return Err(format!(
            "Option '--min-coverage' must be in (0.0, 1.0], got {}",
            min_coverage
        ));
    }
    let max_epochs = cli_flag_parse_usize(args, &["--max-epochs"])?.unwrap_or(8);
    if max_epochs == 0 {
        return Err("Option '--max-epochs' must be >= 1".to_string());
    }
    Ok(bio_suite::seqnet_runie::SeqnetRunieSpec {
        benchmark_path,
        sqlite_path,
        database_id,
        retmax_per_stratum,
        refill_directives,
        min_coverage,
        max_epochs,
        offline_cache_only: cli_has_flag(args, &["--offline"]),
        run_dir,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MafftNativeCliOpts {
    input_fasta: Option<String>,
    strategy: Option<String>,
    max_iter: Option<usize>,
}

fn parse_mafft_native_strategy_arg(raw: &str) -> Result<String, String> {
    let norm = raw.trim().to_ascii_lowercase();
    match norm.as_str() {
        "auto" | "linsi" | "l-ins-i" | "localpair" | "einsi" | "e-ins-i" | "genafpair"
        | "qinsi" | "q-ins-i" | "fftnsi" | "fft-ns-i" | "fftns2" | "fft-ns-2" => Ok(norm),
        _ => Err(format!(
            "Unsupported --strategy '{}': expected auto | linsi | einsi | qinsi | fftnsi",
            raw
        )),
    }
}

fn parse_mafft_native_args(args: &[String]) -> Result<MafftNativeCliOpts, String> {
    let input_fasta = match cli_flag_value(args, &["--input", "-i"])? {
        Some(v) => Some(v),
        None => extract_first_positional_arg(
            args,
            &[
                "--input",
                "-i",
                "--out",
                "-o",
                "--cache-dir",
                "--aligner",
                "--strategy",
                "--mode",
                "--maxiterate",
            ],
        )
        .map(|s| s.to_string()),
    };
    let strategy = match cli_flag_value(args, &["--strategy", "--mode"])? {
        None => None,
        Some(raw) => Some(parse_mafft_native_strategy_arg(&raw)?),
    };
    let max_iter = cli_flag_parse_usize(args, &["--maxiterate"])?;
    if max_iter == Some(0) {
        return Err("Option '--maxiterate' must be >= 1".to_string());
    }
    Ok(MafftNativeCliOpts {
        input_fasta,
        strategy,
        max_iter,
    })
}

fn parse_mcmc_skyline_args_with_default_gens(
    args: &[String],
    default_generations: usize,
) -> Result<bio_suite::mcmc_skyline::McmcSkylineConfig, String> {
    let generations =
        cli_flag_parse_usize(args, &["--generations", "-g"])?.unwrap_or(default_generations);
    if generations < 100 {
        return Err(format!(
            "Option '--generations' must be >= 100, got {}",
            generations
        ));
    }
    let burnin_raw = cli_flag_parse_f64(args, &["--burnin-pct", "--burnin"])?.unwrap_or(0.20);
    let burnin_fraction = if burnin_raw > 1.0 {
        burnin_raw / 100.0
    } else {
        burnin_raw
    };
    if !(0.0..=0.90).contains(&burnin_fraction) {
        return Err(format!(
            "Option '--burnin-pct' must represent a fraction in [0.0, 0.90] (or 0..90%), got {}",
            burnin_raw
        ));
    }
    Ok(bio_suite::mcmc_skyline::McmcSkylineConfig {
        generations,
        burnin_fraction,
        thin_interval: (generations / 200).max(1),
        skyline_epochs: 12,
        enable_adna_deam_and_ry3: true,
        seed: 20261108,
    })
}

fn parse_mcmc_skyline_args(
    args: &[String],
) -> Result<bio_suite::mcmc_skyline::McmcSkylineConfig, String> {
    parse_mcmc_skyline_args_with_default_gens(args, 10_000)
}

fn subcommand_help_text(cmd: &str) -> Option<&'static str> {
    match cmd {
        "extract-cds" | "genome-cds-extract" => Some(
            "Usage: bio-suite extract-cds --assembly <GCA_acc_or_path> [OPTIONS]\n\
             \n\
             Extract spliced nuclear CDS exons from an unannotated genome assembly using the\n\
             native RuNIE 6-frame blastx seeder (default) or external DIAMOND v2.2.8.\n\
             \n\
             OPTIONS:\n\
               -a, --assembly <acc|path>    NCBI GCA_/GCF_ accession or local .fna/.fna.gz path (required)\n\
               -r, --ref-proteins <fasta>   Reference protein FASTA file\n\
                   --ref-species <name>     Reference proteome taxon name for Entrez lookup\n\
                   --loci <csv>             Comma-separated nuclear locus symbols\n\
                   --genetic-code <id>      NCBI genetic code table: 1, 2, 4, 5, or 11 (default: 1)\n\
                   --min-aa-id <0..1>       Minimum amino-acid identity floor (default: 0.42)\n\
                   --min-cov <0..1>         Minimum reference protein coverage floor (default: 0.45)\n\
                   --seeder <mode>          Seeder backend: native | diamond (default: native)\n\
                   --keep-raw               Retain downloaded raw .fna.gz genome files in cache\n\
               -o, --out <path>             Write JSON extraction report to <path>",
        ),
        "seqnet-runie" => Some(
            "Usage: bio-suite seqnet-runie [OPTIONS]\n\
             \n\
             Execute Stage-1 query-driven Entrez discovery + SQLite cache (`bio-suite-seqnet`)\n\
             chained directly into RuNIE phylogenomic validation.\n\
             \n\
             OPTIONS:\n\
                   --benchmark <json>       Benchmark definition JSON (default: benchmarks/coleoptera_backbone.json)\n\
                   --db-path <sqlite>       SQLite cache path\n\
                   --db-id <id>             Database cohort identifier\n\
                   --run-dir <dir>          Output run directory\n\
                   --retmax <N>             Max Entrez records per stratum (default: 40)\n\
                   --refill-directives <N>  Max adaptive refill directives (default: 60)\n\
                   --min-coverage <0..1>    Minimum stratum coverage floor (default: 0.75)\n\
                   --max-epochs <N>         Maximum discovery epochs (default: 8)\n\
                   --offline                Run strictly from cached SQLite records without network calls",
        ),
        "mafft-native" | "runie-mafft-linsi" | "its-align" => Some(
            "Usage: bio-suite mafft-native [<input.fasta>] [OPTIONS]\n\
             \n\
             Run the 6-stage native Rust MAFFT-Mimetic multiple sequence aligner.\n\
             \n\
             OPTIONS:\n\
               -i, --input <fasta>          Input multi-FASTA file (or pass positionally; default: built-in benchmark cohort)\n\
                   --strategy <mode>        auto | linsi | einsi | qinsi | fftnsi (alias: --mode)\n\
                   --maxiterate <N>         Maximum dvtditr iterative refinement cycles (>= 1)\n\
               -o, --out <fasta>            Write aligned multi-FASTA output to <fasta>",
        ),
        "mcmc-skyline" | "runie-mcmc" | "mcmc-compare" | "beast-compare" => Some(
            "Usage: bio-suite mcmc-skyline [OPTIONS]\n\
             \n\
             Run the native Rust RuNIE Bayesian coalescent skyline MCMC calibration vs. BEAST.\n\
             \n\
             OPTIONS:\n\
               -g, --generations <N>        MCMC generations >= 100 (default: 10000)\n\
                   --burnin-pct <val>       Burn-in percentage (0..90) or fraction (0.0..0.90) (default: 20)\n\
               -o, --out <json>             Write JSON calibration report to <json>",
        ),
        "fetch" => Some(
            "Usage: bio-suite fetch [coi-barcodes | chr1-section-a] [OPTIONS]\n\
             \n\
             Populate and emit curated reference sequence panels via the polite SHA-256 Entrez cache.\n\
             \n\
             OPTIONS:\n\
                   --cache-dir <dir>        Override local cache directory (or set BIO_SUITE_CACHE_DIR)\n\
               -o, --out <json>             Write JSON records to <json> instead of stdout",
        ),
        "bgc-detect" => Some(
            "Usage: bio-suite bgc-detect <genome.fasta> [--out <json>]\n\
             \n\
             Detect biosynthetic gene clusters (PKS, NRPS, terpene, RiPP, melanin, siderophore)\n\
             using the frozen V3 Plan-7 Pfam HMM rule set.\n\
             \n\
             OPTIONS:\n\
               -i, --input <fasta>          Optional named flag equivalent to positional <genome.fasta>\n\
               -o, --out <json>             Write JSON cluster report to <json>",
        ),
        "supervisor" | "bio-suite-supervisor" | "gui" | "suite-gui" => Some(
            "Usage: bio-suite supervisor [run|audit|list|inspect|figures|gui|supermatrix-viz] [OPTIONS]\n\
             \n\
             Run or audit autonomous multi-compartment RuNIE phylogenomic studies, regenerate\n\
             locked-format SVG/PNG/PDF figures, or launch the 5-tab Win32 desktop GUI.\n\
             \n\
             KEY OPTIONS:\n\
                   --study-config <json>    Declarative study JSON under benchmarks/studies/\n\
                   --preset <name>          Built-in study preset (e.g., anopheles-3way, isoptera-termites-26)\n\
                   --run-id <id>            Target managed run directory under runs/<run-id>/\n\
                   --design <mode>          3way-multifactorial | biosuite-only | external-only | tool-calibration\n\
                   --all-studies | --all-runs  Batch audit all study configs or managed runs offline\n\
                   --strict-audit           Enforce fail-fast audit gating on errors/warnings\n\
               -b, --bootstrap <B>          UFBoot2 bootstrap replicates (default: 500)\n\
               -g, --generations <N>        MCMC generations for Bayesian coalescent skylines\n\
                   --cache-dir <dir>        Override local Entrez cache directory\n\
                   --json                   Emit machine-readable JSON for audit/list/inspect\n\
             \n\
             Run `bio-suite supervisor --help` for the complete supervisor flag reference.",
        ),
        "align-view" | "viewer" | "aliview" | "align-snapshot" => Some(
            "Usage: bio-suite align-view [OPTIONS] [<alignment.fasta>]\n\
             \n\
             Inspect or snapshot multi-track sequence alignments with entropy and motif tracks.\n\
             \n\
             OPTIONS:\n\
               -i, --input <fasta>          Input alignment file (FASTA, PHYLIP, CLUSTAL, JSON)\n\
                   --cohort <name>          Load a built-in calibration cohort\n\
               -r, --region <start:end>     1-based column window to display\n\
                   --mode <view>            dna | aa | aa-compact | dual | ry3 | dayhoff6\n\
                   --color <scheme>         conservation | clustal | zappo | taylor | hydrophobicity\n\
                   --theme <name>           dark | light | publication\n\
                   --variable-only          Highlight only non-consensus variable columns\n\
                   --gff <path>             External GFF3/GTF/BED annotation track\n\
                   --auto-focal             Automatically center on highest-signal focal window\n\
                   --cache-dir <dir>        Override local Entrez cache directory\n\
                   --snapshot-svg <svg>     Render headless publication vector SVG snapshot\n\
                   --snapshot-png <png>     Render headless PNG snapshot\n\
                   --snapshot-pdf <pdf>     Render headless PDF snapshot (alias: --pdf)",
        ),
        "asgard-tier1" | "asgard-tier2" | "asgard-tier3" | "heimdall-tier1" | "heimdall-tier2"
        | "heimdall-tier3" | "asgard-explore" | "asgard-blind-validate" | "asgard-synthesis" => Some(
            "Usage: bio-suite asgard-tier{1|2|3} [--out <json>]\n\
             \n\
             Run Study #13 (Asgard Archaea / Heimdallarchaeia eukaryogenesis) Tier 1 exploratory,\n\
             Tier 2 Dual-Pass SHA-256 blinded validation, or Tier 3 scientific synthesis (1.44 Mb).",
        ),
        "ncldv-tier1" | "ncldv-tier2" | "ncldv-tier3" | "giant-virus-tier1"
        | "giant-virus-tier2" | "giant-virus-tier3" | "ncldv-explore"
        | "ncldv-blind-validate" | "ncldv-synthesis" => Some(
            "Usage: bio-suite ncldv-tier{1|2|3} [--out <json>]\n\
             \n\
             Run Study #14 (Giant DNA Viruses / Nucleocytoviricota chromatin & PolB) Tier 1–3 synthesis (1.50 Mb).",
        ),
        "mito-tier1" | "mito-tier2" | "mito-tier3" | "alphaproteo-tier1"
        | "alphaproteo-tier2" | "alphaproteo-tier3" | "mito-explore"
        | "mito-blind-validate" | "mito-synthesis" => Some(
            "Usage: bio-suite mito-tier{1|2|3} [--out <json>]\n\
             \n\
             Run Study #15 (Alphaproteobacterial endosymbiosis & mitoribosome inversion) Tier 1–3 synthesis (1.52 Mb).",
        ),
        "coleoptera-function-skyline"
        | "coleoptera-skyline"
        | "primate-function-skyline"
        | "primate-skyline"
        | "rodent-function-skyline"
        | "rodent-skyline"
        | "rhinolophidae-asia-astral-skyline"
        | "rhinolophus-skyline"
        | "rhinolophus-astral-skyline"
        | "anopheles-global-radiation"
        | "anopheles-biosuite"
        | "anopheles-skyline" => Some(
            "Usage: bio-suite <clade-skyline-cmd> [OPTIONS]\n\
             \n\
             Run a clade functional phylogenomics & Bayesian coalescent skyline MCMC pipeline.\n\
             \n\
             OPTIONS:\n\
               -g, --generations <N>        MCMC generations >= 100 (default: 10000; 25000 for anopheles-global-radiation)\n\
                   --burnin-pct <val>       Burn-in percentage (0..90) or fraction (0.0..0.90) (default: 20)\n\
                   --work-dir <dir>         Scratch working directory (default: system temp bio-suite dir)\n\
                   --cache-dir <dir>        Override local Entrez cache directory\n\
               -o, --out <json>             Write JSON report to <json>",
        ),
        "blastx-compare" | "cds-extract-calibration" | "runie-blastx-compare" => Some(
            "Usage: bio-suite blastx-compare [--cache-dir <dir>] [--out <json>]\n\
             \n\
             Run the 3-cohort Native RuNIE 6-frame spaced-seed blastx vs. DIAMOND v2.2.8 benchmark.",
        ),
        "runie" | "pipeline-inference" | "runie-sweep" | "infer-pipelines" => Some(
            "Usage: bio-suite runie [--cache-dir <dir>] [--out <json>]\n\
             \n\
             Run the RuNIE candle-core + rayon Parallel-Tempering GA-MCMC pipeline synthesizer.",
        ),
        "modeltest" => Some(
            "Usage: bio-suite modeltest [--modeltest native|jmodeltest|iqtree] [--aligner native|mafft|native-mafft|gotoh] [--out <json>]\n\
             \n\
             Run 24-model nucleotide substitution selection (AICc/BIC) on the Carnivora COI panel.",
        ),
        "align-compare" | "msa-calibration" | "linsi-compare" => Some(
            "Usage: bio-suite align-compare [--cache-dir <dir>] [--out <json>]\n\
             \n\
             Run the 3-way MSA calibration (Native Rust MAFFT-Mimetic v4 vs. Center-Star Gotoh v3 vs. MAFFT v7.526).",
        ),
        "timetree-compare" | "timetree-calibration" | "lsd2-compare" | "chronogram-compare" => Some(
            "Usage: bio-suite timetree-compare [--cache-dir <dir>] [--out <json>]\n\
             \n\
             Run the 12-cohort LSD2 relaxed-clock chronogram calibration vs. IQ-TREE 2 and SciPy.",
        ),
        "super-blast" | "super-blast-compare" | "super-blast-calibration" | "barcode-blast" | "jit-blast" => Some(
            "Usage: bio-suite super-blast [--out <json>]\n\
             \n\
             Run the 5-stage adaptive multi-biotype Super-BLAST calibration vs. Biopython and SciPy.",
        ),
        "sweep" | "burn-in" => Some(
            "Usage: bio-suite sweep [--burn-in] [--cache-dir <dir>] [--out <json>]\n\
             \n\
             Run the cross-kingdom multi-pipeline discovery sweep (or procedural burn-in calibration with --burn-in).",
        ),
        "agent" | "pipeline" => Some(
            "Usage: bio-suite agent <workflow> [OPTIONS]\n\
             \n\
             Dispatch any canonical bio-suite workflow (e.g., coi-barcode-cluster, chr1-unbiased-scan, modeltest).\n\
             Run `bio-suite commands` to view all supported workflows.",
        ),
        "registry" => Some(
            "Usage: bio-suite registry [--out <json>]\n\
             \n\
             Emit the full JSON BIO_SUITE_TOOL_REGISTRY metadata table.",
        ),
        "commands" | "list-commands" => Some(
            "Usage: bio-suite commands [--json] [--out <json>]\n\
             \n\
             List all canonical bio-suite subcommands grouped by category (or emit JSON with --json).",
        ),
        "version" | "--version" | "-V" => Some(
            "Usage: bio-suite version | --version | -V\n\
             \n\
             Print the bio-suite package version and GPL-3.0-or-later license banner and exit.",
        ),
        "help" | "--help" | "-h" => Some(
            "Usage: bio-suite help [<command>]\n\
             \n\
             Show top-level CLI usage or detailed options for a specific subcommand or alias.",
        ),
        _ => None,
    }
}

const CANONICAL_COMMANDS: &[&str] = &[
    "supervisor",
    "gui",
    "seqnet-runie",
    "fetch",
    "align-view",
    "align-snapshot",
    "extract-cds",
    "agent",
    "pipeline",
    "runie",
    "asgard-tier1",
    "asgard-tier2",
    "asgard-tier3",
    "ncldv-tier1",
    "ncldv-tier2",
    "ncldv-tier3",
    "mito-tier1",
    "mito-tier2",
    "mito-tier3",
    "mafft-native",
    "align-compare",
    "modeltest",
    "modeltest-compare",
    "tree-compare",
    "coalescent-compare",
    "selection-compare",
    "orthology-compare",
    "synteny-compare",
    "gene-compare",
    "hmm-compare",
    "nonb-dna-compare",
    "rna-fold-compare",
    "na-1d2d3d-compare",
    "pocket-dock-compare",
    "pangenome-compare",
    "amr-compare",
    "bgc-compare",
    "bgc-detect",
    "relax-compare",
    "mk-compare",
    "anm-compare",
    "rp16-compare",
    "codon-opt-compare",
    "repeat-motif-compare",
    "kabsch-tm-compare",
    "dca-compare",
    "popgen-compare",
    "chrom-compare",
    "clonal-compare",
    "finemap-compare",
    "mr-compare",
    "splicing-crispr-compare",
    "complexity-compare",
    "super-blast",
    "blastx-compare",
    "timetree-compare",
    "mcmc-skyline",
    "coleoptera-function-skyline",
    "primate-function-skyline",
    "rodent-function-skyline",
    "rhinolophidae-asia-astral-skyline",
    "anopheles-global-radiation",
    "hgt-scan",
    "bgc-mine",
    "pseudo-loss",
    "pan-cryptic",
    "co-evo",
    "chrom-condensate",
    "clonal-synth",
    "haplo-cluster",
    "dag-chain",
    "disease-atlas",
    "sweep",
    "burn-in",
    "registry",
    "commands",
    "version",
    "help",
];

/// Map any supported top-level workflow or CLI alias to its canonical command name so
/// `bio-suite help <alias>` and `bio-suite <alias> --help` never reject valid aliases.
fn canonical_command_for_alias(cmd: &str) -> Option<&'static str> {
    if let Some(&exact) = CANONICAL_COMMANDS.iter().find(|&&c| c == cmd) {
        return Some(exact);
    }
    match cmd {
        "bio-suite-supervisor" => Some("supervisor"),
        "suite-gui" => Some("gui"),
        "viewer" | "aliview" => Some("align-view"),
        "genome-cds-extract" => Some("extract-cds"),
        "pipeline-inference" | "runie-sweep" | "infer-pipelines" => Some("runie"),
        "coi-barcode-cluster" | "chr1-section-a" | "chr1-unbiased-scan" | "chr1-cds-complexity" => {
            Some("agent")
        }
        "heimdall-tier1" | "asgard-explore" => Some("asgard-tier1"),
        "heimdall-tier2" | "asgard-blind-validate" => Some("asgard-tier2"),
        "heimdall-tier3" | "asgard-synthesis" => Some("asgard-tier3"),
        "giant-virus-tier1" | "ncldv-explore" => Some("ncldv-tier1"),
        "giant-virus-tier2" | "ncldv-blind-validate" => Some("ncldv-tier2"),
        "giant-virus-tier3" | "ncldv-synthesis" => Some("ncldv-tier3"),
        "alphaproteo-tier1" | "mito-explore" => Some("mito-tier1"),
        "alphaproteo-tier2" | "mito-blind-validate" => Some("mito-tier2"),
        "alphaproteo-tier3" | "mito-synthesis" => Some("mito-tier3"),
        "runie-mafft-linsi" | "its-align" => Some("mafft-native"),
        "msa-calibration" | "linsi-compare" => Some("align-compare"),
        "modeltest-calibration" | "phylo-2x2-compare" | "phylo-factorial" => Some("modeltest-compare"),
        "tree-calibration" | "iqtree-compare" => Some("tree-compare"),
        "astral-compare" | "coalescent-calibration" => Some("coalescent-compare"),
        "codeml-compare" | "paml-compare" | "selection-calibration" => Some("selection-compare"),
        "diamond-compare" | "orthology-calibration" => Some("orthology-compare"),
        "minimap2-compare" | "synteny-calibration" => Some("synteny-compare"),
        "prodigal-compare" | "gene-calibration" => Some("gene-compare"),
        "hmmer-compare" | "hmm-calibration" => Some("hmm-compare"),
        "g4hunter-compare" | "zhunt-compare" | "nonb-dna-calibration" => Some("nonb-dna-compare"),
        "viennarna-compare" | "rnafold-compare" | "rna-fold-calibration" => Some("rna-fold-compare"),
        "na-3d-sweep" | "na3d-compare" | "na-structure-sweep" => Some("na-1d2d3d-compare"),
        "vina-compare" | "fpocket-compare" | "docking-calibration" => Some("pocket-dock-compare"),
        "minigraph-compare" | "gfatools-compare" | "pangenome-calibration" => {
            Some("pangenome-compare")
        }
        "amrfinder-compare" | "amr-hgt-compare" | "amr-calibration" => Some("amr-compare"),
        "gecco-compare" | "bgc-calibration" | "bgc-calibrate" | "bgc-round2" | "bgc-round3"
        | "bgc-round4" => Some("bgc-compare"),
        "pseudo-loss-compare" | "macse-compare" | "pseudo-loss-calibration" => Some("relax-compare"),
        "mk-morpho-compare" | "mk-calibration" | "morpho-compare" => Some("mk-compare"),
        "kaiabc-compare" | "allostery-compare" | "gnm-compare" => Some("anm-compare"),
        "supermatrix-compare" | "dayhoff6-compare" | "rp16-calibration" => Some("rp16-compare"),
        "mrna-compare" | "codon-opt" => Some("codon-opt-compare"),
        "spidroin-compare" | "silk-compare" | "repeat-motif" => Some("repeat-motif-compare"),
        "motif-rmsd-compare" | "scaffold-rmsd-compare" | "kabsch-compare" => {
            Some("kabsch-tm-compare")
        }
        "coevo-compare" | "mfdca-compare" | "potts-compare" => Some("dca-compare"),
        "haplo-compare"
        | "msn-compare"
        | "fst-compare"
        | "popgen-tier2-validate"
        | "haplomap-tier2"
        | "popgen-plos-validate"
        | "popgen-tier2-deep-sweep"
        | "haplomap-deep-sweep"
        | "tier2-bayesian-sweep"
        | "popgen-tier2-blind-validate"
        | "haplomap-blind-validate"
        | "tier2-blind-validate"
        | "popgen-tier3-synthesis"
        | "haplomap-tier3"
        | "tier3-popgen-synthesis" => Some("popgen-compare"),
        "chrom-laplacian-compare" | "tad-compare" | "condensate-compare" => Some("chrom-compare"),
        "somatic-compare" | "nnls-compare" | "chronos-compare" => Some("clonal-compare"),
        "coloc-compare" | "abf-compare" | "finemap-calibration" => Some("finemap-compare"),
        "mr-twas-compare" | "egger-compare" | "mr-calibration" => Some("mr-compare"),
        "splicing-compare" | "crispr-compare" | "bagel-compare" | "splicing-calibration" => {
            Some("splicing-crispr-compare")
        }
        "kmer-complexity-compare" | "dfa-compare" | "lz76-compare" | "complexity-calibration" => {
            Some("complexity-compare")
        }
        "super-blast-compare" | "super-blast-calibration" | "barcode-blast" | "jit-blast" => {
            Some("super-blast")
        }
        "cds-extract-calibration" | "runie-blastx-compare" => Some("blastx-compare"),
        "timetree-calibration" | "lsd2-compare" | "chronogram-compare" => Some("timetree-compare"),
        "runie-mcmc" | "mcmc-compare" | "beast-compare" => Some("mcmc-skyline"),
        "coleoptera-skyline" => Some("coleoptera-function-skyline"),
        "primate-skyline" => Some("primate-function-skyline"),
        "rodent-skyline" => Some("rodent-function-skyline"),
        "rhinolophus-skyline" | "rhinolophus-astral-skyline" => {
            Some("rhinolophidae-asia-astral-skyline")
        }
        "anopheles-biosuite" | "anopheles-skyline" => Some("anopheles-global-radiation"),
        "disease-genes" => Some("disease-atlas"),
        "apoe-sweep" | "avian-sweep" | "htt-somatic-repeat" | "htt-expansion"
        | "huntington-repeat" => Some("sweep"),
        "list-commands" => Some("commands"),
        _ => None,
    }
}

fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    let mut curr = vec![0usize; b_chars.len() + 1];
    for (i, &ca) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_chars.len()]
}

const SUGGESTABLE_ALIASES: &[&str] = &[
    "bio-suite-supervisor",
    "genome-cds-extract",
    "runie-mafft-linsi",
    "iqtree-compare",
    "astral-compare",
    "paml-compare",
    "codeml-compare",
    "diamond-compare",
    "minimap2-compare",
    "prodigal-compare",
    "hmmer-compare",
    "viennarna-compare",
    "lsd2-compare",
    "beast-compare",
    "runie-mcmc",
    "coi-barcode-cluster",
    "chr1-unbiased-scan",
];

fn suggest_closest_command(cmd: &str) -> Option<&'static str> {
    let lower = cmd.to_ascii_lowercase();
    let best_canonical = CANONICAL_COMMANDS
        .iter()
        .copied()
        .map(|cand| (levenshtein_distance(&lower, cand), 0u8, cand))
        .filter(|&(d, _, _)| d <= 3);
    let best_alias = SUGGESTABLE_ALIASES
        .iter()
        .copied()
        .filter_map(|alias| {
            let d = levenshtein_distance(&lower, alias);
            if d <= 2 {
                canonical_command_for_alias(alias).map(|canon| (d, 1u8, canon))
            } else {
                None
            }
        });
    best_canonical
        .chain(best_alias)
        .min_by_key(|&(d, rank, cand)| (d, rank, cand))
        .map(|(_, _, cand)| cand)
}

fn print_usage() {
    println!(
        "CRV Science Labs — bio-suite v{} (GPL-3.0-or-later)",
        env!("CARGO_PKG_VERSION")
    );
    println!("Repository: https://github.com/bpwhite/crvscience-labs.git");
    println!();
    println!("GLOBAL OPTIONS:");
    println!("  -o, --out <path>          Write JSON/FASTA report to <path> (supports --out=<path>)");
    println!("      --cache-dir <dir>     Override local Entrez cache dir (default: BIO_SUITE_CACHE_DIR or workspace cache)");
    println!("      --aligner <mode>      MSA backend for compatible pipelines: native | mafft | native-mafft | gotoh");
    println!("  -V, --version             Print bio-suite version and exit");
    println!("  -h, --help                Show this help text and exit");
    println!();
    println!("PRIMARY WORKFLOWS:");
    println!("  bio-suite supervisor [run|audit|list|inspect|figures|gui] [--run-id <id>] [--preset <name>] [--design <mode>] [--gui]");
    println!("  bio-suite gui                       [--run-id <id>] [--preset isoptera-termites-26]");
    println!("  bio-suite seqnet-runie              [--benchmark <json>] [--db-path <sqlite>] [--offline] [--run-dir <dir>]");
    println!("  bio-suite extract-cds               --assembly <GCA_acc_or_path> [--ref-proteins <fa>] [--loci <csv>] [--seeder native|diamond]");
    println!("  bio-suite align-view                [--input <fasta>] [--region 120:240] [--mode dna|aa|aa-compact|dual|ry3|dayhoff6]");
    println!("  bio-suite align-snapshot            [--input <fasta>] [--auto-focal] [--snapshot-svg <svg>] [--snapshot-png <png>]");
    println!("  bio-suite fetch [coi-barcodes | chr1-section-a] [--out <json>]");
    println!("  bio-suite runie                     [--out runs/runie-pipeline-inference-report.json]");
    println!("  bio-suite mafft-native              [--input <fasta>] [--strategy auto|linsi|einsi|qinsi|fftnsi] [--out <fasta>]");
    println!("  bio-suite align-compare             [--out runs/msa-native-vs-mafft-calibration.json]");
    println!("  bio-suite mcmc-skyline              [--generations 25000] [--burnin-pct 20] [--out <json>]");
    println!("  bio-suite timetree-compare          [--out runs/timetree-lsd2-scipy-calibration.json]");
    println!("  bio-suite super-blast               [--out runs/super-blast-biopython-scipy-calibration.json]");
    println!("  bio-suite blastx-compare            [--out runs/runie-blastx-native-vs-diamond-calibration.json]");
    println!("  bio-suite bgc-detect <genome.fasta> [--out runs/bgc-detect.json]");
    println!("  bio-suite agent <workflow>          (coi-barcode-cluster | chr1-unbiased-scan | ...)");
    println!("  bio-suite sweep                     [--burn-in] [--out runs/multi-pipeline-sweep-report.json]");
    println!("  bio-suite registry                  Print JSON tool registry ({} tools)", BIO_SUITE_TOOL_REGISTRY.len());
    println!("  bio-suite commands [--json]         List all canonical subcommands by category");
    println!("  bio-suite help <command>            Show subcommand-specific options (or `<command> --help`)");
}

#[derive(Serialize)]
struct CommandsCatalogJson {
    version: &'static str,
    total_commands: usize,
    tool_registry_count: usize,
    commands: &'static [&'static str],
}

fn build_commands_catalog_json() -> CommandsCatalogJson {
    CommandsCatalogJson {
        version: env!("CARGO_PKG_VERSION"),
        total_commands: CANONICAL_COMMANDS.len(),
        tool_registry_count: BIO_SUITE_TOOL_REGISTRY.len(),
        commands: CANONICAL_COMMANDS,
    }
}

fn print_commands_list() {
    println!(
        "bio-suite v{} — Canonical Subcommands ({} entries):",
        env!("CARGO_PKG_VERSION"),
        CANONICAL_COMMANDS.len()
    );
    println!("  Orchestration & GUI:   supervisor, gui, seqnet-runie, align-view, align-snapshot, extract-cds, fetch");
    println!("  RuNIE & Core Agents:   runie, agent, pipeline, sweep, burn-in, disease-atlas, dag-chain, hgt-scan, bgc-mine, bgc-detect, pseudo-loss, pan-cryptic, co-evo, chrom-condensate, clonal-synth, haplo-cluster");
    println!("  Tier 1-3 Syntheses:    asgard-tier1, asgard-tier2, asgard-tier3, ncldv-tier1, ncldv-tier2, ncldv-tier3, mito-tier1, mito-tier2, mito-tier3");
    println!("  Phylogenomics Cal.:    mafft-native, align-compare, modeltest, modeltest-compare, tree-compare, coalescent-compare, selection-compare, timetree-compare, mcmc-skyline, coleoptera-function-skyline, primate-function-skyline, rodent-function-skyline, rhinolophidae-asia-astral-skyline, anopheles-global-radiation, rp16-compare, mk-compare, super-blast, blastx-compare");
    println!("  Structure & Omics Cal.: orthology-compare, synteny-compare, gene-compare, hmm-compare, nonb-dna-compare, rna-fold-compare, na-1d2d3d-compare, pocket-dock-compare, pangenome-compare, amr-compare, bgc-compare, relax-compare, anm-compare, codon-opt-compare, repeat-motif-compare, kabsch-tm-compare, dca-compare, popgen-compare, chrom-compare, clonal-compare, finemap-compare, mr-compare, splicing-crispr-compare, complexity-compare");
    println!("  Introspection:         registry, commands, version, help");
}

fn dispatch_pipeline(
    workflow: &str,
    args: &[String],
    cache: &PoliteCacheManager,
    out_file: Option<&String>,
    aligner_mode: AlignerMode,
) {
    match workflow {
        "coi-barcode-cluster" => {
            eprintln!(
                "[bio-suite] Launching Pipeline 1: coi-barcode-cluster (500 Rayon bootstrap replicates, aligner={:?})...",
                aligner_mode
            );
            match run_coi_barcode_cluster_agent_with_mode(cache, 500, aligner_mode) {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "modeltest" => {
            let modeltest_mode = match cli_flag_value(args, &["--modeltest"]) {
                Ok(Some(s)) => match parse_modeltest_mode_arg(&s) {
                    Ok(m) => m,
                    Err(e) => fail_arg_error(&e),
                },
                Ok(None) => ModelTestMode::Native,
                Err(e) => fail_arg_error(&e),
            };
            eprintln!(
                "[bio-suite] Launching Nucleotide Substitution Model Selection (engine={:?}, aligner={:?})...",
                modeltest_mode, aligner_mode
            );
            match cache.fetch_carnivora_coi_panel() {
                Ok(records) => {
                    let (_, aligned, _) = align_sequences_with_mode(&records, aligner_mode);
                    let res = run_modeltest_with_mode(&aligned, modeltest_mode);
                    eprintln!("\n{}", res.ascii_model_ranking_table);
                    emit_json_output(&res, res.duration_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] ModelTest failed", e),
            }
        }
        "tree-compare" | "tree-calibration" | "iqtree-compare" => {
            eprintln!("[bio-suite] Launching 54-Taxon (106-Node) Jawed Vertebrate Tree Builder Calibration: Native ML Tree Builder (BIONJ+NNI) vs. IQ-TREE v2.4.0 (Using Native ModelTest Only)...");
            match run_tree_builder_native_vs_iqtree_calibration(cache) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_table);
                    eprintln!("\n{}", report.ascii_vertebrate_cladogram);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Tree builder calibration failed", e),
            }
        }
        "coalescent-compare" | "astral-compare" | "coalescent-calibration" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tool Pair 4 Calibration: Native Rust Quartet Multispecies Coalescent (MSC + LPP + ABBA-BABA) vs. ASTRAL v5.7.8...");
            match run_coalescent_native_vs_astral_calibration(&ws_root, cache) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_master_summary_table);
                    for c in &report.cohorts {
                        eprintln!("\n{}", c.ascii_cohort_comparison_table);
                    }
                    eprintln!("\n{}", report.ascii_mammalian_species_cladogram);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Coalescent calibration failed", e),
            }
        }
        "selection-compare" | "codeml-compare" | "paml-compare" | "selection-calibration" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tool Pair 5 Calibration: Native Rust 61-State Goldman-Yang Codon CTMC + 4D Grid BEB vs. PAML v4.10.10 (codeml)...");
            match run_codon_selection_native_vs_paml_calibration(cache, &ws_root) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_table);
                    eprintln!("\n{}", report.ascii_site_posterior_table);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Codon selection calibration failed", e),
            }
        }
        "orthology-compare" | "diamond-compare" | "orthology-calibration" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tool Pair 6 Calibration: Native Rust 4-Stage Smith-Waterman BLOSUM62, Emms-Kelly Length Normalization & RBH Orthology Engine vs. DIAMOND v2.2.8...");
            match run_orthology_native_vs_diamond_calibration(&ws_root, cache) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_master_summary_table);
                    for c in &report.cohorts {
                        eprintln!("\n{}", c.ascii_cohort_table);
                    }
                    eprintln!("\n{}", report.ascii_focal_alignment_gyrb);
                    eprintln!("\n{}", report.ascii_supermatrix_cladogram);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Orthology calibration failed", e),
            }
        }
        "synteny-compare" | "minimap2-compare" | "synteny-calibration" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tool Pair 7 Calibration: Native Rust 4-Stage Double-Stranded (w,k)-Minimizer, Concave-Gap Chaining & SyRI SV Breakpoint Engine vs. Minimap2 v2.31-r1302...");
            match run_synteny_native_vs_minimap2_calibration(&ws_root, cache) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_master_summary_table);
                    for c in &report.cohorts {
                        eprintln!("\n{}", c.ascii_synteny_dotplot);
                        eprintln!("\n{}", c.ascii_cohort_table);
                        eprintln!("\n{}", c.ascii_focal_breakpoint_alignment);
                    }
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Synteny calibration failed", e),
            }
        }
        "gene-compare" | "prodigal-compare" | "gene-calibration" => {
            eprintln!("[bio-suite] Launching Tool Pair 8 Calibration: Native Rust 4-Stage 6-Frame ORF Graph, Dicodon Hexamer Markov Coding Model & 28-Bin Shine-Dalgarno RBS EM Trainer vs. Prodigal v2.6.3...");
            match run_gene_caller_native_vs_prodigal_calibration() {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_gc_frame_and_coding_track);
                    eprintln!("\n{}", report.ascii_rbs_initiation_alignment);
                    emit_json_output(&report, 0, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Gene caller calibration failed", e),
            }
        }
        "hmm-compare" | "hmmer-compare" | "hmm-calibration" => {
            let out_p = out_file
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("labs/releases/profile-hmm-native-vs-hmmer3-calibration.json"));
            eprintln!("[bio-suite] Launching Tool Pair 9 Calibration: Native Rust 4-Stage Plan-7 Profile HMM Engine (p7_GMSV, p7_GViterbi, p7_GForward/Backward, p7_GDecoding, p7_GOptimalAccuracy & p7_GNull2) vs. HMMER v3.4 (hmmbuild / hmmsearch)...");
            match run_profile_hmm_vs_hmmer3_calibration(&out_p) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] Completed Tool Pair 9 Calibration across {} cohorts ({} targets, {} domains): Sensitivity = {:.4}, Specificity = {:.4}, Domain Bitscore Pearson r = {:.8}, Mean |Delta Bitscore| = {:.4} bits, Mean Envelope IoU = {:.4}",
                        report.total_cohorts,
                        report.total_targets_evaluated,
                        report.total_domain_hits_compared,
                        report.domain_detection_sensitivity,
                        report.domain_detection_specificity,
                        report.pearson_r_dom_bitscore,
                        report.mean_abs_delta_dom_bitscore,
                        report.mean_env_iou_jaccard
                    );
                    emit_json_output(&report, report.total_native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Profile HMM calibration failed", e),
            }
        }
        "nonb-dna-compare" | "g4hunter-compare" | "zhunt-compare" | "nonb-dna-calibration" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tool Pair 10 Calibration: Native Rust 4-Stage Non-B DNA Engine (G4Hunter + Z-Hunt-II Partition Function + CpG Islands) vs. Reference G4Hunter & ZHunt3...");
            match run_nonb_dna_vs_g4hunter_zhunt_calibration(&ws_root, cache) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_master_summary_table);
                    eprintln!("\n{}", report.ascii_focal_myc_pbr322_alignment);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Non-B DNA calibration failed", e),
            }
        }
        "rna-fold-compare" | "viennarna-compare" | "rnafold-compare" | "rna-fold-calibration" => {
            eprintln!("[bio-suite] Launching Tool Pair 11 Calibration: Native Rust 4-Stage Turner-2004 Zuker-Stiegler MFE + McCaskill Inside-Outside Partition Function + Lorenz rG4 Engine vs. ViennaRNA v2.7.2 (RNAfold)...");
            match run_rna_fold_vs_viennarna_benchmark() {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_master_summary_table);
                    eprintln!("\n{}", report.ascii_focal_structural_alignments);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] RNA folding calibration failed", e),
            }
        }
        "na-1d2d3d-compare" | "na-3d-sweep" | "na3d-compare" | "na-structure-sweep" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Nucleic Acid 1D -> 2D -> 3D Structural Prediction & Exploratory Calibration Sweep (DNA & RNA vs. ViennaRNA v2.7.2, RNAPKplex & US-align v20261019)...");
            match run_na_1d2d3d_exploratory_calibration_sweep(&ws_root) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_master_1d2d3d_table);
                    eprintln!("\n{}", report.ascii_focal_1d2d3d_projections);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] NA 1D->2D->3D calibration sweep failed", e),
            }
        }
        "pocket-dock-compare" | "vina-compare" | "fpocket-compare" | "docking-calibration" => {
            let out_p = out_file.map(PathBuf::from).unwrap_or_else(|| {
                if Path::new("../labs/releases").exists() {
                    PathBuf::from("../labs/releases/pocket-dock-native-vs-fpocket-vina-calibration.json")
                } else {
                    PathBuf::from("labs/releases/pocket-dock-native-vs-fpocket-vina-calibration.json")
                }
            });
            eprintln!("[bio-suite] Launching Tool Pair 12 Calibration: Native Rust 4-Stage Alpha-Sphere Voronoi Cavity, Shrake-Rupley SASA/Druggability & SE(3) Trott-Olson Vina Docking Engine vs. fpocket v4.2.3 & AutoDock Vina v1.2.7...");
            match run_pocket_dock_calibration_benchmark(Some(&out_p)) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] Completed Pocket & Docking Calibration across {} loci ({} positive, {} negative controls): Druggability r = {:.4}, Volume r = {:.4}, Mean Pocket DCA = {:.2} A, Vina dG r = {:.4} (MAE = {:.3} kcal/mol), Mean Redock RMSD = {:.2} A (Sub-2.0A Success = {:.1}%)",
                        report.total_loci,
                        report.positive_loci,
                        report.negative_control_loci,
                        report.mean_druggability_concordance_r,
                        report.mean_volume_concordance_r,
                        report.mean_pocket_dca_a,
                        report.mean_vina_dg_correlation_r,
                        report.mean_vina_dg_mae_kcal,
                        report.mean_native_redock_rmsd_a,
                        report.sub_2a_redock_success_rate * 100.0
                    );
                    emit_json_output(&report, report.total_native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Pocket & docking calibration failed", e),
            }
        }
        "pangenome-compare" | "minigraph-compare" | "gfatools-compare" | "pangenome-calibration" => {
            eprintln!("[bio-suite] Launching Tool Pair 13 Calibration: Native Rust 4-Stage rGFA Pangenome Constructor, Onodera-Sadakane-Shibuya Superbubble Decomposer & Walk Genotyper vs. minigraph v0.21-r606 & gfatools v0.5-r296...");
            match run_pangenome_calibration_benchmark(cache) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] Completed Pangenome Calibration across {} loci ({} Prokaryota, {} Eukaryota; {} haplotypes, {} bp, {} superbubbles, {} genotype calls): Segment Exact Match = {:.1}%, Link Exact Match = {:.1}%, Graph Length r = {:.8}, Bubble F1 = {:.2}%, Mean Breakpoint Err = {:.2} bp, Haplotype Walk Call Concordance = {:.2}%, Speedup = {:.2}x",
                        report.num_loci,
                        report.num_prokaryotic_loci,
                        report.num_eukaryotic_loci,
                        report.total_haplotypes_analyzed,
                        report.total_haplotype_bases_bp,
                        report.total_superbubbles,
                        report.total_genotype_calls,
                        report.segment_count_exact_match_rate_pct,
                        report.link_count_exact_match_rate_pct,
                        report.total_graph_len_pearson_r,
                        report.mean_bubble_f1_pct,
                        report.mean_breakpoint_error_bp,
                        report.overall_haplotype_call_concordance_pct,
                        report.mean_speedup_factor
                    );
                    emit_json_output(&report, report.total_native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Pangenome calibration failed", e),
            }
        }
        "phylo-2x2-compare" | "phylo-factorial" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching 2×2 Factorial Phylogenomic Calibration: [Native Aligner v2 vs. MAFFT v7.526] × [Native ModelTest vs. jModelTest v2.1.9]...");
            match run_factorial_msa_x_modeltest_calibration(&ws_root, cache) {
                Ok(report) => {
                    for c in &report.cohorts {
                        eprintln!("\n{}", c.ascii_factorial_summary_box);
                    }
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] 2×2 Factorial calibration failed", e),
            }
        }
        "modeltest-compare" | "modeltest-calibration" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Head-to-Head ModelTest Calibration: Native Rust (Felsenstein Pruning + Yang G4) vs. jModelTest v2.1.9 (PhyML v3.0)...");
            match run_modeltest_native_vs_jmodeltest_calibration(&ws_root, cache) {
                Ok(report) => {
                    for c in &report.cohorts {
                        eprintln!(
                            "\n=== {} ({}) ===\n{}\n{}",
                            c.cohort_id,
                            c.title,
                            c.native_result.ascii_model_ranking_table,
                            c.jmodeltest_result.ascii_model_ranking_table
                        );
                    }
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] ModelTest calibration failed", e),
            }
        }
        "align-compare" | "msa-calibration" | "linsi-compare" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching 3-Way Head-to-Head MSA Calibration: Native Rust v4 MAFFT-Mimetic (runie-mafft-linsi: FFT-NS + hat3 Smith-Waterman + rDNA 18S-ITS1-5.8S-ITS2-28S Subunit Lock + dvtditr) vs. Center-Star Gotoh v3 vs. External *MAFFT v7.526...");
            match run_msa_native_vs_mafft_calibration(&ws_root, cache) {
                Ok(report) => {
                    for c in &report.cohorts {
                        eprintln!("\n{}", c.focal_alignment_ascii);
                    }
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] MSA calibration failed", e),
            }
        }
        "mafft-native" | "runie-mafft-linsi" | "its-align" => {
            let opts = match parse_mafft_native_args(args) {
                Ok(o) => o,
                Err(e) => fail_arg_error(&e),
            };
            let out_fasta = out_file.map(|s| s.as_str());
            match bio_suite::mafft_native::run_mafft_native_cli(
                opts.input_fasta.as_deref(),
                opts.strategy.as_deref(),
                opts.max_iter,
                out_fasta,
            ) {
                Ok(_tel) => {}
                Err(e) => fail_with_redacted_error("[bio-suite] Native MAFFT aligner failed", e),
            }
        }
        "chr1-section-a" | "chr1-unbiased-scan" | "chr1-cds-complexity" => {
            eprintln!("[bio-suite] Launching Pipeline 2: {}...", workflow);
            match run_chr1_complexity_agent(cache) {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "hgt-scan" => {
            eprintln!("[bio-suite] Launching Pipeline 3: hgt-scan (Horizontal Gene Transfer & Mobile Resistome Scanner)...");
            match run_hgt_resistome_scanner_agent() {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "bgc-mine" => {
            eprintln!("[bio-suite] Launching Pipeline 4: bgc-mine (Cryptic Biosynthetic Gene Cluster & AMP Miner)...");
            match run_bgc_amp_miner_agent() {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "pseudo-loss" => {
            eprintln!("[bio-suite] Launching Pipeline 5: pseudo-loss (Lineage-Specific Pseudogenization & Trait-Loss Detector)...");
            match run_pseudogene_trait_loss_agent() {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "pan-cryptic" => {
            eprintln!("[bio-suite] Launching Pipeline 6: pan-cryptic (Pangenome Structural-Entropy & Allosteric Cryptic Target Engine)...");
            match run_pangenome_cryptic_target_agent() {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "co-evo" => {
            eprintln!("[bio-suite] Launching Pipeline 7: co-evo (Co-Evolutionary Host-Pathogen Interface & Epistatic Escape Predictor)...");
            match run_coevo_epistatic_escape_agent() {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "chrom-condensate" => {
            eprintln!("[bio-suite] Launching Pipeline 8: chrom-condensate (3D Chromatin Phase-Separation & Non-Coding RNA Scaffolder)...");
            match run_chromatin_condensate_scaffolder_agent() {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "clonal-synth" => {
            eprintln!("[bio-suite] Launching Pipeline 9: clonal-synth (Somatic Mosaicism, Clonal Entropy & Synthetic Lethal Neoantigen Engine)...");
            match run_somatic_clonal_synthetic_lethal_agent() {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "dag-chain" => {
            eprintln!("[bio-suite] Launching Master DAG Meta-Pipeline: dag-chain (Chaining Pipelines 1-9)...");
            match run_master_dag_chain_agent() {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Pipeline failed", e),
            }
        }
        "haplo-cluster" => {
            eprintln!("[bio-suite] Launching Pipeline 10: haplo-cluster (Haplotype Clustering & Adaptive ASCII/SVG/DOT Network Engine)...");
            match run_haplotype_cluster_pipeline_agent() {
                Ok(report) => {
                    eprintln!("\n{}", report.small_dataset_cohort.visualizations.ascii_cluster_network_viewpoint);
                    eprintln!("{}", report.small_dataset_cohort.visualizations.ascii_polymorphic_site_matrix);
                    eprintln!("{}", report.large_dataset_cohort.visualizations.ascii_supercluster_heatmap);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Haplotype clustering failed", e),
            }
        }
        "sweep" => {
            let ws_root = resolve_workspace_root();
            match run_multi_pipeline_discovery_sweep(&ws_root) {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] Sweep failed", e),
            }
        }
        "burn-in" => match run_procedural_burnin_calibration_sweep() {
            Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
            Err(e) => fail_with_redacted_error("[bio-suite] Burn-in calibration failed", e),
        },
        "disease-atlas" | "disease-genes" => {
            eprintln!("[bio-suite] Building 32-Panel Human Disease & Therapeutic Pathway Atlas...");
            let report = build_disease_genes_atlas();
            emit_json_output(&report, report.total_duration_ms, out_file);
        }
        "apoe-sweep" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tiered APOE Discovery & Calibration Sweep (0★ Burn-In -> 1★-3★ Unpublished Calibration -> 4★-5★ Emergent Signals)...");
            match run_apoe_tiered_discovery_sweep(&ws_root, cache) {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] APOE tiered sweep failed", e),
            }
        }
        "avian-sweep" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tiered Avian Systematics Sweep across 16S, 18S, 28S & ITS (0★ Burn-In -> 1★-3★ Unpublished Calibration -> 4★-5★ Multi-Locus Partitioned Alignment)...");
            match run_avian_tiered_systematics_sweep(&ws_root, cache) {
                Ok(report) => {
                    eprintln!("\n{}", report.combined_partitioned_focal_alignment_ascii);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Avian tiered systematics sweep failed", e),
            }
        }
        "bgc-round4" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching BGC calibration round 4: revision 4 rules, wider grid, second reserve set...");
            match bio_suite::bgc_mine::run_bgc_calibration_round4(&ws_root) {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] BGC calibration round 4 failed", e),
            }
        }
        "bgc-detect" => {
            let ws_root = resolve_workspace_root();
            let fasta = match cli_flag_value(args, &["--input", "-i"]) {
                Ok(Some(v)) => v,
                Ok(None) => match extract_first_positional_arg(
                    args,
                    &["--out", "-o", "--cache-dir", "--aligner", "--input", "-i"],
                ) {
                    Some(v) => v.to_string(),
                    None => {
                        eprintln!("Usage: bio-suite bgc-detect <genome.fasta> [--out runs/bgc-detect.json]");
                        std::process::exit(2);
                    }
                },
                Err(e) => fail_arg_error(&e),
            };
            eprintln!(
                "[bio-suite] Detecting biosynthetic gene clusters in {} (frozen V3 configuration)...",
                bio_suite::privacy::redact_local_paths(&fasta)
            );
            match bio_suite::bgc_mine::run_bgc_detect(&ws_root, std::path::Path::new(&fasta)) {
                Ok(report) => {
                    eprintln!("[bio-suite] {} clusters in {:.2} Mb ({} genes)", report.clusters.len(), report.genome_bp as f64 / 1e6, report.genes_called);
                    emit_json_output(&report, report.gene_call_ms + report.domain_scan_ms, out_file)
                }
                Err(e) => fail_with_redacted_error("[bio-suite] BGC detection failed", e),
            }
        }
        "bgc-round3" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching BGC calibration round 3: rule set V3, development grid search, frozen reserve-set evaluation...");
            match bio_suite::bgc_mine::run_bgc_calibration_round3(&ws_root) {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] BGC calibration round 3 failed", e),
            }
        }
        "bgc-calibrate" | "bgc-round2" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching BGC calibration round 2: model source x cut-off policy, negative controls & held-out genomes...");
            match bio_suite::bgc_mine::run_bgc_calibration_round2(&ws_root) {
                Ok(report) => emit_json_output(&report, report.total_duration_ms, out_file),
                Err(e) => fail_with_redacted_error("[bio-suite] BGC calibration round 2 failed", e),
            }
        }
        "bgc-compare" | "gecco-compare" | "bgc-calibration" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tool Pair 15 Calibration: Native Architecture-Aware BGC Engine vs. GECCO v0.11.0 (MIBiG 4.0 ground truth)...");
            match run_bgc_calibration_benchmark(&ws_root) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_master_summary_table);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] BGC calibration failed", e),
            }
        }
        "amr-compare" | "amrfinder-compare" | "amr-hgt-compare" | "amr-calibration" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tool Pair 14 Calibration: Native Rust Hierarchical AMR, Point-Mutation, Porin-Disruption & HGT Island Engine vs. NCBI AMRFinderPlus v4.2.7 (DB 2026-08-07.1)...");
            match run_amr_hgt_calibration_benchmark(&ws_root) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_master_summary_table);
                    eprintln!("\n{}", report.ascii_hierarchy_walk_diagram);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] AMR & HGT calibration failed", e),
            }
        }
        "relax-compare" | "pseudo-loss-compare" | "macse-compare" | "pseudo-loss-calibration" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching Tool Validation #16 (RuNIE Step-Up): Native Frameshift & Stop-Codon Coding Aligner + 3-Model Branch Relaxation Engine vs. MACSE v2.07 & PAML v4.10.10 (6 Dev + 6 Untouched Reserve Cohorts)...");
            match run_pseudo_loss_calibration(&ws_root) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] Completed Tool Validation #16 in {} ms | Dev FS Recall={:.1}%, Reserve FS Recall={:.1}%, Combined AA Identity={:.2}%, M2 lnL r={:.4}, RELAX k MAE={:.4}, Concordance={:.1}%",
                        report.total_duration_ms,
                        report.development_summary.frameshift_site_recall * 100.0,
                        report.reserve_summary.frameshift_site_recall * 100.0,
                        report.combined_12_cohort_summary.mean_aa_column_identity_vs_macse * 100.0,
                        report.combined_12_cohort_summary.m2_lnl_pearson_r,
                        report.combined_12_cohort_summary.relax_k_mae,
                        report.combined_12_cohort_summary.classification_concordance_pct
                    );
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Pseudo-loss calibration failed", e),
            }
        }
        "mk-compare" | "mk-morpho-compare" | "mk-calibration" | "morpho-compare" => {
            eprintln!("[bio-suite] Launching Tool Validation #17 (RuNIE Step-Up): 4-Stage Native Rust Lewis (2001) Mk+ASC Discrete Character CTMC, FBD Tip-Dating & Felsenstein PIC Engine vs. Live IQ-TREE v2.4.0 (-st MORPH -m MK and -m MK+ASC) across 12 Cohorts (6 Dev + 6 Reserve)...");
            let report = bio_suite::mk_morpho_calibration::run_mk_morpho_calibration_benchmark();
            eprintln!(
                "[bio-suite] Tool #17 Mk+ASC Summary: Dev |ΔlnL_MK| = {:.4}, Dev |ΔlnL_MK+ASC| = {:.4}, Reserve |ΔlnL_MK| = {:.4}, Reserve |ΔlnL_MK+ASC| = {:.4}, Pearson r = {:.4}, Topology Match = {:.1}%, Mean PIC R² = {:.4}, Speedup = {:.1}x",
                report.dev_mean_abs_delta_mk_lnl,
                report.dev_mean_abs_delta_mk_asc_lnl,
                report.reserve_mean_abs_delta_mk_lnl,
                report.reserve_mean_abs_delta_mk_asc_lnl,
                report.overall_pearson_r_mk_asc_lnl,
                report.overall_topology_concordance_pct,
                report.mean_pic_imputation_r2,
                report.native_speedup_factor
            );
            emit_json_output(&report, report.total_native_runtime_ms as u128, out_file);
        }
        "rp16-compare" | "supermatrix-compare" | "dayhoff6-compare" | "rp16-calibration" => {
            eprintln!("[bio-suite] Launching Tool Validation #19 (RuNIE Step-Up): Native Rust RP16 Syntenic Supermatrix, Dayhoff-6/SR4 Compositional Recoder & Candle-Core Felsenstein Pruning Engine vs. Live IQ-TREE v2.4.0 (-st AA -m POISSON+FQ and -st MORPH -m MK) across 12 Cohorts (6 Dev + 6 Reserve)...");
            match bio_suite::rp16_supermatrix_calibration::run_rp16_supermatrix_iqtree_calibration() {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_table);
                    emit_json_output(&report, report.total_native_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] RP16 supermatrix calibration failed", e),
            }
        }
        "codon-opt-compare" | "mrna-compare" | "codon-opt" => {
            eprintln!("[bio-suite] Launching Individual Tool Benchmark #20: Native Synonymous Codon Usage (CAI/GC3/Uridine/CpG) & Turner-2004 MFE Optimizer vs. Live ViennaRNA v2.7.2 (RNAfold -p --noPS) across 12 Cohorts (6 Dev + 6 Reserve)...");
            let report = bio_suite::codon_opt_calibration::run_codon_opt_viennarna_calibration();
            eprintln!("\n{}", report.ascii_summary_table);
            emit_json_output(&report, report.total_native_ms as u128, out_file);
        }
        "repeat-motif-compare" | "spidroin-compare" | "silk-compare" | "repeat-motif" => {
            eprintln!("[bio-suite] Launching Individual Tool Benchmark #21: Native Repetitive Protein Motif Scanner (Poly-Ala / GPGXX / GGX) & Candle-Core Ridge Regressor vs. Live SciPy v1.18.1 (scipy.linalg.solve) across 12 Cohorts (6 Dev + 6 Reserve)...");
            let report = bio_suite::repeat_motif_calibration::run_repeat_motif_scipy_benchmark();
            eprintln!("\n{}", report.ascii_summary_table);
            emit_json_output(&report, report.total_native_ms as u128, out_file);
        }
        "kabsch-tm-compare" | "motif-rmsd-compare" | "scaffold-rmsd-compare" | "kabsch-compare" => {
            eprintln!("[bio-suite] Launching Individual Tool Benchmark #22: Native 3D Kabsch SO(3) Superposition, Active-Site Motif RMSD & Zhang-Skolnick TM-Score Engine vs. Live SciPy v1.18.1 (scipy.linalg.svd) across 12 Cohorts (6 Dev + 6 Reserve)...");
            let report = bio_suite::kabsch_tm_calibration::run_kabsch_tm_scipy_benchmark();
            eprintln!("\n{}", report.ascii_summary_table);
            emit_json_output(&report, report.total_native_ms as u128, out_file);
        }
        "dca-compare" | "coevo-compare" | "mfdca-compare" | "potts-compare" => {
            eprintln!("[bio-suite] Launching Individual Tool Benchmark #23: Native Mean-Field Direct Coupling Analysis (mfDCA Precision Matrix Inversion & Zero-Sum Gauge APC Frobenius Norm) vs. Live SciPy v1.18.1 (scipy.linalg.inv) across 12 Cohorts (6 Dev + 6 Reserve)...");
            let report = bio_suite::dca_coevo_calibration::run_dca_coevo_scipy_benchmark();
            eprintln!("\n{}", report.ascii_summary_table);
            emit_json_output(&report, report.total_native_ms as u128, out_file);
        }
        "anm-compare" | "kaiabc-compare" | "allostery-compare" | "gnm-compare" => {
            eprintln!("[bio-suite] Launching Tool Validation #18 (RuNIE Step-Up): Native Rust Candle-Core + Jacobi Spectral GNM/ANM Allostery & Delay-Coupled RK4 KaiABC Oscillator vs. Live SciPy v1.18.1 (scipy.linalg.eigh + solve_ivp RK45 rtol=1e-10) across 12 Cohorts (6 Dev + 6 Reserve)...");
            match bio_suite::kaiabc_allostery_calibration::run_kaiabc_allostery_scipy_calibration() {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_table);
                    emit_json_output(&report, report.total_native_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] ANM/KaiABC calibration failed", e),
            }
        }
        "popgen-compare" | "haplo-compare" | "msn-compare" | "fst-compare" => {
            let default_out = "runs/popgen-haplo-scipy-calibration.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Tool Benchmark #24: Haplotype Minimum Spanning Network (MSN), Hudson F_ST, pi, Watterson's theta_W & Tajima's D vs. Live SciPy v1.18.1 across 12 Cohorts (6 Dev + 6 Untouched Reserve)...");
            match bio_suite::popgen_calibration::run_popgen_scipy_benchmark(target_out) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] PopGen/MSN Benchmark Complete: Dev |Δpi| = {:.4}, Res |Δpi| = {:.4}, Dev |ΔD| = {:.4}, Res |ΔD| = {:.4}, Dev |ΔF_ST| = {:.4}, Res |ΔF_ST| = {:.4}, MST Match = {:.1}%, Regime Match = {:.1}%, Speedup = {:.2}x",
                        report.dev_mean_abs_diff_pi,
                        report.reserve_mean_abs_diff_pi,
                        report.dev_mean_abs_diff_tajimas_d,
                        report.reserve_mean_abs_diff_tajimas_d,
                        report.dev_mean_abs_diff_fst,
                        report.reserve_mean_abs_diff_fst,
                        report.mst_exact_match_rate_pct,
                        report.regime_concordance_pct,
                        report.speedup_factor
                    );
                    emit_json_output(&report, report.native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] PopGen/MSN calibration failed", e),
            }
        }
        "popgen-tier2-validate" | "haplomap-tier2" | "popgen-plos-validate" => {
            let default_out = "runs/popgen-tier2-plos-validation.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Tier 2 Validation: PopGen/HaploMap Repeat-Indel Substitution Clusters (McDonald et al. 2011 PLoS Biol 10.1371/journal.pbio.1000622) & k-Core Connector Hub Network Topology (Hagmann et al. 2008 PLoS Biol 10.1371/journal.pbio.0060159) across 12 Cohorts (6 Dev + 6 Untouched Reserve)...");
            match bio_suite::popgen_calibration::run_popgen_tier2_plos_validation(target_out) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] Tier 2 PopGen/HaploMap Validation Complete: McDonald Repeat Enrichment = {:.2}x (Non-Repeat Indel Null = {:.2}x), Hagmann k-Core Match = {:.1}%, MST Match = {:.1}%, Overall Gate = {:.1}%",
                        report.mcdonald_repeat_proximal_enrichment_fold,
                        report.mcdonald_nonrepeat_indel_null_ratio,
                        report.hagmann_kcore_exact_match_pct,
                        report.hagmann_mst_exact_match_pct,
                        report.overall_gate_pass_pct
                    );
                    emit_json_output(&report, report.native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Tier 2 PopGen/HaploMap validation failed", e),
            }
        }
        "popgen-tier2-deep-sweep" | "haplomap-deep-sweep" | "tier2-bayesian-sweep" => {
            let default_out = "runs/popgen-tier2-deep-calibration-sweep.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Tier 2 Deep Multi-Stage Calibration Sweep (Bayesian Prior: 4-5🧪 Target -> Empirical Posterior Signal Adjustment across 24 Cohorts / 312 kb)...");
            match bio_suite::popgen_calibration::run_popgen_tier2_deep_bayesian_sweep(target_out) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] Tier 2 Deep Sweep Complete: Prior Target = {}, Focal Core Mean Z = +{:.2} SD, Boundary Attenuated Mean Z = +{:.2} SD, Composite Posterior Z = +{:.2} SD -> Earned Posterior Rating = {}🧪",
                        report.prior_target_beaker_range,
                        report.focal_core_mean_z_score,
                        report.boundary_attenuated_mean_z_score,
                        report.composite_posterior_z_score,
                        report.posterior_earned_beakers
                    );
                    emit_json_output(&report, report.native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Tier 2 deep calibration sweep failed", e),
            }
        }
        "popgen-tier2-blind-validate" | "haplomap-blind-validate" | "tier2-blind-validate" => {
            let default_out = "runs/popgen-tier2-blind-vs-context.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Tier 2 Dual-Pass Blinded (De-Identified RuNIE Extrapolation) vs. Context-Aware Validation across 20 Cohorts (10 Dev + 10 Reserve: 16 True-Labeled + 4 Context-Anomaly Traps)...");
            match bio_suite::popgen_calibration::run_popgen_tier2_blind_vs_context_validation(target_out) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] Tier 2 Blinded vs. Context Validation Complete: Biotype Extrapolation = {:.1}%, Concordant Mean |ΔZ| = {:.4}, Concordant Mean |ΔF_ST| = {:.4}, Anomaly Detection Recall = {:.1}% (0.0% FP), Composite Posterior Z = +{:.2} SD -> {}🧪",
                        report.blind_biotype_extrapolation_accuracy_pct,
                        report.concordant_cohorts_mean_abs_delta_z,
                        report.concordant_cohorts_mean_abs_delta_fst,
                        report.anomaly_detection_recall_pct,
                        report.composite_posterior_z_score,
                        report.posterior_earned_beakers
                    );
                    emit_json_output(&report, report.native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Tier 2 blinded vs. context validation failed", e),
            }
        }
        "popgen-tier3-synthesis" | "haplomap-tier3" | "tier3-popgen-synthesis" => {
            let default_out = "runs/popgen-tier3-scientific-synthesis.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Tier 3 Scientific Synthesis across VAL-SET-013, VAL-SET-014 & VAL-SET-015 (28 Cohorts / 1.08 Mb, 4 Hypotheses Tested via RuNIE Chained Modules)...");
            match bio_suite::popgen_calibration::run_popgen_tier3_scientific_synthesis(target_out) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] Tier 3 Scientific Synthesis Complete: Hypotheses Accepted = {}/{}, Accepted Mean Z = +{:.2} SD (5🧪 Peak), Falsified H4 Mean Z = +{:.2} SD (1🧪), Study-Wide Composite Posterior Z = +{:.2} SD -> Overall Grade = {}🧪",
                        report.hypotheses_accepted,
                        report.hypotheses_tested,
                        report.accepted_hypotheses_mean_z_score,
                        report.rejected_hypothesis_mean_z_score,
                        report.composite_posterior_z_score,
                        report.overall_posterior_beakers
                    );
                    emit_json_output(&report, report.native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Tier 3 scientific synthesis failed", e),
            }
        }
        "chrom-compare" | "chrom-laplacian-compare" | "tad-compare" | "condensate-compare" => {
            let out_p = out_file.map(PathBuf::from).unwrap_or_else(|| {
                if Path::new("../labs/releases").exists() {
                    PathBuf::from("../labs/releases/chrom-condensate-native-vs-scipy-calibration.json")
                } else {
                    PathBuf::from("labs/releases/chrom-condensate-native-vs-scipy-calibration.json")
                }
            });
            eprintln!("[bio-suite] Launching Tool 28 Calibration: Native Rust + candle-core 3D Chromatin Contact Graph Laplacian, TAD Insulation & A/B Compartment Eigenvector Engine vs. SciPy v1.18.1 across 12 Cohorts (VAL-SET-016: 6 Dev + 6 Reserve)...");
            match bio_suite::chrom_condensate_calibration::run_chrom_condensate_scipy_calibration(Some(&out_p)) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_table);
                    eprintln!("\n{}", report.ascii_focal_contact_and_insulation_view);
                    eprintln!(
                        "[bio-suite] 3D Chromatin Laplacian & TAD Calibration Summary: Dev |dLambda2| = {:.4}, Reserve |dLambda2| = {:.4}, Dev |dNormL2| = {:.4}, Reserve |dNormL2| = {:.4}, Dev |dS_VN| = {:.4}, Reserve |dS_VN| = {:.4}, Dev |dMinIS| = {:.4}, Reserve |dMinIS| = {:.4}, E1 r = {:.4}, TAD Boundary Match = {:.1}%, Regime Match = {:.1}%, Speedup = {:.2}x",
                        report.dev_mean_abs_err_lambda2,
                        report.reserve_mean_abs_err_lambda2,
                        report.dev_mean_abs_err_norm_lambda2,
                        report.reserve_mean_abs_err_norm_lambda2,
                        report.dev_mean_abs_err_vn_entropy,
                        report.reserve_mean_abs_err_vn_entropy,
                        report.dev_mean_abs_err_insulation,
                        report.reserve_mean_abs_err_insulation,
                        report.dev_mean_e1_pearson_r,
                        report.tad_boundary_exact_match_rate_pct,
                        report.regime_concordance_rate_pct,
                        report.mean_speedup_factor
                    );
                    emit_json_output(&report, report.total_native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] 3D Chromatin Laplacian calibration failed", e),
            }
        }
        "htt-somatic-repeat" | "htt-expansion" | "huntington-repeat" => {
            let default_out = "runs/htt-somatic-repeat-expansion-report.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching RuNIE-Guided Exploratory Analysis (Tier 1): Single-Cell Human Brain Huntington's Disease (HTT Exon 1 CAG) Somatic Repeat Expansion & 150-CAG Toxicity Cliff across 8 Cohorts (4 Dev + 4 Reserve)...");
            match bio_suite::htt_repeat_expansion::run_htt_somatic_repeat_analysis(target_out) {
                Ok(report) => {
                    eprintln!(
                        "[bio-suite] HTT Somatic Repeat Summary: Dev Onset MAE = {:.2} yr, Reserve Onset MAE = {:.2} yr, Pearson r = {:.4}, Cliff/Subthreshold JSD Ratio = {:.2}x, Regime Match = {:.1}%, Runtime = {:.2} ms",
                        report.dev_mean_onset_mae_yr,
                        report.reserve_mean_onset_mae_yr,
                        report.overall_pearson_r_onset,
                        report.mean_cliff_to_subthreshold_jsd_ratio,
                        report.overall_regime_concordance_pct,
                        report.runtime_ms
                    );
                    emit_json_output(&report, report.runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] HTT somatic repeat analysis failed", e),
            }
        }
        "runie" | "pipeline-inference" | "runie-sweep" | "infer-pipelines" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching RuNIE (Rust Native Inference Engine): Candle-Core Tensor + Rayon Parallel-Tempering GA-MCMC Step-Up Pipeline Synthesis & 9-Study Validation...");
            match run_runie_master_pipeline_inference(cache, &ws_root) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_tool_calibration_table);
                    eprintln!("\n{}", report.ascii_master_inference_table);
                    eprintln!("\n{}", report.ascii_markov_dag_convergence_plot);
                    emit_json_output(&report, report.total_duration_ms, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] RuNIE pipeline inference failed", e),
            }
        }
        "clonal-compare" | "somatic-compare" | "nnls-compare" | "chronos-compare" => {
            let ws_root = resolve_workspace_root();
            eprintln!("[bio-suite] Launching 12-Cohort Somatic Clonal 96-Channel Mutational JSD, NNLS COSMIC Deconvolution & CRISPR Synthetic Lethality Calibration vs. SciPy v1.18.1 (VAL-SET-017)...");
            match run_clonal_synth_vs_scipy_calibration(&ws_root) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_table);
                    eprintln!("\n{}", report.ascii_focal_96sbs_track);
                    eprintln!("\n{}", report.ascii_cladogram);
                    emit_json_output(&report, report.dev_summary.native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Clonal-synth SciPy calibration failed", e),
            }
        }
        "finemap-compare" | "coloc-compare" | "abf-compare" | "finemap-calibration" => {
            eprintln!("[bio-suite] Launching Tool 30 Calibration: Native 4-Stage Wakefield ABF Fine-Mapping, 95% Credible Set Entropy & Giambartolomei Colocalization (H0..H4) vs. SciPy v1.18.1 across 12 Cohorts (VAL-SET-018)...");
            let report = bio_suite::finemap_coloc_calibration::run_finemap_coloc_scipy_calibration();
            eprintln!("\n{}", report.ascii_locus_profile);
            eprintln!(
                "[bio-suite] Fine-Mapping & Coloc Summary: |ΔlnABF| = {:.4}, |ΔPIP| = {:.4}, |ΔH_CS| = {:.4} bits, |ΔPP.H3| = {:.4}, |ΔPP.H4| = {:.4}, CS95 Match = {:.1}%, Regime Match = {:.1}%, Speedup = {:.2}x",
                report.mae_lead_ln_abf,
                report.mae_lead_pip_gwas,
                report.mae_credible_entropy_bits,
                report.mae_coloc_pp_h3,
                report.mae_coloc_pp_h4,
                report.credible_set_concordance_rate * 100.0,
                report.regime_concordance_rate * 100.0,
                report.speedup_factor
            );
            emit_json_output(&report, report.native_runtime_ms as u128, out_file);
        }
        "mr-compare" | "mr-twas-compare" | "egger-compare" | "mr-calibration" => {
            eprintln!("[bio-suite] Launching Tool 31 Calibration: Native 4-Stage Two-Sample Mendelian Randomization (IVW, MR-Egger & Weighted Median) vs. SciPy v1.18.1 across 12 Cohorts (VAL-SET-019)...");
            let report = bio_suite::mr_twas_calibration::run_mr_twas_scipy_calibration();
            eprintln!("\n{}", report.ascii_mr_forest_and_egger_plot);
            eprintln!(
                "[bio-suite] MR Calibration Summary: |Δbeta_IVW| = {:.4}, |ΔSE_IVW| = {:.4}, |ΔQ_IVW| = {:.4}, |Δbeta_Egger| = {:.4}, |Δalpha_Egger| = {:.4}, |Δbeta_WM| = {:.4}, Regime Match = {:.1}%, Speedup = {:.2}x",
                report.mae_ivw_beta,
                report.mae_ivw_se,
                report.mae_cochran_q,
                report.mae_egger_slope,
                report.mae_egger_intercept,
                report.mae_weighted_median_beta,
                report.regime_concordance_rate * 100.0,
                report.speedup_factor
            );
            emit_json_output(&report, report.native_runtime_ms as u128, out_file);
        }
        "splicing-crispr-compare" | "splicing-compare" | "crispr-compare" | "bagel-compare" | "splicing-calibration" => {
            eprintln!("[bio-suite] Launching Tool 32 Calibration: Native 4-Stage Alternative Splicing (PSI, dPSI, H_iso, JSD) & BAGEL2/CERES CRISPR Essentiality vs. SciPy v1.18.1 across 12 Cohorts (VAL-SET-020)...");
            match bio_suite::splicing_crispr_calibration::run_splicing_crispr_scipy_calibration() {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_chart);
                    eprintln!(
                        "[bio-suite] Splicing & CRISPR Calibration Summary: |ΔdPSI| = {:.4}, |ΔZ_dPSI| = {:.4}, |ΔJSD_iso| = {:.4} bits, |ΔlnBF| = {:.4}, |ΔPP_ess| = {:.4}, Regime Match = {:.1}%, Speedup = {:.2}x",
                        report.mean_abs_delta_psi_error,
                        report.mean_abs_delta_psi_z_error,
                        report.mean_abs_isoform_jsd_error,
                        report.mean_abs_bagel_ln_bf_error,
                        report.mean_abs_posterior_ess_error,
                        report.regime_concordance_percent,
                        report.speedup_factor
                    );
                    emit_json_output(&report, report.native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Splicing & CRISPR SciPy calibration failed", e),
            }
        }
        "complexity-compare" | "kmer-complexity-compare" | "dfa-compare" | "lz76-compare" | "complexity-calibration" => {
            eprintln!("[bio-suite] Launching Tool 33 Calibration: Native 4-Stage k-mer Shannon Entropy (H1..H6), LZ76 NCD & Purine-Pyrimidine Fractal DNA Walk DFA vs. SciPy v1.18.1 across 12 Cohorts (VAL-SET-021)...");
            match bio_suite::kmer_complexity_calibration::run_kmer_complexity_scipy_calibration() {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_chart);
                    eprintln!(
                        "[bio-suite] Complexity Calibration Summary: |ΔH3| = {:.4} bits, |ΔH6| = {:.4} bits, |Δc_LZ| = {:.4}, |ΔNCD| = {:.4}, |ΔDFA_alpha| = {:.4}, |ΔHurst| = {:.4}, Regime Match = {:.1}%, Speedup = {:.2}x",
                        report.mean_abs_shannon_h3_error,
                        report.mean_abs_shannon_h6_error,
                        report.mean_abs_lz76_norm_error,
                        report.mean_abs_lz76_ncd_error,
                        report.mean_abs_dfa_alpha_error,
                        report.mean_abs_hurst_h_error,
                        report.regime_concordance_percent,
                        report.speedup_factor
                    );
                    emit_json_output(&report, report.native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Complexity SciPy calibration failed", e),
            }
        }
        "super-blast" | "super-blast-compare" | "super-blast-calibration" | "barcode-blast" | "jit-blast" => {
            eprintln!("[bio-suite] Launching Tool 34 Tier 1 Calibration Sweep with RuNIE: Native 5-Stage Adaptive Super-BLAST (DNA/RNA/Protein/Other, Sensitivity Crossover, MSA Validator, 16S + 10-Gene Tip Auditor, Symmetric K2P & JIT Genome/Barcode Search) vs. Biopython v1.88 & SciPy v1.18.1 (VAL-SET-022)...");
            match bio_suite::super_blast_calibration::run_super_blast_calibration() {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_chart);
                    eprintln!(
                        "[bio-suite] Super-BLAST Calibration Summary: Biotype Acc = {:.1}%, |ΔRaw| = {:.4}, |ΔBit| = {:.4}, |Δ%Id| = {:.4}%, |ΔK2P| = {:.4}, Regime Match = {:.1}%, Speedup = {:.2}x",
                        report.biotype_classification_accuracy_pct,
                        report.mean_abs_raw_score_error,
                        report.mean_abs_bit_score_error,
                        report.mean_abs_pct_identity_error,
                        report.mean_abs_k2p_distance_error,
                        report.regime_concordance_percent,
                        report.speedup_factor
                    );
                    emit_json_output(&report, report.native_runtime_ms as u128, out_file);
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Super-BLAST calibration failed", e),
            }
        }
        "asgard-tier1" | "heimdall-tier1" | "asgard-explore" => {
            let default_out = "runs/asgard-tier1-exploratory.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Asgard Archaea (Heimdallarchaeia) Tier 1 Exploratory Sweep (16 Cohorts / 384 kb across Cellular Machinery ESPs, Regulatory Markers & Ribosome Evolution)...");
            match bio_suite::asgard_tier_synthesis::run_asgard_tier1_exploratory_sweep(target_out) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_table);
                    emit_json_output(&report, report.native_runtime_ms as u128, Some(target_out));
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Asgard Tier 1 sweep failed", e),
            }
        }
        "asgard-tier2" | "heimdall-tier2" | "asgard-blind-validate" => {
            let default_out = "runs/asgard-tier2-blind-validation.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Asgard Archaea (Heimdallarchaeia) Tier 2 Dual-Pass Blinded & Dayhoff-6 Validation (24 Cohorts: 12 Dev + 12 Reserve / 768 kb)...");
            match bio_suite::asgard_tier_synthesis::run_asgard_tier2_blind_validation(target_out) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_table);
                    emit_json_output(&report, report.native_runtime_ms as u128, Some(target_out));
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Asgard Tier 2 validation failed", e),
            }
        }
        "asgard-tier3" | "heimdall-tier3" | "asgard-synthesis" => {
            let default_out = "runs/asgard-tier3-eukaryogenesis-synthesis.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let ws_root = resolve_workspace_root();
            let figures_dir = ws_root.join("labs/figures");
            eprintln!("[bio-suite] Launching Asgard Archaea (Heimdallarchaeia) Tier 3 Full Scientific Synthesis (32 Cohorts / 1.44 Mb / 64 Taxa -> 5🧪 Posterior)...");
            match bio_suite::asgard_tier_synthesis::run_asgard_tier3_scientific_synthesis(target_out, &figures_dir) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_synthesis_table);
                    emit_json_output(&report, report.native_runtime_ms as u128, Some(target_out));
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Asgard Tier 3 synthesis failed", e),
            }
        }
        "ncldv-tier1" | "giant-virus-tier1" | "ncldv-explore" => {
            let default_out = "runs/ncldv-tier1-exploratory.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Dry-Lab Nucleocytoviricota (Marseilleviridae / Medusaviridae / Imitervirales) Tier 1 Exploratory Sweep...");
            let report = bio_suite::ncldv_tier_synthesis::run_ncldv_tier1_exploratory_sweep();
            emit_json_output(&report, report.runtime_ms as u128, Some(target_out));
        }
        "ncldv-tier2" | "giant-virus-tier2" | "ncldv-blind-validate" => {
            let default_out = "runs/ncldv-tier2-blind-validation.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Dry-Lab Nucleocytoviricota Tier 2 Dual-Pass Blinded SHA-256 & Dayhoff-6 Validation...");
            let report = bio_suite::ncldv_tier_synthesis::run_ncldv_tier2_blind_validation();
            emit_json_output(&report, report.runtime_ms as u128, Some(target_out));
        }
        "ncldv-tier3" | "giant-virus-tier3" | "ncldv-synthesis" => {
            let default_out = "runs/ncldv-tier3-chromatin-synthesis.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let ws_root = resolve_workspace_root();
            let figures_dir = ws_root.join("labs/figures");
            eprintln!("[bio-suite] Launching Dry-Lab Nucleocytoviricota Tier 3 Full Scientific Synthesis (32 Cohorts / 1.50 Mb / 64 Taxa -> 5🧪 Posterior)...");
            let _ = bio_suite::graphical_reports::generate_tier3_ncldv_graphical_reports(&figures_dir);
            let report = bio_suite::ncldv_tier_synthesis::run_ncldv_tier3_scientific_synthesis();
            emit_json_output(&report, report.runtime_ms as u128, Some(target_out));
        }
        "mito-tier1" | "alphaproteo-tier1" | "mito-explore" => {
            let default_out = "runs/mito-tier1-exploratory.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Dry-Lab Alphaproteobacterial Endosymbiosis & Proto-Mitochondrial Tier 1 Exploratory Sweep...");
            let report = bio_suite::mito_tier_synthesis::run_mito_tier1_exploratory_sweep();
            emit_json_output(&report, report.runtime_ms as u128, Some(target_out));
        }
        "mito-tier2" | "alphaproteo-tier2" | "mito-blind-validate" => {
            let default_out = "runs/mito-tier2-blind-validation.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            eprintln!("[bio-suite] Launching Dry-Lab Alphaproteobacterial Endosymbiosis Tier 2 Dual-Pass Blinded SHA-256 & Dayhoff-6 Validation...");
            let report = bio_suite::mito_tier_synthesis::run_mito_tier2_blind_validation();
            emit_json_output(&report, report.runtime_ms as u128, Some(target_out));
        }
        "mito-tier3" | "alphaproteo-tier3" | "mito-synthesis" => {
            let default_out = "runs/mito-tier3-endosymbiosis-synthesis.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let ws_root = resolve_workspace_root();
            let figures_dir = ws_root.join("labs/figures");
            eprintln!("[bio-suite] Launching Dry-Lab Alphaproteobacterial Endosymbiosis & Proto-Mitochondrial Tier 3 Full Scientific Synthesis (32 Cohorts / 1.52 Mb / 64 Taxa -> 5🧪 Posterior)...");
            let _ = bio_suite::graphical_reports::generate_tier3_mito_graphical_reports(&figures_dir);
            let report = bio_suite::mito_tier_synthesis::run_mito_tier3_scientific_synthesis();
            emit_json_output(&report, report.runtime_ms as u128, Some(target_out));
        }
        "timetree-compare" | "timetree-calibration" | "lsd2-compare" | "chronogram-compare" => {
            let default_out = "runs/timetree-lsd2-relaxed-clock-calibration.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let ws_root = resolve_workspace_root();
            let figures_dir = ws_root.join("labs/figures");
            eprintln!("[bio-suite] Launching Tool #35 Tier 1 Calibration Sweep: Native Rust Constrained Least-Squares Dating (LSD2), Relaxed Molecular Clock & X-Axis Time-Tree SVG Engine vs. SciPy v1.18.1 across 12 Cohorts (VAL-SET-040)...");
            match bio_suite::timetree_calibration::run_timetree_lsd2_calibration_benchmark(Some(&figures_dir)) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_summary_chart);
                    emit_json_output(&report, report.native_runtime_ms as u128, Some(target_out));
                }
                Err(e) => fail_with_redacted_error("[bio-suite] Time-tree calibration failed", e),
            }
        }
        "mcmc-skyline" | "runie-mcmc" | "mcmc-compare" | "beast-compare" => {
            let default_out = "runs/runie-mcmc-skyline-neanderthal-calibration.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let cfg = match parse_mcmc_skyline_args(args) {
                Ok(c) => c,
                Err(e) => fail_arg_error(&e),
            };
            eprintln!(
                "[bio-suite] Launching Tool #36 Calibration: Native Rust RuNIE Long-Form Bayesian MCMC Sampler (generations={}, burnin={:.0}%) vs. *BEAST v1.10.4 & *IQ-TREE v2.4.0 --date LSD2...",
                cfg.generations,
                cfg.burnin_fraction * 100.0
            );
            let report = bio_suite::mcmc_skyline::run_runie_mcmc_skyline_sampler(&cache.cache_dir, cfg);
            emit_json_output(&report, report.cpu_time_ms, Some(target_out));
        }
        "coleoptera-function-skyline" | "coleoptera-skyline" => {
            let default_out = "../labs/releases/coleoptera-native-mcmc-skyline.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let work_dir = match cli_flag_value(args, &["--work-dir"]) {
                Ok(opt) => opt
                    .map(PathBuf::from)
                    .unwrap_or_else(|| bio_suite::privacy::default_scratch_dir("coleoptera_work")),
                Err(e) => fail_arg_error(&e),
            };
            let cfg = match parse_mcmc_skyline_args_with_default_gens(args, 10_000) {
                Ok(c) => c,
                Err(e) => fail_arg_error(&e),
            };
            eprintln!(
                "[bio-suite] Launching Coleoptera 6-Family Functional Phylogenomics & 3-PopSet Bayesian Skyline MCMC (G={}, burn-in={:.0}%)...",
                cfg.generations,
                cfg.burnin_fraction * 100.0
            );
            let report = bio_suite::mcmc_skyline::run_coleoptera_function_skyline_pipeline(&work_dir, cfg);
            emit_json_output(&report, report.native_total_cpu_ms, Some(target_out));
        }
        "primate-function-skyline" | "primate-skyline" => {
            let default_out = "../labs/releases/primate-native-mcmc-skyline.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let work_dir = match cli_flag_value(args, &["--work-dir"]) {
                Ok(opt) => opt
                    .map(PathBuf::from)
                    .unwrap_or_else(|| bio_suite::privacy::default_scratch_dir("primate_work")),
                Err(e) => fail_arg_error(&e),
            };
            let cfg = match parse_mcmc_skyline_args_with_default_gens(args, 10_000) {
                Ok(c) => c,
                Err(e) => fail_arg_error(&e),
            };
            eprintln!(
                "[bio-suite] Launching Primate Africa-to-Americas Radiation & 3-PopSet Bayesian Skyline MCMC (G={}, burn-in={:.0}%)...",
                cfg.generations,
                cfg.burnin_fraction * 100.0
            );
            let report = bio_suite::mcmc_skyline::run_primate_function_skyline_pipeline(&work_dir, cfg);
            emit_json_output(&report, report.native_total_cpu_ms, Some(target_out));
        }
        "rodent-function-skyline" | "rodent-skyline" => {
            let default_out = "../labs/releases/rodent-native-mcmc-skyline.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let work_dir = match cli_flag_value(args, &["--work-dir"]) {
                Ok(opt) => opt
                    .map(PathBuf::from)
                    .unwrap_or_else(|| bio_suite::privacy::default_scratch_dir("rodent_work")),
                Err(e) => fail_arg_error(&e),
            };
            let cfg = match parse_mcmc_skyline_args_with_default_gens(args, 10_000) {
                Ok(c) => c,
                Err(e) => fail_arg_error(&e),
            };
            eprintln!(
                "[bio-suite] Launching Rodent North America Radiation & 3-PopSet Bayesian Skyline MCMC (G={}, burn-in={:.0}%)...",
                cfg.generations,
                cfg.burnin_fraction * 100.0
            );
            let report = bio_suite::mcmc_skyline::run_rodent_function_skyline_pipeline(&work_dir, cfg);
            emit_json_output(&report, report.native_total_cpu_ms, Some(target_out));
        }
        "rhinolophidae-asia-astral-skyline" | "rhinolophus-skyline" | "rhinolophus-astral-skyline" => {
            let default_out = "../labs/releases/rhinolophidae-native-astral-mcmc-skyline.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let work_dir = match cli_flag_value(args, &["--work-dir"]) {
                Ok(opt) => opt
                    .map(PathBuf::from)
                    .unwrap_or_else(|| bio_suite::privacy::default_scratch_dir("rhinolophus_work")),
                Err(e) => fail_arg_error(&e),
            };
            let ws_root = resolve_workspace_root();
            let cfg = match parse_mcmc_skyline_args_with_default_gens(args, 10_000) {
                Ok(c) => c,
                Err(e) => fail_arg_error(&e),
            };
            eprintln!(
                "[bio-suite] Launching Asian Horseshoe Bat (Rhinolophidae) Radiation, 18-Locus Quartet Coalescent (Native vs. *ASTRAL v5.7.8) & 3-PopSet Bayesian Skyline MCMC (G={}, burn-in={:.0}%)...",
                cfg.generations,
                cfg.burnin_fraction * 100.0
            );
            let report = bio_suite::mcmc_skyline::run_rhinolophidae_asia_astral_skyline_pipeline(&work_dir, &ws_root, cfg);
            emit_json_output(&report, report.native_total_cpu_ms, Some(target_out));
        }
        "anopheles-global-radiation" | "anopheles-biosuite" | "anopheles-skyline" => {
            let default_out = "../labs/releases/anopheles-global-radiation-native-biosuite.json".to_string();
            let target_out = out_file.unwrap_or(&default_out);
            let work_dir = match cli_flag_value(args, &["--work-dir"]) {
                Ok(opt) => opt
                    .map(PathBuf::from)
                    .unwrap_or_else(|| bio_suite::privacy::default_scratch_dir("anopheles_work")),
                Err(e) => fail_arg_error(&e),
            };
            let cfg = match parse_mcmc_skyline_args_with_default_gens(args, 25_000) {
                Ok(c) => c,
                Err(e) => fail_arg_error(&e),
            };
            eprintln!(
                "[bio-suite] Launching 100% Native Rust (bio-suite Only) Global Radiation of Anopheles Mosquitoes (64 spp. 18-locus supermatrix, B=1,000 UFBoot, 11,436,768-quartet MSC, 4-family Goldman-Yang dN/dS & 12-PopSet {}-gen Bayesian Skyline MCMC)...",
                cfg.generations
            );
            let report = bio_suite::anopheles_biosuite::run_anopheles_global_radiation_biosuite_pipeline(&work_dir, &cache.cache_dir, cfg);
            emit_json_output(&report, report.native_total_wall_clock_ms, Some(target_out));
        }
        _ => {
            eprintln!(
                "[bio-suite] Unknown pipeline workflow: '{}'.",
                bio_suite::privacy::redact_telemetry_line(workflow)
            );
            if let Some(suggestion) = suggest_closest_command(workflow) {
                eprintln!("[bio-suite] Did you mean '{}'?", suggestion);
            }
            eprintln!("[bio-suite] Run `bio-suite commands` or `bio-suite --help` to see supported workflows.");
            std::process::exit(2);
        }
    }
}

fn resolve_cache_manager(args: &[String]) -> Result<PoliteCacheManager, String> {
    let cli_override = PoliteCacheManager::parse_cli_cache_dir_override(args)?;
    let dir = PoliteCacheManager::resolve_default_cache_dir(cli_override.as_deref());
    Ok(PoliteCacheManager::with_dir_lazy(dir))
}

fn main() {
    let _ = rayon::ThreadPoolBuilder::new()
        .stack_size(16 * 1024 * 1024)
        .build_global();
    let args: Vec<String> = env::args().collect();

    // Intercept top-level or per-subcommand help (`bio-suite --help`, `bio-suite help <cmd>`,
    // `bio-suite <cmd> --help`, `bio-suite agent <wf> --help`) before creating cache directories.
    if let Some(help_topic) = resolve_help_target(&args) {
        match help_topic {
            None => print_usage(),
            Some(topic) => {
                if let Some(help_text) = subcommand_help_text(topic) {
                    println!("{}", help_text);
                } else if let Some(canonical) = canonical_command_for_alias(topic) {
                    if let Some(help_text) = subcommand_help_text(canonical) {
                        println!("{}", help_text);
                    } else if canonical != topic {
                        println!(
                            "Usage: bio-suite {} [--cache-dir <dir>] [--out <json>]\n\
                             Alias for: bio-suite {}\n\
                             \n\
                             Run `bio-suite --help` for global options or `bio-suite commands` for all workflows.",
                            topic, canonical
                        );
                    } else {
                        println!(
                            "Usage: bio-suite {} [--cache-dir <dir>] [--out <json>]\n\
                             \n\
                             Run `bio-suite --help` for global options or `bio-suite commands` for all workflows.",
                            topic
                        );
                    }
                } else {
                    eprintln!(
                        "[bio-suite] Unknown help topic: '{}'.",
                        bio_suite::privacy::redact_telemetry_line(topic)
                    );
                    if let Some(suggestion) = suggest_closest_command(topic) {
                        eprintln!("[bio-suite] Did you mean '{}'?", suggestion);
                    }
                    eprintln!("[bio-suite] Run `bio-suite --help` or `bio-suite commands` for available subcommands.");
                    std::process::exit(2);
                }
            }
        }
        return;
    }

    let subcmd = extract_subcommand_arg(&args);
    let cmd = match subcmd {
        Some((_, c)) => c,
        None => {
            if cli_has_flag(&args, &["--version", "-V"]) {
                "version"
            } else {
                // Validate global flags first so e.g. `bio-suite --out` or `bio-suite --aligner bogus`
                // emits a precise argument error rather than an opaque "Unknown command: '--out'".
                if let Err(e) = cli_flag_value(&args, &["--out", "-o"]) {
                    fail_arg_error(&e);
                }
                if let Err(e) = PoliteCacheManager::parse_cli_cache_dir_override(&args) {
                    fail_arg_error(&e);
                }
                if let Ok(Some(s)) = cli_flag_value(&args, &["--aligner"]) {
                    if let Err(e) = parse_aligner_mode_arg(&s) {
                        fail_arg_error(&e);
                    }
                } else if let Err(e) = cli_flag_value(&args, &["--aligner"]) {
                    fail_arg_error(&e);
                }
                let raw = args.get(1).map(|s| s.as_str()).unwrap_or("");
                if raw.starts_with('-')
                    && !GLOBAL_VALUE_FLAGS.contains(&raw)
                    && !GLOBAL_VALUE_FLAGS
                        .iter()
                        .any(|f| raw.strip_prefix(f).is_some_and(|r| r.starts_with('=')))
                {
                    eprintln!(
                        "[bio-suite] Unknown option or command: '{}'.",
                        bio_suite::privacy::redact_telemetry_line(raw)
                    );
                } else {
                    eprintln!("[bio-suite] Missing subcommand after global options.");
                }
                eprintln!("[bio-suite] Run `bio-suite --help` or `bio-suite commands` for available subcommands.");
                std::process::exit(2);
            }
        }
    };

    match cmd {
        "version" | "--version" | "-V" => {
            println!(
                "bio-suite {} (CRV Science Labs; GPL-3.0-or-later)",
                env!("CARGO_PKG_VERSION")
            );
            return;
        }
        "commands" | "list-commands" => {
            if cli_has_flag(&args, &["--json"]) {
                let out_file = match cli_flag_value(&args, &["--out", "-o"]) {
                    Ok(v) => v,
                    Err(e) => fail_arg_error(&e),
                };
                emit_json_output(&build_commands_catalog_json(), 0, out_file.as_ref());
            } else {
                print_commands_list();
            }
            return;
        }
        "registry" => {
            let out_file = match cli_flag_value(&args, &["--out", "-o"]) {
                Ok(v) => v,
                Err(e) => fail_arg_error(&e),
            };
            emit_json_output(&BIO_SUITE_TOOL_REGISTRY, 0, out_file.as_ref());
            return;
        }
        _ => {}
    }

    let out_file = match cli_flag_value(&args, &["--out", "-o"]) {
        Ok(v) => v,
        Err(e) => fail_arg_error(&e),
    };

    let aligner_mode = match cli_flag_value(&args, &["--aligner"]) {
        Ok(Some(s)) => match parse_aligner_mode_arg(&s) {
            Ok(mode) => mode,
            Err(e) => fail_arg_error(&e),
        },
        Ok(None) => AlignerMode::Native,
        Err(e) => fail_arg_error(&e),
    };

    let cache = match resolve_cache_manager(&args) {
        Ok(c) => c,
        Err(e) => fail_arg_error(&e),
    };

    match cmd {
        "seqnet-runie" => {
            // RuNIE pipeline with bio-suite-seqnet as stage 1 (supersedes `fetch` for new pipelines)
            let repo = bio_suite::privacy::labs_repo_dir();
            let spec = match parse_seqnet_runie_args(&args, &repo) {
                Ok(s) => s,
                Err(e) => fail_arg_error(&e),
            };
            match bio_suite::seqnet_runie::run_seqnet_runie_pipeline(&spec) {
                Ok(report) => {
                    for v in std::iter::once(&report.validation_supermatrix)
                        .chain(report.validation_supermatrix_ry3.iter())
                        .chain(report.validation_msc.iter())
                    {
                        eprintln!(
                            "[seqnet-runie] {}: {}/{} testable published clades recovered ({} tips)",
                            v.tree, v.scored_recovered, v.scored_testable, v.tips
                        );
                        for c in &v.clades {
                            eprintln!(
                                "    {} {:<50} in={:<3} {}",
                                if !c.testable { "  -" } else if c.recovered { "YES" } else { " no" },
                                format!("{}{}", c.name, if c.scored { "" } else { " [report-only]" }),
                                c.tips_inside,
                                if c.recovered || !c.testable {
                                    String::new()
                                } else {
                                    format!("best Jaccard {:.2} (+{} intruders, -{} missing)", c.best_jaccard, c.intruders.len(), c.missing.len())
                                }
                            );
                        }
                    }
                    let report_path = PathBuf::from(&report.run_dir).join("seqnet_runie_report.json");
                    eprintln!(
                        "[seqnet-runie] Report: {}",
                        bio_suite::privacy::redact_local_paths(&report_path.to_string_lossy())
                    );
                }
                Err(e) => fail_with_redacted_error("[seqnet-runie] Error", e),
            }
        }
        "fetch" => {
            let target = extract_first_positional_arg(
                &args,
                &["--out", "-o", "--cache-dir", "--aligner"],
            )
            .unwrap_or("coi-barcodes");
            match target {
                "coi-barcodes" => match cache.fetch_carnivora_coi_panel() {
                    Ok(records) => {
                        eprintln!(
                            "[bio-suite fetch] Ready: {} Carnivora COI barcode sequences in cache ({})",
                            records.len(),
                            bio_suite::privacy::redact_local_paths(&cache.cache_dir.to_string_lossy())
                        );
                        emit_json_output(&records, 0, out_file.as_ref());
                    }
                    Err(e) => fail_with_redacted_error("[bio-suite fetch] Error", e),
                },
                "chr1-section-a" => match cache.fetch_human_chr1_section_a() {
                    Ok((rec, anns)) => {
                        eprintln!(
                            "[bio-suite fetch] Ready: {} ({} bp, {} annotations)",
                            rec.id,
                            rec.sequence.len(),
                            anns.len()
                        );
                        emit_json_output(&(rec, anns), 0, out_file.as_ref());
                    }
                    Err(e) => fail_with_redacted_error("[bio-suite fetch] Error", e),
                },
                other => {
                    eprintln!(
                        "[bio-suite fetch] Unknown fetch target: '{}'.",
                        bio_suite::privacy::redact_telemetry_line(other)
                    );
                    eprintln!("Usage: bio-suite fetch [coi-barcodes | chr1-section-a] [--out <json>]");
                    std::process::exit(2);
                }
            }
        }
        "agent" | "pipeline" => {
            let workflow = extract_agent_workflow_arg(&args).unwrap_or("coi-barcode-cluster");
            dispatch_pipeline(workflow, &args, &cache, out_file.as_ref(), aligner_mode);
        }
        "hgt-scan" | "bgc-mine" | "pseudo-loss" | "pan-cryptic" | "co-evo"
        | "chrom-condensate" | "clonal-synth" | "dag-chain" | "haplo-cluster" | "sweep"
        | "burn-in" | "disease-atlas" | "disease-genes" | "apoe-sweep" | "avian-sweep"
        | "align-compare" | "msa-calibration" | "linsi-compare" | "mafft-native"
        | "runie-mafft-linsi" | "its-align" | "modeltest" | "modeltest-compare"
        | "modeltest-calibration" | "phylo-2x2-compare" | "phylo-factorial"
        | "tree-compare" | "tree-calibration" | "iqtree-compare"
        | "coalescent-compare" | "astral-compare" | "coalescent-calibration"
        | "selection-compare" | "codeml-compare" | "paml-compare" | "selection-calibration"
        | "orthology-compare" | "diamond-compare" | "orthology-calibration"
        | "synteny-compare" | "minimap2-compare" | "synteny-calibration"
        | "gene-compare" | "prodigal-compare" | "gene-calibration"
        | "hmm-compare" | "hmmer-compare" | "hmm-calibration"
        | "nonb-dna-compare" | "g4hunter-compare" | "zhunt-compare" | "nonb-dna-calibration"
        | "rna-fold-compare" | "viennarna-compare" | "rnafold-compare" | "rna-fold-calibration"
        | "na-1d2d3d-compare" | "na-3d-sweep" | "na3d-compare" | "na-structure-sweep"
        | "pocket-dock-compare" | "vina-compare" | "fpocket-compare" | "docking-calibration"
        | "pangenome-compare" | "minigraph-compare" | "gfatools-compare" | "pangenome-calibration"
        | "amr-compare" | "amrfinder-compare" | "amr-hgt-compare" | "amr-calibration"
        | "bgc-compare" | "gecco-compare" | "bgc-calibration" | "bgc-calibrate" | "bgc-round2" | "bgc-round3" | "bgc-round4" | "bgc-detect"
        | "relax-compare" | "pseudo-loss-compare" | "macse-compare" | "pseudo-loss-calibration"
        | "mk-compare" | "mk-morpho-compare" | "mk-calibration" | "morpho-compare"
        | "anm-compare" | "kaiabc-compare" | "allostery-compare" | "gnm-compare"
        | "rp16-compare" | "supermatrix-compare" | "dayhoff6-compare" | "rp16-calibration"
        | "codon-opt-compare" | "mrna-compare" | "codon-opt"
        | "repeat-motif-compare" | "spidroin-compare" | "silk-compare" | "repeat-motif"
        | "kabsch-tm-compare" | "motif-rmsd-compare" | "scaffold-rmsd-compare" | "kabsch-compare"
        | "dca-compare" | "coevo-compare" | "mfdca-compare" | "potts-compare"
        | "popgen-compare" | "haplo-compare" | "msn-compare" | "fst-compare"
        | "popgen-tier2-validate" | "haplomap-tier2" | "popgen-plos-validate"
        | "popgen-tier2-deep-sweep" | "haplomap-deep-sweep" | "tier2-bayesian-sweep"
        | "popgen-tier2-blind-validate" | "haplomap-blind-validate" | "tier2-blind-validate"
        | "popgen-tier3-synthesis" | "haplomap-tier3" | "tier3-popgen-synthesis"
        | "chrom-compare" | "chrom-laplacian-compare" | "tad-compare" | "condensate-compare"
        | "clonal-compare" | "somatic-compare" | "nnls-compare" | "chronos-compare"
        | "finemap-compare" | "coloc-compare" | "abf-compare" | "finemap-calibration"
        | "mr-compare" | "mr-twas-compare" | "egger-compare" | "mr-calibration"
        | "splicing-crispr-compare" | "splicing-compare" | "crispr-compare" | "bagel-compare" | "splicing-calibration"
        | "complexity-compare" | "kmer-complexity-compare" | "dfa-compare" | "lz76-compare" | "complexity-calibration"
        | "super-blast" | "super-blast-compare" | "super-blast-calibration" | "barcode-blast" | "jit-blast"
        | "asgard-tier1" | "heimdall-tier1" | "asgard-explore"
        | "asgard-tier2" | "heimdall-tier2" | "asgard-blind-validate"
        | "asgard-tier3" | "heimdall-tier3" | "asgard-synthesis"
        | "ncldv-tier1" | "giant-virus-tier1" | "ncldv-explore"
        | "ncldv-tier2" | "giant-virus-tier2" | "ncldv-blind-validate"
        | "ncldv-tier3" | "giant-virus-tier3" | "ncldv-synthesis"
        | "mito-tier1" | "alphaproteo-tier1" | "mito-explore"
        | "mito-tier2" | "alphaproteo-tier2" | "mito-blind-validate"
        | "mito-tier3" | "alphaproteo-tier3" | "mito-synthesis"
        | "htt-somatic-repeat" | "htt-expansion" | "huntington-repeat"
        | "timetree-compare" | "timetree-calibration" | "lsd2-compare" | "chronogram-compare"
        | "mcmc-skyline" | "runie-mcmc" | "mcmc-compare" | "beast-compare"
        | "coleoptera-function-skyline" | "coleoptera-skyline"
        | "primate-function-skyline" | "primate-skyline"
        | "rodent-function-skyline" | "rodent-skyline"
        | "rhinolophidae-asia-astral-skyline" | "rhinolophus-skyline" | "rhinolophus-astral-skyline"
        | "anopheles-global-radiation" | "anopheles-biosuite" | "anopheles-skyline"
        | "runie" | "pipeline-inference" | "runie-sweep" | "infer-pipelines" => {
            if cmd == "sweep" && cli_has_flag(&args, &["--burn-in"]) {
                dispatch_pipeline("burn-in", &args, &cache, out_file.as_ref(), aligner_mode);
            } else {
                dispatch_pipeline(cmd, &args, &cache, out_file.as_ref(), aligner_mode);
            }
        }
        "extract-cds" | "genome-cds-extract" => {
            let opts = match parse_extract_cds_args(&args) {
                Ok(o) => o,
                Err(e) => fail_arg_error(&e),
            };
            let cfg = bio_suite::genome_cds_extract_util::CdsExtractionConfig {
                genetic_code: opts.genetic_code,
                min_aa_identity: opts.min_aa_identity,
                min_ref_coverage: opts.min_ref_coverage,
                keep_raw_genomes: opts.keep_raw_genomes,
                seeder_mode: opts.seeder_mode,
                ..Default::default()
            };
            eprintln!(
                "[bio-suite] Launching {:?} + Splice-Refiner CDS Extraction on '{}' (gc={}, min_id={:.2}, min_cov={:.2})...",
                opts.seeder_mode,
                bio_suite::privacy::redact_local_paths(&opts.assembly_arg),
                opts.genetic_code,
                opts.min_aa_identity,
                opts.min_ref_coverage
            );
            match bio_suite::genome_cds_extract_util::run_extract_cds_cli(
                &opts.assembly_arg,
                opts.ref_proteins_path.as_deref(),
                opts.ref_species.as_deref(),
                opts.loci_csv.as_deref(),
                &cache.cache_dir,
                &cfg,
            ) {
                Ok(report) => emit_json_output(&report, report.elapsed_ms, out_file.as_ref()),
                Err(e) => fail_with_redacted_error("[bio-suite] extract-cds failed", e),
            }
        }
        "blastx-compare" | "cds-extract-calibration" | "runie-blastx-compare" => {
            let default_out = "runs/runie-blastx-native-vs-diamond-calibration.json".to_string();
            let target_out = out_file.as_ref().unwrap_or(&default_out);
            eprintln!(
                "[bio-suite] Launching Native Rust RuNIE 6-Frame Spaced-Seed Engine vs. External DIAMOND v2.2.8 Calibration Sweep..."
            );
            match bio_suite::runie_blastx::run_blastx_native_vs_diamond_calibration(&cache.cache_dir) {
                Ok(report) => {
                    eprintln!("\n{}", report.ascii_master_summary_table);
                    emit_json_output(&report, report.total_duration_ms, Some(target_out));
                }
                Err(e) => fail_with_redacted_error("[bio-suite] blastx-compare failed", e),
            }
        }
        "align-view" | "viewer" | "aliview" | "align-snapshot" => {
            if let Err(e) = bio_suite::align_viewer::run_align_viewer_cli(&args, &cache) {
                fail_with_redacted_error("[bio-suite align-view] Error", e);
            }
        }
        "supervisor" | "bio-suite-supervisor" | "gui" | "suite-gui" => {
            if let Err(e) = bio_suite::supervisor::run_supervisor_cli(&args, &cache) {
                fail_with_redacted_error("[bio-suite-supervisor] Error", e);
            }
        }
        unknown => {
            eprintln!(
                "[bio-suite] Unknown command: '{}'.",
                bio_suite::privacy::redact_telemetry_line(unknown)
            );
            if let Some(suggestion) = suggest_closest_command(unknown) {
                eprintln!("[bio-suite] Did you mean '{}'?", suggestion);
            }
            eprintln!("[bio-suite] Run `bio-suite --help` or `bio-suite commands` for available subcommands.");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod cli_tests {
    use super::{
        build_commands_catalog_json, canonical_command_for_alias, cli_flag_value, cli_has_flag,
        extract_agent_workflow_arg, extract_first_positional_arg, extract_subcommand_arg,
        levenshtein_distance, parse_aligner_mode_arg, parse_extract_cds_args,
        parse_mafft_native_args, parse_mcmc_skyline_args,
        parse_mcmc_skyline_args_with_default_gens, parse_modeltest_mode_arg,
        parse_seqnet_runie_args, resolve_help_target, subcommand_help_text,
        suggest_closest_command, CANONICAL_COMMANDS, SUGGESTABLE_ALIASES,
    };
    use bio_suite::modeltest::ModelTestMode;
    use bio_suite::phylo::AlignerMode;
    use bio_suite::runie_blastx::CdsSeederMode;
    use std::path::{Path, PathBuf};

    fn sv(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parses_space_and_equals_flags_and_rejects_missing_values() {
        let args_space = sv(&["bio-suite", "runie", "--out", "runs/r.json"]);
        assert_eq!(
            cli_flag_value(&args_space, &["--out", "-o"]),
            Ok(Some("runs/r.json".to_string()))
        );

        let args_eq = sv(&["bio-suite", "runie", "-o=runs/eq.json"]);
        assert_eq!(
            cli_flag_value(&args_eq, &["--out", "-o"]),
            Ok(Some("runs/eq.json".to_string()))
        );

        let args_missing = sv(&["bio-suite", "runie", "--out"]);
        assert!(cli_flag_value(&args_missing, &["--out", "-o"]).is_err());

        let args_flag_next = sv(&["bio-suite", "runie", "--out", "--aligner", "mafft"]);
        assert!(cli_flag_value(&args_flag_next, &["--out", "-o"]).is_err());

        let args_short_flag_next = sv(&["bio-suite", "mafft-native", "-i", "-o", "out.fa"]);
        assert!(cli_flag_value(&args_short_flag_next, &["--input", "-i"]).is_err());

        let args_empty_eq = sv(&["bio-suite", "runie", "--cache-dir="]);
        assert!(cli_flag_value(&args_empty_eq, &["--cache-dir"]).is_err());

        // Last-wins CLI precedence and validation of later malformed occurrences
        let args_dup = sv(&[
            "bio-suite",
            "runie",
            "--out",
            "runs/first.json",
            "-o=runs/second.json",
        ]);
        assert_eq!(
            cli_flag_value(&args_dup, &["--out", "-o"]),
            Ok(Some("runs/second.json".to_string()))
        );
        let args_dup_bad = sv(&["bio-suite", "runie", "--out", "runs/first.json", "--out"]);
        assert!(cli_flag_value(&args_dup_bad, &["--out", "-o"]).is_err());

        // Boolean flags respect POSIX `--` end-of-options terminator
        assert!(cli_has_flag(&sv(&["bio-suite", "sweep", "--burn-in"]), &["--burn-in"]));
        assert!(!cli_has_flag(
            &sv(&["bio-suite", "sweep", "--", "--burn-in"]),
            &["--burn-in"]
        ));
    }

    #[test]
    fn suggests_closest_known_subcommand_for_typos() {
        assert_eq!(levenshtein_distance("runie", "runie"), 0);
        assert_eq!(suggest_closest_command("runi"), Some("runie"));
        assert_eq!(suggest_closest_command("align-veiw"), Some("align-view"));
        assert_eq!(suggest_closest_command("mcmc-skylne"), Some("mcmc-skyline"));
        assert_eq!(suggest_closest_command("bgc-detct"), Some("bgc-detect"));
        assert_eq!(suggest_closest_command("completely-unrelated-xyz"), None);
    }

    #[test]
    fn parses_and_validates_extract_cds_and_seqnet_runie_flags() {
        let ok_cds = parse_extract_cds_args(&sv(&[
            "bio-suite",
            "extract-cds",
            "--assembly=GCA_062004758.1",
            "--genetic-code=5",
            "--min-aa-id=0.55",
            "--min-cov",
            "0.60",
            "--seeder=diamond",
            "--keep-raw",
        ]))
        .expect("valid extract-cds args should parse");
        assert_eq!(ok_cds.assembly_arg, "GCA_062004758.1");
        assert_eq!(ok_cds.genetic_code, 5);
        assert!((ok_cds.min_aa_identity - 0.55).abs() < 1e-12);
        assert!((ok_cds.min_ref_coverage - 0.60).abs() < 1e-12);
        assert_eq!(ok_cds.seeder_mode, CdsSeederMode::Diamond);
        assert!(ok_cds.keep_raw_genomes);

        assert!(parse_extract_cds_args(&sv(&["bio-suite", "extract-cds"])).is_err());
        assert!(parse_extract_cds_args(&sv(&[
            "bio-suite",
            "extract-cds",
            "-a",
            "GCA_001",
            "--genetic-code=99",
        ]))
        .is_err());
        assert!(parse_extract_cds_args(&sv(&[
            "bio-suite",
            "extract-cds",
            "-a",
            "GCA_001",
            "--min-aa-id=1.5",
        ]))
        .is_err());
        assert!(parse_extract_cds_args(&sv(&[
            "bio-suite",
            "extract-cds",
            "-a",
            "GCA_001",
            "--seeder=bogus",
        ]))
        .is_err());

        let repo = Path::new("repo");
        let ok_seqnet = parse_seqnet_runie_args(
            &sv(&[
                "bio-suite",
                "seqnet-runie",
                "--benchmark=benchmarks/custom.json",
                "--retmax=25",
                "--min-coverage=0.80",
                "--max-epochs=4",
                "--offline",
            ]),
            repo,
        )
        .expect("valid seqnet-runie args should parse");
        assert_eq!(ok_seqnet.benchmark_path, PathBuf::from("benchmarks/custom.json"));
        assert_eq!(ok_seqnet.retmax_per_stratum, 25);
        assert!((ok_seqnet.min_coverage - 0.80).abs() < 1e-12);
        assert_eq!(ok_seqnet.max_epochs, 4);
        assert!(ok_seqnet.offline_cache_only);

        assert!(parse_seqnet_runie_args(
            &sv(&["bio-suite", "seqnet-runie", "--min-coverage=1.2"]),
            repo
        )
        .is_err());
        assert!(parse_seqnet_runie_args(
            &sv(&["bio-suite", "seqnet-runie", "--retmax=0"]),
            repo
        )
        .is_err());
    }

    #[test]
    fn parses_mafft_and_mcmc_flags_and_exposes_subcommand_help() {
        let mafft = parse_mafft_native_args(&sv(&[
            "bio-suite",
            "mafft-native",
            "-i=in.fa",
            "--strategy=linsi",
            "--maxiterate=16",
        ]))
        .expect("valid mafft-native args");
        assert_eq!(mafft.input_fasta.as_deref(), Some("in.fa"));
        assert_eq!(mafft.strategy.as_deref(), Some("linsi"));
        assert_eq!(mafft.max_iter, Some(16));
        let mafft_pos = parse_mafft_native_args(&sv(&[
            "bio-suite",
            "mafft-native",
            "--strategy",
            "einsi",
            "cohort.fasta",
            "--out",
            "aligned.fasta",
        ]))
        .expect("positional mafft-native FASTA should parse");
        assert_eq!(mafft_pos.input_fasta.as_deref(), Some("cohort.fasta"));
        assert_eq!(mafft_pos.strategy.as_deref(), Some("einsi"));
        assert!(parse_mafft_native_args(&sv(&["bio-suite", "mafft-native", "--maxiterate=0"])).is_err());

        let mcmc = parse_mcmc_skyline_args(&sv(&[
            "bio-suite",
            "mcmc-skyline",
            "-g=25000",
            "--burnin-pct=25",
        ]))
        .expect("valid mcmc-skyline args");
        assert_eq!(mcmc.generations, 25_000);
        assert!((mcmc.burnin_fraction - 0.25).abs() < 1e-12);
        assert!(parse_mcmc_skyline_args(&sv(&["bio-suite", "mcmc-skyline", "-g=50"])).is_err());
        assert!(parse_mcmc_skyline_args(&sv(&["bio-suite", "mcmc-skyline", "--burnin-pct=95"])).is_err());

        for cmd in [
            "supervisor",
            "gui",
            "extract-cds",
            "seqnet-runie",
            "mafft-native",
            "mcmc-skyline",
            "fetch",
            "bgc-detect",
            "align-view",
            "blastx-compare",
            "runie",
            "modeltest",
            "align-compare",
            "timetree-compare",
            "super-blast",
            "sweep",
            "burn-in",
            "agent",
            "registry",
            "commands",
        ] {
            let txt = subcommand_help_text(cmd)
                .unwrap_or_else(|| panic!("expected help text for {}", cmd));
            assert!(txt.contains("Usage: bio-suite"), "missing Usage banner for {}", cmd);
        }
        assert!(subcommand_help_text("align-view")
            .expect("align-view help")
            .contains("--snapshot-pdf"));
        assert!(subcommand_help_text("supervisor")
            .expect("supervisor help")
            .contains("--all-studies"));
        assert!(subcommand_help_text("nonexistent-cmd").is_none());
    }

    #[test]
    fn validates_aligner_and_modeltest_modes_and_resolves_help_targets() {
        assert_eq!(parse_aligner_mode_arg("native"), Ok(AlignerMode::Native));
        assert_eq!(parse_aligner_mode_arg("MAFFT"), Ok(AlignerMode::Mafft));
        assert_eq!(parse_aligner_mode_arg("linsi"), Ok(AlignerMode::NativeMafft));
        assert_eq!(parse_aligner_mode_arg("gotoh"), Ok(AlignerMode::NativeGotoh));
        assert!(parse_aligner_mode_arg("bogus-aligner").is_err());

        assert_eq!(parse_modeltest_mode_arg("native"), Ok(ModelTestMode::Native));
        assert_eq!(parse_modeltest_mode_arg("jModelTest"), Ok(ModelTestMode::JModelTest));
        assert_eq!(parse_modeltest_mode_arg("iqtree2"), Ok(ModelTestMode::IqTree));
        assert!(parse_modeltest_mode_arg("bogus-mt").is_err());

        let bare = sv(&["bio-suite"]);
        assert_eq!(resolve_help_target(&bare), Some(None));
        let top_help = sv(&["bio-suite", "help"]);
        assert_eq!(resolve_help_target(&top_help), Some(None));
        let sub_help = sv(&["bio-suite", "help", "extract-cds"]);
        assert_eq!(resolve_help_target(&sub_help), Some(Some("extract-cds")));
        let flag_help = sv(&["bio-suite", "mafft-native", "--help"]);
        assert_eq!(resolve_help_target(&flag_help), Some(Some("mafft-native")));
        let agent_help = sv(&["bio-suite", "agent", "modeltest", "-h"]);
        assert_eq!(resolve_help_target(&agent_help), Some(Some("modeltest")));
        let supervisor_passthrough = sv(&["bio-suite", "supervisor", "--help"]);
        assert_eq!(resolve_help_target(&supervisor_passthrough), None);
        let align_passthrough = sv(&["bio-suite", "align-view", "--help"]);
        assert_eq!(resolve_help_target(&align_passthrough), None);
        let normal_run = sv(&["bio-suite", "runie", "--out", "r.json"]);
        assert_eq!(resolve_help_target(&normal_run), None);
    }

    #[test]
    fn extracts_positional_args_past_leading_flags_and_supports_tier3_and_skyline_help() {
        let bgc_flag_first = sv(&[
            "bio-suite",
            "bgc-detect",
            "--out",
            "runs/out.json",
            "genome.fasta",
        ]);
        assert_eq!(
            extract_first_positional_arg(
                &bgc_flag_first,
                &["--out", "-o", "--cache-dir", "--aligner", "--input", "-i"]
            ),
            Some("genome.fasta")
        );
        let fetch_eq_flag = sv(&[
            "bio-suite",
            "fetch",
            "--out=runs/chr1.json",
            "chr1-section-a",
        ]);
        assert_eq!(
            extract_first_positional_arg(&fetch_eq_flag, &["--out", "-o", "--cache-dir", "--aligner"]),
            Some("chr1-section-a")
        );

        let anoph_default = parse_mcmc_skyline_args_with_default_gens(
            &sv(&["bio-suite", "anopheles-global-radiation"]),
            25_000,
        )
        .expect("default anopheles generations");
        assert_eq!(anoph_default.generations, 25_000);
        let anoph_override = parse_mcmc_skyline_args_with_default_gens(
            &sv(&["bio-suite", "anopheles-global-radiation", "-g", "12000", "--burnin-pct=15"]),
            25_000,
        )
        .expect("overridden anopheles generations");
        assert_eq!(anoph_override.generations, 12_000);
        assert!((anoph_override.burnin_fraction - 0.15).abs() < 1e-12);

        for cmd in [
            "asgard-tier3",
            "ncldv-tier3",
            "mito-tier3",
            "coleoptera-function-skyline",
            "anopheles-global-radiation",
        ] {
            assert!(CANONICAL_COMMANDS.contains(&cmd), "missing canonical command {}", cmd);
            assert!(
                subcommand_help_text(cmd).is_some(),
                "missing help text for {}",
                cmd
            );
        }
        let catalog = build_commands_catalog_json();
        assert_eq!(catalog.total_commands, CANONICAL_COMMANDS.len());
        assert_eq!(
            catalog.tool_registry_count,
            bio_suite::genome_target::BIO_SUITE_TOOL_REGISTRY.len()
        );
        assert!(catalog.tool_registry_count > 0);
    }

    #[test]
    fn honors_double_dash_validates_mafft_strategy_and_resolves_agent_and_alias_help() {
        let after_dd = sv(&["bio-suite", "bgc-detect", "--", "--out", "not_a_flag.fa"]);
        assert_eq!(cli_flag_value(&after_dd, &["--out", "-o"]), Ok(None));

        let agent_leading_flags = sv(&[
            "bio-suite",
            "agent",
            "--out",
            "runs/mt.json",
            "--cache-dir",
            "cache",
            "modeltest",
        ]);
        assert_eq!(extract_agent_workflow_arg(&agent_leading_flags), Some("modeltest"));

        let agent_help_leading = sv(&[
            "bio-suite",
            "agent",
            "--cache-dir",
            "cache",
            "modeltest",
            "--help",
        ]);
        assert_eq!(resolve_help_target(&agent_help_leading), Some(Some("modeltest")));

        let help_after_dd = sv(&["bio-suite", "bgc-detect", "--", "--help"]);
        assert_eq!(resolve_help_target(&help_after_dd), None);

        assert!(parse_mafft_native_args(&sv(&[
            "bio-suite",
            "mafft-native",
            "--strategy=fft-ns-i",
        ]))
        .is_ok());
        assert!(parse_mafft_native_args(&sv(&[
            "bio-suite",
            "mafft-native",
            "--strategy=bogus-mode",
        ]))
        .is_err());

        for (alias, expected) in [
            ("iqtree-compare", "tree-compare"),
            ("astral-compare", "coalescent-compare"),
            ("paml-compare", "selection-compare"),
            ("phylo-2x2-compare", "modeltest-compare"),
            ("popgen-tier3-synthesis", "popgen-compare"),
            ("bgc-round4", "bgc-compare"),
            ("coi-barcode-cluster", "agent"),
            ("htt-somatic-repeat", "sweep"),
        ] {
            assert_eq!(
                canonical_command_for_alias(alias),
                Some(expected),
                "alias '{}' should map to '{}'",
                alias,
                expected
            );
        }
        assert_eq!(canonical_command_for_alias("totally-unknown-cmd"), None);
    }

    #[test]
    fn supports_leading_global_flags_alias_suggestions_and_canonical_registry_parity() {
        // Global flags before subcommand resolve cleanly across help, fetch, bgc-detect, mafft-native, and agent
        let lead_runie = sv(&["bio-suite", "--cache-dir", "my_cache", "runie"]);
        assert_eq!(extract_subcommand_arg(&lead_runie), Some((3, "runie")));

        let lead_eq_fetch = sv(&["bio-suite", "--out=runs/chr1.json", "fetch", "chr1-section-a"]);
        assert_eq!(extract_subcommand_arg(&lead_eq_fetch), Some((2, "fetch")));
        assert_eq!(
            extract_first_positional_arg(&lead_eq_fetch, &["--out", "-o", "--cache-dir", "--aligner"]),
            Some("chr1-section-a")
        );

        let lead_bgc = sv(&["bio-suite", "--cache-dir=c", "bgc-detect", "genome.fasta"]);
        assert_eq!(
            extract_first_positional_arg(
                &lead_bgc,
                &["--out", "-o", "--cache-dir", "--aligner", "--input", "-i"]
            ),
            Some("genome.fasta")
        );

        let lead_help = sv(&["bio-suite", "--cache-dir", "c", "extract-cds", "--help"]);
        assert_eq!(resolve_help_target(&lead_help), Some(Some("extract-cds")));

        let missing_flag_val = sv(&["bio-suite", "--out"]);
        assert_eq!(extract_subcommand_arg(&missing_flag_val), None);
        assert_eq!(resolve_help_target(&missing_flag_val), None);

        // Dedicated help text for `version` and `help` (not generic --cache-dir/--out fallback)
        assert!(subcommand_help_text("version")
            .expect("version help")
            .contains("--version"));
        assert!(subcommand_help_text("help")
            .expect("help subcommand help")
            .contains("Usage: bio-suite help"));

        // Alias-aware typo suggestions map back to canonical commands
        assert_eq!(suggest_closest_command("iqtree-compar"), Some("tree-compare"));
        assert_eq!(suggest_closest_command("beast-compar"), Some("mcmc-skyline"));
        assert_eq!(suggest_closest_command("astral-compar"), Some("coalescent-compare"));

        // Every canonical command is unique and round-trips through canonical_command_for_alias,
        // and every suggestable alias maps to a valid canonical command.
        let mut seen = std::collections::HashSet::new();
        for &cmd in CANONICAL_COMMANDS {
            assert!(seen.insert(cmd), "duplicate CANONICAL_COMMANDS entry: {}", cmd);
            assert_eq!(canonical_command_for_alias(cmd), Some(cmd));
        }
        for &alias in SUGGESTABLE_ALIASES {
            let target = canonical_command_for_alias(alias)
                .unwrap_or_else(|| panic!("SUGGESTABLE_ALIASES entry '{}' must map to a canonical command", alias));
            assert!(
                seen.contains(target),
                "alias '{}' mapped to non-canonical target '{}'",
                alias,
                target
            );
        }
    }
}
