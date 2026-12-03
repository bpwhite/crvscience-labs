//! `seqnet_runie` — RuNIE pipeline fed by `bio-suite-seqnet` (`bio-suite seqnet-runie`).
//!
//! Stage 1 is `bio-suite-seqnet`: query-driven NCBI Entrez acquisition into a SQLite cache,
//! sequence QC (NUMT stop codons, ambiguity, within-locus outliers, neural consensus) with a
//! non-destructive quarantine ledger, and species-OTU assembly with gap-refill feedback. It
//! supersedes `fetch::PoliteCacheManager` and hard-coded accession lists for new pipelines.
//!
//! 1. seqnet acquisition, QC and OTU assembly
//! 2. per-locus native MAFFT-mimetic alignment
//! 3. per-locus native model selection (BIC) + native ML gene trees + supermatrix ML tree
//! 4. native quartet MSC species tree from the gene trees
//! 5. validation of both trees against clades reported in published studies (benchmark JSON)

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bio_suite_seqnet::config::{AnalysisLevel, ConsensusConfig, ExecutionMode, OtuRank};
use bio_suite_seqnet::neurons::{run_neural_network_schedule, EngineControlFlags};
use bio_suite_seqnet::otu::AssembledSpeciesOtu;

use crate::coalescent::run_native_quartet_coalescent;
use crate::fetch::FastaRecord;
use crate::mafft_native::align_sequences_mafft_native;
use crate::mcmc_skyline::compute_rcfv_4state_and_ry;
use crate::modeltest::run_native_modeltest;
use crate::phylo::AlignedSequence;
use crate::supervisor_study::recode_ry3;
use crate::tree_builder::{infer_native_ml_gene_tree, PhyloRunModel};

// ---------------------------------------------------------------------------
// Benchmark definition (published reference clades)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BenchmarkSource {
    pub key: String,
    pub citation: String,
    pub doi: String,
    #[serde(default)]
    pub pmcid: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReferenceClade {
    pub id: String,
    pub name: String,
    pub families: Vec<String>,
    #[serde(default)]
    pub why_not_scored: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CladeBenchmark {
    pub benchmark_id: String,
    pub title: String,
    pub sources: Vec<BenchmarkSource>,
    pub loci: Vec<String>,
    pub sampling_families: BTreeMap<String, Vec<String>>,
    pub scored_clades: Vec<ReferenceClade>,
    #[serde(default)]
    pub report_only_clades: Vec<ReferenceClade>,
    /// Label for the seqnet run / quarantine ledger (default `Coleoptera`).
    #[serde(default = "default_taxon_group")]
    pub taxon_group: String,
    /// Slice mitochondrial loci from mitogenome records (seqnet mitogenome mode).
    #[serde(default)]
    pub mitogenome_loci: bool,
    /// Entrez `retmax` for the per-family mitogenome query (mitogenome mode).
    #[serde(default)]
    pub mitogenome_retmax_per_family: Option<usize>,
    /// Tips kept per family after OTU assembly (best locus coverage first). Families not listed
    /// keep every OTU.
    #[serde(default)]
    pub species_per_family: BTreeMap<String, usize>,
}

fn default_taxon_group() -> String {
    "Coleoptera".to_string()
}

impl CladeBenchmark {
    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        serde_json::from_str(raw.trim_start_matches('\u{feff}'))
            .map_err(|e| format!("parse {}: {}", path.display(), e))
    }

    pub fn all_families(&self) -> Vec<String> {
        self.sampling_families.values().flatten().cloned().collect()
    }
}

// ---------------------------------------------------------------------------
// Pipeline specification & report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SeqnetRunieSpec {
    pub benchmark_path: PathBuf,
    pub run_dir: PathBuf,
    pub sqlite_path: PathBuf,
    pub database_id: String,
    pub retmax_per_stratum: usize,
    pub refill_directives: usize,
    pub min_coverage: f64,
    pub offline_cache_only: bool,
    pub max_epochs: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocusStageReport {
    pub locus: String,
    pub taxa: usize,
    pub aligned_length: usize,
    pub best_model_bic: String,
    pub ml_model_used: String,
    pub gene_tree_ln_l: f64,
    pub align_ms: f64,
    pub tree_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CladeValidation {
    pub id: String,
    pub name: String,
    pub scored: bool,
    pub testable: bool,
    pub tips_inside: usize,
    pub tips_outside: usize,
    pub recovered: bool,
    /// Support label on the recovering branch when the tree carries one.
    pub support: Option<f64>,
    /// Best-matching split when not recovered: (Jaccard, intruders, missing).
    pub best_jaccard: f64,
    pub intruders: Vec<String>,
    pub missing: Vec<String>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TreeValidation {
    pub tree: String,
    pub tips: usize,
    pub scored_testable: usize,
    pub scored_recovered: usize,
    pub recovery_fraction: f64,
    pub clades: Vec<CladeValidation>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SeqnetRunieReport {
    pub benchmark_id: String,
    pub run_dir: String,
    pub seqnet_run_id: String,
    pub seqnet_converged: bool,
    pub seqnet_epochs: usize,
    pub sequences_cached: usize,
    pub sequences_fetched_live: usize,
    pub sequences_quarantined: usize,
    /// OTUs from benchmark families before per-family quotas.
    pub otus_assembled: usize,
    pub otus: usize,
    pub families_sampled: BTreeMap<String, usize>,
    pub families_missing: Vec<String>,
    pub matrix_occupancy: f64,
    pub loci: Vec<LocusStageReport>,
    pub supermatrix_length: usize,
    pub supermatrix_ln_l: f64,
    pub supermatrix_ry3_ln_l: f64,
    pub supermatrix_rcfv_4state: f64,
    pub supermatrix_rcfv_ry3: f64,
    pub msc_normalized_quartet_score: f64,
    pub validation_supermatrix: TreeValidation,
    pub validation_supermatrix_ry3: Option<TreeValidation>,
    pub validation_msc: Option<TreeValidation>,
    pub stage_seconds: BTreeMap<String, f64>,
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

pub fn run_seqnet_runie_pipeline(spec: &SeqnetRunieSpec) -> Result<SeqnetRunieReport, String> {
    let bench = CladeBenchmark::load(&spec.benchmark_path)?;
    let families = bench.all_families();
    let aln_dir = spec.run_dir.join("alignments");
    let tree_dir = spec.run_dir.join("trees");
    fs::create_dir_all(&aln_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&tree_dir).map_err(|e| e.to_string())?;
    let mut stage_seconds = BTreeMap::new();

    // ---- Stage 1: seqnet ------------------------------------------------------------------
    eprintln!(
        "[seqnet-runie] Stage 1/5: seqnet acquisition + QC + OTU assembly ({} families x {} loci)",
        families.len(),
        bench.loci.len()
    );
    let t = Instant::now();
    let cfg = ConsensusConfig {
        taxon_group: bench.taxon_group.clone(),
        analysis_level: AnalysisLevel::MultiLocusPhylogenetic,
        target_loci_count: bench.loci.len(),
        target_nuclear_loci: 0,
        target_mito_loci: 0,
        target_otu_count: 100_000,
        otu_rank: OtuRank::Species,
        min_species_per_genus: 1,
        min_locus_coverage_ratio: spec.min_coverage,
        max_epochs: spec.max_epochs,
        sqlite_path: spec.sqlite_path.clone(),
        database_id: spec.database_id.clone(),
        nexus_output_path: spec.run_dir.join("seqnet_supermatrix.nex"),
        allow_live_entrez: !spec.offline_cache_only,
        execution_mode: ExecutionMode::Headless,
        locus_names: bench.loci.clone(),
        sampling_taxa: families.clone(),
        retmax_per_stratum: spec.retmax_per_stratum,
        max_refill_directives: spec.refill_directives,
        max_refill_loci_per_directive: bench.loci.len(),
        refill_min_coverage: 0.5,
        mitogenome_loci: bench.mitogenome_loci,
        mitogenome_retmax_per_stratum: bench.mitogenome_retmax_per_family.unwrap_or(60),
        ..ConsensusConfig::default()
    };
    let seq = run_neural_network_schedule(&cfg, None, None, EngineControlFlags::new())
        .map_err(|e| format!("seqnet stage failed: {e:#}"))?;
    stage_seconds.insert("1_seqnet".to_string(), t.elapsed().as_secs_f64());

    // Keep only OTUs from the benchmark's families (taxonomy strings name the family directly)
    let fam_set: BTreeSet<&str> = families.iter().map(|s| s.as_str()).collect();
    let otus_all: Vec<AssembledSpeciesOtu> = seq
        .otus
        .iter()
        .filter(|o| fam_set.contains(o.family.as_str()))
        .cloned()
        .collect();
    let otus_assembled = otus_all.len();
    let otus = apply_family_quotas(otus_all, &bench.species_per_family);
    if otus.len() < 8 {
        return Err(format!("only {} OTUs after seqnet; too few for a tree", otus.len()));
    }
    let tip_family: HashMap<String, String> =
        otus.iter().map(|o| (o.terminal_label.clone(), o.family.clone())).collect();
    let mut families_sampled: BTreeMap<String, usize> = BTreeMap::new();
    for o in &otus {
        *families_sampled.entry(o.family.clone()).or_default() += 1;
    }
    let families_missing: Vec<String> = families
        .iter()
        .filter(|f| !families_sampled.contains_key(*f))
        .cloned()
        .collect();
    eprintln!(
        "[seqnet-runie]   {} OTUs kept of {} assembled, from {} of {} families (occupancy {:.1}%, {} quarantined)",
        otus.len(),
        otus_assembled,
        families_sampled.len(),
        families.len(),
        seq.audit.final_matrix_occupancy * 100.0,
        seq.audit.quarantined_count
    );

    // ---- Stage 2-3: per-locus alignment, model selection, gene trees -----------------------
    eprintln!("[seqnet-runie] Stage 2/5 + 3/5: parallel native MSA, model selection and ML gene trees per locus");
    let labels_all: Vec<String> = otus.iter().map(|o| o.terminal_label.clone()).collect();
    let panel = cfg.locus_panel();
    let is_coding: HashMap<String, bool> = panel
        .iter()
        .map(|l| (l.canonical_name.clone(), l.protein_coding))
        .collect();
    let t = Instant::now();
    let per_locus_results: Vec<Result<Option<(String, LocusStageReport, usize, HashMap<String, String>, String)>, String>> = bench
        .loci
        .par_iter()
        .map(|locus| {
            let records: Vec<FastaRecord> = otus
                .iter()
                .filter_map(|o| {
                    o.locus_slots.get(locus).map(|slot| FastaRecord {
                        id: o.terminal_label.clone(),
                        accession: slot.accession_version.clone(),
                        taxon: o.species_binomial.clone(),
                        common_name: String::new(),
                        family: o.family.clone(),
                        gene: locus.clone(),
                        description: format!("{} {} {}", slot.accession_version, o.species_binomial, locus),
                        sequence: slot.sequence_raw.clone(),
                        cached_from_disk: true,
                    })
                })
                .collect();
            if records.len() < 4 {
                eprintln!("[seqnet-runie]   {}: {} taxa, skipped", locus, records.len());
                return Ok(None);
            }
            let ta = Instant::now();
            let (_, aligned, _) = align_sequences_mafft_native(&records);
            let align_ms = ta.elapsed().as_secs_f64() * 1000.0;
            write_fasta(&aln_dir.join(format!("{locus}.fasta")), &aligned)?;
            let aln_len = aligned.first().map(|a| a.aligned_seq.len()).unwrap_or(0);

            let mt = run_native_modeltest(&aligned);
            let model = map_model(&mt.best_model_bic);
            let tt = Instant::now();
            let labels: Vec<String> = aligned.iter().map(|a| a.id.clone()).collect();
            let seqs: Vec<String> = aligned.iter().map(|a| a.aligned_seq.clone()).collect();
            let gt = infer_native_ml_gene_tree(&seqs, &labels, model);
            let tree_ms = tt.elapsed().as_secs_f64() * 1000.0;
            fs::write(tree_dir.join(format!("{locus}.nwk")), &gt.newick_tree).map_err(|e| e.to_string())?;
            eprintln!(
                "[seqnet-runie]   {:<9} {:>4} taxa x {:>5} bp | BIC {:<10} -> {:<8} | lnL {:.1}",
                locus, aligned.len(), aln_len, mt.best_model_bic, model.code(), gt.ln_l
            );
            let rep = LocusStageReport {
                locus: locus.clone(),
                taxa: aligned.len(),
                aligned_length: aln_len,
                best_model_bic: mt.best_model_bic.clone(),
                ml_model_used: model.code().to_string(),
                gene_tree_ln_l: gt.ln_l,
                align_ms,
                tree_ms,
            };
            let rows: HashMap<String, String> = aligned.into_iter().map(|a| (a.id, a.aligned_seq)).collect();
            Ok(Some((locus.clone(), rep, aln_len, rows, gt.newick_tree)))
        })
        .collect();
    let mut locus_reports = Vec::new();
    let mut gene_trees: Vec<String> = Vec::new();
    let mut aligned_by_locus: Vec<(String, usize, HashMap<String, String>)> = Vec::new();
    for item in per_locus_results {
        if let Some((locus, rep, aln_len, rows, nwk)) = item? {
            locus_reports.push(rep);
            gene_trees.push(nwk);
            aligned_by_locus.push((locus, aln_len, rows));
        }
    }
    stage_seconds.insert("2_3_loci".to_string(), t.elapsed().as_secs_f64());

    // Supermatrix (absent loci padded as gaps = missing data in the ML likelihood)
    // Build both unrecoded 4-state and RuNIE RY3 (protein-coding 3rd-position purine/pyrimidine) supermatrices
    // in parallel with exact capacity pre-allocation and shared per-locus gap padding.
    let t = Instant::now();
    let total_super_len: usize = aligned_by_locus.iter().map(|(_, len, _)| *len).sum();
    let gap_pads: Vec<String> = aligned_by_locus
        .iter()
        .map(|(_, len, _)| "-".repeat(*len))
        .collect();
    let coding_flags: Vec<bool> = aligned_by_locus
        .iter()
        .map(|(locus_name, _, _)| *is_coding.get(locus_name.as_str()).unwrap_or(&false))
        .collect();
    let (super_rows, super_rows_ry3): (Vec<String>, Vec<String>) = labels_all
        .par_iter()
        .map(|label| {
            let mut row = String::with_capacity(total_super_len);
            let mut row_ry3 = String::with_capacity(total_super_len);
            for ((_, _, rows), (gap, &coding)) in aligned_by_locus
                .iter()
                .zip(gap_pads.iter().zip(coding_flags.iter()))
            {
                match rows.get(label) {
                    Some(s) => {
                        row.push_str(s);
                        if coding {
                            row_ry3.push_str(&recode_ry3(s));
                        } else {
                            row_ry3.push_str(s);
                        }
                    }
                    None => {
                        row.push_str(gap);
                        row_ry3.push_str(gap);
                    }
                }
            }
            (row, row_ry3)
        })
        .unzip();
    let super_len = super_rows.first().map(|r| r.len()).unwrap_or(0);
    let super_aligned: Vec<AlignedSequence> = labels_all
        .iter()
        .zip(super_rows.iter())
        .map(|(l, s)| AlignedSequence {
            id: l.clone(),
            taxon: l.clone(),
            common_name: String::new(),
            family: tip_family.get(l).cloned().unwrap_or_default(),
            aligned_seq: s.clone(),
        })
        .collect();
    write_fasta(&aln_dir.join("supermatrix.fasta"), &super_aligned)?;
    let super_ry3_aligned: Vec<AlignedSequence> = labels_all
        .iter()
        .zip(super_rows_ry3.iter())
        .map(|(l, s)| AlignedSequence {
            id: l.clone(),
            taxon: l.clone(),
            common_name: String::new(),
            family: tip_family.get(l).cloned().unwrap_or_default(),
            aligned_seq: s.clone(),
        })
        .collect();
    write_fasta(&aln_dir.join("supermatrix_ry3.fasta"), &super_ry3_aligned)?;
    let super_vecs: Vec<Vec<u8>> = super_rows.iter().map(|s| s.as_bytes().to_vec()).collect();
    let super_ry3_vecs: Vec<Vec<u8>> = super_rows_ry3.iter().map(|s| s.as_bytes().to_vec()).collect();
    let (supermatrix_rcfv_4state, _, _) = compute_rcfv_4state_and_ry(&super_vecs);
    let (_, supermatrix_rcfv_ry3, _) = compute_rcfv_4state_and_ry(&super_ry3_vecs);
    eprintln!(
        "[seqnet-runie]   supermatrix {} taxa x {} bp | RCFV 4-state {:.4} vs RY3 {:.4} | ML trees (GTR+F+I+G4 fast NNI)...",
        labels_all.len(),
        super_len,
        supermatrix_rcfv_4state,
        supermatrix_rcfv_ry3
    );
    let st = infer_native_ml_gene_tree(&super_rows, &labels_all, PhyloRunModel::GtrInvGamma4Fast);
    fs::write(tree_dir.join("supermatrix.nwk"), &st.newick_tree).map_err(|e| e.to_string())?;
    stage_seconds.insert("3_supermatrix_ml".to_string(), t.elapsed().as_secs_f64());

    let t_ry3 = Instant::now();
    let sm_ry3 = infer_native_ml_gene_tree(&super_rows_ry3, &labels_all, PhyloRunModel::GtrInvGamma4Fast);
    fs::write(tree_dir.join("supermatrix_ry3.nwk"), &sm_ry3.newick_tree).map_err(|e| e.to_string())?;
    stage_seconds.insert("3_supermatrix_ry3_ml".to_string(), t_ry3.elapsed().as_secs_f64());

    // ---- Stage 4: quartet MSC ---------------------------------------------------------------
    eprintln!("[seqnet-runie] Stage 4/5: native quartet MSC species tree from {} gene trees", gene_trees.len());
    let t = Instant::now();
    let msc = if gene_trees.len() >= 2 {
        match run_native_quartet_coalescent(&bench.benchmark_id, &gene_trees) {
            Ok((res, _, _)) => {
                fs::write(tree_dir.join("msc_species_tree.nwk"), &res.species_tree_newick)
                    .map_err(|e| e.to_string())?;
                Some(res)
            }
            Err(e) => {
                eprintln!("[seqnet-runie]   quartet MSC failed: {e}");
                None
            }
        }
    } else {
        None
    };
    stage_seconds.insert("4_msc".to_string(), t.elapsed().as_secs_f64());

    // ---- Stage 5: validation against published clades --------------------------------------
    eprintln!("[seqnet-runie] Stage 5/5: validation against {} published clades", bench.scored_clades.len());
    let validation_supermatrix = validate_tree("supermatrix_ml", &st.newick_tree, &tip_family, &bench);
    let validation_supermatrix_ry3 = Some(validate_tree("supermatrix_ry3_ml", &sm_ry3.newick_tree, &tip_family, &bench));
    let validation_msc = msc
        .as_ref()
        .map(|m| validate_tree("quartet_msc", &m.species_tree_newick, &tip_family, &bench));

    let report = SeqnetRunieReport {
        benchmark_id: bench.benchmark_id.clone(),
        run_dir: spec.run_dir.display().to_string(),
        seqnet_run_id: seq.audit.run_id.clone(),
        seqnet_converged: seq.audit.converged,
        seqnet_epochs: seq.audit.epochs_executed,
        sequences_cached: seq.audit.cache_hits,
        sequences_fetched_live: seq.audit.live_delta_fetched,
        sequences_quarantined: seq.audit.quarantined_count,
        otus_assembled,
        otus: otus.len(),
        families_sampled,
        families_missing,
        matrix_occupancy: seq.audit.final_matrix_occupancy,
        loci: locus_reports,
        supermatrix_length: super_len,
        supermatrix_ln_l: st.ln_l,
        supermatrix_ry3_ln_l: sm_ry3.ln_l,
        supermatrix_rcfv_4state,
        supermatrix_rcfv_ry3,
        msc_normalized_quartet_score: msc.as_ref().map(|m| m.normalized_quartet_score).unwrap_or(0.0),
        validation_supermatrix,
        validation_supermatrix_ry3,
        validation_msc,
        stage_seconds,
    };
    fs::write(
        spec.run_dir.join("seqnet_runie_report.json"),
        serde_json::to_string_pretty(&report).unwrap_or_default(),
    )
    .map_err(|e| e.to_string())?;
    Ok(report)
}

/// Keeps at most `quota[family]` OTUs per listed family: most loci first, then most total bp,
/// then label (deterministic). Families without a quota keep every OTU.
fn apply_family_quotas(
    otus: Vec<AssembledSpeciesOtu>,
    quota: &BTreeMap<String, usize>,
) -> Vec<AssembledSpeciesOtu> {
    if quota.is_empty() {
        return otus;
    }
    let mut by_family: BTreeMap<String, Vec<AssembledSpeciesOtu>> = BTreeMap::new();
    for o in otus {
        by_family.entry(o.family.clone()).or_default().push(o);
    }
    let mut kept = Vec::new();
    for (family, mut group) in by_family {
        if let Some(&n) = quota.get(&family) {
            group.sort_by(|a, b| {
                let bp = |o: &AssembledSpeciesOtu| o.locus_slots.values().map(|s| s.sequence_raw.len()).sum::<usize>();
                b.locus_slots
                    .len()
                    .cmp(&a.locus_slots.len())
                    .then(bp(b).cmp(&bp(a)))
                    .then(a.terminal_label.cmp(&b.terminal_label))
            });
            group.truncate(n);
        }
        kept.extend(group);
    }
    kept
}

fn map_model(best_bic: &str) -> PhyloRunModel {
    let base = best_bic.split('+').next().unwrap_or("").trim().to_ascii_uppercase();
    match base.as_str() {
        "JC" | "F81" => PhyloRunModel::JcUniform,
        "K80" | "K2P" => PhyloRunModel::K80Gamma4,
        "HKY" => PhyloRunModel::HkyInvGamma4,
        "TN93" | "TRN" | "TN" => PhyloRunModel::Tn93InvGamma4,
        _ => PhyloRunModel::GtrInvGamma4Fast,
    }
}

fn write_fasta(path: &Path, rows: &[AlignedSequence]) -> Result<(), String> {
    let est_cap: usize = rows
        .iter()
        .map(|r| r.id.len() + r.aligned_seq.len() + (r.aligned_seq.len() / 80) + 4)
        .sum();
    let mut out = String::with_capacity(est_cap);
    for r in rows {
        out.push('>');
        out.push_str(&r.id);
        out.push('\n');
        for chunk in r.aligned_seq.as_bytes().chunks(80) {
            out.push_str(&String::from_utf8_lossy(chunk));
            out.push('\n');
        }
    }
    fs::write(path, out).map_err(|e| format!("write {}: {}", path.display(), e))
}

// ---------------------------------------------------------------------------
// Newick splits & clade validation
// ---------------------------------------------------------------------------

/// Parsed Newick: tip labels and, for every internal node, its descendant tip set + support label.
#[derive(Debug, Default)]
pub struct NewickSplits {
    pub tips: Vec<String>,
    pub clades: Vec<(BTreeSet<String>, Option<f64>)>,
}

pub fn parse_newick_splits(newick: &str) -> Result<NewickSplits, String> {
    let s: Vec<char> = newick.trim().chars().collect();
    let mut pos = 0usize;
    let mut out = NewickSplits::default();
    parse_node(&s, &mut pos, &mut out)?;
    Ok(out)
}

fn read_label(s: &[char], pos: &mut usize) -> String {
    let mut label = String::new();
    if *pos < s.len() && s[*pos] == '\'' {
        *pos += 1;
        while *pos < s.len() && s[*pos] != '\'' {
            label.push(s[*pos]);
            *pos += 1;
        }
        *pos += 1;
        return label;
    }
    while *pos < s.len() && !matches!(s[*pos], ':' | ',' | ')' | '(' | ';' | '[') {
        label.push(s[*pos]);
        *pos += 1;
    }
    label.trim().to_string()
}

fn skip_branch_length_and_comments(s: &[char], pos: &mut usize) {
    loop {
        if *pos < s.len() && s[*pos] == '[' {
            while *pos < s.len() && s[*pos] != ']' {
                *pos += 1;
            }
            *pos += 1;
        } else if *pos < s.len() && s[*pos] == ':' {
            *pos += 1;
            while *pos < s.len() && !matches!(s[*pos], ',' | ')' | ';' | '[') {
                *pos += 1;
            }
        } else {
            break;
        }
    }
}

fn parse_node(s: &[char], pos: &mut usize, out: &mut NewickSplits) -> Result<BTreeSet<String>, String> {
    if *pos < s.len() && s[*pos] == '(' {
        *pos += 1;
        let mut set = BTreeSet::new();
        loop {
            let child = parse_node(s, pos, out)?;
            set.extend(child);
            match s.get(*pos) {
                Some(',') => *pos += 1,
                Some(')') => {
                    *pos += 1;
                    break;
                }
                other => return Err(format!("unexpected {:?} at {}", other, *pos)),
            }
        }
        let label = read_label(s, pos);
        let support = label.parse::<f64>().ok();
        skip_branch_length_and_comments(s, pos);
        out.clades.push((set.clone(), support));
        Ok(set)
    } else {
        let label = read_label(s, pos);
        skip_branch_length_and_comments(s, pos);
        if label.is_empty() {
            return Err(format!("empty tip label at {}", *pos));
        }
        out.tips.push(label.clone());
        Ok(BTreeSet::from([label]))
    }
}

pub fn validate_tree(
    tree_name: &str,
    newick: &str,
    tip_family: &HashMap<String, String>,
    bench: &CladeBenchmark,
) -> TreeValidation {
    let splits = match parse_newick_splits(newick) {
        Ok(s) => s,
        Err(e) => {
            return TreeValidation {
                tree: format!("{tree_name} (unparseable: {e})"),
                tips: 0,
                scored_testable: 0,
                scored_recovered: 0,
                recovery_fraction: 0.0,
                clades: Vec::new(),
            }
        }
    };
    let all_set: BTreeSet<String> = splits.tips.iter().cloned().collect();
    let all_tips: Vec<String> = all_set.into_iter().collect();
    let n_tips = all_tips.len();
    let words = (n_tips + 63) / 64;
    let tip_to_idx: HashMap<&str, usize> = all_tips
        .iter()
        .enumerate()
        .map(|(idx, label)| (label.as_str(), idx))
        .collect();

    // Encode each internal tree split once into a compact `Vec<u64>` bitset so clade recovery
    // and Jaccard evaluation run via O(ceil(N/64)) bitwise popcount with zero `BTreeSet` cloning.
    let encoded_splits: Vec<(Vec<u64>, usize, Option<f64>)> = splits
        .clades
        .iter()
        .map(|(set, sup)| {
            let mut bits = vec![0u64; words];
            let mut card = 0usize;
            for label in set {
                if let Some(&idx) = tip_to_idx.get(label.as_str()) {
                    let w = idx >> 6;
                    let mask = 1u64 << (idx & 63);
                    if (bits[w] & mask) == 0 {
                        bits[w] |= mask;
                        card += 1;
                    }
                }
            }
            (bits, card, *sup)
        })
        .collect();

    let mut clades = Vec::with_capacity(bench.scored_clades.len() + bench.report_only_clades.len());
    let defs = bench
        .scored_clades
        .iter()
        .map(|c| (c, true))
        .chain(bench.report_only_clades.iter().map(|c| (c, false)));
    for (def, scored) in defs {
        let fams: BTreeSet<&str> = def.families.iter().map(|f| f.as_str()).collect();
        let mut inside_bits = vec![0u64; words];
        let mut inside_card = 0usize;
        for (idx, tip) in all_tips.iter().enumerate() {
            if tip_family
                .get(tip)
                .map(|f| fams.contains(f.as_str()))
                .unwrap_or(false)
            {
                inside_bits[idx >> 6] |= 1u64 << (idx & 63);
                inside_card += 1;
            }
        }
        let outside = n_tips - inside_card;
        let testable = inside_card >= 2 && outside >= 2;
        let mut recovered = false;
        let mut support = None;
        let mut best_j = 0.0f64;
        let mut best_match: Option<(usize, bool)> = None;
        if testable {
            for (s_idx, (s_bits, s_card, sup)) in encoded_splits.iter().enumerate() {
                let mut inter_s = 0usize;
                for w in 0..words {
                    inter_s += (s_bits[w] & inside_bits[w]).count_ones() as usize;
                }
                if (*s_card == inside_card && inter_s == inside_card)
                    || (*s_card == outside && inter_s == 0)
                {
                    recovered = true;
                    support = *sup;
                    break;
                }
                let uni_s = s_card + inside_card - inter_s;
                if uni_s > 0 {
                    let j_s = inter_s as f64 / uni_s as f64;
                    if j_s > best_j {
                        best_j = j_s;
                        best_match = Some((s_idx, false));
                    }
                }
                let inter_c = inside_card - inter_s;
                let comp_card = n_tips - s_card;
                let uni_c = comp_card + inside_card - inter_c;
                if uni_c > 0 {
                    let j_c = inter_c as f64 / uni_c as f64;
                    if j_c > best_j {
                        best_j = j_c;
                        best_match = Some((s_idx, true));
                    }
                }
            }
        }
        let (intruders, missing) = if recovered || !testable {
            (Vec::new(), Vec::new())
        } else {
            let mut intr = Vec::new();
            let mut miss = Vec::new();
            for (idx, tip) in all_tips.iter().enumerate() {
                let w = idx >> 6;
                let mask = 1u64 << (idx & 63);
                let in_inside = (inside_bits[w] & mask) != 0;
                let in_best = match best_match {
                    Some((s_idx, is_comp)) => {
                        let in_s = (encoded_splits[s_idx].0[w] & mask) != 0;
                        if is_comp { !in_s } else { in_s }
                    }
                    None => false,
                };
                if in_best && !in_inside {
                    intr.push(tip.clone());
                } else if in_inside && !in_best {
                    miss.push(tip.clone());
                }
            }
            (intr, miss)
        };
        clades.push(CladeValidation {
            id: def.id.clone(),
            name: def.name.clone(),
            scored,
            testable,
            tips_inside: inside_card,
            tips_outside: outside,
            recovered,
            support,
            best_jaccard: if recovered { 1.0 } else { best_j },
            intruders,
            missing,
            note: def.why_not_scored.clone(),
        });
    }
    let scored_testable = clades.iter().filter(|c| c.scored && c.testable).count();
    let scored_recovered = clades.iter().filter(|c| c.scored && c.testable && c.recovered).count();
    TreeValidation {
        tree: tree_name.to_string(),
        tips: n_tips,
        scored_testable,
        scored_recovered,
        recovery_fraction: if scored_testable > 0 {
            scored_recovered as f64 / scored_testable as f64
        } else {
            0.0
        },
        clades,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bench() -> CladeBenchmark {
        CladeBenchmark {
            benchmark_id: "t".into(),
            title: "t".into(),
            sources: vec![],
            loci: vec![],
            sampling_families: BTreeMap::new(),
            scored_clades: vec![
                ReferenceClade { id: "ab".into(), name: "AB".into(), families: vec!["A".into(), "B".into()], why_not_scored: None },
                ReferenceClade { id: "ac".into(), name: "AC".into(), families: vec!["A".into(), "C".into()], why_not_scored: None },
            ],
            report_only_clades: vec![],
            taxon_group: default_taxon_group(),
            mitogenome_loci: false,
            mitogenome_retmax_per_family: None,
            species_per_family: BTreeMap::new(),
        }
    }

    #[test]
    fn splits_are_rooting_independent() {
        let fam: HashMap<String, String> = [("a1", "A"), ("a2", "A"), ("b1", "B"), ("c1", "C"), ("c2", "C"), ("d1", "D")]
            .iter()
            .map(|(t, f)| (t.to_string(), f.to_string()))
            .collect();
        // ((a1,a2),b1) clade is AB; rerooting inside AB must still recover it via the complement split
        for nwk in [
            "(((a1:0.1,a2:0.1)90:0.2,b1:0.3)85:0.1,(c1,c2),d1);",
            "(a1,(a2,(b1,((c1,c2),d1)77)));",
        ] {
            let v = validate_tree("t", nwk, &fam, &bench());
            let ab = v.clades.iter().find(|c| c.id == "ab").unwrap();
            assert!(ab.testable && ab.recovered, "AB should be recovered in {nwk}");
            let ac = v.clades.iter().find(|c| c.id == "ac").unwrap();
            assert!(ac.testable && !ac.recovered, "AC should not be recovered in {nwk}");
            assert_eq!(v.scored_testable, 2);
            assert_eq!(v.scored_recovered, 1);
        }
    }

    #[test]
    fn model_mapping() {
        assert_eq!(map_model("GTR+I+G").code(), PhyloRunModel::GtrInvGamma4Fast.code());
        assert_eq!(map_model("HKY+G").code(), PhyloRunModel::HkyInvGamma4.code());
        assert_eq!(map_model("JC").code(), PhyloRunModel::JcUniform.code());
    }

    #[test]
    fn bitset_validate_tree_handles_multiword_clades_and_exact_jaccard_intruders() {
        // 72-tip tree (> 64 tips -> exercises multi-word u64 bitsets):
        // Clade AB has 36 tips (A: t00..t19, B: t20..t35) cleanly grouped except one intruder c00
        // inside the AB subtree and one missing b00 placed in the C/D subtree.
        let mut fam = HashMap::new();
        let mut left_tips = Vec::new();
        let mut right_tips = Vec::new();
        for i in 0..20 {
            let id = format!("a{i:02}");
            fam.insert(id.clone(), "A".to_string());
            left_tips.push(id);
        }
        for i in 0..16 {
            let id = format!("b{i:02}");
            fam.insert(id.clone(), "B".to_string());
            if i == 0 {
                right_tips.push(id); // missing from AB split
            } else {
                left_tips.push(id);
            }
        }
        for i in 0..20 {
            let id = format!("c{i:02}");
            fam.insert(id.clone(), "C".to_string());
            if i == 0 {
                left_tips.push(id); // intruder into AB split
            } else {
                right_tips.push(id);
            }
        }
        for i in 0..16 {
            let id = format!("d{i:02}");
            fam.insert(id.clone(), "D".to_string());
            right_tips.push(id);
        }
        let nwk = format!("(({})92:0.1,({})88:0.1);", left_tips.join(","), right_tips.join(","));
        let v = validate_tree("multiword", &nwk, &fam, &bench());
        assert_eq!(v.tips, 72);
        let ab = v.clades.iter().find(|c| c.id == "ab").unwrap();
        assert!(ab.testable && !ab.recovered);
        assert_eq!(ab.tips_inside, 36);
        assert_eq!(ab.tips_outside, 36);
        // Intersection = 35 (all 20 A + 15 B), Union = 37 (36 AB + 1 intruder c00)
        assert!((ab.best_jaccard - 35.0 / 37.0).abs() < 1e-12);
        assert_eq!(ab.intruders, vec!["c00".to_string()]);
        assert_eq!(ab.missing, vec!["b00".to_string()]);
    }
}
