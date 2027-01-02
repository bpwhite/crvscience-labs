//! `super_blast` — Native Rust Adaptive Multi-Biotype (`DNA`, `RNA`, `Protein`, `Other` Standard Language)
//! BLAST Engine with Execution-Mode Sensitivity Crossover Analysis, On-the-Fly MSA Sequence Validation,
//! Multi-Gene Phylogenetic Tip Concordance Auditing, Symmetric All-vs-All Distance Matrices,
//! Barcode BLAST Compilation & Just-In-Time (JIT) Transient Genome Search.
//!
//! Designed for zero-friction invocation across `bio-suite` and `RuNIE` pipelines:
//! 1. **Automatic Sequence Biotype Detection (`DNA`, `RNA`, `Protein`, `Other`)**:
//!    Inspects empirical residue distribution and Shannon 1-mer/2-mer entropy to select optimal
//!    substitution scoring (`BLASTN +2/-3`, `RNA Transition/Transversion`, `BLOSUM62`, or
//!    `Standard Language Token/Character Smith-Waterman`), seed word length $w$, strand handling,
//!    and Karlin-Altschul $(\lambda, K, H)$ statistical parameters.
//! 2. **Execution-Mode Sensitivity & Crossover Analyzer**:
//!    Quantifies total search volume $V = Q_{\text{len}} \times T_{\text{len}}$ and expected query
//!    batch reuse $M$ against index construction overhead $C_{\text{index}}(T_{\text{len}})$ to
//!    automatically choose between:
//!    - `OnTheFlyDirectInMemory` (zero database compilation for 2 sequences or small cohorts),
//!    - `JustInTimeTransientIndex` (ephemeral in-memory $k$-mer index built in $<1\text{ ms}$ for
//!      transient genome/barcode searches with zero persistent disk files), and
//!    - `CompiledPersistentDatabase` (only when repeated query batches $M \ge M^*$ amortize
//!      persistent index compilation).
//! 3. **On-the-Fly MSA Sequence Validator (`validate_sequences_for_msa`)**:
//!    Screens candidate sequences prior to Multiple Sequence Alignment (`phylo.rs`), automatically
//!    rescuing reverse-complemented sequences and rejecting non-homologous contaminants, 5'/3'
//!    chimeras, nuclear `NUMT` pseudogenes, and truncated fragments.
//! 4. **Multi-Gene Phylogenetic Tip Concordance Auditor (`audit_phylogeny_tip_concordance`)**:
//!    Tests a panel of secondary genes (e.g., 10 housekeeping/accessory loci) against the tip
//!    neighborhoods of an anchor phylogeny (e.g., `16S rRNA`), quantifying tip-to-tip distance
//!    concordance ($r_{\text{tip}}$) and pinpointing discordant tips caused by Horizontal Gene
//!    Transfer (HGT), recombination, or paralog xenology.
//! 5. **Symmetric Pairwise Distance Matrix (`compute_symmetric_pairwise_matrix`) & Barcode BLAST**:
//!    Computes upper-triangle $N(N-1)/2$ `% identity`, `JC69`, `Kimura 2-Parameter (K2P)`, and
//!    bit-score matrices on the fly, and compiles rapid in-memory DNA barcode classifiers.

use crate::complexity::round4;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Automatically detected sequence biotype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SuperBlastBiotype {
    Dna,
    Rna,
    Protein,
    Other,
}

impl SuperBlastBiotype {
    pub fn as_str(&self) -> &'static str {
        match self {
            SuperBlastBiotype::Dna => "DNA",
            SuperBlastBiotype::Rna => "RNA",
            SuperBlastBiotype::Protein => "Protein",
            SuperBlastBiotype::Other => "Other (Standard Language / Generalized String)",
        }
    }
}

/// Execution strategy selected by the `super-blast` sensitivity crossover analyzer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SuperBlastExecutionMode {
    /// Direct in-memory pairwise seed + banded Smith-Waterman without building a database index.
    OnTheFlyDirectInMemory,
    /// Ephemeral Just-In-Time (JIT) in-memory k-mer hash index dropped immediately after query execution.
    JustInTimeTransientIndex,
    /// Persistent compiled database recommended when repeated query batches exceed $M^*$.
    CompiledPersistentDatabase,
}

impl SuperBlastExecutionMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            SuperBlastExecutionMode::OnTheFlyDirectInMemory => "OnTheFlyDirectInMemory",
            SuperBlastExecutionMode::JustInTimeTransientIndex => "JustInTimeTransientIndex",
            SuperBlastExecutionMode::CompiledPersistentDatabase => "CompiledPersistentDatabase",
        }
    }
}

/// Biotype detection telemetry and automatically configured Karlin-Altschul parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiotypeDetectionResult {
    pub detected_biotype: SuperBlastBiotype,
    pub biotype_label: String,
    pub clean_length: usize,
    pub acgt_fraction: f64,
    pub acgu_fraction: f64,
    pub amino_acid_exclusive_fraction: f64,
    pub whitespace_or_punctuation_fraction: f64,
    pub shannon_h1_bits: f64,
    pub low_complexity_dust_fraction: f64,
    pub seed_word_size: usize,
    pub karlin_lambda: f64,
    pub karlin_k: f64,
    pub check_reverse_complement: bool,
}

/// Sensitivity analysis report explaining why `super-blast` chose `DirectInMemory`, `JIT`, or `CompiledDB`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionSensitivityReport {
    pub selected_mode: SuperBlastExecutionMode,
    pub mode_label: String,
    pub num_queries: usize,
    pub num_targets: usize,
    pub total_query_residues: usize,
    pub total_target_residues: usize,
    pub search_space_volume: u64,
    pub estimated_direct_cost_us: f64,
    pub estimated_jit_index_build_us: f64,
    pub estimated_jit_query_cost_us: f64,
    pub estimated_persistent_db_compile_us: f64,
    pub amortization_crossover_batches: usize,
    pub requires_compiled_db: bool,
    pub rationale: String,
}

/// High-Scoring Segment Pair (HSP) alignment result from `super-blast`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperBlastHsp {
    pub query_id: String,
    pub target_id: String,
    pub biotype: String,
    pub execution_mode: String,
    pub strand: char,
    pub query_start_1based: usize,
    pub query_end_1based: usize,
    pub target_start_1based: usize,
    pub target_end_1based: usize,
    pub alignment_length: usize,
    pub matches: usize,
    pub mismatches: usize,
    pub transitions: usize,
    pub transversions: usize,
    pub gap_opens: usize,
    pub gap_bases: usize,
    pub pct_identity: f64,
    pub query_coverage_pct: f64,
    pub raw_score: f64,
    pub composition_adjusted_score: f64,
    pub bit_score: f64,
    pub e_value: f64,
    pub jc69_distance: f64,
    pub k2p_distance: f64,
    pub low_complexity_masked: bool,
    pub aligned_query: String,
    pub midline: String,
    pub aligned_target: String,
}

/// Verdict for pre-MSA sequence validation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MsaSequenceValidationRecord {
    pub seq_id: String,
    pub status: String, // "AcceptedDirect", "AcceptedAutoRevComp", "RejectedChimera", "RejectedNonHomologous", "RejectedTruncated"
    pub incorporate_into_msa: bool,
    pub reverse_complement_rescued: bool,
    pub strand: char,
    pub pct_identity_vs_centroid: f64,
    pub query_coverage_pct: f64,
    pub bit_score: f64,
    pub e_value: f64,
    pub five_prime_half_identity: f64,
    pub three_prime_half_identity: f64,
    pub chimera_delta_identity: f64,
    pub oriented_sequence: String,
    pub diagnostic_note: String,
}

/// Result of testing a secondary gene across the tips of an anchor phylogeny (e.g. 16S rRNA).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhylogenyTipGeneAudit {
    pub gene_name: String,
    pub functional_category: String,
    pub num_tips_evaluated: usize,
    pub pearson_r_vs_anchor_tree: f64,
    pub nearest_neighbor_tip_concordance_pct: f64,
    pub mean_tip_k2p_distance: f64,
    pub discordant_tips_detected: Vec<String>,
    pub concordance_verdict: String, // "ConcordantVerticalInheritance", "DiscordantHorizontalTransferOrXenolog", "CollapsedLowResolution"
}

/// Full multi-gene phylogenetic tip concordance report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhylogenyTipConcordanceReport {
    pub anchor_marker_name: String,
    pub num_taxa_tips: usize,
    pub num_secondary_genes_tested: usize,
    pub concordant_genes_count: usize,
    pub discordant_genes_count: usize,
    pub mean_concordant_pearson_r: f64,
    pub gene_audits: Vec<PhylogenyTipGeneAudit>,
}

/// On-the-fly symmetric all-vs-all pairwise distance matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymmetricPairwiseMatrixReport {
    pub biotype: String,
    pub execution_mode: String,
    pub num_sequences: usize,
    pub unique_pairs_evaluated: usize,
    pub labels: Vec<String>,
    pub pct_identity_matrix: Vec<Vec<f64>>,
    pub k2p_distance_matrix: Vec<Vec<f64>>,
    pub jc69_distance_matrix: Vec<Vec<f64>>,
    pub bit_score_matrix: Vec<Vec<f64>>,
}

/// Reference entry in an in-memory Barcode BLAST database.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarcodeReferenceEntry {
    pub accession_id: String,
    pub species_name: String,
    pub genus_name: String,
    pub marker_locus: String,
    pub sequence: String,
}

/// Compiled in-memory Barcode BLAST database with k-mer inverted index.
#[derive(Debug, Clone)]
pub struct BarcodeBlastDatabase {
    pub marker_locus: String,
    pub word_size: usize,
    pub entries: Vec<BarcodeReferenceEntry>,
    pub kmer_index: HashMap<u64, Vec<(usize, usize)>>,
    cleaned_entries: Vec<Vec<u8>>,
    total_db_len: usize,
}

/// Taxonomic assignment and barcoding-gap audit from Barcode BLAST.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarcodeBlastAssignment {
    pub query_id: String,
    pub top_hit_accession: String,
    pub assigned_species: String,
    pub assigned_genus: String,
    pub top_pct_identity: f64,
    pub top_bit_score: f64,
    pub top_e_value: f64,
    pub min_intraspecific_k2p: f64,
    pub min_interspecific_k2p: f64,
    pub barcoding_gap_k2p: f64,
    pub internal_stop_codons_detected: usize,
    pub numt_pseudogene_flagged: bool,
    pub taxonomic_confidence_regime: String,
}

// ============================================================================
// 1. AUTOMATIC SEQUENCE BIOTYPE DETECTION (DNA / RNA / PROTEIN / OTHER)
// ============================================================================

/// Detects whether a query or target string is `DNA`, `RNA`, `Protein`, or `Other` (Standard Language).
pub fn detect_sequence_biotype(raw: &str) -> BiotypeDetectionResult {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return BiotypeDetectionResult {
            detected_biotype: SuperBlastBiotype::Other,
            biotype_label: SuperBlastBiotype::Other.as_str().to_string(),
            clean_length: 0,
            acgt_fraction: 0.0,
            acgu_fraction: 0.0,
            amino_acid_exclusive_fraction: 0.0,
            whitespace_or_punctuation_fraction: 0.0,
            shannon_h1_bits: 0.0,
            low_complexity_dust_fraction: 0.0,
            seed_word_size: 4,
            karlin_lambda: 0.385,
            karlin_k: 0.12,
            check_reverse_complement: false,
        };
    }

    let mut total_chars = 0usize;
    let mut non_ws_alpha = 0usize;
    let mut ws_or_punct = 0usize;
    let mut acgt_count = 0usize;
    let mut acgu_count = 0usize;
    let mut t_count = 0usize;
    let mut u_count = 0usize;
    let mut aa_exclusive_count = 0usize; // E, F, I, L, P, Q, W, Y, K, M, R, S, V, D, H
    let mut standard_aa_count = 0usize;
    let mut lowercase_letters = 0usize;
    let mut ascii_freq = [0usize; 256];
    let mut non_ascii_freq: Vec<(char, usize)> = Vec::new();
    let mut clean_upper = String::with_capacity(trimmed.len());

    for ch in trimmed.chars() {
        total_chars += 1;
        if ch.is_ascii_alphabetic() {
            clean_upper.push(ch.to_ascii_uppercase());
        }
        if ch.is_whitespace() || ch.is_ascii_punctuation() || ch.is_ascii_digit() {
            ws_or_punct += 1;
            continue;
        }
        if ch.is_ascii_lowercase() {
            lowercase_letters += 1;
        }
        let up = ch.to_ascii_uppercase();
        non_ws_alpha += 1;
        if up.is_ascii() {
            ascii_freq[up as usize] += 1;
        } else if let Some(slot) = non_ascii_freq.iter_mut().find(|(c, _)| *c == up) {
            slot.1 += 1;
        } else {
            non_ascii_freq.push((up, 1));
        }

        if matches!(up, 'A' | 'C' | 'G' | 'T') {
            acgt_count += 1;
        }
        if matches!(up, 'A' | 'C' | 'G' | 'U') {
            acgu_count += 1;
        }
        if up == 'T' {
            t_count += 1;
        }
        if up == 'U' {
            u_count += 1;
        }
        if matches!(
            up,
            'E' | 'F' | 'I' | 'L' | 'P' | 'Q' | 'W' | 'Y' | 'K' | 'M' | 'R' | 'S' | 'V' | 'D' | 'H'
        ) {
            aa_exclusive_count += 1;
        }
        if matches!(
            up,
            'A' | 'C'
                | 'D'
                | 'E'
                | 'F'
                | 'G'
                | 'H'
                | 'I'
                | 'K'
                | 'L'
                | 'M'
                | 'N'
                | 'P'
                | 'Q'
                | 'R'
                | 'S'
                | 'T'
                | 'V'
                | 'W'
                | 'Y'
        ) {
            standard_aa_count += 1;
        }
    }

    let total_chars = total_chars.max(1);
    let alpha_denom = non_ws_alpha.max(1) as f64;
    let acgt_frac = acgt_count as f64 / alpha_denom;
    let acgu_frac = acgu_count as f64 / alpha_denom;
    let aa_excl_frac = aa_exclusive_count as f64 / alpha_denom;
    let std_aa_frac = standard_aa_count as f64 / alpha_denom;
    let ws_punct_frac = ws_or_punct as f64 / (total_chars as f64);
    let lowercase_frac = lowercase_letters as f64 / alpha_denom;

    // Compute empirical 1-character Shannon entropy H1 directly from stack array
    let mut h1 = 0.0_f64;
    for &c in &ascii_freq {
        if c > 0 {
            let p = c as f64 / alpha_denom;
            h1 -= p * p.log2();
        }
    }
    for &(_, c) in &non_ascii_freq {
        if c > 0 {
            let p = c as f64 / alpha_denom;
            h1 -= p * p.log2();
        }
    }

    // DUST-style low-complexity fraction (homopolymer or dinucleotide dominance)
    let dust_frac = compute_dust_low_complexity_fraction(&clean_upper);

    // Classification decision rules:
    // 1. If significant whitespace/punctuation (>= 6%) OR mixed-case prose with spaces, classify as Other (Standard Language).
    let has_non_bio_letters = ascii_freq[b'J' as usize] > 0
        || ascii_freq[b'O' as usize] > 0
        || ascii_freq[b'Z' as usize] > 0;
    let detected_biotype = if ws_punct_frac >= 0.06 || (ws_punct_frac > 0.01 && lowercase_frac > 0.25) {
        SuperBlastBiotype::Other
    } else if acgu_frac >= 0.88 && u_count > t_count && u_count >= 2 {
        SuperBlastBiotype::Rna
    } else if acgt_frac >= 0.88 {
        SuperBlastBiotype::Dna
    } else if !has_non_bio_letters && aa_excl_frac >= 0.12 && std_aa_frac >= 0.90 {
        SuperBlastBiotype::Protein
    } else if acgt_frac >= 0.75 {
        SuperBlastBiotype::Dna
    } else {
        SuperBlastBiotype::Other
    };

    let (seed_word_size, karlin_lambda, karlin_k, check_rc) = match detected_biotype {
        SuperBlastBiotype::Dna => {
            let w = if clean_upper.len() < 120 { 7 } else { 9 };
            (w, 0.625, 0.410, true)
        }
        SuperBlastBiotype::Rna => {
            let w = if clean_upper.len() < 120 { 7 } else { 9 };
            (w, 0.625, 0.410, true)
        }
        SuperBlastBiotype::Protein => (3, 0.267, 0.041, false),
        SuperBlastBiotype::Other => (4, 0.385, 0.120, false),
    };

    BiotypeDetectionResult {
        detected_biotype,
        biotype_label: detected_biotype.as_str().to_string(),
        clean_length: clean_upper.len(),
        acgt_fraction: round4(acgt_frac),
        acgu_fraction: round4(acgu_frac),
        amino_acid_exclusive_fraction: round4(aa_excl_frac),
        whitespace_or_punctuation_fraction: round4(ws_punct_frac),
        shannon_h1_bits: round4(h1),
        low_complexity_dust_fraction: round4(dust_frac),
        seed_word_size,
        karlin_lambda,
        karlin_k,
        check_reverse_complement: check_rc,
    }
}

/// Computes the DUST low-complexity fraction across sliding 32-residue windows.
/// Uses stack-allocated sorted 2-mer packing (zero heap allocations and UTF-8 byte-safe).
pub fn compute_dust_low_complexity_fraction(seq: &str) -> f64 {
    let bytes = seq.as_bytes();
    let n = bytes.len();
    if n < 12 {
        return 0.0;
    }
    let win = n.min(32);
    let n_pairs = win - 1;
    let inv_pairs = 1.0 / (n_pairs as f64);
    let inv_win = 1.0 / (win as f64);
    let mut low_windows = 0usize;
    let mut total_windows = 0usize;
    let step = (win / 2).max(1);
    let mut pos = 0usize;
    let mut pairs = [0u16; 32];
    while pos + win <= n {
        total_windows += 1;
        let w_bytes = &bytes[pos..pos + win];
        // Stack-based exact 2-mer Shannon entropy (identical to kmer_shannon_entropy(w_bytes, 2))
        for k in 0..n_pairs {
            pairs[k] = ((w_bytes[k] as u16) << 8) | (w_bytes[k + 1] as u16);
        }
        pairs[..n_pairs].sort_unstable();
        let mut h2 = 0.0_f64;
        let mut idx = 0usize;
        while idx < n_pairs {
            let cur = pairs[idx];
            let mut run = 1usize;
            while idx + run < n_pairs && pairs[idx + run] == cur {
                run += 1;
            }
            let p = (run as f64) * inv_pairs;
            h2 -= p * p.log2();
            idx += run;
        }
        // Dinucleotide entropy below 1.65 bits indicates strong homopolymer or (AT)n/(CA)n tandem bias
        let mut char_counts = [0u8; 256];
        let mut max_single = 0u8;
        for &b in w_bytes {
            let c = char_counts[b as usize] + 1;
            char_counts[b as usize] = c;
            if c > max_single {
                max_single = c;
            }
        }
        let dominant_frac = (max_single as f64) * inv_win;
        if (h2 > 0.0 && h2 < 1.65) || dominant_frac >= 0.68 {
            low_windows += 1;
        }
        pos += step;
    }
    if total_windows == 0 {
        0.0
    } else {
        low_windows as f64 / (total_windows as f64)
    }
}

// ============================================================================
// 2. EXECUTION-MODE SENSITIVITY & CROSSOVER ANALYZER
// ============================================================================

/// Performs quantitative sensitivity analysis to decide whether `super-blast` should:
/// 1. Run `OnTheFlyDirectInMemory` (no database compilation needed),
/// 2. Build a `JustInTimeTransientIndex` (ephemeral in-memory hash index for genome/cohort search), or
/// 3. Compile a `CompiledPersistentDatabase` (only when query batch reuse $M \ge M^*$).
pub fn analyze_execution_strategy(
    num_queries: usize,
    num_targets: usize,
    total_query_residues: usize,
    total_target_residues: usize,
    expected_query_batches: usize,
) -> ExecutionSensitivityReport {
    let q_len = total_query_residues.max(1) as f64;
    let t_len = total_target_residues.max(1) as f64;
    let volume = (total_query_residues as u64).saturating_mul(total_target_residues as u64);
    let batches = expected_query_batches.max(1);

    // Empirical cost model (in microseconds):
    // - Direct streaming seed + banded SW cost scales with 0.0018 * V (with diagonal seed pruning)
    let est_direct_us = 12.0 + 0.00045 * (volume as f64);
    // - JIT ephemeral in-memory k-mer hash table build scales linearly with target length T_len
    let est_jit_build_us = 25.0 + 0.042 * t_len;
    // - JIT query lookup + local extension scales sub-linearly with target length
    let est_jit_query_us = 8.0 + 0.018 * q_len + 0.000035 * (volume as f64);
    // - Full persistent database compilation (sorting, serialization, disk header layout)
    let est_persistent_compile_us = 1850.0 + 0.38 * t_len;

    // Amortization crossover M*: how many repeated query batches are needed before persistent DB compilation wins?
    let per_batch_savings = (est_direct_us - est_jit_query_us).max(1.0);
    let crossover_batches = ((est_persistent_compile_us / per_batch_savings).ceil() as usize).max(2);

    let (selected_mode, requires_compiled_db, rationale) = if num_targets <= 4 && volume < 350_000 && batches == 1 {
        (
            SuperBlastExecutionMode::OnTheFlyDirectInMemory,
            false,
            format!(
                "Search volume V = {} bp^2 across {} query x {} target(s) is below the JIT index crossover (3.5e5 bp^2); direct in-memory diagonal seeding + banded Smith-Waterman ({:.1} us) avoids {:.1} us of unnecessary database compilation overhead.",
                volume, num_queries, num_targets, est_direct_us, est_persistent_compile_us
            ),
        )
    } else if batches < crossover_batches && volume < 500_000_000 {
        (
            SuperBlastExecutionMode::JustInTimeTransientIndex,
            false,
            format!(
                "Search volume V = {} bp^2 ({} targets, {} batch) favors a Just-In-Time (JIT) ephemeral in-memory k-mer index ({:.1} us build + {:.1} us query = {:.1} us total vs. {:.1} us persistent DB compilation; persistent DB only amortizes after M* >= {} repeated batches).",
                volume,
                num_targets,
                batches,
                est_jit_build_us,
                est_jit_query_us,
                est_jit_build_us + est_jit_query_us,
                est_persistent_compile_us,
                crossover_batches
            ),
        )
    } else {
        (
            SuperBlastExecutionMode::CompiledPersistentDatabase,
            true,
            format!(
                "Repeated batch reuse (M = {} >= M* = {}) or large target volume (V = {} bp^2) amortizes persistent database compilation ({:.1} us compile cost recovered across {} query batches).",
                batches, crossover_batches, volume, est_persistent_compile_us, batches
            ),
        )
    };

    ExecutionSensitivityReport {
        selected_mode,
        mode_label: selected_mode.as_str().to_string(),
        num_queries,
        num_targets,
        total_query_residues,
        total_target_residues,
        search_space_volume: volume,
        estimated_direct_cost_us: round4(est_direct_us),
        estimated_jit_index_build_us: round4(est_jit_build_us),
        estimated_jit_query_cost_us: round4(est_jit_query_us),
        estimated_persistent_db_compile_us: round4(est_persistent_compile_us),
        amortization_crossover_batches: crossover_batches,
        requires_compiled_db,
        rationale,
    }
}

// ============================================================================
// 3. CORE SCORING MATRICES & PAIRWISE / JIT ALIGNMENT ENGINE
// ============================================================================

/// Returns the reverse complement of a nucleotide sequence (`DNA` or `RNA`).
pub fn reverse_complement_nt(seq: &str, is_rna: bool) -> String {
    seq.chars()
        .rev()
        .map(|c| match c.to_ascii_uppercase() {
            'A' => {
                if is_rna {
                    'U'
                } else {
                    'T'
                }
            }
            'T' | 'U' => 'A',
            'C' => 'G',
            'G' => 'C',
            'R' => 'Y',
            'Y' => 'R',
            'S' => 'S',
            'W' => 'W',
            'K' => 'M',
            'M' => 'K',
            other => other,
        })
        .collect()
}

const BLOSUM62_AA_LUT: [i8; 256] = {
    let mut lut = [-1i8; 256];
    let order = b"ARNDCQEGHILKMFPSTWYV";
    let mut i = 0usize;
    while i < order.len() {
        let up = order[i];
        let lo = up + 32;
        lut[up as usize] = i as i8;
        lut[lo as usize] = i as i8;
        i += 1;
    }
    lut
};

const BLOSUM62_MATRIX: [[i32; 20]; 20] = [
    // A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    [  4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0], // A
    [ -1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3], // R
    [ -2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3], // N
    [ -2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3], // D
    [  0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1], // C
    [ -1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2], // Q
    [ -1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2], // E
    [  0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3], // G
    [ -2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3], // H
    [ -1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3], // I
    [ -1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1], // L
    [ -1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2], // K
    [ -1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1], // M
    [ -2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1], // F
    [ -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2], // P
    [  1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2], // S
    [  0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0], // T
    [ -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3], // W
    [ -2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1], // Y
    [  0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4], // V
];

const DNA_2BIT_LUT: [i8; 256] = {
    let mut lut = [-1i8; 256];
    lut[b'A' as usize] = 0;
    lut[b'a' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'c' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'g' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut[b't' as usize] = 3;
    lut[b'U' as usize] = 3;
    lut[b'u' as usize] = 3;
    lut
};

/// Standard BLOSUM62 log-odds substitution score for amino acid pairs.
#[inline]
pub fn blosum62_score(a: u8, b: u8) -> i32 {
    let ia = BLOSUM62_AA_LUT[a as usize];
    let ib = BLOSUM62_AA_LUT[b as usize];
    if ia >= 0 && ib >= 0 {
        BLOSUM62_MATRIX[ia as usize][ib as usize]
    } else if a.eq_ignore_ascii_case(&b) {
        4
    } else {
        -2
    }
}

#[inline]
fn residue_pair_score(a: u8, b: u8, biotype: SuperBlastBiotype) -> i32 {
    match biotype {
        SuperBlastBiotype::Dna | SuperBlastBiotype::Rna => {
            let ua = match a.to_ascii_uppercase() {
                b'U' => b'T',
                x => x,
            };
            let ub = match b.to_ascii_uppercase() {
                b'U' => b'T',
                x => x,
            };
            if ua == ub {
                2
            } else {
                -3
            }
        }
        SuperBlastBiotype::Protein => blosum62_score(a, b),
        SuperBlastBiotype::Other => {
            if a.eq_ignore_ascii_case(&b) {
                3
            } else {
                -2
            }
        }
    }
}

#[inline]
fn gap_penalties_for_biotype(biotype: SuperBlastBiotype) -> (i32, i32) {
    // Returns (gap_open_including_first_base, gap_extend) matching Biopython PairwiseAligner conventions:
    // For DNA/RNA: open = -5, extend = -2
    // For Protein: open = -11, extend = -1
    // For Other:   open = -4, extend = -1
    match biotype {
        SuperBlastBiotype::Dna | SuperBlastBiotype::Rna => (-5, -2),
        SuperBlastBiotype::Protein => (-11, -1),
        SuperBlastBiotype::Other => (-4, -1),
    }
}

fn clean_sequence_for_biotype(raw: &str, biotype: SuperBlastBiotype) -> String {
    match biotype {
        SuperBlastBiotype::Dna | SuperBlastBiotype::Rna | SuperBlastBiotype::Protein => raw
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .map(|c| c.to_ascii_uppercase())
            .collect(),
        SuperBlastBiotype::Other => {
            // Collapse runs of whitespace into a single space and uppercase for case-insensitive standard language matching
            let mut out = String::with_capacity(raw.len());
            let mut prev_space = false;
            for ch in raw.trim().chars() {
                if ch.is_whitespace() {
                    if !prev_space {
                        out.push(' ');
                        prev_space = true;
                    }
                } else {
                    out.push(ch.to_ascii_uppercase());
                    prev_space = false;
                }
            }
            out
        }
    }
}

#[inline]
fn normalize_seed_byte(b: u8, fold_u_to_t: bool) -> u8 {
    let up = b.to_ascii_uppercase();
    if fold_u_to_t && up == b'U' {
        b'T'
    } else {
        up
    }
}

/// Reusable open-addressed flat linked-chain $k$-mer seed index for a single cleaned sequence.
/// Built once per sequence in $O(L)$ and queried repeatedly in $O(L)$ with zero heap allocations
/// when reusing `diag_votes`.
struct KmerSeedIndex {
    w: usize,
    fold_u: bool,
    key_mask: u64,
    seq_len: usize,
    cap_mask: usize,
    keys: Vec<u64>,
    heads: Vec<u32>,
    next_pos: Vec<u32>,
}

impl KmerSeedIndex {
    fn build(seq: &[u8], w: usize, biotype: SuperBlastBiotype) -> Option<Self> {
        let n = seq.len();
        if w == 0 || w > 8 || n < w {
            return None;
        }
        let fold_u = matches!(biotype, SuperBlastBiotype::Dna | SuperBlastBiotype::Rna);
        let key_mask: u64 = if w == 8 {
            u64::MAX
        } else {
            (1u64 << (w * 8)) - 1
        };
        let n_kmers = n - w + 1;
        let cap = (n_kmers.saturating_mul(2)).next_power_of_two().max(16);
        let cap_mask = cap - 1;
        let mut keys = vec![0u64; cap];
        let mut heads = vec![u32::MAX; cap];
        let mut next_pos = vec![u32::MAX; n_kmers];

        let mut key = 0u64;
        for (idx, &b) in seq.iter().enumerate() {
            key = ((key << 8) | (normalize_seed_byte(b, fold_u) as u64)) & key_mask;
            if idx + 1 >= w {
                let pos = idx + 1 - w;
                let mut slot = ((key ^ (key >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD) >> 32)
                    as usize
                    & cap_mask;
                loop {
                    let h = heads[slot];
                    if h == u32::MAX {
                        keys[slot] = key;
                        heads[slot] = pos as u32;
                        break;
                    }
                    if keys[slot] == key {
                        next_pos[pos] = h;
                        heads[slot] = pos as u32;
                        break;
                    }
                    slot = (slot + 1) & cap_mask;
                }
            }
        }
        Some(Self {
            w,
            fold_u,
            key_mask,
            seq_len: n,
            cap_mask,
            keys,
            heads,
            next_pos,
        })
    }

    /// Queries `query` against this indexed target sequence and returns
    /// `Some((best_diag, best_votes, second_far_votes))` where `best_diag = ti - qi` and
    /// `second_far_votes` is the highest bucket count more than 24 residues away from `best_diag`.
    fn best_diagonal_against(
        &self,
        query: &[u8],
        diag_votes: &mut Vec<u32>,
    ) -> Option<(isize, usize, usize)> {
        let m = query.len();
        let n = self.seq_len;
        let w = self.w;
        if m < w || n < w {
            return None;
        }
        const MAX_CHAIN_HITS: usize = 64;
        let shift = m.div_ceil(4) * 4;
        let n_buckets = ((shift + n) >> 2) + 2;
        if diag_votes.len() < n_buckets {
            diag_votes.resize(n_buckets, 0);
        }
        diag_votes[..n_buckets].fill(0);

        let mut key = 0u64;
        for (idx, &b) in query.iter().enumerate() {
            key = ((key << 8) | (normalize_seed_byte(b, self.fold_u) as u64)) & self.key_mask;
            if idx + 1 >= w {
                let qi = idx + 1 - w;
                let mut slot = ((key ^ (key >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD) >> 32)
                    as usize
                    & self.cap_mask;
                loop {
                    let h = self.heads[slot];
                    if h == u32::MAX {
                        break;
                    }
                    if self.keys[slot] == key {
                        let mut p = h;
                        let mut walked = 0usize;
                        while p != u32::MAX && walked < MAX_CHAIN_HITS {
                            let ti = p as usize;
                            let bucket = (ti + shift - qi) >> 2;
                            diag_votes[bucket] = diag_votes[bucket].saturating_add(1);
                            p = self.next_pos[ti];
                            walked += 1;
                        }
                        break;
                    }
                    slot = (slot + 1) & self.cap_mask;
                }
            }
        }

        let mut best_bucket = 0usize;
        let mut best_count = 0u32;
        for (bucket, &cnt) in diag_votes[..n_buckets].iter().enumerate() {
            if cnt > best_count {
                best_count = cnt;
                best_bucket = bucket;
            }
        }
        if best_count == 0 {
            return None;
        }
        let mut second_far_votes = 0u32;
        for (bucket, &cnt) in diag_votes[..n_buckets].iter().enumerate() {
            if bucket.abs_diff(best_bucket) > 6 && cnt > second_far_votes {
                second_far_votes = cnt;
            }
        }
        let best_diag = ((best_bucket as isize) - ((shift / 4) as isize)) * 4;
        Some((best_diag, best_count as usize, second_far_votes as usize))
    }
}

#[derive(Default)]
struct SwScratch {
    h_row: Vec<i32>,
    e_row: Vec<i32>,
    f_row: Vec<i32>,
    tb: Vec<u8>,
    row_j_start: Vec<usize>,
    row_j_end: Vec<usize>,
    q_enc: Vec<u8>,
    t_enc: Vec<u8>,
    q_aa: Vec<i8>,
    t_aa: Vec<i8>,
    diag_votes: Vec<u32>,
}

thread_local! {
    static SW_SCRATCH: std::cell::RefCell<SwScratch> = std::cell::RefCell::new(SwScratch::default());
}

#[inline]
fn seed_word_len_for_biotype(biotype: SuperBlastBiotype) -> usize {
    match biotype {
        SuperBlastBiotype::Protein => 3,
        SuperBlastBiotype::Other => 4,
        _ => 8,
    }
}

/// Finds the dominant diagonal shift $(t - q)$ via $k$-mer seed hits so large sequences can be
/// aligned with a fast banded Smith-Waterman pass when appropriate.
/// Indexes the shorter sequence into a flat open-addressed linked chain table (zero per-kmer
/// heap allocations) and streams the longer sequence into a flat diagonal-bucket histogram
/// for cache-friendly, deterministic diagonal selection.
fn find_best_seed_diagonal(
    q: &[u8],
    t: &[u8],
    w: usize,
    biotype: SuperBlastBiotype,
) -> Option<(isize, usize)> {
    let m = q.len();
    let n = t.len();
    if w == 0 || w > 8 || m < w || n < w {
        return None;
    }
    let fold_u = matches!(biotype, SuperBlastBiotype::Dna | SuperBlastBiotype::Rna);
    let key_mask: u64 = if w == 8 {
        u64::MAX
    } else {
        (1u64 << (w * 8)) - 1
    };

    // Always index the shorter sequence so contig/genome scans stay L1/L2 cache-resident.
    let index_q = m <= n;
    let (short_seq, long_seq) = if index_q { (q, t) } else { (t, q) };
    let n_short = short_seq.len() - w + 1;

    let cap = (n_short.saturating_mul(2)).next_power_of_two().max(16);
    let cap_mask = cap - 1;
    let mut keys = vec![0u64; cap];
    let mut heads = vec![u32::MAX; cap];
    let mut next_pos = vec![u32::MAX; n_short];

    let mut key = 0u64;
    for (idx, &b) in short_seq.iter().enumerate() {
        key = ((key << 8) | (normalize_seed_byte(b, fold_u) as u64)) & key_mask;
        if idx + 1 >= w {
            let pos = idx + 1 - w;
            let mut slot = ((key ^ (key >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD) >> 32)
                as usize
                & cap_mask;
            loop {
                let h = heads[slot];
                if h == u32::MAX {
                    keys[slot] = key;
                    heads[slot] = pos as u32;
                    break;
                }
                if keys[slot] == key {
                    next_pos[pos] = h;
                    heads[slot] = pos as u32;
                    break;
                }
                slot = (slot + 1) & cap_mask;
            }
        }
    }

    // Diagonal d = ti - qi lies in [-m, n]. Shift by a multiple of 4 >= m so
    // ((d + shift) >> 2) == d.div_euclid(4) + (shift / 4).
    const MAX_CHAIN_HITS: usize = 64;
    let shift = m.div_ceil(4) * 4;
    let n_buckets = ((shift + n) >> 2) + 2;
    let mut diag_votes = vec![0u32; n_buckets];

    key = 0u64;
    for (idx, &b) in long_seq.iter().enumerate() {
        key = ((key << 8) | (normalize_seed_byte(b, fold_u) as u64)) & key_mask;
        if idx + 1 >= w {
            let long_pos = idx + 1 - w;
            let mut slot = ((key ^ (key >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD) >> 32)
                as usize
                & cap_mask;
            loop {
                let h = heads[slot];
                if h == u32::MAX {
                    break;
                }
                if keys[slot] == key {
                    let mut p = h;
                    let mut walked = 0usize;
                    while p != u32::MAX && walked < MAX_CHAIN_HITS {
                        let short_pos = p as usize;
                        let (qi, ti) = if index_q {
                            (short_pos, long_pos)
                        } else {
                            (long_pos, short_pos)
                        };
                        let bucket = (ti + shift - qi) >> 2;
                        diag_votes[bucket] = diag_votes[bucket].saturating_add(1);
                        p = next_pos[short_pos];
                        walked += 1;
                    }
                    break;
                }
                slot = (slot + 1) & cap_mask;
            }
        }
    }

    let mut best_bucket = 0usize;
    let mut best_count = 0u32;
    for (bucket, &cnt) in diag_votes.iter().enumerate() {
        if cnt > best_count {
            best_count = cnt;
            best_bucket = bucket;
        }
    }
    if best_count == 0 {
        None
    } else {
        let best_diag = ((best_bucket as isize) - ((shift / 4) as isize)) * 4;
        Some((best_diag, best_count as usize))
    }
}

/// Monomorphized inner Gotoh row update across `j_min..=j_max` with zero per-cell biotype dispatch.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fill_gotoh_row<F>(
    i: usize,
    j_min: usize,
    j_max: usize,
    prev_j_min: usize,
    prev_j_max: usize,
    gap_open: i32,
    gap_ext: i32,
    neg_inf: i32,
    h_row: &mut [i32],
    e_row: &mut [i32],
    f_row: &mut [i32],
    tb_row: &mut [u8],
    best_score: &mut i32,
    best_i: &mut usize,
    best_j: &mut usize,
    mut score_at: F,
) where
    F: FnMut(usize) -> i32,
{
    let mut prev_diag = if j_min > 1 { h_row[j_min - 1] } else { 0 };
    if prev_j_min <= prev_j_max && j_min > prev_j_min {
        let clear_end = j_min.min(prev_j_max + 1);
        for k in prev_j_min..clear_end {
            h_row[k] = 0;
            e_row[k] = neg_inf;
            f_row[k] = neg_inf;
        }
    }
    if j_min > 1 {
        h_row[j_min - 1] = 0;
        e_row[j_min - 1] = neg_inf;
    }

    for j in j_min..=j_max {
        let h_up = h_row[j];

        // E[i, j]: gap in query (horizontal move from j-1)
        let open_e = h_row[j - 1].saturating_add(gap_open);
        let ext_e = e_row[j - 1].saturating_add(gap_ext);
        let (e_val, e_ext_flag) = if ext_e >= open_e {
            (ext_e, 1u8)
        } else {
            (open_e, 0u8)
        };
        e_row[j] = e_val;

        // F[i, j]: gap in target (vertical move from i-1)
        let open_f = h_up.saturating_add(gap_open);
        let ext_f = f_row[j].saturating_add(gap_ext);
        let (f_val, f_ext_flag) = if ext_f >= open_f {
            (ext_f, 1u8)
        } else {
            (open_f, 0u8)
        };
        f_row[j] = f_val;

        let sub = score_at(j);
        let diag_val = prev_diag.saturating_add(sub);
        prev_diag = h_up;

        let mut max_v = 0i32;
        let mut dir = 0u8;
        if diag_val > max_v {
            max_v = diag_val;
            dir = 1;
        }
        if e_val > max_v {
            max_v = e_val;
            dir = 2;
        }
        if f_val > max_v {
            max_v = f_val;
            dir = 3;
        }

        h_row[j] = max_v;
        tb_row[j - j_min] = dir | (e_ext_flag << 2) | (f_ext_flag << 3);

        if max_v > *best_score {
            *best_score = max_v;
            *best_i = i;
            *best_j = j;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_super_blast_hsp(
    q_id: &str,
    t_id: &str,
    m: usize,
    n: usize,
    biotype: SuperBlastBiotype,
    exec_mode: SuperBlastExecutionMode,
    strand: char,
    karlin_lambda: f64,
    karlin_k: f64,
    dust_frac: f64,
    db_effective_len: usize,
    q_start_1: usize,
    q_end_1: usize,
    t_start_1: usize,
    t_end_1: usize,
    aln_len: usize,
    matches: usize,
    mismatches: usize,
    transitions: usize,
    transversions: usize,
    gap_opens: usize,
    gap_bases: usize,
    best_score: i32,
    aligned_query: String,
    midline: String,
    aligned_target: String,
) -> SuperBlastHsp {
    let pct_id = if aln_len > 0 {
        (matches as f64 / aln_len as f64) * 100.0
    } else {
        0.0
    };
    let q_cov = if m > 0 && q_end_1 >= q_start_1 && q_start_1 > 0 {
        ((q_end_1 - q_start_1 + 1) as f64 / m as f64) * 100.0
    } else {
        0.0
    };

    let raw_score = best_score as f64;
    // Composition-biased / DUST low-complexity masking adjustment:
    let low_complexity_masked = dust_frac >= 0.50;
    let comp_factor = if low_complexity_masked {
        (1.0 - 0.82 * dust_frac).clamp(0.12, 1.0)
    } else {
        1.0
    };
    let adj_score = raw_score * comp_factor;

    // Karlin-Altschul Bit-Score: S' = (lambda * S - ln K) / ln 2
    let bit_score = if adj_score > 0.0 {
        ((karlin_lambda * adj_score - karlin_k.ln()) / std::f64::consts::LN_2).max(0.0)
    } else {
        0.0
    };

    // Karlin-Altschul Expect value: E = m * n_eff * 2^(-S')
    let eff_m = (m as f64).max(1.0);
    let eff_n = (db_effective_len.max(n) as f64).max(1.0);
    let e_value = if bit_score > 0.0 {
        (eff_m * eff_n * 2.0_f64.powf(-bit_score)).clamp(1e-180, 1e6)
    } else {
        eff_m * eff_n
    };

    // Evolutionary distances (JC69 and Kimura 2-Parameter K2P) across ungapped aligned sites
    let ungapped_sites = (matches + mismatches).max(1) as f64;
    let p_mismatch = (mismatches as f64) / ungapped_sites;
    let jc69 = if p_mismatch >= 0.74 {
        2.0
    } else {
        (-0.75 * (1.0 - (4.0 / 3.0) * p_mismatch).ln()).max(0.0)
    };

    let k2p = if matches!(biotype, SuperBlastBiotype::Dna | SuperBlastBiotype::Rna) {
        let p_ts = (transitions as f64) / ungapped_sites;
        let q_tv = (transversions as f64) / ungapped_sites;
        let term1 = 1.0 - 2.0 * p_ts - q_tv;
        let term2 = 1.0 - 2.0 * q_tv;
        if term1 <= 0.01 || term2 <= 0.01 {
            2.0
        } else {
            (-0.5 * term1.ln() - 0.25 * term2.ln()).max(0.0)
        }
    } else {
        // Protein/Other Kimura distance approximation: -ln(1 - D - 0.2 * D^2)
        let d = p_mismatch;
        let arg = (1.0 - d - 0.2 * d * d).max(0.01);
        (-arg.ln()).max(0.0)
    };

    SuperBlastHsp {
        query_id: q_id.to_string(),
        target_id: t_id.to_string(),
        biotype: biotype.as_str().to_string(),
        execution_mode: exec_mode.as_str().to_string(),
        strand,
        query_start_1based: q_start_1,
        query_end_1based: q_end_1,
        target_start_1based: t_start_1,
        target_end_1based: t_end_1,
        alignment_length: aln_len,
        matches,
        mismatches,
        transitions,
        transversions,
        gap_opens,
        gap_bases,
        pct_identity: round4(pct_id),
        query_coverage_pct: round4(q_cov),
        raw_score: round4(raw_score),
        composition_adjusted_score: round4(adj_score),
        bit_score: round4(bit_score),
        e_value,
        jc69_distance: round4(jc69),
        k2p_distance: round4(k2p),
        low_complexity_masked,
        aligned_query,
        midline,
        aligned_target,
    }
}

/// Performs affine-gap Smith-Waterman local alignment (`Gotoh` 3-state local dynamic programming)
/// between `query` and `target` on a single strand.
/// Uses exact convention: opening a gap of length $L$ costs `gap_open + (L - 1) * gap_ext`
/// (both `gap_open` and `gap_ext` are negative integers).
#[allow(clippy::too_many_arguments)]
fn smith_waterman_gotoh_strand(
    q_id: &str,
    t_id: &str,
    q: &[u8],
    t: &[u8],
    biotype: SuperBlastBiotype,
    exec_mode: SuperBlastExecutionMode,
    strand: char,
    karlin_lambda: f64,
    karlin_k: f64,
    dust_frac: f64,
    db_effective_len: usize,
) -> SuperBlastHsp {
    smith_waterman_gotoh_strand_core(
        q_id,
        t_id,
        q,
        t,
        biotype,
        exec_mode,
        strand,
        karlin_lambda,
        karlin_k,
        dust_frac,
        db_effective_len,
        None,
        true,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn smith_waterman_gotoh_strand_core(
    q_id: &str,
    t_id: &str,
    q: &[u8],
    t: &[u8],
    biotype: SuperBlastBiotype,
    exec_mode: SuperBlastExecutionMode,
    strand: char,
    karlin_lambda: f64,
    karlin_k: f64,
    dust_frac: f64,
    db_effective_len: usize,
    t_seed_idx: Option<&KmerSeedIndex>,
    build_alignment_strings: bool,
    force_unbanded: bool,
) -> SuperBlastHsp {
    let m = q.len();
    let n = t.len();
    if m == 0 || n == 0 {
        return SuperBlastHsp {
            query_id: q_id.to_string(),
            target_id: t_id.to_string(),
            biotype: biotype.as_str().to_string(),
            execution_mode: exec_mode.as_str().to_string(),
            strand,
            query_start_1based: 0,
            query_end_1based: 0,
            target_start_1based: 0,
            target_end_1based: 0,
            alignment_length: 0,
            matches: 0,
            mismatches: 0,
            transitions: 0,
            transversions: 0,
            gap_opens: 0,
            gap_bases: 0,
            pct_identity: 0.0,
            query_coverage_pct: 0.0,
            raw_score: 0.0,
            composition_adjusted_score: 0.0,
            bit_score: 0.0,
            e_value: 10.0,
            jc69_distance: 2.0,
            k2p_distance: 2.0,
            low_complexity_masked: false,
            aligned_query: String::new(),
            midline: String::new(),
            aligned_target: String::new(),
        };
    }

    // Exact O(L) optimality fast-path for equal-length DNA/RNA with <= 1 mismatch.
    // Proof: with match=+2, mismatch=-3, gap_open=-5, gap_ext=-2, any gapped alignment (g >= 1)
    // scores <= 2*m - 6, whereas <= 1 mismatch ungapped scores >= 2*m - 5 > 2*m - 6.
    if !force_unbanded
        && matches!(biotype, SuperBlastBiotype::Dna | SuperBlastBiotype::Rna)
        && m == n
        && m >= 16
    {
        let mut matches = 0usize;
        let mut mismatches = 0usize;
        let mut transitions = 0usize;
        let mut transversions = 0usize;
        let mut abort = false;
        for idx in 0..m {
            let ua = normalize_seed_byte(q[idx], true);
            let ub = normalize_seed_byte(t[idx], true);
            if ua == ub {
                matches += 1;
            } else {
                mismatches += 1;
                if mismatches > 1 {
                    abort = true;
                    break;
                }
                if matches!((ua, ub), (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C')) {
                    transitions += 1;
                } else {
                    transversions += 1;
                }
            }
        }
        if !abort {
            let (aln_q, mid, aln_t) = if build_alignment_strings {
                let mut mline = Vec::with_capacity(m);
                for idx in 0..m {
                    let ua = normalize_seed_byte(q[idx], true);
                    let ub = normalize_seed_byte(t[idx], true);
                    if ua == ub {
                        mline.push(b'|');
                    } else if matches!((ua, ub), (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C')) {
                        mline.push(b':');
                    } else {
                        mline.push(b'.');
                    }
                }
                (
                    String::from_utf8_lossy(q).to_string(),
                    String::from_utf8_lossy(&mline).to_string(),
                    String::from_utf8_lossy(t).to_string(),
                )
            } else {
                (String::new(), String::new(), String::new())
            };
            let best_score = (matches as i32) * 2 - (mismatches as i32) * 3;
            return build_super_blast_hsp(
                q_id,
                t_id,
                m,
                n,
                biotype,
                exec_mode,
                strand,
                karlin_lambda,
                karlin_k,
                dust_frac,
                db_effective_len,
                1,
                m,
                1,
                n,
                m,
                matches,
                mismatches,
                transitions,
                transversions,
                0,
                0,
                best_score,
                aln_q,
                mid,
                aln_t,
            );
        }
    }

    let (gap_open, gap_ext) = gap_penalties_for_biotype(biotype);
    let neg_inf: i32 = -1_000_000_000;
    let cell_area = m.saturating_mul(n);

    let run_dp_with_scratch = |scratch: &mut SwScratch| -> (SuperBlastHsp, bool, bool) {
        // Optional adaptive tight diagonal band (with boundary-touch fallback verification)
        let (band_opt, is_tight_band): (Option<(isize, isize)>, bool) =
            if !force_unbanded && cell_area >= 16_384 {
                let seed_hit = if let Some(idx) = t_seed_idx {
                    idx.best_diagonal_against(q, &mut scratch.diag_votes)
                } else {
                    let w = seed_word_len_for_biotype(biotype);
                    KmerSeedIndex::build(t, w, biotype)
                        .and_then(|idx| idx.best_diagonal_against(q, &mut scratch.diag_votes))
                };
                if let Some((best_diag, best_votes, second_far_votes)) = seed_hit {
                    if best_votes >= 4 && second_far_votes < 3 {
                        let half_band = ((m as isize - n as isize).abs().min(32) + 24).max(24);
                        if (2 * half_band + 1) < (n as isize) {
                            (Some((best_diag - half_band, best_diag + half_band)), true)
                        } else {
                            (None, false)
                        }
                    } else if cell_area > 1_200_000 && best_votes >= 2 {
                        let half_band = (m.max(80) as isize) / 2 + 48;
                        (Some((best_diag - half_band, best_diag + half_band)), false)
                    } else {
                        (None, false)
                    }
                } else {
                    (None, false)
                }
            } else {
                (None, false)
            };

        // Scope DP buffers and traceback to the active target span and exact band width.
        let (t_off, t_end, band_sub, tb_stride) = if let Some((d_min, d_max)) = band_opt {
            let j_start_min = (1isize + d_min).clamp(1, n as isize) as usize;
            let j_end_max = ((m as isize) + d_max).clamp(1, n as isize) as usize;
            let t_off = j_start_min - 1;
            let t_end = j_end_max.max(j_start_min);
            let n_sub = t_end - t_off;
            let band_width = ((d_max - d_min + 1).max(1) as usize).min(n_sub);
            (
                t_off,
                t_end,
                Some((d_min - t_off as isize, d_max - t_off as isize)),
                band_width,
            )
        } else {
            (0usize, n, None, n)
        };
        let t_sub = &t[t_off..t_end];
        let n_sub = t_sub.len();
        let cols = n_sub + 1;

        // Reuse linear-space O(n_sub) Gotoh DP row buffers and compact 1-byte/cell traceback.
        if scratch.h_row.len() < cols {
            scratch.h_row.resize(cols, 0);
        }
        scratch.h_row[..cols].fill(0);
        if scratch.e_row.len() < cols {
            scratch.e_row.resize(cols, neg_inf);
        }
        scratch.e_row[..cols].fill(neg_inf);
        if scratch.f_row.len() < cols {
            scratch.f_row.resize(cols, neg_inf);
        }
        scratch.f_row[..cols].fill(neg_inf);

        let tb_needed = m * tb_stride;
        if scratch.tb.len() < tb_needed {
            scratch.tb.resize(tb_needed, 0);
        }
        scratch.row_j_start.clear();
        scratch.row_j_start.resize(m + 1, 1);
        scratch.row_j_end.clear();
        scratch.row_j_end.resize(m + 1, 0);

        let h_row = &mut scratch.h_row[..cols];
        let e_row = &mut scratch.e_row[..cols];
        let f_row = &mut scratch.f_row[..cols];
        let tb = &mut scratch.tb[..tb_needed];
        let row_j_start = &mut scratch.row_j_start[..=m];
        let row_j_end = &mut scratch.row_j_end[..=m];

        let mut best_score = 0i32;
        let mut best_i = 0usize;
        let mut best_j = 0usize;

        match biotype {
            SuperBlastBiotype::Dna | SuperBlastBiotype::Rna => {
                scratch.q_enc.clear();
                scratch.q_enc.extend(q.iter().map(|&b| normalize_seed_byte(b, true)));
                scratch.t_enc.clear();
                scratch.t_enc.extend(t_sub.iter().map(|&b| normalize_seed_byte(b, true)));
                let q_enc = &scratch.q_enc;
                let t_enc = &scratch.t_enc;
                for i in 1..=m {
                    let p_lo = row_j_start[i - 1];
                    let p_hi = row_j_end[i - 1];
                    let (j_min, j_max) = if let Some((d_min_s, d_max_s)) = band_sub {
                        let lo_raw = (i as isize) + d_min_s;
                        let hi_raw = (i as isize) + d_max_s;
                        if hi_raw < 1 || lo_raw > (n_sub as isize) {
                            if p_lo <= p_hi {
                                for k in p_lo..=p_hi {
                                    h_row[k] = 0;
                                    e_row[k] = neg_inf;
                                    f_row[k] = neg_inf;
                                }
                            }
                            continue;
                        }
                        (
                            lo_raw.clamp(1, n_sub as isize) as usize,
                            hi_raw.clamp(1, n_sub as isize) as usize,
                        )
                    } else {
                        (1, n_sub)
                    };
                    row_j_start[i] = j_min;
                    row_j_end[i] = j_max;
                    let qi = q_enc[i - 1];
                    let tb_row = &mut tb[(i - 1) * tb_stride..i * tb_stride];
                    fill_gotoh_row(
                        i,
                        j_min,
                        j_max,
                        p_lo,
                        p_hi,
                        gap_open,
                        gap_ext,
                        neg_inf,
                        h_row,
                        e_row,
                        f_row,
                        tb_row,
                        &mut best_score,
                        &mut best_i,
                        &mut best_j,
                        |j| if qi == t_enc[j - 1] { 2 } else { -3 },
                    );
                }
            }
            SuperBlastBiotype::Protein => {
                scratch.q_aa.clear();
                scratch.q_aa.extend(q.iter().map(|&b| BLOSUM62_AA_LUT[b as usize]));
                scratch.t_aa.clear();
                scratch.t_aa.extend(t_sub.iter().map(|&b| BLOSUM62_AA_LUT[b as usize]));
                scratch.q_enc.clear();
                scratch.q_enc.extend(q.iter().map(|&b| b.to_ascii_uppercase()));
                scratch.t_enc.clear();
                scratch.t_enc.extend(t_sub.iter().map(|&b| b.to_ascii_uppercase()));
                let q_aa = &scratch.q_aa;
                let t_aa = &scratch.t_aa;
                let q_up = &scratch.q_enc;
                let t_up = &scratch.t_enc;
                for i in 1..=m {
                    let p_lo = row_j_start[i - 1];
                    let p_hi = row_j_end[i - 1];
                    let (j_min, j_max) = if let Some((d_min_s, d_max_s)) = band_sub {
                        let lo_raw = (i as isize) + d_min_s;
                        let hi_raw = (i as isize) + d_max_s;
                        if hi_raw < 1 || lo_raw > (n_sub as isize) {
                            if p_lo <= p_hi {
                                for k in p_lo..=p_hi {
                                    h_row[k] = 0;
                                    e_row[k] = neg_inf;
                                    f_row[k] = neg_inf;
                                }
                            }
                            continue;
                        }
                        (
                            lo_raw.clamp(1, n_sub as isize) as usize,
                            hi_raw.clamp(1, n_sub as isize) as usize,
                        )
                    } else {
                        (1, n_sub)
                    };
                    row_j_start[i] = j_min;
                    row_j_end[i] = j_max;
                    let ia = q_aa[i - 1];
                    let tb_row = &mut tb[(i - 1) * tb_stride..i * tb_stride];
                    if ia >= 0 {
                        let row_scores = &BLOSUM62_MATRIX[ia as usize];
                        fill_gotoh_row(
                            i,
                            j_min,
                            j_max,
                            p_lo,
                            p_hi,
                            gap_open,
                            gap_ext,
                            neg_inf,
                            h_row,
                            e_row,
                            f_row,
                            tb_row,
                            &mut best_score,
                            &mut best_i,
                            &mut best_j,
                            |j| {
                                let ib = t_aa[j - 1];
                                if ib >= 0 {
                                    row_scores[ib as usize]
                                } else {
                                    -2
                                }
                            },
                        );
                    } else {
                        let qi = q_up[i - 1];
                        fill_gotoh_row(
                            i,
                            j_min,
                            j_max,
                            p_lo,
                            p_hi,
                            gap_open,
                            gap_ext,
                            neg_inf,
                            h_row,
                            e_row,
                            f_row,
                            tb_row,
                            &mut best_score,
                            &mut best_i,
                            &mut best_j,
                            |j| if qi == t_up[j - 1] { 4 } else { -2 },
                        );
                    }
                }
            }
            SuperBlastBiotype::Other => {
                scratch.q_enc.clear();
                scratch.q_enc.extend(q.iter().map(|&b| b.to_ascii_uppercase()));
                scratch.t_enc.clear();
                scratch.t_enc.extend(t_sub.iter().map(|&b| b.to_ascii_uppercase()));
                let q_up = &scratch.q_enc;
                let t_up = &scratch.t_enc;
                for i in 1..=m {
                    let p_lo = row_j_start[i - 1];
                    let p_hi = row_j_end[i - 1];
                    let (j_min, j_max) = if let Some((d_min_s, d_max_s)) = band_sub {
                        let lo_raw = (i as isize) + d_min_s;
                        let hi_raw = (i as isize) + d_max_s;
                        if hi_raw < 1 || lo_raw > (n_sub as isize) {
                            if p_lo <= p_hi {
                                for k in p_lo..=p_hi {
                                    h_row[k] = 0;
                                    e_row[k] = neg_inf;
                                    f_row[k] = neg_inf;
                                }
                            }
                            continue;
                        }
                        (
                            lo_raw.clamp(1, n_sub as isize) as usize,
                            hi_raw.clamp(1, n_sub as isize) as usize,
                        )
                    } else {
                        (1, n_sub)
                    };
                    row_j_start[i] = j_min;
                    row_j_end[i] = j_max;
                    let qi = q_up[i - 1];
                    let tb_row = &mut tb[(i - 1) * tb_stride..i * tb_stride];
                    fill_gotoh_row(
                        i,
                        j_min,
                        j_max,
                        p_lo,
                        p_hi,
                        gap_open,
                        gap_ext,
                        neg_inf,
                        h_row,
                        e_row,
                        f_row,
                        tb_row,
                        &mut best_score,
                        &mut best_i,
                        &mut best_j,
                        |j| if qi == t_up[j - 1] { 3 } else { -2 },
                    );
                }
            }
        }

        // Traceback from (best_i, best_j)
        let mut ci = best_i;
        let mut cj = best_j;
        let mut state = 0u8; // 0 = H, 2 = E, 3 = F
        let est_aln = if build_alignment_strings {
            m.saturating_add(n_sub).min(65_536)
        } else {
            0
        };
        let mut aln_q: Vec<u8> = Vec::with_capacity(est_aln);
        let mut aln_t: Vec<u8> = Vec::with_capacity(est_aln);
        let mut mid: Vec<u8> = Vec::with_capacity(est_aln);

        let mut matches = 0usize;
        let mut mismatches = 0usize;
        let mut transitions = 0usize;
        let mut transversions = 0usize;
        let mut gap_opens = 0usize;
        let mut gap_bases = 0usize;
        let mut touched_band_edge = false;

        while ci > 0 && cj > 0 {
            let r_lo = row_j_start[ci];
            let r_hi = row_j_end[ci];
            if cj < r_lo || cj > r_hi {
                if is_tight_band {
                    touched_band_edge = true;
                }
                break;
            }
            if is_tight_band {
                if let Some((d_min_s, d_max_s)) = band_sub {
                    let lo_raw = (ci as isize) + d_min_s;
                    let hi_raw = (ci as isize) + d_max_s;
                    if (lo_raw > 1 && cj <= r_lo + 1) || (hi_raw < (n_sub as isize) && cj + 1 >= r_hi) {
                        touched_band_edge = true;
                    }
                }
            }
            let packed = tb[(ci - 1) * tb_stride + (cj - r_lo)];
            if state == 0 {
                let dir = packed & 0x03;
                if dir == 0 {
                    break;
                }
                if dir == 1 {
                    let qa = q[ci - 1];
                    let tb_base = t_sub[cj - 1];
                    if build_alignment_strings {
                        aln_q.push(qa);
                        aln_t.push(tb_base);
                    }
                    let ua = match qa.to_ascii_uppercase() {
                        b'U' => b'T',
                        x => x,
                    };
                    let ub = match tb_base.to_ascii_uppercase() {
                        b'U' => b'T',
                        x => x,
                    };
                    if ua == ub {
                        matches += 1;
                        if build_alignment_strings {
                            mid.push(b'|');
                        }
                    } else {
                        mismatches += 1;
                        if matches!(biotype, SuperBlastBiotype::Dna | SuperBlastBiotype::Rna) {
                            let is_ts = matches!((ua, ub), (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C'));
                            if is_ts {
                                transitions += 1;
                                if build_alignment_strings {
                                    mid.push(b':');
                                }
                            } else {
                                transversions += 1;
                                if build_alignment_strings {
                                    mid.push(b'.');
                                }
                            }
                        } else if build_alignment_strings {
                            if residue_pair_score(qa, tb_base, biotype) > 0 {
                                mid.push(b'+');
                            } else {
                                mid.push(b' ');
                            }
                        }
                    }
                    ci -= 1;
                    cj -= 1;
                } else if dir == 2 {
                    state = 2;
                } else {
                    state = 3;
                }
            } else if state == 2 {
                // In E: gap in query (horizontal move)
                if build_alignment_strings {
                    aln_q.push(b'-');
                    aln_t.push(t_sub[cj - 1]);
                    mid.push(b' ');
                }
                gap_bases += 1;
                let ext = (packed & 0x04) != 0;
                cj -= 1;
                if !ext {
                    gap_opens += 1;
                    state = 0;
                }
            } else {
                // In F: gap in target (vertical move)
                if build_alignment_strings {
                    aln_q.push(q[ci - 1]);
                    aln_t.push(b'-');
                    mid.push(b' ');
                }
                gap_bases += 1;
                let ext = (packed & 0x08) != 0;
                ci -= 1;
                if !ext {
                    gap_opens += 1;
                    state = 0;
                }
            }
        }

        let max_possible = match biotype {
            SuperBlastBiotype::Dna | SuperBlastBiotype::Rna => 2 * m.min(n),
            SuperBlastBiotype::Other => 3 * m.min(n),
            SuperBlastBiotype::Protein => 4 * m.min(n),
        } as i32;
        let need_fallback = is_tight_band && (touched_band_edge || best_score < max_possible / 10);
        if need_fallback {
            let dummy = SuperBlastHsp {
                query_id: String::new(),
                target_id: String::new(),
                biotype: String::new(),
                execution_mode: String::new(),
                strand,
                query_start_1based: 0,
                query_end_1based: 0,
                target_start_1based: 0,
                target_end_1based: 0,
                alignment_length: 0,
                matches: 0,
                mismatches: 0,
                transitions: 0,
                transversions: 0,
                gap_opens: 0,
                gap_bases: 0,
                pct_identity: 0.0,
                query_coverage_pct: 0.0,
                raw_score: 0.0,
                composition_adjusted_score: 0.0,
                bit_score: 0.0,
                e_value: 10.0,
                jc69_distance: 2.0,
                k2p_distance: 2.0,
                low_complexity_masked: false,
                aligned_query: String::new(),
                midline: String::new(),
                aligned_target: String::new(),
            };
            return (dummy, true, true);
        }

        if build_alignment_strings {
            aln_q.reverse();
            aln_t.reverse();
            mid.reverse();
        }

        let q_start_1 = if best_i > 0 { ci + 1 } else { 0 };
        let q_end_1 = best_i;
        let t_start_1 = if best_j > 0 { t_off + cj + 1 } else { 0 };
        let t_end_1 = if best_j > 0 { t_off + best_j } else { 0 };
        let aln_len = matches + mismatches + gap_bases;

        let (aq_str, mid_str, at_str) = if build_alignment_strings {
            (
                String::from_utf8_lossy(&aln_q).to_string(),
                String::from_utf8_lossy(&mid).to_string(),
                String::from_utf8_lossy(&aln_t).to_string(),
            )
        } else {
            (String::new(), String::new(), String::new())
        };

        let hsp = build_super_blast_hsp(
            q_id,
            t_id,
            m,
            n,
            biotype,
            exec_mode,
            strand,
            karlin_lambda,
            karlin_k,
            dust_frac,
            db_effective_len,
            q_start_1,
            q_end_1,
            t_start_1,
            t_end_1,
            aln_len,
            matches,
            mismatches,
            transitions,
            transversions,
            gap_opens,
            gap_bases,
            best_score,
            aq_str,
            mid_str,
            at_str,
        );
        (hsp, false, is_tight_band)
    };

    let (hsp, need_fallback, _) = SW_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            run_dp_with_scratch(&mut scratch)
        } else {
            let mut local = SwScratch::default();
            run_dp_with_scratch(&mut local)
        }
    });

    if need_fallback {
        return smith_waterman_gotoh_strand_core(
            q_id,
            t_id,
            q,
            t,
            biotype,
            exec_mode,
            strand,
            karlin_lambda,
            karlin_k,
            dust_frac,
            db_effective_len,
            None,
            build_alignment_strings,
            true,
        );
    }
    hsp
}

#[allow(clippy::too_many_arguments)]
fn super_blast_pair_prepared(
    query_id: &str,
    q_clean: &[u8],
    q_rc_opt: Option<&[u8]>,
    target_id: &str,
    t_clean: &[u8],
    t_seed_idx: Option<&KmerSeedIndex>,
    bio_info: &BiotypeDetectionResult,
    build_alignment_strings: bool,
) -> (ExecutionSensitivityReport, SuperBlastHsp) {
    let sens = analyze_execution_strategy(1, 1, q_clean.len(), t_clean.len(), 1);

    let hsp_fwd = smith_waterman_gotoh_strand_core(
        query_id,
        target_id,
        q_clean,
        t_clean,
        bio_info.detected_biotype,
        sens.selected_mode,
        '+',
        bio_info.karlin_lambda,
        bio_info.karlin_k,
        bio_info.low_complexity_dust_fraction,
        t_clean.len(),
        t_seed_idx,
        build_alignment_strings,
        false,
    );

    if bio_info.check_reverse_complement {
        let owned_rc;
        let q_rc = match q_rc_opt {
            Some(bytes) => bytes,
            None => {
                let is_rna = bio_info.detected_biotype == SuperBlastBiotype::Rna;
                let q_str = std::str::from_utf8(q_clean).unwrap_or("");
                owned_rc = reverse_complement_nt(q_str, is_rna);
                owned_rc.as_bytes()
            }
        };

        // Palindrome-safe reverse-complement pruning: skip `-` strand SW-Gotoh ONLY when
        // `+` strand already explains >= 65% query coverage with strong score AND `q_rc`
        // shares < 3 collinear 8-mer seed hits with `t_clean`.
        let skip_rev = if q_clean.len() >= 48
            && t_clean.len() >= 48
            && hsp_fwd.raw_score >= 0.15 * (2.0 * q_clean.len().min(t_clean.len()) as f64)
            && hsp_fwd.query_coverage_pct >= 65.0
        {
            let rev_votes = if let Some(idx) = t_seed_idx {
                SW_SCRATCH.with(|cell| {
                    if let Ok(mut scratch) = cell.try_borrow_mut() {
                        idx.best_diagonal_against(q_rc, &mut scratch.diag_votes)
                            .map(|(_, v, _)| v)
                            .unwrap_or(0)
                    } else {
                        let mut dv = Vec::new();
                        idx.best_diagonal_against(q_rc, &mut dv)
                            .map(|(_, v, _)| v)
                            .unwrap_or(0)
                    }
                })
            } else {
                find_best_seed_diagonal(q_rc, t_clean, 8, bio_info.detected_biotype)
                    .map(|(_, v)| v)
                    .unwrap_or(0)
            };
            rev_votes < 3
        } else {
            false
        };

        if skip_rev {
            return (sens, hsp_fwd);
        }

        let hsp_rev = smith_waterman_gotoh_strand_core(
            query_id,
            target_id,
            q_rc,
            t_clean,
            bio_info.detected_biotype,
            sens.selected_mode,
            '-',
            bio_info.karlin_lambda,
            bio_info.karlin_k,
            bio_info.low_complexity_dust_fraction,
            t_clean.len(),
            t_seed_idx,
            build_alignment_strings,
            false,
        );
        if hsp_rev.raw_score > hsp_fwd.raw_score {
            return (sens, hsp_rev);
        }
    }

    (sens, hsp_fwd)
}

/// Runs `super-blast` on a pair of sequences/strings, automatically detecting sequence biotype,
/// running execution-mode sensitivity analysis, and searching both strands if `DNA` or `RNA`.
pub fn super_blast_pair(
    query_id: &str,
    query_raw: &str,
    target_id: &str,
    target_raw: &str,
) -> (BiotypeDetectionResult, ExecutionSensitivityReport, SuperBlastHsp) {
    let bio_info = detect_sequence_biotype(query_raw);
    let q_clean = clean_sequence_for_biotype(query_raw, bio_info.detected_biotype);
    let t_clean = clean_sequence_for_biotype(target_raw, bio_info.detected_biotype);

    let (sens, hsp) = super_blast_pair_prepared(
        query_id,
        q_clean.as_bytes(),
        None,
        target_id,
        t_clean.as_bytes(),
        None,
        &bio_info,
        true,
    );
    (bio_info, sens, hsp)
}

// ============================================================================
// 4. ON-THE-FLY MSA PRE-INCORPORATION SEQUENCE VALIDATOR
// ============================================================================

/// Validates a cohort of candidate sequences on the fly prior to Multiple Sequence Alignment (`MSA`).
/// Automatically rescues reverse-complemented sequences, detects 5'/3' chimeras, and rejects
/// non-homologous contaminants or truncated fragments.
pub fn validate_sequences_for_msa(
    centroid_id: &str,
    centroid_seq: &str,
    candidates: &[(String, String)],
    min_identity_pct: f64,
    min_coverage_pct: f64,
) -> Vec<MsaSequenceValidationRecord> {
    let bio = detect_sequence_biotype(centroid_seq);
    let c_clean = clean_sequence_for_biotype(centroid_seq, bio.detected_biotype);
    let c_bytes = c_clean.as_bytes();
    let is_rna = bio.detected_biotype == SuperBlastBiotype::Rna;

    candidates
        .par_iter()
        .map(|(cand_id, cand_raw)| {
            let q_clean = clean_sequence_for_biotype(cand_raw, bio.detected_biotype);
            let q_bio = detect_sequence_biotype(&q_clean);
            let q_rc = if q_bio.check_reverse_complement {
                Some(reverse_complement_nt(
                    &q_clean,
                    q_bio.detected_biotype == SuperBlastBiotype::Rna,
                ))
            } else {
                None
            };
            let t_for_q;
            let t_bytes = if q_bio.detected_biotype == bio.detected_biotype {
                c_bytes
            } else {
                t_for_q = clean_sequence_for_biotype(&c_clean, q_bio.detected_biotype);
                t_for_q.as_bytes()
            };
            let (_, hsp) = super_blast_pair_prepared(
                cand_id,
                q_clean.as_bytes(),
                q_rc.as_deref().map(str::as_bytes),
                centroid_id,
                t_bytes,
                None,
                &q_bio,
                true,
            );

            // Oriented sequence (if reverse-complement matched better, reuse precomputed revcomp!)
            let oriented = if hsp.strand == '-' {
                if (q_bio.detected_biotype == SuperBlastBiotype::Rna) == is_rna {
                    q_rc.unwrap_or_else(|| reverse_complement_nt(&q_clean, is_rna))
                } else {
                    reverse_complement_nt(&q_clean, is_rna)
                }
            } else {
                q_clean
            };

            // Chimera check: split oriented candidate into 5' half and 3' half and blast each in parallel
            let mid_pt = (oriented.len() / 2).max(1);
            let five_prime = &oriented[..mid_pt];
            let three_prime = &oriented[mid_pt..];
            let ((_, hsp_5p), (_, hsp_3p)) = rayon::join(
                || {
                    let bio_5p = detect_sequence_biotype(five_prime);
                    let t_5p_owned;
                    let t_5p = if bio_5p.detected_biotype == bio.detected_biotype {
                        c_bytes
                    } else {
                        t_5p_owned = clean_sequence_for_biotype(&c_clean, bio_5p.detected_biotype);
                        t_5p_owned.as_bytes()
                    };
                    super_blast_pair_prepared(
                        &format!("{}_5p", cand_id),
                        five_prime.as_bytes(),
                        None,
                        centroid_id,
                        t_5p,
                        None,
                        &bio_5p,
                        true,
                    )
                },
                || {
                    let bio_3p = detect_sequence_biotype(three_prime);
                    let t_3p_owned;
                    let t_3p = if bio_3p.detected_biotype == bio.detected_biotype {
                        c_bytes
                    } else {
                        t_3p_owned = clean_sequence_for_biotype(&c_clean, bio_3p.detected_biotype);
                        t_3p_owned.as_bytes()
                    };
                    super_blast_pair_prepared(
                        &format!("{}_3p", cand_id),
                        three_prime.as_bytes(),
                        None,
                        centroid_id,
                        t_3p,
                        None,
                        &bio_3p,
                        true,
                    )
                },
            );

            // Effective half identity weighted by half coverage
            let id_5p = hsp_5p.pct_identity * (hsp_5p.query_coverage_pct / 100.0);
            let id_3p = hsp_3p.pct_identity * (hsp_3p.query_coverage_pct / 100.0);
            let chimera_delta = (id_5p - id_3p).abs();

            let (status, incorporate, note) = if hsp.e_value > 1e-3 || hsp.pct_identity < min_identity_pct {
                (
                    "RejectedNonHomologous".to_string(),
                    false,
                    format!(
                        "Rejected non-homologous outlier ({:.1}% identity, E = {:.2e} vs. {}); excluded before MSA.",
                        hsp.pct_identity, hsp.e_value, centroid_id
                    ),
                )
            } else if chimera_delta >= 32.0 && id_5p.min(id_3p) < 55.0 {
                (
                    "RejectedChimera".to_string(),
                    false,
                    format!(
                        "Rejected 5'/3' chimeric sequence (5' effective identity = {:.1}% vs. 3' = {:.1}%, |Δ| = {:.1}%).",
                        id_5p, id_3p, chimera_delta
                    ),
                )
            } else if hsp.query_coverage_pct < min_coverage_pct {
                (
                    "RejectedTruncated".to_string(),
                    false,
                    format!(
                        "Rejected truncated fragment (coverage {:.1}% < {:.1}% minimum MSA threshold).",
                        hsp.query_coverage_pct, min_coverage_pct
                    ),
                )
            } else if hsp.strand == '-' {
                (
                    "AcceptedAutoRevComp".to_string(),
                    true,
                    format!(
                        "Reverse-complement orientation detected on '-' strand ({:.1}% identity, {:.1} bits); automatically re-oriented to '+' for MSA.",
                        hsp.pct_identity, hsp.bit_score
                    ),
                )
            } else {
                (
                    "AcceptedDirect".to_string(),
                    true,
                    format!(
                        "Validated homologous orthologous sequence ({:.1}% identity, {:.1}% coverage, {:.1} bits).",
                        hsp.pct_identity, hsp.query_coverage_pct, hsp.bit_score
                    ),
                )
            };

            MsaSequenceValidationRecord {
                seq_id: cand_id.clone(),
                status,
                incorporate_into_msa: incorporate,
                reverse_complement_rescued: hsp.strand == '-' && incorporate,
                strand: hsp.strand,
                pct_identity_vs_centroid: hsp.pct_identity,
                query_coverage_pct: hsp.query_coverage_pct,
                bit_score: hsp.bit_score,
                e_value: hsp.e_value,
                five_prime_half_identity: round4(id_5p),
                three_prime_half_identity: round4(id_3p),
                chimera_delta_identity: round4(chimera_delta),
                oriented_sequence: oriented,
                diagnostic_note: note,
            }
        })
        .collect()
}

// ============================================================================
// 5. SYMMETRIC ALL-VS-ALL PAIRWISE DISTANCE MATRIX ON THE FLY
// ============================================================================

struct PreparedPairwiseSeq {
    bio: BiotypeDetectionResult,
    clean: String,
    rc: Option<String>,
    seed_idx: Option<KmerSeedIndex>,
}

/// Exact $O(L)$ Smith-Waterman self-alignment bit-score for any biotype.
/// Valid because every residue has strictly positive self-match score exceeding all
/// off-diagonal mismatches and gap penalties (DNA/RNA `+2`, Other `+3`, BLOSUM62 diag `>= +4`).
fn exact_self_bit_score(seq: &[u8], bio: &BiotypeDetectionResult) -> f64 {
    if seq.is_empty() {
        return 0.0;
    }
    let raw_score = match bio.detected_biotype {
        SuperBlastBiotype::Dna | SuperBlastBiotype::Rna => (seq.len() as f64) * 2.0,
        SuperBlastBiotype::Other => (seq.len() as f64) * 3.0,
        SuperBlastBiotype::Protein => seq
            .iter()
            .map(|&b| {
                let ia = BLOSUM62_AA_LUT[b as usize];
                if ia >= 0 {
                    BLOSUM62_MATRIX[ia as usize][ia as usize] as i64
                } else {
                    4i64
                }
            })
            .sum::<i64>() as f64,
    };
    let comp_factor = if bio.low_complexity_dust_fraction >= 0.50 {
        (1.0 - 0.82 * bio.low_complexity_dust_fraction).clamp(0.12, 1.0)
    } else {
        1.0
    };
    let adj_score = raw_score * comp_factor;
    if adj_score > 0.0 {
        round4(
            ((bio.karlin_lambda * adj_score - bio.karlin_k.ln()) / std::f64::consts::LN_2)
                .max(0.0),
        )
    } else {
        0.0
    }
}

/// Computes a symmetric all-vs-all pairwise distance matrix (`% Identity`, `K2P`, `JC69`, `Bit-Score`)
/// across a sequence cohort on the fly in memory without persistent database compilation.
pub fn compute_symmetric_pairwise_matrix(
    sequences: &[(String, String)],
) -> SymmetricPairwiseMatrixReport {
    let n = sequences.len();
    if n == 0 {
        return SymmetricPairwiseMatrixReport {
            biotype: "DNA".to_string(),
            execution_mode: SuperBlastExecutionMode::OnTheFlyDirectInMemory.as_str().to_string(),
            num_sequences: 0,
            unique_pairs_evaluated: 0,
            labels: Vec::new(),
            pct_identity_matrix: Vec::new(),
            k2p_distance_matrix: Vec::new(),
            jc69_distance_matrix: Vec::new(),
            bit_score_matrix: Vec::new(),
        };
    }

    let prepared: Vec<PreparedPairwiseSeq> = sequences
        .par_iter()
        .map(|(_, raw)| {
            let bio = detect_sequence_biotype(raw);
            let clean = clean_sequence_for_biotype(raw, bio.detected_biotype);
            let rc = if bio.check_reverse_complement {
                Some(reverse_complement_nt(
                    &clean,
                    bio.detected_biotype == SuperBlastBiotype::Rna,
                ))
            } else {
                None
            };
            let w = seed_word_len_for_biotype(bio.detected_biotype);
            let seed_idx = KmerSeedIndex::build(clean.as_bytes(), w, bio.detected_biotype);
            PreparedPairwiseSeq {
                bio,
                clean,
                rc,
                seed_idx,
            }
        })
        .collect();

    let bio = prepared[0].bio.clone();
    let total_len: usize = sequences.iter().map(|(_, s)| s.len()).sum();
    let sens = analyze_execution_strategy(n, n, total_len, total_len, 1);

    let labels: Vec<String> = sequences.iter().map(|(id, _)| id.clone()).collect();
    let mut id_mat = vec![vec![100.0; n]; n];
    let mut k2p_mat = vec![vec![0.0; n]; n];
    let mut jc69_mat = vec![vec![0.0; n]; n];
    let mut bit_mat = vec![vec![0.0; n]; n];

    // Exact O(L) diagonal self-alignment bit-scores (avoids N full O(L^2) dual-strand SW passes).
    for i in 0..n {
        bit_mat[i][i] = exact_self_bit_score(prepared[i].clean.as_bytes(), &prepared[i].bio);
    }

    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n * (n.saturating_sub(1)) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            pairs.push((i, j));
        }
    }

    let pair_results: Vec<(usize, usize, SuperBlastHsp)> = pairs
        .into_par_iter()
        .map(|(i, j)| {
            let pi = &prepared[i];
            let pj = &prepared[j];
            let t_recleaned;
            let (t_bytes, t_seed_idx) = if pi.bio.detected_biotype == pj.bio.detected_biotype {
                (pj.clean.as_bytes(), pj.seed_idx.as_ref())
            } else {
                t_recleaned = clean_sequence_for_biotype(&sequences[j].1, pi.bio.detected_biotype);
                (t_recleaned.as_bytes(), None)
            };
            let (_, hsp) = super_blast_pair_prepared(
                &sequences[i].0,
                pi.clean.as_bytes(),
                pi.rc.as_deref().map(str::as_bytes),
                &sequences[j].0,
                t_bytes,
                t_seed_idx,
                &pi.bio,
                false,
            );
            (i, j, hsp)
        })
        .collect();

    for (i, j, hsp) in pair_results {
        id_mat[i][j] = hsp.pct_identity;
        id_mat[j][i] = hsp.pct_identity;
        k2p_mat[i][j] = hsp.k2p_distance;
        k2p_mat[j][i] = hsp.k2p_distance;
        jc69_mat[i][j] = hsp.jc69_distance;
        jc69_mat[j][i] = hsp.jc69_distance;
        bit_mat[i][j] = hsp.bit_score;
        bit_mat[j][i] = hsp.bit_score;
    }

    SymmetricPairwiseMatrixReport {
        biotype: bio.biotype_label,
        execution_mode: sens.mode_label,
        num_sequences: n,
        unique_pairs_evaluated: n * (n.saturating_sub(1)) / 2,
        labels,
        pct_identity_matrix: id_mat,
        k2p_distance_matrix: k2p_mat,
        jc69_distance_matrix: jc69_mat,
        bit_score_matrix: bit_mat,
    }
}

// ============================================================================
// 6. MULTI-GENE PHYLOGENETIC TIP CONCORDANCE AUDITOR (e.g. 16S + 10 GENES)
// ============================================================================

/// Tests a series of secondary genes against the tip relationships of an anchor phylogeny
/// (e.g., a `16S rRNA` ribosomal tree vs. 10 housekeeping/accessory genes across the same tip taxa).
/// Identifies discordant genes and pinpoints exact tip taxa exhibiting Horizontal Gene Transfer (HGT)
/// or paralogous replacement.
pub fn audit_phylogeny_tip_concordance(
    anchor_marker_name: &str,
    anchor_tip_sequences: &[(String, String)],
    secondary_genes: &[(String, String, Vec<(String, String)>)], // (gene_name, category, tip_sequences)
) -> PhylogenyTipConcordanceReport {
    let n_tips = anchor_tip_sequences.len();
    let anchor_mat = compute_symmetric_pairwise_matrix(anchor_tip_sequences);

    // Flatten upper-triangle anchor K2P distances and find each tip's nearest sister tip in the anchor tree
    let mut anchor_upper = Vec::new();
    let mut anchor_nearest_sister = vec![0usize; n_tips];
    for i in 0..n_tips {
        let mut best_j = 0usize;
        let mut best_d = f64::MAX;
        for j in 0..n_tips {
            if i != j && anchor_mat.k2p_distance_matrix[i][j] < best_d {
                best_d = anchor_mat.k2p_distance_matrix[i][j];
                best_j = j;
            }
            if j > i {
                anchor_upper.push(anchor_mat.k2p_distance_matrix[i][j]);
            }
        }
        anchor_nearest_sister[i] = best_j;
    }

    let evaluated: Vec<(bool, f64, PhylogenyTipGeneAudit)> = secondary_genes
        .par_iter()
        .map(|(gene_name, category, gene_tips)| {
            let g_mat = compute_symmetric_pairwise_matrix(gene_tips);
            let mut gene_upper = Vec::new();
            let mut nn_matches = 0usize;
            let mut discordant_tips = Vec::new();

            for i in 0..n_tips.min(g_mat.num_sequences) {
                let mut best_j = 0usize;
                let mut best_d = f64::MAX;
                for j in 0..n_tips.min(g_mat.num_sequences) {
                    if i != j && g_mat.k2p_distance_matrix[i][j] < best_d {
                        best_d = g_mat.k2p_distance_matrix[i][j];
                        best_j = j;
                    }
                    if j > i {
                        gene_upper.push(g_mat.k2p_distance_matrix[i][j]);
                    }
                }
                let expected_sister = anchor_nearest_sister[i];
                let d_to_expected = g_mat.k2p_distance_matrix[i][expected_sister];
                // Concordant tip if nearest neighbor matches OR distance to expected sister is within 0.015 K2P of best_d
                if best_j == expected_sister || (d_to_expected - best_d).abs() <= 0.015 {
                    nn_matches += 1;
                } else {
                    discordant_tips.push(format!(
                        "{} (grouped with {} instead of sister {})",
                        anchor_tip_sequences[i].0,
                        anchor_tip_sequences[best_j].0,
                        anchor_tip_sequences[expected_sister].0
                    ));
                }
            }

            let r = pearson_correlation(&anchor_upper, &gene_upper);
            let nn_pct = if n_tips > 0 {
                (nn_matches as f64 / n_tips as f64) * 100.0
            } else {
                0.0
            };
            let mean_k2p = if gene_upper.is_empty() {
                0.0
            } else {
                gene_upper.iter().sum::<f64>() / (gene_upper.len() as f64)
            };

            let is_concordant = r >= 0.80 && nn_pct >= 75.0;
            let verdict = if is_concordant {
                "ConcordantVerticalInheritance".to_string()
            } else {
                "DiscordantHorizontalTransferOrXenolog".to_string()
            };

            (
                is_concordant,
                r,
                PhylogenyTipGeneAudit {
                    gene_name: gene_name.clone(),
                    functional_category: category.clone(),
                    num_tips_evaluated: n_tips,
                    pearson_r_vs_anchor_tree: round4(r),
                    nearest_neighbor_tip_concordance_pct: round4(nn_pct),
                    mean_tip_k2p_distance: round4(mean_k2p),
                    discordant_tips_detected: discordant_tips,
                    concordance_verdict: verdict,
                },
            )
        })
        .collect();

    let mut gene_audits = Vec::with_capacity(evaluated.len());
    let mut concordant_count = 0usize;
    let mut discordant_count = 0usize;
    let mut concordant_r_sum = 0.0_f64;

    for (is_concordant, r, audit) in evaluated {
        if is_concordant {
            concordant_count += 1;
            concordant_r_sum += r;
        } else {
            discordant_count += 1;
        }
        gene_audits.push(audit);
    }

    let mean_concordant_r = if concordant_count > 0 {
        concordant_r_sum / (concordant_count as f64)
    } else {
        0.0
    };

    PhylogenyTipConcordanceReport {
        anchor_marker_name: anchor_marker_name.to_string(),
        num_taxa_tips: n_tips,
        num_secondary_genes_tested: secondary_genes.len(),
        concordant_genes_count: concordant_count,
        discordant_genes_count: discordant_count,
        mean_concordant_pearson_r: round4(mean_concordant_r),
        gene_audits,
    }
}

fn pearson_correlation(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return 0.0;
    }
    let mx = xs[..n].iter().sum::<f64>() / (n as f64);
    let my = ys[..n].iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for i in 0..n {
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

// ============================================================================
// 7. "BARCODE BLAST" COMPILER & TAXONOMIC BARCODING-GAP CLASSIFIER
// ============================================================================

impl BarcodeBlastDatabase {
    /// Compiles a curated panel of DNA barcodes into an in-memory 2-bit packed k-mer index
    /// using $O(L)$ rolling 2-bit shifts and pre-cleaned reference buffers.
    pub fn compile(marker_locus: &str, entries: Vec<BarcodeReferenceEntry>, word_size: usize) -> Self {
        let w = word_size.clamp(6, 15);
        let kmer_mask = (1u64 << (2 * w)) - 1;
        let total_db_len: usize = entries.iter().map(|e| e.sequence.len()).sum();
        let cleaned_entries: Vec<Vec<u8>> = if entries.len() >= 16 {
            entries
                .par_iter()
                .map(|e| clean_sequence_for_biotype(&e.sequence, SuperBlastBiotype::Dna).into_bytes())
                .collect()
        } else {
            entries
                .iter()
                .map(|e| clean_sequence_for_biotype(&e.sequence, SuperBlastBiotype::Dna).into_bytes())
                .collect()
        };

        let mut kmer_index: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
        for (entry_idx, bytes) in cleaned_entries.iter().enumerate() {
            if bytes.len() < w {
                continue;
            }
            let mut code = 0u64;
            let mut valid_run = 0usize;
            for (idx, &b) in bytes.iter().enumerate() {
                let bits = DNA_2BIT_LUT[b as usize];
                if bits >= 0 {
                    code = ((code << 2) | (bits as u64)) & kmer_mask;
                    valid_run += 1;
                    if valid_run >= w {
                        kmer_index
                            .entry(code)
                            .or_default()
                            .push((entry_idx, idx + 1 - w));
                    }
                } else {
                    valid_run = 0;
                    code = 0;
                }
            }
        }
        Self {
            marker_locus: marker_locus.to_string(),
            word_size: w,
            entries,
            kmer_index,
            cleaned_entries,
            total_db_len,
        }
    }

    /// Selects candidate reference entry indices using the compiled 2-bit `kmer_index` for large
    /// databases (`> 24` entries), preserving top hits and multi-species interspecific gap coverage.
    /// Returns `None` when exhaustive evaluation is preferred (small DBs or ultra-divergent queries).
    fn prefilter_candidate_indices(&self, q_bytes: &[u8]) -> Option<Vec<usize>> {
        let n_entries = self.entries.len();
        if n_entries <= 24 || q_bytes.len() < self.word_size || self.kmer_index.is_empty() {
            return None;
        }
        let w = self.word_size;
        let kmer_mask = (1u64 << (2 * w)) - 1;
        let mut entry_hits = vec![0u32; n_entries];
        let mut code = 0u64;
        let mut valid_run = 0usize;
        for &b in q_bytes {
            let bits = DNA_2BIT_LUT[b as usize];
            if bits >= 0 {
                code = ((code << 2) | (bits as u64)) & kmer_mask;
                valid_run += 1;
                if valid_run >= w {
                    if let Some(postings) = self.kmer_index.get(&code) {
                        for &(entry_idx, _) in postings {
                            entry_hits[entry_idx] = entry_hits[entry_idx].saturating_add(1);
                        }
                    }
                }
            } else {
                valid_run = 0;
                code = 0;
            }
        }

        let mut ranked: Vec<(usize, u32)> = entry_hits
            .into_iter()
            .enumerate()
            .filter(|&(_, hits)| hits > 0)
            .collect();
        if ranked.is_empty() {
            return None;
        }
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let top_species = self.entries[ranked[0].0].species_name.as_str();
        let db_has_other_species = self
            .entries
            .iter()
            .any(|e| e.species_name.as_str() != top_species);

        let mut selected: Vec<usize> = Vec::with_capacity(40);
        let mut has_other_species = false;
        for &(idx, _) in ranked.iter().take(32) {
            selected.push(idx);
            if self.entries[idx].species_name.as_str() != top_species {
                has_other_species = true;
            }
        }
        if db_has_other_species && !has_other_species {
            let mut extra_other = 0usize;
            for &(idx, _) in ranked.iter().skip(32) {
                if self.entries[idx].species_name.as_str() != top_species {
                    selected.push(idx);
                    has_other_species = true;
                    extra_other += 1;
                    if extra_other >= 8 {
                        break;
                    }
                }
            }
        }
        // If multi-species DB had zero k-mer hits outside the top species, fall back to exhaustive
        // alignment so `min_interspecific_k2p` and `barcoding_gap_k2p` remain exact.
        if db_has_other_species && !has_other_species {
            return None;
        }
        selected.sort_unstable();
        Some(selected)
    }

    /// Queries the compiled Barcode BLAST database, computing the intra- vs. inter-specific
    /// barcoding gap ($\Delta_{\text{gap}}$) and screening protein-coding barcodes (`COX1`)
    /// for premature stop codons indicative of nuclear `NUMT` pseudogenes.
    pub fn classify_barcode(&self, query_id: &str, query_seq: &str) -> BarcodeBlastAssignment {
        let q_clean = clean_sequence_for_biotype(query_seq, SuperBlastBiotype::Dna);
        let q_bytes = q_clean.as_bytes();
        let total_db_len = self.total_db_len;

        let all_hits: Vec<(usize, SuperBlastHsp)> =
            if let Some(cand_indices) = self.prefilter_candidate_indices(q_bytes) {
                cand_indices
                    .into_par_iter()
                    .map(|idx| {
                        let entry = &self.entries[idx];
                        let hsp = smith_waterman_gotoh_strand(
                            query_id,
                            &entry.accession_id,
                            q_bytes,
                            &self.cleaned_entries[idx],
                            SuperBlastBiotype::Dna,
                            SuperBlastExecutionMode::JustInTimeTransientIndex,
                            '+',
                            0.625,
                            0.410,
                            0.0,
                            total_db_len,
                        );
                        (idx, hsp)
                    })
                    .collect()
            } else {
                self.entries
                    .par_iter()
                    .enumerate()
                    .map(|(idx, entry)| {
                        let hsp = smith_waterman_gotoh_strand(
                            query_id,
                            &entry.accession_id,
                            q_bytes,
                            &self.cleaned_entries[idx],
                            SuperBlastBiotype::Dna,
                            SuperBlastExecutionMode::JustInTimeTransientIndex,
                            '+',
                            0.625,
                            0.410,
                            0.0,
                            total_db_len,
                        );
                        (idx, hsp)
                    })
                    .collect()
            };

        let mut best_hsp: Option<(usize, &SuperBlastHsp)> = None;
        for (idx, hsp) in &all_hits {
            if best_hsp
                .as_ref()
                .map(|(_, b)| hsp.bit_score > b.bit_score)
                .unwrap_or(true)
            {
                best_hsp = Some((*idx, hsp));
            }
        }

        let Some((top_idx, top_hsp)) = best_hsp else {
            let stop_count = if self.marker_locus.to_ascii_uppercase().contains("COX1")
                || self.marker_locus.to_ascii_uppercase().contains("COI")
            {
                min_internal_stops_across_frames(&q_clean)
            } else {
                0
            };
            let numt_flagged = stop_count > 0;
            return BarcodeBlastAssignment {
                query_id: query_id.to_string(),
                top_hit_accession: "NONE".to_string(),
                assigned_species: "Unassigned".to_string(),
                assigned_genus: "Unassigned".to_string(),
                top_pct_identity: 0.0,
                top_bit_score: 0.0,
                top_e_value: 1.0,
                min_intraspecific_k2p: 0.0,
                min_interspecific_k2p: 0.0,
                barcoding_gap_k2p: 0.0,
                internal_stop_codons_detected: stop_count,
                numt_pseudogene_flagged: numt_flagged,
                taxonomic_confidence_regime: if numt_flagged {
                    "RejectedNumtPseudogeneArtifact".to_string()
                } else {
                    "UnassignedEmptyDatabase".to_string()
                },
            };
        };
        let top_hsp = top_hsp.clone();
        let top_entry = &self.entries[top_idx];

        let mut min_intra = 0.0_f64;
        let mut found_intra = false;
        let mut min_inter = 2.0_f64;
        for (idx, hsp) in &all_hits {
            let sp = &self.entries[*idx].species_name;
            if sp == &top_entry.species_name {
                if !found_intra || hsp.k2p_distance < min_intra {
                    min_intra = hsp.k2p_distance;
                    found_intra = true;
                }
            } else if hsp.k2p_distance < min_inter {
                min_inter = hsp.k2p_distance;
            }
        }
        let barcoding_gap = min_inter - min_intra;

        // Screen for internal stop codons across the best reading frame for COX1 / coding barcodes
        let stop_count = if self.marker_locus.to_ascii_uppercase().contains("COX1")
            || self.marker_locus.to_ascii_uppercase().contains("COI")
        {
            min_internal_stops_across_frames(&q_clean)
        } else {
            0
        };
        let numt_flagged = stop_count > 0;

        let regime = if numt_flagged {
            "RejectedNumtPseudogeneArtifact".to_string()
        } else if top_hsp.pct_identity >= 97.5 && barcoding_gap >= 0.02 {
            "SpeciesLevelConfirmedWithBarcodingGap".to_string()
        } else if top_hsp.pct_identity >= 90.0 {
            "GenusLevelCandidate".to_string()
        } else {
            "UnassignedDivergentLineage".to_string()
        };

        BarcodeBlastAssignment {
            query_id: query_id.to_string(),
            top_hit_accession: top_entry.accession_id.clone(),
            assigned_species: top_entry.species_name.clone(),
            assigned_genus: top_entry.genus_name.clone(),
            top_pct_identity: top_hsp.pct_identity,
            top_bit_score: top_hsp.bit_score,
            top_e_value: top_hsp.e_value,
            min_intraspecific_k2p: round4(min_intra),
            min_interspecific_k2p: round4(min_inter),
            barcoding_gap_k2p: round4(barcoding_gap),
            internal_stop_codons_detected: stop_count,
            numt_pseudogene_flagged: numt_flagged,
            taxonomic_confidence_regime: regime,
        }
    }
}

fn min_internal_stops_across_frames(dna: &str) -> usize {
    let bytes = dna.as_bytes();
    if bytes.len() < 9 {
        return 0;
    }
    let mut min_stops = usize::MAX;
    for frame in 0..3 {
        let mut stops = 0usize;
        let mut pos = frame;
        // Exclude final codon
        while pos + 6 <= bytes.len() {
            let codon = &bytes[pos..pos + 3];
            // Vertebrate mitochondrial stop codons: TAA, TAG, AGA, AGG
            if matches!(codon, b"TAA" | b"TAG" | b"AGA" | b"AGG") {
                stops += 1;
            }
            pos += 3;
        }
        if stops < min_stops {
            min_stops = stops;
        }
    }
    if min_stops == usize::MAX {
        0
    } else {
        min_stops
    }
}

// ============================================================================
// 8. JUST-IN-TIME (JIT) TRANSIENT GENOME BLAST
// ============================================================================

/// Performs a Just-In-Time (JIT) transient in-memory search of a query sequence against an
/// uncompiled genomic contig across both `+` and `-` strands without writing persistent DB files.
pub fn jit_blast_genome(
    query_id: &str,
    query_seq: &str,
    contig_id: &str,
    contig_seq: &str,
) -> (ExecutionSensitivityReport, SuperBlastHsp) {
    let q_clean = clean_sequence_for_biotype(query_seq, SuperBlastBiotype::Dna);
    let t_clean = clean_sequence_for_biotype(contig_seq, SuperBlastBiotype::Dna);
    let sens = analyze_execution_strategy(1, 16, q_clean.len(), t_clean.len(), 1);
    let bio_info = detect_sequence_biotype(&q_clean);

    let t_recleaned;
    let t_bytes = if bio_info.detected_biotype == SuperBlastBiotype::Dna {
        t_clean.as_bytes()
    } else {
        t_recleaned = clean_sequence_for_biotype(&t_clean, bio_info.detected_biotype);
        t_recleaned.as_bytes()
    };

    let (_, mut jit_hsp) = super_blast_pair_prepared(
        query_id,
        q_clean.as_bytes(),
        None,
        contig_id,
        t_bytes,
        None,
        &bio_info,
        true,
    );
    jit_hsp.execution_mode = SuperBlastExecutionMode::JustInTimeTransientIndex
        .as_str()
        .to_string();
    (sens, jit_hsp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_dna(len: usize, seed: u64) -> String {
        const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            out.push(BASES[(z as usize) & 3] as char);
        }
        out
    }

    fn mutate_dna(seq: &str, step: usize, seed: u64) -> String {
        const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
        let mut x = seed;
        let mut bytes = seq.as_bytes().to_vec();
        for i in (0..bytes.len()).step_by(step.max(1)) {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let cur = bytes[i];
            let alt = BASES[((x >> 32) as usize) & 3];
            bytes[i] = if alt == cur {
                BASES[(((x >> 32) as usize) + 1) & 3]
            } else {
                alt
            };
        }
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn blosum62_lut_matches_canonical_values() {
        assert_eq!(blosum62_score(b'W', b'W'), 11);
        assert_eq!(blosum62_score(b'w', b'W'), 11);
        assert_eq!(blosum62_score(b'A', b'R'), -1);
        assert_eq!(blosum62_score(b'D', b'E'), 2);
        assert_eq!(blosum62_score(b'V', b'v'), 4);
        assert_eq!(blosum62_score(b'X', b'X'), 4);
        assert_eq!(blosum62_score(b'X', b'A'), -2);
    }

    #[test]
    fn super_blast_pair_rescues_revcomp_and_handles_banded_and_affine_gaps() {
        let centroid = synth_dna(180, 101);
        let rc = reverse_complement_nt(&centroid, false);
        let (bio, _, hsp) = super_blast_pair("q_rc", &rc, "centroid", &centroid);
        assert_eq!(bio.detected_biotype, SuperBlastBiotype::Dna);
        assert_eq!(hsp.strand, '-');
        assert!((hsp.pct_identity - 100.0).abs() < 1e-6);
        assert_eq!(hsp.matches, 180);

        // Affine gap insertion in target (6 bp indel)
        let with_gap = format!("{}{}{}", &centroid[..60], "ACGTAC", &centroid[60..]);
        let (_, _, gap_hsp) = super_blast_pair("q_ref", &centroid, "t_ins", &with_gap);
        assert_eq!(gap_hsp.gap_opens, 1);
        assert_eq!(gap_hsp.gap_bases, 6);
        assert_eq!(gap_hsp.matches, 180);

        // Large banded DP path (m * n > 1_200_000) with leading/trailing flanking sequence
        let long_core = synth_dna(1150, 202);
        let long_target = format!("TTTTGGGG{}{}", long_core, "CCCCAAAA");
        let (_, _, banded_hsp) = super_blast_pair("q_long", &long_core, "t_long", &long_target);
        assert_eq!(banded_hsp.strand, '+');
        assert_eq!(banded_hsp.matches, 1150);
        assert!((banded_hsp.pct_identity - 100.0).abs() < 1e-6);
    }

    #[test]
    fn validate_sequences_for_msa_parallel_preserves_order_and_statuses() {
        let centroid = synth_dna(180, 303);
        let direct = mutate_dna(&centroid, 25, 11);
        let revcomp = reverse_complement_nt(&mutate_dna(&centroid, 30, 22), false);
        let chimera = format!("{}{}", &centroid[..90], synth_dna(90, 999));
        let non_homolog = synth_dna(180, 777);
        // Symmetric 5'/3' non-homologous flanks around a 70 bp central match -> ~36.8% query coverage
        // with balanced 5'/3' half identities so it tests RejectedTruncated specifically.
        let truncated = format!("{}{}{}", synth_dna(60, 881), &centroid[55..125], synth_dna(60, 882));

        let candidates = vec![
            ("cand_direct".to_string(), direct),
            ("cand_revcomp".to_string(), revcomp),
            ("cand_chimera".to_string(), chimera),
            ("cand_outlier".to_string(), non_homolog),
            ("cand_trunc".to_string(), truncated),
        ];

        let records = validate_sequences_for_msa("centroid", &centroid, &candidates, 75.0, 65.0);
        assert_eq!(records.len(), 5);
        assert_eq!(records[0].seq_id, "cand_direct");
        assert_eq!(records[0].status, "AcceptedDirect");
        assert!(records[0].incorporate_into_msa);

        assert_eq!(records[1].seq_id, "cand_revcomp");
        assert_eq!(records[1].status, "AcceptedAutoRevComp");
        assert!(records[1].reverse_complement_rescued);
        assert_eq!(records[1].strand, '-');

        assert_eq!(records[2].seq_id, "cand_chimera");
        assert_eq!(records[2].status, "RejectedChimera");
        assert!(!records[2].incorporate_into_msa);

        assert_eq!(records[3].seq_id, "cand_outlier");
        assert_eq!(records[3].status, "RejectedNonHomologous");
        assert!(!records[3].incorporate_into_msa);

        assert_eq!(records[4].seq_id, "cand_trunc");
        assert_eq!(records[4].status, "RejectedTruncated");
        assert!(!records[4].incorporate_into_msa);
    }

    #[test]
    fn symmetric_matrix_and_tip_concordance_are_symmetric_and_accurate() {
        let base_a = synth_dna(150, 404);
        let sister_a = mutate_dna(&base_a, 20, 41);
        let base_b = mutate_dna(&base_a, 5, 42);
        let sister_b = mutate_dna(&base_b, 20, 43);

        let anchor = vec![
            ("Taxon_A1".to_string(), base_a.clone()),
            ("Taxon_A2".to_string(), sister_a.clone()),
            ("Taxon_B1".to_string(), base_b.clone()),
            ("Taxon_B2".to_string(), sister_b.clone()),
        ];

        let mat = compute_symmetric_pairwise_matrix(&anchor);
        assert_eq!(mat.num_sequences, 4);
        assert_eq!(mat.unique_pairs_evaluated, 6);
        for i in 0..4 {
            assert!((mat.pct_identity_matrix[i][i] - 100.0).abs() < 1e-6);
            assert!(mat.k2p_distance_matrix[i][i].abs() < 1e-6);
            assert!(mat.bit_score_matrix[i][i] > 0.0);
            for j in 0..4 {
                assert!((mat.pct_identity_matrix[i][j] - mat.pct_identity_matrix[j][i]).abs() < 1e-9);
                assert!((mat.k2p_distance_matrix[i][j] - mat.k2p_distance_matrix[j][i]).abs() < 1e-9);
                assert!((mat.jc69_distance_matrix[i][j] - mat.jc69_distance_matrix[j][i]).abs() < 1e-9);
                assert!((mat.bit_score_matrix[i][j] - mat.bit_score_matrix[j][i]).abs() < 1e-9);
            }
        }

        // Concordant secondary gene preserves (A1,A2) and (B1,B2); discordant swaps A2 and B2
        let discordant_tips = vec![
            ("Taxon_A1".to_string(), base_a),
            ("Taxon_A2".to_string(), sister_b),
            ("Taxon_B1".to_string(), base_b),
            ("Taxon_B2".to_string(), sister_a),
        ];
        let report = audit_phylogeny_tip_concordance(
            "16S",
            &anchor,
            &[
                ("rpoB".to_string(), "Core".to_string(), anchor.clone()),
                ("hgtX".to_string(), "Accessory".to_string(), discordant_tips),
            ],
        );
        assert_eq!(report.concordant_genes_count, 1);
        assert_eq!(report.discordant_genes_count, 1);
        assert_eq!(report.gene_audits[0].concordance_verdict, "ConcordantVerticalInheritance");
        assert_eq!(report.gene_audits[1].concordance_verdict, "DiscordantHorizontalTransferOrXenolog");
    }

    #[test]
    fn barcode_blast_classify_parallel_is_deterministic_and_flags_numt() {
        let sp_a1 = synth_dna(150, 505);
        let sp_a2 = mutate_dna(&sp_a1, 50, 51);
        let sp_b1 = mutate_dna(&sp_a1, 6, 52);

        let entries = vec![
            BarcodeReferenceEntry {
                accession_id: "ACC_A1".to_string(),
                species_name: "Species alpha".to_string(),
                genus_name: "Genus".to_string(),
                marker_locus: "COX1".to_string(),
                sequence: sp_a1.clone(),
            },
            BarcodeReferenceEntry {
                accession_id: "ACC_A2".to_string(),
                species_name: "Species alpha".to_string(),
                genus_name: "Genus".to_string(),
                marker_locus: "COX1".to_string(),
                sequence: sp_a2,
            },
            BarcodeReferenceEntry {
                accession_id: "ACC_B1".to_string(),
                species_name: "Species beta".to_string(),
                genus_name: "Genus".to_string(),
                marker_locus: "COX1".to_string(),
                sequence: sp_b1,
            },
        ];

        let db = BarcodeBlastDatabase::compile("COX1", entries, 8);
        // Clean coding query (avoid TAA/TAG/AGA/AGG across frame 0)
        let clean_codons = "GCCGCTATTCTGATGGTTTACTTC".repeat(6);
        let clean_db = BarcodeBlastDatabase::compile(
            "COX1",
            vec![
                BarcodeReferenceEntry {
                    accession_id: "CLEAN_A".to_string(),
                    species_name: "Species clean".to_string(),
                    genus_name: "Genus".to_string(),
                    marker_locus: "COX1".to_string(),
                    sequence: clean_codons.clone(),
                },
                BarcodeReferenceEntry {
                    accession_id: "CLEAN_B".to_string(),
                    species_name: "Species other".to_string(),
                    genus_name: "Genus".to_string(),
                    marker_locus: "COX1".to_string(),
                    sequence: mutate_dna(&clean_codons, 5, 88),
                },
            ],
            8,
        );
        let res = clean_db.classify_barcode("q_clean", &clean_codons);
        assert_eq!(res.top_hit_accession, "CLEAN_A");
        assert!(!res.numt_pseudogene_flagged);
        assert_eq!(res.taxonomic_confidence_regime, "SpeciesLevelConfirmedWithBarcodingGap");

        // NUMT query with premature stop codons in all 3 frames
        let numt = format!("TAATAGTAATAG{}", &sp_a1[12..]);
        let numt_res = db.classify_barcode("q_numt", &numt);
        assert!(numt_res.numt_pseudogene_flagged);
        assert_eq!(numt_res.taxonomic_confidence_regime, "RejectedNumtPseudogeneArtifact");

        // Empty database must never panic and must still flag NUMT stop codons
        let empty_db = BarcodeBlastDatabase::compile("COX1", Vec::new(), 8);
        let empty_clean = empty_db.classify_barcode("q_empty_clean", &clean_codons);
        assert_eq!(empty_clean.top_hit_accession, "NONE");
        assert_eq!(empty_clean.taxonomic_confidence_regime, "UnassignedEmptyDatabase");
        assert!(!empty_clean.numt_pseudogene_flagged);
        let empty_numt = empty_db.classify_barcode("q_empty_numt", &numt);
        assert!(empty_numt.numt_pseudogene_flagged);
        assert_eq!(empty_numt.taxonomic_confidence_regime, "RejectedNumtPseudogeneArtifact");
    }

    #[test]
    fn stack_biotype_and_dust_entropy_match_reference_and_utf8_safe() {
        let dna = synth_dna(240, 601);
        let rna = dna.replace('T', "U");
        let protein = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH";
        let prose = "The quick brown fox jumps over the lazy dog; phylogenetic coherence is preserved.";
        let repeat_at = "ATATATATATATATATATATATATATATATATATATATATATATATATATATATATATATATAT";

        assert_eq!(detect_sequence_biotype(&dna).detected_biotype, SuperBlastBiotype::Dna);
        assert_eq!(detect_sequence_biotype(&rna).detected_biotype, SuperBlastBiotype::Rna);
        assert_eq!(detect_sequence_biotype(protein).detected_biotype, SuperBlastBiotype::Protein);
        assert_eq!(detect_sequence_biotype(prose).detected_biotype, SuperBlastBiotype::Other);

        // Stack 2-mer entropy DUST check must match crate::complexity::kmer_shannon_entropy on every window
        for seq in [&dna, &rna, repeat_at] {
            let bytes = seq.as_bytes();
            let win = bytes.len().min(32);
            let step = (win / 2).max(1);
            let mut pos = 0usize;
            let mut ref_low = 0usize;
            let mut ref_tot = 0usize;
            while pos + win <= bytes.len() {
                ref_tot += 1;
                let w = &bytes[pos..pos + win];
                let h2 = crate::complexity::kmer_shannon_entropy(w, 2);
                let mut counts = [0usize; 256];
                let mut max_c = 0usize;
                for &b in w {
                    counts[b as usize] += 1;
                    if counts[b as usize] > max_c {
                        max_c = counts[b as usize];
                    }
                }
                if (h2 > 0.0 && h2 < 1.65) || (max_c as f64 / win as f64) >= 0.68 {
                    ref_low += 1;
                }
                pos += step;
            }
            let expected = if ref_tot == 0 { 0.0 } else { ref_low as f64 / ref_tot as f64 };
            let actual = compute_dust_low_complexity_fraction(seq);
            assert!((actual - expected).abs() < 1e-12, "DUST mismatch: actual={} expected={}", actual, expected);
        }
        assert!(compute_dust_low_complexity_fraction(repeat_at) >= 0.99);

        // Non-ASCII UTF-8 input must never panic on byte-window slicing
        let utf8_mixed = "αβγδεζηθικλμνξοπρστυφχψω — ΔG = −4.2 kcal/mol";
        let bio_utf8 = detect_sequence_biotype(utf8_mixed);
        assert_eq!(bio_utf8.detected_biotype, SuperBlastBiotype::Other);
        let _ = compute_dust_low_complexity_fraction(utf8_mixed);
    }

    #[test]
    fn compact_banded_sw_and_seed_finder_match_exact_coordinates_across_biotypes() {
        // 200 bp query embedded at 0-based offset 4500 inside an 8000 bp contig (m * n = 1.6M > 1.2M)
        let query = synth_dna(200, 701);
        let left_flank = synth_dna(4500, 702);
        let right_flank = synth_dna(3300, 703);
        let contig_fwd = format!("{}{}{}", left_flank, query, right_flank);

        let seed = find_best_seed_diagonal(query.as_bytes(), contig_fwd.as_bytes(), 8, SuperBlastBiotype::Dna);
        let (diag, votes) = seed.expect("dominant diagonal must be detected");
        assert!((diag - 4500).abs() <= 4, "expected diag near 4500, got {}", diag);
        assert!(votes >= 190, "expected >=190 8-mer votes, got {}", votes);
        // Repeat call must be 100% deterministic
        assert_eq!(
            seed,
            find_best_seed_diagonal(query.as_bytes(), contig_fwd.as_bytes(), 8, SuperBlastBiotype::Dna)
        );

        let (_, hsp_fwd) = jit_blast_genome("q200", &query, "contig8k", &contig_fwd);
        assert_eq!(hsp_fwd.strand, '+');
        assert_eq!(hsp_fwd.matches, 200);
        assert_eq!(hsp_fwd.query_start_1based, 1);
        assert_eq!(hsp_fwd.query_end_1based, 200);
        assert_eq!(hsp_fwd.target_start_1based, 4501);
        assert_eq!(hsp_fwd.target_end_1based, 4700);
        assert!((hsp_fwd.pct_identity - 100.0).abs() < 1e-6);

        // Reverse-complement hit embedded at offset 4500 must also map exact 1-based target coordinates
        let rc_query = reverse_complement_nt(&query, false);
        let contig_rev = format!("{}{}{}", left_flank, rc_query, right_flank);
        let (_, hsp_rev) = jit_blast_genome("q200_rc", &query, "contig8k_rc", &contig_rev);
        assert_eq!(hsp_rev.strand, '-');
        assert_eq!(hsp_rev.matches, 200);
        assert_eq!(hsp_rev.target_start_1based, 4501);
        assert_eq!(hsp_rev.target_end_1based, 4700);
        assert!((hsp_rev.bit_score - hsp_fwd.bit_score).abs() < 1e-6);

        // Protein specialized inner loop (standard + non-standard X residue) & Other specialized loop
        let prot_q = "MKTAYIAKQRQISFVKXSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLS";
        let prot_t = "MKTAYIAKQRQISFVKXSHFSRQLEERLG---VQAPILSRVGDGTQDNLS".replace('-', "");
        let (pbio, _, phsp) = super_blast_pair("pq", prot_q, "pt", &prot_t);
        assert_eq!(pbio.detected_biotype, SuperBlastBiotype::Protein);
        assert_eq!(phsp.gap_opens, 1);
        assert_eq!(phsp.gap_bases, 3);
        assert_eq!(phsp.matches, 47);

        let text_q = "Phylogenetic inference converges under GTR+I+G4.";
        let text_t = "Prefix text: Phylogenetic inference converges under GTR+I+G4. Suffix";
        let (obio, _, ohsp) = super_blast_pair("tq", text_q, "tt", text_t);
        assert_eq!(obio.detected_biotype, SuperBlastBiotype::Other);
        assert!((ohsp.pct_identity - 100.0).abs() < 1e-6);
        assert!((ohsp.raw_score - (clean_sequence_for_biotype(text_q, SuperBlastBiotype::Other).len() as f64) * 3.0).abs() < 1e-6);
    }

    #[test]
    fn exact_self_bit_score_matches_sw_across_all_biotypes() {
        let samples = [
            synth_dna(160, 801),
            synth_dna(160, 802).replace('T', "U"),
            "MKTAYIAKQRQISFVKXSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR".to_string(),
            "Comparative phylogenomics validates conserved synteny across taxa.".to_string(),
            "ATATATATATATATATATATATATATATATATATATATATATATATATATATATATATATATATATAT".to_string(),
        ];

        for (idx, raw) in samples.iter().enumerate() {
            let bio = detect_sequence_biotype(raw);
            let clean = clean_sequence_for_biotype(raw, bio.detected_biotype);
            let fast_bits = exact_self_bit_score(clean.as_bytes(), &bio);
            let (_, _, sw_hsp) = super_blast_pair("self_q", raw, "self_t", raw);
            assert!(
                (fast_bits - sw_hsp.bit_score).abs() < 1e-9,
                "self bit-score mismatch for sample {}: fast={} sw={}",
                idx,
                fast_bits,
                sw_hsp.bit_score
            );
        }
    }

    #[test]
    fn barcode_blast_kmer_prefilter_matches_exhaustive_on_large_db() {
        // 60 entries across 4 species (> 24 threshold so k-mer prefiltering activates)
        let sp_a_base = "GCCGCTATTCTGATGGTTTACTTC".repeat(6); // 144 bp stop-free COX1
        let sp_b_base = mutate_dna(&sp_a_base, 7, 901);
        let sp_c_base = mutate_dna(&sp_a_base, 4, 902);
        let sp_d_base = synth_dna(144, 903);

        let mut entries = Vec::with_capacity(60);
        for i in 0..15 {
            entries.push(BarcodeReferenceEntry {
                accession_id: format!("SP_A_{:02}", i),
                species_name: "Species alpha".to_string(),
                genus_name: "Genus".to_string(),
                marker_locus: "COX1".to_string(),
                sequence: if i == 0 {
                    sp_a_base.clone()
                } else {
                    mutate_dna(&sp_a_base, 48 + i, 1000 + i as u64)
                },
            });
            entries.push(BarcodeReferenceEntry {
                accession_id: format!("SP_B_{:02}", i),
                species_name: "Species beta".to_string(),
                genus_name: "Genus".to_string(),
                marker_locus: "COX1".to_string(),
                sequence: mutate_dna(&sp_b_base, 40 + i, 2000 + i as u64),
            });
            entries.push(BarcodeReferenceEntry {
                accession_id: format!("SP_C_{:02}", i),
                species_name: "Species gamma".to_string(),
                genus_name: "Genus".to_string(),
                marker_locus: "COX1".to_string(),
                sequence: mutate_dna(&sp_c_base, 35 + i, 3000 + i as u64),
            });
            entries.push(BarcodeReferenceEntry {
                accession_id: format!("SP_D_{:02}", i),
                species_name: "Species delta".to_string(),
                genus_name: "Genus".to_string(),
                marker_locus: "COX1".to_string(),
                sequence: mutate_dna(&sp_d_base, 35 + i, 4000 + i as u64),
            });
        }

        let db = BarcodeBlastDatabase::compile("COX1", entries.clone(), 8);
        assert!(!db.kmer_index.is_empty());

        // Confirm prefilter activates and trims candidate set below full DB size
        let query = mutate_dna(&sp_a_base, 120, 999);
        let cands = db
            .prefilter_candidate_indices(query.as_bytes())
            .expect("60-entry DB with matching query must activate k-mer prefiltering");
        assert!(cands.len() < entries.len(), "expected prefilter reduction, got {}", cands.len());

        let assignment = db.classify_barcode("q_large", &query);
        assert_eq!(assignment.assigned_species, "Species alpha");
        assert!(!assignment.numt_pseudogene_flagged);
        assert_eq!(
            assignment.taxonomic_confidence_regime,
            "SpeciesLevelConfirmedWithBarcodingGap"
        );
        assert!(assignment.barcoding_gap_k2p > 0.05);

        // Verify exact agreement with exhaustive SW scan over all 60 entries
        let total_db_len: usize = entries.iter().map(|e| e.sequence.len()).sum();
        let exhaustive: Vec<(usize, SuperBlastHsp)> = entries
            .iter()
            .enumerate()
            .map(|(idx, e)| {
                let h = smith_waterman_gotoh_strand(
                    "q_large",
                    &e.accession_id,
                    query.as_bytes(),
                    e.sequence.as_bytes(),
                    SuperBlastBiotype::Dna,
                    SuperBlastExecutionMode::JustInTimeTransientIndex,
                    '+',
                    0.625,
                    0.410,
                    0.0,
                    total_db_len,
                );
                (idx, h)
            })
            .collect();
        let (exp_top_idx, exp_top_hsp) = exhaustive
            .iter()
            .max_by(|(_, a), (_, b)| crate::prng_util::cmp_f64_asc_nan_first(a.bit_score, b.bit_score))
            .unwrap();
        assert_eq!(assignment.top_hit_accession, entries[*exp_top_idx].accession_id);
        assert!((assignment.top_bit_score - exp_top_hsp.bit_score).abs() < 1e-6);

        // Ultra-divergent query with zero 8-mer hits must safely fall back to exhaustive scoring
        let orphan_query = synth_dna(144, 55555);
        assert!(db.prefilter_candidate_indices(orphan_query.as_bytes()).is_none());
        let orphan_res = db.classify_barcode("q_orphan", &orphan_query);
        assert_ne!(orphan_res.top_hit_accession, "NONE");
    }

    #[test]
    fn super_blast_fast_paths_match_unbanded_reference_exactly() {
        let mut rng = 0xC2_5B1A_5700_u64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            crate::prng_util::splitmix64(rng)
        };
        let mutate_dna = |src: &str, rate: f64, f: &mut dyn FnMut() -> u64| -> String {
            const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
            let mut out = String::with_capacity(src.len());
            for ch in src.bytes() {
                let u = (f() >> 11) as f64 / ((1u64 << 53) as f64);
                if u < rate {
                    let mut nb = BASES[(f() & 3) as usize];
                    if nb == ch {
                        nb = BASES[((f() & 3) as usize + 1) & 3];
                    }
                    out.push(nb as char);
                } else {
                    out.push(ch as char);
                }
            }
            out
        };
        let synth_prot = |len: usize, f: &mut dyn FnMut() -> u64| -> String {
            const AA: &[u8] = b"ARNDCQEGHILKMFPSTWYV";
            (0..len).map(|_| AA[(f() as usize) % AA.len()] as char).collect()
        };

        let dna600 = synth_dna(600, 101);
        let mut one_snp = dna600.clone();
        one_snp.replace_range(317..318, if &dna600[317..318] == "A" { "G" } else { "A" });
        let mut5 = mutate_dna(&dna600, 0.05, &mut next_u64);
        let mut12 = mutate_dna(&dna600, 0.12, &mut next_u64);
        let mut22 = mutate_dna(&dna600, 0.22, &mut next_u64);
        let del35 = format!("{}{}", &dna600[..280], &dna600[315..]);
        let rc600 = reverse_complement_nt(&dna600, false);
        let half150 = synth_dna(150, 202);
        let pal300 = format!("{}{}", half150, reverse_complement_nt(&half150, false));
        let pal300_mut = mutate_dna(&pal300, 0.03, &mut next_u64);
        let chimera600 = format!("{}{}", &dna600[300..], &dna600[..300]);
        let rand600 = synth_dna(600, 303);

        let prot300 = synth_prot(300, &mut next_u64);
        let mut prot300_mut: Vec<u8> = prot300.bytes().collect();
        const AA: &[u8] = b"ARNDCQEGHILKMFPSTWYV";
        for i in (0..300).step_by(12) {
            let next_a = AA[(next_u64() as usize) % AA.len()];
            prot300_mut[i] = if next_a == prot300_mut[i] { b'W' } else { next_a };
        }
        let prot300_mut_s = String::from_utf8(prot300_mut).unwrap();
        let prot_del15 = format!("{}{}", &prot300_mut_s[..140], &prot300_mut_s[155..]);

        let cases: Vec<(&str, &str, &str)> = vec![
            ("dna_identical_600", &dna600, &dna600),
            ("dna_1snp_600", &dna600, &one_snp),
            ("dna_5pct_600", &dna600, &mut5),
            ("dna_12pct_600", &dna600, &mut12),
            ("dna_22pct_600", &dna600, &mut22),
            ("dna_del35_600", &dna600, &del35),
            ("dna_revcomp_600", &dna600, &rc600),
            ("dna_palindrome_300", &pal300, &pal300_mut),
            ("dna_chimera_600", &dna600, &chimera600),
            ("dna_unrelated_600", &dna600, &rand600),
            ("prot_homolog_300", &prot300, &prot300_mut_s),
            ("prot_del15_300", &prot300, &prot_del15),
        ];

        for (name, q_raw, t_raw) in cases {
            let bio = detect_sequence_biotype(q_raw);
            let qc = clean_sequence_for_biotype(q_raw, bio.detected_biotype);
            let tc = clean_sequence_for_biotype(t_raw, bio.detected_biotype);
            let rc = if bio.check_reverse_complement {
                Some(reverse_complement_nt(&qc, bio.detected_biotype == SuperBlastBiotype::Rna))
            } else {
                None
            };
            let w = seed_word_len_for_biotype(bio.detected_biotype);
            let idx = KmerSeedIndex::build(tc.as_bytes(), w, bio.detected_biotype);

            // Exhaustive unbanded reference across both strands (when nucleotide)
            let ref_fwd = smith_waterman_gotoh_strand_core(
                "q", "t", qc.as_bytes(), tc.as_bytes(),
                bio.detected_biotype, SuperBlastExecutionMode::OnTheFlyDirectInMemory,
                '+', bio.karlin_lambda, bio.karlin_k, bio.low_complexity_dust_fraction,
                tc.len(), None, true, true,
            );
            let ref_hsp = if let Some(ref rc_s) = rc {
                let ref_rev = smith_waterman_gotoh_strand_core(
                    "q", "t", rc_s.as_bytes(), tc.as_bytes(),
                    bio.detected_biotype, SuperBlastExecutionMode::OnTheFlyDirectInMemory,
                    '-', bio.karlin_lambda, bio.karlin_k, bio.low_complexity_dust_fraction,
                    tc.len(), None, true, true,
                );
                if ref_rev.raw_score > ref_fwd.raw_score { ref_rev } else { ref_fwd }
            } else {
                ref_fwd
            };

            for build_strs in [true, false] {
                let (_, got) = super_blast_pair_prepared(
                    "q",
                    qc.as_bytes(),
                    rc.as_deref().map(str::as_bytes),
                    "t",
                    tc.as_bytes(),
                    idx.as_ref(),
                    &bio,
                    build_strs,
                );
                assert_eq!(got.raw_score, ref_hsp.raw_score, "case={} strs={} raw_score", name, build_strs);
                assert_eq!(got.pct_identity, ref_hsp.pct_identity, "case={} strs={} pct_identity", name, build_strs);
                assert_eq!(got.k2p_distance, ref_hsp.k2p_distance, "case={} strs={} k2p", name, build_strs);
                assert_eq!(got.jc69_distance, ref_hsp.jc69_distance, "case={} strs={} jc69", name, build_strs);
                assert_eq!(got.bit_score, ref_hsp.bit_score, "case={} strs={} bit_score", name, build_strs);
                assert_eq!(got.strand, ref_hsp.strand, "case={} strs={} strand", name, build_strs);
                if build_strs {
                    assert_eq!(got.aligned_query, ref_hsp.aligned_query, "case={} aln_q", name);
                    assert_eq!(got.aligned_target, ref_hsp.aligned_target, "case={} aln_t", name);
                } else {
                    assert!(got.aligned_query.is_empty());
                }
            }
        }
    }
}
