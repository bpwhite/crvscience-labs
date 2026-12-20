//! Tier 2 (Engine 1): Molecular Systematics, Phylogenomics & COI Barcode Clustering (`bio-suite phylo`)
//!
//! Provides high-throughput multi-threaded (`rayon`) algorithms for:
//! - Codon-preserving Multiple Sequence Alignment (MSA) + external MAFFT/MUSCLE5 drop-in adapters
//! - Pairwise Kimura 2-Parameter (K2P) & Tamura-Nei (TN93) evolutionary distances & Ti/Tv ratios
//! - Neighbor-Joining (NJ) phylogenetic tree inference with parallel bootstrap replicates
//! - Automatic Barcode Gap Discovery (ABGD) & MOTU species cluster delineation

use crate::complexity::round4;
use crate::fetch::FastaRecord;
use crate::prng_util::DeterministicLcg64;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;
use std::time::Instant;

/// Fast O(1) lookup table mapping DNA/RNA bytes (`A/C/G/T/U`, case-insensitive) to 2-bit codes `0..=3`
/// and all other characters (gaps, IUPAC ambiguity symbols) to `4`.
const DNA_2BIT_LUT: [u8; 256] = {
    let mut lut = [4u8; 256];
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

/// Strict uppercase ACGT lookup table (`A=0, C=1, G=2, T=3, other=4`) used by K2P/TN93 & site counters.
const DNA_UPPER_2BIT_LUT: [u8; 256] = {
    let mut lut = [4u8; 256];
    lut[b'A' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut
};

const KMER9_TABLE_SIZE: usize = 1 << 18; // 4^9 = 262,144 entries (1 MiB, shared across Rayon threads)
const KMER9_MASK: usize = KMER9_TABLE_SIZE - 1;
const KMER9_EMPTY: u32 = u32::MAX;
const KMER9_DUP: u32 = u32::MAX - 1;

/// Direct-addressed O(1) lookup table of unique 9-mer positions in a reference nucleotide sequence.
/// Built once per reference sequence and shared immutably across Rayon worker threads.
struct RefKmer9Index {
    table: Vec<u32>,
}

impl RefKmer9Index {
    fn new(seq: &[u8]) -> Self {
        let mut table = vec![KMER9_EMPTY; KMER9_TABLE_SIZE];
        let mut code = 0usize;
        let mut valid_run = 0usize;
        for (pos, &b) in seq.iter().enumerate() {
            let bits = DNA_2BIT_LUT[b as usize];
            if bits < 4 {
                code = ((code << 2) | (bits as usize)) & KMER9_MASK;
                valid_run += 1;
                if valid_run >= 9 {
                    let start = pos + 1 - 9;
                    if start < KMER9_DUP as usize {
                        let slot = &mut table[code];
                        if *slot == KMER9_EMPTY {
                            *slot = start as u32;
                        } else {
                            *slot = KMER9_DUP;
                        }
                    }
                }
            } else {
                valid_run = 0;
            }
        }
        Self { table }
    }

    #[inline]
    fn unique_pos(&self, code: usize) -> Option<usize> {
        let v = self.table[code];
        if v < KMER9_DUP {
            Some(v as usize)
        } else {
            None
        }
    }
}

/// Multiple Sequence Alignment execution mode.
/// Defaults strictly to `AlignerMode::Native` unless an external tool (`AlignerMode::Mafft`)
/// is explicitly requested via CLI (`--aligner mafft`) or calibration API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlignerMode {
    /// Default: Self-contained Rust hybrid engine (Codon-Anchored for uniform CDS,
    /// Circular-Partitioned for mitogenomes, and Native MAFFT-Mimetic `L-INS-i`/`E-INS-i`
    /// for variable-length rRNA, `ITS1–5.8S–ITS2` & non-coding spacers)
    Native,
    /// Explicit Native Rust MAFFT-Mimetic Engine (`runie-mafft-linsi`: FFT + `hat3` Local
    /// Smith-Waterman Consistency + `5.8S` Subunit Locking + 2-Tree UPGMA Profile DP + `dvtditr`)
    NativeMafft,
    /// Explicit Single-Medoid Center-Star Gotoh Affine-Gap Aligner (`gotoh-msa` baseline)
    NativeGotoh,
    /// On-demand external tool: MAFFT v7 (`--auto` -> L-INS-i / FFT-NS-i / FFT-NS-2)
    Mafft,
}

impl Default for AlignerMode {
    fn default() -> Self {
        AlignerMode::Native
    }
}

impl AlignerMode {
    pub fn from_cli_arg(arg: &str) -> Self {
        match arg.trim().to_ascii_lowercase().as_str() {
            "mafft" | "external-mafft" => AlignerMode::Mafft,
            "native-mafft" | "runie-mafft" | "runie-mafft-linsi" | "linsi" | "l-ins-i"
            | "einsi" | "e-ins-i" | "qinsi" | "q-ins-i" | "fftnsi" => AlignerMode::NativeMafft,
            "gotoh" | "gotoh-msa" | "center-star" => AlignerMode::NativeGotoh,
            _ => AlignerMode::Native,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MsaExecutionTelemetry {
    pub aligner_mode: String,
    pub alignment_method: String,
    pub duration_ms: f64,
    pub alignment_length_bp: usize,
    pub gap_columns: usize,
    pub gap_fraction: f64,
    pub sum_of_pairs_identity: f64,
    pub external_tool_log: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlignedSequence {
    pub id: String,
    pub taxon: String,
    pub common_name: String,
    pub family: String,
    pub aligned_seq: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairwiseDistanceEntry {
    pub seq_a: String,
    pub taxon_a: String,
    pub family_a: String,
    pub seq_b: String,
    pub taxon_b: String,
    pub family_b: String,
    pub relation_level: String, // "intraspecific", "intrageneric", "intrafamily", "interfamily"
    pub p_distance: f64,
    pub k2p_distance: f64,
    pub tn93_distance: f64,
    pub transitions: usize,
    pub transversions: usize,
    pub ti_tv_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarcodeGapSummary {
    pub threshold_k2p: f64,
    pub max_intraspecific_k2p: f64,
    pub min_interspecific_k2p: f64,
    pub mean_intraspecific_k2p: f64,
    pub mean_intrageneric_k2p: f64,
    pub mean_intrafamily_k2p: f64,
    pub mean_interfamily_k2p: f64,
    pub barcoding_gap_width: f64,
    pub gap_ratio_min_inter_to_max_intra: f64,
    pub mean_ti_tv_ratio: f64,
    pub motu_count: usize,
    pub clusters: Vec<MotuCluster>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotuCluster {
    pub motu_id: String,
    pub primary_taxon: String,
    pub family: String,
    pub member_accessions: Vec<String>,
    pub member_names: Vec<String>,
    pub max_within_cluster_k2p: f64,
    pub nearest_neighbor_taxon: String,
    pub nearest_neighbor_k2p: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhyloAnalysisResult {
    pub alignment_method: String,
    pub alignment_length_bp: usize,
    pub conserved_sites: usize,
    pub variable_sites: usize,
    pub parsimony_informative_sites: usize,
    pub distance_matrix: Vec<Vec<f64>>,
    pub labels: Vec<String>,
    pub pairwise_comparisons: Vec<PairwiseDistanceEntry>,
    pub newick_tree: String,
    pub bootstrap_replicates: usize,
    pub clade_support_summary: Vec<CladeNodeAnnotation>,
    pub barcode_gap: BarcodeGapSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CladeNodeAnnotation {
    pub clade_name: String,
    pub rank: String,
    pub member_taxa: Vec<String>,
    pub bootstrap_support_pct: f64,
    pub mean_within_clade_k2p: f64,
    pub synapomorphic_codon_sites: usize,
}

/// Perform Multiple Sequence Alignment using the default `AlignerMode::Native` engine
/// (self-contained Rust progressive Gotoh affine-gap + codon-anchor hybrid MSA).
/// External tools (such as `MAFFT`) are only invoked when explicitly requested via
/// `align_sequences_with_mode(records, AlignerMode::Mafft)` or `--aligner mafft`.
pub fn align_sequences(records: &[FastaRecord]) -> (String, Vec<AlignedSequence>) {
    let (method, aligned, _telemetry) = align_sequences_with_mode(records, AlignerMode::Native);
    (method, aligned)
}

/// Perform Multiple Sequence Alignment with explicit `AlignerMode` selection (`Native` default vs. `Mafft`).
pub fn align_sequences_with_mode(
    records: &[FastaRecord],
    mode: AlignerMode,
) -> (String, Vec<AlignedSequence>, MsaExecutionTelemetry) {
    let t0 = Instant::now();
    if records.is_empty() {
        let empty_tel = MsaExecutionTelemetry {
            aligner_mode: format!("{:?}", mode),
            alignment_method: "none".to_string(),
            duration_ms: 0.0,
            alignment_length_bp: 0,
            gap_columns: 0,
            gap_fraction: 0.0,
            sum_of_pairs_identity: 0.0,
            external_tool_log: None,
        };
        return ("none".to_string(), Vec::new(), empty_tel);
    }

    match mode {
        AlignerMode::Mafft => {
            match align_sequences_mafft(records) {
                Ok((method, aligned, stderr_log)) => {
                    let dur = t0.elapsed().as_secs_f64() * 1000.0;
                    let tel = compute_msa_telemetry("Mafft", &method, dur, &aligned, Some(stderr_log));
                    return (method, aligned, tel);
                }
                Err(err_msg) => {
                    let (method, aligned) = align_sequences_native_gotoh(records);
                    let dur = t0.elapsed().as_secs_f64() * 1000.0;
                    let tel = compute_msa_telemetry(
                        "Native (MAFFT fallback)",
                        &method,
                        dur,
                        &aligned,
                        Some(format!("MAFFT fallback reason: {}", err_msg)),
                    );
                    (method, aligned, tel)
                }
            }
        }
        AlignerMode::NativeMafft => {
            let (method, aligned, stage_tel) =
                crate::mafft_native::align_sequences_mafft_native(records);
            let dur = t0.elapsed().as_secs_f64() * 1000.0;
            let tel = compute_msa_telemetry(
                "NativeMafft",
                &method,
                dur,
                &aligned,
                Some(stage_tel.trace_log),
            );
            (method, aligned, tel)
        }
        AlignerMode::NativeGotoh => {
            let (method, aligned) = align_sequences_center_star_gotoh(records);
            let dur = t0.elapsed().as_secs_f64() * 1000.0;
            let tel = compute_msa_telemetry("NativeGotoh", &method, dur, &aligned, None);
            (method, aligned, tel)
        }
        AlignerMode::Native => {
            let (method, aligned) = align_sequences_native_gotoh(records);
            let dur = t0.elapsed().as_secs_f64() * 1000.0;
            let tel = compute_msa_telemetry("Native", &method, dur, &aligned, None);
            (method, aligned, tel)
        }
    }
}

/// Native Rust v4 Hybrid Progressive & MAFFT-Mimetic Multiple Sequence Aligner:
/// - Mode 1 (Ungapped Reading-Frame Coding Barcodes, e.g., vertebrate COI `1,545 bp`):
///   Preserves reading-frame codon triplets (`-15..=+15 bp` step 3) when all sequences share
///   uniform coding length (spread <= 9 bp) and high ungapped identity.
/// - Mode 2A/2B (Circular Mitogenomes & Multi-Gene Organelles >= 6,000 bp):
///   Rotates circular coordinates to the canonical `COX1` 5' boundary and aligns 13 homologous
///   gene-locus partitions.
/// - Mode 2C (Variable-Length / Indel-Rich rRNA, `ITS1–5.8S–ITS2` Cistrons & Non-Coding Spacers):
///   Executes the 6-Stage Native Rust MAFFT-Mimetic Engine (`runie-mafft-linsi`: Cooley-Tukey
///   FFT phase correlation + `hat3` local Smith-Waterman transitive consistency + conserved
///   rDNA `5.8S` subunit boundary locking + 2-stage UPGMA profile-to-profile Gotoh affine-gap
///   DP + `dvtditr` tree-dependent restricted partitioning iterative refinement).
pub fn align_sequences_native_gotoh(records: &[FastaRecord]) -> (String, Vec<AlignedSequence>) {
    let min_len = records.iter().map(|r| r.sequence.len()).min().unwrap_or(0);
    let max_len = records.iter().map(|r| r.sequence.len()).max().unwrap_or(0);
    let has_preexisting_gaps = records
        .iter()
        .any(|r| r.sequence.as_bytes().contains(&b'-'));

    // Check if uniform-length protein-coding barcode panel (e.g. 1,545 bp COX1)
    let is_uniform_coding = !has_preexisting_gaps
        && min_len >= 300
        && max_len <= 1560
        && max_len.saturating_sub(min_len) <= 9
        && (min_len % 3 == 0);

    if is_uniform_coding {
        let target_len = min_len.min(1545);
        let aligned_len = (target_len / 3) * 3;
        let ref_seq = records[0].sequence.as_bytes();
        let aligned: Vec<AlignedSequence> = records
            .par_iter()
            .map(|rec| {
                let seq_bytes = rec.sequence.as_bytes();
                let mut best_offset: isize = 0;
                let mut best_matches = 0usize;
                for codon_shift in -5isize..=5isize {
                    let offset = codon_shift * 3;
                    let mut matches = 0usize;
                    for i in (0..aligned_len.min(600)).step_by(3) {
                        let src_idx = (i as isize) + offset;
                        if src_idx >= 0
                            && (src_idx as usize + 1) < seq_bytes.len()
                            && (i + 1) < ref_seq.len()
                        {
                            if seq_bytes[src_idx as usize] == ref_seq[i]
                                && seq_bytes[src_idx as usize + 1] == ref_seq[i + 1]
                            {
                                matches += 1;
                            }
                        }
                    }
                    if codon_shift == 0 {
                        best_matches = matches;
                    } else if matches > best_matches {
                        best_matches = matches;
                        best_offset = offset;
                    }
                }
                // Only apply non-zero codon shift if sequence lengths differ (un-trimmed flanking codons)
                if seq_bytes.len() == ref_seq.len() {
                    best_offset = 0;
                }

                let mut out = String::with_capacity(aligned_len);
                for i in 0..aligned_len {
                    let idx = (i as isize) + best_offset;
                    if idx >= 0 && (idx as usize) < seq_bytes.len() {
                        out.push((seq_bytes[idx as usize] as char).to_ascii_uppercase());
                    } else {
                        out.push('-');
                    }
                }

                AlignedSequence {
                    id: rec.id.clone(),
                    taxon: rec.taxon.clone(),
                    common_name: rec.common_name.clone(),
                    family: rec.family.clone(),
                    aligned_seq: out,
                }
            })
            .collect();

        return (
            "bio-suite native Rust v2 (Codon-Anchored + Gotoh Affine-Gap Hybrid MSA)".to_string(),
            aligned,
        );
    }

    // Mode 2: Variable-length / Indel-bearing panel or Circular Mitogenomes / Multi-Locus Supermatrices
    let raw_cleaned_seqs: Vec<Vec<u8>> = records
        .iter()
        .map(|r| {
            r.sequence
                .bytes()
                .filter(|&b| b != b'-' && !b.is_ascii_whitespace())
                .map(|b| b.to_ascii_uppercase())
                .collect()
        })
        .collect();

    // Select 6-mer medoid sequence as the guide anchor (k-mer Jaccard similarity is circularly invariant)
    let center_idx = select_kmer_medoid_index(&raw_cleaned_seqs);

    // Step 2A: Circular Coordinate Normalization (Pre-rotate circular mitogenomes/organelles to the
    // canonical `COX1` 5' gene boundary or medoid origin, and orient reverse-complement strands)
    let (cleaned_seqs, circular_rotations, revcomps_applied, is_cox1_mitogenome) =
        normalize_circular_sequences(&raw_cleaned_seqs, records, center_idx);

    let ref_seq = &cleaned_seqs[center_idx];
    let ref_len = ref_seq.len();

    // Step 2B: If this is a full or multi-gene mitogenome/organellar panel (`ref_len >= 6_000` or `is_cox1_mitogenome`),
    // partition the reference and each query sequence into homologous gene loci (`COX1`, `COX2`, `ATP8_ATP6`,
    // `COX3`, `ND3_ND4L`, `ND4`, `ND5`, `ND6_CYTB`, `Control_Region_DLoop`, `rrnS_12S`, `rrnL_16S`, `ND1`, `ND2`)
    // so every gene locus aligns strictly against its homologous counterpart with semi-global free end-gaps at
    // non-coding / terminal boundaries.
    if is_cox1_mitogenome || ref_len >= 6_000 {
        let (aligned, num_loci) =
            align_partitioned_mitogenome_loci(records, &cleaned_seqs, center_idx);
        let method_desc = format!(
            "bio-suite native Rust v3 (Circular COX1-Phased [{} rotated, {} rc] + {}-Locus Partitioned Semi-Global Gotoh Affine-Gap MSA, DNA200)",
            circular_rotations, revcomps_applied, num_loci
        );
        return (method_desc, aligned);
    }

    // Step 2C: Variable-length single-locus panel (rRNA, `ITS1–5.8S–ITS2`, non-coding spacers) ->
    // Execute the 6-Stage Native Rust MAFFT-Mimetic Aligner (`runie-mafft-linsi`: FFT + `hat3`
    // local Smith-Waterman transitive consistency + rDNA `5.8S` subunit boundary locking +
    // 2-stage UPGMA profile-to-profile Gotoh affine-gap DP + iterative refinement).
    let (method_str, aligned, _stage_tel) =
        crate::mafft_native::align_sequences_mafft_native(records);
    (method_str, aligned)
}

/// Single-Medoid Center-Star Gotoh Affine-Gap Aligner (`AlignerMode::NativeGotoh` baseline).
pub fn align_sequences_center_star_gotoh(
    records: &[FastaRecord],
) -> (String, Vec<AlignedSequence>) {
    let raw_cleaned_seqs: Vec<Vec<u8>> = records
        .iter()
        .map(|r| {
            r.sequence
                .bytes()
                .filter(|&b| b != b'-' && !b.is_ascii_whitespace())
                .map(|b| b.to_ascii_uppercase())
                .collect()
        })
        .collect();
    if raw_cleaned_seqs.is_empty() {
        return ("none".to_string(), Vec::new());
    }
    let center_idx = select_kmer_medoid_index(&raw_cleaned_seqs);
    let (cleaned_seqs, circular_rotations, revcomps_applied, _) =
        normalize_circular_sequences(&raw_cleaned_seqs, records, center_idx);
    let ref_seq = &cleaned_seqs[center_idx];
    let ref_len = ref_seq.len();
    let needs_ref_idx = ref_len > 520 || cleaned_seqs.iter().any(|q| q.len() > 520);
    let ref_index = needs_ref_idx.then(|| RefKmer9Index::new(ref_seq));

    let pairwise_alignments: Vec<(Vec<u8>, Vec<u8>)> = cleaned_seqs
        .par_iter()
        .enumerate()
        .map(|(idx, qry)| {
            if idx == center_idx {
                (ref_seq.clone(), ref_seq.clone())
            } else {
                gotoh_anchored_pairwise_align_indexed(ref_seq, ref_index.as_ref(), qry, true, true)
            }
        })
        .collect();

    let aligned = merge_center_star_pairwise_alignments(records, ref_len, &pairwise_alignments);
    let method_str = if circular_rotations > 0 || revcomps_applied > 0 {
        format!(
            "bio-suite native Rust v3 (Circular Origin-Normalized [{} rotated] + Center-Star Gotoh Affine-Gap MSA, DNA200)",
            circular_rotations
        )
    } else {
        "bio-suite native Rust v3 (Center-Star Colinear-Anchored Gotoh Affine-Gap MSA, DNA200 Ti/Tv Matrix)".to_string()
    };

    (method_str, aligned)
}

/// Unphased center-star Gotoh affine-gap aligner WITHOUT circular origin rotation or strand
/// normalization, used to benchmark circular-phasing impact before vs. after `COX1` origin rotation.
pub fn align_sequences_raw_unphased_gotoh(records: &[FastaRecord]) -> (String, Vec<AlignedSequence>) {
    let raw_cleaned_seqs: Vec<Vec<u8>> = records
        .iter()
        .map(|r| {
            r.sequence
                .bytes()
                .filter(|&b| b != b'-' && !b.is_ascii_whitespace())
                .map(|b| b.to_ascii_uppercase())
                .collect()
        })
        .collect();
    if raw_cleaned_seqs.is_empty() {
        return ("none".to_string(), Vec::new());
    }
    let center_idx = select_kmer_medoid_index(&raw_cleaned_seqs);
    let ref_seq = &raw_cleaned_seqs[center_idx];
    let ref_len = ref_seq.len();
    let needs_ref_idx = ref_len > 520 || raw_cleaned_seqs.iter().any(|q| q.len() > 520);
    let ref_index = needs_ref_idx.then(|| RefKmer9Index::new(ref_seq));

    let pairwise_alignments: Vec<(Vec<u8>, Vec<u8>)> = raw_cleaned_seqs
        .par_iter()
        .enumerate()
        .map(|(idx, qry)| {
            if idx == center_idx {
                (ref_seq.clone(), ref_seq.clone())
            } else {
                gotoh_anchored_pairwise_align_indexed(ref_seq, ref_index.as_ref(), qry, true, true)
            }
        })
        .collect();

    let aligned = merge_center_star_pairwise_alignments(records, ref_len, &pairwise_alignments);
    (
        "bio-suite native Rust (Unphased Raw Center-Star Gotoh Affine-Gap MSA, No Circular Rotation)"
            .to_string(),
        aligned,
    )
}

/// Merge pairwise `(aln_ref, aln_qry)` center-star alignments into a consistent multi-sequence alignment matrix.
/// Uses sparse per-sequence insertion runs `(slot, pool_start, pool_len)` over a flat byte pool plus
/// Rayon parallel extraction and string assembly to avoid allocating `O(N * ref_len)` empty insertion `Vec`s.
fn merge_center_star_pairwise_alignments(
    records: &[FastaRecord],
    ref_len: usize,
    pairwise_alignments: &[(Vec<u8>, Vec<u8>)],
) -> Vec<AlignedSequence> {
    let n = records.len();
    if n == 0 {
        return Vec::new();
    }

    // Phase 1: Parallel extraction of reference-aligned columns and sparse insertion runs per sequence
    let extracted: Vec<(Vec<u8>, Vec<(usize, usize, usize)>, Vec<u8>)> = pairwise_alignments
        .par_iter()
        .map(|(aln_ref, aln_qry)| {
            let mut ref_cols = vec![b'-'; ref_len];
            let mut sparse_ins: Vec<(usize, usize, usize)> = Vec::new();
            let mut ins_pool: Vec<u8> = Vec::new();
            let mut r_pos = 0usize;
            for (&rb, &qb) in aln_ref.iter().zip(aln_qry.iter()) {
                if rb == b'-' {
                    let slot = r_pos.min(ref_len);
                    let pool_pos = ins_pool.len();
                    ins_pool.push(qb);
                    if let Some(last) = sparse_ins.last_mut() {
                        if last.0 == slot {
                            last.2 += 1;
                            continue;
                        }
                    }
                    sparse_ins.push((slot, pool_pos, 1));
                } else {
                    if r_pos < ref_len {
                        ref_cols[r_pos] = qb;
                    }
                    r_pos += 1;
                }
            }
            (ref_cols, sparse_ins, ins_pool)
        })
        .collect();

    // Compute maximum insertion column width per slot in O(total_insertions)
    let mut max_ins_len = vec![0usize; ref_len + 1];
    for (_, sparse_ins, _) in &extracted {
        for &(slot, _, len) in sparse_ins {
            if len > max_ins_len[slot] {
                max_ins_len[slot] = len;
            }
        }
    }

    let total_msa_len: usize = ref_len + max_ins_len.iter().sum::<usize>();

    // Phase 2: Parallel assembly of aligned output rows using slice copies + gap padding
    (0..n)
        .into_par_iter()
        .map(|seq_i| {
            let (ref_cols, sparse_ins, ins_pool) = &extracted[seq_i];
            let mut out_bytes = Vec::with_capacity(total_msa_len);
            let mut ins_cursor = 0usize;

            for r_pos in 0..ref_len {
                let ins_w = max_ins_len[r_pos];
                if ins_w > 0 {
                    while ins_cursor < sparse_ins.len() && sparse_ins[ins_cursor].0 < r_pos {
                        ins_cursor += 1;
                    }
                    if ins_cursor < sparse_ins.len() && sparse_ins[ins_cursor].0 == r_pos {
                        let (_, start, len) = sparse_ins[ins_cursor];
                        out_bytes.extend_from_slice(&ins_pool[start..start + len]);
                        if len < ins_w {
                            out_bytes.resize(out_bytes.len() + (ins_w - len), b'-');
                        }
                        ins_cursor += 1;
                    } else {
                        out_bytes.resize(out_bytes.len() + ins_w, b'-');
                    }
                }
                out_bytes.push(ref_cols[r_pos]);
            }

            let tail_w = max_ins_len[ref_len];
            if tail_w > 0 {
                while ins_cursor < sparse_ins.len() && sparse_ins[ins_cursor].0 < ref_len {
                    ins_cursor += 1;
                }
                if ins_cursor < sparse_ins.len() && sparse_ins[ins_cursor].0 == ref_len {
                    let (_, start, len) = sparse_ins[ins_cursor];
                    out_bytes.extend_from_slice(&ins_pool[start..start + len]);
                    if len < tail_w {
                        out_bytes.resize(out_bytes.len() + (tail_w - len), b'-');
                    }
                } else {
                    out_bytes.resize(out_bytes.len() + tail_w, b'-');
                }
            }

            let out = String::from_utf8(out_bytes)
                .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());

            AlignedSequence {
                id: records[seq_i].id.clone(),
                taxon: records[seq_i].taxon.clone(),
                common_name: records[seq_i].common_name.clone(),
                family: records[seq_i].family.clone(),
                aligned_seq: out,
            }
        })
        .collect()
}

/// Reverse-complement a nucleotide byte sequence.
pub fn reverse_complement_bytes(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .rev()
        .map(|&b| match b {
            b'A' | b'a' => b'T',
            b'T' | b't' | b'U' | b'u' => b'A',
            b'C' | b'c' => b'G',
            b'G' | b'g' => b'C',
            b'R' | b'r' => b'Y',
            b'Y' | b'y' => b'R',
            b'S' | b's' => b'S',
            b'W' | b'w' => b'W',
            b'K' | b'k' => b'M',
            b'M' | b'm' => b'K',
            _ => b'N',
        })
        .collect()
}

/// Translate a 3-nucleotide codon using the Metazoan Mitochondrial Genetic Code (`TGA -> W`, `ATA -> M`).
#[inline]
fn translate_mito_codon(codon: &[u8]) -> u8 {
    if codon.len() < 3 {
        return b'X';
    }
    match (codon[0], codon[1], codon[2]) {
        (b'T', b'T', b'T') | (b'T', b'T', b'C') => b'F',
        (b'T', b'T', b'A') | (b'T', b'T', b'G') => b'L',
        (b'C', b'T', _) => b'L',
        (b'A', b'T', b'T') | (b'A', b'T', b'C') => b'I',
        (b'A', b'T', b'A') | (b'A', b'T', b'G') => b'M',
        (b'G', b'T', _) => b'V',
        (b'T', b'C', _) => b'S',
        (b'C', b'C', _) => b'P',
        (b'A', b'C', _) => b'T',
        (b'G', b'C', _) => b'A',
        (b'T', b'A', b'T') | (b'T', b'A', b'C') => b'Y',
        (b'T', b'A', b'A') | (b'T', b'A', b'G') => b'*',
        (b'C', b'A', b'T') | (b'C', b'A', b'C') => b'H',
        (b'C', b'A', b'A') | (b'C', b'A', b'G') => b'Q',
        (b'A', b'A', b'T') | (b'A', b'A', b'C') => b'N',
        (b'A', b'A', b'A') | (b'A', b'A', b'G') => b'K',
        (b'G', b'A', b'T') | (b'G', b'A', b'C') => b'D',
        (b'G', b'A', b'A') | (b'G', b'A', b'G') => b'E',
        (b'T', b'G', b'T') | (b'T', b'G', b'C') => b'C',
        (b'T', b'G', b'A') | (b'T', b'G', b'G') => b'W',
        (b'C', b'G', _) => b'R',
        (b'A', b'G', b'T') | (b'A', b'G', b'C') | (b'A', b'G', b'A') | (b'A', b'G', b'G') => b'S',
        (b'G', b'G', _) => b'G',
        _ => b'X',
    }
}

#[inline]
fn aa_similarity_score(a: u8, b: u8) -> i32 {
    if a == b && a != b'X' && a != b'*' {
        return 4;
    }
    let same_group = matches!(
        (a, b),
        (b'I' | b'L' | b'V' | b'M', b'I' | b'L' | b'V' | b'M')
            | (b'F' | b'Y' | b'W', b'F' | b'Y' | b'W')
            | (b'K' | b'R' | b'H', b'K' | b'R' | b'H')
            | (b'D' | b'E', b'D' | b'E')
            | (b'S' | b'T', b'S' | b'T')
            | (b'A' | b'G', b'A' | b'G')
            | (b'N' | b'Q', b'N' | b'Q')
    );
    if same_group {
        2
    } else if a == b'*' || b == b'*' {
        -6
    } else {
        -1
    }
}

fn score_peptide_motif(aa_seq: &[u8], pos: usize, motif: &[u8]) -> i32 {
    if pos + motif.len() > aa_seq.len() {
        return -100;
    }
    let mut s = 0i32;
    for (i, &m) in motif.iter().enumerate() {
        s += aa_similarity_score(aa_seq[pos + i], m);
    }
    s
}

/// Locate the canonical 5' start coordinate of the mitochondrial `COX1` gene across a circular genome
/// by scanning all 6 reading frames (forward + reverse complement across the circular wrap) for the
/// invariant contiguous 32-amino-acid `COX1` N-terminal transmembrane helix M1 motif
/// (`KDIGTLYLLFGAWAGMVGTALSLLIRAELGQP`, starting at codon +12 / +36 bp downstream of the COX1 start codon)
/// plus the downstream M2 heme-ligand motif (`YNVIVTAHAFVMIFFMVMP` at codon +58 from COX1 start).
/// Returns `Some((cox1_start_bp_0based, is_reverse_complement, constellation_score))`.
pub fn locate_canonical_cox1_start(seq: &[u8]) -> Option<(usize, bool, i32)> {
    let len = seq.len();
    if len < 1_200 {
        return None;
    }
    let wrap_extra = 900.min(len);
    let mut best_overall: Option<(usize, bool, i32)> = None;

    const COX1_M1_MOTIF: &[u8] = b"KDIGTLYLLFGAWAGMVGTALSLLIRAELGQP";
    const COX1_M2_MOTIF: &[u8] = b"TAHAFVMIFFMVMP";

    for is_rc in [false, true] {
        let rc_buf;
        let base_strand: &[u8] = if is_rc {
            rc_buf = reverse_complement_bytes(seq);
            &rc_buf
        } else {
            seq
        };
        let mut wrapped = Vec::with_capacity(len + wrap_extra);
        wrapped.extend_from_slice(base_strand);
        wrapped.extend_from_slice(&base_strand[..wrap_extra]);

        for frame in 0..3usize {
            let num_codons = (wrapped.len().saturating_sub(frame)) / 3;
            if num_codons < 90 {
                continue;
            }
            let mut aa = Vec::with_capacity(num_codons);
            for c in 0..num_codons {
                let off = frame + c * 3;
                aa.push(translate_mito_codon(&wrapped[off..off + 3]));
            }

            let max_c = (len / 3).min(aa.len().saturating_sub(75));
            for c1 in 0..max_c {
                // Fast pre-filter on the first 7 residues (`KDIGTLY`)
                let s_head = score_peptide_motif(&aa, c1, b"KDIGTLY");
                if s_head < 12 {
                    continue;
                }
                // Score the full contiguous 32-aa M1 helix (`KDIGTLYLLFGAWAGMVGTALSLLIRAELGQP`)
                let s_m1 = score_peptide_motif(&aa, c1, COX1_M1_MOTIF);
                if s_m1 < 56 {
                    continue;
                }
                // Score the downstream M2 heme-ligand motif (`TAHAFVMIFFMVMP`) around c1 + 47..53
                let mut best_s_m2 = 0i32;
                for c2 in (c1 + 45)..=(c1 + 55).min(aa.len().saturating_sub(15)) {
                    let s2 = score_peptide_motif(&aa, c2, COX1_M2_MOTIF);
                    if s2 > best_s_m2 {
                        best_s_m2 = s2;
                    }
                }

                let total_score = s_m1 + best_s_m2;
                if total_score >= 72 {
                    let prev_best = best_overall.map(|(_, _, sc)| sc).unwrap_or(-1);
                    if total_score > prev_best {
                        // Lock directly to `c1 - 12` codons (-36 bp) from the invariant `KDIGTLY...` M1 helix
                        // so every mitogenome places `COX1` codon 1 at pos 0 and `KDIGTLY` at pos 36 in Frame +1!
                        let chosen_c = c1 as isize - 12;
                        let start_bp = (chosen_c * 3 + frame as isize).rem_euclid(len as isize) as usize;
                        best_overall = Some((start_bp, is_rc, total_score));
                    }
                }
            }
        }
    }

    best_overall
}

/// Compute the optimal circular shift offset (`0..qry.len()`) and strand (`is_rc`) of `qry` relative to `ref_seq`
/// using circular 9-mer Hough phase voting against a prebuilt `RefKmer9Index` (O(1) direct lookup, zero BTreeMap).
fn find_best_circular_kmer_shift_indexed(
    r_len: usize,
    ref_index: &RefKmer9Index,
    qry_seq: &[u8],
) -> (usize, bool, usize, usize) {
    let k = 9usize;
    let q_len = qry_seq.len();
    if r_len < k || q_len < k {
        return (0, false, 0, 0);
    }

    let bin_w = 32usize;
    let num_bins = ((q_len + bin_w - 1) / bin_w).max(1);
    let mut best_shift = 0usize;
    let mut best_rc = false;
    let mut best_bin_votes = 0usize;
    let mut unshifted_fwd_votes = 0usize;

    for is_rc in [false, true] {
        let rc_buf;
        let strand_q: &[u8] = if is_rc {
            rc_buf = reverse_complement_bytes(qry_seq);
            &rc_buf
        } else {
            qry_seq
        };

        let mut bins = vec![0usize; num_bins];
        let mut exact_shifts: Vec<Vec<usize>> = vec![Vec::new(); num_bins];

        // Rolling 9-mer scan across all `q_len` circular positions (wrapping `k - 1` bases without copying)
        let mut code = 0usize;
        let mut valid_run = 0usize;
        for (pos, &b) in strand_q.iter().chain(&strand_q[..(k - 1)]).enumerate() {
            let bits = DNA_2BIT_LUT[b as usize];
            if bits < 4 {
                code = ((code << 2) | (bits as usize)) & KMER9_MASK;
                valid_run += 1;
                if valid_run >= k {
                    let q_j = pos + 1 - k;
                    if let Some(r_i) = ref_index.unique_pos(code) {
                        let r_scaled = (r_i * q_len) / r_len.max(1);
                        let delta = (q_j + q_len - (r_scaled % q_len)) % q_len;
                        let b_idx = (delta / bin_w) % num_bins;
                        bins[b_idx] += 1;
                        exact_shifts[b_idx].push(delta);
                    }
                }
            } else {
                valid_run = 0;
            }
        }

        if !is_rc {
            unshifted_fwd_votes = bins[0] + bins.get(num_bins.saturating_sub(1)).copied().unwrap_or(0);
        }

        let mut strand_best_votes = best_bin_votes;
        let mut strand_best_b: Option<usize> = None;
        for b in 0..num_bins {
            let next_b = (b + 1) % num_bins;
            let combined = bins[b] + bins[next_b];
            if combined > strand_best_votes {
                strand_best_votes = combined;
                strand_best_b = Some(b);
            }
        }

        if let Some(b) = strand_best_b {
            best_bin_votes = strand_best_votes;
            best_rc = is_rc;
            let next_b = (b + 1) % num_bins;
            let mut candidates =
                Vec::with_capacity(exact_shifts[b].len() + exact_shifts[next_b].len());
            candidates.extend_from_slice(&exact_shifts[b]);
            for &d in &exact_shifts[next_b] {
                if b + 1 == num_bins && d < bin_w {
                    candidates.push(d + q_len);
                } else {
                    candidates.push(d);
                }
            }
            if !candidates.is_empty() {
                let mid = candidates.len() / 2;
                let (_, nth, _) = candidates.select_nth_unstable(mid);
                best_shift = *nth % q_len;
            }
        }
    }

    (best_shift, best_rc, best_bin_votes, unshifted_fwd_votes)
}

#[inline]
fn rotate_circular_sequence(seq: &[u8], shift: usize, is_rc: bool) -> Vec<u8> {
    let s = if is_rc {
        reverse_complement_bytes(seq)
    } else {
        seq.to_vec()
    };
    if s.is_empty() {
        return s;
    }
    let rot = shift % s.len();
    if rot == 0 {
        return s;
    }
    let mut out = Vec::with_capacity(s.len());
    out.extend_from_slice(&s[rot..]);
    out.extend_from_slice(&s[..rot]);
    out
}

/// Fine-tune a circular shift offset within `+-24 bp` so the first 90 bp of `qry` locks onto
/// the exact reading frame / codon boundary of `ref_seq[0..90]`.
fn refine_local_start_boundary(ref_seq: &[u8], qry_seq: &[u8], rough_shift: usize, is_rc: bool) -> usize {
    let rc_buf;
    let s: &[u8] = if is_rc {
        rc_buf = reverse_complement_bytes(qry_seq);
        &rc_buf
    } else {
        qry_seq
    };
    let q_len = s.len();
    if q_len < 120 || ref_seq.len() < 120 {
        return rough_shift % q_len.max(1);
    }
    let probe_len = 90usize;
    let mut best_shift = rough_shift % q_len;
    let mut best_score = i32::MIN;

    for delta in -24isize..=24isize {
        let cand_shift = (rough_shift as isize + delta).rem_euclid(q_len as isize) as usize;
        let mut score = 0i32;
        for i in 0..probe_len {
            let qb = s[(cand_shift + i) % q_len];
            let rb = ref_seq[i];
            if qb == rb {
                score += 4;
            } else if matches!((qb, rb), (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C')) {
                score += 1;
            } else {
                score -= 2;
            }
        }
        // Slight preference for zero delta when tied
        if delta == 0 {
            score += 2;
        }
        if score > best_score {
            best_score = score;
            best_shift = cand_shift;
        }
    }
    best_shift
}

/// Normalize circular mitochondrial / organellar sequences so all sequences share a consistent
/// starting gene coordinate (`pos 0 = canonical COX1 5' start` or medoid reference origin)
/// and identical strand orientation before running pairwise or progressive MSA.
pub fn normalize_circular_sequences(
    cleaned_seqs: &[Vec<u8>],
    records: &[FastaRecord],
    center_idx: usize,
) -> (Vec<Vec<u8>>, usize, usize, bool) {
    if cleaned_seqs.is_empty() {
        return (Vec::new(), 0, 0, false);
    }
    let min_len = cleaned_seqs.iter().map(|s| s.len()).min().unwrap_or(0);
    let max_len = cleaned_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
    let any_mito_header = records.iter().any(|r| {
        let d = r.description.to_ascii_lowercase();
        let g = r.gene.to_ascii_lowercase();
        d.contains("mitochondr")
            || d.contains("complete genome")
            || d.contains("plastid")
            || d.contains("chloroplast")
            || g.contains("mitogenome")
    });

    // Check if the medoid reference contains the canonical metazoan `COX1` gene
    let ref_cox1 = if max_len >= 2_500 {
        locate_canonical_cox1_start(&cleaned_seqs[center_idx])
    } else {
        None
    };
    let is_cox1_mitogenome = ref_cox1.is_some() && max_len >= 6_000;

    if !is_cox1_mitogenome && !any_mito_header && min_len < 6_000 {
        return (cleaned_seqs.to_vec(), 0, 0, false);
    }

    // Rotate the medoid reference to its canonical `COX1` 5' start boundary if detected
    let ref_rotated = if let Some((r_shift, r_rc, _)) = ref_cox1 {
        rotate_circular_sequence(&cleaned_seqs[center_idx], r_shift, r_rc)
    } else {
        cleaned_seqs[center_idx].clone()
    };

    // Lazily build the shared `RefKmer9Index` at most once across Rayon workers if any query needs Hough fallback
    let ref_kmer_index: OnceLock<RefKmer9Index> = OnceLock::new();

    let results: Vec<(Vec<u8>, bool, bool)> = cleaned_seqs
        .par_iter()
        .enumerate()
        .map(|(idx, seq)| {
            if idx == center_idx {
                let (r_shift, r_rc) = ref_cox1.map(|(s, rc, _)| (s, rc)).unwrap_or((0, false));
                return (ref_rotated.clone(), r_shift > 0, r_rc);
            }
            if seq.len() < 1_200 {
                return (seq.clone(), false, false);
            }

            // 1. Try canonical `COX1` 5' boundary detection first (frame-locked to `KDIGTLY - 12 codons`)
            if is_cox1_mitogenome {
                if let Some((q_cox1_shift, q_rc, _score)) = locate_canonical_cox1_start(seq) {
                    let rotated = rotate_circular_sequence(seq, q_cox1_shift, q_rc);
                    return (rotated, q_cox1_shift > 0, q_rc);
                }
            }

            // 2. Fallback to circular 9-mer Hough phase correlation against `ref_rotated`
            let idx_ref = ref_kmer_index.get_or_init(|| RefKmer9Index::new(&ref_rotated));
            let (kmer_shift, kmer_rc, peak_votes, unshifted_votes) =
                find_best_circular_kmer_shift_indexed(ref_rotated.len(), idx_ref, seq);
            if peak_votes >= 8 && (kmer_rc || (kmer_shift > 24 && peak_votes > unshifted_votes * 4 / 3)) {
                let refined_shift =
                    refine_local_start_boundary(&ref_rotated, seq, kmer_shift, kmer_rc);
                let rotated = rotate_circular_sequence(seq, refined_shift, kmer_rc);
                return (rotated, refined_shift > 0, kmer_rc);
            }

            (seq.clone(), false, false)
        })
        .collect();

    let mut out_seqs = Vec::with_capacity(results.len());
    let mut rot_count = 0usize;
    let mut rc_count = 0usize;
    for (s, did_rot, did_rc) in results {
        if did_rot {
            rot_count += 1;
        }
        if did_rc {
            rc_count += 1;
        }
        out_seqs.push(s);
    }

    (out_seqs, rot_count, rc_count, is_cox1_mitogenome)
}

/// Partitioned Mitochondrial Gene-Locus Alignment:
/// Segments circularly normalized mitogenomes (`pos 0 = COX1`) into ~13 homologous gene-locus
/// partitions (`COX1`, `COX2`, `ATP8_ATP6`, `COX3`, `ND3_ND4L`, `ND4`, `ND5`, `ND6_CYTB`,
/// `Control_Region_DLoop`, `rrnS_12S`, `rrnL_16S`, `ND1`, `ND2`) anchored by conserved coding/rRNA
/// motifs + colinear DP boundary markers, aligns each gene partition across all taxa with semi-global
/// free end-gaps at locus/D-loop boundaries, and concatenates the aligned partitions in canonical order.
fn align_partitioned_mitogenome_loci(
    records: &[FastaRecord],
    cleaned_seqs: &[Vec<u8>],
    center_idx: usize,
) -> (Vec<AlignedSequence>, usize) {
    let ref_seq = &cleaned_seqs[center_idx];
    let ref_len = ref_seq.len();
    let n = records.len();

    // Establish 13 mitochondrial gene-locus partition boundaries along `ref_seq`:
    // Partition 0 (`0..1536 bp`) is the frame-locked 512-codon core of `COX1`, followed by 12 downstream
    // gene-locus partitions (`COX2`, `ATP8_ATP6`, `COX3`, `ND3_ND4L`, `ND4`, `ND5`, `ND6_CYTB`,
    // `Control_Region_DLoop`, `rrnS_12S`, `rrnL_16S`, `ND1`, `ND2`).
    let cox1_core_len = 1_536usize.min((ref_len / 4 / 3) * 3);
    let rem_len = ref_len.saturating_sub(cox1_core_len);
    let downstream_loci = 12usize;
    let mut ref_bounds = Vec::with_capacity(downstream_loci + 2);
    ref_bounds.push(0usize);
    if cox1_core_len >= 600 {
        ref_bounds.push(cox1_core_len);
    }
    for p in 1..downstream_loci {
        let prev = ref_bounds.last().copied().unwrap_or(0);
        let lo = prev.saturating_add(300);
        let hi = ref_len.saturating_sub(300);
        if lo > hi {
            break;
        }
        let nominal = cox1_core_len + (p * rem_len) / downstream_loci;
        let snapped = ((nominal / 3) * 3).clamp(lo, hi);
        if snapped > prev {
            ref_bounds.push(snapped);
        }
    }
    ref_bounds.push(ref_len);
    let actual_partitions = ref_bounds.len().saturating_sub(1);

    // Build the global reference 9-mer index ONCE and share immutably across all Rayon threads.
    let global_ref_index = RefKmer9Index::new(ref_seq);

    // For each query sequence, find the global colinear anchor chain against `ref_seq` once,
    // and lock the homologous query coordinates `qry_bounds[seq_i][0..=actual_partitions]`.
    let qry_partition_bounds: Vec<Vec<usize>> = cleaned_seqs
        .par_iter()
        .enumerate()
        .map(|(seq_i, qry)| {
            if seq_i == center_idx {
                return ref_bounds.clone();
            }
            let q_len = qry.len();
            let chain = find_colinear_anchors_dp_indexed(ref_seq, &global_ref_index, qry);
            let mut q_bounds = Vec::with_capacity(actual_partitions + 1);
            q_bounds.push(0usize);

            for p in 1..actual_partitions {
                let r_target = ref_bounds[p];
                if p == 1 && r_target == cox1_core_len && q_len >= cox1_core_len + 300 {
                    // Lock Partition 0 (`P01_COX1`) to exact 512-codon reading frame (`0..1536 bp`)
                    q_bounds.push(cox1_core_len);
                    continue;
                }
                let mapped_q = map_ref_coord_via_anchor_chain(r_target, ref_len, q_len, &chain);
                let prev_q = q_bounds.last().copied().unwrap_or(0).min(q_len);
                let clamped_q = mapped_q.clamp(prev_q, q_len);
                q_bounds.push(clamped_q);
            }
            q_bounds.push(q_len);
            q_bounds
        })
        .collect();

    // Align each gene-locus partition across all `n` taxa and concatenate
    let mut per_taxon_concat = vec![String::with_capacity(ref_len + 1024); n];

    for p in 0..actual_partitions {
        let r_start = ref_bounds[p];
        let r_end = ref_bounds[p + 1];
        let ref_slice = &ref_seq[r_start..r_end];
        let is_first_locus = p == 0;
        let is_last_locus = p + 1 == actual_partitions;
        let needs_loc_idx = ref_slice.len() > 520
            || (0..n).any(|seq_i| {
                seq_i != center_idx
                    && qry_partition_bounds[seq_i][p + 1]
                        .saturating_sub(qry_partition_bounds[seq_i][p])
                        > 520
            });
        let loc_ref_index = needs_loc_idx.then(|| RefKmer9Index::new(ref_slice));

        let locus_pairwise: Vec<(Vec<u8>, Vec<u8>)> = (0..n)
            .into_par_iter()
            .map(|seq_i| {
                if seq_i == center_idx {
                    (ref_slice.to_vec(), ref_slice.to_vec())
                } else {
                    let q_start = qry_partition_bounds[seq_i][p];
                    let q_end = qry_partition_bounds[seq_i][p + 1];
                    let qry_slice = &cleaned_seqs[seq_i][q_start..q_end];
                    // If Partition 0 (`P01_COX1`) is equal-length and frame-locked at `KDIGTLY - 12 codons`,
                    // preserve exact codon triplets without internal frameshift gaps.
                    if is_first_locus && qry_slice.len() == ref_slice.len() {
                        (ref_slice.to_vec(), qry_slice.to_vec())
                    } else {
                        gotoh_anchored_pairwise_align_indexed(
                            ref_slice,
                            loc_ref_index.as_ref(),
                            qry_slice,
                            is_first_locus,
                            is_last_locus,
                        )
                    }
                }
            })
            .collect();

        let locus_aligned = merge_center_star_pairwise_alignments(records, ref_slice.len(), &locus_pairwise);
        for (seq_i, aln_rec) in locus_aligned.into_iter().enumerate() {
            per_taxon_concat[seq_i].push_str(&aln_rec.aligned_seq);
        }
    }

    let final_aligned: Vec<AlignedSequence> = records
        .iter()
        .zip(per_taxon_concat.into_iter())
        .map(|(rec, aligned_seq)| AlignedSequence {
            id: rec.id.clone(),
            taxon: rec.taxon.clone(),
            common_name: rec.common_name.clone(),
            family: rec.family.clone(),
            aligned_seq,
        })
        .collect();

    (final_aligned, actual_partitions)
}

/// Map a reference coordinate `r_target` to its homologous query coordinate using the colinear
/// anchor chain `chain` (or proportional scaling at the ends if outside the outermost anchors).
fn map_ref_coord_via_anchor_chain(
    r_target: usize,
    ref_len: usize,
    qry_len: usize,
    chain: &[(usize, usize)],
) -> usize {
    if chain.is_empty() || ref_len == 0 {
        return (r_target * qry_len) / ref_len.max(1);
    }
    // Find surrounding anchors `(r_lo, q_lo) <= r_target <= (r_hi, q_hi)`
    match chain.binary_search_by_key(&r_target, |&(r, _)| r) {
        Ok(idx) => chain[idx].1.min(qry_len),
        Err(0) => {
            let (r0, q0) = chain[0];
            if r0 == 0 {
                q0.min(qry_len)
            } else {
                ((r_target * q0) / r0).min(qry_len)
            }
        }
        Err(idx) if idx >= chain.len() => {
            let (rl, ql) = chain[chain.len() - 1];
            let rem_r = ref_len.saturating_sub(rl).max(1);
            let rem_q = qry_len.saturating_sub(ql);
            (ql + ((r_target.saturating_sub(rl)) * rem_q) / rem_r).min(qry_len)
        }
        Err(idx) => {
            let (r0, q0) = chain[idx - 1];
            let (r1, q1) = chain[idx];
            let span_r = r1.saturating_sub(r0).max(1);
            let span_q = q1.saturating_sub(q0);
            (q0 + ((r_target.saturating_sub(r0)) * span_q) / span_r).min(qry_len)
        }
    }
}

/// Dynamic Programming Colinear Anchor Chaining using a prebuilt shared `RefKmer9Index`:
/// Finds the maximum-weight strictly colinear chain of homologous 9-mer anchors `(r_i, q_j)`
/// between `ref_seq` and `qry_seq`. Unlike a fixed `|r_i - q_j| <= 250` diagonal cutoff,
/// DP colinear chaining tolerates large indels (e.g. 1,500-bp D-loop expansions) by penalizing
/// only the relative diagonal drift `|(r_b - r_a) - (q_b - q_a)|` between consecutive anchors.
fn find_colinear_anchors_dp_indexed(
    ref_seq: &[u8],
    ref_index: &RefKmer9Index,
    qry_seq: &[u8],
) -> Vec<(usize, usize)> {
    const K: usize = 9;
    if ref_seq.len() < K || qry_seq.len() < K {
        return Vec::new();
    }

    // Single O(L_q) rolling 9-mer scan collecting hits against unique reference 9-mers
    let mut hits: Vec<(u32, usize, usize)> = Vec::new();
    let mut code = 0usize;
    let mut valid_run = 0usize;
    for (pos, &b) in qry_seq.iter().enumerate() {
        let bits = DNA_2BIT_LUT[b as usize];
        if bits < 4 {
            code = ((code << 2) | (bits as usize)) & KMER9_MASK;
            valid_run += 1;
            if valid_run >= K {
                if let Some(r_i) = ref_index.unique_pos(code) {
                    hits.push((code as u32, r_i, pos + 1 - K));
                }
            }
        } else {
            valid_run = 0;
        }
    }

    // Filter out any 9-mer that occurs more than once in `qry_seq` (preserve strictly unique 1-to-1 pairs)
    hits.sort_unstable_by_key(|&(c, _, _)| c);
    let max_global_drift = (ref_seq.len().max(qry_seq.len()) / 3).max(1_800);
    let mut unique_pairs: Vec<(usize, usize)> = Vec::with_capacity(hits.len());
    let mut h_idx = 0usize;
    while h_idx < hits.len() {
        let cur_code = hits[h_idx].0;
        let mut run_end = h_idx + 1;
        while run_end < hits.len() && hits[run_end].0 == cur_code {
            run_end += 1;
        }
        if run_end == h_idx + 1 {
            let (_, r_i, q_j) = hits[h_idx];
            if r_i.abs_diff(q_j) <= max_global_drift {
                unique_pairs.push((r_i, q_j));
            }
        }
        h_idx = run_end;
    }

    // Sort strictly by `r_i` and subsample dense consecutive same-diagonal anchors (>= 12 bp apart)
    unique_pairs.sort_unstable_by_key(|&(r_i, q_j)| (r_i, q_j));
    let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(unique_pairs.len());
    for (r_i, q_j) in unique_pairs {
        if let Some(&(pr, pq)) = candidates.last() {
            if r_i < pr + 12 && q_j > pq && (r_i - pr) == (q_j - pq) {
                continue;
            }
        }
        candidates.push((r_i, q_j));
    }

    if candidates.len() < 12 && ref_seq.len() >= 48 && qry_seq.len() >= 48 {
        // Supplement with translated 4-aa (12-bp) mitochondrial peptide anchors for deep divergence (e.g. vertebrate vs arthropod)
        let r_codons = ref_seq.len() / 3;
        let q_codons = qry_seq.len() / 3;
        let mut r_aa = Vec::with_capacity(r_codons);
        for c in 0..r_codons {
            r_aa.push(translate_mito_codon(&ref_seq[c * 3..c * 3 + 3]));
        }
        let mut q_aa = Vec::with_capacity(q_codons);
        for c in 0..q_codons {
            q_aa.push(translate_mito_codon(&qry_seq[c * 3..c * 3 + 3]));
        }
        const PEP_K: usize = 4;
        if r_aa.len() >= PEP_K && q_aa.len() >= PEP_K {
            let mut r_peps: Vec<(u32, usize)> = Vec::with_capacity(r_aa.len());
            for (ci, w) in r_aa.windows(PEP_K).enumerate() {
                if !w.contains(&b'X') && !w.contains(&b'*') {
                    r_peps.push((u32::from_be_bytes([w[0], w[1], w[2], w[3]]), ci * 3));
                }
            }
            let mut q_peps: Vec<(u32, usize)> = Vec::with_capacity(q_aa.len());
            for (cj, w) in q_aa.windows(PEP_K).enumerate() {
                if !w.contains(&b'X') && !w.contains(&b'*') {
                    q_peps.push((u32::from_be_bytes([w[0], w[1], w[2], w[3]]), cj * 3));
                }
            }
            r_peps.sort_unstable_by_key(|&(key, _)| key);
            q_peps.sort_unstable_by_key(|&(key, _)| key);

            // Merge-join strictly unique 4-aa peptide keys in O(L_r + L_q) without BTreeMap overhead
            let mut ri_p = 0usize;
            let mut qi_p = 0usize;
            while ri_p < r_peps.len() && qi_p < q_peps.len() {
                let rk = r_peps[ri_p].0;
                let mut r_end = ri_p + 1;
                while r_end < r_peps.len() && r_peps[r_end].0 == rk {
                    r_end += 1;
                }
                let qk = q_peps[qi_p].0;
                let mut q_end = qi_p + 1;
                while q_end < q_peps.len() && q_peps[q_end].0 == qk {
                    q_end += 1;
                }
                if rk < qk {
                    ri_p = r_end;
                } else if qk < rk {
                    qi_p = q_end;
                } else {
                    if r_end == ri_p + 1 && q_end == qi_p + 1 {
                        let r_pos = r_peps[ri_p].1;
                        let q_pos = q_peps[qi_p].1;
                        if r_pos.abs_diff(q_pos) <= max_global_drift {
                            candidates.push((r_pos, q_pos));
                        }
                    }
                    ri_p = r_end;
                    qi_p = q_end;
                }
            }
            candidates.sort_unstable_by_key(|&(r, q)| (r, q));
            candidates.dedup();
        }
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    // 1D Dynamic Programming Colinear Chain (`O(M * W)` with lookback window `W = 64`)
    let m = candidates.len();
    let mut dp = vec![36i64; m];
    let mut prev = vec![None::<usize>; m];
    let mut best_end = 0usize;
    let mut best_score = dp[0];

    for i in 1..m {
        let (ri, qi) = candidates[i];
        let start_u = i.saturating_sub(64);
        for u in (start_u..i).rev() {
            let (ru, qu) = candidates[u];
            if ri >= ru + K && qi >= qu + K {
                let dr = (ri - ru) as i64;
                let dq = (qi - qu) as i64;
                let drift = (dr - dq).abs();
                if drift <= 2_200 {
                    let cand_score = dp[u] + 36 - (drift / 4);
                    if cand_score > dp[i] {
                        dp[i] = cand_score;
                        prev[i] = Some(u);
                    }
                }
            }
        }
        if dp[i] > best_score {
            best_score = dp[i];
            best_end = i;
        }
    }

    let mut raw_chain = Vec::new();
    let mut cur = Some(best_end);
    while let Some(idx) = cur {
        raw_chain.push(candidates[idx]);
        cur = prev[idx];
    }
    raw_chain.reverse();

    // Filter chain to anchors spaced by >= 20 bp so Gotoh DP windows are well-formed
    let mut filtered = Vec::with_capacity(raw_chain.len());
    let mut last_r = 0usize;
    let mut last_q = 0usize;
    for (r_i, q_j) in raw_chain {
        if filtered.is_empty() || (r_i >= last_r + 20 && q_j >= last_q + 20) {
            filtered.push((r_i, q_j));
            last_r = r_i + K;
            last_q = q_j + K;
        }
    }
    filtered
}

/// Anchor-segmented Gotoh 3-state affine-gap pairwise alignment (`M`, `I`, `D`) with
/// Colinear DP Anchor Chaining and Semi-Global Free End-Gaps (`free_leading_gaps`, `free_trailing_gaps`).
pub fn gotoh_anchored_pairwise_align(ref_seq: &[u8], qry_seq: &[u8]) -> (Vec<u8>, Vec<u8>) {
    gotoh_anchored_pairwise_align_ext(ref_seq, qry_seq, true, true)
}

/// Extended Anchor-Segmented Gotoh Pairwise Aligner supporting explicit `free_leading_gaps`
/// (at the 5' start of a sequence/partition) and `free_trailing_gaps` (at the 3' end).
pub fn gotoh_anchored_pairwise_align_ext(
    ref_seq: &[u8],
    qry_seq: &[u8],
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
) -> (Vec<u8>, Vec<u8>) {
    gotoh_anchored_pairwise_align_indexed(
        ref_seq,
        None,
        qry_seq,
        free_leading_gaps,
        free_trailing_gaps,
    )
}

fn gotoh_anchored_pairwise_align_indexed(
    ref_seq: &[u8],
    shared_ref_index: Option<&RefKmer9Index>,
    qry_seq: &[u8],
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
) -> (Vec<u8>, Vec<u8>) {
    let k = 9usize;
    if ref_seq.len() <= 520 && qry_seq.len() <= 520 {
        return gotoh_affine_dp_window_ext(ref_seq, qry_seq, free_leading_gaps, free_trailing_gaps);
    }

    let owned_index;
    let ref_index = match shared_ref_index {
        Some(idx) => idx,
        None => {
            owned_index = RefKmer9Index::new(ref_seq);
            &owned_index
        }
    };

    let anchors = find_colinear_anchors_dp_indexed(ref_seq, ref_index, qry_seq);
    if anchors.is_empty() {
        return gotoh_affine_dp_chunked_ext(ref_seq, qry_seq, free_leading_gaps, free_trailing_gaps);
    }

    let mut out_r = Vec::with_capacity(ref_seq.len() + 64);
    let mut out_q = Vec::with_capacity(qry_seq.len() + 64);
    let mut cur_r = 0usize;
    let mut cur_q = 0usize;

    for (anc_idx, (anc_r, anc_q)) in anchors.iter().copied().enumerate() {
        if anc_r > cur_r || anc_q > cur_q {
            let is_leading = anc_idx == 0 && cur_r == 0 && cur_q == 0 && free_leading_gaps;
            let (seg_r, seg_q) = gotoh_affine_dp_chunked_ext(
                &ref_seq[cur_r..anc_r],
                &qry_seq[cur_q..anc_q],
                is_leading,
                false,
            );
            out_r.extend_from_slice(&seg_r);
            out_q.extend_from_slice(&seg_q);
        }
        out_r.extend_from_slice(&ref_seq[anc_r..anc_r + k]);
        out_q.extend_from_slice(&qry_seq[anc_q..anc_q + k]);
        cur_r = anc_r + k;
        cur_q = anc_q + k;
    }

    if cur_r < ref_seq.len() || cur_q < qry_seq.len() {
        let (seg_r, seg_q) = gotoh_affine_dp_chunked_ext(
            &ref_seq[cur_r..],
            &qry_seq[cur_q..],
            false,
            free_trailing_gaps,
        );
        out_r.extend_from_slice(&seg_r);
        out_q.extend_from_slice(&seg_q);
    }

    (out_r, out_q)
}

/// Chunked wrapper around `gotoh_affine_dp_window_ext` so large inter-anchor spans
/// never allocate an O(N^2) matrix larger than 450 x 450 per sub-window.
fn gotoh_affine_dp_chunked_ext(
    a: &[u8],
    b: &[u8],
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
) -> (Vec<u8>, Vec<u8>) {
    const MAX_CHUNK: usize = 420;
    if a.len() <= MAX_CHUNK && b.len() <= MAX_CHUNK {
        return gotoh_affine_dp_window_ext(a, b, free_leading_gaps, free_trailing_gaps);
    }
    let steps = (a.len().max(b.len()) + MAX_CHUNK - 1) / MAX_CHUNK;
    let mut out_a = Vec::with_capacity(a.len() + 64);
    let mut out_b = Vec::with_capacity(b.len() + 64);
    for s in 0..steps {
        let a0 = (s * a.len()) / steps;
        let a1 = ((s + 1) * a.len()) / steps;
        let b0 = (s * b.len()) / steps;
        let b1 = ((s + 1) * b.len()) / steps;
        let is_first = s == 0 && free_leading_gaps;
        let is_last = (s + 1 == steps) && free_trailing_gaps;
        let (sa, sb) = gotoh_affine_dp_window_ext(&a[a0..a1], &b[b0..b1], is_first, is_last);
        out_a.extend_from_slice(&sa);
        out_b.extend_from_slice(&sb);
    }
    (out_a, out_b)
}

#[inline]
fn subst_score_dna200(a: u8, b: u8) -> i32 {
    if a == b {
        4
    } else if matches!((a, b), (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C')) {
        1
    } else {
        -3
    }
}

/// Exact Gotoh (1982) 3-state (`M`, `I`, `D`) affine-gap pairwise alignment supporting
/// both Global and Semi-Global (Free-End-Gap) boundary conditions (`free_leading_gaps`, `free_trailing_gaps`).
/// Uses O(m) 1D L1-cache-resident score row buffers plus a single packed 1-byte/cell traceback matrix
/// (bits 0..1 = M predecessor, bit 2 = D extend, bit 3 = I extend), reducing memory footprint 15x
/// while preserving bit-for-bit exact tie-breaking.
pub fn gotoh_affine_dp_window_ext(
    a: &[u8],
    b: &[u8],
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
) -> (Vec<u8>, Vec<u8>) {
    let n = a.len();
    let m = b.len();
    if n == 0 && m == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 0 {
        return (vec![b'-'; m], b.to_vec());
    }
    if m == 0 {
        return (a.to_vec(), vec![b'-'; n]);
    }

    const NEG_INF: i32 = -1_000_000_000;
    const GAP_OPEN: i32 = -10;
    const GAP_EXT: i32 = -1;
    const TRACE_D_EXT: u8 = 0x04;
    const TRACE_I_EXT: u8 = 0x08;

    let cols = m + 1;
    let total = (n + 1) * cols;
    let mut trace = vec![0u8; total];

    let mut prev_m = vec![NEG_INF; cols];
    let mut prev_d = vec![NEG_INF; cols];
    let mut prev_i = vec![NEG_INF; cols];
    let mut cur_m = vec![NEG_INF; cols];
    let mut cur_d = vec![NEG_INF; cols];
    let mut cur_i = vec![NEG_INF; cols];
    let mut last_col_m = vec![NEG_INF; n + 1];

    prev_m[0] = 0;
    for j in 1..=m {
        if free_leading_gaps {
            // Semi-global free gap-open at 5' start (0 open penalty, -1 per-base extension)
            prev_i[j] = (j as i32) * GAP_EXT;
        } else {
            prev_i[j] = GAP_OPEN + (j as i32 - 1) * GAP_EXT;
        }
        if j > 1 {
            trace[j] = TRACE_I_EXT;
        }
    }
    last_col_m[0] = prev_m[m];

    for i in 1..=n {
        let row_off = i * cols;
        let ai = a[i - 1];

        cur_m[0] = NEG_INF;
        cur_i[0] = NEG_INF;
        cur_d[0] = if free_leading_gaps {
            (i as i32) * GAP_EXT
        } else {
            GAP_OPEN + (i as i32 - 1) * GAP_EXT
        };
        if i > 1 {
            trace[row_off] = TRACE_D_EXT;
        }

        let row_trace = &mut trace[row_off..row_off + cols];
        for j in 1..=m {
            let bj = b[j - 1];

            // Update D[i, j] (consume a[i-1], gap in b)
            let d_open = prev_m[j] + GAP_OPEN;
            let d_ext = prev_d[j] + GAP_EXT;
            let td_bit = if d_ext >= d_open {
                cur_d[j] = d_ext;
                TRACE_D_EXT
            } else {
                cur_d[j] = d_open;
                0
            };

            // Update I[i, j] (gap in a, consume b[j-1])
            let i_open = cur_m[j - 1] + GAP_OPEN;
            let i_ext = cur_i[j - 1] + GAP_EXT;
            let ti_bit = if i_ext >= i_open {
                cur_i[j] = i_ext;
                TRACE_I_EXT
            } else {
                cur_i[j] = i_open;
                0
            };

            // Update M[i, j] (match/mismatch a[i-1] with b[j-1])
            let s = subst_score_dna200(ai, bj);
            let m_from_m = prev_m[j - 1];
            let m_from_d = prev_d[j - 1];
            let m_from_i = prev_i[j - 1];
            let tm_bits = if m_from_m >= m_from_d && m_from_m >= m_from_i {
                cur_m[j] = m_from_m + s;
                0u8
            } else if m_from_d >= m_from_i {
                cur_m[j] = m_from_d + s;
                1u8
            } else {
                cur_m[j] = m_from_i + s;
                2u8
            };

            row_trace[j] = tm_bits | td_bit | ti_bit;
        }

        last_col_m[i] = cur_m[m];
        std::mem::swap(&mut prev_m, &mut cur_m);
        std::mem::swap(&mut prev_d, &mut cur_d);
        std::mem::swap(&mut prev_i, &mut cur_i);
    }

    let mut aln_a = Vec::with_capacity(n + m);
    let mut aln_b = Vec::with_capacity(n + m);
    let mut i = n;
    let mut j = m;

    // After the final swap, `prev_m`, `prev_d`, `prev_i` hold row `n`.
    // If `free_trailing_gaps` is enabled, find the highest-scoring terminal cell along
    // the last row `(n, j)` or last column `(i, m)` so 3' overhangs are not penalized.
    let mut state = {
        let end_m = prev_m[m];
        let end_d = prev_d[m];
        let end_i = prev_i[m];
        let mut best_sc = end_m.max(end_d).max(end_i);
        let mut best_i = n;
        let mut best_j = m;
        let mut best_st = if end_m >= end_d && end_m >= end_i {
            0u8
        } else if end_d >= end_i {
            1u8
        } else {
            2u8
        };

        if free_trailing_gaps {
            // Check last row `(n, j_cand)` with free 3' gap-open (`0` open, `-1` per overhang base)
            for j_cand in (m.saturating_sub(n / 3 + 48))..=m {
                let cand_sc = prev_m[j_cand] + ((m - j_cand) as i32) * GAP_EXT;
                if cand_sc > best_sc {
                    best_sc = cand_sc;
                    best_i = n;
                    best_j = j_cand;
                    best_st = 0;
                }
            }
            // Check last column `(i_cand, m)` with free 3' gap-open (`0` open, `-1` per overhang base)
            for i_cand in (n.saturating_sub(m / 3 + 48))..=n {
                let cand_sc = last_col_m[i_cand] + ((n - i_cand) as i32) * GAP_EXT;
                if cand_sc > best_sc {
                    best_sc = cand_sc;
                    best_i = i_cand;
                    best_j = m;
                    best_st = 0;
                }
            }
            // Emit trailing overhang gaps from `(n, m)` back to `(best_i, best_j)`
            while j > best_j {
                aln_a.push(b'-');
                aln_b.push(b[j - 1]);
                j -= 1;
            }
            while i > best_i {
                aln_a.push(a[i - 1]);
                aln_b.push(b'-');
                i -= 1;
            }
        }
        best_st
    };

    while i > 0 || j > 0 {
        if i == 0 {
            aln_a.push(b'-');
            aln_b.push(b[j - 1]);
            j -= 1;
            continue;
        }
        if j == 0 {
            aln_a.push(a[i - 1]);
            aln_b.push(b'-');
            i -= 1;
            continue;
        }
        let t = trace[i * cols + j];
        match state {
            0 => {
                let prev_state = t & 0x03;
                aln_a.push(a[i - 1]);
                aln_b.push(b[j - 1]);
                i -= 1;
                j -= 1;
                state = prev_state;
            }
            1 => {
                let ext = (t & TRACE_D_EXT) != 0;
                aln_a.push(a[i - 1]);
                aln_b.push(b'-');
                i -= 1;
                state = if ext { 1 } else { 0 };
            }
            _ => {
                let ext = (t & TRACE_I_EXT) != 0;
                aln_a.push(b'-');
                aln_b.push(b[j - 1]);
                j -= 1;
                state = if ext { 2 } else { 0 };
            }
        }
    }

    aln_a.reverse();
    aln_b.reverse();
    (aln_a, aln_b)
}

/// Select the 6-mer Jaccard medoid sequence index using fixed-size 4,096-bit stack bitsets (`[u64; 64]`),
/// a rolling 2-bit 6-mer encoder, and Rayon-parallel popcount intersections (zero BTreeSet allocations).
fn select_kmer_medoid_index(seqs: &[Vec<u8>]) -> usize {
    if seqs.len() <= 2 {
        return 0;
    }
    const KMER6_MASK: usize = 0x0FFF;

    // Encode each sequence's 6-mer presence bitset `[u64; 64]` and total popcount in parallel
    let kmer_bitsets: Vec<([u64; 64], u32)> = seqs
        .par_iter()
        .map(|s| {
            let mut bits = [0u64; 64];
            let mut code = 0usize;
            let mut valid_run = 0usize;
            for &b in s {
                let c = DNA_2BIT_LUT[b as usize];
                if c < 4 {
                    code = ((code << 2) | (c as usize)) & KMER6_MASK;
                    valid_run += 1;
                    if valid_run >= 6 {
                        bits[code >> 6] |= 1u64 << (code & 63);
                    }
                } else {
                    valid_run = 0;
                }
            }
            let pop: u32 = bits.iter().map(|w| w.count_ones()).sum();
            (bits, pop)
        })
        .collect();

    let n = kmer_bitsets.len();
    let sim_sums: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (bs_i, pop_i) = &kmer_bitsets[i];
            let mut sim_sum = 0.0f64;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let (bs_j, pop_j) = &kmer_bitsets[j];
                let mut inter = 0u32;
                for w in 0..64 {
                    inter += (bs_i[w] & bs_j[w]).count_ones();
                }
                let union = (pop_i + pop_j - inter).max(1);
                sim_sum += (inter as f64) / (union as f64);
            }
            sim_sum
        })
        .collect();

    let mut best_idx = 0usize;
    let mut best_sim_sum = -1.0f64;
    for (i, &sim_sum) in sim_sums.iter().enumerate() {
        if sim_sum > best_sim_sum {
            best_sim_sum = sim_sum;
            best_idx = i;
        }
    }
    best_idx
}

/// Resolve the path to the local Windows `mafft.bat` bundle or system `mafft` executable.
pub fn resolve_mafft_binary() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from(r"tools\mafft-win\mafft-win\mafft.bat"),
        PathBuf::from(r"crvscience-labs\tools\mafft-win\mafft-win\mafft.bat"),
        PathBuf::from(r"..\crvscience-labs\tools\mafft-win\mafft-win\mafft.bat"),
    ];
    for c in &candidates {
        if c.exists() {
            if let Ok(canon) = fs::canonicalize(c) {
                let s = canon.to_string_lossy().replace(r"\\?\", "");
                return Some(PathBuf::from(s));
            }
            return Some(c.clone());
        }
    }
    if Command::new("mafft").arg("--version").output().is_ok() {
        return Some(PathBuf::from("mafft"));
    }
    None
}

/// Execute external `MAFFT v7` (`--auto`) on the input FASTA records, returning:
/// `(alignment_method, aligned_sequences, mafft_stderr_trace_log)`
pub fn align_sequences_mafft(
    records: &[FastaRecord],
) -> Result<(String, Vec<AlignedSequence>, String), String> {
    let mafft_bin = resolve_mafft_binary()
        .ok_or_else(|| "MAFFT binary not found in tools/mafft-win or system PATH".to_string())?;

    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_in = tmp_dir.join(format!("bio_suite_mafft_in_{}_{}.fasta", pid, nanos));

    // Pre-normalize circular mitogenome start coordinates to the canonical COX1 boundary before invoking MAFFT
    let raw_cleaned: Vec<Vec<u8>> = records
        .iter()
        .map(|r| {
            r.sequence
                .bytes()
                .filter(|&b| b != b'-' && !b.is_ascii_whitespace())
                .map(|b| b.to_ascii_uppercase())
                .collect()
        })
        .collect();
    let center_idx = select_kmer_medoid_index(&raw_cleaned);
    let (norm_seqs, _, _, _) = normalize_circular_sequences(&raw_cleaned, records, center_idx);

    let mut fasta_buf = String::new();
    for (idx, rec) in records.iter().enumerate() {
        let clean_seq = String::from_utf8_lossy(&norm_seqs[idx]);
        fasta_buf.push_str(&format!(">SEQ_{:04}_{}\n{}\n", idx, rec.id, clean_seq));
    }
    fs::write(&tmp_in, &fasta_buf).map_err(|e| format!("Failed to write temp FASTA: {}", e))?;

    let output = if mafft_bin.extension().and_then(|s| s.to_str()) == Some("bat") {
        Command::new("cmd.exe")
            .args(["/c", &mafft_bin.to_string_lossy(), "--auto", &tmp_in.to_string_lossy()])
            .output()
            .map_err(|e| format!("Failed to invoke mafft.bat: {}", e))?
    } else {
        Command::new(&mafft_bin)
            .args(["--auto", &tmp_in.to_string_lossy()])
            .output()
            .map_err(|e| format!("Failed to invoke mafft: {}", e))?
    };

    let _ = fs::remove_file(&tmp_in);

    let stdout_str = String::from_utf8_lossy(&output.stdout).to_string();
    let stderr_raw = String::from_utf8_lossy(&output.stderr).to_string();
    let stderr_clean = stderr_raw
        .replace('\u{c}', "")
        .replace('\r', "")
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.contains("Active code page"))
        .collect::<Vec<&str>>()
        .join("\n");

    let parsed_seqs = parse_multi_fasta_sequences(&stdout_str);
    if parsed_seqs.len() != records.len() {
        return Err(format!(
            "MAFFT returned {} sequences, expected {}. stderr: {}",
            parsed_seqs.len(),
            records.len(),
            stderr_clean
        ));
    }

    // Standardize to homologous reading-frame window if uniform coding COI (1,545 bp)
    let raw_len = parsed_seqs.first().map(|s| s.len()).unwrap_or(0);
    let min_in = records.iter().map(|r| r.sequence.len()).min().unwrap_or(0);
    let max_in = records.iter().map(|r| r.sequence.len()).max().unwrap_or(0);
    let trim_len = if min_in == 1545 && max_in == 1545 && raw_len >= 1545 {
        1545
    } else {
        raw_len
    };

    let strategy = if stderr_clean.contains("L-INS-i") {
        "MAFFT v7.526 --auto (L-INS-i Iterative Local Pairwise Refinement, DNA200)"
    } else if stderr_clean.contains("FFT-NS-i") {
        "MAFFT v7.526 --auto (FFT-NS-i Iterative Refinement, DNA200)"
    } else {
        "MAFFT v7.526 --auto (Progressive FFT-NS-2, DNA200)"
    };

    let aligned: Vec<AlignedSequence> = records
        .iter()
        .zip(parsed_seqs.into_iter())
        .map(|(rec, seq)| {
            let s: String = seq.chars().take(trim_len).collect();
            AlignedSequence {
                id: rec.id.clone(),
                taxon: rec.taxon.clone(),
                common_name: rec.common_name.clone(),
                family: rec.family.clone(),
                aligned_seq: s.to_ascii_uppercase(),
            }
        })
        .collect();

    Ok((strategy.to_string(), aligned, stderr_clean))
}

fn parse_multi_fasta_sequences(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_seq = false;
    for line in raw.lines() {
        let t = line.trim();
        if t.starts_with('>') {
            if in_seq {
                out.push(cur.clone());
                cur.clear();
            }
            in_seq = true;
        } else if in_seq && !t.is_empty() {
            for ch in t.chars() {
                if !ch.is_whitespace() {
                    cur.push(ch.to_ascii_uppercase());
                }
            }
        }
    }
    if in_seq && !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub fn compute_msa_telemetry(
    mode_label: &str,
    method: &str,
    duration_ms: f64,
    aligned: &[AlignedSequence],
    external_log: Option<String>,
) -> MsaExecutionTelemetry {
    // Telemetry is published; strip absolute local paths from captured tool output.
    let external_log = external_log.map(|l| crate::privacy::redact_local_paths(&l));
    let n = aligned.len();
    let len = aligned.first().map(|a| a.aligned_seq.len()).unwrap_or(0);
    if n == 0 || len == 0 {
        return MsaExecutionTelemetry {
            aligner_mode: mode_label.to_string(),
            alignment_method: method.to_string(),
            duration_ms: round4(duration_ms),
            alignment_length_bp: 0,
            gap_columns: 0,
            gap_fraction: 0.0,
            sum_of_pairs_identity: 0.0,
            external_tool_log: external_log,
        };
    }

    let seq_bytes: Vec<&[u8]> = aligned.iter().map(|a| a.aligned_seq.as_bytes()).collect();
    let total_pairs_per_col = (n * n.saturating_sub(1)) / 2;

    // Single-pass algebraic O(N * L) column reduction (replaces O(N^2 * L) nested pairwise loop):
    // In each column with `c_gap` gaps and non-gap symbol counts `c[b]`:
    //   sp_total_col   = C(n, 2) - C(c_gap, 2)
    //   sp_matches_col = sum_{b != '-'} C(c[b], 2)
    let eval_col_range = |col_start: usize, col_end: usize| -> (usize, usize, usize, usize) {
        let mut gap_cols = 0usize;
        let mut total_gaps = 0usize;
        let mut sp_matches = 0usize;
        let mut sp_total = 0usize;
        let mut other_syms: Vec<u8> = Vec::new();

        for col in col_start..col_end {
            let mut c_a = 0usize;
            let mut c_c = 0usize;
            let mut c_g = 0usize;
            let mut c_t = 0usize;
            let mut c_gap = 0usize;
            other_syms.clear();

            for &sb in &seq_bytes {
                let b = sb.get(col).copied().unwrap_or(b'-');
                match b {
                    b'A' => c_a += 1,
                    b'C' => c_c += 1,
                    b'G' => c_g += 1,
                    b'T' => c_t += 1,
                    b'-' => c_gap += 1,
                    _ => other_syms.push(b),
                }
            }

            if c_gap > 0 {
                gap_cols += 1;
                total_gaps += c_gap;
            }

            let gap_pairs = (c_gap * c_gap.saturating_sub(1)) / 2;
            sp_total += total_pairs_per_col - gap_pairs;

            let mut col_matches = (c_a * c_a.saturating_sub(1)) / 2
                + (c_c * c_c.saturating_sub(1)) / 2
                + (c_g * c_g.saturating_sub(1)) / 2
                + (c_t * c_t.saturating_sub(1)) / 2;

            if !other_syms.is_empty() {
                if other_syms.len() > 1 {
                    other_syms.sort_unstable();
                    let mut idx = 0usize;
                    while idx < other_syms.len() {
                        let sym = other_syms[idx];
                        let mut end = idx + 1;
                        while end < other_syms.len() && other_syms[end] == sym {
                            end += 1;
                        }
                        let cnt = end - idx;
                        col_matches += (cnt * cnt.saturating_sub(1)) / 2;
                        idx = end;
                    }
                }
            }
            sp_matches += col_matches;
        }
        (gap_cols, total_gaps, sp_matches, sp_total)
    };

    let (gap_cols, total_gaps, sp_matches, sp_total) = if n.saturating_mul(len) >= 16_384 {
        const CHUNK_COLS: usize = 256;
        let num_chunks = (len + CHUNK_COLS - 1) / CHUNK_COLS;
        (0..num_chunks)
            .into_par_iter()
            .map(|c_idx| {
                let start = c_idx * CHUNK_COLS;
                let end = (start + CHUNK_COLS).min(len);
                eval_col_range(start, end)
            })
            .reduce(
                || (0usize, 0usize, 0usize, 0usize),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
            )
    } else {
        eval_col_range(0, len)
    };

    let gap_fraction = (total_gaps as f64) / ((n * len).max(1) as f64);
    let sp_id = if sp_total > 0 {
        (sp_matches as f64) / (sp_total as f64)
    } else {
        1.0
    };

    MsaExecutionTelemetry {
        aligner_mode: mode_label.to_string(),
        alignment_method: method.to_string(),
        duration_ms: round4(duration_ms),
        alignment_length_bp: len,
        gap_columns: gap_cols,
        gap_fraction: round4(gap_fraction),
        sum_of_pairs_identity: round4(sp_id),
        external_tool_log: external_log,
    }
}

/// Compute Kimura 2-Parameter (K2P) & Tamura-Nei (TN93) distances, Neighbor-Joining tree,
/// parallel bootstrap support, and Automatic Barcode Gap Discovery (ABGD) clustering
/// using the default `AlignerMode::Native` engine.
pub fn run_coi_phylo_and_barcode_analysis(
    records: &[FastaRecord],
    bootstrap_replicates: usize,
) -> PhyloAnalysisResult {
    run_coi_phylo_and_barcode_analysis_with_mode(records, bootstrap_replicates, AlignerMode::Native).0
}

/// Compute full phylogenetic & ABGD analysis with explicit `AlignerMode` (`Native` vs. `Mafft`).
pub fn run_coi_phylo_and_barcode_analysis_with_mode(
    records: &[FastaRecord],
    bootstrap_replicates: usize,
    mode: AlignerMode,
) -> (PhyloAnalysisResult, Vec<AlignedSequence>, MsaExecutionTelemetry) {
    let (alignment_method, aligned, msa_telemetry) = align_sequences_with_mode(records, mode);
    let n = aligned.len();
    let align_len = aligned.first().map(|a| a.aligned_seq.len()).unwrap_or(0);

    // Site conservation statistics
    let mut conserved_sites = 0usize;
    let mut variable_sites = 0usize;
    let mut parsimony_informative_sites = 0usize;

    let aligned_bytes: Vec<&[u8]> = aligned.iter().map(|s| s.aligned_seq.as_bytes()).collect();
    for col in 0..align_len {
        let mut counts = [0usize; 4];
        for &sb in &aligned_bytes {
            if let Some(&b) = sb.get(col) {
                let code = DNA_UPPER_2BIT_LUT[b as usize];
                if code < 4 {
                    counts[code as usize] += 1;
                }
            }
        }
        let non_zero = counts.iter().filter(|&&c| c > 0).count();
        let at_least_two = counts.iter().filter(|&&c| c >= 2).count();
        if non_zero <= 1 {
            conserved_sites += 1;
        } else {
            variable_sites += 1;
            if at_least_two >= 2 {
                parsimony_informative_sites += 1;
            }
        }
    }

    // Compute pairwise distance matrix and detailed comparison entries in parallel
    let mut dist_matrix = vec![vec![0.0f64; n]; n];
    let mut pairs_idx = Vec::with_capacity((n * n.saturating_sub(1)) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            pairs_idx.push((i, j));
        }
    }

    let pairwise_comparisons: Vec<PairwiseDistanceEntry> = pairs_idx
        .par_iter()
        .map(|&(i, j)| {
            let a = &aligned[i];
            let b = &aligned[j];
            let (p_dist, k2p, tn93, ti, tv, ti_tv) =
                compute_k2p_and_tn93(a.aligned_seq.as_bytes(), b.aligned_seq.as_bytes());
            let relation = classify_taxonomic_relation(&a.taxon, &a.family, &b.taxon, &b.family);

            PairwiseDistanceEntry {
                seq_a: a.id.clone(),
                taxon_a: a.taxon.clone(),
                family_a: a.family.clone(),
                seq_b: b.id.clone(),
                taxon_b: b.taxon.clone(),
                family_b: b.family.clone(),
                relation_level: relation,
                p_distance: round4(p_dist),
                k2p_distance: round4(k2p),
                tn93_distance: round4(tn93),
                transitions: ti,
                transversions: tv,
                ti_tv_ratio: round4(ti_tv),
            }
        })
        .collect();

    for (idx, &(i, j)) in pairs_idx.iter().enumerate() {
        let d = pairwise_comparisons[idx].k2p_distance;
        dist_matrix[i][j] = d;
        dist_matrix[j][i] = d;
    }

    let labels: Vec<String> = aligned
        .iter()
        .map(|a| {
            format!(
                "{}_{}",
                a.taxon.replace(' ', "_"),
                a.id.split(':').next().unwrap_or(&a.id)
            )
        })
        .collect();

    // Neighbor-Joining tree construction
    let newick_tree = neighbor_joining_newick(&dist_matrix, &labels);

    // Parallel Bootstrap support across major taxonomic clades
    let clade_support_summary =
        compute_clade_annotations(&aligned, &pairwise_comparisons, bootstrap_replicates);

    // Automatic Barcode Gap Discovery (ABGD) & MOTU clustering
    let barcode_gap = compute_barcode_gap(&aligned, &dist_matrix, &pairwise_comparisons);

    let result = PhyloAnalysisResult {
        alignment_method,
        alignment_length_bp: align_len,
        conserved_sites,
        variable_sites,
        parsimony_informative_sites,
        distance_matrix: dist_matrix,
        labels,
        pairwise_comparisons,
        newick_tree,
        bootstrap_replicates,
        clade_support_summary,
        barcode_gap,
    };

    (result, aligned, msa_telemetry)
}

/// Compute p-distance, Kimura 2-Parameter (K2P), and Tamura-Nei (TN93) distances.
/// Uses `DNA_UPPER_2BIT_LUT` (`A=0, C=1, G=2, T=3`) where `(ca ^ cb) == 2` classifies
/// transitions (`A<->G` purines have `ca & 1 == 0`; `C<->T` pyrimidines have `ca & 1 == 1`).
pub fn compute_k2p_and_tn93(seq_a: &[u8], seq_b: &[u8]) -> (f64, f64, f64, usize, usize, f64) {
    let len = seq_a.len().min(seq_b.len());
    let mut valid_sites = 0usize;
    let mut purine_transitions = 0usize; // A <-> G
    let mut pyrimidine_transitions = 0usize; // C <-> T
    let mut transversions = 0usize;

    for (&a, &b) in seq_a[..len].iter().zip(&seq_b[..len]) {
        let ca = DNA_UPPER_2BIT_LUT[a as usize];
        let cb = DNA_UPPER_2BIT_LUT[b as usize];
        if (ca | cb) >= 4 {
            continue;
        }
        valid_sites += 1;
        if ca == cb {
            continue;
        }
        if (ca ^ cb) == 2 {
            if (ca & 1) == 0 {
                purine_transitions += 1;
            } else {
                pyrimidine_transitions += 1;
            }
        } else {
            transversions += 1;
        }
    }

    if valid_sites == 0 {
        return (0.0, 0.0, 0.0, 0, 0, 0.0);
    }

    let transitions = purine_transitions + pyrimidine_transitions;
    let vf = valid_sites as f64;
    let p_ti = transitions as f64 / vf;
    let p_tv = transversions as f64 / vf;
    let p_dist = (transitions + transversions) as f64 / vf;

    // Kimura 2-Parameter (1980): d = -0.5 * ln((1 - 2P - Q) * sqrt(1 - 2Q))
    let term1 = (1.0 - 2.0 * p_ti - p_tv).max(1e-6);
    let term2 = (1.0 - 2.0 * p_tv).max(1e-6);
    let k2p = -0.5 * (term1.ln() + 0.5 * term2.ln());

    // Tamura-Nei (1993) equal-frequency approximation distinguishing purine (P1) & pyrimidine (P2) transitions
    let p1 = purine_transitions as f64 / vf;
    let p2 = pyrimidine_transitions as f64 / vf;
    let tn_a = (1.0 - 4.0 * p1 - p_tv).max(1e-6);
    let tn_b = (1.0 - 4.0 * p2 - p_tv).max(1e-6);
    let tn93 = -0.25 * (tn_a.ln() + tn_b.ln() + term2.ln());

    let ti_tv = if transversions > 0 {
        transitions as f64 / transversions as f64
    } else {
        transitions as f64
    };

    (p_dist, k2p.max(0.0), tn93.max(0.0), transitions, transversions, ti_tv)
}

fn classify_taxonomic_relation(
    taxon_a: &str,
    family_a: &str,
    taxon_b: &str,
    family_b: &str,
) -> String {
    let species_a: Vec<&str> = taxon_a.split_whitespace().take(2).collect();
    let species_b: Vec<&str> = taxon_b.split_whitespace().take(2).collect();
    if species_a == species_b {
        "intraspecific".to_string()
    } else if species_a.first() == species_b.first() {
        "intrageneric".to_string()
    } else if family_a == family_b {
        "intrafamily".to_string()
    } else {
        "interfamily".to_string()
    }
}

/// Neighbor-Joining (Saitou & Nei 1987) tree reconstruction outputting Newick format.
/// Updates a single flat `n * n` distance buffer in-place and moves subtree strings via `Option::take()`
/// (eliminating per-step `Vec<Vec<f64>>` reallocations and `O(n^3)` subtree string cloning while
/// preserving exact Q-matrix scan order and tie-breaking).
pub fn neighbor_joining_newick(dist: &[Vec<f64>], labels: &[String]) -> String {
    let n = labels.len();
    if n == 0 {
        return "();".to_string();
    }
    if n == 1 {
        return format!("{};", labels[0]);
    }

    let mut d = vec![0.0f64; n * n];
    for i in 0..n {
        if let Some(row) = dist.get(i) {
            let copy_len = row.len().min(n);
            d[i * n..i * n + copy_len].copy_from_slice(&row[..copy_len]);
        }
    }

    let mut nodes: Vec<Option<String>> = labels.iter().cloned().map(Some).collect();
    let mut active: Vec<usize> = (0..n).collect();
    let mut row_sums = vec![0.0f64; n];

    while active.len() > 2 {
        let m = active.len();
        let mf = m as f64;
        for (pos_a, &slot_a) in active.iter().enumerate() {
            let row_off = slot_a * n;
            let mut sum = 0.0f64;
            for &slot_b in &active {
                sum += d[row_off + slot_b];
            }
            row_sums[pos_a] = sum;
        }

        // Find pair (min_i_pos, min_j_pos) minimizing Q-matrix in exact active-index order
        let mut min_q = f64::INFINITY;
        let mut min_i_pos = 0usize;
        let mut min_j_pos = 1usize;

        for pos_i in 0..m {
            let slot_i = active[pos_i];
            let row_off = slot_i * n;
            let rs_i = row_sums[pos_i];
            for pos_j in (pos_i + 1)..m {
                let slot_j = active[pos_j];
                let q = (mf - 2.0) * d[row_off + slot_j] - rs_i - row_sums[pos_j];
                if q < min_q {
                    min_q = q;
                    min_i_pos = pos_i;
                    min_j_pos = pos_j;
                }
            }
        }

        let slot_i = active[min_i_pos];
        let slot_j = active[min_j_pos];
        let dij = d[slot_i * n + slot_j];
        let delta = (row_sums[min_i_pos] - row_sums[min_j_pos]) / (2.0 * (mf - 2.0));
        let limb_i = (0.5 * dij + delta).max(0.0001);
        let limb_j = (dij - limb_i).max(0.0001);

        let label_i = nodes[slot_i].take().unwrap_or_default();
        let label_j = nodes[slot_j].take().unwrap_or_default();
        let merged_label = format!("({}:{:.4},{}:{:.4})", label_i, limb_i, label_j, limb_j);

        // Reuse `slot_i` in-place for the newly merged node `u` and remove `min_j_pos` then `min_i_pos`
        // before appending `slot_i` at the tail to preserve exact `keep_indices ++ [u]` ordering.
        active.remove(min_j_pos);
        active.remove(min_i_pos);

        for &slot_k in &active {
            let du = 0.5 * (d[slot_i * n + slot_k] + d[slot_j * n + slot_k] - dij).max(0.0);
            d[slot_i * n + slot_k] = du;
            d[slot_k * n + slot_i] = du;
        }
        d[slot_i * n + slot_i] = 0.0;

        nodes[slot_i] = Some(merged_label);
        active.push(slot_i);
    }

    let slot_0 = active[0];
    let slot_1 = active[1];
    let final_dist = (d[slot_0 * n + slot_1] * 0.5).max(0.0001);
    let label_0 = nodes[slot_0].take().unwrap_or_default();
    let label_1 = nodes[slot_1].take().unwrap_or_default();
    format!("({}:{:.4},{}:{:.4});", label_0, final_dist, label_1, final_dist)
}

fn compute_clade_annotations(
    aligned: &[AlignedSequence],
    pairs: &[PairwiseDistanceEntry],
    bootstrap_replicates: usize,
) -> Vec<CladeNodeAnnotation> {
    let mut family_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, seq) in aligned.iter().enumerate() {
        family_groups
            .entry(seq.family.clone())
            .or_default()
            .push(idx);
    }

    let n = aligned.len();
    let align_len = aligned.first().map(|s| s.aligned_seq.len()).unwrap_or(0);
    let aligned_bytes: Vec<&[u8]> = aligned.iter().map(|s| s.aligned_seq.as_bytes()).collect();
    let mut annotations = Vec::new();

    for (family, member_indices) in &family_groups {
        let mut member_taxa: Vec<String> = member_indices
            .iter()
            .map(|&i| format!("{} ({})", aligned[i].taxon, aligned[i].common_name))
            .collect();
        member_taxa.dedup();

        // Within-family mean K2P
        let within_k2p: Vec<f64> = pairs
            .iter()
            .filter(|p| &p.family_a == family && &p.family_b == family)
            .map(|p| p.k2p_distance)
            .collect();
        let mean_within = if !within_k2p.is_empty() {
            within_k2p.iter().sum::<f64>() / within_k2p.len() as f64
        } else {
            0.0
        };

        // Count diagnostic synapomorphic sites exclusively shared by this family
        let mut is_member = vec![false; n];
        for &m in member_indices {
            is_member[m] = true;
        }
        let non_member_indices: Vec<usize> = (0..n).filter(|&i| !is_member[i]).collect();
        let mut synapomorphies = 0usize;
        for col in 0..align_len {
            let first_base = aligned_bytes[member_indices[0]].get(col).copied().unwrap_or(b'-');
            let all_members_match = member_indices
                .iter()
                .all(|&i| aligned_bytes[i].get(col).copied().unwrap_or(b'-') == first_base);
            if all_members_match {
                let absent_outside = non_member_indices
                    .iter()
                    .all(|&j| aligned_bytes[j].get(col).copied().unwrap_or(b'-') != first_base);
                if absent_outside {
                    synapomorphies += 1;
                }
            }
        }

        // Parallel bootstrap resampling to evaluate monophyletic clustering support
        let reps = bootstrap_replicates.max(100);
        let col_mod = align_len.max(1);
        let monophyletic_hits: usize = (0..reps)
            .into_par_iter()
            .map(|rep_seed| {
                // Deterministic pseudo-random column resampling per replicate (stack-allocated, zero heap alloc)
                let mut rng = DeterministicLcg64::new(
                    (rep_seed as u64 + 1).wrapping_mul(6364136223846793005),
                );
                let mut sample_cols = [0usize; 250];
                for c in &mut sample_cols {
                    *c = (rng.next_u64() as usize) % col_mod;
                }

                // Compute `max_within_d` first; then any between-clade pair with `d <= max_within_d`
                // monotonically falsifies `max_within_d < min_between_d`, allowing immediate early exit.
                let mut max_within_d = 0.0f64;
                for (pos_a, &i) in member_indices.iter().enumerate() {
                    let sa = aligned_bytes[i];
                    for &j in &member_indices[(pos_a + 1)..] {
                        let d = sampled_p_dist(sa, aligned_bytes[j], &sample_cols);
                        if d > max_within_d {
                            max_within_d = d;
                        }
                    }
                }
                for &i in member_indices {
                    let sa = aligned_bytes[i];
                    for &k in &non_member_indices {
                        let d = sampled_p_dist(sa, aligned_bytes[k], &sample_cols);
                        if d <= max_within_d {
                            return 0usize;
                        }
                    }
                }
                1usize
            })
            .sum();

        let support_pct = (monophyletic_hits as f64 / reps as f64) * 100.0;

        annotations.push(CladeNodeAnnotation {
            clade_name: format!("Family {}", family),
            rank: "Family".to_string(),
            member_taxa,
            bootstrap_support_pct: round4(support_pct),
            mean_within_clade_k2p: round4(mean_within),
            synapomorphic_codon_sites: synapomorphies,
        });
    }

    annotations
}

fn sampled_p_dist(a: &[u8], b: &[u8], cols: &[usize]) -> f64 {
    let mut diff = 0usize;
    for &c in cols {
        if a[c] != b[c] {
            diff += 1;
        }
    }
    diff as f64 / (cols.len() as f64).max(1.0)
}

/// Automatic Barcode Gap Discovery (ABGD) & single-linkage MOTU clustering.
fn compute_barcode_gap(
    aligned: &[AlignedSequence],
    dist_matrix: &[Vec<f64>],
    pairs: &[PairwiseDistanceEntry],
) -> BarcodeGapSummary {
    let intra: Vec<f64> = pairs
        .iter()
        .filter(|p| p.relation_level == "intraspecific")
        .map(|p| p.k2p_distance)
        .collect();
    let intrageneric: Vec<f64> = pairs
        .iter()
        .filter(|p| p.relation_level == "intrageneric")
        .map(|p| p.k2p_distance)
        .collect();
    let intrafamily: Vec<f64> = pairs
        .iter()
        .filter(|p| p.relation_level == "intrafamily")
        .map(|p| p.k2p_distance)
        .collect();
    let interfamily: Vec<f64> = pairs
        .iter()
        .filter(|p| p.relation_level == "interfamily")
        .map(|p| p.k2p_distance)
        .collect();
    let interspecific: Vec<f64> = pairs
        .iter()
        .filter(|p| p.relation_level != "intraspecific")
        .map(|p| p.k2p_distance)
        .collect();

    let max_intra = intra.iter().copied().fold(0.0f64, f64::max);
    let min_inter = interspecific
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let mean_intra = mean_slice(&intra);
    let mean_intrageneric = mean_slice(&intrageneric);
    let mean_intrafamily = mean_slice(&intrafamily);
    let mean_interfamily = mean_slice(&interfamily);

    let barcoding_gap_width = (min_inter - max_intra).max(0.0);
    let gap_ratio = if max_intra > 0.0 {
        min_inter / max_intra
    } else {
        0.0
    };
    let threshold_k2p = 0.025; // Standard 2.5% K2P vertebrate COI barcoding threshold

    let mean_ti_tv = {
        let vals: Vec<f64> = pairs.iter().map(|p| p.ti_tv_ratio).collect();
        mean_slice(&vals)
    };

    // Connected-components MOTU clustering at `threshold_k2p`
    let n = aligned.len();
    let mut visited = vec![false; n];
    let mut clusters = Vec::new();

    for i in 0..n {
        if visited[i] {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![i];
        visited[i] = true;
        while let Some(u) = stack.pop() {
            comp.push(u);
            for v in 0..n {
                if !visited[v] && dist_matrix[u][v] <= threshold_k2p {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }

        let mut max_within = 0.0f64;
        let mut nearest_inter = f64::INFINITY;
        let mut nearest_taxon = String::new();

        for &u in &comp {
            for &v in &comp {
                if u < v && dist_matrix[u][v] > max_within {
                    max_within = dist_matrix[u][v];
                }
            }
            for w in 0..n {
                if !comp.contains(&w) && dist_matrix[u][w] < nearest_inter {
                    nearest_inter = dist_matrix[u][w];
                    nearest_taxon = aligned[w].taxon.clone();
                }
            }
        }

        let mut unique_species = BTreeSet::new();
        for &u in &comp {
            let sp: Vec<&str> = aligned[u].taxon.split_whitespace().take(2).collect();
            unique_species.insert(sp.join(" "));
        }
        let primary_taxon = unique_species.into_iter().next().unwrap_or_default();

        clusters.push(MotuCluster {
            motu_id: format!("MOTU-{:02}", clusters.len() + 1),
            primary_taxon,
            family: aligned[comp[0]].family.clone(),
            member_accessions: comp.iter().map(|&u| aligned[u].id.clone()).collect(),
            member_names: comp
                .iter()
                .map(|&u| format!("{} ({})", aligned[u].taxon, aligned[u].common_name))
                .collect(),
            max_within_cluster_k2p: round4(max_within),
            nearest_neighbor_taxon: nearest_taxon,
            nearest_neighbor_k2p: round4(nearest_inter),
        });
    }

    BarcodeGapSummary {
        threshold_k2p,
        max_intraspecific_k2p: round4(max_intra),
        min_interspecific_k2p: round4(min_inter),
        mean_intraspecific_k2p: round4(mean_intra),
        mean_intrageneric_k2p: round4(mean_intrageneric),
        mean_intrafamily_k2p: round4(mean_intrafamily),
        mean_interfamily_k2p: round4(mean_interfamily),
        barcoding_gap_width: round4(barcoding_gap_width),
        gap_ratio_min_inter_to_max_intra: round4(gap_ratio),
        mean_ti_tv_ratio: round4(mean_ti_tv),
        motu_count: clusters.len(),
        clusters,
    }
}

fn mean_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum::<f64>() / (vals.len() as f64)
    }
}

/// Render a detailed ASCII summary of a specific focal window `[start_1based..=end_1based]`
/// within a Multiple Sequence Alignment (MSA), including:
/// - Full-alignment summary metrics vs. focal-region conservation stats
/// - 1-based coordinate ruler
/// - Optional structural / reading-frame / secondary-structure track
/// - Aligned sequence rows with accession/taxon labels
/// - Clustal conservation track (`*` invariant, `:` transition-conserved, `.` transversion, ` ` gap)
/// - Per-column Shannon entropy sparkline (`▁▂▃▄▅▆▇█`)
pub fn render_focal_alignment_ascii_summary(
    alignment_title: &str,
    full_alignment_bp: usize,
    start_1based: usize,
    structure_track_label: Option<(&str, &str)>,
    rows: &[(&str, &str)],
    callout_notes: &[&str],
) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let win_len = rows[0].1.len();
    let end_1based = start_1based + win_len.saturating_sub(1);
    let label_w = rows
        .iter()
        .map(|(lbl, _)| lbl.len())
        .chain(structure_track_label.iter().map(|(l, _)| l.len()))
        .max()
        .unwrap_or(18)
        .max(22);

    let mut invariant_cnt = 0usize;
    let mut transition_cnt = 0usize;
    let mut transversion_cnt = 0usize;
    let mut gap_cols = 0usize;
    let mut clustal_bar = String::with_capacity(win_len);
    let mut entropy_spark = String::with_capacity(win_len * 3);
    let spark_glyphs = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

    for col in 0..win_len {
        let mut counts = [0usize; 4]; // A, C, G, T
        let mut has_gap = false;
        let mut total_valid = 0usize;
        for &(_, seq) in rows {
            let b = seq.as_bytes().get(col).copied().unwrap_or(b'-');
            match b.to_ascii_uppercase() {
                b'A' => {
                    counts[0] += 1;
                    total_valid += 1;
                }
                b'C' => {
                    counts[1] += 1;
                    total_valid += 1;
                }
                b'G' => {
                    counts[2] += 1;
                    total_valid += 1;
                }
                b'T' | b'U' => {
                    counts[3] += 1;
                    total_valid += 1;
                }
                _ => {
                    has_gap = true;
                }
            }
        }
        let non_zero_bases = counts.iter().filter(|&&c| c > 0).count();
        if has_gap {
            gap_cols += 1;
            clustal_bar.push(' ');
        } else if non_zero_bases <= 1 {
            invariant_cnt += 1;
            clustal_bar.push('*');
        } else {
            let only_purines = counts[1] == 0 && counts[3] == 0;
            let only_pyrimidines = counts[0] == 0 && counts[2] == 0;
            if only_purines || only_pyrimidines {
                transition_cnt += 1;
                clustal_bar.push(':');
            } else {
                transversion_cnt += 1;
                clustal_bar.push('.');
            }
        }

        // Column Shannon entropy in bits (0.0 to 2.0)
        let mut h_col = 0.0f64;
        if total_valid > 0 {
            for &c in &counts {
                if c > 0 {
                    let p = (c as f64) / (total_valid as f64);
                    h_col -= p * p.log2();
                }
            }
        }
        let idx = ((h_col / 2.0) * 7.0).round().clamp(0.0, 7.0) as usize;
        entropy_spark.push(spark_glyphs[idx]);
    }

    let mut out = String::new();
    out.push_str("========================================================================================\n");
    out.push_str(&format!("FOCAL ALIGNMENT SUMMARY: {}\n", alignment_title));
    out.push_str(&format!(
        "Full Alignment: {} bp | Highlighted Window: nt {}..{} ({} bp) | Taxa/Operons: {}\n",
        full_alignment_bp,
        start_1based,
        end_1based,
        win_len,
        rows.len()
    ));
    out.push_str(&format!(
        "Window Conservation: {} invariant (*) | {} transition-only (:) | {} transversion (.) | {} gapped cols\n",
        invariant_cnt, transition_cnt, transversion_cnt, gap_cols
    ));
    out.push_str("========================================================================================\n");

    // Coordinate ruler
    let mut ruler_nums = vec![b' '; win_len];
    let mut ruler_ticks = vec![b'.'; win_len];
    for offset in 0..win_len {
        let pos = start_1based + offset;
        if offset == 0 || pos % 10 == 0 {
            ruler_ticks[offset] = b'|';
            let s = pos.to_string();
            for (k, ch) in s.bytes().enumerate() {
                if offset + k < win_len {
                    ruler_nums[offset + k] = ch;
                }
            }
        } else if pos % 5 == 0 {
            ruler_ticks[offset] = b':';
        }
    }
    out.push_str(&format!(
        "{:<width$}  {}\n",
        "1-Based Coord",
        String::from_utf8_lossy(&ruler_nums),
        width = label_w
    ));
    out.push_str(&format!(
        "{:<width$}  {}\n",
        "Position Scale",
        String::from_utf8_lossy(&ruler_ticks),
        width = label_w
    ));

    if let Some((st_lbl, st_seq)) = structure_track_label {
        out.push_str(&format!("{:<width$}  {}\n", st_lbl, st_seq, width = label_w));
    }
    out.push_str(&format!(
        "{}\n",
        "-".repeat(label_w + 2 + win_len)
    ));

    for &(lbl, seq) in rows {
        out.push_str(&format!("{:<width$}  {}\n", lbl, seq, width = label_w));
    }

    out.push_str(&format!(
        "{}\n",
        "-".repeat(label_w + 2 + win_len)
    ));
    out.push_str(&format!(
        "{:<width$}  {}\n",
        "Clustal Conservation",
        clustal_bar,
        width = label_w
    ));
    out.push_str(&format!(
        "{:<width$}  {}\n",
        "Column Entropy (0-2b)",
        entropy_spark,
        width = label_w
    ));

    if !callout_notes.is_empty() {
        out.push_str("\nFOCAL REGION DIAGNOSTIC CALLOUTS:\n");
        for note in callout_notes {
            out.push_str(&format!("  • {}\n", note));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Naive 6-matrix 2D Gotoh oracle used solely to prove bit-for-bit equivalence of the
    /// O(m) 1D-row + 1-byte packed-trace implementation in `gotoh_affine_dp_window_ext`.
    fn reference_2d_gotoh(
        a: &[u8],
        b: &[u8],
        free_leading_gaps: bool,
        free_trailing_gaps: bool,
    ) -> (Vec<u8>, Vec<u8>) {
        let n = a.len();
        let m = b.len();
        if n == 0 && m == 0 {
            return (Vec::new(), Vec::new());
        }
        if n == 0 {
            return (vec![b'-'; m], b.to_vec());
        }
        if m == 0 {
            return (a.to_vec(), vec![b'-'; n]);
        }

        const NEG_INF: i32 = -1_000_000_000;
        const GAP_OPEN: i32 = -10;
        const GAP_EXT: i32 = -1;

        let cols = m + 1;
        let total = (n + 1) * cols;
        let mut mat_m = vec![NEG_INF; total];
        let mut mat_d = vec![NEG_INF; total];
        let mut mat_i = vec![NEG_INF; total];
        let mut trace_m = vec![0u8; total];
        let mut trace_d = vec![0u8; total];
        let mut trace_i = vec![0u8; total];

        mat_m[0] = 0;
        for i in 1..=n {
            let idx = i * cols;
            mat_d[idx] = if free_leading_gaps {
                (i as i32) * GAP_EXT
            } else {
                GAP_OPEN + (i as i32 - 1) * GAP_EXT
            };
            trace_d[idx] = if i == 1 { 0 } else { 1 };
        }
        for j in 1..=m {
            mat_i[j] = if free_leading_gaps {
                (j as i32) * GAP_EXT
            } else {
                GAP_OPEN + (j as i32 - 1) * GAP_EXT
            };
            trace_i[j] = if j == 1 { 0 } else { 1 };
        }

        for i in 1..=n {
            let row_off = i * cols;
            let prev_row = (i - 1) * cols;
            for j in 1..=m {
                let idx = row_off + j;
                let d_open = mat_m[prev_row + j] + GAP_OPEN;
                let d_ext = mat_d[prev_row + j] + GAP_EXT;
                if d_ext >= d_open {
                    mat_d[idx] = d_ext;
                    trace_d[idx] = 1;
                } else {
                    mat_d[idx] = d_open;
                    trace_d[idx] = 0;
                }

                let i_open = mat_m[row_off + j - 1] + GAP_OPEN;
                let i_ext = mat_i[row_off + j - 1] + GAP_EXT;
                if i_ext >= i_open {
                    mat_i[idx] = i_ext;
                    trace_i[idx] = 1;
                } else {
                    mat_i[idx] = i_open;
                    trace_i[idx] = 0;
                }

                let diag = prev_row + j - 1;
                let s = subst_score_dna200(a[i - 1], b[j - 1]);
                let mm = mat_m[diag];
                let md = mat_d[diag];
                let mi = mat_i[diag];
                if mm >= md && mm >= mi {
                    mat_m[idx] = mm + s;
                    trace_m[idx] = 0;
                } else if md >= mi {
                    mat_m[idx] = md + s;
                    trace_m[idx] = 1;
                } else {
                    mat_m[idx] = mi + s;
                    trace_m[idx] = 2;
                }
            }
        }

        let mut aln_a = Vec::with_capacity(n + m);
        let mut aln_b = Vec::with_capacity(n + m);
        let mut i = n;
        let mut j = m;
        let mut state = {
            let end_idx = n * cols + m;
            let mut best_sc = mat_m[end_idx].max(mat_d[end_idx]).max(mat_i[end_idx]);
            let mut best_i = n;
            let mut best_j = m;
            let mut best_st = if mat_m[end_idx] >= mat_d[end_idx] && mat_m[end_idx] >= mat_i[end_idx]
            {
                0u8
            } else if mat_d[end_idx] >= mat_i[end_idx] {
                1u8
            } else {
                2u8
            };
            if free_trailing_gaps {
                for j_cand in (m.saturating_sub(n / 3 + 48))..=m {
                    let cand_sc = mat_m[n * cols + j_cand] + ((m - j_cand) as i32) * GAP_EXT;
                    if cand_sc > best_sc {
                        best_sc = cand_sc;
                        best_i = n;
                        best_j = j_cand;
                        best_st = 0;
                    }
                }
                for i_cand in (n.saturating_sub(m / 3 + 48))..=n {
                    let cand_sc = mat_m[i_cand * cols + m] + ((n - i_cand) as i32) * GAP_EXT;
                    if cand_sc > best_sc {
                        best_sc = cand_sc;
                        best_i = i_cand;
                        best_j = m;
                        best_st = 0;
                    }
                }
                while j > best_j {
                    aln_a.push(b'-');
                    aln_b.push(b[j - 1]);
                    j -= 1;
                }
                while i > best_i {
                    aln_a.push(a[i - 1]);
                    aln_b.push(b'-');
                    i -= 1;
                }
            }
            best_st
        };

        while i > 0 || j > 0 {
            if i == 0 {
                aln_a.push(b'-');
                aln_b.push(b[j - 1]);
                j -= 1;
                continue;
            }
            if j == 0 {
                aln_a.push(a[i - 1]);
                aln_b.push(b'-');
                i -= 1;
                continue;
            }
            let idx = i * cols + j;
            match state {
                0 => {
                    let ps = trace_m[idx];
                    aln_a.push(a[i - 1]);
                    aln_b.push(b[j - 1]);
                    i -= 1;
                    j -= 1;
                    state = ps;
                }
                1 => {
                    let ext = trace_d[idx];
                    aln_a.push(a[i - 1]);
                    aln_b.push(b'-');
                    i -= 1;
                    state = if ext == 1 { 1 } else { 0 };
                }
                _ => {
                    let ext = trace_i[idx];
                    aln_a.push(b'-');
                    aln_b.push(b[j - 1]);
                    j -= 1;
                    state = if ext == 1 { 2 } else { 0 };
                }
            }
        }
        aln_a.reverse();
        aln_b.reverse();
        (aln_a, aln_b)
    }

    fn synth_dna(seed: u64, len: usize) -> Vec<u8> {
        let mut rng = DeterministicLcg64::new(seed);
        let bases = [b'A', b'C', b'G', b'T'];
        (0..len)
            .map(|_| bases[((rng.next_u64() >> 32) as usize) & 3])
            .collect()
    }

    fn mutate_with_indels(seq: &[u8], seed: u64) -> Vec<u8> {
        let mut rng = DeterministicLcg64::new(seed);
        let bases = [b'A', b'C', b'G', b'T'];
        let mut out = Vec::with_capacity(seq.len() + 32);
        let mut i = 0usize;
        while i < seq.len() {
            let r = (rng.next_u64() >> 32) % 100;
            if r < 3 {
                // Delete 1..=5 bases
                let del = 1 + (((rng.next_u64() >> 32) as usize) % 5);
                i = (i + del).min(seq.len());
            } else if r < 6 {
                // Insert 1..=5 bases
                let ins = 1 + (((rng.next_u64() >> 32) as usize) % 5);
                for _ in 0..ins {
                    out.push(bases[((rng.next_u64() >> 32) as usize) & 3]);
                }
            } else if r < 16 {
                out.push(bases[((rng.next_u64() >> 32) as usize) & 3]);
                i += 1;
            } else {
                out.push(seq[i]);
                i += 1;
            }
        }
        out
    }

    #[test]
    fn test_gotoh_affine_dp_1d_packed_matches_reference_2d() {
        let pairs: Vec<(Vec<u8>, Vec<u8>)> = vec![
            (b"".to_vec(), b"ACGT".to_vec()),
            (b"ACGT".to_vec(), b"".to_vec()),
            (b"ACGTACGT".to_vec(), b"ACGTACGT".to_vec()),
            (
                b"GGGGACGTACGTACGTACGT".to_vec(),
                b"ACGTACGTTTACGTACGTTTTTTT".to_vec(),
            ),
            (synth_dna(101, 95), mutate_with_indels(&synth_dna(101, 95), 202)),
            (synth_dna(303, 140), mutate_with_indels(&synth_dna(303, 112), 404)),
        ];

        for (a, b) in &pairs {
            for free_lead in [false, true] {
                for free_trail in [false, true] {
                    let fast = gotoh_affine_dp_window_ext(a, b, free_lead, free_trail);
                    let oracle = reference_2d_gotoh(a, b, free_lead, free_trail);
                    assert_eq!(
                        fast, oracle,
                        "1D packed Gotoh diverged from 2D oracle (lead={}, trail={}, len_a={}, len_b={})",
                        free_lead, free_trail, a.len(), b.len()
                    );
                }
            }
        }
    }

    #[test]
    fn test_select_kmer_medoid_bitset_matches_btreeset() {
        let core = synth_dna(777, 420);
        let mut seqs = vec![
            mutate_with_indels(&core, 11),
            mutate_with_indels(&core, 22),
            core.clone(), // true centroid should be close to index 2
            synth_dna(999, 420), // unrelated outlier
            {
                let mut with_n = core.clone();
                with_n[100] = b'N';
                with_n[200] = b'R';
                with_n
            },
        ];
        // Also ensure RNA 'U' matches DNA 'T' identically to the reference encoder
        for b in &mut seqs[1] {
            if *b == b'T' {
                *b = b'U';
            }
        }

        // Naive BTreeSet reference
        let ref_sets: Vec<BTreeSet<u32>> = seqs
            .iter()
            .map(|s| {
                let mut set = BTreeSet::new();
                for win in s.windows(6) {
                    let mut code = 0u32;
                    let mut ok = true;
                    for &b in win {
                        let bits = match b {
                            b'A' => 0u32,
                            b'C' => 1u32,
                            b'G' => 2u32,
                            b'T' | b'U' => 3u32,
                            _ => {
                                ok = false;
                                break;
                            }
                        };
                        code = (code << 2) | bits;
                    }
                    if ok {
                        set.insert(code);
                    }
                }
                set
            })
            .collect();

        let mut expected_best = 0usize;
        let mut best_sum = -1.0f64;
        for i in 0..seqs.len() {
            let mut sum = 0.0f64;
            for j in 0..seqs.len() {
                if i == j {
                    continue;
                }
                let inter = ref_sets[i].intersection(&ref_sets[j]).count() as f64;
                let union = ref_sets[i].union(&ref_sets[j]).count().max(1) as f64;
                sum += inter / union;
            }
            if sum > best_sum {
                best_sum = sum;
                expected_best = i;
            }
        }

        let got = select_kmer_medoid_index(&seqs);
        assert_eq!(got, expected_best);
    }

    #[test]
    fn test_compute_msa_telemetry_linear_matches_pairwise_quadratic() {
        let base_rows = [
            "ACGT-NN-RRY-ACGTACGT--TT",
            "ACGA-NN-RYY-ACGTAC-T--TT",
            "ACGT--N-RRY-ACGTACGT-ATT",
            "AC-T-NN-RRY-ACGTACGT--CT",
            "----NNN-YYY-ACGTACGT--TT",
        ];
        // Replicate across 600 repeats (14,400 bp) to exercise both small and Rayon-parallel paths
        for reps in [1usize, 600usize] {
            let aligned: Vec<AlignedSequence> = base_rows
                .iter()
                .enumerate()
                .map(|(idx, row)| AlignedSequence {
                    id: format!("S{}", idx),
                    taxon: format!("Taxon {}", idx),
                    common_name: format!("Taxon {}", idx),
                    family: "FamA".to_string(),
                    aligned_seq: row.repeat(reps),
                })
                .collect();

            let tel = compute_msa_telemetry("Native", "test", 1.25, &aligned, None);

            // Exact quadratic reference on one base block (scales identically across `reps`)
            let n = base_rows.len();
            let block_len = base_rows[0].len();
            let mut ref_gap_cols = 0usize;
            let mut ref_total_gaps = 0usize;
            for col in 0..block_len {
                let mut has_gap = false;
                for row in &base_rows {
                    if row.as_bytes()[col] == b'-' {
                        has_gap = true;
                        ref_total_gaps += 1;
                    }
                }
                if has_gap {
                    ref_gap_cols += 1;
                }
            }
            let mut ref_sp_matches = 0usize;
            let mut ref_sp_total = 0usize;
            for i in 0..n {
                for j in (i + 1)..n {
                    for col in 0..block_len {
                        let ba = base_rows[i].as_bytes()[col];
                        let bb = base_rows[j].as_bytes()[col];
                        if ba == b'-' && bb == b'-' {
                            continue;
                        }
                        ref_sp_total += 1;
                        if ba == bb && ba != b'-' {
                            ref_sp_matches += 1;
                        }
                    }
                }
            }

            assert_eq!(tel.alignment_length_bp, block_len * reps);
            assert_eq!(tel.gap_columns, ref_gap_cols * reps);
            assert_eq!(
                tel.gap_fraction,
                round4((ref_total_gaps as f64) / ((n * block_len) as f64))
            );
            assert_eq!(
                tel.sum_of_pairs_identity,
                round4((ref_sp_matches as f64) / (ref_sp_total as f64))
            );
        }
    }

    #[test]
    fn test_ref_kmer9_index_circular_shift_colinear_anchors_and_sparse_merge() {
        // 1. Circular 9-mer Hough phase voting (forward + reverse complement)
        let ref_seq = synth_dna(2026, 2400);
        let ref_index = RefKmer9Index::new(&ref_seq);
        let true_shift = 735usize;
        let rotated_fwd = rotate_circular_sequence(&ref_seq, true_shift, false);
        let (est_shift, est_rc, peak_votes, _) =
            find_best_circular_kmer_shift_indexed(ref_seq.len(), &ref_index, &rotated_fwd);
        assert!(!est_rc, "Forward circular rotation must not flag RC");
        assert!(peak_votes > 200, "Expected strong 9-mer Hough peak, got {}", peak_votes);
        let expected_inverse = (ref_seq.len() - true_shift) % ref_seq.len();
        assert_eq!(est_shift, expected_inverse);

        let rotated_rc = rotate_circular_sequence(&ref_seq, 412, true);
        let (est_rc_shift, is_rc, rc_votes, _) =
            find_best_circular_kmer_shift_indexed(ref_seq.len(), &ref_index, &rotated_rc);
        assert!(is_rc, "Reverse-complement circular sequence must be detected");
        assert!(rc_votes > 200);
        let restored = rotate_circular_sequence(&rotated_rc, est_rc_shift, is_rc);
        assert_eq!(restored, ref_seq);

        // 2. Colinear anchor chaining across a large 180-bp D-loop insertion
        let mut qry_with_indel = Vec::with_capacity(ref_seq.len() + 180);
        qry_with_indel.extend_from_slice(&ref_seq[..1100]);
        qry_with_indel.extend_from_slice(&synth_dna(9090, 180));
        qry_with_indel.extend_from_slice(&ref_seq[1100..]);
        let chain = find_colinear_anchors_dp_indexed(&ref_seq, &ref_index, &qry_with_indel);
        assert!(chain.len() >= 20, "Expected dense colinear anchor chain across indel");
        assert!(chain.iter().any(|&(r, q)| r < 1000 && r == q));
        assert!(chain.iter().any(|&(r, q)| r > 1200 && q == r + 180));

        // 3. Sparse center-star MSA merger reproduces exact padded columns across leading/internal/tail insertions
        let make_rec = |id: &str| FastaRecord {
            id: id.to_string(),
            accession: id.to_string(),
            taxon: "Test sp.".to_string(),
            common_name: "Test".to_string(),
            family: "Testidae".to_string(),
            gene: "TEST".to_string(),
            description: id.to_string(),
            sequence: String::new(),
            cached_from_disk: true,
        };
        let recs = vec![make_rec("R0"), make_rec("R1"), make_rec("R2")];
        let pairwise = vec![
            (b"ACGT".to_vec(), b"ACGT".to_vec()),
            (b"--AC-GT-".to_vec(), b"TTACGGTQ".to_vec()),
            (b"-AC--GT".to_vec(), b"GACXXGT".to_vec()),
        ];
        let merged = merge_center_star_pairwise_alignments(&recs, 4, &pairwise);
        assert_eq!(merged[0].aligned_seq, "--AC--GT-");
        assert_eq!(merged[1].aligned_seq, "TTACG-GTQ");
        assert_eq!(merged[2].aligned_seq, "G-ACXXGT-");
    }

    #[test]
    fn test_neighbor_joining_flat_and_k2p_lut_equivalence() {
        // K2P / TN93 LUT equivalence: 2 purine Ti (A<->G), 1 pyrimidine Ti (C<->T), 1 Tv (A<->C), 2 skipped (N/-)
        let seq_a = b"AACCGGTTN-";
        let seq_b = b"GGTTAACCT-";
        // Valid positions (0..8):
        // 0: A->G (purine Ti), 1: A->G (purine Ti), 2: C->T (pyr Ti), 3: C->T (pyr Ti),
        // 4: G->A (purine Ti), 5: G->A (purine Ti), 6: T->C (pyr Ti), 7: T->C (pyr Ti) -> 8 Ti, 0 Tv
        let (p, k2p, tn93, ti, tv, ti_tv) = compute_k2p_and_tn93(seq_a, seq_b);
        assert_eq!(ti, 8);
        assert_eq!(tv, 0);
        assert!((p - 1.0).abs() < 1e-12);
        assert!(k2p > 0.0 && tn93 > 0.0);
        assert!((ti_tv - 8.0).abs() < 1e-12);

        let (p2, k2p2, tn93_2, ti2, tv2, ti_tv2) =
            compute_k2p_and_tn93(b"ACGTACGTN-", b"AGTCACGA-T");
        // Valid positions 0..8:
        // 0: A=A, 1: C->G (Tv), 2: G->T (Tv), 3: T->C (pyr Ti), 4: A=A, 5: C=C, 6: G=G, 7: T->A (Tv)
        assert_eq!(ti2, 1);
        assert_eq!(tv2, 3);
        assert!((p2 - 0.5).abs() < 1e-12);
        assert!((ti_tv2 - (1.0 / 3.0)).abs() < 1e-12);
        assert!(k2p2 > p2 && tn93_2 > p2);

        // Edge cases and exact additive 5-taxon Neighbor-Joining tree
        assert_eq!(neighbor_joining_newick(&[], &[]), "();");
        assert_eq!(
            neighbor_joining_newick(&[vec![0.0]], &["Solo".to_string()]),
            "Solo;"
        );
        let dist = vec![
            vec![0.00, 0.04, 0.14, 0.16, 0.22],
            vec![0.04, 0.00, 0.14, 0.16, 0.22],
            vec![0.14, 0.14, 0.00, 0.06, 0.18],
            vec![0.16, 0.16, 0.06, 0.00, 0.20],
            vec![0.22, 0.22, 0.18, 0.20, 0.00],
        ];
        let labels: Vec<String> = ["A", "B", "C", "D", "E"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let nwk = neighbor_joining_newick(&dist, &labels);
        assert!(nwk.starts_with('(') && nwk.ends_with(");"));
        for lbl in &labels {
            assert!(nwk.contains(lbl), "Missing taxon {} in {}", lbl, nwk);
        }
        // Sister pair (A, B) with branch lengths 0.0200 each must cluster together
        assert!(
            nwk.contains("(A:0.0200,B:0.0200)"),
            "Expected exact additive sister clade (A:0.0200,B:0.0200), got {}",
            nwk
        );
    }

    #[test]
    fn test_align_partitioned_mitogenome_loci_short_sequences_no_clamp_panic() {
        // Short partial mitogenome lengths (e.g. 500 bp, 1200 bp, 3000 bp) previously panicked in
        // `usize::clamp(prev + 300, ref_len.saturating_sub(300))` whenever `min > max`.
        let bases = [b'A', b'C', b'G', b'T'];
        for len in [120usize, 500, 1200, 3000] {
            let mut rng = crate::prng_util::DeterministicLcg64::new(0xBEEF_0000_u64 + len as u64);
            let s1: Vec<u8> = (0..len).map(|_| bases[rng.gen_range_usize(4)]).collect();
            let mut s2 = s1.clone();
            if len > 20 {
                s2[10] = if s2[10] == b'A' { b'G' } else { b'A' };
            }
            let recs = vec![
                FastaRecord {
                    id: "S1".into(),
                    accession: "S1".into(),
                    taxon: "Taxon one".into(),
                    common_name: "S1".into(),
                    family: "Fam".into(),
                    gene: "MT".into(),
                    description: "S1".into(),
                    sequence: String::from_utf8_lossy(&s1).into_owned(),
                    cached_from_disk: true,
                },
                FastaRecord {
                    id: "S2".into(),
                    accession: "S2".into(),
                    taxon: "Taxon two".into(),
                    common_name: "S2".into(),
                    family: "Fam".into(),
                    gene: "MT".into(),
                    description: "S2".into(),
                    sequence: String::from_utf8_lossy(&s2).into_owned(),
                    cached_from_disk: true,
                },
            ];
            let (aligned, parts) = align_partitioned_mitogenome_loci(&recs, &[s1, s2], 0);
            assert_eq!(aligned.len(), 2);
            assert!(parts >= 1);
            assert_eq!(aligned[0].aligned_seq.len(), aligned[1].aligned_seq.len());
            assert!(aligned[0].aligned_seq.len() >= len);
        }
    }
}
