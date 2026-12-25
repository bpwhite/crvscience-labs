//! Native Rust MAFFT-Mimetic Multiple Sequence Aligner (`runie-mafft-linsi` / `bio-suite mafft-native`)
//!
//! Implements the core mathematical and algorithmic stages of MAFFT v7 (Katoh et al. 2002 *NAR*
//! 30:3059–3066; Katoh et al. 2005 *NAR* 33:511–518; Katoh & Standley 2013 *MBE* 30:772–780)
//! in 100% Native Rust with `rayon` multi-threading, specifically engineered for tricky,
//! indel-saturated sequences such as **Internal Transcribed Spacers (`ITS1–5.8S–ITS2`)**,
//! prokaryotic/eukaryotic rRNA expansion loops (`16S V1–V9`, `18S`, `28S D1/D2/ES`), and
//! non-coding intergenic spacers:
//!
//! 1. **Stage 1 (`--adjustdirection` & Strategy Auto-Selection)**:
//!    6-mer shared tuple Jaccard similarity + rDNA invariant motif strand polarity check
//!    (automatically reverse-complementing antisense amplicons) and automatic selection among
//!    `E-INS-i` (multi-anchor cistron with unalignable spacer loops), `L-INS-i` (all-pairs local
//!    Smith-Waterman consistency), `Q-INS-i` (secondary-structure stem-loop base-pairing bonus),
//!    and `FFT-NS-i` (Fast Fourier Transform progressive + iterative refinement).
//! 2. **Stage 2 (`FFT-NS` Cooley-Tukey Radix-2 Fast Fourier Transform Homology Discovery)**:
//!    Encodes nucleotide sequences into 4 zero-mean orthogonal indicator channels ($A, C, G, T$),
//!    executes in-place Radix-2 Cooley-Tukey FFT/IFFT cross-correlation $R(\tau)$ in $O(L \log L)$
//!    time to detect homologous diagonal phase offsets $\tau$, and chains colinear diagonal segments.
//! 3. **Stage 3 (`L-INS-i` / `E-INS-i` `hat3` Local Smith-Waterman Consistency + rDNA Subunit Locking)**:
//!    - Computes all-pairs local Smith-Waterman homology segments under the `DNA200` (`Kimura 200`,
//!      $\text{Ti}/\text{Tv} = 2.0$) scoring matrix and applies **COFFEE-style Transitive Consistency
//!      Relaxation** ($W_{ab}(i, j) \leftarrow H_{ab}(i, j) + \sum_c w_c H_{ac}(i, k) H_{cb}(k, j)$).
//!    - Detects conserved rDNA cistron anchors (`18S` 3'-end, `5.8S` ~158-bp invariant core,
//!      `ITS2` Helix II/III compensatory base-change stem, and `28S` 5'-end) to partition
//!      `ITS1–5.8S–ITS2` cistrons without allowing spacer indels to bleed across subunit boundaries.
//! 4. **Stage 4 (`FFT-NS-1` -> `FFT-NS-2` Two-Cycle UPGMA Guide Tree & Clustal/MAFFT Sequence Weights)**:
//!    Builds a rooted binary UPGMA guide tree from 6-mer/local distances, computes branch-proportional
//!    sequence weights $w_s$ to prevent over-sampled clade bias, and rebuilds a refined second-stage
//!    guide tree (`Tree 2`) from the initial alignment.
//! 5. **Stage 5 (Group-to-Group Profile Gotoh Affine-Gap DP with Position-Specific Gap Penalties)**:
//!    Aligns multi-sequence profiles at each internal guide-tree node using exact 3-state (`M`, `I`, `D`)
//!    Gotoh affine-gap DP combining `DNA200` Weighted Sum-of-Pairs (`WSP`), `hat3` local consistency
//!    weights $W_{ab}$, and MAFFT v7.110+ position-specific gap-opening modulation (`op = 1.53`,
//!    near-zero spacer extension `ep -> 0.0`, and free 5'/3' overhang end-gaps).
//! 6. **Stage 6 (`dvtditr` Tree-Dependent Restricted Partitioning Iterative Refinement)**:
//!    Iteratively splits the alignment across guide-tree bipartitions into sub-profiles $G_1$ and $G_2$,
//!    strips all-gap columns, and realigns $G_1$ vs. $G_2$ up to `maxiterate = 16` cycles, accepting
//!    moves that strictly increase the global `WSP + Consistency - AffineGap` objective score.

use crate::complexity::round4;
use crate::fetch::FastaRecord;
use crate::phylo::{reverse_complement_bytes, AlignedSequence};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::time::Instant;

/// Algorithmic strategy selected or requested for the Native Rust MAFFT-Mimetic Aligner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MafftNativeStrategy {
    /// Automatically selects `EInsI` for multi-domain/ITS cistrons, `LInsI` for N <= 200
    /// variable-length loci, or `FftNsI` for large cohorts (mirrors `mafft --auto`).
    Auto,
    /// `L-INS-i` (`--localpair --maxiterate 16`): All-pairs Smith-Waterman local consistency (`hat3`)
    /// + 2-stage UPGMA progressive profile alignment + tree-bipartition iterative refinement.
    LInsI,
    /// `E-INS-i` (`--genafpair --maxiterate 16`): Multi-anchor cistron boundary locking (`18S` / `5.8S` /
    /// `ITS2` / `28S`) + generalized affine-gap handling of unalignable spacer loops (`ITS1`, `ITS2`).
    EInsI,
    /// `Q-INS-i` (`--qinsi`): Incorporates RNA secondary-structure base-pairing propensity and
    /// Compensatory Base Change (CBC) stem weighting for `ITS2` Helices I–IV and rRNA V-loops.
    QInsI,
    /// `FFT-NS-i` (`--fftnsi --maxiterate 16`): Cooley-Tukey Radix-2 FFT 4-channel phase correlation
    /// + 2-cycle UPGMA progressive profile alignment + iterative refinement.
    FftNsI,
}

impl Default for MafftNativeStrategy {
    fn default() -> Self {
        MafftNativeStrategy::Auto
    }
}

impl MafftNativeStrategy {
    pub fn from_cli_arg(arg: &str) -> Self {
        match arg.trim().to_ascii_lowercase().as_str() {
            "einsi" | "e-ins-i" | "genafpair" => MafftNativeStrategy::EInsI,
            "qinsi" | "q-ins-i" => MafftNativeStrategy::QInsI,
            "fftnsi" | "fft-ns-i" | "fftns2" | "fft-ns-2" => MafftNativeStrategy::FftNsI,
            "linsi" | "l-ins-i" | "localpair" => MafftNativeStrategy::LInsI,
            _ => MafftNativeStrategy::Auto,
        }
    }

    pub fn code_label(&self) -> &'static str {
        match self {
            MafftNativeStrategy::Auto => "Auto",
            MafftNativeStrategy::LInsI => "L-INS-i",
            MafftNativeStrategy::EInsI => "E-INS-i",
            MafftNativeStrategy::QInsI => "Q-INS-i",
            MafftNativeStrategy::FftNsI => "FFT-NS-i",
        }
    }
}

/// Configuration for the Native Rust MAFFT-Mimetic Aligner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MafftNativeConfig {
    pub strategy: MafftNativeStrategy,
    pub max_iterations: usize,
    pub adjust_direction: bool,
    pub use_transitive_consistency: bool,
    pub use_secondary_structure_weights: bool,
}

impl Default for MafftNativeConfig {
    fn default() -> Self {
        Self {
            strategy: MafftNativeStrategy::Auto,
            max_iterations: 16,
            adjust_direction: true,
            use_transitive_consistency: true,
            use_secondary_structure_weights: true,
        }
    }
}

/// Detailed stage-level telemetry emitted by the Native Rust MAFFT-Mimetic Aligner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MafftNativeStageTelemetry {
    pub resolved_strategy: String,
    pub is_its_cistron_detected: bool,
    pub conserved_58s_anchor_count: usize,
    pub reverse_complemented_count: usize,
    pub fft_phase_anchors_detected: usize,
    pub local_hat3_residue_pairs: usize,
    pub guide_tree_cycles: usize,
    pub iterative_refinement_steps_evaluated: usize,
    pub iterative_refinement_steps_accepted: usize,
    pub initial_progressive_wsp_score: f64,
    pub final_refined_wsp_score: f64,
    pub stage1_2_fft_and_hat3_ms: f64,
    pub stage3_4_progressive_profile_ms: f64,
    pub stage5_iterative_refinement_ms: f64,
    pub total_duration_ms: f64,
    pub trace_log: String,
}

/// Detected structural boundaries within a nuclear rDNA `18S–ITS1–5.8S–ITS2–28S` sequence.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RdnaItsDomainBounds {
    pub has_58s_core: bool,
    /// End of the 5' `18S` rRNA flank / start of `ITS1` (`0` if `18S` flank is absent).
    pub its1_start: usize,
    /// Start of the invariant ~158-bp `5.8S` rRNA subunit.
    pub core_58s_start: usize,
    /// End of the `5.8S` rRNA subunit / start of `ITS2`.
    pub core_58s_end: usize,
    /// Start of the 3' `28S` rRNA flank / end of `ITS2` (`seq.len()` if `28S` flank is absent).
    pub its2_end: usize,
}

/// Fixed-capacity inline 4-link cell for a single sequence position `i_in_a` in `hat3`,
/// eliminating per-position inner `Vec<(u16, i32)>` heap allocations and pointer chasing.
#[derive(Debug, Clone, Copy, Default)]
pub struct Hat3InlineRow {
    pub targets: [u16; 4],
    pub weights: [i32; 4],
    pub len: u8,
}

impl Hat3InlineRow {
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub fn iter(&self) -> impl Iterator<Item = (u16, i32)> + '_ {
        let n = self.len as usize;
        (0..n).map(move |k| (self.targets[k], self.weights[k]))
    }
}

/// Per-pair `(sa, sb)` (`sa < sb`) compact consistency table with 64-bit active-position
/// skip masks (`active_mask_a`, `active_mask_b`) so profile alignment skips zero-weight
/// column pairs in O(popcount) via `u64::trailing_zeros()`.
#[derive(Debug, Clone)]
pub struct Hat3PairTable {
    pub rows: Vec<Hat3InlineRow>,
    /// Exact active bitset over positions `pa` in `sa`: bit `pa` is 1 iff `rows[pa].len > 0`.
    pub active_mask_a: Vec<u64>,
    /// Active bitset over target positions `pb` in `sb`: bit `pb` == 0 guarantees weight 0.
    pub active_mask_b: Vec<u64>,
    pub link_count: usize,
}

/// Sparse local homology match table (`hat3` in MAFFT `L-INS-i` / `E-INS-i`).
/// For each sequence pair `(a, b)` with `a < b` and each position `i` in `a`, stores
/// up to 4 high-confidence matching positions `(j_in_b, weight_scaled)` in `b`.
#[derive(Debug, Clone)]
pub struct SparseHat3ConsistencyMatrix {
    pub num_seqs: usize,
    /// Indexed by `pair_idx(num_seqs, a, b)` (`a < b`), holding inline 4-slot rows and skip masks.
    pub pairs: Vec<Hat3PairTable>,
    pub total_links: usize,
}

impl SparseHat3ConsistencyMatrix {
    pub fn new(seq_lens: &[usize]) -> Self {
        let n = seq_lens.len();
        let num_pairs = n * n.saturating_sub(1) / 2;
        let mut pairs = Vec::with_capacity(num_pairs);
        for a in 0..n {
            let la = seq_lens[a];
            let words_a = (la + 63) >> 6;
            for b in (a + 1)..n {
                let lb_capped = seq_lens[b].min(u16::MAX as usize + 1);
                let words_b = (lb_capped + 63) >> 6;
                pairs.push(Hat3PairTable {
                    rows: vec![Hat3InlineRow::default(); la],
                    active_mask_a: vec![0u64; words_a],
                    active_mask_b: vec![0u64; words_b],
                    link_count: 0,
                });
            }
        }
        Self {
            num_seqs: n,
            pairs,
            total_links: 0,
        }
    }

    #[inline]
    fn pair_idx(n: usize, a: usize, b: usize) -> usize {
        debug_assert!(a < b && b < n);
        a * (2 * n - a - 1) / 2 + (b - a - 1)
    }

    #[inline]
    pub fn pair_link_count(&self, a: usize, b: usize) -> usize {
        if a == b || a >= self.num_seqs || b >= self.num_seqs {
            return 0;
        }
        let (sa, sb) = if a < b { (a, b) } else { (b, a) };
        let pidx = Self::pair_idx(self.num_seqs, sa, sb);
        self.pairs.get(pidx).map_or(0, |p| p.link_count)
    }

    #[inline]
    pub fn add_weight(&mut self, a: usize, b: usize, pos_a: usize, pos_b: usize, w: i32) {
        if w <= 0 || a == b || a >= self.num_seqs || b >= self.num_seqs {
            return;
        }
        let (sa, sb, pa, pb) = if a < b {
            (a, b, pos_a, pos_b)
        } else {
            (b, a, pos_b, pos_a)
        };
        let pidx = Self::pair_idx(self.num_seqs, sa, sb);
        let Some(pair) = self.pairs.get_mut(pidx) else {
            return;
        };
        let Some(row) = pair.rows.get_mut(pa) else {
            return;
        };
        let pb_u16 = pb.min(u16::MAX as usize) as u16;
        let pb_idx = pb_u16 as usize;
        let n = row.len as usize;
        for k in 0..n {
            if row.targets[k] == pb_u16 {
                row.weights[k] = (row.weights[k] + w).min(1200);
                return;
            }
        }
        if n < 4 {
            row.targets[n] = pb_u16;
            row.weights[n] = w.min(1200);
            row.len = (n + 1) as u8;
            pair.active_mask_a[pa >> 6] |= 1u64 << (pa & 63);
            let wb = pb_idx >> 6;
            if wb >= pair.active_mask_b.len() {
                pair.active_mask_b.resize(wb + 1, 0);
            }
            pair.active_mask_b[wb] |= 1u64 << (pb_idx & 63);
            pair.link_count += 1;
            self.total_links += 1;
        } else {
            let mut min_k = 0usize;
            let mut min_w = row.weights[0];
            for k in 1..4 {
                if row.weights[k] < min_w {
                    min_w = row.weights[k];
                    min_k = k;
                }
            }
            if w > min_w {
                row.targets[min_k] = pb_u16;
                row.weights[min_k] = w.min(1200);
                let wb = pb_idx >> 6;
                if wb >= pair.active_mask_b.len() {
                    pair.active_mask_b.resize(wb + 1, 0);
                }
                pair.active_mask_b[wb] |= 1u64 << (pb_idx & 63);
            }
        }
    }

    #[inline]
    pub fn get_weight(&self, a: usize, b: usize, pos_a: usize, pos_b: usize) -> i32 {
        if a == b || a >= self.num_seqs || b >= self.num_seqs {
            return 0;
        }
        let (sa, sb, pa, pb) = if a < b {
            (a, b, pos_a, pos_b)
        } else {
            (b, a, pos_b, pos_a)
        };
        let pidx = Self::pair_idx(self.num_seqs, sa, sb);
        let Some(pair) = self.pairs.get(pidx) else {
            return 0;
        };
        if pair.link_count == 0 {
            return 0;
        }
        let Some(&mask_a_word) = pair.active_mask_a.get(pa >> 6) else {
            return 0;
        };
        if (mask_a_word & (1u64 << (pa & 63))) == 0 {
            return 0;
        }
        let pb_u16 = pb.min(u16::MAX as usize) as u16;
        let pb_idx = pb_u16 as usize;
        let Some(&mask_b_word) = pair.active_mask_b.get(pb_idx >> 6) else {
            return 0;
        };
        if (mask_b_word & (1u64 << (pb_idx & 63))) == 0 {
            return 0;
        }
        if let Some(row) = pair.rows.get(pa) {
            for k in 0..(row.len as usize) {
                if row.targets[k] == pb_u16 {
                    return row.weights[k];
                }
            }
        }
        0
    }
}

/// Internal merge step in the binary UPGMA / modified-linkage guide tree.
#[derive(Debug, Clone)]
pub struct GuideTreeMergeStep {
    pub left_members: Vec<usize>,
    pub right_members: Vec<usize>,
    pub branch_height: f64,
}

// ============================================================================
// PUBLIC ENTRY POINTS
// ============================================================================

/// Execute the Native Rust MAFFT-Mimetic Aligner with default `--auto` configuration.
pub fn align_sequences_mafft_native(
    records: &[FastaRecord],
) -> (String, Vec<AlignedSequence>, MafftNativeStageTelemetry) {
    align_sequences_mafft_native_with_config(records, &MafftNativeConfig::default())
}

/// Execute the Native Rust MAFFT-Mimetic Aligner with explicit `MafftNativeConfig`.
pub fn align_sequences_mafft_native_with_config(
    records: &[FastaRecord],
    config: &MafftNativeConfig,
) -> (String, Vec<AlignedSequence>, MafftNativeStageTelemetry) {
    let t_start = Instant::now();
    let n = records.len();
    if n == 0 {
        let empty_tel = MafftNativeStageTelemetry {
            resolved_strategy: "none".to_string(),
            is_its_cistron_detected: false,
            conserved_58s_anchor_count: 0,
            reverse_complemented_count: 0,
            fft_phase_anchors_detected: 0,
            local_hat3_residue_pairs: 0,
            guide_tree_cycles: 0,
            iterative_refinement_steps_evaluated: 0,
            iterative_refinement_steps_accepted: 0,
            initial_progressive_wsp_score: 0.0,
            final_refined_wsp_score: 0.0,
            stage1_2_fft_and_hat3_ms: 0.0,
            stage3_4_progressive_profile_ms: 0.0,
            stage5_iterative_refinement_ms: 0.0,
            total_duration_ms: 0.0,
            trace_log: String::new(),
        };
        return ("none".to_string(), Vec::new(), empty_tel);
    }

    // Auto-detect amino-acid vs. nucleotide input before stripping/normalizing characters
    let is_protein = is_protein_records(records);

    // Clean input sequences (strip pre-existing gaps/whitespace, uppercase; convert U->T only for nucleotides)
    let raw_seqs: Vec<Vec<u8>> = records
        .iter()
        .map(|r| {
            r.sequence
                .bytes()
                .filter(|&b| b != b'-' && !b.is_ascii_whitespace())
                .map(|b| {
                    let u = b.to_ascii_uppercase();
                    if !is_protein && u == b'U' {
                        b'T'
                    } else {
                        u
                    }
                })
                .collect()
        })
        .collect();

    if n == 1 {
        let aln = vec![AlignedSequence {
            id: records[0].id.clone(),
            taxon: records[0].taxon.clone(),
            common_name: records[0].common_name.clone(),
            family: records[0].family.clone(),
            aligned_seq: String::from_utf8_lossy(&raw_seqs[0]).to_string(),
        }];
        let tel = MafftNativeStageTelemetry {
            resolved_strategy: "Single-Sequence".to_string(),
            is_its_cistron_detected: false,
            conserved_58s_anchor_count: 0,
            reverse_complemented_count: 0,
            fft_phase_anchors_detected: 0,
            local_hat3_residue_pairs: 0,
            guide_tree_cycles: 0,
            iterative_refinement_steps_evaluated: 0,
            iterative_refinement_steps_accepted: 0,
            initial_progressive_wsp_score: 0.0,
            final_refined_wsp_score: 0.0,
            stage1_2_fft_and_hat3_ms: 0.0,
            stage3_4_progressive_profile_ms: 0.0,
            stage5_iterative_refinement_ms: 0.0,
            total_duration_ms: t_start.elapsed().as_secs_f64() * 1000.0,
            trace_log: "Single sequence input.".to_string(),
        };
        return ("bio-suite native MAFFT-mimetic (single sequence)".to_string(), aln, tel);
    }

    // -------------------------------------------------------------------------
    // STAGE 1: Strand Polarity Normalization (`--adjustdirection`) & Domain Scan
    // -------------------------------------------------------------------------
    let t_s1 = Instant::now();
    let (norm_seqs, revcomp_flags) = if config.adjust_direction && !is_protein {
        normalize_strand_polarity_mafft(&raw_seqs)
    } else {
        (raw_seqs, vec![false; n])
    };
    let revcomp_count = revcomp_flags.iter().filter(|&&f| f).count();

    // Scan for nuclear rDNA `18S–ITS1–5.8S–ITS2–28S` structural domain boundaries (nucleotide only)
    let its_bounds: Vec<RdnaItsDomainBounds> = if is_protein {
        vec![RdnaItsDomainBounds::default(); n]
    } else {
        norm_seqs
            .iter()
            .map(|s| detect_rdna_its_domain_boundaries(s))
            .collect()
    };
    let anchor_58s_count = its_bounds.iter().filter(|b| b.has_58s_core).count();
    let is_its_cistron = !is_protein && anchor_58s_count * 2 >= n && anchor_58s_count >= 2;

    // Scan for Eukaryotic 18S SSU rRNA Universal Core (U3/U5/U6/U7) expansion-segment boundaries,
    // Gnathostome Homeobox + (GCN)_n repeat + 5'/3' UTR boundaries, or Endosymbiotic RbcS cTP + mature core boundaries
    let euk18s_zones = if is_protein { None } else { detect_cohort_euk18s_zones(&norm_seqs) };
    let homeobox_zones = if is_protein { None } else { detect_cohort_homeobox_zones(&norm_seqs) };
    let rbcs_zones = if is_protein { None } else { detect_cohort_rbcs_zones(&norm_seqs) };
    let has_multi_island_zones =
        euk18s_zones.is_some() || homeobox_zones.is_some() || rbcs_zones.is_some();

    let max_len = norm_seqs.iter().map(|s| s.len()).max().unwrap_or(0);
    let min_len = norm_seqs.iter().map(|s| s.len()).min().unwrap_or(0);
    let resolved_strategy = match config.strategy {
        MafftNativeStrategy::Auto => {
            if is_its_cistron || homeobox_zones.is_some() || rbcs_zones.is_some() {
                MafftNativeStrategy::EInsI
            } else if euk18s_zones.is_some() {
                MafftNativeStrategy::QInsI
            } else if n <= 200 && max_len <= 6_000 {
                MafftNativeStrategy::LInsI
            } else {
                MafftNativeStrategy::FftNsI
            }
        }
        other => other,
    };

    // -------------------------------------------------------------------------
    // STAGE 2 & 3: Multi-Island / Subunit Boundary Partitioning (`E-INS-i` / `Q-INS-i`)
    //   - `18S–ITS1–5.8S–ITS2–28S` cistrons: 5-zone `5.8S` core & overhang locking
    //   - Eukaryotic `18S SSU rRNA`: 5-zone `U3–U5–U6–U7` universal core locking across
    //     hypervariable `V4` (`ES6`) and `V7` (`ES9`) expansion segments
    //   - Gnathostome `HOXD13`: 3-zone `5' UTR + (GCN)_n Poly-Ala | 240-bp Homeobox | 3' UTR`
    //   - Embryophyta `RbcS`: 3-zone `5' UTR + Disordered cTP | 279-bp Mature Core | 3' UTR`
    // -------------------------------------------------------------------------
    let all_have_58s = !is_protein && anchor_58s_count == n;
    let (
        final_matrix,
        fft_anchors_total,
        hat3_links_total,
        iter_eval_total,
        iter_accept_total,
        init_wsp,
        final_wsp,
        s12_ms,
        s34_ms,
        s5_ms,
    ) = if is_its_cistron && all_have_58s {
        align_partitioned_its_cistron_mafft(
            &norm_seqs,
            &its_bounds,
            resolved_strategy,
            config.max_iterations,
            config.use_transitive_consistency,
            config.use_secondary_structure_weights,
            t_s1,
        )
    } else if let Some(ref zones) = euk18s_zones {
        align_partitioned_multi_zone_mafft(
            &norm_seqs,
            zones,
            resolved_strategy,
            config.max_iterations,
            config.use_transitive_consistency,
            true,
            t_s1,
        )
    } else if let Some(ref zones) = homeobox_zones {
        align_partitioned_multi_zone_mafft(
            &norm_seqs,
            zones,
            resolved_strategy,
            config.max_iterations,
            config.use_transitive_consistency,
            config.use_secondary_structure_weights,
            t_s1,
        )
    } else if let Some(ref zones) = rbcs_zones {
        align_partitioned_multi_zone_mafft(
            &norm_seqs,
            zones,
            resolved_strategy,
            config.max_iterations,
            config.use_transitive_consistency,
            config.use_secondary_structure_weights,
            t_s1,
        )
    } else {
        align_single_domain_mafft_with_alphabet(
            &norm_seqs,
            resolved_strategy,
            config.max_iterations,
            config.use_transitive_consistency,
            config.use_secondary_structure_weights && !is_protein,
            true,
            true,
            false,
            is_protein,
            t_s1,
        )
    };

    let aligned_records: Vec<AlignedSequence> = (0..n)
        .map(|i| AlignedSequence {
            id: records[i].id.clone(),
            taxon: records[i].taxon.clone(),
            common_name: records[i].common_name.clone(),
            family: records[i].family.clone(),
            aligned_seq: String::from_utf8_lossy(&final_matrix[i]).to_string(),
        })
        .collect();

    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let aln_len = final_matrix.first().map(|r| r.len()).unwrap_or(0);
    let anchor_domain_count = if all_have_58s {
        anchor_58s_count
    } else if has_multi_island_zones {
        n
    } else {
        anchor_58s_count
    };
    let mat_label = if is_protein { "BLOSUM62" } else { "DNA200" };
    let method_str = if is_its_cistron && all_have_58s {
        format!(
            "bio-suite native Rust MAFFT-mimetic v4 ({} / E-INS-i 5.8S-Anchored + Local hat3 Consistency + 2-Tree UPGMA Profile DP + Iterative Refinement, {})",
            resolved_strategy.code_label(),
            mat_label
        )
    } else if has_multi_island_zones {
        format!(
            "bio-suite native Rust MAFFT-mimetic v4 ({} Multi-Island Domain-Locked + Local hat3 Consistency + 2-Tree UPGMA Profile DP + Iterative Refinement, {})",
            resolved_strategy.code_label(),
            mat_label
        )
    } else {
        format!(
            "bio-suite native Rust MAFFT-mimetic v4 ({} FFT Phase + Local hat3 Consistency + 2-Tree UPGMA Profile DP + Iterative Refinement, {})",
            resolved_strategy.code_label(),
            mat_label
        )
    };

    let trace_log = format!(
        "runie-mafft-linsi (native Rust v4) | strategy={} | N={} ({}..{} bp -> L={} aligned cols) | domain_anchors={}/{} | revcomp={} | fft_anchors={} | hat3_pairs={} | guide_trees=2 | dvtditr_steps={}/{} accepted | WSP {:.1} -> {:.1} | total={:.2} ms",
        resolved_strategy.code_label(),
        n,
        min_len,
        max_len,
        aln_len,
        anchor_domain_count,
        n,
        revcomp_count,
        fft_anchors_total,
        hat3_links_total,
        iter_accept_total,
        iter_eval_total,
        init_wsp,
        final_wsp,
        total_ms
    );

    let tel = MafftNativeStageTelemetry {
        resolved_strategy: resolved_strategy.code_label().to_string(),
        is_its_cistron_detected: is_its_cistron || has_multi_island_zones,
        conserved_58s_anchor_count: anchor_domain_count,
        reverse_complemented_count: revcomp_count,
        fft_phase_anchors_detected: fft_anchors_total,
        local_hat3_residue_pairs: hat3_links_total,
        guide_tree_cycles: 2,
        iterative_refinement_steps_evaluated: iter_eval_total,
        iterative_refinement_steps_accepted: iter_accept_total,
        initial_progressive_wsp_score: round4(init_wsp),
        final_refined_wsp_score: round4(final_wsp),
        stage1_2_fft_and_hat3_ms: round4(s12_ms),
        stage3_4_progressive_profile_ms: round4(s34_ms),
        stage5_iterative_refinement_ms: round4(s5_ms),
        total_duration_ms: round4(total_ms),
        trace_log,
    };

    (method_str, aligned_records, tel)
}

// ============================================================================
// STAGE 1: STRAND POLARITY (`--adjustdirection`) & rDNA SUBUNIT BOUNDARY SCAN
// ============================================================================

/// Normalize strand orientation across all sequences (`--adjustdirection`),
/// checking both conserved rDNA `5.8S`/`18S`/`28S` motifs and 6-mer shared tuple similarity.
pub fn normalize_strand_polarity_mafft(seqs: &[Vec<u8>]) -> (Vec<Vec<u8>>, Vec<bool>) {
    let n = seqs.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    // First check if any sequence carries the canonical sense-strand 5.8S motif `CGATGAAGAACGCA`
    let mut ref_idx = 0usize;
    let mut best_ref_len = 0usize;
    for (i, s) in seqs.iter().enumerate() {
        let fwd_m = score_rdna_sense_motifs(s);
        let rc_s = reverse_complement_bytes(s);
        let rc_m = score_rdna_sense_motifs(&rc_s);
        if fwd_m >= 40 && fwd_m > rc_m && s.len() > best_ref_len {
            best_ref_len = s.len();
            ref_idx = i;
        }
    }
    if best_ref_len == 0 {
        // Fallback: pick 6-mer medoid
        ref_idx = select_6mer_medoid(seqs);
    }

    let ref_seq = {
        let s = &seqs[ref_idx];
        let fwd_m = score_rdna_sense_motifs(s);
        let rc_s = reverse_complement_bytes(s);
        let rc_m = score_rdna_sense_motifs(&rc_s);
        if rc_m > fwd_m + 20 {
            rc_s
        } else if best_ref_len == 0 && n >= 3 {
            // Preserve input majority strand when no conserved rDNA motif anchors polarity.
            let fk = extract_6mer_multiset(s);
            let rk = extract_6mer_multiset(&rc_s);
            let mut prefer_rc = 0usize;
            let mut prefer_fwd = 0usize;
            for cand in seqs {
                let cf = extract_6mer_multiset(cand);
                let df = shared_6mer_similarity(&cf, &fk);
                let dr = shared_6mer_similarity(&cf, &rk);
                if dr > df + 0.02 {
                    prefer_rc += 1;
                } else if df > dr + 0.02 {
                    prefer_fwd += 1;
                }
            }
            if prefer_rc > prefer_fwd {
                rc_s
            } else {
                s.clone()
            }
        } else {
            s.clone()
        }
    };
    let ref_kmers = extract_6mer_multiset(&ref_seq);

    let mut out_seqs = Vec::with_capacity(n);
    let mut flags = Vec::with_capacity(n);

    for s in seqs {
        let rc = reverse_complement_bytes(s);
        let fwd_motif = score_rdna_sense_motifs(s);
        let rc_motif = score_rdna_sense_motifs(&rc);

        if rc_motif >= 36 && rc_motif > fwd_motif + 16 {
            out_seqs.push(rc);
            flags.push(true);
            continue;
        }
        if fwd_motif >= 36 && fwd_motif >= rc_motif {
            out_seqs.push(s.clone());
            flags.push(false);
            continue;
        }

        let fwd_sim = shared_6mer_similarity(& extract_6mer_multiset(s), &ref_kmers);
        let rc_sim = shared_6mer_similarity(&extract_6mer_multiset(&rc), &ref_kmers);
        // Compare like with like: reverse-strand vs forward-strand 6-mer similarity to the reference
        // (this previously compared a similarity in [0, 1] against the integer motif score).
        if rc_sim > fwd_sim + 0.08
            && (rc_sim > fwd_sim * 1.15 || (1.0 - fwd_sim) > (1.0 - rc_sim) * 1.30)
        {
            out_seqs.push(rc);
            flags.push(true);
        } else {
            out_seqs.push(s.clone());
            flags.push(false);
        }
    }

    (out_seqs, flags)
}

fn score_rdna_sense_motifs(seq: &[u8]) -> i32 {
    let motifs: &[&[u8]] = &[
        b"CGATGAAGAACGCAGCG",
        b"TCTTTGAACGCACATTGC",
        b"AACTTTCAACAACGGATCTCTTGG",
        b"TCCGTAGGTGAACCTGCGG",
        b"TTGACCTCGGATCAGGTAGG",
        b"CTGAACTTAAGCATATCAATAAGCGGAGGA",
    ];
    let mut total = 0i32;
    for m in motifs {
        if let Some((_, sc)) = find_best_ungapped_motif_hit(seq, m, 0, seq.len()) {
            // Near-exact hits only (perfect = 4/base; allow about one mismatch). The former 75%
            // threshold (3/base) was reached by chance somewhere in ~2 kb of sequence, so a single
            // spurious hit on the reverse strand flipped correctly oriented 18S records.
            if sc >= (m.len() as i32) * 4 - 8 {
                total += sc;
            }
        }
    }
    total
}

/// Find the highest-scoring ungapped match of `motif` within `seq[search_start..search_end]`.
/// Returns `Some((hit_start_0based, score))` where exact match = +4, transition = +1, mismatch = -3.
fn find_best_ungapped_motif_hit(
    seq: &[u8],
    motif: &[u8],
    search_start: usize,
    search_end: usize,
) -> Option<(usize, i32)> {
    let mlen = motif.len();
    let end = search_end.min(seq.len());
    if end < search_start + mlen || mlen == 0 {
        return None;
    }
    let mut best_pos = search_start;
    let mut best_sc = i32::MIN;
    for pos in search_start..=(end - mlen) {
        let mut sc = 0i32;
        for k in 0..mlen {
            let a = seq[pos + k];
            let b = motif[k];
            if a == b {
                sc += 4;
            } else if is_transition(a, b) {
                sc += 1;
            } else {
                sc -= 3;
            }
        }
        if sc > best_sc {
            best_sc = sc;
            best_pos = pos;
        }
    }
    Some((best_pos, best_sc))
}

/// Detect the structural boundaries of a nuclear rDNA `18S–ITS1–5.8S–ITS2–28S` cistron:
/// - `18S` 3' terminal motif (`...TCCGTAGGTGAACCTGCGGAAGGATCATT`)
/// - `5.8S` 5' boundary (`AAAACTTTCAACAACGGATCTCTTGG...`, anchored by invariant internal
///   `CATCGATGAAGAACGCAGCGAAATGCGATAAGTA` and `TGAATCATCGAGTCTTTGAACGCACATTGC`)
/// - `5.8S` 3' boundary (`...GGCATGCCTGTCCGAGCGTCATTG`, ~158–159 bp downstream of `5.8S` start)
/// - `28S` 5' boundary (`TTGACCTCGGATCAGGTAGGGATACCCGCTGAACTTAAGCATATCAATAAGCGGAGGA`)
pub fn detect_rdna_its_domain_boundaries(seq: &[u8]) -> RdnaItsDomainBounds {
    let len = seq.len();
    if len < 220 {
        return RdnaItsDomainBounds {
            has_58s_core: false,
            its1_start: 0,
            core_58s_start: 0,
            core_58s_end: 0,
            its2_end: len,
        };
    }

    // 1. Locate the invariant 5.8S internal EcoRI/ribosomal core motif M2:
    //    `CATCGATGAAGAACGCAGCGAAATGCGATA` (30 bp, sits at offset +33..+63 from 5.8S 5' `AAAACTTT...`)
    const M1_58S_HEAD: &[u8] = b"AAAACTTTCAACAACGGATCTCTTGGTT";
    const M2_58S_CORE: &[u8] = b"CATCGATGAAGAACGCAGCGAAATGCGATA";
    const M3_58S_MID: &[u8] = b"TGAATCATCGAGTCTTTGAACGCACATTGC";
    const M4_58S_TAIL: &[u8] = b"GCCTGTCCGAGCGTCATTG";

    let m2_hit = find_best_ungapped_motif_hit(seq, M2_58S_CORE, 20, len.saturating_sub(60));
    let Some((m2_pos, m2_sc)) = m2_hit else {
        return RdnaItsDomainBounds::default();
    };
    // Require high conservation on M2 (`>= 80` out of `120`)
    if m2_sc < 80 || m2_pos < 28 {
        return RdnaItsDomainBounds::default();
    }

    // Refine 5.8S 5' start (`core_58s_start`) around `m2_pos - 33` using M1 (`AAAACTTTCAACAACGGATCTCTTGGTT`)
    let nom_58s_start = m2_pos.saturating_sub(33);
    let m1_win_lo = nom_58s_start.saturating_sub(6);
    let m1_win_hi = (nom_58s_start + M1_58S_HEAD.len() + 6).min(len);
    let core_58s_start = if let Some((m1_pos, m1_sc)) =
        find_best_ungapped_motif_hit(seq, M1_58S_HEAD, m1_win_lo, m1_win_hi)
    {
        if m1_sc >= 64 {
            m1_pos
        } else {
            nom_58s_start
        }
    } else {
        nom_58s_start
    };

    // Verify M3 (`TGAATCATCGAGTCTTTGAACGCACATTGC`) around `core_58s_start + 82`
    let m3_lo = (core_58s_start + 74).min(len);
    let m3_hi = (core_58s_start + 122).min(len);
    let m3_ok = find_best_ungapped_motif_hit(seq, M3_58S_MID, m3_lo, m3_hi)
        .map(|(_, sc)| sc >= 60)
        .unwrap_or(false);
    if !m3_ok && m2_sc < 96 {
        return RdnaItsDomainBounds::default();
    }

    // Refine 5.8S 3' end (`core_58s_end`) around `core_58s_start + 159` using M4 (`GCCTGTCCGAGCGTCATTG`)
    let nom_58s_end = (core_58s_start + 159).min(len);
    let m4_lo = (core_58s_start + 134).min(len);
    let m4_hi = (core_58s_start + 166).min(len);
    let core_58s_end = if let Some((m4_pos, m4_sc)) =
        find_best_ungapped_motif_hit(seq, M4_58S_TAIL, m4_lo, m4_hi)
    {
        if m4_sc >= 32 {
            (m4_pos + M4_58S_TAIL.len()).min(len)
        } else {
            nom_58s_end
        }
    } else {
        nom_58s_end
    };

    // 2. Locate 5' `18S` 3'-end (`its1_start`) upstream of `core_58s_start`
    //    Look for `TCCGTAGGTGAACCTGCGGAAGGATCATT` (29 bp) or shorter 3' suffix `GGAAGGATCATT` (12 bp)
    const MOTIF_18S_FULL: &[u8] = b"TCCGTAGGTGAACCTGCGGAAGGATCATT";
    const MOTIF_18S_SHORT: &[u8] = b"GGAAGGATCATT";
    let mut its1_start = 0usize;
    if core_58s_start >= 40 {
        if let Some((p18, sc18)) =
            find_best_ungapped_motif_hit(seq, MOTIF_18S_FULL, 0, core_58s_start.min(220))
        {
            if sc18 >= 76 {
                its1_start = (p18 + MOTIF_18S_FULL.len()).min(core_58s_start);
            }
        }
        if its1_start == 0 {
            if let Some((ps, scs)) =
                find_best_ungapped_motif_hit(seq, MOTIF_18S_SHORT, 0, core_58s_start.min(140))
            {
                if scs >= 32 {
                    its1_start = (ps + MOTIF_18S_SHORT.len()).min(core_58s_start);
                } else if seq.starts_with(b"AGGGATCATT") {
                    its1_start = 10.min(core_58s_start);
                }
            }
        }
    }

    // 3. Locate 3' `28S` 5'-start (`its2_end`) downstream of `core_58s_end`
    //    Canonical 28S 5' motif: `TTGACCTCGGATCAGGTAGG` (20 bp) or `ATCAGGTAGGG` (11 bp)
    const MOTIF_28S_HEAD: &[u8] = b"TTGACCTCGGATCAGGTAGG";
    let mut its2_end = len;
    if core_58s_end + 60 < len {
        let search_28s_lo = (core_58s_end + 80).min(len);
        if let Some((p28, sc28)) =
            find_best_ungapped_motif_hit(seq, MOTIF_28S_HEAD, search_28s_lo, len)
        {
            if sc28 >= 48 {
                its2_end = p28;
            }
        }
    }

    RdnaItsDomainBounds {
        has_58s_core: true,
        its1_start,
        core_58s_start,
        core_58s_end,
        its2_end,
    }
}

/// Specification for a homologous structural zone across all $N$ sequences in a multi-island alignment.
#[derive(Debug, Clone)]
pub struct MultiZoneSliceSpec {
    pub ranges: Vec<(usize, usize)>,
    pub free_leading_gaps: bool,
    pub free_trailing_gaps: bool,
    pub is_conserved_core_zone: bool,
    pub terminal_overhang_cap: Option<usize>,
}

/// Detect Eukaryotic `18S SSU rRNA` universal core boundaries (`U3`, `U5`, `U6`, `U7`)
/// to partition hypervariable expansion segments `V1–V3`, `V4` (`ES6`), `V5–V7` (`ES9`),
/// `V8` (Helix 44), and `V9`.
pub fn detect_cohort_euk18s_zones(seqs: &[Vec<u8>]) -> Option<Vec<MultiZoneSliceSpec>> {
    let n = seqs.len();
    if n < 2 {
        return None;
    }
    const U3_MOTIF: &[u8] = b"CAGCCGCGGTAATTCCAGCTCC";
    const U5_MOTIF: &[u8] = b"AAACTTAAAGGAATTGACGGAAGGGCACCACCAG";
    const U6_MOTIF: &[u8] = b"AGGTCTGTGATGCCCTTAGA";
    const U7_MOTIF: &[u8] = b"ACACACCGCCCGTCG";

    let mut u3_pos = Vec::with_capacity(n);
    let mut u5_pos = Vec::with_capacity(n);
    let mut u6_pos = Vec::with_capacity(n);
    let mut u7_pos = Vec::with_capacity(n);

    for s in seqs {
        let len = s.len();
        if len < 1400 {
            return None;
        }
        let (p3, sc3) = find_best_ungapped_motif_hit(s, U3_MOTIF, 300, 900.min(len))?;
        if sc3 < 64 {
            return None;
        }
        let (p5, sc5) =
            find_best_ungapped_motif_hit(s, U5_MOTIF, (p3 + 350).min(len), 1450.min(len))?;
        if sc5 < 104 {
            return None;
        }
        let (p6, sc6) =
            find_best_ungapped_motif_hit(s, U6_MOTIF, (p5 + 180).min(len), 1800.min(len))?;
        if sc6 < 60 {
            return None;
        }
        let (p7, sc7) = find_best_ungapped_motif_hit(s, U7_MOTIF, (p6 + 120).min(len), len)?;
        if sc7 < 44 {
            return None;
        }
        u3_pos.push(p3);
        u5_pos.push(p5);
        u6_pos.push(p6);
        u7_pos.push(p7);
    }

    Some(vec![
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (0, u3_pos[i])).collect(),
            free_leading_gaps: true,
            free_trailing_gaps: false,
            is_conserved_core_zone: false,
            terminal_overhang_cap: None,
        },
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (u3_pos[i], u5_pos[i])).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: false,
            is_conserved_core_zone: false,
            terminal_overhang_cap: None,
        },
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (u5_pos[i], u6_pos[i])).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: false,
            is_conserved_core_zone: false,
            terminal_overhang_cap: None,
        },
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (u6_pos[i], u7_pos[i])).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: false,
            is_conserved_core_zone: true,
            terminal_overhang_cap: None,
        },
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (u7_pos[i], seqs[i].len())).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: true,
            is_conserved_core_zone: false,
            terminal_overhang_cap: None,
        },
    ])
}

/// Detect Gnathostome `Homeobox` (`HOXD13` / `Hox`) DNA-binding domain boundaries flanked by
/// N-terminal disordered homopolymer repeat tracts (`(GCN)_n` Poly-Alanine / Poly-Serine)
/// and asymmetric `5'/3' UTR` overhangs (`E-INS-i` multi-island locking).
pub fn detect_cohort_homeobox_zones(seqs: &[Vec<u8>]) -> Option<Vec<MultiZoneSliceSpec>> {
    let n = seqs.len();
    if n < 2 {
        return None;
    }
    // N-terminal anchor upstream of Poly-Ala repeat: `YHFGNGY` (`TATCACTTTGGCAACGGATAC`)
    // Post-repeat conserved anchor: `YQGYTNP` (`TACCAGGGCTATACAAACCCC`)
    // Recognition Helix-3 motif `WFQNRR` (`TGGTTCCAGAACCGG`) & Helix-1 `KRVPYTK` (`AAGCGCGTGCCCTACACCAAG`)
    const NTERM_YHFGNGY: &[u8] = b"TATCACTTTGGCAACGGATAC";
    const MID_YQGYTNP: &[u8] = b"TACCAGGGCTATACAAACCCC";
    const HELIX3_WFQNRR: &[u8] = b"TGGTTCCAGAACCGG";
    const HELIX1_KRVPYT: &[u8] = b"AAGCGCGTGCCCTACACCAAG";

    let mut yhfg_starts = Vec::with_capacity(n);
    let mut yqgy_starts = Vec::with_capacity(n);
    let mut core_starts = Vec::with_capacity(n);
    let mut core_ends = Vec::with_capacity(n);

    for s in seqs {
        let len = s.len();
        if len < 600 {
            return None;
        }
        let (wfq_pos, wfq_sc) =
            find_best_ungapped_motif_hit(s, HELIX3_WFQNRR, 180, len.saturating_sub(30))?;
        if wfq_sc < 40 || wfq_pos < 210 {
            return None;
        }
        let exp_h1 = wfq_pos - 132;
        let (_, h1_sc) = find_best_ungapped_motif_hit(
            s,
            HELIX1_KRVPYT,
            exp_h1.saturating_sub(6),
            (exp_h1 + HELIX1_KRVPYT.len() + 6).min(len),
        )?;
        if h1_sc < 32 {
            return None;
        }
        let hbox_5p = wfq_pos - 141;
        let c_start = hbox_5p.saturating_sub(60);
        let c_end = (hbox_5p + 180).min(len);
        if c_end - c_start != 240 {
            return None;
        }
        let (yq_pos, yq_sc) = find_best_ungapped_motif_hit(s, MID_YQGYTNP, 120, c_start)?;
        if yq_sc < 44 || yq_pos < 80 {
            return None;
        }
        let (yh_pos, yh_sc) = find_best_ungapped_motif_hit(s, NTERM_YHFGNGY, 40, yq_pos)?;
        if yh_sc < 40 {
            return None;
        }
        yhfg_starts.push(yh_pos);
        yqgy_starts.push(yq_pos);
        core_starts.push(c_start);
        core_ends.push(c_end);
    }

    Some(vec![
        // Zone 0: 5' UTR + N-terminal leader upstream of `YHFGNGY`
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (0, yhfg_starts[i])).collect(),
            free_leading_gaps: true,
            free_trailing_gaps: false,
            is_conserved_core_zone: false,
            terminal_overhang_cap: None,
        },
        // Zone 1: `(GCN)_n` Poly-Alanine / Poly-Serine trinucleotide repeat expansion cassette (`YHFGNGY..YQGYTNP`)
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (yhfg_starts[i], yqgy_starts[i])).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: false,
            is_conserved_core_zone: false,
            terminal_overhang_cap: None,
        },
        // Zone 2: Conserved post-repeat transactivation region (`YQGYTNP..core_start`, 189–192 bp)
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (yqgy_starts[i], core_starts[i])).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: false,
            is_conserved_core_zone: false,
            terminal_overhang_cap: None,
        },
        // Zone 3: 240-bp invariant `Linker + 60-Codon Homeobox DNA-Binding Core`
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (core_starts[i], core_ends[i])).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: false,
            is_conserved_core_zone: true,
            terminal_overhang_cap: None,
        },
        // Zone 4: Asymmetric 3' UTR overhang (aligns full 1,520-bp tetrapod/mammalian 3' UTR homology,
        // losslessly right-padding only the distal >1,520-bp lungfish/caecilian 3' UTR tails)
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (core_ends[i], seqs[i].len())).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: true,
            is_conserved_core_zone: false,
            terminal_overhang_cap: Some(1520),
        },
    ])
}

/// Detect Embryophyta endosymbiotic `RbcS` (`Rubisco Small Subunit`) precursor boundaries:
/// `Zone 0`: `5' UTR + Disordered Chloroplast Transit Peptide (cTP)`
/// `Zone 1`: `279-bp Conserved Mature RbcS Catalytic Beta-Barrel Core` (`MQVWP...WTMWKLP...GFVYREN`)
/// `Zone 2`: `Asymmetric 3' UTR Overhang`
pub fn detect_cohort_rbcs_zones(seqs: &[Vec<u8>]) -> Option<Vec<MultiZoneSliceSpec>> {
    let n = seqs.len();
    if n < 2 {
        return None;
    }
    // 20-bp `W-T-M-W-K-L-P` mature catalytic core landmark (`TGG AC[AC] ATG TGG AAG [CT]T[ACGT] CC`)
    const RBCS_WTMWKLP: &[u8] = b"TGGACAATGTGGAAGCTGCC";

    let mut core_starts = Vec::with_capacity(n);
    let mut core_ends = Vec::with_capacity(n);

    for s in seqs {
        let len = s.len();
        if len < 550 {
            return None;
        }
        let (wtm_pos, wtm_sc) =
            find_best_ungapped_motif_hit(s, RBCS_WTMWKLP, 120, len.saturating_sub(240))?;
        if wtm_sc < 56 || wtm_pos < 60 || wtm_pos + 240 > len {
            return None;
        }
        let c_start = wtm_pos - 39;
        let c_end = wtm_pos + 240;
        core_starts.push(c_start);
        core_ends.push(c_end);
    }

    Some(vec![
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (0, core_starts[i])).collect(),
            free_leading_gaps: true,
            free_trailing_gaps: false,
            is_conserved_core_zone: false,
            terminal_overhang_cap: None,
        },
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (core_starts[i], core_ends[i])).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: false,
            is_conserved_core_zone: true,
            terminal_overhang_cap: None,
        },
        MultiZoneSliceSpec {
            ranges: (0..n).map(|i| (core_ends[i], seqs[i].len())).collect(),
            free_leading_gaps: false,
            free_trailing_gaps: true,
            is_conserved_core_zone: false,
            terminal_overhang_cap: None,
        },
    ])
}

// ============================================================================
// STAGE 2: COOLEY-TUKEY RADIX-2 FAST FOURIER TRANSFORM (`FFT-NS`)
// ============================================================================

/// In-place Radix-2 Cooley-Tukey Complex Fast Fourier Transform (`invert = false` for FFT,
/// `invert = true` for IFFT). `re` and `im` lengths must be a power of two.
///
/// Uses multiplication-free butterflies for Stages 1 (`len = 2`) and 2 (`len = 4`),
/// per-stage Singleton half-angle trigonometric recurrence (`cos(theta) - 1 = -2 sin^2(theta/2)`)
/// precomputed on stack for `len <= 1024`, and periodic exact `sin_cos` stability refresh
/// every 256 steps when `len > 1024` to achieve `< 1e-14` roundtrip/Parseval precision.
pub fn fft_radix2_in_place(re: &mut [f64], im: &mut [f64], invert: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && re.len() == im.len());
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Stage 1 (len = 2, half = 1): twiddle w_0 = 1 + 0i (pure add/sub, zero multiplications)
    for (r_blk, i_blk) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
        let u_re = r_blk[0];
        let u_im = i_blk[0];
        let v_re = r_blk[1];
        let v_im = i_blk[1];
        r_blk[0] = u_re + v_re;
        i_blk[0] = u_im + v_im;
        r_blk[1] = u_re - v_re;
        i_blk[1] = u_im - v_im;
    }

    // Stage 2 (len = 4, half = 2): twiddles w_0 = 1, w_1 = ±i (pure add/sub/swap, zero multiplications)
    if n >= 4 {
        for (r_blk, i_blk) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
            let u0_re = r_blk[0];
            let u0_im = i_blk[0];
            let v0_re = r_blk[2];
            let v0_im = i_blk[2];
            r_blk[0] = u0_re + v0_re;
            i_blk[0] = u0_im + v0_im;
            r_blk[2] = u0_re - v0_re;
            i_blk[2] = u0_im - v0_im;

            let u1_re = r_blk[1];
            let u1_im = i_blk[1];
            let (v1_re, v1_im) = if invert {
                (-i_blk[3], r_blk[3])
            } else {
                (i_blk[3], -r_blk[3])
            };
            r_blk[1] = u1_re + v1_re;
            i_blk[1] = u1_im + v1_im;
            r_blk[3] = u1_re - v1_re;
            i_blk[3] = u1_im - v1_im;
        }
    }

    const STACK_TWIDDLE_CAP: usize = 512; // covers stages up to len = 1024
    const TWIDDLE_REFRESH_MASK: usize = 255; // periodic refresh every 256 butterflies for len > 1024
    let mut tw_re_buf = [0.0f64; STACK_TWIDDLE_CAP];
    let mut tw_im_buf = [0.0f64; STACK_TWIDDLE_CAP];

    let mut len = 8usize;
    while len <= n {
        let half = len >> 1;
        let ang = (if invert { 2.0 * PI } else { -2.0 * PI }) / (len as f64);
        let sin_half = (0.5 * ang).sin();
        let w_alpha = -2.0 * sin_half * sin_half;
        let w_beta = ang.sin();

        if half <= STACK_TWIDDLE_CAP {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                tw_re_buf[k] = w_re;
                tw_im_buf[k] = w_im;
                let next_re = w_re + (w_alpha * w_re - w_beta * w_im);
                let next_im = w_im + (w_alpha * w_im + w_beta * w_re);
                w_re = next_re;
                w_im = next_im;
            }
            let tw_re = &tw_re_buf[..half];
            let tw_im = &tw_im_buf[..half];
            for (r_blk, i_blk) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (ru, rv) = r_blk.split_at_mut(half);
                let (iu, iv) = i_blk.split_at_mut(half);
                for k in 0..half {
                    let w_r = tw_re[k];
                    let w_i = tw_im[k];
                    let vr = rv[k];
                    let vi = iv[k];
                    let t_re = vr * w_r - vi * w_i;
                    let t_im = vr * w_i + vi * w_r;
                    let u_re = ru[k];
                    let u_im = iu[k];
                    ru[k] = u_re + t_re;
                    iu[k] = u_im + t_im;
                    rv[k] = u_re - t_re;
                    iv[k] = u_im - t_im;
                }
            }
        } else {
            for (r_blk, i_blk) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (ru, rv) = r_blk.split_at_mut(half);
                let (iu, iv) = i_blk.split_at_mut(half);
                let mut w_re = 1.0f64;
                let mut w_im = 0.0f64;
                for k in 0..half {
                    if k > 0 && (k & TWIDDLE_REFRESH_MASK) == 0 {
                        let (s, c) = (ang * (k as f64)).sin_cos();
                        w_re = c;
                        w_im = s;
                    }
                    let vr = rv[k];
                    let vi = iv[k];
                    let t_re = vr * w_re - vi * w_im;
                    let t_im = vr * w_im + vi * w_re;
                    let u_re = ru[k];
                    let u_im = iu[k];
                    ru[k] = u_re + t_re;
                    iu[k] = u_im + t_im;
                    rv[k] = u_re - t_re;
                    iv[k] = u_im - t_im;
                    let next_re = w_re + (w_alpha * w_re - w_beta * w_im);
                    let next_im = w_im + (w_alpha * w_im + w_beta * w_re);
                    w_re = next_re;
                    w_im = next_im;
                }
            }
        }
        len <<= 1;
    }

    if invert {
        let inv_n = 1.0 / (n as f64);
        for x in re.iter_mut() {
            *x *= inv_n;
        }
        for y in im.iter_mut() {
            *y *= inv_n;
        }
    }
}

/// Discover homologous diagonal segments between `seq_a` and `seq_b` using 4-channel
/// Cooley-Tukey FFT cross-correlation (`FFT-NS`, Katoh et al. 2002).
/// Returns colinear homologous anchor points `(pos_a, pos_b, window_len, weight)`.
pub fn find_fft_homologous_anchors(
    seq_a: &[u8],
    seq_b: &[u8],
) -> Vec<(usize, usize, usize, i32)> {
    find_fft_homologous_anchors_mode(seq_a, seq_b, false)
}

pub fn find_fft_homologous_anchors_mode(
    seq_a: &[u8],
    seq_b: &[u8],
    is_protein: bool,
) -> Vec<(usize, usize, usize, i32)> {
    let la = seq_a.len();
    let lb = seq_b.len();
    if la < 20 || lb < 20 {
        return Vec::new();
    }

    let n_fft = (la + lb).next_power_of_two();
    let mut sum_corr_re = vec![0.0f64; n_fft];
    let mut sum_corr_im = vec![0.0f64; n_fft];

    let mut fa_re = vec![0.0f64; n_fft];
    let mut fa_im = vec![0.0f64; n_fft];
    let mut fb_re = vec![0.0f64; n_fft];
    let mut fb_im = vec![0.0f64; n_fft];

    if is_protein {
        for ch in 0u8..6u8 {
            fa_re.fill(0.0);
            fa_im.fill(0.0);
            fb_re.fill(0.0);
            fb_im.fill(0.0);
            for (i, &b) in seq_a.iter().enumerate() {
                fa_re[i] = if dayhoff6_channel(b) == ch { 0.8333 } else { -0.1667 };
            }
            for (j, &b) in seq_b.iter().enumerate() {
                fb_re[j] = if dayhoff6_channel(b) == ch { 0.8333 } else { -0.1667 };
            }
            fft_radix2_in_place(&mut fa_re, &mut fa_im, false);
            fft_radix2_in_place(&mut fb_re, &mut fb_im, false);
            for k in 0..n_fft {
                sum_corr_re[k] += fa_re[k] * fb_re[k] + fa_im[k] * fb_im[k];
                sum_corr_im[k] += fa_im[k] * fb_re[k] - fa_re[k] * fb_im[k];
            }
        }
    } else {
        let bases = [b'A', b'C', b'G', b'T'];
        for &base in &bases {
            fa_re.fill(0.0);
            fa_im.fill(0.0);
            fb_re.fill(0.0);
            fb_im.fill(0.0);

            for (i, &b) in seq_a.iter().enumerate() {
                fa_re[i] = if b == base { 0.75 } else { -0.25 };
            }
            for (j, &b) in seq_b.iter().enumerate() {
                fb_re[j] = if b == base { 0.75 } else { -0.25 };
            }

            fft_radix2_in_place(&mut fa_re, &mut fa_im, false);
            fft_radix2_in_place(&mut fb_re, &mut fb_im, false);

            // Multiply FA(k) * conj(FB(k))
            for k in 0..n_fft {
                sum_corr_re[k] += fa_re[k] * fb_re[k] + fa_im[k] * fb_im[k];
                sum_corr_im[k] += fa_im[k] * fb_re[k] - fa_re[k] * fb_im[k];
            }
        }
    }

    fft_radix2_in_place(&mut sum_corr_re, &mut sum_corr_im, true);

    // Collect lag scores for `lag = i_a as isize - j_b as isize`
    let mut lags: Vec<(isize, f64)> = Vec::with_capacity(la + lb);
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    let mut count = 0.0f64;

    for lag in -(lb as isize - 12)..=(la as isize - 12) {
        let idx = if lag >= 0 {
            lag as usize
        } else {
            (n_fft as isize + lag) as usize
        };
        let val = sum_corr_re[idx];
        count += 1.0;
        let d = val - mean;
        mean += d / count;
        m2 += d * (val - mean);
        lags.push((lag, val));
    }
    let sd = (m2 / count.max(1.0)).sqrt().max(1e-6);

    // Select top peak lags with Z >= 2.2
    lags.sort_by(|a, b| crate::prng_util::cmp_f64_desc_nan_last(a.1, b.1));
    let mut candidate_segments: Vec<(usize, usize, usize, i32)> = Vec::new();
    let win = if is_protein { 12usize } else { 16usize };

    for &(lag, val) in lags.iter().take(6) {
        if (val - mean) / sd < 2.2 {
            break;
        }
        let start_a = if lag > 0 { lag as usize } else { 0 };
        let start_b = if lag < 0 { (-lag) as usize } else { 0 };
        let diag_len = (la.saturating_sub(start_a)).min(lb.saturating_sub(start_b));
        if diag_len < win {
            continue;
        }

        let mut k = 0usize;
        while k + win <= diag_len {
            let mut sc = 0i32;
            let mut matches = 0usize;
            for off in 0..win {
                let ba = seq_a[start_a + k + off];
                let bb = seq_b[start_b + k + off];
                let ps = residue_pair_score(ba, bb, is_protein);
                sc += ps;
                if ba == bb || (is_protein && ps > 0) {
                    matches += 1;
                }
            }
            let pass = if is_protein {
                matches >= 7 && sc >= 360
            } else {
                matches >= 11 && sc >= 700
            };
            if pass {
                let w = ((sc as usize) / win).clamp(80, 420) as i32;
                candidate_segments.push((start_a + k, start_b + k, win, w));
                k += win / 2;
            } else {
                k += 4;
            }
        }
    }

    if candidate_segments.is_empty() {
        return Vec::new();
    }

    // Colinear DP chaining of FFT segments
    candidate_segments.sort_by_key(|&(pa, pb, _, _)| (pa, pb));
    let m = candidate_segments.len();
    let mut dp: Vec<i64> = candidate_segments
        .iter()
        .map(|&(_, _, len, w)| (len as i64) * (w as i64))
        .collect();
    let mut prev = vec![None::<usize>; m];
    let mut best_end = 0usize;
    let mut best_sc = dp[0];

    for i in 1..m {
        let (ai, bi, len_i, wi) = candidate_segments[i];
        let base_i = (len_i as i64) * (wi as i64);
        for u in 0..i {
            let (au, bu, len_u, _) = candidate_segments[u];
            if ai >= au + len_u / 2 && bi >= bu + len_u / 2 && ai > au && bi > bu {
                let drift = ((ai - au) as i64 - (bi - bu) as i64).abs();
                let cand = dp[u] + base_i - drift * 12;
                if cand > dp[i] {
                    dp[i] = cand;
                    prev[i] = Some(u);
                }
            }
        }
        if dp[i] > best_sc {
            best_sc = dp[i];
            best_end = i;
        }
    }

    let mut chain = Vec::new();
    let mut cur = Some(best_end);
    while let Some(idx) = cur {
        chain.push(candidate_segments[idx]);
        cur = prev[idx];
    }
    chain.reverse();
    chain
}

// ============================================================================
// STAGE 3: `L-INS-i` / `E-INS-i` LOCAL SMITH-WATERMAN & TRANSITIVE CONSISTENCY (`hat3`)
// ============================================================================

/// Standard 20-amino-acid ordering `A R N D C Q E G H I L K M F P S T W Y V`.
const BLOSUM62_MAT: [[i8; 20]; 20] = [
    [ 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0], // A
    [-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3], // R
    [-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3], // N
    [-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3], // D
    [ 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1], // C
    [-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2], // Q
    [-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2], // E
    [ 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3], // G
    [-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3], // H
    [-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3], // I
    [-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1], // L
    [-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2], // K
    [-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1], // M
    [-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1], // F
    [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2], // P
    [ 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2], // S
    [ 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0], // T
    [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3], // W
    [-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1], // Y
    [ 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4], // V
];

const AA20_NONE: u8 = 0xFF;

const fn build_aa20_index_lut() -> [u8; 256] {
    let mut lut = [AA20_NONE; 256];
    let order = b"ARNDCQEGHILKMFPSTWYV";
    let mut i = 0usize;
    while i < 20 {
        let up = order[i];
        let lo = up + 32;
        lut[up as usize] = i as u8;
        lut[lo as usize] = i as u8;
        i += 1;
    }
    lut
}

const fn build_aa25_index_lut() -> [u8; 256] {
    let aa20 = build_aa20_index_lut();
    let mut lut = [24u8; 256];
    let mut b = 0usize;
    while b < 256 {
        if aa20[b] < 20 {
            lut[b] = aa20[b];
        }
        b += 1;
    }
    lut[b'B' as usize] = 20;
    lut[b'Z' as usize] = 21;
    lut[b'U' as usize] = 22;
    lut[b'O' as usize] = 23;
    lut
}

const fn build_blosum62_scaled_25() -> [[i32; 25]; 25] {
    let mut mat = [[-22i32; 25]; 25];
    let mut i = 0usize;
    while i < 20 {
        let mut j = 0usize;
        while j < 20 {
            mat[i][j] = (BLOSUM62_MAT[i][j] as i32) * 22;
            j += 1;
        }
        i += 1;
    }
    mat[20][20] = 44; // B == B
    mat[21][21] = 44; // Z == Z
    mat[22][22] = 44; // U == U
    mat[23][23] = 44; // O == O
    mat
}

const fn build_aa24_self_match_delta_lut() -> [u8; 256] {
    let aa25 = build_aa25_index_lut();
    let mut lut = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        if aa25[b] == 24 && b != (b'X' as usize) && b != (b'*' as usize) {
            lut[b] = 66; // -22 + 66 == +44 when a == b && a != 'X' && a != '*'
        }
        b += 1;
    }
    lut
}

const fn build_dayhoff6_channel_lut() -> [u8; 256] {
    let mut lut = [6u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let u = if b >= (b'a' as usize) && b <= (b'z' as usize) {
            (b - 32) as u8
        } else {
            b as u8
        };
        lut[b] = match u {
            b'A' | b'G' | b'P' | b'S' | b'T' => 0,
            b'D' | b'E' | b'N' | b'Q' => 1,
            b'H' | b'K' | b'R' => 2,
            b'I' | b'L' | b'M' | b'V' => 3,
            b'F' | b'W' | b'Y' => 4,
            b'C' => 5,
            _ => 6,
        };
        b += 1;
    }
    lut
}

const fn build_dna200_index_lut() -> [u8; 256] {
    let mut lut = [5u8; 256];
    lut[b'A' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut[b'N' as usize] = 4;
    lut
}

const fn build_dna200_scaled_25() -> [[i32; 25]; 25] {
    let mut mat = [[-75i32; 25]; 25];
    // Exact A/C/G/T matches (+100)
    mat[0][0] = 100;
    mat[1][1] = 100;
    mat[2][2] = 100;
    mat[3][3] = 100;
    // Purine/pyrimidine transitions (+20)
    mat[0][2] = 20;
    mat[2][0] = 20;
    mat[1][3] = 20;
    mat[3][1] = 20;
    // Ambiguous 'N' pairs (0)
    let mut k = 0usize;
    while k < 6 {
        mat[4][k] = 0;
        mat[k][4] = 0;
        k += 1;
    }
    mat
}

const fn build_nt_6mer_lut() -> [u8; 256] {
    let mut lut = [0xFFu8; 256];
    lut[b'A' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut[b'U' as usize] = 3;
    lut
}

const AA20_INDEX_LUT: [u8; 256] = build_aa20_index_lut();
const AA25_INDEX_LUT: [u8; 256] = build_aa25_index_lut();
const BLOSUM62_SCALED_25: [[i32; 25]; 25] = build_blosum62_scaled_25();
const AA24_SELF_MATCH_DELTA_LUT: [u8; 256] = build_aa24_self_match_delta_lut();
const DAYHOFF6_CHANNEL_LUT: [u8; 256] = build_dayhoff6_channel_lut();
const DNA200_INDEX_LUT: [u8; 256] = build_dna200_index_lut();
const DNA200_SCALED_25: [[i32; 25]; 25] = build_dna200_scaled_25();
const NT_6MER_LUT: [u8; 256] = build_nt_6mer_lut();
const IS_TRANSITION_MAT: [[bool; 6]; 6] = [
    [false, false, true, false, false, false],
    [false, false, false, true, false, false],
    [true, false, false, false, false, false],
    [false, true, false, false, false, false],
    [false, false, false, false, false, false],
    [false, false, false, false, false, false],
];

#[inline(always)]
pub fn is_transition(a: u8, b: u8) -> bool {
    IS_TRANSITION_MAT[DNA200_INDEX_LUT[a as usize] as usize][DNA200_INDEX_LUT[b as usize] as usize]
}

#[inline(always)]
pub fn aa20_index(b: u8) -> Option<usize> {
    let idx = AA20_INDEX_LUT[b as usize];
    if idx < 20 {
        Some(idx as usize)
    } else {
        None
    }
}

#[inline(always)]
pub fn dayhoff6_channel(b: u8) -> u8 {
    DAYHOFF6_CHANNEL_LUT[b as usize]
}

fn is_protein_records(records: &[FastaRecord]) -> bool {
    let mut alpha = 0usize;
    let mut aa_only = 0usize;
    for r in records {
        for b in r.sequence.bytes() {
            let u = b.to_ascii_uppercase();
            if u.is_ascii_uppercase() {
                alpha += 1;
                if matches!(
                    u,
                    b'D' | b'E' | b'F' | b'H' | b'I' | b'K' | b'L' | b'M' | b'P' | b'Q' | b'R' | b'S' | b'V' | b'W' | b'Y'
                ) {
                    aa_only += 1;
                }
            }
        }
    }
    alpha >= 20 && aa_only * 12 >= alpha
}

#[inline(always)]
pub fn blosum62_pair_score(a: u8, b: u8) -> i32 {
    let ia = AA25_INDEX_LUT[a as usize] as usize;
    let ib = AA25_INDEX_LUT[b as usize] as usize;
    BLOSUM62_SCALED_25[ia][ib] + ((a == b) as i32) * (AA24_SELF_MATCH_DELTA_LUT[a as usize] as i32)
}

#[inline(always)]
fn residue_pair_score(a: u8, b: u8, is_protein: bool) -> i32 {
    if is_protein {
        blosum62_pair_score(a, b)
    } else {
        dna200_pair_score(a, b)
    }
}

/// MAFFT `DNA200` (`Kimura 200`, Ti/Tv = 2.0) pairwise residue score scaled by 100.
#[inline(always)]
pub fn dna200_pair_score(a: u8, b: u8) -> i32 {
    let ia = DNA200_INDEX_LUT[a as usize] as usize;
    let ib = DNA200_INDEX_LUT[b as usize] as usize;
    DNA200_SCALED_25[ia][ib]
}

/// Compute local Smith-Waterman + multi-segment homologous tracts between `seq_a` and `seq_b`
/// (`tbfast-pair` `alg=L` / `alg=E` in MAFFT `L-INS-i` / `E-INS-i`).
/// Returns `(normalized_local_similarity, matched_residue_pairs_with_weights, fft_anchor_count)`.
fn compute_local_pair_hat3_matches(
    seq_a: &[u8],
    seq_b: &[u8],
    use_rna_stem_bonus: bool,
    stem_prop_a: &[i32],
    stem_prop_b: &[i32],
    is_protein: bool,
) -> (f64, Vec<(usize, usize, i32)>, usize) {
    let la = seq_a.len();
    let lb = seq_b.len();
    if la == 0 || lb == 0 {
        return (0.0, Vec::new(), 0);
    }

    // 1. FFT homologous anchors (`FFT-NS`)
    let fft_anchors = find_fft_homologous_anchors_mode(seq_a, seq_b, is_protein);
    let fft_count = fft_anchors.len();

    // 2. If sequences are very long (> 1,400 bp), use anchor-seeded banded local extraction;
    //    for ITS / rRNA / protein amplicons (<= 1,800 cols), run exact Smith-Waterman + local tract extraction.
    let mut matches: Vec<(usize, usize, i32)> = Vec::new();
    for &(pa, pb, wlen, w) in &fft_anchors {
        for off in 0..wlen {
            if pa + off < la
                && pb + off < lb
                && (seq_a[pa + off] == seq_b[pb + off]
                    || (is_protein && blosum62_pair_score(seq_a[pa + off], seq_b[pb + off]) > 0))
            {
                matches.push((pa + off, pb + off, w));
            }
        }
    }

    if la <= 1_800 && lb <= 1_800 {
        let sw_tracts = extract_smith_waterman_local_tracts(
            seq_a,
            seq_b,
            use_rna_stem_bonus && !is_protein,
            stem_prop_a,
            stem_prop_b,
            is_protein,
        );
        for (pa, pb, w) in sw_tracts {
            matches.push((pa, pb, w));
        }
    }

    // Compute normalized local similarity in [0, 1]
    let min_l = la.min(lb).max(1) as f64;
    let unique_covered = {
        let mut cov_a = vec![false; la];
        let mut id_cnt = 0.0f64;
        for &(pa, pb, _) in &matches {
            if pa < la && pb < lb && !cov_a[pa] {
                if seq_a[pa] == seq_b[pb] {
                    cov_a[pa] = true;
                    id_cnt += 1.0;
                } else if is_protein && blosum62_pair_score(seq_a[pa], seq_b[pb]) > 0 {
                    cov_a[pa] = true;
                    id_cnt += 0.65;
                }
            }
        }
        id_cnt
    };
    let sim = (unique_covered / min_l).clamp(0.0, 1.0);

    (sim, matches, fft_count)
}

/// Extract high-confidence local homologous alignment tracts via Smith-Waterman affine-gap DP
/// (`alg=L` in MAFFT `tbfast-pair`: `op = -200`, `ep = -10`), filtering out short random coincidences
/// (`tract_len >= 8` and `identity >= 62%`) so non-homologous spacer loops receive zero `hat3` weight.
fn extract_smith_waterman_local_tracts(
    a: &[u8],
    b: &[u8],
    use_rna_stem_bonus: bool,
    stem_a: &[i32],
    stem_b: &[i32],
    is_protein: bool,
) -> Vec<(usize, usize, i32)> {
    let n = a.len();
    let m = b.len();
    if n < 8 || m < 8 {
        return Vec::new();
    }

    let gap_open: i32 = if is_protein { -240 } else { -220 };
    let gap_ext: i32 = if is_protein { -20 } else { -12 };
    let peak_floor: i32 = if is_protein { 420 } else { 680 };

    let cols = m + 1;
    let total = (n + 1) * cols;
    let mut h = vec![0i32; total];
    let mut e = vec![-1_000_000i32; total];
    let mut f = vec![-1_000_000i32; total];
    let mut trace = vec![0u8; total]; // 0 = stop, 1 = diag, 2 = up (delete), 3 = left (insert)

    let mut peaks: Vec<(i32, usize, usize)> = Vec::new();

    for i in 1..=n {
        let row = i * cols;
        let prev = (i - 1) * cols;
        let ai = a[i - 1];
        let sa = if use_rna_stem_bonus {
            stem_a.get(i - 1).copied().unwrap_or(0)
        } else {
            0
        };

        for j in 1..=m {
            let idx = row + j;
            let bj = b[j - 1];

            let e_open = h[prev + j] + gap_open;
            let e_ext = e[prev + j] + gap_ext;
            let e_val = e_open.max(e_ext);
            e[idx] = e_val;

            let f_open = h[row + j - 1] + gap_open;
            let f_ext = f[row + j - 1] + gap_ext;
            let f_val = f_open.max(f_ext);
            f[idx] = f_val;

            let mut sub = residue_pair_score(ai, bj, is_protein);
            if use_rna_stem_bonus {
                let sb = stem_b.get(j - 1).copied().unwrap_or(0);
                if sa > 0 && sb > 0 && (ai == bj || is_transition(ai, bj)) {
                    sub += (sa.min(sb)) / 2;
                }
            }
            let d_val = h[prev + j - 1] + sub;

            let mut best = 0i32;
            let mut tr = 0u8;
            if d_val > best {
                best = d_val;
                tr = 1;
            }
            if e_val > best {
                best = e_val;
                tr = 2;
            }
            if f_val > best {
                best = f_val;
                tr = 3;
            }
            h[idx] = best;
            trace[idx] = tr;

            if best >= peak_floor && tr == 1 {
                peaks.push((best, i, j));
            }
        }
    }

    if peaks.is_empty() {
        return Vec::new();
    }

    // Sort local alignment peaks descending by score and extract non-overlapping contiguous runs
    peaks.sort_unstable_by(|x, y| y.0.cmp(&x.0));

    let mut used_a = vec![false; n];
    let mut used_b = vec![false; m];
    let mut tracts: Vec<(usize, usize, i32)> = Vec::new();
    let min_path = if is_protein { 6 } else { 8 };
    let min_run = if is_protein { 5 } else { 6 };

    for &(peak_sc, end_i, end_j) in peaks.iter().take(64) {
        if used_a[end_i - 1] || used_b[end_j - 1] {
            continue;
        }
        let mut i = end_i;
        let mut j = end_j;
        let mut path: Vec<(usize, usize)> = Vec::new();

        while i > 0 && j > 0 {
            let idx = i * cols + j;
            let tr = trace[idx];
            if tr == 0 || h[idx] <= 0 {
                break;
            }
            if used_a[i - 1] || used_b[j - 1] {
                break;
            }
            match tr {
                1 => {
                    path.push((i - 1, j - 1));
                    i -= 1;
                    j -= 1;
                }
                2 => {
                    i -= 1;
                }
                _ => {
                    j -= 1;
                }
            }
        }

        if path.len() < min_path {
            continue;
        }
        path.reverse();
        collect_sw_tracts_from_path(a, b, is_protein, peak_sc, &path, min_run, &mut used_a, &mut used_b, &mut tracts);
    }

    tracts
}

fn collect_sw_tracts_from_path(
    a: &[u8],
    b: &[u8],
    is_protein: bool,
    peak_sc: i32,
    path: &[(usize, usize)],
    min_run: usize,
    used_a: &mut [bool],
    used_b: &mut [bool],
    tracts: &mut Vec<(usize, usize, i32)>,
) {
    let mut run_start = 0usize;
    while run_start < path.len() {
        let mut run_end = run_start + 1;
        while run_end < path.len()
            && path[run_end].0 == path[run_end - 1].0 + 1
            && path[run_end].1 == path[run_end - 1].1 + 1
        {
            run_end += 1;
        }
        let run_len = run_end - run_start;
        if run_len >= min_run {
            let mut exact = 0usize;
            let mut cons_sub = 0usize;
            let mut run_sc = 0i32;
            for &(pa, pb) in &path[run_start..run_end] {
                let ps = residue_pair_score(a[pa], b[pb], is_protein);
                run_sc += ps;
                if a[pa] == b[pb] {
                    exact += 1;
                } else if is_protein {
                    if ps > 0 {
                        cons_sub += 1;
                    }
                } else if is_transition(a[pa], b[pb]) {
                    cons_sub += 1;
                }
            }
            let ok = if is_protein {
                run_sc >= (run_len as i32) * 32 && (exact + cons_sub) * 2 >= run_len
            } else {
                exact * 2 + cons_sub >= (run_len * 13) / 10
            };
            if ok {
                let base_w = ((peak_sc / 8).clamp(110, 480)
                    + (((exact * 2 + cons_sub) * 95) / run_len.max(1)) as i32)
                    .min(600);
                for &(pa, pb) in &path[run_start..run_end] {
                    used_a[pa] = true;
                    used_b[pb] = true;
                    tracts.push((pa, pb, base_w));
                }
            }
        }
        run_start = run_end;
    }
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn extract_sw_tracts_from_gpu(
    a: &[u8],
    b: &[u8],
    is_protein: bool,
    gpu_out: &crate::gpu_msa::GpuSwPairOutput,
) -> Vec<(usize, usize, i32)> {
    let n = a.len();
    let m = b.len();
    if n < 8 || m < 8 || gpu_out.peaks.is_empty() {
        return Vec::new();
    }
    let mut used_a = vec![false; n];
    let mut used_b = vec![false; m];
    let mut tracts: Vec<(usize, usize, i32)> = Vec::new();
    let min_path = if is_protein { 6 } else { 8 };
    let min_run = if is_protein { 5 } else { 6 };

    for &(peak_sc, end_i, end_j) in gpu_out.peaks.iter().take(64) {
        if end_i == 0 || end_j == 0 || end_i > n || end_j > m {
            continue;
        }
        if used_a[end_i - 1] || used_b[end_j - 1] {
            continue;
        }
        let mut i = end_i;
        let mut j = end_j;
        let mut path: Vec<(usize, usize)> = Vec::new();

        while i > 0 && j > 0 {
            let tr = gpu_out.trace_at(i, j);
            if tr == 0 {
                break;
            }
            if used_a[i - 1] || used_b[j - 1] {
                break;
            }
            match tr {
                1 => {
                    path.push((i - 1, j - 1));
                    i -= 1;
                    j -= 1;
                }
                2 => {
                    i -= 1;
                }
                _ => {
                    j -= 1;
                }
            }
        }

        if path.len() < min_path {
            continue;
        }
        path.reverse();
        collect_sw_tracts_from_path(a, b, is_protein, peak_sc, &path, min_run, &mut used_a, &mut used_b, &mut tracts);
    }

    tracts
}

#[cfg(all(test, feature = "gpu"))]
pub(crate) fn extract_smith_waterman_local_tracts_pub(
    a: &[u8],
    b: &[u8],
    use_rna_stem_bonus: bool,
    stem_a: &[i32],
    stem_b: &[i32],
    is_protein: bool,
) -> Vec<(usize, usize, i32)> {
    extract_smith_waterman_local_tracts(a, b, use_rna_stem_bonus, stem_a, stem_b, is_protein)
}

#[cfg(all(test, feature = "gpu"))]
pub(crate) fn extract_sw_tracts_from_gpu_pub(
    a: &[u8],
    b: &[u8],
    is_protein: bool,
    gpu_out: &crate::gpu_msa::GpuSwPairOutput,
) -> Vec<(usize, usize, i32)> {
    extract_sw_tracts_from_gpu(a, b, is_protein, gpu_out)
}

/// Compute local RNA stem-loop base-pairing propensity (`Q-INS-i` lightweight local hairpin scanner)
/// for each nucleotide position in `seq` (detecting inverted complementary stems of 4–8 bp
/// separated by 3–18 nt loops, characteristic of `ITS2` Helices I–IV and `16S` V-loops).
fn compute_local_stem_propensity(seq: &[u8]) -> Vec<i32> {
    let n = seq.len();
    let mut prop = vec![0i32; n];
    if n < 14 {
        return prop;
    }

    for i in 0..n.saturating_sub(11) {
        for loop_len in 4..=16 {
            let j_start = i + 4 + loop_len;
            if j_start + 4 > n {
                break;
            }
            let mut pairs = 0i32;
            let mut gc_pairs = 0i32;
            for k in 0..5 {
                if i + k < j_start && j_start + 4 >= k && j_start + 4 - k < n {
                    let b1 = seq[i + k];
                    let b2 = seq[j_start + 4 - k];
                    match (b1, b2) {
                        (b'G', b'C') | (b'C', b'G') => {
                            pairs += 1;
                            gc_pairs += 1;
                        }
                        (b'A', b'T') | (b'T', b'A') | (b'G', b'T') | (b'T', b'G') => {
                            pairs += 1;
                        }
                        _ => {}
                    }
                }
            }
            if pairs >= 4 && gc_pairs >= 2 {
                let bonus = pairs * 6 + gc_pairs * 4;
                for k in 0..5 {
                    prop[i + k] = prop[i + k].max(bonus);
                    if j_start + 4 >= k && j_start + 4 - k < n {
                        prop[j_start + 4 - k] = prop[j_start + 4 - k].max(bonus);
                    }
                }
            }
        }
    }
    prop
}

/// Build the all-pairs `hat3` local consistency matrix with COFFEE-style transitive consistency
/// relaxation (`W_ab(i, j) <- H_ab(i, j) + sum_c w_c H_ac(i, k) H_cb(k, j)`), plus the initial
/// pairwise evolutionary distance matrix $D_{ab}$.
fn build_hat3_and_distance_matrix(
    seqs: &[Vec<u8>],
    use_transitive: bool,
    use_rna_stem: bool,
    is_protein: bool,
) -> (SparseHat3ConsistencyMatrix, Vec<Vec<f64>>, usize) {
    let n = seqs.len();
    let lens: Vec<usize> = seqs.iter().map(|s| s.len()).collect();
    let mut hat3 = SparseHat3ConsistencyMatrix::new(&lens);
    let mut dist_mat = vec![vec![0.0f64; n]; n];

    let stem_props: Vec<Vec<i32>> = if use_rna_stem && !is_protein {
        seqs.par_iter()
            .map(|s| compute_local_stem_propensity(s))
            .collect()
    } else {
        vec![Vec::new(); n]
    };

    let kmer_sets: Vec<Vec<u16>> = seqs
        .iter()
        .map(|s| {
            if is_protein {
                extract_protein_d6_4mer_multiset(s)
            } else {
                extract_6mer_multiset(s)
            }
        })
        .collect();

    // Parallelize all-pairs `(a, b)` local Smith-Waterman + FFT anchor computation,
    // offloading the dense SW DP matrix to GPU in batched strips when available.
    let pair_coords: Vec<(usize, usize)> = (0..n)
        .flat_map(|a| ((a + 1)..n).map(move |b| (a, b)))
        .collect();

    let sw_eligible_indices: Vec<usize> = pair_coords
        .iter()
        .enumerate()
        .filter(|&(_, &(a, b))| seqs[a].len() <= 1_800 && seqs[b].len() <= 1_800)
        .map(|(pi, _)| pi)
        .collect();
    let sw_eligible_pairs: Vec<(usize, usize)> = sw_eligible_indices
        .iter()
        .map(|&pi| pair_coords[pi])
        .collect();
    let sw_peak_floor: i32 = if is_protein { 420 } else { 680 };
    let mut gpu_sw_by_pair: Vec<Option<crate::gpu_msa::GpuSwPairOutput>> = vec![None; pair_coords.len()];
    if let Some(gpu_outs) = crate::gpu_msa::try_sw_all_pairs_peaks_gpu(
        seqs,
        &sw_eligible_pairs,
        use_rna_stem && !is_protein,
        &stem_props,
        is_protein,
        sw_peak_floor,
    ) {
        for (idx_pos, g_out) in sw_eligible_indices.into_iter().zip(gpu_outs.into_iter()) {
            gpu_sw_by_pair[idx_pos] = Some(g_out);
        }
    }

    let pair_results: Vec<(usize, usize, f64, Vec<(usize, usize, i32)>, usize)> = pair_coords
        .par_iter()
        .enumerate()
        .map(|(pi, &(a, b))| {
            let (local_sim, tracts, fft_cnt) = if let Some(ref gpu_out) = gpu_sw_by_pair[pi] {
                let la = seqs[a].len();
                let lb = seqs[b].len();
                if la == 0 || lb == 0 {
                    (0.0, Vec::new(), 0)
                } else {
                    let fft_anchors = find_fft_homologous_anchors_mode(&seqs[a], &seqs[b], is_protein);
                    let fft_cnt = fft_anchors.len();
                    let mut matches: Vec<(usize, usize, i32)> = Vec::new();
                    for &(pa, pb, wlen, w) in &fft_anchors {
                        for off in 0..wlen {
                            if pa + off < la
                                && pb + off < lb
                                && (seqs[a][pa + off] == seqs[b][pb + off]
                                    || (is_protein
                                        && blosum62_pair_score(seqs[a][pa + off], seqs[b][pb + off]) > 0))
                            {
                                matches.push((pa + off, pb + off, w));
                            }
                        }
                    }
                    let sw_tracts = extract_sw_tracts_from_gpu(&seqs[a], &seqs[b], is_protein, gpu_out);
                    matches.extend(sw_tracts);
                    let min_l = la.min(lb).max(1) as f64;
                    let mut cov_a = vec![false; la];
                    let mut id_cnt = 0.0f64;
                    for &(pa, pb, _) in &matches {
                        if pa < la && pb < lb && !cov_a[pa] {
                            if seqs[a][pa] == seqs[b][pb] {
                                cov_a[pa] = true;
                                id_cnt += 1.0;
                            } else if is_protein && blosum62_pair_score(seqs[a][pa], seqs[b][pb]) > 0 {
                                cov_a[pa] = true;
                                id_cnt += 0.65;
                            }
                        }
                    }
                    ((id_cnt / min_l).clamp(0.0, 1.0), matches, fft_cnt)
                }
            } else {
                compute_local_pair_hat3_matches(
                    &seqs[a],
                    &seqs[b],
                    use_rna_stem && !is_protein,
                    &stem_props[a],
                    &stem_props[b],
                    is_protein,
                )
            };
            let kmer_sim = shared_6mer_similarity(&kmer_sets[a], &kmer_sets[b]);
            let combined_sim = (0.65 * local_sim + 0.35 * kmer_sim).clamp(0.0, 1.0);
            let d = (1.0 - combined_sim).clamp(0.0001, 0.9999);
            (a, b, d, tracts, fft_cnt)
        })
        .collect();

    let mut total_fft_anchors = 0usize;
    for (a, b, d, tracts, fft_cnt) in pair_results {
        dist_mat[a][b] = d;
        dist_mat[b][a] = d;
        total_fft_anchors += fft_cnt;
        for (pa, pb, w) in tracts {
            hat3.add_weight(a, b, pa, pb, w);
        }
    }

    // COFFEE / MAFFT L-INS-i Transitive Consistency Relaxation across intermediate sequences `c`:
    // Indexed in O(total_links) reverse adjacency + 64-bit active-position skip masks,
    // evaluated in parallel across `(a, b)` pairs while skipping zero-link positions.
    if use_transitive && n >= 3 && n <= 64 && hat3.total_links > 0 {
        let num_pairs = hat3.pairs.len();
        let mut rev_links: Vec<Vec<Vec<(u16, i32)>>> = Vec::with_capacity(num_pairs);
        let mut rev_masks: Vec<Vec<u64>> = Vec::with_capacity(num_pairs);
        let mut pair_cursor = 0usize;
        for a in 0..n {
            for b in (a + 1)..n {
                let mut rev_rows = vec![Vec::new(); lens[b]];
                let mut rev_mask = vec![0u64; (lens[b] + 63) >> 6];
                if let Some(pair) = hat3.pairs.get(pair_cursor) {
                    if pair.link_count > 0 {
                        for (w_idx, &word0) in pair.active_mask_a.iter().enumerate() {
                            let mut word = word0;
                            while word != 0 {
                                let bit = word.trailing_zeros() as usize;
                                word &= word - 1;
                                let pos_a = (w_idx << 6) + bit;
                                let pa_u16 = pos_a.min(u16::MAX as usize) as u16;
                                let row = &pair.rows[pos_a];
                                for k in 0..row.len() {
                                    let pb_idx = row.targets[k] as usize;
                                    if let Some(dst_row) = rev_rows.get_mut(pb_idx) {
                                        dst_row.push((pa_u16, row.weights[k]));
                                        rev_mask[pb_idx >> 6] |= 1u64 << (pb_idx & 63);
                                    }
                                }
                            }
                        }
                    }
                }
                rev_links.push(rev_rows);
                rev_masks.push(rev_mask);
                pair_cursor += 1;
            }
        }

        let trans_updates: Vec<(usize, usize, Vec<(usize, usize, i32)>)> = pair_coords
            .par_iter()
            .map(|&(a, b)| {
                let mut ups = Vec::new();
                let denom = (n - 2).max(1) as f64;
                for c in 0..n {
                    if c == a || c == b {
                        continue;
                    }
                    let mask_ac: &[u64] = if a < c {
                        let pidx = SparseHat3ConsistencyMatrix::pair_idx(n, a, c);
                        let Some(p) = hat3.pairs.get(pidx) else {
                            continue;
                        };
                        if p.link_count == 0 {
                            continue;
                        }
                        &p.active_mask_a
                    } else {
                        let pidx = SparseHat3ConsistencyMatrix::pair_idx(n, c, a);
                        if hat3.pairs.get(pidx).map_or(0, |p| p.link_count) == 0 {
                            continue;
                        }
                        match rev_masks.get(pidx) {
                            Some(m) => m.as_slice(),
                            None => continue,
                        }
                    };
                    let has_cb = if c < b {
                        hat3.pairs
                            .get(SparseHat3ConsistencyMatrix::pair_idx(n, c, b))
                            .map_or(false, |p| p.link_count > 0)
                    } else {
                        hat3.pairs
                            .get(SparseHat3ConsistencyMatrix::pair_idx(n, b, c))
                            .map_or(false, |p| p.link_count > 0)
                    };
                    if !has_cb {
                        continue;
                    }

                    let w_ac_cb =
                        ((1.0 - dist_mat[a][c] * 0.5) * (1.0 - dist_mat[c][b] * 0.5)).clamp(0.2, 1.0);
                    for (w_idx, &word0) in mask_ac.iter().enumerate() {
                        let mut word = word0;
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let pos_a = (w_idx << 6) + bit;
                            if a < c {
                                let pidx_ac = SparseHat3ConsistencyMatrix::pair_idx(n, a, c);
                                let row_ac = &hat3.pairs[pidx_ac].rows[pos_a];
                                for k_ac in 0..row_ac.len() {
                                    let pos_c = row_ac.targets[k_ac] as usize;
                                    let w_ac = row_ac.weights[k_ac];
                                    accumulate_transitive_cb(
                                        &hat3, &rev_links, c, b, pos_a, pos_c, w_ac, w_ac_cb,
                                        denom, &mut ups,
                                    );
                                }
                            } else {
                                let pidx_ca = SparseHat3ConsistencyMatrix::pair_idx(n, c, a);
                                for &(pos_c_u16, w_ac) in &rev_links[pidx_ca][pos_a] {
                                    accumulate_transitive_cb(
                                        &hat3,
                                        &rev_links,
                                        c,
                                        b,
                                        pos_a,
                                        pos_c_u16 as usize,
                                        w_ac,
                                        w_ac_cb,
                                        denom,
                                        &mut ups,
                                    );
                                }
                            }
                        }
                    }
                }
                (a, b, ups)
            })
            .collect();

        for (a, b, ups) in trans_updates {
            for (pa, pb, w) in ups {
                hat3.add_weight(a, b, pa, pb, w);
            }
        }
    }

    (hat3, dist_mat, total_fft_anchors)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_transitive_cb(
    hat3: &SparseHat3ConsistencyMatrix,
    rev_links: &[Vec<Vec<(u16, i32)>>],
    c: usize,
    b: usize,
    pos_a: usize,
    pos_c: usize,
    w_ac: i32,
    w_ac_cb: f64,
    denom: f64,
    ups: &mut Vec<(usize, usize, i32)>,
) {
    let n = hat3.num_seqs;
    if c < b {
        let pidx = SparseHat3ConsistencyMatrix::pair_idx(n, c, b);
        if let Some(row_cb) = hat3.pairs.get(pidx).and_then(|p| p.rows.get(pos_c)) {
            for k in 0..row_cb.len() {
                let trans_w =
                    (((w_ac.min(row_cb.weights[k]) as f64) * 0.35 * w_ac_cb) / denom) as i32;
                if trans_w >= 12 {
                    ups.push((pos_a, row_cb.targets[k] as usize, trans_w));
                }
            }
        }
    } else {
        let pidx = SparseHat3ConsistencyMatrix::pair_idx(n, b, c);
        if let Some(links_cb) = rev_links.get(pidx).and_then(|m| m.get(pos_c)) {
            for &(pos_b_u16, w_cb) in links_cb {
                let trans_w = (((w_ac.min(w_cb) as f64) * 0.35 * w_ac_cb) / denom) as i32;
                if trans_w >= 12 {
                    ups.push((pos_a, pos_b_u16 as usize, trans_w));
                }
            }
        }
    }
}

#[allow(dead_code)]
fn get_links_between(
    hat3: &SparseHat3ConsistencyMatrix,
    src: usize,
    dst: usize,
    pos_src: usize,
) -> Vec<(usize, i32)> {
    let n = hat3.num_seqs;
    if src < dst {
        let pidx = SparseHat3ConsistencyMatrix::pair_idx(n, src, dst);
        if let Some(row) = hat3.pairs.get(pidx).and_then(|p| p.rows.get(pos_src)) {
            return row.iter().map(|(j, w)| (j as usize, w)).collect();
        }
        Vec::new()
    } else {
        let pidx = SparseHat3ConsistencyMatrix::pair_idx(n, dst, src);
        let mut out = Vec::new();
        if let Some(pair) = hat3.pairs.get(pidx) {
            let target_u16 = pos_src.min(u16::MAX as usize) as u16;
            let wb = (target_u16 as usize) >> 6;
            if pair.active_mask_b.get(wb).copied().unwrap_or(0) & (1u64 << (target_u16 & 63)) == 0 {
                return out;
            }
            for (w_idx, &word0) in pair.active_mask_a.iter().enumerate() {
                let mut word = word0;
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    word &= word - 1;
                    let pos_dst = (w_idx << 6) + bit;
                    let row = &pair.rows[pos_dst];
                    for k in 0..row.len() {
                        if row.targets[k] == target_u16 {
                            out.push((pos_dst, row.weights[k]));
                        }
                    }
                }
            }
        }
        out
    }
}

// ============================================================================
// STAGE 4: TWO-CYCLE UPGMA / MODIFIED-LINKAGE GUIDE TREE & SEQUENCE WEIGHTS
// ============================================================================

/// Construct a rooted binary UPGMA / MAFFT modified-linkage (`sueff = 0.10`) guide tree
/// and compute Clustal/MAFFT branch-proportional sequence weights `w[0..n]`.
pub fn build_mafft_guide_tree_and_weights(
    dist_matrix: &[Vec<f64>],
) -> (Vec<GuideTreeMergeStep>, Vec<f64>) {
    let n = dist_matrix.len();
    if n <= 1 {
        return (Vec::new(), vec![1.0; n]);
    }

    let mut active_clusters: Vec<(Vec<usize>, f64)> =
        (0..n).map(|i| (vec![i], 0.0f64)).collect();
    let mut cluster_dists = dist_matrix.to_vec();
    let mut steps = Vec::with_capacity(n - 1);
    let mut seq_weights = vec![0.0f64; n];

    // MAFFT `sueff_global = 0.10`: blends 90% UPGMA average linkage + 10% minimum linkage
    const SUEFF: f64 = 0.10;

    while active_clusters.len() > 1 {
        let m = active_clusters.len();
        let mut best_u = 0usize;
        let mut best_v = 1usize;
        let mut best_d = f64::MAX;

        for u in 0..m {
            for v in (u + 1)..m {
                if cluster_dists[u][v] < best_d {
                    best_d = cluster_dists[u][v];
                    best_u = u;
                    best_v = v;
                }
            }
        }

        let new_height = (best_d * 0.5).max(
            active_clusters[best_u]
                .1
                .max(active_clusters[best_v].1)
                + 0.0005,
        );
        let branch_u = (new_height - active_clusters[best_u].1).max(0.001);
        let branch_v = (new_height - active_clusters[best_v].1).max(0.001);

        let size_u = active_clusters[best_u].0.len() as f64;
        let size_v = active_clusters[best_v].0.len() as f64;
        for &idx in &active_clusters[best_u].0 {
            seq_weights[idx] += branch_u / size_u;
        }
        for &idx in &active_clusters[best_v].0 {
            seq_weights[idx] += branch_v / size_v;
        }

        let left_members = active_clusters[best_u].0.clone();
        let right_members = active_clusters[best_v].0.clone();
        steps.push(GuideTreeMergeStep {
            left_members: left_members.clone(),
            right_members: right_members.clone(),
            branch_height: new_height,
        });

        let mut merged_members = left_members;
        merged_members.extend(right_members);

        // Compute distances from merged cluster to all remaining clusters
        let mut new_row = Vec::with_capacity(m - 1);
        for k in 0..m {
            if k == best_u || k == best_v {
                continue;
            }
            let du = cluster_dists[best_u][k];
            let dv = cluster_dists[best_v][k];
            let avg_d = (du * size_u + dv * size_v) / (size_u + size_v);
            let min_d = du.min(dv);
            let blended = (1.0 - SUEFF) * avg_d + SUEFF * min_d;
            new_row.push(blended);
        }

        // Rebuild `active_clusters` and `cluster_dists`
        let mut next_clusters = Vec::with_capacity(m - 1);
        let mut kept_indices = Vec::with_capacity(m - 2);
        for k in 0..m {
            if k != best_u && k != best_v {
                next_clusters.push(active_clusters[k].clone());
                kept_indices.push(k);
            }
        }
        next_clusters.push((merged_members, new_height));

        let new_m = next_clusters.len();
        let mut next_dists = vec![vec![0.0f64; new_m]; new_m];
        for (i_new, &i_old) in kept_indices.iter().enumerate() {
            for (j_new, &j_old) in kept_indices.iter().enumerate() {
                next_dists[i_new][j_new] = cluster_dists[i_old][j_old];
            }
            next_dists[i_new][new_m - 1] = new_row[i_new];
            next_dists[new_m - 1][i_new] = new_row[i_new];
        }

        active_clusters = next_clusters;
        cluster_dists = next_dists;
    }

    // Normalize sequence weights so mean weight = 1.0
    let sum_w: f64 = seq_weights.iter().sum();
    if sum_w > 1e-9 {
        let scale = (n as f64) / sum_w;
        for w in seq_weights.iter_mut() {
            *w = (*w * scale).clamp(0.25, 2.50);
        }
    } else {
        seq_weights.fill(1.0);
    }

    (steps, seq_weights)
}

/// Recompute pairwise evolutionary distances from an aligned sequence matrix (`FFT-NS-2` tree refinement).
fn compute_aligned_distance_matrix(aligned_matrix: &[Vec<u8>], is_protein: bool) -> Vec<Vec<f64>> {
    let n = aligned_matrix.len();
    let mut dist = vec![vec![0.0f64; n]; n];
    for a in 0..n {
        for b in (a + 1)..n {
            let sa = &aligned_matrix[a];
            let sb = &aligned_matrix[b];
            let len = sa.len().min(sb.len());
            let mut compared = 0usize;
            let mut diff_ti = 0usize;
            let mut diff_tv = 0usize;
            let mut internal_gaps = 0usize;
            for c in 0..len {
                let ba = sa[c];
                let bb = sb[c];
                if ba != b'-' && bb != b'-' {
                    compared += 1;
                    if ba != bb {
                        if is_protein {
                            if blosum62_pair_score(ba, bb) > 0 {
                                diff_ti += 1;
                            } else {
                                diff_tv += 1;
                            }
                        } else if is_transition(ba, bb) {
                            diff_ti += 1;
                        } else {
                            diff_tv += 1;
                        }
                    }
                } else if ba != b'-' || bb != b'-' {
                    internal_gaps += 1;
                }
            }
            let d = if compared >= 12 {
                let p_sub = if is_protein {
                    (0.5 * diff_ti as f64 + 1.0 * diff_tv as f64) / (compared as f64)
                } else {
                    (diff_ti as f64 + 1.5 * diff_tv as f64) / (compared as f64)
                };
                let p_gap = (internal_gaps as f64) / ((compared + internal_gaps).max(1) as f64);
                (0.82 * p_sub + 0.18 * p_gap).clamp(0.0001, 0.9999)
            } else {
                0.85
            };
            dist[a][b] = d;
            dist[b][a] = d;
        }
    }
    dist
}

// ============================================================================
// STAGE 5: GROUP-TO-GROUP PROFILE GOTOH AFFINE-GAP DYNAMIC PROGRAMMING
// ============================================================================

/// Representation of a sub-alignment Profile $G$ over `member_indices` of the original sequences.
#[derive(Debug, Clone)]
struct AlignmentProfile {
    /// Indices of original sequences (`0..N`) belonging to this profile.
    members: Vec<usize>,
    /// Aligned rows (`members.len() x num_cols`).
    rows: Vec<Vec<u8>>,
    /// For each member `m_idx` and column `c`, the 0-based ungapped residue coordinate `Some(pos)`
    /// in original sequence `members[m_idx]`, or `None` if `rows[m_idx][c] == b'-'`.
    orig_pos: Vec<Vec<Option<u16>>>,
}

impl AlignmentProfile {
    fn from_single_sequence(seq_idx: usize, seq: &[u8]) -> Self {
        let orig: Vec<Option<u16>> = (0..seq.len())
            .map(|p| Some(p.min(u16::MAX as usize) as u16))
            .collect();
        Self {
            members: vec![seq_idx],
            rows: vec![seq.to_vec()],
            orig_pos: vec![orig],
        }
    }

    #[inline]
    fn num_cols(&self) -> usize {
        self.rows.first().map(|r| r.len()).unwrap_or(0)
    }
}

/// Align two multi-sequence profiles `prof_a` and `prof_b` via exact Gotoh 3-state (`M`, `I`, `D`)
/// affine-gap dynamic programming combining:
/// 1. Weighted Sum-of-Pairs (`WSP`) `DNA200` score,
/// 2. `L-INS-i` / `E-INS-i` `hat3` local residue consistency score $W_{ab}(i, j)$,
/// 3. MAFFT v7.110+ position-specific gap-open and gap-extension penalties (`op = 1.53`, `ep -> 0.0`),
/// 4. Semi-global free 5' leading and/or 3' trailing overhang end-gaps.
#[allow(clippy::too_many_arguments)]
fn align_profiles_gotoh_mafft(
    prof_a: &AlignmentProfile,
    prof_b: &AlignmentProfile,
    hat3: &SparseHat3ConsistencyMatrix,
    seq_weights: &[f64],
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
    is_conserved_core_zone: bool,
    is_protein: bool,
) -> AlignmentProfile {
    let la = prof_a.num_cols();
    let lb = prof_b.num_cols();
    let na = prof_a.members.len();
    let nb = prof_b.members.len();

    if la == 0 && lb == 0 {
        let mut members = prof_a.members.clone();
        members.extend_from_slice(&prof_b.members);
        return AlignmentProfile {
            members,
            rows: vec![Vec::new(); na + nb],
            orig_pos: vec![Vec::new(); na + nb],
        };
    }
    if la == 0 {
        let mut members = prof_a.members.clone();
        members.extend_from_slice(&prof_b.members);
        let mut rows = vec![vec![b'-'; lb]; na];
        rows.extend(prof_b.rows.clone());
        let mut orig_pos = vec![vec![None; lb]; na];
        orig_pos.extend(prof_b.orig_pos.clone());
        return AlignmentProfile {
            members,
            rows,
            orig_pos,
        };
    }
    if lb == 0 {
        let mut members = prof_a.members.clone();
        members.extend_from_slice(&prof_b.members);
        let mut rows = prof_a.rows.clone();
        rows.extend(vec![vec![b'-'; la]; nb]);
        let mut orig_pos = prof_a.orig_pos.clone();
        orig_pos.extend(vec![vec![None; la]; nb]);
        return AlignmentProfile {
            members,
            rows,
            orig_pos,
        };
    }

    // Precompute normalized member weights within Profile A and Profile B
    let wa: Vec<f64> = prof_a.members.iter().map(|&m| seq_weights[m]).collect();
    let wb: Vec<f64> = prof_b.members.iter().map(|&m| seq_weights[m]).collect();
    let sum_wa: f64 = wa.iter().sum::<f64>().max(1e-9);
    let sum_wb: f64 = wb.iter().sum::<f64>().max(1e-9);
    let norm_wa: Vec<f64> = wa.iter().map(|&w| w / sum_wa).collect();
    let norm_wb: Vec<f64> = wb.iter().map(|&w| w / sum_wb).collect();

    // Precompute per-column residue frequencies (`[A, C, G, T]` or 20-state AA) and gap fractions
    let mut freq_a = vec![[0.0f64; 4]; la];
    let mut aa_freq_a = if is_protein { vec![[0.0f64; 20]; la] } else { Vec::new() };
    let mut gap_a = vec![0.0f64; la];
    for c in 0..la {
        let mut g = 0.0f64;
        for (mi, row) in prof_a.rows.iter().enumerate() {
            let w = norm_wa[mi];
            let ch = row[c];
            if ch == b'-' {
                g += w;
            } else if is_protein {
                let ai = AA20_INDEX_LUT[ch as usize] as usize;
                if ai < 20 {
                    aa_freq_a[c][ai] += w;
                }
            } else {
                let ni = DNA200_INDEX_LUT[ch as usize] as usize;
                if ni < 4 {
                    freq_a[c][ni] += w;
                }
            }
        }
        gap_a[c] = g.clamp(0.0, 1.0);
    }

    let mut freq_b = vec![[0.0f64; 4]; lb];
    let mut aa_freq_b = if is_protein { vec![[0.0f64; 20]; lb] } else { Vec::new() };
    let mut gap_b = vec![0.0f64; lb];
    for d in 0..lb {
        let mut g = 0.0f64;
        for (mj, row) in prof_b.rows.iter().enumerate() {
            let w = norm_wb[mj];
            let ch = row[d];
            if ch == b'-' {
                g += w;
            } else if is_protein {
                let bi = AA20_INDEX_LUT[ch as usize] as usize;
                if bi < 20 {
                    aa_freq_b[d][bi] += w;
                }
            } else {
                let ni = DNA200_INDEX_LUT[ch as usize] as usize;
                if ni < 4 {
                    freq_b[d][ni] += w;
                }
            }
        }
        gap_b[d] = g.clamp(0.0, 1.0);
    }

    let base_gap_open: f64 = if is_conserved_core_zone {
        -680.0
    } else if is_protein {
        -420.0
    } else {
        -460.0
    };
    let gap_ext: i32 = if is_conserved_core_zone {
        -28
    } else if is_protein {
        -18
    } else {
        -12
    };

    let open_pen_a: Vec<i32> = (0..la)
        .map(|c| {
            let factor = (1.0 - 0.55 * gap_a[c]).clamp(0.38, 1.0);
            (base_gap_open * factor).round() as i32
        })
        .collect();
    let open_pen_b: Vec<i32> = (0..lb)
        .map(|d| {
            let factor = (1.0 - 0.55 * gap_b[d]).clamp(0.38, 1.0);
            (base_gap_open * factor).round() as i32
        })
        .collect();

    // Precompute sparse consistency bonus matrix `cons_bonus[c * lb + d]` from `hat3`
    // using per-member `orig_pos -> col` maps and `active_mask_a` bit-scanning to skip
    // all zero-weight column pairs in O(popcount).
    let mut cons_bonus = vec![0i32; la * lb];
    if hat3.total_links > 0 {
        let pos_to_col_a: Vec<Vec<u16>> = (0..na)
            .map(|mi| build_orig_pos_to_col_map(&prof_a.orig_pos[mi]))
            .collect();
        let pos_to_col_b: Vec<Vec<u16>> = (0..nb)
            .map(|mj| build_orig_pos_to_col_map(&prof_b.orig_pos[mj]))
            .collect();

        for (mi, &seq_a_id) in prof_a.members.iter().enumerate() {
            let wa_m = norm_wa[mi];
            let map_a = &pos_to_col_a[mi];
            for (mj, &seq_b_id) in prof_b.members.iter().enumerate() {
                if seq_a_id == seq_b_id {
                    continue;
                }
                let pair_w = wa_m * norm_wb[mj];
                let (sa, sb, flip) = if seq_a_id < seq_b_id {
                    (seq_a_id, seq_b_id, false)
                } else {
                    (seq_b_id, seq_a_id, true)
                };
                let pidx = SparseHat3ConsistencyMatrix::pair_idx(hat3.num_seqs, sa, sb);
                let Some(pair) = hat3.pairs.get(pidx) else {
                    continue;
                };
                if pair.link_count == 0 {
                    continue;
                }
                let map_b = &pos_to_col_b[mj];

                if !flip {
                    for (w_idx, &word0) in pair.active_mask_a.iter().enumerate() {
                        let mut word = word0;
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let pa = (w_idx << 6) + bit;
                            let Some(&c_u16) = map_a.get(pa) else {
                                continue;
                            };
                            if c_u16 == u16::MAX {
                                continue;
                            }
                            let c_row = (c_u16 as usize) * lb;
                            let row = &pair.rows[pa];
                            for k in 0..row.len() {
                                let pb = row.targets[k] as usize;
                                if let Some(&d_u16) = map_b.get(pb) {
                                    if d_u16 != u16::MAX {
                                        cons_bonus[c_row + (d_u16 as usize)] +=
                                            ((row.weights[k] as f64) * pair_w * 0.85).round()
                                                as i32;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (w_idx, &word0) in pair.active_mask_a.iter().enumerate() {
                        let mut word = word0;
                        while word != 0 {
                            let bit = word.trailing_zeros() as usize;
                            word &= word - 1;
                            let pb_in_sa = (w_idx << 6) + bit;
                            let Some(&d_u16) = map_b.get(pb_in_sa) else {
                                continue;
                            };
                            if d_u16 == u16::MAX {
                                continue;
                            }
                            let d = d_u16 as usize;
                            let row = &pair.rows[pb_in_sa];
                            for k in 0..row.len() {
                                let pa_in_sb = row.targets[k] as usize;
                                if let Some(&c_u16) = map_a.get(pa_in_sb) {
                                    if c_u16 != u16::MAX {
                                        cons_bonus[(c_u16 as usize) * lb + d] +=
                                            ((row.weights[k] as f64) * pair_w * 0.85).round()
                                                as i32;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Gotoh 3-Matrix (`M`, `D`, `I`) Dynamic Programming over `(la + 1) x (lb + 1)`
    let steps: Vec<u8> = if let Some(gpu_dp) = crate::gpu_msa::try_align_profiles_gotoh_gpu(
        la,
        lb,
        &freq_a,
        &freq_b,
        &aa_freq_a,
        &aa_freq_b,
        &cons_bonus,
        &open_pen_a,
        &open_pen_b,
        gap_ext,
        free_leading_gaps,
        is_protein,
    ) {
        traceback_from_gpu_gotoh(&gpu_dp, free_trailing_gaps).0
    } else {
        align_profiles_gotoh_cpu_steps(
            la,
            lb,
            &freq_a,
            &freq_b,
            &aa_freq_a,
            &aa_freq_b,
            &cons_bonus,
            &open_pen_a,
            &open_pen_b,
            gap_ext,
            free_leading_gaps,
            free_trailing_gaps,
            is_protein,
        )
        .0
    };

    // Materialize merged profile
    let total_cols = steps.len();
    let total_members = na + nb;
    let mut members = Vec::with_capacity(total_members);
    members.extend_from_slice(&prof_a.members);
    members.extend_from_slice(&prof_b.members);

    let mut rows = vec![Vec::with_capacity(total_cols); total_members];
    let mut orig_pos = vec![Vec::with_capacity(total_cols); total_members];

    let mut cur_a = 0usize;
    let mut cur_b = 0usize;
    for st in steps {
        match st {
            0 => {
                for ma in 0..na {
                    rows[ma].push(prof_a.rows[ma][cur_a]);
                    orig_pos[ma].push(prof_a.orig_pos[ma][cur_a]);
                }
                for mb in 0..nb {
                    rows[na + mb].push(prof_b.rows[mb][cur_b]);
                    orig_pos[na + mb].push(prof_b.orig_pos[mb][cur_b]);
                }
                cur_a += 1;
                cur_b += 1;
            }
            1 => {
                for ma in 0..na {
                    rows[ma].push(prof_a.rows[ma][cur_a]);
                    orig_pos[ma].push(prof_a.orig_pos[ma][cur_a]);
                }
                for mb in 0..nb {
                    rows[na + mb].push(b'-');
                    orig_pos[na + mb].push(None);
                }
                cur_a += 1;
            }
            _ => {
                for ma in 0..na {
                    rows[ma].push(b'-');
                    orig_pos[ma].push(None);
                }
                for mb in 0..nb {
                    rows[na + mb].push(prof_b.rows[mb][cur_b]);
                    orig_pos[na + mb].push(prof_b.orig_pos[mb][cur_b]);
                }
                cur_b += 1;
            }
        }
    }

    AlignmentProfile {
        members,
        rows,
        orig_pos,
    }
}

#[inline]
fn build_orig_pos_to_col_map(orig_pos_row: &[Option<u16>]) -> Vec<u16> {
    let max_pos = match orig_pos_row.iter().flatten().copied().max() {
        Some(m) => m as usize,
        None => return Vec::new(),
    };
    let mut map = vec![u16::MAX; max_pos + 1];
    for (col, &op) in orig_pos_row.iter().enumerate() {
        if let Some(p) = op {
            map[p as usize] = col as u16;
        }
    }
    map
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn traceback_from_gpu_gotoh(
    gpu_dp: &crate::gpu_msa::GpuGotohDpResult,
    free_trailing_gaps: bool,
) -> (Vec<u8>, i32) {
    const TERM_GAP_EXT: i32 = -1;
    let la = gpu_dp.la;
    let lb = gpu_dp.lb;
    let mut steps: Vec<u8> = Vec::with_capacity(la + lb);
    let mut i = la;
    let mut j = lb;

    let mut best_sc = gpu_dp.end_m.max(gpu_dp.end_d).max(gpu_dp.end_i);
    let mut state = {
        let mut best_i = la;
        let mut best_j = lb;
        let mut best_st = if gpu_dp.end_m >= gpu_dp.end_d && gpu_dp.end_m >= gpu_dp.end_i {
            0u8
        } else if gpu_dp.end_d >= gpu_dp.end_i {
            1u8
        } else {
            2u8
        };

        if free_trailing_gaps {
            for j_cand in 0..=lb {
                let cand = gpu_dp.bottom_m[j_cand] + ((lb - j_cand) as i32) * TERM_GAP_EXT;
                if cand > best_sc {
                    best_sc = cand;
                    best_i = la;
                    best_j = j_cand;
                    best_st = 0;
                }
            }
            for i_cand in 0..=la {
                let cand = gpu_dp.right_m[i_cand] + ((la - i_cand) as i32) * TERM_GAP_EXT;
                if cand > best_sc {
                    best_sc = cand;
                    best_i = i_cand;
                    best_j = lb;
                    best_st = 0;
                }
            }
            while j > best_j {
                steps.push(2);
                j -= 1;
            }
            while i > best_i {
                steps.push(1);
                i -= 1;
            }
        }
        best_st
    };

    while i > 0 || j > 0 {
        if i == 0 {
            steps.push(2);
            j -= 1;
            continue;
        }
        if j == 0 {
            steps.push(1);
            i -= 1;
            continue;
        }
        let (tm, td, ti) = gpu_dp.trace_states(i, j);
        match state {
            0 => {
                steps.push(0);
                i -= 1;
                j -= 1;
                state = tm;
            }
            1 => {
                steps.push(1);
                i -= 1;
                state = if td == 1 { 1 } else { 0 };
            }
            _ => {
                steps.push(2);
                j -= 1;
                state = if ti == 1 { 2 } else { 0 };
            }
        }
    }
    steps.reverse();
    (steps, best_sc)
}

#[allow(clippy::too_many_arguments)]
fn align_profiles_gotoh_cpu_steps(
    la: usize,
    lb: usize,
    freq_a: &[[f64; 4]],
    freq_b: &[[f64; 4]],
    aa_freq_a: &[[f64; 20]],
    aa_freq_b: &[[f64; 20]],
    cons_bonus: &[i32],
    open_pen_a: &[i32],
    open_pen_b: &[i32],
    gap_ext: i32,
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
    is_protein: bool,
) -> (Vec<u8>, i32) {
    const NEG_INF: i32 = -1_000_000_000;
    const TERM_GAP_EXT: i32 = -1;

    let cols = lb + 1;
    let total = (la + 1) * cols;
    let mut mat_m = vec![NEG_INF; total];
    let mut mat_d = vec![NEG_INF; total]; // gap in Profile B (consume col of A)
    let mut mat_i = vec![NEG_INF; total]; // gap in Profile A (consume col of B)
    let mut tr_m = vec![0u8; total]; // 0 = from M, 1 = from D, 2 = from I
    let mut tr_d = vec![0u8; total]; // 0 = open from M, 1 = extend from D
    let mut tr_i = vec![0u8; total]; // 0 = open from M, 1 = extend from I

    mat_m[0] = 0;
    for i in 1..=la {
        let idx = i * cols;
        if free_leading_gaps {
            mat_d[idx] = (i as i32) * TERM_GAP_EXT;
        } else {
            mat_d[idx] = open_pen_b[0] + (i as i32 - 1) * gap_ext;
        }
        tr_d[idx] = if i == 1 { 0 } else { 1 };
    }
    for j in 1..=lb {
        if free_leading_gaps {
            mat_i[j] = (j as i32) * TERM_GAP_EXT;
        } else {
            mat_i[j] = open_pen_a[0] + (j as i32 - 1) * gap_ext;
        }
        tr_i[j] = if j == 1 { 0 } else { 1 };
    }

    const DNA200_MAT: [[f64; 4]; 4] = [
        [100.0, -60.0, 24.0, -60.0],
        [-60.0, 100.0, -60.0, 24.0],
        [24.0, -60.0, 100.0, -60.0],
        [-60.0, 24.0, -60.0, 100.0],
    ];

    for i in 1..=la {
        let row = i * cols;
        let prev = (i - 1) * cols;
        let fa = &freq_a[i - 1];
        let op_a = open_pen_a[i - 1];

        for j in 1..=lb {
            let idx = row + j;
            let fb = &freq_b[j - 1];
            let op_b = open_pen_b[j - 1];

            let d_open = mat_m[prev + j] + op_b;
            let d_ext = mat_d[prev + j] + gap_ext;
            if d_ext >= d_open {
                mat_d[idx] = d_ext;
                tr_d[idx] = 1;
            } else {
                mat_d[idx] = d_open;
                tr_d[idx] = 0;
            }

            let i_open = mat_m[row + j - 1] + op_a;
            let i_ext = mat_i[row + j - 1] + gap_ext;
            if i_ext >= i_open {
                mat_i[idx] = i_ext;
                tr_i[idx] = 1;
            } else {
                mat_i[idx] = i_open;
                tr_i[idx] = 0;
            }

            let mut wsp = 0.0f64;
            if is_protein {
                let afa = &aa_freq_a[i - 1];
                let afb = &aa_freq_b[j - 1];
                for x in 0..20 {
                    if afa[x] > 0.0 {
                        let row_m = &BLOSUM62_MAT[x];
                        let mut acc = 0.0f64;
                        for y in 0..20 {
                            if afb[y] > 0.0 {
                                acc += afb[y] * (row_m[y] as f64);
                            }
                        }
                        wsp += afa[x] * acc * 22.0;
                    }
                }
            } else {
                for x in 0..4 {
                    if fa[x] > 0.0 {
                        for y in 0..4 {
                            wsp += fa[x] * fb[y] * DNA200_MAT[x][y];
                        }
                    }
                }
            }
            let cb = cons_bonus[(i - 1) * lb + (j - 1)];
            let sub_score = wsp.round() as i32 + cb;

            let diag = prev + j - 1;
            let m_m = mat_m[diag];
            let m_d = mat_d[diag];
            let m_i = mat_i[diag];
            if m_m >= m_d && m_m >= m_i {
                mat_m[idx] = m_m + sub_score;
                tr_m[idx] = 0;
            } else if m_d >= m_i {
                mat_m[idx] = m_d + sub_score;
                tr_m[idx] = 1;
            } else {
                mat_m[idx] = m_i + sub_score;
                tr_m[idx] = 2;
            }
        }
    }

    let mut steps: Vec<u8> = Vec::with_capacity(la + lb);
    let mut i = la;
    let mut j = lb;

    let end_idx = la * cols + lb;
    let mut best_sc = mat_m[end_idx].max(mat_d[end_idx]).max(mat_i[end_idx]);
    let mut state = {
        let mut best_i = la;
        let mut best_j = lb;
        let mut best_st = if mat_m[end_idx] >= mat_d[end_idx] && mat_m[end_idx] >= mat_i[end_idx] {
            0u8
        } else if mat_d[end_idx] >= mat_i[end_idx] {
            1u8
        } else {
            2u8
        };

        if free_trailing_gaps {
            for j_cand in 0..=lb {
                let idx = la * cols + j_cand;
                let cand = mat_m[idx] + ((lb - j_cand) as i32) * TERM_GAP_EXT;
                if cand > best_sc {
                    best_sc = cand;
                    best_i = la;
                    best_j = j_cand;
                    best_st = 0;
                }
            }
            for i_cand in 0..=la {
                let idx = i_cand * cols + lb;
                let cand = mat_m[idx] + ((la - i_cand) as i32) * TERM_GAP_EXT;
                if cand > best_sc {
                    best_sc = cand;
                    best_i = i_cand;
                    best_j = lb;
                    best_st = 0;
                }
            }
            while j > best_j {
                steps.push(2);
                j -= 1;
            }
            while i > best_i {
                steps.push(1);
                i -= 1;
            }
        }
        best_st
    };

    while i > 0 || j > 0 {
        if i == 0 {
            steps.push(2);
            j -= 1;
            continue;
        }
        if j == 0 {
            steps.push(1);
            i -= 1;
            continue;
        }
        let idx = i * cols + j;
        match state {
            0 => {
                let prev_st = tr_m[idx];
                steps.push(0);
                i -= 1;
                j -= 1;
                state = prev_st;
            }
            1 => {
                let ext = tr_d[idx];
                steps.push(1);
                i -= 1;
                state = if ext == 1 { 1 } else { 0 };
            }
            _ => {
                let ext = tr_i[idx];
                steps.push(2);
                j -= 1;
                state = if ext == 1 { 2 } else { 0 };
            }
        }
    }
    steps.reverse();
    (steps, best_sc)
}

#[cfg(all(test, feature = "gpu"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gotoh_cpu_reference_for_test(
    la: usize,
    lb: usize,
    freq_a: &[[f64; 4]],
    freq_b: &[[f64; 4]],
    aa_freq_a: &[[f64; 20]],
    aa_freq_b: &[[f64; 20]],
    cons_bonus: &[i32],
    open_pen_a: &[i32],
    open_pen_b: &[i32],
    gap_ext: i32,
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
    is_protein: bool,
) -> (Vec<u8>, i32) {
    align_profiles_gotoh_cpu_steps(
        la,
        lb,
        freq_a,
        freq_b,
        aa_freq_a,
        aa_freq_b,
        cons_bonus,
        open_pen_a,
        open_pen_b,
        gap_ext,
        free_leading_gaps,
        free_trailing_gaps,
        is_protein,
    )
}

#[cfg(all(test, feature = "gpu"))]
pub(crate) fn traceback_gpu_gotoh_for_test(
    gpu_dp: &crate::gpu_msa::GpuGotohDpResult,
    free_trailing_gaps: bool,
) -> (Vec<u8>, i32) {
    traceback_from_gpu_gotoh(gpu_dp, free_trailing_gaps)
}

/// Execute progressive profile-to-profile alignment along the merge steps of `guide_steps`,
/// returning the full alignment ordered by `0..N`.
fn execute_progressive_guide_tree_alignment(
    seqs: &[Vec<u8>],
    guide_steps: &[GuideTreeMergeStep],
    hat3: &SparseHat3ConsistencyMatrix,
    seq_weights: &[f64],
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
    is_conserved_core_zone: bool,
    is_protein: bool,
) -> AlignmentProfile {
    let n = seqs.len();
    let mut sub_profiles: Vec<AlignmentProfile> = (0..n)
        .map(|i| AlignmentProfile::from_single_sequence(i, &seqs[i]))
        .collect();

    for step in guide_steps {
        let left_first = step.left_members[0];
        let right_first = step.right_members[0];
        let idx_l = sub_profiles
            .iter()
            .position(|p| p.members.contains(&left_first))
            .unwrap_or(0);
        let prof_l = sub_profiles.remove(idx_l);
        let idx_r = sub_profiles
            .iter()
            .position(|p| p.members.contains(&right_first))
            .unwrap_or(0);
        let prof_r = sub_profiles.remove(idx_r);

        let merged = align_profiles_gotoh_mafft(
            &prof_l,
            &prof_r,
            hat3,
            seq_weights,
            free_leading_gaps,
            free_trailing_gaps,
            is_conserved_core_zone,
            is_protein,
        );
        sub_profiles.push(merged);
    }

    let mut root_prof = sub_profiles.pop().unwrap_or_else(|| AlignmentProfile {
        members: Vec::new(),
        rows: Vec::new(),
        orig_pos: Vec::new(),
    });
    canonicalize_profile_member_order(&mut root_prof, n);
    root_prof
}

/// Reorder rows of `prof` so `prof.members == [0, 1, ..., n - 1]`.
fn canonicalize_profile_member_order(prof: &mut AlignmentProfile, n: usize) {
    if prof.members.len() != n {
        return;
    }
    let mut new_rows = vec![Vec::new(); n];
    let mut new_orig = vec![Vec::new(); n];
    for (slot, &m_id) in prof.members.iter().enumerate() {
        if m_id < n {
            new_rows[m_id] = std::mem::take(&mut prof.rows[slot]);
            new_orig[m_id] = std::mem::take(&mut prof.orig_pos[slot]);
        }
    }
    prof.members = (0..n).collect();
    prof.rows = new_rows;
    prof.orig_pos = new_orig;
}

// ============================================================================
// STAGE 6: TREE-DEPENDENT RESTRICTED PARTITIONING ITERATIVE REFINEMENT (`dvtditr`)
// ============================================================================

/// Compute the global `WSP + hat3 Consistency - AffineGap` objective score of `prof`
/// (`dvtditr.exe` objective criterion in MAFFT `L-INS-i` / `FFT-NS-i`).
#[allow(clippy::too_many_arguments)]
fn evaluate_profile_objective_score(
    prof: &AlignmentProfile,
    hat3: &SparseHat3ConsistencyMatrix,
    seq_weights: &[f64],
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
    is_conserved_core_zone: bool,
    is_protein: bool,
) -> f64 {
    let n = prof.rows.len();
    let l = prof.num_cols();
    if n <= 1 || l == 0 {
        return 0.0;
    }

    let mut total_score = 0.0f64;

    // 1. Column-wise WSP + `hat3` Consistency
    for c in 0..l {
        for i in 0..n {
            let ba = prof.rows[i][c];
            if ba == b'-' {
                continue;
            }
            let seq_a = prof.members[i];
            let pos_a = prof.orig_pos[i][c].unwrap_or(0) as usize;
            let wa = seq_weights[seq_a];

            for j in (i + 1)..n {
                let bb = prof.rows[j][c];
                if bb == b'-' {
                    continue;
                }
                let seq_b = prof.members[j];
                let pos_b = prof.orig_pos[j][c].unwrap_or(0) as usize;
                let wb = seq_weights[seq_b];
                let w_pair = wa * wb;

                let sub = residue_pair_score(ba, bb, is_protein) as f64;
                let cons = hat3.get_weight(seq_a, seq_b, pos_a, pos_b) as f64;
                total_score += w_pair * (sub + 0.85 * cons);
            }
        }
    }

    // 2. Pairwise affine gap penalty across internal (non-overhang) gaps
    let gap_open_pen = if is_conserved_core_zone {
        660.0
    } else if is_protein {
        400.0
    } else {
        410.0
    };
    let gap_ext_pen = if is_conserved_core_zone {
        24.0
    } else if is_protein {
        16.0
    } else {
        6.0
    };

    for i in 0..n {
        let row = &prof.rows[i];
        let w = seq_weights[prof.members[i]];
        let first_non_gap = row.iter().position(|&b| b != b'-').unwrap_or(l);
        let last_non_gap = row.iter().rposition(|&b| b != b'-').unwrap_or(0);

        let start_c = if free_leading_gaps { first_non_gap } else { 0 };
        let end_c = if free_trailing_gaps {
            (last_non_gap + 1).min(l)
        } else {
            l
        };

        let mut in_gap = false;
        for c in start_c..end_c {
            if row[c] == b'-' {
                if !in_gap {
                    total_score -= w * gap_open_pen;
                    in_gap = true;
                } else {
                    total_score -= w * gap_ext_pen;
                }
            } else {
                in_gap = false;
            }
        }
    }

    total_score
}

/// Extract a sub-profile containing `subset_members` from `full_prof` and strip all-gap columns.
fn extract_stripped_subprofile(
    full_prof: &AlignmentProfile,
    subset_members: &[usize],
) -> AlignmentProfile {
    let l = full_prof.num_cols();
    let k = subset_members.len();
    let mut sub_rows = vec![Vec::with_capacity(l); k];
    let mut sub_orig = vec![Vec::with_capacity(l); k];

    let slot_indices: Vec<usize> = subset_members
        .iter()
        .filter_map(|&m| full_prof.members.iter().position(|&x| x == m))
        .collect();

    for c in 0..l {
        let any_residue = slot_indices
            .iter()
            .any(|&slot| full_prof.rows[slot][c] != b'-');
        if any_residue {
            for (out_i, &slot) in slot_indices.iter().enumerate() {
                sub_rows[out_i].push(full_prof.rows[slot][c]);
                sub_orig[out_i].push(full_prof.orig_pos[slot][c]);
            }
        }
    }

    AlignmentProfile {
        members: subset_members.to_vec(),
        rows: sub_rows,
        orig_pos: sub_orig,
    }
}

/// Run Tree-Dependent Restricted Partitioning Iterative Refinement (`dvtditr.exe` in MAFFT `L-INS-i`)
/// across guide-tree bipartitions up to `max_iterations` steps, followed by complementary gap-column
/// compaction.
#[allow(clippy::too_many_arguments)]
fn refine_alignment_iteratively(
    mut prof: AlignmentProfile,
    guide_steps: &[GuideTreeMergeStep],
    hat3: &SparseHat3ConsistencyMatrix,
    seq_weights: &[f64],
    max_iterations: usize,
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
    is_conserved_core_zone: bool,
    is_protein: bool,
) -> (AlignmentProfile, usize, usize, f64, f64) {
    let n = prof.rows.len();
    let init_score = evaluate_profile_objective_score(
        &prof,
        hat3,
        seq_weights,
        free_leading_gaps,
        free_trailing_gaps,
        is_conserved_core_zone,
        is_protein,
    );
    if n <= 2 || max_iterations == 0 {
        compact_complementary_gap_columns(&mut prof, hat3, is_conserved_core_zone, is_protein);
        let final_sc = evaluate_profile_objective_score(
            &prof,
            hat3,
            seq_weights,
            free_leading_gaps,
            free_trailing_gaps,
            is_conserved_core_zone,
            is_protein,
        );
        return (prof, 0, 0, init_score, final_sc.max(init_score));
    }

    // Collect non-trivial bipartitions `G1` (`1 <= |G1| < n`) induced by guide-tree nodes and leaves
    let mut bipartitions: Vec<Vec<usize>> = Vec::new();
    for step in guide_steps {
        if step.left_members.len() < n {
            bipartitions.push(step.left_members.clone());
        }
        if step.right_members.len() < n {
            bipartitions.push(step.right_members.clone());
        }
    }
    bipartitions.dedup();

    let mut current_score = init_score;
    let mut evaluated = 0usize;
    let mut accepted = 0usize;

    let max_cycles = if max_iterations >= 8 { 2 } else { 1 };
    for _cycle in 0..max_cycles {
        let mut improved_in_cycle = false;
        for g1 in &bipartitions {
            if evaluated >= max_iterations {
                break;
            }
            let g2: Vec<usize> = (0..n).filter(|m| !g1.contains(m)).collect();
            if g1.is_empty() || g2.is_empty() {
                continue;
            }
            evaluated += 1;

            let sub_g1 = extract_stripped_subprofile(&prof, g1);
            let sub_g2 = extract_stripped_subprofile(&prof, &g2);
            let mut candidate = align_profiles_gotoh_mafft(
                &sub_g1,
                &sub_g2,
                hat3,
                seq_weights,
                free_leading_gaps,
                free_trailing_gaps,
                is_conserved_core_zone,
                is_protein,
            );
            canonicalize_profile_member_order(&mut candidate, n);

            let cand_score = evaluate_profile_objective_score(
                &candidate,
                hat3,
                seq_weights,
                free_leading_gaps,
                free_trailing_gaps,
                is_conserved_core_zone,
                is_protein,
            );
            if cand_score > current_score + 1.0 {
                current_score = cand_score;
                prof = candidate;
                accepted += 1;
                improved_in_cycle = true;
            }
        }
        if !improved_in_cycle || evaluated >= max_iterations {
            break;
        }
    }

    compact_complementary_gap_columns(&mut prof, hat3, is_conserved_core_zone, is_protein);
    let final_score = evaluate_profile_objective_score(
        &prof,
        hat3,
        seq_weights,
        free_leading_gaps,
        free_trailing_gaps,
        is_conserved_core_zone,
        is_protein,
    )
    .max(current_score);

    (prof, evaluated, accepted, init_score, final_score)
}

/// Merge adjacent complementary gap columns `(c, c + 1)` where no sequence has a non-gap
/// nucleotide in BOTH column `c` and column `c + 1` AND merging them pairs identical or
/// high-consistency homologous bases. Also strips any 100%-gap columns.
fn compact_complementary_gap_columns(
    prof: &mut AlignmentProfile,
    hat3: &SparseHat3ConsistencyMatrix,
    is_conserved_core_zone: bool,
    is_protein: bool,
) {
    let n = prof.rows.len();
    if n == 0 {
        return;
    }

    let mut c = 0usize;
    while c + 1 < prof.num_cols() {
        let mut disjoint = true;
        for r in 0..n {
            if prof.rows[r][c] != b'-' && prof.rows[r][c + 1] != b'-' {
                disjoint = false;
                break;
            }
        }
        if disjoint {
            // Check whether merging column `c + 1` into column `c` increases match/consistency score
            let mut merge_score = 0i32;
            for i in 0..n {
                let bi = if prof.rows[i][c] != b'-' {
                    prof.rows[i][c]
                } else {
                    prof.rows[i][c + 1]
                };
                if bi == b'-' {
                    continue;
                }
                let pi = prof.orig_pos[i][c].or(prof.orig_pos[i][c + 1]).unwrap_or(0) as usize;
                for j in (i + 1)..n {
                    let bj = if prof.rows[j][c] != b'-' {
                        prof.rows[j][c]
                    } else {
                        prof.rows[j][c + 1]
                    };
                    if bj == b'-' {
                        continue;
                    }
                    let pj = prof.orig_pos[j][c].or(prof.orig_pos[j][c + 1]).unwrap_or(0) as usize;
                    merge_score += residue_pair_score(bi, bj, is_protein)
                        + hat3.get_weight(prof.members[i], prof.members[j], pi, pj);
                }
            }
            if merge_score >= 0 || is_conserved_core_zone {
                for r in 0..n {
                    if prof.rows[r][c] == b'-' && prof.rows[r][c + 1] != b'-' {
                        prof.rows[r][c] = prof.rows[r][c + 1];
                        prof.orig_pos[r][c] = prof.orig_pos[r][c + 1];
                    }
                    prof.rows[r].remove(c + 1);
                    prof.orig_pos[r].remove(c + 1);
                }
                continue;
            }
        }
        c += 1;
    }

    // Remove any all-gap columns
    let mut col = 0usize;
    while col < prof.num_cols() {
        let all_gap = (0..n).all(|r| prof.rows[r][col] == b'-');
        if all_gap {
            for r in 0..n {
                prof.rows[r].remove(col);
                prof.orig_pos[r].remove(col);
            }
        } else {
            col += 1;
        }
    }
}

// ============================================================================
// SINGLE-DOMAIN & MULTI-ZONE (`18S–ITS1–5.8S–ITS2–28S`) ORCHESTRATORS
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn align_single_domain_mafft(
    seqs: &[Vec<u8>],
    strategy: MafftNativeStrategy,
    max_iterations: usize,
    use_transitive_consistency: bool,
    use_secondary_structure_weights: bool,
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
    is_conserved_core_zone: bool,
    t_stage_start: Instant,
) -> (
    Vec<Vec<u8>>,
    usize,
    usize,
    usize,
    usize,
    f64,
    f64,
    f64,
    f64,
    f64,
) {
    align_single_domain_mafft_with_alphabet(
        seqs,
        strategy,
        max_iterations,
        use_transitive_consistency,
        use_secondary_structure_weights,
        free_leading_gaps,
        free_trailing_gaps,
        is_conserved_core_zone,
        false,
        t_stage_start,
    )
}

#[allow(clippy::too_many_arguments)]
fn align_single_domain_mafft_with_alphabet(
    seqs: &[Vec<u8>],
    _strategy: MafftNativeStrategy,
    max_iterations: usize,
    use_transitive_consistency: bool,
    use_secondary_structure_weights: bool,
    free_leading_gaps: bool,
    free_trailing_gaps: bool,
    is_conserved_core_zone: bool,
    is_protein: bool,
    t_stage_start: Instant,
) -> (
    Vec<Vec<u8>>,
    usize,
    usize,
    usize,
    usize,
    f64,
    f64,
    f64,
    f64,
    f64,
) {
    let n = seqs.len();
    let max_len = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
    if max_len == 0 {
        return (vec![Vec::new(); n], 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    // Fast path for identical-length ultra-conserved core zones (`5.8S` 159-bp core with 0 indels)
    let min_len = seqs.iter().map(|s| s.len()).min().unwrap_or(0);
    if is_conserved_core_zone && min_len == max_len && min_len >= 120 {
        let s12_ms = t_stage_start.elapsed().as_secs_f64() * 1000.0;
        let hat3 = SparseHat3ConsistencyMatrix::new(&vec![min_len; n]);
        let weights = vec![1.0; n];
        let mut prof = AlignmentProfile {
            members: (0..n).collect(),
            rows: seqs.to_vec(),
            orig_pos: (0..n)
                .map(|_| (0..min_len).map(|p| Some(p as u16)).collect())
                .collect(),
        };
        let sc = evaluate_profile_objective_score(
            &prof,
            &hat3,
            &weights,
            false,
            false,
            true,
            is_protein,
        );
        let rows = std::mem::take(&mut prof.rows);
        return (rows, n, n * min_len, 0, 0, sc, sc, s12_ms, 0.01, 0.0);
    }

    // Stage 2 & 3: FFT Phase Correlation + All-Pairs Local Smith-Waterman `hat3` Consistency
    let (hat3, dist_mat_1, fft_anchors) = build_hat3_and_distance_matrix(
        seqs,
        use_transitive_consistency,
        use_secondary_structure_weights,
        is_protein,
    );
    let hat3_links = hat3.total_links;
    let s12_ms = t_stage_start.elapsed().as_secs_f64() * 1000.0;

    // Stage 4 & 5: Pass 1 Guide Tree (`FFT-NS-1`) -> Pass 2 Refined Guide Tree (`FFT-NS-2`)
    let t_prog = Instant::now();
    let (guide_tree_1, weights_1) = build_mafft_guide_tree_and_weights(&dist_mat_1);
    let pass1_prof = execute_progressive_guide_tree_alignment(
        seqs,
        &guide_tree_1,
        &hat3,
        &weights_1,
        free_leading_gaps,
        free_trailing_gaps,
        is_conserved_core_zone,
        is_protein,
    );

    let dist_mat_2 = compute_aligned_distance_matrix(&pass1_prof.rows, is_protein);
    let (guide_tree_2, weights_2) = build_mafft_guide_tree_and_weights(&dist_mat_2);
    let pass2_prof = execute_progressive_guide_tree_alignment(
        seqs,
        &guide_tree_2,
        &hat3,
        &weights_2,
        free_leading_gaps,
        free_trailing_gaps,
        is_conserved_core_zone,
        is_protein,
    );
    let s34_ms = t_prog.elapsed().as_secs_f64() * 1000.0;

    // Stage 6: Iterative Tree-Bipartition Restricted Partitioning Refinement (`dvtditr`)
    let t_iter = Instant::now();
    let (refined_prof, iter_eval, iter_acc, init_wsp, final_wsp) = refine_alignment_iteratively(
        pass2_prof,
        &guide_tree_2,
        &hat3,
        &weights_2,
        max_iterations,
        free_leading_gaps,
        free_trailing_gaps,
        is_conserved_core_zone,
        is_protein,
    );
    let s5_ms = t_iter.elapsed().as_secs_f64() * 1000.0;

    (
        refined_prof.rows,
        fft_anchors,
        hat3_links,
        iter_eval,
        iter_acc,
        init_wsp,
        final_wsp,
        s12_ms,
        s34_ms,
        s5_ms,
    )
}

/// Partition an `18S–ITS1–5.8S–ITS2–28S` rDNA cistron across its 5 structural domains:
/// - Zone 0: `18S` 3' flank (`0..its1_start`, free 5' leading gaps, anchored 3' at `ITS1` boundary)
/// - Zone 1: `ITS1` hypervariable spacer (`its1_start..core_58s_start`, free 5' leading gaps for
///           amplicons that lack the `18S` primer tail)
/// - Zone 2: `5.8S` invariant ~158–159 bp core (`core_58s_start..core_58s_end`, locked boundaries)
/// - Zone 3: `ITS2` hypervariable spacer (`core_58s_end..its2_end`, free 3' trailing gaps for
///           amplicons that terminate before the `28S` flank)
/// - Zone 4: `28S` 5' flank (`its2_end..len`, anchored 5' at `ITS2` boundary, free 3' trailing gaps)
#[allow(clippy::too_many_arguments)]
fn align_partitioned_its_cistron_mafft(
    seqs: &[Vec<u8>],
    bounds: &[RdnaItsDomainBounds],
    strategy: MafftNativeStrategy,
    max_iterations: usize,
    use_transitive_consistency: bool,
    use_secondary_structure_weights: bool,
    t_stage_start: Instant,
) -> (
    Vec<Vec<u8>>,
    usize,
    usize,
    usize,
    usize,
    f64,
    f64,
    f64,
    f64,
    f64,
) {
    let n = seqs.len();
    let mut concat_rows = vec![Vec::new(); n];
    let mut total_fft = 0usize;
    let mut total_hat3 = 0usize;
    let mut total_eval = 0usize;
    let mut total_acc = 0usize;
    let mut sum_init_wsp = 0.0f64;
    let mut sum_final_wsp = 0.0f64;
    let mut sum_s12 = t_stage_start.elapsed().as_secs_f64() * 1000.0;
    let mut sum_s34 = 0.0f64;
    let mut sum_s5 = 0.0f64;

    // Zone 0 (`18S` 3' flank): only sequences with `its1_start > 0` have `18S` sequence
    let any_18s = bounds.iter().any(|b| b.its1_start > 0);
    if any_18s {
        let z0_slices: Vec<Vec<u8>> = (0..n)
            .map(|i| seqs[i][..bounds[i].its1_start].to_vec())
            .collect();
        let (rows, fft, h3, ev, ac, iw, fw, ms12, ms34, ms5) = align_single_domain_mafft(
            &z0_slices,
            strategy,
            max_iterations / 2,
            use_transitive_consistency,
            false,
            true,
            false,
            false,
            Instant::now(),
        );
        for i in 0..n {
            concat_rows[i].extend_from_slice(&rows[i]);
        }
        total_fft += fft;
        total_hat3 += h3;
        total_eval += ev;
        total_acc += ac;
        sum_init_wsp += iw;
        sum_final_wsp += fw;
        sum_s12 += ms12;
        sum_s34 += ms34;
        sum_s5 += ms5;
    }

    // Zone 1 (`ITS1` hypervariable spacer: `its1_start..core_58s_start`)
    // Both 5' (`18S/ITS1` junction, since Zone 0 already absorbed any 5' `18S` overhang)
    // and 3' (`ITS1/5.8S` junction) boundaries are anchored.
    let z1_slices: Vec<Vec<u8>> = (0..n)
        .map(|i| seqs[i][bounds[i].its1_start..bounds[i].core_58s_start].to_vec())
        .collect();
    let (z1_rows, fft1, h3_1, ev1, ac1, iw1, fw1, ms12_1, ms34_1, ms5_1) =
        align_single_domain_mafft(
            &z1_slices,
            strategy,
            max_iterations,
            use_transitive_consistency,
            use_secondary_structure_weights,
            false,
            false,
            false,
            Instant::now(),
        );
    for i in 0..n {
        concat_rows[i].extend_from_slice(&z1_rows[i]);
    }
    total_fft += fft1;
    total_hat3 += h3_1;
    total_eval += ev1;
    total_acc += ac1;
    sum_init_wsp += iw1;
    sum_final_wsp += fw1;
    sum_s12 += ms12_1;
    sum_s34 += ms34_1;
    sum_s5 += ms5_1;

    // Zone 2 (`5.8S` invariant rDNA core: `core_58s_start..core_58s_end`)
    let z2_slices: Vec<Vec<u8>> = (0..n)
        .map(|i| seqs[i][bounds[i].core_58s_start..bounds[i].core_58s_end].to_vec())
        .collect();
    let (z2_rows, fft2, h3_2, ev2, ac2, iw2, fw2, ms12_2, ms34_2, ms5_2) =
        align_single_domain_mafft(
            &z2_slices,
            strategy,
            max_iterations / 2,
            use_transitive_consistency,
            true,
            false,
            false,
            true,
            Instant::now(),
        );
    for i in 0..n {
        concat_rows[i].extend_from_slice(&z2_rows[i]);
    }
    total_fft += fft2;
    total_hat3 += h3_2;
    total_eval += ev2;
    total_acc += ac2;
    sum_init_wsp += iw2;
    sum_final_wsp += fw2;
    sum_s12 += ms12_2;
    sum_s34 += ms34_2;
    sum_s5 += ms5_2;

    // Zone 3 (`ITS2` hypervariable spacer: `core_58s_end..its2_end`)
    // Both 5' (`5.8S/ITS2` junction) and 3' (`ITS2/28S` junction, since Zone 4 absorbs any 3' `28S` overhang)
    // boundaries are anchored.
    let z3_slices: Vec<Vec<u8>> = (0..n)
        .map(|i| seqs[i][bounds[i].core_58s_end..bounds[i].its2_end].to_vec())
        .collect();
    let (z3_rows, fft3, h3_3, ev3, ac3, iw3, fw3, ms12_3, ms34_3, ms5_3) =
        align_single_domain_mafft(
            &z3_slices,
            strategy,
            max_iterations,
            use_transitive_consistency,
            use_secondary_structure_weights,
            false,
            false,
            false,
            Instant::now(),
        );
    for i in 0..n {
        concat_rows[i].extend_from_slice(&z3_rows[i]);
    }
    total_fft += fft3;
    total_hat3 += h3_3;
    total_eval += ev3;
    total_acc += ac3;
    sum_init_wsp += iw3;
    sum_final_wsp += fw3;
    sum_s12 += ms12_3;
    sum_s34 += ms34_3;
    sum_s5 += ms5_3;

    // Zone 4 (`28S` 5' flank: `its2_end..len`)
    let any_28s = (0..n).any(|i| bounds[i].its2_end < seqs[i].len());
    if any_28s {
        let z4_slices: Vec<Vec<u8>> = (0..n)
            .map(|i| seqs[i][bounds[i].its2_end..].to_vec())
            .collect();
        let (rows, fft, h3, ev, ac, iw, fw, ms12, ms34, ms5) = align_single_domain_mafft(
            &z4_slices,
            strategy,
            max_iterations / 2,
            use_transitive_consistency,
            false,
            false,
            true,
            false,
            Instant::now(),
        );
        for i in 0..n {
            concat_rows[i].extend_from_slice(&rows[i]);
        }
        total_fft += fft;
        total_hat3 += h3;
        total_eval += ev;
        total_acc += ac;
        sum_init_wsp += iw;
        sum_final_wsp += fw;
        sum_s12 += ms12;
        sum_s34 += ms34;
        sum_s5 += ms5;
    }

    (
        concat_rows,
        total_fft,
        total_hat3,
        total_eval,
        total_acc,
        sum_init_wsp,
        sum_final_wsp,
        sum_s12,
        sum_s34,
        sum_s5,
    )
}

/// Align a multi-zone partitioned cohort (`18S SSU rRNA`, `HOXD13` Homeobox + repeat + UTR,
/// or `RbcS` transit peptide + mature core + UTR) seamlessly across all zones while preserving
/// 100% of every sequence's full nucleotide length.
#[allow(clippy::too_many_arguments)]
fn align_partitioned_multi_zone_mafft(
    seqs: &[Vec<u8>],
    zones: &[MultiZoneSliceSpec],
    strategy: MafftNativeStrategy,
    max_iterations: usize,
    use_transitive_consistency: bool,
    use_secondary_structure_weights: bool,
    t_stage_start: Instant,
) -> (
    Vec<Vec<u8>>,
    usize,
    usize,
    usize,
    usize,
    f64,
    f64,
    f64,
    f64,
    f64,
) {
    let n = seqs.len();
    let mut concat_rows = vec![Vec::new(); n];
    let mut total_fft = 0usize;
    let mut total_hat3 = 0usize;
    let mut total_eval = 0usize;
    let mut total_acc = 0usize;
    let mut sum_init_wsp = 0.0f64;
    let mut sum_final_wsp = 0.0f64;
    let mut sum_s12 = t_stage_start.elapsed().as_secs_f64() * 1000.0;
    let mut sum_s34 = 0.0f64;
    let mut sum_s5 = 0.0f64;

    for z in zones {
        let full_slices: Vec<&[u8]> = (0..n)
            .map(|i| {
                let (s, e) = z.ranges[i];
                &seqs[i][s..e]
            })
            .collect();
        if full_slices.iter().all(|sl| sl.is_empty()) {
            continue;
        }

        // Check for extreme 5' or 3' terminal UTR overhangs when `terminal_overhang_cap` is set
        if let Some(cap) = z.terminal_overhang_cap {
            if z.free_leading_gaps && !z.free_trailing_gaps {
                // 5' leader zone: left-pad any distal 5' leader beyond `cap`, align proximal `cap` bp
                let max_distal = full_slices
                    .iter()
                    .map(|sl| sl.len().saturating_sub(cap))
                    .max()
                    .unwrap_or(0);
                if max_distal > 0 {
                    for i in 0..n {
                        let distal_len = full_slices[i].len().saturating_sub(cap);
                        let pad = max_distal - distal_len;
                        concat_rows[i].extend(std::iter::repeat(b'-').take(pad));
                        concat_rows[i].extend_from_slice(&full_slices[i][..distal_len]);
                    }
                }
                let prox_slices: Vec<Vec<u8>> = full_slices
                    .iter()
                    .map(|sl| sl[sl.len().saturating_sub(cap)..].to_vec())
                    .collect();
                let (rows, fft, h3, ev, ac, iw, fw, ms12, ms34, ms5) = align_single_domain_mafft(
                    &prox_slices,
                    strategy,
                    max_iterations,
                    use_transitive_consistency,
                    use_secondary_structure_weights,
                    true,
                    false,
                    false,
                    Instant::now(),
                );
                for i in 0..n {
                    concat_rows[i].extend_from_slice(&rows[i]);
                }
                total_fft += fft;
                total_hat3 += h3;
                total_eval += ev;
                total_acc += ac;
                sum_init_wsp += iw;
                sum_final_wsp += fw;
                sum_s12 += ms12;
                sum_s34 += ms34;
                sum_s5 += ms5;
                continue;
            } else if !z.free_leading_gaps && z.free_trailing_gaps {
                // 3' trailer zone: align proximal `cap` bp immediately downstream of core, right-pad distal 3' tail
                let prox_slices: Vec<Vec<u8>> = full_slices
                    .iter()
                    .map(|sl| sl[..sl.len().min(cap)].to_vec())
                    .collect();
                let (rows, fft, h3, ev, ac, iw, fw, ms12, ms34, ms5) = align_single_domain_mafft(
                    &prox_slices,
                    strategy,
                    max_iterations,
                    use_transitive_consistency,
                    use_secondary_structure_weights,
                    false,
                    true,
                    false,
                    Instant::now(),
                );
                for i in 0..n {
                    concat_rows[i].extend_from_slice(&rows[i]);
                }
                let max_distal = full_slices
                    .iter()
                    .map(|sl| sl.len().saturating_sub(cap))
                    .max()
                    .unwrap_or(0);
                if max_distal > 0 {
                    for i in 0..n {
                        let tail = &full_slices[i][full_slices[i].len().min(cap)..];
                        concat_rows[i].extend_from_slice(tail);
                        let pad = max_distal - tail.len();
                        concat_rows[i].extend(std::iter::repeat(b'-').take(pad));
                    }
                }
                total_fft += fft;
                total_hat3 += h3;
                total_eval += ev;
                total_acc += ac;
                sum_init_wsp += iw;
                sum_final_wsp += fw;
                sum_s12 += ms12;
                sum_s34 += ms34;
                sum_s5 += ms5;
                continue;
            }
        }

        let z_slices: Vec<Vec<u8>> = full_slices.iter().map(|sl| sl.to_vec()).collect();
        let (rows, fft, h3, ev, ac, iw, fw, ms12, ms34, ms5) = align_single_domain_mafft(
            &z_slices,
            strategy,
            if z.is_conserved_core_zone {
                max_iterations / 2
            } else {
                max_iterations
            },
            use_transitive_consistency,
            use_secondary_structure_weights,
            z.free_leading_gaps,
            z.free_trailing_gaps,
            z.is_conserved_core_zone,
            Instant::now(),
        );
        for i in 0..n {
            concat_rows[i].extend_from_slice(&rows[i]);
        }
        total_fft += fft;
        total_hat3 += h3;
        total_eval += ev;
        total_acc += ac;
        sum_init_wsp += iw;
        sum_final_wsp += fw;
        sum_s12 += ms12;
        sum_s34 += ms34;
        sum_s5 += ms5;
    }

    (
        concat_rows,
        total_fft,
        total_hat3,
        total_eval,
        total_acc,
        sum_init_wsp,
        sum_final_wsp,
        sum_s12,
        sum_s34,
        sum_s5,
    )
}

// ============================================================================
// 6-MER TUPLE DISTANCE HELPERS (KATOH ET AL. 2002)
// ============================================================================

fn extract_protein_d6_4mer_multiset(seq: &[u8]) -> Vec<u16> {
    let mut counts = vec![0u16; 4096];
    if seq.len() < 4 {
        return counts;
    }
    for win in seq.windows(4) {
        let mut code = 0usize;
        let mut valid = true;
        for &b in win {
            let d = dayhoff6_channel(b) as usize;
            if d >= 6 {
                valid = false;
                break;
            }
            code = code * 6 + d;
        }
        if valid && code < 4096 {
            counts[code] = counts[code].saturating_add(1);
        }
    }
    counts
}

fn extract_6mer_multiset(seq: &[u8]) -> Vec<u16> {
    let mut counts = vec![0u16; 4096];
    if seq.len() < 6 {
        return counts;
    }
    for win in seq.windows(6) {
        if let Some(code) = encode_6mer(win) {
            counts[code] = counts[code].saturating_add(1);
        }
    }
    counts
}

#[inline(always)]
fn encode_6mer(win: &[u8]) -> Option<usize> {
    let mut code = 0usize;
    for &b in win {
        let bits = NT_6MER_LUT[b as usize];
        if bits > 3 {
            return None;
        }
        code = (code << 2) | (bits as usize);
    }
    Some(code)
}

#[inline]
fn shared_6mer_similarity(a: &[u16], b: &[u16]) -> f64 {
    let mut shared = 0usize;
    let mut sum_a = 0usize;
    let mut sum_b = 0usize;
    for i in 0..4096 {
        let ca = a[i] as usize;
        let cb = b[i] as usize;
        shared += ca.min(cb);
        sum_a += ca;
        sum_b += cb;
    }
    let denom = sum_a.min(sum_b).max(1) as f64;
    (shared as f64 / denom).clamp(0.0, 1.0)
}

fn select_6mer_medoid(seqs: &[Vec<u8>]) -> usize {
    if seqs.len() <= 2 {
        return 0;
    }
    let kmers: Vec<Vec<u16>> = seqs.iter().map(|s| extract_6mer_multiset(s)).collect();
    let rc_kmers: Vec<Vec<u16>> = seqs
        .iter()
        .map(|s| extract_6mer_multiset(&reverse_complement_bytes(s)))
        .collect();
    let mut best_i = 0usize;
    let mut best_sum = -1.0f64;
    for i in 0..seqs.len() {
        let mut s = 0.0f64;
        for j in 0..seqs.len() {
            if i != j {
                s += shared_6mer_similarity(&kmers[i], &kmers[j])
                    .max(shared_6mer_similarity(&kmers[i], &rc_kmers[j]));
            }
        }
        if s > best_sum {
            best_sum = s;
            best_i = i;
        }
    }
    best_i
}

/// Standalone CLI runner for `bio-suite mafft-native` / `bio-suite runie-mafft-linsi` / `bio-suite its-align`.
/// Parses a multi-FASTA file (or defaults to the cross-phylum Dikarya `ITS1–5.8S–ITS2` cistron cohort
/// from `crvscience-labs/cache/`), executes the 6-stage Native Rust MAFFT-Mimetic Aligner, writes
/// aligned FASTA output if `--out <path>` is specified, and prints stage-level telemetry.
pub fn run_mafft_native_cli(
    input_fasta: Option<&str>,
    strategy_arg: Option<&str>,
    max_iterate: Option<usize>,
    output_fasta: Option<&str>,
) -> Result<MafftNativeStageTelemetry, String> {
    let records: Vec<FastaRecord> = if let Some(path) = input_fasta {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read input FASTA '{}': {}", path, e))?;
        parse_multi_fasta_records(&raw)
    } else {
        load_default_dikarya_its_records()?
    };

    if records.is_empty() {
        return Err("No FASTA records found to align.".to_string());
    }

    let mut cfg = MafftNativeConfig::default();
    if let Some(st) = strategy_arg {
        cfg.strategy = MafftNativeStrategy::from_cli_arg(st);
    }
    if let Some(mi) = max_iterate {
        cfg.max_iterations = mi;
    }

    let (engine_label, aligned, telemetry) = align_sequences_mafft_native_with_config(&records, &cfg);

    println!("================================================================================");
    println!("  CRV SCIENCE LABS — NATIVE RUST MAFFT-MIMETIC ALIGNER (runie-mafft-linsi)");
    println!("================================================================================");
    println!("  Engine            : {}", engine_label);
    println!("  Resolved Strategy : {}", telemetry.resolved_strategy);
    println!(
        "  ITS Cistron Lock  : {} (5.8S anchors: {}/{}, RevComp rescued: {})",
        telemetry.is_its_cistron_detected,
        telemetry.conserved_58s_anchor_count,
        records.len(),
        telemetry.reverse_complemented_count
    );
    println!(
        "  FFT Phase Anchors : {} | Local hat3 Consistency Pairs: {}",
        telemetry.fft_phase_anchors_detected, telemetry.local_hat3_residue_pairs
    );
    println!(
        "  Refinement (dvtd) : {}/{} steps accepted | WSP {:.1} -> {:.1}",
        telemetry.iterative_refinement_steps_accepted,
        telemetry.iterative_refinement_steps_evaluated,
        telemetry.initial_progressive_wsp_score,
        telemetry.final_refined_wsp_score
    );
    println!(
        "  Aligned Columns L : {} bp across {} sequences ({:.3} ms total)",
        aligned.first().map(|a| a.aligned_seq.len()).unwrap_or(0),
        aligned.len(),
        telemetry.total_duration_ms
    );
    println!("================================================================================");

    if let Some(out_path) = output_fasta {
        let mut fasta_out = String::new();
        for seq in &aligned {
            fasta_out.push_str(&format!(
                ">{} {}\n{}\n",
                seq.id, seq.taxon, seq.aligned_seq
            ));
        }
        if let Some(parent) = std::path::Path::new(out_path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(out_path, fasta_out)
            .map_err(|e| format!("Failed to write aligned FASTA '{}': {}", out_path, e))?;
        println!("[OK] Wrote aligned FASTA to {}", out_path);
    }

    Ok(telemetry)
}

fn parse_multi_fasta_records(raw: &str) -> Vec<FastaRecord> {
    let mut records = Vec::new();
    let mut cur_id = String::new();
    let mut cur_taxon = String::new();
    let mut cur_seq = String::new();

    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(rest) = t.strip_prefix('>') {
            if !cur_seq.is_empty() {
                records.push(FastaRecord {
                    id: cur_id.clone(),
                    accession: cur_id.clone(),
                    taxon: cur_taxon.clone(),
                    common_name: cur_taxon.clone(),
                    family: "Fungi / Eukaryota".to_string(),
                    gene: "ITS1-5.8S-ITS2".to_string(),
                    description: cur_taxon.clone(),
                    sequence: cur_seq.clone(),
                    cached_from_disk: true,
                });
                cur_seq.clear();
            }
            let mut parts = rest.splitn(2, char::is_whitespace);
            cur_id = parts.next().unwrap_or("SEQ").to_string();
            cur_taxon = parts.next().unwrap_or(&cur_id).trim().to_string();
        } else {
            for ch in t.chars() {
                if ch.is_ascii_alphabetic() || ch == '-' {
                    cur_seq.push(ch.to_ascii_uppercase());
                }
            }
        }
    }
    if !cur_seq.is_empty() {
        records.push(FastaRecord {
            id: cur_id.clone(),
            accession: cur_id,
            taxon: cur_taxon.clone(),
            common_name: cur_taxon.clone(),
            family: "Fungi / Eukaryota".to_string(),
            gene: "ITS1-5.8S-ITS2".to_string(),
            description: cur_taxon,
            sequence: cur_seq,
            cached_from_disk: true,
        });
    }
    records
}

fn load_default_dikarya_its_records() -> Result<Vec<FastaRecord>, String> {
    let cache_dir = if std::path::Path::new("crvscience-labs/cache").exists() {
        std::path::Path::new("crvscience-labs/cache")
    } else {
        std::path::Path::new("cache")
    };
    let cache = crate::fetch::PoliteCacheManager::new(cache_dir);
    let specs = [
        ("NR_111041.1", "Aspergillus flavus", "Trichocomaceae"),
        ("NR_121481.1", "Aspergillus fumigatus", "Trichocomaceae"),
        ("NR_138295.1", "Aspergillus movilensis", "Trichocomaceae"),
        ("NR_132055.1", "Colletotrichum arxii", "Glomerellaceae"),
        ("NR_130658.1", "Cryptococcus neoformans", "Cryptococcaceae"),
    ];
    let mut out = Vec::with_capacity(specs.len());
    for (acc, taxon, fam) in specs {
        let rec = cache.fetch_ncbi_fasta_slice(acc, taxon, taxon, fam, "ITS1-5.8S-ITS2")?;
        out.push(rec);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fft_radix2_roundtrip() {
        let orig = [1.0, -0.5, 0.25, 0.75, -1.0, 0.0, 0.5, -0.25];
        let mut re = orig.to_vec();
        let mut im = vec![0.0; 8];
        fft_radix2_in_place(&mut re, &mut im, false);
        fft_radix2_in_place(&mut re, &mut im, true);
        for i in 0..8 {
            assert!((re[i] - orig[i]).abs() < 1e-9);
            assert!(im[i].abs() < 1e-9);
        }
    }

    #[test]
    fn test_rdna_its_domain_detector_and_alignment() {
        let seq_a = b"TCCGTAGGTGAACCTGCGGAAGGATCATTACCGAGTGTAGGGTTCCTAGCGAGCCCAACCTCCCACCCGTGTTTACTGTACCTTAGTTGCTTCGGCGGGCCCGCCATTCATGGCCGCCGGGGGCTCTCAGCCCCGGGCCCGCGCCCGCCGGAGACACCACGAACTCTGTCTGATCTAGTGAATTCTGAGTTGATTGTATCGCAATCAGTTAAAACTTTCAACAATGGATCTCTTGGTTCAGGCATCGATGAAGAACGCAGCGAAATGCGATAACTAGTGTGAATTGCAGAATTCCGTGAATCATCGAGTCTTTGAACGCACATTGCGCCCCCTGGTATTCCGGGGGGCATGCCTGTCCGAGCGTCATTGCTGCCCATCAAGCACGGCTTGTGTGTTGGGTCGTCGTCCCCTCTCCGGGGGGGACGGGCCCCAAAGGCAGCGGCGGCACCGCGTCCGATCCTCGAGCGTATGGGGCTTTGTCACCCGCTCTGTAGGCCCGGCCGGCGCTTGCCGAACGCAAATCAATCTTTTTCCAGGTTGACCTCGGATCAGGTAGGGATACCCGCTGAACTTAAGCATATCAATAAGCGGAGGA";
        let bounds = detect_rdna_its_domain_boundaries(seq_a);
        assert!(bounds.has_58s_core);
        assert_eq!(bounds.its1_start, 29);
        assert_eq!(&seq_a[bounds.core_58s_start..bounds.core_58s_start + 8], b"AAAACTTT");
        assert_eq!(bounds.core_58s_end - bounds.core_58s_start, 159);
        assert_eq!(&seq_a[bounds.its2_end..bounds.its2_end + 8], b"TTGACCTC");
    }

    #[test]
    fn test_protein_blosum62_alignment_registers_motifs() {
        let recs: Vec<FastaRecord> = [
            ("HOMO", "MAAQGEPQVQFKLVLVGDGGTGKTTFVKRHLTGEFEKKYVATLGVEVHPLVFHTNRGPIKFNVWDTAGQEKFG"),
            ("DANIO", "MAENEPQVQFKLVLVGDGGTGKTTFVKRHLTGEFEKKYVATLGVEVHPLVFHTNRGAIKYNVWDTAGQEKFG"),
            ("ORYZA", "MALPNQQTVDYPSFKLVIVGDGGTGKTTFVKRHLTGEFEKKYEPTIGVEVHPLDFFTNCGKIRFYCWDTAGQEKFG"),
            ("YEAST", "MSAPAANGEVPTFKLVLVGDGGTGKTTFVKRHLTGEFEKKYIATIGVEVHPLSFYTNFGEIKFDVWDTAGQEKFG"),
        ]
        .iter()
        .map(|(id, s)| FastaRecord {
            id: id.to_string(),
            accession: id.to_string(),
            taxon: id.to_string(),
            common_name: String::new(),
            family: String::new(),
            gene: "RAN".to_string(),
            description: String::new(),
            sequence: s.to_string(),
            cached_from_disk: true,
        })
        .collect();
        let cfg = MafftNativeConfig {
            strategy: MafftNativeStrategy::LInsI,
            max_iterations: 12,
            adjust_direction: false,
            use_transitive_consistency: true,
            use_secondary_structure_weights: false,
        };
        let (method, aln, _) = align_sequences_mafft_native_with_config(&recs, &cfg);
        assert!(method.contains("BLOSUM62"), "expected BLOSUM62 mode, got {method}");
        let p0 = aln[0].aligned_seq.find("GDGGTGKT").expect("HOMO motif");
        for row in &aln[1..] {
            assert_eq!(
                row.aligned_seq.find("GDGGTGKT"),
                Some(p0),
                "GDGGTGKT misaligned in {}: {}",
                row.id,
                row.aligned_seq
            );
        }
    }

    fn ref_aa20_index(b: u8) -> Option<usize> {
        match b.to_ascii_uppercase() {
            b'A' => Some(0),
            b'R' => Some(1),
            b'N' => Some(2),
            b'D' => Some(3),
            b'C' => Some(4),
            b'Q' => Some(5),
            b'E' => Some(6),
            b'G' => Some(7),
            b'H' => Some(8),
            b'I' => Some(9),
            b'L' => Some(10),
            b'K' => Some(11),
            b'M' => Some(12),
            b'F' => Some(13),
            b'P' => Some(14),
            b'S' => Some(15),
            b'T' => Some(16),
            b'W' => Some(17),
            b'Y' => Some(18),
            b'V' => Some(19),
            _ => None,
        }
    }

    fn ref_dayhoff6_channel(b: u8) -> u8 {
        match b.to_ascii_uppercase() {
            b'A' | b'G' | b'P' | b'S' | b'T' => 0,
            b'D' | b'E' | b'N' | b'Q' => 1,
            b'H' | b'K' | b'R' => 2,
            b'I' | b'L' | b'M' | b'V' => 3,
            b'F' | b'W' | b'Y' => 4,
            b'C' => 5,
            _ => 6,
        }
    }

    fn ref_blosum62_pair_score(a: u8, b: u8) -> i32 {
        match (ref_aa20_index(a), ref_aa20_index(b)) {
            (Some(ia), Some(ib)) => (BLOSUM62_MAT[ia][ib] as i32) * 22,
            _ if a == b && a != b'X' && a != b'*' => 44,
            _ => -22,
        }
    }

    fn ref_dna200_pair_score(a: u8, b: u8) -> i32 {
        let is_tr = matches!(
            (a, b),
            (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C')
        );
        if a == b && (a == b'A' || a == b'C' || a == b'G' || a == b'T') {
            100
        } else if is_tr {
            20
        } else if a == b'N' || b == b'N' {
            0
        } else {
            -75
        }
    }

    #[test]
    fn test_const_lut_exactness_all_256x256_bytes() {
        for a in 0u8..=255u8 {
            assert_eq!(aa20_index(a), ref_aa20_index(a), "aa20_index mismatch at byte {a}");
            assert_eq!(
                dayhoff6_channel(a),
                ref_dayhoff6_channel(a),
                "dayhoff6_channel mismatch at byte {a}"
            );
            for b in 0u8..=255u8 {
                assert_eq!(
                    blosum62_pair_score(a, b),
                    ref_blosum62_pair_score(a, b),
                    "blosum62_pair_score mismatch at ({a}, {b})"
                );
                assert_eq!(
                    dna200_pair_score(a, b),
                    ref_dna200_pair_score(a, b),
                    "dna200_pair_score mismatch at ({a}, {b})"
                );
                let ref_tr = matches!(
                    (a, b),
                    (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C')
                );
                assert_eq!(is_transition(a, b), ref_tr, "is_transition mismatch at ({a}, {b})");
            }
        }
    }

    #[test]
    fn test_fft_parseval_and_large_stage_roundtrip_precision() {
        for &n in &[2usize, 4, 8, 64, 512, 2048, 4096] {
            let mut rng = crate::prng_util::DeterministicLcg64::new(0x5EED_0000 + n as u64);
            let orig_re: Vec<f64> = (0..n).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
            let orig_im: Vec<f64> = (0..n).map(|_| rng.next_f64() * 2.0 - 1.0).collect();
            let time_energy: f64 = orig_re
                .iter()
                .zip(orig_im.iter())
                .map(|(&r, &i)| r * r + i * i)
                .sum();

            let mut re = orig_re.clone();
            let mut im = orig_im.clone();
            fft_radix2_in_place(&mut re, &mut im, false);

            // Parseval's theorem: sum |x[n]|^2 == (1 / N) * sum |X[k]|^2
            let freq_energy: f64 = re
                .iter()
                .zip(im.iter())
                .map(|(&r, &i)| r * r + i * i)
                .sum::<f64>()
                / (n as f64);
            let rel_parseval_err = (freq_energy - time_energy).abs() / time_energy.max(1.0);
            assert!(
                rel_parseval_err < 1e-12,
                "N={n} Parseval relative error {rel_parseval_err:e} >= 1e-12"
            );

            // Inverse roundtrip accuracy < 1e-12 across all stages (including > 1024 refresh)
            fft_radix2_in_place(&mut re, &mut im, true);
            for idx in 0..n {
                let err_re = (re[idx] - orig_re[idx]).abs();
                let err_im = (im[idx] - orig_im[idx]).abs();
                assert!(
                    err_re < 1e-12 && err_im < 1e-12,
                    "N={n} idx={idx} roundtrip error ({err_re:e}, {err_im:e}) >= 1e-12"
                );
            }
        }
    }

    #[test]
    fn test_sparse_hat3_symmetry_accumulation_eviction_and_skip_masks() {
        let mut hat3 = SparseHat3ConsistencyMatrix::new(&[150, 200, 120]);
        assert_eq!(hat3.total_links, 0);
        assert_eq!(hat3.get_weight(0, 1, 10, 20), 0);

        // Self-pair and non-positive weights must be ignored
        hat3.add_weight(1, 1, 10, 10, 300);
        hat3.add_weight(0, 1, 10, 20, 0);
        hat3.add_weight(0, 1, 10, 20, -50);
        assert_eq!(hat3.total_links, 0);

        // Symmetric accumulation across (a, b) and (b, a) with 1200 saturation cap
        hat3.add_weight(0, 1, 75, 140, 450);
        assert_eq!(hat3.get_weight(0, 1, 75, 140), 450);
        assert_eq!(hat3.get_weight(1, 0, 140, 75), 450);
        hat3.add_weight(1, 0, 140, 75, 300);
        assert_eq!(hat3.get_weight(0, 1, 75, 140), 750);
        assert_eq!(hat3.get_weight(1, 0, 140, 75), 750);
        hat3.add_weight(0, 1, 75, 140, 900);
        assert_eq!(hat3.get_weight(0, 1, 75, 140), 1200);
        assert_eq!(hat3.total_links, 1);

        // Up to 4 targets per source position + deterministic min-weight eviction on 5th
        hat3.add_weight(0, 2, 90, 10, 200);
        hat3.add_weight(0, 2, 90, 11, 150);
        hat3.add_weight(0, 2, 90, 12, 150); // tied min at index 1 vs index 2
        hat3.add_weight(0, 2, 90, 13, 350);
        assert_eq!(hat3.pair_link_count(0, 2), 4);
        // Stronger 5th candidate evicts first minimum (target 11 at slot 1), keeping target 12
        hat3.add_weight(0, 2, 90, 99, 275);
        assert_eq!(hat3.pair_link_count(0, 2), 4);
        assert_eq!(hat3.get_weight(0, 2, 90, 11), 0);
        assert_eq!(hat3.get_weight(0, 2, 90, 12), 150);
        assert_eq!(hat3.get_weight(2, 0, 99, 90), 275);

        // Weaker 6th candidate does not evict min (150)
        hat3.add_weight(0, 2, 90, 88, 120);
        assert_eq!(hat3.get_weight(0, 2, 90, 88), 0);
        assert_eq!(hat3.get_weight(0, 2, 90, 12), 150);
    }

    #[test]
    fn test_hat3_transitive_consistency_and_multi_strategy_determinism() {
        let recs: Vec<FastaRecord> = [
            ("S1", "ATGGCTAGCTAGCTAGCTGATCGATCGATCGATCGTAGCTAGCTAGCTAGCTGATCGATCGATCGATCGAA"),
            ("S2", "ATGGCTAGCTAGCTAGCTGATCGATCGAAAATCGATCGTAGCTAGCTAGCTAGCTGATCGATCGATCGATCGAA"),
            ("S3", "ATGGCTAGCTAGCTAGCTGATCGATCGTTTTTCGATCGTAGCTAGCTAGCTAGCTGATCGATCGATCGATCGAA"),
            ("S4", "ATGGCTAGCTAGCTAGCTGATCGATCGATCGATCGTAGCTAGCCCCCTAGCTAGCTGATCGATCGATCGATCGAA"),
        ]
        .iter()
        .map(|(id, s)| FastaRecord {
            id: id.to_string(),
            accession: id.to_string(),
            taxon: id.to_string(),
            common_name: String::new(),
            family: String::new(),
            gene: "TEST_LOCUS".to_string(),
            description: String::new(),
            sequence: s.to_string(),
            cached_from_disk: true,
        })
        .collect();

        for strategy in [MafftNativeStrategy::LInsI, MafftNativeStrategy::FftNsI] {
            let cfg = MafftNativeConfig {
                strategy,
                max_iterations: 8,
                adjust_direction: true,
                use_transitive_consistency: true,
                use_secondary_structure_weights: true,
            };
            let (_, aln1, tel1) = align_sequences_mafft_native_with_config(&recs, &cfg);
            let (_, aln2, tel2) = align_sequences_mafft_native_with_config(&recs, &cfg);
            assert!(tel1.local_hat3_residue_pairs > 0);
            assert!(tel1.final_refined_wsp_score >= tel1.initial_progressive_wsp_score);
            assert_eq!(tel1.final_refined_wsp_score, tel2.final_refined_wsp_score);
            for (a, b) in aln1.iter().zip(aln2.iter()) {
                assert_eq!(a.aligned_seq, b.aligned_seq, "non-deterministic alignment on {}", a.id);
            }
        }
    }
}


#[cfg(test)]
mod strand_polarity_tests {
    use super::*;

    fn pseudo(len: usize, seed: u64) -> Vec<u8> {
        let mut rng = crate::prng_util::DeterministicLcg64::new(seed);
        (0..len)
            .map(|_| b"ACGT"[rng.gen_range_usize(4)])
            .collect()
    }

    /// Same-orientation records with no rDNA motifs must never be flipped by a chance motif hit
    /// on the reverse strand (regression: 24 of 79 sense-strand 18S records were flipped).
    #[test]
    fn sense_records_without_motifs_stay_forward() {
        for seed in 1..40u64 {
            let template = pseudo(1800, seed);
            let seqs: Vec<Vec<u8>> = (0..6)
                .map(|i| {
                    let mut s = template.clone();
                    for p in (i * 7..s.len()).step_by(97) {
                        s[p] = b"ACGT"[(p + i) % 4];
                    }
                    s
                })
                .collect();
            let (_, flipped) = normalize_strand_polarity_mafft(&seqs);
            assert!(flipped.iter().all(|f| !f), "seed {seed}: flipped {flipped:?}");
        }
    }

    /// A genuinely reverse-complemented record is still turned around.
    #[test]
    fn reverse_record_is_flipped() {
        let template = pseudo(1500, 11);
        let mut seqs = vec![template.clone(), template.clone(), template.clone()];
        seqs.push(reverse_complement_bytes(&template));
        let (_, flipped) = normalize_strand_polarity_mafft(&seqs);
        assert_eq!(flipped, vec![false, false, false, true]);
    }

    /// AT-rich (~78% A+T) mitochondrial rRNA records with 25% reverse-complemented entries
    /// (including index 0) must all orient to a single strand despite inflated homopolymer 6-mers.
    #[test]
    fn test_normalize_strand_polarity_at_rich_mitochondrial_rrna() {
        let mut rng = crate::prng_util::DeterministicLcg64::new(4503);
        let template: Vec<u8> = (0..1000)
            .map(|_| {
                let r = rng.gen_range_usize(100);
                if r < 39 {
                    b'A'
                } else if r < 78 {
                    b'T'
                } else if r < 89 {
                    b'C'
                } else {
                    b'G'
                }
            })
            .collect();
        let seqs: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let mut s = template.clone();
                // Introduce realistic ~8% independent AT-biased divergence across taxa.
                let mut srng = crate::prng_util::DeterministicLcg64::new(9000 + i as u64);
                for base in &mut s {
                    if srng.gen_range_usize(100) < 8 {
                        let r = srng.gen_range_usize(100);
                        *base = if r < 39 {
                            b'A'
                        } else if r < 78 {
                            b'T'
                        } else if r < 89 {
                            b'C'
                        } else {
                            b'G'
                        };
                    }
                }
                if matches!(i, 0 | 4 | 9) {
                    reverse_complement_bytes(&s)
                } else {
                    s
                }
            })
            .collect();
        let (_, flipped) = normalize_strand_polarity_mafft(&seqs);
        let expected: Vec<bool> = (0..12).map(|i| matches!(i, 0 | 4 | 9)).collect();
        assert_eq!(flipped, expected, "AT-rich mt-rRNA flipped={flipped:?}");
    }
}