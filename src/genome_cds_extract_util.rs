//! Genome-scale & amplicon CDS/exon extraction engine (`bio_suite::genome_cds_extract_util`).
//!
//! Unlocks unannotated GenBank `GCA_*` genome assemblies, RefSeq `_cds_from_genomic.fna.gz`
//! fast-paths, intron-bearing Sanger amplicons, and WGS mitogenome contigs using compiled Rust +
//! bundled `DIAMOND v2.2.8` (`tools/diamond/diamond.exe`) with canonical splice-site refinement.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use bio_suite_seqnet::coding_ortholog::{
    extract_best_sense_orf_with_table, translate_cds_with_table,
};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::nuclear_panel_util::is_non_canonical_splice_isoform;
use crate::privacy::abbreviate_binomial_for_cli_log;
use crate::supermatrix_audit_util::{
    clean_acgt_only, norm_species_key, supermatrix_entrez_get_retry, url_encode_sm,
    DeclarativeLocusDef, StudySlotSpec,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefProteinEntry {
    pub locus: String,
    pub accession: String,
    pub species: String,
    pub aa_seq: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CdsExtractionConfig {
    pub genetic_code: u8,
    pub max_intron_bp: usize,
    pub min_aa_identity: f64,
    pub min_ref_coverage: f64,
    pub min_cds_bp: usize,
    pub keep_raw_genomes: bool,
    pub threads: usize,
    #[serde(default)]
    pub seeder_mode: crate::runie_blastx::CdsSeederMode,
}

impl Default for CdsExtractionConfig {
    fn default() -> Self {
        Self {
            genetic_code: 1,
            max_intron_bp: 60_000,
            min_aa_identity: 0.42,
            min_ref_coverage: 0.45,
            min_cds_bp: 240,
            keep_raw_genomes: false,
            threads: 4,
            seeder_mode: crate::runie_blastx::CdsSeederMode::Native,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiamondHsp {
    pub chunk_id: String,
    pub contig_idx: usize,
    pub contig_name: String,
    pub chunk_offset: usize,
    pub locus: String,
    pub ref_id: String,
    pub pident: f64,
    pub align_len: usize,
    pub g_start: usize,
    pub g_end: usize,
    pub strand_plus: bool,
    pub p_start: usize,
    pub p_end: usize,
    pub evalue: f64,
    pub bitscore: f64,
    pub ref_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedCdsHit {
    pub locus: String,
    pub assembly_accession: String,
    pub contig_id: String,
    pub strand: String,
    pub exon_count: usize,
    pub exon_coords: Vec<(usize, usize)>,
    pub splice_motifs: Vec<String>,
    pub aa_identity: f64,
    pub ref_coverage: f64,
    pub cds_bp: usize,
    pub cds_sha256: String,
    pub cds_seq: String,
    pub source_mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenomeExtractionReport {
    pub assembly_accession: String,
    pub species: String,
    pub total_loci_requested: usize,
    pub extracted_loci: usize,
    pub elapsed_ms: u128,
    pub hits: Vec<ExtractedCdsHit>,
    pub rescued_mitogenome: Option<(String, usize, String)>,
}

pub(crate) struct TempCleanupGuard {
    paths: Vec<PathBuf>,
    enabled: bool,
}

impl TempCleanupGuard {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            paths: Vec::new(),
            enabled,
        }
    }
    pub(crate) fn track(&mut self, p: PathBuf) {
        self.paths.push(p);
    }
}

impl Drop for TempCleanupGuard {
    fn drop(&mut self) {
        if self.enabled {
            for p in &self.paths {
                let _ = fs::remove_file(p);
            }
        }
    }
}

fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    let out = h.finalize();
    out.iter().map(|b| format!("{:02x}", b)).collect()
}

pub fn reverse_complement(dna: &str) -> String {
    let mut out = String::with_capacity(dna.len());
    for b in dna.bytes().rev() {
        out.push(match b.to_ascii_uppercase() {
            b'A' => 'T',
            b'T' | b'U' => 'A',
            b'C' => 'G',
            b'G' => 'C',
            b'R' => 'Y',
            b'Y' => 'R',
            b'M' => 'K',
            b'K' => 'M',
            b'S' => 'S',
            b'W' => 'W',
            b'B' => 'V',
            b'V' => 'B',
            b'D' => 'H',
            b'H' => 'D',
            _ => 'N',
        });
    }
    out
}

pub fn translate_dna(dna: &str, genetic_code: u8) -> String {
    let codons = dna.len() / 3;
    if codons == 0 {
        return String::new();
    }
    translate_cds_with_table(dna, genetic_code, codons)
}

#[rustfmt::skip]
const BLOSUM62_ALPHABET: [u8; 21] = *b"ARNDCQEGHILKMFPSTWYV*";

#[rustfmt::skip]
const BLOSUM62_MAT: [[i32; 21]; 21] = [
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-4], // A
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-4], // R
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3,-4], // N
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3,-4], // D
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-4], // C
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2,-4], // Q
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2,-4], // E
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-4], // G
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3,-4], // H
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-4], // I
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-4], // L
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2,-4], // K
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-4], // M
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-4], // F
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-4], // P
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2,-4], // S
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-4], // T
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-4], // W
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-4], // Y
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-4], // V
    [-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1], // *
];

const AA_IDX_LUT: [u8; 256] = {
    let mut lut = [255u8; 256];
    let mut i = 0usize;
    while i < BLOSUM62_ALPHABET.len() {
        let ch = BLOSUM62_ALPHABET[i];
        lut[ch as usize] = i as u8;
        if ch >= b'A' && ch <= b'Z' {
            lut[(ch + 32) as usize] = i as u8;
        }
        i += 1;
    }
    lut
};

const DNA_BASE_LUT: [u8; 256] = {
    let mut lut = [255u8; 256];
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

#[inline]
pub fn blosum62(a: u8, b: u8) -> i32 {
    let i = AA_IDX_LUT[a as usize];
    let j = AA_IDX_LUT[b as usize];
    if i < 21 && j < 21 {
        BLOSUM62_MAT[i as usize][j as usize]
    } else {
        -1
    }
}

/// Pairwise affine-gap global protein alignment (Gotoh DP with rolling rows for proteins up to
/// `m * n <= 6,500,000`, covering large multi-exon loci such as RPB1; k-mer banded projection
/// above that). Returns `(aa_identity, ref_coverage)`.
pub fn compute_aa_identity_and_coverage(query_aa: &str, ref_aa: &str) -> (f64, f64) {
    let q: Vec<u8> = query_aa
        .bytes()
        .filter(|b| b.is_ascii_alphabetic() || *b == b'*')
        .map(|b| b.to_ascii_uppercase())
        .collect();
    let r: Vec<u8> = ref_aa
        .bytes()
        .filter(|b| b.is_ascii_alphabetic() || *b == b'*')
        .map(|b| b.to_ascii_uppercase())
        .collect();
    compute_aa_identity_and_coverage_bytes(&q, &r)
}

fn compute_aa_identity_and_coverage_bytes(q_raw: &[u8], r_raw: &[u8]) -> (f64, f64) {
    let m = q_raw.len();
    let n = r_raw.len();
    if m == 0 || n == 0 {
        return (0.0, 0.0);
    }
    // Trim terminal stop if present on either side for fair comparison
    let m_eff = if q_raw.last() == Some(&b'*') { m - 1 } else { m };
    let n_eff = if r_raw.last() == Some(&b'*') { n - 1 } else { n };
    if m_eff == 0 || n_eff == 0 {
        return (0.0, 0.0);
    }
    let q = &q_raw[..m_eff];
    let r = &r_raw[..n_eff];

    if m_eff.saturating_mul(n_eff) > 6_500_000 {
        // K-mer anchored fast coverage & identity estimate for very giant proteins (>2,550 aa)
        let k = 5usize;
        if m_eff < k || n_eff < k {
            let eq = q.iter().zip(r.iter()).filter(|(a, b)| a == b).count();
            return (eq as f64 / m_eff.max(n_eff) as f64, eq as f64 / n_eff as f64);
        }
        let mut r_idx: HashMap<&[u8], Vec<usize>> = HashMap::new();
        for j in 0..=(n_eff - k) {
            r_idx.entry(&r[j..j + k]).or_default().push(j);
        }
        let mut matched_q = vec![false; m_eff];
        let mut matched_r = vec![false; n_eff];
        let mut aligned_r = vec![false; n_eff];
        let mut diag_counts: HashMap<isize, usize> = HashMap::new();
        for i in 0..=(m_eff - k) {
            if let Some(js) = r_idx.get(&q[i..i + k]) {
                for &j in js {
                    *diag_counts.entry(j as isize - i as isize).or_insert(0) += 1;
                }
            }
        }
        let mut best_diags: Vec<(isize, usize)> = diag_counts.into_iter().collect();
        best_diags.sort_by(|a, b| b.1.cmp(&a.1));
        for &(d, cnt) in best_diags.iter().take(16) {
            if cnt < 2 && matched_r.iter().any(|&v| v) {
                break;
            }
            for i in 0..m_eff {
                let j = i as isize + d;
                if j >= 0 && (j as usize) < n_eff {
                    let ju = j as usize;
                    if q[i] == r[ju] {
                        matched_q[i] = true;
                        matched_r[ju] = true;
                        aligned_r[ju] = true;
                        // Count conservative flanking matches around exact anchor residues
                        for off in -3isize..=3 {
                            let ni = i as isize + off;
                            let nj = ju as isize + off;
                            if ni >= 0
                                && (ni as usize) < m_eff
                                && nj >= 0
                                && (nj as usize) < n_eff
                                && blosum62(q[ni as usize], r[nj as usize]) > 0
                            {
                                aligned_r[nj as usize] = true;
                            }
                        }
                    }
                }
            }
        }
        let cov = aligned_r.iter().filter(|&&v| v).count() as f64 / n_eff as f64;
        let id = matched_q.iter().filter(|&&v| v).count() as f64 / m_eff.max(1) as f64;
        return (id.min(1.0), cov.min(1.0));
    }

    // Standard Needleman-Wunsch with Gotoh affine gaps using rolling score rows
    // (~10x lower peak RAM and tighter L1/L2 cache locality on giant loci like RPB1).
    let gap_open = -11i32;
    let gap_ext = -1i32;
    let neg_inf = -1_000_000_000i32;
    let w = n_eff + 1;
    let mut prev_m = vec![neg_inf; w];
    let mut prev_x = vec![neg_inf; w];
    let mut prev_y = vec![neg_inf; w];
    let mut cur_m = vec![neg_inf; w];
    let mut cur_x = vec![neg_inf; w];
    let mut cur_y = vec![neg_inf; w];
    let mut trace = vec![0u8; (m_eff + 1) * w];
    let r_lut: Vec<u8> = r.iter().map(|&b| AA_IDX_LUT[b as usize]).collect();

    prev_m[0] = 0;
    for j in 1..=n_eff {
        prev_y[j] = gap_open + (j as i32 - 1) * gap_ext;
        prev_m[j] = prev_y[j];
        trace[j] = 2;
    }

    for i in 1..=m_eff {
        let row = i * w;
        let qi = AA_IDX_LUT[q[i - 1] as usize];
        let q_row = if qi < 21 {
            Some(&BLOSUM62_MAT[qi as usize])
        } else {
            None
        };
        cur_m[0] = gap_open + (i as i32 - 1) * gap_ext;
        cur_x[0] = cur_m[0];
        cur_y[0] = neg_inf;
        trace[row] = 1;

        for j in 1..=n_eff {
            let rj = r_lut[j - 1];
            let sub = match q_row {
                Some(qr) if rj < 21 => qr[rj as usize],
                _ => -1,
            };
            let best_m_prev = prev_m[j - 1].max(prev_x[j - 1]).max(prev_y[j - 1]);
            let m_val = best_m_prev + sub;
            let x_val = (prev_m[j] + gap_open).max(prev_x[j] + gap_ext);
            let y_val = (cur_m[j - 1] + gap_open).max(cur_y[j - 1] + gap_ext);
            cur_x[j] = x_val;
            cur_y[j] = y_val;
            if m_val >= x_val && m_val >= y_val {
                cur_m[j] = m_val;
                trace[row + j] = 0;
            } else if x_val >= y_val {
                cur_m[j] = x_val;
                trace[row + j] = 1;
            } else {
                cur_m[j] = y_val;
                trace[row + j] = 2;
            }
        }
        std::mem::swap(&mut prev_m, &mut cur_m);
        std::mem::swap(&mut prev_x, &mut cur_x);
        std::mem::swap(&mut prev_y, &mut cur_y);
    }

    let mut i = m_eff;
    let mut j = n_eff;
    let mut matches = 0usize;
    let mut aligned_cols = 0usize;
    let mut covered_ref = 0usize;
    while i > 0 || j > 0 {
        let code = if i == 0 {
            2
        } else if j == 0 {
            1
        } else {
            trace[i * w + j]
        };
        match code {
            0 => {
                aligned_cols += 1;
                covered_ref += 1;
                if q[i - 1] == r[j - 1] {
                    matches += 1;
                }
                i -= 1;
                j -= 1;
            }
            1 => {
                aligned_cols += 1;
                i -= 1;
            }
            _ => {
                aligned_cols += 1;
                j -= 1;
            }
        }
    }
    let aa_id = if aligned_cols > 0 {
        matches as f64 / aligned_cols as f64
    } else {
        0.0
    };
    let ref_cov = (covered_ref as f64) / (n_eff as f64);
    (aa_id, ref_cov.min(1.0))
}

#[derive(Debug, Clone, Copy)]
struct LocalHsp {
    l_start: usize,
    l_end: usize,
    p_start: usize,
    p_end: usize,
    bitscore: f64,
}

#[inline]
fn translate_codon_lut(c0: u8, c1: u8, c2: u8, codon_lut: &[u8; 64]) -> u8 {
    let b0 = DNA_BASE_LUT[c0 as usize];
    let b1 = DNA_BASE_LUT[c1 as usize];
    let b2 = DNA_BASE_LUT[c2 as usize];
    if b0 < 4 && b1 < 4 && b2 < 4 {
        codon_lut[((b0 as usize) << 4) | ((b1 as usize) << 2) | (b2 as usize)]
    } else {
        b'X'
    }
}

#[inline]
fn is_stop_codon_lut(cod: &[u8], codon_lut: &[u8; 64]) -> bool {
    cod.len() >= 3 && translate_codon_lut(cod[0], cod[1], cod[2], codon_lut) == b'*'
}

fn splice_dinuc_bonus(donor: &[u8], acceptor: &[u8]) -> (f64, &'static str) {
    let d0 = donor.first().copied().unwrap_or(b'N').to_ascii_uppercase();
    let d1 = donor.get(1).copied().unwrap_or(b'N').to_ascii_uppercase();
    let a0 = acceptor.first().copied().unwrap_or(b'N').to_ascii_uppercase();
    let a1 = acceptor.get(1).copied().unwrap_or(b'N').to_ascii_uppercase();
    if d0 == b'G' && d1 == b'T' && a0 == b'A' && a1 == b'G' {
        (14.0, "GT..AG")
    } else if d0 == b'G' && d1 == b'C' && a0 == b'A' && a1 == b'G' {
        (9.5, "GC..AG")
    } else if d0 == b'A' && d1 == b'T' && a0 == b'A' && a1 == b'C' {
        (7.0, "AT..AC")
    } else {
        (-4.0, "NONCAN")
    }
}

fn refine_splice_junction(
    local_bytes: &[u8],
    prev: &LocalHsp,
    next: &LocalHsp,
    ref_bytes: &[u8],
    codon_lut: &[u8; 64],
) -> Option<(usize, usize, String)> {
    let w = local_bytes.len();
    if next.l_end <= prev.l_start + 30 {
        return None;
    }
    let f_prev = prev.l_start % 3;
    let f_next = next.l_start % 3;

    let expected_bridge_nt = (next.p_start as isize - 1 - prev.p_end as isize) * 3;
    // Adapt search window dynamically to unaligned protein gaps between divergent exon edges
    // (350-450 Ma orthologs) while keeping strict stop-free clamps below.
    let ext_margin = (expected_bridge_nt.max(0) as usize + 30).clamp(60, 180);

    let d_lo = prev.l_end.saturating_sub(60).max(prev.l_start + 9);
    let d_hi_raw = (prev.l_end + ext_margin)
        .min(w.saturating_sub(24))
        .min(next.l_end.saturating_sub(24));
    let a_lo_raw = next
        .l_start
        .saturating_sub(ext_margin)
        .max(24)
        .max(prev.l_start + 24);
    let a_hi = (next.l_start + 60).min(next.l_end.saturating_sub(9));
    if d_lo >= d_hi_raw || a_lo_raw >= a_hi {
        return None;
    }

    // Strict stop-free clamps prevent intronic read-through from injecting in-frame stop codons
    let mut d_hi = d_hi_raw;
    let mut p = prev.l_end + ((f_prev + 3 - (prev.l_end % 3)) % 3);
    while p + 3 <= d_hi_raw && p + 3 <= w {
        if is_stop_codon_lut(&local_bytes[p..p + 3], codon_lut) {
            d_hi = (p + 2).min(d_hi_raw);
            break;
        }
        p += 3;
    }

    let mut a_lo = a_lo_raw;
    let mut q = next.l_start;
    while q >= a_lo_raw + 3 {
        q -= 3;
        if q + 3 <= w && is_stop_codon_lut(&local_bytes[q..q + 3], codon_lut) {
            a_lo = (q + 1).max(a_lo_raw);
            break;
        }
    }
    if d_lo >= d_hi || a_lo >= a_hi {
        return None;
    }

    let mut best_score = f64::NEG_INFINITY;
    let mut best_pair: Option<(usize, usize, &'static str)> = None;
    let mut junc_nt = [0u8; 15];

    for d in d_lo..=d_hi {
        let prefix_phase = (d + 3 - f_prev) % 3;
        let suffix_need = (3 - prefix_phase) % 3;
        let d_codon_anchor = d - prefix_phase;
        if d_codon_anchor < 6 {
            continue;
        }
        let c_start = d_codon_anchor - 6;
        let ref_idx_0 = (prev.p_end as isize) + (c_start as isize - prev.l_end as isize) / 3;
        let donor_slice = &local_bytes[d..d + 2];
        let d_canon = matches!(
            (
                donor_slice[0].to_ascii_uppercase(),
                donor_slice[1].to_ascii_uppercase(),
            ),
            (b'G', b'T') | (b'G', b'C') | (b'A', b'T')
        );
        if !d_canon && best_pair.is_some() && best_score > 0.0 {
            continue;
        }

        // Start at the first acceptor index >= max(a_lo, d + 20) satisfying frame phase, then step by 3
        let a_min = a_lo.max(d + 20);
        if a_min > a_hi {
            continue;
        }
        let a_adj = (f_next + 3 - ((a_min + suffix_need) % 3)) % 3;
        let mut a = a_min + a_adj;
        while a <= a_hi {
            let a_codon_end = a + suffix_need + 6;
            if a_codon_end > w {
                break;
            }
            if a < 2 {
                a += 3;
                continue;
            }

            let (motif_score, motif_name) = splice_dinuc_bonus(donor_slice, &local_bytes[a - 2..a]);
            if motif_score < 0.0 && best_pair.is_some() && best_score > 0.0 {
                a += 3;
                continue;
            }

            // Stack-allocated 4-codon (phase-0, 12 bp) or 5-codon (phase-1/2, 15 bp) straddling junction window
            let p_len = d - c_start;
            let s_len = a_codon_end - a;
            let total_len = p_len + s_len;
            if (total_len != 12 && total_len != 15) || total_len > junc_nt.len() {
                a += 3;
                continue;
            }
            junc_nt[..p_len].copy_from_slice(&local_bytes[c_start..d]);
            junc_nt[p_len..total_len].copy_from_slice(&local_bytes[a..a_codon_end]);

            let n_codons = total_len / 3;
            let mut blos_sum = 0i32;
            let mut has_stop = false;
            for k in 0..n_codons {
                let aa = translate_codon_lut(
                    junc_nt[k * 3],
                    junc_nt[k * 3 + 1],
                    junc_nt[k * 3 + 2],
                    codon_lut,
                );
                if aa == b'*' {
                    has_stop = true;
                    break;
                }
                let rpos = ref_idx_0 + k as isize;
                if rpos >= 0 && (rpos as usize) < ref_bytes.len() {
                    blos_sum += blosum62(aa, ref_bytes[rpos as usize]);
                }
            }
            if has_stop {
                a += 3;
                continue;
            }

            let actual_bridge_nt =
                (d as isize - prev.l_end as isize) + (next.l_start as isize - a as isize);
            let bridge_dev = (actual_bridge_nt - expected_bridge_nt).abs() as f64;
            let dist_bias =
                ((d as isize - prev.l_end as isize).abs() + (a as isize - next.l_start as isize).abs())
                    as f64
                    * 0.02;

            // Concave indel penalty preserves canonical GT..AG across multi-aa exon-boundary indels
            let bridge_pen = bridge_dev.min(18.0) * 0.35 + (bridge_dev - 18.0).max(0.0) * 0.08;
            let total_score = motif_score + (blos_sum as f64) * 0.45 - bridge_pen - dist_bias;
            if total_score > best_score {
                best_score = total_score;
                best_pair = Some((d, a, motif_name));
            }
            a += 3;
        }
    }

    best_pair.map(|(d, a, m)| (d, a, m.to_string()))
}

fn is_start_codon(cod: &[u8]) -> bool {
    cod.eq_ignore_ascii_case(b"ATG")
}

/// Clusters, DP-chains, refines splice junctions, trims/extends terminals, and validates an
/// intact coding sequence from DIAMOND HSPs on a single contig.
pub fn chain_exons_and_extract_cds(
    contig_seq: &str,
    hsps: &[DiamondHsp],
    ref_aa: &str,
    cfg: &CdsExtractionConfig,
) -> Option<ExtractedCdsHit> {
    if contig_seq.len() < 120 || hsps.is_empty() || ref_aa.is_empty() {
        return None;
    }

    // Deduplicate identical/subsumed chunk-overlap HSPs keeping highest bitscore (O(H), zero HSP clones)
    let mut dedup: Vec<&DiamondHsp> = Vec::with_capacity(hsps.len());
    let mut dedup_idx: HashMap<(bool, usize, usize, usize, usize), usize> =
        HashMap::with_capacity(hsps.len());
    for h in hsps {
        if h.g_end <= h.g_start || h.p_end < h.p_start || h.g_end > contig_seq.len() {
            continue;
        }
        let key = (h.strand_plus, h.g_start, h.g_end, h.p_start, h.p_end);
        if let Some(&idx) = dedup_idx.get(&key) {
            if h.bitscore > dedup[idx].bitscore {
                dedup[idx] = h;
            }
        } else {
            let idx = dedup.len();
            dedup.push(h);
            dedup_idx.insert(key, idx);
        }
    }
    if dedup.is_empty() {
        return None;
    }

    let codon_lut = crate::runie_blastx::build_codon_table(cfg.genetic_code);
    let ref_bytes: Vec<u8> = ref_aa
        .bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .map(|b| b.to_ascii_uppercase())
        .collect();
    let locus_name = dedup[0].locus.as_str();
    let contig_name = dedup[0].contig_name.as_str();

    let mut best_overall: Option<(f64, ExtractedCdsHit)> = None;
    let mut s_hsps: Vec<&DiamondHsp> = Vec::with_capacity(dedup.len());
    let mut alive: Vec<bool> = Vec::new();
    let mut active_indices: Vec<usize> = Vec::new();
    let mut dp: Vec<f64> = Vec::new();
    let mut prev_idx: Vec<Option<usize>> = Vec::new();
    let mut chain: Vec<LocalHsp> = Vec::new();
    let mut chain_orig_indices: Vec<usize> = Vec::new();

    for strand_plus in [true, false] {
        s_hsps.clear();
        s_hsps.extend(dedup.iter().copied().filter(|h| h.strand_plus == strand_plus));
        if s_hsps.is_empty() {
            continue;
        }

        // Order in 5'->3' coding direction
        if strand_plus {
            s_hsps.sort_by_key(|h| (h.g_start, h.p_start));
        } else {
            s_hsps.sort_by(|a, b| b.g_end.cmp(&a.g_end).then_with(|| a.p_start.cmp(&b.p_start)));
        }

        // Partition into candidate genomic locus clusters within max_intron_bp.
        // For large vertebrate loci (e.g., RPB1, GPRC6A), allow spanning a skipped-exon gap
        // up to 2 * max_intron_bp only when a genuine multi-aa protein gap is present.
        let mut clusters: Vec<Vec<&DiamondHsp>> = Vec::new();
        for &h in &s_hsps {
            let mut placed = false;
            for cl in clusters.iter_mut().rev().take(4) {
                let Some(last) = cl.last() else {
                    continue;
                };
                let gen_gap = if strand_plus {
                    h.g_start.saturating_sub(last.g_end)
                } else {
                    last.g_start.saturating_sub(h.g_end)
                };
                let p_gap = h.p_start.saturating_sub(last.p_end);
                let eff_max_gap = if cfg.max_intron_bp >= 20_000 && p_gap > 15 && p_gap <= 350 {
                    cfg.max_intron_bp.saturating_mul(2)
                } else {
                    cfg.max_intron_bp
                };
                if gen_gap <= eff_max_gap {
                    cl.push(h);
                    placed = true;
                    break;
                }
            }
            if !placed {
                clusters.push(vec![h]);
            }
        }

        // Rank clusters by total raw bitscore
        clusters.sort_by(|a, b| {
            let sa: f64 = a.iter().map(|h| h.bitscore).sum();
            let sb: f64 = b.iter().map(|h| h.bitscore).sum();
            crate::prng_util::cmp_f64_desc_nan_last(sa, sb)
        });

        for cl in clusters.into_iter().take(10) {
            let min_g = cl.iter().map(|h| h.g_start).min().unwrap_or(0);
            let max_g = cl.iter().map(|h| h.g_end).max().unwrap_or(0);
            let win_lo = min_g.saturating_sub(1500);
            let win_hi = (max_g + 1500).min(contig_seq.len());
            if win_hi <= win_lo {
                continue;
            }
            let win_len = win_hi - win_lo;
            let raw_slice = &contig_seq[win_lo..win_hi];
            let local_seq = if strand_plus {
                raw_slice.to_ascii_uppercase()
            } else {
                reverse_complement(raw_slice)
            };
            let local_bytes = local_seq.as_bytes();

            // Convert HSPs to ascending 5'->3' local coordinates
            let mut local_hsps: Vec<LocalHsp> = cl
                .iter()
                .map(|h| {
                    let a = h.g_start - win_lo;
                    let b = h.g_end - win_lo;
                    let (ls, le) = if strand_plus {
                        (a, b)
                    } else {
                        (win_len - b, win_len - a)
                    };
                    LocalHsp {
                        l_start: ls,
                        l_end: le,
                        p_start: h.p_start,
                        p_end: h.p_end,
                        bitscore: h.bitscore,
                    }
                })
                .collect();
            local_hsps.sort_by(|a, b| {
                a.l_start
                    .cmp(&b.l_start)
                    .then_with(|| crate::prng_util::cmp_f64_desc_nan_last(a.bitscore, b.bitscore))
            });

            // Iterative DP peeling with surgical stop-exon peeling (in-place alive mask, zero clones):
            // when an internal stop '*' appears, peel only the offending HSP(s) in the stop-bearing
            // exon so intact flanking exons survive across large multi-exon loci (e.g., RPB1).
            alive.clear();
            alive.resize(local_hsps.len(), true);
            let mut cl_found_valid = false;
            let mut tried_hi_conf_fallback = false;
            let mut peels_done = 0usize;

            loop {
                active_indices.clear();
                for (idx, &is_on) in alive.iter().enumerate() {
                    if is_on {
                        active_indices.push(idx);
                    }
                }
                if active_indices.is_empty() || peels_done >= 12 {
                    if !cl_found_valid
                        && !tried_hi_conf_fallback
                        && local_hsps.iter().any(|h| h.bitscore < 42.0)
                    {
                        tried_hi_conf_fallback = true;
                        active_indices.clear();
                        for (idx, h) in local_hsps.iter().enumerate() {
                            let keep = h.bitscore >= 40.0;
                            alive[idx] = keep;
                            if keep {
                                active_indices.push(idx);
                            }
                        }
                        if active_indices.is_empty() {
                            break;
                        }
                        peels_done = 0;
                    } else {
                        break;
                    }
                }
                peels_done += 1;

                let m = active_indices.len();
                dp.clear();
                dp.resize(m, 0.0f64);
                prev_idx.clear();
                prev_idx.resize(m, None);
                for i in 0..m {
                    let bi = active_indices[i];
                    let b = &local_hsps[bi];
                    dp[i] = b.bitscore;
                    for j in 0..i {
                        let a = &local_hsps[active_indices[j]];
                        if b.bitscore < 35.0
                            && b.l_end.saturating_sub(b.l_start) < 45
                            && a.p_end > b.p_start + 6
                        {
                            continue;
                        }
                        if b.l_start + 30 >= a.l_end
                            && b.l_end > a.l_end
                            && b.p_start + 30 >= a.p_end
                            && b.p_end > a.p_end
                        {
                            let gen_gap = b.l_start.saturating_sub(a.l_end);
                            let p_gap = b.p_start.saturating_sub(a.p_end);
                            let eff_max_intron =
                                if cfg.max_intron_bp >= 20_000 && p_gap > 15 && p_gap <= 350 {
                                    cfg.max_intron_bp.saturating_mul(2)
                                } else {
                                    cfg.max_intron_bp
                                };
                            if gen_gap <= eff_max_intron {
                                let p_overlap = a.p_end.saturating_sub(b.p_start) as f64;
                                let span_pen = if gen_gap > cfg.max_intron_bp { 8.0 } else { 0.0 };
                                let score = dp[j] + b.bitscore - p_overlap * 2.0 - span_pen;
                                if score > dp[i] {
                                    dp[i] = score;
                                    prev_idx[i] = Some(j);
                                }
                            }
                        }
                    }
                }
                let best_end = (0..m)
                    .max_by(|&i, &j| crate::prng_util::cmp_f64_asc_nan_first(dp[i], dp[j]))
                    .unwrap_or(0);
                chain.clear();
                chain_orig_indices.clear();
                let mut cur = Some(best_end);
                while let Some(pos) = cur {
                    let orig_i = active_indices[pos];
                    chain_orig_indices.push(orig_i);
                    chain.push(local_hsps[orig_i]);
                    cur = prev_idx[pos];
                }
                chain.reverse();
                chain_orig_indices.reverse();
                if chain.is_empty() {
                    break;
                }

                // Refine splice junctions between consecutive chained HSPs
                let mut exon_bounds: Vec<(usize, usize)> = Vec::with_capacity(chain.len());
                let mut exon_chain_range: Vec<(usize, usize)> = Vec::with_capacity(chain.len());
                let mut motifs: Vec<String> = Vec::new();
                let mut cur_start = chain[0].l_start;
                let mut cur_chain_lo = 0usize;
                let first_p_start = chain[0].p_start;
                let last_p_end = chain.last().map(|h| h.p_end).unwrap_or(first_p_start);

                let mut cur_hsp = chain[0];
                for (ci_rel, &nxt) in chain.iter().enumerate().skip(1) {
                    let same_frame = ((nxt.l_start as isize - cur_hsp.l_start as isize).rem_euclid(3)) == 0;
                    let gen_gap_signed = nxt.l_start as isize - cur_hsp.l_end as isize;
                    let exp_prot_nt = (nxt.p_start as isize - cur_hsp.p_end as isize) * 3;
                    let same_exon_indel_bridge = same_frame
                        && gen_gap_signed >= -30
                        && ((gen_gap_signed <= 150 && (gen_gap_signed - exp_prot_nt).abs() <= 36)
                            || (gen_gap_signed > 150
                                && gen_gap_signed <= 240
                                && (gen_gap_signed - exp_prot_nt).abs() <= 18));
                    let check_stop_free_bridge = |a: &LocalHsp, b: &LocalHsp| -> bool {
                        let bridge_lo = a.l_end.min(b.l_start);
                        let bridge_hi = b.l_start.max(a.l_end);
                        let f_anchor = a.l_start % 3;
                        let check_lo = bridge_lo.saturating_sub((bridge_lo + 3 - f_anchor) % 3);
                        let mut p = check_lo;
                        while p + 3 <= bridge_hi.min(local_bytes.len()) {
                            if is_stop_codon_lut(&local_bytes[p..p + 3], &codon_lut) {
                                return false;
                            }
                            p += 3;
                        }
                        true
                    };
                    if ((nxt.l_start < cur_hsp.l_end + 25 && same_frame) || same_exon_indel_bridge)
                        && check_stop_free_bridge(&cur_hsp, &nxt)
                    {
                        cur_hsp.l_end = cur_hsp.l_end.max(nxt.l_end);
                        cur_hsp.p_end = cur_hsp.p_end.max(nxt.p_end);
                        continue;
                    }

                    if let Some((donor, acceptor, motif)) =
                        refine_splice_junction(local_bytes, &cur_hsp, &nxt, &ref_bytes, &codon_lut)
                    {
                        if donor > cur_start {
                            exon_bounds.push((cur_start, donor));
                            exon_chain_range.push((cur_chain_lo, ci_rel));
                            cur_chain_lo = ci_rel;
                            motifs.push(motif);
                            cur_start = acceptor;
                        }
                    } else {
                        // Fallback frame-preserving bridge at exact HSP edges
                        let f_prev = cur_hsp.l_start % 3;
                        let donor = cur_hsp.l_end - ((cur_hsp.l_end + 3 - f_prev) % 3);
                        let f_next = nxt.l_start % 3;
                        if nxt.l_start <= donor + 20
                            && f_prev == f_next
                            && check_stop_free_bridge(&cur_hsp, &nxt)
                        {
                            cur_hsp.l_end = cur_hsp.l_end.max(nxt.l_end);
                            cur_hsp.p_end = cur_hsp.p_end.max(nxt.p_end);
                            continue;
                        }
                        let mut acceptor = nxt.l_start.saturating_sub((nxt.l_start + 3 - f_next) % 3);
                        while acceptor <= donor {
                            acceptor += 3;
                        }
                        if donor > cur_start {
                            exon_bounds.push((cur_start, donor));
                            exon_chain_range.push((cur_chain_lo, ci_rel));
                            cur_chain_lo = ci_rel;
                            let (_ms, mn) = if donor + 2 < local_bytes.len() && acceptor >= 2 {
                                splice_dinuc_bonus(
                                    &local_bytes[donor..donor + 2],
                                    &local_bytes[acceptor - 2..acceptor],
                                )
                            } else {
                                (-4.0, "NONCAN")
                            };
                            motifs.push(mn.to_string());
                            cur_start = acceptor;
                        }
                    }
                    cur_hsp = nxt;
                }
                if cur_hsp.l_end > cur_start {
                    exon_bounds.push((cur_start, cur_hsp.l_end));
                    exon_chain_range.push((cur_chain_lo, chain.len()));
                }
                if exon_bounds.is_empty() {
                    for &idx in &chain_orig_indices {
                        alive[idx] = false;
                    }
                    continue;
                }

                // Trim first exon start to complete codon boundary matching HSP frame if needed
                let first_f = chain[0].l_start % 3;
                let first_adj = (first_f + 3 - (exon_bounds[0].0 % 3)) % 3;
                if first_adj != 0 && exon_bounds[0].0 + first_adj < exon_bounds[0].1 {
                    exon_bounds[0].0 += first_adj;
                }

                // Extend 5' upstream up to ATG near N-terminus
                if first_p_start <= 30 {
                    let max_up = ((first_p_start + 12) * 3).min(300);
                    let mut pos = exon_bounds[0].0;
                    let mut best_atg: Option<usize> = None;
                    let mut steps = 0usize;
                    while pos >= 3 && steps < max_up {
                        pos -= 3;
                        steps += 3;
                        if is_stop_codon_lut(&local_bytes[pos..pos + 3], &codon_lut) {
                            break;
                        }
                        if is_start_codon(&local_bytes[pos..pos + 3]) {
                            best_atg = Some(pos);
                        }
                    }
                    if let Some(atg_pos) = best_atg {
                        exon_bounds[0].0 = atg_pos;
                    }
                }

                // Extend 3' downstream up to stop codon near C-terminus (keeping phase coherent)
                let last_idx = exon_bounds.len() - 1;
                let pre_last_len: usize = exon_bounds[..last_idx].iter().map(|(s, e)| e - s).sum();
                let last_len = exon_bounds[last_idx].1 - exon_bounds[last_idx].0;
                let rem = (pre_last_len + last_len) % 3;
                if rem != 0 && exon_bounds[last_idx].1 >= rem {
                    exon_bounds[last_idx].1 -= rem;
                }
                if ref_bytes.len().saturating_sub(last_p_end) <= 30 {
                    let max_dn = ((ref_bytes.len().saturating_sub(last_p_end) + 12) * 3).min(300);
                    let mut pos = exon_bounds[last_idx].1;
                    let mut steps = 0usize;
                    while pos + 3 <= local_bytes.len() && steps < max_dn {
                        if is_stop_codon_lut(&local_bytes[pos..pos + 3], &codon_lut) {
                            exon_bounds[last_idx].1 = pos;
                            break;
                        }
                        pos += 3;
                        steps += 3;
                    }
                }

                // Concatenate exons
                let total_cds_cap: usize = exon_bounds
                    .iter()
                    .map(|&(s, e)| e.saturating_sub(s))
                    .sum();
                let mut cds = String::with_capacity(total_cds_cap);
                for &(s, e) in &exon_bounds {
                    if e > s && e <= local_bytes.len() {
                        cds.push_str(&local_seq[s..e]);
                    }
                }
                let trim_mod = cds.len() - (cds.len() % 3);
                cds.truncate(trim_mod);
                if cds.len() < cfg.min_cds_bp {
                    for &idx in &chain_orig_indices {
                        alive[idx] = false;
                    }
                    continue;
                }

                let mut aa = translate_dna(&cds, cfg.genetic_code);
                // Strip terminal stop if present, reject internal stops strictly
                if aa.ends_with('*') {
                    aa.pop();
                    cds.truncate(cds.len().saturating_sub(3));
                }
                if aa.contains('*') {
                    let stop_nt = aa.find('*').unwrap_or(0) * 3;
                    let mut cum_nt = 0usize;
                    let mut bad_ex_idx = exon_bounds.len().saturating_sub(1);
                    for (ei, &(es, ee)) in exon_bounds.iter().enumerate() {
                        let elen = ee.saturating_sub(es);
                        if stop_nt < cum_nt + elen {
                            bad_ex_idx = ei;
                            break;
                        }
                        cum_nt += elen;
                    }
                    let mut peel_one: Option<usize> = None;
                    if let Some(&(c_lo, c_hi)) = exon_chain_range.get(bad_ex_idx) {
                        if c_lo < c_hi && c_hi <= chain_orig_indices.len() {
                            if c_hi - c_lo == 1 {
                                peel_one = Some(chain_orig_indices[c_lo]);
                            } else {
                                peel_one = (c_lo..c_hi)
                                    .map(|k| chain_orig_indices[k])
                                    .min_by(|&ia, &ib| {
                                        crate::prng_util::cmp_f64_asc_nan_last(
                                            local_hsps[ia].bitscore,
                                            local_hsps[ib].bitscore,
                                        )
                                    });
                            }
                        }
                    }
                    if peel_one.is_none() {
                        peel_one = chain_orig_indices.iter().copied().min_by(|&ia, &ib| {
                            crate::prng_util::cmp_f64_asc_nan_last(
                                local_hsps[ia].bitscore,
                                local_hsps[ib].bitscore,
                            )
                        });
                    }
                    if let Some(p_idx) = peel_one {
                        alive[p_idx] = false;
                    } else {
                        for &idx in &chain_orig_indices {
                            alive[idx] = false;
                        }
                    }
                    continue;
                }
                if cds.len() < cfg.min_cds_bp {
                    for &idx in &chain_orig_indices {
                        alive[idx] = false;
                    }
                    continue;
                }

                let (aa_id, ref_cov) =
                    compute_aa_identity_and_coverage_bytes(aa.as_bytes(), &ref_bytes);
                for &idx in &chain_orig_indices {
                    alive[idx] = false;
                }
                if aa_id < cfg.min_aa_identity || ref_cov < cfg.min_ref_coverage {
                    continue;
                }

                // Convert local exon bounds back to forward 1-based inclusive contig coordinates
                let mut fwd_exons: Vec<(usize, usize)> = exon_bounds
                    .iter()
                    .map(|&(ls, le)| {
                        if strand_plus {
                            (win_lo + ls + 1, win_lo + le)
                        } else {
                            (win_lo + (win_len - le) + 1, win_lo + (win_len - ls))
                        }
                    })
                    .collect();
                if !strand_plus {
                    fwd_exons.reverse();
                }

                let can_ratio = if motifs.is_empty() {
                    1.0
                } else {
                    motifs
                        .iter()
                        .filter(|m| m.as_str() == "GT..AG" || m.as_str() == "GC..AG")
                        .count() as f64
                        / motifs.len() as f64
                };
                let rank_score = aa_id * ref_cov * (cds.len() as f64) * (1.0 + 0.05 * can_ratio);

                let hit = ExtractedCdsHit {
                    locus: locus_name.to_string(),
                    assembly_accession: String::new(),
                    contig_id: contig_name.to_string(),
                    strand: if strand_plus { "+" } else { "-" }.to_string(),
                    exon_count: exon_bounds.len(),
                    exon_coords: fwd_exons,
                    splice_motifs: motifs,
                    aa_identity: (aa_id * 10000.0).round() / 10000.0,
                    ref_coverage: (ref_cov * 10000.0).round() / 10000.0,
                    cds_bp: cds.len(),
                    cds_sha256: sha256_hex(&cds),
                    cds_seq: cds,
                    source_mode: "diamond_spliced_exon_chainer".to_string(),
                };

                cl_found_valid = true;
                if best_overall
                    .as_ref()
                    .is_none_or(|(best_sc, _)| rank_score > *best_sc)
                {
                    best_overall = Some((rank_score, hit));
                }
            }
        }
    }

    best_overall.map(|(_, hit)| hit)
}

pub fn locate_diamond_exe() -> Result<PathBuf, String> {
    let candidates = [
        PathBuf::from("tools/diamond/diamond.exe"),
        PathBuf::from("crvscience-labs/tools/diamond/diamond.exe"),
        PathBuf::from("../crvscience-labs/tools/diamond/diamond.exe"),
        PathBuf::from("tools/diamond/diamond"),
        PathBuf::from("crvscience-labs/tools/diamond/diamond"),
    ];
    for c in &candidates {
        if c.exists() {
            return Ok(c.clone());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..4 {
            if let Some(d) = dir {
                let p = d.join("tools/diamond/diamond.exe");
                if p.exists() {
                    return Ok(p);
                }
                dir = d.parent().map(|q| q.to_path_buf());
            }
        }
    }
    Ok(PathBuf::from("diamond"))
}

pub fn resolve_assembly_ftp_base(
    accession_or_species: &str,
    is_accession: bool,
) -> Result<(String, String, String), String> {
    let term = if is_accession {
        format!("{}[Assembly Accession]", accession_or_species.trim())
    } else {
        format!("\"{}\"[Organism] AND latest[filter]", accession_or_species.trim())
    };
    let es_url = format!(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=assembly&retmode=json&retmax=10&tool=bio-suite-supervisor&email=labs@crvscience.com&term={}",
        url_encode_sm(&term)
    );
    let es_txt = supermatrix_entrez_get_retry(&es_url)
        .ok_or_else(|| format!("Entrez assembly search failed for {}", accession_or_species))?;
    let es_js: serde_json::Value =
        serde_json::from_str(&es_txt).map_err(|e| format!("Assembly search JSON error: {}", e))?;
    let ids: Vec<String> = es_js
        .get("esearchresult")
        .and_then(|e| e.get("idlist"))
        .and_then(|a| a.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
        .unwrap_or_default();
    if ids.is_empty() {
        return Err(format!("No NCBI assembly found for '{}'", accession_or_species));
    }

    let sum_url = format!(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=assembly&retmode=json&id={}&tool=bio-suite-supervisor&email=labs@crvscience.com",
        ids.join(",")
    );
    let sum_txt = supermatrix_entrez_get_retry(&sum_url)
        .ok_or_else(|| format!("Entrez assembly summary failed for {}", accession_or_species))?;
    let sum_js: serde_json::Value =
        serde_json::from_str(&sum_txt).map_err(|e| format!("Assembly summary JSON error: {}", e))?;
    let result_obj = sum_js
        .get("result")
        .and_then(|r| r.as_object())
        .ok_or_else(|| "Missing assembly summary result object".to_string())?;

    let mut ranked: Vec<(i32, String, String, String)> = Vec::new();
    for id in &ids {
        let Some(rec) = result_obj.get(id) else {
            continue;
        };
        let acc = rec
            .get("assemblyaccession")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let org = rec
            .get("speciesname")
            .or_else(|| rec.get("organism"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let status = rec
            .get("assemblystatus")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ftp_ref = rec
            .get("ftppath_refseq")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let ftp_gb = rec
            .get("ftppath_genbank")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let has_refseq_ftp = !ftp_ref.is_empty();
        let raw_ftp = if has_refseq_ftp { ftp_ref } else { ftp_gb };
        if raw_ftp.is_empty() {
            continue;
        }
        let https_base = raw_ftp.replacen("ftp://", "https://", 1);
        let mut score = 0i32;
        if acc.starts_with("GCF_") {
            score += 100;
        }
        if has_refseq_ftp {
            score += 50;
        }
        if status.contains("complete") {
            score += 40;
        } else if status.contains("chromosome") {
            score += 30;
        } else if status.contains("scaffold") {
            score += 15;
        } else if status.contains("contig") {
            score += 5;
        }
        if is_accession && acc.eq_ignore_ascii_case(accession_or_species.trim()) {
            score += 1000;
        }
        ranked.push((score, acc, org, https_base));
    }
    ranked.sort_by(|a, b| b.0.cmp(&a.0));
    ranked
        .into_iter()
        .next()
        .map(|(_, acc, org, url)| (acc, org, url))
        .ok_or_else(|| format!("No downloadable FTP path found for {}", accession_or_species))
}

fn http_head_exists(url: &str) -> bool {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(20))
        .build();
    agent
        .head(url)
        .set("User-Agent", "CRVScience-BioSuite/1.0")
        .call()
        .is_ok_and(|r| r.status() == 200)
}

pub fn download_file_streaming(url: &str, dest: &Path) -> Result<u64, String> {
    if let Some(parent) = dest.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(180))
        .build();
    let mut last_err = String::new();
    for attempt in 0..3 {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(1200 * attempt as u64));
        }
        match agent
            .get(url)
            .set("User-Agent", "CRVScience-BioSuite/1.0")
            .call()
        {
            Ok(resp) => {
                let mut reader = resp.into_reader();
                let tmp = dest.with_extension("part");
                let file = File::create(&tmp).map_err(|e| format!("Create {}: {}", tmp.display(), e))?;
                let mut writer = BufWriter::new(file);
                let bytes = std::io::copy(&mut reader, &mut writer)
                    .map_err(|e| format!("Stream copy error: {}", e))?;
                writer.flush().map_err(|e| format!("Flush error: {}", e))?;
                drop(writer);
                if dest.exists() {
                    let _ = fs::remove_file(dest);
                }
                fs::rename(&tmp, dest).map_err(|e| format!("Rename {}: {}", dest.display(), e))?;
                return Ok(bytes);
            }
            Err(e) => {
                last_err = format!("GET {} failed: {}", url, e);
            }
        }
    }
    Err(last_err)
}

pub(crate) fn open_fasta_reader(path: &Path) -> Result<Box<dyn BufRead>, String> {
    let f = File::open(path).map_err(|e| format!("Open {}: {}", path.display(), e))?;
    let mut magic = [0u8; 2];
    let mut peek_f = File::open(path).map_err(|e| format!("Open {}: {}", path.display(), e))?;
    let is_gz = peek_f.read_exact(&mut magic).is_ok() && magic[0] == 0x1f && magic[1] == 0x8b;
    if is_gz {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, GzDecoder::new(f))))
    } else {
        Ok(Box::new(BufReader::with_capacity(256 * 1024, f)))
    }
}

pub fn stream_chunk_fna_gz_for_diamond(
    fna_path: &Path,
    chunks_out: &Path,
    window_bp: usize,
    overlap_bp: usize,
) -> Result<Vec<(String, usize)>, String> {
    let mut reader = open_fasta_reader(fna_path)?;
    let out_file = File::create(chunks_out).map_err(|e| format!("Create chunk FASTA: {}", e))?;
    let mut writer = BufWriter::with_capacity(256 * 1024, out_file);
    let mut contigs: Vec<(String, usize)> = Vec::new();
    let mut cur_name = String::new();
    let mut cur_seq = String::new();
    let mut line = String::new();

    let flush_contig = |idx: usize,
                        name: &str,
                        seq: &str,
                        writer: &mut BufWriter<File>,
                        contigs: &mut Vec<(String, usize)>|
     -> Result<(), String> {
        if name.is_empty() || seq.is_empty() {
            return Ok(());
        }
        let c_len = seq.len();
        contigs.push((name.to_string(), c_len));
        if c_len <= window_bp {
            writeln!(writer, ">C{}|0|{}", idx, c_len).map_err(|e| e.to_string())?;
            writer.write_all(seq.as_bytes()).map_err(|e| e.to_string())?;
            writeln!(writer).map_err(|e| e.to_string())?;
        } else {
            let step = window_bp.saturating_sub(overlap_bp).max(10_000);
            let mut off = 0usize;
            while off < c_len {
                let end = (off + window_bp).min(c_len);
                writeln!(writer, ">C{}|{}|{}", idx, off, c_len).map_err(|e| e.to_string())?;
                writer
                    .write_all(&seq.as_bytes()[off..end])
                    .map_err(|e| e.to_string())?;
                writeln!(writer).map_err(|e| e.to_string())?;
                if end == c_len {
                    break;
                }
                off += step;
            }
        }
        Ok(())
    };

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let tr = line.trim();
        if tr.starts_with('>') {
            if !cur_name.is_empty() {
                let idx = contigs.len();
                flush_contig(idx, &cur_name, &cur_seq, &mut writer, &mut contigs)?;
                cur_seq.clear();
            }
            cur_name = tr[1..].split_whitespace().next().unwrap_or("contig").to_string();
        } else {
            cur_seq.push_str(tr);
        }
    }
    if !cur_name.is_empty() {
        let idx = contigs.len();
        flush_contig(idx, &cur_name, &cur_seq, &mut writer, &mut contigs)?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    Ok(contigs)
}

pub fn extract_needed_contigs_from_fna_gz(
    fna_path: &Path,
    needed_contig_indices: &HashSet<usize>,
) -> Result<HashMap<usize, String>, String> {
    let mut out = HashMap::new();
    if needed_contig_indices.is_empty() {
        return Ok(out);
    }
    let mut reader = open_fasta_reader(fna_path)?;
    let mut cur_idx: Option<usize> = None;
    let mut cur_seq = String::new();
    let mut seen_contigs = 0usize;
    let mut keep_cur = false;
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let tr = line.trim();
        if tr.starts_with('>') {
            if keep_cur {
                if let Some(idx) = cur_idx {
                    out.insert(idx, std::mem::take(&mut cur_seq));
                    if out.len() == needed_contig_indices.len() {
                        return Ok(out);
                    }
                }
            }
            cur_seq.clear();
            let idx = seen_contigs;
            seen_contigs += 1;
            cur_idx = Some(idx);
            keep_cur = needed_contig_indices.contains(&idx);
        } else if keep_cur {
            cur_seq.push_str(tr);
        }
    }
    if keep_cur {
        if let Some(idx) = cur_idx {
            out.insert(idx, cur_seq);
        }
    }
    Ok(out)
}

fn build_diamond_db(diamond_exe: &Path, ref_faa: &Path, dmnd_db: &Path) -> Result<(), String> {
    let st = Command::new(diamond_exe)
        .arg("makedb")
        .arg("--in")
        .arg(ref_faa)
        .arg("-d")
        .arg(dmnd_db)
        .arg("--quiet")
        .status()
        .map_err(|e| format!("Failed invoking diamond makedb: {}", e))?;
    if !st.success() {
        return Err("diamond makedb exited with non-zero status".to_string());
    }
    Ok(())
}

pub fn run_diamond_blastx_on_chunks(
    diamond_exe: &Path,
    dmnd_db: &Path,
    query_fna: &Path,
    out_tsv: &Path,
    genetic_code: u8,
    threads: usize,
) -> Result<(), String> {
    let st = Command::new(diamond_exe)
        .arg("blastx")
        .arg("-d")
        .arg(dmnd_db)
        .arg("-q")
        .arg(query_fna)
        .arg("-o")
        .arg(out_tsv)
        .arg("--sensitive")
        .arg("--evalue")
        .arg("1e-5")
        .arg("--max-target-seqs")
        .arg("50")
        .arg("--max-hsps")
        .arg("0")
        .arg("--query-gencode")
        .arg(genetic_code.to_string())
        .arg("--threads")
        .arg(threads.max(1).to_string())
        .arg("--outfmt")
        .arg("6")
        .arg("qseqid")
        .arg("sseqid")
        .arg("pident")
        .arg("length")
        .arg("qstart")
        .arg("qend")
        .arg("sstart")
        .arg("send")
        .arg("evalue")
        .arg("bitscore")
        .arg("qframe")
        .arg("qlen")
        .arg("slen")
        .arg("qseq_gapped")
        .arg("sseq_gapped")
        .arg("--quiet")
        .status()
        .map_err(|e| format!("Failed invoking diamond blastx: {}", e))?;
    if !st.success() {
        return Err("diamond blastx exited with non-zero status".to_string());
    }
    Ok(())
}

fn write_ref_proteins_fasta(refs: &[RefProteinEntry], faa_path: &Path) -> Result<HashMap<String, RefProteinEntry>, String> {
    let mut map = HashMap::new();
    let f = File::create(faa_path).map_err(|e| format!("Create {}: {}", faa_path.display(), e))?;
    let mut w = BufWriter::new(f);
    for (idx, r) in refs.iter().enumerate() {
        if r.aa_seq.len() < 40 {
            continue;
        }
        let sid = format!("{}|{}|R{}", r.locus, r.accession, idx);
        writeln!(w, ">{}\n{}", sid, r.aa_seq).map_err(|e| e.to_string())?;
        map.insert(sid, r.clone());
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(map)
}

/// Splits single DIAMOND HSPs that bridged short phase-0 introns (indicated by `>= 6` consecutive
/// gap columns in `sseq_gapped` or internal stop `*` codons in `qseq_gapped`) into clean exon HSPs.
pub fn split_intron_bridged_hsp(
    base: &DiamondHsp,
    qseq_gapped: &str,
    sseq_gapped: &str,
) -> Vec<DiamondHsp> {
    let qb = qseq_gapped.as_bytes();
    let sb = sseq_gapped.as_bytes();
    let len = qb.len().min(sb.len());
    if len == 0 {
        return vec![base.clone()];
    }

    let has_stop = qb[..len].contains(&b'*');
    let mut has_long_s_gap = false;
    let mut gap_run = 0usize;
    for &c in &sb[..len] {
        if c == b'-' {
            gap_run += 1;
            if gap_run >= 6 {
                has_long_s_gap = true;
                break;
            }
        } else {
            gap_run = 0;
        }
    }
    if !has_stop && !has_long_s_gap {
        return vec![base.clone()];
    }

    let mut is_break = vec![false; len];
    // Mark >= 6 consecutive '-' runs in subject sequence
    let mut i = 0usize;
    while i < len {
        if sb[i] == b'-' {
            let start = i;
            while i < len && sb[i] == b'-' {
                i += 1;
            }
            if i - start >= 6 {
                for k in start..i {
                    is_break[k] = true;
                }
                let mut l = start;
                while l > 0 && (start - l) <= 4 && (qb[l - 1] == b'-' || blosum62(qb[l - 1], sb[l - 1]) <= 0) {
                    l -= 1;
                    is_break[l] = true;
                }
                let mut r = i;
                while r < len && (r - i) < 4 && (qb[r] == b'-' || blosum62(qb[r], sb[r]) <= 0) {
                    is_break[r] = true;
                    r += 1;
                }
            }
        } else {
            i += 1;
        }
    }
    // Mark internal '*' stop codons and weakly aligned intronic flanks around them
    for idx in 0..len {
        if qb[idx] == b'*' {
            is_break[idx] = true;
            let mut l = idx;
            while l > 0 && (sb[l - 1] == b'-' || qb[l - 1] == b'-' || blosum62(qb[l - 1], sb[l - 1]) <= 0) {
                l -= 1;
                is_break[l] = true;
            }
            let mut r = idx + 1;
            while r < len && (sb[r] == b'-' || qb[r] == b'-' || blosum62(qb[r], sb[r]) <= 0) {
                is_break[r] = true;
                r += 1;
            }
        }
    }

    let mut q_pref = vec![0usize; len + 1];
    let mut s_pref = vec![0usize; len + 1];
    for k in 0..len {
        q_pref[k + 1] = q_pref[k] + usize::from(qb[k] != b'-' && qb[k] != b'/' && qb[k] != b'\\');
        s_pref[k + 1] = s_pref[k] + usize::from(sb[k] != b'-');
    }
    let total_s = s_pref[len].max(1);

    let mut sub_hsps = Vec::new();
    let mut col = 0usize;
    while col < len {
        while col < len && is_break[col] {
            col += 1;
        }
        if col >= len {
            break;
        }
        let col_s = col;
        while col < len && !is_break[col] {
            col += 1;
        }
        let col_e = col;

        let q_before = q_pref[col_s];
        let q_end_cnt = q_pref[col_e];
        let s_before = s_pref[col_s];
        let s_end_cnt = s_pref[col_e];
        let q_span = q_end_cnt.saturating_sub(q_before);
        let s_span = s_end_cnt.saturating_sub(s_before);
        if q_span < 8 || s_span < 8 {
            continue;
        }
        let matches = (col_s..col_e)
            .filter(|&k| qb[k] != b'-' && sb[k] != b'-' && qb[k].eq_ignore_ascii_case(&sb[k]))
            .count();
        if matches < 3 {
            continue;
        }

        let (sub_g_start, sub_g_end) = if base.strand_plus {
            (base.g_start + q_before * 3, base.g_start + q_end_cnt * 3)
        } else {
            (
                base.g_end.saturating_sub(q_end_cnt * 3),
                base.g_end.saturating_sub(q_before * 3),
            )
        };
        if sub_g_end <= sub_g_start {
            continue;
        }
        let sub_p_start = base.p_start + s_before;
        let sub_p_end = base.p_start + s_end_cnt - 1;
        let sub_bitscore = base.bitscore * (s_span as f64 / total_s as f64);
        sub_hsps.push(DiamondHsp {
            chunk_id: base.chunk_id.clone(),
            contig_idx: base.contig_idx,
            contig_name: base.contig_name.clone(),
            chunk_offset: base.chunk_offset,
            locus: base.locus.clone(),
            ref_id: base.ref_id.clone(),
            pident: (matches as f64 / s_span.max(1) as f64) * 100.0,
            align_len: col_e - col_s,
            g_start: sub_g_start,
            g_end: sub_g_end,
            strand_plus: base.strand_plus,
            p_start: sub_p_start,
            p_end: sub_p_end,
            evalue: base.evalue,
            bitscore: sub_bitscore,
            ref_len: base.ref_len,
        });
    }
    if sub_hsps.is_empty() {
        vec![base.clone()]
    } else {
        sub_hsps
    }
}

fn parse_diamond_chunk_tsv(
    tsv_path: &Path,
    contigs: &[(String, usize)],
    ref_map: &HashMap<String, RefProteinEntry>,
) -> Result<Vec<DiamondHsp>, String> {
    let txt = fs::read_to_string(tsv_path).map_err(|e| format!("Read TSV: {}", e))?;
    let mut out = Vec::new();
    for line in txt.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 13 {
            continue;
        }
        let qseqid = cols[0];
        let sseqid = cols[1];
        let Some(ref_entry) = ref_map.get(sseqid) else {
            continue;
        };
        let mut qparts = qseqid.split('|');
        let cidx: usize = qparts
            .next()
            .and_then(|s| s.strip_prefix('C'))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let chunk_offset: usize = qparts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
        let contig_name = contigs
            .get(cidx)
            .map(|x| x.0.clone())
            .unwrap_or_else(|| qseqid.to_string());

        let pident: f64 = cols[2].parse().unwrap_or(0.0);
        let align_len: usize = cols[3].parse().unwrap_or(0);
        let qstart: usize = cols[4].parse().unwrap_or(1);
        let qend: usize = cols[5].parse().unwrap_or(1);
        let sstart: usize = cols[6].parse().unwrap_or(1);
        let send: usize = cols[7].parse().unwrap_or(1);
        let evalue: f64 = cols[8].parse().unwrap_or(1.0);
        let bitscore: f64 = cols[9].parse().unwrap_or(0.0);
        let qframe: isize = cols[10].parse().unwrap_or(1);
        let slen: usize = cols[12].parse().unwrap_or(ref_entry.aa_seq.len());

        let g_start = qstart.min(qend).saturating_sub(1) + chunk_offset;
        let g_end = qstart.max(qend) + chunk_offset;
        let strand_plus = qframe > 0;
        let base_hsp = DiamondHsp {
            chunk_id: qseqid.to_string(),
            contig_idx: cidx,
            contig_name,
            chunk_offset,
            locus: ref_entry.locus.clone(),
            ref_id: sseqid.to_string(),
            pident,
            align_len,
            g_start,
            g_end,
            strand_plus,
            p_start: sstart.min(send),
            p_end: sstart.max(send),
            evalue,
            bitscore,
            ref_len: slen,
        };
        if cols.len() >= 15 {
            out.extend(split_intron_bridged_hsp(&base_hsp, cols[13], cols[14]));
        } else {
            out.push(base_hsp);
        }
    }
    Ok(out)
}

fn run_cds_fastpath(
    diamond_exe: &Path,
    dmnd_db: &Path,
    cds_gz_path: &Path,
    asm_acc: &str,
    ref_map: &HashMap<String, RefProteinEntry>,
    work_dir: &Path,
    cfg: &CdsExtractionConfig,
    guard: &mut TempCleanupGuard,
) -> Result<Vec<ExtractedCdsHit>, String> {
    let raw_fna = work_dir.join(format!("{}_cds_plain.fna", asm_acc));
    guard.track(raw_fna.clone());
    {
        let mut reader = open_fasta_reader(cds_gz_path)?;
        let out_f = File::create(&raw_fna).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(256 * 1024, out_f);
        let mut line = String::new();
        while reader.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
            w.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
            line.clear();
        }
        w.flush().map_err(|e| e.to_string())?;
    }

    let out_tsv = work_dir.join(format!("{}_cds_fast.tsv", asm_acc));
    guard.track(out_tsv.clone());
    let st = Command::new(diamond_exe)
        .arg("blastx")
        .arg("-d")
        .arg(dmnd_db)
        .arg("-q")
        .arg(&raw_fna)
        .arg("-o")
        .arg(&out_tsv)
        .arg("--sensitive")
        .arg("--evalue")
        .arg("1e-5")
        .arg("--max-target-seqs")
        .arg("8")
        .arg("--strand")
        .arg("plus")
        .arg("--query-gencode")
        .arg(cfg.genetic_code.to_string())
        .arg("--threads")
        .arg(cfg.threads.max(1).to_string())
        .arg("--outfmt")
        .arg("6")
        .arg("qseqid")
        .arg("sseqid")
        .arg("pident")
        .arg("length")
        .arg("qstart")
        .arg("qend")
        .arg("sstart")
        .arg("send")
        .arg("evalue")
        .arg("bitscore")
        .arg("qframe")
        .arg("qlen")
        .arg("slen")
        .arg("qseq_gapped")
        .arg("sseq_gapped")
        .arg("--quiet")
        .status()
        .map_err(|e| format!("Failed invoking diamond fastpath: {}", e))?;
    if !st.success() {
        return Err("diamond fastpath failed".to_string());
    }

    let txt = fs::read_to_string(&out_tsv).map_err(|e| e.to_string())?;
    let mut best_q_for_locus: HashMap<String, (f64, String, String)> = HashMap::new();
    for line in txt.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 13 {
            continue;
        }
        let qseqid = cols[0].to_string();
        let sseqid = cols[1];
        let Some(re) = ref_map.get(sseqid) else {
            continue;
        };
        let bs: f64 = cols[9].parse().unwrap_or(0.0);
        if best_q_for_locus
            .get(&re.locus)
            .is_none_or(|(prev_bs, _, _)| bs > *prev_bs)
        {
            best_q_for_locus.insert(re.locus.clone(), (bs, qseqid, re.aa_seq.clone()));
        }
    }
    let needed_qids: HashSet<String> = best_q_for_locus.values().map(|x| x.1.clone()).collect();
    let mut qseqs: HashMap<String, String> = HashMap::new();
    if !needed_qids.is_empty() {
        let f = File::open(&raw_fna).map_err(|e| e.to_string())?;
        let mut r = BufReader::new(f);
        let mut cur_id = String::new();
        let mut cur_seq = String::new();
        let mut keep = false;
        let mut line = String::new();
        while r.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
            let tr = line.trim();
            if tr.starts_with('>') {
                if keep && !cur_id.is_empty() {
                    qseqs.insert(cur_id.clone(), std::mem::take(&mut cur_seq));
                }
                cur_seq.clear();
                cur_id = tr[1..].split_whitespace().next().unwrap_or("").to_string();
                keep = needed_qids.contains(&cur_id);
            } else if keep {
                cur_seq.push_str(tr);
            }
            line.clear();
        }
        if keep && !cur_id.is_empty() {
            qseqs.insert(cur_id, cur_seq);
        }
    }

    let mut hits = Vec::new();
    for (locus, (_, qid, ref_aa)) in best_q_for_locus {
        let Some(raw_dna) = qseqs.get(&qid) else {
            continue;
        };
        let mut cds = extract_best_sense_orf_with_table(
            raw_dna,
            raw_dna.len().max(12_000),
            cfg.genetic_code,
            true,
        );
        if cds.len() < cfg.min_cds_bp {
            cds = extract_best_sense_orf_with_table(
                raw_dna,
                raw_dna.len().max(12_000),
                cfg.genetic_code,
                false,
            );
        }
        if cds.len() < cfg.min_cds_bp {
            continue;
        }
        let aa = translate_dna(&cds, cfg.genetic_code);
        if aa.contains('*') {
            continue;
        }
        let (aa_id, ref_cov) = compute_aa_identity_and_coverage(&aa, &ref_aa);
        if aa_id < cfg.min_aa_identity || ref_cov < cfg.min_ref_coverage {
            continue;
        }
        hits.push(ExtractedCdsHit {
            locus,
            assembly_accession: asm_acc.to_string(),
            contig_id: qid,
            strand: "+".to_string(),
            exon_count: 1,
            exon_coords: vec![(1, cds.len())],
            splice_motifs: Vec::new(),
            aa_identity: (aa_id * 10000.0).round() / 10000.0,
            ref_coverage: (ref_cov * 10000.0).round() / 10000.0,
            cds_bp: cds.len(),
            cds_sha256: sha256_hex(&cds),
            cds_seq: cds,
            source_mode: "cds_from_genomic_fastpath".to_string(),
        });
    }
    hits.sort_by(|a, b| a.locus.cmp(&b.locus));
    Ok(hits)
}

/// Core extractor operating on either a local `.fna`/`.fna.gz` or an NCBI `GCA_`/`GCF_` assembly.
pub(crate) fn extract_loci_from_assembly_source(
    assembly_path_or_acc: &Path,
    assembly_acc_label: &str,
    ref_proteins: &[RefProteinEntry],
    work_dir: &Path,
    cfg: &CdsExtractionConfig,
    guard: &mut TempCleanupGuard,
) -> Result<Vec<ExtractedCdsHit>, String> {
    if ref_proteins.is_empty() {
        return Ok(Vec::new());
    }
    fs::create_dir_all(work_dir).map_err(|e| format!("mkdir {}: {}", work_dir.display(), e))?;

    let mut ref_map: HashMap<String, RefProteinEntry> = HashMap::new();
    for (idx, r) in ref_proteins.iter().enumerate() {
        if r.aa_seq.len() >= 40 {
            ref_map.insert(format!("{}|{}|R{}", r.locus, r.accession, idx), r.clone());
        }
    }
    if ref_map.is_empty() {
        return Ok(Vec::new());
    }

    let (contigs, all_hsps) = match cfg.seeder_mode {
        crate::runie_blastx::CdsSeederMode::Native => {
            crate::runie_blastx::search_fna_gz_native_blastx(
                assembly_path_or_acc,
                &ref_map,
                cfg.genetic_code,
            )?
        }
        crate::runie_blastx::CdsSeederMode::Diamond => {
            let diamond_exe = locate_diamond_exe()?;
            let ref_faa = work_dir.join(format!("{}_refs.faa", assembly_acc_label));
            let dmnd_db = work_dir.join(format!("{}_refs.dmnd", assembly_acc_label));
            guard.track(ref_faa.clone());
            guard.track(dmnd_db.clone());
            let ref_map_disk = write_ref_proteins_fasta(ref_proteins, &ref_faa)?;
            if ref_map_disk.is_empty() {
                return Ok(Vec::new());
            }
            build_diamond_db(&diamond_exe, &ref_faa, &dmnd_db)?;

            let chunks_fna = work_dir.join(format!("{}_chunks.fna", assembly_acc_label));
            let tsv_out = work_dir.join(format!("{}_blastx.tsv", assembly_acc_label));
            guard.track(chunks_fna.clone());
            guard.track(tsv_out.clone());

            let contigs_d =
                stream_chunk_fna_gz_for_diamond(assembly_path_or_acc, &chunks_fna, 150_000, 15_000)?;
            run_diamond_blastx_on_chunks(
                &diamond_exe,
                &dmnd_db,
                &chunks_fna,
                &tsv_out,
                cfg.genetic_code,
                cfg.threads,
            )?;
            let hsps_d = parse_diamond_chunk_tsv(&tsv_out, &contigs_d, &ref_map_disk)?;
            (contigs_d, hsps_d)
        }
    };
    let _ = &contigs;
    if all_hsps.is_empty() {
        return Ok(Vec::new());
    }

    // Group HSPs by (locus, contig_idx) and rank candidate contigs per locus (top 3 contigs/locus)
    let mut by_loc_contig: HashMap<(String, usize), Vec<DiamondHsp>> = HashMap::new();
    for h in all_hsps {
        by_loc_contig
            .entry((h.locus.clone(), h.contig_idx))
            .or_default()
            .push(h);
    }

    let mut loci_set: Vec<String> = by_loc_contig
        .keys()
        .map(|(l, _)| l.clone())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    loci_set.sort();

    let mut needed_contigs: HashSet<usize> = HashSet::new();
    let mut top_candidates: HashMap<String, Vec<usize>> = HashMap::new();
    for loc in &loci_set {
        let mut contig_scores: Vec<(usize, f64)> = by_loc_contig
            .iter()
            .filter(|((l, _), _)| l == loc)
            .map(|((_, cidx), hs)| {
                let s: f64 = hs.iter().map(|h| h.bitscore).sum();
                (*cidx, s)
            })
            .collect();
        contig_scores.sort_by(|a, b| crate::prng_util::cmp_f64_desc_nan_last(a.1, b.1));
        let top_c: Vec<usize> = contig_scores.into_iter().take(3).map(|x| x.0).collect();
        for &c in &top_c {
            needed_contigs.insert(c);
        }
        top_candidates.insert(loc.clone(), top_c);
    }

    // Second streaming pass: load ONLY the winning candidate contigs
    let contig_seqs = extract_needed_contigs_from_fna_gz(assembly_path_or_acc, &needed_contigs)?;

    let mut final_hits = Vec::new();
    for loc in loci_set {
        let Some(cand_contigs) = top_candidates.get(&loc) else {
            continue;
        };
        let mut best_loc_hit: Option<ExtractedCdsHit> = None;
        for &cidx in cand_contigs {
            let Some(cseq) = contig_seqs.get(&cidx) else {
                continue;
            };
            let Some(hsps) = by_loc_contig.get(&(loc.clone(), cidx)) else {
                continue;
            };
            // Partition HSPs by reference accession used
            let mut by_ref: HashMap<&str, Vec<DiamondHsp>> = HashMap::new();
            for h in hsps {
                by_ref.entry(h.ref_id.as_str()).or_default().push(h.clone());
            }
            for (rid, r_hsps) in by_ref {
                let Some(re) = ref_map.get(rid) else {
                    continue;
                };
                if let Some(mut hit) = chain_exons_and_extract_cds(cseq, &r_hsps, &re.aa_seq, cfg) {
                    hit.assembly_accession = assembly_acc_label.to_string();
                    if cfg.seeder_mode == crate::runie_blastx::CdsSeederMode::Native {
                        hit.source_mode = "runie_native_blastx_spliced".to_string();
                    }
                    let replace = best_loc_hit.as_ref().is_none_or(|prev| {
                        (hit.aa_identity * hit.ref_coverage * hit.cds_bp as f64)
                            > (prev.aa_identity * prev.ref_coverage * prev.cds_bp as f64)
                    });
                    if replace {
                        best_loc_hit = Some(hit);
                    }
                }
            }
        }
        if let Some(hit) = best_loc_hit {
            final_hits.push(hit);
        }
    }
    final_hits.sort_by(|a, b| a.locus.cmp(&b.locus));
    Ok(final_hits)
}

/// Pure-Rust in-memory 6-frame k-mer seed-and-extend HSP builder + exon chainer to strip nuclear
/// introns from genomic Sanger amplicons (`dna` records) using a conserved reference protein.
pub fn strip_introns_from_amplicon_via_ref(
    raw_dna: &str,
    ref_aa: &str,
    cfg: &CdsExtractionConfig,
) -> Option<String> {
    let clean_dna = clean_acgt_only(raw_dna);
    let ref_clean: String = ref_aa
        .bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .map(|b| b.to_ascii_uppercase() as char)
        .collect();
    if clean_dna.len() < cfg.min_cds_bp || ref_clean.len() < 30 {
        return None;
    }

    let k = 4usize;
    let ref_b = ref_clean.as_bytes();
    if ref_b.len() < k {
        return None;
    }
    let mut ref_kmers: HashMap<&[u8], Vec<usize>> = HashMap::new();
    for p in 0..=(ref_b.len() - k) {
        ref_kmers.entry(&ref_b[p..p + k]).or_default().push(p);
    }

    let rc_dna = reverse_complement(&clean_dna);
    let mut synthetic_hsps: Vec<DiamondHsp> = Vec::new();
    let d_len = clean_dna.len();

    for strand_plus in [true, false] {
        let s_dna = if strand_plus { &clean_dna } else { &rc_dna };
        for frame in 0..3 {
            if frame + 15 > s_dna.len() {
                continue;
            }
            let aa_frame = translate_dna(&s_dna[frame..], cfg.genetic_code);
            let aa_b = aa_frame.as_bytes();
            if aa_b.len() < k {
                continue;
            }
            // Group matching k-mers by diagonal (r_pos - q_aa_pos)
            let mut diag_hits: HashMap<isize, Vec<usize>> = HashMap::new();
            for q_aa in 0..=(aa_b.len() - k) {
                if aa_b[q_aa..q_aa + k].contains(&b'*') {
                    continue;
                }
                if let Some(rps) = ref_kmers.get(&aa_b[q_aa..q_aa + k]) {
                    for &rp in rps {
                        diag_hits
                            .entry(rp as isize - q_aa as isize)
                            .or_default()
                            .push(q_aa);
                    }
                }
            }

            for (diag, mut q_positions) in diag_hits {
                q_positions.sort_unstable();
                q_positions.dedup();
                if q_positions.is_empty() {
                    continue;
                }
                // Merge adjacent seeds within 8 aa on same diagonal if stop-free
                let mut segs: Vec<(usize, usize)> = Vec::new();
                let mut cur_s = q_positions[0];
                let mut cur_e = q_positions[0] + k;
                for &qp in q_positions.iter().skip(1) {
                    if qp <= cur_e + 8 && !aa_b[cur_s..qp + k].contains(&b'*') {
                        cur_e = qp + k;
                    } else {
                        segs.push((cur_s, cur_e));
                        cur_s = qp;
                        cur_e = qp + k;
                    }
                }
                segs.push((cur_s, cur_e));

                for (mut qa_s, mut qa_e) in segs {
                    // Extend greedily forward and backward along diagonal while stop-free and BLOSUM positive
                    let mut score = 0i32;
                    for i in qa_s..qa_e {
                        let r_i = (i as isize + diag) as usize;
                        if r_i < ref_b.len() {
                            score += blosum62(aa_b[i], ref_b[r_i]);
                        }
                    }
                    let mut drop = 0i32;
                    while qa_s > 0 && drop > -12 {
                        let nq = qa_s - 1;
                        let nr = nq as isize + diag;
                        if nr < 0 || aa_b[nq] == b'*' {
                            break;
                        }
                        let bsc = blosum62(aa_b[nq], ref_b[nr as usize]);
                        if bsc > 0 {
                            qa_s = nq;
                            score += bsc;
                            drop = 0;
                        } else {
                            drop += bsc - 1;
                            if drop > -10 {
                                qa_s = nq;
                            } else {
                                break;
                            }
                        }
                    }
                    drop = 0;
                    while qa_e < aa_b.len() && drop > -12 {
                        let nr = qa_e as isize + diag;
                        if nr < 0 || (nr as usize) >= ref_b.len() || aa_b[qa_e] == b'*' {
                            break;
                        }
                        let bsc = blosum62(aa_b[qa_e], ref_b[nr as usize]);
                        if bsc > 0 {
                            qa_e += 1;
                            score += bsc;
                            drop = 0;
                        } else {
                            drop += bsc - 1;
                            if drop > -10 {
                                qa_e += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    let len_aa = qa_e.saturating_sub(qa_s);
                    if len_aa < 8 || score < 24 {
                        continue;
                    }
                    let r_s = (qa_s as isize + diag) as usize + 1;
                    let r_e = (qa_e as isize + diag) as usize;
                    let l_s = frame + qa_s * 3;
                    let l_e = frame + qa_e * 3;
                    let (g_start, g_end) = if strand_plus {
                        (l_s, l_e)
                    } else {
                        (d_len - l_e, d_len - l_s)
                    };
                    synthetic_hsps.push(DiamondHsp {
                        chunk_id: "AMPLICON".to_string(),
                        contig_idx: 0,
                        contig_name: "AMPLICON".to_string(),
                        chunk_offset: 0,
                        locus: "AMPLICON".to_string(),
                        ref_id: "REF".to_string(),
                        pident: 85.0,
                        align_len: len_aa,
                        g_start,
                        g_end,
                        strand_plus,
                        p_start: r_s,
                        p_end: r_e,
                        evalue: 1e-6,
                        bitscore: score as f64,
                        ref_len: ref_b.len(),
                    });
                }
            }
        }
    }

    chain_exons_and_extract_cds(&clean_dna, &synthetic_hsps, &ref_clean, cfg).map(|h| h.cds_seq)
}

/// Rescues a complete mitogenome contig (13,500–22,000 bp) from a whole-genome `.fna`/`.fna.gz`
/// assembly via `COX1` DIAMOND alignment under the clade's mitochondrial genetic code.
pub fn extract_mitogenome_from_assembly(
    fna_path: &Path,
    cox1_ref_aa: &str,
    mito_genetic_code: u8,
    work_dir: &Path,
) -> Option<(String, usize, String)> {
    if cox1_ref_aa.len() < 100 || !fna_path.exists() {
        return None;
    }
    let diamond_exe = locate_diamond_exe().ok()?;
    let _ = fs::create_dir_all(work_dir);
    let mut guard = TempCleanupGuard::new(true);

    let cand_fna = work_dir.join("mito_cand.fna");
    let ref_faa = work_dir.join("cox1_ref.faa");
    let dmnd_db = work_dir.join("cox1_ref.dmnd");
    let out_tsv = work_dir.join("mito_cand.tsv");
    guard.track(cand_fna.clone());
    guard.track(ref_faa.clone());
    guard.track(dmnd_db.clone());
    guard.track(out_tsv.clone());

    let mut cand_seqs: HashMap<String, String> = HashMap::new();
    {
        let mut reader = open_fasta_reader(fna_path).ok()?;
        let cf = File::create(&cand_fna).ok()?;
        let mut cw = BufWriter::new(cf);
        let mut cur_name = String::new();
        let mut cur_seq = String::new();
        let mut line = String::new();
        while reader.read_line(&mut line).ok()? > 0 {
            let tr = line.trim();
            if tr.starts_with('>') {
                if !cur_name.is_empty() && (13_500..=22_000).contains(&cur_seq.len()) {
                    let _ = writeln!(cw, ">{}\n{}", cur_name, cur_seq);
                    cand_seqs.insert(cur_name.clone(), cur_seq.clone());
                }
                cur_seq.clear();
                cur_name = tr[1..].split_whitespace().next().unwrap_or("").to_string();
            } else {
                cur_seq.push_str(tr);
            }
            line.clear();
        }
        if !cur_name.is_empty() && (13_500..=22_000).contains(&cur_seq.len()) {
            let _ = writeln!(cw, ">{}\n{}", cur_name, cur_seq);
            cand_seqs.insert(cur_name, cur_seq);
        }
        let _ = cw.flush();
    }
    if cand_seqs.is_empty() {
        return None;
    }

    fs::write(&ref_faa, format!(">COX1_REF\n{}\n", cox1_ref_aa)).ok()?;
    build_diamond_db(&diamond_exe, &ref_faa, &dmnd_db).ok()?;
    run_diamond_blastx_on_chunks(&diamond_exe, &dmnd_db, &cand_fna, &out_tsv, mito_genetic_code, 2)
        .ok()?;

    let txt = fs::read_to_string(&out_tsv).ok()?;
    let mut best: Option<(f64, String)> = None;
    for line in txt.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 10 {
            continue;
        }
        let pident: f64 = cols[2].parse().unwrap_or(0.0);
        let bs: f64 = cols[9].parse().unwrap_or(0.0);
        if pident >= 50.0 && best.as_ref().is_none_or(|(pbs, _)| bs > *pbs) {
            best = Some((bs, cols[0].to_string()));
        }
    }
    best.and_then(|(_, cname)| {
        cand_seqs
            .remove(&cname)
            .map(|seq| {
                let c = clean_acgt_only(&seq);
                let l = c.len();
                (cname, l, c)
            })
    })
}

pub(crate) fn fetch_entrez_ref_proteins_for_loci(
    ref_species: &str,
    loci: &[DeclarativeLocusDef],
) -> Vec<RefProteinEntry> {
    let mut out = Vec::new();
    let mut best: HashMap<String, (bool, RefProteinEntry)> = HashMap::new();
    let org_clause = format!("\"{}\"[Organism]", ref_species.trim());

    for ld in loci {
        let sym_up = ld.canonical.to_ascii_uppercase();
        let gene_clause: String = if let Some(custom_q) = ld
            .protein_entrez_query
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            custom_q.to_string()
        } else {
            match sym_up.as_str() {
            "EF1A" => "(EF1a[Gene] OR \"EF-1a\"[Gene] OR \"elongation factor 1-alpha\"[All Fields] OR \"elongation factor 1 alpha\"[All Fields]) AND 350:550[SLEN] NOT \"1-gamma\"[Title] NOT \"1-delta\"[Title] NOT \"1-beta\"[Title] NOT \"release factor\"[Title]".into(),
            "EF2" => "(EF2[Gene] OR \"elongation factor 2\"[Title]) AND 700:1000[SLEN]".into(),
            "LWO" => "(LWO[Gene] OR \"long-wavelength opsin\"[All Fields] OR \"long-wavelength-sensitive opsin\"[All Fields] OR \"opsin-1\"[Title] OR (\"opsin\"[Title] AND 300:460[SLEN]))".into(),
            "HSP70" => "(Hsp70[Gene] OR Hsc70[Gene] OR \"heat shock 70 kDa protein\"[Title] OR \"heat shock cognate 70\"[Title]) AND 550:750[SLEN]".into(),
            "HSP90" => "(Hsp90[Gene] OR Hsp83[Gene] OR \"heat shock protein 83\"[Title] OR \"heat shock protein 90\"[Title]) AND 600:850[SLEN]".into(),
            "ACTB" | "ACT" => "(Actin[Gene] OR Act5C[Gene] OR \"actin-87E\"[Title] OR \"actin-5C\"[Title] OR \"actin, cytoplasmic\"[Title] OR \"actin\"[Title]) AND 365:390[SLEN] NOT \"actin-related\"[Title] NOT \"actin related\"[Title] NOT \"actin-binding\"[Title] NOT \"remodeling\"[Title] NOT \"regulator\"[Title] NOT \"regulatory\"[Title] NOT \"pan1\"[Title] NOT \"dependent\"[Title]".into(),
            "TUBA" => "(alphaTub84B[Gene] OR \"tubulin alpha\"[Title] OR \"alpha-tubulin\"[Title]) AND 400:520[SLEN]".into(),
            "RPB1" => "(RpII215[Gene] OR RPB1[Gene] OR \"DNA-directed RNA polymerase II subunit RPB1\"[Title] OR \"RNA polymerase II\"[Title]) AND 1400:2300[SLEN] NOT mediator[Title]".into(),
            "ATP1A" => "(Atpalpha[Gene] OR ATP1A[Gene] OR \"sodium/potassium-transporting ATPase subunit alpha\"[Title]) AND 850:1200[SLEN]".into(),
            "AK" => "(ArgK[Gene] OR AK[Gene] OR \"arginine kinase\"[Title]) AND 300:450[SLEN]".into(),
            "GS2" | "GLNS" => "(Gs2[Gene] OR GLNS[Gene] OR \"glutamine synthetase 2\"[Title] OR \"glutamine synthetase\"[Title]) AND 330:450[SLEN] NOT \"synthetase-like\"[Title]".into(),
            "ACE1" => "(ace1[Gene] OR \"ace-1\"[Gene] OR \"acetylcholinesterase\"[Title]) AND 550:760[SLEN] NOT \"acetylcholinesterase 2\"[Title] NOT \"acetylcholinesterase-2\"[Title]".into(),
            "UNIV_RPB1" => "(polr2a[Gene] OR rpb1[Gene] OR \"DNA-directed RNA polymerase II subunit RPB1\"[Title]) AND 1600:2200[SLEN] NOT mediator[Title]".into(),
            "UNIV_RPB2" => "(polr2b[Gene] OR rpb2[Gene] OR \"DNA-directed RNA polymerase II subunit RPB2\"[Title]) AND 1000:1350[SLEN]".into(),
            "UNIV_EF2" => "(eef2[Gene] OR eef2b[Gene] OR eef2a.1[Gene] OR ef2[Gene] OR \"elongation factor 2\"[Title]) AND 750:960[SLEN]".into(),
            "UNIV_VMAA" => "(atp6v1a[Gene] OR vma1[Gene] OR \"V-type proton ATPase catalytic subunit A\"[Title]) AND 550:700[SLEN]".into(),
            "UNIV_RAD51" => "(rad51[Gene] OR \"DNA repair protein RAD51\"[Title]) AND 300:400[SLEN] NOT \"RAD51-like\"[Title] NOT \"RAD51C\"[Title] NOT \"RAD51D\"[Title] NOT \"RAD51B\"[Title]".into(),
            "UNIV_EIF5B" => "(eif5b[Gene] OR \"eukaryotic translation initiation factor 5B\"[Title]) AND 1000:1450[SLEN]".into(),
            "UNIV_RPL3" => "(rpl3[Gene] OR \"60S ribosomal protein L3\"[Title] OR \"large ribosomal subunit protein uL3\"[Title]) AND 360:440[SLEN] NOT \"L3-like\"[Title]".into(),
            "UNIV_FEN1" => "(fen1[Gene] OR \"flap endonuclease 1\"[Title]) AND 340:440[SLEN]".into(),
            "UNIV_PCNA" => "(pcna[Gene] OR \"proliferating cell nuclear antigen\"[Title]) AND 240:300[SLEN]".into(),
            "UNIV_MCM7" => "(mcm7[Gene] OR \"DNA replication licensing factor MCM7\"[Title]) AND 660:800[SLEN]".into(),
            "RAG1" => "(rag1[Gene] OR \"recombination activating 1\"[Title]) AND 900:1200[SLEN]".into(),
            "RAG2" => "(rag2[Gene] OR \"recombination activating 2\"[Title]) AND 480:620[SLEN]".into(),
            "P2RX4" => "(p2rx4[Gene] OR p2rx4a[Gene] OR p2rx4b[Gene] OR \"P2X purinoceptor 4\"[Title]) AND 350:460[SLEN]".into(),
            "SLC26A5" => "(slc26a5[Gene] OR \"prestin\"[Title]) AND 650:820[SLEN]".into(),
            "SCN4AA" => "(scn4aa[Gene] OR scn4ab[Gene] OR scn4a[Gene] OR \"sodium channel protein type 4 subunit alpha\"[Title]) AND 1600:2100[SLEN]".into(),
            "BMP2" => "(bmp2[Gene] OR bmp2a[Gene] OR bmp2b[Gene] OR \"bone morphogenetic protein 2\"[Title]) AND 340:480[SLEN] NOT receptor[Title]".into(),
            "FOXP2" => "(foxp2[Gene] OR \"forkhead box protein P2\"[Title]) AND 620:820[SLEN]".into(),
            "CDH23" => "(cdh23[Gene] OR \"cadherin-23\"[Title]) AND 2800:3600[SLEN]".into(),
            "RH1" => "(rho[Gene] OR rh1[Gene] OR \"rhodopsin\"[Title]) AND 320:390[SLEN] NOT \"like\"[Title] NOT \"kinase\"[Title]".into(),
            "TMC1" => "(tmc1[Gene] OR \"transmembrane channel-like protein 1\"[Title]) AND 680:1100[SLEN]".into(),
            "HOXD13" => "(hoxd13[Gene] OR hoxd13a[Gene] OR \"homeobox protein Hox-D13\"[Title]) AND 240:400[SLEN]".into(),
            "TBX5" => "(tbx5[Gene] OR tbx5a[Gene] OR \"T-box transcription factor TBX5\"[Title]) AND 420:600[SLEN]".into(),
            "GHR" => "(ghr[Gene] OR ghra[Gene] OR ghrb[Gene] OR \"growth hormone receptor\"[Title]) AND 520:720[SLEN]".into(),
            "IGF1R" => "(igf1r[Gene] OR igf1ra[Gene] OR igf1rb[Gene] OR \"insulin-like growth factor 1 receptor\"[Title]) AND 1250:1550[SLEN]".into(),
            "TP53" => "(tp53[Gene] OR \"cellular tumor antigen p53\"[Title]) AND 340:450[SLEN]".into(),
            "CHRNA7" => "(chrna7[Gene] OR \"neuronal acetylcholine receptor subunit alpha-7\"[Title] OR \"acetylcholine receptor subunit alpha\"[Title]) AND 350:650[SLEN] NOT pseudogene[Title]".into(),
            "ADARB1" => "(adarb1[Gene] OR adar2[Gene] OR \"double-stranded RNA-specific editase\"[Title] OR \"adenosine deaminase acting on RNA\"[Title] OR \"adenosine deaminase 2\"[Title]) AND 450:950[SLEN]".into(),
            "MB" => "(mb[Gene] OR \"myoglobin\"[Title]) AND 120:220[SLEN] NOT pseudogene[Title] NOT \"like\"[Title]".into(),
            "EPAS1" => "(epas1[Gene] OR \"endothelial PAS domain-containing protein 1\"[Title]) AND 700:1050[SLEN] NOT pseudogene[Title]".into(),
            _ => format!("({}[Gene] OR \"{}\"[Title])", ld.canonical, ld.display_name),
            }
        };

        for filter in [" AND refseq[Filter]", ""] {
            let q = format!(
                "({}) AND ({}){} NOT mitochondri*[Title] NOT pseudo*[Title]",
                org_clause, gene_clause, filter
            );
            let es_url = format!(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=protein&retmode=json&retmax=12&tool=bio-suite-supervisor&email=labs@crvscience.com&term={}",
                url_encode_sm(&q)
            );
            let Some(es_txt) = supermatrix_entrez_get_retry(&es_url) else {
                continue;
            };
            let Ok(es_js) = serde_json::from_str::<serde_json::Value>(&es_txt) else {
                continue;
            };
            let ids: Vec<String> = es_js
                .get("esearchresult")
                .and_then(|e| e.get("idlist"))
                .and_then(|a| a.as_array())
                .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default();
            if ids.is_empty() {
                continue;
            }
            let ef_url = format!(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=protein&id={}&rettype=fasta&retmode=text&tool=bio-suite-supervisor&email=labs@crvscience.com",
                url_encode_sm(&ids.join(","))
            );
            let Some(fa_txt) = supermatrix_entrez_get_retry(&ef_url) else {
                continue;
            };
            let mut cur_hdr = String::new();
            let mut cur_seq = String::new();
            let mut entries = Vec::new();
            for line in fa_txt.lines() {
                if line.starts_with('>') {
                    if !cur_hdr.is_empty() && !cur_seq.is_empty() {
                        entries.push((cur_hdr.clone(), cur_seq.clone()));
                    }
                    cur_hdr = line.to_string();
                    cur_seq.clear();
                } else {
                    cur_seq.push_str(line.trim());
                }
            }
            if !cur_hdr.is_empty() && !cur_seq.is_empty() {
                entries.push((cur_hdr, cur_seq));
            }
            let min_aa = (ld.min_bp / 3).max(50);
            let max_aa = (ld.max_bp.max(8000) / 3).max(min_aa + 200);
            for (hdr, seq) in entries {
                let low = hdr.to_ascii_lowercase();
                if (low.contains("-like") || low.contains("low quality protein"))
                    && best.contains_key(&ld.canonical)
                {
                    continue;
                }
                if low.contains("partial") && seq.len() < min_aa {
                    continue;
                }
                if seq.len() < min_aa || seq.len() > max_aa {
                    continue;
                }
                let acc = hdr
                    .trim_start_matches('>')
                    .split_whitespace()
                    .next()
                    .unwrap_or("PROT")
                    .to_string();
                let is_ref = acc.starts_with("NP_") || acc.starts_with("XP_");
                let is_clean = !low.contains("low quality protein") && !low.contains("-like");
                if is_non_canonical_splice_isoform(&hdr) && best.contains_key(&ld.canonical) {
                    continue;
                }
                let replace = best
                    .get(&ld.canonical)
                    .map(|(pr, pe)| {
                        let pe_clean = !pe.species.contains("LOW_QUAL");
                        if is_ref != *pr {
                            is_ref
                        } else if is_clean != pe_clean {
                            is_clean
                        } else {
                            seq.len() > pe.aa_seq.len()
                        }
                    })
                    .unwrap_or(true);
                if replace {
                    best.insert(
                        ld.canonical.clone(),
                        (
                            is_ref,
                            RefProteinEntry {
                                locus: ld.canonical.clone(),
                                accession: acc,
                                species: ref_species.to_string(),
                                aa_seq: seq,
                            },
                        ),
                    );
                }
            }
            if best.contains_key(&ld.canonical) {
                break;
            }
        }
    }

    for ld in loci {
        if let Some((_, entry)) = best.remove(&ld.canonical) {
            out.push(entry);
        }
    }
    out
}

fn parse_ref_proteins_faa(path: &Path) -> Result<Vec<RefProteinEntry>, String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("Read {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    let mut cur_hdr = String::new();
    let mut cur_seq = String::new();
    let push_one = |hdr: &str, seq: &str, out: &mut Vec<RefProteinEntry>| {
        if hdr.is_empty() || seq.is_empty() {
            return;
        }
        let first_tok = hdr.trim_start_matches('>').split_whitespace().next().unwrap_or("LOCUS");
        let mut parts = first_tok.split('|');
        let p0 = parts.next().unwrap_or("LOCUS").to_string();
        let p1 = parts.next().unwrap_or(first_tok).to_string();
        out.push(RefProteinEntry {
            locus: p0,
            accession: p1,
            species: "Reference".to_string(),
            aa_seq: seq.to_ascii_uppercase(),
        });
    };
    for line in txt.lines() {
        let tr = line.trim();
        if tr.starts_with('>') {
            push_one(&cur_hdr, &cur_seq, &mut out);
            cur_hdr = tr.to_string();
            cur_seq.clear();
        } else {
            cur_seq.push_str(tr);
        }
    }
    push_one(&cur_hdr, &cur_seq, &mut out);
    Ok(out)
}

pub fn extract_missing_loci_from_genome_assembly(
    safe_k: &str,
    slot: &StudySlotSpec,
    missing_loci: &[&DeclarativeLocusDef],
    ref_proteins: &[RefProteinEntry],
    cache_dir: &Path,
    cfg: &CdsExtractionConfig,
) -> Vec<ExtractedCdsHit> {
    if missing_loci.is_empty() || ref_proteins.is_empty() {
        return Vec::new();
    }
    let gcds_dir = cache_dir.join("genome_cds");
    let _ = fs::create_dir_all(&gcds_dir);
    let cache_path = gcds_dir.join(format!("{}_v1.json", safe_k));

    let wanted: HashSet<&str> = missing_loci.iter().map(|l| l.canonical.as_str()).collect();
    let mut cached_hits: Vec<ExtractedCdsHit> = fs::read_to_string(&cache_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Vec<ExtractedCdsHit>>(&raw).ok())
        .unwrap_or_default();
    let cached_loci: HashSet<String> = cached_hits.iter().map(|h| h.locus.clone()).collect();
    let attempted_path = gcds_dir.join(format!("{}_attempted_v1.json", safe_k));
    let mut attempted_loci: HashSet<String> = fs::read_to_string(&attempted_path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Vec<String>>(&raw).ok())
        .map(|v| v.into_iter().collect())
        .unwrap_or_default();
    for c in &cached_loci {
        attempted_loci.insert(c.clone());
    }
    if wanted.iter().all(|w| attempted_loci.contains(*w)) {
        return cached_hits
            .into_iter()
            .filter(|h| wanted.contains(h.locus.as_str()))
            .collect();
    }

    let missing_subset: Vec<RefProteinEntry> = ref_proteins
        .iter()
        .filter(|r| wanted.contains(r.locus.as_str()) && !attempted_loci.contains(&r.locus))
        .cloned()
        .collect();
    if missing_subset.is_empty() {
        return cached_hits
            .into_iter()
            .filter(|h| wanted.contains(h.locus.as_str()))
            .collect();
    }

    let (asm_acc, _sp_name, https_base) = match slot.genome_accession.as_deref().filter(|s| !s.is_empty()) {
        Some(acc) => match resolve_assembly_ftp_base(acc, true) {
            Ok(v) => v,
            Err(_) => return cached_hits,
        },
        None => match resolve_assembly_ftp_base(&slot.species, false) {
            Ok(v) => v,
            Err(_) => return cached_hits,
        },
    };
    let asm_dir = https_base.rsplit('/').next().unwrap_or(&asm_acc);
    let work_dir = gcds_dir.join(format!("tmp_{}", safe_k));
    let _ = fs::create_dir_all(&work_dir);
    let mut guard = TempCleanupGuard::new(!cfg.keep_raw_genomes);

    let cds_url = format!("{}/{}_cds_from_genomic.fna.gz", https_base, asm_dir);
    let mut newly_extracted = Vec::new();
    let mut remaining_refs = missing_subset.clone();

    if http_head_exists(&cds_url) {
        let cds_gz = work_dir.join(format!("{}_cds_from_genomic.fna.gz", asm_acc));
        guard.track(cds_gz.clone());
        if download_file_streaming(&cds_url, &cds_gz).is_ok() {
            let fp_res = match cfg.seeder_mode {
                crate::runie_blastx::CdsSeederMode::Native => {
                    let mut ref_map_mem: HashMap<String, RefProteinEntry> = HashMap::new();
                    for (idx, r) in remaining_refs.iter().enumerate() {
                        if r.aa_seq.len() >= 40 {
                            ref_map_mem.insert(format!("{}|{}|R{}", r.locus, r.accession, idx), r.clone());
                        }
                    }
                    crate::runie_blastx::search_cds_fastpath_native(&cds_gz, &asm_acc, &ref_map_mem, cfg)
                }
                crate::runie_blastx::CdsSeederMode::Diamond => {
                    let diamond_exe = match locate_diamond_exe() {
                        Ok(p) => p,
                        Err(_) => return cached_hits,
                    };
                    let ref_faa = work_dir.join(format!("{}_fp_refs.faa", asm_acc));
                    let dmnd_db = work_dir.join(format!("{}_fp_refs.dmnd", asm_acc));
                    guard.track(ref_faa.clone());
                    guard.track(dmnd_db.clone());
                    match write_ref_proteins_fasta(&remaining_refs, &ref_faa) {
                        Ok(ref_map) => match build_diamond_db(&diamond_exe, &ref_faa, &dmnd_db) {
                            Ok(()) => run_cds_fastpath(
                                &diamond_exe,
                                &dmnd_db,
                                &cds_gz,
                                &asm_acc,
                                &ref_map,
                                &work_dir,
                                cfg,
                                &mut guard,
                            ),
                            Err(e) => Err(e),
                        },
                        Err(e) => Err(e),
                    }
                }
            };
            if let Ok(fp_hits) = fp_res {
                let got: HashSet<String> = fp_hits.iter().map(|h| h.locus.clone()).collect();
                newly_extracted.extend(fp_hits);
                remaining_refs.retain(|r| !got.contains(&r.locus));
            }
        }
    }

    if !remaining_refs.is_empty() {
        let gen_url = format!("{}/{}_genomic.fna.gz", https_base, asm_dir);
        let gen_gz = work_dir.join(format!("{}_genomic.fna.gz", asm_acc));
        guard.track(gen_gz.clone());
        if download_file_streaming(&gen_url, &gen_gz).is_ok() {
            if let Ok(gen_hits) = extract_loci_from_assembly_source(
                &gen_gz,
                &asm_acc,
                &remaining_refs,
                &work_dir,
                cfg,
                &mut guard,
            ) {
                newly_extracted.extend(gen_hits);
            }
        }
    }

    drop(guard);
    if !cfg.keep_raw_genomes {
        let _ = fs::remove_dir_all(&work_dir);
    }

    for h in newly_extracted {
        if !cached_hits.iter().any(|c| c.locus == h.locus) {
            cached_hits.push(h);
        }
    }
    for r in &missing_subset {
        attempted_loci.insert(r.locus.clone());
    }
    let mut attempted_vec: Vec<String> = attempted_loci.into_iter().collect();
    attempted_vec.sort();
    if let Ok(att_js) = serde_json::to_string(&attempted_vec) {
        let _ = fs::write(&attempted_path, att_js);
    }
    if !cached_hits.is_empty() {
        if let Ok(js) = serde_json::to_string(&cached_hits) {
            let _ = fs::write(&cache_path, js);
        }
    }
    eprintln!(
        "  [Genome CDS Extractor] {} ({} / {}) -> {} loci extracted",
        slot.tip_code,
        abbreviate_binomial_for_cli_log(&slot.species),
        asm_acc,
        cached_hits.iter().filter(|h| wanted.contains(h.locus.as_str())).count()
    );
    cached_hits
        .into_iter()
        .filter(|h| wanted.contains(h.locus.as_str()))
        .collect()
}

/// Supervisor helper: builds reference protein anchors from already-fetched verified nuclear slots
/// (plus optional Entrez `reference_protein_species` lookup), then rescues missing nuclear loci
/// from `GCA_*` / `GCF_*` assemblies for every incomplete `StudySlotSpec`.
pub fn rescue_missing_nuclear_panel_from_genomes(
    slots: &[StudySlotSpec],
    locus_defs: &[DeclarativeLocusDef],
    reference_protein_species: Option<&str>,
    by_sp_loc: &mut HashMap<(String, String), (String, String)>,
    by_genus_loc: &mut HashMap<(String, String), (String, String, String)>,
    cache_dir: &Path,
    keep_raw_genomes: bool,
) {
    let nuc_coding: Vec<DeclarativeLocusDef> = locus_defs
        .iter()
        .filter(|ld| ld.is_nuclear && ld.is_protein_coding)
        .cloned()
        .collect();
    if nuc_coding.is_empty() {
        return;
    }

    let mut refs: Vec<RefProteinEntry> = Vec::new();
    let mut covered_loci: HashSet<String> = HashSet::new();
    for ld in &nuc_coding {
        let mut candidates: Vec<(usize, String, String, String)> = Vec::new();
        for slot in slots {
            let tk = format!("__tip__:{}", slot.tip_code);
            if let Some((acc, seq)) = by_sp_loc.get(&(tk, ld.canonical.clone())) {
                let aa = translate_dna(seq, 1);
                if aa.len() >= (ld.min_bp / 3).max(40) && !aa.trim_end_matches('*').contains('*') {
                    candidates.push((aa.len(), acc.clone(), slot.species.clone(), aa));
                }
            }
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0));
        let mut seen_sp = HashSet::new();
        for (_, acc, sp, aa) in candidates {
            if seen_sp.insert(sp.clone()) {
                refs.push(RefProteinEntry {
                    locus: ld.canonical.clone(),
                    accession: acc,
                    species: sp,
                    aa_seq: aa,
                });
                covered_loci.insert(ld.canonical.clone());
                if seen_sp.len() >= 3 {
                    break;
                }
            }
        }
    }

    if let Some(ref_sp) = reference_protein_species.filter(|s| !s.trim().is_empty()) {
        let still_missing: Vec<DeclarativeLocusDef> = nuc_coding
            .iter()
            .filter(|ld| !covered_loci.contains(&ld.canonical))
            .cloned()
            .collect();
        if !still_missing.is_empty() {
            refs.extend(fetch_entrez_ref_proteins_for_loci(ref_sp, &still_missing));
        }
    }
    if refs.is_empty() {
        return;
    }

    let cfg = CdsExtractionConfig {
        keep_raw_genomes,
        ..Default::default()
    };

    let rescue_slots: Vec<&StudySlotSpec> = slots
        .iter()
        .filter(|slot| {
            let tk = format!("__tip__:{}", slot.tip_code);
            nuc_coding
                .iter()
                .any(|ld| !by_sp_loc.contains_key(&(tk.clone(), ld.canonical.clone())))
        })
        .collect();
    if rescue_slots.is_empty() {
        return;
    }
    let mut gbar = crate::progress_util::ProgressBar::new(
        "Stage 1B Genome CDS Rescue",
        rescue_slots.len(),
    );
    gbar.start(&format!(
        "{} assemblies needing nuclear CDS rescue ({} target loci)",
        rescue_slots.len(),
        nuc_coding.len()
    ));
    let mut total_rescued_loci = 0usize;

    for slot in rescue_slots {
        let tk = format!("__tip__:{}", slot.tip_code);
        let sp_k = norm_species_key(&slot.species);
        let missing_loci: Vec<&DeclarativeLocusDef> = nuc_coding
            .iter()
            .filter(|ld| !by_sp_loc.contains_key(&(tk.clone(), ld.canonical.clone())))
            .collect();
        if missing_loci.is_empty() {
            gbar.inc(&format!("{} (already complete)", slot.species));
            continue;
        }
        let acc_lbl = slot.genome_accession.as_deref().unwrap_or("auto");
        let hits = extract_missing_loci_from_genome_assembly(
            &slot.tip_code.replace(':', "_").to_ascii_lowercase(),
            slot,
            &missing_loci,
            &refs,
            cache_dir,
            &cfg,
        );
        let n_hits = hits.len();
        total_rescued_loci += n_hits;
        let genus_low = sp_k.split_whitespace().next().unwrap_or("").to_string();
        for h in hits {
            let acc = format!("{}:{}", h.assembly_accession, h.contig_id);
            by_sp_loc.insert((tk.clone(), h.locus.clone()), (acc.clone(), h.cds_seq.clone()));
            by_sp_loc.insert((sp_k.clone(), h.locus.clone()), (acc.clone(), h.cds_seq.clone()));
            for alt_sp in &slot.synonyms {
                by_sp_loc.insert(
                    (norm_species_key(alt_sp), h.locus.clone()),
                    (acc.clone(), h.cds_seq.clone()),
                );
            }
            if !genus_low.is_empty() {
                let rep = by_genus_loc
                    .get(&(genus_low.clone(), h.locus.clone()))
                    .map(|(_, _, old_s)| old_s.len() < h.cds_seq.len())
                    .unwrap_or(true);
                if rep {
                    by_genus_loc.insert(
                        (genus_low.clone(), h.locus),
                        (acc, slot.species.clone(), h.cds_seq),
                    );
                }
            }
        }
        gbar.inc(&format!(
            "{} [{}]: +{}/{} loci",
            slot.species,
            acc_lbl,
            n_hits,
            missing_loci.len()
        ));
    }
    gbar.finish(&format!("rescued {} locus CDS sequences", total_rescued_loci));
}

pub fn run_extract_cds_cli(
    assembly_arg: &str,
    ref_proteins_path: Option<&Path>,
    ref_species: Option<&str>,
    loci_csv: Option<&str>,
    cache_dir: &Path,
    cfg: &CdsExtractionConfig,
) -> Result<GenomeExtractionReport, String> {
    let t0 = Instant::now();
    let local_path = Path::new(assembly_arg);
    let is_local = local_path.exists();

    let (asm_acc, sp_name, https_base_opt) = if is_local {
        let lbl = local_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("LOCAL_ASM")
            .trim_end_matches(".fna")
            .to_string();
        (lbl, "Local FASTA".to_string(), None)
    } else {
        let is_acc = assembly_arg.starts_with("GCA_") || assembly_arg.starts_with("GCF_");
        let (acc, sp, base) = resolve_assembly_ftp_base(assembly_arg, is_acc)?;
        (acc, sp, Some(base))
    };

    let ref_entries: Vec<RefProteinEntry> = if let Some(rp) = ref_proteins_path {
        parse_ref_proteins_faa(rp)?
    } else {
        let sp = ref_species.ok_or_else(|| {
            "Specify either --ref-proteins <path.faa> or --ref-species <Species>".to_string()
        })?;
        let symbols: Vec<&str> = loci_csv
            .unwrap_or("EF1a,EF2,LWO,HSP70,HSP90,ACTB,TUBA,RPB1,ATP1A,AK")
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        let defs: Vec<DeclarativeLocusDef> = symbols
            .into_iter()
            .map(|sym| DeclarativeLocusDef {
                canonical: sym.to_string(),
                display_name: sym.to_string(),
                is_protein_coding: true,
                is_nuclear: true,
                min_bp: cfg.min_cds_bp,
                max_bp: 8000,
                min_taxa: 4,
                min_aa: 60,
                min_aa_identity: None,
                min_dayhoff6_sim: None,
                protein_entrez_query: None,
                functional_class: None,
                skip_genome_cds: false,
                strict_max_bp: false,
            })
            .collect();
        fetch_entrez_ref_proteins_for_loci(sp, &defs)
    };
    if ref_entries.is_empty() {
        return Err("No reference proteins available for extraction".to_string());
    }
    let total_loci_requested = ref_entries
        .iter()
        .map(|r| r.locus.as_str())
        .collect::<HashSet<_>>()
        .len();

    let work_dir = cache_dir.join("genome_cds").join(format!("cli_{}", asm_acc));
    fs::create_dir_all(&work_dir).map_err(|e| e.to_string())?;
    let mut guard = TempCleanupGuard::new(!cfg.keep_raw_genomes);

    let mut remaining_refs = ref_entries.clone();
    let mut hits: Vec<ExtractedCdsHit> = Vec::new();

    if is_local {
        hits = extract_loci_from_assembly_source(
            local_path,
            &asm_acc,
            &remaining_refs,
            &work_dir,
            cfg,
            &mut guard,
        )?;
    } else if let Some(https_base) = https_base_opt {
        let asm_dir = https_base.rsplit('/').next().unwrap_or(&asm_acc);
        let cds_url = format!("{}/{}_cds_from_genomic.fna.gz", https_base, asm_dir);
        if http_head_exists(&cds_url) {
            let cds_gz = work_dir.join(format!("{}_cds_from_genomic.fna.gz", asm_acc));
            guard.track(cds_gz.clone());
            download_file_streaming(&cds_url, &cds_gz)?;
            let fp_hits = match cfg.seeder_mode {
                crate::runie_blastx::CdsSeederMode::Native => {
                    let mut ref_map_mem: HashMap<String, RefProteinEntry> = HashMap::new();
                    for (idx, r) in remaining_refs.iter().enumerate() {
                        if r.aa_seq.len() >= 40 {
                            ref_map_mem.insert(format!("{}|{}|R{}", r.locus, r.accession, idx), r.clone());
                        }
                    }
                    crate::runie_blastx::search_cds_fastpath_native(&cds_gz, &asm_acc, &ref_map_mem, cfg)?
                }
                crate::runie_blastx::CdsSeederMode::Diamond => {
                    let diamond_exe = locate_diamond_exe()?;
                    let ref_faa = work_dir.join(format!("{}_fp_refs.faa", asm_acc));
                    let dmnd_db = work_dir.join(format!("{}_fp_refs.dmnd", asm_acc));
                    guard.track(ref_faa.clone());
                    guard.track(dmnd_db.clone());
                    let ref_map = write_ref_proteins_fasta(&remaining_refs, &ref_faa)?;
                    build_diamond_db(&diamond_exe, &ref_faa, &dmnd_db)?;
                    run_cds_fastpath(
                        &diamond_exe,
                        &dmnd_db,
                        &cds_gz,
                        &asm_acc,
                        &ref_map,
                        &work_dir,
                        cfg,
                        &mut guard,
                    )?
                }
            };
            let got: HashSet<String> = fp_hits.iter().map(|h| h.locus.clone()).collect();
            hits.extend(fp_hits);
            remaining_refs.retain(|r| !got.contains(&r.locus));
        }
        if !remaining_refs.is_empty() {
            let gen_url = format!("{}/{}_genomic.fna.gz", https_base, asm_dir);
            let gen_gz = work_dir.join(format!("{}_genomic.fna.gz", asm_acc));
            guard.track(gen_gz.clone());
            download_file_streaming(&gen_url, &gen_gz)?;
            let gen_hits = extract_loci_from_assembly_source(
                &gen_gz,
                &asm_acc,
                &remaining_refs,
                &work_dir,
                cfg,
                &mut guard,
            )?;
            hits.extend(gen_hits);
        }
    }

    drop(guard);
    if !cfg.keep_raw_genomes {
        let _ = fs::remove_dir_all(&work_dir);
    }

    hits.sort_by(|a, b| a.locus.cmp(&b.locus));
    Ok(GenomeExtractionReport {
        assembly_accession: asm_acc,
        species: sp_name,
        total_loci_requested,
        extracted_loci: hits.len(),
        elapsed_ms: t0.elapsed().as_millis(),
        hits,
        rescued_mitogenome: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_hsp(
        locus: &str,
        g_start: usize,
        g_end: usize,
        p_start: usize,
        p_end: usize,
        strand_plus: bool,
        bitscore: f64,
        ref_len: usize,
    ) -> DiamondHsp {
        DiamondHsp {
            chunk_id: "C0|0".to_string(),
            contig_idx: 0,
            contig_name: "CONTIG_UNIT".to_string(),
            chunk_offset: 0,
            locus: locus.to_string(),
            ref_id: format!("{}|REF", locus),
            pident: 85.0,
            align_len: p_end.saturating_sub(p_start) + 1,
            g_start,
            g_end,
            strand_plus,
            p_start,
            p_end,
            evalue: 1e-20,
            bitscore,
            ref_len,
        }
    }

    fn synth_cds(n_codons: usize, seed: u64) -> String {
        const POOL: [&str; 28] = [
            "GCT", "GCC", "GGT", "GGC", "ATT", "ATC", "CTT", "CTG", "GTT", "GTG", "ACT", "ACC",
            "TCT", "AGT", "AAA", "AAG", "GAA", "GAG", "GAT", "GAC", "AAT", "AAC", "CAA", "CAG",
            "TAT", "TAC", "TTC", "CGT",
        ];
        let mut s = String::with_capacity(n_codons * 3);
        s.push_str("ATG");
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        for _ in 1..n_codons {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            s.push_str(POOL[(x as usize) % POOL.len()]);
        }
        s
    }

    #[test]
    fn test_blosum62_lut_and_exact_gotoh_giant_rpb1_scale() {
        assert_eq!(blosum62(b'W', b'W'), 11);
        assert_eq!(blosum62(b'w', b'W'), 11);
        assert_eq!(blosum62(b'A', b'R'), -1);
        assert_eq!(blosum62(b'X', b'A'), -1);
        assert_eq!(blosum62(b'*', b'*'), 1);

        // Build a 1,970-aa RPB1-scale protein (m * n = 3,880,900 > old 3.5M cap)
        const ALPH: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
        let mut ref_aa = String::with_capacity(1970);
        let mut x = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..1970 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ref_aa.push(ALPH[(x as usize) % ALPH.len()] as char);
        }

        // Introduce 10 two-aa deletions (11 diagonals) and ~30% substitutions (~70% AA id)
        let mut query_aa = String::with_capacity(1950);
        let rb = ref_aa.as_bytes();
        for (i, &c) in rb.iter().enumerate() {
            if i > 50 && i < 1850 && i % 180 < 2 {
                continue;
            }
            if i % 10 == 0 || i % 10 == 3 || i % 10 == 7 {
                let alt = ALPH[((c as usize) + 5) % ALPH.len()];
                query_aa.push(alt as char);
            } else {
                query_aa.push(c as char);
            }
        }
        let (aa_id, ref_cov) = compute_aa_identity_and_coverage(&query_aa, &ref_aa);
        assert!(
            ref_cov > 0.90,
            "RPB1-scale exact Gotoh must yield high ref coverage across 11 diagonals, got {}",
            ref_cov
        );
        assert!(
            (0.60..=0.76).contains(&aa_id),
            "Expected ~0.69 AA identity on RPB1-scale test, got {}",
            aa_id
        );
    }

    #[test]
    fn test_adaptive_splice_window_distant_exon_boundary() {
        let true_cds = synth_cds(160, 42);
        let ref_aa = translate_dna(&true_cds, 1);
        let e1 = &true_cds[0..240];
        let e2 = &true_cds[240..480];
        let intron = "GTTTCTCTCTTTCTCTCTTTCTCTCTTTCTCTCTTTCTCTCTTTCTCTCTTTCTCTCTCTAG";
        let pad = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC";
        let contig = format!("{}{}{}{}TAA{}", pad, e1, intron, e2, pad);
        let e1_s = pad.len();
        let e1_e = e1_s + e1.len();
        let e2_s = e1_e + intron.len();
        let e2_e = e2_s + e2.len();

        // Trim HSPs 84 bp (28 aa) short of the true GT..AG intron on BOTH sides (exceeds old ±60 bp window)
        let hsps = vec![
            mk_hsp("DIST_SPL", e1_s, e1_e - 84, 1, 52, true, 140.0, 160),
            mk_hsp("DIST_SPL", e2_s + 84, e2_e, 109, 160, true, 140.0, 160),
        ];
        let cfg = CdsExtractionConfig::default();
        let hit = chain_exons_and_extract_cds(&contig, &hsps, &ref_aa, &cfg)
            .expect("Adaptive splice window must recover GT..AG boundary 84 bp from HSP edge");
        assert_eq!(hit.exon_count, 2);
        assert_eq!(hit.splice_motifs, vec!["GT..AG"]);
        assert_eq!(hit.cds_seq, true_cds);
        assert!(!translate_dna(&hit.cds_seq, 1).contains('*'));
    }

    #[test]
    fn test_same_exon_divergent_loop_and_skipped_exon_bridge() {
        // 1. Same exon with 180 bp (60 aa) stop-free divergent loop gap between HSPs
        let loop_cds = synth_cds(200, 777);
        let loop_ref = translate_dna(&loop_cds, 1);
        let pad = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC";
        let contig_loop = format!("{}{}TAA{}", pad, loop_cds, pad);
        let cs = pad.len();
        let hsps_loop = vec![
            mk_hsp("LOOP_EX", cs, cs + 210, 1, 70, true, 160.0, 200),
            // 180 bp gap matching 60 aa protein gap exactly (old limit was 150 bp)
            mk_hsp("LOOP_EX", cs + 390, cs + 600, 131, 200, true, 160.0, 200),
        ];
        let cfg = CdsExtractionConfig::default();
        let hit_loop = chain_exons_and_extract_cds(&contig_loop, &hsps_loop, &loop_ref, &cfg)
            .expect("Same-exon 180 bp divergent loop must bridge cleanly");
        assert_eq!(hit_loop.exon_count, 1, "Must not fabricate a fake intron inside a stop-free ORF");
        assert_eq!(hit_loop.cds_seq, loop_cds);
        assert!(!translate_dna(&hit_loop.cds_seq, 1).contains('*'));

        // 2. Large vertebrate locus with 75 kb gap across a skipped 30-aa exon (max_intron_bp = 60,000)
        let big_cds = synth_cds(240, 888);
        let big_ref = translate_dna(&big_cds, 1);
        let ex1 = &big_cds[0..300];   // 100 aa
        let ex3 = &big_cds[390..720]; // 110 aa (skipping 30 aa exon 2)
        let huge_intron = format!("GT{}AG", "T".repeat(75_000));
        let contig_big = format!("{}{}{}{}TAA{}", pad, ex1, huge_intron, ex3, pad);
        let b_ex1_s = pad.len();
        let b_ex1_e = b_ex1_s + ex1.len();
        let b_ex3_s = b_ex1_e + huge_intron.len();
        let b_ex3_e = b_ex3_s + ex3.len();
        let hsps_big = vec![
            mk_hsp("RPB1_SKIP", b_ex1_s, b_ex1_e, 1, 100, true, 220.0, 240),
            mk_hsp("RPB1_SKIP", b_ex3_s, b_ex3_e, 131, 240, true, 240.0, 240),
        ];
        let hit_big = chain_exons_and_extract_cds(&contig_big, &hsps_big, &big_ref, &cfg)
            .expect("Skipped-exon bridge must link flanking exons across 75 kb when p_gap > 15 aa");
        assert_eq!(hit_big.exon_count, 2);
        assert!(hit_big.ref_coverage >= 0.85);
        assert!(!translate_dna(&hit_big.cds_seq, 1).contains('*'));
    }

    #[test]
    fn test_surgical_peel_budget_and_strict_stop_rejection() {
        let true_cds = synth_cds(180, 999);
        let ref_aa = translate_dna(&true_cds, 1);
        let pad = "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC";
        let intron = "GTAAGTCTTCGTTCCTTCTGATCACTCTCTGTTGCACTCTGATTGTTCTCTGCAG";
        let mut contig = String::from(pad);
        let mut decoy_hsps = Vec::new();
        // Insert 8 noisy stop-bearing decoy exons (exceeds old peel budget of 6)
        for i in 0..8usize {
            let start = contig.len();
            let mut seg = true_cds[i * 30..(i + 1) * 30].to_string();
            seg.replace_range(12..15, "TAA");
            contig.push_str(&seg);
            contig.push_str("CCCCCCCCC");
            decoy_hsps.push(mk_hsp(
                "PEEL_TEST",
                start,
                start + 30,
                i * 10 + 1,
                (i + 1) * 10,
                true,
                38.0 + i as f64,
                180,
            ));
        }
        let ex1_s = contig.len();
        contig.push_str(&true_cds[0..270]);
        let ex1_e = contig.len();
        contig.push_str(intron);
        let ex2_s = contig.len();
        contig.push_str(&true_cds[270..]);
        let ex2_e = contig.len();
        contig.push_str("TAA");
        contig.push_str(pad);

        let mut all_hsps = decoy_hsps;
        all_hsps.push(mk_hsp("PEEL_TEST", ex1_s, ex1_e, 1, 90, true, 190.0, 180));
        all_hsps.push(mk_hsp("PEEL_TEST", ex2_s, ex2_e, 91, 180, true, 190.0, 180));

        let cfg = CdsExtractionConfig::default();
        let hit = chain_exons_and_extract_cds(&contig, &all_hsps, &ref_aa, &cfg)
            .expect("Surgical peeling must remove 8 stop-bearing decoys and rescue intact exons");
        assert_eq!(hit.cds_seq, true_cds);
        assert!(!translate_dna(&hit.cds_seq, 1).contains('*'));

        // Strict rejection: when the sole locus contains an internal stop, must return None
        let mut bad_cds = true_cds.clone();
        bad_cds.replace_range(240..243, "TAG");
        let bad_contig = format!("{}{}TAA{}", pad, bad_cds, pad);
        let bad_hsps = vec![mk_hsp(
            "BAD_STOP",
            pad.len(),
            pad.len() + bad_cds.len(),
            1,
            180,
            true,
            400.0,
            180,
        )];
        assert!(
            chain_exons_and_extract_cds(&bad_contig, &bad_hsps, &ref_aa, &cfg).is_none(),
            "Must strictly reject stop-bearing CDS with zero false positives"
        );
    }

    #[test]
    fn test_terminal_window_aa_identity_detects_corrupted_ends() {
        let ref_aa = "MPPKKVQPLRSTGAVLFYEDCNQIHWMPPKKVQPLRSTGAVLFYEDCNQIHW";
        let mut q = ref_aa.as_bytes().to_vec();
        // Corrupt first 6 N-terminal residues (simulating alternative 5' splice exon)
        for (i, &b) in b"TSFSSL".iter().enumerate() {
            q[i] = b;
        }
        let q_str = String::from_utf8(q).unwrap();
        let (n_id, c_id) = terminal_window_aa_identity(&q_str, ref_aa, 10);
        assert!(n_id < 0.50, "Expected low N-terminal identity, got {}", n_id);
        assert!(c_id > 0.99, "Expected intact C-terminal identity, got {}", c_id);
    }

    #[test]
    fn test_filter_cohort_cds_outliers_rejects_partial_draft() {
        let mk_hit = |asm: &str, id: f64| ExtractedCdsHit {
            locus: "SLC26A5".to_string(),
            assembly_accession: asm.to_string(),
            contig_id: "c1".to_string(),
            strand: "+".to_string(),
            exon_count: 1,
            exon_coords: vec![(1, 300)],
            splice_motifs: Vec::new(),
            aa_identity: id,
            ref_coverage: 0.95,
            cds_bp: 300,
            cds_sha256: "abc".to_string(),
            cds_seq: String::new(),
            source_mode: "test".to_string(),
        };
        let hits = vec![
            mk_hit("GCA_1", 0.97),
            mk_hit("GCA_2", 0.96),
            mk_hit("GCA_3", 0.95),
            mk_hit("GCA_4", 0.98),
            mk_hit("GCA_OUTLIER", 0.7935),
        ];
        let (kept, rej) = filter_cohort_cds_outliers(&hits, 0.12);
        assert_eq!(kept.len(), 4);
        assert_eq!(rej.len(), 1);
        assert_eq!(rej[0].0, "GCA_OUTLIER");
    }
}

/// Computes N-terminal and C-terminal `win`-residue exact amino-acid identity fractions
/// against `ref_aa` to detect assembly-boundary truncation or alternative terminal exons.
pub fn terminal_window_aa_identity(query_aa: &str, ref_aa: &str, win: usize) -> (f64, f64) {
    let q = query_aa.as_bytes();
    let r = ref_aa.as_bytes();
    let min_len = q.len().min(r.len());
    let w = win.min(min_len);
    if w == 0 {
        return (1.0, 1.0);
    }
    let n_match = (0..w)
        .filter(|&i| q[i].to_ascii_uppercase() == r[i].to_ascii_uppercase())
        .count();
    let c_match = (0..w)
        .filter(|&i| q[q.len() - 1 - i].to_ascii_uppercase() == r[r.len() - 1 - i].to_ascii_uppercase())
        .count();
    (n_match as f64 / w as f64, c_match as f64 / w as f64)
}

/// Filters per-locus CDS extraction outliers whose `aa_identity` falls more than
/// `max_drop_below_median` below the locus cohort median (when a locus has `>= 5` hits).
/// Returns `(kept_hits, rejected_with_reason)`.
pub fn filter_cohort_cds_outliers(
    hits: &[ExtractedCdsHit],
    max_drop_below_median: f64,
) -> (Vec<ExtractedCdsHit>, Vec<(String, String)>) {
    let mut by_locus: HashMap<&str, Vec<f64>> = HashMap::new();
    for h in hits {
        by_locus
            .entry(h.locus.as_str())
            .or_default()
            .push(h.aa_identity);
    }
    let mut medians: HashMap<&str, f64> = HashMap::new();
    for (loc, mut vals) in by_locus {
        if vals.len() >= 5 {
            vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = vals.len() / 2;
            let med = if vals.len() % 2 == 0 {
                0.5 * (vals[mid - 1] + vals[mid])
            } else {
                vals[mid]
            };
            medians.insert(loc, med);
        }
    }
    let mut kept = Vec::with_capacity(hits.len());
    let mut rejected = Vec::new();
    for h in hits {
        if let Some(&med) = medians.get(h.locus.as_str()) {
            if h.aa_identity + 1e-9 < med - max_drop_below_median {
                rejected.push((
                    h.assembly_accession.clone(),
                    format!(
                        "{}: aa_identity {:.2}% < cohort median {:.2}% - {:.1}%",
                        h.locus,
                        h.aa_identity * 100.0,
                        med * 100.0,
                        max_drop_below_median * 100.0
                    ),
                ));
                continue;
            }
        }
        kept.push(h.clone());
    }
    (kept, rejected)
}
