//! Native Rust 6-Frame Translated `blastx` Engine (`bio_suite::runie_blastx`) & Head-to-Head
//! Calibration Suite vs. External `DIAMOND v2.2.8` (`--sensitive --max-hsps 0`).
//!
//! Architecture (`CdsSeederMode::Native`, default):
//! 1. Compiles a Murphy-10 reduced-alphabet 4-shape spaced-seed bitset + posting index per locus
//!    protein (`125 KB` L2-cache-resident bitset per shape, zero external database binaries).
//! 2. Streams `.fna` / `.fna.gz` assemblies directly in memory in `<= 16 MB` Rayon-parallel batches
//!    (`500 kb` windows with `25 kb` overlap) using a 64-entry codon LUT across all 6 frames.
//! 3. Performs stop-aware ungapped `BLOSUM62` X-drop extension (never bridging across in-frame `*`
//!    stop codons inside phase-0 introns), Karlin–Altschul bit-score calibration, and feeds
//!    directly into `genome_cds_extract_util::chain_exons_and_extract_cds`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bio_suite_seqnet::coding_ortholog::{
    extract_best_sense_orf_with_table, translate_cds_with_table,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::complexity::round4;
use crate::genome_cds_extract_util::{
    blosum62, compute_aa_identity_and_coverage, download_file_streaming,
    extract_loci_from_assembly_source, fetch_entrez_ref_proteins_for_loci, open_fasta_reader,
    resolve_assembly_ftp_base, reverse_complement, translate_dna, CdsExtractionConfig, DiamondHsp,
    ExtractedCdsHit, RefProteinEntry, TempCleanupGuard,
};
use crate::supermatrix_audit_util::DeclarativeLocusDef;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CdsSeederMode {
    /// Native Rust RuNIE 6-frame Murphy-10 spaced-seed + stop-aware BLOSUM62 X-drop engine
    Native,
    /// External DIAMOND v2.2.8 (`diamond.exe blastx --sensitive --max-hsps 0`)
    Diamond,
}

impl Default for CdsSeederMode {
    fn default() -> Self {
        Self::Native
    }
}

impl CdsSeederMode {
    pub fn from_cli_arg(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "diamond" | "external" | "ext" => Self::Diamond,
            _ => Self::Native,
        }
    }
}

/// Murphy-10 reduced amino-acid alphabet (`0..10`; `255` for stop `*` / `X`).
/// `{K,R}=0, {E,D,N,Q}=1, {C}=2, {G}=3, {H}=4, {I,L,V,M}=5, {F,Y,W}=6, {A}=7, {P}=8, {S,T}=9`
const fn build_murphy10_lut() -> [u8; 256] {
    let mut lut = [255u8; 256];
    let groups: [(&[u8], u8); 10] = [
        (b"KR", 0),
        (b"EDNQ", 1),
        (b"C", 2),
        (b"G", 3),
        (b"H", 4),
        (b"ILVM", 5),
        (b"FYW", 6),
        (b"A", 7),
        (b"P", 8),
        (b"ST", 9),
    ];
    let mut g = 0usize;
    while g < groups.len() {
        let (chars, code) = groups[g];
        let mut i = 0usize;
        while i < chars.len() {
            let c = chars[i];
            lut[c as usize] = code;
            lut[(c + 32) as usize] = code;
            i += 1;
        }
        g += 1;
    }
    lut
}

const MURPHY10_LUT: [u8; 256] = build_murphy10_lut();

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
fn murphy10(aa: u8) -> u8 {
    MURPHY10_LUT[aa as usize]
}

#[inline]
fn dna_base_code(b: u8) -> u8 {
    DNA_BASE_LUT[b as usize]
}

/// 64-entry codon lookup table indexed by `((b0 << 4) | (b1 << 2) | b2)`.
pub fn build_codon_table(genetic_code: u8) -> [u8; 64] {
    const BASES: [char; 4] = ['A', 'C', 'G', 'T'];
    let mut lut = [b'X'; 64];
    for b0 in 0..4usize {
        for b1 in 0..4usize {
            for b2 in 0..4usize {
                let mut cod = String::with_capacity(3);
                cod.push(BASES[b0]);
                cod.push(BASES[b1]);
                cod.push(BASES[b2]);
                let aa = translate_cds_with_table(&cod, genetic_code, 1)
                    .bytes()
                    .next()
                    .unwrap_or(b'X');
                lut[(b0 << 4) | (b1 << 2) | b2] = aa;
            }
        }
    }
    lut
}

#[inline]
fn is_low_complexity_seed(c: [u8; 6]) -> bool {
    let mut mask = 0u16;
    let mut counts = [0u8; 10];
    for &x in &c {
        let idx = x as usize;
        mask |= 1u16 << idx;
        counts[idx] += 1;
        if counts[idx] >= 4 {
            return true;
        }
    }
    mask.count_ones() <= 2
}

#[inline]
fn is_low_complexity_aa(seg: &[u8]) -> bool {
    let mut counts = [0u16; 26];
    let mut total = 0usize;
    for &b in seg {
        let u = b.to_ascii_uppercase();
        if u.is_ascii_uppercase() {
            counts[(u - b'A') as usize] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return true;
    }
    let mut distinct = 0usize;
    let mut max1 = 0usize;
    let mut max2 = 0usize;
    for &cnt in &counts {
        if cnt > 0 {
            distinct += 1;
            let c = cnt as usize;
            if c >= max1 {
                max2 = max1;
                max1 = c;
            } else if c > max2 {
                max2 = c;
            }
        }
    }
    distinct <= 3 || max1 * 100 >= total * 50 || (total >= 12 && (max1 + max2) * 100 >= total * 75)
}

const SEED_SHAPES: [[usize; 6]; 4] = [
    [0, 1, 2, 3, 4, 5],
    [0, 1, 3, 4, 6, 7],
    [0, 1, 2, 4, 6, 8],
    [0, 2, 3, 5, 7, 9],
];
const BITSET_WORDS: usize = 15_625; // 10^6 / 64

struct SeedTable {
    bitset: Vec<u64>,
    postings: HashMap<u32, Vec<(u16, u16)>>,
}

pub struct RunieBlastxIndex {
    pub refs: Vec<(String, RefProteinEntry, Vec<u8>)>,
    pub total_ref_aa: usize,
    tables: [SeedTable; 4],
}

impl RunieBlastxIndex {
    pub fn build(entries: &[(String, RefProteinEntry)]) -> Self {
        let mut refs = Vec::with_capacity(entries.len());
        let mut total_ref_aa = 0usize;
        for (sid, re) in entries {
            let aa_bytes: Vec<u8> = re
                .aa_seq
                .bytes()
                .filter(|b| b.is_ascii_alphabetic())
                .map(|b| b.to_ascii_uppercase())
                .collect();
            total_ref_aa += aa_bytes.len();
            refs.push((sid.clone(), re.clone(), aa_bytes));
        }

        let mut tables = [
            SeedTable {
                bitset: vec![0u64; BITSET_WORDS],
                postings: HashMap::new(),
            },
            SeedTable {
                bitset: vec![0u64; BITSET_WORDS],
                postings: HashMap::new(),
            },
            SeedTable {
                bitset: vec![0u64; BITSET_WORDS],
                postings: HashMap::new(),
            },
            SeedTable {
                bitset: vec![0u64; BITSET_WORDS],
                postings: HashMap::new(),
            },
        ];

        for (ridx, (_, _, aa_bytes)) in refs.iter().enumerate() {
            let red: Vec<u8> = aa_bytes.iter().map(|&b| murphy10(b)).collect();
            for (sidx, shape) in SEED_SHAPES.iter().enumerate() {
                let span = shape[5] + 1;
                if red.len() < span {
                    continue;
                }
                for pos in 0..=(red.len() - span) {
                    let c0 = red[pos + shape[0]];
                    let c1 = red[pos + shape[1]];
                    let c2 = red[pos + shape[2]];
                    let c3 = red[pos + shape[3]];
                    let c4 = red[pos + shape[4]];
                    let c5 = red[pos + shape[5]];
                    if c0 >= 10 || c1 >= 10 || c2 >= 10 || c3 >= 10 || c4 >= 10 || c5 >= 10 {
                        continue;
                    }
                    if is_low_complexity_seed([c0, c1, c2, c3, c4, c5]) {
                        continue;
                    }
                    let code = (((((c0 as u32 * 10 + c1 as u32) * 10 + c2 as u32) * 10 + c3 as u32)
                        * 10
                        + c4 as u32)
                        * 10
                        + c5 as u32) as usize;
                    tables[sidx].bitset[code >> 6] |= 1u64 << (code & 63);
                    tables[sidx]
                        .postings
                        .entry(code as u32)
                        .or_default()
                        .push((ridx as u16, pos as u16));
                }
            }
        }

        Self {
            refs,
            total_ref_aa,
            tables,
        }
    }
}

#[inline]
fn raw_to_bitscore(raw_score: i32) -> f64 {
    const LAMBDA: f64 = 0.267;
    const LN_K: f64 = -3.194_183_2; // ln(0.0410)
    ((LAMBDA * raw_score as f64) - LN_K) / std::f64::consts::LN_2
}

/// Scans one genomic DNA slice across all 6 reading frames (forward + reverse-complement) using
/// the Murphy-10 spaced-seed index and stop-aware `BLOSUM62` X-drop extension.
pub fn search_slice_native_blastx(
    contig_idx: usize,
    contig_name: &str,
    slice_offset: usize,
    slice_bytes: &[u8],
    index: &RunieBlastxIndex,
    codon_lut: &[u8; 64],
    sense_only: bool,
) -> Vec<DiamondHsp> {
    let slen = slice_bytes.len();
    if slen < 24 || index.refs.is_empty() {
        return Vec::new();
    }

    let mut base_codes: Vec<u8> = Vec::with_capacity(slen);
    base_codes.extend(slice_bytes.iter().map(|&b| dna_base_code(b)));

    let mut out = Vec::new();
    let max_frame_dirs = if sense_only { 3usize } else { 6usize };
    let db_aa_f = (index.total_ref_aa.max(1)) as f64;
    let q_aa_f = ((slen / 3).max(1)) as f64;

    let mut aa_buf: Vec<u8> = Vec::with_capacity(slen / 3 + 2);
    let mut red_buf: Vec<u8> = Vec::with_capacity(slen / 3 + 2);
    let mut visited_diag: HashMap<(u16, isize), usize> = HashMap::new();
    let mut chunk_id_cache: Option<String> = None;
    let mut contig_name_cache: Option<String> = None;

    for dir_frame in 0..max_frame_dirs {
        let strand_plus = dir_frame < 3;
        let frame = dir_frame % 3;
        if slen < frame + 24 {
            continue;
        }
        let n_codons = (slen - frame) / 3;
        aa_buf.clear();
        red_buf.clear();

        if strand_plus {
            let mut p = frame;
            for _ in 0..n_codons {
                let c0 = base_codes[p];
                let c1 = base_codes[p + 1];
                let c2 = base_codes[p + 2];
                let aa = if c0 < 4 && c1 < 4 && c2 < 4 {
                    codon_lut[((c0 as usize) << 4) | ((c1 as usize) << 2) | (c2 as usize)]
                } else {
                    b'X'
                };
                aa_buf.push(aa);
                red_buf.push(if aa == b'*' { 255 } else { murphy10(aa) });
                p += 3;
            }
        } else {
            let mut p = slen - 1 - frame;
            for _ in 0..n_codons {
                let c0 = base_codes[p];
                let c1 = base_codes[p - 1];
                let c2 = base_codes[p - 2];
                let aa = if c0 < 4 && c1 < 4 && c2 < 4 {
                    let rc0 = (3 - c0) as usize;
                    let rc1 = (3 - c1) as usize;
                    let rc2 = (3 - c2) as usize;
                    codon_lut[(rc0 << 4) | (rc1 << 2) | rc2]
                } else {
                    b'X'
                };
                aa_buf.push(aa);
                red_buf.push(if aa == b'*' { 255 } else { murphy10(aa) });
                p = p.saturating_sub(3);
            }
        }

        if aa_buf.len() < 8 {
            continue;
        }
        visited_diag.clear();

        let qlen_aa = aa_buf.len();
        for q_pos in 0..qlen_aa {
            if red_buf[q_pos] >= 10 {
                continue;
            }
            for (sidx, shape) in SEED_SHAPES.iter().enumerate() {
                if q_pos + shape[5] >= qlen_aa {
                    continue;
                }
                let c0 = red_buf[q_pos + shape[0]];
                let c1 = red_buf[q_pos + shape[1]];
                let c2 = red_buf[q_pos + shape[2]];
                let c3 = red_buf[q_pos + shape[3]];
                let c4 = red_buf[q_pos + shape[4]];
                let c5 = red_buf[q_pos + shape[5]];
                if c0 >= 10 || c1 >= 10 || c2 >= 10 || c3 >= 10 || c4 >= 10 || c5 >= 10 {
                    continue;
                }
                let code = (((((c0 as u32 * 10 + c1 as u32) * 10 + c2 as u32) * 10 + c3 as u32)
                    * 10
                    + c4 as u32)
                    * 10
                    + c5 as u32) as usize;
                let tbl = &index.tables[sidx];
                if (tbl.bitset[code >> 6] & (1u64 << (code & 63))) == 0 {
                    continue;
                }
                let Some(hits) = tbl.postings.get(&(code as u32)) else {
                    continue;
                };
                for &(ref_idx, ref_pos_u16) in hits {
                    let ref_pos = ref_pos_u16 as usize;
                    let diag = ref_pos as isize - q_pos as isize;
                    if let Some(&prev_q_end) = visited_diag.get(&(ref_idx, diag)) {
                        if q_pos < prev_q_end {
                            continue;
                        }
                    }

                    let (ref_sid, ref_entry, ref_bytes) = &index.refs[ref_idx as usize];
                    let rlen = ref_bytes.len();
                    // Verify anchor seed window score & no stop codons inside seed span
                    let span = shape[5] + 1;
                    if ref_pos + span > rlen {
                        continue;
                    }
                    let mut seed_score = 0i32;
                    let mut seed_has_stop = false;
                    for off in 0..span {
                        let qa = aa_buf[q_pos + off];
                        if qa == b'*' {
                            seed_has_stop = true;
                            break;
                        }
                        seed_score += blosum62(qa, ref_bytes[ref_pos + off]);
                    }
                    if seed_has_stop || seed_score < 9 {
                        continue;
                    }

                    // Stop-aware left & right ungapped X-drop extension from anchor midpoint
                    const X_DROP: i32 = 26;
                    let mid = 3usize.min(span - 1);
                    let mut ql = q_pos + mid;
                    let mut rl = ref_pos + mid;
                    let mut score = blosum62(aa_buf[ql], ref_bytes[rl]);
                    let mut best_left_sc = score;
                    let mut best_ql = ql;
                    let mut best_rl = rl;
                    while ql > 0 && rl > 0 {
                        let nq = ql - 1;
                        if aa_buf[nq] == b'*' {
                            break;
                        }
                        let nr = rl - 1;
                        score += blosum62(aa_buf[nq], ref_bytes[nr]);
                        if score > best_left_sc {
                            best_left_sc = score;
                            best_ql = nq;
                            best_rl = nr;
                        } else if best_left_sc - score > X_DROP {
                            break;
                        }
                        ql = nq;
                        rl = nr;
                    }

                    let mut qr = q_pos + mid;
                    let mut rr = ref_pos + mid;
                    let mut rscore = best_left_sc;
                    let mut best_total_sc = best_left_sc;
                    let mut best_qr = qr + 1;
                    let mut best_rr = rr + 1;
                    while qr + 1 < qlen_aa && rr + 1 < rlen {
                        let nq = qr + 1;
                        if aa_buf[nq] == b'*' {
                            break;
                        }
                        let nr = rr + 1;
                        rscore += blosum62(aa_buf[nq], ref_bytes[nr]);
                        if rscore > best_total_sc {
                            best_total_sc = rscore;
                            best_qr = nq + 1;
                            best_rr = nr + 1;
                        } else if best_total_sc - rscore > X_DROP {
                            break;
                        }
                        qr = nq;
                        rr = nr;
                    }

                    let raw_best_qr = best_qr;
                    // Mark diagonal coverage regardless of threshold to avoid re-extending noise
                    visited_diag
                        .entry((ref_idx, diag))
                        .and_modify(|prev| {
                            if raw_best_qr > *prev {
                                *prev = raw_best_qr;
                            }
                        })
                        .or_insert(raw_best_qr);

                    // Trim non-positive mismatch edges introduced when anchor midpoint sits on a substitution
                    while best_ql + 1 < best_qr {
                        let s = blosum62(aa_buf[best_ql], ref_bytes[best_rl]);
                        if s <= 0 {
                            best_total_sc -= s;
                            best_ql += 1;
                            best_rl += 1;
                        } else {
                            break;
                        }
                    }
                    while best_qr > best_ql + 1 {
                        let s = blosum62(aa_buf[best_qr - 1], ref_bytes[best_rr - 1]);
                        if s <= 0 {
                            best_total_sc -= s;
                            best_qr -= 1;
                            best_rr -= 1;
                        } else {
                            break;
                        }
                    }

                    let align_len = best_qr.saturating_sub(best_ql);
                    if align_len < 8 || best_total_sc <= 0 {
                        continue;
                    }
                    let exact_matches = (0..align_len)
                        .filter(|&k| aa_buf[best_ql + k] == ref_bytes[best_rl + k])
                        .count();
                    let pident = (exact_matches as f64 / align_len as f64) * 100.0;
                    let bits = raw_to_bitscore(best_total_sc);
                    let keep_short_exact = align_len >= 8 && pident >= 75.0 && bits >= 20.0;
                    let keep_divergent_exon = align_len >= 12 && pident >= 50.0 && bits >= 23.0;
                    if bits < 26.0 && !keep_short_exact && !keep_divergent_exon {
                        continue;
                    }
                    if is_low_complexity_aa(&aa_buf[best_ql..best_qr]) {
                        continue;
                    }
                    let evalue = db_aa_f * q_aa_f * 2.0f64.powf(-bits);

                    let (g_start, g_end) = if strand_plus {
                        (
                            slice_offset + frame + best_ql * 3,
                            slice_offset + frame + best_qr * 3,
                        )
                    } else {
                        (
                            slice_offset + slen - frame - best_qr * 3,
                            slice_offset + slen - frame - best_ql * 3,
                        )
                    };
                    if g_end <= g_start {
                        continue;
                    }

                    let chunk_id = chunk_id_cache
                        .get_or_insert_with(|| format!("C{}|{}", contig_idx, slice_offset))
                        .clone();
                    let cname_owned = contig_name_cache
                        .get_or_insert_with(|| contig_name.to_string())
                        .clone();

                    out.push(DiamondHsp {
                        chunk_id,
                        contig_idx,
                        contig_name: cname_owned,
                        chunk_offset: slice_offset,
                        locus: ref_entry.locus.clone(),
                        ref_id: ref_sid.clone(),
                        pident,
                        align_len,
                        g_start,
                        g_end,
                        strand_plus,
                        p_start: best_rl + 1,
                        p_end: best_rr,
                        evalue,
                        bitscore: (bits * 10.0).round() / 10.0,
                        ref_len: rlen,
                    });
                }
            }
        }
    }

    out
}

/// Streams a `.fna`/`.fna.gz` whole-genome assembly directly in `<= 16 MB` Rayon-parallel batches
/// without writing chunk files to disk, returning `(contigs_meta, deduped_hsps)`.
pub fn search_fna_gz_native_blastx(
    fna_path: &Path,
    ref_map: &HashMap<String, RefProteinEntry>,
    genetic_code: u8,
) -> Result<(Vec<(String, usize)>, Vec<DiamondHsp>), String> {
    let mut ordered_refs: Vec<(String, RefProteinEntry)> =
        ref_map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    ordered_refs.sort_by(|a, b| a.0.cmp(&b.0));
    let index = RunieBlastxIndex::build(&ordered_refs);
    let codon_lut = build_codon_table(genetic_code);

    const WINDOW_BP: usize = 500_000;
    const OVERLAP_BP: usize = 25_000;
    const BATCH_MAX_BYTES: usize = 16 * 1024 * 1024;

    struct SliceJob {
        cidx: usize,
        cname: String,
        offset: usize,
        dna: Vec<u8>,
    }

    let flush_batch = |batch: &mut Vec<SliceJob>, all_hsps: &mut Vec<DiamondHsp>| {
        if batch.is_empty() {
            return;
        }
        let batch_hits: Vec<DiamondHsp> = batch
            .par_iter()
            .flat_map_iter(|job| {
                search_slice_native_blastx(
                    job.cidx,
                    &job.cname,
                    job.offset,
                    &job.dna,
                    &index,
                    &codon_lut,
                    false,
                )
            })
            .collect();
        all_hsps.extend(batch_hits);
        batch.clear();
        if all_hsps.len() > 250_000 {
            let compacted = prune_redundant_hsps(std::mem::take(all_hsps));
            *all_hsps = compacted;
        }
    };

    let mut reader = open_fasta_reader(fna_path)?;
    let mut contigs: Vec<(String, usize)> = Vec::new();
    let mut cur_name = String::new();
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut batch: Vec<SliceJob> = Vec::new();
    let mut batch_bytes = 0usize;
    let mut all_hsps: Vec<DiamondHsp> = Vec::new();
    let mut line = String::new();

    let push_contig = |name: &str,
                       seq: Vec<u8>,
                       contigs: &mut Vec<(String, usize)>,
                       batch: &mut Vec<SliceJob>,
                       batch_bytes: &mut usize,
                       all_hsps: &mut Vec<DiamondHsp>| {
        if name.is_empty() || seq.is_empty() {
            return;
        }
        let cidx = contigs.len();
        let clen = seq.len();
        contigs.push((name.to_string(), clen));
        if clen <= WINDOW_BP {
            *batch_bytes += clen;
            batch.push(SliceJob {
                cidx,
                cname: name.to_string(),
                offset: 0,
                dna: seq,
            });
            if *batch_bytes >= BATCH_MAX_BYTES {
                flush_batch(batch, all_hsps);
                *batch_bytes = 0;
            }
        } else {
            let step = WINDOW_BP.saturating_sub(OVERLAP_BP).max(25_000);
            let mut off = 0usize;
            while off < clen {
                let end = (off + WINDOW_BP).min(clen);
                *batch_bytes += end - off;
                batch.push(SliceJob {
                    cidx,
                    cname: name.to_string(),
                    offset: off,
                    dna: seq[off..end].to_vec(),
                });
                if *batch_bytes >= BATCH_MAX_BYTES {
                    flush_batch(batch, all_hsps);
                    *batch_bytes = 0;
                }
                if end == clen {
                    break;
                }
                off += step;
            }
        }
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
                let taken = std::mem::take(&mut cur_seq);
                push_contig(
                    &cur_name,
                    taken,
                    &mut contigs,
                    &mut batch,
                    &mut batch_bytes,
                    &mut all_hsps,
                );
            }
            cur_name = tr[1..].split_whitespace().next().unwrap_or("contig").to_string();
        } else {
            cur_seq.extend_from_slice(tr.as_bytes());
        }
    }
    if !cur_name.is_empty() {
        let taken = std::mem::take(&mut cur_seq);
        push_contig(
            &cur_name,
            taken,
            &mut contigs,
            &mut batch,
            &mut batch_bytes,
            &mut all_hsps,
        );
    }
    flush_batch(&mut batch, &mut all_hsps);

    // Deduplicate identical overlap-window HSPs and prune redundant overlapping diagonals (NMS)
    let dedup = prune_redundant_hsps(all_hsps);

    Ok((contigs, dedup))
}

/// Prunes exact window-overlap duplicates and non-maximal overlapping diagonals within each
/// `(contig_idx, ref_id, strand_plus)` group while preserving short micro-exons and multi-exon arms.
fn prune_redundant_hsps(mut all_hsps: Vec<DiamondHsp>) -> Vec<DiamondHsp> {
    if all_hsps.is_empty() {
        return all_hsps;
    }
    all_hsps.sort_by(|a, b| {
        a.contig_idx
            .cmp(&b.contig_idx)
            .then_with(|| a.ref_id.cmp(&b.ref_id))
            .then_with(|| a.strand_plus.cmp(&b.strand_plus))
            .then_with(|| crate::prng_util::cmp_f64_desc_nan_last(a.bitscore, b.bitscore))
            .then_with(|| a.g_start.cmp(&b.g_start))
    });

    let mut kept: Vec<DiamondHsp> = Vec::with_capacity(all_hsps.len().min(65_536));
    let mut group_start = 0usize;
    let mut exact_seen: HashSet<(usize, usize, usize, usize)> = HashSet::new();
    for h in all_hsps {
        if let Some(first) = kept.get(group_start) {
            if first.contig_idx != h.contig_idx
                || first.ref_id != h.ref_id
                || first.strand_plus != h.strand_plus
            {
                group_start = kept.len();
                exact_seen.clear();
            }
        }
        if kept.len() - group_start >= 512 {
            continue;
        }
        let exact_key = (h.g_start, h.g_end, h.p_start, h.p_end);
        if !exact_seen.insert(exact_key) {
            continue;
        }
        let h_len = h.g_end.saturating_sub(h.g_start);
        let redundant = kept[group_start..].iter().any(|k| {
            if h_len == 0 {
                return true;
            }
            let ov_lo = k.g_start.max(h.g_start);
            let ov_hi = k.g_end.min(h.g_end);
            let ov_g = ov_hi.saturating_sub(ov_lo);
            ov_g * 4 >= h_len * 3 && k.bitscore >= h.bitscore * 1.15
        });
        if !redundant {
            kept.push(h);
        }
    }

    kept.sort_by(|a, b| {
        a.contig_idx
            .cmp(&b.contig_idx)
            .then_with(|| a.ref_id.cmp(&b.ref_id))
            .then_with(|| a.strand_plus.cmp(&b.strand_plus))
            .then_with(|| a.g_start.cmp(&b.g_start))
            .then_with(|| crate::prng_util::cmp_f64_desc_nan_last(a.bitscore, b.bitscore))
    });
    kept
}

fn sha256_hex_str(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    h.finalize().iter().map(|b| format!("{:02x}", b)).collect()
}

/// Native RuNIE sense-strand search over annotated `_cds_from_genomic.fna.gz` transcripts.
pub fn search_cds_fastpath_native(
    cds_gz_path: &Path,
    asm_acc: &str,
    ref_map: &HashMap<String, RefProteinEntry>,
    cfg: &CdsExtractionConfig,
) -> Result<Vec<ExtractedCdsHit>, String> {
    let mut ordered_refs: Vec<(String, RefProteinEntry)> =
        ref_map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    ordered_refs.sort_by(|a, b| a.0.cmp(&b.0));
    let index = RunieBlastxIndex::build(&ordered_refs);
    let codon_lut = build_codon_table(cfg.genetic_code);

    let mut transcripts: Vec<(String, String)> = Vec::new();
    {
        let mut reader = open_fasta_reader(cds_gz_path)?;
        let mut cur_id = String::new();
        let mut cur_seq = String::new();
        let mut line = String::new();
        while reader.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
            let tr = line.trim();
            if tr.starts_with('>') {
                if !cur_id.is_empty() && cur_seq.len() >= cfg.min_cds_bp {
                    transcripts.push((cur_id.clone(), std::mem::take(&mut cur_seq)));
                } else {
                    cur_seq.clear();
                }
                cur_id = tr[1..].split_whitespace().next().unwrap_or("").to_string();
            } else {
                cur_seq.push_str(tr);
            }
            line.clear();
        }
        if !cur_id.is_empty() && cur_seq.len() >= cfg.min_cds_bp {
            transcripts.push((cur_id, cur_seq));
        }
    }

    let best_per_tx: Vec<(String, usize, f64)> = transcripts
        .par_iter()
        .enumerate()
        .filter_map(|(tidx, (tid, tseq))| {
            let hsps = search_slice_native_blastx(
                tidx,
                tid,
                0,
                tseq.as_bytes(),
                &index,
                &codon_lut,
                true,
            );
            let best = hsps.into_iter().max_by(|a, b| {
                crate::prng_util::cmp_f64_asc_nan_first(a.bitscore, b.bitscore)
            })?;
            Some((best.locus, tidx, best.bitscore))
        })
        .collect();

    let mut best_by_locus: HashMap<String, (usize, f64)> = HashMap::new();
    for (loc, tidx, bs) in best_per_tx {
        if best_by_locus.get(&loc).is_none_or(|(_, pbs)| bs > *pbs) {
            best_by_locus.insert(loc, (tidx, bs));
        }
    }

    let mut hits = Vec::new();
    for (loc, (tidx, _)) in best_by_locus {
        let (qid, raw_dna) = &transcripts[tidx];
        let mut ref_candidates: Vec<&str> = ref_map
            .values()
            .filter(|r| r.locus == loc)
            .map(|r| r.aa_seq.as_str())
            .collect();
        ref_candidates.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let Some(&ref_aa) = ref_candidates.first() else {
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
        let (aa_id, ref_cov) = compute_aa_identity_and_coverage(&aa, ref_aa);
        if aa_id < cfg.min_aa_identity || ref_cov < cfg.min_ref_coverage {
            continue;
        }
        hits.push(ExtractedCdsHit {
            locus: loc,
            assembly_accession: asm_acc.to_string(),
            contig_id: qid.clone(),
            strand: "+".to_string(),
            exon_count: 1,
            exon_coords: vec![(1, cds.len())],
            splice_motifs: Vec::new(),
            aa_identity: round4(aa_id),
            ref_coverage: round4(ref_cov),
            cds_bp: cds.len(),
            cds_sha256: sha256_hex_str(&cds),
            cds_seq: cds,
            source_mode: "runie_native_cds_fastpath".to_string(),
        });
    }
    hits.sort_by(|a, b| a.locus.cmp(&b.locus));
    Ok(hits)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlastxLocusComparison {
    pub locus: String,
    pub native_extracted: bool,
    pub diamond_extracted: bool,
    pub native_exons: usize,
    pub diamond_exons: usize,
    pub native_bp: usize,
    pub diamond_bp: usize,
    pub native_aa_id: f64,
    pub diamond_aa_id: f64,
    pub native_ref_cov: f64,
    pub diamond_ref_cov: f64,
    pub native_splice_motifs: Vec<String>,
    pub diamond_splice_motifs: Vec<String>,
    pub cds_nt_agreement_pct: Option<f64>,
    pub native_raw_hsp_count: usize,
    pub native_best_contig: String,
    pub native_max_ref_span_pct: f64,
    pub diagnostic_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlastxCohortResult {
    pub cohort_id: String,
    pub description: String,
    pub genome_bp: usize,
    pub loci_requested: usize,
    pub native_extracted_count: usize,
    pub diamond_extracted_count: usize,
    pub native_multi_exon_count: usize,
    pub diamond_multi_exon_count: usize,
    pub native_canonical_splice_pct: f64,
    pub diamond_canonical_splice_pct: f64,
    pub native_time_ms: u128,
    pub diamond_time_ms: u128,
    pub native_speedup_vs_diamond: f64,
    pub mean_cds_concordance_pct: f64,
    pub loci: Vec<BlastxLocusComparison>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlastxCalibrationReport {
    pub pipeline_id: String,
    pub pipeline_title: String,
    pub total_duration_ms: u128,
    pub cohorts: Vec<BlastxCohortResult>,
    pub ascii_master_summary_table: String,
}

fn mutate_cds_conservatively(dna: &str, seed_val: u64, sub_pct: usize) -> String {
    let codons: Vec<Vec<&str>> = vec![
        vec!["GCT", "GCC", "GCA", "GCG"],
        vec!["GGT", "GGC", "GGA", "GGG"],
        vec!["ATT", "ATC"],
        vec!["CTT", "CTC", "CTG"],
        vec!["GTT", "GTC", "GTG"],
        vec!["ACT", "ACC", "ACA"],
        vec!["TCT", "TCC", "AGT"],
        vec!["AAA", "AAG"],
        vec!["GAA", "GAG"],
        vec!["GAT", "GAC"],
        vec!["AAT", "AAC"],
        vec!["CAA", "CAG"],
        vec!["TAT", "TAC"],
        vec!["TTT", "TTC"],
        vec!["CGT", "CGC"],
        vec!["CCT", "CCA"],
    ];
    let b = dna.as_bytes();
    let mut out = String::with_capacity(dna.len());
    let mut x = seed_val ^ 0x9E37_79B9_7F4A_7C15;
    let mut ci = 0usize;
    while ci + 3 <= b.len() {
        let orig = std::str::from_utf8(&b[ci..ci + 3]).unwrap_or("GCT");
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if ci > 0 && ((x % 100) as usize) < sub_pct {
            // Mutate mostly non-synonymously across similar-class codons (~60% AA id overall)
            let grp = &codons[(x as usize) % codons.len()];
            let picked = grp[((x >> 8) as usize) % grp.len()];
            out.push_str(picked);
        } else {
            out.push_str(orig);
        }
        ci += 3;
    }
    out
}

fn build_synthetic_calibration_cohort(
    cohort_id: &str,
    description: &str,
    divergent_pct: usize,
    work_dir: &Path,
) -> Result<(PathBuf, Vec<RefProteinEntry>), String> {
    fs::create_dir_all(work_dir).map_err(|e| e.to_string())?;
    // Non-repetitive 54–56 bp introns so external tantan repeat masking does not suppress seeds
    let intron_ph0 = "GTAAGTCTTCGTTCCTTCTGATCACTCTCTGTTGCACTCTGATTGTTCTCTGCAG";
    let intron_ph1 = "GTACTGATTCTCGTTCTCACTCGATTCTTCTCATGCTGTTCTAGTCATCCTTGCAG";
    let intron_gc2 = "GCACTTGCTTCTCATTCTGATGTTCCTCTGATTCTCATGCTTCTCTAGCATGTAG";
    let pad = "GCTAGTCATGCTAGTCATGCTAGTCATGCTAGTCATGCTAGTCATGCTAGTCATGCTAGTCATG";

    // Diverse 32-codon non-stop pool for non-repeating deterministic LCG sequence synthesis
    const CODON_POOL: [&str; 32] = [
        "GCT", "GCC", "GGT", "GGC", "ATT", "ATC", "CTT", "CTG",
        "GTT", "GTG", "ACT", "ACC", "TCT", "AGT", "AAA", "AAG",
        "GAA", "GAG", "GAT", "GAC", "AAT", "AAC", "CAA", "CAG",
        "TAT", "TAC", "TTT", "TTC", "CGT", "CGC", "CCT", "TGG",
    ];

    let mut fasta_contigs = String::new();
    let mut refs = Vec::new();

    for idx in 0..6usize {
        let mut ref_cds = String::from("ATG");
        let n_codons = if idx == 4 { 128 } else { 176 }; // gene 4 has 128 codons + 10-aa micro-exon
        let mut x = ((idx as u64) + 1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ if divergent_pct > 0 { 0xD1B5_4A32_D192_ED03 } else { 0x517C_C1B7_2722_0A95 };
        for _ in 1..n_codons {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ref_cds.push_str(CODON_POOL[(x as usize) % CODON_POOL.len()]);
        }
        let ref_aa = translate_dna(&ref_cds, 1);
        let mut query_cds = if divergent_pct > 0 {
            mutate_cds_conservatively(&ref_cds, (idx as u64 + 1) * 7919, divergent_pct)
        } else {
            ref_cds.clone()
        };
        // Ensure no accidental stops in generated CDS
        let mut q_bytes = query_cds.clone().into_bytes();
        for cpos in (0..q_bytes.len()).step_by(3) {
            if cpos + 3 <= q_bytes.len() {
                let cstr = std::str::from_utf8(&q_bytes[cpos..cpos + 3]).unwrap_or("GCT");
                if translate_dna(cstr, 1) == "*" {
                    q_bytes[cpos..cpos + 3].copy_from_slice(b"TAC");
                }
            }
        }
        query_cds = String::from_utf8(q_bytes)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());

        let contig_body = match idx {
            // Gene 0: 4 exons (+ strand, phase-0, phase-1, phase-2 GC..AG) + upstream processed pseudogene
            0 => {
                let mut pseudo = query_cds.clone().into_bytes();
                pseudo[120..123].copy_from_slice(b"TAA");
                let ps = String::from_utf8(pseudo)
                    .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
                format!(
                    "{}{}{}{}{}{}{}{}{}{}{}TAA{}",
                    pad,
                    ps,
                    pad,
                    &query_cds[0..120],
                    intron_ph0,
                    &query_cds[120..241],
                    intron_ph1,
                    &query_cds[241..362],
                    intron_gc2,
                    &query_cds[362..],
                    "",
                    pad
                )
            }
            // Gene 1: 4 exons (- strand, phase-0, phase-1, phase-2)
            1 => {
                let fwd_g = format!(
                    "{}{}{}{}{}{}{}{}TAA{}",
                    pad,
                    &query_cds[0..120],
                    intron_ph0,
                    &query_cds[120..241],
                    intron_ph1,
                    &query_cds[241..362],
                    intron_gc2,
                    &query_cds[362..],
                    pad
                );
                reverse_complement(&fwd_g)
            }
            // Gene 2: 2 exons with bridged 48-bp phase-0 intron (+ strand)
            2 => format!(
                "{}{}{}{}TAA{}",
                pad,
                &query_cds[0..240],
                intron_ph0,
                &query_cds[240..],
                pad
            ),
            // Gene 3: 5 exons (- strand)
            3 => {
                let fwd_g = format!(
                    "{}{}{}{}{}{}{}{}{}{}TAA{}",
                    pad,
                    &query_cds[0..99],
                    intron_ph0,
                    &query_cds[99..202],
                    intron_ph1,
                    &query_cds[202..305],
                    intron_ph0,
                    &query_cds[305..408],
                    intron_gc2,
                    &query_cds[408..],
                    pad
                );
                reverse_complement(&fwd_g)
            }
            // Gene 4: includes a short 10-aa (30-bp) micro-exon between 2 large flanking exons
            4 => format!(
                "{}{}{}{}{}{}TAA{}",
                pad,
                &query_cds[0..162],
                intron_ph0,
                &query_cds[162..192],
                intron_ph0,
                &query_cds[192..],
                pad
            ),
            // Gene 5: 6 exons (+ strand)
            _ => format!(
                "{}{}{}{}{}{}{}{}{}{}{}{}TAA{}",
                pad,
                &query_cds[0..90],
                intron_ph0,
                &query_cds[90..181],
                intron_ph1,
                &query_cds[181..272],
                intron_gc2,
                &query_cds[272..363],
                intron_ph0,
                &query_cds[363..453],
                intron_ph0,
                &query_cds[453..],
                pad
            ),
        };
        fasta_contigs.push_str(&format!(">SYNTH_CONTIG_{}\n{}\n", idx + 1, contig_body));
        refs.push(RefProteinEntry {
            locus: format!("SYN_G{}", idx + 1),
            accession: format!("REF_SYN_{}", idx + 1),
            species: "SyntheticRef".to_string(),
            aa_seq: ref_aa,
        });
    }

    let fna_path = work_dir.join(format!("{}.fna", cohort_id));
    fs::write(&fna_path, fasta_contigs).map_err(|e| e.to_string())?;
    let _ = description;
    Ok((fna_path, refs))
}

fn compare_cohorts(
    cohort_id: &str,
    description: &str,
    fna_path: &Path,
    asm_acc: &str,
    refs: &[RefProteinEntry],
    work_dir: &Path,
) -> Result<BlastxCohortResult, String> {
    let mut genome_bp = 0usize;
    {
        let mut r = open_fasta_reader(fna_path)?;
        let mut line = String::new();
        while r.read_line(&mut line).map_err(|e| e.to_string())? > 0 {
            let tr = line.trim();
            if !tr.starts_with('>') {
                genome_bp += tr.len();
            }
            line.clear();
        }
    }

    let mut ref_map: HashMap<String, RefProteinEntry> = HashMap::new();
    for (idx, re) in refs.iter().enumerate() {
        ref_map.insert(format!("{}|{}|R{}", re.locus, re.accession, idx), re.clone());
    }

    // 1. Timed Native Rust RuNIE run (single production pass)
    let mut guard_nat = TempCleanupGuard::new(true);
    let mut cfg_nat = CdsExtractionConfig {
        seeder_mode: CdsSeederMode::Native,
        keep_raw_genomes: true,
        min_aa_identity: 0.40,
        min_ref_coverage: 0.45,
        ..Default::default()
    };
    cfg_nat.keep_raw_genomes = true;
    let t0_nat = Instant::now();
    let hits_nat = extract_loci_from_assembly_source(
        fna_path,
        asm_acc,
        refs,
        work_dir,
        &cfg_nat,
        &mut guard_nat,
    )?;
    let native_time_ms = t0_nat.elapsed().as_millis().max(1);
    drop(guard_nat);

    // Collect post-timing raw HSP counts/contigs purely for per-locus diagnostics
    let (_, raw_nat_hsps) = search_fna_gz_native_blastx(fna_path, &ref_map, cfg_nat.genetic_code)?;

    // 2. Timed External DIAMOND v2.2.8 run
    let mut guard_dia = TempCleanupGuard::new(true);
    let cfg_dia = CdsExtractionConfig {
        seeder_mode: CdsSeederMode::Diamond,
        keep_raw_genomes: false,
        min_aa_identity: 0.40,
        min_ref_coverage: 0.45,
        ..Default::default()
    };
    let t0_dia = Instant::now();
    let hits_dia = extract_loci_from_assembly_source(
        fna_path,
        asm_acc,
        refs,
        work_dir,
        &cfg_dia,
        &mut guard_dia,
    )?;
    let diamond_time_ms = t0_dia.elapsed().as_millis().max(1);
    drop(guard_dia);

    let nat_by_loc: HashMap<String, ExtractedCdsHit> =
        hits_nat.into_iter().map(|h| (h.locus.clone(), h)).collect();
    let dia_by_loc: HashMap<String, ExtractedCdsHit> =
        hits_dia.into_iter().map(|h| (h.locus.clone(), h)).collect();

    let mut loci_order: Vec<String> = refs
        .iter()
        .map(|r| r.locus.clone())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    loci_order.sort();

    let mut comparisons = Vec::new();
    let mut concord_sum = 0.0f64;
    let mut concord_cnt = 0usize;
    let mut nat_canon = 0usize;
    let mut nat_tot_motifs = 0usize;
    let mut dia_canon = 0usize;
    let mut dia_tot_motifs = 0usize;

    for loc in &loci_order {
        let nh = nat_by_loc.get(loc);
        let dh = dia_by_loc.get(loc);

        if let Some(h) = nh {
            nat_tot_motifs += h.splice_motifs.len();
            nat_canon += h
                .splice_motifs
                .iter()
                .filter(|m| m.as_str() == "GT..AG" || m.as_str() == "GC..AG")
                .count();
        }
        if let Some(h) = dh {
            dia_tot_motifs += h.splice_motifs.len();
            dia_canon += h
                .splice_motifs
                .iter()
                .filter(|m| m.as_str() == "GT..AG" || m.as_str() == "GC..AG")
                .count();
        }

        let concord = match (nh, dh) {
            (Some(a), Some(b)) => {
                let aa_a = translate_dna(&a.cds_seq, 1);
                let aa_b = translate_dna(&b.cds_seq, 1);
                let (id, _) = compute_aa_identity_and_coverage(&aa_a, &aa_b);
                let pct = round4(id * 100.0);
                concord_sum += pct;
                concord_cnt += 1;
                Some(pct)
            }
            _ => None,
        };

        let loc_hsps: Vec<&DiamondHsp> = raw_nat_hsps.iter().filter(|h| h.locus == *loc).collect();
        let mut by_contig: HashMap<&str, (f64, usize, usize, usize)> = HashMap::new();
        for h in &loc_hsps {
            let e = by_contig
                .entry(h.contig_name.as_str())
                .or_insert((0.0, 0, usize::MAX, 0));
            e.0 += h.bitscore;
            e.1 += 1;
            e.2 = e.2.min(h.p_start);
            e.3 = e.3.max(h.p_end);
        }
        let best_c = by_contig
            .into_iter()
            .max_by(|a, b| crate::prng_util::cmp_f64_asc_nan_first(a.1 .0, b.1 .0));
        let ref_len = refs
            .iter()
            .find(|r| r.locus == *loc)
            .map(|r| r.aa_seq.len())
            .unwrap_or(1)
            .max(1);
        let (best_contig, max_span_pct) = match best_c {
            Some((cn, (_, _, pmin, pmax))) => (
                cn.to_string(),
                round4((pmax.saturating_sub(pmin) + 1) as f64 / ref_len as f64 * 100.0),
            ),
            None => ("NONE".to_string(), 0.0),
        };

        let diag_note = match (nh.is_some(), dh.is_some()) {
            (true, true) => "Matched in both Native & DIAMOND".to_string(),
            (true, false) => "Recovered ONLY by Native RuNIE".to_string(),
            (false, true) => {
                if loc_hsps.is_empty() {
                    "Missed in Native: 0 raw HSPs seeded".to_string()
                } else {
                    format!(
                        "Missed in Native despite {} raw HSPs (best contig={}, span={:.1}%)",
                        loc_hsps.len(),
                        best_contig,
                        max_span_pct
                    )
                }
            }
            (false, false) => {
                if loc_hsps.is_empty() {
                    "Missed in both: 0 raw Native HSPs".to_string()
                } else {
                    format!(
                        "Missed in both: {} raw Native HSPs (contig={}, span={:.1}% -> likely chaining/stop/cov gate)",
                        loc_hsps.len(),
                        best_contig,
                        max_span_pct
                    )
                }
            }
        };

        comparisons.push(BlastxLocusComparison {
            locus: loc.clone(),
            native_extracted: nh.is_some(),
            diamond_extracted: dh.is_some(),
            native_exons: nh.map(|h| h.exon_count).unwrap_or(0),
            diamond_exons: dh.map(|h| h.exon_count).unwrap_or(0),
            native_bp: nh.map(|h| h.cds_bp).unwrap_or(0),
            diamond_bp: dh.map(|h| h.cds_bp).unwrap_or(0),
            native_aa_id: nh.map(|h| h.aa_identity).unwrap_or(0.0),
            diamond_aa_id: dh.map(|h| h.aa_identity).unwrap_or(0.0),
            native_ref_cov: nh.map(|h| h.ref_coverage).unwrap_or(0.0),
            diamond_ref_cov: dh.map(|h| h.ref_coverage).unwrap_or(0.0),
            native_splice_motifs: nh.map(|h| h.splice_motifs.clone()).unwrap_or_default(),
            diamond_splice_motifs: dh.map(|h| h.splice_motifs.clone()).unwrap_or_default(),
            cds_nt_agreement_pct: concord,
            native_raw_hsp_count: loc_hsps.len(),
            native_best_contig: best_contig,
            native_max_ref_span_pct: max_span_pct,
            diagnostic_note: diag_note,
        });
    }

    Ok(BlastxCohortResult {
        cohort_id: cohort_id.to_string(),
        description: description.to_string(),
        genome_bp,
        loci_requested: loci_order.len(),
        native_extracted_count: comparisons.iter().filter(|c| c.native_extracted).count(),
        diamond_extracted_count: comparisons.iter().filter(|c| c.diamond_extracted).count(),
        native_multi_exon_count: comparisons.iter().filter(|c| c.native_exons >= 2).count(),
        diamond_multi_exon_count: comparisons.iter().filter(|c| c.diamond_exons >= 2).count(),
        native_canonical_splice_pct: if nat_tot_motifs > 0 {
            round4(nat_canon as f64 / nat_tot_motifs as f64 * 100.0)
        } else {
            100.0
        },
        diamond_canonical_splice_pct: if dia_tot_motifs > 0 {
            round4(dia_canon as f64 / dia_tot_motifs as f64 * 100.0)
        } else {
            100.0
        },
        native_time_ms,
        diamond_time_ms,
        native_speedup_vs_diamond: round4(diamond_time_ms as f64 / native_time_ms.max(1) as f64),
        mean_cds_concordance_pct: if concord_cnt > 0 {
            round4(concord_sum / concord_cnt as f64)
        } else {
            0.0
        },
        loci: comparisons,
    })
}

pub fn run_blastx_native_vs_diamond_calibration(
    cache_dir: &Path,
) -> Result<BlastxCalibrationReport, String> {
    let t0 = Instant::now();
    let cal_dir = cache_dir.join("genome_cds").join("blastx_calibration");
    fs::create_dir_all(&cal_dir).map_err(|e| e.to_string())?;
    let mut cleanup = TempCleanupGuard::new(true);

    let mut cohorts = Vec::new();

    // Cohort 1: Exact truth multi-exon + micro-exon + bridged intron + pseudogene (~95-100% ID)
    let (c1_fna, c1_refs) = build_synthetic_calibration_cohort(
        "COHORT-01-TRUTH-MULTIEXON-95ID",
        "6 multi-exon eukaryotic genes (+/- strands, phase 0/1/2 GT..AG & GC..AG, 10-aa micro-exon, bridged intron, decoy pseudogene)",
        0,
        &cal_dir,
    )?;
    cleanup.track(c1_fna.clone());
    cohorts.push(compare_cohorts(
        "COHORT-01-TRUTH-MULTIEXON-95ID",
        "Deterministic multi-exon + micro-exon + pseudogene cohort (exact match)",
        &c1_fna,
        "SYNTH_01",
        &c1_refs,
        &cal_dir,
    )?);

    // Cohort 2: Deeply divergent multi-exon (~60% AA identity)
    let (c2_fna, c2_refs) = build_synthetic_calibration_cohort(
        "COHORT-02-TRUTH-DIVERGENT-60ID",
        "Divergent multi-exon cohort (~60% AA identity, modeling ~100-150 Ma inter-subfamily divergence)",
        38,
        &cal_dir,
    )?;
    cleanup.track(c2_fna.clone());
    cohorts.push(compare_cohorts(
        "COHORT-02-TRUTH-DIVERGENT-60ID",
        "Divergent multi-exon cohort (~60% AA identity)",
        &c2_fna,
        "SYNTH_02",
        &c2_refs,
        &cal_dir,
    )?);

    // Cohort 3: Live real unannotated aphid genome GCA_062004758.1 (Hormaphis betulae, ~109.7 MB .fna.gz)
    let (asm_acc, _sp, https_base) = resolve_assembly_ftp_base("GCA_062004758.1", true)?;
    let asm_dir = https_base.rsplit('/').next().unwrap_or(&asm_acc);
    let gen_url = format!("{}/{}_genomic.fna.gz", https_base, asm_dir);
    let gen_gz = cal_dir.join(format!("{}_genomic.fna.gz", asm_acc));
    cleanup.track(gen_gz.clone());
    download_file_streaming(&gen_url, &gen_gz)?;

    let symbols = ["EF1a", "EF2", "LWO", "HSP70", "HSP90", "ACTB", "TUBA", "RPB1", "ATP1A", "AK"];
    let defs: Vec<DeclarativeLocusDef> = symbols
        .iter()
        .map(|s| DeclarativeLocusDef {
            canonical: s.to_string(),
            display_name: s.to_string(),
            is_protein_coding: true,
            is_nuclear: true,
            min_bp: 240,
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
    let real_refs = fetch_entrez_ref_proteins_for_loci("Acyrthosiphon pisum", &defs);
    cohorts.push(compare_cohorts(
        "COHORT-03-HORMAPHIS-GCA_062004758.1",
        "Unannotated Hormaphis betulae (GCA_062004758.1) vs 10 Acyrthosiphon pisum RefSeq proteins (~100 Ma)",
        &gen_gz,
        &asm_acc,
        &real_refs,
        &cal_dir,
    )?);

    drop(cleanup);
    let _ = fs::remove_dir_all(&cal_dir);

    let mut ascii = String::from(
        "+-----------------------------------+----------+---------------+---------------+----------+----------+--------+\n\
         | Cohort ID                         | Genome   | Native Loci   | DIAMOND Loci  | Native ms| DIA ms   | Conc % |\n\
         +-----------------------------------+----------+---------------+---------------+----------+----------+--------+\n",
    );
    for c in &cohorts {
        ascii.push_str(&format!(
            "| {:<33} | {:>6.1}Mb | {:>2}/{:<2} ({:>2} mEx) | {:>2}/{:<2} ({:>2} mEx) | {:>8} | {:>8} | {:>5.1}% |\n",
            c.cohort_id,
            c.genome_bp as f64 / 1_000_000.0,
            c.native_extracted_count,
            c.loci_requested,
            c.native_multi_exon_count,
            c.diamond_extracted_count,
            c.loci_requested,
            c.diamond_multi_exon_count,
            c.native_time_ms,
            c.diamond_time_ms,
            c.mean_cds_concordance_pct
        ));
    }
    ascii.push_str(
        "+-----------------------------------+----------+---------------+---------------+----------+----------+--------+",
    );

    Ok(BlastxCalibrationReport {
        pipeline_id: "bio-suite-runie-blastx-native-vs-diamond".to_string(),
        pipeline_title:
            "Native Rust RuNIE 6-Frame Spaced-Seed Engine vs. External DIAMOND v2.2.8 (Spliced Exon Calibration)"
                .to_string(),
        total_duration_ms: t0.elapsed().as_millis(),
        cohorts,
        ascii_master_summary_table: ascii,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome_cds_extract_util::chain_exons_and_extract_cds;

    #[test]
    fn test_murphy10_and_dna_lut_equivalence() {
        assert_eq!(murphy10(b'K'), 0);
        assert_eq!(murphy10(b'r'), 0);
        assert_eq!(murphy10(b'E'), 1);
        assert_eq!(murphy10(b'q'), 1);
        assert_eq!(murphy10(b'C'), 2);
        assert_eq!(murphy10(b'G'), 3);
        assert_eq!(murphy10(b'H'), 4);
        assert_eq!(murphy10(b'I'), 5);
        assert_eq!(murphy10(b'm'), 5);
        assert_eq!(murphy10(b'F'), 6);
        assert_eq!(murphy10(b'w'), 6);
        assert_eq!(murphy10(b'A'), 7);
        assert_eq!(murphy10(b'P'), 8);
        assert_eq!(murphy10(b'S'), 9);
        assert_eq!(murphy10(b't'), 9);
        assert_eq!(murphy10(b'*'), 255);
        assert_eq!(murphy10(b'X'), 255);

        assert_eq!(dna_base_code(b'A'), 0);
        assert_eq!(dna_base_code(b'a'), 0);
        assert_eq!(dna_base_code(b'C'), 1);
        assert_eq!(dna_base_code(b'g'), 2);
        assert_eq!(dna_base_code(b'T'), 3);
        assert_eq!(dna_base_code(b'u'), 3);
        assert_eq!(dna_base_code(b'N'), 255);
    }

    #[test]
    fn test_divergent_multi_exon_recovery_and_zero_internal_stops() {
        // Deterministic 240-codon (720 bp) reference sequence modeling a divergent multi-exon GPCR/enzyme
        const CODONS: [&str; 28] = [
            "GCT", "GGT", "ATC", "CTG", "GTG", "ACC", "AGT", "AAG", "GAG", "GAT", "AAC", "CAG",
            "TAC", "TTC", "CGT", "CCA", "TGG", "TGC", "CAC", "ATG", "GCA", "GGC", "ATT", "CTT",
            "GAA", "GAC", "TTT", "ACT",
        ];
        let mut ref_cds = String::from("ATG");
        let mut x = 0x51A7_C0DE_1234_5678u64;
        for _ in 1..240 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ref_cds.push_str(CODONS[(x as usize) % CODONS.len()]);
        }
        let ref_aa = translate_dna(&ref_cds, 1);
        assert!(!ref_aa.contains('*'));

        // Mutate ~30% codons conservatively (simulating deep 350-450 Ma divergence)
        let mut query_cds = mutate_cds_conservatively(&ref_cds, 0xBEEF_CAFE, 30);
        let mut qb = query_cds.clone().into_bytes();
        for cp in (0..qb.len()).step_by(3) {
            if cp + 3 <= qb.len()
                && translate_dna(std::str::from_utf8(&qb[cp..cp + 3]).unwrap_or("GCT"), 1) == "*"
            {
                qb[cp..cp + 3].copy_from_slice(b"TAC");
            }
        }
        query_cds = String::from_utf8(qb).unwrap();

        let intron_ph0 = "GTAAGTCTTCGTTCCTTCTGATCACTCTCTGTTGCACTCTGATTGTTCTCTGCAG";
        let intron_ph1 = "GTACTGATTCTCGTTCTCACTCGATTCTTCTCATGCTGTTCTAGTCATCCTTGCAG";
        let intron_gc2 = "GCACTTGCTTCTCATTCTGATGTTCCTCTGATTCTCATGCTTCTCTAGCATGTAG";
        let pad = "GCTAGTCATGCTAGTCATGCTAGTCATGCTAGTCATGCTAGTCATGCTAGTCATGCTAGTCATG";

        // Decoy processed pseudogene with multiple nonsense stop codons (45, 110, 175)
        let mut pseudo = query_cds.clone().into_bytes();
        pseudo[135..138].copy_from_slice(b"TAA");
        pseudo[330..333].copy_from_slice(b"TAG");
        pseudo[525..528].copy_from_slice(b"TGA");
        let pseudo_s = String::from_utf8(pseudo).unwrap();

        // 5 exons with phase-0/1/2 GT..AG & GC..AG introns
        let contig_fwd = format!(
            "{}{}{}{}{}{}{}{}{}{}{}{}{}TAA{}",
            pad,
            pseudo_s,
            pad,
            &query_cds[0..144],
            intron_ph0,
            &query_cds[144..289],
            intron_ph1,
            &query_cds[289..434],
            intron_gc2,
            &query_cds[434..576],
            intron_ph0,
            &query_cds[576..],
            "",
            pad
        );
        let contig_rev = reverse_complement(&contig_fwd);

        let re = RefProteinEntry {
            locus: "GPRC6A_SYN".to_string(),
            accession: "REF_GPCR".to_string(),
            species: "TestRef".to_string(),
            aa_seq: ref_aa.clone(),
        };
        let index = RunieBlastxIndex::build(&[("GPRC6A_SYN|REF_GPCR|R0".to_string(), re)]);
        let lut = build_codon_table(1);
        let cfg = CdsExtractionConfig {
            min_aa_identity: 0.40,
            min_ref_coverage: 0.45,
            ..Default::default()
        };

        for (label, contig, exp_strand) in [
            ("FWD", &contig_fwd, "+"),
            ("REV", &contig_rev, "-"),
        ] {
            let hsps = search_slice_native_blastx(0, label, 0, contig.as_bytes(), &index, &lut, false);
            assert!(!hsps.is_empty(), "{}: expected raw HSPs", label);
            for h in &hsps {
                let sub = &contig[h.g_start..h.g_end];
                let aa = if h.strand_plus {
                    translate_dna(sub, 1)
                } else {
                    translate_dna(&reverse_complement(sub), 1)
                };
                assert!(!aa.contains('*'), "{}: raw HSP must never contain internal stop", label);
            }
            let hit = chain_exons_and_extract_cds(contig, &hsps, &ref_aa, &cfg)
                .unwrap_or_else(|| panic!("{}: expected divergent multi-exon extraction", label));
            assert_eq!(hit.strand, exp_strand);
            assert!(
                hit.exon_count >= 4,
                "{}: expected >= 4 exons, got {} (raw_hsps={}, motifs={:?}, coords={:?}, aa_id={}, ref_cov={})",
                label,
                hit.exon_count,
                hsps.len(),
                hit.splice_motifs,
                hit.exon_coords,
                hit.aa_identity,
                hit.ref_coverage
            );
            assert!(
                !translate_dna(&hit.cds_seq, 1).contains('*'),
                "{}: extracted CDS must have 0 internal stops",
                label
            );
            assert!(hit.aa_identity >= cfg.min_aa_identity);
            assert!(hit.ref_coverage >= cfg.min_ref_coverage);
        }
    }

    #[test]
    fn test_calibration_cohort_compatibility_native_pipeline() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "runie_blastx_cal_compat_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let (fna_path, refs) = build_synthetic_calibration_cohort(
            "UNIT-COHORT-DIVERGENT",
            "Unit compatibility check with run_blastx_native_vs_diamond_calibration cohorts",
            38,
            &tmp_dir,
        )
        .expect("build_synthetic_calibration_cohort must succeed");

        let mut ref_map: HashMap<String, RefProteinEntry> = HashMap::new();
        for (i, r) in refs.iter().enumerate() {
            ref_map.insert(format!("{}|{}|R{}", r.locus, r.accession, i), r.clone());
        }

        let (contigs, hsps) = search_fna_gz_native_blastx(&fna_path, &ref_map, 1)
            .expect("search_fna_gz_native_blastx must succeed on calibration cohort");
        assert_eq!(contigs.len(), 6);
        assert!(!hsps.is_empty());

        let contig_indices: HashSet<usize> = (0..contigs.len()).collect();
        let contig_seqs =
            crate::genome_cds_extract_util::extract_needed_contigs_from_fna_gz(&fna_path, &contig_indices)
                .expect("contig load must succeed");
        let cfg = CdsExtractionConfig {
            min_aa_identity: 0.40,
            min_ref_coverage: 0.45,
            ..Default::default()
        };

        let mut extracted_loci = 0usize;
        let mut multi_exon_loci = 0usize;
        for (rid, re) in &ref_map {
            let r_hsps: Vec<DiamondHsp> = hsps.iter().filter(|h| h.ref_id == *rid).cloned().collect();
            if r_hsps.is_empty() {
                continue;
            }
            let cidx = r_hsps[0].contig_idx;
            let cseq = &contig_seqs[&cidx];
            if let Some(hit) = chain_exons_and_extract_cds(cseq, &r_hsps, &re.aa_seq, &cfg) {
                assert!(
                    !translate_dna(&hit.cds_seq, 1).contains('*'),
                    "Calibration locus {} must have 0 internal stops",
                    re.locus
                );
                assert!(hit.aa_identity >= cfg.min_aa_identity);
                assert!(hit.ref_coverage >= cfg.min_ref_coverage);
                extracted_loci += 1;
                if hit.exon_count >= 2 {
                    multi_exon_loci += 1;
                }
            }
        }
        let _ = fs::remove_dir_all(&tmp_dir);

        assert!(
            extracted_loci >= 5,
            "Expected >= 5/6 divergent calibration loci recovered natively, got {}",
            extracted_loci
        );
        assert!(
            multi_exon_loci >= 4,
            "Expected >= 4/6 multi-exon calibration loci, got {}",
            multi_exon_loci
        );
    }
}
