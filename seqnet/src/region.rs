//! Locus region coherence (`region.rs`).
//!
//! GenBank records for one marker often cover different, barely overlapping stretches (e.g. the
//! 5' COI barcode region vs. 3' COI fragments, or 18S/28S partial domains). Mixing them in one
//! locus column puts non-homologous fragments side by side and destroys phylogenetic signal.
//!
//! Each candidate is mapped onto a long anchor sequence by the dominant k-mer diagonal (offset
//! between matching k-mer positions, tolerant to indels via binning), on both strands. The locus
//! "core" is the anchor stretch covered by at least `core_support` of mapped candidates; a
//! candidate must cover `min_core_coverage` of that core to stay in the locus.

/// Mapped span of a candidate on anchor coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorSpan {
    pub start: usize,
    pub end: usize,
    /// Number of k-mer hits on the winning diagonal (evidence strength).
    pub hits: usize,
}

const OFFSET_BIN: i64 = 24;
const SW_BAND: usize = 24;
const SW_WINDOW: usize = 400;
const SW_MAX_COLS: usize = SW_WINDOW + 2 * SW_BAND + 2;

/// O(1) lookup table encoding DNA/RNA ASCII bytes into 2-bit codes (`A=0, C=1, G=2, T/U=3`, else `0xFF`).
const DNA_2BIT_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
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

/// O(1) lookup table mapping DNA/RNA ASCII bytes to uppercase reverse-complement ASCII bytes.
const DNA_RC_LUT: [u8; 256] = {
    let mut lut = [b'N'; 256];
    lut[b'A' as usize] = b'T';
    lut[b'a' as usize] = b'T';
    lut[b'C' as usize] = b'G';
    lut[b'c' as usize] = b'G';
    lut[b'G' as usize] = b'C';
    lut[b'g' as usize] = b'C';
    lut[b'T' as usize] = b'A';
    lut[b't' as usize] = b'A';
    lut[b'U' as usize] = b'A';
    lut[b'u' as usize] = b'A';
    lut
};

pub fn revcomp(seq: &[u8]) -> Vec<u8> {
    seq.iter().rev().map(|&b| DNA_RC_LUT[b as usize]).collect()
}

#[derive(Default, Clone, Copy)]
struct DiagBin {
    hits: usize,
    offset_sum: i64,
    anchor_pos_sum: usize,
}

/// Computes local Smith-Waterman homology score within a banded window centered on `hit_center`
/// along diagonal `anc_pos ≈ seq_pos + offset`, returning `(normalized_score, raw_score)`.
/// Uses stack-allocated row buffers (`O(1)` heap allocations) and zeroes only the active band.
fn banded_sw_homology(anc: &[u8], seq: &[u8], offset: i64, hit_center: usize) -> (f64, i32) {
    let ov_start = offset.max(0) as usize;
    let ov_end = ((offset + seq.len() as i64).max(0) as usize).min(anc.len());
    let ov_len = ov_end.saturating_sub(ov_start);
    if ov_len < 30 {
        return (0.0, 0);
    }
    let w_len = ov_len.min(SW_WINDOW);
    let a0 = hit_center
        .saturating_sub(w_len / 2)
        .max(ov_start)
        .min(ov_end - w_len);
    let a1 = a0 + w_len;

    let b0_est = (a0 as i64 - offset).max(0) as usize;
    let b0 = b0_est.saturating_sub(SW_BAND);
    let b1 = (b0_est + w_len + SW_BAND).min(seq.len());
    let sa = &anc[a0..a1];
    let sb = &seq[b0..b1];
    let m = sb.len();
    if m == 0 || m + 1 > SW_MAX_COLS {
        return (0.0, 0);
    }

    // Pre-encode query slice once into 2-bit codes on the stack (`<= 448` bytes).
    let mut sb_code = [0xFFu8; SW_MAX_COLS];
    for (idx, &b) in sb.iter().enumerate() {
        sb_code[idx] = DNA_2BIT_LUT[b as usize];
    }

    let shift_in_b = b0_est.saturating_sub(b0);
    let mut prev = [0i32; SW_MAX_COLS];
    let mut curr = [0i32; SW_MAX_COLS];
    let mut best = 0i32;
    for (ii, &ba) in sa.iter().enumerate() {
        let j_center = ii + shift_in_b + 1;
        let j0 = j_center.saturating_sub(SW_BAND).max(1);
        let j1 = (j_center + SW_BAND).min(m);
        let clear_lo = j0.saturating_sub(1);
        let clear_hi = (j1 + 1).min(m);
        curr[clear_lo..=clear_hi].fill(0);

        let ca = DNA_2BIT_LUT[ba as usize];
        for j in j0..=j1 {
            let cb = sb_code[j - 1];
            let sub = if ca < 4 && ca == cb { 2 } else { -2 };
            let v = 0
                .max(prev[j - 1] + sub)
                .max(prev[j] - 3)
                .max(curr[j - 1] - 3);
            curr[j] = v;
            if v > best {
                best = v;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    (best as f64 / (2.0 * w_len as f64), best)
}

/// Direct-addressed CSR k-mer index of an anchor sequence (`k=7` on short markers `<= 550` bp,
/// `k=8` on longer loci), avoiding `HashMap` hashing and per-key `Vec` allocations.
pub struct AnchorIndex {
    pub len: usize,
    k: usize,
    anchor_upper: Vec<u8>,
    offsets: Vec<u32>,
    pos_pool: Vec<u32>,
    complexity_val: f64,
}

impl AnchorIndex {
    pub fn new(anchor: &[u8]) -> Self {
        let k = if anchor.len() <= 550 { 7 } else { 8 };
        let table_size = 1usize << (2 * k);
        let mask = table_size - 1;
        let anchor_upper: Vec<u8> = anchor
            .iter()
            .map(|&b| match b.to_ascii_uppercase() {
                b'U' => b'T',
                other => other,
            })
            .collect();

        // Pass 1: count occurrences per direct-addressed k-mer code.
        let mut counts = vec![0u32; table_size];
        let mut code = 0usize;
        let mut valid = 0usize;
        let mut total_kmers = 0usize;
        for &b in &anchor_upper {
            let bits = DNA_2BIT_LUT[b as usize];
            if bits < 4 {
                code = ((code << 2) | bits as usize) & mask;
                valid += 1;
                if valid >= k {
                    counts[code] += 1;
                    total_kmers += 1;
                }
            } else {
                valid = 0;
            }
        }

        // Prefix sum into CSR `offsets` and compute distinct k-mer complexity in O(4^k).
        let mut offsets = vec![0u32; table_size + 1];
        let mut distinct = 0usize;
        let mut acc = 0u32;
        for i in 0..table_size {
            offsets[i] = acc;
            let c = counts[i];
            if c > 0 {
                distinct += 1;
                acc += c;
            }
        }
        offsets[table_size] = acc;

        // Pass 2: scatter anchor positions into contiguous `pos_pool`.
        let mut pos_pool = vec![0u32; acc as usize];
        let mut cursor = offsets[..table_size].to_vec();
        code = 0;
        valid = 0;
        for (i, &b) in anchor_upper.iter().enumerate() {
            let bits = DNA_2BIT_LUT[b as usize];
            if bits < 4 {
                code = ((code << 2) | bits as usize) & mask;
                valid += 1;
                if valid >= k {
                    let dst = cursor[code] as usize;
                    pos_pool[dst] = (i + 1 - k) as u32;
                    cursor[code] += 1;
                }
            } else {
                valid = 0;
            }
        }

        let complexity_val = if total_kmers == 0 {
            0.0
        } else {
            distinct as f64 / total_kmers as f64
        };

        Self {
            len: anchor_upper.len(),
            k,
            anchor_upper,
            offsets,
            pos_pool,
            complexity_val,
        }
    }

    /// Distinct k-mers / total k-mers. Real marker sequences are close to 1; a repetitive anchor
    /// (tandem repeats, periodic synthetic data) cannot place fragments unambiguously.
    pub fn complexity(&self) -> f64 {
        self.complexity_val
    }

    /// Zero-allocation rolling k-mer diagonal bin voting over either forward or reverse-complement
    /// strand, using a direct-indexed flat diagonal table instead of `HashMap`.
    fn candidate_bins_impl(
        &self,
        seq: &[u8],
        revcomp_scan: bool,
        min_hits: usize,
    ) -> Vec<(usize, i64, usize)> {
        if self.len < self.k || seq.len() < self.k {
            return Vec::new();
        }
        let mask = (1usize << (2 * self.k)) - 1;
        let min_off = -(seq.len() as i64);
        let max_off = self.len as i64;
        let bin_min = min_off.div_euclid(OFFSET_BIN);
        let bin_max = max_off.div_euclid(OFFSET_BIN);
        let num_bins = (bin_max - bin_min + 1) as usize;
        let mut bins = vec![DiagBin::default(); num_bins];
        let mut touched: Vec<usize> = Vec::with_capacity(64);

        let mut code = 0usize;
        let mut valid = 0usize;
        let seq_len = seq.len();

        for step in 0..seq_len {
            let raw_b = if revcomp_scan {
                seq[seq_len - 1 - step]
            } else {
                seq[step]
            };
            let raw_bits = DNA_2BIT_LUT[raw_b as usize];
            if raw_bits < 4 {
                let bits = if revcomp_scan { raw_bits ^ 3 } else { raw_bits };
                code = ((code << 2) | bits as usize) & mask;
                valid += 1;
                if valid >= self.k {
                    let s = self.offsets[code] as usize;
                    let e = self.offsets[code + 1] as usize;
                    let count = e - s;
                    if count == 0 || count > 12 {
                        continue; // unmapped or low-complexity repeated k-mer
                    }
                    let qpos = (step + 1 - self.k) as i64;
                    for &apos_u32 in &self.pos_pool[s..e] {
                        let apos = apos_u32 as usize;
                        let off = apos as i64 - qpos;
                        let bi = (off.div_euclid(OFFSET_BIN) - bin_min) as usize;
                        let cell = &mut bins[bi];
                        if cell.hits == 0 {
                            touched.push(bi);
                        }
                        cell.hits += 1;
                        cell.offset_sum += off;
                        cell.anchor_pos_sum += apos;
                    }
                }
            } else {
                valid = 0;
            }
        }

        let mut ranked: Vec<(usize, usize)> = Vec::with_capacity(touched.len());
        for &bi in &touched {
            let lo = bi.saturating_sub(1);
            let hi = (bi + 1).min(num_bins - 1);
            let mut h = 0usize;
            for b in &bins[lo..=hi] {
                h += b.hits;
            }
            if h >= min_hits {
                ranked.push((h, bi));
            }
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked
            .into_iter()
            .take(3)
            .map(|(_, bi)| {
                let lo = bi.saturating_sub(1);
                let hi = (bi + 1).min(num_bins - 1);
                let mut hits = 0usize;
                let mut off_sum = 0i64;
                let mut anc_sum = 0usize;
                for v in &bins[lo..=hi] {
                    hits += v.hits;
                    off_sum += v.offset_sum;
                    anc_sum += v.anchor_pos_sum;
                }
                (hits, off_sum / hits as i64, anc_sum / hits)
            })
            .collect()
    }

    fn eval_candidate_bins(
        &self,
        seq: &[u8],
        candidates: &[(usize, i64, usize)],
    ) -> Option<(AnchorSpan, i32)> {
        let mut best: Option<(AnchorSpan, i32)> = None;
        for &(hits, offset, hit_center) in candidates {
            let (norm_sw, raw_sw) = banded_sw_homology(&self.anchor_upper, seq, offset, hit_center);
            if norm_sw < 0.20 || raw_sw < 36 {
                continue;
            }
            let start = offset.max(0) as usize;
            let end = ((offset + seq.len() as i64).max(0) as usize).min(self.len);
            if end <= start {
                continue;
            }
            if best.map(|(_, bs)| raw_sw > bs).unwrap_or(true) {
                best = Some((AnchorSpan { start, end, hits }, raw_sw));
            }
        }
        best
    }

    /// Best raw k-mer diagonal `(is_revcomp, offset, anchor_hit_center)` without homology rejection,
    /// used to anchor fast pairwise alignment in `compute_approx_k2p`.
    pub fn best_diagonal(&self, seq: &[u8]) -> Option<(bool, i64, usize)> {
        let fwd = self.candidate_bins_impl(seq, false, 4).into_iter().next();
        let rev = self.candidate_bins_impl(seq, true, 4).into_iter().next();
        match (fwd, rev) {
            (Some(a), Some(b)) => {
                if b.0 > a.0 {
                    Some((true, b.1, b.2))
                } else {
                    Some((false, a.1, a.2))
                }
            }
            (Some(a), None) => Some((false, a.1, a.2)),
            (None, Some(b)) => Some((true, b.1, b.2)),
            (None, None) => None,
        }
    }

    /// Maps a candidate (either strand) onto anchor coordinates.
    pub fn map(&self, seq: &[u8]) -> Option<AnchorSpan> {
        let min_hits = if self.k == 7 { 4 } else { 5 };
        let fwd_bins = self.candidate_bins_impl(seq, false, min_hits);
        let fwd = if fwd_bins.is_empty() {
            None
        } else {
            self.eval_candidate_bins(seq, &fwd_bins)
        };
        let rev_bins = self.candidate_bins_impl(seq, true, min_hits);
        let rev = if rev_bins.is_empty() {
            None
        } else {
            let rc_seq = revcomp(seq);
            self.eval_candidate_bins(&rc_seq, &rev_bins)
        };
        match (fwd, rev) {
            (Some((sa, swa)), Some((sb, swb))) => Some(if swb > swa { sb } else { sa }),
            (a, b) => a.or(b).map(|(s, _)| s),
        }
    }
}

/// Anchor stretch covered by at least `core_support` (fraction) of mapped spans.
pub fn core_window(spans: &[AnchorSpan], anchor_len: usize, core_support: f64) -> Option<(usize, usize)> {
    if spans.is_empty() || anchor_len == 0 {
        return None;
    }
    let mut depth = vec![0i64; anchor_len + 1];
    for s in spans {
        depth[s.start] += 1;
        depth[s.end.min(anchor_len)] -= 1;
    }
    let need = ((spans.len() as f64) * core_support).ceil().max(1.0) as i64;
    let (mut cur, mut best, mut run_start) = (0i64, None::<(usize, usize)>, None::<usize>);
    for (i, d) in depth.iter().enumerate().take(anchor_len) {
        cur += d;
        if cur >= need {
            run_start.get_or_insert(i);
        } else if let Some(s) = run_start.take() {
            if best.map(|(a, b)| i - s > b - a).unwrap_or(true) {
                best = Some((s, i));
            }
        }
    }
    if let Some(s) = run_start {
        if best.map(|(a, b)| anchor_len - s > b - a).unwrap_or(true) {
            best = Some((s, anchor_len));
        }
    }
    best
}

/// Fraction of the core window a span covers.
pub fn core_coverage(span: &AnchorSpan, core: (usize, usize)) -> f64 {
    let (cs, ce) = core;
    let ov = span.end.min(ce).saturating_sub(span.start.max(cs));
    ov as f64 / (ce - cs).max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed;
        (0..len)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"ACGT"[(x >> 33) as usize % 4]
            })
            .collect()
    }

    #[test]
    fn maps_fragments_and_finds_core() {
        let anchor = pseudo(1500, 7);
        let idx = AnchorIndex::new(&anchor);
        // 5' fragments (0..650) dominate; one 3' fragment (850..1500) does not overlap them
        let mut spans = Vec::new();
        for (s, e) in [(0, 650), (10, 660), (5, 640), (0, 700), (850, 1500)] {
            let mut frag = anchor[s..e].to_vec();
            frag[100] = b'A'; // a few substitutions
            frag[200] = b'C';
            spans.push(idx.map(&frag).expect("fragment maps"));
        }
        assert!(spans[0].start < 20 && (630..=670).contains(&spans[0].end));
        assert!(spans[4].start >= 830, "3' fragment maps to the 3' end: {:?}", spans[4]);
        let core = core_window(&spans, idx.len, 0.5).unwrap();
        assert!(core.0 <= 20 && core.1 >= 600, "core is the 5' region: {core:?}");
        assert!(core_coverage(&spans[0], core) > 0.9);
        assert!(core_coverage(&spans[4], core) < 0.05);
        // reverse-complemented fragment still maps
        let rc = revcomp(&anchor[0..650]);
        assert!(idx.map(&rc).map(|s| s.start < 20).unwrap_or(false));
        // unrelated sequence does not map
        assert!(idx.map(&pseudo(600, 99)).is_none());
    }

    #[test]
    fn divergent_short_gene_maps_and_unrelated_at_rich_decoy_fails() {
        // 159 bp divergent short marker (AT-rich, ~25% divergence + 3 bp 5' offset)
        let mut x = 42u64;
        let anchor: Vec<u8> = (0..162)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                b"AAAATTTTGCA"[(x >> 33) as usize % 11]
            })
            .collect();
        let idx = AnchorIndex::new(&anchor);

        // Homolog: shifted +3 bp with ~22% substitutions (especially 3rd codon positions)
        let mut homolog = anchor[3..162].to_vec();
        for (i, b) in homolog.iter_mut().enumerate() {
            if i % 3 == 2 && i % 4 == 0 {
                *b = match *b {
                    b'A' => b'G',
                    b'G' => b'A',
                    b'C' => b'T',
                    _ => b'C',
                };
            }
        }
        let span = idx.map(&homolog).expect("divergent short homolog should map");
        assert!(span.start <= 10 && span.end >= 150, "span was {:?}", span);

        // Non-homologous AT-rich decoy must be rejected by SW homology verification
        let decoy = pseudo(162, 123456);
        assert!(idx.map(&decoy).is_none());
    }

    #[test]
    fn mixed_domain_lsu_keeps_shared_core_and_full_length_rejects_disjoint() {
        let anchor = pseudo(2200, 777);
        let idx = AnchorIndex::new(&anchor);
        let mut spans = Vec::new();
        // 6 D2-D3 core fragments (900..1500) + 2 full-length (0..2200) + 2 non-overlapping 5' D1-D2 (0..650)
        for &(s, e) in &[
            (900usize, 1500usize),
            (910, 1510),
            (895, 1495),
            (905, 1505),
            (900, 1480),
            (920, 1520),
            (0, 2200),
            (50, 2180),
            (0, 650),
            (10, 640),
        ] {
            let mut frag = anchor[s..e].to_vec();
            for i in (15..frag.len()).step_by(20) {
                frag[i] = match frag[i] {
                    b'A' => b'G',
                    b'G' => b'A',
                    b'C' => b'T',
                    _ => b'C',
                };
            }
            spans.push(idx.map(&frag).expect("valid domain should map to full anchor"));
        }
        let core = core_window(&spans, idx.len, 0.5).expect("core exists");
        assert!(core.0 >= 850 && core.1 <= 1550, "core should isolate D2-D3: {:?}", core);
        assert!(core_coverage(&spans[0], core) > 0.9);
        assert!(core_coverage(&spans[6], core) > 0.99);
        assert!(core_coverage(&spans[8], core) < 0.05);
    }

    #[test]
    fn csr_anchor_index_complexity_and_zero_alloc_revcomp_diagonal_parity() {
        let anchor = pseudo(900, 314159);
        let idx = AnchorIndex::new(&anchor);
        assert!(idx.complexity() > 0.95, "random 900bp anchor should have near-1.0 complexity");

        // Repetitive anchor must yield low complexity
        let rep = b"ACGTACGT".repeat(120);
        let rep_idx = AnchorIndex::new(&rep);
        assert!(rep_idx.complexity() < 0.1, "periodic repeat complexity was {}", rep_idx.complexity());

        // Forward and reverse-complement fragments must yield matching offset/center coordinates
        let frag = &anchor[180..620];
        let (fwd_rev, fwd_off, fwd_ctr) = idx.best_diagonal(frag).expect("forward diagonal");
        assert!(!fwd_rev);
        assert!((fwd_off - 180).abs() <= 2, "expected offset ~180, got {fwd_off}");
        assert!((180..=620).contains(&fwd_ctr));

        let rc_frag = revcomp(frag);
        let (rc_is_rev, rc_off, rc_ctr) = idx.best_diagonal(&rc_frag).expect("revcomp diagonal");
        assert!(rc_is_rev, "revcomp fragment must select reverse strand");
        assert_eq!(rc_off, fwd_off, "zero-alloc revcomp scan must match forward offset exactly");
        assert_eq!(rc_ctr, fwd_ctr, "zero-alloc revcomp scan must match forward center exactly");
    }
}
