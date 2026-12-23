//! Terminal Splice-Isoform Detection, Masking & Bimodal FreeRate Diagnostic Utilities.
//!
//! Automated RefSeq/GenBank coding-sequence (`XM_*` / `NM_*`) cohorts occasionally mix
//! alternative 5′-terminal or 3′-terminal splice exons across closely related species.
//! Such records pass full-length CDS homology filters (e.g., `>= 90%` overall identity across
//! the orthologous core), yet inject tightly localized bursts of fixed diagnostic SNPs that:
//!   1. Inflate site-model `M2a` `BEB Pr >= 0.95` false positives in terminal codons (e.g., `P2–K5`).
//!   2. Trigger extreme bimodal FreeRate (`+R2`) spikes (`r2 / r1 >= 20x`, low `w2`).
//!   3. Scramble single-gene topologies (`nRF > 0.60`, broken family monophyly).
//!
//! All functions operate purely on aligned DNA/codon sequences in memory with zero external calls.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Terminal end of an aligned locus where an alternative splice exon was detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IsoformSide {
    FivePrime,
    ThreePrime,
}

impl IsoformSide {
    pub fn label(&self) -> &'static str {
        match self {
            IsoformSide::FivePrime => "5'-terminal",
            IsoformSide::ThreePrime => "3'-terminal",
        }
    }
}

/// Threshold configuration for terminal splice-isoform scanning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpliceIsoformQcConfig {
    /// Minimum interior core identity (`15%..85%`) vs. majority consensus required to qualify
    /// as a genuine ortholog before flagging a terminal mismatch (default `0.80`).
    pub min_core_identity: f64,
    /// Minimum identity drop (`core_identity - terminal_identity`) required (default `0.30`).
    pub min_identity_drop: f64,
    /// Maximum allowed identity inside the flagged terminal window (default `0.65`).
    pub max_terminal_identity: f64,
    /// Minimum valid divergent columns inside the flagged terminal window (default `10`).
    pub min_divergent_sites: usize,
    /// Minimum terminal window length in alignment columns (default `15`).
    pub min_window_bp: usize,
    /// Maximum terminal window length in alignment columns (default `240`).
    pub max_window_bp: usize,
    /// When `true`, scans window boundaries in multiples of `3` to preserve codon reading frame.
    pub is_coding: bool,
}

impl Default for SpliceIsoformQcConfig {
    fn default() -> Self {
        Self {
            min_core_identity: 0.80,
            min_identity_drop: 0.30,
            max_terminal_identity: 0.65,
            min_divergent_sites: 10,
            min_window_bp: 15,
            max_window_bp: 240,
            is_coding: true,
        }
    }
}

/// A single taxon + terminal exon mismatch flagged by [`detect_terminal_splice_isoforms`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TerminalIsoformAlert {
    pub taxon_id: String,
    pub side: IsoformSide,
    /// 1-based inclusive start alignment column.
    pub start_col_1based: usize,
    /// 1-based inclusive end alignment column.
    pub end_col_1based: usize,
    pub core_identity: f64,
    pub terminal_identity: f64,
    pub identity_drop: f64,
    pub divergent_sites: usize,
    pub compared_sites: usize,
}

/// Aggregate QC summary for an aligned locus.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpliceIsoformReport {
    pub n_sequences: usize,
    pub aligned_cols: usize,
    pub alerts: Vec<TerminalIsoformAlert>,
    pub affected_taxa: Vec<String>,
}

impl SpliceIsoformReport {
    pub fn has_alerts(&self) -> bool {
        !self.alerts.is_empty()
    }

    pub fn summary_strings(&self) -> Vec<String> {
        self.alerts
            .iter()
            .map(|a| {
                format!(
                    "{} {} [{}-{}]: core {:.1}% vs term {:.1}% ({} diffs)",
                    a.taxon_id,
                    a.side.label(),
                    a.start_col_1based,
                    a.end_col_1based,
                    a.core_identity * 100.0,
                    a.terminal_identity * 100.0,
                    a.divergent_sites
                )
            })
            .collect()
    }
}

#[inline]
fn valid_acgt(b: u8) -> Option<usize> {
    match b.to_ascii_uppercase() {
        b'A' => Some(0),
        b'C' => Some(1),
        b'G' => Some(2),
        b'T' => Some(3),
        _ => None,
    }
}

fn build_majority_consensus(sequences: &[(String, String)], aligned_cols: usize) -> Vec<u8> {
    let mut cons = vec![b'N'; aligned_cols];
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    for col in 0..aligned_cols {
        let mut counts = [0usize; 4];
        let mut total = 0usize;
        for (_, seq) in sequences {
            let bytes = seq.as_bytes();
            if col < bytes.len() {
                if let Some(bi) = valid_acgt(bytes[col]) {
                    counts[bi] += 1;
                    total += 1;
                }
            }
        }
        if total >= 2 {
            let (best_i, &best_c) = counts
                .iter()
                .enumerate()
                .max_by_key(|(_, &c)| c)
                .unwrap_or((0, &0));
            if best_c > 0 {
                cons[col] = BASES[best_i];
            }
        }
    }
    cons
}

fn window_identity(seq: &[u8], cons: &[u8], start: usize, end: usize) -> (f64, usize, usize) {
    let hi = end.min(seq.len()).min(cons.len());
    let mut compared = 0usize;
    let mut matches = 0usize;
    for col in start..hi {
        let cb = cons[col];
        if valid_acgt(cb).is_none() {
            continue;
        }
        let sb = seq[col].to_ascii_uppercase();
        if valid_acgt(sb).is_none() {
            continue;
        }
        compared += 1;
        if sb == cb {
            matches += 1;
        }
    }
    let id = if compared > 0 {
        matches as f64 / compared as f64
    } else {
        1.0
    };
    (id, compared.saturating_sub(matches), compared)
}

/// Returns the first and last non-gap valid ACGT column indices (0-based, inclusive end + 1).
fn valid_span(seq: &[u8], cons: &[u8]) -> Option<(usize, usize)> {
    let n = seq.len().min(cons.len());
    let mut first = None;
    let mut last = 0usize;
    for col in 0..n {
        if valid_acgt(seq[col]).is_some() && valid_acgt(cons[col]).is_some() {
            if first.is_none() {
                first = Some(col);
            }
            last = col + 1;
        }
    }
    first.map(|s| (s, last))
}

/// Scans an aligned nucleotide cohort (`(taxon_id, aligned_seq)`) for localized 5′ or 3′
/// terminal splice-isoform exon mismatches against the cohort majority consensus.
pub fn detect_terminal_splice_isoforms(
    sequences: &[(String, String)],
    cfg: &SpliceIsoformQcConfig,
) -> SpliceIsoformReport {
    let n_seq = sequences.len();
    let aligned_cols = sequences.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
    if n_seq < 3 || aligned_cols < cfg.min_window_bp * 2 {
        return SpliceIsoformReport {
            n_sequences: n_seq,
            aligned_cols,
            alerts: Vec::new(),
            affected_taxa: Vec::new(),
        };
    }

    let cons = build_majority_consensus(sequences, aligned_cols);
    let core_s = (aligned_cols as f64 * 0.15).floor() as usize;
    let core_e = ((aligned_cols as f64 * 0.85).ceil() as usize).max(core_s + 1).min(aligned_cols);
    let step = if cfg.is_coding { 3 } else { 1 };
    let max_win = cfg.max_window_bp.min(aligned_cols / 3);
    if max_win < cfg.min_window_bp {
        return SpliceIsoformReport {
            n_sequences: n_seq,
            aligned_cols,
            alerts: Vec::new(),
            affected_taxa: Vec::new(),
        };
    }

    let mut alerts = Vec::new();
    let mut affected_set: BTreeMap<String, ()> = BTreeMap::new();

    for (taxon_id, seq_str) in sequences {
        let seq = seq_str.as_bytes();
        let (core_id, _, core_cmp) = window_identity(seq, &cons, core_s, core_e);
        if core_cmp < 24 || core_id < cfg.min_core_identity {
            continue;
        }
        let Some((span_s, span_e)) = valid_span(seq, &cons) else {
            continue;
        };

        // Evaluate 5' prefix windows anchored at span_s (snapped to codon step if coding).
        let five_anchor = if cfg.is_coding {
            (span_s / 3) * 3
        } else {
            span_s
        };
        let mut best_five: Option<TerminalIsoformAlert> = None;
        let mut w = cfg.min_window_bp;
        while w <= max_win && five_anchor + w <= core_e {
            let (t_id, divs, cmp) = window_identity(seq, &cons, five_anchor, five_anchor + w);
            let drop = core_id - t_id;
            if cmp >= cfg.min_divergent_sites
                && divs >= cfg.min_divergent_sites
                && t_id <= cfg.max_terminal_identity
                && drop >= cfg.min_identity_drop
            {
                let cand = TerminalIsoformAlert {
                    taxon_id: taxon_id.clone(),
                    side: IsoformSide::FivePrime,
                    start_col_1based: five_anchor + 1,
                    end_col_1based: (five_anchor + w).min(aligned_cols),
                    core_identity: (core_id * 10000.0).round() / 10000.0,
                    terminal_identity: (t_id * 10000.0).round() / 10000.0,
                    identity_drop: (drop * 10000.0).round() / 10000.0,
                    divergent_sites: divs,
                    compared_sites: cmp,
                };
                let replace = match &best_five {
                    None => true,
                    Some(prev) => {
                        cand.divergent_sites > prev.divergent_sites
                            || (cand.divergent_sites == prev.divergent_sites
                                && cand.identity_drop > prev.identity_drop)
                    }
                };
                if replace {
                    best_five = Some(cand);
                }
            }
            w += step;
        }
        if let Some(a) = best_five {
            affected_set.insert(taxon_id.clone(), ());
            alerts.push(a);
        }

        // Evaluate 3' suffix windows anchored at span_e.
        let three_end = if cfg.is_coding {
            ((span_e + 2) / 3 * 3).min(aligned_cols)
        } else {
            span_e
        };
        let mut best_three: Option<TerminalIsoformAlert> = None;
        let mut w3 = cfg.min_window_bp;
        while w3 <= max_win && three_end >= w3 && three_end - w3 >= core_s {
            let ws = three_end - w3;
            let (t_id, divs, cmp) = window_identity(seq, &cons, ws, three_end);
            let drop = core_id - t_id;
            if cmp >= cfg.min_divergent_sites
                && divs >= cfg.min_divergent_sites
                && t_id <= cfg.max_terminal_identity
                && drop >= cfg.min_identity_drop
            {
                let cand = TerminalIsoformAlert {
                    taxon_id: taxon_id.clone(),
                    side: IsoformSide::ThreePrime,
                    start_col_1based: ws + 1,
                    end_col_1based: three_end,
                    core_identity: (core_id * 10000.0).round() / 10000.0,
                    terminal_identity: (t_id * 10000.0).round() / 10000.0,
                    identity_drop: (drop * 10000.0).round() / 10000.0,
                    divergent_sites: divs,
                    compared_sites: cmp,
                };
                let replace = match &best_three {
                    None => true,
                    Some(prev) => {
                        cand.divergent_sites > prev.divergent_sites
                            || (cand.divergent_sites == prev.divergent_sites
                                && cand.identity_drop > prev.identity_drop)
                    }
                };
                if replace {
                    best_three = Some(cand);
                }
            }
            w3 += step;
        }
        if let Some(a) = best_three {
            affected_set.insert(taxon_id.clone(), ());
            alerts.push(a);
        }
    }

    SpliceIsoformReport {
        n_sequences: n_seq,
        aligned_cols,
        alerts,
        affected_taxa: affected_set.into_keys().collect(),
    }
}

/// Masks only the flagged 5′ or 3′ terminal column spans with `'-'`, leaving the orthologous
/// core untouched. When `is_coding` is `true`, masked bounds are snapped outward to full codons.
pub fn mask_terminal_splice_isoforms(
    sequences: &[(String, String)],
    alerts: &[TerminalIsoformAlert],
    is_coding: bool,
) -> Vec<(String, String)> {
    let mut by_taxon: BTreeMap<&str, Vec<&TerminalIsoformAlert>> = BTreeMap::new();
    for a in alerts {
        by_taxon.entry(a.taxon_id.as_str()).or_default().push(a);
    }

    sequences
        .iter()
        .map(|(tid, seq)| {
            let Some(taxon_alerts) = by_taxon.get(tid.as_str()) else {
                return (tid.clone(), seq.clone());
            };
            let mut bytes = seq.as_bytes().to_vec();
            let len = bytes.len();
            for a in taxon_alerts {
                let mut s0 = a.start_col_1based.saturating_sub(1).min(len);
                let mut e0 = a.end_col_1based.min(len);
                if is_coding {
                    s0 = (s0 / 3) * 3;
                    e0 = ((e0 + 2) / 3 * 3).min(len);
                }
                for b in &mut bytes[s0..e0] {
                    *b = b'-';
                }
            }
            (tid.clone(), String::from_utf8_lossy(&bytes).into_owned())
        })
        .collect()
}

/// Returns `true` when a two-category FreeRate (`+R2`) model exhibits an extreme bimodal spike
/// (`r2 / r1 >= 20.0` concentrated in `<= 20%` of sites), characteristic of mixed splice exons.
pub fn has_bimodal_freerate_isoform_signature(r1: f64, r2: f64, w2: f64) -> bool {
    r1.is_finite()
        && r2.is_finite()
        && w2.is_finite()
        && r1 > 0.0
        && r2 / r1 >= 20.0
        && w2 > 0.0
        && w2 <= 0.20
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fetch::read_multi_fasta_lossy_upper;
    use std::path::Path;

    fn repeat_motif(len: usize) -> String {
        let m = "ATGGCCTACGGTCCGCTGAAC";
        let mut s = String::with_capacity(len + m.len());
        while s.len() < len {
            s.push_str(m);
        }
        s.truncate(len);
        s
    }

    fn invert_segment(s: &str, start: usize, end: usize) -> String {
        let mut b = s.as_bytes().to_vec();
        let hi = end.min(b.len());
        for ch in &mut b[start..hi] {
            *ch = match *ch {
                b'A' => b'C',
                b'C' => b'G',
                b'G' => b'T',
                b'T' => b'A',
                other => other,
            };
        }
        String::from_utf8(b).expect("ascii")
    }

    #[test]
    fn test_detect_and_mask_five_prime_isoform() {
        let core = repeat_motif(600);
        let alt5 = invert_segment(&core, 0, 21);
        let seqs = vec![
            ("T1".into(), core.clone()),
            ("T2".into(), core.clone()),
            ("T3".into(), core.clone()),
            ("T4".into(), core.clone()),
            ("HYP".into(), alt5),
        ];
        let rep = detect_terminal_splice_isoforms(&seqs, &SpliceIsoformQcConfig::default());
        assert_eq!(rep.affected_taxa, vec!["HYP".to_string()]);
        assert!(rep.alerts.iter().any(|a| a.side == IsoformSide::FivePrime));
        assert!(rep.alerts.iter().all(|a| a.side != IsoformSide::ThreePrime));

        let masked = mask_terminal_splice_isoforms(&seqs, &rep.alerts, true);
        let hyp_masked = &masked[4].1;
        assert!(hyp_masked.starts_with("---------------------"));
        assert_eq!(&hyp_masked[21..], &core[21..]);
        assert_eq!(masked[0].1, core);
    }

    #[test]
    fn test_detect_and_mask_three_prime_isoform() {
        let core = repeat_motif(900);
        let alt3 = invert_segment(&core, 762, 900);
        let seqs = vec![
            ("T1".into(), core.clone()),
            ("T2".into(), core.clone()),
            ("T3".into(), core.clone()),
            ("T4".into(), core.clone()),
            ("ALT".into(), alt3),
        ];
        let rep = detect_terminal_splice_isoforms(&seqs, &SpliceIsoformQcConfig::default());
        assert_eq!(rep.affected_taxa, vec!["ALT".to_string()]);
        let a = rep
            .alerts
            .iter()
            .find(|x| x.side == IsoformSide::ThreePrime)
            .expect("3' alert");
        assert!(a.core_identity > 0.99);
        assert!(a.terminal_identity < 0.05);
        assert!(a.divergent_sites >= 120);

        let masked = mask_terminal_splice_isoforms(&seqs, &rep.alerts, true);
        assert_eq!(&masked[4].1[..762], &core[..762]);
        assert!(masked[4].1[762..].bytes().all(|b| b == b'-'));
    }

    #[test]
    fn test_clean_orthologs_produce_zero_alerts() {
        let base = repeat_motif(600);
        let mut s2 = base.clone().into_bytes();
        s2[30] = if s2[30] == b'A' { b'G' } else { b'A' };
        s2[300] = if s2[300] == b'C' { b'T' } else { b'C' };
        let seqs = vec![
            ("T1".into(), base.clone()),
            ("T2".into(), String::from_utf8(s2).expect("ascii")),
            ("T3".into(), base.clone()),
            ("T4".into(), base),
        ];
        let rep = detect_terminal_splice_isoforms(&seqs, &SpliceIsoformQcConfig::default());
        assert!(!rep.has_alerts());
        assert!(rep.affected_taxa.is_empty());
    }

    #[test]
    fn test_bimodal_freerate_isoform_signature() {
        assert!(has_bimodal_freerate_isoform_signature(0.131, 8.035, 0.11));
        assert!(!has_bimodal_freerate_isoform_signature(0.5, 2.5, 0.25));
        assert!(!has_bimodal_freerate_isoform_signature(0.1, 8.0, 0.50));
        assert!(!has_bimodal_freerate_isoform_signature(0.0, 8.0, 0.10));
        assert!(!has_bimodal_freerate_isoform_signature(f64::NAN, 8.0, 0.10));
    }

    #[test]
    fn test_empirical_preprint44_tmc1_vs_clean_loci() {
        let fa_path = Path::new(
            "runs/runie-native-cetacea-prestin-44/alignments/cetacea_prestin_64taxa_supermatrix.fasta",
        );
        let pm_path = Path::new(
            "runs/runie-native-cetacea-prestin-44/trees/partitioned_modeltest_summary.json",
        );
        if !fa_path.is_file() || !pm_path.is_file() {
            return;
        }
        let pm_txt = std::fs::read_to_string(pm_path).expect("read pm");
        let pm: serde_json::Value = serde_json::from_str(&pm_txt).expect("parse pm");
        let recs = read_multi_fasta_lossy_upper(fa_path);
        let Some(loci) = pm["per_locus_models"].as_array() else {
            return;
        };

        let slice_locus = |name: &str| -> Vec<(String, String)> {
            let loc = loci
                .iter()
                .find(|l| l["locus_name"].as_str().unwrap_or("") == name)
                .expect("locus");
            let s0 = loc["start_col_1based"].as_u64().unwrap() as usize - 1;
            let e0 = loc["end_col_1based"].as_u64().unwrap() as usize;
            recs.iter()
                .filter_map(|(hdr, seq)| {
                    if seq.len() < e0 {
                        return None;
                    }
                    let slice = &seq[s0..e0];
                    let valid = slice
                        .bytes()
                        .filter(|b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                        .count();
                    if valid * 2 < (e0 - s0) {
                        return None;
                    }
                    let tid = hdr.split('|').next().unwrap_or(hdr).trim().to_string();
                    Some((tid, slice.to_string()))
                })
                .collect()
        };

        let cfg = SpliceIsoformQcConfig::default();
        let tmc1_rep = detect_terminal_splice_isoforms(&slice_locus("TMC1"), &cfg);
        let tmc1_3p = tmc1_rep
            .alerts
            .iter()
            .filter(|a| a.side == IsoformSide::ThreePrime)
            .count();
        assert!(
            tmc1_3p >= 8,
            "Expected >=8 TMC1 3'-isoform taxa, got {:?}",
            tmc1_rep.summary_strings()
        );
        // EPAS1 empirically contains 5 non-ATG 5'-terminal exon/UTR overhangs (cols 1-30)
        // snapping into 99% identical CDS at col 25, with zero 3'-terminal alerts.
        let epas1_rep = detect_terminal_splice_isoforms(&slice_locus("EPAS1/HIF-2a"), &cfg);
        assert!(
            epas1_rep
                .alerts
                .iter()
                .filter(|a| a.side == IsoformSide::FivePrime)
                .count()
                >= 5,
            "Expected >=5 genuine EPAS1 5'-terminal alerts, got {:?}",
            epas1_rep.summary_strings()
        );
        assert!(
            epas1_rep
                .alerts
                .iter()
                .all(|a| a.side != IsoformSide::ThreePrime),
            "Expected 0 EPAS1 3'-terminal alerts, got {:?}",
            epas1_rep.summary_strings()
        );
        for clean_name in ["SLC26A5/Prestin", "FOXP2", "COX1"] {
            let rep = detect_terminal_splice_isoforms(&slice_locus(clean_name), &cfg);
            assert!(
                !rep.has_alerts(),
                "Expected 0 terminal isoform alerts on clean locus {}, got {:?}",
                clean_name,
                rep.summary_strings()
            );
        }
    }
}
