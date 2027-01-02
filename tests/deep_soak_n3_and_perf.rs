//! Deep Soak Test Suite: `n=3` / Small-Dataset Edge Cases, Algorithmic Accuracy & `O(n)` Scaling Profiler.
//!
//! Designed to run under `cargo test --release --test deep_soak_n3_and_perf -- --nocapture`
//! on dedicated Colab CPU compute (`runie-soak-cpu`) with zero network calls and deterministic PRNG.

use bio_suite::coalescent::{
    compute_abba_baba_patterson_d, compute_coalescent_units_branch_length,
    compute_local_posterior_probability, run_native_quartet_coalescent,
};
use bio_suite::codon_selection::{
    compute_mean_pairwise_ng86, run_native_codon_selection, CodonModelSpace,
};
use bio_suite::complexity::{
    compute_dna_walk_dfa, compute_dna_walk_hurst, compute_zdna_propensity, kmer_shannon_entropy,
    lempel_ziv_76, scan_g4hunter,
};
use bio_suite::empirical_inference_util::{
    solve_empirical_lsd2_from_ml_tree, EmpiricalCalibrationSpec,
};
use bio_suite::fetch::FastaRecord;
use bio_suite::haplotype::{
    analyze_haplotype_clusters_prealigned, compute_haplotype_kcore_and_betweenness,
};
use bio_suite::mafft_native::{
    align_sequences_mafft_native_with_config, normalize_strand_polarity_mafft, MafftNativeConfig,
    MafftNativeStrategy,
};
use bio_suite::partitioned_modeltest::{
    infer_partitioned_supermatrix_ml_with_bootstrap, PartitionLocusInput,
};
use bio_suite::prng_util::splitmix64;
use bio_suite::rna_fold::{fold_rna_native, Turner2004Params};
use bio_suite::splice_isoform_util::{
    detect_terminal_splice_isoforms, mask_terminal_splice_isoforms, SpliceIsoformQcConfig,
};
use bio_suite::super_blast::{
    compute_symmetric_pairwise_matrix, reverse_complement_nt, super_blast_pair,
    validate_sequences_for_msa,
};
use bio_suite::tree_builder::{
    audit_jc_nj_mismatch_on_ml_tree, infer_native_ml_gene_tree,
    infer_native_ml_tree_with_bootstrap, PhyloRunModel,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    splitmix64(*state)
}

fn rand_dna(len: usize, seed: &mut u64) -> String {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut s = String::with_capacity(len);
    for _ in 0..len {
        let r = next_u64(seed);
        s.push(BASES[(r & 3) as usize] as char);
    }
    s
}

fn rand_coding_dna(codons: usize, seed: &mut u64) -> String {
    // Sense codons avoiding universal/vert-mito/invert-mito stop codons (TAA, TAG, TGA, AGA, AGG)
    let bases = ['A', 'C', 'G', 'T'];
    let mut out = String::with_capacity(codons * 3);
    while out.len() < codons * 3 {
        let r = next_u64(seed);
        let c1 = bases[(r & 3) as usize];
        let c2 = bases[((r >> 2) & 3) as usize];
        let c3 = bases[((r >> 4) & 3) as usize];
        let mut buf = [0u8; 3];
        buf[0] = c1 as u8;
        buf[1] = c2 as u8;
        buf[2] = c3 as u8;
        if matches!(&buf, b"TAA" | b"TAG" | b"TGA" | b"AGA" | b"AGG") {
            continue;
        }
        out.push(c1);
        out.push(c2);
        out.push(c3);
    }
    out
}

fn mutate_dna(src: &str, p_mut: f64, seed: &mut u64) -> String {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut out = String::with_capacity(src.len());
    for ch in src.bytes() {
        let u = (next_u64(seed) >> 11) as f64 / ((1u64 << 53) as f64);
        if u < p_mut {
            let mut nb = BASES[(next_u64(seed) & 3) as usize];
            if nb == ch {
                nb = BASES[((next_u64(seed) & 3) as usize + 1) & 3];
            }
            out.push(nb as char);
        } else {
            out.push(ch as char);
        }
    }
    out
}

fn mutate_coding_syn_or_nonsyn(src: &str, nonsyn_prob: f64, mut_prob: f64, seed: &mut u64) -> String {
    let mut out = src.as_bytes().to_vec();
    let bases = [b'A', b'C', b'G', b'T'];
    let n_codons = out.len() / 3;
    for c in 0..n_codons {
        let u = (next_u64(seed) >> 11) as f64 / ((1u64 << 53) as f64);
        if u >= mut_prob {
            continue;
        }
        let u2 = (next_u64(seed) >> 11) as f64 / ((1u64 << 53) as f64);
        let pos = if u2 < nonsyn_prob { c * 3 + 1 } else { c * 3 + 2 };
        let old = out[pos];
        let mut nb = bases[(next_u64(seed) & 3) as usize];
        if nb == old {
            nb = if old == b'A' { b'G' } else { b'A' };
        }
        let mut cand = [out[c * 3], out[c * 3 + 1], out[c * 3 + 2]];
        cand[pos - c * 3] = nb;
        if matches!(&cand, b"TAA" | b"TAG" | b"TGA" | b"AGA" | b"AGG") {
            continue;
        }
        out[pos] = nb;
    }
    String::from_utf8(out).unwrap()
}

fn mk_rec(id: &str, fam: &str, seq: &str) -> FastaRecord {
    FastaRecord {
        id: id.to_string(),
        accession: format!("ACC_{}", id),
        taxon: format!("Taxon {}", id),
        common_name: String::new(),
        family: fam.to_string(),
        gene: "COI".to_string(),
        description: id.to_string(),
        sequence: seq.to_string(),
        cached_from_disk: false,
    }
}

fn record_outcome(bucket: &mut Vec<String>, label: &str, res: Result<Result<String, String>, Box<dyn std::any::Any + Send>>) {
    match res {
        Ok(Ok(note)) => {
            println!("  [PASS] {:52} -> {}", label, note);
        }
        Ok(Err(e)) => {
            let line = format!("[FINDING:ERR] {} -> {}", label, e);
            println!("  {}", line);
            bucket.push(line);
        }
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic".to_string());
            let line = format!("[FINDING:PANIC] {} -> {}", label, msg);
            println!("  {}", line);
            bucket.push(line);
        }
    }
}

#[test]
fn soak_suite_a_n3_minimal_taxa() {
    println!("\n================ SOAK SUITE A: n=3 MINIMAL TAXA & ADVERSARIAL INPUTS ================");
    let mut findings: Vec<String> = Vec::new();
    let mut seed = 0x50A4_0003_u64;

    let base300 = rand_dna(300, &mut seed);
    let m1 = mutate_dna(&base300, 0.05, &mut seed);
    let m2 = mutate_dna(&base300, 0.12, &mut seed);
    let mut one_snp = base300.clone();
    one_snp.replace_range(50..51, if &base300[50..51] == "A" { "G" } else { "A" });
    let rc1 = reverse_complement_nt(&m1, false);
    let gap_heavy = format!("{}{}{}", "-".repeat(120), &m1[120..210], "N".repeat(90));
    let all_n = "N".repeat(120);
    let cod_base = rand_coding_dna(100, &mut seed);
    let cod_m1 = mutate_coding_syn_or_nonsyn(&cod_base, 0.25, 0.15, &mut seed);
    let cod_m2 = mutate_coding_syn_or_nonsyn(&cod_base, 0.25, 0.20, &mut seed);
    let cod_stop = format!("{}TAA{}", &cod_base[..60], &cod_base[63..]);

    // 1. MAFFT-native on n=3 (normal, identical, 1-SNP, revcomp, heavy-gap, short)
    for (case, seqs) in [
        ("n3_divergent", vec![base300.clone(), m1.clone(), m2.clone()]),
        ("n3_identical", vec![base300.clone(), base300.clone(), base300.clone()]),
        ("n3_one_snp", vec![base300.clone(), base300.clone(), one_snp.clone()]),
        ("n3_revcomp", vec![base300.clone(), rc1.clone(), m2.clone()]),
        ("n3_gap_heavy", vec![base300.clone(), gap_heavy.clone(), m2.clone()]),
        ("n3_all_n", vec![all_n.clone(), all_n.clone(), base300.clone()]),
        ("n3_short_9bp", vec!["ATGCCCGGG".to_string(), "ATGCCCTGG".to_string(), "ATGAAAGGG".to_string()]),
    ] {
        let recs: Vec<FastaRecord> = seqs
            .iter()
            .enumerate()
            .map(|(i, s)| mk_rec(&format!("T{}", i + 1), "F1", s))
            .collect();
        let cfg = MafftNativeConfig {
            strategy: MafftNativeStrategy::Auto,
            ..Default::default()
        };
        let r = catch_unwind(AssertUnwindSafe(|| {
            let (_lbl, aligned, tel) = align_sequences_mafft_native_with_config(&recs, &cfg);
            let cols = aligned.first().map(|a| a.aligned_seq.len()).unwrap_or(0);
            let eq = aligned.len() == 3 && aligned.iter().all(|a| a.aligned_seq.len() == cols);
            if !eq {
                return Err(format!("ragged or dropped alignment: n={} cols={}", aligned.len(), cols));
            }
            Ok(format!("n={} cols={} strategy={}", aligned.len(), cols, tel.resolved_strategy))
        }));
        record_outcome(&mut findings, &format!("mafft_native/{}", case), r);
    }

    // 1b. Strand polarity on n=3
    {
        let r = catch_unwind(AssertUnwindSafe(|| {
            let raw = vec![base300.as_bytes().to_vec(), rc1.as_bytes().to_vec(), m2.as_bytes().to_vec()];
            let (norm, flips) = normalize_strand_polarity_mafft(&raw);
            if norm.len() != 3 || flips.len() != 3 {
                return Err(format!("bad lens: {} {}", norm.len(), flips.len()));
            }
            Ok(format!("flips={:?}", flips))
        }));
        record_outcome(&mut findings, "mafft_native/normalize_strand_n3", r);
    }

    // 2. tree_builder on n=3 (ML gene tree + ML+bootstrap)
    let labels3 = vec!["T1".to_string(), "T2".to_string(), "T3".to_string()];
    for (case, seqs) in [
        ("n3_divergent", vec![base300.clone(), m1.clone(), m2.clone()]),
        ("n3_identical", vec![base300.clone(), base300.clone(), base300.clone()]),
        ("n3_one_snp", vec![base300.clone(), base300.clone(), one_snp.clone()]),
        ("n3_all_n", vec![all_n.clone(), all_n.clone(), all_n.clone()]),
        ("n3_short_9bp", vec!["ATGCCCGGG".to_string(), "ATGCCCTGG".to_string(), "ATGAAAGGG".to_string()]),
    ] {
        let r1 = catch_unwind(AssertUnwindSafe(|| {
            let m = infer_native_ml_gene_tree(&seqs, &labels3, PhyloRunModel::GtrInvGamma4Full);
            if !m.ln_l.is_finite() {
                return Err(format!("non-finite lnL={} nwk={}", m.ln_l, m.newick_tree));
            }
            Ok(format!("lnL={:.3} nwk_len={}", m.ln_l, m.newick_tree.len()))
        }));
        record_outcome(&mut findings, &format!("tree_builder::ml_gene_tree/{}", case), r1);

        let r2 = catch_unwind(AssertUnwindSafe(|| {
            let (m, b) = infer_native_ml_tree_with_bootstrap(
                &seqs,
                &labels3,
                PhyloRunModel::HkyInvGamma4,
                50,
                42,
            )?;
            if !m.ln_l.is_finite() || !b.mean_split_support_pct.is_finite() {
                return Err(format!("non-finite lnL={} boot={}", m.ln_l, b.mean_split_support_pct));
            }
            Ok(format!("lnL={:.3} boot={:.1}% self_cons={}", m.ln_l, b.mean_split_support_pct, b.estimator_self_consistent))
        }));
        record_outcome(&mut findings, &format!("tree_builder::ml_boot/{}", case), r2);
    }

    // 2b. audit_jc_nj_mismatch_on_ml_tree on n=3
    {
        let r = catch_unwind(AssertUnwindSafe(|| {
            let seqs = vec![base300.clone(), m1.clone(), m2.clone()];
            let d = audit_jc_nj_mismatch_on_ml_tree(&seqs, &labels3, "(T1:0.1,T2:0.1,T3:0.1);", false);
            Ok(format!("jc_mismatch_ok={} val={:.4}", d.is_finite(), d))
        }));
        record_outcome(&mut findings, "tree_builder::audit_jc_nj_mismatch/n3", r);
    }

    // 3. partitioned_modeltest on n=3 (expected graceful Err or exact 3-taxon support)
    {
        let seqs3 = vec![base300.clone(), m1.clone(), m2.clone()];
        let parts = vec![
            PartitionLocusInput {
                locus_name: "L1".to_string(),
                locus_class: "Nuclear CDS".to_string(),
                protein_coding: true,
                is_nuclear: true,
                start_col_1based: 1,
                end_col_1based: 150,
            },
            PartitionLocusInput {
                locus_name: "L2".to_string(),
                locus_class: "Mito PCG".to_string(),
                protein_coding: true,
                is_nuclear: false,
                start_col_1based: 151,
                end_col_1based: 300,
            },
        ];
        let r = catch_unwind(AssertUnwindSafe(|| {
            let res = infer_partitioned_supermatrix_ml_with_bootstrap(&seqs3, &labels3, &parts, 50, 7)?;
            Ok(format!("lnL={:.2} parts={}", res.partitioned_ln_l, res.n_partitions))
        }));
        record_outcome(&mut findings, "partitioned_modeltest/n3_2loci", r);
    }

    // 4. coalescent on n=3
    {
        let gts = vec!["(T1:0.1,(T2:0.1,T3:0.1):0.1);".to_string()];
        let r = catch_unwind(AssertUnwindSafe(|| {
            let (res, _, _) = run_native_quartet_coalescent("n3", &gts)?;
            Ok(format!("q={:.3}", res.normalized_quartet_score))
        }));
        record_outcome(&mut findings, "coalescent::quartet_msc/n3", r);
    }

    // 5. codon_selection on n=3 (divergent, identical, internal-stop, short 9bp)
    for (case, seqs) in [
        ("n3_divergent_gc1", vec![("T1".into(), cod_base.clone()), ("T2".into(), cod_m1.clone()), ("T3".into(), cod_m2.clone())]),
        ("n3_identical_gc1", vec![("T1".into(), cod_base.clone()), ("T2".into(), cod_base.clone()), ("T3".into(), cod_base.clone())]),
        ("n3_internal_stop_gc1", vec![("T1".into(), cod_base.clone()), ("T2".into(), cod_stop.clone()), ("T3".into(), cod_m2.clone())]),
        ("n3_short_9bp_gc1", vec![("T1".into(), "ATGGCCGAA".into()), ("T2".into(), "ATGGCAGAA".into()), ("T3".into(), "ATGGCCAAA".into())]),
    ] {
        let r = catch_unwind(AssertUnwindSafe(|| {
            let res = run_native_codon_selection(
                &seqs,
                "(T1:0.05,T2:0.05,T3:0.05);",
                1,
                true,
                &|_| "dom".to_string(),
            );
            if !res.m0_lnl.is_finite() || !res.m0_omega.is_finite() {
                return Err(format!("non-finite m0_lnl={} m0_omega={}", res.m0_lnl, res.m0_omega));
            }
            if case == "n3_identical_gc1" && (res.m0_omega - 1.0).abs() > 1e-6 {
                return Err(format!("identical codon alignment drifted to omega={} (expected 1.0)", res.m0_omega));
            }
            Ok(format!("m0_lnl={:.2} m0_w={:.4} m2a_lnl={:.2} beb95={}", res.m0_lnl, res.m0_omega, res.m2a_lnl, res.beb_sites_p95_count))
        }));
        record_outcome(&mut findings, &format!("codon_selection/{}", case), r);
    }

    // 6. haplotype on n=3 (identical, 1-SNP, 3-unique, short)
    for (case, seqs) in [
        ("n3_identical", vec![base300.clone(), base300.clone(), base300.clone()]),
        ("n3_one_snp", vec![base300.clone(), base300.clone(), one_snp.clone()]),
        ("n3_three_unique", vec![base300.clone(), m1.clone(), m2.clone()]),
        ("n3_all_n", vec![all_n.clone(), all_n.clone(), all_n.clone()]),
    ] {
        let recs: Vec<FastaRecord> = seqs
            .iter()
            .enumerate()
            .map(|(i, s)| mk_rec(&format!("H{}", i + 1), &format!("Pop{}", i + 1), s))
            .collect();
        let r = catch_unwind(AssertUnwindSafe(|| {
            let rep = analyze_haplotype_clusters_prealigned("soak_n3", "Soak n=3", &recs, 3);
            let (kmax, hubs) = compute_haplotype_kcore_and_betweenness(&rep.haplotypes, &rep.msn_edges);
            let dm = &rep.diversity_metrics;
            let bad_pi = !dm.nucleotide_diversity_pi.is_finite();
            let bad_hd = !dm.haplotype_diversity_hd.is_finite();
            let bad_d = !dm.tajimas_d.is_finite();
            if bad_pi || bad_hd || bad_d {
                return Err(format!("non-finite stats pi={} hd={} D={}", dm.nucleotide_diversity_pi, dm.haplotype_diversity_hd, dm.tajimas_d));
            }
            if dm.tajimas_d.abs() > 1e-9 {
                return Err(format!("Tajima's D must be 0.0 (undefined) for n=3, got {}", dm.tajimas_d));
            }
            Ok(format!("H={} clusters={} edges={} pi={:.4} Hd={:.4} D={:.3} kmax={} hubs={}", rep.haplotypes.len(), rep.clusters.len(), rep.msn_edges.len(), dm.nucleotide_diversity_pi, dm.haplotype_diversity_hd, dm.tajimas_d, kmax, hubs.len()))
        }));
        record_outcome(&mut findings, &format!("haplotype/{}", case), r);
    }

    // 7. super_blast on n=3 + adversarial edge cases
    {
        let cands = vec![("T1".into(), base300.clone()), ("T2".into(), rc1.clone()), ("T3".into(), all_n.clone())];
        let r = catch_unwind(AssertUnwindSafe(|| {
            let val = validate_sequences_for_msa("T1", &base300, &cands, 70.0, 60.0);
            let mat = compute_symmetric_pairwise_matrix(&cands);
            let (_, _, hsp) = super_blast_pair("T1", &base300, "T2", &rc1);
            let bad_k2p = mat.k2p_distance_matrix.iter().flatten().any(|v| !v.is_finite());
            if bad_k2p {
                return Err("non-finite value in K2P matrix".to_string());
            }
            for i in 0..3 {
                if (mat.pct_identity_matrix[i][i] - 100.0).abs() > 1e-6 {
                    return Err(format!("diagonal id[{}]={} != 100", i, mat.pct_identity_matrix[i][i]));
                }
                if mat.k2p_distance_matrix[i][i].abs() > 1e-6 {
                    return Err(format!("diagonal k2p[{}]={} != 0", i, mat.k2p_distance_matrix[i][i]));
                }
                for j in (i + 1)..3 {
                    if (mat.pct_identity_matrix[i][j] - mat.pct_identity_matrix[j][i]).abs() > 1e-9
                        || (mat.k2p_distance_matrix[i][j] - mat.k2p_distance_matrix[j][i]).abs() > 1e-9
                        || (mat.bit_score_matrix[i][j] - mat.bit_score_matrix[j][i]).abs() > 1e-9
                    {
                        return Err(format!("asymmetric matrix entry ({}, {})", i, j));
                    }
                }
            }
            // Empty, 1-bp, all-gap/N, palindrome, 35-bp deletion
            let (_, _, h_empty) = super_blast_pair("e1", "", "e2", "");
            let (_, _, h_1eq) = super_blast_pair("a1", "A", "a2", "A");
            let (_, _, h_1ne) = super_blast_pair("a1", "A", "g2", "G");
            let (_, _, h_gap) = super_blast_pair("g1", "---NNN---", "g2", &base300);
            let half = &base300[..120];
            let pal = format!("{}{}", half, reverse_complement_nt(half, false));
            let (_, _, h_pal) = super_blast_pair("p1", &pal, "p2", &pal);
            let del35 = format!("{}{}", &base300[..120], &base300[155..]);
            let (_, _, h_del) = super_blast_pair("d1", &base300, "d2", &del35);
            if !h_empty.bit_score.is_finite()
                || !h_1eq.bit_score.is_finite()
                || !h_1ne.bit_score.is_finite()
                || !h_gap.bit_score.is_finite()
                || (h_pal.pct_identity - 100.0).abs() > 1e-6
                || h_del.gap_bases < 35
            {
                return Err(format!(
                    "edge check failed: pal_id={} del_gaps={}",
                    h_pal.pct_identity, h_del.gap_bases
                ));
            }
            Ok(format!(
                "val_n={} rc_rescued={} hsp_pid={:.1}% pal_id={:.1}% del_gaps={}",
                val.len(),
                val.iter().filter(|v| v.reverse_complement_rescued).count(),
                hsp.pct_identity,
                h_pal.pct_identity,
                h_del.gap_bases
            ))
        }));
        record_outcome(&mut findings, "super_blast/n3_revcomp_alln_adv", r);
    }

    // 8. splice_isoform_util on n=3
    {
        let mut alt = base300.clone();
        let tail = mutate_dna(&base300[264..], 0.9, &mut seed);
        alt.replace_range(264.., &tail);
        let seqs = vec![("T1".into(), base300.clone()), ("T2".into(), base300.clone()), ("T3".into(), alt)];
        let cfg = SpliceIsoformQcConfig::default();
        let r = catch_unwind(AssertUnwindSafe(|| {
            let rep = detect_terminal_splice_isoforms(&seqs, &cfg);
            let masked = mask_terminal_splice_isoforms(&seqs, &rep.alerts, cfg.is_coding);
            Ok(format!("alerts={} masked_n={}", rep.alerts.len(), masked.len()))
        }));
        record_outcome(&mut findings, "splice_isoform_util/n3_terminal_exon", r);
    }

    // 9. complexity edge cases (empty, 1bp, 3bp, homopolymer)
    for (case, s) in [
        ("empty", ""),
        ("1bp", "A"),
        ("3bp", "ATG"),
        ("homopolymer_100", &"G".repeat(100)),
        ("dna300", base300.as_str()),
    ] {
        let b = s.as_bytes();
        let r = catch_unwind(AssertUnwindSafe(|| {
            let h = kmer_shannon_entropy(b, 3);
            let (lz, lzn) = lempel_ziv_76(b);
            let dfa = compute_dna_walk_dfa(b);
            let hurst = compute_dna_walk_hurst(b);
            let (g4m, g4n) = scan_g4hunter(b, 25, 1.5);
            let zd = compute_zdna_propensity(b);
            if !h.is_finite() || !lzn.is_finite() || !dfa.is_finite() || !hurst.is_finite() || !g4m.is_finite() || !zd.is_finite() {
                return Err(format!("non-finite: h={} lz={} dfa={} hurst={} g4={} zd={}", h, lzn, dfa, hurst, g4m, zd));
            }
            Ok(format!("H={:.3} lz={} dfa={:.3} hurst={:.3} g4={} zd={:.3}", h, lz, dfa, hurst, g4n, zd))
        }));
        record_outcome(&mut findings, &format!("complexity/{}", case), r);
    }

    // 10. rna_fold edge cases
    let tparams = Turner2004Params::load_default();
    for (case, s) in [
        ("empty", ""),
        ("3nt", "AUG"),
        ("hairpin_20nt", "GGGAAACCCUUUGGGAAACCC"),
        ("all_n_16nt", "NNNNNNNNNNNNNNNN"),
    ] {
        let r = catch_unwind(AssertUnwindSafe(|| {
            let res = fold_rna_native(s, &tparams, false);
            if !res.mfe_kcal.is_finite() {
                return Err(format!("non-finite mfe={}", res.mfe_kcal));
            }
            Ok(format!("mfe={:.2} db_len={}", res.mfe_kcal, res.mfe_structure.len()))
        }));
        record_outcome(&mut findings, &format!("rna_fold/{}", case), r);
    }

    println!("--- SOAK SUITE A SUMMARY: {} finding(s) ---", findings.len());
    for f in &findings {
        println!("  {}", f);
    }
}

#[test]
fn soak_suite_b_small_n_adversarial_accuracy() {
    println!("\n================ SOAK SUITE B: SMALL-N ADVERSARIAL & MATHEMATICAL ACCURACY ================");
    let mut findings: Vec<String> = Vec::new();
    let mut seed = 0x50A4_0004_u64;

    // 1. LPP & CU extreme bounds
    let lpp_cases = [
        ("zero", 0.0, 0.0, 0.0),
        ("huge_winner", 1e9, 0.0, 0.0),
        ("equal_3way", 100.0, 100.0, 100.0),
        ("negative_input", -5.0, 10.0, 10.0),
        ("nan_input", f64::NAN, 10.0, 10.0),
    ];
    for (lbl, f1, f2, f3) in lpp_cases {
        let p = compute_local_posterior_probability(f1, f2, f3);
        let ok = p.is_finite() && (0.0..=1.0).contains(&p);
        println!("  [{}] lpp/{:<16} -> {:.6}", if ok { "PASS" } else { "FIND" }, lbl, p);
        if !ok {
            findings.push(format!("[FINDING:BOUNDS] lpp/{} -> {}", lbl, p));
        }
    }
    for (lbl, q1, eff_n) in [
        ("q0", 0.0, 20.0),
        ("q_third", 1.0 / 3.0, 20.0),
        ("q1", 1.0, 20.0),
        ("q1_n0", 1.0, 0.0),
        ("q_nan", f64::NAN, 20.0),
    ] {
        let cu = compute_coalescent_units_branch_length(q1, eff_n);
        let ok = cu.is_finite() && cu >= 0.0;
        println!("  [{}] cu/{:<17} -> {:.6}", if ok { "PASS" } else { "FIND" }, lbl, cu);
        if !ok {
            findings.push(format!("[FINDING:BOUNDS] cu/{} -> {}", lbl, cu));
        }
    }

    // 2. ABBA-BABA analytical check: pure ABBA => D = +1.0, pure BABA => D = -1.0, equal => D = 0.0
    {
        let p1 = b"AAAAAAAAAACCCCCCCCCC";
        let p2 = b"CCCCCCCCCCAAAAAAAAAA";
        let p3 = b"CCCCCCCCCCAAAAAAAAAA";
        let og = b"AAAAAAAAAAAAAAAAAAAA";
        let r = compute_abba_baba_patterson_d("sym", "P1", p1, "P2", p2, "P3", p3, "OG", og, "test");
        println!("  [{}] abba_baba/pure_abba -> abba={} baba={} D={:.4}", if (r.patterson_d_stat - 1.0).abs() < 1e-6 { "PASS" } else { "FIND" }, r.abba_shared_p2_p3_sites, r.baba_shared_p1_p3_sites, r.patterson_d_stat);
        if (r.patterson_d_stat - 1.0).abs() >= 1e-6 {
            findings.push(format!("[FINDING:ACC] abba_baba/pure_abba D={}", r.patterson_d_stat));
        }
    }

    // 3. Quartet MSC n=4 exact resolution
    {
        let gts = vec![
            "((A:0.1,B:0.1):0.2,(C:0.1,D:0.1):0.2);".to_string(),
            "((A:0.1,B:0.1):0.2,(C:0.1,D:0.1):0.2);".to_string(),
            "((A:0.1,C:0.1):0.2,(B:0.1,D:0.1):0.2);".to_string(),
        ];
        let r = catch_unwind(AssertUnwindSafe(|| {
            let (res, _, _) = run_native_quartet_coalescent("n4_2to1", &gts)?;
            Ok(format!("q={:.4} lpp_mean={:.4} nwk={}", res.normalized_quartet_score, res.mean_local_posterior_pp1, res.species_tree_newick))
        }));
        record_outcome(&mut findings, "coalescent::quartet_msc/n4_2to1", r);
    }

    // 4. Partitioned ModelTest rate normalization on n=4, 3 loci
    {
        let base = rand_dna(600, &mut seed);
        let s1 = base.clone();
        let s2 = mutate_dna(&base, 0.04, &mut seed);
        let s3 = mutate_dna(&base, 0.14, &mut seed);
        let s4 = mutate_dna(&base, 0.16, &mut seed);
        let labels = vec!["A".into(), "B".into(), "C".into(), "D".into()];
        let parts = vec![
            PartitionLocusInput { locus_name: "L1".into(), locus_class: "Nuclear".into(), protein_coding: true, is_nuclear: true, start_col_1based: 1, end_col_1based: 200 },
            PartitionLocusInput { locus_name: "L2".into(), locus_class: "Nuclear".into(), protein_coding: true, is_nuclear: true, start_col_1based: 201, end_col_1based: 400 },
            PartitionLocusInput { locus_name: "L3".into(), locus_class: "Mito".into(), protein_coding: true, is_nuclear: false, start_col_1based: 401, end_col_1based: 600 },
        ];
        let r = catch_unwind(AssertUnwindSafe(|| {
            let res = infer_partitioned_supermatrix_ml_with_bootstrap(&[s1, s2, s3, s4], &labels, &parts, 80, 99)?;
            let w_sum: f64 = res.per_locus_models.iter().map(|m| m.length_bp as f64 * m.proportional_rate_r).sum();
            let avg_r = w_sum / (res.total_sites as f64);
            if (avg_r - 1.0).abs() > 0.02 {
                return Err(format!("weighted mean rate r_bar={:.6} != 1.0", avg_r));
            }
            Ok(format!("lnL={:.2} dlnL={:.2} r_bar={:.6} dBIC={:.2}", res.partitioned_ln_l, res.delta_ln_l_partitioned_minus_unpartitioned, avg_r, res.delta_bic_partitioned_minus_unpartitioned))
        }));
        record_outcome(&mut findings, "partitioned_modeltest/n4_3loci_rate_norm", r);
    }

    // 5. Codon selection purifying vs positive across Genetic Codes 1, 2, 5, 11
    for icode in [1u8, 2u8, 5u8, 11u8] {
        let base = rand_coding_dna(120, &mut seed);
        let pur1 = mutate_coding_syn_or_nonsyn(&base, 0.05, 0.18, &mut seed);
        let pur2 = mutate_coding_syn_or_nonsyn(&base, 0.05, 0.22, &mut seed);
        let pur3 = mutate_coding_syn_or_nonsyn(&base, 0.05, 0.25, &mut seed);
        let seqs = vec![("T1".into(), base), ("T2".into(), pur1), ("T3".into(), pur2), ("T4".into(), pur3)];
        let r = catch_unwind(AssertUnwindSafe(|| {
            let space = CodonModelSpace::from_alignment(&seqs, icode);
            let (dn, ds, ng_w) = compute_mean_pairwise_ng86(&seqs, &space);
            let res = run_native_codon_selection(&seqs, "((T1:0.05,T2:0.05):0.05,(T3:0.05,T4:0.05):0.05);", icode, true, &|_| "d".into());
            if !res.m0_lnl.is_finite() || !res.m0_omega.is_finite() || res.m0_omega > 1.0 {
                return Err(format!("unexpected purifying omega={:.4} ng_w={:.4} dn={:.4} ds={:.4}", res.m0_omega, ng_w, dn, ds));
            }
            Ok(format!("code={} m0_w={:.4} ng_w={:.4} m0_lnl={:.2}", icode, res.m0_omega, ng_w, res.m0_lnl))
        }));
        record_outcome(&mut findings, &format!("codon_selection/purifying_n4_icode{}", icode), r);
    }

    // 6. Haplotype reticulate square n=4
    {
        let a = "ACGTACGTACGTACGTACGTACGTACGTACGT";
        let b = "GCGTACGTACGTACGTACGTACGTACGTACGT";
        let c = "ACGTACGTACGTACGTCCGTACGTACGTACGT";
        let d = "GCGTACGTACGTACGTCCGTACGTACGTACGT";
        let recs = vec![mk_rec("A", "P1", a), mk_rec("B", "P2", b), mk_rec("C", "P3", c), mk_rec("D", "P4", d)];
        let r = catch_unwind(AssertUnwindSafe(|| {
            let rep = analyze_haplotype_clusters_prealigned("sq4", "Reticulate Square", &recs, 2);
            let dm = &rep.diversity_metrics;
            Ok(format!("H={} clusters={} edges={} pi={:.4} Hd={:.4}", rep.haplotypes.len(), rep.clusters.len(), rep.msn_edges.len(), dm.nucleotide_diversity_pi, dm.haplotype_diversity_hd))
        }));
        record_outcome(&mut findings, "haplotype/n4_reticulate_square", r);
    }

    // 7. empirical_inference_util::solve_empirical_lsd2_from_ml_tree on n=3 & n=4 (normal + degenerate zero-length cherry)
    {
        let gts_n4 = vec![
            "((A_T1:0.08,B_T2:0.06):0.04,(B_T3:0.05,B_T4:0.05):0.04);".to_string(),
            "((A_T1:0.08,B_T2:0.06):0.04,(B_T3:0.05,B_T4:0.05):0.04);".to_string(),
            "((A_T1:0.08,B_T3:0.06):0.04,(B_T2:0.05,B_T4:0.05):0.04);".to_string(),
        ];
        if let Ok((msc_n4, _, _)) = run_native_quartet_coalescent("lsd2_n4", &gts_n4) {
            let mk_cal = |id: &str, prefixes: Vec<&str>, lo: f64, hi: f64| EmpiricalCalibrationSpec {
                node_id: id.to_string(),
                clade_name: id.to_string(),
                sector_code: "[B]".to_string(),
                tip_prefixes: prefixes.into_iter().map(str::to_string).collect(),
                fossil_or_biogeo_anchor: "synthetic_fossil".to_string(),
                ci_min_ma: lo,
                ci_max_ma: hi,
                trophic_guild: "test".to_string(),
                key_enzymes_or_loci: "COI".to_string(),
                ecosystem_role: "test".to_string(),
            };
            let cals_n3 = vec![
                mk_cal("Node I", vec!["A_T1", "B_T2", "B_T3"], 45.0, 55.0),
            ];
            let r_n3 = catch_unwind(AssertUnwindSafe(|| {
                match solve_empirical_lsd2_from_ml_tree(
                    "(A_T1:0.05,B_T2:0.05,B_T3:0.02);",
                    &["A_T1".into(), "B_T2".into(), "B_T3".into()],
                    0b111,
                    &[],
                    &msc_n4,
                    &cals_n3,
                    600,
                    2027,
                ) {
                    Ok(s) => {
                        if !s.clock_rate_subs_per_myr.is_finite() || s.clock_rate_subs_per_myr <= 0.0 {
                            return Err(format!("non-finite/non-positive clock_rate={}", s.clock_rate_subs_per_myr));
                        }
                        for cn in &s.calibrated_nodes {
                            if !cn.age_ma.is_finite() || !(cn.ci_min_ma < cn.age_ma && cn.age_ma < cn.ci_max_ma) {
                                return Err(format!("bad CI on {}: {} [{}, {}]", cn.node_id, cn.age_ma, cn.ci_min_ma, cn.ci_max_ma));
                            }
                        }
                        Ok(format!("rate={:.6} q={:.4} nodes={}", s.clock_rate_subs_per_myr, s.lsd2_objective_q, s.calibrated_nodes.len()))
                    }
                    Err(e) => Ok(format!("clean Err: {}", e)),
                }
            }));
            record_outcome(&mut findings, "empirical_lsd2/n3_minimal", r_n3);

            let cals_n4 = vec![
                mk_cal("Node I", vec!["A_T1", "B_T2", "B_T3", "B_T4"], 80.0, 100.0),
                mk_cal("Node II", vec!["B_T2", "B_T3", "B_T4"], 40.0, 60.0),
            ];
            for (lbl, nwk) in [
                ("n4_normal", "(A_T1:0.08,(B_T2:0.04,(B_T3:0.03,B_T4:0.03):0.02):0.04);"),
                ("n4_zero_cherry", "(A_T1:0.08,(B_T2:0.0,(B_T3:0.0,B_T4:0.05):0.02):0.04);"),
            ] {
                let r_n4 = catch_unwind(AssertUnwindSafe(|| {
                    let s = solve_empirical_lsd2_from_ml_tree(
                        nwk,
                        &["A_T1".into(), "B_T2".into(), "B_T3".into(), "B_T4".into()],
                        0b1111,
                        &[],
                        &msc_n4,
                        &cals_n4,
                        600,
                        2028,
                    )?;
                    if !s.clock_rate_subs_per_myr.is_finite() || s.clock_rate_subs_per_myr <= 0.0 || s.timetree_newick.is_empty() {
                        return Err(format!("invalid LSD2 output rate={} nwk_len={}", s.clock_rate_subs_per_myr, s.timetree_newick.len()));
                    }
                    for cn in &s.calibrated_nodes {
                        if !cn.age_ma.is_finite() || !cn.ci_min_ma.is_finite() || !cn.ci_max_ma.is_finite() {
                            return Err(format!("non-finite node age on {}: {} [{}, {}]", cn.node_id, cn.age_ma, cn.ci_min_ma, cn.ci_max_ma));
                        }
                        if !(cn.ci_min_ma < cn.age_ma && cn.age_ma < cn.ci_max_ma) {
                            return Err(format!("CI not strictly enclosing age on {}: {} [{}, {}]", cn.node_id, cn.age_ma, cn.ci_min_ma, cn.ci_max_ma));
                        }
                    }
                    let summary_ages: Vec<String> = s.calibrated_nodes.iter().map(|c| format!("{}={:.2}[{:.2},{:.2}]", c.node_id, c.age_ma, c.ci_min_ma, c.ci_max_ma)).collect();
                    Ok(format!("rate={:.6} q={:.4} {}", s.clock_rate_subs_per_myr, s.lsd2_objective_q, summary_ages.join(" ")))
                }));
                record_outcome(&mut findings, &format!("empirical_lsd2/{}", lbl), r_n4);
            }
        }
    }

    // 8. Codon selection positive-selection synthetic ground truth (n=4, 120 codons: 50 bursts nonsyn, 70 conserved/syn)
    {
        let base = rand_coding_dna(120, &mut seed);
        let apply_mixed = |src: &str, s: &mut u64| -> String {
            let head = mutate_coding_syn_or_nonsyn(&src[..150], 1.0, 0.55, s);
            let tail = mutate_coding_syn_or_nonsyn(&src[150..], 0.0, 0.05, s);
            format!("{}{}", head, tail)
        };
        let p1 = apply_mixed(&base, &mut seed);
        let p2 = apply_mixed(&base, &mut seed);
        let p3 = apply_mixed(&base, &mut seed);
        let seqs = vec![("T1".into(), base), ("T2".into(), p1), ("T3".into(), p2), ("T4".into(), p3)];
        let r = catch_unwind(AssertUnwindSafe(|| {
            let space = CodonModelSpace::from_alignment(&seqs, 1);
            let (dn, ds, ng_w) = compute_mean_pairwise_ng86(&seqs, &space);
            let res = run_native_codon_selection(
                &seqs,
                "((T1:0.08,T2:0.08):0.06,(T3:0.08,T4:0.08):0.06);",
                1,
                true,
                &|_| "d".into(),
            );
            let lrt_1a_2a = 2.0 * (res.m2a_lnl - res.m1a_lnl);
            if !res.m0_omega.is_finite() || !res.m2a_omega2.is_finite() || !lrt_1a_2a.is_finite() {
                return Err(format!("non-finite positive selection metrics m0={} m2a_w2={} lrt={}", res.m0_omega, res.m2a_omega2, lrt_1a_2a));
            }
            if res.m0_omega <= 1.2 && res.m2a_omega2 <= 1.2 && lrt_1a_2a <= 0.0 {
                return Err(format!("missed positive selection signal: m0_w={:.4} m2a_w2={:.4} lrt={:.4} ng_w={:.4} dn={:.4} ds={:.4}", res.m0_omega, res.m2a_omega2, lrt_1a_2a, ng_w, dn, ds));
            }
            Ok(format!("m0_w={:.4} m2a_w2={:.4} lrt1a2a={:.2} ng_w={:.4} dn={:.4} ds={:.4}", res.m0_omega, res.m2a_omega2, lrt_1a_2a, ng_w, dn, ds))
        }));
        record_outcome(&mut findings, "codon_selection/positive_n4_icode1", r);
    }

    println!("--- SOAK SUITE B SUMMARY: {} finding(s) ---", findings.len());
    for f in &findings {
        println!("  {}", f);
    }
}

#[test]
fn soak_suite_c_scaling_profiler() {
    println!("\n================ SOAK SUITE C: O(n) RELEASE SCALING PROFILER ================");
    let mut seed = 0x50A4_C001_u64;
    let ns = [4usize, 8, 16, 32, 64];

    let print_row = |module: &str, timings: &[(usize, f64)]| {
        let mut s = format!("| {:26} |", module);
        for &(_, ms) in timings {
            s.push_str(&format!(" {:8.2} |", ms));
        }
        if timings.len() >= 2 {
            let (n1, t1) = timings[timings.len() - 2];
            let (n2, t2) = timings[timings.len() - 1];
            let alpha = if t1 > 0.01 && t2 > 0.01 && n2 > n1 {
                (t2 / t1).ln() / ((n2 as f64) / (n1 as f64)).ln()
            } else {
                0.0
            };
            s.push_str(&format!(" {:5.2} |", alpha));
        } else {
            s.push_str("   n/a |");
        }
        println!("{}", s);
    };

    println!("| {:26} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>5} |", "Module (L=600)", "n=4 ms", "n=8 ms", "n=16 ms", "n=32 ms", "n=64 ms", "alpha");
    println!("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |");

    // Build reusable cohorts
    let base600 = rand_dna(600, &mut seed);
    let make_cohort = |n: usize, seed: &mut u64| -> (Vec<String>, Vec<String>, Vec<FastaRecord>) {
        let mut lbls = Vec::with_capacity(n);
        let mut seqs = Vec::with_capacity(n);
        let mut recs = Vec::with_capacity(n);
        for i in 0..n {
            let id = format!("T{:02}", i + 1);
            let sq = mutate_dna(&base600, 0.04 + (i as f64 / n as f64) * 0.14, seed);
            lbls.push(id.clone());
            seqs.push(sq.clone());
            recs.push(mk_rec(&id, if i < n / 2 { "C1" } else { "C2" }, &sq));
        }
        (lbls, seqs, recs)
    };

    // 1. mafft_native (Auto) + stage breakdown for n=32 and n=64
    let mut t_mafft = Vec::new();
    let mut mafft_stages = Vec::new();
    for &n in &ns {
        let (_, _, recs) = make_cohort(n, &mut seed);
        let t0 = Instant::now();
        let (_lbl, _aln, tel) = align_sequences_mafft_native_with_config(&recs, &MafftNativeConfig::default());
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        t_mafft.push((n, ms));
        if n == 32 || n == 64 {
            mafft_stages.push((n, tel));
        }
    }
    print_row("mafft_native(Auto)", &t_mafft);
    for (n, tel) in &mafft_stages {
        println!(
            "  -> mafft_native(n={}) strategy={} s12_fft_hat3={:.1}ms s34_prog={:.1}ms s5_iter={:.1}ms steps={}/{} total={:.1}ms",
            n,
            tel.resolved_strategy,
            tel.stage1_2_fft_and_hat3_ms,
            tel.stage3_4_progressive_profile_ms,
            tel.stage5_iterative_refinement_ms,
            tel.iterative_refinement_steps_accepted,
            tel.iterative_refinement_steps_evaluated,
            tel.total_duration_ms
        );
    }

    // 2. tree_builder ML gene tree (HKY+F+I+G4)
    let mut t_ml = Vec::new();
    for &n in &ns {
        let (lbls, seqs, _) = make_cohort(n, &mut seed);
        let t0 = Instant::now();
        let _ = infer_native_ml_gene_tree(&seqs, &lbls, PhyloRunModel::HkyInvGamma4);
        t_ml.push((n, t0.elapsed().as_secs_f64() * 1000.0));
    }
    print_row("tree_builder::ml(HKY)", &t_ml);

    // 3. tree_builder ML + UFBoot2 (B=100)
    let mut t_boot = Vec::new();
    for &n in &[4usize, 8, 16, 32] {
        let (lbls, seqs, _) = make_cohort(n, &mut seed);
        let t0 = Instant::now();
        let _ = infer_native_ml_tree_with_bootstrap(&seqs, &lbls, PhyloRunModel::Tn93InvGamma4, 100, 123);
        t_boot.push((n, t0.elapsed().as_secs_f64() * 1000.0));
    }
    t_boot.push((64, 0.0));
    print_row("tree_builder::boot(B=100)", &t_boot[..4]);

    // 4. haplotype prealigned + k-core/betweenness
    let mut t_hap = Vec::new();
    for &n in &ns {
        let (_, _, recs) = make_cohort(n, &mut seed);
        let t0 = Instant::now();
        let rep = analyze_haplotype_clusters_prealigned("prof", "Prof", &recs, 5);
        let _ = compute_haplotype_kcore_and_betweenness(&rep.haplotypes, &rep.msn_edges);
        t_hap.push((n, t0.elapsed().as_secs_f64() * 1000.0));
    }
    print_row("haplotype+kcore_bw", &t_hap);

    // 5. super_blast pairwise matrix
    let mut t_sb = Vec::new();
    for &n in &ns {
        let (lbls, seqs, _) = make_cohort(n, &mut seed);
        let pairs: Vec<(String, String)> = lbls.into_iter().zip(seqs).collect();
        let t0 = Instant::now();
        let _ = compute_symmetric_pairwise_matrix(&pairs);
        t_sb.push((n, t0.elapsed().as_secs_f64() * 1000.0));
    }
    print_row("super_blast::pairwise_mat", &t_sb);

    // 6. coalescent Quartet MSC across 5 gene trees
    let mut t_msc = Vec::new();
    for &n in &ns {
        let (lbls, seqs, _) = make_cohort(n, &mut seed);
        let base_nwk = infer_native_ml_gene_tree(&seqs, &lbls, PhyloRunModel::JcUniform).newick_tree;
        let gts = vec![base_nwk; 5];
        let t0 = Instant::now();
        let _ = run_native_quartet_coalescent("prof", &gts);
        t_msc.push((n, t0.elapsed().as_secs_f64() * 1000.0));
    }
    print_row("coalescent::msc(5gt)", &t_msc);

    // 7. splice_isoform_util
    let mut t_sp = Vec::new();
    for &n in &ns {
        let (lbls, seqs, _) = make_cohort(n, &mut seed);
        let pairs: Vec<(String, String)> = lbls.into_iter().zip(seqs).collect();
        let cfg = SpliceIsoformQcConfig::default();
        let t0 = Instant::now();
        let _ = detect_terminal_splice_isoforms(&pairs, &cfg);
        t_sp.push((n, t0.elapsed().as_secs_f64() * 1000.0));
    }
    print_row("splice_isoform_qc", &t_sp);

    // 8. complexity (single-seq scaling across L)
    println!("\n| {:26} | {:>8} | {:>8} | {:>8} | {:>8} | {:>5} |", "complexity (per seq)", "L=300", "L=1200", "L=4800", "L=19200", "alpha");
    println!("| :--- | ---: | ---: | ---: | ---: | ---: |");
    let mut t_lz = Vec::new();
    let mut t_dfa = Vec::new();
    let mut t_h = Vec::new();
    for &len in &[300usize, 1200, 4800, 19200] {
        let s = rand_dna(len, &mut seed);
        let b = s.as_bytes();
        let t0 = Instant::now();
        let _ = lempel_ziv_76(b);
        t_lz.push((len, t0.elapsed().as_secs_f64() * 1000.0));
        let t1 = Instant::now();
        let _ = compute_dna_walk_dfa(b);
        t_dfa.push((len, t1.elapsed().as_secs_f64() * 1000.0));
        let t2 = Instant::now();
        let _ = kmer_shannon_entropy(b, 6);
        t_h.push((len, t2.elapsed().as_secs_f64() * 1000.0));
    }
    for (name, ts) in [("lempel_ziv_76", &t_lz), ("dna_walk_dfa", &t_dfa), ("kmer_entropy_k6", &t_h)] {
        let a = if ts[2].1 > 0.01 && ts[3].1 > 0.01 {
            (ts[3].1 / ts[2].1).ln() / 4.0f64.ln()
        } else { 0.0 };
        println!("| {:26} | {:8.2} | {:8.2} | {:8.2} | {:8.2} | {:5.2} |", name, ts[0].1, ts[1].1, ts[2].1, ts[3].1, a);
    }
}
