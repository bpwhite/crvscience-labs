//! Stage 4 Coding-Ortholog QC, PDB Template Threading & Functional Family Engine
//! (private sibling submodule re-exported by `supermatrix_audit_util.rs`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use bio_suite_seqnet::coding_ortholog::{
    audit_and_mask_aligned_codon_rows, audit_coding_ortholog_cohort,
    extract_best_sense_orf_with_table, fetch_refseq_gene_orthologs, translate_cds_with_table,
    CodingOrthologCandidate, CodingOrthologConfig, CodingOrthologSource, OrthologQuarantineHit,
};
use serde::{Deserialize, Serialize};

use super::{clean_acgt_only, default_chain_a, default_code_11, default_occ_055, norm_species_key};
use crate::codon_selection::run_native_codon_selection;
use crate::complexity::round4;
use crate::empirical_inference_util::analyze_pdb_file_empirically;
use crate::fetch::FastaRecord;
use crate::mafft_native::{
    align_sequences_mafft_native, align_sequences_mafft_native_with_config, MafftNativeConfig,
    MafftNativeStrategy,
};
use crate::supervisor::{
    PdbCaAtom, PdbHetAtom, SupervisedGeneFamilySelection, SupervisedPdbStructure,
};
use crate::supervisor_study::{
    aa1_to_aa3, aa3_to_aa1, batch_fetch_ncbi_accessions, discover_and_cache_entrez_cohort,
    extract_homologous_mito_locus_from_genome, gc_percent, sha256_hex12,
    translate_mito_table5_orf_min, DetailedFunctionalFamily, DiscoveredEntrezSummary,
    MultiCompartmentNuclearRecord,
};
use crate::tree_builder::{infer_native_ml_gene_tree, PhyloRunModel};
/// Maps an NCBI Genetic Code table ID (`1` Standard Nuclear, `2` Vertebrate Mito,
/// `5` Invertebrate/Nematode Mito, `11` Bacterial/Archaeal) to PAML `icode` (`0` = Universal
/// Standard codons, `1` = Vertebrate Mito codons where `AGA`/`AGG` terminate).
pub fn ncbi_table_to_paml_icode(ncbi_table: u8) -> u8 {
    match ncbi_table {
        2 => 1,
        _ => 0,
    }
}

fn has_internal_stop_aa(aa: &str) -> bool {
    let bytes = aa.as_bytes();
    if bytes.len() <= 1 {
        return false;
    }
    bytes[..bytes.len() - 1].contains(&b'*')
}

/// Aligns translated coding ORFs via `mafft-native FFT-NS-i`, back-translates to
/// reading-frame-locked codons, trims low-occupancy columns, and quarantines all-gap,
/// premature-stop, or non-homologous/frame-shifted rows via
/// `bio_suite_seqnet::coding_ortholog::audit_aligned_codon_rows`.
#[allow(clippy::too_many_arguments)]
pub fn align_and_trim_codon_core_with_qc(
    records: &[FastaRecord],
    genetic_code_table: u8,
    preserve_frame0: bool,
    min_occ_frac: f64,
    min_aa_len: usize,
    min_row_coverage: f64,
    min_consensus_aa_identity: f64,
    min_consensus_dayhoff6_sim: f64,
) -> (
    Vec<(String, String)>,
    Vec<(String, String)>,
    usize,
    u128,
    Vec<OrthologQuarantineHit>,
) {
    let t0 = Instant::now();
    let mut nt_by_id: HashMap<String, String> = HashMap::with_capacity(records.len());
    let mut aa_recs: Vec<FastaRecord> = Vec::with_capacity(records.len());
    let mut quarantined_pre: Vec<OrthologQuarantineHit> = Vec::new();

    let mito5_seed_nt = if genetic_code_table == 5 && !preserve_frame0 {
        records
            .iter()
            .find(|r| r.sequence.len() >= 180 && r.sequence.len() <= 2_400)
            .map(|r| translate_mito_table5_orf_min(&r.sequence, min_aa_len.min(60)).1)
            .filter(|s| s.len() >= 150)
            .unwrap_or_default()
    } else {
        String::new()
    };

    for rec in records {
        let (orf_nt, aa) = if genetic_code_table == 5 && !preserve_frame0 {
            let sub_nt = if rec.sequence.len() > 2_400 {
                if mito5_seed_nt.is_empty() {
                    quarantined_pre.push(OrthologQuarantineHit {
                        id: rec.id.clone(),
                        accession: rec.accession.clone(),
                        organism: rec.taxon.clone(),
                        reason: "UNSEEDED_MULTI_LOCUS_FRAGMENT".to_string(),
                        detail: "skipped >2400 bp unextracted mitochondrial contig".to_string(),
                    });
                    continue;
                }
                match extract_homologous_mito_locus_from_genome(&rec.sequence, &mito5_seed_nt, true) {
                    Some(ext) if ext.len() >= min_aa_len * 3 => ext,
                    _ => {
                        quarantined_pre.push(OrthologQuarantineHit {
                            id: rec.id.clone(),
                            accession: rec.accession.clone(),
                            organism: rec.taxon.clone(),
                            reason: "NON_HOMOLOGOUS_MITO_CONTIG".to_string(),
                            detail: "no Table-5 homologous ORF match in >2400 bp sequence".to_string(),
                        });
                        continue;
                    }
                }
            } else {
                rec.sequence.clone()
            };
            let (_, nt_o, aa_o) = translate_mito_table5_orf_min(&sub_nt, min_aa_len);
            (nt_o, aa_o)
        } else {
            let orf_nt = extract_best_sense_orf_with_table(
                &rec.sequence,
                rec.sequence.len().max(2400),
                genetic_code_table,
                preserve_frame0,
            );
            let aa = translate_cds_with_table(&orf_nt, genetic_code_table, (orf_nt.len() / 3).max(1));
            (orf_nt, aa)
        };

        if aa.len() < min_aa_len {
            quarantined_pre.push(OrthologQuarantineHit {
                id: rec.id.clone(),
                accession: rec.accession.clone(),
                organism: rec.taxon.clone(),
                reason: "TRUNCATED_OR_EARLY_STOP".to_string(),
                detail: format!("ORF {} aa < {} aa", aa.len(), min_aa_len),
            });
            continue;
        }
        if has_internal_stop_aa(&aa) {
            quarantined_pre.push(OrthologQuarantineHit {
                id: rec.id.clone(),
                accession: rec.accession.clone(),
                organism: rec.taxon.clone(),
                reason: "INTERNAL_STOP_CODON".to_string(),
                detail: "internal stop codon detected before terminal codon".to_string(),
            });
            continue;
        }
        nt_by_id.insert(rec.id.clone(), orf_nt);
        let mut ar = rec.clone();
        ar.sequence = aa;
        aa_recs.push(ar);
    }
    if aa_recs.len() < 2 {
        return (
            Vec::new(),
            Vec::new(),
            0,
            t0.elapsed().as_millis().max(1),
            quarantined_pre,
        );
    }

    let cfg = MafftNativeConfig {
        strategy: MafftNativeStrategy::LInsI,
        max_iterations: 12,
        adjust_direction: false,
        use_transitive_consistency: true,
        use_secondary_structure_weights: false,
    };
    let (_, aln_aa, _) = align_sequences_mafft_native_with_config(&aa_recs, &cfg);
    let cols = aln_aa.first().map(|a| a.aligned_seq.len()).unwrap_or(0);
    if cols == 0 {
        return (
            Vec::new(),
            Vec::new(),
            0,
            t0.elapsed().as_millis().max(1),
            quarantined_pre,
        );
    }

    let n_seqs = aln_aa.len();
    let mut nt_full_rows: Vec<(String, String, String)> = Vec::with_capacity(n_seqs);
    let mut col_occ = vec![0usize; cols];
    for a in &aln_aa {
        let raw_nt = nt_by_id.get(&a.id).map(|s| s.as_bytes()).unwrap_or(&[]);
        let mut nt_row = String::with_capacity(cols * 3);
        let mut cursor = 0usize;
        for (ci, &b) in a.aligned_seq.as_bytes().iter().enumerate() {
            if b == b'-' {
                nt_row.push_str("---");
            } else {
                col_occ[ci] += 1;
                if cursor + 3 <= raw_nt.len() {
                    nt_row.push_str(
                        std::str::from_utf8(&raw_nt[cursor..cursor + 3]).unwrap_or("---"),
                    );
                } else {
                    nt_row.push_str("---");
                }
                cursor += 3;
            }
        }
        nt_full_rows.push((a.id.clone(), nt_row, a.aligned_seq.clone()));
    }

    let min_occ = ((n_seqs as f64) * min_occ_frac).ceil() as usize;
    let mut kept_cols: Vec<usize> = col_occ
        .iter()
        .enumerate()
        .filter(|(_, &cnt)| cnt >= min_occ.max(2))
        .map(|(idx, _)| idx)
        .collect();
    if kept_cols.len() < 42 {
        let half = (n_seqs / 2).max(2);
        kept_cols = col_occ
            .iter()
            .enumerate()
            .filter(|(_, &cnt)| cnt >= half)
            .map(|(idx, _)| idx)
            .collect();
    }

    let kept_len = kept_cols.len();
    let mut triples: Vec<(String, String, String)> = Vec::with_capacity(n_seqs);
    for (id, nt_full, aa_full) in nt_full_rows {
        let ab = aa_full.as_bytes();
        let nb = nt_full.as_bytes();
        let mut nt_t = String::with_capacity(kept_len * 3);
        let mut aa_t = String::with_capacity(kept_len);
        for &ci in &kept_cols {
            let ach = ab.get(ci).copied().unwrap_or(b'-');
            aa_t.push(ach as char);
            let s3 = ci * 3;
            if s3 + 3 <= nb.len() {
                nt_t.push_str(std::str::from_utf8(&nb[s3..s3 + 3]).unwrap_or("---"));
            } else {
                nt_t.push_str("---");
            }
        }
        triples.push((id, aa_t, nt_t));
    }

    let (mut kept_idx, mut q_rows) = audit_and_mask_aligned_codon_rows(
        &mut triples,
        min_row_coverage,
        min_consensus_aa_identity,
        min_consensus_dayhoff6_sim,
    );
    kept_idx.retain(|&ri| {
        if has_internal_stop_aa(&triples[ri].1) {
            q_rows.push(OrthologQuarantineHit {
                id: triples[ri].0.clone(),
                accession: triples[ri].0.clone(),
                organism: String::new(),
                reason: "INTERNAL_STOP_IN_ALIGNED_ROW".to_string(),
                detail: "trimmed aligned row contains internal '*' stop".to_string(),
            });
            false
        } else {
            true
        }
    });
    let mut all_q = quarantined_pre;
    all_q.extend(q_rows.iter().cloned());

    let final_idx: Vec<usize> = kept_idx;
    if final_idx.len() < 2 {
        return (
            Vec::new(),
            Vec::new(),
            0,
            t0.elapsed().as_millis().max(1),
            all_q,
        );
    }

    // Re-filter columns on surviving rows so pruning outliers never leaves 100%-gap columns.
    let n_surv = final_idx.len();
    let surv_col_occ: Vec<usize> = (0..kept_len)
        .filter(|&ci| {
            let occ = final_idx
                .iter()
                .filter(|&&ri| triples[ri].1.as_bytes().get(ci).copied().unwrap_or(b'-') != b'-')
                .count();
            occ * 5 >= (n_surv * 2).max(2)
        })
        .collect();
    let clean_cols = if surv_col_occ.len() >= 40 {
        surv_col_occ
    } else {
        (0..kept_len).collect()
    };

    let mut nt_out = Vec::with_capacity(n_surv);
    let mut aa_out = Vec::with_capacity(n_surv);
    for idx in final_idx {
        let (id, aa_t, nt_t) = &triples[idx];
        let ab = aa_t.as_bytes();
        let nb = nt_t.as_bytes();
        let mut nt_f = String::with_capacity(clean_cols.len() * 3);
        let mut aa_f = String::with_capacity(clean_cols.len());
        for &ci in &clean_cols {
            aa_f.push(ab.get(ci).copied().unwrap_or(b'-') as char);
            let s3 = ci * 3;
            if s3 + 3 <= nb.len() {
                nt_f.push_str(std::str::from_utf8(&nb[s3..s3 + 3]).unwrap_or("---"));
            } else {
                nt_f.push_str("---");
            }
        }
        nt_out.push((id.clone(), nt_f));
        aa_out.push((id.clone(), aa_f));
    }
    (
        nt_out,
        aa_out,
        clean_cols.len() * 3,
        t0.elapsed().as_millis().max(1),
        all_q,
    )
}

/// Backwards-compatible wrapper for frame-0 bacterial/RefSeq coding alignments.
pub fn align_and_trim_frame0_codon_core_with_qc(
    records: &[FastaRecord],
    genetic_code_table: u8,
    min_occ_frac: f64,
    min_aa_len: usize,
) -> (
    Vec<(String, String)>,
    Vec<(String, String)>,
    usize,
    u128,
    Vec<OrthologQuarantineHit>,
) {
    align_and_trim_codon_core_with_qc(
        records,
        genetic_code_table,
        true,
        min_occ_frac,
        min_aa_len,
        0.45,
        0.18,
        0.35,
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PdbTemplateSpec {
    pub pdb_id: String,
    #[serde(default = "default_chain_a")]
    pub chain_id: String,
    #[serde(default)]
    pub het_chain_id: Option<String>,
    pub het_resname: String,
    #[serde(default)]
    pub het_resseq: usize,
    #[serde(default)]
    pub metal_resname: Option<String>,
    #[serde(default)]
    pub anchor_resname: Option<String>,
    #[serde(default)]
    pub anchor_atom_name: Option<String>,
    pub cys_site: usize,
    pub pdb_filename: String,
    pub gene_symbol: String,
    pub template_label: String,
    #[serde(default = "default_code_11")]
    pub genetic_code_table: u8,
    #[serde(default)]
    pub catalytic_residues: Vec<String>,
    #[serde(default)]
    pub srs1_range: Option<(usize, usize)>,
    #[serde(default)]
    pub fg_lid_range: Option<(usize, usize)>,
    #[serde(default)]
    pub i_helix_range: Option<(usize, usize)>,
    #[serde(default)]
    pub cys_loop_range: Option<(usize, usize)>,
    #[serde(default)]
    pub l_helix_range: Option<(usize, usize)>,
}

/// Downloads or reads an RCSB crystallographic PDB template (`1BU7`, `1TQN`, etc.), threads
/// the target ortholog sequence via `mafft-native`, writes the threaded PDB coordinates, and
/// returns `SupervisedPdbStructure`.
pub fn build_pdb_structure_from_template(
    spec: &PdbTemplateSpec,
    run_id: &str,
    cache_dir: &Path,
    pdb_dir: &Path,
    target_nt_opt: Option<&str>,
    accession: &str,
    organism: &str,
) -> SupervisedPdbStructure {
    let _ = fs::create_dir_all(pdb_dir);
    let pdb_cache_dir = cache_dir.join("pdb");
    let _ = fs::create_dir_all(&pdb_cache_dir);
    let pdb_up = spec.pdb_id.trim().to_ascii_uppercase();
    let chain_ch = spec.chain_id.chars().next().unwrap_or('A');
    let het_chain_ch = spec
        .het_chain_id
        .as_deref()
        .and_then(|s| s.chars().next())
        .unwrap_or(chain_ch);
    let template_path = pdb_cache_dir.join(format!("{}.pdb", pdb_up));

    if !template_path.is_file() {
        let url = format!("https://files.rcsb.org/download/{}.pdb", pdb_up);
        if let Ok(resp) = ureq::get(&url).timeout(std::time::Duration::from_secs(20)).call() {
            if let Ok(body) = resp.into_string() {
                if body.contains("HETATM") || body.contains("ATOM  ") {
                    let _ = fs::write(&template_path, &body);
                }
            }
        }
    }

    let raw_pdb = fs::read_to_string(&template_path).unwrap_or_default();
    let mut helix_ranges: Vec<(usize, usize)> = Vec::new();
    let mut sheet_ranges: Vec<(usize, usize)> = Vec::new();
    let mut template_cas: Vec<(usize, String, char, f64, f64, f64, f64)> = Vec::with_capacity(512);
    let mut seen_res = HashSet::new();
    let mut het_atoms: Vec<PdbHetAtom> = Vec::with_capacity(64);
    let mut cys_sg_xyz: Option<(f64, f64, f64)> = None;
    let mut fe_xyz: Option<(f64, f64, f64)> = None;
    let anchor_res = spec.anchor_resname.as_deref().unwrap_or("CYS");
    let anchor_atom = spec.anchor_atom_name.as_deref().unwrap_or("SG");
    let mut seen_metal = false;

    for line in raw_pdb.lines() {
        let lb = line.as_bytes();
        if lb.len() >= 37 && lb.starts_with(b"HELIX ") {
            let chain = lb.get(19).copied().unwrap_or(b' ') as char;
            if chain == chain_ch {
                if let (Ok(s), Ok(e)) = (
                    crate::prng_util::pdb_col_str(lb, 21, 25).trim().parse::<usize>(),
                    crate::prng_util::pdb_col_str(lb, 33, 37).trim().parse::<usize>(),
                ) {
                    helix_ranges.push((s, e));
                }
            }
        } else if lb.len() >= 37 && lb.starts_with(b"SHEET ") {
            let chain = lb.get(21).copied().unwrap_or(b' ') as char;
            if chain == chain_ch {
                if let (Ok(s), Ok(e)) = (
                    crate::prng_util::pdb_col_str(lb, 22, 26).trim().parse::<usize>(),
                    crate::prng_util::pdb_col_str(lb, 33, 37).trim().parse::<usize>(),
                ) {
                    sheet_ranges.push((s, e));
                }
            }
        } else if lb.len() >= 66 && lb.starts_with(b"ATOM  ") {
            let alt = lb.get(16).copied().unwrap_or(b' ') as char;
            let chain = lb.get(21).copied().unwrap_or(b' ') as char;
            if chain != chain_ch || (alt != ' ' && alt != 'A') {
                continue;
            }
            let atom_name = crate::prng_util::pdb_col_str(lb, 12, 16).trim();
            let res3 = crate::prng_util::pdb_col_str(lb, 17, 20).trim();
            let Ok(res_seq) = crate::prng_util::pdb_col_str(lb, 22, 26).trim().parse::<usize>() else { continue };
            let Ok(x) = crate::prng_util::pdb_col_str(lb, 30, 38).trim().parse::<f64>() else { continue };
            let Ok(y) = crate::prng_util::pdb_col_str(lb, 38, 46).trim().parse::<f64>() else { continue };
            let Ok(z) = crate::prng_util::pdb_col_str(lb, 46, 54).trim().parse::<f64>() else { continue };
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                continue;
            }
            let bfac = crate::prng_util::pdb_col_str(lb, 60, 66)
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .unwrap_or(28.0);
            if atom_name == "CA" && seen_res.insert(res_seq) {
                template_cas.push((res_seq, res3.to_string(), aa3_to_aa1(res3), x, y, z, bfac));
            } else if atom_name == anchor_atom && res3 == anchor_res && res_seq == spec.cys_site {
                cys_sg_xyz = Some((x, y, z));
            }
        } else if lb.len() >= 54 && lb.starts_with(b"HETATM") {
            let res3 = crate::prng_util::pdb_col_str(lb, 17, 20).trim();
            let chain = lb.get(21).copied().unwrap_or(b' ') as char;
            let resseq_ok = if spec.het_resseq == 0 {
                true
            } else {
                crate::prng_util::pdb_col_str(lb, 22, 26)
                    .trim()
                    .parse::<usize>()
                    .map(|rs| rs == spec.het_resseq)
                    .unwrap_or(true)
            };
            let is_primary_het = res3 == spec.het_resname && chain == het_chain_ch && resseq_ok;
            let is_metal_het = !seen_metal
                && spec.metal_resname.as_deref() == Some(res3)
                && chain == het_chain_ch;
            if is_primary_het || is_metal_het {
                if is_metal_het {
                    seen_metal = true;
                }
                let atom_name = crate::prng_util::pdb_col_str(lb, 12, 16).trim().to_string();
                let Ok(x) = crate::prng_util::pdb_col_str(lb, 30, 38).trim().parse::<f64>() else { continue };
                let Ok(y) = crate::prng_util::pdb_col_str(lb, 38, 46).trim().parse::<f64>() else { continue };
                let Ok(z) = crate::prng_util::pdb_col_str(lb, 46, 54).trim().parse::<f64>() else { continue };
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    continue;
                }
                let elem = if lb.len() >= 78 {
                    crate::prng_util::pdb_col_str(lb, 76, 78).trim().to_string()
                } else {
                    atom_name.chars().take(1).collect()
                };
                if atom_name == "FE" || is_metal_het {
                    fe_xyz = Some((x, y, z));
                }
                het_atoms.push(PdbHetAtom {
                    atom_name,
                    res_name: res3.to_string(),
                    element: elem,
                    x,
                    y,
                    z,
                });
            }
        }
    }
    // General protein-protein dimer interface fallback: when `het_chain_id` names a partner chain
    // distinct from `chain_id` and no `HETATM` matched, extract heavy `ATOM` coordinates of the
    // specified partner interface residue (e.g., homodimer salt-bridge partner Chain B Lys65 in 3LR2).
    if het_atoms.is_empty() && het_chain_ch != chain_ch {
        for line in raw_pdb.lines() {
            let lb = line.as_bytes();
            if lb.len() < 54 || !lb.starts_with(b"ATOM  ") {
                continue;
            }
            let alt = lb.get(16).copied().unwrap_or(b' ') as char;
            let chain = lb.get(21).copied().unwrap_or(b' ') as char;
            if chain != het_chain_ch || (alt != ' ' && alt != 'A') {
                continue;
            }
            let res3 = crate::prng_util::pdb_col_str(lb, 17, 20).trim();
            if res3 != spec.het_resname {
                continue;
            }
            let resseq_ok = if spec.het_resseq == 0 {
                true
            } else {
                crate::prng_util::pdb_col_str(lb, 22, 26)
                    .trim()
                    .parse::<usize>()
                    .map(|rs| rs == spec.het_resseq)
                    .unwrap_or(false)
            };
            if !resseq_ok {
                continue;
            }
            let atom_name = crate::prng_util::pdb_col_str(lb, 12, 16).trim().to_string();
            let elem = if lb.len() >= 78 {
                crate::prng_util::pdb_col_str(lb, 76, 78).trim().to_string()
            } else {
                atom_name.chars().take(1).collect()
            };
            if elem == "H" || elem == "D" {
                continue;
            }
            let Ok(x) = crate::prng_util::pdb_col_str(lb, 30, 38).trim().parse::<f64>() else { continue };
            let Ok(y) = crate::prng_util::pdb_col_str(lb, 38, 46).trim().parse::<f64>() else { continue };
            let Ok(z) = crate::prng_util::pdb_col_str(lb, 46, 54).trim().parse::<f64>() else { continue };
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                continue;
            }
            het_atoms.push(PdbHetAtom {
                atom_name,
                res_name: res3.to_string(),
                element: elem,
                x,
                y,
                z,
            });
        }
    }
    if fe_xyz.is_none() && !het_atoms.is_empty() {
        if spec.metal_resname.is_none() {
            if let Some((ax, ay, az)) = cys_sg_xyz {
                if let Some(nearest) = het_atoms.iter().min_by(|a, b| {
                    let da = (a.x - ax).powi(2) + (a.y - ay).powi(2) + (a.z - az).powi(2);
                    let db = (b.x - ax).powi(2) + (b.y - ay).powi(2) + (b.z - az).powi(2);
                    crate::prng_util::cmp_f64_asc_nan_last(da, db)
                }) {
                    fe_xyz = Some((nearest.x, nearest.y, nearest.z));
                }
            }
        }
        if fe_xyz.is_none() {
            let n_h = het_atoms.len() as f64;
            fe_xyz = Some((
                het_atoms.iter().map(|h| h.x).sum::<f64>() / n_h,
                het_atoms.iter().map(|h| h.y).sum::<f64>() / n_h,
                het_atoms.iter().map(|h| h.z).sum::<f64>() / n_h,
            ));
        }
    }

    let max_tpl_aa = template_cas.len().clamp(480, 2400);
    let max_tpl_nt = (max_tpl_aa * 3).clamp(1800, 7200);
    let target_aa_seq = if let Some(nt) = target_nt_opt {
        let orf = bio_suite_seqnet::coding_ortholog::extract_best_sense_orf_with_table(
            nt,
            max_tpl_nt,
            spec.genetic_code_table,
            spec.genetic_code_table == 11,
        );
        translate_cds_with_table(
            &orf,
            spec.genetic_code_table,
            (orf.len() / 3).min(max_tpl_aa).max(1),
        )
    } else {
        String::new()
    };
    let template_aa_seq: String = template_cas.iter().map(|t| t.2).collect();
    let mut threaded_map: Vec<(usize, char)> = Vec::with_capacity(template_cas.len());
    let mut cys_target_res_seq = spec.cys_site;
    let mut aa_ident_pct = 0.0_f64;
    let mut aa_matches_cnt = 0usize;
    let mut aa_aligned_cnt = 0usize;

    if !target_aa_seq.is_empty() && !template_cas.is_empty() {
        let pair_recs = vec![
            FastaRecord {
                id: format!("{}_{}", pdb_up, chain_ch),
                accession: pdb_up.clone(),
                taxon: "Template".to_string(),
                common_name: String::new(),
                family: spec.gene_symbol.clone(),
                gene: spec.gene_symbol.clone(),
                description: String::new(),
                sequence: template_aa_seq,
                cached_from_disk: true,
            },
            FastaRecord {
                id: spec.gene_symbol.clone(),
                accession: accession.to_string(),
                taxon: organism.to_string(),
                common_name: String::new(),
                family: spec.gene_symbol.clone(),
                gene: spec.gene_symbol.clone(),
                description: String::new(),
                sequence: target_aa_seq,
                cached_from_disk: true,
            },
        ];
        let (_, aln_pair, _) = align_sequences_mafft_native(&pair_recs);
        if aln_pair.len() == 2 {
            let t_aln = aln_pair[0].aligned_seq.as_bytes();
            let q_aln = aln_pair[1].aligned_seq.as_bytes();
            let (mut t_cursor, mut q_cursor) = (0usize, 0usize);
            for col in 0..t_aln.len().min(q_aln.len()) {
                let (tb, qb) = (t_aln[col], q_aln[col]);
                if tb != b'-' && qb != b'-' {
                    aa_aligned_cnt += 1;
                    if tb == qb {
                        aa_matches_cnt += 1;
                    }
                }
                if qb != b'-' {
                    q_cursor += 1;
                }
                if tb != b'-' && t_cursor < template_cas.len() {
                    let q_ch = if qb != b'-' {
                        qb as char
                    } else {
                        template_cas[t_cursor].2
                    };
                    let q_num = q_cursor.max(t_cursor + 1);
                    if template_cas[t_cursor].0 == spec.cys_site {
                        cys_target_res_seq = q_num;
                    }
                    threaded_map.push((q_num, q_ch));
                    t_cursor += 1;
                }
            }
            if aa_aligned_cnt > 0 {
                aa_ident_pct = round4((aa_matches_cnt as f64) * 100.0 / (aa_aligned_cnt as f64));
            }
        }
    }
    while threaded_map.len() < template_cas.len() {
        let idx = threaded_map.len();
        threaded_map.push((template_cas[idx].0, template_cas[idx].2));
    }

    let (s_lo, s_hi) = spec.srs1_range.unwrap_or((65, 96));
    let (fg_lo, fg_hi) = spec.fg_lid_range.unwrap_or((172, 222));
    let (ih_lo, ih_hi) = spec.i_helix_range.unwrap_or((250, 284));
    let (cl_lo, cl_hi) = spec.cys_loop_range.unwrap_or((
        spec.cys_site.saturating_sub(7),
        spec.cys_site + 2,
    ));
    let (lh_lo, lh_hi) = spec.l_helix_range.unwrap_or((cl_hi + 1, cl_hi + 24));

    let classify_region = |tpl_res: usize| -> &'static str {
        if (s_lo..=s_hi).contains(&tpl_res) {
            "SRS1_POCKET"
        } else if (fg_lo..=fg_hi).contains(&tpl_res) {
            "FG_LID"
        } else if (ih_lo..=ih_hi).contains(&tpl_res) {
            "I_HELIX"
        } else if (cl_lo..=cl_hi).contains(&tpl_res) {
            "CYS_LOOP"
        } else if (lh_lo..=lh_hi).contains(&tpl_res) {
            "L_HELIX"
        } else if helix_ranges.iter().any(|&(s, e)| tpl_res >= s && tpl_res <= e) {
            "HELIX"
        } else if sheet_ranges.iter().any(|&(s, e)| tpl_res >= s && tpl_res <= e) {
            "STRAND"
        } else {
            "LOOP"
        }
    };

    let mut atoms = Vec::with_capacity(template_cas.len());
    let mut chain_a_cas: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(template_cas.len());
    let mut pdb_txt = String::with_capacity(64_000);
    pdb_txt.push_str(&format!(
        "HEADER    {}    EMPIRICAL   {}\nTITLE     {} {} ({}) ALIGNED TO {}\n",
        spec.gene_symbol.to_ascii_uppercase(),
        pdb_up,
        organism.to_ascii_uppercase(),
        spec.gene_symbol.to_ascii_uppercase(),
        accession,
        pdb_up
    ));

    // Preserve exact experimental crystal coordinates and B-factors from PDB template (no heuristic coordinate perturbation)
    for (idx, &(tpl_res, ref _res3, _tpl_aa, tx, ty, tz, tpl_b)) in template_cas.iter().enumerate() {
        let (_q_res_seq, q_aa) = threaded_map[idx];
        let region = classify_region(tpl_res);
        let x = round4(tx);
        let y = round4(ty);
        let z = round4(tz);
        let bfac = round4(tpl_b);
        let res3 = aa1_to_aa3(q_aa);
        pdb_txt.push_str(&format!(
            "ATOM  {:5}  CA  {} {}{:4}    {:8.3}{:8.3}{:8.3}  1.00{:6.2}           C\n",
            idx + 1,
            res3,
            chain_ch,
            tpl_res,
            x,
            y,
            z,
            bfac
        ));
        chain_a_cas.push((tpl_res, x, y, z));
        atoms.push(PdbCaAtom {
            residue_seq: tpl_res,
            residue_name_3: res3.to_string(),
            residue_aa_1: q_aa,
            chain_id: chain_ch,
            x,
            y,
            z,
            template_x: x,
            template_y: y,
            template_z: z,
            per_residue_rmsd_angstrom: 0.0,
            b_factor_conservation: bfac,
            secondary_structure: region.to_string(),
        });
    }

    let mut serial = atoms.len() + 1;
    let sg_serial = serial;
    let proximal_cys_sg = if let (Some((sx, sy, sz)), Some((fx, fy, fz))) = (cys_sg_xyz, fe_xyz)
    {
        pdb_txt.push_str(&format!(
            "ATOM  {:5}  {:<3} {:<3} {}{:4}    {:8.3}{:8.3}{:8.3}  1.00 98.80           {}\n",
            serial,
            anchor_atom,
            anchor_res,
            chain_ch,
            spec.cys_site,
            sx,
            sy,
            sz,
            anchor_atom.chars().next().unwrap_or('S')
        ));
        serial += 1;
        let dist = round4(((sx - fx).powi(2) + (sy - fy).powi(2) + (sz - fz).powi(2)).sqrt());
        Some((round4(sx), round4(sy), round4(sz), cys_target_res_seq, dist))
    } else {
        None
    };

    let het_sq = if spec.het_resseq > 0 { spec.het_resseq } else { 999 };
    let mut fe_serial = 0usize;
    let mut n_serials = Vec::new();
    for ha in &het_atoms {
        let is_metal = ha.atom_name == "FE" || spec.metal_resname.as_deref() == Some(ha.res_name.as_str());
        if is_metal && fe_serial == 0 {
            fe_serial = serial;
        } else if matches!(ha.atom_name.as_str(), "NA" | "NB" | "NC" | "ND" | "O1B" | "O2B" | "O3B") {
            n_serials.push(serial);
        }
        let h_resseq = if spec.metal_resname.as_deref() == Some(ha.res_name.as_str()) {
            het_sq + 1
        } else {
            het_sq
        };
        pdb_txt.push_str(&format!(
            "HETATM{:5} {:<4} {:<3} {}{:4}    {:8.3}{:8.3}{:8.3}  1.00 28.40          {:>2}\n",
            serial, ha.atom_name, ha.res_name, chain_ch, h_resseq, ha.x, ha.y, ha.z, ha.element
        ));
        serial += 1;
    }
    if fe_serial > 0 {
        pdb_txt.push_str(&format!("CONECT{:5}{:5}", fe_serial, sg_serial));
        for ns in &n_serials {
            pdb_txt.push_str(&format!("{:5}", ns));
        }
        pdb_txt.push('\n');
    }
    pdb_txt.push_str("END\n");
    let _ = fs::write(pdb_dir.join(&spec.pdb_filename), &pdb_txt);

    let emp_struct = analyze_pdb_file_empirically(
        &template_path,
        chain_ch,
        &spec.het_resname,
        (spec.het_resseq > 0).then_some(spec.het_resseq as i32),
        &chain_a_cas,
    )
    .ok();

    let (global_rmsd, tm_score, pocket_center, pocket_radius, pocket_volume, docking_affinity) =
        if let Some(ref es) = emp_struct {
            (
                es.kabsch_rmsd_angstrom,
                es.tm_score,
                es.pocket_center_xyz,
                es.pocket_radius_angstrom,
                es.pocket_volume_a3,
                es.docking_affinity_kcal_mol,
            )
        } else {
            let pc = fe_xyz
                .map(|(fx, fy, fz)| (round4(fx), round4(fy), round4(fz)))
                .unwrap_or((0.0, 0.0, 0.0));
            (0.0, 1.0, pc, 0.0, 0.0, 0.0)
        };
    let fe_sg_ang = proximal_cys_sg.map(|p| p.4).unwrap_or(0.0);
    let mut catalytic_residues = if spec.catalytic_residues.is_empty() {
        vec![
            format!(
                "Cys{} / {} Cys{} (Proximal Thiolate; Fe-Sγ = {:.2} Å)",
                cys_target_res_seq, pdb_up, spec.cys_site, fe_sg_ang
            ),
            format!("{} A {} Prosthetic Cofactor", spec.het_resname, het_sq),
        ]
    } else {
        spec.catalytic_residues
            .iter()
            .map(|r| {
                r.replace("{cys}", &cys_target_res_seq.to_string())
                    .replace("{fe_sg}", &format!("{:.2}", fe_sg_ang))
            })
            .collect()
    };
    if aa_aligned_cnt > 0 {
        catalytic_residues.push(format!(
            "Target vs. {} Identity: {:.1}% ({}/{} aligned residues)",
            pdb_up, aa_ident_pct, aa_matches_cnt, aa_aligned_cnt
        ));
    }

    SupervisedPdbStructure {
        structure_id: format!(
            "{}-{}-{}",
            run_id.to_ascii_uppercase(),
            spec.gene_symbol.to_ascii_uppercase(),
            pdb_up
        ),
        target_protein: format!("{} {} ({}) + Active Site", organism, spec.gene_symbol, accession),
        template_pdb_code: spec.template_label.clone(),
        organism: organism.to_string(),
        num_residues: atoms.len(),
        kabsch_rmsd_angstrom: global_rmsd,
        tm_score,
        pocket_center_xyz: pocket_center,
        pocket_radius_angstrom: pocket_radius,
        pocket_volume_a3: pocket_volume,
        docking_affinity_kcal_mol: docking_affinity,
        catalytic_residues,
        pdb_file_rel_path: format!("pdb/{}", spec.pdb_filename),
        atoms,
        het_atoms,
        proximal_cys_sg,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeclarativeFunctionalFamilySpec {
    pub family_code: String,
    pub family_title: String,
    pub physiological_role: String,
    pub gene_symbol: String,
    #[serde(default)]
    pub source: CodingOrthologSource,
    #[serde(default)]
    pub queries: Vec<String>,
    #[serde(default)]
    pub fallback_queries: Vec<String>,
    #[serde(default)]
    pub pinned_accessions: Vec<String>,
    pub ortholog_config: CodingOrthologConfig,
    #[serde(default = "default_occ_055")]
    pub msa_min_occ: f64,
}

pub(crate) fn discover_entrez_with_retry_shared(
    key: &str,
    term: &str,
    target: usize,
    min_l: usize,
    max_l: usize,
    dir: &Path,
) -> Result<Vec<(DiscoveredEntrezSummary, String)>, String> {
    let mut last_err = String::new();
    for attempt in 0..3 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_millis(800 * (attempt as u64)));
        }
        match discover_and_cache_entrez_cohort(key, term, target, min_l, max_l, dir) {
            Ok(v) if !v.is_empty() => return Ok(v),
            Ok(_) => return Ok(Vec::new()),
            Err(e) if e.contains("Zero NCBI Entrez hits") => return Ok(Vec::new()),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

pub(super) fn parse_organism_from_fasta_hdr(hdr: &str) -> String {
    if let Some(rest) = hdr.split_whitespace().nth(1) {
        if let Some(sp2) = hdr.split_whitespace().nth(2) {
            let g = rest.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            let s = sp2.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            if !g.is_empty() && !s.is_empty() {
                return format!("{} {}", g, s);
            }
        }
    }
    "Organism".to_string()
}

/// Executes Stage 4 functional coding families + `bio-suite-seqnet` coding-ortholog QC +
/// post-MSA row-integrity gating + 3D PDB template threading.
pub fn run_functional_families_stage4(
    specs: &[DeclarativeFunctionalFamilySpec],
    pdb_spec: &PdbTemplateSpec,
    run_id: &str,
    val_cache_dir: &Path,
    cache_dir: &Path,
    run_dir: &Path,
    supp_s1_filename: &str,
) -> Result<
    (
        Vec<DetailedFunctionalFamily>,
        Vec<SupervisedGeneFamilySelection>,
        SupervisedPdbStructure,
        usize,
        usize,
        u128,
        Vec<OrthologQuarantineHit>,
    ),
    String,
> {
    let _ = fs::create_dir_all(val_cache_dir);
    let aln_dir = run_dir.join("alignments");
    let _ = fs::create_dir_all(&aln_dir);

    let t_dnds = Instant::now();
    let mut functional_families = Vec::with_capacity(specs.len());
    let mut gui_gene_families = Vec::with_capacity(specs.len());
    let mut all_quarantined: Vec<OrthologQuarantineHit> = Vec::new();
    let mut nuc_aligned_cols_total = 0usize;
    let mut fam_raw_bp_sum = 0usize;
    let (mut pdb_orf_nt, mut pdb_org, mut pdb_acc) =
        (String::new(), "Reference Organism".to_string(), pdb_spec.gene_symbol.clone());
    let mut wrote_supp_s1 = false;

    let mut fam_bar = crate::progress_util::ProgressBar::new(
        "Stage 4 Codon & PDB",
        specs.len().max(1),
    );
    if !specs.is_empty() {
        fam_bar.start(&format!("{} families + PDB {}", specs.len(), pdb_spec.pdb_id));
    }

    for (fi, fam) in specs.iter().enumerate() {
        let cfg = &fam.ortholog_config;
        let rep = match fam.source {
            CodingOrthologSource::RefSeqGene => {
                let r = fetch_refseq_gene_orthologs(&fam.queries, cfg, val_cache_dir);
                eprintln!(
                    "  [RefSeq Ortholog Guard {}] verified {}/{} distinct species (quarantined={})",
                    cfg.cache_key,
                    r.accepted.len(),
                    cfg.target_n,
                    r.quarantined.len()
                );
                r
            }
            CodingOrthologSource::EntrezNuccore => {
                let mut raw_cands: Vec<CodingOrthologCandidate> = Vec::new();
                let mut seen_acc: HashSet<String> = HashSet::new();
                for (qi, q) in fam.queries.iter().enumerate() {
                    let qk = if fam.queries.len() > 1 {
                        format!("{}_q{}", cfg.cache_key, qi + 1)
                    } else {
                        cfg.cache_key.clone()
                    };
                    if let Ok(items) = discover_entrez_with_retry_shared(
                        &qk,
                        q,
                        cfg.target_n.saturating_mul(6).max(72),
                        cfg.min_bp,
                        cfg.max_bp,
                        val_cache_dir,
                    ) {
                        for (sm, seq) in items {
                            if seen_acc.insert(sm.accession.clone()) {
                                raw_cands.push(CodingOrthologCandidate {
                                    accession: sm.accession,
                                    organism: sm.organism,
                                    title: sm.title,
                                    subname: sm.subname,
                                    sequence_raw: seq,
                                });
                            }
                        }
                    }
                }
                let mut r = audit_coding_ortholog_cohort(&raw_cands, cfg);
                if r.accepted.len() < cfg.target_n && !fam.fallback_queries.is_empty() {
                    let prev_len = raw_cands.len();
                    for (qi, fq) in fam.fallback_queries.iter().enumerate() {
                        let fk = format!("{}_fb{}", cfg.cache_key, qi + 1);
                        if let Ok(items) = discover_entrez_with_retry_shared(
                            &fk,
                            fq,
                            cfg.target_n.saturating_mul(6).max(72),
                            cfg.min_bp,
                            cfg.max_bp,
                            val_cache_dir,
                        ) {
                            for (sm, seq) in items {
                                if seen_acc.insert(sm.accession.clone()) {
                                    raw_cands.push(CodingOrthologCandidate {
                                        accession: sm.accession,
                                        organism: sm.organism,
                                        title: sm.title,
                                        subname: sm.subname,
                                        sequence_raw: seq,
                                    });
                                }
                            }
                        }
                    }
                    if raw_cands.len() > prev_len {
                        r = audit_coding_ortholog_cohort(&raw_cands, cfg);
                    }
                }
                // Strictly enforce 1 ortholog per species (and unique cleaned sequence hash) across functional families.
                let mut picked: Vec<CodingOrthologCandidate> =
                    Vec::with_capacity(cfg.target_n.max(1));
                let mut seen_sp: HashSet<String> = HashSet::new();
                let mut seen_seq_hash: HashSet<String> = HashSet::new();
                // Sort accepted candidates to prefer curated RefSeq NM_ / non-PREDICTED mRNAs matching the canonical gene symbol,
                // and drop divergent tissue-specific paralogs (e.g., Rasl2-9 "RAS-like, family" or pseudogenes).
                let gsym_up = fam.gene_symbol.to_ascii_uppercase();
                let mut cands_sorted: Vec<CodingOrthologCandidate> = r
                    .accepted
                    .drain(..)
                    .filter(|c| {
                        let t_low = c.title.to_ascii_lowercase();
                        !t_low.contains("ras-like, family")
                            && !t_low.contains("rasl2")
                            && !t_low.contains("pseudogene")
                    })
                    .collect();
                cands_sorted.sort_by_key(|c| {
                    let is_nm = c.accession.starts_with("NM_");
                    let is_pred = c.title.to_ascii_uppercase().contains("PREDICTED");
                    let t_up = c.title.to_ascii_uppercase();
                    let has_sym = !gsym_up.is_empty() && t_up.contains(&gsym_up);
                    (!is_nm, !has_sym, is_pred)
                });
                for cand in cands_sorted {
                    let sp_k = norm_species_key(&cand.organism);
                    let seq_h = sha256_hex12(&clean_acgt_only(&cand.sequence_raw));
                    if !sp_k.is_empty() && seen_sp.insert(sp_k) && seen_seq_hash.insert(seq_h) {
                        picked.push(cand);
                    }
                }
                if let Some(ref pin) = cfg.pin_species_substr {
                    let pin_low = pin.to_ascii_lowercase();
                    if let Some(pos) = picked
                        .iter()
                        .position(|c| c.organism.to_ascii_lowercase().contains(&pin_low))
                    {
                        if pos > 0 {
                            let chosen = picked.remove(pos);
                            picked.insert(0, chosen);
                        }
                    }
                }
                picked.truncate(cfg.target_n.max(1));
                r.accepted = picked;
                eprintln!(
                    "  [Entrez Ortholog Guard {}] verified {}/{} clean orthologs (quarantined={})",
                    cfg.cache_key,
                    r.accepted.len(),
                    cfg.target_n,
                    r.quarantined.len()
                );
                r
            }
            CodingOrthologSource::PinnedAccessions => {
                let acc_map = batch_fetch_ncbi_accessions(&fam.pinned_accessions, val_cache_dir)?;
                let mut raw_cands = Vec::with_capacity(fam.pinned_accessions.len());
                for acc in &fam.pinned_accessions {
                    if let Some((hdr, seq)) = acc_map.get(acc) {
                        raw_cands.push(CodingOrthologCandidate {
                            accession: acc.clone(),
                            organism: parse_organism_from_fasta_hdr(hdr),
                            title: hdr.clone(),
                            subname: String::new(),
                            sequence_raw: seq.clone(),
                        });
                    }
                }
                let mut r = audit_coding_ortholog_cohort(&raw_cands, cfg);
                r.accepted.truncate(cfg.target_n.max(1));
                r
            }
        };
        all_quarantined.extend(rep.quarantined.iter().cloned());
        let min_req = if matches!(fam.source, CodingOrthologSource::RefSeqGene) {
            8.min(cfg.target_n)
        } else {
            6.min(cfg.target_n)
        };
        if rep.accepted.len() < min_req {
            return Err(format!(
                "{} ({}) ortholog guard returned only {} records (<{})",
                fam.family_code,
                cfg.cache_key,
                rep.accepted.len(),
                min_req
            ));
        }

        let mut raw_f = Vec::with_capacity(rep.accepted.len());
        let mut meta_f = Vec::with_capacity(rep.accepted.len());
        let mut org_by_id: HashMap<String, String> = HashMap::with_capacity(rep.accepted.len());
        let mut acc_by_id: HashMap<String, String> = HashMap::with_capacity(rep.accepted.len());
        let mut orf_by_id: HashMap<String, String> = HashMap::with_capacity(rep.accepted.len());
        let dom_cap = cfg.max_domain_bp.unwrap_or(cfg.max_bp);

        for (i, c) in rep.accepted.iter().enumerate() {
            let seq_up = clean_acgt_only(&c.sequence_raw);
            let orf_nt = extract_best_sense_orf_with_table(
                &seq_up,
                dom_cap.max(if cfg.preserve_frame0 { 0 } else { 2400 }),
                cfg.genetic_code_table,
                cfg.preserve_frame0,
            );
            let org_name = if c.organism.is_empty() {
                "Organism".to_string()
            } else {
                c.organism.clone()
            };
            let rec_id = format!("{}_{}", fam.family_code, c.accession);
            org_by_id.insert(rec_id.clone(), org_name.clone());
            acc_by_id.insert(rec_id.clone(), c.accession.clone());
            orf_by_id.insert(rec_id.clone(), orf_nt.clone());
            meta_f.push(MultiCompartmentNuclearRecord {
                record_id: format!("{}-{:02}", fam.family_code, i + 1),
                family_code: fam.family_code.clone(),
                accession: c.accession.clone(),
                organism: org_name.clone(),
                gene_label: c.title.chars().take(68).collect(),
                raw_length_bp: seq_up.len(),
                gc_percent: gc_percent(&orf_nt),
                sha256_prefix: sha256_hex12(&orf_nt),
            });
            raw_f.push(FastaRecord {
                id: rec_id,
                accession: c.accession.clone(),
                taxon: org_name,
                common_name: String::new(),
                family: fam.family_code.clone(),
                gene: fam.gene_symbol.clone(),
                description: c.title.clone(),
                sequence: orf_nt,
                cached_from_disk: true,
            });
        }

        let (pairs, _, cds_nt, msa_ms, q_rows) = align_and_trim_codon_core_with_qc(
            &raw_f,
            cfg.genetic_code_table,
            true,
            fam.msa_min_occ,
            cfg.min_aa_len,
            cfg.min_row_coverage,
            cfg.min_consensus_aa_identity,
            cfg.min_consensus_dayhoff6_sim,
        );
        all_quarantined.extend(q_rows);
        if pairs.len() < min_req {
            return Err(format!(
                "{} ({}) post-MSA codon QC retained only {} aligned orthologs (<{}; {} quarantined)",
                fam.family_code,
                cfg.cache_key,
                pairs.len(),
                min_req,
                rep.accepted.len().saturating_sub(pairs.len())
            ));
        }

        let matches_pdb_gene = !pdb_spec.gene_symbol.trim().is_empty()
            && fam.gene_symbol.eq_ignore_ascii_case(pdb_spec.gene_symbol.trim());
        if (matches_pdb_gene || (fi + 1 == specs.len() && pdb_orf_nt.is_empty()))
            && (!matches_pdb_gene || pdb_orf_nt.is_empty())
        {
            if let Some((surv_id, surv_seq)) = pairs.first() {
                pdb_orf_nt = orf_by_id
                    .get(surv_id)
                    .cloned()
                    .unwrap_or_else(|| clean_acgt_only(surv_seq));
                pdb_org = org_by_id
                    .get(surv_id)
                    .cloned()
                    .unwrap_or_else(|| "Reference Organism".to_string());
                pdb_acc = acc_by_id
                    .get(surv_id)
                    .cloned()
                    .unwrap_or_else(|| surv_id.clone());
            }
        }

        let kept_ids: HashSet<&str> = pairs.iter().map(|(id, _)| id.as_str()).collect();
        meta_f.retain(|m| kept_ids.contains(format!("{}_{}", fam.family_code, m.accession).as_str()));
        fam_raw_bp_sum += meta_f.iter().map(|m| m.raw_length_bp).sum::<usize>();
        nuc_aligned_cols_total += cds_nt;

        if (matches_pdb_gene || (fi + 1 == specs.len() && !wrote_supp_s1))
            && !pairs.is_empty()
            && !supp_s1_filename.is_empty()
        {
            let mut s1 = String::with_capacity(16_000);
            for (id, seq) in &pairs {
                let org = org_by_id
                    .get(id)
                    .map(|s| s.replace(' ', "_"))
                    .unwrap_or_else(|| "Organism".to_string());
                s1.push_str(&format!(">{}_{}\n{}\n", id, org, seq));
            }
            let _ = fs::write(aln_dir.join(supp_s1_filename), s1);
            wrote_supp_s1 = true;
        }

        let ml_nwk = if pairs.len() >= 4 {
            let lbls: Vec<String> = pairs.iter().map(|(id, _)| id.clone()).collect();
            let seqs: Vec<String> = pairs.iter().map(|(_, s)| s.clone()).collect();
            infer_native_ml_gene_tree(&seqs, &lbls, PhyloRunModel::GtrInvGamma4Fast).newick_tree
        } else {
            "((T1:0.1,T2:0.1):0.1,(T3:0.1,T4:0.1):0.1);".to_string()
        };
        let paml_icode = ncbi_table_to_paml_icode(cfg.genetic_code_table);
        let t_tr = Instant::now();
        let total_codons_pre = (cds_nt / 3).max(1);
        let fam_sym_label = if fam.gene_symbol.trim().is_empty() {
            fam.family_code.as_str()
        } else {
            fam.gene_symbol.trim()
        };
        let n_term_end = (total_codons_pre / 5).max(1);
        let c_term_start = ((total_codons_pre * 4) / 5).max(n_term_end + 1);
        let domain_fn = |site_1based: usize| -> String {
            if site_1based <= n_term_end {
                format!("{} N-Terminal Coding Region (Codon {})", fam_sym_label, site_1based)
            } else if site_1based >= c_term_start {
                format!("{} C-Terminal Coding Region (Codon {})", fam_sym_label, site_1based)
            } else {
                format!("{} Core Functional Domain (Codon {})", fam_sym_label, site_1based)
            }
        };
        let sel = run_native_codon_selection(
            &pairs,
            &ml_nwk,
            paml_icode,
            false,
            &domain_fn,
        );
        let tr_ms = t_tr.elapsed().as_millis().max(1);
        let total_codons = (cds_nt / 3).max(1);
        let motif_win_len = total_codons.min(54);
        let translate_aligned_codon = |c: &[u8]| -> char {
            if c == b"---" || c.iter().all(|&b| b == b'-') {
                '-'
            } else {
                let s = std::str::from_utf8(c).unwrap_or("NNN");
                if let Some(i64) = crate::codon_selection::codon_bytes_to_64idx(s.as_bytes()) {
                    crate::codon_selection::translate_codon_64(i64, paml_icode)
                } else {
                    'X'
                }
            }
        };
        // Pick an ungapped, conserved interior 54-codon window (preferring cfg.required_motifs[0] if matched)
        let mut best_start_cod = 0usize;
        if total_codons > motif_win_len {
            let mut found_req: Option<usize> = None;
            if let Some((_, first_seq)) = pairs.first() {
                let full_aa: String = first_seq
                    .as_bytes()
                    .chunks_exact(3)
                    .map(translate_aligned_codon)
                    .collect();
                for rm in &cfg.required_motifs {
                    for pat in &rm.patterns {
                        if !pat.contains('.') {
                            if let Some(idx) = full_aa.find(pat.as_str()) {
                                found_req = Some(
                                    idx.saturating_sub(6)
                                        .min(total_codons.saturating_sub(motif_win_len)),
                                );
                                break;
                            }
                        }
                    }
                    if found_req.is_some() {
                        break;
                    }
                }
            }
            if let Some(sc) = found_req {
                best_start_cod = sc;
            } else {
                let top_n = pairs.len().min(8).max(1);
                let mut best_gaps = usize::MAX;
                for sc in 0..=(total_codons - motif_win_len) {
                    let mut g_cnt = 0usize;
                    for (_, seq) in pairs.iter().take(top_n) {
                        let sb = seq.as_bytes();
                        for ci in sc..(sc + motif_win_len) {
                            let p = ci * 3;
                            if p + 3 <= sb.len() && sb[p..p + 3].contains(&b'-') {
                                g_cnt += 1;
                            }
                        }
                    }
                    if g_cnt < best_gaps {
                        best_gaps = g_cnt;
                        best_start_cod = sc;
                        if g_cnt == 0 && sc >= 2 {
                            break;
                        }
                    }
                }
            }
        }
        let motif_rows: Vec<(String, String)> = pairs
            .iter()
            .take(8)
            .map(|(id, seq)| {
                let aa: String = seq
                    .as_bytes()
                    .chunks_exact(3)
                    .skip(best_start_cod)
                    .take(motif_win_len)
                    .map(translate_aligned_codon)
                    .collect();
                let org = org_by_id.get(id).map(|s| s.as_str()).unwrap_or("Organism");
                (format!("{} | {}", id, org), aa)
            })
            .collect();

        gui_gene_families.push(SupervisedGeneFamilySelection {
            family_code: fam.family_code.clone(),
            gene_symbol: fam.gene_symbol.clone(),
            protein_function: fam.physiological_role.clone(),
            num_orthologs: pairs.len(),
            aligned_codons: cds_nt / 3,
            omega_dn_ds_native: round4(sel.m0_omega),
            omega_dn_ds_paml: round4(sel.m0_omega),
            kappa_ts_tv: round4(sel.m0_kappa),
            ln_l_m8: round4(sel.m2a_lnl),
            lrt_2delta_ln_l: round4(sel.lrt_m2a_vs_m1a_stat),
            selection_regime: if sel.lrt_m2a_vs_m1a_stat >= 5.99 {
                "Episodic Positive Selection (M2a)".to_string()
            } else {
                "Purifying Constraint (M0/M1a)".to_string()
            },
            focal_motif_window_1based: (best_start_cod + 1, best_start_cod + motif_win_len),
            consensus_motif_aa: motif_rows.first().map(|r| r.1.clone()).unwrap_or_default(),
        });
        functional_families.push(DetailedFunctionalFamily {
            family_code: fam.family_code.clone(),
            family_title: fam.family_title.clone(),
            physiological_role: fam.physiological_role.clone(),
            num_records: pairs.len(),
            aligned_bp: cds_nt,
            aligned_codons: cds_nt / 3,
            msa_cpu_ms: msa_ms,
            tree_cpu_ms: tr_ms,
            selection_result: sel,
            motif_rows,
            records_meta: meta_f,
        });
        fam_bar.inc(&format!("{} ({})", fam.family_code, fam.gene_symbol));
    }
    if !specs.is_empty() {
        fam_bar.finish(&format!("{} families + PDB {}", specs.len(), pdb_spec.pdb_id));
    }

    let stage_codon_dnds_ms = t_dnds.elapsed().as_millis().max(1);
    let pdb_opt = if pdb_orf_nt.is_empty() {
        None
    } else {
        Some(pdb_orf_nt.as_str())
    };
    let pdb_struct = build_pdb_structure_from_template(
        pdb_spec,
        run_id,
        cache_dir,
        &run_dir.join("pdb"),
        pdb_opt,
        &pdb_acc,
        &pdb_org,
    );

    Ok((
        functional_families,
        gui_gene_families,
        pdb_struct,
        nuc_aligned_cols_total,
        fam_raw_bp_sum,
        stage_codon_dnds_ms,
        all_quarantined,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pdb_dimer_interface_partner_residue_fallback() {
        let tmp = std::env::temp_dir().join("crv_test_pdb_dimer_partner_0510");
        let _ = fs::remove_dir_all(&tmp);
        let pdb_cache = tmp.join("pdb");
        let out_pdb = tmp.join("out");
        fs::create_dir_all(&pdb_cache).unwrap();
        // Minimal 2-chain dimer PDB with Chain A ASP 39 OD2 and Chain B LYS 65 NZ separated by 3.45 A (zero HETATM)
        let synthetic_pdb = concat!(
            "ATOM      1  CA  ASP A  39      10.000  10.000  10.000  1.00 18.00           C\n",
            "ATOM      2  OD2 ASP A  39      12.000  10.000  10.000  1.00 19.00           O\n",
            "ATOM      3  CA  ASP A  40      13.800  10.000  10.000  1.00 18.00           C\n",
            "ATOM      4  CA  LYS B  65      16.500  10.000  10.000  1.00 20.00           C\n",
            "ATOM      5  NZ  LYS B  65      15.450  10.000  10.000  1.00 21.00           N\n",
            "END\n"
        );
        fs::write(pdb_cache.join("9TST.pdb"), synthetic_pdb).unwrap();
        let spec = PdbTemplateSpec {
            pdb_id: "9TST".to_string(),
            chain_id: "A".to_string(),
            het_chain_id: Some("B".to_string()),
            het_resname: "LYS".to_string(),
            het_resseq: 65,
            metal_resname: None,
            anchor_resname: Some("ASP".to_string()),
            anchor_atom_name: Some("OD2".to_string()),
            cys_site: 39,
            pdb_filename: "test_dimer.pdb".to_string(),
            gene_symbol: "MASP1".to_string(),
            template_label: "9TST Test Dimer".to_string(),
            genetic_code_table: 1,
            catalytic_residues: vec!["Asp{cys} OD2 - Lys65 NZ = {fe_sg} A".to_string()],
            srs1_range: None,
            fg_lid_range: None,
            i_helix_range: None,
            cys_loop_range: None,
            l_helix_range: None,
        };
        let res = build_pdb_structure_from_template(
            &spec,
            "TEST",
            &tmp,
            &out_pdb,
            None,
            "ACC1",
            "Test spider",
        );
        assert_eq!(res.het_atoms.len(), 2, "Expected 2 heavy partner atoms from Chain B LYS 65");
        let anchor = res.proximal_cys_sg.expect("Expected salt-bridge distance to Chain B LYS 65");
        assert!((anchor.4 - 3.45).abs() < 0.01, "Expected 3.45 A salt bridge, got {}", anchor.4);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_pdb_threading_scales_beyond_480_aa_for_large_templates() {
        let tmp = std::env::temp_dir().join("crv_test_pdb_multidomain_0512");
        let _ = fs::remove_dir_all(&tmp);
        let pdb_cache = tmp.join("pdb");
        let out_pdb = tmp.join("out");
        fs::create_dir_all(&pdb_cache).unwrap();
        let cycle: [(&str, &str); 10] = [
            ("ALA", "GCT"), ("GLY", "GGT"), ("VAL", "GTT"), ("LEU", "CTG"), ("ILE", "ATC"),
            ("SER", "TCC"), ("THR", "ACC"), ("ASP", "GAC"), ("GLU", "GAA"), ("LYS", "AAG"),
        ];
        let mut lines = String::new();
        let mut nt = String::new();
        for i in 1..=650usize {
            let (tpl_res3, tgt_cod) = if i == 1 {
                ("MET", "ATG")
            } else if i == 600 {
                ("ALA", "TGG")
            } else {
                cycle[(i - 2) % cycle.len()]
            };
            lines.push_str(&format!(
                "ATOM  {:5}  CA  {} A{:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00           C\n",
                i, tpl_res3, i, (i as f64) * 3.8, 10.0, 10.0
            ));
            nt.push_str(tgt_cod);
        }
        nt.push_str("TAA");
        lines.push_str("ATOM  90001  OH  TYR A 600      12.000  10.000  10.000  1.00 20.00           O\n");
        lines.push_str("HETATM90002  O04 9SR A2007      15.600  10.000  10.000  1.00 20.00           O\nEND\n");
        fs::write(pdb_cache.join("9MDO.pdb"), &lines).unwrap();
        let spec = PdbTemplateSpec {
            pdb_id: "9MDO".to_string(),
            chain_id: "A".to_string(),
            het_chain_id: Some("A".to_string()),
            het_resname: "9SR".to_string(),
            het_resseq: 2007,
            metal_resname: None,
            anchor_resname: Some("TYR".to_string()),
            anchor_atom_name: Some("OH".to_string()),
            cys_site: 600,
            pdb_filename: "test_multidomain.pdb".to_string(),
            gene_symbol: "SCN4A".to_string(),
            template_label: "9MDO Test MultiDomain".to_string(),
            genetic_code_table: 1,
            catalytic_residues: vec!["Tyr600 OH-9SR = {fe_sg} A".to_string()],
            srs1_range: None,
            fg_lid_range: None,
            i_helix_range: None,
            cys_loop_range: None,
            l_helix_range: None,
        };
        let res = build_pdb_structure_from_template(
            &spec,
            "TEST",
            &tmp,
            &out_pdb,
            Some(&nt),
            "TEST_ACC",
            "Taricha granulosa",
        );
        assert!(res.num_residues >= 640, "expected >=640 residues, got {}", res.num_residues);
        let written = fs::read_to_string(out_pdb.join("test_multidomain.pdb")).unwrap();
        let trp_lines: Vec<&str> = written.lines().filter(|l| l.contains("TRP")).collect();
        assert!(
            written.contains("TRP A 600"),
            "codon 600 (>480 aa) must be threaded onto template! trp_lines={:?}",
            trp_lines
        );
        let _ = fs::remove_dir_all(&tmp);
    }
}
