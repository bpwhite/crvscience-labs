//! Shared Entrez nuclear-gene panel fetchers for declarative multi-compartment studies
//! (`bio_suite::nuclear_panel_util`).
//!
//! Separated from `supermatrix_audit_util.rs` to keep every crate module comfortably below
//! GitHub's 384 KB Blackbird search-index limit while sharing Entrez retry & ORF helpers.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use bio_suite_seqnet::coding_ortholog::{extract_best_sense_orf_with_table, translate_cds_with_table};

use crate::supermatrix_audit_util::{
    clean_acgt_only, discover_entrez_with_retry_shared, extract_bracket_tag,
    supermatrix_entrez_get_retry, url_encode_sm, DeclarativeLocusDef, StudySlotSpec,
};

pub(crate) fn is_non_canonical_splice_isoform(prot_or_hdr: &str) -> bool {
    let p = prot_or_hdr.to_ascii_lowercase();
    p.contains("isoform ")
        && !p.contains("isoform 1 ")
        && !p.ends_with("isoform 1")
        && !p.contains("isoform 1]")
        && !p.contains("isoform a ")
        && !p.ends_with("isoform a")
        && !p.contains("isoform a]")
        && !p.contains("isoform x1 ")
        && !p.ends_with("isoform x1")
        && !p.contains("isoform x1]")
}

pub(crate) fn is_vertebrate_squamate_nuclear_locus(loc: &str) -> bool {
    matches!(
        loc,
        "CMOS"
            | "BDNF"
            | "NT3"
            | "RAG1"
            | "RAG2"
            | "PRLR"
            | "PNN"
            | "R35"
            | "DNAH3"
            | "BMP2"
            | "ZEB2"
            | "PTGER4"
    )
}

fn vertebrate_squamate_min_bp(loc: &str) -> usize {
    match loc {
        "CMOS" | "BDNF" | "NT3" | "PTGER4" => 240,
        _ => 300,
    }
}

fn classify_vertebrate_squamate_locus_title(
    gene: &str,
    prot: &str,
    title: &str,
    len_bp: usize,
) -> Option<&'static str> {
    let g = gene.trim().to_ascii_lowercase();
    let d = format!("{} {}", prot, title).to_ascii_lowercase();
    if d.contains("mitochondri") || d.contains("pseudogene") || d.contains("microsat") {
        return None;
    }
    if (matches!(g.as_str(), "cmos" | "c-mos" | "mos")
        || d.contains("c-mos")
        || d.contains("cmos")
        || d.contains("oocyte maturation factor"))
        && !d.contains("receptor")
        && (240..=2600).contains(&len_bp)
    {
        return Some("CMOS");
    }
    if (g == "bdnf" || d.contains("bdnf") || d.contains("brain-derived neurotrophic factor"))
        && !d.contains("receptor")
        && !d.contains("antisense")
        && (240..=2800).contains(&len_bp)
    {
        return Some("BDNF");
    }
    if (matches!(g.as_str(), "nt3" | "ntf3" | "nt-3")
        || d.contains("ntf3")
        || d.contains("neurotrophin-3")
        || d.contains("neurotrophin 3")
        || d.contains(" nt3 ")
        || d.ends_with(" nt3")
        || d.contains("(nt3)"))
        && !d.contains("receptor")
        && (240..=2600).contains(&len_bp)
    {
        return Some("NT3");
    }
    if (g == "rag1"
        || d.contains("rag1")
        || d.contains("rag-1")
        || d.contains("recombination activating gene 1")
        || d.contains("recombination activating 1")
        || d.contains("recombination activating protein 1")
        || d.contains("recombination-activating protein 1"))
        && !d.contains("rag2")
        && (320..=4800).contains(&len_bp)
    {
        return Some("RAG1");
    }
    if (g == "rag2"
        || d.contains("rag2")
        || d.contains("rag-2")
        || d.contains("recombination activating gene 2")
        || d.contains("recombination activating 2")
        || d.contains("recombination activating protein 2")
        || d.contains("recombination-activating protein 2"))
        && !d.contains("rag1")
        && (300..=3200).contains(&len_bp)
    {
        return Some("RAG2");
    }
    if (g == "prlr" || d.contains("prlr") || d.contains("prolactin receptor"))
        && !d.contains("prolactin-releasing")
        && !d.contains("like")
        && (300..=3600).contains(&len_bp)
    {
        return Some("PRLR");
    }
    if (g == "pnn" || d.contains(" pnn ") || d.contains("(pnn)") || d.contains("pinin"))
        && !d.contains("interacting")
        && !d.contains("kinin")
        && (300..=4200).contains(&len_bp)
    {
        return Some("PNN");
    }
    if (matches!(g.as_str(), "r35" | "gpr149")
        || d.contains("gpr149")
        || d.contains("r35")
        || d.contains("g protein-coupled receptor 149"))
        && (300..=3200).contains(&len_bp)
    {
        return Some("R35");
    }
    if (g == "dnah3" || d.contains("dnah3") || d.contains("dynein axonemal heavy chain 3"))
        && (320..=6000).contains(&len_bp)
    {
        return Some("DNAH3");
    }
    if (g == "bmp2" || d.contains("bmp2") || d.contains("bone morphogenetic protein 2"))
        && !d.contains("receptor")
        && !d.contains("bmp2k")
        && !d.contains("kinase")
        && (300..=4200).contains(&len_bp)
    {
        return Some("BMP2");
    }
    if (matches!(g.as_str(), "zeb2" | "zfhx1b")
        || d.contains("zeb2")
        || d.contains("zfhx1b")
        || d.contains("zinc finger e-box")
        || d.contains("zinc finger homeobox"))
        && !d.contains("zeb1")
        && (300..=5200).contains(&len_bp)
    {
        return Some("ZEB2");
    }
    if (g == "ptger4"
        || d.contains("ptger4")
        || d.contains("prostaglandin e receptor 4")
        || d.contains("prostaglandin e2 receptor ep4"))
        && (260..=3200).contains(&len_bp)
    {
        return Some("PTGER4");
    }
    None
}

pub(crate) fn fetch_vertebrate_squamate_nuclear_panel(
    safe_k: &str,
    slot: &StudySlotSpec,
    org_clause: &str,
    requested_loci: &[&str],
    cache_dir: &Path,
) -> Vec<(String, String, String)> {
    let cache_path = cache_dir.join(format!("vert_nuc_panel_v5_{}.json", safe_k));
    if let Ok(raw) = fs::read_to_string(&cache_path) {
        if let Ok(parsed) = serde_json::from_str::<Vec<(String, String, String)>>(&raw) {
            if !parsed.is_empty()
                || cache_dir
                    .join("genome_cds")
                    .join(format!("{}_attempted_v1.json", safe_k))
                    .exists()
            {
                return parsed;
            }
        }
    }

    let req_sq: Vec<&str> = requested_loci
        .iter()
        .copied()
        .filter(|l| is_vertebrate_squamate_nuclear_locus(l))
        .collect();

    let mut best: HashMap<&'static str, (String, String)> = HashMap::new();
    let record_hit = |best: &mut HashMap<&'static str, (String, String)>,
                      loc: &'static str,
                      acc: String,
                      seq: String| {
        if !requested_loci.iter().any(|&r| r == loc) {
            return;
        }
        let orf = extract_best_sense_orf_with_table(&seq, 4200, 1, false);
        if orf.len() < vertebrate_squamate_min_bp(loc) {
            return;
        }
        let replace = if loc == "RAG1" {
            let new_aa = translate_cds_with_table(&orf, 1, (orf.len() / 3).max(1));
            let new_has_core =
                new_aa.contains("GMGDVSE") || new_aa.contains("ESCDG") || orf.len() >= 1800;
            best.get(loc)
                .map(|(_, prev_s)| {
                    let prev_aa = translate_cds_with_table(prev_s, 1, (prev_s.len() / 3).max(1));
                    let prev_has_core = prev_aa.contains("GMGDVSE")
                        || prev_aa.contains("ESCDG")
                        || prev_s.len() >= 1800;
                    if new_has_core != prev_has_core {
                        new_has_core
                    } else {
                        orf.len() > prev_s.len() && orf.len() <= 4200
                    }
                })
                .unwrap_or(true)
        } else {
            best.get(loc)
                .map(|(_, prev_s)| orf.len() > prev_s.len() && orf.len() <= 4200)
                .unwrap_or(true)
        };
        if replace {
            best.insert(loc, (acc, orf));
        }
    };

    const KNOWN_SQUAMATE_LOCI: [&str; 12] = [
        "CMOS", "BDNF", "NT3", "RAG1", "RAG2", "PRLR", "PNN", "R35", "DNAH3", "BMP2", "ZEB2",
        "PTGER4",
    ];
    for prev_ver in ["v4", "v3", "v2", "v1"] {
        let prev_cache_path = cache_dir.join(format!("vert_nuc_panel_{}_{}.json", prev_ver, safe_k));
        if let Ok(raw) = fs::read_to_string(&prev_cache_path) {
            if let Ok(parsed) = serde_json::from_str::<Vec<(String, String, String)>>(&raw) {
                for (loc_s, acc, seq) in parsed {
                    if let Some(&loc_ref) = KNOWN_SQUAMATE_LOCI.iter().find(|&&rl| rl == loc_s) {
                        record_hit(&mut best, loc_ref, acc, seq);
                    }
                }
            }
        }
    }
    let is_ref_acc = |a: &str| {
        a.starts_with("NP_")
            || a.starts_with("XP_")
            || a.starts_with("NM_")
            || a.starts_with("XM_")
    };
    let sq_well_covered = |loc: &str, acc: &str, len: usize| -> bool {
        let floor = if matches!(loc, "CMOS" | "BDNF" | "NT3" | "PTGER4") {
            450
        } else {
            900
        };
        is_ref_acc(acc) && len >= floor
    };
    if !req_sq.is_empty()
        && req_sq
            .iter()
            .all(|&l| best.get(l).is_some_and(|(a, s)| sq_well_covered(l, a, s.len())))
    {
        let out: Vec<(String, String, String)> = best
            .into_iter()
            .map(|(loc, (acc, seq))| (loc.to_string(), acc, seq))
            .collect();
        if let Ok(js) = serde_json::to_string(&out) {
            let _ = fs::write(&cache_path, js);
        }
        return out;
    }

    let fetch_prot_cds_query = |best: &mut HashMap<&'static str, (String, String)>, prot_q: &str, rmax: usize| {
        let es_url = format!(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=protein&retmode=json&retmax={}&tool=bio-suite-supervisor&email=labs@crvscience.com&term={}",
            rmax,
            url_encode_sm(prot_q)
        );
        if let Some(es_txt) = supermatrix_entrez_get_retry(&es_url) {
            if let Ok(js) = serde_json::from_str::<serde_json::Value>(&es_txt) {
                let ids: Vec<String> = js
                    .get("esearchresult")
                    .and_then(|e| e.get("idlist"))
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                if !ids.is_empty() {
                    let ef_url = format!(
                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=protein&id={}&rettype=fasta_cds_na&retmode=text&tool=bio-suite-supervisor&email=labs@crvscience.com",
                        url_encode_sm(&ids.join(","))
                    );
                    if let Some(fa_txt) = supermatrix_entrez_get_retry(&ef_url) {
                        let mut cur_hdr = String::new();
                        let mut cur_seq = String::new();
                        let flush_batch = |best: &mut HashMap<&'static str, (String, String)>,
                                           hdr: &str,
                                           seq: &str| {
                            if hdr.is_empty() || hdr.contains("[pseudo=true]") {
                                return;
                            }
                            let mut c: String = seq
                                .bytes()
                                .filter(|b| b.is_ascii_alphabetic())
                                .map(|b| match b.to_ascii_uppercase() {
                                    b'A' | b'C' | b'G' | b'T' => b.to_ascii_uppercase() as char,
                                    b'R' | b'M' | b'W' | b'D' | b'H' | b'V' | b'N' => 'A',
                                    b'Y' | b'S' | b'B' => 'C',
                                    b'K' => 'G',
                                    other => other as char,
                                })
                                .collect();
                            let frame_drop = if hdr.contains("[frame=2]") {
                                1
                            } else if hdr.contains("[frame=3]") {
                                2
                            } else {
                                0
                            };
                            if frame_drop > 0 && c.len() > frame_drop + 240 {
                                c = c[frame_drop..].to_string();
                            }
                            if c.len() < 240 {
                                return;
                            }
                            let gene = extract_bracket_tag(hdr, "gene");
                            let prot = extract_bracket_tag(hdr, "protein");
                            if let Some(loc) =
                                classify_vertebrate_squamate_locus_title(&gene, &prot, hdr, c.len())
                            {
                                if is_non_canonical_splice_isoform(&prot)
                                    && best
                                        .get(loc)
                                        .is_some_and(|(_, prev_s)| prev_s.len() * 10 >= c.len() * 9)
                                {
                                    return;
                                }
                                let prot_id = extract_bracket_tag(hdr, "protein_id");
                                let acc = if !prot_id.is_empty() {
                                    prot_id
                                } else {
                                    hdr.trim_start_matches('>')
                                        .split_whitespace()
                                        .next()
                                        .unwrap_or("PROT_CDS")
                                        .to_string()
                                };
                                record_hit(best, loc, acc, c);
                            }
                        };
                        for line in fa_txt.lines() {
                            if line.starts_with('>') {
                                flush_batch(best, &cur_hdr, &cur_seq);
                                cur_hdr = line.to_string();
                                cur_seq.clear();
                            } else {
                                cur_seq.push_str(line.trim());
                            }
                        }
                        flush_batch(best, &cur_hdr, &cur_seq);
                    }
                }
            }
        }
    };

    // 0. Per-missing-locus RefSeq protein priority so variant-heavy genes cannot crowd out RAG2/BMP2
    for &loc in &req_sq {
        if best
            .get(loc)
            .is_some_and(|(a, s)| sq_well_covered(loc, a, s.len()))
        {
            continue;
        }
        let loc_clause = match loc {
            "CMOS" => "CMOS[Gene] OR MOS[Gene]",
            "NT3" => "NTF3[Gene] OR NT3[Gene]",
            "R35" => "R35[Gene] OR GPR149[Gene]",
            "ZEB2" => "ZEB2[Gene] OR ZFHX1B[Gene]",
            other => {
                // e.g. RAG1[Gene], RAG2[Gene], BMP2[Gene], BDNF[Gene], PRLR[Gene], PNN[Gene], DNAH3[Gene], PTGER4[Gene]
                other
            }
        };
        let q = if loc_clause.contains('[') {
            format!("({}) AND ({}) AND refseq[Filter] NOT mitochondri*[Title] NOT pseudo*[Title]", org_clause, loc_clause)
        } else {
            format!("({}) AND {}[Gene] AND refseq[Filter] NOT mitochondri*[Title] NOT pseudo*[Title]", org_clause, loc_clause)
        };
        fetch_prot_cds_query(&mut best, &q, 16);
    }

    // 1. Fast multiplexed db=protein -> fasta_cds_na sweep if any squamate loci remain missing
    if req_sq.iter().any(|l| !best.contains_key(l)) {
        let batch_prot_q = format!(
            "({}) AND (CMOS[All Fields] OR MOS[Gene] OR \"c-mos\"[All Fields] OR BDNF[All Fields] OR NTF3[All Fields] OR NT3[All Fields] OR RAG1[All Fields] OR RAG2[All Fields] OR PRLR[All Fields] OR PNN[All Fields] OR pinin[All Fields] OR GPR149[All Fields] OR R35[All Fields] OR DNAH3[All Fields] OR BMP2[All Fields] OR ZEB2[All Fields] OR ZFHX1B[All Fields] OR PTGER4[All Fields] OR \"oocyte maturation\"[Title] OR \"brain-derived\"[Title] OR \"neurotrophin\"[Title] OR \"recombination activating\"[Title] OR \"prolactin receptor\"[Title] OR \"dynein\"[Title] OR \"bone morphogenetic\"[Title] OR \"prostaglandin E receptor 4\"[Title]) NOT mitochondri*[Title]",
            org_clause
        );
        fetch_prot_cds_query(&mut best, &batch_prot_q, 120);
    }

    // 2. Single multiplexed db=nuccore sweep if any squamate loci remain missing
    if req_sq.iter().any(|l| !best.contains_key(l)) {
        let q_nuc = format!(
            "({}) AND (CMOS[Gene] OR MOS[Gene] OR \"c-mos\"[Title] OR \"oocyte maturation factor\"[Title] OR BDNF[Gene] OR \"brain-derived neurotrophic factor\"[Title] OR NTF3[Gene] OR NT3[Gene] OR \"neurotrophin-3\"[Title] OR \"neurotrophin 3\"[Title] OR RAG1[Gene] OR \"recombination activating\"[Title] OR RAG2[Gene] OR PRLR[Gene] OR \"prolactin receptor\"[Title] OR PNN[Gene] OR pinin[Title] OR GPR149[Gene] OR R35[Gene] OR \"R35\"[Title] OR DNAH3[Gene] OR \"dynein axonemal heavy chain 3\"[Title] OR BMP2[Gene] OR \"bone morphogenetic protein 2\"[Title] OR ZEB2[Gene] OR ZFHX1B[Gene] OR PTGER4[Gene] OR \"prostaglandin E receptor 4\"[Title]) AND 280:6500[SLEN] NOT \"complete genome\"[Title] NOT \"whole genome shotgun\"[Title] NOT chromosome[Title] NOT mitochondri*[Title] NOT pseudogene[Title] NOT microsat*[Title]",
            org_clause
        );
        if let Ok(items) = discover_entrez_with_retry_shared(
            &format!("vert_nuc_batch_v4_{}", safe_k),
            &q_nuc,
            48,
            280,
            6500,
            cache_dir,
        ) {
            for (sm, raw_s) in items {
                let c = clean_acgt_only(&raw_s);
                if let Some(loc) =
                    classify_vertebrate_squamate_locus_title("", "", &sm.title, c.len())
                {
                    record_hit(&mut best, loc, sm.accession, c);
                }
            }
        }
    }

    let out: Vec<(String, String, String)> = best
        .into_iter()
        .map(|(loc, (acc, seq))| (loc.to_string(), acc, seq))
        .collect();
    if !out.is_empty() {
        if let Ok(js) = serde_json::to_string(&out) {
            let _ = fs::write(&cache_path, js);
        }
    }
    eprintln!(
        "  [Squamate Nuclear Panel] {} ({}) -> {}/{} loci",
        slot.tip_code,
        crate::privacy::abbreviate_binomial_for_cli_log(&slot.species),
        out.len(),
        requested_loci.len()
    );
    out
}

fn declarative_custom_locus_aliases(canonical: &str) -> &'static [&'static str] {
    match canonical.to_ascii_uppercase().as_str() {
        "STING1" => &["STING1", "TMEM173", "STING"],
        "TP53" => &["TP53", "P53"],
        "SLC26A5" => &["SLC26A5", "PRES"],
        "TMC1" => &["TMC1"],
        "FOXP2" => &["FOXP2"],
        "CDH23" => &["CDH23"],
        "PRRX1" => &["PRRX1", "PMX1"],
        "HOXD13" => &["HOXD13"],
        "TBX5" => &["TBX5"],
        "GHR" => &["GHR"],
        "IGF1R" => &["IGF1R"],
        "EF1A" => &["EF1A", "EF-1A", "EF1ALPHA100E", "EF1ALPHA48D", "EEF1A1"],
        "EF2" => &["EF2", "EEF2"],
        "LWO" => &["LWO", "RH1", "OP1", "NINA E"],
        "HSP70" => &["HSP70", "HSC70", "HSC70-4", "HSC70-3"],
        "HSP90" => &["HSP90", "HSP83", "HSP90AA1"],
        "ACTB" => &["ACTB", "ACT5C", "ACT87E", "ACTIN"],
        "TUBA" => &["TUBA", "ALPHATUB84B", "TUBA1A"],
        "RPB1" => &["RPB1", "RPII215", "POLR2A"],
        "ATP1A" => &["ATP1A", "ATPALPHA", "ATP1A1"],
        "AK" => &["AK", "ARGK"],
        "GS2" => &["GS2", "GLNS", "GLUL"],
        "ACE1" => &["ACE1", "ACE-1", "ACE", "ACHE"],
        "P2RX4" => &["P2RX4", "P2RX4A", "P2RX4B", "P2X4"],
        "SCN4AA" => &["SCN4AA", "SCN4AB", "SCN4A"],
        "RH1" => &["RH1", "RHO", "RHO1", "RHODOPSIN"],
        _ => &[],
    }
}

pub(crate) fn fetch_declarative_nuclear_gene_panel(
    safe_k: &str,
    slot: &StudySlotSpec,
    org_clause: &str,
    locus_defs: &[DeclarativeLocusDef],
    cache_dir: &Path,
) -> Vec<(String, String, String)> {
    let custom_loci: Vec<&DeclarativeLocusDef> = locus_defs
        .iter()
        .filter(|ld| {
            ld.is_nuclear
                && ld.is_protein_coding
                && !ld.canonical.starts_with("univ_")
                && !is_vertebrate_squamate_nuclear_locus(&ld.canonical)
        })
        .collect();
    if custom_loci.is_empty() {
        return Vec::new();
    }

    let cache_path = cache_dir.join(format!("decl_nuc_panel_v2_{}.json", safe_k));
    if let Ok(raw) = fs::read_to_string(&cache_path) {
        if let Ok(parsed) = serde_json::from_str::<Vec<(String, String, String)>>(&raw) {
            if !parsed.is_empty()
                || cache_dir
                    .join("genome_cds")
                    .join(format!("{}_attempted_v1.json", safe_k))
                    .exists()
            {
                return parsed;
            }
        }
    }

    let mut best: HashMap<String, (bool, String, String)> = HashMap::new();
    let v1_cache_path = cache_dir.join(format!("decl_nuc_panel_v1_{}.json", safe_k));
    if let Ok(raw) = fs::read_to_string(&v1_cache_path) {
        if let Ok(parsed) = serde_json::from_str::<Vec<(String, String, String)>>(&raw) {
            for (loc_s, acc, seq) in parsed {
                if let Some(&ld) = custom_loci.iter().find(|ld| ld.canonical == loc_s) {
                    if seq.len() >= ld.min_bp && seq.len() <= ld.max_bp.max(4200) {
                        let is_ref = acc.starts_with("NP_")
                            || acc.starts_with("XP_")
                            || acc.starts_with("NM_")
                            || acc.starts_with("XM_");
                        best.insert(loc_s, (is_ref, acc, seq));
                    }
                }
            }
        }
    }
    let decl_well_covered = |ld: &DeclarativeLocusDef, is_ref: bool, len: usize| -> bool {
        is_ref && len >= ((ld.max_bp * 3) / 5).max(ld.min_bp)
    };
    if custom_loci.iter().all(|ld| {
        best.get(&ld.canonical)
            .is_some_and(|(is_ref, _, s)| decl_well_covered(ld, *is_ref, s.len()))
    }) {
        let out: Vec<(String, String, String)> = best
            .into_iter()
            .map(|(loc, (_, acc, seq))| (loc, acc, seq))
            .collect();
        if let Ok(js) = serde_json::to_string(&out) {
            let _ = fs::write(&cache_path, js);
        }
        return out;
    }

    let record_hit = |best: &mut HashMap<String, (bool, String, String)>,
                      ld: &DeclarativeLocusDef,
                      acc: String,
                      seq: String,
                      is_refseq: bool| {
        let orf = extract_best_sense_orf_with_table(&seq, ld.max_bp.max(4200), 1, false);
        if orf.len() < ld.min_bp || orf.len() > ld.max_bp.max(4200) {
            return;
        }
        let aa = translate_cds_with_table(&orf, 1, (orf.len() / 3).max(1));
        if aa.contains('*') {
            return;
        }
        let replace = best
            .get(&ld.canonical)
            .map(|(prev_ref, _, prev_s)| {
                if is_refseq != *prev_ref {
                    is_refseq
                } else {
                    orf.len() > prev_s.len()
                }
            })
            .unwrap_or(true);
        if replace {
            best.insert(ld.canonical.clone(), (is_refseq, acc, orf));
        }
    };

    let match_locus =
        |gene: &str, prot: &str, hdr_or_title: &str, len_bp: usize| -> Option<&DeclarativeLocusDef> {
            let g_up = gene.trim().to_ascii_uppercase();
            let d_low = format!("{} {}", prot, hdr_or_title).to_ascii_lowercase();
            if d_low.contains("mitochondri")
                || d_low.contains("pseudogene")
                || d_low.contains("[pseudo=true]")
                || d_low.contains("microsat")
                || d_low.contains("noncoding")
            {
                return None;
            }
            for &ld in &custom_loci {
                // Allow UTR headroom before ORF slicing in `record_hit` (e.g. ~11.5–13.5 kb CDH23 NM_* mRNAs).
                if len_bp < ld.min_bp || len_bp > ld.max_bp.max(4200) + 6000 {
                    continue;
                }
                let sym_up = ld.canonical.to_ascii_uppercase();
                let aliases = declarative_custom_locus_aliases(&ld.canonical);
                if !g_up.is_empty() {
                    if g_up == sym_up || aliases.iter().any(|&a| g_up == a) {
                        return Some(ld);
                    }
                    continue;
                }
                let sym_low = ld.canonical.to_ascii_lowercase();
                let disp_low = ld.display_name.to_ascii_lowercase();
                if (d_low.contains(&format!("({})", sym_low))
                    || d_low.contains(&format!(" {} ", sym_low))
                    || d_low.contains(&format!(" {} ", disp_low)))
                    && !d_low.contains("-like")
                    && !d_low.contains(" like")
                {
                    return Some(ld);
                }
            }
            None
        };

    let run_decl_prot_batch = |best: &mut HashMap<String, (bool, String, String)>, prot_q: &str, rmax: usize| {
        let es_url = format!(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=protein&retmode=json&retmax={}&tool=bio-suite-supervisor&email=labs@crvscience.com&term={}",
            rmax,
            url_encode_sm(prot_q)
        );
        if let Some(es_txt) = supermatrix_entrez_get_retry(&es_url) {
            if let Ok(js) = serde_json::from_str::<serde_json::Value>(&es_txt) {
                let ids: Vec<String> = js
                    .get("esearchresult")
                    .and_then(|e| e.get("idlist"))
                    .and_then(|a| a.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                if !ids.is_empty() {
                    let ef_url = format!(
                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=protein&id={}&rettype=fasta_cds_na&retmode=text&tool=bio-suite-supervisor&email=labs@crvscience.com",
                        url_encode_sm(&ids.join(","))
                    );
                    if let Some(fa_txt) = supermatrix_entrez_get_retry(&ef_url) {
                        let mut cur_hdr = String::new();
                        let mut cur_seq = String::new();
                        let flush_batch =
                            |best: &mut HashMap<String, (bool, String, String)>, hdr: &str, seq: &str| {
                                if hdr.is_empty() || hdr.contains("[pseudo=true]") {
                                    return;
                                }
                                let mut c: String = seq
                                    .bytes()
                                    .filter(|b| b.is_ascii_alphabetic())
                                    .map(|b| match b.to_ascii_uppercase() {
                                        b'A' | b'C' | b'G' | b'T' => b.to_ascii_uppercase() as char,
                                        b'R' | b'M' | b'W' | b'D' | b'H' | b'V' | b'N' => 'A',
                                        b'Y' | b'S' | b'B' => 'C',
                                        b'K' => 'G',
                                        other => other as char,
                                    })
                                    .collect();
                                let frame_drop = if hdr.contains("[frame=2]") {
                                    1
                                } else if hdr.contains("[frame=3]") {
                                    2
                                } else {
                                    0
                                };
                                if frame_drop > 0 && c.len() > frame_drop + 240 {
                                    c = c[frame_drop..].to_string();
                                }
                                let gene = extract_bracket_tag(hdr, "gene");
                                let prot = extract_bracket_tag(hdr, "protein");
                                if let Some(ld) = match_locus(&gene, &prot, hdr, c.len()) {
                                    let prot_id = extract_bracket_tag(hdr, "protein_id");
                                    let acc = if !prot_id.is_empty() {
                                        prot_id
                                    } else {
                                        hdr.trim_start_matches('>')
                                            .split_whitespace()
                                            .next()
                                            .unwrap_or("PROT_CDS")
                                            .to_string()
                                    };
                                    let is_refseq =
                                        acc.starts_with("NP_") || acc.starts_with("XP_");
                                    if is_non_canonical_splice_isoform(&prot)
                                        && best.get(&ld.canonical).is_some_and(|(prev_ref, _, prev_s)| {
                                            *prev_ref && prev_s.len() * 10 >= c.len() * 9
                                        })
                                    {
                                        return;
                                    }
                                    record_hit(best, ld, acc, c, is_refseq);
                                }
                            };
                        for line in fa_txt.lines() {
                            if line.starts_with('>') {
                                flush_batch(best, &cur_hdr, &cur_seq);
                                cur_hdr = line.to_string();
                                cur_seq.clear();
                            } else {
                                cur_seq.push_str(line.trim());
                            }
                        }
                        flush_batch(best, &cur_hdr, &cur_seq);
                    }
                }
            }
        }
    };

    // 1. Batched RefSeq db=protein -> fasta_cds_na lookup for missing or short-isoform custom loci
    let build_gene_terms = |loci: &[&DeclarativeLocusDef]| -> Vec<String> {
        let mut terms = Vec::with_capacity(loci.len() * 2);
        for &ld in loci {
            let aliases = declarative_custom_locus_aliases(&ld.canonical);
            if aliases.is_empty() {
                terms.push(format!("{}[Gene]", ld.canonical));
            } else {
                for &al in aliases {
                    terms.push(format!("{}[Gene]", al));
                }
            }
        }
        terms
    };
    let miss1: Vec<&DeclarativeLocusDef> = custom_loci
        .iter()
        .copied()
        .filter(|ld| {
            !best
                .get(&ld.canonical)
                .is_some_and(|(is_ref, _, s)| decl_well_covered(ld, *is_ref, s.len()))
        })
        .collect();
    if !miss1.is_empty() {
        let gt = build_gene_terms(&miss1);
        let q_ref = format!(
            "({}) AND ({}) AND refseq[Filter] NOT mitochondri*[Title] NOT pseudo*[Title]",
            org_clause,
            gt.join(" OR ")
        );
        run_decl_prot_batch(&mut best, &q_ref, 120);
    }

    // 1b. Per-locus RefSeq db=protein rescue if isoform/variant floods crowded any locus
    for &ld in &custom_loci {
        if best
            .get(&ld.canonical)
            .is_some_and(|(is_ref, _, s)| decl_well_covered(ld, *is_ref, s.len()))
        {
            continue;
        }
        let gt = build_gene_terms(&[ld]);
        let q_one = format!(
            "({}) AND ({}) AND refseq[Filter] NOT mitochondri*[Title] NOT pseudo*[Title]",
            org_clause,
            gt.join(" OR ")
        );
        run_decl_prot_batch(&mut best, &q_one, 32);
    }

    // 1c. Unfiltered GenBank db=protein fallback if any locus lacks RefSeq protein annotation
    let miss2: Vec<&DeclarativeLocusDef> = custom_loci
        .iter()
        .copied()
        .filter(|ld| !best.contains_key(&ld.canonical))
        .collect();
    if !miss2.is_empty() {
        let gt = build_gene_terms(&miss2);
        let q_gb = format!(
            "({}) AND ({}) NOT mitochondri*[Title] NOT pseudo*[Title]",
            org_clause,
            gt.join(" OR ")
        );
        run_decl_prot_batch(&mut best, &q_gb, 120);
    }

    // 2. Fallback batched db=nuccore biomol_mrna[PROP] sweep (RefSeq first, then general mRNA)
    let missing_terms: Vec<String> = custom_loci
        .iter()
        .filter(|ld| !best.contains_key(&ld.canonical))
        .map(|ld| format!("{}[Gene]", ld.canonical))
        .collect();
    if !missing_terms.is_empty() {
        let q_mrna_ref = format!(
            "({}) AND ({}) AND biomol_mrna[PROP] AND refseq[Filter] AND 280:16500[SLEN] NOT mitochondri*[Title] NOT pseudogene[Title]",
            org_clause,
            missing_terms.join(" OR ")
        );
        if let Ok(items) = discover_entrez_with_retry_shared(
            &format!("decl_nuc_mrna_ref_v2_{}", safe_k),
            &q_mrna_ref,
            24,
            280,
            16500,
            cache_dir,
        ) {
            for (sm, raw_s) in items {
                let c = clean_acgt_only(&raw_s);
                if let Some(ld) = match_locus("", "", &sm.title, c.len()) {
                    let is_refseq =
                        sm.accession.starts_with("NM_") || sm.accession.starts_with("XM_");
                    record_hit(&mut best, ld, sm.accession, c, is_refseq);
                }
            }
        }
    }
    let missing_terms2: Vec<String> = custom_loci
        .iter()
        .filter(|ld| !best.contains_key(&ld.canonical))
        .map(|ld| format!("{}[Gene]", ld.canonical))
        .collect();
    if !missing_terms2.is_empty() {
        let q_mrna = format!(
            "({}) AND ({}) AND biomol_mrna[PROP] AND 280:16500[SLEN] NOT mitochondri*[Title] NOT pseudogene[Title]",
            org_clause,
            missing_terms2.join(" OR ")
        );
        if let Ok(items) = discover_entrez_with_retry_shared(
            &format!("decl_nuc_mrna_v2_{}", safe_k),
            &q_mrna,
            40,
            280,
            16500,
            cache_dir,
        ) {
            for (sm, raw_s) in items {
                let c = clean_acgt_only(&raw_s);
                if let Some(ld) = match_locus("", "", &sm.title, c.len()) {
                    let is_refseq =
                        sm.accession.starts_with("NM_") || sm.accession.starts_with("XM_");
                    record_hit(&mut best, ld, sm.accession, c, is_refseq);
                }
            }
        }
    }

    let out: Vec<(String, String, String)> = best
        .into_iter()
        .map(|(loc, (_, acc, seq))| (loc, acc, seq))
        .collect();
    if !out.is_empty() {
        if let Ok(js) = serde_json::to_string(&out) {
            let _ = fs::write(&cache_path, js);
        }
    }
    eprintln!(
        "  [Declarative Nuclear Panel] {} ({}) -> {}/{} custom loci",
        slot.tip_code,
        crate::privacy::abbreviate_binomial_for_cli_log(&slot.species),
        out.len(),
        custom_loci.len()
    );
    out
}

/// Fetches a per-species complete mitogenome (`RefSeq` first, then GenBank fallback) when pooled
/// cohort queries omit a species (e.g. Sorex araneus, Miniopterus natalensis, Pteronotus).
pub(crate) fn fetch_missing_slot_mitogenome(
    safe_k: &str,
    org_clause: &str,
    cache_dir: &Path,
) -> Option<(String, String, String, String)> {
    let cache_path = cache_dir.join(format!("slot_mito_v1_{}.json", safe_k));
    if let Ok(raw) = fs::read_to_string(&cache_path) {
        if let Ok(parsed) = serde_json::from_str::<Option<(String, String, String, String)>>(&raw) {
            return parsed;
        }
    }
    let q_ref = format!(
        "{} AND mitochondrion[Filter] AND refseq[Filter] AND 15000:19500[SLEN]",
        org_clause
    );
    let mut best_hit: Option<(String, String, String, String)> = None;
    for (ck, q) in [
        (format!("slot_mito_ref_{}", safe_k), q_ref),
        (
            format!("slot_mito_gb_{}", safe_k),
            format!(
                "{} AND mitochondrion[Filter] AND \"complete genome\"[Title] AND 15000:19500[SLEN]",
                org_clause
            ),
        ),
    ] {
        if let Ok(items) = discover_entrez_with_retry_shared(&ck, &q, 2, 15000, 19500, cache_dir) {
            for (sm, raw_s) in items {
                let tl = sm.title.to_ascii_lowercase();
                if tl.contains("chloroplast") || tl.contains("plastid") {
                    continue;
                }
                let c = clean_acgt_only(&raw_s);
                if c.len() >= 14_000
                    && best_hit
                        .as_ref()
                        .is_none_or(|(_, _, _, prev_c)| c.len() > prev_c.len())
                {
                    best_hit = Some((sm.accession, sm.organism, sm.title, c));
                }
            }
        }
        if best_hit.is_some() {
            break;
        }
    }
    if let Ok(js) = serde_json::to_string(&best_hit) {
        let _ = fs::write(&cache_path, js);
    }
    best_hit
}
