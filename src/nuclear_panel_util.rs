//! Shared Entrez nuclear-gene panel fetchers for declarative multi-compartment studies
//! (`bio_suite::nuclear_panel_util`).
//!
//! Separated from `supermatrix_audit_util.rs` to keep every crate module comfortably below
//! GitHub's 384 KB Blackbird search-index limit while sharing Entrez retry & ORF helpers.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use bio_suite_seqnet::coding_ortholog::{extract_best_sense_orf_with_table, translate_cds_with_table};
use serde::{Deserialize, Serialize};

use crate::supermatrix_audit_util::{
    clean_acgt_only, discover_entrez_with_retry_shared, extract_bracket_tag,
    supermatrix_entrez_get_retry, url_encode_sm, DeclarativeLocusDef, StudySlotSpec,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct NegativePanelCacheSentinel {
    negative_cache: bool,
    status: String,
    #[serde(default)]
    requested_loci: Vec<String>,
    #[serde(default)]
    entries: Vec<(String, String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PositivePanelCacheEnvelope {
    entries: Vec<(String, String, String)>,
    #[serde(default)]
    requested_loci: Vec<String>,
}

fn read_existing_positive_panel_entries(cache_path: &Path) -> Vec<(String, String, String)> {
    let Ok(raw) = fs::read_to_string(cache_path) else {
        return Vec::new();
    };
    if let Ok(env) = serde_json::from_str::<PositivePanelCacheEnvelope>(&raw) {
        return env.entries;
    }
    if let Ok(parsed) = serde_json::from_str::<Vec<(String, String, String)>>(&raw) {
        return parsed;
    }
    Vec::new()
}

fn read_nuclear_panel_cache(
    cache_path: &Path,
    cache_dir: &Path,
    safe_k: &str,
    requested_loci: &[String],
) -> Option<Vec<(String, String, String)>> {
    let raw = fs::read_to_string(cache_path).ok()?;
    if let Ok(env) = serde_json::from_str::<PositivePanelCacheEnvelope>(&raw) {
        let all_covered = requested_loci.is_empty()
            || requested_loci.iter().all(|loc| {
                env.requested_loci.iter().any(|cached| cached == loc)
                    || env.entries.iter().any(|(k, _, _)| k == loc)
            });
        if all_covered {
            return Some(env.entries);
        }
        return None;
    }
    if let Ok(parsed) = serde_json::from_str::<Vec<(String, String, String)>>(&raw) {
        if parsed.is_empty() {
            if cache_dir
                .join("genome_cds")
                .join(format!("{}_attempted_v1.json", safe_k))
                .exists()
            {
                return Some(parsed);
            }
            return None;
        }
        let all_covered = requested_loci.is_empty()
            || requested_loci
                .iter()
                .all(|loc| parsed.iter().any(|(k, _, _)| k == loc));
        if all_covered {
            return Some(parsed);
        }
        return None;
    }
    if let Ok(sentinel) = serde_json::from_str::<NegativePanelCacheSentinel>(&raw) {
        if sentinel.negative_cache
            && sentinel.entries.is_empty()
            && (sentinel.requested_loci.is_empty()
                || requested_loci
                    .iter()
                    .all(|loc| sentinel.requested_loci.iter().any(|cached| cached == loc)))
        {
            return Some(Vec::new());
        }
    }
    None
}

fn write_nuclear_panel_cache(
    cache_path: &Path,
    out: &[(String, String, String)],
    requested_loci: &[String],
    had_transient_error: bool,
) {
    let mut sorted_loci = requested_loci.to_vec();
    sorted_loci.sort();
    sorted_loci.dedup();
    if !out.is_empty() {
        let covered_loci = if had_transient_error {
            let mut present: Vec<String> = out.iter().map(|(loc, _, _)| loc.clone()).collect();
            present.sort();
            present.dedup();
            present
        } else {
            sorted_loci
        };
        let env = PositivePanelCacheEnvelope {
            entries: out.to_vec(),
            requested_loci: covered_loci,
        };
        if let Ok(js) = serde_json::to_string(&env) {
            let _ = fs::write(cache_path, js);
        }
    } else if !had_transient_error && !sorted_loci.is_empty() {
        let sentinel = NegativePanelCacheSentinel {
            negative_cache: true,
            status: "no_hits".to_string(),
            requested_loci: sorted_loci,
            entries: Vec::new(),
        };
        if let Ok(js) = serde_json::to_string(&sentinel) {
            let _ = fs::write(cache_path, js);
        }
    }
}

fn parse_esearch_idlist_strict(es_txt: &str) -> Result<Vec<String>, String> {
    let js: serde_json::Value =
        serde_json::from_str(es_txt).map_err(|e| format!("esearch JSON parse error: {}", e))?;
    if let Some(err) = js.get("error").and_then(|v| v.as_str()) {
        return Err(format!("esearch API error: {}", err));
    }
    let es = js
        .get("esearchresult")
        .ok_or_else(|| "esearch response missing esearchresult".to_string())?;
    if let Some(err) = es.get("ERROR").and_then(|v| v.as_str()) {
        return Err(format!("esearchresult ERROR: {}", err));
    }
    let arr = es
        .get("idlist")
        .and_then(|a| a.as_array())
        .ok_or_else(|| "esearchresult missing idlist array".to_string())?;
    Ok(arr
        .iter()
        .filter_map(|v| v.as_str().map(|s| s.to_string()))
        .collect())
}

fn is_error_fasta_payload(fa_txt: &str) -> bool {
    let t = fa_txt.trim_start();
    t.starts_with('<') || t.starts_with("{\"error\"")
}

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
    let mut get_url = |url: &str| supermatrix_entrez_get_retry(url);
    let mut discover_nuc =
        |key: &str, term: &str, target: usize, min_l: usize, max_l: usize, dir: &Path| {
            discover_entrez_with_retry_shared(key, term, target, min_l, max_l, dir).map(|items| {
                items
                    .into_iter()
                    .map(|(sm, raw_s)| (sm.accession, sm.title, raw_s))
                    .collect()
            })
        };
    fetch_vertebrate_squamate_nuclear_panel_with(
        safe_k,
        slot,
        org_clause,
        requested_loci,
        cache_dir,
        &mut get_url,
        &mut discover_nuc,
    )
    .unwrap_or_default()
}

fn fetch_vertebrate_squamate_nuclear_panel_with<FGet, FNuc>(
    safe_k: &str,
    slot: &StudySlotSpec,
    org_clause: &str,
    requested_loci: &[&str],
    cache_dir: &Path,
    get_url: &mut FGet,
    discover_nuc: &mut FNuc,
) -> Result<Vec<(String, String, String)>, String>
where
    FGet: FnMut(&str) -> Option<String>,
    FNuc: FnMut(&str, &str, usize, usize, usize, &Path) -> Result<Vec<(String, String, String)>, String>,
{
    let req_sq: Vec<&str> = requested_loci
        .iter()
        .copied()
        .filter(|l| is_vertebrate_squamate_nuclear_locus(l))
        .collect();
    let req_sq_owned: Vec<String> = req_sq.iter().map(|s| (*s).to_string()).collect();

    let cache_path = cache_dir.join(format!("vert_nuc_panel_v5_{}.json", safe_k));
    if let Some(cached) = read_nuclear_panel_cache(&cache_path, cache_dir, safe_k, &req_sq_owned) {
        return Ok(cached);
    }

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
        return Ok(out);
    }

    let mut last_err: Option<String> = None;
    let fetch_prot_cds_query =
        |best: &mut HashMap<&'static str, (String, String)>,
         prot_q: &str,
         rmax: usize,
         get_url: &mut FGet,
         last_err: &mut Option<String>| {
            let es_url = format!(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=protein&retmode=json&retmax={}&tool=bio-suite-supervisor&email=labs@crvscience.com&term={}",
                rmax,
                url_encode_sm(prot_q)
            );
            let Some(es_txt) = get_url(&es_url) else {
                *last_err = Some("vertebrate esearch HTTP/network failure".to_string());
                return;
            };
            let ids = match parse_esearch_idlist_strict(&es_txt) {
                Ok(ids) => ids,
                Err(err) => {
                    *last_err = Some(err);
                    return;
                }
            };
            if !ids.is_empty() {
                let ef_url = format!(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=protein&id={}&rettype=fasta_cds_na&retmode=text&tool=bio-suite-supervisor&email=labs@crvscience.com",
                    url_encode_sm(&ids.join(","))
                );
                let Some(fa_txt) = get_url(&ef_url) else {
                    *last_err = Some("vertebrate efetch HTTP/network failure".to_string());
                    return;
                };
                if is_error_fasta_payload(&fa_txt) {
                    *last_err = Some("vertebrate efetch error payload".to_string());
                    return;
                }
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
        fetch_prot_cds_query(&mut best, &q, 16, get_url, &mut last_err);
    }

    // 1. Fast multiplexed db=protein -> fasta_cds_na sweep if any squamate loci remain missing
    if req_sq.iter().any(|l| !best.contains_key(l)) {
        let batch_prot_q = format!(
            "({}) AND (CMOS[All Fields] OR MOS[Gene] OR \"c-mos\"[All Fields] OR BDNF[All Fields] OR NTF3[All Fields] OR NT3[All Fields] OR RAG1[All Fields] OR RAG2[All Fields] OR PRLR[All Fields] OR PNN[All Fields] OR pinin[All Fields] OR GPR149[All Fields] OR R35[All Fields] OR DNAH3[All Fields] OR BMP2[All Fields] OR ZEB2[All Fields] OR ZFHX1B[All Fields] OR PTGER4[All Fields] OR \"oocyte maturation\"[Title] OR \"brain-derived\"[Title] OR \"neurotrophin\"[Title] OR \"recombination activating\"[Title] OR \"prolactin receptor\"[Title] OR \"dynein\"[Title] OR \"bone morphogenetic\"[Title] OR \"prostaglandin E receptor 4\"[Title]) NOT mitochondri*[Title]",
            org_clause
        );
        fetch_prot_cds_query(&mut best, &batch_prot_q, 120, get_url, &mut last_err);
    }

    // 2. Single multiplexed db=nuccore sweep if any squamate loci remain missing
    if req_sq.iter().any(|l| !best.contains_key(l)) {
        let q_nuc = format!(
            "({}) AND (CMOS[Gene] OR MOS[Gene] OR \"c-mos\"[Title] OR \"oocyte maturation factor\"[Title] OR BDNF[Gene] OR \"brain-derived neurotrophic factor\"[Title] OR NTF3[Gene] OR NT3[Gene] OR \"neurotrophin-3\"[Title] OR \"neurotrophin 3\"[Title] OR RAG1[Gene] OR \"recombination activating\"[Title] OR RAG2[Gene] OR PRLR[Gene] OR \"prolactin receptor\"[Title] OR PNN[Gene] OR pinin[Title] OR GPR149[Gene] OR R35[Gene] OR \"R35\"[Title] OR DNAH3[Gene] OR \"dynein axonemal heavy chain 3\"[Title] OR BMP2[Gene] OR \"bone morphogenetic protein 2\"[Title] OR ZEB2[Gene] OR ZFHX1B[Gene] OR PTGER4[Gene] OR \"prostaglandin E receptor 4\"[Title]) AND 280:6500[SLEN] NOT \"complete genome\"[Title] NOT \"whole genome shotgun\"[Title] NOT chromosome[Title] NOT mitochondri*[Title] NOT pseudogene[Title] NOT microsat*[Title]",
            org_clause
        );
        match discover_nuc(
            &format!("vert_nuc_batch_v4_{}", safe_k),
            &q_nuc,
            48,
            280,
            6500,
            cache_dir,
        ) {
            Ok(items) => {
                for (acc, title, raw_s) in items {
                    let c = clean_acgt_only(&raw_s);
                    if let Some(loc) =
                        classify_vertebrate_squamate_locus_title("", "", &title, c.len())
                    {
                        record_hit(&mut best, loc, acc, c);
                    }
                }
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }

    let out: Vec<(String, String, String)> = best
        .into_iter()
        .map(|(loc, (acc, seq))| (loc.to_string(), acc, seq))
        .collect();
    let had_transient_error = last_err.is_some();
    write_nuclear_panel_cache(&cache_path, &out, &req_sq_owned, had_transient_error);
    eprintln!(
        "  [Squamate Nuclear Panel] {} ({}) -> {}/{} loci",
        slot.tip_code,
        crate::privacy::abbreviate_binomial_for_cli_log(&slot.species),
        out.len(),
        requested_loci.len()
    );
    if out.is_empty() {
        if let Some(err) = last_err {
            return Err(err);
        }
    }
    Ok(out)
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
        "CALR" => &["CALR", "CRT", "CALRETICULIN"],
        "FER1" => &["FER1", "FER", "FTH1", "FERRITIN"],
        "P2RX4" => &["P2RX4", "P2RX4A", "P2RX4B", "P2X4"],
        "SCN4AA" => &["SCN4AA", "SCN4AB", "SCN4A"],
        "RH1" => &["RH1", "RHO", "RHO1", "RHODOPSIN"],
        _ => &[],
    }
}

fn is_uninformative_loc_gene_symbol(g_up: &str) -> bool {
    g_up.starts_with("LOC") && g_up.len() > 3 && g_up[3..].bytes().all(|b| b.is_ascii_digit())
}

fn extract_gene_terms_from_entrez_query(query: &str) -> Vec<String> {
    let mut genes = Vec::new();
    let marker = "[Gene]";
    let bytes = query.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = query[pos..].find(marker) {
        let m_idx = pos + rel;
        let term_end = m_idx;
        let term_start = if term_end > 0 && bytes[term_end - 1] == b'"' {
            query[..term_end - 1].rfind('"').map(|q| q + 1).unwrap_or(0)
        } else {
            query[..term_end]
                .rfind(|c: char| c.is_whitespace() || c == '(' || c == ')')
                .map(|i| i + 1)
                .unwrap_or(0)
        };
        let raw_term = query[term_start..term_end]
            .trim_matches('"')
            .trim()
            .to_ascii_uppercase();
        let before_pos = if term_start > 0 && bytes[term_start - 1] == b'"' {
            term_start - 1
        } else {
            term_start
        };
        let prefix = query[..before_pos].trim_end();
        let is_not = prefix.ends_with("NOT") || prefix.ends_with("not");
        if !is_not && !raw_term.is_empty() && !genes.contains(&raw_term) {
            genes.push(raw_term);
        }
        pos = m_idx + marker.len();
    }
    genes
}

fn extract_title_terms_from_entrez_query(query: &str) -> (Vec<String>, Vec<String>) {
    let mut includes = Vec::new();
    let mut excludes = Vec::new();
    let marker = "[Title]";
    let bytes = query.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = query[pos..].find(marker) {
        let m_idx = pos + rel;
        let term_end = m_idx;
        let term_start = if term_end > 0 && bytes[term_end - 1] == b'"' {
            query[..term_end - 1].rfind('"').map(|q| q + 1).unwrap_or(0)
        } else {
            query[..term_end]
                .rfind(|c: char| c.is_whitespace() || c == '(' || c == ')')
                .map(|i| i + 1)
                .unwrap_or(0)
        };
        let raw_term = query[term_start..term_end]
            .trim_matches('"')
            .trim()
            .to_ascii_lowercase();
        let before_pos = if term_start > 0 && bytes[term_start - 1] == b'"' {
            term_start - 1
        } else {
            term_start
        };
        let prefix = query[..before_pos].trim_end();
        let is_not = prefix.ends_with("NOT") || prefix.ends_with("not");
        if raw_term.len() >= 3 {
            if is_not {
                excludes.push(raw_term);
            } else {
                includes.push(raw_term);
            }
        }
        pos = m_idx + marker.len();
    }
    (includes, excludes)
}

pub(crate) fn fetch_declarative_nuclear_gene_panel(
    safe_k: &str,
    slot: &StudySlotSpec,
    org_clause: &str,
    locus_defs: &[DeclarativeLocusDef],
    cache_dir: &Path,
) -> Vec<(String, String, String)> {
    let mut get_url = |url: &str| supermatrix_entrez_get_retry(url);
    let mut discover_nuc =
        |key: &str, term: &str, target: usize, min_l: usize, max_l: usize, dir: &Path| {
            discover_entrez_with_retry_shared(key, term, target, min_l, max_l, dir).map(|items| {
                items
                    .into_iter()
                    .map(|(sm, raw_s)| (sm.accession, sm.title, raw_s))
                    .collect()
            })
        };
    fetch_declarative_nuclear_gene_panel_with(
        safe_k,
        slot,
        org_clause,
        locus_defs,
        cache_dir,
        &mut get_url,
        &mut discover_nuc,
    )
    .unwrap_or_default()
}

fn fetch_declarative_nuclear_gene_panel_with<FGet, FNuc>(
    safe_k: &str,
    slot: &StudySlotSpec,
    org_clause: &str,
    locus_defs: &[DeclarativeLocusDef],
    cache_dir: &Path,
    get_url: &mut FGet,
    discover_nuc: &mut FNuc,
) -> Result<Vec<(String, String, String)>, String>
where
    FGet: FnMut(&str) -> Option<String>,
    FNuc: FnMut(&str, &str, usize, usize, usize, &Path) -> Result<Vec<(String, String, String)>, String>,
{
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
        return Ok(Vec::new());
    }
    let req_custom_owned: Vec<String> = custom_loci.iter().map(|ld| ld.canonical.clone()).collect();

    let cache_path = cache_dir.join(format!("decl_nuc_panel_v2_{}.json", safe_k));
    if let Some(cached) =
        read_nuclear_panel_cache(&cache_path, cache_dir, safe_k, &req_custom_owned)
    {
        return Ok(cached);
    }

    let mut best: HashMap<String, (bool, String, String)> = HashMap::new();
    let v1_cache_path = cache_dir.join(format!("decl_nuc_panel_v1_{}.json", safe_k));
    for seed_path in [&v1_cache_path, &cache_path] {
        for (loc_s, acc, seq) in read_existing_positive_panel_entries(seed_path) {
            if let Some(&ld) = custom_loci.iter().find(|ld| ld.canonical == loc_s) {
                if seq.len() >= ld.min_bp && seq.len() <= ld.max_bp.max(4200) {
                    let is_ref = acc.starts_with("NP_")
                        || acc.starts_with("XP_")
                        || acc.starts_with("NM_")
                        || acc.starts_with("XM_");
                    let replace = best
                        .get(&loc_s)
                        .map(|(prev_ref, _, prev_s)| {
                            if is_ref != *prev_ref {
                                is_ref
                            } else {
                                seq.len() > prev_s.len()
                            }
                        })
                        .unwrap_or(true);
                    if replace {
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
        write_nuclear_panel_cache(&cache_path, &out, &req_custom_owned, false);
        return Ok(out);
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
                if !g_up.is_empty() && !is_uninformative_loc_gene_symbol(&g_up) {
                    let q_genes = ld
                        .protein_entrez_query
                        .as_deref()
                        .map(extract_gene_terms_from_entrez_query)
                        .unwrap_or_default();
                    if g_up == sym_up
                        || aliases.iter().any(|&a| g_up == a)
                        || q_genes.iter().any(|qg| qg == &g_up)
                    {
                        return Some(ld);
                    }
                    continue;
                }
                let sym_low = ld.canonical.to_ascii_lowercase();
                let disp_low = ld.display_name.to_ascii_lowercase();
                let (inc_titles, exc_titles) = ld
                    .protein_entrez_query
                    .as_deref()
                    .map(extract_title_terms_from_entrez_query)
                    .unwrap_or_default();
                let has_exc = exc_titles.iter().any(|ex| {
                    d_low.contains(ex) || (ex == "like" && (d_low.contains("-like") || d_low.contains(" like")))
                }) || (sym_up == "ACE1"
                    && (d_low.contains("acetylcholinesterase 2")
                        || d_low.contains("acetylcholinesterase-2")));
                if has_exc || d_low.contains("-like") || d_low.contains(" like") {
                    continue;
                }
                let inc_hit = inc_titles.iter().any(|t| d_low.contains(t));
                if inc_hit
                    || d_low.contains(&format!("({})", sym_low))
                    || d_low.contains(&format!(" {} ", sym_low))
                    || d_low.contains(&format!(" {} ", disp_low))
                    || (!prot.is_empty() && prot.to_ascii_lowercase().contains(&disp_low))
                {
                    return Some(ld);
                }
            }
            None
        };

    let mut last_err: Option<String> = None;
    let run_decl_prot_batch =
        |best: &mut HashMap<String, (bool, String, String)>,
         prot_q: &str,
         rmax: usize,
         get_url: &mut FGet,
         last_err: &mut Option<String>| {
            let es_url = format!(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=protein&retmode=json&retmax={}&tool=bio-suite-supervisor&email=labs@crvscience.com&term={}",
                rmax,
                url_encode_sm(prot_q)
            );
            let Some(es_txt) = get_url(&es_url) else {
                *last_err = Some("declarative esearch HTTP/network failure".to_string());
                return;
            };
            let ids = match parse_esearch_idlist_strict(&es_txt) {
                Ok(ids) => ids,
                Err(err) => {
                    *last_err = Some(err);
                    return;
                }
            };
            if !ids.is_empty() {
                let ef_url = format!(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=protein&id={}&rettype=fasta_cds_na&retmode=text&tool=bio-suite-supervisor&email=labs@crvscience.com",
                    url_encode_sm(&ids.join(","))
                );
                let Some(fa_txt) = get_url(&ef_url) else {
                    *last_err = Some("declarative efetch HTTP/network failure".to_string());
                    return;
                };
                if is_error_fasta_payload(&fa_txt) {
                    *last_err = Some("declarative efetch error payload".to_string());
                    return;
                }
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
        };

    // 1. Batched RefSeq db=protein -> fasta_cds_na lookup for missing or short-isoform custom loci
    let build_gene_terms = |loci: &[&DeclarativeLocusDef]| -> Vec<String> {
        let mut terms = Vec::with_capacity(loci.len() * 2);
        for &ld in loci {
            if let Some(custom_q) = ld
                .protein_entrez_query
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                terms.push(format!("({})", custom_q));
                continue;
            }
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
        run_decl_prot_batch(&mut best, &q_ref, 120, get_url, &mut last_err);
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
        run_decl_prot_batch(&mut best, &q_one, 32, get_url, &mut last_err);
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
        run_decl_prot_batch(&mut best, &q_gb, 120, get_url, &mut last_err);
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
        match discover_nuc(
            &format!("decl_nuc_mrna_ref_v2_{}", safe_k),
            &q_mrna_ref,
            24,
            280,
            16500,
            cache_dir,
        ) {
            Ok(items) => {
                for (acc, title, raw_s) in items {
                    let c = clean_acgt_only(&raw_s);
                    if let Some(ld) = match_locus("", "", &title, c.len()) {
                        let is_refseq = acc.starts_with("NM_") || acc.starts_with("XM_");
                        record_hit(&mut best, ld, acc, c, is_refseq);
                    }
                }
            }
            Err(err) => {
                last_err = Some(err);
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
        match discover_nuc(
            &format!("decl_nuc_mrna_v2_{}", safe_k),
            &q_mrna,
            40,
            280,
            16500,
            cache_dir,
        ) {
            Ok(items) => {
                for (acc, title, raw_s) in items {
                    let c = clean_acgt_only(&raw_s);
                    if let Some(ld) = match_locus("", "", &title, c.len()) {
                        let is_refseq = acc.starts_with("NM_") || acc.starts_with("XM_");
                        record_hit(&mut best, ld, acc, c, is_refseq);
                    }
                }
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }

    let out: Vec<(String, String, String)> = best
        .into_iter()
        .map(|(loc, (_, acc, seq))| (loc, acc, seq))
        .collect();
    let had_transient_error = last_err.is_some();
    write_nuclear_panel_cache(&cache_path, &out, &req_custom_owned, had_transient_error);
    eprintln!(
        "  [Declarative Nuclear Panel] {} ({}) -> {}/{} custom loci",
        slot.tip_code,
        crate::privacy::abbreviate_binomial_for_cli_log(&slot.species),
        out.len(),
        custom_loci.len()
    );
    if out.is_empty() {
        if let Some(err) = last_err {
            return Err(err);
        }
    }
    Ok(out)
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
        "{} AND mitochondrion[Filter] AND refseq[Filter] AND 13000:26000[SLEN]",
        org_clause
    );
    let mut best_hit: Option<(String, String, String, String)> = None;
    for (ck, q) in [
        (format!("slot_mito_ref_{}", safe_k), q_ref),
        (
            format!("slot_mito_gb_{}", safe_k),
            format!(
                "{} AND mitochondrion[Filter] AND \"complete genome\"[Title] AND 13000:26000[SLEN]",
                org_clause
            ),
        ),
    ] {
        if let Ok(items) = discover_entrez_with_retry_shared(&ck, &q, 2, 13000, 26000, cache_dir) {
            for (sm, raw_s) in items {
                let tl = sm.title.to_ascii_lowercase();
                if tl.contains("chloroplast") || tl.contains("plastid") {
                    continue;
                }
                let c = clean_acgt_only(&raw_s);
                if c.len() >= 12_500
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "crv_nuc_panel_test_{}_{}_{}",
            std::process::id(),
            label,
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn sample_slot() -> StudySlotSpec {
        StudySlotSpec {
            tip_code: "T01".to_string(),
            sector_code: "S1".to_string(),
            family: "Colubridae".to_string(),
            species: "Example species".to_string(),
            synonyms: Vec::new(),
            genome_accession: None,
        }
    }

    fn sample_custom_locus(canonical: &str) -> DeclarativeLocusDef {
        DeclarativeLocusDef {
            canonical: canonical.to_string(),
            display_name: canonical.to_string(),
            is_protein_coding: true,
            is_nuclear: true,
            min_bp: 240,
            max_bp: 2400,
            min_taxa: 4,
            min_aa: 80,
            min_aa_identity: None,
            min_dayhoff6_sim: None,
            protein_entrez_query: None,
            functional_class: None,
            skip_genome_cds: false,
            strict_max_bp: false,
        }
    }

    const EMPTY_ESEARCH_JSON: &str =
        r#"{"header":{"type":"esearch","version":"0.3"},"esearchresult":{"count":"0","idlist":[]}}"#;

    #[test]
    fn vertebrate_negative_cache_persists_sentinel_and_skips_entrez_on_warm_run() {
        let dir = make_temp_dir("vert_neg");
        let slot = sample_slot();
        let req = ["RAG1", "CMOS"];

        let mut get_calls = 0usize;
        let mut nuc_calls = 0usize;
        let mut get_url = |_u: &str| {
            get_calls += 1;
            Some(EMPTY_ESEARCH_JSON.to_string())
        };
        let mut discover_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            nuc_calls += 1;
            Ok(Vec::new())
        };
        let first = fetch_vertebrate_squamate_nuclear_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &req,
            &dir,
            &mut get_url,
            &mut discover_nuc,
        )
        .expect("clean zero-hit run should return Ok");
        assert!(first.is_empty());
        assert!(get_calls > 0);
        assert_eq!(nuc_calls, 1);

        let cache_path = dir.join("vert_nuc_panel_v5_t01.json");
        let raw = fs::read_to_string(&cache_path).expect("sentinel cache should be written");
        let sentinel: NegativePanelCacheSentinel =
            serde_json::from_str(&raw).expect("sentinel JSON must deserialize cleanly");
        assert!(sentinel.negative_cache);
        assert!(sentinel.entries.is_empty());
        assert_eq!(sentinel.requested_loci, vec!["CMOS", "RAG1"]);
        // Positive Vec decoder must not mistake sentinel for a positive array
        assert!(serde_json::from_str::<Vec<(String, String, String)>>(&raw).is_err());

        // Warm-cache run must return Ok(Vec::new()) with zero Entrez calls.
        let mut warm_get_calls = 0usize;
        let mut warm_nuc_calls = 0usize;
        let mut warm_get = |_u: &str| {
            warm_get_calls += 1;
            panic!("warm negative cache must not call get_url");
        };
        let mut warm_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            warm_nuc_calls += 1;
            panic!("warm negative cache must not call discover_nuc");
        };
        let second = fetch_vertebrate_squamate_nuclear_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &req,
            &dir,
            &mut warm_get,
            &mut warm_nuc,
        )
        .expect("warm negative cache hit should return Ok");
        assert!(second.is_empty());
        assert_eq!(warm_get_calls, 0);
        assert_eq!(warm_nuc_calls, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn declarative_negative_cache_persists_sentinel_and_skips_entrez_on_warm_run() {
        let dir = make_temp_dir("decl_neg");
        let slot = sample_slot();
        let loci = vec![sample_custom_locus("TP53"), sample_custom_locus("GHR")];

        let mut get_calls = 0usize;
        let mut nuc_calls = 0usize;
        let mut get_url = |_u: &str| {
            get_calls += 1;
            Some(EMPTY_ESEARCH_JSON.to_string())
        };
        let mut discover_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            nuc_calls += 1;
            Ok(Vec::new())
        };
        let first = fetch_declarative_nuclear_gene_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &loci,
            &dir,
            &mut get_url,
            &mut discover_nuc,
        )
        .expect("clean zero-hit declarative run should return Ok");
        assert!(first.is_empty());
        assert!(get_calls > 0);
        assert_eq!(nuc_calls, 2);

        let cache_path = dir.join("decl_nuc_panel_v2_t01.json");
        let raw = fs::read_to_string(&cache_path).expect("sentinel cache should be written");
        let sentinel: NegativePanelCacheSentinel =
            serde_json::from_str(&raw).expect("sentinel JSON must deserialize cleanly");
        assert!(sentinel.negative_cache);
        assert!(sentinel.entries.is_empty());
        assert_eq!(sentinel.requested_loci, vec!["GHR", "TP53"]);

        // Warm-cache run must skip Entrez completely.
        let mut warm_get = |_u: &str| -> Option<String> {
            panic!("warm negative cache must not call get_url");
        };
        let mut warm_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            panic!("warm negative cache must not call discover_nuc");
        };
        let second = fetch_declarative_nuclear_gene_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &loci,
            &dir,
            &mut warm_get,
            &mut warm_nuc,
        )
        .expect("warm negative cache hit should return Ok");
        assert!(second.is_empty());

        // Requesting an uncovered locus must NOT be suppressed by the earlier sentinel.
        let expanded_loci = vec![sample_custom_locus("TP53"), sample_custom_locus("FOXP2")];
        let mut expanded_get_calls = 0usize;
        let mut exp_get = |_u: &str| {
            expanded_get_calls += 1;
            Some(EMPTY_ESEARCH_JSON.to_string())
        };
        let mut exp_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            Ok(Vec::new())
        };
        let third = fetch_declarative_nuclear_gene_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &expanded_loci,
            &dir,
            &mut exp_get,
            &mut exp_nuc,
        )
        .expect("expanded locus query should succeed cleanly");
        assert!(third.is_empty());
        assert!(expanded_get_calls > 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn positive_legacy_vec_cache_files_load_normally_without_entrez() {
        let dir = make_temp_dir("positive_compat");
        let slot = sample_slot();
        let expected_vert = vec![(
            "CMOS".to_string(),
            "XM_0001".to_string(),
            "ATG".repeat(120),
        )];
        let expected_decl = vec![(
            "TP53".to_string(),
            "XM_0002".to_string(),
            "ATG".repeat(150),
        )];
        fs::write(
            dir.join("vert_nuc_panel_v5_t01.json"),
            serde_json::to_string(&expected_vert).expect("serialize vert"),
        )
        .expect("write vert cache");
        fs::write(
            dir.join("decl_nuc_panel_v2_t01.json"),
            serde_json::to_string(&expected_decl).expect("serialize decl"),
        )
        .expect("write decl cache");

        let mut never_get = |_u: &str| -> Option<String> {
            panic!("positive cache hit must not call get_url");
        };
        let mut never_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            panic!("positive cache hit must not call discover_nuc");
        };

        let got_vert = fetch_vertebrate_squamate_nuclear_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &["CMOS"],
            &dir,
            &mut never_get,
            &mut never_nuc,
        )
        .expect("load vert positive cache");
        assert_eq!(got_vert, expected_vert);

        let loci = vec![sample_custom_locus("TP53")];
        let got_decl = fetch_declarative_nuclear_gene_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &loci,
            &dir,
            &mut never_get,
            &mut never_nuc,
        )
        .expect("load decl positive cache");
        assert_eq!(got_decl, expected_decl);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn transient_http_and_api_errors_are_not_cached_as_negative_sentinels() {
        let dir = make_temp_dir("transient_err");
        let slot = sample_slot();
        let req = ["RAG1"];
        let loci = vec![sample_custom_locus("TP53")];

        // 1. Transport failure (None / Err)
        let mut fail_get = |_u: &str| -> Option<String> { None };
        let mut fail_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            Err("HTTP 503 Service Unavailable".to_string())
        };
        assert!(fetch_vertebrate_squamate_nuclear_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &req,
            &dir,
            &mut fail_get,
            &mut fail_nuc,
        )
        .is_err());
        assert!(!dir.join("vert_nuc_panel_v5_t01.json").exists());

        assert!(fetch_declarative_nuclear_gene_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &loci,
            &dir,
            &mut fail_get,
            &mut fail_nuc,
        )
        .is_err());
        assert!(!dir.join("decl_nuc_panel_v2_t01.json").exists());

        // 2. Partial transient error (esearch succeeds cleanly with 0 hits on one step,
        //    but HTTP/rate-limit JSON error occurs on nuccore discovery)
        let mut ok_empty_get = |_u: &str| Some(EMPTY_ESEARCH_JSON.to_string());
        assert!(fetch_vertebrate_squamate_nuclear_panel_with(
            "t02",
            &slot,
            "Example species[Organism]",
            &req,
            &dir,
            &mut ok_empty_get,
            &mut fail_nuc,
        )
        .is_err());
        assert!(!dir.join("vert_nuc_panel_v5_t02.json").exists());

        // 3. Rate-limit JSON error payload returned with HTTP 200
        let mut rate_limit_get =
            |_u: &str| Some(r#"{"error":"API rate limit exceeded","count":"11"}"#.to_string());
        let mut ok_empty_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            Ok(Vec::new())
        };
        assert!(fetch_declarative_nuclear_gene_panel_with(
            "t03",
            &slot,
            "Example species[Organism]",
            &loci,
            &dir,
            &mut rate_limit_get,
            &mut ok_empty_nuc,
        )
        .is_err());
        assert!(!dir.join("decl_nuc_panel_v2_t03.json").exists());

        // 4. HTML error payload returned by efetch
        let mut html_efetch_get = |u: &str| {
            if u.contains("esearch.fcgi") {
                Some(r#"{"esearchresult":{"count":"1","idlist":["12345"]}}"#.to_string())
            } else {
                Some("<html><body>502 Bad Gateway</body></html>".to_string())
            }
        };
        assert!(fetch_vertebrate_squamate_nuclear_panel_with(
            "t04",
            &slot,
            "Example species[Organism]",
            &req,
            &dir,
            &mut html_efetch_get,
            &mut ok_empty_nuc,
        )
        .is_err());
        assert!(!dir.join("vert_nuc_panel_v5_t04.json").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_bare_empty_array_without_attempted_marker_requeries_and_upgrades() {
        let dir = make_temp_dir("legacy_empty");
        let slot = sample_slot();
        let cache_path = dir.join("vert_nuc_panel_v5_t01.json");
        fs::write(&cache_path, "[]").expect("write legacy empty array");

        let mut get_calls = 0usize;
        let mut get_url = |_u: &str| {
            get_calls += 1;
            Some(EMPTY_ESEARCH_JSON.to_string())
        };
        let mut ok_empty_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            Ok(Vec::new())
        };
        let res = fetch_vertebrate_squamate_nuclear_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &["CMOS"],
            &dir,
            &mut get_url,
            &mut ok_empty_nuc,
        )
        .expect("should succeed cleanly");
        assert!(res.is_empty());
        assert!(get_calls > 0);
        let upgraded: NegativePanelCacheSentinel = serde_json::from_str(
            &fs::read_to_string(&cache_path).expect("read upgraded cache"),
        )
        .expect("legacy bare [] must upgrade to sentinel");
        assert!(upgraded.negative_cache);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_bare_empty_array_with_attempted_marker_is_respected() {
        let dir = make_temp_dir("legacy_attempted");
        let slot = sample_slot();
        fs::write(dir.join("decl_nuc_panel_v2_t01.json"), "[]").expect("write bare empty");
        let gcds_dir = dir.join("genome_cds");
        fs::create_dir_all(&gcds_dir).expect("create genome_cds dir");
        fs::write(gcds_dir.join("t01_attempted_v1.json"), "{}").expect("write attempted marker");

        let mut never_get = |_u: &str| -> Option<String> {
            panic!("attempted_v1 marker + bare [] should return cached empty without Entrez");
        };
        let mut never_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            panic!("attempted_v1 marker + bare [] should return cached empty without Entrez");
        };
        let res = fetch_declarative_nuclear_gene_panel_with(
            "t01",
            &slot,
            "Example species[Organism]",
            &[sample_custom_locus("TP53")],
            &dir,
            &mut never_get,
            &mut never_nuc,
        )
        .expect("should honor attempted_v1");
        assert!(res.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn declarative_panel_honors_protein_entrez_query_and_loc_locus_tags() {
        let dir = make_temp_dir("loc_tags_query");
        let slot = sample_slot();
        let mut calr = sample_custom_locus("CALR");
        calr.display_name = "Calreticulin".to_string();
        calr.protein_entrez_query =
            Some("(calreticulin[Title] OR CALR[Gene]) AND 320:520[SLEN] NOT like[Title]".to_string());
        let mut ace1 = sample_custom_locus("ACE1");
        ace1.display_name = "AChE1".to_string();
        ace1.protein_entrez_query = Some(
            "(acetylcholinesterase[Title] OR ace1[Gene]) AND 500:780[SLEN] NOT \"acetylcholinesterase 2\"[Title]"
                .to_string(),
        );
        let loci = vec![calr, ace1];

        let mut seen_queries = Vec::new();
        let calr_seq = "ATG".repeat(140);
        let ace_seq = "GCT".repeat(200);
        let fake_fa = format!(
            ">lcl|XM_01 [gene=LOC120846343] [protein=calreticulin] [protein_id=XP_01]\n{}\n\
             >lcl|XM_02 [gene=LOC999] [protein=calreticulin-like] [protein_id=XP_02]\n{}\n\
             >lcl|XM_03 [gene=LOC8039141] [protein=acetylcholinesterase] [protein_id=XP_03]\n{}\n\
             >lcl|XM_04 [gene=LOC8039142] [protein=acetylcholinesterase 2] [protein_id=XP_04]\n{}\n",
            calr_seq, calr_seq, ace_seq, ace_seq
        );
        let mut get_url = |u: &str| {
            if u.contains("esearch.fcgi") {
                seen_queries.push(u.to_string());
                Some(r#"{"esearchresult":{"count":"4","idlist":["1","2","3","4"]}}"#.to_string())
            } else {
                Some(fake_fa.clone())
            }
        };
        let mut no_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            Ok(Vec::new())
        };
        let got = fetch_declarative_nuclear_gene_panel_with(
            "t01",
            &slot,
            "\"Ixodes scapularis\"[Organism]",
            &loci,
            &dir,
            &mut get_url,
            &mut no_nuc,
        )
        .expect("should match LOC* RefSeq records via protein_entrez_query");
        assert!(
            seen_queries.iter().any(|q| q.contains("calreticulin") && q.contains("acetylcholinesterase")),
            "expected protein_entrez_query terms in esearch URLs: {:?}",
            seen_queries
        );
        assert_eq!(got.len(), 2, "got: {:?}", got);
        let accs: HashMap<String, String> = got.into_iter().map(|(l, a, _)| (l, a)).collect();
        assert_eq!(accs.get("CALR").map(String::as_str), Some("XP_01"));
        assert_eq!(accs.get("ACE1").map(String::as_str), Some("XP_03"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_positive_panel_cache_incremental_locus_addition() {
        let dir = make_temp_dir("inc_pos_cache");
        let slot = sample_slot();
        let mut calr = sample_custom_locus("CALR");
        calr.min_bp = 300;
        calr.max_bp = 600;
        let mut sub = sample_custom_locus("SUB");
        sub.min_bp = 300;
        sub.max_bp = 600;
        sub.protein_entrez_query = Some("(subolesin[Title] OR akirin[Title]) AND 100:250[SLEN]".to_string());

        let calr_seq = "ATG".repeat(150);
        let sub_seq = "GCA".repeat(150);
        // Seed legacy bare Vec containing only CALR (well-covered RefSeq XP_).
        let legacy = vec![("CALR".to_string(), "XP_CALR".to_string(), calr_seq.clone())];
        let cache_path = dir.join("decl_nuc_panel_v2_t01.json");
        fs::write(&cache_path, serde_json::to_string(&legacy).unwrap()).unwrap();

        let mut seen_urls = Vec::new();
        let sub_fa = format!(
            ">lcl|XM_SUB [gene=LOC55] [protein=subolesin] [protein_id=XP_SUB]\n{}\n",
            sub_seq
        );
        let mut get_url = |u: &str| {
            if u.contains("esearch.fcgi") {
                seen_urls.push(u.to_string());
                Some(r#"{"esearchresult":{"count":"1","idlist":["99"]}}"#.to_string())
            } else {
                Some(sub_fa.clone())
            }
        };
        let mut no_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            Ok(Vec::new())
        };
        let got = fetch_declarative_nuclear_gene_panel_with(
            "t01",
            &slot,
            "\"Ixodes scapularis\"[Organism]",
            &[calr.clone(), sub.clone()],
            &dir,
            &mut get_url,
            &mut no_nuc,
        )
        .expect("incremental locus addition should succeed");
        assert!(
            !seen_urls.is_empty() && seen_urls.iter().all(|u| !u.contains("CALR")),
            "must only query newly missing SUB, not cached CALR: {:?}",
            seen_urls
        );
        let map: HashMap<String, String> = got.into_iter().map(|(l, a, _)| (l, a)).collect();
        assert_eq!(map.get("CALR").map(String::as_str), Some("XP_CALR"));
        assert_eq!(map.get("SUB").map(String::as_str), Some("XP_SUB"));

        // Second run must hit upgraded PositivePanelCacheEnvelope with zero Entrez calls.
        let mut never_get = |_u: &str| -> Option<String> {
            panic!("warm upgraded envelope must not hit Entrez");
        };
        let warm = fetch_declarative_nuclear_gene_panel_with(
            "t01",
            &slot,
            "\"Ixodes scapularis\"[Organism]",
            &[calr, sub],
            &dir,
            &mut never_get,
            &mut no_nuc,
        )
        .expect("warm upgraded cache hit should succeed");
        assert_eq!(warm.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_declarative_panel_matches_gene_aliases_from_protein_query() {
        let extracted = extract_gene_terms_from_entrez_query(
            "(SLC8A1[Gene] OR NCX1[Gene] OR \"sodium/calcium exchanger 1\"[Title]) NOT RAG2[Gene]",
        );
        assert_eq!(extracted, vec!["SLC8A1".to_string(), "NCX1".to_string()]);

        let dir = make_temp_dir("gene_alias_q");
        let slot = sample_slot();
        let mut slc = sample_custom_locus("SLC8A1");
        slc.protein_entrez_query = Some(
            "(SLC8A1[Gene] OR NCX1[Gene] OR \"sodium/calcium exchanger 1\"[Title]) NOT like[Title]"
                .to_string(),
        );
        let fake_cds = "ATG".to_string() + &"GCT".repeat(120) + "TAA";
        let fa = format!(
            ">lcl|NCX1_CDS [gene=NCX1] [protein=sodium/calcium exchanger 1] [protein_id=XP_999001.1]\n{}\n",
            fake_cds
        );
        let mut get_url = |u: &str| {
            if u.contains("esearch.fcgi") {
                Some(r#"{"header":{"type":"esearch","version":"0.3"},"esearchresult":{"count":"1","idlist":["101"]}}"#.to_string())
            } else {
                Some(fa.clone())
            }
        };
        let mut no_nuc = |_k: &str, _q: &str, _t: usize, _mn: usize, _mx: usize, _d: &Path| {
            Ok(Vec::new())
        };
        let got = fetch_declarative_nuclear_gene_panel_with(
            "t_alias",
            &slot,
            "\"Example species\"[Organism]",
            &[slc],
            &dir,
            &mut get_url,
            &mut no_nuc,
        )
        .expect("NCX1 gene alias from protein_entrez_query should match SLC8A1");
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, "SLC8A1");
        assert_eq!(got[0].1, "XP_999001.1");
        let _ = fs::remove_dir_all(&dir);
    }
}