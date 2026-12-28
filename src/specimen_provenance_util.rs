//! Grad-Student Onboarding (`init` / Zero-Arg Quickstart), Friendly JSON Diagnostics,
//! and Supermatrix Multi-Specimen Provenance Engine (`op: "specimen_provenance"`).
//!
//! Designed so a single frozen `bio-suite-supervisor` binary can guide first-time users,
//! catch common JSON/locus/Newick typos before compute, and automatically audit where
//! concatenated supermatrix OTUs combine genes from multiple individual specimens or assemblies
//! (and explain why that matters scientifically).

use crate::partitioned_modeltest::PerLocusModelTestSummary;
use crate::supermatrix_audit_util::DeclarativeStudyConfig;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// Prints a concise one-screen onboarding banner when `bio-suite-supervisor` is invoked with no args.
pub fn print_quickstart_banner() {
    println!(
        "\
========================================================================
  CRV Science Labs — bio-suite-supervisor v{}
  Single all-in-one binary for reproducible comparative genomics
========================================================================

Start here (no Rust or compilation required):

  1. Create a starter study folder:
       bio-suite-supervisor init my-study

  2. Check your JSON config and recipes offline (zero network):
       bio-suite-supervisor run-script my-study/run_script.json

  3. View full CLI reference:
       bio-suite-supervisor --help

Which binary should I use?
  * bio-suite-supervisor.exe  -> USE THIS for full studies, run-scripts,
                                 audits, specimen provenance, figures, & GUI.
  * bio-suite.exe             -> Low-level single-tool CLI utilities.
  * runie-align-view.exe      -> Standalone interactive MSA alignment viewer.

Dry-lab notice: Uses public NCBI/PDB records and local FASTA files only.
",
        env!("CARGO_PKG_VERSION")
    );
}

/// Returns the plain-English grad-student onboarding guide (`QUICKSTART.md`).
pub fn quickstart_markdown() -> String {
    format!(
        r#"# CRV Science Labs — `bio-suite-supervisor` v{} Quickstart

## 1. Which Binary Do I Start With?

Always start with **`bio-suite-supervisor.exe`** — it is the single all-in-one engine that runs pre-flight audits, data QC, specimen provenance tracking, per-gene relaxed clocks, figure generation, and manuscript export.

- **`bio-suite-supervisor.exe`**: Use this for all studies (`init`, `audit`, `run-script`, `run`, `figures`, `gui`).
- **`bio-suite.exe`**: Low-level standalone bioinformatics tools (only needed for one-off commands).
- **`runie-align-view.exe`**: Standalone alignment viewer (optional).

> **No recompilation needed.** Treat the locked `bio-suite-supervisor.exe` as fixed scientific software (like IQ-TREE 2 or BEAST 2) and configure every study purely through JSON.

---

## 2. Three-Step Starter Workflow

```powershell
# 1. Scaffold a valid starter study folder (creates study.json, run_script.json, benchmarks/)
.\bio-suite-supervisor.exe init my-study

# 2. Validate your config and run the JSON recipe
.\bio-suite-supervisor.exe run-script my-study\run_script.json

# 3. Inspect full options at any time
.\bio-suite-supervisor.exe --help
```

*(If running inside the CRV Science repository wrapper, prefer `node build-tools/run-study.js <recipe.json>` to automatically verify the binary SHA-256 lock and clean Rust source tree.)*

---

## 3. Input Formatting Rules (Avoid 90% of User Errors)

### A. Supermatrix FASTA Headers & Newick Tip Labels
The **prefix before the first `|`** in every FASTA header must match the **exact leaf label** in your Newick tree:

```text
>G_T047|Tursiops truncatus|Delphinidae|SLC26A5=XM_033850121.1;COX1=NC_012059.1
```

Matching Newick tree leaf label:
```text
G_T047
```

*(Do not put full species names like `Tursiops_truncatus` in the Newick tree if your FASTA uses `G_T047|...` — use the same ID on both sides.)*

### B. Optional Inline Specimen/Accession Provenance Tags
To track exactly which individual specimen, voucher, BioSample, or genome assembly donated each locus in a concatenated supermatrix, append `key=value` tags separated by `;` in the 4th `|`-delimited FASTA header field:

```text
>G_T047|Tursiops truncatus|Delphinidae|SLC26A5=XM_033850121.1;FOXP2=AY228134.1;COX1=NC_012059.1
>B_T012|Eubalaena glacialis|Balaenidae|assembly=GCA_028564815.1
>A_T001|Hippopotamus amphibius|Hippopotamidae|voucher=USNM-12345
```

Then run `"op": "specimen_provenance"` in `run_script.json` to emit:
- `trees/supermatrix_specimen_provenance.json`
- `trees/supermatrix_specimen_provenance.md`
- **Supplemental Table S1B** inside `manuscript/single-column-manuscript.html`

### C. Why Multi-Specimen Composite OTUs Matter
- **Deep interspecies studies (divergences >= 2 Ma):** Combining a mitochondrial genome from Individual A with nuclear exons from Individual B or a genome assembly of the same species is standard practice because coalescent variance within a species is much smaller than the deep interspecies divergence times.
- **Shallow divergences (< 2 Ma), hybrid zones, or intraspecific datasets:** Concatenating unlinked loci from different individuals creates artificial *chimeric* genotypes that do not exist in nature, which can distort branch lengths, inflate apparent heterozygosity/incongruence, and bias `ABBA-BABA` (*D*-statistic) introgression tests. Always disclose composite OTUs in your Methods and cross-check concatenated trees against the **Quartet MSC tree (`Figure 3`)** and **per-gene relaxed-clock trees (`Figure 8`)**.

---

## 4. Common Errors & Quick Fixes

| Error | Likely Cause | Fix |
| :--- | :--- | :--- |
| `trailing comma` | Extra `,` before `}}` or `]` in JSON | Delete the comma on the reported line. |
| `did you mean 'study_slug'` | camelCase typo in `study.json` or `run_script.json` | Use `snake_case` keys shown in the hint. |
| `Requested locus 'CO1' did not match` | Typo in `loci[]` | Check the `Available loci: [...]` list printed in the error (e.g., `COX1`). |
| `only 0 usable gated taxa (< 8)` | Newick tips ≠ FASTA header prefixes | Match `Sample Newick tips` and `sample FASTA IDs` printed in the error. |
| `CFG_GENOME_CDS_CONFIG_INCOMPLETE` | `enable_genome_cds_extraction: true` without reference species | Set `"reference_protein_species": "Genus species"` or set extraction to `false`. |
"#,
        env!("CARGO_PKG_VERSION")
    )
}

/// Scaffolds a minimal, schema-valid starter study directory (`study.json`, `run_script.json`,
/// `benchmarks/starter_design.json`, `alignments/`, and `QUICKSTART.md`) that passes
/// `audit_config` with `strict_audit: true` out of the box.
pub fn scaffold_starter_project(target_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let bench_dir = target_dir.join("benchmarks");
    let align_dir = target_dir.join("alignments");
    fs::create_dir_all(&bench_dir)
        .map_err(|e| format!("Failed creating {}: {}", bench_dir.display(), e))?;
    fs::create_dir_all(&align_dir)
        .map_err(|e| format!("Failed creating {}: {}", align_dir.display(), e))?;

    let design_path = bench_dir.join("starter_design.json");
    let study_path = target_dir.join("study.json");
    let recipe_path = target_dir.join("run_script.json");
    let guide_path = target_dir.join("QUICKSTART.md");

    let starter_design = serde_json::json!({
        "benchmark_id": "starter-mammalia-mini-v1",
        "title": "Starter 8-Taxon x 2-Locus Vertebrate Comparative Study",
        "fixed_before_first_run": "2026-12-25",
        "purpose": "Minimal schema-valid starter design generated by `bio-suite-supervisor init`.",
        "design_reference": { "preprint_id": "STARTER-01", "species": 8, "loci": 2 },
        "sources": [
            {
                "key": "White2026",
                "citation": "White, B. P. (2026). RuNIE: Rust Native Inference Engine.",
                "doi": "10.5281/zenodo.23969275"
            }
        ],
        "taxon_group": "Mammalia",
        "mitogenome_loci": true,
        "mitogenome_retmax_per_family": 8,
        "loci": ["COI", "RAG1"],
        "sampling_families": {
            "Sector_A": ["Hippopotamidae", "Bovidae"],
            "Sector_B": ["Balaenidae"],
            "Sector_C": ["Balaenopteridae"],
            "Sector_D": ["Physeteridae"],
            "Sector_E": ["Ziphiidae"],
            "Sector_F": ["Monodontidae"],
            "Sector_G": ["Delphinidae"]
        },
        "scored_clades": [
            {
                "id": "outgroups",
                "name": "Artiodactyla Outgroups ([A])",
                "families": ["Bovidae", "Hippopotamidae"]
            },
            {
                "id": "cetacea",
                "name": "Cetacea Ingroup ([B]-[G])",
                "families": ["Balaenidae", "Balaenopteridae", "Physeteridae", "Ziphiidae", "Monodontidae", "Delphinidae"]
            }
        ]
    });

    let sec_ranges: Vec<serde_json::Value> = vec![
        serde_json::json!(["[A]", 0, 1, "Artiodactyla Outgroups (n=2)", ""]),
        serde_json::json!(["[B]", 2, 2, "Balaenidae (n=1)", ""]),
        serde_json::json!(["[C]", 3, 3, "Balaenopteridae (n=1)", ""]),
        serde_json::json!(["[D]", 4, 4, "Physeteridae (n=1)", ""]),
        serde_json::json!(["[E]", 5, 5, "Ziphiidae (n=1)", ""]),
        serde_json::json!(["[F]", 6, 6, "Monodontidae (n=1)", ""]),
        serde_json::json!(["[G]", 7, 7, "Delphinidae (n=1)", ""]),
    ];

    let locus_defs = serde_json::json!([
        {
            "canonical": "COI",
            "display_name": "COX1",
            "is_protein_coding": true,
            "is_nuclear": false,
            "min_bp": 600,
            "max_bp": 2000,
            "min_taxa": 4,
            "min_aa": 180,
            "min_aa_identity": 0.3,
            "min_dayhoff6_sim": 0.48,
            "functional_class": "Mitochondrial OXPHOS"
        },
        {
            "canonical": "RAG1",
            "display_name": "RAG1",
            "is_protein_coding": true,
            "is_nuclear": true,
            "min_bp": 700,
            "max_bp": 3500,
            "min_taxa": 4,
            "min_aa": 200,
            "min_aa_identity": 0.3,
            "min_dayhoff6_sim": 0.48,
            "functional_class": "Nuclear Exon"
        }
    ]);
    let species_slots = serde_json::json!([
        { "tip_code": "A:T001", "sector_code": "[A] Outgroups", "family": "Hippopotamidae", "species": "Hippopotamus amphibius", "synonyms": [] },
        { "tip_code": "A:T002", "sector_code": "[A] Outgroups", "family": "Bovidae", "species": "Bos taurus", "synonyms": [] },
        { "tip_code": "B:T003", "sector_code": "[B] Balaenidae", "family": "Balaenidae", "species": "Eubalaena glacialis", "synonyms": [] },
        { "tip_code": "C:T004", "sector_code": "[C] Balaenopteridae", "family": "Balaenopteridae", "species": "Balaenoptera musculus", "synonyms": [] },
        { "tip_code": "D:T005", "sector_code": "[D] Physeteridae", "family": "Physeteridae", "species": "Physeter macrocephalus", "synonyms": [] },
        { "tip_code": "E:T006", "sector_code": "[E] Ziphiidae", "family": "Ziphiidae", "species": "Ziphius cavirostris", "synonyms": [] },
        { "tip_code": "F:T007", "sector_code": "[F] Monodontidae", "family": "Monodontidae", "species": "Delphinapterus leucas", "synonyms": [] },
        { "tip_code": "G:T008", "sector_code": "[G] Delphinidae", "family": "Delphinidae", "species": "Tursiops truncatus", "synonyms": [] }
    ]);
    let pdb_template = serde_json::json!({
        "pdb_id": "7S9A",
        "chain_id": "A",
        "het_resname": "SAL",
        "het_resseq": 801,
        "metal_resname": null,
        "anchor_resname": "SER",
        "anchor_atom_name": "OG",
        "cys_site": 398,
        "pdb_filename": "starter_7s9a.pdb",
        "gene_symbol": "SLC26A5",
        "template_label": "Placeholder PDB template (edit for your focal protein)",
        "genetic_code_table": 1,
        "catalytic_residues": [],
        "srs1_range": [1, 50],
        "fg_lid_range": [51, 100],
        "i_helix_range": [101, 150],
        "cys_loop_range": [151, 200],
        "l_helix_range": [201, 250]
    });
    let figure_theme = serde_json::json!({
        "sec_crown_ages": [55.0, 20.0, 15.0, 22.0, 15.0, 12.0, 8.0],
        "backbone_node_ages": [78.0, 38.0, 24.0, 33.0, 25.0, 18.0],
        "fig1_max_ma": 90.0,
        "fig1_eras": [
            ["Cretaceous", 90.0, 66.0, "#eff6ff"],
            ["Paleogene", 66.0, 23.0, "#f8fafc"],
            ["Neogene", 23.0, 2.6, "#f0fdf4"],
            ["Quat.", 2.6, 0.0, "#fefce8"]
        ],
        "fig1_ticks": [90, 66, 48, 36, 23, 15, 8, 0],
        "fig1_node_y_slots": [1.5, 3.0, 2.5, 3.5, 4.5, 5.0, 6.0, 6.5],
        "fig1_clade_cards": [
            ["[A]", 0, 1, "Artiodactyla Outgroups (n=2)", "Hippopotamus amphibius, Bos taurus", "Outgroup reference"],
            ["[B]", 2, 2, "Balaenidae (n=1)", "Eubalaena glacialis", "Mysticeti"],
            ["[C]", 3, 3, "Balaenopteridae (n=1)", "Balaenoptera musculus", "Mysticeti"],
            ["[D]", 4, 4, "Physeteridae (n=1)", "Physeter macrocephalus", "Odontoceti"],
            ["[E]", 5, 5, "Ziphiidae (n=1)", "Ziphius cavirostris", "Odontoceti"],
            ["[F]", 6, 6, "Monodontidae (n=1)", "Delphinapterus leucas", "Odontoceti"],
            ["[G]", 7, 7, "Delphinidae (n=1)", "Tursiops truncatus", "Odontoceti"]
        ],
        "fig1_web_svg": "starter-fig1-chronogram.svg",
        "fig1_title": "Starter Calibrated Chronogram",
        "fig1_caption": "Calibrated starter chronogram.",
        "fig2_sec_ranges": sec_ranges,
        "fig2_web_svg": "starter-fig2-circular.svg",
        "fig2_title": "Starter Circular Phylogram",
        "fig2_caption": "Circular starter phylogram.",
        "fig3_sec_tip_anchors": [
            ["Node I", "A:T001", 0],
            ["Node II", "B:T003", 1],
            ["Node III", "B:T003", 1],
            ["Node IV", "C:T004", 2],
            ["Node V", "D:T005", 3],
            ["Node VI", "E:T006", 4],
            ["Node VII", "F:T007", 5],
            ["Node VIII", "G:T008", 6]
        ],
        "fig3_abba_arc_tips": ["G_T008", "F_T007"],
        "fig3_web_svg": "starter-fig3-msc.svg",
        "fig3_title": "Starter Quartet MSC Species Tree",
        "fig3_caption": "Quartet MSC starter cladogram.",
        "fig4a_web_svg": "starter-fig4a.svg",
        "fig4a_title": "Starter Skyline Matrix A",
        "fig4a_caption": "Regional skylines.",
        "fig4b_web_svg": "starter-fig4b.svg",
        "fig4b_title": "Starter Skyline Matrix B",
        "fig4b_caption": "Multi-locus skylines.",
        "fig5_short_fam_titles": ["FAM-01", "FAM-02", "FAM-03", "FAM-04"],
        "fig5_panel_b_fam_names": ["FAM-01", "FAM-02", "FAM-03", "FAM-04"],
        "fig5_panel_d_header": "Panel D | Placeholder Structure",
        "fig5_panel_d_upper_subtitle": "Edit pdb_template in study.json",
        "fig5_web_svg": "starter-fig5.svg",
        "fig5_title": "Starter Selection & Structure",
        "fig5_caption": "Selection sweep and PDB placeholder.",
        "fig6_web_svg": "starter-fig6.svg",
        "fig6_title": "Starter Pipeline Architecture",
        "fig6_caption": "Pipeline architecture.",
        "fig6_clade_label": "Starter Clade",
        "fig6_p450_label": "Focal Gene",
        "fig6_its_label": "rDNA/Marker",
        "supp_s1_fasta_name": "supp_s1.fasta",
        "supp_s1_title": "Starter Focal Gene",
        "supp_s1_source": "Starter Alignment",
        "supp_s1_stem": "starter-supp-s1",
        "supp_s2_title": "Starter rDNA Alignment",
        "supp_s2_source": "Starter rDNA",
        "supp_s2_stem": "starter-supp-s2",
        "supp_s3_title": "Starter COX1 Alignment",
        "supp_s3_source": "Starter COX1",
        "supp_s3_stem": "starter-supp-s3"
    });
    let manuscript_prose = serde_json::json!({
        "section1_title": "Introduction",
        "section1_paragraphs": ["Replace with your study background and evolutionary question."],
        "section2_title": "Phylogenomics & Relaxed Clock",
        "section2_paragraphs": ["Replace with model-selection and divergence-time findings."],
        "section1_p1": "",
        "section1_p2": "",
        "section3_title": "Quartet Coalescent Concordance",
        "section3_paragraphs": ["Replace with quartet MSC and introgression findings."],
        "section4_title": "Codon Selection & Structure",
        "section4_body": "",
        "section4_paragraphs": ["Replace with selection analysis findings."],
        "section5_title": "Population Skylines & Haplotypes",
        "section5_paragraphs": ["Replace with population-level findings."],
        "section6_intro": "Quantitative tables and reproducible blocks.",
        "discussion_title": "Discussion & Evolutionary Synthesis",
        "discussion_paragraphs": ["Replace with thematic synthesis and Study Limitations."],
        "conclusions_title": "Conclusions",
        "conclusions_paragraph": "Replace with a one-paragraph plain-English takeaway.",
        "abstract_context": "Starter comparative genomics template.",
        "executive_summary_lead": "Starter template generated by bio-suite-supervisor init.",
        "latex_intro": "Starter comparative genomics template.",
        "seed_base": 42
    });
    let study_json = serde_json::json!({
        "study_slug": "starter-mammalia-study",
        "fig_prefix": "starter",
        "run_id": "runie-starter-01",
        "preprint_slug": "starter-mammalia-preprint",
        "discovery_slug": "starter-mammalia-study",
        "validation_set_id": "VAL-STARTER-001",
        "preprint_label": "STARTER-01",
        "preprint_version": "1.0.0",
        "title": "Starter Multi-Locus Phylogenomic Study (Replace With Your Title)",
        "subtitle_prefix": "2-Locus Starter Configuration (COX1 + RAG1)",
        "category": "Comparative Genomics",
        "taxonomic_scope": "Artiodactyla Outgroups [A] + Cetacea [B]-[G]",
        "genetic_code_table": 2,
        "is_prokaryote": false,
        "universal_archaea_eukarya": true,
        "enable_genome_cds_extraction": false,
        "benchmark_design_path": "benchmarks/starter_design.json",
        "cache_subdir": "starter_cache",
        "seqnet_sqlite_name": "seqnet_starter.sqlite",
        "nexus_filename": "starter_8taxa.nex",
        "supermatrix_fasta_name": "starter_8taxa_supermatrix.fasta",
        "s3_locus_canonical": "COI",
        "s4_banner_title": "2-Locus Starter Supermatrix Completeness Gate",
        "anchor_species": "Tursiops truncatus",
        "anchor_locus": "COI",
        "dynamic_coverage_gate": true,
        "coverage_gate_floor_ratio": 0.8,
        "coverage_gate_min_otus_per_sector": 1,
        "locus_defs": locus_defs,
        "species_slots": species_slots,
        "functional_families": [],
        "pdb_template": pdb_template,
        "skyline_cohorts": [],
        "skyline_epochs": [],
        "haplotype_panels": [],
        "calibrated_nodes": [
            {
                "node_id": "Node I",
                "clade_name": "Root Calibration",
                "sector_code": "[A]-[G]",
                "fossil_or_biogeo_anchor": "Replace with peer-reviewed fossil prior (Ma)",
                "target_age_ma": 78.0,
                "ci_min_ma": 66.0,
                "ci_max_ma": 90.0,
                "trophic_guild": "Mixed",
                "key_enzymes_or_loci": "COX1 + RAG1",
                "ecosystem_role": "Root outgroup-ingroup calibration",
                "sector_idx": 0,
                "tip_prefixes": ["A_T001", "A_T002", "B_T003", "C_T004", "D_T005", "E_T006", "F_T007", "G_T008"]
            }
        ],
        "abba_baba_contrasts": [],
        "clade_rate_contrasts": [
            { "label": "Ingroup/Outgroup", "num_sectors": ["B", "C", "D", "E", "F", "G"], "den_sectors": ["A"] }
        ],
        "tags": ["starter", "phylogenomics"],
        "genetic_loci_summary": ["COX1", "RAG1"],
        "references": [
            {
                "text": "White, B. P. (2026). RuNIE (Rust Native Inference Engine). CRV Science Labs / Zenodo. DOI: 10.5281/zenodo.23969275",
                "url": "https://doi.org/10.5281/zenodo.23969275"
            }
        ],
        "figure_theme": figure_theme,
        "manuscript_prose": manuscript_prose
    });

    let run_script_json = serde_json::json!({
        "study_config": "study.json",
        "description": "Starter zero-recompile JSON recipe generated by `bio-suite-supervisor init`.",
        "stages": [
            { "op": "audit_config", "enabled": true, "strict_audit": true },
            { "op": "full_study", "enabled": false, "bootstrap_replicates": 200 },
            { "op": "splice_isoform_qc", "enabled": false, "mode": "report", "min_divergent_sites": 10 },
            { "op": "specimen_provenance", "enabled": false },
            { "op": "per_gene_clocks", "enabled": false, "loci": ["COX1", "RAG1"], "bootstrap_replicates": 100 },
            { "op": "audit_run", "enabled": false, "strict_audit": false }
        ]
    });

    fs::write(&design_path, serde_json::to_string_pretty(&starter_design).unwrap() + "\n")
        .map_err(|e| format!("Failed writing {}: {}", design_path.display(), e))?;
    fs::write(&study_path, serde_json::to_string_pretty(&study_json).unwrap() + "\n")
        .map_err(|e| format!("Failed writing {}: {}", study_path.display(), e))?;
    fs::write(&recipe_path, serde_json::to_string_pretty(&run_script_json).unwrap() + "\n")
        .map_err(|e| format!("Failed writing {}: {}", recipe_path.display(), e))?;
    fs::write(&guide_path, quickstart_markdown())
        .map_err(|e| format!("Failed writing {}: {}", guide_path.display(), e))?;

    Ok(vec![design_path, study_path, recipe_path, guide_path])
}

/// Formats serde JSON parse errors with beginner-friendly hints (e.g., trailing commas).
pub fn format_friendly_json_parse_error(path: &Path, raw: &str, serde_err: &str) -> String {
    let mut msg = format!("Failed parsing JSON {}: {}", path.display(), serde_err);
    let has_trailing_comma = detect_trailing_comma(raw);
    if has_trailing_comma {
        msg.push_str("\nHint: JSON does not allow trailing commas before '}' or ']'. Remove the trailing comma near the line/column above.");
    }
    msg.push_str("\nTip: run 'bio-suite-supervisor init my-study' to generate a valid starter study.json and run_script.json.");
    msg
}

fn detect_trailing_comma(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let mut in_str = false;
    let mut escaped = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b',' {
            let mut j = i + 1;
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') {
                j += 1;
            }
            if j < bytes.len() && matches!(bytes[j], b'}' | b']') {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn suggest_key<'a>(bad: &str, candidates: &[(&'a str, &'a str)]) -> Option<&'a str> {
    let bad_norm = bad.to_ascii_lowercase().replace(['_', '-'], "");
    for &(alias, canonical) in candidates {
        let al_norm = alias.to_ascii_lowercase().replace(['_', '-'], "");
        if bad_norm == al_norm {
            return Some(canonical);
        }
    }
    None
}

/// Catches common camelCase / typo keys in `run_script.json` with actionable suggestions.
pub fn lint_raw_recipe_json_keys(raw: &str) -> Result<(), String> {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw.trim_start_matches('\u{feff}')) else {
        return Ok(()); // Syntax errors are handled with trailing-comma hints elsewhere
    };
    let top_allowed: &[&str] = &["study_config", "description", "runs_dir", "stages"];
    let top_aliases: &[(&str, &str)] = &[
        ("studyConfig", "study_config"),
        ("study", "study_config"),
        ("config", "study_config"),
        ("runsDir", "runs_dir"),
        ("outDir", "runs_dir"),
        ("output_dir", "runs_dir"),
        ("steps", "stages"),
    ];
    let stage_allowed: &[&str] = &[
        "op",
        "enabled",
        "loci",
        "bootstrap_replicates",
        "mcmc_generations",
        "mode",
        "min_divergent_sites",
        "rebootstrap_genesite",
        "nuclear_clock_branches",
        "min_gene_clock_bp",
        "strict_audit",
    ];
    let stage_aliases: &[(&str, &str)] = &[
        ("operation", "op"),
        ("stage", "op"),
        ("action", "op"),
        ("bootstrapReplicates", "bootstrap_replicates"),
        ("bootstrap", "bootstrap_replicates"),
        ("mcmcGenerations", "mcmc_generations"),
        ("generations", "mcmc_generations"),
        ("minDivergentSites", "min_divergent_sites"),
        ("rebootstrapGenesite", "rebootstrap_genesite"),
        ("nuclearClockBranches", "nuclear_clock_branches"),
        ("strictAudit", "strict_audit"),
        ("strict", "strict_audit"),
    ];
    if let Some(obj) = val.as_object() {
        for k in obj.keys() {
            if !top_allowed.contains(&k.as_str()) {
                if let Some(sug) = suggest_key(k, top_aliases) {
                    return Err(format!(
                        "Unknown key '{}' in run script JSON — did you mean '{}'?",
                        k, sug
                    ));
                }
            }
        }
        if let Some(arr) = obj.get("stages").and_then(|v| v.as_array()) {
            for (idx, st) in arr.iter().enumerate() {
                if let Some(so) = st.as_object() {
                    for k in so.keys() {
                        if !stage_allowed.contains(&k.as_str()) {
                            if let Some(sug) = suggest_key(k, stage_aliases) {
                                return Err(format!(
                                    "Unknown key '{}' in run script stages[{}] — did you mean '{}'?",
                                    k, idx, sug
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Catches common camelCase / typo keys in `study.json` with actionable suggestions.
pub fn lint_raw_study_json_keys(raw: &str) -> Result<(), String> {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw.trim_start_matches('\u{feff}')) else {
        return Ok(());
    };
    let aliases: &[(&str, &str)] = &[
        ("studySlug", "study_slug"),
        ("figPrefix", "fig_prefix"),
        ("runId", "run_id"),
        ("preprintSlug", "preprint_slug"),
        ("discoverySlug", "discovery_slug"),
        ("validationSetId", "validation_set_id"),
        ("loci", "locus_defs"),
        ("locusDefs", "locus_defs"),
        ("speciesSlots", "species_slots"),
        ("species", "species_slots"),
        ("calibratedNodes", "calibrated_nodes"),
        ("calibrations", "calibrated_nodes"),
        ("figureTheme", "figure_theme"),
        ("manuscriptProse", "manuscript_prose"),
        ("cladeRateContrasts", "clade_rate_contrasts"),
        ("abbaBabaContrasts", "abba_baba_contrasts"),
        ("supermatrixFastaName", "supermatrix_fasta_name"),
        ("benchmarkDesignPath", "benchmark_design_path"),
        ("forbidCompositeOtus", "forbid_composite_otus"),
        ("minGeneClockBp", "min_gene_clock_bp"),
        ("standaloneGenePanels", "standalone_gene_panels"),
    ];
    if let Some(obj) = val.as_object() {
        for k in obj.keys() {
            if let Some(sug) = suggest_key(k, aliases) {
                if k != sug && !obj.contains_key(sug) {
                    return Err(format!(
                        "Unknown key '{}' in study JSON — did you mean '{}'?",
                        k, sug
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Provenance record for a single locus inside a single concatenated supermatrix OTU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocusSpecimenSource {
    pub locus_name: String,
    pub compartment: String,
    pub accession_or_source: String,
    pub specimen_or_assembly_id: String,
    pub valid_bp: usize,
}

/// Per-OTU composite vs single-specimen provenance classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OtuSpecimenProvenance {
    pub tip_code: String,
    pub species: String,
    pub locus_count: usize,
    pub distinct_source_count: usize,
    pub classification: String,
    pub loci: Vec<LocusSpecimenSource>,
}

/// Full supermatrix specimen/accession provenance report emitted to
/// `trees/supermatrix_specimen_provenance.json` & `.md`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupermatrixSpecimenProvenanceReport {
    pub run_id: String,
    pub study_slug: String,
    pub total_otus_audited: usize,
    pub single_specimen_otus: usize,
    pub dual_compartment_composite_otus: usize,
    pub multi_specimen_composite_otus: usize,
    pub shallowest_calibrated_node_ma: Option<f64>,
    pub coalescent_risk_tier: String,
    pub why_it_matters_summary: String,
    pub methods_disclosure_paragraph: String,
    pub otus: Vec<OtuSpecimenProvenance>,
}

fn norm_tip_key(raw: &str) -> String {
    let head = raw.split('|').next().unwrap_or(raw).trim();
    head.replace(':', "_")
}

fn parse_inline_header_tags(hdr: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for part in hdr.split('|').skip(1) {
        for kv in part.split(';') {
            let trimmed = kv.trim();
            if let Some((k, v)) = trimmed.split_once('=') {
                let ku = k.trim().to_ascii_uppercase();
                let vv = v.trim();
                if !ku.is_empty() && !vv.is_empty() {
                    map.insert(ku, vv.to_string());
                }
            }
        }
    }
    map
}

fn is_mitochondrial_locus(locus_name: &str, cfg: &DeclarativeStudyConfig) -> bool {
    let up = locus_name.to_ascii_uppercase();
    let short = up.split('/').next().unwrap_or(&up);
    if let Some(ld) = cfg.locus_defs.iter().find(|l| {
        l.canonical.eq_ignore_ascii_case(short)
            || l.canonical.eq_ignore_ascii_case(locus_name)
            || l.display_name.eq_ignore_ascii_case(locus_name)
    }) {
        return !ld.is_nuclear;
    }
    matches!(
        short,
        "COI" | "COX1" | "COII" | "COX2" | "COIII" | "COX3" | "CYTB" | "ND1" | "ND2" | "ND3"
            | "ND4" | "ND4L" | "ND5" | "ND6" | "ATP6" | "ATP8" | "12S" | "16S" | "RNR1" | "RNR2"
            | "RRNS_12S" | "RRNL_16S" | "RRNS" | "RRNL"
    ) || up.contains("MT-RRNA")
        || up.contains("MITO")
}

/// Parses `BEGIN NOTES;` `TEXT TAXON=...` lines from a `bio-suite-seqnet` NEXUS file into
/// `species_lowercase -> (LOCUS_UPPER -> (accession, optional_voucher))`.
/// Splits entries by balanced parentheses so commas inside voucher strings are preserved.
fn parse_seqnet_nexus_notes_accessions(
    nexus_path: &Path,
) -> BTreeMap<String, BTreeMap<String, (String, Option<String>)>> {
    let mut out: BTreeMap<String, BTreeMap<String, (String, Option<String>)>> = BTreeMap::new();
    let Ok(raw) = fs::read_to_string(nexus_path) else {
        return out;
    };
    let mut in_notes = false;
    for line in raw.lines() {
        let t = line.trim();
        let up = t.to_ascii_uppercase();
        if up.starts_with("BEGIN NOTES;") || up == "BEGIN NOTES" {
            in_notes = true;
            continue;
        }
        if in_notes && (up.starts_with("END;") || up == "END") {
            break;
        }
        if !in_notes || !up.starts_with("TEXT TAXON=") {
            continue;
        }
        let Some(otu_pos) = t.find("ArtificialOTU=") else {
            continue;
        };
        let otu_rest = &t[otu_pos + "ArtificialOTU=".len()..];
        let otu_end = otu_rest
            .find('|')
            .or_else(|| otu_rest.find('\''))
            .unwrap_or(otu_rest.len());
        let sp_key = otu_rest[..otu_end]
            .replace('_', " ")
            .trim()
            .to_ascii_lowercase();
        if sp_key.is_empty() {
            continue;
        }
        let Some(acc_pos) = t.find("Accessions=[") else {
            continue;
        };
        let acc_rest = &t[acc_pos + "Accessions=[".len()..];
        let end_bracket = acc_rest.rfind("]'").or_else(|| acc_rest.rfind(']'));
        let Some(acc_end) = end_bracket else {
            continue;
        };
        let block = &acc_rest[..acc_end];

        // Split by commas only at parenthesis depth 0.
        let mut items: Vec<&str> = Vec::new();
        let mut depth = 0usize;
        let mut start = 0usize;
        for (idx, ch) in block.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    let s = block[start..idx].trim();
                    if !s.is_empty() {
                        items.push(s);
                    }
                    start = idx + 1;
                }
                _ => {}
            }
        }
        let tail = block[start..].trim();
        if !tail.is_empty() {
            items.push(tail);
        }

        let sp_map = out.entry(sp_key).or_default();
        for item in items {
            let Some((loc_raw, rest_raw)) = item.split_once(':') else {
                continue;
            };
            let loc_key = loc_raw.trim().to_ascii_uppercase();
            let (acc_raw, meta_raw) = if let Some((a, m)) = rest_raw.split_once('(') {
                (a, Some(m.trim_end_matches(')')))
            } else {
                (rest_raw, None)
            };
            let acc = acc_raw.trim().to_string();
            if loc_key.is_empty() || acc.is_empty() {
                continue;
            }
            let voucher = meta_raw.and_then(|meta| {
                let vpos = meta.find("voucher=")?;
                let vrest = &meta[vpos + "voucher=".len()..];
                let v_end = vrest
                    .find(",conf=")
                    .or_else(|| vrest.find(')'))
                    .unwrap_or(vrest.len());
                let v = vrest[..v_end].trim();
                if v.is_empty() || v.eq_ignore_ascii_case("unvouchered") {
                    None
                } else {
                    Some(v.to_string())
                }
            });
            sp_map.entry(loc_key).or_insert((acc, voucher));
        }
    }
    out
}

fn compact_locus_tag(short_loc: &str) -> String {
    let mut s = String::with_capacity(short_loc.len());
    for ch in short_loc.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch.to_ascii_uppercase());
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    s.trim_matches('_').to_string()
}

fn lookup_locus_value<'a, V>(
    map: &'a BTreeMap<String, V>,
    keys: &[String],
) -> Option<&'a V> {
    for k in keys {
        if !k.is_empty() {
            if let Some(v) = map.get(k) {
                return Some(v);
            }
        }
    }
    None
}

fn read_multi_fasta_full_headers(path: &Path) -> Result<Vec<(String, String)>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading FASTA {}: {}", path.display(), e))?;
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let mut out = Vec::new();
    let mut cur_hdr: Option<String> = None;
    let mut cur_seq = String::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(rest) = t.strip_prefix('>') {
            if let Some(h) = cur_hdr.take() {
                out.push((h, std::mem::take(&mut cur_seq)));
            }
            cur_hdr = Some(rest.trim().to_string());
        } else if cur_hdr.is_some() {
            for ch in t.chars() {
                if !ch.is_whitespace() {
                    cur_seq.push(ch.to_ascii_uppercase());
                }
            }
        }
    }
    if let Some(h) = cur_hdr.take() {
        out.push((h, cur_seq));
    }
    Ok(out)
}

#[derive(Debug, Deserialize)]
struct ProvenancePartitionSummary {
    per_locus_models: Vec<PerLocusModelTestSummary>,
}

#[derive(Debug, Deserialize)]
struct ProvenanceManifestSeq {
    tip_code: String,
    #[serde(default)]
    accession: String,
    #[serde(default)]
    locus: String,
    #[serde(default)]
    organism: String,
}

#[derive(Debug, Deserialize)]
struct ProvenanceManifestNode {
    age_ma: f64,
}

#[derive(Debug, Deserialize)]
struct ProvenanceManifestSummary {
    #[serde(default)]
    sequences: Vec<ProvenanceManifestSeq>,
    #[serde(default)]
    calibrated_nodes: Vec<ProvenanceManifestNode>,
}

/// Runs the `specimen_provenance` analysis stage and writes JSON + Markdown reports.
pub fn run_specimen_provenance_stage(
    cfg: &DeclarativeStudyConfig,
    run_dir: &Path,
) -> Result<String, String> {
    let pm_path = run_dir.join("trees").join("partitioned_modeltest_summary.json");
    let pm_txt = fs::read_to_string(&pm_path)
        .map_err(|e| format!("specimen_provenance requires {}: {}", pm_path.display(), e))?;
    let pm: ProvenancePartitionSummary =
        serde_json::from_str(&pm_txt).map_err(|e| format!("Bad {}: {}", pm_path.display(), e))?;

    let fasta_path = run_dir.join("alignments").join(&cfg.supermatrix_fasta_name);
    let recs = read_multi_fasta_full_headers(&fasta_path)?;
    if recs.is_empty() {
        return Err(format!("Empty supermatrix FASTA: {}", fasta_path.display()));
    }

    // Priority 1: authoritative per-locus accession map exported during Stage 2 supermatrix build.
    let mut exported_locus_acc: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let exported_path = run_dir.join("trees").join("supermatrix_locus_accessions.json");
    if let Ok(ex_txt) = fs::read_to_string(&exported_path) {
        if let Ok(raw_map) =
            serde_json::from_str::<BTreeMap<String, BTreeMap<String, String>>>(&ex_txt)
        {
            for (tip, lmap) in raw_map {
                let norm_tip = norm_tip_key(&tip);
                let ent = exported_locus_acc.entry(norm_tip).or_default();
                for (lk, acc) in lmap {
                    let av = acc.trim();
                    if !av.is_empty() {
                        ent.insert(lk.trim().to_ascii_uppercase(), av.to_string());
                    }
                }
            }
        }
    }

    // Priority 3: per-locus GenBank accessions & vouchers recorded by bio-suite-seqnet in NEXUS NOTES.
    let seqnet_notes =
        parse_seqnet_nexus_notes_accessions(&run_dir.join("seqnet").join(&cfg.nexus_filename));

    // Optional manifest lookup for anchor sequence accessions and locus labels
    let mut manifest_acc_by_tip: BTreeMap<String, String> = BTreeMap::new();
    let mut manifest_locus_by_tip: BTreeMap<String, String> = BTreeMap::new();
    let mut manifest_species_by_tip: BTreeMap<String, String> = BTreeMap::new();
    let mut shallowest_ma: Option<f64> = None;
    let man_path = run_dir.join("run-manifest.json");
    if let Ok(m_txt) = fs::read_to_string(&man_path) {
        if let Ok(man) = serde_json::from_str::<ProvenanceManifestSummary>(&m_txt) {
            for seq in &man.sequences {
                let k = norm_tip_key(&seq.tip_code);
                if !seq.accession.trim().is_empty() {
                    manifest_acc_by_tip.insert(k.clone(), seq.accession.trim().to_string());
                }
                if !seq.locus.trim().is_empty() {
                    manifest_locus_by_tip.insert(k.clone(), seq.locus.trim().to_string());
                }
                if !seq.organism.trim().is_empty() {
                    manifest_species_by_tip.insert(k, seq.organism.trim().to_string());
                }
            }
            for cn in &man.calibrated_nodes {
                if cn.age_ma.is_finite() && cn.age_ma > 0.0 {
                    shallowest_ma = Some(shallowest_ma.map_or(cn.age_ma, |p| p.min(cn.age_ma)));
                }
            }
        }
    }
    for cn in &cfg.calibrated_nodes {
        let cand = cn.ci_min_ma;
        if cand.is_finite() && cand > 0.0 {
            shallowest_ma = Some(shallowest_ma.map_or(cand, |p| p.min(cand)));
        }
    }

    let mut slot_genome_by_tip: BTreeMap<String, String> = BTreeMap::new();
    let mut slot_species_by_tip: BTreeMap<String, String> = BTreeMap::new();
    let mut slot_synonyms_by_tip: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for sl in &cfg.species_slots {
        let k = norm_tip_key(&sl.tip_code);
        slot_species_by_tip.insert(k.clone(), sl.species.trim().to_string());
        if !sl.synonyms.is_empty() {
            slot_synonyms_by_tip.insert(k.clone(), sl.synonyms.clone());
        }
        if let Some(ref ga) = sl.genome_accession {
            if !ga.trim().is_empty() {
                slot_genome_by_tip.insert(k, ga.trim().to_string());
            }
        }
    }

    let mut otus = Vec::new();
    let mut single_cnt = 0usize;
    let mut dual_cnt = 0usize;
    let mut multi_cnt = 0usize;

    for (hdr, seq) in &recs {
        let tip_key = norm_tip_key(hdr);
        let inline_tags = parse_inline_header_tags(hdr);
        let hdr_parts: Vec<&str> = hdr.split('|').collect();
        let species = hdr_parts
            .get(1)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| slot_species_by_tip.get(&tip_key).cloned())
            .or_else(|| manifest_species_by_tip.get(&tip_key).cloned())
            .unwrap_or_else(|| tip_key.clone());

        let shared_specimen = inline_tags
            .get("VOUCHER")
            .or_else(|| inline_tags.get("BIOSAMPLE"))
            .or_else(|| inline_tags.get("ASSEMBLY"))
            .or_else(|| inline_tags.get("SPECIMEN"))
            .cloned();

        let anchor_acc = manifest_acc_by_tip
            .get(&tip_key)
            .cloned()
            .unwrap_or_else(|| "UNSPECIFIED_ANCHOR".to_string());
        let manifest_locus_up = manifest_locus_by_tip
            .get(&tip_key)
            .map(|s| s.to_ascii_uppercase())
            .unwrap_or_default();
        let manifest_is_mito = manifest_locus_up.contains("COI")
            || manifest_locus_up.contains("COX1")
            || manifest_locus_up.contains("CYTB")
            || manifest_locus_up.contains("MITO");
        let slot_genome = slot_genome_by_tip.get(&tip_key).cloned();
        let exported_tip = exported_locus_acc.get(&tip_key);

        // Gather matching seqnet NOTES map across primary species and configured synonyms.
        let mut seqnet_tip_map: BTreeMap<String, (String, Option<String>)> = BTreeMap::new();
        let mut species_keys = vec![species.replace('_', " ").trim().to_ascii_lowercase()];
        if let Some(syns) = slot_synonyms_by_tip.get(&tip_key) {
            for syn in syns {
                let sk = syn.replace('_', " ").trim().to_ascii_lowercase();
                if !sk.is_empty() && !species_keys.contains(&sk) {
                    species_keys.push(sk);
                }
            }
        }
        for sk in &species_keys {
            if let Some(m) = seqnet_notes.get(sk) {
                for (lk, val) in m {
                    seqnet_tip_map.entry(lk.clone()).or_insert_with(|| val.clone());
                }
            }
        }

        // Dominant mitochondrial (acc, spec_id) from seqnet NOTES for this OTU.
        let mut mito_counts: BTreeMap<(String, String), usize> = BTreeMap::new();
        for (lk, (acc, voucher)) in &seqnet_tip_map {
            if is_mitochondrial_locus(lk, cfg) {
                let sid = voucher.clone().unwrap_or_else(|| acc.clone());
                *mito_counts.entry((acc.clone(), sid)).or_insert(0) += 1;
            }
        }
        let dominant_seqnet_mito: Option<(String, String)> = mito_counts
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(k, _)| k);

        // Collect all present loci for this OTU first so we know if it is mitochondrial-only.
        let mut present_loci: Vec<(&PerLocusModelTestSummary, usize, bool)> = Vec::new();
        for loc in &pm.per_locus_models {
            let s0 = loc.start_col_1based.saturating_sub(1);
            let e0 = loc.end_col_1based;
            let width = e0.saturating_sub(s0);
            if width == 0 || seq.len() <= s0 {
                continue;
            }
            let slice = &seq[s0..e0.min(seq.len())];
            let valid_bp = slice
                .bytes()
                .filter(|b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                .count();
            if (valid_bp as f64 / width as f64) < 0.50 {
                continue;
            }
            let is_mito = is_mitochondrial_locus(&loc.locus_name, cfg);
            present_loci.push((loc, valid_bp, is_mito));
        }
        let otu_has_only_mito = !present_loci.is_empty() && present_loci.iter().all(|(_, _, m)| *m);

        let mut loci = Vec::new();
        let mut distinct_sources: BTreeSet<String> = BTreeSet::new();

        for (loc, valid_bp, is_mito) in present_loci {
            let compartment = if is_mito { "Mitochondrial" } else { "Nuclear" }.to_string();

            let short_loc = loc
                .locus_name
                .split('/')
                .next()
                .unwrap_or(&loc.locus_name)
                .trim()
                .to_ascii_uppercase();
            let full_loc_up = loc.locus_name.trim().to_ascii_uppercase();
            let canonical_up = cfg
                .locus_defs
                .iter()
                .find(|l| {
                    l.display_name.eq_ignore_ascii_case(&loc.locus_name)
                        || l.canonical.eq_ignore_ascii_case(&short_loc)
                        || l.canonical.eq_ignore_ascii_case(&loc.locus_name)
                })
                .map(|l| l.canonical.trim().to_ascii_uppercase())
                .unwrap_or_default();

            let exported_keys = vec![full_loc_up.clone(), short_loc.clone(), canonical_up.clone()];
            let inline_keys = vec![short_loc.clone(), full_loc_up.clone(), canonical_up.clone()];
            let seqnet_keys = vec![canonical_up.clone(), short_loc.clone(), full_loc_up.clone()];

            let manifest_matches_nuclear = !manifest_locus_up.is_empty()
                && (manifest_locus_up.starts_with(&short_loc)
                    || (!canonical_up.is_empty() && manifest_locus_up.starts_with(&canonical_up)));

            let (acc, spec_id) = if let Some(a) =
                exported_tip.and_then(|m| lookup_locus_value(m, &exported_keys))
            {
                (a.clone(), a.clone())
            } else if let Some(v) = lookup_locus_value(&inline_tags, &inline_keys) {
                (v.clone(), v.clone())
            } else if let Some(ref sv) = shared_specimen {
                (sv.clone(), sv.clone())
            } else if let Some((sn_acc, sn_voucher)) =
                lookup_locus_value(&seqnet_tip_map, &seqnet_keys)
            {
                let sid = sn_voucher.clone().unwrap_or_else(|| sn_acc.clone());
                (sn_acc.clone(), sid)
            } else if is_mito {
                if let Some(ref dom) = dominant_seqnet_mito {
                    dom.clone()
                } else if manifest_is_mito || otu_has_only_mito {
                    (anchor_acc.clone(), anchor_acc.clone())
                } else {
                    (
                        "MITO_PANEL_UNLOGGED".to_string(),
                        "MITO_COMPARTMENT_UNLOGGED".to_string(),
                    )
                }
            } else if let Some(ref ga) = slot_genome {
                (ga.clone(), ga.clone())
            } else if manifest_matches_nuclear {
                (anchor_acc.clone(), anchor_acc.clone())
            } else {
                let tag = if !canonical_up.is_empty() {
                    canonical_up.clone()
                } else {
                    compact_locus_tag(&short_loc)
                };
                let label = format!("NUCCORE_UNLOGGED:{}", tag);
                (label.clone(), label)
            };

            distinct_sources.insert(spec_id.clone());
            loci.push(LocusSpecimenSource {
                locus_name: loc.locus_name.clone(),
                compartment,
                accession_or_source: acc,
                specimen_or_assembly_id: spec_id,
                valid_bp,
            });
        }

        if loci.is_empty() {
            continue;
        }
        let d_cnt = distinct_sources.len();
        let classification = if d_cnt <= 1 {
            single_cnt += 1;
            "SingleSpecimenOrAssembly"
        } else if d_cnt == 2 {
            dual_cnt += 1;
            "DualCompartmentComposite"
        } else {
            multi_cnt += 1;
            "MultiSpecimenComposite"
        }
        .to_string();

        otus.push(OtuSpecimenProvenance {
            tip_code: tip_key,
            species,
            locus_count: loci.len(),
            distinct_source_count: d_cnt,
            classification,
            loci,
        });
    }

    let composite_total = dual_cnt + multi_cnt;
    let is_shallow = shallowest_ma.is_some_and(|m| m < 2.0)
        || cfg.taxonomic_scope.to_ascii_lowercase().contains("intraspecies");
    let coalescent_risk_tier = if is_shallow && composite_total > 0 {
        "Elevated_ShallowSplitOrIntraspecific"
    } else {
        "Low_DeepInterspecies"
    }
    .to_string();

    let min_age_txt = shallowest_ma
        .map(|m| format!("{:.2} Ma", m))
        .unwrap_or_else(|| "unspecified".to_string());

    let why_it_matters_summary = if coalescent_risk_tier == "Elevated_ShallowSplitOrIntraspecific" {
        format!(
            "ELEVATED RISK ({} composite OTU(s) with shallowest split {}): Concatenating unlinked loci from different individuals across shallow (< 2 Ma) or intraspecific divergences creates chimeric genotypes that do not exist in nature, which can distort terminal branch lengths, inflate apparent incongruence/RCFV, and bias ABBA-BABA D-statistics. Disclose all composite OTUs in Methods (Supplemental Table S1B) and restrict shallow analyses to verified single-specimen datasets or cross-check with Quartet MSC (Figure 3) and per-gene clock trees (Figure 8).",
            composite_total, min_age_txt
        )
    } else if composite_total > 0 {
        format!(
            "LOW RISK ({} composite OTU(s), shallowest calibration {}): Combining verified mitochondrial and nuclear accessions from different conspecific individuals/assemblies is standard and valid across deep interspecies divergences (>= 2 Ma) because within-species coalescent variance is much smaller than between-species divergence. Still disclose all composite OTUs in Methods (Supplemental Table S1B) and cross-check discordance via Quartet MSC (Figure 3) and per-gene clock trees (Figure 8).",
            composite_total, min_age_txt
        )
    } else {
        format!(
            "LOW RISK (0 composite OTUs; {} single-source OTU(s)): Every audited taxon derives all retained loci from a single specimen, voucher, BioSample, or genome assembly (or a single declared donor accession).",
            single_cnt
        )
    };

    let methods_disclosure_paragraph = format!(
        "Specimen and accession provenance auditing across {} active supermatrix OTUs identified {} single-source OTU(s), {} dual-compartment composite OTU(s) (mitochondrial + nuclear donors), and {} multi-specimen composite OTU(s) (>= 3 distinct accessions/specimens concatenated into a single species terminal). Shallowest calibration bound: {}; coalescent chimera risk tier: {}.",
        otus.len(),
        single_cnt,
        dual_cnt,
        multi_cnt,
        min_age_txt,
        coalescent_risk_tier
    );

    let report = SupermatrixSpecimenProvenanceReport {
        run_id: cfg.run_id.clone(),
        study_slug: cfg.study_slug.clone(),
        total_otus_audited: otus.len(),
        single_specimen_otus: single_cnt,
        dual_compartment_composite_otus: dual_cnt,
        multi_specimen_composite_otus: multi_cnt,
        shallowest_calibrated_node_ma: shallowest_ma,
        coalescent_risk_tier: coalescent_risk_tier.clone(),
        why_it_matters_summary: why_it_matters_summary.clone(),
        methods_disclosure_paragraph: methods_disclosure_paragraph.clone(),
        otus,
    };

    let trees_dir = run_dir.join("trees");
    fs::create_dir_all(&trees_dir)
        .map_err(|e| format!("Failed creating {}: {}", trees_dir.display(), e))?;
    let json_path = trees_dir.join("supermatrix_specimen_provenance.json");
    let md_path = trees_dir.join("supermatrix_specimen_provenance.md");
    fs::write(
        &json_path,
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())? + "\n",
    )
    .map_err(|e| format!("Failed writing {}: {}", json_path.display(), e))?;

    let mut md = String::new();
    md.push_str(&format!(
        "# Supermatrix Specimen & Accession Provenance — `{}`\n\n",
        report.study_slug
    ));
    md.push_str(&format!(
        "- **OTUs audited:** {}\n- **SingleSpecimenOrAssembly:** {}\n- **DualCompartmentComposite:** {}\n- **MultiSpecimenComposite:** {}\n- **Shallowest calibration:** {}\n- **Coalescent risk tier:** `{}`\n\n",
        report.total_otus_audited,
        report.single_specimen_otus,
        report.dual_compartment_composite_otus,
        report.multi_specimen_composite_otus,
        min_age_txt,
        report.coalescent_risk_tier
    ));
    md.push_str("## Why This Matters\n\n");
    md.push_str(&report.why_it_matters_summary);
    md.push_str("\n\n## Methods Disclosure\n\n");
    md.push_str(&report.methods_disclosure_paragraph);
    md.push_str("\n\n## Per-OTU Breakdown\n\n| OTU | Species | Loci | Sources | Classification | Locus -> Source |\n| :--- | :--- | ---: | ---: | :--- | :--- |\n");
    for o in &report.otus {
        let map_str = o
            .loci
            .iter()
            .map(|l| format!("{}={}", l.locus_name, l.accession_or_source))
            .collect::<Vec<_>>()
            .join("; ");
        md.push_str(&format!(
            "| {} | *{}* | {} | {} | `{}` | {} |\n",
            o.tip_code, o.species, o.locus_count, o.distinct_source_count, o.classification, map_str
        ));
    }
    fs::write(&md_path, md).map_err(|e| format!("Failed writing {}: {}", md_path.display(), e))?;

    Ok(format!(
        "audited {} OTUs (single={}, dual={}, multi={}); risk={}; saved trees/supermatrix_specimen_provenance.json & .md",
        report.total_otus_audited, single_cnt, dual_cnt, multi_cnt, coalescent_risk_tier
    ))
}

fn html_esc_local(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Renders **Supplemental Table S1B** HTML block for automatic inclusion in `single-column-manuscript.html`.
pub fn render_supp_table_s1b_html(rep: &SupermatrixSpecimenProvenanceReport) -> String {
    let mut rows = String::new();
    for o in &rep.otus {
        let breakdown = o
            .loci
            .iter()
            .map(|l| format!("{}={}", html_esc_local(&l.locus_name), html_esc_local(&l.accession_or_source)))
            .collect::<Vec<_>>()
            .join("; ");
        rows.push_str(&format!(
            "<tr><td><code>{}</code></td><td><em>{}</em></td><td>{}</td><td>{}</td><td><code>{}</code></td><td>{}</td></tr>\n",
            html_esc_local(&o.tip_code),
            html_esc_local(&o.species),
            o.locus_count,
            o.distinct_source_count,
            html_esc_local(&o.classification),
            breakdown
        ));
    }
    format!(
        r#"
<div class="labs-copy-box labs-table-multipage" data-copy-mode="table" id="supp-table-s1b">
  <div class="labs-copy-box-header"><span class="labs-copy-title">Supplemental Table S1B. Supermatrix Specimen &amp; Accession Provenance (Single-Source vs. Multi-Specimen Composite OTUs; Risk: {})</span></div>
  <p style="font-size:8.4pt;margin:4pt 8pt;color:#334155;">{}</p>
  <div class="labs-table-scroll"><table class="labs-data-table labs-compact-table"><thead><tr><th>OTU</th><th>Species</th><th>Loci</th><th>Distinct Sources</th><th>Classification</th><th>Per-Locus Accession / Assembly</th></tr></thead><tbody>{}</tbody></table></div>
</div>"#,
        html_esc_local(&rep.coalescent_risk_tier),
        html_esc_local(&rep.why_it_matters_summary),
        rows
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lint_json_typos_and_trailing_comma() {
        let trailing = r#"{ "study_config": "study.json", "stages": [], }"#;
        let msg = format_friendly_json_parse_error(Path::new("recipe.json"), trailing, "trailing comma");
        assert!(msg.contains("trailing comma") && msg.contains("bio-suite-supervisor init"));

        let bad_recipe = r#"{ "studyConfig": "a.json", "stages": [{ "op": "audit_config", "strictAudit": true }] }"#;
        let err = lint_raw_recipe_json_keys(bad_recipe).unwrap_err();
        assert!(err.contains("did you mean 'study_config'"));

        let bad_stage = r#"{ "study_config": "a.json", "stages": [{ "op": "audit_config", "strictAudit": true }] }"#;
        let err2 = lint_raw_recipe_json_keys(bad_stage).unwrap_err();
        assert!(err2.contains("did you mean 'strict_audit'"));

        let bad_study = r#"{ "studySlug": "x" }"#;
        let err3 = lint_raw_study_json_keys(bad_study).unwrap_err();
        assert!(err3.contains("did you mean 'study_slug'"));
    }

    #[test]
    fn test_scaffold_starter_project_passes_strict_config_audit() {
        let tmp = std::env::temp_dir().join(format!("crv_init_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let created = scaffold_starter_project(&tmp).expect("scaffold starter project");
        assert_eq!(created.len(), 4);
        let cfg = DeclarativeStudyConfig::load(&tmp.join("study.json")).expect("parse starter study.json");
        let audit = crate::manuscript_audit_util::audit_declarative_study_config_with_workspace(
            &cfg,
            Some(&tmp),
        );
        let _ = fs::remove_dir_all(&tmp);
        assert!(
            audit.passed,
            "Starter study.json failed strict audit: errors={} issues={:?}",
            audit.error_count, audit.issues
        );
    }

    #[test]
    fn test_specimen_provenance_classifies_single_dual_multi() {
        let tmp = std::env::temp_dir().join(format!("crv_prov_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        scaffold_starter_project(&tmp).expect("scaffold");
        let mut cfg = DeclarativeStudyConfig::load(&tmp.join("study.json")).expect("load");
        cfg.calibrated_nodes[0].ci_min_ma = 0.8; // Trigger shallow < 2 Ma risk tier
        cfg.calibrated_nodes[0].target_age_ma = 1.2;
        cfg.calibrated_nodes[0].ci_max_ma = 1.8;
        let run_dir = tmp.join("runs").join(&cfg.run_id);
        fs::create_dir_all(run_dir.join("alignments")).unwrap();
        fs::create_dir_all(run_dir.join("trees")).unwrap();

        let fa = format!(
            ">A_T001|Hippopotamus amphibius|Hippopotamidae|assembly=GCA_0001\n{}\n\
             >B_T003|Eubalaena glacialis|Balaenidae|COI=NC_111;RAG1=GCA_0002;FOXP2=GCA_0002\n{}\n\
             >G_T008|Tursiops truncatus|Delphinidae|COI=NC_222;RAG1=XM_333;FOXP2=AY_444\n{}\n",
            "A".repeat(300),
            "C".repeat(300),
            "G".repeat(300),
        );
        fs::write(run_dir.join("alignments").join(&cfg.supermatrix_fasta_name), fa).unwrap();
        let pm = serde_json::json!({
            "n_taxa": 3,
            "n_partitions": 3,
            "total_cols_bp": 300,
            "total_pi_sites": 100,
            "unpartitioned_ln_l": -100.0,
            "partitioned_ln_l": -95.0,
            "delta_ln_l": 5.0,
            "unpartitioned_bic": 210.0,
            "partitioned_bic": 205.0,
            "delta_bic": 5.0,
            "rcfv_total": 0.01,
            "duration_ms": 10.0,
            "ml_newick": "",
            "per_locus_models": [
                { "locus_name": "COI", "locus_class": "Mito", "alphabet_mode": "RY3", "start_col_1based": 1, "end_col_1based": 100, "length_bp": 100, "taxa_with_data": 3, "distinct_patterns": 10, "invariant_fraction": 0.5, "gc_or_purine_pct": 50.0, "rcfv_locus": 0.01, "winning_model_code": "GTR+F+G4", "runner_up_model_code": "HKY", "delta_bic_vs_runner_up": 2.0, "proportional_rate_r": 1.0, "kappa_ti_tv": 2.0, "pinv": 0.0, "gamma_or_freerate_summary": "G4", "locus_ln_l": -30.0, "locus_aic": 64.0, "locus_bic": 66.0, "duration_ms": 1.0, "all_models": [] },
                { "locus_name": "RAG1", "locus_class": "Nuclear", "alphabet_mode": "RY3", "start_col_1based": 101, "end_col_1based": 200, "length_bp": 100, "taxa_with_data": 3, "distinct_patterns": 10, "invariant_fraction": 0.5, "gc_or_purine_pct": 50.0, "rcfv_locus": 0.01, "winning_model_code": "GTR+F+G4", "runner_up_model_code": "HKY", "delta_bic_vs_runner_up": 2.0, "proportional_rate_r": 1.0, "kappa_ti_tv": 2.0, "pinv": 0.0, "gamma_or_freerate_summary": "G4", "locus_ln_l": -30.0, "locus_aic": 64.0, "locus_bic": 66.0, "duration_ms": 1.0, "all_models": [] },
                { "locus_name": "FOXP2", "locus_class": "Nuclear", "alphabet_mode": "RY3", "start_col_1based": 201, "end_col_1based": 300, "length_bp": 100, "taxa_with_data": 3, "distinct_patterns": 10, "invariant_fraction": 0.5, "gc_or_purine_pct": 50.0, "rcfv_locus": 0.01, "winning_model_code": "GTR+F+G4", "runner_up_model_code": "HKY", "delta_bic_vs_runner_up": 2.0, "proportional_rate_r": 1.0, "kappa_ti_tv": 2.0, "pinv": 0.0, "gamma_or_freerate_summary": "G4", "locus_ln_l": -30.0, "locus_aic": 64.0, "locus_bic": 66.0, "duration_ms": 1.0, "all_models": [] }
            ]
        });
        fs::write(run_dir.join("trees/partitioned_modeltest_summary.json"), serde_json::to_string_pretty(&pm).unwrap()).unwrap();
        let msg = run_specimen_provenance_stage(&cfg, &run_dir).expect("run provenance");
        assert!(msg.contains("single=1, dual=1, multi=1"));
        let rep: SupermatrixSpecimenProvenanceReport = serde_json::from_str(
            &fs::read_to_string(run_dir.join("trees/supermatrix_specimen_provenance.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(rep.coalescent_risk_tier, "Elevated_ShallowSplitOrIntraspecific");
        let tbl = render_supp_table_s1b_html(&rep);
        assert!(tbl.contains("Supplemental Table S1B") && tbl.contains("MultiSpecimenComposite"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_specimen_provenance_reads_locus_json_nexus_notes_and_never_stamps_nuclear_onto_mito() {
        let tmp = std::env::temp_dir().join(format!("crv_prov_notes_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        scaffold_starter_project(&tmp).expect("scaffold");
        let cfg = DeclarativeStudyConfig::load(&tmp.join("study.json")).expect("load");
        let run_dir = tmp.join("runs").join(&cfg.run_id);
        fs::create_dir_all(run_dir.join("alignments")).unwrap();
        fs::create_dir_all(run_dir.join("trees")).unwrap();
        fs::create_dir_all(run_dir.join("seqnet")).unwrap();

        // 3 OTUs with NO inline FASTA header tags:
        // - A_T001: resolved from trees/supermatrix_locus_accessions.json (3 distinct -> MultiSpecimenComposite)
        // - B_T003: resolved from seqnet NEXUS NOTES where 2 nuclear loci share a voucher containing a comma
        //           and 1 mito locus has a separate accession (2 distinct -> DualCompartmentComposite)
        // - G_T008: NO json, NO header tags, NO seqnet note; manifest anchor is nuclear RAG1 (AWS00967.1)
        //           -> MUST NOT stamp AWS00967.1 onto COI or FOXP2!
        let fa = format!(
            ">A_T001|Hippopotamus amphibius|Hippopotamidae\n{}\n\
             >B_T003|Eubalaena glacialis|Balaenidae\n{}\n\
             >G_T008|Tursiops truncatus|Delphinidae\n{}\n",
            "A".repeat(300),
            "C".repeat(300),
            "G".repeat(300),
        );
        fs::write(run_dir.join("alignments").join(&cfg.supermatrix_fasta_name), fa).unwrap();

        let exported_json = serde_json::json!({
            "A_T001": {
                "COI": "NC_EXPORT_001",
                "RAG1": "XM_EXPORT_001",
                "FOXP2": "XM_EXPORT_002"
            }
        });
        fs::write(
            run_dir.join("trees/supermatrix_locus_accessions.json"),
            serde_json::to_string_pretty(&exported_json).unwrap(),
        )
        .unwrap();

        let nexus = "\
#NEXUS
BEGIN NOTES;
    TEXT TAXON=1 TEXT='ArtificialOTU=Eubalaena_glacialis | Chimeric=true | Accessions=[COI:AY954505.1(voucher=The Natural History Museum, London BMNH 2005.2,conf=0.956), RAG1:EU275785.1(voucher=MVZ:Herp:236171,conf=0.859), FOXP2:EU275862.1(voucher=MVZ:Herp:236171,conf=0.773)]';
END;
";
        fs::write(run_dir.join("seqnet").join(&cfg.nexus_filename), nexus).unwrap();

        let manifest = serde_json::json!({
            "run_id": cfg.run_id,
            "study_title": "Test",
            "study_subtitle": "Test",
            "taxonomic_scope": "Interspecies",
            "created_timestamp_utc": "2026-12-28T00:00:00Z",
            "model_design": "BioSuiteNativeOnly",
            "model_design_label": "100% Native Rust",
            "input_source_summary": "test",
            "rayon_worker_threads": 1,
            "escalation_status": "AutonomousResolved",
            "autonomous_resolution_rate_pct": 100.0,
            "total_wall_clock_ms": 1,
            "stage_fetch_audit_ms": 1,
            "stage_msa_ms": 1,
            "stage_runie_phylo_ms": 1,
            "stage_skyline_pdb_ms": 1,
            "stage_haplotype_clusters_ms": 1,
            "stage_figures_tex_ms": 1,
            "initial_requested_count": 3,
            "final_cleaned_cohort_count": 3,
            "zero_beaker_control_count": 0,
            "total_raw_bp_cleaned": 900,
            "sequences": [
                {
                    "tip_code": "G:T008",
                    "sector_code": "[G]",
                    "accession": "AWS00967.1",
                    "organism": "Tursiops truncatus",
                    "clade_group": "Delphinidae",
                    "locus": "RAG1 / Multi-Locus",
                    "source_origin": "NcbiEntrez",
                    "raw_length_bp": 300,
                    "gc_percent": 50.0,
                    "sha256_prefix": "abc",
                    "detected_biotype": "DNA",
                    "strand_orientation": "+",
                    "pct_identity_vs_centroid": 100.0,
                    "query_coverage_pct": 100.0,
                    "super_blast_bit_score": 100.0,
                    "super_blast_e_value": 0.0,
                    "nearest_neighbor_accession": "REF",
                    "nearest_neighbor_taxon": "Ref",
                    "nearest_neighbor_identity_pct": 100.0,
                    "internal_stop_codons": 0,
                    "chimera_5p_3p_delta_pct": 0.0,
                    "adna_terminal_masked_sites": 0,
                    "audit_verdict": "PASS_DIRECT",
                    "included_in_cleaned_cohort": true,
                    "included_in_zero_beaker_control": false,
                    "replacement_for_accession": null,
                    "cleaned_sequence": "AAA"
                }
            ],
            "calibrated_nodes": []
        });
        fs::write(
            run_dir.join("run-manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let pm = serde_json::json!({
            "n_taxa": 3,
            "n_partitions": 3,
            "total_cols_bp": 300,
            "total_pi_sites": 100,
            "unpartitioned_ln_l": -100.0,
            "partitioned_ln_l": -95.0,
            "delta_ln_l": 5.0,
            "unpartitioned_bic": 210.0,
            "partitioned_bic": 205.0,
            "delta_bic": 5.0,
            "rcfv_total": 0.01,
            "duration_ms": 10.0,
            "ml_newick": "",
            "per_locus_models": [
                { "locus_name": "COI", "locus_class": "Mito", "alphabet_mode": "RY3", "start_col_1based": 1, "end_col_1based": 100, "length_bp": 100, "taxa_with_data": 3, "distinct_patterns": 10, "invariant_fraction": 0.5, "gc_or_purine_pct": 50.0, "rcfv_locus": 0.01, "winning_model_code": "GTR+F+G4", "runner_up_model_code": "HKY", "delta_bic_vs_runner_up": 2.0, "proportional_rate_r": 1.0, "kappa_ti_tv": 2.0, "pinv": 0.0, "gamma_or_freerate_summary": "G4", "locus_ln_l": -30.0, "locus_aic": 64.0, "locus_bic": 66.0, "duration_ms": 1.0, "all_models": [] },
                { "locus_name": "RAG1", "locus_class": "Nuclear", "alphabet_mode": "RY3", "start_col_1based": 101, "end_col_1based": 200, "length_bp": 100, "taxa_with_data": 3, "distinct_patterns": 10, "invariant_fraction": 0.5, "gc_or_purine_pct": 50.0, "rcfv_locus": 0.01, "winning_model_code": "GTR+F+G4", "runner_up_model_code": "HKY", "delta_bic_vs_runner_up": 2.0, "proportional_rate_r": 1.0, "kappa_ti_tv": 2.0, "pinv": 0.0, "gamma_or_freerate_summary": "G4", "locus_ln_l": -30.0, "locus_aic": 64.0, "locus_bic": 66.0, "duration_ms": 1.0, "all_models": [] },
                { "locus_name": "FOXP2", "locus_class": "Nuclear", "alphabet_mode": "RY3", "start_col_1based": 201, "end_col_1based": 300, "length_bp": 100, "taxa_with_data": 3, "distinct_patterns": 10, "invariant_fraction": 0.5, "gc_or_purine_pct": 50.0, "rcfv_locus": 0.01, "winning_model_code": "GTR+F+G4", "runner_up_model_code": "HKY", "delta_bic_vs_runner_up": 2.0, "proportional_rate_r": 1.0, "kappa_ti_tv": 2.0, "pinv": 0.0, "gamma_or_freerate_summary": "G4", "locus_ln_l": -30.0, "locus_aic": 64.0, "locus_bic": 66.0, "duration_ms": 1.0, "all_models": [] }
            ]
        });
        fs::write(run_dir.join("trees/partitioned_modeltest_summary.json"), serde_json::to_string_pretty(&pm).unwrap()).unwrap();

        let msg = run_specimen_provenance_stage(&cfg, &run_dir).expect("run provenance");
        assert!(msg.contains("single=0, dual=1, multi=2"), "unexpected msg: {}", msg);

        let rep: SupermatrixSpecimenProvenanceReport = serde_json::from_str(
            &fs::read_to_string(run_dir.join("trees/supermatrix_specimen_provenance.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(rep.coalescent_risk_tier, "Low_DeepInterspecies");
        assert!(rep.why_it_matters_summary.contains("is standard and valid"));

        let a = rep.otus.iter().find(|o| o.tip_code == "A_T001").unwrap();
        assert_eq!(a.classification, "MultiSpecimenComposite");
        assert_eq!(a.loci[0].accession_or_source, "NC_EXPORT_001");

        let b = rep.otus.iter().find(|o| o.tip_code == "B_T003").unwrap();
        assert_eq!(b.classification, "DualCompartmentComposite");
        assert_eq!(b.distinct_source_count, 2);
        assert_eq!(b.loci[0].specimen_or_assembly_id, "The Natural History Museum, London BMNH 2005.2");
        assert_eq!(b.loci[1].specimen_or_assembly_id, "MVZ:Herp:236171");
        assert_eq!(b.loci[2].specimen_or_assembly_id, "MVZ:Herp:236171");

        let g = rep.otus.iter().find(|o| o.tip_code == "G_T008").unwrap();
        assert_eq!(g.classification, "MultiSpecimenComposite");
        assert_eq!(g.loci[0].accession_or_source, "MITO_PANEL_UNLOGGED");
        assert_eq!(g.loci[1].accession_or_source, "AWS00967.1");
        assert_eq!(g.loci[2].accession_or_source, "NUCCORE_UNLOGGED:FOXP2");

        let _ = fs::remove_dir_all(&tmp);
    }
}
