# CRV Science Labs — Engine Backlog

**Policy (`FROZEN_BINARY_JSON_ONLY`):** During **Study Mode** (Research Prompts, Lab Discoveries, and Preprints), do **not** edit `src/**/*.rs`, `Cargo.toml`, or run `cargo build`. Execute studies exclusively through the locked binary (`bin/bio-suite-supervisor.exe` verified by `bin/LOCKED_VERSION.json`) via:

```powershell
node build-tools/run-study.js benchmarks/run_scripts/<recipe>.json
```

When a study encounters a missing JSON knob, edge case, or bug, record it below instead of hot-patching Rust mid-study. Batch logged items into an explicit **Engine Release Mode** version bump (`v0.4.0` → `v0.4.1` / `v0.5.0`), test once, commit Rust changes, and promote the new binary via:

```powershell
node build-tools/run-study.js --promote-release <new-version>
```

---

## Open Items

| Date | Study / Preprint | Severity | Area | Summary & Reproduction | Target Release |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-25 | Lab-Admin Qualification (`IQ-2`) | low | `Cargo.toml` / CLI binary | `bio-suite-supervisor.exe` imports `comdlg32.dll` (standard Windows OS GUI dialog library) even in headless CLI mode because GUI & CLI share one binary (`55.9 MB`). No third-party runtime DLLs exist; optional future split could ship a smaller CLI-only binary. | v0.5.0 |

## Resolved Items

| Date | Study / Preprint | Area | Fix Summary | Resolved In |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-25 | Lab-Admin Qualification (`OQ-6C`) | `gene_clock_incongruence.rs` | Extracted `extract_gated_locus_sequences` to evaluate valid-base coverage against full `locus_width = e0 - s0` (dropping truncated rows `< 50%` such as 120-bp `F_T038`) and right-pad ragged sequences passing `>= 50%` with `'-'` to exact width `locus_width`; added unit test `test_extract_gated_locus_sequences_drops_truncated_and_pads_ragged`. | v0.4.1 |
| 2026-12-25 | Classroom Feedback (`GS-1`) | `specimen_provenance_util.rs`, `supervisor.rs`, `QUICKSTART.md` | Zero-arg `bio-suite-supervisor` prints single-binary Quickstart banner instead of launching Anopheles; added `init <dir>` starter scaffolder (`study.json`, `run_script.json`, `benchmarks/starter_design.json`, `QUICKSTART.md`) passing `strict_audit: true` out of the box; updated `--help`. | v0.5.0 |
| 2026-12-25 | Classroom Feedback (`GS-2`) | `specimen_provenance_util.rs`, `run_script.rs`, `supermatrix_audit_util.rs`, `gene_clock_incongruence.rs` | Added trailing-comma & camelCase typo JSON linters (`did you mean ...?`), unknown-locus errors listing `Available loci: [...]`, and sample Newick vs FASTA prefix diagnostics when `< 8` usable taxa match. | v0.5.0 |
| 2026-12-25 | Classroom Feedback (`GS-3`) | `specimen_provenance_util.rs`, `run_script.rs`, `supervisor_manuscript.rs` | Added `op: "specimen_provenance"` (`trees/supermatrix_specimen_provenance.json` & `.md` + auto-embedded **Supplemental Table S1B**) classifying `SingleSpecimenOrAssembly`, `DualCompartmentComposite`, and `MultiSpecimenComposite` OTUs with shallow `< 2 Ma` coalescent risk warnings & Methods disclosure. | v0.5.0 |
| 2026-12-25 | Classroom Feedback (`GS-4`) | `supervisor_figures.rs`, `gene_clock_incongruence.rs` | Fixed Fig 1 tick collision (`70 Ma66 Ma`), duplicate `Functional Signature:`, bold slot + italic binomial tips, and internal `UFBoot2` labels; added abbreviated italic binomials, widened non-clipping pills, and connected `fb.draw_line` fallback PNG on Fig 2; italic binomials + relocated `Panmictic ILS Floor` label on Fig 3; abbreviated italic binomials & tick collision guard on Fig 8. | v0.5.0 |
| 2026-12-25 | Classroom Re-Qualification (`GS-1C`, `GS-3`, Fig 8) | `run_script.rs`, `specimen_provenance_util.rs`, `gene_clock_incongruence.rs` | Resolved `audit_config` workspace root relative to `study_path` so external `init` starter folders pass `strict_audit: true`, printed issue diagnostics in `run-script`, added `"Supplemental Table S1B"` disclosure reference to elevated-risk provenance summary, and trimmed parenthetical suffixes in Fig 8 bottom legend labels. | v0.5.1 |
| 2026-12-25 | Ixodida Study (`PREPRINT-45`, Q14 Auto-Patch) | `supermatrix_audit_util.rs`, `nuclear_panel_util.rs` | Guarded single-chromosome `db=nuccore` CDS fetch against `GCF_`/`GCA_` assembly accessions (so annotated eukaryotic genomes run the `db=protein`/`biomol_mrna[PROP]` branch instead of poisoning `clean_empty`); honored `DeclarativeLocusDef.protein_entrez_query` + `[Title]` keywords and `LOC*` NCBI locus tags in `fetch_declarative_nuclear_gene_panel_with` (with `NOT` exclusion checks); broadened `fetch_missing_slot_mitogenome` to `13000:26000[SLEN]` (`>=12.5 kb`) for invertebrate mitogenomes; added unit tests. | v0.5.2 |
| 2026-12-25 | Ixodida Study (`PREPRINT-45`, Q14 Auto-Patch) | `mafft_native.rs`, `nuclear_panel_util.rs`, `supermatrix_audit_util.rs`, `genome_cds_extract_util.rs`, `runie_blastx.rs` | Fixed AT-rich mitochondrial `16S mt-rRNA` strand-polarity normalization (`normalize_strand_polarity_mafft` + strand-invariant `select_6mer_medoid` + majority-strand anchor + homopolymer-safe flip rule); added `PositivePanelCacheEnvelope` incremental declarative locus caching in `read_nuclear_panel_cache`/`write_nuclear_panel_cache` and seeded `best` from `v2` cache; added `DeclarativeLocusDef.skip_genome_cds` and `strict_max_bp` JSON knobs to avoid whole-genome downloads for Entrez-only loci and reject out-of-class paralog lengths instead of truncating; added unit tests. | v0.5.3 |
| 2026-12-25 | Ixodida Study (`PREPRINT-45`, Q14 Auto-Patch) | `seqnet/src/coding_ortholog.rs`, `supermatrix_stage4_util.rs`, `supermatrix_audit_util.rs` | Added `audit_and_mask_aligned_codon_rows` to mask isolated (`<= 25%`) hypervariable 20-codon loop windows in place while keeping strict global homology & chimera rejection; added `is_refseq_mrna_accession` guard blocking `NM_`/`XM_` protein-coding mRNAs (e.g. rRNA methyltransferases) from non-coding `univ_ssu`/`univ_lsu` rRNA partitions plus `NOT methyltransferase[Title] NOT biomol_mrna[PROP]` Entrez filters; added unit tests. | v0.5.4 |
| 2026-12-25 | Ixodida Study (`PREPRINT-45`, Q14 Auto-Patch) | `taxon_italic_util.rs`, `supervisor_manuscript.rs`, `supervisor_figures.rs`, `figure_pdb_profiles.rs`, `gene_clock_incongruence.rs` | Added universal `TaxonItalicLexicon` module (`taxon_italic_util.rs`) automatically italicizing full/abbreviated species binomials (`Rhipicephalus appendiculatus`, `R. sanguineus`), standalone genera (`Ixodes`, `Argas`-`Ixodes`), and unknown genera before `spp.`/`sp.` (keeping `spp.`/`sp.`/`-like`, higher taxonomic ranks, author initials, URLs, and accessions roman) across HTML (`<em>`), LaTeX (`\textit{}`), and SVG XML (`<tspan font-style="italic">`) outputs including tables, captions, references, and figure panels; added unit tests. | v0.5.5 |
