# CRV Science Labs — `bio-suite-supervisor` Quickstart

## 1. Which Binary Do I Start With?

Always start with **`bio-suite-supervisor.exe`** — the single all-in-one engine for pre-flight audits, sequence QC, specimen provenance tracking, per-gene relaxed clocks, publication figures, and manuscript export.

- **`bio-suite-supervisor.exe`**: Use this for all studies (`init`, `audit`, `run-script`, `run`, `figures`, `gui`).
- **`bio-suite.exe`**: Low-level standalone bioinformatics tools (only needed for one-off utilities).
- **`runie-align-view.exe`**: Standalone alignment viewer (optional).

> **No recompilation needed.** Treat the locked `bio-suite-supervisor.exe` as fixed scientific software (like IQ-TREE 2 or BEAST 2) and configure every study purely through JSON.

---

## 2. Three-Step Starter Workflow

```powershell
# 1. Scaffold a valid starter study folder (creates study.json, run_script.json, benchmarks/)
.\bin\bio-suite-supervisor.exe init my-study

# 2. Validate your config and run the JSON recipe
.\bin\bio-suite-supervisor.exe run-script my-study\run_script.json

# 3. View all commands and flags
.\bin\bio-suite-supervisor.exe --help
```

*(Inside the `CRVScience-web` workspace, prefer `node build-tools/run-study.js <recipe.json>` to automatically enforce the SHA-256 binary lock and clean Rust source tree.)*

---

## 3. Input Formatting Rules (Avoid 90% of User Errors)

### A. Supermatrix FASTA Headers & Newick Tip Labels
The **ID before the first `|`** in every FASTA header must match the **exact leaf label** in your Newick tree:

```text
>G_T047|Tursiops truncatus|Delphinidae|SLC26A5=XM_033850121.1;COX1=NC_012059.1
```

Matching Newick tree leaf label: `G_T047`

### B. Multi-Specimen Composite OTUs & Why They Matter
Append optional `key=value` provenance tags in the 4th `|`-delimited header field (`LOCUS=ACCESSION`, `voucher=...`, `biosample=...`, or `assembly=GCA_...`) and enable `"op": "specimen_provenance"` in `run_script.json`:

- **Deep interspecies studies (>= 2 Ma):** Combining a mitogenome and nuclear exons from different conspecific individuals/assemblies is generally safe because within-species coalescent variance is small relative to deep divergence times.
- **Shallow divergences (< 2 Ma) or intraspecific datasets:** Concatenating unlinked loci from different individuals creates artificial *chimeric* genotypes, distorting branch lengths, `RCFV`, and `ABBA-BABA` *D*-statistics. Always disclose composite OTUs (**Supplemental Table S1B**) and cross-check with **Quartet MSC (`Figure 3`)** and **per-gene clocks (`Figure 8`)**.
