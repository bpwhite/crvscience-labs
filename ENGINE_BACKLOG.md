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
