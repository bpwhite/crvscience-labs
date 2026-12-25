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
| _YYYY-MM-DD_ | _e.g., PREPRINT-45_ | _low / med / high_ | _e.g., run_script / figure_pdb_profiles_ | _Describe missing JSON field or engine bug._ | _v0.4.1_ |
