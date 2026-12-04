//! `runie-align-view` — Standalone Rust-Native Sequence Alignment Viewer & Paper Snapshot Binary
//!
//! Launches the interactive AliView-modeled desktop GUI (`runie-align-view [optional_fasta]`)
//! or executes headless pipeline/paper snapshots (`runie-align-view --input <fasta> --region 120:210 --snapshot-svg fig2.svg --snapshot-png fig2.png`).

use bio_suite::align_viewer::run_align_viewer_cli;
use bio_suite::fetch::PoliteCacheManager;
use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    let cli_override = match PoliteCacheManager::parse_cli_cache_dir_override(&args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!(
                "[runie-align-view] Argument error: {}",
                bio_suite::privacy::redact_telemetry_line(&e)
            );
            std::process::exit(2);
        }
    };
    let cache_dir = PoliteCacheManager::resolve_default_cache_dir(cli_override.as_deref());
    let cache = PoliteCacheManager::with_dir_lazy(&cache_dir);

    if let Err(e) = run_align_viewer_cli(&args, &cache) {
        eprintln!(
            "[runie-align-view] Error: {}",
            bio_suite::privacy::redact_telemetry_line(&e)
        );
        std::process::exit(1);
    }
}
