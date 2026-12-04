//! `bio-suite-supervisor` — Standalone CLI & Interactive Multi-Tab GUI Binary
//!
//! Oversees autonomous multi-threaded data fetch, Super-BLAST annotation validation & self-healing
//! loop-back hygiene, full-length sequence alignment, 32-chain RuNIE factorial analysis, locked-format
//! figure generation (`.svg` + `.png` + `.pdf` modeled on Preprints 18 & 21), and arXiv LaTeX (`.tex`)
//! preprint compilation.

use bio_suite::fetch::PoliteCacheManager;
use bio_suite::supervisor::run_supervisor_cli;
use std::env;
use std::path::PathBuf;

fn cli_cache_dir_override(args: &[String]) -> Option<PathBuf> {
    for (i, a) in args.iter().enumerate() {
        if a == "--cache-dir" {
            if let Some(v) = args.get(i + 1).filter(|s| !s.is_empty() && !s.starts_with('-')) {
                return Some(PathBuf::from(v));
            }
        } else if let Some(v) = a.strip_prefix("--cache-dir=") {
            if !v.is_empty() {
                return Some(PathBuf::from(v));
            }
        }
    }
    None
}

fn main() {
    let _ = rayon::ThreadPoolBuilder::new()
        .stack_size(32 * 1024 * 1024)
        .build_global();
    let handle = std::thread::Builder::new()
        .name("supervisor-main".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let args: Vec<String> = env::args().collect();
            let quiet_banner = args
                .iter()
                .any(|a| matches!(a.as_str(), "-h" | "--help" | "-V" | "--version" | "--json"));
            let cli_override = cli_cache_dir_override(&args);
            let cache_dir = PoliteCacheManager::resolve_default_cache_dir(cli_override.as_deref());
            let cache = PoliteCacheManager::with_dir_lazy(cache_dir);
            if !quiet_banner {
                eprintln!("[bio-suite-supervisor] Mode: Dry-Lab In-Silico Comparative Genomics & Molecular Systematics (Public NCBI/PDB Records Only)");
            }

            if let Err(e) = run_supervisor_cli(&args, &cache) {
                eprintln!(
                    "[bio-suite-supervisor] Error: {}",
                    bio_suite::privacy::redact_telemetry_line(&e)
                );
                std::process::exit(1);
            }
        })
        .expect("Failed to spawn 64MB supervisor-main thread");
    if handle.join().is_err() {
        eprintln!("[bio-suite-supervisor] Fatal panic on supervisor-main thread");
        std::process::exit(1);
    }
}
