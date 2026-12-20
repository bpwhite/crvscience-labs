//! Tier 1: Polite Data Acquisition & Content-Addressable Local Cache (`bio-suite fetch`)
//!
//! **Superseded for new pipelines.** Stage-1 data acquisition for RuNIE pipelines is
//! `bio-suite-seqnet` (workspace crate `seqnet/`, wired in by `seqnet_runie.rs` /
//! `bio-suite seqnet-runie`): query-driven Entrez discovery, SQLite cache with `mdat` delta
//! sync, sequence QC with a quarantine ledger, and species-OTU assembly. `PoliteCacheManager`
//! and the hard-coded accession lists built on it stay only so existing studies and published
//! lab reports remain reproducible; do not use them in new pipelines. `FastaRecord` remains
//! the shared sequence record type.
//!
//! Enforces strict NCBI E-utilities / Datasets rate-limiting (<= 2.5 req/s without key)
//! and SHA-256 content-addressable local disk caching so repeated pipelines never
//! re-hit NCBI servers unnecessarily.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Write a text payload atomically via a unique sibling temp file and rename so concurrent
/// readers or interrupted runs never observe truncated cache or CLI report artifacts.
pub fn write_file_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let base_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("cache_entry");
    let tmp_path = path.with_file_name(format!(
        ".{}.tmp.{}.{}",
        base_name,
        std::process::id(),
        seq
    ));
    fs::write(&tmp_path, contents)?;
    match fs::rename(&tmp_path, path) {
        Ok(()) => Ok(()),
        Err(first_err) => {
            if path.exists() {
                let _ = fs::remove_file(path);
                match fs::rename(&tmp_path, path) {
                    Ok(()) => return Ok(()),
                    Err(retry_err) => {
                        let _ = fs::remove_file(&tmp_path);
                        return Err(retry_err);
                    }
                }
            }
            let _ = fs::remove_file(&tmp_path);
            Err(first_err)
        }
    }
}

/// Returns true for transient HTTP status codes (408 timeout, 429 rate-limit, 5xx server errors)
/// that warrant exponential-backoff retry against NCBI E-utilities.
pub(crate) fn is_retryable_http_status(code: u16) -> bool {
    matches!(code, 408 | 429) || code >= 500
}

/// Parse an integer-seconds HTTP `Retry-After` header (clamped to `[1, 15]` seconds so polite
/// clients respect NCBI rate-limit backoff without hanging indefinitely).
pub(crate) fn parse_retry_after_secs(header: Option<&str>) -> Option<u64> {
    let raw = header?.trim();
    if raw.is_empty() {
        return None;
    }
    let secs = raw.parse::<u64>().ok()?;
    Some(secs.clamp(1, 15))
}

/// Compute the backoff delay before retry `attempt` (`attempt >= 1`), honoring an HTTP
/// `Retry-After` header when present and falling back to capped exponential backoff (`1500 ms`, `3000 ms`, ...).
pub(crate) fn retry_delay_for_attempt(attempt: u32, retry_after_header: Option<&str>) -> Duration {
    let base_ms = 750u64.saturating_mul(1u64 << attempt.min(4));
    let header_ms = parse_retry_after_secs(retry_after_header)
        .map(|s| s.saturating_mul(1000))
        .unwrap_or(0);
    Duration::from_millis(base_ms.max(header_ms))
}

/// Resolve the polite NCBI Entrez `email=` parameter from an optional `NCBI_EMAIL` override,
/// rejecting whitespace or URL query/fragment injection characters and falling back to the
/// canonical CRV Science Labs contact address.
pub(crate) fn resolve_ncbi_contact_email(env_override: Option<&str>) -> String {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        let valid = !trimmed.is_empty()
            && !trimmed.chars().any(|c| {
                c.is_whitespace() || matches!(c, '&' | '?' | '#' | '/' | '\\' | '"' | '\'')
            })
            && trimmed
                .split_once('@')
                .is_some_and(|(local, domain)| !local.is_empty() && domain.contains('.'));
        if valid {
            return trimmed.to_string();
        }
    }
    "labs@crvscience.com".to_string()
}

/// Resolve an optional `NCBI_API_KEY` environment override, trimming surrounding whitespace
/// and rejecting malformed keys containing whitespace, quotes, or URL query/fragment delimiters
/// so accidental `.env` formatting artifacts never corrupt Entrez URLs.
pub(crate) fn resolve_ncbi_api_key(env_override: Option<&str>) -> Option<String> {
    let trimmed = env_override?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let valid = trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    valid.then(|| trimmed.to_string())
}

/// Build the canonical cache key string from a validated accession and optional 1-based slice.
pub(crate) fn canonical_accession_spec(
    acc: &str,
    seq_start: Option<usize>,
    seq_stop: Option<usize>,
) -> String {
    match (seq_start, seq_stop) {
        (Some(s), Some(e)) => format!("{}:{}-{}", acc, s, e),
        _ => acc.to_string(),
    }
}

const NCBI_EUTILS_BASE: &str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils";
const MIN_REQUEST_INTERVAL_MS: u64 = 400; // <= 2.5 req/sec polite limit (NCBI limit is 3 req/sec without key)
const MIN_REQUEST_INTERVAL_WITH_KEY_MS: u64 = 125; // <= 8 req/sec polite limit (NCBI limit is 10 req/sec with key)

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastaRecord {
    pub id: String,
    pub accession: String,
    pub taxon: String,
    pub common_name: String,
    pub family: String,
    pub gene: String,
    pub description: String,
    pub sequence: String,
    pub cached_from_disk: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenomicAnnotation {
    pub feature_id: String,
    pub feature_type: String, // "CDS", "gene", "repeat_region", "regulatory"
    pub symbol: String,
    pub start: usize,
    pub end: usize,
    pub strand: char,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoiSpecimenTarget {
    pub accession: &'static str,
    pub taxon: &'static str,
    pub common_name: &'static str,
    pub family: &'static str,
}

/// Curated 16-specimen NCBI RefSeq / GenBank Cytochrome c Oxidase Subunit I (COX1 / COI)
/// barcode reference panel across 4 Carnivora families (Ursidae, Felidae, Canidae, Mustelidae),
/// including multiple intraspecific pairs (Ursus arctos, Ursus maritimus, Ursus americanus,
/// Panthera tigris, Canis lupus) to rigorously test the Automatic Barcode Gap Discovery (ABGD)
/// threshold and phylogenetic clade resolution.
pub const CARNIVORA_COI_PANEL: &[CoiSpecimenTarget] = &[
    // Family Ursidae (Bears — 7 specimens across 4 species)
    CoiSpecimenTarget {
        accession: "NC_003427.1:6484-8028",
        taxon: "Ursus arctos",
        common_name: "Brown bear (Eurasian RefSeq)",
        family: "Ursidae",
    },
    CoiSpecimenTarget {
        accession: "AP012578.1:6392-7936",
        taxon: "Ursus arctos",
        common_name: "Brown bear (Hokkaido isolate)",
        family: "Ursidae",
    },
    CoiSpecimenTarget {
        accession: "NC_003428.1:6479-8023",
        taxon: "Ursus maritimus",
        common_name: "Polar bear (RefSeq)",
        family: "Ursidae",
    },
    CoiSpecimenTarget {
        accession: "GU573490.1:6272-7816",
        taxon: "Ursus maritimus",
        common_name: "Polar bear (Isolate 495)",
        family: "Ursidae",
    },
    CoiSpecimenTarget {
        accession: "NC_003426.1:6291-7835",
        taxon: "Ursus americanus",
        common_name: "American black bear (RefSeq)",
        family: "Ursidae",
    },
    CoiSpecimenTarget {
        accession: "JX196366.1:5883-7427",
        taxon: "Ursus americanus",
        common_name: "American black bear (Isolate BLK014)",
        family: "Ursidae",
    },
    CoiSpecimenTarget {
        accession: "NC_009971.1:6243-7787",
        taxon: "Ursus thibetanus",
        common_name: "Asian black bear (RefSeq)",
        family: "Ursidae",
    },
    // Family Felidae (Cats — 4 specimens across 3 species)
    CoiSpecimenTarget {
        accession: "NC_010642.1:6280-7824",
        taxon: "Panthera tigris",
        common_name: "Tiger (RefSeq)",
        family: "Felidae",
    },
    CoiSpecimenTarget {
        accession: "EF551003.1:6280-7824",
        taxon: "Panthera tigris",
        common_name: "Amur tiger (Isolate)",
        family: "Felidae",
    },
    CoiSpecimenTarget {
        accession: "NC_010641.1:6305-7849",
        taxon: "Panthera pardus",
        common_name: "Leopard (RefSeq)",
        family: "Felidae",
    },
    CoiSpecimenTarget {
        accession: "NC_001700.1:6216-7760",
        taxon: "Felis catus",
        common_name: "Domestic cat (RefSeq)",
        family: "Felidae",
    },
    // Family Canidae (Canids — 3 specimens across 2 species)
    CoiSpecimenTarget {
        accession: "NC_008092.1:5350-6894",
        taxon: "Canis lupus",
        common_name: "Gray wolf (RefSeq)",
        family: "Canidae",
    },
    CoiSpecimenTarget {
        accession: "NC_002008.4:5349-6893",
        taxon: "Canis lupus familiaris",
        common_name: "Domestic dog (RefSeq)",
        family: "Canidae",
    },
    CoiSpecimenTarget {
        accession: "NC_008434.1:5350-6894",
        taxon: "Vulpes vulpes",
        common_name: "Red fox (RefSeq)",
        family: "Canidae",
    },
    // Family Mustelidae (Mustelids — 2 specimens across 2 species)
    CoiSpecimenTarget {
        accession: "NC_009677.1:5339-6883",
        taxon: "Meles anakuma",
        common_name: "Japanese badger (RefSeq)",
        family: "Mustelidae",
    },
    CoiSpecimenTarget {
        accession: "NC_020638.1:5343-6887",
        taxon: "Mustela putorius",
        common_name: "European polecat (RefSeq)",
        family: "Mustelidae",
    },
];

pub struct PoliteCacheManager {
    pub cache_dir: PathBuf,
}

impl PoliteCacheManager {
    pub fn new(cache_dir: impl AsRef<Path>) -> Self {
        let dir = cache_dir.as_ref().to_path_buf();
        let _ = fs::create_dir_all(&dir);
        Self { cache_dir: dir }
    }

    /// Construct a cache manager without eagerly creating `cache_dir` on disk (useful for
    /// `--help`, `--version`, and read-only subcommands); directory creation happens on write.
    pub fn with_dir_lazy(cache_dir: impl AsRef<Path>) -> Self {
        Self {
            cache_dir: cache_dir.as_ref().to_path_buf(),
        }
    }

    /// Parse a `--cache-dir <dir>` or `--cache-dir=<dir>` CLI override shared across `bio-suite`,
    /// `bio-suite-supervisor`, and `runie-align-view`. Stops at `--`, validates every occurrence,
    /// honors last-wins CLI precedence when specified more than once, and returns `Err` when the
    /// flag is present without a value (or immediately followed by another option).
    pub fn parse_cli_cache_dir_override(args: &[String]) -> Result<Option<PathBuf>, String> {
        let mut selected: Option<PathBuf> = None;
        let mut i = 0usize;
        while i < args.len() {
            let a = args[i].as_str();
            if a == "--" {
                break;
            }
            if a == "--cache-dir" {
                match args.get(i + 1) {
                    Some(v) if !v.is_empty() && !v.starts_with('-') => {
                        selected = Some(PathBuf::from(v));
                        i += 2;
                        continue;
                    }
                    _ => {
                        return Err("Option '--cache-dir' requires a directory path".to_string());
                    }
                }
            }
            if let Some(v) = a.strip_prefix("--cache-dir=") {
                if v.is_empty() {
                    return Err("Option '--cache-dir' requires a non-empty directory path".to_string());
                }
                selected = Some(PathBuf::from(v));
            }
            i += 1;
        }
        Ok(selected)
    }

    /// Resolve the canonical cache directory path following the shared CLI precedence:
    /// explicit `--cache-dir` override > non-empty `BIO_SUITE_CACHE_DIR` env var >
    /// `crvscience-labs/cache` (when invoked from the workspace root) > `cache`.
    pub fn resolve_default_cache_dir(cli_override: Option<&Path>) -> PathBuf {
        if let Some(dir) = cli_override {
            if !dir.as_os_str().is_empty() {
                return dir.to_path_buf();
            }
        }
        if let Ok(env_dir) = std::env::var("BIO_SUITE_CACHE_DIR") {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        let ws_cache = Path::new("crvscience-labs").join("cache");
        if ws_cache.exists() || Path::new("crvscience-labs").join("Cargo.toml").exists() {
            ws_cache
        } else {
            PathBuf::from("cache")
        }
    }

    /// Resolve the canonical `crvscience-labs/cache` directory whether invoked from workspace root or `crvscience-labs/`.
    pub fn default_workspace_cache() -> Self {
        Self::new(Self::resolve_default_cache_dir(None))
    }

    fn cache_key_path(&self, key: &str, ext: &str) -> PathBuf {
        let mut hasher = Sha256::new();
        hasher.update(key.as_bytes());
        let hash_hex = format!("{:x}", hasher.finalize());
        let safe_prefix: String = key
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .take(36)
            .collect();
        self.cache_dir
            .join(format!("{}_{}.{}", safe_prefix, &hash_hex[..12], ext))
    }

    /// Enforce polite NCBI rate limiting across processes using a timestamp lockfile.
    fn wait_for_polite_slot(&self, has_api_key: bool) {
        let min_interval = if has_api_key {
            MIN_REQUEST_INTERVAL_WITH_KEY_MS
        } else {
            MIN_REQUEST_INTERVAL_MS
        };
        let lock_path = self.cache_dir.join(".ncbi_rate_limit.stamp");
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        if let Ok(contents) = fs::read_to_string(&lock_path) {
            if let Ok(last_ms) = contents.trim().parse::<u64>() {
                let elapsed = now_ms.saturating_sub(last_ms);
                if elapsed < min_interval {
                    thread::sleep(Duration::from_millis(min_interval - elapsed));
                }
            }
        }

        let updated_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        let _ = write_file_atomic(&lock_path, &updated_ms.to_string());
    }

    /// Fetch a nucleotide slice from NCBI Entrez `efetch.fcgi` with cache-first lookup.
    pub fn fetch_ncbi_fasta_slice(
        &self,
        accession_spec: &str,
        taxon: &str,
        common_name: &str,
        family: &str,
        gene: &str,
    ) -> Result<FastaRecord, String> {
        // Parse & validate "ACCESSION:START-STOP" or plain "ACCESSION" before touching disk or network.
        let (acc, seq_start, seq_stop) = parse_accession_spec(accession_spec)?;
        let canonical_spec = canonical_accession_spec(acc, seq_start, seq_stop);
        let min_expected_len = match (seq_start, seq_stop) {
            (Some(s), Some(e)) => e.saturating_sub(s).saturating_add(1).min(100),
            _ => 100,
        };

        let cache_file = self.cache_key_path(&canonical_spec, "fasta");
        if cache_file.exists() {
            if let Ok(raw) = fs::read_to_string(&cache_file) {
                if let Some((desc, seq)) = parse_single_fasta(&raw) {
                    if !seq.is_empty() {
                        return Ok(FastaRecord {
                            id: canonical_spec.clone(),
                            accession: canonical_spec,
                            taxon: taxon.to_string(),
                            common_name: common_name.to_string(),
                            family: family.to_string(),
                            gene: gene.to_string(),
                            description: desc,
                            sequence: seq,
                            cached_from_disk: true,
                        });
                    }
                }
            }
        }

        let ncbi_api_key_env = std::env::var("NCBI_API_KEY").ok();
        let ncbi_api_key = resolve_ncbi_api_key(ncbi_api_key_env.as_deref());
        self.wait_for_polite_slot(ncbi_api_key.is_some());

        let ncbi_email_env = std::env::var("NCBI_EMAIL").ok();
        let ncbi_email = resolve_ncbi_contact_email(ncbi_email_env.as_deref());
        let mut url = format!(
            "{}/efetch.fcgi?db=nuccore&id={}&rettype=fasta&retmode=text&tool=crvscience_bio_suite&email={}",
            NCBI_EUTILS_BASE, acc, ncbi_email
        );
        if let (Some(s), Some(e)) = (seq_start, seq_stop) {
            url.push_str(&format!("&seq_start={}&seq_stop={}", s, e));
        }
        if let Some(ref key) = ncbi_api_key {
            url.push_str(&format!("&api_key={}", key));
        }

        // Retry with exponential backoff (honoring Retry-After) on transient 408/429/5xx or transport errors; fail fast on 4xx.
        let mut last_err = String::new();
        let mut pending_retry_after: Option<String> = None;
        for attempt in 0u32..3 {
            if attempt > 0 {
                let delay = retry_delay_for_attempt(attempt, pending_retry_after.as_deref());
                pending_retry_after = None;
                thread::sleep(delay);
            }
            match ureq::get(&url)
                .set(
                    "User-Agent",
                    concat!(
                        "crvscience-bio-suite/",
                        env!("CARGO_PKG_VERSION"),
                        " (+https://crvscience.com/labs; GPL-3.0)"
                    ),
                )
                .timeout(Duration::from_secs(20))
                .call()
            {
                Ok(resp) => match resp.into_string() {
                    Ok(body) => {
                        if let Some((desc, seq)) = parse_single_fasta(&body) {
                            if seq.len() >= min_expected_len {
                                let _ = write_file_atomic(&cache_file, &body);
                                return Ok(FastaRecord {
                                    id: canonical_spec.clone(),
                                    accession: canonical_spec,
                                    taxon: taxon.to_string(),
                                    common_name: common_name.to_string(),
                                    family: family.to_string(),
                                    gene: gene.to_string(),
                                    description: desc,
                                    sequence: seq,
                                    cached_from_disk: false,
                                });
                            }
                        }
                        last_err = format!("Empty or invalid FASTA body for {}", canonical_spec);
                    }
                    Err(e) => {
                        last_err = format_sanitized_fetch_error(&canonical_spec, &e.to_string());
                    }
                },
                Err(ureq::Error::Status(code, resp)) => {
                    pending_retry_after = resp.header("Retry-After").map(|s| s.to_string());
                    let detail = format!("status code {} ({})", code, resp.status_text());
                    last_err = format_sanitized_fetch_error(&canonical_spec, &detail);
                    if !is_retryable_http_status(code) {
                        break;
                    }
                }
                Err(e) => {
                    last_err = format_sanitized_fetch_error(&canonical_spec, &e.to_string());
                }
            }
        }

        Err(last_err)
    }

    /// Fetch the entire Carnivora COI Barcode panel (cache-first, polite NCBI fallback).
    pub fn fetch_carnivora_coi_panel(&self) -> Result<Vec<FastaRecord>, String> {
        let mut records = Vec::with_capacity(CARNIVORA_COI_PANEL.len());
        for item in CARNIVORA_COI_PANEL {
            let rec = self.fetch_ncbi_fasta_slice(
                item.accession,
                item.taxon,
                item.common_name,
                item.family,
                "COX1",
            )?;
            records.push(rec);
        }
        Ok(records)
    }

    /// Fetch Human Chromosome 1 Section A (GRCh38 NC_000001.11:1000000-1060000, 60 kb Telomeric/Subtelomeric 1p36.33 locus)
    /// along with curated RefSeq gene/repeat annotations for that locus.
    pub fn fetch_human_chr1_section_a(&self) -> Result<(FastaRecord, Vec<GenomicAnnotation>), String> {
        let rec = self.fetch_ncbi_fasta_slice(
            "NC_000001.11:1000001-1060000",
            "Homo sapiens",
            "Human GRCh38 chr1p36.33 Section A (1.00–1.06 Mb)",
            "Hominidae",
            "CHR1_1P36_33_SEC_A",
        )?;

        // Curated GRCh38.p14 RefSeq & RepeatMasker/Dfam annotations within NC_000001.11:1,000,001..1,060,000 (relative 0..60,000 bp)
        let annotations = vec![
            GenomicAnnotation {
                feature_id: "GENE_HES4".to_string(),
                feature_type: "CDS".to_string(),
                symbol: "HES4".to_string(),
                start: 1100,
                end: 2350,
                strand: '-',
                description: "hes family bHLH transcription factor 4 (CpG-dense Notch target)".to_string(),
            },
            GenomicAnnotation {
                feature_id: "GENE_ISG15".to_string(),
                feature_type: "CDS".to_string(),
                symbol: "ISG15".to_string(),
                start: 13400,
                end: 14550,
                strand: '+',
                description: "ISG15 ubiquitin-like modifier (interferon-stimulated innate immune effector)".to_string(),
            },
            GenomicAnnotation {
                feature_id: "REPEAT_VNTR_1P36".to_string(),
                feature_type: "repeat_region".to_string(),
                symbol: "VNTR-1p36-Subtelomeric".to_string(),
                start: 19500,
                end: 24800,
                strand: '+',
                description: "GC-rich subtelomeric tandem repeat array and G-quadruplex cluster".to_string(),
            },
            GenomicAnnotation {
                feature_id: "GENE_AGRN_N".to_string(),
                feature_type: "CDS".to_string(),
                symbol: "AGRN (5' exons 1-8)".to_string(),
                start: 20100,
                end: 36500,
                strand: '+',
                description: "Agrin neuromuscular junction proteoglycan (exons 1-8 overlapping GC-rich VNTR)".to_string(),
            },
            GenomicAnnotation {
                feature_id: "GENE_AGRN_C".to_string(),
                feature_type: "CDS".to_string(),
                symbol: "AGRN (3' exons 9-36)".to_string(),
                start: 36501,
                end: 56100,
                strand: '+',
                description: "Agrin laminin-G and EGF-like catalytic C-terminal domains".to_string(),
            },
        ];

        Ok((rec, annotations))
    }
}

pub fn parse_single_fasta(raw: &str) -> Option<(String, String)> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut header = String::new();
    let mut seq = String::with_capacity(raw.len());
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('>') {
            if header.is_empty() {
                header = rest.trim().to_string();
            } else {
                break; // only take first record
            }
        } else {
            for ch in trimmed.chars() {
                let up = ch.to_ascii_uppercase();
                if matches!(up, 'A' | 'C' | 'G' | 'T') {
                    seq.push(up);
                } else if up.is_ascii_alphabetic() {
                    seq.push('N'); // Preserve IUPAC degenerate bases in-frame without frameshifting
                }
            }
        }
    }
    if seq.is_empty() {
        None
    } else {
        Some((header, seq))
    }
}

/// Sequence character normalization mode for shared multi-FASTA parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastaSeqMode {
    /// Keep each trimmed non-empty sequence line verbatim (case and gap/symbol characters preserved).
    RawTrimmed,
    /// Uppercase each trimmed sequence line while preserving non-whitespace symbols.
    UppercaseTrimmed,
    /// Strip embedded whitespace inside sequence lines and convert characters to ASCII uppercase.
    UppercaseNonWhitespace,
    /// Retain only ASCII alphabetic characters and `-` gaps, converted to ASCII uppercase.
    UppercaseAlphaGap,
    /// Retain only ASCII alphabetic characters, converted to ASCII uppercase.
    UppercaseAlphaOnly,
}

/// Parses a single-record (or last-header concatenated) cached FASTA slice without altering sequence characters.
pub fn parse_single_fasta_raw(raw: &str) -> Option<(String, String)> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut desc = String::new();
    let mut seq = String::new();
    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix('>') {
            desc = rest.to_string();
        } else if !t.is_empty() {
            seq.push_str(t);
        }
    }
    if seq.is_empty() {
        None
    } else {
        Some((desc, seq))
    }
}

/// Parses a multi-FASTA buffer into `(record_id, sequence)` pairs using the requested normalization mode.
///
/// `record_id` extracts the first whitespace-delimited token after `>` (falling back to `default_id`).
pub fn parse_multi_fasta_pairs(
    raw: &str,
    default_id: &str,
    mode: FastaSeqMode,
) -> Vec<(String, String)> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut out = Vec::new();
    let mut in_record = false;
    let mut cur_id = String::new();
    let mut cur_seq = String::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(rest) = t.strip_prefix('>') {
            if in_record && (!cur_id.is_empty() || !cur_seq.is_empty()) {
                out.push((std::mem::take(&mut cur_id), std::mem::take(&mut cur_seq)));
            }
            in_record = true;
            cur_id = rest.split_whitespace().next().unwrap_or(default_id).to_string();
            cur_seq.clear();
        } else {
            match mode {
                FastaSeqMode::RawTrimmed => cur_seq.push_str(t),
                FastaSeqMode::UppercaseTrimmed => {
                    for ch in t.chars() {
                        cur_seq.push(ch.to_ascii_uppercase());
                    }
                }
                FastaSeqMode::UppercaseNonWhitespace => {
                    for ch in t.chars() {
                        if !ch.is_whitespace() {
                            cur_seq.push(ch.to_ascii_uppercase());
                        }
                    }
                }
                FastaSeqMode::UppercaseAlphaGap => {
                    for b in t.bytes() {
                        let u = b.to_ascii_uppercase();
                        if u.is_ascii_alphabetic() || u == b'-' {
                            cur_seq.push(u as char);
                        }
                    }
                }
                FastaSeqMode::UppercaseAlphaOnly => {
                    for b in t.bytes() {
                        let u = b.to_ascii_uppercase();
                        if u.is_ascii_alphabetic() {
                            cur_seq.push(u as char);
                        }
                    }
                }
            }
        }
    }
    if in_record && (!cur_id.is_empty() || !cur_seq.is_empty()) {
        out.push((cur_id, cur_seq));
    }
    out
}

/// Parse and validate an NCBI accession specification (`"ACCESSION"` or `"ACCESSION:START-STOP"`).
///
/// Rejects empty accessions, embedded whitespace, and malformed/inverted 1-based slice ranges so
/// a range typo never silently falls back to downloading an entire chromosome.
pub fn parse_accession_spec(spec: &str) -> Result<(&str, Option<usize>, Option<usize>), String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("NCBI accession specification must not be empty".to_string());
    }
    let (acc, range_opt) = match trimmed.split_once(':') {
        Some((a, range)) => (a.trim(), Some(range.trim())),
        None => (trimmed, None),
    };
    if acc.is_empty()
        || !acc.as_bytes()[0].is_ascii_alphanumeric()
        || acc.contains("..")
        || !acc
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
    {
        return Err(format!(
            "Invalid NCBI accession '{}': expected non-empty [A-Za-z0-9][A-Za-z0-9._-]* token without whitespace or query characters",
            spec
        ));
    }
    match range_opt {
        None => Ok((acc, None, None)),
        Some(range) => {
            let (s_raw, e_raw) = range.split_once('-').ok_or_else(|| {
                format!(
                    "Invalid coordinate slice '{}' in '{}': expected START-STOP (1-based)",
                    range, spec
                )
            })?;
            let start = s_raw.trim().parse::<usize>().map_err(|_| {
                format!(
                    "Invalid slice start '{}' in '{}': expected positive 1-based integer",
                    s_raw.trim(),
                    spec
                )
            })?;
            let stop = e_raw.trim().parse::<usize>().map_err(|_| {
                format!(
                    "Invalid slice stop '{}' in '{}': expected positive 1-based integer",
                    e_raw.trim(),
                    spec
                )
            })?;
            if start == 0 || stop < start {
                return Err(format!(
                    "Invalid coordinate slice {}-{} in '{}': require 1 <= start <= stop",
                    start, stop, spec
                ));
            }
            Ok((acc, Some(start), Some(stop)))
        }
    }
}

/// Reads a multi-FASTA file into `(record_id, sequence)` pairs without panicking, redacting
/// any local paths or credentials in I/O error messages.
pub fn try_read_multi_fasta_pairs(
    path: impl AsRef<Path>,
    default_id: &str,
    mode: FastaSeqMode,
) -> Result<Vec<(String, String)>, String> {
    let p = path.as_ref();
    let content = fs::read_to_string(p).map_err(|e| {
        format!(
            "Failed reading FASTA {}: {}",
            crate::privacy::redact_local_paths(&p.to_string_lossy()),
            crate::privacy::redact_telemetry_line(&e.to_string())
        )
    })?;
    Ok(parse_multi_fasta_pairs(&content, default_id, mode))
}

/// Reads an aligned or unaligned multi-FASTA file keeping uppercase letters and `-` gap characters.
///
/// Panics with redacted path context if the file cannot be read, matching the standalone audit contract.
pub fn read_multi_fasta_alpha_gap(path: impl AsRef<Path>) -> Vec<(String, String)> {
    try_read_multi_fasta_pairs(path, "SEQ", FastaSeqMode::UppercaseAlphaGap)
        .unwrap_or_else(|err| panic!("{}", err))
}

/// Reads a multi-FASTA file gracefully (returning empty on I/O error), uppercasing and stripping whitespace.
pub fn read_multi_fasta_lossy_upper(path: impl AsRef<Path>) -> Vec<(String, String)> {
    let raw = fs::read_to_string(path.as_ref()).unwrap_or_default();
    parse_multi_fasta_pairs(&raw, "", FastaSeqMode::UppercaseNonWhitespace)
}

/// Reads a multi-FASTA file into [`FastaRecord`] values using raw trimmed sequence lines.
pub fn load_fasta_records_raw(path: impl AsRef<Path>, family: &str, gene: &str) -> Vec<FastaRecord> {
    try_read_multi_fasta_pairs(path, "UNKNOWN", FastaSeqMode::RawTrimmed)
        .unwrap_or_else(|err| panic!("{}", err))
        .into_iter()
        .map(|(id, sequence)| FastaRecord {
            id: id.clone(),
            accession: id.clone(),
            taxon: id.clone(),
            common_name: id.clone(),
            family: family.to_string(),
            gene: gene.to_string(),
            description: id,
            sequence,
            cached_from_disk: true,
        })
        .collect()
}

/// Format an NCBI/HTTP fetch error with URL query credentials and local filesystem paths redacted.
pub fn format_sanitized_fetch_error(accession_spec: &str, err_msg: &str) -> String {
    format!(
        "HTTP error fetching {}: {}",
        accession_spec,
        crate::privacy::redact_telemetry_line(err_msg)
    )
}

#[cfg(test)]
mod fasta_parser_tests {
    use super::*;

    #[test]
    fn sanitizes_fetch_http_errors() {
        let msg = format_sanitized_fetch_error(
            "NC_003427.1:6484-8028",
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_003427.1&email=labs@crvscience.com&api_key=SECRET: status code 429",
        );
        assert!(msg.contains("efetch.fcgi?...[query-redacted]: status code 429"));
        assert!(!msg.contains("SECRET"));
        assert!(!msg.contains("labs@crvscience.com"));
    }

    #[test]
    fn parses_single_and_raw_fasta() {
        let raw = ">NC_001234.1 Example taxon\nacgt ry\n>SECOND\ntttt\n";
        assert_eq!(
            parse_single_fasta(raw),
            Some(("NC_001234.1 Example taxon".to_string(), "ACGTNN".to_string()))
        );
        let single_cached = ">hdr one\nacgt\n>hdr two\nTGCA\n";
        assert_eq!(
            parse_single_fasta_raw(single_cached),
            Some(("hdr two".to_string(), "acgtTGCA".to_string()))
        );
        assert_eq!(parse_single_fasta_raw(">empty_only\n"), None);
    }

    #[test]
    fn parses_multi_fasta_all_modes() {
        let fasta = ">T001 first taxon\nacgt-?\n  tg ca \n>T002\nGgAa\n";
        assert_eq!(
            parse_multi_fasta_pairs(fasta, "SEQ", FastaSeqMode::RawTrimmed),
            vec![
                ("T001".to_string(), "acgt-?tg ca".to_string()),
                ("T002".to_string(), "GgAa".to_string()),
            ]
        );
        assert_eq!(
            parse_multi_fasta_pairs(fasta, "SEQ", FastaSeqMode::UppercaseTrimmed),
            vec![
                ("T001".to_string(), "ACGT-?TG CA".to_string()),
                ("T002".to_string(), "GGAA".to_string()),
            ]
        );
        assert_eq!(
            parse_multi_fasta_pairs(fasta, "SEQ", FastaSeqMode::UppercaseNonWhitespace),
            vec![
                ("T001".to_string(), "ACGT-?TGCA".to_string()),
                ("T002".to_string(), "GGAA".to_string()),
            ]
        );
        assert_eq!(
            parse_multi_fasta_pairs(fasta, "SEQ", FastaSeqMode::UppercaseAlphaGap),
            vec![
                ("T001".to_string(), "ACGT-TGCA".to_string()),
                ("T002".to_string(), "GGAA".to_string()),
            ]
        );
        assert_eq!(
            parse_multi_fasta_pairs(fasta, "SEQ", FastaSeqMode::UppercaseAlphaOnly),
            vec![
                ("T001".to_string(), "ACGTTGCA".to_string()),
                ("T002".to_string(), "GGAA".to_string()),
            ]
        );
    }

    #[test]
    fn strips_leading_utf8_bom_across_fasta_parsers() {
        let bom_single = "\u{feff}>NC_001234.1 Windows BOM header\nacgt\n";
        assert_eq!(
            parse_single_fasta(bom_single),
            Some(("NC_001234.1 Windows BOM header".to_string(), "ACGT".to_string()))
        );
        assert_eq!(
            parse_single_fasta_raw(bom_single),
            Some(("NC_001234.1 Windows BOM header".to_string(), "acgt".to_string()))
        );
        let bom_multi = "\u{feff}>T001 first\nac-gt\n>T002 second\nTGCA\n";
        assert_eq!(
            parse_multi_fasta_pairs(bom_multi, "SEQ", FastaSeqMode::UppercaseAlphaGap),
            vec![
                ("T001".to_string(), "AC-GT".to_string()),
                ("T002".to_string(), "TGCA".to_string()),
            ]
        );
    }

    #[test]
    fn validates_accession_specs_and_rejects_malformed_slices() {
        assert_eq!(
            parse_accession_spec("NC_003427.1"),
            Ok(("NC_003427.1", None, None))
        );
        assert_eq!(
            parse_accession_spec("NC_003427.1:6484-8028"),
            Ok(("NC_003427.1", Some(6484), Some(8028)))
        );
        assert!(parse_accession_spec("").is_err());
        assert!(parse_accession_spec("NC_003427.1 extra").is_err());
        assert!(parse_accession_spec("NC_003427.1:6484..8028").is_err());
        assert!(parse_accession_spec("NC_003427.1:8028-6484").is_err());
        assert!(parse_accession_spec("NC_003427.1:0-100").is_err());
        assert!(parse_accession_spec("NC_003427.1:abc-8028").is_err());
        assert!(parse_accession_spec("NC_003427.1&api_key=leak").is_err());
        assert!(parse_accession_spec("../NC_003427.1").is_err());
        assert!(parse_accession_spec("-NC_003427.1").is_err());
        assert_eq!(
            canonical_accession_spec("NC_003427.1", Some(6484), Some(8028)),
            "NC_003427.1:6484-8028"
        );
        assert_eq!(
            canonical_accession_spec("NC_003427.1", None, None),
            "NC_003427.1"
        );
    }

    #[test]
    fn parses_cli_cache_dir_override_and_honors_retry_after_header() {
        let sv = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| (*s).to_string()).collect() };
        assert_eq!(
            PoliteCacheManager::parse_cli_cache_dir_override(&sv(&[
                "bio-suite-supervisor",
                "run",
                "--cache-dir",
                "custom_cache"
            ])),
            Ok(Some(PathBuf::from("custom_cache")))
        );
        assert_eq!(
            PoliteCacheManager::parse_cli_cache_dir_override(&sv(&[
                "runie-align-view",
                "--cache-dir=alt/cache"
            ])),
            Ok(Some(PathBuf::from("alt/cache")))
        );
        assert_eq!(
            PoliteCacheManager::parse_cli_cache_dir_override(&sv(&[
                "bio-suite",
                "fetch",
                "--",
                "--cache-dir",
                "not_a_flag"
            ])),
            Ok(None)
        );
        assert!(PoliteCacheManager::parse_cli_cache_dir_override(&sv(&[
            "bio-suite-supervisor",
            "--cache-dir"
        ]))
        .is_err());
        assert!(PoliteCacheManager::parse_cli_cache_dir_override(&sv(&[
            "bio-suite-supervisor",
            "--cache-dir="
        ]))
        .is_err());
        assert!(PoliteCacheManager::parse_cli_cache_dir_override(&sv(&[
            "bio-suite-supervisor",
            "--cache-dir",
            "--preset",
            "anopheles-3way"
        ]))
        .is_err());
        // Last-wins precedence and validation of duplicate occurrences
        assert_eq!(
            PoliteCacheManager::parse_cli_cache_dir_override(&sv(&[
                "bio-suite",
                "runie",
                "--cache-dir",
                "first_cache",
                "--cache-dir=second_cache"
            ])),
            Ok(Some(PathBuf::from("second_cache")))
        );
        assert!(PoliteCacheManager::parse_cli_cache_dir_override(&sv(&[
            "bio-suite",
            "runie",
            "--cache-dir",
            "first_cache",
            "--cache-dir"
        ]))
        .is_err());

        assert_eq!(parse_retry_after_secs(None), None);
        assert_eq!(parse_retry_after_secs(Some(" 4 ")), Some(4));
        assert_eq!(parse_retry_after_secs(Some("0")), Some(1));
        assert_eq!(parse_retry_after_secs(Some("999")), Some(15));
        assert_eq!(parse_retry_after_secs(Some("Wed, 21 Oct 2026 07:28:00 GMT")), None);
        assert_eq!(retry_delay_for_attempt(1, None), Duration::from_millis(1500));
        assert_eq!(retry_delay_for_attempt(2, None), Duration::from_millis(3000));
        assert_eq!(retry_delay_for_attempt(1, Some("5")), Duration::from_millis(5000));
        assert_eq!(retry_delay_for_attempt(2, Some("1")), Duration::from_millis(3000));
    }

    #[test]
    fn writes_and_overwrites_cache_files_atomically_without_tmp_leaks() {
        let dir = crate::privacy::default_scratch_dir("fetch_atomic_test")
            .join(format!("pid_{}", std::process::id()));
        let target = dir.join("entry.fasta");
        write_file_atomic(&target, ">ACC1\nACGTACGT\n").expect("initial atomic write");
        assert_eq!(fs::read_to_string(&target).unwrap(), ">ACC1\nACGTACGT\n");

        write_file_atomic(&target, ">ACC1\nTTTTGGGG\n").expect("overwrite atomic write");
        assert_eq!(fs::read_to_string(&target).unwrap(), ">ACC1\nTTTTGGGG\n");

        let leftover_tmp = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().contains(".tmp."));
        assert!(!leftover_tmp, "no .tmp.* files should remain after atomic rename");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classifies_retryable_http_status_and_validates_before_disk_or_network() {
        assert!(is_retryable_http_status(408));
        assert!(is_retryable_http_status(429));
        assert!(is_retryable_http_status(500));
        assert!(is_retryable_http_status(503));
        assert!(!is_retryable_http_status(400));
        assert!(!is_retryable_http_status(403));
        assert!(!is_retryable_http_status(404));

        let custom = Path::new("custom/cache/dir");
        assert_eq!(
            PoliteCacheManager::resolve_default_cache_dir(Some(custom)),
            custom
        );

        let lazy_dir = crate::privacy::default_scratch_dir("fetch_lazy_never_created")
            .join(format!("pid_{}", std::process::id()));
        let _ = fs::remove_dir_all(&lazy_dir);
        let mgr = PoliteCacheManager::with_dir_lazy(&lazy_dir);
        assert!(!lazy_dir.exists(), "with_dir_lazy must not eagerly create cache_dir");
        let err = mgr
            .fetch_ncbi_fasta_slice("NC_003427.1:900-100", "Taxon", "Common", "Fam", "COX1")
            .expect_err("inverted coordinate slice must fail fast before network");
        assert!(err.contains("1 <= start <= stop"));
        assert!(!lazy_dir.exists(), "invalid accession spec must not create cache_dir");
    }

    #[test]
    fn validates_ncbi_email_override_and_reads_multi_fasta_checked() {
        assert_eq!(resolve_ncbi_contact_email(None), "labs@crvscience.com");
        assert_eq!(
            resolve_ncbi_contact_email(Some(" researcher@uni.edu ")),
            "researcher@uni.edu"
        );
        assert_eq!(
            resolve_ncbi_contact_email(Some("bad@uni.edu&api_key=leak")),
            "labs@crvscience.com"
        );
        assert_eq!(
            resolve_ncbi_contact_email(Some("not-an-email")),
            "labs@crvscience.com"
        );
        assert_eq!(resolve_ncbi_api_key(None), None);
        assert_eq!(
            resolve_ncbi_api_key(Some("  abc123_XYZ-9.0  ")),
            Some("abc123_XYZ-9.0".to_string())
        );
        assert_eq!(resolve_ncbi_api_key(Some("bad&db=pubmed")), None);
        assert_eq!(resolve_ncbi_api_key(Some("\"quoted_key\"")), None);
        assert_eq!(resolve_ncbi_api_key(Some("has space")), None);

        // Bare '>' header with empty default_id preserves non-empty sequence payload instead of dropping it
        let bare_hdr = ">\nacgt\n>T2\ntgca\n";
        assert_eq!(
            parse_multi_fasta_pairs(bare_hdr, "", FastaSeqMode::UppercaseNonWhitespace),
            vec![
                ("".to_string(), "ACGT".to_string()),
                ("T2".to_string(), "TGCA".to_string()),
            ]
        );

        let dir = crate::privacy::default_scratch_dir("fetch_checked_fasta_test")
            .join(format!("pid_{}", std::process::id()));
        let ok_file = dir.join("sample.fasta");
        write_file_atomic(&ok_file, "\u{feff}>S1 taxon\nac-gt\n>S2\nTTGG\n")
            .expect("write sample fasta");
        let parsed = try_read_multi_fasta_pairs(&ok_file, "SEQ", FastaSeqMode::UppercaseAlphaGap)
            .expect("checked multi-fasta read should succeed");
        assert_eq!(
            parsed,
            vec![
                ("S1".to_string(), "AC-GT".to_string()),
                ("S2".to_string(), "TTGG".to_string()),
            ]
        );
        let _ = fs::remove_dir_all(&dir);

        let missing = PathBuf::from(r"C:\Users\alice\secret_dir\missing_cohort.fasta");
        let err = try_read_multi_fasta_pairs(&missing, "SEQ", FastaSeqMode::UppercaseAlphaGap)
            .expect_err("missing file must return redacted Err");
        assert!(err.contains("missing_cohort.fasta"));
        assert!(!err.contains("alice"), "local user path must be redacted: {}", err);
    }
}
