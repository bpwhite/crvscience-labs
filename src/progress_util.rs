//! Live, Unbuffered Progress Bar & ETA Telemetry Utility for `bio-suite` / `RuNIE` Pipelines.
//!
//! Writes single-line flushed progress bars directly to `stderr` so piped logs (`| tee`),
//! CI runners, `node build-tools/run-study.js`, and Google Colab Jupyter kernels stream live
//! stage completion percentages and ETAs without stalling behind an 8 KB `stdout` block buffer.
//!
//! Environment knobs:
//! - `CRV_NO_PROGRESS=1`: suppresses intermediate updates (only emits final `100%` line).
//! - `CRV_ASCII_PROGRESS=1`: renders pure ASCII (`#` / `-`) bars instead of UTF-8 blocks (`█` / `░`).

use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const DEFAULT_BAR_WIDTH: usize = 20;

/// Formats a [`Duration`] into a compact, fixed-style human timestamp (`00m42s`, `12m05s`, `1h04m`).
pub fn format_duration_human(d: Duration) -> String {
    let secs = d.as_secs();
    let hours = secs / 3600;
    let mins = (secs % 3600) / 60;
    let rem_s = secs % 60;
    if hours > 0 {
        format!("{}h{:02}m", hours, mins)
    } else {
        format!("{:02}m{:02}s", mins, rem_s)
    }
}

/// Pure, deterministic formatter for one `[PROGRESS]` telemetry line.
pub fn render_progress_line(
    phase: &str,
    done: usize,
    total: usize,
    detail: &str,
    elapsed: Duration,
    ascii_only: bool,
) -> String {
    let safe_total = total.max(1);
    let clamped_done = done.min(safe_total);
    let ratio = (clamped_done as f64) / (safe_total as f64);
    let pct = ratio * 100.0;
    let filled = ((ratio * DEFAULT_BAR_WIDTH as f64).round() as usize).min(DEFAULT_BAR_WIDTH);
    let empty = DEFAULT_BAR_WIDTH.saturating_sub(filled);

    let (fill_ch, empty_ch) = if ascii_only { ('#', '-') } else { ('█', '░') };
    let mut bar = String::with_capacity(DEFAULT_BAR_WIDTH * 3);
    for _ in 0..filled {
        bar.push(fill_ch);
    }
    for _ in 0..empty {
        bar.push(empty_ch);
    }

    let elapsed_s = format_duration_human(elapsed);
    let eta_s = if clamped_done >= safe_total {
        "DONE".to_string()
    } else if clamped_done == 0 || elapsed.as_secs_f64() < 0.05 {
        "ETA --:--".to_string()
    } else {
        let rate = (clamped_done as f64) / elapsed.as_secs_f64();
        let rem_secs = ((safe_total - clamped_done) as f64 / rate.max(1e-9)).round() as u64;
        format!("ETA {}", format_duration_human(Duration::from_secs(rem_secs)))
    };

    let clean_detail = detail.trim();
    if clean_detail.is_empty() {
        format!(
            "[PROGRESS] [{}] {:5.1}% ({}/{}) | {} | elapsed {} | {}",
            bar, pct, clamped_done, safe_total, phase, elapsed_s, eta_s
        )
    } else {
        format!(
            "[PROGRESS] [{}] {:5.1}% ({}/{}) | {} | {} | elapsed {} | {}",
            bar, pct, clamped_done, safe_total, phase, clean_detail, elapsed_s, eta_s
        )
    }
}

fn progress_disabled() -> bool {
    std::env::var("CRV_NO_PROGRESS")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false)
}

fn progress_ascii_only() -> bool {
    std::env::var("CRV_ASCII_PROGRESS")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false)
}

fn emit_flushed_stderr(line: &str) {
    let mut err = io::stderr().lock();
    let _ = writeln!(err, "{}", line);
    let _ = err.flush();
}

/// Sequential progress bar with immediate flushed `stderr` output and ETA estimation.
pub struct ProgressBar {
    phase: String,
    total: usize,
    done: usize,
    started: Instant,
    disabled: bool,
    ascii_only: bool,
    min_step_emit: usize,
    last_emitted_done: usize,
    last_emit_at: Instant,
}

impl ProgressBar {
    /// Creates a new sequential progress bar for `phase` over `total` units of work.
    pub fn new(phase: impl Into<String>, total: usize) -> Self {
        let now = Instant::now();
        let safe_total = total.max(1);
        let min_step_emit = if safe_total >= 400 {
            (safe_total / 20).max(1)
        } else {
            1
        };
        Self {
            phase: phase.into(),
            total: safe_total,
            done: 0,
            started: now,
            disabled: progress_disabled(),
            ascii_only: progress_ascii_only(),
            min_step_emit,
            last_emitted_done: 0,
            last_emit_at: now,
        }
    }

    /// Sets a custom minimum step cadence between intermediate prints (final `100%` always prints).
    pub fn with_step_cadence(mut self, step: usize) -> Self {
        self.min_step_emit = step.max(1);
        self
    }

    /// Emits an initial `0.0%` start banner so long-running first iterations are immediately visible.
    pub fn start(&mut self, detail: &str) {
        if !self.disabled {
            let line = render_progress_line(
                &self.phase,
                0,
                self.total,
                detail,
                self.started.elapsed(),
                self.ascii_only,
            );
            emit_flushed_stderr(&line);
            self.last_emit_at = Instant::now();
        }
    }

    /// Increments completed work by `1` and emits a flushed progress bar line.
    pub fn inc(&mut self, detail: &str) {
        let next = self.done.saturating_add(1);
        self.set(next, detail);
    }

    /// Sets completed work explicitly to `done` and emits a flushed progress bar line when due.
    pub fn set(&mut self, done: usize, detail: &str) {
        self.done = done.min(self.total);
        let is_final = self.done >= self.total;
        if self.disabled && !is_final {
            return;
        }
        let step_due = self.done.saturating_sub(self.last_emitted_done) >= self.min_step_emit;
        let time_due = self.last_emit_at.elapsed() >= Duration::from_secs(5);
        if is_final || self.done == 1 || step_due || time_due {
            let line = render_progress_line(
                &self.phase,
                self.done,
                self.total,
                detail,
                self.started.elapsed(),
                self.ascii_only,
            );
            emit_flushed_stderr(&line);
            self.last_emitted_done = self.done;
            self.last_emit_at = Instant::now();
        }
    }

    /// Marks the phase complete (`100.0%`) if not already emitted at `total`.
    pub fn finish(&mut self, detail: &str) {
        if self.last_emitted_done < self.total || self.done < self.total {
            self.done = self.total;
            let line = render_progress_line(
                &self.phase,
                self.total,
                self.total,
                detail,
                self.started.elapsed(),
                self.ascii_only,
            );
            emit_flushed_stderr(&line);
            self.last_emitted_done = self.total;
            self.last_emit_at = Instant::now();
        }
    }
}

/// Thread-safe progress bar designed for `rayon` parallel iterators (`into_par_iter`).
pub struct AtomicProgressBar {
    phase: String,
    total: usize,
    done: AtomicUsize,
    started: Instant,
    disabled: bool,
    ascii_only: bool,
    min_step_emit: usize,
    emit_guard: Mutex<(usize, Instant)>,
}

impl AtomicProgressBar {
    /// Creates a new thread-safe parallel progress bar.
    pub fn new(phase: impl Into<String>, total: usize) -> Self {
        let now = Instant::now();
        let safe_total = total.max(1);
        let min_step_emit = if safe_total >= 400 {
            (safe_total / 20).max(1)
        } else if safe_total >= 80 {
            (safe_total / 16).max(1)
        } else {
            1
        };
        Self {
            phase: phase.into(),
            total: safe_total,
            done: AtomicUsize::new(0),
            started: now,
            disabled: progress_disabled(),
            ascii_only: progress_ascii_only(),
            min_step_emit,
            emit_guard: Mutex::new((0, now)),
        }
    }

    /// Emits an initial `0.0%` banner before entering a `rayon` parallel region.
    pub fn start(&self, detail: &str) {
        if !self.disabled {
            let line = render_progress_line(
                &self.phase,
                0,
                self.total,
                detail,
                self.started.elapsed(),
                self.ascii_only,
            );
            emit_flushed_stderr(&line);
        }
    }

    /// Atomically increments completion by `delta` and emits a serialized flushed bar line when due.
    pub fn inc_by(&self, delta: usize, detail: &str) {
        let current = (self.done.fetch_add(delta, Ordering::AcqRel) + delta).min(self.total);
        let is_final = current >= self.total;
        if self.disabled && !is_final {
            return;
        }
        if let Ok(mut guard) = self.emit_guard.lock() {
            let (last_done, last_at) = *guard;
            let step_due = current.saturating_sub(last_done) >= self.min_step_emit;
            let time_due = last_at.elapsed() >= Duration::from_secs(5);
            if (is_final && last_done < self.total) || current == 1 || step_due || time_due {
                let line = render_progress_line(
                    &self.phase,
                    current,
                    self.total,
                    detail,
                    self.started.elapsed(),
                    self.ascii_only,
                );
                emit_flushed_stderr(&line);
                *guard = (current, Instant::now());
            }
        }
    }

    /// Atomically increments completion by `1`.
    pub fn inc(&self, detail: &str) {
        self.inc_by(1, detail);
    }

    /// Ensures a final `100.0%` line is emitted after the parallel loop exits.
    pub fn finish(&self, detail: &str) {
        if let Ok(mut guard) = self.emit_guard.lock() {
            if guard.0 < self.total {
                self.done.store(self.total, Ordering::Release);
                let line = render_progress_line(
                    &self.phase,
                    self.total,
                    self.total,
                    detail,
                    self.started.elapsed(),
                    self.ascii_only,
                );
                emit_flushed_stderr(&line);
                *guard = (self.total, Instant::now());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn test_format_duration_human() {
        assert_eq!(format_duration_human(Duration::from_secs(0)), "00m00s");
        assert_eq!(format_duration_human(Duration::from_secs(42)), "00m42s");
        assert_eq!(format_duration_human(Duration::from_secs(252)), "04m12s");
        assert_eq!(format_duration_human(Duration::from_secs(3900)), "1h05m");
    }

    #[test]
    fn test_progress_bar_formatting_and_eta() {
        let start = render_progress_line(
            "Stage 1B Genome CDS",
            0,
            64,
            "starting",
            Duration::from_secs(0),
            true,
        );
        assert!(start.contains("[--------------------]   0.0% (0/64)"));
        assert!(start.contains("ETA --:--"));

        let mid = render_progress_line(
            "Stage 1B Genome CDS",
            32,
            64,
            "Araneus diadematus",
            Duration::from_secs(120),
            false,
        );
        assert!(mid.contains("[██████████░░░░░░░░░░]  50.0% (32/64)"));
        assert!(mid.contains("Araneus diadematus"));
        assert!(mid.contains("elapsed 02m00s"));
        assert!(mid.contains("ETA 02m00s"));

        let done = render_progress_line(
            "Stage 1B Genome CDS",
            64,
            64,
            "complete",
            Duration::from_secs(240),
            true,
        );
        assert!(done.contains("[####################] 100.0% (64/64)"));
        assert!(done.contains("DONE"));
    }

    #[test]
    fn test_atomic_progress_bar_parallel_completion() {
        let bar = AtomicProgressBar::new("Parallel Test", 32);
        (0..32usize).into_par_iter().for_each(|i| {
            bar.inc(&format!("item-{}", i));
        });
        bar.finish("all items done");
        assert_eq!(bar.done.load(Ordering::Acquire), 32);
    }
}
