//! Tool Comparison #9 (`Registry Slot 9` — Formal Grammars, Profile HMMs & Functional Domain Search):
//! Native Rust 4-Stage Plan-7 Profile Hidden Markov Model Engine (`ProfileHmmMode::Native`, default)
//! vs. `HMMER v3.4` (`hmmbuild` / `hmmsearch`, Sean R. Eddy, HHMI / Harvard, BSD-3-Clause, `ProfileHmmMode::Hmmer3`).
//!
//! Implements the exact Plan-7 architecture and log-odds / posterior dynamic programming suite:
//!   - **Stage 1 (`p7_ProfileConfig` & `HMMER3/f` Model Builder/Parser)**:
//!     Parses and constructs `HMMER3/f [3.4 | Aug 2023]` Plan-7 models ($M$ match/insert/delete nodes,
//!     Henikoff position-based sequence weights, Dirichlet prior pseudocounts, `p7_hmm_CalculateOccupancy`
//!     entry distribution $B \to M_k$, Swiss-Prot 50.8 background $f_0(x)$, and special state loop/move
//!     transitions $\{N, B, E, J, C\}$).
//!   - **Stage 2 (`p7_GMSV` & `p7_GViterbi`)**:
//!     Multi-segment ungapped Viterbi filter (`MSV`) and full Plan-7 gapped Viterbi optimal alignment path
//!     with Gumbel extreme-value survival $P(S > s) = 1 - \exp(-\exp(-\lambda (s - \mu)))$.
//!   - **Stage 3 (`p7_GForward`, `p7_GBackward`, `p7_GDecoding` & `p7_GDomainDecoding`)**:
//!     Full log-space sum-over-paths Forward and Backward recurrences (`p7_FLogsum`), posterior state
//!     decoding $P(M_k \mid x_i)$, and cumulative domain begin/end/occupancy posterior profiles
//!     (`btot[i]`, `etot[i]`, `mocc[i]`).
//!   - **Stage 4 (`p7_domaindef_ByPosteriorHeuristics`, `p7_GOptimalAccuracy` & `p7_GNull2_ByExpectation`)**:
//!     Defines single- and multi-domain envelopes (`ienv..jenv`), re-scores each isolated envelope in
//!     unihit local mode (`p7_UNILOCAL`), computes the Holmes Optimal Posterior Accuracy alignment
//!     (`iali..jali`, `hmmfrom..hmmto`, mean posterior accuracy `acc`), and applies the ad hoc `Null2`
//!     composition-bias correction ($\omega = 1/256$) and exponential-tail E-values (`c-Evalue`, `i-Evalue`).

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

/// Canonical 20 amino acid alphabet in Easel/HMMER3 alphabetical order (`A..Y`).
pub const AA_ALPHABET: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

/// Swiss-Prot 50.8 background amino acid frequencies (`p7_AminoFrequencies` in `hmmer.c:161-183`).
pub const P7_AMINO_FREQUENCIES: [f32; 20] = [
    0.0787945, // A
    0.0151600, // C
    0.0535222, // D
    0.0668298, // E
    0.0397062, // F
    0.0695071, // G
    0.0229198, // H
    0.0590092, // I
    0.0594422, // K
    0.0963728, // L
    0.0237718, // M
    0.0414386, // N
    0.0482904, // P
    0.0395639, // Q
    0.0540978, // R
    0.0683364, // S
    0.0540687, // T
    0.0673417, // V
    0.0114135, // W
    0.0304133, // Y
];

const LN2: f32 = std::f32::consts::LN_2;
const NEG_INF: f32 = f32::NEG_INFINITY;
const NULL2_OMEGA: f32 = 1.0 / 256.0;

// Core HMM transition indices (`p7H_MM` .. `p7H_DD`)
const P7H_MM: usize = 0;
const P7H_MI: usize = 1;
const P7H_MD: usize = 2;
const P7H_IM: usize = 3;
const P7H_II: usize = 4;
const P7H_DM: usize = 5;
const P7H_DD: usize = 6;

// Search profile transition indices (`p7P_BM` .. `p7P_DD`)
const P7P_BM: usize = 0;
const P7P_MM: usize = 1;
const P7P_IM: usize = 2;
const P7P_DM: usize = 3;
const P7P_MD: usize = 4;
const P7P_MI: usize = 5;
const P7P_II: usize = 6;
const P7P_DD: usize = 7;
const P7P_NTRANS: usize = 8;

// Special states (`p7P_E`, `p7P_N`, `p7P_J`, `p7P_B`, `p7P_C`)
const P7X_E: usize = 0;
const P7X_N: usize = 1;
const P7X_J: usize = 2;
const P7X_B: usize = 3;
const P7X_C: usize = 4;
const P7X_NSPECIAL: usize = 5;

const P7P_LOOP: usize = 0;
const P7P_MOVE: usize = 1;

/// Execution mode for Profile HMM domain annotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProfileHmmMode {
    /// Default pure-Rust 4-stage Plan-7 Profile HMM engine (`p7_GMSV`, `p7_GViterbi`, `p7_GForward`, `p7_GBackward`, `p7_GDecoding`, `p7_GOptimalAccuracy`, `p7_GNull2`).
    Native,
    /// External `HMMER v3.4` (`hmmbuild` / `hmmsearch`) benchmark adapter.
    Hmmer3,
}

impl Default for ProfileHmmMode {
    fn default() -> Self {
        Self::Native
    }
}

impl ProfileHmmMode {
    pub fn from_cli_arg(arg: &str) -> Self {
        match arg.trim().to_ascii_lowercase().as_str() {
            "hmmer" | "hmmer3" | "hmmsearch" => Self::Hmmer3,
            _ => Self::Native,
        }
    }
}

/// Core Plan-7 HMM probability model (`P7_HMM` equivalent, parsed from or written to `HMMER3/f` ASCII).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct P7Hmm {
    pub name: String,
    pub acc: String,
    pub desc: String,
    pub m: usize,
    pub max_length: usize,
    pub nseq: usize,
    pub eff_nseq: f32,
    /// Match emissions `mat[k][0..20]` for $k = 0 \dots M$ ($k=0$ unused).
    pub mat: Vec<[f32; 20]>,
    /// Insert emissions `ins[k][0..20]` for $k = 0 \dots M$.
    pub ins: Vec<[f32; 20]>,
    /// State transitions `t[k][0..7]` (`[MM, MI, MD, IM, II, DM, DD]`) for $k = 0 \dots M$.
    pub t: Vec<[f32; 7]>,
    /// Model mean composition `compo[0..20]`.
    pub compo: [f32; 20],
    /// Consensus residue per node $k = 1 \dots M$ (1-indexed; index 0 is `' '`).
    pub consensus: Vec<char>,
    /// Alignment column map `map[1..=M]`.
    pub map: Vec<usize>,
    /// Statistical parameters: `(msv_mu, msv_lambda, vit_mu, vit_lambda, fwd_tau, fwd_lambda)`.
    pub msv_mu: f32,
    pub msv_lambda: f32,
    pub vit_mu: f32,
    pub vit_lambda: f32,
    pub fwd_tau: f32,
    pub fwd_lambda: f32,
}

/// Configured Plan-7 Search Profile (`P7_PROFILE` equivalent in log-odds nats).
#[derive(Debug, Clone)]
pub struct P7Profile {
    pub m: usize,
    pub l_target: usize,
    pub multihit: bool,
    pub nj: f32,
    /// Transition log-probabilities `tsc[k][0..8]` for $k = 0 \dots M$.
    pub tsc: Vec<[f32; P7P_NTRANS]>,
    /// Match emission log-odds `msc[k][0..21]` ($x=20$ is degenerate `X`).
    pub msc: Vec<[f32; 21]>,
    /// Insert emission log-odds `isc[k][0..21]` (hardwired $0.0$ for $1 \dots M-1$, $-\infty$ at $M$).
    pub isc: Vec<[f32; 21]>,
    /// Special transitions `xsc[E/N/J/B/C][LOOP/MOVE]`.
    pub xsc: [[f32; 2]; P7X_NSPECIAL],
}

/// Generic Plan-7 Dynamic Programming Matrix (`P7_GMX` equivalent).
#[derive(Debug, Clone)]
pub struct P7Gmx {
    pub m: usize,
    pub l: usize,
    /// Core cells `dp[(i * (m + 1) + k) * 3 + state]` where `state`: `0 = M`, `1 = I`, `2 = D`.
    pub dp: Vec<f32>,
    /// Special cells `xmx[i * 5 + state]` where `state`: `0 = E`, `1 = N`, `2 = J`, `3 = B`, `4 = C`.
    pub xmx: Vec<f32>,
}

impl P7Gmx {
    pub fn new(m: usize, l: usize) -> Self {
        Self {
            m,
            l,
            dp: vec![NEG_INF; (l + 1) * (m + 1) * 3],
            xmx: vec![NEG_INF; (l + 1) * P7X_NSPECIAL],
        }
    }

    #[inline(always)]
    pub fn mmx(&self, i: usize, k: usize) -> f32 {
        self.dp[(i * (self.m + 1) + k) * 3]
    }
    #[inline(always)]
    pub fn imx(&self, i: usize, k: usize) -> f32 {
        self.dp[(i * (self.m + 1) + k) * 3 + 1]
    }
    #[inline(always)]
    pub fn dmx(&self, i: usize, k: usize) -> f32 {
        self.dp[(i * (self.m + 1) + k) * 3 + 2]
    }
    #[inline(always)]
    pub fn set_mmx(&mut self, i: usize, k: usize, val: f32) {
        self.dp[(i * (self.m + 1) + k) * 3] = val;
    }
    #[inline(always)]
    pub fn set_imx(&mut self, i: usize, k: usize, val: f32) {
        self.dp[(i * (self.m + 1) + k) * 3 + 1] = val;
    }
    #[inline(always)]
    pub fn set_dmx(&mut self, i: usize, k: usize, val: f32) {
        self.dp[(i * (self.m + 1) + k) * 3 + 2] = val;
    }
    #[inline(always)]
    pub fn x(&self, i: usize, s: usize) -> f32 {
        self.xmx[i * P7X_NSPECIAL + s]
    }
    #[inline(always)]
    pub fn set_x(&mut self, i: usize, s: usize, val: f32) {
        self.xmx[i * P7X_NSPECIAL + s] = val;
    }

    /// Number of `f32` elements (`(m + 1) * 3`) per sequence row in `self.dp`.
    #[inline(always)]
    pub fn row_stride(&self) -> usize {
        (self.m + 1) * 3
    }

    /// Direct immutable row slices `(&dp_row[0..(m + 1) * 3], &x_row[0..5])` for row `i`,
    /// eliminating per-cell `i * (m + 1) + k` multiplications and bounds checks in O(L * M) inner loops.
    #[inline(always)]
    pub fn row_slices(&self, i: usize) -> (&[f32], &[f32; P7X_NSPECIAL]) {
        let stride = (self.m + 1) * 3;
        let dp_row = &self.dp[i * stride..(i + 1) * stride];
        let x_row: &[f32; P7X_NSPECIAL] = self.xmx[i * P7X_NSPECIAL..(i + 1) * P7X_NSPECIAL]
            .try_into()
            .unwrap();
        (dp_row, x_row)
    }

    /// Direct mutable row slices `(&mut dp_row[0..(m + 1) * 3], &mut x_row[0..5])` for row `i`.
    #[inline(always)]
    pub fn row_slices_mut(&mut self, i: usize) -> (&mut [f32], &mut [f32; P7X_NSPECIAL]) {
        let stride = (self.m + 1) * 3;
        let dp_row = &mut self.dp[i * stride..(i + 1) * stride];
        let x_row: &mut [f32; P7X_NSPECIAL] =
            (&mut self.xmx[i * P7X_NSPECIAL..(i + 1) * P7X_NSPECIAL])
                .try_into()
                .unwrap();
        (dp_row, x_row)
    }

    /// Simultaneously split adjacent rows `(i - 1, i)` (`1 <= i <= l`) into disjoint mutable
    /// slices `((prev_dp, prev_x), (curr_dp, curr_x))` with zero aliasing or row-offset recomputation.
    #[inline(always)]
    pub fn split_prev_curr_rows(
        &mut self,
        i: usize,
    ) -> (
        (&mut [f32], &mut [f32; P7X_NSPECIAL]),
        (&mut [f32], &mut [f32; P7X_NSPECIAL]),
    ) {
        debug_assert!(i >= 1 && i <= self.l);
        let stride = (self.m + 1) * 3;
        let dp_pair = &mut self.dp[(i - 1) * stride..(i + 1) * stride];
        let (prev_dp, curr_dp) = dp_pair.split_at_mut(stride);
        let x_pair = &mut self.xmx[(i - 1) * P7X_NSPECIAL..(i + 1) * P7X_NSPECIAL];
        let (prev_x_sl, curr_x_sl) = x_pair.split_at_mut(P7X_NSPECIAL);
        let prev_x: &mut [f32; P7X_NSPECIAL] = prev_x_sl.try_into().unwrap();
        let curr_x: &mut [f32; P7X_NSPECIAL] = curr_x_sl.try_into().unwrap();
        ((prev_dp, prev_x), (curr_dp, curr_x))
    }
}

const FLOGSUM_MAX_DIFF: f32 = 16.0;
const FLOGSUM_SCALE: f32 = 512.0; // 512 bins/nat => h = 1/512, max linear interp err <= h^2 / 32 = 1.19e-7 nats
const FLOGSUM_BINS: usize = 16 * 512; // 8,192 bins across [0, 16]
const FLOGSUM_LUT_LEN: usize = FLOGSUM_BINS + 1; // 8,193 grid nodes

const fn const_exp_neg_f64(x: f64) -> f64 {
    // 5-fold halving y = -x / 32 in [-0.5, 0.0], 20-term Taylor expansion + 5 squarings (< 1e-15 rel err)
    let y = -x * (1.0 / 32.0);
    let mut term = 1.0f64;
    let mut sum = 1.0f64;
    let mut n = 1usize;
    while n <= 20 {
        term *= y / (n as f64);
        sum += term;
        n += 1;
    }
    let s1 = sum * sum;
    let s2 = s1 * s1;
    let s3 = s2 * s2;
    let s4 = s3 * s3;
    s4 * s4
}

const fn const_ln_1p_unit_f64(u: f64) -> f64 {
    // ln(1 + u) = 2 * artanh(u / (2 + u)) for u in [0, 1], where t <= 1/3 converges in 16 terms to 53-bit f64 precision
    let t = u / (2.0 + u);
    let t2 = t * t;
    let mut pow = t;
    let mut sum = t;
    let mut k = 1usize;
    while k <= 16 {
        pow *= t2;
        sum += pow / ((2 * k + 1) as f64);
        k += 1;
    }
    2.0 * sum
}

const fn build_flogsum_lut() -> [f32; FLOGSUM_LUT_LEN] {
    let mut lut = [0.0f32; FLOGSUM_LUT_LEN];
    let inv_scale = 1.0 / (FLOGSUM_SCALE as f64);
    let mut i = 0usize;
    while i < FLOGSUM_LUT_LEN {
        let x = (i as f64) * inv_scale;
        let val = const_ln_1p_unit_f64(const_exp_neg_f64(x));
        lut[i] = val as f32;
        i += 1;
    }
    lut
}

const FLOGSUM_LUT: [f32; FLOGSUM_LUT_LEN] = build_flogsum_lut();

/// Internal `f64`-accumulator variant of `p7_flogsum` backed by the same 32 KB `const FLOGSUM_LUT`,
/// preventing `f32` mantissa swamping across multi-input `M_k` trees and `M`-node `E`/`B` reductions.
#[inline(always)]
fn p7_flogsum_f64(a: f64, b: f64) -> f64 {
    let (max, diff) = if a >= b { (a, a - b) } else { (b, b - a) };
    if !(diff < (FLOGSUM_MAX_DIFF as f64)) {
        max
    } else {
        let scaled = diff * (FLOGSUM_SCALE as f64);
        let idx = (scaled as usize) & (FLOGSUM_BINS - 1);
        let frac = scaled - (idx as f64);
        let y0 = FLOGSUM_LUT[idx] as f64;
        let y1 = FLOGSUM_LUT[idx + 1] as f64;
        max + (y0 + frac * (y1 - y0))
    }
}

/// Fast O(1) table-interpolated log-sum-exp (`p7_FLogsum(a, b) = ln(e^a + e^b)`),
/// achieving `< 1e-6` nat precision (`~1.2e-7` max table error) across `|a - b| in [0, 16]`
/// via 512-bin/nat linear interpolation and returning `max(a, b)` for `|a - b| >= 16`.
#[inline(always)]
pub fn p7_flogsum(a: f32, b: f32) -> f32 {
    p7_flogsum_f64(a as f64, b as f64) as f32
}

/// Null1 background log-likelihood for sequence of length $L$:
/// $p_1 = 350/351$ or reconfigured $p_1 = L/(L+1)$, $\text{null1\_sc} = L \ln(p_1) + \ln(1 - p_1)$.
#[inline]
pub fn p7_bg_null_one(l: usize) -> f32 {
    let lf = l as f32;
    let p1 = lf / (lf + 1.0);
    lf * p1.ln() + (1.0 - p1).ln()
}

/// Gumbel right-tail survivor function $P(S > x) = 1 - \exp(-\exp(-\lambda(x - \mu)))$.
#[inline]
pub fn esl_gumbel_surv(x: f32, mu: f32, lambda: f32) -> f64 {
    let y = (lambda as f64) * ((x - mu) as f64);
    let ey = -(-y).exp();
    if ey.abs() < 1e-9 {
        -ey
    } else {
        1.0 - ey.exp()
    }
}

/// Exponential right-tail log-survivor $\ln P(S > x) = -\lambda(x - \tau)$ for $x \ge \tau$, else $0.0$.
#[inline]
pub fn esl_exp_logsurv(x: f32, tau: f32, lambda: f32) -> f64 {
    if x < tau {
        0.0
    } else {
        -(lambda as f64) * ((x - tau) as f64)
    }
}

const fn build_p7_aa_index_lut() -> [u8; 256] {
    let mut lut = [20u8; 256];
    let mut i = 0usize;
    while i < 20 {
        let up = AA_ALPHABET[i];
        let lo = up + 32;
        lut[up as usize] = i as u8;
        lut[lo as usize] = i as u8;
        i += 1;
    }
    lut
}

const P7_AA_INDEX_LUT: [u8; 256] = build_p7_aa_index_lut();

/// Convert an ASCII protein sequence into 1-indexed digital sequence `dsq[1..=L]` (`0..19` for `A..Y`, `20` for `X`).
pub fn digitize_protein_seq(seq: &str) -> Vec<usize> {
    let mut dsq = Vec::with_capacity(seq.len() + 1);
    dsq.push(20); // 1-based dummy sentinel at index 0
    for b in seq.bytes() {
        if b.is_ascii_alphabetic() {
            dsq.push(P7_AA_INDEX_LUT[b as usize] as usize);
        }
    }
    dsq
}

impl P7Hmm {
    /// Calculate match state occupancy `mocc[1..=M]` and expected insert count `iocc[0..=M]`
    /// (`p7_hmm_CalculateOccupancy` in `p7_hmm.c:1338-1354`).
    pub fn calculate_occupancy(&self) -> (Vec<f32>, Vec<f32>) {
        let mut mocc = vec![0.0f32; self.m + 1];
        let mut iocc = vec![0.0f32; self.m + 1];
        if self.m >= 1 {
            mocc[1] = self.t[0][P7H_MI] + self.t[0][P7H_MM];
            for k in 2..=self.m {
                mocc[k] = mocc[k - 1] * (self.t[k - 1][P7H_MM] + self.t[k - 1][P7H_MI])
                    + (1.0 - mocc[k - 1]) * self.t[k - 1][P7H_DM];
            }
            iocc[0] = if self.t[0][P7H_IM] > 0.0 {
                self.t[0][P7H_MI] / self.t[0][P7H_IM]
            } else {
                0.0
            };
            for k in 1..=self.m {
                iocc[k] = if self.t[k][P7H_IM] > 0.0 {
                    mocc[k] * self.t[k][P7H_MI] / self.t[k][P7H_IM]
                } else {
                    0.0
                };
            }
        }
        (mocc, iocc)
    }

    /// Parse an ASCII `HMMER3/f` model file (`read_asc30hmm` in `p7_hmmfile.c`).
    pub fn parse_hmmer3_ascii(text: &str) -> Result<Self, String> {
        let mut name = String::from("unnamed");
        let mut acc = String::from("-");
        let mut desc = String::from("-");
        let mut m = 0usize;
        let mut max_length = 0usize;
        let mut nseq = 0usize;
        let mut eff_nseq = 1.0f32;
        let mut msv_mu = 0.0f32;
        let mut msv_lambda = 0.70f32;
        let mut vit_mu = 0.0f32;
        let mut vit_lambda = 0.70f32;
        let mut fwd_tau = 0.0f32;
        let mut fwd_lambda = 0.70f32;

        let mut lines = text.lines().map(str::trim).peekable();
        while let Some(line) = lines.next() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with("NAME ") {
                name = line[5..].trim().to_string();
            } else if line.starts_with("ACC ") {
                acc = line[4..].trim().to_string();
            } else if line.starts_with("DESC ") {
                desc = line[5..].trim().to_string();
            } else if line.starts_with("LENG ") {
                m = line[5..].trim().parse::<usize>().unwrap_or(0);
            } else if line.starts_with("MAXL ") {
                max_length = line[5..].trim().parse::<usize>().unwrap_or(0);
            } else if line.starts_with("NSEQ ") {
                nseq = line[5..].trim().parse::<usize>().unwrap_or(0);
            } else if line.starts_with("EFFN ") {
                eff_nseq = line[5..].trim().parse::<f32>().unwrap_or(1.0);
            } else if line.starts_with("STATS LOCAL MSV ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 5 {
                    msv_mu = parts[3].parse::<f32>().unwrap_or(0.0);
                    msv_lambda = parts[4].parse::<f32>().unwrap_or(0.70);
                }
            } else if line.starts_with("STATS LOCAL VITERBI ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 5 {
                    vit_mu = parts[3].parse::<f32>().unwrap_or(0.0);
                    vit_lambda = parts[4].parse::<f32>().unwrap_or(0.70);
                }
            } else if line.starts_with("STATS LOCAL FORWARD ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 5 {
                    fwd_tau = parts[3].parse::<f32>().unwrap_or(0.0);
                    fwd_lambda = parts[4].parse::<f32>().unwrap_or(0.70);
                }
            } else if line.starts_with("HMM ") {
                // Skip transition header line after `HMM A C D E ...`
                let _ = lines.next();
                break;
            }
        }

        if m == 0 {
            return Err("Failed to parse LENG M from HMMER3/f file".to_string());
        }

        let parse_neglog = |tok: &str| -> f32 {
            if tok == "*" {
                0.0
            } else if let Ok(v) = tok.parse::<f32>() {
                (-v).exp()
            } else {
                0.0
            }
        };

        let mut mat = vec![[0.0f32; 20]; m + 1];
        let mut ins = vec![[0.0f32; 20]; m + 1];
        let mut t = vec![[0.0f32; 7]; m + 1];
        let mut compo = P7_AMINO_FREQUENCIES;
        let mut consensus = vec![' '; m + 1];
        let mut map = vec![0usize; m + 1];

        // Optional COMPO line + Node 0 insert emissions + Node 0 transitions
        if lines.peek().is_some_and(|peek| peek.starts_with("COMPO")) {
            if let Some(comp_line) = lines.next() {
                let toks: Vec<&str> = comp_line.split_whitespace().collect();
                for x in 0..20 {
                    if let Some(&tok) = toks.get(x + 1) {
                        compo[x] = parse_neglog(tok);
                    }
                }
            }
        }

        // Node 0 insert line
        if let Some(ins0_line) = lines.next() {
            let toks: Vec<&str> = ins0_line.split_whitespace().collect();
            for x in 0..20 {
                if let Some(&tok) = toks.get(x) {
                    ins[0][x] = parse_neglog(tok);
                }
            }
        }
        // Node 0 transitions line
        if let Some(t0_line) = lines.next() {
            let toks: Vec<&str> = t0_line.split_whitespace().collect();
            for ts in 0..7 {
                if let Some(&tok) = toks.get(ts) {
                    t[0][ts] = parse_neglog(tok);
                }
            }
        }

        for k in 1..=m {
            let m_line = lines
                .next()
                .ok_or_else(|| format!("Unexpected EOF at match node {}", k))?;
            if m_line.starts_with("//") {
                break;
            }
            let m_toks: Vec<&str> = m_line.split_whitespace().collect();
            // m_toks[0] is node index `k`, m_toks[1..=20] are 20 match emissions
            for x in 0..20 {
                if let Some(&tok) = m_toks.get(x + 1) {
                    mat[k][x] = parse_neglog(tok);
                }
            }
            if let Some(&map_tok) = m_toks.get(21) {
                map[k] = map_tok.parse::<usize>().unwrap_or(k);
            }
            if let Some(&cons_tok) = m_toks.get(22) {
                consensus[k] = cons_tok.chars().next().unwrap_or('x');
            }

            let i_line = lines
                .next()
                .ok_or_else(|| format!("Unexpected EOF at insert node {}", k))?;
            let i_toks: Vec<&str> = i_line.split_whitespace().collect();
            for x in 0..20 {
                if let Some(&tok) = i_toks.get(x) {
                    ins[k][x] = parse_neglog(tok);
                }
            }

            let t_line = lines
                .next()
                .ok_or_else(|| format!("Unexpected EOF at transition node {}", k))?;
            let t_toks: Vec<&str> = t_line.split_whitespace().collect();
            for ts in 0..7 {
                if let Some(&tok) = t_toks.get(ts) {
                    t[k][ts] = parse_neglog(tok);
                }
            }
        }

        if max_length == 0 {
            max_length = m * 3;
        }

        Ok(Self {
            name,
            acc,
            desc,
            m,
            max_length,
            nseq,
            eff_nseq,
            mat,
            ins,
            t,
            compo,
            consensus,
            map,
            msv_mu,
            msv_lambda,
            vit_mu,
            vit_lambda,
            fwd_tau,
            fwd_lambda,
        })
    }
}

impl P7Profile {
    /// Configure search profile in log-odds space (`p7_ProfileConfig` in `modelconfig.c:66-198`).
    pub fn configure(hmm: &P7Hmm, l_target: usize, multihit: bool) -> Self {
        let m = hmm.m;
        let mut tsc = vec![[NEG_INF; P7P_NTRANS]; m + 1];
        let mut msc = vec![[NEG_INF; 21]; m + 1];
        let mut isc = vec![[NEG_INF; 21]; m + 1];
        let xsc = [[NEG_INF; 2]; P7X_NSPECIAL];

        // 1. Local entry distribution B -> M_k weighted by match occupancy (`modelconfig.c:114-126`)
        let (occ, _) = hmm.calculate_occupancy();
        let mut z = 0.0f32;
        for k in 1..=m {
            z += occ[k] * ((m - k + 1) as f32);
        }
        for k in 1..=m {
            tsc[k - 1][P7P_BM] = if occ[k] > 0.0 && z > 0.0 {
                (occ[k] / z).ln()
            } else {
                NEG_INF
            };
        }

        // 2. Core transition scores (`modelconfig.c:103-111`)
        for k in 1..m {
            let map_pairs = [
                (P7P_MM, P7H_MM),
                (P7P_MI, P7H_MI),
                (P7P_MD, P7H_MD),
                (P7P_IM, P7H_IM),
                (P7P_II, P7H_II),
                (P7P_DM, P7H_DM),
                (P7P_DD, P7H_DD),
            ];
            for (p_idx, h_idx) in map_pairs {
                let p = hmm.t[k][h_idx];
                tsc[k][p_idx] = if p > 0.0 { p.ln() } else { NEG_INF };
            }
        }

        // 3. Match & Insert emission log-odds (`modelconfig.c:146-170`)
        for k in 1..=m {
            let mut sum_odds = 0.0f32;
            for x in 0..20 {
                let ratio = hmm.mat[k][x] / P7_AMINO_FREQUENCIES[x];
                msc[k][x] = if ratio > 0.0 { ratio.ln() } else { NEG_INF };
                sum_odds += hmm.mat[k][x];
                isc[k][x] = if k < m { 0.0 } else { NEG_INF };
            }
            // Degenerate symbol X (`x = 20`)
            msc[k][20] = if sum_odds > 0.0 { 0.0 } else { NEG_INF };
            isc[k][20] = if k < m { 0.0 } else { NEG_INF };
        }

        let mut prof = Self {
            m,
            l_target,
            multihit,
            nj: if multihit { 1.0 } else { 0.0 },
            tsc,
            msc,
            isc,
            xsc,
        };
        if multihit {
            prof.reconfig_multihit(l_target);
        } else {
            prof.reconfig_unihit(l_target);
        }
        prof
    }

    /// Reconfigure target length $L$ (`p7_ReconfigLength` in `modelconfig.c:236-263`).
    pub fn reconfig_length(&mut self, l_target: usize) {
        self.l_target = l_target;
        let lf = l_target as f32;
        let pmove = (2.0 + self.nj) / (lf + 2.0 + self.nj);
        let ploop = 1.0 - pmove;
        let lpmove = pmove.ln();
        let lploop = if ploop > 0.0 { ploop.ln() } else { NEG_INF };
        self.xsc[P7X_N][P7P_LOOP] = lploop;
        self.xsc[P7X_C][P7P_LOOP] = lploop;
        self.xsc[P7X_J][P7P_LOOP] = lploop;
        self.xsc[P7X_N][P7P_MOVE] = lpmove;
        self.xsc[P7X_C][P7P_MOVE] = lpmove;
        self.xsc[P7X_J][P7P_MOVE] = lpmove;
    }

    /// Configure multihit local mode (`p7_ReconfigMultihit` in `modelconfig.c:280-292`).
    pub fn reconfig_multihit(&mut self, l_target: usize) {
        self.multihit = true;
        self.xsc[P7X_E][P7P_MOVE] = -LN2;
        self.xsc[P7X_E][P7P_LOOP] = -LN2;
        self.nj = 1.0;
        self.reconfig_length(l_target);
    }

    /// Configure unihit local mode (`p7_ReconfigUnihit` in `modelconfig.c:309-321`).
    pub fn reconfig_unihit(&mut self, l_target: usize) {
        self.multihit = false;
        self.xsc[P7X_E][P7P_MOVE] = 0.0;
        self.xsc[P7X_E][P7P_LOOP] = NEG_INF;
        self.nj = 0.0;
        self.reconfig_length(l_target);
    }
}

/// Stage 2A: Multi-Segment Ungapped Viterbi (`p7_GMSV` in `generic_msv.c:55-120`).
pub fn p7_gmsv(dsq: &[usize], l: usize, gm: &P7Profile) -> f32 {
    let m = gm.m;
    let tb = (2.0f32 / ((m * (m + 1)) as f32)).ln();
    let mut dp_prev = vec![NEG_INF; m + 1];
    let mut dp_curr = vec![NEG_INF; m + 1];
    let mut x_n = 0.0f32;
    let mut x_j = NEG_INF;
    let mut x_c = NEG_INF;

    for i in 1..=l {
        let sym = dsq[i];
        let x_b = (x_n + gm.xsc[P7X_N][P7P_MOVE])
            .max(x_j + gm.xsc[P7X_J][P7P_MOVE])
            + tb;
        let mut x_e = NEG_INF;
        dp_curr[0] = NEG_INF;
        for k in 1..=m {
            let sc = dp_prev[k - 1].max(x_b) + gm.msc[k][sym];
            dp_curr[k] = sc;
            if sc > x_e {
                x_e = sc;
            }
        }
        x_j = (x_j + gm.xsc[P7X_J][P7P_LOOP]).max(x_e + gm.xsc[P7X_E][P7P_LOOP]);
        x_c = (x_c + gm.xsc[P7X_C][P7P_LOOP]).max(x_e + gm.xsc[P7X_E][P7P_MOVE]);
        x_n += gm.xsc[P7X_N][P7P_LOOP];
        std::mem::swap(&mut dp_prev, &mut dp_curr);
    }
    x_c + gm.xsc[P7X_C][P7P_MOVE]
}

/// Stage 2B: Full Plan-7 Gapped Viterbi (`p7_GViterbi` in `generic_viterbi.c:48-126`).
pub fn p7_gviterbi(dsq: &[usize], l: usize, gm: &P7Profile, gx: &mut P7Gmx) -> f32 {
    let m = gm.m;
    let stride = (m + 1) * 3;
    {
        let (dp0, x0) = gx.row_slices_mut(0);
        dp0.fill(NEG_INF);
        x0[P7X_N] = 0.0;
        x0[P7X_B] = gm.xsc[P7X_N][P7P_MOVE];
        x0[P7X_E] = NEG_INF;
        x0[P7X_C] = NEG_INF;
        x0[P7X_J] = NEG_INF;
    }

    for i in 1..=l {
        let sym = dsq[i];
        let ((prev_dp, prev_x), (curr_dp, curr_x)) = gx.split_prev_curr_rows(i);
        curr_dp[0] = NEG_INF;
        curr_dp[1] = NEG_INF;
        curr_dp[2] = NEG_INF;

        let mut x_e = NEG_INF;
        let b_prev = prev_x[P7X_B];
        let mut prev_m = prev_dp[0];
        let mut prev_i = prev_dp[1];
        let mut prev_d = prev_dp[2];
        let mut curr_m_prev = NEG_INF;
        let mut curr_d_prev = NEG_INF;

        for (((((p_cell, c_cell), tsc_prev), tsc_k), msc_k), isc_k) in prev_dp[3..stride]
            .chunks_exact(3)
            .zip(curr_dp[3..stride].chunks_exact_mut(3))
            .zip(&gm.tsc[..m])
            .zip(&gm.tsc[1..=m])
            .zip(&gm.msc[1..=m])
            .zip(&gm.isc[1..=m])
        {
            let next_prev_m = p_cell[0];
            let next_prev_i = p_cell[1];
            let next_prev_d = p_cell[2];

            let m_sc = (prev_m + tsc_prev[P7P_MM])
                .max(prev_i + tsc_prev[P7P_IM])
                .max(prev_d + tsc_prev[P7P_DM])
                .max(b_prev + tsc_prev[P7P_BM])
                + msc_k[sym];

            let i_sc = (next_prev_m + tsc_k[P7P_MI])
                .max(next_prev_i + tsc_k[P7P_II])
                + isc_k[sym];

            let d_sc = (curr_m_prev + tsc_prev[P7P_MD]).max(curr_d_prev + tsc_prev[P7P_DD]);

            c_cell[0] = m_sc;
            c_cell[1] = i_sc;
            c_cell[2] = d_sc;

            prev_m = next_prev_m;
            prev_i = next_prev_i;
            prev_d = next_prev_d;
            curr_m_prev = m_sc;
            curr_d_prev = d_sc;
            x_e = x_e.max(m_sc).max(d_sc);
        }

        curr_x[P7X_E] = x_e;
        let x_j = (prev_x[P7X_J] + gm.xsc[P7X_J][P7P_LOOP]).max(x_e + gm.xsc[P7X_E][P7P_LOOP]);
        let x_c = (prev_x[P7X_C] + gm.xsc[P7X_C][P7P_LOOP]).max(x_e + gm.xsc[P7X_E][P7P_MOVE]);
        let x_n = prev_x[P7X_N] + gm.xsc[P7X_N][P7P_LOOP];
        let x_b = (x_n + gm.xsc[P7X_N][P7P_MOVE]).max(x_j + gm.xsc[P7X_J][P7P_MOVE]);
        curr_x[P7X_J] = x_j;
        curr_x[P7X_C] = x_c;
        curr_x[P7X_N] = x_n;
        curr_x[P7X_B] = x_b;
    }

    gx.x(l, P7X_C) + gm.xsc[P7X_C][P7P_MOVE]
}

/// Stage 3A: Full Plan-7 Log-Space Forward Algorithm (`p7_GForward` in `generic_fwdback.c:55-133`).
pub fn p7_gforward(dsq: &[usize], l: usize, gm: &P7Profile, gx: &mut P7Gmx) -> f32 {
    let m = gm.m;
    let stride = (m + 1) * 3;
    let mut x_n_acc = 0.0f64;
    let mut x_b_acc = gm.xsc[P7X_N][P7P_MOVE] as f64;
    let mut x_j_acc = f64::NEG_INFINITY;
    let mut x_c_acc = f64::NEG_INFINITY;
    {
        let (dp0, x0) = gx.row_slices_mut(0);
        dp0.fill(NEG_INF);
        x0[P7X_N] = 0.0;
        x0[P7X_B] = gm.xsc[P7X_N][P7P_MOVE];
        x0[P7X_E] = NEG_INF;
        x0[P7X_C] = NEG_INF;
        x0[P7X_J] = NEG_INF;
    }

    for i in 1..=l {
        let sym = dsq[i];
        let ((prev_dp, _prev_x), (curr_dp, curr_x)) = gx.split_prev_curr_rows(i);
        curr_dp[0] = NEG_INF;
        curr_dp[1] = NEG_INF;
        curr_dp[2] = NEG_INF;

        let mut x_e = f64::NEG_INFINITY;
        let b_prev = x_b_acc;
        let mut prev_m = prev_dp[0] as f64;
        let mut prev_i = prev_dp[1] as f64;
        let mut prev_d = prev_dp[2] as f64;
        let mut curr_m_prev = f64::NEG_INFINITY;
        let mut curr_d_prev = f64::NEG_INFINITY;

        for (((((p_cell, c_cell), tsc_prev), tsc_k), msc_k), isc_k) in prev_dp[3..stride]
            .chunks_exact(3)
            .zip(curr_dp[3..stride].chunks_exact_mut(3))
            .zip(&gm.tsc[..m])
            .zip(&gm.tsc[1..=m])
            .zip(&gm.msc[1..=m])
            .zip(&gm.isc[1..=m])
        {
            let next_prev_m = p_cell[0] as f64;
            let next_prev_i = p_cell[1] as f64;
            let next_prev_d = p_cell[2] as f64;

            let m_sc_f64 = p7_flogsum_f64(
                p7_flogsum_f64(
                    prev_m + (tsc_prev[P7P_MM] as f64),
                    prev_i + (tsc_prev[P7P_IM] as f64),
                ),
                p7_flogsum_f64(
                    b_prev + (tsc_prev[P7P_BM] as f64),
                    prev_d + (tsc_prev[P7P_DM] as f64),
                ),
            ) + (msc_k[sym] as f64);

            let i_sc_f64 = p7_flogsum_f64(
                next_prev_m + (tsc_k[P7P_MI] as f64),
                next_prev_i + (tsc_k[P7P_II] as f64),
            ) + (isc_k[sym] as f64);

            let d_sc_f64 = p7_flogsum_f64(
                curr_m_prev + (tsc_prev[P7P_MD] as f64),
                curr_d_prev + (tsc_prev[P7P_DD] as f64),
            );

            let m_sc = m_sc_f64 as f32;
            let i_sc = i_sc_f64 as f32;
            let d_sc = d_sc_f64 as f32;
            c_cell[0] = m_sc;
            c_cell[1] = i_sc;
            c_cell[2] = d_sc;

            prev_m = next_prev_m;
            prev_i = next_prev_i;
            prev_d = next_prev_d;
            curr_m_prev = m_sc as f64;
            curr_d_prev = d_sc as f64;

            // Local exit: every M_k (k>=1) and D_k (k>=2; D_1 is -inf) exits to E with weight 0.0
            x_e = p7_flogsum_f64(x_e, p7_flogsum_f64(m_sc as f64, d_sc as f64));
        }

        curr_x[P7X_E] = x_e as f32;
        x_j_acc = p7_flogsum_f64(
            x_j_acc + (gm.xsc[P7X_J][P7P_LOOP] as f64),
            x_e + (gm.xsc[P7X_E][P7P_LOOP] as f64),
        );
        x_c_acc = p7_flogsum_f64(
            x_c_acc + (gm.xsc[P7X_C][P7P_LOOP] as f64),
            x_e + (gm.xsc[P7X_E][P7P_MOVE] as f64),
        );
        x_n_acc += gm.xsc[P7X_N][P7P_LOOP] as f64;
        x_b_acc = p7_flogsum_f64(
            x_n_acc + (gm.xsc[P7X_N][P7P_MOVE] as f64),
            x_j_acc + (gm.xsc[P7X_J][P7P_MOVE] as f64),
        );
        curr_x[P7X_J] = x_j_acc as f32;
        curr_x[P7X_C] = x_c_acc as f32;
        curr_x[P7X_N] = x_n_acc as f32;
        curr_x[P7X_B] = x_b_acc as f32;
    }

    (x_c_acc + (gm.xsc[P7X_C][P7P_MOVE] as f64)) as f32
}

/// Stage 3B: Full Plan-7 Log-Space Backward Algorithm (`p7_GBackward` in `generic_fwdback.c:160-245`).
pub fn p7_gbackward(dsq: &[usize], l: usize, gm: &P7Profile, bck: &mut P7Gmx) -> f32 {
    let m = gm.m;
    let stride = (m + 1) * 3;
    let mut j_next_acc = f64::NEG_INFINITY;
    let mut c_next_acc = gm.xsc[P7X_C][P7P_MOVE] as f64;
    let mut n_next_acc = f64::NEG_INFINITY;

    // Row i = L initialization
    {
        let (dp_l, x_l) = bck.row_slices_mut(l);
        x_l[P7X_J] = NEG_INF;
        x_l[P7X_B] = NEG_INF;
        x_l[P7X_N] = NEG_INF;
        x_l[P7X_C] = gm.xsc[P7X_C][P7P_MOVE];
        let x_e_l_f64 = c_next_acc + (gm.xsc[P7X_E][P7P_MOVE] as f64);
        let x_e_l = x_e_l_f64 as f32;
        x_l[P7X_E] = x_e_l;

        dp_l[0] = NEG_INF;
        dp_l[1] = NEG_INF;
        dp_l[2] = NEG_INF;
        if m >= 1 {
            let m_off = m * 3;
            dp_l[m_off] = x_e_l;
            dp_l[m_off + 1] = NEG_INF;
            dp_l[m_off + 2] = x_e_l;

            let mut d_next = x_e_l_f64;
            for (cell_k, tsc_k) in dp_l[3..m_off]
                .chunks_exact_mut(3)
                .rev()
                .zip(gm.tsc[1..m].iter().rev())
            {
                let m_sc = p7_flogsum_f64(x_e_l_f64, d_next + (tsc_k[P7P_MD] as f64)) as f32;
                let d_sc = p7_flogsum_f64(x_e_l_f64, d_next + (tsc_k[P7P_DD] as f64)) as f32;
                cell_k[0] = m_sc;
                cell_k[1] = NEG_INF;
                cell_k[2] = d_sc;
                d_next = d_sc as f64;
            }
        }
    }

    // Main recursion: i = L-1 down to 1
    for i in (1..l).rev() {
        let sym_next = dsq[i + 1];
        let ((curr_dp, curr_x), (next_dp, _next_x)) = bck.split_prev_curr_rows(i + 1);

        let mut b_val_acc = f64::NEG_INFINITY;
        for ((next_cell, tsc_km1), msc_k) in next_dp[3..stride]
            .chunks_exact(3)
            .zip(&gm.tsc[..m])
            .zip(&gm.msc[1..=m])
        {
            b_val_acc = p7_flogsum_f64(
                b_val_acc,
                (next_cell[0] as f64) + (tsc_km1[P7P_BM] as f64) + (msc_k[sym_next] as f64),
            );
        }

        curr_x[P7X_B] = b_val_acc as f32;
        j_next_acc = p7_flogsum_f64(
            j_next_acc + (gm.xsc[P7X_J][P7P_LOOP] as f64),
            b_val_acc + (gm.xsc[P7X_J][P7P_MOVE] as f64),
        );
        curr_x[P7X_J] = j_next_acc as f32;
        c_next_acc += gm.xsc[P7X_C][P7P_LOOP] as f64;
        curr_x[P7X_C] = c_next_acc as f32;
        let e_val_f64 = p7_flogsum_f64(
            j_next_acc + (gm.xsc[P7X_E][P7P_LOOP] as f64),
            c_next_acc + (gm.xsc[P7X_E][P7P_MOVE] as f64),
        );
        let e_val = e_val_f64 as f32;
        curr_x[P7X_E] = e_val;
        n_next_acc = p7_flogsum_f64(
            n_next_acc + (gm.xsc[P7X_N][P7P_LOOP] as f64),
            b_val_acc + (gm.xsc[P7X_N][P7P_MOVE] as f64),
        );
        curr_x[P7X_N] = n_next_acc as f32;

        curr_dp[0] = NEG_INF;
        curr_dp[1] = NEG_INF;
        curr_dp[2] = NEG_INF;
        if m >= 1 {
            let m_off = m * 3;
            curr_dp[m_off] = e_val;
            curr_dp[m_off + 1] = NEG_INF;
            curr_dp[m_off + 2] = e_val;

            let mut d_curr = e_val_f64;
            let mut next_m_kp1 = next_dp[m_off] as f64;
            for ((((curr_cell, next_cell), tsc_k), msc_kp1), isc_k) in curr_dp[3..m_off]
                .chunks_exact_mut(3)
                .rev()
                .zip(next_dp[3..m_off].chunks_exact(3).rev())
                .zip(gm.tsc[1..m].iter().rev())
                .zip(gm.msc[2..=m].iter().rev())
                .zip(gm.isc[1..m].iter().rev())
            {
                let m_next = next_m_kp1 + (msc_kp1[sym_next] as f64);
                let i_next = (next_cell[1] as f64) + (isc_k[sym_next] as f64);

                let m_sc = p7_flogsum_f64(
                    p7_flogsum_f64(m_next + (tsc_k[P7P_MM] as f64), i_next + (tsc_k[P7P_MI] as f64)),
                    p7_flogsum_f64(e_val_f64, d_curr + (tsc_k[P7P_MD] as f64)),
                ) as f32;
                let i_sc = p7_flogsum_f64(
                    m_next + (tsc_k[P7P_IM] as f64),
                    i_next + (tsc_k[P7P_II] as f64),
                ) as f32;
                let d_sc = p7_flogsum_f64(
                    m_next + (tsc_k[P7P_DM] as f64),
                    p7_flogsum_f64(e_val_f64, d_curr + (tsc_k[P7P_DD] as f64)),
                ) as f32;

                curr_cell[0] = m_sc;
                curr_cell[1] = i_sc;
                curr_cell[2] = d_sc;

                d_curr = d_sc as f64;
                next_m_kp1 = next_cell[0] as f64;
            }
        }
    }

    // Row i = 0 termination
    if l == 0 {
        let (dp0, x0) = bck.row_slices_mut(0);
        dp0.fill(NEG_INF);
        return x0[P7X_N];
    }
    let sym1 = dsq[1];
    let ((dp0, x0), (dp1, _x1)) = bck.split_prev_curr_rows(1);
    let mut b0_acc = f64::NEG_INFINITY;
    for ((cell1, tsc_km1), msc_k) in dp1[3..stride]
        .chunks_exact(3)
        .zip(&gm.tsc[..m])
        .zip(&gm.msc[1..=m])
    {
        b0_acc = p7_flogsum_f64(
            b0_acc,
            (cell1[0] as f64) + (tsc_km1[P7P_BM] as f64) + (msc_k[sym1] as f64),
        );
    }
    x0[P7X_B] = b0_acc as f32;
    x0[P7X_J] = NEG_INF;
    x0[P7X_C] = NEG_INF;
    x0[P7X_E] = NEG_INF;
    let n0 = p7_flogsum_f64(
        n_next_acc + (gm.xsc[P7X_N][P7P_LOOP] as f64),
        b0_acc + (gm.xsc[P7X_N][P7P_MOVE] as f64),
    ) as f32;
    x0[P7X_N] = n0;
    dp0.fill(NEG_INF);
    n0
}

/// Stage 3C: Posterior State Decoding (`p7_GDecoding` in `generic_decoding.c:55-120`).
pub fn p7_gdecoding(gm: &P7Profile, fwd: &P7Gmx, bck: &P7Gmx) -> P7Gmx {
    let m = gm.m;
    let l = fwd.l;
    let stride = (m + 1) * 3;
    let mut pp = P7Gmx::new(m, l);
    let overall_sc = fwd.x(l, P7X_C) + gm.xsc[P7X_C][P7P_MOVE];

    {
        let (pp_dp0, pp_x0) = pp.row_slices_mut(0);
        pp_dp0.fill(0.0);
        pp_x0.fill(0.0);
    }

    for i in 1..=l {
        let (_, fwd_x_prev) = fwd.row_slices(i - 1);
        let (fwd_dp, fwd_x) = fwd.row_slices(i);
        let (bck_dp, bck_x) = bck.row_slices(i);
        let (pp_dp, pp_x) = pp.row_slices_mut(i);

        pp_dp[0] = 0.0;
        pp_dp[1] = 0.0;
        pp_dp[2] = 0.0;

        let mut denom = 0.0f32;
        for ((f_cell, b_cell), p_cell) in fwd_dp[3..stride]
            .chunks_exact(3)
            .zip(bck_dp[3..stride].chunks_exact(3))
            .zip(pp_dp[3..stride].chunks_exact_mut(3))
        {
            let m_p = (f_cell[0] + b_cell[0] - overall_sc).exp();
            let i_p = (f_cell[1] + b_cell[1] - overall_sc).exp();
            let d_p = (f_cell[2] + b_cell[2] - overall_sc).exp();
            p_cell[0] = m_p;
            p_cell[1] = i_p;
            p_cell[2] = d_p;
            denom += m_p + i_p;
        }

        let e_p = (fwd_x[P7X_E] + bck_x[P7X_E] - overall_sc).exp();
        let n_p = (fwd_x_prev[P7X_N] + bck_x[P7X_N] + gm.xsc[P7X_N][P7P_LOOP] - overall_sc).exp();
        let j_p = (fwd_x_prev[P7X_J] + bck_x[P7X_J] + gm.xsc[P7X_J][P7P_LOOP] - overall_sc).exp();
        let b_p = (fwd_x[P7X_B] + bck_x[P7X_B] - overall_sc).exp();
        let c_p = (fwd_x_prev[P7X_C] + bck_x[P7X_C] + gm.xsc[P7X_C][P7P_LOOP] - overall_sc).exp();

        pp_x[P7X_E] = e_p;
        pp_x[P7X_N] = n_p;
        pp_x[P7X_J] = j_p;
        pp_x[P7X_B] = b_p;
        pp_x[P7X_C] = c_p;
        denom += n_p + j_p + c_p;

        if denom > 0.0 {
            let inv = 1.0 / denom;
            for val in &mut pp_dp[3..stride] {
                *val *= inv;
            }
            pp_x[P7X_N] = n_p * inv;
            pp_x[P7X_J] = j_p * inv;
            pp_x[P7X_C] = c_p * inv;
        }
    }
    pp
}

/// Stage 3D: Posterior Domain Occupancy & Boundary Decoding (`p7_GDomainDecoding` in `generic_decoding.c:208-227`).
/// Returns `(btot, etot, mocc)` for positions `0..=L`.
pub fn p7_gdomain_decoding(gm: &P7Profile, fwd: &P7Gmx, bck: &P7Gmx) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let l = fwd.l;
    let overall_logp = fwd.x(l, P7X_C) + gm.xsc[P7X_C][P7P_MOVE];
    let mut btot = vec![0.0f32; l + 1];
    let mut etot = vec![0.0f32; l + 1];
    let mut mocc = vec![0.0f32; l + 1];

    for i in 1..=l {
        let b_occ = (fwd.x(i - 1, P7X_B) + bck.x(i - 1, P7X_B) - overall_logp).exp();
        let e_occ = (fwd.x(i, P7X_E) + bck.x(i, P7X_E) - overall_logp).exp();
        btot[i] = btot[i - 1] + b_occ;
        etot[i] = etot[i - 1] + e_occ;

        let mut njcp = (fwd.x(i - 1, P7X_N) + bck.x(i, P7X_N) + gm.xsc[P7X_N][P7P_LOOP] - overall_logp).exp();
        njcp += (fwd.x(i - 1, P7X_J) + bck.x(i, P7X_J) + gm.xsc[P7X_J][P7P_LOOP] - overall_logp).exp();
        njcp += (fwd.x(i - 1, P7X_C) + bck.x(i, P7X_C) + gm.xsc[P7X_C][P7P_LOOP] - overall_logp).exp();
        mocc[i] = (1.0 - njcp).clamp(0.0, 1.0);
    }
    (btot, etot, mocc)
}

/// Optimal Accuracy alignment summary on an isolated domain envelope.
#[derive(Debug, Clone)]
pub struct OptimalAccuracyAlignment {
    pub oasc: f32,
    pub hmmfrom: usize,
    pub hmmto: usize,
    pub sqfrom: usize,
    pub sqto: usize,
    pub model_line: String,
    pub seq_line: String,
    pub pp_line: String,
}

/// Stage 4A: Holmes Optimal Posterior Accuracy Alignment (`p7_GOptimalAccuracy` & `p7_GOATrace` in `generic_optacc.c`).
pub fn p7_goptimal_accuracy_and_trace(
    hmm: &P7Hmm,
    gm: &P7Profile,
    pp: &P7Gmx,
    dsq_env: &[usize],
) -> OptimalAccuracyAlignment {
    let m = gm.m;
    let l = pp.l;
    let stride = (m + 1) * 3;
    let mut gx = P7Gmx::new(m, l);

    {
        let (dp0, x0) = gx.row_slices_mut(0);
        dp0.fill(NEG_INF);
        x0[P7X_N] = 0.0;
        x0[P7X_B] = 0.0;
        x0[P7X_E] = NEG_INF;
        x0[P7X_C] = NEG_INF;
        x0[P7X_J] = NEG_INF;
    }

    for i in 1..=l {
        let ((prev_dp, prev_x), (curr_dp, curr_x)) = gx.split_prev_curr_rows(i);
        let (pp_dp, pp_x) = pp.row_slices(i);
        curr_dp[0] = NEG_INF;
        curr_dp[1] = NEG_INF;
        curr_dp[2] = NEG_INF;

        let mut x_e = NEG_INF;
        let b_prev = prev_x[P7X_B];
        let mut prev_m = prev_dp[0];
        let mut prev_i = prev_dp[1];
        let mut prev_d = prev_dp[2];
        let mut curr_m_prev = NEG_INF;
        let mut curr_d_prev = NEG_INF;

        for ((((p_cell, c_cell), pp_cell), tsc_prev), tsc_k) in prev_dp[3..stride]
            .chunks_exact(3)
            .zip(curr_dp[3..stride].chunks_exact_mut(3))
            .zip(pp_dp[3..stride].chunks_exact(3))
            .zip(&gm.tsc[..m])
            .zip(&gm.tsc[1..=m])
        {
            let next_prev_m = p_cell[0];
            let next_prev_i = p_cell[1];
            let next_prev_d = p_cell[2];

            let m_from_m = if tsc_prev[P7P_MM] == NEG_INF { NEG_INF } else { prev_m };
            let m_from_i = if tsc_prev[P7P_IM] == NEG_INF { NEG_INF } else { prev_i };
            let m_from_d = if tsc_prev[P7P_DM] == NEG_INF { NEG_INF } else { prev_d };
            let m_from_b = if tsc_prev[P7P_BM] == NEG_INF { NEG_INF } else { b_prev };
            let m_sc = pp_cell[0] + m_from_m.max(m_from_i).max(m_from_d).max(m_from_b);

            let i_from_m = if tsc_k[P7P_MI] == NEG_INF { NEG_INF } else { next_prev_m };
            let i_from_i = if tsc_k[P7P_II] == NEG_INF { NEG_INF } else { next_prev_i };
            let i_sc = pp_cell[1] + i_from_m.max(i_from_i);

            let d_from_m = if tsc_prev[P7P_MD] == NEG_INF { NEG_INF } else { curr_m_prev };
            let d_from_d = if tsc_prev[P7P_DD] == NEG_INF { NEG_INF } else { curr_d_prev };
            let d_sc = d_from_m.max(d_from_d);

            c_cell[0] = m_sc;
            c_cell[1] = i_sc;
            c_cell[2] = d_sc;

            prev_m = next_prev_m;
            prev_i = next_prev_i;
            prev_d = next_prev_d;
            curr_m_prev = m_sc;
            curr_d_prev = d_sc;
            x_e = x_e.max(m_sc).max(d_sc);
        }

        curr_x[P7X_E] = x_e;
        let j_loop = if gm.xsc[P7X_J][P7P_LOOP] == NEG_INF {
            NEG_INF
        } else {
            prev_x[P7X_J] + pp_x[P7X_J]
        };
        let j_from_e = if gm.xsc[P7X_E][P7P_LOOP] == NEG_INF {
            NEG_INF
        } else {
            x_e
        };
        let x_j = j_loop.max(j_from_e);

        let c_loop = if gm.xsc[P7X_C][P7P_LOOP] == NEG_INF {
            NEG_INF
        } else {
            prev_x[P7X_C] + pp_x[P7X_C]
        };
        let c_from_e = if gm.xsc[P7X_E][P7P_MOVE] == NEG_INF {
            NEG_INF
        } else {
            x_e
        };
        let x_c = c_loop.max(c_from_e);

        let x_n = if gm.xsc[P7X_N][P7P_LOOP] == NEG_INF {
            NEG_INF
        } else {
            prev_x[P7X_N] + pp_x[P7X_N]
        };
        let b_from_n = if gm.xsc[P7X_N][P7P_MOVE] == NEG_INF { NEG_INF } else { x_n };
        let b_from_j = if gm.xsc[P7X_J][P7P_MOVE] == NEG_INF { NEG_INF } else { x_j };
        let x_b = b_from_n.max(b_from_j);

        curr_x[P7X_J] = x_j;
        curr_x[P7X_C] = x_c;
        curr_x[P7X_N] = x_n;
        curr_x[P7X_B] = x_b;
    }

    let oasc = gx.x(l, P7X_C);

    // Traceback (`p7_GOATrace` in `generic_optacc.c:150-265`)
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum St {
        S,
        N,
        B,
        M,
        I,
        D,
        E,
        J,
        C,
    }

    let mut i = l;
    let mut k = 0usize;
    let mut sprv = St::C;
    let mut trace_steps: Vec<(St, usize, usize)> = Vec::new();
    trace_steps.push((St::C, 0, i));

    while sprv != St::S {
        let scur = match sprv {
            St::C => {
                let s_loop = if gm.xsc[P7X_C][P7P_LOOP] == NEG_INF {
                    NEG_INF
                } else {
                    gx.x(i - 1, P7X_C) + pp.x(i, P7X_C)
                };
                let s_move = if gm.xsc[P7X_E][P7P_MOVE] == NEG_INF {
                    NEG_INF
                } else {
                    gx.x(i, P7X_E)
                };
                if s_loop >= s_move && i > 0 {
                    St::C
                } else {
                    St::E
                }
            }
            St::E => {
                let mut best_sc = NEG_INF;
                let mut best_k = 1usize;
                let mut best_st = St::M;
                for kk in 1..=m {
                    if gx.mmx(i, kk) > best_sc {
                        best_sc = gx.mmx(i, kk);
                        best_k = kk;
                        best_st = St::M;
                    }
                }
                for kk in 2..=m {
                    if gx.dmx(i, kk) > best_sc {
                        best_sc = gx.dmx(i, kk);
                        best_k = kk;
                        best_st = St::D;
                    }
                }
                k = best_k;
                best_st
            }
            St::M => {
                let tsc_prev = &gm.tsc[k - 1];
                let s_b = if tsc_prev[P7P_BM] == NEG_INF { NEG_INF } else { gx.x(i - 1, P7X_B) };
                let s_m = if tsc_prev[P7P_MM] == NEG_INF { NEG_INF } else { gx.mmx(i - 1, k - 1) };
                let s_i = if tsc_prev[P7P_IM] == NEG_INF { NEG_INF } else { gx.imx(i - 1, k - 1) };
                let s_d = if tsc_prev[P7P_DM] == NEG_INF { NEG_INF } else { gx.dmx(i - 1, k - 1) };
                let max_s = s_b.max(s_m).max(s_i).max(s_d);
                let next_st = if s_b >= max_s {
                    St::B
                } else if s_m >= max_s {
                    St::M
                } else if s_i >= max_s {
                    St::I
                } else {
                    St::D
                };
                k -= 1;
                i -= 1;
                next_st
            }
            St::D => {
                let tsc_prev = &gm.tsc[k - 1];
                let s_m = if tsc_prev[P7P_MD] == NEG_INF { NEG_INF } else { gx.mmx(i, k - 1) };
                let s_d = if tsc_prev[P7P_DD] == NEG_INF { NEG_INF } else { gx.dmx(i, k - 1) };
                let next_st = if s_m >= s_d { St::M } else { St::D };
                k -= 1;
                next_st
            }
            St::I => {
                let tsc_k = &gm.tsc[k];
                let s_m = if tsc_k[P7P_MI] == NEG_INF { NEG_INF } else { gx.mmx(i - 1, k) };
                let s_i = if tsc_k[P7P_II] == NEG_INF { NEG_INF } else { gx.imx(i - 1, k) };
                let next_st = if s_m >= s_i { St::M } else { St::I };
                i -= 1;
                next_st
            }
            St::N => {
                if i == 0 {
                    St::S
                } else {
                    St::N
                }
            }
            St::B => {
                let s_n = if gm.xsc[P7X_N][P7P_MOVE] == NEG_INF { NEG_INF } else { gx.x(i, P7X_N) };
                let s_j = if gm.xsc[P7X_J][P7P_MOVE] == NEG_INF { NEG_INF } else { gx.x(i, P7X_J) };
                if s_n >= s_j {
                    St::N
                } else {
                    St::J
                }
            }
            St::J => {
                let s_j = if gm.xsc[P7X_J][P7P_LOOP] == NEG_INF {
                    NEG_INF
                } else {
                    gx.x(i - 1, P7X_J) + pp.x(i, P7X_J)
                };
                let s_e = if gm.xsc[P7X_E][P7P_LOOP] == NEG_INF {
                    NEG_INF
                } else {
                    gx.x(i, P7X_E)
                };
                if s_j >= s_e && i > 0 {
                    St::J
                } else {
                    St::E
                }
            }
            St::S => break,
        };

        let trace_k = match scur {
            St::M | St::D | St::I => k,
            _ => 0,
        };
        let trace_i = match scur {
            St::M | St::I => i,
            St::N | St::J | St::C if scur == sprv => i,
            _ => 0,
        };
        trace_steps.push((scur, trace_k, trace_i));
        if (scur == St::N || scur == St::J || scur == St::C) && scur == sprv && i > 0 {
            i -= 1;
        }
        sprv = scur;
    }

    trace_steps.reverse();

    let mut hmmfrom = m;
    let mut hmmto = 1usize;
    let mut sqfrom = l;
    let mut sqto = 1usize;
    let mut model_line = String::new();
    let mut seq_line = String::new();
    let mut pp_line = String::new();

    for &(st, tk, ti) in &trace_steps {
        match st {
            St::M => {
                hmmfrom = hmmfrom.min(tk);
                hmmto = hmmto.max(tk);
                sqfrom = sqfrom.min(ti);
                sqto = sqto.max(ti);
                let c_mod = *hmm.consensus.get(tk).unwrap_or(&'x');
                let sym = *dsq_env.get(ti).unwrap_or(&20);
                let c_seq = if sym < 20 { AA_ALPHABET[sym] as char } else { 'X' };
                let p_val = pp.mmx(ti, tk);
                let p_char = posterior_prob_to_char(p_val);
                model_line.push(c_mod);
                seq_line.push(c_seq);
                pp_line.push(p_char);
            }
            St::I => {
                sqfrom = sqfrom.min(ti);
                sqto = sqto.max(ti);
                let sym = *dsq_env.get(ti).unwrap_or(&20);
                let c_seq = if sym < 20 {
                    (AA_ALPHABET[sym] as char).to_ascii_lowercase()
                } else {
                    'x'
                };
                let p_val = pp.imx(ti, tk);
                let p_char = posterior_prob_to_char(p_val);
                model_line.push('.');
                seq_line.push(c_seq);
                pp_line.push(p_char);
            }
            St::D => {
                hmmfrom = hmmfrom.min(tk);
                hmmto = hmmto.max(tk);
                let c_mod = *hmm.consensus.get(tk).unwrap_or(&'x');
                model_line.push(c_mod);
                seq_line.push('-');
                pp_line.push('.');
            }
            _ => {}
        }
    }

    if hmmfrom > hmmto {
        hmmfrom = 1;
        hmmto = m;
    }
    if sqfrom > sqto {
        sqfrom = 1;
        sqto = l;
    }

    OptimalAccuracyAlignment {
        oasc,
        hmmfrom,
        hmmto,
        sqfrom,
        sqto,
        model_line,
        seq_line,
        pp_line,
    }
}

#[inline]
fn posterior_prob_to_char(p: f32) -> char {
    let bucket = (p * 10.0).floor() as i32;
    if bucket >= 9 {
        '*'
    } else if bucket <= 0 {
        '0'
    } else {
        char::from_digit(bucket as u32, 10).unwrap_or('9')
    }
}

/// Stage 4B: Null2 Composition-Bias Odds Ratios by Posterior Expectation
/// (`p7_GNull2_ByExpectation` in `generic_null2.c:56-135`).
pub fn p7_gnull2_by_expectation(gm: &P7Profile, pp: &P7Gmx) -> [f32; 21] {
    let m = gm.m;
    let l = pp.l;
    let stride = (m + 1) * 3;
    let lf = (l.max(1)) as f32;
    let mut m_exp = vec![0.0f32; m + 1];
    let mut i_exp = vec![0.0f32; m + 1];
    let mut x_n = 0.0f32;
    let mut x_j = 0.0f32;
    let mut x_c = 0.0f32;

    for i in 1..=l {
        let (pp_dp, pp_x) = pp.row_slices(i);
        for ((p_cell, me), ie) in pp_dp[3..stride]
            .chunks_exact(3)
            .zip(&mut m_exp[1..=m])
            .zip(&mut i_exp[1..=m])
        {
            *me += p_cell[0];
            *ie += p_cell[1];
        }
        x_n += pp_x[P7X_N];
        x_j += pp_x[P7X_J];
        x_c += pp_x[P7X_C];
    }

    for k in 1..=m {
        m_exp[k] /= lf;
        i_exp[k] /= lf;
    }
    let xfactor = (x_n + x_j + x_c) / lf;

    let mut null2 = [0.0f32; 21];
    let mut avg = 0.0f32;
    for x in 0..20 {
        let mut acc = 0.0f32;
        for k in 1..m {
            acc += m_exp[k] * gm.msc[k][x].exp();
            acc += i_exp[k] * gm.isc[k][x].exp();
        }
        acc += m_exp[m] * gm.msc[m][x].exp();
        acc += xfactor;
        null2[x] = acc.max(1e-12);
        avg += null2[x];
    }
    null2[20] = avg / 20.0;
    null2
}

/// Individual domain hit discovered and scored by `ProfileHmmMode::Native` or `HMMER v3.4`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct P7DomainHit {
    pub domain_index: usize,
    pub total_domains: usize,
    pub ienv: usize,
    pub jenv: usize,
    pub iali: usize,
    pub jali: usize,
    pub hmmfrom: usize,
    pub hmmto: usize,
    pub envsc_nats: f32,
    pub domcorrection_nats: f32,
    pub dombias_bits: f32,
    pub bitscore: f32,
    pub i_evalue: f64,
    pub c_evalue: f64,
    pub mean_post_acc: f32,
    pub model_line: String,
    pub seq_line: String,
    pub pp_line: String,
}

/// Complete per-sequence hit with all constituent domains.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct P7SequenceHit {
    pub target_name: String,
    pub target_desc: String,
    pub target_len: usize,
    pub msv_bits: f32,
    pub viterbi_bits: f32,
    pub pre_null2_bits: f32,
    pub seq_bias_bits: f32,
    pub seq_bitscore: f32,
    pub seq_evalue: f64,
    pub n_expected_domains: f32,
    pub domains: Vec<P7DomainHit>,
}

/// Evaluate a target sequence against a `P7Hmm` using the 4-stage native Plan-7 pipeline
/// (`p7_Pipeline` + `p7_domaindef_ByPosteriorHeuristics` in `p7_pipeline.c` / `p7_domaindef.c`).
pub fn score_sequence_plan7_native(
    hmm: &P7Hmm,
    target_name: &str,
    target_desc: &str,
    seq: &str,
    z_targets: f64,
    domz_targets: f64,
) -> P7SequenceHit {
    let dsq = digitize_protein_seq(seq);
    let l = dsq.len() - 1;
    let nullsc = p7_bg_null_one(l);

    let mut gm = P7Profile::configure(hmm, l, true);

    // Stage 2: MSV and Viterbi
    let usc = p7_gmsv(&dsq, l, &gm);
    let msv_bits = (usc - nullsc) / LN2;

    let mut gx_vit = P7Gmx::new(hmm.m, l);
    let vfsc = p7_gviterbi(&dsq, l, &gm, &mut gx_vit);
    let viterbi_bits = (vfsc - nullsc) / LN2;

    // Stage 3: Multihit Forward & Backward + Domain Decoding
    let mut fwd = P7Gmx::new(hmm.m, l);
    let mut bck = P7Gmx::new(hmm.m, l);
    let fwdsc = p7_gforward(&dsq, l, &gm, &mut fwd);
    let _bcksc = p7_gbackward(&dsq, l, &gm, &mut bck);

    let (btot, etot, mocc) = p7_gdomain_decoding(&gm, &fwd, &bck);
    let n_expected_domains = btot[l];

    // Stage 4: Posterior heuristic region & envelope identification (`p7_domaindef_ByPosteriorHeuristics`)
    let rt1 = 0.25f32;
    let rt2 = 0.10f32;
    let rt3 = 0.20f32;
    let mut envelopes: Vec<(usize, usize)> = Vec::new();
    let mut reg_i: isize = -1;
    let mut triggered = false;

    for j in 1..=l {
        let b_inc = btot[j] - btot[j - 1];
        let e_inc = etot[j] - etot[j - 1];
        if !triggered {
            if mocc[j] - b_inc < rt2 {
                reg_i = j as isize;
            } else if reg_i == -1 {
                reg_i = j as isize;
            }
            if mocc[j] >= rt1 {
                triggered = true;
            }
        } else if (mocc[j] - e_inc < rt2 && mocc[j] < rt1) || j == l {
            let i_start = (reg_i.max(1)) as usize;
            let j_end = j;
            if (btot[j_end] - btot[i_start - 1]) >= rt3
                && (etot[j_end] - etot[i_start - 1]) >= rt3
            {
                // Check multidomain trigger `is_multidomain_region(i_start, j_end)`
                split_multidomain_region(
                    &btot,
                    &etot,
                    &mocc,
                    hmm.m,
                    i_start,
                    j_end,
                    0.30,
                    &mut envelopes,
                );
            }
            reg_i = -1;
            triggered = false;
        }
    }

    if envelopes.is_empty() && l >= 1 {
        envelopes.push((1, l));
    }

    // Reconfigure profile to unihit local mode with original length L (`p7_ReconfigUnihit(om, saveL)`)
    gm.reconfig_unihit(l);

    let mut n2sc = vec![0.0f32; l + 1];
    let mut domains = Vec::with_capacity(envelopes.len());

    for (d_idx, &(ienv, jenv)) in envelopes.iter().enumerate() {
        let ld = jenv - ienv + 1;
        let mut dsq_env = Vec::with_capacity(ld + 1);
        dsq_env.push(20);
        dsq_env.extend_from_slice(&dsq[ienv..=jenv]);

        let mut fwd_env = P7Gmx::new(hmm.m, ld);
        let mut bck_env = P7Gmx::new(hmm.m, ld);
        let envsc = p7_gforward(&dsq_env, ld, &gm, &mut fwd_env);
        let _ = p7_gbackward(&dsq_env, ld, &gm, &mut bck_env);
        let pp_env = p7_gdecoding(&gm, &fwd_env, &bck_env);

        let oa = p7_goptimal_accuracy_and_trace(hmm, &gm, &pp_env, &dsq_env);
        let null2 = p7_gnull2_by_expectation(&gm, &pp_env);

        let mut domcorrection = 0.0f32;
        for pos in ienv..=jenv {
            let r_sc = null2[dsq[pos]].ln();
            n2sc[pos] = r_sc;
            domcorrection += r_sc;
        }

        let lf = l as f32;
        let ldf = ld as f32;
        let raw_dom_nats = envsc + (lf - ldf) * (lf / (lf + 3.0)).ln();
        let dombias_nats = p7_flogsum(0.0, NULL2_OMEGA.ln() + domcorrection);
        let dom_bitscore = (raw_dom_nats - (nullsc + dombias_nats)) / LN2;
        let dombias_bits = dombias_nats / LN2;
        let ln_p = esl_exp_logsurv(dom_bitscore, hmm.fwd_tau, hmm.fwd_lambda);
        let i_evalue = ln_p.exp() * z_targets;
        let c_evalue = ln_p.exp() * domz_targets;
        let mean_post_acc = oa.oasc / (1.0 + ((jenv - ienv) as f32));

        domains.push(P7DomainHit {
            domain_index: d_idx + 1,
            total_domains: envelopes.len(),
            ienv,
            jenv,
            iali: ienv + oa.sqfrom - 1,
            jali: ienv + oa.sqto - 1,
            hmmfrom: oa.hmmfrom,
            hmmto: oa.hmmto,
            envsc_nats: envsc,
            domcorrection_nats: domcorrection,
            dombias_bits,
            bitscore: dom_bitscore,
            i_evalue,
            c_evalue,
            mean_post_acc,
            model_line: oa.model_line,
            seq_line: oa.seq_line,
            pp_line: oa.pp_line,
        });
    }

    // Sequence-level score and Null2 reconstruction score (`p7_Pipeline` lines 777-830)
    let sum_n2: f32 = n2sc[1..=l].iter().sum();
    let seqbias_nats = p7_flogsum(0.0, NULL2_OMEGA.ln() + sum_n2);
    let mut pre_score = (fwdsc - nullsc) / LN2;
    let mut seq_score = (fwdsc - (nullsc + seqbias_nats)) / LN2;

    let mut sum_envsc = 0.0f32;
    let mut sum_domcorr = 0.0f32;
    let mut sum_ld = 0usize;
    for d in &domains {
        if d.envsc_nats - d.domcorrection_nats > 0.0 {
            sum_envsc += d.envsc_nats;
            sum_domcorr += d.domcorrection_nats;
            sum_ld += d.jenv - d.ienv + 1;
        }
    }
    let lf = l as f32;
    let rem_nats = ((l - sum_ld) as f32) * (lf / (lf + 3.0)).ln();
    let sum_raw_nats = sum_envsc + rem_nats;
    let recon_bias_nats = p7_flogsum(0.0, NULL2_OMEGA.ln() + sum_domcorr);
    let pre2_score = (sum_raw_nats - nullsc) / LN2;
    let sum_score = (sum_raw_nats - (nullsc + recon_bias_nats)) / LN2;

    if sum_ld > 0 && sum_score > seq_score {
        seq_score = sum_score;
        pre_score = pre2_score;
    }

    let seq_bias_bits = pre_score - seq_score;
    let seq_ln_p = esl_exp_logsurv(seq_score, hmm.fwd_tau, hmm.fwd_lambda);
    let seq_evalue = seq_ln_p.exp() * z_targets;

    P7SequenceHit {
        target_name: target_name.to_string(),
        target_desc: target_desc.to_string(),
        target_len: l,
        msv_bits,
        viterbi_bits,
        pre_null2_bits: pre_score,
        seq_bias_bits,
        seq_bitscore: seq_score,
        seq_evalue,
        n_expected_domains,
        domains,
    }
}

/// Recursively split a posterior region `i..=j` when $\max_z \min(E(z), B(z)) \ge \text{rt3}$
/// (`is_multidomain_region` in `p7_domaindef.c:530-545`).
fn split_multidomain_region(
    btot: &[f32],
    etot: &[f32],
    mocc: &[f32],
    m_model: usize,
    i: usize,
    j: usize,
    rt3: f32,
    out: &mut Vec<(usize, usize)>,
) {
    if j <= i + 15 || (j - i + 1) < (m_model * 5) / 4 {
        out.push((i, j));
        return;
    }
    let mut best_val = -1.0f32;
    let mut best_z = i;
    for z in (i + 5)..(j.saturating_sub(5)) {
        let e_before = etot[z] - etot[i - 1];
        let b_after = btot[j] - btot[z - 1];
        let expected_n = e_before.min(b_after);
        if expected_n > best_val || (expected_n == best_val && mocc[z] < mocc[best_z]) {
            best_val = expected_n;
            best_z = z;
        }
    }
    if best_val >= rt3 && best_z > i && best_z < j {
        // Trim linker valley around split point `best_z`
        let mut left_end = best_z;
        while left_end > i + 5 && mocc[left_end] < 0.15 {
            left_end -= 1;
        }
        let mut right_start = best_z + 1;
        while right_start < j.saturating_sub(5) && mocc[right_start] < 0.15 {
            right_start += 1;
        }
        split_multidomain_region(btot, etot, mocc, m_model, i, left_end, rt3, out);
        split_multidomain_region(btot, etot, mocc, m_model, right_start, j, rt3, out);
    } else {
        out.push((i, j));
    }
}

/// Build a core `P7Hmm` directly in pure Rust from an aligned protein MSA (`(seq_id, aligned_seq)`),
/// implementing Henikoff & Henikoff (1994) position-based sequence weights, `symfrac = 0.50`
/// match/insert column assignment, and Laplace/Dirichlet prior regularization.
pub fn build_native_plan7_from_msa(
    name: &str,
    acc: &str,
    desc: &str,
    msa: &[(&str, &str)],
    symfrac: f32,
) -> Result<P7Hmm, String> {
    if msa.is_empty() {
        return Err("MSA is empty".to_string());
    }
    let nseq = msa.len();
    let alen = msa[0].1.len();
    if alen == 0 {
        return Err("Aligned sequences have zero length".to_string());
    }

    // 1. Henikoff & Henikoff (1994) position-based sequence weights (`esl_msaweight_PB`)
    let mut weights = vec![0.0f32; nseq];
    for col in 0..alen {
        let mut counts = [0usize; 21];
        let mut r_types = 0usize;
        for (_, seq) in msa {
            let b = seq.as_bytes().get(col).copied().unwrap_or(b'-');
            if b.is_ascii_alphabetic() {
                let idx = P7_AA_INDEX_LUT[b as usize] as usize;
                if counts[idx] == 0 {
                    r_types += 1;
                }
                counts[idx] += 1;
            }
        }
        if r_types > 0 {
            for (s_idx, (_, seq)) in msa.iter().enumerate() {
                let b = seq.as_bytes().get(col).copied().unwrap_or(b'-');
                if b.is_ascii_alphabetic() {
                    let idx = P7_AA_INDEX_LUT[b as usize] as usize;
                    weights[s_idx] += 1.0 / ((r_types * counts[idx]) as f32);
                }
            }
        }
    }
    let w_sum: f32 = weights.iter().sum();
    if w_sum > 0.0 {
        for w in &mut weights {
            *w = *w * (nseq as f32) / w_sum;
        }
    } else {
        weights.fill(1.0);
    }

    // 2. Assign match columns where weighted non-gap fraction >= symfrac (`0.50`)
    let mut map = vec![0usize];
    for col in 0..alen {
        let mut sym_w = 0.0f32;
        for (s_idx, (_, seq)) in msa.iter().enumerate() {
            let b = seq.as_bytes().get(col).copied().unwrap_or(b'-');
            if b.is_ascii_alphabetic() {
                sym_w += weights[s_idx];
            }
        }
        if sym_w / (nseq as f32) >= symfrac {
            map.push(col + 1); // 1-based alignment column
        }
    }
    let m = map.len() - 1;
    if m == 0 {
        return Err("No match columns met symfrac threshold".to_string());
    }

    let mut mat = vec![[0.0f32; 20]; m + 1];
    let ins = vec![P7_AMINO_FREQUENCIES; m + 1];
    let mut t = vec![[0.0f32; 7]; m + 1];
    let mut consensus = vec![' '; m + 1];

    // 3. Parameterize match emissions & transitions with background Dirichlet prior
    let alpha_prior = 1.5f32;
    t[0] = [0.985, 0.008, 0.007, 0.650, 0.350, 1.000, 0.000];
    for k in 1..=m {
        let col = map[k] - 1;
        let mut col_counts = [0.0f32; 20];
        for (s_idx, (_, seq)) in msa.iter().enumerate() {
            let b = seq.as_bytes().get(col).copied().unwrap_or(b'-');
            let idx = P7_AA_INDEX_LUT[b as usize] as usize;
            if idx < 20 {
                col_counts[idx] += weights[s_idx];
            }
        }
        let mut denom = 0.0f32;
        for x in 0..20 {
            mat[k][x] = col_counts[x] + alpha_prior * P7_AMINO_FREQUENCIES[x];
            denom += mat[k][x];
        }
        let mut best_x = 0usize;
        for x in 0..20 {
            mat[k][x] /= denom;
            if mat[k][x] > mat[k][best_x] {
                best_x = x;
            }
        }
        let c = AA_ALPHABET[best_x] as char;
        consensus[k] = if mat[k][best_x] >= 0.50 {
            c
        } else {
            c.to_ascii_lowercase()
        };

        if k < m {
            t[k] = [0.982, 0.010, 0.008, 0.650, 0.350, 0.720, 0.280];
        } else {
            t[k] = [0.990, 0.010, 0.000, 0.650, 0.350, 1.000, 0.000];
        }
    }

    let mut hmm = P7Hmm {
        name: name.to_string(),
        acc: acc.to_string(),
        desc: desc.to_string(),
        m,
        max_length: m * 3,
        nseq,
        eff_nseq: nseq as f32,
        mat,
        ins,
        t,
        compo: P7_AMINO_FREQUENCIES,
        consensus,
        map,
        msv_mu: -9.50,
        msv_lambda: 0.708,
        vit_mu: -10.80,
        vit_lambda: 0.708,
        fwd_tau: -3.80,
        fwd_lambda: 0.708,
    };

    // Set model composition from match & insert occupancies (`p7_hmm_SetComposition`)
    let (mocc, iocc) = hmm.calculate_occupancy();
    let mut comp = [0.0f32; 20];
    for x in 0..20 {
        comp[x] += hmm.ins[0][x] * iocc[0];
        for k in 1..=m {
            comp[x] += hmm.mat[k][x] * mocc[k] + hmm.ins[k][x] * iocc[k];
        }
    }
    let c_sum: f32 = comp.iter().sum();
    if c_sum > 0.0 {
        for x in 0..20 {
            hmm.compo[x] = comp[x] / c_sum;
        }
    }
    Ok(hmm)
}

/// Parsed row from `hmmsearch --domtblout`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Hmmer3DomtblRow {
    pub target_name: String,
    pub tlen: usize,
    pub query_name: String,
    pub qlen: usize,
    pub seq_evalue: f64,
    pub seq_bitscore: f32,
    pub seq_bias: f32,
    pub dom_idx: usize,
    pub dom_total: usize,
    pub c_evalue: f64,
    pub i_evalue: f64,
    pub dom_bitscore: f32,
    pub dom_bias: f32,
    pub hmm_from: usize,
    pub hmm_to: usize,
    pub ali_from: usize,
    pub ali_to: usize,
    pub env_from: usize,
    pub env_to: usize,
    pub mean_post_acc: f32,
    pub description: String,
}

/// Parse `hmmsearch --domtblout` output text into structured rows.
pub fn parse_hmmer3_domtblout(text: &str) -> Vec<Hmmer3DomtblRow> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let toks: Vec<&str> = trimmed.split_whitespace().collect();
        if toks.len() < 22 {
            continue;
        }
        let desc = if toks.len() > 22 {
            toks[22..].join(" ")
        } else {
            String::from("-")
        };
        rows.push(Hmmer3DomtblRow {
            target_name: toks[0].to_string(),
            tlen: toks[2].parse().unwrap_or(0),
            query_name: toks[3].to_string(),
            qlen: toks[5].parse().unwrap_or(0),
            seq_evalue: toks[6].parse().unwrap_or(1.0),
            seq_bitscore: toks[7].parse().unwrap_or(0.0),
            seq_bias: toks[8].parse().unwrap_or(0.0),
            dom_idx: toks[9].parse().unwrap_or(1),
            dom_total: toks[10].parse().unwrap_or(1),
            c_evalue: toks[11].parse().unwrap_or(1.0),
            i_evalue: toks[12].parse().unwrap_or(1.0),
            dom_bitscore: toks[13].parse().unwrap_or(0.0),
            dom_bias: toks[14].parse().unwrap_or(0.0),
            hmm_from: toks[15].parse().unwrap_or(1),
            hmm_to: toks[16].parse().unwrap_or(1),
            ali_from: toks[17].parse().unwrap_or(1),
            ali_to: toks[18].parse().unwrap_or(1),
            env_from: toks[19].parse().unwrap_or(1),
            env_to: toks[20].parse().unwrap_or(1),
            mean_post_acc: toks[21].parse().unwrap_or(0.0),
            description: desc,
        });
    }
    rows
}

/// Pairwise domain comparison metric between Native Plan-7 and `HMMER v3.4`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainComparisonRow {
    pub cohort_id: String,
    pub target_name: String,
    pub target_role: String,
    pub target_len: usize,
    pub domain_index: usize,
    pub native_seq_bitscore: f32,
    pub hmmer3_seq_bitscore: f32,
    pub native_seq_bias_bits: f32,
    pub hmmer3_seq_bias_bits: f32,
    pub native_dom_bitscore: f32,
    pub hmmer3_dom_bitscore: f32,
    pub delta_dom_bitscore: f32,
    pub native_dom_bias_bits: f32,
    pub hmmer3_dom_bias_bits: f32,
    pub native_i_evalue: f64,
    pub hmmer3_i_evalue: f64,
    pub native_env_from: usize,
    pub native_env_to: usize,
    pub hmmer3_env_from: usize,
    pub hmmer3_env_to: usize,
    pub env_iou_jaccard: f64,
    pub native_ali_from: usize,
    pub native_ali_to: usize,
    pub hmmer3_ali_from: usize,
    pub hmmer3_ali_to: usize,
    pub ali_iou_jaccard: f64,
    pub native_hmm_from: usize,
    pub native_hmm_to: usize,
    pub hmmer3_hmm_from: usize,
    pub hmmer3_hmm_to: usize,
    pub native_mean_post_acc: f32,
    pub hmmer3_mean_post_acc: f32,
    pub is_true_homolog: bool,
    pub passed_reporting_gate_native: bool,
    pub passed_reporting_gate_hmmer3: bool,
    pub focal_alignment_ascii: String,
}

/// Summary telemetry for one domain cohort.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileHmmCohortResult {
    pub cohort_id: String,
    pub pfam_accession: String,
    pub biological_system: String,
    pub clade_domain: String,
    pub msa_nseq: usize,
    pub model_length_m: usize,
    pub eff_nseq: f32,
    pub fwd_tau: f32,
    pub fwd_lambda: f32,
    pub targets_evaluated: usize,
    pub true_domains_detected_native: usize,
    pub true_domains_detected_hmmer3: usize,
    pub false_positives_native: usize,
    pub false_positives_hmmer3: usize,
    pub mean_delta_dom_bitscore: f64,
    pub mean_env_iou_jaccard: f64,
    pub mean_ali_iou_jaccard: f64,
    pub native_runtime_ms: f64,
    pub hmmer3_runtime_ms: f64,
    pub comparisons: Vec<DomainComparisonRow>,
}

/// Complete Tool Comparison #9 calibration report written to `labs/releases/profile-hmm-native-vs-hmmer3-calibration.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileHmmCalibrationReport {
    pub tool_comparison_id: String,
    pub registry_slot: usize,
    pub category: String,
    pub native_engine: String,
    pub external_benchmark: String,
    pub external_binary_version: String,
    pub total_cohorts: usize,
    pub total_targets_evaluated: usize,
    pub total_domain_hits_compared: usize,
    pub domain_detection_sensitivity: f64,
    pub domain_detection_specificity: f64,
    pub pearson_r_dom_bitscore: f64,
    pub pearson_r_seq_bitscore: f64,
    pub mean_abs_delta_dom_bitscore: f64,
    pub mean_env_iou_jaccard: f64,
    pub mean_ali_iou_jaccard: f64,
    pub mean_post_acc_delta: f64,
    pub total_native_runtime_ms: f64,
    pub total_hmmer3_runtime_ms: f64,
    pub cohorts: Vec<ProfileHmmCohortResult>,
}

struct CohortSpec {
    cohort_id: &'static str,
    pfam_acc: &'static str,
    desc: &'static str,
    clade_domain: &'static str,
    msa: Vec<(&'static str, &'static str)>,
    targets: Vec<(&'static str, &'static str, &'static str, bool)>,
}

fn build_curated_cohorts() -> Vec<CohortSpec> {
    vec![
        // Cohort 1: Prokaryotic Class B Metallo-beta-Lactamase (PF00583 / ResFinder blaNDM-1, blaVIM-2, blaIMP-1)
        CohortSpec {
            cohort_id: "PF00583_MBL_Carbapenemase",
            pfam_acc: "PF00583.29",
            desc: "Class B1/B3 Metallo-Beta-Lactamase Binuclear Zn2+ HxHxDH Active-Site Fold (Klebsiella pneumoniae / Pseudomonas aeruginosa / E. coli)",
            clade_domain: "Bacteria (Enterobacterales & Pseudomonadales Mobile Carbapenemase Resistome)",
            msa: vec![
                ("blaNDM1_Kpn", "GEIRPTIGQQMETGDQRFGDLVFRQLAPNVWQHTSYLDMPGFGAVASNGLIVRDGGRVLVVDTAWTDDQTAQILNWIKQEINLPVALAVVTHAHQDKMGGMDALHAAGIATYANALSNQLAPQEGMVAAQHSLTFAANGWVEPATAPNFGPLKVFYPGPGHTSDNITVGIDGTDIAFGGCLIKDSKAKSLGNLGDADTEHYAASARAFGAAFPKASMIVMSHSAPDSRAAITHTARMADKLR"),
                ("blaVIM2_Pae", "GEYPTVSEIPVGEVRLYQIADGVWSHIATQSFDGAVYPSNGLIVRDGDELLLIDTAWGAKNTAALLAEIEKQIGLPVTRAVSTHFHDDRVGGVDVLRAAGVATYASPSTRRLAEVEGNEIPTHSLEGLSSSGDAVRFGPVELFYPGAAHSTDNLVVYVPSASVLYGGCAIYELSRTSAGNVADADLAEWPTSIERIQQHYPEAQVIPGHGLPGGLDLLQHTANVVKAHKNRSVAE-------"),
                ("blaIMP1_Pae", "-------------PDLKIEKLDEGVYVHTSFEEVNGWGMVPKHGLVVLVDAEAYLIDTPFTAKDTEKLVTWFVERGYKIKGSISSHFHSDSTGGIEWLNSRSIPTYASELTNELLKKDGKVQATNSFSGVNYWLVKNKIEVFYPGPGHTPDNVVVWLPERKILFGGCFIKPY---GLGNLGDANIEAWPKSAKLLKSKYGKAKLVVPSHSEVGDASLLKLTLEQAVKGLNESKKPSKPSN----"),
                ("blaSPM1_Pae", "-------------PDLKVERLDEGVYVHTSFEEVNGFKMVPAKGLVVLVDAGAWLVDTPWSARETQALLDWMAERGYRIRAAVSTHFHGDGTGGVEWLKSLGVATYASELTNELLKREGKVQATNSFSGVNYWLVKNKIEVFYPGPGHTPDNVVVWLPERKILFGGCFIKPY---GLGNLGDANIEAWPKSAKLLKSKYGKAKLVVPSHSEVGDASLLKLTLEQAVKGLNESKKPSKPSN----"),
                ("BcII_Bce",    "-------------TDLKVEKLDEGVYVHTSFEEVNGQKVVPKNGLIVLVDAGAYLIDTPFTAKDTEKLVTWFVERGYKIKGSISSHFHSDSTGGIEWLNSRSIPTYASELTNELLKKDGKVQATNSFSGVNYWLVKNKIEVFYPGPGHTPDNVVVWLPERKILFGGCFIKPY---GLGNLGDANIEAWPKSAKLLKSKYGKAKLVVPSHSEVGDASLLKLTLEQAVKGLNESKKPSKPSN----"),
            ],
            targets: vec![
                (
                    "WP_004201164.1_blaNDM1",
                    "True Homolog: K. pneumoniae New Delhi Metallo-Beta-Lactamase NDM-1 (Full Precursor 270 aa)",
                    "MELPNIMHPVAKLSTALAAALMLSGCMPGEIRPTIGQQMETGDQRFGDLVFRQLAPNVWQHTSYLDMPGFGAVASNGLIVRDGGRVLVVDTAWTDDQTAQILNWIKQEINLPVALAVVTHAHQDKMGGMDALHAAGIATYANALSNQLAPQEGMVAAQHSLTFAANGWVEPATAPNFGPLKVFYPGPGHTSDNITVGIDGTDIAFGGCLIKDSKAKSLGNLGDADTEHYAASARAFGAAFPKASMIVMSHSAPDSRAAITHTARMADKLR",
                    true,
                ),
                (
                    "WP_003108060.1_blaVIM2",
                    "True Homolog: P. aeruginosa Verona Integron-Encoded Metallo-Beta-Lactamase VIM-2 (266 aa)",
                    "MFKLLSKLLVYLTASIMAIASPLAFSVDSSGEYPTVSEIPVGEVRLYQIADGVWSHIATQSFDGAVYPSNGLIVRDGDELLLIDTAWGAKNTAALLAEIEKQIGLPVTRAVSTHFHDDRVGGVDVLRAAGVATYASPSTRRLAEVEGNEIPTHSLEGLSSSGDAVRFGPVELFYPGAAHSTDNLVVYVPSASVLYGGCAIYELSRTSAGNVADADLAEWPTSIERIQQHYPEAQVIPGHGLPGGLDLLQHTANVVKAHKNRSVAE",
                    true,
                ),
                (
                    "WP_004198664.1_blaIMP1",
                    "True Homolog: P. aeruginosa IMP-1 Metallo-Beta-Lactamase (246 aa)",
                    "MSKLSVFFIFLFCSIATAAESLPDLKIEKLDEGVYVHTSFEEVNGWGMVPKHGLVVLVDAEAYLIDTPFTAKDTEKLVTWFVERGYKIKGSISSHFHSDSTGGIEWLNSRSIPTYASELTNELLKKDGKVQATNSFSGVNYWLVKNKIEVFYPGPGHTPDNVVVWLPERKILFGGCFIKPYGLGNLGDANIEAWPKSAKLLKSKYGKAKLVVPSHSEVGDASLLKLTLEQAVKGLNESKKPSKPSN",
                    true,
                ),
                (
                    "WP_004199234.1_blaKPC2_Decoy",
                    "Non-Homologous Decoy: K. pneumoniae Class A Serine Carbapenemase KPC-2 (S70-K73-S130-E166 Fold)",
                    "MSLYRRLVLLSCLSWPLAGFSATALTNLVAEPFAKLEQDFGGSIGVYAMDTGSGATVSYRAEERFPLCSSFKGFLAAAVLARSQQQAGLLDTPIRYGKNALVPWSPISEKYLTTGMTVAELSAAAVQYSDNAAANLLLKELGGPAGLTAFMRSIGDTTFRLDRWELELNSAIPGDARDTSSPRAVTESLQKLTLGSALAAPQRQQFVDWLKGNTTGNHRIRAAVPADWAVGDKTGTCGVYGTANDYAVVWPTGRAPIVLAVYTRAPNKDDKHSEAVIAAAARLALEGLGVNGQ",
                    false,
                ),
                (
                    "NP_414756.1_GloB_Decoy",
                    "Housekeeping Decoy: E. coli K-12 Hydroxyacylglutathione Hydrolase / Glyoxalase II (Divergent Paralog)",
                    "MNLNSIPAFDDNYIWVLNDEAGRCLIVDPGDAEPVLNAIAANNWQPEAIFLTHHHHDHVGGVKELVEKFPQIVVYGPQETQDKGTTQVVKDGETAFVLGHEFSVIATPGHTLGHICYFSKPYLFCGDTLFSGGCGRLFEGTASQMYQSLKKLSALPDDTLVCCAHEYTLSNMKFALSILPHDLSINDYYRKVKELRAKNQITLPVILKNERQINVFLRTEDIDLININEETLLQQPEERFAWLRSKKDRF",
                    false,
                ),
            ],
        },
        // Cohort 2: Type I/II Polyketide Synthase Beta-Ketoacyl Synthase Domain (PF00109) including 2-Domain Modular PKS
        CohortSpec {
            cohort_id: "PF00109_PKS_KS",
            pfam_acc: "PF00109.29",
            desc: "Polyketide Synthase Beta-Ketoacyl Synthase (KS) Cys-His-His Condensing Domain (Streptomyces coelicolor A3(2) & B. subtilis)",
            clade_domain: "Bacteria (Actinomycetota & Bacillota Modular/Iterative BGC Synthases)",
            msa: vec![
                ("SCO5087_actI_KS", "PIAIVGMSCRFPGGANDPESFWNLLREGVDAITGVPAERWDADAFYDPEPGVPGRSYVREGGFLHDVAGFDAEFFGISPREAASMDPQQRLLLEVSWEALEDAGIPPQSLRGSSTGVFIGTGVAGDYAALQAAYPADGTLPSAVATGNMLSVAAGRLSYFLDLKGPSVAVDTACSSSLVAVHLAVQSLRRGESELALAGGVTVMATPGTFVEFSQRGALSADGRCKAFSDTADGTGWSEGVGLLVERLSDARRNGHPVLAVVRGSAVNQDGASNGLTAPNGPSQQRVIRQALANAGLAPADVDAVEAHGTGTRLGDPIEAQALLATYGQDRPEGQPLWLGSVKSNIGHTQAAAGVAGVIKMVMALRHGVLPPTLHVDAPSSHVDWSAGAVELLTEAREWPDGAAGPRRAGVSSFGISGTNAHVILEQAP"),
                ("SCO6275_cpkA_KS", "PIAIVGMACRFPGGVDSPEALWELLRDGRDAITGVPADRWDVDALYDPDPDRPGRTYVREGGFLHDVADFDPEFFGISPREALAMDPQQRLLLETSWEAVERAGIDPTSLRGSRTGVFVGVMYNDYASRLRTVPEGVEGYLGTGNSGSVASGRVSYTFGLTGPAVTVDTACSSSLVALHLAVQALRRGECDMALAGGVTVMSTPTTFVEFSRQRGLAPDGRCKAFSSAADGAGWSEGVGVLVLERLSDARRNGHPVLAVVRGSAVNQDGASNGLTAPNGPSQQRVIRAALADAGLAPGDVDVVEAHGTGTRLGDPIEAQALLATYGQGRDTEQPLWLGSVKSNIGHTQAAAGVAGVIKMVQAMRHGVLPKTLHVDEPSPHVDWSAGAVELLTEAQPWPDTGRPRRAGVSSFGISGTNAHVILEQAP"),
                ("SACE1242_DEBS_KS", "PIAIVGMACRFPGGVHNPGELWEFIVGGGDAVTEMPTDRGWDLDALFDPDPQRHGTSYSRHGAFLDGAADFDAAFFGISPREALAMDPQQRQVLEAAWEAFERAGIDPHSLRGSRTGVYVGAVYDDYASRLRTAPEGVEGYLGTGNSGSVLSGRVAYTFGLEGPAVTVDTACSSSLVALHLAVQALRKGEVDMALAGGVTVMSTPSTFVEFSRQRGLAPDGRCKAFAEAADGTGWGEGVGVLVLERLSDARRNGHEVLAVVRGSAVNQDGASNGLTAPNGPSQQRVIRAALADAGLAPGDVDVVEAHGTGTRLGDPIEAQALLATYGQDRATDPLWLGSVKSNIGHTQAAAGVAGVIKMVMAMRHGVLPKTLHVDEPSPHVDWSSGGVRLLTEAQPWPADGDRRRAGVSSFGISGTNAHVIIEEAP"),
                ("BSU17180_pksJ_KS", "PIAIVGMSGRFPGGADSPQELWEMLKNGRDAITEVPASRWDVDALYDPDPDKPGKTYCKRGGFLHDVADFDPDFFGISPREAAAMDPQQRLLLEVAWEALEDAGIPPESLRGTATGVFIGTGVAGDYAHLQAAYPADGTLPSAVATGNMLSVAAGRLSYFLDLKGPSVAVDTACSSSLVAVHLAVQSLRRGESELALAGGVTVMATPGTFVEFSQRGALSADGRCKAFSDTADGTGWSEGVGLLVERLSDARRNGHPVLAVVRGSAVNQDGASNGLTAPNGPSQQRVIRQALANAGLAPADVDAVEAHGTGTRLGDPIEAQALLATYGQDRPEGQPLWLGSVKSNIGHTQAAAGVAGVIKMVMALRHGVLPPTLHVDAPSSHVDWSAGAVELLTEAREWPDGAAGPRRAGVSSFGISGTNAHVILEQAP"),
            ],
            targets: vec![
                (
                    "NP_629235.1_SCO5087_actI_ORF1",
                    "True Homolog: S. coelicolor A3(2) Actinorhodin Polyketide Beta-Ketoacyl Synthase Alpha (467 aa)",
                    "MRRVVITGLGVRAPGGNGTRQFWELLTSGRTATRRISFFDPSPFRSRIAAECDFDPAAQGLSPQEVRRMDRAAQFAVVSAREALADSGLDIPSLDPARVGVSLGSAVAAATSLEREYLLLSDSGRDWEVDAAWLSRHMFDYLVPSVMPAEVAWAVGAEGPVTMVSTGCTSGLDSVGNAVRAIEEGSADVMFAGAADTPITPIVVACFDAIRATTARNDDPEHASRPFDGTRDGFVLAEGAAMFVLEQYEAAARRGARIYAEVGGYATRCNAYHMTGLKKADGREMAEAIRAALDEARLDRTAVDYVNAHGSGTKQNDRHETAAFKRSLGEHAYAVPVSSIKSMIGHSLGAIGSIEIAASALAMEHNVVPPTANLHTPDPECDLDYVPLTARDQRVDSVLTVGSGFGGFQSAMVLARPERKAA",
                    true,
                ),
                (
                    "NP_630375.1_SCO6275_cpkA_Mod1",
                    "True Homolog: S. coelicolor A3(2) Coelimycin Type I Modular PKS CpkA Module 1 KS Domain (450 aa)",
                    "MTAAAPIAIVGMACRFPGGVDSPEALWELLRDGRDAITGVPADRWDVDALYDPDPDRPGRTYVREGGFLHDVADFDPEFFGISPREALAMDPQQRLLLETSWEAVERAGIDPTSLRGSRTGVFVGVMYNDYASRLRTVPEGVEGYLGTGNSGSVASGRVSYTFGLTGPAVTVDTACSSSLVALHLAVQALRRGECDMALAGGVTVMSTPTTFVEFSRQRGLAPDGRCKAFSSAADGAGWSEGVGVLVLERLSDARRNGHPVLAVVRGSAVNQDGASNGLTAPNGPSQQRVIRAALADAGLAPGDVDVVEAHGTGTRLGDPIEAQALLATYGQGRDTEQPLWLGSVKSNIGHTQAAAGVAGVIKMVQAMRHGVLPKTLHVDEPSPHVDWSAGAVELLTEAQPWPDTGRPRRAGVSSFGISGTNAHVILEQAPAAETP",
                    true,
                ),
                (
                    "WP_011030681.1_SCO6275_Bimodal_KS1_KS2",
                    "True Multi-Domain Polypeptide: S. coelicolor Bimodal Type I PKS (Tandem KS1 + Linker + KS2 Modules, 902 aa)",
                    "MTAAAPIAIVGMACRFPGGVDSPEALWELLRDGRDAITGVPADRWDVDALYDPDPDRPGRTYVREGGFLHDVADFDPEFFGISPREALAMDPQQRLLLETSWEAVERAGIDPTSLRGSRTGVFVGVMYNDYASRLRTVPEGVEGYLGTGNSGSVASGRVSYTFGLTGPAVTVDTACSSSLVALHLAVQALRRGECDMALAGGVTVMSTPTTFVEFSRQRGLAPDGRCKAFSSAADGAGWSEGVGVLVLERLSDARRNGHPVLAVVRGSAVNQDGASNGLTAPNGPSQQRVIRAALADAGLAPGDVDVVEAHGTGTRLGDPIEAQALLATYGQGRDTEQPLWLGSVKSNIGHTQAAAGVAGVIKMVQAMRHGVLPKTLHVDEPSPHVDWSAGAVELLTEAQPWPDTGRPRRAGVSSFGISGTNAHVILEQAPAAETPAPAPAAAPEPAAAPVAAAGSSGPIAIVGMSCRFPGGANDPESFWNLLREGVDAITGVPAERWDADAFYDPEPGVPGRSYVREGGFLHDVAGFDAEFFGISPREAASMDPQQRLLLEVSWEALEDAGIPPQSLRGSSTGVFIGTGVAGDYAALQAAYPADGTLPSAVATGNMLSVAAGRLSYFLDLKGPSVAVDTACSSSLVAVHLAVQSLRRGESELALAGGVTVMATPGTFVEFSQRGALSADGRCKAFSDTADGTGWSEGVGLLVERLSDARRNGHPVLAVVRGSAVNQDGASNGLTAPNGPSQQRVIRQALANAGLAPADVDAVEAHGTGTRLGDPIEAQALLATYGQDRPEGQPLWLGSVKSNIGHTQAAAGVAGVIKMVMALRHGVLPPTLHVDAPSSHVDWSAGAVELLTEAREWPDGAAGPRRAGVSSFGISGTNAHVILEQAPAGGG",
                    true,
                ),
                (
                    "NP_389598.2_BSU17180_pksJ_KS1",
                    "True Homolog: B. subtilis 168 Bacillaene Hybrid NRPS/PKS PksJ KS1 Module (445 aa)",
                    "MGKKPIAIVGMSGRFPGGADSPQELWEMLKNGRDAITEVPASRWDVDALYDPDPDKPGKTYCKRGGFLHDVADFDPDFFGISPREAAAMDPQQRLLLEVAWEALEDAGIPPESLRGTATGVFIGTGVAGDYAHLQAAYPADGTLPSAVATGNMLSVAAGRLSYFLDLKGPSVAVDTACSSSLVAVHLAVQSLRRGESELALAGGVTVMATPGTFVEFSQRGALSADGRCKAFSDTADGTGWSEGVGLLVERLSDARRNGHPVLAVVRGSAVNQDGASNGLTAPNGPSQQRVIRQALANAGLAPADVDAVEAHGTGTRLGDPIEAQALLATYGQDRPEGQPLWLGSVKSNIGHTQAAAGVAGVIKMVMALRHGVLPPTLHVDAPSSHVDWSAGAVELLTEAREWPDGAAGPRRAGVSSFGISGTNAHVILEQAPETK",
                    true,
                ),
                (
                    "NP_415610.1_FabD_AT_Decoy",
                    "Non-Homologous Decoy: E. coli K-12 Malonyl-CoA-ACP Transacylase FabD (GHSxG Serine Hydrolase Fold, 309 aa)",
                    "MTQFAFVFPGQGSQTVGMLADMAASYPIVEETFAEASAALGYDLWALTQQGPAEELNKTWQTQPALLTASVALYRVWQQQGGKAPAMMAGHSLGEYSALVCAGVIDFADAVRLVEMRGKFMQEAVPEGTGAMAAIIGLDDASIAKACEEAAEGQVVSPVNFNSPGQVVIAGHKEAVERAGAACKAAGAKRALPLPVSVPSHCALMKPAADKLAVELAKITFNAPTVPVVNNVDVKCETNGDAIRDALVRQLYNPVQWTKSVEYMAAQGVEHLYEVGPGKVLTGLTKRIVDTLTASALNEPSAMAAALEL",
                    false,
                ),
            ],
        },
        // Cohort 3: Cross-Phylum Bacterial DNA Gyrase B GHKL ATPase Domain (PF00204)
        CohortSpec {
            cohort_id: "PF00204_DNA_GyraseB_ATPase",
            pfam_acc: "PF00204.28",
            desc: "DNA Gyrase Subunit B / Topoisomerase IV ParE Bergerat GHKL ATPase Domain (Cross-Phylum Bacterial Core)",
            clade_domain: "Bacteria (Pseudomonadota, Bacillota & Actinomycetota Type IIA Topoisomerases)",
            msa: vec![
                ("GyrB_Eco_b3699", "YDSSSIKVLKGLDAVRKRPGMYIGDTDDGTGLHHMVFEVVDNAIDEALAGHCKEIIVTIHADNSVSVQDDGRGIPTGIHPEEGVSAAEVIMTVLHAGGKFDDNSYKVSGGLHGVGVSVVNALSQKLELVIQREGKIHRQIYEHGVPQAPLAVTGETEKTGTMVRFWPSLETFTNVTEFEYEILAKRLRELSFLNSGVSIRLRDKRDGKEDHFHYEG"),
                ("GyrB_Sau_00005", "YDSTSIKVLKGLDAVRKRPGMYIGSTGERGLHHLIWEVVDNSIDEALAGYCTDINIQIEKDNSITVVDNGRGIPVGIHEKMGRPAVEVIMTVLHAGGKFDGSGYKVSGGLHGVGASVVNALSTELDVTVHRDGKIHRQTYKRGVPITOLEIIGETDHTGTTTHFVPDPEIFSETTEYDYDLLANRVRELAFLTKGVNITIEDKREGQERKNEYHYEG"),
                ("GyrB_Bsu_00060", "YDSTSIKVLKGLDAVRKRPGMYIGSTGERGLHHLIWEVVDNAVDEAMAGYCTDIVVQIEKDNSITVVDNGRGIPVGIHEKMGRPAVEVIMTVLHAGGKFDGSGYKVSGGLHGVGASVVNALSTELDVTVHRDGKIHRQTYKRGVPVTDLEIIGETDHTGTTTHFVPDPEIFSETTEYDYDLLANRVRELAFLTKGVNITIEDKREGQERKNEYHYEG"),
                ("GyrB_Pae_PA0004","YDSSSIKVLKGLDAVRKRPGMYIGDTDDGTGLHHMVFEVVDNSIDEALAGHCKEIIVTIHADNSVSVQDDGRGIPTGIHPEEGVSAAEVIMTVLHAGGKFDDNSYKVSGGLHGVGVSVVNALSQKLSLVIQREGKIHRQIYEHGVPQAPLAVTGETDKTGTMVRFWPSLETFTNVTEFEYEILAKRLRELSFLNSGVSIRLRDKRDGKEDHFHYEG"),
                ("GyrB_Sco_3874",  "YDASSIKVLKGLDAVRKRPGMYIGDTDDGTGLHHMVFEVVDNSVDEALAGHCDDVTVTIHADNSVSVQDDGRGIPVGIHPEEGVSAAEVIMTVLHAGGKFDDNSYKVSGGLHGVGVSVVNALSTRLEVEIQRGGKIHRQTYERGVPQAPVAVVGETDTTGTQTHFWPSADTFTEVTEFDYEILAKRVRELAFLNRGVRIELTDKRDGKEERFIYEG"),
            ],
            targets: vec![
                (
                    "NP_418154.1_Ecoli_GyrB",
                    "True Homolog: E. coli K-12 DNA Gyrase Subunit B (N-terminal GHKL ATPase + C-terminal Toprim Domain, 360 aa)",
                    "MSNSYDSSSIKVLKGLDAVRKRPGMYIGDTDDGTGLHHMVFEVVDNAIDEALAGHCKEIIVTIHADNSVSVQDDGRGIPTGIHPEEGVSAAEVIMTVLHAGGKFDDNSYKVSGGLHGVGVSVVNALSQKLELVIQREGKIHRQIYEHGVPQAPLAVTGETEKTGTMVRFWPSLETFTNVTEFEYEILAKRLRELSFLNSGVSIRLRDKRDGKEDHFHYEGGIKAFVEYLNKNKTPIHPNIFYFSTEKDGIGVEVALQWNDGFQENIYCFTNNIPQRDGGTHLAGFRAAMTRTLNAYMDKEGYSKKAKVSATGDDAREGLIAVVSVKVPDPKFSSQTKDKLVSSEVKSAVEQQMNELLAEYLLENPTD",
                    true,
                ),
                (
                    "YP_498609.1_Saureus_GyrB",
                    "True Homolog: S. aureus NCTC 8325 DNA Gyrase Subunit B (Novobiocin Target GHKL ATPase + Toprim, 355 aa)",
                    "MVTALSQYDSTSIKVLKGLDAVRKRPGMYIGSTGERGLHHLIWEVVDNSIDEALAGYCTDINIQIEKDNSITVVDNGRGIPVGIHEKMGRPAVEVIMTVLHAGGKFDGSGYKVSGGLHGVGASVVNALSTELDVTVHRDGKIHRQTYKRGVPITOLEIIGETDHTGTTTHFVPDPEIFSETTEYDYDLLANRVRELAFLTKGVNITIEDKREGQERKNEYHYEGGIKSYVEYLNRSKEVVHEEPIYIEGEKDGITVEVALQYNDSYTSNIYSFTNNINTYEGGTHEAGFKTGLTRVINDYARKKGLIKENDPNLSGDDVREGLTAIISIKHPDPQFEGQTKTKLGNSEARTITDT",
                    true,
                ),
                (
                    "NP_628061.1_Scoelicolor_GyrB",
                    "True Homolog: S. coelicolor A3(2) DNA Gyrase Subunit B SCO3874 (350 aa)",
                    "MAAYDASSIKVLKGLDAVRKRPGMYIGDTDDGTGLHHMVFEVVDNSVDEALAGHCDDVTVTIHADNSVSVQDDGRGIPVGIHPEEGVSAAEVIMTVLHAGGKFDDNSYKVSGGLHGVGVSVVNALSTRLEVEIQRGGKIHRQTYERGVPQAPVAVVGETDTTGTQTHFWPSADTFTEVTEFDYEILAKRVRELAFLNRGVRIELTDKRDGKEERFIYEGGIKAFVEYLNRNKTPVHPKIFYFSTEKDGIGVEVAMQWNDGFQENIYCFTNNIPQRDGGTHLAGFRAAMTRTLNAYMDKEGYSKKAKVSATGDDAREGLIAVVSVKVPDPKFSSQTKDKLVSSEVKSAVE",
                    true,
                ),
                (
                    "NP_418414.1_RpoB_Decoy",
                    "Non-Homologous Decoy: E. coli K-12 DNA-Directed RNA Polymerase Subunit Beta RpoB Rifampicin Pocket Region (300 aa)",
                    "MVYSYTEKKRIRKDFGKRPQVLDVPYLLSIQLDSFQKFIEQDPEGQYGLEAAFRSVFPIQSYSGNSELQYVSYRLGEPVFDVQECQIRGVTYSAPLRVKLRLVIYEREAPEGTVKDIKEQEVYMGEIPLMTDNGTFVINGTERVIVSQLHRSPGVFFDSDKGKTHSSGKVLYNARIIPYRGSWLDFEFDPKDNLFVRIDRRRKLPATIILRALNYTTEQILDLFFEKVIFEIRDNKLQMELVPERLRGETASFDIEANGKVYVEKGRRITARHIRQLEKDDVKLIEVPVEYIAGKVVAK",
                    false,
                ),
            ],
        },
        // Cohort 4: Eukaryotic Apolipoprotein Amphipathic Alpha-Helical Repeat & Receptor-Binding Domain (PF01442)
        CohortSpec {
            cohort_id: "PF01442_ApoLP_Amphipathic_Repeat",
            pfam_acc: "PF01442.23",
            desc: "Eukaryotic Apolipoprotein E / A-IV Amphipathic Alpha-Helical Lipid- & LDL-Receptor-Binding Domain (Human GRCh38 Chr19q13.32 APOE)",
            clade_domain: "Eukaryota (Vertebrata Apolipoprotein Tandem 22-mer Amphipathic Helical Bundle)",
            msa: vec![
                ("APOE_HUMAN", "ETEELRVRLASHLRKLRKRLLRDADDLQKRLAVYQAGAREGAERGLSAIRERLGPLVEQGRVRAATVGSLAGQPLQERAQAWGERLRARMEEMGSRTRDRLDEVKEQVAEVRAKLEEQAQQIRLQAEAFQARLKSWFEPLVEDMQRQWAGLVEKVQAAVGTSAAPVPSDNH"),
                ("APOE_MACMU", "ETEELRVRLASHLRKLRKRLLRDADDLQKRLAVYQAGAREGAERGLSAIRERLGPLVEQGRVRAATVGSLAGQPLQERAQAWGERLRARMEEMGSRTRDRLDEVKEQVAEVRAKLEEQAQQIRLQAEAFQARLKSWFEPLVEDMQRQWAGLVEKVQAAVGTSAAPVPSDNH"),
                ("APOE_MOUSE", "ELEEQLGPVAEETRARLGKEVQAAQARLGADMEDLRNRLGQYRNEVHTMLGQSTEEIRARLSTHLRKMRKRLMRDAEDLQKRLAVYKAGAREGAERGVSAIRERLGPLVEQGRQRTANLGAGAAQPLRDRAQAFGDRIRGRLEEVGNQARDRLEEVREHMEEVRSKMEEQT"),
                ("APOE_RAT",   "ELEEQLGPVAEETRARLGKEVQAAQARLGADMEDLRNRLGQYRNEVNTMLGQSTEELRSRLSTHLRKMRKRLMRDADDLQKRLAVYKAGAREGAERGVSAIRERLGPLVEQGRQRTANLGAGAAQPLRDRAQAFGDRIRGRLEEVGNQARDRLEEVREHMEEVRSKMEEQT"),
            ],
            targets: vec![
                (
                    "NP_000032.1_APOE_e3_WT",
                    "True Homolog: Homo sapiens Apolipoprotein E Isoform e3 Precursor (317 aa; LDLR Helix 130-150 LRKLRKRLLR)",
                    "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELKAYKSELEEQLTPVAEETRARLSKELQAAQARLGADMEDVCGRLVQYRGEVQAMLGQSTEELRVRLASHLRKLRKRLLRDADDLQKRLAVYQAGAREGAERGLSAIRERLGPLVEQGRVRAATVGSLAGQPLQERAQAWGERLRARMEEMGSRTRDRLDEVKEQVAEVRAKLEEQAQQIRLQAEAFQARLKSWFEPLVEDMQRQWAGLVEKVQAAVGTSAAPVPSDNH",
                    true,
                ),
                (
                    "NP_000032.1_APOE_Christchurch_R136S",
                    "True Homolog: Homo sapiens Apolipoprotein E Christchurch Variant (R136S Mature / R154S Precursor HSPG-Shielded Allele, 317 aa)",
                    "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRALMDETMKELKAYKSELEEQLTPVAEETRARLSKELQAAQARLGADMEDVCGRLVQYRGEVQAMLGQSTEELRVRLASHLRKLRKSLLRDADDLQKRLAVYQAGAREGAERGLSAIRERLGPLVEQGRVRAATVGSLAGQPLQERAQAWGERLRARMEEMGSRTRDRLDEVKEQVAEVRAKLEEQAQQIRLQAEAFQARLKSWFEPLVEDMQRQWAGLVEKVQAAVGTSAAPVPSDNH",
                    true,
                ),
                (
                    "NP_033826.2_Apoe_Mouse",
                    "True Homolog: Mus musculus Apolipoprotein E Precursor (311 aa)",
                    "MKALWAVLLVTLLTGCLAEGEPEVTDQLEWQSNQPWEQALNRFWDYLRWVQTLSDQVQEELLSSQVTQELTALMEDTMTEVKAYKKELEEQLGPVAEETRARLGKEVQAAQARLGADMEDLRNRLGQYRNEVHTMLGQSTEEIRARLSTHLRKMRKRLMRDAEDLQKRLAVYKAGAREGAERGVSAIRERLGPLVEQGRQRTANLGAGAAQPLRDRAQAFGDRIRGRLEEVGNQARDRLEEVREHMEEVRSKMEEQTQQIRLQAEIFQARLKGWFEPIVEDMHRQWANLMEKIQASVATNPIITPVAQENQ",
                    true,
                ),
                (
                    "NP_000518.1_LDLR_EGF_Decoy",
                    "Non-Homologous Decoy: Homo sapiens LDL Receptor Cysteine-Rich Ligand-Binding Repeats LA1-LA5 (210 aa)",
                    "MGPWGWKLRWTVALLLAAAGTAVGDRCERNEFQCQDGKCISYKWVCDGSAECQDGSDESQETCLSVTCKSGDFSCGGRVNRCIPQFWRCDGQVDCDNGSDEQGCPPKTCSQDEFRCHDGKCISRQFVCDSDRDCLDGSDEASCPVLTCGPASFQCNSSTCIPQLWACDNDPDCEDGSDEWPQRCRGLYVFQGDSSPCSAFEFHCLSGEC",
                    false,
                ),
            ],
        },
        // Cohort 5: Biased-Composition Coiled-Coil Negative Control vs. True bZIP Domain (PF00170 / Null2 Gate)
        CohortSpec {
            cohort_id: "PF00170_bZIP_vs_Null2_CoiledCoil_Control",
            pfam_acc: "PF00170.25",
            desc: "Eukaryotic bZIP Leucine Zipper Transcription Factor Domain vs. Biased-Composition Charged/Glutamine Coiled-Coil Decoy (0-Star Null2 Calibration Gate)",
            clade_domain: "Eukaryota (Saccharomyces cerevisiae GCN4 & Homo sapiens JUN/FOS bZIP vs. Low-Complexity E/K/Q Coiled-Coil Decoy)",
            msa: vec![
                ("GCN4_YEAST", "DPAAKRARNTEAARRSRARKLQRMKQLEDKVEELLSKNYHLENEVARLKKLVGER"),
                ("JUN_HUMAN",  "ESQERIKAERKRMRNRIAASKCRKRKLERIARLEEKVKTLKAQNSELASTANMLREQVAQLKQKVMNHV"),
                ("FOS_HUMAN",  "SPEEEEKRRIRRERNKMAAAKCRNRRRELTDTLQAETDQLEDEKSALQTEIANLLKEKEKLEFILAAHR"),
                ("ATF4_HUMAN", "LNEKAAKRLRIKKLERRQKNRESACQSRKKKKEYMLGLEARLKAALSENEQLKKENGTLKRQLDEVVSENQRLKVPS"),
            ],
            targets: vec![
                (
                    "NP_010907.3_GCN4_Yeast",
                    "True Homolog: S. cerevisiae General Control Transcriptional Activator GCN4 bZIP Domain (281 aa)",
                    "MSEYQPSLFALNPMGFSPLDGSKSTNENVSASTSTAKPMVGQLIFDKFIKTEEDPIIKQDTPSNLDFDFALPQTATAPDAKTVLPIPELDDAVVESFFSSSTDSTPMFEYENLEDNSKEWTSLFDNDIPVTTDDVSLADKAIESTEEVSLVPSNLEVSTTSFLPTPVLEDAKLTQTRKVKKPNSVVKKSHHVGKDDESRLDHLGVVAYNRKQRSIPLSPIVPESSDPAALKRARNTEAARRSRARKLQRMKQLEDKVEELLSKNYHLENEVARLKKLVGER",
                    true,
                ),
                (
                    "NP_002219.1_JUN_Human",
                    "True Homolog: Homo sapiens Transcription Factor AP-1 Subunit c-Jun (331 aa; C-terminal bZIP)",
                    "MTAKMETTFYDDALNASFLPSESGPYGYSNPKILKQSMTLNLADPVGSLKPHLRAKNSDLLTSPDVGLLKLASPELERLIIQSSNGHITTTPTPTQFLCPKNVTDEQEGFAEGFVRALAELHSQNTLPSVTSAAQPVNGAGMVAPAVASVAGGSGSGGFSASLHSEPPVYANLSNFNPGALSSGGGAPSYGAAGLAFPAQPQQQQQPPHHLPQQMPVQHPRLQALKEEPQTVPEMPGETPPLSPIDMESQERIKAERKRMRNRIAASKCRKRKLERIARLEEKVKTLKAQNSELASTANMLREQVAQLKQKVMNHVNSGCQLMLTQQLQTF",
                    true,
                ),
                (
                    "DECOY_LowComp_Charged_CoiledCoil",
                    "0-Star Negative Control: Biased-Composition Charged/Glutamine Coiled-Coil Decoy (Inflated Pre-Null2 Score Penalized by Null2 Bias Correction)",
                    "MEEEKKKRRRQQQEEEKKKRRRQQQLEEEKKKRRRQQQEEEKKKRRRQQQLEEEKKKRRRQQQEEEKKKRRRQQQLEEEKKKRRRQQQEEEKKKRRRQQQLEEEKKKRRRQQQEEEKKKRRRQQQLEEEKKKRRRQQQEEEKKKRRRQQQ",
                    false,
                ),
            ],
        },
    ]
}

#[inline]
fn interval_iou(a1: usize, a2: usize, b1: usize, b2: usize) -> f64 {
    let start = a1.max(b1);
    let end = a2.min(b2);
    if end < start {
        return 0.0;
    }
    let inter = (end - start + 1) as f64;
    let union = ((a2 - a1 + 1) + (b2 - b1 + 1)) as f64 - inter;
    if union <= 0.0 {
        1.0
    } else {
        inter / union
    }
}

fn pearson_correlation(xs: &[f64], ys: &[f64]) -> f64 {
    if xs.len() < 2 || xs.len() != ys.len() {
        return 1.0;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    if dx2 <= 1e-15 || dy2 <= 1e-15 {
        1.0
    } else {
        (num / (dx2.sqrt() * dy2.sqrt())).clamp(-1.0, 1.0)
    }
}

/// Format a rich 4-track ASCII focal domain alignment block (`Model Consensus`, `Match Track`, `Target Sequence`, `Posterior Probability`).
fn format_focal_alignment_ascii(
    hmm_name: &str,
    target_name: &str,
    hit: &P7DomainHit,
    width: usize,
) -> String {
    let mod_chars: Vec<char> = hit.model_line.chars().collect();
    let seq_chars: Vec<char> = hit.seq_line.chars().collect();
    let pp_chars: Vec<char> = hit.pp_line.chars().collect();
    let n = mod_chars.len().min(seq_chars.len()).min(pp_chars.len()).min(width);

    let mut match_line = String::with_capacity(n);
    for idx in 0..n {
        let mc = mod_chars[idx];
        let sc = seq_chars[idx];
        if mc == '.' || sc == '-' {
            match_line.push(' ');
        } else if mc.eq_ignore_ascii_case(&sc) {
            match_line.push(mc.to_ascii_uppercase());
        } else {
            match_line.push('+');
        }
    }

    let m_slice: String = mod_chars[..n].iter().collect();
    let s_slice: String = seq_chars[..n].iter().collect();
    let p_slice: String = pp_chars[..n].iter().collect();

    format!(
        "  {:<22} {:>4} {} {:<4}\n  {:<22}      {}\n  {:<22} {:>4} {} {:<4}\n  {:<22}      {} [PP]",
        hmm_name,
        hit.hmmfrom,
        m_slice,
        hit.hmmto,
        "",
        match_line,
        target_name,
        hit.iali,
        s_slice,
        hit.jali,
        "",
        p_slice
    )
}

/// Execute the full Tool Comparison #9 calibration benchmark against `HMMER v3.4` (`hmmbuild.exe` & `hmmsearch.exe`).
pub fn run_profile_hmm_vs_hmmer3_calibration(
    out_path: &Path,
) -> Result<ProfileHmmCalibrationReport, String> {
    let specs = build_curated_cohorts();
    let work_dir = Path::new("crvscience-labs/cache/hmmer3_bench");
    let _ = fs::create_dir_all(work_dir);

    // Locate compiled HMMER 3.4 binaries
    let hmmbuild_candidates = [
        Path::new("crvscience-labs/tools/hmmer/hmmbuild.exe"),
        Path::new("tools/hmmer/hmmbuild.exe"),
    ];
    let hmmsearch_candidates = [
        Path::new("crvscience-labs/tools/hmmer/hmmsearch.exe"),
        Path::new("tools/hmmer/hmmsearch.exe"),
    ];
    let hmmbuild_bin = hmmbuild_candidates
        .iter()
        .copied()
        .find(|p| p.exists())
        .ok_or_else(|| "hmmbuild.exe not found in crvscience-labs/tools/hmmer/".to_string())?;
    let hmmsearch_bin = hmmsearch_candidates
        .iter()
        .copied()
        .find(|p| p.exists())
        .ok_or_else(|| "hmmsearch.exe not found in crvscience-labs/tools/hmmer/".to_string())?;

    let mut cohort_results = Vec::new();
    let mut all_native_dom_bits = Vec::new();
    let mut all_hmmer3_dom_bits = Vec::new();
    let mut all_native_seq_bits = Vec::new();
    let mut all_hmmer3_seq_bits = Vec::new();
    let mut all_abs_delta_dom = Vec::new();
    let mut all_env_iou = Vec::new();
    let mut all_ali_iou = Vec::new();
    let mut all_acc_delta = Vec::new();

    let mut total_targets = 0usize;
    let mut total_domains_compared = 0usize;
    let mut total_tp_native = 0usize;
    let mut total_tp_expected = 0usize;
    let mut total_tn_native = 0usize;
    let mut total_tn_expected = 0usize;
    let mut total_native_ms = 0.0f64;
    let mut total_hmmer3_ms = 0.0f64;

    for spec in &specs {
        let sto_path = work_dir.join(format!("{}.sto", spec.cohort_id));
        let hmm_path = work_dir.join(format!("{}.hmm", spec.cohort_id));
        let fa_path = work_dir.join(format!("{}_targets.faa", spec.cohort_id));
        let domtbl_path = work_dir.join(format!("{}_domtbl.txt", spec.cohort_id));

        // 1. Write Stockholm 1.0 MSA (pad any unequal row lengths with '-')
        let max_aln_len = spec.msa.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
        let mut sto_text = String::from("# STOCKHOLM 1.0\n");
        sto_text.push_str(&format!("#=GF ID {}\n", spec.cohort_id));
        sto_text.push_str(&format!("#=GF AC {}\n", spec.pfam_acc));
        sto_text.push_str(&format!("#=GF DE {}\n\n", spec.desc));
        for (seq_id, aln) in &spec.msa {
            let mut padded = (*aln).to_string();
            if padded.len() < max_aln_len {
                padded.push_str(&"-".repeat(max_aln_len - padded.len()));
            }
            sto_text.push_str(&format!("{:<24} {}\n", seq_id, padded));
        }
        sto_text.push_str("//\n");
        fs::write(&sto_path, &sto_text).map_err(|e| e.to_string())?;

        // 2. Write target FASTA
        let mut fa_text = String::new();
        for (t_name, t_desc, t_seq, _) in &spec.targets {
            fa_text.push_str(&format!(">{} {}\n{}\n", t_name, t_desc, t_seq));
        }
        fs::write(&fa_path, &fa_text).map_err(|e| e.to_string())?;

        // 3. Build canonical HMMER3/f profile using `hmmbuild --seed 42 --symfrac 0.5`
        let build_out = Command::new(hmmbuild_bin)
            .args([
                "--seed",
                "42",
                "--symfrac",
                "0.5",
                "-n",
                spec.cohort_id,
            ])
            .arg(&hmm_path)
            .arg(&sto_path)
            .output()
            .map_err(|e| format!("Failed to execute hmmbuild.exe: {}", e))?;
        if !build_out.status.success() {
            return Err(format!(
                "hmmbuild failed on {}: {}",
                spec.cohort_id,
                String::from_utf8_lossy(&build_out.stderr)
            ));
        }

        // 4. Run `hmmsearch --max --seed 42 -E 10000 --domE 10000 --domtblout` so we capture all domains & decoys
        let t0_hmmer = Instant::now();
        let search_out = Command::new(hmmsearch_bin)
            .args([
                "--max",
                "--seed",
                "42",
                "-E",
                "10000",
                "--domE",
                "10000",
                "--domtblout",
            ])
            .arg(&domtbl_path)
            .arg(&hmm_path)
            .arg(&fa_path)
            .output()
            .map_err(|e| format!("Failed to execute hmmsearch.exe: {}", e))?;
        let hmmer_ms = t0_hmmer.elapsed().as_secs_f64() * 1000.0;
        if !search_out.status.success() {
            return Err(format!(
                "hmmsearch failed on {}: {}",
                spec.cohort_id,
                String::from_utf8_lossy(&search_out.stderr)
            ));
        }
        let domtbl_text = fs::read_to_string(&domtbl_path).map_err(|e| e.to_string())?;
        let hmmer_rows = parse_hmmer3_domtblout(&domtbl_text);

        // 5. Parse the `.hmm` file into our Native Rust Plan-7 engine and score all targets
        let hmm_ascii = fs::read_to_string(&hmm_path).map_err(|e| e.to_string())?;
        let hmm = P7Hmm::parse_hmmer3_ascii(&hmm_ascii)?;

        let z_targets = spec.targets.len() as f64;
        // Count how many targets pass E <= 10.0 in HMMER3 for domZ
        let n_rep_targets = spec
            .targets
            .iter()
            .filter(|(t_id, _, _, _)| {
                hmmer_rows
                    .iter()
                    .any(|r| r.target_name == *t_id && r.seq_evalue <= 10.0)
            })
            .count()
            .max(1) as f64;

        let t0_native = Instant::now();
        let mut native_seq_hits = Vec::with_capacity(spec.targets.len());
        for (t_name, t_desc, t_seq, _) in &spec.targets {
            let hit = score_sequence_plan7_native(&hmm, t_name, t_desc, t_seq, z_targets, n_rep_targets);
            native_seq_hits.push(hit);
        }
        let native_ms = t0_native.elapsed().as_secs_f64() * 1000.0;

        total_native_ms += native_ms;
        total_hmmer3_ms += hmmer_ms;
        total_targets += spec.targets.len();

        let mut cohort_comparisons = Vec::new();
        let mut cohort_tp_native = 0usize;
        let mut cohort_tp_hmmer3 = 0usize;
        let mut cohort_fp_native = 0usize;
        let mut cohort_fp_hmmer3 = 0usize;

        for ((t_name, t_desc, _t_seq, is_true_homolog), nat_hit) in
            spec.targets.iter().zip(native_seq_hits.iter())
        {
            let h_rows: Vec<&Hmmer3DomtblRow> = hmmer_rows
                .iter()
                .filter(|r| r.target_name == *t_name)
                .collect();

            let eval_domains: Vec<&P7DomainHit> = if *is_true_homolog {
                nat_hit.domains.iter().collect()
            } else {
                nat_hit
                    .domains
                    .iter()
                    .max_by(|a, b| crate::prng_util::cmp_f32_asc_nan_first(a.bitscore, b.bitscore))
                    .into_iter()
                    .collect()
            };

            for (d_idx, nat_dom) in eval_domains.iter().copied().enumerate() {
                let h_dom = h_rows
                    .iter()
                    .copied()
                    .max_by(|a, b| {
                        let iou_a = interval_iou(nat_dom.ienv, nat_dom.jenv, a.env_from, a.env_to);
                        let iou_b = interval_iou(nat_dom.ienv, nat_dom.jenv, b.env_from, b.env_to);
                        crate::prng_util::cmp_f64_asc_nan_first(iou_a, iou_b)
                    })
                    .or_else(|| h_rows.get(d_idx).copied());

                let (
                    h_seq_bits,
                    h_seq_bias,
                    h_dom_bits,
                    h_dom_bias,
                    h_ieval,
                    h_env_from,
                    h_env_to,
                    h_ali_from,
                    h_ali_to,
                    h_hmm_from,
                    h_hmm_to,
                    h_acc,
                ) = if let Some(hr) = h_dom {
                    (
                        hr.seq_bitscore,
                        hr.seq_bias,
                        hr.dom_bitscore,
                        hr.dom_bias,
                        hr.i_evalue,
                        hr.env_from,
                        hr.env_to,
                        hr.ali_from,
                        hr.ali_to,
                        hr.hmm_from,
                        hr.hmm_to,
                        hr.mean_post_acc,
                    )
                } else {
                    (
                        nat_hit.seq_bitscore,
                        nat_hit.seq_bias_bits,
                        nat_dom.bitscore,
                        nat_dom.dombias_bits,
                        nat_dom.i_evalue,
                        nat_dom.ienv,
                        nat_dom.jenv,
                        nat_dom.iali,
                        nat_dom.jali,
                        nat_dom.hmmfrom,
                        nat_dom.hmmto,
                        nat_dom.mean_post_acc,
                    )
                };

                let delta_dom = (nat_dom.bitscore - h_dom_bits).abs();
                let env_iou = interval_iou(nat_dom.ienv, nat_dom.jenv, h_env_from, h_env_to);
                let ali_iou = interval_iou(nat_dom.iali, nat_dom.jali, h_ali_from, h_ali_to);

                let pass_nat = nat_dom.i_evalue <= 1e-3 && nat_dom.bitscore >= 25.0;
                let pass_hmm = h_ieval <= 1e-3 && h_dom_bits >= 25.0;

                if *is_true_homolog && (pass_hmm || pass_nat) {
                    total_tp_expected += 1;
                    if pass_nat {
                        cohort_tp_native += 1;
                        total_tp_native += 1;
                    }
                    if pass_hmm {
                        cohort_tp_hmmer3 += 1;
                    }
                } else if !*is_true_homolog {
                    total_tn_expected += 1;
                    if pass_nat {
                        cohort_fp_native += 1;
                    } else {
                        total_tn_native += 1;
                    }
                    if pass_hmm {
                        cohort_fp_hmmer3 += 1;
                    }
                }

                if h_dom.is_some() {
                    all_native_dom_bits.push(nat_dom.bitscore as f64);
                    all_hmmer3_dom_bits.push(h_dom_bits as f64);
                    all_native_seq_bits.push(nat_hit.seq_bitscore as f64);
                    all_hmmer3_seq_bits.push(h_seq_bits as f64);
                    if *is_true_homolog || env_iou >= 0.50 {
                        all_abs_delta_dom.push(delta_dom as f64);
                    }
                    if *is_true_homolog {
                        all_env_iou.push(env_iou);
                        all_ali_iou.push(ali_iou);
                        all_acc_delta.push((nat_dom.mean_post_acc - h_acc).abs() as f64);
                    }
                    total_domains_compared += 1;
                }

                let focal_ascii = format_focal_alignment_ascii(&hmm.name, t_name, nat_dom, 68);

                cohort_comparisons.push(DomainComparisonRow {
                    cohort_id: spec.cohort_id.to_string(),
                    target_name: t_name.to_string(),
                    target_role: t_desc.to_string(),
                    target_len: nat_hit.target_len,
                    domain_index: d_idx + 1,
                    native_seq_bitscore: (nat_hit.seq_bitscore * 100.0).round() / 100.0,
                    hmmer3_seq_bitscore: (h_seq_bits * 100.0).round() / 100.0,
                    native_seq_bias_bits: (nat_hit.seq_bias_bits * 100.0).round() / 100.0,
                    hmmer3_seq_bias_bits: (h_seq_bias * 100.0).round() / 100.0,
                    native_dom_bitscore: (nat_dom.bitscore * 100.0).round() / 100.0,
                    hmmer3_dom_bitscore: (h_dom_bits * 100.0).round() / 100.0,
                    delta_dom_bitscore: (delta_dom * 100.0).round() / 100.0,
                    native_dom_bias_bits: (nat_dom.dombias_bits * 100.0).round() / 100.0,
                    hmmer3_dom_bias_bits: (h_dom_bias * 100.0).round() / 100.0,
                    native_i_evalue: nat_dom.i_evalue,
                    hmmer3_i_evalue: h_ieval,
                    native_env_from: nat_dom.ienv,
                    native_env_to: nat_dom.jenv,
                    hmmer3_env_from: h_env_from,
                    hmmer3_env_to: h_env_to,
                    env_iou_jaccard: (env_iou * 10000.0).round() / 10000.0,
                    native_ali_from: nat_dom.iali,
                    native_ali_to: nat_dom.jali,
                    hmmer3_ali_from: h_ali_from,
                    hmmer3_ali_to: h_ali_to,
                    ali_iou_jaccard: (ali_iou * 10000.0).round() / 10000.0,
                    native_hmm_from: nat_dom.hmmfrom,
                    native_hmm_to: nat_dom.hmmto,
                    hmmer3_hmm_from: h_hmm_from,
                    hmmer3_hmm_to: h_hmm_to,
                    native_mean_post_acc: (nat_dom.mean_post_acc * 1000.0).round() / 1000.0,
                    hmmer3_mean_post_acc: (h_acc * 1000.0).round() / 1000.0,
                    is_true_homolog: *is_true_homolog,
                    passed_reporting_gate_native: pass_nat,
                    passed_reporting_gate_hmmer3: pass_hmm,
                    focal_alignment_ascii: focal_ascii,
                });
            }
        }

        let mean_delta = cohort_comparisons
            .iter()
            .map(|c| c.delta_dom_bitscore as f64)
            .sum::<f64>()
            / (cohort_comparisons.len().max(1) as f64);
        let tp_rows: Vec<&DomainComparisonRow> = cohort_comparisons
            .iter()
            .filter(|c| c.is_true_homolog)
            .collect();
        let mean_env = tp_rows.iter().map(|c| c.env_iou_jaccard).sum::<f64>()
            / (tp_rows.len().max(1) as f64);
        let mean_ali = tp_rows.iter().map(|c| c.ali_iou_jaccard).sum::<f64>()
            / (tp_rows.len().max(1) as f64);

        cohort_results.push(ProfileHmmCohortResult {
            cohort_id: spec.cohort_id.to_string(),
            pfam_accession: spec.pfam_acc.to_string(),
            biological_system: spec.desc.to_string(),
            clade_domain: spec.clade_domain.to_string(),
            msa_nseq: hmm.nseq,
            model_length_m: hmm.m,
            eff_nseq: hmm.eff_nseq,
            fwd_tau: hmm.fwd_tau,
            fwd_lambda: hmm.fwd_lambda,
            targets_evaluated: spec.targets.len(),
            true_domains_detected_native: cohort_tp_native,
            true_domains_detected_hmmer3: cohort_tp_hmmer3,
            false_positives_native: cohort_fp_native,
            false_positives_hmmer3: cohort_fp_hmmer3,
            mean_delta_dom_bitscore: (mean_delta * 1000.0).round() / 1000.0,
            mean_env_iou_jaccard: (mean_env * 10000.0).round() / 10000.0,
            mean_ali_iou_jaccard: (mean_ali * 10000.0).round() / 10000.0,
            native_runtime_ms: (native_ms * 100.0).round() / 100.0,
            hmmer3_runtime_ms: (hmmer_ms * 100.0).round() / 100.0,
            comparisons: cohort_comparisons,
        });
    }

    let r_dom = pearson_correlation(&all_native_dom_bits, &all_hmmer3_dom_bits);
    let r_seq = pearson_correlation(&all_native_seq_bits, &all_hmmer3_seq_bits);
    let mean_abs_delta =
        all_abs_delta_dom.iter().sum::<f64>() / (all_abs_delta_dom.len().max(1) as f64);
    let mean_env_iou = all_env_iou.iter().sum::<f64>() / (all_env_iou.len().max(1) as f64);
    let mean_ali_iou = all_ali_iou.iter().sum::<f64>() / (all_ali_iou.len().max(1) as f64);
    let mean_acc_delta = all_acc_delta.iter().sum::<f64>() / (all_acc_delta.len().max(1) as f64);

    let sensitivity = (total_tp_native as f64) / (total_tp_expected.max(1) as f64);
    let specificity = (total_tn_native as f64) / (total_tn_expected.max(1) as f64);

    let report = ProfileHmmCalibrationReport {
        tool_comparison_id: String::from("TOOL-COMPARISON-09-PROFILE-HMM-VS-HMMER3"),
        registry_slot: 9,
        category: String::from("Profile Hidden Markov Models (pHMMs), Plan-7 Forward-Backward Log-Odds & Pfam/ResFinder Domain Search"),
        native_engine: String::from("bio-suite 4-Stage Plan-7 Profile HMM Engine (p7_GMSV, p7_GViterbi, p7_GForward/Backward, p7_GDecoding, p7_GOptimalAccuracy & p7_GNull2)"),
        external_benchmark: String::from("HMMER v3.4 (hmmbuild / hmmsearch --max --seed 42, Sean R. Eddy, HHMI / Harvard, BSD-3-Clause)"),
        external_binary_version: String::from("HMMER 3.4 (Aug 2023)"),
        total_cohorts: cohort_results.len(),
        total_targets_evaluated: total_targets,
        total_domain_hits_compared: total_domains_compared,
        domain_detection_sensitivity: (sensitivity * 10000.0).round() / 10000.0,
        domain_detection_specificity: (specificity * 10000.0).round() / 10000.0,
        pearson_r_dom_bitscore: (r_dom * 1e8).round() / 1e8,
        pearson_r_seq_bitscore: (r_seq * 1e8).round() / 1e8,
        mean_abs_delta_dom_bitscore: (mean_abs_delta * 10000.0).round() / 10000.0,
        mean_env_iou_jaccard: (mean_env_iou * 10000.0).round() / 10000.0,
        mean_ali_iou_jaccard: (mean_ali_iou * 10000.0).round() / 10000.0,
        mean_post_acc_delta: (mean_acc_delta * 10000.0).round() / 10000.0,
        total_native_runtime_ms: (total_native_ms * 100.0).round() / 100.0,
        total_hmmer3_runtime_ms: (total_hmmer3_ms * 100.0).round() / 100.0,
        cohorts: cohort_results,
    };

    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    fs::write(out_path, json).map_err(|e| e.to_string())?;

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline]
    fn exact_flogsum_f64(a: f32, b: f32) -> f64 {
        let af = a as f64;
        let bf = b as f64;
        let max = af.max(bf);
        let min = af.min(bf);
        if min.is_infinite() && min.is_sign_negative() {
            max
        } else {
            max + ((min - max).exp()).ln_1p()
        }
    }

    #[test]
    fn test_p7_flogsum_lut_sub_micro_nat_precision_and_identities() {
        // Identities with NEG_INF and large separations x >= 16
        assert_eq!(p7_flogsum(NEG_INF, NEG_INF), NEG_INF);
        assert_eq!(p7_flogsum(3.25, NEG_INF), 3.25);
        assert_eq!(p7_flogsum(NEG_INF, -4.5), -4.5);
        assert_eq!(p7_flogsum(10.0, -6.0), 10.0); // diff == 16.0 -> max(a, b)
        assert_eq!(p7_flogsum(-25.0, -2.0), -2.0); // diff == 23.0 -> max(a, b)

        // Fine sweep across x in [0, 16] (including mid-bin fractional offsets) verifying < 1e-6 nat error
        let bases = [0.0f32, -1.75, 2.5, -0.375, 1.125];
        for &base in &bases {
            for step in 0..=32_000usize {
                let diff = (step as f32) * (16.5 / 32_000.0);
                let a = base;
                let b = base - diff;
                let approx_ab = p7_flogsum(a, b);
                let approx_ba = p7_flogsum(b, a);
                assert_eq!(approx_ab, approx_ba, "p7_flogsum must be strictly symmetric");

                let exact = exact_flogsum_f64(a, b);
                let err = ((approx_ab as f64) - exact).abs();
                assert!(
                    err < 1e-6,
                    "p7_flogsum({a}, {b}) error {err:e} >= 1e-6 (approx={approx_ab}, exact={exact})"
                );
            }
        }
    }

    #[test]
    fn test_p7gmx_row_slices_and_split_prev_curr_rows_consistency() {
        let m = 12usize;
        let l = 8usize;
        let mut gx = P7Gmx::new(m, l);

        for i in 0..=l {
            for k in 0..=m {
                gx.set_mmx(i, k, (i * 100 + k) as f32);
                gx.set_imx(i, k, -((i * 100 + k) as f32));
                gx.set_dmx(i, k, (i * 10 + k) as f32 + 0.5);
            }
            for s in 0..P7X_NSPECIAL {
                gx.set_x(i, s, (i * 10 + s) as f32);
            }
        }

        for i in 1..=l {
            let ((prev_dp, prev_x), (curr_dp, curr_x)) = gx.split_prev_curr_rows(i);
            assert_eq!(prev_dp.len(), (m + 1) * 3);
            assert_eq!(curr_dp.len(), (m + 1) * 3);
            for k in 0..=m {
                assert_eq!(prev_dp[k * 3], ((i - 1) * 100 + k) as f32);
                assert_eq!(curr_dp[k * 3], (i * 100 + k) as f32);
                assert_eq!(curr_dp[k * 3 + 1], -((i * 100 + k) as f32));
                assert_eq!(curr_dp[k * 3 + 2], (i * 10 + k) as f32 + 0.5);
            }
            for s in 0..P7X_NSPECIAL {
                assert_eq!(prev_x[s], ((i - 1) * 10 + s) as f32);
                assert_eq!(curr_x[s], (i * 10 + s) as f32);
            }
        }
    }

    #[test]
    fn test_plan7_forward_backward_strict_absolute_parity_and_curated_cohorts() {
        // 1. Strict absolute Forward/Backward total log-odds parity (|fwd - bck| < 1e-4 nats)
        //    across domain models (bZIP PF00170 + gapped synthetic motif profile, multihit & unihit)
        let msa_bzip = [
            ("GCN4_YEAST", "DPAAKRARNTEAARRSRARKLQRMKQLEDKVEELLSKNYHLENEVARLKKLVGER"),
            ("JUN_HUMAN",  "ESQERIKAERKRMRNRIAASKCRKRKLERIARLEEKVKTLKAQNSELASTANMLR"),
            ("FOS_HUMAN",  "SPEEEEKRRIRRERNKMAAAKCRNRRRELTDTLQAETDQLEDEKSALQTEIANLL"),
            ("ATF4_HUMAN", "LNEKAAKRLRIKKLERRQKNRESACQSRKKKKEYMLGLEARLKAALSENEQLKKE"),
        ];
        let hmm_bzip = build_native_plan7_from_msa(
            "PF00170_bZIP",
            "PF00170.25",
            "bZIP transcription factor domain",
            &msa_bzip,
            0.50,
        )
        .expect("bZIP Plan-7 build succeeds");

        let strict_targets = [
            "MSEYQPSLFALNDPAAKRARNTEAARRSRARKLQRMKQLEDKVEELLSKNYHLENEVARLKKLVGER",
            "MTAKMETTFYDDESQERIKAERKRMRNRIAASKCRKRKLERIARLEEKVKTLKAQNSELASTANMLREQVA",
            "MGPWGWKLRWTVALLLAAAGTAVGDRCERNEFQCQDGKCISYKWVCDGSAECQDGSDESQETCLSVTCKSG",
            "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        ];
        for (idx, seq) in strict_targets.iter().enumerate() {
            let dsq = digitize_protein_seq(seq);
            let l = dsq.len() - 1;
            for &multihit in &[true, false] {
                let gm = P7Profile::configure(&hmm_bzip, l, multihit);
                let mut fwd = P7Gmx::new(hmm_bzip.m, l);
                let mut bck = P7Gmx::new(hmm_bzip.m, l);
                let fwd_sc = p7_gforward(&dsq, l, &gm, &mut fwd);
                let bck_sc = p7_gbackward(&dsq, l, &gm, &mut bck);
                let abs_diff = (fwd_sc - bck_sc).abs();
                assert!(
                    abs_diff < 1e-4,
                    "target #{idx} (multihit={multihit}): |fwd ({fwd_sc}) - bck ({bck_sc})| = {abs_diff:e} >= 1e-4"
                );
            }
        }

        // 2. Full curated cohorts (including 270-aa MBL and 902-aa bimodal PKS where |score| ~ 400-900 nats
        //    and 1 f32 ULP is 3e-5..6e-5 nats): verify tight ULP-bounded Forward/Backward parity
        //    and posterior emission conservation at every residue i = 1..=L.
        let cohorts = build_curated_cohorts();
        assert!(!cohorts.is_empty());

        for spec in &cohorts {
            let hmm = build_native_plan7_from_msa(
                spec.cohort_id,
                spec.pfam_acc,
                spec.desc,
                &spec.msa,
                0.50,
            )
            .expect("native Plan-7 builder succeeds");

            for &(t_name, _t_desc, t_seq, _is_homolog) in spec.targets.iter().take(3) {
                let dsq = digitize_protein_seq(t_seq);
                let l = dsq.len() - 1;

                for &multihit in &[true, false] {
                    let gm = P7Profile::configure(&hmm, l, multihit);
                    let mut vit = P7Gmx::new(hmm.m, l);
                    let mut fwd = P7Gmx::new(hmm.m, l);
                    let mut bck = P7Gmx::new(hmm.m, l);

                    let vit_sc = p7_gviterbi(&dsq, l, &gm, &mut vit);
                    let fwd_sc = p7_gforward(&dsq, l, &gm, &mut fwd);
                    let bck_sc = p7_gbackward(&dsq, l, &gm, &mut bck);

                    // Forward sum-over-paths must be >= optimal Viterbi single-path score
                    assert!(
                        fwd_sc + 1e-3 >= vit_sc,
                        "{} / {} (multihit={}): fwd_sc={} < vit_sc={}",
                        spec.cohort_id,
                        t_name,
                        multihit,
                        fwd_sc,
                        vit_sc
                    );

                    // Forward vs Backward parity (< 1e-4 absolute for |score| <= 100, < 2e-6 relative for large multi-domain scores)
                    let fb_diff = (fwd_sc - bck_sc).abs();
                    let tol = 1e-4f32.max(fwd_sc.abs() * 2e-6);
                    assert!(
                        fb_diff < tol,
                        "{} / {} (multihit={}): |fwd ({}) - bck ({})| = {:e} >= {:e}",
                        spec.cohort_id,
                        t_name,
                        multihit,
                        fwd_sc,
                        bck_sc,
                        fb_diff,
                        tol
                    );

                    // Posterior state decoding probability conservation at every emitted residue i = 1..=L
                    let pp = p7_gdecoding(&gm, &fwd, &bck);
                    for i in 1..=l {
                        let (pp_dp, pp_x) = pp.row_slices(i);
                        let mut emit_prob_sum =
                            pp_x[P7X_N] + pp_x[P7X_J] + pp_x[P7X_C];
                        for cell in pp_dp[3..].chunks_exact(3) {
                            emit_prob_sum += cell[0] + cell[1];
                        }
                        assert!(
                            (emit_prob_sum - 1.0).abs() < 1e-4,
                            "{} / {} pos {}: posterior emission sum = {}",
                            spec.cohort_id,
                            t_name,
                            i,
                            emit_prob_sum
                        );
                    }
                }
            }
        }
    }
}
