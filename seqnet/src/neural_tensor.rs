//! Hybrid Continuous Neural Consensus Layer (`neural_tensor.rs`).
//!
//! Combines an 8-feature bioinformatic signal encoder with a 2-layer differentiable MLP,
//! cross-locus voucher/concordance attention bonus, and Bayesian soft-quarantine logit priors.
//! Supports online contrastive weight updates across feedback epochs and persists learned
//! weights to SQLite (`neural_weights_store`) for single-epoch warm-start convergence.
//! Optional Cargo feature `candle-backend` provides direct conversion into `candle_core::Tensor`.

use serde::{Deserialize, Serialize};

/// Number of continuous bioinformatic features fed into each Processing Neuron's consensus unit.
pub const INPUT_DIM: usize = 8;
/// Hidden dimension of the hybrid sequence evaluation MLP.
pub const HIDDEN_DIM: usize = 16;

/// 8-dimensional normalized input vector extracted per `(accession, locus)` candidate:
/// 0. `length_adequacy`: `[0, 1]` position within expected locus bp window
/// 1. `ambig_cleanliness`: `1.0 - min(1.0, ambig_fraction / 0.10)`
/// 2. `reading_frame_integrity`: `1.0` if valid ORF / rRNA structure, `0.0` if internal stops
/// 3. `gc_homogeneity`: `exp(-0.5 * gc_zscore^2)` relative to locus median GC%
/// 4. `kmer_homology_sim`: `[0, 1]` 4-mer cosine similarity to locus centroid
/// 5. `within_locus_k2p_cohesion`: `exp(-0.35 * within_locus_k2p_zscore_pos)`
/// 6. `voucher_cross_locus_link`: `[0, 1]` fraction of other loci sharing the exact specimen voucher
/// 7. `shannon_complexity`: normalized nucleotide Shannon entropy (`H / 2.0` bits)
pub type SeqFeatureVec = [f64; INPUT_DIM];

/// Serializable weights for the 2-layer consensus MLP (`8 -> 16 -> 1`) + adaptive learning state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridConsensusWeights {
    pub w1: [[f64; INPUT_DIM]; HIDDEN_DIM],
    pub b1: [f64; HIDDEN_DIM],
    pub w2: [f64; HIDDEN_DIM],
    pub b2: f64,
    /// Gain applied to historical SQLite `skepticism_prior` penalty in logit space.
    pub quarantine_prior_gain: f64,
    pub learning_rate: f64,
}

impl Default for HybridConsensusWeights {
    fn default() -> Self {
        // Calibrated decision boundary centered at weighted feature dot-product ~3.85:
        // - Clean orthologous sequences (dot ~4.7..5.3) activate p ~ 0.88..0.96
        // - Paralog/chimeric/discordant outliers (dot ~2.6..3.4) drop to p ~ 0.15..0.42 (< 0.62 gate)
        // - Previously soft-quarantined records receive `-quarantine_prior_gain * skepticism_prior`,
        //   requiring strong cohort concordance to rehabilitate.
        let base_importance: [f64; INPUT_DIM] = [0.55, 0.70, 1.15, 0.45, 0.95, 0.85, 0.50, 0.40];
        let mut w1 = [[0.0; INPUT_DIM]; HIDDEN_DIM];
        let mut b1 = [0.0; HIDDEN_DIM];
        let mut w2 = [0.0; HIDDEN_DIM];

        for h in 0..HIDDEN_DIM {
            let sign = if h % 2 == 0 { 1.0 } else { -1.0 };
            for i in 0..INPUT_DIM {
                let jitter = ((h * 7 + i * 13 + 3) as f64).sin() * 0.04;
                w1[h][i] = sign * (base_importance[i] * 0.35 + jitter);
            }
            // Center activation hyperplanes around weighted sum 3.85 (`0.35 * 3.85 = 1.3475`)
            b1[h] = -sign * 1.35;
            w2[h] = sign * 0.48;
        }

        Self {
            w1,
            b1,
            w2,
            b2: 0.15,
            quarantine_prior_gain: 1.85,
            learning_rate: 0.04,
        }
    }
}

/// Analytical L2 weight-decay coefficient applied to MLP weights (`w1`, `w2`).
pub const L2_WEIGHT_DECAY: f64 = 1e-4;
/// Global L2 Euclidean gradient-norm clip threshold preventing outlier-induced weight blowup.
pub const MAX_GRAD_L2_NORM: f64 = 2.0;

impl HybridConsensusWeights {
    /// Branch-stabilized logistic sigmoid (`x >= 0` vs. `x < 0`) immune to `exp(-x)` overflow.
    #[inline]
    fn sigmoid(x: f64) -> f64 {
        if x.is_nan() {
            return 0.5;
        }
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let ex = x.exp();
            ex / (1.0 + ex)
        }
    }

    /// Overflow-free and cancellation-free binary cross-entropy in logit domain:
    /// `max(z, 0) - y * z + ln(1 + exp(-|z|))`.
    #[inline]
    fn stable_bce_from_logit(logit: f64, target: f64) -> f64 {
        let y = if target.is_finite() {
            target.clamp(0.0, 1.0)
        } else {
            0.5
        };
        if logit.is_nan() {
            return 2.0_f64.ln();
        }
        let z = logit.clamp(-1.0e6, 1.0e6);
        z.max(0.0) - y * z + (-z.abs()).exp().ln_1p()
    }

    /// Internal forward pass returning `(raw_logit, hidden_activations)` with non-finite input guard.
    #[inline]
    fn forward_logit(&self, x: &SeqFeatureVec, skepticism_prior: f64) -> (f64, [f64; HIDDEN_DIM]) {
        let mut hidden = [0.0; HIDDEN_DIM];
        let prior = if skepticism_prior.is_finite() {
            skepticism_prior
        } else {
            0.0
        };
        let mut logit = self.b2 - self.quarantine_prior_gain * prior;

        for h in 0..HIDDEN_DIM {
            let mut z = self.b1[h];
            for i in 0..INPUT_DIM {
                let xi = if x[i].is_finite() { x[i] } else { 0.0 };
                z += self.w1[h][i] * xi;
            }
            let act = z.tanh();
            hidden[h] = act;
            logit += self.w2[h] * act;
        }

        (logit, hidden)
    }

    /// Forward pass returning `(consensus_probability, hidden_activations)`.
    pub fn forward(&self, x: &SeqFeatureVec, skepticism_prior: f64) -> (f64, [f64; HIDDEN_DIM]) {
        let (logit, hidden) = self.forward_logit(x, skepticism_prior);
        (Self::sigmoid(logit), hidden)
    }

    /// Mean binary cross-entropy of the current weights on labelled samples (no update),
    /// evaluated directly in log-logit space to prevent tail clamping saturation and `1 - p` cancellation.
    pub fn evaluate_loss(&self, samples: &[(SeqFeatureVec, f64, f64)]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0;
        let mut count = 0usize;
        for (x, prior, target) in samples {
            if !target.is_finite() || !prior.is_finite() || x.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let (logit, _) = self.forward_logit(x, *prior);
            sum += Self::stable_bce_from_logit(logit, *target);
            count += 1;
        }
        if count == 0 {
            0.0
        } else {
            sum / (count as f64)
        }
    }

    /// Online contrastive feedback step updating weights toward concordant anchors (`1.0`)
    /// and away from discordant/quarantined accessions (`0.0`) with analytical L2 weight-decay
    /// regularization and global L2 gradient-norm clipping.
    pub fn online_feedback_step(&mut self, samples: &[(SeqFeatureVec, f64, f64)]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        // Class-balanced update over finite samples: positives and negatives each contribute half
        // of the data gradient so asymmetric hard-gate cohorts cannot collapse the decision bias.
        let mut n_pos = 0usize;
        let mut n_neg = 0usize;
        for (x, prior, target) in samples {
            if !target.is_finite() || !prior.is_finite() || x.iter().any(|v| !v.is_finite()) {
                continue;
            }
            if *target >= 0.5 {
                n_pos += 1;
            } else {
                n_neg += 1;
            }
        }
        if n_pos == 0 || n_neg == 0 {
            return 0.0;
        }
        let valid_n = n_pos + n_neg;
        let w_pos = 0.5 / (n_pos as f64);
        let w_neg = 0.5 / (n_neg as f64);
        let inv_n = 1.0 / (valid_n as f64);
        let mut grad_w1 = [[0.0; INPUT_DIM]; HIDDEN_DIM];
        let mut grad_b1 = [0.0; HIDDEN_DIM];
        let mut grad_w2 = [0.0; HIDDEN_DIM];
        let mut grad_b2 = 0.0;
        let mut total_loss = 0.0;

        for (x, skep_prior, target) in samples {
            if !target.is_finite()
                || !skep_prior.is_finite()
                || x.iter().any(|v| !v.is_finite())
            {
                continue;
            }
            let y = target.clamp(0.0, 1.0);
            let (logit, hidden) = self.forward_logit(x, *skep_prior);
            let pred = Self::sigmoid(logit);
            total_loss += Self::stable_bce_from_logit(logit, y);

            let d_logit = (pred - y) * if y >= 0.5 { w_pos } else { w_neg };
            grad_b2 += d_logit;

            for h in 0..HIDDEN_DIM {
                grad_w2[h] += d_logit * hidden[h];
                let d_hidden = d_logit * self.w2[h] * (1.0 - hidden[h] * hidden[h]);
                grad_b1[h] += d_hidden;
                for i in 0..INPUT_DIM {
                    grad_w1[h][i] += d_hidden * x[i];
                }
            }
        }

        // Add analytical L2 weight-decay gradient (`d/dw [0.5 * lambda * ||w||^2] = lambda * w`)
        // to weight tensors (leaving biases unpenalized) before global L2 norm clipping.
        let mut grad_norm_sq = grad_b2 * grad_b2;
        for h in 0..HIDDEN_DIM {
            grad_w2[h] += L2_WEIGHT_DECAY * self.w2[h];
            grad_norm_sq += grad_w2[h] * grad_w2[h] + grad_b1[h] * grad_b1[h];
            for i in 0..INPUT_DIM {
                grad_w1[h][i] += L2_WEIGHT_DECAY * self.w1[h][i];
                grad_norm_sq += grad_w1[h][i] * grad_w1[h][i];
            }
        }

        let lr = if self.learning_rate.is_finite() && self.learning_rate > 0.0 {
            self.learning_rate
        } else {
            0.0
        };
        if lr > 0.0 && grad_norm_sq.is_finite() && grad_norm_sq > 0.0 {
            let grad_norm = grad_norm_sq.sqrt();
            let clip_scale = if grad_norm > MAX_GRAD_L2_NORM {
                MAX_GRAD_L2_NORM / grad_norm
            } else {
                1.0
            };
            let step = lr * clip_scale;
            for h in 0..HIDDEN_DIM {
                self.w2[h] -= step * grad_w2[h];
                self.b1[h] -= step * grad_b1[h];
                for i in 0..INPUT_DIM {
                    self.w1[h][i] -= step * grad_w1[h][i];
                }
            }
            self.b2 -= step * grad_b2;
        }

        total_loss * inv_n
    }

    /// Optional RuNIE `candle-core` tensor bridge (`--features candle-backend`).
    #[cfg(feature = "candle-backend")]
    pub fn forward_candle_batch(
        &self,
        batch: &[SeqFeatureVec],
        priors: &[f64],
    ) -> candle_core::Result<candle_core::Tensor> {
        use candle_core::{Device, Tensor};
        let dev = Device::Cpu;
        let n = batch.len();
        let flat_x: Vec<f64> = batch
            .iter()
            .flat_map(|r| r.iter().map(|&v| if v.is_finite() { v } else { 0.0 }))
            .collect();
        let x_t = Tensor::from_vec(flat_x, (n, INPUT_DIM), &dev)?;

        let mut w1_t_flat = vec![0.0; INPUT_DIM * HIDDEN_DIM];
        for i in 0..INPUT_DIM {
            for h in 0..HIDDEN_DIM {
                w1_t_flat[i * HIDDEN_DIM + h] = self.w1[h][i];
            }
        }
        let w1_t = Tensor::from_vec(w1_t_flat, (INPUT_DIM, HIDDEN_DIM), &dev)?;
        let b1_t = Tensor::from_vec(self.b1.to_vec(), (1, HIDDEN_DIM), &dev)?;
        let w2_t = Tensor::from_vec(self.w2.to_vec(), (HIDDEN_DIM, 1), &dev)?;

        let hidden = x_t.matmul(&w1_t)?.broadcast_add(&b1_t)?.tanh()?;
        let prior_shift: Vec<f64> = priors
            .iter()
            .map(|&p| {
                let pf = if p.is_finite() { p } else { 0.0 };
                self.b2 - self.quarantine_prior_gain * pf
            })
            .collect();
        let shift_t = Tensor::from_vec(prior_shift, (n, 1), &dev)?;
        let logits = hidden.matmul(&w2_t)?.broadcast_add(&shift_t)?;
        // Overflow-safe algebraic identity `sigmoid(z) = 0.5 + 0.5 * tanh(0.5 * z)`
        let half_z = (logits * 0.5)?;
        (half_z.tanh()? * 0.5)? + 0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn param_l2_distance(a: &HybridConsensusWeights, b: &HybridConsensusWeights) -> f64 {
        let mut sq = (a.b2 - b.b2).powi(2);
        for h in 0..HIDDEN_DIM {
            sq += (a.w2[h] - b.w2[h]).powi(2) + (a.b1[h] - b.b1[h]).powi(2);
            for i in 0..INPUT_DIM {
                sq += (a.w1[h][i] - b.w1[h][i]).powi(2);
            }
        }
        sq.sqrt()
    }

    #[test]
    fn sigmoid_and_forward_are_branch_stable_across_extreme_logits() {
        for &z in &[-10_000.0, -750.0, -40.0, -1.5, 0.0, 1.5, 40.0, 750.0, 10_000.0] {
            let p_pos = HybridConsensusWeights::sigmoid(z);
            let p_neg = HybridConsensusWeights::sigmoid(-z);
            assert!(p_pos.is_finite() && (0.0..=1.0).contains(&p_pos));
            assert!(p_neg.is_finite() && (0.0..=1.0).contains(&p_neg));
            assert!(
                ((p_pos + p_neg) - 1.0).abs() < 1e-15,
                "sigmoid symmetry violated at z={z}: {p_pos} + {p_neg}"
            );
        }
        assert_eq!(HybridConsensusWeights::sigmoid(-1_000.0), 0.0);
        assert_eq!(HybridConsensusWeights::sigmoid(1_000.0), 1.0);
        assert_eq!(HybridConsensusWeights::sigmoid(f64::NAN), 0.5);

        // Extreme skepticism prior driving logit < -1000 must never overflow or emit NaN.
        let net = HybridConsensusWeights::default();
        let clean: SeqFeatureVec = [0.92, 0.98, 1.0, 0.94, 0.96, 0.91, 0.80, 0.93];
        let (p_clean, _) = net.forward(&clean, 0.0);
        let (p_extreme_prior, _) = net.forward(&clean, 1_000.0);
        assert!(p_clean > 0.85 && p_clean < 1.0);
        assert!(p_extreme_prior.is_finite() && p_extreme_prior == 0.0);
    }

    #[test]
    fn evaluate_loss_log_domain_bce_matches_exact_and_avoids_tail_saturation() {
        // Moderate logits agree with probability-space BCE (up to 1-p rounding ~1e-12 at z=9.5),
        // while matching the exact analytical series z + e^-z - 0.5*e^-2z + e^-3z/3 to < 1e-14.
        for &z in &[-8.0, -2.5, -0.3, 0.0, 0.7, 3.2, 9.5] {
            for &y in &[0.0, 0.25, 1.0] {
                let p = HybridConsensusWeights::sigmoid(z);
                let ref_bce = -(y * p.ln() + (1.0 - y) * (1.0 - p).ln());
                let stable = HybridConsensusWeights::stable_bce_from_logit(z, y);
                assert!(
                    (stable - ref_bce).abs() < 1e-11,
                    "BCE mismatch at z={z}, y={y}: {stable} vs {ref_bce}"
                );
            }
        }
        let u = (-9.5_f64).exp();
        let analytic_z95 = 9.5 + u - 0.5 * u * u + (u * u * u) / 3.0;
        assert!(
            (HybridConsensusWeights::stable_bce_from_logit(9.5, 0.0) - analytic_z95).abs() < 1e-14
        );

        // Extreme misclassified logits (|z| = 500) must scale linearly (~500 nats) rather than
        // saturating at -ln(1e-7) = 16.118 or overflowing exp(500).
        let loss_pos_err = HybridConsensusWeights::stable_bce_from_logit(500.0, 0.0);
        let loss_neg_err = HybridConsensusWeights::stable_bce_from_logit(-500.0, 1.0);
        assert!((loss_pos_err - 500.0).abs() < 1e-9);
        assert!((loss_neg_err - 500.0).abs() < 1e-9);

        // Extreme well-classified logits preserve exact e^-500 (~7.12e-218) without `1 - p`
        // cancellation and decay smoothly to 0.0 beyond -750.
        let tiny_500 = (-500.0_f64).exp();
        assert!((HybridConsensusWeights::stable_bce_from_logit(500.0, 1.0) - tiny_500).abs() < 1e-230);
        assert!((HybridConsensusWeights::stable_bce_from_logit(-500.0, 0.0) - tiny_500).abs() < 1e-230);
        assert_eq!(HybridConsensusWeights::stable_bce_from_logit(800.0, 1.0), 0.0);
        assert_eq!(HybridConsensusWeights::stable_bce_from_logit(-800.0, 0.0), 0.0);

        let mut net = HybridConsensusWeights::default();
        net.b2 = -600.0;
        let samples = vec![([0.9; INPUT_DIM], 0.0, 1.0), ([0.1; INPUT_DIM], 0.0, 0.0)];
        let loss = net.evaluate_loss(&samples);
        assert!(loss.is_finite() && loss > 250.0, "expected unsuppressed log-domain loss, got {loss}");
    }

    #[test]
    fn online_feedback_step_l2_regularization_and_global_grad_clipping_resist_outliers() {
        // 1. Clean contrastive batch decreases evaluate_loss monotonically.
        let mut net = HybridConsensusWeights::default();
        let pos: SeqFeatureVec = [0.95, 0.96, 1.0, 0.91, 0.95, 0.92, 0.75, 0.90];
        let neg: SeqFeatureVec = [0.30, 0.25, 0.0, 0.35, 0.40, 0.30, 0.0, 0.45];
        let batch = vec![(pos, 0.0, 1.0), (neg, 0.4, 0.0)];
        let loss_before = net.evaluate_loss(&batch);
        let reported = net.online_feedback_step(&batch);
        let loss_after = net.evaluate_loss(&batch);
        assert!((reported - loss_before).abs() < 1e-12);
        assert!(
            loss_after < loss_before,
            "expected online contrastive step to reduce BCE ({loss_before} -> {loss_after})"
        );

        // 2. High-leverage outlier features (1e7) + corrupt NaN row must be bounded by
        //    MAX_GRAD_L2_NORM clipping without destabilizing weights or leaking NaN.
        let before_outlier = net.clone();
        let outlier_batch = vec![
            ([1.0e7, -1.0e7, 5.0e6, -5.0e6, 1.0e7, -1.0e7, 2.0e6, -2.0e6], 0.0, 1.0),
            ([-1.0e7, 1.0e7, -5.0e6, 5.0e6, -1.0e7, 1.0e7, -2.0e6, 2.0e6], 80.0, 0.0),
            ([f64::NAN; INPUT_DIM], 0.0, 1.0),
        ];
        let outlier_loss = net.online_feedback_step(&outlier_batch);
        assert!(outlier_loss.is_finite());
        let step_norm = param_l2_distance(&before_outlier, &net);
        let max_allowed = before_outlier.learning_rate * MAX_GRAD_L2_NORM + 1e-12;
        assert!(
            step_norm.is_finite() && step_norm <= max_allowed,
            "expected clipped step norm <= {max_allowed}, got {step_norm}"
        );
        let (p_check, _) = net.forward(&pos, 0.0);
        assert!(p_check.is_finite() && (0.0..=1.0).contains(&p_check));
    }

    #[cfg(feature = "candle-backend")]
    #[test]
    fn forward_candle_batch_matches_scalar_forward_and_resists_extreme_prior_overflow() {
        let net = HybridConsensusWeights::default();
        let batch: [SeqFeatureVec; 3] = [
            [0.95, 0.96, 1.0, 0.91, 0.95, 0.92, 0.75, 0.90],
            [0.30, 0.25, 0.0, 0.35, 0.40, 0.30, 0.0, 0.45],
            [0.50, 0.50, 1.0, 0.50, 0.50, 0.50, 0.50, 0.50],
        ];
        let priors = [0.0, 0.5, 1_500.0];
        let out = net
            .forward_candle_batch(&batch, &priors)
            .expect("candle batch forward")
            .flatten_all()
            .expect("flatten")
            .to_vec1::<f64>()
            .expect("vec1 f64");
        assert_eq!(out.len(), 3);
        for i in 0..3 {
            let (scalar_p, _) = net.forward(&batch[i], priors[i]);
            assert!(out[i].is_finite());
            assert!(
                (out[i] - scalar_p).abs() < 1e-12,
                "candle vs scalar mismatch at row {i}: {} vs {}",
                out[i],
                scalar_p
            );
        }
    }
}
