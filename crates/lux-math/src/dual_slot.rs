//! Min-Entropy complementary Dual-Slot mass-preserving split (`Lux.Spec.DualSlot`, map D12).
//!
//! Equations (`core/dual_slot.py`):
//! - `m_2 = min(C_b - 1, 1 / max_j pi_j) in [1, C_b - 1]`
//! - `m_1 = C_b - m_2 in [1, C_b - 1]`
//! - `alpha_i = m_2 * pi_i in [0, 1]`
//! - `P_1(i) = (1 - alpha_i) / m_1`, `P_2(i) = pi_i`
//!
//! Guarantees exact mass conservation `m_1 + m_2 = C_b`, first-argmax tie-breaking (D12),
//! and the Jensen partition-function lower bound (`DS-JENSEN-1`).

use crate::MathError;

/// Complementary convex weights and probability masses for a block of size `C_b`.
#[derive(Clone, Debug, PartialEq)]
pub struct DualSlotWeights {
    pub p1: Vec<f64>,
    pub p2: Vec<f64>,
    pub alpha: Vec<f64>,
    pub m1: f64,
    pub m2: f64,
    pub block_size: usize,
}

/// Deterministic first-argmax over `f64` (map D12).
///
/// Ties pick the lowest index (`x > best_val`). Returns `None` if empty or any element is `NaN`.
pub fn first_argmax_f64(xs: &[f64]) -> Option<usize> {
    if xs.is_empty() || xs.iter().any(|x| x.is_nan()) {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_val = xs[0];
    for (i, &x) in xs.iter().enumerate().skip(1) {
        if x > best_val {
            best_val = x;
            best_idx = i;
        }
    }
    Some(best_idx)
}

/// Numerically stable softmax in `f64`.
pub fn stable_softmax(x: &[f64]) -> Result<Vec<f64>, MathError> {
    if x.is_empty() {
        return Err(MathError::InvalidParameter("softmax input must be non-empty"));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(MathError::InvalidOrInfScale);
    }
    let max_val = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps = Vec::with_capacity(x.len());
    let mut sum = 0.0f64;
    for &v in x {
        let e = (v - max_val).exp();
        exps.push(e);
        sum += e;
    }
    for e in &mut exps {
        *e /= sum;
    }
    Ok(exps)
}

/// Computes exact Min-Entropy complementary Dual-Slot weights from per-token salience logits
/// (`core/dual_slot.py:42-85`, `DS-DEF-1`, `DS-INV-1`).
pub fn compute_dual_slot_weights(
    salience_logits: &[f64],
    tau: f64,
) -> Result<DualSlotWeights, MathError> {
    if !(tau.is_finite() && tau > 0.0) {
        return Err(MathError::InvalidParameter("tau must be finite and positive"));
    }
    let c_b = salience_logits.len();
    if c_b < 2 {
        return Err(MathError::InvalidParameter("Dual-Slot requires block_size C_b >= 2"));
    }
    let scaled: Vec<f64> = salience_logits.iter().map(|&v| v / tau).collect();
    let pi = stable_softmax(&scaled)?;
    let pi_max = pi.iter().copied().fold(0.0f64, f64::max);

    let c_minus_1 = (c_b - 1) as f64;
    let m2_raw = (1.0 / pi_max.max(1e-15)).min(c_minus_1).clamp(1.0, c_minus_1);

    let mut alpha = Vec::with_capacity(c_b);
    let mut m2_exact = 0.0f64;
    let mut m1_exact = 0.0f64;
    for &p in &pi {
        let a = (m2_raw * p).clamp(0.0, 1.0);
        alpha.push(a);
        m2_exact += a;
        m1_exact += 1.0 - a;
    }
    let p1: Vec<f64> = alpha.iter().map(|&a| (1.0 - a) / m1_exact).collect();

    Ok(DualSlotWeights {
        p1,
        p2: pi,
        alpha,
        m1: m1_exact,
        m2: m2_exact,
        block_size: c_b,
    })
}

/// Hard 1-peak complementary split (`m2 = 1`, `m1 = C_b - 1`) returning `(weights, peak_offset_u8)`
/// with first-argmax tie-breaking (map D12, `DS-HARD-1`).
pub fn hard_one_peak_weights(salience_scores: &[f64]) -> Result<(DualSlotWeights, u8), MathError> {
    let c_b = salience_scores.len();
    if c_b < 2 {
        return Err(MathError::InvalidParameter("Hard 1-peak requires C_b >= 2"));
    }
    if c_b > 256 {
        return Err(MathError::InvalidParameter("uint8 local peak offset requires C_b <= 256"));
    }
    let peak_idx = first_argmax_f64(salience_scores)
        .ok_or(MathError::InvalidParameter("salience_scores must not contain NaN"))?;

    let mut alpha = vec![0.0f64; c_b];
    alpha[peak_idx] = 1.0;
    let m1 = (c_b - 1) as f64;
    let m2 = 1.0f64;
    let p1: Vec<f64> = alpha.iter().map(|&a| (1.0 - a) / m1).collect();
    let p2 = alpha.clone();

    Ok((
        DualSlotWeights {
            p1,
            p2,
            alpha,
            m1,
            m2,
            block_size: c_b,
        },
        peak_idx as u8,
    ))
}

/// Computes exact `Delta LSE = LSE_exact(s) - log(m1 * exp(s1) + m2 * exp(s2))` (`DS-JENSEN-1`).
///
/// Whenever `s1 = sum_i P1(i) * s_i` and `s2 = sum_i P2(i) * s_i` with `m1 * P1(i) + m2 * P2(i) = 1`,
/// Jensen's inequality guarantees `Delta LSE >= 0` (up to floating-point rounding).
pub fn exact_lse_error_dual_slot(
    exact_logits: &[f64],
    slot1_logit: f64,
    slot2_logit: f64,
    m1: f64,
    m2: f64,
) -> Result<f64, MathError> {
    if exact_logits.is_empty() {
        return Err(MathError::InvalidParameter("exact_logits must be non-empty"));
    }
    if !(m1 > 0.0 && m2 > 0.0 && m1.is_finite() && m2.is_finite()) {
        return Err(MathError::InvalidParameter("m1 and m2 must be positive and finite"));
    }
    let s_max = exact_logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = exact_logits.iter().map(|&s| (s - s_max).exp()).sum();
    let lse_exact = s_max + sum_exp.ln();

    let t1 = slot1_logit + m1.ln();
    let t2 = slot2_logit + m2.ln();
    let m_pair = t1.max(t2);
    let lse_approx = m_pair + ((t1 - m_pair).exp() + (t2 - m_pair).exp()).ln();
    Ok(lse_exact - lse_approx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_slot_mass_conservation_and_simplex_invariants() {
        let logits = [0.2, -1.5, 4.7, 0.1, 1.3, -0.4, 2.2, 0.0];
        let w = compute_dual_slot_weights(&logits, 0.8).unwrap();
        assert_eq!(w.block_size, 8);
        assert!((w.m1 + w.m2 - 8.0).abs() < 1e-12);
        assert!(w.m1 >= 1.0 - 1e-12 && w.m1 <= 7.0 + 1e-12);
        assert!(w.m2 >= 1.0 - 1e-12 && w.m2 <= 7.0 + 1e-12);
        assert!((w.p1.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((w.p2.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for i in 0..8 {
            assert!(w.alpha[i] >= 0.0 && w.alpha[i] <= 1.0);
            assert!((w.m1 * w.p1[i] + w.m2 * w.p2[i] - 1.0).abs() < 1e-12);
            assert!((w.p2[i] - w.alpha[i] / w.m2).abs() < 1e-12);
        }
    }

    #[test]
    fn hard_one_peak_first_argmax_d12() {
        // Tie at indices 1 and 3 -> D12 requires first-argmax (index 1)
        let (w, peak) = hard_one_peak_weights(&[0.5, 3.0, 2.0, 3.0]).unwrap();
        assert_eq!(peak, 1);
        assert!((w.m1 - 3.0).abs() < 1e-15);
        assert!((w.m2 - 1.0).abs() < 1e-15);
        assert!((w.p2[1] - 1.0).abs() < 1e-15);
        assert!((w.p1[1] - 0.0).abs() < 1e-15);
        assert!((w.p1[0] - 1.0 / 3.0).abs() < 1e-15);
        assert!(hard_one_peak_weights(&[1.0, f64::NAN]).is_err());
    }

    #[test]
    fn jensen_lower_bound_holds_across_regimes() {
        let salience = [0.1, 5.0, -0.5, 0.2, 2.1, -1.0];
        let query_logits = [-2.0, 3.5, 1.2, 4.1, -0.8, 0.3];
        let w = compute_dual_slot_weights(&salience, 1.0).unwrap();
        let s1: f64 = w.p1.iter().zip(query_logits.iter()).map(|(p, s)| p * s).sum();
        let s2: f64 = w.p2.iter().zip(query_logits.iter()).map(|(p, s)| p * s).sum();
        let delta_lse = exact_lse_error_dual_slot(&query_logits, s1, s2, w.m1, w.m2).unwrap();
        assert!(delta_lse >= -1e-12, "Jensen violated: delta_lse={delta_lse}");

        let (wh, _) = hard_one_peak_weights(&salience).unwrap();
        let hs1: f64 = wh.p1.iter().zip(query_logits.iter()).map(|(p, s)| p * s).sum();
        let hs2: f64 = wh.p2.iter().zip(query_logits.iter()).map(|(p, s)| p * s).sum();
        let h_delta = exact_lse_error_dual_slot(&query_logits, hs1, hs2, wh.m1, wh.m2).unwrap();
        assert!(h_delta >= -1e-12, "Hard-peak Jensen violated: {h_delta}");
    }
}
