//! Zero-parameter Prompt Lookup Drafter (`PromptLookupDrafter`) and exact lossless greedy
//! speculative verification wired directly to `lux_verified_core::state_machine`.

use lux_verified_core::state_machine::{
    accept_greedy, fixes_fixed, pld_config_from_args, prompt_lookup_propose, Fixes, PldConfig,
};

use crate::ModelError;

/// Deterministic first-argmax over a logit row (map D12: strict `>` breaks ties by lowest index).
pub fn argmax_first_f32(row: &[f32]) -> u32 {
    if row.is_empty() {
        return 0;
    }
    let mut best_idx = 0usize;
    let mut best_val = row[0];
    for (i, &val) in row.iter().enumerate().skip(1) {
        if val > best_val || (best_val.is_nan() && !val.is_nan()) {
            best_val = val;
            best_idx = i;
        }
    }
    best_idx as u32
}

/// Telemetry for lossless speculative decoding.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeculativeStats {
    pub total_generated_tokens: usize,
    pub total_verify_passes: usize,
    pub total_single_passes: usize,
    pub total_drafted_tokens: usize,
    pub total_accepted_tokens: usize,
}

impl SpeculativeStats {
    pub fn total_forward_passes(&self) -> usize {
        self.total_verify_passes + self.total_single_passes
    }

    pub fn mean_tokens_per_pass(&self) -> f64 {
        (self.total_generated_tokens as f64) / (self.total_forward_passes().max(1) as f64)
    }

    pub fn acceptance_rate(&self) -> f64 {
        (self.total_accepted_tokens as f64) / (self.total_drafted_tokens.max(1) as f64)
    }
}

/// Zero-parameter suffix-n-gram Prompt Lookup Drafter (PLD) backed by the formally verified
/// `lux_verified_core::state_machine::prompt_lookup_propose`.
#[derive(Clone)]
pub struct PromptLookupDrafter {
    corpus: Vec<u32>,
    cfg: PldConfig,
}

impl std::fmt::Debug for PromptLookupDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptLookupDrafter")
            .field("corpus_len", &self.corpus.len())
            .field("max_ngram", &self.cfg.max_ngram)
            .field("min_ngram", &self.cfg.min_ngram)
            .field("draft_k", &self.cfg.draft_k)
            .finish()
    }
}

impl PromptLookupDrafter {
    pub fn new(
        corpus_tokens: &[u32],
        max_ngram: usize,
        min_ngram: usize,
        draft_k: usize,
    ) -> Result<Self, ModelError> {
        let cfg = pld_config_from_args(max_ngram as i64, min_ngram as i64, draft_k as i64)
            .ok_or_else(|| ModelError::InvalidConfig("invalid PromptLookupDrafter parameters".into()))?;
        Ok(Self {
            corpus: corpus_tokens.to_vec(),
            cfg,
        })
    }

    pub fn config(&self) -> PldConfig {
        self.cfg
    }

    pub fn corpus(&self) -> &[u32] {
        &self.corpus
    }

    pub fn append_token(&mut self, token_id: u32) {
        self.corpus.push(token_id);
    }

    pub fn extend_tokens(&mut self, token_ids: &[u32]) {
        self.corpus.extend_from_slice(token_ids);
    }

    /// Returns `(draft_tokens, matched_ngram_len)` via verified `prompt_lookup_propose`.
    pub fn propose_with_confidence(
        &self,
        recent_tokens: &[u32],
        k_override: Option<usize>,
    ) -> (Vec<u32>, usize) {
        prompt_lookup_propose(
            self.cfg,
            &self.corpus,
            recent_tokens,
            k_override.map(|k| k as i64),
        )
    }

    /// Returns up to `k` drafted continuation token IDs (empty if no suffix match).
    pub fn propose(&self, recent_tokens: &[u32], k_override: Option<usize>) -> Vec<u32> {
        self.propose_with_confidence(recent_tokens, k_override).0
    }
}

/// Exact lossless greedy verification of `K` drafted tokens given `verify_logits` of flat shape
/// `[>= K + 1, vocab_size]`, delegated to `lux_verified_core::state_machine::accept_greedy`.
///
/// Under `fixes_fixed()` (`eos_in_accepted = true`), truncates immediately after the first EOS
/// token and adjusts `num_accepted = emitted.len() - 1`.
pub fn verify_greedy_draft_logits(
    draft_tokens: &[u32],
    verify_logits: &[f32],
    vocab_size: usize,
    eos_token_id: Option<u32>,
    fixes: Fixes,
) -> Result<(Vec<u32>, usize), ModelError> {
    if vocab_size == 0 {
        return Err(ModelError::InvalidConfig("vocab_size must be > 0".into()));
    }
    let k = draft_tokens.len();
    let needed_rows = k + 1;
    let needed_elems = needed_rows * vocab_size;
    if verify_logits.len() < needed_elems {
        return Err(ModelError::ShapeMismatch(
            "verify_logits shorter than (draft_tokens.len() + 1) * vocab_size",
        ));
    }

    let mut preds = Vec::with_capacity(needed_rows);
    for i in 0..needed_rows {
        let row = &verify_logits[i * vocab_size..(i + 1) * vocab_size];
        preds.push(argmax_first_f32(row));
    }

    accept_greedy(fixes, eos_token_id, draft_tokens, &preds)
        .ok_or(ModelError::ShapeMismatch("accept_greedy length precondition failed"))
}

/// Convenience wrapper using the canonical v1.0 [`fixes_fixed()`] contract.
pub fn verify_greedy_draft_logits_v10(
    draft_tokens: &[u32],
    verify_logits: &[f32],
    vocab_size: usize,
    eos_token_id: Option<u32>,
) -> Result<(Vec<u32>, usize), ModelError> {
    verify_greedy_draft_logits(
        draft_tokens,
        verify_logits,
        vocab_size,
        eos_token_id,
        fixes_fixed(),
    )
}
