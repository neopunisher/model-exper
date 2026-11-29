//! Thinking effort for models with `<think>` blocks (Qwen3 and other reasoning models).
//!
//! A [`ThinkBudget`] watches the open think block while the model samples:
//! - **cap** (`max`): when a block reaches `max` tokens, the model is made to write
//!   `closing` and then `</think>`, and answers from there (Qwen3's report caps thinking
//!   the same way, with a closing phrase).
//! - **floor** (`min`): when the model tries to close the block, or end its reply,
//!   before `min` tokens, it gets `nudge` ("Wait,") instead and keeps thinking, as in
//!   s1's budget forcing.
//! - **bias**: added to the `</think>` logit while thinking; positive closes sooner.
//!
//! [`ThinkBudget::with_effort`] sets all three from one number in 0..=1, which is
//! what `:think effort` and the playground's slider use.

use std::collections::VecDeque;

use anyhow::Result;

use crate::hooks::{Hook, StepCtx};
use crate::kv::Slot;
use crate::tokens::Tok;

#[derive(Clone, Debug)]
pub struct ThinkBudget {
    /// `<think>` and `</think>` token ids.
    pub open: u32,
    pub close: u32,
    /// End-of-reply tokens: inside a think block they count as trying to stop.
    pub eos: Vec<u32>,
    /// Fewest tokens a think block may have (0 = no floor).
    pub min: usize,
    /// Most tokens a think block may have (`None` = no cap).
    pub max: Option<usize>,
    /// Added to the `</think>` logit while a block is open.
    pub bias: f32,
    /// Fed instead of an early close.
    pub nudge: Vec<u32>,
    /// Fed before the forced `</think>` at the cap.
    pub closing: Vec<u32>,
    /// The effort this was set from, if any (for display).
    pub effort: Option<f32>,
    /// Times the current block was nudged, and whether it hit the cap.
    pub nudges: usize,
    pub capped: bool,
    queue: VecDeque<u32>,
}

impl ThinkBudget {
    pub fn new(open: u32, close: u32, eos: Vec<u32>) -> Self {
        Self {
            open,
            close,
            eos,
            min: 0,
            max: None,
            bias: 0.0,
            nudge: Vec::new(),
            closing: Vec::new(),
            effort: None,
            nudges: 0,
            capped: false,
            queue: VecDeque::new(),
        }
    }

    /// For a tokenizer with `<think>` and `</think>` tokens; `None` if it has neither.
    pub fn for_tok(tok: &Tok) -> Result<Option<Self>> {
        let (Some(open), Some(close)) = (tok.id("<think>"), tok.id("</think>")) else { return Ok(None) };
        let mut b = Self::new(open, close, tok.eos.clone());
        b.nudge = tok.encode("\nWait,", false)?;
        b.closing = tok.encode("\n\nThat is enough thinking; time to answer.\n", false)?;
        Ok(Some(b))
    }

    /// Effort 0..=1 (low thinks briefly, 1 thinks long):
    /// - cap: 32 · 2^(7e) tokens (32 at 0, about 360 at 0.5, 4096 at 1), none at 0.95 and up;
    /// - floor: none up to 0.5, then rising to a quarter of the cap (1024 when uncapped);
    /// - bias on `</think>`: +2 at 0 down to −2 at 1.
    pub fn with_effort(mut self, effort: f32) -> Self {
        let e = effort.clamp(0.0, 1.0);
        let cap = (32.0 * 2f32.powf(7.0 * e)).round() as usize;
        self.max = (e < 0.95).then_some(cap);
        let ramp = ((e - 0.5) / 0.5).clamp(0.0, 1.0);
        self.min = match self.max {
            Some(m) => (m as f32 * 0.25 * ramp).round() as usize,
            None => 1024,
        };
        self.bias = 4.0 * (0.5 - e);
        self.effort = Some(e);
        self
    }

    /// Tokens in the think block open at the end of `slots`, or `None` if none is open.
    pub fn thinking_len(&self, slots: &[Slot]) -> Option<usize> {
        let last = slots.iter().rposition(|s| s.token == self.open || s.token == self.close)?;
        (slots[last].token == self.open).then(|| slots.len() - last - 1)
    }

    /// Length of the most recent think block and whether it is closed.
    pub fn last_block(&self, slots: &[Slot]) -> Option<(usize, bool)> {
        let open = slots.iter().rposition(|s| s.token == self.open)?;
        let close = slots[open..].iter().position(|s| s.token == self.close);
        Some(match close {
            Some(c) => (c - 1, true),
            None => (slots.len() - open - 1, false),
        })
    }

    pub fn describe(&self) -> String {
        let max = self.max.map(|m| m.to_string()).unwrap_or_else(|| "none".into());
        let effort = self.effort.map(|e| format!("effort {e:.2}: ")).unwrap_or_default();
        format!("{effort}floor {} tokens, cap {max}, </think> bias {:+.1}", self.min, self.bias)
    }
}

impl Hook for ThinkBudget {
    fn logits(&mut self, ctx: &StepCtx<'_>, logits: &mut [f32]) -> Result<()> {
        if self.queue.is_empty()
            && self.thinking_len(ctx.slots).is_some()
            && let Some(l) = logits.get_mut(self.close as usize)
        {
            *l += self.bias;
        }
        Ok(())
    }

    fn token(&mut self, ctx: &StepCtx<'_>, token: u32) -> Result<u32> {
        if let Some(t) = self.queue.pop_front() {
            return Ok(t);
        }
        let Some(n) = self.thinking_len(ctx.slots) else { return Ok(token) };
        if n == 0 {
            self.nudges = 0;
            self.capped = false;
        }
        if self.max.is_some_and(|m| n >= m) {
            self.capped = true;
            self.queue.extend(self.closing.iter().copied());
            self.queue.push_back(self.close);
            return Ok(self.queue.pop_front().unwrap_or(self.close));
        }
        let ending = token == self.close || self.eos.contains(&token);
        if ending && n < self.min && !self.nudge.is_empty() {
            self.nudges += 1;
            self.queue.extend(self.nudge.iter().copied());
            return Ok(self.queue.pop_front().unwrap_or(token));
        }
        // Never end the reply with a think block still open: close it instead.
        if self.eos.contains(&token) {
            return Ok(self.close);
        }
        Ok(token)
    }
}
