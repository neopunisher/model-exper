//! Endings and loops: how close the model is to stopping, deleting its stop token,
//! and pulling it out when it falls into a loop.
//!
//! - Every [`Step`](crate::Step) carries `p_stop`, the probability the model gave its
//!   stop tokens at that step.
//! - [`Session::tokens_to_stop`](crate::Session::tokens_to_stop) runs ahead on a
//!   throwaway copy and counts the tokens before the model first tries to stop.
//! - `Session::delete_stops` deletes the next N stop tokens: each time the model samples
//!   one, the step is sampled again with every stop token banned.
//! - A [`LoopGuard`] notices when the newest tokens repeat the ones just before them.
//!   It can mark the loop, end generation, or rewind to the end of the first copy,
//!   ban the token that started the repeat, and sample hotter for a while.

use crate::kv::{Origin, Slot};

/// A stretch of generated text that repeats itself, ending at the newest token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loop {
    /// Tokens in one copy.
    pub period: usize,
    /// First slot of the first copy.
    pub start: usize,
    /// First slot that repeats the copy before it.
    pub repeat_from: usize,
    /// One past the newest slot.
    pub end: usize,
}

impl Loop {
    /// How many copies the loop has written, counting the first.
    pub fn copies(&self) -> f32 {
        (self.end - self.start) as f32 / self.period as f32
    }

    /// Tokens that only repeat earlier ones (what a rewind removes).
    pub fn repeated(&self) -> usize {
        self.end - self.repeat_from
    }
}

/// The shortest period at which the end of `tokens` repeats itself: the last `run`
/// tokens each equal the token `period` before, with `run >= max(min_run, period)` (a
/// short pattern many times, or a long one at least twice). Returns `(period, run)`,
/// with `run` counted all the way back.
pub fn find_repeat(tokens: &[u32], min_run: usize, max_period: usize) -> Option<(usize, usize)> {
    let n = tokens.len();
    for period in 1..=max_period.min(n / 2) {
        let need = min_run.max(period);
        let matches = |j: usize| j + period < n && tokens[n - 1 - j] == tokens[n - 1 - j - period];
        if (0..need).all(matches) {
            let run = (need..).take_while(|&j| matches(j)).count() + need;
            return Some((period, run));
        }
    }
    None
}

/// What a [`LoopGuard`] does when it finds a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnLoop {
    /// Report it on the step and carry on.
    Mark,
    /// End generation (`Stop::Loop`).
    Stop,
    /// Rewind to the end of the first copy, ban the token that started the repeat, and
    /// sample hotter for `hold` tokens.
    Retry,
}

#[derive(Clone, Debug)]
pub struct LoopGuard {
    pub on_loop: OnLoop,
    /// Fewest repeated tokens that count as a loop (a period longer than this must
    /// repeat once in full).
    pub min_run: usize,
    /// Longest period searched.
    pub max_period: usize,
    /// Added to the temperature at each retry, up to `max_heat` above the sampler's own.
    pub heat_step: f32,
    pub max_heat: f32,
    /// Tokens the extra heat lasts after the latest retry.
    pub hold: usize,
}

impl LoopGuard {
    pub fn new(on_loop: OnLoop) -> Self {
        Self { on_loop, min_run: 16, max_period: 128, heat_step: 0.2, max_heat: 0.6, hold: 32 }
    }

    /// A loop ending at the last slot, made only of generated tokens.
    pub fn find(&self, slots: &[Slot]) -> Option<Loop> {
        // Only the generated tail can loop; a model copying the prompt is not looping.
        let from = slots.iter().rposition(|s| s.origin != Origin::Generated).map_or(0, |i| i + 1);
        let tokens: Vec<u32> = slots[from..].iter().map(|s| s.token).collect();
        let (period, run) = find_repeat(&tokens, self.min_run, self.max_period)?;
        let end = slots.len();
        let repeat_from = end - run;
        Some(Loop { period, start: repeat_from - period, repeat_from, end })
    }

    pub fn describe(&self) -> String {
        let what = match self.on_loop {
            OnLoop::Mark => "mark".to_string(),
            OnLoop::Stop => "stop".to_string(),
            OnLoop::Retry => format!(
                "retry (rewind, then +{} temperature per loop up to +{}, for {} tokens)",
                self.heat_step, self.max_heat, self.hold
            ),
        };
        format!("{what} · a loop is {}+ repeated tokens, period up to {}", self.min_run, self.max_period)
    }
}

/// What [`Session::tokens_to_stop`](crate::Session::tokens_to_stop) saw on its run ahead.
#[derive(Clone, Debug, Default)]
pub struct Rollout {
    /// Tokens written before the stop (or before the limit).
    pub tokens: Vec<u32>,
    /// p(stop) at each step, including the one that stopped.
    pub p_stop: Vec<f32>,
    /// Whether the model tried to stop within the limit.
    pub stopped: bool,
}

/// Retry state between steps.
#[derive(Clone, Debug, Default)]
pub(crate) struct Heat {
    pub boost: f32,
    pub left: usize,
    pub ban: Option<u32>,
    /// The loop at the last step was already reported.
    pub looping: bool,
}
