//! The generation loop, and context edits you can make between any two tokens.
//!
//! Every edit comes in two strengths ([`Mode`]):
//! - `Splice` changes the cache in place. Slots after the edit keep the keys/values
//!   they were computed with, re-rotated to their new positions, so they still carry
//!   traces of deleted text and have never seen inserted text. Cheap.
//! - `Exact` recomputes every slot after the edit, so the cache is exactly what a
//!   fresh run over the edited context would produce. Costs one prefill of the tail.
//!
//! The gap between the two is itself an experiment: how much does the rest of the
//! context remember of what you removed?

use std::ops::Range;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{IndexOp, Tensor};

use crate::hooks::{Capture, Hook, HookCtx, Phase, Site, StepCtx};
use crate::kv::{KvCache, Origin, Reposition, Slot};
use crate::model::Model;
use crate::sampling::{Sampler, prob_of, top_k};
use crate::steering::{Steer, SteerHook};
use crate::stops::{Heat, Loop, LoopGuard, OnLoop, Rollout};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    #[default]
    Splice,
    Exact,
}

/// A slot to add to the context.
#[derive(Clone, Debug)]
pub struct SlotSpec {
    pub token: u32,
    /// Custom input embedding (hidden,), used instead of the token's.
    pub embed: Option<Tensor>,
    pub origin: Origin,
    pub visible: bool,
    /// Explicit position; `None` continues from the previous slot.
    pub pos: Option<i64>,
}

impl SlotSpec {
    pub fn token(token: u32, origin: Origin) -> Self {
        Self { token, embed: None, origin, visible: true, pos: None }
    }

    /// A soft token: run `embed` (hidden,) through the model, shown as `shown`.
    pub fn soft(embed: Tensor, shown: u32) -> Self {
        Self { token: shown, embed: Some(embed), origin: Origin::Soft, visible: true, pos: None }
    }

    fn from_slot(s: &Slot) -> Self {
        Self { token: s.token, embed: s.embed.clone(), origin: s.origin, visible: s.visible, pos: Some(s.pos) }
    }
}

#[derive(Clone, Debug)]
pub struct Step {
    pub token: u32,
    /// Where it went in the context (`None` for an end-of-sequence token, which is not fed).
    pub slot: Option<usize>,
    pub eos: bool,
    /// Tokens produced so far in this `generate` call, including this one.
    pub generated: usize,
    /// Probability the model gave its stop tokens here (temperature 1, after the
    /// repetition penalty, the thinking budget and your logit hooks).
    pub p_stop: f32,
    /// The model sampled a stop token here, and it was deleted (see `Session::delete_stops`).
    pub stop_deleted: bool,
    /// Temperature added by the loop guard at this step.
    pub heat: f32,
    /// A loop newly found ending at this token (only with a [`LoopGuard`]).
    /// [`Session::generate`] acts on it after your callback has seen the token.
    pub looped: Option<Loop>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Eos,
    MaxTokens,
    Callback,
    /// The loop guard ended generation ([`OnLoop::Stop`]).
    Loop,
}

/// A cheap, complete copy of a session's context (tensors are shared, not copied).
#[derive(Clone)]
pub struct Snapshot {
    cache: KvCache,
    pending: Option<Vec<f32>>,
    last_resid: Vec<Tensor>,
}

impl Snapshot {
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }
}

pub struct Session {
    model: Arc<Model>,
    cache: KvCache,
    /// Steering edits, applied on every run (never to probes).
    pub steers: Vec<Steer>,
    /// Your own hooks: activations, logits before sampling, the sampled token.
    pub hooks: Vec<Box<dyn Hook>>,
    /// How long `<think>` blocks may run (applied before your hooks).
    pub think: Option<crate::thinking::ThinkBudget>,
    pub sampler: Sampler,
    /// Tokens that end generation.
    pub eos: Vec<u32>,
    /// Stop tokens still to delete. Each time the model samples one (outside a think
    /// block), the step is sampled again with every stop token banned, and this counts down.
    pub delete_stops: usize,
    /// Watches for the text repeating itself.
    pub loops: Option<LoopGuard>,
    heat: Heat,
    /// Longest prefill run in one forward pass.
    pub chunk_size: usize,
    /// Logits predicting the token after the last slot, if still valid.
    pending: Option<Vec<f32>>,
    /// Residual stream after each block at the last row run, (hidden,) each.
    last_resid: Vec<Tensor>,
}

/// Keeps the last row of every block output (for the logit lens).
struct LastRow(Vec<Option<Tensor>>);

impl Hook for LastRow {
    fn activation(&mut self, _ctx: &HookCtx<'_>, x: Tensor) -> Result<Tensor> {
        if let Site::Resid(i) = _ctx.site {
            let t = x.dim(1)?;
            self.0[i] = Some(x.i((0, t - 1))?);
        }
        Ok(x)
    }
}

struct RunOut {
    logits: Vec<f32>,
    resid: Vec<Tensor>,
}

/// Append `specs` to `cache`, in chunks. Returns the last row's logits.
fn run(
    model: &Model,
    steers: &[Steer],
    user: &mut [Box<dyn Hook>],
    cache: &mut KvCache,
    specs: Vec<SlotSpec>,
    phase: Phase,
    chunk: usize,
) -> Result<Option<RunOut>> {
    if specs.is_empty() {
        return Ok(None);
    }
    let mut next = cache.next_pos();
    let rows: Vec<Slot> = specs
        .into_iter()
        .map(|s| {
            let pos = s.pos.unwrap_or(next);
            next = pos + 1;
            Slot { token: s.token, pos, visible: s.visible, origin: s.origin, embed: s.embed }
        })
        .collect();
    let parts: Vec<&[Slot]> = rows.chunks(chunk.max(1)).collect();
    let mut out = None;
    for (ci, part) in parts.iter().enumerate() {
        let emb = model.embed_rows(part)?;
        let mut steer = SteerHook(steers);
        let mut last = LastRow(vec![None; model.n_layers()]);
        let fwd = {
            let mut hooks: Vec<&mut dyn Hook> = Vec::with_capacity(user.len() + 2);
            hooks.push(&mut steer);
            for h in user.iter_mut() {
                hooks.push(h.as_mut());
            }
            hooks.push(&mut last);
            model.forward(&emb, part, cache, phase, &mut hooks)?
        };
        cache.commit(fwd.kv, part.to_vec())?;
        if ci + 1 == parts.len() {
            let logits = model.logits(&fwd.hidden.i((0, part.len() - 1))?)?;
            let resid = last.0.into_iter().collect::<Option<Vec<_>>>().unwrap_or_default();
            out = Some(RunOut { logits, resid });
        }
    }
    Ok(out)
}

fn shift_specs(specs: &mut [SlotSpec], delta: i64) {
    for s in specs {
        s.pos = s.pos.map(|p| p + delta);
    }
}

impl Session {
    pub fn new(model: Arc<Model>) -> Self {
        let eos = model.cfg.eos_ids();
        Self {
            cache: KvCache::new(model.n_layers()),
            model,
            steers: Vec::new(),
            hooks: Vec::new(),
            think: None,
            sampler: Sampler::new(42),
            eos,
            delete_stops: 0,
            loops: None,
            heat: Heat::default(),
            chunk_size: 256,
            pending: None,
            last_resid: Vec::new(),
        }
    }

    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    pub fn cache(&self) -> &KvCache {
        &self.cache
    }

    /// Direct access for custom cache surgery ([`KvCache::map_kv`], ...). Drops the
    /// pending prediction so the next step recomputes it.
    pub fn cache_mut(&mut self) -> &mut KvCache {
        self.pending = None;
        &mut self.cache
    }

    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }

    pub fn tokens(&self) -> Vec<u32> {
        self.cache.tokens()
    }

    pub fn reset(&mut self) {
        self.cache = KvCache::new(self.model.n_layers());
        self.pending = None;
        self.last_resid.clear();
    }

    fn run_main(&mut self, specs: Vec<SlotSpec>, phase: Phase) -> Result<()> {
        let out = run(&self.model, &self.steers, &mut self.hooks, &mut self.cache, specs, phase, self.chunk_size)?;
        if let Some(o) = out {
            self.pending = Some(o.logits);
            self.last_resid = o.resid;
        }
        Ok(())
    }

    /// Append prompt tokens.
    pub fn feed(&mut self, ids: &[u32]) -> Result<()> {
        self.feed_specs(ids.iter().map(|&t| SlotSpec::token(t, Origin::Prompt)).collect())
    }

    pub fn feed_specs(&mut self, specs: Vec<SlotSpec>) -> Result<()> {
        self.run_main(specs, Phase::Feed)
    }

    /// Append soft tokens: rows of `embeds` (n, hidden), shown as `shown`.
    pub fn feed_soft(&mut self, embeds: &Tensor, shown: &[u32]) -> Result<()> {
        ensure!(embeds.dim(0)? == shown.len(), "one shown token per embedding row");
        let specs = shown
            .iter()
            .enumerate()
            .map(|(i, &t)| Ok(SlotSpec::soft(embeds.get(i)?, t)))
            .collect::<Result<Vec<_>>>()?;
        self.feed_specs(specs)
    }

    fn ensure_pending(&mut self) -> Result<()> {
        if self.pending.is_some() {
            return Ok(());
        }
        let n = self.cache.len();
        ensure!(n > 0, "the context is empty: feed something first");
        // After an edit the old prediction is stale: re-run the last slot.
        let last = SlotSpec::from_slot(&self.cache.slots()[n - 1]);
        self.cache.truncate(n - 1)?;
        self.run_main(vec![last], Phase::Recompute)
    }

    /// Logits for the next token, given the context as it is now.
    pub fn next_logits(&mut self) -> Result<&[f32]> {
        self.ensure_pending()?;
        self.pending.as_deref().context("no prediction")
    }

    pub fn top_next(&mut self, k: usize) -> Result<Vec<(u32, f32)>> {
        Ok(top_k(self.next_logits()?, k))
    }

    /// Residual stream (hidden,) after each block, at the last position the model ran.
    pub fn last_residuals(&self) -> &[Tensor] {
        &self.last_resid
    }

    /// Logit lens over the blocks, for the last position the model ran.
    pub fn logit_lens(&self, k: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        self.last_resid.iter().map(|r| Ok(top_k(&self.model.lens(r)?, k))).collect()
    }

    /// Sample one token and feed it.
    pub fn step(&mut self) -> Result<Step> {
        self.step_n(0)
    }

    fn step_n(&mut self, generated: usize) -> Result<Step> {
        self.ensure_pending()?;
        let mut logits = self.pending.clone().context("no prediction")?;
        let from = self.cache.len().saturating_sub(self.sampler.repeat_last_n);
        let recent: Vec<u32> = self.cache.slots()[from..].iter().map(|s| s.token).collect();
        self.sampler.penalize(&mut logits, &recent);
        let ctx = StepCtx { slots: self.cache.slots(), generated };
        if let Some(t) = self.think.as_mut() {
            t.logits(&ctx, &mut logits)?;
        }
        for h in self.hooks.iter_mut() {
            h.logits(&ctx, &mut logits)?;
        }
        if let Some(b) = self.heat.ban.take()
            && let Some(l) = logits.get_mut(b as usize)
        {
            *l = f32::NEG_INFINITY;
        }
        let p_stop = prob_of(&logits, &self.eos);
        let heat = if self.heat.left > 0 { self.heat.boost } else { 0.0 };
        let hot = |s: &mut Sampler, logits: &[f32]| {
            let t0 = s.temperature;
            s.temperature = t0.max(0.0) + heat;
            let t = s.sample(logits);
            s.temperature = t0;
            t
        };
        let mut token = hot(&mut self.sampler, &logits);
        if let Some(t) = self.think.as_mut() {
            token = t.token(&ctx, token)?;
        }
        let stop_deleted = self.delete_stops > 0 && self.eos.contains(&token);
        if stop_deleted {
            for &e in &self.eos {
                if let Some(l) = logits.get_mut(e as usize) {
                    *l = f32::NEG_INFINITY;
                }
            }
            token = hot(&mut self.sampler, &logits);
            self.delete_stops -= 1;
        }
        for h in self.hooks.iter_mut() {
            token = h.token(&ctx, token)?;
        }
        if self.heat.left > 0 {
            self.heat.left -= 1;
            if self.heat.left == 0 {
                self.heat.boost = 0.0;
            }
        }
        let mut step = Step { token, slot: None, eos: true, generated, p_stop, stop_deleted, heat, looped: None };
        if self.eos.contains(&token) {
            return Ok(step);
        }
        self.run_main(vec![SlotSpec::token(token, Origin::Generated)], Phase::Generate)?;
        step.slot = Some(self.cache.len() - 1);
        step.eos = false;
        step.generated = generated + 1;
        step.looped = self.check_loop();
        Ok(step)
    }

    /// A loop ending at the newest token, once per loop.
    fn check_loop(&mut self) -> Option<Loop> {
        let found = self.loops.as_ref()?.find(self.cache.slots());
        let new = found.is_some() && !self.heat.looping;
        self.heat.looping = found.is_some();
        found.filter(|_| new)
    }

    /// Rewind a loop to the end of its first copy, ban the token that started the
    /// repeat for the next step, and sample hotter for a while.
    fn retry_loop(&mut self, l: &Loop, guard: &LoopGuard) -> Result<()> {
        // A callback may have edited the context since; then leave it alone.
        if l.end != self.len() {
            return Ok(());
        }
        let ban = self.cache.slots()[l.repeat_from].token;
        self.truncate(l.repeat_from)?;
        self.heat.boost = (self.heat.boost + guard.heat_step).min(guard.max_heat);
        self.heat.left = guard.hold;
        self.heat.ban = Some(ban);
        self.heat.looping = false;
        Ok(())
    }

    /// Extra temperature the loop guard is adding right now.
    pub fn heat(&self) -> f32 {
        if self.heat.left > 0 { self.heat.boost } else { 0.0 }
    }

    /// p(stop) for the next token from the model's own prediction (temperature 1,
    /// before penalties and hooks), if one is ready.
    pub fn stop_prob(&self) -> Option<f32> {
        self.pending.as_deref().map(|l| prob_of(l, &self.eos))
    }

    /// Run ahead on a throwaway copy and see how long the model writes before it first
    /// tries to stop: up to `limit` tokens, sampled with a copy of the session's sampler
    /// (so with no seed this is exactly what the next `generate` would write, as long as
    /// nothing changes and your hooks keep no state), or reseeded with `seed`. Steering,
    /// the thinking budget and your hooks apply; stop deletion and the loop guard don't.
    /// The session is left as it was.
    pub fn tokens_to_stop(&mut self, limit: usize, seed: Option<u64>) -> Result<Rollout> {
        let snap = self.snapshot();
        let sampler = self.sampler.clone();
        let think = self.think.clone();
        let heat = self.heat.clone();
        let delete = std::mem::take(&mut self.delete_stops);
        let loops = self.loops.take();
        if let Some(seed) = seed {
            self.sampler.reseed(seed);
        }
        let mut out = Rollout::default();
        let res = (|| -> Result<()> {
            for i in 0..limit {
                let st = self.step_n(i)?;
                out.p_stop.push(st.p_stop);
                if st.eos {
                    out.stopped = true;
                    break;
                }
                out.tokens.push(st.token);
            }
            Ok(())
        })();
        self.restore(snap);
        self.sampler = sampler;
        self.think = think;
        self.heat = heat;
        self.delete_stops = delete;
        self.loops = loops;
        res.map(|_| out)
    }

    /// Generate up to `max_tokens`. `on_token` runs right after each token is fed
    /// and gets the whole session, so it can edit the context, change steering,
    /// snapshot, or stop. With a [`LoopGuard`], a loop found at a token is acted on
    /// after `on_token` has seen it (a rewound token still counts towards `max_tokens`).
    pub fn generate<F>(&mut self, max_tokens: usize, mut on_token: F) -> Result<Stop>
    where
        F: FnMut(&mut Session, &Step) -> Result<Flow>,
    {
        for i in 0..max_tokens {
            let step = self.step_n(i)?;
            if step.eos {
                return Ok(Stop::Eos);
            }
            if on_token(self, &step)? == Flow::Stop {
                return Ok(Stop::Callback);
            }
            if let (Some(l), Some(g)) = (step.looped, self.loops.clone()) {
                match g.on_loop {
                    OnLoop::Mark => {}
                    OnLoop::Stop => return Ok(Stop::Loop),
                    OnLoop::Retry => self.retry_loop(&l, &g)?,
                }
            }
        }
        Ok(Stop::MaxTokens)
    }

    // ---------- edits ----------

    fn check(&self, r: &Range<usize>) -> Result<()> {
        if r.start > r.end || r.end > self.len() {
            bail!("range {}..{} is outside the context (0..{})", r.start, r.end, self.len());
        }
        Ok(())
    }

    fn tail(&self, from: usize) -> Vec<SlotSpec> {
        self.cache.slots()[from..].iter().map(SlotSpec::from_slot).collect()
    }

    fn pos_at(&self, i: usize) -> i64 {
        self.cache.slots().get(i).map(|s| s.pos).unwrap_or(self.cache.next_pos())
    }

    /// Delete slots. `Compact` closes the position gap, `KeepGaps` leaves it.
    pub fn delete(&mut self, r: Range<usize>, rep: Reposition, mode: Mode) -> Result<()> {
        self.check(&r)?;
        if r.is_empty() {
            return Ok(());
        }
        self.pending = None;
        match mode {
            Mode::Splice => self.cache.remove(r, rep, &self.model.rope),
            Mode::Exact => {
                let mut tail = self.tail(r.end);
                if rep == Reposition::Compact && !tail.is_empty() {
                    let d = self.pos_at(r.start) - self.pos_at(r.end);
                    shift_specs(&mut tail, d);
                }
                self.cache.truncate(r.start)?;
                self.run_main(tail, Phase::Recompute)
            }
        }
    }

    /// Insert slots before slot `at`; later slots move up to make room.
    pub fn insert(&mut self, at: usize, specs: Vec<SlotSpec>, mode: Mode) -> Result<Range<usize>> {
        ensure!(at <= self.len(), "insert point {at} is past the end ({})", self.len());
        let start = self.pos_at(at);
        self.put(at, at, start, specs, mode)
    }

    pub fn insert_tokens(&mut self, at: usize, ids: &[u32], mode: Mode) -> Result<Range<usize>> {
        self.insert(at, ids.iter().map(|&t| SlotSpec::token(t, Origin::Inserted)).collect(), mode)
    }

    /// Replace slots `r` with new ones; later slots move to follow them.
    pub fn replace(&mut self, r: Range<usize>, specs: Vec<SlotSpec>, mode: Mode) -> Result<Range<usize>> {
        self.check(&r)?;
        if specs.is_empty() {
            self.delete(r.clone(), Reposition::Compact, mode)?;
            return Ok(r.start..r.start);
        }
        let start = self.pos_at(r.start);
        self.put(r.start, r.end, start, specs, mode)
    }

    pub fn replace_tokens(&mut self, r: Range<usize>, ids: &[u32], mode: Mode) -> Result<Range<usize>> {
        self.replace(r, ids.iter().map(|&t| SlotSpec::token(t, Origin::Inserted)).collect(), mode)
    }

    /// Put `specs` where slots `at..end` were, from position `start`.
    fn put(&mut self, at: usize, end: usize, start: i64, specs: Vec<SlotSpec>, mode: Mode) -> Result<Range<usize>> {
        let n = specs.len();
        if n == 0 && at == end {
            return Ok(at..at);
        }
        let new: Vec<SlotSpec> = specs
            .into_iter()
            .enumerate()
            .map(|(i, mut s)| {
                s.pos = Some(start + i as i64);
                s
            })
            .collect();
        self.pending = None;
        if at == self.len() {
            self.run_main(new, Phase::Feed)?;
            return Ok(at..at + n);
        }
        match mode {
            Mode::Exact => {
                let mut tail = self.tail(end);
                if let Some(first) = tail.first().and_then(|s| s.pos) {
                    shift_specs(&mut tail, start + n as i64 - first);
                }
                self.cache.truncate(at)?;
                self.run_main(new, Phase::Feed)?;
                self.run_main(tail, Phase::Recompute)?;
            }
            Mode::Splice => {
                if end > at {
                    self.cache.remove(at..end, Reposition::KeepGaps, &self.model.rope)?;
                }
                // Compute the new slots against the prefix only, then splice them in.
                let mut side = self.cache.clone();
                side.truncate(at)?;
                run(&self.model, &self.steers, &mut self.hooks, &mut side, new, Phase::Feed, self.chunk_size)?;
                self.cache.insert_from(at, &side, at..at + n, &self.model.rope)?;
            }
        }
        Ok(at..at + n)
    }

    /// Hide slots from attention (they stay in the cache and can be shown again).
    pub fn hide(&mut self, r: Range<usize>, mode: Mode) -> Result<()> {
        self.set_visible(r, false, mode)
    }

    pub fn unhide(&mut self, r: Range<usize>, mode: Mode) -> Result<()> {
        self.set_visible(r, true, mode)
    }

    fn set_visible(&mut self, r: Range<usize>, visible: bool, mode: Mode) -> Result<()> {
        self.check(&r)?;
        self.cache.set_visible(r.clone(), visible)?;
        self.pending = None;
        if mode == Mode::Exact {
            self.recompute_from(r.end)?;
        }
        Ok(())
    }

    /// Recompute every slot from `from` on, at their current positions and
    /// visibility, with the current steering: refreshes KV made stale by edits.
    pub fn recompute_from(&mut self, from: usize) -> Result<()> {
        ensure!(from <= self.len(), "slot {from} is past the end");
        let tail = self.tail(from);
        self.cache.truncate(from)?;
        self.pending = None;
        self.run_main(tail, Phase::Recompute)
    }

    pub fn truncate(&mut self, n: usize) -> Result<()> {
        self.pending = None;
        self.cache.truncate(n)
    }

    /// Move slots `r` by `delta` positions (keys re-rotated).
    pub fn shift(&mut self, r: Range<usize>, delta: i64) -> Result<()> {
        self.check(&r)?;
        self.pending = None;
        self.cache.shift(r, delta, &self.model.rope)
    }

    /// Keep the first `sink` and last `recent` slots, drop the middle and close the
    /// gap (StreamingLLM's attention-sink window). Returns how many were dropped.
    pub fn evict(&mut self, sink: usize, recent: usize) -> Result<usize> {
        let n = self.len();
        if n <= sink + recent {
            return Ok(0);
        }
        let r = sink..n - recent;
        let dropped = r.len();
        self.delete(r, Reposition::Compact, Mode::Splice)?;
        Ok(dropped)
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot { cache: self.cache.clone(), pending: self.pending.clone(), last_resid: self.last_resid.clone() }
    }

    pub fn restore(&mut self, s: Snapshot) {
        self.cache = s.cache;
        self.pending = s.pending;
        self.last_resid = s.last_resid;
    }

    /// The input embedding of slot `i` (its soft embedding, or its token's), (hidden,).
    pub fn slot_embedding(&self, i: usize) -> Result<Tensor> {
        let s = self.cache.slots().get(i).context("no such slot")?;
        match &s.embed {
            Some(e) => Ok(e.clone()),
            None => Ok(self.model.embed(&[s.token])?.squeeze(0)?),
        }
    }

    /// Re-run the whole current context on a throwaway cache (no steering or user
    /// hooks) and capture `sites`: a clean read of what the context means now.
    pub fn probe_context(&self, sites: &[Site]) -> Result<Capture> {
        ensure!(!self.is_empty(), "the context is empty");
        let rows: Vec<Slot> = self.cache.slots().to_vec();
        let mut cap = Capture::new(sites.to_vec());
        let empty = KvCache::new(self.model.n_layers());
        {
            let mut hooks: [&mut dyn Hook; 1] = [&mut cap];
            self.model.forward(&self.model.embed_rows(&rows)?, &rows, &empty, Phase::Probe, &mut hooks)?;
        }
        Ok(cap)
    }
}
