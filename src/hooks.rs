//! Hooks at every common point of a forward pass and of the generation loop.
//!
//! The activation sites follow TransformerLens / the PyTorch hooks used in
//! learn-mech-interp (block outputs, MLP neurons = the input to `down_proj`,
//! `v_proj` outputs, attention patterns, the per-head input to `o_proj`, ...).
//! A hook gets the tensor at a [`Site`] and returns the tensor the model carries on
//! with, so the same mechanism reads (capture, logit lens), adds (steering), removes
//! (directional ablation) or replaces (patching) activations.
//!
//! Lifecycle points around sampling: [`Hook::logits`] can edit the next-token logits
//! and [`Hook::token`] can override the sampled token before it is fed back. Editing
//! the context after a token is made goes through [`crate::Session::generate`]'s
//! callback, which gets the whole session.
//!
//! Block indices are 0-based: `Site::Resid(11)` is the output of `model.layers[11]`,
//! which is HF `hidden_states[12]` ("layer 12" in learn-mech-interp).

use std::collections::HashMap;

use anyhow::Result;
use candle_core::Tensor;

use crate::kv::Slot;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Site {
    /// Input embeddings, (1, t, hidden). HF `hidden_states[0]`.
    Embed,
    /// Queries after q_norm (Qwen3) and RoPE, (1, heads, t, head_dim).
    Q(usize),
    /// Keys after k_norm and RoPE, (1, kv_heads, t, head_dim). What gets cached.
    K(usize),
    /// Values, (1, kv_heads, t, head_dim). What gets cached.
    V(usize),
    /// Attention weights after softmax, (1, heads, t, past + t), f32.
    Pattern(usize),
    /// Per-head attention output, the input to o_proj, (1, t, heads * head_dim).
    /// Head h is columns h * head_dim .. (h + 1) * head_dim.
    Heads(usize),
    /// What attention adds to the residual stream (o_proj output), (1, t, hidden).
    AttnOut(usize),
    /// Residual stream after attention, before the MLP, (1, t, hidden).
    ResidMid(usize),
    /// MLP neurons, silu(gate) * up, the input to down_proj, (1, t, intermediate).
    Neurons(usize),
    /// What the MLP adds to the residual stream (down_proj output), (1, t, hidden).
    MlpOut(usize),
    /// Block output: the residual stream after block i, (1, t, hidden). HF `hidden_states[i + 1]`.
    Resid(usize),
    /// After the final norm, the input to lm_head, (1, t, hidden).
    Final,
}

impl Site {
    pub fn layer(&self) -> Option<usize> {
        use Site::*;
        match *self {
            Q(l) | K(l) | V(l) | Pattern(l) | Heads(l) | AttnOut(l) | ResidMid(l) | Neurons(l)
            | MlpOut(l) | Resid(l) => Some(l),
            Embed | Final => None,
        }
    }

    /// Parse names like `resid.11`, `neurons.4`, `pattern.0`, `embed`, `final`.
    pub fn parse(s: &str) -> Option<Site> {
        use Site::*;
        let (name, layer) = match s.split_once('.') {
            Some((n, l)) => (n, l.parse::<usize>().ok()),
            None => (s, None),
        };
        Some(match (name, layer) {
            ("embed", None) => Embed,
            ("final", None) => Final,
            ("q", Some(l)) => Q(l),
            ("k", Some(l)) => K(l),
            ("v", Some(l)) => V(l),
            ("pattern", Some(l)) => Pattern(l),
            ("heads" | "z", Some(l)) => Heads(l),
            ("attn" | "attn_out", Some(l)) => AttnOut(l),
            ("mid" | "resid_mid", Some(l)) => ResidMid(l),
            ("neurons" | "mlp_post", Some(l)) => Neurons(l),
            ("mlp" | "mlp_out", Some(l)) => MlpOut(l),
            ("resid" | "block", Some(l)) => Resid(l),
            _ => return None,
        })
    }
}

impl std::fmt::Display for Site {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use Site::*;
        match self {
            Embed => write!(f, "embed"),
            Final => write!(f, "final"),
            Q(l) => write!(f, "q.{l}"),
            K(l) => write!(f, "k.{l}"),
            V(l) => write!(f, "v.{l}"),
            Pattern(l) => write!(f, "pattern.{l}"),
            Heads(l) => write!(f, "heads.{l}"),
            AttnOut(l) => write!(f, "attn_out.{l}"),
            ResidMid(l) => write!(f, "resid_mid.{l}"),
            Neurons(l) => write!(f, "neurons.{l}"),
            MlpOut(l) => write!(f, "mlp_out.{l}"),
            Resid(l) => write!(f, "resid.{l}"),
        }
    }
}

/// Why the model is running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Text fed in from outside: prompts, chat turns, inserted text.
    Feed,
    /// A token the model just sampled.
    Generate,
    /// Re-running slots that were already in the context, after an edit.
    Recompute,
    /// A side computation on a throwaway cache (probes, direction extraction).
    Probe,
}

pub struct HookCtx<'a> {
    pub site: Site,
    pub phase: Phase,
    /// Cache index of the first row (rows are consecutive slots).
    pub first_slot: usize,
    /// The rows being computed: token, position, origin, visibility.
    pub rows: &'a [Slot],
}

/// Context for the sampling-time hooks.
pub struct StepCtx<'a> {
    /// The context so far; the token being chosen goes after the last slot.
    pub slots: &'a [Slot],
    /// How many tokens this `generate` call has produced so far.
    pub generated: usize,
}

pub trait Hook {
    /// Activations at a site inside the forward pass. Return what the model should use.
    fn activation(&mut self, _ctx: &HookCtx<'_>, x: Tensor) -> Result<Tensor> {
        Ok(x)
    }

    /// Next-token logits, just before sampling. Edit them in place.
    fn logits(&mut self, _ctx: &StepCtx<'_>, _logits: &mut [f32]) -> Result<()> {
        Ok(())
    }

    /// The token just sampled, before it is fed back. Return a different id to override it.
    fn token(&mut self, _ctx: &StepCtx<'_>, token: u32) -> Result<u32> {
        Ok(token)
    }
}

/// Any `FnMut(&HookCtx, Tensor) -> Result<Tensor>` is an activation hook.
impl<F> Hook for F
where
    F: FnMut(&HookCtx<'_>, Tensor) -> Result<Tensor>,
{
    fn activation(&mut self, ctx: &HookCtx<'_>, x: Tensor) -> Result<Tensor> {
        self(ctx, x)
    }
}

/// Records activations at the chosen sites, rows concatenated across calls:
/// (rows, ...) where the batch dim is dropped.
#[derive(Default)]
pub struct Capture {
    pub sites: Vec<Site>,
    pub out: HashMap<Site, Tensor>,
}

impl Capture {
    pub fn new(sites: Vec<Site>) -> Self {
        Self { sites, out: HashMap::new() }
    }

    /// Embeddings plus every block output, like HF `output_hidden_states`.
    pub fn hidden_states(n_layers: usize) -> Self {
        Self::new(std::iter::once(Site::Embed).chain((0..n_layers).map(Site::Resid)).collect())
    }

    pub fn get(&self, site: Site) -> Option<&Tensor> {
        self.out.get(&site)
    }
}

impl Hook for Capture {
    fn activation(&mut self, ctx: &HookCtx<'_>, x: Tensor) -> Result<Tensor> {
        if self.sites.contains(&ctx.site) {
            let rows = x.squeeze(0)?;
            // Patterns are (heads, t, past + t): concatenating chunks needs equal widths.
            let rows = match self.out.remove(&ctx.site) {
                Some(prev) if !matches!(ctx.site, Site::Pattern(_)) => {
                    let dim = if matches!(ctx.site, Site::Q(_) | Site::K(_) | Site::V(_)) { 1 } else { 0 };
                    Tensor::cat(&[&prev, &rows], dim)?
                }
                _ => rows,
            };
            self.out.insert(ctx.site, rows);
        }
        Ok(x)
    }
}

/// Adds a fixed bias to chosen token logits (use `f32::NEG_INFINITY` to ban a token).
pub struct LogitBias(pub HashMap<u32, f32>);

impl Hook for LogitBias {
    fn logits(&mut self, _ctx: &StepCtx<'_>, logits: &mut [f32]) -> Result<()> {
        for (&t, &b) in &self.0 {
            if let Some(l) = logits.get_mut(t as usize) {
                *l += b;
            }
        }
        Ok(())
    }
}
