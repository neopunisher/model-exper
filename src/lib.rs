//! Live surgery on a running language model, built on candle.
//!
//! The pieces:
//! - [`model::Model`]: a Llama-family decoder (llama, mistral, qwen2, qwen3) that keeps no
//!   state of its own. The KV cache is passed in, new keys/values come back out, and
//!   [`hooks::Hook`]s see (and may rewrite) the residual stream after every block.
//! - [`kv::KvCache`]: per-slot keys/values plus metadata (token, position, visibility).
//!   Slots can be deleted, inserted, hidden from attention, or moved to new positions;
//!   moving re-rotates the cached keys so RoPE stays consistent.
//! - [`session::Session`]: the generation loop. Between any two tokens you can edit the
//!   context, either cheaply ([`session::Mode::Splice`], later tokens keep their stale
//!   KV) or exactly ([`session::Mode::Exact`], everything after the edit is recomputed).
//! - [`steering`]: activation steering vectors, from contrastive prompts or your own.
//! - [`tokens::Tok`] and [`repr`]: text <-> token ids <-> embeddings / hidden states.
//! - [`thinking::ThinkBudget`]: how long a reasoning model thinks (floor, cap, effort).
//! - [`align`] and [`canonical`]: Plato's Key, subject keys mapped between models, pairwise or
//!   through one shared space; [`atlas`] places every known subject in that space, and
//!   [`vision`] maps pictures into it through CLIP.
//! - [`branch`]: many continuations at once as a tree sharing its prefixes (weighted
//!   samples, Gumbel-top-k beams, branching where the model is unsure), summed by answer.
//! - [`stops`]: p(stop) at every step, tokens until the model stops, deleting its stop
//!   token, and a loop guard that rewinds repeats and samples hotter.

pub mod align;
pub mod atlas;
pub mod branch;
pub mod canonical;
pub mod clusters;
pub mod encodings;
pub mod config;
pub mod hooks;
pub mod kv;
pub mod load;
pub mod model;
pub mod persona;
pub mod refusal;
pub mod repl;
pub mod repr;
pub mod rope;
pub mod sampling;
pub mod selfchat;
pub mod session;
pub mod steering;
pub mod stops;
pub mod thinking;
pub mod tokens;
pub mod vision;

pub use config::Config;
pub use hooks::{Capture, Hook, HookCtx, Phase, Site};
pub use kv::{KvCache, Origin, Reposition, Slot};
pub use model::Model;
pub use sampling::Sampler;
pub use selfchat::{Talk, self_talk, swap_labels, swap_roles};
pub use session::{Flow, Mode, Session, SlotSpec, Snapshot, Step, Stop};
pub use steering::Steer;
pub use stops::{Loop, LoopGuard, OnLoop, Rollout};
pub use thinking::ThinkBudget;
pub use tokens::Tok;
