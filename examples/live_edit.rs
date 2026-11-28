//! The core loop: right after each new token, look at the context and change it.
//!
//! - every 20 generated tokens, delete the oldest 8 generated ones (spliced: the rest
//!   of the cache keeps its KV, positions close up);
//! - whenever the model writes "dog", replace that word with "cat" (exact: the
//!   context after it is recomputed as if "cat" had been there all along);
//! - a hook at every block output measures how much attention-sink mass slot 0 gets,
//!   and a logits hook bans one token.
//!
//! cargo run --release --features metal --example live_edit

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, IndexOp, Tensor};
use model_exper::{Flow, HookCtx, Mode, Model, Reposition, Session, Site, Tok, hooks::LogitBias, load};

fn main() -> Result<()> {
    let device = load::device(false)?;
    let dir = load::fetch("Qwen/Qwen3-0.6B", "main")?;
    let model = Arc::new(Model::load(&dir, &device, DType::F32)?);
    let tok = Tok::from_file(dir.join("tokenizer.json"))?;

    let mut s = Session::new(model.clone());
    s.eos.extend(&tok.eos);
    s.sampler.temperature = 0.6;

    // Activation hook: attention weight on slot 0, averaged over heads, at block 10.
    let sink = Rc::new(RefCell::new(Vec::<f32>::new()));
    let seen = sink.clone();
    s.hooks.push(Box::new(move |ctx: &HookCtx<'_>, x: Tensor| -> Result<Tensor> {
        if ctx.site == Site::Pattern(10) && ctx.rows.len() == 1 {
            let to_first = x.i((0, .., 0, 0))?.mean_all()?.to_scalar::<f32>()?;
            seen.borrow_mut().push(to_first);
        }
        Ok(x)
    }));
    // Logits hook: never say "Woof".
    if let Some(&id) = tok.encode("Woof", false)?.first() {
        s.hooks.push(Box::new(LogitBias(HashMap::from([(id, f32::NEG_INFINITY)]))));
    }

    s.feed(&tok.encode(&tok.chat("Tell me a short story about a dog and a lighthouse.", None)?, true)?)?;
    let start = s.len();
    let cat = tok.encode(" cat", false)?;

    s.generate(160, |s, step| {
        let ids = s.tokens();
        if let Some(hit) = tok.find_all(&ids[start..], " dog")?.last().cloned() {
            let r = start + hit.start..start + hit.end;
            s.replace_tokens(r, &cat, Mode::Exact)?;
        }
        if step.generated % 20 == 0 && s.len() > start + 8 {
            s.delete(start..start + 8, Reposition::Compact, Mode::Splice)?;
        }
        Ok(Flow::Continue)
    })?;

    println!("{}", tok.decode_clean(&s.tokens()[start..])?);
    let sink = sink.borrow();
    let mean = sink.iter().sum::<f32>() / sink.len().max(1) as f32;
    println!("\nblock 10 puts {:.0}% of its attention on slot 0 (mean over {} steps)", mean * 100.0, sink.len());
    Ok(())
}
