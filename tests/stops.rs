//! Stops and loops on a tiny random model: p(stop), deleting stop tokens, running
//! ahead to the stop, and the loop guard.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use model_exper::hooks::{LogitBias, StepCtx};
use model_exper::stops::find_repeat;
use model_exper::{Config, Flow, Hook, LoopGuard, Model, OnLoop, Sampler, Session, Step, Stop};

const VOCAB: usize = 101;
const EOS: u32 = 92;

fn session() -> Session {
    let cfg: Config = serde_json::from_str(&format!(
        r#"{{"model_type":"qwen3","hidden_size":32,"intermediate_size":48,"num_hidden_layers":2,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"vocab_size":{VOCAB}}}"#
    ))
    .unwrap();
    let vm = VarMap::new();
    let model = Arc::new(Model::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap());
    let mut s = Session::new(model);
    s.sampler = Sampler::greedy();
    s.eos = vec![EOS];
    s.feed(&[1, 2, 3, 4]).unwrap();
    s
}

fn bias(s: &mut Session, b: &[(u32, f32)]) {
    s.hooks.push(Box::new(LogitBias(b.iter().copied().collect::<HashMap<_, _>>())));
}

fn steps(s: &mut Session, n: usize) -> (Vec<Step>, Stop) {
    let mut out = vec![];
    let stop = s
        .generate(n, |_, st| {
            out.push(st.clone());
            Ok(Flow::Continue)
        })
        .unwrap();
    (out, stop)
}

#[test]
fn find_repeat_wants_a_short_pattern_many_times_or_a_long_one_twice() {
    let mut t: Vec<u32> = vec![50, 51];
    t.extend([7; 16]);
    assert_eq!(find_repeat(&t, 16, 64), None, "16 sevens is only 15 repeats");
    t.push(7);
    assert_eq!(find_repeat(&t, 16, 64), Some((1, 16)));

    let abc: Vec<u32> = [1, 2, 3].repeat(7);
    assert_eq!(find_repeat(&abc, 16, 64), Some((3, 18)));
    assert_eq!(find_repeat(&abc[..18], 16, 64), None);

    let long: Vec<u32> = (10..40).collect();
    let twice: Vec<u32> = [&[5, 6][..], &long, &long].concat();
    assert_eq!(find_repeat(&twice, 16, 64), Some((30, 30)));
    assert_eq!(find_repeat(&twice[..twice.len() - 1], 16, 64), None);
    assert_eq!(find_repeat(&twice, 16, 20), None, "period past the search");
}

#[test]
fn p_stop_follows_the_stop_logit() {
    let mut s = session();
    bias(&mut s, &[(EOS, 1e4)]);
    let (st, stop) = steps(&mut s, 3);
    assert_eq!(stop, Stop::Eos);
    assert!(st.is_empty());
    let mut s = session();
    bias(&mut s, &[(EOS, f32::NEG_INFINITY)]);
    let (st, _) = steps(&mut s, 3);
    assert!(st.iter().all(|x| x.p_stop == 0.0 && !x.stop_deleted));
}

#[test]
fn deleted_stops_are_resampled_and_counted_down() {
    let mut s = session();
    bias(&mut s, &[(EOS, 1e4)]);
    s.delete_stops = 2;
    let (st, stop) = steps(&mut s, 10);
    assert_eq!(st.len(), 2);
    assert!(st.iter().all(|x| x.stop_deleted && x.token != EOS && x.p_stop > 0.99));
    assert_eq!(stop, Stop::Eos, "the third stop is kept");
    assert_eq!(s.delete_stops, 0);
    assert_eq!(s.len(), 6);
}

/// Bans the stop for the first `0` generated tokens, then forces it.
struct StopAfter(usize);

impl Hook for StopAfter {
    fn logits(&mut self, ctx: &StepCtx<'_>, logits: &mut [f32]) -> Result<()> {
        logits[EOS as usize] = if ctx.slots.len() >= 4 + self.0 { 1e4 } else { f32::NEG_INFINITY };
        Ok(())
    }
}

#[test]
fn running_ahead_predicts_the_next_generate_and_changes_nothing() {
    let mut s = session();
    s.sampler = Sampler::new(3);
    s.sampler.temperature = 1.5;
    s.sampler.top_p = 1.0;
    s.hooks.push(Box::new(StopAfter(12)));
    let before = s.tokens();
    let r = s.tokens_to_stop(200, None).unwrap();
    assert!(r.stopped);
    assert_eq!(r.tokens.len(), 12);
    assert_eq!(r.p_stop.len(), 13);
    assert_eq!(s.tokens(), before);
    let (st, stop) = steps(&mut s, 200);
    assert_eq!(stop, Stop::Eos);
    assert_eq!(st.iter().map(|x| x.token).collect::<Vec<_>>(), r.tokens, "sampled, yet predicted exactly");
    // Another seed is another sample, and deletions don't apply while running ahead.
    s.truncate(before.len()).unwrap();
    s.delete_stops = 5;
    let other = s.tokens_to_stop(200, Some(99)).unwrap();
    assert!(other.stopped && other.tokens.len() == 12);
    assert_ne!(other.tokens, r.tokens);
    assert_eq!(s.delete_stops, 5);
    let short = s.tokens_to_stop(5, None).unwrap();
    assert!(!short.stopped && short.tokens.len() == 5);
}

/// Pushes the cycle 10, 11, 12 by position, so greedy decoding loops.
struct Cycle;

impl Hook for Cycle {
    fn logits(&mut self, ctx: &StepCtx<'_>, logits: &mut [f32]) -> Result<()> {
        logits[10 + ctx.slots.len() % 3] += 1e4;
        Ok(())
    }
}

fn looping(on: OnLoop) -> Session {
    let mut s = session();
    s.hooks.push(Box::new(Cycle));
    let mut g = LoopGuard::new(on);
    g.min_run = 6;
    s.loops = Some(g);
    s
}

#[test]
fn the_guard_marks_a_loop_once() {
    let mut s = looping(OnLoop::Mark);
    let (st, stop) = steps(&mut s, 30);
    assert_eq!(stop, Stop::MaxTokens);
    let found: Vec<_> = st.iter().filter_map(|x| x.looped).collect();
    assert_eq!(found.len(), 1);
    let l = found[0];
    assert_eq!((l.period, l.start, l.repeat_from, l.end), (3, 4, 7, 13));
}

#[test]
fn the_guard_can_stop() {
    let mut s = looping(OnLoop::Stop);
    let (st, stop) = steps(&mut s, 30);
    assert_eq!(stop, Stop::Loop);
    assert_eq!(s.len(), 13);
    assert!(st.last().unwrap().looped.is_some());
}

#[test]
fn retry_rewinds_bans_the_restart_and_runs_hotter() {
    let mut s = looping(OnLoop::Retry);
    let (st, _) = steps(&mut s, 30);
    let k = st.iter().position(|x| x.looped.is_some()).unwrap();
    let l = st[k].looped.unwrap();
    let banned = st[k - l.repeated() + 1].token;
    let next = &st[k + 1];
    assert_eq!(next.slot, Some(l.repeat_from), "the repeat was cut");
    assert_ne!(next.token, banned, "the token that restarted the loop is banned once");
    assert!(next.heat > 0.0);
    assert!(st[..=k].iter().all(|x| x.heat == 0.0));
}
