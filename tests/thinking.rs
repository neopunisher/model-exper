//! The thinking budget on a tiny random model: the cap closes the block, the floor
//! nudges instead of closing, and the reply never ends with a block still open.

use std::collections::HashMap;
use std::sync::Arc;

use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use model_exper::hooks::{LogitBias, StepCtx};
use model_exper::{Config, Flow, Hook, Model, Origin, Sampler, Session, Slot, Stop, ThinkBudget};

const VOCAB: usize = 101;
const OPEN: u32 = 90;
const CLOSE: u32 = 91;
const EOS: u32 = 92;
const NUDGE: u32 = 93;
const CLOSING: [u32; 2] = [94, 95];

fn session(bias: &[(u32, f32)]) -> Session {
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
    let mut b = ThinkBudget::new(OPEN, CLOSE, vec![EOS]);
    b.nudge = vec![NUDGE];
    b.closing = CLOSING.to_vec();
    s.think = Some(b);
    s.hooks.push(Box::new(LogitBias(bias.iter().copied().collect::<HashMap<_, _>>())));
    s.feed(&[1, 2, 3, OPEN]).unwrap();
    s
}

fn after_open(s: &Session) -> Vec<u32> {
    s.tokens()[4..].to_vec()
}

#[test]
fn the_cap_forces_the_closing_phrase_and_close() {
    // The model is never allowed to close, stop or open another block by itself.
    let mut s = session(&[(CLOSE, f32::NEG_INFINITY), (EOS, f32::NEG_INFINITY), (OPEN, f32::NEG_INFINITY)]);
    s.think.as_mut().unwrap().max = Some(6);
    s.generate(12, |_, _| Ok(Flow::Continue)).unwrap();
    let t = after_open(&s);
    assert!(!t[..6].contains(&CLOSE), "{t:?}");
    assert_eq!(&t[6..9], &[CLOSING[0], CLOSING[1], CLOSE], "{t:?}");
    assert!(s.think.as_ref().unwrap().capped);
    assert_eq!(s.think.as_ref().unwrap().last_block(s.cache().slots()), Some((8, true)));
}

#[test]
fn the_floor_nudges_instead_of_closing() {
    // The model wants to close at once.
    let mut s = session(&[(CLOSE, 1e4)]);
    s.think.as_mut().unwrap().min = 5;
    s.generate(6, |_, _| Ok(Flow::Continue)).unwrap();
    assert_eq!(after_open(&s), [NUDGE, NUDGE, NUDGE, NUDGE, NUDGE, CLOSE]);
    assert_eq!(s.think.as_ref().unwrap().nudges, 5);
}

#[test]
fn ending_inside_a_think_block_closes_it_first() {
    let mut s = session(&[(EOS, 1e4)]);
    let stop = s.generate(10, |_, _| Ok(Flow::Continue)).unwrap();
    assert_eq!(after_open(&s), [CLOSE]);
    assert_eq!(stop, Stop::Eos);
}

#[test]
fn bias_applies_only_inside_an_open_block() {
    let slot = |t: u32| Slot { token: t, pos: 0, visible: true, origin: Origin::Generated, embed: None };
    let inside = [slot(1), slot(OPEN), slot(5)];
    let closed = [slot(1), slot(OPEN), slot(5), slot(CLOSE), slot(7)];
    let mut b = ThinkBudget::new(OPEN, CLOSE, vec![EOS]);
    b.bias = 3.0;
    assert_eq!(b.thinking_len(&inside), Some(1));
    assert_eq!(b.thinking_len(&closed), None);
    for (slots, want) in [(&inside[..], 3.0), (&closed[..], 0.0)] {
        let mut l = vec![0f32; VOCAB];
        b.logits(&StepCtx { slots, generated: 0 }, &mut l).unwrap();
        assert_eq!(l[CLOSE as usize], want);
        assert!(l.iter().enumerate().all(|(i, &x)| i == CLOSE as usize || x == 0.0));
    }
}

#[test]
fn effort_maps_monotonically() {
    let b = |e: f32| ThinkBudget::new(OPEN, CLOSE, vec![]).with_effort(e);
    let (lo, mid, hi, max) = (b(0.1), b(0.5), b(0.8), b(1.0));
    assert!(lo.max.unwrap() < mid.max.unwrap() && mid.max.unwrap() < hi.max.unwrap());
    assert_eq!(max.max, None);
    assert_eq!((lo.min, mid.min), (0, 0));
    assert!(hi.min > 0 && max.min > 0);
    assert!(lo.bias > 0.0 && max.bias < 0.0);
}
