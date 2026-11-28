//! Correctness of the cache surgery, checked on tiny random-weight models of each
//! supported architecture: every edit is compared with a fresh run over the edited
//! context.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use model_exper::{
    Capture, Config, Flow, HookCtx, Mode, Model, Origin, Reposition, Sampler, Session, Site,
    SlotSpec, Steer, hooks::LogitBias, steering,
};

const VOCAB: usize = 101;

fn config(arch: &str) -> Config {
    let extra = match arch {
        "llama" => r#","rope_scaling":{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":16}"#,
        _ => "",
    };
    let json = format!(
        r#"{{"model_type":"{arch}","hidden_size":64,"intermediate_size":96,"num_hidden_layers":3,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":{VOCAB},
            "rms_norm_eps":1e-6,"rope_theta":10000.0{extra}}}"#
    );
    serde_json::from_str(&json).unwrap()
}

fn model(arch: &str) -> Arc<Model> {
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu);
    Arc::new(Model::new(&config(arch), vb).unwrap())
}

fn session(m: &Arc<Model>) -> Session {
    let mut s = Session::new(m.clone());
    s.sampler = Sampler::greedy();
    s
}

fn seq(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11 + 5) % VOCAB as u32).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1().unwrap()
}

fn logits(s: &mut Session) -> Vec<f32> {
    s.next_logits().unwrap().to_vec()
}

fn fresh(m: &Arc<Model>, ids: &[u32]) -> Session {
    let mut s = session(m);
    s.feed(ids).unwrap();
    s
}

const ARCHS: [&str; 3] = ["llama", "qwen2", "qwen3"];
const TOL: f32 = 1e-4;

#[test]
fn token_by_token_matches_prefill_and_chunks() {
    for arch in ARCHS {
        let m = model(arch);
        let ids = seq(24, 1);
        let mut a = fresh(&m, &ids);
        let mut b = session(&m);
        for &t in &ids {
            b.feed(&[t]).unwrap();
        }
        let mut c = session(&m);
        c.chunk_size = 5;
        c.feed(&ids).unwrap();
        let la = logits(&mut a);
        assert!(max_diff(&la, &logits(&mut b)) < TOL, "{arch}: incremental differs");
        assert!(max_diff(&la, &logits(&mut c)) < TOL, "{arch}: chunked differs");
    }
}

#[test]
fn exact_edits_equal_fresh_runs() {
    for arch in ARCHS {
        let m = model(arch);
        let ids = seq(24, 2);
        let new = [7u32, 8, 9];

        let mut d = fresh(&m, &ids);
        d.delete(6..11, Reposition::Compact, Mode::Exact).unwrap();
        let want: Vec<u32> = [&ids[..6], &ids[11..]].concat();
        assert!(max_diff(&logits(&mut d), &logits(&mut fresh(&m, &want))) < TOL, "{arch}: delete");

        let mut r = fresh(&m, &ids);
        r.replace_tokens(6..11, &new, Mode::Exact).unwrap();
        let want: Vec<u32> = [&ids[..6], &new[..], &ids[11..]].concat();
        assert!(max_diff(&logits(&mut r), &logits(&mut fresh(&m, &want))) < TOL, "{arch}: replace");

        let mut i = fresh(&m, &ids);
        i.insert_tokens(4, &new, Mode::Exact).unwrap();
        let want: Vec<u32> = [&ids[..4], &new[..], &ids[4..]].concat();
        assert!(max_diff(&logits(&mut i), &logits(&mut fresh(&m, &want))) < TOL, "{arch}: insert");
        let pos: Vec<i64> = i.cache().slots().iter().map(|s| s.pos).collect();
        assert_eq!(pos, (0..want.len() as i64).collect::<Vec<_>>());
    }
}

#[test]
fn deleting_the_tail_is_exact_even_spliced() {
    for arch in ARCHS {
        let m = model(arch);
        let ids = seq(20, 3);
        let mut s = fresh(&m, &ids);
        s.delete(15..20, Reposition::Compact, Mode::Splice).unwrap();
        assert!(max_diff(&logits(&mut s), &logits(&mut fresh(&m, &ids[..15]))) < TOL, "{arch}");
    }
}

/// Layer 0's keys/values depend only on token and position, so after a spliced edit
/// they must match a fresh run exactly: this checks the RoPE re-rotation and the
/// bookkeeping of inserts and deletes.
#[test]
fn spliced_edits_rerotate_keys_correctly() {
    for arch in ARCHS {
        let m = model(arch);
        let ids = seq(24, 4);
        let new = [3u32, 1, 4, 1, 5];
        let check = |s: &Session, want: &[u32], what: &str| {
            let f = fresh(&m, want);
            let (k, v) = s.cache().layer(0).unwrap();
            let (fk, fv) = f.cache().layer(0).unwrap();
            assert!(max_diff(&flat(k), &flat(fk)) < TOL, "{arch} {what}: keys");
            assert!(max_diff(&flat(v), &flat(fv)) < TOL, "{arch} {what}: values");
            assert_eq!(s.tokens(), want, "{arch} {what}: tokens");
        };

        let mut d = fresh(&m, &ids);
        d.delete(5..12, Reposition::Compact, Mode::Splice).unwrap();
        check(&d, &[&ids[..5], &ids[12..]].concat(), "delete");

        let mut i = fresh(&m, &ids);
        i.insert_tokens(9, &new, Mode::Splice).unwrap();
        check(&i, &[&ids[..9], &new[..], &ids[9..]].concat(), "insert");

        let mut r = fresh(&m, &ids);
        r.replace_tokens(3..10, &new[..2], Mode::Splice).unwrap();
        check(&r, &[&ids[..3], &new[..2], &ids[10..]].concat(), "replace");

        // A spliced edit is NOT exact past layer 0: the tail remembers the old text.
        let mut want = fresh(&m, &[&ids[..5], &ids[12..]].concat());
        assert!(max_diff(&logits(&mut d), &logits(&mut want)) > 1e-3, "{arch}: splice looked exact");
        // ...until it is recomputed.
        d.recompute_from(5).unwrap();
        assert!(max_diff(&logits(&mut d), &logits(&mut want)) < TOL, "{arch}: recompute");
    }
}

#[test]
fn hidden_slots_act_like_deleted_ones() {
    for arch in ARCHS {
        let m = model(arch);
        let ids = seq(24, 5);
        let mut h = fresh(&m, &ids);
        h.hide(6..11, Mode::Exact).unwrap();
        let mut d = fresh(&m, &ids);
        d.delete(6..11, Reposition::KeepGaps, Mode::Exact).unwrap();
        assert!(max_diff(&logits(&mut h), &logits(&mut d)) < TOL, "{arch}: hide != delete");

        // A context that hid the slots from the start is the same as hiding then recomputing.
        let mut g = session(&m);
        let specs: Vec<SlotSpec> = ids
            .iter()
            .enumerate()
            .map(|(i, &t)| SlotSpec { visible: !(6..11).contains(&i), ..SlotSpec::token(t, Origin::Prompt) })
            .collect();
        g.feed_specs(specs).unwrap();
        assert!(max_diff(&logits(&mut h), &logits(&mut g)) < TOL, "{arch}: hidden prefill");

        // Splice hide/unhide is a round trip.
        let mut s = fresh(&m, &ids);
        let before = logits(&mut s);
        s.hide(2..9, Mode::Splice).unwrap();
        assert!(max_diff(&before, &logits(&mut s)) > 1e-4, "{arch}: hiding changed nothing");
        s.unhide(2..9, Mode::Splice).unwrap();
        assert!(max_diff(&before, &logits(&mut s)) < TOL, "{arch}: unhide");
    }
}

#[test]
fn shifting_positions_round_trips() {
    let m = model("qwen3");
    let ids = seq(16, 6);
    let mut s = fresh(&m, &ids);
    // Asking for logits after an edit re-runs the last slot, so compare the others.
    let keys = |s: &Session| flat(&s.cache().layer(2).unwrap().0.narrow(2, 0, 15).unwrap());
    let before = keys(&s);
    let lb = logits(&mut s);
    s.shift(4..16, 1000).unwrap();
    assert!(max_diff(&lb, &logits(&mut s)) > 1e-4);
    s.shift(4..16, -1000).unwrap();
    assert!(max_diff(&before, &keys(&s)) < TOL);
    assert!(max_diff(&lb, &logits(&mut s)) < TOL);
}

#[test]
fn snapshots_restore_and_evict_keeps_positions_contiguous() {
    let m = model("qwen2");
    let ids = seq(30, 7);
    let mut s = fresh(&m, &ids);
    let snap = s.snapshot();
    let lb = logits(&mut s);
    s.delete(3..20, Reposition::Compact, Mode::Splice).unwrap();
    s.restore(snap);
    assert!(max_diff(&lb, &logits(&mut s)) < TOL);
    assert_eq!(s.evict(4, 8).unwrap(), 18);
    let pos: Vec<i64> = s.cache().slots().iter().map(|x| x.pos).collect();
    assert_eq!(pos, (0..12).collect::<Vec<_>>());
    assert_eq!(s.tokens(), [&ids[..4], &ids[22..]].concat());
}

#[test]
fn soft_token_with_a_tokens_embedding_is_that_token() {
    let m = model("llama");
    let ids = seq(10, 8);
    let mut a = fresh(&m, &ids);
    let mut b = fresh(&m, &ids[..9]);
    let e = m.embed(&ids[9..]).unwrap();
    b.feed_soft(&e, &ids[9..]).unwrap();
    assert!(max_diff(&logits(&mut a), &logits(&mut b)) < TOL);
    assert_eq!(b.cache().slots()[9].origin, Origin::Soft);
}

#[test]
fn steering_add_ablate_and_writing_only() {
    let m = model("qwen3");
    let ids = seq(12, 9);
    let base = logits(&mut fresh(&m, &ids));
    let v = Tensor::ones(64, DType::F32, &Device::Cpu).unwrap();

    let mut s = session(&m);
    s.steers.push(Steer::add("zero", Site::Resid(1), v.clone(), 0.0));
    s.feed(&ids).unwrap();
    assert!(max_diff(&base, &logits(&mut s)) < TOL, "alpha 0 changed things");

    let mut s = session(&m);
    s.steers.push(Steer::add("push", Site::Resid(1), v.clone(), 3.0));
    s.feed(&ids).unwrap();
    assert!(max_diff(&base, &logits(&mut s)) > 1e-3, "push did nothing");

    // Writing-only steering leaves the prompt alone.
    let mut s = session(&m);
    s.steers.push(Steer::add("push", Site::Resid(1), v.clone(), 3.0).when(steering::When::Writing));
    s.feed(&ids).unwrap();
    assert!(max_diff(&base, &logits(&mut s)) < TOL, "writing-only touched the prompt");

    // Ablating a direction leaves no component along it at that site.
    // Steers run before user hooks, so a hook at the same site sees the result.
    let mut s = session(&m);
    s.steers.push(Steer::ablate("rm", vec![Site::Resid(0)], &v).unwrap());
    s.hooks.push(Box::new(Capture::new(vec![Site::Resid(0)])));
    let left = std::rc::Rc::new(std::cell::Cell::new(f32::NAN));
    let seen = left.clone();
    s.hooks.push(Box::new(move |ctx: &HookCtx<'_>, x: Tensor| -> Result<Tensor> {
        if ctx.site == Site::Resid(0) {
            let dot = x.broadcast_matmul(&Tensor::ones((64, 1), DType::F32, x.device())?)?;
            seen.set(dot.abs()?.max_all()?.to_scalar::<f32>()?);
        }
        Ok(x)
    }));
    s.feed(&ids).unwrap();
    assert!(left.get() < 1e-3, "component left after ablation: {}", left.get());
    assert!(max_diff(&base, &logits(&mut s)) > 1e-3, "ablation changed nothing");
}

#[test]
fn neurons_hook_matches_adding_the_write_vector() {
    // Pushing neuron n by c is the same as adding c * down_proj[:, n] after the MLP.
    let m = model("llama");
    let ids = seq(10, 10);
    let (layer, neuron, c) = (1usize, 17usize, 2.5f32);
    let mut delta = vec![0f32; 96];
    delta[neuron] = c;
    let mut a = session(&m);
    a.steers.push(Steer::add("n", Site::Neurons(layer), Tensor::new(delta, &Device::Cpu).unwrap(), 1.0));
    a.feed(&ids).unwrap();
    let mut b = session(&m);
    let w = m.neuron_write_vector(layer, neuron).unwrap();
    b.steers.push(Steer::add("w", Site::MlpOut(layer), w, c));
    b.feed(&ids).unwrap();
    assert!(max_diff(&logits(&mut a), &logits(&mut b)) < TOL);
}

#[test]
fn generate_callback_can_edit_mid_stream_and_hooks_steer_sampling() {
    let m = model("qwen2");
    let mut s = fresh(&m, &seq(8, 11));
    let mut lens = Vec::new();
    s.generate(12, |s, step| {
        if step.generated % 4 == 0 {
            s.delete(0..2, Reposition::Compact, Mode::Splice)?;
        }
        lens.push(s.len());
        Ok(Flow::Continue)
    })
    .unwrap();
    assert_eq!(s.len(), 8 + 12 - 3 * 2);
    let pos: Vec<i64> = s.cache().slots().iter().map(|x| x.pos).collect();
    assert_eq!(pos, (0..s.len() as i64).collect::<Vec<_>>());

    // A logits hook that bans everything but token 42 forces it.
    let mut bias = HashMap::new();
    for t in 0..VOCAB as u32 {
        if t != 42 {
            bias.insert(t, f32::NEG_INFINITY);
        }
    }
    s.hooks.push(Box::new(LogitBias(bias)));
    let step = s.step().unwrap();
    assert_eq!(step.token, 42);
}

#[test]
fn paired_directions_point_from_a_to_b() {
    let m = model("qwen3");
    let a = seq(8, 12);
    let mut b = a.clone();
    b[5] = 99;
    b[6] = 98;
    let dirs = steering::paired_directions(&m, &[(a.clone(), b.clone())], &[Site::Resid(2)]).unwrap();
    let d = &dirs[&Site::Resid(2)];
    // b's mean from the first difference minus a's.
    let ca = steering::probe(&m, &a, &[Site::Resid(2)]).unwrap();
    let cb = steering::probe(&m, &b, &[Site::Resid(2)]).unwrap();
    let ma = ca.get(Site::Resid(2)).unwrap().narrow(0, 5, 3).unwrap().mean(0).unwrap();
    let mb = cb.get(Site::Resid(2)).unwrap().narrow(0, 5, 3).unwrap().mean(0).unwrap();
    assert!(max_diff(&flat(d), &flat(&(mb - ma).unwrap())) < TOL);
}

#[test]
fn clearing_steers_and_recomputing_leaves_no_trace() {
    let m = model("qwen3");
    let ids = seq(12, 13);
    let v = Tensor::ones(64, DType::F32, &Device::Cpu).unwrap();
    let mut s = session(&m);
    s.steers.push(Steer::add("push", Site::Resid(1), v, 4.0));
    s.feed(&ids).unwrap();
    s.generate(6, |_, _| Ok(Flow::Continue)).unwrap();
    s.steers.clear();
    s.delete(12..s.len(), Reposition::Compact, Mode::Splice).unwrap();
    s.recompute_from(0).unwrap();
    assert!(max_diff(&logits(&mut s), &logits(&mut fresh(&m, &ids))) < TOL);
}

#[test]
fn one_vs_rest_with_two_categories_is_the_paired_direction() {
    let m = model("qwen2");
    let a = seq(9, 14);
    let mut b = a.clone();
    b[4] = 77;
    b[7] = 66;
    let sites = [Site::Resid(0), Site::Resid(2)];
    let paired = steering::paired_directions(&m, &[(a.clone(), b.clone())], &sites).unwrap();
    let groups = steering::one_vs_rest(&m, &[vec![a, b]], &sites).unwrap();
    for s in sites {
        assert!(max_diff(&flat(&groups[1][&s]), &flat(&paired[&s])) < TOL);
        assert!(max_diff(&flat(&groups[0][&s]), &flat(&paired[&s].neg().unwrap())) < TOL);
    }
}

#[test]
fn groups_file_parses() {
    let g = steering::read_groups(concat!(env!("CARGO_MANIFEST_DIR"), "/data/emotions/scenes.txt")).unwrap();
    assert_eq!(g.names, ["neutral", "joy", "sadness", "anger", "fear", "surprise", "disgust"]);
    assert!(g.rows.len() >= 16 && g.rows.iter().all(|r| r.len() == 7));
    for t in ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"] {
        let p = steering::read_pairs(format!("{}/data/big5/{t}.txt", env!("CARGO_MANIFEST_DIR"))).unwrap();
        assert_eq!(p.len(), 16, "{t}");
    }
}
