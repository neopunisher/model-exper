//! The canonical key space: generalized Procrustes over several views.

use model_exper::align;
use model_exper::canonical::{self, Canonical};
use nalgebra::{DMatrix, DVector};

/// A latent point per fact, (dim, n), full rank and not centred.
fn latent(dim: usize, n: usize) -> DMatrix<f64> {
    let q = align::haar(n, n, 99);
    DMatrix::from_fn(dim, n, |i, j| 4.0 * q[(j, i)] * (1.0 + i as f64 * 0.3) + 0.4)
}

struct World {
    names: Vec<String>,
    q: Vec<DMatrix<f64>>,
    mu: Vec<DVector<f64>>,
    a: Vec<f64>,
}

impl World {
    fn new(dims: &[usize], dim: usize) -> Self {
        let q = dims.iter().enumerate().map(|(i, &d)| align::haar(d, dim, 20 + i as u64)).collect();
        let mu = dims.iter().map(|&d| DVector::from_fn(d, |r, _| r as f64 * 0.1 - 1.0)).collect();
        let a = (0..dims.len()).map(|i| 1.5 + i as f64).collect();
        Self { names: (0..dims.len()).map(|i| format!("m{i}")).collect(), q, mu, a }
    }
    /// View i's key for latent point c: μ_i + a_i Q_i c.
    fn key(&self, i: usize, c: &DVector<f64>) -> DVector<f64> {
        &self.mu[i] + (&self.q[i] * c) * self.a[i]
    }
    fn keys(&self, i: usize, c: &DMatrix<f64>) -> DMatrix<f64> {
        DMatrix::from_columns(&c.column_iter().map(|col| self.key(i, &col.into_owned())).collect::<Vec<_>>())
    }
}

fn close(got: &[f32], want: &DVector<f64>, tol: f64) {
    let err = got.iter().zip(want.iter()).map(|(g, w)| (*g as f64 - w).abs()).fold(0.0, f64::max);
    assert!(err < tol, "off by {err}");
}

#[test]
fn recovers_planted_maps_with_missing_facts() {
    let (dim, n) = (5, 90);
    let w = World::new(&[8, 11, 6], dim);
    let c = latent(dim, n);
    let keys: Vec<DMatrix<f64>> = (0..3).map(|i| w.keys(i, &c)).collect();
    // Each view misses a different third of the facts, so their means differ.
    let has: Vec<Vec<bool>> = (0..3).map(|i| (0..n).map(|j| j % 3 != i).collect()).collect();
    let fit = canonical::fit(&w.names, &[1, 2, 3], &keys, &has, dim, 200).unwrap();
    assert!(fit.residual < 1e-10, "residual {}", fit.residual);
    let fresh = DVector::from_fn(dim, |i, _| (i as f64 * 1.3).cos() * 2.0);
    for a in 0..3 {
        for b in 0..3 {
            let map = fit.map(&w.names[a], &w.names[b]).unwrap();
            let za: Vec<f32> = w.key(a, &fresh).iter().map(|&x| x as f32).collect();
            close(&map.apply(&za), &w.key(b, &fresh), 1e-4);
        }
    }
    // Through the space by hand gives the same.
    let (va, vb) = (&fit.views[0], &fit.views[2]);
    let za: Vec<f32> = w.key(0, &fresh).iter().map(|&x| x as f32).collect();
    close(&vb.from_canonical(&va.to_canonical(&za)), &w.key(2, &fresh), 1e-4);
}

#[test]
fn matches_pairwise_procrustes_for_two_views() {
    // With two views sharing every fact, the canonical map is the pairwise rotation.
    let (dim, n) = (6, 50);
    let w = World::new(&[6, 6], dim);
    let c = latent(dim, n);
    let noise = |i: usize| DMatrix::from_fn(6, n, |r, j| ((r * 31 + j * 17 + i * 5) as f64).sin() * 0.05);
    let (ka, kb) = (w.keys(0, &c) + noise(0), w.keys(1, &c) + noise(1));
    let has = vec![vec![true; n]; 2];
    let fit = canonical::fit(&w.names, &[0, 0], &[ka.clone(), kb.clone()], &has, dim, 200).unwrap();
    let direct = align::procrustes(&ka, &kb, align::Scale::Spread, align::Fill::Full);
    let via = fit.map("m0", "m1").unwrap();
    let z: Vec<f32> = (0..6).map(|i| i as f32 * 0.5 - 1.0).collect();
    let (x, y) = (direct.apply(&z), via.apply(&z));
    let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(err < 1e-3, "canonical and direct differ by {err}");
}

#[test]
fn save_and_load_round_trip() {
    let (dim, n) = (4, 40);
    let w = World::new(&[5, 7], dim);
    let c = latent(dim, n);
    let keys = vec![w.keys(0, &c), w.keys(1, &c)];
    let has = vec![vec![true; n]; 2];
    let fit = canonical::fit(&w.names, &[3, 4], &keys, &has, dim, 50).unwrap();
    let dir = std::env::temp_dir().join(format!("canonical-test-{}", std::process::id()));
    fit.save(&dir).unwrap();
    let back = Canonical::load(&dir).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(back.views[1].block, 4);
    let z: Vec<f32> = (0..5).map(|i| i as f32).collect();
    let (x, y) = (fit.map("m0", "m1").unwrap().apply(&z), back.map("m0", "m1").unwrap().apply(&z));
    for (a, b) in x.iter().zip(&y) {
        assert!((a - b).abs() < 1e-3);
    }
}


fn byte_tok() -> model_exper::Tok {
    use std::str::FromStr;
    use tokenizers::Tokenizer;
    // Byte-level BPE with no merges: one token per byte, ids = byte values, spelled
    // with GPT-2's byte-to-unicode table.
    let printable = |b: u32| (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
    let mut vocab = serde_json::Map::new();
    let mut shifted = 0;
    for b in 0..256u32 {
        let ch = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            shifted += 1;
            char::from_u32(255 + shifted).unwrap()
        };
        vocab.insert(ch.to_string(), serde_json::json!(b));
    }
    let j = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [], "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                  "vocab": vocab, "merges": []},
    });
    model_exper::Tok::new(Tokenizer::from_str(&j.to_string()).unwrap())
}

fn tiny() -> model_exper::Model {
    use candle_core::{DType, Device};
    use candle_nn::{VarBuilder, VarMap};
    let cfg: model_exper::Config = serde_json::from_str(
        r#"{"model_type":"qwen3","hidden_size":64,"intermediate_size":96,"num_hidden_layers":3,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":256,
            "rms_norm_eps":1e-6,"rope_theta":10000.0}"#,
    )
    .unwrap();
    let vm = VarMap::new();
    model_exper::Model::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap()
}

fn fact(subject: &str, answer: &str) -> align::Fact {
    align::Fact {
        relation: "capital".into(),
        subject: subject.into(),
        answers: vec![answer.into()],
        prompt: format!("The capital of {subject} is"),
        prefix: format!("The capital of {subject}"),
    }
}

#[test]
fn trials_swap_one_slot() {
    use model_exper::Hook;
    let (m, tok) = (tiny(), byte_tok());
    let (x, y) = (fact("Spain", "Madrid"), fact("France", "Paris"));
    let e = align::encode(&tok, &x).unwrap().unwrap();
    assert_eq!(tok.decode(&e.ids[e.at..=e.at]).unwrap(), "n", "last subject token of Spain");
    let mut cap = align::KeyCapture::new(e.at, m.n_layers());
    align::greedy(&m, &e.ids, &mut [&mut cap as &mut dyn Hook], 1, &[], |_| false).unwrap();
    let own = cap.keys[1].as_ref().unwrap().to_vec1::<f32>().unwrap();
    let far: Vec<f32> = own.iter().enumerate().map(|(i, v)| v + if i % 2 == 0 { 30.0 } else { -30.0 }).collect();
    let t = canonical::trials(&m, &tok, &[], &x, &y, 1, vec![("plain".into(), None), ("own".into(), Some(own)), ("far".into(), Some(far))], 6)
        .unwrap();
    // Its own key changes nothing; a very different key changes the probabilities.
    assert_eq!(t[0].text, t[1].text);
    assert!((t[0].p_key - t[1].p_key).abs() < 1e-6 * t[0].p_key.max(1e-30) + 1e-12);
    assert!((t[0].p_prompt - t[1].p_prompt).abs() <= 1e-6 * t[0].p_prompt + 1e-12);
    assert!((t[2].p_key.ln() - t[0].p_key.ln()).abs() > 1e-3);
    assert!(t.iter().all(|r| r.p_key > 0.0 && r.p_key < 1.0));
}
