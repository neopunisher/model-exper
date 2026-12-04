//! The alignment pieces: answer judging, the Procrustes fit, and the swap hook.

use std::sync::Arc;

use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use model_exper::align::{self, Fill, KeyCapture, Scale, Swap, Verdict};
use model_exper::{Config, Hook, Model};
use nalgebra::DMatrix;

fn answers(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| s.to_string()).collect()
}

#[test]
fn judging_answers() {
    let paris = answers(&["Paris"]);
    assert_eq!(align::judge(" Paris.", &paris, false), Verdict::Yes);
    assert_eq!(align::judge(" \"paris\"", &paris, false), Verdict::Yes);
    assert_eq!(align::judge(" the Paris of", &paris, false), Verdict::Yes);
    assert_eq!(align::judge(" Par", &paris, false), Verdict::Open);
    assert_eq!(align::judge(" Paris", &paris, false), Verdict::Open);
    assert_eq!(align::judge(" Paris", &paris, true), Verdict::Yes);
    assert_eq!(align::judge(" Parisian", &paris, false), Verdict::No);
    assert_eq!(align::judge(" London", &paris, false), Verdict::No);
    // A one-letter symbol needs a word boundary.
    let carbon = answers(&["C"]);
    assert_eq!(align::judge(" C.", &carbon, false), Verdict::Yes);
    assert_eq!(align::judge(" Ca", &carbon, false), Verdict::No);
    assert_eq!(align::judge(" Copper", &carbon, true), Verdict::No);
}

fn random(d: usize, n: usize, seed: u64) -> DMatrix<f64> {
    // Columns of a random orthogonal matrix are good enough as "data" here, scaled.
    let q = align::haar(d.max(n), d.max(n), seed);
    DMatrix::from_fn(d, n, |i, j| 3.0 * q[(i, j)] + 0.5 * ((i + 2 * j) % 7) as f64)
}

#[test]
fn procrustes_recovers_a_planted_map() {
    for (d_a, d_b) in [(12, 12), (10, 14)] {
        let a = random(d_a, 60, 1);
        // B = μ + s R A with R semi-orthogonal (d_b, d_a).
        let r = align::haar(d_b, d_a, 2);
        let mu = DMatrix::from_fn(d_b, 1, |i, _| i as f64 - 3.0);
        let b = DMatrix::from_fn(d_b, 60, |i, j| mu[(i, 0)] + 2.5 * (&r * a.column(j))[i]);
        let map = align::procrustes(&a, &b, Scale::Spread, Fill::Full);
        assert!((map.s - 2.5).abs() < 1e-9, "scale {}", map.s);
        let lsq = align::procrustes(&a, &b, Scale::LeastSquares, Fill::Full);
        assert!((lsq.s - 2.5).abs() < 1e-9, "least-squares scale {}", lsq.s);
        // The fitted map is exactly z -> μ + 2.5 R z.
        let fresh: Vec<f32> = (0..d_a).map(|i| (i as f32 * 0.7).sin()).collect();
        let z = DMatrix::from_fn(d_a, 1, |k, _| fresh[k] as f64);
        let want: Vec<f64> = (&mu + (&r * &z) * 2.5).iter().copied().collect();
        let got = map.apply(&fresh);
        for (g, w) in got.iter().zip(&want) {
            assert!((*g as f64 - w).abs() < 1e-4, "{g} vs {w}");
        }
    }
}

#[test]
fn chaining_is_composition() {
    let (a, b, c) = (random(8, 40, 3), random(9, 40, 4), random(7, 40, 5));
    let ab = align::procrustes(&a, &b, Scale::Spread, Fill::Full);
    let bc = align::procrustes(&b, &c, Scale::Spread, Fill::Full);
    let ac = ab.then(&bc);
    let z: Vec<f32> = (0..8).map(|i| i as f32 * 0.3 - 1.0).collect();
    let two = bc.apply(&ab.apply(&z));
    let one = ac.apply(&z);
    for (x, y) in two.iter().zip(&one) {
        assert!((x - y).abs() < 1e-4);
    }
}

#[test]
fn span_fill_ignores_directions_outside_the_training_keys() {
    // 5 training keys in 12 dims span at most 4 centred directions.
    let (a, b) = (random(12, 5, 6), random(12, 5, 7));
    let map = align::procrustes(&a, &b, Scale::One, Fill::Span);
    let svd = map.r.clone().svd(false, false);
    let rank = svd.singular_values.iter().filter(|&&s| s > 1e-6).count();
    assert_eq!(rank, 4);
    let full = align::procrustes(&a, &b, Scale::One, Fill::Full);
    let ortho = full.r.transpose() * &full.r;
    assert!((ortho - DMatrix::identity(12, 12)).norm() < 1e-9);
}

fn tiny() -> Arc<Model> {
    let cfg: Config = serde_json::from_str(
        r#"{"model_type":"qwen3","hidden_size":64,"intermediate_size":96,"num_hidden_layers":3,
            "num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":101,
            "rms_norm_eps":1e-6,"rope_theta":10000.0}"#,
    )
    .unwrap();
    let vm = VarMap::new();
    Arc::new(Model::new(&cfg, VarBuilder::from_varmap(&vm, DType::F32, &Device::Cpu)).unwrap())
}

#[test]
fn swapping_in_a_key() {
    let m = tiny();
    let (x, y) = (vec![5u32, 17, 42, 9, 33], vec![5u32, 17, 71, 9, 33]);
    let capture = |ids: &[u32], at: usize| {
        let mut cap = KeyCapture::new(at, m.n_layers());
        align::greedy(&m, ids, &mut [&mut cap as &mut dyn Hook], 4, &[], |_| false).unwrap();
        cap.keys.into_iter().map(|k| k.unwrap().to_vec1::<f32>().unwrap()).collect::<Vec<_>>()
    };
    let kx = capture(&x, 2);
    let plain_x = align::greedy(&m, &x, &mut [], 6, &[], |_| false).unwrap();
    let plain_y = align::greedy(&m, &y, &mut [], 6, &[], |_| false).unwrap();
    // x with its own key changes nothing.
    let mut own = Swap::new(&m, 1, 2, &kx[1]).unwrap();
    assert_eq!(align::greedy(&m, &x, &mut [&mut own as &mut dyn Hook], 6, &[], |_| false).unwrap(), plain_x);
    // y's final-block state at x's last slot makes x predict y's next token.
    let last = m.n_layers() - 1;
    let mut sw = Swap::new(&m, last, 4, &capture(&y, 4)[last]).unwrap();
    let swapped = align::greedy(&m, &x, &mut [&mut sw as &mut dyn Hook], 1, &[], |_| false).unwrap();
    assert_eq!(swapped[0], plain_y[0]);
    // A different key at block 0 reaches the last block's state at later slots. (Greedy
    // tokens of a random model may not move, so compare the states.)
    let mut early = Swap::new(&m, 0, 2, &capture(&y, 2)[0]).unwrap();
    let mut after = KeyCapture::new(4, m.n_layers());
    align::greedy(&m, &x, &mut [&mut early as &mut dyn Hook, &mut after], 1, &[], |_| false).unwrap();
    let moved = after.keys[last].as_ref().unwrap().to_vec1::<f32>().unwrap();
    let before = &capture(&x, 4)[last];
    let diff = moved.iter().zip(before).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(diff > 1e-4, "the swap did not reach later slots ({diff})");
}

#[test]
fn top_k_rotation_recovers_a_map_inside_a_subspace() {
    // A's keys live in a 4-dim subspace of 10 dims; B = μ + 2 R A.
    let (d_a, d_b, n) = (10, 12, 50);
    let basis = align::haar(d_a, 4, 8);
    let coords = random(4, n, 9);
    let a = &basis * &coords;
    let r = align::haar(d_b, d_a, 10);
    let b = (&r * &a) * 2.0;
    let pa = align::principal(&align::center(&a).1, 6);
    assert_eq!(pa.ncols(), 4, "only 4 directions have variance");
    let map = align::procrustes_top(&a, &b, 4);
    assert!((map.s - 2.0).abs() < 1e-9, "scale {}", map.s);
    let z: Vec<f32> = (&basis * DMatrix::from_fn(4, 1, |i, _| i as f64 - 1.5)).iter().map(|&x| x as f32).collect();
    let want: Vec<f64> = (&r * DMatrix::from_fn(d_a, 1, |i, _| z[i] as f64) * 2.0).iter().copied().collect();
    for (g, w) in map.apply(&z).iter().zip(&want) {
        assert!((*g as f64 - w).abs() < 1e-4, "{g} vs {w}");
    }
    // With k = 1 only the largest direction carries over: the output varies along one line.
    let one = align::procrustes_top(&a, &b, 1);
    let rank = one.r.clone().svd(false, false).singular_values.iter().filter(|&&s| s > 1e-9).count();
    assert_eq!(rank, 1);
}

#[test]
fn ridge_recovers_a_linear_map_and_shrinks() {
    let (d_a, d_b, n) = (6, 5, 80);
    let a = random(d_a, n, 11);
    let w = DMatrix::from_fn(d_b, d_a, |i, j| ((i * 3 + j) % 5) as f64 - 2.0);
    let b = &w * &a;
    let fit = align::ridge(&a, &b, 1e-9, false);
    assert!((&fit.r - &w).norm() < 1e-4, "{}", (&fit.r - &w).norm());
    // A big penalty shrinks the map; rescaling restores B's spread on the training keys.
    let (_, za) = align::center(&a);
    let (_, zb) = align::center(&b);
    let shrunk = align::ridge(&a, &b, 100.0, false);
    assert!((&shrunk.r * &za).norm() < 0.5 * zb.norm());
    let rescaled = align::ridge(&a, &b, 100.0, true);
    assert!(((&rescaled.r * &za).norm() * rescaled.s - zb.norm()).abs() < 1e-6);
}

#[test]
fn continuation_logprobs_match_step_by_step() {
    let m = tiny();
    let ids = [5u32, 17, 42];
    let conts = vec![vec![9u32], vec![9u32, 33, 1], vec![70u32, 2]];
    let got = align::continuation_logprobs(&m, &ids, &conts, &mut []).unwrap();
    for (c, g) in conts.iter().zip(&got) {
        // The same sum from fresh runs of the whole sequence, one prefix at a time.
        let mut want = 0.0;
        for j in 0..c.len() {
            let mut seq = ids.to_vec();
            seq.extend_from_slice(&c[..j]);
            let l = align::continuation_logprobs(&m, &seq, &[vec![c[j]]], &mut []).unwrap()[0];
            want += l;
        }
        assert!((g - want).abs() < 1e-4, "{g} vs {want}");
        assert!(*g < 0.0);
    }
    // A swap in the prompt is the same as greedy's: the first token's log-probability
    // ranks the swapped run's greedy pick highest.
    let key: Vec<f32> = (0..m.hidden_size()).map(|i| (i as f32 * 0.37).sin() * 4.0).collect();
    let mut sw = Swap::new(&m, 1, 1, &key).unwrap();
    let pick = align::greedy(&m, &ids, &mut [&mut sw as &mut dyn Hook], 1, &[], |_| false).unwrap()[0];
    let all: Vec<Vec<u32>> = (0..101).map(|t| vec![t]).collect();
    let mut sw = Swap::new(&m, 1, 1, &key).unwrap();
    let lp = align::continuation_logprobs(&m, &ids, &all, &mut [&mut sw as &mut dyn Hook]).unwrap();
    let best = (0..101).max_by(|&a, &b| lp[a].total_cmp(&lp[b])).unwrap();
    assert_eq!(best as u32, pick);
}
