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
