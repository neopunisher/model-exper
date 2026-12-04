//! The map of the canonical space (atlas), reading a typed text's key, `:canon embed`
//! through the REPL, and the picture map's maths (no CLIP weights needed).

mod common;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use common::{byte_tok, fact, tiny};
use model_exper::align::{self, Fact};
use model_exper::atlas::{self, Atlas};
use model_exper::canonical::{self, Canonical};
use model_exper::repl::{self, Ctx};
use model_exper::vision::{self, PictureMap};
use model_exper::{Hook, Session};
use nalgebra::{DMatrix, DVector};
use serde_json::Value;

const SUBJECTS: &[&str] = &[
    "France", "Spain", "Italy", "Peru", "Chile", "Kenya", "Japan", "Nepal", "Oman", "Fiji", "Laos", "Mali", "Chad", "Cuba", "Iran", "Iraq",
    "Togo", "Niger", "Gabon", "Ghana", "Benin", "Haiti", "Yemen", "Qatar", "Malta", "Tonga", "Samoa", "Palau", "Nauru", "Egypt",
];

fn facts() -> Vec<Fact> {
    SUBJECTS.iter().map(|s| fact(s, &format!("{s}-city"))).collect()
}

/// Two views of planted keys: m1 is an exact rotation and scaling of m0's.
fn planted(n: usize) -> (Canonical, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let (d0, d1, dim) = (7, 9, 5);
    let c = DMatrix::from_fn(dim, n, |i, j| ((i * 7 + j * 13) as f64 * 0.37).sin() * (1.0 + i as f64 * 0.4) + ((j * j) as f64 * 0.11).cos());
    let (q0, q1) = (align::haar(d0, dim, 3), align::haar(d1, dim, 4));
    let k0 = &q0 * &c * 2.0;
    let k1 = (&q1 * &c * 0.5).add_scalar(1.0);
    let cols = |m: &DMatrix<f64>| (0..n).map(|j| m.column(j).iter().map(|&x| x as f32).collect::<Vec<f32>>()).collect::<Vec<_>>();
    let fit = canonical::fit(&["m0".into(), "m1".into()], &[0, 0], &[k0.clone(), k1.clone()], &[vec![true; n], vec![true; n]], dim, 200).unwrap();
    (fit, cols(&k0), cols(&k1))
}

#[test]
fn atlas_places_facts_and_round_trips() {
    let f = facts();
    let (space, k0, mut k1) = planted(f.len());
    k1[0] = vec![0.0; k1[0].len()]; // m1 has no key for the first fact
    let a = Atlas::build(&space, &f, &[("m0", &k0), ("m1", &k1)]).unwrap();
    assert_eq!(a.entries.len(), f.len());
    assert_eq!(a.entries[0].models, vec!["m0".to_string()]);
    assert_eq!(a.entries[1].models, vec!["m0".to_string(), "m1".to_string()]);
    // Exact views: each fact's point is its own nearest, models agree perfectly, and
    // one model's key finds the same fact among the other's.
    for j in 0..f.len() {
        assert_eq!(a.nearest(&a.points.column(j).into_owned(), 1, None)[0].0, j);
    }
    assert!(a.agree_same > 0.999, "same-fact agreement {}", a.agree_same);
    assert!(a.agree_other < a.agree_same);
    assert!(a.retrieval.values().all(|&r| r > 0.999), "{:?}", a.retrieval);
    let total: f64 = a.explained.iter().sum();
    assert!(a.explained[0] >= a.explained[1] && a.explained[1] >= a.explained[2] && total <= 1.0 + 1e-9);
    // The projection of a fact's point is its stored coordinates.
    let p = a.project(&a.points.column(3).into_owned());
    for k in 0..3 {
        assert!((p[k] as f32 - a.entries[3].xyz[k]).abs() < 1e-4);
    }

    // Saved and loaded, it is the same map (points were once written transposed).
    let dir = std::env::temp_dir().join(format!("atlas-test-{}", std::process::id()));
    a.save(&dir).unwrap();
    let b = Atlas::load(&dir).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(b.entries.len(), a.entries.len());
    assert!((&b.points - &a.points).abs().max() < 1e-5);
    assert!((&b.axes - &a.axes).abs().max() < 1e-9 && (&b.centre - &a.centre).abs().max() < 1e-9);
    let q = DVector::from_fn(space.dim, |i, _| (i as f64).sin());
    assert_eq!(a.nearest(&q, 5, None).iter().map(|x| x.0).collect::<Vec<_>>(), b.nearest(&q, 5, None).iter().map(|x| x.0).collect::<Vec<_>>());
}

#[test]
fn templates_and_prefixes() {
    let f = fact("Peru", "Lima");
    assert_eq!(atlas::template(&f), "The capital of {} is");
    assert_eq!(atlas::prefix(Some("The capital of {} is"), "Chile"), "The capital of Chile");
    assert_eq!(atlas::prefix(None, "Chile"), "Chile");
}

#[test]
fn key_is_the_residual_at_the_last_subject_token() {
    // Reading the prefix alone gives the key the full prompt has at its subject token.
    let (m, tok) = (tiny(), byte_tok());
    let f = fact("Spain", "Madrid");
    let e = align::encode(&tok, &f).unwrap().unwrap();
    let mut cap = align::KeyCapture::new(e.at, m.n_layers());
    align::greedy(&m, &e.ids, &mut [&mut cap as &mut dyn Hook], 1, &[], |_| false).unwrap();
    let want = cap.keys[2].as_ref().unwrap().to_vec1::<f32>().unwrap();
    let got = atlas::key(&m, &tok, &atlas::prefix(Some(&atlas::template(&f)), "Spain"), 2).unwrap();
    let err = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(err < 1e-4, "off by {err}");
}

#[test]
fn canon_embed_through_the_repl() {
    // A space with the tiny model as one view (its real keys) and a rotated copy as
    // another, loaded the way the browser build loads it.
    let (m, tok) = (tiny(), byte_tok());
    let f = facts();
    let k0: Vec<Vec<f32>> = f.iter().map(|x| atlas::key(&m, &tok, &x.prefix, 1).unwrap()).collect();
    let d = k0[0].len();
    let q = align::haar(d + 3, d, 8);
    let k1: Vec<Vec<f32>> = k0.iter().map(|k| (&q * DVector::from_iterator(d, k.iter().map(|&x| x as f64))).iter().map(|&x| x as f32).collect()).collect();
    let cols = |k: &[Vec<f32>]| align::stack(&k.iter().map(Vec::as_slice).collect::<Vec<_>>());
    let mut space = canonical::fit(&["tiny".into(), "copy".into()], &[1, 1], &[cols(&k0), cols(&k1)], &[vec![true; f.len()], vec![true; f.len()]], 6, 200).unwrap();
    space.views[0].repo = "test/tiny".into();
    let a = Atlas::build(&space, &f, &[("tiny", &k0), ("copy", &k1)]).unwrap();

    let mut s = Session::new(Arc::new(m));
    let mut c = Ctx::new(tok, "test/tiny", false);
    repl::set_canonical(&mut c, space, a);
    let events: Rc<RefCell<Vec<Value>>> = Rc::default();
    let sink = events.clone();
    repl::set_sink(Some(Box::new(move |ev| sink.borrow_mut().push(ev))));
    repl::exec(&mut s, &mut c, ":canon embed rel=capital Spain").unwrap();
    // A model the browser build can't load is refused, not loaded.
    let err = repl::exec(&mut s, &mut c, ":canon embed models=copy Spain");
    repl::set_sink(None);
    assert!(err.is_err() || events.borrow().iter().any(|e| e["t"] == "error"));

    let ev = events.borrow().iter().find(|e| e["t"] == "canon_embed").cloned().expect("an embed event");
    assert_eq!(ev["relation"], "capital");
    assert_eq!(ev["prompt"], "The capital of Spain");
    let p = &ev["points"][0];
    assert_eq!(p["model"], "tiny");
    assert_eq!(p["nearest"][0]["subject"], "Spain");
    assert!(p["nearest"][0]["cos"].as_f64().unwrap() > 0.99);
    // The model answered another subject's prompt with the key swapped in.
    let rows = ev["ask"]["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(ev["ask"]["near_subject"], "Spain");
    assert_ne!(ev["ask"]["prompt_subject"], "Spain");
}

#[test]
fn picture_map_routes() {
    // Planted: "texts" (unit vectors in 12 dims) map linearly onto points in 4.
    let n = 40;
    let raw = DMatrix::from_fn(12, n, |i, j| ((i * 5 + j * 11) as f64 * 0.29).sin() + if i == j % 12 { 2.0 } else { 0.0 });
    let texts = DMatrix::from_columns(&raw.column_iter().map(|c| c.normalize()).collect::<Vec<_>>());
    let w = DMatrix::from_fn(4, 12, |i, j| ((i + 2 * j) as f64 * 0.7).cos());
    let points = &w * &texts;
    let mut pm = PictureMap::fit(&texts, &points, 1e-6);
    let col = |j: usize| texts.column(j).iter().map(|&x| x as f32).collect::<Vec<f32>>();
    // The linear route reproduces a training pair.
    assert!((pm.text_point(&col(5)) - points.column(5)).abs().max() < 1e-3);
    // The kernel route, made sharp, returns the nearest name's point.
    pm.tau = 1e4;
    assert!((pm.kernel_point(&col(7)) - points.column(7)).abs().max() < 1e-6);
    // The gap is the difference of means; with no gap the shifted route is the text route.
    pm.set_gap(&texts, &texts);
    assert!(pm.gap.norm() < 1e-12);
    assert!((pm.image_point(&col(3), true) - pm.text_point(&col(3))).abs().max() < 1e-9);
    // Saved and loaded.
    pm.kernel = true;
    let dir = std::env::temp_dir().join(format!("pictures-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    pm.save(&dir).unwrap();
    let back = PictureMap::load(&dir).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert!(back.kernel && back.tau == pm.tau);
    assert!((back.picture_point(&col(9)) - pm.picture_point(&col(9))).abs().max() < 1e-4);
    assert!((back.image_point(&col(9), false) - pm.image_point(&col(9), false)).abs().max() < 1e-4);
}

#[test]
fn clip_preprocessing() {
    // A 300x200 PNG, half red and half blue: shorter side to 224, centre crop, normalised.
    let img = image::RgbImage::from_fn(300, 200, |x, _| if x < 150 { image::Rgb([255, 0, 0]) } else { image::Rgb([0, 0, 255]) });
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let px = vision::pixels(&png).unwrap();
    assert_eq!(px.len(), 3 * 224 * 224);
    let at = |c: usize, x: usize, y: usize| px[c * 224 * 224 + y * 224 + x];
    // Left edge red, right edge blue, in CLIP's normalised units.
    assert!((at(0, 2, 100) - (1.0 - 0.481_454_66) / 0.268_629_54).abs() < 1e-3);
    assert!((at(2, 221, 100) - (1.0 - 0.408_210_73) / 0.275_777_1).abs() < 1e-3);
    assert!(vision::pixels(b"not an image").is_err());
}
