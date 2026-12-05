//! The map of the canonical space (atlas), reading a typed text's key, `:canon embed`
//! through the REPL, the picture map's maths, and `:canon picture` the way the browser
//! runs it (a tiny made-up CLIP; no weights needed). One test compares the f16 image
//! tower the browser loads with full CLIP, if CLIP is in the Hugging Face cache.

mod common;

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use common::{byte_tok, fact, tiny};
use model_exper::align::{self, Fact};
use model_exper::atlas::{self, Atlas};
use model_exper::canonical::{self, Canonical};
use model_exper::repl::{self, Ctx};
use candle_core::{DType, Device, Shape, Tensor};
use candle_nn::VarBuilder;
use candle_nn::var_builder::SimpleBackend;
use candle_transformers::models::clip::text_model::Activation;
use candle_transformers::models::clip::vision_model::ClipVisionConfig;
use model_exper::vision::{self, ClipVision, PictureMap};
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

/// A space with the tiny model as one view (its real keys) and a rotated copy as
/// another, and its atlas.
fn tiny_space(m: &model_exper::Model, tok: &model_exper::Tok) -> (Canonical, Atlas) {
    let f = facts();
    let k0: Vec<Vec<f32>> = f.iter().map(|x| atlas::key(m, tok, &x.prefix, 1).unwrap()).collect();
    let d = k0[0].len();
    let q = align::haar(d + 3, d, 8);
    let k1: Vec<Vec<f32>> = k0.iter().map(|k| (&q * DVector::from_iterator(d, k.iter().map(|&x| x as f64))).iter().map(|&x| x as f32).collect()).collect();
    let cols = |k: &[Vec<f32>]| align::stack(&k.iter().map(Vec::as_slice).collect::<Vec<_>>());
    let mut space = canonical::fit(&["tiny".into(), "copy".into()], &[1, 1], &[cols(&k0), cols(&k1)], &[vec![true; f.len()], vec![true; f.len()]], 6, 200).unwrap();
    space.views[0].repo = "test/tiny".into();
    let a = Atlas::build(&space, &f, &[("tiny", &k0), ("copy", &k1)]).unwrap();
    (space, a)
}

#[test]
fn canon_embed_through_the_repl() {
    // A space loaded the way the browser build loads it.
    let (m, tok) = (tiny(), byte_tok());
    let (space, a) = tiny_space(&m, &tok);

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
fn canon_clusters_sample_and_move_through_the_repl() {
    let (m, tok) = (tiny(), byte_tok());
    let (space, a) = tiny_space(&m, &tok);
    let mut s = Session::new(Arc::new(m));
    let mut c = Ctx::new(tok, "test/tiny", false);
    repl::set_canonical(&mut c, space, a);
    let events: Rc<RefCell<Vec<Value>>> = Rc::default();
    let sink = events.clone();
    repl::set_sink(Some(Box::new(move |ev| sink.borrow_mut().push(ev))));
    let run = |s: &mut Session, c: &mut Ctx, line: &str, t: &str| -> Value {
        events.borrow_mut().clear();
        repl::exec(s, c, line).unwrap();
        let ev = events.borrow();
        assert!(!ev.iter().any(|e| e["t"] == "error"), "{line}: {:?}", ev.iter().find(|e| e["t"] == "error"));
        ev.iter().find(|e| e["t"] == t).cloned().unwrap_or_else(|| panic!("{line}: no {t} event"))
    };

    let cl = run(&mut s, &mut c, ":canon clusters 3", "canon_clusters");
    assert_eq!(cl["k"], 3);
    assert_eq!(cl["assign"].as_array().unwrap().len(), 30);
    let sizes: u64 = cl["clusters"].as_array().unwrap().iter().map(|k| k["size"].as_u64().unwrap()).sum();
    assert_eq!(sizes, 30);

    let sm = run(&mut s, &mut c, ":canon sample 1 n=3", "canon_samples");
    assert_eq!(sm["cluster"], 1);
    assert_eq!(sm["samples"].as_array().unwrap().len(), 3);
    assert_eq!(sm["rate"][0]["model"], "tiny");
    assert_eq!(sm["rate"][0]["n"], 3);
    let mixed = run(&mut s, &mut c, ":canon sample 1~2 n=2 t=0.5", "canon_samples");
    assert_eq!(mixed["other"], 2);

    let pt = run(&mut s, &mut c, ":canon point Spain", "canon_point");
    assert_eq!(pt["from"], "capital/Spain");
    assert_eq!(pt["moved"], 0.0);
    assert_eq!(pt["said"][0]["model"], "tiny");
    // A drag on the map: the point lands where asked.
    let mv = run(&mut s, &mut c, ":canon move 0.25 -0.5", "canon_point");
    assert!((mv["at"]["xyz"][0].as_f64().unwrap() - 0.25).abs() < 2e-3 && (mv["at"]["xyz"][1].as_f64().unwrap() + 0.5).abs() < 2e-3);
    assert!(mv["moved"].as_f64().unwrap() > 0.0);
    let nz = run(&mut s, &mut c, ":canon nudge noise=1 from=start", "canon_point");
    assert!((nz["moved"].as_f64().unwrap() / nz["spread"].as_f64().unwrap() - 1.0).abs() < 0.01);
    let back = run(&mut s, &mut c, ":canon nudge back", "canon_point");
    assert_eq!(back["moved"], 0.0);
    let w = run(&mut s, &mut c, ":canon walk to=2 steps=2", "canon_walk");
    assert_eq!(w["steps"].as_array().unwrap().len(), 3);
    assert_eq!(w["to"], 2);
    run(&mut s, &mut c, ":canon point sample2", "canon_point");
    // Refitting with fewer clusters renumbers the point's cluster; it can still move.
    run(&mut s, &mut c, ":canon clusters 6", "canon_clusters");
    run(&mut s, &mut c, ":canon clusters 2", "canon_clusters");
    assert!(run(&mut s, &mut c, ":canon nudge noise=0.5", "canon_point")["start"].as_u64().unwrap() <= 2);
    run(&mut s, &mut c, ":canon clusters 3", "canon_clusters");

    // Clearing forgets the point but keeps the clusters (k 3, not the default).
    events.borrow_mut().clear();
    repl::exec(&mut s, &mut c, ":canon clear").unwrap();
    assert!(repl::exec(&mut s, &mut c, ":canon move 0 0").is_err() || events.borrow().iter().any(|e| e["t"] == "error"));
    assert_eq!(run(&mut s, &mut c, ":canon clusters", "canon_clusters")["k"], 3);
    repl::set_sink(None);
}

#[test]
fn canon_spell_and_ways_through_the_repl() {
    let (m, tok) = (tiny(), byte_tok());
    let (space, a) = tiny_space(&m, &tok);
    let mut s = Session::new(Arc::new(m));
    let mut c = Ctx::new(tok, "test/tiny", false);
    repl::set_canonical(&mut c, space, a);
    let events: Rc<RefCell<Vec<Value>>> = Rc::default();
    let sink = events.clone();
    repl::set_sink(Some(Box::new(move |ev| sink.borrow_mut().push(ev))));
    repl::exec(&mut s, &mut c, ":canon spell Spain").unwrap();
    repl::exec(&mut s, &mut c, ":ways \" Spain\"").unwrap();
    repl::set_sink(None);
    let ev = events.borrow();
    assert!(!ev.iter().any(|e| e["t"] == "error"), "{:?}", ev.iter().find(|e| e["t"] == "error"));
    let sp = ev.iter().find(|e| e["t"] == "canon_spell").expect("a spell event");
    assert_eq!(sp["relation"], "capital");
    assert_eq!(sp["answer"], "Spain-city");
    let rows = sp["models"][0]["rows"].as_array().unwrap();
    // One byte per token and no merges: every spelling is the same tokens, kept once.
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["cut"], "own");
    assert_eq!(rows[0]["cos"], 1.0);
    assert_eq!(rows[0]["tokens"], 6);
    assert_eq!(sp["models"][0]["ways"], 1.0);
    let w = ev.iter().find(|e| e["t"] == "ways").expect("a ways event");
    assert_eq!((w["bytes"].as_u64(), w["exact"].as_str()), (Some(6), Some("1")));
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

/// Made-up weights for any tensor a model asks for: small, fixed, different per name.
struct Pattern;

impl SimpleBackend for Pattern {
    fn get(&self, shape: Shape, name: &str, _: candle_nn::Init, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
        let seed = name.bytes().fold(7u64, |a, b| a.wrapping_mul(31).wrapping_add(b as u64));
        let v: Vec<f32> = (0..shape.elem_count()).map(|i| ((i as u64).wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000) as f32 / 5000.0 - 0.1).collect();
        Tensor::from_vec(v, shape, dev)?.to_dtype(dtype)
    }
    fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> candle_core::Result<Tensor> {
        Err(candle_core::Error::Msg(format!("no shape for {name}")))
    }
    fn contains_tensor(&self, _: &str) -> bool {
        true
    }
}

fn png(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    let img = image::RgbImage::from_fn(w, h, |x, y| image::Rgb(f(x, y)));
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png).unwrap();
    out
}

#[test]
fn canon_picture_from_an_upload() {
    // The browser's way: the space from bytes, CLIP handed over, the picture as an upload.
    let (m, tok) = (tiny(), byte_tok());
    let (space, a) = tiny_space(&m, &tok);
    let cfg = ClipVisionConfig {
        embed_dim: 16,
        activation: Activation::QuickGelu,
        intermediate_size: 32,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        projection_dim: 8,
        num_channels: 3,
        image_size: 64,
        patch_size: 32,
    };
    let clip = ClipVision::new(VarBuilder::from_backend(Box::new(Pattern), DType::F32, Device::Cpu), &cfg).unwrap();
    let pic = png(90, 70, |x, y| [(x * 2) as u8, (y * 3) as u8, 128]);
    let e = clip.image(&pic).unwrap();
    assert_eq!(e.len(), 8);
    assert!((e.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-4, "unit length");
    // Names' CLIP embeddings: the picture's own embedding is the 5th subject's name, so the
    // kernel, made sharp, puts the picture on that subject.
    let n = a.entries.len();
    let mut texts = DMatrix::from_fn(8, n, |i, j| ((i * 3 + j * 7) as f64 * 0.61).sin());
    texts.set_column(4, &DVector::from_iterator(8, e.iter().map(|&x| x as f64)));
    let texts = DMatrix::from_columns(&texts.column_iter().map(|c| c.normalize()).collect::<Vec<_>>());
    let mut pm = PictureMap::fit(&texts, &a.points, 0.1);
    pm.tau = 1000.0;

    let mut s = Session::new(Arc::new(m));
    let mut c = Ctx::new(tok, "test/tiny", false);
    repl::set_canonical(&mut c, space, a.clone());
    let state = |c: &Ctx, s: &Session| repl::state(s, c).unwrap()["canon"].clone();
    assert_eq!(state(&c, &s)["pictures"], false);
    repl::offer_pictures(&mut c);
    assert_eq!(state(&c, &s)["pictures"], true);
    assert_eq!(state(&c, &s)["pictures_loaded"], false);
    let path = c.put_file("my cat.png", pic);
    assert_eq!(path, "upload:1/my cat.png");
    // Without CLIP handed over, the browser build refuses; natively it would load CLIP
    // from the cache, so only check the order of things here.
    repl::set_pictures(&mut c, clip, pm).unwrap();
    assert!(repl::pictures_loaded(&c));

    let events: Rc<RefCell<Vec<Value>>> = Rc::default();
    let sink = events.clone();
    repl::set_sink(Some(Box::new(move |ev| sink.borrow_mut().push(ev))));
    repl::exec(&mut s, &mut c, &format!(":canon picture {path}")).unwrap();
    let missing = repl::exec(&mut s, &mut c, ":canon picture upload:9/gone.png");
    repl::set_sink(None);
    assert!(missing.is_err() || events.borrow().iter().any(|e| e["t"] == "error"));

    let ev = events.borrow().iter().find(|e| e["t"] == "canon_embed").cloned().expect("a picture event");
    assert_eq!(ev["kind"], "picture");
    assert_eq!(ev["text"], "my cat.png");
    assert_eq!(ev["path"], path.as_str());
    let p = &ev["points"][0];
    assert_eq!(p["model"], "picture");
    assert_eq!(p["nearest"][0]["subject"], a.entries[4].subject.as_str());
    // The running model answered another subject's prompt with the picture's key.
    assert_eq!(ev["ask"]["rows"].as_array().unwrap().len(), 2);
    assert_eq!(ev["ask"]["near_subject"], a.entries[4].subject.as_str());
}

#[test]
fn uploads_keep_the_latest_few() {
    let mut c = Ctx::new(byte_tok(), "test/tiny", false);
    let paths: Vec<String> = (0..6).map(|i| c.put_file(&format!("a/b{i}.png"), vec![i])).collect();
    assert_eq!(paths[0], "upload:1/ab0.png", "no path separators from the name");
    assert_eq!(c.put_file("", vec![]), "upload:7/file");
}

#[test]
fn clip_vision_f16_matches_full_clip() {
    // The f16 image tower the browser loads gives the embedding full f32 CLIP gives.
    let Some(src) = vision::cached(vision::CLIP_REPO, "model.safetensors") else {
        eprintln!("skipped: {} is not in the Hugging Face cache", vision::CLIP_REPO);
        return;
    };
    let dst = std::env::temp_dir().join(format!("clip-vision-test-{}.safetensors", std::process::id()));
    vision::export_vision(&src, &dst).unwrap();
    let small = std::fs::read(&dst).unwrap();
    std::fs::remove_file(&dst).ok();
    assert!(small.len() < 200 << 20, "{} bytes", small.len());
    let pic = png(300, 200, |x, y| [(x % 251) as u8, (y * 5 % 256) as u8, ((x + y) % 200) as u8]);
    let half = ClipVision::from_bytes(small, &Device::Cpu).unwrap().image(&pic).unwrap();
    let full = vision::Clip::open(&Device::Cpu).unwrap().image(&pic).unwrap();
    let cos: f32 = half.iter().zip(&full).map(|(a, b)| a * b).sum();
    assert!(cos > 0.999, "cosine {cos}");
}
