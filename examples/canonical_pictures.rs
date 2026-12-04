//! Pictures into the canonical key space, through CLIP, and how well that works.
//!
//! Fits [`model_exper::vision::PictureMap`]: ridge from CLIP's text embedding of each
//! known subject's name ("a photo of giraffe.") to that subject's canonical point
//! (the atlas next to the space). Then measures it:
//!
//! 1. Text, held out: subjects in Plato's Key's test split, their CLIP text mapped into
//!    the space; is the nearest known subject the same one? (The ridge penalty is picked
//!    on the validation split.)
//! 2. Pictures: COCO 2014 test images whose captions name exactly one animal from
//!    data/facts/animal_young.txt (made by the prep step below). Is the nearest baby-
//!    animal subject the right animal? CLIP's own zero-shot choice among the same
//!    animal names is the ceiling. Two routes: the linear map (with the modality-gap
//!    shift on and off) and the kernel (softmax over CLIP similarity to every known
//!    subject's name, at four sharpnesses); and each fitted without any animal subjects,
//!    to see how much hangs on having seen those names. The route that does better on
//!    the pictures is the one saved.
//! 3. End to end: the picture's point carried into Qwen3-0.6B and SmolLM2-360M as a
//!    key, swapped into "A baby dog is called a" (cat for dogs): does the model name
//!    the pictured animal's young? Compared with no swap, with the model's own key for
//!    the animal's name, and with the space's own point for the animal (the mean of the
//!    models' keys for it, no picture), the best a picture's point could do.
//!
//! The fitted map is saved to out/platos/canonical/256/pictures.{json,safetensors} for
//! `:canon picture` and the playground. Results go to out/pictures/results.json.
//!
//! Images: python3 -I examples/pictures/prep_coco.py . out/pictures/coco (needs the
//! nlphuji/mscoco_2014_5k_test_image_text_retrieval dataset in the Hugging Face cache).
//!
//! cargo run --release --features metal --example canonical_pictures -- [--min-free 25] [--no-swaps]

#[path = "platos/shared.rs"]
mod shared;

use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::DType;
use model_exper::align::{self, Split};
use model_exper::atlas::{self, Atlas};
use model_exper::canonical::{self, Canonical};
use model_exper::vision::{self, Clip, PictureMap};
use model_exper::{load, repl};
use nalgebra::{DMatrix, DVector};
use serde_json::{Value, json};
use shared::*;

fn cols(v: &[Vec<f32>]) -> DMatrix<f64> {
    align::stack(&v.iter().map(Vec::as_slice).collect::<Vec<_>>())
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
    let n = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    d / (n(a) * n(b)).max(1e-30)
}

/// Rank of the first entry named `subject` among the nearest (1-based; 0 if not in `k`).
fn rank(atlas: &Atlas, p: &DVector<f64>, subject: &str, relation: Option<&str>, k: usize) -> usize {
    atlas.nearest(p, k, relation).iter().position(|&(j, _)| atlas.entries[j].subject == subject).map_or(0, |r| r + 1)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    MIN_FREE.store(flag("--min-free").and_then(|v| v.parse().ok()).unwrap_or(25), Ordering::Relaxed);
    check_memory("starting")?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("out/platos/canonical/256");
    let space = Canonical::load(&dir).context("run examples/platos_canonical.rs first")?;
    let atlas = Atlas::load(&dir).context("no atlas.json: run `:canon` once in the REPL to build it")?;
    let device = load::device(false)?;
    repl::set_sink(Some(Box::new(|_| {})));

    // CLIP text for every known subject.
    let t0 = Instant::now();
    let clip = Clip::open(&device)?;
    let texts = clip.text(&atlas.entries.iter().map(|e| vision::caption(&e.subject)).collect::<Vec<_>>())?;
    println!("CLIP text for {} subjects ({:.1}s)", texts.len(), t0.elapsed().as_secs_f32());
    let split: Vec<Split> = atlas.entries.iter().map(|e| align::split_of(&e.subject)).collect();
    let pick = |f: &dyn Fn(usize) -> bool| (0..atlas.entries.len()).filter(|&j| f(j)).collect::<Vec<_>>();
    let fit_on = |idx: &[usize], alpha: f64| {
        let t = cols(&idx.iter().map(|&j| texts[j].clone()).collect::<Vec<_>>());
        PictureMap::fit(&t, &atlas.points.select_columns(idx), alpha)
    };

    // 1. Text, held out.
    let train = pick(&|j| split[j] == Split::Train);
    let eval = |m: &PictureMap, idx: &[usize]| {
        let (mut top1, mut top5) = (0, 0);
        for &j in idx {
            let r = rank(&atlas, &m.text_point(&texts[j]), &atlas.entries[j].subject, None, 5);
            top1 += (r == 1) as usize;
            top5 += (r >= 1) as usize;
        }
        (top1 as f64 / idx.len() as f64, top5 as f64 / idx.len() as f64)
    };
    let (val, test) = (pick(&|j| split[j] == Split::Val), pick(&|j| split[j] == Split::Test));
    let mut best = (0.0, 1.0);
    let mut sweep = Vec::new();
    for alpha in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0] {
        let (v1, v5) = eval(&fit_on(&train, alpha), &val);
        println!("  ridge alpha {alpha:<5}: validation top-1 {:.1}%, top-5 {:.1}%", 100.0 * v1, 100.0 * v5);
        sweep.push(json!({"alpha": alpha, "val_top1": v1, "val_top5": v5}));
        if v1 > best.0 {
            best = (v1, alpha);
        }
    }
    let alpha = best.1;
    let (t1, t5) = eval(&fit_on(&train, alpha), &test);
    println!(
        "text → space, held out: top-1 {:.1}%, top-5 {:.1}% of {} test subjects among {} known (chance {:.2}%)",
        100.0 * t1, 100.0 * t5, test.len(), atlas.entries.len(), 100.0 / atlas.entries.len() as f64
    );

    // The maps: on every subject (the one saved), and on every subject but the animals.
    let all: Vec<usize> = (0..atlas.entries.len()).collect();
    let no_animals = pick(&|j| atlas.entries[j].relation != "animal_young");
    let mut full = fit_on(&all, alpha);
    let mut blind = fit_on(&no_animals, alpha);

    // 2. Pictures.
    let coco_dir = root.join("out/pictures/coco");
    let coco: Value = serde_json::from_str(&std::fs::read_to_string(coco_dir.join("coco.json")).context("no COCO images: see the doc comment for the prep step")?)?;
    let t0 = Instant::now();
    let embed = |f: &str| -> Result<Vec<f32>> { clip.image(&std::fs::read(coco_dir.join("images").join(f))?) };
    let sample: Vec<Vec<f32>> = coco["sample"].as_array().unwrap().iter().map(|f| embed(f.as_str().unwrap())).collect::<Result<_>>()?;
    let labelled: Vec<(String, String, Vec<f32>)> = coco["labelled"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| Ok((x["file"].as_str().unwrap().to_string(), x["animal"].as_str().unwrap().to_string(), embed(x["file"].as_str().unwrap())?)))
        .collect::<Result<_>>()?;
    println!("CLIP images: {} for the gap, {} labelled ({:.1}s)", sample.len(), labelled.len(), t0.elapsed().as_secs_f32());
    let text_cols = cols(&texts);
    for m in [&mut full, &mut blind] {
        m.set_gap(&cols(&sample), &text_cols);
    }
    let animals: Vec<usize> = pick(&|j| atlas.entries[j].relation == "animal_young");
    let names: Vec<String> = animals.iter().map(|&j| atlas.entries[j].subject.clone()).collect();
    let zs_text = clip.text(&names.iter().map(|n| vision::caption(n)).collect::<Vec<_>>())?;
    let mut rows = Vec::new();
    let mut score = |label: &str, f: &dyn Fn(&str, &[f32]) -> (bool, bool, bool)| {
        let (mut a, mut b, mut c) = (0, 0, 0);
        for (_, animal, e) in &labelled {
            let (x, y, z) = f(animal, e);
            a += x as usize;
            b += y as usize;
            c += z as usize;
        }
        let n = labelled.len() as f64;
        println!("  {label:<44} {:>5.1}% {:>9.1}% {:>9.1}%", 100.0 * a as f64 / n, 100.0 * b as f64 / n, 100.0 * c as f64 / n);
        rows.push(json!({"method": label, "animal_top1": a as f64 / n, "all_top1": b as f64 / n, "all_top5": c as f64 / n}));
    };
    println!("\npictures ({} COCO images, {} animals named): right animal first among {} baby-animal subjects · first / in top 5 among all {}", labelled.len(),
        labelled.iter().map(|x| x.1.as_str()).collect::<std::collections::BTreeSet<_>>().len(), names.len(), atlas.entries.len());
    println!("  {:<44} {:>6} {:>10} {:>10}", "", "animal", "all top-1", "all top-5");
    score("CLIP zero-shot (names, no space)", &|animal, e| {
        let best = (0..names.len()).max_by(|&a, &b| cos(e, &zs_text[a]).total_cmp(&cos(e, &zs_text[b]))).unwrap();
        let mut all: Vec<usize> = (0..texts.len()).collect();
        all.sort_by(|&a, &b| cos(e, &texts[b]).total_cmp(&cos(e, &texts[a])));
        let top = |k: usize| all.iter().take(k).any(|&j| atlas.entries[j].subject == animal);
        (names[best] == animal, top(1), top(5))
    });
    let at = |p: &DVector<f64>, animal: &str| (rank(&atlas, p, animal, Some("animal_young"), 1) == 1, rank(&atlas, p, animal, None, 1) == 1, rank(&atlas, p, animal, None, 5) >= 1);
    score("linear map, gap shift", &|animal, e| at(&full.image_point(e, true), animal));
    score("linear map, no gap shift", &|animal, e| at(&full.image_point(e, false), animal));
    score("linear map without animal subjects", &|animal, e| at(&blind.image_point(e, true), animal));
    for tau in [50.0, 100.0, 200.0, 400.0] {
        let mut k = full.clone();
        k.tau = tau;
        score(&format!("kernel, τ {tau}"), &|animal, e| at(&k.kernel_point(e), animal));
    }
    let mut kb = blind.clone();
    kb.tau = 100.0;
    score("kernel τ 100 without animal subjects", &|animal, e| at(&kb.kernel_point(e), animal));
    let chance = 1.0 / names.len() as f64;
    // Save the route that puts more pictures on the right animal.
    let pick_rate = |label: &str| rows.iter().find(|r| r["method"] == label).and_then(|r| r["animal_top1"].as_f64()).unwrap_or(0.0);
    let tau = [50.0, 100.0, 200.0, 400.0].into_iter().max_by(|a: &f64, b: &f64| pick_rate(&format!("kernel, τ {a}")).total_cmp(&pick_rate(&format!("kernel, τ {b}")))).unwrap();
    full.kernel = pick_rate(&format!("kernel, τ {tau}")) >= pick_rate("linear map, gap shift");
    full.tau = tau;
    println!("  saved route: {}", if full.kernel { format!("kernel, τ {tau}") } else { "linear map, gap shift".into() });
    println!("  (chance among the animals {:.1}%)", 100.0 * chance);

    // 3. End to end: the picture as a key in a language model.
    let mut e2e = Vec::new();
    if !args.iter().any(|a| a == "--no-swaps") {
        println!("\nend to end: the picture's point as a key in \"A baby dog is called a\" (cat for dogs): names the pictured animal's young?");
        println!("  {:<10} {:>8} {:>13} {:>13} {:>15} {:>15}", "", "no swap", "own name key", "space's point", "picture, linear", "picture, kernel");
        let facts = align::read_facts(root.join("data/facts"))?;
        for short in ["qwen06", "smol360"] {
            let v = space.view(short).context("view")?.clone();
            let (model, tok, eos) = open(&repo(short), &device, if device.is_cpu() { DType::F32 } else { DType::BF16 })?;
            let animal_fact = |a: &str| facts.iter().find(|f| f.relation == "animal_young" && f.subject == a).cloned();
            let template = atlas::template(&animal_fact("dog").context("no dog fact")?);
            let (mut none, mut own, mut point, mut pic, mut kern, mut n) = (0, 0, 0, 0, 0, 0);
            let t0 = Instant::now();
            for (_, animal, e) in &labelled {
                let Some(y) = animal_fact(animal) else { continue };
                let x = animal_fact(if animal == "dog" { "cat" } else { "dog" }).unwrap();
                let own_key = atlas::key(&model, &tok, &atlas::prefix(Some(&template), animal), v.block)?;
                let pic_key = v.from_canonical(&full.image_point(e, true));
                let kern_key = v.from_canonical(&full.kernel_point(e));
                let j = atlas.entries.iter().position(|en| en.relation == "animal_young" && en.subject == *animal).context("animal not in the atlas")?;
                let point_key = v.from_canonical(&atlas.points.column(j).into_owned());
                let r = canonical::trials(&model, &tok, &eos, &x, &y, v.block,
                    vec![("none".into(), None), ("own".into(), Some(own_key)), ("point".into(), Some(point_key)), ("linear".into(), Some(pic_key)), ("kernel".into(), Some(kern_key))], 8)?;
                none += r[0].says_key as usize;
                own += r[1].says_key as usize;
                point += r[2].says_key as usize;
                pic += r[3].says_key as usize;
                kern += r[4].says_key as usize;
                n += 1;
            }
            let p = |h: usize| 100.0 * h as f64 / n as f64;
            println!("  {short:<10} {:>7.1}% {:>12.1}% {:>12.1}% {:>14.1}% {:>14.1}%   ({n} images, {:.0}s)", p(none), p(own), p(point), p(pic), p(kern), t0.elapsed().as_secs_f32());
            e2e.push(json!({"model": short, "images": n, "no_swap": none, "own_name_key": own, "space_point": point, "picture_linear": pic, "picture_kernel": kern}));
        }
    }

    full.report = json!({"alpha": alpha, "route": if full.kernel { "kernel" } else { "linear" }, "tau": full.tau, "text_test_top1": t1, "text_test_top5": t5, "text_test_subjects": test.len(), "pictures": rows, "images": labelled.len(), "end_to_end": e2e});
    full.save(&dir)?;
    std::fs::create_dir_all(root.join("out/pictures"))?;
    std::fs::write(root.join("out/pictures/results.json"), serde_json::to_string_pretty(&json!({"sweep": sweep, "report": full.report}))?)?;
    println!("\nsaved the map to {}", dir.join("pictures.json").display());
    Ok(())
}
