//! Clusters of the canonical key space: k-means on planted groups, sampling from a
//! cluster's Gaussian, and moving a point on the map.

use std::collections::HashMap;

use model_exper::atlas::{Atlas, Entry};
use model_exper::clusters::{self, Clusters};
use nalgebra::{DMatrix, DVector};
use rand::{SeedableRng, rngs::StdRng};

const DIM: usize = 16;

/// Three planted groups of 30 points round three orthogonal directions, one relation each.
fn planted() -> Atlas {
    let mut rng = StdRng::seed_from_u64(7);
    let mut cols = Vec::new();
    let mut entries = Vec::new();
    for g in 0..3 {
        for i in 0..30 {
            let mut p = DVector::from_fn(DIM, |_, _| 0.3 * clusters::normal(&mut rng));
            p[g * 4] += 4.0;
            p[g * 4 + 1] += 1.0;
            cols.push(p);
            entries.push(Entry {
                relation: format!("r{g}"),
                subject: format!("s{g}_{i}"),
                answers: vec![format!("a{g}_{i}")],
                prompt: String::new(),
                prefix: String::new(),
                models: vec!["m".into()],
                test: false,
                xyz: [0.0; 3],
            });
        }
    }
    let points = DMatrix::from_columns(&cols);
    let (centre, centred) = model_exper::align::center(&points);
    let axes = model_exper::align::principal(&centred, 3).transpose();
    Atlas { dim: DIM, entries, points, centre, axes, explained: [0.0; 3], retrieval: HashMap::new(), agree_same: 1.0, agree_other: 0.0 }
}

#[test]
fn kmeans_recovers_planted_groups() {
    let a = planted();
    let c = Clusters::fit(&a, 3, 1).unwrap();
    assert_eq!(c.clusters.len(), 3);
    for g in 0..3 {
        let q = c.assign[g * 30];
        assert!((g * 30..g * 30 + 30).all(|j| c.assign[j] == q), "group {g} split");
        let k = &c.clusters[q];
        assert_eq!(k.members.len(), 30);
        assert_eq!(k.relations, vec![(format!("r{g}"), 30)]);
        assert!(k.label.starts_with(&format!("r{g}: s{g}_")), "{}", k.label);
        // A member's point is assigned to its own cluster.
        assert_eq!(c.of(&a.points.column(g * 30 + 5).into_owned()).0, q);
    }
    assert!(c.cohesion > 0.8, "cohesion {}", c.cohesion);
    // Deterministic: the same seed, the same clusters.
    assert_eq!(Clusters::fit(&a, 3, 1).unwrap().assign, c.assign);
    assert!(Clusters::fit(&a, 1, 1).is_err() && Clusters::fit(&a, 31, 1).is_err());
}

#[test]
fn samples_follow_the_clusters_gaussian() {
    let a = planted();
    let c = Clusters::fit(&a, 3, 1).unwrap();
    let k = &c.clusters[0];
    let mut rng = StdRng::seed_from_u64(3);
    let n = 4000;
    let xs: Vec<DVector<f64>> = (0..n).map(|_| c.sample(0, 1.0, &mut rng)).collect();
    let mean = xs.iter().fold(DVector::zeros(DIM), |s, x| s + x) / n as f64;
    assert!((&mean - &k.mean).norm() < 0.1 * k.spread, "sample mean off by {}", (&mean - &k.mean).norm());
    // Root-mean-square distance from the mean is the cluster's spread.
    let rms = (xs.iter().map(|x| (x - &k.mean).norm_squared()).sum::<f64>() / n as f64).sqrt();
    assert!((rms / k.spread - 1.0).abs() < 0.08, "rms {rms} vs spread {}", k.spread);
    // Samples land in the cluster they came from.
    let home = xs.iter().filter(|x| c.of(x).0 == 0).count();
    assert!(home as f64 > 0.95 * n as f64, "{home} of {n} in their own cluster");
    // temp scales the spread: 0 is the mean itself.
    assert!((c.sample(0, 0.0, &mut rng) - &k.mean).norm() < 1e-12);
    // The same seed draws the same points.
    let (mut r1, mut r2) = (StdRng::seed_from_u64(9), StdRng::seed_from_u64(9));
    assert_eq!(c.sample(1, 1.0, &mut r1), c.sample(1, 1.0, &mut r2));
}

#[test]
fn moving_on_the_map_leaves_the_other_directions() {
    let a = planted();
    let p = a.points.column(12).into_owned();
    let to = [0.7, -1.3];
    let q = clusters::moved_to(&a.axes, &a.centre, &p, &to);
    let (pp, pq) = (a.project(&p), a.project(&q));
    // It lands on the map coordinates asked for; the third axis is untouched.
    assert!((pq[0] - to[0]).abs() < 1e-9 && (pq[1] - to[1]).abs() < 1e-9);
    assert!((pq[2] - pp[2]).abs() < 1e-9);
    // And the move lies wholly in the map's plane: nothing off the map changed.
    let d = &q - &p;
    let off = &d - a.axes.transpose() * (&a.axes * &d);
    assert!(off.norm() < 1e-9, "moved {} off the map", off.norm());
    // moved() by (dx, dy, dz) shifts the map coordinates by exactly that.
    let r = clusters::moved(&a.axes, &p, [0.1, 0.2, -0.3]);
    let pr = a.project(&r);
    for (k, dk) in [0.1, 0.2, -0.3].iter().enumerate() {
        assert!((pr[k] - pp[k] - dk).abs() < 1e-9);
    }
    // A random direction is a unit vector.
    let mut rng = StdRng::seed_from_u64(1);
    assert!((clusters::random_direction(DIM, &mut rng).norm() - 1.0).abs() < 1e-12);
}
